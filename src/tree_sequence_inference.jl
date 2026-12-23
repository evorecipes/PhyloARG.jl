# ==============================================================================
# tree_sequence_inference.jl
# True Continuous-Genome Homologous Recombination Inference on TreeSequenceARG:
# 1. `RecombinationMap`: piecewise-constant genomic recombination rate map r_0(x)
#    (ForwardDiff-compatible in rate parameters, supporting hotspot architectures).
# 2. `tree_sequence_sc_logpdf`: exact ForwardDiff-differentiable multi-deme
#    continuous-genome Structured Coalescent with Recombination log-likelihood
#    supporting `:full_span` (Hudson CwR) & `:ancestral` (SMC) span modes and
#    `survival_feedback = :none | :splitting | :full`.
# 3. `simulate_tree_sequence_arg`: exact backward continuous-genome SECCR
#    simulator matching `tree_sequence_sc_logpdf` for Bartlett & parity checks.
# 4. `tree_sequence_sequence_loglik` & `run_tree_sequence_mcmc`: genome-wide
#    Felsenstein sequence likelihood and reversible-jump continuous-genome ARG
#    MCMC (Node Slide, Global Scale, Breakpoint Shift, Involution-Verified
#    Add/Remove Recombination, and HMC/RW epidemic parameter updates).
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Piecewise-Constant Genomic Recombination Map
# ------------------------------------------------------------------------------

"""
    RecombinationMap{T<:Real}

Piecewise-constant genomic base recombination rate map `r_0(x)` defined on half-open
intervals `[breaks[j], breaks[j+1])` spanning `[0.0, sequence_length)`.
Under `ReassortSC` continuous-genome dynamics, the instantaneous backward recombination
rate per bp at coordinate `x` and backward height `h` in deme `k` is `r_0(x) * ρ_k(h)`.
"""
struct RecombinationMap{T<:Real}
    breaks::Vector{Float64} # length M+1, breaks[1] == 0.0, breaks[end] == sequence_length
    rates::Vector{T}        # length M, >= 0
end

function RecombinationMap(breaks::AbstractVector{<:Real}, rates::AbstractVector{<:Real})
    br = Float64.(collect(breaks))
    M = length(br) - 1
    M >= 1 || throw(ArgumentError("breaks must have length >= 2"))
    br[1] == 0.0 || throw(ArgumentError("breaks[1] must be 0.0"))
    all(j -> br[j + 1] > br[j], 1:M) || throw(ArgumentError("breaks must be strictly increasing"))
    length(rates) == M || throw(DimensionMismatch("rates length ($(length(rates))) != M ($M)"))
    T = promote_type(eltype(rates), Float64)
    rv = T.(collect(rates))
    all(r -> r >= zero(T), rv) || throw(ArgumentError("All recombination rates must be >= 0"))
    return RecombinationMap{T}(br, rv)
end

"""
    RecombinationMap(sequence_length::Real, rate::Real = 1.0 / sequence_length)

Construct a uniform genomic `RecombinationMap` over `[0.0, sequence_length)` with constant
per-bp rate `rate` (defaulting to total integrated rate `1.0` across the genome).
"""
RecombinationMap(sequence_length::Real, rate::Real = 1.0 / Float64(sequence_length)) =
    RecombinationMap([0.0, Float64(sequence_length)], [rate])

"""Total genomic length covered by `rmap`."""
sequence_length(rmap::RecombinationMap) = rmap.breaks[end]

"""
    rate_at(rmap::RecombinationMap{T}, pos::Real) -> T

Evaluate the piecewise-constant base recombination rate `r_0(pos)` at genomic coordinate `pos`.
"""
function rate_at(rmap::RecombinationMap{T}, pos::Real)::T where {T<:Real}
    x = Float64(pos)
    M = length(rmap.rates)
    (0.0 <= x <= rmap.breaks[end]) || return zero(T)
    j = clamp(searchsortedlast(rmap.breaks, x), 1, M)
    return rmap.rates[j]
end

"""
    integrate_map(rmap::RecombinationMap{T}, left::Real, right::Real) -> T

Compute the exact integral `∫_{left}^{right} r_0(x) dx` (`ForwardDiff`-compatible in `rmap.rates`).
"""
function integrate_map(rmap::RecombinationMap{T}, left::Real, right::Real)::T where {T<:Real}
    l = max(0.0, Float64(left))
    r = min(rmap.breaks[end], Float64(right))
    r <= l && return zero(T)
    M = length(rmap.rates)
    j = clamp(searchsortedlast(rmap.breaks, l), 1, M)
    tot = zero(T)
    cur = l
    while cur < r && j <= M
        seg_r = min(r, rmap.breaks[j + 1])
        if seg_r > cur
            tot += rmap.rates[j] * T(seg_r - cur)
        end
        cur = seg_r
        j += 1
    end
    return tot
end

# Exact inverse-CDF breakpoint draw from r_0(x) / ∫_left^right r_0(u) du on (left, right)
function _sample_breakpoint_interval(rmap::RecombinationMap, left::Float64, right::Float64, rng::AbstractRNG)::Float64
    tot = Float64(integrate_map(rmap, left, right))
    tot > 0.0 || error("Zero integrated recombination rate on [$left, $right)")
    u = rand(rng) * tot
    M = length(rmap.rates)
    j = clamp(searchsortedlast(rmap.breaks, left), 1, M)
    cur = left
    acc = 0.0
    while cur < right && j <= M
        seg_r = min(right, rmap.breaks[j + 1])
        rj = Float64(rmap.rates[j])
        if seg_r > cur && rj > 0.0
            mass = rj * (seg_r - cur)
            if acc + mass >= u
                x = cur + (u - acc) / rj
                return clamp(x, nextfloat(left), prevfloat(right))
            end
            acc += mass
        end
        cur = seg_r
        j += 1
    end
    return 0.5 * (left + right)
end

# ------------------------------------------------------------------------------
# 2. Sorted Disjoint Half-Open Genomic Interval Set Helpers
# ------------------------------------------------------------------------------

const _IvList = Vector{Tuple{Float64, Float64}}

function _ivs_normalize(raw::_IvList)::_IvList
    isempty(raw) && return _IvList()
    s = sort(raw; by = first)
    out = _IvList()
    cl, cr = s[1]
    for i in 2:length(s)
        nl, nr = s[i]
        nr <= nl + 1e-12 && continue
        if nl <= cr + 1e-12
            cr = max(cr, nr)
        else
            cr > cl + 1e-12 && push!(out, (cl, cr))
            cl, cr = nl, nr
        end
    end
    cr > cl + 1e-12 && push!(out, (cl, cr))
    return out
end

function _ivs_union(a::_IvList, b::_IvList)::_IvList
    isempty(a) && return copy(b)
    isempty(b) && return copy(a)
    combined = Vector{Tuple{Float64, Float64}}(undef, length(a) + length(b))
    copyto!(combined, 1, a, 1, length(a))
    copyto!(combined, length(a) + 1, b, 1, length(b))
    return _ivs_normalize(combined)
end

function _ivs_split(a::_IvList, x::Float64)::Tuple{_IvList, _IvList}
    left = _IvList()
    right = _IvList()
    for (l, r) in a
        if r <= x + 1e-12
            push!(left, (l, r))
        elseif l >= x - 1e-12
            push!(right, (l, r))
        else
            push!(left, (l, x))
            push!(right, (x, r))
        end
    end
    return left, right
end

# Compute coverage counts across all elementary intervals of active lineages, and return
# per-lineage effective (un-coalesced, coverage >= 2 when all_sampled) interval lists.
function _effective_active_intervals(active_ivs::Vector{_IvList}, all_sampled::Bool)::Vector{_IvList}
    !all_sampled && return active_ivs
    pts = Float64[]
    for ivs in active_ivs, (l, r) in ivs
        push!(pts, l); push!(pts, r)
    end
    isempty(pts) && return [_IvList() for _ in active_ivs]
    sort!(pts)
    # Deduplicate within 1e-12
    upts = Float64[pts[1]]
    for i in 2:length(pts)
        if pts[i] - upts[end] > 1e-12
            push!(upts, pts[i])
        end
    end
    nb = length(upts) - 1
    nb <= 0 && return [_IvList() for _ in active_ivs]
    cov = zeros(Int, nb)
    for ivs in active_ivs
        for (l, r) in ivs
            j = searchsortedlast(upts, l + 1e-12)
            j = clamp(j, 1, nb)
            while j <= nb && upts[j] < r - 1e-12
                if upts[j + 1] > l + 1e-12
                    cov[j] += 1
                end
                j += 1
            end
        end
    end
    out = Vector{_IvList}(undef, length(active_ivs))
    for (idx, ivs) in enumerate(active_ivs)
        eff = _IvList()
        for (l, r) in ivs
            j = clamp(searchsortedlast(upts, l + 1e-12), 1, nb)
            while j <= nb && upts[j] < r - 1e-12
                if cov[j] >= 2
                    sl = max(l, upts[j])
                    sr = min(r, upts[j + 1])
                    if sr > sl + 1e-12
                        push!(eff, (sl, sr))
                    end
                end
                j += 1
            end
        end
        out[idx] = _ivs_normalize(eff)
    end
    return out
end

function _ivs_span_rate(ivs::_IvList, rmap::RecombinationMap{T}, span_mode::Symbol)::T where {T<:Real}
    isempty(ivs) && return zero(T)
    if span_mode === :full_span
        return integrate_map(rmap, ivs[1][1], ivs[end][2])
    elseif span_mode === :ancestral
        tot = zero(T)
        for (l, r) in ivs
            tot += integrate_map(rmap, l, r)
        end
        return tot
    else
        throw(ArgumentError("span_mode must be :full_span or :ancestral"))
    end
end

function _ivs_contains_breakpoint(ivs::_IvList, x::Float64, span_mode::Symbol)::Bool
    isempty(ivs) && return false
    if span_mode === :full_span
        return ivs[1][1] + 1e-12 < x < ivs[end][2] - 1e-12
    else
        for (l, r) in ivs
            if l + 1e-12 < x < r - 1e-12
                return true
            end
        end
        return false
    end
end

function _sample_breakpoint_ivs(ivs::_IvList, rmap::RecombinationMap, span_mode::Symbol, rng::AbstractRNG)::Float64
    if span_mode === :full_span
        return _sample_breakpoint_interval(rmap, ivs[1][1], ivs[end][2], rng)
    else
        ws = Float64[Float64(integrate_map(rmap, l, r)) for (l, r) in ivs]
        tot = sum(ws)
        u = rand(rng) * tot
        acc = 0.0
        for (i, (l, r)) in enumerate(ivs)
            acc += ws[i]
            if u <= acc || i == length(ivs)
                return _sample_breakpoint_interval(rmap, l, r, rng)
            end
        end
        return 0.5 * (ivs[1][1] + ivs[1][2])
    end
end

# ------------------------------------------------------------------------------
# 3. Continuous-Genome Volz RK4 & Exact `tree_sequence_sc_logpdf`
# ------------------------------------------------------------------------------

function _ts_volz_rk4_step!(
    p_vecs::Vector{Vector{T}},
    w_vec::Vector{T},
    traj::TFGYC{T},
    h0::Float64,
    dh::Float64;
    survival_feedback::Symbol = :none,
    const_rho::Union{Nothing, T} = nothing
) where {T<:Real}
    m = ndemes(traj)
    m <= 1 && return nothing

    function _rates_at(h::Float64)
        F, G, Y, R = eval_tfgyc(traj, h)
        B = zeros(T, m, m)
        for l in 1:m
            Yl = max(Y[l], T(1e-9))
            col_sum = zero(T)
            for k in 1:m
                k == l && continue
                r = (G[k, l] + F[k, l]) / Yl
                B[k, l] = r
                col_sum += r
            end
            B[l, l] = -col_sum
        end
        M = Matrix{T}(undef, m, m)
        if survival_feedback === :full
            for k in 1:m
                Yk = max(Y[k], T(1e-9))
                for l in 1:m
                    Yl = max(Y[l], T(1e-9))
                    M[k, l] = (F[k, l] + F[l, k]) / (Yk * Yl)
                end
            end
        end
        return B, M, R
    end

    use_split_fb = (survival_feedback === :splitting || survival_feedback === :full) && const_rho === nothing
    use_coal_fb = (survival_feedback === :full)
    B1, M1, R1 = _rates_at(h0)
    B2, M2, R2 = _rates_at(h0 + 0.5 * dh)
    B4, M4, R4 = _rates_at(h0 + dh)
    n_act = length(p_vecs)

    function _rhs(B, M, R, ps)
        A = zeros(T, m)
        if use_coal_fb
            for i in 1:n_act, k in 1:m
                A[k] += ps[i][k]
            end
        end
        dps = Vector{Vector{T}}(undef, n_act)
        for i in 1:n_act
            p = ps[i]
            dp = B * p
            if use_split_fb && w_vec[i] > zero(T)
                ρ_bar = zero(T)
                for l in 1:m; ρ_bar += p[l] * R[l]; end
                wi = w_vec[i]
                for k in 1:m
                    dp[k] -= wi * p[k] * (R[k] - ρ_bar)
                end
            end
            if use_coal_fb && n_act > 1
                b = Vector{T}(undef, m)
                b_bar = zero(T)
                for k in 1:m
                    bk = zero(T)
                    for l in 1:m; bk += M[k, l] * (A[l] - p[l]); end
                    b[k] = bk
                    b_bar += p[k] * bk
                end
                for k in 1:m
                    dp[k] -= p[k] * (b[k] - b_bar)
                end
            end
            dps[i] = dp
        end
        return dps
    end

    k1 = _rhs(B1, M1, R1, p_vecs)
    p2 = [p_vecs[i] .+ (0.5 * dh) .* k1[i] for i in 1:n_act]
    k2 = _rhs(B2, M2, R2, p2)
    p3 = [p_vecs[i] .+ (0.5 * dh) .* k2[i] for i in 1:n_act]
    k3 = _rhs(B2, M2, R2, p3)
    p4 = [p_vecs[i] .+ dh .* k3[i] for i in 1:n_act]
    k4 = _rhs(B4, M4, R4, p4)

    for i in 1:n_act
        p = p_vecs[i]
        p_new = p .+ (dh / 6.0) .* (k1[i] .+ 2.0 .* k2[i] .+ 2.0 .* k3[i] .+ k4[i])
        s = zero(T)
        for j in 1:m
            v = p_new[j] > zero(T) ? p_new[j] : zero(T)
            p_new[j] = v
            s += v
        end
        if s > zero(T)
            inv_s = one(T) / s
            for j in 1:m; p[j] = p_new[j] * inv_s; end
        end
    end
    return nothing
end

function _ts_instant_hazards(
    p_vecs::Vector{Vector{T}},
    w_vec::Vector{T},
    traj::TFGYC{T},
    h::Float64,
    const_rho::Union{Nothing, T}
) where {T<:Real}
    n_act = length(p_vecs)
    m = ndemes(traj)
    F, _, Y, R = eval_tfgyc(traj, h)

    λ_coal = zero(T)
    if m == 1
        Y1 = max(Y[1], T(1e-9))
        npairs = n_act * (n_act - 1) ÷ 2
        λ_coal = T(npairs) * (T(2) * F[1, 1] / (Y1 * Y1))
    else
        A = zeros(T, m)
        for i in 1:n_act, k in 1:m
            A[k] += p_vecs[i][k]
        end
        M = Matrix{T}(undef, m, m)
        for k in 1:m
            Yk = max(Y[k], T(1e-9))
            for l in 1:m
                Yl = max(Y[l], T(1e-9))
                M[k, l] = (F[k, l] + F[l, k]) / (Yk * Yl)
            end
        end
        quad_A = zero(T); quad_self = zero(T)
        for k in 1:m, l in 1:m; quad_A += A[k] * M[k, l] * A[l]; end
        for i in 1:n_act
            pi = p_vecs[i]
            for k in 1:m, l in 1:m; quad_self += pi[k] * M[k, l] * pi[l]; end
        end
        λ_coal = T(0.5) * max(zero(T), quad_A - quad_self)
    end

    λ_rec = zero(T)
    for i in 1:n_act
        wi = w_vec[i]
        wi <= zero(T) && continue
        if const_rho !== nothing
            λ_rec += wi * const_rho
        elseif m == 1
            λ_rec += wi * R[1]
        else
            ri = zero(T)
            pi = p_vecs[i]
            for k in 1:m; ri += pi[k] * R[k]; end
            λ_rec += wi * ri
        end
    end
    return λ_coal, λ_rec
end

"""
    tree_sequence_sc_logpdf(ts::TreeSequenceARG, traj::TFGYC, rmap::RecombinationMap = RecombinationMap(ts.sequence_length); nsub=4, span_mode=:full_span, survival_feedback=:none, const_rho=nothing, return_details=false)

Evaluate the exact **continuous-genome Structured Epidemic Coalescent with Recombination**
log-likelihood of `ts::TreeSequenceARG` under demographic trajectory `traj` and genomic
recombination map `rmap`. Fully `ForwardDiff`-differentiable with respect to BOTH `traj`
parameters and `rmap.rates`!

- `span_mode = :full_span` (default): Hudson coalescent with recombination (any breakpoint in
  `(min_anc, max_anc)` splits ancestral material into two non-empty pieces).
- `span_mode = :ancestral`: SMC-style recombination restricted to ancestral intervals (no trapped
  non-ancestral gaps).
- `survival_feedback = :none | :splitting | :full`: hierarchical multi-deme survival conditioning.
- `const_rho`: set to a scalar `Real` for matched spatially/temporally uniform recombination baseline.
"""
function tree_sequence_sc_logpdf(
    ts::TreeSequenceARG,
    traj::TFGYC{T1},
    rmap::RecombinationMap{T2} = RecombinationMap(ts.sequence_length);
    nsub::Int = 4,
    span_mode::Symbol = :full_span,
    survival_feedback::Symbol = :none,
    const_rho::Union{Nothing, Real} = nothing,
    horizon_height::Union{Nothing, Real} = nothing,
    return_details::Bool = false
) where {T1<:Real, T2<:Real}
    survival_feedback in (:none, :splitting, :full) ||
        throw(ArgumentError("survival_feedback must be :none, :splitting, or :full"))
    span_mode in (:full_span, :ancestral) ||
        throw(ArgumentError("span_mode must be :full_span or :ancestral"))

    RT = const_rho === nothing ? promote_type(T1, T2, Float64) : promote_type(T1, T2, typeof(const_rho), Float64)
    crho = const_rho === nothing ? nothing : RT(const_rho)
    traj_RT = RT === T1 ? traj : TFGYC{RT}(
        traj.times, traj.heights,
        [RT.(F) for F in traj.Fs], [RT.(G) for G in traj.Gs],
        [RT.(Y) for Y in traj.Ys], [RT.(D) for D in traj.Ds],
        [RT.(R) for R in traj.Rs], [RT.(I2) for I2 in traj.I2s],
        [RT.(S) for S in traj.Ss], traj.demes
    )
    rmap_RT = RT === T2 ? rmap : RecombinationMap{RT}(rmap.breaks, RT.(rmap.rates))

    m = ndemes(traj)
    nn = length(ts.nodes.id)
    ns_total = nsamples(ts)

    # Group edges by parent -> child -> merged intervals
    children_of = [Dict{Int, _IvList}() for _ in 1:nn]
    parents_of = [Dict{Int, _IvList}() for _ in 1:nn]
    for e in eachindex(ts.edges.left)
        p = ts.edges.parent[e]
        c = ts.edges.child[e]
        iv = (ts.edges.left[e], ts.edges.right[e])
        push!(get!(children_of[p], c, _IvList()), iv)
        push!(get!(parents_of[c], p, _IvList()), iv)
    end
    for u in 1:nn
        for (c, ivs) in children_of[u]; children_of[u][c] = _ivs_normalize(ivs); end
        for (p, ivs) in parents_of[u]; parents_of[u][p] = _ivs_normalize(ivs); end
    end

    # Map recombination node -> unique breakpoint x_v
    rec_bp = Dict{Int, Float64}()
    for i in eachindex(ts.recombinations.node_id)
        nid = ts.recombinations.node_id[i]
        haskey(rec_bp, nid) && error("Recombination node $nid has multiple breakpoints; continuous-genome likelihood expects single-crossover recombination nodes")
        rec_bp[nid] = ts.recombinations.breakpoint[i]
    end

    # Event schedule sorted by (height, kind, node_id)
    evs = Tuple{Float64, ARGNodeKind, Int}[
        (ts.nodes.height[i], ts.nodes.kind[i], i)
        for i in 1:nn if ts.nodes.kind[i] in (NODE_SAMPLE, NODE_COALESCENCE, NODE_REASSORTMENT)
    ]
    sort!(evs; by = x -> (x[1], Int(x[2]), x[3]))

    # Track active lineages keyed by (source_node_id, branch_tag) -> (p_vec, ivs)
    # branch_tag: 0 for sample/coalescence upward edge, 1 for left parent of recomb, 2 for right parent
    active_keys = Tuple{Int, Int}[]
    active_ivs = _IvList[]
    p_vecs = Vector{Vector{RT}}()
    seen_samples = 0

    coal_ll = zero(RT)
    rec_ll = zero(RT)
    rec_exposure = zero(RT)
    node_posteriors = return_details ? Dict{Int, Vector{Float64}}() : nothing
    prev_h = evs[1][1]
    eps_rate = RT(1e-300)

    for (h_curr, kind, nid) in evs
        dh_tot = h_curr - prev_h
        if dh_tot > 0.0 && !isempty(active_keys)
            all_sampled = (seen_samples == ns_total)
            eff_ivs = _effective_active_intervals(active_ivs, all_sampled)
            w_vec = RT[_ivs_span_rate(eff_ivs[i], rmap_RT, span_mode) for i in eachindex(eff_ivs)]
            rec_exposure += sum(w_vec) * RT(dh_tot)

            nsteps = max(nsub, ceil(Int, dh_tot / max(1e-6, (traj.heights[end] / 200.0))))
            dt = dh_tot / nsteps
            h_sub = prev_h
            λc0, λr0 = _ts_instant_hazards(p_vecs, w_vec, traj_RT, h_sub, crho)
            for _ in 1:nsteps
                if m > 1
                    _ts_volz_rk4_step!(p_vecs, w_vec, traj_RT, h_sub, dt;
                                       survival_feedback = survival_feedback,
                                       const_rho = crho)
                end
                h_next = h_sub + dt
                λc1, λr1 = _ts_instant_hazards(p_vecs, w_vec, traj_RT, h_next, crho)
                coal_ll -= RT(0.5 * dt) * (λc0 + λc1)
                rec_ll -= RT(0.5 * dt) * (λr0 + λr1)
                h_sub = h_next
                λc0, λr0 = λc1, λr1
            end
        end
        prev_h = h_curr

        if kind == NODE_SAMPLE
            seen_samples += 1
            p_init = zeros(RT, m)
            dm = ts.nodes.deme[nid]
            if 1 <= dm <= m
                p_init[dm] = one(RT)
            else
                fill!(p_init, one(RT) / RT(m))
            end
            # Initial genomic intervals of sample = union of its incoming parent edge intervals (or [0, L))
            ivs_s = _IvList()
            for ivs in values(parents_of[nid])
                ivs_s = _ivs_union(ivs_s, ivs)
            end
            isempty(ivs_s) && (ivs_s = [(0.0, ts.sequence_length)])
            push!(active_keys, (nid, 0))
            push!(active_ivs, ivs_s)
            push!(p_vecs, p_init)

        elseif kind == NODE_COALESCENCE
            # Find the two active child lineages entering nid
            ch_ids = collect(keys(children_of[nid]))
            # Match active_keys whose source node is in ch_ids (handles loops where ch_ids has length 1 with tags 1 & 2!)
            matched = Int[]
            for (ai, (src, _)) in enumerate(active_keys)
                if src in ch_ids
                    # Verify this active lineage's intervals match an edge from nid -> src
                    # If src is a recombination node with both parents == nid, both tags match!
                    if length(ch_ids) == 1
                        push!(matched, ai)
                    else
                        # Check interval overlap with edge nid -> src
                        e_ivs = children_of[nid][src]
                        if !isempty(e_ivs) && abs(active_ivs[ai][1][1] - e_ivs[1][1]) < 1e-9 &&
                           abs(active_ivs[ai][end][2] - e_ivs[end][2]) < 1e-9
                            push!(matched, ai)
                        end
                    end
                end
            end
            length(matched) == 2 || error("Coalescence node $nid expected 2 active child lineages, matched $(length(matched))")
            idx1, idx2 = matched[1], matched[2]
            p1, p2 = p_vecs[idx1], p_vecs[idx2]
            F, _, Y, _ = eval_tfgyc(traj_RT, h_curr)

            if m == 1
                Y1 = max(Y[1], RT(1e-9))
                rate_ij = RT(2) * F[1, 1] / (Y1 * Y1)
                coal_ll += log(max(rate_ij, eps_rate))
                p_parent = RT[one(RT)]
            else
                w_parent = zeros(RT, m)
                rate_ij = zero(RT)
                for k in 1:m
                    Yk = max(Y[k], RT(1e-9))
                    wk = zero(RT)
                    for l in 1:m
                        Yl = max(Y[l], RT(1e-9))
                        wk += (p1[k] * p2[l] + p2[k] * p1[l]) * (F[k, l] / (Yk * Yl))
                    end
                    w_parent[k] = wk
                    rate_ij += wk
                end
                coal_ll += log(max(rate_ij, eps_rate))
                p_parent = rate_ij > eps_rate ? (w_parent ./ rate_ij) : fill(one(RT) / RT(m), m)
            end
            if return_details
                node_posteriors[nid] = Float64.(ForwardDiff.value.(p_parent))
            end

            merged_ivs = _ivs_union(active_ivs[idx1], active_ivs[idx2])
            hi, lo = idx1 > idx2 ? (idx1, idx2) : (idx2, idx1)
            deleteat!(active_keys, hi); deleteat!(active_ivs, hi); deleteat!(p_vecs, hi)
            deleteat!(active_keys, lo); deleteat!(active_ivs, lo); deleteat!(p_vecs, lo)

            # Prune MRCA-completed lineage if it has no parent edge in ts
            if !isempty(parents_of[nid])
                push!(active_keys, (nid, 0))
                push!(active_ivs, merged_ivs)
                push!(p_vecs, p_parent)
            end

        elseif kind == NODE_REASSORTMENT
            ch_ids = collect(keys(children_of[nid]))
            length(ch_ids) == 1 || error("Recombination node $nid expected 1 child, got $(length(ch_ids))")
            cid = ch_ids[1]
            e_ivs = children_of[nid][cid]
            idxc = findfirst(ai -> active_keys[ai][1] == cid &&
                                   abs(active_ivs[ai][1][1] - e_ivs[1][1]) < 1e-9 &&
                                   abs(active_ivs[ai][end][2] - e_ivs[end][2]) < 1e-9,
                             eachindex(active_keys))
            idxc !== nothing || error("Missing active child lineage at recombination node $nid")
            haskey(rec_bp, nid) || error("Missing breakpoint entry in RecombinationTable for node $nid")
            x_v = rec_bp[nid]

            all_sampled = (seen_samples == ns_total)
            eff_ivs = _effective_active_intervals(active_ivs, all_sampled)
            if !_ivs_contains_breakpoint(eff_ivs[idxc], x_v, span_mode)
                return return_details ? (loglik = RT(-Inf), coal_loglik = coal_ll, rec_loglik = RT(-Inf),
                                         rec_exposure = rec_exposure, node_posteriors = node_posteriors) : RT(-Inf)
            end
            r_x = rate_at(rmap_RT, x_v)
            if r_x <= zero(RT)
                return return_details ? (loglik = RT(-Inf), coal_loglik = coal_ll, rec_loglik = RT(-Inf),
                                         rec_exposure = rec_exposure, node_posteriors = node_posteriors) : RT(-Inf)
            end

            pc = p_vecs[idxc]
            if crho !== nothing
                rec_ll += log(max(r_x * crho, eps_rate))
                p_rec = copy(pc)
            elseif m == 1
                _, _, _, R = eval_tfgyc(traj_RT, h_curr)
                rec_ll += log(max(r_x * R[1], eps_rate))
                p_rec = RT[one(RT)]
            else
                _, _, _, R = eval_tfgyc(traj_RT, h_curr)
                w_rec = Vector{RT}(undef, m)
                tot_rho = zero(RT)
                for k in 1:m
                    wk = pc[k] * R[k]
                    w_rec[k] = wk
                    tot_rho += wk
                end
                rec_ll += log(max(r_x * tot_rho, eps_rate))
                p_rec = tot_rho > eps_rate ? (w_rec ./ tot_rho) : copy(pc)
            end
            if return_details
                node_posteriors[nid] = Float64.(ForwardDiff.value.(p_rec))
            end

            left_ivs, right_ivs = _ivs_split(active_ivs[idxc], x_v)
            (isempty(left_ivs) || isempty(right_ivs)) &&
                return return_details ? (loglik = RT(-Inf), coal_loglik = coal_ll, rec_loglik = RT(-Inf),
                                         rec_exposure = rec_exposure, node_posteriors = node_posteriors) : RT(-Inf)
            active_keys[idxc] = (nid, 1)
            active_ivs[idxc] = left_ivs
            p_vecs[idxc] = copy(p_rec)
            push!(active_keys, (nid, 2))
            push!(active_ivs, right_ivs)
            push!(p_vecs, copy(p_rec))
        end
    end

    # Right-censored survival tail up to horizon_height if > 1 lineage remains active
    if horizon_height !== nothing
        h_end = Float64(horizon_height)
        dh_tail = h_end - prev_h
        if dh_tail > 1e-12 && length(active_keys) > 1
            all_sampled = (seen_samples == ns_total)
            eff_ivs = _effective_active_intervals(active_ivs, all_sampled)
            w_vec = RT[_ivs_span_rate(eff_ivs[i], rmap_RT, span_mode) for i in eachindex(eff_ivs)]
            rec_exposure += sum(w_vec) * RT(dh_tail)
            nsteps = max(nsub, ceil(Int, dh_tail / max(1e-6, (traj.heights[end] / 200.0))))
            dt = dh_tail / nsteps
            h_sub = prev_h
            λc0, λr0 = _ts_instant_hazards(p_vecs, w_vec, traj_RT, h_sub, crho)
            for _ in 1:nsteps
                if m > 1
                    _ts_volz_rk4_step!(p_vecs, w_vec, traj_RT, h_sub, dt;
                                       survival_feedback = survival_feedback,
                                       const_rho = crho)
                end
                h_next = h_sub + dt
                λc1, λr1 = _ts_instant_hazards(p_vecs, w_vec, traj_RT, h_next, crho)
                coal_ll -= RT(0.5 * dt) * (λc0 + λc1)
                rec_ll -= RT(0.5 * dt) * (λr0 + λr1)
                h_sub = h_next
                λc0, λr0 = λc1, λr1
            end
        end
    end

    tot = coal_ll + rec_ll
    if return_details
        return (loglik = tot, coal_loglik = coal_ll, rec_loglik = rec_ll,
                rec_exposure = rec_exposure, node_posteriors = node_posteriors)
    end
    return tot
end

# ------------------------------------------------------------------------------
# 4. Exact Backward Continuous-Genome SECCR Simulator (`simulate_tree_sequence_arg`)
# ------------------------------------------------------------------------------

"""
    simulate_tree_sequence_arg(traj::TFGYC, sample_times, sample_demes, rmap::RecombinationMap; span_mode=:full_span, const_rho=nothing, rng=Random.default_rng()) -> TreeSequenceARG

Simulate an exact continuous-genome `TreeSequenceARG` backward in time under demographic
trajectory `traj` and genomic recombination map `rmap` using exact piecewise-constant
time-grid hazard stepping (Lewis thinning), matching [`tree_sequence_sc_logpdf`](@ref)
identically in both coalescent and recombination event laws.
"""
function simulate_tree_sequence_arg(
    traj::TFGYC,
    sample_times::AbstractVector{<:Real},
    sample_demes::AbstractVector{Int},
    rmap::RecombinationMap = RecombinationMap(1000.0);
    span_mode::Symbol = :full_span,
    const_rho::Union{Nothing, Real} = nothing,
    censor_at_horizon::Bool = false,
    rng::AbstractRNG = Random.default_rng()
)::TreeSequenceARG
    ns = length(sample_times)
    length(sample_demes) == ns || throw(DimensionMismatch("sample_times and sample_demes length mismatch"))
    ns >= 2 || throw(ArgumentError("Need at least 2 samples"))
    span_mode in (:full_span, :ancestral) || throw(ArgumentError("span_mode must be :full_span or :ancestral"))

    L_seq = sequence_length(rmap)
    m = ndemes(traj)
    t_max = Float64(maximum(sample_times))
    h_max = traj.heights[end]
    crho = const_rho === nothing ? nothing : Float64(const_rho)

    # Create sample nodes 1:ns
    n_id = Int[]
    n_kind = ARGNodeKind[]
    n_time = Float64[]
    n_height = Float64[]
    n_deme = Int[]
    n_label = String[]

    e_left = Float64[]
    e_right = Float64[]
    e_parent = Int[]
    e_child = Int[]

    r_node = Int[]
    r_bp = Float64[]
    r_height = Float64[]
    r_deme = Int[]

    sample_schedule = Tuple{Float64, Int, Int}[]
    for i in 1:ns
        ti = Float64(sample_times[i])
        hi = t_max - ti
        di = sample_demes[i]
        push!(n_id, i); push!(n_kind, NODE_SAMPLE); push!(n_time, ti)
        push!(n_height, hi); push!(n_deme, di); push!(n_label, "tip_$i")
        push!(sample_schedule, (hi, i, di))
    end
    sort!(sample_schedule; by = first)

    active_ids = Int[]
    active_demes = Int[]
    active_ivs = _IvList[]
    next_samp = 1
    h = 0.0

    # Add all samples at h == 0
    while next_samp <= ns && sample_schedule[next_samp][1] <= 1e-12
        _, sid, sdm = sample_schedule[next_samp]
        push!(active_ids, sid); push!(active_demes, sdm); push!(active_ivs, [(0.0, L_seq)])
        next_samp += 1
    end

    # Step across trajectory grid intervals using Lewis thinning with local upper bound
    grid_hs = traj.heights
    max_events = 20_000
    ev_count = 0

    while (!censor_at_horizon || h < h_max - 1e-12) && ev_count < max_events
        all_sampled = (next_samp > ns)
        if all_sampled && length(active_ids) <= 1
            break
        end

        # Next deterministic boundary: next sample time or next grid step (capped at h_max/100)
        h_next_samp = next_samp <= ns ? sample_schedule[next_samp][1] : Inf
        if h < h_max - 1e-12
            g_idx = searchsortedfirst(grid_hs, h + 1e-12)
            h_next_grid = g_idx <= length(grid_hs) ? grid_hs[g_idx] : h_max
            h_stop = min(h_next_samp, h_next_grid, h + max(1e-4, h_max / 200.0), h_max)
        else
            # Past nominal horizon (when censor_at_horizon == false): continue stochastically
            # using terminal demographic rates (no artificial point-mass merger at h_max!)
            h_stop = min(h_next_samp, h + max(1e-3, h_max / 50.0))
        end

        if isempty(active_ids)
            h = h_stop
            while next_samp <= ns && sample_schedule[next_samp][1] <= h + 1e-12
                _, sid, sdm = sample_schedule[next_samp]
                push!(active_ids, sid); push!(active_demes, sdm); push!(active_ivs, [(0.0, L_seq)])
                next_samp += 1
            end
            continue
        end

        eff_ivs = _effective_active_intervals(active_ivs, all_sampled)
        w_vec = Float64[Float64(_ivs_span_rate(eff_ivs[i], rmap, span_mode)) for i in eachindex(eff_ivs)]

        # Evaluate midpoint rates on [h, h_stop]
        h_mid = 0.5 * (h + h_stop)
        F, G, Y, R = eval_tfgyc(traj, h_mid)

        n_act = length(active_ids)
        # Coalescence rate across all unordered pairs
        coal_rates = Float64[]
        coal_pairs = Tuple{Int, Int}[]
        λ_coal_tot = 0.0
        for i in 1:(n_act - 1)
            di = active_demes[i]
            Yi = max(Float64(Y[di]), 1e-9)
            for j in (i + 1):n_act
                dj = active_demes[j]
                Yj = max(Float64(Y[dj]), 1e-9)
                r_ij = (Float64(F[di, dj]) + Float64(F[dj, di])) / (Yi * Yj)
                if r_ij > 0.0
                    push!(coal_pairs, (i, j))
                    push!(coal_rates, r_ij)
                    λ_coal_tot += r_ij
                end
            end
        end

        # Recombination rate per active lineage
        rec_rates = Vector{Float64}(undef, n_act)
        λ_rec_tot = 0.0
        for i in 1:n_act
            ri = w_vec[i] * (crho === nothing ? Float64(R[active_demes[i]]) : crho)
            rec_rates[i] = ri
            λ_rec_tot += ri
        end

        # Migration rate per active lineage (only if m > 1)
        mig_rates = zeros(Float64, n_act)
        λ_mig_tot = 0.0
        if m > 1
            for i in 1:n_act
                l = active_demes[i]
                Yl = max(Float64(Y[l]), 1e-9)
                rl = 0.0
                for k in 1:m
                    k == l && continue
                    rl += (Float64(G[k, l]) + Float64(F[k, l])) / Yl
                end
                mig_rates[i] = rl
                λ_mig_tot += rl
            end
        end

        λ_tot = λ_coal_tot + λ_rec_tot + λ_mig_tot
        dt_step = h_stop - h
        τ = λ_tot > 0.0 ? randexp(rng) / λ_tot : Inf

        if τ >= dt_step
            h = h_stop
            while next_samp <= ns && sample_schedule[next_samp][1] <= h + 1e-12
                _, sid, sdm = sample_schedule[next_samp]
                push!(active_ids, sid); push!(active_demes, sdm); push!(active_ivs, [(0.0, L_seq)])
                next_samp += 1
            end
            continue
        end

        h += τ
        ev_count += 1
        u = rand(rng) * λ_tot

        if u < λ_coal_tot
            # Coalescence event!
            acc = 0.0
            pick = length(coal_pairs)
            for (idx, r_ij) in enumerate(coal_rates)
                acc += r_ij
                if u <= acc
                    pick = idx
                    break
                end
            end
            i, j = coal_pairs[pick]
            di, dj = active_demes[i], active_demes[j]
            # Parent deme: di with prob F[di, dj] / (F[di, dj] + F[dj, di])
            f_ij = Float64(F[di, dj]); f_ji = Float64(F[dj, di])
            parent_d = (di == dj) ? di : (rand(rng) * (f_ij + f_ji) <= f_ij ? di : dj)

            new_id = length(n_id) + 1
            push!(n_id, new_id); push!(n_kind, NODE_COALESCENCE); push!(n_time, t_max - h)
            push!(n_height, h); push!(n_deme, parent_d); push!(n_label, "")
            for (l, r) in active_ivs[i]
                push!(e_left, l); push!(e_right, r); push!(e_parent, new_id); push!(e_child, active_ids[i])
            end
            for (l, r) in active_ivs[j]
                push!(e_left, l); push!(e_right, r); push!(e_parent, new_id); push!(e_child, active_ids[j])
            end
            merged = _ivs_union(active_ivs[i], active_ivs[j])
            hi, lo = i > j ? (i, j) : (j, i)
            deleteat!(active_ids, hi); deleteat!(active_demes, hi); deleteat!(active_ivs, hi)
            deleteat!(active_ids, lo); deleteat!(active_demes, lo); deleteat!(active_ivs, lo)
            push!(active_ids, new_id); push!(active_demes, parent_d); push!(active_ivs, merged)

            # Check if all genomic positions have reached MRCA (single active lineage after all samples)
            if next_samp > ns && length(active_ids) == 1
                break
            end

        elseif u < λ_coal_tot + λ_rec_tot
            # Recombination event!
            u_r = u - λ_coal_tot
            acc = 0.0
            pick = n_act
            for (idx, ri) in enumerate(rec_rates)
                acc += ri
                if u_r <= acc
                    pick = idx
                    break
                end
            end
            x_bp = _sample_breakpoint_ivs(eff_ivs[pick], rmap, span_mode, rng)
            left_ivs, right_ivs = _ivs_split(active_ivs[pick], x_bp)
            if !isempty(left_ivs) && !isempty(right_ivs)
                new_id = length(n_id) + 1
                dm = active_demes[pick]
                push!(n_id, new_id); push!(n_kind, NODE_REASSORTMENT); push!(n_time, t_max - h)
                push!(n_height, h); push!(n_deme, dm); push!(n_label, "")
                for (l, r) in active_ivs[pick]
                    push!(e_left, l); push!(e_right, r); push!(e_parent, new_id); push!(e_child, active_ids[pick])
                end
                push!(r_node, new_id); push!(r_bp, x_bp); push!(r_height, h); push!(r_deme, dm)
                active_ids[pick] = new_id
                active_ivs[pick] = left_ivs
                push!(active_ids, new_id); push!(active_demes, dm); push!(active_ivs, right_ivs)
            end

        else
            # Backward migration event
            u_m = u - λ_coal_tot - λ_rec_tot
            acc = 0.0
            pick = n_act
            for (idx, ri) in enumerate(mig_rates)
                acc += ri
                if u_m <= acc
                    pick = idx
                    break
                end
            end
            l = active_demes[pick]
            Yl = max(Float64(Y[l]), 1e-9)
            u_d = rand(rng) * mig_rates[pick]
            acc_d = 0.0
            dst = l
            for k in 1:m
                k == l && continue
                acc_d += (Float64(G[k, l]) + Float64(F[k, l])) / Yl
                if u_d <= acc_d
                    dst = k
                    break
                end
            end
            active_demes[pick] = dst
        end
    end

    return TreeSequenceARG(
        L_seq, copy(traj.demes), t_max,
        NodeTable(n_id, n_kind, n_time, n_height, n_deme, n_label),
        EdgeTable(e_left, e_right, e_parent, e_child),
        RecombinationTable(r_node, r_bp, r_height, r_deme)
    )
end

# ------------------------------------------------------------------------------
# 5. Continuous-Genome Sequence Likelihood & Breakpoint-Shift / RJMCMC Engine
# ------------------------------------------------------------------------------

"""
    tree_sequence_sequence_loglik(ts::TreeSequenceARG, aln::Alignment, μ::Real; model=HKY85(), gamma=nothing, pattern_cache=nothing) -> Float64

Evaluate the exact genome-wide Felsenstein pruning log-likelihood of alignment `aln` over
all locally non-recombining intervals partitioned by `breakpoints(ts)`.
"""
function tree_sequence_sequence_loglik(
    ts::TreeSequenceARG,
    aln::Alignment,
    μ::Real;
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    pattern_cache::Union{Nothing, Dict{UnitRange{Int}, SitePatterns}} = nothing
)::Float64
    bps = breakpoints(ts)
    L_seq = ts.sequence_length
    L_aln = nsites(aln)
    ll = 0.0
    for j in 1:(length(bps) - 1)
        bl, br = bps[j], bps[j + 1]
        br <= bl + 1e-12 && continue
        # Exact partition of left-endpoint site coordinates x_col = (col - 1) * L_seq / L_aln ∈ [bl, br):
        # guarantees every alignment column 1:L_aln is evaluated EXACTLY once with zero boundary double-counting!
        c_lo = ceil(Int, bl * L_aln / L_seq - 1e-12) + 1
        c_hi = ceil(Int, br * L_aln / L_seq - 1e-12)
        c_lo = max(1, c_lo)
        c_hi = min(L_aln, c_hi)
        c_hi < c_lo && continue
        rng_cols = c_lo:c_hi
        sp = if pattern_cache !== nothing
            get!(pattern_cache, rng_cols) do
                compress_patterns(aln; cols = rng_cols)
            end
        else
            compress_patterns(aln; cols = rng_cols)
        end
        mt = marginal_tree(ts, 0.5 * (bl + br); segment = j)
        ll += tree_sequence_loglik(mt, sp, μ; model = model, gamma = gamma)
        isfinite(ll) || return -Inf
    end
    return ll
end

"""
    tree_to_tree_sequence(tree::MarginalTimeTree, sequence_length::Real; demes=["I"]) -> TreeSequenceARG

Construct a recombination-free (`nreassortments == 0`) initial `TreeSequenceARG` over
`[0.0, sequence_length)` from a `MarginalTimeTree`.
"""
function tree_to_tree_sequence(
    tree::MarginalTimeTree,
    sequence_length::Real;
    demes::Vector{String} = ["I"]
)::TreeSequenceARG
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    L = Float64(sequence_length)
    ids = collect(1:ntot)
    kinds = ARGNodeKind[u <= nt ? NODE_SAMPLE : NODE_COALESCENCE for u in 1:ntot]
    dms = Int[u <= nt ? max(1, tree.tip_states[u]) : 1 for u in 1:ntot]
    lbls = String[u <= nt ? tree.tip_labels[u] : "" for u in 1:ntot]
    ne = size(tree.edge, 1)
    return TreeSequenceARG(
        L, copy(demes), tree.max_sample_time,
        NodeTable(ids, kinds, copy(tree.node_times), copy(tree.node_heights), dms, lbls),
        EdgeTable(zeros(Float64, ne), fill(L, ne), copy(tree.edge[:, 1]), copy(tree.edge[:, 2])),
        RecombinationTable(Int[], Float64[], Float64[], Int[])
    )
end

# Canonical unlabeled signature for continuous-genome RJMCMC involution check T(T(x, u)) == (x, u)
function _ts_canonical_signature(ts::TreeSequenceARG)
    @inline _qh(x::Float64) = round(Int64, x * 1e6)
    nkeys = [(Int(ts.nodes.kind[i]), _qh(ts.nodes.height[i]), ts.nodes.label[i]) for i in eachindex(ts.nodes.id)]
    esigs = [(nkeys[ts.edges.parent[e]], nkeys[ts.edges.child[e]], _qh(ts.edges.left[e]), _qh(ts.edges.right[e]))
             for e in eachindex(ts.edges.left)]
    sort!(esigs)
    rsigs = [(_qh(ts.recombinations.height[i]), _qh(ts.recombinations.breakpoint[i]))
             for i in eachindex(ts.recombinations.node_id)]
    sort!(rsigs)
    return (esigs, rsigs)
end

# Canonicalize a raw TreeSequenceARG (pruning empty intervals, contracting unary nodes, validating
# single root and connected marginal trees at every midpoint between breakpoints).
function _canonicalize_ts(
    L_seq::Float64,
    demes::Vector{String},
    t_max::Float64,
    n_kind::Vector{ARGNodeKind},
    n_height::Vector{Float64},
    n_deme::Vector{Int},
    n_label::Vector{String},
    raw_edges::Vector{Tuple{Int, Int, _IvList}}, # (parent, child, ivs)
    rec_bps::Dict{Int, Float64}
)::Union{Nothing, TreeSequenceARG}
    nn = length(n_kind)
    # Normalize edge list & verify strict height ordering
    elist = Tuple{Int, Int, _IvList}[]
    for (p, c, ivs) in raw_edges
        ivn = _ivs_normalize(ivs)
        isempty(ivn) && continue
        p == c && return nothing
        n_height[p] > n_height[c] + 1e-10 || return nothing
        push!(elist, (p, c, ivn))
    end

    # Iteratively prune dangling and unary non-sample nodes
    changed = true
    iter = 0
    while changed && iter < 200
        changed = false
        iter += 1
        in_e = [Int[] for _ in 1:nn]
        out_e = [Int[] for _ in 1:nn]
        for (ei, (p, c, ivs)) in enumerate(elist)
            isempty(ivs) && continue
            push!(out_e[p], ei)
            push!(in_e[c], ei)
        end
        for u in 1:nn
            n_kind[u] == NODE_SAMPLE && continue
            inc = in_e[u]; out = out_e[u]
            (isempty(inc) && isempty(out)) && continue
            if isempty(out)
                for ei in inc; elist[ei] = (elist[ei][1], elist[ei][2], _IvList()); end
                changed = true; break
            elseif length(out) == 1 && length(inc) == 1
                e_up = elist[inc[1]]; e_dn = elist[out[1]]
                p_new, c_new, iv_new = e_up[1], e_dn[2], e_dn[3]
                elist[inc[1]] = (e_up[1], e_up[2], _IvList())
                elist[out[1]] = (e_dn[1], e_dn[2], _IvList())
                push!(elist, (p_new, c_new, iv_new))
                changed = true; break
            elseif length(out) == 1 && isempty(inc)
                elist[out[1]] = (elist[out[1]][1], elist[out[1]][2], _IvList())
                changed = true; break
            elseif n_kind[u] == NODE_REASSORTMENT && length(inc) != 2
                return nothing
            end
        end
        filter!(x -> !isempty(x[3]), elist)
    end

    in_e = [Int[] for _ in 1:nn]
    out_e = [Int[] for _ in 1:nn]
    for (ei, (p, c, _)) in enumerate(elist)
        push!(out_e[p], ei); push!(in_e[c], ei)
    end

    kept_samples = Int[u for u in 1:nn if n_kind[u] == NODE_SAMPLE]
    kept_internals = Int[u for u in 1:nn if n_kind[u] != NODE_SAMPLE && (!isempty(in_e[u]) || !isempty(out_e[u]))]
    old_to_new = Dict{Int, Int}()

    new_ids = Int[]
    new_kind = ARGNodeKind[]
    new_time = Float64[]
    new_height = Float64[]
    new_deme = Int[]
    new_label = String[]
    r_node = Int[]; r_bp = Float64[]; r_h = Float64[]; r_d = Int[]

    for (i, u) in enumerate(kept_samples)
        old_to_new[u] = i
        push!(new_ids, i); push!(new_kind, NODE_SAMPLE)
        push!(new_time, t_max - n_height[u]); push!(new_height, n_height[u])
        push!(new_deme, n_deme[u]); push!(new_label, n_label[u])
    end
    for (j, u) in enumerate(kept_internals)
        nid = length(kept_samples) + j
        old_to_new[u] = nid
        inc = in_e[u]; out = out_e[u]
        if length(out) == 2 && length(inc) <= 1
            push!(new_ids, nid); push!(new_kind, NODE_COALESCENCE)
            push!(new_time, t_max - n_height[u]); push!(new_height, n_height[u])
            push!(new_deme, n_deme[u]); push!(new_label, "")
        elseif length(out) == 1 && length(inc) == 2 && haskey(rec_bps, u)
            # Verify clean split at rec_bps[u]
            xb = rec_bps[u]
            iv_c = elist[out[1]][3]
            iv_l, iv_r = _ivs_split(iv_c, xb)
            (isempty(iv_l) || isempty(iv_r)) && return nothing
            iv1, iv2 = elist[inc[1]][3], elist[inc[2]][3]
            ok_split = ((iv1 == iv_l && iv2 == iv_r) || (iv1 == iv_r && iv2 == iv_l))
            ok_split || return nothing
            push!(new_ids, nid); push!(new_kind, NODE_REASSORTMENT)
            push!(new_time, t_max - n_height[u]); push!(new_height, n_height[u])
            push!(new_deme, n_deme[u]); push!(new_label, "")
            push!(r_node, nid); push!(r_bp, xb); push!(r_h, n_height[u]); push!(r_d, n_deme[u])
        else
            return nothing
        end
    end

    e_l = Float64[]; e_r = Float64[]; e_p = Int[]; e_c = Int[]
    in_deg = zeros(Int, length(new_ids))
    for (p, c, ivs) in elist
        pn, cn = old_to_new[p], old_to_new[c]
        new_height[pn] > new_height[cn] + 1e-10 || return nothing
        in_deg[cn] += 1
        for (l, r) in ivs
            push!(e_l, l); push!(e_r, r); push!(e_p, pn); push!(e_c, cn)
        end
    end
    count(u -> in_deg[u] == 0, 1:length(new_ids)) == 1 || return nothing

    ts_new = TreeSequenceARG(
        L_seq, copy(demes), t_max,
        NodeTable(new_ids, new_kind, new_time, new_height, new_deme, new_label),
        EdgeTable(e_l, e_r, e_p, e_c),
        RecombinationTable(r_node, r_bp, r_h, r_d)
    )
    # Verify every marginal tree between breakpoints is valid and connects all samples
    bps = breakpoints(ts_new)
    for j in 1:(length(bps) - 1)
        mid = 0.5 * (bps[j] + bps[j + 1])
        try
            mt = marginal_tree(ts_new, mid)
            ntips(mt) == length(kept_samples) || return nothing
        catch
            return nothing
        end
    end
    return ts_new
end

# Extract grouped parent->child edges of a TreeSequenceARG
function _ts_grouped_edges(ts::TreeSequenceARG)::Vector{Tuple{Int, Int, _IvList}}
    # Preserve parallel edges between a coalescence parent and recombination child separately!
    # For a recombination child `c`, edges with `right <= bp` form branch 1 and `left >= bp` form branch 2.
    rec_bp = Dict(ts.recombinations.node_id[i] => ts.recombinations.breakpoint[i]
                  for i in eachindex(ts.recombinations.node_id))
    grouped = Dict{Tuple{Int, Int, Int}, _IvList}()
    for e in eachindex(ts.edges.left)
        p, c = ts.edges.parent[e], ts.edges.child[e]
        l, r = ts.edges.left[e], ts.edges.right[e]
        tag = haskey(rec_bp, c) ? (r <= rec_bp[c] + 1e-12 ? 1 : 2) : 0
        push!(get!(grouped, (p, c, tag), _IvList()), (l, r))
    end
    return Tuple{Int, Int, _IvList}[(k[1], k[2], _ivs_normalize(v)) for (k, v) in grouped]
end

# Bottom-up deterministic interval propagation given fixed topology & breakpoints
function _rebuild_ts_from_breakpoints(ts::TreeSequenceARG, new_bps::Dict{Int, Float64})::Union{Nothing, TreeSequenceARG}
    nn = length(ts.nodes.id)
    old_bp = Dict(ts.recombinations.node_id[i] => ts.recombinations.breakpoint[i]
                  for i in eachindex(ts.recombinations.node_id))
    # Build child -> parent routing list (for recomb nodes: ordered (p_left, p_right))
    parent_of_nonrec = zeros(Int, nn)
    rec_parents = Dict{Int, Tuple{Int, Int}}()
    for e in eachindex(ts.edges.left)
        p, c = ts.edges.parent[e], ts.edges.child[e]
        if ts.nodes.kind[c] == NODE_REASSORTMENT
            xb = old_bp[c]
            cur = get(rec_parents, c, (0, 0))
            if ts.edges.right[e] <= xb + 1e-12
                rec_parents[c] = (p, cur[2])
            else
                rec_parents[c] = (cur[1], p)
            end
        else
            parent_of_nonrec[c] = p
        end
    end

    # Propagate intervals in ascending node height order
    order = sortperm(ts.nodes.height)
    node_ivs = [_IvList() for _ in 1:nn]
    raw_edges = Tuple{Int, Int, _IvList}[]
    for u in order
        k = ts.nodes.kind[u]
        if k == NODE_SAMPLE
            node_ivs[u] = [(0.0, ts.sequence_length)]
            p = parent_of_nonrec[u]
            if p > 0
                push!(raw_edges, (p, u, copy(node_ivs[u])))
                node_ivs[p] = _ivs_union(node_ivs[p], node_ivs[u])
            end
        elseif k == NODE_COALESCENCE
            isempty(node_ivs[u]) && return nothing
            p = parent_of_nonrec[u]
            if p > 0
                push!(raw_edges, (p, u, copy(node_ivs[u])))
                node_ivs[p] = _ivs_union(node_ivs[p], node_ivs[u])
            end
        elseif k == NODE_REASSORTMENT
            (isempty(node_ivs[u]) || !haskey(new_bps, u) || !haskey(rec_parents, u)) && return nothing
            xb = new_bps[u]
            pL, pR = rec_parents[u]
            (pL > 0 && pR > 0) || return nothing
            ivL, ivR = _ivs_split(node_ivs[u], xb)
            (isempty(ivL) || isempty(ivR)) && return nothing
            push!(raw_edges, (pL, u, ivL))
            push!(raw_edges, (pR, u, ivR))
            node_ivs[pL] = _ivs_union(node_ivs[pL], ivL)
            node_ivs[pR] = _ivs_union(node_ivs[pR], ivR)
        end
    end

    ts_new = _canonicalize_ts(
        ts.sequence_length, ts.demes, ts.max_sample_time,
        ts.nodes.kind, ts.nodes.height, ts.nodes.deme, ts.nodes.label,
        raw_edges, new_bps
    )
    (ts_new !== nothing && length(ts_new.nodes.id) == nn && nreassortments(ts_new) == nreassortments(ts)) || return nothing
    return ts_new
end

# Operator 1: Continuous-genome internal node height slide
function _ts_propose_node_slide(ts::TreeSequenceARG, rng::AbstractRNG)
    nn = length(ts.nodes.id)
    internals = Int[i for i in 1:nn if ts.nodes.kind[i] != NODE_SAMPLE]
    isempty(internals) && return (nothing, 0.0)
    u = internals[rand(rng, 1:length(internals))]

    lo = 0.0
    hi = Inf
    for e in eachindex(ts.edges.left)
        if ts.edges.parent[e] == u
            lo = max(lo, ts.nodes.height[ts.edges.child[e]])
        end
        if ts.edges.child[e] == u
            hi = min(hi, ts.nodes.height[ts.edges.parent[e]])
        end
    end
    if !isfinite(hi)
        span = ts.nodes.height[u] - lo
        span > 1e-12 || return (nothing, 0.0)
        z = randn(rng) * 0.25
        new_h = lo + span * exp(z)
        log_hr = z
    else
        hi - lo > 1e-9 || return (nothing, 0.0)
        new_h = lo + rand(rng) * (hi - lo)
        log_hr = 0.0
    end

    nh = copy(ts.nodes.height); nh[u] = new_h
    nt = [ts.max_sample_time - h for h in nh]
    rh = [nh[nid] for nid in ts.recombinations.node_id]
    ts_new = TreeSequenceARG(
        ts.sequence_length, ts.demes, ts.max_sample_time,
        NodeTable(ts.nodes.id, ts.nodes.kind, nt, nh, ts.nodes.deme, ts.nodes.label),
        ts.edges,
        RecombinationTable(ts.recombinations.node_id, ts.recombinations.breakpoint, rh, ts.recombinations.deme)
    )
    return (ts_new, log_hr)
end

# Operator 2: Continuous-genome global height scale (heterochronous-safe)
function _ts_propose_global_scale(ts::TreeSequenceARG, rng::AbstractRNG; σ::Float64 = 0.08)
    z = randn(rng) * σ
    s = exp(z)
    nn = length(ts.nodes.id)
    n_int = count(k -> k != NODE_SAMPLE, ts.nodes.kind)
    n_int == 0 && return (nothing, 0.0)
    nh = Vector{Float64}(undef, nn)
    for i in 1:nn
        nh[i] = ts.nodes.kind[i] == NODE_SAMPLE ? ts.nodes.height[i] : s * ts.nodes.height[i]
        ts.nodes.kind[i] != NODE_SAMPLE && nh[i] <= 1e-12 && return (nothing, 0.0)
    end
    for e in eachindex(ts.edges.left)
        nh[ts.edges.parent[e]] - nh[ts.edges.child[e]] > 1e-10 || return (nothing, 0.0)
    end
    nt = [ts.max_sample_time - h for h in nh]
    rh = [nh[nid] for nid in ts.recombinations.node_id]
    ts_new = TreeSequenceARG(
        ts.sequence_length, ts.demes, ts.max_sample_time,
        NodeTable(ts.nodes.id, ts.nodes.kind, nt, nh, ts.nodes.deme, ts.nodes.label),
        ts.edges,
        RecombinationTable(ts.recombinations.node_id, ts.recombinations.breakpoint, rh, ts.recombinations.deme)
    )
    return (ts_new, n_int * z)
end

# Operator 3: Symmetric Breakpoint Shift (exact involution, log_hr == 0.0)
function _ts_propose_breakpoint_shift(ts::TreeSequenceARG, rng::AbstractRNG; δ_frac::Float64 = 0.10)
    nrec = nreassortments(ts)
    nrec == 0 && return (nothing, 0.0)
    ri = rand(rng, 1:nrec)
    nid = ts.recombinations.node_id[ri]
    x_old = ts.recombinations.breakpoint[ri]
    δ = δ_frac * ts.sequence_length
    x_new = x_old + (2.0 * rand(rng) - 1.0) * δ
    (0.0 < x_new < ts.sequence_length) || return (nothing, 0.0)

    new_bps = Dict(ts.recombinations.node_id[i] => ts.recombinations.breakpoint[i] for i in 1:nrec)
    new_bps[nid] = x_new
    ts_new = _rebuild_ts_from_breakpoints(ts, new_bps)
    ts_new === nothing && return (nothing, 0.0)

    # Verify exact reversibility back to ts
    rev_bps = copy(new_bps); rev_bps[nid] = x_old
    recon = _rebuild_ts_from_breakpoints(ts_new, rev_bps)
    (recon !== nothing && _ts_canonical_signature(recon) == _ts_canonical_signature(ts)) || return (nothing, 0.0)
    return (ts_new, 0.0)
end

# Helpers for Continuous-Genome Involution-Verified Add / Remove Recombination
function _ts_addable_edges(ts::TreeSequenceARG, rmap::RecombinationMap; span_mode::Symbol = :full_span)
    ge = _ts_grouped_edges(ts)
    out = Int[]
    for (i, (p, c, ivs)) in enumerate(ge)
        L_e = ts.nodes.height[p] - ts.nodes.height[c]
        if L_e > 1e-8 && !isempty(ivs) && Float64(_ivs_span_rate(ivs, rmap, span_mode)) > 0.0
            push!(out, i)
        end
    end
    return ge, out
end

function _ts_removable_recombinations(ts::TreeSequenceARG)
    ge = _ts_grouped_edges(ts)
    triples = Tuple{Int, Int, Int}[] # (r_id, drop_ge_idx, keep_ge_idx)
    for (i, k) in enumerate(ts.nodes.kind)
        k == NODE_REASSORTMENT || continue
        inc = Int[ei for (ei, (_, c, _)) in enumerate(ge) if c == i]
        length(inc) == 2 || continue
        p1, p2 = ge[inc[1]][1], ge[inc[2]][1]
        p1 == p2 && continue
        if ts.nodes.kind[p1] == NODE_COALESCENCE
            push!(triples, (i, inc[1], inc[2]))
        end
        if ts.nodes.kind[p2] == NODE_COALESCENCE
            push!(triples, (i, inc[2], inc[1]))
        end
    end
    return ge, triples
end

function _ts_strip_ivs_upward!(ivs_list::Vector{_IvList}, ge::Vector{Tuple{Int, Int, _IvList}},
                               start_node::Int, strip_l::Float64, strip_r::Float64)
    cur = start_node
    rem = _IvList([(strip_l, strip_r)])
    visited = Set{Int}()
    while !isempty(rem) && !(cur in visited)
        push!(visited, cur)
        # Subtract intervals still carried by any child of `cur`
        sib = _IvList()
        for (i, (p, _, _)) in enumerate(ge)
            p == cur && (sib = _ivs_union(sib, ivs_list[i]))
        end
        # rem = rem \ sib
        new_rem = _IvList()
        for (rl, rr) in rem
            cur_l = rl
            for (sl, sr) in sib
                sr <= cur_l + 1e-12 && continue
                sl >= rr - 1e-12 && break
                if sl > cur_l + 1e-12
                    push!(new_rem, (cur_l, min(sl, rr)))
                end
                cur_l = max(cur_l, sr)
                cur_l >= rr - 1e-12 && break
            end
            if cur_l < rr - 1e-12
                push!(new_rem, (cur_l, rr))
            end
        end
        rem = _ivs_normalize(new_rem)
        isempty(rem) && break
        moved = false
        for (i, (p, c, _)) in enumerate(ge)
            if c == cur && !isempty(ivs_list[i])
                # Subtract `rem` from ivs_list[i]
                old_iv = ivs_list[i]
                kept = _IvList()
                stripped = _IvList()
                for (al, ar) in old_iv
                    cur_l = al
                    for (rl, rr) in rem
                        rr <= cur_l + 1e-12 && continue
                        rl >= ar - 1e-12 && break
                        if rl > cur_l + 1e-12
                            push!(kept, (cur_l, min(rl, ar)))
                        end
                        ol = max(cur_l, rl); or = min(ar, rr)
                        or > ol + 1e-12 && push!(stripped, (ol, or))
                        cur_l = max(cur_l, rr)
                        cur_l >= ar - 1e-12 && break
                    end
                    cur_l < ar - 1e-12 && push!(kept, (cur_l, ar))
                end
                if !isempty(stripped)
                    ivs_list[i] = _ivs_normalize(kept)
                    cur = p
                    rem = _ivs_normalize(stripped)
                    moved = true
                    break
                end
            end
        end
        moved || break
    end
    return nothing
end

function _ts_add_ivs_upward!(ivs_list::Vector{_IvList}, ge::Vector{Tuple{Int, Int, _IvList}},
                             start_node::Int, add_ivs::_IvList)
    cur = start_node
    visited = Set{Int}()
    while !(cur in visited)
        push!(visited, cur)
        moved = false
        for (i, (p, c, _)) in enumerate(ge)
            if c == cur
                ivs_list[i] = _ivs_union(ivs_list[i], add_ivs)
                cur = p
                moved = true
                break
            end
        end
        moved || break
    end
    return nothing
end

function _ts_deterministic_remove(ts::TreeSequenceARG, ge::Vector{Tuple{Int, Int, _IvList}},
                                  r_id::Int, drop_idx::Int, keep_idx::Int)::Union{Nothing, TreeSequenceARG}
    ivs_list = [copy(x[3]) for x in ge]
    iv_drop = ivs_list[drop_idx]
    ivs_list[drop_idx] = _IvList()
    for (dl, dr) in iv_drop
        _ts_strip_ivs_upward!(ivs_list, ge, ge[drop_idx][1], dl, dr)
    end
    ivs_list[keep_idx] = _ivs_union(ivs_list[keep_idx], iv_drop)
    _ts_add_ivs_upward!(ivs_list, ge, ge[keep_idx][1], iv_drop)
    raw_edges = Tuple{Int, Int, _IvList}[(ge[i][1], ge[i][2], ivs_list[i]) for i in eachindex(ge)]
    rec_bps = Dict(ts.recombinations.node_id[i] => ts.recombinations.breakpoint[i]
                   for i in eachindex(ts.recombinations.node_id) if ts.recombinations.node_id[i] != r_id)
    return _canonicalize_ts(ts.sequence_length, ts.demes, ts.max_sample_time,
                            ts.nodes.kind, ts.nodes.height, ts.nodes.deme, ts.nodes.label,
                            raw_edges, rec_bps)
end

function _ts_deterministic_add(
    ts::TreeSequenceARG,
    ge::Vector{Tuple{Int, Int, _IvList}},
    e_idx::Int,
    h_rec::Float64,
    x_bp::Float64,
    move_left::Bool,
    h_coal::Float64,
    t_idx::Int
)::Union{Nothing, TreeSequenceARG}
    p_orig, c_orig, iv_orig = ge[e_idx]
    ivL, ivR = _ivs_split(iv_orig, x_bp)
    (isempty(ivL) || isempty(ivR)) && return nothing
    iv_move, iv_stay = move_left ? (ivL, ivR) : (ivR, ivL)

    nn = length(ts.nodes.id)
    in_deg = zeros(Int, nn)
    for (_, c, _) in ge; in_deg[c] += 1; end
    root_id = findfirst(u -> in_deg[u] == 0, 1:nn)
    root_id === nothing && return nothing

    n_kind = copy(ts.nodes.kind); n_height = copy(ts.nodes.height)
    n_deme = copy(ts.nodes.deme); n_label = copy(ts.nodes.label)
    r_id = nn + 1; u_id = nn + 2
    push!(n_kind, NODE_REASSORTMENT); push!(n_height, h_rec); push!(n_deme, 1); push!(n_label, "")
    push!(n_kind, NODE_COALESCENCE); push!(n_height, h_coal); push!(n_deme, 1); push!(n_label, "")

    raw_ge = copy(ge)
    ivs_list = [copy(x[3]) for x in ge]
    raw_ge[e_idx] = (p_orig, r_id, iv_stay)
    ivs_list[e_idx] = iv_stay
    for (ml, mr) in iv_move
        _ts_strip_ivs_upward!(ivs_list, raw_ge, p_orig, ml, mr)
    end
    push!(raw_ge, (r_id, c_orig, iv_orig)); push!(ivs_list, iv_orig)

    if t_idx > 0
        tp, tc, _ = raw_ge[t_idx]
        mt_orig = ivs_list[t_idx]
        isempty(mt_orig) && return nothing
        raw_ge[t_idx] = (tp, u_id, _ivs_union(mt_orig, iv_move))
        ivs_list[t_idx] = _ivs_union(mt_orig, iv_move)
        push!(raw_ge, (u_id, tc, mt_orig)); push!(ivs_list, mt_orig)
        push!(raw_ge, (u_id, r_id, iv_move)); push!(ivs_list, iv_move)
        _ts_add_ivs_upward!(ivs_list, raw_ge, tp, iv_move)
    else
        root_iv = _IvList()
        for (i, (p, _, _)) in enumerate(raw_ge)
            p == root_id && (root_iv = _ivs_union(root_iv, ivs_list[i]))
        end
        isempty(root_iv) && return nothing
        push!(raw_ge, (u_id, root_id, root_iv)); push!(ivs_list, root_iv)
        push!(raw_ge, (u_id, r_id, iv_move)); push!(ivs_list, iv_move)
    end

    final_edges = Tuple{Int, Int, _IvList}[(raw_ge[i][1], raw_ge[i][2], ivs_list[i]) for i in eachindex(raw_ge)]
    rec_bps = Dict(ts.recombinations.node_id[i] => ts.recombinations.breakpoint[i]
                   for i in eachindex(ts.recombinations.node_id))
    rec_bps[r_id] = x_bp
    return _canonicalize_ts(ts.sequence_length, ts.demes, ts.max_sample_time,
                            n_kind, n_height, n_deme, n_label, final_edges, rec_bps)
end

# Operator 4a: Continuous-genome Involution-Verified Add Recombination
function _ts_propose_add_recombination(
    ts::TreeSequenceARG, rmap::RecombinationMap, rng::AbstractRNG;
    λ_prop::Float64 = 0.25, span_mode::Symbol = :full_span
)
    ge, add_idxs = _ts_addable_edges(ts, rmap; span_mode = span_mode)
    isempty(add_idxs) && return (nothing, 0.0)
    n_add = length(add_idxs)
    e_idx = add_idxs[rand(rng, 1:n_add)]
    p_orig, c_orig, iv_orig = ge[e_idx]
    hc, hp = ts.nodes.height[c_orig], ts.nodes.height[p_orig]
    L_e = hp - hc
    L_e > 1e-8 || return (nothing, 0.0)
    h_rec = hc + rand(rng) * L_e

    R_e = Float64(_ivs_span_rate(iv_orig, rmap, span_mode))
    R_e > 0.0 || return (nothing, 0.0)
    x_bp = _sample_breakpoint_ivs(iv_orig, rmap, span_mode, rng)
    r_x = Float64(rate_at(rmap, x_bp))
    r_x > 0.0 || return (nothing, 0.0)
    move_left = rand(rng, Bool)

    dh = randexp(rng) / λ_prop
    h_coal = h_rec + dh
    log_q_dh = log(λ_prop) - λ_prop * dh
    any(h -> abs(h - h_coal) <= 1e-9 || abs(h - h_rec) <= 1e-9, ts.nodes.height) && return (nothing, 0.0)

    root_h = arg_height(ts)
    if h_coal < root_h
        targ_idxs = Int[i for (i, (p, c, _)) in enumerate(ge)
                        if i != e_idx && ts.nodes.height[c] < h_coal && ts.nodes.height[p] > h_coal]
        isempty(targ_idxs) && return (nothing, 0.0)
        n_targ = length(targ_idxs)
        t_idx = targ_idxs[rand(rng, 1:n_targ)]
    else
        n_targ = 1
        t_idx = 0
    end

    ts_new = _ts_deterministic_add(ts, ge, e_idx, h_rec, x_bp, move_left, h_coal, t_idx)
    ts_new === nothing && return (nothing, 0.0)
    (nreassortments(ts_new) == nreassortments(ts) + 1 &&
     length(ts_new.nodes.id) == length(ts.nodes.id) + 2) || return (nothing, 0.0)

    # Exact complete auxiliary-variable involution verification T(T(x, u)) == (x, u)
    ge_new, rem_new = _ts_removable_recombinations(ts_new)
    n_rem_new = length(rem_new)
    n_rem_new > 0 || return (nothing, 0.0)
    rev_t = nothing
    for trp in rem_new
        r_c, d_i, _ = trp
        if abs(ts_new.nodes.height[r_c] - h_rec) <= 1e-8 &&
           abs(ts_new.nodes.height[ge_new[d_i][1]] - h_coal) <= 1e-8 &&
           (ge_new[d_i][3][end][2] <= x_bp + 1e-12) == move_left
            rev_t = trp
            break
        end
    end
    rev_t === nothing && return (nothing, 0.0)
    recon = _ts_deterministic_remove(ts_new, ge_new, rev_t[1], rev_t[2], rev_t[3])
    (recon !== nothing && _ts_canonical_signature(recon) == _ts_canonical_signature(ts)) || return (nothing, 0.0)

    log_q_fwd = -log(n_add) - log(L_e) + log(r_x / R_e) - log(2.0) + log_q_dh - log(n_targ)
    log_q_rev = -log(n_rem_new)
    return (ts_new, log_q_rev - log_q_fwd)
end

# Operator 4b: Continuous-genome Involution-Verified Remove Recombination
function _ts_propose_remove_recombination(
    ts::TreeSequenceARG, rmap::RecombinationMap, rng::AbstractRNG;
    λ_prop::Float64 = 0.25, span_mode::Symbol = :full_span
)
    ge, rem_triples = _ts_removable_recombinations(ts)
    isempty(rem_triples) && return (nothing, 0.0)
    n_rem = length(rem_triples)
    r_id, drop_idx, keep_idx = rem_triples[rand(rng, 1:n_rem)]

    p_drop = ge[drop_idx][1]
    p_keep = ge[keep_idx][1]
    h_rec = ts.nodes.height[r_id]
    h_coal = ts.nodes.height[p_drop]
    hp_keep = ts.nodes.height[p_keep]
    ch_ge_idx = findfirst(e -> e[1] == r_id, ge)
    ch_ge_idx === nothing && return (nothing, 0.0)
    hc_orig = ts.nodes.height[ge[ch_ge_idx][2]]
    dh = h_coal - h_rec
    dh > 0.0 || return (nothing, 0.0)

    r_row = findfirst(==(r_id), ts.recombinations.node_id)
    r_row === nothing && return (nothing, 0.0)
    x_bp = ts.recombinations.breakpoint[r_row]
    r_x = Float64(rate_at(rmap, x_bp))
    r_x > 0.0 || return (nothing, 0.0)
    move_left = ge[drop_idx][3][end][2] <= x_bp + 1e-12

    ts_new = _ts_deterministic_remove(ts, ge, r_id, drop_idx, keep_idx)
    ts_new === nothing && return (nothing, 0.0)
    (nreassortments(ts_new) == nreassortments(ts) - 1 &&
     length(ts_new.nodes.id) == length(ts.nodes.id) - 2) || return (nothing, 0.0)

    L_merged = hp_keep - hc_orig
    L_merged > 1e-8 || return (nothing, 0.0)
    ge_new, add_new = _ts_addable_edges(ts_new, rmap; span_mode = span_mode)
    n_add_new = length(add_new)
    n_add_new > 0 || return (nothing, 0.0)

    e_pos = findfirst(i -> begin
        p, c, _ = ge_new[i]
        abs(ts_new.nodes.height[c] - hc_orig) <= 1e-8 && abs(ts_new.nodes.height[p] - hp_keep) <= 1e-8
    end, add_new)
    e_pos === nothing && return (nothing, 0.0)
    merged_i = add_new[e_pos]
    iv_m = ge_new[merged_i][3]
    _ivs_contains_breakpoint(iv_m, x_bp, span_mode) || return (nothing, 0.0)
    R_merged = Float64(_ivs_span_rate(iv_m, rmap, span_mode))
    R_merged > 0.0 || return (nothing, 0.0)

    root_h_new = arg_height(ts_new)
    abs(h_coal - root_h_new) <= 1e-9 && return (nothing, 0.0)
    sig_orig = _ts_canonical_signature(ts)
    if h_coal < root_h_new
        targ_new = Int[i for (i, (p, c, _)) in enumerate(ge_new)
                       if i != merged_i && ts_new.nodes.height[c] < h_coal && ts_new.nodes.height[p] > h_coal]
        n_targ_new = length(targ_new)
        n_targ_new >= 1 || return (nothing, 0.0)
        matched = 0
        for ti in targ_new
            recon = _ts_deterministic_add(ts_new, ge_new, merged_i, h_rec, x_bp, move_left, h_coal, ti)
            if recon !== nothing && _ts_canonical_signature(recon) == sig_orig
                matched = ti; break
            end
        end
        matched > 0 || return (nothing, 0.0)
    else
        n_targ_new = 1
        recon = _ts_deterministic_add(ts_new, ge_new, merged_i, h_rec, x_bp, move_left, h_coal, 0)
        (recon !== nothing && _ts_canonical_signature(recon) == sig_orig) || return (nothing, 0.0)
    end

    log_q_dh = log(λ_prop) - λ_prop * dh
    log_q_fwd = -log(n_rem)
    log_q_rev = -log(n_add_new) - log(L_merged) + log(r_x / R_merged) - log(2.0) + log_q_dh - log(n_targ_new)
    return (ts_new, log_q_rev - log_q_fwd)
end

"""
    run_tree_sequence_mcmc(init_ts, aln, model_builder, logprior_fn, θ_init, μ_init; rmap=RecombinationMap(init_ts.sequence_length), ...)

Joint Bayesian reversible-jump MCMC over continuous-genome `(TreeSequenceARG, θ, μ)` targeting:

    p(TS, θ, μ | D) ∝ p(D | TS, μ) * p_ReassortSC(TS | θ, rmap) * p(θ, μ)

Combines Node Height Slide, Global Height Scale, symmetric Breakpoint Shift, involution-verified
Add/Remove Recombination, and epidemic `θ` updates (supporting `θ_sampler = :rw` or gradient-based
`θ_sampler = :hmc` via `ForwardDiff`). Pass `aln = nothing` for prior-only calibration!
"""
function run_tree_sequence_mcmc(
    init_ts::TreeSequenceARG,
    aln::Union{Nothing, Alignment},
    model_builder::Function,
    logprior_fn::Function,
    θ_init::AbstractVector{<:Real},
    μ_init::Real = 1e-3;
    rmap::RecombinationMap = RecombinationMap(init_ts.sequence_length),
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    span_mode::Symbol = :full_span,
    survival_feedback::Symbol = :none,
    θ_sampler::Symbol = :rw,
    hmc_step_size::Float64 = 0.05,
    hmc_nleapfrog::Int = 4,
    nsteps::Int = 1000,
    burnin::Int = 300,
    thin::Int = 5,
    nsub::Int = 2,
    param_step::Float64 = 0.08,
    μ_step::Float64 = 0.05,
    λ_prop::Float64 = 0.25,
    fix_μ::Bool = true,
    rng::AbstractRNG = Random.default_rng()
)
    ts = init_ts
    θ = Float64.(collect(θ_init))
    d = length(θ)
    log_μ = log(Float64(μ_init))
    pat_cache = aln === nothing ? nothing : Dict{UnitRange{Int}, SitePatterns}()

    _eval_arg(t::TreeSequenceARG, θv) =
        tree_sequence_sc_logpdf(t, model_builder(θv), rmap; nsub = nsub, span_mode = span_mode,
                                survival_feedback = survival_feedback)
    _eval_seq(t::TreeSequenceARG, lμ::Float64) =
        aln === nothing ? 0.0 : tree_sequence_sequence_loglik(t, aln, exp(lμ); model = model, gamma = gamma,
                                                              pattern_cache = pat_cache)

    ll_seq = _eval_seq(ts, log_μ)
    ll_arg = Float64(_eval_arg(ts, θ))
    lp_par = Float64(logprior_fn(θ))
    (isfinite(ll_seq) && isfinite(ll_arg) && isfinite(lp_par)) ||
        error("Initial TreeSequence MCMC state has non-finite log-density (seq=$ll_seq, arg=$ll_arg, prior=$lp_par)")

    n_saved = (nsteps - burnin) ÷ thin
    θ_trace = Matrix{Float64}(undef, max(0, n_saved), d)
    μ_trace = Vector{Float64}(undef, max(0, n_saved))
    nrec_trace = Vector{Int}(undef, max(0, n_saved))
    height_trace = Vector{Float64}(undef, max(0, n_saved))
    ll_seq_trace = Vector{Float64}(undef, max(0, n_saved))
    ll_arg_trace = Vector{Float64}(undef, max(0, n_saved))

    acc_counts = Dict(:slide => 0, :scale => 0, :bp_shift => 0, :add => 0, :rem => 0, :param => 0)
    prop_counts = Dict(:slide => 0, :scale => 0, :bp_shift => 0, :add => 0, :rem => 0, :param => 0)
    save_i = 0

    for step in 1:nsteps
        u_op = rand(rng)
        if u_op < 0.24
            prop_counts[:slide] += 1
            ts_p, log_hr = _ts_propose_node_slide(ts, rng)
            if ts_p !== nothing
                ls_p = _eval_seq(ts_p, log_μ)
                la_p = isfinite(ls_p) ? Float64(_eval_arg(ts_p, θ)) : -Inf
                log_α = (ls_p + la_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    ts = ts_p; ll_seq = ls_p; ll_arg = la_p; acc_counts[:slide] += 1
                end
            end
        elseif u_op < 0.34
            prop_counts[:scale] += 1
            ts_p, log_hr = _ts_propose_global_scale(ts, rng)
            if ts_p !== nothing
                ls_p = _eval_seq(ts_p, log_μ)
                la_p = isfinite(ls_p) ? Float64(_eval_arg(ts_p, θ)) : -Inf
                log_α = (ls_p + la_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    ts = ts_p; ll_seq = ls_p; ll_arg = la_p; acc_counts[:scale] += 1
                end
            end
        elseif u_op < 0.48
            prop_counts[:bp_shift] += 1
            ts_p, log_hr = _ts_propose_breakpoint_shift(ts, rng)
            if ts_p !== nothing
                ls_p = _eval_seq(ts_p, log_μ)
                la_p = isfinite(ls_p) ? Float64(_eval_arg(ts_p, θ)) : -Inf
                log_α = (ls_p + la_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    ts = ts_p; ll_seq = ls_p; ll_arg = la_p; acc_counts[:bp_shift] += 1
                end
            end
        elseif u_op < 0.64
            prop_counts[:add] += 1
            ts_p, log_hr = _ts_propose_add_recombination(ts, rmap, rng; λ_prop = λ_prop, span_mode = span_mode)
            if ts_p !== nothing
                ls_p = _eval_seq(ts_p, log_μ)
                la_p = isfinite(ls_p) ? Float64(_eval_arg(ts_p, θ)) : -Inf
                log_α = (ls_p + la_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    ts = ts_p; ll_seq = ls_p; ll_arg = la_p; acc_counts[:add] += 1
                end
            end
        elseif u_op < 0.80
            prop_counts[:rem] += 1
            ts_p, log_hr = _ts_propose_remove_recombination(ts, rmap, rng; λ_prop = λ_prop, span_mode = span_mode)
            if ts_p !== nothing
                ls_p = _eval_seq(ts_p, log_μ)
                la_p = isfinite(ls_p) ? Float64(_eval_arg(ts_p, θ)) : -Inf
                log_α = (ls_p + la_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    ts = ts_p; ll_seq = ls_p; ll_arg = la_p; acc_counts[:rem] += 1
                end
            end
        else
            prop_counts[:param] += 1
            if θ_sampler === :hmc && fix_μ
                # Exact HMC-within-Gibbs step on θ holding ts fixed
                θ_new, la_new, lp_new, accepted = _hmc_gibbs_step(
                    x -> _eval_arg(ts, x) + logprior_fn(x),
                    θ, ll_arg + lp_par, hmc_step_size, hmc_nleapfrog, rng
                )
                if accepted
                    θ = θ_new
                    lp_par = Float64(logprior_fn(θ))
                    ll_arg = la_new - lp_par
                    acc_counts[:param] += 1
                end
            else
                θ_p = copy(θ)
                θ_p[rand(rng, 1:d)] += randn(rng) * param_step
                lμ_p = fix_μ ? log_μ : (log_μ + randn(rng) * μ_step)
                lp_p = Float64(logprior_fn(θ_p))
                if isfinite(lp_p)
                    ls_p = fix_μ ? ll_seq : _eval_seq(ts, lμ_p)
                    la_p = try Float64(_eval_arg(ts, θ_p)) catch; -Inf end
                    log_α = (ls_p + la_p + lp_p) - (ll_seq + ll_arg + lp_par)
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        θ = θ_p; log_μ = lμ_p; ll_seq = ls_p; ll_arg = la_p; lp_par = lp_p
                        acc_counts[:param] += 1
                    end
                end
            end
        end

        if step > burnin && (step - burnin) % thin == 0
            save_i += 1
            if save_i <= n_saved
                @inbounds for j in 1:d; θ_trace[save_i, j] = θ[j]; end
                μ_trace[save_i] = exp(log_μ)
                nrec_trace[save_i] = nreassortments(ts)
                height_trace[save_i] = arg_height(ts)
                ll_seq_trace[save_i] = ll_seq
                ll_arg_trace[save_i] = ll_arg
            end
        end
    end

    acc_rates = Dict(k => prop_counts[k] > 0 ? acc_counts[k] / prop_counts[k] : 0.0 for k in keys(acc_counts))
    return (
        final_ts = ts,
        θ_trace = θ_trace,
        μ_trace = μ_trace,
        nrec_trace = nrec_trace,
        height_trace = height_trace,
        ll_seq_trace = ll_seq_trace,
        ll_arg_trace = ll_arg_trace,
        accept_rates = acc_rates,
        accept_counts = acc_counts,
        proposal_counts = prop_counts
    )
end
