# ==============================================================================
# reassort_sc.jl
# End-to-end ForwardDiff-differentiable Structured Epidemic Coalescent with
# Co-Infection & Reassortment (`ReassortSC`) log-likelihoods, plus matched
# Single-Tree Volz SC and Constant-Rate CoalRe (with exact closed-form profile
# MLE over constant ρ) baselines.
# ==============================================================================

struct _ARGEvent
    height::Float64
    kind::ARGNodeKind
    node_id::Int
end

# Precompute child-edge and parent-edge adjacency lists for a ReassortmentARG
function _arg_adjacency(arg::ReassortmentARG)
    nn = length(arg.nodes)
    in_edges = [ARGEdge[] for _ in 1:nn]   # edges entering node from past (parent -> node)
    out_edges = [ARGEdge[] for _ in 1:nn]  # edges leaving node to present (node -> child)
    for e in arg.edges
        push!(out_edges[e.parent], e)
        push!(in_edges[e.child], e)
    end
    return in_edges, out_edges
end

# Build chronologically ascending (in backward height) event schedule for `arg`
function _arg_events(arg::ReassortmentARG)
    evs = _ARGEvent[]
    sizehint!(evs, length(arg.nodes))
    for n in arg.nodes
        if n.kind == NODE_SAMPLE || n.kind == NODE_COALESCENCE || n.kind == NODE_REASSORTMENT
            push!(evs, _ARGEvent(n.height, n.kind, n.id))
        end
    end
    # Sort by height ascending; ties broken: SAMPLE before COALESCENCE before REASSORTMENT
    sort!(evs; by = e -> (e.height, Int(e.kind), e.node_id))
    return evs
end

# Compute effective (non-MRCA) segment count on `mask` given active segment counts
@inline function _effective_seg_count(mask::UInt64, seg_counts::Vector{Int}, nseg::Int, all_sampled::Bool)::Int
    if !all_sampled
        return count_ones(mask)
    end
    c = 0
    for s in 1:nseg
        if (mask & segment_bit(s)) != UInt64(0) && seg_counts[s] > 1
            c += 1
        end
    end
    return c
end

# Single RK4 step for Volz backward lineage-state ODE dp/dh for a vector of active deme vectors.
# `survival_feedback`:
#   - `:none`: pure Volz backward migration+transmission ODE `dp/dh = B p`
#   - `:splitting`: exact single-lineage splitting-survival conditioning `-w_i p_k (ρ_k - pᵀ ρ)`
#   - `:full`: product-closure splitting + coalescent survival conditioning
#     `-p_k [w_i (ρ_k - pᵀ ρ) + (b_{i,k} - pᵀ b_i)]`, where `b_{i,k} = ∑_{j ≠ i} (M p_j)_k`.
function _volz_rk4_step!(
    p_vecs::Vector{Vector{T}},
    eff_s::Vector{Int},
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
                # Column generator B[k, l] = backward transition rate l -> k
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
    w_vec = Float64[eff_s[i] >= 2 ? (1.0 - ldexp(1.0, 1 - eff_s[i])) : 0.0 for i in 1:n_act]

    function _system_rhs(B::Matrix{T}, M::Matrix{T}, R::Vector{T}, ps::Vector{Vector{T}})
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
            if use_split_fb && w_vec[i] > 0.0
                ρ_bar = zero(T)
                for l in 1:m
                    ρ_bar += p[l] * R[l]
                end
                wi = T(w_vec[i])
                for k in 1:m
                    dp[k] -= wi * p[k] * (R[k] - ρ_bar)
                end
            end
            if use_coal_fb && n_act > 1
                # b_{i,k} = (M * (A - p_i))_k
                b = Vector{T}(undef, m)
                b_bar = zero(T)
                for k in 1:m
                    bk = zero(T)
                    for l in 1:m
                        bk += M[k, l] * (A[l] - p[l])
                    end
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

    k1 = _system_rhs(B1, M1, R1, p_vecs)
    p2 = [p_vecs[i] .+ (0.5 * dh) .* k1[i] for i in 1:n_act]
    k2 = _system_rhs(B2, M2, R2, p2)
    p3 = [p_vecs[i] .+ (0.5 * dh) .* k2[i] for i in 1:n_act]
    k3 = _system_rhs(B2, M2, R2, p3)
    p4 = [p_vecs[i] .+ dh .* k3[i] for i in 1:n_act]
    k4 = _system_rhs(B4, M4, R4, p4)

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
            for j in 1:m
                p[j] = p_new[j] * inv_s
            end
        end
    end
    return nothing
end

# Instantaneous coalescent + reassortment hazard given active state vectors and effective seg counts
function _instant_hazards(
    p_vecs::Vector{Vector{T}},
    eff_s::Vector{Int},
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
        # Precompute total lineage occupancy vector A[k] = sum_i p_i[k]
        # sum_{i<j} p_i' M p_j = 0.5 * (A' M A - sum_i p_i' M p_i) — O(n_act * m^2) instead of O(n_act^2 * m^2)!
        A = zeros(T, m)
        for i in 1:n_act
            @inbounds for k in 1:m
                A[k] += p_vecs[i][k]
            end
        end
        # Symmetric pairwise coalescent rate matrix M[k,l] = (F[k,l] + F[l,k]) / (Y[k]*Y[l])
        M = Matrix{T}(undef, m, m)
        for k in 1:m
            Yk = max(Y[k], T(1e-9))
            for l in 1:m
                Yl = max(Y[l], T(1e-9))
                M[k, l] = (F[k, l] + F[l, k]) / (Yk * Yl)
            end
        end
        quad_A = zero(T)
        for k in 1:m, l in 1:m
            quad_A += A[k] * M[k, l] * A[l]
        end
        quad_self = zero(T)
        for i in 1:n_act
            pi = p_vecs[i]
            for k in 1:m, l in 1:m
                quad_self += pi[k] * M[k, l] * pi[l]
            end
        end
        λ_coal = T(0.5) * max(zero(T), quad_A - quad_self)
    end

    λ_rec = zero(T)
    for i in 1:n_act
        s = eff_s[i]
        if s >= 2
            split_prob = 1.0 - ldexp(1.0, 1 - s)
            if const_rho !== nothing
                λ_rec += T(split_prob) * const_rho
            elseif m == 1
                λ_rec += T(split_prob) * R[1]
            else
                ri = zero(T)
                pi = p_vecs[i]
                for k in 1:m
                    ri += pi[k] * R[k]
                end
                λ_rec += T(split_prob) * ri
            end
        end
    end

    return λ_coal, λ_rec
end

"""
    reassort_sc_logpdf(arg::ReassortmentARG, traj::TFGYC{T}; nsub=4, const_rho=nothing, return_details=false) -> T

Evaluate the exact **Structured Epidemic Coalescent with Co-Infection & Reassortment
(`ReassortSC`)** log-likelihood of `arg` under demographic trajectory `traj`.

Fully `ForwardDiff`-differentiable with respect to all parameters inside `traj` (and `const_rho`).

- When `const_rho === nothing` (default): uses the time-varying, prevalence-coupled,
  deme-specific co-infection reassortment hazards `traj.Rs[k]` with the **hard physical
  co-location constraint** at every reassortment node (both parental lineages inherit the
  posterior co-infection deme distribution `p_rec[k] ∝ p_child[k] * ρ_k(h)`).
- When `const_rho !== nothing`: evaluates the matched **constant-rate `CoalRe`** baseline
  with spatially and temporally uniform reassortment rate `const_rho` (same demographic
  coalescent trajectory `F, G, Y`).
- Set `return_details = true` to return a `NamedTuple` containing `(loglik, coal_loglik,
  rec_loglik, rec_exposure, node_posteriors)`.
"""
function reassort_sc_logpdf(
    arg::ReassortmentARG,
    traj::TFGYC{T};
    nsub::Int = 4,
    const_rho::Union{Nothing, Real} = nothing,
    include_survival_feedback::Bool = false,
    survival_feedback::Symbol = :none,
    return_details::Bool = false
) where {T<:Real}
    fb_mode = survival_feedback === :none && include_survival_feedback ? :splitting : survival_feedback
    fb_mode in (:none, :splitting, :full) ||
        throw(ArgumentError("survival_feedback must be :none, :splitting, or :full"))
    RT = const_rho === nothing ? T : promote_type(T, typeof(const_rho))
    crho = const_rho === nothing ? nothing : RT(const_rho)

    m = ndemes(traj)
    nseg = arg.nsegments
    _, out_edges = _arg_adjacency(arg)
    evs = _arg_events(arg)
    ns_total = nsamples(arg)

    # Map edge-key (child_node_id, edge_mask) -> index in active vectors
    # Because a reassortment node spawns TWO upward edges with distinct masks from the SAME node_id,
    # indexing active lineages by `(source_node_id, mask)` uniquely identifies every active branch!
    active_keys = Tuple{Int, UInt64}[]
    p_vecs = Vector{Vector{RT}}()
    seg_counts = zeros(Int, nseg)
    seen_samples = 0

    coal_ll = zero(RT)
    rec_ll = zero(RT)
    rec_exposure = zero(RT)   # ∫ ∑_{i: s_i >= 2} (1 - 2^(1 - s_i)) dh (for exact CoalRe MLE!)
    node_posteriors = return_details ? Dict{Int, Vector{Float64}}() : nothing

    prev_h = evs[1].height
    eps_rate = RT(1e-300)

    # Lift traj if RT != T (only occurs when const_rho is a Dual while traj is Float64)
    traj_RT = RT === T ? traj : TFGYC{RT}(
        traj.times, traj.heights,
        [RT.(F) for F in traj.Fs], [RT.(G) for G in traj.Gs],
        [RT.(Y) for Y in traj.Ys], [RT.(D) for D in traj.Ds],
        [RT.(R) for R in traj.Rs], [RT.(I2) for I2 in traj.I2s],
        [RT.(S) for S in traj.Ss], traj.demes
    )

    for ev in evs
        h_curr = ev.height
        dh_tot = h_curr - prev_h

        # 1. Integrate survival hazards and backward Volz lineage states over [prev_h, h_curr]
        if dh_tot > 0.0 && !isempty(active_keys)
            all_sampled = (seen_samples == ns_total)
            eff_s = Int[_effective_seg_count(k[2], seg_counts, nseg, all_sampled) for k in active_keys]

            # Exposure for constant-rate CoalRe exact MLE
            split_sum = 0.0
            for s in eff_s
                if s >= 2
                    split_sum += 1.0 - ldexp(1.0, 1 - s)
                end
            end
            rec_exposure += RT(split_sum * dh_tot)

            # Sub-step trapezoidal integration + RK4 state propagation
            nsteps = max(nsub, ceil(Int, dh_tot / max(1e-6, (traj.heights[end] / 200.0))))
            dt = dh_tot / nsteps
            h_sub = prev_h
            λc0, λr0 = _instant_hazards(p_vecs, eff_s, traj_RT, h_sub, crho)
            for _ in 1:nsteps
                if m > 1
                    _volz_rk4_step!(p_vecs, eff_s, traj_RT, h_sub, dt;
                                    survival_feedback = fb_mode,
                                    const_rho = crho)
                end
                h_next = h_sub + dt
                λc1, λr1 = _instant_hazards(p_vecs, eff_s, traj_RT, h_next, crho)
                coal_ll -= RT(0.5 * dt) * (λc0 + λc1)
                rec_ll -= RT(0.5 * dt) * (λr0 + λr1)
                h_sub = h_next
                λc0, λr0 = λc1, λr1
            end
        end
        prev_h = h_curr

        # 2. Process discrete event at h_curr
        node = arg.nodes[ev.node_id]

        if ev.kind == NODE_SAMPLE
            seen_samples += 1
            p_init = zeros(RT, m)
            if 1 <= node.deme <= m
                p_init[node.deme] = one(RT)
            else
                fill!(p_init, one(RT) / RT(m))
            end
            push!(active_keys, (node.id, node.mask))
            push!(p_vecs, p_init)
            for s in 1:nseg
                if (node.mask & segment_bit(s)) != UInt64(0)
                    seg_counts[s] += 1
                end
            end

        elseif ev.kind == NODE_COALESCENCE
            ch = out_edges[node.id]
            length(ch) == 2 || error("Coalescence node $(node.id) expected 2 child edges, got $(length(ch))")
            k1 = (ch[1].child, ch[1].mask)
            k2 = (ch[2].child, ch[2].mask)
            idx1 = findfirst(==(k1), active_keys)
            idx2 = findfirst(==(k2), active_keys)
            (idx1 !== nothing && idx2 !== nothing) ||
                error("Missing active child lineage at coalescence node $(node.id): $k1, $k2")

            p1 = p_vecs[idx1]
            p2 = p_vecs[idx2]
            F, _, Y, _ = eval_tfgyc(traj_RT, h_curr)

            if m == 1
                Y1 = max(Y[1], RT(1e-9))
                rate_ij = RT(2) * F[1, 1] / (Y1 * Y1)
                coal_ll += log(max(rate_ij, eps_rate))
                p_parent = RT[one(RT)]
            else
                # Ordered parent state contributions: k is parent, l is child
                w_parent = zeros(RT, m)
                rate_ij = zero(RT)
                for k in 1:m
                    Yk = max(Y[k], RT(1e-9))
                    wk = zero(RT)
                    for l in 1:m
                        Yl = max(Y[l], RT(1e-9))
                        contrib = (p1[k] * p2[l] + p2[k] * p1[l]) * (F[k, l] / (Yk * Yl))
                        wk += contrib
                    end
                    w_parent[k] = wk
                    rate_ij += wk
                end
                coal_ll += log(max(rate_ij, eps_rate))
                p_parent = rate_ij > eps_rate ? (w_parent ./ rate_ij) : fill(one(RT) / RT(m), m)
            end

            if return_details
                node_posteriors[node.id] = Float64.(ForwardDiff.value.(p_parent))
            end

            # Update segment counts
            overlap = ch[1].mask & ch[2].mask
            for s in 1:nseg
                if (overlap & segment_bit(s)) != UInt64(0)
                    seg_counts[s] -= 1
                end
            end

            # Remove idx1 and idx2 (higher index first)
            hi, lo = idx1 > idx2 ? (idx1, idx2) : (idx2, idx1)
            deleteat!(active_keys, hi); deleteat!(p_vecs, hi)
            deleteat!(active_keys, lo); deleteat!(p_vecs, lo)

            union_m = ch[1].mask | ch[2].mask
            push!(active_keys, (node.id, union_m))
            push!(p_vecs, p_parent)

        elseif ev.kind == NODE_REASSORTMENT
            ch = out_edges[node.id]
            length(ch) == 1 || error("Reassortment node $(node.id) expected 1 child edge, got $(length(ch))")
            kc = (ch[1].child, ch[1].mask)
            idxc = findfirst(==(kc), active_keys)
            idxc !== nothing || error("Missing active child lineage at reassortment node $(node.id): $kc")

            m_left = node.left_mask
            m_right = node.right_mask
            if m_left == UInt64(0) || m_right == UInt64(0)
                parent_edges = ARGEdge[e for e in arg.edges if e.child == node.id]
                length(parent_edges) == 2 ||
                    error("Reassortment node $(node.id) missing split masks and has $(length(parent_edges)) parent edges")
                m_left = parent_edges[1].mask
                m_right = parent_edges[2].mask
            end

            all_sampled = (seen_samples == ns_total)
            sc = _effective_seg_count(ch[1].mask, seg_counts, nseg, all_sampled)
            if sc < 2
                # Zero-probability ghost reassortment above a segment's MRCA
                return return_details ? (
                    loglik = RT(-Inf), coal_loglik = coal_ll, rec_loglik = RT(-Inf),
                    rec_exposure = rec_exposure, node_posteriors = node_posteriors
                ) : RT(-Inf)
            end

            # Specific unordered bipartition probability = 2^(1 - sc)
            part_prob = ldexp(1.0, 1 - sc)
            pc = p_vecs[idxc]

            if crho !== nothing
                # Constant-rate CoalRe: spatially uniform ρ, no co-location state reweighting
                rate_split = RT(part_prob) * crho
                rec_ll += log(max(rate_split, eps_rate))
                p_rec = copy(pc)
            elseif m == 1
                _, _, _, R = eval_tfgyc(traj_RT, h_curr)
                rate_split = RT(part_prob) * R[1]
                rec_ll += log(max(rate_split, eps_rate))
                p_rec = RT[one(RT)]
            else
                # Hard physical co-location constraint: split occurs in deme k with weight p_c[k] * ρ_k(h)
                _, _, _, R = eval_tfgyc(traj_RT, h_curr)
                w_rec = Vector{RT}(undef, m)
                tot_rho = zero(RT)
                for k in 1:m
                    wk = pc[k] * R[k]
                    w_rec[k] = wk
                    tot_rho += wk
                end
                rate_split = RT(part_prob) * tot_rho
                rec_ll += log(max(rate_split, eps_rate))
                p_rec = tot_rho > eps_rate ? (w_rec ./ tot_rho) : copy(pc)
            end

            if return_details
                node_posteriors[node.id] = Float64.(ForwardDiff.value.(p_rec))
            end

            # Replace child branch with TWO parent branches BOTH carrying p_rec (co-located!)
            active_keys[idxc] = (node.id, m_left)
            p_vecs[idxc] = copy(p_rec)
            push!(active_keys, (node.id, m_right))
            push!(p_vecs, copy(p_rec))
        end
    end

    # Right-censored survival integral from last event up to horizon_height (if > 1 lineage still active)
    h_end = min(arg.horizon_height, traj.heights[end])
    dh_tail = h_end - prev_h
    if dh_tail > 1e-12 && length(active_keys) > 1
        all_sampled = (seen_samples == ns_total)
        eff_s = Int[_effective_seg_count(k[2], seg_counts, nseg, all_sampled) for k in active_keys]
        split_sum = 0.0
        for s in eff_s
            if s >= 2
                split_sum += 1.0 - ldexp(1.0, 1 - s)
            end
        end
        rec_exposure += RT(split_sum * dh_tail)
        nsteps = max(nsub, ceil(Int, dh_tail / max(1e-6, (traj.heights[end] / 200.0))))
        dt = dh_tail / nsteps
        h_sub = prev_h
        λc0, λr0 = _instant_hazards(p_vecs, eff_s, traj_RT, h_sub, crho)
        for _ in 1:nsteps
            if m > 1
                _volz_rk4_step!(p_vecs, eff_s, traj_RT, h_sub, dt;
                                survival_feedback = fb_mode,
                                const_rho = crho)
            end
            h_next = h_sub + dt
            λc1, λr1 = _instant_hazards(p_vecs, eff_s, traj_RT, h_next, crho)
            coal_ll -= RT(0.5 * dt) * (λc0 + λc1)
            rec_ll -= RT(0.5 * dt) * (λr0 + λr1)
            h_sub = h_next
            λc0, λr0 = λc1, λr1
        end
    end

    total_ll = coal_ll + rec_ll
    if return_details
        return (
            loglik = total_ll,
            coal_loglik = coal_ll,
            rec_loglik = rec_ll,
            rec_exposure = rec_exposure,
            node_posteriors = node_posteriors
        )
    end
    return total_ll
end

"""
    constant_coalre_logpdf(arg::ReassortmentARG, traj::TFGYC, ρ_const::Real; nsub=4)

Evaluate the constant-rate `CoalRe` baseline log-likelihood using the demographic trajectory
`(F, G, Y)` from `traj` and a constant reassortment rate `ρ_const`.
"""
constant_coalre_logpdf(arg::ReassortmentARG, traj::TFGYC, ρ_const::Real; nsub::Int = 4) =
    reassort_sc_logpdf(arg, traj; nsub = nsub, const_rho = ρ_const)

"""
    profile_constant_coalre_logpdf(arg::ReassortmentARG, traj::TFGYC; nsub=4) -> (loglik, ρ_mle)

Evaluate the exact **profile maximum log-likelihood** of constant-rate `CoalRe` over all
`ρ_const > 0` in closed form: `ρ_mle = nreassortments(arg) / exposure`!
"""
function profile_constant_coalre_logpdf(arg::ReassortmentARG, traj::TFGYC{T}; nsub::Int = 4) where {T<:Real}
    det1 = reassort_sc_logpdf(arg, traj; nsub = nsub, const_rho = one(T), return_details = true)
    nrec = nreassortments(arg)
    exp_t = det1.rec_exposure
    if nrec == 0
        # Supremum as ρ -> 0+ gives rec_ll -> 0
        return (loglik = det1.coal_loglik, ρ_mle = zero(T))
    end
    ρ_mle = T(nrec) / max(exp_t, T(1e-12))
    ll = reassort_sc_logpdf(arg, traj; nsub = nsub, const_rho = ρ_mle)
    return (loglik = ll, ρ_mle = ρ_mle)
end

"""
    single_tree_sc_logpdf(tree::MarginalTimeTree, traj::TFGYC{T}; nsub=4, return_details=false) -> T
    single_tree_sc_logpdf(arg::ReassortmentARG, traj::TFGYC{T}; segment=1, nsub=4, return_details=false) -> T

Evaluate the standard single-tree Volz (2012) Structured Coalescent log-likelihood on a
`MarginalTimeTree` (or on `marginal_tree(arg, segment)`), completely ignoring reassortment.
Fully `ForwardDiff`-differentiable!
"""
function single_tree_sc_logpdf(
    tree::MarginalTimeTree,
    traj::TFGYC{T};
    nsub::Int = 4,
    return_details::Bool = false
) where {T<:Real}
    # Convert MarginalTimeTree into a 1-segment ReassortmentARG so the exact same
    # ForwardDiff-verified Volz SC engine scores it with zero code duplication!
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    bit1 = UInt64(1)
    nodes = Vector{ARGNode}(undef, ntot)
    for u in 1:ntot
        if u <= nt
            nodes[u] = ARGNode(u, NODE_SAMPLE, tree.node_times[u], tree.node_heights[u],
                               tree.tip_states[u], bit1, tree.tip_labels[u])
        else
            nodes[u] = ARGNode(u, NODE_COALESCENCE, tree.node_times[u], tree.node_heights[u],
                               0, bit1, "")
        end
    end
    nedges = size(tree.edge, 1)
    edges = Vector{ARGEdge}(undef, nedges)
    for e in 1:nedges
        edges[e] = ARGEdge(tree.edge[e, 1], tree.edge[e, 2], bit1, tree.edge_length[e])
    end
    arg1 = ReassortmentARG(1, ["seg_$(tree.segment)"], copy(traj.demes), tree.max_sample_time, nodes, edges)
    return reassort_sc_logpdf(arg1, traj; nsub = nsub, return_details = return_details)
end

single_tree_sc_logpdf(
    arg::ReassortmentARG,
    traj::TFGYC;
    segment::Int = 1,
    nsub::Int = 4,
    return_details::Bool = false
) = reassort_sc_logpdf(marginal_subarg(arg, segment), traj; nsub = nsub, return_details = return_details)

# ==============================================================================
# Exact Joint-State Multi-Deme Bootstrap Particle Filter (SMC) Likelihood
# ==============================================================================

"""
    reassort_sc_particle_logpdf(arg::ReassortmentARG, traj::TFGYC; nparticles=256, nsub=4, const_rho=nothing, occupancy_correction=false, enforce_capacity=false, rng=StableRNG(1))

Estimate the **exact joint-state multi-deme** `ReassortSC` log-likelihood `log p(ARG | traj)`
via an event-driven Sequential Monte Carlo (bootstrap particle filter) over discrete deme
configurations `K ∈ {1,…,m}^{n_act}` of all active lineages simultaneously.

Key properties:
- **Exact event-driven CTMC holding-time integration** over each environmental substep
  (eliminating Strang splitting error on piecewise-constant intervals).
- **Exact joint host co-location** `K_a = K_b = K_c` at every reassortment split without
  factorized-marginal leakage (`P(K_a ≠ K_b) = 0`).
- **Two migration generator modes**:
  - `occupancy_correction = false` (default): independent-migration structured coalescent
    generator `Q_{l→k} = (G_{kl} + F_{kl}) / Y_l` (directly comparable to Volz marginal ODEs).
  - `occupancy_correction = true`: interacting finite-population donor-sampling generator
    `q_i(K, K^{i→k}) = G_{kl}/Y_l + (F_{kl}/Y_l) * max(0, 1 - c_k(K)/Y_k)` preventing
    non-coalescing transmission-driven migration into saturated demes (Volz 2012; Müller et al. 2017).
- **Capacity enforcement (`enforce_capacity = true`)**: assigns zero weight (`-Inf`) to any
  particle whose configuration exceeds deme size (`c_k > Y_k`).
- **Unbiased likelihood estimator** `E[exp(loglik)] = Z_discretized` under adaptive
  systematic resampling (collapsing deterministically to `reassort_sc_logpdf` for `m = 1`).

Returns `(loglik, ess_min, node_posteriors)`.
"""
function reassort_sc_particle_logpdf(
    arg::ReassortmentARG,
    traj::TFGYC;
    nparticles::Int = 256,
    nsub::Int = 4,
    const_rho::Union{Nothing, Real} = nothing,
    occupancy_correction::Bool = false,
    enforce_capacity::Bool = false,
    rng::AbstractRNG = StableRNG(1)
)
    m = ndemes(traj)
    if m == 1
        det = reassort_sc_logpdf(arg, traj; nsub = nsub, const_rho = const_rho, return_details = true)
        return (loglik = Float64(det.loglik), ess_min = Float64(nparticles), node_posteriors = det.node_posteriors)
    end

    crho = const_rho === nothing ? nothing : Float64(const_rho)
    nseg = arg.nsegments
    _, out_edges = _arg_adjacency(arg)
    evs = _arg_events(arg)
    ns_total = nsamples(arg)

    active_keys = Tuple{Int, UInt64}[]
    particles = [Int[] for _ in 1:nparticles]
    log_w = fill(-log(Float64(nparticles)), nparticles)
    seg_counts = zeros(Int, nseg)
    seen_samples = 0
    total_loglik = 0.0
    ess_min = Float64(nparticles)
    node_posteriors = Dict{Int, Vector{Float64}}()
    prev_h = evs[1].height

    function _norm_weights(lw::Vector{Float64})
        mx = maximum(lw)
        !isfinite(mx) && return (zeros(Float64, length(lw)), 0.0, -Inf)
        w = exp.(lw .- mx)
        sw = sum(w)
        (sw <= 0.0 || !isfinite(sw)) && return (zeros(Float64, length(lw)), 0.0, -Inf)
        log_z = mx + log(sw)
        w ./= sw
        ess = 1.0 / sum(abs2, w)
        return (w, ess, log_z)
    end

    function _maybe_resample!()
        w, ess, log_z = _norm_weights(log_w)
        if !isfinite(log_z)
            return false
        end
        ess_min = min(ess_min, ess)
        if ess < 0.5 * nparticles
            total_loglik += log_z
            u0 = rand(rng) / nparticles
            cdf = 0.0
            j = 1
            new_particles = Vector{Vector{Int}}(undef, nparticles)
            for i in 1:nparticles
                target = u0 + (i - 1) / nparticles
                while j < nparticles && cdf + w[j] < target
                    cdf += w[j]
                    j += 1
                end
                new_particles[i] = copy(particles[j])
            end
            particles .= new_particles
            fill!(log_w, -log(Float64(nparticles)))
        end
        return true
    end

    @inline function _particle_hazards(states::Vector{Int}, counts::Vector{Int}, eff_s::Vector{Int}, F, Y, R)
        λc = 0.0
        for k in 1:m
            ck = counts[k]
            ck == 0 && continue
            Yk = max(Float64(Y[k]), 1e-9)
            if ck >= 2
                λc += (ck * (ck - 1)) * (Float64(F[k, k]) / (Yk * Yk))
            end
            for l in (k + 1):m
                cl = counts[l]
                cl == 0 && continue
                Yl = max(Float64(Y[l]), 1e-9)
                λc += (ck * cl) * ((Float64(F[k, l]) + Float64(F[l, k])) / (Yk * Yl))
            end
        end
        λr = 0.0
        for (i, s) in enumerate(eff_s)
            if s >= 2
                w_s = 1.0 - ldexp(1.0, 1 - s)
                λr += w_s * (crho === nothing ? Float64(R[states[i]]) : crho)
            end
        end
        return λc + λr
    end

    # Event-driven exact CTMC jump propagation + exact piecewise-constant holding-time survival
    # integral over each environmental substep [h_sub, h_sub + dt].
    function _propagate_interval!(h_start::Float64, h_end::Float64, eff_s::Vector{Int})
        dh_tot = h_end - h_start
        dh_tot <= 0.0 && return nothing
        nsteps = max(nsub, ceil(Int, dh_tot / max(1e-6, (traj.heights[end] / 200.0))))
        dt = dh_tot / nsteps
        h_sub = h_start
        counts = zeros(Int, m)
        row_rates = zeros(Float64, m)
        for _ in 1:nsteps
            h_mid = h_sub + 0.5 * dt
            F0, G0, Y0, R0 = eval_tfgyc(traj, h_mid)
            for p in 1:nparticles
                isfinite(log_w[p]) || continue
                st = particles[p]
                fill!(counts, 0)
                for s_k in st
                    counts[s_k] += 1
                end
                if enforce_capacity && any(k -> counts[k] > Float64(Y0[k]) + 1e-12, 1:m)
                    log_w[p] = -Inf
                    continue
                end
                t_rem = dt
                while t_rem > 0.0
                    # Compute exact total outgoing migration rate from current joint configuration
                    # Note: for each lineage i in deme l, rate to k ≠ l is G[k,l]/Y[l] + (F[k,l]/Y[l]) * occ_factor(k)
                    fill!(row_rates, 0.0)
                    r_mig_tot = 0.0
                    for l in 1:m
                        cl = counts[l]
                        cl == 0 && continue
                        Yl = max(Float64(Y0[l]), 1e-9)
                        r_l = 0.0
                        for k in 1:m
                            k == l && continue
                            if enforce_capacity && counts[k] + 1 > Float64(Y0[k]) + 1e-12
                                continue
                            end
                            occ_f = occupancy_correction ? max(0.0, 1.0 - counts[k] / max(Float64(Y0[k]), 1e-9)) : 1.0
                            r_l += (Float64(G0[k, l]) + Float64(F0[k, l]) * occ_f) / Yl
                        end
                        row_rates[l] = cl * r_l
                        r_mig_tot += row_rates[l]
                    end

                    λ_kill = _particle_hazards(st, counts, eff_s, F0, Y0, R0)
                    if r_mig_tot <= 0.0
                        log_w[p] -= λ_kill * t_rem
                        break
                    end
                    τ = randexp(rng) / r_mig_tot
                    if τ >= t_rem
                        log_w[p] -= λ_kill * t_rem
                        break
                    end
                    # Exact survival over holding interval [0, τ] before migration jump
                    log_w[p] -= λ_kill * τ
                    t_rem -= τ

                    # Select source deme l proportional to row_rates[l]
                    u_src = rand(rng) * r_mig_tot
                    acc = 0.0
                    src_l = 0
                    for l in 1:m
                        rl = row_rates[l]
                        rl <= 0.0 && continue
                        src_l = l
                        acc += rl
                        if u_src <= acc
                            break
                        end
                    end
                    src_l == 0 && continue
                    # Select destination deme k ≠ src_l proportional to rate(src_l -> k)
                    Yl = max(Float64(Y0[src_l]), 1e-9)
                    r_src_single = row_rates[src_l] / max(1, counts[src_l])
                    u_dst = rand(rng) * r_src_single
                    acc_d = 0.0
                    dst_k = src_l
                    for k in 1:m
                        k == src_l && continue
                        if enforce_capacity && counts[k] + 1 > Float64(Y0[k]) + 1e-12
                            continue
                        end
                        occ_f = occupancy_correction ? max(0.0, 1.0 - counts[k] / max(Float64(Y0[k]), 1e-9)) : 1.0
                        acc_d += (Float64(G0[k, src_l]) + Float64(F0[k, src_l]) * occ_f) / Yl
                        if u_dst <= acc_d
                            dst_k = k
                            break
                        end
                    end
                    # Pick a uniformly random active lineage currently in src_l and move it to dst_k
                    if dst_k != src_l
                        pick_ord = rand(rng, 1:counts[src_l])
                        seen_l = 0
                        for i in eachindex(st)
                            if st[i] == src_l
                                seen_l += 1
                                if seen_l == pick_ord
                                    st[i] = dst_k
                                    counts[src_l] -= 1
                                    counts[dst_k] += 1
                                    break
                                end
                            end
                        end
                    end
                end
            end
            h_sub += dt
        end
        return nothing
    end

    for ev in evs
        h_curr = ev.height
        if h_curr > prev_h && !isempty(active_keys)
            all_sampled = (seen_samples == ns_total)
            eff_s = Int[_effective_seg_count(k[2], seg_counts, nseg, all_sampled) for k in active_keys]
            _propagate_interval!(prev_h, h_curr, eff_s)
        end
        prev_h = h_curr
        node = arg.nodes[ev.node_id]

        if ev.kind == NODE_SAMPLE
            seen_samples += 1
            push!(active_keys, (node.id, node.mask))
            for p in 1:nparticles
                st = (1 <= node.deme <= m) ? node.deme : rand(rng, 1:m)
                push!(particles[p], st)
            end
            for s in 1:nseg
                if (node.mask & segment_bit(s)) != UInt64(0)
                    seg_counts[s] += 1
                end
            end

        elseif ev.kind == NODE_COALESCENCE
            ch = out_edges[node.id]
            k1 = (ch[1].child, ch[1].mask)
            k2 = (ch[2].child, ch[2].mask)
            idx1 = findfirst(==(k1), active_keys)
            idx2 = findfirst(==(k2), active_keys)
            (idx1 !== nothing && idx2 !== nothing) ||
                error("Missing active child lineage at coalescence node $(node.id)")
            F, _, Y, _ = eval_tfgyc(traj, h_curr)
            hi, lo = idx1 > idx2 ? (idx1, idx2) : (idx2, idx1)
            parent_states = Vector{Int}(undef, nparticles)
            for p in 1:nparticles
                k_a = particles[p][idx1]
                k_b = particles[p][idx2]
                Ya = max(Float64(Y[k_a]), 1e-9)
                Yb = max(Float64(Y[k_b]), 1e-9)
                r_ab = Float64(F[k_a, k_b]) / (Ya * Yb)
                r_ba = Float64(F[k_b, k_a]) / (Yb * Ya)
                rate = r_ab + r_ba
                if rate <= 0.0
                    log_w[p] = -Inf
                    parent_states[p] = k_a
                else
                    log_w[p] += log(rate)
                    parent_states[p] = (k_a == k_b || rand(rng) * rate < r_ab) ? k_a : k_b
                end
                deleteat!(particles[p], hi)
                deleteat!(particles[p], lo)
                push!(particles[p], parent_states[p])
            end
            w, _, log_z = _norm_weights(log_w)
            if !isfinite(log_z)
                return (loglik = -Inf, ess_min = 0.0, node_posteriors = node_posteriors)
            end
            post = zeros(Float64, m)
            for p in 1:nparticles
                post[parent_states[p]] += w[p]
            end
            node_posteriors[node.id] = post

            overlap = ch[1].mask & ch[2].mask
            for s in 1:nseg
                if (overlap & segment_bit(s)) != UInt64(0)
                    seg_counts[s] -= 1
                end
            end
            deleteat!(active_keys, hi); deleteat!(active_keys, lo)
            push!(active_keys, (node.id, ch[1].mask | ch[2].mask))
            _maybe_resample!() || return (loglik = -Inf, ess_min = 0.0, node_posteriors = node_posteriors)

        elseif ev.kind == NODE_REASSORTMENT
            ch = out_edges[node.id]
            kc = (ch[1].child, ch[1].mask)
            idxc = findfirst(==(kc), active_keys)
            idxc !== nothing || error("Missing active child lineage at reassortment node $(node.id)")
            m_left = node.left_mask
            m_right = node.right_mask
            if m_left == UInt64(0) || m_right == UInt64(0)
                parent_edges = ARGEdge[e for e in arg.edges if e.child == node.id]
                m_left = parent_edges[1].mask
                m_right = parent_edges[2].mask
            end
            all_sampled = (seen_samples == ns_total)
            sc = _effective_seg_count(ch[1].mask, seg_counts, nseg, all_sampled)
            sc >= 2 || return (loglik = -Inf, ess_min = 0.0, node_posteriors = node_posteriors)
            part_prob = ldexp(1.0, 1 - sc)
            _, _, _, R = eval_tfgyc(traj, h_curr)

            rec_states = Vector{Int}(undef, nparticles)
            for p in 1:nparticles
                kc_st = particles[p][idxc]
                rec_states[p] = kc_st
                rate = part_prob * (crho === nothing ? Float64(R[kc_st]) : crho)
                if rate <= 0.0
                    log_w[p] = -Inf
                else
                    log_w[p] += log(rate)
                end
                # Exact co-location: BOTH parental branches inherit discrete state kc_st!
                push!(particles[p], kc_st)
            end
            w, _, log_z = _norm_weights(log_w)
            if !isfinite(log_z)
                return (loglik = -Inf, ess_min = 0.0, node_posteriors = node_posteriors)
            end
            post = zeros(Float64, m)
            for p in 1:nparticles
                post[rec_states[p]] += w[p]
            end
            node_posteriors[node.id] = post

            active_keys[idxc] = (node.id, m_left)
            push!(active_keys, (node.id, m_right))
            _maybe_resample!() || return (loglik = -Inf, ess_min = 0.0, node_posteriors = node_posteriors)
        end
    end

    # Right-censored tail survival up to horizon_height
    h_end = min(arg.horizon_height, traj.heights[end])
    if h_end > prev_h + 1e-12 && length(active_keys) > 1
        all_sampled = (seen_samples == ns_total)
        eff_s = Int[_effective_seg_count(k[2], seg_counts, nseg, all_sampled) for k in active_keys]
        _propagate_interval!(prev_h, h_end, eff_s)
    end

    _, ess_final, log_z_final = _norm_weights(log_w)
    ess_min = min(ess_min, ess_final)
    total_loglik += log_z_final
    return (loglik = total_loglik, ess_min = ess_min, node_posteriors = node_posteriors)
end
