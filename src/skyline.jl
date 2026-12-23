# ==============================================================================
# skyline.jl
# Non-parametric Joint Coalescent–Recombination Skyline ((Ne(h), ρ(h)) with
# exact sufficient-statistic likelihoods, normalized RW1/RW2 & bivariate GMRF
# priors, prevalence-coupling regression test (log ρ(h) = α0 + α1 log Ne(h)),
# MAP/Laplace bands, and Dual-Averaging HMC inference).
# ==============================================================================

"""
    JointSkylineModel{T<:Real}

Non-parametric piecewise-constant joint coalescent–recombination skyline over backward
height grid `0 = grid_heights[1] < grid_heights[2] < … < grid_heights[K+1]`.

- `log_Ne[k]`: log effective population size `log Ne(h)` on `[grid_heights[k], grid_heights[k+1])`
  (giving pairwise coalescent rate `λ_coal(h) = 1 / Ne(h)`).
- `log_rho[k]`: log per-lineage co-infection reassortment hazard `log ρ(h)` on bin `k`.
"""
struct JointSkylineModel{T<:Real}
    grid_heights::Vector{Float64}
    log_Ne::Vector{T}
    log_rho::Vector{T}
end

function JointSkylineModel(
    grid_heights::AbstractVector{<:Real},
    log_Ne::AbstractVector{<:Real},
    log_rho::AbstractVector{<:Real}
)
    gh = Float64.(collect(grid_heights))
    K = length(gh) - 1
    K >= 1 || throw(ArgumentError("grid_heights must have length >= 2"))
    gh[1] == 0.0 || throw(ArgumentError("grid_heights[1] must be 0.0, got $(gh[1])"))
    all(i -> gh[i + 1] > gh[i], 1:K) || throw(ArgumentError("grid_heights must be strictly increasing"))
    length(log_Ne) == K || throw(DimensionMismatch("log_Ne length ($(length(log_Ne))) != K ($K)"))
    length(log_rho) == K || throw(DimensionMismatch("log_rho length ($(length(log_rho))) != K ($K)"))
    T = promote_type(eltype(log_Ne), eltype(log_rho), Float64)
    return JointSkylineModel{T}(gh, T.(collect(log_Ne)), T.(collect(log_rho)))
end

"""
    CoupledSkylineModel{T<:Real}

Semi-parametric prevalence-coupled skyline linking time-varying reassortment hazard to
effective population size via:

    log ρ_k = α0 + α1 * log Ne_k + δ_k

- `α1 = 0` (with `δ ≡ 0`): constant-rate `CoalRe` (`ρ(h) ≡ exp(α0)`).
- `α1 > 0`: prevalence-coupled co-infection dynamics (`ρ(h) ∝ Ne(h)^{α1}`).
- Optional residual deviations `δ_k` allow testing departures from pure power-law coupling.
"""
struct CoupledSkylineModel{T<:Real}
    grid_heights::Vector{Float64}
    log_Ne::Vector{T}
    α0::T
    α1::T
    δ::Vector{T}
end

function CoupledSkylineModel(
    grid_heights::AbstractVector{<:Real},
    log_Ne::AbstractVector{<:Real},
    α0::Real,
    α1::Real;
    δ::Union{Nothing, AbstractVector{<:Real}} = nothing
)
    gh = Float64.(collect(grid_heights))
    K = length(gh) - 1
    K >= 1 || throw(ArgumentError("grid_heights must have length >= 2"))
    length(log_Ne) == K || throw(DimensionMismatch("log_Ne length must equal K = $K"))
    δ_raw = δ === nothing ? zeros(Float64, K) : collect(δ)
    length(δ_raw) == K || throw(DimensionMismatch("δ length must equal K = $K"))
    T = promote_type(eltype(log_Ne), typeof(α0), typeof(α1), eltype(δ_raw), Float64)
    return CoupledSkylineModel{T}(gh, T.(collect(log_Ne)), T(α0), T(α1), T.(δ_raw))
end

@inline _coupled_log_rho(m::CoupledSkylineModel) = m.α0 .+ m.α1 .* m.log_Ne .+ m.δ

"""
    solve_tfgyc(m::JointSkylineModel{T}, t_max::Real = m.grid_heights[end]; res::Int = 400) -> TFGYC{T}
    solve_tfgyc(m::CoupledSkylineModel{T}, t_max::Real = m.grid_heights[end]; res::Int = 400) -> TFGYC{T}

Project a piecewise-constant `JointSkylineModel` or `CoupledSkylineModel` onto a single-deme
`TFGYC{T}` trajectory with `Y(h) = Ne(h)`, `F(h) = 0.5 * Ne(h)` (exact pairwise coalescent
rate `2F/Y^2 = 1/Ne(h)`), and `R(h) = ρ(h)`. `ForwardDiff`-compatible.
"""
function solve_tfgyc(
    m::JointSkylineModel{T},
    t_max::Real = m.grid_heights[end];
    res::Int = 400
)::TFGYC{T} where {T<:Real}
    K = length(m.log_Ne)
    h_max = m.grid_heights[end]
    heights = collect(range(0.0, h_max; length = res))
    tmax_f = Float64(t_max)
    times_rev = Float64[tmax_f - h for h in heights]

    Fs = Vector{Matrix{T}}(undef, res)
    Gs = Vector{Matrix{T}}(undef, res)
    Ys = Vector{Vector{T}}(undef, res)
    Ds = Vector{Vector{T}}(undef, res)
    Rs = Vector{Vector{T}}(undef, res)
    I2s = Vector{Vector{T}}(undef, res)
    Ss = Vector{Vector{T}}(undef, res)

    for (idx, h) in enumerate(heights)
        k = clamp(searchsortedlast(m.grid_heights, h), 1, K)
        Ne = exp(m.log_Ne[k])
        ρ = exp(m.log_rho[k])
        Fs[idx] = reshape(T[T(0.5) * Ne], 1, 1)
        Gs[idx] = zeros(T, 1, 1)
        Ys[idx] = T[Ne]
        Ds[idx] = T[zero(T)]
        Rs[idx] = T[ρ]
        I2s[idx] = T[zero(T)]
        Ss[idx] = T[zero(T)]
    end
    return TFGYC{T}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["I"])
end

solve_tfgyc(m::CoupledSkylineModel{T}, t_max::Real = m.grid_heights[end]; res::Int = 400) where {T<:Real} =
    solve_tfgyc(JointSkylineModel{T}(m.grid_heights, m.log_Ne, _coupled_log_rho(m)), t_max; res = res)

# ------------------------------------------------------------------------------
# Exact Piecewise-Constant Sufficient Statistics & O(K) Exact Log-Likelihood
# ------------------------------------------------------------------------------

"""
    SkylineSufficientStats

Exact precomputed sufficient statistics of a `ReassortmentARG` over a skyline height grid
`grid_heights[1:(K+1)]`:
- `coal_counts[k]`: number of coalescence events in bin `k`
- `coal_exposure[k]`: exact `∫_{bin k} n_act(h)*(n_act(h)-1)/2 dh`
- `rec_counts[k]`: number of reassortment events in bin `k`
- `rec_exposure[k]`: exact `∫_{bin k} ∑_{i: s_i(h) >= 2} (1 - 2^(1 - s_i(h))) dh`
- `log_part_const`: exact `∑_{v ∈ rec} (1 - s_v) log(2)`
- `has_ghost_rec`: `true` if any reassortment occurs with `< 2` effective segments (likelihood `-Inf`)
"""
struct SkylineSufficientStats
    grid_heights::Vector{Float64}
    coal_counts::Vector{Int}
    coal_exposure::Vector{Float64}
    rec_counts::Vector{Int}
    rec_exposure::Vector{Float64}
    log_part_const::Float64
    has_ghost_rec::Bool
end

# Accumulate interval [h0, h1] with linear weights `(w_coal, w_rec)` across grid_heights bins
function _accum_skyline_interval!(
    coal_exp::Vector{Float64},
    rec_exp::Vector{Float64},
    gh::Vector{Float64},
    h0::Float64,
    h1::Float64,
    w_coal::Float64,
    w_rec::Float64
)
    h1 <= h0 && return nothing
    K = length(gh) - 1
    # Portion strictly below gh[1] maps to bin 1; strictly above gh[end] maps to bin K
    if h0 < gh[1]
        hi = min(h1, gh[1])
        dt = hi - h0
        coal_exp[1] += w_coal * dt
        rec_exp[1] += w_rec * dt
        h0 = hi
        h1 <= h0 && return nothing
    end
    k = clamp(searchsortedlast(gh, h0), 1, K)
    cur = h0
    while cur < h1
        bin_hi = k < K ? gh[k + 1] : h1
        seg_hi = min(h1, bin_hi)
        dt = seg_hi - cur
        if dt > 0.0
            coal_exp[k] += w_coal * dt
            rec_exp[k] += w_rec * dt
        end
        cur = seg_hi
        if k < K && cur >= gh[k + 1] - 1e-15
            k += 1
        elseif k == K
            break
        end
    end
    return nothing
end

"""
    skyline_sufficient_stats(arg::ReassortmentARG, grid_heights::AbstractVector{<:Real}) -> SkylineSufficientStats

Extract exact piecewise-constant coalescent and reassortment sufficient statistics of `arg`
over `grid_heights` in a single `O(|V| + K)` sweep (zero quadrature error).
"""
function skyline_sufficient_stats(
    arg::ReassortmentARG,
    grid_heights::AbstractVector{<:Real}
)::SkylineSufficientStats
    gh = Float64.(collect(grid_heights))
    K = length(gh) - 1
    K >= 1 || throw(ArgumentError("grid_heights must have length >= 2"))
    all(i -> gh[i + 1] > gh[i], 1:K) || throw(ArgumentError("grid_heights must be strictly increasing"))

    nseg = arg.nsegments
    _, out_edges = _arg_adjacency(arg)
    evs = _arg_events(arg)
    ns_total = nsamples(arg)

    active_keys = Tuple{Int, UInt64}[]
    seg_counts = zeros(Int, nseg)
    seen_samples = 0

    coal_counts = zeros(Int, K)
    coal_exp = zeros(Float64, K)
    rec_counts = zeros(Int, K)
    rec_exp = zeros(Float64, K)
    log_part_const = 0.0
    has_ghost = false

    prev_h = evs[1].height
    for ev in evs
        h_curr = ev.height
        if h_curr > prev_h && !isempty(active_keys)
            n_act = length(active_keys)
            w_coal = 0.5 * n_act * (n_act - 1)
            all_sampled = (seen_samples == ns_total)
            w_rec = 0.0
            for k in active_keys
                s = _effective_seg_count(k[2], seg_counts, nseg, all_sampled)
                if s >= 2
                    w_rec += 1.0 - ldexp(1.0, 1 - s)
                end
            end
            _accum_skyline_interval!(coal_exp, rec_exp, gh, prev_h, h_curr, w_coal, w_rec)
        end
        prev_h = h_curr

        node = arg.nodes[ev.node_id]
        bin_k = clamp(searchsortedlast(gh, h_curr), 1, K)
        if ev.kind == NODE_SAMPLE
            seen_samples += 1
            push!(active_keys, (node.id, node.mask))
            for s in 1:nseg
                if (node.mask & segment_bit(s)) != UInt64(0)
                    seg_counts[s] += 1
                end
            end
        elseif ev.kind == NODE_COALESCENCE
            ch = out_edges[node.id]
            length(ch) == 2 || error("Coalescence node $(node.id) expected 2 child edges")
            k1 = (ch[1].child, ch[1].mask)
            k2 = (ch[2].child, ch[2].mask)
            idx1 = findfirst(==(k1), active_keys)
            idx2 = findfirst(==(k2), active_keys)
            (idx1 !== nothing && idx2 !== nothing) ||
                error("Missing active child lineage at coalescence node $(node.id)")
            coal_counts[bin_k] += 1
            overlap = ch[1].mask & ch[2].mask
            for s in 1:nseg
                if (overlap & segment_bit(s)) != UInt64(0)
                    seg_counts[s] -= 1
                end
            end
            hi, lo = idx1 > idx2 ? (idx1, idx2) : (idx2, idx1)
            deleteat!(active_keys, hi); deleteat!(active_keys, lo)
            push!(active_keys, (node.id, ch[1].mask | ch[2].mask))
        elseif ev.kind == NODE_REASSORTMENT
            ch = out_edges[node.id]
            length(ch) == 1 || error("Reassortment node $(node.id) expected 1 child edge")
            kc = (ch[1].child, ch[1].mask)
            idxc = findfirst(==(kc), active_keys)
            idxc !== nothing || error("Missing active child lineage at reassortment node $(node.id)")
            m_left = node.left_mask
            m_right = node.right_mask
            if m_left == UInt64(0) || m_right == UInt64(0)
                pe = ARGEdge[e for e in arg.edges if e.child == node.id]
                length(pe) == 2 || error("Reassortment node $(node.id) expected 2 parent edges")
                m_left, m_right = pe[1].mask, pe[2].mask
            end
            all_sampled = (seen_samples == ns_total)
            sc = _effective_seg_count(ch[1].mask, seg_counts, nseg, all_sampled)
            if sc < 2
                has_ghost = true
                break
            end
            rec_counts[bin_k] += 1
            log_part_const += (1 - sc) * log(2.0)
            active_keys[idxc] = (node.id, m_left)
            push!(active_keys, (node.id, m_right))
        end
    end

    # Right-censored survival tail up to arg.horizon_height if > 1 lineage active
    h_end = arg.horizon_height
    if !has_ghost && h_end > prev_h + 1e-12 && length(active_keys) > 1
        n_act = length(active_keys)
        w_coal = 0.5 * n_act * (n_act - 1)
        all_sampled = (seen_samples == ns_total)
        w_rec = 0.0
        for k in active_keys
            s = _effective_seg_count(k[2], seg_counts, nseg, all_sampled)
            if s >= 2
                w_rec += 1.0 - ldexp(1.0, 1 - s)
            end
        end
        _accum_skyline_interval!(coal_exp, rec_exp, gh, prev_h, h_end, w_coal, w_rec)
    end

    return SkylineSufficientStats(gh, coal_counts, coal_exp, rec_counts, rec_exp, log_part_const, has_ghost)
end

"""
    skyline_reassort_logpdf(stats::SkylineSufficientStats, log_Ne, log_rho; return_details=false)
    skyline_reassort_logpdf(arg::ReassortmentARG, grid_heights, log_Ne, log_rho; return_details=false)
    skyline_reassort_logpdf(arg::ReassortmentARG, model::JointSkylineModel; return_details=false)
    skyline_reassort_logpdf(arg::ReassortmentARG, model::CoupledSkylineModel; return_details=false)

Evaluate the **exact analytical** piecewise-constant structured coalescent + reassortment
log-likelihood in `O(K)` time with zero quadrature error. Fully `ForwardDiff`-differentiable
and strictly concave in `(log_Ne, log_rho)`.
"""
function skyline_reassort_logpdf(
    stats::SkylineSufficientStats,
    log_Ne::AbstractVector{T1},
    log_rho::AbstractVector{T2};
    return_details::Bool = false
) where {T1<:Real, T2<:Real}
    T = promote_type(T1, T2, Float64)
    K = length(stats.coal_counts)
    (length(log_Ne) == K && length(log_rho) == K) ||
        throw(DimensionMismatch("Expected log_Ne and log_rho of length $K"))
    if stats.has_ghost_rec
        return return_details ? (loglik = T(-Inf), coal_loglik = T(-Inf), rec_loglik = T(-Inf)) : T(-Inf)
    end
    coal_ll = zero(T)
    rec_ll = T(stats.log_part_const)
    @inbounds for k in 1:K
        lNe = T(log_Ne[k])
        lr = T(log_rho[k])
        if stats.coal_counts[k] > 0
            coal_ll -= T(stats.coal_counts[k]) * lNe
        end
        if stats.coal_exposure[k] > 0.0
            coal_ll -= T(stats.coal_exposure[k]) * exp(-lNe)
        end
        if stats.rec_counts[k] > 0
            rec_ll += T(stats.rec_counts[k]) * lr
        end
        if stats.rec_exposure[k] > 0.0
            rec_ll -= T(stats.rec_exposure[k]) * exp(lr)
        end
    end
    tot = coal_ll + rec_ll
    return return_details ? (loglik = tot, coal_loglik = coal_ll, rec_loglik = rec_ll) : tot
end

skyline_reassort_logpdf(
    arg::ReassortmentARG,
    grid_heights::AbstractVector{<:Real},
    log_Ne::AbstractVector{<:Real},
    log_rho::AbstractVector{<:Real};
    return_details::Bool = false
) = skyline_reassort_logpdf(skyline_sufficient_stats(arg, grid_heights), log_Ne, log_rho; return_details = return_details)

skyline_reassort_logpdf(arg::ReassortmentARG, m::JointSkylineModel; return_details::Bool = false) =
    skyline_reassort_logpdf(arg, m.grid_heights, m.log_Ne, m.log_rho; return_details = return_details)

skyline_reassort_logpdf(arg::ReassortmentARG, m::CoupledSkylineModel; return_details::Bool = false) =
    skyline_reassort_logpdf(arg, m.grid_heights, m.log_Ne, _coupled_log_rho(m); return_details = return_details)

# ------------------------------------------------------------------------------
# Exact Normalized RW1 / RW2 & Bivariate GMRF Smoothing Priors
# ------------------------------------------------------------------------------

"""
    gmrf_logprior(x, grid_heights, τ; order=1, anchor_mean=0.0, anchor_sd=10.0, slope_sd=5.0)

Exact normalized Gaussian Markov Random Field (GMRF) smoothing log-prior on a piecewise-constant
trajectory `x[1:K]` defined over `grid_heights[1:(K+1)]` with precision `τ > 0`
(Minin–Bloomquist–Suchard 2008 grid-spacing weighting; `ForwardDiff`-differentiable in both
`x` and `τ`):

- `order = 1` (RW1): `x[1] ~ Normal(anchor_mean, anchor_sd)` and independent increments
  `x[k+1] - x[k] ~ Normal(0, Δ_k / τ)` where `Δ_k = m_{k+1} - m_k` is the midpoint spacing.
- `order = 2` (RW2): `x[1] ~ Normal(anchor_mean, anchor_sd)`, initial slope
  `d[1] = (x[2] - x[1])/Δ_1 ~ Normal(0, slope_sd)`, and second-difference innovations
  `s[k] = (d[k+1] - d[k]) / sqrt(0.5*(Δ_k + Δ_{k+1})) ~ Normal(0, 1/τ)` for `k = 1,…,K-2`.
"""
function gmrf_logprior(
    x::AbstractVector{T1},
    grid_heights::AbstractVector{<:Real},
    τ::T2;
    order::Int = 1,
    anchor_mean::Real = 0.0,
    anchor_sd::Real = 10.0,
    slope_sd::Real = 5.0
) where {T1<:Real, T2<:Real}
    T = promote_type(T1, T2, Float64)
    K = length(x)
    length(grid_heights) == K + 1 ||
        throw(DimensionMismatch("grid_heights must have length K+1 = $(K + 1)"))
    τ_val = T(τ)
    (order == 1 || order == 2) || throw(ArgumentError("order must be 1 or 2"))
    τ_val > zero(T) || return T(-Inf)
    s0 = T(anchor_sd)
    μ0 = T(anchor_mean)
    log2pi = T(log(2.0 * π))

    # Proper anchor on x[1]
    lp = -T(0.5) * (log2pi + T(2) * log(s0) + ((T(x[1]) - μ0) / s0)^2)
    K == 1 && return lp

    mids = Float64[0.5 * (Float64(grid_heights[k]) + Float64(grid_heights[k + 1])) for k in 1:K]
    Δ = Float64[mids[k + 1] - mids[k] for k in 1:(K - 1)]

    if order == 1
        for k in 1:(K - 1)
            dk = T(Δ[k])
            diff = T(x[k + 1]) - T(x[k])
            lp += T(0.5) * (log(τ_val) - log(dk) - log2pi) - T(0.5) * τ_val * (diff * diff) / dk
        end
        return lp
    else
        # Order 2 (RW2): exact change-of-variables Jacobian from (x1, d1, s1..s_{K-2}) to x[1:K]
        ss = T(slope_sd)
        d1 = (T(x[2]) - T(x[1])) / T(Δ[1])
        lp += -T(0.5) * (log2pi + T(2) * log(ss) + (d1 / ss)^2) - T(log(Δ[1]))
        K == 2 && return lp
        for k in 1:(K - 2)
            d_lo = (T(x[k + 1]) - T(x[k])) / T(Δ[k])
            d_hi = (T(x[k + 2]) - T(x[k + 1])) / T(Δ[k + 1])
            w_k = 0.5 * (Δ[k] + Δ[k + 1])
            s_k = (d_hi - d_lo) / T(sqrt(w_k))
            # |∂s_k / ∂x_{k+2}| = 1 / (Δ[k+1] * sqrt(w_k))
            lp += T(0.5) * (log(τ_val) - log2pi) - T(0.5) * τ_val * (s_k * s_k) -
                  T(log(Δ[k + 1]) + 0.5 * log(w_k))
        end
        return lp
    end
end

"""
    bivariate_gmrf_logprior(log_Ne, log_rho, grid_heights, τ_Ne, τ_rho, r_corr; anchor_Ne=(5.0, 10.0), anchor_rho=(-2.0, 10.0))

Exact normalized bivariate RW1 GMRF log-prior coupling increments `(Δ log Ne_k, Δ log ρ_k)`
with marginal precisions `τ_Ne, τ_rho > 0` and innovation correlation `r_corr ∈ (-1, 1)`.
Reduces identically to `gmrf_logprior(log_Ne, ..., τ_Ne) + gmrf_logprior(log_rho, ..., τ_rho)`
when `r_corr == 0`.
"""
function bivariate_gmrf_logprior(
    log_Ne::AbstractVector{T1},
    log_rho::AbstractVector{T2},
    grid_heights::AbstractVector{<:Real},
    τ_Ne::T3,
    τ_rho::T4,
    r_corr::T5;
    anchor_Ne::Tuple{Real, Real} = (5.0, 10.0),
    anchor_rho::Tuple{Real, Real} = (-2.0, 10.0)
) where {T1<:Real, T2<:Real, T3<:Real, T4<:Real, T5<:Real}
    T = promote_type(T1, T2, T3, T4, T5, Float64)
    K = length(log_Ne)
    (length(log_rho) == K && length(grid_heights) == K + 1) ||
        throw(DimensionMismatch("Incompatible lengths in bivariate_gmrf_logprior"))
    t1 = T(τ_Ne); t2 = T(τ_rho); r = T(r_corr)
    (t1 > zero(T) && t2 > zero(T) && abs(r) < one(T)) || return T(-Inf)
    log2pi = T(log(2.0 * π))

    # Proper anchors on (log_Ne[1], log_rho[1])
    μ1, s1 = T(anchor_Ne[1]), T(anchor_Ne[2])
    μ2, s2 = T(anchor_rho[1]), T(anchor_rho[2])
    lp = -T(0.5) * (log2pi + T(2) * log(s1) + ((T(log_Ne[1]) - μ1) / s1)^2) -
          T(0.5) * (log2pi + T(2) * log(s2) + ((T(log_rho[1]) - μ2) / s2)^2)
    K == 1 && return lp

    mids = Float64[0.5 * (Float64(grid_heights[k]) + Float64(grid_heights[k + 1])) for k in 1:K]
    Δ = Float64[mids[k + 1] - mids[k] for k in 1:(K - 1)]
    omr2 = one(T) - r * r
    inv_omr2 = one(T) / omr2
    log_det_base = T(0.5) * (log(t1) + log(t2) - log(omr2)) - log2pi

    for k in 1:(K - 1)
        dk = T(Δ[k])
        u = (T(log_Ne[k + 1]) - T(log_Ne[k])) * sqrt(t1 / dk)
        v = (T(log_rho[k + 1]) - T(log_rho[k])) * sqrt(t2 / dk)
        quad = inv_omr2 * (u * u - T(2) * r * u * v + v * v)
        lp += log_det_base - log(dk) - T(0.5) * quad
    end
    return lp
end

# ------------------------------------------------------------------------------
# High-Level Skyline Estimation Drivers (MAP + Laplace Bands, HMC, Coupling Test)
# ------------------------------------------------------------------------------

function _default_skyline_grid(arg::ReassortmentARG, K::Int)::Vector{Float64}
    h_max = max(arg_height(arg), arg.horizon_height, 1e-6)
    return collect(range(0.0, h_max; length = K + 1))
end

"""
    fit_joint_skyline(arg::ReassortmentARG; grid_heights=nothing, K=12, τ_Ne=2.0, τ_rho=2.0, order=1, r_corr=0.0, anchor_Ne=(5.0, 10.0), anchor_rho=(-2.0, 10.0), maxiters=300)

Estimate non-parametric time-varying `(Ne(h), ρ(h))` trajectories via MAP optimization
(`Optim.LBFGS` + exact `ForwardDiff` gradients) and exact Laplace/Hessian pointwise 95%
credible bands using exact sufficient-statistic skyline likelihoods.

Returns a `NamedTuple` with `grid_heights`, `midpoints`, `log_Ne_hat`, `log_rho_hat`,
`log_Ne_se`, `log_rho_se`, `Ne_hat`, `Ne_lo`, `Ne_hi`, `rho_hat`, `rho_lo`, `rho_hi`,
`logpost`, `loglik`, `converged`, and `stats`.
"""
function fit_joint_skyline(
    arg::ReassortmentARG;
    grid_heights::Union{Nothing, AbstractVector{<:Real}} = nothing,
    K::Int = 12,
    τ_Ne::Real = 2.0,
    τ_rho::Real = 2.0,
    order::Int = 1,
    r_corr::Real = 0.0,
    anchor_Ne::Tuple{Real, Real} = (5.0, 10.0),
    anchor_rho::Tuple{Real, Real} = (-2.0, 10.0),
    maxiters::Int = 300
)
    gh = grid_heights === nothing ? _default_skyline_grid(arg, K) : Float64.(collect(grid_heights))
    Kb = length(gh) - 1
    stats = skyline_sufficient_stats(arg, gh)

    # Smart empirical initialization from total exposure & event counts
    tot_c = max(1, sum(stats.coal_counts))
    tot_A = max(1e-6, sum(stats.coal_exposure))
    tot_r = max(1, sum(stats.rec_counts))
    tot_B = max(1e-6, sum(stats.rec_exposure))
    θ0 = vcat(fill(log(tot_A / tot_c), Kb), fill(log(tot_r / tot_B), Kb))

    function neg_logpost(θ)
        lNe = @view θ[1:Kb]
        lrho = @view θ[(Kb + 1):(2 * Kb)]
        ll = skyline_reassort_logpdf(stats, lNe, lrho)
        lp = if r_corr == 0.0
            gmrf_logprior(lNe, gh, τ_Ne; order = order, anchor_mean = anchor_Ne[1], anchor_sd = anchor_Ne[2]) +
            gmrf_logprior(lrho, gh, τ_rho; order = order, anchor_mean = anchor_rho[1], anchor_sd = anchor_rho[2])
        else
            order == 1 || throw(ArgumentError("bivariate GMRF requires order == 1"))
            bivariate_gmrf_logprior(lNe, lrho, gh, τ_Ne, τ_rho, r_corr; anchor_Ne = anchor_Ne, anchor_rho = anchor_rho)
        end
        return -(ll + lp)
    end

    g!(G, θ) = ForwardDiff.gradient!(G, neg_logpost, θ)
    opt = Optim.optimize(neg_logpost, g!, θ0, Optim.LBFGS(),
                         Optim.Options(iterations = maxiters, g_tol = 1e-8))
    θ_hat = Optim.minimizer(opt)
    H = ForwardDiff.hessian(neg_logpost, θ_hat)
    H_sym = Symmetric(0.5 .* (H .+ H'))
    se = fill(NaN, 2 * Kb)
    eigs = eigvals(H_sym)
    if minimum(eigs) > 1e-12
        se = sqrt.(max.(0.0, diag(inv(Matrix(H_sym)))))
    end

    lNe_h = θ_hat[1:Kb]
    lrho_h = θ_hat[(Kb + 1):(2 * Kb)]
    lNe_se = se[1:Kb]
    lrho_se = se[(Kb + 1):(2 * Kb)]
    mids = Float64[0.5 * (gh[k] + gh[k + 1]) for k in 1:Kb]

    return (
        grid_heights = gh,
        midpoints = mids,
        log_Ne_hat = lNe_h,
        log_rho_hat = lrho_h,
        log_Ne_se = lNe_se,
        log_rho_se = lrho_se,
        Ne_hat = exp.(lNe_h),
        Ne_lo = exp.(lNe_h .- 1.96 .* lNe_se),
        Ne_hi = exp.(lNe_h .+ 1.96 .* lNe_se),
        rho_hat = exp.(lrho_h),
        rho_lo = exp.(lrho_h .- 1.96 .* lrho_se),
        rho_hi = exp.(lrho_h .+ 1.96 .* lrho_se),
        logpost = -Optim.minimum(opt),
        loglik = skyline_reassort_logpdf(stats, lNe_h, lrho_h),
        converged = Optim.converged(opt),
        stats = stats
    )
end

"""
    sample_joint_skyline_hmc(arg::ReassortmentARG; grid_heights=nothing, K=12, τ_Ne=2.0, τ_rho=2.0, order=1, r_corr=0.0, nsamples=400, warmup=200, nleapfrog=8, rng=Random.default_rng())

Run Dual-Averaging HMC over the exact sufficient-statistic joint `(log Ne(h), log ρ(h))`
skyline posterior, initialized at the MAP from [`fit_joint_skyline`](@ref).

Returns `(samples, log_Ne_samples, log_rho_samples, Ne_median, Ne_q025, Ne_q975, rho_median, rho_q025, rho_q975, grid_heights, midpoints, accept_rate, ess)`.
"""
function sample_joint_skyline_hmc(
    arg::ReassortmentARG;
    grid_heights::Union{Nothing, AbstractVector{<:Real}} = nothing,
    K::Int = 12,
    τ_Ne::Real = 2.0,
    τ_rho::Real = 2.0,
    order::Int = 1,
    r_corr::Real = 0.0,
    anchor_Ne::Tuple{Real, Real} = (5.0, 10.0),
    anchor_rho::Tuple{Real, Real} = (-2.0, 10.0),
    nsamples::Int = 400,
    warmup::Int = 200,
    nleapfrog::Int = 8,
    step_size::Float64 = 0.10,
    rng::AbstractRNG = Random.default_rng()
)
    fit = fit_joint_skyline(arg; grid_heights = grid_heights, K = K, τ_Ne = τ_Ne, τ_rho = τ_rho,
                            order = order, r_corr = r_corr, anchor_Ne = anchor_Ne, anchor_rho = anchor_rho)
    gh = fit.grid_heights
    Kb = length(gh) - 1
    stats = fit.stats
    θ_init = vcat(fit.log_Ne_hat, fit.log_rho_hat)

    function logpost(θ)
        lNe = @view θ[1:Kb]
        lrho = @view θ[(Kb + 1):(2 * Kb)]
        ll = skyline_reassort_logpdf(stats, lNe, lrho)
        lp = if r_corr == 0.0
            gmrf_logprior(lNe, gh, τ_Ne; order = order, anchor_mean = anchor_Ne[1], anchor_sd = anchor_Ne[2]) +
            gmrf_logprior(lrho, gh, τ_rho; order = order, anchor_mean = anchor_rho[1], anchor_sd = anchor_rho[2])
        else
            bivariate_gmrf_logprior(lNe, lrho, gh, τ_Ne, τ_rho, r_corr; anchor_Ne = anchor_Ne, anchor_rho = anchor_rho)
        end
        return ll + lp
    end

    hmc = sample_reassort_sc_hmc(logpost, θ_init; nsamples = nsamples, warmup = warmup,
                                 nleapfrog = nleapfrog, step_size = step_size, rng = rng)
    lNe_s = hmc.samples[:, 1:Kb]
    lrho_s = hmc.samples[:, (Kb + 1):(2 * Kb)]

    return (
        samples = hmc.samples,
        log_Ne_samples = lNe_s,
        log_rho_samples = lrho_s,
        Ne_median = [exp(median(@view lNe_s[:, k])) for k in 1:Kb],
        Ne_q025 = [exp(quantile(@view(lNe_s[:, k]), 0.025)) for k in 1:Kb],
        Ne_q975 = [exp(quantile(@view(lNe_s[:, k]), 0.975)) for k in 1:Kb],
        rho_median = [exp(median(@view lrho_s[:, k])) for k in 1:Kb],
        rho_q025 = [exp(quantile(@view(lrho_s[:, k]), 0.025)) for k in 1:Kb],
        rho_q975 = [exp(quantile(@view(lrho_s[:, k]), 0.975)) for k in 1:Kb],
        grid_heights = gh,
        midpoints = fit.midpoints,
        accept_rate = hmc.accept_rate,
        ess = hmc.ess
    )
end

"""
    fit_coupled_skyline(arg::ReassortmentARG; grid_heights=nothing, K=12, τ_Ne=2.0, order=1, prior_α_sd=5.0, maxiters=300)

Model-free empirical test of **prevalence-coupled co-infection dynamics** vs. constant-rate
reassortment (`CoalRe`). Fits the coupled skyline:

    log ρ_k = α0 + α1 * log Ne_k

and compares it against the nested null `α1 = 0` (`log ρ_k ≡ α0`) sharing the exact same
GMRF-regularized `log Ne(h)` skyline.

Returns `(α0_hat, α1_hat, α1_se, lrt_stat, p_value, logpost_coupled, logpost_null, loglik_coupled, loglik_null, log_Ne_hat, log_rho_hat, grid_heights, midpoints)`.
"""
function fit_coupled_skyline(
    arg::ReassortmentARG;
    grid_heights::Union{Nothing, AbstractVector{<:Real}} = nothing,
    K::Int = 12,
    τ_Ne::Real = 2.0,
    order::Int = 1,
    anchor_Ne::Tuple{Real, Real} = (5.0, 10.0),
    prior_α_sd::Real = 5.0,
    maxiters::Int = 300
)
    gh = grid_heights === nothing ? _default_skyline_grid(arg, K) : Float64.(collect(grid_heights))
    Kb = length(gh) - 1
    stats = skyline_sufficient_stats(arg, gh)
    sα = Float64(prior_α_sd)

    tot_c = max(1, sum(stats.coal_counts))
    tot_A = max(1e-6, sum(stats.coal_exposure))
    tot_r = max(1, sum(stats.rec_counts))
    tot_B = max(1e-6, sum(stats.rec_exposure))
    lNe0 = log(tot_A / tot_c)
    lrho0 = log(tot_r / tot_B)

    # 1. Nested null model (α1 ≡ 0): θ_null = [log_Ne[1:K]; α0]
    function neg_lp_null(θ)
        lNe = @view θ[1:Kb]
        α0 = θ[Kb + 1]
        lrho = fill(α0, Kb)
        ll = skyline_reassort_logpdf(stats, lNe, lrho)
        lp = gmrf_logprior(lNe, gh, τ_Ne; order = order, anchor_mean = anchor_Ne[1], anchor_sd = anchor_Ne[2]) -
             0.5 * (α0 / sα)^2
        return -(ll + lp)
    end
    θ_null0 = vcat(fill(lNe0, Kb), [lrho0])
    opt_null = Optim.optimize(neg_lp_null, (G, x) -> ForwardDiff.gradient!(G, neg_lp_null, x),
                              θ_null0, Optim.LBFGS(), Optim.Options(iterations = maxiters, g_tol = 1e-8))
    θ_null_hat = Optim.minimizer(opt_null)
    lp_null = -Optim.minimum(opt_null)
    ll_null = skyline_reassort_logpdf(stats, θ_null_hat[1:Kb], fill(θ_null_hat[Kb + 1], Kb))

    # 2. Coupled model: θ = [log_Ne[1:K]; α0; α1]
    # Because the joint objective is conditionally concave in x and (α0, α1) but not guaranteed
    # jointly concave, run deterministic multi-start optimization over α1 ∈ {0.0, 0.8, -0.5}
    # and retain the highest penalized log-posterior (ensuring Q1_hat >= Q0_hat).
    function neg_lp_coupled(θ)
        lNe = @view θ[1:Kb]
        α0 = θ[Kb + 1]
        α1 = θ[Kb + 2]
        lrho = α0 .+ α1 .* lNe
        ll = skyline_reassort_logpdf(stats, lNe, lrho)
        lp = gmrf_logprior(lNe, gh, τ_Ne; order = order, anchor_mean = anchor_Ne[1], anchor_sd = anchor_Ne[2]) -
             0.5 * ((α0 / sα)^2 + (α1 / sα)^2)
        return -(ll + lp)
    end
    best_opt = nothing
    best_lp_cpl = -Inf
    for α1_init in (0.0, 0.8, -0.5)
        α0_init = θ_null_hat[Kb + 1] - α1_init * mean(θ_null_hat[1:Kb])
        θ_cpl0 = vcat(θ_null_hat[1:Kb], [α0_init, α1_init])
        cand = Optim.optimize(neg_lp_coupled, (G, x) -> ForwardDiff.gradient!(G, neg_lp_coupled, x),
                              θ_cpl0, Optim.LBFGS(), Optim.Options(iterations = maxiters, g_tol = 1e-8))
        cand_lp = -Optim.minimum(cand)
        if cand_lp > best_lp_cpl
            best_lp_cpl = cand_lp
            best_opt = cand
        end
    end
    θ_cpl_hat = Optim.minimizer(best_opt)
    lp_cpl = best_lp_cpl

    lNe_h = θ_cpl_hat[1:Kb]
    α0_h = θ_cpl_hat[Kb + 1]
    α1_h = θ_cpl_hat[Kb + 2]
    lrho_h = α0_h .+ α1_h .* lNe_h
    ll_cpl = skyline_reassort_logpdf(stats, lNe_h, lrho_h)

    H = ForwardDiff.hessian(neg_lp_coupled, θ_cpl_hat)
    H_sym = Symmetric(0.5 .* (H .+ H'))
    α1_se = NaN
    if minimum(eigvals(H_sym)) > 1e-12
        cov_m = inv(Matrix(H_sym))
        α1_se = sqrt(max(0.0, cov_m[Kb + 2, Kb + 2]))
    end

    # Common-objective penalized deviance 2*(max Q1 - max Q0) >= 0 (nominal χ_1^2 reference;
    # for exact frequentist p-values, calibrate via null parametric bootstrap)
    pen_dev = max(0.0, 2.0 * (lp_cpl - lp_null))
    raw_dev = 2.0 * (ll_cpl - ll_null)
    pval = ccdf(Chisq(1), pen_dev)
    mids = Float64[0.5 * (gh[k] + gh[k + 1]) for k in 1:Kb]

    return (
        α0_hat = α0_h,
        α1_hat = α1_h,
        α1_se = α1_se,
        lrt_stat = pen_dev,
        raw_deviance = raw_dev,
        p_value = pval,
        logpost_coupled = lp_cpl,
        logpost_null = lp_null,
        loglik_coupled = ll_cpl,
        loglik_null = ll_null,
        log_Ne_hat = lNe_h,
        log_rho_hat = lrho_h,
        grid_heights = gh,
        midpoints = mids,
        converged = Optim.converged(best_opt)
    )
end
