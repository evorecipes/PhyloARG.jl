# ==============================================================================
# inference.jl
# End-to-end ForwardDiff-driven parameter inference for PhyloARG.jl:
# 1. `fit_reassort_sc_mle`: L-BFGS MLE + exact ForwardDiff Hessian Wald/Laplace
#    standard errors & 95% CIs across `:reassort_sc`, `:constant_coalre`, and
#    `:single_tree` models.
# 2. `sample_reassort_sc_hmc`: Self-contained Dual-Averaging HMC sampler using
#    exact ForwardDiff gradients through ODE trajectories + ReassortSC likelihood.
# ==============================================================================

"""
    fit_reassort_sc_mle(arg::ReassortmentARG, model_builder, θ_init; mode=:reassort_sc, segment=1, nsub=4, maxiters=200)

Find the Maximum Likelihood Estimate (MLE) of unconstrained parameter vector `θ` using
`Optim.LBFGS` with exact `ForwardDiff` gradients, and compute exact `ForwardDiff` Hessian
Wald standard errors at the optimum.

- `mode = :reassort_sc`: prevalence-coupled `reassort_sc_logpdf(arg, model_builder(θ))`
- `mode = :single_tree`: single-segment `single_tree_sc_logpdf(arg, model_builder(θ); segment=segment)`
- `mode = :constant_coalre`: constant-rate `CoalRe` where the last element `θ[end]` is `log(ρ_const)`
  (or pass `profile_rho = true` to optimize `θ` with exact closed-form profile MLE `ρ_mle`!).
"""
function fit_reassort_sc_mle(
    arg::ReassortmentARG,
    model_builder::Function,
    θ_init::AbstractVector{<:Real};
    mode::Symbol = :reassort_sc,
    segment::Int = 1,
    nsub::Int = 4,
    profile_rho::Bool = true,
    lb::Union{Nothing, AbstractVector{<:Real}} = nothing,
    ub::Union{Nothing, AbstractVector{<:Real}} = nothing,
    maxiters::Int = 150
)
    θ0 = Float64.(collect(θ_init))
    d = length(θ0)

    # Pre-extract marginal sub-ARG once when mode == :single_tree
    sub_arg = mode === :single_tree ? marginal_subarg(arg, segment) : arg

    function neg_ll(θ)
        val = if mode === :reassort_sc
            reassort_sc_logpdf(arg, model_builder(θ); nsub = nsub)
        elseif mode === :single_tree
            reassort_sc_logpdf(sub_arg, model_builder(θ); nsub = nsub)
        elseif mode === :constant_coalre
            if profile_rho
                profile_constant_coalre_logpdf(arg, model_builder(θ); nsub = nsub).loglik
            else
                constant_coalre_logpdf(arg, model_builder(θ[1:(end - 1)]), exp(θ[end]); nsub = nsub)
            end
        else
            throw(ArgumentError("mode must be :reassort_sc, :single_tree, or :constant_coalre"))
        end
        return -val
    end

    # Safe wrapper returning large penalty if ODE fails on extreme trial steps
    function safe_neg_ll(θ)
        any(x -> !isfinite(x) || abs(x) > 20.0, θ) && return oftype(sum(θ), 1e12)
        try
            v = neg_ll(θ)
            return isfinite(v) ? v : oftype(v, 1e12)
        catch
            return oftype(sum(θ), 1e12)
        end
    end

    function g!(G, θ)
        try
            ForwardDiff.gradient!(G, safe_neg_ll, θ)
            if !all(isfinite, G)
                fill!(G, 0.0)
            end
        catch
            fill!(G, 0.0)
        end
        return G
    end

    opt = if lb !== nothing && ub !== nothing
        Optim.optimize(
            safe_neg_ll, g!, Float64.(collect(lb)), Float64.(collect(ub)), θ0,
            Optim.Fminbox(Optim.LBFGS()),
            Optim.Options(iterations = maxiters, g_tol = 1e-5, allow_f_increases = true)
        )
    else
        Optim.optimize(
            safe_neg_ll, g!, θ0, Optim.LBFGS(),
            Optim.Options(iterations = maxiters, g_tol = 1e-6, allow_f_increases = true)
        )
    end
    θ_hat = Optim.minimizer(opt)
    ll_hat = -Optim.minimum(opt)

    # Exact observed Fisher Information Matrix at MLE
    H = try
        ForwardDiff.hessian(neg_ll, θ_hat)
    catch
        fill(NaN, d, d)
    end
    se = fill(NaN, d)
    if all(isfinite, H)
        H_sym = Symmetric(0.5 .* (H .+ H'))
        eigs = eigvals(H_sym)
        if minimum(eigs) > 1e-10
            cov_mat = inv(Matrix(H_sym))
            se = sqrt.(max.(0.0, diag(cov_mat)))
        end
    end

    return (
        θ_hat = θ_hat,
        loglik = ll_hat,
        se = se,
        hessian = H,
        converged = Optim.converged(opt),
        iterations = Optim.iterations(opt)
    )
end

"""
    sample_reassort_sc_hmc(logpost_fn, θ_init; nsamples=400, warmup=200, nleapfrog=6, step_size=0.08, target_accept=0.75, rng=Random.default_rng())

Pure-Julia **Dual-Averaging Hamiltonian Monte Carlo (HMC)** sampler with diagonal mass-matrix
adaptation during warmup, driven by exact `ForwardDiff.gradient(logpost_fn, θ)`.

Returns `(samples::Matrix{Float64}, logposts::Vector{Float64}, accept_rate::Float64, step_size::Float64, ess::Vector{Float64})`.
"""
function sample_reassort_sc_hmc(
    logpost_fn::Function,
    θ_init::AbstractVector{<:Real};
    nsamples::Int = 400,
    warmup::Int = 200,
    nleapfrog::Int = 6,
    step_size::Float64 = 0.08,
    target_accept::Float64 = 0.75,
    rng::AbstractRNG = Random.default_rng()
)
    d = length(θ_init)
    θ = Float64.(collect(θ_init))
    total_iters = warmup + nsamples

    function safe_val_grad(x::Vector{Float64})
        any(v -> !isfinite(v) || abs(v) > 25.0, x) && return (-Inf, zeros(d))
        try
            val = Float64(logpost_fn(x))
            isfinite(val) || return (-Inf, zeros(d))
            g = ForwardDiff.gradient(logpost_fn, x)
            all(isfinite, g) || return (-Inf, zeros(d))
            return (val, g)
        catch
            return (-Inf, zeros(d))
        end
    end

    lp, g = safe_val_grad(θ)
    isfinite(lp) || error("Initial θ_init has non-finite log-posterior")

    # Dual averaging (Hoffman & Gelman 2014) state
    ε = step_size
    μ_da = log(10.0 * ε)
    log_ε_bar = log(ε)
    H_bar = 0.0
    γ_da = 0.05
    t0_da = 10.0
    κ_da = 0.75

    # Diagonal inverse mass matrix (estimated during second half of warmup)
    inv_mass = ones(Float64, d)
    sqrt_mass = ones(Float64, d)
    w_mean = zeros(Float64, d)
    w_m2 = zeros(Float64, d)
    w_n = 0

    samples = Matrix{Float64}(undef, nsamples, d)
    logposts = Vector{Float64}(undef, nsamples)
    accepted_post = 0

    for it in 1:total_iters
        # Sample momentum p ~ N(0, M)
        p0 = randn(rng, d) .* sqrt_mass
        K0 = 0.5 * sum((p0 .^ 2) .* inv_mass)

        # Leapfrog integration
        θ_prop = copy(θ)
        p_prop = copy(p0)
        g_prop = copy(g)
        lp_prop = lp
        diverged = false

        p_prop .+= (0.5 * ε) .* g_prop
        for step in 1:nleapfrog
            θ_prop .+= ε .* (inv_mass .* p_prop)
            lp_prop, g_prop = safe_val_grad(θ_prop)
            if !isfinite(lp_prop)
                diverged = true
                break
            end
            if step < nleapfrog
                p_prop .+= ε .* g_prop
            end
        end
        if !diverged
            p_prop .+= (0.5 * ε) .* g_prop
            K_prop = 0.5 * sum((p_prop .^ 2) .* inv_mass)
            log_α = (lp_prop - K_prop) - (lp - K0)
            α = isfinite(log_α) ? min(1.0, exp(min(0.0, log_α))) : 0.0
        else
            α = 0.0
        end

        if rand(rng) < α
            θ = θ_prop
            lp = lp_prop
            g = g_prop
            if it > warmup
                accepted_post += 1
            end
        end

        if it <= warmup
            # Dual averaging step-size update
            m_it = Float64(it)
            w_da = 1.0 / (m_it + t0_da)
            H_bar = (1.0 - w_da) * H_bar + w_da * (target_accept - α)
            log_ε = μ_da - (sqrt(m_it) / γ_da) * H_bar
            ε = clamp(exp(log_ε), 1e-4, 1.0)
            m_pow = m_it^(-κ_da)
            log_ε_bar = m_pow * log_ε + (1.0 - m_pow) * log_ε_bar

            # Collect variance estimates in second half of warmup
            if it > warmup ÷ 2
                w_n += 1
                δ = θ .- w_mean
                w_mean .+= δ ./ w_n
                w_m2 .+= δ .* (θ .- w_mean)
            end
            if it == warmup
                ε = clamp(exp(log_ε_bar), 1e-4, 1.0)
                if w_n >= 10
                    v_est = max.(1e-4, w_m2 ./ (w_n - 1))
                    inv_mass .= clamp.(v_est, 1e-3, 1e2)
                    sqrt_mass .= 1.0 ./ sqrt.(inv_mass)
                end
            end
        else
            k = it - warmup
            @inbounds for j in 1:d
                samples[k, j] = θ[j]
            end
            logposts[k] = lp
        end
    end

    # Simple initial positive sequence ESS estimator per dimension
    ess = Vector{Float64}(undef, d)
    for j in 1:d
        x = @view samples[:, j]
        v = var(x)
        if v <= 1e-18
            ess[j] = 1.0
            continue
        end
        μx = mean(x)
        max_lag = min(nsamples ÷ 2, 50)
        τ = 1.0
        for lag in 1:max_lag
            c = mean((x[1:(nsamples - lag)] .- μx) .* (x[(1 + lag):nsamples] .- μx)) / v
            c <= 0.0 && break
            τ += 2.0 * c
        end
        ess[j] = nsamples / max(1.0, τ)
    end

    return (
        samples = samples,
        logposts = logposts,
        accept_rate = accepted_post / max(1, nsamples),
        step_size = ε,
        ess = ess
    )
end

# ==============================================================================
# Stochastic Finite-Population Trajectory Generator & Pseudo-Marginal MH (PMMH)
# ==============================================================================

"""
    simulate_stochastic_tfgyc(model::SIRCoinfectionModel, tspan; ngrid=200, rng=Random.default_rng()) -> TFGYC{Float64}

Simulate one exact finite-population continuous-time Gillespie SSA epidemic trajectory of
`model` (with directed ordered-pair superinfection propensity `σ β I1 (I1 - 1) / N`) and
project it onto a `TFGYC{Float64}` continuous-coalescent surrogate trajectory for
stochastic-epidemic `ReassortSC` evaluation and [`sample_reassort_sc_pmmh`](@ref).

Note: Records the exact un-clamped total infected count `Y = I1 + I2` (including `0.0` upon
extinction) so downstream likelihood checks can assign zero likelihood (`-Inf`) whenever
active ancestral lineages require an infected population during an extinct interval.
"""
function simulate_stochastic_tfgyc(
    model::SIRCoinfectionModel,
    tspan::Tuple{Real, Real};
    ngrid::Int = 200,
    rng::AbstractRNG = Random.default_rng()
)::TFGYC{Float64}
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    times = collect(range(t0, t1; length = ngrid))
    heights = [t1 - t for t in reverse(times)]
    N = Float64(model.N)
    β = Float64(model.β)
    β2 = Float64(model.β2)
    γ = Float64(model.γ)
    γ2 = Float64(model.γ2)
    σ = Float64(model.σ_co)
    η = Float64(model.η)
    ϕ = Float64(model.phi)

    I1 = round(Int, Float64(model.I0))
    I2 = 0
    R = 0
    S = max(0, round(Int, N) - I1 - I2 - R)

    S_grid = Vector{Float64}(undef, ngrid)
    I1_grid = Vector{Float64}(undef, ngrid)
    I2_grid = Vector{Float64}(undef, ngrid)

    t = t0
    g_idx = 1
    while g_idx <= ngrid && times[g_idx] <= t
        S_grid[g_idx] = Float64(S); I1_grid[g_idx] = Float64(I1); I2_grid[g_idx] = Float64(I2)
        g_idx += 1
    end

    while t < t1 && g_idx <= ngrid
        r_inf1 = (β * S * I1) / N
        r_inf2 = (β2 * S * I2) / N
        r_co = I1 >= 2 ? (σ * β * I1 * (I1 - 1)) / N : 0.0
        r_rec1 = γ * I1
        r_rec2 = γ2 * I2
        r_res = η * I2
        r_tot = r_inf1 + r_inf2 + r_co + r_rec1 + r_rec2 + r_res
        if r_tot <= 0.0
            while g_idx <= ngrid
                S_grid[g_idx] = Float64(S); I1_grid[g_idx] = Float64(I1); I2_grid[g_idx] = Float64(I2)
                g_idx += 1
            end
            break
        end
        dt = randexp(rng) / r_tot
        t_next = t + dt
        while g_idx <= ngrid && times[g_idx] < t_next
            S_grid[g_idx] = Float64(S); I1_grid[g_idx] = Float64(I1); I2_grid[g_idx] = Float64(I2)
            g_idx += 1
        end
        t_next > t1 && break
        t = t_next

        u = rand(rng) * r_tot
        if u < r_inf1 + r_inf2
            S -= 1; I1 += 1
        elseif u < r_inf1 + r_inf2 + r_co
            I1 -= 1; I2 += 1
        elseif u < r_inf1 + r_inf2 + r_co + r_rec1
            I1 -= 1; R += 1
        elseif u < r_inf1 + r_inf2 + r_co + r_rec1 + r_rec2
            I2 -= 1; R += 1
        else
            I2 -= 1; I1 += 1
        end
    end
    while g_idx <= ngrid
        S_grid[g_idx] = Float64(S); I1_grid[g_idx] = Float64(I1); I2_grid[g_idx] = Float64(I2)
        g_idx += 1
    end

    Fs = Vector{Matrix{Float64}}(undef, ngrid)
    Gs = Vector{Matrix{Float64}}(undef, ngrid)
    Ys = Vector{Vector{Float64}}(undef, ngrid)
    Ds = Vector{Vector{Float64}}(undef, ngrid)
    Rs = Vector{Vector{Float64}}(undef, ngrid)
    I2s = Vector{Vector{Float64}}(undef, ngrid)
    Ss = Vector{Vector{Float64}}(undef, ngrid)

    for (hi, ti) in enumerate(ngrid:-1:1)
        Sg = S_grid[ti]
        I1g = I1_grid[ti]
        I2g = I2_grid[ti]
        Ig = I1g + I2g
        tr_tot = (β * Sg * I1g + β2 * Sg * I2g) / N
        Fmat = zeros(Float64, 1, 1)
        Fmat[1, 1] = ϕ * tr_tot
        Gmat = zeros(Float64, 1, 1)
        # Backward reassortment hazard from I2 donors: β2 * S * I2 / (N * I1)
        ρ = I1g >= 1.0 ? (β2 * Sg * I2g) / (N * I1g) : 0.0
        Fs[hi] = Fmat
        Gs[hi] = Gmat
        Ys[hi] = [Ig]
        Ds[hi] = [γ * I1g + γ2 * I2g]
        Rs[hi] = [ρ]
        I2s[hi] = [I2g]
        Ss[hi] = [Sg]
    end
    return TFGYC{Float64}(times, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["I"])
end

"""
    sample_reassort_sc_pmmh(arg, traj_sampler, logprior_fn, θ_init; nparticles=16, nsamples=300, warmup=100, prop_sd=0.10, nsub=2, rng=Random.default_rng())

Exact **Pseudo-Marginal / Particle Marginal Metropolis–Hastings (PMMH)** sampler targeting
the stochastic-trajectory surrogate marginalized posterior:

    p(θ | ARG) ∝ p(θ) · E_{E ~ p(E | θ)}[p_ReassortSC(ARG | E)]

At each proposal `θ'`, draws `nparticles` independent stochastic epidemic trajectories
`E_1, …, E_M = traj_sampler(θ', rng)` (e.g. via [`simulate_stochastic_tfgyc`](@ref)),
assigns zero likelihood (`-Inf`) to any trajectory that hits extinction (`Y == 0`) during
the ARG's active ancestral interval `[0, arg_height(arg)]` (never discarding extinct draws
from the denominator `M`), forms the exact unbiased likelihood estimator
`log p̂_M(ARG | θ') = logsumexp_m(log p(ARG | E_m)) - log(M)`, and performs pseudo-marginal
Metropolis–Hastings acceptance retaining `log p̂_M` for the current state.

Returns `(samples, loglik_hats, accept_rate)`.
"""
function sample_reassort_sc_pmmh(
    arg::ReassortmentARG,
    traj_sampler::Function,
    logprior_fn::Function,
    θ_init::AbstractVector{<:Real};
    nparticles::Int = 16,
    nsamples::Int = 300,
    warmup::Int = 100,
    prop_sd::Union{Real, AbstractVector{<:Real}} = 0.10,
    nsub::Int = 2,
    rng::AbstractRNG = Random.default_rng()
)
    d = length(θ_init)
    θ = Float64.(collect(θ_init))
    sds = prop_sd isa Real ? fill(Float64(prop_sd), d) : Float64.(collect(prop_sd))
    length(sds) == d || throw(DimensionMismatch("prop_sd length must match θ_init"))
    h_active_max = arg_height(arg)

    function _has_active_extinction(tr::TFGYC)::Bool
        for (i, h) in enumerate(tr.heights)
            if h <= h_active_max + 1e-12 && any(y -> y <= 0.0, tr.Ys[i])
                return true
            end
        end
        return false
    end

    function _unbiased_loglik(θv::Vector{Float64})::Float64
        lls = Vector{Float64}(undef, nparticles)
        for m in 1:nparticles
            tr = traj_sampler(θv, rng)
            if _has_active_extinction(tr)
                lls[m] = -Inf
            else
                lls[m] = Float64(reassort_sc_logpdf(arg, tr; nsub = nsub))
            end
        end
        mx = maximum(lls)
        !isfinite(mx) && return -Inf
        # Denominator remains exact `nparticles` (including extinct -Inf particles!)
        s = 0.0
        for ll in lls
            if isfinite(ll)
                s += exp(ll - mx)
            end
        end
        return mx + log(s) - log(Float64(nparticles))
    end

    lp = Float64(logprior_fn(θ))
    ll_hat = isfinite(lp) ? _unbiased_loglik(θ) : -Inf
    isfinite(lp + ll_hat) || error("Initial θ_init has non-finite PMMH log-posterior")

    samples = Matrix{Float64}(undef, nsamples, d)
    ll_hats = Vector{Float64}(undef, nsamples)
    acc_post = 0
    total_iters = warmup + nsamples

    for it in 1:total_iters
        θ_prop = θ .+ randn(rng, d) .* sds
        lp_prop = Float64(logprior_fn(θ_prop))
        if isfinite(lp_prop)
            ll_prop = _unbiased_loglik(θ_prop)
            log_α = (lp_prop + ll_prop) - (lp + ll_hat)
            if isfinite(log_α) && log(rand(rng)) < log_α
                θ = θ_prop
                lp = lp_prop
                ll_hat = ll_prop
                if it > warmup
                    acc_post += 1
                end
            end
        end
        if it > warmup
            k = it - warmup
            @inbounds for j in 1:d
                samples[k, j] = θ[j]
            end
            ll_hats[k] = ll_hat
        end
    end

    return (
        samples = samples,
        loglik_hats = ll_hats,
        accept_rate = acc_post / max(1, nsamples)
    )
end
