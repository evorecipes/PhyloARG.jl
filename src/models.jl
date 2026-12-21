# ==============================================================================
# models.jl
# Compartmental co-infection demographic trajectories (`TFGYC`), pure-Julia
# ForwardDiff-compatible ODE solvers (explicit-I2 and adiabatic-lumped),
# Skyline-beta models, exact Louca-Pennell Congruent Epidemic Pairs, and
# 2-deme Zoonotic Reservoir-Human co-infection models.
# ==============================================================================

"""
    TFGYC{T<:Real} <: PhyloInterfaces.AbstractDemographicTrajectory

Reverse-time structured demographic trajectory with co-infection reassortment hazards:
- `times`: strictly decreasing forward calendar/simulation times (`times[1] == max_time`)
- `heights`: strictly increasing backward heights (`heights[1] == 0.0`, `heights[k] = times[1] - times[k]`)
- `Fs`: `m × m` transmission flux matrices `F[k, l]` (deme `k` transmits to deme `l`, scaled by `phi`)
- `Gs`: `m × m` migration / deme-transition rate matrices `G[k, l]`
- `Ys`: length-`m` infected deme population sizes `Y[k]`
- `Ds`: length-`m` removal fluxes `D[k]`
- `Rs`: length-`m` per-lineage co-infection reassortment hazards `ρ_k(t)` (rate that an active
  multi-segment lineage in deme `k` originated from a co-infected host; multiply by `1 - 2^(1 - s)`
  for total splitting rate of an `s`-segment lineage, or `2^(1 - s)` for a specific unordered split)
- `I2s`: length-`m` co-infected host counts `I_2,k(t)` (explicit or adiabatic quasi-steady-state)
- `Ss`: length-`m` susceptible host counts `S_k(t)`
- `demes`: length-`m` vector of deme names
"""
struct TFGYC{T<:Real} <: AbstractDemographicTrajectory
    times::Vector{Float64}
    heights::Vector{Float64}
    Fs::Vector{Matrix{T}}
    Gs::Vector{Matrix{T}}
    Ys::Vector{Vector{T}}
    Ds::Vector{Vector{T}}
    Rs::Vector{Vector{T}}
    I2s::Vector{Vector{T}}
    Ss::Vector{Vector{T}}
    demes::Vector{String}
end

PhyloInterfaces.demes(traj::TFGYC) = traj.demes
PhyloInterfaces.trajectory_times(traj::TFGYC) = traj.times
PhyloInterfaces.trajectory_heights(traj::TFGYC) = traj.heights
PhyloInterfaces.birth_matrices(traj::TFGYC) = traj.Fs
PhyloInterfaces.migration_matrices(traj::TFGYC) = traj.Gs
PhyloInterfaces.population_vectors(traj::TFGYC) = traj.Ys

"""Return vector of length-`m` per-lineage co-infection reassortment hazards `ρ_k(t)` along `traj`."""
coinfection_hazards(traj::TFGYC) = traj.Rs

"""Return vector of length-`m` co-infected host counts `I2_k(t)` along `traj`."""
coinfected_populations(traj::TFGYC) = traj.I2s

# Fast piecewise-linear interpolation on ascending `heights` grid (ForwardDiff-safe!)
@inline function _interp_bracket(heights::Vector{Float64}, h::Float64)
    n = length(heights)
    if h <= heights[1]
        return 1, 1, 0.0
    elseif h >= heights[end]
        return n, n, 0.0
    end
    idx = searchsortedlast(heights, h)
    idx = clamp(idx, 1, n - 1)
    h0 = heights[idx]
    h1 = heights[idx + 1]
    w = (h1 > h0) ? (h - h0) / (h1 - h0) : 0.0
    return idx, idx + 1, w
end

"""Interpolate `(F, G, Y, R)` at backward height `h` along `traj` (ForwardDiff-compatible)."""
function eval_tfgyc(traj::TFGYC{T}, h::Float64) where {T<:Real}
    i0, i1, w = _interp_bracket(traj.heights, h)
    if i0 == i1
        return traj.Fs[i0], traj.Gs[i0], traj.Ys[i0], traj.Rs[i0]
    end
    omw = 1.0 - w
    F = omw .* traj.Fs[i0] .+ w .* traj.Fs[i1]
    G = omw .* traj.Gs[i0] .+ w .* traj.Gs[i1]
    Y = omw .* traj.Ys[i0] .+ w .* traj.Ys[i1]
    R = omw .* traj.Rs[i0] .+ w .* traj.Rs[i1]
    return F, G, Y, R
end

# ------------------------------------------------------------------------------
# 1. Single-Deme SIR Co-Infection Model (Explicit-I2 and Adiabatic-Lumped)
# ------------------------------------------------------------------------------

"""
    SIRCoinfectionModel

Single-deme compartmental SIR epidemic with host superinfection / co-infection:
- `S + I1 -> I1 + I1` at rate `β * S * I1 / N`
- `S + I2 -> I1 + I2` at rate `β2 * S * I2 / N` (transmits a reassortant with prob `1 - 2^(1-s)`)
- `I1 + I1 -> I1 + I2` at rate `σ_co * β * I1^2 / N` (superinfection)
- `I1 -> R` at rate `γ * I1`
- `I2 -> R` at rate `γ2 * I2`, and optional resolution `I2 -> I1` at rate `η * I2`
- `phi >= 1`: transmission overdispersion (superspreading) multiplier on coalescent rate (`1 + 1/k`)
"""
struct SIRCoinfectionModel{T<:Real}
    β::T
    γ::T
    N::T
    I0::T
    σ_co::T
    γ2::T
    η::T
    β2::T
    phi::T
end

function SIRCoinfectionModel(;
    β::Real = 0.35,
    γ::Real = 0.10,
    N::Real = 2000.0,
    I0::Real = 10.0,
    σ_co::Real = 1.0,
    γ2::Real = 0.50,
    η::Real = 0.0,
    β2::Real = β,
    phi::Real = 1.0
)
    T = promote_type(typeof(β), typeof(γ), typeof(N), typeof(I0),
                     typeof(σ_co), typeof(γ2), typeof(η), typeof(β2), typeof(phi), Float64)
    return SIRCoinfectionModel{T}(
        T(β), T(γ), T(N), T(I0), T(σ_co), T(γ2), T(η), T(β2), T(phi)
    )
end

"""
    solve_tfgyc(model::SIRCoinfectionModel, tspan; mode=:explicit_I2, res=400, reltol=1e-9, abstol=1e-11) -> TFGYC

Integrate `SIRCoinfectionModel` forward over `tspan = (t0, t_end)` and return a reverse-time
`TFGYC` trajectory. `ForwardDiff`-differentiable with respect to all model parameters.

- `mode = :explicit_I2`: Exact 4-compartment ODE `(S, I1, I2, R)` with exact reassortment
  hazard `ρ(t) = (β2 * S * I2 / N) / I1`.
- `mode = :adiabatic`: Quasi-steady-state elimination `I2*(t) = (σ_co * β / (γ2 + η)) * I^2 / N`,
  yielding `ρ(t) = (β2 * S / N) * (σ_co * β / (γ2 + η)) * (I / N)`.
"""
function solve_tfgyc(
    m::SIRCoinfectionModel{T},
    tspan::Tuple{Float64, Float64};
    mode::Symbol = :explicit_I2,
    res::Int = 400,
    reltol::Float64 = 1e-9,
    abstol::Float64 = 1e-11
)::TFGYC{T} where {T<:Real}
    saveat = collect(range(tspan[1], tspan[2]; length = res))
    eps_y = T(1e-9)

    if mode === :explicit_I2
        function rhs_explicit!(du, u, p, t)
            S, I1, I2, R = u
            invN = one(T) / m.N
            tr1 = m.β * S * I1 * invN
            tr2 = m.β2 * S * I2 * invN
            co = m.σ_co * m.β * I1 * I1 * invN
            du[1] = -(tr1 + tr2)
            du[2] = tr1 + tr2 - co - m.γ * I1 + m.η * I2
            du[3] = co - (m.γ2 + m.η) * I2
            du[4] = m.γ * I1 + m.γ2 * I2
            return nothing
        end
        u0 = T[m.N - m.I0, m.I0, zero(T), zero(T)]
        prob = ODEProblem(rhs_explicit!, u0, tspan)
        sol = solve(prob, Tsit5(); saveat = saveat, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) || error("SIRCoinfectionModel ODE failed: $(sol.retcode)")

        nt = length(sol.t)
        times_rev = reverse(Float64.(sol.t))
        heights = [max(0.0, times_rev[1] - t) for t in times_rev]
        Fs = Vector{Matrix{T}}(undef, nt)
        Gs = Vector{Matrix{T}}(undef, nt)
        Ys = Vector{Vector{T}}(undef, nt)
        Ds = Vector{Vector{T}}(undef, nt)
        Rs = Vector{Vector{T}}(undef, nt)
        I2s = Vector{Vector{T}}(undef, nt)
        Ss = Vector{Vector{T}}(undef, nt)

        for idx in 1:nt
            fi = nt - idx + 1
            S = max(zero(T), sol.u[fi][1])
            I1 = max(eps_y, sol.u[fi][2])
            I2 = max(zero(T), sol.u[fi][3])
            tr1 = m.β * S * I1 / m.N
            tr2 = m.β2 * S * I2 / m.N
            # Effective single-deme population and coalescent flux (including overdispersion phi)
            Y_eff = I1 + I2
            F_coal = m.phi * (tr1 + tr2)
            # Per-lineage rate of originating from a co-infected donor I2:
            # flux of new infections produced by I2 divided by recipient pool I1
            rho = tr2 / I1
            Fs[idx] = reshape(T[F_coal], 1, 1)
            Gs[idx] = zeros(T, 1, 1)
            Ys[idx] = T[Y_eff]
            Ds[idx] = T[m.γ * I1 + m.γ2 * I2]
            Rs[idx] = T[rho]
            I2s[idx] = T[I2]
            Ss[idx] = T[S]
        end
        return TFGYC{T}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["I"])

    elseif mode === :adiabatic
        function rhs_adiab!(du, u, p, t)
            S, I, R = u
            tr = m.β * S * I / m.N
            du[1] = -tr
            du[2] = tr - m.γ * I
            du[3] = m.γ * I
            return nothing
        end
        u0 = T[m.N - m.I0, m.I0, zero(T)]
        prob = ODEProblem(rhs_adiab!, u0, tspan)
        sol = solve(prob, Tsit5(); saveat = saveat, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) || error("SIRCoinfectionModel adiabatic ODE failed: $(sol.retcode)")

        nt = length(sol.t)
        times_rev = reverse(Float64.(sol.t))
        heights = [max(0.0, times_rev[1] - t) for t in times_rev]
        Fs = Vector{Matrix{T}}(undef, nt)
        Gs = Vector{Matrix{T}}(undef, nt)
        Ys = Vector{Vector{T}}(undef, nt)
        Ds = Vector{Vector{T}}(undef, nt)
        Rs = Vector{Vector{T}}(undef, nt)
        I2s = Vector{Vector{T}}(undef, nt)
        Ss = Vector{Vector{T}}(undef, nt)
        tau2 = one(T) / (m.γ2 + m.η)

        for idx in 1:nt
            fi = nt - idx + 1
            S = max(zero(T), sol.u[fi][1])
            I = max(eps_y, sol.u[fi][2])
            tr = m.β * S * I / m.N
            I2_star = m.σ_co * m.β * tau2 * (I * I / m.N)
            rho = (m.β2 * S / m.N) * (I2_star / I)
            Fs[idx] = reshape(T[m.phi * tr], 1, 1)
            Gs[idx] = zeros(T, 1, 1)
            Ys[idx] = T[I]
            Ds[idx] = T[m.γ * I]
            Rs[idx] = T[rho]
            I2s[idx] = T[I2_star]
            Ss[idx] = T[S]
        end
        return TFGYC{T}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["I"])
    else
        throw(ArgumentError("mode must be :explicit_I2 or :adiabatic, got $mode"))
    end
end

# ------------------------------------------------------------------------------
# 2. Skyline Time-Varying β(t) SIR Co-Infection Model (Theorem 2: FIM Rank)
# ------------------------------------------------------------------------------

"""
    SkylineSIRCoinfectionModel

Piecewise-constant (or smooth-transition) transmission rate `β(t)` SIR co-infection model
for testing Fisher Information Matrix identifiability of `(β_1, ..., β_K, N, σ_co)` when
transmission changes over time (e.g., lockdown vs. herd immunity).
"""
struct SkylineSIRCoinfectionModel{T<:Real}
    βs::Vector{T}
    changepoints::Vector{Float64}   # length = length(βs) - 1, ascending in forward time
    smooth_width::Float64           # logistic smoothing width (>0 keeps ODE smooth for ForwardDiff)
    γ::T
    N::T
    I0::T
    σ_co::T
    γ2::T
    phi::T
end

function SkylineSIRCoinfectionModel(;
    βs::AbstractVector{<:Real},
    changepoints::AbstractVector{<:Real},
    smooth_width::Float64 = 0.5,
    γ::Real = 0.10,
    N::Real = 2000.0,
    I0::Real = 10.0,
    σ_co::Real = 1.0,
    γ2::Real = 0.50,
    phi::Real = 1.0
)
    length(changepoints) == length(βs) - 1 ||
        throw(ArgumentError("length(changepoints) must equal length(βs) - 1"))
    T = promote_type(eltype(βs), typeof(γ), typeof(N), typeof(I0),
                     typeof(σ_co), typeof(γ2), typeof(phi), Float64)
    return SkylineSIRCoinfectionModel{T}(
        T.(collect(βs)), Float64.(collect(changepoints)), smooth_width,
        T(γ), T(N), T(I0), T(σ_co), T(γ2), T(phi)
    )
end

@inline function eval_skyline_beta(m::SkylineSIRCoinfectionModel{T}, t::Float64)::T where {T<:Real}
    val = m.βs[1]
    w = m.smooth_width
    for k in eachindex(m.changepoints)
        tc = m.changepoints[k]
        s = w > 0.0 ? inv(1.0 + exp(-(t - tc) / w)) : (t >= tc ? 1.0 : 0.0)
        val += (m.βs[k + 1] - m.βs[k]) * s
    end
    return val
end

function solve_tfgyc(
    m::SkylineSIRCoinfectionModel{T},
    tspan::Tuple{Float64, Float64};
    mode::Symbol = :explicit_I2,
    res::Int = 400,
    reltol::Float64 = 1e-9,
    abstol::Float64 = 1e-11
)::TFGYC{T} where {T<:Real}
    saveat = collect(range(tspan[1], tspan[2]; length = res))
    eps_y = T(1e-9)

    if mode === :explicit_I2
        function rhs!(du, u, p, t)
            S, I1, I2, R = u
            βt = eval_skyline_beta(m, Float64(t))
            invN = one(T) / m.N
            tr1 = βt * S * I1 * invN
            tr2 = βt * S * I2 * invN
            co = m.σ_co * βt * I1 * I1 * invN
            du[1] = -(tr1 + tr2)
            du[2] = tr1 + tr2 - co - m.γ * I1
            du[3] = co - m.γ2 * I2
            du[4] = m.γ * I1 + m.γ2 * I2
            return nothing
        end
        u0 = T[m.N - m.I0, m.I0, zero(T), zero(T)]
        sol = solve(ODEProblem(rhs!, u0, tspan), Tsit5(); saveat = saveat, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) || error("SkylineSIR ODE failed: $(sol.retcode)")

        nt = length(sol.t)
        times_rev = reverse(Float64.(sol.t))
        heights = [max(0.0, times_rev[1] - t) for t in times_rev]
        Fs = Vector{Matrix{T}}(undef, nt)
        Gs = Vector{Matrix{T}}(undef, nt)
        Ys = Vector{Vector{T}}(undef, nt)
        Ds = Vector{Vector{T}}(undef, nt)
        Rs = Vector{Vector{T}}(undef, nt)
        I2s = Vector{Vector{T}}(undef, nt)
        Ss = Vector{Vector{T}}(undef, nt)

        for idx in 1:nt
            fi = nt - idx + 1
            t_val = Float64(sol.t[fi])
            βt = eval_skyline_beta(m, t_val)
            S = max(zero(T), sol.u[fi][1])
            I1 = max(eps_y, sol.u[fi][2])
            I2 = max(zero(T), sol.u[fi][3])
            tr1 = βt * S * I1 / m.N
            tr2 = βt * S * I2 / m.N
            Fs[idx] = reshape(T[m.phi * (tr1 + tr2)], 1, 1)
            Gs[idx] = zeros(T, 1, 1)
            Ys[idx] = T[I1 + I2]
            Ds[idx] = T[m.γ * I1 + m.γ2 * I2]
            Rs[idx] = T[tr2 / I1]
            I2s[idx] = T[I2]
            Ss[idx] = T[S]
        end
        return TFGYC{T}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["I"])
    else
        function rhs_a!(du, u, p, t)
            S, I, R = u
            βt = eval_skyline_beta(m, Float64(t))
            tr = βt * S * I / m.N
            du[1] = -tr
            du[2] = tr - m.γ * I
            du[3] = m.γ * I
            return nothing
        end
        u0 = T[m.N - m.I0, m.I0, zero(T)]
        sol = solve(ODEProblem(rhs_a!, u0, tspan), Tsit5(); saveat = saveat, reltol = reltol, abstol = abstol)
        SciMLBase.successful_retcode(sol) || error("SkylineSIR adiabatic ODE failed: $(sol.retcode)")

        nt = length(sol.t)
        times_rev = reverse(Float64.(sol.t))
        heights = [max(0.0, times_rev[1] - t) for t in times_rev]
        Fs = Vector{Matrix{T}}(undef, nt)
        Gs = Vector{Matrix{T}}(undef, nt)
        Ys = Vector{Vector{T}}(undef, nt)
        Ds = Vector{Vector{T}}(undef, nt)
        Rs = Vector{Vector{T}}(undef, nt)
        I2s = Vector{Vector{T}}(undef, nt)
        Ss = Vector{Vector{T}}(undef, nt)
        for idx in 1:nt
            fi = nt - idx + 1
            βt = eval_skyline_beta(m, Float64(sol.t[fi]))
            S = max(zero(T), sol.u[fi][1])
            I = max(eps_y, sol.u[fi][2])
            tr = βt * S * I / m.N
            I2s_val = (m.σ_co * βt / m.γ2) * (I * I / m.N)
            rho = (βt * S / m.N) * (I2s_val / I)
            Fs[idx] = reshape(T[m.phi * tr], 1, 1)
            Gs[idx] = zeros(T, 1, 1)
            Ys[idx] = T[I]
            Ds[idx] = T[m.γ * I]
            Rs[idx] = T[rho]
            I2s[idx] = T[I2s_val]
            Ss[idx] = T[S]
        end
        return TFGYC{T}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["I"])
    end
end

# ------------------------------------------------------------------------------
# 3. Exact Louca-Pennell Congruent Epidemic Pair (Theorem 1 / Figure 1 Demo!)
# ------------------------------------------------------------------------------

"""
    build_congruent_pair(base::TFGYC{Float64}; scale_fn) -> (traj_A, traj_B)

Construct a second epidemic trajectory `traj_B` that is **strictly congruent** to
`traj_A = base` on every single non-recombining tree (identical pairwise coalescent rate
`λ_coal(t) = 2 F(t) / Y(t)^2` to machine precision at all times `t`), while scaling
prevalence and effective transmission jointly by `m(t) = scale_fn(t) > 0`:

- `Y_B(t) = m(t) * Y_A(t)` (e.g. lockdown suppresses prevalence by factor `m(t)`)
- `F_B(t) = m(t)^2 * F_A(t)` so that `β_eff,B(t) = F_B(t)/Y_B(t) = m(t) * β_eff,A(t)`
  and therefore `2 F_B(t) / Y_B(t)^2 == 2 F_A(t) / Y_A(t)^2` **identically**!
- Meanwhile, the co-infection reassortment hazard scales as `ρ_B(t) = m(t)^2 * ρ_A(t)`
  (or `m(t)^3 * ρ_A(t)` when superinfection rate also scales with `β(t) = m(t) β_A`),
  cleanly separating `traj_A` and `traj_B` under `ReassortSC` even though both
  single-tree SC and constant-rate `CoalRe` assign `Δℓ ≡ 0`!
"""
function build_congruent_pair(
    traj_A::TFGYC{Float64};
    scale_fn::Function = t -> 0.35,
    beta_scales_with_m::Bool = true
)::Tuple{TFGYC{Float64}, TFGYC{Float64}}
    nt = length(traj_A.times)
    Fs_B = Vector{Matrix{Float64}}(undef, nt)
    Gs_B = Vector{Matrix{Float64}}(undef, nt)
    Ys_B = Vector{Vector{Float64}}(undef, nt)
    Ds_B = Vector{Vector{Float64}}(undef, nt)
    Rs_B = Vector{Vector{Float64}}(undef, nt)
    I2s_B = Vector{Vector{Float64}}(undef, nt)
    Ss_B = Vector{Vector{Float64}}(undef, nt)

    p_exp = beta_scales_with_m ? 3 : 2
    for i in 1:nt
        t = traj_A.times[i]
        m = Float64(scale_fn(t))
        m > 0.0 || error("scale_fn($t) must be strictly positive, got $m")
        # Pairwise coalescent rate = 2 F / Y^2 -> scaling Y -> m Y and F -> m^2 F keeps 2 F / Y^2 invariant!
        Ys_B[i] = m .* traj_A.Ys[i]
        Fs_B[i] = (m^2) .* traj_A.Fs[i]
        Gs_B[i] = m .* traj_A.Gs[i]
        Ds_B[i] = m .* traj_A.Ds[i]
        # Reassortment hazard ρ(t) ∝ β_eff(t) * (β(t)/γ2) * (I(t)/N):
        # β_eff -> m β_eff, I -> m I, (and β -> m β if lockdown) => ρ -> m^2 (or m^3) ρ
        Rs_B[i] = (m^p_exp) .* traj_A.Rs[i]
        I2s_B[i] = (m^(p_exp - 1)) .* traj_A.I2s[i]
        Ss_B[i] = copy(traj_A.Ss[i])
    end

    traj_B = TFGYC{Float64}(
        copy(traj_A.times), copy(traj_A.heights),
        Fs_B, Gs_B, Ys_B, Ds_B, Rs_B, I2s_B, Ss_B, copy(traj_A.demes)
    )
    return traj_A, traj_B
end

# ------------------------------------------------------------------------------
# 4. Two-Deme Zoonotic Reservoir-Human Co-Infection Model (Theorem 3)
# ------------------------------------------------------------------------------

"""
    ZoonoticCoinfectionModel

Two-deme endemic reservoir (`R`, deme 1) + stuttering human spillover (`H`, deme 2)
compartmental co-infection model (e.g., MERS-CoV camel–human or Lassa rodent–human):
- Endemic reservoir `R` maintained by host turnover `μ_R` with high prevalence `I_R / N_R`
  and strong within-reservoir co-infection hazard `ρ_R(t)`.
- Directional spillover `R -> H` at rate `β_RH * S_H * I_R / N_R`.
- Sub-critical human-to-human transmission `β_HH < γ_H` (`R0_H < 1`) with tiny prevalence
  `I_H / N_H << I_R / N_R`, yielding `ρ_H(t) << ρ_R(t)`.
"""
struct ZoonoticCoinfectionModel{T<:Real}
    β_RR::T
    γ_R::T
    μ_R::T
    N_R::T
    I_R0::T
    β_RH::T
    β_HH::T
    γ_H::T
    N_H::T
    I_H0::T
    σ_R::T
    σ_H::T
    γ2_R::T
    γ2_H::T
end

function ZoonoticCoinfectionModel(;
    β_RR::Real = 0.30,
    γ_R::Real = 0.10,
    μ_R::Real = 0.02,
    N_R::Real = 1000.0,
    I_R0::Real = 120.0,
    β_RH::Real = 0.002,
    β_HH::Real = 0.05,
    γ_H::Real = 0.10,
    N_H::Real = 100_000.0,
    I_H0::Real = 5.0,
    σ_R::Real = 1.0,
    σ_H::Real = 1.0,
    γ2_R::Real = 0.30,
    γ2_H::Real = 0.30
)
    T = promote_type(typeof(β_RR), typeof(γ_R), typeof(μ_R), typeof(N_R), typeof(I_R0),
                     typeof(β_RH), typeof(β_HH), typeof(γ_H), typeof(N_H), typeof(I_H0),
                     typeof(σ_R), typeof(σ_H), typeof(γ2_R), typeof(γ2_H), Float64)
    return ZoonoticCoinfectionModel{T}(
        T(β_RR), T(γ_R), T(μ_R), T(N_R), T(I_R0),
        T(β_RH), T(β_HH), T(γ_H), T(N_H), T(I_H0),
        T(σ_R), T(σ_H), T(γ2_R), T(γ2_H)
    )
end

function solve_tfgyc(
    m::ZoonoticCoinfectionModel{T},
    tspan::Tuple{Float64, Float64};
    res::Int = 400,
    reltol::Float64 = 1e-9,
    abstol::Float64 = 1e-11
)::TFGYC{T} where {T<:Real}
    saveat = collect(range(tspan[1], tspan[2]; length = res))
    eps_y = T(1e-9)

    # State: [S_R, I1_R, I2_R, S_H, I1_H, I2_H]
    function rhs!(du, u, p, t)
        S_R, I1_R, I2_R, S_H, I1_H, I2_H = u
        I_R = I1_R + I2_R
        I_H = I1_H + I2_H
        tr_RR1 = m.β_RR * S_R * I1_R / m.N_R
        tr_RR2 = m.β_RR * S_R * I2_R / m.N_R
        co_R = m.σ_R * m.β_RR * I1_R * I1_R / m.N_R

        spill1 = m.β_RH * (S_H / m.N_H) * I1_R
        spill2 = m.β_RH * (S_H / m.N_H) * I2_R
        tr_HH1 = m.β_HH * S_H * I1_H / m.N_H
        tr_HH2 = m.β_HH * S_H * I2_H / m.N_H
        co_H = m.σ_H * m.β_HH * I1_H * I1_H / m.N_H

        du[1] = m.μ_R * (m.N_R - S_R) - (tr_RR1 + tr_RR2)
        du[2] = tr_RR1 + tr_RR2 - co_R - (m.γ_R + m.μ_R) * I1_R
        du[3] = co_R - (m.γ2_R + m.μ_R) * I2_R

        du[4] = -(spill1 + spill2 + tr_HH1 + tr_HH2)
        du[5] = spill1 + spill2 + tr_HH1 + tr_HH2 - co_H - m.γ_H * I1_H
        du[6] = co_H - m.γ2_H * I2_H
        return nothing
    end

    # Start near endemic reservoir equilibrium if feasible
    S_R0 = min(m.N_R - m.I_R0, m.N_R * (m.γ_R + m.μ_R) / m.β_RR)
    I2_R0 = (m.σ_R * m.β_RR / (m.γ2_R + m.μ_R)) * (m.I_R0^2 / m.N_R)
    u0 = T[S_R0, max(eps_y, m.I_R0 - I2_R0), I2_R0, m.N_H - m.I_H0, m.I_H0, zero(T)]
    sol = solve(ODEProblem(rhs!, u0, tspan), Tsit5(); saveat = saveat, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) || error("ZoonoticCoinfectionModel ODE failed: $(sol.retcode)")

    nt = length(sol.t)
    times_rev = reverse(Float64.(sol.t))
    heights = [max(0.0, times_rev[1] - t) for t in times_rev]
    Fs = Vector{Matrix{T}}(undef, nt)
    Gs = Vector{Matrix{T}}(undef, nt)
    Ys = Vector{Vector{T}}(undef, nt)
    Ds = Vector{Vector{T}}(undef, nt)
    Rs = Vector{Vector{T}}(undef, nt)
    I2s = Vector{Vector{T}}(undef, nt)
    Ss = Vector{Vector{T}}(undef, nt)

    for idx in 1:nt
        fi = nt - idx + 1
        S_R = max(zero(T), sol.u[fi][1])
        I1_R = max(eps_y, sol.u[fi][2])
        I2_R = max(zero(T), sol.u[fi][3])
        S_H = max(zero(T), sol.u[fi][4])
        I1_H = max(eps_y, sol.u[fi][5])
        I2_H = max(zero(T), sol.u[fi][6])

        tr_RR = m.β_RR * S_R * (I1_R + I2_R) / m.N_R
        spill = m.β_RH * (S_H / m.N_H) * (I1_R + I2_R)
        tr_HH = m.β_HH * S_H * (I1_H + I2_H) / m.N_H

        F = zeros(T, 2, 2)
        F[1, 1] = tr_RR
        F[1, 2] = spill
        F[2, 2] = tr_HH

        rho_R = (m.β_RR * S_R * I2_R / m.N_R) / I1_R
        rho_H = (m.β_HH * S_H * I2_H / m.N_H) / I1_H

        Fs[idx] = F
        Gs[idx] = zeros(T, 2, 2)
        Ys[idx] = T[I1_R + I2_R, I1_H + I2_H]
        Ds[idx] = T[(m.γ_R + m.μ_R) * I1_R + (m.γ2_R + m.μ_R) * I2_R, m.γ_H * I1_H + m.γ2_H * I2_H]
        Rs[idx] = T[rho_R, rho_H]
        I2s[idx] = T[I2_R, I2_H]
        Ss[idx] = T[S_R, S_H]
    end

    return TFGYC{T}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, ["Reservoir", "Human"])
end
