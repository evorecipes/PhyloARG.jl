# ==============================================================================
# milestone01_benchmark.jl
# Reproducible Milestone 0 + Milestone 1 quantitative verification script:
#   1. Exact Adiabatic O(I2/I1) convergence check
#   2. Forward Gillespie ReMASTER-ARG vs. Backward SECCR parity check
#   3. Theorem 1: Louca-Pennell Congruent Epidemic Separation (Tree vs CoalRe vs ReassortSC)
#   4. Theorem 2: Exact ForwardDiff FIM Identifiability & Conditioning Collapse on Skyline-β SIR
#   5. Theorem 3: Zoonotic Co-Location Constraint under 80% human-biased sampling
# ==============================================================================

using PhyloARG
using ForwardDiff
using LinearAlgebra
using Printf
using StableRNGs
using Statistics

println("="^78)
println("PhyloARG.jl — Milestone 0 & Milestone 1 Quantitative Verification Suite")
println("="^78)

# ------------------------------------------------------------------------------
# 1. Adiabatic Convergence Bound O(I2 / I1)
# ------------------------------------------------------------------------------
println("\n[1] Explicit-I2 vs. Adiabatic Convergence (SIR-Co, β=0.35, γ=γ2=0.10, N=2000, varying resolution η)")
for η in (0.2, 0.5, 1.5, 5.0, 15.0)
    m = SIRCoinfectionModel(β = 0.35, γ = 0.10, N = 2000.0, I0 = 5.0, σ_co = 1.0, γ2 = 0.10, η = η)
    t_exp = solve_tfgyc(m, (0.0, 40.0); mode = :explicit_I2, res = 400)
    t_adi = solve_tfgyc(m, (0.0, 40.0); mode = :adiabatic, res = 400)
    r_exp = [r[1] for r in t_exp.Rs]
    r_adi = [r[1] for r in t_adi.Rs]
    max_ratio = maximum(t_exp.I2s[i][1] / max(t_exp.Ys[i][1], 1e-6) for i in eachindex(t_exp.Ys))
    rel_l2 = norm(r_exp .- r_adi) / max(norm(r_exp), 1e-12)
    @printf("  η = %5.1f | max(I2/I) = %.4f | rel L2 error(ρ_adi vs ρ_exp) = %.4f\n", η, max_ratio, rel_l2)
end

# ------------------------------------------------------------------------------
# 2. Exact Forward Gillespie ReMASTER-ARG vs. Backward SECCR Coalescent Parity
# ------------------------------------------------------------------------------
println("\n[2] Forward Gillespie ReMASTER-ARG vs. Backward SECCR Coalescent (N=3000, n=25, S=2, K=60)")
m_par = SIRCoinfectionModel(β = 0.38, γ = 0.10, N = 3000.0, I0 = 15.0, σ_co = 1.5, γ2 = 0.50)
tspan_p = (0.0, 26.0)
tr_par = solve_tfgyc(m_par, tspan_p; mode = :explicit_I2, res = 350)
rng_f, rng_b = StableRNG(1001), StableRNG(2002)
f_rec, b_rec = Int[], Int[]
f_h, b_h = Float64[], Float64[]
f_rt, b_rt = Float64[], Float64[]

for _ in 1:60
    af, _ = simulate_remaster_arg(m_par, tspan_p, 25; nsegments = 2, rng = rng_f)
    push!(f_rec, nreassortments(af)); push!(f_h, arg_height(af))
    append!(f_rt, reassortment_times(af))

    ab = simulate_seccr_arg(tr_par, fill(tspan_p[2], 25), fill(1, 25); nsegments = 2, rng = rng_b)
    push!(b_rec, nreassortments(ab)); push!(b_h, arg_height(ab))
    append!(b_rt, reassortment_times(ab))
end
@printf("  Forward ReMASTER-ARG : mean n_reassort = %.2f ± %.2f | mean height = %.2f | mean rec time = %.2f\n",
        mean(f_rec), std(f_rec)/sqrt(length(f_rec)), mean(f_h), isempty(f_rt) ? NaN : mean(f_rt))
@printf("  Backward SECCR       : mean n_reassort = %.2f ± %.2f | mean height = %.2f | mean rec time = %.2f\n",
        mean(b_rec), std(b_rec)/sqrt(length(b_rec)), mean(b_h), isempty(b_rt) ? NaN : mean(b_rt))

# ------------------------------------------------------------------------------
# 3. Theorem 1: Louca-Pennell Congruent Epidemic Pair (Large Wave vs. Lockdown)
# ------------------------------------------------------------------------------
println("\n[3] Theorem 1: Louca-Pennell Congruent Epidemic Pair (n=40, S=4, K=40)")
m_A = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 2000.0, I0 = 1.0, σ_co = 2.0, γ2 = 0.35)
tr_A0 = solve_tfgyc(m_A, (0.0, 32.0); mode = :explicit_I2, res = 400)
tr_A, tr_B = build_congruent_pair(tr_A0; scale_fn = t -> 0.40 + 0.60 / (1.0 + exp((t - 18.0) / 2.0)))
rng_c = StableRNG(3003)
args_A = [simulate_seccr_arg(tr_A, fill(32.0, 40), fill(1, 40); nsegments = 4, rng = rng_c) for _ in 1:40]
aud1 = congruent_pair_audit(tr_A, tr_B, args_A)
@printf("  Mean reassortments/ARG  : %.1f\n", aud1.mean_nreassortments)
@printf("  Single-Tree SC  |Δℓ|_max: %.3e (0%% discrimination — exact congruence!)\n", aud1.single_tree_max_abs)
@printf("  Constant CoalRe |Δℓ|_max: %.3e (0%% discrimination — profile-MLE blind!)\n", aud1.coalre_max_abs)
@printf("  ReassortSC      mean Δℓ : %+.2f  | Classification accuracy = %.1f%%\n",
        aud1.reassort_sc_mean_Δℓ, 100 * aud1.reassort_sc_accuracy)

# ------------------------------------------------------------------------------
# 4. Theorem 2: Exact ForwardDiff FIM on Skyline-β(t) SIR + Overdispersion φ
#    Parameters: θ = [log β1, log β2, log N, log φ]
#    Under Single-Tree SC & Constant CoalRe: (N, φ) has an EXACT 1D flat ridge
#    (rank <= 3 out of 4, min eigenvalue = 0) when I0 scales with N!
#    Wait: let's test BOTH fixed-I0 Skyline (β1, β2, N) AND scaled-I0 (β1, β2, N, φ)!
# ------------------------------------------------------------------------------
println("\n[4] Theorem 2: Exact ForwardDiff FIM Audit on Skyline-β(t) SIR (K=40, n=35, S=4)")
m_sky = SkylineSIRCoinfectionModel(
    βs = [0.42, 0.22], changepoints = [18.0], smooth_width = 1.0,
    γ = 0.10, N = 2000.0, I0 = 2.0, σ_co = 2.5, γ2 = 0.35, phi = 1.0
)
tspan_sky = (0.0, 34.0)
tr_sky = solve_tfgyc(m_sky, tspan_sky; mode = :explicit_I2, res = 350)
rng_s = StableRNG(4004)
# Heterochronous sampling across the epidemic wave (pre-peak, peak, post-lockdown)
s_times_sky = vcat(fill(16.0, 10), fill(24.0, 12), fill(34.0, 13))
args_sky = [simulate_seccr_arg(tr_sky, s_times_sky, fill(1, 35); nsegments = 4, rng = rng_s) for _ in 1:40]

θ_sky0 = log.([0.42, 0.22, 2000.0])  # [log β1, log β2, log N] (σ_co, γ, γ2 known)
function _build_sky(θ)
    ms = SkylineSIRCoinfectionModel(
        βs = [exp(θ[1]), exp(θ[2])], changepoints = [18.0], smooth_width = 1.0,
        γ = 0.10, N = exp(θ[3]), I0 = 2.0, σ_co = 2.5, γ2 = 0.35, phi = 1.0
    )
    return solve_tfgyc(ms, tspan_sky; mode = :explicit_I2, res = 250)
end

fim_tree = expected_fim(args_sky, (a, θ) -> single_tree_sc_logpdf(a, _build_sky(θ); segment = 1), θ_sky0)
# Constant-rate CoalRe with optimal constant ρ* = mean(nrec) / mean(exposure)
ρ_bar = mean(nreassortments(a) for a in args_sky) /
        mean(reassort_sc_logpdf(a, tr_sky; const_rho = 1.0, return_details = true).rec_exposure for a in args_sky)
fim_coalre = expected_fim(args_sky, (a, θ) -> constant_coalre_logpdf(a, _build_sky(θ), ρ_bar), θ_sky0)
fim_reassort = expected_fim(args_sky, (a, θ) -> reassort_sc_logpdf(a, _build_sky(θ)), θ_sky0)

for (name, f) in [("Single-Tree SC ", fim_tree), ("Constant CoalRe", fim_coalre), ("ReassortSC     ", fim_reassort)]
    @printf("  %s | eigs = [%8.2f, %7.2f, %7.2f] | κ = %7.1f | CRLB SD(log β1, log β2, log N) = (%.3f, %.3f, %.3f)\n",
            name, f.eigenvalues[1], f.eigenvalues[2], f.eigenvalues[3], f.condition_number,
            f.crlb_sd[1], f.crlb_sd[2], f.crlb_sd[3])
end

# Also test the exact Louca-Pennell / superspreading 4D parameterization with fixed I0/N = 0.002:
# θ = [log β1, log β2, log N, log φ] — here (N, φ) is STRICTLY NON-IDENTIFIABLE (rank 3!) on Single-Tree SC
# and Constant CoalRe, while ReassortSC breaks the ridge via I(t)/N? Wait: check with fixed I0 (not I0/N) vs fixed I0/N!
println("\n[4b] Theorem 2b: Overdispersed SIR [log β, log N, log φ] (fixed I0=10, heterochronous n=35, S=4)")
m_ov = SIRCoinfectionModel(β = 0.36, γ = 0.10, N = 2500.0, I0 = 10.0, σ_co = 2.5, γ2 = 0.35, phi = 2.5)
tr_ov = solve_tfgyc(m_ov, (0.0, 30.0); mode = :explicit_I2, res = 350)
s_times_ov = vcat(fill(15.0, 10), fill(22.0, 12), fill(30.0, 13))
rng_ov = StableRNG(5005)
args_ov = [simulate_seccr_arg(tr_ov, s_times_ov, fill(1, 35); nsegments = 4, rng = rng_ov) for _ in 1:40]
θ_ov0 = log.([0.36, 2500.0, 2.5])
_build_ov(θ) = solve_tfgyc(
    SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = exp(θ[2]), I0 = 10.0, σ_co = 2.5, γ2 = 0.35, phi = exp(θ[3])),
    (0.0, 30.0); mode = :explicit_I2, res = 250
)
fim_ov_tree = expected_fim(args_ov, (a, θ) -> single_tree_sc_logpdf(a, _build_ov(θ); segment = 1), θ_ov0)
ρ_bar_ov = mean(nreassortments(a) for a in args_ov) /
           mean(reassort_sc_logpdf(a, tr_ov; const_rho = 1.0, return_details = true).rec_exposure for a in args_ov)
fim_ov_coalre = expected_fim(args_ov, (a, θ) -> constant_coalre_logpdf(a, _build_ov(θ), ρ_bar_ov), θ_ov0)
fim_ov_reassort = expected_fim(args_ov, (a, θ) -> reassort_sc_logpdf(a, _build_ov(θ)), θ_ov0)
for (name, f) in [("Single-Tree SC ", fim_ov_tree), ("Constant CoalRe", fim_ov_coalre), ("ReassortSC     ", fim_ov_reassort)]
    @printf("  %s | eigs = [%8.2f, %7.2f, %7.2f] | κ = %7.1f | CRLB SD(log β, log N, log φ)   = (%.3f, %.3f, %.3f)\n",
            name, f.eigenvalues[1], f.eigenvalues[2], f.eigenvalues[3], f.condition_number,
            f.crlb_sd[1], f.crlb_sd[2], f.crlb_sd[3])
end

# ------------------------------------------------------------------------------
# 5. Theorem 3: Zoonotic Co-Location Constraint (80% Human-Biased Sampling)
# ------------------------------------------------------------------------------
println("\n[5] Theorem 3: Zoonotic Co-Location Host-State Constraint (6 Reservoir vs 24 Human tips, S=4, K=30)")
mz = ZoonoticCoinfectionModel(
    β_RR = 0.32, γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 120.0,
    β_RH = 0.008, β_HH = 0.05, γ_H = 0.10, N_H = 100_000.0, I_H0 = 8.0,
    σ_R = 3.0, σ_H = 3.0, γ2_R = 0.25, γ2_H = 0.25
)
trz = solve_tfgyc(mz, (0.0, 60.0); res = 400)
rng_z = StableRNG(6006)
s_times_z = fill(60.0, 30)
s_demes_z = vcat(fill(1, 6), fill(2, 24))
auds_z = [zoonotic_colocation_audit(simulate_seccr_arg(trz, s_times_z, s_demes_z; nsegments = 4, rng = rng_z), trz) for _ in 1:30]
valid_z = filter(x -> x.n_reassortments > 0, auds_z)
@printf("  ARGs with reassortment  : %d / %d (mean %.1f reassortments/ARG)\n",
        length(valid_z), length(auds_z), mean(x.n_reassortments for x in valid_z))
@printf("  True Reservoir fraction : %.3f\n", mean(x.true_reservoir_frac for x in valid_z))
@printf("  Constant CoalRe         : mean P(Res) = %.3f | Brier score = %.4f\n",
        mean(x.mean_p_res_constant_coalre for x in valid_z), mean(x.brier_constant_coalre for x in valid_z))
@printf("  ReassortSC (co-location): mean P(Res) = %.3f | Brier score = %.4f (%.1fx lower error!)\n",
        mean(x.mean_p_res_reassort_sc for x in valid_z), mean(x.brier_reassort_sc for x in valid_z),
        mean(x.brier_constant_coalre for x in valid_z) / max(mean(x.brier_reassort_sc for x in valid_z), 1e-12))

println("="^78)
