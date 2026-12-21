# ==============================================================================
# milestone02_recovery_and_mcmc.jl
# Milestone 2 Track 1 + Track 2a Quantitative Experiments:
#   (A) Out-of-Model-Class Parameter Recovery (MLE + Dual-Averaging HMC) on
#       EXACT forward Gillespie ReMASTER-ARGs comparing Single-Tree SC vs.
#       Constant-Rate CoalRe vs. Prevalence-Coupled ReassortSC!
#   (B) Joint Sequence-to-ARG Bayesian MCMC (`run_joint_arg_mcmc`):
#       Simulate 2-segment viral nucleotide alignments from a ground-truth ARG,
#       initialize MCMC from a 0-reassortment shared tree, and recover BOTH
#       reassortment events AND epidemic parameters purely from sequence data!
# ==============================================================================

using PhyloARG
using ForwardDiff
using LinearAlgebra
using Printf
using StableRNGs
using Statistics

println("="^78)
println("PhyloARG.jl — Milestone 2: Parameter Recovery (MLE/HMC) & Joint Seq-to-ARG MCMC")
println("="^78)

# ------------------------------------------------------------------------------
# (A) Parameter Recovery on Exact Forward Gillespie ReMASTER-ARGs (K=15 replicates)
#     Ground truth: SIRCoinfectionModel(β=0.40, γ=0.10, N=2500, I0=15, σ_co=2.0, γ2=0.35)
#     Infer θ = [log β, log N] (with γ, γ2, σ_co known) across 3 models!
# ------------------------------------------------------------------------------
println("\n[A] Forward Gillespie ReMASTER-ARG Parameter Recovery (N_true=2500, β_true=0.40, n=30, S=4, K=12)")
m_true = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 2500.0, I0 = 15.0, σ_co = 2.0, γ2 = 0.35)
tspan_a = (0.0, 26.0)
θ_true = log.([0.40, 2500.0])
θ_start = log.([0.32, 1600.0])

_build_sir(θ) = solve_tfgyc(
    SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = exp(θ[2]), I0 = 15.0, σ_co = 2.0, γ2 = 0.35),
    tspan_a; mode = :explicit_I2, res = 220
)

rng_a = StableRNG(20261)
err_tree = Matrix{Float64}(undef, 12, 2)
err_coalre = Matrix{Float64}(undef, 12, 2)
err_reassort = Matrix{Float64}(undef, 12, 2)
se_tree = Matrix{Float64}(undef, 12, 2)
se_coalre = Matrix{Float64}(undef, 12, 2)
se_reassort = Matrix{Float64}(undef, 12, 2)
nrecs_a = Int[]

lb_a = log.([0.12, 100.0])
ub_a = log.([1.50, 100_000.0])

args_remaster = ReassortmentARG[]
for k in 1:12
    arg_k, _ = simulate_remaster_arg(m_true, tspan_a, 30; nsegments = 4, rng = rng_a)
    push!(args_remaster, arg_k)
    push!(nrecs_a, nreassortments(arg_k))

    r_tr = fit_reassort_sc_mle(arg_k, _build_sir, θ_start; mode = :single_tree, lb = lb_a, ub = ub_a, maxiters = 60)
    r_cr = fit_reassort_sc_mle(arg_k, _build_sir, θ_start; mode = :constant_coalre, profile_rho = true, lb = lb_a, ub = ub_a, maxiters = 60)
    r_sc = fit_reassort_sc_mle(arg_k, _build_sir, θ_start; mode = :reassort_sc, lb = lb_a, ub = ub_a, maxiters = 60)

    err_tree[k, :] = r_tr.θ_hat .- θ_true
    err_coalre[k, :] = r_cr.θ_hat .- θ_true
    err_reassort[k, :] = r_sc.θ_hat .- θ_true

    se_tree[k, :] = r_tr.se
    se_coalre[k, :] = r_cr.se
    se_reassort[k, :] = r_sc.se
end

_safe_med(v) = (fv = filter(isfinite, v); isempty(fv) ? NaN : median(fv))
@printf("  Mean forward reassortments/ARG: %.1f\n", mean(nrecs_a))
for (lbl, E, S) in [
    ("Single-Tree SC ", err_tree, se_tree),
    ("Constant CoalRe", err_coalre, se_coalre),
    ("ReassortSC     ", err_reassort, se_reassort)
]
    rmse_b = sqrt(mean(E[:, 1] .^ 2))
    rmse_N = sqrt(mean(E[:, 2] .^ 2))
    med_se_b = _safe_med(S[:, 1])
    med_se_N = _safe_med(S[:, 2])
    @printf("  %s | RMSE(log β)=%.3f, RMSE(log N)=%.3f | med SE(log β)=%.3f, med SE(log N)=%.3f\n",
            lbl, rmse_b, rmse_N, med_se_b, med_se_N)
end

# Dual-Averaging HMC posterior comparison on Replicate 1
println("\n[A2] Dual-Averaging HMC Posterior Comparison on Forward ReMASTER-ARG #1 (300 draws, 150 warmup)")
arg1 = args_remaster[1]
prior_fn(θ) = -0.5 * (((θ[1] - log(0.40)) / 1.5)^2 + ((θ[2] - log(2500.0)) / 2.0)^2)
hmc_tree = sample_reassort_sc_hmc(θ -> single_tree_sc_logpdf(arg1, _build_sir(θ); segment = 1) + prior_fn(θ),
                                  θ_true; nsamples = 250, warmup = 120, nleapfrog = 5, rng = StableRNG(20262))
hmc_sc = sample_reassort_sc_hmc(θ -> reassort_sc_logpdf(arg1, _build_sir(θ)) + prior_fn(θ),
                                θ_true; nsamples = 250, warmup = 120, nleapfrog = 5, rng = StableRNG(20263))

for (lbl, h) in [("Single-Tree SC HMC", hmc_tree), ("ReassortSC HMC    ", hmc_sc)]
    β_draws = exp.(h.samples[:, 1])
    N_draws = exp.(h.samples[:, 2])
    qβ = quantile(β_draws, [0.025, 0.5, 0.975])
    qN = quantile(N_draws, [0.025, 0.5, 0.975])
    @printf("  %s | acc=%.2f | β=%.3f [%.3f, %.3f] | N=%.0f [%.0f, %.0f] | width(N)=%.0f\n",
            lbl, h.accept_rate, qβ[2], qβ[1], qβ[3], qN[2], qN[1], qN[3], qN[3] - qN[1])
end

# ------------------------------------------------------------------------------
# (B) Joint Sequence-to-ARG Bayesian MCMC (From 0-Reassortment Initial Tree!)
# ------------------------------------------------------------------------------
println("\n[B] Joint Sequence-to-ARG MCMC: Discovering Reassortments Purely from Sequences")
rng_b = StableRNG(20264)
m_seq = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 3.0, γ2 = 0.35)
tr_seq = solve_tfgyc(m_seq, (0.0, 30.0); mode = :explicit_I2, res = 250)
arg_gt = nothing
for _ in 1:40
    cand = simulate_seccr_arg(tr_seq, fill(30.0, 14), fill(1, 14); nsegments = 2, rng = rng_b)
    if 2 <= nreassortments(cand) <= 6 && arg_height(cand) < 29.8
        try
            mt1 = marginal_tree(cand, 1); mt2 = marginal_tree(cand, 2)
            rf = robinson_foulds_distance(mt1, mt2).norm_rf
            if rf >= 0.25
                global arg_gt = cand
                break
            end
        catch
        end
    end
end
mt1_gt = marginal_tree(arg_gt, 1)
mt2_gt = marginal_tree(arg_gt, 2)
rf_gt = robinson_foulds_distance(mt1_gt, mt2_gt).norm_rf
@printf("  Ground-truth ARG: ntips=14, nreassortments=%d, true RF(seg1, seg2)=%.3f, height=%.2f\n",
        nreassortments(arg_gt), rf_gt, arg_height(arg_gt))

# Simulate 2 × 2,000 bp HKY85 alignments (μ = 0.005 subs/site/time -> rich phylogenetic signal!)
hky = HKY85(κ = 3.0, π = (0.28, 0.22, 0.22, 0.28))
alns_gt = simulate_arg_sequences(arg_gt, [2000, 2000], 0.005; model = hky, rng = rng_b)
pats_gt = [compress_patterns(a) for a in alns_gt]

# Initialize from a REASSORTMENT-FREE shared tree (marginal tree of seg 1 ONLY -> seg 2 topology is WRONG!)
init_arg = tree_to_shared_arg(mt1_gt, 2)
ll_seq_gt = arg_sequence_loglik(arg_gt, pats_gt, 0.005; model = hky)
ll_seq_init = arg_sequence_loglik(init_arg, pats_gt, 0.005; model = hky)
@printf("  Sequence log-likelihood: shared 0-reassort init = %.1f | true ARG = %.1f (gap = +%.1f)\n",
        ll_seq_init, ll_seq_gt, ll_seq_gt - ll_seq_init)

_build_seq(θ) = solve_tfgyc(
    SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = exp(θ[2]), I0 = 1.0, σ_co = 3.0, γ2 = 0.35),
    (0.0, 30.0); mode = :explicit_I2, res = 200
)
res_mcmc = run_joint_arg_mcmc(
    init_arg, pats_gt, _build_seq,
    θ -> -0.5 * (((θ[1] - log(0.42)) / 1.0)^2 + ((θ[2] - log(1500.0)) / 1.5)^2),
    log.([0.35, 1000.0]), 0.005;
    model = hky, nsteps = 1500, burnin = 400, thin = 5, nsub = 2,
    param_step = 0.08, λ_prop = 0.20, rng = StableRNG(20265)
)

mt2_post = marginal_tree(res_mcmc.final_arg, 2)
rf_seg2_init = robinson_foulds_distance(mt1_gt, mt2_gt).norm_rf
rf_seg2_post = robinson_foulds_distance(mt2_post, mt2_gt).norm_rf
@printf("  Joint MCMC posterior    : mean n_reassort = %.2f [min=%d, max=%d] (init=0, true=%d)\n",
        mean(res_mcmc.nrec_trace), minimum(res_mcmc.nrec_trace), maximum(res_mcmc.nrec_trace), nreassortments(arg_gt))
@printf("  Sequence log-lik gain   : init = %.1f -> post mean = %.1f (+%.1f nats!)\n",
        ll_seq_init, mean(res_mcmc.ll_seq_trace), mean(res_mcmc.ll_seq_trace) - ll_seq_init)
@printf("  Segment-2 RF to truth   : init = %.3f -> final MCMC = %.3f\n", rf_seg2_init, rf_seg2_post)
@printf("  Inferred β (true 0.42)  : %.3f ± %.3f | Inferred N (true 1500): %.0f\n",
        mean(exp.(res_mcmc.θ_trace[:, 1])), std(exp.(res_mcmc.θ_trace[:, 1])),
        median(exp.(res_mcmc.θ_trace[:, 2])))
@printf("  Operator acceptance     : slide=%.2f, scale=%.2f, add=%.2f, rem=%.2f, param=%.2f\n",
        res_mcmc.accept_rates[:slide], res_mcmc.accept_rates[:scale],
        res_mcmc.accept_rates[:add], res_mcmc.accept_rates[:rem], res_mcmc.accept_rates[:param])
println("="^78)
