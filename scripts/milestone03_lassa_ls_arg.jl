# ==============================================================================
# milestone03_lassa_ls_arg.jl
# Step 2 of Milestone 3: Real Multi-Segment Viral Reassortment Analysis & Joint
# Sequence-to-ARG Bayesian MCMC on the new PhyloBenchmarks.jl dataset:
#   `lassa-sle-paired-ls-andersen2015` (55 Sierra Leone Lassa virus Lineage IV
#    isolates: 7 Mastomys natalensis rodent + 48 human, 2009–2013, paired gap-free
#    Segment L 6,663 nt + Segment S 3,186 nt from NCBI PRJNA254017)
#
# Runs:
#   [A] Exact two-pass Felsenstein aLRT L-vs-S reassortment scan & Zoonotic
#       Rodent-vs-Human co-infection profile likelihood across ALL 55 isolates.
#   [B] Full Joint Sequence-to-ARG Bayesian MCMC (`run_joint_arg_mcmc`) on a
#       16-taxon paired L+S panel (all 7 Mastomys + 9 human isolates spanning
#       L-S discordant clades), initialized from a 0-reassortment shared tree,
#       comparing Prevalence-Coupled ReassortSC vs. Constant-Rate CoalRe!
# ==============================================================================

using PhyloARG
using Printf
using StableRNGs
using Statistics

println("="^80)
println("PhyloARG.jl — Milestone 3 Step 2: Real Sierra Leone Lassa Paired L+S Analysis")
println("="^80)

d = joinpath(@__DIR__, "..", "..", "PhyloBenchmarks.jl", "datasets", "lassa-sle-paired-ls-andersen2015")
alnL = read_fasta(joinpath(d, "sequences_L.fasta"))
alnS = read_fasta(joinpath(d, "sequences_S.fasta"))

dates = Float64[]
demes = Int[]
for (i, line) in enumerate(eachline(joinpath(d, "tips.csv")))
    i == 1 && continue
    p = split(strip(line), ',')
    push!(dates, parse(Float64, p[3]))
    push!(demes, p[4] == "rodent" ? 1 : 2)
end
@printf("Loaded %d paired Lassa isolates (%d Mastomys rodent, %d human) | L=%d nt, S=%d nt\n",
        ntaxa(alnL), count(==(1), demes), count(==(2), demes), nsites(alnL), nsites(alnS))

# ------------------------------------------------------------------------------
# [A] Full 55-Taxon Exact Two-Pass Felsenstein aLRT L-vs-S Reassortment Audit
# ------------------------------------------------------------------------------
println("\n[A] Full 55-Taxon L-vs-S Sequence-Certified Reassortment & Rodent Co-Location Audit")
tL = build_dated_block_tree(alnL, dates, demes, 1:nsites(alnL); segment = 1, min_rate = 1.0e-3, min_branch = 1e-3)
tS = build_dated_block_tree(alnS, dates, demes, 1:nsites(alnS); segment = 2, min_rate = 1.0e-3, min_branch = 1e-3)
patL = compress_patterns(alnL)
patS = compress_patterns(alnS)
rf_ls = robinson_foulds_distance(tL, tS)
@printf("  Segment L root height = %.2f yr (%d patterns) | Segment S root height = %.2f yr (%d patterns)\n",
        root_height(tL), size(patL.patterns, 2), root_height(tS), size(patS.patterns, 2))
@printf("  Raw L-vs-S topological discordance: RF = %d (norm RF = %.3f)\n", rf_ls.rf, rf_ls.norm_rf)

# Lassa virus empirical clock rate ~ 1.0e-3 subs/site/yr (Andersen et al. 2015)
μ_lasv = 1.0e-3
hky_lasv = HKY85(κ = 4.0, π = (0.31, 0.21, 0.21, 0.27))

# Endemic Mastomys rodent reservoir (~10% active/chronic prevalence) vs. stuttering human spillover
t_end = maximum(dates)
max_h = max(root_height(tL), root_height(tS)) + 2.0
mz_lasv = ZoonoticCoinfectionModel(
    β_RR = 20.0, γ_R = 10.0, μ_R = 0.5, N_R = 2000.0, I_R0 = 150.0,
    β_RH = 0.15, β_HH = 2.0, γ_H = 12.0, N_H = 500_000.0, I_H0 = 5.0,
    σ_R = 1.0, σ_H = 1.0, γ2_R = 10.0, γ2_H = 12.0
)
tr_lasv = solve_tfgyc(mz_lasv, (t_end - max_h, t_end); res = 350)
tr_inv = TFGYC{Float64}(
    tr_lasv.times, tr_lasv.heights, tr_lasv.Fs, tr_lasv.Gs, tr_lasv.Ys, tr_lasv.Ds,
    [Float64[r[2], r[1]] for r in tr_lasv.Rs], tr_lasv.I2s, tr_lasv.Ss, tr_lasv.demes
)

for τ in (6.0, 10.0, 20.0, 40.0)
    r_sc = sequence_sesmc_prime_logpdf([tL, tS], [patL, patS], [6.663, 3.186], tr_lasv, μ_lasv;
                                       alrt_threshold = τ, model = hky_lasv)
    r_un = sequence_sesmc_prime_logpdf([tL, tS], [patL, patS], [6.663, 3.186], tr_lasv, μ_lasv;
                                       alrt_threshold = τ, model = hky_lasv, const_rho = :profile_mle)
    r_iv = sequence_sesmc_prime_logpdf([tL, tS], [patL, patS], [6.663, 3.186], tr_inv, μ_lasv;
                                       alrt_threshold = τ, model = hky_lasv)
    @printf("  τ_aLRT=%4.1f | Cert L-S conflicts=%2d (rej=%2d) | P(Rodent) Volz=%.3f -> CoLoc=%.3f | Δℓ(vs Unif)=%+6.2f | Δℓ(vs InvNull)=%+7.2f\n",
            τ, r_sc.n_certified_events, r_sc.n_rejected_polytomies,
            r_sc.mean_p_res_volz, r_sc.mean_p_res_coloc,
            r_sc.rec_loglik - r_un.rec_loglik, r_sc.rec_loglik - r_iv.rec_loglik)
end

# ------------------------------------------------------------------------------
# [B] Full Joint Sequence-to-ARG Bayesian MCMC on Real Lassa L+S Sequences!
#     Select 16-taxon panel: ALL 7 Mastomys rodent isolates + 9 diverse human
#     isolates spanning 2009–2013, initialize from 0-reassortment L-tree, and
#     run joint reversible-jump ARG MCMC under ReassortSC vs. Constant CoalRe!
# ------------------------------------------------------------------------------
println("\n[B] Joint Sequence-to-ARG MCMC on Real Lassa Paired L+S Sequences (16 taxa: 7 rodent + 9 human)")
rod_idx = findall(==(1), demes)
hum_all = findall(==(2), demes)
# Pick 9 evenly spaced human isolates spanning the diversity of the alignment
hum_pick = hum_all[round.(Int, range(1, length(hum_all); length = 9))]
sub_idx = sort(vcat(rod_idx, hum_pick))

alnL_sub = Alignment(alnL.names[sub_idx], alnL.seqs[sub_idx, :])
alnS_sub = Alignment(alnS.names[sub_idx], alnS.seqs[sub_idx, :])
dates_sub = dates[sub_idx]
demes_sub = demes[sub_idx]

tL_sub = build_dated_block_tree(alnL_sub, dates_sub, demes_sub, 1:nsites(alnL_sub); segment = 1, min_rate = 1.2e-3, min_branch = 1e-3)
tS_sub = build_dated_block_tree(alnS_sub, dates_sub, demes_sub, 1:nsites(alnS_sub); segment = 2, min_rate = 1.2e-3, min_branch = 1e-3)
patL_sub = compress_patterns(alnL_sub)
patS_sub = compress_patterns(alnS_sub)
rf_sub = robinson_foulds_distance(tL_sub, tS_sub)

# Estimate clock rate cleanly via grid search on tL_sub + tS_sub
best_μ = 1.5e-3
best_ll0 = -Inf
for μ_cand in (5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3, 6e-3)
    v = tree_sequence_loglik(tL_sub, patL_sub, μ_cand; model = hky_lasv) +
        tree_sequence_loglik(tS_sub, patS_sub, μ_cand; model = hky_lasv)
    if v > best_ll0
        global best_ll0 = v
        global best_μ = μ_cand
    end
end

init_arg = tree_to_shared_arg(tL_sub, 2; demes = ["Reservoir", "Human"])
ll_shared = arg_sequence_loglik(init_arg, [patL_sub, patS_sub], best_μ; model = hky_lasv)
ll_indep = tree_sequence_loglik(tL_sub, patL_sub, best_μ; model = hky_lasv) +
           tree_sequence_loglik(tS_sub, patS_sub, best_μ; model = hky_lasv)
@printf("  16-taxon panel: RF(tL, tS) = %.3f | calibrated μ = %.4f subs/site/yr\n", rf_sub.norm_rf, best_μ)
@printf("  Real sequence log-lik: 0-reassort shared L-tree = %.1f | indep (tL, tS) = %.1f (reassortment signal = +%.1f nats!)\n",
        ll_shared, ll_indep, ll_indep - ll_shared)

t_end_s = maximum(dates_sub)
t_start_s = t_end_s - max(root_height(tL_sub), root_height(tS_sub)) - 15.0

# 2-deme Zoonotic Co-infection model parameterized by θ = [log β_RR, log N_R, log σ_R]
_build_lasv_zoon(θ) = solve_tfgyc(
    ZoonoticCoinfectionModel(
        β_RR = exp(θ[1]), γ_R = 10.0, μ_R = 0.5, N_R = exp(θ[2]), I_R0 = 0.08 * exp(θ[2]),
        β_RH = 0.15, β_HH = 2.0, γ_H = 12.0, N_H = 500_000.0, I_H0 = 5.0,
        σ_R = exp(θ[3]), σ_H = exp(θ[3]), γ2_R = 10.0, γ2_H = 12.0
    ),
    (t_start_s, t_end_s); res = 220
)
θ_init_l = log.([18.0, 1500.0, 1.5])
logprior_l(θ) = -0.5 * (((θ[1] - log(18.0)) / 1.0)^2 + ((θ[2] - log(1500.0)) / 2.0)^2 + ((θ[3] - log(1.5)) / 1.5)^2)

res_sc = run_joint_arg_mcmc(
    init_arg, [patL_sub, patS_sub], _build_lasv_zoon, logprior_l, θ_init_l, best_μ;
    model = hky_lasv, nsteps = 1200, burnin = 300, thin = 5, nsub = 2,
    param_step = 0.10, μ_step = 0.04, λ_prop = 0.15, fix_μ = false,
    const_rho_mode = false, rng = StableRNG(30301)
)
res_cr = run_joint_arg_mcmc(
    init_arg, [patL_sub, patS_sub], _build_lasv_zoon, logprior_l, θ_init_l, best_μ;
    model = hky_lasv, nsteps = 1200, burnin = 300, thin = 5, nsub = 2,
    param_step = 0.10, μ_step = 0.04, λ_prop = 0.15, fix_μ = false,
    const_rho_mode = true, rng = StableRNG(30302)
)

for (lbl, res) in [("ReassortSC (Zoonotic)", res_sc), ("Constant CoalRe      ", res_cr)]
    mtS_post = marginal_tree(res.final_arg, 2)
    rf_post = robinson_foulds_distance(mtS_post, tS_sub).norm_rf
    @printf("  %s | n_reassort=%.2f [%d,%d] | seq Δℓ=%+.1f nats | RF(S_post, tS)=%.3f (init %.3f) | μ=%.4f | N_R=%.0f\n",
            lbl, mean(res.nrec_trace), minimum(res.nrec_trace), maximum(res.nrec_trace),
            mean(res.ll_seq_trace) - ll_shared, rf_post, rf_sub.norm_rf,
            mean(res.μ_trace), median(exp.(res.θ_trace[:, 2])))
end

# Inspect posterior Mastomys Reservoir probability at reassortment nodes discovered by ReassortSC!
tr_post = _build_lasv_zoon(vec(median(res_sc.θ_trace; dims = 1)))
det_post = reassort_sc_logpdf(res_sc.final_arg, tr_post; return_details = true)
rec_ids = [n.id for n in res_sc.final_arg.nodes if n.kind == NODE_REASSORTMENT]
if !isempty(rec_ids)
    p_rods = [det_post.node_posteriors[rid][1] for rid in rec_ids]
    @printf("  ReassortSC final ARG (%d real L-S reassortments): mean P(Mastomys reservoir) = %.4f\n",
            length(rec_ids), mean(p_rods))
end
println("="^80)
