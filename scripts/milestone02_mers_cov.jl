# ==============================================================================
# milestone02_mers_cov.jl
# Empirical Homologous Recombination & Breakpoint-Guided SE-SMC' Analysis on
# Real MERS-CoV Complete Genomes from PhyloBenchmarks.jl:
#   Dataset: mers-cov-camel-human-dudas2018 (274 genomes × 29,364 nt,
#            100 dromedary camel + 174 human, 2012.29–2015.71)
#
# Tests:
#   1. Full-genome Hudson-Kaplan four-gamete recombination scan (R_M and
#      sliding-window recombination hotspot profile across ORF1a/ORF1b/Spike/N).
#   2. Matched-sample-size bootstrap enrichment test: Camel vs. Human R_M and
#      incompatible-pair fraction (controlling for 100 vs 174 sample size!).
#   3. Breakpoint-guided SE-SMC' across 6 non-overlapping ~4.9 kb clock-dated
#      genomic block trees, comparing prevalence-coupled camel co-infection vs.
#      host-uniform recombination (profile MLE) and measuring Reservoir co-location
#      posterior shift at discordant clades!
# ==============================================================================

using PhyloARG
using Printf
using StableRNGs
using Statistics
using StatsBase

println("="^78)
println("PhyloARG.jl — Real Empirical MERS-CoV (274 × 29.3 kb) SE-SMC' Analysis")
println("="^78)

data_dir = joinpath(@__DIR__, "..", "..", "PhyloBenchmarks.jl", "datasets", "mers-cov-camel-human-dudas2018")
fasta_path = joinpath(data_dir, "sequences.fasta")
tips_path = joinpath(data_dir, "tips.csv")

t0 = time()
aln_raw = read_fasta(fasta_path)
@printf("Loaded FASTA: %d taxa × %d nt in %.2fs\n", ntaxa(aln_raw), nsites(aln_raw), time() - t0)

# Parse tips.csv (tip_id, sample_time, sample_year, deme, host)
tip_meta = Dict{String, Tuple{Float64, Int}}()
for (li, line) in enumerate(eachline(tips_path))
    li == 1 && continue
    parts = split(strip(line), ',')
    length(parts) >= 4 || continue
    tid = String(parts[1])
    yr = parse(Float64, parts[3])
    deme = lowercase(parts[4]) == "camel" ? 1 : 2
    tip_meta[tid] = (yr, deme)
end

# Align order of sequences with metadata
keep_rows = Int[i for i in 1:ntaxa(aln_raw) if haskey(tip_meta, aln_raw.names[i])]
aln = Alignment(aln_raw.names[keep_rows], aln_raw.seqs[keep_rows, :])
tip_years = Float64[tip_meta[nm][1] for nm in aln.names]
tip_demes = Int[tip_meta[nm][2] for nm in aln.names]
n_camel = count(==(1), tip_demes)
n_human = count(==(2), tip_demes)
@printf("Matched metadata: %d taxa (%d camel, %d human) | dates %.2f–%.2f\n",
        ntaxa(aln), n_camel, n_human, minimum(tip_years), maximum(tip_years))

# ------------------------------------------------------------------------------
# 1. Full-Genome Four-Gamete Recombination Scan & Genomic Hotspot Profile
# ------------------------------------------------------------------------------
println("\n[1] Full-Genome Hudson-Kaplan Four-Gamete Scan (274 MERS-CoV genomes, min_maf=3)")
fg_all = four_gamete_scan(aln; min_maf = 3, window_bp = 4894, step_bp = 4894)
@printf("  Parsimony-informative biallelic sites : %d\n", fg_all.n_informative_sites)
@printf("  Incompatible site pairs               : %d / %d (%.2f%%)\n",
        fg_all.n_incompatible_pairs, fg_all.total_pairs, 100 * fg_all.incompat_frac)
@printf("  Exact Hudson-Kaplan minimum R_M       : %d recombination events!\n", fg_all.R_M)
println("  Sliding-window profile (6 non-overlapping ~4.9 kb genomic blocks):")
block_labels = ["ORF1a-5'", "ORF1a-3'", "ORF1b-5'", "ORF1b-3'/S-5'", "Spike-3'/ORF3-5", "E/M/N-3'"]
for (b, ctr) in enumerate(fg_all.window_centers)
    lbl = b <= length(block_labels) ? block_labels[b] : "Block-$b"
    @printf("    Block %d (%-15s, center %5.0f nt): local R_M = %2d | incompat rate = %.2f%%\n",
            b, lbl, ctr, fg_all.window_R_M[b], 100 * fg_all.window_incompat_rate[b])
end

# ------------------------------------------------------------------------------
# 2. Fair Matched-Sample-Size Host Enrichment (Camel vs. Human, n=60 × 20 boots)
# ------------------------------------------------------------------------------
println("\n[2] Matched-Sample-Size Host Recombination Enrichment (60 Camel vs 60 Human, 20 bootstraps)")
enr = host_recombination_enrichment(aln, tip_demes; nsub = 60, nboot = 20, min_maf = 3, rng = StableRNG(20266))
@printf("  Camel (n=%d) : mean R_M = %5.1f ± %4.1f | incompat frac = %.2f%% | mean inf sites = %.1f\n",
        enr.subsample_size, enr.deme1_mean_RM, enr.deme1_sd_RM, 100 * enr.deme1_mean_incompat_frac, enr.deme1_mean_inf_sites)
@printf("  Human (n=%d) : mean R_M = %5.1f ± %4.1f | incompat frac = %.2f%% | mean inf sites = %.1f\n",
        enr.subsample_size, enr.deme2_mean_RM, enr.deme2_sd_RM, 100 * enr.deme2_mean_incompat_frac, enr.deme2_mean_inf_sites)
@printf("  Camel / Human ratios : R_M ratio = %.2fx | incompat-fraction ratio = %.2fx\n",
        enr.RM_ratio, enr.incompat_ratio)

# ------------------------------------------------------------------------------
# 3. Breakpoint-Guided SE-SMC' Across 6 Clock-Dated Genomic Block Trees
#    Use a representative 80-taxon stratified subsample (40 camel + 40 human)
#    for fast NJ + clock dating + SE-SMC' evaluation!
# ------------------------------------------------------------------------------
println("\n[3] Breakpoint-Guided SE-SMC' Across 6 Dated Genomic Blocks (80 taxa: 40 camel + 40 human)")
rng_sub = StableRNG(20267)
cam_idx = sample(rng_sub, findall(==(1), tip_demes), 40; replace = false)
hum_idx = sample(rng_sub, findall(==(2), tip_demes), 40; replace = false)
sub_idx = sort(vcat(cam_idx, hum_idx))
aln_sub = Alignment(aln.names[sub_idx], aln.seqs[sub_idx, :])
yr_sub = tip_years[sub_idx]
dm_sub = tip_demes[sub_idx]

L_tot = nsites(aln_sub)
B = 6
edges_bp = round.(Int, range(1, L_tot + 1; length = B + 1))
block_trees = MarginalTimeTree[]
block_widths = Float64[]
for b in 1:B
    cols = edges_bp[b]:(edges_bp[b + 1] - 1)
    bt = build_dated_block_tree(aln_sub, yr_sub, dm_sub, cols; segment = b, min_rate = 5e-4, min_branch = 1e-3)
    push!(block_trees, bt)
    push!(block_widths, length(cols) / 1000.0) # kb
end
@printf("  Reconstructed %d clock-dated block trees (root heights: %s yrs)\n",
        B, join([@sprintf("%.2f", root_height(bt)) for bt in block_trees], ", "))

# Zoonotic camel-human endemic co-infection model (time in years, t_end = max(yr_sub))
max_h = maximum(root_height(bt) for bt in block_trees) + 1.0
t_end = maximum(yr_sub)
t_start = t_end - max_h

# Endemic dromedary camel reservoir (high prevalence ~10%, high co-infection) vs.
# stuttering human spillover (R0_H ~ 0.5, tiny prevalence ~1e-5 in human population)
mz_mers = ZoonoticCoinfectionModel(
    β_RR = 26.0, γ_R = 13.0, μ_R = 0.25, N_R = 2000.0, I_R0 = 150.0,
    β_RH = 0.15, β_HH = 6.5, γ_H = 13.0, N_H = 500_000.0, I_H0 = 10.0,
    σ_R = 1.0, σ_H = 1.0, γ2_R = 13.0, γ2_H = 13.0
)
tr_mers = solve_tfgyc(mz_mers, (t_start, t_end); res = 350)

# Compare unfiltered (includes zero-SNP human outbreak polytomies!) vs. stem-supported (>= 0.15 yr ≈ >= 1 SNP)
for (tag, min_stem) in [("Unfiltered (incl. 0-SNP polytomies)", 0.0), ("SNP-supported clades (stem >= 0.15 yr)", 0.15)]
    sm_probe_unif = sesmc_prime_logpdf(block_trees, block_widths, tr_mers, 1.0; const_rho = 1.0, min_clade_stem = min_stem)
    ρ_unif_mle = sm_probe_unif.n_discordant_clades / max(sm_probe_unif.exposure, 1e-9)
    sm_unif = sesmc_prime_logpdf(block_trees, block_widths, tr_mers, 1.0; const_rho = ρ_unif_mle, min_clade_stem = min_stem)

    sm_probe_sc = sesmc_prime_logpdf(block_trees, block_widths, tr_mers, 1.0; min_clade_stem = min_stem)
    sm_probe_sc2 = sesmc_prime_logpdf(block_trees, block_widths, tr_mers, 2.0; min_clade_stem = min_stem)
    S1 = sm_probe_sc.n_discordant_clades * log(2.0) - (sm_probe_sc2.rec_loglik - sm_probe_sc.rec_loglik)
    ρ_scale_mle = sm_probe_sc.n_discordant_clades / max(S1, 1e-9)
    sm_sc = sesmc_prime_logpdf(block_trees, block_widths, tr_mers, ρ_scale_mle; min_clade_stem = min_stem)

    println("  --- $tag ---")
    @printf("    Discordant clades scored               : %d (mean RF = %.3f)\n", sm_sc.n_discordant_clades, sm_sc.mean_norm_rf)
    @printf("    Host-Uniform SMC' (profile MLE)  rec_ll: %10.2f | mean P(Camel | disc clade) = %.3f\n",
            sm_unif.rec_loglik, sm_unif.mean_p_res_unif)
    @printf("    Prevalence-Coupled SE-SMC' (MLE) rec_ll: %10.2f | mean P(Camel | disc clade) = %.3f\n",
            sm_sc.rec_loglik, sm_sc.mean_p_res_coloc)
    @printf("    Δ log-likelihood (SE-SMC' vs Uniform)  : %+.2f nats\n", sm_sc.rec_loglik - sm_unif.rec_loglik)
end
println("="^78)
