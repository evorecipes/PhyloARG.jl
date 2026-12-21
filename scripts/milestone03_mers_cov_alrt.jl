# ==============================================================================
# milestone03_mers_cov_alrt.jl
# Step 1 of Milestone 3: Sequence-Certified, Polytomy-Collapsed SE-SMC' on ALL
# 274 Complete MERS-CoV Genomes (29,364 nt; 100 camel, 174 human, 2012–2015)
# from PhyloBenchmarks.jl/datasets/mers-cov-camel-human-dudas2018!
#
# Uses exact two-pass O(n*P) Felsenstein branch aLRT (Anisimova & Gascuel 2006)
# to collapse zero-SNP human hospital-outbreak polytomies and score ONLY
# mutually conflicting, sequence-certified recombination transitions across
# 6 non-overlapping ~4.9 kb genomic blocks under:
#   1. Prevalence-Coupled Camel-Reservoir SE-SMC' (ρ_Camel >> ρ_Human)
#   2. Host-Uniform SMC' (profile MLE over constant ρ)
#   3. Inverted Human-Enriched Null (negative control: swapped ρ_Camel <-> ρ_Human)
# ==============================================================================

using PhyloARG
using Printf
using Statistics

println("="^80)
println("PhyloARG.jl — Milestone 3 Step 1: Sequence-Certified aLRT SE-SMC' on 274 MERS-CoV")
println("="^80)

data_dir = joinpath(@__DIR__, "..", "..", "PhyloBenchmarks.jl", "datasets", "mers-cov-camel-human-dudas2018")
t0 = time()
aln_raw = read_fasta(joinpath(data_dir, "sequences.fasta"))

tip_meta = Dict{String, Tuple{Float64, Int}}()
for (li, line) in enumerate(eachline(joinpath(data_dir, "tips.csv")))
    li == 1 && continue
    parts = split(strip(line), ',')
    length(parts) >= 4 || continue
    tip_meta[String(parts[1])] = (parse(Float64, parts[3]), lowercase(parts[4]) == "camel" ? 1 : 2)
end

keep_rows = Int[i for i in 1:ntaxa(aln_raw) if haskey(tip_meta, aln_raw.names[i])]
aln = Alignment(aln_raw.names[keep_rows], aln_raw.seqs[keep_rows, :])
tip_years = Float64[tip_meta[nm][1] for nm in aln.names]
tip_demes = Int[tip_meta[nm][2] for nm in aln.names]
@printf("Loaded ALL %d MERS-CoV genomes (%d camel, %d human) × %d nt in %.2fs\n",
        ntaxa(aln), count(==(1), tip_demes), count(==(2), tip_demes), nsites(aln), time() - t0)

# Build 6 non-overlapping ~4.9 kb clock-dated block trees & compressed site patterns across ALL 274 taxa!
t1 = time()
L_tot = nsites(aln)
B = 6
edges_bp = round.(Int, range(1, L_tot + 1; length = B + 1))
block_trees = MarginalTimeTree[]
block_pats = SitePatterns[]
block_widths = Float64[]
for b in 1:B
    cols = edges_bp[b]:(edges_bp[b + 1] - 1)
    bt = build_dated_block_tree(aln, tip_years, tip_demes, cols; segment = b, min_rate = 8e-4, min_branch = 1e-4)
    push!(block_trees, bt)
    push!(block_pats, compress_patterns(aln; cols = cols))
    push!(block_widths, length(cols) / 1000.0)
end
@printf("Built %d dated 274-taxon block trees + compressed patterns in %.2fs\n", B, time() - t1)
@printf("  Block root heights (yrs): %s\n", join([@sprintf("%.2f", root_height(bt)) for bt in block_trees], ", "))
@printf("  Unique patterns / block : %s\n", join([string(size(p.patterns, 2)) for p in block_pats], ", "))

# Zoonotic camel-human co-infection trajectory (t in years)
t_end = maximum(tip_years)
max_h = maximum(root_height(bt) for bt in block_trees) + 1.0
t_start = t_end - max_h

# Endemic dromedary camel reservoir (~10% prevalence, high co-infection) vs. stuttering human chains
mz_mers = ZoonoticCoinfectionModel(
    β_RR = 26.0, γ_R = 13.0, μ_R = 0.25, N_R = 2000.0, I_R0 = 150.0,
    β_RH = 0.15, β_HH = 6.5, γ_H = 13.0, N_H = 500_000.0, I_H0 = 10.0,
    σ_R = 1.0, σ_H = 1.0, γ2_R = 13.0, γ2_H = 13.0
)
tr_mers = solve_tfgyc(mz_mers, (t_start, t_end); res = 350)

# Negative control: inverted co-infection hazards (swapped ρ_Camel <-> ρ_Human while keeping F, G, Y identical!)
tr_inv = TFGYC{Float64}(
    tr_mers.times, tr_mers.heights, tr_mers.Fs, tr_mers.Gs, tr_mers.Ys, tr_mers.Ds,
    [Float64[r[2], r[1]] for r in tr_mers.Rs], tr_mers.I2s, tr_mers.Ss, tr_mers.demes
)

# Typical MERS-CoV substitution rate ~ 1.0e-3 subs/site/year (Dudas et al. 2018)
μ_mers = 1.0e-3
hky_mers = HKY85(κ = 4.0, π = (0.26, 0.20, 0.21, 0.33))

println("\nSensitivity Sweep Across Exact Two-Pass Felsenstein aLRT Thresholds (τ = 2 Δℓ):")
println("  τ_aLRT | CertEv | RejPoly | Camel% (Cert vs Rej) | P(Cam) Volz->CoLoc | Δℓ(SE-SMC' vs Unif) | Δℓ(SE-SMC' vs InvNull)")
println("  " * "-"^104)

for τ in (0.0, 4.0, 6.0, 10.0, 15.0, 20.0)
    r_sc = sequence_sesmc_prime_logpdf(block_trees, block_pats, block_widths, tr_mers, μ_mers;
                                       alrt_threshold = τ, model = hky_mers)
    r_un = sequence_sesmc_prime_logpdf(block_trees, block_pats, block_widths, tr_mers, μ_mers;
                                       alrt_threshold = τ, model = hky_mers, const_rho = :profile_mle)
    r_iv = sequence_sesmc_prime_logpdf(block_trees, block_pats, block_widths, tr_inv, μ_mers;
                                       alrt_threshold = τ, model = hky_mers)
    @printf("  %6.1f | %6d | %7d |   %5.1f%%  vs  %5.1f%%  |   %.3f  ->  %.3f  |     %+10.2f      |       %+10.2f\n",
            τ, r_sc.n_certified_events, r_sc.n_rejected_polytomies,
            100 * r_sc.cert_clade_deme1_frac, 100 * r_sc.rejected_clade_deme1_frac,
            r_sc.mean_p_res_volz, r_sc.mean_p_res_coloc,
            r_sc.rec_loglik - r_un.rec_loglik,
            r_sc.rec_loglik - r_iv.rec_loglik)
end

# Profile likelihood over host co-infection ratio (ρ_Camel / ρ_Human) at τ = 10.0 and τ = 20.0!
println("\nProfile Likelihood Over Host Co-Infection Ratio (ρ_Camel / ρ_Human) on 274 MERS-CoV Genomes:")
for τ in (6.0, 10.0, 20.0)
    r_un = sequence_sesmc_prime_logpdf(block_trees, block_pats, block_widths, tr_mers, μ_mers;
                                       alrt_threshold = τ, model = hky_mers, const_rho = :profile_mle)
    best_ratio = 1.0
    best_dll = -Inf
    for ratio in (0.01, 0.1, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0)
        tr_r = TFGYC{Float64}(
            tr_mers.times, tr_mers.heights, tr_mers.Fs, tr_mers.Gs, tr_mers.Ys, tr_mers.Ds,
            [Float64[ratio, 1.0] for _ in tr_mers.Rs], tr_mers.I2s, tr_mers.Ss, tr_mers.demes
        )
        r_test = sequence_sesmc_prime_logpdf(block_trees, block_pats, block_widths, tr_r, μ_mers;
                                             alrt_threshold = τ, model = hky_mers)
        dll = r_test.rec_loglik - r_un.rec_loglik
        if dll > best_dll
            best_dll = dll
            best_ratio = ratio
        end
    end
    @printf("  τ_aLRT = %4.1f (%2d certified events): MLE(ρ_Camel / ρ_Human) = %5.1fx | Δℓ vs Uniform(1x) = %+.2f nats (2Δℓ = %.2f)\n",
            τ, r_un.n_certified_events, best_ratio, best_dll, 2 * best_dll)
end
println("="^80)
