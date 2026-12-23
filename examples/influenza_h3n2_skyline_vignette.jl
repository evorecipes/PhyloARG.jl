# ==============================================================================
# PhyloARG.jl v0.3.0 Empirical Vignette
# Multi-Segment Seasonal Influenza A/H3N2 (New York State, 1998–2005)
# Holmes et al. (2005, PLOS Biology) / Ghedin et al. (2005, Nature)
#
# Showcases:
#   1. 4-segment (PB2, HA, NP, NA; 6,888 nt) inter-segment topological &
#      sequence-certified branch-collapse incongruence audit (73 isolates).
#   2. Joint 4-segment Sequence-to-ARG MCMC with GTR, Backbone Wide-Exchange,
#      Involution-Verified Add/Remove Reassortment, and HMC-within-Gibbs.
#   3. Non-parametric Joint Coalescent–Recombination Skyline (Ne(t), ρ(t))
#      and empirical prevalence-coupling test (log ρ(t) = α0 + α1 log Ne(t)).
# ==============================================================================

using PhyloARG
using LinearAlgebra
using Printf
using Statistics
using StableRNGs

function main(; data_dir::String = joinpath(@__DIR__, "..", "..", "PhyloBenchmarks.jl",
                                            "datasets", "influenza-h3n2-ny-4seg-holmes2005"))
    isdir(data_dir) || error("Dataset directory not found: $data_dir")

    println("=========================================================================")
    println("PhyloARG.jl Empirical Vignette: Seasonal Influenza A/H3N2 (NY, 1998–2005)")
    println("=========================================================================")

    # 1. Load metadata and all 4 gap-free CDS alignments (PB2, HA, NP, NA)
    tip_ids = String[]
    tip_times = Float64[]
    for (i, line) in enumerate(eachline(joinpath(data_dir, "tips.csv")))
        i == 1 && continue
        parts = split(strip(line), ',')
        length(parts) >= 4 || continue
        push!(tip_ids, String(parts[1]))
        push!(tip_times, parse(Float64, parts[4]))
    end
    n_all = length(tip_ids)
    t_max_all = maximum(tip_times)

    segs = ["PB2", "HA", "NP", "NA"]
    alns_all = [read_fasta(joinpath(data_dir, "sequences_$(s).fasta")) for s in segs]
    trees_all = [build_dated_block_tree(alns_all[s], tip_times, fill(1, n_all), 1:nsites(alns_all[s]); segment = s)
                 for s in 1:4]

    println(@sprintf("\n[1] Full 4-Segment Benchmark Audit (%d isolates, %.2f–%.2f, %d nt total):",
                     n_all, minimum(tip_times), t_max_all, sum(nsites, alns_all)))
    for s in 1:4
        println(@sprintf("    %-3s (%4d nt): root_height = %5.2f yr (tMRCA = %.2f), tree_length = %5.2f yr",
                         segs[s], nsites(alns_all[s]), root_height(trees_all[s]),
                         t_max_all - root_height(trees_all[s]), tree_length(trees_all[s])))
    end

    println("\n    Pairwise Normalized Robinson–Foulds (RF) Discordance (all 73 isolates):")
    for i in 1:4, j in (i + 1):4
        rf = robinson_foulds_distance(trees_all[i], trees_all[j])
        println(@sprintf("      %-3s vs %-3s : norm_rf = %.3f (RF = %d)", segs[i], segs[j], rf.norm_rf, rf.rf))
    end

    # Sequence-certified branch-collapse support audit under GTR + DiscreteGamma(0.5, 4)
    gtr_h3 = GTR(rates = (1.0, 6.0, 1.0, 1.0, 6.0, 1.0), π = (0.33, 0.19, 0.23, 0.25))
    gam_h3 = DiscreteGamma(0.5, 4)
    println("\n    Exact Two-Pass GTR+Γ Branch-Collapse Support Summary (2Δℓ_collapse >= 10.0):")
    for s in 1:4
        pat_s = compress_patterns(alns_all[s])
        sup = branch_collapse_supports(trees_all[s], pat_s, 0.004; model = gtr_h3, gamma = gam_h3)
        n_int = length(sup)
        n_cert = count(>=(10.0), values(sup))
        println(@sprintf("      %-3s: %2d / %2d internal branches sequence-certified (%.1f%%)",
                         segs[s], n_cert, n_int, 100.0 * n_cert / max(1, n_int)))
    end

    # 2. Balanced 40-isolate year-stratified panel across all 8 calendar years (1998–2005)
    #    for joint 4-segment Sequence-to-ARG MCMC (GTR + Wide-Exchange + HMC-within-Gibbs)
    by_yr = Dict{Int, Vector{Int}}()
    for (idx, t) in enumerate(tip_times)
        push!(get!(by_yr, floor(Int, t), Int[]), idx)
    end
    sel = Int[]
    for yr in sort(collect(keys(by_yr)))
        arr = by_yr[yr]
        k_take = min(5, length(arr))
        picks = k_take == 1 ? [arr[1]] : [arr[round(Int, 1 + (j - 1) * (length(arr) - 1) / (k_take - 1))] for j in 1:k_take]
        append!(sel, picks)
    end
    sort!(sel)
    n_sub = length(sel)
    st_sub = tip_times[sel]
    t_max_sub = maximum(st_sub)
    alns_sub = [Alignment(alns_all[s].names[sel], alns_all[s].seqs[sel, :]) for s in 1:4]
    pats_sub = [compress_patterns(a) for a in alns_sub]
    trees_sub = [build_dated_block_tree(alns_sub[s], st_sub, fill(1, n_sub), 1:nsites(alns_sub[s]); segment = s)
                 for s in 1:4]

    # Initialize from 0-reassortment shared HA tree (segment 2)
    init_arg = tree_to_shared_arg(trees_sub[2], 4; demes = ["human"])
    ll_init = arg_sequence_loglik(init_arg, pats_sub, 0.004; model = gtr_h3)
    rf_init = [robinson_foulds_distance(marginal_tree(init_arg, s), trees_sub[s]).norm_rf for s in 1:4]

    println(@sprintf("\n[2] Joint 4-Segment Sequence-to-ARG MCMC (%d isolates × 4 segs = %d nt, GTR + HMC-in-Gibbs):",
                     n_sub, sum(nsites, alns_sub)))
    println(@sprintf("    Init (0-reassort HA shared tree): ll_seq = %.1f | RF to [PB2, HA, NP, NA] = [%.3f, %.3f, %.3f, %.3f]",
                     ll_init, rf_init[1], rf_init[2], rf_init[3], rf_init[4]))

    h_cap = max(arg_height(init_arg) * 2.5, 25.0)
    # Smooth 4-bin seasonal skyline prior during joint ARG reconstruction (4 log Ne + 1 log ρ = 5D θ)
    gh_prior = collect(range(0.0, h_cap; length = 5))
    function _arg_prior_builder(θ)
        solve_tfgyc(JointSkylineModel(gh_prior, θ[1:4], fill(θ[5], 4)), t_max_sub; res = 80)
    end
    function _arg_logprior(θ)
        gmrf_logprior(θ[1:4], gh_prior, 1.0; order = 1, anchor_mean = log(2.0), anchor_sd = 3.0) -
            0.5 * ((θ[5] - log(0.25)) / 2.0)^2
    end

    # Run 6,000 MCMC steps (GTR + Wide-Exchange + Add/Remove + Loop + HMC-within-Gibbs)
    rng = StableRNG(20261222)
    res = run_joint_arg_mcmc(
        init_arg, pats_sub, _arg_prior_builder, _arg_logprior,
        vcat(fill(log(2.0), 4), [log(0.25)]), 0.004;
        model = gtr_h3, θ_sampler = :hmc, hmc_step_size = 0.04, hmc_nleapfrog = 3,
        fix_μ = false, λ_prop = 0.5, nsteps = 6000, burnin = 2000, thin = 10, nsub = 2, rng = rng
    )
    post_arg = res.final_arg
    rf_post = [robinson_foulds_distance(marginal_tree(post_arg, s), trees_sub[s]).norm_rf for s in 1:4]

    println(@sprintf("    Post-MCMC (6000 steps):           ll_seq = %.1f (Δ = %+.1f nats)",
                     res.ll_seq_trace[end], res.ll_seq_trace[end] - ll_init))
    println(@sprintf("    Reassortments discovered:         mean = %.2f [min=%d, max=%d], final = %d",
                     mean(res.nrec_trace), minimum(res.nrec_trace), maximum(res.nrec_trace), nreassortments(post_arg)))
    println(@sprintf("    RF to [PB2, HA, NP, NA]:          [%.3f, %.3f, %.3f, %.3f]",
                     rf_post[1], rf_post[2], rf_post[3], rf_post[4]))
    println(@sprintf("    Inferred clock rate μ:            %.4e sub/site/yr | ARG height = %.2f yr (tMRCA = %.2f)",
                     mean(res.μ_trace), arg_height(post_arg), t_max_sub - arg_height(post_arg)))
    println(@sprintf("    Operator acceptances:             slide=%d, scale=%d, swap=%d, add=%d, rem=%d, param(HMC)=%d",
                     res.accept_counts[:slide], res.accept_counts[:scale], res.accept_counts[:swap],
                     res.accept_counts[:add], res.accept_counts[:rem], res.accept_counts[:param]))

    # Temporal histogram of inferred reassortment times in post_arg
    rec_yrs = sort(reassortment_times(post_arg))
    if !isempty(rec_yrs)
        println("    Inferred reassortment years:      ", join([@sprintf("%.2f", y) for y in rec_yrs], ", "))
    end

    # 3. Non-Parametric Joint Coalescent–Recombination Skyline (Ne(t), ρ(t)) & Coupling α1
    K_sky = 8
    h_sky_max = min(arg_height(post_arg), 7.5)
    gh_sky = collect(range(0.0, h_sky_max; length = K_sky + 1))

    sky_map = fit_joint_skyline(post_arg; grid_heights = gh_sky, τ_Ne = 2.0, τ_rho = 2.0, order = 2)
    sky_hmc = sample_joint_skyline_hmc(post_arg; grid_heights = gh_sky, τ_Ne = 2.0, τ_rho = 2.0, order = 2,
                                       nsamples = 600, warmup = 300, nleapfrog = 6, rng = StableRNG(20261223))
    cpl = fit_coupled_skyline(post_arg; grid_heights = gh_sky, τ_Ne = 2.0, order = 1)

    println(@sprintf("\n[3] Non-Parametric Joint Skyline (K=%d bins over %.2f–%.2f, RW2 HMC):",
                     K_sky, t_max_sub - h_sky_max, t_max_sub))
    println(@sprintf("    HMC accept_rate = %.3f | Coupling slope α1 = %+.3f ± %.3f | penalized 2ΔQ = %.2f (nominal p = %.3e)",
                     sky_hmc.accept_rate, cpl.α1_hat, cpl.α1_se, cpl.lrt_stat, cpl.p_value))
    println("    Year    |   Ne_HMC [95% CI]          |   ρ_HMC [95% CI]              | c_k  r_k")
    println("    --------+----------------------------+-------------------------------+---------")
    for k in 1:K_sky
        yr = t_max_sub - sky_hmc.midpoints[k]
        println(@sprintf("    %6.2f  | %6.2f [%5.2f, %7.2f]   | %7.4f [%6.4f, %7.4f]     | %3d  %3d",
                         yr, sky_hmc.Ne_median[k], sky_hmc.Ne_q025[k], sky_hmc.Ne_q975[k],
                         sky_hmc.rho_median[k], sky_hmc.rho_q025[k], sky_hmc.rho_q975[k],
                         sky_map.stats.coal_counts[k], sky_map.stats.rec_counts[k]))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
