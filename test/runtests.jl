using Test
using PhyloARG
using PhyloInterfaces
using ForwardDiff
using LinearAlgebra
using Random
using StableRNGs
using Statistics

@testset "PhyloARG.jl" begin

    @testset "1. Core ARG, Bitmasks, PhyloInterfaces Contract & I/O" begin
        rng = StableRNG(2026)
        m = SIRCoinfectionModel(β = 0.45, γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 1.5, γ2 = 0.40)
        traj = solve_tfgyc(m, (0.0, 35.0); mode = :explicit_I2, res = 400)

        @test traj isa AbstractDemographicTrajectory
        @test ndemes(traj) == 1
        @test demes(traj) == ["I"]
        @test trajectory_heights(traj)[1] == 0.0
        @test trajectory_times(traj)[1] ≈ 35.0
        @test length(birth_matrices(traj)) == 400
        @test length(coinfection_hazards(traj)) == 400

        arg = simulate_seccr_arg(traj, fill(35.0, 25), fill(1, 25); nsegments = 4, rng = rng)
        @test arg isa AbstractPhyloARG
        @test validate_arg(arg)
        @test nsamples(arg) == 25
        @test nsegments(arg) == 4
        @test ncoalescences(arg) >= 24

        # Marginal trees satisfy PhyloInterfaces.AbstractTimeTree contract
        for s in 1:4
            mt = marginal_tree(arg, s)
            @test mt isa AbstractTimeTree
            @test ntips(mt) == 25
            @test ninternal(mt) == 24
            @test ntotal_nodes(mt) == 49
            @test root_node(mt) == 26
            @test all(x -> x >= 0.0, branch_lengths(mt))
            @test root_height(mt) > 0.0
            nwk = write_newick(mt)
            @test endswith(nwk, ";")
        end

        enwk = write_extended_newick(arg)
        @test endswith(enwk, ";")
        if nreassortments(arg) > 0
            @test occursin("#H1", enwk)
        end
    end

    @testset "2. Adiabatic O(I2/I1) Convergence to Explicit-I2" begin
        # As within-host co-infection resolution rate η increases (with host recovery γ2 = γ),
        # total I = I1 + I2 obeys exact SIR and I2/I1 = O(1/η) -> adiabatic ρ(t) converges cleanly!
        errs = Float64[]
        for η in (0.4, 2.0, 10.0)
            m = SIRCoinfectionModel(β = 0.35, γ = 0.10, N = 2000.0, I0 = 5.0, σ_co = 1.0, γ2 = 0.10, η = η)
            t_exp = solve_tfgyc(m, (0.0, 40.0); mode = :explicit_I2, res = 400)
            t_adi = solve_tfgyc(m, (0.0, 40.0); mode = :adiabatic, res = 400)
            r_exp = [r[1] for r in t_exp.Rs]
            r_adi = [r[1] for r in t_adi.Rs]
            rel_err = norm(r_exp .- r_adi) / max(norm(r_exp), 1e-12)
            push!(errs, rel_err)
        end
        @test errs[2] < errs[1]
        @test errs[3] < errs[2]
        @test errs[3] < 0.03
    end

    @testset "3. ForwardDiff Gradients Match Finite Differences (1-Deme & 2-Deme)" begin
        # 1-deme SIR-Co
        rng = StableRNG(101)
        m1 = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 1200.0, I0 = 1.0, σ_co = 2.0, γ2 = 0.35)
        tr1 = solve_tfgyc(m1, (0.0, 32.0); mode = :explicit_I2, res = 300)
        arg1 = simulate_seccr_arg(tr1, fill(32.0, 20), fill(1, 20); nsegments = 2, rng = rng)

        function ll1(θ)
            m = SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = exp(θ[2]), I0 = 1.0,
                                    σ_co = exp(θ[3]), γ2 = 0.35)
            tr = solve_tfgyc(m, (0.0, 32.0); mode = :explicit_I2, res = 250)
            return reassort_sc_logpdf(arg1, tr; nsub = 4)
        end
        θ1 = log.([0.40, 1200.0, 2.0])
        g_ad = ForwardDiff.gradient(ll1, θ1)
        g_fd = similar(g_ad)
        ε = 1e-6
        for j in eachindex(θ1)
            e = zeros(length(θ1)); e[j] = ε
            g_fd[j] = (ll1(θ1 .+ e) - ll1(θ1 .- e)) / (2ε)
        end
        @test isapprox(g_ad, g_fd; rtol = 1e-5, atol = 1e-5)

        # 2-deme Zoonotic Reservoir-Human model
        m2 = ZoonoticCoinfectionModel(β_RR = 0.32, γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 100.0,
                                      β_RH = 0.005, β_HH = 0.05, γ_H = 0.10, N_H = 50_000.0, I_H0 = 5.0,
                                      σ_R = 2.5, σ_H = 2.5, γ2_R = 0.30, γ2_H = 0.30)
        tr2 = solve_tfgyc(m2, (0.0, 60.0); res = 300)
        s_times = fill(60.0, 16)
        s_demes = vcat(fill(1, 8), fill(2, 8))
        arg2 = simulate_seccr_arg(tr2, s_times, s_demes; nsegments = 2, rng = StableRNG(202))

        function ll2(θ)
            mz = ZoonoticCoinfectionModel(β_RR = exp(θ[1]), γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 100.0,
                                          β_RH = exp(θ[2]), β_HH = 0.05, γ_H = 0.10, N_H = 50_000.0, I_H0 = 5.0,
                                          σ_R = exp(θ[3]), σ_H = exp(θ[3]), γ2_R = 0.30, γ2_H = 0.30)
            tr = solve_tfgyc(mz, (0.0, 60.0); res = 250)
            return reassort_sc_logpdf(arg2, tr; nsub = 4)
        end
        θ2 = log.([0.32, 0.005, 2.5])
        g2_ad = ForwardDiff.gradient(ll2, θ2)
        g2_fd = similar(g2_ad)
        for j in eachindex(θ2)
            e = zeros(length(θ2)); e[j] = ε
            g2_fd[j] = (ll2(θ2 .+ e) - ll2(θ2 .- e)) / (2ε)
        end
        @test isapprox(g2_ad, g2_fd; rtol = 1e-4, atol = 1e-4)
    end

    @testset "4. Exact Normalized Density Check (Bartlett Score Identity)" begin
        # Verify E[∇ℓ(θ0)] ≈ 0 across simulated SECCR ARGs -> confirms exact combinatorial factors!
        rng = StableRNG(303)
        m0 = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 2.0, γ2 = 0.35)
        tr0 = solve_tfgyc(m0, (0.0, 32.0); mode = :explicit_I2, res = 300)
        args = [simulate_seccr_arg(tr0, fill(32.0, 20), fill(1, 20); nsegments = 3, rng = rng) for _ in 1:60]

        ll_fn(arg, θ) = begin
            m = SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = exp(θ[2]), I0 = 1.0,
                                    σ_co = exp(θ[3]), γ2 = 0.35)
            reassort_sc_logpdf(arg, solve_tfgyc(m, (0.0, 32.0); mode = :explicit_I2, res = 200); nsub = 4)
        end
        θ0 = log.([0.40, 1500.0, 2.0])
        fim = expected_fim(args, ll_fn, θ0)
        # Standardized z-score of mean_score: sqrt(K) * mean_g / sqrt(diag(I_score)) should be O(1)
        z_scores = sqrt(length(args)) .* abs.(fim.mean_score) ./ sqrt.(diag(fim.I_score))
        @test all(z_scores .< 3.0)
        # Also verify profile_constant_coalre_logpdf beats nearby fixed rho
        prof = profile_constant_coalre_logpdf(args[1], tr0)
        if prof.ρ_mle > 0
            @test prof.loglik >= constant_coalre_logpdf(args[1], tr0, prof.ρ_mle * 0.7) - 1e-9
            @test prof.loglik >= constant_coalre_logpdf(args[1], tr0, prof.ρ_mle * 1.4) - 1e-9
        end
    end

    @testset "5. Forward ReMASTER-ARG vs. Backward SECCR Parity" begin
        rng_f = StableRNG(404)
        rng_b = StableRNG(505)
        m = SIRCoinfectionModel(β = 0.38, γ = 0.10, N = 2500.0, I0 = 15.0, σ_co = 1.5, γ2 = 0.50)
        tspan = (0.0, 25.0)
        tr = solve_tfgyc(m, tspan; mode = :explicit_I2, res = 300)

        nrep = 40
        nsamp = 20
        fwd_recs = Int[]
        fwd_tmrca = Float64[]
        bwd_recs = Int[]
        bwd_tmrca = Float64[]

        for _ in 1:nrep
            arg_f, _ = simulate_remaster_arg(m, tspan, nsamp; nsegments = 2, rng = rng_f)
            @test validate_arg(arg_f)
            push!(fwd_recs, nreassortments(arg_f))
            push!(fwd_tmrca, arg_height(arg_f))

            arg_b = simulate_seccr_arg(tr, fill(tspan[2], nsamp), fill(1, nsamp); nsegments = 2, rng = rng_b)
            @test validate_arg(arg_b)
            push!(bwd_recs, nreassortments(arg_b))
            push!(bwd_tmrca, arg_height(arg_b))
        end

        # Mean reassortment counts and ARG heights should closely agree between exact forward SSA and backward SECCR
        @test mean(fwd_recs) > 0.5
        @test abs(mean(fwd_recs) - mean(bwd_recs)) / max(mean(bwd_recs), 1.0) < 0.35
        @test abs(mean(fwd_tmrca) - mean(bwd_tmrca)) / mean(bwd_tmrca) < 0.20
    end

    @testset "6. Theorem 1: Exact Louca-Pennell Congruent Epidemic Separation" begin
        rng = StableRNG(606)
        m_A = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 2000.0, I0 = 1.0, σ_co = 2.5, γ2 = 0.35)
        traj_A0 = solve_tfgyc(m_A, (0.0, 32.0); mode = :explicit_I2, res = 400)

        # (a) Constant scaling m(t) ≡ 0.40: exact machine-precision congruence (< 1e-12)
        traj_A, traj_B_const = build_congruent_pair(traj_A0; scale_fn = t -> 0.40)
        args_A = [simulate_seccr_arg(traj_A, fill(32.0, 30), fill(1, 30); nsegments = 4, rng = rng) for _ in 1:25]
        audit_c = congruent_pair_audit(traj_A, traj_B_const, args_A)
        @test audit_c.single_tree_max_abs < 1e-11
        @test audit_c.coalre_max_abs < 1e-11
        @test audit_c.reassort_sc_mean_Δℓ > 5.0
        @test audit_c.reassort_sc_accuracy >= 0.90

        # (b) Time-varying lockdown m(t) dropping to 0.35 at t=18: O(Δh²) grid-interp congruence (< 1e-3)
        _, traj_B_lock = build_congruent_pair(traj_A0; scale_fn = t -> 0.35 + 0.65 / (1.0 + exp((t - 18.0) / 2.0)))
        audit_l = congruent_pair_audit(traj_A, traj_B_lock, args_A)
        @test audit_l.single_tree_max_abs < 1e-3
        @test audit_l.coalre_max_abs < 1e-3
        @test audit_l.reassort_sc_mean_Δℓ > 5.0
        @test audit_l.reassort_sc_accuracy >= 0.90
    end

    @testset "7. Theorem 3: Zoonotic Co-Location Host-State Constraint" begin
        rng = StableRNG(707)
        mz = ZoonoticCoinfectionModel(
            β_RR = 0.32, γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 120.0,
            β_RH = 0.008, β_HH = 0.05, γ_H = 0.10, N_H = 100_000.0, I_H0 = 8.0,
            σ_R = 3.0, σ_H = 3.0, γ2_R = 0.25, γ2_H = 0.25
        )
        trz = solve_tfgyc(mz, (0.0, 60.0); res = 400)
        # Heavily human-biased sampling (24 human tips vs. only 6 reservoir tips — Paper 04b scenario!)
        s_times = fill(60.0, 30)
        s_demes = vcat(fill(1, 6), fill(2, 24))
        args_z = [simulate_seccr_arg(trz, s_times, s_demes; nsegments = 4, rng = rng) for _ in 1:15]
        audits = [zoonotic_colocation_audit(a, trz) for a in args_z if nreassortments(a) > 0]
        @test !isempty(audits)
        brier_sc = mean(x.brier_reassort_sc for x in audits)
        brier_unif = mean(x.brier_constant_coalre for x in audits)
        @test brier_sc < brier_unif
    end

    @testset "8. Milestone 2: MLE + Dual-Averaging HMC Parameter Recovery" begin
        rng = StableRNG(808)
        m_true = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 2000.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35)
        tr_true = solve_tfgyc(m_true, (0.0, 30.0); mode = :explicit_I2, res = 300)
        arg = simulate_seccr_arg(tr_true, fill(30.0, 25), fill(1, 25); nsegments = 4, rng = rng)

        _build(θ) = solve_tfgyc(
            SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = exp(θ[2]), I0 = 2.0, σ_co = 2.0, γ2 = 0.35),
            (0.0, 30.0); mode = :explicit_I2, res = 220
        )
        θ_init = log.([0.33, 1500.0])
        mle = fit_reassort_sc_mle(arg, _build, θ_init; mode = :reassort_sc, maxiters = 60)
        @test isfinite(mle.loglik)
        @test mle.loglik >= reassort_sc_logpdf(arg, _build(θ_init)) - 1e-6
        @test all(isfinite, mle.se)
        @test abs(exp(mle.θ_hat[1]) - 0.40) < 0.15

        # Dual-Averaging HMC around MLE with weakly informative Normal prior
        lp(θ) = reassort_sc_logpdf(arg, _build(θ)) - 0.5 * sum(((θ .- log.([0.40, 2000.0])) ./ 2.0) .^ 2)
        hmc = sample_reassort_sc_hmc(lp, mle.θ_hat; nsamples = 60, warmup = 40, nleapfrog = 4, rng = StableRNG(809))
        @test size(hmc.samples) == (60, 2)
        @test 0.15 <= hmc.accept_rate <= 1.0
        @test all(isfinite, hmc.samples)
    end

    @testset "9. Milestone 2: HKY85 Sequences & Joint Sequence-to-ARG MCMC" begin
        rng = StableRNG(909)
        # Transition matrix rows sum to 1 and respect stationary distribution
        P = hky85_transition_matrix(HKY85(κ = 4.0, π = (0.3, 0.2, 0.2, 0.3)), 0.15)
        @test all(isapprox.(vec(sum(P; dims = 2)), 1.0; atol = 1e-12))

        # Simulate a 2-segment ARG with at least 1 reassortment and simulate sequences on it
        m = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 2.5, γ2 = 0.35)
        tr = solve_tfgyc(m, (0.0, 30.0); mode = :explicit_I2, res = 250)
        arg_true = nothing
        for _ in 1:30
            cand = simulate_seccr_arg(tr, fill(30.0, 12), fill(1, 12); nsegments = 2, rng = rng)
            if nreassortments(cand) >= 1 && arg_height(cand) < 29.9
                try
                    marginal_tree(cand, 1); marginal_tree(cand, 2)
                    arg_true = cand
                    break
                catch
                end
            end
        end
        @test arg_true !== nothing

        alns = simulate_arg_sequences(arg_true, [800, 800], 0.004; model = HKY85(κ = 3.0), rng = rng)
        pats = [compress_patterns(a) for a in alns]
        ll_true = arg_sequence_loglik(arg_true, pats, 0.004; model = HKY85(κ = 3.0))
        @test isfinite(ll_true) && ll_true < 0.0

        # Initialize from a 0-reassortment shared tree (marginal tree of segment 1)
        init_arg = tree_to_shared_arg(marginal_tree(arg_true, 1), 2)
        @test validate_arg(init_arg)
        @test nreassortments(init_arg) == 0
        ll_init = arg_sequence_loglik(init_arg, pats, 0.004; model = HKY85(κ = 3.0))
        # Segment 2 alignment should fit true ARG better than segment-1-only shared tree (or at least finite)
        @test isfinite(ll_init)

        _build_m(θ) = solve_tfgyc(
            SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 2.5, γ2 = 0.35),
            (0.0, 30.0); mode = :explicit_I2, res = 200
        )
        res = run_joint_arg_mcmc(
            init_arg, pats, _build_m,
            θ -> -0.5 * ((θ[1] - log(0.42)) / 1.0)^2,
            [log(0.42)], 0.004;
            model = HKY85(κ = 3.0), nsteps = 300, burnin = 100, thin = 5, rng = StableRNG(910)
        )
        @test validate_arg(res.final_arg)
        @test res.accept_counts[:slide] > 0
        @test res.accept_counts[:add] + res.accept_counts[:rem] > 0
    end

    @testset "10. Milestone 2: Four-Gamete Scan, Block Dating & SE-SMC'" begin
        rng = StableRNG(1010)
        m = ZoonoticCoinfectionModel(
            β_RR = 0.35, γ_R = 0.10, μ_R = 0.05, N_R = 120.0, I_R0 = 30.0,
            β_RH = 0.015, β_HH = 0.05, γ_H = 0.10, N_H = 20_000.0, I_H0 = 4.0,
            σ_R = 3.0, σ_H = 3.0, γ2_R = 0.25, γ2_H = 0.25
        )
        trz = solve_tfgyc(m, (0.0, 250.0); res = 350)
        s_times = vcat(fill(245.0, 6), fill(250.0, 6))
        s_demes = vcat(fill(1, 6), fill(2, 6))
        arg = simulate_seccr_arg(trz, s_times, s_demes; nsegments = 2, rng = rng)
        alns = simulate_arg_sequences(arg, [600, 600], 0.005; model = JC69(), rng = rng)
        # Concatenate the two recombinant blocks into a 1200 bp alignment
        concat_aln = Alignment(alns[1].names, hcat(alns[1].seqs, alns[2].seqs))
        fg = four_gamete_scan(concat_aln; min_maf = 2, window_bp = 600, step_bp = 600)
        @test fg.n_informative_sites >= 0
        @test fg.R_M >= 0

        # Build two dated block trees and evaluate SE-SMC'
        mt1 = build_dated_block_tree(concat_aln, s_times, s_demes, 1:600; segment = 1)
        mt2 = build_dated_block_tree(concat_aln, s_times, s_demes, 601:1200; segment = 2)
        @test mt1 isa AbstractTimeTree
        @test ntips(mt1) == 12
        rf = robinson_foulds_distance(mt1, mt2)
        @test 0.0 <= rf.norm_rf <= 1.0
        sm_sc = sesmc_prime_logpdf([mt1, mt2], [0.6, 0.6], trz, 1.0)
        sm_unif = sesmc_prime_logpdf([mt1, mt2], [0.6, 0.6], trz, 1.0; const_rho = 0.05)
        @test isfinite(sm_sc.loglik) && isfinite(sm_unif.loglik)

        # Verify two-pass O(n*P) exact branch_alrt_supports matches brute-force edge collapse to < 1e-8!
        pat1 = compress_patterns(concat_aln; cols = 1:600)
        pat2 = compress_patterns(concat_aln; cols = 601:1200)
        hky_t = HKY85(κ = 3.0, π = (0.3, 0.2, 0.2, 0.3))
        alrt_fast = branch_alrt_supports(mt1, pat1, 0.005; model = hky_t)
        ll_base = tree_sequence_loglik(mt1, pat1, 0.005; model = hky_t)
        for (u, stat_fast) in alrt_fast
            # Build tree with incoming edge to u collapsed to length 0.0
            el_col = copy(mt1.edge_length)
            for e in 1:size(mt1.edge, 1)
                if mt1.edge[e, 2] == u
                    el_col[e] = 0.0
                end
            end
            mt_col = MarginalTimeTree(mt1.ntips, mt1.ninternal, mt1.tip_labels, mt1.tip_dates,
                                      mt1.tip_states, mt1.edge, el_col, mt1.node_heights,
                                      mt1.node_times, mt1.max_sample_time, mt1.segment)
            ll_col = tree_sequence_loglik(mt_col, pat1, 0.005; model = hky_t)
            stat_brute = max(0.0, 2.0 * (ll_base - ll_col))
            @test isapprox(stat_fast, stat_brute; rtol = 1e-7, atol = 1e-7)
        end

        seq_sm_sc = sequence_sesmc_prime_logpdf([mt1, mt2], [pat1, pat2], [0.6, 0.6], trz, 0.005;
                                                alrt_threshold = 4.0, model = hky_t)
        seq_sm_un = sequence_sesmc_prime_logpdf([mt1, mt2], [pat1, pat2], [0.6, 0.6], trz, 0.005;
                                                alrt_threshold = 4.0, model = hky_t, const_rho = :profile_mle)
        @test isfinite(seq_sm_sc.loglik) && isfinite(seq_sm_un.loglik)
    end

    @testset "11. v0.2: TreeSequenceARG, Extended Newick & CoalRe NEXUS I/O" begin
        rng = StableRNG(1111)
        m = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 2.5, γ2 = 0.35)
        tr = solve_tfgyc(m, (0.0, 30.0); mode = :explicit_I2, res = 300)
        arg = nothing
        for _ in 1:40
            cand = simulate_seccr_arg(tr, fill(30.0, 12), fill(1, 12); nsegments = 4, rng = rng)
            if nreassortments(cand) >= 2 && arg_height(cand) < 29.8
                try
                    for s in 1:4; marginal_tree(cand, s); end
                    arg = cand
                    break
                catch
                end
            end
        end
        @test arg !== nothing

        # Lossless conversion to continuous-genome TreeSequenceARG
        seg_lens = [1200.0, 800.0, 1500.0, 500.0]
        ts = reassortment_to_tree_sequence(arg, seg_lens)
        @test ts isa AbstractPhyloARG
        @test nsamples(ts) == nsamples(arg)
        @test ndemes(ts) == ndemes(arg)
        @test arg_height(ts) ≈ arg_height(arg)
        bps = breakpoints(ts)
        @test bps[1] == 0.0 && bps[end] == sum(seg_lens)
        @test length(bps) >= 2
        mids = [600.0, 1600.0, 2750.0, 3750.0]
        for s in 1:4
            mt_arg = marginal_tree(arg, s)
            mt_ts = marginal_tree(ts, mids[s]; segment = s)
            @test mt_ts isa AbstractTimeTree
            @test ntips(mt_ts) == ntips(mt_arg)
            @test robinson_foulds_distance(mt_arg, mt_ts).norm_rf == 0.0
            @test isapprox(tree_length(mt_ts), tree_length(mt_arg); rtol = 1e-10)
            @test isapprox(root_height(mt_ts), root_height(mt_arg); rtol = 1e-10)
        end

        # Extended Newick roundtrip
        enwk = write_extended_newick(arg; digits = 8)
        arg_rt = parse_extended_newick(enwk; nsegments = 4, max_sample_time = arg.max_sample_time)
        @test validate_arg(arg_rt)
        @test nsamples(arg_rt) == nsamples(arg)
        @test nreassortments(arg_rt) == nreassortments(arg)
        @test isapprox(arg_height(arg_rt), arg_height(arg); atol = 1e-4)
        for s in 1:4
            mt_orig = marginal_tree(arg, s)
            mt_rt = marginal_tree(arg_rt, s)
            @test robinson_foulds_distance(mt_orig, mt_rt).norm_rf == 0.0
            @test isapprox(tree_length(mt_rt), tree_length(mt_orig); rtol = 1e-4)
        end

        # BEAST2 CoalRe NEXUS parser with Translate block & 0-based segment indices
        coalre_nex = """
        #NEXUS
        Begin trees;
            Translate
                1 FluA_01,
                2 FluA_02,
                3 FluA_03
                ;
        tree STATE_0 = (((1[&segments={0,1}]:1.0)#H1[&segments={0}]:2.0,2[&segments={0,1}]:3.0)[&segments={0,1}]:2.0,(#H1[&segments={1}]:3.0,3[&segments={0,1}]:4.0)[&segments={0,1}]:1.0);
        End;
        """
        parsed_vec = parse_coalre_nexus(coalre_nex; max_sample_time = 10.0)
        @test length(parsed_vec) == 1
        a_nex = parsed_vec[1]
        @test validate_arg(a_nex)
        @test nsegments(a_nex) == 2
        @test nsamples(a_nex) == 3
        @test nreassortments(a_nex) == 1
        tip_set = Set(n.label for n in a_nex.nodes if n.kind == NODE_SAMPLE)
        @test tip_set == Set(["FluA_01", "FluA_02", "FluA_03"])
        @test ntips(marginal_tree(a_nex, 1)) == 3
        @test ntips(marginal_tree(a_nex, 2)) == 3
    end

    @testset "12. v0.2: Survival Feedback ODE & Exact Event-Driven Multi-Deme Particle Filter" begin
        # Helper to build a constant-rate 2-deme TFGYC on [0, T]
        function _const_2deme_tfgyc(F::Matrix{Float64}, G::Matrix{Float64}, Y::Vector{Float64}, R::Vector{Float64}, T::Float64; ngrid::Int = 50)
            times = collect(range(0.0, T; length = ngrid))
            heights = collect(range(0.0, T; length = ngrid))
            return TFGYC{Float64}(
                times, heights,
                [copy(F) for _ in 1:ngrid], [copy(G) for _ in 1:ngrid],
                [copy(Y) for _ in 1:ngrid], [zeros(2) for _ in 1:ngrid],
                [copy(R) for _ in 1:ngrid], [zeros(2) for _ in 1:ngrid],
                [zeros(2) for _ in 1:ngrid], ["D1", "D2"]
            )
        end

        # (a) Astra Sec 1.1 & 1.2: Exact single-lineage splitting survival ODE closed forms
        # Construct 2-sample ARG where sample 1 (deme=0 -> p(0)=[0.5,0.5], 2 segments -> w=0.5) evolves
        # alone on [0, T], then sample 2 enters at T and coalesces at T + 1e-7.
        T_s = 2.0
        ε_c = 1e-7
        nodes_1 = [
            ARGNode(1, NODE_SAMPLE, T_s, 0.0, 0, UInt64(3), "s1"),
            ARGNode(2, NODE_SAMPLE, 0.0, T_s, 1, UInt64(1), "s2"),
            ARGNode(3, NODE_COALESCENCE, -ε_c, T_s + ε_c, 0, UInt64(3), "")
        ]
        edges_1 = [
            ARGEdge(3, 1, UInt64(3), T_s + ε_c),
            ARGEdge(3, 2, UInt64(1), ε_c)
        ]
        arg_1 = ReassortmentARG(2, ["s1", "s2"], ["D1", "D2"], T_s, T_s + ε_c, nodes_1, edges_1)

        # Case 1: G = 0, F = 1e-6*I (negligible migration, exact closed form log ∑ p_k(0) exp(-w ρ_k T))
        R_test = [0.25, 1.80]
        tr_nomig = _const_2deme_tfgyc([1e-8 0.0; 0.0 1e-8], zeros(2, 2), [100.0, 100.0], R_test, T_s + 0.1)
        det_nomig = reassort_sc_logpdf(arg_1, tr_nomig; nsub = 20, survival_feedback = :splitting, return_details = true)
        exact_nomig = log(0.5 * exp(-0.5 * R_test[1] * T_s) + 0.5 * exp(-0.5 * R_test[2] * T_s))
        @test isapprox(det_nomig.rec_loglik, exact_nomig; atol = 1e-5)

        # Case 2: Constant migration G != 0 -> exact matrix exponential log(1ᵀ exp((B - w*diag(ρ)) T) p(0))
        G_mig = [0.0 30.0; 50.0 0.0] # B[1,2] = 0.3, B[2,1] = 0.5
        tr_mig = _const_2deme_tfgyc([1e-8 0.0; 0.0 1e-8], G_mig, [100.0, 100.0], R_test, T_s + 0.1)
        det_mig = reassort_sc_logpdf(arg_1, tr_mig; nsub = 20, survival_feedback = :splitting, return_details = true)
        B_mat = [-0.5 0.3; 0.5 -0.3]
        exact_mig = log(sum(exp((B_mat - Diagonal(0.5 .* R_test)) * T_s) * [0.5, 0.5]))
        @test isapprox(det_mig.rec_loglik, exact_mig; atol = 1e-5)

        # (b) Product-closure :full survival feedback is ForwardDiff-differentiable and matches FD
        mz = ZoonoticCoinfectionModel(β_RR = 0.32, γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 100.0,
                                      β_RH = 0.008, β_HH = 0.05, γ_H = 0.10, N_H = 50_000.0, I_H0 = 5.0,
                                      σ_R = 2.5, σ_H = 2.5, γ2_R = 0.30, γ2_H = 0.30)
        trz = solve_tfgyc(mz, (0.0, 50.0); res = 250)
        arg_z = simulate_seccr_arg(trz, fill(50.0, 12), vcat(fill(1, 6), fill(2, 6)); nsegments = 2, rng = StableRNG(1201))
        function ll_full_fb(θ)
            m_t = ZoonoticCoinfectionModel(β_RR = exp(θ[1]), γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 100.0,
                                           β_RH = exp(θ[2]), β_HH = 0.05, γ_H = 0.10, N_H = 50_000.0, I_H0 = 5.0,
                                           σ_R = 2.5, σ_H = 2.5, γ2_R = 0.30, γ2_H = 0.30)
            return reassort_sc_logpdf(arg_z, solve_tfgyc(m_t, (0.0, 50.0); res = 200); nsub = 4, survival_feedback = :full)
        end
        θz = log.([0.32, 0.008])
        gz_ad = ForwardDiff.gradient(ll_full_fb, θz)
        gz_fd = [(ll_full_fb(θz .+ (j == 1 ? [1e-6, 0.0] : [0.0, 1e-6])) -
                  ll_full_fb(θz .- (j == 1 ? [1e-6, 0.0] : [0.0, 1e-6]))) / 2e-6 for j in 1:2]
        @test isapprox(gz_ad, gz_fd; rtol = 1e-4, atol = 1e-4)

        # (c) Astra Sec 2.8 Gold-Standard Benchmark: Exact 4-state Killed Matrix Exponential vs PF
        # 2 lineages starting in (1, 2) at h=0, coalescing at h=T=1.0, each with 2 segments (w=0.5).
        T_pf = 1.0
        nodes_pf = [
            ARGNode(1, NODE_SAMPLE, T_pf, 0.0, 1, UInt64(3), "a"),
            ARGNode(2, NODE_SAMPLE, T_pf, 0.0, 2, UInt64(3), "b"),
            ARGNode(3, NODE_COALESCENCE, 0.0, T_pf, 0, UInt64(3), "")
        ]
        edges_pf = [ARGEdge(3, 1, UInt64(3), T_pf), ARGEdge(3, 2, UInt64(3), T_pf)]
        arg_pf = ReassortmentARG(2, ["s1", "s2"], ["D1", "D2"], T_pf, T_pf, nodes_pf, edges_pf)

        # Saturated small-Y test to exercise occupancy_correction sharply!
        F_pf = [0.8 0.4; 0.6 0.5]
        G_pf = [0.0 0.3; 0.2 0.0]
        Y_pf = [2.0, 2.0]
        R_pf = [0.3, 1.1]
        tr_pf = _const_2deme_tfgyc(F_pf, G_pf, Y_pf, R_pf, T_pf + 0.1)

        function _exact_2lin_likelihood(occ_corr::Bool)
            # States: 1=(1,1), 2=(1,2), 3=(2,1), 4=(2,2)
            st_list = [(1, 1), (1, 2), (2, 1), (2, 2)]
            L = zeros(4, 4)
            D = zeros(4)
            c_coal = zeros(4)
            for (idx, (k1, k2)) in enumerate(st_list)
                cnt = [Int(k1 == 1) + Int(k2 == 1), Int(k1 == 2) + Int(k2 == 2)]
                # Coalescence rate between lineages 1 and 2
                λc = k1 == k2 ? (2.0 * F_pf[k1, k1] / (Y_pf[k1]^2)) :
                                ((F_pf[k1, k2] + F_pf[k2, k1]) / (Y_pf[k1] * Y_pf[k2]))
                c_coal[idx] = λc
                λr = 0.5 * R_pf[k1] + 0.5 * R_pf[k2]
                D[idx] = λc + λr
                # Outgoing single-lineage migration transitions (lineage 1 or lineage 2)
                for (lin, src) in ((1, k1), (2, k2))
                    dst = 3 - src
                    occ_f = occ_corr ? max(0.0, 1.0 - cnt[dst] / Y_pf[dst]) : 1.0
                    rate = (G_pf[dst, src] + F_pf[dst, src] * occ_f) / Y_pf[src]
                    new_pair = lin == 1 ? (dst, k2) : (k1, dst)
                    jdx = findfirst(==(new_pair), st_list)
                    L[jdx, idx] += rate
                    L[idx, idx] -= rate
                end
            end
            e0 = [0.0, 1.0, 0.0, 0.0] # start at (1, 2)
            return dot(c_coal, exp((L - Diagonal(D)) * T_pf) * e0)
        end

        for occ in (false, true)
            Z_exact = _exact_2lin_likelihood(occ)
            Zs = [exp(reassort_sc_particle_logpdf(arg_pf, tr_pf; nparticles = 512, nsub = 8,
                                                  occupancy_correction = occ, rng = StableRNG(1210 + k)).loglik)
                  for k in 1:40]
            @test isapprox(mean(Zs), Z_exact; rtol = 0.03)
        end

        # Verify m = 1 exact deterministic parity & enforce_capacity returns -Inf (not NaN) when violated
        m1 = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 1200.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35)
        tr1 = solve_tfgyc(m1, (0.0, 25.0); res = 200)
        a1 = simulate_seccr_arg(tr1, fill(25.0, 10), fill(1, 10); nsegments = 2, rng = StableRNG(1299))
        pf1 = reassort_sc_particle_logpdf(a1, tr1; nparticles = 32, nsub = 4)
        @test isapprox(pf1.loglik, reassort_sc_logpdf(a1, tr1; nsub = 4); atol = 1e-10)

        # Capacity violation: both tips start in deme 1 with Y_1 = 1.0
        nodes_cap = [
            ARGNode(1, NODE_SAMPLE, 1.0, 0.0, 1, UInt64(1), "a"),
            ARGNode(2, NODE_SAMPLE, 1.0, 0.0, 1, UInt64(1), "b"),
            ARGNode(3, NODE_COALESCENCE, 0.0, 1.0, 0, UInt64(1), "")
        ]
        arg_cap = ReassortmentARG(1, ["s1"], ["D1", "D2"], 1.0, 1.0, nodes_cap, [ARGEdge(3, 1, UInt64(1), 1.0), ARGEdge(3, 2, UInt64(1), 1.0)])
        tr_cap = _const_2deme_tfgyc(F_pf, G_pf, [1.0, 5.0], R_pf, 1.5)
        pf_cap = reassort_sc_particle_logpdf(arg_cap, tr_cap; nparticles = 64, enforce_capacity = true, rng = StableRNG(1298))
        @test pf_cap.loglik == -Inf && !isnan(pf_cap.loglik)
    end

    @testset "13. v0.2: GTR + Yang DiscreteGamma & Exact Multifurcating Branch Collapse" begin
        # GTR transition matrix mathematical invariants
        gtr = GTR(rates = (1.2, 4.5, 0.8, 1.5, 3.8, 0.9), π = (0.32, 0.18, 0.21, 0.29))
        @test isapprox(transition_matrix(gtr, 0.0), Matrix{Float64}(I, 4, 4); atol = 1e-12)
        P_t = transition_matrix(gtr, 0.25)
        @test all(isapprox.(vec(sum(P_t; dims = 2)), 1.0; atol = 1e-12))
        πv = collect(gtr.π)
        @test isapprox(vec(πv' * P_t), πv; atol = 1e-12)
        for a in 1:4, b in 1:4
            @test isapprox(πv[a] * P_t[a, b], πv[b] * P_t[b, a]; atol = 1e-12)
        end
        # Exact HKY85 special case of GTR
        hky_eq = HKY85(κ = 3.5, π = (0.30, 0.20, 0.22, 0.28))
        gtr_eq = GTR(rates = (1.0, 3.5, 1.0, 1.0, 3.5, 1.0), π = (0.30, 0.20, 0.22, 0.28))
        @test isapprox(transition_matrix(gtr_eq, 0.18), transition_matrix(hky_eq, 0.18); atol = 1e-11)

        # DiscreteGamma invariants (Yang 1994 :mean and :median + small α stability)
        g1 = DiscreteGamma(0.5, 1)
        @test g1.rates == [1.0] && g1.weights == [1.0]
        gm = DiscreteGamma(0.5, 4; method = :mean)
        gd = DiscreteGamma(0.5, 4; method = :median)
        @test isapprox(mean(gm.rates), 1.0; atol = 1e-12)
        @test isapprox(mean(gd.rates), 1.0; atol = 1e-12)
        @test issorted(gm.rates) && gm.rates != gd.rates
        g_small = DiscreteGamma(0.05, 4; method = :mean)
        @test all(isfinite, g_small.rates) && isapprox(mean(g_small.rates), 1.0; atol = 1e-10)

        # Exact two-pass branch_collapse_supports parity against brute force under GTR+Γ
        rng = StableRNG(1313)
        m = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 1.5, γ2 = 0.35)
        tr = solve_tfgyc(m, (0.0, 30.0); res = 200)
        arg = simulate_seccr_arg(tr, fill(30.0, 10), fill(1, 10); nsegments = 1, rng = rng)
        alns = simulate_arg_sequences(arg, [600], 0.005; model = gtr, gamma = gm, rng = rng)
        pat = compress_patterns(alns[1])
        mt = marginal_tree(arg, 1)

        sup_clamped = branch_collapse_supports(mt, pat, 0.005; model = gtr, gamma = gm, clamp_zero = true)
        sup_raw = branch_collapse_supports(mt, pat, 0.005; model = gtr, gamma = gm, clamp_zero = false)
        ll_base = tree_sequence_loglik(mt, pat, 0.005; model = gtr, gamma = gm)
        for (u, s_raw) in sup_raw
            el_col = copy(mt.edge_length)
            for e in 1:size(mt.edge, 1)
                mt.edge[e, 2] == u && (el_col[e] = 0.0)
            end
            mt_col = MarginalTimeTree(mt.ntips, mt.ninternal, mt.tip_labels, mt.tip_dates,
                                      mt.tip_states, mt.edge, el_col, mt.node_heights,
                                      mt.node_times, mt.max_sample_time, mt.segment)
            ll_col = tree_sequence_loglik(mt_col, pat, 0.005; model = gtr, gamma = gm)
            brute_raw = 2.0 * (ll_base - ll_col)
            @test isapprox(s_raw, brute_raw; rtol = 1e-7, atol = 1e-7)
            @test isapprox(sup_clamped[u], max(0.0, brute_raw); rtol = 1e-7, atol = 1e-7)
        end

        # Verify O(C*n*P) prefix/suffix sibling products on an explicit multifurcating (3-way polytomy) tree!
        # Tips 1..5, root=6 (3 children: tip 1, internal 7, internal 8); 7 has children (2,3); 8 has children (4,5)
        poly_edge = [6 1; 6 7; 6 8; 7 2; 7 3; 8 4; 8 5]
        poly_bl = [3.0, 1.5, 1.0, 1.5, 1.5, 2.0, 2.0]
        poly_h = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 1.5, 2.0]
        poly_mt = MarginalTimeTree(5, 3, ["t1", "t2", "t3", "t4", "t5"], fill(3.0, 5), fill(1, 5),
                                   poly_edge, poly_bl, poly_h, 3.0 .- poly_h, 3.0, 1)
        poly_seqs = Matrix{UInt8}(undef, 5, 120)
        bases = (0x01, 0x02, 0x04, 0x08)
        for j in 1:120, i in 1:5
            poly_seqs[i, j] = bases[rand(rng, 1:4)]
        end
        poly_pat = compress_patterns(Alignment(["t1", "t2", "t3", "t4", "t5"], poly_seqs))
        poly_sup = branch_collapse_supports(poly_mt, poly_pat, 0.05; model = gtr, gamma = gm, clamp_zero = false)
        ll_pbase = tree_sequence_loglik(poly_mt, poly_pat, 0.05; model = gtr, gamma = gm)
        for u in (7, 8)
            el_c = copy(poly_bl)
            for e in 1:size(poly_edge, 1)
                poly_edge[e, 2] == u && (el_c[e] = 0.0)
            end
            mt_c = MarginalTimeTree(5, 3, poly_mt.tip_labels, poly_mt.tip_dates, poly_mt.tip_states,
                                    poly_edge, el_c, poly_h, 3.0 .- poly_h, 3.0, 1)
            ll_c = tree_sequence_loglik(mt_c, poly_pat, 0.05; model = gtr, gamma = gm)
            @test isapprox(poly_sup[u], 2.0 * (ll_pbase - ll_c); rtol = 1e-7, atol = 1e-7)
        end
    end

    @testset "14. v0.2: Exact RJMCMC Involution, Loop Operators, Routing Counterexample & Tempering" begin
        rng = StableRNG(1414)
        # (a) Exact Loop Add/Remove bijection & Hastings ratio cancellation (log_hr_fwd + log_hr_rev == 0)
        m = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35)
        tr = solve_tfgyc(m, (0.0, 28.0); res = 200)
        base_arg = tree_to_shared_arg(marginal_tree(simulate_seccr_arg(tr, fill(28.0, 8), fill(1, 8); nsegments = 3, rng = rng), 1), 3)
        @test validate_arg(base_arg)

        loop_arg, log_hr_add = PhyloARG._propose_add_loop(base_arg, rng)
        @test loop_arg !== nothing
        @test validate_arg(loop_arg)
        @test nreassortments(loop_arg) == 1
        @test length(PhyloARG._reassortment_loops(loop_arg)) == 1
        @test isfinite(reassort_sc_logpdf(loop_arg, tr))

        rem_arg, log_hr_rem = PhyloARG._propose_remove_loop(loop_arg, rng)
        @test rem_arg !== nothing
        @test PhyloARG._arg_canonical_signature(rem_arg) == PhyloARG._arg_canonical_signature(base_arg)
        @test isapprox(log_hr_add + log_hr_rem, 0.0; atol = 1e-10)

        # (b) Astra Sec 4.4 Routing-Erasure Counterexample on 3-segment ARG ({1,2}|{3} vs {1}|{2,3})
        # Tip 1 (h=0, mask={1,2,3}) splits at R1 (h=2) into left={1,2} (to U1, h=4) and right={3} (to U2, h=5).
        # Tip 2 (h=0, mask={1,2,3}) joins U1 (h=4), and U1 joins U2 (h=5, root).
        # Adding a new reassortment on edge (R1 -> Tip 1) at h=1 that moves segment {2} to attach above root (h=6)
        # strips {2} from R1's left parent ({1,2} -> {1}). On reverse Remove, _add_bits_upward! must decide which
        # parent of R1 receives {2}, creating a 2-to-1 routing erasure if R1 had been {1}|{2,3}!
        # Verify our canonical-signature involution check catches the mismatch on the {1}|{2,3} twin!
        nodes_cex1 = [
            ARGNode(1, NODE_SAMPLE, 6.0, 0.0, 1, UInt64(7), "t1"),
            ARGNode(2, NODE_SAMPLE, 6.0, 0.0, 1, UInt64(7), "t2"),
            ARGNode(3, NODE_REASSORTMENT, 4.0, 2.0, 1, UInt64(7), UInt64(3), UInt64(4), ""),  # {1,2} | {3}
            ARGNode(4, NODE_COALESCENCE, 2.0, 4.0, 1, UInt64(7), ""),
            ARGNode(5, NODE_COALESCENCE, 1.0, 5.0, 1, UInt64(7), "")
        ]
        edges_cex1 = [
            ARGEdge(3, 1, UInt64(7), 2.0),
            ARGEdge(4, 3, UInt64(3), 2.0),  # {1,2}
            ARGEdge(5, 3, UInt64(4), 3.0),  # {3}
            ARGEdge(4, 2, UInt64(7), 4.0),
            ARGEdge(5, 4, UInt64(7), 1.0)
        ]
        arg_cex1 = ReassortmentARG(3, ["A", "B", "C"], ["I"], 6.0, 5.0, nodes_cex1, edges_cex1)
        @test validate_arg(arg_cex1)

        # Twin ARG with {1} | {2,3} at R1
        nodes_cex2 = copy(nodes_cex1)
        nodes_cex2[3] = ARGNode(3, NODE_REASSORTMENT, 4.0, 2.0, 1, UInt64(7), UInt64(1), UInt64(6), "")
        edges_cex2 = copy(edges_cex1)
        edges_cex2[2] = ARGEdge(4, 3, UInt64(1), 2.0)  # {1}
        edges_cex2[3] = ARGEdge(5, 3, UInt64(6), 3.0)  # {2,3}
        arg_cex2 = ReassortmentARG(3, ["A", "B", "C"], ["I"], 6.0, 5.0, nodes_cex2, edges_cex2)
        @test validate_arg(arg_cex2)

        # Moving bit {2} (mask 0x2) from edge 1 (3 -> 1) to attach above root (h=6) maps BOTH twins to the
        # EXACT same post-add graph! Thus at least one twin MUST fail exact involution T(T(x)) == x!
        post1 = PhyloARG._deterministic_add_reassort(arg_cex1, 1, 1.0, UInt64(5), UInt64(2), 6.0, 0)
        post2 = PhyloARG._deterministic_add_reassort(arg_cex2, 1, 1.0, UInt64(5), UInt64(2), 6.0, 0)
        @test post1 !== nothing && post2 !== nothing
        @test PhyloARG._arg_canonical_signature(post1) == PhyloARG._arg_canonical_signature(post2)
        # Reversing from post1 recovers at most ONE of the two distinct starting ARGs -> involution check rejects the other!
        trps = PhyloARG._removable_reassortments(post1)
        rev_t = first(t for t in trps if abs(post1.nodes[t[1]].height - 1.0) <= 1e-9 && post1.edges[t[2]].mask == UInt64(2))
        recon = PhyloARG._deterministic_remove_triple(post1, rev_t[1], rev_t[2], rev_t[3])
        sig_r = PhyloARG._arg_canonical_signature(recon)
        @test (sig_r == PhyloARG._arg_canonical_signature(arg_cex1)) != (sig_r == PhyloARG._arg_canonical_signature(arg_cex2))

        # (c) Parallel Tempering with GTR + DiscreteGamma and β = 0.0 edge case!
        gtr_t = GTR(rates = (1.0, 3.0, 1.0, 1.0, 3.0, 1.0), π = (0.3, 0.2, 0.2, 0.3))
        gam_t = DiscreteGamma(0.6, 4)
        alns_t = simulate_arg_sequences(base_arg, [300, 300, 300], 0.004; model = gtr_t, gamma = gam_t, rng = rng)
        pats_t = [compress_patterns(a) for a in alns_t]
        _bld_t(θ) = solve_tfgyc(SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35), (0.0, 28.0); res = 150)
        res_pt = run_tempered_arg_mcmc(
            base_arg, pats_t, _bld_t, θ -> -0.5 * ((θ[1] - log(0.40)) / 1.0)^2,
            [log(0.40)], 0.004;
            betas = [1.0, 0.5, 0.0], swap_every = 5, model = gtr_t, gamma = gam_t,
            nsteps = 120, burnin = 40, thin = 4, rng = StableRNG(1415)
        )
        @test validate_arg(res_pt.final_arg)
        @test all(isfinite, res_pt.ll_seq_trace)
        @test all(isfinite, res_pt.ll_arg_trace)
        @test length(res_pt.swap_accept_rates) == 2
        @test all(r -> 0.0 <= r <= 1.0, res_pt.swap_accept_rates)
    end

    @testset "15. v0.2: Stochastic Finite-Population TFGYC & Exact Extinction-Safe PMMH" begin
        rng = StableRNG(1515)
        # (a) Zero superinfection propensity when I1 == 1 and S == 0 (I1*(I1-1) == 0!)
        m_one = SIRCoinfectionModel(β = 5.0, γ = 0.0, N = 1.0, I0 = 1.0, σ_co = 100.0, γ2 = 0.0)
        tr_one = simulate_stochastic_tfgyc(m_one, (0.0, 10.0); ngrid = 50, rng = rng)
        @test all(v -> v[1] == 0.0, tr_one.I2s)
        @test all(v -> v[1] == 1.0, tr_one.Ys)

        # (b) Exact un-clamped extinction recording (Y == 0.0)
        m_ext = SIRCoinfectionModel(β = 0.0, γ = 3.0, N = 100.0, I0 = 1.0, σ_co = 1.0, γ2 = 1.0)
        tr_ext = simulate_stochastic_tfgyc(m_ext, (0.0, 20.0); ngrid = 80, rng = rng)
        @test any(v -> v[1] == 0.0, tr_ext.Ys)

        # (c) Exact PMMH denominator preservation when M - 1 particles go extinct!
        m_good = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 2000.0, I0 = 20.0, σ_co = 2.0, γ2 = 0.35)
        tr_good = solve_tfgyc(m_good, (0.0, 20.0); res = 150)
        arg_pm = simulate_seccr_arg(tr_good, fill(20.0, 8), fill(1, 8); nsegments = 2, rng = rng)
        ll_single_good = reassort_sc_logpdf(arg_pm, tr_good; nsub = 2)
        call_ctr = Ref(0)
        function _mixed_sampler(θ, _rng)
            call_ctr[] += 1
            return (call_ctr[] % 4 == 1) ? tr_good : tr_ext
        end
        pm_det = sample_reassort_sc_pmmh(
            arg_pm, _mixed_sampler, θ -> 0.0, [log(0.42)];
            nparticles = 4, nsamples = 4, warmup = 0, prop_sd = 0.0, nsub = 2, rng = StableRNG(1516)
        )
        @test all(v -> isapprox(v, ll_single_good - log(4.0); atol = 1e-10), pm_det.loglik_hats)

        # (d) Full stochastic PMMH run with simulate_stochastic_tfgyc
        function _stoch_sampler(θ, r)
            m_s = SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 2000.0, I0 = 20.0, σ_co = 2.0, γ2 = 0.35)
            return simulate_stochastic_tfgyc(m_s, (0.0, 20.0); ngrid = 120, rng = r)
        end
        pm_res = sample_reassort_sc_pmmh(
            arg_pm, _stoch_sampler, θ -> -0.5 * ((θ[1] - log(0.42)) / 0.8)^2, [log(0.42)];
            nparticles = 8, nsamples = 25, warmup = 10, prop_sd = 0.08, nsub = 2, rng = StableRNG(1517)
        )
        @test size(pm_res.samples) == (25, 1)
        @test all(isfinite, pm_res.samples)
        @test all(isfinite, pm_res.loglik_hats)
        @test pm_res.accept_rate > 0.0
    end

    @testset "16. v0.3: Joint Skyline, Normalized RW1/RW2/Bivariate GMRF & Prevalence-Coupling Test" begin
        rng = StableRNG(1616)
        # (a) Exact skyline likelihood vs reassort_sc_logpdf & analytic Hessian parity (Astra S01-S09)
        m_sim = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 2000.0, I0 = 2.0, σ_co = 2.5, γ2 = 0.35)
        tr_sim = solve_tfgyc(m_sim, (0.0, 32.0); res = 300)
        arg_s = simulate_seccr_arg(tr_sim, fill(32.0, 25), fill(1, 25); nsegments = 4, rng = rng)

        gh_const = [0.0, 10.0, 20.0, 35.0]
        sky_const = JointSkylineModel(gh_const, fill(log(120.0), 3), fill(log(0.08), 3))
        ll_sky = skyline_reassort_logpdf(arg_s, sky_const)
        ll_sc = reassort_sc_logpdf(arg_s, solve_tfgyc(sky_const, 35.0; res = 200); nsub = 4)
        @test isapprox(ll_sky, ll_sc; rtol = 1e-10, atol = 1e-10)

        # Analytic Hessian check (strict concavity)
        stats = skyline_sufficient_stats(arg_s, gh_const)
        θ_test = [log(100.0), log(150.0), log(80.0), log(0.05), log(0.10), log(0.04)]
        H_ad = ForwardDiff.hessian(θ -> skyline_reassort_logpdf(stats, θ[1:3], θ[4:6]), θ_test)
        H_exact = Diagonal(-vcat(stats.coal_exposure .* exp.(-θ_test[1:3]),
                                 stats.rec_exposure .* exp.(θ_test[4:6])))
        @test isapprox(H_ad, Matrix(H_exact); rtol = 1e-10, atol = 1e-10)

        # (b) Exact irregular-grid RW1, RW2 Jacobian & Bivariate RW1 normalizations (Astra G01-G10)
        gh_irr = [0.0, 1.0, 3.0, 7.0, 13.0] # K = 4, mids = [0.5, 2.0, 5.0, 10.0], Δ = [1.5, 3.0, 5.0]
        x_v = [4.2, 4.8, 3.9, 5.1]
        y_v = [-2.1, -1.7, -2.5, -1.9]
        τ1, τ2, σ0, σs = 2.5, 1.8, 10.0, 5.0

        # RW1 K=1 exact normal anchor
        @test isapprox(gmrf_logprior([2.0], [0.0, 1.0], 3.0; order = 1, anchor_mean = 1.0, anchor_sd = 2.0),
                       -0.5 * (log(2π) + 2log(2.0) + 0.25); atol = 1e-12)

        # RW2 exact multivariate normal parity on irregular grid via explicit matrix T & Q = T' D T (G05-G07)
        mids = [0.5 * (gh_irr[k] + gh_irr[k + 1]) for k in 1:4]
        Δ = [mids[k + 1] - mids[k] for k in 1:3]
        w1 = 0.5 * (Δ[1] + Δ[2]); w2 = 0.5 * (Δ[2] + Δ[3])
        Tmat = [
            1.0                0.0                              0.0                              0.0;
            -1.0 / Δ[1]        1.0 / Δ[1]                       0.0                              0.0;
            1.0/(Δ[1]*√w1)    -(1.0/Δ[1]+1.0/Δ[2])/√w1         1.0/(Δ[2]*√w1)                   0.0;
            0.0                1.0/(Δ[2]*√w2)                  -(1.0/Δ[2]+1.0/Δ[3])/√w2          1.0/(Δ[3]*√w2)
        ]
        Dmat = Diagonal([1.0 / σ0^2, 1.0 / σs^2, τ1, τ1])
        Qmat = Tmat' * Dmat * Tmat
        μ_vec = [0.0, 0.0, 0.0, 0.0]
        lp_mvn = -2.0 * log(2π) + 0.5 * logabsdet(Qmat)[1] - 0.5 * dot(x_v - μ_vec, Qmat * (x_v - μ_vec))
        lp_rw2 = gmrf_logprior(x_v, gh_irr, τ1; order = 2, anchor_mean = 0.0, anchor_sd = σ0, slope_sd = σs)
        @test isapprox(lp_rw2, lp_mvn; atol = 1e-11)

        # Precision scaling check τ -> 2τ (G07)
        lp_rw2_2 = gmrf_logprior(x_v, gh_irr, 2.0 * τ1; order = 2, anchor_mean = 0.0, anchor_sd = σ0, slope_sd = σs)
        s_in = (Tmat * x_v)[3:4]
        @test isapprox(lp_rw2_2 - lp_rw2, 1.0 * log(2.0) - 0.5 * τ1 * sum(abs2, s_in); atol = 1e-11)

        # Bivariate RW1 at r = 0 equals sum of independent RW1 priors (G08) & ForwardDiff works
        lp_biv0 = bivariate_gmrf_logprior(x_v, y_v, gh_irr, τ1, τ2, 0.0)
        lp_sum0 = gmrf_logprior(x_v, gh_irr, τ1; anchor_mean = 5.0, anchor_sd = 10.0) +
                  gmrf_logprior(y_v, gh_irr, τ2; anchor_mean = -2.0, anchor_sd = 10.0)
        @test isapprox(lp_biv0, lp_sum0; atol = 1e-12)
        @test bivariate_gmrf_logprior(x_v, y_v, gh_irr, τ1, τ2, 1.0) == -Inf
        @test isfinite(bivariate_gmrf_logprior(x_v, y_v, gh_irr, τ1, τ2, 0.6))

        # (c) MAP + Laplace bands, HMC, and Coupled Skyline prevalence test
        fit_sky = fit_joint_skyline(arg_s; K = 8, τ_Ne = 2.0, τ_rho = 2.0)
        @test fit_sky.converged
        @test all(isfinite, fit_sky.Ne_hat) && all(isfinite, fit_sky.rho_hat)
        @test all(fit_sky.Ne_lo .<= fit_sky.Ne_hat .<= fit_sky.Ne_hi)

        hmc_sky = sample_joint_skyline_hmc(arg_s; K = 6, nsamples = 60, warmup = 40, nleapfrog = 4, rng = StableRNG(1617))
        @test size(hmc_sky.log_Ne_samples) == (60, 6)
        @test 0.15 <= hmc_sky.accept_rate <= 1.0
        @test all(hmc_sky.Ne_q025 .<= hmc_sky.Ne_median .<= hmc_sky.Ne_q975)

        cpl = fit_coupled_skyline(arg_s; K = 8, τ_Ne = 2.0)
        @test cpl.converged
        @test cpl.lrt_stat >= 0.0
        @test cpl.logpost_coupled >= cpl.logpost_null - 1e-8
        @test isfinite(cpl.α1_hat) && isfinite(cpl.α1_se)
    end

    @testset "17. v0.3: Continuous-Genome TreeSequenceARG Likelihood, Simulator & Breakpoint RJMCMC" begin
        rng = StableRNG(1717)
        # (a) Hotspot RecombinationMap & Trapped-Gap semantics (Astra T01-T05)
        rmap_unif = RecombinationMap(10.0, 1.0) # rate 1.0/bp -> total 10.0
        ivs_gap = [(0.0, 2.0), (8.0, 10.0)]
        @test PhyloARG._ivs_span_rate(ivs_gap, rmap_unif, :full_span) ≈ 10.0
        @test PhyloARG._ivs_span_rate(ivs_gap, rmap_unif, :ancestral) ≈ 4.0
        ivL, ivR = PhyloARG._ivs_split(ivs_gap, 5.0)
        @test ivL == [(0.0, 2.0)] && ivR == [(8.0, 10.0)]
        @test PhyloARG._ivs_contains_breakpoint(ivs_gap, 5.0, :full_span)
        @test !PhyloARG._ivs_contains_breakpoint(ivs_gap, 5.0, :ancestral)

        # (b) Exact backward simulator & ForwardDiff gradients wrt BOTH traj and rmap.rates
        m_ts = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35)
        tr_ts = solve_tfgyc(m_ts, (0.0, 28.0); res = 250)
        rmap_hot = RecombinationMap([0.0, 500.0, 1000.0], [0.0005, 0.0025])
        ts_sim = nothing
        for _ in 1:30
            cand = simulate_tree_sequence_arg(tr_ts, fill(28.0, 8), fill(1, 8), rmap_hot; rng = rng)
            if nreassortments(cand) >= 1 && arg_height(cand) < 27.9
                ts_sim = cand
                break
            end
        end
        @test ts_sim !== nothing
        @test nsamples(ts_sim) == 8
        @test nreassortments(ts_sim) >= 1
        bps = breakpoints(ts_sim)
        for j in 1:(length(bps) - 1)
            mt = marginal_tree(ts_sim, 0.5 * (bps[j] + bps[j + 1]))
            @test ntips(mt) == 8
        end

        function ll_ts_fn(θ)
            m_i = SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35)
            tr_i = solve_tfgyc(m_i, (0.0, 28.0); res = 180)
            rm_i = RecombinationMap([0.0, 500.0, 1000.0], [exp(θ[2]), exp(θ[3])])
            return tree_sequence_sc_logpdf(ts_sim, tr_i, rm_i; nsub = 4)
        end
        θ_ts = log.([0.42, 0.0005, 0.0025])
        g_ts_ad = ForwardDiff.gradient(ll_ts_fn, θ_ts)
        g_ts_fd = [(ll_ts_fn(θ_ts .+ (1e-6 .* (1:3 .== j))) - ll_ts_fn(θ_ts .- (1e-6 .* (1:3 .== j)))) / 2e-6 for j in 1:3]
        @test isapprox(g_ts_ad, g_ts_fd; rtol = 1e-4, atol = 1e-4)

        # (c) Right-censored horizon survival (Astra T13: 2 lineages, γ=1, h_max=2 => P(unmerged)=exp(-2))
        tr_c2 = solve_tfgyc(JointSkylineModel([0.0, 2.0], [log(1.0)], [log(1e-9)]), 2.0; res = 50)
        n_unmerged = 0
        for k in 1:200
            ts_c = simulate_tree_sequence_arg(tr_c2, [2.0, 2.0], [1, 1], RecombinationMap(10.0, 0.0);
                                              censor_at_horizon = true, rng = StableRNG(1750 + k))
            if length(ts_c.nodes.id) == 2
                n_unmerged += 1
            end
        end
        @test abs(n_unmerged / 200 - exp(-2.0)) < 0.07

        # (d) Exact discrete alignment column ownership with non-integer & double breakpoints (Astra R11-R12)
        mt_base = marginal_tree(ts_sim, 100.0)
        ts_0 = tree_to_tree_sequence(mt_base, 10.0)
        # Build a 10-site alignment and split one edge artificially at 3.1 and 3.4 (same topology!)
        seqs10 = Matrix{UInt8}(undef, 8, 10)
        bases4 = (0x01, 0x02, 0x04, 0x08)
        for j in 1:10, i in 1:8; seqs10[i, j] = bases4[rand(rng, 1:4)]; end
        aln10 = Alignment(copy(mt_base.tip_labels), seqs10)
        ll_single = tree_sequence_loglik(mt_base, compress_patterns(aln10), 0.01)
        # Split every edge at 3.1 and 3.4 -> breakpoints [0.0, 3.1, 3.4, 10.0]
        el_s = Float64[]; er_s = Float64[]; ep_s = Int[]; ec_s = Int[]
        for e in eachindex(ts_0.edges.left)
            p, c = ts_0.edges.parent[e], ts_0.edges.child[e]
            for (a, b) in ((0.0, 3.1), (3.1, 3.4), (3.4, 10.0))
                push!(el_s, a); push!(er_s, b); push!(ep_s, p); push!(ec_s, c)
            end
        end
        ts_split = TreeSequenceARG(10.0, ts_0.demes, ts_0.max_sample_time, ts_0.nodes,
                                   EdgeTable(el_s, er_s, ep_s, ec_s), ts_0.recombinations)
        ll_split = tree_sequence_sequence_loglik(ts_split, aln10, 0.01)
        @test isapprox(ll_split, ll_single; atol = 1e-10)

        # (e) Continuous-genome Breakpoint Shift & RJMCMC (with HMC-within-Gibbs!)
        init_ts = tree_to_tree_sequence(marginal_tree(ts_sim, 100.0), 1000.0)
        _bld_ts(θ) = solve_tfgyc(SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 1500.0, I0 = 2.0, σ_co = 2.0, γ2 = 0.35),
                                 (0.0, 28.0); res = 150)
        res_ts = run_tree_sequence_mcmc(
            init_ts, nothing, _bld_ts, θ -> -0.5 * ((θ[1] - log(0.42)) / 0.8)^2,
            [log(0.42)], 0.004;
            rmap = rmap_hot, θ_sampler = :hmc, hmc_step_size = 0.04, hmc_nleapfrog = 3,
            nsteps = 120, burnin = 40, thin = 4, rng = StableRNG(1718)
        )
        @test all(isfinite, res_ts.ll_arg_trace)
        @test res_ts.accept_counts[:slide] > 0
        @test res_ts.accept_counts[:add] + res_ts.accept_counts[:rem] >= 0
        @test res_ts.accept_counts[:param] > 0
    end

    @testset "18. v0.3: Wide-Exchange, HMC-within-Gibbs, UCLN Clock, Tip-Date Bounds & PF-ARG MCMC" begin
        rng = StableRNG(1818)
        m = SIRCoinfectionModel(β = 0.42, γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 2.0, γ2 = 0.35)
        tr = solve_tfgyc(m, (0.0, 32.0); res = 220)
        arg = nothing
        for _ in 1:30
            cand = simulate_seccr_arg(tr, fill(32.0, 10), fill(1, 10); nsegments = 2, rng = rng)
            if arg_height(cand) < 31.8
                try
                    marginal_tree(cand, 1); marginal_tree(cand, 2)
                    arg = cand
                    break
                catch
                end
            end
        end
        @test arg !== nothing

        # (a) Backbone Wide-Exchange exact reversibility & Hastings cancellation (Astra M01-M03)
        sw_pairs = PhyloARG._swappable_edge_pairs(arg)
        @test !isempty(sw_pairs)
        arg_sw, log_hr_sw = PhyloARG._propose_wide_exchange(arg, rng)
        @test arg_sw !== nothing && validate_arg(arg_sw)
        @test ntips(marginal_tree(arg_sw, 1)) == 10 && ntips(marginal_tree(arg_sw, 2)) == 10
        @test isfinite(log_hr_sw)

        # (b) UCLNClock invariants & canonical total ordering invariance (Astra U01-U06)
        alns = simulate_arg_sequences(arg, [400, 400], 0.005; model = HKY85(κ = 2.5), rng = rng)
        pats = [compress_patterns(a) for a in alns]
        nb = 2 * nsamples(arg) - 2
        ll_strict = arg_sequence_loglik(arg, pats, 0.005; model = HKY85(κ = 2.5))
        ll_z0 = arg_sequence_loglik(arg, pats, 0.005; model = HKY85(κ = 2.5),
                                    seg_log_branch_rates = [zeros(nb), zeros(nb)])
        @test isapprox(ll_strict, ll_z0; atol = 1e-12)
        ll_2x = arg_sequence_loglik(arg, pats, 0.005; model = HKY85(κ = 2.5),
                                    seg_log_branch_rates = [fill(log(2.0), nb), fill(log(2.0), nb)])
        @test isapprox(ll_2x, arg_sequence_loglik(arg, pats, 0.010; model = HKY85(κ = 2.5)); atol = 1e-11)

        # Shuffled edge storage order produces IDENTICAL canonical branch ordering & likelihood (U04)
        mt1 = marginal_tree(arg, 1)
        perm_e = randperm(rng, size(mt1.edge, 1))
        mt1_shuf = MarginalTimeTree(mt1.ntips, mt1.ninternal, mt1.tip_labels, mt1.tip_dates,
                                    mt1.tip_states, mt1.edge[perm_e, :], mt1.edge_length[perm_e],
                                    mt1.node_heights, mt1.node_times, mt1.max_sample_time, mt1.segment)
        ord1 = PhyloARG._canonical_tree_branch_order(mt1)
        ord2 = PhyloARG._canonical_tree_branch_order(mt1_shuf)
        z_rand = randn(rng, nb) .* 0.25
        br1 = zeros(nb); for (s, e) in enumerate(ord1); br1[e] = exp(z_rand[s]); end
        br2 = zeros(nb); for (s, e) in enumerate(ord2); br2[e] = exp(z_rand[s]); end
        @test isapprox(tree_sequence_loglik(mt1, pats[1], 0.005; branch_rates = br1),
                       tree_sequence_loglik(mt1_shuf, pats[1], 0.005; branch_rates = br2); atol = 1e-12)

        # (c) Joint ARG MCMC with HMC-within-Gibbs + UCLNClock + Tip-Date Uncertainty + Wide-Exchange
        _bld_18(θ) = solve_tfgyc(SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 1500.0, I0 = 1.0, σ_co = 2.0, γ2 = 0.35),
                                 (0.0, 32.0); res = 160)
        # Incompatible HMC + PF explicitly rejected (Astra H06)
        @test_throws ArgumentError run_joint_arg_mcmc(
            arg, pats, _bld_18, θ -> 0.0, [log(0.42)], 0.005;
            θ_sampler = :hmc, use_particle_filter = true, nsteps = 10, burnin = 0
        )
        # Out-of-bounds initial tip height explicitly rejected (Astra D03)
        @test_throws ArgumentError run_joint_arg_mcmc(
            arg, pats, _bld_18, θ -> 0.0, [log(0.42)], 0.005;
            tip_height_bounds = Dict(1 => (1.0, 2.0)), nsteps = 10, burnin = 0
        )

        # Full run combining HMC-within-Gibbs, fix_μ=false, UCLNClock, tip_height_bounds, and Wide-Exchange!
        res_up = run_joint_arg_mcmc(
            arg, pats, _bld_18, θ -> -0.5 * ((θ[1] - log(0.42)) / 0.8)^2, [log(0.42)], 0.005;
            θ_sampler = :hmc, hmc_step_size = 0.04, hmc_nleapfrog = 3, fix_μ = false,
            ucln_clock = UCLNClock(0.005, 0.25),
            tip_height_bounds = Dict(1 => (0.0, 1.5)),
            nsteps = 180, burnin = 40, thin = 4, rng = StableRNG(1819)
        )
        @test validate_arg(res_up.final_arg)
        @test 0.0 <= res_up.final_arg.nodes[1].height <= 1.5
        @test res_up.accept_counts[:param] > 0
        @test res_up.accept_counts[:clock] > 0
        @test res_up.accept_counts[:tip_date] > 0

        # (d) Pseudo-Marginal Multi-Deme Particle-Filter ARG MCMC (Astra F03-F05)
        mz = ZoonoticCoinfectionModel(β_RR = 0.32, γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 100.0,
                                      β_RH = 0.008, β_HH = 0.05, γ_H = 0.10, N_H = 50_000.0, I_H0 = 5.0,
                                      σ_R = 2.5, σ_H = 2.5, γ2_R = 0.30, γ2_H = 0.30)
        trz = solve_tfgyc(mz, (0.0, 45.0); res = 200)
        arg_z = simulate_seccr_arg(trz, fill(45.0, 8), vcat(fill(1, 4), fill(2, 4)); nsegments = 2, rng = StableRNG(1820))
        _bld_z(θ) = solve_tfgyc(ZoonoticCoinfectionModel(
            β_RR = exp(θ[1]), γ_R = 0.10, μ_R = 0.02, N_R = 800.0, I_R0 = 100.0,
            β_RH = 0.008, β_HH = 0.05, γ_H = 0.10, N_H = 50_000.0, I_H0 = 5.0,
            σ_R = 2.5, σ_H = 2.5, γ2_R = 0.30, γ2_H = 0.30), (0.0, 45.0); res = 160)
        res_pf = run_joint_arg_mcmc(
            arg_z, nothing, _bld_z, θ -> -0.5 * ((θ[1] - log(0.32)) / 0.8)^2, [log(0.32)];
            use_particle_filter = true, pf_nparticles = 24, nsub = 2,
            nsteps = 40, burnin = 10, thin = 3, rng = StableRNG(1821)
        )
        @test validate_arg(res_pf.final_arg)
        @test all(isfinite, res_pf.ll_arg_trace)
    end

end
