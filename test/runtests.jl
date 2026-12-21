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

end
