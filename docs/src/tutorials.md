# Tutorials

## 1. Simulating & Scoring a Compartmental Reassortment ARG

```julia
using PhyloARG, StableRNGs

model = SIRCoinfectionModel(β = 0.40, γ = 0.10, N = 2500.0, I0 = 15.0, σ_co = 2.0, γ2 = 0.35)
traj = solve_tfgyc(model, (0.0, 26.0))

rng = StableRNG(42)
arg = simulate_seccr_arg(traj, fill(26.0, 25), fill(1, 25); nsegments = 4, rng = rng)

ll_reassort = reassort_sc_logpdf(arg, traj)
ll_single   = single_tree_sc_logpdf(arg, traj; segment = 1)
ll_coalre   = profile_constant_coalre_logpdf(arg, traj).loglik
```

## 2. Converting to Continuous-Genome `TreeSequenceARG` & Extended Newick / `CoalRe` I/O

```julia
ts = reassortment_to_tree_sequence(arg, [2000.0, 2000.0, 2000.0, 2000.0])
mt_seg2 = marginal_tree(ts, 2500.0) # coordinate inside segment 2

enwk = write_extended_newick(arg)
arg_rt = parse_extended_newick(enwk; nsegments = 4, max_sample_time = arg.max_sample_time)
```

## 3. Sequence-to-ARG Inference with `GTR + DiscreteGamma` & Parallel Tempering

```julia
gtr = GTR(rates = (1.0, 4.0, 1.0, 1.0, 4.0, 1.0), π = (0.3, 0.2, 0.2, 0.3))
gam = DiscreteGamma(0.5, 4) # Yang (1994) exact category means by default
alns = simulate_arg_sequences(arg, fill(1000, 4), 0.004; model = gtr, gamma = gam, rng = rng)
pats = [compress_patterns(a) for a in alns]

# Fast O(C * n * P) branch-collapse support screening under GTR+Γ
supports = branch_collapse_supports(marginal_tree(arg, 1), pats[1], 0.004; model = gtr, gamma = gam)

init_arg = tree_to_shared_arg(marginal_tree(arg, 1), 4)
res = run_tempered_arg_mcmc(
    init_arg, pats,
    θ -> solve_tfgyc(SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 2500.0, I0 = 15.0, σ_co = 2.0, γ2 = 0.35), (0.0, 26.0)),
    θ -> -0.5 * ((θ[1] - log(0.4))^2),
    [log(0.4)], 0.004;
    model = gtr, gamma = gam, betas = [1.0, 0.5, 0.2], nsteps = 400, burnin = 100, rng = rng
)
```

## 4. Exact Multi-Deme Co-Location, Survival Feedback & Particle Filtering

```julia
zmod = ZoonoticCoinfectionModel()
ztraj = solve_tfgyc(zmod, (0.0, 4.0))
zarg = simulate_seccr_arg(ztraj, fill(4.0, 16), vcat(fill(1, 4), fill(2, 12)); nsegments = 2, rng = rng)

ll_marg  = reassort_sc_logpdf(zarg, ztraj)
ll_split = reassort_sc_logpdf(zarg, ztraj; survival_feedback = :splitting)
ll_full  = reassort_sc_logpdf(zarg, ztraj; survival_feedback = :full)
pf       = reassort_sc_particle_logpdf(zarg, ztraj; nparticles = 256, occupancy_correction = true, rng = rng)
```

## 5. Stochastic Finite-Population Trajectory PMMH

```julia
traj_sampler(θ, r) = simulate_stochastic_tfgyc(
    SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 2500.0, I0 = 15.0, σ_co = 2.0, γ2 = 0.35),
    (0.0, 26.0); ngrid = 160, rng = r
)
pmmh = sample_reassort_sc_pmmh(
    arg, traj_sampler, θ -> -0.5 * ((θ[1] - log(0.4))^2), [log(0.4)];
    nparticles = 16, nsamples = 200, warmup = 50, rng = rng
)
```

## 6. Model-Free Joint Skyline ``(N_e(h), \rho(h))`` & Prevalence-Coupling Test (`v0.3.0`)

```julia
# Non-parametric MAP + Laplace 95% bands and HMC posteriors for Ne(h) and ρ(h)
sky_map = fit_joint_skyline(arg; K = 10, τ_Ne = 2.0, τ_rho = 2.0, order = 2)
sky_hmc = sample_joint_skyline_hmc(arg; K = 10, τ_Ne = 2.0, τ_rho = 2.0, nsamples = 400, rng = rng)

# Direct empirical test of log ρ(h) = α0 + α1 * log Ne(h) vs constant-rate CoalRe (α1 = 0)
cpl = fit_coupled_skyline(arg; K = 10, τ_Ne = 2.0)
println("Estimated coupling slope α1 = ", round(cpl.α1_hat; digits = 3),
        " ± ", round(cpl.α1_se; digits = 3), " (deviance = ", round(cpl.lrt_stat; digits = 2), ")")
```

## 7. Continuous-Genome `TreeSequenceARG` Recombination & HMC-within-Gibbs (`v0.3.0`)

```julia
# Hotspot recombination map (5× higher rate in second half of genome)
rmap = RecombinationMap([0.0, 5000.0, 10000.0], [1e-4, 5e-4])
ts_sim = simulate_tree_sequence_arg(traj, fill(26.0, 12), fill(1, 12), rmap; rng = rng)
ll_ts = tree_sequence_sc_logpdf(ts_sim, traj, rmap)

# Joint sequence-to-ARG MCMC with HMC-within-Gibbs, UCLN relaxed clock & uncertain tip date
res_joint = run_joint_arg_mcmc(
    init_arg, pats,
    θ -> solve_tfgyc(SIRCoinfectionModel(β = exp(θ[1]), γ = 0.10, N = 2500.0, I0 = 15.0, σ_co = 2.0, γ2 = 0.35), (0.0, 26.0)),
    θ -> -0.5 * ((θ[1] - log(0.4))^2),
    [log(0.4)], 0.004;
    model = gtr, gamma = gam, θ_sampler = :hmc, fix_μ = false,
    ucln_clock = UCLNClock(0.004, 0.25), tip_height_bounds = Dict(1 => (0.0, 1.0)),
    nsteps = 400, burnin = 100, rng = rng
)
```
