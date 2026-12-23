# PhyloARG.jl

Pure-Julia **Structured Epidemic Ancestral Recombination & Reassortment Graph (ARG)** simulation, differentiable `ReassortSC` structured coalescent likelihoods, non-parametric joint coalescent–recombination skylines, continuous-genome homologous recombination inference, event-driven multi-deme particle filtering, and reversible-jump joint sequence-to-ARG MCMC for the `evorecipes` ecosystem.

## Core Thesis

Viral reassortment (Influenza A, Lassa, Oropouche, hantaviruses) and homologous recombination (MERS-CoV, HIV-1, seasonal coronaviruses) require **host co-infection**. Combining local coalescence ($\lambda_{\text{coal}} \propto \beta_{\text{eff}}(t) / I(t)$) with prevalence-coupled co-infection splitting ($\lambda_{\text{rec}} \propto \beta_{\text{eff}}(t) \cdot I(t)/N$) turns recombination from a phylogenetic nuisance into an orthogonal genomic prevalence sensor that:

1. Separates time-varying transmission $\beta(t)$ from prevalence $I(t)$ on Louca–Pennell congruent epidemic pairs where both single-tree structured coalescent and constant-rate `CoalRe` have identically zero log-likelihood ratio.
2. Restores Fisher Information Matrix rank under piecewise-constant / skyline transmission dynamics.
3. Enforces a hard physical host co-location constraint at every reassortment/recombination node in multi-deme zoonoses.

## Architecture (`v0.3.0`)

- **`src/arg.jl` & `src/tree_sequence.jl`**: `AbstractPhyloARG`, `ReassortmentARG` (zero-allocation `UInt64` segment bitmasks up to 64 segments), continuous-genome `TreeSequenceARG` (`NodeTable`, `EdgeTable`, `RecombinationTable`, `reassortment_to_tree_sequence`), zero-copy `marginal_tree` implementing `PhyloInterfaces.AbstractTimeTree`, right-censored `marginal_subarg`, and full Extended Newick (`#H`) + BEAST2 `CoalRe` NEXUS serialization/parsing (`write_extended_newick`, `parse_extended_newick`, `parse_coalre_nexus`).
- **`src/models.jl` & `src/skyline.jl`**:
  - `TFGYC <: AbstractDemographicTrajectory` trajectories and `ForwardDiff`-compatible compartmental co-infection ODE models (`SIRCoinfectionModel`, `SkylineSIRCoinfectionModel`, `ZoonoticCoinfectionModel`), explicit-$I_2$ and adiabatic formulations, plus `build_congruent_pair`.
  - **Non-parametric Joint Coalescent–Recombination Skyline**: exact $O(K)$ sufficient-statistic likelihood (`skyline_reassort_logpdf`), exact normalized RW1 / irregular-grid RW2 / bivariate GMRF smoothing priors (`gmrf_logprior`, `bivariate_gmrf_logprior`), MAP + Laplace credible bands (`fit_joint_skyline`), Dual-Averaging HMC (`sample_joint_skyline_hmc`), and the semi-parametric prevalence-coupling test $\log\rho_k = \alpha_0 + \alpha_1\log N_{e,k}$ (`fit_coupled_skyline`).
- **`src/tree_sequence_inference.jl`**: Hotspot-capable `RecombinationMap`, `ForwardDiff`-differentiable continuous-genome `tree_sequence_sc_logpdf` (`:full_span` Hudson CwR & `:ancestral` modes, hierarchical multi-deme survival feedback), exact backward simulator `simulate_tree_sequence_arg` (stochastic completion or explicit right-censoring), boundary-safe alignment likelihood `tree_sequence_sequence_loglik`, and continuous-genome breakpoint RJMCMC (`run_tree_sequence_mcmc`).
- **`src/reaction_compiler.jl` & `ext/PhyloARGCatalystExt.jl`**: Weak-dependency `Catalyst.jl` stoichiometric co-infection compiler (`classify_coinfection_reactions`, `reaction_system_to_tfgyc`).
- **`src/simulate.jl`**: Exact forward–backward individual-host Gillespie **ReMASTER-ARG** simulator (`simulate_remaster_arg`) and exact backward ODE-driven **SECCR** coalescent simulator (`simulate_seccr_arg`).
- **`src/reassort_sc.jl` & `src/inference.jl`**:
  - End-to-end `ForwardDiff`-differentiable `reassort_sc_logpdf` with hierarchical multi-deme survival feedback (`survival_feedback = :none | :splitting | :full`), plus matched `single_tree_sc_logpdf`, `constant_coalre_logpdf`, and `profile_constant_coalre_logpdf`.
  - Exact event-driven CTMC joint-state multi-deme particle filter (`reassort_sc_particle_logpdf`) with optional finite-population donor-sampling occupancy correction (`occupancy_correction = true`) and deme-capacity enforcement (`enforce_capacity = true`).
  - Box-constrained L-BFGS MLE (`fit_reassort_sc_mle`), pure-Julia Dual-Averaging HMC (`sample_reassort_sc_hmc`), and exact extinction-safe stochastic-trajectory PMMH (`simulate_stochastic_tfgyc`, `sample_reassort_sc_pmmh`).
- **`src/sequences.jl` & `src/network_mcmc.jl`**:
  - Fast IUPAC FASTA reader, `SitePatterns` compression, `JC69` / `HKY85` / `GTR` (exact symmetric eigendecomposition) + Yang (1994) `DiscreteGamma` (`+Γ`) + canonical-order `UCLNClock` relaxed molecular clock Felsenstein pruning, and exact two-pass $O(C \cdot n \cdot P)$ fixed-edge branch-collapse likelihood contrasts (`branch_collapse_supports`).
  - Exact reversible-jump joint sequence-to-ARG MCMC (`run_joint_arg_mcmc`) and Metropolis-coupled parallel tempering (`run_tempered_arg_mcmc`) with canonical-signature involution verification (`T(T(x, u)) == (x, u)`), matched Reassortment Loop Add/Remove, Backbone Wide-Exchange, gradient-based **HMC-within-Gibbs** (`θ_sampler = :hmc`), uncertain **tip-date sampling** (`tip_height_bounds`), and **pseudo-marginal particle-filter ARG MCMC** (`use_particle_filter = true`).
- **`src/sesmc_prime.jl` & `src/identifiability.jl`**: Hudson–Kaplan four-gamete scan ($R_h$), host-enrichment bootstrap, clock-dated block trees, sequence-certified polytomy-collapsed `SE-SMC'` (`sequence_sesmc_prime_logpdf`), and exact `ForwardDiff` FIM audits (`expected_fim`, `congruent_pair_audit`, `zoonotic_colocation_audit`).

## Installation

Requires Julia 1.11+ (for `[sources]` resolution of `PhyloInterfaces.jl` until registered):

```julia
using Pkg
Pkg.add(url = "https://github.com/evorecipes/PhyloARG.jl")
```

## Verification

Run the full 18-testset suite (`362/362` tests, verified across two code-blinded GPT-6.3 Astra mathematical reviews covering `v0.2.0` and `v0.3.0`):

```julia
using Pkg
Pkg.activate(".")
Pkg.test()
```
