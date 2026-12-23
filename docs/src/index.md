# PhyloARG.jl

Pure-Julia **Structured Epidemic Ancestral Recombination & Reassortment Graph (ARG)**
simulation, differentiable `ReassortSC` structured coalescent likelihoods, non-parametric
joint coalescent–recombination skylines, continuous-genome homologous recombination inference,
multi-deme particle filtering, and reversible-jump joint sequence-to-ARG MCMC for the
`evorecipes` ecosystem.

## Core Capabilities

- **Typed ARG & Tree-Sequence Core**: `ReassortmentARG` (`UInt64` segment bitmasks up to 64
  segments), continuous-genome `TreeSequenceARG` (`NodeTable`, `EdgeTable`,
  `RecombinationTable`), zero-copy `marginal_tree` implementing
  `PhyloInterfaces.AbstractTimeTree`, and Extended Newick (`#H`) / `CoalRe` NEXUS I/O.
- **Compartmental Co-Infection Models & Dual Simulators**: Explicit-``I_2`` and adiabatic
  co-infection ODE trajectories (`SIRCoinfectionModel`, `SkylineSIRCoinfectionModel`,
  `ZoonoticCoinfectionModel`), optional `Catalyst.jl` stoichiometric reaction compiler
  (`PhyloARGCatalystExt`), forward Gillespie `ReMASTER-ARG` (`simulate_remaster_arg`), and
  backward coalescent `SECCR` simulators (`simulate_seccr_arg`, `simulate_tree_sequence_arg`).
- **Non-Parametric Joint Coalescent–Recombination Skyline (`v0.3.0`)**: Exact ``O(K)``
  sufficient-statistic piecewise-constant likelihoods (`skyline_reassort_logpdf`), exact
  normalized RW1 / irregular-grid RW2 / bivariate GMRF smoothing priors (`gmrf_logprior`,
  `bivariate_gmrf_logprior`), MAP + Laplace credible bands (`fit_joint_skyline`),
  Dual-Averaging HMC (`sample_joint_skyline_hmc`), and the semi-parametric prevalence-coupling
  test ``\log \rho_k = \alpha_0 + \alpha_1 \log N_{e,k}`` (`fit_coupled_skyline`).
- **Continuous-Genome Homologous Recombination (`v0.3.0`)**: Hotspot-capable
  `RecombinationMap`, `ForwardDiff`-differentiable `tree_sequence_sc_logpdf` (`:full_span`
  Hudson CwR and `:ancestral` modes, hierarchical multi-deme survival feedback), exact
  boundary-safe alignment likelihood `tree_sequence_sequence_loglik`, and reversible-jump
  continuous-genome breakpoint MCMC (`run_tree_sequence_mcmc`).
- **Joint Sequence-to-ARG Inference & Multi-Deme Particle Filtering**:
  - `ForwardDiff`-compatible `reassort_sc_logpdf` (`survival_feedback = :none | :splitting | :full`)
    and exact event-driven CTMC multi-deme particle filter (`reassort_sc_particle_logpdf`
    with `occupancy_correction` and `enforce_capacity`).
  - L-BFGS MLE (`fit_reassort_sc_mle`), Dual-Averaging HMC (`sample_reassort_sc_hmc`),
    extinction-safe stochastic PMMH (`sample_reassort_sc_pmmh`), reversible-jump joint
    sequence-to-ARG MCMC (`run_joint_arg_mcmc`), and parallel tempering (`run_tempered_arg_mcmc`)
    with **Backbone Wide-Exchange**, **HMC-within-Gibbs** (`θ_sampler = :hmc`), canonical-order
    **`UCLNClock`** relaxed molecular clocks, **tip-date uncertainty** sampling, and
    **pseudo-marginal particle-filter ARG MCMC**.
- **Sequence Likelihoods & Polytomy Screening**: Compressed-pattern `JC69`, `HKY85`, and
  `GTR` + Yang (1994) `DiscreteGamma` (`+Γ`) Felsenstein pruning, exact two-pass
  ``O(C \cdot n \cdot P)`` fixed-edge branch-collapse likelihood contrasts
  (`branch_collapse_supports`), Hudson–Kaplan four-gamete lower bound (``R_h``), and
  sequence-certified `SE-SMC'`.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/evorecipes/PhyloARG.jl")
```
