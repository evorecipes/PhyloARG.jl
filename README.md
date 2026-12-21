# PhyloARG.jl

Pure-Julia **Structured Epidemic Ancestral Recombination & Reassortment Graph (ARG)** simulation, differentiable `ReassortSC` structured coalescent likelihoods, and phylodynamic identifiability diagnostics for the `evorecipes` ecosystem.

## Core Thesis

Viral reassortment (Influenza A, Lassa, Oropouche, hantaviruses) and homologous recombination (MERS-CoV, HIV-1, seasonal coronaviruses) require **host co-infection**. Combining local coalescence ($\lambda_{\text{coal}} \propto \beta_{\text{eff}}(t) / I(t)$) with prevalence-coupled co-infection splitting ($\lambda_{\text{rec}} \propto \beta_{\text{eff}}(t) \cdot I(t)/N$) turns recombination from a phylogenetic nuisance into an orthogonal genomic prevalence sensor that:

1. Separates time-varying transmission $\beta(t)$ from prevalence $I(t)$ on Louca–Pennell congruent epidemic pairs where both single-tree structured coalescent and constant-rate `CoalRe` have identically zero log-likelihood ratio.
2. Restores Fisher Information Matrix rank under piecewise-constant / skyline transmission dynamics.
3. Enforces a hard physical host co-location constraint at every reassortment/recombination node in multi-deme zoonoses.

## Architecture

- **`src/arg.jl`**: `AbstractPhyloARG`, `ReassortmentARG` (zero-allocation `UInt64` segment bitmasks up to 64 segments), zero-copy `marginal_tree(arg, seg)` implementing `PhyloInterfaces.AbstractTimeTree`, right-censored `marginal_subarg`, and extended Newick (`#H`) serialization.
- **`src/models.jl`**: `TFGYC <: AbstractDemographicTrajectory` trajectories and `ForwardDiff`-compatible compartmental co-infection ODE models (`SIRCoinfectionModel`, `SkylineSIRCoinfectionModel`, `ZoonoticCoinfectionModel`), supporting both explicit-$I_2$ and adiabatic ($I_2$-lumped) formulations, plus `build_congruent_pair`.
- **`src/reaction_compiler.jl` & `ext/PhyloARGCatalystExt.jl`**: Weak-dependency `Catalyst.jl` stoichiometric co-infection compiler (`classify_coinfection_reactions`, `reaction_system_to_tfgyc`).
- **`src/simulate.jl`**: Exact forward–backward individual-host Gillespie **ReMASTER-ARG** simulator (`simulate_remaster_arg`) and exact backward ODE-driven **SECCR** coalescent simulator (`simulate_seccr_arg`).
- **`src/reassort_sc.jl` & `src/inference.jl`**: End-to-end `ForwardDiff`-differentiable `reassort_sc_logpdf`, matched `single_tree_sc_logpdf` / `constant_coalre_logpdf` / `profile_constant_coalre_logpdf`, box-constrained L-BFGS MLE (`fit_reassort_sc_mle`), and pure-Julia Dual-Averaging HMC (`sample_reassort_sc_hmc`).
- **`src/sequences.jl` & `src/network_mcmc.jl`**: Fast IUPAC FASTA reader, `SitePatterns` compression, `HKY85`/`JC69` Felsenstein pruning, exact two-pass $O(nP)$ branch aLRT (`branch_alrt_supports`), and reversible-jump joint sequence-to-ARG MCMC (`run_joint_arg_mcmc`).
- **`src/sesmc_prime.jl` & `src/identifiability.jl`**: Hudson–Kaplan four-gamete scan (`R_M`), host-enrichment bootstrap, clock-dated block trees, sequence-certified polytomy-collapsed `SE-SMC'` (`sequence_sesmc_prime_logpdf`), and exact `ForwardDiff` FIM audits (`expected_fim`, `congruent_pair_audit`, `zoonotic_colocation_audit`).

## Verification

Run the full 10-testset suite (`180/180` tests):

```julia
using Pkg
Pkg.activate(".")
Pkg.test()
```
