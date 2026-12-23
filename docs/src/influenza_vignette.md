# Empirical Vignette: Seasonal Influenza A/H3N2 (New York State, 1998–2005)

This vignette demonstrates end-to-end estimation of time-varying effective population size
``N_e(t)``, co-infection reassortment hazard ``\rho(t)``, and the prevalence-coupling slope
``\alpha_1`` on a real, high-reassortment empirical virus: **seasonal human Influenza A/H3N2
in New York State (1998–2005)** from the NIAID Influenza Genome Sequencing Project
(Ghedin et al. 2005, *Nature* 437:1162–1166; Holmes et al. 2005, *PLOS Biology* 3:e300).

The runnable script lives at `examples/influenza_h3n2_skyline_vignette.jl` and reads the
SHA-256-verified 4-segment benchmark `influenza-h3n2-ny-4seg-holmes2005` in
`PhyloBenchmarks.jl`.

## 1. Benchmark Dataset Overview

`influenza-h3n2-ny-4seg-holmes2005` contains **73 exact day-dated isolates** spanning 7
consecutive winter seasons (`1998.84–2005.18`), with gap-free codon-aligned coding sequences
across four iconic segments (`6,888 nt` total):

| Segment | Gene | Length (nt) | Root Height (yr) | Clock tMRCA | Tree Length (yr) | Certified Branches (``2\Delta\ell_{\mathrm{collapse}} \ge 10``) |
|:---|:---|---:|---:|---:|---:|---:|
| 1 | `PB2` | 2,280 | 7.84 | 1997.34 | 57.22 | 26 / 71 (36.6%) |
| 4 | `HA`  | 1,701 | 7.17 | 1998.01 | 37.60 | 24 / 71 (33.8%) |
| 5 | `NP`  | 1,497 | 7.33 | 1997.85 | 48.37 | 20 / 71 (28.2%) |
| 6 | `NA`  | 1,410 | 9.77 | 1995.41 | 63.78 | 24 / 71 (33.8%) |

Pairwise normalized Robinson–Foulds discordance across all 73 isolates ranges from **`0.662`
(`NP` vs. `NA`) to `0.732` (`HA` vs. `NP`)**, and `NA` has a `2.6`-year deeper tMRCA and
`70%` greater total tree length than `HA` — reflecting repeated antigenic selective sweeps on
`HA` decoupled from persistent `NA`/`PB2` lineages via frequent host co-infection reassortment.

## 2. Joint 4-Segment Sequence-to-ARG MCMC

We extract a year-stratified 40-isolate panel (`5` isolates/year across `1998–2005`,
`40 × 6,888 nt`), initialize from the **0-reassortment `HA` shared tree** (`tree_to_shared_arg`),
and run `6,000` iterations of `run_joint_arg_mcmc` using:
- `GTR` nucleotide substitution model,
- **Backbone Wide-Exchange**, involution-verified **Add/Remove Reassortment**, **Loop Add/Remove**,
  node-height slides, and global scaling,
- **`ForwardDiff` HMC-within-Gibbs** (`θ_sampler = :hmc`) over a 4-bin seasonal GMRF skyline
  prior alongside joint molecular clock rate inference (`fix_μ = false`).

```julia
using PhyloARG, StableRNGs

gtr = GTR(rates = (1.0, 6.0, 1.0, 1.0, 6.0, 1.0), π = (0.33, 0.19, 0.23, 0.25))
init_arg = tree_to_shared_arg(trees_sub[2], 4; demes = ["human"]) # 0-reassort HA tree

gh_prior = collect(range(0.0, max(arg_height(init_arg) * 2.5, 25.0); length = 5))
builder(θ) = solve_tfgyc(JointSkylineModel(gh_prior, θ[1:4], fill(θ[5], 4)), t_max_sub; res = 80)
logprior(θ) = gmrf_logprior(θ[1:4], gh_prior, 1.0; order = 1, anchor_mean = log(2.0), anchor_sd = 3.0) -
              0.5 * ((θ[5] - log(0.25)) / 2.0)^2

res = run_joint_arg_mcmc(
    init_arg, pats_sub, builder, logprior,
    vcat(fill(log(2.0), 4), [log(0.25)]), 0.004;
    model = gtr, θ_sampler = :hmc, hmc_step_size = 0.04, hmc_nleapfrog = 3,
    fix_μ = false, λ_prop = 0.5, nsteps = 6000, burnin = 2000, thin = 10,
    rng = StableRNG(20261222)
)
```

**Observed empirical convergence (`16s` runtime on Julia 1.13):**
- Sequence log-likelihood climbs **`+959.0 nats`** (`-16,352.7 → -15,393.6`).
- All non-`HA` segment normalized RF distances drop simultaneously (`PB2: 0.526 → 0.368`,
  `NP: 0.500 → 0.289`, `NA: 0.500 → 0.395`).
- Inferred whole-genome substitution rate **`μ = 3.22 × 10⁻³` sub/site/yr** (tMRCA `1996.61`),
  matching published H3N2 molecular clock estimates.
- Discovers **`15` reassortments (`mean = 10.16`, range `7–15`)**, clustering in the **1998–1999
  Sydney/97 wave** (`1998.26–1999.32`) and the **2001–2004 Fujian/02 & California/04 waves**
  (`2001.71–2004.78`), with **zero reassortments during the 2000–2001 H3N2 trough** (when H1N1
  dominated New York winter circulation).

## 3. Model-Free Joint Skyline ``(N_e(t), \rho(t))`` & Prevalence Coupling ``\alpha_1``

Passing the inferred posterior ARG to `sample_joint_skyline_hmc(..., order = 2)` (RW2 GMRF)
and `fit_coupled_skyline`:

```julia
gh_sky = collect(range(0.0, min(arg_height(res.final_arg), 7.5); length = 9))
sky_hmc = sample_joint_skyline_hmc(res.final_arg; grid_heights = gh_sky,
                                   τ_Ne = 2.0, τ_rho = 2.0, order = 2,
                                   nsamples = 600, warmup = 300, rng = StableRNG(20261223))
cpl = fit_coupled_skyline(res.final_arg; grid_heights = gh_sky, τ_Ne = 2.0, order = 1)
```

| Calendar Year | ``\hat{N}_e`` HMC `[95% CI]` | ``\hat{\rho}`` HMC (`/yr`) `[95% CI]` | Coalescences ``c_k`` | Reassortments ``r_k`` |
|---:|---:|---:|---:|---:|
| 2004.71 | 3.07 `[1.53, 6.71]` | 0.397 `[0.098, 1.199]` | 5 | 3 |
| 2003.77 | 2.10 `[1.25, 3.72]` | 0.243 `[0.089, 0.711]` | 9 | 1 |
| 2002.83 | 2.09 `[1.16, 3.91]` | 0.177 `[0.066, 0.564]` | 3 | 1 |
| 2001.90 | 2.37 `[1.52, 4.24]` | 0.156 `[0.065, 0.495]` | 10 | 2 |
| 2000.96 | 2.06 `[1.09, 3.89]` | 0.168 `[0.066, 0.522]` | 3 | 0 |
| 2000.02 | 2.01 `[1.13, 3.47]` | 0.257 `[0.117, 0.678]` | 5 | 0 |
| 1999.08 | 1.98 `[1.28, 3.44]` | 0.614 `[0.278, 1.173]` | 10 | 4 |
| 1998.15 | 2.19 `[1.23, 4.30]` | 1.412 `[0.438, 3.152]` | 9 | 4 |

- **Empirical time-varying ``\rho(t)``**: Reassortment drops 4–8× during the mild 2000–2001
  H3N2 season (`0.16–0.26/yr`, `0` events) and rebounds strongly in 2003–2005 (`0.40/yr`,
  Fujian/02 → California/04 transition).
- **Coupling test**: ``\hat{\alpha}_1 = +4.79 \pm 2.27``, penalized deviance ``2\Delta Q = 6.94``
  (nominal ``p = 8.4 \times 10^{-3}``). Because ``N_e(t)`` varies over a narrower ~1.5× band
  than ``\rho(t)`` on this 40-isolate multi-season sample, ``\alpha_1`` carries wide uncertainty
  and should be calibrated by parametric bootstrap and marginalized across multiple thinned
  posterior ARG draws for formal hypothesis testing.
