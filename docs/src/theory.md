# Mathematical Formulation

## Explicit-``I_2`` Compartmental Co-Infection Dynamics

For a closed host population ``N = S + I_1 + I_2 + R``, singly-infected hosts ``I_1`` enter
the co-infected compartment ``I_2`` via superinfection at rate ``\sigma_{\mathrm{co}}\beta(t) I_1^2 / N``
(or directed ordered-pair propensity ``\sigma_{\mathrm{co}}\beta(t) I_1(I_1 - 1)/N`` in finite-population
Gillespie SSA) and resolve back to ``I_1`` via within-host competitive exclusion at rate ``\eta I_2``:

```math
\begin{aligned}
\frac{dS}{dt} &= -\frac{\beta(t) S I_1 + \beta_2(t) S I_2}{N}, \\
\frac{dI_1}{dt} &= \frac{\beta(t) S I_1 + \beta_2(t) S I_2}{N} - \frac{\sigma_{\mathrm{co}}\beta(t) I_1^2}{N} - \gamma I_1 + \eta I_2, \\
\frac{dI_2}{dt} &= \frac{\sigma_{\mathrm{co}}\beta(t) I_1^2}{N} - (\gamma_2 + \eta) I_2, \\
\frac{dR}{dt} &= \gamma I_1 + \gamma_2 I_2.
\end{aligned}
```

When ``\beta_2(t) = \beta(t)`` and ``\gamma_2 = \gamma``, total prevalence ``I(t) = I_1(t) + I_2(t)``
obeys the exact standard SIR equation independent of ``\sigma_{\mathrm{co}}`` and ``\eta``.

## Two Orthogonal Genomic Clocks

Under transmission-coupled free reassortment across ``s = |M| \ge 2`` un-coalesced segments,
a lineage in ``I_1`` splits into any specific unordered bipartition ``\{M_A, M_B\}`` at backward
rate ``2^{1 - s}\rho(t)``, where ``\rho(t) = \beta_2(t) S(t) I_2(t) / (N I_1(t))``. In the
fast-resolution adiabatic limit (``\eta \gg \gamma``, ``I_2 \ll I_1``):

```math
\lambda_{\mathrm{coal}}(t) \approx \frac{2\phi\,\beta_{\mathrm{eff}}(t)}{I(t)},
\qquad
\lambda_{\mathrm{rec}}(t; M) \approx \left(1 - 2^{1 - |M|}\right)\beta_{\mathrm{eff}}(t)\,\frac{\sigma_{\mathrm{co}}\beta(t)}{\gamma_2 + \eta}\,\frac{I(t)}{N}.
```

Because ``\lambda_{\mathrm{coal}} \propto 1/I(t)`` and ``\lambda_{\mathrm{rec}} \propto I(t)/N``,
prevalence-coupled `ReassortSC` breaks single-tree coalescent congruence classes, lifts minimum
Fisher information eigenvalues, and multiplies ancestral reservoir odds by ``\rho_{\mathcal{R}}/\rho_H``
at every multi-deme split.

## Multi-Deme Inference Modes

`PhyloARG.jl` provides four hierarchical multi-deme likelihood modes:

1. **Volz marginal ODE** (`reassort_sc_logpdf(arg, traj; survival_feedback = :none)`): Fast,
   `ForwardDiff`-differentiable marginal lineage propagation ``\dot{p}_i = B p_i`` with exact
   instantaneous co-location Bayes updates ``p_{\mathrm{rec},k} \propto p_{c,k}\rho_k`` at splits.
2. **Splitting-survival marginal ODE** (`survival_feedback = :splitting`, or legacy
   `include_survival_feedback = true`): Adds exact single-lineage between-event splitting-survival
   conditioning ``\dot{p}_{i,k}|_{\mathrm{split}} = -w_i p_{i,k}(\rho_k - p_i^\top \rho)`` while
   preserving ``\sum_k p_{i,k} = 1`` and `ForwardDiff` differentiability.
3. **Full product-closure survival ODE** (`survival_feedback = :full`): Additionally includes
   coalescent survival conditioning ``-p_{i,k}(b_{i,k} - p_i^\top b_i)`` where
   ``b_{i,k} = \sum_{j \ne i}(M p_j)_k`` and ``M_{kl} = (F_{kl} + F_{lk}) / (Y_k Y_l)``.
4. **Exact event-driven joint-state particle filter** (`reassort_sc_particle_logpdf(arg, traj)`):
   Sequential Monte Carlo over discrete multi-lineage deme vectors ``K \in \{1,\dots,m\}^{n_{\mathrm{act}}}``,
   using exact CTMC holding-time integration (zero Strang splitting error) and exact joint
   co-location ``K_a = K_b = K_c``. Supports both independent-migration (`occupancy_correction = false`)
   and interacting finite-population donor-sampling (`occupancy_correction = true`,
   ``q_i(K, K^{i \to k}) = G_{kl}/Y_l + (F_{kl}/Y_l)\max(0, 1 - c_k(K)/Y_k)``) generators,
   plus optional hard deme-capacity enforcement (`enforce_capacity = true`).

## Nucleotide Models, Two-Pass Branch Collapse, RJMCMC & PMMH

- **Reversible substitution models & ``+\Gamma``**: `GTR` precomputes the symmetric
  eigendecomposition ``\Pi^{1/2} Q \Pi^{-1/2} = U \Lambda U^\top`` for exact ``O(1)``
  transition matrices ``P(t) = \Pi^{-1/2} U e^{\Lambda t} U^\top \Pi^{1/2}``. `DiscreteGamma(α, ncat; method = :mean)`
  defaults to Yang (1994) exact conditional category means ``r_g = C[P(\alpha+1, \alpha b_g) - P(\alpha+1, \alpha b_{g-1})]``
  (with `:median` also available).
- **Two-pass fixed-edge branch-collapse contrast (`branch_collapse_supports`)**: Computes
  ``2\Delta\ell_{\mathrm{collapse}}(e) = 2(\ell(D \mid T, t_e) - \ell(D \mid T, t_e = 0))``
  for every internal edge simultaneously in ``O(C \cdot n \cdot P)`` time using prefix/suffix
  sibling products (exact on arbitrary multifurcations) and per-category log-scale tracking.
- **Exact Reversible-Jump ARG MCMC & Parallel Tempering**: `run_joint_arg_mcmc` and
  `run_tempered_arg_mcmc` combine node-height slides, global scaling (valid for heterochronous
  tips), elementary Add/Remove reassortment with explicit canonical-signature involution
  verification ``T(T(x, u)) = (x, u)`` (preventing multi-reassortment routing erasure), and
  matched Reassortment Loop Add/Remove operators with exact order-statistic Hastings ratios.
- **Stochastic Finite-Population PMMH (`sample_reassort_sc_pmmh`)**: Targets the
  stochastic-trajectory surrogate posterior ``p(\theta \mid \mathrm{ARG}) \propto p(\theta)\mathbb{E}_{E \sim p(E \mid \theta)}[p_{\mathrm{ReassortSC}}(\mathrm{ARG} \mid E)]``,
  recording un-clamped ``Y = I_1 + I_2`` and assigning zero likelihood (``-\infty``) to any
  trajectory going extinct during ``[0, \mathrm{arg\_height}(\mathrm{ARG})]`` while preserving
  the exact unbiased denominator ``M`` (`nparticles`).

## Non-Parametric Joint Coalescent–Recombination Skyline (`v0.3.0`)

Over backward height grid ``0 = g_1 < g_2 < \dots < g_{K+1}``, `skyline_sufficient_stats`
extracts exact per-bin coalescence counts ``c_k``, coalescent exposure ``A_k``, reassortment
counts ``r_k``, reassortment exposure ``B_k``, and bipartition constant ``C_{\mathrm{part}}``,
yielding the exact, strictly concave ``O(K)`` piecewise-constant log-likelihood:

```math
\ell(\log N_e, \log \rho \mid \mathrm{ARG}) = \sum_{k=1}^K \left( -c_k \log N_{e,k} - A_k e^{-\log N_{e,k}} + r_k \log \rho_k - B_k e^{\log \rho_k} \right) + C_{\mathrm{part}}.
```

- **Normalized GMRF Priors (`gmrf_logprior`, `bivariate_gmrf_logprior`)**: Exact proper
  anchored RW1, irregular-grid RW2 (with exact lower-triangular change-of-variables Jacobian
  ``-\log\Delta_1 - \sum_{k=1}^{K-2}(\log\Delta_{k+1} + \frac{1}{2}\log w_k)``), and
  correlated bivariate RW1 GMRFs (`r_corr ∈ (-1, 1)`), all `ForwardDiff`-differentiable in
  both trajectories and precision hyperparameters.
- **Prevalence-Coupling Test (`fit_coupled_skyline`)**: Fits
  ``\log \rho_k = \alpha_0 + \alpha_1 \log N_{e,k}`` via multi-start MAP optimization against
  the nested constant-rate null ``\alpha_1 = 0``, reporting the non-negative common-objective
  penalized deviance ``2(\max Q_1 - \max Q_0)`` alongside nominal ``\chi_1^2`` reference
  p-values.

## Continuous-Genome Homologous Recombination & MCMC Upgrades (`v0.3.0`)

- **Continuous-Genome Structured Coalescent (`tree_sequence_sc_logpdf`)**: Evaluates exact
  marked recombination intensity ``\lambda_i(h, x) = \mathbf{1}_{\{x \in D_i\}} r_0(x) \sum_k p_{i,k}(h)\rho_k(h)``
  under hotspot maps `RecombinationMap` in either `:full_span` (Hudson coalescent with
  recombination, preserving trapped non-ancestral gaps) or `:ancestral` mode, matched to the
  exact backward simulator `simulate_tree_sequence_arg` (with stochastic completion or
  explicit right-censoring via `censor_at_horizon = true`, zero artificial horizon atom).
- **Exact Site Ownership (`tree_sequence_sequence_loglik`)**: Maps left-endpoint site
  coordinates ``x_j = (j-1) L_{\mathrm{seq}} / L_{\mathrm{aln}}`` into half-open breakpoint
  intervals ``[b_l, b_r)`` via ``c_{\mathrm{lo}} = \lceil b_l L_{\mathrm{aln}} / L_{\mathrm{seq}} \rceil + 1``,
  ``c_{\mathrm{hi}} = \lceil b_r L_{\mathrm{aln}} / L_{\mathrm{seq}} \rceil``, ensuring every
  alignment column is scored exactly once with zero boundary double-counting.
- **Joint ARG MCMC Upgrades**:
  - **Backbone Wide-Exchange**: Equal-mask height-compatible subtree swaps with exact
    Hastings ratio ``\log |E_{\mathrm{swap}}(\mathcal{G})| - \log |E_{\mathrm{swap}}(\mathcal{G}')|``.
  - **HMC-within-Gibbs (`θ_sampler = :hmc`)**: Exact `ForwardDiff` leapfrog Hamiltonian updates
    for epidemic parameters ``\theta`` (with explicit rejection of incompatible stochastic PF
    combinations and separate conditional MH updates for ``\log \mu`` when `fix_μ = false`).
  - **Canonical-Order `UCLNClock`**: Fixed-dimension per-segment branch log-multipliers
    ``z_{s,b} \sim \mathcal{N}(-\sigma^2/2, \sigma^2)`` (exact ``\mathbb{E}[e^{z}] = 1``)
    mapped via the strict total order of each branch's complete sorted descendant-tip set.
  - **Tip-Date Uncertainty & Pseudo-Marginal PF**: Exact uniform tip-height sampling under a
    fixed reference calendar anchor `max_sample_time`, plus Andrieu–Roberts pseudo-marginal
    multi-deme ARG MCMC (`use_particle_filter = true`) retaining the likelihood-unbiased PF
    estimate across ARG and parameter blocks.

