# ==============================================================================
# identifiability.jl
# Exact ForwardDiff Fisher Information Matrix (FIM) rank & conditioning audits,
# Louca-Pennell Congruent Epidemic Pair separation benchmarks (Theorem 1 & 2),
# and Zoonotic Co-Location host-state accuracy audits (Theorem 3).
# ==============================================================================

"""
    congruent_pair_audit(traj_A::TFGYC, traj_B::TFGYC, args::AbstractVector{ReassortmentARG})

Compare log-likelihood ratios `Δℓ = ℓ(traj_A) - ℓ(traj_B)` across an ensemble of ARGs
simulated under `traj_A` for three competing inference frameworks:
1. **Single-Tree SC** (marginal segment 1)
2. **Constant-Rate `CoalRe`** (exact profile MLE over `ρ_const > 0`)
3. **Prevalence-Coupled `ReassortSC`** (`PhyloARG.jl`)

On a strictly congruent epidemic pair (`build_congruent_pair`), both Single-Tree SC and
Constant-Rate `CoalRe` yield `|Δℓ| ≈ 0` identically, while `ReassortSC` cleanly separates
`traj_A` from `traj_B`.
"""
function congruent_pair_audit(
    traj_A::TFGYC{Float64},
    traj_B::TFGYC{Float64},
    args::AbstractVector{ReassortmentARG};
    nsub::Int = 4
)
    k = length(args)
    d_tree = Vector{Float64}(undef, k)
    d_coalre = Vector{Float64}(undef, k)
    d_reassort = Vector{Float64}(undef, k)
    nrecs = Vector{Int}(undef, k)

    for (i, arg) in enumerate(args)
        nrecs[i] = nreassortments(arg)
        d_tree[i] = single_tree_sc_logpdf(arg, traj_A; segment = 1, nsub = nsub) -
                    single_tree_sc_logpdf(arg, traj_B; segment = 1, nsub = nsub)
        d_coalre[i] = profile_constant_coalre_logpdf(arg, traj_A; nsub = nsub).loglik -
                      profile_constant_coalre_logpdf(arg, traj_B; nsub = nsub).loglik
        d_reassort[i] = reassort_sc_logpdf(arg, traj_A; nsub = nsub) -
                        reassort_sc_logpdf(arg, traj_B; nsub = nsub)
    end

    return (
        n_args = k,
        mean_nreassortments = mean(nrecs),
        single_tree_Δℓ = d_tree,
        coalre_Δℓ = d_coalre,
        reassort_sc_Δℓ = d_reassort,
        single_tree_max_abs = maximum(abs, d_tree),
        coalre_max_abs = maximum(abs, d_coalre),
        reassort_sc_mean_Δℓ = mean(d_reassort),
        reassort_sc_accuracy = mean(d_reassort .> 0.0)
    )
end

"""
    expected_fim(args::AbstractVector{ReassortmentARG}, loglik_fn, θ0::AbstractVector{Float64})

Compute the Monte Carlo **Expected Fisher Information Matrix** via exact `ForwardDiff`
score outer products and observed Hessians across an ensemble of ARGs generated at `θ0`:

- `I_score = (1/K) ∑_k (∇ℓ_k(θ0)) (∇ℓ_k(θ0))'` (always PSD, exact Bartlett identity check)
- `I_hess  = -(1/K) ∑_k ∇²ℓ_k(θ0)`
- `mean_score = (1/K) ∑_k ∇ℓ_k(θ0)` (should be ≈ 0 if the likelihood is an exact density!)

Returns eigenvalues, effective rank, condition number, and Cramér–Rao lower bounds (CRLB SDs).
"""
function expected_fim(
    args::AbstractVector{ReassortmentARG},
    loglik_fn::Function,
    θ0::AbstractVector{Float64};
    rank_tol::Float64 = 1e-8
)
    d = length(θ0)
    K = length(args)
    I_score = zeros(Float64, d, d)
    I_hess = zeros(Float64, d, d)
    mean_g = zeros(Float64, d)

    for arg in args
        f(θ) = loglik_fn(arg, θ)
        g = ForwardDiff.gradient(f, θ0)
        H = ForwardDiff.hessian(f, θ0)
        mean_g .+= g
        I_score .+= g * g'
        I_hess .-= H
    end
    mean_g ./= K
    I_score ./= K
    I_hess ./= K

    # Symmetrize for numerical eigen-decomposition
    I_sym = Symmetric(0.5 .* (I_score .+ I_score'))
    eigs = sort(eigvals(I_sym); rev = true)
    max_eig = max(eigs[1], 1e-30)
    eff_rank = count(λ -> λ > rank_tol * max_eig, eigs)
    cond_num = eigs[end] > 1e-15 ? (eigs[1] / eigs[end]) : Inf
    crlb_sd = if eigs[end] > 1e-12 * max_eig
        sqrt.(max.(0.0, diag(inv(Matrix(I_sym)))))
    else
        fill(Inf, d)
    end

    return (
        I_score = I_score,
        I_hess = I_hess,
        mean_score = mean_g,
        eigenvalues = eigs,
        effective_rank = eff_rank,
        condition_number = cond_num,
        crlb_sd = crlb_sd
    )
end

"""
    zoonotic_colocation_audit(arg::ReassortmentARG, traj::TFGYC{Float64}; reservoir_deme=1)

Evaluate how the physical co-location constraint at reassortment nodes sharpens ancestral
reservoir state inference in a multi-deme zoonotic epidemic (`ReassortSC` vs. uniform-ρ
`CoalRe` vs. Single-Tree SC).
"""
function zoonotic_colocation_audit(
    arg::ReassortmentARG,
    traj::TFGYC{Float64};
    reservoir_deme::Int = 1,
    nsub::Int = 4
)
    det_sc = reassort_sc_logpdf(arg, traj; nsub = nsub, return_details = true)
    det_unif = reassort_sc_logpdf(arg, traj; nsub = nsub, const_rho = 0.05, return_details = true)

    rec_nodes = [n for n in arg.nodes if n.kind == NODE_REASSORTMENT]
    if isempty(rec_nodes)
        return (
            n_reassortments = 0,
            true_reservoir_frac = NaN,
            mean_p_res_reassort_sc = NaN,
            mean_p_res_constant_coalre = NaN,
            brier_reassort_sc = NaN,
            brier_constant_coalre = NaN
        )
    end

    y_true = Float64[n.deme == reservoir_deme ? 1.0 : 0.0 for n in rec_nodes]
    p_sc = Float64[det_sc.node_posteriors[n.id][reservoir_deme] for n in rec_nodes]
    p_unif = Float64[det_unif.node_posteriors[n.id][reservoir_deme] for n in rec_nodes]

    return (
        n_reassortments = length(rec_nodes),
        true_reservoir_frac = mean(y_true),
        mean_p_res_reassort_sc = mean(p_sc),
        mean_p_res_constant_coalre = mean(p_unif),
        brier_reassort_sc = mean((p_sc .- y_true) .^ 2),
        brier_constant_coalre = mean((p_unif .- y_true) .^ 2)
    )
end
