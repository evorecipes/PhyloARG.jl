# ==============================================================================
# sequences.jl
# Fast pure-Julia nucleotide alignment I/O (FASTA), site-pattern compression,
# JC69 / HKY85 / GTR + Discrete-Gamma (+Γ) Felsenstein pruning likelihood,
# exact two-pass O(C * n * P) fixed-edge branch-collapse likelihood contrasts,
# and multi-segment ARG sequence simulation.
# ==============================================================================

"""
    Alignment

Compact nucleotide alignment storing IUPAC 4-bit ambiguity masks (`A=1, C=2, G=4, T=8,
N/-=15`) in a `ntaxa × nsites` `Matrix{UInt8}` for fast vectorized Felsenstein pruning
and four-gamete recombination scanning.
"""
struct Alignment
    names::Vector{String}
    seqs::Matrix{UInt8}   # ntaxa × nsites
end

ntaxa(aln::Alignment) = size(aln.seqs, 1)
nsites(aln::Alignment) = size(aln.seqs, 2)

@inline function _char_to_iupac(c::Char)::UInt8
    cu = uppercase(c)
    cu == 'A' && return 0x01
    cu == 'C' && return 0x02
    cu == 'G' && return 0x04
    (cu == 'T' || cu == 'U') && return 0x08
    cu == 'R' && return 0x05 # A|G
    cu == 'Y' && return 0x0a # C|T
    cu == 'S' && return 0x06 # C|G
    cu == 'W' && return 0x09 # A|T
    cu == 'K' && return 0x0c # G|T
    cu == 'M' && return 0x03 # A|C
    cu == 'B' && return 0x0e # C|G|T
    cu == 'D' && return 0x0d # A|G|T
    cu == 'H' && return 0x0b # A|C|T
    cu == 'V' && return 0x07 # A|C|G
    return 0x0f            # N, -, ?, ambiguous
end

"""
    read_fasta(path::AbstractString) -> Alignment

Fast pure-Julia FASTA reader supporting multiline nucleotide sequences and full IUPAC codes.
"""
function read_fasta(path::AbstractString)::Alignment
    names = String[]
    raw_seqs = Vector{UInt8}[]
    cur = UInt8[]
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            isempty(s) && continue
            if startswith(s, '>')
                if !isempty(names)
                    push!(raw_seqs, cur)
                end
                push!(names, String(strip(s[2:end])))
                cur = UInt8[]
            else
                for ch in s
                    isspace(ch) && continue
                    push!(cur, _char_to_iupac(ch))
                end
            end
        end
    end
    if !isempty(names)
        push!(raw_seqs, cur)
    end
    nt = length(names)
    nt > 0 || error("Empty FASTA file: $path")
    L = length(raw_seqs[1])
    mat = Matrix{UInt8}(undef, nt, L)
    for i in 1:nt
        length(raw_seqs[i]) == L || error("Sequence $i ($(names[i])) length $(length(raw_seqs[i])) != $L")
        @inbounds for j in 1:L
            mat[i, j] = raw_seqs[i][j]
        end
    end
    return Alignment(names, mat)
end

"""
    SitePatterns

Compressed unique site patterns (`ntaxa × npatterns`) and integer pattern weights for
10–50× faster Felsenstein pruning on viral nucleotide alignments.
"""
struct SitePatterns
    names::Vector{String}
    patterns::Matrix{UInt8}  # ntaxa × npatterns
    weights::Vector{Int}
    nsites::Int
end

"""
    compress_patterns(aln::Alignment; cols=1:nsites(aln)) -> SitePatterns

Compress columns `cols` of `aln` into unique site patterns with integer occurrence weights.
"""
function compress_patterns(aln::Alignment; cols::AbstractUnitRange{Int} = 1:nsites(aln))::SitePatterns
    nt = ntaxa(aln)
    pat_map = Dict{Vector{UInt8}, Int}()
    pats = Vector{UInt8}[]
    wts = Int[]
    for j in cols
        col = Vector{UInt8}(undef, nt)
        @inbounds for i in 1:nt
            col[i] = aln.seqs[i, j]
        end
        idx = get(pat_map, col, 0)
        if idx == 0
            push!(pats, col)
            push!(wts, 1)
            pat_map[col] = length(pats)
        else
            wts[idx] += 1
        end
    end
    np = length(pats)
    pmat = Matrix{UInt8}(undef, nt, np)
    for p in 1:np
        @inbounds for i in 1:nt
            pmat[i, p] = pats[p][i]
        end
    end
    return SitePatterns(copy(aln.names), pmat, wts, length(cols))
end

# ==============================================================================
# Reversible Nucleotide Substitution Models (JC69, HKY85, GTR) + DiscreteGamma
# ==============================================================================

"""
    AbstractSubstitutionModel

Abstract supertype for continuous-time reversible 4-state nucleotide substitution models
(normalized to mean expected substitution rate `1.0` per branch-length unit).
"""
abstract type AbstractSubstitutionModel end

"""
    HKY85 <: AbstractSubstitutionModel

Hasegawa–Kishino–Yano (1985) nucleotide substitution model (`JC69` when `κ = 1.0` and
`π = (0.25, 0.25, 0.25, 0.25)`), normalized to mean substitution rate `1.0` per branch-length unit.
"""
struct HKY85 <: AbstractSubstitutionModel
    κ::Float64
    π::NTuple{4, Float64} # (πA, πC, πG, πT)
end

HKY85(; κ::Real = 2.0, π::NTuple{4, <:Real} = (0.25, 0.25, 0.25, 0.25)) =
    HKY85(Float64(κ), Float64.(π) ./ sum(π))

"""
    JC69() -> HKY85

Jukes–Cantor (1969) equal-rates nucleotide substitution model.
"""
JC69() = HKY85(1.0, (0.25, 0.25, 0.25, 0.25))

"""
    GTR <: AbstractSubstitutionModel

General Time Reversible (Tavaré 1986) 4-state nucleotide substitution model parameterized
by 6 positive symmetric exchangeabilities `(r_AC, r_AG, r_AT, r_CG, r_CT, r_GT)` and
stationary frequencies `π = (πA, πC, πG, πT)`. Stores the precomputed symmetric
eigendecomposition `Π^{1/2} Q Π^{-1/2} = U Λ Uᵀ` for exact, strictly reversible `O(1)`
transition matrices `P(t) = Π^{-1/2} U exp(Λ t) Uᵀ Π^{1/2}`.
"""
struct GTR <: AbstractSubstitutionModel
    rates::NTuple{6, Float64} # (AC, AG, AT, CG, CT, GT)
    π::NTuple{4, Float64}     # (πA, πC, πG, πT)
    evals::Vector{Float64}    # eigenvalues of normalized Q (≤ 0)
    V::Matrix{Float64}        # Π^{-1/2} * U
    Vinv::Matrix{Float64}     # Uᵀ * Π^{1/2}
end

function GTR(;
    rates::NTuple{6, <:Real} = (1.0, 2.0, 1.0, 1.0, 2.0, 1.0),
    π::NTuple{4, <:Real} = (0.25, 0.25, 0.25, 0.25)
)
    rv = Float64.(rates)
    all(>(0.0), rv) || throw(ArgumentError("All GTR exchangeability rates must be > 0"))
    π_raw = Float64.(π)
    all(>(0.0), π_raw) || throw(ArgumentError("All stationary frequencies π must be > 0"))
    πv = π_raw ./ sum(π_raw)
    rAC, rAG, rAT, rCG, rCT, rGT = rv
    Rmat = [
        0.0  rAC  rAG  rAT;
        rAC  0.0  rCG  rCT;
        rAG  rCG  0.0  rGT;
        rAT  rCT  rGT  0.0
    ]
    Q = zeros(Float64, 4, 4)
    for i in 1:4
        rs = 0.0
        for j in 1:4
            i == j && continue
            Q[i, j] = Rmat[i, j] * πv[j]
            rs += Q[i, j]
        end
        Q[i, i] = -rs
    end
    # Normalize to mean substitution rate 1.0: -∑_i π_i Q_ii = 1
    mean_rate = -sum(πv[i] * Q[i, i] for i in 1:4)
    Q ./= mean_rate

    # Symmetrize via S = Π^{1/2} Q Π^{-1/2}
    s_pi = sqrt.(collect(πv))
    inv_s_pi = 1.0 ./ s_pi
    S = zeros(Float64, 4, 4)
    for i in 1:4, j in 1:4
        S[i, j] = s_pi[i] * Q[i, j] * inv_s_pi[j]
    end
    F_eig = eigen(Symmetric(0.5 .* (S .+ S')))
    evals = min.(0.0, F_eig.values)
    U = F_eig.vectors
    V = Diagonal(inv_s_pi) * U
    Vinv = U' * Diagonal(s_pi)
    return GTR(rv, Tuple(πv), evals, V, Vinv)
end

"""
    DiscreteGamma(α, ncat = 4; method = :mean)

Yang (1994) discrete-Gamma among-site rate heterogeneity (`+Γ_C`) with shape `α > 0`
and `ncat` equal-probability rate categories normalized to exact mean `1.0`.

- `method = :mean` (default): Yang (1994) exact conditional category means
  `r_g = C * [P(α + 1, α b_g) - P(α + 1, α b_{g-1})]` computed from exact regularized
  lower incomplete Gamma differences (already averaging to `1.0` by telescoping).
- `method = :median`: normalized category median quantiles `x_g = F^{-1}((2g - 1) / (2C))`.
"""
struct DiscreteGamma
    α::Float64
    ncat::Int
    rates::Vector{Float64}
    weights::Vector{Float64}
end

function DiscreteGamma(α::Real, ncat::Int = 4; method::Symbol = :mean)
    αf = Float64(α)
    (isfinite(αf) && αf > 0.0) || throw(ArgumentError("Gamma shape α must be finite and > 0"))
    ncat >= 1 || throw(ArgumentError("ncat must be >= 1"))
    if ncat == 1
        return DiscreteGamma(αf, 1, [1.0], [1.0])
    end
    d = Gamma(αf, 1.0 / αf) # mean 1.0, variance 1/α
    rates = if method === :mean
        # Exact Yang (1994) category conditional means via cdf(Gamma(α + 1, 1/α), b_g)
        d_plus = Gamma(αf + 1.0, 1.0 / αf)
        b = Float64[quantile(d, g / ncat) for g in 1:(ncat - 1)]
        cdfs = Float64[0.0; [cdf(d_plus, bg) for bg in b]; 1.0]
        raw = Float64[ncat * max(0.0, cdfs[g + 1] - cdfs[g]) for g in 1:ncat]
        s = sum(raw)
        (isfinite(s) && s > 0.0) || error("DiscreteGamma category means underflowed for α = $αf")
        raw .* (ncat / s)
    elseif method === :median
        raw = Float64[quantile(d, (2 * k - 1) / (2 * ncat)) for k in 1:ncat]
        s = sum(raw)
        (isfinite(s) && s > 0.0) || error("DiscreteGamma median quantiles underflowed for α = $αf; use method = :mean")
        raw .* (ncat / s)
    else
        throw(ArgumentError("DiscreteGamma method must be :mean or :median"))
    end
    all(isfinite, rates) || error("Non-finite DiscreteGamma rates for α = $αf")
    return DiscreteGamma(αf, ncat, rates, fill(1.0 / ncat, ncat))
end

# Closed-form analytic HKY85 transition probability matrix P(t) (branch length in expected subs/site)
"""
    hky85_transition_matrix(m::HKY85, t::Float64) -> Matrix{Float64}

Closed-form transition probability matrix `P(t) = exp(Q t)` for [`HKY85`](@ref).
"""
function hky85_transition_matrix(m::HKY85, t::Float64)::Matrix{Float64}
    πA, πC, πG, πT = m.π
    πR = πA + πG
    πY = πC + πT
    norm_f = 2.0 * (m.κ * (πA * πG + πC * πT) + πR * πY)
    u = max(0.0, t) / norm_f

    e_tv = exp(-u)
    e_R = exp(-u * (πY + m.κ * πR))
    e_Y = exp(-u * (πR + m.κ * πY))

    P = Matrix{Float64}(undef, 4, 4)
    πv = (πA, πC, πG, πT)
    is_pur = (true, false, true, false)
    for i in 1:4, j in 1:4
        πj = πv[j]
        if i == j
            if is_pur[i]
                P[i, j] = πj + πj * (πY / πR) * e_tv + ((πR - πj) / πR) * e_R
            else
                P[i, j] = πj + πj * (πR / πY) * e_tv + ((πY - πj) / πY) * e_Y
            end
        elseif is_pur[i] == is_pur[j]
            if is_pur[i]
                P[i, j] = πj + πj * (πY / πR) * e_tv - (πj / πR) * e_R
            else
                P[i, j] = πj + πj * (πR / πY) * e_tv - (πj / πY) * e_Y
            end
        else
            P[i, j] = πj * (1.0 - e_tv)
        end
    end
    return P
end

"""
    transition_matrix(m::AbstractSubstitutionModel, t::Float64) -> Matrix{Float64}

Compute the exact 4×4 nucleotide transition probability matrix `P(t) = exp(Q t)` for any
[`AbstractSubstitutionModel`](@ref) (`HKY85`, `JC69`, or `GTR`).
"""
transition_matrix(m::HKY85, t::Float64)::Matrix{Float64} = hky85_transition_matrix(m, t)

function transition_matrix(m::GTR, t::Float64)::Matrix{Float64}
    tf = max(0.0, t)
    tf == 0.0 && return Matrix{Float64}(I, 4, 4)
    d = exp.(m.evals .* tf)
    P = m.V * Diagonal(d) * m.Vinv
    @inbounds for i in 1:4
        s = 0.0
        for j in 1:4
            P[i, j] = max(0.0, P[i, j])
            s += P[i, j]
        end
        if s > 0.0
            inv_s = 1.0 / s
            for j in 1:4
                P[i, j] *= inv_s
            end
        end
    end
    return P
end

# Internal single-category Felsenstein log-likelihoods per pattern (returns log P(D_p | tree, r*μ))
function _tree_pattern_logliks_single(
    tree::MarginalTimeTree,
    sp::SitePatterns,
    rate_scale::Float64,
    model::AbstractSubstitutionModel,
    perm::Vector{Int},
    children::Vector{Vector{Tuple{Int, Float64}}},
    postorder::Vector{Int},
    r::Int
)::Vector{Float64}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    np = size(sp.patterns, 2)
    L = Array{Float64, 3}(undef, 4, np, ntot)
    log_scales = zeros(Float64, np)

    @inbounds for u in postorder
        if u <= nt
            row = perm[u]
            for p in 1:np
                mask = sp.patterns[row, p]
                L[1, p, u] = (mask & 0x01) != 0x00 ? 1.0 : 0.0
                L[2, p, u] = (mask & 0x02) != 0x00 ? 1.0 : 0.0
                L[3, p, u] = (mask & 0x04) != 0x00 ? 1.0 : 0.0
                L[4, p, u] = (mask & 0x08) != 0x00 ? 1.0 : 0.0
            end
        else
            ch = children[u]
            for p in 1:np, a in 1:4
                L[a, p, u] = 1.0
            end
            for (c, bl) in ch
                P = transition_matrix(model, rate_scale * bl)
                for p in 1:np
                    lc1, lc2, lc3, lc4 = L[1, p, c], L[2, p, c], L[3, p, c], L[4, p, c]
                    for a in 1:4
                        L[a, p, u] *= P[a, 1] * lc1 + P[a, 2] * lc2 + P[a, 3] * lc3 + P[a, 4] * lc4
                    end
                end
            end
            for p in 1:np
                mx = max(L[1, p, u], L[2, p, u], L[3, p, u], L[4, p, u])
                if mx > 0.0 && mx < 1e-60
                    inv_mx = 1.0 / mx
                    L[1, p, u] *= inv_mx; L[2, p, u] *= inv_mx
                    L[3, p, u] *= inv_mx; L[4, p, u] *= inv_mx
                    log_scales[p] += log(mx)
                end
            end
        end
    end

    π1, π2, π3, π4 = model.π
    out = Vector{Float64}(undef, np)
    @inbounds for p in 1:np
        prob = π1 * L[1, p, r] + π2 * L[2, p, r] + π3 * L[3, p, r] + π4 * L[4, p, r]
        out[p] = prob <= 0.0 ? -Inf : (log(prob) + log_scales[p])
    end
    return out
end

"""
    UCLNClock

Uncorrelated Lognormal (UCLN) relaxed molecular clock model (Drummond et al. 2006) with
mean substitution rate `mean_rate > 0` and log-rate standard deviation `sd_log >= 0`.
Per-branch log-rate multipliers `z_e` follow `z_e ~ Normal(-0.5 * sd_log^2, sd_log^2)`
so that `E[exp(z_e)] == 1.0` identically.
"""
struct UCLNClock
    mean_rate::Float64
    sd_log::Float64
    function UCLNClock(mean_rate::Real, sd_log::Real = 0.25)
        mr = Float64(mean_rate)
        sd = Float64(sd_log)
        (isfinite(mr) && mr > 0.0) || throw(ArgumentError("mean_rate must be finite and > 0"))
        (isfinite(sd) && sd >= 0.0) || throw(ArgumentError("sd_log must be finite and >= 0"))
        return new(mr, sd)
    end
end

"""
    ucln_logprior(log_multipliers::AbstractVector{<:Real}, clock::UCLNClock) -> Float64

Exact mean-preserving Gaussian log-prior on branch log-rate multipliers `z_e`, where
`z_e ~ Normal(-0.5 * σ^2, σ^2)` so `E[exp(z_e)] == 1.0`.
"""
function ucln_logprior(log_multipliers::AbstractVector{<:Real}, clock::UCLNClock)::Float64
    σ = clock.sd_log
    σ == 0.0 && return all(==(0.0), log_multipliers) ? 0.0 : -Inf
    μ_z = -0.5 * σ * σ
    inv_2v = 0.5 / (σ * σ)
    c_norm = -0.5 * log(2.0 * π) - log(σ)
    lp = 0.0
    @inbounds for z in log_multipliers
        d = Float64(z) - μ_z
        lp += c_norm - inv_2v * d * d
    end
    return lp
end

# Canonical total-order branch ordering of a MarginalTimeTree using each child's complete
# sorted descendant-tip label tuple (strictly unique across all edges on any rooted tree
# without unary vertices, eliminating height-rounding ties and storage-order dependence).
function _canonical_tree_branch_order(tree::MarginalTimeTree)::Vector{Int}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    children = [Int[] for _ in 1:ntot]
    for e in 1:size(tree.edge, 1)
        push!(children[tree.edge[e, 1]], tree.edge[e, 2])
    end
    desc_tips = [String[] for _ in 1:ntot]
    for u in 1:nt
        desc_tips[u] = String[tree.tip_labels[u]]
    end
    r = root_node(tree)
    st = Tuple{Int, Bool}[(r, false)]
    while !isempty(st)
        u, vis = pop!(st)
        if vis
            if u > nt
                acc = String[]
                for c in children[u]
                    append!(acc, desc_tips[c])
                end
                sort!(acc)
                desc_tips[u] = acc
            end
        else
            push!(st, (u, true))
            for c in children[u]; push!(st, (c, false)); end
        end
    end
    ne = size(tree.edge, 1)
    keys_e = [(length(desc_tips[tree.edge[e, 2]]),
               join(desc_tips[tree.edge[e, 2]], '\0'),
               tree.node_heights[tree.edge[e, 2]],
               tree.node_heights[tree.edge[e, 1]])
              for e in 1:ne]
    return sortperm(keys_e)
end

"""
    tree_sequence_loglik(tree::MarginalTimeTree, sp::SitePatterns, μ::Real; model=HKY85(), gamma=nothing, branch_rates=nothing) -> Float64

Exact Felsenstein pruning log-likelihood `log p(D | tree, μ, model, gamma)` using site-pattern
compression and log-scaling underflow protection. Supports [`JC69`](@ref), [`HKY85`](@ref),
[`GTR`](@ref), optional [`DiscreteGamma`](@ref) among-site rate heterogeneity, and optional
per-branch rate multipliers `branch_rates` (matching `size(tree.edge, 1)` for [`UCLNClock`](@ref)).
"""
function tree_sequence_loglik(
    tree::MarginalTimeTree,
    sp::SitePatterns,
    μ::Real;
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    branch_rates::Union{Nothing, AbstractVector{<:Real}} = nothing,
    tip_perm::Union{Nothing, Vector{Int}} = nothing
)::Float64
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    np = size(sp.patterns, 2)
    μf = Float64(μ)
    μf > 0.0 || return -Inf
    ne = size(tree.edge, 1)
    if branch_rates !== nothing
        length(branch_rates) == ne ||
            throw(DimensionMismatch("branch_rates length ($(length(branch_rates))) != nedges ($ne)"))
        all(r -> isfinite(r) && r > 0.0, branch_rates) || return -Inf
    end

    perm = if tip_perm !== nothing
        tip_perm
    else
        name_to_row = Dict(sp.names[i] => i for i in 1:length(sp.names))
        Int[name_to_row[tree.tip_labels[u]] for u in 1:nt]
    end

    children = [Tuple{Int, Float64}[] for _ in 1:ntot]
    for e in 1:ne
        bl_eff = branch_rates === nothing ? tree.edge_length[e] : tree.edge_length[e] * Float64(branch_rates[e])
        push!(children[tree.edge[e, 1]], (tree.edge[e, 2], bl_eff))
    end
    r = root_node(tree)
    postorder = Int[]
    sizehint!(postorder, ntot)
    stack = Tuple{Int, Bool}[(r, false)]
    while !isempty(stack)
        u, visited = pop!(stack)
        if visited
            push!(postorder, u)
        else
            push!(stack, (u, true))
            for (c, _) in children[u]
                push!(stack, (c, false))
            end
        end
    end

    if gamma === nothing || gamma.ncat == 1
        pat_lls = _tree_pattern_logliks_single(tree, sp, μf, model, perm, children, postorder, r)
        ll = 0.0
        @inbounds for p in 1:np
            isfinite(pat_lls[p]) || return -Inf
            ll += sp.weights[p] * pat_lls[p]
        end
        return ll
    else
        nc = gamma.ncat
        cat_lls = Vector{Vector{Float64}}(undef, nc)
        for g in 1:nc
            cat_lls[g] = _tree_pattern_logliks_single(tree, sp, μf * gamma.rates[g], model, perm, children, postorder, r)
        end
        ll = 0.0
        @inbounds for p in 1:np
            mx = -Inf
            for g in 1:nc
                v = cat_lls[g][p] + log(gamma.weights[g])
                v > mx && (mx = v)
            end
            isfinite(mx) || return -Inf
            s = 0.0
            for g in 1:nc
                s += exp(cat_lls[g][p] + log(gamma.weights[g]) - mx)
            end
            ll += sp.weights[p] * (mx + log(s))
        end
        return ll
    end
end

# Exact single-category two-pass full-vs-zero log-likelihoods for every non-root internal node `c`.
# Tracks exact log scaling constants `ls_down`, `ls_msg`, `ls_up`, `ls_out` so multi-category
# DiscreteGamma mixtures combine via exact logsumexp with zero approximation error!
function _two_pass_collapse_category(
    nt::Int,
    ntot::Int,
    np::Int,
    r::Int,
    perm::Vector{Int},
    children::Vector{Vector{Tuple{Int, Float64}}},
    edge_len_to_node::Vector{Float64},
    preorder::Vector{Int},
    postorder::Vector{Int},
    sp::SitePatterns,
    rate_scale::Float64,
    model::AbstractSubstitutionModel
)
    P_edge = Vector{Matrix{Float64}}(undef, ntot)
    for u in 1:ntot
        u == r && continue
        P_edge[u] = transition_matrix(model, rate_scale * edge_len_to_node[u])
    end

    L_down = Array{Float64, 3}(undef, 4, np, ntot)
    M_msg = Array{Float64, 3}(undef, 4, np, ntot)
    ls_down = zeros(Float64, np, ntot)
    ls_msg = zeros(Float64, np, ntot)

    @inbounds for u in postorder
        if u <= nt
            row = perm[u]
            for p in 1:np
                mask = sp.patterns[row, p]
                L_down[1, p, u] = (mask & 0x01) != 0x00 ? 1.0 : 0.0
                L_down[2, p, u] = (mask & 0x02) != 0x00 ? 1.0 : 0.0
                L_down[3, p, u] = (mask & 0x04) != 0x00 ? 1.0 : 0.0
                L_down[4, p, u] = (mask & 0x08) != 0x00 ? 1.0 : 0.0
            end
        else
            for p in 1:np, a in 1:4
                L_down[a, p, u] = 1.0
            end
            for (c, _) in children[u]
                for p in 1:np
                    ls_down[p, u] += ls_msg[p, c]
                    for a in 1:4
                        L_down[a, p, u] *= M_msg[a, p, c]
                    end
                end
            end
            for p in 1:np
                mx = max(L_down[1, p, u], L_down[2, p, u], L_down[3, p, u], L_down[4, p, u])
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    L_down[1, p, u] *= inv_mx; L_down[2, p, u] *= inv_mx
                    L_down[3, p, u] *= inv_mx; L_down[4, p, u] *= inv_mx
                    ls_down[p, u] += log(mx)
                end
            end
        end

        if u != r
            P = P_edge[u]
            for p in 1:np
                d1, d2, d3, d4 = L_down[1, p, u], L_down[2, p, u], L_down[3, p, u], L_down[4, p, u]
                m1 = P[1, 1] * d1 + P[1, 2] * d2 + P[1, 3] * d3 + P[1, 4] * d4
                m2 = P[2, 1] * d1 + P[2, 2] * d2 + P[2, 3] * d3 + P[2, 4] * d4
                m3 = P[3, 1] * d1 + P[3, 2] * d2 + P[3, 3] * d3 + P[3, 4] * d4
                m4 = P[4, 1] * d1 + P[4, 2] * d2 + P[4, 3] * d3 + P[4, 4] * d4
                mx = max(m1, m2, m3, m4)
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    M_msg[1, p, u] = m1 * inv_mx; M_msg[2, p, u] = m2 * inv_mx
                    M_msg[3, p, u] = m3 * inv_mx; M_msg[4, p, u] = m4 * inv_mx
                    ls_msg[p, u] = ls_down[p, u] + log(mx)
                else
                    M_msg[1, p, u] = 0.0; M_msg[2, p, u] = 0.0
                    M_msg[3, p, u] = 0.0; M_msg[4, p, u] = 0.0
                    ls_msg[p, u] = -Inf
                end
            end
        end
    end

    L_up = Array{Float64, 3}(undef, 4, np, ntot)
    ls_up = zeros(Float64, np, ntot)
    for p in 1:np, a in 1:4
        L_up[a, p, r] = 1.0
    end

    π1, π2, π3, π4 = model.π
    ll_full = Dict{Int, Vector{Float64}}()
    ll_zero = Dict{Int, Vector{Float64}}()
    L_out_buf = Matrix{Float64}(undef, 4, np)
    ls_out_buf = Vector{Float64}(undef, np)

    @inbounds for u in preorder
        ch = children[u]
        nc_u = length(ch)
        nc_u == 0 && continue
        # O(deg(u)) prefix/suffix sibling products (strictly O(C * n * P) even on multifurcations!)
        pref = Array{Float64, 3}(undef, 4, np, nc_u)
        suff = Array{Float64, 3}(undef, 4, np, nc_u)
        ls_pref = zeros(Float64, np, nc_u)
        ls_suff = zeros(Float64, np, nc_u)
        for p in 1:np, a in 1:4
            pref[a, p, 1] = 1.0
            suff[a, p, nc_u] = 1.0
        end
        for idx in 2:nc_u
            s_prev = ch[idx - 1][1]
            for p in 1:np
                ls_p = ls_pref[p, idx - 1] + ls_msg[p, s_prev]
                mx = 0.0
                for a in 1:4
                    v = pref[a, p, idx - 1] * M_msg[a, p, s_prev]
                    pref[a, p, idx] = v
                    v > mx && (mx = v)
                end
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    for a in 1:4; pref[a, p, idx] *= inv_mx; end
                    ls_pref[p, idx] = ls_p + log(mx)
                else
                    ls_pref[p, idx] = -Inf
                end
            end
        end
        for idx in (nc_u - 1):-1:1
            s_next = ch[idx + 1][1]
            for p in 1:np
                ls_s = ls_suff[p, idx + 1] + ls_msg[p, s_next]
                mx = 0.0
                for a in 1:4
                    v = suff[a, p, idx + 1] * M_msg[a, p, s_next]
                    suff[a, p, idx] = v
                    v > mx && (mx = v)
                end
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    for a in 1:4; suff[a, p, idx] *= inv_mx; end
                    ls_suff[p, idx] = ls_s + log(mx)
                else
                    ls_suff[p, idx] = -Inf
                end
            end
        end

        for (idx_c, (c, _)) in enumerate(ch)
            for p in 1:np
                ls_o = ls_up[p, u] + ls_pref[p, idx_c] + ls_suff[p, idx_c]
                mx = 0.0
                for a in 1:4
                    val = L_up[a, p, u] * pref[a, p, idx_c] * suff[a, p, idx_c]
                    L_out_buf[a, p] = val
                    val > mx && (mx = val)
                end
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    L_out_buf[1, p] *= inv_mx; L_out_buf[2, p] *= inv_mx
                    L_out_buf[3, p] *= inv_mx; L_out_buf[4, p] *= inv_mx
                    ls_out_buf[p] = ls_o + log(mx)
                else
                    L_out_buf[1, p] = 0.0; L_out_buf[2, p] = 0.0
                    L_out_buf[3, p] = 0.0; L_out_buf[4, p] = 0.0
                    ls_out_buf[p] = -Inf
                end
            end

            P = P_edge[c]
            if c > nt
                lf_vec = Vector{Float64}(undef, np)
                lz_vec = Vector{Float64}(undef, np)
                for p in 1:np
                    o1, o2, o3, o4 = L_out_buf[1, p], L_out_buf[2, p], L_out_buf[3, p], L_out_buf[4, p]
                    d1, d2, d3, d4 = L_down[1, p, c], L_down[2, p, c], L_down[3, p, c], L_down[4, p, c]
                    pd1 = P[1, 1] * d1 + P[1, 2] * d2 + P[1, 3] * d3 + P[1, 4] * d4
                    pd2 = P[2, 1] * d1 + P[2, 2] * d2 + P[2, 3] * d3 + P[2, 4] * d4
                    pd3 = P[3, 1] * d1 + P[3, 2] * d2 + P[3, 3] * d3 + P[3, 4] * d4
                    pd4 = P[4, 1] * d1 + P[4, 2] * d2 + P[4, 3] * d3 + P[4, 4] * d4
                    lik_f = π1 * o1 * pd1 + π2 * o2 * pd2 + π3 * o3 * pd3 + π4 * o4 * pd4
                    lik_z = π1 * o1 * d1 + π2 * o2 * d2 + π3 * o3 * d3 + π4 * o4 * d4
                    ls_tot = ls_out_buf[p] + ls_down[p, c]
                    lf_vec[p] = lik_f > 0.0 ? (log(lik_f) + ls_tot) : -Inf
                    lz_vec[p] = lik_z > 0.0 ? (log(lik_z) + ls_tot) : -Inf
                end
                ll_full[c] = lf_vec
                ll_zero[c] = lz_vec

                # Propagate L_up[b, p, c] = sum_a P[b, a] * L_out[a, p, c] (exact by reversibility!)
                for p in 1:np
                    o1, o2, o3, o4 = L_out_buf[1, p], L_out_buf[2, p], L_out_buf[3, p], L_out_buf[4, p]
                    u1 = P[1, 1] * o1 + P[1, 2] * o2 + P[1, 3] * o3 + P[1, 4] * o4
                    u2 = P[2, 1] * o1 + P[2, 2] * o2 + P[2, 3] * o3 + P[2, 4] * o4
                    u3 = P[3, 1] * o1 + P[3, 2] * o2 + P[3, 3] * o3 + P[3, 4] * o4
                    u4 = P[4, 1] * o1 + P[4, 2] * o2 + P[4, 3] * o3 + P[4, 4] * o4
                    mx = max(u1, u2, u3, u4)
                    if mx > 0.0
                        inv_mx = 1.0 / mx
                        L_up[1, p, c] = u1 * inv_mx; L_up[2, p, c] = u2 * inv_mx
                        L_up[3, p, c] = u3 * inv_mx; L_up[4, p, c] = u4 * inv_mx
                        ls_up[p, c] = ls_out_buf[p] + log(mx)
                    else
                        L_up[1, p, c] = 0.0; L_up[2, p, c] = 0.0
                        L_up[3, p, c] = 0.0; L_up[4, p, c] = 0.0
                        ls_up[p, c] = -Inf
                    end
                end
            end
        end
    end
    return ll_full, ll_zero
end

"""
    branch_collapse_supports(tree::MarginalTimeTree, sp::SitePatterns, μ::Real; model=HKY85(), gamma=nothing) -> Dict{Int, Float64}

Compute exact two-pass Felsenstein **fixed-edge branch-collapse likelihood contrasts**
`2Δℓ_collapse(c) = max(0, 2 * (ℓ(D | T, t_c) - ℓ(D | T, t_c = 0)))` for every non-root
internal node `c` of `tree` simultaneously in a single `O(C * n * npatterns)` pass.

Supports [`JC69`](@ref), [`HKY85`](@ref), [`GTR`](@ref), and multi-category
[`DiscreteGamma`](@ref) (`+Γ`) rate heterogeneity by tracking exact log scaling constants
across categories. Distinct from NNI-based aLRT and refitted-null LRTs, treating the
contrast threshold `τ_collapse` as a sequence-support polytomy screening statistic.
"""
function branch_collapse_supports(
    tree::MarginalTimeTree,
    sp::SitePatterns,
    μ::Real;
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    clamp_zero::Bool = true
)::Dict{Int, Float64}
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    np = size(sp.patterns, 2)
    μf = Float64(μ)
    r = root_node(tree)

    name_to_row = Dict(sp.names[i] => i for i in 1:length(sp.names))
    perm = Int[name_to_row[tree.tip_labels[u]] for u in 1:nt]

    children = [Tuple{Int, Float64}[] for _ in 1:ntot]
    edge_len_to_node = zeros(Float64, ntot)
    for e in 1:size(tree.edge, 1)
        pu, cu, bl = tree.edge[e, 1], tree.edge[e, 2], tree.edge_length[e]
        push!(children[pu], (cu, bl))
        edge_len_to_node[cu] = bl
    end

    preorder = Int[]
    postorder = Int[]
    sizehint!(preorder, ntot); sizehint!(postorder, ntot)
    st = Tuple{Int, Bool}[(r, false)]
    while !isempty(st)
        u, vis = pop!(st)
        if vis
            push!(postorder, u)
        else
            push!(preorder, u)
            push!(st, (u, true))
            for (c, _) in children[u]
                push!(st, (c, false))
            end
        end
    end

    out = Dict{Int, Float64}()
    if gamma === nothing || gamma.ncat == 1
        lf, lz = _two_pass_collapse_category(nt, ntot, np, r, perm, children, edge_len_to_node, preorder, postorder, sp, μf, model)
        for c in keys(lf)
            vf = lf[c]; vz = lz[c]
            Δll = 0.0
            @inbounds for p in 1:np
                wp = sp.weights[p]
                wp == 0 && continue
                if isfinite(vf[p]) && isfinite(vz[p])
                    Δll += wp * (vf[p] - vz[p])
                elseif isfinite(vf[p])
                    Δll = Inf
                    break
                else
                    Δll = NaN
                    break
                end
            end
            val = 2.0 * Δll
            out[c] = clamp_zero ? (isnan(val) ? 0.0 : max(0.0, val)) : val
        end
    else
        nc = gamma.ncat
        cats = [_two_pass_collapse_category(nt, ntot, np, r, perm, children, edge_len_to_node, preorder, postorder, sp, μf * gamma.rates[g], model) for g in 1:nc]
        log_gw = log.(gamma.weights)
        for c in keys(cats[1][1])
            Δll = 0.0
            @inbounds for p in 1:np
                wp = sp.weights[p]
                wp == 0 && continue
                mxf = -Inf; mxz = -Inf
                for g in 1:nc
                    vf = cats[g][1][c][p] + log_gw[g]
                    vz = cats[g][2][c][p] + log_gw[g]
                    vf > mxf && (mxf = vf)
                    vz > mxz && (mxz = vz)
                end
                if isfinite(mxf) && isfinite(mxz)
                    sf = 0.0; sz = 0.0
                    for g in 1:nc
                        sf += exp(cats[g][1][c][p] + log_gw[g] - mxf)
                        sz += exp(cats[g][2][c][p] + log_gw[g] - mxz)
                    end
                    Δll += wp * ((mxf + log(sf)) - (mxz + log(sz)))
                elseif isfinite(mxf)
                    Δll = Inf
                    break
                else
                    Δll = NaN
                    break
                end
            end
            val = 2.0 * Δll
            out[c] = clamp_zero ? (isnan(val) ? 0.0 : max(0.0, val)) : val
        end
    end
    return out
end

"""
    branch_alrt_supports(tree, sp, μ; model=HKY85(), gamma=nothing) -> Dict{Int, Float64}

Compatibility alias for [`branch_collapse_supports`](@ref).
"""
const branch_alrt_supports = branch_collapse_supports

"""
    arg_sequence_loglik(arg::ReassortmentARG, seg_patterns::AbstractVector{SitePatterns}, μ::Real; model=HKY85(), gamma=nothing, seg_log_branch_rates=nothing) -> Float64

Sum of exact Felsenstein pruning log-likelihoods across all `nsegments(arg)` marginal trees.
Optionally accepts `seg_log_branch_rates::AbstractVector{<:AbstractVector{<:Real}}` (length
`nsegments(arg)`, each length `2*nsamples - 2`) mapped to each marginal tree via its canonical
tip-clade branch ordering for [`UCLNClock`](@ref) relaxed-clock inference.
"""
function arg_sequence_loglik(
    arg::ReassortmentARG,
    seg_patterns::AbstractVector{SitePatterns},
    μ::Real;
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    seg_log_branch_rates::Union{Nothing, AbstractVector{<:AbstractVector{<:Real}}} = nothing
)::Float64
    length(seg_patterns) == arg.nsegments ||
        throw(DimensionMismatch("Expected $(arg.nsegments) segment alignments, got $(length(seg_patterns))"))
    ll = 0.0
    for s in 1:arg.nsegments
        mt = marginal_tree(arg, s)
        br = if seg_log_branch_rates === nothing
            nothing
        else
            ord = _canonical_tree_branch_order(mt)
            zs = seg_log_branch_rates[s]
            length(ord) == length(zs) ||
                throw(DimensionMismatch("UCLNClock expects $(length(zs)) bifurcating marginal branches on segment $s, got $(length(ord))"))
            r_vec = Vector{Float64}(undef, length(ord))
            for (slot, e_idx) in enumerate(ord)
                r_vec[e_idx] = exp(Float64(zs[slot]))
            end
            r_vec
        end
        ll += tree_sequence_loglik(mt, seg_patterns[s], μ; model = model, gamma = gamma, branch_rates = br)
        isfinite(ll) || return -Inf
    end
    return ll
end

"""
    simulate_arg_sequences(arg::ReassortmentARG, seg_lengths::AbstractVector{Int}, μ::Real; model=HKY85(), gamma=nothing, rng=Random.default_rng()) -> Vector{Alignment}

Simulate exact nucleotide alignments along each segment's marginal tree `marginal_tree(arg, s)`
under `model` (with optional [`DiscreteGamma`](@ref) rate heterogeneity) and strict molecular
clock rate `μ` (substitutions / site / time unit).
"""
function simulate_arg_sequences(
    arg::ReassortmentARG,
    seg_lengths::AbstractVector{Int},
    μ::Real;
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    rng::AbstractRNG = Random.default_rng()
)::Vector{Alignment}
    length(seg_lengths) == arg.nsegments ||
        throw(DimensionMismatch("seg_lengths must have length $(arg.nsegments)"))
    μf = Float64(μ)
    bits = (0x01, 0x02, 0x04, 0x08)
    π_cdf = cumsum(collect(model.π))
    nc = gamma === nothing ? 1 : gamma.ncat
    g_rates = gamma === nothing ? [1.0] : gamma.rates

    alns = Vector{Alignment}(undef, arg.nsegments)
    for s in 1:arg.nsegments
        mt = marginal_tree(arg, s)
        nt = ntips(mt)
        ntot = ntotal_nodes(mt)
        L = seg_lengths[s]
        site_cat = nc == 1 ? ones(Int, L) : rand(rng, 1:nc, L)

        children = [Tuple{Int, Float64}[] for _ in 1:ntot]
        for e in 1:size(mt.edge, 1)
            push!(children[mt.edge[e, 1]], (mt.edge[e, 2], mt.edge_length[e]))
        end
        states = Matrix{UInt8}(undef, ntot, L)
        r = root_node(mt)
        @inbounds for j in 1:L
            u = rand(rng)
            st = u <= π_cdf[1] ? 1 : (u <= π_cdf[2] ? 2 : (u <= π_cdf[3] ? 3 : 4))
            states[r, j] = UInt8(st)
        end
        stack = Int[r]
        while !isempty(stack)
            u = pop!(stack)
            for (c, bl) in children[u]
                cdfs_by_cat = [
                    begin
                        P = transition_matrix(model, μf * g_rates[g] * bl)
                        (
                            (P[1, 1], P[1, 1] + P[1, 2], P[1, 1] + P[1, 2] + P[1, 3]),
                            (P[2, 1], P[2, 1] + P[2, 2], P[2, 1] + P[2, 2] + P[2, 3]),
                            (P[3, 1], P[3, 1] + P[3, 2], P[3, 1] + P[3, 2] + P[3, 3]),
                            (P[4, 1], P[4, 1] + P[4, 2], P[4, 1] + P[4, 2] + P[4, 3])
                        )
                    end
                    for g in 1:nc
                ]
                @inbounds for j in 1:L
                    pa = Int(states[u, j])
                    c1, c2, c3 = cdfs_by_cat[site_cat[j]][pa]
                    draw = rand(rng)
                    states[c, j] = draw <= c1 ? 0x01 : (draw <= c2 ? 0x02 : (draw <= c3 ? 0x03 : 0x04))
                end
                push!(stack, c)
            end
        end
        seq_mat = Matrix{UInt8}(undef, nt, L)
        @inbounds for i in 1:nt, j in 1:L
            seq_mat[i, j] = bits[states[i, j]]
        end
        alns[s] = Alignment(copy(mt.tip_labels), seq_mat)
    end
    return alns
end
