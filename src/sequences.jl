# ==============================================================================
# sequences.jl
# Fast pure-Julia nucleotide alignment I/O (FASTA), site-pattern compression,
# HKY85 / JC69 Felsenstein pruning likelihood, and exact multi-segment ARG
# sequence simulation for joint sequence-to-ARG inference and MERS-CoV analysis.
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

"""
    HKY85

Hasegawa–Kishino–Yano (1985) nucleotide substitution model (`JC69` when `κ = 1.0` and
`π = (0.25, 0.25, 0.25, 0.25)`), normalized to mean substitution rate `1.0` per branch-length unit.
"""
struct HKY85
    κ::Float64
    π::NTuple{4, Float64} # (πA, πC, πG, πT)
end

HKY85(; κ::Real = 2.0, π::NTuple{4, <:Real} = (0.25, 0.25, 0.25, 0.25)) =
    HKY85(Float64(κ), Float64.(π) ./ sum(π))

JC69() = HKY85(1.0, (0.25, 0.25, 0.25, 0.25))

# Closed-form analytic HKY85 transition probability matrix P(t) (branch length in expected subs/site)
function hky85_transition_matrix(m::HKY85, t::Float64)::Matrix{Float64}
    πA, πC, πG, πT = m.π
    πR = πA + πG
    πY = πC + πT
    # Rate normalization factor β so ∑_i π_i (-Q_ii) = 1
    norm_f = 2.0 * (m.κ * (πA * πG + πC * πT) + πR * πY)
    u = max(0.0, t) / norm_f

    e_tv = exp(-u)
    e_R = exp(-u * (πY + m.κ * πR))
    e_Y = exp(-u * (πR + m.κ * πY))

    P = Matrix{Float64}(undef, 4, 4)
    # Purines: A (1), G (3); Pyrimidines: C (2), T (4)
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
            # Transition
            if is_pur[i]
                P[i, j] = πj + πj * (πY / πR) * e_tv - (πj / πR) * e_R
            else
                P[i, j] = πj + πj * (πR / πY) * e_tv - (πj / πY) * e_Y
            end
        else
            # Transversion
            P[i, j] = πj * (1.0 - e_tv)
        end
    end
    return P
end

"""
    tree_sequence_loglik(tree::MarginalTimeTree, sp::SitePatterns, μ::Real; model=HKY85()) -> Float64

Exact Felsenstein pruning log-likelihood `log p(D | tree, μ, model)` using site-pattern
compression and log-scaling underflow protection. Tip order in `tree` is matched to `sp.names`
automatically.
"""
function tree_sequence_loglik(
    tree::MarginalTimeTree,
    sp::SitePatterns,
    μ::Real;
    model::HKY85 = HKY85(),
    tip_perm::Union{Nothing, Vector{Int}} = nothing
)::Float64
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    np = size(sp.patterns, 2)
    μf = Float64(μ)
    μf > 0.0 || return -Inf

    # Map tree tip index -> alignment row index
    perm = if tip_perm !== nothing
        tip_perm
    else
        name_to_row = Dict(sp.names[i] => i for i in 1:length(sp.names))
        Int[name_to_row[tree.tip_labels[u]] for u in 1:nt]
    end

    # Build children adjacency and postorder traversal from root
    children = [Tuple{Int, Float64}[] for _ in 1:ntot]
    for e in 1:size(tree.edge, 1)
        push!(children[tree.edge[e, 1]], (tree.edge[e, 2], tree.edge_length[e]))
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

    # Partial likelihoods: L[state, pattern, node]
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
            # Initialize to 1.0
            for p in 1:np, a in 1:4
                L[a, p, u] = 1.0
            end
            for (c, bl) in ch
                P = hky85_transition_matrix(model, μf * bl)
                for p in 1:np
                    lc1, lc2, lc3, lc4 = L[1, p, c], L[2, p, c], L[3, p, c], L[4, p, c]
                    for a in 1:4
                        L[a, p, u] *= P[a, 1] * lc1 + P[a, 2] * lc2 + P[a, 3] * lc3 + P[a, 4] * lc4
                    end
                end
            end
            # Rescale to prevent underflow on large trees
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
    ll = 0.0
    @inbounds for p in 1:np
        prob = π1 * L[1, p, r] + π2 * L[2, p, r] + π3 * L[3, p, r] + π4 * L[4, p, r]
        prob <= 0.0 && return -Inf
        ll += sp.weights[p] * (log(prob) + log_scales[p])
    end
    return ll
end

"""
    branch_alrt_supports(tree::MarginalTimeTree, sp::SitePatterns, μ::Real; model=HKY85()) -> Dict{Int, Float64}

Compute exact two-pass Felsenstein **approximate Likelihood Ratio Test (aLRT)** branch support
statistics `2 * (ℓ(D | T) - ℓ(D | T with edge e collapsed to length 0))` for EVERY non-root
internal node `u` of `tree` simultaneously in a single `O(n * npatterns)` pass!

Zero-SNP polytomy resolutions yield `aLRT ≈ 0.0`, while genuine SNP-supported clades yield
`aLRT >> 6.0` (`p < 0.01` under `0.5 χ²_0 + 0.5 χ²_1`).
"""
function branch_alrt_supports(
    tree::MarginalTimeTree,
    sp::SitePatterns,
    μ::Real;
    model::HKY85 = HKY85()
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

    # Preorder & postorder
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

    # Precompute transition matrices for every non-root node's incoming edge
    P_edge = Vector{Matrix{Float64}}(undef, ntot)
    for u in 1:ntot
        u == r && continue
        P_edge[u] = hky85_transition_matrix(model, μf * edge_len_to_node[u])
    end

    # 1. Bottom-up pass: L_down[a, p, u] and M_msg[a, p, u] = P(bl_u) * L_down[:, p, u]
    # Normalize each (p, u) vector to max == 1.0 -> immune to underflow and cancels in ratios!
    L_down = Array{Float64, 3}(undef, 4, np, ntot)
    M_msg = Array{Float64, 3}(undef, 4, np, ntot)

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
                for p in 1:np, a in 1:4
                    L_down[a, p, u] *= M_msg[a, p, c]
                end
            end
            for p in 1:np
                mx = max(L_down[1, p, u], L_down[2, p, u], L_down[3, p, u], L_down[4, p, u])
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    L_down[1, p, u] *= inv_mx; L_down[2, p, u] *= inv_mx
                    L_down[3, p, u] *= inv_mx; L_down[4, p, u] *= inv_mx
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
                inv_mx = mx > 0.0 ? (1.0 / mx) : 1.0
                M_msg[1, p, u] = m1 * inv_mx; M_msg[2, p, u] = m2 * inv_mx
                M_msg[3, p, u] = m3 * inv_mx; M_msg[4, p, u] = m4 * inv_mx
            end
        end
    end

    # 2. Top-down pass: L_up[a, p, u] and L_out[a, p, c] (outside partial at parent excluding c)
    L_up = Array{Float64, 3}(undef, 4, np, ntot)
    for p in 1:np, a in 1:4
        L_up[a, p, r] = 1.0
    end

    π1, π2, π3, π4 = model.π
    alrt = Dict{Int, Float64}()
    L_out_buf = Matrix{Float64}(undef, 4, np)

    @inbounds for u in preorder
        ch = children[u]
        isempty(ch) && continue
        for (idx_c, (c, _)) in enumerate(ch)
            # L_out[:, p, c] = L_up[:, p, u] * prod_{sib != c} M_msg[:, p, sib]
            for p in 1:np, a in 1:4
                val = L_up[a, p, u]
                for (idx_s, (s, _)) in enumerate(ch)
                    idx_s == idx_c && continue
                    val *= M_msg[a, p, s]
                end
                L_out_buf[a, p] = val
            end
            # Normalize L_out_buf per pattern
            for p in 1:np
                mx = max(L_out_buf[1, p], L_out_buf[2, p], L_out_buf[3, p], L_out_buf[4, p])
                if mx > 0.0
                    inv_mx = 1.0 / mx
                    L_out_buf[1, p] *= inv_mx; L_out_buf[2, p] *= inv_mx
                    L_out_buf[3, p] *= inv_mx; L_out_buf[4, p] *= inv_mx
                end
            end

            P = P_edge[c]
            # If c is a non-root internal node, compute exact 2 * (ℓ(t_c) - ℓ(0))!
            if c > nt
                Δll = 0.0
                for p in 1:np
                    o1, o2, o3, o4 = L_out_buf[1, p], L_out_buf[2, p], L_out_buf[3, p], L_out_buf[4, p]
                    d1, d2, d3, d4 = L_down[1, p, c], L_down[2, p, c], L_down[3, p, c], L_down[4, p, c]
                    # Site likelihood at t = t_c (using unnormalized P * L_down so scales match t = 0!)
                    pd1 = P[1, 1] * d1 + P[1, 2] * d2 + P[1, 3] * d3 + P[1, 4] * d4
                    pd2 = P[2, 1] * d1 + P[2, 2] * d2 + P[2, 3] * d3 + P[2, 4] * d4
                    pd3 = P[3, 1] * d1 + P[3, 2] * d2 + P[3, 3] * d3 + P[3, 4] * d4
                    pd4 = P[4, 1] * d1 + P[4, 2] * d2 + P[4, 3] * d3 + P[4, 4] * d4
                    lik_full = π1 * o1 * pd1 + π2 * o2 * pd2 + π3 * o3 * pd3 + π4 * o4 * pd4
                    lik_zero = π1 * o1 * d1 + π2 * o2 * d2 + π3 * o3 * d3 + π4 * o4 * d4
                    if lik_full > 0.0 && lik_zero > 0.0
                        Δll += sp.weights[p] * (log(lik_full) - log(lik_zero))
                    elseif lik_full > 0.0
                        # Collapsing edge makes site strictly impossible (lik_zero == 0)!
                        Δll += sp.weights[p] * 50.0
                    end
                end
                alrt[c] = max(0.0, 2.0 * Δll)
            end

            # Propagate L_up[b, p, c] = sum_a P[b, a] * L_out[a, p, c] (exact by reversibility!)
            if c > nt
                for p in 1:np
                    o1, o2, o3, o4 = L_out_buf[1, p], L_out_buf[2, p], L_out_buf[3, p], L_out_buf[4, p]
                    u1 = P[1, 1] * o1 + P[1, 2] * o2 + P[1, 3] * o3 + P[1, 4] * o4
                    u2 = P[2, 1] * o1 + P[2, 2] * o2 + P[2, 3] * o3 + P[2, 4] * o4
                    u3 = P[3, 1] * o1 + P[3, 2] * o2 + P[3, 3] * o3 + P[3, 4] * o4
                    u4 = P[4, 1] * o1 + P[4, 2] * o2 + P[4, 3] * o3 + P[4, 4] * o4
                    mx = max(u1, u2, u3, u4)
                    inv_mx = mx > 0.0 ? (1.0 / mx) : 1.0
                    L_up[1, p, c] = u1 * inv_mx; L_up[2, p, c] = u2 * inv_mx
                    L_up[3, p, c] = u3 * inv_mx; L_up[4, p, c] = u4 * inv_mx
                end
            end
        end
    end

    return alrt
end

"""
    arg_sequence_loglik(arg::ReassortmentARG, seg_patterns::AbstractVector{SitePatterns}, μ::Real; model=HKY85()) -> Float64

Sum of exact Felsenstein pruning log-likelihoods across all `nsegments(arg)` marginal trees.
"""
function arg_sequence_loglik(
    arg::ReassortmentARG,
    seg_patterns::AbstractVector{SitePatterns},
    μ::Real;
    model::HKY85 = HKY85()
)::Float64
    length(seg_patterns) == arg.nsegments ||
        throw(DimensionMismatch("Expected $(arg.nsegments) segment alignments, got $(length(seg_patterns))"))
    ll = 0.0
    for s in 1:arg.nsegments
        mt = marginal_tree(arg, s)
        ll += tree_sequence_loglik(mt, seg_patterns[s], μ; model = model)
        isfinite(ll) || return -Inf
    end
    return ll
end

"""
    simulate_arg_sequences(arg::ReassortmentARG, seg_lengths::AbstractVector{Int}, μ::Real; model=HKY85(), rng=Random.default_rng()) -> Vector{Alignment}

Simulate exact nucleotide alignments along each segment's marginal tree `marginal_tree(arg, s)`
under `model` with strict molecular clock rate `μ` (substitutions / site / time unit).
"""
function simulate_arg_sequences(
    arg::ReassortmentARG,
    seg_lengths::AbstractVector{Int},
    μ::Real;
    model::HKY85 = HKY85(),
    rng::AbstractRNG = Random.default_rng()
)::Vector{Alignment}
    length(seg_lengths) == arg.nsegments ||
        throw(DimensionMismatch("seg_lengths must have length $(arg.nsegments)"))
    μf = Float64(μ)
    bits = (0x01, 0x02, 0x04, 0x08)
    π_cdf = cumsum(collect(model.π))

    alns = Vector{Alignment}(undef, arg.nsegments)
    for s in 1:arg.nsegments
        mt = marginal_tree(arg, s)
        nt = ntips(mt)
        ntot = ntotal_nodes(mt)
        L = seg_lengths[s]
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
                P = hky85_transition_matrix(model, μf * bl)
                cdfs = (
                    (P[1, 1], P[1, 1] + P[1, 2], P[1, 1] + P[1, 2] + P[1, 3]),
                    (P[2, 1], P[2, 1] + P[2, 2], P[2, 1] + P[2, 2] + P[2, 3]),
                    (P[3, 1], P[3, 1] + P[3, 2], P[3, 1] + P[3, 2] + P[3, 3]),
                    (P[4, 1], P[4, 1] + P[4, 2], P[4, 1] + P[4, 2] + P[4, 3])
                )
                @inbounds for j in 1:L
                    pa = Int(states[u, j])
                    c1, c2, c3 = cdfs[pa]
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
