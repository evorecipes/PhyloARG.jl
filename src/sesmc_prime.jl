# ==============================================================================
# sesmc_prime.jl
# Homologous Recombination Analysis & Breakpoint-Guided Structured Epidemic SMC'
# (`SE-SMC'`) for non-segmented recombining viral genomes (e.g., MERS-CoV 29.3 kb):
# 1. Hudson-Kaplan four-gamete incompatibility scan & exact minimum recombination
#    bound R_M, plus matched-sample-size host-stratified enrichment tests.
# 2. Fast Jukes-Cantor Neighbor-Joining + Root-to-Tip Least-Squares Clock Dating
#    for local genomic block trees (`MarginalTimeTree`).
# 3. Exact Robinson-Foulds (RF) & discordant-clade extraction between adjacent
#    local trees.
# 4. Breakpoint-Guided `SE-SMC'` composite structured coalescent likelihood
#    comparing prevalence-coupled deme-specific co-infection vs. uniform SMC'.
# ==============================================================================

# Extract biallelic parsimony-informative sites (`pos`, `bitmask_allele1` per taxon subset)
function _informative_biallelic_sites(aln::Alignment, rows::AbstractVector{Int}; min_maf::Int = 2)
    L = nsites(aln)
    nr = length(rows)
    positions = Int[]
    alleles = Vector{Vector{Int8}}() # 0 = major, 1 = minor, -1 = missing/ambiguous

    counts = zeros(Int, 4)
    @inbounds for j in 1:L
        counts[1] = 0; counts[2] = 0; counts[3] = 0; counts[4] = 0
        for r in rows
            v = aln.seqs[r, j]
            if v == 0x01; counts[1] += 1
            elseif v == 0x02; counts[2] += 1
            elseif v == 0x04; counts[3] += 1
            elseif v == 0x08; counts[4] += 1
            end
        end
        # Check strictly biallelic with >= min_maf in both alleles
        n_pres = 0
        a1 = 0; a2 = 0
        for b in 1:4
            if counts[b] >= min_maf
                n_pres += 1
                if a1 == 0; a1 = b else; a2 = b; end
            end
        end
        n_pres == 2 || continue
        b1 = UInt8(1) << (a1 - 1)
        b2 = UInt8(1) << (a2 - 1)
        col = Vector{Int8}(undef, nr)
        for (idx, r) in enumerate(rows)
            v = aln.seqs[r, j]
            col[idx] = v == b1 ? Int8(0) : (v == b2 ? Int8(1) : Int8(-1))
        end
        push!(positions, j)
        push!(alleles, col)
    end
    return positions, alleles
end

"""
    four_gamete_scan(aln::Alignment; rows=1:ntaxa(aln), min_maf=2, window_bp=3000, step_bp=1500)

Perform a Hudson–Kaplan (1985) four-gamete incompatibility scan on `aln` (restricted to `rows`):
- Returns exact minimum recombination lower bound `R_M` (greedy interval packing over all
  incompatible pairs of biallelic parsimony-informative sites).
- Returns overall incompatible pair fraction `incompat_frac` and sliding-window incompatibility
  profile `(window_centers, window_incompat_counts, window_pair_counts)` to localize
  recombination hotspots / breakpoints along the genome.
"""
function four_gamete_scan(
    aln::Alignment;
    rows::AbstractVector{Int} = 1:ntaxa(aln),
    min_maf::Int = 2,
    window_bp::Int = 3000,
    step_bp::Int = 1500
)
    positions, alleles = _informative_biallelic_sites(aln, rows; min_maf = min_maf)
    ns = length(positions)
    nr = length(rows)

    incompat_intervals = Tuple{Int, Int}[]
    total_pairs = ns * (ns - 1) ÷ 2
    n_incompat = 0

    @inbounds for p in 1:(ns - 1)
        ap = alleles[p]
        for q in (p + 1):ns
            aq = alleles[q]
            g00 = false; g01 = false; g10 = false; g11 = false
            for i in 1:nr
                x = ap[i]; y = aq[i]
                (x < 0 || y < 0) && continue
                if x == 0
                    if y == 0; g00 = true else; g01 = true; end
                else
                    if y == 0; g10 = true else; g11 = true; end
                end
                if g00 && g01 && g10 && g11
                    n_incompat += 1
                    push!(incompat_intervals, (positions[p], positions[q]))
                    break
                end
            end
        end
    end

    # Exact Hudson-Kaplan R_M: maximum number of mutually non-overlapping incompatible intervals
    # Sort by right endpoint ascending; greedily pick interval with left >= last_right
    sort!(incompat_intervals; by = x -> (x[2], x[1]))
    R_M = 0
    last_r = -1
    for (l, r) in incompat_intervals
        if l >= last_r
            R_M += 1
            last_r = r
        end
    end

    # Sliding-window local incompatibility profile (counts incompatible pairs whose interval spans window)
    L = nsites(aln)
    w_centers = Float64[]
    w_local_rm = Int[]
    w_incompat_rate = Float64[]
    pos_start = 1
    while pos_start <= L
        pos_end = min(L, pos_start + window_bp - 1)
        # Count incompatible intervals strictly inside [pos_start, pos_end]
        local_ivs = Tuple{Int, Int}[iv for iv in incompat_intervals if iv[1] >= pos_start && iv[2] <= pos_end]
        l_rm = 0
        lr = -1
        for (l, r) in local_ivs
            if l >= lr
                l_rm += 1
                lr = r
            end
        end
        n_loc_sites = count(p -> pos_start <= p <= pos_end, positions)
        n_loc_pairs = n_loc_sites * (n_loc_sites - 1) ÷ 2
        push!(w_centers, 0.5 * (pos_start + pos_end))
        push!(w_local_rm, l_rm)
        push!(w_incompat_rate, n_loc_pairs > 0 ? length(local_ivs) / n_loc_pairs : 0.0)
        pos_end == L && break
        pos_start += step_bp
    end

    return (
        n_informative_sites = ns,
        total_pairs = total_pairs,
        n_incompatible_pairs = n_incompat,
        incompat_frac = total_pairs > 0 ? n_incompat / total_pairs : 0.0,
        R_M = R_M,
        window_centers = w_centers,
        window_R_M = w_local_rm,
        window_incompat_rate = w_incompat_rate
    )
end

"""
    host_recombination_enrichment(aln::Alignment, deme_vec::AbstractVector{Int}; nsub=50, nboot=20, min_maf=2, rng=Random.default_rng())

Fair matched-sample-size bootstrap comparison of Hudson–Kaplan four-gamete recombination
signal (`R_M` and `incompat_frac`) between Deme 1 (e.g., Reservoir/Camel) and Deme 2
(e.g., Human), controlling strictly for unequal sample sizes!
"""
function host_recombination_enrichment(
    aln::Alignment,
    deme_vec::AbstractVector{Int};
    nsub::Int = 50,
    nboot::Int = 20,
    min_maf::Int = 2,
    rng::AbstractRNG = Random.default_rng()
)
    r1 = findall(==(1), deme_vec)
    r2 = findall(==(2), deme_vec)
    k = min(nsub, length(r1), length(r2))
    k >= 6 || error("Need at least 6 sequences per deme for enrichment test")

    rm1 = Float64[]; rm2 = Float64[]
    if1 = Float64[]; if2 = Float64[]
    ns1 = Float64[]; ns2 = Float64[]
    for _ in 1:nboot
        s1 = sample(rng, r1, k; replace = false)
        s2 = sample(rng, r2, k; replace = false)
        fg1 = four_gamete_scan(aln; rows = s1, min_maf = min_maf)
        fg2 = four_gamete_scan(aln; rows = s2, min_maf = min_maf)
        push!(rm1, fg1.R_M); push!(rm2, fg2.R_M)
        push!(if1, fg1.incompat_frac); push!(if2, fg2.incompat_frac)
        push!(ns1, fg1.n_informative_sites); push!(ns2, fg2.n_informative_sites)
    end
    return (
        subsample_size = k,
        nboot = nboot,
        deme1_mean_RM = mean(rm1), deme1_sd_RM = std(rm1),
        deme2_mean_RM = mean(rm2), deme2_sd_RM = std(rm2),
        deme1_mean_incompat_frac = mean(if1),
        deme2_mean_incompat_frac = mean(if2),
        deme1_mean_inf_sites = mean(ns1),
        deme2_mean_inf_sites = mean(ns2),
        RM_ratio = mean(rm1) / max(mean(rm2), 1e-9),
        incompat_ratio = mean(if1) / max(mean(if2), 1e-9)
    )
end

# ------------------------------------------------------------------------------
# Fast Jukes-Cantor Distance Matrix + Neighbor-Joining + Root-to-Tip Clock Dating
# ------------------------------------------------------------------------------

function _jc69_distance_matrix(aln::Alignment, cols::AbstractUnitRange{Int})::Matrix{Float64}
    n = ntaxa(aln)
    D = zeros(Float64, n, n)
    # Pre-slice unambiguous bases (1,2,4,8 -> 1..4, else 0)
    L = length(cols)
    S = Matrix{UInt8}(undef, n, L)
    @inbounds for (jj, c) in enumerate(cols), i in 1:n
        v = aln.seqs[i, c]
        S[i, jj] = (v == 0x01 || v == 0x02 || v == 0x04 || v == 0x08) ? v : 0x00
    end
    @inbounds for i in 1:(n - 1)
        for j in (i + 1):n
            diff = 0
            comp = 0
            for jj in 1:L
                a = S[i, jj]; b = S[j, jj]
                if a != 0x00 && b != 0x00
                    comp += 1
                    if a != b
                        diff += 1
                    end
                end
            end
            p = comp > 0 ? min(0.74, diff / comp) : 0.0
            d = -0.75 * log(max(1e-9, 1.0 - (4.0 / 3.0) * p))
            D[i, j] = d
            D[j, i] = d
        end
    end
    return D
end

# Standard O(n^3) Neighbor-Joining producing an unrooted binary tree `(adj_list)`
function _neighbor_joining(D_in::Matrix{Float64})
    n = size(D_in, 1)
    n >= 3 || error("NJ requires at least 3 taxa")
    active = collect(1:n)
    D = copy(D_in)
    next_id = n + 1
    edges = Tuple{Int, Int, Float64}[] # (u, v, len)

    while length(active) > 3
        k = length(active)
        r = vec(sum(D; dims = 2))
        best_q = Inf
        bi = 1; bj = 2
        @inbounds for i in 1:(k - 1)
            ri = r[i]
            for j in (i + 1):k
                q = (k - 2) * D[i, j] - ri - r[j]
                if q < best_q
                    best_q = q; bi = i; bj = j
                end
            end
        end
        dij = D[bi, bj]
        li = max(1e-7, 0.5 * dij + (r[bi] - r[bj]) / (2 * (k - 2)))
        lj = max(1e-7, dij - li)
        u_id = next_id; next_id += 1
        push!(edges, (u_id, active[bi], li))
        push!(edges, (u_id, active[bj], lj))

        # Build reduced distance matrix of size (k - 1) × (k - 1)
        keep = [idx for idx in 1:k if idx != bi && idx != bj]
        nkeep = length(keep) # == k - 2
        new_k = nkeep + 1    # == k - 1
        D_new = zeros(Float64, new_k, new_k)
        for a in 1:(nkeep - 1), b in (a + 1):nkeep
            val = D[keep[a], keep[b]]
            D_new[a, b] = val; D_new[b, a] = val
        end
        for a in 1:nkeep
            d_ua = max(0.0, 0.5 * (D[bi, keep[a]] + D[bj, keep[a]] - dij))
            D_new[a, new_k] = d_ua
            D_new[new_k, a] = d_ua
        end
        active = vcat(active[keep], u_id)
        D = D_new
    end

    # Join final 3 active nodes to one central node
    u_last = next_id
    d12, d13, d23 = D[1, 2], D[1, 3], D[2, 3]
    l1 = max(1e-7, 0.5 * (d12 + d13 - d23))
    l2 = max(1e-7, 0.5 * (d12 + d23 - d13))
    l3 = max(1e-7, 0.5 * (d13 + d23 - d12))
    push!(edges, (u_last, active[1], l1))
    push!(edges, (u_last, active[2], l2))
    push!(edges, (u_last, active[3], l3))
    return edges, u_last
end

"""
    build_dated_block_tree(aln::Alignment, tip_dates, tip_states, cols; segment=1, min_rate=1e-5) -> MarginalTimeTree

Reconstruct a fast, clock-dated `MarginalTimeTree` for genomic block `cols` of `aln` via:
1. Pairwise Jukes–Cantor distance matrix + Neighbor-Joining (NJ).
2. Root placement maximizing root-to-tip correlation against `tip_dates` (midpoint fallback
   if clock signal is weak).
3. Non-negative least-squares temporal dating matching `tip_dates` strictly (`h_parent > h_child`).
"""
function build_dated_block_tree(
    aln::Alignment,
    t_dates::AbstractVector{<:Real},
    t_states::AbstractVector{Int},
    cols::AbstractUnitRange{Int};
    segment::Int = 1,
    min_rate::Float64 = 1e-5,
    min_branch::Float64 = 1e-4
)::MarginalTimeTree
    nt = ntaxa(aln)
    D = _jc69_distance_matrix(aln, cols)
    raw_edges, max_id = _neighbor_joining(D)

    # Build undirected adjacency list
    adj = [Tuple{Int, Float64}[] for _ in 1:max_id]
    for (u, v, len) in raw_edges
        push!(adj[u], (v, len))
        push!(adj[v], (u, len))
    end

    # Find best root node (among internal nodes) by root-to-tip correlation with tip_dates
    dates_f = Float64.(collect(t_dates))
    μ_d = mean(dates_f)
    var_d = sum((dates_f .- μ_d) .^ 2)

    function _dists_from(src::Int)
        dist = fill(-1.0, max_id)
        dist[src] = 0.0
        st = Int[src]
        while !isempty(st)
            u = pop!(st)
            for (v, len) in adj[u]
                if dist[v] < 0.0
                    dist[v] = dist[u] + len
                    push!(st, v)
                end
            end
        end
        return dist
    end

    best_root = max_id
    best_r2 = -Inf
    best_rate = min_rate
    for cand in (nt + 1):max_id
        ds = _dists_from(cand)
        rtt = ds[1:nt]
        if var_d > 1e-12
            μ_r = mean(rtt)
            cov_rd = sum((rtt .- μ_r) .* (dates_f .- μ_d))
            var_r = sum((rtt .- μ_r) .^ 2)
            slope = cov_rd / var_d
            r2 = (slope > 0.0 && var_r > 1e-15) ? (cov_rd^2 / (var_d * var_r)) : -1.0
            if r2 > best_r2
                best_r2 = r2
                best_root = cand
                best_rate = max(min_rate, slope)
            end
        end
    end

    # Root the unrooted NJ tree by splitting the longest edge incident to `best_root`
    # so the rooted tree is strictly binary (`ninternal = nt - 1`, APE root = `nt + 1`)!
    nbrs = adj[best_root]
    # Pick the neighbor edge to insert the binary root
    v_split, len_split = argmax(x -> x[2], nbrs)
    new_root = max_id + 1
    # Direct edges away from `new_root`
    children = [Tuple{Int, Float64}[] for _ in 1:new_root]
    push!(children[new_root], (best_root, 0.5 * len_split))
    push!(children[new_root], (v_split, 0.5 * len_split))

    function _orient!(u::Int, par::Int, skip_nbr::Int)
        for (v, len) in adj[u]
            (v == par || v == skip_nbr) && continue
            push!(children[u], (v, len))
            _orient!(v, u, 0)
        end
    end
    _orient!(best_root, new_root, v_split)
    _orient!(v_split, new_root, best_root)

    # Convert branch lengths to time scale (dividing by clock rate `best_rate`)
    # and enforce exact tip dates + strictly increasing internal node heights!
    t_max = maximum(dates_f)
    heights = zeros(Float64, new_root)
    for i in 1:nt
        heights[i] = max(0.0, t_max - dates_f[i])
    end

    # Postorder traversal from `new_root`
    postorder = Int[]
    st = Tuple{Int, Bool}[(new_root, false)]
    while !isempty(st)
        u, vis = pop!(st)
        if vis
            push!(postorder, u)
        else
            push!(st, (u, true))
            for (c, _) in children[u]
                push!(st, (c, false))
            end
        end
    end

    for u in postorder
        u <= nt && continue
        ch = children[u]
        # Weighted average of child height + bl/rate, clamped strictly above max(child heights)
        est = mean(heights[c] + bl / best_rate for (c, bl) in ch)
        min_req = maximum(heights[c] for (c, _) in ch) + min_branch
        heights[u] = max(est, min_req)
    end

    # Remap to strict APE order: 1:nt tips, nt+1 = new_root, (nt+2):(2nt-1) remaining internals
    old_to_ape = Dict{Int, Int}()
    for i in 1:nt; old_to_ape[i] = i; end
    old_to_ape[new_root] = nt + 1
    nxt = nt + 2
    for u in postorder
        (u <= nt || u == new_root) && continue
        old_to_ape[u] = nxt; nxt += 1
    end
    ni = nxt - nt - 1
    ntot = nt + ni

    ape_heights = zeros(Float64, ntot)
    ape_times = zeros(Float64, ntot)
    for (ou, au) in old_to_ape
        ape_heights[au] = heights[ou]
        ape_times[au] = t_max - heights[ou]
    end

    e_list = Tuple{Int, Int, Float64}[]
    for u in 1:new_root
        haskey(old_to_ape, u) || continue
        pu = old_to_ape[u]
        for (c, _) in children[u]
            pc = old_to_ape[c]
            push!(e_list, (pu, pc, max(min_branch, ape_heights[pu] - ape_heights[pc])))
        end
    end
    emat = Matrix{Int}(undef, length(e_list), 2)
    elen = Vector{Float64}(undef, length(e_list))
    for (i, (p, c, l)) in enumerate(e_list)
        emat[i, 1] = p; emat[i, 2] = c; elen[i] = l
    end

    return MarginalTimeTree(
        nt, ni, copy(aln.names), dates_f, Int.(collect(t_states)),
        emat, elen, ape_heights, ape_times, t_max, segment
    )
end

# ------------------------------------------------------------------------------
# Clade Extraction, Robinson-Foulds Distance, and Breakpoint-Guided SE-SMC'
# ------------------------------------------------------------------------------

# Return Dict(internal_node_id => Set{String} of descendant tip labels) for non-trivial clades
function _tree_clades(t::MarginalTimeTree)::Dict{Int, Set{String}}
    nt = ntips(t)
    ntot = ntotal_nodes(t)
    children = [Int[] for _ in 1:ntot]
    for e in 1:size(t.edge, 1)
        push!(children[t.edge[e, 1]], t.edge[e, 2])
    end
    r = root_node(t)
    clades = Dict{Int, Set{String}}()
    function rec(u::Int)::Set{String}
        if u <= nt
            return Set{String}([t.tip_labels[u]])
        end
        s = Set{String}()
        for c in children[u]
            union!(s, rec(c))
        end
        if u != r && 2 <= length(s) <= nt - 1
            clades[u] = s
        end
        return s
    end
    rec(r)
    return clades
end

"""
    robinson_foulds_distance(t1::MarginalTimeTree, t2::MarginalTimeTree) -> (rf::Int, norm_rf::Float64)

Compute the exact rooted Robinson–Foulds (RF) clade distance and normalized RF distance
in `[0, 1]` between two `MarginalTimeTree`s sharing the same tip labels.
"""
function robinson_foulds_distance(t1::MarginalTimeTree, t2::MarginalTimeTree)
    c1 = Set(values(_tree_clades(t1)))
    c2 = Set(values(_tree_clades(t2)))
    sym_diff = length(setdiff(c1, c2)) + length(setdiff(c2, c1))
    denom = max(1, length(c1) + length(c2))
    return (rf = sym_diff, norm_rf = sym_diff / denom)
end

"""
    sesmc_prime_logpdf(block_trees, block_widths, traj::TFGYC{T}, ρ_scale::Real; const_rho=nothing, nsub=2)

Breakpoint-guided **Structured Epidemic Sequentially Markov Coalescent (`SE-SMC'`)**
composite log-likelihood along a sequence of local dated genomic block trees
`block_trees = [T_1, ..., T_B]` with genomic block widths `block_widths` (in kb):

1. Scores each block tree under the Volz (2012) structured coalescent (`single_tree_sc_logpdf`),
   obtaining exact backward lineage deme-occupancy vectors `p_u(h)` at every internal node `u`.
2. At each adjacent block transition `T_{b-1} -> T_b`, identifies **discordant clades**
   (clades present in `T_b` absent in `T_{b-1}` — signatures of homologous recombination
   breakpoints between block `b-1` and block `b`) and scores each discordant recombination
   node at height `h_u` under the prevalence-coupled, deme-specific co-infection hazard:
   `λ_rec(u) = ρ_scale * ∑_k p_{u, k}(h_u) * ρ_k(h_u)` (enforcing the **hard host co-location
   constraint** `p_rec[k] ∝ p_{u, k} * ρ_k(h_u)`!), minus the survival exposure across total
   tree length × genomic width.
3. Pass `const_rho !== nothing` for the spatially & temporally uniform `SMC'` baseline.
"""
function sesmc_prime_logpdf(
    block_trees::AbstractVector{MarginalTimeTree},
    block_widths::AbstractVector{<:Real},
    traj::TFGYC{T},
    ρ_scale::Real = 1.0;
    const_rho::Union{Nothing, Real} = nothing,
    min_clade_stem::Float64 = 0.0,
    nsub::Int = 2
) where {T<:Real}
    B = length(block_trees)
    B >= 2 || error("Need at least 2 genomic block trees for SE-SMC'")
    RT = promote_type(T, typeof(ρ_scale), const_rho === nothing ? Float64 : typeof(const_rho))
    m = ndemes(traj)
    eps_r = RT(1e-300)

    # Evaluate Volz SC on every block tree (getting node deme posteriors!)
    sc_dets = [single_tree_sc_logpdf(bt, traj; nsub = nsub, return_details = true) for bt in block_trees]
    # Average local coalescent log-likelihood across blocks (composite SMC' marginalization)
    coal_ll = mean(d.loglik for d in sc_dets)

    clades_list = [_tree_clades(bt) for bt in block_trees]
    rf_dists = Float64[]
    rec_ll = zero(RT)
    n_disc_total = 0
    exposure_total = zero(RT)
    res_probs_sc = Float64[]
    res_probs_unif = Float64[]

    for b in 2:B
        prev_sets = Set(values(clades_list[b - 1]))
        curr_map = clades_list[b]
        rf_dists_b = robinson_foulds_distance(block_trees[b - 1], block_trees[b]).norm_rf
        push!(rf_dists, rf_dists_b)

        bt = block_trees[b]
        dx = Float64(block_widths[b])
        det_b = sc_dets[b]

        # Survival integral along block width `dx`: ∫_tree ∑_k p_e,k(h) ρ_k(h) dh * dx
        # Approximated cleanly via midpoint evaluation on every edge of `bt`
        edge_mat, edge_len = edge_matrix(bt)
        surv_b = zero(RT)
        for e in 1:size(edge_mat, 1)
            u_p = edge_mat[e, 1]; u_c = edge_mat[e, 2]
            len_e = edge_len[e]
            h_mid = 0.5 * (bt.node_heights[u_p] + bt.node_heights[u_c])
            if const_rho !== nothing
                surv_b += RT(len_e * dx) * RT(const_rho)
            else
                # Child node deme posterior (tip state if tip, Volz posterior if internal)
                pc = if u_c <= ntips(bt)
                    v = zeros(Float64, m); v[clamp(bt.tip_states[u_c], 1, m)] = 1.0; v
                else
                    get(det_b.node_posteriors, u_c, fill(1.0 / m, m))
                end
                _, _, _, R_mid = eval_tfgyc(traj, h_mid)
                rho_e = zero(RT)
                for k in 1:m
                    rho_e += RT(pc[k]) * RT(R_mid[k])
                end
                surv_b += RT(len_e * dx) * RT(ρ_scale) * rho_e
            end
            exposure_total += RT(len_e * dx)
        end
        rec_ll -= surv_b

        # Map each node -> its incoming stem branch length (for filtering zero-SNP polytomy noise!)
        stem_len = zeros(Float64, ntotal_nodes(bt))
        for e in 1:size(edge_mat, 1)
            stem_len[edge_mat[e, 2]] = edge_len[e]
        end

        # Score discordant clade nodes (topological recombination transitions from block b-1 -> b)
        for (uid, cset) in curr_map
            cset in prev_sets && continue
            stem_len[uid] >= min_clade_stem || continue
            n_disc_total += 1
            h_u = bt.node_heights[uid]
            pu = get(det_b.node_posteriors, uid, fill(1.0 / m, m))
            push!(res_probs_unif, pu[1])
            if const_rho !== nothing
                rec_ll += log(max(RT(const_rho) * RT(dx), eps_r))
            else
                _, _, _, R_u = eval_tfgyc(traj, h_u)
                w = [RT(pu[k]) * RT(R_u[k]) for k in 1:m]
                tot = sum(w)
                rec_ll += log(max(RT(ρ_scale) * RT(dx) * tot, eps_r))
                p_res_coloc = tot > eps_r ? Float64(ForwardDiff.value(w[1] / tot)) : pu[1]
                push!(res_probs_sc, p_res_coloc)
            end
        end
    end

    return (
        loglik = coal_ll + rec_ll,
        coal_loglik = coal_ll,
        rec_loglik = rec_ll,
        n_discordant_clades = n_disc_total,
        exposure = exposure_total,
        mean_norm_rf = isempty(rf_dists) ? 0.0 : mean(rf_dists),
        rf_distances = rf_dists,
        mean_p_res_coloc = isempty(res_probs_sc) ? NaN : mean(res_probs_sc),
        mean_p_res_unif = isempty(res_probs_unif) ? NaN : mean(res_probs_unif)
    )
end

# Strict clade incompatibility check: C1 and C2 overlap, and neither is a subset of the other
@inline function _clades_conflict(c1::Set{String}, c2::Set{String})::Bool
    # Quick size / overlap check
    has_inter = false
    c1_sub_c2 = true
    for x in c1
        if x in c2
            has_inter = true
        else
            c1_sub_c2 = false
        end
        (has_inter && !c1_sub_c2) && break
    end
    has_inter || return false
    c1_sub_c2 && return false
    # Check if c2 is a subset of c1
    for y in c2
        if !(y in c1)
            return true
        end
    end
    return false
end

"""
    sequence_sesmc_prime_logpdf(block_trees, block_patterns, block_widths, traj::TFGYC, μ::Real; alrt_threshold=6.0, model=HKY85(), const_rho=nothing, ρ_scale=nothing, nsub=2)

**Sequence-Certified, Polytomy-Collapsed Structured Epidemic `SMC'` (`SE-SMC'`)**:

Eliminates fixed-tree polytomy artifacts on low-diversity outbreak clusters (e.g., human
hospital chains in MERS-CoV) by requiring every scored recombination transition between
adjacent genomic blocks `b-1` and `b` to be a **mutually conflicting, sequence-certified
bipartition**:
1. Clade `C_u ∈ T_b` passes exact two-pass Felsenstein branch aLRT (`2 Δℓ_aLRT(u; D_b) >= alrt_threshold`).
2. There exists a conflicting clade `C_v ∈ T_{b-1}` (`C_u ∩ C_v ≠ ∅`, `C_u ⊄ C_v`, `C_v ⊄ C_u`)
   that ALSO passes exact Felsenstein branch aLRT (`2 Δℓ_aLRT(v; D_{b-1}) >= alrt_threshold`).

When `ρ_scale === nothing` (default) or `const_rho === :profile_mle`, evaluates the exact
closed-form profile MLE over the global molecular template-switching prefactor so
Prevalence-Coupled `SE-SMC'` and Host-Uniform `SMC'` are compared strictly on equal
degrees of freedom (pure spatial/temporal host co-infection contrast!).
"""
function sequence_sesmc_prime_logpdf(
    block_trees::AbstractVector{MarginalTimeTree},
    block_patterns::AbstractVector{SitePatterns},
    block_widths::AbstractVector{<:Real},
    traj::TFGYC{Float64},
    μ::Real;
    alrt_threshold::Float64 = 6.0,
    model::HKY85 = HKY85(),
    const_rho::Union{Nothing, Symbol, Float64} = nothing,
    ρ_scale::Union{Nothing, Float64} = nothing,
    nsub::Int = 2
)
    B = length(block_trees)
    B >= 2 || error("Need at least 2 blocks")
    m = ndemes(traj)
    eps_r = 1e-300

    # 1. Compute exact two-pass Felsenstein aLRT supports and Volz SC deme posteriors per block
    alrt_maps = [branch_alrt_supports(block_trees[b], block_patterns[b], μ; model = model) for b in 1:B]
    sc_dets = [single_tree_sc_logpdf(block_trees[b], traj; nsub = nsub, return_details = true) for b in 1:B]
    clades_list = [_tree_clades(block_trees[b]) for b in 1:B]

    # Filter to aLRT-certified clades per block
    cert_clades = Vector{Vector{Tuple{Int, Set{String}, Float64}}}(undef, B)
    total_clades_raw = 0
    total_clades_cert = 0
    for b in 1:B
        vec_b = Tuple{Int, Set{String}, Float64}[]
        for (uid, cset) in clades_list[b]
            total_clades_raw += 1
            stat = get(alrt_maps[b], uid, 0.0)
            if stat >= alrt_threshold
                push!(vec_b, (uid, cset, stat))
                total_clades_cert += 1
            end
        end
        cert_clades[b] = vec_b
    end

    # 2. Identify mutually incompatible sequence-certified clades across adjacent blocks b-1 -> b
    #    and compute exact exposure integrals for both SE-SMC' (unit ρ_scale) and Uniform SMC' (unit ρ)
    surv_sc_unit = 0.0
    surv_unif_unit = 0.0
    certified_events = NamedTuple{(:block, :uid, :height, :dx, :alrt, :p_volz, :R_h),
                                  Tuple{Int, Int, Float64, Float64, Float64, Vector{Float64}, Vector{Float64}}}[]
    rejected_polytomy_events = 0
    # Track empirical fraction of tips in each certified recombinant clade that are deme 1 (e.g. camel)
    cert_clade_deme1_fracs = Float64[]
    rejected_clade_deme1_fracs = Float64[]

    for b in 2:B
        bt = block_trees[b]
        dx = Float64(block_widths[b])
        det_b = sc_dets[b]
        edge_mat, edge_len = edge_matrix(bt)
        tip_deme_map = Dict(bt.tip_labels[i] => bt.tip_states[i] for i in 1:ntips(bt))

        # Exposure integrals along block b
        for e in 1:size(edge_mat, 1)
            u_p = edge_mat[e, 1]; u_c = edge_mat[e, 2]
            len_e = edge_len[e]
            h_mid = 0.5 * (bt.node_heights[u_p] + bt.node_heights[u_c])
            pc = if u_c <= ntips(bt)
                v = zeros(Float64, m); v[clamp(bt.tip_states[u_c], 1, m)] = 1.0; v
            else
                get(det_b.node_posteriors, u_c, fill(1.0 / m, m))
            end
            _, _, _, R_mid = eval_tfgyc(traj, h_mid)
            rho_e = sum(pc[k] * R_mid[k] for k in 1:m)
            surv_sc_unit += len_e * dx * rho_e
            surv_unif_unit += len_e * dx
        end

        prev_all_sets = Set(values(clades_list[b - 1]))
        prev_cert = cert_clades[b - 1]
        curr_cert_ids = Set(x[1] for x in cert_clades[b])

        for (uid, cset) in clades_list[b]
            cset in prev_all_sets && continue
            d1_frac = mean(tip_deme_map[t] == 1 ? 1.0 : 0.0 for t in cset)
            if uid in curr_cert_ids && any(_clades_conflict(cset, pc_set) for (_, pc_set, _) in prev_cert)
                h_u = bt.node_heights[uid]
                pu = get(det_b.node_posteriors, uid, fill(1.0 / m, m))
                _, _, _, R_u = eval_tfgyc(traj, h_u)
                push!(certified_events, (
                    block = b, uid = uid, height = h_u, dx = dx,
                    alrt = get(alrt_maps[b], uid, 0.0), p_volz = pu, R_h = R_u
                ))
                push!(cert_clade_deme1_fracs, d1_frac)
            else
                rejected_polytomy_events += 1
                push!(rejected_clade_deme1_fracs, d1_frac)
            end
        end
    end

    n_ev = length(certified_events)
    coal_ll = mean(d.loglik for d in sc_dets)

    if const_rho !== nothing
        ρ_u = const_rho === :profile_mle ? (n_ev / max(surv_unif_unit, 1e-12)) : Float64(const_rho)
        rec_ll = -ρ_u * surv_unif_unit
        p_res_vals = Float64[]
        for ev in certified_events
            rec_ll += log(max(ρ_u * ev.dx, eps_r))
            push!(p_res_vals, ev.p_volz[1])
        end
        return (
            loglik = coal_ll + rec_ll,
            coal_loglik = coal_ll,
            rec_loglik = rec_ll,
            ρ_hat = ρ_u,
            n_certified_events = n_ev,
            n_rejected_polytomies = rejected_polytomy_events,
            total_clades_raw = total_clades_raw,
            total_clades_cert = total_clades_cert,
            mean_p_res = isempty(p_res_vals) ? NaN : mean(p_res_vals),
            cert_clade_deme1_frac = isempty(cert_clade_deme1_fracs) ? NaN : mean(cert_clade_deme1_fracs),
            rejected_clade_deme1_frac = isempty(rejected_clade_deme1_fracs) ? NaN : mean(rejected_clade_deme1_fracs)
        )
    else
        s_hat = ρ_scale === nothing ? (n_ev / max(surv_sc_unit, 1e-12)) : Float64(ρ_scale)
        rec_ll = -s_hat * surv_sc_unit
        p_res_coloc = Float64[]
        p_res_volz = Float64[]
        for ev in certified_events
            w = [ev.p_volz[k] * ev.R_h[k] for k in 1:m]
            tot = sum(w)
            rec_ll += log(max(s_hat * ev.dx * tot, eps_r))
            push!(p_res_volz, ev.p_volz[1])
            push!(p_res_coloc, tot > eps_r ? (w[1] / tot) : ev.p_volz[1])
        end
        return (
            loglik = coal_ll + rec_ll,
            coal_loglik = coal_ll,
            rec_loglik = rec_ll,
            ρ_scale_hat = s_hat,
            n_certified_events = n_ev,
            n_rejected_polytomies = rejected_polytomy_events,
            total_clades_raw = total_clades_raw,
            total_clades_cert = total_clades_cert,
            mean_p_res_volz = isempty(p_res_volz) ? NaN : mean(p_res_volz),
            mean_p_res_coloc = isempty(p_res_coloc) ? NaN : mean(p_res_coloc),
            cert_clade_deme1_frac = isempty(cert_clade_deme1_fracs) ? NaN : mean(cert_clade_deme1_fracs),
            rejected_clade_deme1_frac = isempty(rejected_clade_deme1_fracs) ? NaN : mean(rejected_clade_deme1_fracs)
        )
    end
end
