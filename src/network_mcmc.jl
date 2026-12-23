# ==============================================================================
# network_mcmc.jl
# Joint Sequence-to-ARG Bayesian MCMC with CoalRe-style reversible-jump network
# operators (Node Height Slide, Global Scale, Reversible Add/Remove Reassortment
# with exact SPR segment rerouting & Hastings ratio, and Joint Epidemic + Clock
# Parameter Updates) targeting:
#   p(ARG, θ, μ | D_1..D_S) ∝ [∏_s p(D_s | T_s(ARG), μ)] * p_ReassortSC(ARG | θ) * p(θ, μ)
# ==============================================================================

"""
    tree_to_shared_arg(tree::MarginalTimeTree, nsegments::Int; demes=["I"]) -> ReassortmentARG

Construct a reassortment-free (`nreassortments == 0`) initial `ReassortmentARG` in which
all `nsegments` segments share the topology and node heights of `tree`. Ideal neutral
starting point for testing whether `run_joint_arg_mcmc` discovers true reassortments
purely from multi-segment sequence alignments!
"""
function tree_to_shared_arg(
    tree::MarginalTimeTree,
    nsegments::Int;
    demes::Vector{String} = ["I"]
)::ReassortmentARG
    nt = ntips(tree)
    ntot = ntotal_nodes(tree)
    full_m = full_segment_mask(nsegments)
    nodes = Vector{ARGNode}(undef, ntot)
    for u in 1:ntot
        if u <= nt
            nodes[u] = ARGNode(u, NODE_SAMPLE, tree.node_times[u], tree.node_heights[u],
                               max(1, tree.tip_states[u]), full_m, tree.tip_labels[u])
        else
            nodes[u] = ARGNode(u, NODE_COALESCENCE, tree.node_times[u], tree.node_heights[u],
                               1, full_m, "")
        end
    end
    nedges = size(tree.edge, 1)
    edges = Vector{ARGEdge}(undef, nedges)
    for e in 1:nedges
        edges[e] = ARGEdge(tree.edge[e, 1], tree.edge[e, 2], full_m, tree.edge_length[e])
    end
    return ReassortmentARG(
        nsegments, ["seg_$s" for s in 1:nsegments], demes,
        tree.max_sample_time, root_height(tree), nodes, edges
    )
end

# ------------------------------------------------------------------------------
# Graph Cleaning & Canonical Mask-Propagation Helper for Surgical ARG Moves
# ------------------------------------------------------------------------------

# Given raw nodes & edges after a surgical reassortment add/remove, rebuild exact masks
# bottom-up from tips, prune any edges with mask == 0, collapse any unary internal nodes,
# and reindex node IDs compactly (keeping tips 1:ns intact!). Returns `nothing` if invalid.
function _canonicalize_arg(
    nseg::Int,
    seg_names::Vector{String},
    demes::Vector{String},
    t_max::Float64,
    raw_nodes::Vector{ARGNode},
    raw_edges::Vector{ARGEdge}
)::Union{Nothing, ReassortmentARG}
    nn = length(raw_nodes)
    # Build mutable edge list (parent, child, mask)
    edge_list = Tuple{Int, Int, UInt64}[(e.parent, e.child, e.mask) for e in raw_edges if e.mask != UInt64(0)]

    # Verify strict height ordering & no self-loops
    for (p, c, _) in edge_list
        p == c && return nothing
        raw_nodes[p].height > raw_nodes[c].height + 1e-12 || return nothing
    end

    # Iteratively prune unary non-sample nodes and degree-0 internal nodes
    changed = true
    iter = 0
    while changed && iter < 200
        changed = false
        iter += 1
        in_e = [Int[] for _ in 1:nn]   # parent -> u
        out_e = [Int[] for _ in 1:nn]  # u -> child
        for (ei, (p, c, m)) in enumerate(edge_list)
            m == UInt64(0) && continue
            push!(out_e[p], ei)
            push!(in_e[c], ei)
        end

        for u in 1:nn
            raw_nodes[u].kind == NODE_SAMPLE && continue
            inc = in_e[u]
            out = out_e[u]
            if isempty(inc) && isempty(out)
                continue
            elseif isempty(out)
                # Dangling internal node with no children -> drop incoming edges
                for ei in inc
                    edge_list[ei] = (edge_list[ei][1], edge_list[ei][2], UInt64(0))
                end
                changed = true
                break
            elseif length(out) == 1 && length(inc) == 1
                # Unary pass-through node! Contract (p -> u, m1) and (u -> c, m2) into (p -> c, m2)
                e_up = edge_list[inc[1]]
                e_dn = edge_list[out[1]]
                p_new = e_up[1]
                c_new = e_dn[2]
                m_new = e_dn[3]
                edge_list[inc[1]] = (e_up[1], e_up[2], UInt64(0))
                edge_list[out[1]] = (e_dn[1], e_dn[2], UInt64(0))
                push!(edge_list, (p_new, c_new, m_new))
                changed = true
                break
            elseif length(out) == 1 && isempty(inc)
                # Unary stem above root -> drop edge
                edge_list[out[1]] = (edge_list[out[1]][1], edge_list[out[1]][2], UInt64(0))
                changed = true
                break
            elseif length(out) == 2 && length(inc) == 0 && raw_nodes[u].kind == NODE_REASSORTMENT
                return nothing
            end
        end
        filter!(x -> x[3] != UInt64(0), edge_list)
    end

    # Merge any duplicate parallel edges (same parent & child) into one edge with union mask
    # Wait: if a reassortment node's two parent edges immediately coalesce at the SAME node,
    # keeping them distinct is valid ONLY if we don't collapse them; otherwise parallel edges
    # from a coalescence node cannot happen.
    # Recompute exact connectivity and bottom-up masks!
    in_e = [Int[] for _ in 1:nn]
    out_e = [Int[] for _ in 1:nn]
    for (ei, (p, c, _)) in enumerate(edge_list)
        push!(out_e[p], ei)
        push!(in_e[c], ei)
    end

    used = falses(nn)
    for u in 1:nn
        if raw_nodes[u].kind == NODE_SAMPLE || !isempty(in_e[u]) || !isempty(out_e[u])
            used[u] = true
        end
    end

    # Check every kept internal node has valid degree and exact segment conservation
    kept_samples = Int[u for u in 1:nn if raw_nodes[u].kind == NODE_SAMPLE]
    kept_internals = Int[u for u in 1:nn if used[u] && raw_nodes[u].kind != NODE_SAMPLE]
    old_to_new = Dict{Int, Int}()
    new_nodes = ARGNode[]
    for (i, u) in enumerate(kept_samples)
        old_to_new[u] = i
        nd = raw_nodes[u]
        push!(new_nodes, ARGNode(i, NODE_SAMPLE, nd.time, nd.height, nd.deme, nd.mask, UInt64(0), UInt64(0), nd.label))
    end
    for (j, u) in enumerate(kept_internals)
        nid = length(kept_samples) + j
        old_to_new[u] = nid
        nd = raw_nodes[u]
        inc = in_e[u]
        out = out_e[u]
        if length(out) == 2 && length(inc) <= 1
            m_u = edge_list[out[1]][3] | edge_list[out[2]][3]
            push!(new_nodes, ARGNode(nid, NODE_COALESCENCE, nd.time, nd.height, nd.deme, m_u, UInt64(0), UInt64(0), ""))
        elseif length(out) == 1 && length(inc) == 2
            m1 = edge_list[inc[1]][3]
            m2 = edge_list[inc[2]][3]
            mc = edge_list[out[1]][3]
            ((m1 & m2) == UInt64(0) && (m1 | m2) == mc && m1 != UInt64(0) && m2 != UInt64(0)) || return nothing
            push!(new_nodes, ARGNode(nid, NODE_REASSORTMENT, nd.time, nd.height, nd.deme, mc, m1, m2, ""))
        else
            return nothing
        end
    end

    new_edges = ARGEdge[]
    for (p, c, m) in edge_list
        pn = old_to_new[p]
        cn = old_to_new[c]
        len = new_nodes[pn].height - new_nodes[cn].height
        len > 0.0 || return nothing
        push!(new_edges, ARGEdge(pn, cn, m, len))
    end

    # Verify single grand root (1 node with in-degree 0 among non-samples) and every segment connected!
    in_deg = zeros(Int, length(new_nodes))
    for e in new_edges
        in_deg[e.child] += 1
    end
    roots = count(u -> in_deg[u] == 0, 1:length(new_nodes))
    roots == 1 || return nothing

    # Verify every segment forms a connected tree covering all samples
    arg_new = ReassortmentARG(
        nseg, copy(seg_names), copy(demes), t_max,
        maximum(n.height for n in new_nodes), new_nodes, new_edges
    )
    for s in 1:nseg
        try
            mt = marginal_tree(arg_new, s)
            ntips(mt) == length(kept_samples) || return nothing
        catch
            return nothing
        end
    end
    return arg_new
end

# ------------------------------------------------------------------------------
# Reversible Operator 1: Internal Node Height Slide
# ------------------------------------------------------------------------------

function _propose_node_slide(arg::ReassortmentARG, rng::AbstractRNG)
    in_e, out_e = _arg_adjacency(arg)
    internals = Int[n.id for n in arg.nodes if n.kind != NODE_SAMPLE]
    isempty(internals) && return (nothing, 0.0)
    u = internals[rand(rng, 1:length(internals))]

    lo = isempty(out_e[u]) ? 0.0 : maximum(arg.nodes[e.child].height for e in out_e[u])
    if isempty(in_e[u])
        # Root node: exact log-normal scaling above lo (no clamp -> exact reversibility)
        span = arg.nodes[u].height - lo
        span > 1e-12 || return (nothing, 0.0)
        z = randn(rng) * 0.25
        new_h = lo + span * exp(z)
        log_hr = z
    else
        hi = minimum(arg.nodes[e.parent].height for e in in_e[u])
        hi - lo > 1e-9 || return (nothing, 0.0)
        new_h = lo + rand(rng) * (hi - lo)
        log_hr = 0.0
    end

    new_nodes = copy(arg.nodes)
    old = new_nodes[u]
    new_nodes[u] = ARGNode(old.id, old.kind, arg.max_sample_time - new_h, new_h,
                           old.deme, old.mask, old.left_mask, old.right_mask, old.label)
    new_edges = ARGEdge[
        ARGEdge(e.parent, e.child, e.mask, new_nodes[e.parent].height - new_nodes[e.child].height)
        for e in arg.edges
    ]
    new_arg = ReassortmentARG(
        arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time,
        maximum(n.height for n in new_nodes), new_nodes, new_edges
    )
    return (new_arg, log_hr)
end

# ------------------------------------------------------------------------------
# Reversible Operator 2: Global Height Scale
# ------------------------------------------------------------------------------

function _propose_global_scale(arg::ReassortmentARG, rng::AbstractRNG; σ::Float64 = 0.08)
    z = randn(rng) * σ
    s = exp(z)
    n_int = count(n -> n.kind != NODE_SAMPLE, arg.nodes)
    n_int == 0 && return (nothing, 0.0)
    # Exact scale of all internal node heights relative to h = 0 (works for both isochronous
    # and heterochronous ARGs; rejects if any branch length becomes <= 0)
    new_nodes = Vector{ARGNode}(undef, length(arg.nodes))
    for (i, n) in enumerate(arg.nodes)
        if n.kind == NODE_SAMPLE
            new_nodes[i] = n
        else
            nh = s * n.height
            nh > 1e-12 || return (nothing, 0.0)
            new_nodes[i] = ARGNode(n.id, n.kind, arg.max_sample_time - nh, nh,
                                   n.deme, n.mask, n.left_mask, n.right_mask, n.label)
        end
    end
    new_edges = ARGEdge[]
    for e in arg.edges
        len = new_nodes[e.parent].height - new_nodes[e.child].height
        len > 1e-12 || return (nothing, 0.0)
        push!(new_edges, ARGEdge(e.parent, e.child, e.mask, len))
    end
    new_arg = ReassortmentARG(
        arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time,
        maximum(n.height for n in new_nodes), new_nodes, new_edges
    )
    return (new_arg, n_int * z)
end

# ------------------------------------------------------------------------------
# Reversible Operator 3: Topology-Changing Add / Remove Reassortment (CoalRe!)
# ------------------------------------------------------------------------------

# Find all edges that can be split by Add Reassortment (carrying >= 2 segments)
_addable_edges(arg::ReassortmentARG) = Int[i for (i, e) in enumerate(arg.edges) if count_ones(e.mask) >= 2 && e.length > 1e-8]

# Find all elementary removable `(reassort_node_id, drop_parent_edge_idx, keep_parent_edge_idx)`
# triples where `drop_parent` is a coalescence node DISTINCT from `keep_parent` (reassortment loops
# with identical parents are unreachable by elementary Add moves and excluded for exact reversibility).
function _removable_reassortments(arg::ReassortmentARG)
    triples = Tuple{Int, Int, Int}[]
    for n in arg.nodes
        n.kind == NODE_REASSORTMENT || continue
        inc_idxs = Int[i for (i, e) in enumerate(arg.edges) if e.child == n.id]
        length(inc_idxs) == 2 || continue
        e1_idx, e2_idx = inc_idxs[1], inc_idxs[2]
        p1 = arg.edges[e1_idx].parent
        p2 = arg.edges[e2_idx].parent
        p1 == p2 && continue
        if arg.nodes[p1].kind == NODE_COALESCENCE
            push!(triples, (n.id, e1_idx, e2_idx))
        end
        if arg.nodes[p2].kind == NODE_COALESCENCE
            push!(triples, (n.id, e2_idx, e1_idx))
        end
    end
    return triples
end

# Strip `bits` upward starting from edge index `start_edge_idx` until a node where the sibling
# child already carries those bits (returns updated edge list).
function _strip_bits_upward!(edge_masks::Vector{UInt64}, arg_edges::Vector{ARGEdge}, nodes::Vector{ARGNode},
                             start_node::Int, bits::UInt64)
    cur = start_node
    rem_bits = bits
    visited = Set{Int}()
    while rem_bits != UInt64(0) && !(cur in visited)
        push!(visited, cur)
        # Check children of `cur`: any bit still carried by another child of `cur` stops stripping!
        sib_mask = UInt64(0)
        for (i, e) in enumerate(arg_edges)
            if e.parent == cur
                sib_mask |= edge_masks[i]
            end
        end
        rem_bits &= ~sib_mask
        rem_bits == UInt64(0) && break
        # Strip `rem_bits` from incoming (upward) edge(s) of `cur`
        moved = false
        for (i, e) in enumerate(arg_edges)
            if e.child == cur && (edge_masks[i] & rem_bits) != UInt64(0)
                stripped = edge_masks[i] & rem_bits
                edge_masks[i] &= ~stripped
                cur = e.parent
                rem_bits = stripped
                moved = true
                break
            end
        end
        moved || break
    end
    return nothing
end

# Propagate `bits` upward from `start_node` along existing upward edges until root or meeting `bits`
function _add_bits_upward!(edge_masks::Vector{UInt64}, arg_edges::Vector{ARGEdge},
                           start_node::Int, bits::UInt64)
    cur = start_node
    rem_bits = bits
    visited = Set{Int}()
    while rem_bits != UInt64(0) && !(cur in visited)
        push!(visited, cur)
        moved = false
        for (i, e) in enumerate(arg_edges)
            if e.child == cur
                need = rem_bits & ~edge_masks[i]
                edge_masks[i] |= need
                cur = e.parent
                rem_bits = need
                moved = true
                break
            end
        end
        moved || break
    end
    return nothing
end

# Canonical unlabeled graph signature for exact RJMCMC involution verification `T(T(x, u)) == (x, u)`.
# Captures every node's `(kind, height, label)` and every edge's `(parent_key, child_key, mask)`,
# invariant to internal node ID renumbering while detecting ANY lost segment-routing decision!
function _arg_canonical_signature(arg::ReassortmentARG)
    @inline _qh(h::Float64) = round(Int64, h * 1e7)
    nkeys = [(Int(n.kind), _qh(n.height), n.label) for n in arg.nodes]
    esigs = [(nkeys[e.parent], nkeys[e.child], e.mask) for e in arg.edges]
    sort!(esigs)
    return esigs
end

# Deterministic surgical Remove of `(r_id, drop_idx, keep_idx)` without random choices
function _deterministic_remove_triple(arg::ReassortmentARG, r_id::Int, drop_idx::Int, keep_idx::Int)::Union{Nothing, ReassortmentARG}
    raw_nodes = copy(arg.nodes)
    raw_edges = copy(arg.edges)
    edge_masks = UInt64[ed.mask for ed in raw_edges]
    m_drop = arg.edges[drop_idx].mask
    edge_masks[drop_idx] = UInt64(0)
    _strip_bits_upward!(edge_masks, raw_edges, raw_nodes, arg.edges[drop_idx].parent, m_drop)
    edge_masks[keep_idx] |= m_drop
    _add_bits_upward!(edge_masks, raw_edges, arg.edges[keep_idx].parent, m_drop)
    final_raw_edges = ARGEdge[
        ARGEdge(raw_edges[i].parent, raw_edges[i].child, edge_masks[i], raw_edges[i].length)
        for i in eachindex(raw_edges)
    ]
    return _canonicalize_arg(arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time, raw_nodes, final_raw_edges)
end

# Deterministic surgical Add given exact `(e_idx, h_rec, m_stay, m_move, h_coal, t_idx)` (t_idx == 0 => above root)
function _deterministic_add_reassort(
    arg::ReassortmentARG,
    e_idx::Int,
    h_rec::Float64,
    m_stay::UInt64,
    m_move::UInt64,
    h_coal::Float64,
    t_idx::Int
)::Union{Nothing, ReassortmentARG}
    e = arg.edges[e_idx]
    hc = arg.nodes[e.child].height
    hp = arg.nodes[e.parent].height
    root_h = arg_height(arg)
    in_e_orig, _ = _arg_adjacency(arg)
    root_id = findfirst(u -> isempty(in_e_orig[u]), 1:length(arg.nodes))
    root_id === nothing && return nothing

    raw_nodes = copy(arg.nodes)
    raw_edges = copy(arg.edges)
    edge_masks = UInt64[ed.mask for ed in raw_edges]

    r_id = length(raw_nodes) + 1
    u_id = length(raw_nodes) + 2
    push!(raw_nodes, ARGNode(r_id, NODE_REASSORTMENT, arg.max_sample_time - h_rec, h_rec, 1, e.mask, m_stay, m_move, ""))
    push!(raw_nodes, ARGNode(u_id, NODE_COALESCENCE, arg.max_sample_time - h_coal, h_coal, 1, UInt64(0), UInt64(0), UInt64(0), ""))

    raw_edges[e_idx] = ARGEdge(e.parent, r_id, m_stay, hp - h_rec)
    edge_masks[e_idx] = m_stay
    _strip_bits_upward!(edge_masks, raw_edges, raw_nodes, e.parent, m_move)
    push!(raw_edges, ARGEdge(r_id, e.child, e.mask, h_rec - hc))
    push!(edge_masks, e.mask)

    if t_idx > 0
        et = raw_edges[t_idx]
        mt_orig = edge_masks[t_idx]
        mt_orig == UInt64(0) && return nothing
        raw_edges[t_idx] = ARGEdge(et.parent, u_id, mt_orig | m_move, raw_nodes[et.parent].height - h_coal)
        edge_masks[t_idx] = mt_orig | m_move
        push!(raw_edges, ARGEdge(u_id, et.child, mt_orig, h_coal - raw_nodes[et.child].height))
        push!(edge_masks, mt_orig)
        push!(raw_edges, ARGEdge(u_id, r_id, m_move, h_coal - h_rec))
        push!(edge_masks, m_move)
        _add_bits_upward!(edge_masks, raw_edges, et.parent, m_move)
    else
        root_child_m = UInt64(0)
        for (i, ed) in enumerate(raw_edges)
            if ed.parent == root_id
                root_child_m |= edge_masks[i]
            end
        end
        root_child_m == UInt64(0) && return nothing
        push!(raw_edges, ARGEdge(u_id, root_id, root_child_m, h_coal - root_h))
        push!(edge_masks, root_child_m)
        push!(raw_edges, ARGEdge(u_id, r_id, m_move, h_coal - h_rec))
        push!(edge_masks, m_move)
    end

    final_raw_edges = ARGEdge[
        ARGEdge(raw_edges[i].parent, raw_edges[i].child, edge_masks[i], raw_edges[i].length)
        for i in eachindex(raw_edges)
    ]
    return _canonicalize_arg(arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time, raw_nodes, final_raw_edges)
end

function _propose_add_reassortment(arg::ReassortmentARG, rng::AbstractRNG; λ_prop::Float64 = 0.25)
    add_idxs = _addable_edges(arg)
    isempty(add_idxs) && return (nothing, 0.0)
    n_add = length(add_idxs)
    e_idx = add_idxs[rand(rng, 1:n_add)]
    e = arg.edges[e_idx]

    hc = arg.nodes[e.child].height
    hp = arg.nodes[e.parent].height
    L_e = hp - hc
    L_e > 1e-8 || return (nothing, 0.0)
    h_rec = hc + rand(rng) * L_e

    # Choose random ordered non-trivial split (m_stay, m_move)
    m_a, m_b = _draw_nontrivial_split(e.mask, rng)
    m_stay, m_move = rand(rng, Bool) ? (m_a, m_b) : (m_b, m_a)
    n_splits = (1 << count_ones(e.mask)) - 2

    # Propose reattachment height h_coal > h_rec
    dh = randexp(rng) / λ_prop
    h_coal = h_rec + dh
    log_q_dh = log(λ_prop) - λ_prop * dh

    # Reject exact height collisions with existing nodes (zero-measure continuous event)
    root_h = arg_height(arg)
    any(n -> abs(n.height - h_coal) <= 1e-10 || abs(n.height - h_rec) <= 1e-10, arg.nodes) && return (nothing, 0.0)

    if h_coal < root_h
        targ_idxs = Int[i for (i, ed) in enumerate(arg.edges)
                        if i != e_idx && arg.nodes[ed.child].height < h_coal && arg.nodes[ed.parent].height > h_coal]
        isempty(targ_idxs) && return (nothing, 0.0)
        n_targ = length(targ_idxs)
        t_idx = targ_idxs[rand(rng, 1:n_targ)]
    else
        n_targ = 1
        t_idx = 0 # attach strictly above current root
    end

    new_arg = _deterministic_add_reassort(arg, e_idx, h_rec, m_stay, m_move, h_coal, t_idx)
    new_arg === nothing && return (nothing, 0.0)
    (nreassortments(new_arg) == nreassortments(arg) + 1 &&
     length(new_arg.nodes) == length(arg.nodes) + 2) || return (nothing, 0.0)

    # Exact RJMCMC involution verification T(T(x, u)) == (x, u):
    # locate the unique newly created removable triple (r_new, drop_edge, keep_edge) in new_arg
    # and verify deterministic removal reconstructs `arg` with identical canonical signature
    # (including all segment masks and upstream reassortment routing decisions!).
    rem_new = _removable_reassortments(new_arg)
    n_rem_new = length(rem_new)
    n_rem_new > 0 || return (nothing, 0.0)
    rev_triple = nothing
    for trp in rem_new
        r_cand, d_idx, k_idx = trp
        if abs(new_arg.nodes[r_cand].height - h_rec) <= 1e-9 &&
           abs(new_arg.nodes[new_arg.edges[d_idx].parent].height - h_coal) <= 1e-9 &&
           new_arg.edges[d_idx].mask == m_move &&
           new_arg.edges[k_idx].mask == m_stay
            rev_triple = trp
            break
        end
    end
    rev_triple === nothing && return (nothing, 0.0)
    recon_arg = _deterministic_remove_triple(new_arg, rev_triple[1], rev_triple[2], rev_triple[3])
    (recon_arg !== nothing && _arg_canonical_signature(recon_arg) == _arg_canonical_signature(arg)) ||
        return (nothing, 0.0)

    log_q_fwd = -log(n_add) - log(L_e) - log(n_splits) + log_q_dh - log(n_targ)
    log_q_rev = -log(n_rem_new)
    return (new_arg, log_q_rev - log_q_fwd)
end

function _propose_remove_reassortment(arg::ReassortmentARG, rng::AbstractRNG; λ_prop::Float64 = 0.25)
    rem_triples = _removable_reassortments(arg)
    isempty(rem_triples) && return (nothing, 0.0)
    n_rem = length(rem_triples)
    r_id, drop_idx, keep_idx = rem_triples[rand(rng, 1:n_rem)]

    e_drop = arg.edges[drop_idx]
    e_keep = arg.edges[keep_idx]
    m_drop = e_drop.mask
    m_keep = e_keep.mask
    h_rec = arg.nodes[r_id].height
    u_drop_id = e_drop.parent
    h_coal = arg.nodes[u_drop_id].height
    hp_keep = arg.nodes[e_keep.parent].height
    child_edge_idx = findfirst(ed -> ed.parent == r_id, arg.edges)
    child_edge_idx === nothing && return (nothing, 0.0)
    hc_orig = arg.nodes[arg.edges[child_edge_idx].child].height
    dh = h_coal - h_rec
    dh > 0.0 || return (nothing, 0.0)

    new_arg = _deterministic_remove_triple(arg, r_id, drop_idx, keep_idx)
    new_arg === nothing && return (nothing, 0.0)
    (nreassortments(new_arg) == nreassortments(arg) - 1 &&
     length(new_arg.nodes) == length(arg.nodes) - 2) || return (nothing, 0.0)

    # Reverse Add eligibility: merged edge must satisfy L_merged > 1e-8 (matching Add!)
    L_merged = hp_keep - hc_orig
    L_merged > 1e-8 || return (nothing, 0.0)
    add_new = _addable_edges(new_arg)
    n_add_new = length(add_new)
    n_add_new > 0 || return (nothing, 0.0)
    n_splits = (1 << count_ones(m_keep | m_drop)) - 2

    # Locate the exact merged edge in new_arg
    e_merged_idx = findfirst(
        i -> begin
            ed = new_arg.edges[i]
            abs(new_arg.nodes[ed.child].height - hc_orig) <= 1e-9 &&
            abs(new_arg.nodes[ed.parent].height - hp_keep) <= 1e-9 &&
            ed.mask == (m_keep | m_drop)
        end,
        add_new
    )
    e_merged_idx === nothing && return (nothing, 0.0)
    merged_edge_i = add_new[e_merged_idx]

    # Exact reverse target edge identification & count
    root_h_new = arg_height(new_arg)
    abs(h_coal - root_h_new) <= 1e-10 && return (nothing, 0.0)
    if h_coal < root_h_new
        targ_new = Int[i for (i, ed) in enumerate(new_arg.edges)
                       if i != merged_edge_i &&
                          new_arg.nodes[ed.child].height < h_coal &&
                          new_arg.nodes[ed.parent].height > h_coal]
        n_targ_new = length(targ_new)
        n_targ_new >= 1 || return (nothing, 0.0)
        # Identify the unique target edge whose re-split reconstructs `arg` identically!
        sig_orig = _arg_canonical_signature(arg)
        matched_t = 0
        for ti in targ_new
            recon = _deterministic_add_reassort(new_arg, merged_edge_i, h_rec, m_keep, m_drop, h_coal, ti)
            if recon !== nothing && _arg_canonical_signature(recon) == sig_orig
                matched_t = ti
                break
            end
        end
        matched_t > 0 || return (nothing, 0.0)
    else
        n_targ_new = 1
        recon = _deterministic_add_reassort(new_arg, merged_edge_i, h_rec, m_keep, m_drop, h_coal, 0)
        (recon !== nothing && _arg_canonical_signature(recon) == _arg_canonical_signature(arg)) ||
            return (nothing, 0.0)
    end

    log_q_dh = log(λ_prop) - λ_prop * dh
    log_q_fwd = -log(n_rem)
    log_q_rev = -log(n_add_new) - log(L_merged) - log(n_splits) + log_q_dh - log(n_targ_new)
    return (new_arg, log_q_rev - log_q_fwd)
end

# ------------------------------------------------------------------------------
# Reversible Operator 4: Matched Reassortment Loop Add / Remove (Exact Bijection)
# Ensures loop-containing ARGs (where both parents of a reassortment immediately
# re-coalesce at the same coalescence node) are accessible and reversible.
# ------------------------------------------------------------------------------

function _reassortment_loops(arg::ReassortmentARG)
    loops = Tuple{Int, Int, Int, Int}[] # (r_id, u_id, e1_idx, e2_idx)
    for n in arg.nodes
        n.kind == NODE_REASSORTMENT || continue
        inc_idxs = Int[i for (i, e) in enumerate(arg.edges) if e.child == n.id]
        length(inc_idxs) == 2 || continue
        p1 = arg.edges[inc_idxs[1]].parent
        p2 = arg.edges[inc_idxs[2]].parent
        if p1 == p2 && arg.nodes[p1].kind == NODE_COALESCENCE &&
           any(e -> e.child == p1, arg.edges)
            push!(loops, (n.id, p1, inc_idxs[1], inc_idxs[2]))
        end
    end
    return loops
end

function _propose_add_loop(arg::ReassortmentARG, rng::AbstractRNG)
    add_idxs = _addable_edges(arg)
    isempty(add_idxs) && return (nothing, 0.0)
    n_add = length(add_idxs)
    e_idx = add_idxs[rand(rng, 1:n_add)]
    e = arg.edges[e_idx]
    hc = arg.nodes[e.child].height
    hp = arg.nodes[e.parent].height
    L_e = hp - hc
    L_e > 1e-8 || return (nothing, 0.0)

    # Order statistics of 2 i.i.d. Uniform(hc, hp) draws: density 2 / L_e^2 on hc < h_rec < h_coal < hp
    u1 = hc + rand(rng) * L_e
    u2 = hc + rand(rng) * L_e
    h_rec, h_coal = u1 < u2 ? (u1, u2) : (u2, u1)
    (h_coal - h_rec > 1e-10 && h_rec - hc > 1e-10 && hp - h_coal > 1e-10) || return (nothing, 0.0)

    # Uniform unordered non-trivial split: 2^(|M_e|-1) - 1 choices
    m_a, m_b = _draw_nontrivial_split(e.mask, rng)
    n_unord = (1 << (count_ones(e.mask) - 1)) - 1

    raw_nodes = copy(arg.nodes)
    raw_edges = copy(arg.edges)
    r_id = length(raw_nodes) + 1
    u_id = length(raw_nodes) + 2
    push!(raw_nodes, ARGNode(r_id, NODE_REASSORTMENT, arg.max_sample_time - h_rec, h_rec, 1, e.mask, m_a, m_b, ""))
    push!(raw_nodes, ARGNode(u_id, NODE_COALESCENCE, arg.max_sample_time - h_coal, h_coal, 1, e.mask, UInt64(0), UInt64(0), ""))

    # Replace e = (p -> c, M) with (p -> u, M), (u -> r, m_a), (u -> r, m_b), (r -> c, M)
    raw_edges[e_idx] = ARGEdge(e.parent, u_id, e.mask, hp - h_coal)
    push!(raw_edges, ARGEdge(u_id, r_id, m_a, h_coal - h_rec))
    push!(raw_edges, ARGEdge(u_id, r_id, m_b, h_coal - h_rec))
    push!(raw_edges, ARGEdge(r_id, e.child, e.mask, h_rec - hc))

    new_arg = ReassortmentARG(
        arg.nsegments, copy(arg.segment_names), copy(arg.demes),
        arg.max_sample_time, arg.horizon_height, raw_nodes, raw_edges
    )
    n_loops_new = length(_reassortment_loops(new_arg))
    n_loops_new > 0 || return (nothing, 0.0)

    log_q_fwd = -log(n_add) + log(2.0) - 2.0 * log(L_e) - log(n_unord)
    log_q_rev = -log(n_loops_new)
    return (new_arg, log_q_rev - log_q_fwd)
end

function _propose_remove_loop(arg::ReassortmentARG, rng::AbstractRNG)
    loops = _reassortment_loops(arg)
    isempty(loops) && return (nothing, 0.0)
    n_loops = length(loops)
    r_id, u_id, e1_idx, e2_idx = loops[rand(rng, 1:n_loops)]

    up_idx = findfirst(e -> e.child == u_id, arg.edges)
    dn_idx = findfirst(e -> e.parent == r_id, arg.edges)
    (up_idx !== nothing && dn_idx !== nothing) || return (nothing, 0.0)

    p_id = arg.edges[up_idx].parent
    c_id = arg.edges[dn_idx].child
    M_e = arg.edges[dn_idx].mask
    L_merged = arg.nodes[p_id].height - arg.nodes[c_id].height
    L_merged > 1e-8 || return (nothing, 0.0)
    n_unord = (1 << (count_ones(M_e) - 1)) - 1
    n_unord >= 1 || return (nothing, 0.0)

    # Remove nodes r_id, u_id and edges {e1_idx, e2_idx, up_idx, dn_idx}; add (p_id -> c_id, M_e)
    drop_edges = Set((e1_idx, e2_idx, up_idx, dn_idx))
    raw_edges = ARGEdge[arg.edges[i] for i in eachindex(arg.edges) if !(i in drop_edges)]
    push!(raw_edges, ARGEdge(p_id, c_id, M_e, L_merged))
    new_arg = _canonicalize_arg(arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time, arg.nodes, raw_edges)
    new_arg === nothing && return (nothing, 0.0)
    length(new_arg.nodes) == length(arg.nodes) - 2 || return (nothing, 0.0)

    n_add_new = length(_addable_edges(new_arg))
    n_add_new > 0 || return (nothing, 0.0)
    log_q_fwd = -log(n_loops)
    log_q_rev = -log(n_add_new) + log(2.0) - 2.0 * log(L_merged) - log(n_unord)
    return (new_arg, log_q_rev - log_q_fwd)
end

# ------------------------------------------------------------------------------
# Reversible Operator 5: Exact Backbone Wide-Exchange (Subtree Swap)
# Swaps the children of two distinct coalescence edges carrying identical segment
# masks whose heights strictly permit both post-swap edges, with exact Hastings
# ratio `log(n_swap(G)) - log(n_swap(G'))`.
# ------------------------------------------------------------------------------

function _swappable_edge_pairs(arg::ReassortmentARG)::Vector{Tuple{Int, Int}}
    ne = length(arg.edges)
    # Build existing (parent, child) set to forbid duplicate parallel coalescence->reassortment edges
    children_of_node = [Set{Int}() for _ in 1:length(arg.nodes)]
    for e in arg.edges
        push!(children_of_node[e.parent], e.child)
    end
    pairs = Tuple{Int, Int}[]
    for i in 1:(ne - 1)
        e1 = arg.edges[i]
        arg.nodes[e1.parent].kind == NODE_COALESCENCE || continue
        hp1 = arg.nodes[e1.parent].height
        hc1 = arg.nodes[e1.child].height
        for j in (i + 1):ne
            e2 = arg.edges[j]
            e1.parent == e2.parent && continue
            e1.child == e2.child && continue
            e1.mask == e2.mask || continue
            arg.nodes[e2.parent].kind == NODE_COALESCENCE || continue
            hp2 = arg.nodes[e2.parent].height
            hc2 = arg.nodes[e2.child].height
            # Strict height ordering guarantees post-swap acyclicity & positive lengths
            (hc1 < hp2 - 1e-9 && hc2 < hp1 - 1e-9) || continue
            # Avoid creating duplicate child under same parent
            (e2.child in children_of_node[e1.parent] || e1.child in children_of_node[e2.parent]) && continue
            push!(pairs, (i, j))
        end
    end
    return pairs
end

function _propose_wide_exchange(arg::ReassortmentARG, rng::AbstractRNG)
    pairs = _swappable_edge_pairs(arg)
    isempty(pairs) && return (nothing, 0.0)
    n_swap = length(pairs)
    i, j = pairs[rand(rng, 1:n_swap)]
    e1 = arg.edges[i]
    e2 = arg.edges[j]
    new_edges = copy(arg.edges)
    new_edges[i] = ARGEdge(e1.parent, e2.child, e1.mask, arg.nodes[e1.parent].height - arg.nodes[e2.child].height)
    new_edges[j] = ARGEdge(e2.parent, e1.child, e2.mask, arg.nodes[e2.parent].height - arg.nodes[e1.child].height)
    new_arg = ReassortmentARG(
        arg.nsegments, copy(arg.segment_names), copy(arg.demes),
        arg.max_sample_time, arg.horizon_height, copy(arg.nodes), new_edges
    )
    # Verify every segment forms a single connected tree covering all samples
    ns = nsamples(arg)
    for s in 1:arg.nsegments
        try
            mt = marginal_tree(new_arg, s)
            ntips(mt) == ns || return (nothing, 0.0)
        catch
            return (nothing, 0.0)
        end
    end
    n_swap_new = length(_swappable_edge_pairs(new_arg))
    n_swap_new > 0 || return (nothing, 0.0)
    return (new_arg, log(n_swap) - log(n_swap_new))
end

# ------------------------------------------------------------------------------
# Reversible Operator 6: Exact Tip-Date Uncertainty Slide
# ------------------------------------------------------------------------------

function _propose_tip_date_slide(
    arg::ReassortmentARG,
    tip_height_bounds::Dict{Int, Tuple{Float64, Float64}},
    rng::AbstractRNG
)
    isempty(tip_height_bounds) && return (nothing, 0.0)
    t_ids = collect(keys(tip_height_bounds))
    u = t_ids[rand(rng, 1:length(t_ids))]
    (1 <= u <= length(arg.nodes) && arg.nodes[u].kind == NODE_SAMPLE) || return (nothing, 0.0)
    h_lo, h_hi = tip_height_bounds[u]
    inc_idx = findfirst(e -> e.child == u, arg.edges)
    inc_idx === nothing && return (nothing, 0.0)
    hp = arg.nodes[arg.edges[inc_idx].parent].height
    hi_eff = min(h_hi, hp)
    lo_eff = max(0.0, h_lo)
    hi_eff > lo_eff + 1e-12 || return (nothing, 0.0)
    new_h = lo_eff + rand(rng) * (hi_eff - lo_eff)
    (new_h > lo_eff && new_h < hp - 1e-12) || return (nothing, 0.0)

    new_nodes = copy(arg.nodes)
    old = new_nodes[u]
    new_nodes[u] = ARGNode(old.id, old.kind, arg.max_sample_time - new_h, new_h,
                           old.deme, old.mask, old.left_mask, old.right_mask, old.label)
    new_edges = copy(arg.edges)
    e = new_edges[inc_idx]
    new_edges[inc_idx] = ARGEdge(e.parent, e.child, e.mask, hp - new_h)
    new_arg = ReassortmentARG(
        arg.nsegments, copy(arg.segment_names), copy(arg.demes),
        arg.max_sample_time, arg.horizon_height, new_nodes, new_edges
    )
    # Uniform on [lo_eff, hi_eff] independent of old_h => exact log_hr == 0.0
    return (new_arg, 0.0)
end

# ------------------------------------------------------------------------------
# Exact Gradient-Based HMC-within-Gibbs Kernel for Epidemic Parameters θ
# ------------------------------------------------------------------------------

function _hmc_gibbs_step(
    logpost_θ::Function,
    θ_curr::Vector{Float64},
    lp_curr::Float64,
    step_size::Float64,
    nleapfrog::Int,
    rng::AbstractRNG
)::Tuple{Vector{Float64}, Float64, Float64, Bool}
    d = length(θ_curr)
    function _val_grad(x::Vector{Float64})
        any(v -> !isfinite(v) || abs(v) > 25.0, x) && return (-Inf, zeros(d))
        try
            val = Float64(logpost_θ(x))
            isfinite(val) || return (-Inf, zeros(d))
            g = ForwardDiff.gradient(logpost_θ, x)
            all(isfinite, g) || return (-Inf, zeros(d))
            return (val, g)
        catch
            return (-Inf, zeros(d))
        end
    end

    _, g0 = _val_grad(θ_curr)
    all(isfinite, g0) || return (θ_curr, lp_curr, 0.0, false)
    p0 = randn(rng, d)
    K0 = 0.5 * sum(abs2, p0)

    θ_p = copy(θ_curr)
    p_p = copy(p0)
    g_p = copy(g0)
    lp_p = lp_curr

    p_p .+= (0.5 * step_size) .* g_p
    for step in 1:nleapfrog
        θ_p .+= step_size .* p_p
        lp_p, g_p = _val_grad(θ_p)
        isfinite(lp_p) || return (θ_curr, lp_curr, 0.0, false)
        if step < nleapfrog
            p_p .+= step_size .* g_p
        end
    end
    p_p .+= (0.5 * step_size) .* g_p
    K_p = 0.5 * sum(abs2, p_p)
    log_α = (lp_p - K_p) - (lp_curr - K0)
    if isfinite(log_α) && log(rand(rng)) < log_α
        return (θ_p, lp_p, log_α, true)
    end
    return (θ_curr, lp_curr, log_α, false)
end

# ------------------------------------------------------------------------------
# Main Joint Sequence-to-ARG MCMC Driver
# ------------------------------------------------------------------------------

"""
    run_joint_arg_mcmc(init_arg, seg_patterns, model_builder, logprior_fn, θ_init, μ_init; nsteps=1500, burnin=500, thin=5, ...)

Run a joint Bayesian Metropolis–Hastings sampler over `(ReassortmentARG, θ, μ)` (and optional
relaxed-clock branch multipliers / uncertain tip heights) targeting the exact joint posterior:

    p(ARG, θ, μ | D_1..D_S) ∝ [∏_s p(D_s | T_s(ARG), μ)] * p_ReassortSC(ARG | θ) * p(θ, μ)

Key options:
- `seg_patterns = nothing`: **prior-only MCMC** (exact operator calibration test).
- `θ_sampler = :rw | :hmc`: single-coordinate random walk (`:rw`) or exact `ForwardDiff`
  **HMC-within-Gibbs** (`:hmc`, with `hmc_step_size`, `hmc_nleapfrog`) for epidemic `θ`.
- `ucln_clock::Union{Nothing, UCLNClock}`: enables Uncorrelated Lognormal relaxed molecular
  clock branch multipliers mapped deterministically via canonical marginal-tree branch order.
- `tip_height_bounds::Union{Nothing, Dict{Int, Tuple{Float64, Float64}}}`: samples uncertain
  tip heights uniformly within `[h_lo, min(h_hi, h_parent)]`.
- `use_particle_filter = true`: pseudo-marginal multi-deme ARG MCMC scoring `p(ARG | θ)` via
  [`reassort_sc_particle_logpdf`](@ref) (retaining the unbiased log-likelihood estimate).
- `fix_μ = false`: jointly infer `log μ` alongside `ARG` and `θ`.
- `const_rho_mode = true`: matched constant-rate `CoalRe` MCMC baseline.
"""
function run_joint_arg_mcmc(
    init_arg::ReassortmentARG,
    seg_patterns::Union{Nothing, AbstractVector{SitePatterns}},
    model_builder::Function,
    logprior_fn::Function,
    θ_init::AbstractVector{<:Real},
    μ_init::Real = 1e-3;
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    ucln_clock::Union{Nothing, UCLNClock} = nothing,
    tip_height_bounds::Union{Nothing, Dict{Int, Tuple{Float64, Float64}}} = nothing,
    θ_sampler::Symbol = :rw,
    hmc_step_size::Float64 = 0.05,
    hmc_nleapfrog::Int = 4,
    use_particle_filter::Bool = false,
    pf_nparticles::Int = 64,
    pf_occupancy_correction::Bool = false,
    nsteps::Int = 1500,
    burnin::Int = 500,
    thin::Int = 5,
    nsub::Int = 2,
    param_step::Float64 = 0.08,
    μ_step::Float64 = 0.05,
    ucln_step::Float64 = 0.15,
    λ_prop::Float64 = 0.25,
    fix_μ::Bool = true,
    const_rho_mode::Bool = false,
    include_survival_feedback::Bool = false,
    survival_feedback::Symbol = :none,
    rng::AbstractRNG = Random.default_rng()
)
    θ_sampler in (:rw, :hmc) || throw(ArgumentError("θ_sampler must be :rw or :hmc"))
    if θ_sampler === :hmc && use_particle_filter
        throw(ArgumentError("θ_sampler = :hmc cannot be combined with use_particle_filter = true (stochastic PF breaks Hamiltonian trajectory reversibility); use θ_sampler = :rw"))
    end
    if tip_height_bounds !== nothing
        for (u, (h_lo, h_hi)) in tip_height_bounds
            (1 <= u <= length(init_arg.nodes) && init_arg.nodes[u].kind == NODE_SAMPLE) ||
                throw(ArgumentError("tip_height_bounds key $u is not a valid sample node"))
            hu = init_arg.nodes[u].height
            (max(0.0, h_lo) <= hu <= h_hi) ||
                throw(ArgumentError("Initial tip $u height $hu lies outside tip_height_bounds [$h_lo, $h_hi]"))
        end
    end

    arg = init_arg
    θ = Float64.(collect(θ_init))
    d = length(θ)
    log_μ = log(ucln_clock === nothing ? Float64(μ_init) : ucln_clock.mean_rate)
    log_ρ = log(0.05) # only used if const_rho_mode == true

    # Optional fixed-dimension UCLN log-branch multipliers (2*ns - 2 per segment)
    nseg = nsegments(arg)
    nb_per_seg = 2 * nsamples(arg) - 2
    seg_log_rates = ucln_clock === nothing ? nothing :
        [fill(-0.5 * ucln_clock.sd_log^2, nb_per_seg) for _ in 1:nseg]
    lp_ucln = seg_log_rates === nothing ? 0.0 :
        sum(ucln_logprior(seg_log_rates[s], ucln_clock) for s in 1:nseg)

    function _eval_arg_prior(a::ReassortmentARG, θ_v, lρ::Float64)
        tr = model_builder(θ_v)
        if use_particle_filter
            return reassort_sc_particle_logpdf(
                a, tr; nparticles = pf_nparticles, nsub = nsub,
                const_rho = const_rho_mode ? exp(lρ) : nothing,
                occupancy_correction = pf_occupancy_correction, rng = rng
            ).loglik
        end
        return const_rho_mode ? constant_coalre_logpdf(a, tr, exp(lρ); nsub = nsub) :
                                reassort_sc_logpdf(a, tr; nsub = nsub,
                                                   include_survival_feedback = include_survival_feedback,
                                                   survival_feedback = survival_feedback)
    end

    _eval_seq(a::ReassortmentARG, lμ::Float64, slr) =
        seg_patterns === nothing ? 0.0 :
            arg_sequence_loglik(a, seg_patterns, exp(lμ); model = model, gamma = gamma,
                                seg_log_branch_rates = slr)

    ll_seq = _eval_seq(arg, log_μ, seg_log_rates)
    ll_arg = Float64(_eval_arg_prior(arg, θ, log_ρ))
    lp_par = Float64(logprior_fn(θ))
    (isfinite(ll_seq) && isfinite(ll_arg) && isfinite(lp_par)) ||
        error("Initial MCMC state has non-finite log-density (seq=$ll_seq, arg=$ll_arg, prior=$lp_par)")

    n_saved = (nsteps - burnin) ÷ thin
    θ_trace = Matrix{Float64}(undef, max(0, n_saved), d)
    μ_trace = Vector{Float64}(undef, max(0, n_saved))
    nrec_trace = Vector{Int}(undef, max(0, n_saved))
    height_trace = Vector{Float64}(undef, max(0, n_saved))
    ll_seq_trace = Vector{Float64}(undef, max(0, n_saved))
    ll_arg_trace = Vector{Float64}(undef, max(0, n_saved))

    acc_counts = Dict(:slide => 0, :scale => 0, :swap => 0, :add => 0, :rem => 0,
                      :loop_add => 0, :loop_rem => 0, :tip_date => 0, :clock => 0, :param => 0)
    prop_counts = Dict(:slide => 0, :scale => 0, :swap => 0, :add => 0, :rem => 0,
                       :loop_add => 0, :loop_rem => 0, :tip_date => 0, :clock => 0, :param => 0)
    save_i = 0

    for step in 1:nsteps
        u_op = rand(rng)

        if u_op < 0.22
            # Operator 1: Internal node height slide
            prop_counts[:slide] += 1
            arg_p, log_hr = _propose_node_slide(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:slide] += 1
                end
            end

        elseif u_op < 0.30
            # Operator 2: Global height scale
            prop_counts[:scale] += 1
            arg_p, log_hr = _propose_global_scale(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:scale] += 1
                end
            end

        elseif u_op < 0.40
            # Operator 3: Backbone Wide-Exchange (exact subtree swap)
            prop_counts[:swap] += 1
            arg_p, log_hr = _propose_wide_exchange(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:swap] += 1
                end
            end

        elseif u_op < 0.55
            # Operator 4a: Elementary Add Reassortment (exact involution verified)
            prop_counts[:add] += 1
            arg_p, log_hr = _propose_add_reassortment(arg, rng; λ_prop = λ_prop)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:add] += 1
                end
            end

        elseif u_op < 0.70
            # Operator 4b: Elementary Remove Reassortment (exact involution verified)
            prop_counts[:rem] += 1
            arg_p, log_hr = _propose_remove_reassortment(arg, rng; λ_prop = λ_prop)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:rem] += 1
                end
            end

        elseif u_op < 0.74
            # Operator 5a: Matched Reassortment Loop Add
            prop_counts[:loop_add] += 1
            arg_p, log_hr = _propose_add_loop(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:loop_add] += 1
                end
            end

        elseif u_op < 0.78
            # Operator 5b: Matched Reassortment Loop Remove
            prop_counts[:loop_rem] += 1
            arg_p, log_hr = _propose_remove_loop(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:loop_rem] += 1
                end
            end

        elseif u_op < 0.82 && tip_height_bounds !== nothing && !isempty(tip_height_bounds)
            # Operator 6: Uncertain Tip-Date Slide
            prop_counts[:tip_date] += 1
            arg_p, log_hr = _propose_tip_date_slide(arg, tip_height_bounds, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ, seg_log_rates)
                ll_arg_p = isfinite(ll_seq_p) ? Float64(_eval_arg_prior(arg_p, θ, log_ρ)) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:tip_date] += 1
                end
            end

        elseif u_op < 0.86 && seg_log_rates !== nothing && ucln_clock.sd_log > 0.0
            # Operator 7: Relaxed-Clock (UCLN) branch log-rate multiplier update
            prop_counts[:clock] += 1
            s_pick = rand(rng, 1:nseg)
            b_pick = rand(rng, 1:nb_per_seg)
            slr_p = [s == s_pick ? copy(seg_log_rates[s]) : seg_log_rates[s] for s in 1:nseg]
            slr_p[s_pick][b_pick] += randn(rng) * ucln_step
            lp_u_p = sum(ucln_logprior(slr_p[s], ucln_clock) for s in 1:nseg)
            ll_seq_p = _eval_seq(arg, log_μ, slr_p)
            log_α = (ll_seq_p + lp_u_p) - (ll_seq + lp_ucln)
            if isfinite(log_α) && log(rand(rng)) < log_α
                seg_log_rates = slr_p; ll_seq = ll_seq_p; lp_ucln = lp_u_p
                acc_counts[:clock] += 1
            end

        else
            # Operator 8: Epidemic parameters θ (+ optional clock log_μ & const log_ρ)
            prop_counts[:param] += 1
            if θ_sampler === :hmc && !const_rho_mode
                θ_new, lp_tot_new, _, accepted = _hmc_gibbs_step(
                    x -> _eval_arg_prior(arg, x, log_ρ) + logprior_fn(x),
                    θ, ll_arg + lp_par, hmc_step_size, hmc_nleapfrog, rng
                )
                if accepted
                    θ = θ_new
                    lp_par = Float64(logprior_fn(θ))
                    ll_arg = lp_tot_new - lp_par
                    acc_counts[:param] += 1
                end
                # Separate exact conditional MH step on log_μ when fix_μ == false
                if !fix_μ
                    lμ_p = log_μ + randn(rng) * μ_step
                    ll_seq_p = _eval_seq(arg, lμ_p, seg_log_rates)
                    log_α_μ = ll_seq_p - ll_seq
                    if isfinite(log_α_μ) && log(rand(rng)) < log_α_μ
                        log_μ = lμ_p; ll_seq = ll_seq_p
                    end
                end
            else
                θ_p = copy(θ)
                j_idx = rand(rng, 1:d)
                θ_p[j_idx] += randn(rng) * param_step
                lμ_p = fix_μ ? log_μ : (log_μ + randn(rng) * μ_step)
                lρ_p = const_rho_mode ? (log_ρ + randn(rng) * 0.15) : log_ρ

                lp_p = Float64(logprior_fn(θ_p))
                if isfinite(lp_p)
                    ll_seq_p = fix_μ ? ll_seq : _eval_seq(arg, lμ_p, seg_log_rates)
                    ll_arg_p = try
                        Float64(_eval_arg_prior(arg, θ_p, lρ_p))
                    catch
                        -Inf
                    end
                    log_α = (ll_seq_p + ll_arg_p + lp_p) - (ll_seq + ll_arg + lp_par)
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        θ = θ_p; log_μ = lμ_p; log_ρ = lρ_p
                        ll_seq = ll_seq_p; ll_arg = ll_arg_p; lp_par = lp_p
                        acc_counts[:param] += 1
                    end
                end
            end
        end

        if step > burnin && (step - burnin) % thin == 0
            save_i += 1
            if save_i <= n_saved
                @inbounds for j in 1:d
                    θ_trace[save_i, j] = θ[j]
                end
                μ_trace[save_i] = exp(log_μ)
                nrec_trace[save_i] = nreassortments(arg)
                height_trace[save_i] = arg_height(arg)
                ll_seq_trace[save_i] = ll_seq
                ll_arg_trace[save_i] = ll_arg
            end
        end
    end

    acc_rates = Dict(k => prop_counts[k] > 0 ? acc_counts[k] / prop_counts[k] : 0.0 for k in keys(acc_counts))
    return (
        final_arg = arg,
        θ_trace = θ_trace,
        μ_trace = μ_trace,
        nrec_trace = nrec_trace,
        height_trace = height_trace,
        ll_seq_trace = ll_seq_trace,
        ll_arg_trace = ll_arg_trace,
        seg_log_rates = seg_log_rates,
        accept_rates = acc_rates,
        accept_counts = acc_counts,
        proposal_counts = prop_counts
    )
end

# ------------------------------------------------------------------------------
# Parallel Tempering (Metropolis-Coupled) Joint Sequence-to-ARG MCMC
# ------------------------------------------------------------------------------

"""
    run_tempered_arg_mcmc(init_arg, seg_patterns, model_builder, logprior_fn, θ_init, μ_init; betas=[1.0, 0.5, 0.25, 0.1], swap_every=10, ...)

Metropolis-coupled (parallel-tempered) joint sequence-to-ARG MCMC over inverse-temperature
ladder `1.0 = β_1 > β_2 > … > β_M ≥ 0`. Chain `k` targets the tempered posterior
`π_k(ARG, θ, μ) ∝ p(D | ARG, μ)^{β_k} · p_ReassortSC(ARG | θ) · p(θ, μ)`, with exact
adjacent-chain state-swap acceptance `min(1, exp((β_k - β_{k+1})(ℓ_seq^{(k+1)} - ℓ_seq^{(k)})))`.

Returns the cold-chain (`β = 1`) trace together with per-pair `swap_accept_rates`.
"""
function run_tempered_arg_mcmc(
    init_arg::ReassortmentARG,
    seg_patterns::AbstractVector{SitePatterns},
    model_builder::Function,
    logprior_fn::Function,
    θ_init::AbstractVector{<:Real},
    μ_init::Real = 1e-3;
    betas::AbstractVector{<:Real} = [1.0, 0.5, 0.25, 0.1],
    swap_every::Int = 10,
    model::AbstractSubstitutionModel = HKY85(),
    gamma::Union{Nothing, DiscreteGamma} = nothing,
    θ_sampler::Symbol = :rw,
    hmc_step_size::Float64 = 0.05,
    hmc_nleapfrog::Int = 4,
    nsteps::Int = 1000,
    burnin::Int = 300,
    thin::Int = 5,
    nsub::Int = 2,
    param_step::Float64 = 0.08,
    μ_step::Float64 = 0.05,
    λ_prop::Float64 = 0.25,
    fix_μ::Bool = true,
    const_rho_mode::Bool = false,
    include_survival_feedback::Bool = false,
    survival_feedback::Symbol = :none,
    rng::AbstractRNG = Random.default_rng()
)
    βs = Float64.(collect(betas))
    nchains = length(βs)
    (nchains >= 2 && isapprox(βs[1], 1.0; atol = 1e-12) && all(i -> βs[i] > βs[i + 1] >= 0.0, 1:(nchains - 1))) ||
        throw(ArgumentError("betas must be strictly decreasing with betas[1] == 1.0 and >= 0"))

    d = length(θ_init)
    args = [init_arg for _ in 1:nchains]
    θs = [Float64.(collect(θ_init)) for _ in 1:nchains]
    lμs = fill(log(Float64(μ_init)), nchains)
    lρs = fill(log(0.05), nchains)

    _eval_arg(a, θv, lρ) = const_rho_mode ?
        constant_coalre_logpdf(a, model_builder(θv), exp(lρ); nsub = nsub) :
        reassort_sc_logpdf(a, model_builder(θv); nsub = nsub,
                           include_survival_feedback = include_survival_feedback,
                           survival_feedback = survival_feedback)
    _eval_seq(a, lμ) = arg_sequence_loglik(a, seg_patterns, exp(lμ); model = model, gamma = gamma)

    ll_seqs = [_eval_seq(args[k], lμs[k]) for k in 1:nchains]
    ll_args = [_eval_arg(args[k], θs[k], lρs[k]) for k in 1:nchains]
    lp_pars = [Float64(logprior_fn(θs[k])) for k in 1:nchains]

    n_saved = (nsteps - burnin) ÷ thin
    θ_trace = Matrix{Float64}(undef, max(0, n_saved), d)
    μ_trace = Vector{Float64}(undef, max(0, n_saved))
    nrec_trace = Vector{Int}(undef, max(0, n_saved))
    height_trace = Vector{Float64}(undef, max(0, n_saved))
    ll_seq_trace = Vector{Float64}(undef, max(0, n_saved))
    ll_arg_trace = Vector{Float64}(undef, max(0, n_saved))

    swap_props = zeros(Int, nchains - 1)
    swap_accs = zeros(Int, nchains - 1)
    save_i = 0

    for step in 1:nsteps
        for k in 1:nchains
            βk = βs[k]
            @inline _seq_delta(ls_p::Float64, ls_c::Float64) = βk == 0.0 ? 0.0 : βk * (ls_p - ls_c)
            u_op = rand(rng)
            if u_op < 0.22
                arg_p, log_hr = _propose_node_slide(args[k], rng)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif u_op < 0.30
                arg_p, log_hr = _propose_global_scale(args[k], rng)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif u_op < 0.40
                arg_p, log_hr = _propose_wide_exchange(args[k], rng)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif u_op < 0.56
                arg_p, log_hr = _propose_add_reassortment(args[k], rng; λ_prop = λ_prop)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif u_op < 0.72
                arg_p, log_hr = _propose_remove_reassortment(args[k], rng; λ_prop = λ_prop)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif u_op < 0.76
                arg_p, log_hr = _propose_add_loop(args[k], rng)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif u_op < 0.80
                arg_p, log_hr = _propose_remove_loop(args[k], rng)
                if arg_p !== nothing
                    ls_p = βk == 0.0 ? ll_seqs[k] : _eval_seq(arg_p, lμs[k])
                    la_p = (βk == 0.0 || isfinite(ls_p)) ? Float64(_eval_arg(arg_p, θs[k], lρs[k])) : -Inf
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + log_hr
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        args[k] = arg_p; ll_seqs[k] = βk == 0.0 ? _eval_seq(arg_p, lμs[k]) : ls_p; ll_args[k] = la_p
                    end
                end
            elseif θ_sampler === :hmc && !const_rho_mode && fix_μ
                θ_new, lp_tot_new, _, accepted = _hmc_gibbs_step(
                    x -> _eval_arg(args[k], x, lρs[k]) + logprior_fn(x),
                    θs[k], ll_args[k] + lp_pars[k], hmc_step_size, hmc_nleapfrog, rng
                )
                if accepted
                    θs[k] = θ_new
                    lp_pars[k] = Float64(logprior_fn(θ_new))
                    ll_args[k] = lp_tot_new - lp_pars[k]
                end
            else
                θ_p = copy(θs[k])
                θ_p[rand(rng, 1:d)] += randn(rng) * param_step
                lμ_p = fix_μ ? lμs[k] : (lμs[k] + randn(rng) * μ_step)
                lρ_p = const_rho_mode ? (lρs[k] + randn(rng) * 0.15) : lρs[k]
                lp_p = Float64(logprior_fn(θ_p))
                if isfinite(lp_p)
                    ls_p = (fix_μ || βk == 0.0) ? ll_seqs[k] : _eval_seq(args[k], lμ_p)
                    la_p = try _eval_arg(args[k], θ_p, lρ_p) catch; -Inf end
                    log_α = _seq_delta(ls_p, ll_seqs[k]) + (la_p - ll_args[k]) + (lp_p - lp_pars[k])
                    if isfinite(log_α) && log(rand(rng)) < log_α
                        θs[k] = θ_p; lμs[k] = lμ_p; lρs[k] = lρ_p
                        ll_seqs[k] = (!fix_μ && βk == 0.0) ? _eval_seq(args[k], lμ_p) : ls_p
                        ll_args[k] = la_p; lp_pars[k] = lp_p
                    end
                end
            end
        end

        # Propose random adjacent temperature swap
        if step % swap_every == 0
            k = rand(rng, 1:(nchains - 1))
            swap_props[k] += 1
            log_α_swap = if βs[k + 1] == 0.0 && !isfinite(ll_seqs[k + 1])
                -Inf
            else
                (βs[k] - βs[k + 1]) * (ll_seqs[k + 1] - ll_seqs[k])
            end
            if isfinite(log_α_swap) && log(rand(rng)) < log_α_swap
                args[k], args[k + 1] = args[k + 1], args[k]
                θs[k], θs[k + 1] = θs[k + 1], θs[k]
                lμs[k], lμs[k + 1] = lμs[k + 1], lμs[k]
                lρs[k], lρs[k + 1] = lρs[k + 1], lρs[k]
                ll_seqs[k], ll_seqs[k + 1] = ll_seqs[k + 1], ll_seqs[k]
                ll_args[k], ll_args[k + 1] = ll_args[k + 1], ll_args[k]
                lp_pars[k], lp_pars[k + 1] = lp_pars[k + 1], lp_pars[k]
                swap_accs[k] += 1
            end
        end

        if step > burnin && (step - burnin) % thin == 0
            save_i += 1
            if save_i <= n_saved
                @inbounds for j in 1:d
                    θ_trace[save_i, j] = θs[1][j]
                end
                μ_trace[save_i] = exp(lμs[1])
                nrec_trace[save_i] = nreassortments(args[1])
                height_trace[save_i] = arg_height(args[1])
                ll_seq_trace[save_i] = ll_seqs[1]
                ll_arg_trace[save_i] = ll_args[1]
            end
        end
    end

    swap_rates = [swap_props[k] > 0 ? swap_accs[k] / swap_props[k] : 0.0 for k in 1:(nchains - 1)]
    return (
        final_arg = args[1],
        θ_trace = θ_trace,
        μ_trace = μ_trace,
        nrec_trace = nrec_trace,
        height_trace = height_trace,
        ll_seq_trace = ll_seq_trace,
        ll_arg_trace = ll_arg_trace,
        betas = βs,
        swap_accept_rates = swap_rates
    )
end
