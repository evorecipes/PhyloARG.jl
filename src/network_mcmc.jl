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
        # Root node: log-normal scaling above lo
        span = max(arg.nodes[u].height - lo, 1e-3)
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
    min_int_h = Inf
    max_tip_h = 0.0
    n_int = 0
    for n in arg.nodes
        if n.kind == NODE_SAMPLE
            max_tip_h = max(max_tip_h, n.height)
        else
            n_int += 1
            min_int_h = min(min_int_h, n.height)
        end
    end
    n_int == 0 && return (nothing, 0.0)
    # Shift-scale above max_tip_h so heterochronous tips never invert
    new_nodes = Vector{ARGNode}(undef, length(arg.nodes))
    for (i, n) in enumerate(arg.nodes)
        if n.kind == NODE_SAMPLE
            new_nodes[i] = n
        else
            nh = max_tip_h + s * (n.height - max_tip_h)
            nh > max_tip_h || return (nothing, 0.0)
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

# Find all removable `(reassort_node_id, drop_parent_edge_idx, keep_parent_edge_idx)` triples:
# specifically, where the drop parent edge attaches directly to a coalescence node `u_drop`
# whose OTHER child does not equal `rec_node_id` (or even if it does, collapsing cleanly!)
function _removable_reassortments(arg::ReassortmentARG)
    in_e, _ = _arg_adjacency(arg)
    triples = Tuple{Int, Int, Int}[]
    for n in arg.nodes
        n.kind == NODE_REASSORTMENT || continue
        inc_idxs = Int[i for (i, e) in enumerate(arg.edges) if e.child == n.id]
        length(inc_idxs) == 2 || continue
        e1_idx, e2_idx = inc_idxs[1], inc_idxs[2]
        if arg.nodes[arg.edges[e1_idx].parent].kind == NODE_COALESCENCE
            push!(triples, (n.id, e1_idx, e2_idx))
        end
        if arg.nodes[arg.edges[e2_idx].parent].kind == NODE_COALESCENCE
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

function _propose_add_reassortment(arg::ReassortmentARG, rng::AbstractRNG; λ_prop::Float64 = 0.25)
    add_idxs = _addable_edges(arg)
    isempty(add_idxs) && return (nothing, 0.0)
    n_add = length(add_idxs)
    e_idx = add_idxs[rand(rng, 1:n_add)]
    e = arg.edges[e_idx]

    hc = arg.nodes[e.child].height
    hp = arg.nodes[e.parent].height
    L_e = hp - hc
    h_rec = hc + rand(rng) * L_e

    # Choose random ordered non-trivial split (m_stay, m_move)
    m_a, m_b = _draw_nontrivial_split(e.mask, rng)
    m_stay, m_move = rand(rng, Bool) ? (m_a, m_b) : (m_b, m_a)
    n_splits = (1 << count_ones(e.mask)) - 2

    # Propose reattachment height h_coal > h_rec
    dh = randexp(rng) / λ_prop
    h_coal = h_rec + dh
    log_q_dh = log(λ_prop) - λ_prop * dh

    # Find all edges spanning h_coal (or root stem if h_coal > root_h)
    root_h = arg_height(arg)
    in_e_orig, _ = _arg_adjacency(arg)
    root_id = findfirst(u -> isempty(in_e_orig[u]), 1:length(arg.nodes))

    if h_coal < root_h
        targ_idxs = Int[i for (i, ed) in enumerate(arg.edges)
                        if i != e_idx && arg.nodes[ed.child].height < h_coal && arg.nodes[ed.parent].height > h_coal]
        isempty(targ_idxs) && return (nothing, 0.0)
        n_targ = length(targ_idxs)
        t_idx = targ_idxs[rand(rng, 1:n_targ)]
    else
        n_targ = 1
        t_idx = 0 # attach above current root!
    end

    # Build modified raw graph
    raw_nodes = copy(arg.nodes)
    raw_edges = copy(arg.edges)
    edge_masks = UInt64[ed.mask for ed in raw_edges]

    r_id = length(raw_nodes) + 1
    u_id = length(raw_nodes) + 2
    push!(raw_nodes, ARGNode(r_id, NODE_REASSORTMENT, arg.max_sample_time - h_rec, h_rec, 1, e.mask, m_stay, m_move, ""))
    push!(raw_nodes, ARGNode(u_id, NODE_COALESCENCE, arg.max_sample_time - h_coal, h_coal, 1, UInt64(0), UInt64(0), UInt64(0), ""))

    # 1. Replace e = (p -> c, M_e) with (p -> r, m_stay) and (r -> c, M_e)
    raw_edges[e_idx] = ARGEdge(e.parent, r_id, m_stay, hp - h_rec)
    edge_masks[e_idx] = m_stay
    # Strip m_move upward from e.parent!
    _strip_bits_upward!(edge_masks, raw_edges, raw_nodes, e.parent, m_move)
    push!(raw_edges, ARGEdge(r_id, e.child, e.mask, h_rec - hc))
    push!(edge_masks, e.mask)

    # 2. Attach (u_id -> r_id, m_move) onto target edge t_idx (or above root)
    if t_idx > 0
        et = raw_edges[t_idx]
        mt_orig = edge_masks[t_idx]
        mt_orig == UInt64(0) && return (nothing, 0.0)
        raw_edges[t_idx] = ARGEdge(et.parent, u_id, mt_orig | m_move, raw_nodes[et.parent].height - h_coal)
        edge_masks[t_idx] = mt_orig | m_move
        push!(raw_edges, ARGEdge(u_id, et.child, mt_orig, h_coal - raw_nodes[et.child].height))
        push!(edge_masks, mt_orig)
        push!(raw_edges, ARGEdge(u_id, r_id, m_move, h_coal - h_rec))
        push!(edge_masks, m_move)
        # Propagate m_move upward from et.parent!
        _add_bits_upward!(edge_masks, raw_edges, et.parent, m_move)
    else
        # New grand root u_id above root_id: edge carries exact union of remaining children of root_id
        root_child_m = UInt64(0)
        for (i, ed) in enumerate(raw_edges)
            if ed.parent == root_id
                root_child_m |= edge_masks[i]
            end
        end
        root_child_m == UInt64(0) && return (nothing, 0.0)
        push!(raw_edges, ARGEdge(u_id, root_id, root_child_m, h_coal - root_h))
        push!(edge_masks, root_child_m)
        push!(raw_edges, ARGEdge(u_id, r_id, m_move, h_coal - h_rec))
        push!(edge_masks, m_move)
    end

    # Sync updated masks into raw_edges and canonicalize
    final_raw_edges = ARGEdge[
        ARGEdge(raw_edges[i].parent, raw_edges[i].child, edge_masks[i], raw_edges[i].length)
        for i in eachindex(raw_edges)
    ]
    new_arg = _canonicalize_arg(arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time, raw_nodes, final_raw_edges)
    new_arg === nothing && return (nothing, 0.0)
    nreassortments(new_arg) == nreassortments(arg) + 1 || return (nothing, 0.0)

    # Exact reverse-jump Hastings ratio (q_rev / q_fwd)
    n_rem_new = length(_removable_reassortments(new_arg))
    n_rem_new > 0 || return (nothing, 0.0)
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
    h_rec = arg.nodes[r_id].height
    h_coal = arg.nodes[e_drop.parent].height
    dh = h_coal - h_rec
    dh > 0.0 || return (nothing, 0.0)

    raw_nodes = copy(arg.nodes)
    raw_edges = copy(arg.edges)
    edge_masks = UInt64[ed.mask for ed in raw_edges]

    # 1. Remove drop edge (u_drop -> r_id) and strip m_drop upward from u_drop
    edge_masks[drop_idx] = UInt64(0)
    _strip_bits_upward!(edge_masks, raw_edges, raw_nodes, e_drop.parent, m_drop)

    # 2. Merge m_drop onto keep edge (p_keep -> r_id) and propagate upward from p_keep
    edge_masks[keep_idx] |= m_drop
    _add_bits_upward!(edge_masks, raw_edges, e_keep.parent, m_drop)

    final_raw_edges = ARGEdge[
        ARGEdge(raw_edges[i].parent, raw_edges[i].child, edge_masks[i], raw_edges[i].length)
        for i in eachindex(raw_edges)
    ]
    new_arg = _canonicalize_arg(arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time, raw_nodes, final_raw_edges)
    new_arg === nothing && return (nothing, 0.0)
    nreassortments(new_arg) == nreassortments(arg) - 1 || return (nothing, 0.0)

    # Reverse move probability: Add on the merged edge carrying (e_keep.mask | m_drop)
    n_add_new = length(_addable_edges(new_arg))
    n_add_new > 0 || return (nothing, 0.0)
    # Length of merged edge spanning h_rec in new_arg
    L_merged = arg.nodes[e_keep.parent].height - arg.nodes[arg.edges[findfirst(ed -> ed.parent == r_id, arg.edges)].child].height
    L_merged > 1e-9 || return (nothing, 0.0)
    n_splits = (1 << count_ones(e_keep.mask | m_drop)) - 2

    root_h_new = arg_height(new_arg)
    n_targ_new = h_coal < root_h_new ? max(1, count(ed -> new_arg.nodes[ed.child].height < h_coal && new_arg.nodes[ed.parent].height > h_coal, new_arg.edges) - 1) : 1
    log_q_dh = log(λ_prop) - λ_prop * dh

    log_q_fwd = -log(n_rem)
    log_q_rev = -log(n_add_new) - log(L_merged) - log(n_splits) + log_q_dh - log(n_targ_new)
    return (new_arg, log_q_rev - log_q_fwd)
end

# ------------------------------------------------------------------------------
# Main Joint Sequence-to-ARG MCMC Driver
# ------------------------------------------------------------------------------

"""
    run_joint_arg_mcmc(init_arg, seg_patterns, model_builder, logprior_fn, θ_init, μ_init; nsteps=2000, burnin=500, thin=5, ...)

Run a joint Bayesian Metropolis–Hastings sampler over `(ReassortmentARG, θ, μ)` targeting
the exact joint posterior:

    p(ARG, θ, μ | D_1..D_S) ∝ [∏_s p(D_s | T_s(ARG), μ)] * p_ReassortSC(ARG | θ) * p(θ, μ)

- Pass `seg_patterns = nothing` for **prior-only MCMC** (exact operator calibration test!).
- Pass `fix_μ = true` to hold the substitution rate `μ` fixed, or `fix_μ = false` to infer
  `log μ` jointly with the ARG and epidemic parameters `θ`.
- Pass `const_rho_mode = true` to run matched constant-rate `CoalRe` MCMC for direct comparison.
"""
function run_joint_arg_mcmc(
    init_arg::ReassortmentARG,
    seg_patterns::Union{Nothing, AbstractVector{SitePatterns}},
    model_builder::Function,
    logprior_fn::Function,
    θ_init::AbstractVector{<:Real},
    μ_init::Real = 1e-3;
    model::HKY85 = HKY85(),
    nsteps::Int = 1500,
    burnin::Int = 500,
    thin::Int = 5,
    nsub::Int = 2,
    param_step::Float64 = 0.08,
    μ_step::Float64 = 0.05,
    λ_prop::Float64 = 0.25,
    fix_μ::Bool = true,
    const_rho_mode::Bool = false,
    rng::AbstractRNG = Random.default_rng()
)
    arg = init_arg
    θ = Float64.(collect(θ_init))
    d = length(θ)
    log_μ = log(Float64(μ_init))
    log_ρ = log(0.05) # only used if const_rho_mode == true

    function _eval_arg_prior(a::ReassortmentARG, θ_v::Vector{Float64}, lρ::Float64)
        tr = model_builder(θ_v)
        return const_rho_mode ? constant_coalre_logpdf(a, tr, exp(lρ); nsub = nsub) :
                                reassort_sc_logpdf(a, tr; nsub = nsub)
    end

    _eval_seq(a::ReassortmentARG, lμ::Float64) =
        seg_patterns === nothing ? 0.0 : arg_sequence_loglik(a, seg_patterns, exp(lμ); model = model)

    ll_seq = _eval_seq(arg, log_μ)
    ll_arg = _eval_arg_prior(arg, θ, log_ρ)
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

    acc_counts = Dict(:slide => 0, :scale => 0, :add => 0, :rem => 0, :param => 0)
    prop_counts = Dict(:slide => 0, :scale => 0, :add => 0, :rem => 0, :param => 0)
    save_i = 0

    for step in 1:nsteps
        u_op = rand(rng)

        if u_op < 0.30
            # Operator 1: Internal node height slide
            prop_counts[:slide] += 1
            arg_p, log_hr = _propose_node_slide(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ)
                ll_arg_p = isfinite(ll_seq_p) ? _eval_arg_prior(arg_p, θ, log_ρ) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:slide] += 1
                end
            end

        elseif u_op < 0.42
            # Operator 2: Global height scale
            prop_counts[:scale] += 1
            arg_p, log_hr = _propose_global_scale(arg, rng)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ)
                ll_arg_p = isfinite(ll_seq_p) ? _eval_arg_prior(arg_p, θ, log_ρ) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:scale] += 1
                end
            end

        elseif u_op < 0.60
            # Operator 3a: Add Reassortment
            prop_counts[:add] += 1
            arg_p, log_hr = _propose_add_reassortment(arg, rng; λ_prop = λ_prop)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ)
                ll_arg_p = isfinite(ll_seq_p) ? _eval_arg_prior(arg_p, θ, log_ρ) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:add] += 1
                end
            end

        elseif u_op < 0.78
            # Operator 3b: Remove Reassortment
            prop_counts[:rem] += 1
            arg_p, log_hr = _propose_remove_reassortment(arg, rng; λ_prop = λ_prop)
            if arg_p !== nothing
                ll_seq_p = _eval_seq(arg_p, log_μ)
                ll_arg_p = isfinite(ll_seq_p) ? _eval_arg_prior(arg_p, θ, log_ρ) : -Inf
                log_α = (ll_seq_p + ll_arg_p) - (ll_seq + ll_arg) + log_hr
                if isfinite(log_α) && log(rand(rng)) < log_α
                    arg = arg_p; ll_seq = ll_seq_p; ll_arg = ll_arg_p
                    acc_counts[:rem] += 1
                end
            end

        else
            # Operator 4: Epidemic parameters θ (+ optional clock log_μ & const log_ρ)
            prop_counts[:param] += 1
            θ_p = copy(θ)
            j_idx = rand(rng, 1:d)
            θ_p[j_idx] += randn(rng) * param_step
            lμ_p = fix_μ ? log_μ : (log_μ + randn(rng) * μ_step)
            lρ_p = const_rho_mode ? (log_ρ + randn(rng) * 0.15) : log_ρ

            lp_p = Float64(logprior_fn(θ_p))
            if isfinite(lp_p)
                ll_seq_p = fix_μ ? ll_seq : _eval_seq(arg, lμ_p)
                ll_arg_p = try
                    _eval_arg_prior(arg, θ_p, lρ_p)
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
        accept_rates = acc_rates,
        accept_counts = acc_counts,
        proposal_counts = prop_counts
    )
end
