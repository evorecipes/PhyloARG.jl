# ==============================================================================
# arg.jl
# Core Ancestral Recombination / Reassortment Graph (ARG) types, UInt64 segment
# bitmask algebra, PhyloInterfaces.AbstractTimeTree marginal tree extraction,
# validation, and CoalRe-compatible extended Newick serialization.
# ==============================================================================

"""Abstract supertype for all Ancestral Recombination and Reassortment Graphs."""
abstract type AbstractPhyloARG end

"""Abstract supertype for segmented reassortment networks."""
abstract type AbstractReassortmentNetwork <: AbstractPhyloARG end

"""
    ARGNodeKind

Event type of a node in a `ReassortmentARG`:
- `NODE_SAMPLE`: sampled tip (in-degree 1, out-degree 0)
- `NODE_COALESCENCE`: two child lineages merge into one parent (in-degree ≤ 1, out-degree 2)
- `NODE_REASSORTMENT`: one child lineage splits into two parents via co-infection reassortment (in-degree 2, out-degree 1)
- `NODE_MIGRATION`: optional singleton deme-change node (in-degree ≤ 1, out-degree 1)
"""
@enum ARGNodeKind::UInt8 begin
    NODE_SAMPLE = 1
    NODE_COALESCENCE = 2
    NODE_REASSORTMENT = 3
    NODE_MIGRATION = 4
end

"""
    ARGNode

A node in a `ReassortmentARG`.

- `id`: 1-based node index
- `kind`: `ARGNodeKind`
- `time`: forward simulation/calendar time
- `height`: backward height from `max_sample_time` (`height = max_sample_time - time >= 0`)
- `deme`: integer deme index (`0` if unknown / unobserved for internal nodes)
- `mask`: `UInt64` bitmask of ancestral segments carried immediately below/at this node
- `label`: tip label (empty for internal nodes)
"""
struct ARGNode
    id::Int
    kind::ARGNodeKind
    time::Float64
    height::Float64
    deme::Int
    mask::UInt64
    left_mask::UInt64
    right_mask::UInt64
    label::String
end

ARGNode(id::Int, kind::ARGNodeKind, time::Float64, height::Float64, deme::Int, mask::UInt64, label::String) =
    ARGNode(id, kind, time, height, deme, mask, UInt64(0), UInt64(0), label)

"""
    ARGEdge

Directed edge from `parent` (earlier in forward time / higher backward height) to `child`
carrying the segment bitmask `mask` (non-zero subset of `1:nsegments`).
"""
struct ARGEdge
    parent::Int
    child::Int
    mask::UInt64
    length::Float64
end

"""
    ReassortmentARG <: AbstractReassortmentNetwork

Compact, pure-Julia segmented Ancestral Reassortment Graph supporting up to 64 segments
via zero-allocation `UInt64` bitmasks.

Convention matches `PhyloInterfaces.jl`:
- Forward calendar/simulation times increase toward the present (`node.time`).
- Backward heights increase into the past from `max_sample_time` (`node.height == max_sample_time - node.time`).
- Tips occupy node indices `1:nsamples`.
"""
struct ReassortmentARG <: AbstractReassortmentNetwork
    nsegments::Int
    segment_names::Vector{String}
    demes::Vector{String}
    max_sample_time::Float64
    horizon_height::Float64
    nodes::Vector{ARGNode}
    edges::Vector{ARGEdge}
end

ReassortmentARG(nsegments::Int, segment_names::Vector{String}, demes::Vector{String},
                max_sample_time::Float64, nodes::Vector{ARGNode}, edges::Vector{ARGEdge}) =
    ReassortmentARG(nsegments, segment_names, demes, max_sample_time,
                    isempty(nodes) ? 0.0 : maximum(n.height for n in nodes), nodes, edges)

"""Return bitmask with bits `1:nsegments` set."""
@inline full_segment_mask(nsegments::Int)::UInt64 =
    nsegments == 64 ? typemax(UInt64) : ((UInt64(1) << nsegments) - UInt64(1))

"""Return bitmask for single 1-based segment `s`."""
@inline segment_bit(s::Int)::UInt64 = UInt64(1) << (s - 1)

"""Number of segments represented by bitmask `m`."""
@inline nactive_segments(m::UInt64)::Int = count_ones(m)

"""Number of sampled tips in `arg`."""
nsamples(arg::ReassortmentARG) = count(n -> n.kind == NODE_SAMPLE, arg.nodes)

PhyloInterfaces.demes(arg::ReassortmentARG) = arg.demes
PhyloInterfaces.ndemes(arg::ReassortmentARG) = length(arg.demes)

"""Number of segments tracked by `arg`."""
nsegments(arg::ReassortmentARG) = arg.nsegments

"""Number of coalescence events in `arg`."""
ncoalescences(arg::ReassortmentARG) = count(n -> n.kind == NODE_COALESCENCE, arg.nodes)

"""Number of reassortment (co-infection splitting) events in `arg`."""
nreassortments(arg::ReassortmentARG) = count(n -> n.kind == NODE_REASSORTMENT, arg.nodes)

"""Backward heights of all reassortment events in `arg`."""
reassortment_heights(arg::ReassortmentARG) =
    Float64[n.height for n in arg.nodes if n.kind == NODE_REASSORTMENT]

"""Forward calendar/simulation times of all reassortment events in `arg`."""
reassortment_times(arg::ReassortmentARG) =
    Float64[n.time for n in arg.nodes if n.kind == NODE_REASSORTMENT]

"""Backward heights of all coalescence events in `arg`."""
coalescence_heights(arg::ReassortmentARG) =
    Float64[n.height for n in arg.nodes if n.kind == NODE_COALESCENCE]

"""Maximum backward height (grand MRCA height) of `arg`."""
arg_height(arg::ReassortmentARG) = isempty(arg.nodes) ? 0.0 : maximum(n.height for n in arg.nodes)

"""Total branch length summed across all edges of `arg`."""
arg_total_length(arg::ReassortmentARG) = sum(e.length for e in arg.edges; init = 0.0)

"""
    validate_arg(arg::ReassortmentARG) -> Bool

Verify topological, temporal, and segment-conservation invariants of `arg`:
1. Every edge goes backward in height (`height[parent] >= height[child]`) with non-negative length.
2. Every reassortment node has 1 child edge and 2 parent edges whose masks partition the child mask cleanly (`left | right == child`, `left & right == 0`, both non-zero).
3. Every coalescence node has 2 child edges and (if not a segment root) 1 parent edge whose mask equals the union of the child masks (restricted to un-coalesced segments or full union).
"""
function validate_arg(arg::ReassortmentARG; check_conservation::Bool = true)::Bool
    nn = length(arg.nodes)
    1 <= arg.nsegments <= 64 || error("nsegments must be in 1:64, got $(arg.nsegments)")
    full_m = full_segment_mask(arg.nsegments)

    in_edges = [ARGEdge[] for _ in 1:nn]   # parent -> node (edges entering from past)
    out_edges = [ARGEdge[] for _ in 1:nn]  # node -> child (edges going to present)

    for e in arg.edges
        (1 <= e.parent <= nn && 1 <= e.child <= nn) ||
            error("Edge ($(e.parent) -> $(e.child)) has out-of-bounds node index")
        e.mask != UInt64(0) || error("Edge ($(e.parent) -> $(e.child)) has empty segment mask")
        (e.mask & ~full_m) == UInt64(0) ||
            error("Edge ($(e.parent) -> $(e.child)) carries bits outside 1:$(arg.nsegments)")
        hp = arg.nodes[e.parent].height
        hc = arg.nodes[e.child].height
        hp + 1e-10 >= hc ||
            error("Edge ($(e.parent) -> $(e.child)) violates height order: $hp < $hc")
        e.length >= -1e-10 || error("Negative edge length $(e.length)")
        push!(out_edges[e.parent], e)
        push!(in_edges[e.child], e)
    end

    if check_conservation
        for u in arg.nodes
            inc = in_edges[u.id]
            out = out_edges[u.id]
            if u.kind == NODE_SAMPLE
                isempty(out) || error("Sample node $(u.id) has outgoing child edges")
                length(inc) <= 1 || error("Sample node $(u.id) has >1 parent edge")
            elseif u.kind == NODE_REASSORTMENT
                length(out) == 1 || error("Reassortment node $(u.id) must have 1 child edge, got $(length(out))")
                length(inc) <= 2 || error("Reassortment node $(u.id) cannot have > 2 parent edges, got $(length(inc))")
                m1, m2 = u.left_mask, u.right_mask
                (m1 != UInt64(0) && m2 != UInt64(0)) || error("Reassortment node $(u.id) split masks must be non-empty")
                (m1 & m2) == UInt64(0) || error("Reassortment node $(u.id) parent masks overlap")
                (m1 | m2) == out[1].mask ||
                    error("Reassortment node $(u.id) split masks ($(m1), $(m2)) do not partition child mask ($(out[1].mask))")
                for pe in inc
                    (pe.mask == m1 || pe.mask == m2) ||
                        error("Reassortment node $(u.id) parent edge mask $(pe.mask) does not match split masks")
                end
            elseif u.kind == NODE_COALESCENCE
                length(out) == 2 || error("Coalescence node $(u.id) must have 2 child edges, got $(length(out))")
                length(inc) <= 1 || error("Coalescence node $(u.id) has >1 parent edge")
                union_m = out[1].mask | out[2].mask
                if length(inc) == 1
                    (inc[1].mask & ~union_m) == UInt64(0) ||
                        error("Coalescence node $(u.id) parent mask exceeds union of child masks")
                end
            end
        end
    end
    return true
end

# ------------------------------------------------------------------------------
# Marginal Tree implementing PhyloInterfaces.AbstractTimeTree
# ------------------------------------------------------------------------------

"""
    MarginalTimeTree <: PhyloInterfaces.AbstractTimeTree

A dated binary phylogenetic tree extracted for a single segment (or locus) of a
`ReassortmentARG`, following APE node numbering (`1:ntips` tips, `ntips + 1` root)
and implementing the full `PhyloInterfaces.jl` contract so it interoperates directly
with `Phylodynamics.jl` and `PhyloInference.jl`.
"""
struct MarginalTimeTree <: AbstractTimeTree
    ntips::Int
    ninternal::Int
    tip_labels::Vector{String}
    tip_dates::Vector{Float64}
    tip_states::Vector{Int}
    edge::Matrix{Int}
    edge_length::Vector{Float64}
    node_heights::Vector{Float64}
    node_times::Vector{Float64}
    max_sample_time::Float64
    segment::Int
end

PhyloInterfaces.ntips(t::MarginalTimeTree) = t.ntips
PhyloInterfaces.ninternal(t::MarginalTimeTree) = t.ninternal
PhyloInterfaces.tip_labels(t::MarginalTimeTree) = t.tip_labels
PhyloInterfaces.edge_matrix(t::MarginalTimeTree) = (t.edge, t.edge_length)
PhyloInterfaces.branch_lengths(t::MarginalTimeTree) = t.edge_length
PhyloInterfaces.tip_dates(t::MarginalTimeTree) = t.tip_dates
PhyloInterfaces.tip_states(t::MarginalTimeTree) = t.tip_states
PhyloInterfaces.node_heights(t::MarginalTimeTree) = t.node_heights
PhyloInterfaces.node_times(t::MarginalTimeTree) = t.node_times

function PhyloInterfaces.write_newick(t::MarginalTimeTree; digits::Int = 6)::String
    ntot = ntotal_nodes(t)
    children = [Tuple{Int, Float64}[] for _ in 1:ntot]
    for e in 1:size(t.edge, 1)
        push!(children[t.edge[e, 1]], (t.edge[e, 2], t.edge_length[e]))
    end
    fmt(x) = string(round(x; digits = digits))
    function rec(u::Int)::String
        if is_tip(t, u)
            return t.tip_labels[u]
        else
            parts = String[]
            for (v, bl) in children[u]
                push!(parts, "$(rec(v)):$(fmt(bl))")
            end
            return "(" * join(parts, ",") * ")"
        end
    end
    return rec(root_node(t)) * ";"
end

"""
    marginal_tree(arg::ReassortmentARG, segment::Int) -> MarginalTimeTree

Extract the exact dated marginal genealogy for 1-based `segment` from `arg`, collapsing
unary (reassortment/pass-through) nodes and renumbering into standard APE order
(`1:ntips` tips, `ntips + 1` root) for seamless use with `PhyloInterfaces.jl`,
`Phylodynamics.jl`, and `PhyloInference.jl`.
"""
function marginal_tree(arg::ReassortmentARG, segment::Int)::MarginalTimeTree
    1 <= segment <= arg.nsegments ||
        throw(ArgumentError("segment must be in 1:$(arg.nsegments), got $segment"))
    bit = segment_bit(segment)
    nn = length(arg.nodes)

    # Filter edges carrying `bit`
    parent_of = zeros(Int, nn)
    children_of = [Int[] for _ in 1:nn]
    for e in arg.edges
        if (e.mask & bit) != UInt64(0)
            parent_of[e.child] == 0 ||
                error("Node $(e.child) has multiple parents for segment $segment")
            parent_of[e.child] = e.parent
            push!(children_of[e.parent], e.child)
        end
    end

    # Identify active tips carrying `bit`
    sample_ids = Int[n.id for n in arg.nodes if n.kind == NODE_SAMPLE && (n.mask & bit) != UInt64(0)]
    nt = length(sample_ids)
    nt >= 2 || error("Segment $segment has fewer than 2 sampled tips ($nt)")

    # Mark all nodes reachable upward from active tips
    reachable = falses(nn)
    for sid in sample_ids
        cur = sid
        while cur != 0 && !reachable[cur]
            reachable[cur] = true
            cur = parent_of[cur]
        end
    end

    # Restrict children_of to reachable nodes and find true segment root (highest node with >= 2 reachable children)
    reach_children = [Int[c for c in children_of[u] if reachable[c]] for u in 1:nn]

    # Find top reachable node(s)
    roots = Int[u for u in 1:nn if reachable[u] && (parent_of[u] == 0 || !reachable[parent_of[u]])]
    length(roots) == 1 || error("Segment $segment marginal genealogy is not connected ($(length(roots)) roots)")
    seg_root = roots[1]
    # Walk down past unary stem above MRCA
    while length(reach_children[seg_root]) == 1
        seg_root = reach_children[seg_root][1]
    end

    # Collapse unary nodes below seg_root to get binary (or multifurcating) kept nodes
    kept_internals = Int[seg_root]
    raw_edges = Tuple{Int, Int}[]
    stack = Int[seg_root]
    while !isempty(stack)
        u = pop!(stack)
        for c in reach_children[u]
            cur = c
            while length(reach_children[cur]) == 1
                cur = reach_children[cur][1]
            end
            push!(raw_edges, (u, cur))
            if !isempty(reach_children[cur])
                push!(kept_internals, cur)
                push!(stack, cur)
            end
        end
    end

    ni = length(kept_internals)
    ntot = nt + ni

    # Build APE index map: 1:nt tips, nt+1 = seg_root, (nt+2):ntot remaining internals
    old_to_ape = Dict{Int, Int}()
    for (i, sid) in enumerate(sample_ids)
        old_to_ape[sid] = i
    end
    old_to_ape[seg_root] = nt + 1
    next_int = nt + 2
    for u in kept_internals
        u == seg_root && continue
        old_to_ape[u] = next_int
        next_int += 1
    end

    t_labels = String[arg.nodes[sid].label for sid in sample_ids]
    t_dates = Float64[arg.nodes[sid].time for sid in sample_ids]
    t_states = Int[arg.nodes[sid].deme for sid in sample_ids]

    n_heights = zeros(Float64, ntot)
    n_times = zeros(Float64, ntot)
    max_t = maximum(t_dates)
    for (old_id, ape_id) in old_to_ape
        n_times[ape_id] = arg.nodes[old_id].time
        n_heights[ape_id] = max(0.0, max_t - arg.nodes[old_id].time)
    end

    nedges = length(raw_edges)
    emat = Matrix{Int}(undef, nedges, 2)
    elen = Vector{Float64}(undef, nedges)
    for (i, (p_old, c_old)) in enumerate(raw_edges)
        p_ape = old_to_ape[p_old]
        c_ape = old_to_ape[c_old]
        emat[i, 1] = p_ape
        emat[i, 2] = c_ape
        elen[i] = max(0.0, n_heights[p_ape] - n_heights[c_ape])
    end

    return MarginalTimeTree(
        nt, ni, t_labels, t_dates, t_states, emat, elen,
        n_heights, n_times, max_t, segment
    )
end

"""
    marginal_subarg(arg::ReassortmentARG, segment::Int) -> ReassortmentARG

Extract the 1-segment marginal genealogy (connected tree OR right-censored forest up to
`arg.horizon_height`) for 1-based `segment` from `arg`, collapsing unary/reassortment nodes
so single-tree Volz SC likelihoods work seamlessly even on horizon-truncated ARGs.
"""
function marginal_subarg(arg::ReassortmentARG, segment::Int)::ReassortmentARG
    1 <= segment <= arg.nsegments ||
        throw(ArgumentError("segment must be in 1:$(arg.nsegments), got $segment"))
    bit = segment_bit(segment)
    nn = length(arg.nodes)

    parent_of = zeros(Int, nn)
    children_of = [Int[] for _ in 1:nn]
    for e in arg.edges
        if (e.mask & bit) != UInt64(0)
            parent_of[e.child] = e.parent
            push!(children_of[e.parent], e.child)
        end
    end

    sample_ids = Int[n.id for n in arg.nodes if n.kind == NODE_SAMPLE && (n.mask & bit) != UInt64(0)]
    reachable = falses(nn)
    for sid in sample_ids
        cur = sid
        while cur != 0 && !reachable[cur]
            reachable[cur] = true
            cur = parent_of[cur]
        end
    end

    reach_children = [Int[c for c in children_of[u] if reachable[c]] for u in 1:nn]
    roots = Int[u for u in 1:nn if reachable[u] && (parent_of[u] == 0 || !reachable[parent_of[u]])]

    kept_nodes = Int[]
    raw_edges = Tuple{Int, Int}[]
    for r in roots
        top = r
        while length(reach_children[top]) == 1
            top = reach_children[top][1]
        end
        if isempty(reach_children[top])
            push!(kept_nodes, top)
            continue
        end
        push!(kept_nodes, top)
        stack = Int[top]
        while !isempty(stack)
            u = pop!(stack)
            for c in reach_children[u]
                cur = c
                while length(reach_children[cur]) == 1
                    cur = reach_children[cur][1]
                end
                push!(raw_edges, (u, cur))
                push!(kept_nodes, cur)
                if !isempty(reach_children[cur])
                    push!(stack, cur)
                end
            end
        end
    end

    # Index samples first (1:ns), then internal coalescence nodes
    unique!(kept_nodes)
    kept_samples = [u for u in kept_nodes if arg.nodes[u].kind == NODE_SAMPLE]
    kept_ints = [u for u in kept_nodes if arg.nodes[u].kind != NODE_SAMPLE]
    old_to_new = Dict{Int, Int}()
    bit1 = UInt64(1)
    new_nodes = ARGNode[]
    for (i, u) in enumerate(kept_samples)
        old_to_new[u] = i
        nd = arg.nodes[u]
        push!(new_nodes, ARGNode(i, NODE_SAMPLE, nd.time, nd.height, nd.deme, bit1, nd.label))
    end
    for (j, u) in enumerate(kept_ints)
        nid = length(kept_samples) + j
        old_to_new[u] = nid
        nd = arg.nodes[u]
        push!(new_nodes, ARGNode(nid, NODE_COALESCENCE, nd.time, nd.height, nd.deme, bit1, ""))
    end
    new_edges = ARGEdge[]
    for (p_old, c_old) in raw_edges
        pn = old_to_new[p_old]
        cn = old_to_new[c_old]
        len = max(0.0, new_nodes[pn].height - new_nodes[cn].height)
        push!(new_edges, ARGEdge(pn, cn, bit1, len))
    end
    seg_horizon = length(roots) == 1 ? maximum(n.height for n in new_nodes) : arg.horizon_height
    return ReassortmentARG(1, [arg.segment_names[segment]], copy(arg.demes), arg.max_sample_time, seg_horizon, new_nodes, new_edges)
end

"""
    write_extended_newick(arg::ReassortmentARG; digits::Int = 6) -> String

Serialize `arg` to CoalRe / extended Newick format where each reassortment node `r` is
emitted with hybrid label `#H<k>` and segment metadata `[&segments={...}]`.
"""
function write_extended_newick(arg::ReassortmentARG; digits::Int = 6)::String
    nn = length(arg.nodes)
    out_edges = [ARGEdge[] for _ in 1:nn]
    in_deg = zeros(Int, nn)
    for e in arg.edges
        push!(out_edges[e.parent], e)
        in_deg[e.child] += 1
    end
    roots = Int[u for u in 1:nn if in_deg[u] == 0 && !isempty(out_edges[u])]
    isempty(roots) && return ";"
    root = argmax(u -> arg.nodes[u].height, roots)

    hybrid_id = Dict{Int, Int}()
    h_count = 0
    for n in arg.nodes
        if n.kind == NODE_REASSORTMENT
            h_count += 1
            hybrid_id[n.id] = h_count
        end
    end
    visited_hybrid = Set{Int}()
    fmt(x) = string(round(x; digits = digits))
    function mask_str(m::UInt64)
        segs = [string(s) for s in 1:arg.nsegments if (m & segment_bit(s)) != UInt64(0)]
        return "[&segments={" * join(segs, ",") * "}]"
    end

    function rec(u::Int)::String
        node = arg.nodes[u]
        if node.kind == NODE_SAMPLE
            return node.label
        elseif node.kind == NODE_REASSORTMENT
            hk = "#H$(hybrid_id[u])"
            if u in visited_hybrid
                return hk
            end
            push!(visited_hybrid, u)
            e = out_edges[u][1]
            return "($(rec(e.child))$(mask_str(e.mask)):$(fmt(e.length)))$hk"
        else
            parts = String[]
            for e in out_edges[u]
                push!(parts, "$(rec(e.child))$(mask_str(e.mask)):$(fmt(e.length))")
            end
            return "(" * join(parts, ",") * ")"
        end
    end
    return rec(root) * ";"
end
