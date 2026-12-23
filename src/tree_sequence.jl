# ==============================================================================
# tree_sequence.jl
# Continuous-genome TreeSequenceARG (tskit-compatible NodeTable / EdgeTable /
# RecombinationTable), lossless conversion from segmented ReassortmentARG, and
# Extended Newick (`#H`) / CoalRe NEXUS parser for interoperability.
# ==============================================================================

"""
    NodeTable

Columnar node table for continuous-genome ancestral recombination graphs (`TreeSequenceARG`),
mirroring `tskit` node table semantics while preserving phylodynamic deme states and labels.
"""
struct NodeTable
    id::Vector{Int}
    kind::Vector{ARGNodeKind}
    time::Vector{Float64}
    height::Vector{Float64}
    deme::Vector{Int}
    label::Vector{String}
end

"""
    EdgeTable

Columnar interval-edge table for continuous-genome ARGs. Each row encodes an ancestry edge
`parent -> child` active over the half-open genomic coordinate interval `[left, right)`.
"""
struct EdgeTable
    left::Vector{Float64}
    right::Vector{Float64}
    parent::Vector{Int}
    child::Vector{Int}
end

"""
    RecombinationTable

Columnar table recording explicit recombination or reassortment breakpoints along a
`TreeSequenceARG` (`node_id`, genomic `breakpoint`, backward `height`, and inferred `deme`).
"""
struct RecombinationTable
    node_id::Vector{Int}
    breakpoint::Vector{Float64}
    height::Vector{Float64}
    deme::Vector{Int}
end

"""
    TreeSequenceARG <: AbstractPhyloARG

Continuous-genome Ancestral Recombination Graph defined over the half-open genomic interval
`[0, sequence_length)` via `NodeTable`, `EdgeTable`, and `RecombinationTable`.
Supports O(E) `marginal_tree(ts, pos)` extraction returning a `PhyloInterfaces.AbstractTimeTree`.
"""
struct TreeSequenceARG <: AbstractPhyloARG
    sequence_length::Float64
    demes::Vector{String}
    max_sample_time::Float64
    nodes::NodeTable
    edges::EdgeTable
    recombinations::RecombinationTable
end

nsamples(ts::TreeSequenceARG) = count(==(NODE_SAMPLE), ts.nodes.kind)
PhyloInterfaces.demes(ts::TreeSequenceARG) = ts.demes
PhyloInterfaces.ndemes(ts::TreeSequenceARG) = length(ts.demes)
arg_height(ts::TreeSequenceARG) = isempty(ts.nodes.height) ? 0.0 : maximum(ts.nodes.height)
nreassortments(ts::TreeSequenceARG) = length(ts.recombinations.node_id)

"""
    breakpoints(ts::TreeSequenceARG) -> Vector{Float64}

Return the sorted unique genomic interval endpoints (including `0.0` and `ts.sequence_length`)
partitioning `ts` into locally constant marginal trees.
"""
function breakpoints(ts::TreeSequenceARG)::Vector{Float64}
    pts = Float64[0.0, ts.sequence_length]
    append!(pts, ts.edges.left)
    append!(pts, ts.edges.right)
    sort!(pts)
    unique!(pts)
    return pts
end

"""
    marginal_tree(ts::TreeSequenceARG, pos::Real; segment::Int = 1) -> MarginalTimeTree

Extract the exact marginal genealogy at genomic coordinate `pos ∈ [0, ts.sequence_length)`
as a `MarginalTimeTree <: PhyloInterfaces.AbstractTimeTree`, contracting degree-2 unary
pass-through nodes and pruning non-ancestral branches.
"""
function marginal_tree(ts::TreeSequenceARG, pos::Real; segment::Int = 1)::MarginalTimeTree
    x = Float64(pos)
    (0.0 <= x < ts.sequence_length) ||
        throw(BoundsError("Genomic coordinate $x outside [0, $(ts.sequence_length))"))

    nn = length(ts.nodes.id)
    sample_ids = Int[i for i in 1:nn if ts.nodes.kind[i] == NODE_SAMPLE]
    nt = length(sample_ids)
    nt >= 2 || error("TreeSequenceARG must contain at least 2 samples")

    # Active edges spanning coordinate x
    parent_of = zeros(Int, nn)
    for e in eachindex(ts.edges.left)
        if ts.edges.left[e] <= x < ts.edges.right[e]
            c = ts.edges.child[e]
            p = ts.edges.parent[e]
            parent_of[c] == 0 || error("Node $c has multiple parents at coordinate $x")
            parent_of[c] = p
        end
    end

    # Trace upward from every sample to mark ancestral nodes
    ancestral = falses(nn)
    children_of = [Int[] for _ in 1:nn]
    for s in sample_ids
        u = s
        while u != 0 && !ancestral[u]
            ancestral[u] = true
            p = parent_of[u]
            if p != 0
                push!(children_of[p], u)
            end
            u = p
        end
    end

    # Find root(s) among ancestral nodes
    roots = Int[u for u in 1:nn if ancestral[u] && parent_of[u] == 0]
    length(roots) == 1 || error("Expected 1 marginal root at coordinate $x, found $(length(roots))")
    r_orig = roots[1]

    # Collapse unary internal nodes (keeping tips and branching nodes with >= 2 ancestral children)
    function _descend_past_unary(u::Int)::Int
        while ts.nodes.kind[u] != NODE_SAMPLE && length(children_of[u]) == 1
            u = children_of[u][1]
        end
        return u
    end

    r_eff = _descend_past_unary(r_orig)

    # Collect kept internal nodes via BFS from r_eff
    kept_internals = Int[]
    queue = Int[r_eff]
    visited = falses(nn)
    visited[r_eff] = true
    while !isempty(queue)
        u = popfirst!(queue)
        if ts.nodes.kind[u] != NODE_SAMPLE
            push!(kept_internals, u)
            for c in children_of[u]
                c_eff = _descend_past_unary(c)
                if !visited[c_eff]
                    visited[c_eff] = true
                    push!(queue, c_eff)
                end
            end
        end
    end

    # Reindex: tips 1:nt, internal nodes (nt+1):(nt+nint) with root at nt+1
    # Ensure r_eff is first in kept_internals
    idx_r = findfirst(==(r_eff), kept_internals)
    if idx_r !== nothing && idx_r != 1
        kept_internals[1], kept_internals[idx_r] = kept_internals[idx_r], kept_internals[1]
    end
    nint = length(kept_internals)
    ntot = nt + nint
    old_to_new = Dict{Int, Int}()
    for (i, s) in enumerate(sample_ids)
        old_to_new[s] = i
    end
    for (j, u) in enumerate(kept_internals)
        old_to_new[u] = nt + j
    end

    edge_rows = Tuple{Int, Int, Float64}[]
    for u in kept_internals
        pu = old_to_new[u]
        hu = ts.nodes.height[u]
        for c in children_of[u]
            c_eff = _descend_past_unary(c)
            cu = old_to_new[c_eff]
            bl = hu - ts.nodes.height[c_eff]
            bl >= -1e-12 || error("Negative branch length $bl at coordinate $x")
            push!(edge_rows, (pu, cu, max(0.0, bl)))
        end
    end

    nedges = length(edge_rows)
    emat = Matrix{Int}(undef, nedges, 2)
    elens = Vector{Float64}(undef, nedges)
    for (i, (p, c, bl)) in enumerate(edge_rows)
        emat[i, 1] = p
        emat[i, 2] = c
        elens[i] = bl
    end

    t_labels = String[ts.nodes.label[s] for s in sample_ids]
    t_dates = Float64[ts.nodes.time[s] for s in sample_ids]
    t_states = Int[ts.nodes.deme[s] for s in sample_ids]
    n_heights = Vector{Float64}(undef, ntot)
    n_times = Vector{Float64}(undef, ntot)
    for (i, s) in enumerate(sample_ids)
        n_heights[i] = ts.nodes.height[s]
        n_times[i] = ts.nodes.time[s]
    end
    for (j, u) in enumerate(kept_internals)
        n_heights[nt + j] = ts.nodes.height[u]
        n_times[nt + j] = ts.nodes.time[u]
    end

    return MarginalTimeTree(
        nt, nint, t_labels, t_dates, t_states,
        emat, elens, n_heights, n_times, ts.max_sample_time, segment
    )
end

"""
    reassortment_to_tree_sequence(arg::ReassortmentARG, segment_lengths::AbstractVector{<:Real}) -> TreeSequenceARG

Losslessly convert a segmented `ReassortmentARG` into a continuous-genome `TreeSequenceARG`
by laying out segment `s ∈ 1:nsegments(arg)` on the contiguous half-open interval
`[offset_s, offset_{s+1})` of length `segment_lengths[s]`.
"""
function reassortment_to_tree_sequence(
    arg::ReassortmentARG,
    segment_lengths::AbstractVector{<:Real} = ones(Float64, nsegments(arg))
)::TreeSequenceARG
    nseg = nsegments(arg)
    length(segment_lengths) == nseg ||
        throw(ArgumentError("Expected $nseg segment lengths, got $(length(segment_lengths))"))
    all(>(0), segment_lengths) || throw(ArgumentError("All segment lengths must be > 0"))

    offsets = zeros(Float64, nseg + 1)
    for s in 1:nseg
        offsets[s + 1] = offsets[s] + Float64(segment_lengths[s])
    end

    nn = length(arg.nodes)
    ntbl = NodeTable(
        Int[n.id for n in arg.nodes],
        ARGNodeKind[n.kind for n in arg.nodes],
        Float64[n.time for n in arg.nodes],
        Float64[n.height for n in arg.nodes],
        Int[n.deme for n in arg.nodes],
        String[n.label for n in arg.nodes]
    )

    lefts = Float64[]
    rights = Float64[]
    parents = Int[]
    children = Int[]

    for e in arg.edges
        # Merge adjacent segment intervals carried by edge e into minimal contiguous spans
        s = 1
        while s <= nseg
            if (e.mask & segment_bit(s)) != UInt64(0)
                s_start = s
                while s <= nseg && (e.mask & segment_bit(s)) != UInt64(0)
                    s += 1
                end
                push!(lefts, offsets[s_start])
                push!(rights, offsets[s])
                push!(parents, e.parent)
                push!(children, e.child)
            else
                s += 1
            end
        end
    end

    rec_nodes = Int[]
    rec_bps = Float64[]
    rec_hs = Float64[]
    rec_demes = Int[]
    for n in arg.nodes
        if n.kind == NODE_REASSORTMENT
            # Record every segment boundary where parental inheritance switches between left and right mask
            mL = n.left_mask
            for s in 1:(nseg - 1)
                inL_cur = (mL & segment_bit(s)) != UInt64(0)
                inL_nxt = (mL & segment_bit(s + 1)) != UInt64(0)
                if inL_cur != inL_nxt
                    push!(rec_nodes, n.id)
                    push!(rec_bps, offsets[s + 1])
                    push!(rec_hs, n.height)
                    push!(rec_demes, n.deme)
                end
            end
        end
    end

    return TreeSequenceARG(
        offsets[end], copy(arg.demes), arg.max_sample_time,
        ntbl, EdgeTable(lefts, rights, parents, children),
        RecombinationTable(rec_nodes, rec_bps, rec_hs, rec_demes)
    )
end

# ==============================================================================
# Extended Newick (`#H`) and CoalRe NEXUS Parser
# ==============================================================================

# Parse segment mask annotation `[&segments={1,3}]` or `[&segments={0,2}]` (1-based or 0-based)
function _parse_segment_annotation(annot::AbstractString, nsegments::Int, zero_based::Bool)::UInt64
    m = match(r"segments\s*=\s*\{([^}]*)\}", annot)
    m === nothing && return full_segment_mask(nsegments)
    mask = UInt64(0)
    for tok in split(m.captures[1], ',')
        s_str = strip(tok)
        isempty(s_str) && continue
        idx = parse(Int, s_str) + (zero_based ? 1 : 0)
        (1 <= idx <= nsegments) || error("Segment index $idx out of bounds 1:$nsegments in annotation: $annot")
        mask |= segment_bit(idx)
    end
    return mask
end

mutable struct _RawENode
    label::String
    hybrid_tag::String
    bl_to_parent::Float64
    mask_to_parent::UInt64
    children::Vector{_RawENode}
end

# Recursive-descent parser for Extended Newick strings with `#H<id>` hybrid tags and `[&...]` comments
function _parse_enewick_tokens(str::AbstractString, nsegments::Int, zero_based::Bool)::_RawENode
    s = strip(String(str))
    endswith(s, ';') && (s = strip(s[1:(end - 1)]))
    n = lastindex(s)
    pos = Ref(firstindex(s))

    function skip_ws()
        while pos[] <= n && isspace(s[pos[]])
            pos[] = nextind(s, pos[])
        end
    end

    function read_comment()::String
        skip_ws()
        if pos[] <= n && s[pos[]] == '['
            start_i = pos[]
            pos[] = nextind(s, pos[])
            while pos[] <= n && s[pos[]] != ']'
                pos[] = nextind(s, pos[])
            end
            pos[] <= n || error("Unterminated Newick comment starting at $start_i")
            end_i = pos[]
            pos[] = nextind(s, pos[])
            return s[start_i:end_i]
        end
        return ""
    end

    function read_label()::String
        skip_ws()
        buf = IOBuffer()
        while pos[] <= n
            ch = s[pos[]]
            if ch in (',', ')', '(', ':', ';', '[')
                break
            end
            write(buf, ch)
            pos[] = nextind(s, pos[])
        end
        return strip(String(take!(buf)))
    end

    function read_branch_len()::Float64
        skip_ws()
        if pos[] <= n && s[pos[]] == ':'
            pos[] = nextind(s, pos[])
            skip_ws()
            # Optional pre-number comment
            _ = read_comment()
            skip_ws()
            buf = IOBuffer()
            while pos[] <= n
                ch = s[pos[]]
                if ch in (',', ')', ';', '[') || isspace(ch)
                    break
                end
                write(buf, ch)
                pos[] = nextind(s, pos[])
            end
            val = String(take!(buf))
            return isempty(val) ? 0.0 : parse(Float64, val)
        end
        return 0.0
    end

    function parse_subtree()::_RawENode
        skip_ws()
        kids = _RawENode[]
        if pos[] <= n && s[pos[]] == '('
            pos[] = nextind(s, pos[])
            while true
                push!(kids, parse_subtree())
                skip_ws()
                if pos[] <= n && s[pos[]] == ','
                    pos[] = nextind(s, pos[])
                elseif pos[] <= n && s[pos[]] == ')'
                    pos[] = nextind(s, pos[])
                    break
                else
                    error("Expected ',' or ')' in Extended Newick at position $(pos[])")
                end
            end
        end
        raw_lbl = read_label()
        annot1 = read_comment()
        bl = read_branch_len()
        annot2 = read_comment()
        annot = isempty(annot1) ? annot2 : (isempty(annot2) ? annot1 : annot1 * " " * annot2)
        mask = isempty(annot) ? full_segment_mask(nsegments) : _parse_segment_annotation(annot, nsegments, zero_based)

        htag = ""
        lbl = raw_lbl
        if occursin('#', raw_lbl)
            parts = split(raw_lbl, '#'; limit = 2)
            lbl = String(parts[1])
            htag = "#" * String(parts[2])
        end
        return _RawENode(lbl, htag, bl, mask, kids)
    end

    root = parse_subtree()
    return root
end

"""
    parse_extended_newick(str::AbstractString; nsegments=0, seg_names=nothing, max_sample_time=0.0, demes=["I"], tip_demes=Dict{String,Int}(), zero_based_segments=false) -> ReassortmentARG

Parse an Extended Newick (`#H` hybrid-node) string—including strings emitted by
[`write_extended_newick`](@ref) and `CoalRe`-formatted annotations `[&segments={...}]`—into
a validated [`ReassortmentARG`](@ref).

When `nsegments == 0`, automatically infers the segment count from the highest segment index
present in `[&segments={...}]` annotations (defaulting to `1` for plain Newick trees).
"""
function parse_extended_newick(
    str::AbstractString;
    nsegments::Int = 0,
    seg_names::Union{Nothing, Vector{String}} = nothing,
    max_sample_time::Float64 = 0.0,
    demes::Vector{String} = ["I"],
    tip_demes::Dict{String, Int} = Dict{String, Int}(),
    zero_based_segments::Bool = false
)::ReassortmentARG
    nseg = nsegments
    if nseg <= 0
        max_idx = 0
        for m in eachmatch(r"segments\s*=\s*\{([^}]*)\}", str)
            for tok in split(m.captures[1], ',')
                s_str = strip(tok)
                isempty(s_str) && continue
                max_idx = max(max_idx, parse(Int, s_str) + (zero_based_segments ? 1 : 0))
            end
        end
        nseg = max(1, max_idx)
    end

    root = _parse_enewick_tokens(str, nseg, zero_based_segments)

    # First pass: assign each unique node a temporary ID (merging identical `#H` hybrid tags!)
    # and compute distance from root along every spanning path to recover exact node heights.
    hybrid_to_id = Dict{String, Int}()
    raw_kind = ARGNodeKind[]
    raw_label = String[]
    raw_dist_from_root = Float64[]
    raw_edges = Tuple{Int, Int, UInt64, Float64}[] # (parent, child, mask, bl)

    function _new_node(kind::ARGNodeKind, lbl::String, dist::Float64)::Int
        push!(raw_kind, kind)
        push!(raw_label, lbl)
        push!(raw_dist_from_root, dist)
        return length(raw_kind)
    end

    function _walk(node::_RawENode, dist::Float64)::Int
        if !isempty(node.hybrid_tag)
            if haskey(hybrid_to_id, node.hybrid_tag)
                hid = hybrid_to_id[node.hybrid_tag]
                # Second encounter of hybrid node: leaf stub referencing existing reassortment node
                if !isempty(node.children)
                    for ch in node.children
                        cid = _walk(ch, dist + ch.bl_to_parent)
                        push!(raw_edges, (hid, cid, ch.mask_to_parent, ch.bl_to_parent))
                    end
                end
                return hid
            else
                hid = _new_node(NODE_REASSORTMENT, "", dist)
                hybrid_to_id[node.hybrid_tag] = hid
                for ch in node.children
                    cid = _walk(ch, dist + ch.bl_to_parent)
                    push!(raw_edges, (hid, cid, ch.mask_to_parent, ch.bl_to_parent))
                end
                return hid
            end
        elseif isempty(node.children)
            return _new_node(NODE_SAMPLE, node.label, dist)
        else
            nid = _new_node(NODE_COALESCENCE, "", dist)
            for ch in node.children
                cid = _walk(ch, dist + ch.bl_to_parent)
                push!(raw_edges, (nid, cid, ch.mask_to_parent, ch.bl_to_parent))
            end
            return nid
        end
    end

    _walk(root, 0.0)

    # Convert root-distances to backward heights: max_dist = height of root
    max_dist = maximum(raw_dist_from_root)
    raw_heights = Float64[max(0.0, max_dist - d) for d in raw_dist_from_root]

    # Reindex so sample nodes are 1:ns, internal nodes (ns+1):nn
    sample_orig = Int[i for i in eachindex(raw_kind) if raw_kind[i] == NODE_SAMPLE]
    internal_orig = Int[i for i in eachindex(raw_kind) if raw_kind[i] != NODE_SAMPLE]
    old_to_new = Dict{Int, Int}()
    for (i, u) in enumerate(sample_orig)
        old_to_new[u] = i
    end
    for (j, u) in enumerate(internal_orig)
        old_to_new[u] = length(sample_orig) + j
    end

    # Compute exact masks on edges and nodes
    nn = length(raw_kind)
    in_masks = [UInt64[] for _ in 1:nn]
    out_masks = [UInt64[] for _ in 1:nn]
    edges = ARGEdge[]
    for (p, c, m, _) in raw_edges
        pn = old_to_new[p]
        cn = old_to_new[c]
        bl = max(0.0, raw_heights[p] - raw_heights[c])
        push!(edges, ARGEdge(pn, cn, m, bl))
        push!(out_masks[pn], m)
        push!(in_masks[cn], m)
    end

    nodes = Vector{ARGNode}(undef, nn)
    for (i, u) in enumerate(sample_orig)
        h = raw_heights[u]
        lbl = raw_label[u]
        dm = get(tip_demes, lbl, 1)
        m_u = isempty(in_masks[i]) ? full_segment_mask(nseg) : reduce(|, in_masks[i])
        nodes[i] = ARGNode(i, NODE_SAMPLE, max_sample_time - h, h, dm, m_u, UInt64(0), UInt64(0), lbl)
    end
    for (j, u) in enumerate(internal_orig)
        nid = length(sample_orig) + j
        h = raw_heights[u]
        k = raw_kind[u]
        if k == NODE_REASSORTMENT
            length(in_masks[nid]) == 2 || error("Reassortment node $nid expected 2 parent edges, got $(length(in_masks[nid]))")
            mL, mR = in_masks[nid][1], in_masks[nid][2]
            m_u = mL | mR
            nodes[nid] = ARGNode(nid, NODE_REASSORTMENT, max_sample_time - h, h, 1, m_u, mL, mR, "")
        else
            m_u = isempty(out_masks[nid]) ? full_segment_mask(nseg) : reduce(|, out_masks[nid])
            nodes[nid] = ARGNode(nid, NODE_COALESCENCE, max_sample_time - h, h, 1, m_u, UInt64(0), UInt64(0), "")
        end
    end

    snames = seg_names === nothing ? ["seg_$s" for s in 1:nseg] : copy(seg_names)
    return ReassortmentARG(nseg, snames, copy(demes), max_sample_time, max_dist, nodes, edges)
end

"""
    parse_coalre_nexus(str::AbstractString; nsegments=0, zero_based_segments=true, kwargs...) -> Vector{ReassortmentARG}

Parse all `tree ... = ...;` entries from a BEAST2 `CoalRe` NEXUS file (automatically applying
any `Translate` taxon ID map and converting 0-based `CoalRe` segment indices to 1-based masks).
"""
function parse_coalre_nexus(
    str::AbstractString;
    nsegments::Int = 0,
    zero_based_segments::Bool = true,
    kwargs...
)::Vector{ReassortmentARG}
    # Optional Translate block
    trans = Dict{String, String}()
    in_trans = false
    for line in split(str, '\n')
        s = strip(line)
        isempty(s) && continue
        if occursin(r"^translate\b"i, s)
            in_trans = true
            s = strip(replace(s, r"^translate\b"i => ""))
            isempty(s) && continue
        end
        if in_trans
            done = endswith(s, ';')
            s_clean = strip(replace(s, r"[;,]$" => ""))
            if !isempty(s_clean)
                parts = split(s_clean)
                if length(parts) >= 2
                    trans[String(parts[1])] = String(parts[2])
                end
            end
            done && (in_trans = false)
        end
    end

    args = ReassortmentARG[]
    for line in split(str, '\n')
        s = strip(line)
        m = match(r"^tree\s+\S+\s*=\s*(?:\[[^\]]*\]\s*)?(.+;)\s*$"i, s)
        m === nothing && continue
        nwk = String(m.captures[1])
        arg = parse_extended_newick(nwk; nsegments = nsegments, zero_based_segments = zero_based_segments, kwargs...)
        if !isempty(trans)
            new_nodes = ARGNode[
                n.kind == NODE_SAMPLE ?
                    ARGNode(n.id, n.kind, n.time, n.height, n.deme, n.mask, n.left_mask, n.right_mask, get(trans, n.label, n.label)) :
                    n
                for n in arg.nodes
            ]
            arg = ReassortmentARG(arg.nsegments, arg.segment_names, arg.demes, arg.max_sample_time, arg.horizon_height, new_nodes, arg.edges)
        end
        push!(args, arg)
    end
    isempty(args) && error("No `tree ... = ...;` records found in NEXUS input")
    return args
end
