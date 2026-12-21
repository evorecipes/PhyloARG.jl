# ==============================================================================
# simulate.jl
# Two exact, self-contained pure-Julia ARG simulators (zero SLiM.jl dependency):
# 1. `simulate_seccr_arg`: Exact backward-in-time Structured Epidemic Coalescent
#    with Co-Infection & Reassortment (SECCR) driven by any `TFGYC` trajectory
#    (using exact Lewis thinning over time-varying coalescence, migration, and
#    prevalence-dependent reassortment hazards).
# 2. `simulate_remaster_arg`: Exact forward-in-time Gillespie SSA + backward-in-time
#    ARG reconstruction directly tracking individual singly-infected (`I1`) and
#    co-infected (`I2`) hosts carrying explicit segmented viral genomes!
# ==============================================================================

"""
    _draw_nontrivial_split(mask::UInt64, rng::AbstractRNG) -> (UInt64, UInt64)

Draw a uniformly random non-trivial unordered bipartition `(left_mask, right_mask)`
of `mask` (`count_ones(mask) >= 2`), corresponding to free independent reassortment
of segments (`p = 1/2` per segment conditioned on not sending all segments to one parent).
"""
function _draw_nontrivial_split(mask::UInt64, rng::AbstractRNG)::Tuple{UInt64, UInt64}
    count_ones(mask) >= 2 || error("Cannot split mask with < 2 segments")
    while true
        left = UInt64(0)
        right = UInt64(0)
        rem = mask
        while rem != UInt64(0)
            bit = rem & (-rem)
            if rand(rng, Bool)
                left |= bit
            else
                right |= bit
            end
            rem ⊻= bit
        end
        if left != UInt64(0) && right != UInt64(0)
            return left < right ? (left, right) : (right, left)
        end
    end
end

# ------------------------------------------------------------------------------
# 1. Exact Backward-in-Time SECCR Coalescent ARG Simulator (via Lewis Thinning)
# ------------------------------------------------------------------------------

struct _ActiveLineage
    node_id::Int
    deme::Int
    mask::UInt64
    height::Float64
end

"""
    simulate_seccr_arg(traj::TFGYC, sample_times, sample_demes; nsegments=2, max_height=nothing, rng=Random.default_rng()) -> ReassortmentARG

Simulate an exact Structured Epidemic Coalescent with Co-Infection and Reassortment
(`SECCR`) ARG backward in time along `traj` using exact Lewis thinning over piecewise-linear
time-varying hazards:
- Pairwise coalescence of lineages `(i, j)` in demes `(k, l)`:
  rate `F[k, l](h) / (Y[k](h) * Y[l](h))` (ordered `k` donor -> `l` recipient, so unordered
  same-deme pair `(k, k)` coalesces at rate `2 F[k, k] / Y[k]^2`, and cross-deme pair `(k, l)`
  coalesces at rate `F[k, l]/(Y_k Y_l) + F[l, k]/(Y_l Y_k)`).
- Lineage deme migration `l -> k` (backward in time, either via `G[k, l]` or via transmission
  `F[k, l]` into an unsampled lineage): rate `(G[k, l] + F[k, l]) / Y[l]` (strictly excluding
  self-coalescence already accounted for).
- Prevalence-coupled co-infection reassortment of lineage `i` (`s = |M_i| >= 2`) in deme `k`:
  total splitting rate `ρ_k(h) * (1 - 2^(1 - s))`, splitting `M_i` into uniformly random
  non-trivial `(M_a, M_b)` **both placed in deme `k`** (hard physical co-location constraint!).

Stops when every segment `1:nsegments` has reached its MRCA (only 1 active lineage remains
per segment, and total active lineages == 1) or when `max_height` is reached.
"""
function simulate_seccr_arg(
    traj::TFGYC{Float64},
    sample_times::AbstractVector{<:Real},
    sample_demes::AbstractVector{Int};
    nsegments::Int = 2,
    segment_names::Vector{String} = ["seg_$s" for s in 1:nsegments],
    tip_prefix::String = "tip",
    max_height::Union{Nothing, Float64} = nothing,
    max_events::Int = 200_000,
    rng::AbstractRNG = Random.default_rng()
)::ReassortmentARG
    ns = length(sample_times)
    ns >= 2 || throw(ArgumentError("Need at least 2 samples"))
    length(sample_demes) == ns || throw(DimensionMismatch("sample_demes length != sample_times length"))
    1 <= nsegments <= 64 || throw(ArgumentError("nsegments must be in 1:64"))

    m = ndemes(traj)
    t_max = traj.times[1]
    h_limit = max_height === nothing ? traj.heights[end] : min(max_height, traj.heights[end])
    full_m = full_segment_mask(nsegments)

    # Create sample nodes (1:ns)
    nodes = ARGNode[]
    edges = ARGEdge[]
    sizehint!(nodes, 4 * ns)
    sizehint!(edges, 6 * ns)

    pending = Tuple{Float64, Int}[] # (height, node_id)
    for i in 1:ns
        t_i = Float64(sample_times[i])
        h_i = max(0.0, t_max - t_i)
        d_i = sample_demes[i]
        (1 <= d_i <= m) || throw(ArgumentError("sample_demes[$i] = $d_i out of 1:$m"))
        push!(nodes, ARGNode(i, NODE_SAMPLE, t_i, h_i, d_i, full_m, "$(tip_prefix)_$i"))
        push!(pending, (h_i, i))
    end
    sort!(pending; by = first)

    active = _ActiveLineage[]
    # Track how many active lineages still carry each segment (for early segment-MRCA pruning!)
    seg_counts = zeros(Int, nsegments)

    function _add_active!(nid::Int, d::Int, mask::UInt64, h::Float64)
        push!(active, _ActiveLineage(nid, d, mask, h))
        for s in 1:nsegments
            if (mask & segment_bit(s)) != UInt64(0)
                seg_counts[s] += 1
            end
        end
    end

    # Prune any segment bit that has reached its MRCA (count == 1) so no unobservable
    # reassortments or ghost lineages occur above a segment's MRCA
    function _prune_mrca_mask(mask::UInt64)::UInt64
        out = mask
        for s in 1:nsegments
            bit = segment_bit(s)
            if (out & bit) != UInt64(0) && seg_counts[s] <= 1
                out ⊻= bit
            end
        end
        return out
    end

    # Activate all samples at minimum height
    p_idx = 1
    h = pending[1][1]
    while p_idx <= ns && pending[p_idx][1] <= h + 1e-12
        _, sid = pending[p_idx]
        _add_active!(sid, nodes[sid].deme, full_m, nodes[sid].height)
        p_idx += 1
    end

    # Precompute upper-bound envelope rates on each trajectory grid interval for exact Lewis thinning
    ng = length(traj.heights)
    # Max per-pair coalescent rate, max per-lineage migration rate, max per-lineage reassortment rate per grid cell
    cell_max_coal = zeros(Float64, max(1, ng - 1))
    cell_max_mig = zeros(Float64, max(1, ng - 1))
    cell_max_rec = zeros(Float64, max(1, ng - 1))
    for g in 1:(ng - 1)
        mc = 0.0
        mm = 0.0
        mr = 0.0
        for gi in (g, g + 1)
            F = traj.Fs[gi]
            G = traj.Gs[gi]
            Y = traj.Ys[gi]
            R = traj.Rs[gi]
            for l in 1:m
                Yl = max(Y[l], 1e-9)
                mig_l = 0.0
                for k in 1:m
                    Yk = max(Y[k], 1e-9)
                    if k == l
                        mc = max(mc, 2.0 * F[k, k] / (Yk * Yk))
                    else
                        mc = max(mc, (F[k, l] + F[l, k]) / (Yk * Yl))
                        mig_l += (G[k, l] + F[k, l]) / Yl
                    end
                end
                mm = max(mm, mig_l)
                mr = max(mr, R[l])
            end
        end
        cell_max_coal[g] = mc * 1.05 + 1e-12
        cell_max_mig[g] = mm * 1.05
        cell_max_rec[g] = mr * 1.05
    end

    # Check if all segments have reached MRCA (and no pending samples remain)
    function _all_done()
        p_idx <= ns && return false
        return length(active) <= 1
    end

    ev_count = 0
    while !_all_done() && h < h_limit && ev_count < max_events
        next_sample_h = p_idx <= ns ? pending[p_idx][1] : h_limit
        # Locate current grid cell
        g = clamp(searchsortedlast(traj.heights, h), 1, ng - 1)
        cell_end = min(traj.heights[g + 1], next_sample_h, h_limit)

        n_act = length(active)
        if n_act == 0
            # Jump straight to next sample
            h = next_sample_h
            while p_idx <= ns && pending[p_idx][1] <= h + 1e-12
                _, sid = pending[p_idx]
                _add_active!(sid, nodes[sid].deme, full_m, nodes[sid].height)
                p_idx += 1
            end
            continue
        end

        # Upper bound total hazard on [h, cell_end]
        npairs = n_act * (n_act - 1) ÷ 2
        n_splittable = 0
        for lin in active
            eff_m = p_idx <= ns ? lin.mask : _prune_mrca_mask(lin.mask)
            if count_ones(eff_m) >= 2
                n_splittable += 1
            end
        end

        λ_bar = npairs * cell_max_coal[g] + n_act * cell_max_mig[g] + n_splittable * cell_max_rec[g]
        if λ_bar <= 0.0
            h = cell_end
            if h >= next_sample_h - 1e-12 && p_idx <= ns
                while p_idx <= ns && pending[p_idx][1] <= h + 1e-12
                    _, sid = pending[p_idx]
                    _add_active!(sid, nodes[sid].deme, full_m, nodes[sid].height)
                    p_idx += 1
                end
            elseif h >= traj.heights[g + 1] - 1e-12 && g == ng - 1
                break
            end
            continue
        end

        dt = randexp(rng) / λ_bar
        if h + dt >= cell_end
            h = cell_end
            if p_idx <= ns && h >= next_sample_h - 1e-12
                while p_idx <= ns && pending[p_idx][1] <= h + 1e-12
                    _, sid = pending[p_idx]
                    _add_active!(sid, nodes[sid].deme, full_m, nodes[sid].height)
                    p_idx += 1
                end
            elseif g == ng - 1 && h >= h_limit - 1e-12
                break
            end
            continue
        end

        # Proposed event time inside cell: exact Lewis accept/reject!
        h += dt
        F, G, Y, R = eval_tfgyc(traj, h)

        # Compute exact rates at height h
        # 1) Coalescence rate across active pairs
        coal_rate = 0.0
        for i in 1:(n_act - 1)
            di = active[i].deme
            Yi = max(Y[di], 1e-9)
            for j in (i + 1):n_act
                dj = active[j].deme
                Yj = max(Y[dj], 1e-9)
                if di == dj
                    coal_rate += 2.0 * F[di, di] / (Yi * Yi)
                else
                    coal_rate += (F[di, dj] + F[dj, di]) / (Yi * Yj)
                end
            end
        end

        # 2) Migration rate across active lineages (backward l -> k via G[k,l] + F[k,l])
        mig_rate = 0.0
        if m > 1
            for i in 1:n_act
                l = active[i].deme
                Yl = max(Y[l], 1e-9)
                for k in 1:m
                    k == l && continue
                    mig_rate += (G[k, l] + F[k, l]) / Yl
                end
            end
        end

        # 3) Reassortment rate across active lineages carrying >= 2 un-coalesced segments
        rec_rate = 0.0
        for i in 1:n_act
            eff_m = p_idx <= ns ? active[i].mask : _prune_mrca_mask(active[i].mask)
            s = count_ones(eff_m)
            if s >= 2
                rec_rate += R[active[i].deme] * (1.0 - ldexp(1.0, 1 - s))
            end
        end

        total_exact = coal_rate + mig_rate + rec_rate
        # Lewis thinning check
        u_acc = rand(rng) * max(λ_bar, total_exact)
        u_acc > total_exact && continue

        ev_count += 1
        t_ev = t_max - h

        if u_acc <= coal_rate
            # Pick pair (i, j) proportional to exact pairwise rate
            u_draw = u_acc
            cum = 0.0
            ci, cj, parent_deme = 1, 2, active[1].deme
            found = false
            for i in 1:(n_act - 1)
                di = active[i].deme
                Yi = max(Y[di], 1e-9)
                for j in (i + 1):n_act
                    dj = active[j].deme
                    Yj = max(Y[dj], 1e-9)
                    if di == dj
                        r = 2.0 * F[di, di] / (Yi * Yi)
                        cum += r
                        if u_draw <= cum
                            ci, cj, parent_deme = i, j, di
                            found = true
                            break
                        end
                    else
                        r1 = F[di, dj] / (Yi * Yj) # di is parent
                        r2 = F[dj, di] / (Yj * Yi) # dj is parent
                        cum += r1
                        if u_draw <= cum
                            ci, cj, parent_deme = i, j, di
                            found = true
                            break
                        end
                        cum += r2
                        if u_draw <= cum
                            ci, cj, parent_deme = i, j, dj
                            found = true
                            break
                        end
                    end
                end
                found && break
            end

            li = active[ci]
            lj = active[cj]
            union_m = li.mask | lj.mask
            overlap = li.mask & lj.mask
            for s in 1:nsegments
                if (overlap & segment_bit(s)) != UInt64(0)
                    seg_counts[s] -= 1
                end
            end

            new_id = length(nodes) + 1
            push!(nodes, ARGNode(new_id, NODE_COALESCENCE, t_ev, h, parent_deme, union_m, ""))
            push!(edges, ARGEdge(new_id, li.node_id, li.mask, max(0.0, h - li.height)))
            push!(edges, ARGEdge(new_id, lj.node_id, lj.mask, max(0.0, h - lj.height)))

            # Remove cj then ci (cj > ci)
            deleteat!(active, cj)
            deleteat!(active, ci)
            # Only keep parent active if >1 lineage or pending samples remain, or keep as grand root
            push!(active, _ActiveLineage(new_id, parent_deme, union_m, h))

        elseif u_acc <= coal_rate + mig_rate
            # Migration event (backward state change l -> k)
            u_draw = u_acc - coal_rate
            cum = 0.0
            chosen_i = 1
            new_deme = active[1].deme
            found = false
            for i in 1:n_act
                l = active[i].deme
                Yl = max(Y[l], 1e-9)
                for k in 1:m
                    k == l && continue
                    r = (G[k, l] + F[k, l]) / Yl
                    cum += r
                    if u_draw <= cum
                        chosen_i = i
                        new_deme = k
                        found = true
                        break
                    end
                end
                found && break
            end
            old_lin = active[chosen_i]
            active[chosen_i] = _ActiveLineage(old_lin.node_id, new_deme, old_lin.mask, old_lin.height)

        else
            # Reassortment (co-infection splitting) event!
            u_draw = u_acc - coal_rate - mig_rate
            cum = 0.0
            chosen_i = 1
            chosen_eff_m = UInt64(0)
            for i in 1:n_act
                eff_m = p_idx <= ns ? active[i].mask : _prune_mrca_mask(active[i].mask)
                s = count_ones(eff_m)
                if s >= 2
                    r = R[active[i].deme] * (1.0 - ldexp(1.0, 1 - s))
                    cum += r
                    if u_draw <= cum
                        chosen_i = i
                        chosen_eff_m = eff_m
                        break
                    end
                end
            end

            lin = active[chosen_i]
            # Split the active (non-MRCA) segments; attach any already-MRCA'd bits to left parent
            mrca_bits = lin.mask & ~chosen_eff_m
            m_left, m_right = _draw_nontrivial_split(chosen_eff_m, rng)
            m_left |= mrca_bits

            new_id = length(nodes) + 1
            push!(nodes, ARGNode(new_id, NODE_REASSORTMENT, t_ev, h, lin.deme, lin.mask, m_left, m_right, ""))
            push!(edges, ARGEdge(new_id, lin.node_id, lin.mask, max(0.0, h - lin.height)))

            # Replace `lin` with TWO parental lineages BOTH in `lin.deme` (hard co-location constraint!)
            active[chosen_i] = _ActiveLineage(new_id, lin.deme, m_left, h)
            push!(active, _ActiveLineage(new_id, lin.deme, m_right, h))
        end
    end

    final_horizon = _all_done() ? (isempty(nodes) ? 0.0 : maximum(n.height for n in nodes)) : h_limit
    return ReassortmentARG(nsegments, segment_names, copy(traj.demes), t_max, final_horizon, nodes, edges)
end

# ------------------------------------------------------------------------------
# 2. Exact Forward-in-Time Gillespie ReMASTER-ARG Simulator (Individual Hosts!)
# ------------------------------------------------------------------------------

struct _HostEvent
    time::Float64
    kind::UInt8   # 1 = I1->I1 trans, 2 = I2->I1 reassort trans, 3 = superinfection I1+I1->I1+I2, 4 = I2->I1 resolve
    donor::Int    # host ID of donor
    recip::Int    # host ID of recipient (or created host)
    seg_choice::UInt64  # for kind==2: bitmask of segments drawn from slot A (rest from slot B)
end

"""
    simulate_remaster_arg(m::SIRCoinfectionModel, tspan, nsamples; nsegments=2, min_final_I1=nsamples, max_attempts=200, rng=Random.default_rng())

Exact **individual-host forward Gillespie SSA + backward ARG reconstruction** for
`SIRCoinfectionModel` (`S, I1, I2, R`). Zero dependency on `SLiM.jl`!

Tracks every singly-infected host (`I1`, 1 viral slot) and co-infected host (`I2`, 2 viral
slots `(A, B)`), draws independent uniform `p = 1/2` segment inheritance whenever a
co-infected host infects a susceptible host, and then traces `nsamples` randomly sampled
`I1` hosts at `tspan[2]` backward through the recorded event log to produce the **exact**
true `ReassortmentARG` of the finite-population stochastic epidemic!

Returns `(arg, summary)` where `summary` contains the stochastic `(times, S, I1, I2, R)` trajectory.
"""
function simulate_remaster_arg(
    m::SIRCoinfectionModel{Float64},
    tspan::Tuple{Float64, Float64},
    nsamp::Int;
    nsegments::Int = 2,
    segment_names::Vector{String} = ["seg_$s" for s in 1:nsegments],
    min_final_I1::Int = max(nsamp, 2),
    max_attempts::Int = 200,
    rng::AbstractRNG = Random.default_rng()
)
    N_int = round(Int, m.N)
    I0_int = round(Int, m.I0)
    full_m = full_segment_mask(nsegments)

    for attempt in 1:max_attempts
        t = tspan[1]
        t_end = tspan[2]
        S = N_int - I0_int
        R = 0
        # Active host ID lists for O(1) uniform random selection & swap-pop deletion
        I1_hosts = collect(1:I0_int)
        I2_hosts = Int[]
        next_host_id = I0_int + 1

        events = _HostEvent[]
        sizehint!(events, 4 * N_int)
        t_hist = Float64[t]
        S_hist = Int[S]
        I1_hist = Int[length(I1_hosts)]
        I2_hist = Int[0]
        R_hist = Int[0]

        invN = 1.0 / m.N

        while t < t_end
            n1 = length(I1_hosts)
            n2 = length(I2_hosts)
            (n1 + n2 == 0) && break

            r_tr1 = m.β * S * n1 * invN
            r_tr2 = m.β2 * S * n2 * invN
            r_co = n1 >= 2 ? m.σ_co * m.β * n1 * (n1 - 1) * invN : 0.0
            r_rec1 = m.γ * n1
            r_rec2 = m.γ2 * n2
            r_res = m.η * n2

            tot = r_tr1 + r_tr2 + r_co + r_rec1 + r_rec2 + r_res
            tot <= 0.0 && break
            dt = randexp(rng) / tot
            if t + dt > t_end
                t = t_end
                push!(t_hist, t); push!(S_hist, S); push!(I1_hist, n1); push!(I2_hist, n2); push!(R_hist, R)
                break
            end
            t += dt
            u = rand(rng) * tot

            if u <= r_tr1
                # S + I1 -> I1 + I1
                donor = I1_hosts[rand(rng, 1:n1)]
                child = next_host_id; next_host_id += 1
                S -= 1
                push!(I1_hosts, child)
                push!(events, _HostEvent(t, 0x01, donor, child, full_m))
            elseif u <= r_tr1 + r_tr2
                # S + I2 -> I1 + I2 (independent uniform segment draw from slots A vs B)
                donor = I2_hosts[rand(rng, 1:n2)]
                child = next_host_id; next_host_id += 1
                S -= 1
                push!(I1_hosts, child)
                seg_A = UInt64(0)
                for s in 1:nsegments
                    if rand(rng, Bool)
                        seg_A |= segment_bit(s)
                    end
                end
                push!(events, _HostEvent(t, 0x02, donor, child, seg_A))
            elseif u <= r_tr1 + r_tr2 + r_co
                # I1 + I1 -> I1 + I2 (donor superinfects recipient)
                i_d = rand(rng, 1:n1)
                i_r = rand(rng, 1:(n1 - 1))
                i_r >= i_d && (i_r += 1)
                donor = I1_hosts[i_d]
                recip = I1_hosts[i_r]
                # Remove recip from I1_hosts (swap-pop), add to I2_hosts
                I1_hosts[i_r] = I1_hosts[end]
                pop!(I1_hosts)
                push!(I2_hosts, recip)
                push!(events, _HostEvent(t, 0x03, donor, recip, UInt64(0)))
            elseif u <= r_tr1 + r_tr2 + r_co + r_rec1
                # I1 -> R
                i_r = rand(rng, 1:n1)
                I1_hosts[i_r] = I1_hosts[end]
                pop!(I1_hosts)
                R += 1
            elseif u <= r_tr1 + r_tr2 + r_co + r_rec1 + r_rec2
                # I2 -> R
                i_r = rand(rng, 1:n2)
                I2_hosts[i_r] = I2_hosts[end]
                pop!(I2_hosts)
                R += 1
            else
                # I2 -> I1 (one slot wins, randomly A or B)
                i_r = rand(rng, 1:n2)
                host = I2_hosts[i_r]
                I2_hosts[i_r] = I2_hosts[end]
                pop!(I2_hosts)
                push!(I1_hosts, host)
                win_A = rand(rng, Bool) ? full_m : UInt64(0)
                push!(events, _HostEvent(t, 0x04, host, host, win_A))
            end

            if t - t_hist[end] >= 0.25
                push!(t_hist, t); push!(S_hist, S); push!(I1_hist, length(I1_hosts)); push!(I2_hist, length(I2_hosts)); push!(R_hist, R)
            end
        end

        length(I1_hosts) >= min_final_I1 || continue

        # Sample `nsamp` distinct I1 hosts at t_end and reconstruct exact backward ARG!
        sampled_hosts = sample(rng, I1_hosts, nsamp; replace = false)

        nodes = ARGNode[]
        edges = ARGEdge[]
        sizehint!(nodes, 4 * nsamp)
        sizehint!(edges, 6 * nsamp)

        # Map (host_id, slot::UInt8) -> (node_id, mask, node_height)
        # slot == 0x01 for I1 (or I2 slot A), slot == 0x02 for I2 slot B
        active_map = Dict{Tuple{Int, UInt8}, Tuple{Int, UInt64, Float64}}()
        seg_counts = fill(nsamp, nsegments)

        for (i, hid) in enumerate(sampled_hosts)
            push!(nodes, ARGNode(i, NODE_SAMPLE, t_end, 0.0, 1, full_m, "tip_$i"))
            active_map[(hid, 0x01)] = (i, full_m, 0.0)
        end

        # Helper: merge an arriving lineage `(nid, mask, nh)` into slot `key = (host, slot)` at height `h_ev`
        function _place_or_coalesce!(key::Tuple{Int, UInt8}, nid::Int, mask::UInt64, nh::Float64, t_ev::Float64, h_ev::Float64)
            if haskey(active_map, key)
                ex_id, ex_mask, ex_h = active_map[key]
                union_m = ex_mask | mask
                overlap = ex_mask & mask
                for s in 1:nsegments
                    if (overlap & segment_bit(s)) != UInt64(0)
                        seg_counts[s] -= 1
                    end
                end
                cid = length(nodes) + 1
                push!(nodes, ARGNode(cid, NODE_COALESCENCE, t_ev, h_ev, 1, union_m, ""))
                push!(edges, ARGEdge(cid, ex_id, ex_mask, max(0.0, h_ev - ex_h)))
                push!(edges, ARGEdge(cid, nid, mask, max(0.0, h_ev - nh)))
                active_map[key] = (cid, union_m, h_ev)
            else
                active_map[key] = (nid, mask, nh)
            end
        end

        # Walk backward through recorded host events!
        for k in length(events):-1:1
            length(active_map) <= 1 && break
            ev = events[k]
            h_ev = max(0.0, t_end - ev.time)

            if ev.kind == 0x01
                # Forward: donor (I1) -> recip (I1)
                rkey = (ev.recip, 0x01)
                if haskey(active_map, rkey)
                    nid, mask, nh = pop!(active_map, rkey)
                    _place_or_coalesce!((ev.donor, 0x01), nid, mask, nh, ev.time, h_ev)
                end

            elseif ev.kind == 0x02
                # Forward: donor (I2, slots A & B) -> recip (I1) with seg_choice from A, ~seg_choice from B
                rkey = (ev.recip, 0x01)
                if haskey(active_map, rkey)
                    nid, mask, nh = pop!(active_map, rkey)
                    # Only split segments that haven't already reached MRCA!
                    active_bits = UInt64(0)
                    for s in 1:nsegments
                        bit = segment_bit(s)
                        if (mask & bit) != UInt64(0) && seg_counts[s] > 1
                            active_bits |= bit
                        end
                    end
                    mA = active_bits & ev.seg_choice
                    mB = active_bits & ~ev.seg_choice
                    mrca_bits = mask & ~active_bits
                    if mA != UInt64(0) && mB != UInt64(0)
                        # True reassortment node!
                        rid = length(nodes) + 1
                        m_left_full = mA | mrca_bits
                        push!(nodes, ARGNode(rid, NODE_REASSORTMENT, ev.time, h_ev, 1, mask, m_left_full, mB, ""))
                        push!(edges, ARGEdge(rid, nid, mask, max(0.0, h_ev - nh)))
                        _place_or_coalesce!((ev.donor, 0x01), rid, m_left_full, h_ev, ev.time, h_ev)
                        _place_or_coalesce!((ev.donor, 0x02), rid, mB, h_ev, ev.time, h_ev)
                    elseif mA != UInt64(0)
                        _place_or_coalesce!((ev.donor, 0x01), nid, mask, nh, ev.time, h_ev)
                    elseif mB != UInt64(0)
                        _place_or_coalesce!((ev.donor, 0x02), nid, mask, nh, ev.time, h_ev)
                    else
                        # All bits already MRCA'd; pass to slot A
                        _place_or_coalesce!((ev.donor, 0x01), nid, mask, nh, ev.time, h_ev)
                    end
                end

            elseif ev.kind == 0x03
                # Forward: donor (I1) superinfects recip (I1) -> recip becomes I2 (slot A = recip, slot B = donor)
                # Backward: slot A stays on (recip, 0x01); slot B moves to (donor, 0x01)!
                bkey = (ev.recip, 0x02)
                if haskey(active_map, bkey)
                    nid, mask, nh = pop!(active_map, bkey)
                    _place_or_coalesce!((ev.donor, 0x01), nid, mask, nh, ev.time, h_ev)
                end

            elseif ev.kind == 0x04
                # Forward: I2 resolved to I1 keeping slot A (if seg_choice != 0) or slot B
                rkey = (ev.recip, 0x01)
                if haskey(active_map, rkey) && ev.seg_choice == UInt64(0)
                    nid, mask, nh = pop!(active_map, rkey)
                    _place_or_coalesce!((ev.recip, 0x02), nid, mask, nh, ev.time, h_ev)
                end
            end
        end

        horizon = length(active_map) <= 1 ? (isempty(nodes) ? 0.0 : maximum(n.height for n in nodes)) : (t_end - tspan[1])
        arg = ReassortmentARG(nsegments, segment_names, ["I"], t_end, horizon, nodes, edges)
        summary = (times = t_hist, S = S_hist, I1 = I1_hist, I2 = I2_hist, R = R_hist)
        return arg, summary
    end

    error("simulate_remaster_arg failed to reach min_final_I1=$min_final_I1 in $max_attempts attempts")
end
