module PhyloARGCatalystExt

using Catalyst
using ModelingToolkit
using OrdinaryDiffEqTsit5
using PhyloARG
using SciMLBase
using Symbolics

function PhyloARG.classify_coinfection_reactions(
    rs::Catalyst.ReactionSystem,
    infected_species::AbstractVector;
    coinfected_species::AbstractVector = Any[]
)::Vector{PhyloARG.CoinfectionReactionSpec}
    rxs = Catalyst.reactions(rs)
    inf_syms = Num.(infected_species)
    co_syms = Num.(coinfected_species)
    specs = PhyloARG.CoinfectionReactionSpec[]
    sizehint!(specs, length(rxs))

    for (idx, rx) in enumerate(rxs)
        sub_inf = Int[]
        sub_co = Int[]
        for (s, st) in zip(rx.substrates, rx.substoich)
            ns = Num(s)
            k = findfirst(x -> isequal(ns, x), inf_syms)
            if k !== nothing
                for _ in 1:Int(st); push!(sub_inf, k); end
            end
            c = findfirst(x -> isequal(ns, x), co_syms)
            if c !== nothing
                for _ in 1:Int(st); push!(sub_co, c); end
            end
        end

        prod_inf = Int[]
        prod_co = Int[]
        for (p, pt) in zip(rx.products, rx.prodstoich)
            np = Num(p)
            k = findfirst(x -> isequal(np, x), inf_syms)
            if k !== nothing
                for _ in 1:Int(pt); push!(prod_inf, k); end
            end
            c = findfirst(x -> isequal(np, x), co_syms)
            if c !== nothing
                for _ in 1:Int(pt); push!(prod_co, c); end
            end
        end

        if length(sub_co) == 1 && isempty(sub_inf) && length(prod_co) == 1 && length(prod_inf) == 1
            # Co-infected host transmits to susceptible -> creates singly-infected child in prod_inf[1]
            # (reassortant-producing transmission!)
            push!(specs, PhyloARG.CoinfectionReactionSpec(idx, :coinf_transmission, sub_co[1], prod_inf[1], sub_co[1]))
        elseif length(sub_inf) == 2 && isempty(sub_co) && length(prod_inf) == 1 && length(prod_co) == 1
            # Superinfection: I_k + I_l -> I_k + I2_m
            donor = prod_inf[1]
            recip = sub_inf[1] == donor ? sub_inf[2] : sub_inf[1]
            push!(specs, PhyloARG.CoinfectionReactionSpec(idx, :coinfection, donor, recip, prod_co[1]))
        elseif length(sub_inf) == 1 && isempty(sub_co) && length(prod_inf) == 2 && isempty(prod_co)
            parent_k = sub_inf[1]
            child_l = prod_inf[1] == parent_k ? prod_inf[2] : prod_inf[1]
            push!(specs, PhyloARG.CoinfectionReactionSpec(idx, :transmission, parent_k, child_l, 0))
        elseif length(sub_inf) == 1 && isempty(sub_co) && length(prod_inf) == 1 && isempty(prod_co) && sub_inf[1] != prod_inf[1]
            push!(specs, PhyloARG.CoinfectionReactionSpec(idx, :migration, sub_inf[1], prod_inf[1], 0))
        elseif (length(sub_inf) == 1 && isempty(sub_co) && isempty(prod_inf) && isempty(prod_co))
            push!(specs, PhyloARG.CoinfectionReactionSpec(idx, :removal, sub_inf[1], 0, 0))
        else
            push!(specs, PhyloARG.CoinfectionReactionSpec(idx, :demographic, 0, 0, 0))
        end
    end
    return specs
end

function PhyloARG.reaction_system_to_tfgyc(
    rs::Catalyst.ReactionSystem,
    infected_species::AbstractVector,
    u0_map,
    p_map,
    tspan::Tuple{Float64, Float64};
    coinfected_species::AbstractVector = Any[],
    coinf_deme_map::Vector{Int} = collect(1:length(coinfected_species)),
    res::Int = 400,
    phi::Float64 = 1.0,
    reltol::Float64 = 1e-9,
    abstol::Float64 = 1e-11
)::PhyloARG.TFGYC{Float64}
    specs = PhyloARG.classify_coinfection_reactions(rs, infected_species; coinfected_species = coinfected_species)
    odesys = complete(Catalyst.ode_model(rs))
    saveat = collect(range(tspan[1], tspan[2]; length = res))
    sol = solve(ODEProblem(odesys, u0_map, tspan, p_map), Tsit5();
                saveat = saveat, reltol = reltol, abstol = abstol)
    SciMLBase.successful_retcode(sol) || error("Catalyst ODE integration failed: $(sol.retcode)")

    m = length(infected_species)
    demes = [String(Symbolics.tosymbol(s; escape = false)) for s in infected_species]
    comb = Catalyst.get_combinatoric_ratelaws(rs)
    spcs = Catalyst.species(rs)
    ps = Catalyst.parameters(rs)
    t_var = ModelingToolkit.get_iv(rs)
    rxs = Catalyst.reactions(rs)
    rate_laws = [Num(Catalyst.oderatelaw(rxs[sp.rx_index]; combinatoric_ratelaw = comb)) for sp in specs]
    compiled_rates = [Symbolics.build_function(rl, spcs, ps, t_var; expression = Val{false}) for rl in rate_laws]

    p_dict = Dict(Num(k) => Float64(v) for (k, v) in p_map)
    p_vec = [p_dict[Num(pr)] for pr in ps]
    sp_vecs = [sol[s] for s in spcs]
    inf_vecs = [sol[s] for s in infected_species]
    co_vecs = [sol[s] for s in coinfected_species]

    times_rev = reverse(Float64.(sol.t))
    nt = length(times_rev)
    heights = [max(0.0, times_rev[1] - t) for t in times_rev]
    Fs = Vector{Matrix{Float64}}(undef, nt)
    Gs = Vector{Matrix{Float64}}(undef, nt)
    Ys = Vector{Vector{Float64}}(undef, nt)
    Ds = Vector{Vector{Float64}}(undef, nt)
    Rs = Vector{Vector{Float64}}(undef, nt)
    I2s = Vector{Vector{Float64}}(undef, nt)
    Ss = Vector{Vector{Float64}}(undef, nt)
    u_buf = zeros(Float64, length(spcs))

    for idx in 1:nt
        fi = nt - idx + 1
        t_val = Float64(sol.t[fi])
        for j in eachindex(spcs)
            u_buf[j] = max(0.0, Float64(sp_vecs[j][fi]))
        end
        F = zeros(Float64, m, m)
        G = zeros(Float64, m, m)
        I1 = [max(1e-9, Float64(inf_vecs[k][fi])) for k in 1:m]
        I2_by_deme = zeros(Float64, m)
        for (ci, vec_c) in enumerate(co_vecs)
            d_k = coinf_deme_map[ci]
            I2_by_deme[d_k] += max(0.0, Float64(vec_c[fi]))
        end
        Y = I1 .+ I2_by_deme
        D = zeros(Float64, m)
        R_flux = zeros(Float64, m)

        for (r_i, sp) in enumerate(specs)
            sp.role === :demographic && continue
            r_val = max(0.0, Float64(compiled_rates[r_i](u_buf, p_vec, t_val)))
            if sp.role === :transmission
                F[sp.parent_deme, sp.child_deme] += phi * r_val
            elseif sp.role === :coinf_transmission
                d_parent = coinf_deme_map[sp.coinf_species_idx]
                F[d_parent, sp.child_deme] += phi * r_val
                R_flux[sp.child_deme] += r_val
            elseif sp.role === :migration
                G[sp.parent_deme, sp.child_deme] += r_val
            elseif sp.role === :removal
                D[sp.parent_deme] += r_val
            end
        end

        Fs[idx] = F
        Gs[idx] = G
        Ys[idx] = Y
        Ds[idx] = D
        Rs[idx] = R_flux ./ I1
        I2s[idx] = I2_by_deme
        Ss[idx] = zeros(Float64, m)
    end

    return PhyloARG.TFGYC{Float64}(times_rev, heights, Fs, Gs, Ys, Ds, Rs, I2s, Ss, demes)
end

end # module PhyloARGCatalystExt
