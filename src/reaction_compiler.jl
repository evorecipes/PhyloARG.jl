# ==============================================================================
# reaction_compiler.jl
# Generic stubs for stoichiometric co-infection reaction-network compilation
# (`Catalyst.ReactionSystem` -> `TFGYC`), implemented by the lightweight
# weak-dependency extension `ext/PhyloARGCatalystExt.jl` when `Catalyst` and
# `ModelingToolkit` are loaded.
# ==============================================================================

"""
    CoinfectionReactionSpec

Classification of a reaction in a compartmental epidemiological `ReactionSystem`
with respect to singly-infected species `infected_species` and optional co-infected
species `coinfected_species`:

- `role`:
  - `:transmission` (`1 infected -> 2 infected`, net `+1`)
  - `:coinf_transmission` (`1 co-infected -> 1 co-infected + 1 singly-infected`, generates reassortants!)
  - `:coinfection` (`2 singly-infected -> 1 donor + 1 co-infected`, superinfection)
  - `:migration` (`1 infected -> 1 different infected`, net `0`)
  - `:removal` (`1 infected -> 0 infected`, net `-1`)
  - `:demographic` (uninfected compartments only)
"""
struct CoinfectionReactionSpec
    rx_index::Int
    role::Symbol
    parent_deme::Int
    child_deme::Int
    coinf_species_idx::Int
end

"""
    classify_coinfection_reactions(rs, infected_species; coinfected_species=Any[])

Inspect the stoichiometry of each reaction in a `Catalyst.ReactionSystem` `rs` and classify
it into `:transmission`, `:coinf_transmission`, `:coinfection`, `:migration`, `:removal`,
or `:demographic`. Requires `using Catalyst` to activate `PhyloARGCatalystExt`.
"""
function classify_coinfection_reactions end

"""
    reaction_system_to_tfgyc(rs, infected_species, u0_map, p_map, tspan; coinfected_species=Any[], res=400, phi=1.0) -> TFGYC

Compile a `Catalyst.ReactionSystem` with co-infection reactions into a reverse-time `TFGYC`
demographic trajectory directly usable by `simulate_seccr_arg` and `reassort_sc_logpdf`.
Requires `using Catalyst` to activate `PhyloARGCatalystExt`.
"""
function reaction_system_to_tfgyc end
