"""
    PhyloARG

Pure-Julia **Structured Epidemic Ancestral Recombination & Reassortment Graph (ARG)**
simulation, differentiable `ReassortSC` structured coalescent likelihoods, and phylodynamic
identifiability diagnostics for the `evorecipes` ecosystem.
"""
module PhyloARG

using Distributions
using ForwardDiff
using LinearAlgebra
using Optim
using OrdinaryDiffEqCore
using OrdinaryDiffEqTsit5
using PhyloInterfaces
import PhyloInterfaces: ntips,
                        ninternal,
                        ntotal_nodes,
                        root_node,
                        is_tip,
                        is_root,
                        tip_labels,
                        edge_matrix,
                        branch_lengths,
                        tree_length,
                        tip_dates,
                        tip_states,
                        node_heights,
                        node_times,
                        root_distances,
                        root_height,
                        write_newick,
                        demes,
                        ndemes,
                        trajectory_heights,
                        trajectory_times,
                        birth_matrices,
                        migration_matrices,
                        population_vectors
using Printf
using Random
using SciMLBase
using StableRNGs
using Statistics
using StatsBase

export AbstractPhyloARG,
       AbstractReassortmentNetwork,
       ARGNodeKind,
       NODE_SAMPLE,
       NODE_COALESCENCE,
       NODE_REASSORTMENT,
       NODE_MIGRATION,
       ARGNode,
       ARGEdge,
       ReassortmentARG,
       MarginalTimeTree,
       full_segment_mask,
       segment_bit,
       nactive_segments,
       nsamples,
       nsegments,
       ncoalescences,
       nreassortments,
       reassortment_heights,
       reassortment_times,
       coalescence_heights,
       arg_height,
       arg_total_length,
       validate_arg,
       marginal_tree,
       marginal_subarg,
       write_extended_newick

export TFGYC,
       coinfection_hazards,
       coinfected_populations,
       eval_tfgyc,
       SIRCoinfectionModel,
       SkylineSIRCoinfectionModel,
       ZoonoticCoinfectionModel,
       solve_tfgyc,
       build_congruent_pair

export simulate_seccr_arg,
       simulate_remaster_arg

export reassort_sc_logpdf,
       constant_coalre_logpdf,
       profile_constant_coalre_logpdf,
       single_tree_sc_logpdf

export congruent_pair_audit,
       expected_fim,
       zoonotic_colocation_audit

export fit_reassort_sc_mle,
       sample_reassort_sc_hmc

export CoinfectionReactionSpec,
       classify_coinfection_reactions,
       reaction_system_to_tfgyc

export Alignment,
       SitePatterns,
       HKY85,
       JC69,
       ntaxa,
       nsites,
       read_fasta,
       compress_patterns,
       hky85_transition_matrix,
       tree_sequence_loglik,
       branch_alrt_supports,
       arg_sequence_loglik,
       simulate_arg_sequences

export tree_to_shared_arg,
       run_joint_arg_mcmc

export four_gamete_scan,
       host_recombination_enrichment,
       build_dated_block_tree,
       robinson_foulds_distance,
       sesmc_prime_logpdf,
       sequence_sesmc_prime_logpdf

# Re-export core PhyloInterfaces verbs for convenience
export ntips, ninternal, ntotal_nodes, root_node, tip_labels, edge_matrix,
       branch_lengths, tree_length, tip_dates, tip_states, node_heights,
       node_times, root_height, write_newick, demes, ndemes,
       trajectory_heights, trajectory_times, birth_matrices,
       migration_matrices, population_vectors

include("arg.jl")
include("models.jl")
include("simulate.jl")
include("reassort_sc.jl")
include("identifiability.jl")
include("inference.jl")
include("reaction_compiler.jl")
include("sequences.jl")
include("network_mcmc.jl")
include("sesmc_prime.jl")

end # module PhyloARG
