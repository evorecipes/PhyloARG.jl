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
       write_extended_newick,
       NodeTable,
       EdgeTable,
       RecombinationTable,
       TreeSequenceARG,
       breakpoints,
       reassortment_to_tree_sequence,
       parse_extended_newick,
       parse_coalre_nexus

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
       reassort_sc_particle_logpdf,
       constant_coalre_logpdf,
       profile_constant_coalre_logpdf,
       single_tree_sc_logpdf

export congruent_pair_audit,
       expected_fim,
       zoonotic_colocation_audit

export fit_reassort_sc_mle,
       sample_reassort_sc_hmc,
       simulate_stochastic_tfgyc,
       sample_reassort_sc_pmmh

export CoinfectionReactionSpec,
       classify_coinfection_reactions,
       reaction_system_to_tfgyc

export Alignment,
       SitePatterns,
       AbstractSubstitutionModel,
       HKY85,
       JC69,
       GTR,
       DiscreteGamma,
       UCLNClock,
       ucln_logprior,
       ntaxa,
       nsites,
       read_fasta,
       compress_patterns,
       hky85_transition_matrix,
       transition_matrix,
       tree_sequence_loglik,
       branch_collapse_supports,
       branch_alrt_supports,
       arg_sequence_loglik,
       simulate_arg_sequences

export tree_to_shared_arg,
       run_joint_arg_mcmc,
       run_tempered_arg_mcmc

export JointSkylineModel,
       CoupledSkylineModel,
       SkylineSufficientStats,
       skyline_sufficient_stats,
       skyline_reassort_logpdf,
       gmrf_logprior,
       bivariate_gmrf_logprior,
       fit_joint_skyline,
       sample_joint_skyline_hmc,
       fit_coupled_skyline

export RecombinationMap,
       sequence_length,
       rate_at,
       integrate_map,
       tree_sequence_sc_logpdf,
       simulate_tree_sequence_arg,
       tree_sequence_sequence_loglik,
       tree_to_tree_sequence,
       run_tree_sequence_mcmc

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
include("tree_sequence.jl")
include("models.jl")
include("simulate.jl")
include("reassort_sc.jl")
include("identifiability.jl")
include("inference.jl")
include("reaction_compiler.jl")
include("sequences.jl")
include("network_mcmc.jl")
include("skyline.jl")
include("tree_sequence_inference.jl")
include("sesmc_prime.jl")

end # module PhyloARG
