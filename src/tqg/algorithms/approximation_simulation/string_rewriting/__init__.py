"""String Rewriting subroutine package (`tqg.algorithms.approximation_simulation.string_rewriting`)."""

from tqg.algorithms.approximation_simulation.string_rewriting.common import (
    build_lazy_markov_and_laplacian_matrices,
    compute_central_difference_weights,
    compute_thue_congruence_component,
    decode_basis_index_to_string,
    encode_string_to_basis_index,
    enumerate_combinatorial_rewriting_matrix,
    evaluate_string_rewriting_exact,
    reconstruct_delta_from_jw_qpe_probabilities,
)
from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
    StringRewritingHyperparams,
    StringRewritingParams,
    analyze_string_rewriting,
    build_srs_pauli_operators,
    compute_parikh_invariants,
    estimate_chebyshev_rewriting_degree,
    estimate_string_rewriting_complexity_profile,
    evaluate_cyk_cfg_derivations,
    resolve_string_rewriting_specification,
)
from tqg.algorithms.approximation_simulation.string_rewriting.subroutine import (
    StringRewriting,
)

__all__ = [
    "StringRewriting",
    "StringRewritingParams",
    "StringRewritingHyperparams",
    "analyze_string_rewriting",
    "build_srs_pauli_operators",
    "compute_parikh_invariants",
    "estimate_chebyshev_rewriting_degree",
    "estimate_string_rewriting_complexity_profile",
    "evaluate_cyk_cfg_derivations",
    "resolve_string_rewriting_specification",
    "encode_string_to_basis_index",
    "decode_basis_index_to_string",
    "compute_thue_congruence_component",
    "enumerate_combinatorial_rewriting_matrix",
    "build_lazy_markov_and_laplacian_matrices",
    "compute_central_difference_weights",
    "evaluate_string_rewriting_exact",
]
