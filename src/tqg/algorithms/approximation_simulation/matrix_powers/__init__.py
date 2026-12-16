"""Matrix Powers subroutine package (`tqg.algorithms.approximation_simulation.matrix_powers`)."""

from tqg.algorithms.approximation_simulation.matrix_powers.common import (
    build_jordan_wielandt_hermitian_dilation,
    compute_central_difference_derivative_weights,
    compute_exact_matrix_powers_reference,
    evaluate_exact_matrix_power_quantity,
    reconstruct_moments_from_jw_qpe_probabilities,
    resolve_problem_endpoints,
    resolve_state_vector_big,
)
from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    MatrixPowersHyperparams,
    MatrixPowersParams,
    analyze_matrix_powers,
    compute_chebyshev_monomial_coefficients,
    compute_hypercube_walk_moment_exact,
    estimate_chebyshev_monomial_degree,
    estimate_matrix_powers_complexity_profile,
    resolve_matrix_powers_specification,
)
from tqg.algorithms.approximation_simulation.matrix_powers.subroutine import (
    MatrixPowers,
)

__all__ = [
    "MatrixPowers",
    "MatrixPowersParams",
    "MatrixPowersHyperparams",
    "analyze_matrix_powers",
    "compute_chebyshev_monomial_coefficients",
    "estimate_chebyshev_monomial_degree",
    "compute_hypercube_walk_moment_exact",
    "estimate_matrix_powers_complexity_profile",
    "resolve_matrix_powers_specification",
    "resolve_state_vector_big",
    "resolve_problem_endpoints",
    "build_jordan_wielandt_hermitian_dilation",
    "compute_central_difference_derivative_weights",
    "reconstruct_moments_from_jw_qpe_probabilities",
    "evaluate_exact_matrix_power_quantity",
    "compute_exact_matrix_powers_reference",
]
