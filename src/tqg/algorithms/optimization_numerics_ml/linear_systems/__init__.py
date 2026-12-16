"""Linear Systems subroutine package (`tqg.algorithms.optimization_numerics_ml.linear_systems`)."""

from tqg.algorithms.optimization_numerics_ml.linear_systems.common import (
    apply_matrix_function_exact,
    build_costa_adiabatic_operators,
    build_jordan_wielandt_dilation,
    build_spai_preconditioner,
    build_wossnig_frobenius_block_encoding,
    compute_cks_chebyshev_coefficients,
    compute_exact_linear_systems_reference,
    evaluate_linear_system_exact,
    evaluate_odd_chebyshev_matrix_polynomial,
    evaluate_parametric_linear_system_exact,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
    ALGO_SLUG,
    LinearSystemsHyperparams,
    LinearSystemsParams,
    analyze_linear_systems,
    estimate_linear_systems_complexity_profile,
    resolve_linear_systems_specification,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.subroutine import (
    LinearSystems,
    QuantumLinearSystems,
)

__all__ = [
    "ALGO_SLUG",
    "LinearSystems",
    "QuantumLinearSystems",
    "LinearSystemsParams",
    "LinearSystemsHyperparams",
    "analyze_linear_systems",
    "estimate_linear_systems_complexity_profile",
    "resolve_linear_systems_specification",
    "build_jordan_wielandt_dilation",
    "build_spai_preconditioner",
    "compute_cks_chebyshev_coefficients",
    "evaluate_odd_chebyshev_matrix_polynomial",
    "build_costa_adiabatic_operators",
    "build_wossnig_frobenius_block_encoding",
    "apply_matrix_function_exact",
    "evaluate_linear_system_exact",
    "evaluate_parametric_linear_system_exact",
    "compute_exact_linear_systems_reference",
]
