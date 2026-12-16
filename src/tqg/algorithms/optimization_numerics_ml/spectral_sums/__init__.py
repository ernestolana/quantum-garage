"""Estimating Determinants and Other Spectral Sums subroutine package
(`tqg.algorithms.optimization_numerics_ml.spectral_sums`).
"""

from tqg.algorithms.optimization_numerics_ml.spectral_sums.common import (
    build_jordan_wielandt_hermitian_dilation,
    compute_chebyshev_spectral_coefficients,
    compute_exact_spectral_sums_reference,
    evaluate_chebyshev_matrix_series,
    evaluate_frullani_schwinger_logdet_quadrature,
    evaluate_kirchhoff_spanning_trees_exact,
    evaluate_mercator_logdet_series,
    evaluate_parametric_spectral_sum_exact,
    evaluate_spectral_sum_exact,
    verify_hadamard_determinant_inequality,
    verify_jacobi_determinant_derivative,
    verify_jensen_spectral_inequalities,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
    ALGO_SLUG,
    SHORT_ALGO_SLUG,
    SpectralSumsHyperparams,
    SpectralSumsParams,
    analyze_spectral_sums,
    estimate_spectral_sums_complexity_profile,
    resolve_spectral_sums_specification,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.subroutine import (
    EstimatingDeterminantsAndOtherSpectralSums,
    SpectralSums,
)

__all__ = [
    "ALGO_SLUG",
    "SHORT_ALGO_SLUG",
    "SpectralSums",
    "EstimatingDeterminantsAndOtherSpectralSums",
    "SpectralSumsParams",
    "SpectralSumsHyperparams",
    "analyze_spectral_sums",
    "estimate_spectral_sums_complexity_profile",
    "resolve_spectral_sums_specification",
    "build_jordan_wielandt_hermitian_dilation",
    "compute_chebyshev_spectral_coefficients",
    "evaluate_chebyshev_matrix_series",
    "evaluate_mercator_logdet_series",
    "evaluate_frullani_schwinger_logdet_quadrature",
    "verify_jacobi_determinant_derivative",
    "verify_hadamard_determinant_inequality",
    "verify_jensen_spectral_inequalities",
    "evaluate_kirchhoff_spanning_trees_exact",
    "evaluate_parametric_spectral_sum_exact",
    "evaluate_spectral_sum_exact",
    "compute_exact_spectral_sums_reference",
]
