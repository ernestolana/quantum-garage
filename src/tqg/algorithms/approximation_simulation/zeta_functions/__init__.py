"""Zeta Functions subroutine package (`tqg.algorithms.approximation_simulation.zeta_functions`)."""

from tqg.algorithms.approximation_simulation.zeta_functions.common import (
    borwein_dirichlet_eta_weights,
    decode_frobenius_qpe_probabilities,
    decode_jacobian_hsp_probabilities,
    evaluate_fermat_jacobi_zeta_exact,
    evaluate_ihara_zeta_exact,
    evaluate_riemann_dirichlet_exact,
    frobenius_walsh_pauli_terms,
)
from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
    FIRST_RIEMANN_ZERO_IMAG,
    FiniteFieldGF,
    ZetaFunctionHyperparams,
    ZetaFunctionParams,
    analyze_zeta_function,
    compute_cyclic_resultants,
    compute_frobenius_roots_and_angles,
    estimate_zeta_complexity_profile,
    find_irreducible_polynomial_fp,
    point_counts_from_weil_polynomial,
    reconstruct_weil_from_cyclic_resultants,
    resolve_zeta_function_specification,
    weil_polynomial_from_point_counts,
)
from tqg.algorithms.approximation_simulation.zeta_functions.subroutine import (
    ZetaFunctions,
)

__all__ = [
    "ZetaFunctions",
    "ZetaFunctionParams",
    "ZetaFunctionHyperparams",
    "FIRST_RIEMANN_ZERO_IMAG",
    "FiniteFieldGF",
    "find_irreducible_polynomial_fp",
    "weil_polynomial_from_point_counts",
    "point_counts_from_weil_polynomial",
    "compute_frobenius_roots_and_angles",
    "compute_cyclic_resultants",
    "reconstruct_weil_from_cyclic_resultants",
    "resolve_zeta_function_specification",
    "estimate_zeta_complexity_profile",
    "analyze_zeta_function",
    "evaluate_fermat_jacobi_zeta_exact",
    "borwein_dirichlet_eta_weights",
    "evaluate_riemann_dirichlet_exact",
    "evaluate_ihara_zeta_exact",
    "frobenius_walsh_pauli_terms",
    "decode_jacobian_hsp_probabilities",
    "decode_frobenius_qpe_probabilities",
]
