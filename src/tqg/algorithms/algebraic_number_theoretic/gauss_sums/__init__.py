"""Gauss Sums subroutine package (`tqg.algorithms.algebraic_number_theoretic.gauss_sums`)."""

from tqg.algorithms.algebraic_number_theoretic.gauss_sums.common import (
    build_binary_extension_trace_cnot_network,
    build_vandam_seroussi_gauss_operators,
    compute_exact_gauss_sums_reference,
    decompose_zn_unit_group,
    dirichlet_character_conductor,
    evaluate_gauss_sum_exact,
    evaluate_modular_factorial_via_jacobi_sums,
    evaluate_potts_iccc_via_gauss_sums,
    find_primitive_element_extension,
    find_primitive_root_prime_power,
    gf_poly_mul,
    gf_poly_pow,
    gf_trace_element,
    ramanujan_sum_exact,
    recover_discrete_log_via_gauss_sums,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
    ALGO_SLUG,
    GaussSumsHyperparams,
    GaussSumsParams,
    analyze_gauss_sums,
    estimate_gauss_sums_complexity_profile,
    resolve_gauss_sums_specification,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.subroutine import (
    FiniteFieldGaussSums,
    GaussSums,
)

__all__ = [
    "ALGO_SLUG",
    "GaussSums",
    "FiniteFieldGaussSums",
    "GaussSumsParams",
    "GaussSumsHyperparams",
    "analyze_gauss_sums",
    "estimate_gauss_sums_complexity_profile",
    "resolve_gauss_sums_specification",
    "ramanujan_sum_exact",
    "decompose_zn_unit_group",
    "dirichlet_character_conductor",
    "find_primitive_root_prime_power",
    "find_primitive_element_extension",
    "gf_poly_mul",
    "gf_poly_pow",
    "gf_trace_element",
    "build_binary_extension_trace_cnot_network",
    "recover_discrete_log_via_gauss_sums",
    "evaluate_potts_iccc_via_gauss_sums",
    "evaluate_modular_factorial_via_jacobi_sums",
    "evaluate_gauss_sum_exact",
    "build_vandam_seroussi_gauss_operators",
    "compute_exact_gauss_sums_reference",
]
