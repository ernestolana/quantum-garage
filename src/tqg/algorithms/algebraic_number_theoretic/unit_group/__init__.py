"""Unit Group subroutine package (`tqg.algorithms.algebraic_number_theoretic.unit_group`)."""

from tqg.algorithms.algebraic_number_theoretic.unit_group.common import (
    algebraic_norm_and_inverse_exact,
    build_unit_lattice_hsp_state_matrix,
    companion_multiplication_matrix_sympy,
    compute_archimedean_log_embedding,
    compute_s_unit_valuation_kernel_exact,
    compute_torsion_order_exact,
    decode_dual_unit_lattice_qft_distribution,
    evaluate_compact_unit_representation,
    evaluate_unit_group_exact,
    multiply_number_field_elements,
    ordered_field_embeddings,
    power_number_field_element,
    solve_real_quadratic_maximal_order_unit_exact,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
    ALGO_SLUG,
    UnitGroupHyperparams,
    UnitGroupParams,
    analyze_unit_group,
    estimate_unit_group_complexity_profile,
    resolve_unit_group_specification,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.subroutine import (
    NumberFieldUnitGroup,
    UnitGroup,
)

__all__ = [
    "ALGO_SLUG",
    "UnitGroup",
    "NumberFieldUnitGroup",
    "UnitGroupParams",
    "UnitGroupHyperparams",
    "analyze_unit_group",
    "estimate_unit_group_complexity_profile",
    "resolve_unit_group_specification",
    "companion_multiplication_matrix_sympy",
    "multiply_number_field_elements",
    "algebraic_norm_and_inverse_exact",
    "power_number_field_element",
    "ordered_field_embeddings",
    "compute_archimedean_log_embedding",
    "evaluate_compact_unit_representation",
    "solve_real_quadratic_maximal_order_unit_exact",
    "compute_torsion_order_exact",
    "compute_s_unit_valuation_kernel_exact",
    "build_unit_lattice_hsp_state_matrix",
    "decode_dual_unit_lattice_qft_distribution",
    "evaluate_unit_group_exact",
]
