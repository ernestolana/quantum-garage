"""Class Group subroutine package (`tqg.algorithms.algebraic_number_theoretic.class_group`)."""

from tqg.algorithms.algebraic_number_theoretic.class_group.common import (
    build_dual_relation_lattice_qft_distribution,
    build_gauss_composition_permutation_unitary,
    compose_binary_quadratic_forms,
    compute_exact_class_group_reference,
    compute_form_order_exact,
    enumerate_reduced_binary_quadratic_forms,
    evaluate_class_group_exact,
    power_binary_quadratic_form,
    principal_binary_quadratic_form,
    reduce_binary_quadratic_form,
    smith_normal_form_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
    ALGO_SLUG,
    ClassGroupHyperparams,
    ClassGroupParams,
    analyze_class_group,
    estimate_class_group_complexity_profile,
    resolve_class_group_specification,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.subroutine import (
    ClassGroup,
    IdealClassGroup,
)

__all__ = [
    "ALGO_SLUG",
    "ClassGroup",
    "IdealClassGroup",
    "ClassGroupParams",
    "ClassGroupHyperparams",
    "analyze_class_group",
    "estimate_class_group_complexity_profile",
    "resolve_class_group_specification",
    "reduce_binary_quadratic_form",
    "principal_binary_quadratic_form",
    "enumerate_reduced_binary_quadratic_forms",
    "compose_binary_quadratic_forms",
    "power_binary_quadratic_form",
    "compute_form_order_exact",
    "smith_normal_form_class_group",
    "build_gauss_composition_permutation_unitary",
    "build_dual_relation_lattice_qft_distribution",
    "evaluate_class_group_exact",
    "compute_exact_class_group_reference",
]
