"""Discrete-log subroutine package (`tqg.algorithms.algebraic_number_theoretic.discrete_log`)."""

from tqg.algorithms.algebraic_number_theoretic.discrete_log.common import (
    analyze_semigroup_orbit,
    build_group_multiplication_unitaries,
    build_qft_zr_matrix,
    chinese_remainder_reconstruct,
    ec_point_add,
    ec_point_order,
    ec_scalar_mul,
    ekera_short_dlp_lattice_recover,
    enumerate_ec_points,
    evaluate_discrete_log_exact,
    lagrange_gauss_2d_reduce,
    multiplicative_order,
    pohlig_hellman_2adic_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
    ALGO_SLUG,
    DiscreteLogHyperparams,
    DiscreteLogParams,
    analyze_discrete_log,
    estimate_discrete_log_complexity_profile,
    resolve_discrete_log_specification,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.subroutine import (
    DiscreteLog,
    DiscreteLogarithm,
)

__all__ = [
    "ALGO_SLUG",
    "DiscreteLog",
    "DiscreteLogarithm",
    "DiscreteLogParams",
    "DiscreteLogHyperparams",
    "analyze_discrete_log",
    "estimate_discrete_log_complexity_profile",
    "resolve_discrete_log_specification",
    "multiplicative_order",
    "pohlig_hellman_2adic_discrete_log",
    "chinese_remainder_reconstruct",
    "ec_point_add",
    "ec_scalar_mul",
    "ec_point_order",
    "enumerate_ec_points",
    "analyze_semigroup_orbit",
    "lagrange_gauss_2d_reduce",
    "ekera_short_dlp_lattice_recover",
    "evaluate_discrete_log_exact",
    "build_qft_zr_matrix",
    "build_group_multiplication_unitaries",
]
