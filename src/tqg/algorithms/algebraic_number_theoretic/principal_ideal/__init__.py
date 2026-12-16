"""Principal Ideal subroutine package (`tqg.algorithms.algebraic_number_theoretic.principal_ideal`)."""

from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import (
    babai_log_unit_cvp_round,
    build_bivariate_pip_oracle_table,
    build_cyclotomic_unit_basis,
    check_z_sqrtd_ideal_invertible,
    decode_bivariate_pip_qft_distribution,
    evaluate_principal_ideal_exact,
    hermite_normal_form_int,
    ideal_from_z_sqrtd_generator,
    solve_arbitrary_degree_s_unit_pip_exact,
    solve_cyclotomic_short_pip_exact,
    solve_imaginary_quadratic_principal_ideal_exact,
    solve_pell_and_factoring_via_pip_exact,
    solve_real_quadratic_principal_ideal_exact,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
    ALGO_SLUG,
    PrincipalIdealHyperparams,
    PrincipalIdealParams,
    analyze_principal_ideal,
    estimate_principal_ideal_complexity_profile,
    resolve_principal_ideal_specification,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.subroutine import (
    PrincipalIdeal,
    PrincipalIdealProblem,
)

__all__ = [
    "ALGO_SLUG",
    "PrincipalIdeal",
    "PrincipalIdealProblem",
    "PrincipalIdealParams",
    "PrincipalIdealHyperparams",
    "analyze_principal_ideal",
    "estimate_principal_ideal_complexity_profile",
    "resolve_principal_ideal_specification",
    "check_z_sqrtd_ideal_invertible",
    "ideal_from_z_sqrtd_generator",
    "solve_real_quadratic_principal_ideal_exact",
    "solve_imaginary_quadratic_principal_ideal_exact",
    "hermite_normal_form_int",
    "solve_arbitrary_degree_s_unit_pip_exact",
    "build_cyclotomic_unit_basis",
    "babai_log_unit_cvp_round",
    "solve_cyclotomic_short_pip_exact",
    "solve_pell_and_factoring_via_pip_exact",
    "build_bivariate_pip_oracle_table",
    "decode_bivariate_pip_qft_distribution",
    "evaluate_principal_ideal_exact",
]
