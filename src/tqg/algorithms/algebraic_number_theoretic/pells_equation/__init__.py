"""Pell's Equation subroutine package (`tqg.algorithms.algebraic_number_theoretic.pells_equation`)."""

from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
    baby_step_signed_ideal,
    build_hallgren_infrastructure_oracle_table,
    compose_signed_ideals,
    continued_fraction_convergents_rational,
    decode_hallgren_irrational_qft_distribution,
    decode_principal_ideal_bivariate_qft,
    evaluate_pell_power_product_mod,
    evaluate_pells_equation_exact,
    factor_via_pell_regulator_exact,
    infrastructure_jump_to_distance,
    is_perfect_square_exact,
    reduce_signed_ideal,
    solve_maximal_order_fundamental_unit_exact,
    solve_pell_continued_fraction_exact,
    solve_principal_ideal_infrastructure_exact,
    verify_and_refine_regulator_in_infrastructure,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
    ALGO_SLUG,
    PellsEquationHyperparams,
    PellsEquationParams,
    analyze_pells_equation,
    estimate_pells_equation_complexity_profile,
    resolve_pells_equation_specification,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.subroutine import (
    PellEquation,
    PellsEquation,
)

__all__ = [
    "ALGO_SLUG",
    "PellsEquation",
    "PellEquation",
    "PellsEquationParams",
    "PellsEquationHyperparams",
    "analyze_pells_equation",
    "estimate_pells_equation_complexity_profile",
    "resolve_pells_equation_specification",
    "is_perfect_square_exact",
    "continued_fraction_convergents_rational",
    "baby_step_signed_ideal",
    "reduce_signed_ideal",
    "compose_signed_ideals",
    "infrastructure_jump_to_distance",
    "verify_and_refine_regulator_in_infrastructure",
    "evaluate_pell_power_product_mod",
    "solve_maximal_order_fundamental_unit_exact",
    "solve_pell_continued_fraction_exact",
    "solve_principal_ideal_infrastructure_exact",
    "factor_via_pell_regulator_exact",
    "build_hallgren_infrastructure_oracle_table",
    "decode_hallgren_irrational_qft_distribution",
    "decode_principal_ideal_bivariate_qft",
    "evaluate_pells_equation_exact",
]
