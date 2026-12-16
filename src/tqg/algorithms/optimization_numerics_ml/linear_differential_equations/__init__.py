"""Solving Linear Differential Equations subroutine package
(`tqg.algorithms.optimization_numerics_ml.linear_differential_equations`).
"""

from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.common import (
    build_bcow_taylor_history_system,
    build_berry_multistep_history_system,
    build_fem_spai_preconditioner,
    compute_exact_linear_differential_reference,
    evaluate_lchs_cauchy_propagator,
    evaluate_linear_ode_exact,
    evaluate_parametric_linear_ode_exact,
    solve_duhamel_ode_exact,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
    ALGO_SLUG,
    LinearDifferentialEquationsHyperparams,
    LinearDifferentialEquationsParams,
    analyze_linear_differential_equations,
    estimate_linear_differential_complexity_profile,
    resolve_linear_differential_specification,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.subroutine import (
    LinearDifferentialEquations,
    SolvingLinearDifferentialEquations,
)

__all__ = [
    "ALGO_SLUG",
    "LinearDifferentialEquations",
    "SolvingLinearDifferentialEquations",
    "LinearDifferentialEquationsParams",
    "LinearDifferentialEquationsHyperparams",
    "analyze_linear_differential_equations",
    "estimate_linear_differential_complexity_profile",
    "resolve_linear_differential_specification",
    "solve_duhamel_ode_exact",
    "build_berry_multistep_history_system",
    "build_bcow_taylor_history_system",
    "evaluate_lchs_cauchy_propagator",
    "build_fem_spai_preconditioner",
    "evaluate_parametric_linear_ode_exact",
    "evaluate_linear_ode_exact",
    "compute_exact_linear_differential_reference",
]
