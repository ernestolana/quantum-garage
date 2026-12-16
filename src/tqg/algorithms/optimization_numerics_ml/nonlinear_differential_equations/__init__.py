"""Solving Nonlinear Differential Equations subroutine package
(`tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations`).
"""

from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.common import (
    build_black_scholes_garman_operators,
    build_carleman_history_qlsa_system,
    build_carleman_linearization_system,
    build_lloyd_nlse_bbgky_hamiltonian,
    build_vlasov_hermite_operators,
    compute_exact_nonlinear_differential_reference,
    evaluate_carleman_lchs_propagator,
    evaluate_cole_hopf_burgers_exact,
    evaluate_nonlinear_ode_exact,
    evaluate_parametric_nonlinear_ode_exact,
    evaluate_sde_mlmc_ensemble_exact,
    evaluate_turbulent_pdf_arrhenius_exact,
    kron_power_vector,
    solve_carleman_duhamel_exact,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
    ALGO_SLUG,
    NonlinearDifferentialEquationsHyperparams,
    NonlinearDifferentialEquationsParams,
    analyze_nonlinear_differential_equations,
    estimate_nonlinear_differential_complexity_profile,
    resolve_nonlinear_differential_specification,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.subroutine import (
    NonlinearDifferentialEquations,
    SolvingNonlinearDifferentialEquations,
)

__all__ = [
    "ALGO_SLUG",
    "NonlinearDifferentialEquations",
    "SolvingNonlinearDifferentialEquations",
    "NonlinearDifferentialEquationsParams",
    "NonlinearDifferentialEquationsHyperparams",
    "analyze_nonlinear_differential_equations",
    "estimate_nonlinear_differential_complexity_profile",
    "resolve_nonlinear_differential_specification",
    "kron_power_vector",
    "build_carleman_linearization_system",
    "solve_carleman_duhamel_exact",
    "build_carleman_history_qlsa_system",
    "evaluate_carleman_lchs_propagator",
    "build_lloyd_nlse_bbgky_hamiltonian",
    "build_vlasov_hermite_operators",
    "build_black_scholes_garman_operators",
    "evaluate_cole_hopf_burgers_exact",
    "evaluate_sde_mlmc_ensemble_exact",
    "evaluate_turbulent_pdf_arrhenius_exact",
    "evaluate_parametric_nonlinear_ode_exact",
    "evaluate_nonlinear_ode_exact",
    "compute_exact_nonlinear_differential_reference",
]
