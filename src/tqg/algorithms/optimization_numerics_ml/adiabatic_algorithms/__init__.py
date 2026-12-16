"""Adiabatic Algorithms subroutine package
(`tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms`).
"""

from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.common import (
    build_adiabatic_hamiltonian_endpoint_matrices,
    build_google_pagerank_matrix,
    check_hamiltonian_stoquastic,
    compute_exact_adiabatic_reference,
    evaluate_adiabatic_instance_exact,
    evaluate_an_lin_optimal_linear_schedule,
    evaluate_elgart_hagedorn_smooth_schedule,
    evaluate_roland_cerf_instantaneous_gap,
    evaluate_roland_cerf_schedule,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import (
    ALGO_SLUG,
    AdiabaticAlgorithmsHyperparams,
    AdiabaticAlgorithmsParams,
    analyze_adiabatic_algorithms,
    estimate_adiabatic_algorithms_complexity_profile,
    resolve_adiabatic_algorithms_specification,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.subroutine import (
    AdiabaticAlgorithms,
)

__all__ = [
    "ALGO_SLUG",
    "AdiabaticAlgorithms",
    "AdiabaticAlgorithmsParams",
    "AdiabaticAlgorithmsHyperparams",
    "analyze_adiabatic_algorithms",
    "estimate_adiabatic_algorithms_complexity_profile",
    "resolve_adiabatic_algorithms_specification",
    "check_hamiltonian_stoquastic",
    "evaluate_elgart_hagedorn_smooth_schedule",
    "evaluate_roland_cerf_schedule",
    "evaluate_roland_cerf_instantaneous_gap",
    "evaluate_an_lin_optimal_linear_schedule",
    "build_google_pagerank_matrix",
    "build_adiabatic_hamiltonian_endpoint_matrices",
    "evaluate_adiabatic_instance_exact",
    "compute_exact_adiabatic_reference",
]
