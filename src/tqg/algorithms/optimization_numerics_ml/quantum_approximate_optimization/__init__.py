"""Quantum Approximate Optimization subroutine package
(`tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization`).
"""

from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.common import (
    build_qaoa_cost_pauli_decomposition,
    compute_exact_qaoa_reference,
    compute_optimal_or_fixed_qaoa_schedule,
    compute_warm_start_sdp_angles,
    evaluate_cost_diagonal_big_endian,
    evaluate_high_girth_3regular_bound,
    evaluate_p1_maxcut_closed_form,
    evaluate_qaoa_instance_exact,
    evaluate_spin_boson_sk_limit,
    round_robin_1factorization_edges,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import (
    ALGO_SLUG,
    PARISI_SK_CONSTANT,
    QuantumApproximateOptimizationHyperparams,
    QuantumApproximateOptimizationParams,
    analyze_quantum_approximate_optimization,
    estimate_quantum_approximate_optimization_complexity_profile,
    resolve_quantum_approximate_optimization_specification,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.subroutine import (
    QuantumApproximateOptimization,
)

__all__ = [
    "ALGO_SLUG",
    "PARISI_SK_CONSTANT",
    "QuantumApproximateOptimization",
    "QuantumApproximateOptimizationParams",
    "QuantumApproximateOptimizationHyperparams",
    "analyze_quantum_approximate_optimization",
    "estimate_quantum_approximate_optimization_complexity_profile",
    "resolve_quantum_approximate_optimization_specification",
    "build_qaoa_cost_pauli_decomposition",
    "evaluate_cost_diagonal_big_endian",
    "evaluate_p1_maxcut_closed_form",
    "evaluate_high_girth_3regular_bound",
    "evaluate_spin_boson_sk_limit",
    "compute_warm_start_sdp_angles",
    "compute_optimal_or_fixed_qaoa_schedule",
    "round_robin_1factorization_edges",
    "evaluate_qaoa_instance_exact",
    "compute_exact_qaoa_reference",
]
