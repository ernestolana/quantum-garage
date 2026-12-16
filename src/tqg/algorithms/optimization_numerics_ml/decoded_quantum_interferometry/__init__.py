"""Optimization by Decoded Quantum Interferometry subroutine package
(`tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry`).
"""

from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.common import (
    build_diagonal_pauli_z_observable,
    build_dqi_jacobi_matrix,
    build_syndrome_decoder_lookup,
    compute_dual_code_minimum_distance,
    compute_exact_dqi_reference,
    decode_bitstring_to_fp_solution,
    evaluate_dqi_instance_exact,
    evaluate_dqi_semicircle_law,
    evaluate_hamiltonian_dqi_pauli_exact,
    evaluate_krawtchouk_polynomial,
    run_tanner_belief_propagation_decoder,
    solve_maxcut_cycle_space_exact,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
    ALGO_SLUG,
    SHORT_ALGO_SLUG,
    DecodedQuantumInterferometryHyperparams,
    DecodedQuantumInterferometryParams,
    analyze_decoded_quantum_interferometry,
    estimate_decoded_quantum_interferometry_complexity_profile,
    resolve_decoded_quantum_interferometry_specification,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.subroutine import (
    DecodedQuantumInterferometry,
    OptimizationByDecodedQuantumInterferometry,
)

__all__ = [
    "ALGO_SLUG",
    "SHORT_ALGO_SLUG",
    "DecodedQuantumInterferometry",
    "OptimizationByDecodedQuantumInterferometry",
    "DecodedQuantumInterferometryParams",
    "DecodedQuantumInterferometryHyperparams",
    "analyze_decoded_quantum_interferometry",
    "estimate_decoded_quantum_interferometry_complexity_profile",
    "resolve_decoded_quantum_interferometry_specification",
    "compute_dual_code_minimum_distance",
    "evaluate_krawtchouk_polynomial",
    "build_dqi_jacobi_matrix",
    "evaluate_dqi_semicircle_law",
    "run_tanner_belief_propagation_decoder",
    "build_syndrome_decoder_lookup",
    "solve_maxcut_cycle_space_exact",
    "build_diagonal_pauli_z_observable",
    "evaluate_hamiltonian_dqi_pauli_exact",
    "evaluate_dqi_instance_exact",
    "decode_bitstring_to_fp_solution",
    "compute_exact_dqi_reference",
]
