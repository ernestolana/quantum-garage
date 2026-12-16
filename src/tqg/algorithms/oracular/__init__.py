"""Oracular Algorithms namespace (Quantum Algorithm Zoo Category 2)."""

from tqg.algorithms.oracular.electrical_resistance import (
    ElectricalResistance,
    ElectricalResistanceHyperparams,
    ElectricalResistanceParams,
    analyze_electrical_resistance,
    build_ito_jeffery_span_program_operators,
    build_wang_quantum_walk_operators,
    compute_cheeger_conductance_exact,
    evaluate_cayley_z2_resistance_exact,
    evaluate_electrical_network_exact,
    kron_schur_complement_reduction,
)

__all__ = [
    "ElectricalResistance",
    "ElectricalResistanceParams",
    "ElectricalResistanceHyperparams",
    "analyze_electrical_resistance",
    "kron_schur_complement_reduction",
    "compute_cheeger_conductance_exact",
    "evaluate_cayley_z2_resistance_exact",
    "evaluate_electrical_network_exact",
    "build_wang_quantum_walk_operators",
    "build_ito_jeffery_span_program_operators",
]
