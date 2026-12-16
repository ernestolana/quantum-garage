"""Electrical Resistance subroutine package (`tqg.algorithms.oracular.electrical_resistance`)."""

from tqg.algorithms.oracular.electrical_resistance.common import (
    build_ito_jeffery_span_program_operators,
    build_wang_quantum_walk_operators,
    compute_cheeger_conductance_exact,
    evaluate_cayley_z2_resistance_exact,
    evaluate_electrical_network_exact,
    kron_schur_complement_reduction,
)
from tqg.algorithms.oracular.electrical_resistance.spec import (
    ALGO_SLUG,
    ElectricalResistanceHyperparams,
    ElectricalResistanceParams,
    analyze_electrical_resistance,
    estimate_electrical_resistance_complexity_profile,
    resolve_electrical_resistance_specification,
)
from tqg.algorithms.oracular.electrical_resistance.subroutine import (
    ElectricalResistance,
)

__all__ = [
    "ALGO_SLUG",
    "ElectricalResistance",
    "ElectricalResistanceParams",
    "ElectricalResistanceHyperparams",
    "analyze_electrical_resistance",
    "estimate_electrical_resistance_complexity_profile",
    "resolve_electrical_resistance_specification",
    "kron_schur_complement_reduction",
    "compute_cheeger_conductance_exact",
    "evaluate_cayley_z2_resistance_exact",
    "evaluate_electrical_network_exact",
    "build_wang_quantum_walk_operators",
    "build_ito_jeffery_span_program_operators",
]
