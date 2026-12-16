"""Native Qrisp synthesis engine for *Knot Invariants* (`knot_invariants`).

Models topological interferometry registers explicitly via Qrisp ``QuantumVariable`` session
allocation (``interferometer_probe``, ``anyonic_fusion_path``, ``dqc1_purification_bath``).
"""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.knot_invariants.pennylane_impl import (
    compile_pennylane_knot_invariants,
)
from tqg.algorithms.approximation_simulation.knot_invariants.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_knot_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Knot Invariants* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_knot_invariants(config)
    session = QrispSessionBuilder(name=config.name)

    rem = base.num_qubits - 1
    if rem <= 0:
        q_probe = session.allocate("interferometer_probe", max(1, base.num_qubits))
        session.apply(base, q_probe)
    elif base.diagnostics.get("closure") == "trace" and rem % 2 == 0:
        half = rem // 2
        q_probe = session.allocate("interferometer_probe", 1)
        q_path = session.allocate("anyonic_fusion_path", half)
        q_bath = session.allocate("dqc1_purification_bath", half)
        session.apply(base, q_probe, q_path, q_bath)
    else:
        q_probe = session.allocate("interferometer_probe", 1)
        q_path = session.allocate("anyonic_fusion_path", rem)
        session.apply(base, q_probe, q_path)

    raw_ir = session.to_ir()
    ir = QuantumIRCircuit(
        num_qubits=raw_ir.num_qubits,
        instructions=raw_ir.instructions,
        global_phase=raw_ir.global_phase,
        data_qubits=base.ir.data_qubits,
        ancilla_contract=base.ir.ancilla_contract,
        name=config.name,
        metadata={**raw_ir.metadata, **base.ir.metadata, "engine": "qrisp_native"},
    )
    artifact = QrispLanguagePlugin().export_qrisp_artifact(base)
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qrisp",
        ir=ir,
        native_artifact=artifact,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics={**base.diagnostics, "engine": "qrisp_native"},
    )
