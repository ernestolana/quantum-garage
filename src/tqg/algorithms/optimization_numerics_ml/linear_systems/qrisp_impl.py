"""Native Qrisp synthesis engine for *Linear Systems* (`linear_systems`).

Models linear-system registers explicitly via Qrisp ``QuantumVariable`` session
allocation (``ancilla_or_probe``, ``solution_register``) preserving exact wire order
and `AncillaContract` semantics.
"""

from __future__ import annotations

from tqg.algorithms.optimization_numerics_ml.linear_systems.pennylane_impl import (
    compile_pennylane_linear_systems,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_linear_systems(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Linear Systems* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_linear_systems(config)
    if config.compilation.compilation_mode == "resource_only":
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qrisp",
            ir=base.ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={**base.diagnostics, "engine": "qrisp_native"},
        )

    session = QrispSessionBuilder(name=config.name)
    # Allocate contiguous wire blocks matching `base` wire ordering (0 .. num_qubits - 1) exactly!
    d_qs = base.ir.data_qubits
    if d_qs == tuple(range(len(d_qs))) and len(d_qs) < base.num_qubits:
        q_ro = session.allocate("linear_readout", len(d_qs))
        q_sys = session.allocate("linear_workspace", base.num_qubits - len(d_qs))
        session.apply(base, q_ro, q_sys)
    elif len(d_qs) < base.num_qubits and d_qs == tuple(range(base.num_qubits - len(d_qs), base.num_qubits)):
        q_anc = session.allocate("linear_ancilla", base.num_qubits - len(d_qs))
        q_sol = session.allocate("solution_register", len(d_qs))
        session.apply(base, q_anc, q_sol)
    else:
        q_all = session.allocate("linear_register", max(1, base.num_qubits))
        session.apply(base, q_all)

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
