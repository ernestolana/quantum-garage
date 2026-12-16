"""Native Qrisp synthesis engine for Quantum Chaos and Dynamical Correlations.

Models OTOC / Loschmidt / DQC1 registers explicitly using Qrisp ``QuantumVariable`` session
allocation (``dqc1_probe``, ``system``, ``purification_bath``).
"""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.pennylane_impl import (
    ALGO_SLUG,
    compile_pennylane_quantum_chaos,
)
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_quantum_chaos(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize Quantum Chaos and Dynamical Correlations via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_quantum_chaos(config)
    session = QrispSessionBuilder(name=config.name)
    n_sys = int(base.diagnostics.get("num_system_qubits", base.num_qubits))

    if base.num_qubits == n_sys:
        q_sys = session.allocate("system", n_sys)
        session.apply(base, q_sys)
    elif base.num_qubits == 1 + n_sys:
        q_probe = session.allocate("dqc1_probe", 1)
        q_sys = session.allocate("system", n_sys)
        session.apply(base, q_probe, q_sys)
    elif base.num_qubits == 1 + 2 * n_sys:
        q_probe = session.allocate("dqc1_probe", 1)
        q_sys = session.allocate("system", n_sys)
        q_bath = session.allocate("purification_bath", n_sys)
        session.apply(base, q_probe, q_sys, q_bath)
    else:
        q_all = session.allocate("chaos_workspace", base.num_qubits)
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
