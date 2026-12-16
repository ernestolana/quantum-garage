"""Native Qrisp synthesis engine for Preparing Eigenstates and Thermal States."""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.pennylane_impl import (
    ALGO_SLUG,
    compile_pennylane_eigenstates_and_thermal,
)
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_eigenstates_and_thermal(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize Preparing Eigenstates and Thermal States via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_eigenstates_and_thermal(config)
    session = QrispSessionBuilder(name=config.name)
    n_data = base.ir.num_data_qubits
    n_disc = base.ir.num_discard_qubits

    if n_disc > 0 and n_data + n_disc == base.num_qubits:
        q_sys = session.allocate("system", n_data)
        q_bath = session.allocate("purification_bath", n_disc)
        session.apply(base, q_sys, q_bath)
    else:
        q_sys = session.allocate("system", base.num_qubits)
        session.apply(base, q_sys)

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
