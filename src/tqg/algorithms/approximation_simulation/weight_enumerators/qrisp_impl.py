"""Native Qrisp synthesis engine for *Weight Enumerators* (`weight_enumerators`).

Models coding-theoretic and quantum QEC weight-enumerator registers explicitly via Qrisp
``QuantumVariable`` session allocation (``enumerator_readout``, ``codeword_register``,
``purification_register``).
"""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.weight_enumerators.pennylane_impl import (
    compile_pennylane_weight_enumerators,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_weight_enumerators(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Weight Enumerators* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_weight_enumerators(config)
    session = QrispSessionBuilder(name=config.name)

    n_data = len(base.ir.data_qubits)
    rem = base.num_qubits - n_data
    if rem <= 0:
        q_ro = session.allocate("enumerator_readout", max(1, base.num_qubits))
        session.apply(base, q_ro)
    else:
        q_ro = session.allocate("enumerator_readout", max(1, n_data))
        q_code = session.allocate("codeword_register", rem)
        session.apply(base, q_ro, q_code)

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
