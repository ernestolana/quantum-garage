"""Native Qrisp synthesis engine for *Partition Functions* (`partition_functions`).

Models statistical-mechanical and quantum Gibbs registers explicitly via Qrisp ``QuantumVariable``
session allocation (``partition_probe``, ``spin_or_gibbs_system``, ``thermal_purification_bath``).
"""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.partition_functions.pennylane_impl import (
    compile_pennylane_partition_functions,
)
from tqg.algorithms.approximation_simulation.partition_functions.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_partition_functions(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Partition Functions* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_partition_functions(config)
    session = QrispSessionBuilder(name=config.name)

    rem = base.num_qubits - 1
    if rem <= 0:
        q_probe = session.allocate("partition_probe", max(1, base.num_qubits))
        session.apply(base, q_probe)
    elif base.diagnostics.get("model_type") == "quantum_gibbs" and rem >= 2 and rem % 2 == 0:
        half = rem // 2
        q_probe = session.allocate("partition_probe", 1)
        q_sys = session.allocate("spin_or_gibbs_system", half)
        q_bath = session.allocate("thermal_purification_bath", half)
        session.apply(base, q_probe, q_sys, q_bath)
    else:
        q_probe = session.allocate("partition_probe", 1)
        q_sys = session.allocate("spin_or_gibbs_system", rem)
        session.apply(base, q_probe, q_sys)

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
