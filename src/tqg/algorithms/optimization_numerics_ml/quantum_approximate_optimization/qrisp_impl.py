"""Native Qrisp synthesis engine for *Quantum Approximate Optimization*
(`quantum_approximate_optimization`).

Models combinatorial decision registers and expectation readout wires explicitly via Qrisp
``QuantumVariable`` session allocation (``qaoa_decision_register``, ``qaoa_workspace``).
"""

from __future__ import annotations

from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.pennylane_impl import (
    compile_pennylane_quantum_approximate_optimization,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_quantum_approximate_optimization(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Quantum Approximate Optimization* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_quantum_approximate_optimization(config)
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
    n_data = len(base.ir.data_qubits)
    rem = base.num_qubits - n_data
    if rem <= 0:
        q_dec = session.allocate("qaoa_decision_register", max(1, base.num_qubits))
        session.apply(base, q_dec)
    else:
        q_dec = session.allocate("qaoa_decision_register", max(1, n_data))
        q_ws = session.allocate("qaoa_workspace", rem)
        session.apply(base, q_dec, q_ws)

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
