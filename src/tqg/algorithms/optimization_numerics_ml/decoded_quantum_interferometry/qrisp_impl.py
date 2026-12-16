"""Native Qrisp synthesis engine for *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`).

Models the DQI solution/syndrome register and uncomputed error register explicitly via
Qrisp ``QuantumVariable`` session allocation (``dqi_solution_register``,
``dqi_syndrome_error_register``).
"""

from __future__ import annotations

from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.pennylane_impl import (
    compile_pennylane_decoded_quantum_interferometry,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_decoded_quantum_interferometry(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Optimization by Decoded Quantum Interferometry* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_decoded_quantum_interferometry(config)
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
        q_sol = session.allocate("dqi_solution_register", max(1, base.num_qubits))
        session.apply(base, q_sol)
    else:
        q_sol = session.allocate("dqi_solution_register", max(1, n_data))
        q_err = session.allocate("dqi_syndrome_error_register", rem)
        session.apply(base, q_sol, q_err)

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
