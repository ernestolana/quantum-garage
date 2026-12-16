"""Native Qrisp synthesis engine for *Pell's Equation* (`pell_s_equation` / `pells_equation`).

Models real-quadratic regulator evaluation and Shanks infrastructure ideal registers
explicitly via Qrisp ``QuantumVariable`` session allocation
(``regulator_readout``, ``infrastructure_ideal_register``).
"""

from __future__ import annotations

from tqg.algorithms.algebraic_number_theoretic.pells_equation.pennylane_impl import (
    compile_pennylane_pells_equation,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_pells_equation(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Pell's Equation* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_pells_equation(config)
    if config.compilation.compilation_mode == "resource_only" or len(base.ir.instructions) == 0:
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
        q_ro = session.allocate("regulator_readout", max(1, base.num_qubits))
        session.apply(base, q_ro)
    else:
        q_ro = session.allocate("regulator_readout", max(1, n_data))
        q_inf = session.allocate("infrastructure_ideal_register", rem)
        session.apply(base, q_ro, q_inf)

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
