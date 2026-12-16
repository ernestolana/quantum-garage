"""Native Qrisp synthesis engine for *Adiabatic Algorithms* (`adiabatic_algorithms`).

Models adiabatic state registers and workspace wires explicitly via Qrisp ``QuantumVariable``
session allocation (``adiabatic_system_register``, ``adiabatic_workspace``).
"""

from __future__ import annotations

from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.pennylane_impl import (
    compile_pennylane_adiabatic_algorithms,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_adiabatic_algorithms(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Adiabatic Algorithms* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_adiabatic_algorithms(config)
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
        q_sys = session.allocate("adiabatic_system_register", max(1, base.num_qubits))
        session.apply(base, q_sys)
    else:
        q_sys = session.allocate("adiabatic_system_register", max(1, n_data))
        q_ws = session.allocate("adiabatic_workspace", rem)
        session.apply(base, q_sys, q_ws)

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
