"""Native Qrisp Hamiltonian Simulation synthesis engine (Item 2)."""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.pennylane_impl import (
    compile_pennylane_hamiltonian_simulation,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_hamiltonian_simulation(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize Hamiltonian Simulation via Qrisp named ``QuantumVariable`` session semantics."""
    base = compile_pennylane_hamiltonian_simulation(config)
    session = QrispSessionBuilder(name=config.name)
    qvar = session.allocate("system", base.num_qubits)
    session.apply(base, qvar)
    ir = session.to_ir()
    artifact = QrispLanguagePlugin().export_qrisp_artifact(base)
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug="simulating_quantum_hamiltonian_dynamics",
        source_language="qrisp",
        ir=ir,
        native_artifact=artifact,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics={**base.diagnostics, "engine": "qrisp_native"},
    )
