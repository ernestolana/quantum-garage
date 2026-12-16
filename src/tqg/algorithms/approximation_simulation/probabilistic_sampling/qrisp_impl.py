"""Native Qrisp synthesis engine for *Probabilistic Sampling* (`probabilistic_sampling`).

Models IQP, BosonSampling particle-mode, Random Circuit Sampling, Forrelation, and Log-Concave
qsample registers explicitly via Qrisp ``QuantumVariable`` session allocation (``sampling_readout``,
``system_register``).
"""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.probabilistic_sampling.pennylane_impl import (
    compile_pennylane_probabilistic_sampling,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_probabilistic_sampling(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Probabilistic Sampling* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_probabilistic_sampling(config)
    session = QrispSessionBuilder(name=config.name)

    n_data = len(base.ir.data_qubits)
    rem = base.num_qubits - n_data
    if rem <= 0:
        q_ro = session.allocate("sampling_readout", max(1, base.num_qubits))
        session.apply(base, q_ro)
    else:
        q_ro = session.allocate("sampling_readout", max(1, n_data))
        q_sys = session.allocate("system_register", rem)
        session.apply(base, q_ro, q_sys)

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
