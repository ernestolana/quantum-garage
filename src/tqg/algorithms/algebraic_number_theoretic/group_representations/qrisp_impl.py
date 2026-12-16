"""Native Qrisp synthesis engine for *Matrix Elements and Multiplicity Coefficients of
Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

Models representation-theoretic and GPE multiplicity registers explicitly via Qrisp
``QuantumVariable`` session allocation (``rep_readout``, ``tableau_or_spinor_register``).
"""

from __future__ import annotations

from tqg.algorithms.algebraic_number_theoretic.group_representations.pennylane_impl import (
    compile_pennylane_group_representations,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_group_representations(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Group Representations* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_group_representations(config)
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
        q_ro = session.allocate("rep_readout", max(1, base.num_qubits))
        session.apply(base, q_ro)
    else:
        q_ro = session.allocate("rep_readout", max(1, n_data))
        q_rep = session.allocate("tableau_or_spinor_register", rem)
        session.apply(base, q_ro, q_rep)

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
