"""Native Qrisp synthesis engine for *Zeta Functions* (`zeta_functions`).

Models Hasse–Weil Frobenius cohomology, Kedlaya Jacobian class-group HSP, Fermat Gauss/Jacobi
character, and Riemann Primon registers explicitly via Qrisp ``QuantumVariable`` session
allocation (``zeta_readout``, ``cohomology_jacobian_register``).
"""

from __future__ import annotations

from tqg.algorithms.approximation_simulation.zeta_functions.pennylane_impl import (
    compile_pennylane_zeta_functions,
)
from tqg.algorithms.approximation_simulation.zeta_functions.qiskit_impl import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_zeta_functions(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Zeta Functions* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_zeta_functions(config)
    if config.compilation.compilation_mode == "resource_only" or base.ir.metadata.get("compilation_mode") == "resource_only":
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
        q_ro = session.allocate("zeta_readout", max(1, base.num_qubits))
        session.apply(base, q_ro)
    else:
        q_ro = session.allocate("zeta_readout", max(1, n_data))
        q_coh = session.allocate("cohomology_jacobian_register", rem)
        session.apply(base, q_ro, q_coh)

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
