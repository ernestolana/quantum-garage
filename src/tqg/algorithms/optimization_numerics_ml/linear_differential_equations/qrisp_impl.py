"""Native Qrisp synthesis engine for *Solving Linear Differential Equations*
(`solving_linear_differential_equations` / `linear_differential_equations`).

Models ODE/PDE/oscillator registers explicitly via Qrisp ``QuantumVariable`` session
allocation (``ode_workspace``, ``ode_solution_state``).
"""

from __future__ import annotations

from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.pennylane_impl import (
    compile_pennylane_linear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.qiskit_impl import (
    ALGO_SLUG,
)
from tqg.config import TQGConfig
from tqg.core.ir import QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.qrisp_plugin import QrispLanguagePlugin, QrispSessionBuilder


def compile_qrisp_linear_differential_equations(config: TQGConfig) -> CompiledSubroutine:
    """Synthesize *Solving Linear Differential Equations* via Qrisp ``QuantumVariable`` session semantics."""
    base = compile_pennylane_linear_differential_equations(config)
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
        q_sol = session.allocate("ode_solution_state", max(1, base.num_qubits))
        session.apply(base, q_sol)
    elif base.ir.data_qubits == tuple(range(n_data)):
        q_ro = session.allocate("ode_probe_readout", max(1, n_data))
        q_ws = session.allocate("ode_workspace", rem)
        session.apply(base, q_ro, q_ws)
    else:
        # Ancilla/history clock wires occupy MSBs (0..rem-1) and solution state occupies LSBs (rem..tot_q-1)!
        q_ws = session.allocate("ode_history_ancilla", rem)
        q_sol = session.allocate("ode_solution_state", max(1, n_data))
        session.apply(base, q_ws, q_sol)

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
