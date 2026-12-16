"""Parameterized Variational Ansätze & Symbolic Time-Dependent Evolution (Item 4).

Provides:
1. ``HamiltonianVariationalAnsatz`` (HVA): Parameterized subroutine
   $U_{\\text{HVA}}(\\vec{\\theta}) = \\prod_{\\ell=1}^{p} \\prod_{g=1}^{G} \\exp(-i \\theta_{\\ell, g} H_g)$
   over mutually commuting Hamiltonian cliques, supporting non-linear symbolic parameter schedules.
2. ``compile_symbolic_time_dependent_evolution``: Compiles $H(t; \\vec{\\alpha}) = \\sum_m f_m(t; \\vec{\\alpha}) H_m$
   where envelope functions $f_m(t; \\vec{\\alpha})$ contain symbolic drive parameters (e.g. ``Omega * cos(w * t)``),
   preserving exact non-linear ``SymPy`` expressions inside ``QuantumIRCircuit``!
"""

from __future__ import annotations

from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.pennylane_impl import (
    PennyLaneOpSpec,
    _emit_pauli_exp_pml,
)
from tqg.config import LanguageConfig
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import pennylane_to_ir


def build_hamiltonian_variational_ansatz(
    hamiltonian: Any,
    layers: int = 1,
    *,
    param_prefix: str = "theta",
    parameter_expressions: Sequence[Any] | None = None,
    name: str = "hva_ansatz",
) -> CompiledSubroutine:
    """Build a parameterized Hamiltonian Variational Ansatz (HVA) ``CompiledSubroutine``."""
    ham = PauliHamiltonian.from_any(hamiltonian)
    cliques = [g for g in ham.commuting_groups() if any(t.paulis for t in g.terms)]
    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0

    idx = 0
    for layer in range(layers):
        for g_idx, grp in enumerate(cliques):
            if parameter_expressions is not None:
                p_expr = sp.sympify(parameter_expressions[idx])
            else:
                p_expr = sp.Symbol(f"{param_prefix}_{layer}_{g_idx}", real=True)
            idx += 1
            for term in grp.terms:
                gp = _emit_pauli_exp_pml(ops, term, p_expr)
                global_phase = global_phase + gp

    ir = pennylane_to_ir(ops, num_qubits=ham.num_qubits, global_phase=global_phase, name=name)
    return CompiledSubroutine(
        name=name,
        algorithm_slug="quantum_approximate_optimization",
        source_language="pennylane",
        ir=ir,
        language_config=LanguageConfig(source_language="pennylane", target_language="qiskit"),
        diagnostics={"layers": layers, "cliques_per_layer": len(cliques)},
    )


def build_symbolic_time_dependent_subroutine(
    components: list[tuple[str | sp.Basic, Any]],
    evolution_time: float,
    *,
    steps: int = 8,
    t_symbol: str = "tau",
    name: str = "symbolic_td_ham_sim",
) -> CompiledSubroutine:
    """Compile a midpoint-quadrature subroutine for a symbolically parameterized driven Hamiltonian
    $H(\\tau; \\vec{\\alpha}) = \\sum_m f_m(\\tau; \\vec{\\alpha}) H_m$ (e.g., ``f_m = 'Omega * cos(omega * tau)'``).

    Preserves non-linear symbolic drive parameters (``Omega``, ``omega``, ...) inside ``QuantumIRCircuit``
    so pulse amplitudes and frequencies can be swept via ``.bind_parameters()`` without recompiling!
    """
    tau_sym = sp.Symbol(t_symbol)
    parsed_comps = [
        (sp.sympify(fn_expr, locals={t_symbol: tau_sym}), PauliHamiltonian.from_any(h))
        for fn_expr, h in components
    ]
    n = parsed_comps[0][1].num_qubits
    dt = float(evolution_time) / steps

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0

    for s in range(steps):
        t_mid = (s + 0.5) * dt
        # Symmetric 2nd-order Strang midpoint step across Hamiltonian components
        for fn_expr, h_op in parsed_comps:
            weight_expr = fn_expr.subs({tau_sym: t_mid})
            for term in h_op.terms:
                gp = _emit_pauli_exp_pml(ops, term, 0.5 * weight_expr * dt)
                global_phase = global_phase + gp
        for fn_expr, h_op in reversed(parsed_comps):
            weight_expr = fn_expr.subs({tau_sym: t_mid})
            for term in reversed(h_op.terms):
                gp = _emit_pauli_exp_pml(ops, term, 0.5 * weight_expr * dt)
                global_phase = global_phase + gp

    ir = pennylane_to_ir(ops, num_qubits=n, global_phase=global_phase, name=name)
    return CompiledSubroutine(
        name=name,
        algorithm_slug="simulating_quantum_hamiltonian_dynamics",
        source_language="pennylane",
        ir=ir,
        diagnostics={"steps": steps, "evolution_time": evolution_time},
    )
