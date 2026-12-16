"""Native PennyLane Hamiltonian Simulation synthesis engine (Item 1)."""

from __future__ import annotations

from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.spec import (
    HamiltonianSimulationHyperparams,
    HamiltonianSimulationParams,
    estimate_trotter_steps,
)
from tqg.config import TQGConfig
from tqg.core.operators import PauliHamiltonian, PauliTerm, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, pennylane_to_ir


def _emit_pauli_exp_pml(ops: list[PennyLaneOpSpec], term: PauliTerm, time_val: Any) -> Any:
    """Synthesize $\\exp(-i c t P)$ directly into ``PennyLaneOpSpec`` elementary gates."""
    import math

    c = float(term.coeff.real)
    if not term.paulis:
        return -c * time_val
    active = list(term.paulis)
    # Basis change to Z
    for q, sym in active:
        if sym == "X":
            ops.append(PennyLaneOpSpec("Hadamard", (q,)))
        elif sym == "Y":
            ops.append(PennyLaneOpSpec("RX", (q,), (0.5 * math.pi,)))
    # CNOT parity ladder onto active[-1][0]
    for i in range(len(active) - 1):
        ops.append(PennyLaneOpSpec("CNOT", (active[i][0], active[i + 1][0])))
    ops.append(PennyLaneOpSpec("RZ", (active[-1][0],), (2.0 * c * time_val,)))
    for i in reversed(range(len(active) - 1)):
        ops.append(PennyLaneOpSpec("CNOT", (active[i][0], active[i + 1][0])))
    for q, sym in reversed(active):
        if sym == "X":
            ops.append(PennyLaneOpSpec("Hadamard", (q,)))
        elif sym == "Y":
            ops.append(PennyLaneOpSpec("RX", (q,), (-0.5 * math.pi,)))
    return 0.0


def _emit_suzuki_pml(
    ops: list[PennyLaneOpSpec],
    groups: list[list[PauliTerm]],
    dt: Any,
    order: int,
) -> None:
    if not groups:
        return
    if order == 1:
        for grp in groups:
            for t in grp:
                _emit_pauli_exp_pml(ops, t, dt)
        return
    if order == 2:
        half = 0.5 * dt
        for grp in groups:
            for t in grp:
                _emit_pauli_exp_pml(ops, t, half)
        for grp in reversed(groups):
            for t in reversed(grp):
                _emit_pauli_exp_pml(ops, t, half)
        return
    u_p = 1.0 / (4.0 - 4.0 ** (1.0 / (order - 1)))
    sub = order - 2
    _emit_suzuki_pml(ops, groups, u_p * dt, sub)
    _emit_suzuki_pml(ops, groups, u_p * dt, sub)
    _emit_suzuki_pml(ops, groups, (1.0 - 4.0 * u_p) * dt, sub)
    _emit_suzuki_pml(ops, groups, u_p * dt, sub)
    _emit_suzuki_pml(ops, groups, u_p * dt, sub)


def compile_pennylane_hamiltonian_simulation(config: TQGConfig) -> CompiledSubroutine:
    """Compile Hamiltonian Simulation natively via PennyLane gate specs (supporting symbolic parameters)."""
    params = HamiltonianSimulationParams.from_dict(config.parameters)
    hp = HamiltonianSimulationHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
    ham = ham.order_terms(strategy=hp.term_ordering, seed=hp.random_seed)
    n = ham.num_qubits
    id_coeff = sum(float(t.coeff.real) for t in ham.terms if not t.paulis)
    h_tl = PauliHamiltonian(num_qubits=n, terms=[t for t in ham.terms if t.paulis], label=ham.label)

    is_sym = isinstance(params.evolution_time, sp.Basic) and len(params.evolution_time.free_symbols) > 0
    t_sign = -1.0 if params.inverse else 1.0
    t_eff = t_sign * params.evolution_time
    t_num = 1.0 if is_sym else float(t_eff)

    method = "commuting_trotter" if hp.method == "auto" else hp.method
    if method not in ("lie_trotter", "suzuki_trotter", "commuting_trotter"):
        raise ValueError(
            f"Native PennyLane engine supports 'lie_trotter', 'suzuki_trotter', and 'commuting_trotter' (got '{method}')."
        )

    groups = (
        [g.terms for g in h_tl.commuting_groups()]
        if method == "commuting_trotter"
        else [[t] for t in h_tl.terms]
    )
    order = 1 if (method == "lie_trotter" or (method == "commuting_trotter" and len(groups) <= 1)) else hp.suzuki_order
    steps = (
        1
        if (method == "commuting_trotter" and len(groups) <= 1)
        else (hp.trotter_steps or estimate_trotter_steps(h_tl, t_num, order, hp.error_budget))
    )
    ops: list[PennyLaneOpSpec] = []
    _emit_suzuki_pml(ops, [g for _ in range(steps) for g in []] or groups, t_eff / steps, order)
    if steps > 1:
        ops = []
        dt = t_eff / steps
        for _ in range(steps):
            _emit_suzuki_pml(ops, groups, dt, order)

    ir = pennylane_to_ir(
        ops,
        num_qubits=n,
        global_phase=-id_coeff * t_eff,
        name=config.name,
    )
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "trotter_steps": steps,
        "suzuki_order": order,
    }
    if hp.compute_exact_reference and not is_sym and n <= 10:
        u_ref = ham.exact_unitary(float(params.evolution_time), endianness=endianness, inverse=params.inverse)
        diagnostics["exact_reference_unitary"] = u_ref

    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug="simulating_quantum_hamiltonian_dynamics",
        source_language="pennylane",
        ir=ir,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
