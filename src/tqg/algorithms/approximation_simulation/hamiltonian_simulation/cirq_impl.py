"""Native Cirq synthesis engine for Simulating Quantum Hamiltonian Dynamics.

Synthesizes Hamiltonian time evolution directly in Google Cirq using ``cirq.PauliStringPhasor``,
``cirq.PauliSumExponential``, and ``cirq.MatrixGate`` (supporting concrete and symbolic ``sympy``
evolution times), then lowers into ``QuantumIRCircuit`` via ``cirq_to_ir`` so Cirq-authored
subroutines can also be exported to Qiskit, OpenQASM 2/3, or executed directly in Cirq.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.spec import (
    HamiltonianSimulationHyperparams,
    HamiltonianSimulationParams,
    estimate_qdrift_samples,
    estimate_trotter_steps,
)
from tqg.bridges.cross_language import cirq_to_ir
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian, PauliTerm, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_pauli_term_exp_cirq(circuit: Any, qs: list[Any], term: PauliTerm, time_val: Any) -> Any:
    """Append $\\exp(-i \\cdot c \\cdot t \\cdot P)$ in Cirq and return any accumulated scalar global phase."""
    import cirq

    c = float(term.coeff.real)
    if not term.paulis:
        return -c * time_val
    gate_map = {"X": cirq.X, "Y": cirq.Y, "Z": cirq.Z}
    pstr = cirq.PauliString({qs[q]: gate_map[sym] for q, sym in term.paulis})
    # In Cirq: PauliStringPhasor(P, exponent_neg=a, exponent_pos=b) = exp(-i pi a P_+ - i pi b P_-)
    # Since P = P_+ - P_-, exp(-i theta P) = exp(-i theta P_+ + i theta P_-) => exponent_neg = theta/pi, exponent_pos = -theta/pi
    theta = c * time_val
    exp_ratio = theta / math.pi
    circuit.append(cirq.PauliStringPhasor(pstr, exponent_neg=exp_ratio, exponent_pos=-exp_ratio))
    return 0.0


def _append_suzuki_cirq(
    circuit: Any,
    qs: list[Any],
    groups: list[list[PauliTerm]],
    dt: Any,
    order: int,
) -> None:
    if not groups:
        return
    if order == 1:
        for grp in groups:
            for t in grp:
                _append_pauli_term_exp_cirq(circuit, qs, t, dt)
        return
    if order == 2:
        half = 0.5 * dt
        for grp in groups:
            for t in grp:
                _append_pauli_term_exp_cirq(circuit, qs, t, half)
        for grp in reversed(groups):
            for t in reversed(grp):
                _append_pauli_term_exp_cirq(circuit, qs, t, half)
        return

    u_p = 1.0 / (4.0 - 4.0 ** (1.0 / (order - 1)))
    sub = order - 2
    _append_suzuki_cirq(circuit, qs, groups, u_p * dt, sub)
    _append_suzuki_cirq(circuit, qs, groups, u_p * dt, sub)
    _append_suzuki_cirq(circuit, qs, groups, (1.0 - 4.0 * u_p) * dt, sub)
    _append_suzuki_cirq(circuit, qs, groups, u_p * dt, sub)
    _append_suzuki_cirq(circuit, qs, groups, u_p * dt, sub)


def compile_cirq_hamiltonian_simulation(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Cirq Hamiltonian Simulation subroutine."""
    import cirq

    params = HamiltonianSimulationParams.from_dict(config.parameters)
    hp = HamiltonianSimulationHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
    ham = ham.order_terms(strategy=hp.term_ordering, seed=hp.random_seed)
    n = ham.num_qubits
    qs = list(cirq.LineQubit.range(n))

    id_coeff = sum(float(t.coeff.real) for t in ham.terms if not t.paulis)
    non_id_terms = [t for t in ham.terms if t.paulis]
    h_traceless = PauliHamiltonian(num_qubits=n, terms=non_id_terms, label=ham.label)

    is_symbolic_time = isinstance(params.evolution_time, sp.Basic) and len(params.evolution_time.free_symbols) > 0
    t_sign = -1.0 if params.inverse else 1.0
    t_eff = t_sign * params.evolution_time
    t_ref_num = 1.0 if is_symbolic_time else float(t_eff)

    method = hp.method
    if method == "auto":
        method = "commuting_trotter"

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "num_pauli_terms": len(ham.terms),
        "one_norm": ham.one_norm,
    }
    ensemble_irs = None

    if method == "lie_trotter":
        steps = hp.trotter_steps or estimate_trotter_steps(h_traceless, t_ref_num, 1, hp.error_budget)
        dt = t_eff / steps
        groups = [[t] for t in h_traceless.terms]
        for _ in range(steps):
            _append_suzuki_cirq(circuit, qs, groups, dt, 1)
        diagnostics["trotter_steps"] = steps

    elif method in ("suzuki_trotter", "commuting_trotter"):
        cliques = (
            [grp.terms for grp in h_traceless.commuting_groups()]
            if method == "commuting_trotter"
            else [[t] for t in h_traceless.terms]
        )
        order = 1 if (method == "commuting_trotter" and len(cliques) <= 1) else hp.suzuki_order
        steps = (
            1
            if (method == "commuting_trotter" and len(cliques) <= 1)
            else (hp.trotter_steps or estimate_trotter_steps(h_traceless, t_ref_num, order, hp.error_budget))
        )
        dt = t_eff / steps
        for _ in range(steps):
            _append_suzuki_cirq(circuit, qs, cliques, dt, order)
        diagnostics["trotter_steps"] = steps
        diagnostics["suzuki_order"] = order

    elif method == "qdrift":
        if is_symbolic_time:
            raise ValueError("qDRIFT requires a numeric evolution_time rather than a symbolic expression.")
        samples = hp.qdrift_samples or estimate_qdrift_samples(h_traceless, float(t_eff), hp.error_budget)
        lam = h_traceless.one_norm
        rng = np.random.default_rng(hp.random_seed)
        trajectories: list[Any] = []
        for m_idx in range(hp.qdrift_ensemble_size):
            t_circ = cirq.Circuit()
            if h_traceless.terms and lam > 1e-15 and abs(float(t_eff)) > 1e-16:
                probs = np.array([abs(t.coeff.real) / lam for t in h_traceless.terms], dtype=float)
                tau = lam * float(t_eff) / samples
                chosen = rng.choice(len(h_traceless.terms), size=samples, p=probs)
                for idx_c in chosen:
                    term = h_traceless.terms[int(idx_c)]
                    sgn = 1.0 if term.coeff.real >= 0 else -1.0
                    unit_term = PauliTerm(num_qubits=n, paulis=term.paulis, coeff=1.0)
                    _append_pauli_term_exp_cirq(t_circ, qs, unit_term, sgn * tau)
            trajectories.append(t_circ)
        circuit = trajectories[0]
        if len(trajectories) > 1:
            ensemble_irs = [
                cirq_to_ir(tc, qubits=qs, name=f"{config.name}_qdrift_{i}")
                for i, tc in enumerate(trajectories)
            ]
        diagnostics["qdrift_samples"] = samples

    elif method == "exact_matrix":
        if is_symbolic_time:
            raise ValueError("exact_matrix synthesis requires a numeric evolution_time.")
        u_big = ham.exact_unitary(float(params.evolution_time), endianness="big", inverse=params.inverse)
        circuit.append(cirq.MatrixGate(u_big, name="exp(-iHt)").on(*qs))
        id_coeff = 0.0  # Already included in u_big

    else:
        raise ValueError(
            f"Native Cirq engine supports 'lie_trotter', 'suzuki_trotter', 'commuting_trotter', "
            f"'qdrift', and 'exact_matrix' (got '{method}'). Use source_language='qiskit' with "
            f"target_language='cirq' for '{method}'."
        )

    if abs(id_coeff) > 1e-15 and not is_symbolic_time:
        circuit.append(cirq.global_phase_operation(np.exp(-1.0j * id_coeff * float(t_eff))))

    if hp.compute_exact_reference and not is_symbolic_time and n <= 10:
        u_ref_big = ham.exact_unitary(float(params.evolution_time), endianness="big", inverse=params.inverse)
        u_ref = u_ref_big if endianness == "big" else permute_endianness(u_ref_big, n)
        diagnostics["exact_reference_unitary"] = u_ref
        init_spec = params.initial_state
        if init_spec is None:
            psi0 = np.zeros(1 << n, dtype=complex)
            psi0[0] = 1.0
        elif isinstance(init_spec, str):
            psi0 = np.zeros(1 << n, dtype=complex)
            psi0[int(init_spec, 2)] = 1.0
        else:
            psi0 = np.asarray(init_spec, dtype=complex)
            psi0 = psi0 / np.linalg.norm(psi0)
        if params.num_ctrl_qubits == 0:
            psi_exact = u_ref @ psi0
            diagnostics["exact_reference_statevector"] = psi_exact
            diagnostics["exact_reference_density_matrix"] = np.outer(psi_exact, psi_exact.conj())

    cirq_plugin = LanguageRegistry.get("cirq")
    optimized = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        optimized,
        qubits=qs,
        name=config.name,
        data_qubits=tuple(range(n)),
        ancilla_contract=AncillaContract(),
        metadata={"method": method, "engine": "cirq_native"},
    )
    if is_symbolic_time and abs(id_coeff) > 1e-15:
        ir.global_phase = ir.global_phase + (-id_coeff * t_eff)

    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug="simulating_quantum_hamiltonian_dynamics",
        source_language="cirq",
        ir=ir,
        native_artifact=optimized,
        language_config=config.language,
        compilation_config=config.compilation,
        ensemble_circuits=ensemble_irs,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
