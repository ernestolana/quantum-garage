"""Native Cirq synthesis engine for Preparing Eigenstates and Thermal States.

Synthesizes eigenstate and thermal/Gibbs state-preparation subroutines natively in Google Cirq
using ``cirq.PauliStringPhasor``, ``cirq.MatrixGate``, and native ``cirq.Circuit`` gates
(including symbolic ``sympy`` variational parameters), lowering via ``cirq_to_ir`` with full
``AncillaContract`` (including ``discard_qubits`` for Thermofield-Double partial traces).
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    _householder_state_unitary_big,
    adiabatic_schedule_value,
    build_ge_molnar_cirac_tfd_parent_hamiltonians,
    build_trial_state_gates,
    compute_exact_eigen_thermal_reference,
    compute_mps_staircase_unitaries,
    compute_qite_steps,
    optimize_variational_eigen_thermal,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    EigenThermalHyperparams,
    EigenThermalParams,
    estimate_adiabatic_steps,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.cirq_impl import (
    _append_pauli_term_exp_cirq,
    _append_suzuki_cirq,
)
from tqg.bridges.cross_language import cirq_to_ir
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian, PauliTerm
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "preparing_eigenstates_and_thermal_states"


def _append_canonical_gates_cirq(
    circuit: Any,
    qs: list[Any],
    gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]],
) -> None:
    import cirq

    for name, wires, ps in gates:
        if name == "h":
            circuit.append(cirq.H(qs[wires[0]]))
        elif name == "x":
            circuit.append(cirq.X(qs[wires[0]]))
        elif name == "ry":
            circuit.append(cirq.ry(float(ps[0])).on(qs[wires[0]]))
        elif name == "rz":
            circuit.append(cirq.rz(float(ps[0])).on(qs[wires[0]]))
        elif name == "cx":
            circuit.append(cirq.CNOT(qs[wires[0]], qs[wires[1]]))
        else:
            raise ValueError(f"Unsupported canonical gate '{name}' in Cirq engine.")


def compile_cirq_eigenstates_and_thermal(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Cirq subroutine for Preparing Eigenstates and Thermal States."""
    import cirq

    params = EigenThermalParams.from_dict(config.parameters)
    hp = EigenThermalHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
    n = ham.num_qubits
    method = "qite" if hp.method == "auto" else hp.method
    if hp.symbolic_parameters and hp.method == "auto":
        method = "variational_free_energy"

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "state_type": params.state_type,
        "num_system_qubits": n,
    }
    ancilla_contract = AncillaContract()
    data_qs: tuple[int, ...] = tuple(range(n))

    if method == "qite":
        tot_q, init_gates, step_rots, qite_diag = compute_qite_steps(ham, params, hp)
        qs = list(cirq.LineQubit.range(tot_q))
        _append_canonical_gates_cirq(circuit, qs, init_gates)
        for rots in step_rots:
            for p_tup, theta in rots:
                unit_t = PauliTerm(num_qubits=tot_q, paulis=p_tup, coeff=1.0)
                _append_pauli_term_exp_cirq(circuit, qs, unit_t, theta)
        if params.is_thermal:
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        diagnostics.update(qite_diag)

    elif method == "adiabatic":
        if params.is_thermal:
            h0, h1 = build_ge_molnar_cirac_tfd_parent_hamiltonians(ham, float(params.beta))
            n_tot = 2 * n
            qs = list(cirq.LineQubit.range(n_tot))
            for q in range(n):
                circuit.append([cirq.H(qs[q]), cirq.CNOT(qs[q], qs[q + n])])
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            n_tot = n
            qs = list(cirq.LineQubit.range(n_tot))
            if params.initial_hamiltonian is not None:
                h0 = PauliHamiltonian.from_any(params.initial_hamiltonian, endianness=endianness)
                _, evecs0 = np.linalg.eigh(h0.to_matrix("big"))
                u0_big = _householder_state_unitary_big(evecs0[:, 0])
                circuit.append(cirq.MatrixGate(u0_big, name="Prep_H0").on(*qs))
            else:
                h0 = PauliHamiltonian.from_sparse_terms(n, [("X", [q], -1.0) for q in range(n)], label="Mixer_X")
                circuit.append(cirq.H.on_each(*qs))
            h1 = ham

        gap_hint = params.spectral_gap or 0.5
        est_t, est_steps = estimate_adiabatic_steps(h1, gap_hint, hp.error_budget, schedule=hp.adiabatic_schedule)
        t_adiab = float(hp.adiabatic_time) if hp.adiabatic_time is not None else est_t
        steps = int(hp.adiabatic_steps) if hp.adiabatic_steps is not None else est_steps
        dt = t_adiab / max(1, steps)
        accum_phase = 0.0

        for s_idx in range(steps):
            u_mid = (s_idx + 0.5) / steps
            s_val = adiabatic_schedule_value(u_mid, hp.adiabatic_schedule)
            h_inst = ((1.0 - s_val) * h0 + s_val * h1).simplify()
            id_c = sum(float(t.coeff.real) for t in h_inst.terms if not t.paulis)
            accum_phase += -id_c * dt
            non_id = [t for t in h_inst.terms if t.paulis]
            if non_id:
                cliques = [g.terms for g in PauliHamiltonian(n_tot, non_id).commuting_groups()]
                _append_suzuki_cirq(circuit, qs, cliques, dt, hp.suzuki_order)

        if abs(accum_phase) > 1e-15:
            circuit.append(cirq.global_phase_operation(np.exp(1.0j * accum_phase)))
        diagnostics.update({"adiabatic_time": t_adiab, "adiabatic_steps": steps, "adiabatic_schedule": hp.adiabatic_schedule})

    elif method == "mps_sequential":
        ref_tmp = compute_exact_eigen_thermal_reference(ham, params, endianness="big")
        if params.is_thermal:
            evals, evecs = np.linalg.eigh(ham.to_matrix("big"))
            boltz = np.exp(-float(params.beta) * (evals - evals[0]))
            sqrt_p = np.sqrt(boltz / np.sum(boltz))
            sqrt_rho = (evecs * sqrt_p[None, :]) @ evecs.conj().T
            target_psi_big = sqrt_rho.reshape(1 << (2 * n))
            n_tot = 2 * n
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            target_psi_big = np.asarray(ref_tmp["exact_reference_statevector"], dtype=complex)
            n_tot = n
        qs = list(cirq.LineQubit.range(n_tot))
        staircase, max_bond = compute_mps_staircase_unitaries(
            target_psi_big,
            num_qubits=n_tot,
            max_bond_dim=hp.mps_bond_dim,
        )
        for step_i, (wires, u_step_big) in enumerate(staircase):
            circuit.append(cirq.MatrixGate(u_step_big, name=f"MPS_{step_i}").on(*(qs[w] for w in wires)))
        diagnostics.update({"mps_max_bond_dim_used": max_bond, "mps_staircase_gates": len(staircase)})

    elif method == "variational_free_energy":
        num_layers, phis_opt, thetas_opt, init_gates, var_info = optimize_variational_eigen_thermal(ham, params, hp)
        if params.is_thermal:
            n_tot = 2 * n
            qs = list(cirq.LineQubit.range(n_tot))
            ph0: Any = sp.Symbol("phi_0") if hp.symbolic_parameters else float(phis_opt[0])  # type: ignore[index]
            circuit.append(cirq.ry(ph0).on(qs[0]))
            for q in range(1, n):
                ph_a: Any = sp.Symbol(f"phi_{2*q - 1}") if hp.symbolic_parameters else float(phis_opt[2 * q - 1])  # type: ignore[index]
                ph_c: Any = sp.Symbol(f"phi_{2*q}") if hp.symbolic_parameters else float(phis_opt[2 * q])  # type: ignore[index]
                circuit.append(cirq.ry(ph_a).on(qs[q]))
                # Decompose CRY(ph_c, q-1, q) into RY(ph_c/2, q); CX(q-1, q); RY(-ph_c/2, q); CX(q-1, q) so symbolic params work in Cirq!
                circuit.append(cirq.ry(0.5 * ph_c).on(qs[q]))
                circuit.append(cirq.CNOT(qs[q - 1], qs[q]))
                circuit.append(cirq.ry(-0.5 * ph_c).on(qs[q]))
                circuit.append(cirq.CNOT(qs[q - 1], qs[q]))
            for q in range(n):
                circuit.append(cirq.CNOT(qs[q], qs[q + n]))
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            n_tot = n
            qs = list(cirq.LineQubit.range(n_tot))
            _append_canonical_gates_cirq(circuit, qs, init_gates)

        idx = 0
        for q in range(n):
            th_y: Any = sp.Symbol(f"theta_{idx}") if hp.symbolic_parameters else float(thetas_opt[idx])
            th_z: Any = sp.Symbol(f"theta_{idx+1}") if hp.symbolic_parameters else float(thetas_opt[idx + 1])
            circuit.append([cirq.ry(th_y).on(qs[q]), cirq.rz(th_z).on(qs[q])])
            idx += 2
        for _ in range(num_layers):
            for q in range(n - 1):
                circuit.append(cirq.CNOT(qs[q], qs[q + 1]))
            for q in range(n):
                th_y = sp.Symbol(f"theta_{idx}") if hp.symbolic_parameters else float(thetas_opt[idx])
                th_z = sp.Symbol(f"theta_{idx+1}") if hp.symbolic_parameters else float(thetas_opt[idx + 1])
                circuit.append([cirq.ry(th_y).on(qs[q]), cirq.rz(th_z).on(qs[q])])
                idx += 2
        diagnostics.update(var_info)

    elif method == "exact_state":
        ref_ex = compute_exact_eigen_thermal_reference(ham, params, endianness="big")
        if params.is_thermal or params.is_steady_state:
            if params.is_thermal and params.thermal_representation == "purified":
                psi_tfd = np.asarray(ref_ex["exact_reference_statevector"], dtype=complex)
                u_big = _householder_state_unitary_big(psi_tfd)
                qs = list(cirq.LineQubit.range(2 * n))
                circuit.append(cirq.MatrixGate(u_big, name="Exact_TFD").on(*qs))
                data_qs = tuple(range(2 * n))
            else:
                rho_big = np.asarray(ref_ex["exact_reference_density_matrix"], dtype=complex)
                evals_r, evecs_r = np.linalg.eigh(0.5 * (rho_big + rho_big.conj().T))
                probs_r = np.maximum(0.0, evals_r)
                probs_r = probs_r / max(float(np.sum(probs_r)), 1e-30)
                sqrt_rho = (evecs_r * np.sqrt(probs_r)[None, :]) @ evecs_r.conj().T
                u_big = _householder_state_unitary_big(sqrt_rho.reshape(1 << (2 * n)))
                qs = list(cirq.LineQubit.range(2 * n))
                circuit.append(cirq.MatrixGate(u_big, name="Exact_Purified").on(*qs))
                data_qs = tuple(range(n))
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            psi_eig = np.asarray(ref_ex["exact_reference_statevector"], dtype=complex)
            u_big = _householder_state_unitary_big(psi_eig)
            qs = list(cirq.LineQubit.range(n))
            circuit.append(cirq.MatrixGate(u_big, name="Exact_Eigenstate").on(*qs))
            data_qs = tuple(range(n))

    else:
        raise ValueError(
            f"Native Cirq engine supports 'qite', 'adiabatic', 'mps_sequential', 'variational_free_energy', "
            f"and 'exact_state' (got '{method}'). Use source_language='qiskit' with target_language='cirq' "
            f"to run '{method}' seamlessly in Cirq via TQG's cross-language bridge."
        )

    if hp.compute_exact_reference and not hp.symbolic_parameters and n <= 10 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_eigen_thermal_reference(ham, params, endianness=endianness))

    cirq_plugin = LanguageRegistry.get("cirq")
    optimized = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        optimized,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "cirq_native",
            "state_type": params.state_type,
            "state_preparation": True,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="cirq",
        ir=ir,
        native_artifact=optimized,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
