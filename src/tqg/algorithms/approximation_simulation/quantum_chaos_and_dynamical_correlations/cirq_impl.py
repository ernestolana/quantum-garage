"""Native Cirq synthesis engine for Quantum Chaos and Dynamical Correlations.

Synthesizes OTOCs, DQC1 Hadamard trace tests, direct Loschmidt echoes, Thermofield-Double
regulated OTOCs, multi-time correlators, and 1D Haar brickwork circuits natively in Google Cirq
(supporting symbolic ``sympy`` evolution times and ``TQGSubroutineGate`` packaging).
"""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.cirq_impl import (
    _append_canonical_gates_cirq,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    build_trial_state_gates,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.common import (
    compute_exact_chaos_reference,
    estimate_1d_brickwork_otoc_classical,
    resolve_local_unitary_observable,
    resolve_perturbed_hamiltonian,
    sample_1d_haar_brickwork_layers,
    transpose_pauli_hamiltonian,
    transpose_pauli_term,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.spec import (
    QuantumChaosHyperparams,
    QuantumChaosParams,
    estimate_dqc1_shot_complexity,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit, invert_instruction
from tqg.core.operators import PauliHamiltonian, PauliTerm
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "quantum_chaos_and_dynamical_correlations"


def _append_local_unitary_cirq(
    circuit: Any,
    target_qs: Sequence[Any],
    pt: PauliTerm | None,
    u_mat_big: np.ndarray | None,
    *,
    ctrl_q: Any | None = None,
    ctrl_val: int = 1,
    dagger: bool = False,
) -> None:
    import cirq

    if pt is not None:
        phase = np.conj(pt.coeff) if dagger else pt.coeff
        ang = float(np.angle(phase))
        if ctrl_q is None:
            for q_loc, sym in pt.paulis:
                w = target_qs[q_loc]
                if sym == "X":
                    circuit.append(cirq.X(w))
                elif sym == "Y":
                    circuit.append(cirq.Y(w))
                elif sym == "Z":
                    circuit.append(cirq.Z(w))
            if abs(ang) > 1e-13:
                circuit.append(cirq.global_phase_operation(np.exp(1.0j * ang)))
        else:
            if ctrl_val == 0:
                circuit.append(cirq.X(ctrl_q))
            for q_loc, sym in pt.paulis:
                w = target_qs[q_loc]
                if sym == "X":
                    circuit.append(cirq.CNOT(ctrl_q, w))
                elif sym == "Z":
                    circuit.append(cirq.CZ(ctrl_q, w))
                elif sym == "Y":
                    circuit.append([(cirq.S**-1).on(w), cirq.CNOT(ctrl_q, w), cirq.S(w)])
            if abs(ang) > 1e-13:
                circuit.append(cirq.ZPowGate(exponent=ang / np.pi).on(ctrl_q))
            if ctrl_val == 0:
                circuit.append(cirq.X(ctrl_q))
        return

    assert u_mat_big is not None
    mat = u_mat_big.conj().T if dagger else u_mat_big
    mg = cirq.MatrixGate(mat, name="Obs_dg" if dagger else "Obs")
    if ctrl_q is None:
        circuit.append(mg.on(*target_qs))
    else:
        if ctrl_val == 0:
            circuit.append(cirq.X(ctrl_q))
        circuit.append(mg.on(*target_qs).controlled_by(ctrl_q))
        if ctrl_val == 0:
            circuit.append(cirq.X(ctrl_q))


def _prepare_ensemble_cirq(
    circuit: Any,
    ham: PauliHamiltonian | None,
    params: QuantumChaosParams,
    hp: QuantumChaosHyperparams,
    sys_qs: list[Any],
    bath_qs: list[Any],
) -> None:
    import cirq
    import tqg

    n = len(sys_qs)
    if params.ensemble == "pure_state":
        if ham is not None:
            gates, _ = build_trial_state_gates(ham, params.system_state)
            _append_canonical_gates_cirq(circuit, sys_qs, gates)
        else:
            if params.system_state == "plus":
                circuit.append(cirq.H.on_each(*sys_qs))
            elif isinstance(params.system_state, str) and len(params.system_state) == n:
                for idx, ch in enumerate(params.system_state):
                    if ch == "1":
                        circuit.append(cirq.X(sys_qs[idx]))
        return

    if params.ensemble == "infinite_temperature":
        for sq, bq in zip(sys_qs, bath_qs):
            circuit.append([cirq.H(sq), cirq.CNOT(sq, bq)])
        return

    assert ham is not None
    th_sub = tqg.build_thermal_state_subroutine(
        ham,
        beta=params.beta,
        thermal_representation="purified",
        method="qite" if hp.thermal_prep_method == "qsvt_chebyshev" else hp.thermal_prep_method,
        source_language="cirq",
        error_budget=max(1e-6, 0.25 * hp.error_budget),
    )
    circuit.append(ir_to_cirq_ops(th_sub.ir, sys_qs + bath_qs))


def _build_fwd_bwd_ir_cirq(
    ham: PauliHamiltonian,
    time_val: Any,
    hp: QuantumChaosHyperparams,
    leg_divisor: int = 2,
) -> tuple[QuantumIRCircuit, QuantumIRCircuit]:
    import tqg

    sub_fwd = tqg.build_hamiltonian_subroutine(
        ham,
        time=time_val,
        source_language="cirq",
        method=hp.hamiltonian_sim_method if hp.hamiltonian_sim_method in ("lie_trotter", "suzuki_trotter", "commuting_trotter", "exact_matrix") else "commuting_trotter",
        suzuki_order=hp.suzuki_order,
        trotter_steps=hp.trotter_steps,
        error_budget=max(1e-8, float(hp.error_budget) / max(1, leg_divisor)),
    )
    inv_insts = [invert_instruction(i) for i in reversed(sub_fwd.ir.instructions)]
    inv_ir = QuantumIRCircuit(
        num_qubits=sub_fwd.num_qubits,
        instructions=inv_insts,
        global_phase=-sub_fwd.ir.global_phase,
        data_qubits=sub_fwd.ir.data_qubits,
        ancilla_contract=sub_fwd.ir.ancilla_contract,
        name=f"{sub_fwd.name}_dg",
    )
    return sub_fwd.ir, inv_ir


def compile_cirq_quantum_chaos(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Cirq subroutine for Quantum Chaos and Dynamical Correlations."""
    import cirq
    import tqg

    params = QuantumChaosParams.from_dict(config.parameters)
    hp = QuantumChaosHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    method = hp.method
    if method == "auto":
        if params.hamiltonian is None:
            method = "haar_brickwork"
        elif params.correlation_type == "multi_time_correlator":
            method = "pedernales_multitime"
        elif params.correlation_type == "loschmidt_echo":
            method = "direct_echo" if (params.ensemble == "pure_state" and not hp.allow_ancillas) else "dqc1_hadamard_trace"
        elif params.ensemble == "thermally_regulated":
            method = "tfd_purified_otoc"
        elif params.otoc_order > 1:
            method = "dqc1_hadamard_trace"
        else:
            method = "swingle_interferometric"

    supported_cirq = {
        "swingle_interferometric",
        "dqc1_hadamard_trace",
        "direct_echo",
        "tfd_purified_otoc",
        "pedernales_multitime",
        "haar_brickwork",
    }
    if method not in supported_cirq:
        raise ValueError(
            f"Native Cirq engine supports {sorted(supported_cirq)} (got '{method}'). "
            "Use source_language='qiskit' with target_language='cirq' to run any method in Cirq via TQG's bridge."
        )

    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness) if params.hamiltonian is not None else None
    n = ham.num_qubits if ham is not None else int(params.num_qubits or 4)

    time_expr: Any = (
        sp.Symbol("t")
        if (hp.symbolic_parameters and isinstance(params.evolution_time, (int, float)))
        else params.evolution_time
    )
    is_symbolic = isinstance(time_expr, sp.Basic) and len(time_expr.free_symbols) > 0

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "correlation_type": params.correlation_type,
        "ensemble": params.ensemble,
        "quadrature": params.quadrature,
        "num_system_qubits": n,
        "dqc1_shot_complexity_est": estimate_dqc1_shot_complexity(hp.error_budget),
    }
    bw_layers_used = None

    if method == "direct_echo":
        assert ham is not None
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        qs = list(cirq.LineQubit.range(n))
        if params.system_state not in (None, "zero", "0" * n):
            gates, _ = build_trial_state_gates(ham, params.system_state)
            _append_canonical_gates_cirq(circuit, qs, gates)
        ir_pert, _ = _build_fwd_bwd_ir_cirq(h_pert, time_expr, hp, leg_divisor=2)
        _, ir_u0_bwd = _build_fwd_bwd_ir_cirq(ham, time_expr, hp, leg_divisor=2)
        circuit.append(ir_to_cirq_ops(ir_pert, qs))
        circuit.append(ir_to_cirq_ops(ir_u0_bwd, qs))
        data_qs: tuple[int, ...] = tuple(range(n))
        ancilla_contract = AncillaContract()

    elif method == "swingle_interferometric":
        assert ham is not None
        w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
        needs_bath = params.ensemble != "pure_state"
        tot_q = 1 + (2 * n if needs_bath else n)
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + n]
        bath_qs = qs[1 + n : 1 + 2 * n] if needs_bath else []

        _prepare_ensemble_cirq(circuit, ham, params, hp, sys_qs, bath_qs)
        ir_fwd, ir_bwd = _build_fwd_bwd_ir_cirq(ham, time_expr, hp, leg_divisor=2)

        circuit.append(cirq.H(probe_q))
        _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=1)
        circuit.append(ir_to_cirq_ops(ir_fwd, sys_qs))
        _append_local_unitary_cirq(circuit, sys_qs, w_pt, w_mat)
        circuit.append(ir_to_cirq_ops(ir_bwd, sys_qs))
        _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=0)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + n))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + n, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "tfd_purified_otoc":
        assert ham is not None
        w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
        wt_pt = transpose_pauli_term(w_pt) if w_pt is not None else None
        wt_mat = w_mat.T if w_mat is not None else None
        vt_pt = transpose_pauli_term(v_pt) if v_pt is not None else None
        vt_mat = v_mat.T if v_mat is not None else None
        ham_t = transpose_pauli_hamiltonian(ham)

        tot_q = 1 + 2 * n
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs, bath_qs = qs[0], qs[1 : 1 + n], qs[1 + n : 1 + 2 * n]
        if params.ensemble == "infinite_temperature" or params.beta <= 1e-12:
            for sq, bq in zip(sys_qs, bath_qs):
                circuit.append([cirq.H(sq), cirq.CNOT(sq, bq)])
        else:
            ens_override = QuantumChaosParams(**{**params.__dict__, "ensemble": "thermally_regulated"})
            _prepare_ensemble_cirq(circuit, ham, ens_override, hp, sys_qs, bath_qs)

        ir_a_fwd, ir_a_bwd = _build_fwd_bwd_ir_cirq(ham, time_expr, hp, leg_divisor=4)
        ir_b_fwd, ir_b_bwd = _build_fwd_bwd_ir_cirq(ham_t, -time_expr, hp, leg_divisor=4)

        circuit.append(cirq.H(probe_q))
        circuit.append(ir_to_cirq_ops(ir_a_fwd, sys_qs))
        circuit.append(ir_to_cirq_ops(ir_b_fwd, bath_qs))
        _append_local_unitary_cirq(circuit, sys_qs, w_pt, w_mat, ctrl_q=probe_q, ctrl_val=0)
        _append_local_unitary_cirq(circuit, bath_qs, wt_pt, wt_mat, ctrl_q=probe_q, ctrl_val=1)
        circuit.append(ir_to_cirq_ops(ir_a_bwd, sys_qs))
        circuit.append(ir_to_cirq_ops(ir_b_bwd, bath_qs))
        _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=0)
        _append_local_unitary_cirq(circuit, bath_qs, vt_pt, vt_mat, ctrl_q=probe_q, ctrl_val=1)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + n))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + n, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "pedernales_multitime":
        assert ham is not None
        t_num_default = 1.0 if is_symbolic else float(params.evolution_time)
        ops_raw = params.correlator_operators or [params.operator_v or "Z0", params.operator_w or "Z0"]
        times_raw: list[Any] = (
            list(params.correlator_times)
            if params.correlator_times is not None
            else [0.0, time_expr if is_symbolic else t_num_default]
        )
        needs_bath = params.ensemble != "pure_state"
        tot_q = 1 + (2 * n if needs_bath else n)
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + n]
        bath_qs = qs[1 + n : 1 + 2 * n] if needs_bath else []

        _prepare_ensemble_cirq(circuit, ham, params, hp, sys_qs, bath_qs)
        circuit.append(cirq.H(probe_q))

        if len(ops_raw) == 2:
            op0_pt, op0_mat = resolve_local_unitary_observable(ops_raw[0], n, default_wire=0, default_pauli="Z", endianness=endianness)
            op1_pt, op1_mat = resolve_local_unitary_observable(ops_raw[1], n, default_wire=0, default_pauli="Z", endianness=endianness)
            t0_v, t1_v = times_raw[0], times_raw[1]
            if isinstance(t0_v, sp.Basic) or abs(float(t0_v)) > 1e-15:
                ir_u0, _ = _build_fwd_bwd_ir_cirq(ham, t0_v, hp, leg_divisor=3)
                circuit.append(ir_to_cirq_ops(ir_u0, sys_qs))
            _append_local_unitary_cirq(circuit, sys_qs, op0_pt, op0_mat, ctrl_q=probe_q, ctrl_val=1)
            ir_u10, _ = _build_fwd_bwd_ir_cirq(ham, t1_v - t0_v, hp, leg_divisor=3)
            circuit.append(ir_to_cirq_ops(ir_u10, sys_qs))
            _append_local_unitary_cirq(circuit, sys_qs, op1_pt, op1_mat, ctrl_q=probe_q, ctrl_val=0, dagger=True)
        else:
            # Delegate >=3-point controlled sequence via Qiskit IR subcircuit lowered into Cirq ops
            sub_q = tqg.compile_subroutine(
                TQGConfig(
                    algorithm=ALGO_SLUG,
                    language=config.language.__class__(source_language="qiskit", target_language="cirq"),
                    parameters=config.parameters,
                    hyperparameters={**config.hyperparameters, "method": "pedernales_multitime", "compute_exact_reference": False},
                )
            )
            circuit = cirq.Circuit(ir_to_cirq_ops(sub_q.ir, qs))
            data_qs = sub_q.ir.data_qubits
            ancilla_contract = sub_q.ir.ancilla_contract
            if hp.compute_exact_reference and not is_symbolic and n <= 8:
                diagnostics.update(compute_exact_chaos_reference(params, hp, method=method, endianness=endianness))
            ir_out = cirq_to_ir(circuit, qubits=qs, name=config.name, data_qubits=data_qs, ancilla_contract=ancilla_contract)
            return CompiledSubroutine(
                name=config.name,
                algorithm_slug=ALGO_SLUG,
                source_language="cirq",
                ir=ir_out,
                native_artifact=circuit,
                language_config=config.language,
                compilation_config=config.compilation,
                diagnostics=diagnostics,
            )

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + n))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + n, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "haar_brickwork":
        bw_layers = sample_1d_haar_brickwork_layers(n, params.brickwork_depth, seed=hp.random_seed)
        bw_layers_used = bw_layers
        w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)

        needs_bath = params.ensemble != "pure_state"
        tot_q = 1 + (2 * n if needs_bath else n)
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + n]
        bath_qs = qs[1 + n : 1 + 2 * n] if needs_bath else []

        _prepare_ensemble_cirq(circuit, ham, params, hp, sys_qs, bath_qs)
        circuit.append(cirq.H(probe_q))
        _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=1)
        for layer in bw_layers:
            for q0, q1, u4 in layer:
                circuit.append(cirq.MatrixGate(u4, name="Haar2Q").on(sys_qs[q0], sys_qs[q1]))
        _append_local_unitary_cirq(circuit, sys_qs, w_pt, w_mat)
        for layer in reversed(bw_layers):
            for q0, q1, u4 in reversed(layer):
                circuit.append(cirq.MatrixGate(u4.conj().T, name="Haar2Q_dg").on(sys_qs[q0], sys_qs[q1]))
        _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=0)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        diagnostics["classical_window_propagation"] = estimate_1d_brickwork_otoc_classical(
            n,
            params.brickwork_depth,
            operator_w=params.operator_w or "Z0",
            operator_v=params.operator_v or f"X{max(0, n - 1)}",
            window_radius=hp.brickwork_window_radius,
            seed=hp.random_seed,
            layers=bw_layers,
        )
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + n))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + n, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:  # dqc1_hadamard_trace
        assert ham is not None
        needs_bath = params.ensemble != "pure_state"
        tot_q = 1 + (2 * n if needs_bath else n)
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + n]
        bath_qs = qs[1 + n : 1 + 2 * n] if needs_bath else []

        _prepare_ensemble_cirq(circuit, ham, params, hp, sys_qs, bath_qs)
        circuit.append(cirq.H(probe_q))

        if params.correlation_type == "loschmidt_echo":
            h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
            c_pert = tqg.build_hamiltonian_subroutine(
                h_pert,
                time=time_expr,
                method=hp.hamiltonian_sim_method,
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=max(1e-8, 0.5 * hp.error_budget),
                num_ctrl_qubits=1,
            )
            c_u0_inv = tqg.build_hamiltonian_subroutine(
                ham,
                time=time_expr,
                method=hp.hamiltonian_sim_method,
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=max(1e-8, 0.5 * hp.error_budget),
                inverse=True,
                num_ctrl_qubits=1,
            )
            circuit.append(ir_to_cirq_ops(c_pert.ir, [probe_q] + sys_qs))
            circuit.append(ir_to_cirq_ops(c_u0_inv.ir, [probe_q] + sys_qs))
        else:
            w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
            v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
            c_fwd = tqg.build_hamiltonian_subroutine(
                ham,
                time=time_expr,
                method=hp.hamiltonian_sim_method,
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=max(1e-8, hp.error_budget / (4 * params.otoc_order)),
                num_ctrl_qubits=1,
            )
            c_bwd = c_fwd.inverse()
            for _ in range(params.otoc_order):
                _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=1)
                circuit.append(ir_to_cirq_ops(c_fwd.ir, [probe_q] + sys_qs))
                _append_local_unitary_cirq(circuit, sys_qs, w_pt, w_mat, ctrl_q=probe_q, ctrl_val=1)
                circuit.append(ir_to_cirq_ops(c_bwd.ir, [probe_q] + sys_qs))
                _append_local_unitary_cirq(circuit, sys_qs, v_pt, v_mat, ctrl_q=probe_q, ctrl_val=1, dagger=True)
                circuit.append(ir_to_cirq_ops(c_fwd.ir, [probe_q] + sys_qs))
                _append_local_unitary_cirq(circuit, sys_qs, w_pt, w_mat, ctrl_q=probe_q, ctrl_val=1, dagger=True)
                circuit.append(ir_to_cirq_ops(c_bwd.ir, [probe_q] + sys_qs))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + n))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + n, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    if hp.compute_exact_reference and not is_symbolic and n <= 8 and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_chaos_reference(
                params,
                hp,
                method=method,
                endianness=endianness,
                brickwork_layers=bw_layers_used,
            )
        )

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
            "correlation_type": params.correlation_type,
            "ensemble": params.ensemble,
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
