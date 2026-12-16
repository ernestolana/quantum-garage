"""Native PennyLane synthesis engine for Quantum Chaos and Dynamical Correlations.

Synthesizes OTOCs (`swingle_interferometric`), direct Loschmidt echoes (`direct_echo`),
multi-time dynamical correlators (`pedernales_multitime`), and DQC1 trace tests via
PennyLane ``PennyLaneOpSpec`` tapes, compatible with analytic Parameter-Shift differentiation
(``compute_observable_gradients``) for symbolic time derivatives $\\partial_t F(t)$!
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    build_trial_state_gates,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.pennylane_impl import (
    _emit_canonical_gates_pml,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.common import (
    compute_exact_chaos_reference,
    resolve_local_unitary_observable,
    resolve_perturbed_hamiltonian,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.spec import (
    QuantumChaosHyperparams,
    QuantumChaosParams,
    estimate_dqc1_shot_complexity,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit, invert_instruction
from tqg.core.operators import PauliHamiltonian, PauliTerm
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir

ALGO_SLUG = "quantum_chaos_and_dynamical_correlations"


def _emit_local_pauli_pml(
    ops: list[PennyLaneOpSpec],
    target_wires: Sequence[int],
    pt: PauliTerm,
    *,
    ctrl_wire: int | None = None,
    ctrl_val: int = 1,
    dagger: bool = False,
) -> float:
    phase = np.conj(pt.coeff) if dagger else pt.coeff
    ang = float(np.angle(phase))
    if ctrl_wire is None:
        for q_loc, sym in pt.paulis:
            w = target_wires[q_loc]
            ops.append(PennyLaneOpSpec(f"Pauli{sym}", (w,)))
        return ang

    if ctrl_val == 0:
        ops.append(PennyLaneOpSpec("PauliX", (ctrl_wire,)))
    for q_loc, sym in pt.paulis:
        w = target_wires[q_loc]
        if sym == "X":
            ops.append(PennyLaneOpSpec("CNOT", (ctrl_wire, w)))
        elif sym == "Z":
            ops.append(PennyLaneOpSpec("CZ", (ctrl_wire, w)))
        elif sym == "Y":
            ops.append(PennyLaneOpSpec("PhaseShift", (w,), (-0.5 * math.pi,)))
            ops.append(PennyLaneOpSpec("CNOT", (ctrl_wire, w)))
            ops.append(PennyLaneOpSpec("S", (w,)))
    if abs(ang) > 1e-13:
        ops.append(PennyLaneOpSpec("PhaseShift", (ctrl_wire,), (ang,)))
    if ctrl_val == 0:
        ops.append(PennyLaneOpSpec("PauliX", (ctrl_wire,)))
    return 0.0


def _append_remapped_ir_to_pml(
    ops: list[PennyLaneOpSpec],
    ir: QuantumIRCircuit,
    wire_map: Sequence[int],
) -> Any:
    for sp_op in ir_to_pennylane_specs(ir):
        ops.append(PennyLaneOpSpec(sp_op.op_name, tuple(wire_map[w] for w in sp_op.wires), sp_op.params))
    return ir.global_phase


def compile_pennylane_quantum_chaos(config: TQGConfig) -> CompiledSubroutine:
    """Compile Quantum Chaos and Dynamical Correlations natively via PennyLane ``PennyLaneOpSpec``."""
    import tqg

    params = QuantumChaosParams.from_dict(config.parameters)
    hp = QuantumChaosHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    if params.hamiltonian is None:
        raise ValueError("Native PennyLane engine requires 'hamiltonian'.")
    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
    n = ham.num_qubits

    method = hp.method
    if method == "auto":
        if params.correlation_type == "multi_time_correlator":
            method = "pedernales_multitime"
        elif params.correlation_type == "loschmidt_echo":
            method = "direct_echo" if (params.ensemble == "pure_state" and not hp.allow_ancillas) else "dqc1_hadamard_trace"
        else:
            method = "swingle_interferometric"

    supported_pml = {"swingle_interferometric", "direct_echo", "pedernales_multitime", "dqc1_hadamard_trace"}
    if method not in supported_pml:
        raise ValueError(f"Native PennyLane engine supports {sorted(supported_pml)} (got '{method}').")

    time_expr: Any = (
        sp.Symbol("t", real=True)
        if (hp.symbolic_parameters and isinstance(params.evolution_time, (int, float)))
        else params.evolution_time
    )
    is_symbolic = isinstance(time_expr, sp.Basic) and len(time_expr.free_symbols) > 0

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "correlation_type": params.correlation_type,
        "ensemble": params.ensemble,
        "num_system_qubits": n,
        "dqc1_shot_complexity_est": estimate_dqc1_shot_complexity(hp.error_budget),
    }

    def _fwd_bwd_pml(h_op: PauliHamiltonian, t_arg: Any, div: int = 2) -> tuple[QuantumIRCircuit, QuantumIRCircuit]:
        sub_f = tqg.build_hamiltonian_subroutine(
            h_op,
            time=t_arg,
            source_language="pennylane",
            method="commuting_trotter" if hp.hamiltonian_sim_method not in ("lie_trotter", "suzuki_trotter", "commuting_trotter") else hp.hamiltonian_sim_method,
            suzuki_order=hp.suzuki_order,
            trotter_steps=hp.trotter_steps,
            error_budget=max(1e-8, hp.error_budget / max(1, div)),
        )
        inv_i = [invert_instruction(i) for i in reversed(sub_f.ir.instructions)]
        ir_b = QuantumIRCircuit(num_qubits=sub_f.num_qubits, instructions=inv_i, global_phase=-sub_f.ir.global_phase)
        return sub_f.ir, ir_b

    def _prep_ensemble_pml(sys_w: list[int], bath_w: list[int]) -> None:
        nonlocal global_phase
        if params.ensemble == "pure_state":
            gates, _ = build_trial_state_gates(ham, params.system_state)
            remapped = [(nm, tuple(sys_w[q] for q in qs), ps) for nm, qs, ps in gates]
            _emit_canonical_gates_pml(ops, remapped)
        elif params.ensemble == "infinite_temperature":
            for sw, bw in zip(sys_w, bath_w):
                ops.append(PennyLaneOpSpec("Hadamard", (sw,)))
                ops.append(PennyLaneOpSpec("CNOT", (sw, bw)))
        else:
            th_sub = tqg.build_thermal_state_subroutine(
                ham,
                beta=params.beta,
                thermal_representation="purified",
                method="qite",
                source_language="pennylane",
                error_budget=max(1e-6, 0.25 * hp.error_budget),
            )
            global_phase = global_phase + _append_remapped_ir_to_pml(ops, th_sub.ir, sys_w + bath_w)

    if method == "direct_echo":
        tot_q = n
        sys_w = list(range(n))
        if params.system_state not in (None, "zero", "0" * n):
            gates, _ = build_trial_state_gates(ham, params.system_state)
            _emit_canonical_gates_pml(ops, gates)
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        ir_p, _ = _fwd_bwd_pml(h_pert, time_expr, 2)
        _, ir_u0_b = _fwd_bwd_pml(ham, time_expr, 2)
        global_phase = global_phase + _append_remapped_ir_to_pml(ops, ir_p, sys_w)
        global_phase = global_phase + _append_remapped_ir_to_pml(ops, ir_u0_b, sys_w)
        data_qs: tuple[int, ...] = tuple(sys_w)
        ancilla_contract = AncillaContract()

    elif method == "swingle_interferometric":
        w_pt, _ = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, _ = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
        if w_pt is None or v_pt is None:
            raise ValueError("Native PennyLane OTOC engine expects Pauli observables W and V.")
        needs_bath = params.ensemble != "pure_state"
        tot_q = 1 + (2 * n if needs_bath else n)
        probe_w = 0
        sys_w = list(range(1, 1 + n))
        bath_w = list(range(1 + n, 1 + 2 * n)) if needs_bath else []

        _prep_ensemble_pml(sys_w, bath_w)
        ir_f, ir_b = _fwd_bwd_pml(ham, time_expr, 2)
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        global_phase = global_phase + _emit_local_pauli_pml(ops, sys_w, v_pt, ctrl_wire=probe_w, ctrl_val=1)
        global_phase = global_phase + _append_remapped_ir_to_pml(ops, ir_f, sys_w)
        global_phase = global_phase + _emit_local_pauli_pml(ops, sys_w, w_pt)
        global_phase = global_phase + _append_remapped_ir_to_pml(ops, ir_b, sys_w)
        global_phase = global_phase + _emit_local_pauli_pml(ops, sys_w, v_pt, ctrl_wire=probe_w, ctrl_val=0)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "pedernales_multitime":
        ops_raw = params.correlator_operators or [params.operator_v or "Z0", params.operator_w or "Z0"]
        t_def = 1.0 if is_symbolic else float(params.evolution_time)
        times_raw: list[Any] = list(params.correlator_times) if params.correlator_times is not None else [0.0, time_expr if is_symbolic else t_def]
        if len(ops_raw) != 2:
            raise ValueError("Native PennyLane pedernales_multitime supports 2-time correlators; use source_language='qiskit' for m >= 3.")
        op0_pt, _ = resolve_local_unitary_observable(ops_raw[0], n, default_wire=0, default_pauli="Z", endianness=endianness)
        op1_pt, _ = resolve_local_unitary_observable(ops_raw[1], n, default_wire=0, default_pauli="Z", endianness=endianness)
        assert op0_pt is not None and op1_pt is not None

        needs_bath = params.ensemble != "pure_state"
        tot_q = 1 + (2 * n if needs_bath else n)
        probe_w = 0
        sys_w = list(range(1, 1 + n))
        bath_w = list(range(1 + n, 1 + 2 * n)) if needs_bath else []
        _prep_ensemble_pml(sys_w, bath_w)
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        t0_v, t1_v = times_raw[0], times_raw[1]
        if isinstance(t0_v, sp.Basic) or abs(float(t0_v)) > 1e-15:
            ir_u0, _ = _fwd_bwd_pml(ham, t0_v, 3)
            global_phase = global_phase + _append_remapped_ir_to_pml(ops, ir_u0, sys_w)
        global_phase = global_phase + _emit_local_pauli_pml(ops, sys_w, op0_pt, ctrl_wire=probe_w, ctrl_val=1)
        ir_u10, _ = _fwd_bwd_pml(ham, t1_v - t0_v, 3)
        global_phase = global_phase + _append_remapped_ir_to_pml(ops, ir_u10, sys_w)
        global_phase = global_phase + _emit_local_pauli_pml(ops, sys_w, op1_pt, ctrl_wire=probe_w, ctrl_val=0, dagger=True)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:  # dqc1_hadamard_trace via controlled lowering into PennyLaneOpSpec
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters={**config.hyperparameters, "method": "dqc1_hadamard_trace", "compute_exact_reference": False},
            )
        )
        ops = ir_to_pennylane_specs(q_sub.ir)
        global_phase = q_sub.ir.global_phase
        tot_q = q_sub.num_qubits
        data_qs = q_sub.ir.data_qubits
        ancilla_contract = q_sub.ir.ancilla_contract

    if hp.compute_exact_reference and not is_symbolic and n <= 8 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_chaos_reference(params, hp, method=method, endianness=endianness))

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update({"method": method, "engine": "pennylane_native", "correlation_type": params.correlation_type})
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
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
