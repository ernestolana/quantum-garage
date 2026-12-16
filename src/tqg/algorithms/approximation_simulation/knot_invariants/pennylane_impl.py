"""Native PennyLane synthesis engine for *Knot Invariants* (`knot_invariants`).

Synthesizes Temperley–Lieb AJL path-model circuits (`ajl_step_local`, `ajl_control_free`),
planar Tutte/Potts circuits (`planar_tutte_potts`), and lowered topological/homological
subroutines via PennyLane ``PennyLaneOpSpec`` tapes, compatible with analytic Parameter-Shift
differentiation (``compute_observable_gradients``) for continuous root-of-unity angles $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.knot_invariants.common import (
    ajl_root_constants,
    compute_exact_knot_reference,
    is_valid_ajl_path,
    step_bits_to_path,
)
from tqg.algorithms.approximation_simulation.knot_invariants.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_knot_method,
)
from tqg.algorithms.approximation_simulation.knot_invariants.spec import (
    KnotInvariantsHyperparams,
    KnotInvariantsParams,
    estimate_ajl_shot_complexity,
    resolve_knot_or_braid,
    resolve_planar_graph,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_knot_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Knot Invariants* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = KnotInvariantsParams.from_dict(config.parameters)
    hp = KnotInvariantsHyperparams.from_dict(config.hyperparameters)
    method = resolve_auto_knot_method(params, hp)

    bw, n, knot_lbl = resolve_knot_or_braid(
        knot=params.knot,
        braid_word=params.braid_word,
        num_strands=params.num_strands,
        closure=params.closure,
    )

    if params.evaluation_angle is not None:
        theta_expr: Any = params.evaluation_angle
    elif hp.symbolic_parameters:
        theta_expr = sp.Symbol("theta", real=True)
    else:
        theta_expr = 2.0 * math.pi / params.root_of_unity_k

    is_symbolic = isinstance(theta_expr, sp.Basic) and len(theta_expr.free_symbols) > 0

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "invariant_type": params.invariant_type,
        "closure": params.closure,
        "quadrature": params.quadrature,
        "knot_label": knot_lbl,
        "num_strands": n,
        "num_crossings": len(bw),
        "shot_complexity_profile": estimate_ajl_shot_complexity(
            n, closure=params.closure, level_k=params.root_of_unity_k, error_budget=hp.error_budget
        ),
    }

    if method == "ajl_step_local" and n == 2:
        needs_bath = params.closure == "trace"
        tot_q = 3 if needs_bath else 2
        probe_w, s0 = 0, 1
        if params.closure == "plat":
            ops.append(PennyLaneOpSpec("PauliX", (s0,)))
        else:
            _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
            w_arr = np.zeros(2, dtype=float)
            for z in range(2):
                p = step_bits_to_path((z,))
                if is_valid_ajl_path(p, params.root_of_unity_k):
                    w_arr[z] = lam[p[-1]] / lam[1]
            prep_qc = build_mottonen_prep_circuit(np.sqrt(w_arr), name="MarkovPrep")
            for p_op in ir_to_pennylane_specs(qiskit_to_ir(prep_qc, optimization_level=0)):
                ops.append(PennyLaneOpSpec(p_op.op_name, (s0,), p_op.params))
            ops.append(PennyLaneOpSpec("CNOT", (s0, 2)))

        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        for g in bw:
            eps_s = 1 if g > 0 else -1
            ph_ang = 0.25 * eps_s * theta_expr
            rz_ang = eps_s * (theta_expr - math.pi)
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (ph_ang,)))
            ops.append(PennyLaneOpSpec("RZ", (s0,), (0.5 * rz_ang,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
            ops.append(PennyLaneOpSpec("RZ", (s0,), (-0.5 * rz_ang,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ((2,) if needs_bath else ())
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "planar_tutte_potts" and params.potts_states_q == 2:
        n_v, edges, g_lbl = resolve_planar_graph(params.planar_graph)
        tot_q = 1 + n_v
        probe_w = 0
        sys_w = list(range(1, 1 + n_v))
        phi = float(params.potts_angle)
        for w in range(tot_q):
            ops.append(PennyLaneOpSpec("Hadamard", (w,)))
        for u_v, v_v in edges:
            qu, qv = sys_w[u_v], sys_w[v_v]
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (0.5 * phi,)))
            ops.append(PennyLaneOpSpec("CNOT", (qu, qv)))
            ops.append(PennyLaneOpSpec("RZ", (qv,), (-0.5 * phi,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, qv)))
            ops.append(PennyLaneOpSpec("RZ", (qv,), (0.5 * phi,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, qv)))
            ops.append(PennyLaneOpSpec("CNOT", (qu, qv)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        diagnostics["planar_graph_label"] = g_lbl
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters={**config.hyperparameters, "compute_exact_reference": False},
                compilation=config.compilation,
            )
        )
        ops = ir_to_pennylane_specs(q_sub.ir)
        global_phase = q_sub.ir.global_phase
        tot_q = q_sub.num_qubits
        data_qs = q_sub.ir.data_qubits
        ancilla_contract = q_sub.ir.ancilla_contract

    if hp.compute_exact_reference and not is_symbolic and n <= 8 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_knot_reference(params, hp, method=method))

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update({"method": method, "engine": "pennylane_native", "invariant_type": params.invariant_type})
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
