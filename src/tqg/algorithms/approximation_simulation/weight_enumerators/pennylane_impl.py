"""Native PennyLane synthesis engine for *Weight Enumerators* (`weight_enumerators`).

Synthesizes differentiable Knill–Laflamme Pauli-rotation networks and control-free
Clifford-bias QWGT interferometers via PennyLane ``PennyLaneOpSpec`` tapes, enabling
exact analytic Parameter-Shift differentiation (``compute_observable_gradients``) with
respect to evaluation angle $\\theta$ to extract codeword Hamming-weight moments!
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.weight_enumerators.common import (
    compute_exact_weight_enumerator_reference,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_weight_enumerator_method,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
    WeightEnumeratorHyperparams,
    WeightEnumeratorParams,
    estimate_weight_enumerator_complexity_profile,
    resolve_weight_enumerator_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir
from tqg.qec import _gf2_rref


def compile_pennylane_weight_enumerators(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Weight Enumerators* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = WeightEnumeratorParams.from_dict(config.parameters)
    hp = WeightEnumeratorHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_weight_enumerator_specification(
        params.code,
        enumerator_type=params.enumerator_type,
        parity_matrix_a=params.parity_matrix_a,
        generator_matrix_g=params.generator_matrix_g,
        quadratic_matrix_b=params.quadratic_matrix_b,
        graph=params.graph,
        stabilizers=params.stabilizers,
        field_q=params.field_q,
        extension_k=params.extension_k,
        index_n=params.index_n,
    )
    method = resolve_auto_weight_enumerator_method(params, hp, resolved)
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    xc, yc = complex(params.x_var), complex(params.y_var)

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "code_label": resolved["label"],
        "code_family": fam,
        "enumerator_type": et,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_weight_enumerator_complexity_profile(resolved, xc, yc, hp.error_budget),
    }
    extra_phase = 1.0 + 0.0j

    if method == "qwgt_control_free_clifford":
        g_mat = np.asarray(resolved["generator_matrix_g"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_g, piv_cols = _gf2_rref(g_mat)
        k_dim = len(piv_cols)
        rref_g = rref_g[:k_dim]
        b_mat = resolved.get("quadratic_matrix_b")

        tot_q = 1 + n_c
        probe_w = 0
        sys_w = list(range(1, 1 + n_c))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        # Controlled-H decomposed into RY(pi/4) - CNOT - RY(-pi/4) for pure Parameter-Shift compatibility!
        for pc in piv_cols:
            qw = sys_w[pc]
            ops.append(PennyLaneOpSpec("RY", (qw,), (0.25 * math.pi,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
            ops.append(PennyLaneOpSpec("RY", (qw,), (-0.25 * math.pi,)))
            # Note: RY(pi/4) X RY(-pi/4) = [[cos(pi/4), sin(pi/4)], [sin(pi/4), -cos(pi/4)]] == H!
            # Wait: check sign: RY(a) = [[cos(a/2), -sin(a/2)], [sin(a/2), cos(a/2)]].
            # On probe=0: RY(-pi/4) @ RY(pi/4) = I!
            # On probe=1: RY(-pi/4) @ X @ RY(pi/4) = [[c, s], [-s, c]] [[0, 1], [1, 0]] [[c, -s], [s, c]]
            # = [[s, c], [c, -s]] [[c, -s], [s, c]] = [[2sc, c^2-s^2], [c^2-s^2, -2sc]]; for a=pi/4, 2sc = sin(pi/4) = 1/sqrt(2), c^2-s^2 = cos(pi/4) = 1/sqrt(2) -> H!!
            # Wait: circuit order `RY(pi/4)` THEN `CNOT` THEN `RY(-pi/4)` applies matrix `RY(-pi/4) @ X @ RY(pi/4)` == EXACT HADAMARD H!!

        for r_idx, pc in enumerate(piv_cols):
            for col in range(n_c):
                if col != pc and rref_g[r_idx, col]:
                    ops.append(PennyLaneOpSpec("CNOT", (sys_w[pc], sys_w[col])))

        if b_mat is not None:
            b_arr = np.asarray(b_mat, dtype=int) % 2
            for i in range(n_c):
                if b_arr[i, i] % 2 == 1:
                    ops.append(PennyLaneOpSpec("PauliZ", (sys_w[i],)))
                for j in range(i + 1, n_c):
                    if (b_arr[i, j] + b_arr[j, i]) % 2 == 1:
                        ops.append(PennyLaneOpSpec("CZ", (sys_w[i], sys_w[j])))

        if is_symbolic:
            half_th = 0.5 * sym_theta
            for qw in sys_w:
                ops.append(PennyLaneOpSpec("RY", (qw,), (-half_th,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
                ops.append(PennyLaneOpSpec("RY", (qw,), (half_th,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
            norm_xy = 1.0
        else:
            norm_xy = math.sqrt(max(1e-30, abs(xc) ** 2 + abs(yc) ** 2))
            phi_y = cmath.phase(yc) if abs(yc) > 1e-15 else 0.0
            phi_x = cmath.phase(xc) if abs(xc) > 1e-15 else 0.0
            theta_b = 2.0 * math.atan2(abs(xc), abs(yc))
            if abs(n_c * phi_y) > 1e-15:
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (n_c * phi_y,)))
            if abs(phi_x - phi_y) > 1e-15:
                for qw in sys_w:
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (phi_x - phi_y,)))
            if abs(theta_b) > 1e-15:
                for qw in sys_w:
                    ops.append(PennyLaneOpSpec("CRY", (probe_w, qw), (-theta_b,)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = float((2.0 ** (0.5 * k_dim)) * (norm_xy**n_c))
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())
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
        rescaling_factor = float(q_sub.diagnostics.get("rescaling_factor", 1.0))
        output_encoding = str(q_sub.diagnostics.get("output_encoding", "hadamard_overlap"))
        extra_phase = complex(
            float(q_sub.diagnostics.get("phase_factor_real", 1.0)),
            float(q_sub.diagnostics.get("phase_factor_imag", 0.0)),
        )

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_weight_enumerator_reference(
                params,
                hp,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_phase=extra_phase,
            )
        )
    else:
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update({"method": method, "engine": "pennylane_native", "enumerator_type": et, "output_encoding": output_encoding})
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
