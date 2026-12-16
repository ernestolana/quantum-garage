"""Native PennyLane synthesis engine for *Linear Systems* (`linear_systems`).

Synthesizes differentiable 2-qubit spectral-action interferometers
(``semiclassical_spectral_interferometer``) and $(1 + q)$-qubit Walsh–Hadamard propagators
(``circulant_walsh_qft_diagonal_solver``) natively via PennyLane ``PennyLaneOpSpec`` tapes,
enabling exact analytic Parameter-Shift and Adjoint differentiation (`tqg.value_and_grad`)
with respect to evaluation angle $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.linear_systems.common import (
    compute_exact_linear_systems_reference,
    evaluate_linear_system_exact,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_linear_systems_method,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
    LinearSystemsHyperparams,
    LinearSystemsParams,
    estimate_linear_systems_complexity_profile,
    resolve_linear_systems_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_linear_systems(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Linear Systems* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = LinearSystemsParams.from_dict(config.parameters)
    hp = LinearSystemsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_linear_systems_specification(
        params.instance,
        problem_type=params.problem_type,
        matrix_function=params.matrix_function,
        matrix_a=params.matrix_a,
        rhs_b=params.rhs_b,
        probe_c=params.probe_c,
        observable=params.observable,
        walsh_c0=params.walsh_c0,
        walsh_x_weights=params.walsh_x_weights,
        circulant_first_row=params.circulant_first_row,
        tikhonov_mu=params.tikhonov_mu,
        resolvent_shift_z=params.resolvent_shift_z,
        singular_value_cutoff=params.singular_value_cutoff,
        spai_max_nnz_per_row=params.spai_max_nnz_per_row,
    )
    method = resolve_auto_linear_systems_method(params, hp, resolved)
    fam = str(resolved["matrix_family"])
    pt = str(resolved["problem_type"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    has_angle = is_symbolic or (params.evaluation_angle is not None)

    native_pl_ok = (
        resolved.get("matrix_a") is not None
        and (
            method == "semiclassical_spectral_interferometer"
            or (method == "circulant_walsh_qft_diagonal_solver" and has_angle and "walsh_x_weights" in resolved)
        )
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
    )

    if not native_pl_ok:
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters=config.hyperparameters,
                compilation=config.compilation,
            )
        )
        if config.compilation.compilation_mode == "resource_only":
            return CompiledSubroutine(
                name=config.name,
                algorithm_slug=ALGO_SLUG,
                source_language="pennylane",
                ir=q_sub.ir,
                language_config=config.language,
                compilation_config=config.compilation,
                diagnostics={**q_sub.diagnostics, "engine": "pennylane_native"},
            )
        specs = ir_to_pennylane_specs(q_sub.ir)
        ir_pl = pennylane_to_ir(
            specs,
            num_qubits=q_sub.num_qubits,
            name=config.name,
            global_phase=q_sub.ir.global_phase,
            ancilla_contract=q_sub.ir.ancilla_contract,
        )
        ir_pl.data_qubits = q_sub.ir.data_qubits
        ir_pl.metadata.update({**q_sub.ir.metadata, "engine": "pennylane_native"})
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="pennylane",
            ir=ir_pl,
            native_artifact=specs,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={**q_sub.diagnostics, "engine": "pennylane_native"},
        )

    ops: list[PennyLaneOpSpec] = []
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "matrix_family": fam,
        "problem_type": pt,
        "matrix_function": resolved["matrix_function"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_linear_systems_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}

    if method == "semiclassical_spectral_interferometer":
        exact_info = evaluate_linear_system_exact(resolved)
        tot_q = 2
        probe_w, sys_w = 0, 1
        if has_angle:
            omega = float(exact_info["quadratic_form_real"])
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
            ops.append(PennyLaneOpSpec("RZ", (sys_w,), (-omega * th_expr,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
            if params.quadrature == "imag":
                ops.append(PennyLaneOpSpec("RZ", (probe_w,), (-0.5 * math.pi,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            rescaling_factor = 1.0
            extra_meta["phase_scale"] = omega
        else:
            if pt == "bilinear_overlap":
                target_v = (
                    float(exact_info["bilinear_overlap_real"])
                    if params.quadrature == "real"
                    else float(exact_info["bilinear_overlap_imag"])
                )
            elif pt == "solution_norm_witness":
                target_v = float(exact_info["solution_norm"])
            elif pt == "dqc1_resolvent_trace":
                target_v = float(exact_info["normalized_trace_real"])
            else:
                target_v = float(exact_info["observable_expectation"])
            scale_s = max(1.0, 1.25 * abs(target_v))
            theta_r = math.acos(max(-1.0, min(1.0, target_v / scale_s)))
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
            ops.append(PennyLaneOpSpec("RZ", (sys_w,), (-theta_r,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            rescaling_factor = scale_s
            extra_meta["phase_scale"] = float(exact_info["quadratic_form_real"])

        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())

    else:
        xw = [float(v) for v in resolved["walsh_x_weights"]]
        c0_v = float(resolved["walsh_c0"])
        q_w = len(xw)
        tot_q = 1 + q_w
        probe_w = 0
        v_wires = list(range(1, tot_q))
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        b_vec = np.asarray(resolved["rhs_b"], dtype=np.complex128)
        nz_b = np.flatnonzero(np.abs(b_vec) > 1e-12)
        if len(nz_b) == 1:
            b_idx = int(nz_b[0])
            for j_b in range(q_w):
                if (b_idx >> (q_w - 1 - j_b)) & 1:
                    ops.append(PennyLaneOpSpec("PauliX", (v_wires[j_b],)))

        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        ops.append(PennyLaneOpSpec("RZ", (probe_w,), (-c0_v * th_expr,)))
        for w_q in v_wires:
            ops.append(PennyLaneOpSpec("Hadamard", (w_q,)))
        for j_b in range(q_w):
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, v_wires[j_b])))
            ops.append(PennyLaneOpSpec("RZ", (v_wires[j_b],), (-xw[j_b] * th_expr,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, v_wires[j_b])))
        for w_q in v_wires:
            ops.append(PennyLaneOpSpec("Hadamard", (w_q,)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("RZ", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        use_probe_only_w = (params.register_mode == "dqc1_probe") and not is_symbolic
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if use_probe_only_w else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(v_wires) if use_probe_only_w else ())
        extra_meta["walsh_qubits_q"] = q_w

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_linear_systems_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_metadata=extra_meta,
            )
        )
    else:
        diagnostics.update(
            {
                "rescaling_factor": float(rescaling_factor),
                "output_encoding": output_encoding,
                "phase_factor_real": 1.0,
                "phase_factor_imag": 0.0,
                **extra_meta,
            }
        )

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        name=config.name,
        global_phase=0.0,
        ancilla_contract=anc_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update(
        {
            "method": method,
            "engine": "pennylane_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        }
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="pennylane",
        ir=ir,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
