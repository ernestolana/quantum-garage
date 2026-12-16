"""Native PennyLane synthesis engine for *Solving Nonlinear Differential Equations*
(`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`).

Synthesizes differentiable nonlinear phase/observable interferometers and Pauli-decomposed
Vlasov–Poisson Hermite plasma propagators natively via PennyLane ``PennyLaneOpSpec`` tapes,
enabling exact analytic Parameter-Shift differentiation with respect to evaluation angle $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.linalg
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.common import (
    build_vlasov_hermite_operators,
    compute_exact_nonlinear_differential_reference,
    evaluate_nonlinear_ode_exact,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_nonlinear_differential_method,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
    NonlinearDifferentialEquationsHyperparams,
    NonlinearDifferentialEquationsParams,
    estimate_nonlinear_differential_complexity_profile,
    resolve_nonlinear_differential_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_cphase_pl(ops: list[PennyLaneOpSpec], ctrl_w: int, targ_w: int, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    ops.append(PennyLaneOpSpec("RZ", (ctrl_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (-half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))


def compile_pennylane_nonlinear_differential_equations(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Solving Nonlinear Differential Equations* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = NonlinearDifferentialEquationsParams.from_dict(config.parameters)
    hp = NonlinearDifferentialEquationsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_nonlinear_differential_specification(
        params.instance,
        problem_type=params.problem_type,
        linear_f1=params.linear_f1,
        quadratic_f2=params.quadratic_f2,
        driving_f0=params.driving_f0,
        initial_u0=params.initial_u0,
        probe_c=params.probe_c,
        evolution_time=params.evolution_time,
        observable=params.observable,
        nlse_h0=params.nlse_h0,
        nlse_coupling_g=params.nlse_coupling_g,
        vlasov_wavevector_k=params.vlasov_wavevector_k,
        vlasov_plasma_freq_wp=params.vlasov_plasma_freq_wp,
        vlasov_hermite_modes=params.vlasov_hermite_modes,
        bs_volatility_sigma=params.bs_volatility_sigma,
        bs_risk_free_rate_r=params.bs_risk_free_rate_r,
        bs_grid_dx=params.bs_grid_dx,
    )
    method = resolve_auto_nonlinear_differential_method(params, hp, resolved)
    fam = str(resolved["nonlinear_family"])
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
        not resolved.get("analytical_parametric")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and (
            method == "semiclassical_nonlinear_interferometer"
            or (method == "engel_vlasov_hermite_hamiltonian" and has_angle)
        )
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
        "nonlinear_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_nonlinear_differential_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}
    omega_scale = float(resolved["spectral_norm_f1"]) if float(resolved["spectral_norm_f1"]) > 1e-12 else 1.0

    if method == "semiclassical_nonlinear_interferometer":
        tot_q = 2
        probe_w, sys_w = 0, 1
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            _append_cphase_pl(ops, probe_w, sys_w, omega_scale * th_expr)
            if params.quadrature == "imag":
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            rescaling_factor = 1.0
        else:
            info_ex = evaluate_nonlinear_ode_exact(resolved)
            if pt == "solution_bilinear_overlap":
                val_t = info_ex["exact_bilinear_overlap_imag"] if params.quadrature == "imag" else info_ex["exact_bilinear_overlap_real"]
            elif pt == "dqc1_carleman_propagator_trace":
                val_t = info_ex.get("exact_normalized_trace_imag" if params.quadrature == "imag" else "exact_normalized_trace_real", 0.0)
            else:
                val_t = info_ex["exact_value_real"]
            r_scale = max(1.0, 1.25 * abs(float(val_t)))
            theta_enc = math.acos(max(-1.0, min(1.0, float(val_t) / r_scale)))
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            _append_cphase_pl(ops, probe_w, sys_w, theta_enc)
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            rescaling_factor = r_scale

        output_encoding = "hadamard_overlap"
        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())
        extra_meta["phase_scale"] = omega_scale

    else:
        n_dim = int(resolved["dimension_n"])
        q_sys = int(resolved["qubit_count_q"])
        d_pad = 1 << q_sys
        vl = build_vlasov_hermite_operators(
            k_wavevector=float(resolved.get("vlasov_wavevector_k", 1.0)),
            plasma_freq_wp=float(resolved.get("vlasov_plasma_freq_wp", 1.2)),
            num_hermite_modes=n_dim,
        )
        h_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        h_pad[:n_dim, :n_dim] = vl["h_vlasov"]
        ham_p = PauliHamiltonian.from_matrix(h_pad)
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        tot_q = 1 + q_sys
        probe_w = 0
        v_ws = list(range(1, tot_q))
        ops.append(PennyLaneOpSpec("PauliX", (v_ws[-1],)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        for term in ham_p.terms:
            c_val = float(np.real(term.coeff))
            if abs(c_val) <= 1e-14:
                continue
            active = [(v_ws[idx_q], ch) for idx_q, ch in term.paulis]
            if not active:
                ops.append(PennyLaneOpSpec("RZ", (probe_w,), (-c_val * th_expr,)))
                continue
            for qw, ch in active:
                if ch == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif ch == "Y":
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (-0.5 * math.pi,)))
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
            targ_w = active[-1][0]
            for qw, _ in active[:-1]:
                ops.append(PennyLaneOpSpec("CNOT", (qw, targ_w)))
            ops.append(PennyLaneOpSpec("RZ", (targ_w,), (c_val * th_expr,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, targ_w)))
            ops.append(PennyLaneOpSpec("RZ", (targ_w,), (-c_val * th_expr,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, targ_w)))
            for qw, _ in reversed(active[:-1]):
                ops.append(PennyLaneOpSpec("CNOT", (qw, targ_w)))
            for qw, ch in active:
                if ch == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif ch == "Y":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (0.5 * math.pi,)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        data_qs = (0,) if use_probe_only else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if use_probe_only else ())
        if not is_symbolic and params.evaluation_angle is not None:
            psi_init = np.zeros(d_pad, dtype=np.complex128)
            psi_init[1] = 1.0
            ov_ang = complex(np.vdot(psi_init, scipy.linalg.expm(-1j * float(params.evaluation_angle) * h_pad) @ psi_init))
            diagnostics["exact_angle_overlap_real"] = float(ov_ang.real)
            diagnostics["exact_angle_overlap_imag"] = float(ov_ang.imag)

    ir_pl = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        name=config.name,
        ancilla_contract=anc_contract,
    )
    ir_pl.data_qubits = data_qs
    ir_pl.metadata.update(
        {
            "algorithm": ALGO_SLUG,
            "method": method,
            "engine": "pennylane_native",
            "output_encoding": output_encoding,
            "rescaling_factor": rescaling_factor,
            **extra_meta,
        }
    )

    eval_ang_float = (
        float(params.evaluation_angle)
        if (params.evaluation_angle is not None and not is_symbolic)
        else None
    )
    ref_diag = compute_exact_nonlinear_differential_reference(
        resolved,
        quadrature=params.quadrature,
        output_encoding=output_encoding,
        evaluation_angle=eval_ang_float if method == "semiclassical_nonlinear_interferometer" else None,
        phase_scale=omega_scale,
    )
    if method == "engel_vlasov_hermite_hamiltonian" and eval_ang_float is not None and not is_symbolic:
        ref_diag["exact_value_real"] = float(
            diagnostics["exact_angle_overlap_imag" if params.quadrature == "imag" else "exact_angle_overlap_real"]
        )
        ref_diag["exact_value_imag"] = ref_diag["exact_value_real"] if params.quadrature == "imag" else 0.0

    diagnostics.update(
        {
            "output_encoding": output_encoding,
            "rescaling_factor": rescaling_factor,
            **ref_diag,
        }
    )

    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="pennylane",
        ir=ir_pl,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
