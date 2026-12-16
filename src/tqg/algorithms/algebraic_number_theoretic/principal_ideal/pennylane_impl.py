"""Native PennyLane synthesis engine for *Principal Ideal* (`principal_ideal`).

Synthesizes differentiable 2-qubit Archimedean log-generator phase interferometers and
zero-Toffoli principality-flagged dyadic log-generator Fourier circuits natively via
PennyLane ``PennyLaneOpSpec`` tapes, enabling exact analytical Parameter-Shift
differentiation with respect to evaluation angle $\\theta$ to extract log-generator moments!
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import (
    compute_exact_principal_ideal_reference,
    evaluate_principal_ideal_exact,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.qiskit_impl import (
    ALGO_SLUG,
    compute_dyadic_log_scale,
    resolve_auto_principal_ideal_method,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
    PrincipalIdealHyperparams,
    PrincipalIdealParams,
    estimate_principal_ideal_complexity_profile,
    resolve_principal_ideal_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_cphase_pl(ops: list[PennyLaneOpSpec], ctrl_w: int, targ_w: int, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    ops.append(PennyLaneOpSpec("RZ", (ctrl_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (-half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))


def _append_iqft_pl(ops: list[PennyLaneOpSpec], wires: Sequence[int]) -> None:
    q = len(wires)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_pl(ops, wires[m_prev], wires[j], phi)
        ops.append(PennyLaneOpSpec("Hadamard", (wires[j],)))
    for j in range(q // 2):
        w_a, w_b = wires[j], wires[q - 1 - j]
        ops.append(PennyLaneOpSpec("CNOT", (w_a, w_b)))
        ops.append(PennyLaneOpSpec("CNOT", (w_b, w_a)))
        ops.append(PennyLaneOpSpec("CNOT", (w_a, w_b)))


def compile_pennylane_principal_ideal(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Principal Ideal* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = PrincipalIdealParams.from_dict(config.parameters)
    hp = PrincipalIdealHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_principal_ideal_specification(
        params.instance,
        problem_type=params.problem_type,
        discriminant_d=params.discriminant_d,
        bit_length_n=params.bit_length_n,
        ideal_p=params.ideal_p,
        ideal_q=params.ideal_q,
        generator_u=params.generator_u,
        generator_v=params.generator_v,
        target_ideal_step=params.target_ideal_step,
        field_degree=params.field_degree,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        target_valuation_vector=params.target_valuation_vector,
        short_generator_coeffs=params.short_generator_coeffs,
        unit_exponents=params.unit_exponents,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_principal_ideal_method(params, hp, resolved)
    fam = str(resolved["field_family"])
    pt = str(resolved["problem_type"])

    can_circuit_exact = (
        (resolved.get("discriminant_d") is not None and abs(int(resolved["discriminant_d"])) <= 10**11)
        or ("s_unit_relation_matrix" in resolved)
        or ("short_generator_coeffs" in resolved)
    )

    native_pl_ok = (
        method in ("semiclassical_pip_phase_interferometer", "compiled_dyadic_generator_circuit")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and can_circuit_exact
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
        if config.compilation.compilation_mode == "resource_only" or not can_circuit_exact:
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

    exact_info = evaluate_principal_ideal_exact(resolved)
    is_princ = bool(exact_info["is_principal"])
    log_alpha = float(exact_info["canonical_log_alpha"]) if (is_princ and exact_info.get("canonical_log_alpha") is not None) else 0.0
    reg_hint = exact_info.get("regulator_r") or exact_info.get("unit_regulator")

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    ops: list[PennyLaneOpSpec] = []
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "field_family": fam,
        "problem_type": pt,
        "field_degree": resolved["field_degree"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_principal_ideal_complexity_profile(
            resolved,
            regulator_hint=float(reg_hint) if reg_hint is not None else None,
            error_budget=hp.error_budget,
        ),
    }
    if resolved.get("discriminant_d") is not None:
        diagnostics["discriminant_d"] = int(resolved["discriminant_d"])
    extra_meta: dict[str, Any] = {}

    if method == "semiclassical_pip_phase_interferometer":
        tot_q = 2
        probe_w, sys_w = 0, 1
        th_expr = (
            sym_theta
            if is_symbolic
            else (
                float(params.evaluation_angle)
                if params.evaluation_angle is not None
                else float(resolved.get("trial_wavevector", 1.0))
            )
        )
        enc_log = log_alpha if is_princ else 0.0
        ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        _append_cphase_pl(ops, probe_w, sys_w, enc_log * th_expr)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        output_encoding = "hadamard_overlap"
        rescaling_factor = 1.0
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["log_alpha_encoded"] = enc_log
        extra_meta["principal_flag_encoded"] = bool(is_princ)

    else:
        q_dy = max(4, min(7, int(hp.dyadic_phase_qubits)))
        tot_q = 1 + q_dy
        flag_w = 0
        dy_wires = list(range(1, tot_q))
        lam_scale = compute_dyadic_log_scale(log_alpha)
        theta_frac = (log_alpha / lam_scale) if is_princ else 0.0

        if not is_princ:
            ops.append(PennyLaneOpSpec("PauliX", (flag_w,)))
        for b_idx, w_b in enumerate(dy_wires):
            ops.append(PennyLaneOpSpec("Hadamard", (w_b,)))
            power = 1 << (q_dy - 1 - b_idx)
            ops.append(PennyLaneOpSpec("RZ", (w_b,), (2.0 * math.pi * float(power) * theta_frac,)))
        _append_iqft_pl(ops, dy_wires)

        output_encoding = "compiled_dyadic_pip_phase"
        rescaling_factor = lam_scale
        data_qs = tuple(range(tot_q))
        anc_contract = AncillaContract()
        extra_meta.update({"dyadic_phase_qubits": q_dy, "log_scale_upper": lam_scale})

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_principal_ideal_reference(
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
