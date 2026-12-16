"""Native PennyLane synthesis engine for *Discrete-log* (`discrete_log`).

Synthesizes differentiable zero-Toffoli character-overlap interferometers and pure-gate
dyadic / Pohlig–Hellman Fourier phase-lifting circuits natively via PennyLane
``PennyLaneOpSpec`` tapes, enabling exact Parameter-Shift and Adjoint differentiation.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.discrete_log.common import (
    compute_exact_discrete_log_reference,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.qiskit_impl import (
    ALGO_SLUG,
    _extract_fundamental_eigenphase_from_group_ops,
    resolve_auto_discrete_log_method,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
    DiscreteLogHyperparams,
    DiscreteLogParams,
    estimate_discrete_log_complexity_profile,
    resolve_discrete_log_specification,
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


def _append_pure_gate_iqft_pl(ops: list[PennyLaneOpSpec], wires: Sequence[int]) -> None:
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


def compile_pennylane_discrete_log(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Discrete-log* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = DiscreteLogParams.from_dict(config.parameters)
    hp = DiscreteLogHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_discrete_log_specification(
        params.instance,
        problem_type=params.problem_type,
        modulus_n=params.modulus_n,
        base_a=params.base_a,
        target_b=params.target_b,
        group_order_r=params.group_order_r,
        short_exponent_bits=params.short_exponent_bits,
        curve_p=params.curve_p,
        curve_a=params.curve_a,
        curve_b=params.curve_b,
        base_point=params.base_point,
        target_point=params.target_point,
        semigroup_map=params.semigroup_map,
        semigroup_start=params.semigroup_start,
        semigroup_target=params.semigroup_target,
        hidden_slope_s=params.hidden_slope_s,
        trial_exponent=params.trial_exponent,
    )
    method = resolve_auto_discrete_log_method(params, hp, resolved)
    fam = str(resolved["group_family"])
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
        method in ("griffiths_niu_semiclassical_interferometer", "pohlig_hellman_dyadic_lifting")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and not resolved.get("parametric_only", False)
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
        "group_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_discrete_log_complexity_profile(
            resolved, ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s, error_budget=hp.error_budget
        ),
    }
    extra_meta: dict[str, Any] = {}

    if method == "griffiths_niu_semiclassical_interferometer":
        r_ord, s_val, phase_diff = _extract_fundamental_eigenphase_from_group_ops(resolved)
        tot_q = 2
        probe_w, char_w = 0, 1
        ops.append(PennyLaneOpSpec("PauliX", (char_w,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            omega_eff = 2.0 * math.pi * float((s_val % max(1, r_ord)) + 1) / float(max(2, r_ord))
            _append_cphase_pl(ops, probe_w, char_w, omega_eff * th_expr)
            extra_meta["effective_frequency"] = omega_eff
        else:
            _append_cphase_pl(ops, probe_w, char_w, phase_diff)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["group_order_r"] = r_ord
        extra_meta["trial_exponent"] = int(resolved.get("trial_exponent", 0))

    else:
        r_ord, s_val, _ = _extract_fundamental_eigenphase_from_group_ops(resolved)
        tot_q = max(1, int(hp.exponent_qubits or math.ceil(math.log2(max(2, s_val + 1, r_ord)))))
        wires = list(range(tot_q))
        th_scale: Any = (sym_theta if is_symbolic else float(params.evaluation_angle)) if has_angle else 1.0
        for j in range(tot_q):
            ops.append(PennyLaneOpSpec("Hadamard", (wires[j],)))
            ang_j = (2.0 * math.pi * float(s_val * (1 << (tot_q - 1 - j))) / float(1 << tot_q)) * th_scale
            ops.append(PennyLaneOpSpec("RZ", (wires[j],), (ang_j,)))
        _append_pure_gate_iqft_pl(ops, wires)

        rescaling_factor = float(r_ord)
        output_encoding = "direct_integer_bitstring"
        data_qs = tuple(wires)
        anc_contract = AncillaContract()
        extra_meta["group_order_r"] = r_ord
        extra_meta["exponent_qubits"] = tot_q

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_discrete_log_reference(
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
            **extra_meta,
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
