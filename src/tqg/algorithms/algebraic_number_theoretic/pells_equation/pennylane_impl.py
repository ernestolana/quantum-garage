"""Native PennyLane synthesis engine for *Pell's Equation* (`pell_s_equation` / `pells_equation`).

Synthesizes differentiable 2-qubit semiclassical infrastructure phase interferometers and
zero-Toffoli dyadic Richaud–Degert Fourier regulator circuits natively via PennyLane
``PennyLaneOpSpec`` tapes, enabling exact analytical Parameter-Shift differentiation with
respect to evaluation angle $\\theta$ to extract real-quadratic regulator moments!
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
    compute_exact_pells_equation_reference,
    solve_pell_continued_fraction_exact,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_pells_equation_method,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
    PellsEquationHyperparams,
    PellsEquationParams,
    estimate_pells_equation_complexity_profile,
    resolve_pells_equation_specification,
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


def compile_pennylane_pells_equation(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Pell's Equation* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = PellsEquationParams.from_dict(config.parameters)
    hp = PellsEquationHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_pells_equation_specification(
        params.instance,
        problem_type=params.problem_type,
        discriminant_d=params.discriminant_d,
        bit_length_n=params.bit_length_n,
        target_ideal_p=params.target_ideal_p,
        target_ideal_q=params.target_ideal_q,
        target_ideal_step=params.target_ideal_step,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_pells_equation_method(params, hp, resolved)
    fam = str(resolved["discriminant_family"])
    pt = str(resolved["problem_type"])

    native_pl_ok = (
        method in ("semiclassical_infrastructure_interferometer", "compiled_rd_type_regulator_circuit")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and resolved.get("discriminant_d") is not None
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
        if config.compilation.compilation_mode == "resource_only" or resolved.get("discriminant_d") is None:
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

    d_val = int(resolved["discriminant_d"])
    pell_exact = solve_pell_continued_fraction_exact(d_val, solution_modulus=params.solution_modulus)
    r_pell = float(pell_exact["regulator_r"])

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
        "discriminant_family": fam,
        "problem_type": pt,
        "discriminant_d": d_val,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_pells_equation_complexity_profile(
            resolved,
            regulator_hint=r_pell,
            error_budget=hp.error_budget,
        ),
    }
    extra_meta: dict[str, Any] = {}

    if method == "semiclassical_infrastructure_interferometer":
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
        ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        _append_cphase_pl(ops, probe_w, sys_w, r_pell * th_expr)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        output_encoding = "hadamard_overlap"
        rescaling_factor = 1.0
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["regulator_r_encoded"] = r_pell

    else:
        tot_q = max(4, min(8, int(hp.qft_qubits)))
        rd_wires = list(range(tot_q))
        r_scale = float(1 << max(2, int(math.ceil(math.log2(max(2.0, 1.35 * r_pell))))))
        theta_frac = r_pell / r_scale
        for b_idx, w_b in enumerate(rd_wires):
            ops.append(PennyLaneOpSpec("Hadamard", (w_b,)))
            power = 1 << (tot_q - 1 - b_idx)
            ops.append(PennyLaneOpSpec("RZ", (w_b,), (2.0 * math.pi * float(power) * theta_frac,)))
        _append_iqft_pl(ops, rd_wires)

        output_encoding = "compiled_rd_dyadic_phase"
        rescaling_factor = r_scale
        data_qs = tuple(rd_wires)
        anc_contract = AncillaContract()
        extra_meta.update({"rd_phase_qubits": tot_q, "regulator_scale_upper": r_scale})

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_pells_equation_reference(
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
