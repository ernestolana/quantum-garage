"""Native PennyLane synthesis engine for *Unit Group* (`unit_group`).

Synthesizes differentiable 2-qubit Archimedean regulator interferometers, zero-Toffoli
dyadic log-unit & regulator Fourier circuits, and purified $\\mathsf{DQC1}$ regulator traces
natively via PennyLane ``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift
differentiation with respect to evaluation angle $\\theta$ to extract Dirichlet regulator moments!
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.unit_group.common import (
    compute_exact_unit_group_reference,
    evaluate_unit_group_exact,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.qiskit_impl import (
    ALGO_SLUG,
    compute_dyadic_regulator_scale,
    resolve_auto_unit_group_method,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
    UnitGroupHyperparams,
    UnitGroupParams,
    estimate_unit_group_complexity_profile,
    resolve_unit_group_specification,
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
        wa, wb = wires[j], wires[q - 1 - j]
        ops.append(PennyLaneOpSpec("CNOT", (wa, wb)))
        ops.append(PennyLaneOpSpec("CNOT", (wb, wa)))
        ops.append(PennyLaneOpSpec("CNOT", (wa, wb)))


def compile_pennylane_unit_group(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Unit Group* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = UnitGroupParams.from_dict(config.parameters)
    hp = UnitGroupHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_unit_group_specification(
        params.instance,
        problem_type=params.problem_type,
        defining_polynomial=params.defining_polynomial,
        quadratic_radicand_d=params.quadratic_radicand_d,
        field_discriminant=params.field_discriminant,
        bit_length_n=params.bit_length_n,
        field_degree=params.field_degree,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        fundamental_units_coeffs=params.fundamental_units_coeffs,
        torsion_order=params.torsion_order,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_unit_group_method(params, hp, resolved)
    fam = str(resolved["field_family"])
    pt = str(resolved["problem_type"])

    native_pl_ok = (
        method
        in (
            "semiclassical_regulator_interferometer",
            "compiled_dyadic_unit_lattice_circuit",
            "dqc1_regulator_trace_witness",
        )
        and not resolved.get("parametric_only", False)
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

    exact = evaluate_unit_group_exact(resolved)
    reg_r = float(exact["regulator_r"])
    r_rank = int(exact["unit_rank"])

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
        "quadrature": params.quadrature,
        "complexity_profile": estimate_unit_group_complexity_profile(
            resolved,
            regulator_hint=reg_r,
            error_budget=hp.error_budget,
        ),
    }
    extra_meta: dict[str, Any] = {}

    if method == "semiclassical_regulator_interferometer":
        th_expr: Any = (
            sym_theta
            if is_symbolic
            else (
                float(params.evaluation_angle)
                if params.evaluation_angle is not None
                else float(resolved.get("trial_wavevector", 0.5))
            )
        )
        tot_q = 2
        probe_w, sys_w = 0, 1
        ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        _append_cphase_pl(ops, probe_w, sys_w, reg_r * th_expr)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "qft_readout" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "qft_readout" else ())

    elif method == "compiled_dyadic_unit_lattice_circuit":
        q_dy = max(3, min(8, int(hp.dyadic_phase_qubits)))
        q_dim = 1 << q_dy
        lam_sc = compute_dyadic_regulator_scale(reg_r)
        dyadic_k = int(round((reg_r / lam_sc) * float(q_dim))) % q_dim
        tot_q = 1 + q_dy
        flag_w = 0
        ph_wires = list(range(1, tot_q))
        if r_rank == 0:
            ops.append(PennyLaneOpSpec("PauliX", (flag_w,)))
        else:
            for b_i, w_q in enumerate(ph_wires):
                ops.append(PennyLaneOpSpec("Hadamard", (w_q,)))
                power_wt = float(1 << (q_dy - 1 - b_i))
                phi_b = 2.0 * math.pi * (reg_r / lam_sc) * power_wt
                ops.append(PennyLaneOpSpec("RZ", (w_q,), (phi_b,)))
            _append_iqft_pl(ops, ph_wires)
        rescaling_factor = lam_sc
        output_encoding = "compiled_dyadic_regulator_phase"
        data_qs = tuple(range(tot_q))
        anc_contract = AncillaContract()
        extra_meta.update(
            {
                "dyadic_phase_qubits": q_dy,
                "regulator_scale_upper": lam_sc,
                "dyadic_bin_hint": dyadic_k,
            }
        )

    else:
        m_mix = max(1, min(4, int(hp.dqc1_mixed_qubits)))
        lam_sc = compute_dyadic_regulator_scale(reg_r)
        theta_dqc1 = 0.5 * math.pi * min(1.0, max(0.0, reg_r / lam_sc))
        tot_q = 1 + 2 * m_mix
        probe_w = 0
        sys_wires = list(range(1, 1 + m_mix))
        env_wires = list(range(1 + m_mix, tot_q))
        for sw, ew in zip(sys_wires, env_wires):
            ops.append(PennyLaneOpSpec("Hadamard", (sw,)))
            ops.append(PennyLaneOpSpec("CNOT", (sw, ew)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        _append_cphase_pl(ops, probe_w, sys_wires[0], theta_dqc1)
        ops.append(PennyLaneOpSpec("PauliX", (sys_wires[0],)))
        _append_cphase_pl(ops, probe_w, sys_wires[0], -theta_dqc1)
        ops.append(PennyLaneOpSpec("PauliX", (sys_wires[0],)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        rescaling_factor = lam_sc
        output_encoding = "dqc1_regulator_trace"
        data_qs = (0,) if params.register_mode == "qft_readout" else tuple(range(tot_q))
        anc_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "qft_readout" else ()
        )
        extra_meta.update({"dqc1_regulator_scale": lam_sc, "dqc1_mixed_qubits": m_mix})

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_unit_group_reference(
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
