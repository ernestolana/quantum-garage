"""Native PennyLane synthesis engine for *Algebraically Structured Lattice Problems*
(`algebraically_structured_lattice_problems` / `structured_lattices`).

Synthesizes differentiable 2-qubit log-unit interferometers, zero-Toffoli `{H, RZ, CNOT}`
dyadic log-unit Fourier circuits, and $\\mathsf{DQC1}$ ideal-lattice trace witnesses natively
via PennyLane ``PennyLaneOpSpec`` tapes with exact analytic Parameter-Shift differentiation.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.structured_lattices.common import (
    compute_dyadic_lattice_scale,
    compute_exact_structured_lattices_reference,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_structured_lattices_method,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.spec import (
    StructuredLatticesHyperparams,
    StructuredLatticesParams,
    estimate_structured_lattices_complexity_profile,
    resolve_structured_lattices_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit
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


def compile_pennylane_structured_lattices(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Algebraically Structured Lattice Problems* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = StructuredLatticesParams.from_dict(config.parameters)
    hp = StructuredLatticesHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_structured_lattices_specification(
        params.instance,
        problem_type=params.problem_type,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        defining_polynomial=params.defining_polynomial,
        degree_n=params.degree_n,
        module_rank_k=params.module_rank_k,
        field_discriminant=params.field_discriminant,
        ideal_norm=params.ideal_norm,
        short_generator_coeffs=params.short_generator_coeffs,
        unit_scramble_exponents=params.unit_scramble_exponents,
    )
    method = resolve_auto_structured_lattices_method(params, hp, resolved)
    fam = str(resolved["lattice_family"])
    pt = str(resolved["problem_type"])

    native_pl_ok = (
        method
        in (
            "semiclassical_log_unit_interferometer",
            "compiled_dyadic_log_unit_circuit",
            "dqc1_ideal_theta_trace_witness",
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
        raw_pl = pennylane_to_ir(specs, num_qubits=q_sub.num_qubits, name=config.name)
        ir_pl = QuantumIRCircuit(
            num_qubits=raw_pl.num_qubits,
            instructions=raw_pl.instructions,
            global_phase=raw_pl.global_phase,
            data_qubits=q_sub.ir.data_qubits,
            ancilla_contract=q_sub.ir.ancilla_contract,
            name=config.name,
            metadata={**q_sub.ir.metadata, "engine": "pennylane_native"},
        )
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

    ref = compute_exact_structured_lattices_reference(params, hp, resolved)
    exact = ref["exact_invariants"]
    q_p = max(2, min(4, int(hp.qft_precision_qubits)))
    phase_scale = compute_dyadic_lattice_scale(ref, qft_qubits=q_p)
    frac_phase = float(ref["normalized_log_coset_phase"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "lattice_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "degree_n": int(resolved["degree_n"]),
        "module_rank_k": int(resolved["module_rank_k"]),
        "lattice_dimension": int(resolved["lattice_dimension"]),
        "unit_rank_r": int(resolved["unit_rank_r"]),
        "normalized_log_coset_phase": frac_phase,
        "phase_scale": phase_scale,
        "dyadic_target_bin": int(ref["dyadic_target_bin"]),
        "complexity_profile": estimate_structured_lattices_complexity_profile(
            resolved,
            error_budget=hp.error_budget,
            preprocessing_tradeoff=params.preprocessing_tradeoff,
            twist_parameter=params.twist_parameter,
        ),
        "exact_reference": ref,
    }
    for k_ex in (
        "covolume",
        "lambda1_exact",
        "recovered_short_vector_norm",
        "approximation_factor_achieved",
        "hidden_generator_recovered",
        "decoded_unit_exponents",
        "stickelberger_verified",
        "ostrowski_product_formula_verified",
        "module_steinitz_covolume_verified",
    ):
        if k_ex in exact:
            diagnostics[k_ex] = exact[k_ex]

    ops: list[PennyLaneOpSpec] = []
    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()

    if method == "semiclassical_log_unit_interferometer":
        n_total = 2
        angle_expr: Any = (
            sym_theta * phase_scale
            if is_symbolic
            else float(params.evaluation_angle if params.evaluation_angle is not None else 1.0) * phase_scale
        )
        ops.append(PennyLaneOpSpec("Hadamard", (0,)))
        ops.append(PennyLaneOpSpec("CNOT", (0, 1)))
        ops.append(PennyLaneOpSpec("RZ", (0,), (angle_expr,)))
        ops.append(PennyLaneOpSpec("CNOT", (0, 1)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (0,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (0,)))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(ancilla_qubits=(1,))
        output_encoding = "interferometer_z0"
        diagnostics.update(
            {
                "zero_toffoli": True,
                "clean_ancilla_zero_probability": 1.0,
                "interferometer_expectation_z0": ref["interferometer_expectation_z0"],
                "interferometer_analytic_grad": ref["interferometer_analytic_grad"],
            }
        )

    elif method == "compiled_dyadic_log_unit_circuit":
        n_total = q_p
        for idx in range(q_p):
            ops.append(PennyLaneOpSpec("Hadamard", (idx,)))
        for idx in range(q_p):
            bit_weight = float(1 << (q_p - 1 - idx))
            ops.append(PennyLaneOpSpec("RZ", (idx,), (phase_scale * bit_weight,)))
        _append_iqft_pl(ops, list(range(q_p)))
        data_qubits = tuple(range(q_p))
        output_encoding = "dyadic_qft_distribution"
        diagnostics.update({"zero_toffoli": True, "qft_qubits": q_p})

    else:
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, int(resolved["lattice_dimension"])))))))
        n_total = 1 + 2 * m_work
        ctrl = 0
        sys_ws = list(range(1, 1 + m_work))
        pur_ws = list(range(1 + m_work, n_total))
        for sw, pw in zip(sys_ws, pur_ws):
            ops.append(PennyLaneOpSpec("Hadamard", (sw,)))
            ops.append(PennyLaneOpSpec("CNOT", (sw, pw)))
        ops.append(PennyLaneOpSpec("Hadamard", (ctrl,)))
        for idx, sw in enumerate(sys_ws):
            bit_weight = float(1 << (m_work - 1 - idx))
            _append_cphase_pl(ops, ctrl, sw, phase_scale * bit_weight)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (ctrl,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (ctrl,)))

        dim_w = 1 << m_work
        diag_phases = np.array([np.exp(1j * phase_scale * x) for x in range(dim_w)], dtype=np.complex128)
        norm_trace = complex(np.mean(diag_phases))
        exp_val = float(np.imag(norm_trace) if params.quadrature == "imag" else np.real(norm_trace))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, n_total)))
        output_encoding = "dqc1_trace_z0"
        diagnostics.update(
            {
                "zero_toffoli": True,
                "dqc1_normalized_trace_real": float(np.real(norm_trace)),
                "dqc1_normalized_trace_imag": float(np.imag(norm_trace)),
                "dqc1_expectation_z0": exp_val,
            }
        )

    raw_ir = pennylane_to_ir(ops, num_qubits=n_total, name=config.name)
    ir = QuantumIRCircuit(
        num_qubits=raw_ir.num_qubits,
        instructions=raw_ir.instructions,
        global_phase=raw_ir.global_phase,
        data_qubits=data_qubits,
        ancilla_contract=ancilla_contract,
        name=config.name,
        metadata={
            "method": method,
            "engine": "pennylane_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        },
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
