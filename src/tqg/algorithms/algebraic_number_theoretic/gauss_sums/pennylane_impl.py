"""Native PennyLane synthesis engine for *Gauss Sums* (`gauss_sums`).

Synthesizes differentiable 2-qubit Gauss-phase interferometers, zero-Toffoli dyadic
Gauss-phase Fourier circuits, and purified $\\mathsf{DQC1}$ Gauss trace witnesses natively
via PennyLane ``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift and Adjoint
differentiation with respect to evaluation angle $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.gauss_sums.common import (
    compute_exact_gauss_sums_reference,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.qiskit_impl import (
    ALGO_SLUG,
    compute_dyadic_gauss_scale,
    resolve_auto_gauss_sums_method,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
    GaussSumsHyperparams,
    GaussSumsParams,
    estimate_gauss_sums_complexity_profile,
    resolve_gauss_sums_specification,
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


def compile_pennylane_gauss_sums(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Gauss Sums* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = GaussSumsParams.from_dict(config.parameters)
    hp = GaussSumsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_gauss_sums_specification(
        params.instance,
        problem_type=params.problem_type,
        field_p=params.field_p,
        extension_r=params.extension_r,
        irreducible_poly=params.irreducible_poly,
        ring_modulus_n=params.ring_modulus_n,
        bit_length_n=params.bit_length_n,
        primitive_root=params.primitive_root,
        multiplicative_index_k=params.multiplicative_index_k,
        unit_character_exponents=params.unit_character_exponents,
        additive_shift_a=params.additive_shift_a,
        dlp_target_b=params.dlp_target_b,
        cyclic_index_n=params.cyclic_index_n,
        potts_inverse_temp=params.potts_inverse_temp,
        factorial_n=params.factorial_n,
        factorial_divisor_d=params.factorial_divisor_d,
    )
    method = resolve_auto_gauss_sums_method(params, hp, resolved)
    fam = str(resolved["domain_family"])
    pt = str(resolved["problem_type"])

    native_pl_ok = (
        method
        in (
            "semiclassical_gauss_interferometer",
            "compiled_dyadic_gauss_circuit",
            "dqc1_gauss_trace_witness",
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

    ref = compute_exact_gauss_sums_reference(params, hp, resolved)
    exact = ref["exact_invariants"]
    q_card = int(ref["cardinality"])
    phase_scale = compute_dyadic_gauss_scale(ref)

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
        "domain_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "cardinality": q_card,
        "num_units": int(ref["num_units"]),
        "gauss_sum_real": float(ref["gauss_sum_real"]),
        "gauss_sum_imag": float(ref["gauss_sum_imag"]),
        "gauss_sum_magnitude": float(ref["gauss_sum_magnitude"]),
        "normalized_gauss_real": float(ref["normalized_gauss_real"]),
        "normalized_gauss_imag": float(ref["normalized_gauss_imag"]),
        "gauss_phase_radians": float(ref["gauss_phase_radians"]),
        "gauss_phase_fraction": float(ref["gauss_phase_fraction"]),
        "phase_scale": phase_scale,
        "complexity_profile": estimate_gauss_sums_complexity_profile(resolved, error_budget=hp.error_budget),
        "exact_reference": ref,
    }
    if "dlp_reduction" in exact:
        diagnostics["recovered_discrete_log_s"] = exact["dlp_reduction"]["recovered_discrete_log_s"]
    if "potts_iccc" in exact:
        diagnostics["potts_partition_function"] = exact["potts_iccc"]["potts_partition_function"]
    if "tal_modular_factorial" in exact:
        diagnostics["reconstructed_factorial_mod_p"] = exact["tal_modular_factorial"]["reconstructed_factorial_mod_p"]

    ops: list[PennyLaneOpSpec] = []
    num_qubits = 2
    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()

    if method == "semiclassical_gauss_interferometer":
        num_qubits = 2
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

    elif method == "compiled_dyadic_gauss_circuit":
        q_reg = max(2, min(4, int(hp.qft_precision_qubits)))
        num_qubits = q_reg
        for w in range(q_reg):
            ops.append(PennyLaneOpSpec("Hadamard", (w,)))
        for w in range(q_reg):
            bit_weight = float(1 << (q_reg - 1 - w))
            ops.append(PennyLaneOpSpec("RZ", (w,), (phase_scale * bit_weight,)))
        _append_iqft_pl(ops, list(range(q_reg)))
        data_qubits = tuple(range(q_reg))
        output_encoding = "dyadic_qft_distribution"
        diagnostics.update({"zero_toffoli": True, "qft_qubits": q_reg})

    else:
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, q_card))))))
        num_qubits = 1 + 2 * m_work
        ctrl = 0
        sys_w = list(range(1, 1 + m_work))
        pur_w = list(range(1 + m_work, num_qubits))
        for sw, pw in zip(sys_w, pur_w):
            ops.append(PennyLaneOpSpec("Hadamard", (sw,)))
            ops.append(PennyLaneOpSpec("CNOT", (sw, pw)))
        ops.append(PennyLaneOpSpec("Hadamard", (ctrl,)))
        for idx, sw in enumerate(sys_w):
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
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, num_qubits)))
        output_encoding = "dqc1_trace_z0"
        diagnostics.update(
            {
                "zero_toffoli": True,
                "dqc1_normalized_trace_real": float(np.real(norm_trace)),
                "dqc1_normalized_trace_imag": float(np.imag(norm_trace)),
                "dqc1_expectation_z0": exp_val,
            }
        )

    ir = pennylane_to_ir(
        ops,
        num_qubits=num_qubits,
        name=config.name,
        global_phase=0.0,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qubits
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
