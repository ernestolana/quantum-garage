"""Native PennyLane synthesis engine for *Class Group* (`class_group`).

Synthesizes differentiable 2-qubit ideal-class character interferometers, zero-Toffoli
dyadic class-group Fourier circuits, and purified $\\mathsf{DQC1}$ class-group trace witnesses
natively via PennyLane ``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift
and Adjoint differentiation with respect to evaluation angle $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.class_group.common import (
    compute_exact_class_group_reference,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.qiskit_impl import (
    ALGO_SLUG,
    compute_dyadic_class_group_scale,
    resolve_auto_class_group_method,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
    ClassGroupHyperparams,
    ClassGroupParams,
    resolve_class_group_specification,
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


def compile_pennylane_class_group(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Class Group* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = ClassGroupParams.from_dict(config.parameters)
    hp = ClassGroupHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_class_group_specification(
        params.instance,
        problem_type=params.problem_type,
        defining_polynomial=params.defining_polynomial,
        field_discriminant=params.field_discriminant,
        bit_length_n=params.bit_length_n,
        field_degree=params.field_degree,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        relation_matrix=params.relation_matrix,
        expected_invariant_factors=params.expected_invariant_factors,
        factor_base_norms=params.factor_base_norms,
    )
    method = resolve_auto_class_group_method(params, hp, resolved)
    fam = str(resolved["field_family"])
    pt = str(resolved["problem_type"])

    native_pl_ok = (
        method
        in (
            "semiclassical_class_interferometer",
            "compiled_dyadic_class_group_circuit",
            "dqc1_class_group_trace_witness",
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

    ref = compute_exact_class_group_reference(params, hp, resolved)
    exact = ref["exact_invariants"]
    h_val = int(ref["class_number"])
    inv_factors = list(ref["invariant_factors"])
    gen_order = int(ref["generator_order"])
    phase_scale = compute_dyadic_class_group_scale(ref)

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
        "field_family": fam,
        "problem_type": pt,
        "field_degree": int(resolved["field_degree"]),
        "field_discriminant": resolved.get("field_discriminant"),
        "class_number": h_val,
        "invariant_factors": inv_factors,
        "structure_string": exact["structure_string"],
        "generator_order": gen_order,
        "phase_scale": phase_scale,
        "exact_reference": ref,
    }

    ops: list[PennyLaneOpSpec] = []
    num_qubits = 2
    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()

    if method == "semiclassical_class_interferometer":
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
        ops.append(PennyLaneOpSpec("Hadamard", (0,)))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(ancilla_qubits=(1,))
        diagnostics["zero_toffoli"] = True
        diagnostics["clean_ancilla_zero_probability"] = 1.0
        diagnostics["interferometer_expectation_z0"] = ref["interferometer_expectation_z0"]
        diagnostics["interferometer_analytic_grad"] = ref["interferometer_analytic_grad"]

    elif method == "compiled_dyadic_class_group_circuit":
        q_reg = max(2, min(4, int(hp.qft_precision_qubits)))
        num_qubits = q_reg
        for w in range(q_reg):
            ops.append(PennyLaneOpSpec("Hadamard", (w,)))
        for w in range(q_reg):
            bit_weight = float(1 << (q_reg - 1 - w))
            ops.append(PennyLaneOpSpec("RZ", (w,), (phase_scale * bit_weight,)))
        _append_iqft_pl(ops, list(range(q_reg)))
        data_qubits = tuple(range(q_reg))
        diagnostics["zero_toffoli"] = True
        diagnostics["qft_qubits"] = q_reg

    else:
        # dqc1_class_group_trace_witness
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, h_val))))))
        num_qubits = 1 + 2 * m_work
        ctrl = 0
        sys_wires = list(range(1, 1 + m_work))
        pur_wires = list(range(1 + m_work, num_qubits))
        for sw, pw in zip(sys_wires, pur_wires):
            ops.append(PennyLaneOpSpec("Hadamard", (sw,)))
            ops.append(PennyLaneOpSpec("CNOT", (sw, pw)))
        ops.append(PennyLaneOpSpec("Hadamard", (ctrl,)))
        for idx, sw in enumerate(sys_wires):
            bit_weight = float(1 << (m_work - 1 - idx))
            _append_cphase_pl(ops, ctrl, sw, phase_scale * bit_weight)
        ops.append(PennyLaneOpSpec("Hadamard", (ctrl,)))
        dim_w = 1 << m_work
        diag_phases = np.array([np.exp(1j * phase_scale * x) for x in range(dim_w)], dtype=np.complex128)
        norm_trace = complex(np.mean(diag_phases))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, num_qubits)))
        diagnostics["dqc1_normalized_trace_real"] = float(np.real(norm_trace))
        diagnostics["dqc1_normalized_trace_imag"] = float(np.imag(norm_trace))
        diagnostics["dqc1_expectation_z0"] = float(np.real(norm_trace))
        diagnostics["zero_toffoli"] = True

    raw_ir = pennylane_to_ir(ops, num_qubits=num_qubits, name=config.name)
    ir = QuantumIRCircuit(
        num_qubits=raw_ir.num_qubits,
        instructions=raw_ir.instructions,
        global_phase=raw_ir.global_phase,
        data_qubits=data_qubits,
        ancilla_contract=ancilla_contract,
        name=config.name,
        metadata={
            "algorithm_slug": ALGO_SLUG,
            "selected_method": method,
            "engine": "pennylane_native",
            "class_number": h_val,
            "invariant_factors": inv_factors,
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
