"""Native Google Cirq synthesis engine for *Class Group* (`class_group`).

Synthesizes 2-qubit differentiable ideal-class interferometers
(``semiclassical_class_interferometer``) with ``sympy`` symbolic differentiation,
zero-Toffoli dyadic class-group Fourier circuits (``compiled_dyadic_class_group_circuit``),
and purified $\\mathsf{DQC1}$ class-group trace witnesses (``dqc1_class_group_trace_witness``)
natively in Google Cirq with ``TQGSubroutineGate`` support, lowering multi-register
Hallgren / Biasse–Song / Schmidt–Vollmer / Gauss-composition QPE circuits via TQG's
phase-exact IR bridge.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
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
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_cphase_cirq(circuit: Any, cirq_mod: Any, ctrl_q: Any, targ_q: Any, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    circuit.append(cirq_mod.rz(half_p).on(ctrl_q))
    circuit.append(cirq_mod.rz(half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))
    circuit.append(cirq_mod.rz(-half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))


def _append_iqft_cirq(circuit: Any, cirq_mod: Any, qs: Sequence[Any]) -> None:
    q = len(qs)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_cirq(circuit, cirq_mod, qs[m_prev], qs[j], phi)
        circuit.append(cirq_mod.H(qs[j]))
    for j in range(q // 2):
        qa, qb = qs[j], qs[q - 1 - j]
        circuit.append([cirq_mod.CNOT(qa, qb), cirq_mod.CNOT(qb, qa), cirq_mod.CNOT(qa, qb)])


def compile_cirq_class_group(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Class Group* (`class_group`)."""
    import cirq
    import numpy as np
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

    native_cirq_ok = (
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

    if not native_cirq_ok:
        sub_q = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="cirq"),
                parameters=config.parameters,
                hyperparameters=config.hyperparameters,
                compilation=config.compilation,
            )
        )
        if config.compilation.compilation_mode == "resource_only":
            return CompiledSubroutine(
                name=config.name,
                algorithm_slug=ALGO_SLUG,
                source_language="cirq",
                ir=sub_q.ir,
                language_config=config.language,
                compilation_config=config.compilation,
                diagnostics={**sub_q.diagnostics, "engine": "cirq_native"},
            )
        qs = list(cirq.LineQubit.range(sub_q.num_qubits))
        circuit = cirq.Circuit(ir_to_cirq_ops(sub_q.ir, qs))
        cirq_plugin = LanguageRegistry.get("cirq")
        opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation) if cirq_plugin is not None else circuit
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="cirq",
            ir=sub_q.ir,
            native_artifact=opt_c,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={**sub_q.diagnostics, "engine": "cirq_native"},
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
        "engine": "cirq_native",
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

    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()

    if method == "semiclassical_class_interferometer":
        qs = list(cirq.LineQubit.range(2))
        circuit = cirq.Circuit()
        angle_expr: Any = (
            sym_theta * phase_scale
            if is_symbolic
            else float(params.evaluation_angle if params.evaluation_angle is not None else 1.0) * phase_scale
        )
        circuit.append(cirq.H(qs[0]))
        circuit.append(cirq.CNOT(qs[0], qs[1]))
        circuit.append(cirq.rz(angle_expr).on(qs[0]))
        circuit.append(cirq.CNOT(qs[0], qs[1]))
        circuit.append(cirq.H(qs[0]))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(ancilla_qubits=(1,))
        diagnostics["zero_toffoli"] = True
        diagnostics["clean_ancilla_zero_probability"] = 1.0
        diagnostics["interferometer_expectation_z0"] = ref["interferometer_expectation_z0"]
        diagnostics["interferometer_analytic_grad"] = ref["interferometer_analytic_grad"]

    elif method == "compiled_dyadic_class_group_circuit":
        q_reg = max(2, min(4, int(hp.qft_precision_qubits)))
        qs = list(cirq.LineQubit.range(q_reg))
        circuit = cirq.Circuit()
        for q in qs:
            circuit.append(cirq.H(q))
        for w in range(q_reg):
            bit_weight = float(1 << (q_reg - 1 - w))
            circuit.append(cirq.rz(phase_scale * bit_weight).on(qs[w]))
        _append_iqft_cirq(circuit, cirq, qs)
        data_qubits = tuple(range(q_reg))
        diagnostics["zero_toffoli"] = True
        diagnostics["qft_qubits"] = q_reg

    else:
        # dqc1_class_group_trace_witness
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, h_val))))))
        n_total = 1 + 2 * m_work
        qs = list(cirq.LineQubit.range(n_total))
        circuit = cirq.Circuit()
        ctrl_q = qs[0]
        sys_qs = qs[1 : 1 + m_work]
        pur_qs = qs[1 + m_work :]
        for sq, pq in zip(sys_qs, pur_qs):
            circuit.append(cirq.H(sq))
            circuit.append(cirq.CNOT(sq, pq))
        circuit.append(cirq.H(ctrl_q))
        for idx, sq in enumerate(sys_qs):
            bit_weight = float(1 << (m_work - 1 - idx))
            _append_cphase_cirq(circuit, cirq, ctrl_q, sq, phase_scale * bit_weight)
        circuit.append(cirq.H(ctrl_q))
        dim_w = 1 << m_work
        diag_phases = np.array([np.exp(1j * phase_scale * x) for x in range(dim_w)], dtype=np.complex128)
        norm_trace = complex(np.mean(diag_phases))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, n_total)))
        diagnostics["dqc1_normalized_trace_real"] = float(np.real(norm_trace))
        diagnostics["dqc1_normalized_trace_imag"] = float(np.imag(norm_trace))
        diagnostics["dqc1_expectation_z0"] = float(np.real(norm_trace))
        diagnostics["zero_toffoli"] = True

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation) if cirq_plugin is not None else circuit
    ir = cirq_to_ir(
        opt_c,
        qubits=qs,
        name=config.name,
        data_qubits=data_qubits,
        ancilla_contract=ancilla_contract,
        metadata={
            "algorithm_slug": ALGO_SLUG,
            "selected_method": method,
            "engine": "cirq_native",
            "class_number": h_val,
            "invariant_factors": inv_factors,
        },
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="cirq",
        ir=ir,
        native_artifact=opt_c,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
