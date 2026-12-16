"""Native Google Cirq synthesis engine for *Gauss Sums* (`gauss_sums`).

Synthesizes 2-qubit differentiable Gauss-phase interferometers
(``semiclassical_gauss_interferometer``) with ``sympy`` symbolic differentiation,
zero-Toffoli dyadic Gauss-phase Fourier circuits (``compiled_dyadic_gauss_circuit``),
and purified $\\mathsf{DQC1}$ Gauss trace witnesses (``dqc1_gauss_trace_witness``)
natively in Google Cirq with ``TQGSubroutineGate`` support, lowering multi-register
van Dam–Seroussi / Potts-ICCC / Tal-Jacobi QPE circuits via TQG's phase-exact IR bridge.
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


def compile_cirq_gauss_sums(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Gauss Sums* (`gauss_sums`)."""
    import cirq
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

    native_cirq_ok = (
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
        "engine": "cirq_native",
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

    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()

    if method == "semiclassical_gauss_interferometer":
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
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(qs[0]))
        circuit.append(cirq.H(qs[0]))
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
        qs = list(cirq.LineQubit.range(q_reg))
        circuit = cirq.Circuit()
        circuit.append(cirq.H.on_each(*qs))
        for idx, q_w in enumerate(qs):
            bit_weight = float(1 << (q_reg - 1 - idx))
            circuit.append(cirq.rz(phase_scale * bit_weight).on(q_w))
        _append_iqft_cirq(circuit, cirq, qs)
        data_qubits = tuple(range(q_reg))
        output_encoding = "dyadic_qft_distribution"
        diagnostics.update({"zero_toffoli": True, "qft_qubits": q_reg})

    else:
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, q_card))))))
        n_total = 1 + 2 * m_work
        qs = list(cirq.LineQubit.range(n_total))
        circuit = cirq.Circuit()
        ctrl = qs[0]
        sys_qs = qs[1 : 1 + m_work]
        pur_qs = qs[1 + m_work :]
        for sq, pq in zip(sys_qs, pur_qs):
            circuit.append([cirq.H(sq), cirq.CNOT(sq, pq)])
        circuit.append(cirq.H(ctrl))
        for idx, sq in enumerate(sys_qs):
            bit_weight = float(1 << (m_work - 1 - idx))
            _append_cphase_cirq(circuit, cirq, ctrl, sq, phase_scale * bit_weight)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(ctrl))
        circuit.append(cirq.H(ctrl))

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

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        opt_c,
        qubits=qs,
        name=config.name,
        data_qubits=data_qubits,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "cirq_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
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
