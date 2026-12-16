"""Native Google Cirq synthesis engine for *Unit Group* (`unit_group`).

Synthesizes 2-qubit Toffoli-free Archimedean regulator interferometers
(``semiclassical_regulator_interferometer``) with ``sympy`` symbolic differentiation,
zero-Toffoli dyadic log-unit & regulator Fourier circuits (``compiled_dyadic_unit_lattice_circuit``),
and purified $\\mathsf{DQC1}$ regulator trace witnesses (``dqc1_regulator_trace_witness``)
natively in Google Cirq with ``TQGSubroutineGate`` support, lowering multi-register
Voronoï / Strided-Gaussian / $S$-unit / torsion QPE circuits via TQG's phase-exact IR bridge.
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


def compile_cirq_unit_group(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Unit Group* (`unit_group`)."""
    import cirq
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

    native_cirq_ok = (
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
        opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
        ir_c = cirq_to_ir(
            opt_c,
            qubits=qs,
            name=config.name,
            data_qubits=sub_q.ir.data_qubits,
            ancilla_contract=sub_q.ir.ancilla_contract,
            metadata={**sub_q.ir.metadata, "engine": "cirq_native"},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="cirq",
            ir=ir_c,
            native_artifact=opt_c,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={**sub_q.diagnostics, "engine": "cirq_native"},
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

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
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
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
        _append_cphase_cirq(circuit, cirq, probe_q, sys_q, reg_r * th_expr)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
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
        qs = list(cirq.LineQubit.range(tot_q))
        flag_q, ph_qs = qs[0], qs[1:]
        if r_rank == 0:
            circuit.append(cirq.X(flag_q))
        else:
            for b_i, w_q in enumerate(ph_qs):
                circuit.append(cirq.H(w_q))
                power_wt = float(1 << (q_dy - 1 - b_i))
                phi_b = 2.0 * math.pi * (reg_r / lam_sc) * power_wt
                circuit.append(cirq.rz(phi_b).on(w_q))
            _append_iqft_cirq(circuit, cirq, ph_qs)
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
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + m_mix]
        env_qs = qs[1 + m_mix :]
        for sq, eq in zip(sys_qs, env_qs):
            circuit.append([cirq.H(sq), cirq.CNOT(sq, eq)])
        circuit.append(cirq.H(probe_q))
        _append_cphase_cirq(circuit, cirq, probe_q, sys_qs[0], theta_dqc1)
        circuit.append(cirq.X(sys_qs[0]))
        _append_cphase_cirq(circuit, cirq, probe_q, sys_qs[0], -theta_dqc1)
        circuit.append(cirq.X(sys_qs[0]))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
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

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        opt_c,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=anc_contract,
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
