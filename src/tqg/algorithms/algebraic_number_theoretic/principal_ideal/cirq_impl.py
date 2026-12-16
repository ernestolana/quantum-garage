"""Native Google Cirq synthesis engine for *Principal Ideal* (`principal_ideal`).

Synthesizes 2-qubit Toffoli-free Archimedean log-generator phase interferometers
(``semiclassical_pip_phase_interferometer``) with ``sympy`` symbolic differentiation
and zero-Toffoli principality-flagged dyadic log-generator Fourier circuits
(``compiled_dyadic_generator_circuit``) natively in Google Cirq with ``TQGSubroutineGate``
support, lowering multi-register infrastructure / $S$-unit / class-group HSP circuits
via TQG's phase-exact IR bridge.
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


def compile_cirq_principal_ideal(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Principal Ideal* (`principal_ideal`)."""
    import cirq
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

    native_cirq_ok = (
        method in ("semiclassical_pip_phase_interferometer", "compiled_dyadic_generator_circuit")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and can_circuit_exact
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
        if config.compilation.compilation_mode == "resource_only" or not can_circuit_exact:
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

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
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
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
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
        circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
        _append_cphase_cirq(circuit, cirq, probe_q, sys_q, enc_log * th_expr)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        output_encoding = "hadamard_overlap"
        rescaling_factor = 1.0
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["log_alpha_encoded"] = enc_log
        extra_meta["principal_flag_encoded"] = bool(is_princ)

    else:
        q_dy = max(4, min(7, int(hp.dyadic_phase_qubits)))
        tot_q = 1 + q_dy
        qs = list(cirq.LineQubit.range(tot_q))
        flag_q, dy_qs = qs[0], qs[1:]
        lam_scale = compute_dyadic_log_scale(log_alpha)
        theta_frac = (log_alpha / lam_scale) if is_princ else 0.0

        if not is_princ:
            circuit.append(cirq.X(flag_q))
        for b_idx, q_b in enumerate(dy_qs):
            circuit.append(cirq.H(q_b))
            power = 1 << (q_dy - 1 - b_idx)
            circuit.append(cirq.rz(2.0 * math.pi * float(power) * theta_frac).on(q_b))
        _append_iqft_cirq(circuit, cirq, dy_qs)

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
