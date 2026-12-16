"""Native Google Cirq synthesis engine for *Discrete-log* (`discrete_log`).

Synthesizes zero-Toffoli semiclassical character-overlap interferometers
(``griffiths_niu_semiclassical_interferometer``) and pure-gate dyadic / Pohlig–Hellman
Fourier phase-lifting circuits (``pohlig_hellman_dyadic_lifting``) natively in Google Cirq
with ``sympy`` symbolic parameter and ``TQGSubroutineGate`` support, lowering multi-register
Shor / Ekerå / ECDLP / Semigroup / Boneh–Lipton circuits via TQG's phase-exact IR bridge.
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


def _append_pure_gate_iqft_cirq(circuit: Any, cirq_mod: Any, qs: Sequence[Any]) -> None:
    q = len(qs)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_cirq(circuit, cirq_mod, qs[m_prev], qs[j], phi)
        circuit.append(cirq_mod.H(qs[j]))
    for j in range(q // 2):
        q_a, q_b = qs[j], qs[q - 1 - j]
        circuit.append(cirq_mod.CNOT(q_a, q_b))
        circuit.append(cirq_mod.CNOT(q_b, q_a))
        circuit.append(cirq_mod.CNOT(q_a, q_b))


def compile_cirq_discrete_log(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Discrete-log* (`discrete_log`)."""
    import cirq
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

    native_cirq_ok = (
        method in ("griffiths_niu_semiclassical_interferometer", "pohlig_hellman_dyadic_lifting")
        and params.num_ctrl_qubits == 0
        and not resolved.get("parametric_only", False)
    )

    if not native_cirq_ok or config.compilation.compilation_mode == "resource_only":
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

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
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
        qs = list(cirq.LineQubit.range(2))
        probe_q, char_q = qs[0], qs[1]
        circuit.append([cirq.X(char_q), cirq.H(probe_q)])
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            omega_eff = 2.0 * math.pi * float((s_val % max(1, r_ord)) + 1) / float(max(2, r_ord))
            _append_cphase_cirq(circuit, cirq, probe_q, char_q, omega_eff * th_expr)
            extra_meta["effective_frequency"] = omega_eff
        else:
            _append_cphase_cirq(circuit, cirq, probe_q, char_q, phase_diff)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["group_order_r"] = r_ord
        extra_meta["trial_exponent"] = int(resolved.get("trial_exponent", 0))

    else:
        r_ord, s_val, _ = _extract_fundamental_eigenphase_from_group_ops(resolved)
        q_exp = max(1, int(hp.exponent_qubits or math.ceil(math.log2(max(2, s_val + 1, r_ord)))))
        qs = list(cirq.LineQubit.range(q_exp))
        th_scale: Any = (sym_theta if is_symbolic else float(params.evaluation_angle)) if has_angle else 1.0
        for j in range(q_exp):
            circuit.append(cirq.H(qs[j]))
            ang_j = (2.0 * math.pi * float(s_val * (1 << (q_exp - 1 - j))) / float(1 << q_exp)) * th_scale
            circuit.append(cirq.rz(ang_j).on(qs[j]))
        _append_pure_gate_iqft_cirq(circuit, cirq, qs)

        rescaling_factor = float(r_ord)
        output_encoding = "direct_integer_bitstring"
        data_qs = tuple(range(q_exp))
        anc_contract = AncillaContract()
        extra_meta["group_order_r"] = r_ord
        extra_meta["exponent_qubits"] = q_exp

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
            **extra_meta,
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
