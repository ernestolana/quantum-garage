"""Native Google Cirq synthesis engine for *Factoring* (`factoring`).

Synthesizes zero-Toffoli semiclassical modular residue interferometers
(``griffiths_niu_semiclassical_residue_witness``) and pure-gate CNOT modular involution /
dyadic Fourier order-finding circuits (``compiled_modular_involution_qpe``) natively in
Google Cirq with ``sympy`` symbolic parameter and ``TQGSubroutineGate`` support, lowering
multi-register Shor / Kitaev / Ekerå–Håstad / Grosshans / Regev / GEECM / BBM / $\\mathsf{DQC1}$
circuits via TQG's phase-exact IR bridge.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.factoring.common import (
    build_public_modular_multiplication_unitary,
    compute_exact_factoring_reference,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_factoring_method,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
    FactoringHyperparams,
    FactoringParams,
    estimate_factoring_complexity_profile,
    resolve_factoring_specification,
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


def compile_cirq_factoring(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Factoring* (`factoring`)."""
    import cirq
    import tqg

    params = FactoringParams.from_dict(config.parameters)
    hp = FactoringHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_factoring_specification(
        params.instance,
        problem_type=params.problem_type,
        integer_n=params.integer_n,
        base_a=params.base_a,
        short_exponent_bits=params.short_exponent_bits,
        regev_roots=params.regev_roots,
        ecm_smooth_bound=params.ecm_smooth_bound,
        trial_exponent=params.trial_exponent,
    )
    method = resolve_auto_factoring_method(params, hp, resolved)
    fam = str(resolved["number_family"])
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
        method in ("griffiths_niu_semiclassical_residue_witness", "compiled_modular_involution_qpe")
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
        if config.compilation.compilation_mode == "resource_only" or resolved.get("parametric_only", False):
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

    n_val = int(resolved["integer_n"])
    a_val = int(resolved["base_a"])
    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "instance_label": resolved["label"],
        "number_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "classical_prereduction_type": resolved["classical_prereduction_type"],
        "classical_trivial_factor": resolved["classical_trivial_factor"],
        "complexity_profile": estimate_factoring_complexity_profile(
            resolved, ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s, error_budget=hp.error_budget
        ),
    }
    extra_meta: dict[str, Any] = {"base_a": a_val}

    if method == "griffiths_niu_semiclassical_residue_witness":
        trial_l = int(resolved.get("trial_exponent", 2))
        qs = list(cirq.LineQubit.range(2))
        probe_q, targ_q = qs[0], qs[1]
        circuit.append([cirq.X(targ_q), cirq.H(probe_q)])
        res_c = pow(a_val, max(1, trial_l), n_val)
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            omega_eff = 2.0 * math.pi * float(max(1, res_c)) / float(n_val)
            _append_cphase_cirq(circuit, cirq, probe_q, targ_q, omega_eff * th_expr)
            extra_meta["effective_frequency"] = omega_eff
        else:
            phi_res = 2.0 * math.pi * float((res_c - 1) % n_val) / float(n_val)
            _append_cphase_cirq(circuit, cirq, probe_q, targ_q, phi_res)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["trial_exponent"] = trial_l

    else:
        if math.gcd(a_val, n_val) != 1:
            raise ValueError(f"compiled_modular_involution_qpe requires gcd(base_a={a_val}, N={n_val}) == 1.")
        is_involution = (a_val != 1 and pow(a_val, 2, n_val) == 1)
        if is_involution and not has_angle:
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else 3
            n_w = max(2, int(math.ceil(math.log2(max(2, n_val)))))
            tot_q = m_exp + n_w
            qs = list(cirq.LineQubit.range(tot_q))
            pe_qs, w_qs = qs[:m_exp], qs[m_exp:]
            circuit.append(cirq.X(w_qs[-1]))
            circuit.append(cirq.H.on_each(*pe_qs))
            diff_mask = 1 ^ a_val
            for b_i in range(n_w):
                if (diff_mask >> (n_w - 1 - b_i)) & 1:
                    circuit.append(cirq.CNOT(pe_qs[-1], w_qs[b_i]))
            _append_pure_gate_iqft_cirq(circuit, cirq, pe_qs)
            data_qs = tuple(range(m_exp)) if params.register_mode != "full_register" else tuple(range(tot_q))
            anc_contract = AncillaContract(
                discard_qubits=tuple(range(m_exp, tot_q)) if params.register_mode != "full_register" else ()
            )
            extra_meta["involution_cnot_compiled"] = True
        else:
            op_info = build_public_modular_multiplication_unitary(n_val, a_val)
            r_pub = int(op_info["orbit_length"])
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else max(4, int(math.ceil(math.log2(max(4, 2 * r_pub * r_pub)))))
            m_exp = min(m_exp, 8)
            qs = list(cirq.LineQubit.range(m_exp))
            th_scale: Any = (sym_theta if is_symbolic else float(params.evaluation_angle)) if has_angle else 1.0
            for j_idx in range(m_exp):
                circuit.append(cirq.H(qs[j_idx]))
                power = 1 << (m_exp - 1 - j_idx)
                ang_j = (2.0 * math.pi * float(power % r_pub) / float(r_pub)) * th_scale
                circuit.append(cirq.rz(ang_j).on(qs[j_idx]))
            _append_pure_gate_iqft_cirq(circuit, cirq, qs)
            data_qs = tuple(range(m_exp))
            anc_contract = AncillaContract()
            extra_meta["involution_cnot_compiled"] = False

        rescaling_factor = float(n_val)
        output_encoding = "shor_qpe_convergents"
        extra_meta["qpe_bits"] = m_exp

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_factoring_reference(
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
