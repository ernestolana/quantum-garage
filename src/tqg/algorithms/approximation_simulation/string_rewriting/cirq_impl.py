"""Native Google Cirq synthesis engine for *String Rewriting* (`string_rewriting`).

Synthesizes translationally invariant local-rule brickwork Trotter interferometers
(`local_rule_brickwork_trotter`, including symbolic ``sympy`` angles) with zero-Toffoli
three-string endpoint preparation natively in Google Cirq, and bridges advanced
Chebyshev-GQSP, QPE, QAE, Feynman-clock Semi-Thue, and CFG/PDA circuits with full
``TQGSubroutineGate`` support.
"""

from __future__ import annotations

from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.approximation_simulation.string_rewriting.common import (
    compute_exact_string_rewriting_reference,
)
from tqg.algorithms.approximation_simulation.string_rewriting.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_string_rewriting_method,
    resolve_rewriting_endpoints,
)
from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
    StringRewritingHyperparams,
    StringRewritingParams,
    build_srs_pauli_operators,
    estimate_string_rewriting_complexity_profile,
    resolve_string_rewriting_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_zero_toffoli_prep_cirq(
    circuit: Any,
    cirq_mod: Any,
    probe_q: Any,
    sys_qs: Sequence[Any],
    idx_s: int,
    idx_t: int,
    idx_tp: int | None,
) -> None:
    n = len(sys_qs)
    circuit.append(cirq_mod.H(probe_q))
    if idx_tp is None or idx_tp == idx_t:
        for q in range(n):
            bs = (idx_s >> (n - 1 - q)) & 1
            bt = (idx_t >> (n - 1 - q)) & 1
            if bs == 1 and bt == 1:
                circuit.append(cirq_mod.X(sys_qs[q]))
            elif bs == 0 and bt == 1:
                circuit.append(cirq_mod.CNOT(probe_q, sys_qs[q]))
            elif bs == 1 and bt == 0:
                circuit.append(cirq_mod.X(sys_qs[q]))
                circuit.append(cirq_mod.CNOT(probe_q, sys_qs[q]))
    else:
        t_xor = idx_t ^ idx_s
        tp_xor = idx_tp ^ idx_s
        diff_qs = [q for q in range(n) if ((t_xor >> (n - 1 - q)) & 1) != ((tp_xor >> (n - 1 - q)) & 1)]
        q0 = diff_qs[0]
        b_t0 = (t_xor >> (n - 1 - q0)) & 1
        if b_t0 == 0:
            circuit.append(cirq_mod.CNOT(probe_q, sys_qs[q0]))
            circuit.append(cirq_mod.H(sys_qs[q0]).controlled_by(probe_q))
        else:
            circuit.append(cirq_mod.H(sys_qs[q0]).controlled_by(probe_q))
            circuit.append(cirq_mod.CZ(probe_q, sys_qs[q0]))
            circuit.append(cirq_mod.CNOT(probe_q, sys_qs[q0]))
        for q in diff_qs[1:]:
            b_tq = (t_xor >> (n - 1 - q)) & 1
            circuit.append(cirq_mod.CNOT(sys_qs[q0], sys_qs[q]))
            if b_tq != b_t0:
                circuit.append(cirq_mod.CNOT(probe_q, sys_qs[q]))
        diff_set = set(diff_qs)
        for q in range(n):
            if q not in diff_set and ((t_xor >> (n - 1 - q)) & 1) == 1:
                circuit.append(cirq_mod.CNOT(probe_q, sys_qs[q]))
        for q in range(n):
            if (idx_s >> (n - 1 - q)) & 1:
                circuit.append(cirq_mod.X(sys_qs[q]))
    circuit.append(cirq_mod.X(probe_q))


def compile_cirq_string_rewriting(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *String Rewriting* (`string_rewriting`)."""
    import cirq
    import tqg

    params = StringRewritingParams.from_dict(config.parameters)
    hp = StringRewritingHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_string_rewriting_specification(
        params.system,
        problem_type=params.problem_type,
        rules=params.rules,
        source_string=params.source_string,
        target_string=params.target_string,
        compare_string=params.compare_string,
        alphabet=params.alphabet,
        symmetric=params.symmetric,
        boundary=params.boundary,
        cfg_binary_rules=params.cfg_binary_rules,
        cfg_terminal_rules=params.cfg_terminal_rules,
        start_symbol=params.start_symbol,
    )
    steps = int(params.steps if params.steps is not None else resolved["default_steps"])
    method = resolve_auto_string_rewriting_method(params, hp, resolved)
    endpoints = resolve_rewriting_endpoints(params, resolved)
    pt = endpoints["problem_type"]
    n_sys = int(resolved["num_system_qubits"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    native_brickwork = (
        resolved["grammar_family"] != "context_free_grammar"
        and bool(resolved.get("symmetric", True))
        and (
            is_symbolic
            or (method == "local_rule_brickwork_trotter" and (pt == "unitary_transition_diff" or params.evaluation_angle is not None))
        )
    )

    if not native_brickwork or config.compilation.compilation_mode == "resource_only":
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

    pham_srs, _ = build_srs_pauli_operators(resolved)
    assert pham_srs is not None
    tau_val: Any = (
        sym_theta
        if is_symbolic
        else (float(params.evaluation_angle) if params.evaluation_angle is not None else float(params.walk_time))
    )

    tot_q = 1 + n_sys
    qs = list(cirq.LineQubit.range(tot_q))
    probe_q, sys_qs = qs[0], qs[1:]
    circuit = cirq.Circuit()
    _append_zero_toffoli_prep_cirq(
        circuit, cirq, probe_q, sys_qs, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
    )

    trot_steps = max(1, int(hp.trotter_steps))
    dt = tau_val / float(trot_steps)
    cliques = pham_srs.commuting_groups()
    flat_terms = [t for grp in cliques for t in grp.terms if abs(t.coeff.real) > 1e-14]

    def _emit_cirq_term(paulis: tuple[tuple[int, str], ...], coeff: float, weight: float) -> None:
        ang_half = coeff * weight * dt
        if not paulis:
            import math as _m

            circuit.append(cirq.ZPowGate(exponent=(-coeff * weight * dt) / _m.pi).on(probe_q))
            return
        active = [(sys_qs[q], sym) for q, sym in paulis]
        for qw, sym in active:
            if sym == "X":
                circuit.append(cirq.H(qw))
            elif sym == "Y":
                circuit.append((cirq.S**-1).on(qw))
                circuit.append(cirq.H(qw))
        tq = active[-1][0]
        for qw, _ in active[:-1]:
            circuit.append(cirq.CNOT(qw, tq))
        circuit.append(cirq.rz(ang_half).on(tq))
        circuit.append(cirq.CNOT(probe_q, tq))
        circuit.append(cirq.rz(-ang_half).on(tq))
        circuit.append(cirq.CNOT(probe_q, tq))
        for qw, _ in reversed(active[:-1]):
            circuit.append(cirq.CNOT(qw, tq))
        for qw, sym in active:
            if sym == "X":
                circuit.append(cirq.H(qw))
            elif sym == "Y":
                circuit.append(cirq.H(qw))
                circuit.append(cirq.S(qw))

    for _ in range(trot_steps):
        if hp.suzuki_order >= 2 and len(flat_terms) > 1:
            for t in flat_terms:
                _emit_cirq_term(t.paulis, float(t.coeff.real), 0.5)
            for t in reversed(flat_terms):
                _emit_cirq_term(t.paulis, float(t.coeff.real), 0.5)
        else:
            for t in flat_terms:
                _emit_cirq_term(t.paulis, float(t.coeff.real), 1.0)

    if params.quadrature == "imag":
        circuit.append((cirq.S**-1).on(probe_q))
    circuit.append(cirq.H(probe_q))

    rescaling_factor = float(endpoints["endpoint_scale"])
    output_encoding = "hadamard_overlap"
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "system_label": resolved["label"],
        "grammar_family": resolved["grammar_family"],
        "problem_type": pt,
        "steps": steps,
        "num_system_qubits": n_sys,
        "quadrature": params.quadrature,
        "zero_toffoli_endpoint_prep": True,
        "complexity_profile": estimate_string_rewriting_complexity_profile(resolved, steps, hp.error_budget),
    }

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_string_rewriting_reference(
                params,
                hp,
                resolved=resolved,
                steps=steps,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding

    data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
    ancilla_contract = AncillaContract(
        discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
    )
    cirq_plugin = LanguageRegistry.get("cirq")
    optimized = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        optimized,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={"method": method, "engine": "cirq_native", "problem_type": pt, "output_encoding": output_encoding},
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="cirq",
        ir=ir,
        native_artifact=optimized,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
