"""Native PennyLane synthesis engine for *String Rewriting* (`string_rewriting`).

Synthesizes differentiable translationally invariant local-rule brickwork interferometers
via PennyLane ``PennyLaneOpSpec`` tapes (decomposing controlled-Hadamards and controlled
Pauli rotations into pure 2-eigenvalue ``RY``/``RZ`` + ``CNOT`` ladders), enabling exact
analytic Parameter-Shift differentiation (``compute_observable_gradients``) with respect
to evaluation angle $\\theta$!
"""

from __future__ import annotations

import math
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
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_zero_toffoli_prep_pennylane(
    ops: list[PennyLaneOpSpec],
    probe_w: int,
    sys_w: Sequence[int],
    idx_s: int,
    idx_t: int,
    idx_tp: int | None,
) -> None:
    """Decompose zero-Toffoli three-string prep into pure Parameter-Shift-compatible 1Q/2Q ops
    (expanding `CH(probe, q)` as `RY(pi/4) - CNOT - RY(-pi/4)`).
    """
    n = len(sys_w)
    ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
    if idx_tp is None or idx_tp == idx_t:
        for q in range(n):
            bs = (idx_s >> (n - 1 - q)) & 1
            bt = (idx_t >> (n - 1 - q)) & 1
            if bs == 1 and bt == 1:
                ops.append(PennyLaneOpSpec("PauliX", (sys_w[q],)))
            elif bs == 0 and bt == 1:
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[q])))
            elif bs == 1 and bt == 0:
                ops.append(PennyLaneOpSpec("PauliX", (sys_w[q],)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[q])))
    else:
        t_xor = idx_t ^ idx_s
        tp_xor = idx_tp ^ idx_s
        diff_qs = [q for q in range(n) if ((t_xor >> (n - 1 - q)) & 1) != ((tp_xor >> (n - 1 - q)) & 1)]
        q0 = diff_qs[0]
        w_q0 = sys_w[q0]
        b_t0 = (t_xor >> (n - 1 - q0)) & 1
        if b_t0 == 0:
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, w_q0)))
            ops.append(PennyLaneOpSpec("RY", (w_q0,), (0.25 * math.pi,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, w_q0)))
            ops.append(PennyLaneOpSpec("RY", (w_q0,), (-0.25 * math.pi,)))
        else:
            ops.append(PennyLaneOpSpec("RY", (w_q0,), (0.25 * math.pi,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, w_q0)))
            ops.append(PennyLaneOpSpec("RY", (w_q0,), (-0.25 * math.pi,)))
            ops.append(PennyLaneOpSpec("CZ", (probe_w, w_q0)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, w_q0)))
        for q in diff_qs[1:]:
            b_tq = (t_xor >> (n - 1 - q)) & 1
            ops.append(PennyLaneOpSpec("CNOT", (w_q0, sys_w[q])))
            if b_tq != b_t0:
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[q])))
        diff_set = set(diff_qs)
        for q in range(n):
            if q not in diff_set and ((t_xor >> (n - 1 - q)) & 1) == 1:
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[q])))
        for q in range(n):
            if (idx_s >> (n - 1 - q)) & 1:
                ops.append(PennyLaneOpSpec("PauliX", (sys_w[q],)))
    ops.append(PennyLaneOpSpec("PauliX", (probe_w,)))


def compile_pennylane_string_rewriting(config: TQGConfig) -> CompiledSubroutine:
    """Compile *String Rewriting* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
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

    native_pl = (
        resolved["grammar_family"] != "context_free_grammar"
        and bool(resolved.get("symmetric", True))
        and config.compilation.compilation_mode != "resource_only"
        and (
            is_symbolic
            or (method == "local_rule_brickwork_trotter" and (pt == "unitary_transition_diff" or params.evaluation_angle is not None))
        )
    )

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "system_label": resolved["label"],
        "grammar_family": resolved["grammar_family"],
        "problem_type": pt,
        "steps": steps,
        "num_system_qubits": n_sys,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_string_rewriting_complexity_profile(resolved, steps, hp.error_budget),
    }

    if native_pl:
        pham_srs, _ = build_srs_pauli_operators(resolved)
        assert pham_srs is not None
        tau_val: Any = (
            sym_theta
            if is_symbolic
            else (float(params.evaluation_angle) if params.evaluation_angle is not None else float(params.walk_time))
        )
        tot_q = 1 + n_sys
        probe_w = 0
        sys_w = list(range(1, 1 + n_sys))
        _append_zero_toffoli_prep_pennylane(
            ops, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
        )

        trot_steps = max(1, int(hp.trotter_steps))
        dt = tau_val / float(trot_steps)
        cliques = pham_srs.commuting_groups()
        flat_terms = [t for grp in cliques for t in grp.terms if abs(t.coeff.real) > 1e-14]

        def _emit_pl_term(paulis: tuple[tuple[int, str], ...], coeff: float, weight: float) -> None:
            ang_half = coeff * weight * dt
            if not paulis:
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-coeff * weight * dt,)))
                return
            active = [(sys_w[q], sym) for q, sym in paulis]
            for qw, sym in active:
                if sym == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif sym == "Y":
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (-0.5 * math.pi,)))
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
            tq = active[-1][0]
            for qw, _ in active[:-1]:
                ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
            ops.append(PennyLaneOpSpec("RZ", (tq,), (ang_half,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
            ops.append(PennyLaneOpSpec("RZ", (tq,), (-ang_half,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
            for qw, _ in reversed(active[:-1]):
                ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
            for qw, sym in active:
                if sym == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif sym == "Y":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (0.5 * math.pi,)))

        for _ in range(trot_steps):
            if hp.suzuki_order >= 2 and len(flat_terms) > 1:
                for t in flat_terms:
                    _emit_pl_term(t.paulis, float(t.coeff.real), 0.5)
                for t in reversed(flat_terms):
                    _emit_pl_term(t.paulis, float(t.coeff.real), 0.5)
            else:
                for t in flat_terms:
                    _emit_pl_term(t.paulis, float(t.coeff.real), 1.0)

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = float(endpoints["endpoint_scale"])
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
    else:
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters={**config.hyperparameters, "compute_exact_reference": False},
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
        ops = ir_to_pennylane_specs(q_sub.ir)
        global_phase = q_sub.ir.global_phase
        tot_q = q_sub.num_qubits
        data_qs = q_sub.ir.data_qubits
        ancilla_contract = q_sub.ir.ancilla_contract
        rescaling_factor = float(q_sub.diagnostics.get("rescaling_factor", 1.0))
        output_encoding = str(q_sub.diagnostics.get("output_encoding", "hadamard_overlap"))
        for k_copy in (
            "qpe_ancillas",
            "qpe_scale_bound",
            "qpe_has_probe",
            "qpe_endpoint_scale",
            "qae_ancillas",
            "chebyshev_degree",
        ):
            if k_copy in q_sub.diagnostics:
                diagnostics[k_copy] = q_sub.diagnostics[k_copy]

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

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update({"method": method, "engine": "pennylane_native", "problem_type": pt, "output_encoding": output_encoding})
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="pennylane",
        ir=ir,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
