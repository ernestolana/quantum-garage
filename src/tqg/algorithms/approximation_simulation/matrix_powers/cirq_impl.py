"""Native Google Cirq synthesis engine for *Matrix Powers* (`matrix_powers`).

Synthesizes symbolic characteristic-function moment interferometers (``evaluation_angle='tau'``),
1-ancilla control-free Pauli-LCU matrix power circuits (``cfree_prep_pauli_lcu``), and DQC1
Bell-purified trace circuits natively in Google Cirq with full ``TQGSubroutineGate`` compatibility,
while delegating multi-ancilla GQSP/QPE/QAE reductions cleanly through TQG's phase-exact IR bridge.
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import sympy as sp

from tqg.algorithms.approximation_simulation.matrix_powers.common import (
    compute_exact_matrix_powers_reference,
    resolve_problem_endpoints,
)
from tqg.algorithms.approximation_simulation.matrix_powers.qiskit_impl import (
    ALGO_SLUG,
    _compute_pauli_expansion_of_power,
    resolve_auto_matrix_powers_method,
)
from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    MatrixPowersHyperparams,
    MatrixPowersParams,
    estimate_matrix_powers_complexity_profile,
    resolve_matrix_powers_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def compile_cirq_matrix_powers(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Matrix Powers* (`matrix_powers`)."""
    import cirq
    import tqg

    params = MatrixPowersParams.from_dict(config.parameters)
    hp = MatrixPowersHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_matrix_powers_specification(
        params.matrix,
        problem_type=params.problem_type,
        norm_bound=params.norm_bound,
    )
    method = resolve_auto_matrix_powers_method(params, hp, resolved)
    endpoints = resolve_problem_endpoints(params, resolved)
    pt = endpoints["problem_type"]
    n_q = int(resolved["num_qubits"])
    m = int(params.power)

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_tau: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("tau", real=True) if hp.symbolic_parameters else None)
    )

    # Native Cirq path for symbolic characteristic evolution & compact <=2-term cfree_prep_pauli_lcu
    pauli_items = (
        _compute_pauli_expansion_of_power(resolved, m)
        if (not is_symbolic and method in ("cfree_prep_pauli_lcu", "dqc1_schatten_trace") and n_q <= 6)
        else []
    )
    native_cfree_1anc = (
        not is_symbolic
        and method in ("cfree_prep_pauli_lcu", "dqc1_schatten_trace")
        and 1 <= len(pauli_items) <= 2
        and pt != "state_action"
        and (endpoints["is_basis_pair"] or pt == "normalized_trace")
    )

    if config.compilation.compilation_mode == "resource_only" or not (is_symbolic or native_cfree_1anc):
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

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "matrix_label": resolved["label"],
        "matrix_family": resolved["matrix_family"],
        "problem_type": pt,
        "power": m,
        "num_system_qubits": n_q,
        "original_dimension": int(resolved.get("original_dimension", 1 << n_q)),
        "is_hermitian": bool(resolved["is_hermitian"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_matrix_powers_complexity_profile(resolved, m, hp.error_budget),
    }

    if is_symbolic:
        if "pauli_hamiltonian" not in resolved:
            raise ValueError("Symbolic evaluation_angle requires a Hermitian matrix / PauliHamiltonian.")
        pham_s: PauliHamiltonian = resolved["pauli_hamiltonian"]
        tot_q = 1 + n_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))

        i_idx = int(endpoints["row_i"])
        j_idx = int(endpoints["col_j"])
        for q in range(n_q):
            bi = (i_idx >> (n_q - 1 - q)) & 1
            bj = (j_idx >> (n_q - 1 - q)) & 1
            if bi == 1 and bj == 1:
                circuit.append(cirq.X(sys_qs[q]))
            elif bi == 0 and bj == 1:
                circuit.append(cirq.CNOT(probe_q, sys_qs[q]))
            elif bi == 1 and bj == 0:
                circuit.append(cirq.X(sys_qs[q]))
                circuit.append(cirq.CNOT(probe_q, sys_qs[q]))

        steps = max(1, int(hp.trotter_steps or 2))
        dt = sym_tau / float(steps)
        flat_terms = [t for grp in pham_s.commuting_groups() for t in grp.terms]

        def _emit_cirq_term(paulis: tuple[tuple[int, str], ...], coeff: float, weight: float) -> None:
            ang_half = coeff * weight * dt
            if not paulis:
                circuit.append(cirq.rz(-ang_half).on(probe_q))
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

        for _ in range(steps):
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
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding
        ir_sym = cirq_to_ir(
            circuit,
            qubits=qs,
            name=config.name,
            data_qubits=data_qs,
            ancilla_contract=ancilla_contract,
            metadata={"method": method, "engine": "cirq_native", "symbolic_characteristic": True},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="cirq",
            ir=ir_sym,
            native_artifact=circuit,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics=diagnostics,
        )

    # Native 1-ancilla control-free PREP Pauli LCU in Cirq
    is_trace = pt == "normalized_trace"
    bath_cnt = n_q if is_trace else 0
    tot_q = 1 + n_q + 1 + bath_cnt
    qs = list(cirq.LineQubit.range(tot_q))
    probe_q = qs[0]
    sys_qs = qs[1 : 1 + n_q]
    anc_q = qs[1 + n_q]
    bath_qs = qs[2 + n_q :]

    circuit.append(cirq.H(probe_q))
    if is_trace:
        for sw, bw in zip(sys_qs, bath_qs):
            circuit.append(cirq.H(sw))
            circuit.append(cirq.CNOT(sw, bw))
    else:
        i_idx, j_idx = int(endpoints["row_i"]), int(endpoints["col_j"])
        for q in range(n_q):
            bi = (i_idx >> (n_q - 1 - q)) & 1
            bj = (j_idx >> (n_q - 1 - q)) & 1
            if bi == 1 and bj == 1:
                circuit.append(cirq.X(sys_qs[q]))
            elif bi == 0 and bj == 1:
                circuit.append(cirq.CNOT(probe_q, sys_qs[q]))
            elif bi == 1 and bj == 0:
                circuit.append(cirq.X(sys_qs[q]))
                circuit.append(cirq.CNOT(probe_q, sys_qs[q]))

    g0 = abs(pauli_items[0][1])
    g1 = abs(pauli_items[1][1]) if len(pauli_items) > 1 else 0.0
    l1_norm = max(g0 + g1, 1e-15)
    theta_prep = 2.0 * math.atan2(math.sqrt(g1), math.sqrt(g0))
    circuit.append(cirq.ry(theta_prep).on(anc_q))

    for idx_p, (pt_p, c_p) in enumerate(pauli_items):
        ph_p = cmath.phase(c_p) if abs(c_p) > 1e-15 else 0.0
        if idx_p == 0:
            circuit.append(cirq.X(anc_q))
        if abs(ph_p) > 1e-14:
            circuit.append(cirq.CZPowGate(exponent=ph_p / math.pi).on(probe_q, anc_q))
        for q_i, sym in pt_p:
            tw = sys_qs[q_i]
            if sym == "X":
                circuit.append(cirq.CCX(probe_q, anc_q, tw))
            elif sym == "Z":
                circuit.append(cirq.H(tw))
                circuit.append(cirq.CCX(probe_q, anc_q, tw))
                circuit.append(cirq.H(tw))
            elif sym == "Y":
                circuit.append((cirq.S**-1).on(tw))
                circuit.append(cirq.CCX(probe_q, anc_q, tw))
                circuit.append(cirq.S(tw))
        if idx_p == 0:
            circuit.append(cirq.X(anc_q))

    circuit.append(cirq.ry(-theta_prep).on(anc_q))
    if params.quadrature == "imag":
        circuit.append((cirq.S**-1).on(probe_q))
    circuit.append(cirq.H(probe_q))

    n_orig = int(resolved.get("original_dimension", 1 << n_q))
    pad_ratio = float(1 << n_q) / float(n_orig if n_orig > 0 else (1 << n_q))
    rescaling_factor = float(l1_norm * ((1.0 if m == 0 else pad_ratio) if is_trace else endpoints["endpoint_scale"]))
    output_encoding = "hadamard_overlap"

    if hp.compute_exact_reference and params.num_ctrl_qubits == 0 and not params.inverse:
        diagnostics.update(
            compute_exact_matrix_powers_reference(
                params,
                hp,
                resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
    ancilla_contract = AncillaContract(
        discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
    )
    ir = cirq_to_ir(
        opt_c,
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
        native_artifact=opt_c,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.inverse:
        sub = sub.inverse()
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
