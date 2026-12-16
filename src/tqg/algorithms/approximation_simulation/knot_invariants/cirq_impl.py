"""Native Google Cirq synthesis engine for *Knot Invariants* (`knot_invariants`).

Synthesizes Temperley–Lieb AJL path-model interferometers (`ajl_control_free`, `ajl_step_local`),
Fibonacci / $SU(2)_{k-2}$ anyonic fusion-tree braiding (`fibonacci_anyon_braiding`), DQC1 trace
closures (`dqc1_shor_jordan`), and planar Tutte/Potts circuits (`planar_tutte_potts`) natively
in Google Cirq, supporting symbolic ``sympy`` evaluation angles and ``TQGSubroutineGate`` packaging.
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.knot_invariants.common import (
    ajl_root_constants,
    build_compact_ajl_generators,
    build_step_local_generator_matrix,
    compute_exact_knot_reference,
    enumerate_ajl_paths,
    is_valid_ajl_path,
    step_bits_to_path,
)
from tqg.algorithms.approximation_simulation.knot_invariants.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_knot_method,
)
from tqg.algorithms.approximation_simulation.knot_invariants.spec import (
    KnotInvariantsHyperparams,
    KnotInvariantsParams,
    estimate_ajl_shot_complexity,
    resolve_knot_or_braid,
    resolve_planar_graph,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _prepare_purified_weights_cirq(circuit: Any, sys_qs: list[Any], bath_qs: list[Any], weights: np.ndarray) -> None:
    import cirq

    amps = np.sqrt(np.maximum(0.0, weights))
    prep_qc = build_mottonen_prep_circuit(amps, name="MarkovPrep")
    prep_ir = qiskit_to_ir(prep_qc, optimization_level=0)
    circuit.append(ir_to_cirq_ops(prep_ir, list(reversed(sys_qs))))
    for sq, bq in zip(sys_qs, bath_qs):
        circuit.append(cirq.CNOT(sq, bq))


def compile_cirq_knot_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Knot Invariants* (`knot_invariants`)."""
    import cirq
    import tqg

    params = KnotInvariantsParams.from_dict(config.parameters)
    hp = KnotInvariantsHyperparams.from_dict(config.hyperparameters)
    method = resolve_auto_knot_method(params, hp)

    supported_cirq = {
        "ajl_control_free",
        "ajl_step_local",
        "fibonacci_anyon_braiding",
        "dqc1_shor_jordan",
        "planar_tutte_potts",
    }
    if method not in supported_cirq:
        # Delegate specialized Hecke/Quantum-Double/Khovanov QPE/QSVT lowering cleanly into Cirq ops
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

    bw, n, knot_lbl = resolve_knot_or_braid(
        knot=params.knot,
        braid_word=params.braid_word,
        num_strands=params.num_strands,
        closure=params.closure,
    )

    if params.evaluation_angle is not None:
        theta_expr: Any = params.evaluation_angle
    elif hp.symbolic_parameters:
        theta_expr = sp.Symbol("theta", real=True)
    else:
        theta_expr = 2.0 * math.pi / params.root_of_unity_k

    is_symbolic = isinstance(theta_expr, sp.Basic) and len(theta_expr.free_symbols) > 0
    theta_float = None if is_symbolic else float(theta_expr)

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "invariant_type": params.invariant_type,
        "closure": params.closure,
        "quadrature": params.quadrature,
        "knot_label": knot_lbl,
        "num_strands": n,
        "num_crossings": len(bw),
        "shot_complexity_profile": estimate_ajl_shot_complexity(
            n, closure=params.closure, level_k=params.root_of_unity_k, error_budget=hp.error_budget
        ),
    }

    if method == "ajl_step_local":
        m_sys = max(1, n - 1)
        needs_bath = params.closure == "trace"
        tot_q = 1 + (2 * m_sys if needs_bath else m_sys)
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + m_sys]
        bath_qs = qs[1 + m_sys : 1 + 2 * m_sys] if needs_bath else []

        if params.closure == "plat":
            for idx in range(0, m_sys, 2):
                circuit.append(cirq.X(sys_qs[idx]))
        else:
            _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
            w_arr = np.zeros(1 << m_sys, dtype=float)
            for z in range(1 << m_sys):
                bits = tuple((z >> (m_sys - 1 - b)) & 1 for b in range(m_sys))
                p = step_bits_to_path(bits)
                if is_valid_ajl_path(p, params.root_of_unity_k):
                    w_arr[z] = lam[p[-1]] / lam[1]
            _prepare_purified_weights_cirq(circuit, sys_qs, bath_qs, w_arr)

        circuit.append(cirq.H(probe_q))
        for g in bw:
            i_gen = abs(g)
            eps_s = 1 if g > 0 else -1
            if i_gen == 1:
                ph_ang = 0.25 * eps_s * theta_expr
                rz_ang = eps_s * (theta_expr - math.pi)
                circuit.append(cirq.ZPowGate(exponent=ph_ang / math.pi).on(probe_q))
                circuit.append(cirq.rz(0.5 * rz_ang).on(sys_qs[0]))
                circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
                circuit.append(cirq.rz(-0.5 * rz_ang).on(sys_qs[0]))
                circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
            else:
                loc_idx, r_loc = build_step_local_generator_matrix(
                    i_gen, n, params.root_of_unity_k, theta_override=theta_float
                )
                if eps_s < 0:
                    r_loc = r_loc.conj().T
                circuit.append(cirq.MatrixGate(r_loc, name=f"R{g}").on(*[sys_qs[q] for q in loc_idx]).controlled_by(probe_q))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_sys))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_sys, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "ajl_control_free" and params.closure == "plat":
        m_sys = max(1, n - 1)
        tot_q = 1 + m_sys
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        _, A, _, _ = ajl_root_constants(params.root_of_unity_k, theta_override=theta_float)

        if n == 2:
            circuit.append([cirq.H(probe_q), cirq.CNOT(probe_q, sys_qs[0])])
            vac_phase = 0.0
            for g in bw:
                eps_s = 1 if g > 0 else -1
                _, r_loc = build_step_local_generator_matrix(1, 2, params.root_of_unity_k, theta_override=theta_float)
                circuit.append(cirq.MatrixGate(r_loc if eps_s > 0 else r_loc.conj().T, name=f"R{g}").on(sys_qs[0]))
                vac_phase += float(cmath.phase(A**eps_s))
            if abs(vac_phase) > 1e-14:
                circuit.append(cirq.ZPowGate(exponent=vac_phase / math.pi).on(probe_q))
            circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
        else:
            circuit.append(cirq.X.on_each(*sys_qs))
            circuit.append(cirq.H(probe_q))
            for odd_i in range(1, m_sys, 2):
                circuit.append(cirq.CNOT(probe_q, sys_qs[odd_i]))
            vac_phase = 0.0
            eig_r1 = float(cmath.phase(-1.0 / (A**3)))
            eig_ra = float(cmath.phase(A))
            for g in bw:
                i_gen = abs(g)
                eps_s = 1 if g > 0 else -1
                loc_idx, r_loc = build_step_local_generator_matrix(i_gen, n, params.root_of_unity_k, theta_override=theta_float)
                circuit.append(
                    cirq.MatrixGate(r_loc if eps_s > 0 else r_loc.conj().T, name=f"R{g}").on(*[sys_qs[q] for q in loc_idx])
                )
                vac_phase += eps_s * (eig_r1 if i_gen == 1 else eig_ra)
            if abs(vac_phase) > 1e-14:
                circuit.append(cirq.ZPowGate(exponent=vac_phase / math.pi).on(probe_q))
            for odd_i in range(1, m_sys, 2):
                circuit.append(cirq.CNOT(probe_q, sys_qs[odd_i]))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_sys))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "planar_tutte_potts" and params.potts_states_q == 2:
        n_v, edges, g_lbl = resolve_planar_graph(params.planar_graph)
        tot_q = 1 + n_v
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        phi = float(params.potts_angle)
        circuit.append(cirq.H.on_each(*qs))
        for u_v, v_v in edges:
            qu, qv = sys_qs[u_v], sys_qs[v_v]
            circuit.append(cirq.ZPowGate(exponent=0.5 * phi / math.pi).on(probe_q))
            circuit.append([cirq.CNOT(qu, qv), cirq.rz(-phi).on(qv).controlled_by(probe_q), cirq.CNOT(qu, qv)])
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        diagnostics["planar_graph_label"] = g_lbl
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "fibonacci_anyon_braiding":
        paths = enumerate_ajl_paths(n, params.root_of_unity_k, closure=params.closure)
        gens = build_compact_ajl_generators(paths, n, params.root_of_unity_k)
        _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
        m_q = max(1, int(math.ceil(math.log2(max(2, len(paths))))))
        needs_bath = params.closure == "trace"
        tot_q = 1 + (2 * m_q if needs_bath else m_q)
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1 : 1 + m_q]
        bath_qs = qs[1 + m_q : 1 + 2 * m_q] if needs_bath else []

        if params.closure == "plat":
            plat_path = tuple(1 if s % 2 == 0 else 2 for s in range(n + 1))
            p_idx = paths.index(plat_path)
            for b in range(m_q):
                if (p_idx >> (m_q - 1 - b)) & 1:
                    circuit.append(cirq.X(sys_qs[b]))
        else:
            w_arr = np.zeros(1 << m_q, dtype=float)
            for idx, p in enumerate(paths):
                w_arr[idx] = lam[p[-1]] / lam[1]
            _prepare_purified_weights_cirq(circuit, sys_qs, bath_qs, w_arr)

        circuit.append(cirq.H(probe_q))
        for g in bw:
            r_mat = gens[abs(g)] if g > 0 else gens[abs(g)].conj().T
            circuit.append(cirq.MatrixGate(r_mat, name=f"AnyonR{g}").on(*sys_qs).controlled_by(probe_q))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:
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

    if hp.compute_exact_reference and not is_symbolic and n <= 8 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_knot_reference(params, hp, method=method))

    cirq_plugin = LanguageRegistry.get("cirq")
    optimized = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        optimized,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "cirq_native",
            "invariant_type": params.invariant_type,
            "closure": params.closure,
        },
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
