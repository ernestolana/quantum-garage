"""Native Google Cirq synthesis engine for *Three-Manifold Invariants* (`three_manifold_invariants`).

Synthesizes Heegaard Lickorish interferometers (`ajkr_heegaard_concise`, `heegaard_hadamard_wrt`,
`heegaard_swap_turaev_viro`, `fibonacci_heegaard_compact`), Kirby-color framed-link surgery spin
networks (`gmr_surgery_spin_network`), and $\\mathsf{DQC1}$ mapping-torus circuits (`dqc1_mapping_torus`)
natively in Google Cirq with symbolic ``sympy`` twist-angle and ``TQGSubroutineGate`` support.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.three_manifold_invariants.common import (
    build_kirby_surgery_spin_network_model,
    build_lickorish_generator_unitary,
    build_mc_word_unitary,
    compute_exact_three_manifold_reference,
    enumerate_surface_fusion_basis,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_manifold_method,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.spec import (
    ThreeManifoldHyperparams,
    ThreeManifoldParams,
    estimate_manifold_shot_complexity,
    resolve_manifold_specification,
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
    prep_qc = build_mottonen_prep_circuit(amps, name="KirbyPrep")
    prep_ir = qiskit_to_ir(prep_qc, optimization_level=0)
    circuit.append(ir_to_cirq_ops(prep_ir, list(reversed(sys_qs))))
    for sq, bq in zip(sys_qs, bath_qs):
        circuit.append(cirq.CNOT(sq, bq))


def compile_cirq_three_manifold_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Three-Manifold Invariants* (`three_manifold_invariants`)."""
    import cirq
    import tqg

    params = ThreeManifoldParams.from_dict(config.parameters)
    hp = ThreeManifoldHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_manifold_specification(
        manifold=params.manifold,
        presentation=params.presentation,
        genus=params.genus,
        heegaard_word=params.heegaard_word,
        monodromy_word=params.monodromy_word,
        surgery_braid=params.surgery_braid,
        num_strands=params.num_strands,
        surgery_framings=params.surgery_framings,
        triangulation=params.triangulation,
    )
    method = resolve_auto_manifold_method(params, hp, resolved)
    pres = resolved["presentation"]
    eff_cat = "fibonacci" if method == "fibonacci_heegaard_compact" else params.modular_category

    if params.twist_angle is not None:
        twist_expr: Any = params.twist_angle
    elif hp.symbolic_parameters:
        twist_expr = sp.Symbol("theta", real=True)
    else:
        twist_expr = None

    is_symbolic = isinstance(twist_expr, sp.Basic) and len(twist_expr.free_symbols) > 0
    twist_float = float(twist_expr) if isinstance(twist_expr, (int, float)) else None

    native_cirq_methods = {
        "ajkr_heegaard_concise",
        "fibonacci_heegaard_compact",
        "heegaard_hadamard_wrt",
        "heegaard_swap_turaev_viro",
        "gmr_surgery_spin_network",
    }
    if method not in native_cirq_methods or (is_symbolic and eff_cat not in ("fibonacci", "fib", "so3")):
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
        "manifold_label": resolved["label"],
        "presentation": pres,
        "invariant_type": params.invariant_type,
        "modular_category": eff_cat,
        "root_of_unity_r": params.root_of_unity_r,
        "normalization": params.normalization,
        "quadrature": params.quadrature,
        "shot_complexity_profile": estimate_manifold_shot_complexity(
            presentation=pres,
            genus=int(resolved.get("genus", 1)),
            num_components=len(resolved.get("framings", [1])),
            level_r=params.root_of_unity_r,
            modular_category=eff_cat,
            normalization=params.normalization,
            error_budget=hp.error_budget,
        ),
    }

    if method in ("ajkr_heegaard_concise", "fibonacci_heegaard_compact"):
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states, _, factors = build_mc_word_unitary(
            g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
        )
        dim_h = len(states)
        m_q = max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        tot_q = 1 + m_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]

        if dim_h < (1 << m_q):
            circuit.append(cirq.X.on_each(*sys_qs))
            circuit.append(cirq.H(probe_q))
            for sq in sys_qs:
                circuit.append(cirq.CNOT(probe_q, sq))
            for g_name, pwr, step_u in reversed(factors):
                circuit.append(cirq.MatrixGate(step_u, name=f"{g_name}^{pwr}").on(*sys_qs))
            for sq in sys_qs:
                circuit.append(cirq.CNOT(probe_q, sq))
            diagnostics["control_free_vacuum_anchor"] = True
        else:
            circuit.append(cirq.H(probe_q))
            for g_name, pwr, step_u in reversed(factors):
                circuit.append(cirq.MatrixGate(step_u, name=f"{g_name}^{pwr}").on(*sys_qs).controlled_by(probe_q))
            diagnostics["control_free_vacuum_anchor"] = False

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "heegaard_hadamard_wrt":
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states = enumerate_surface_fusion_basis(g_val, params.root_of_unity_r, eff_cat)
        dim_h = len(states)
        m_q = max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        tot_q = 1 + m_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))

        if is_symbolic:
            _, s_mat = build_lickorish_generator_unitary("S", 1, params.root_of_unity_r, eff_cat)
            for g_name, pwr in reversed(mc_w):
                if g_name == "S":
                    s_pow = np.linalg.matrix_power(s_mat if pwr > 0 else s_mat.conj().T, abs(pwr))
                    circuit.append(cirq.MatrixGate(s_pow, name=f"S^{pwr}").on(*sys_qs).controlled_by(probe_q))
                elif g_name == "a1":
                    alpha = 0.5 * pwr * twist_expr
                    circuit.append(cirq.ZPowGate(exponent=alpha / math.pi).on(probe_q))
                    circuit.append(cirq.rz(alpha).on(sys_qs[0]))
                    circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
                    circuit.append(cirq.rz(-alpha).on(sys_qs[0]))
                    circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
                elif g_name == "b1":
                    alpha = 0.5 * pwr * twist_expr
                    circuit.append(cirq.MatrixGate(s_mat, name="S").on(*sys_qs))
                    circuit.append(cirq.ZPowGate(exponent=alpha / math.pi).on(probe_q))
                    circuit.append(cirq.rz(alpha).on(sys_qs[0]))
                    circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
                    circuit.append(cirq.rz(-alpha).on(sys_qs[0]))
                    circuit.append(cirq.CNOT(probe_q, sys_qs[0]))
                    circuit.append(cirq.MatrixGate(s_mat.conj().T, name="S_dg").on(*sys_qs))
        else:
            _, _, factors = build_mc_word_unitary(
                g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
            )
            for g_name, pwr, step_u in reversed(factors):
                circuit.append(cirq.MatrixGate(step_u, name=f"{g_name}^{pwr}").on(*sys_qs).controlled_by(probe_q))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    elif method == "heegaard_swap_turaev_viro":
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states, _, factors = build_mc_word_unitary(
            g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
        )
        m_q = max(1, int(math.ceil(math.log2(max(2, len(states))))))
        tot_q = 1 + 2 * m_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, s1, s2 = qs[0], qs[1 : 1 + m_q], qs[1 + m_q : 1 + 2 * m_q]
        for g_name, pwr, step_u in reversed(factors):
            circuit.append(cirq.MatrixGate(step_u, name=f"{g_name}^{pwr}").on(*s1))
        circuit.append(cirq.H(probe_q))
        for q1, q2 in zip(s1, s2):
            circuit.append(cirq.CSWAP(probe_q, q1, q2))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:
        # gmr_surgery_spin_network
        bw = resolved["braid_word"]
        n_s = int(resolved["num_strands"])
        fr = resolved["framings"]
        s_model = build_kirby_surgery_spin_network_model(bw, n_s, fr, level_r=params.root_of_unity_r)
        m_q = int(s_model["num_system_qubits"])
        tot_q = 1 + 2 * m_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs, bath_qs = qs[0], qs[1 : 1 + m_q], qs[1 + m_q : 1 + 2 * m_q]
        _prepare_purified_weights_cirq(circuit, sys_qs, bath_qs, s_model["weights"])
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.MatrixGate(s_model["unitary"], name="U_Kirby").on(*sys_qs).controlled_by(probe_q))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q))
        disc_qs = tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else tuple(range(1 + m_q, tot_q))
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_three_manifold_reference(params, hp, method=method))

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
            "presentation": pres,
            "invariant_type": params.invariant_type,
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
