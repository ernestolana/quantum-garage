"""Native Google Cirq synthesis engine for *Partition Functions* (`partition_functions`).

Synthesizes complex-temperature IQP Ising interferometers (`iqp_complex_ising`, including symbolic
``sympy`` parameters), control-free eigenstate-anchored Van den Nest circuits (`vdn_cluster_spin`),
Arad–Landau tensor-network contractions (`tensor_network_contraction`), and Gauss-sum cyclotomic
Potts circuits (`gauss_sum_iccc_potts`) natively in Google Cirq with ``TQGSubroutineGate`` support.
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.partition_functions.common import (
    build_tensor_network_contraction_model,
    compute_exact_partition_reference,
)
from tqg.algorithms.approximation_simulation.partition_functions.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_partition_method,
)
from tqg.algorithms.approximation_simulation.partition_functions.spec import (
    PartitionFunctionHyperparams,
    PartitionFunctionParams,
    estimate_partition_complexity_profile,
    resolve_partition_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_prep_cirq(circuit: Any, sys_qs: list[Any], amps_big: np.ndarray, name: str = "Prep") -> None:
    prep_qc = build_mottonen_prep_circuit(amps_big, name=name)
    prep_ir = qiskit_to_ir(prep_qc, optimization_level=0)
    circuit.append(ir_to_cirq_ops(prep_ir, list(reversed(sys_qs))))


def compile_cirq_partition_functions(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Partition Functions* (`partition_functions`)."""
    import cirq
    import tqg

    params = PartitionFunctionParams.from_dict(config.parameters)
    hp = PartitionFunctionHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_partition_specification(
        params.model,
        model_type=params.model_type,
        hamiltonian=params.hamiltonian,
        graph=params.graph,
        ising_couplings=params.ising_couplings,
        local_fields=params.local_fields,
        num_spins=params.num_spins,
        potts_q=params.potts_q,
        prime_q=params.prime_q,
        gauss_multiplier_a=params.gauss_multiplier_a,
        gauss_shift_b=params.gauss_shift_b,
        parity_matrix_a=params.parity_matrix_a,
        quadratic_matrix_b=params.quadratic_matrix_b,
    )
    method = resolve_auto_partition_method(params, hp, resolved)
    m_type = resolved["model_type"]

    is_symbolic = (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0) or hp.symbolic_parameters
    sym_expr: Any = (
        params.beta
        if (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0)
        else (sp.Symbol("gamma", real=True) if hp.symbolic_parameters else None)
    )
    b_c = 1.0j if is_symbolic else complex(params.beta)
    pure_imag = is_symbolic or (abs(b_c.real) < 1e-12)

    native_cirq_ok = (
        (method == "iqp_complex_ising" and "edges" in resolved and pure_imag)
        or (method == "vdn_cluster_spin" and "edges" in resolved and pure_imag and not is_symbolic)
        or (method == "tensor_network_contraction" and m_type in ("classical_ising", "potts_tutte") and not is_symbolic)
        or (method == "gauss_sum_iccc_potts" and not is_symbolic)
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
        "model_label": resolved["label"],
        "model_type": m_type,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_partition_complexity_profile(resolved, b_c, hp.error_budget),
    }

    if method == "iqp_complex_ising":
        n_v = int(resolved["num_vertices"])
        edges_i = resolved["edges"]
        fields_i = resolved.get("fields", {})
        c0_i = float(resolved.get("constant", 0.0))
        gamma_val: Any = sym_expr if is_symbolic else float(b_c.imag)

        tot_q = 1 + n_v
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H.on_each(*sys_qs))
        circuit.append(cirq.H(probe_q))

        if abs(c0_i) > 1e-15:
            circuit.append(cirq.ZPowGate(exponent=(-c0_i * gamma_val) / math.pi).on(probe_q))
        for v_idx, h_v in sorted(fields_i.items()):
            if abs(h_v) > 1e-15:
                ang = h_v * gamma_val
                qv = sys_qs[int(v_idx)]
                circuit.append(cirq.rz(ang).on(qv))
                circuit.append(cirq.CNOT(probe_q, qv))
                circuit.append(cirq.rz(-ang).on(qv))
                circuit.append(cirq.CNOT(probe_q, qv))
        for u_i, v_i, j_w in edges_i:
            if abs(j_w) > 1e-15:
                ang = j_w * gamma_val
                qu, qv = sys_qs[int(u_i)], sys_qs[int(v_i)]
                circuit.append(cirq.CNOT(qu, qv))
                circuit.append(cirq.rz(ang).on(qv))
                circuit.append(cirq.CNOT(probe_q, qv))
                circuit.append(cirq.rz(-ang).on(qv))
                circuit.append(cirq.CNOT(probe_q, qv))
                circuit.append(cirq.CNOT(qu, qv))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = float(1 << n_v)
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    elif method == "vdn_cluster_spin":
        n_v = int(resolved["num_vertices"])
        edges_i = resolved["edges"]
        fields_i = resolved.get("fields", {})
        c0_i = float(resolved.get("constant", 0.0))
        gamma_f = float(b_c.imag)
        e0_all_up = c0_i + sum(w for _, _, w in edges_i) + sum(fields_i.values())

        tot_q = 1 + n_v
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))
        for qv in sys_qs:
            circuit.append(cirq.H(qv).controlled_by(probe_q))
        if abs(e0_all_up * gamma_f) > 1e-15:
            circuit.append(cirq.ZPowGate(exponent=(-gamma_f * e0_all_up) / math.pi).on(probe_q))
        for v_idx, h_v in sorted(fields_i.items()):
            if abs(h_v * gamma_f) > 1e-15:
                circuit.append(cirq.rz(2.0 * gamma_f * h_v).on(sys_qs[int(v_idx)]))
        for u_i, v_i, j_w in edges_i:
            if abs(j_w * gamma_f) > 1e-15:
                qu, qv = sys_qs[int(u_i)], sys_qs[int(v_i)]
                circuit.append(cirq.CNOT(qu, qv))
                circuit.append(cirq.rz(2.0 * gamma_f * j_w).on(qv))
                circuit.append(cirq.CNOT(qu, qv))
        for qv in sys_qs:
            circuit.append(cirq.H(qv).controlled_by(probe_q))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        diagnostics["control_free_edge_evolution"] = True
        rescaling_factor = float(1 << n_v)
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    elif method == "tensor_network_contraction":
        tn_m = build_tensor_network_contraction_model(resolved, beta=b_c, potts_coupling=params.potts_coupling)
        m_tn = int(tn_m["num_tn_qubits"])
        tot_q = 1 + m_tn
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.MatrixGate(tn_m["unitary"], name="U_TN").on(*sys_qs).controlled_by(probe_q))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = float(tn_m["operator_norm_scale"])
        output_encoding = "hadamard_overlap"
        diagnostics["tn_max_frontier_width"] = int(tn_m["max_frontier_width"])
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    else:
        # gauss_sum_iccc_potts
        q_p = int(resolved.get("prime_q", params.prime_q))
        c_prod = (int(resolved.get("gauss_multiplier_a", params.gauss_multiplier_a)) * int(resolved.get("gauss_shift_b", params.gauss_shift_b))) % q_p
        if c_prod == 0:
            c_prod = 1
        m_q = max(1, int(math.ceil(math.log2(q_p))))
        tot_q = 1 + m_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        amps_q = np.zeros(1 << m_q, dtype=float)
        amps_q[:q_p] = 1.0 / math.sqrt(q_p)
        _append_prep_cirq(circuit, sys_qs, amps_q, name=f"Unif_F{q_p}")
        diag_angles = [0.0] * (1 << m_q) + [
            (2.0 * math.pi * ((c_prod * z * z) % q_p) / q_p) if z < q_p else 0.0
            for z in range(1 << m_q)
        ]
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.DiagonalGate(diag_angles).on(probe_q, *sys_qs))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = math.sqrt(float(q_p))
        output_encoding = "gauss_sum_iccc"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_partition_reference(
                params,
                hp,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding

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
            "model_type": m_type,
            "output_encoding": output_encoding,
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
