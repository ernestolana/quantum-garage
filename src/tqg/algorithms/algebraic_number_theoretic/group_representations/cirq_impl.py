"""Native Google Cirq synthesis engine for *Matrix Elements and Multiplicity Coefficients
of Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

Synthesizes zero-Toffoli $SO(2m) / \\mathrm{Spin}(2m)$ nearest-neighbor Majorana Givens
networks (`spinor_majorana_pauli_network`, including symbolic ``sympy`` angles) and
Young–Yamanouchi reflection circuits (`young_yamanouchi_direct` for 1D/2D irreps) directly
in Google Cirq, with seamless ``QuantumIRCircuit`` lowering for higher-dimensional Schur,
Beals QFT, and GPE multiplicity circuits.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.group_representations.common import (
    compute_exact_group_rep_reference,
    decompose_so2m_adjacent_givens,
    evaluate_spinor_irrep_matrix,
    generate_standard_young_tableaux,
    young_orthogonal_adjacent_generator,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_group_rep_method,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import (
    GroupRepresentationHyperparams,
    GroupRepresentationParams,
    estimate_group_representation_complexity_profile,
    resolve_group_representation_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def compile_cirq_group_representations(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Group Representations*."""
    import cirq
    import tqg

    params = GroupRepresentationParams.from_dict(config.parameters)
    hp = GroupRepresentationHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_group_representation_specification(
        params.instance,
        problem_type=params.problem_type,
        partition=params.partition,
        second_partition=params.second_partition,
        third_partition=params.third_partition,
        permutation=params.permutation,
        lie_rank_d=params.lie_rank_d,
        unitary_matrix=params.unitary_matrix,
        orthogonal_dim=params.orthogonal_dim,
        skew_generator=params.skew_generator,
        spinor_chirality=params.spinor_chirality,
        alternating_branch=params.alternating_branch,
        wedge_degree_k=params.wedge_degree_k,
        row_index=params.row_index,
        col_index=params.col_index,
    )
    method = resolve_auto_group_rep_method(params, hp, resolved)
    pt = resolved["problem_type"]

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else params.evaluation_angle)
    )

    native_cirq_ok = (
        (method == "spinor_majorana_pauli_network" and pt == "orthogonal_spinor_element")
        or (
            method == "young_yamanouchi_direct"
            and pt == "symmetric_irrep_element"
            and int(resolved["irrep_dimension"]) <= 2
            and not is_symbolic
        )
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
        "instance_label": resolved["label"],
        "problem_type": pt,
        "group_family": resolved["group_family"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_group_representation_complexity_profile(resolved, hp.error_budget),
    }
    rescaling_factor = 1.0
    extra_phase = 1.0 + 0.0j
    output_encoding = "hadamard_overlap"

    if method == "spinor_majorana_pauli_network":
        m_q = int(resolved["num_spinor_qubits"])
        chir = int(resolved["spinor_chirality"])
        x_mat = np.asarray(resolved["skew_generator"], dtype=float)
        sp_info = evaluate_spinor_irrep_matrix(x_mat, spinor_chirality=chir)
        basis_bits = sp_info["basis_bitstrings"]
        r_fock = basis_bits[int(resolved["row_index"])]
        c_fock = basis_bits[int(resolved["col_index"])]

        tot_q = 1 + m_q
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1:]

        circuit.append(cirq.H(probe_q))
        for b in range(m_q):
            rb = (r_fock >> (m_q - 1 - b)) & 1
            cb = (c_fock >> (m_q - 1 - b)) & 1
            if rb:
                circuit.append(cirq.X(sys_qs[b]))
            if rb ^ cb:
                circuit.append(cirq.CNOT(probe_q, sys_qs[b]))

        scale_num = float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0
        giv = decompose_so2m_adjacent_givens(x_mat, angle_scale=scale_num)
        if giv["branch_sign"] < 0.0 and not is_symbolic:
            extra_phase = -1.0 + 0.0j

        for p_plane, base_ang in giv["circuit_planes"]:
            ang_expr: Any = (base_ang * sym_theta) if is_symbolic else base_ang
            half_ang = 0.5 * ang_expr
            q_idx = p_plane // 2
            if p_plane % 2 == 0:
                qw = sys_qs[q_idx]
                circuit.append(cirq.rz(-half_ang).on(qw))
                circuit.append(cirq.CNOT(probe_q, qw))
                circuit.append(cirq.rz(half_ang).on(qw))
                circuit.append(cirq.CNOT(probe_q, qw))
            else:
                q0, q1 = sys_qs[q_idx], sys_qs[q_idx + 1]
                circuit.append([cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1)])
                circuit.append(cirq.rz(-half_ang).on(q1))
                circuit.append(cirq.CNOT(probe_q, q1))
                circuit.append(cirq.rz(half_ang).on(q1))
                circuit.append(cirq.CNOT(probe_q, q1))
                circuit.append([cirq.CNOT(q0, q1), cirq.H(q0), cirq.H(q1)])

        if params.quadrature == "imag":
            circuit.append(cirq.S(probe_q) ** -1)
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())
        diagnostics["givens_plane_gates"] = len(giv["circuit_planes"])
        diagnostics["toffoli_free"] = True
    else:
        # young_yamanouchi_direct for d_ir <= 2
        lam = resolved["partition"]
        syts = generate_standard_young_tableaux(lam)
        d_ir = len(syts)
        cox_word = resolved["permutation_info"]["coxeter_word"]
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])

        tot_q = 2
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_q = qs[0], qs[1]
        circuit.append(cirq.H(probe_q))
        if r_idx & 1:
            circuit.append(cirq.X(sys_q))
        if (r_idx ^ c_idx) & 1:
            circuit.append(cirq.CNOT(probe_q, sys_q))

        if d_ir == 1:
            if len(lam) > 1 and int(resolved["permutation_info"]["sign"]) == -1:
                circuit.append(cirq.Z(probe_q))
        else:
            for r_gen in reversed(cox_word):
                g_mat = young_orthogonal_adjacent_generator(lam, r_gen, syts)
                if float(np.linalg.det(g_mat)) < 0.0:
                    alpha = 2.0 * math.atan2(float(g_mat[0, 1]), float(g_mat[0, 0]))
                    circuit.append(cirq.CZ(probe_q, sys_q))
                    if abs(alpha) > 1e-15:
                        circuit.append([cirq.ry(0.5 * alpha).on(sys_q), cirq.CNOT(probe_q, sys_q), cirq.ry(-0.5 * alpha).on(sys_q), cirq.CNOT(probe_q, sys_q)])
                else:
                    alpha = 2.0 * math.atan2(float(g_mat[1, 0]), float(g_mat[0, 0]))
                    if abs(alpha) > 1e-15:
                        circuit.append([cirq.ry(0.5 * alpha).on(sys_q), cirq.CNOT(probe_q, sys_q), cirq.ry(-0.5 * alpha).on(sys_q), cirq.CNOT(probe_q, sys_q)])

        if params.quadrature == "imag":
            circuit.append(cirq.S(probe_q) ** -1)
        circuit.append(cirq.H(probe_q))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_group_rep_reference(
                params,
                hp,
                resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_phase=extra_phase,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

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
            "problem_type": pt,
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
