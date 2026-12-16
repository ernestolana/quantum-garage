"""Native PennyLane synthesis engine for *Matrix Elements and Multiplicity Coefficients
of Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

Synthesizes differentiable zero-Toffoli $SO(2m) / \\mathrm{Spin}(2m)$ Majorana Givens
networks (`spinor_majorana_pauli_network`) and Young–Yamanouchi reflection circuits
(`young_yamanouchi_direct`) via PennyLane ``PennyLaneOpSpec`` tapes, enabling exact
analytic Parameter-Shift differentiation (``compute_observable_gradients``) with respect
to continuous Lie-group / Coxeter flow angles $\\theta$!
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
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_group_representations(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Group Representations* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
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

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "group_family": resolved["group_family"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_group_representation_complexity_profile(resolved, hp.error_budget),
    }
    rescaling_factor = 1.0
    extra_phase = 1.0 + 0.0j
    output_encoding = "hadamard_overlap"

    if (
        method == "spinor_majorana_pauli_network"
        and pt == "orthogonal_spinor_element"
        and config.compilation.compilation_mode != "resource_only"
    ):
        m_q = int(resolved["num_spinor_qubits"])
        chir = int(resolved["spinor_chirality"])
        x_mat = np.asarray(resolved["skew_generator"], dtype=float)
        sp_info = evaluate_spinor_irrep_matrix(x_mat, spinor_chirality=chir)
        basis_bits = sp_info["basis_bitstrings"]
        r_fock = basis_bits[int(resolved["row_index"])]
        c_fock = basis_bits[int(resolved["col_index"])]

        tot_q = 1 + m_q
        probe_w = 0
        sys_w = list(range(1, tot_q))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        for b in range(m_q):
            rb = (r_fock >> (m_q - 1 - b)) & 1
            cb = (c_fock >> (m_q - 1 - b)) & 1
            if rb:
                ops.append(PennyLaneOpSpec("PauliX", (sys_w[b],)))
            if rb ^ cb:
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[b])))

        scale_num = float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0
        giv = decompose_so2m_adjacent_givens(x_mat, angle_scale=scale_num)
        if giv["branch_sign"] < 0.0 and not is_symbolic:
            extra_phase = -1.0 + 0.0j

        for p_plane, base_ang in giv["circuit_planes"]:
            ang_expr: Any = (base_ang * sym_theta) if is_symbolic else base_ang
            half_ang = 0.5 * ang_expr
            q_idx = p_plane // 2
            if p_plane % 2 == 0:
                qw = sys_w[q_idx]
                ops.append(PennyLaneOpSpec("RZ", (qw,), (-half_ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
                ops.append(PennyLaneOpSpec("RZ", (qw,), (half_ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
            else:
                q0, q1 = sys_w[q_idx], sys_w[q_idx + 1]
                ops.append(PennyLaneOpSpec("Hadamard", (q0,)))
                ops.append(PennyLaneOpSpec("Hadamard", (q1,)))
                ops.append(PennyLaneOpSpec("CNOT", (q0, q1)))
                ops.append(PennyLaneOpSpec("RZ", (q1,), (-half_ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, q1)))
                ops.append(PennyLaneOpSpec("RZ", (q1,), (half_ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, q1)))
                ops.append(PennyLaneOpSpec("CNOT", (q0, q1)))
                ops.append(PennyLaneOpSpec("Hadamard", (q0,)))
                ops.append(PennyLaneOpSpec("Hadamard", (q1,)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        diagnostics["givens_plane_gates"] = len(giv["circuit_planes"])
        diagnostics["toffoli_free"] = True

    elif (
        method == "young_yamanouchi_direct"
        and pt == "symmetric_irrep_element"
        and int(resolved["irrep_dimension"]) <= 2
        and config.compilation.compilation_mode != "resource_only"
    ):
        lam = resolved["partition"]
        syts = generate_standard_young_tableaux(lam)
        d_ir = len(syts)
        cox_word = resolved["permutation_info"]["coxeter_word"]
        r_idx, c_idx = int(resolved["row_index"]), int(resolved["col_index"])

        tot_q = 2
        probe_w, sys_q = 0, 1
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        if r_idx & 1:
            ops.append(PennyLaneOpSpec("PauliX", (sys_q,)))
        if (r_idx ^ c_idx) & 1:
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_q)))

        if d_ir == 1:
            if len(lam) > 1 and int(resolved["permutation_info"]["sign"]) == -1:
                ops.append(PennyLaneOpSpec("PauliZ", (probe_w,)))
        elif is_symbolic and sym_theta is not None:
            r_gen = cox_word[0] if cox_word else 1
            g_mat = young_orthogonal_adjacent_generator(lam, r_gen, syts)
            c_z = 0.5 * float(g_mat[0, 0] - g_mat[1, 1])
            c_x = 0.5 * float(g_mat[0, 1] + g_mat[1, 0])
            phi_ax = math.atan2(c_x, c_z)
            half_th = 0.5 * sym_theta
            if abs(phi_ax) > 1e-15:
                ops.append(PennyLaneOpSpec("RY", (sys_q,), (-phi_ax,)))
            ops.append(PennyLaneOpSpec("RZ", (sys_q,), (half_th,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_q)))
            ops.append(PennyLaneOpSpec("RZ", (sys_q,), (-half_th,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_q)))
            if abs(phi_ax) > 1e-15:
                ops.append(PennyLaneOpSpec("RY", (sys_q,), (phi_ax,)))
        else:
            for r_gen in reversed(cox_word):
                g_mat = young_orthogonal_adjacent_generator(lam, r_gen, syts)
                if float(np.linalg.det(g_mat)) < 0.0:
                    alpha = 2.0 * math.atan2(float(g_mat[0, 1]), float(g_mat[0, 0]))
                    ops.append(PennyLaneOpSpec("CZ", (probe_w, sys_q)))
                    if abs(alpha) > 1e-15:
                        ops.append(PennyLaneOpSpec("CRY", (probe_w, sys_q), (alpha,)))
                else:
                    alpha = 2.0 * math.atan2(float(g_mat[1, 0]), float(g_mat[0, 0]))
                    if abs(alpha) > 1e-15:
                        ops.append(PennyLaneOpSpec("CRY", (probe_w, sys_q), (alpha,)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())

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
        extra_phase = complex(
            float(q_sub.diagnostics.get("phase_factor_real", 1.0)),
            float(q_sub.diagnostics.get("phase_factor_imag", 0.0)),
        )
        for k_copy in (
            "partition_catalog",
            "partition_dimensions",
            "target_partition_index",
            "parent_tensor_dimension",
            "target_irrep_dimension",
        ):
            if k_copy in q_sub.diagnostics:
                diagnostics[k_copy] = q_sub.diagnostics[k_copy]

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

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update(
        {
            "method": method,
            "engine": "pennylane_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        }
    )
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
