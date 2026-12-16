"""Native Google Cirq synthesis engine for *Weight Enumerators* (`weight_enumerators`).

Synthesizes Knill–Laflamme Pauli-rotation QWGT networks (`knill_laflamme_pauli_network`,
including symbolic ``sympy`` angles), control-free Clifford-bias QWGT interferometers
(`qwgt_control_free_clifford`), and transversal Bell quantum weight-enumerator circuits
(`transversal_bell_shadow` on CSS & graph codes) natively in Google Cirq with
``TQGSubroutineGate`` support.
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.weight_enumerators.common import (
    compute_exact_weight_enumerator_reference,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_weight_enumerator_method,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
    WeightEnumeratorHyperparams,
    WeightEnumeratorParams,
    estimate_weight_enumerator_complexity_profile,
    resolve_weight_enumerator_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry
from tqg.qec import QECStabilizerCode, _gf2_rref


def compile_cirq_weight_enumerators(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Weight Enumerators* (`weight_enumerators`)."""
    import cirq
    import tqg

    params = WeightEnumeratorParams.from_dict(config.parameters)
    hp = WeightEnumeratorHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_weight_enumerator_specification(
        params.code,
        enumerator_type=params.enumerator_type,
        parity_matrix_a=params.parity_matrix_a,
        generator_matrix_g=params.generator_matrix_g,
        quadratic_matrix_b=params.quadratic_matrix_b,
        graph=params.graph,
        stabilizers=params.stabilizers,
        field_q=params.field_q,
        extension_k=params.extension_k,
        index_n=params.index_n,
    )
    method = resolve_auto_weight_enumerator_method(params, hp, resolved)
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    xc, yc = complex(params.x_var), complex(params.y_var)
    both_real = abs(xc.imag) < 1e-12 and abs(yc.imag) < 1e-12

    native_cirq_ok = (
        (method == "knill_laflamme_pauli_network" and resolved.get("has_unit_diagonal") and (both_real or is_symbolic))
        or (method == "qwgt_control_free_clifford")
        or (method == "transversal_bell_shadow" and ("qec_code" in resolved or "graph_edges" in resolved) and not is_symbolic)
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
        "code_label": resolved["label"],
        "code_family": fam,
        "enumerator_type": et,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_weight_enumerator_complexity_profile(resolved, xc, yc, hp.error_budget),
    }
    extra_phase = 1.0 + 0.0j

    if method == "knill_laflamme_pauli_network":
        a_mat = np.asarray(resolved["parity_matrix_a"], dtype=int) % 2
        n_c = int(a_mat.shape[1])
        if is_symbolic:
            theta_val: Any = sym_theta
            norm_xy = 1.0
        else:
            xr, yr = float(xc.real), float(yc.real)
            norm_xy = math.hypot(xr, yr)
            if yr < 0.0:
                xr, yr = -xr, -yr
                if n_c % 2 == 1:
                    extra_phase = -1.0 + 0.0j
            theta_val = 2.0 * math.atan2(xr, yr)

        tot_q = 1 + n_c
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))

        h0 = np.eye(n_c, dtype=int)
        for m_step in range(n_c):
            active: list[tuple[Any, str]] = []
            n_y = 0
            for idx_q in range(n_c):
                u_b, v_b = int(h0[idx_q, m_step]), int(a_mat[idx_q, m_step])
                if u_b == 0 and v_b == 1:
                    active.append((sys_qs[idx_q], "X"))
                elif u_b == 1 and v_b == 0:
                    active.append((sys_qs[idx_q], "Z"))
                elif u_b == 1 and v_b == 1:
                    active.append((sys_qs[idx_q], "Y"))
                    n_y += 1
            sign_y = 1.0 if (n_y % 4 == 1) else -1.0
            half_ang = 0.5 * sign_y * theta_val
            for qw, sym in active:
                if sym == "X":
                    circuit.append(cirq.H(qw))
                elif sym == "Y":
                    circuit.append((cirq.S**-1).on(qw))
                    circuit.append(cirq.H(qw))
            tq = active[-1][0]
            for qw, _ in active[:-1]:
                circuit.append(cirq.CNOT(qw, tq))
            circuit.append(cirq.rz(half_ang).on(tq))
            circuit.append(cirq.CNOT(probe_q, tq))
            circuit.append(cirq.rz(-half_ang).on(tq))
            circuit.append(cirq.CNOT(probe_q, tq))
            for qw, _ in reversed(active[:-1]):
                circuit.append(cirq.CNOT(qw, tq))
            for qw, sym in active:
                if sym == "X":
                    circuit.append(cirq.H(qw))
                elif sym == "Y":
                    circuit.append(cirq.H(qw))
                    circuit.append(cirq.S(qw))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = float(norm_xy**n_c)
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    elif method == "qwgt_control_free_clifford":
        g_mat = np.asarray(resolved["generator_matrix_g"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_g, piv_cols = _gf2_rref(g_mat)
        k_dim = len(piv_cols)
        rref_g = rref_g[:k_dim]
        b_mat = resolved.get("quadratic_matrix_b")

        tot_q = 1 + n_c
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))
        for pc in piv_cols:
            circuit.append(cirq.H(sys_qs[pc]).controlled_by(probe_q))
        for r_idx, pc in enumerate(piv_cols):
            for col in range(n_c):
                if col != pc and rref_g[r_idx, col]:
                    circuit.append(cirq.CNOT(sys_qs[pc], sys_qs[col]))
        if b_mat is not None:
            b_arr = np.asarray(b_mat, dtype=int) % 2
            for i in range(n_c):
                if b_arr[i, i] % 2 == 1:
                    circuit.append(cirq.Z(sys_qs[i]))
                for j in range(i + 1, n_c):
                    if (b_arr[i, j] + b_arr[j, i]) % 2 == 1:
                        circuit.append(cirq.CZ(sys_qs[i], sys_qs[j]))

        if is_symbolic:
            half_th = 0.5 * sym_theta
            for qw in sys_qs:
                circuit.append(cirq.ry(-half_th).on(qw))
                circuit.append(cirq.CNOT(probe_q, qw))
                circuit.append(cirq.ry(half_th).on(qw))
                circuit.append(cirq.CNOT(probe_q, qw))
            norm_xy = 1.0
        else:
            norm_xy = math.sqrt(max(1e-30, abs(xc) ** 2 + abs(yc) ** 2))
            phi_y = cmath.phase(yc) if abs(yc) > 1e-15 else 0.0
            phi_x = cmath.phase(xc) if abs(xc) > 1e-15 else 0.0
            theta_b = 2.0 * math.atan2(abs(xc), abs(yc))
            if abs(n_c * phi_y) > 1e-15:
                circuit.append(cirq.ZPowGate(exponent=(n_c * phi_y) / math.pi).on(probe_q))
            if abs(phi_x - phi_y) > 1e-15:
                for qw in sys_qs:
                    circuit.append(cirq.ZPowGate(exponent=(phi_x - phi_y) / math.pi).on(qw))
            if abs(theta_b) > 1e-15:
                for qw in sys_qs:
                    circuit.append(cirq.ry(-0.5 * theta_b).on(qw))
                    circuit.append(cirq.CNOT(probe_q, qw))
                    circuit.append(cirq.ry(0.5 * theta_b).on(qw))
                    circuit.append(cirq.CNOT(probe_q, qw))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        diagnostics["control_free_code_and_quadratic"] = True
        rescaling_factor = float((2.0 ** (0.5 * k_dim)) * (norm_xy**n_c))
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    else:
        # transversal_bell_shadow on CSS / graph code
        n_q = int(resolved["num_qubits"])
        k_log = int(resolved["num_logical_qubits"])
        tot_q = 2 * (n_q + k_log)
        qs = list(cirq.LineQubit.range(tot_q))
        copy_a = qs[:n_q]
        copy_b = qs[n_q : 2 * n_q]
        ref_a = qs[2 * n_q : 2 * n_q + k_log]
        ref_b = qs[2 * n_q + k_log :]

        def _prep_cirq_copy(c_qs: list[Any], r_qs: list[Any]) -> None:
            if "qec_code" in resolved:
                qec_c: QECStabilizerCode = resolved["qec_code"]
                rref_hx, pivs = _gf2_rref(qec_c.hx)
                rx = len(pivs)
                rref_hx = rref_hx[:rx]
                lx = qec_c.lx
                lx_clean = (lx ^ ((lx[:, pivs] @ rref_hx) & 1)) & 1 if (rx > 0 and lx.shape[0] > 0) else lx.copy()
                for r_i, rw in enumerate(r_qs):
                    circuit.append(cirq.H(rw))
                    for col in range(qec_c.num_physical_qubits):
                        if lx_clean[r_i, col]:
                            circuit.append(cirq.CNOT(rw, c_qs[col]))
                for idx_r, pc in enumerate(pivs):
                    circuit.append(cirq.H(c_qs[pc]))
                    for col in range(qec_c.num_physical_qubits):
                        if col != pc and rref_hx[idx_r, col]:
                            circuit.append(cirq.CNOT(c_qs[pc], c_qs[col]))
            else:
                circuit.append(cirq.H.on_each(*c_qs))
                for u, v in resolved["graph_edges"]:
                    circuit.append(cirq.CZ(c_qs[int(u)], c_qs[int(v)]))

        _prep_cirq_copy(copy_a, ref_a)
        _prep_cirq_copy(copy_b, ref_b)
        for j in range(n_q):
            circuit.append(cirq.CNOT(copy_a[j], copy_b[j]))
            circuit.append(cirq.H(copy_a[j]))

        rescaling_factor = float((1 << n_q) * (1 << k_log))
        output_encoding = "transversal_bell_shadow"
        diagnostics["num_code_qubits"] = n_q
        diagnostics["code_subspace_dim"] = 1 << k_log
        diagnostics["swap_ancilla_free"] = True
        data_qs = tuple(range(2 * n_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(2 * n_q, tot_q)))

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_weight_enumerator_reference(
                params,
                hp,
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
            "enumerator_type": et,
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
