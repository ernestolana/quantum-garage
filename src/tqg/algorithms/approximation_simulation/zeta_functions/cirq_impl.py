"""Native Google Cirq synthesis engine for *Zeta Functions* (`zeta_functions`).

Synthesizes zero-Toffoli Walsh–Pauli Frobenius cohomology interferometers
(``frobenius_unitary_interferometer``, including symbolic ``SymPy`` angles),
Borwein-accelerated Riemann / Dirichlet Primon evolutions (``riemann_dirichlet_eta_lcu``,
including symbolic ``SymPy`` critical-line parameter $t$), and dyadic Kedlaya Jacobian HSP
circuits natively in Google Cirq with ``TQGSubroutineGate`` support.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.zeta_functions.common import (
    borwein_dirichlet_eta_weights,
    compute_exact_zeta_reference,
    frobenius_walsh_pauli_terms,
    walsh_hadamard_1d,
)
from tqg.algorithms.approximation_simulation.zeta_functions.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_zeta_method,
)
from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
    ZetaFunctionHyperparams,
    ZetaFunctionParams,
    estimate_zeta_complexity_profile,
    resolve_zeta_function_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_probe_controlled_pauli_z_phase_cirq(
    circuit: Any,
    cirq_mod: Any,
    probe_q: Any,
    active_qs: Sequence[Any],
    gamma_expr: Any,
) -> None:
    if not active_qs:
        return
    tq = active_qs[-1]
    for w in active_qs[:-1]:
        circuit.append(cirq_mod.CNOT(w, tq))
    circuit.append(cirq_mod.rz(-gamma_expr).on(tq))
    circuit.append(cirq_mod.CNOT(probe_q, tq))
    circuit.append(cirq_mod.rz(gamma_expr).on(tq))
    circuit.append(cirq_mod.CNOT(probe_q, tq))
    for w in reversed(active_qs[:-1]):
        circuit.append(cirq_mod.CNOT(w, tq))


def compile_cirq_zeta_functions(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Zeta Functions* (`zeta_functions`)."""
    import cirq
    import tqg

    params = ZetaFunctionParams.from_dict(config.parameters)
    hp = ZetaFunctionHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_zeta_function_specification(
        params.curve,
        zeta_type=params.zeta_type,
        field_p=params.field_p,
        field_power_a=params.field_power_a,
        extension_r=params.extension_r,
        genus=params.genus,
        degree_d=params.degree_d,
        weierstrass_coeffs=params.weierstrass_coeffs,
        fermat_coeffs=params.fermat_coeffs,
        plane_monomials=params.plane_monomials,
        weil_coefficients=params.weil_coefficients,
        graph_edges=params.graph_edges,
        num_vertices=params.num_vertices,
        zeta_variable_t=params.zeta_variable_t,
        s_param=params.s_param,
        truncation_qubits=params.truncation_qubits,
    )
    method = resolve_auto_zeta_method(params, hp, resolved)
    zt = resolved["zeta_type"]

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    g_cur = int(resolved.get("genus", 1))
    m_riem = int(resolved.get("truncation_qubits", 4))
    native_cirq_ok = (
        not resolved.get("analytical_large_scale")
        and config.compilation.compilation_mode != "resource_only"
        and params.num_ctrl_qubits == 0
        and (
            (method == "frobenius_unitary_interferometer" and (g_cur <= 4))
            or (method == "riemann_dirichlet_eta_lcu" and m_riem == 1)
        )
    )

    if not native_cirq_ok:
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
        if config.compilation.compilation_mode == "resource_only" or resolved.get("analytical_large_scale"):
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
        "zeta_label": resolved["label"],
        "zeta_type": zt,
        "curve_family": resolved["curve_family"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_zeta_complexity_profile(resolved, hp.error_budget),
    }
    extra_offset = 0.0

    if method == "frobenius_unitary_interferometer":
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        g_i = int(resolved["genus"])
        frob_angles = list(resolved["frobenius_angles"])

        n_coh, walsh_terms = frobenius_walsh_pauli_terms(frob_angles, extension_r=r_i)
        tot_q = 1 + n_coh
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        coh_qs = qs[1:]
        idx_qs = coh_qs[:-1]
        conj_q = coh_qs[-1]

        circuit.append(cirq.H(probe_q))
        if g_i >= 1:
            if len(idx_qs) == 1:
                circuit.append(cirq.H(idx_qs[0]))
            elif len(idx_qs) == 2:
                if g_i == 4:
                    circuit.append([cirq.H(idx_qs[0]), cirq.H(idx_qs[1])])
                elif g_i == 3:
                    circuit.append(cirq.ry(2.0 * math.acos(math.sqrt(2.0 / 3.0))).on(idx_qs[0]))
                    circuit.append(cirq.X(idx_qs[0]))
                    circuit.append(cirq.ry(0.25 * math.pi).on(idx_qs[1]))
                    circuit.append(cirq.CNOT(idx_qs[0], idx_qs[1]))
                    circuit.append(cirq.ry(-0.25 * math.pi).on(idx_qs[1]))
                    circuit.append(cirq.X(idx_qs[0]))
            circuit.append(cirq.H(conj_q))
            scale_expr: Any = (
                sym_theta
                if is_symbolic
                else (float(params.evaluation_angle) if params.evaluation_angle is not None else 1.0)
            )
            for rel_wires, coeff in walsh_terms:
                phys_qs = [coh_qs[rw] for rw in rel_wires]
                _append_probe_controlled_pauli_z_phase_cirq(circuit, cirq, probe_q, phys_qs, coeff * scale_expr)
        else:
            circuit.append([cirq.H(conj_q), cirq.CZ(probe_q, conj_q)])

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        extra_offset = float(q_i**r_i + 1)
        rescaling_factor = float(2.0 * max(1, g_i) * (float(q_i) ** (0.5 * float(r_i)))) if g_i > 0 else 1.0
        output_encoding = "frobenius_trace_overlap"
        diagnostics["zero_toffoli_walsh_pauli"] = True
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    else:
        # riemann_dirichlet_eta_lcu (1-qubit system m_riem == 1)
        s_c = complex(resolved["s_param"])
        sigma = float(s_c.real)
        t_imag_default = float(s_c.imag)
        weights = borwein_dirichlet_eta_weights(2) if hp.use_borwein_acceleration else [1.0, 1.0]
        p_weights = np.array([weights[k] * ((k + 1) ** (-sigma)) for k in range(2)], dtype=float)
        w_norm = float(np.sum(p_weights))
        amps = np.sqrt(p_weights / max(w_norm, 1e-30))
        tot_q = 2
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.ry(2.0 * math.atan2(float(amps[1]), float(amps[0]))).on(sys_q))
        circuit.append(cirq.CZ(probe_q, sys_q))

        t_expr = (
            sym_theta
            if is_symbolic
            else (float(params.evaluation_angle) if params.evaluation_angle is not None else t_imag_default)
        )
        hat_phi = walsh_hadamard_1d([0.0, -math.log(2.0)])
        circuit.append(cirq.rz(hat_phi[0] * t_expr).on(probe_q))
        _append_probe_controlled_pauli_z_phase_cirq(circuit, cirq, probe_q, [sys_q], hat_phi[1] * t_expr)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = w_norm
        output_encoding = "dirichlet_eta_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_zeta_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_offset=extra_offset,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["constant_offset"] = float(extra_offset)
        diagnostics["output_encoding"] = output_encoding

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir_c = cirq_to_ir(
        opt_c,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "cirq_native",
            "zeta_type": zt,
            "output_encoding": output_encoding,
        },
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="cirq",
        ir=ir_c,
        native_artifact=opt_c,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
