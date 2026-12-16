"""Native PennyLane synthesis engine for *Zeta Functions* (`zeta_functions`).

Synthesizes differentiable Walsh–Pauli Frobenius cohomology interferometers and
Borwein-accelerated Riemann / Dirichlet Primon evolutions via PennyLane ``PennyLaneOpSpec``
tapes, enabling exact analytic Parameter-Shift differentiation (``compute_observable_gradients``)
with respect to Frobenius spectral scale $\\theta$ or critical-line height $t$!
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
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_probe_controlled_pauli_z_phase_pl(
    ops: list[PennyLaneOpSpec],
    probe_w: int,
    active_wires: Sequence[int],
    gamma_expr: Any,
) -> None:
    if not active_wires:
        return
    tq = active_wires[-1]
    for w in active_wires[:-1]:
        ops.append(PennyLaneOpSpec("CNOT", (w, tq)))
    ops.append(PennyLaneOpSpec("RZ", (tq,), (-gamma_expr,)))
    ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
    ops.append(PennyLaneOpSpec("RZ", (tq,), (gamma_expr,)))
    ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
    for w in reversed(active_wires[:-1]):
        ops.append(PennyLaneOpSpec("CNOT", (w, tq)))


def compile_pennylane_zeta_functions(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Zeta Functions* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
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

    if config.compilation.compilation_mode == "resource_only" or resolved.get("analytical_large_scale"):
        sub_ro = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters=config.hyperparameters,
                compilation=config.compilation,
            )
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="pennylane",
            ir=sub_ro.ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={**sub_ro.diagnostics, "engine": "pennylane_native"},
        )

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "zeta_label": resolved["label"],
        "zeta_type": zt,
        "curve_family": resolved["curve_family"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_zeta_complexity_profile(resolved, hp.error_budget),
    }
    extra_offset = 0.0

    g_cur = int(resolved.get("genus", 1))
    m_riem = int(resolved.get("truncation_qubits", 4))

    if method == "frobenius_unitary_interferometer" and g_cur <= 4:
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        g_i = int(resolved["genus"])
        frob_angles = list(resolved["frobenius_angles"])

        n_coh, walsh_terms = frobenius_walsh_pauli_terms(frob_angles, extension_r=r_i)
        tot_q = 1 + n_coh
        probe_w = 0
        coh_w = list(range(1, tot_q))
        idx_w = coh_w[:-1]
        conj_w = coh_w[-1]

        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        if g_i >= 1:
            if len(idx_w) == 1:
                ops.append(PennyLaneOpSpec("Hadamard", (idx_w[0],)))
            elif len(idx_w) == 2:
                if g_i == 4:
                    ops.append(PennyLaneOpSpec("Hadamard", (idx_w[0],)))
                    ops.append(PennyLaneOpSpec("Hadamard", (idx_w[1],)))
                elif g_i == 3:
                    ops.append(PennyLaneOpSpec("RY", (idx_w[0],), (2.0 * math.acos(math.sqrt(2.0 / 3.0)),)))
                    ops.append(PennyLaneOpSpec("PauliX", (idx_w[0],)))
                    ops.append(PennyLaneOpSpec("RY", (idx_w[1],), (0.25 * math.pi,)))
                    ops.append(PennyLaneOpSpec("CNOT", (idx_w[0], idx_w[1])))
                    ops.append(PennyLaneOpSpec("RY", (idx_w[1],), (-0.25 * math.pi,)))
                    ops.append(PennyLaneOpSpec("PauliX", (idx_w[0],)))
            ops.append(PennyLaneOpSpec("Hadamard", (conj_w,)))
            scale_expr: Any = (
                sym_theta
                if is_symbolic
                else (float(params.evaluation_angle) if params.evaluation_angle is not None else 1.0)
            )
            for rel_wires, coeff in walsh_terms:
                phys_w = [coh_w[rw] for rw in rel_wires]
                _append_probe_controlled_pauli_z_phase_pl(ops, probe_w, phys_w, coeff * scale_expr)
        else:
            ops.append(PennyLaneOpSpec("Hadamard", (conj_w,)))
            ops.append(PennyLaneOpSpec("CZ", (probe_w, conj_w)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        extra_offset = float(q_i**r_i + 1)
        rescaling_factor = float(2.0 * max(1, g_i) * (float(q_i) ** (0.5 * float(r_i)))) if g_i > 0 else 1.0
        output_encoding = "frobenius_trace_overlap"
        diagnostics["zero_toffoli_walsh_pauli"] = True
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    elif method == "riemann_dirichlet_eta_lcu" and m_riem == 1:
        s_c = complex(resolved["s_param"])
        sigma = float(s_c.real)
        t_imag_default = float(s_c.imag)
        weights = borwein_dirichlet_eta_weights(2) if hp.use_borwein_acceleration else [1.0, 1.0]
        p_weights = np.array([weights[k] * ((k + 1) ** (-sigma)) for k in range(2)], dtype=float)
        w_norm = float(np.sum(p_weights))
        amps = np.sqrt(p_weights / max(w_norm, 1e-30))

        tot_q = 2
        probe_w, sys_w0 = 0, 1
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        ops.append(PennyLaneOpSpec("RY", (sys_w0,), (2.0 * math.atan2(float(amps[1]), float(amps[0])),)))
        ops.append(PennyLaneOpSpec("CZ", (probe_w, sys_w0)))

        t_expr = (
            sym_theta
            if is_symbolic
            else (float(params.evaluation_angle) if params.evaluation_angle is not None else t_imag_default)
        )
        hat_phi = walsh_hadamard_1d([0.0, -math.log(2.0)])
        ops.append(PennyLaneOpSpec("RZ", (probe_w,), (hat_phi[0] * t_expr,)))
        _append_probe_controlled_pauli_z_phase_pl(ops, probe_w, [sys_w0], hat_phi[1] * t_expr)

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = w_norm
        output_encoding = "dirichlet_eta_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())

    else:
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters={**config.parameters, "num_ctrl_qubits": 0},
                hyperparameters={**config.hyperparameters, "compute_exact_reference": False},
                compilation=config.compilation,
            )
        )
        ops = ir_to_pennylane_specs(q_sub.ir)
        global_phase = q_sub.ir.global_phase
        tot_q = q_sub.num_qubits
        data_qs = q_sub.ir.data_qubits
        ancilla_contract = q_sub.ir.ancilla_contract
        rescaling_factor = float(q_sub.diagnostics.get("rescaling_factor", 1.0))
        extra_offset = float(q_sub.diagnostics.get("constant_offset", 0.0))
        output_encoding = str(q_sub.diagnostics.get("output_encoding", "frobenius_trace_overlap"))
        for k_diag in ("hsp_bits_per_factor", "num_jacobian_factors", "jacobian_invariant_factors", "qpe_ancillas", "qae_phase_ancillas"):
            if k_diag in q_sub.diagnostics:
                diagnostics[k_diag] = q_sub.diagnostics[k_diag]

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
            "zeta_type": zt,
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
