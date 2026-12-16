"""Native PennyLane synthesis engine for *Electrical Resistance* (`electrical_resistance`).

Synthesizes differentiable Kron Schur-complement 2-terminal interferometers, Walsh–Hadamard
Cayley/hypercube propagators, and Pauli Laplacian propagators natively via PennyLane
``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift differentiation
(``compute_observable_gradients``) with respect to evaluation angle $\\theta$ to extract
Laplacian Dirichlet energy moments!
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.oracular.electrical_resistance.common import (
    compute_exact_electrical_resistance_reference,
    kron_schur_complement_reduction,
)
from tqg.algorithms.oracular.electrical_resistance.qiskit_impl import (
    ALGO_SLUG,
    _build_laplacian_matrix_and_vectors,
    resolve_auto_electrical_resistance_method,
)
from tqg.algorithms.oracular.electrical_resistance.spec import (
    ElectricalResistanceHyperparams,
    ElectricalResistanceParams,
    estimate_electrical_resistance_complexity_profile,
    resolve_electrical_resistance_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_cphase_pl(ops: list[PennyLaneOpSpec], ctrl_w: int, targ_w: int, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    ops.append(PennyLaneOpSpec("RZ", (ctrl_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (-half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))


def _append_dipole_pl(ops: list[PennyLaneOpSpec], v_wires: Sequence[int], s_v: int, t_v: int) -> None:
    q = len(v_wires)
    diff = int(s_v) ^ int(t_v)
    diff_bits = [b for b in range(q) if (diff >> (q - 1 - b)) & 1]
    if not diff_bits:
        return
    b0 = diff_bits[0]
    ops.append(PennyLaneOpSpec("PauliX", (v_wires[b0],)))
    ops.append(PennyLaneOpSpec("Hadamard", (v_wires[b0],)))
    for b in diff_bits[1:]:
        ops.append(PennyLaneOpSpec("CNOT", (v_wires[b0], v_wires[b])))
    for b in range(q):
        if (int(s_v) >> (q - 1 - b)) & 1:
            ops.append(PennyLaneOpSpec("PauliX", (v_wires[b],)))


def compile_pennylane_electrical_resistance(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Electrical Resistance* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = ElectricalResistanceParams.from_dict(config.parameters)
    hp = ElectricalResistanceHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_electrical_resistance_specification(
        params.network,
        problem_type=params.problem_type,
        num_vertices=params.num_vertices,
        edges=params.edges,
        source_vertex=params.source_vertex,
        target_vertex=params.target_vertex,
        probe_vertices=params.probe_vertices,
        probe_edge=params.probe_edge,
        external_current=params.external_current,
        cayley_dimension_q=params.cayley_dimension_q,
        generator_resistances=params.generator_resistances,
    )
    method = resolve_auto_electrical_resistance_method(params, hp, resolved)
    fam = str(resolved["network_family"])
    pt = str(resolved["problem_type"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    has_angle = is_symbolic or (params.evaluation_angle is not None)

    native_pl_ok = (
        method == "series_parallel_star_mesh_reducer"
        or (method == "cayley_hypercube_fourier_circuit" and has_angle and "cayley_dimension_q" in resolved)
        or (method == "heat_kernel_integrated_propagator" and has_angle and resolved.get("edges") is not None)
    ) and params.num_ctrl_qubits == 0 and config.compilation.compilation_mode != "resource_only"

    if not native_pl_ok:
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters=config.hyperparameters,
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
        specs = ir_to_pennylane_specs(q_sub.ir)
        ir_pl = pennylane_to_ir(
            specs,
            num_qubits=q_sub.num_qubits,
            name=config.name,
            global_phase=q_sub.ir.global_phase,
            ancilla_contract=q_sub.ir.ancilla_contract,
        )
        ir_pl.data_qubits = q_sub.ir.data_qubits
        ir_pl.metadata.update({**q_sub.ir.metadata, "engine": "pennylane_native"})
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="pennylane",
            ir=ir_pl,
            native_artifact=specs,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={**q_sub.diagnostics, "engine": "pennylane_native"},
        )

    ops: list[PennyLaneOpSpec] = []
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "network_label": resolved["label"],
        "network_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_electrical_resistance_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}

    if method == "series_parallel_star_mesh_reducer":
        net = _build_laplacian_matrix_and_vectors(resolved)
        s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])
        tot_q = 2
        probe_w, sys_w = 0, 1
        c_eff = float("inf") if s_v == t_v else max(0.0, float(kron_schur_complement_reduction(net["l_mat"], [s_v, t_v])[0, 0]))

        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (sys_w,)))
            _append_cphase_pl(ops, probe_w, sys_w, -2.0 * (c_eff if math.isfinite(c_eff) else 0.0) * th_expr)
            ops.append(PennyLaneOpSpec("Hadamard", (sys_w,)))
            if params.quadrature == "imag":
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            rescaling_factor = 2.0
        else:
            r_ub = float(resolved["resistance_upper_bound"])
            if s_v == t_v:
                theta_r, rescaling_factor = math.pi, r_ub
            elif c_eff <= 1e-13:
                theta_r, rescaling_factor = 2.0 * math.pi, r_ub
            else:
                r_kron = 1.0 / c_eff
                r_scale = max(r_ub, 1.25 * r_kron)
                theta_r = 2.0 * math.acos(min(1.0, max(0.0, r_kron / r_scale)))
                rescaling_factor = r_scale
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (sys_w,)))
            ops.append(PennyLaneOpSpec("PauliX", (sys_w,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
            ops.append(PennyLaneOpSpec("RY", (sys_w,), (0.5 * theta_r,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
            ops.append(PennyLaneOpSpec("RY", (sys_w,), (-0.5 * theta_r,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
            if params.quadrature == "imag":
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
            ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())
        extra_meta["kron_effective_conductance"] = float(c_eff) if math.isfinite(c_eff) else 0.0

    elif method == "cayley_hypercube_fourier_circuit":
        q_dim = int(resolved["cayley_dimension_q"])
        gen_w = [1.0 / float(r) for r in resolved["generator_resistances"]]
        s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
        tot_q = 1 + q_dim
        probe_w = 0
        v_wires = list(range(1, tot_q))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        _append_dipole_pl(ops, v_wires, s_v, t_v)
        for w_q in v_wires:
            ops.append(PennyLaneOpSpec("Hadamard", (w_q,)))
        for bit_i in range(q_dim):
            _append_cphase_pl(ops, probe_w, v_wires[q_dim - 1 - bit_i], -2.0 * gen_w[bit_i] * th_expr)
        for w_q in v_wires:
            ops.append(PennyLaneOpSpec("Hadamard", (w_q,)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        rescaling_factor = 2.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(v_wires) if params.register_mode == "dqc1_probe" else ())

    else:
        net = _build_laplacian_matrix_and_vectors(resolved)
        n_v, q_v, dim_v = net["n_v"], net["q_v"], net["dim_v"]
        l_pad = np.zeros((dim_v, dim_v), dtype=complex)
        l_pad[:n_v, :n_v] = net["l_mat"]
        ham_l = PauliHamiltonian.from_matrix(l_pad)
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        tot_q = 1 + q_v
        probe_w = 0
        v_wires = list(range(1, tot_q))
        _append_dipole_pl(ops, v_wires, int(resolved["source_vertex"]), int(resolved["target_vertex"]))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        for term in ham_l.terms:
            c_val = float(np.real(term.coeff))
            if abs(c_val) <= 1e-14:
                continue
            active = [(v_wires[idx_q], ch) for idx_q, ch in enumerate(term.pauli) if ch != "I"]
            if not active:
                ops.append(PennyLaneOpSpec("RZ", (probe_w,), (-c_val * th_expr,)))
                continue
            for qw, ch in active:
                if ch == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif ch == "Y":
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (-0.5 * math.pi,)))
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
            targ_q = active[-1][0]
            for qw, _ in active[:-1]:
                ops.append(PennyLaneOpSpec("CNOT", (qw, targ_q)))
            ops.append(PennyLaneOpSpec("RZ", (targ_q,), (c_val * th_expr,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, targ_q)))
            ops.append(PennyLaneOpSpec("RZ", (targ_q,), (-c_val * th_expr,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, targ_q)))
            for qw, _ in reversed(active[:-1]):
                ops.append(PennyLaneOpSpec("CNOT", (qw, targ_q)))
            for qw, ch in active:
                if ch == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif ch == "Y":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (0.5 * math.pi,)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        rescaling_factor = 2.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(v_wires) if params.register_mode == "dqc1_probe" else ())

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_electrical_resistance_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_metadata=extra_meta,
            )
        )
    else:
        diagnostics.update(
            {
                "rescaling_factor": float(rescaling_factor),
                "output_encoding": output_encoding,
                "phase_factor_real": 1.0,
                "phase_factor_imag": 0.0,
                **extra_meta,
            }
        )

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        name=config.name,
        global_phase=0.0,
        ancilla_contract=anc_contract,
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
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="pennylane",
        ir=ir,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
