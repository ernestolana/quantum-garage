"""Native Google Cirq synthesis engine for *Electrical Resistance* (`electrical_resistance`).

Synthesizes Kron Schur-complement 2-terminal compressed interferometers
(``series_parallel_star_mesh_reducer``), zero-Toffoli Walsh–Hadamard hypercube / $\\mathbb{Z}_2^q$
Cayley propagator circuits (``cayley_hypercube_fourier_circuit``), and symbolic ``sympy``
Pauli Laplacian propagators (``heat_kernel_integrated_propagator``) natively in Google Cirq
with ``TQGSubroutineGate`` support, lowering multi-register QPE / QSVT / span-program circuits
via TQG's phase-exact IR bridge.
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
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_cphase_cirq(circuit: Any, cirq_mod: Any, ctrl_q: Any, targ_q: Any, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    circuit.append(cirq_mod.rz(half_p).on(ctrl_q))
    circuit.append(cirq_mod.rz(half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))
    circuit.append(cirq_mod.rz(-half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))


def _append_dipole_cirq(circuit: Any, cirq_mod: Any, v_qs: Sequence[Any], s_v: int, t_v: int) -> None:
    q = len(v_qs)
    diff = int(s_v) ^ int(t_v)
    diff_bits = [b for b in range(q) if (diff >> (q - 1 - b)) & 1]
    if not diff_bits:
        return
    b0 = diff_bits[0]
    circuit.append(cirq_mod.X(v_qs[b0]))
    circuit.append(cirq_mod.H(v_qs[b0]))
    for b in diff_bits[1:]:
        circuit.append(cirq_mod.CNOT(v_qs[b0], v_qs[b]))
    for b in range(q):
        if (int(s_v) >> (q - 1 - b)) & 1:
            circuit.append(cirq_mod.X(v_qs[b]))


def compile_cirq_electrical_resistance(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Electrical Resistance* (`electrical_resistance`)."""
    import cirq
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

    native_cirq_ok = (
        method == "series_parallel_star_mesh_reducer"
        or (method == "cayley_hypercube_fourier_circuit" and has_angle and "cayley_dimension_q" in resolved)
        or (method == "heat_kernel_integrated_propagator" and has_angle and resolved.get("edges") is not None)
    ) and params.num_ctrl_qubits == 0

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
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        c_eff = float("inf") if s_v == t_v else max(0.0, float(kron_schur_complement_reduction(net["l_mat"], [s_v, t_v])[0, 0]))

        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            circuit.append([cirq.X(sys_q), cirq.H(sys_q), cirq.H(probe_q), cirq.H(sys_q)])
            _append_cphase_cirq(circuit, cirq, probe_q, sys_q, -2.0 * (c_eff if math.isfinite(c_eff) else 0.0) * th_expr)
            circuit.append(cirq.H(sys_q))
            if params.quadrature == "imag":
                circuit.append((cirq.S**-1).on(probe_q))
            circuit.append(cirq.H(probe_q))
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
            circuit.append([cirq.X(sys_q), cirq.H(sys_q), cirq.H(sys_q), cirq.X(sys_q), cirq.H(probe_q)])
            circuit.append(cirq.ry(0.5 * theta_r).on(sys_q))
            circuit.append(cirq.CNOT(probe_q, sys_q))
            circuit.append(cirq.ry(-0.5 * theta_r).on(sys_q))
            circuit.append(cirq.CNOT(probe_q, sys_q))
            if params.quadrature == "imag":
                circuit.append((cirq.S**-1).on(probe_q))
            circuit.append(cirq.H(probe_q))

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
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, v_qs = qs[0], qs[1:]
        circuit.append(cirq.H(probe_q))
        _append_dipole_cirq(circuit, cirq, v_qs, s_v, t_v)
        circuit.append(cirq.H.on_each(*v_qs))
        for bit_i in range(q_dim):
            _append_cphase_cirq(circuit, cirq, probe_q, v_qs[q_dim - 1 - bit_i], -2.0 * gen_w[bit_i] * th_expr)
        circuit.append(cirq.H.on_each(*v_qs))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = 2.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    else:
        # heat_kernel_integrated_propagator with numeric or symbolic evaluation_angle
        net = _build_laplacian_matrix_and_vectors(resolved)
        n_v, q_v, dim_v = net["n_v"], net["q_v"], net["dim_v"]
        l_pad = np.zeros((dim_v, dim_v), dtype=complex)
        l_pad[:n_v, :n_v] = net["l_mat"]
        ham_l = PauliHamiltonian.from_matrix(l_pad)
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        tot_q = 1 + q_v
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, v_qs = qs[0], qs[1:]
        _append_dipole_cirq(circuit, cirq, v_qs, int(resolved["source_vertex"]), int(resolved["target_vertex"]))
        circuit.append(cirq.H(probe_q))

        for term in ham_l.terms:
            c_val = float(np.real(term.coeff))
            if abs(c_val) <= 1e-14:
                continue
            active = [(v_qs[idx_q], ch) for idx_q, ch in enumerate(term.pauli) if ch != "I"]
            if not active:
                circuit.append(cirq.rz(-c_val * th_expr).on(probe_q))
                continue
            for qw, ch in active:
                if ch == "X":
                    circuit.append(cirq.H(qw))
                elif ch == "Y":
                    circuit.append((cirq.S**-1).on(qw))
                    circuit.append(cirq.H(qw))
            targ_q = active[-1][0]
            for qw, _ in active[:-1]:
                circuit.append(cirq.CNOT(qw, targ_q))
            circuit.append(cirq.rz(c_val * th_expr).on(targ_q))
            circuit.append(cirq.CNOT(probe_q, targ_q))
            circuit.append(cirq.rz(-c_val * th_expr).on(targ_q))
            circuit.append(cirq.CNOT(probe_q, targ_q))
            for qw, _ in reversed(active[:-1]):
                circuit.append(cirq.CNOT(qw, targ_q))
            for qw, ch in active:
                if ch == "X":
                    circuit.append(cirq.H(qw))
                elif ch == "Y":
                    circuit.append(cirq.H(qw))
                    circuit.append(cirq.S(qw))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = 2.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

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

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        opt_c,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=anc_contract,
        metadata={
            "method": method,
            "engine": "cirq_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        },
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="cirq",
        ir=ir,
        native_artifact=opt_c,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
