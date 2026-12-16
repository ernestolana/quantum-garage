"""Native Google Cirq synthesis engine for *Linear Systems* (`linear_systems`).

Synthesizes 2-qubit zero-Toffoli differentiable spectral-action interferometers
(``semiclassical_spectral_interferometer``) and $(1 + q)$-qubit zero-Toffoli Walsh–Hadamard
propagator circuits (``circulant_walsh_qft_diagonal_solver``) natively in Google Cirq with
``TQGSubroutineGate`` and ``sympy`` symbolic parameter support, lowering multi-register
HHL / VTAA / CKS / QSVT / Costa-adiabatic / SPAI / logspace circuits via TQG's phase-exact IR bridge.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.linear_systems.common import (
    compute_exact_linear_systems_reference,
    evaluate_linear_system_exact,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_linear_systems_method,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
    LinearSystemsHyperparams,
    LinearSystemsParams,
    estimate_linear_systems_complexity_profile,
    resolve_linear_systems_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def compile_cirq_linear_systems(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Linear Systems* (`linear_systems`)."""
    import cirq
    import tqg

    params = LinearSystemsParams.from_dict(config.parameters)
    hp = LinearSystemsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_linear_systems_specification(
        params.instance,
        problem_type=params.problem_type,
        matrix_function=params.matrix_function,
        matrix_a=params.matrix_a,
        rhs_b=params.rhs_b,
        probe_c=params.probe_c,
        observable=params.observable,
        walsh_c0=params.walsh_c0,
        walsh_x_weights=params.walsh_x_weights,
        circulant_first_row=params.circulant_first_row,
        tikhonov_mu=params.tikhonov_mu,
        resolvent_shift_z=params.resolvent_shift_z,
        singular_value_cutoff=params.singular_value_cutoff,
        spai_max_nnz_per_row=params.spai_max_nnz_per_row,
    )
    method = resolve_auto_linear_systems_method(params, hp, resolved)
    fam = str(resolved["matrix_family"])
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
        resolved.get("matrix_a") is not None
        and (
            method == "semiclassical_spectral_interferometer"
            or (method == "circulant_walsh_qft_diagonal_solver" and has_angle and "walsh_x_weights" in resolved)
        )
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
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
        "matrix_family": fam,
        "problem_type": pt,
        "matrix_function": resolved["matrix_function"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_linear_systems_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}

    if method == "semiclassical_spectral_interferometer":
        exact_info = evaluate_linear_system_exact(resolved)
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        if has_angle:
            omega = float(exact_info["quadratic_form_real"])
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
            circuit.append(cirq.CNOT(probe_q, sys_q))
            circuit.append(cirq.rz(-omega * th_expr).on(sys_q))
            circuit.append(cirq.CNOT(probe_q, sys_q))
            if params.quadrature == "imag":
                circuit.append(cirq.rz(-0.5 * math.pi).on(probe_q))
            circuit.append(cirq.H(probe_q))
            rescaling_factor = 1.0
            extra_meta["phase_scale"] = omega
        else:
            if pt == "bilinear_overlap":
                target_v = (
                    float(exact_info["bilinear_overlap_real"])
                    if params.quadrature == "real"
                    else float(exact_info["bilinear_overlap_imag"])
                )
            elif pt == "solution_norm_witness":
                target_v = float(exact_info["solution_norm"])
            elif pt == "dqc1_resolvent_trace":
                target_v = float(exact_info["normalized_trace_real"])
            else:
                target_v = float(exact_info["observable_expectation"])
            scale_s = max(1.0, 1.25 * abs(target_v))
            theta_r = math.acos(max(-1.0, min(1.0, target_v / scale_s)))
            circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
            circuit.append(cirq.CNOT(probe_q, sys_q))
            circuit.append(cirq.rz(-theta_r).on(sys_q))
            circuit.append(cirq.CNOT(probe_q, sys_q))
            circuit.append(cirq.H(probe_q))
            rescaling_factor = scale_s
            extra_meta["phase_scale"] = float(exact_info["quadratic_form_real"])

        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())

    else:
        # circulant_walsh_qft_diagonal_solver with numeric or symbolic evaluation_angle
        xw = [float(v) for v in resolved["walsh_x_weights"]]
        c0_v = float(resolved["walsh_c0"])
        q_w = len(xw)
        tot_q = 1 + q_w
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, v_qs = qs[0], qs[1:]
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        b_vec = np.asarray(resolved["rhs_b"], dtype=np.complex128)
        nz_b = np.flatnonzero(np.abs(b_vec) > 1e-12)
        if len(nz_b) == 1:
            b_idx = int(nz_b[0])
            for j_b in range(q_w):
                if (b_idx >> (q_w - 1 - j_b)) & 1:
                    circuit.append(cirq.X(v_qs[j_b]))

        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.rz(-c0_v * th_expr).on(probe_q))
        circuit.append(cirq.H.on_each(*v_qs))
        for j_b in range(q_w):
            circuit.append(cirq.CNOT(probe_q, v_qs[j_b]))
            circuit.append(cirq.rz(-xw[j_b] * th_expr).on(v_qs[j_b]))
            circuit.append(cirq.CNOT(probe_q, v_qs[j_b]))
        circuit.append(cirq.H.on_each(*v_qs))
        if params.quadrature == "imag":
            circuit.append(cirq.rz(-0.5 * math.pi).on(probe_q))
        circuit.append(cirq.H(probe_q))

        use_probe_only_w = (params.register_mode == "dqc1_probe") and not is_symbolic
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if use_probe_only_w else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if use_probe_only_w else ())
        extra_meta["walsh_qubits_q"] = q_w

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_linear_systems_reference(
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
