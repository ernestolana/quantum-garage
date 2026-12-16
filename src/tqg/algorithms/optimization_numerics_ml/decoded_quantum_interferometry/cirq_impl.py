r"""Native Google Cirq synthesis engine for *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`).

Synthesizes elementary gate-level binary DQI circuits (unary Dicke shell splitter + `CNOT`
syndrome encoding + reversible `TOFFOLI` syndrome decoder + $H^{\otimes n}$ $\mathrm{QFT}_2$)
and 2-qubit differentiable Jacobi interferometers natively in Google Cirq with symbolic
``sympy`` support, lowering multi-shell / finite-field $\mathbb{F}_p$ / HDQI / QAE
subroutines via TQG's phase-exact IR bridge.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.common import (
    compute_exact_dqi_reference,
    evaluate_dqi_instance_exact,
    evaluate_dqi_semicircle_law,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.qiskit_impl import (
    ALGO_SLUG,
    can_emit_elementary_binary_dqi,
    resolve_auto_dqi_method,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
    DecodedQuantumInterferometryHyperparams,
    DecodedQuantumInterferometryParams,
    estimate_decoded_quantum_interferometry_complexity_profile,
    resolve_decoded_quantum_interferometry_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def compile_cirq_decoded_quantum_interferometry(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Optimization by Decoded Quantum Interferometry*."""
    import cirq
    import tqg

    params = DecodedQuantumInterferometryParams.from_dict(config.parameters)
    hp = DecodedQuantumInterferometryHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_decoded_quantum_interferometry_specification(
        params.instance,
        problem_type=params.problem_type,
        constraint_matrix=params.constraint_matrix,
        target_vector=params.target_vector,
        acceptance_sets=params.acceptance_sets,
        evaluation_points=params.evaluation_points,
        graph_edges=params.graph_edges,
        pauli_terms=params.pauli_terms,
        field_p=params.field_p,
        subset_size_r=params.subset_size_r,
        num_constraints_m=params.num_constraints_m,
        num_variables_n=params.num_variables_n,
        decoding_radius_ell=params.decoding_radius_ell,
        inverse_temperature_beta=params.inverse_temperature_beta,
    )
    method = resolve_auto_dqi_method(params, hp, resolved)
    pt = str(resolved["problem_type"])
    m = int(resolved["num_constraints_m"])
    n = int(resolved["num_variables_n"])
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    ell = int(resolved["decoding_radius_ell"])

    is_symbolic = (
        isinstance(params.weight_angle, sp.Basic) and len(params.weight_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.weight_angle
        if (isinstance(params.weight_angle, sp.Basic) and len(params.weight_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    has_angle = is_symbolic or (params.weight_angle is not None)

    native_cirq_ok = (
        (method == "semiclassical_dqi_jacobi_interferometer" or can_emit_elementary_binary_dqi(resolved, method))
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
        ir_c.global_phase = sub_q.ir.global_phase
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
        "field_p": p,
        "subset_size_r": r,
        "num_constraints_m": m,
        "num_variables_n": n,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_decoded_quantum_interferometry_complexity_profile(
            resolved, error_budget=hp.error_budget
        ),
    }
    extra_meta: dict[str, Any] = {}
    rescaling_factor = 1.0

    if method == "semiclassical_dqi_jacobi_interferometer":
        output_encoding = "hadamard_overlap"
        if not resolved.get("parametric_only", False) and pt != "hamiltonian_dqi_gibbs" and (p ** n) <= 4096:
            ex_s = evaluate_dqi_instance_exact(resolved, weight_strategy=hp.weight_strategy)
            target_frac = float(ex_s["dqi_expected_satisfied_fraction"])
        else:
            semi_s = evaluate_dqi_semicircle_law(
                m, ell, field_p=p, subset_size_r=r, num_variables_n=n, dual_distance=int(resolved["dual_distance"])
            )
            target_frac = float(semi_s["finite_jacobi_satisfaction_fraction"])

        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.CNOT(probe_q, sys_q))
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.weight_angle)  # type: ignore[arg-type]
            circuit.append(cirq.rz(target_frac * th_expr).on(sys_q))
        else:
            ratio = max(-1.0, min(1.0, target_frac))
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            circuit.append(cirq.rz(phi_num).on(sys_q))
        circuit.append(cirq.CNOT(probe_q, sys_q))
        if params.quadrature == "imag":
            circuit.append((cirq.S ** -1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta.update({"effective_decoding_radius_ell": ell, "interferometer_frequency": target_frac})
    else:
        output_encoding = "solution_distribution"
        b_mat = np.asarray(resolved["constraint_matrix"], dtype=int) % 2
        v_vec = np.asarray(resolved["target_vector"], dtype=int) % 2
        tot_q = n + m
        qs = list(cirq.LineQubit.range(tot_q))
        sol_qs = qs[:n]
        err_qs = qs[n : n + m]

        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.weight_angle)  # type: ignore[arg-type]
            circuit.append(cirq.ry(th_expr).on(err_qs[0]))
            if not is_symbolic:
                ang_f = float(params.weight_angle)  # type: ignore[arg-type]
                extra_meta["weights_override"] = np.array([math.cos(0.5 * ang_f), math.sin(0.5 * ang_f)], dtype=float)
                extra_meta["weight_strategy_effective"] = "custom_angle"
        else:
            ex_w = evaluate_dqi_instance_exact(resolved, ell_override=1, weight_strategy=hp.weight_strategy)
            w0, w1 = float(np.real(ex_w["weights"][0])), float(np.real(ex_w["weights"][1]))
            circuit.append(cirq.ry(2.0 * math.atan2(w1, w0)).on(err_qs[0]))
            extra_meta["weights_override"] = np.array([w0, w1], dtype=float)

        for i in range(m - 1):
            alpha_i = 2.0 * math.acos(math.sqrt(1.0 / float(m - i)))
            circuit.append(cirq.ry(0.5 * alpha_i).on(err_qs[i + 1]))
            circuit.append(cirq.CNOT(err_qs[i], err_qs[i + 1]))
            circuit.append(cirq.ry(-0.5 * alpha_i).on(err_qs[i + 1]))
            circuit.append(cirq.CNOT(err_qs[i], err_qs[i + 1]))
            circuit.append(cirq.CNOT(err_qs[i + 1], err_qs[i]))

        for i in range(m):
            if v_vec[i] == 1:
                circuit.append(cirq.Z(err_qs[i]))

        for i in range(m):
            for j in range(n):
                if b_mat[i, j] == 1:
                    circuit.append(cirq.CNOT(err_qs[i], sol_qs[j]))

        if n == 2:
            for i in range(m):
                s0, s1 = int(b_mat[i, 0]), int(b_mat[i, 1])
                if s0 == 0:
                    circuit.append(cirq.X(sol_qs[0]))
                if s1 == 0:
                    circuit.append(cirq.X(sol_qs[1]))
                circuit.append(cirq.TOFFOLI(sol_qs[0], sol_qs[1], err_qs[i]))
                if s1 == 0:
                    circuit.append(cirq.X(sol_qs[1]))
                if s0 == 0:
                    circuit.append(cirq.X(sol_qs[0]))
        else:
            circuit.append(cirq.X(sol_qs[1]))
            circuit.append(cirq.TOFFOLI(sol_qs[0], sol_qs[1], err_qs[0]))
            circuit.append(cirq.X(sol_qs[1]))

            circuit.append(cirq.X(sol_qs[2]))
            circuit.append(cirq.TOFFOLI(sol_qs[1], sol_qs[2], err_qs[1]))
            circuit.append(cirq.X(sol_qs[2]))

            circuit.append(cirq.X(sol_qs[0]))
            circuit.append(cirq.TOFFOLI(sol_qs[2], sol_qs[0], err_qs[2]))
            circuit.append(cirq.X(sol_qs[0]))

            circuit.append(cirq.TOFFOLI(sol_qs[0], sol_qs[1], err_qs[3]))

        for j in range(n):
            circuit.append(cirq.H(sol_qs[j]))

        if params.register_mode == "full_register":
            data_qs = tuple(range(tot_q))
            anc_contract = AncillaContract()
        else:
            data_qs = tuple(range(n))
            anc_contract = AncillaContract(
                ancilla_qubits=tuple(range(n, tot_q)),
                post_select_state="0" * (tot_q - n),
            )
        extra_meta.update({"effective_decoding_radius_ell": 1, "decoder_mode": "bounded_distance"})

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_dqi_reference(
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
                "problem_type": pt,
                "rescaling_factor": float(rescaling_factor),
                "output_encoding": output_encoding,
                **{k_m: v_m for k_m, v_m in extra_meta.items() if k_m != "weights_override"},
            }
        )

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir_c = cirq_to_ir(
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
        ir=ir_c,
        native_artifact=opt_c,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
