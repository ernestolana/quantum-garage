r"""Native PennyLane synthesis engine for *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`).

Synthesizes elementary gate-level binary DQI circuits and 2-qubit differentiable Jacobi
interferometers natively via PennyLane ``PennyLaneOpSpec`` tapes, enabling exact analytic
Parameter-Shift differentiation with respect to Krawtchouk shell angle $\theta$.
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
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_decoded_quantum_interferometry(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Optimization by Decoded Quantum Interferometry* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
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

    native_pl_ok = (
        (method == "semiclassical_dqi_jacobi_interferometer" or can_emit_elementary_binary_dqi(resolved, method))
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
    )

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

        tot_q = 2
        probe_w, sys_w = 0, 1
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.weight_angle)  # type: ignore[arg-type]
            ops.append(PennyLaneOpSpec("RZ", (sys_w,), (target_frac * th_expr,)))
        else:
            ratio = max(-1.0, min(1.0, target_frac))
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            ops.append(PennyLaneOpSpec("RZ", (sys_w,), (phi_num,)))
        ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta.update({"effective_decoding_radius_ell": ell, "interferometer_frequency": target_frac})
    else:
        output_encoding = "solution_distribution"
        b_mat = np.asarray(resolved["constraint_matrix"], dtype=int) % 2
        v_vec = np.asarray(resolved["target_vector"], dtype=int) % 2
        tot_q = n + m
        sol_w = list(range(n))
        err_w = list(range(n, n + m))

        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.weight_angle)  # type: ignore[arg-type]
            ops.append(PennyLaneOpSpec("RY", (err_w[0],), (th_expr,)))
            if not is_symbolic:
                ang_f = float(params.weight_angle)  # type: ignore[arg-type]
                extra_meta["weights_override"] = np.array([math.cos(0.5 * ang_f), math.sin(0.5 * ang_f)], dtype=float)
                extra_meta["weight_strategy_effective"] = "custom_angle"
        else:
            ex_w = evaluate_dqi_instance_exact(resolved, ell_override=1, weight_strategy=hp.weight_strategy)
            w0, w1 = float(np.real(ex_w["weights"][0])), float(np.real(ex_w["weights"][1]))
            ops.append(PennyLaneOpSpec("RY", (err_w[0],), (2.0 * math.atan2(w1, w0),)))
            extra_meta["weights_override"] = np.array([w0, w1], dtype=float)

        for i in range(m - 1):
            alpha_i = 2.0 * math.acos(math.sqrt(1.0 / float(m - i)))
            ops.append(PennyLaneOpSpec("RY", (err_w[i + 1],), (0.5 * alpha_i,)))
            ops.append(PennyLaneOpSpec("CNOT", (err_w[i], err_w[i + 1])))
            ops.append(PennyLaneOpSpec("RY", (err_w[i + 1],), (-0.5 * alpha_i,)))
            ops.append(PennyLaneOpSpec("CNOT", (err_w[i], err_w[i + 1])))
            ops.append(PennyLaneOpSpec("CNOT", (err_w[i + 1], err_w[i])))

        for i in range(m):
            if v_vec[i] == 1:
                ops.append(PennyLaneOpSpec("PauliZ", (err_w[i],)))

        for i in range(m):
            for j in range(n):
                if b_mat[i, j] == 1:
                    ops.append(PennyLaneOpSpec("CNOT", (err_w[i], sol_w[j])))

        if n == 2:
            for i in range(m):
                s0, s1 = int(b_mat[i, 0]), int(b_mat[i, 1])
                if s0 == 0:
                    ops.append(PennyLaneOpSpec("PauliX", (sol_w[0],)))
                if s1 == 0:
                    ops.append(PennyLaneOpSpec("PauliX", (sol_w[1],)))
                ops.append(PennyLaneOpSpec("Toffoli", (sol_w[0], sol_w[1], err_w[i])))
                if s1 == 0:
                    ops.append(PennyLaneOpSpec("PauliX", (sol_w[1],)))
                if s0 == 0:
                    ops.append(PennyLaneOpSpec("PauliX", (sol_w[0],)))
        else:
            ops.append(PennyLaneOpSpec("PauliX", (sol_w[1],)))
            ops.append(PennyLaneOpSpec("Toffoli", (sol_w[0], sol_w[1], err_w[0])))
            ops.append(PennyLaneOpSpec("PauliX", (sol_w[1],)))

            ops.append(PennyLaneOpSpec("PauliX", (sol_w[2],)))
            ops.append(PennyLaneOpSpec("Toffoli", (sol_w[1], sol_w[2], err_w[1])))
            ops.append(PennyLaneOpSpec("PauliX", (sol_w[2],)))

            ops.append(PennyLaneOpSpec("PauliX", (sol_w[0],)))
            ops.append(PennyLaneOpSpec("Toffoli", (sol_w[2], sol_w[0], err_w[2])))
            ops.append(PennyLaneOpSpec("PauliX", (sol_w[0],)))

            ops.append(PennyLaneOpSpec("Toffoli", (sol_w[0], sol_w[1], err_w[3])))

        for j in range(n):
            ops.append(PennyLaneOpSpec("Hadamard", (sol_w[j],)))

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

    ir_pl = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        name=config.name,
        ancilla_contract=anc_contract,
    )
    ir_pl.data_qubits = data_qs
    ir_pl.metadata.update(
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
        ir=ir_pl,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
