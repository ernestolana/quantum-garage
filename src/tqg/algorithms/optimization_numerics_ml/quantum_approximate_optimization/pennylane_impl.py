r"""Native PennyLane synthesis engine for *Quantum Approximate Optimization*
(`quantum_approximate_optimization`).

Synthesizes all 11 QAOA strategies directly into differentiable ``PennyLaneOpSpec`` tapes,
supporting exact analytic 2-term Parameter-Shift and Adjoint differentiation with respect to
variational layer angles $(\boldsymbol{\gamma}, \boldsymbol{\beta})$.
"""

from __future__ import annotations

import math
from typing import Any

from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.common import (
    compute_exact_qaoa_reference,
    resolve_auto_qaoa_method,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.qiskit_impl import (
    build_qaoa_elementary_tape,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import (
    ALGO_SLUG,
    QuantumApproximateOptimizationHyperparams,
    QuantumApproximateOptimizationParams,
    estimate_quantum_approximate_optimization_complexity_profile,
    resolve_quantum_approximate_optimization_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, pennylane_to_ir


def compile_pennylane_quantum_approximate_optimization(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Quantum Approximate Optimization* (`quantum_approximate_optimization`) natively via PennyLane tapes."""
    params = QuantumApproximateOptimizationParams.from_dict(config.parameters)
    hp = QuantumApproximateOptimizationHyperparams.from_dict(config.hyperparameters)
    eff_p = params.depth_p if params.depth_p is not None else hp.depth_p
    resolved = resolve_quantum_approximate_optimization_specification(
        params.instance,
        problem_type=params.problem_type,
        num_variables_n=params.num_variables_n,
        graph_edges=params.graph_edges,
        lin2_clauses=params.lin2_clauses,
        ksat_clauses=params.ksat_clauses,
        sk_couplings=params.sk_couplings,
        vertex_weights=params.vertex_weights,
        hamming_weight_k=params.hamming_weight_k,
        mis_penalty=params.mis_penalty,
        depth_p=eff_p,
    )
    method = resolve_auto_qaoa_method(params, hp, resolved)
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_quantum_approximate_optimization_resources

        rep = estimate_quantum_approximate_optimization_resources(
            resolved,
            depth_p=eff_p,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(rep.logical_data_qubits)),
            ancilla_contract=AncillaContract(
                ancilla_qubits=tuple(range(rep.logical_data_qubits, rep.total_logical_qubits))
            ),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": rep.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="pennylane",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": rep.to_dict(), "selected_method": method, "engine": "pennylane_native"},
        )

    tape = build_qaoa_elementary_tape(params, hp, resolved, method)
    pl_ops: list[PennyLaneOpSpec] = []

    for g_name, wires, ps in tape["ops"]:
        if g_name == "h":
            pl_ops.append(PennyLaneOpSpec("Hadamard", wires))
        elif g_name == "x":
            pl_ops.append(PennyLaneOpSpec("PauliX", wires))
        elif g_name == "s":
            pl_ops.append(PennyLaneOpSpec("PhaseShift", wires, (0.5 * math.pi,)))
        elif g_name == "sdg":
            pl_ops.append(PennyLaneOpSpec("PhaseShift", wires, (-0.5 * math.pi,)))
        elif g_name == "cx":
            pl_ops.append(PennyLaneOpSpec("CNOT", wires))
        elif g_name == "rx":
            pl_ops.append(PennyLaneOpSpec("RX", wires, (ps[0],)))
        elif g_name == "ry":
            pl_ops.append(PennyLaneOpSpec("RY", wires, (ps[0],)))
        elif g_name == "rz":
            pl_ops.append(PennyLaneOpSpec("RZ", wires, (ps[0],)))
        else:
            raise ValueError(f"Unexpected QAOA tape instruction '{g_name}'.")

    gp_val = 0.0 if tape["is_symbolic"] else float(tape["global_phase"])
    ir_pl = pennylane_to_ir(
        pl_ops,
        num_qubits=tape["num_qubits"],
        name=config.name,
        global_phase=gp_val,
        ancilla_contract=tape["ancilla_contract"],
    )
    ir_pl.data_qubits = tape["data_qubits"]
    ir_pl.metadata.update(
        {
            "method": method,
            "engine": "pennylane_native",
            "problem_type": pt,
            "output_encoding": tape["output_encoding"],
        }
    )

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "num_variables_n": int(resolved["num_variables_n"]),
        "num_clauses_m": int(resolved["num_clauses_m"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_quantum_approximate_optimization_complexity_profile(
            resolved,
            depth_p=len(tape["gammas"]),
            error_budget=hp.error_budget,
        ),
    }

    if hp.compute_exact_reference and not tape["is_symbolic"] and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_qaoa_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                gammas=[float(g) for g in tape["gammas"]],
                betas=[float(b) for b in tape["betas"]],
                rescaling_factor=tape["rescaling_factor"],
                output_encoding=tape["output_encoding"],
                warm_start_thetas=tape["warm_start_thetas"],
                extra_metadata=tape["extra_meta"],
            )
        )
    else:
        diagnostics.update(
            {
                "rescaling_factor": float(tape["rescaling_factor"]),
                "output_encoding": tape["output_encoding"],
                "phase_factor_real": 1.0,
                "phase_factor_imag": 0.0,
                **tape["extra_meta"],
            }
        )

    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="pennylane",
        ir=ir_pl,
        native_artifact=pl_ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
