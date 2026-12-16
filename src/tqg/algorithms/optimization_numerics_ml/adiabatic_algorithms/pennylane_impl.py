r"""Native PennyLane synthesis engine for *Adiabatic Algorithms* (`adiabatic_algorithms`).

Synthesizes all 11 adiabatic evolution, Quantum Hamiltonian Descent (`QHD`), Roland–Cerf local
search, Somma–Boixo gap-amplification, Costa–An–Lin linear solver, and Garnerone–Zanardi–Lidar
PageRank strategies directly into differentiable ``PennyLaneOpSpec`` tapes supporting analytic
2-term Parameter-Shift and Adjoint differentiation with respect to total evolution time $T$.
"""

from __future__ import annotations

import math
from typing import Any

from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.common import (
    compute_exact_adiabatic_reference,
    resolve_auto_adiabatic_method,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.qiskit_impl import (
    build_adiabatic_elementary_tape,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import (
    ALGO_SLUG,
    AdiabaticAlgorithmsHyperparams,
    AdiabaticAlgorithmsParams,
    estimate_adiabatic_algorithms_complexity_profile,
    resolve_adiabatic_algorithms_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, pennylane_to_ir


def compile_pennylane_adiabatic_algorithms(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Adiabatic Algorithms* (`adiabatic_algorithms`) natively via PennyLane tapes."""
    params = AdiabaticAlgorithmsParams.from_dict(config.parameters)
    hp = AdiabaticAlgorithmsHyperparams.from_dict(config.hyperparameters)
    eff_steps = params.adiabatic_steps if params.adiabatic_steps is not None else hp.adiabatic_steps
    resolved = resolve_adiabatic_algorithms_specification(
        params.instance,
        problem_type=params.problem_type,
        num_qubits_n=params.num_qubits_n,
        ising_z_terms=params.ising_z_terms,
        catalyst_xx_couplings=params.catalyst_xx_couplings,
        marked_bitstring=params.marked_bitstring,
        linear_matrix=params.linear_matrix,
        rhs_vector=params.rhs_vector,
        directed_web_edges=params.directed_web_edges,
        pagerank_damping_alpha=params.pagerank_damping_alpha,
        qhd_dimension_d=params.qhd_dimension_d,
        qhd_bits_per_dim=params.qhd_bits_per_dim,
        evolution_time=params.evolution_time,
        adiabatic_steps=eff_steps,
    )
    method = resolve_auto_adiabatic_method(params, hp, resolved)
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_adiabatic_algorithms_resources

        rep = estimate_adiabatic_algorithms_resources(
            resolved,
            adiabatic_steps=eff_steps,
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

    tape = build_adiabatic_elementary_tape(params, hp, resolved, method)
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
            raise ValueError(f"Unexpected Adiabatic Algorithms tape instruction '{g_name}'.")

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
        "num_qubits_n": int(resolved["num_qubits_n"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_adiabatic_algorithms_complexity_profile(
            resolved,
            error_budget=hp.error_budget,
        ),
    }

    if hp.compute_exact_reference and not tape["is_symbolic"] and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_adiabatic_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                evolution_time=tape["evolution_time_numeric"],
                adiabatic_steps=tape["adiabatic_steps"],
                rescaling_factor=tape["rescaling_factor"],
                output_encoding=tape["output_encoding"],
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
