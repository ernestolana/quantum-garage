"""Native PennyLane synthesis engine for *Three-Manifold Invariants* (`three_manifold_invariants`).

Synthesizes Heegaard Lickorish interferometers and lowered surgery / mapping-torus / Hodge
subroutines via PennyLane ``PennyLaneOpSpec`` tapes, supporting analytic Parameter-Shift
differentiation (``compute_observable_gradients``) for continuous Dehn-twist angles $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any
import sympy as sp

from tqg.algorithms.approximation_simulation.three_manifold_invariants.common import (
    compute_exact_three_manifold_reference,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_manifold_method,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.spec import (
    ThreeManifoldHyperparams,
    ThreeManifoldParams,
    estimate_manifold_shot_complexity,
    resolve_manifold_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_three_manifold_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Three-Manifold Invariants* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = ThreeManifoldParams.from_dict(config.parameters)
    hp = ThreeManifoldHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_manifold_specification(
        manifold=params.manifold,
        presentation=params.presentation,
        genus=params.genus,
        heegaard_word=params.heegaard_word,
        monodromy_word=params.monodromy_word,
        surgery_braid=params.surgery_braid,
        num_strands=params.num_strands,
        surgery_framings=params.surgery_framings,
        triangulation=params.triangulation,
    )
    method = resolve_auto_manifold_method(params, hp, resolved)
    pres = resolved["presentation"]
    eff_cat = "fibonacci" if method == "fibonacci_heegaard_compact" else params.modular_category

    if params.twist_angle is not None:
        twist_expr: Any = params.twist_angle
    elif hp.symbolic_parameters:
        twist_expr = sp.Symbol("theta", real=True)
    else:
        twist_expr = None

    is_symbolic = isinstance(twist_expr, sp.Basic) and len(twist_expr.free_symbols) > 0

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "manifold_label": resolved["label"],
        "presentation": pres,
        "invariant_type": params.invariant_type,
        "modular_category": eff_cat,
        "root_of_unity_r": params.root_of_unity_r,
        "normalization": params.normalization,
        "quadrature": params.quadrature,
        "shot_complexity_profile": estimate_manifold_shot_complexity(
            presentation=pres,
            genus=int(resolved.get("genus", 1)),
            num_components=len(resolved.get("framings", [1])),
            level_r=params.root_of_unity_r,
            modular_category=eff_cat,
            normalization=params.normalization,
            error_budget=hp.error_budget,
        ),
    }

    if (
        method == "heegaard_hadamard_wrt"
        and pres == "heegaard"
        and int(resolved["genus"]) == 1
        and eff_cat in ("fibonacci", "fib", "so3")
    ):
        # Exact 2-qubit native PennyLane Fibonacci genus-1 Heegaard tape (S = RY + Z reflection, T = PhaseShift)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        d_fib = math.sqrt(1.0 + phi * phi)
        # S_fib = (1/d_fib) [[1, phi], [phi, -1]] = RZ(0) * RY(2*acos(1/d_fib)) * PauliZ!
        # Verify: RY(beta) * Z = [[cos(b/2), -sin(b/2)], [sin(b/2), cos(b/2)]] @ [[1,0],[0,-1]] = [[cos(b/2), sin(b/2)], [sin(b/2), -cos(b/2)]]!
        beta_s = 2.0 * math.acos(1.0 / d_fib)
        tw_val = twist_expr if twist_expr is not None else (4.0 * math.pi / 5.0)
        anom_shift = 0.0 if twist_expr is not None else (-2.0 * math.pi * (14.0 / 5.0) / 24.0)

        tot_q = 2
        probe_w, s0 = 0, 1
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        for g_name, pwr in reversed(resolved["mc_word"]):
            if g_name == "S":
                if abs(pwr) % 2 == 1:
                    # Controlled-(RY(beta_s) @ Z) on s0 controlled by probe_w:
                    # First controlled-Z, then controlled-RY(+beta_s) = CNOT RY(-b/2) CNOT RY(+b/2) (matrix order)!
                    ops.append(PennyLaneOpSpec("CZ", (probe_w, s0)))
                    ops.append(PennyLaneOpSpec("RY", (s0,), (0.5 * beta_s,)))
                    ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
                    ops.append(PennyLaneOpSpec("RY", (s0,), (-0.5 * beta_s,)))
                    ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
            elif g_name == "a1":
                alpha = 0.5 * pwr * tw_val
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (alpha + pwr * anom_shift,)))
                ops.append(PennyLaneOpSpec("RZ", (s0,), (alpha,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
                ops.append(PennyLaneOpSpec("RZ", (s0,), (-alpha,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
            elif g_name == "b1":
                alpha = 0.5 * pwr * tw_val
                ops.append(PennyLaneOpSpec("PauliZ", (s0,)))
                ops.append(PennyLaneOpSpec("RY", (s0,), (beta_s,)))
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (alpha + pwr * anom_shift,)))
                ops.append(PennyLaneOpSpec("RZ", (s0,), (alpha,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
                ops.append(PennyLaneOpSpec("RZ", (s0,), (-alpha,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, s0)))
                ops.append(PennyLaneOpSpec("RY", (s0,), (-beta_s,)))
                ops.append(PennyLaneOpSpec("PauliZ", (s0,)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        disc_qs = (1,) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)
    else:
        q_sub = tqg.compile_subroutine(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=config.name,
                language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
                parameters=config.parameters,
                hyperparameters={**config.hyperparameters, "compute_exact_reference": False},
                compilation=config.compilation,
            )
        )
        ops = ir_to_pennylane_specs(q_sub.ir)
        global_phase = q_sub.ir.global_phase
        tot_q = q_sub.num_qubits
        data_qs = q_sub.ir.data_qubits
        ancilla_contract = q_sub.ir.ancilla_contract

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_three_manifold_reference(params, hp, method=method))

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update({"method": method, "engine": "pennylane_native", "invariant_type": params.invariant_type})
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
