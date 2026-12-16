"""Native PennyLane synthesis engine for *Probabilistic Sampling* (`probabilistic_sampling`).

Synthesizes differentiable Shepherd–Bremner X-program IQP circuits (`iqp_x_program`) and
sparse / degree-2 Ising IQP circuits (`iqp_degree2_ising`) via PennyLane ``PennyLaneOpSpec``
tapes, enabling exact analytic Parameter-Shift differentiation (``compute_observable_gradients``)
with respect to rotation angle $\\theta$ to probe IQP parity biases and susceptibility!
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.probabilistic_sampling.common import (
    compute_exact_probabilistic_sampling_reference,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_probabilistic_sampling_method,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
    ProbabilisticSamplingHyperparams,
    ProbabilisticSamplingParams,
    estimate_probabilistic_sampling_complexity_profile,
    resolve_probabilistic_sampling_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_probabilistic_sampling(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Probabilistic Sampling* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = ProbabilisticSamplingParams.from_dict(config.parameters)
    hp = ProbabilisticSamplingHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_probabilistic_sampling_specification(
        params.instance,
        distribution_type=params.distribution_type,
        num_qubits=params.num_qubits,
        x_program_matrix=params.x_program_matrix,
        theta=params.theta,
        ising_edges=params.ising_edges,
        local_phases=params.local_phases,
        secret_vector=params.secret_vector,
        num_modes=params.num_modes,
        num_bosons=params.num_bosons,
        interferometer_unitary=params.interferometer_unitary,
        input_fock_state=params.input_fock_state,
        target_fock_state=params.target_fock_state,
        circuit_depth=params.circuit_depth,
        seed=params.seed,
        oracle_f_phases=params.oracle_f_phases,
        oracle_g_phases=params.oracle_g_phases,
        dimension_d=params.dimension_d,
        bits_per_dim=params.bits_per_dim,
        box_radius=params.box_radius,
        strong_convexity_alpha=params.strong_convexity_alpha,
        smoothness_l=params.smoothness_l,
        precision_matrix=params.precision_matrix,
        mean_vector=params.mean_vector,
        target_bitstring=params.target_bitstring,
    )
    method = resolve_auto_probabilistic_sampling_method(params, hp, resolved)
    dt = resolved["distribution_type"]

    raw_theta = resolved.get("theta", math.pi / 8.0)
    is_symbolic = (isinstance(raw_theta, sp.Basic) and len(raw_theta.free_symbols) > 0) or hp.symbolic_parameters
    sym_theta: Any = (
        raw_theta
        if (isinstance(raw_theta, sp.Basic) and len(raw_theta.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else float(raw_theta))
    )

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "distribution_type": dt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_probabilistic_sampling_complexity_profile(resolved, hp.error_budget),
    }

    if method == "iqp_x_program" and config.compilation.compilation_mode != "resource_only":
        p_mat = np.asarray(resolved["x_program_matrix"], dtype=int) % 2
        tot_q = int(resolved["num_qubits"])
        for q in range(tot_q):
            ops.append(PennyLaneOpSpec("Hadamard", (q,)))
        rows_sorted = sorted([row for row in p_mat.tolist() if any(row)], key=lambda r: tuple(r))
        rz_ang = -2.0 * sym_theta
        for row in rows_sorted:
            act = [j for j, bit in enumerate(row) if bit == 1]
            tq = act[-1]
            for qw in act[:-1]:
                ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
            ops.append(PennyLaneOpSpec("RZ", (tq,), (rz_ang,)))
            for qw in reversed(act[:-1]):
                ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
        for q in range(tot_q):
            ops.append(PennyLaneOpSpec("Hadamard", (q,)))
        rescaling_factor = 1.0
        output_encoding = "bitstring_sampling"
        data_qs: tuple[int, ...] = tuple(range(tot_q))
        anc_contract = AncillaContract()
        diagnostics["num_commuting_x_gates"] = len(rows_sorted)

    elif method == "iqp_degree2_ising" and config.compilation.compilation_mode != "resource_only":
        tot_q = int(resolved["num_qubits"])
        for q in range(tot_q):
            ops.append(PennyLaneOpSpec("Hadamard", (q,)))
        th_mult: Any = sym_theta if (is_symbolic or resolved.get("has_explicit_theta_override")) else 1.0
        loc_ph = list(resolved["local_phases"])
        edges = list(resolved["ising_edges"])
        z_angles: list[Any] = [th_mult * float(loc_ph[j]) for j in range(tot_q)]
        for u_i, v_i, gamma in edges:
            g_eff = th_mult * float(gamma)
            z_angles[u_i] = z_angles[u_i] + 0.5 * g_eff
            z_angles[v_i] = z_angles[v_i] + 0.5 * g_eff
            ops.append(PennyLaneOpSpec("CNOT", (u_i, v_i)))
            ops.append(PennyLaneOpSpec("RZ", (v_i,), (-0.5 * g_eff,)))
            ops.append(PennyLaneOpSpec("CNOT", (u_i, v_i)))
        for j in range(tot_q):
            aj = z_angles[j]
            if is_symbolic or abs(float(aj)) > 1e-15:
                ops.append(PennyLaneOpSpec("RZ", (j,), (aj,)))
        for q in range(tot_q):
            ops.append(PennyLaneOpSpec("Hadamard", (q,)))
        rescaling_factor = 1.0
        output_encoding = "bitstring_sampling"
        data_qs = tuple(range(tot_q))
        anc_contract = AncillaContract()
        diagnostics["num_ising_edges"] = len(edges)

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
        anc_contract = q_sub.ir.ancilla_contract
        rescaling_factor = float(q_sub.diagnostics.get("rescaling_factor", 1.0))
        output_encoding = str(q_sub.diagnostics.get("output_encoding", "bitstring_sampling"))

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0 and config.compilation.compilation_mode != "resource_only":
        diagnostics.update(
            compute_exact_probabilistic_sampling_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=anc_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update(
        {
            "method": method,
            "engine": "pennylane_native",
            "distribution_type": dt,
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
