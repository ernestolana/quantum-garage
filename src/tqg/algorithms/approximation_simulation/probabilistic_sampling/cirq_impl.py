"""Native Google Cirq synthesis engine for *Probabilistic Sampling* (`probabilistic_sampling`).

Synthesizes Shepherd–Bremner X-program IQP circuits (`iqp_x_program`, including symbolic ``sympy``
angles), sparse / degree-2 Ising IQP circuits (`iqp_degree2_ising`, including symbolic ``sympy``
angles), Boixo–Arute brickwork Random Circuit Sampling (`random_circuit_sampling`), and structured
bent-function Forrelation circuits (`forrelation_fourier_sampling`) natively in Google Cirq with
``TQGSubroutineGate`` support.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.approximation_simulation.probabilistic_sampling.common import (
    compute_exact_probabilistic_sampling_reference,
    generate_boixo_rcs_layer_schedule,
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
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def compile_cirq_probabilistic_sampling(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Probabilistic Sampling* (`probabilistic_sampling`)."""
    import cirq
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

    native_cirq_ok = method in ("iqp_x_program", "iqp_degree2_ising", "random_circuit_sampling") or (
        method == "forrelation_fourier_sampling"
        and resolved.get("oracle_pair_kind") in ("bent_correlated", "bent_anticorrelated", "unforrelated")
        and int(resolved["num_qubits"]) % 2 == 0
    )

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

    n_q = int(resolved["num_qubits"])
    qs = list(cirq.LineQubit.range(n_q))
    circuit = cirq.Circuit()
    output_encoding = "bitstring_sampling"
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "instance_label": resolved["label"],
        "distribution_type": dt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_probabilistic_sampling_complexity_profile(resolved, hp.error_budget),
    }

    if method == "iqp_x_program":
        p_mat = np.asarray(resolved["x_program_matrix"], dtype=int) % 2
        circuit.append(cirq.H.on_each(*qs))
        rows_sorted = sorted([row for row in p_mat.tolist() if any(row)], key=lambda r: tuple(r))
        rz_ang = -2.0 * sym_theta
        for row in rows_sorted:
            act = [qs[j] for j, bit in enumerate(row) if bit == 1]
            tq = act[-1]
            for qw in act[:-1]:
                circuit.append(cirq.CNOT(qw, tq))
            circuit.append(cirq.rz(rz_ang).on(tq))
            for qw in reversed(act[:-1]):
                circuit.append(cirq.CNOT(qw, tq))
        circuit.append(cirq.H.on_each(*qs))
        diagnostics["num_commuting_x_gates"] = len(rows_sorted)

    elif method == "iqp_degree2_ising":
        circuit.append(cirq.H.on_each(*qs))
        th_mult: Any = sym_theta if (is_symbolic or resolved.get("has_explicit_theta_override")) else 1.0
        loc_ph = list(resolved["local_phases"])
        edges = list(resolved["ising_edges"])
        z_angles: list[Any] = [th_mult * float(loc_ph[j]) for j in range(n_q)]
        for u_i, v_i, gamma in edges:
            g_eff = th_mult * float(gamma)
            z_angles[u_i] = z_angles[u_i] + 0.5 * g_eff
            z_angles[v_i] = z_angles[v_i] + 0.5 * g_eff
            circuit.append(cirq.CNOT(qs[u_i], qs[v_i]))
            circuit.append(cirq.rz(-0.5 * g_eff).on(qs[v_i]))
            circuit.append(cirq.CNOT(qs[u_i], qs[v_i]))
        for j in range(n_q):
            aj = z_angles[j]
            if is_symbolic or abs(float(aj)) > 1e-15:
                circuit.append(cirq.rz(aj).on(qs[j]))
        circuit.append(cirq.H.on_each(*qs))
        diagnostics["num_ising_edges"] = len(edges)

    elif method == "random_circuit_sampling":
        d_c = int(resolved["circuit_depth"])
        sd = int(resolved["seed"])
        for lyr in generate_boixo_rcs_layer_schedule(n_q, d_c, sd):
            for qw_i, gname in lyr["one_qubit"]:
                if gname == "h":
                    circuit.append(cirq.H(qs[qw_i]))
                elif gname == "sx":
                    circuit.append(cirq.rx(0.5 * math.pi).on(qs[qw_i]))
                elif gname == "sy":
                    circuit.append(cirq.ry(0.5 * math.pi).on(qs[qw_i]))
                elif gname == "t":
                    circuit.append(cirq.T(qs[qw_i]))
            for q0, q1 in lyr["cz_pairs"]:
                circuit.append(cirq.CZ(qs[q0], qs[q1]))
        diagnostics["rcs_depth"] = d_c
        diagnostics["rcs_seed"] = sd

    else:
        # `forrelation_fourier_sampling` on structured bent / unforrelated pair
        kind_o = str(resolved["oracle_pair_kind"])
        circuit.append(cirq.H.on_each(*qs))
        if kind_o == "unforrelated":
            circuit.append(cirq.CZ(qs[0], qs[1]))
        else:
            for p in range(n_q // 2):
                circuit.append(cirq.CZ(qs[2 * p], qs[2 * p + 1]))
        circuit.append(cirq.H.on_each(*qs))
        if kind_o == "unforrelated":
            circuit.append([cirq.X(qs[0]), cirq.X(qs[1]), cirq.CZ(qs[0], qs[1]), cirq.X(qs[0]), cirq.X(qs[1])])
        else:
            for p in range(n_q // 2):
                circuit.append(cirq.CZ(qs[2 * p], qs[2 * p + 1]))
            if kind_o == "bent_anticorrelated":
                circuit.append([cirq.Z(qs[0]), cirq.X(qs[0]), cirq.Z(qs[0]), cirq.X(qs[0])])
        circuit.append(cirq.H.on_each(*qs))
        output_encoding = "forrelation_sampling"

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_probabilistic_sampling_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=1.0,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = 1.0
        diagnostics["output_encoding"] = output_encoding

    cirq_plugin = LanguageRegistry.get("cirq")
    optimized = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        optimized,
        qubits=qs,
        name=config.name,
        data_qubits=tuple(range(n_q)),
        ancilla_contract=AncillaContract(),
        metadata={
            "method": method,
            "engine": "cirq_native",
            "distribution_type": dt,
            "output_encoding": output_encoding,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="cirq",
        ir=ir,
        native_artifact=optimized,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
