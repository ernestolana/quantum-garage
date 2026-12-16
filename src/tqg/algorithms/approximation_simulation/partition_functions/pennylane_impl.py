"""Native PennyLane synthesis engine for *Partition Functions* (`partition_functions`).

Synthesizes complex-temperature IQP Ising interferometers and lowered quantum Gibbs / Potts / MCMC
subroutines via PennyLane ``PennyLaneOpSpec`` tapes, enabling analytic Parameter-Shift
differentiation (``compute_observable_gradients``) with respect to inverse temperature $\\gamma$
to extract thermodynamic / oscillatory energy moments directly from the partition-function circuit!
"""

from __future__ import annotations

import math
from typing import Any
import sympy as sp

from tqg.algorithms.approximation_simulation.partition_functions.common import (
    compute_exact_partition_reference,
)
from tqg.algorithms.approximation_simulation.partition_functions.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_partition_method,
)
from tqg.algorithms.approximation_simulation.partition_functions.spec import (
    PartitionFunctionHyperparams,
    PartitionFunctionParams,
    estimate_partition_complexity_profile,
    resolve_partition_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_partition_functions(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Partition Functions* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = PartitionFunctionParams.from_dict(config.parameters)
    hp = PartitionFunctionHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_partition_specification(
        params.model,
        model_type=params.model_type,
        hamiltonian=params.hamiltonian,
        graph=params.graph,
        ising_couplings=params.ising_couplings,
        local_fields=params.local_fields,
        num_spins=params.num_spins,
        potts_q=params.potts_q,
        prime_q=params.prime_q,
        gauss_multiplier_a=params.gauss_multiplier_a,
        gauss_shift_b=params.gauss_shift_b,
        parity_matrix_a=params.parity_matrix_a,
        quadratic_matrix_b=params.quadratic_matrix_b,
    )
    method = resolve_auto_partition_method(params, hp, resolved)
    m_type = resolved["model_type"]

    is_symbolic = (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0) or hp.symbolic_parameters
    sym_expr: Any = (
        params.beta
        if (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0)
        else (sp.Symbol("gamma", real=True) if hp.symbolic_parameters else None)
    )
    b_c = 1.0j if is_symbolic else complex(params.beta)
    pure_imag = is_symbolic or (abs(b_c.real) < 1e-12)

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "model_label": resolved["label"],
        "model_type": m_type,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_partition_complexity_profile(resolved, b_c, hp.error_budget),
    }

    if method == "iqp_complex_ising" and "edges" in resolved and pure_imag:
        n_v = int(resolved["num_vertices"])
        edges_i = resolved["edges"]
        fields_i = resolved.get("fields", {})
        c0_i = float(resolved.get("constant", 0.0))
        gamma_val: Any = sym_expr if is_symbolic else float(b_c.imag)

        tot_q = 1 + n_v
        probe_w = 0
        sys_w = list(range(1, 1 + n_v))
        for w in sys_w:
            ops.append(PennyLaneOpSpec("Hadamard", (w,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        if abs(c0_i) > 1e-15:
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-c0_i * gamma_val,)))
        for v_idx, h_v in sorted(fields_i.items()):
            if abs(h_v) > 1e-15:
                ang = h_v * gamma_val
                qv = sys_w[int(v_idx)]
                ops.append(PennyLaneOpSpec("RZ", (qv,), (ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qv)))
                ops.append(PennyLaneOpSpec("RZ", (qv,), (-ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qv)))
        for u_i, v_i, j_w in edges_i:
            if abs(j_w) > 1e-15:
                ang = j_w * gamma_val
                qu, qv = sys_w[int(u_i)], sys_w[int(v_i)]
                ops.append(PennyLaneOpSpec("CNOT", (qu, qv)))
                ops.append(PennyLaneOpSpec("RZ", (qv,), (ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qv)))
                ops.append(PennyLaneOpSpec("RZ", (qv,), (-ang,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qv)))
                ops.append(PennyLaneOpSpec("CNOT", (qu, qv)))

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = float(1 << n_v)
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())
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
        rescaling_factor = float(q_sub.diagnostics.get("rescaling_factor", 1.0))
        output_encoding = str(q_sub.diagnostics.get("output_encoding", "hadamard_overlap"))

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_partition_reference(
                params,
                hp,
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
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update({"method": method, "engine": "pennylane_native", "model_type": m_type, "output_encoding": output_encoding})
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
