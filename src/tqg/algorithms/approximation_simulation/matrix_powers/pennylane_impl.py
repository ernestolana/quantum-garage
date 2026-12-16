"""Native PennyLane synthesis engine for *Matrix Powers* (`matrix_powers`).

Synthesizes differentiable characteristic-function moment-generating circuits
(``evaluation_angle='tau'``) natively via PennyLane ``PennyLaneOpSpec`` tapes for exact
2-term Parameter-Shift differentiation ($\\partial_\\tau \\langle u | e^{-i A \\tau} | v \\rangle$),
and bridges general GQSP/Chebyshev/QPE/LCU subroutines losslessly into PennyLane tapes.
"""

from __future__ import annotations

import math
from typing import Any
import sympy as sp

from tqg.algorithms.approximation_simulation.matrix_powers.common import (
    compute_exact_matrix_powers_reference,
    resolve_problem_endpoints,
)
from tqg.algorithms.approximation_simulation.matrix_powers.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_matrix_powers_method,
)
from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    MatrixPowersHyperparams,
    MatrixPowersParams,
    estimate_matrix_powers_complexity_profile,
    resolve_matrix_powers_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_matrix_powers(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Matrix Powers* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = MatrixPowersParams.from_dict(config.parameters)
    hp = MatrixPowersHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_matrix_powers_specification(
        params.matrix,
        problem_type=params.problem_type,
        norm_bound=params.norm_bound,
    )
    method = resolve_auto_matrix_powers_method(params, hp, resolved)
    endpoints = resolve_problem_endpoints(params, resolved)
    pt = endpoints["problem_type"]
    n_q = int(resolved["num_qubits"])
    m = int(params.power)

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_tau: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("tau", real=True) if hp.symbolic_parameters else None)
    )

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "matrix_label": resolved["label"],
        "matrix_family": resolved["matrix_family"],
        "problem_type": pt,
        "power": m,
        "num_system_qubits": n_q,
        "original_dimension": int(resolved.get("original_dimension", 1 << n_q)),
        "is_hermitian": bool(resolved["is_hermitian"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_matrix_powers_complexity_profile(resolved, m, hp.error_budget),
    }

    if is_symbolic and "pauli_hamiltonian" in resolved and endpoints["is_basis_pair"]:
        pham_s: PauliHamiltonian = resolved["pauli_hamiltonian"]
        tot_q = 1 + n_q
        probe_w = 0
        sys_w = list(range(1, 1 + n_q))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        i_idx, j_idx = int(endpoints["row_i"]), int(endpoints["col_j"])
        for q in range(n_q):
            bi = (i_idx >> (n_q - 1 - q)) & 1
            bj = (j_idx >> (n_q - 1 - q)) & 1
            if bi == 1 and bj == 1:
                ops.append(PennyLaneOpSpec("PauliX", (sys_w[q],)))
            elif bi == 0 and bj == 1:
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[q])))
            elif bi == 1 and bj == 0:
                ops.append(PennyLaneOpSpec("PauliX", (sys_w[q],)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w[q])))

        steps = max(1, int(hp.trotter_steps or 2))
        dt = sym_tau / float(steps)
        flat_terms = [t for grp in pham_s.commuting_groups() for t in grp.terms]

        def _emit_pl_term(paulis: tuple[tuple[int, str], ...], coeff: float, weight: float) -> None:
            ang_half = coeff * weight * dt
            if not paulis:
                ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-ang_half,)))
                return
            active = [(sys_w[q], sym) for q, sym in paulis]
            for qw, sym in active:
                if sym == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif sym == "Y":
                    ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (-0.5 * math.pi,)))
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
            tq = active[-1][0]
            for qw, _ in active[:-1]:
                ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
            ops.append(PennyLaneOpSpec("RZ", (tq,), (ang_half,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
            ops.append(PennyLaneOpSpec("RZ", (tq,), (-ang_half,)))
            ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
            for qw, _ in reversed(active[:-1]):
                ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
            for qw, sym in active:
                if sym == "X":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                elif sym == "Y":
                    ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                    ops.append(PennyLaneOpSpec("S", (qw,)))

        for _ in range(steps):
            if hp.suzuki_order >= 2 and len(flat_terms) > 1:
                for t in flat_terms:
                    _emit_pl_term(t.paulis, float(t.coeff.real), 0.5)
                for t in reversed(flat_terms):
                    _emit_pl_term(t.paulis, float(t.coeff.real), 0.5)
            else:
                for t in flat_terms:
                    _emit_pl_term(t.paulis, float(t.coeff.real), 1.0)

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = float(endpoints["endpoint_scale"])
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding
        ir_pl = pennylane_to_ir(
            ops,
            num_qubits=tot_q,
            global_phase=global_phase,
            name=config.name,
            ancilla_contract=ancilla_contract,
        )
        ir_pl.data_qubits = data_qs
        ir_pl.metadata.update({"method": method, "engine": "pennylane_native", "symbolic_characteristic": True})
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

    q_sub = tqg.compile_subroutine(
        TQGConfig(
            algorithm=ALGO_SLUG,
            name=config.name,
            language=config.language.__class__(source_language="qiskit", target_language="pennylane"),
            parameters={**config.parameters, "num_ctrl_qubits": 0, "inverse": False},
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
    diagnostics.update({k: v for k, v in q_sub.diagnostics.items() if k not in diagnostics})

    eff_params_ref = params
    if method == "jordan_wielandt_svd_power" and pt != "singular_value_power":
        eff_params_ref = MatrixPowersParams(
            matrix=params.matrix,
            power=params.power,
            problem_type="singular_value_power",
            row_index=params.row_index,
            col_index=params.col_index,
            norm_bound=params.norm_bound,
            quadrature=params.quadrature,
        )

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0 and not params.inverse:
        diagnostics.update(
            compute_exact_matrix_powers_reference(
                eff_params_ref,
                hp,
                resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update(
        {
            "method": method,
            "engine": "pennylane_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
            "state_preparation": (pt == "state_action"),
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
    if params.inverse:
        sub = sub.inverse()
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
