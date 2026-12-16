"""Native PennyLane synthesis engine for *Estimating Determinants and Other Spectral Sums*
(`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).

Synthesizes differentiable 2-qubit zero-Toffoli spectral-sum interferometers, Walsh–Hadamard
purified spectral propagators, and Pauli characteristic trace circuits natively via PennyLane
``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift differentiation with
respect to evaluation angle $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.spectral_sums.common import (
    compute_exact_spectral_sums_reference,
    evaluate_spectral_sum_exact,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.qiskit_impl import (
    ALGO_SLUG,
    _build_effective_hermitian_and_target_matrix,
    resolve_auto_spectral_sums_method,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
    SpectralSumsHyperparams,
    SpectralSumsParams,
    estimate_spectral_sums_complexity_profile,
    resolve_spectral_sums_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_controlled_pauli_hamiltonian_pl(
    ops: list[PennyLaneOpSpec],
    probe_w: int,
    sys_wires: Sequence[int],
    ham: PauliHamiltonian,
    theta_expr: Any,
) -> None:
    terms = [t for t in ham.terms if abs(float(np.real(t.coeff))) > 1e-14]
    is_commuting = all(
        t1.commutes_with(t2)
        for idx_i, t1 in enumerate(terms)
        for t2 in terms[idx_i + 1 :]
    )

    def _emit_term(t_item: Any, scale_factor: float) -> None:
        cv = float(np.real(t_item.coeff)) * scale_factor
        if abs(cv) <= 1e-15:
            return
        pstr = t_item.to_string()
        act = [(sys_wires[idx_q], ch) for idx_q, ch in enumerate(pstr) if ch != "I"]
        if not act:
            ops.append(PennyLaneOpSpec("RZ", (probe_w,), (-cv * theta_expr,)))
            return
        for qw, ch in act:
            if ch == "X":
                ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
            elif ch == "Y":
                ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (-0.5 * math.pi,)))
                ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
        tq = act[-1][0]
        for qw, _ in act[:-1]:
            ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
        ops.append(PennyLaneOpSpec("RZ", (tq,), (cv * theta_expr,)))
        ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
        ops.append(PennyLaneOpSpec("RZ", (tq,), (-cv * theta_expr,)))
        ops.append(PennyLaneOpSpec("CNOT", (probe_w, tq)))
        for qw, _ in reversed(act[:-1]):
            ops.append(PennyLaneOpSpec("CNOT", (qw, tq)))
        for qw, ch in act:
            if ch == "X":
                ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
            elif ch == "Y":
                ops.append(PennyLaneOpSpec("Hadamard", (qw,)))
                ops.append(PennyLaneOpSpec("PhaseShift", (qw,), (0.5 * math.pi,)))

    if is_commuting:
        for t in terms:
            _emit_term(t, 1.0)
    else:
        n_trot = 4
        half_s = 0.5 / n_trot
        for _ in range(n_trot):
            for t in terms:
                _emit_term(t, half_s)
            for t in reversed(terms):
                _emit_term(t, half_s)


def compile_pennylane_spectral_sums(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Estimating Determinants and Other Spectral Sums* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = SpectralSumsParams.from_dict(config.parameters)
    hp = SpectralSumsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_spectral_sums_specification(
        params.instance,
        problem_type=params.problem_type,
        matrix=params.matrix,
        adjacency_matrix=params.adjacency_matrix,
        dimension_n=params.dimension_n,
        row_sparsity=params.row_sparsity,
        schatten_p=params.schatten_p,
        inverse_temperature_beta=params.inverse_temperature_beta,
        mass_shift_mu=params.mass_shift_mu,
    )
    method = resolve_auto_spectral_sums_method(params, hp, resolved)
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
    is_circulant = fam == "circulant_spd" or "circulant_first_row" in resolved

    native_pl_ok = (
        method == "semiclassical_spectral_sum_interferometer"
        or (method == "walsh_circulant_fourier_logdet" and has_angle and not is_circulant and resolved.get("matrix") is not None)
        or (method == "schwinger_frullani_heat_kernel_lchs" and has_angle and resolved.get("matrix") is not None)
    ) and params.num_ctrl_qubits == 0 and config.compilation.compilation_mode != "resource_only"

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
        "matrix_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_spectral_sums_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}
    output_encoding = "hadamard_overlap"

    if method == "semiclassical_spectral_sum_interferometer":
        exact_s = evaluate_spectral_sum_exact(resolved)
        unnorm_target = float(exact_s["unnormalized_spectral_sum"])
        omega_freq = float(exact_s["normalized_spectral_sum"])
        if abs(omega_freq) <= 1e-12:
            omega_freq = 1.0

        tot_q = 2
        probe_w, sys_w = 0, 1
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            ops.append(PennyLaneOpSpec("RZ", (sys_w,), (omega_freq * th_expr,)))
            rescaling_factor = float(max(1, resolved["dimension_m"]))
        else:
            gamma_sc = max(1.0, 1.25 * abs(unnorm_target))
            ratio = max(-1.0, min(1.0, unnorm_target / gamma_sc))
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            ops.append(PennyLaneOpSpec("RZ", (sys_w,), (phi_num,)))
            rescaling_factor = gamma_sc
        ops.append(PennyLaneOpSpec("CNOT", (probe_w, sys_w)))
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())
        extra_meta["interferometer_frequency"] = omega_freq
    else:
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        q_sys = info["q_sys"]
        ham_h = PauliHamiltonian.from_matrix(info["h_pad"])
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        tot_q = 1 + 2 * q_sys
        probe_w = 0
        sys_wires = list(range(1, 1 + q_sys))
        bath_wires = list(range(1 + q_sys, tot_q))
        for j in range(q_sys):
            ops.append(PennyLaneOpSpec("Hadamard", (sys_wires[j],)))
            ops.append(PennyLaneOpSpec("CNOT", (sys_wires[j], bath_wires[j])))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        _append_controlled_pauli_hamiltonian_pl(ops, probe_w, sys_wires, ham_h, th_expr)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = 1.0
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_spectral_sums_reference(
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
                **extra_meta,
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
