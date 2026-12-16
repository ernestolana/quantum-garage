"""Native Google Cirq synthesis engine for *Estimating Determinants and Other Spectral Sums*
(`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).

Synthesizes differentiable 2-qubit zero-Toffoli spectral-sum interferometers
(``semiclassical_spectral_sum_interferometer``), Walsh–Hadamard purified spectral
propagators (``walsh_circulant_fourier_logdet``), and symbolic ``sympy`` Pauli spectral
characteristic traces (``schwinger_frullani_heat_kernel_lchs``) natively in Google Cirq
with ``TQGSubroutineGate`` composition, lowering multi-register QPE / QSVT / LCU / QAE
subroutines via TQG's phase-exact IR bridge.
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
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_controlled_pauli_hamiltonian_cirq(
    circuit: Any,
    cirq_mod: Any,
    probe_q: Any,
    sys_qs: Sequence[Any],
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
        act = [(sys_qs[idx_q], ch) for idx_q, ch in enumerate(pstr) if ch != "I"]
        if not act:
            circuit.append(cirq_mod.rz(-cv * theta_expr).on(probe_q))
            return
        for qw, ch in act:
            if ch == "X":
                circuit.append(cirq_mod.H(qw))
            elif ch == "Y":
                circuit.append((cirq_mod.S**-1).on(qw))
                circuit.append(cirq_mod.H(qw))
        tq = act[-1][0]
        for qw, _ in act[:-1]:
            circuit.append(cirq_mod.CNOT(qw, tq))
        circuit.append(cirq_mod.rz(cv * theta_expr).on(tq))
        circuit.append(cirq_mod.CNOT(probe_q, tq))
        circuit.append(cirq_mod.rz(-cv * theta_expr).on(tq))
        circuit.append(cirq_mod.CNOT(probe_q, tq))
        for qw, _ in reversed(act[:-1]):
            circuit.append(cirq_mod.CNOT(qw, tq))
        for qw, ch in act:
            if ch == "X":
                circuit.append(cirq_mod.H(qw))
            elif ch == "Y":
                circuit.append(cirq_mod.H(qw))
                circuit.append(cirq_mod.S(qw))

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


def compile_cirq_spectral_sums(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Estimating Determinants and Other Spectral Sums*."""
    import cirq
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

    native_cirq_ok = (
        method == "semiclassical_spectral_sum_interferometer"
        or (method == "walsh_circulant_fourier_logdet" and has_angle and not is_circulant and resolved.get("matrix") is not None)
        or (method == "schwinger_frullani_heat_kernel_lchs" and has_angle and resolved.get("matrix") is not None)
    ) and params.num_ctrl_qubits == 0 and config.compilation.compilation_mode != "resource_only"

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

        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.CNOT(probe_q, sys_q))
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            circuit.append(cirq.rz(omega_freq * th_expr).on(sys_q))
            rescaling_factor = float(max(1, resolved["dimension_m"]))
        else:
            gamma_sc = max(1.0, 1.25 * abs(unnorm_target))
            ratio = max(-1.0, min(1.0, unnorm_target / gamma_sc))
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            circuit.append(cirq.rz(phi_num).on(sys_q))
            rescaling_factor = gamma_sc
        circuit.append(cirq.CNOT(probe_q, sys_q))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())
        extra_meta["interferometer_frequency"] = omega_freq
    else:
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        q_sys = info["q_sys"]
        ham_h = PauliHamiltonian.from_matrix(info["h_pad"])
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        tot_q = 1 + 2 * q_sys
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q = qs[0]
        sys_qs = qs[1 : 1 + q_sys]
        bath_qs = qs[1 + q_sys : tot_q]
        for j in range(q_sys):
            circuit.append(cirq.H(sys_qs[j]))
            circuit.append(cirq.CNOT(sys_qs[j], bath_qs[j]))
        circuit.append(cirq.H(probe_q))
        _append_controlled_pauli_hamiltonian_cirq(circuit, cirq, probe_q, sys_qs, ham_h, th_expr)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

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
