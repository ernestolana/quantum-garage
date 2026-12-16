"""Native Google Cirq synthesis engine for *Solving Linear Differential Equations*
(`solving_linear_differential_equations` / `linear_differential_equations`).

Synthesizes zero-Toffoli differentiable ODE spectral interferometers
(``semiclassical_ode_interferometer``), Walsh–Hadamard reaction-diffusion spectral propagators
(``childs_liu_spectral_chebyshev``), and Pauli-decomposed coupled-oscillator / wave Schrödinger
interferometers (``babbush_coupled_oscillators``, ``costa_wave_equation_hamiltonian``) natively
in Google Cirq with ``TQGSubroutineGate`` support, lowering multi-register history-state / LCHS /
FEM / $\\mathsf{DQC1}$ circuits via TQG's phase-exact IR bridge.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.common import (
    compute_exact_linear_differential_reference,
    evaluate_linear_ode_exact,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_linear_differential_method,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
    LinearDifferentialEquationsHyperparams,
    LinearDifferentialEquationsParams,
    estimate_linear_differential_complexity_profile,
    resolve_linear_differential_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_cphase_cirq(circuit: Any, cirq_mod: Any, ctrl_q: Any, targ_q: Any, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    circuit.append(cirq_mod.rz(half_p).on(ctrl_q))
    circuit.append(cirq_mod.rz(half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))
    circuit.append(cirq_mod.rz(-half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))


def compile_cirq_linear_differential_equations(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Solving Linear Differential Equations*."""
    import cirq
    import tqg

    params = LinearDifferentialEquationsParams.from_dict(config.parameters)
    hp = LinearDifferentialEquationsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_linear_differential_specification(
        params.instance,
        problem_type=params.problem_type,
        generator_a=params.generator_a,
        initial_x0=params.initial_x0,
        forcing_b=params.forcing_b,
        probe_c=params.probe_c,
        evolution_time=params.evolution_time,
        observable=params.observable,
        oscillator_masses=params.oscillator_masses,
        oscillator_wall_springs=params.oscillator_wall_springs,
        oscillator_couplings=params.oscillator_couplings,
        initial_displacements=params.initial_displacements,
        initial_velocities=params.initial_velocities,
        walsh_gamma_decay=params.walsh_gamma_decay,
        walsh_diffusion_weights=params.walsh_diffusion_weights,
        circulant_first_row=params.circulant_first_row,
        wave_speed=params.wave_speed,
    )
    method = resolve_auto_linear_differential_method(params, hp, resolved)
    fam = str(resolved["ode_family"])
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

    native_cirq_ok = (
        resolved.get("generator_a") is not None
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and (
            method == "semiclassical_ode_interferometer"
            or (method == "childs_liu_spectral_chebyshev" and fam == "walsh_spectral" and "walsh_diffusion_weights" in resolved and has_angle)
            or (method in ("babbush_coupled_oscillators", "costa_wave_equation_hamiltonian") and resolved["is_skew_hermitian"] and has_angle)
        )
    )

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
        "ode_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_linear_differential_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}
    omega_scale = float(resolved["spectral_norm_a"]) if float(resolved["spectral_norm_a"]) > 1e-12 else 1.0

    if method == "semiclassical_ode_interferometer":
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
            _append_cphase_cirq(circuit, cirq, probe_q, sys_q, omega_scale * th_expr)
            if params.quadrature == "imag":
                circuit.append((cirq.S**-1).on(probe_q))
            circuit.append(cirq.H(probe_q))
            rescaling_factor = 1.0
        else:
            info_ex = evaluate_linear_ode_exact(resolved)
            if pt == "solution_bilinear_overlap":
                val_t = info_ex["exact_bilinear_overlap_imag"] if params.quadrature == "imag" else info_ex["exact_bilinear_overlap_real"]
            elif pt == "dqc1_propagator_trace":
                val_t = info_ex["exact_normalized_trace_imag"] if params.quadrature == "imag" else info_ex["exact_normalized_trace_real"]
            else:
                val_t = info_ex["exact_observable_expectation"]
            r_scale = max(1.0, 1.25 * abs(float(val_t)))
            theta_enc = math.acos(max(-1.0, min(1.0, float(val_t) / r_scale)))
            circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
            _append_cphase_cirq(circuit, cirq, probe_q, sys_q, theta_enc)
            circuit.append(cirq.H(probe_q))
            rescaling_factor = r_scale

        output_encoding = "hadamard_overlap"
        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())
        extra_meta["phase_scale"] = omega_scale

    elif method == "childs_liu_spectral_chebyshev":
        nu_w = [float(x) for x in resolved["walsh_diffusion_weights"]]
        q_w = len(nu_w)
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
        tot_q = 1 + q_w
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, v_qs = qs[0], qs[1:]
        circuit.append(cirq.X(v_qs[-1]))
        circuit.append(cirq.H(probe_q))
        circuit.append(cirq.H.on_each(*v_qs))
        for bit_i in range(q_w):
            _append_cphase_cirq(circuit, cirq, probe_q, v_qs[q_w - 1 - bit_i], -2.0 * nu_w[bit_i] * th_expr)
        circuit.append(cirq.H.on_each(*v_qs))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    else:
        a_mat = np.asarray(resolved["generator_a"], dtype=np.complex128)
        n_dim = int(resolved["dimension_n"])
        q_sys = int(resolved["qubit_count_q"])
        d_pad = 1 << q_sys
        h_eff = 1j * a_mat
        h_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        h_pad[:n_dim, :n_dim] = 0.5 * (h_eff + h_eff.conj().T)
        ham_p = PauliHamiltonian.from_matrix(h_pad)
        th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

        tot_q = 1 + q_sys
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, v_qs = qs[0], qs[1:]
        circuit.append(cirq.X(v_qs[-1]))
        circuit.append(cirq.H(probe_q))
        for term in ham_p.terms:
            c_val = float(np.real(term.coeff))
            if abs(c_val) <= 1e-14:
                continue
            active = [(v_qs[idx_q], ch) for idx_q, ch in term.paulis]
            if not active:
                circuit.append(cirq.rz(-c_val * th_expr).on(probe_q))
                continue
            for qw, ch in active:
                if ch == "X":
                    circuit.append(cirq.H(qw))
                elif ch == "Y":
                    circuit.append((cirq.S**-1).on(qw))
                    circuit.append(cirq.H(qw))
            targ_q = active[-1][0]
            for qw, _ in active[:-1]:
                circuit.append(cirq.CNOT(qw, targ_q))
            circuit.append(cirq.rz(c_val * th_expr).on(targ_q))
            circuit.append(cirq.CNOT(probe_q, targ_q))
            circuit.append(cirq.rz(-c_val * th_expr).on(targ_q))
            circuit.append(cirq.CNOT(probe_q, targ_q))
            for qw, _ in reversed(active[:-1]):
                circuit.append(cirq.CNOT(qw, targ_q))
            for qw, ch in active:
                if ch == "X":
                    circuit.append(cirq.H(qw))
                elif ch == "Y":
                    circuit.append(cirq.H(qw))
                    circuit.append(cirq.S(qw))
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_linear_differential_reference(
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
                "rescaling_factor": float(rescaling_factor),
                "output_encoding": output_encoding,
                "phase_factor_real": 1.0,
                "phase_factor_imag": 0.0,
                "phase_scale": omega_scale,
                **extra_meta,
            }
        )

    cirq_plugin = LanguageRegistry.get("cirq")
    opt_c = cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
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
        ir=ir,
        native_artifact=opt_c,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
