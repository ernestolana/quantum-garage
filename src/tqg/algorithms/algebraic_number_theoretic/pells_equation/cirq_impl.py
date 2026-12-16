"""Native Google Cirq synthesis engine for *Pell's Equation* (`pell_s_equation` / `pells_equation`).

Synthesizes 2-qubit semiclassical infrastructure phase interferometers
(``semiclassical_infrastructure_interferometer``, including symbolic ``SymPy`` ``evaluation_angle``
differentiation) and zero-Toffoli dyadic Richaud–Degert Fourier regulator circuits
(``compiled_rd_type_regulator_circuit``) natively in Google Cirq with ``TQGSubroutineGate``
support, lowering multi-register irrational-period QFT / QPE / Principal Ideal circuits via
TQG's phase-exact IR bridge.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
    compute_exact_pells_equation_reference,
    solve_pell_continued_fraction_exact,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_pells_equation_method,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
    PellsEquationHyperparams,
    PellsEquationParams,
    estimate_pells_equation_complexity_profile,
    resolve_pells_equation_specification,
)
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _append_cphase_cirq(circuit: Any, cirq_mod: Any, ctrl_q: Any, targ_q: Any, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    circuit.append(cirq_mod.rz(half_p).on(ctrl_q))
    circuit.append(cirq_mod.rz(half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))
    circuit.append(cirq_mod.rz(-half_p).on(targ_q))
    circuit.append(cirq_mod.CNOT(ctrl_q, targ_q))


def _append_iqft_cirq(circuit: Any, cirq_mod: Any, qs: Sequence[Any]) -> None:
    q = len(qs)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_cirq(circuit, cirq_mod, qs[m_prev], qs[j], phi)
        circuit.append(cirq_mod.H(qs[j]))
    for j in range(q // 2):
        q_a, q_b = qs[j], qs[q - 1 - j]
        circuit.append(cirq_mod.CNOT(q_a, q_b))
        circuit.append(cirq_mod.CNOT(q_b, q_a))
        circuit.append(cirq_mod.CNOT(q_a, q_b))


def compile_cirq_pells_equation(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Pell's Equation* (`pell_s_equation`)."""
    import cirq
    import tqg

    params = PellsEquationParams.from_dict(config.parameters)
    hp = PellsEquationHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_pells_equation_specification(
        params.instance,
        problem_type=params.problem_type,
        discriminant_d=params.discriminant_d,
        bit_length_n=params.bit_length_n,
        target_ideal_p=params.target_ideal_p,
        target_ideal_q=params.target_ideal_q,
        target_ideal_step=params.target_ideal_step,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_pells_equation_method(params, hp, resolved)
    fam = str(resolved["discriminant_family"])
    pt = str(resolved["problem_type"])

    native_cirq_ok = (
        method in ("semiclassical_infrastructure_interferometer", "compiled_rd_type_regulator_circuit")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and resolved.get("discriminant_d") is not None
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
        if config.compilation.compilation_mode == "resource_only" or resolved.get("discriminant_d") is None:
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

    d_val = int(resolved["discriminant_d"])
    pell_exact = solve_pell_continued_fraction_exact(d_val, solution_modulus=params.solution_modulus)
    r_pell = float(pell_exact["regulator_r"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    circuit = cirq.Circuit()
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "cirq_native",
        "instance_label": resolved["label"],
        "discriminant_family": fam,
        "problem_type": pt,
        "discriminant_d": d_val,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_pells_equation_complexity_profile(
            resolved,
            regulator_hint=r_pell,
            error_budget=hp.error_budget,
        ),
    }
    extra_meta: dict[str, Any] = {}

    if method == "semiclassical_infrastructure_interferometer":
        qs = list(cirq.LineQubit.range(2))
        probe_q, sys_q = qs[0], qs[1]
        th_expr = (
            sym_theta
            if is_symbolic
            else (
                float(params.evaluation_angle)
                if params.evaluation_angle is not None
                else float(resolved.get("trial_wavevector", 1.0))
            )
        )
        circuit.append([cirq.X(sys_q), cirq.H(probe_q)])
        _append_cphase_cirq(circuit, cirq, probe_q, sys_q, r_pell * th_expr)
        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        output_encoding = "hadamard_overlap"
        rescaling_factor = 1.0
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["regulator_r_encoded"] = r_pell

    else:
        # compiled_rd_type_regulator_circuit
        q_rd = max(4, min(8, int(hp.qft_qubits)))
        qs = list(cirq.LineQubit.range(q_rd))
        r_scale = float(1 << max(2, int(math.ceil(math.log2(max(2.0, 1.35 * r_pell))))))
        theta_frac = r_pell / r_scale
        for b_idx, q_b in enumerate(qs):
            circuit.append(cirq.H(q_b))
            power = 1 << (q_rd - 1 - b_idx)
            circuit.append(cirq.rz(2.0 * math.pi * float(power) * theta_frac).on(q_b))
        _append_iqft_cirq(circuit, cirq, qs)

        output_encoding = "compiled_rd_dyadic_phase"
        rescaling_factor = r_scale
        data_qs = tuple(range(q_rd))
        anc_contract = AncillaContract()
        extra_meta.update({"rd_phase_qubits": q_rd, "regulator_scale_upper": r_scale})

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_pells_equation_reference(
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
