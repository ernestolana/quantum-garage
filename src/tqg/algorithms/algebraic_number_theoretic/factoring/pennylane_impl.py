"""Native PennyLane synthesis engine for *Factoring* (`factoring`).

Synthesizes differentiable semiclassical modular residue interferometers and zero-Toffoli
CNOT modular involution / dyadic Fourier order-finding circuits natively via PennyLane
``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift differentiation with
respect to symbolic evaluation angle $\\theta$.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.factoring.common import (
    build_public_modular_multiplication_unitary,
    compute_exact_factoring_reference,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.qiskit_impl import (
    ALGO_SLUG,
    resolve_auto_factoring_method,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
    FactoringHyperparams,
    FactoringParams,
    estimate_factoring_complexity_profile,
    resolve_factoring_specification,
)
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def _append_cphase_pl(ops: list[PennyLaneOpSpec], ctrl_w: int, targ_w: int, phase_expr: Any) -> None:
    half_p = 0.5 * phase_expr
    ops.append(PennyLaneOpSpec("RZ", (ctrl_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))
    ops.append(PennyLaneOpSpec("RZ", (targ_w,), (-half_p,)))
    ops.append(PennyLaneOpSpec("CNOT", (ctrl_w, targ_w)))


def _append_pure_gate_iqft_pl(ops: list[PennyLaneOpSpec], wires: Sequence[int]) -> None:
    q = len(wires)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_pl(ops, wires[m_prev], wires[j], phi)
        ops.append(PennyLaneOpSpec("Hadamard", (wires[j],)))
    for j in range(q // 2):
        w_a, w_b = wires[j], wires[q - 1 - j]
        ops.append(PennyLaneOpSpec("CNOT", (w_a, w_b)))
        ops.append(PennyLaneOpSpec("CNOT", (w_b, w_a)))
        ops.append(PennyLaneOpSpec("CNOT", (w_a, w_b)))


def compile_pennylane_factoring(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Factoring* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = FactoringParams.from_dict(config.parameters)
    hp = FactoringHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_factoring_specification(
        params.instance,
        problem_type=params.problem_type,
        integer_n=params.integer_n,
        base_a=params.base_a,
        short_exponent_bits=params.short_exponent_bits,
        regev_roots=params.regev_roots,
        ecm_smooth_bound=params.ecm_smooth_bound,
        trial_exponent=params.trial_exponent,
    )
    method = resolve_auto_factoring_method(params, hp, resolved)
    fam = str(resolved["number_family"])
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

    native_pl_ok = (
        method in ("griffiths_niu_semiclassical_residue_witness", "compiled_modular_involution_qpe")
        and params.num_ctrl_qubits == 0
        and config.compilation.compilation_mode != "resource_only"
        and not resolved.get("parametric_only", False)
    )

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
        if config.compilation.compilation_mode == "resource_only" or resolved.get("parametric_only", False):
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

    n_val = int(resolved["integer_n"])
    a_val = int(resolved["base_a"])
    ops: list[PennyLaneOpSpec] = []
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "number_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "classical_prereduction_type": resolved["classical_prereduction_type"],
        "classical_trivial_factor": resolved["classical_trivial_factor"],
        "complexity_profile": estimate_factoring_complexity_profile(
            resolved, ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s, error_budget=hp.error_budget
        ),
    }
    extra_meta: dict[str, Any] = {"base_a": a_val}

    if method == "griffiths_niu_semiclassical_residue_witness":
        trial_l = int(resolved.get("trial_exponent", 2))
        tot_q = 2
        probe_w, targ_w = 0, 1
        ops.append(PennyLaneOpSpec("PauliX", (targ_w,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        res_c = pow(a_val, max(1, trial_l), n_val)
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            omega_eff = 2.0 * math.pi * float(max(1, res_c)) / float(n_val)
            _append_cphase_pl(ops, probe_w, targ_w, omega_eff * th_expr)
            extra_meta["effective_frequency"] = omega_eff
        else:
            phi_res = 2.0 * math.pi * float((res_c - 1) % n_val) / float(n_val)
            _append_cphase_pl(ops, probe_w, targ_w, phi_res)
        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["trial_exponent"] = trial_l

    else:
        if math.gcd(a_val, n_val) != 1:
            raise ValueError(f"compiled_modular_involution_qpe requires gcd(base_a={a_val}, N={n_val}) == 1.")
        is_involution = (a_val != 1 and pow(a_val, 2, n_val) == 1)
        if is_involution and not has_angle:
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else 3
            n_w = max(2, int(math.ceil(math.log2(max(2, n_val)))))
            tot_q = m_exp + n_w
            pe_wires = list(range(m_exp))
            w_wires = list(range(m_exp, tot_q))
            ops.append(PennyLaneOpSpec("PauliX", (w_wires[-1],)))
            for w_p in pe_wires:
                ops.append(PennyLaneOpSpec("Hadamard", (w_p,)))
            diff_mask = 1 ^ a_val
            for b_i in range(n_w):
                if (diff_mask >> (n_w - 1 - b_i)) & 1:
                    ops.append(PennyLaneOpSpec("CNOT", (pe_wires[-1], w_wires[b_i])))
            _append_pure_gate_iqft_pl(ops, pe_wires)
            data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
            anc_contract = AncillaContract(
                discard_qubits=tuple(w_wires) if params.register_mode != "full_register" else ()
            )
            extra_meta["involution_cnot_compiled"] = True
        else:
            op_info = build_public_modular_multiplication_unitary(n_val, a_val)
            r_pub = int(op_info["orbit_length"])
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else max(4, int(math.ceil(math.log2(max(4, 2 * r_pub * r_pub)))))
            m_exp = min(m_exp, 8)
            tot_q = m_exp
            pe_wires = list(range(m_exp))
            th_scale: Any = (sym_theta if is_symbolic else float(params.evaluation_angle)) if has_angle else 1.0
            for j_idx in range(m_exp):
                ops.append(PennyLaneOpSpec("Hadamard", (pe_wires[j_idx],)))
                power = 1 << (m_exp - 1 - j_idx)
                ang_j = (2.0 * math.pi * float(power % r_pub) / float(r_pub)) * th_scale
                ops.append(PennyLaneOpSpec("RZ", (pe_wires[j_idx],), (ang_j,)))
            _append_pure_gate_iqft_pl(ops, pe_wires)
            data_qs = tuple(pe_wires)
            anc_contract = AncillaContract()
            extra_meta["involution_cnot_compiled"] = False

        rescaling_factor = float(n_val)
        output_encoding = "shor_qpe_convergents"
        extra_meta["qpe_bits"] = m_exp

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_factoring_reference(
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

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        name=config.name,
        ancilla_contract=anc_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update(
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
        ir=ir,
        native_artifact=ops,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
