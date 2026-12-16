"""Native PennyLane synthesis engine for *Lattice Problems by Filtering*
(`lattice_problems_by_filtering` / `lattice_filtering`).

Synthesizes differentiable Regev / Aharonov–Ta-Shma dual-lattice phase-kickback
interferometers and CLZ22 Fourier-diagonal filtering circuits via PennyLane
``PennyLaneOpSpec`` tapes, enabling exact analytic Parameter-Shift differentiation
(``compute_observable_gradients``) with respect to target shift / filter dispersion
angle $\\theta$!
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.lattice_filtering.common import (
    compute_exact_lattice_filtering_reference,
    evaluate_bdd_coset_overlap_exact,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.qiskit_impl import (
    _embed_tensor_on_qubit_registers,
    resolve_auto_lattice_filtering_method,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import (
    ALGO_SLUG,
    LatticeFilteringHyperparams,
    LatticeFilteringParams,
    estimate_lattice_filtering_complexity_profile,
    resolve_lattice_filtering_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.pennylane_plugin import PennyLaneOpSpec, ir_to_pennylane_specs, pennylane_to_ir


def compile_pennylane_lattice_filtering(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Lattice Problems by Filtering* natively via PennyLane ``PennyLaneOpSpec`` tapes."""
    import tqg

    params = LatticeFilteringParams.from_dict(config.parameters)
    hp = LatticeFilteringHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_lattice_filtering_specification(
        params.instance,
        problem_type=params.problem_type,
        dimension_n=params.dimension_n,
        num_samples_m=params.num_samples_m,
        modulus_q=params.modulus_q,
        bound_b=params.bound_b,
        error_profile=params.error_profile,
        laplace_scale=params.laplace_scale,
        gaussian_width=params.gaussian_width,
        edcp_gap_c=params.edcp_gap_c,
        matrix_a=params.matrix_a,
        lattice_basis=params.lattice_basis,
        secret_s=params.secret_s,
        sample_vector_a=params.sample_vector_a,
        target_t=params.target_t,
        coset_offset_x=params.coset_offset_x,
        filter_shift_y=params.filter_shift_y,
    )
    method = resolve_auto_lattice_filtering_method(params, hp, resolved)
    pt = str(resolved["problem_type"])
    q = int(resolved["modulus_q"])
    n = int(resolved["dimension_n"])
    m = int(resolved["num_samples_m"])
    b_bits = int(resolved["bits_per_modulus"])
    ep = str(resolved["error_profile"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    ops: list[PennyLaneOpSpec] = []
    global_phase: Any = 0.0
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "pennylane_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "dimension_n": n,
        "num_samples_m": m,
        "modulus_q": q,
        "bits_per_modulus": b_bits,
        "error_profile": ep,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_lattice_filtering_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_phase = 1.0 + 0.0j

    if (
        config.compilation.compilation_mode != "resource_only"
        and method in ("dyadic_qubit_clifford_filter", "regev_dual_phase_interferometer")
        and resolved["is_dyadic_modulus"]
    ):
        from qiskit import QuantumCircuit

        bdd = evaluate_bdd_coset_overlap_exact(
            resolved["lattice_basis"], q, resolved["target_t"], gaussian_width=resolved["gaussian_width"]
        )
        psi_hat_vec = _embed_tensor_on_qubit_registers(bdd["psi_dual_fourier"], q, b_bits)
        mags = np.abs(psi_hat_vec)

        tot_sys = n * b_bits
        tot_q = 1 + tot_sys
        probe_w = 0
        sys_w = list(range(1, tot_q))

        prep_qc = build_mottonen_prep_circuit(mags, name="DualGaussian")
        qc_wrap = QuantumCircuit(tot_q)
        qc_wrap.compose(prep_qc, qubits=list(reversed(sys_w)), inplace=True)
        ops.extend(ir_to_pennylane_specs(qiskit_to_ir(qc_wrap)))

        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))
        scale_expr: Any = (
            sym_theta
            if is_symbolic
            else (float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0)
        )
        for ax in range(n):
            t_coord = int(resolved["target_t"][ax]) % q
            if t_coord == 0:
                continue
            reg_w = sys_w[ax * b_bits : (ax + 1) * b_bits]
            for bit_j, qw in enumerate(reg_w):
                base_phi = (2.0 * math.pi * t_coord * (1 << (b_bits - 1 - bit_j))) / float(q)
                half_phi = 0.5 * base_phi * scale_expr
                # Pure {RZ, CNOT} decomposition -> exact Parameter-Shift gradient compatibility!
                ops.append(PennyLaneOpSpec("RZ", (probe_w,), (half_phi,)))
                ops.append(PennyLaneOpSpec("RZ", (qw,), (half_phi,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
                ops.append(PennyLaneOpSpec("RZ", (qw,), (-half_phi,)))
                ops.append(PennyLaneOpSpec("CNOT", (probe_w, qw)))
                if not is_symbolic:
                    global_phase = float(global_phase) + 0.5 * float(half_phi)

        if params.quadrature == "imag":
            ops.append(PennyLaneOpSpec("PhaseShift", (probe_w,), (-0.5 * math.pi,)))
        ops.append(PennyLaneOpSpec("Hadamard", (probe_w,)))

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        diagnostics["zero_toffoli_dual_phase_kickback"] = True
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
        ops = ir_to_pennylane_specs(q_sub.ir)
        global_phase = q_sub.ir.global_phase
        tot_q = q_sub.num_qubits
        data_qs = q_sub.ir.data_qubits
        ancilla_contract = q_sub.ir.ancilla_contract
        rescaling_factor = float(q_sub.diagnostics.get("rescaling_factor", 1.0))
        output_encoding = str(q_sub.diagnostics.get("output_encoding", "filtering_distribution"))
        extra_phase = complex(
            float(q_sub.diagnostics.get("phase_factor_real", 1.0)),
            float(q_sub.diagnostics.get("phase_factor_imag", 0.0)),
        )

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_lattice_filtering_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_phase=extra_phase,
            )
        )
    else:
        diagnostics["rescaling_factor"] = rescaling_factor
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

    ir = pennylane_to_ir(
        ops,
        num_qubits=tot_q,
        global_phase=global_phase,
        name=config.name,
        ancilla_contract=ancilla_contract,
    )
    ir.data_qubits = data_qs
    ir.metadata.update(
        {"method": method, "engine": "pennylane_native", "problem_type": pt, "output_encoding": output_encoding}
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
