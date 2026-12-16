"""Native Google Cirq synthesis engine for *Lattice Problems by Filtering*
(`lattice_problems_by_filtering` / `lattice_filtering`).

Synthesizes dyadic Regev / Aharonov–Ta-Shma dual-lattice phase-kickback interferometers
(`dyadic_qubit_clifford_filter` and `regev_dual_phase_interferometer`, including symbolic
``sympy`` angles) and full-rank / rank-deficient CLZ22 Gram–Schmidt filtering circuits
natively in Google Cirq with ``TQGSubroutineGate`` support.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from tqg.algorithms.optimization_numerics_ml.lattice_filtering.common import (
    build_error_amplitude_profile,
    compute_exact_lattice_filtering_reference,
    embed_qudit_unitary_on_qubits,
    evaluate_bdd_coset_overlap_exact,
    gram_schmidt_filtering_unitary,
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
from tqg.bridges.cross_language import cirq_to_ir, ir_to_cirq_ops
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def compile_cirq_lattice_filtering(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Google Cirq subroutine for *Lattice Problems by Filtering*."""
    import cirq
    import tqg
    from tqg.bridges.cross_language import qiskit_to_ir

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

    native_cirq_ok = (
        method in ("dyadic_qubit_clifford_filter", "regev_dual_phase_interferometer")
        and resolved["is_dyadic_modulus"]
    ) or (method == "gram_schmidt_slwe_filter" and not is_symbolic and b_bits <= 4)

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
        opt_c = circuit if is_symbolic else cirq_plugin.optimize_circuit(circuit, config.compilation)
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

    if method == "gram_schmidt_slwe_filter":
        prof = build_error_amplitude_profile(
            q,
            error_profile=ep,
            bound_b=resolved["bound_b"],
            laplace_scale=resolved["laplace_scale"],
            gaussian_width=resolved["gaussian_width"],
            edcp_gap_c=resolved["edcp_gap_c"],
        )
        gso = gram_schmidt_filtering_unitary(
            prof["amplitudes"],
            shift_y=resolved["filter_shift_y"],
            hidden_x=resolved["hidden_inner_product_x"],
        )
        psi_pad = np.zeros(1 << b_bits, dtype=complex)
        psi_pad[:q] = gso["psi_hidden"]
        u_pad, _ = embed_qudit_unitary_on_qubits(gso["unitary_u_y"])

        # Combine state preparation + NGSO filter directly in Cirq via elementary KAK / MatrixGate
        from qiskit import QuantumCircuit, transpile

        qc_tmp = QuantumCircuit(b_bits)
        from tqg.algorithms.optimization_numerics_ml.lattice_filtering.qiskit_impl import (
            _append_big_endian_complex_prep_qiskit,
        )
        from qiskit.circuit.library import UnitaryGate

        _append_big_endian_complex_prep_qiskit(qc_tmp, list(range(b_bits)), psi_pad, name="SLWE")
        qc_tmp.append(UnitaryGate(u_pad), list(reversed(range(b_bits))))
        tqc = transpile(qc_tmp, basis_gates=["u", "cx"], optimization_level=1)
        qs = list(cirq.LineQubit.range(b_bits))
        circuit.append(ir_to_cirq_ops(qiskit_to_ir(tqc), qs))
        data_qs: tuple[int, ...] = tuple(range(b_bits))
        ancilla_contract = AncillaContract()
        rescaling_factor = 1.0
        output_encoding = "filtering_distribution"
    else:
        # Native dyadic Regev / Aharonov-Ta-Shma dual-lattice phase interferometer in Cirq!
        bdd = evaluate_bdd_coset_overlap_exact(
            resolved["lattice_basis"], q, resolved["target_t"], gaussian_width=resolved["gaussian_width"]
        )
        psi_hat_vec = _embed_tensor_on_qubit_registers(bdd["psi_dual_fourier"], q, b_bits)
        mags = np.abs(psi_hat_vec)

        tot_sys = n * b_bits
        tot_q = 1 + tot_sys
        qs = list(cirq.LineQubit.range(tot_q))
        probe_q, sys_qs = qs[0], qs[1:]

        # Möttönen RY+CNOT tree lowered directly to native Cirq ops on big-endian sys_qs!
        prep_qc = build_mottonen_prep_circuit(mags, name="DualGaussian")
        from qiskit import QuantumCircuit

        qc_wrap = QuantumCircuit(tot_sys)
        qc_wrap.compose(prep_qc, qubits=list(reversed(range(tot_sys))), inplace=True)
        circuit.append(ir_to_cirq_ops(qiskit_to_ir(qc_wrap), sys_qs))

        circuit.append(cirq.H(probe_q))
        scale_expr: Any = (
            sym_theta
            if is_symbolic
            else (float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else 1.0)
        )
        for ax in range(n):
            t_coord = int(resolved["target_t"][ax]) % q
            if t_coord == 0:
                continue
            reg_qs = sys_qs[ax * b_bits : (ax + 1) * b_bits]
            for bit_j, qw in enumerate(reg_qs):
                base_phi = (2.0 * math.pi * t_coord * (1 << (b_bits - 1 - bit_j))) / float(q)
                half_phi = 0.5 * base_phi * scale_expr
                if is_symbolic:
                    circuit.append(cirq.rz(half_phi).on(probe_q))
                    circuit.append(cirq.rz(half_phi).on(qw))
                    circuit.append(cirq.CNOT(probe_q, qw))
                    circuit.append(cirq.rz(-half_phi).on(qw))
                    circuit.append(cirq.CNOT(probe_q, qw))
                elif abs(float(base_phi * scale_expr)) > 1e-15:
                    circuit.append(cirq.CZPowGate(exponent=float(base_phi * scale_expr) / math.pi).on(probe_q, qw))

        if params.quadrature == "imag":
            circuit.append((cirq.S**-1).on(probe_q))
        circuit.append(cirq.H(probe_q))

        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        diagnostics["zero_toffoli_dual_phase_kickback"] = True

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
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

    cirq_plugin = LanguageRegistry.get("cirq")
    optimized = circuit if is_symbolic else cirq_plugin.optimize_circuit(circuit, config.compilation)
    ir = cirq_to_ir(
        optimized,
        qubits=qs,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "cirq_native",
            "problem_type": pt,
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
