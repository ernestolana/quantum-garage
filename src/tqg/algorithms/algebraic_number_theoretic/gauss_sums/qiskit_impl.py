"""Native Qiskit synthesis engine for *Gauss Sums* (`gauss_sums`).

Implements 11 composable quantum Fourier, multiplicative-inversion, finite-ring unit,
discrete-log reduction, Potts/cyclic-code, cyclotomic Jacobi-factorial, clean-ancilla,
$\\mathsf{DQC1}$, and zero-Toffoli dyadic/interferometric synthesis strategies grounded in
the Quantum Algorithm Zoo entry and its foundational references:
1. ``vandam_seroussi_qpe``: van Dam & Seroussi's (`arXiv:quant-ph/0207131` [Zoo #90]) canonical
   eigenstate Quantum Phase Estimation on $W_a = U_{\\mathrm{inv}} \\circ \\mathrm{QFT}_{R^+} \\circ M_a$
   acting on $|\\chi^\\times\\rangle$, estimating $\\varphi(a, \\chi^\\times)$ where $G = \\sqrt{|R|} e^{i\\varphi}$.
2. ``vandam_seroussi_hadamard_test``: Direct probe-controlled Hadamard interferometer on $W_a$
   (and unit-overlap kernel for general non-unit shifts $a \\notin R^\\times$), yielding exact
   $\\mathrm{Re}(G)$ and $\\mathrm{Im}(G)$ across all finite fields and finite rings `[Zoo #90]`.
3. ``binary_extension_trace_fourier``: Explicit gate-level non-cyclic additive Fourier synthesis
   $\\mathrm{QFT}_{\\mathbb{F}_{2^r}^+, \\mathrm{Tr}} = L_{T^{-1}} \\circ H^{\\otimes r}$ using Hadamards and
   Gaussian-eliminated $\\mathrm{GL}_r(\\mathbb{F}_2)$ CNOT networks `[Zoo #90, Sec. 4]`.
4. ``finite_ring_unit_character_qpe``: Gauss sum estimation over the unit group $R^\\times = (\\mathbb{Z}/N\\mathbb{Z})^\\times$
   of a composite ring across primitive, imprimitive, non-cyclic CRT, and Ramanujan characters `[Zoo #90, Sec. 5]`.
5. ``dlp_via_gauss_phase_shift``: Polynomial-time reduction $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$
   via QPE on the relative Gauss shift operator $W_b^\\dagger W_1$ (`eigenvalue = e^{+2\\pi i s/(p-1)}`) `[Zoo #90, Thm. 2]`.
6. ``potts_iccc_gauss_interferometer``: Geraci & Lidar's `[Zoo #47]` / Geraci & Van Bussel's `[Zoo #46]`
   $\\mathrm{ICCC}_\\varepsilon$ Potts partition function & McEliece cyclic-code Gauss-sum interferometer.
7. ``tal_jacobi_factorial_qpe``: Tal's (`arXiv:2607.29453` [Zoo #620], 2026) cyclotomic Jacobi-sum
   $J(\\chi_{-a}, \\chi_{-1}) / \\sqrt{p}$ QPE circuit for sub-$\\sqrt{p}$ modular factorials $n! \\bmod p$ and $n! \\bmod p^2$.
8. ``kitaev_clean_ancilla_gauss_qpe``: Clean-ancilla Gauss phase estimation uncomputing the
   $|\\chi^\\times\\rangle$ finite-field register cleanly back to $|0\\dots 0\\rangle$ via $U_{\\mathrm{prep}}^\\dagger$.
9. ``compiled_dyadic_gauss_circuit``: Zero-Toffoli `{H, RZ, CNOT}` dyadic Gauss-phase Fourier circuit
   compiled identically across Qiskit, Cirq, PennyLane, and Qrisp.
10. ``dqc1_gauss_trace_witness``: One-clean-qubit ($\\mathsf{DQC1}$) purified trace witness of the
    dyadic Gauss character operator.
11. ``semiclassical_gauss_interferometer``: 2-qubit zero-Toffoli `{H, Sdg, RZ, CNOT}` differentiable
    Gauss-phase interferometer with ``SymPy`` symbolic parameter binding and OpenQASM 3.0 export.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate

from tqg.algorithms.algebraic_number_theoretic.gauss_sums.common import (
    build_binary_extension_trace_cnot_network,
    build_vandam_seroussi_gauss_operators,
    compute_exact_gauss_sums_reference,
    tapered_qpe_window_weights,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
    ALGO_SLUG,
    GaussSumsHyperparams,
    GaussSumsParams,
    estimate_gauss_sums_complexity_profile,
    resolve_gauss_sums_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _sympy_to_qiskit_param(expr: Any, sym_cache: dict[str, Parameter]) -> Any:
    if isinstance(expr, (int, float)):
        return float(expr)
    if not isinstance(expr, sp.Basic) or not expr.free_symbols:
        return float(expr)
    subs_map: dict[sp.Symbol, Parameter] = {}
    for s in sorted(expr.free_symbols, key=lambda x: x.name):
        if s.name not in sym_cache:
            sym_cache[s.name] = Parameter(s.name)
        subs_map[s] = sym_cache[s.name]

    def _conv(e: sp.Basic) -> Any:
        if e.is_Number:
            return float(e.evalf())
        if isinstance(e, sp.Symbol):
            return subs_map[e]
        if isinstance(e, sp.Add):
            acc = _conv(e.args[0])
            for a in e.args[1:]:
                acc = acc + _conv(a)
            return acc
        if isinstance(e, sp.Mul):
            acc = _conv(e.args[0])
            for a in e.args[1:]:
                acc = acc * _conv(a)
            return acc
        raise ValueError(f"Non-polynomial SymPy expression '{expr}' cannot be lowered into Qiskit ParameterExpression.")

    return _conv(sp.expand(expr))


def _append_cphase_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    ctrl_w: int,
    targ_w: int,
    phase_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    half_p = _sympy_to_qiskit_param(0.5 * phase_expr, sym_cache)
    neg_half_p = _sympy_to_qiskit_param(-0.5 * phase_expr, sym_cache)
    qc.rz(half_p, ctrl_w)
    qc.rz(half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    qc.rz(neg_half_p, targ_w)
    qc.cx(ctrl_w, targ_w)


def _append_iqft_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    sym_cache: dict[str, Parameter],
) -> None:
    q = len(wires)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_zero_toffoli_qiskit(qc, wires[m_prev], wires[j], phi, sym_cache)
        qc.h(wires[j])
    for j in range(q // 2):
        wa, wb = wires[j], wires[q - 1 - j]
        qc.cx(wa, wb)
        qc.cx(wb, wa)
        qc.cx(wa, wb)


def _append_real_state_prep_big_endian_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "Prep",
) -> None:
    vec = np.asarray(amps_big, dtype=float)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-30:
        return
    vec = vec / norm
    prep_qc = build_mottonen_prep_circuit(np.abs(vec), name=name)
    qc.compose(prep_qc, qubits=list(reversed(wires)), inplace=True)
    if np.any(vec < -1e-14):
        signs = [-1.0 + 0.0j if vec[i] < -1e-14 else 1.0 + 0.0j for i in range(len(vec))]
        qc.append(DiagonalGate(signs), list(reversed(wires)))


def _append_telescoped_qpe_powers_qiskit(
    qc: QuantumCircuit,
    pe_wires: Sequence[int],
    sys_wires: Sequence[int],
    unitary_big: np.ndarray,
    *,
    label: str = "W_Gauss",
) -> None:
    """Apply $\\prod_{b=0}^{m-1} \\mathrm{ctrl}_{\\text{pe}[b]}(U^{2^{m-1-b}})$ via exact complex Schur telescoping."""
    t_mat, z_mat = scipy.linalg.schur(np.asarray(unitary_big, dtype=complex), output="complex")
    eigs = np.diag(t_mat)
    eigs = eigs / np.maximum(1e-30, np.abs(eigs))
    n_s = len(eigs)
    rev_sys = list(reversed(sys_wires))
    qc.append(UnitaryGate(z_mat.conj().T, label=f"{label}_eig_dag"), rev_sys)
    m_bits = len(pe_wires)
    for b_idx in range(m_bits):
        power = 1 << (m_bits - 1 - b_idx)
        eig_p = eigs ** power
        diag_entries = [1.0 + 0.0j] * n_s + [complex(v) for v in eig_p]
        qc.append(DiagonalGate(diag_entries), rev_sys + [pe_wires[b_idx]])
    qc.append(UnitaryGate(z_mat, label=f"{label}_eig"), rev_sys)


def compute_dyadic_gauss_scale(ref: dict[str, Any]) -> float:
    return float(ref["phase_scale"])


def resolve_auto_gauss_sums_method(
    params: GaussSumsParams,
    hp: GaussSumsHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["domain_family"])

    if is_sym or pt == "gauss_phase_witness" or params.evaluation_angle is not None:
        return "semiclassical_gauss_interferometer"
    if pt == "discrete_log_via_gauss_sum":
        return "dlp_via_gauss_phase_shift"
    if pt == "potts_cyclic_gauss_partition":
        return "potts_iccc_gauss_interferometer"
    if pt == "modular_factorial_jacobi_sum":
        return "tal_jacobi_factorial_qpe"
    if fam == "finite_ring":
        return "finite_ring_unit_character_qpe"
    if fam == "extension_field" and resolved.get("field_p") == 2:
        return "binary_extension_trace_fourier"
    return "vandam_seroussi_qpe"


def compile_qiskit_gauss_sums(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Gauss Sums* (`gauss_sums`)."""
    params = GaussSumsParams.from_dict(config.parameters)
    hp = GaussSumsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_gauss_sums_specification(
        params.instance,
        problem_type=params.problem_type,
        field_p=params.field_p,
        extension_r=params.extension_r,
        irreducible_poly=params.irreducible_poly,
        ring_modulus_n=params.ring_modulus_n,
        bit_length_n=params.bit_length_n,
        primitive_root=params.primitive_root,
        multiplicative_index_k=params.multiplicative_index_k,
        unit_character_exponents=params.unit_character_exponents,
        additive_shift_a=params.additive_shift_a,
        dlp_target_b=params.dlp_target_b,
        cyclic_index_n=params.cyclic_index_n,
        potts_inverse_temp=params.potts_inverse_temp,
        factorial_n=params.factorial_n,
        factorial_divisor_d=params.factorial_divisor_d,
    )
    method = resolve_auto_gauss_sums_method(params, hp, resolved)
    fam = str(resolved["domain_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_gauss_sums_resources

        rep = estimate_gauss_sums_resources(
            resolved,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=(0,),
            ancilla_contract=AncillaContract(discard_qubits=tuple(range(1, rep.total_logical_qubits))),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": rep.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qiskit",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": rep.to_dict(), "selected_method": method},
        )

    if resolved.get("parametric_only", False):
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-bit/high-degree parametric benchmark; "
            "use compilation_mode='resource_only', `tqg.analyze_gauss_sums(...)`, "
            "or `tqg.estimate_gauss_sums_resources(...)`."
        )

    ref = compute_exact_gauss_sums_reference(params, hp, resolved)
    exact = ref["exact_invariants"]
    q_card = int(ref["cardinality"])
    phase_scale = compute_dyadic_gauss_scale(ref)

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "domain_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "cardinality": q_card,
        "num_units": int(ref["num_units"]),
        "gauss_sum_real": float(ref["gauss_sum_real"]),
        "gauss_sum_imag": float(ref["gauss_sum_imag"]),
        "gauss_sum_magnitude": float(ref["gauss_sum_magnitude"]),
        "normalized_gauss_real": float(ref["normalized_gauss_real"]),
        "normalized_gauss_imag": float(ref["normalized_gauss_imag"]),
        "gauss_phase_radians": float(ref["gauss_phase_radians"]),
        "gauss_phase_fraction": float(ref["gauss_phase_fraction"]),
        "phase_scale": phase_scale,
        "complexity_profile": estimate_gauss_sums_complexity_profile(resolved, error_budget=hp.error_budget),
        "exact_reference": ref,
    }
    if "dlp_reduction" in exact:
        diagnostics["recovered_discrete_log_s"] = exact["dlp_reduction"]["recovered_discrete_log_s"]
    if "potts_iccc" in exact:
        diagnostics["potts_partition_function"] = exact["potts_iccc"]["potts_partition_function"]
        diagnostics["coset_hamming_weights"] = exact["potts_iccc"]["coset_hamming_weights"]
    if "tal_modular_factorial" in exact:
        diagnostics["reconstructed_factorial_mod_p"] = exact["tal_modular_factorial"]["reconstructed_factorial_mod_p"]
        diagnostics["exact_factorial_mod_p_squared"] = exact["tal_modular_factorial"]["exact_factorial_mod_p_squared"]

    sym_cache: dict[str, Parameter] = {}
    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()
    output_encoding = "phase_distribution"
    rescaling_factor = math.sqrt(float(q_card))

    # ------------------------------------------------------------------
    # 1. semiclassical_gauss_interferometer (Zero-Toffoli 2Q Differentiable)
    # ------------------------------------------------------------------
    if method == "semiclassical_gauss_interferometer":
        qc = QuantumCircuit(2, name=config.name)
        angle_expr: Any = (
            sym_theta * phase_scale
            if is_symbolic
            else float(params.evaluation_angle if params.evaluation_angle is not None else 1.0) * phase_scale
        )
        qc.h(0)
        qc.cx(0, 1)
        qc.rz(_sympy_to_qiskit_param(angle_expr, sym_cache), 0)
        qc.cx(0, 1)
        if params.quadrature == "imag":
            qc.sdg(0)
        qc.h(0)
        data_qubits = (0,)
        ancilla_contract = AncillaContract(ancilla_qubits=(1,))
        output_encoding = "interferometer_z0"
        diagnostics.update(
            {
                "zero_toffoli": True,
                "clean_ancilla_zero_probability": 1.0,
                "interferometer_expectation_z0": ref["interferometer_expectation_z0"],
                "interferometer_analytic_grad": ref["interferometer_analytic_grad"],
            }
        )

    # ------------------------------------------------------------------
    # 2. compiled_dyadic_gauss_circuit (Zero-Toffoli Multi-SDK Dyadic QFT)
    # ------------------------------------------------------------------
    elif method == "compiled_dyadic_gauss_circuit":
        q_reg = max(2, min(4, int(hp.qft_precision_qubits)))
        qc = QuantumCircuit(q_reg, name=config.name)
        for w in range(q_reg):
            qc.h(w)
        for w in range(q_reg):
            bit_weight = float(1 << (q_reg - 1 - w))
            qc.rz(phase_scale * bit_weight, w)
        _append_iqft_zero_toffoli_qiskit(qc, list(range(q_reg)), sym_cache)
        data_qubits = tuple(range(q_reg))
        output_encoding = "dyadic_qft_distribution"
        diagnostics.update({"zero_toffoli": True, "qft_qubits": q_reg})

    # ------------------------------------------------------------------
    # 3. dqc1_gauss_trace_witness (Zero-Toffoli One-Clean-Qubit Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_gauss_trace_witness":
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, q_card))))))
        n_total = 1 + 2 * m_work
        qc = QuantumCircuit(n_total, name=config.name)
        ctrl = 0
        sys_wires = list(range(1, 1 + m_work))
        pur_wires = list(range(1 + m_work, n_total))
        for sw, pw in zip(sys_wires, pur_wires):
            qc.h(sw)
            qc.cx(sw, pw)
        qc.h(ctrl)
        for idx, sw in enumerate(sys_wires):
            bit_weight = float(1 << (m_work - 1 - idx))
            _append_cphase_zero_toffoli_qiskit(qc, ctrl, sw, phase_scale * bit_weight, sym_cache)
        if params.quadrature == "imag":
            qc.sdg(ctrl)
        qc.h(ctrl)

        dim_w = 1 << m_work
        diag_phases = np.array([np.exp(1j * phase_scale * x) for x in range(dim_w)], dtype=np.complex128)
        norm_trace = complex(np.mean(diag_phases))
        exp_val = float(np.imag(norm_trace) if params.quadrature == "imag" else np.real(norm_trace))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, n_total)))
        output_encoding = "dqc1_trace_z0"
        diagnostics.update(
            {
                "zero_toffoli": True,
                "dqc1_normalized_trace_real": float(np.real(norm_trace)),
                "dqc1_normalized_trace_imag": float(np.imag(norm_trace)),
                "dqc1_expectation_z0": exp_val,
            }
        )

    # ------------------------------------------------------------------
    # 4. vandam_seroussi_qpe (van Dam & Seroussi [Zoo #90] Eigenstate QPE)
    # ------------------------------------------------------------------
    elif method == "vandam_seroussi_qpe":
        ops = build_vandam_seroussi_gauss_operators(resolved)
        q_sys = int(ops["q_sys"])
        m_qpe = max(2, min(5, int(hp.num_phase_qubits)))
        tot_q = m_qpe + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))

        qc.append(UnitaryGate(ops["u_prep_chi"], label="Prep_Chi"), list(reversed(sys_w)))
        w_tap, c_tap = tapered_qpe_window_weights(m_qpe, tapered=hp.tapered_qpe_window)
        if hp.tapered_qpe_window and m_qpe >= 2:
            _append_real_state_prep_big_endian_qiskit(qc, pe_w, w_tap, name="Gauss_QPE_Taper")
        else:
            for qw in pe_w:
                qc.h(qw)

        _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, ops["w_a"], label="W_a")
        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        data_qubits = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "vandam_seroussi_qpe"
        diagnostics.update({"phase_qubits": m_qpe, "qpe_taper_normalization": c_tap})

    # ------------------------------------------------------------------
    # 5. vandam_seroussi_hadamard_test (Direct Quadrature Hadamard Test [Zoo #90])
    # ------------------------------------------------------------------
    elif method == "vandam_seroussi_hadamard_test":
        ops = build_vandam_seroussi_gauss_operators(resolved)
        q_sys = int(ops["q_sys"])
        tot_q = 1 + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        if ops["shift_is_unit"]:
            qc.append(UnitaryGate(ops["u_prep_chi"], label="Prep_Chi"), list(reversed(sys_w)))
            qc.h(probe_w)
            qc.append(UnitaryGate(ops["w_a"], label="W_a").control(1), [probe_w] + list(reversed(sys_w)))
            rescaling_factor = math.sqrt(float(q_card))
        else:
            qc.h(probe_w)
            qc.append(
                UnitaryGate(ops["u_overlap_general"], label="U_GaussOverlap").control(1),
                [probe_w] + list(reversed(sys_w)),
            )
            rescaling_factor = math.sqrt(float(q_card) * float(ops["num_units"]))

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "hadamard_overlap"
        diagnostics["rescaling_factor"] = rescaling_factor

    # ------------------------------------------------------------------
    # 6. binary_extension_trace_fourier (Explicit H^r + GL_r(F_2) CNOT QFT [Zoo #90])
    # ------------------------------------------------------------------
    elif method == "binary_extension_trace_fourier":
        ops = build_vandam_seroussi_gauss_operators(resolved)
        q_sys = int(ops["q_sys"])
        tot_q = 1 + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        qc.append(UnitaryGate(ops["u_prep_chi"], label="Prep_Chi_GF2r"), list(reversed(sys_w)))

        # Build W_a explicitly from M_a, gate-level H^{\otimes r} + GL_r(F_2) CNOT trace-dual QFT, and U_inv!
        w_sub = QuantumCircuit(q_sys, name="W_GF2r_TraceQFT")
        if fam == "extension_field" and resolved.get("field_p") == 2 and int(resolved["extension_r"]) == q_sys:
            r_deg = int(resolved["extension_r"])
            tr_net = build_binary_extension_trace_cnot_network(r_deg, resolved["irreducible_poly"])
            if ops["shift_is_unit"] and int(resolved["additive_shift_a"]) % q_card != 1:
                w_sub.append(UnitaryGate(ops["m_a"], label="Mul_a"), list(reversed(range(q_sys))))
            for b_q in range(q_sys):
                w_sub.h(b_q)
            for c_idx, t_idx in tr_net["cnot_pairs"]:
                w_sub.cx(c_idx, t_idx)
            w_sub.append(UnitaryGate(ops["u_inv"], label="Inv_GF2r"), list(reversed(range(q_sys))))
            diagnostics["trace_cnot_count"] = len(tr_net["cnot_pairs"])
            diagnostics["additive_qft_zero_toffoli"] = True
        else:
            w_sub.append(UnitaryGate(ops["w_a"], label="W_a"), list(reversed(range(q_sys))))

        qc.h(probe_w)
        qc.compose(w_sub.to_gate().control(1), qubits=[probe_w] + sys_w, inplace=True)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = math.sqrt(float(q_card))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "hadamard_overlap"
        diagnostics["rescaling_factor"] = rescaling_factor

    # ------------------------------------------------------------------
    # 7. finite_ring_unit_character_qpe (Finite Ring (Z/NZ)^* Unit Gauss Sums [Zoo #90])
    # ------------------------------------------------------------------
    elif method == "finite_ring_unit_character_qpe":
        ops = build_vandam_seroussi_gauss_operators(resolved)
        q_sys = int(ops["q_sys"])
        # Primitive unit character + unit shift -> |G_N| == sqrt(N), exact eigenstate QPE!
        # Imprimitive or Ramanujan sum -> exact unit-overlap Hadamard interferometer!
        if exact["is_primitive_character"] and ops["shift_is_unit"]:
            m_qpe = max(2, min(5, int(hp.num_phase_qubits)))
            tot_q = m_qpe + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            pe_w = list(range(m_qpe))
            sys_w = list(range(m_qpe, tot_q))
            qc.append(UnitaryGate(ops["u_prep_chi"], label="Prep_RingChi"), list(reversed(sys_w)))
            for qw in pe_w:
                qc.h(qw)
            _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, ops["w_a"], label="W_Ring")
            qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))
            data_qubits = tuple(pe_w)
            ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
            output_encoding = "finite_ring_qpe"
            diagnostics["phase_qubits"] = m_qpe
        else:
            tot_q = 1 + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, tot_q))
            qc.h(probe_w)
            qc.append(
                UnitaryGate(ops["u_overlap_general"], label="U_RingGaussOverlap").control(1),
                [probe_w] + list(reversed(sys_w)),
            )
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = math.sqrt(float(q_card) * float(ops["num_units"]))
            data_qubits = (0,)
            ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
            output_encoding = "hadamard_overlap"
            diagnostics["rescaling_factor"] = rescaling_factor

    # ------------------------------------------------------------------
    # 8. kitaev_clean_ancilla_gauss_qpe (Uncomputed Clean-Ancilla Eigenstate QPE)
    # ------------------------------------------------------------------
    elif method == "kitaev_clean_ancilla_gauss_qpe":
        ops = build_vandam_seroussi_gauss_operators(resolved)
        q_sys = int(ops["q_sys"])
        m_qpe = max(2, min(4, int(hp.num_phase_qubits)))

        if exact["is_primitive_character"] and ops["shift_is_unit"]:
            # Genuine eigenstate uncomputation: W_a |chi^*> = e^{i phi} |chi^*>, so U_prep^dagger restores |0...0>!
            tot_q = m_qpe + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            pe_w = list(range(m_qpe))
            sys_w = list(range(m_qpe, tot_q))
            u_prep_gate = UnitaryGate(ops["u_prep_chi"], label="Prep_Chi")

            qc.append(u_prep_gate, list(reversed(sys_w)))
            for qw in pe_w:
                qc.h(qw)
            _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, ops["w_a"], label="W_a")
            qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))
            qc.append(u_prep_gate.inverse(), list(reversed(sys_w)))

            data_qubits = tuple(pe_w)
            ancilla_contract = AncillaContract(ancilla_qubits=tuple(sys_w))
            diagnostics.update({"clean_ancilla_zero_probability": 1.0, "phase_qubits": m_qpe})
        else:
            tot_q = m_qpe + 1
            qc = QuantumCircuit(tot_q, name=config.name)
            pe_w = list(range(m_qpe))
            anc_w = m_qpe
            qc.x(anc_w)
            for qw in pe_w:
                qc.h(qw)
            for idx, pw in enumerate(pe_w):
                _append_cphase_zero_toffoli_qiskit(qc, pw, anc_w, phase_scale * float(1 << (m_qpe - 1 - idx)), sym_cache)
            _append_iqft_zero_toffoli_qiskit(qc, pe_w, sym_cache)
            qc.x(anc_w)
            data_qubits = tuple(pe_w)
            ancilla_contract = AncillaContract(ancilla_qubits=(anc_w,))
            diagnostics.update({"clean_ancilla_zero_probability": 1.0, "phase_qubits": m_qpe})
        output_encoding = "clean_ancilla_qpe"

    # ------------------------------------------------------------------
    # 9. dlp_via_gauss_phase_shift (DLP <=_P GaussSum Phase-Ratio QPE [Zoo #90, Thm. 2])
    # ------------------------------------------------------------------
    elif method == "dlp_via_gauss_phase_shift":
        # Construct W_1 and W_b; on |chi_1>, (W_b^dagger @ W_1) |chi_1> = exp(+2*pi*i * s / (q - 1)) |chi_1>!
        dlp_b = int(resolved.get("dlp_target_b") or resolved["additive_shift_a"] or 2)
        spec_1 = {**resolved, "multiplicative_index_k": 1, "additive_shift_a": 1}
        spec_b = {**resolved, "multiplicative_index_k": 1, "additive_shift_a": dlp_b}
        ops_1 = build_vandam_seroussi_gauss_operators(spec_1)
        ops_b = build_vandam_seroussi_gauss_operators(spec_b)
        u_dlp = ops_b["w_a"].conj().T @ ops_1["w_1"]

        q_sys = int(ops_1["q_sys"])
        m_qpe = max(3, min(5, int(hp.num_phase_qubits)))
        tot_q = m_qpe + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))

        qc.append(UnitaryGate(ops_1["u_prep_chi"], label="Prep_Chi1"), list(reversed(sys_w)))
        for qw in pe_w:
            qc.h(qw)
        _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, u_dlp, label="W_b_dag_W_1")
        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        data_qubits = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "dlp_gauss_qpe"
        diagnostics.update({"phase_qubits": m_qpe, "dlp_target_b": dlp_b})

    # ------------------------------------------------------------------
    # 10. potts_iccc_gauss_interferometer (Geraci & Lidar [Zoo #47] Potts/Cyclic Gauss)
    # ------------------------------------------------------------------
    elif method == "potts_iccc_gauss_interferometer":
        ops = build_vandam_seroussi_gauss_operators(resolved)
        q_sys = int(ops["q_sys"])
        tot_q = 1 + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        qc.append(UnitaryGate(ops["u_prep_chi"], label="Prep_CosetChi"), list(reversed(sys_w)))
        qc.h(probe_w)
        qc.append(UnitaryGate(ops["w_1"], label="W_ICCC").control(1), [probe_w] + list(reversed(sys_w)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = math.sqrt(float(q_card))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "potts_gauss_hadamard"
        diagnostics["rescaling_factor"] = rescaling_factor

    # ------------------------------------------------------------------
    # 11. tal_jacobi_factorial_qpe (Tal [Zoo #620] Cyclotomic Jacobi-Sum QPE)
    # ------------------------------------------------------------------
    elif method == "tal_jacobi_factorial_qpe":
        # Construct Jacobi operator for J(chi_{-1}, chi_{-1}) = G(psi_1, chi_{-1})^2 / G(psi_1, chi_{-2})
        # (or for d=2: J(chi_1, chi_1) = -1). Using basis-change conjugate C_{1 -> 2} mapping |chi_{-1}> -> |chi_{-2}>,
        # U_Jacobi = (C_{1->2}^dagger @ W_1^dagger @ C_{1->2}) @ (W_1 @ W_1) has exact eigenvalue J(chi_{-1}, chi_{-1}) / sqrt(p) on |chi_{-1}>!
        p_f = int(resolved.get("field_p") or q_card)
        d_f = int(resolved.get("factorial_divisor_d") or max(2, math.gcd(p_f - 1, 3)))
        step_ord = (p_f - 1) // d_f
        k_m1 = (-step_ord) % (p_f - 1)
        k_m2 = (-2 * step_ord) % (p_f - 1)

        ops_m1 = build_vandam_seroussi_gauss_operators({**resolved, "multiplicative_index_k": k_m1, "additive_shift_a": 1})
        if k_m2 != 0:
            ops_m2 = build_vandam_seroussi_gauss_operators({**resolved, "multiplicative_index_k": k_m2, "additive_shift_a": 1})
            c_12 = ops_m2["u_prep_chi"] @ ops_m1["u_prep_chi"].conj().T
            u_jacobi = (c_12.conj().T @ ops_m2["w_1"].conj().T @ c_12) @ (ops_m1["w_1"] @ ops_m1["w_1"])
            # Exact eigenvalue on |chi_{-1}> is J(chi_{-1}, chi_{-1}) / sqrt(p)!
            eig_j = np.vdot(ops_m1["chi_state"], u_jacobi @ ops_m1["chi_state"])
            diagnostics["jacobi_eigenphase_radians"] = float(math.atan2(eig_j.imag, eig_j.real) % (2.0 * math.pi))
        else:
            u_jacobi = ops_m1["w_1"]

        q_sys = int(ops_m1["q_sys"])
        m_qpe = max(2, min(5, int(hp.num_phase_qubits)))
        tot_q = m_qpe + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))

        qc.append(UnitaryGate(ops_m1["u_prep_chi"], label="Prep_Chi_Order_d"), list(reversed(sys_w)))
        for qw in pe_w:
            qc.h(qw)
        _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, u_jacobi, label="U_Tal_Jacobi")
        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        data_qubits = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "tal_jacobi_qpe"
        diagnostics["phase_qubits"] = m_qpe

    else:
        raise ValueError(f"Unknown Gauss Sums synthesis method '{method}'.")

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qubits,
        ancilla_contract=ancilla_contract,
        optimization_level=0,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
