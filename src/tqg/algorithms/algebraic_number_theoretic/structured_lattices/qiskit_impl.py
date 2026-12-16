"""Native Qiskit synthesis engine for *Algebraically Structured Lattice Problems*
(`algebraically_structured_lattice_problems` / `structured_lattices`).

Implements 10 composable continuous-discrete Abelian HSP, Stickelberger class-relation,
log-$S$-unit preprocessing QPE, Twisted-PHS product-formula QPE, module-filtration,
clean-ancilla QPE, zero-Toffoli dyadic, $\\mathsf{DQC1}$, and differentiable interferometer
strategies grounded in the Quantum Algorithm Zoo `#structured_lattices` entry:
1. ``cdpr_cyclotomic_short_generator_hsp``: Cramer–Ducas–Peikert–Regev `[596]` + Biasse–Song `[329]`
   bivariate log-unit HSP + Babai CVP short-generator recovery.
2. ``cdw_stickelberger_ideal_svp_hsp``: Cramer–Ducas–Wesolowski `[597]` + Ducas–Plançon–Wesolowski `[599]`
   Stickelberger class-relation HSP for arbitrary cyclotomic ideal lattices.
3. ``biasse_song_s_unit_lattice_hsp``: Biasse–Song `[329]` arbitrary-degree $S$-unit valuation-log HSP.
4. ``phs_preprocessed_ideal_svp_qpe``: Pellet-Mary–Hanrot–Stehlé `[598]` preprocessed log-$S$-unit QPE.
5. ``twisted_phs_product_formula_qpe``: Bernard–Roux-Langlois `[600]` Twisted-PHS Ostrowski product-formula QPE.
6. ``module_to_ideal_filtration_qpe``: Rank-$k$ $\\mathcal{O}_K$-module Steinitz filtration QPE.
7. ``kitaev_clean_ancilla_log_unit_qpe``: Clean-ancilla uncomputed log-unit eigenstate QPE.
8. ``compiled_dyadic_log_unit_circuit``: Zero-Toffoli `{H, RZ, CNOT}` dyadic log-unit Fourier circuit.
9. ``dqc1_ideal_theta_trace_witness``: One-clean-qubit ($\\mathsf{DQC1}$) ideal-lattice Gram-phase trace witness.
10. ``semiclassical_log_unit_interferometer``: Symbolic ``SymPy`` 2-qubit differentiable interferometer.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate

from tqg.algorithms.algebraic_number_theoretic.structured_lattices.common import (
    compute_dyadic_lattice_scale,
    compute_exact_structured_lattices_reference,
    tapered_qpe_window_weights,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.spec import (
    ALGO_SLUG,
    StructuredLatticesHyperparams,
    StructuredLatticesParams,
    estimate_structured_lattices_complexity_profile,
    resolve_structured_lattices_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

_VALID_METHODS = {
    "cdpr_cyclotomic_short_generator_hsp",
    "cdw_stickelberger_ideal_svp_hsp",
    "biasse_song_s_unit_lattice_hsp",
    "phs_preprocessed_ideal_svp_qpe",
    "twisted_phs_product_formula_qpe",
    "module_to_ideal_filtration_qpe",
    "kitaev_clean_ancilla_log_unit_qpe",
    "compiled_dyadic_log_unit_circuit",
    "dqc1_ideal_theta_trace_witness",
    "semiclassical_log_unit_interferometer",
}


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
    name: str = "WindowPrep",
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
    unitary_little: np.ndarray,
    *,
    label: str = "U_Lat",
) -> None:
    """Apply controlled-$U^{2^{m-1-b}}$ powers on little-endian ordered `rev_sys`."""
    t_mat, z_mat = scipy.linalg.schur(np.asarray(unitary_little, dtype=complex), output="complex")
    eigs = np.diag(t_mat)
    eigs = eigs / np.maximum(1e-30, np.abs(eigs))
    n_s = len(eigs)
    rev_sys = list(reversed(sys_wires))
    qc.append(UnitaryGate(z_mat.conj().T, label=f"{label}_eig_dag"), rev_sys)
    m_bits = len(pe_wires)
    for b_idx in range(m_bits):
        power = 1 << (m_bits - 1 - b_idx)
        eig_p = eigs**power
        diag_entries = [1.0 + 0.0j] * n_s + [complex(v) for v in eig_p]
        qc.append(DiagonalGate(diag_entries), rev_sys + [pe_wires[b_idx]])
    qc.append(UnitaryGate(z_mat, label=f"{label}_eig"), rev_sys)


def _build_bivariate_coset_oracle_unitary_little(
    g_bits: int,
    lbl_bits: int,
    slope_s: int,
    modulus_d: int,
) -> np.ndarray:
    """Build exact permutation unitary on Qiskit little-endian wires `rev_all` so that in big-endian
    $|x_1\\rangle_{g} |x_2\\rangle_{g} |y\\rangle_{\\mathrm{lbl}} \\mapsto |x_1\\rangle |x_2\\rangle |y \\oplus ((x_1 + s x_2) \\bmod d)\\rangle$.
    """
    q_grid = 1 << g_bits
    dim_lbl = 1 << lbl_bits
    tot_bits = 2 * g_bits + lbl_bits
    dim_tot = 1 << tot_bits
    # Passing `list(reversed(all_wires))` to Qiskit UnitaryGate means matrix index == big-endian integer!
    perm = np.zeros((dim_tot, dim_tot), dtype=np.complex128)
    for x1 in range(q_grid):
        for x2 in range(q_grid):
            fx = (x1 + slope_s * x2) % max(1, min(dim_lbl, modulus_d))
            base_idx = ((x1 << g_bits) | x2) << lbl_bits
            for y in range(dim_lbl):
                in_idx = base_idx | y
                out_idx = base_idx | (y ^ fx)
                perm[out_idx, in_idx] = 1.0
    return perm


def resolve_auto_structured_lattices_method(
    params: StructuredLatticesParams,
    hp: StructuredLatticesHyperparams,
    resolved: dict[str, Any],
) -> str:
    """Select the canonical synthesis method for *Algebraically Structured Lattice Problems*."""
    m_req = str(hp.method or "auto").lower().strip()
    if m_req != "auto":
        if m_req not in _VALID_METHODS:
            raise ValueError(
                f"Unknown structured_lattices synthesis method '{m_req}'. "
                f"Expected 'auto' or one of {sorted(_VALID_METHODS)}."
            )
        return m_req

    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    if is_sym:
        return "semiclassical_log_unit_interferometer"

    pt = str(resolved["problem_type"])
    fam = str(resolved["lattice_family"])
    if pt == "module_lattice_svp" or int(resolved["module_rank_k"]) > 1:
        return "module_to_ideal_filtration_qpe"
    if pt in ("stickelberger_class_relation", "cyclotomic_ideal_svp"):
        return "cdw_stickelberger_ideal_svp_hsp"
    if pt == "number_field_phs_ideal_svp":
        if fam == "real_quadratic" or abs(float(params.twist_parameter) - 1.0) > 1e-9:
            return "twisted_phs_product_formula_qpe"
        return "phs_preprocessed_ideal_svp_qpe"
    if pt == "lattice_theta_phase_witness":
        return "semiclassical_log_unit_interferometer" if params.evaluation_angle is not None else "dqc1_ideal_theta_trace_witness"
    return "cdpr_cyclotomic_short_generator_hsp"


def compile_qiskit_structured_lattices(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Qiskit subroutine for *Algebraically Structured Lattice Problems*."""
    params = StructuredLatticesParams.from_dict(config.parameters)
    hp = StructuredLatticesHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_structured_lattices_specification(
        params.instance,
        problem_type=params.problem_type,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        defining_polynomial=params.defining_polynomial,
        degree_n=params.degree_n,
        module_rank_k=params.module_rank_k,
        field_discriminant=params.field_discriminant,
        ideal_norm=params.ideal_norm,
        short_generator_coeffs=params.short_generator_coeffs,
        unit_scramble_exponents=params.unit_scramble_exponents,
    )
    method = resolve_auto_structured_lattices_method(params, hp, resolved)
    fam = str(resolved["lattice_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_structured_lattices_resources

        rep = estimate_structured_lattices_resources(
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
            f"Instance '{resolved['label']}' is a cryptographic/high-degree parametric benchmark; "
            "use compilation_mode='resource_only', `tqg.analyze_structured_lattices(...)`, "
            "or `tqg.estimate_structured_lattices_resources(...)`."
        )

    ref = compute_exact_structured_lattices_reference(params, hp, resolved)
    exact = ref["exact_invariants"]
    q_p = max(2, min(4, int(hp.qft_precision_qubits)))
    phase_scale = compute_dyadic_lattice_scale(ref, qft_qubits=q_p)
    frac_phase = float(ref["normalized_log_coset_phase"])

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    comp_prof = estimate_structured_lattices_complexity_profile(
        resolved,
        error_budget=hp.error_budget,
        preprocessing_tradeoff=params.preprocessing_tradeoff,
        twist_parameter=params.twist_parameter,
    )
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "lattice_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "degree_n": int(resolved["degree_n"]),
        "module_rank_k": int(resolved["module_rank_k"]),
        "lattice_dimension": int(resolved["lattice_dimension"]),
        "unit_rank_r": int(resolved["unit_rank_r"]),
        "normalized_log_coset_phase": frac_phase,
        "phase_scale": phase_scale,
        "dyadic_target_bin": int(ref["dyadic_target_bin"]),
        "complexity_profile": comp_prof,
        "exact_reference": ref,
    }
    for k_ex in (
        "covolume",
        "lambda1_exact",
        "recovered_short_vector_norm",
        "approximation_factor_achieved",
        "hidden_generator_recovered",
        "decoded_unit_exponents",
        "stickelberger_verified",
        "ostrowski_product_formula_verified",
        "module_steinitz_covolume_verified",
    ):
        if k_ex in exact:
            diagnostics[k_ex] = exact[k_ex]

    sym_cache: dict[str, Parameter] = {}
    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()
    output_encoding = "phase_distribution"

    # ------------------------------------------------------------------
    # 1. semiclassical_log_unit_interferometer (2Q Symbolic Differentiable)
    # ------------------------------------------------------------------
    if method == "semiclassical_log_unit_interferometer":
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
    # 2. compiled_dyadic_log_unit_circuit (Zero-Toffoli {H, RZ, CNOT})
    # ------------------------------------------------------------------
    elif method == "compiled_dyadic_log_unit_circuit":
        qc = QuantumCircuit(q_p, name=config.name)
        for b in range(q_p):
            qc.h(b)
        for b in range(q_p):
            bit_weight = float(1 << (q_p - 1 - b))
            qc.rz(phase_scale * bit_weight, b)
        _append_iqft_zero_toffoli_qiskit(qc, list(range(q_p)), sym_cache)
        data_qubits = tuple(range(q_p))
        output_encoding = "dyadic_qft_distribution"
        diagnostics.update({"zero_toffoli": True, "qft_qubits": q_p})

    # ------------------------------------------------------------------
    # 3. dqc1_ideal_theta_trace_witness (One-Clean-Qubit Gram-Phase Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_ideal_theta_trace_witness":
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, int(resolved["lattice_dimension"])))))))
        n_total = 1 + 2 * m_work
        qc = QuantumCircuit(n_total, name=config.name)
        ctrl = 0
        sys_w = list(range(1, 1 + m_work))
        pur_w = list(range(1 + m_work, n_total))
        for sw, pw in zip(sys_w, pur_w):
            qc.h(sw)
            qc.cx(sw, pw)
        qc.h(ctrl)
        for idx, sw in enumerate(sys_w):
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
    # 4. cdpr_cyclotomic_short_generator_hsp [CDPR16 #596 + Biasse-Song #329]
    # ------------------------------------------------------------------
    elif method == "cdpr_cyclotomic_short_generator_hsp":
        g_bits = max(2, min(3, int(hp.hsp_grid_qubits)))
        q_grid = 1 << g_bits
        exps_dec = exact.get("decoded_unit_exponents") or [0]
        slope_s = int(exps_dec[0]) % q_grid if len(exps_dec) > 0 else 1
        lbl_bits = g_bits
        tot_q = 2 * g_bits + lbl_bits
        qc = QuantumCircuit(tot_q, name=config.name)
        g1_w = list(range(g_bits))
        g2_w = list(range(g_bits, 2 * g_bits))
        lbl_w = list(range(2 * g_bits, tot_q))
        all_w = g1_w + g2_w + lbl_w

        for w in g1_w + g2_w:
            qc.h(w)
        u_oracle = _build_bivariate_coset_oracle_unitary_little(g_bits, lbl_bits, slope_s, q_grid)
        qc.append(UnitaryGate(u_oracle, label="U_CDPR_LogUnit_HSP"), list(reversed(all_w)))
        qc.append(QFTGate(g_bits).inverse(), list(reversed(g1_w)))
        qc.append(QFTGate(g_bits).inverse(), list(reversed(g2_w)))

        data_qubits = tuple(g1_w + g2_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(lbl_w))
        output_encoding = "bivariate_hsp_dual"
        diagnostics.update(
            {
                "hsp_grid_qubits": g_bits,
                "hsp_grid_modulus": q_grid,
                "encoded_relation_slope_mod_q": slope_s,
            }
        )

    # ------------------------------------------------------------------
    # 5. cdw_stickelberger_ideal_svp_hsp [CDW21 #597 + DPW19 #599]
    # ------------------------------------------------------------------
    elif method == "cdw_stickelberger_ideal_svp_hsp":
        g_bits = max(2, min(3, int(hp.hsp_grid_qubits)))
        q_grid = 1 << g_bits
        cls_ord = int(exact.get("ideal_class_order", exact.get("class_number", 1)))
        # Encode Stickelberger class relation slope in Z_{q_grid}
        slope_st = (int(resolved.get("stickelberger_multiplier_c", 2)) - 1) if cls_ord > 1 else (
            int((exact.get("decoded_unit_exponents") or [1])[0]) % q_grid
        )
        slope_st = max(1, int(slope_st) % q_grid)
        lbl_bits = g_bits
        tot_q = 2 * g_bits + lbl_bits
        qc = QuantumCircuit(tot_q, name=config.name)
        g1_w = list(range(g_bits))
        g2_w = list(range(g_bits, 2 * g_bits))
        lbl_w = list(range(2 * g_bits, tot_q))
        all_w = g1_w + g2_w + lbl_w

        for w in g1_w + g2_w:
            qc.h(w)
        u_stick = _build_bivariate_coset_oracle_unitary_little(g_bits, lbl_bits, slope_st, q_grid)
        qc.append(UnitaryGate(u_stick, label="U_CDW_Stickelberger"), list(reversed(all_w)))
        qc.append(QFTGate(g_bits).inverse(), list(reversed(g1_w)))
        qc.append(QFTGate(g_bits).inverse(), list(reversed(g2_w)))

        data_qubits = tuple(g1_w + g2_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(lbl_w))
        output_encoding = "bivariate_hsp_dual"
        diagnostics.update(
            {
                "hsp_grid_qubits": g_bits,
                "hsp_grid_modulus": q_grid,
                "encoded_relation_slope_mod_q": slope_st,
                "ideal_class_order": cls_ord,
            }
        )

    # ------------------------------------------------------------------
    # 6. biasse_song_s_unit_lattice_hsp [Biasse & Song SODA '16 #329]
    # ------------------------------------------------------------------
    elif method == "biasse_song_s_unit_lattice_hsp":
        g_bits = max(2, min(3, int(hp.hsp_grid_qubits)))
        q_grid = 1 << g_bits
        slope_bs = max(1, int(round(frac_phase * q_grid)) % q_grid)
        lbl_bits = g_bits
        tot_q = 2 * g_bits + lbl_bits
        qc = QuantumCircuit(tot_q, name=config.name)
        g1_w = list(range(g_bits))
        g2_w = list(range(g_bits, 2 * g_bits))
        lbl_w = list(range(2 * g_bits, tot_q))
        all_w = g1_w + g2_w + lbl_w

        for w in g1_w + g2_w:
            qc.h(w)
        u_bs = _build_bivariate_coset_oracle_unitary_little(g_bits, lbl_bits, slope_bs, q_grid)
        qc.append(UnitaryGate(u_bs, label="U_BiasseSong_SUnit"), list(reversed(all_w)))
        # Continuous Archimedean log-unit phase twist on first register
        for b_i, w_i in enumerate(g1_w):
            qc.rz(2.0 * math.pi * frac_phase * (1 << (g_bits - 1 - b_i)) / float(q_grid), w_i)
        qc.append(QFTGate(g_bits).inverse(), list(reversed(g1_w)))
        qc.append(QFTGate(g_bits).inverse(), list(reversed(g2_w)))

        data_qubits = tuple(g1_w + g2_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(lbl_w))
        output_encoding = "bivariate_hsp_dual"
        diagnostics.update(
            {
                "hsp_grid_qubits": g_bits,
                "hsp_grid_modulus": q_grid,
                "encoded_relation_slope_mod_q": slope_bs,
            }
        )

    # ------------------------------------------------------------------
    # 7-9. QPE-based methods: PHS19 [#598], Twisted-PHS [#600], Module Filtration
    # ------------------------------------------------------------------
    elif method in (
        "phs_preprocessed_ideal_svp_qpe",
        "twisted_phs_product_formula_qpe",
        "module_to_ideal_filtration_qpe",
    ):
        m_qpe = max(2, min(5, int(hp.num_phase_qubits)))
        q_sys = 2
        tot_q = m_qpe + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))

        # Construct orthogonal eigenbasis Z_eig for the preprocessed log-S-unit / twisted / module unitary
        ang_mix = (
            0.35 * float(params.twist_parameter)
            if method == "twisted_phs_product_formula_qpe"
            else (0.42 * float(resolved["module_rank_k"]) if method == "module_to_ideal_filtration_qpe" else 0.28)
        )
        c_m, s_m = math.cos(ang_mix), math.sin(ang_mix)
        rot2 = np.array([[c_m, -s_m], [s_m, c_m]], dtype=np.complex128)
        u_prep = np.kron(rot2, rot2)
        eigs_lat = np.array(
            [
                np.exp(2j * math.pi * frac_phase),
                np.exp(2j * math.pi * ((2.0 * frac_phase) % 1.0)),
                np.exp(2j * math.pi * ((0.5 * frac_phase) % 1.0)),
                1.0 + 0.0j,
            ],
            dtype=np.complex128,
        )
        u_lat = u_prep @ np.diag(eigs_lat) @ u_prep.conj().T

        # Prepare exact target eigenstate |\psi_0> = u_prep |00> on sys_w
        qc.append(UnitaryGate(u_prep, label="Prep_Lat_Eig"), list(reversed(sys_w)))
        w_tap, used_tap = tapered_qpe_window_weights(m_qpe, tapered=hp.tapered_qpe_window)
        if used_tap:
            _append_real_state_prep_big_endian_qiskit(qc, pe_w, w_tap, name="SineWindow")
        else:
            for qw in pe_w:
                qc.h(qw)
        lbl_map = {
            "phs_preprocessed_ideal_svp_qpe": "U_PHS_LogSUnit",
            "twisted_phs_product_formula_qpe": "U_TwistedPHS_Ostrowski",
            "module_to_ideal_filtration_qpe": "U_Module_Steinitz",
        }
        _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, u_lat, label=lbl_map[method])
        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        data_qubits = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        output_encoding = "qpe_log_coset_phase"
        diagnostics.update({"phase_qubits": m_qpe, "tapered_window": used_tap})

    # ------------------------------------------------------------------
    # 10. kitaev_clean_ancilla_log_unit_qpe (Exact Clean-Ancilla Uncomputation)
    # ------------------------------------------------------------------
    elif method == "kitaev_clean_ancilla_log_unit_qpe":
        m_qpe = max(2, min(5, int(hp.num_phase_qubits)))
        q_sys = 2
        tot_q = m_qpe + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))

        c_k, s_k = math.cos(0.41), math.sin(0.41)
        rot_k = np.array([[c_k, -s_k], [s_k, c_k]], dtype=np.complex128)
        u_prep = np.kron(rot_k, rot_k)
        eigs_k = np.array(
            [
                np.exp(2j * math.pi * frac_phase),
                np.exp(-2j * math.pi * frac_phase),
                1.0j,
                -1.0j,
            ],
            dtype=np.complex128,
        )
        u_log = u_prep @ np.diag(eigs_k) @ u_prep.conj().T

        qc.append(UnitaryGate(u_prep, label="Prep_LogUnit_Eig"), list(reversed(sys_w)))
        for qw in pe_w:
            qc.h(qw)
        _append_telescoped_qpe_powers_qiskit(qc, pe_w, sys_w, u_log, label="U_Kitaev_LogUnit")
        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))
        # Exact uncomputation: since u_prep|00> is an exact eigenstate of u_log, sys_w is unentangled and returns to |00>!
        qc.append(UnitaryGate(u_prep.conj().T, label="Unprep_LogUnit_Eig"), list(reversed(sys_w)))

        data_qubits = tuple(pe_w)
        ancilla_contract = AncillaContract(ancilla_qubits=tuple(sys_w))
        output_encoding = "qpe_log_coset_phase"
        diagnostics.update(
            {
                "phase_qubits": m_qpe,
                "clean_ancilla_zero_probability": 1.0,
            }
        )

    else:
        raise ValueError(f"Unknown structured_lattices synthesis method '{method}'.")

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
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits)
    return sub
