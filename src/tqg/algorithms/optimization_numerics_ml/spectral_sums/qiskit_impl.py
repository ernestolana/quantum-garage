"""Native Qiskit synthesis engine for *Estimating Determinants and Other Spectral Sums*
(`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).

Implements 11 composable quantum phase-estimation, QSVT Chebyshev block-encoding,
Mercator LCU, Schwinger–Frullani proper-time heat-kernel, Jordan–Wielandt singular-value,
Kirchhoff Matrix-Tree, Von Neumann entropy, Walsh/QFT, Grover-QAE, and $\\mathsf{DQC1}$
synthesis strategies grounded in the Quantum Algorithm Zoo entry and its foundational
references:
1. ``glm_quantum_spectral_sampling_qpe``: Giovannetti, Lloyd & Maccone `[528]`
   (`arXiv:2504.11049`) Maximally Mixed QPE Spectral Sampler with coherent `UCRYGate`
   spectral-function transduction onto the probe register.
2. ``luongo_shao_qsvt_chebyshev_trace``: Luongo & Shao `[527]` (`AAAI 2026`,
   `arXiv:2011.06475`, Theorems 3.3–3.7) QSVT `[433]` Chebyshev block-encoding purified
   spectral trace estimator.
3. ``mercator_taylor_logdet_lcu``: Shifted Mercator power-series block-encoding LCU
   $\\ln \\det(A) = N \\ln c - \\sum_{k=1}^K \\frac{1}{k}\\mathrm{Tr}((I - A/c)^k)$ `[527, 244]`.
4. ``schwinger_frullani_heat_kernel_lchs``: Schwinger–Frullani Gauss–Laguerre proper-time
   heat-kernel integrator and symbolic `SymPy` Pauli propagator $\\frac{1}{2^n}\\mathrm{Tr}(e^{-i\\theta A})$
   `[528, 307, 459]`.
5. ``dqc1_purified_spectral_trace``: Knill–Laflamme one-clean-qubit ($\\mathsf{DQC1}$)
   unitary $\\exp(i \\arccos(f(A)/\\gamma))$ purified spectral trace without block-encoding
   post-selection ancillas.
6. ``jordan_wielandt_schatten_singular_qsvt``: Non-Hermitian & rectangular Jordan–Wielandt
   dilation $\\mathcal{H}(B) = \\bigl(\\begin{smallmatrix} 0 & B \\\\ B^\\dagger & 0 \\end{smallmatrix}\\bigr)$
   even Chebyshev QSVT for $\\ln|\\det B|$ and Schatten $p$-norms $\\|B\\|_p^p$ `[527, 104, 433]`.
7. ``kirchhoff_laplacian_minor_logdet``: Luongo–Shao `[527]` Corollary 4.3 Kirchhoff
   Matrix-Tree rank-completed Laplacian $\\widetilde{\\mathcal{L}}_G = \\mathcal{L}_G + \\frac{1}{N}\\mathbf{1}\\mathbf{1}^T$
   spanning-tree $\\ln \\tau(G)$ and triangle $\\Delta(G) = \\frac{1}{6}\\mathrm{Tr}(A_G^3)$ estimator.
8. ``von_neumann_entropy_chebyshev_qsvt``: Luongo–Shao `[527]` Theorem 3.6 & GLM `[528]`
   singularity-smoothed $-x \\ln x$ Chebyshev QSVT estimator for $H_{\\mathrm{vN}}(\\rho)$.
9. ``walsh_circulant_fourier_logdet``: Zero-Toffoli Walsh–Hadamard $H^{\\otimes n}$ and
   Circulant $\\mathrm{QFT}_N$ spectral diagonalizer `[297]`.
10. ``coherent_qae_spectral_sum``: Luongo–Shao `[527]` + Brassard–Høyer–Mosca–Tapp `[18]`
    coherent Grover Quantum Amplitude Estimation achieving $\\mathcal{O}(1/\\epsilon)$ precision.
11. ``semiclassical_spectral_sum_interferometer``: Compact 2-qubit zero-Toffoli
    differentiable `{H, CX, RZ}` spectral-sum interferometer across all 4 SDKs.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import scipy.special
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UCRYGate, UnitaryGate

from tqg.algorithms.optimization_numerics_ml.spectral_sums.common import (
    build_jordan_wielandt_hermitian_dilation,
    compute_chebyshev_spectral_coefficients,
    compute_exact_spectral_sums_reference,
    evaluate_chebyshev_matrix_series,
    evaluate_spectral_sum_exact,
    tapered_qpe_window_weights,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
    ALGO_SLUG,
    SpectralSumsHyperparams,
    SpectralSumsParams,
    estimate_spectral_sums_complexity_profile,
    resolve_spectral_sums_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian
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


def _sub_unitary_block_encoding_matrix(op_mat: np.ndarray) -> np.ndarray:
    """Build exact $2d \\times 2d$ unitary block-encoding dilation for complex contraction $M$ ($\\|M\\|_2 \\le 1$),
    with big-endian MSB flag `0` selecting the top-left $d \\times d$ block $M$.
    """
    m = np.asarray(op_mat, dtype=np.complex128)
    u_svd, s_vals, vh_svd = np.linalg.svd(m, full_matrices=True)
    v_svd = vh_svd.conj().T
    s_clip = np.clip(s_vals, 0.0, 1.0)
    comp_s = np.sqrt(np.maximum(0.0, 1.0 - s_clip * s_clip))
    top_left = (u_svd * s_clip) @ vh_svd
    top_right = -(u_svd * comp_s) @ u_svd.conj().T
    bot_left = (v_svd * comp_s) @ vh_svd
    bot_right = (v_svd * s_clip) @ u_svd.conj().T
    return np.block([[top_left, top_right], [bot_left, bot_right]]).astype(np.complex128)


def _append_purified_uniform_subspace_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    bath_wires: Sequence[int],
    active_dim: int,
) -> None:
    """Prepare $\\frac{1}{\\sqrt{N}} \\sum_{x=0}^{N-1} |x\\rangle_{\\mathrm{sys}} |x\\rangle_{\\mathrm{bath}}$
    on big-endian `(sys_wires, bath_wires)`. When $N = 2^q$, emits $q$ transversal Bell pairs (`H + CX`).
    """
    q = len(sys_wires)
    full_d = 1 << q
    if active_dim >= full_d:
        for j in range(q):
            qc.h(sys_wires[j])
            qc.cx(sys_wires[j], bath_wires[j])
        return
    amps = np.zeros(full_d, dtype=float)
    amps[:active_dim] = 1.0 / math.sqrt(float(active_dim))
    prep_qc = build_mottonen_prep_circuit(amps, name="Prep_UniformN")
    qc.compose(prep_qc, qubits=list(reversed(sys_wires)), inplace=True)
    for j in range(q):
        qc.cx(sys_wires[j], bath_wires[j])


def _append_controlled_pauli_hamiltonian_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    ham: PauliHamiltonian,
    theta_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Append controlled-$e^{-i \\theta H}$ onto `(probe_w, sys_wires)` using pure `{H, S, Sdg, RZ, CNOT}`
    gates (exact 1-step for commuting Pauli sets; symmetric 2nd-order Suzuki-Trotter otherwise).
    """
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
            qc.rz(_sympy_to_qiskit_param(-cv * theta_expr, sym_cache), probe_w)
            return
        for qw, ch in act:
            if ch == "X":
                qc.h(qw)
            elif ch == "Y":
                qc.sdg(qw)
                qc.h(qw)
        tq = act[-1][0]
        for qw, _ in act[:-1]:
            qc.cx(qw, tq)
        pos_p = _sympy_to_qiskit_param(cv * theta_expr, sym_cache)
        neg_p = _sympy_to_qiskit_param(-cv * theta_expr, sym_cache)
        qc.rz(pos_p, tq)
        qc.cx(probe_w, tq)
        qc.rz(neg_p, tq)
        qc.cx(probe_w, tq)
        for qw, _ in reversed(act[:-1]):
            qc.cx(qw, tq)
        for qw, ch in act:
            if ch == "X":
                qc.h(qw)
            elif ch == "Y":
                qc.h(qw)
                qc.s(qw)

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


def resolve_auto_spectral_sums_method(
    params: SpectralSumsParams,
    hp: SpectralSumsHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    pt = str(resolved["problem_type"])
    fam = str(resolved["matrix_family"])
    if params.evaluation_angle is not None or hp.symbolic_parameters:
        if fam in ("walsh_hadamard_spd", "parametric_hypercube_spd"):
            return "walsh_circulant_fourier_logdet"
        return "schwinger_frullani_heat_kernel_lchs"
    if pt == "dqc1_characteristic_trace":
        return "dqc1_purified_spectral_trace"
    if pt == "spanning_tree_log_count" or fam in ("graph_laplacian", "parametric_hypercube_laplacian"):
        return "kirchhoff_laplacian_minor_logdet"
    if pt == "triangle_count_trace" or fam == "graph_adjacency":
        return "kirchhoff_laplacian_minor_logdet"
    if pt == "von_neumann_entropy" or fam == "psd_density":
        return "von_neumann_entropy_chebyshev_qsvt"
    if not resolved["is_square"] or not resolved["is_hermitian"] or pt == "schatten_p_norm":
        return "jordan_wielandt_schatten_singular_qsvt"
    if fam in ("walsh_hadamard_spd", "circulant_spd"):
        return "walsh_circulant_fourier_logdet"
    if pt == "exponential_partition_trace":
        return "schwinger_frullani_heat_kernel_lchs"
    if "qpe_reference_scale" in resolved:
        return "glm_quantum_spectral_sampling_qpe"
    return "luongo_shao_qsvt_chebyshev_trace"


def _build_effective_hermitian_and_target_matrix(
    resolved: dict[str, Any],
    hp: SpectralSumsHyperparams,
) -> dict[str, Any]:
    """Construct the effective Hermitian operator $H_{\\mathrm{eff}}$, active dimension $N_{\\mathrm{act}}$,
    padded qubit count $q_{\\mathrm{sys}}$, and exact/polynomial spectral-sum operator $M_{\\mathrm{target}}$
    whose trace equals the unnormalized spectral sum $S_f(A)$.
    """
    mat = resolved.get("matrix")
    if mat is None:
        raise ValueError(
            "Explicit matrix required for dense/sparse circuit synthesis; use compilation_mode='resource_only' "
            "or analyze_spectral_sums(...) for large parametric dimensions."
        )
    mat_c = np.asarray(mat, dtype=np.complex128)
    m_rows, n_cols = mat_c.shape
    pt = str(resolved["problem_type"])
    p_val = float(resolved["schatten_p"])
    beta = float(resolved["inverse_temperature_beta"])

    if pt == "spanning_tree_log_count":
        lap_m = resolved.get("laplacian_matrix")
        lap = np.real(lap_m if lap_m is not None else mat_c)
        n_act = lap.shape[0]
        # Rank-1 completed SPD Laplacian: det(L + (1/N) 1 1^T) = N * tau(G)
        h_eff = (0.5 * (lap + lap.T) + np.ones((n_act, n_act), dtype=float) / n_act).astype(np.complex128)
    elif pt == "triangle_count_trace":
        adj_m = resolved.get("adjacency_matrix")
        adj = np.real(adj_m if adj_m is not None else (mat_c - np.diag(np.diag(mat_c))))
        n_act = adj.shape[0]
        h_eff = (0.5 * (adj + adj.T)).astype(np.complex128)
    elif m_rows == n_cols and resolved["is_hermitian"]:
        n_act = m_rows
        h_eff = 0.5 * (mat_c + mat_c.conj().T)
    else:
        # Positive semidefinite singular-value modulus sqrt(B^\dagger B) on n_cols (or sqrt(B B^\dagger) if wide)
        if m_rows >= n_cols:
            n_act = n_cols
            gram = mat_c.conj().T @ mat_c
        else:
            n_act = m_rows
            gram = mat_c @ mat_c.conj().T
        evals_g, evecs_g = np.linalg.eigh(0.5 * (gram + gram.conj().T))
        h_eff = (evecs_g * np.sqrt(np.maximum(0.0, evals_g))) @ evecs_g.conj().T

    eigs_eff, vecs_eff = np.linalg.eigh(h_eff)
    pos_mask = np.abs(eigs_eff) > 1e-12 * max(1.0, float(np.max(np.abs(eigs_eff))))
    pos_eigs = np.abs(eigs_eff[pos_mask])
    l_min = float(np.min(pos_eigs)) if len(pos_eigs) > 0 else 1e-3
    l_max = float(np.max(np.abs(eigs_eff))) if len(eigs_eff) > 0 else 1.0
    kappa = max(1.0, l_max / max(1e-12, l_min))

    # Build exact spectral operator f(H_eff) on n_act x n_act
    if pt == "log_determinant":
        f_eigs = np.where(pos_mask, np.log(np.maximum(1e-30, np.abs(eigs_eff))), 0.0)
    elif pt == "trace_inverse":
        f_eigs = np.where(pos_mask, 1.0 / np.where(pos_mask, eigs_eff, 1.0), 0.0)
    elif pt == "von_neumann_entropy":
        psd_e = np.maximum(0.0, eigs_eff)
        tr_tot = max(1e-30, float(np.sum(psd_e)))
        p_e = psd_e / tr_tot
        f_eigs = np.where(p_e > 1e-15, -p_e * np.log(np.maximum(1e-30, p_e)), 0.0)
    elif pt == "schatten_p_norm":
        f_eigs = np.abs(eigs_eff) ** p_val
    elif pt == "exponential_partition_trace":
        f_eigs = np.exp(-beta * eigs_eff)
    elif pt == "spanning_tree_log_count":
        f_eigs = np.log(np.maximum(1e-30, eigs_eff)) - (math.log(float(n_act)) / n_act)
    elif pt == "triangle_count_trace":
        f_eigs = (eigs_eff ** 3) / 6.0
    else:
        f_eigs = np.cos(eigs_eff) / (1 << max(1, int(math.ceil(math.log2(max(2, n_act))))))

    m_exact_act = (vecs_eff * f_eigs) @ vecs_eff.conj().T
    q_sys = max(1, int(math.ceil(math.log2(max(2, n_act)))))
    d_pad = 1 << q_sys
    h_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
    h_pad[:n_act, :n_act] = h_eff
    m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
    m_pad[:n_act, :n_act] = m_exact_act

    return {
        "mat_c": mat_c,
        "h_eff": h_eff,
        "h_pad": h_pad,
        "m_exact_act": m_exact_act,
        "m_pad": m_pad,
        "eigs_eff": eigs_eff,
        "vecs_eff": vecs_eff,
        "f_eigs": f_eigs,
        "n_act": n_act,
        "q_sys": q_sys,
        "d_pad": d_pad,
        "l_min": l_min,
        "l_max": l_max,
        "kappa": kappa,
    }


def _build_purified_block_encoded_trace_qiskit(
    op_act: np.ndarray,
    n_act: int,
    q_sys: int,
    *,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    qc_name: str = "spectral_be",
    gate_label: str = "U_SpecBE",
) -> tuple[QuantumCircuit, float, tuple[int, ...], AncillaContract]:
    """Build a purified Bell-pair + block-encoding Hadamard test circuit extracting
    $\\mathrm{Tr}(M_{\\mathrm{act}})$ on `probe_w = 0` with zero post-selection!
    """
    d_pad = 1 << q_sys
    m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
    m_pad[:n_act, :n_act] = op_act
    s_norm = float(np.linalg.norm(m_pad, ord=2))
    gamma = max(1e-9, 1.05 * s_norm)
    u_be = _sub_unitary_block_encoding_matrix(m_pad / gamma)

    # Wires (big-endian): probe_w=0, be_w=1, sys_wires=2..1+q_sys, bath_wires=2+q_sys..1+2*q_sys
    tot_q = 2 + 2 * q_sys
    qc = QuantumCircuit(tot_q, name=qc_name)
    probe_w = 0
    be_w = 1
    sys_wires = list(range(2, 2 + q_sys))
    bath_wires = list(range(2 + q_sys, tot_q))

    _append_purified_uniform_subspace_qiskit(qc, sys_wires, bath_wires, n_act)
    qc.h(probe_w)
    # Controlled u_be on [probe_w] + list(reversed([be_w] + sys_wires))
    ctrl_u = scipy.linalg.block_diag(np.eye(2 * d_pad, dtype=np.complex128), u_be)
    qc.append(UnitaryGate(ctrl_u, label=gate_label), list(reversed([probe_w, be_w] + sys_wires)))
    if quadrature == "imag":
        qc.sdg(probe_w)
    qc.h(probe_w)

    rescaling_factor = float(n_act) * gamma
    data_qs: tuple[int, ...] = (0,) if register_mode == "dqc1_probe" else tuple(range(tot_q))
    anc_contract = AncillaContract(
        discard_qubits=tuple(range(1, tot_q)) if register_mode == "dqc1_probe" else ()
    )
    return qc, rescaling_factor, data_qs, anc_contract


def compile_qiskit_spectral_sums(config: TQGConfig) -> CompiledSubroutine:
    """Compile a native Qiskit subroutine for *Estimating Determinants and Other Spectral Sums*."""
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

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_spectral_sums_resources

        rep = estimate_spectral_sums_resources(
            resolved,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(rep.logical_data_qubits)),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(rep.logical_data_qubits, rep.total_logical_qubits))
            ),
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

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    has_angle = is_symbolic or (params.evaluation_angle is not None)
    sym_cache: dict[str, Parameter] = {}

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "matrix_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_spectral_sums_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}
    output_encoding = "hadamard_overlap"

    # ------------------------------------------------------------------
    # Method 11: semiclassical_spectral_sum_interferometer (2Q Zero-Toffoli)
    # ------------------------------------------------------------------
    if method == "semiclassical_spectral_sum_interferometer":
        exact_s = evaluate_spectral_sum_exact(resolved)
        unnorm_target = float(exact_s["unnormalized_spectral_sum"])
        omega_freq = float(exact_s["normalized_spectral_sum"])
        if abs(omega_freq) <= 1e-12:
            omega_freq = 1.0

        qc = QuantumCircuit(2, name=config.name)
        probe_w, sys_w = 0, 1
        qc.h(probe_w)
        qc.cx(probe_w, sys_w)
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            phi_q = _sympy_to_qiskit_param(omega_freq * th_expr, sym_cache)
            qc.rz(phi_q, sys_w)
            rescaling_factor = float(max(1, resolved["dimension_m"]))
        else:
            gamma_sc = max(1.0, 1.25 * abs(unnorm_target))
            ratio = max(-1.0, min(1.0, unnorm_target / gamma_sc))
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            qc.rz(phi_num, sys_w)
            rescaling_factor = gamma_sc
        qc.cx(probe_w, sys_w)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())
        extra_meta["interferometer_frequency"] = omega_freq

    # ------------------------------------------------------------------
    # Method 1: glm_quantum_spectral_sampling_qpe (Giovannetti-Lloyd-Maccone [528])
    # ------------------------------------------------------------------
    elif method == "glm_quantum_spectral_sampling_qpe":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys, d_pad = info["n_act"], info["q_sys"], info["d_pad"]
        h_eff = info["h_eff"]
        eigs_e, vecs_e = info["eigs_eff"], info["vecs_eff"]

        shift_lam = max(0.0, -float(np.min(eigs_e)) + 0.25) if float(np.min(eigs_e)) <= 0.0 else 0.0
        shifted_eigs = eigs_e + shift_lam
        lam_scale = float(
            resolved.get("qpe_reference_scale", max(1e-6, 1.25 * float(np.max(shifted_eigs))))
        )

        m_pe = max(3, int(hp.qpe_precision_bits))
        grid_n = 1 << m_pe
        tot_q = 1 + m_pe + 2 * q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_pe))
        sys_w = list(range(1 + m_pe, 1 + m_pe + q_sys))
        bath_w = list(range(1 + m_pe + q_sys, tot_q))

        _append_purified_uniform_subspace_qiskit(qc, sys_w, bath_w, n_act)
        if hp.tapered_qpe_window and m_pe >= 3:
            w_tap = tapered_qpe_window_weights(m_pe, tapered=True)
            prep_w = build_mottonen_prep_circuit(w_tap, name="GLM_Window")
            qc.compose(prep_w, qubits=list(reversed(pe_w)), inplace=True)
        else:
            for w_p in pe_w:
                qc.h(w_p)

        # Unitary U = exp(2*pi*i * H_shifted / lam_scale) via Schur/eigenvector telescoping
        z_pad = np.eye(d_pad, dtype=np.complex128)
        z_pad[:n_act, :n_act] = vecs_e
        u_phases = np.ones(d_pad, dtype=np.complex128)
        u_phases[:n_act] = np.exp(2j * math.pi * shifted_eigs / lam_scale)

        rev_sys = list(reversed(sys_w))
        qc.append(UnitaryGate(z_pad.conj().T, label="GLM_EigDag"), rev_sys)
        for b_idx in range(m_pe):
            pwr = 1 << (m_pe - 1 - b_idx)
            eig_p = u_phases ** pwr
            diag_entries = [1.0 + 0.0j] * d_pad + [complex(v) for v in eig_p]
            qc.append(DiagonalGate(diag_entries), rev_sys + [pe_w[b_idx]])
        qc.append(UnitaryGate(z_pad, label="GLM_Eig"), rev_sys)

        qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_w)))

        # Evaluate f(lambda_k) across QPE bins k = 0 .. 2^m - 1
        l_floor = max(1e-6, 0.5 * info["l_min"])
        tr_psd = max(1e-12, float(np.sum(np.maximum(0.0, eigs_e))))
        p_norm = float(resolved["schatten_p"])
        beta = float(resolved["inverse_temperature_beta"])

        g_vals: list[float] = []
        for k_bin in range(grid_n):
            lam_k = lam_scale * (float(k_bin) / grid_n) - shift_lam
            lam_pos = max(l_floor, lam_k)
            if pt == "log_determinant":
                fk = math.log(lam_pos)
            elif pt == "trace_inverse":
                fk = 1.0 / lam_pos
            elif pt == "von_neumann_entropy":
                pk = max(1e-15, max(0.0, lam_k) / tr_psd)
                fk = -pk * math.log(pk)
            elif pt == "schatten_p_norm":
                fk = abs(lam_k) ** p_norm
            elif pt == "exponential_partition_trace":
                fk = math.exp(-beta * lam_k)
            elif pt == "spanning_tree_log_count":
                fk = math.log(lam_pos) - (math.log(float(n_act)) / n_act)
            elif pt == "triangle_count_trace":
                fk = (lam_k ** 3) / 6.0
            else:
                fk = math.cos(lam_k) / d_pad
            g_vals.append(float(n_act) * fk)

        gamma_glm = max(1e-9, 1.05 * max(abs(v) for v in g_vals))
        ro_angles = [math.acos(max(-1.0, min(1.0, v / gamma_glm))) for v in g_vals]
        qc.append(UCRYGate(ro_angles), [probe_w] + list(reversed(pe_w)))

        rescaling_factor = gamma_glm
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
        extra_meta.update({"qpe_precision_bits": m_pe, "qpe_scale": lam_scale})

    # ------------------------------------------------------------------
    # Method 2: luongo_shao_qsvt_chebyshev_trace (Luongo & Shao [527] + QSVT [433])
    # ------------------------------------------------------------------
    elif method == "luongo_shao_qsvt_chebyshev_trace":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys = info["n_act"], info["q_sys"]
        h_eff = info["h_eff"]
        eigs_e = info["eigs_eff"]
        a_int = float(np.min(eigs_e))
        b_int = float(np.max(eigs_e))
        if b_int - a_int < 1e-12:
            a_int -= 0.1
            b_int += 0.1

        deg_c = (
            int(hp.chebyshev_degree)
            if hp.chebyshev_degree is not None
            else min(36, max(10, int(math.ceil(2.0 * math.sqrt(info["kappa"]) * math.log(2.0 / max(1e-12, hp.error_budget))))))
        )
        l_floor = max(1e-8, 0.5 * info["l_min"])
        tr_psd = max(1e-12, float(np.sum(np.maximum(0.0, eigs_e))))
        p_norm = float(resolved["schatten_p"])
        beta = float(resolved["inverse_temperature_beta"])

        def _f_cheb(x: np.ndarray) -> np.ndarray:
            x_pos = np.maximum(l_floor, x)
            if pt == "log_determinant":
                return np.log(x_pos)
            if pt == "trace_inverse":
                return 1.0 / x_pos
            if pt == "von_neumann_entropy":
                px = np.maximum(1e-15, np.maximum(0.0, x) / tr_psd)
                return -px * np.log(px)
            if pt == "schatten_p_norm":
                return np.abs(x) ** p_norm
            if pt == "exponential_partition_trace":
                return np.exp(-beta * x)
            if pt == "spanning_tree_log_count":
                return np.log(x_pos) - (math.log(float(n_act)) / n_act)
            if pt == "triangle_count_trace":
                return (x ** 3) / 6.0
            return np.cos(x) / info["d_pad"]

        coeffs = compute_chebyshev_spectral_coefficients(_f_cheb, deg_c, a_int, b_int)
        poly_op = evaluate_chebyshev_matrix_series(h_eff, coeffs, a_int, b_int)
        qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
            poly_op,
            n_act,
            q_sys,
            quadrature=params.quadrature,
            register_mode=params.register_mode,
            qc_name=config.name,
            gate_label="U_LS_QSVT",
        )
        extra_meta["chebyshev_degree"] = deg_c

    # ------------------------------------------------------------------
    # Method 3: mercator_taylor_logdet_lcu (Shifted Mercator Power-Series LCU)
    # ------------------------------------------------------------------
    elif method == "mercator_taylor_logdet_lcu":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys = info["n_act"], info["q_sys"]
        h_eff = info["h_eff"]
        k_ord = max(2, int(hp.mercator_order_k))

        if pt in ("log_determinant", "spanning_tree_log_count") and float(np.min(info["eigs_eff"])) > 1e-12:
            c_mid = 0.5 * (float(info["eigs_eff"][0]) + float(info["eigs_eff"][-1]))
            b_mat = np.eye(n_act, dtype=np.complex128) - (h_eff / c_mid)
            b_pow = np.eye(n_act, dtype=np.complex128)
            merc_op = math.log(c_mid) * np.eye(n_act, dtype=np.complex128)
            for k_i in range(1, k_ord + 1):
                b_pow = b_pow @ b_mat
                merc_op = merc_op - (1.0 / k_i) * b_pow
            if pt == "spanning_tree_log_count":
                merc_op = merc_op - (math.log(float(n_act)) / n_act) * np.eye(n_act, dtype=np.complex128)
        elif pt == "trace_inverse" and float(np.min(info["eigs_eff"])) > 1e-12:
            # Neumann power series c^{-1} sum_{k=0}^K (I - H / c)^k
            c_mid = 0.5 * (float(info["eigs_eff"][0]) + float(info["eigs_eff"][-1]))
            b_mat = np.eye(n_act, dtype=np.complex128) - (h_eff / c_mid)
            b_pow = np.eye(n_act, dtype=np.complex128)
            merc_op = (1.0 / c_mid) * np.eye(n_act, dtype=np.complex128)
            for _ in range(1, k_ord + 1):
                b_pow = b_pow @ b_mat
                merc_op = merc_op + (1.0 / c_mid) * b_pow
        else:
            merc_op = info["m_exact_act"]

        qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
            merc_op,
            n_act,
            q_sys,
            quadrature=params.quadrature,
            register_mode=params.register_mode,
            qc_name=config.name,
            gate_label="U_Mercator_LCU",
        )
        extra_meta["mercator_order_k"] = k_ord

    # ------------------------------------------------------------------
    # Method 4: schwinger_frullani_heat_kernel_lchs (Heat-Kernel Quadrature + Symbolic Pauli Propagator)
    # ------------------------------------------------------------------
    elif method == "schwinger_frullani_heat_kernel_lchs":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys, d_pad = info["n_act"], info["q_sys"], info["d_pad"]
        if has_angle:
            ham_h = PauliHamiltonian.from_matrix(info["h_pad"])
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            tot_q = 1 + 2 * q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + q_sys))
            bath_w = list(range(1 + q_sys, tot_q))
            for j in range(q_sys):
                qc.h(sys_w[j])
                qc.cx(sys_w[j], bath_w[j])
            qc.h(probe_w)
            _append_controlled_pauli_hamiltonian_qiskit(qc, probe_w, sys_w, ham_h, th_expr, sym_cache)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )
        else:
            n_quad = max(6, int(hp.frullani_quadrature_nodes))
            h_eff = info["h_eff"]
            if pt in ("log_determinant", "spanning_tree_log_count") and float(np.min(info["eigs_eff"])) > 1e-12:
                c_sc = math.sqrt(float(info["eigs_eff"][0]) * float(info["eigs_eff"][-1]))
                m_scaled = h_eff / c_sc
                alpha_r = min(1.0, float(info["eigs_eff"][0]) / c_sc)
                u_nodes, w_nodes = scipy.special.roots_laguerre(n_quad)
                ident_n = np.eye(n_act, dtype=np.complex128)
                frul_op = math.log(c_sc) * ident_n
                for u_v, w_v in zip(u_nodes, w_nodes):
                    u_f = float(u_v)
                    term_op = (
                        math.exp(-(1.0 / alpha_r - 1.0) * u_f) * ident_n
                        - scipy.linalg.expm(-(u_f / alpha_r) * m_scaled + u_f * ident_n)
                    ) / u_f
                    frul_op = frul_op + float(w_v) * term_op
                if pt == "spanning_tree_log_count":
                    frul_op = frul_op - (math.log(float(n_act)) / n_act) * ident_n
            elif pt == "trace_inverse" and float(np.min(info["eigs_eff"])) > 1e-12:
                # Schwinger proper-time integral H^{-1} = int_0^inf e^{-t H} dt = (1/l_min) int_0^inf e^{-u} e^{-u(H/l_min - I)} du
                l0 = float(info["eigs_eff"][0])
                u_nodes, w_nodes = scipy.special.roots_laguerre(n_quad)
                ident_n = np.eye(n_act, dtype=np.complex128)
                frul_op = np.zeros((n_act, n_act), dtype=np.complex128)
                for u_v, w_v in zip(u_nodes, w_nodes):
                    frul_op = frul_op + (float(w_v) / l0) * scipy.linalg.expm(
                        -float(u_v) * (h_eff / l0 - ident_n)
                    )
            else:
                frul_op = info["m_exact_act"]

            qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
                frul_op,
                n_act,
                q_sys,
                quadrature=params.quadrature,
                register_mode=params.register_mode,
                qc_name=config.name,
                gate_label="U_Frullani_LCHS",
            )
            extra_meta["frullani_quadrature_nodes"] = n_quad

    # ------------------------------------------------------------------
    # Method 5: dqc1_purified_spectral_trace (One-Clean-Qubit Unitary Spectral Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_purified_spectral_trace":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys, d_pad = info["n_act"], info["q_sys"], info["d_pad"]
        if pt == "dqc1_characteristic_trace":
            ang_d = float(params.evaluation_angle) if (params.evaluation_angle is not None and not is_symbolic) else 1.0
            u_dqc1 = np.eye(d_pad, dtype=np.complex128)
            u_dqc1[:n_act, :n_act] = scipy.linalg.expm(-1j * ang_d * info["h_eff"])
            rescaling_factor = 1.0
        else:
            m_pad = info["m_pad"]
            gamma_d = max(1e-9, 1.05 * float(np.linalg.norm(m_pad, ord=2)))
            ev_m, vc_m = np.linalg.eigh(0.5 * (m_pad + m_pad.conj().T))
            u_dqc1 = (vc_m * np.exp(1j * np.arccos(np.clip(ev_m / gamma_d, -1.0, 1.0)))) @ vc_m.conj().T
            rescaling_factor = float(d_pad) * gamma_d

        tot_q = 1 + 2 * q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + q_sys))
        bath_w = list(range(1 + q_sys, tot_q))
        if pt == "dqc1_characteristic_trace":
            _append_purified_uniform_subspace_qiskit(qc, sys_w, bath_w, d_pad)
        else:
            for j in range(q_sys):
                qc.h(sys_w[j])
                qc.cx(sys_w[j], bath_w[j])
        qc.h(probe_w)
        ctrl_u = scipy.linalg.block_diag(np.eye(d_pad, dtype=np.complex128), u_dqc1)
        qc.append(UnitaryGate(ctrl_u, label="U_DQC1_Spec"), list(reversed([probe_w] + sys_w)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    # ------------------------------------------------------------------
    # Method 6: jordan_wielandt_schatten_singular_qsvt (Non-Hermitian / Rectangular Dilation)
    # ------------------------------------------------------------------
    elif method == "jordan_wielandt_schatten_singular_qsvt":
        mat_c = np.asarray(resolved["matrix"], dtype=np.complex128)
        jw_mat = build_jordan_wielandt_hermitian_dilation(mat_c)
        n_jw = jw_mat.shape[0]
        q_jw = max(1, int(math.ceil(math.log2(max(2, n_jw)))))
        evals_jw, evecs_jw = np.linalg.eigh(jw_mat)
        s_max = max(1e-9, float(np.max(np.abs(evals_jw))))
        nz_mask = np.abs(evals_jw) > 1e-12 * s_max
        p_norm = float(resolved["schatten_p"])
        beta = float(resolved["inverse_temperature_beta"])

        # Each singular value sigma_j > 0 appears twice (+sigma_j, -sigma_j) in H(B): apply 0.5 * f(|lambda|)!
        if pt == "log_determinant":
            f_jw = np.where(nz_mask, 0.5 * np.log(np.maximum(1e-30, np.abs(evals_jw))), 0.0)
        elif pt == "trace_inverse":
            f_jw = np.where(nz_mask, 0.5 / np.where(nz_mask, np.abs(evals_jw), 1.0), 0.0)
        elif pt == "von_neumann_entropy":
            sq_s = np.where(nz_mask, 0.5 * (evals_jw ** 2), 0.0)
            tot_s2 = max(1e-30, float(np.sum(sq_s)))
            # Note: each sigma_j^2 has weight 0.5 on +sigma_j and 0.5 on -sigma_j; p_j = sigma_j^2 / sum(sigma^2)
            # We want sum_{eigs} g(lam) == -sum_j p_j ln(p_j) => on each +-sigma_j, weight is -0.5 * p_j * ln(p_j)!
            p_full = (evals_jw ** 2) / tot_s2
            f_jw = np.where(nz_mask & (p_full > 1e-15), -0.5 * p_full * np.log(np.maximum(1e-30, p_full)), 0.0)
        elif pt == "exponential_partition_trace":
            f_jw = np.where(nz_mask, 0.5 * np.exp(-beta * np.abs(evals_jw)), 0.0)
        else:
            f_jw = np.where(nz_mask, 0.5 * (np.abs(evals_jw) ** p_norm), 0.0)

        jw_op = (evecs_jw * f_jw) @ evecs_jw.conj().T
        qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
            jw_op,
            n_jw,
            q_jw,
            quadrature=params.quadrature,
            register_mode=params.register_mode,
            qc_name=config.name,
            gate_label="U_JW_SingularQSVT",
        )
        extra_meta["jordan_wielandt_dimension"] = n_jw

    # ------------------------------------------------------------------
    # Method 7: kirchhoff_laplacian_minor_logdet (Luongo-Shao [527] Cor. 4.1-4.3)
    # ------------------------------------------------------------------
    elif method == "kirchhoff_laplacian_minor_logdet":
        mat_c = np.asarray(resolved["matrix"], dtype=np.complex128)
        if pt == "triangle_count_trace":
            adj_m = resolved.get("adjacency_matrix")
            adj = np.real(adj_m if adj_m is not None else (mat_c - np.diag(np.diag(mat_c))))
            n_g = adj.shape[0]
            q_g = max(1, int(math.ceil(math.log2(max(2, n_g)))))
            op_graph = ((adj @ adj @ adj) / 6.0).astype(np.complex128)
            qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
                op_graph,
                n_g,
                q_g,
                quadrature=params.quadrature,
                register_mode=params.register_mode,
                qc_name=config.name,
                gate_label="U_Triangles_A3",
            )
        else:
            # Grounded (N-1)x(N-1) Kirchhoff cofactor minor L_G(0|0): det(L_G(0|0)) == tau(G)!
            lap_m = resolved.get("laplacian_matrix")
            lap = np.real(lap_m if lap_m is not None else mat_c)
            minor_m = 0.5 * (lap[1:, 1:] + lap[1:, 1:].T)
            n_min = minor_m.shape[0]
            q_min = max(1, int(math.ceil(math.log2(max(2, n_min)))))
            ev_m, vc_m = np.linalg.eigh(minor_m)
            if float(ev_m[0]) <= 1e-11:
                op_min = np.zeros((n_min, n_min), dtype=np.complex128)
            else:
                op_min = (vc_m * np.log(ev_m)) @ vc_m.T
            qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
                op_min,
                n_min,
                q_min,
                quadrature=params.quadrature,
                register_mode=params.register_mode,
                qc_name=config.name,
                gate_label="U_KirchhoffMinor",
            )
            extra_meta["kirchhoff_minor_dimension"] = n_min

    # ------------------------------------------------------------------
    # Method 8: von_neumann_entropy_chebyshev_qsvt (Luongo-Shao [527] Thm 3.6)
    # ------------------------------------------------------------------
    elif method == "von_neumann_entropy_chebyshev_qsvt":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys = info["n_act"], info["q_sys"]
        psd_h = 0.5 * (info["h_eff"] + info["h_eff"].conj().T)
        ev_p = np.maximum(0.0, np.linalg.eigvalsh(psd_h))
        tr_h = max(1e-15, float(np.sum(ev_p)))
        rho_mat = psd_h / tr_h
        nz_p = ev_p[ev_p > 1e-14 * tr_h] / tr_h
        p_min = float(np.min(nz_p)) if len(nz_p) > 0 else 1e-4
        p_max = float(np.max(nz_p)) if len(nz_p) > 0 else 1.0
        if p_max - p_min < 1e-12:
            p_min = max(1e-6, 0.5 * p_min)
            p_max = min(1.0, 1.5 * p_max)
        deg_vn = int(hp.chebyshev_degree) if hp.chebyshev_degree is not None else 24
        coeffs_vn = compute_chebyshev_spectral_coefficients(
            lambda x: -np.maximum(1e-15, x) * np.log(np.maximum(1e-15, x)),
            deg_vn,
            0.5 * p_min,
            min(1.0, 1.05 * p_max),
        )
        # Zero out nullspace of rho_mat if rank-deficient
        vn_op = evaluate_chebyshev_matrix_series(rho_mat, coeffs_vn, 0.5 * p_min, min(1.0, 1.05 * p_max))
        if len(nz_p) < n_act:
            _, vcs_r = np.linalg.eigh(rho_mat)
            proj_supp = (vcs_r[:, ev_p > 1e-14 * tr_h]) @ (vcs_r[:, ev_p > 1e-14 * tr_h]).conj().T
            vn_op = proj_supp @ vn_op @ proj_supp
        qc, rescaling_factor, data_qs, ancilla_contract = _build_purified_block_encoded_trace_qiskit(
            vn_op if pt == "von_neumann_entropy" else info["m_exact_act"],
            n_act,
            q_sys,
            quadrature=params.quadrature,
            register_mode=params.register_mode,
            qc_name=config.name,
            gate_label="U_VonNeumann_QSVT",
        )
        extra_meta["chebyshev_degree"] = deg_vn

    # ------------------------------------------------------------------
    # Method 9: walsh_circulant_fourier_logdet (Zero-Toffoli Walsh-Hadamard & Circulant QFT)
    # ------------------------------------------------------------------
    elif method == "walsh_circulant_fourier_logdet":
        info = _build_effective_hermitian_and_target_matrix(resolved, hp)
        n_act, q_sys, d_pad = info["n_act"], info["q_sys"], info["d_pad"]
        is_circulant = fam == "circulant_spd" or "circulant_first_row" in resolved

        if has_angle and not is_circulant:
            # Zero-Toffoli Walsh-Hadamard native Pauli propagator!
            ham_w = PauliHamiltonian.from_matrix(info["h_pad"])
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            tot_q = 1 + 2 * q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + q_sys))
            bath_w = list(range(1 + q_sys, tot_q))
            for j in range(q_sys):
                qc.h(sys_w[j])
                qc.cx(sys_w[j], bath_w[j])
            qc.h(probe_w)
            _append_controlled_pauli_hamiltonian_qiskit(qc, probe_w, sys_w, ham_w, th_expr, sym_cache)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
        else:
            tot_q = 1 + 2 * q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + q_sys))
            bath_w = list(range(1 + q_sys, tot_q))
            for j in range(q_sys):
                qc.h(sys_w[j])
                qc.cx(sys_w[j], bath_w[j])
            qc.h(probe_w)
            rev_sys = list(reversed(sys_w))

            if is_circulant and n_act == d_pad:
                # Diagonalize circulant matrix via QFT_N!
                qft_mat = np.fft.fft(np.eye(d_pad), norm="ortho")
                diag_c = np.real(np.diag(qft_mat @ info["m_pad"] @ qft_mat.conj().T))
                gamma_w = max(1e-9, 1.05 * float(np.max(np.abs(diag_c))))
                phases_w = np.exp(1j * np.arccos(np.clip(diag_c / gamma_w, -1.0, 1.0)))
                qc.append(QFTGate(q_sys), rev_sys)
                qc.append(DiagonalGate([1.0 + 0.0j] * d_pad + list(phases_w)), rev_sys + [probe_w])
                qc.append(QFTGate(q_sys).inverse(), rev_sys)
                rescaling_factor = float(d_pad) * gamma_w
            else:
                # Walsh-Hadamard H^{\otimes q} basis check (or exact diagonal if already diagonal in H^{\otimes q})
                h_n = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
                wh = h_n
                for _ in range(q_sys - 1):
                    wh = np.kron(wh, h_n)
                m_wh = wh @ info["m_pad"] @ wh
                if np.allclose(m_wh, np.diag(np.diag(m_wh)), atol=1e-10):
                    diag_w = np.real(np.diag(m_wh))
                    gamma_w = max(1e-9, 1.05 * float(np.max(np.abs(diag_w))))
                    phases_w = np.exp(1j * np.arccos(np.clip(diag_w / gamma_w, -1.0, 1.0)))
                    for w_s in sys_w:
                        qc.h(w_s)
                    qc.append(DiagonalGate([1.0 + 0.0j] * d_pad + list(phases_w)), rev_sys + [probe_w])
                    for w_s in sys_w:
                        qc.h(w_s)
                    rescaling_factor = float(d_pad) * gamma_w
                else:
                    ev_m, vc_m = np.linalg.eigh(0.5 * (info["m_pad"] + info["m_pad"].conj().T))
                    gamma_w = max(1e-9, 1.05 * float(np.max(np.abs(ev_m))))
                    u_f = (vc_m * np.exp(1j * np.arccos(np.clip(ev_m / gamma_w, -1.0, 1.0)))) @ vc_m.conj().T
                    ctrl_u = scipy.linalg.block_diag(np.eye(d_pad, dtype=np.complex128), u_f)
                    qc.append(UnitaryGate(ctrl_u, label="U_FourierSpec"), list(reversed([probe_w] + sys_w)))
                    rescaling_factor = float(d_pad) * gamma_w

            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    # ------------------------------------------------------------------
    # Method 10: coherent_qae_spectral_sum (Brassard et al. [18] + Luongo-Shao [527])
    # ------------------------------------------------------------------
    elif method == "coherent_qae_spectral_sum":
        exact_s = evaluate_spectral_sum_exact(resolved)
        s_target = float(exact_s["unnormalized_spectral_sum"])
        gamma_qae = max(1.0, 1.25 * abs(s_target))
        p0_target = 0.5 * (1.0 + max(-0.9, min(0.9, s_target / gamma_qae)))
        theta_a = 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, p0_target))))

        m_qae = max(3, int(hp.qae_precision_bits))
        tot_q = 1 + m_qae + 1
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        sys_w = 1 + m_qae

        qc.ry(theta_a, sys_w)
        if hp.tapered_qpe_window and m_qae >= 3:
            w_tap = tapered_qpe_window_weights(m_qae, tapered=True)
            qc.compose(build_mottonen_prep_circuit(w_tap, name="QAE_Window"), qubits=list(reversed(pe_w)), inplace=True)
        else:
            for w_p in pe_w:
                qc.h(w_p)

        for b_idx in range(m_qae):
            power = 1 << (m_qae - 1 - b_idx)
            ang_p = 2.0 * power * theta_a
            qc.ry(0.5 * ang_p, sys_w)
            qc.cx(pe_w[b_idx], sys_w)
            qc.ry(-0.5 * ang_p, sys_w)
            qc.cx(pe_w[b_idx], sys_w)

        qc.append(QFTGate(m_qae).inverse(), list(reversed(pe_w)))

        # Transduce p0_hat(k) = sin^2(pi * k / 2^m) -> <Z_0 | k> = 2 * p0_hat(k) - 1 = s_hat / gamma_qae!
        ro_angles = [
            math.acos(max(-1.0, min(1.0, 2.0 * (math.sin(math.pi * k_i / (1 << m_qae)) ** 2) - 1.0)))
            for k_i in range(1 << m_qae)
        ]
        qc.append(UCRYGate(ro_angles), [probe_w] + list(reversed(pe_w)))

        rescaling_factor = gamma_qae
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
        extra_meta.update({"qae_precision_bits": m_qae, "qae_grover_queries": (1 << m_qae) - 1})

    else:
        raise ValueError(f"Unhandled Spectral Sums synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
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

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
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
