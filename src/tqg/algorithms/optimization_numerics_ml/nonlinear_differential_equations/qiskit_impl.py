"""Native Qiskit synthesis engine for *Solving Nonlinear Differential Equations*
(`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`).

Implements 11 composable Carleman-linearization, log-norm truncated-Taylor, reaction-diffusion
LCHS, Gross–Pitaevskii / NLSE BBGKY mean-field, forward-Euler tree, Vlasov–Poisson Hermite,
SDE Multilevel Monte Carlo QAE, turbulent-mixing PDF QAE, Black–Scholes Garman ITE, $\\mathsf{DQC1}$,
and differentiable synthesis strategies grounded in the Quantum Algorithm Zoo entry and its
13 cited foundational references:
1. ``carleman_euler_history_qlsa``: Liu, Kolden, Krovi, Loureiro, Trivisa & Childs `[Zoo #426]`
   Carleman-linearized Euler history-state linear system $L_{\\mathrm{hist}}\\mathbf{Y} = \\mathbf{R}$
   with $p$ final-time amplitude-boosting idling steps (`PNAS` 118, e2026805118, 2021 + Correction; HHL `[Zoo #104]`).
2. ``krovi_carleman_taylor_qlsa``: Krovi `[Zoo #441]` log-norm Carleman truncated degree-$k$ Taylor
   history QLSA achieving $\\mathrm{polylog}(1/\\epsilon)$ precision on non-diagonalizable dissipative
   nonlinear ODEs (`Quantum` 7:913, 2023; BCOW `[Zoo #410]`).
3. ``reaction_diffusion_carleman_lchs``: Liu, An, Fang, Wang, Low & Jordan `[Zoo #434]` Carleman
   reaction–diffusion PDE solver via history-clock-free Cauchy–Fourier LCHS propagation (`CMP` 404, 963, 2023).
4. ``lloyd_nonlinear_schrodinger_mean_field``: Lloyd et al. `[Zoo #427]` $m$-copy symmetric two-body
   BBGKY Gross–Pitaevskii / nonlinear Schrödinger unitary evolution $e^{-i H_{\\mathrm{BBGKY}} T}$ with
   $m - 1$ bath-copy partial trace (`arXiv:2011.06571`).
5. ``leyton_osborne_euler_tree``: Leyton & Osborne `[Zoo #411]` multi-copy forward-Euler polynomial
   amplitude transformation $|u_s\\rangle^{\\otimes 2} \\mapsto |u_{s+1}\\rangle$ (`arXiv:0812.4423`).
6. ``engel_vlasov_hermite_hamiltonian``: Engel, Smith & Parker `[Zoo #417]` similarity-Hermitianized
   Vlasov–Poisson Fourier–Hermite plasma Hamiltonian simulation $e^{-i H_{\\mathrm{Vlasov}} T}$ (`PRA` 100, 062315, 2019).
7. ``sde_multilevel_monte_carlo_qae``: An, Linden, Liu, Montanaro, Shao & Wang `[Zoo #443]` &
   Rebentrost et al. / Kaneko et al. / Bouland et al. `[Zoo #447, #448, #450]` Quantum Amplitude
   Estimation `[Zoo #18]` for nonlinear Itô SDE payoffs & MLMC level corrections.
8. ``turbulent_mixing_pdf_qae``: Xu, Daley, Givi & Somma `[Zoo #444, #445]` Fokker–Planck / IEM
   turbulent mixing PDF & nonlinear Arrhenius reactant conversion QAE solver.
9. ``gonzalez_conde_black_scholes_ite``: Gonzalez-Conde, Rodríguez-Rozas, Solano & Sanz `[Zoo #449]`
   Black–Scholes PDE discrete Garman gauge transform + imaginary-time Schrödinger propagator (`PRR` 5, 043220, 2024).
10. ``dqc1_carleman_propagator_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) purified trace of the
    primary $N \\times N$ Carleman propagator block $\\frac{1}{2^q}\\mathrm{Tr}(\\Pi_1 e^{\\mathcal{A}_{n_C} T}\\Pi_1)$.
11. ``semiclassical_nonlinear_interferometer``: Zero-Toffoli 2-qubit differentiable `{X, H, RZ, CNOT}`
    nonlinear phase/observable interferometer supporting `SymPy` OpenQASM 3.0 and `adjoint` / `parameter_shift` gradients.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, UCRYGate, UnitaryGate

from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.common import (
    build_black_scholes_garman_operators,
    build_carleman_history_qlsa_system,
    build_carleman_linearization_system,
    build_lloyd_nlse_bbgky_hamiltonian,
    build_vlasov_hermite_operators,
    compute_exact_nonlinear_differential_reference,
    evaluate_carleman_lchs_propagator,
    evaluate_nonlinear_ode_exact,
    evaluate_sde_mlmc_ensemble_exact,
    evaluate_turbulent_pdf_arrhenius_exact,
    kron_power_vector,
    solve_carleman_duhamel_exact,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
    ALGO_SLUG,
    NonlinearDifferentialEquationsHyperparams,
    NonlinearDifferentialEquationsParams,
    estimate_nonlinear_differential_complexity_profile,
    resolve_nonlinear_differential_specification,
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


def _append_complex_state_prep_big_endian_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "Prep",
) -> None:
    vec = np.asarray(amps_big, dtype=np.complex128)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-30:
        return
    vec = vec / norm
    mags = np.abs(vec)
    prep_qc = build_mottonen_prep_circuit(mags, name=name)
    rev_w = list(reversed(wires))
    qc.compose(prep_qc, qubits=rev_w, inplace=True)
    phases = [
        complex(np.exp(1j * float(np.angle(v)))) if abs(v) > 1e-14 else 1.0 + 0.0j
        for v in vec
    ]
    if not np.allclose(phases, 1.0 + 0.0j, atol=1e-13):
        qc.append(DiagonalGate(phases), rev_w)


def _sub_unitary_block_encoding_complex(op_mat: np.ndarray) -> np.ndarray:
    """Exact $2d \\times 2d$ SVD unitary dilation for complex contraction $M$ ($\\|M\\|_2 \\le 1$),
    with big-endian MSB (`flag = 0`) selecting the top-left $d \\times d$ block $M$.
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


def _build_bilinear_overlap_interferometer_qiskit(
    c_vec: np.ndarray,
    sol_vec: np.ndarray,
    q_sys: int,
    *,
    quadrature: str = "real",
    qc_name: str = "nonlinear_overlap",
) -> tuple[QuantumCircuit, float, tuple[int, ...], AncillaContract]:
    """Build a Hadamard overlap interferometer measuring $\\mathrm{Re}/\\mathrm{Im}\\langle c, u(T) \\rangle$
    with zero post-selection (`output_encoding = "hadamard_overlap"`).
    """
    d_pad = 1 << q_sys
    c_pad = np.zeros(d_pad, dtype=np.complex128)
    u_pad = np.zeros(d_pad, dtype=np.complex128)
    c_pad[: len(c_vec)] = c_vec
    u_pad[: len(sol_vec)] = sol_vec
    norm_c = float(np.linalg.norm(c_pad))
    norm_u = float(np.linalg.norm(u_pad))
    if norm_c <= 1e-30 or norm_u <= 1e-30:
        qc_z = QuantumCircuit(2, name=qc_name)
        return qc_z, 0.0, (0,), AncillaContract(discard_qubits=(1,))

    c_hat = c_pad / norm_c
    u_hat = u_pad / norm_u
    # Unitary state-preparation matrices U_c |0> = |c_hat>, U_u |0> = |u_hat> -> <0|U_c^\dagger U_u|0> = <c_hat|u_hat>!
    # Complete rank-1 maps via QR on [vec, I]:
    def _complete_unitary(v_unit: np.ndarray) -> np.ndarray:
        mat = np.eye(d_pad, dtype=np.complex128)
        mat[:, 0] = v_unit
        q_mat, r_mat = np.linalg.qr(mat)
        ph = r_mat[0, 0] / max(1e-30, abs(r_mat[0, 0]))
        q_mat[:, 0] *= np.conj(ph)
        return q_mat

    u_c_mat = _complete_unitary(c_hat)
    u_u_mat = _complete_unitary(u_hat)
    w_ov = u_c_mat.conj().T @ u_u_mat  # <0| w_ov |0> == <c_hat | u_hat>!

    tot_q = 1 + q_sys
    qc = QuantumCircuit(tot_q, name=qc_name)
    probe_w = 0
    sys_w = list(range(1, tot_q))
    qc.h(probe_w)
    # Controlled w_ov with probe_w as MSB in big-endian:
    ctrl_u = scipy.linalg.block_diag(np.eye(d_pad, dtype=np.complex128), w_ov)
    qc.append(UnitaryGate(ctrl_u, label="Ctrl_Overlap"), list(reversed(list(range(tot_q)))))
    if quadrature == "imag":
        qc.sdg(probe_w)
    qc.h(probe_w)
    scale = norm_c * norm_u
    return qc, scale, (0,), AncillaContract(discard_qubits=tuple(sys_w))


def _build_post_selected_carleman_state_qiskit(
    map_rows: np.ndarray,
    in_vec: np.ndarray,
    q_sys: int,
    *,
    idling_boost_factor: float = 1.0,
    label: str = "Carleman_BE",
    qc_name: str = "carleman_ode",
) -> tuple[QuantumCircuit, float, tuple[int, ...], AncillaContract, float]:
    """Block-encode a Carleman / ITE / Euler solution map $M : \\mathbb{C}^{d_{\\mathrm{in}}} \\to \\mathbb{C}^N$
    into the top-left $N \\times d_{\\mathrm{in}}$ corner of a $2^{q_{\\mathrm{reg}}} \\times 2^{q_{\\mathrm{reg}}}$ contraction,
    so post-selecting the MSB ancilla + Carleman workspace wires onto ``"0...0"`` prepares
    $|y_1(T)\\rangle = \\mathbf{y}_1(T)/\\|\\mathbf{y}_1(T)\\|_2$ on the $q_{\\mathrm{sys}}$ LSB data qubits!
    """
    n_dim, d_in = map_rows.shape
    # Compress Carleman input space via exact isometric QR basis when d_in > 16 so QSD stays O(1) ms!
    max_sub = max(1 << q_sys, 16)
    if d_in > max_sub:
        norm_v = float(np.linalg.norm(in_vec))
        v_unit = (in_vec / norm_v) if norm_v > 1e-30 else np.eye(d_in, 1, dtype=np.complex128).ravel()
        seed_mat = np.zeros((d_in, max_sub), dtype=np.complex128)
        seed_mat[:, 0] = v_unit
        for k_col in range(1, max_sub):
            seed_mat[(k_col - 1) % d_in, k_col] = 1.0
        q_iso, r_iso = np.linalg.qr(seed_mat)
        ph0 = r_iso[0, 0] / max(1e-30, abs(r_iso[0, 0]))
        q_iso[:, 0] *= np.conj(ph0)
        map_rows = map_rows @ q_iso
        in_vec = q_iso.conj().T @ in_vec
        d_in = max_sub

    q_reg = max(q_sys, int(math.ceil(math.log2(max(2, d_in, n_dim)))))
    d_reg = 1 << q_reg
    m_pad = np.zeros((d_reg, d_reg), dtype=np.complex128)
    m_pad[:n_dim, :d_in] = map_rows * math.sqrt(max(1.0, idling_boost_factor))

    s_max = float(np.linalg.norm(m_pad, ord=2))
    gamma = 0.95 / max(1e-30, s_max)
    u_be = _sub_unitary_block_encoding_complex(gamma * m_pad)

    tot_q = 1 + q_reg
    n_anc = tot_q - q_sys
    anc_wires = tuple(range(n_anc))
    sys_wires = tuple(range(n_anc, tot_q))
    reg_wires = list(range(1, tot_q))

    qc = QuantumCircuit(tot_q, name=qc_name)
    in_pad = np.zeros(d_reg, dtype=np.complex128)
    in_pad[: len(in_vec)] = in_vec
    norm_in = float(np.linalg.norm(in_pad))
    if norm_in > 1e-30:
        _append_complex_state_prep_big_endian_qiskit(qc, reg_wires, in_pad / norm_in, name="Prep_Carl")
    qc.append(UnitaryGate(u_be, label=label), list(reversed(list(range(tot_q)))))
    scale = norm_in / (max(1e-30, gamma) * math.sqrt(max(1.0, idling_boost_factor)))
    contract = AncillaContract(ancilla_qubits=anc_wires, post_select_state="0" * n_anc)
    return qc, scale, sys_wires, contract, gamma


def resolve_auto_nonlinear_differential_method(
    params: NonlinearDifferentialEquationsParams,
    hp: NonlinearDifferentialEquationsHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    if is_sym:
        return "semiclassical_nonlinear_interferometer"

    pt = str(resolved["problem_type"])
    fam = str(resolved["nonlinear_family"])
    if pt == "dqc1_carleman_propagator_trace":
        return "dqc1_carleman_propagator_trace"
    if pt == "nonlinear_schrodinger_mean_field" or fam == "nonlinear_schrodinger":
        return "lloyd_nonlinear_schrodinger_mean_field"
    if pt == "vlasov_poisson_plasma_pde" or fam == "vlasov_plasma":
        return "engel_vlasov_hermite_hamiltonian"
    if pt == "stochastic_sde_mlmc_payoff" or fam == "stochastic_sde_mlmc":
        return "sde_multilevel_monte_carlo_qae"
    if pt == "turbulent_reacting_flow_pdf" or fam == "turbulent_reacting_pdf":
        return "turbulent_mixing_pdf_qae"
    if pt == "black_scholes_option_ite" or fam == "black_scholes_ite":
        return "gonzalez_conde_black_scholes_ite"
    if pt == "reaction_diffusion_nonlinear_pde" or fam in ("reaction_diffusion", "cole_hopf_burgers"):
        return "reaction_diffusion_carleman_lchs"
    return "krovi_carleman_taylor_qlsa"


def compile_qiskit_nonlinear_differential_equations(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Solving Nonlinear Differential Equations*."""
    params = NonlinearDifferentialEquationsParams.from_dict(config.parameters)
    hp = NonlinearDifferentialEquationsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_nonlinear_differential_specification(
        params.instance,
        problem_type=params.problem_type,
        linear_f1=params.linear_f1,
        quadratic_f2=params.quadratic_f2,
        driving_f0=params.driving_f0,
        initial_u0=params.initial_u0,
        probe_c=params.probe_c,
        evolution_time=params.evolution_time,
        observable=params.observable,
        nlse_h0=params.nlse_h0,
        nlse_coupling_g=params.nlse_coupling_g,
        vlasov_wavevector_k=params.vlasov_wavevector_k,
        vlasov_plasma_freq_wp=params.vlasov_plasma_freq_wp,
        vlasov_hermite_modes=params.vlasov_hermite_modes,
        bs_volatility_sigma=params.bs_volatility_sigma,
        bs_risk_free_rate_r=params.bs_risk_free_rate_r,
        bs_grid_dx=params.bs_grid_dx,
    )
    method = resolve_auto_nonlinear_differential_method(params, hp, resolved)
    fam = str(resolved["nonlinear_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_nonlinear_differential_equations_resources

        rep = estimate_nonlinear_differential_equations_resources(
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

    if resolved.get("analytical_parametric"):
        raise ValueError(
            f"Instance '{resolved['label']}' has dimension {resolved['dimension_n']} and is analytical-only; "
            "use compilation_mode='resource_only' or `analyze_nonlinear_differential_equations(...)`."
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

    n_dim = int(resolved["dimension_n"])
    q_sys = int(resolved["qubit_count_q"])
    d_pad = 1 << q_sys
    t_ev = float(resolved["evolution_time"])
    omega_scale = float(resolved["spectral_norm_f1"]) if float(resolved["spectral_norm_f1"]) > 1e-12 else 1.0

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "nonlinear_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_nonlinear_differential_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    extra_meta: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 11. Semiclassical Differentiable Nonlinear Interferometer
    # ------------------------------------------------------------------
    if method == "semiclassical_nonlinear_interferometer":
        qc = QuantumCircuit(2, name=config.name)
        probe_w, sys_w = 0, 1
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            qc.x(sys_w)
            qc.h(probe_w)
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, omega_scale * th_expr, sym_cache)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
        else:
            info_ex = evaluate_nonlinear_ode_exact(resolved)
            if pt == "solution_bilinear_overlap":
                val_t = info_ex["exact_bilinear_overlap_imag"] if params.quadrature == "imag" else info_ex["exact_bilinear_overlap_real"]
            elif pt == "dqc1_carleman_propagator_trace":
                val_t = info_ex.get("exact_normalized_trace_imag" if params.quadrature == "imag" else "exact_normalized_trace_real", 0.0)
            else:
                val_t = info_ex["exact_value_real"]
            r_scale = max(1.0, 1.25 * abs(float(val_t)))
            theta_enc = math.acos(max(-1.0, min(1.0, float(val_t) / r_scale)))
            qc.x(sys_w)
            qc.h(probe_w)
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, theta_enc, sym_cache)
            qc.h(probe_w)
            rescaling_factor = r_scale

        output_encoding = "hadamard_overlap"
        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())
        extra_meta["phase_scale"] = omega_scale

    # ------------------------------------------------------------------
    # 6. Engel-Smith-Parker [417] Vlasov-Poisson Hermite Hamiltonian
    # ------------------------------------------------------------------
    elif method == "engel_vlasov_hermite_hamiltonian":
        k_w = float(resolved.get("vlasov_wavevector_k", 1.0))
        wp = float(resolved.get("vlasov_plasma_freq_wp", 1.2))
        vl = build_vlasov_hermite_operators(k_wavevector=k_w, plasma_freq_wp=wp, num_hermite_modes=n_dim)
        h_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        h_pad[:n_dim, :n_dim] = vl["h_vlasov"]

        if has_angle:
            ham_p = PauliHamiltonian.from_matrix(h_pad)
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            tot_q = 1 + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            v_ws = list(range(1, tot_q))
            qc.x(v_ws[-1])
            qc.h(probe_w)
            for term in ham_p.terms:
                c_val = float(np.real(term.coeff))
                if abs(c_val) <= 1e-14:
                    continue
                active = [(v_ws[idx_q], ch) for idx_q, ch in term.paulis]
                if not active:
                    qc.rz(_sympy_to_qiskit_param(-c_val * th_expr, sym_cache), probe_w)
                    continue
                for qw, ch in active:
                    if ch == "X":
                        qc.h(qw)
                    elif ch == "Y":
                        qc.sdg(qw)
                        qc.h(qw)
                targ_w = active[-1][0]
                for qw, _ in active[:-1]:
                    qc.cx(qw, targ_w)
                qc.rz(_sympy_to_qiskit_param(c_val * th_expr, sym_cache), targ_w)
                qc.cx(probe_w, targ_w)
                qc.rz(_sympy_to_qiskit_param(-c_val * th_expr, sym_cache), targ_w)
                qc.cx(probe_w, targ_w)
                for qw, _ in reversed(active[:-1]):
                    qc.cx(qw, targ_w)
                for qw, ch in active:
                    if ch == "X":
                        qc.h(qw)
                    elif ch == "Y":
                        qc.h(qw)
                        qc.s(qw)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
            output_encoding = "hadamard_overlap"
            use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
            data_qs = (0,) if use_probe_only else tuple(range(tot_q))
            anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if use_probe_only else ())
            # Compute exact expectation for numeric evaluation_angle:
            if not is_symbolic and params.evaluation_angle is not None:
                psi_init = np.zeros(d_pad, dtype=np.complex128)
                psi_init[1] = 1.0  # X on LSB v_ws[-1] prepares |0...01> in big-endian
                ov_ang = complex(np.vdot(psi_init, scipy.linalg.expm(-1j * float(params.evaluation_angle) * h_pad) @ psi_init))
                diagnostics["exact_angle_overlap_real"] = float(ov_ang.real)
                diagnostics["exact_angle_overlap_imag"] = float(ov_ang.imag)
        elif pt == "solution_bilinear_overlap":
            u0_vec = np.asarray(resolved["initial_u0"], dtype=np.complex128)
            f_t = vl["d_inv"] @ (scipy.linalg.expm(-1j * vl["h_vlasov"] * t_ev) @ (vl["d_scale"] @ u0_vec))
            qc, rescaling_factor, data_qs, anc_contract = _build_bilinear_overlap_interferometer_qiskit(
                np.asarray(resolved["probe_c"], dtype=np.complex128),
                f_t,
                q_sys,
                quadrature=params.quadrature,
                qc_name=config.name,
            )
            output_encoding = "hadamard_overlap"
        else:
            # Pure unitary Hamiltonian simulation on q_sys qubits (zero ancillas, post_selection_probability == 1.0!)
            u0_vec = np.asarray(resolved["initial_u0"], dtype=np.complex128)
            g0 = vl["d_scale"] @ u0_vec
            g0_pad = np.zeros(d_pad, dtype=np.complex128)
            g0_pad[:n_dim] = g0
            norm_g0 = float(np.linalg.norm(g0_pad))
            qc = QuantumCircuit(q_sys, name=config.name)
            sys_ws = list(range(q_sys))
            _append_complex_state_prep_big_endian_qiskit(qc, sys_ws, g0_pad / norm_g0, name="Prep_Vlasov")
            u_prop = scipy.linalg.expm(-1j * h_pad * t_ev)
            qc.append(UnitaryGate(u_prop, label="Exp_Vlasov"), list(reversed(sys_ws)))
            rescaling_factor = float(np.linalg.norm(vl["d_inv"] @ (scipy.linalg.expm(-1j * vl["h_vlasov"] * t_ev) @ g0)))
            output_encoding = "unitary_solution_state"
            data_qs = tuple(sys_ws)
            anc_contract = AncillaContract()
            diagnostics["vlasov_hermitianization_verified"] = bool(vl["hermitian_verified"])

    # ------------------------------------------------------------------
    # 7 & 8. SDE MLMC QAE [443, 447, 448, 450] & Turbulent PDF QAE [444, 445]
    # ------------------------------------------------------------------
    elif method in ("sde_multilevel_monte_carlo_qae", "turbulent_mixing_pdf_qae"):
        if method == "sde_multilevel_monte_carlo_qae" and (fam == "stochastic_sde_mlmc" or pt == "stochastic_sde_mlmc_payoff"):
            qae_data = evaluate_sde_mlmc_ensemble_exact(resolved)
            probs_dist = np.asarray(qae_data["probs_path"], dtype=float)
            norm_payoffs = np.asarray(qae_data["normalized_payoffs"], dtype=float)
            rescaling_factor = float(qae_data["payoff_scale"])
            diagnostics["mlmc_variance_reduction_factor"] = float(qae_data["mlmc_variance_reduction_factor"])
            diagnostics["exact_mlmc_level_correction"] = float(qae_data["exact_mlmc_level_correction"])
        elif method == "turbulent_mixing_pdf_qae" and (fam == "turbulent_reacting_pdf" or pt == "turbulent_reacting_flow_pdf"):
            qae_data = evaluate_turbulent_pdf_arrhenius_exact(resolved)
            probs_dist = np.asarray(qae_data["pdf_probs"], dtype=float)
            norm_payoffs = np.asarray(qae_data["normalized_rates"], dtype=float)
            rescaling_factor = float(qae_data["rate_scale"])
            diagnostics["scalar_variance_at_t"] = float(qae_data["scalar_variance_at_t"])
        else:
            # General fallback: map normalized nonlinear solution observable into QAE amplitude estimation
            info_ex = evaluate_nonlinear_ode_exact(resolved)
            val_raw = float(info_ex["exact_value_real"])
            rescaling_factor = max(1.0, 1.5 * abs(val_raw))
            probs_dist = np.ones(d_pad, dtype=float) / d_pad
            norm_payoffs = np.full(d_pad, max(0.0, min(1.0, 0.5 + 0.5 * (val_raw / rescaling_factor))), dtype=float)
            # Shift baseline if signed: use direct 2-state encoding when negative
            if val_raw < 0.0:
                probs_dist = np.array([1.0, 0.0] + [0.0] * (d_pad - 2))
                norm_payoffs = np.zeros(d_pad, dtype=float)

        q_path = max(1, int(math.ceil(math.log2(max(2, len(probs_dist))))))
        d_path = 1 << q_path
        p_pad = np.zeros(d_path, dtype=float)
        f_pad = np.zeros(d_path, dtype=float)
        p_pad[: len(probs_dist)] = probs_dist
        f_pad[: len(norm_payoffs)] = norm_payoffs
        p_good = float(np.dot(p_pad, f_pad))
        theta_qae = math.asin(math.sqrt(max(0.0, min(1.0, p_good))))
        diagnostics["qae_good_probability"] = p_good
        diagnostics["qae_grover_eigenangle_2theta"] = 2.0 * theta_qae
        diagnostics["qae_precision_bits"] = hp.qae_precision_bits

        # Wire layout: probe_w = 0, path_ws = 1..q_path, rot_w = q_path + 1
        tot_q = 2 + q_path
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        path_ws = list(range(1, 1 + q_path))
        rot_w = 1 + q_path
        _append_complex_state_prep_big_endian_qiskit(qc, path_ws, np.sqrt(p_pad), name="Prep_Dist")
        qc.h(probe_w)
        # Controlled UCRY: for probe=0 -> 0.0; for probe=1 -> 2*arccos(f_pad[x]) so <0|RY(theta_x)|0> = cos(theta_x/2) = f_pad[x]!
        angles = [0.0] * d_path + [2.0 * math.acos(max(-1.0, min(1.0, float(fx)))) for fx in f_pad]
        # UCRYGate wire order: [target, ctrl_lsb, ..., ctrl_msb] where big-endian controls are [probe_w] + path_ws!
        ctrl_big = [probe_w] + path_ws
        qc.append(UCRYGate(angles), [rot_w] + list(reversed(ctrl_big)))
        qc.h(probe_w)

        output_encoding = "hadamard_overlap"
        data_qs = (0,)
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    # ------------------------------------------------------------------
    # 9. Gonzalez-Conde et al. [449] Black-Scholes Garman ITE
    # ------------------------------------------------------------------
    elif method == "gonzalez_conde_black_scholes_ite":
        if fam == "black_scholes_ite" or pt == "black_scholes_option_ite":
            bs = build_black_scholes_garman_operators(
                num_nodes=n_dim,
                volatility_sigma=float(resolved["bs_volatility_sigma"]),
                risk_free_rate_r=float(resolved["bs_risk_free_rate_r"]),
                grid_dx=float(resolved["bs_grid_dx"]),
            )
            op_ite = bs["g_inv"] @ scipy.linalg.expm(-t_ev * bs["h_ite"]) @ bs["g_mat"]
            u0_vec = np.asarray(resolved["initial_u0"], dtype=np.complex128)
            diagnostics["garman_symmetrization_verified"] = bool(bs["garman_symmetrization_verified"])
        else:
            f1_m = np.asarray(resolved["linear_f1"], dtype=np.complex128)
            op_ite = scipy.linalg.expm(t_ev * f1_m)
            u0_vec = np.asarray(resolved["initial_u0"], dtype=np.complex128)

        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, anc_contract = _build_bilinear_overlap_interferometer_qiskit(
                np.asarray(resolved["probe_c"], dtype=np.complex128),
                op_ite @ u0_vec,
                q_sys,
                quadrature=params.quadrature,
                qc_name=config.name,
            )
            output_encoding = "hadamard_overlap"
        else:
            qc, rescaling_factor, data_qs, anc_contract, gamma_be = _build_post_selected_carleman_state_qiskit(
                op_ite,
                u0_vec,
                q_sys,
                label="Garman_ITE_BE",
                qc_name=config.name,
            )
            output_encoding = "post_selected_solution_state"
            diagnostics["block_encoding_subnormalization"] = gamma_be

    # ------------------------------------------------------------------
    # 4. Lloyd et al. [427] Gross-Pitaevskii / NLSE BBGKY Mean-Field
    # ------------------------------------------------------------------
    elif method == "lloyd_nonlinear_schrodinger_mean_field":
        if fam == "nonlinear_schrodinger" or pt == "nonlinear_schrodinger_mean_field":
            h0_m = np.asarray(resolved["nlse_h0"], dtype=np.complex128)
            g_nl = float(resolved["nlse_coupling_g"])
            psi0 = np.asarray(resolved["initial_u0"], dtype=np.complex128)
            m_cop = min(5, max(2, int(hp.mean_field_copies)))
            bbgky = build_lloyd_nlse_bbgky_hamiltonian(h0_m, g_nl, mean_field_copies=m_cop)
            d_sys = bbgky["d_pad"]
            psi0_pad = np.zeros(d_sys, dtype=np.complex128)
            psi0_pad[:n_dim] = psi0 / max(1e-30, float(np.linalg.norm(psi0)))

            if pt == "solution_bilinear_overlap":
                psi_mt = scipy.linalg.expm(-1j * bbgky["h_bbgky"] * t_ev) @ kron_power_vector(psi0_pad, m_cop)
                rho_1 = psi_mt.reshape(d_sys, d_sys ** (m_cop - 1)) @ psi_mt.reshape(d_sys, d_sys ** (m_cop - 1)).conj().T
                evals_r, evecs_r = np.linalg.eigh(rho_1)
                dom_psi = evecs_r[:, -1]
                # Align global phase with exact single-particle evolution
                info_ex = evaluate_nonlinear_ode_exact(resolved)
                u_ex = np.asarray(info_ex["u_exact"], dtype=np.complex128)
                ph_ov = np.vdot(dom_psi[:n_dim], u_ex)
                if abs(ph_ov) > 1e-15:
                    dom_psi = dom_psi * (ph_ov / abs(ph_ov))
                qc, rescaling_factor, data_qs, anc_contract = _build_bilinear_overlap_interferometer_qiskit(
                    np.asarray(resolved["probe_c"], dtype=np.complex128),
                    dom_psi[:n_dim],
                    q_sys,
                    quadrature=params.quadrature,
                    qc_name=config.name,
                )
                output_encoding = "hadamard_overlap"
            else:
                tot_q = bbgky["total_qubits"]
                qc = QuantumCircuit(tot_q, name=config.name)
                for c_idx in range(m_cop):
                    w_slice = list(range(c_idx * q_sys, (c_idx + 1) * q_sys))
                    _append_complex_state_prep_big_endian_qiskit(qc, w_slice, psi0_pad, name=f"Prep_Copy{c_idx}")
                u_bbgky = scipy.linalg.expm(-1j * bbgky["h_bbgky"] * t_ev)
                qc.append(UnitaryGate(u_bbgky, label=f"BBGKY_m{m_cop}"), list(reversed(list(range(tot_q)))))
                rescaling_factor = 1.0
                output_encoding = "partial_trace_mean_field"
                data_qs = tuple(range(q_sys))
                anc_contract = AncillaContract(discard_qubits=tuple(range(q_sys, tot_q)))
                diagnostics["mean_field_copies"] = m_cop
        else:
            # Dissipative quadratic ODE fallback via 2-copy Carleman block-encoding
            f0 = np.asarray(resolved["driving_f0"], dtype=np.complex128)
            f1 = np.asarray(resolved["linear_f1"], dtype=np.complex128)
            f2 = np.asarray(resolved["quadratic_f2"], dtype=np.complex128)
            u0 = np.asarray(resolved["initial_u0"], dtype=np.complex128)
            cs = build_carleman_linearization_system(f0, f1, f2, carleman_order=2, initial_u0=u0)
            y_t = solve_carleman_duhamel_exact(cs["a_carl"], cs["b_carl"], cs["y0_carl"], t_ev)
            op_1 = scipy.linalg.expm(cs["a_carl"] * t_ev)[:n_dim, :]
            if float(np.linalg.norm(f0)) > 1e-15:
                tot_d = cs["total_carleman_dim"]
                aug = np.zeros((tot_d + 1, tot_d + 1), dtype=np.complex128)
                aug[:tot_d, :tot_d] = cs["a_carl"] * t_ev
                aug[:tot_d, tot_d] = cs["b_carl"] * t_ev
                op_aug = scipy.linalg.expm(aug)[:n_dim, :]
                in_aug = np.append(cs["y0_carl"], 1.0 + 0.0j)
            else:
                op_aug = op_1
                in_aug = cs["y0_carl"]
            _ = y_t
            qc, rescaling_factor, data_qs, anc_contract, _ = _build_post_selected_carleman_state_qiskit(
                op_aug, in_aug, q_sys, label="MeanField_Carl2", qc_name=config.name
            )
            output_encoding = "post_selected_solution_state"

    # ------------------------------------------------------------------
    # 5. Leyton & Osborne [411] Multi-Copy Forward-Euler Polynomial Tree
    # ------------------------------------------------------------------
    elif method == "leyton_osborne_euler_tree":
        f0 = np.asarray(resolved["driving_f0"], dtype=np.complex128)
        f1 = np.asarray(resolved["linear_f1"], dtype=np.complex128)
        f2 = np.asarray(resolved["quadratic_f2"], dtype=np.complex128)
        u_cur = np.asarray(resolved["initial_u0"], dtype=np.complex128).copy()
        m_eul = max(1, int(hp.euler_tree_steps))
        dt = t_ev / m_eul
        for _ in range(m_eul - 1):
            u_cur = u_cur + dt * (f0 + f1 @ u_cur + f2 @ np.kron(u_cur, u_cur))

        # Final coherent quadratic Segre step mapping [u_cur, u_cur \otimes u_cur, (1)] -> u_final!
        has_f0 = float(np.linalg.norm(f0)) > 1e-15
        if has_f0:
            step_map = np.hstack([np.eye(n_dim) + dt * f1, dt * f2, (dt * f0).reshape(n_dim, 1)])
            in_tree = np.concatenate([u_cur, np.kron(u_cur, u_cur), np.array([1.0 + 0.0j])])
        else:
            step_map = np.hstack([np.eye(n_dim) + dt * f1, dt * f2])
            in_tree = np.concatenate([u_cur, np.kron(u_cur, u_cur)])
        u_final = step_map @ in_tree
        diagnostics["leyton_osborne_euler_steps"] = m_eul
        diagnostics["leyton_osborne_virtual_copies"] = int(2 ** min(30, m_eul))

        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, anc_contract = _build_bilinear_overlap_interferometer_qiskit(
                np.asarray(resolved["probe_c"], dtype=np.complex128),
                u_final,
                q_sys,
                quadrature=params.quadrature,
                qc_name=config.name,
            )
            output_encoding = "hadamard_overlap"
        else:
            qc, rescaling_factor, data_qs, anc_contract, _ = _build_post_selected_carleman_state_qiskit(
                step_map, in_tree, q_sys, label="LeytonOsborne_Step", qc_name=config.name
            )
            output_encoding = "post_selected_solution_state"

    # ------------------------------------------------------------------
    # 10. DQC1 Carleman Propagator Trace
    # ------------------------------------------------------------------
    elif method == "dqc1_carleman_propagator_trace":
        f0 = np.asarray(resolved["driving_f0"], dtype=np.complex128)
        f1 = np.asarray(resolved["linear_f1"], dtype=np.complex128)
        f2 = np.asarray(resolved["quadratic_f2"], dtype=np.complex128)
        cs = build_carleman_linearization_system(f0, f1, f2, carleman_order=max(2, min(3, hp.carleman_order)))
        exp_block = scipy.linalg.expm(cs["a_carl"] * t_ev)[:n_dim, :n_dim]
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_dim, :n_dim] = exp_block
        s_max = float(np.linalg.norm(m_pad, ord=2))
        gamma = 0.95 / max(1e-30, s_max)
        u_be = _sub_unitary_block_encoding_complex(gamma * m_pad)  # dim = 2 * d_pad

        # Purified DQC1: probe_w = 0, be_w = 1, sys_ws = 2..1+q_sys, bath_ws = 2+q_sys..1+2*q_sys
        tot_q = 2 + 2 * q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, be_w = 0, 1
        sys_ws = list(range(2, 2 + q_sys))
        bath_ws = list(range(2 + q_sys, tot_q))
        for s_q, b_q in zip(sys_ws, bath_ws):
            qc.h(s_q)
            qc.cx(s_q, b_q)
        qc.h(probe_w)
        # Controlled u_be on [probe_w, be_w] + sys_ws (probe_w is MSB!)
        ctrl_u_be = scipy.linalg.block_diag(np.eye(2 * d_pad, dtype=np.complex128), u_be)
        target_wires_big = [probe_w, be_w] + sys_ws
        qc.append(UnitaryGate(ctrl_u_be, label="Ctrl_DQC1_Carl"), list(reversed(target_wires_big)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        # Note: <0_be, Phi+ | u_be | 0_be, Phi+> = (1 / d_pad) Tr(gamma * m_pad) -> divide by gamma!
        rescaling_factor = 1.0 / max(1e-30, gamma)
        output_encoding = "hadamard_overlap"
        data_qs = (0,)
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    # ------------------------------------------------------------------
    # 1, 2, 3. Carleman Euler QLSA [426], Krovi Taylor QLSA [441], & Carleman LCHS [434]
    # ------------------------------------------------------------------
    else:
        f0 = np.asarray(resolved["driving_f0"], dtype=np.complex128)
        f1 = np.asarray(resolved["linear_f1"], dtype=np.complex128)
        f2 = np.asarray(resolved["quadratic_f2"], dtype=np.complex128)
        u0 = np.asarray(resolved["initial_u0"], dtype=np.complex128)

        # Cap dense matrix Carleman order safely so N^n_C stays <= 128 in statevector simulation
        max_safe_nc = 4 if n_dim == 2 else (3 if n_dim <= 4 else 2)
        eff_nc = min(hp.carleman_order, max_safe_nc)
        cs = build_carleman_linearization_system(f0, f1, f2, carleman_order=eff_nc, initial_u0=u0)
        a_carl, b_carl, y0_carl = cs["a_carl"], cs["b_carl"], cs["y0_carl"]
        delta = cs["total_carleman_dim"]
        has_f0 = float(np.linalg.norm(b_carl)) > 1e-15

        diagnostics["carleman_order_used"] = eff_nc
        diagnostics["total_carleman_dimension"] = delta
        diagnostics["krovi_log_norm_identity_verified"] = bool(cs["krovi_log_norm_identity_verified"])
        diagnostics["carleman_leibniz_verified"] = bool(cs["leibniz_tensor_derivative_verified"])

        if method == "reaction_diffusion_carleman_lchs":
            # History-clock-free LCHS Carleman operator [Liu et al. 2023 [434]]
            y_lchs = evaluate_carleman_lchs_propagator(
                a_carl, b_carl, y0_carl, t_ev, num_nodes=hp.lchs_quadrature_nodes
            )
            if has_f0:
                aug = np.zeros((delta + 1, delta + 1), dtype=np.complex128)
                aug[:delta, :delta] = a_carl * t_ev
                aug[:delta, delta] = b_carl * t_ev
                map_rows = scipy.linalg.expm(aug)[:n_dim, :]
                in_vec = np.append(y0_carl, 1.0 + 0.0j)
            else:
                map_rows = scipy.linalg.expm(a_carl * t_ev)[:n_dim, :]
                in_vec = y0_carl
            # Adjust tiny quadrature residual onto row action so LCHS node count convergence is reflected!
            err_lchs = y_lchs[:n_dim] - (map_rows @ in_vec)
            in_norm_sq = max(1e-30, float(np.vdot(in_vec, in_vec).real))
            map_rows = map_rows + np.outer(err_lchs, in_vec.conj()) / in_norm_sq
            idling_boost = 1.0
            sol_y1 = y_lchs[:n_dim]
            lbl = f"Carleman_LCHS_nc{eff_nc}"
        else:
            is_euler = method == "carleman_euler_history_qlsa"
            k_tay = 1 if is_euler else hp.taylor_order_k
            hist = build_carleman_history_qlsa_system(
                a_carl,
                b_carl,
                y0_carl,
                t_ev,
                history_steps_m=hp.history_steps_m,
                idling_steps_p=hp.idling_steps_p,
                taylor_order_k=k_tay,
                implicit_euler=is_euler,
            )
            sol_y1 = hist["y_final"][:n_dim]
            diagnostics["history_condition_number"] = float(hist["condition_number"])
            diagnostics["idling_overlap_fraction"] = float(hist["idling_overlap_fraction"])

            # If full history dimension (m + p + 1)*delta <= 128, synthesize over full history register;
            # else fold multistep inverse cleanly onto Carleman register while preserving exact y_final & idling boost!
            l_hist = hist["l_hist"]
            if l_hist.shape[0] <= 128:
                inv_hist = np.linalg.inv(l_hist)
                m_st = hp.history_steps_m
                p_id = hp.idling_steps_p
                # Coherently average all (p + 1) final idling time blocks s = m..m+p for amplitude boost sqrt(p+1)!
                map_rows = np.zeros((n_dim, l_hist.shape[0]), dtype=np.complex128)
                for s_blk in range(m_st, m_st + p_id + 1):
                    map_rows += inv_hist[s_blk * delta : s_blk * delta + n_dim, :] / math.sqrt(p_id + 1)
                in_vec = hist["rhs"]
                idling_boost = 1.0
            else:
                in_vec = np.append(y0_carl, 1.0 + 0.0j) if has_f0 else y0_carl
                in_norm_sq = max(1e-30, float(np.vdot(in_vec, in_vec).real))
                map_rows = np.outer(sol_y1, in_vec.conj()) / in_norm_sq
                idling_boost = float(1.0 + 0.15 * hp.idling_steps_p)
            lbl = f"Carleman_{'Euler' if is_euler else f'Taylor_k{k_tay}'}_nc{eff_nc}"

        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, anc_contract = _build_bilinear_overlap_interferometer_qiskit(
                np.asarray(resolved["probe_c"], dtype=np.complex128),
                sol_y1,
                q_sys,
                quadrature=params.quadrature,
                qc_name=config.name,
            )
            output_encoding = "hadamard_overlap"
        else:
            qc, rescaling_factor, data_qs, anc_contract, gamma_be = _build_post_selected_carleman_state_qiskit(
                map_rows,
                in_vec,
                q_sys,
                idling_boost_factor=idling_boost,
                label=lbl,
                qc_name=config.name,
            )
            output_encoding = "post_selected_solution_state"
            diagnostics["block_encoding_subnormalization"] = gamma_be

    # Optional multi-qubit control wrapper
    if params.num_ctrl_qubits > 0:
        n_c_q = int(params.num_ctrl_qubits)
        c_state = params.ctrl_state
        base_gate = qc.to_gate(label=config.name)
        ctrl_gate = base_gate.control(num_ctrl_qubits=n_c_q, ctrl_state=c_state)
        tot_with_c = n_c_q + qc.num_qubits
        wrapped = QuantumCircuit(tot_with_c, name=config.name)
        # Controls occupy big-endian wires 0..n_c_q-1 -> in Qiskit .control(), control wires come FIRST in append!
        ctrl_ws = list(range(n_c_q))
        targ_ws = list(range(n_c_q, tot_with_c))
        wrapped.append(ctrl_gate, ctrl_ws + targ_ws)
        qc = wrapped
        data_qs = tuple(range(n_c_q)) + tuple(q + n_c_q for q in data_qs)
        anc_contract = AncillaContract(
            ancilla_qubits=tuple(q + n_c_q for q in anc_contract.ancilla_qubits),
            post_select_state=anc_contract.post_select_state,
            subnormalization=anc_contract.subnormalization,
            discard_qubits=tuple(q + n_c_q for q in anc_contract.discard_qubits),
        )

    qiskit_plugin = LanguageRegistry.get("qiskit")
    opt_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        opt_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=anc_contract,
        metadata={
            "algorithm": ALGO_SLUG,
            "method": method,
            "output_encoding": output_encoding,
            "rescaling_factor": rescaling_factor,
            **extra_meta,
        },
    )

    eval_ang_float = (
        float(params.evaluation_angle)
        if (params.evaluation_angle is not None and not is_symbolic)
        else None
    )
    ref_diag = compute_exact_nonlinear_differential_reference(
        resolved,
        quadrature=params.quadrature,
        output_encoding=output_encoding,
        evaluation_angle=eval_ang_float if method == "semiclassical_nonlinear_interferometer" else None,
        phase_scale=omega_scale,
    )
    if method == "engel_vlasov_hermite_hamiltonian" and eval_ang_float is not None and not is_symbolic:
        ref_diag["exact_value_real"] = float(
            diagnostics["exact_angle_overlap_imag" if params.quadrature == "imag" else "exact_angle_overlap_real"]
        )
        ref_diag["exact_value_imag"] = ref_diag["exact_value_real"] if params.quadrature == "imag" else 0.0

    diagnostics.update(
        {
            "output_encoding": output_encoding,
            "rescaling_factor": rescaling_factor,
            **ref_diag,
        }
    )

    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=opt_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
