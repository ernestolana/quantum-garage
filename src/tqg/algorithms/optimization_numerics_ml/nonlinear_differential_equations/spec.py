"""Typed problem parameters, hyperparameters, canonical nonlinear ODE/PDE/SDE presets,
superpolynomial complexity profiles, and scalable Carleman / log-norm / BBGKY / QAE analyzer
for *Solving Nonlinear Differential Equations* (`solving_nonlinear_differential_equations` /
`nonlinear_differential_equations`).

Synthesizes all Carleman-linearization, log-norm truncated-Taylor, reaction-diffusion,
Gross–Pitaevskii / nonlinear-Schrödinger mean-field, forward-Euler amplitude-tree, linearized
Vlasov–Poisson plasma, stochastic-differential-equation (SDE) Multilevel Monte Carlo (MLMC),
turbulent-mixing Fokker–Planck PDF, Black–Scholes imaginary-time Schrödinger, Cole–Hopf, and
$\\mathsf{DQC1}$ paradigms in the Quantum Algorithm Zoo entry *Solving Nonlinear Differential
Equations* and its 13 cited foundational references:
1. **Leyton & Osborne Forward-Euler Polynomial Amplitude Transformation** for sparse polynomial
   ODEs $\\frac{d\\mathbf{u}}{dt} = \\mathbf{f}(\\mathbf{u})$ consuming multi-copy tensor states with
   exponential scaling in $T$ [Leyton & Osborne (2008), `arXiv:0812.4423` `[Zoo #411]`].
2. **Liu–Kolden–Krovi–Loureiro–Trivisa–Childs Carleman Linearization + QLSA** lifting dissipative
   quadratic ODEs $\\frac{d\\mathbf{u}}{dt} = \\mathbf{F}_0 + F_1\\mathbf{u} + F_2(\\mathbf{u}\\otimes\\mathbf{u})$
   into truncated Kronecker-power states $\\mathbf{y}_j = \\mathbf{u}^{\\otimes j}$ ($1 \\le j \\le n_C$)
   in $\\mathcal{O}(T^2 q / \\epsilon\\,\\mathrm{polylog}(N, T, 1/\\epsilon))$ time under the corrected
   dissipativity & effective nonlinearity condition $R < 1$ (diagnosing norm-decay / blowup barriers
   when $R \\ge 1$) [Liu et al., *PNAS* 118(35), e2026805118 (2021), `arXiv:2011.03185` + Correction
   `doi:10.1073/pnas.2615307123` `[Zoo #426]`; Harrow, Hassidim & Lloyd (2009) `[Zoo #104]`].
3. **Krovi Log-Norm Carleman Truncated-Taylor QLSA & Liu–An–Fang–Wang–Low–Jordan Nonlinear
   Reaction–Diffusion PDEs** extending Carleman convergence to non-diagonalizable generators via
   the logarithmic norm $\\mu_2(F_1) < 0$ ($\\mu_2(A_j^j) = j\\mu_2(F_1)$) with $\\mathrm{polylog}(1/\\epsilon)$
   precision scaling, and discretizing $\\partial_t u = D\\nabla^2 u + f(u)$ with $L^2 / L^\\infty$
   stability & nonlinear energy estimation [Krovi, *Quantum* 7:913 (2023), `arXiv:2202.01054` `[Zoo #441]`;
   Liu, An, Fang, Wang, Low & Jordan, *Commun. Math. Phys.* 404, 963–1020 (2023), `arXiv:2205.01141`
   `[Zoo #434]`; Berry, Childs, Ostrander & Wang (2017) `[Zoo #410]`].
4. **Lloyd et al. Nonlinear Schrödinger / Gross–Pitaevskii Mean-Field Solver & Engel–Smith–Parker
   Vlasov–Poisson Plasma Kinetic Algorithm** simulating $i\\partial_t\\psi = H_0\\psi + g_{\\mathrm{nl}}|\\psi|^2\\psi$
   via $m$-copy symmetric BBGKY partial-trace evolution in $\\mathcal{O}(T^2/\\epsilon)$, and mapping the
   linearized Vlasov–Poisson equation onto an exact Hermitian Fourier–Hermite Hamiltonian $H_{\\mathrm{Vlasov}}$
   capturing collisionless Landau damping [Lloyd et al. (2020), `arXiv:2011.06571` `[Zoo #427]`;
   Engel, Smith & Parker, *PRA* 100, 062315 (2019), `arXiv:1907.09418` `[Zoo #417]`].
5. **Quantum-Accelerated SDE / Multilevel Monte Carlo Finance, Turbulent Reacting Fluid PDFs &
   Black–Scholes Imaginary-Time Schrödinger Evolution** achieving $\\mathcal{O}(\\epsilon^{-1})$ precision
   via Quantum Amplitude Estimation `[Zoo #18]` for financial SDEs `[Zoo #443, #447, #448, #450]` and
   turbulent combustion PDFs `[Zoo #444, #445]`, plus Garman gauge-transformed imaginary-time
   Schrödinger option pricing `[Zoo #449]` [An et al., *Quantum* 5:481 (2021) `[Zoo #443]`;
   Kaneko et al., *QIP* 20:185 (2021) `[Zoo #447]`; Rebentrost, Gupt & Bromley, *PRA* 98, 022321 (2018)
   `[Zoo #448]`; Bouland et al., `arXiv:2011.06492` `[Zoo #450]`; Xu, Daley, Givi & Somma (2018, 2019)
   `[Zoo #444, #445]`; Gonzalez-Conde, Rodríguez-Rozas, Solano & Sanz, *PRR* 5, 043220 (2024) `[Zoo #449]`].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "solving_nonlinear_differential_equations"

NonlinearDifferentialProblemType = Literal[
    "dissipative_quadratic_ode_state",
    "solution_bilinear_overlap",
    "reaction_diffusion_nonlinear_pde",
    "nonlinear_schrodinger_mean_field",
    "vlasov_poisson_plasma_pde",
    "stochastic_sde_mlmc_payoff",
    "turbulent_reacting_flow_pdf",
    "black_scholes_option_ite",
    "dqc1_carleman_propagator_trace",
]

NonlinearDifferentialSynthesisMethod = Literal[
    "auto",
    "carleman_euler_history_qlsa",
    "krovi_carleman_taylor_qlsa",
    "reaction_diffusion_carleman_lchs",
    "lloyd_nonlinear_schrodinger_mean_field",
    "leyton_osborne_euler_tree",
    "engel_vlasov_hermite_hamiltonian",
    "sde_multilevel_monte_carlo_qae",
    "turbulent_mixing_pdf_qae",
    "gonzalez_conde_black_scholes_ite",
    "dqc1_carleman_propagator_trace",
    "semiclassical_nonlinear_interferometer",
]


def _build_diagonal_quadratic_f2(beta_coeffs: Sequence[float | complex]) -> list[list[float]]:
    """Construct diagonal quadratic coupling $F_2 \\in \\mathbb{R}^{N \\times N^2}$ where
    $(F_2(\\mathbf{u}\\otimes\\mathbf{u}))_i = \\beta_i u_i^2$ (index $i \\cdot N + i$).
    """
    n = len(beta_coeffs)
    f2 = np.zeros((n, n * n), dtype=float)
    for i, b_val in enumerate(beta_coeffs):
        f2[i, i * n + i] = float(np.real(b_val))
    return f2.tolist()


def _build_fisher_kpp_1d_operators(
    num_nodes: int,
    diffusion_d: float,
    linear_decay_gamma: float,
    quadratic_beta: float,
) -> tuple[list[list[float]], list[list[float]]]:
    """Construct 1D Dirichlet finite-difference generator $F_1 = D \\Delta_{\\mathrm{FD}} - \\gamma I$
    and pointwise quadratic reaction $F_2(\\mathbf{u}\\otimes\\mathbf{u})_i = \\beta u_i^2$ [Liu et al. 2023 `[434]`].
    """
    n = int(num_nodes)
    dx = 1.0 / (n + 1)
    scale = float(diffusion_d) / (dx * dx)
    f1 = np.zeros((n, n), dtype=float)
    for i in range(n):
        f1[i, i] = -2.0 * scale - float(linear_decay_gamma)
        if i + 1 < n:
            f1[i, i + 1] = scale
            f1[i + 1, i] = scale
    f2 = _build_diagonal_quadratic_f2([quadratic_beta] * n)
    return f1.tolist(), f2


def _build_burgers_periodic_operators(
    num_nodes: int,
    viscosity_nu: float,
) -> tuple[list[list[float]], list[list[float]], list[float]]:
    """Construct periodic spectral viscous Burgers PDE $\\partial_t u + u\\,\\partial_x u = \\nu\\,\\partial_x^2 u$
    on $[0, 2\\pi)$ ($F_1 = \\nu D_2$, $(F_2(\\mathbf{u}\\otimes\\mathbf{u}))_i = -u_i (D_1 \\mathbf{u})_i$)
    with exact Cole–Hopf initial profile $u_0(x) = 2\\nu a \\sin(x) / (1 + a \\cos(x))$.
    """
    n = int(num_nodes)
    dx = 2.0 * math.pi / n
    xs = np.arange(n, dtype=float) * dx
    ks = np.fft.fftfreq(n, d=dx / (2.0 * math.pi))
    # Zero Nyquist asymmetry on even grids for real antisymmetric D1:
    ks_d1 = ks.copy()
    if n % 2 == 0:
        ks_d1[n // 2] = 0.0
    f_dft = np.fft.fft(np.eye(n), axis=0) / math.sqrt(n)
    d1 = np.real(f_dft.conj().T @ np.diag(1j * ks_d1) @ f_dft)
    d2 = np.real(f_dft.conj().T @ np.diag(-(ks * ks)) @ f_dft)
    # Add tiny zero-mode damping -0.25*|0><0|_k on constant mode (which Cole-Hopf preserves at 0!)
    # so F1 is strictly negative-definite on all modes including k=0!
    proj_zero = np.ones((n, n), dtype=float) / n
    f1 = float(viscosity_nu) * d2 - 0.5 * float(viscosity_nu) * proj_zero
    f2 = np.zeros((n, n * n), dtype=float)
    for i in range(n):
        for j in range(n):
            # -0.5 * (u_i * D1_{i,j} u_j + D1_{i,j} u_j * u_i) symmetrized in Kronecker product
            f2[i, i * n + j] -= 0.5 * float(d1[i, j])
            f2[i, j * n + i] -= 0.5 * float(d1[i, j])
    a_ch = 0.28
    u0 = (2.0 * float(viscosity_nu) * a_ch * np.sin(xs) / (1.0 + a_ch * np.cos(xs))).tolist()
    return f1.tolist(), f2.tolist(), u0


_FISHER_F1_4, _FISHER_F2_4 = _build_fisher_kpp_1d_operators(4, diffusion_d=0.05, linear_decay_gamma=0.9, quadratic_beta=-0.35)
_BURGERS_F1_4, _BURGERS_F2_4, _BURGERS_U0_4 = _build_burgers_periodic_operators(4, viscosity_nu=0.45)


_NAMED_NONLINEAR_ODE_INSTANCES: dict[str, dict[str, Any]] = {
    "carleman_dissipative_quadratic_2": {
        "canonical_name": "liu_kolden_krovi_dissipative_carleman_2",
        "nonlinear_family": "dissipative_carleman",
        "default_problem_type": "dissipative_quadratic_ode_state",
        # Non-normal Hurwitz-dissipative 2D quadratic ODE with R < 1 [Liu et al. PNAS 2021 [426]; Krovi 2023 [441]]
        "linear_f1": [
            [-1.3, 0.45],
            [-0.25, -1.1],
        ],
        "quadratic_f2": [
            [0.24, -0.08, -0.08, 0.14],
            [0.10, 0.05, 0.05, -0.18],
        ],
        "driving_f0": [0.06, -0.04],
        "initial_u0": [0.55, -0.35],
        "probe_c": [0.8, -0.6],
        "evolution_time": 0.75,
        "observable": {"Z": 1.0},
    },
    "krovi_defective_dissipative_2": {
        "canonical_name": "krovi_non_diagonalizable_log_norm_2",
        "nonlinear_family": "defective_log_norm",
        "default_problem_type": "dissipative_quadratic_ode_state",
        # Strictly defective Jordan block F_1 = [[-1.4, 0.8], [0.0, -1.4]] (non-diagonalizable!)
        # where mu_2(F_1) = -1.4 + 0.4 = -1.0 < 0 and R_log < 1 [Krovi Quantum 7:913, 2023 [441]]!
        "linear_f1": [
            [-1.4, 0.8],
            [0.0, -1.4],
        ],
        "quadratic_f2": [
            [0.22, 0.06, 0.06, -0.15],
            [-0.05, 0.08, 0.08, 0.20],
        ],
        "driving_f0": [0.0, 0.0],
        "initial_u0": [0.5, 0.4],
        "probe_c": [0.7, 0.5],
        "evolution_time": 0.7,
        "observable": {"Z": 1.0},
    },
    "bernoulli_exact_logistic_4": {
        "canonical_name": "bernoulli_decoupled_logistic_exact_4",
        "nonlinear_family": "bernoulli_exact",
        "default_problem_type": "dissipative_quadratic_ode_state",
        # Exact closed-form u_i(T) = u_i(0)*e^{-gamma_i T} / (1 - (beta_i/gamma_i)*u_i(0)*(1 - e^{-gamma_i T}))!
        "bernoulli_gammas": [1.2, 1.5, 1.8, 2.1],
        "bernoulli_betas": [-0.35, 0.30, -0.25, 0.28],
        "linear_f1": [
            [-1.2, 0.0, 0.0, 0.0],
            [0.0, -1.5, 0.0, 0.0],
            [0.0, 0.0, -1.8, 0.0],
            [0.0, 0.0, 0.0, -2.1],
        ],
        "quadratic_f2": _build_diagonal_quadratic_f2([-0.35, 0.30, -0.25, 0.28]),
        "driving_f0": [0.0, 0.0, 0.0, 0.0],
        "initial_u0": [0.6, 0.45, -0.35, 0.3],
        "probe_c": [0.6, 0.4, -0.5, 0.3],
        "evolution_time": 0.65,
        "observable": {"ZI": 1.0},
    },
    "supercritical_norm_blowup_2": {
        "canonical_name": "supercritical_reynolds_r_gt_1_barrier_2",
        "nonlinear_family": "supercritical_barrier",
        "default_problem_type": "dissipative_quadratic_ode_state",
        # R > 1 regime (weak dissipation alpha_1 = 0.25 vs strong quadratic coupling) illustrating
        # the Zoo entry's Carleman / unitarity norm-growth boundary [Liu et al. [426]]!
        "linear_f1": [
            [-0.25, 0.0],
            [0.0, -0.30],
        ],
        "quadratic_f2": [
            [-0.85, 0.10, 0.10, -0.40],
            [0.15, -0.20, -0.20, -0.75],
        ],
        "driving_f0": [0.0, 0.0],
        "initial_u0": [0.7, 0.5],
        "probe_c": [0.8, 0.6],
        "evolution_time": 0.4,
        "observable": {"Z": 1.0},
    },
    "fisher_kpp_reaction_diffusion_4": {
        "canonical_name": "liu_an_fang_fisher_kpp_reaction_diffusion_4",
        "nonlinear_family": "reaction_diffusion",
        "default_problem_type": "reaction_diffusion_nonlinear_pde",
        # 1D Fisher-KPP reaction-diffusion PDE du/dt = D u_xx - gamma u + beta u^2 [Liu et al. CMP 2023 [434]]
        "diffusion_coeff_d": 0.05,
        "linear_f1": _FISHER_F1_4,
        "quadratic_f2": _FISHER_F2_4,
        "driving_f0": [0.0, 0.0, 0.0, 0.0],
        "initial_u0": [0.25, 0.45, 0.40, 0.20],
        "probe_c": [0.5, 0.5, 0.5, 0.5],
        "evolution_time": 0.55,
        "observable": {"ZI": 1.0},
    },
    "viscous_burgers_cole_hopf_4": {
        "canonical_name": "viscous_burgers_periodic_cole_hopf_4",
        "nonlinear_family": "cole_hopf_burgers",
        "default_problem_type": "reaction_diffusion_nonlinear_pde",
        "viscosity_nu": 0.45,
        "cole_hopf_amplitude": 0.28,
        "linear_f1": _BURGERS_F1_4,
        "quadratic_f2": _BURGERS_F2_4,
        "driving_f0": [0.0, 0.0, 0.0, 0.0],
        "initial_u0": _BURGERS_U0_4,
        "probe_c": [0.0, 0.7071067811865475, 0.0, -0.7071067811865475],
        "evolution_time": 0.5,
        "observable": {"ZI": 1.0},
    },
    "gross_pitaevskii_nlse_2": {
        "canonical_name": "lloyd_gross_pitaevskii_nlse_dimer_2",
        "nonlinear_family": "nonlinear_schrodinger",
        "default_problem_type": "nonlinear_schrodinger_mean_field",
        # Bose-Einstein condensate dimer i d/dt psi = H_0 psi + g_nl |psi|^2 psi [Lloyd et al. 2020 [427]]
        "nlse_h0": [
            [0.35, -0.65],
            [-0.65, -0.35],
        ],
        "nlse_coupling_g": 0.75,
        "initial_u0": [0.85, 0.5267826876426369],
        "probe_c": [1.0, 0.0],
        "evolution_time": 0.5,
        "observable": {"Z": 1.0},
    },
    "vlasov_landau_hermite_4": {
        "canonical_name": "engel_smith_parker_vlasov_hermite_4",
        "nonlinear_family": "vlasov_plasma",
        "default_problem_type": "vlasov_poisson_plasma_pde",
        # Linearized Vlasov-Poisson plasma equation in 4 Hermite velocity modes [Engel, Smith & Parker PRA 2019 [417]]
        "vlasov_wavevector_k": 1.0,
        "vlasov_plasma_freq_wp": 1.2,
        "vlasov_hermite_modes": 4,
        "initial_u0": [0.85, 0.35, 0.15, 0.0],
        "probe_c": [1.0, 0.0, 0.0, 0.0],
        "evolution_time": 0.8,
        "observable": {"ZI": 1.0},
    },
    "sde_cir_nonlinear_mlmc_4": {
        "canonical_name": "an_linden_liu_montanaro_sde_mlmc_4",
        "nonlinear_family": "stochastic_sde_mlmc",
        "default_problem_type": "stochastic_sde_mlmc_payoff",
        # Nonlinear mean-reverting SDE dX_t = kappa_mr*(theta_mr - X_t - lambda_nl*X_t^2) dt + sigma_sde*sqrt(max(X_t,0)) dW_t
        # with 8 discrete Brownian path scenarios for exact Milstein MLMC QAE [An et al. Quantum 2021 [443]; [447, 448, 450]]
        "sde_initial_x0": 0.65,
        "sde_drift_kappa": 1.4,
        "sde_mean_theta": 0.55,
        "sde_nonlinear_lambda": 0.35,
        "sde_volatility_sigma": 0.28,
        "sde_strike_k": 0.50,
        "sde_num_paths": 8,
        "evolution_time": 0.6,
        "observable": {"Z": 1.0},
    },
    "xu_turbulent_arrhenius_mixing_4": {
        "canonical_name": "xu_daley_givi_somma_turbulent_pdf_4",
        "nonlinear_family": "turbulent_reacting_pdf",
        "default_problem_type": "turbulent_reacting_flow_pdf",
        # Fokker-Planck / Langevin IEM mixing + nonlinear Arrhenius reactant conversion [Xu, Daley, Givi & Somma [444, 445]]
        "mixing_freq_omega": 1.6,
        "mixing_diffusivity_sigma": 0.22,
        "arrhenius_preexp_a": 1.8,
        "arrhenius_zel_beta": 2.4,
        "pdf_num_bins": 8,
        "evolution_time": 0.5,
        "observable": {"Z": 1.0},
    },
    "black_scholes_garman_ite_4": {
        "canonical_name": "gonzalez_conde_black_scholes_garman_ite_4",
        "nonlinear_family": "black_scholes_ite",
        "default_problem_type": "black_scholes_option_ite",
        # Double-barrier Black-Scholes option PDE mapped to imaginary-time Schrodinger evolution [Gonzalez-Conde et al. PRR 2024 [449]]
        "bs_volatility_sigma": 0.30,
        "bs_risk_free_rate_r": 0.05,
        "bs_grid_dx": 0.25,
        "bs_num_nodes": 4,
        "initial_u0": [0.25, 0.65, 0.80, 0.35],
        "probe_c": [0.2, 0.5, 0.5, 0.2],
        "evolution_time": 0.6,
        "observable": {"ZI": 1.0},
    },
}


def _parse_parametric_nonlinear_instance(name: str) -> dict[str, Any] | None:
    """Resolve scalable $\\mathcal{O}(\\log N)$ analytical instances up to $N = 2^{60}+$ without
    materializing dense matrices (`bernoulli_logistic_q50`, `reaction_diffusion_3d_grid_64`,
    `vlasov_hermite_modes_65536`, `nlse_bosonic_modes_4096`, `sde_basket_dim_200`,
    `turbulent_pdf_species_50`).
    """
    s = name.strip().lower()

    m_bern = re.fullmatch(r"bernoulli_logistic_q(\d+)", s)
    if m_bern:
        q = max(2, int(m_bern.group(1)))
        n_dim = 1 << q
        # Mode 0 carries initial amplitude u_0(0) = 0.55 with gamma_0 = 1.5, beta_0 = -0.35 -> exact analytical u(T)!
        return {
            "label": s,
            "analytical_parametric": True,
            "nonlinear_family": "bernoulli_exact",
            "default_problem_type": "dissipative_quadratic_ode_state",
            "dimension_n": n_dim,
            "qubit_count_q": q,
            "max_sparsity": 2,
            "dissipation_alpha1": 1.5,
            "log_norm_mu2": -1.5,
            "spectral_norm_f1": 1.5 + 0.02 * q,
            "spectral_norm_f2": 0.35,
            "norm_f0": 0.0,
            "norm_u0": 0.55,
            "reynolds_ratio_r": (0.35 * 0.55) / 1.5,
            "bernoulli_mode0_gamma": 1.5,
            "bernoulli_mode0_beta": -0.35,
            "bernoulli_mode0_u0": 0.55,
            "evolution_time": 0.8,
        }

    m_rd = re.fullmatch(r"reaction_diffusion_3d_grid_(\d+)", s)
    if m_rd:
        g_side = max(4, int(m_rd.group(1)))
        n_dim = g_side ** 3
        q = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        alpha1 = 1.2 + 3.0 * 0.05 * ((math.pi * (g_side / (g_side + 1))) ** 2 / max(1.0, float(g_side ** 2)))
        norm_f1 = 1.2 + 12.0 * 0.05 * float((g_side + 1) ** 2)
        norm_f2 = 0.35
        norm_u0 = 0.45
        return {
            "label": s,
            "analytical_parametric": True,
            "nonlinear_family": "reaction_diffusion",
            "default_problem_type": "reaction_diffusion_nonlinear_pde",
            "spatial_dimension_d": 3,
            "grid_side": g_side,
            "dimension_n": n_dim,
            "qubit_count_q": q,
            "max_sparsity": 7,
            "dissipation_alpha1": alpha1,
            "log_norm_mu2": -alpha1,
            "spectral_norm_f1": norm_f1,
            "spectral_norm_f2": norm_f2,
            "norm_f0": 0.0,
            "norm_u0": norm_u0,
            "reynolds_ratio_r": (norm_f2 * norm_u0) / alpha1,
            "evolution_time": 1.0,
        }

    m_vl = re.fullmatch(r"vlasov_hermite_modes_(\d+)", s)
    if m_vl:
        m_modes = max(4, int(m_vl.group(1)))
        q = max(1, int(math.ceil(math.log2(max(2, m_modes)))))
        norm_h = math.sqrt(m_modes / 2.0) * 2.0
        return {
            "label": s,
            "analytical_parametric": True,
            "nonlinear_family": "vlasov_plasma",
            "default_problem_type": "vlasov_poisson_plasma_pde",
            "dimension_n": m_modes,
            "qubit_count_q": q,
            "max_sparsity": 2,
            "dissipation_alpha1": 0.0,
            "log_norm_mu2": 0.0,
            "spectral_norm_f1": norm_h,
            "spectral_norm_f2": 0.0,
            "norm_f0": 0.0,
            "norm_u0": 1.0,
            "reynolds_ratio_r": 0.0,
            "vlasov_wavevector_k": 1.0,
            "vlasov_plasma_freq_wp": 1.2,
            "evolution_time": 1.5,
        }

    m_nlse = re.fullmatch(r"nlse_bosonic_modes_(\d+)", s)
    if m_nlse:
        n_dim = max(4, int(m_nlse.group(1)))
        q = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        return {
            "label": s,
            "analytical_parametric": True,
            "nonlinear_family": "nonlinear_schrodinger",
            "default_problem_type": "nonlinear_schrodinger_mean_field",
            "dimension_n": n_dim,
            "qubit_count_q": q,
            "max_sparsity": 4,
            "dissipation_alpha1": 0.0,
            "log_norm_mu2": 0.0,
            "spectral_norm_f1": 4.0,
            "spectral_norm_f2": 0.75,
            "norm_f0": 0.0,
            "norm_u0": 1.0,
            "reynolds_ratio_r": 0.75,
            "nlse_coupling_g": 0.75,
            "evolution_time": 1.0,
        }

    m_sde = re.fullmatch(r"sde_basket_dim_(\d+)", s)
    if m_sde:
        d_sde = max(2, int(m_sde.group(1)))
        n_dim = max(8, d_sde * 16)
        q = max(3, int(math.ceil(math.log2(max(2, n_dim)))))
        return {
            "label": s,
            "analytical_parametric": True,
            "nonlinear_family": "stochastic_sde_mlmc",
            "default_problem_type": "stochastic_sde_mlmc_payoff",
            "sde_dimension_d": d_sde,
            "dimension_n": n_dim,
            "qubit_count_q": q,
            "max_sparsity": 4,
            "dissipation_alpha1": 1.2,
            "log_norm_mu2": -1.2,
            "spectral_norm_f1": 2.4,
            "spectral_norm_f2": 0.3,
            "norm_f0": 0.1,
            "norm_u0": 1.0,
            "reynolds_ratio_r": 0.33,
            "evolution_time": 1.0,
        }

    m_turb = re.fullmatch(r"turbulent_pdf_species_(\d+)", s)
    if m_turb:
        s_spec = max(2, int(m_turb.group(1)))
        n_dim = max(8, s_spec * 16)
        q = max(3, int(math.ceil(math.log2(max(2, n_dim)))))
        return {
            "label": s,
            "analytical_parametric": True,
            "nonlinear_family": "turbulent_reacting_pdf",
            "default_problem_type": "turbulent_reacting_flow_pdf",
            "num_species": s_spec,
            "dimension_n": n_dim,
            "qubit_count_q": q,
            "max_sparsity": 4,
            "dissipation_alpha1": 1.6,
            "log_norm_mu2": -1.6,
            "spectral_norm_f1": 3.2,
            "spectral_norm_f2": 0.4,
            "norm_f0": 0.0,
            "norm_u0": 1.0,
            "reynolds_ratio_r": 0.25,
            "evolution_time": 1.0,
        }

    return None


@dataclass(frozen=True)
class NonlinearDifferentialEquationsParams:
    """Problem specification for *Solving Nonlinear Differential Equations*."""

    instance: Any = "carleman_dissipative_quadratic_2"
    problem_type: NonlinearDifferentialProblemType | None = None
    linear_f1: Any = None
    quadratic_f2: Any = None
    driving_f0: Sequence[complex | float] | None = None
    initial_u0: Sequence[complex | float] | None = None
    probe_c: Sequence[complex | float] | None = None
    evolution_time: float | None = None
    observable: Any = None
    nlse_h0: Any = None
    nlse_coupling_g: float | None = None
    vlasov_wavevector_k: float | None = None
    vlasov_plasma_freq_wp: float | None = None
    vlasov_hermite_modes: int | None = None
    bs_volatility_sigma: float | None = None
    bs_risk_free_rate_r: float | None = None
    bs_grid_dx: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NonlinearDifferentialEquationsParams":
        raw_angle = data.get("evaluation_angle")
        if isinstance(raw_angle, str):
            eval_angle: float | sp.Basic | None = sp.sympify(raw_angle)
        elif isinstance(raw_angle, sp.Basic):
            eval_angle = raw_angle
        elif raw_angle is not None:
            eval_angle = float(raw_angle)
        else:
            eval_angle = None

        has_custom = any(
            data.get(k) is not None
            for k in (
                "linear_f1",
                "quadratic_f2",
                "nlse_h0",
                "vlasov_wavevector_k",
                "vlasov_plasma_freq_wp",
                "bs_volatility_sigma",
            )
        )
        inst_in = data.get("instance", None if has_custom else "carleman_dissipative_quadratic_2")

        return cls(
            instance=inst_in,
            problem_type=data.get("problem_type"),
            linear_f1=data.get("linear_f1"),
            quadratic_f2=data.get("quadratic_f2"),
            driving_f0=tuple(data["driving_f0"]) if data.get("driving_f0") is not None else None,
            initial_u0=tuple(data["initial_u0"]) if data.get("initial_u0") is not None else None,
            probe_c=tuple(data["probe_c"]) if data.get("probe_c") is not None else None,
            evolution_time=float(data["evolution_time"]) if data.get("evolution_time") is not None else None,
            observable=data.get("observable"),
            nlse_h0=data.get("nlse_h0"),
            nlse_coupling_g=float(data["nlse_coupling_g"]) if data.get("nlse_coupling_g") is not None else None,
            vlasov_wavevector_k=float(data["vlasov_wavevector_k"]) if data.get("vlasov_wavevector_k") is not None else None,
            vlasov_plasma_freq_wp=float(data["vlasov_plasma_freq_wp"]) if data.get("vlasov_plasma_freq_wp") is not None else None,
            vlasov_hermite_modes=int(data["vlasov_hermite_modes"]) if data.get("vlasov_hermite_modes") is not None else None,
            bs_volatility_sigma=float(data["bs_volatility_sigma"]) if data.get("bs_volatility_sigma") is not None else None,
            bs_risk_free_rate_r=float(data["bs_risk_free_rate_r"]) if data.get("bs_risk_free_rate_r") is not None else None,
            bs_grid_dx=float(data["bs_grid_dx"]) if data.get("bs_grid_dx") is not None else None,
            evaluation_angle=eval_angle,
            quadrature=str(data.get("quadrature", "real")).lower(),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "dqc1_probe")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class NonlinearDifferentialEquationsHyperparams:
    """Compiler & numerical hyperparameters for *Solving Nonlinear Differential Equations*."""

    method: NonlinearDifferentialSynthesisMethod = "auto"
    error_budget: float = 1e-5
    carleman_order: int = 3
    history_steps_m: int = 4
    idling_steps_p: int = 2
    taylor_order_k: int = 4
    lchs_quadrature_nodes: int = 160
    mean_field_copies: int = 3
    euler_tree_steps: int = 4
    qae_precision_bits: int = 4
    symbolic_parameters: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NonlinearDifferentialEquationsHyperparams":
        return cls(
            method=str(data.get("method", "auto")).lower(),  # type: ignore[arg-type]
            error_budget=max(1e-14, float(data.get("error_budget", 1e-5))),
            carleman_order=max(1, int(data.get("carleman_order", 3))),
            history_steps_m=max(1, int(data.get("history_steps_m", 4))),
            idling_steps_p=max(0, int(data.get("idling_steps_p", 2))),
            taylor_order_k=max(1, int(data.get("taylor_order_k", 4))),
            lchs_quadrature_nodes=max(16, int(data.get("lchs_quadrature_nodes", 160))),
            mean_field_copies=max(2, int(data.get("mean_field_copies", 3))),
            euler_tree_steps=max(1, int(data.get("euler_tree_steps", 4))),
            qae_precision_bits=max(2, int(data.get("qae_precision_bits", 4))),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
        )


def resolve_nonlinear_differential_specification(
    instance: Any = "carleman_dissipative_quadratic_2",
    *,
    problem_type: str | None = None,
    linear_f1: Any = None,
    quadratic_f2: Any = None,
    driving_f0: Sequence[complex | float] | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    nlse_h0: Any = None,
    nlse_coupling_g: float | None = None,
    vlasov_wavevector_k: float | None = None,
    vlasov_plasma_freq_wp: float | None = None,
    vlasov_hermite_modes: int | None = None,
    bs_volatility_sigma: float | None = None,
    bs_risk_free_rate_r: float | None = None,
    bs_grid_dx: float | None = None,
) -> dict[str, Any]:
    """Normalize a preset name, parametric family, or custom tensors into a canonical
    mathematical specification with certified Carleman / log-norm / BBGKY / Vlasov / Garman diagnostics.
    """
    base: dict[str, Any] = {}
    label = "custom_nonlinear_ode"

    if isinstance(instance, str):
        key = instance.strip().lower()
        if key in _NAMED_NONLINEAR_ODE_INSTANCES:
            base = dict(_NAMED_NONLINEAR_ODE_INSTANCES[key])
            label = str(base.get("canonical_name", key))
        else:
            param_spec = _parse_parametric_nonlinear_instance(key)
            if param_spec is not None:
                eff_pt_p = str(problem_type or param_spec["default_problem_type"]).lower()
                eff_t_p = float(evolution_time if evolution_time is not None else param_spec["evolution_time"])
                if eff_t_p < 0.0:
                    raise ValueError(f"evolution_time must be >= 0 (got {eff_t_p}).")
                out_p = dict(param_spec)
                out_p["problem_type"] = eff_pt_p
                out_p["evolution_time"] = eff_t_p
                out_p["linear_f1"] = None
                out_p["quadratic_f2"] = None
                return out_p
            raise ValueError(
                f"Unknown nonlinear differential equations preset '{instance}'. "
                f"Available presets: {sorted(_NAMED_NONLINEAR_ODE_INSTANCES.keys())} "
                "or parametric families `bernoulli_logistic_q<Q>`, `reaction_diffusion_3d_grid_<G>`, "
                "`vlasov_hermite_modes_<M>`, `nlse_bosonic_modes_<N>`, `sde_basket_dim_<D>`, `turbulent_pdf_species_<S>`."
            )
    elif isinstance(instance, dict):
        base = dict(instance)
        label = str(base.get("canonical_name", base.get("label", "dict_nonlinear_ode")))
    elif instance is not None and not isinstance(instance, (list, tuple, np.ndarray)):
        raise ValueError(f"Unsupported instance specification type: {type(instance)}")
    elif isinstance(instance, (list, tuple, np.ndarray)):
        linear_f1 = instance if linear_f1 is None else linear_f1

    fam = str(base.get("nonlinear_family", "dissipative_carleman"))
    if nlse_h0 is not None or nlse_coupling_g is not None:
        if "nonlinear_family" not in base:
            fam = "nonlinear_schrodinger"
    elif vlasov_wavevector_k is not None or vlasov_plasma_freq_wp is not None:
        if "nonlinear_family" not in base:
            fam = "vlasov_plasma"
    elif bs_volatility_sigma is not None or bs_risk_free_rate_r is not None:
        if "nonlinear_family" not in base:
            fam = "black_scholes_ite"

    default_pt_map = {
        "dissipative_carleman": "dissipative_quadratic_ode_state",
        "defective_log_norm": "dissipative_quadratic_ode_state",
        "bernoulli_exact": "dissipative_quadratic_ode_state",
        "supercritical_barrier": "dissipative_quadratic_ode_state",
        "reaction_diffusion": "reaction_diffusion_nonlinear_pde",
        "cole_hopf_burgers": "reaction_diffusion_nonlinear_pde",
        "nonlinear_schrodinger": "nonlinear_schrodinger_mean_field",
        "vlasov_plasma": "vlasov_poisson_plasma_pde",
        "stochastic_sde_mlmc": "stochastic_sde_mlmc_payoff",
        "turbulent_reacting_pdf": "turbulent_reacting_flow_pdf",
        "black_scholes_ite": "black_scholes_option_ite",
    }
    eff_pt = str(problem_type or base.get("default_problem_type", default_pt_map.get(fam, "dissipative_quadratic_ode_state"))).lower()
    eff_t = float(evolution_time if evolution_time is not None else base.get("evolution_time", 0.75))
    if eff_t < 0.0:
        raise ValueError(f"evolution_time must be >= 0 (got {eff_t}).")

    # Handle specialized families first (NLSE, Vlasov, SDE, Turbulent PDF, Black-Scholes)
    if fam == "nonlinear_schrodinger" or eff_pt == "nonlinear_schrodinger_mean_field":
        h0_raw = nlse_h0 if nlse_h0 is not None else base.get("nlse_h0", [[0.35, -0.65], [-0.65, -0.35]])
        h0_mat = np.asarray(h0_raw, dtype=np.complex128)
        n_dim = h0_mat.shape[0]
        q_sys = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
        g_nl = float(nlse_coupling_g if nlse_coupling_g is not None else base.get("nlse_coupling_g", 0.75))
        u0_raw = initial_u0 if initial_u0 is not None else base.get("initial_u0", [1.0] + [0.0] * (n_dim - 1))
        u0_vec = np.asarray(u0_raw, dtype=np.complex128)
        norm_u0 = float(np.linalg.norm(u0_vec))
        if norm_u0 <= 1e-15:
            raise ValueError("initial_u0 must be non-zero for Gross-Pitaevskii / NLSE simulation.")
        u0_vec = u0_vec / norm_u0
        c_raw = probe_c if probe_c is not None else base.get("probe_c", [1.0] + [0.0] * (n_dim - 1))
        c_vec = np.asarray(c_raw, dtype=np.complex128)
        obs_eff = observable if observable is not None else base.get("observable", {"Z" + "I" * (q_sys - 1): 1.0})
        return {
            "label": label,
            "analytical_parametric": False,
            "nonlinear_family": "nonlinear_schrodinger",
            "problem_type": eff_pt,
            "dimension_n": n_dim,
            "qubit_count_q": q_sys,
            "max_sparsity": int(max(1, np.max(np.sum(np.abs(h0_mat) > 1e-14, axis=1)))),
            "nlse_h0": h0_mat,
            "nlse_coupling_g": g_nl,
            "linear_f1": -1j * h0_mat,
            "quadratic_f2": np.zeros((n_dim, n_dim * n_dim), dtype=np.complex128),
            "driving_f0": np.zeros(n_dim, dtype=np.complex128),
            "initial_u0": u0_vec,
            "probe_c": c_vec,
            "evolution_time": eff_t,
            "observable": obs_eff,
            "dissipation_alpha1": 0.0,
            "log_norm_mu2": 0.0,
            "spectral_norm_f1": float(np.linalg.norm(h0_mat, ord=2)),
            "spectral_norm_f2": abs(g_nl),
            "norm_f0": 0.0,
            "norm_u0": 1.0,
            "reynolds_ratio_r": abs(g_nl) / max(0.1, float(np.linalg.norm(h0_mat, ord=2))),
            "is_dissipative_hurwitz": False,
            "is_diagonalizable": True,
            "eigenvector_condition_kappa_v": 1.0,
        }

    if fam == "vlasov_plasma" or eff_pt == "vlasov_poisson_plasma_pde":
        k_w = float(vlasov_wavevector_k if vlasov_wavevector_k is not None else base.get("vlasov_wavevector_k", 1.0))
        wp = float(vlasov_plasma_freq_wp if vlasov_plasma_freq_wp is not None else base.get("vlasov_plasma_freq_wp", 1.2))
        m_h = int(vlasov_hermite_modes if vlasov_hermite_modes is not None else base.get("vlasov_hermite_modes", 4))
        q_sys = max(1, int(math.ceil(math.log2(max(2, m_h)))))
        alpha_p = (wp / max(1e-12, k_w)) ** 2
        l_vl = np.zeros((m_h, m_h), dtype=np.complex128)
        for m in range(m_h - 1):
            c_m = k_w * math.sqrt((m + 1) / 2.0)
            l_vl[m, m + 1] = -1j * c_m
            l_vl[m + 1, m] = -1j * (c_m * (1.0 + alpha_p) if m == 0 else c_m)
        u0_raw = initial_u0 if initial_u0 is not None else base.get("initial_u0", [0.85, 0.35] + [0.0] * (m_h - 2))
        u0_vec = np.asarray(u0_raw, dtype=np.complex128)
        if float(np.linalg.norm(u0_vec)) <= 1e-15:
            raise ValueError("initial_u0 must be non-zero for Vlasov-Poisson simulation.")
        c_raw = probe_c if probe_c is not None else base.get("probe_c", [1.0] + [0.0] * (m_h - 1))
        obs_eff = observable if observable is not None else base.get("observable", {"Z" + "I" * (q_sys - 1): 1.0})
        return {
            "label": label,
            "analytical_parametric": False,
            "nonlinear_family": "vlasov_plasma",
            "problem_type": eff_pt,
            "dimension_n": m_h,
            "qubit_count_q": q_sys,
            "max_sparsity": 2,
            "vlasov_wavevector_k": k_w,
            "vlasov_plasma_freq_wp": wp,
            "vlasov_hermite_modes": m_h,
            "linear_f1": l_vl,
            "quadratic_f2": np.zeros((m_h, m_h * m_h), dtype=np.complex128),
            "driving_f0": np.zeros(m_h, dtype=np.complex128),
            "initial_u0": u0_vec,
            "probe_c": np.asarray(c_raw, dtype=np.complex128),
            "evolution_time": eff_t,
            "observable": obs_eff,
            "dissipation_alpha1": 0.0,
            "log_norm_mu2": float(np.max(np.linalg.eigvalsh(0.5 * (l_vl + l_vl.conj().T)))),
            "spectral_norm_f1": float(np.linalg.norm(l_vl, ord=2)),
            "spectral_norm_f2": 0.0,
            "norm_f0": 0.0,
            "norm_u0": float(np.linalg.norm(u0_vec)),
            "reynolds_ratio_r": 0.0,
            "is_dissipative_hurwitz": False,
            "is_diagonalizable": True,
            "eigenvector_condition_kappa_v": math.sqrt(1.0 + alpha_p),
        }

    if fam == "stochastic_sde_mlmc" or eff_pt == "stochastic_sde_mlmc_payoff":
        n_paths = int(base.get("sde_num_paths", 8))
        q_sys = max(1, int(math.ceil(math.log2(max(2, n_paths)))))
        return {
            "label": label,
            "analytical_parametric": False,
            "nonlinear_family": "stochastic_sde_mlmc",
            "problem_type": eff_pt,
            "dimension_n": n_paths,
            "qubit_count_q": q_sys,
            "max_sparsity": 2,
            "sde_initial_x0": float(base.get("sde_initial_x0", 0.65)),
            "sde_drift_kappa": float(base.get("sde_drift_kappa", 1.4)),
            "sde_mean_theta": float(base.get("sde_mean_theta", 0.55)),
            "sde_nonlinear_lambda": float(base.get("sde_nonlinear_lambda", 0.35)),
            "sde_volatility_sigma": float(base.get("sde_volatility_sigma", 0.28)),
            "sde_strike_k": float(base.get("sde_strike_k", 0.50)),
            "sde_num_paths": n_paths,
            "linear_f1": -1.4 * np.eye(n_paths, dtype=np.complex128),
            "quadratic_f2": np.zeros((n_paths, n_paths * n_paths), dtype=np.complex128),
            "driving_f0": np.zeros(n_paths, dtype=np.complex128),
            "initial_u0": np.ones(n_paths, dtype=np.complex128) / math.sqrt(n_paths),
            "probe_c": np.ones(n_paths, dtype=np.complex128) / math.sqrt(n_paths),
            "evolution_time": eff_t,
            "observable": observable if observable is not None else base.get("observable", {"Z": 1.0}),
            "dissipation_alpha1": 1.4,
            "log_norm_mu2": -1.4,
            "spectral_norm_f1": 1.4,
            "spectral_norm_f2": 0.35,
            "norm_f0": 0.0,
            "norm_u0": 1.0,
            "reynolds_ratio_r": 0.25,
            "is_dissipative_hurwitz": True,
            "is_diagonalizable": True,
            "eigenvector_condition_kappa_v": 1.0,
        }

    if fam == "turbulent_reacting_pdf" or eff_pt == "turbulent_reacting_flow_pdf":
        n_bins = int(base.get("pdf_num_bins", 8))
        q_sys = max(1, int(math.ceil(math.log2(max(2, n_bins)))))
        return {
            "label": label,
            "analytical_parametric": False,
            "nonlinear_family": "turbulent_reacting_pdf",
            "problem_type": eff_pt,
            "dimension_n": n_bins,
            "qubit_count_q": q_sys,
            "max_sparsity": 3,
            "mixing_freq_omega": float(base.get("mixing_freq_omega", 1.6)),
            "mixing_diffusivity_sigma": float(base.get("mixing_diffusivity_sigma", 0.22)),
            "arrhenius_preexp_a": float(base.get("arrhenius_preexp_a", 1.8)),
            "arrhenius_zel_beta": float(base.get("arrhenius_zel_beta", 2.4)),
            "pdf_num_bins": n_bins,
            "linear_f1": -1.6 * np.eye(n_bins, dtype=np.complex128),
            "quadratic_f2": np.zeros((n_bins, n_bins * n_bins), dtype=np.complex128),
            "driving_f0": np.zeros(n_bins, dtype=np.complex128),
            "initial_u0": np.ones(n_bins, dtype=np.complex128) / math.sqrt(n_bins),
            "probe_c": np.ones(n_bins, dtype=np.complex128) / math.sqrt(n_bins),
            "evolution_time": eff_t,
            "observable": observable if observable is not None else base.get("observable", {"Z": 1.0}),
            "dissipation_alpha1": 1.6,
            "log_norm_mu2": -1.6,
            "spectral_norm_f1": 1.6,
            "spectral_norm_f2": 0.4,
            "norm_f0": 0.0,
            "norm_u0": 1.0,
            "reynolds_ratio_r": 0.25,
            "is_dissipative_hurwitz": True,
            "is_diagonalizable": True,
            "eigenvector_condition_kappa_v": 1.0,
        }

    if fam == "black_scholes_ite" or eff_pt == "black_scholes_option_ite":
        sig_bs = float(bs_volatility_sigma if bs_volatility_sigma is not None else base.get("bs_volatility_sigma", 0.30))
        r_bs = float(bs_risk_free_rate_r if bs_risk_free_rate_r is not None else base.get("bs_risk_free_rate_r", 0.05))
        dx_bs = float(bs_grid_dx if bs_grid_dx is not None else base.get("bs_grid_dx", 0.25))
        n_bs = int(base.get("bs_num_nodes", len(initial_u0) if initial_u0 is not None else 4))
        q_sys = max(1, int(math.ceil(math.log2(max(2, n_bs)))))
        d0_bs = -(sig_bs * sig_bs) / (dx_bs * dx_bs) - r_bs
        ap_bs = 0.5 * (sig_bs * sig_bs) / (dx_bs * dx_bs) + (r_bs - 0.5 * sig_bs * sig_bs) / (2.0 * dx_bs)
        am_bs = 0.5 * (sig_bs * sig_bs) / (dx_bs * dx_bs) - (r_bs - 0.5 * sig_bs * sig_bs) / (2.0 * dx_bs)
        l_bs = np.diag([d0_bs] * n_bs) + np.diag([ap_bs] * (n_bs - 1), 1) + np.diag([am_bs] * (n_bs - 1), -1)
        u0_raw = initial_u0 if initial_u0 is not None else base.get("initial_u0", [0.25, 0.65, 0.80, 0.35][:n_bs])
        u0_vec = np.asarray(u0_raw, dtype=np.complex128)
        if float(np.linalg.norm(u0_vec)) <= 1e-15:
            raise ValueError("initial_u0 must be non-zero for Black-Scholes option pricing.")
        c_raw = probe_c if probe_c is not None else base.get("probe_c", np.ones(n_bs) / math.sqrt(n_bs))
        obs_eff = observable if observable is not None else base.get("observable", {"Z" + "I" * (q_sys - 1): 1.0})
        mu2_bs = float(np.max(np.linalg.eigvalsh(0.5 * (l_bs + l_bs.T))))
        return {
            "label": label,
            "analytical_parametric": False,
            "nonlinear_family": "black_scholes_ite",
            "problem_type": eff_pt,
            "dimension_n": n_bs,
            "qubit_count_q": q_sys,
            "max_sparsity": 3,
            "bs_volatility_sigma": sig_bs,
            "bs_risk_free_rate_r": r_bs,
            "bs_grid_dx": dx_bs,
            "bs_num_nodes": n_bs,
            "linear_f1": l_bs.astype(np.complex128),
            "quadratic_f2": np.zeros((n_bs, n_bs * n_bs), dtype=np.complex128),
            "driving_f0": np.zeros(n_bs, dtype=np.complex128),
            "initial_u0": u0_vec,
            "probe_c": np.asarray(c_raw, dtype=np.complex128),
            "evolution_time": eff_t,
            "observable": obs_eff,
            "dissipation_alpha1": max(0.0, -mu2_bs),
            "log_norm_mu2": mu2_bs,
            "spectral_norm_f1": float(np.linalg.norm(l_bs, ord=2)),
            "spectral_norm_f2": 0.0,
            "norm_f0": 0.0,
            "norm_u0": float(np.linalg.norm(u0_vec)),
            "reynolds_ratio_r": 0.0,
            "is_dissipative_hurwitz": True,
            "is_diagonalizable": True,
            "eigenvector_condition_kappa_v": float((max(ap_bs, am_bs) / max(1e-12, min(ap_bs, am_bs))) ** (0.5 * (n_bs - 1))),
        }

    # General quadratic ODE / Reaction-Diffusion PDE: du/dt = F_0 + F_1 u + F_2 (u \otimes u)
    f1_raw = linear_f1 if linear_f1 is not None else base.get("linear_f1")
    if f1_raw is None:
        raise ValueError("linear_f1 matrix must be provided for quadratic ODE / reaction-diffusion instances.")
    f1_mat = np.asarray(f1_raw, dtype=np.complex128)
    if f1_mat.ndim != 2 or f1_mat.shape[0] != f1_mat.shape[1] or f1_mat.shape[0] < 2:
        raise ValueError(f"linear_f1 must be a square N x N matrix with N >= 2 (got {f1_mat.shape}).")
    n_dim = f1_mat.shape[0]
    q_sys = max(1, int(math.ceil(math.log2(max(2, n_dim)))))

    f2_raw = quadratic_f2 if quadratic_f2 is not None else base.get("quadratic_f2")
    if f2_raw is None:
        f2_mat = np.zeros((n_dim, n_dim * n_dim), dtype=np.complex128)
    else:
        f2_mat = np.asarray(f2_raw, dtype=np.complex128)
        if f2_mat.shape != (n_dim, n_dim * n_dim):
            raise ValueError(f"quadratic_f2 must have shape ({n_dim}, {n_dim * n_dim}), got {f2_mat.shape}.")

    f0_raw = driving_f0 if driving_f0 is not None else base.get("driving_f0")
    f0_vec = np.zeros(n_dim, dtype=np.complex128) if f0_raw is None else np.asarray(f0_raw, dtype=np.complex128)
    if f0_vec.shape != (n_dim,):
        raise ValueError(f"driving_f0 must have length {n_dim}, got {f0_vec.shape}.")

    u0_raw = initial_u0 if initial_u0 is not None else base.get("initial_u0")
    u0_vec = np.ones(n_dim, dtype=np.complex128) * 0.4 if u0_raw is None else np.asarray(u0_raw, dtype=np.complex128)
    if u0_vec.shape != (n_dim,):
        raise ValueError(f"initial_u0 must have length {n_dim}, got {u0_vec.shape}.")
    if float(np.linalg.norm(u0_vec)) <= 1e-15 and float(np.linalg.norm(f0_vec)) <= 1e-15:
        raise ValueError("Both initial_u0 and driving_f0 cannot be identically zero.")

    c_raw = probe_c if probe_c is not None else base.get("probe_c")
    c_vec = np.ones(n_dim, dtype=np.complex128) / math.sqrt(n_dim) if c_raw is None else np.asarray(c_raw, dtype=np.complex128)

    eigs_f1, eigvecs_f1 = np.linalg.eig(f1_mat)
    spectral_abscissa = float(np.max(np.real(eigs_f1)))
    alpha1_spec = max(0.0, -spectral_abscissa)
    mu2_f1 = float(np.max(np.linalg.eigvalsh(0.5 * (f1_mat + f1_mat.conj().T))))
    alpha1_log = max(0.0, -mu2_f1)
    # Effective dissipation rate (Krovi [441] log-norm rate when negative, else spectral abscissa):
    alpha1_eff = alpha1_log if alpha1_log > 1e-12 else max(1e-12, alpha1_spec)

    sv_v = np.linalg.svd(eigvecs_f1, compute_uv=False)
    is_diag = bool(sv_v[-1] > 1e-9 * max(1.0, sv_v[0]))
    kappa_v = float(sv_v[0] / sv_v[-1]) if is_diag else float("inf")

    norm_f1 = float(np.linalg.norm(f1_mat, ord=2))
    norm_f2 = float(np.linalg.norm(f2_mat, ord=2))
    norm_f0 = float(np.linalg.norm(f0_vec))
    norm_u0 = float(np.linalg.norm(u0_vec))

    # Liu et al. [426] effective nonlinearity-to-dissipation ratio R (and Krovi [441] log-norm ratio R_log):
    r_num = norm_f2 * norm_u0 + (norm_f0 / max(1e-12, norm_u0))
    reynolds_r = float(r_num / alpha1_spec) if alpha1_spec > 1e-12 else float("inf")
    reynolds_r_log = float(r_num / alpha1_log) if alpha1_log > 1e-12 else float("inf")

    spar_f1 = int(max(1, np.max(np.sum(np.abs(f1_mat) > 1e-14, axis=1))))
    spar_f2 = int(max(0, np.max(np.sum(np.abs(f2_mat) > 1e-14, axis=1))))
    obs_eff = observable if observable is not None else base.get("observable", {"Z" + "I" * (q_sys - 1): 1.0})

    out: dict[str, Any] = {
        "label": label,
        "analytical_parametric": False,
        "nonlinear_family": fam,
        "problem_type": eff_pt,
        "dimension_n": n_dim,
        "qubit_count_q": q_sys,
        "max_sparsity": max(spar_f1, spar_f2),
        "linear_f1": f1_mat,
        "quadratic_f2": f2_mat,
        "driving_f0": f0_vec,
        "initial_u0": u0_vec,
        "probe_c": c_vec,
        "evolution_time": eff_t,
        "observable": obs_eff,
        "spectral_abscissa_f1": spectral_abscissa,
        "dissipation_alpha1": alpha1_eff,
        "log_norm_mu2": mu2_f1,
        "spectral_norm_f1": norm_f1,
        "spectral_norm_f2": norm_f2,
        "norm_f0": norm_f0,
        "norm_u0": norm_u0,
        "reynolds_ratio_r": reynolds_r,
        "krovi_log_norm_ratio_r": reynolds_r_log,
        "is_dissipative_hurwitz": bool(spectral_abscissa < -1e-12),
        "is_diagonalizable": is_diag,
        "eigenvector_condition_kappa_v": kappa_v,
    }
    for extra_k in ("bernoulli_gammas", "bernoulli_betas", "viscosity_nu", "cole_hopf_amplitude", "diffusion_coeff_d"):
        if extra_k in base:
            out[extra_k] = base[extra_k]
    return out


def estimate_nonlinear_differential_complexity_profile(
    resolved: dict[str, Any],
    *,
    error_budget: float = 1e-5,
) -> dict[str, Any]:
    """Compare asymptotic & concrete complexities across Leyton–Osborne `[411]`, Liu et al.
    Carleman `[426]`, Krovi log-norm Carleman `[441]`, Liu et al. reaction-diffusion `[434]`,
    Lloyd et al. NLSE mean-field `[427]`, Engel et al. Vlasov `[417]`, SDE MLMC QAE `[443, 447, 448, 450]`,
    Xu et al. turbulent PDF QAE `[444, 445]`, and Black–Scholes ITE `[449]`.
    """
    eps = max(1e-14, float(error_budget))
    n_dim = int(resolved["dimension_n"])
    q_n = int(resolved["qubit_count_q"])
    t_ev = max(1e-6, float(resolved["evolution_time"]))
    fam = str(resolved["nonlinear_family"])
    pt = str(resolved["problem_type"])
    r_val = float(resolved.get("krovi_log_norm_ratio_r", resolved.get("reynolds_ratio_r", 0.3)))
    if not math.isfinite(r_val):
        r_val = float(resolved.get("reynolds_ratio_r", 1.5))

    carleman_convergent = bool(r_val < 1.0 - 1e-9)
    if carleman_convergent and r_val > 1e-12:
        n_c_req = max(2, int(math.ceil(math.log(max(2.0, 1.0 / eps)) / max(1e-4, math.log(1.0 / r_val)))))
    elif r_val <= 1e-12:
        n_c_req = 1
    else:
        n_c_req = max(6, int(math.ceil(math.log2(max(4.0, 1.0 / eps)))))

    # Carleman state qubits ~ n_C * ceil(log2 N) + ceil(log2 n_C)
    carleman_qubits = n_c_req * q_n + max(1, int(math.ceil(math.log2(max(2, n_c_req)))))
    s_spar = max(1, int(resolved.get("max_sparsity", 4)))
    norm_f1 = max(0.5, float(resolved.get("spectral_norm_f1", 2.0)))

    # Leyton & Osborne [411]: exponential in T copies (2^{m_steps})
    lo_steps = max(2, min(40, int(math.ceil(max(1.0, norm_f1 * t_ev) / math.sqrt(max(1e-4, eps))))))
    leyton_osborne_log2_copies = float(lo_steps)
    leyton_osborne_queries = float(2.0 ** min(50.0, leyton_osborne_log2_copies))

    # Liu et al. [426] Carleman + Euler QLSA: O(T^2 * n_C * s * ||F|| / eps)
    liu_carleman_queries = int(
        min(10**12, math.ceil((t_ev ** 2) * (norm_f1 ** 2) * n_c_req * s_spar / max(1e-6, eps)))
    )
    # Krovi [441] log-norm Carleman + truncated Taylor QLSA: polylog(1/eps)!
    log_inv_eps = max(1.0, math.log2(2.0 / eps))
    krovi_taylor_queries = int(
        math.ceil(max(1.0, t_ev * norm_f1) * n_c_req * s_spar * (log_inv_eps ** 2))
    )
    # Lloyd et al. [427] NLSE BBGKY mean-field: m_copies ~ O(T * |g_nl| / eps), runtime O(T^2 / eps)
    lloyd_copies = max(2, min(10_000_000, int(math.ceil(max(1.0, t_ev) / max(1e-5, eps)))))
    lloyd_nlse_queries = int(min(10**12, math.ceil((t_ev ** 2) * norm_f1 / max(1e-6, eps))))

    # Monte Carlo / MLMC SDE [443, 448] & Turbulent PDF [444, 445]: O(eps^{-2}) classical -> O(eps^{-1}) QAE!
    classical_mc_samples = float((1.0 / eps) ** 2)
    quantum_qae_queries = int(min(10**12, math.ceil((1.0 / eps) * max(1.0, log_inv_eps))))

    in_qae_quadratic_regime = pt in ("stochastic_sde_mlmc_payoff", "turbulent_reacting_flow_pdf") or fam in (
        "stochastic_sde_mlmc",
        "turbulent_reacting_pdf",
    )
    in_superpoly_regime = bool(
        (not in_qae_quadratic_regime)
        and (carleman_convergent or fam in ("nonlinear_schrodinger", "vlasov_plasma", "black_scholes_ite"))
        and n_dim >= 16
    )

    return {
        "dimension_n": n_dim,
        "system_qubits_q": q_n,
        "effective_reynolds_ratio_r": r_val,
        "carleman_r_lt_1_convergent": carleman_convergent,
        "unitarity_norm_blowup_warning": bool(not carleman_convergent and fam == "supercritical_barrier"),
        "recommended_carleman_order_nc": n_c_req,
        "carleman_workspace_qubits": carleman_qubits,
        "leyton_osborne_log2_copies_est": leyton_osborne_log2_copies,
        "leyton_osborne_queries_est": leyton_osborne_queries,
        "liu_carleman_euler_queries_est": liu_carleman_queries,
        "krovi_carleman_taylor_queries_est": krovi_taylor_queries,
        "lloyd_mean_field_copies_est": lloyd_copies,
        "lloyd_nlse_queries_est": lloyd_nlse_queries,
        "classical_monte_carlo_samples_est": classical_mc_samples,
        "quantum_qae_mlmc_queries_est": quantum_qae_queries,
        "classical_ode_ops_est": float(n_dim) * max(1.0, norm_f1 * t_ev * log_inv_eps),
        "in_qae_quadratic_speedup_regime": in_qae_quadratic_regime,
        "in_superpolynomial_quantum_speedup_regime": in_superpoly_regime,
    }


def analyze_nonlinear_differential_equations(
    instance: Any = "carleman_dissipative_quadratic_2",
    *,
    problem_type: str | None = None,
    linear_f1: Any = None,
    quadratic_f2: Any = None,
    driving_f0: Sequence[complex | float] | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    nlse_h0: Any = None,
    nlse_coupling_g: float | None = None,
    vlasov_wavevector_k: float | None = None,
    vlasov_plasma_freq_wp: float | None = None,
    vlasov_hermite_modes: int | None = None,
    bs_volatility_sigma: float | None = None,
    bs_risk_free_rate_r: float | None = None,
    bs_grid_dx: float | None = None,
    error_budget: float = 1e-5,
) -> dict[str, Any]:
    """Run TQG's Carleman / log-norm / BBGKY / Vlasov / SDE-MLMC / Turbulent-PDF / Garman-ITE
    analyzer for *Solving Nonlinear Differential Equations*.
    """
    from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.common import (
        evaluate_nonlinear_ode_exact,
        evaluate_parametric_nonlinear_ode_exact,
    )

    spec = resolve_nonlinear_differential_specification(
        instance,
        problem_type=problem_type,
        linear_f1=linear_f1,
        quadratic_f2=quadratic_f2,
        driving_f0=driving_f0,
        initial_u0=initial_u0,
        probe_c=probe_c,
        evolution_time=evolution_time,
        observable=observable,
        nlse_h0=nlse_h0,
        nlse_coupling_g=nlse_coupling_g,
        vlasov_wavevector_k=vlasov_wavevector_k,
        vlasov_plasma_freq_wp=vlasov_plasma_freq_wp,
        vlasov_hermite_modes=vlasov_hermite_modes,
        bs_volatility_sigma=bs_volatility_sigma,
        bs_risk_free_rate_r=bs_risk_free_rate_r,
        bs_grid_dx=bs_grid_dx,
    )
    comp = estimate_nonlinear_differential_complexity_profile(spec, error_budget=error_budget)
    if spec.get("analytical_parametric"):
        exact_info = evaluate_parametric_nonlinear_ode_exact(spec)
    else:
        exact_info = evaluate_nonlinear_ode_exact(spec)

    return {
        "algorithm_slug": ALGO_SLUG,
        "instance_label": spec["label"],
        "nonlinear_family": spec["nonlinear_family"],
        "problem_type": spec["problem_type"],
        "analytical_parametric": bool(spec.get("analytical_parametric", False)),
        "dimension_n": spec["dimension_n"],
        "qubit_count_q": spec["qubit_count_q"],
        "max_sparsity": spec["max_sparsity"],
        "evolution_time": spec["evolution_time"],
        "dissipation_alpha1": float(spec.get("dissipation_alpha1", 0.0)),
        "log_norm_mu2": float(spec.get("log_norm_mu2", 0.0)),
        "reynolds_ratio_r": float(spec.get("reynolds_ratio_r", 0.0)),
        "krovi_log_norm_ratio_r": float(spec.get("krovi_log_norm_ratio_r", spec.get("reynolds_ratio_r", 0.0))),
        "is_dissipative_hurwitz": bool(spec.get("is_dissipative_hurwitz", False)),
        "is_diagonalizable": bool(spec.get("is_diagonalizable", True)),
        **exact_info,
        "complexity": comp,
    }
