"""Typed problem parameters, hyperparameters, canonical ODE/PDE/oscillator presets,
superpolynomial complexity profiles, and scalable spectral/stability analyzer for
*Solving Linear Differential Equations* (`solving_linear_differential_equations` /
`linear_differential_equations`).

Synthesizes all linear-multistep history-state, truncated-Taylor, quantum eigenvalue processing
(LCHS), coupled classical harmonic oscillator, hyperbolic wave, spectral/Chebyshev, preconditioned
finite-element, compressed free-fermion/bosonic/shadow, time-marching, and $\\mathsf{DQC1}$
paradigms in the Quantum Algorithm Zoo entry *Solving Linear Differential Equations* and its
19 foundational references:
1. **Berry Multi-Step Finite-Difference History-State QLSA** reducing
   $\\frac{d}{dt}\\mathbf{x}(t) = A(t)\\mathbf{x}(t) + \\mathbf{b}(t)$ to an $(m + p + 1)N \\times (m + p + 1)N$
   linear system with $p$ final-time amplitude-boosting idling steps solved via QLSA in
   $\\mathcal{O}(T^2 \\,\\mathrm{poly}(1/\\epsilon)\\,\\mathrm{polylog}\\,N)$ time vs. classical $\\mathcal{O}(T\\,\\mathrm{poly}\\,N)$
   [Berry, *J. Phys. A* 47, 105301 (2014), `arXiv:1010.2745` `[Zoo #156]`; Harrow, Hassidim & Lloyd,
   *PRL* 103, 150502 (2009) `[Zoo #104]`].
2. **Berry–Childs–Ostrander–Wang Exponentially Accurate Truncated Taylor-Series QLSA**
   improving precision scaling to $\\mathrm{polylog}(1/\\epsilon)$ via degree-$k$ Taylor sub-step
   history encoding $C_{m,k,p}\\mathbf{y} = \\mathbf{c}$, together with **Low & Su Quantum Eigenvalue
   Processing (QEP)** and Cauchy–Fourier Linear Combination of Hamiltonian Simulations (**LCHS**)
   for non-normal dissipative generators $A = -L + i H$ without history states
   [Berry, Childs, Ostrander & Wang, *Commun. Math. Phys.* 356, 1057–1081 (2017), `arXiv:1701.03684` `[Zoo #410]`;
   Low & Su, *SIAM J. Comput.* 55(1):135–215 (2026), `arXiv:2401.06240` `[Zoo #459]`].
3. **Babbush–Berry–Kothari–Somma–Wiebe Coupled Classical Harmonic Oscillators (`BQP`-Complete
   Exponential Speedup)** mapping $M\\ddot{\\mathbf{q}}(t) + F\\mathbf{q}(t) = \\mathbf{0}$ onto exact
   energy-conserving unitary incidence-matrix Schrödinger evolution
   $H_{\\mathrm{osc}} = -\\bigl(\\begin{smallmatrix}0 & B \\\\ B^\\dagger & 0\\end{smallmatrix}\\bigr)$, and
   **Costa–Jordan–Ostrander Time-Dependent Wave Equation** achieving exponential-in-$d$ speedup
   via Dirac-incidence simulation `[Zoo #245]`
   [Babbush et al., *PRX* 13, 041041 (2024), `arXiv:2303.13012` `[Zoo #440]`;
   Costa, Jordan & Ostrander, *PRA* 99, 012323 (2019), `arXiv:1711.05394` `[Zoo #369]`;
   Berry, Childs & Kothari, *FOCS 2015* `[Zoo #245]`].
4. **Childs–Liu–Ostrander Quantum Spectral/Chebyshev PDEs, Clader & Montanaro–Pallister
   Preconditioned Finite-Element Elliptic/Helmholtz Solvers, Compressed Free-Fermion / Gaussian
   Bosonic / Shadow Dynamical Systems, Continuous-Variable PDEs, Concrete QRE & Heat-Equation Bounds**
   [Clader, Jacobs & Sprouse `[Zoo #249]`; Montanaro & Pallister `[Zoo #296]`; Cao et al. `[Zoo #412]`;
   Wang et al. `[Zoo #413]`; Scherer et al. `[Zoo #414]`; Arrazola et al. `[Zoo #415]`;
   Childs & Liu `[Zoo #416]`; Childs, Liu & Ostrander `[Zoo #442]`; Linden, Montanaro & Shao `[Zoo #446]`;
   Somma et al. `[Zoo #512]`; Stroeks et al. `[Zoo #513]`; Barthe et al. `[Zoo #514]`].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "solving_linear_differential_equations"

LinearDifferentialProblemType = Literal[
    "inhomogeneous_ode_state_expectation",
    "solution_bilinear_overlap",
    "coupled_harmonic_oscillators",
    "hyperbolic_wave_equation",
    "elliptic_helmholtz_fem",
    "compressed_gaussian_shadow_dynamics",
    "dqc1_propagator_trace",
    "spectral_propagator_witness",
]

LinearDifferentialSynthesisMethod = Literal[
    "auto",
    "berry_multistep_history_qlsa",
    "bcow_taylor_series_qlsa",
    "low_su_eigenvalue_processing",
    "babbush_coupled_oscillators",
    "costa_wave_equation_hamiltonian",
    "childs_liu_spectral_chebyshev",
    "time_marching_block_encoding",
    "fem_preconditioned_elliptic_qlsa",
    "compressed_gaussian_shadow_ode",
    "dqc1_propagator_trace",
    "semiclassical_ode_interferometer",
]


def _build_walsh_reaction_diffusion_matrix(gamma_decay: float, nu_weights: Sequence[float]) -> np.ndarray:
    """Construct exact $2^q \\times 2^q$ generator $A = -\\gamma I - \\sum_{b=0}^{q-1} \\nu_b (I - X_b)$
    where $b = 0$ acts on LSB ($2^0$) and $b = q-1$ acts on MSB ($2^{q-1}$), diagonalized by $H^{\\otimes q}$!
    """
    q = len(nu_weights)
    n = 1 << q
    mat = -float(gamma_decay) * np.eye(n, dtype=np.complex128)
    for b, nu_b in enumerate(nu_weights):
        nu_f = float(nu_b)
        for u in range(n):
            v = u ^ (1 << b)
            mat[u, u] -= nu_f
            mat[u, v] += nu_f
    return mat


_NAMED_LINEAR_ODE_INSTANCES: dict[str, dict[str, Any]] = {
    "inhomogeneous_damped_spiral_4": {
        "canonical_name": "inhomogeneous_damped_spiral_nonnormal_4",
        "ode_family": "dissipative_nonnormal",
        "default_problem_type": "inhomogeneous_ode_state_expectation",
        # Non-normal Hurwitz-stable generator A = -L + i H_skew with [L, H_skew] != 0
        "generator_a": [
            [-0.9, 0.7, 0.0, 0.2],
            [-0.7, -0.6, 0.4, 0.0],
            [0.0, -0.4, -1.1, 0.5],
            [-0.2, 0.0, -0.5, -0.8],
        ],
        "initial_x0": [1.0, 0.5, -0.25, 0.5],
        "forcing_b": [0.4, -0.2, 0.3, -0.1],
        "probe_c": [0.6, 0.4, -0.5, 0.3],
        "evolution_time": 0.8,
        "observable": {"ZI": 1.0},
    },
    "singular_nilpotent_driven_4": {
        "canonical_name": "singular_nilpotent_jordan_driven_4",
        "ode_family": "singular_defective",
        "default_problem_type": "inhomogeneous_ode_state_expectation",
        # det(A) == 0 (exact zero eigenvalue + defective shear), testing Duhamel phi_1(A T) without A^{-1}!
        "generator_a": [
            [0.0, 0.6, 0.0, 0.0],
            [0.0, -0.8, 0.3, 0.0],
            [0.0, -0.3, -0.7, 0.4],
            [0.0, 0.0, -0.4, -1.0],
        ],
        "initial_x0": [0.5, 0.8, -0.3, 0.2],
        "forcing_b": [0.5, -0.25, 0.2, 0.15],
        "probe_c": [0.8, -0.2, 0.4, 0.1],
        "evolution_time": 0.75,
        "observable": {"ZI": 1.0},
    },
    "babbush_expander_oscillators_4": {
        "canonical_name": "babbush_coupled_harmonic_oscillators_4m_4s",
        "ode_family": "coupled_oscillators",
        "default_problem_type": "coupled_harmonic_oscillators",
        # 4 classical masses + 4 springs (1 wall + 3 inter-mass) -> N + M_springs = 8 = 2^3 (exact 3-qubit state!)
        "oscillator_masses": [1.0, 2.0, 1.5, 1.2],
        "oscillator_wall_springs": [1.2, 0.0, 0.0, 0.0],
        "oscillator_couplings": [
            (0, 1, 0.9),
            (1, 2, 1.4),
            (2, 3, 1.1),
        ],
        "initial_displacements": [0.5, -0.2, 0.1, -0.15],
        "initial_velocities": [0.2, 0.3, -0.25, 0.1],
        "evolution_time": 0.9,
        "observable": {"ZII": 1.0},  # <Z_0> = (E_kin(T) - E_pot(T)) / E_total!
    },
    "costa_wave_1d_dirichlet_4": {
        "canonical_name": "costa_jordan_ostrander_wave_1d_4",
        "ode_family": "hyperbolic_wave",
        "default_problem_type": "hyperbolic_wave_equation",
        # 4 interior wave nodes + 4 finite-difference gradient links -> 8 = 2^3 exact Dirac-wave state!
        "wave_speed": 1.2,
        "spatial_dimension_d": 1,
        "oscillator_masses": [1.0, 1.0, 1.0, 1.0],
        "oscillator_wall_springs": [1.0, 0.0, 0.0, 0.0],
        "oscillator_couplings": [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
        ],
        "initial_displacements": [0.4, 0.6, 0.3, 0.1],
        "initial_velocities": [0.1, -0.2, 0.15, -0.05],
        "evolution_time": 0.7,
        "observable": {"ZII": 1.0},
    },
    "walsh_reaction_diffusion_8": {
        "canonical_name": "walsh_z2_reaction_diffusion_8",
        "ode_family": "walsh_spectral",
        "default_problem_type": "inhomogeneous_ode_state_expectation",
        "walsh_gamma_decay": 0.3,
        "walsh_diffusion_weights": [0.2, 0.4, 0.6],
        "generator_a": _build_walsh_reaction_diffusion_matrix(0.3, [0.2, 0.4, 0.6]).tolist(),
        "initial_x0": [1.0, 0.2, -0.3, 0.4, -0.1, 0.5, 0.2, -0.2],
        "forcing_b": [0.3, -0.1, 0.2, 0.0, -0.2, 0.1, 0.15, -0.05],
        "probe_c": [0.5, 0.3, -0.2, 0.4, 0.1, -0.3, 0.2, 0.1],
        "evolution_time": 0.65,
        "observable": {"ZII": 1.0},
    },
    "periodic_advection_diffusion_4": {
        "canonical_name": "childs_liu_periodic_advection_diffusion_4",
        "ode_family": "fourier_spectral",
        "default_problem_type": "inhomogeneous_ode_state_expectation",
        # Circulant spectral advection-diffusion generator on 4 periodic grid nodes: nu*D2 - v*D1 - gamma*I
        "circulant_first_row": [-0.8, -0.15, 0.1, 0.55],
        "initial_x0": [0.9, -0.3, 0.2, 0.4],
        "forcing_b": [0.2, 0.1, -0.15, 0.05],
        "probe_c": [0.7, -0.2, 0.3, 0.4],
        "evolution_time": 0.8,
        "observable": {"ZI": 1.0},
    },
    "helmholtz_fem_1d_4": {
        "canonical_name": "clader_montanaro_helmholtz_fem_4",
        "ode_family": "elliptic_fem",
        "default_problem_type": "elliptic_helmholtz_fem",
        # Strongly graded 1D FEM stiffness - helmholtz_k^2 * mass matrix -> ill-conditioned before Jacobi/SPAI preconditioning!
        "generator_a": [
            [-2.2, 1.0, 0.0, 0.0],
            [1.0, -10.5, 8.0, 0.0],
            [0.0, 8.0, -35.0, 25.0],
            [0.0, 0.0, 25.0, -86.0],
        ],
        "initial_x0": [0.0, 0.0, 0.0, 0.0],
        "forcing_b": [1.0, 0.5, -0.5, 1.0],
        "probe_c": [0.6, 0.5, -0.3, 0.4],
        "helmholtz_wavenumber": 0.4,
        "evolution_time": 1.0,
        "observable": {"ZI": 1.0},
    },
    "heat_equation_dirichlet_4": {
        "canonical_name": "linden_montanaro_shao_heat_dirichlet_4",
        "ode_family": "parabolic_heat",
        "default_problem_type": "dqc1_propagator_trace",
        "spatial_dimension_d": 1,
        # nu * Laplacian_1D with nu = 0.35
        "generator_a": [
            [-0.70, 0.35, 0.00, 0.00],
            [0.35, -0.70, 0.35, 0.00],
            [0.00, 0.35, -0.70, 0.35],
            [0.00, 0.00, 0.35, -0.70],
        ],
        "initial_x0": [0.8, 0.4, 0.2, 0.1],
        "forcing_b": [0.0, 0.0, 0.0, 0.0],
        "probe_c": [0.5, 0.5, 0.5, 0.5],
        "evolution_time": 0.6,
        "observable": {"ZI": 1.0},
    },
    "free_fermion_kitaev_bdg_4": {
        "canonical_name": "stroeks_somma_kitaev_majorana_bdg_4",
        "ode_family": "gaussian_shadow_compressed",
        "default_problem_type": "compressed_gaussian_shadow_dynamics",
        "many_body_modes_m": 2,
        # Antisymmetric real Majorana generator A = -i * (4 H_BdG) in Majorana basis (real skew-symmetric = orthogonal evolution!)
        "generator_a": [
            [0.0, 0.9, 0.0, -0.4],
            [-0.9, 0.0, 0.7, 0.0],
            [0.0, -0.7, 0.0, 1.1],
            [0.4, 0.0, -1.1, 0.0],
        ],
        "initial_x0": [0.8, 0.0, 0.6, 0.0],
        "forcing_b": [0.0, 0.0, 0.0, 0.0],
        "probe_c": [0.6, 0.5, 0.4, -0.3],
        "evolution_time": 0.85,
        "observable": {"ZI": 1.0},
    },
}


def _parse_parametric_ode_instance(name: str) -> dict[str, Any] | None:
    """Resolve high-scale analytical ODE/PDE/oscillator families (`walsh_reaction_diffusion_q50`,
    `expander_oscillators_q40`, `wave_pde_3d_grid_100`, `heat_pde_3d_grid_64`, `fem_elliptic_q30`,
    `free_fermion_modes_1024`) in $\\mathcal{O}(\\log N)$ time without allocating dense $N \\times N$ matrices.
    """
    s = name.strip().lower()

    m_wrd = re.fullmatch(r"walsh_reaction_diffusion_q(\d+)", s)
    if m_wrd:
        q_dim = max(1, int(m_wrd.group(1)))
        n_dim = 1 << q_dim
        gamma_d = 0.25
        nu_w = [0.15 + 0.05 * ((j % 5) + 1) for j in range(q_dim)]
        lam_max_norm = gamma_d + 2.0 * sum(nu_w)
        out: dict[str, Any] = {
            "canonical_name": f"parametric_walsh_reaction_diffusion_q{q_dim}",
            "ode_family": "walsh_spectral",
            "default_problem_type": "inhomogeneous_ode_state_expectation",
            "dimension_n": n_dim,
            "max_sparsity": q_dim + 1,
            "spectral_norm_a": lam_max_norm,
            "log_norm_mu2": -gamma_d,
            "spectral_abscissa": -gamma_d,
            "eigenvector_condition_kappa_v": 1.0,
            "solution_growth_ratio_g": math.exp(gamma_d * 0.8),
            "walsh_gamma_decay": gamma_d,
            "walsh_diffusion_weights": nu_w,
            "evolution_time": 0.8,
        }
        if q_dim <= 6:
            out["generator_a"] = _build_walsh_reaction_diffusion_matrix(gamma_d, nu_w).tolist()
        return out

    m_osc = re.fullmatch(r"expander_oscillators_q(\d+)", s)
    if m_osc:
        q_dim = max(2, int(m_osc.group(1)))
        n_masses = 1 << q_dim
        deg_d = 4
        k_max = 2.0
        m_min = 1.0
        omega_max = math.sqrt(2.0 * deg_d * k_max / m_min)
        return {
            "canonical_name": f"parametric_babbush_expander_oscillators_q{q_dim}",
            "ode_family": "coupled_oscillators",
            "default_problem_type": "coupled_harmonic_oscillators",
            "dimension_n": n_masses,
            "num_springs_m": (deg_d * n_masses) // 2 + n_masses,
            "max_sparsity": deg_d,
            "max_spring_constant": k_max,
            "min_mass": m_min,
            "spectral_norm_a": omega_max,
            "log_norm_mu2": 0.0,
            "spectral_abscissa": 0.0,
            "eigenvector_condition_kappa_v": 1.0,
            "solution_growth_ratio_g": 1.0,
            "evolution_time": 10.0,
        }

    m_wave = re.fullmatch(r"wave_pde_(\d+)d_grid_(\d+)", s)
    if m_wave:
        dim_d = max(1, int(m_wave.group(1)))
        grid_m = max(2, int(m_wave.group(2)))
        n_dim = int(grid_m ** dim_d)
        h_mesh = 1.0 / float(grid_m)
        c_spd = 1.0
        omega_w = 2.0 * c_spd * math.sqrt(dim_d) / h_mesh
        return {
            "canonical_name": f"parametric_costa_wave_{dim_d}d_grid{grid_m}",
            "ode_family": "hyperbolic_wave",
            "default_problem_type": "hyperbolic_wave_equation",
            "spatial_dimension_d": dim_d,
            "grid_points_per_axis": grid_m,
            "mesh_spacing_h": h_mesh,
            "wave_speed": c_spd,
            "dimension_n": n_dim,
            "num_springs_m": dim_d * n_dim,
            "max_sparsity": 2 * dim_d + 1,
            "spectral_norm_a": omega_w,
            "log_norm_mu2": 0.0,
            "spectral_abscissa": 0.0,
            "eigenvector_condition_kappa_v": 1.0,
            "solution_growth_ratio_g": 1.0,
            "evolution_time": 1.5,
        }

    m_heat = re.fullmatch(r"heat_pde_(\d+)d_grid_(\d+)", s)
    if m_heat:
        dim_d = max(1, int(m_heat.group(1)))
        grid_m = max(2, int(m_heat.group(2)))
        n_dim = int(grid_m ** dim_d)
        h_mesh = 1.0 / float(grid_m)
        nu_diff = 0.1
        lam_min_heat = nu_diff * dim_d * (math.pi ** 2)
        lam_max_heat = 4.0 * nu_diff * dim_d / (h_mesh ** 2)
        return {
            "canonical_name": f"parametric_linden_heat_{dim_d}d_grid{grid_m}",
            "ode_family": "parabolic_heat",
            "default_problem_type": "dqc1_propagator_trace",
            "spatial_dimension_d": dim_d,
            "grid_points_per_axis": grid_m,
            "mesh_spacing_h": h_mesh,
            "dimension_n": n_dim,
            "max_sparsity": 2 * dim_d + 1,
            "spectral_norm_a": lam_max_heat,
            "log_norm_mu2": -lam_min_heat,
            "spectral_abscissa": -lam_min_heat,
            "eigenvector_condition_kappa_v": 1.0,
            "solution_growth_ratio_g": math.exp(lam_min_heat * 0.5),
            "evolution_time": 0.5,
        }

    m_fem = re.fullmatch(r"fem_elliptic_q(\d+)", s)
    if m_fem:
        q_dim = max(2, int(m_fem.group(1)))
        n_dim = 1 << q_dim
        kappa_precond = max(4.0, 2.0 * q_dim)
        return {
            "canonical_name": f"parametric_fem_elliptic_q{q_dim}",
            "ode_family": "elliptic_fem",
            "default_problem_type": "elliptic_helmholtz_fem",
            "dimension_n": n_dim,
            "max_sparsity": 7,
            "spectral_norm_a": float(kappa_precond),
            "fem_condition_number": float(kappa_precond * q_dim),
            "preconditioned_condition_number": float(kappa_precond),
            "log_norm_mu2": -1.0,
            "spectral_abscissa": -1.0,
            "eigenvector_condition_kappa_v": 1.0,
            "solution_growth_ratio_g": 1.0,
            "evolution_time": 1.0,
        }

    m_ff = re.fullmatch(r"free_fermion_modes_(\d+)", s)
    if m_ff:
        m_modes = max(2, int(m_ff.group(1)))
        return {
            "canonical_name": f"parametric_free_fermion_bdg_{m_modes}modes",
            "ode_family": "gaussian_shadow_compressed",
            "default_problem_type": "compressed_gaussian_shadow_dynamics",
            "many_body_modes_m": m_modes,
            "fock_space_log2_dim": m_modes,
            "dimension_n": 2 * m_modes,
            "max_sparsity": 4,
            "spectral_norm_a": 4.0,
            "log_norm_mu2": 0.0,
            "spectral_abscissa": 0.0,
            "eigenvector_condition_kappa_v": 1.0,
            "solution_growth_ratio_g": 1.0,
            "evolution_time": 2.0,
        }

    return None


@dataclass(frozen=True)
class LinearDifferentialEquationsParams:
    """Problem specification for *Solving Linear Differential Equations* (`solving_linear_differential_equations`)."""

    instance: Any = "inhomogeneous_damped_spiral_4"
    problem_type: LinearDifferentialProblemType | None = None
    generator_a: Any = None
    initial_x0: list[complex] | None = None
    forcing_b: list[complex] | None = None
    probe_c: list[complex] | None = None
    evolution_time: float | None = None
    observable: Any = None
    oscillator_masses: list[float] | None = None
    oscillator_wall_springs: list[float] | None = None
    oscillator_couplings: list[tuple[int, int, float]] | None = None
    initial_displacements: list[float] | None = None
    initial_velocities: list[float] | None = None
    walsh_gamma_decay: float | None = None
    walsh_diffusion_weights: list[float] | None = None
    circulant_first_row: list[complex] | None = None
    wave_speed: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearDifferentialEquationsParams":
        raw_ang = data.get("evaluation_angle")
        parsed_ang: float | sp.Basic | None = None
        if raw_ang is not None:
            if isinstance(raw_ang, (int, float)):
                parsed_ang = float(raw_ang)
            elif isinstance(raw_ang, sp.Basic):
                parsed_ang = raw_ang
            elif isinstance(raw_ang, str):
                s_a = raw_ang.strip()
                try:
                    parsed_ang = float(s_a)
                except ValueError:
                    parsed_ang = sp.sympify(s_a)

        def _parse_cvec(key: str) -> list[complex] | None:
            v = data.get(key)
            if v is None:
                return None
            return [complex(x) for x in v]

        def _parse_fvec(key: str) -> list[float] | None:
            v = data.get(key)
            if v is None:
                return None
            return [float(x) for x in v]

        raw_coup = data.get("oscillator_couplings")
        parsed_coup = (
            [(int(c[0]), int(c[1]), float(c[2])) for c in raw_coup]
            if raw_coup is not None
            else None
        )

        has_custom = any(
            data.get(k) is not None
            for k in (
                "generator_a",
                "oscillator_masses",
                "oscillator_couplings",
                "walsh_diffusion_weights",
                "circulant_first_row",
            )
        )
        default_inst = None if has_custom else "inhomogeneous_damped_spiral_4"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            generator_a=data.get("generator_a"),
            initial_x0=_parse_cvec("initial_x0"),
            forcing_b=_parse_cvec("forcing_b"),
            probe_c=_parse_cvec("probe_c"),
            evolution_time=float(data["evolution_time"]) if data.get("evolution_time") is not None else None,
            observable=data.get("observable"),
            oscillator_masses=_parse_fvec("oscillator_masses"),
            oscillator_wall_springs=_parse_fvec("oscillator_wall_springs"),
            oscillator_couplings=parsed_coup,
            initial_displacements=_parse_fvec("initial_displacements"),
            initial_velocities=_parse_fvec("initial_velocities"),
            walsh_gamma_decay=float(data["walsh_gamma_decay"]) if data.get("walsh_gamma_decay") is not None else None,
            walsh_diffusion_weights=_parse_fvec("walsh_diffusion_weights"),
            circulant_first_row=_parse_cvec("circulant_first_row"),
            wave_speed=float(data["wave_speed"]) if data.get("wave_speed") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "dqc1_probe")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class LinearDifferentialEquationsHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Solving Linear Differential Equations*."""

    method: LinearDifferentialSynthesisMethod = "auto"
    error_budget: float = 1e-5
    history_steps_m: int | None = None
    idling_steps_p: int | None = None
    multistep_order: int = 2
    taylor_order_k: int | None = None
    lchs_quadrature_nodes: int = 160
    lchs_kernel_beta: float = 0.72
    lchs_cutoff_omega: float = 48.0
    time_marching_steps: int = 4
    fem_preconditioner: Literal["jacobi", "spai", "none"] = "spai"
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearDifferentialEquationsHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-5)),
            history_steps_m=int(data["history_steps_m"]) if data.get("history_steps_m") is not None else None,
            idling_steps_p=int(data["idling_steps_p"]) if data.get("idling_steps_p") is not None else None,
            multistep_order=int(data.get("multistep_order", 2)),
            taylor_order_k=int(data["taylor_order_k"]) if data.get("taylor_order_k") is not None else None,
            lchs_quadrature_nodes=int(data.get("lchs_quadrature_nodes", 160)),
            lchs_kernel_beta=float(data.get("lchs_kernel_beta", 0.72)),
            lchs_cutoff_omega=float(data.get("lchs_cutoff_omega", 48.0)),
            time_marching_steps=int(data.get("time_marching_steps", 4)),
            fem_preconditioner=str(data.get("fem_preconditioner", "spai")),  # type: ignore[arg-type]
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_linear_differential_specification(
    instance: Any = "inhomogeneous_damped_spiral_4",
    *,
    problem_type: str | None = None,
    generator_a: Any = None,
    initial_x0: Sequence[complex | float] | None = None,
    forcing_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    oscillator_masses: Sequence[float] | None = None,
    oscillator_wall_springs: Sequence[float] | None = None,
    oscillator_couplings: Sequence[Sequence[float | int]] | None = None,
    initial_displacements: Sequence[float] | None = None,
    initial_velocities: Sequence[float] | None = None,
    walsh_gamma_decay: float | None = None,
    walsh_diffusion_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[complex | float] | None = None,
    wave_speed: float | None = None,
) -> dict[str, Any]:
    """Resolve named presets, scalable parametric instances, or custom ODE/oscillator/PDE inputs."""
    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, np.ndarray):
        generator_a = instance
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_LINEAR_ODE_INSTANCES:
            base = dict(_NAMED_LINEAR_ODE_INSTANCES[key])
        else:
            parsed = _parse_parametric_ode_instance(key)
            if parsed is not None:
                base = parsed
            else:
                raise ValueError(
                    f"Unknown Solving Linear Differential Equations preset '{instance}'. "
                    f"Available presets: {sorted(_NAMED_LINEAR_ODE_INSTANCES.keys())} "
                    "(plus parametric 'walsh_reaction_diffusion_q<q>', 'expander_oscillators_q<q>', "
                    "'wave_pde_<d>d_grid_<M>', 'heat_pde_<d>d_grid_<M>', 'fem_elliptic_q<q>', "
                    "'free_fermion_modes_<M>')."
                )

    t_evol = float(evolution_time if evolution_time is not None else base.get("evolution_time", 0.8))
    if t_evol < 0.0:
        raise ValueError(f"evolution_time must be non-negative; got {t_evol}.")

    w_gamma = float(walsh_gamma_decay) if walsh_gamma_decay is not None else base.get("walsh_gamma_decay")
    w_diff = (
        [float(x) for x in walsh_diffusion_weights]
        if walsh_diffusion_weights is not None
        else base.get("walsh_diffusion_weights")
    )
    circ_row = (
        [complex(x) for x in circulant_first_row]
        if circulant_first_row is not None
        else base.get("circulant_first_row")
    )

    osc_m = (
        [float(x) for x in oscillator_masses]
        if oscillator_masses is not None
        else base.get("oscillator_masses")
    )
    osc_ws = (
        [float(x) for x in oscillator_wall_springs]
        if oscillator_wall_springs is not None
        else base.get("oscillator_wall_springs")
    )
    osc_cp = (
        [(int(c[0]), int(c[1]), float(c[2])) for c in oscillator_couplings]
        if oscillator_couplings is not None
        else base.get("oscillator_couplings")
    )
    q0_disp = (
        [float(x) for x in initial_displacements]
        if initial_displacements is not None
        else base.get("initial_displacements")
    )
    v0_vel = (
        [float(x) for x in initial_velocities]
        if initial_velocities is not None
        else base.get("initial_velocities")
    )
    c_wave = float(wave_speed) if wave_speed is not None else float(base.get("wave_speed", 1.0))

    raw_a = generator_a if generator_a is not None else base.get("generator_a")
    if raw_a is None and w_diff is not None and len(w_diff) <= 6:
        raw_a = _build_walsh_reaction_diffusion_matrix(float(w_gamma or 0.0), w_diff)
        base.setdefault("ode_family", "walsh_spectral")
    elif raw_a is None and circ_row is not None:
        c_arr = np.asarray(circ_row, dtype=np.complex128)
        n_c = len(c_arr)
        mat_c = np.zeros((n_c, n_c), dtype=np.complex128)
        for r_i in range(n_c):
            for col_j in range(n_c):
                mat_c[r_i, col_j] = c_arr[(col_j - r_i) % n_c]
        raw_a = mat_c
        base.setdefault("ode_family", "fourier_spectral")

    pt = str(
        problem_type
        or base.get(
            "default_problem_type",
            "coupled_harmonic_oscillators" if osc_m is not None else "inhomogeneous_ode_state_expectation",
        )
    )
    fam = str(
        base.get(
            "ode_family",
            "coupled_oscillators" if osc_m is not None else "dissipative_nonnormal",
        )
    )

    # Coupled classical harmonic oscillators / hyperbolic wave second-order reduction [440, 369]
    if osc_m is not None or osc_cp is not None:
        if osc_m is None:
            max_idx = max((max(int(c[0]), int(c[1])) for c in (osc_cp or [])), default=1)
            osc_m = [1.0] * (max_idx + 1)
        if any(m_i <= 0.0 for m_i in osc_m):
            raise ValueError("All oscillator_masses must be strictly positive.")
        n_osc = len(osc_m)
        ws_list = list(osc_ws) if osc_ws is not None else [0.0] * n_osc
        if len(ws_list) < n_osc:
            ws_list.extend([0.0] * (n_osc - len(ws_list)))
        cp_list = list(osc_cp) if osc_cp is not None else []
        q0_arr = np.asarray(q0_disp if q0_disp is not None else [1.0] + [0.0] * (n_osc - 1), dtype=float)
        v0_arr = np.asarray(v0_vel if v0_vel is not None else [0.0] * n_osc, dtype=float)
        if q0_arr.shape != (n_osc,) or v0_arr.shape != (n_osc,):
            raise ValueError(f"initial_displacements and initial_velocities must have length {n_osc}.")
        if np.linalg.norm(q0_arr) <= 1e-15 and np.linalg.norm(v0_arr) <= 1e-15:
            raise ValueError("Oscillator initial state (q(0), q_dot(0)) must be non-zero.")

        scale_c = c_wave if fam == "hyperbolic_wave" else 1.0
        b_cols: list[np.ndarray] = []
        for idx_j in range(n_osc):
            if ws_list[idx_j] > 1e-15:
                col = np.zeros(n_osc, dtype=float)
                col[idx_j] = scale_c * math.sqrt(ws_list[idx_j] / osc_m[idx_j])
                b_cols.append(col)
        for u_i, v_i, k_uv in cp_list:
            if k_uv < 0.0:
                raise ValueError(f"Spring coupling constant must be non-negative; got {k_uv}.")
            if k_uv > 1e-15 and int(u_i) != int(v_i):
                col = np.zeros(n_osc, dtype=float)
                col[int(u_i)] = scale_c * math.sqrt(k_uv / osc_m[int(u_i)])
                col[int(v_i)] = -scale_c * math.sqrt(k_uv / osc_m[int(v_i)])
                b_cols.append(col)
        if not b_cols:
            b_cols.append(np.zeros(n_osc, dtype=float))
        b_inc = np.column_stack(b_cols)  # n_osc x m_springs
        m_springs = b_inc.shape[1]
        h_osc = -np.block(
            [
                [np.zeros((n_osc, n_osc), dtype=float), b_inc],
                [b_inc.T, np.zeros((m_springs, m_springs), dtype=float)],
            ]
        ).astype(np.complex128)
        f_stiff = np.diag(np.sqrt(osc_m)) @ (b_inc @ b_inc.T) @ np.diag(np.sqrt(osc_m))
        e_kin0 = 0.5 * float(v0_arr @ np.diag(osc_m) @ v0_arr)
        e_pot0 = 0.5 * float(q0_arr @ f_stiff @ q0_arr)
        e_tot0 = e_kin0 + e_pot0
        if e_tot0 <= 1e-15:
            raise ValueError("Total initial oscillator energy E(0) must be strictly positive.")
        psi0_osc = np.concatenate(
            [
                np.sqrt(osc_m) * v0_arr,
                1j * (b_inc.T @ (np.sqrt(osc_m) * q0_arr)),
            ]
        ) / math.sqrt(2.0 * e_tot0)

        d_tot = n_osc + m_springs
        q_qubits = max(1, int(math.ceil(math.log2(max(2, d_tot)))))
        a_eff = -1j * h_osc
        b_zero = np.zeros(d_tot, dtype=np.complex128)
        c_vec = (
            np.asarray(probe_c, dtype=np.complex128)
            if probe_c is not None
            else psi0_osc.copy()
        )
        obs_eff = observable if observable is not None else base.get("observable", {"Z" + "I" * (q_qubits - 1): 1.0})
        max_sp = int(max(np.sum(np.abs(a_eff) > 1e-13, axis=1)))
        norm_a = float(np.linalg.norm(a_eff, ord=2))
        return {
            "label": str(base.get("canonical_name", f"custom_coupled_oscillators_{n_osc}m_{m_springs}s")),
            "ode_family": fam,
            "problem_type": pt,
            "dimension_n": d_tot,
            "qubit_count_q": q_qubits,
            "padded_dim": 1 << q_qubits,
            "generator_a": a_eff,
            "hamiltonian_osc": h_osc,
            "incidence_b": b_inc,
            "oscillator_masses": np.asarray(osc_m, dtype=float),
            "stiffness_matrix_f": f_stiff,
            "num_masses": n_osc,
            "num_springs": m_springs,
            "initial_displacements": q0_arr,
            "initial_velocities": v0_arr,
            "initial_total_energy": e_tot0,
            "initial_kinetic_energy": e_kin0,
            "initial_potential_energy": e_pot0,
            "wave_speed": c_wave,
            "spatial_dimension_d": int(base.get("spatial_dimension_d", 1)),
            "initial_x0": psi0_osc,
            "forcing_b": b_zero,
            "probe_c": c_vec,
            "evolution_time": t_evol,
            "observable": obs_eff,
            "max_sparsity": max(1, max_sp),
            "spectral_norm_a": norm_a,
            "log_norm_mu2": 0.0,
            "spectral_abscissa": 0.0,
            "is_dissipative_hurwitz": True,
            "is_skew_hermitian": True,
        }

    # First-order ODE / PDE / FEM / analytical parametric regime
    if raw_a is not None:
        a_mat = np.asarray(raw_a, dtype=np.complex128)
        if a_mat.ndim != 2 or a_mat.shape[0] != a_mat.shape[1] or a_mat.shape[0] < 2:
            raise ValueError(f"generator_a must be a square N x N matrix with N >= 2; got shape {a_mat.shape}.")
        n_dim = int(a_mat.shape[0])
        q_qubits = max(1, int(math.ceil(math.log2(max(2, n_dim)))))

        raw_x0 = initial_x0 if initial_x0 is not None else base.get("initial_x0")
        x0_vec = (
            np.asarray(raw_x0, dtype=np.complex128)
            if raw_x0 is not None
            else np.array([1.0] + [0.0] * (n_dim - 1), dtype=np.complex128)
        )
        raw_b = forcing_b if forcing_b is not None else base.get("forcing_b")
        b_vec = (
            np.asarray(raw_b, dtype=np.complex128)
            if raw_b is not None
            else np.zeros(n_dim, dtype=np.complex128)
        )
        if x0_vec.shape != (n_dim,) or b_vec.shape != (n_dim,):
            raise ValueError(f"initial_x0 and forcing_b must have length N={n_dim}.")
        if pt != "dqc1_propagator_trace" and np.linalg.norm(x0_vec) <= 1e-15 and np.linalg.norm(b_vec) <= 1e-15:
            raise ValueError("At least one of initial_x0 or forcing_b must be non-zero.")

        raw_c = probe_c if probe_c is not None else base.get("probe_c")
        c_vec = (
            np.asarray(raw_c, dtype=np.complex128)
            if raw_c is not None
            else (x0_vec.copy() if np.linalg.norm(x0_vec) > 1e-15 else b_vec.copy())
        )
        if c_vec.shape != (n_dim,):
            raise ValueError(f"probe_c must have length N={n_dim}.")

        sym_part = 0.5 * (a_mat + a_mat.conj().T)
        mu2 = float(np.max(np.linalg.eigvalsh(sym_part)))
        eigs_a = np.linalg.eigvals(a_mat)
        alpha_absc = float(np.max(np.real(eigs_a)))
        norm_a = float(np.linalg.norm(a_mat, ord=2))
        max_sp = int(max(np.sum(np.abs(a_mat) > 1e-13, axis=1)))
        is_skew = bool(np.allclose(a_mat + a_mat.conj().T, 0.0, atol=1e-11))
        obs_eff = observable if observable is not None else base.get("observable", {"Z" + "I" * (q_qubits - 1): 1.0})

        out_d: dict[str, Any] = {
            "label": str(base.get("canonical_name", f"custom_linear_ode_{n_dim}d")),
            "ode_family": fam,
            "problem_type": pt,
            "dimension_n": n_dim,
            "qubit_count_q": q_qubits,
            "padded_dim": 1 << q_qubits,
            "generator_a": a_mat,
            "initial_x0": x0_vec,
            "forcing_b": b_vec,
            "probe_c": c_vec,
            "evolution_time": t_evol,
            "observable": obs_eff,
            "max_sparsity": max(1, max_sp),
            "spectral_norm_a": norm_a,
            "log_norm_mu2": mu2,
            "spectral_abscissa": alpha_absc,
            "is_dissipative_hurwitz": bool(mu2 <= 1e-11),
            "is_skew_hermitian": is_skew,
            "spatial_dimension_d": int(base.get("spatial_dimension_d", 1)),
        }
        if w_diff is not None:
            out_d["walsh_gamma_decay"] = float(w_gamma or 0.0)
            out_d["walsh_diffusion_weights"] = list(w_diff)
        if circ_row is not None:
            out_d["circulant_first_row"] = list(circ_row)
        if "many_body_modes_m" in base:
            out_d["many_body_modes_m"] = int(base["many_body_modes_m"])
        return out_d

    # Analytical-only high-scale parametric instance (N up to 2^60+)
    n_dim = max(2, int(base.get("dimension_n", 65536)))
    q_qubits = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
    out_param: dict[str, Any] = {
        "label": str(base.get("canonical_name", f"analytical_linear_ode_{n_dim}d")),
        "ode_family": fam,
        "problem_type": pt,
        "dimension_n": n_dim,
        "qubit_count_q": q_qubits,
        "padded_dim": 1 << q_qubits,
        "generator_a": None,
        "initial_x0": None,
        "forcing_b": None,
        "probe_c": None,
        "evolution_time": t_evol,
        "observable": observable if observable is not None else base.get("observable"),
        "max_sparsity": max(1, int(base.get("max_sparsity", 4))),
        "spectral_norm_a": float(base.get("spectral_norm_a", 4.0)),
        "log_norm_mu2": float(base.get("log_norm_mu2", 0.0)),
        "spectral_abscissa": float(base.get("spectral_abscissa", 0.0)),
        "eigenvector_condition_kappa_v": float(base.get("eigenvector_condition_kappa_v", 1.0)),
        "solution_growth_ratio_g": float(base.get("solution_growth_ratio_g", 1.0)),
        "is_dissipative_hurwitz": bool(float(base.get("log_norm_mu2", 0.0)) <= 1e-11),
        "is_skew_hermitian": fam in ("coupled_oscillators", "hyperbolic_wave", "gaussian_shadow_compressed"),
        "spatial_dimension_d": int(base.get("spatial_dimension_d", 1)),
    }
    for k_extra in (
        "walsh_gamma_decay",
        "walsh_diffusion_weights",
        "num_springs_m",
        "max_spring_constant",
        "min_mass",
        "grid_points_per_axis",
        "mesh_spacing_h",
        "wave_speed",
        "fem_condition_number",
        "preconditioned_condition_number",
        "many_body_modes_m",
        "fock_space_log2_dim",
    ):
        if k_extra in base:
            out_param[k_extra] = base[k_extra]
    return out_param


def estimate_linear_differential_complexity_profile(
    resolved: dict[str, Any],
    *,
    eigenvector_condition_kappa_v: float | None = None,
    solution_growth_ratio_g: float | None = None,
    error_budget: float = 1e-5,
) -> dict[str, Any]:
    """Compute asymptotic & concrete query/time complexity bounds across Berry `[156]`,
    Berry–Childs–Ostrander–Wang `[410]`, Low & Su QEP / LCHS `[459]`, Babbush et al.
    coupled oscillators `[440]`, Costa et al. wave equation `[369]`, Childs–Liu spectral
    `[416, 442]`, Clader / Montanaro–Pallister FEM `[249, 296]`, and Linden–Montanaro–Shao
    heat-equation bounds `[446]`.
    """
    n_dim = max(2, int(resolved["dimension_n"]))
    q_log = max(1, int(resolved["qubit_count_q"]))
    s_spar = max(1, int(resolved["max_sparsity"]))
    norm_a = max(1e-6, float(resolved["spectral_norm_a"]))
    t_ev = max(1e-6, float(resolved["evolution_time"]))
    eps = max(1e-14, float(error_budget))
    fam = str(resolved["ode_family"])
    dim_d = max(1, int(resolved.get("spatial_dimension_d", 1)))

    kappa_v = max(
        1.0,
        float(
            eigenvector_condition_kappa_v
            if eigenvector_condition_kappa_v is not None
            else resolved.get("eigenvector_condition_kappa_v", 1.0)
        ),
    )
    g_ratio = max(
        1.0,
        float(
            solution_growth_ratio_g
            if solution_growth_ratio_g is not None
            else resolved.get("solution_growth_ratio_g", 1.0)
        ),
    )

    at_prod = max(1.0, norm_a * t_ev)
    log_inv_eps = max(1.0, math.log2(2.0 / eps))

    # 1. Berry [Zoo #156] + HHL [Zoo #104]: O~(kappa_V * s^2 * T^2 * ||A||^2 * g / eps * polylog(N))
    berry14_queries = float(kappa_v * (s_spar ** 2) * (at_prod ** 2) * g_ratio / eps * q_log)

    # 2. Berry, Childs, Ostrander & Wang [Zoo #410] Truncated Taylor QLSA: O~(kappa_V * s * ||A|| * T * g * polylog(1/eps))
    k_taylor_est = max(2, int(math.ceil(math.log(max(4.0, at_prod / eps)) / max(1.0, math.log(max(2.72, math.log(max(4.0, at_prod / eps))))))))
    bcow17_queries = float(kappa_v * s_spar * at_prod * g_ratio * (k_taylor_est ** 2) * q_log)

    # 3. Low & Su [Zoo #459] Quantum Eigenvalue Processing / LCHS (when mu_2(A) <= 0, kappa_V-free!):
    lchs_qep_queries = float(s_spar * at_prod * g_ratio * (log_inv_eps ** 1.35) * q_log)

    # 4. Babbush et al. [Zoo #440] Coupled Oscillators / Costa et al. [Zoo #369] Wave Equation via [Zoo #245]:
    oscillator_wave_queries = float(s_spar * at_prod + log_inv_eps)

    # 5. Childs & Liu [Zoo #416] / Childs, Liu & Ostrander [Zoo #442] Spectral Method:
    spectral_modes_per_dim = max(4, int(math.ceil(dim_d * log_inv_eps)))
    childs_liu_spectral_ops = float((spectral_modes_per_dim * dim_d) * at_prod * log_inv_eps)

    # 6. Classical explicit/Krylov ODE/PDE runtime: Omega(N * s * ||A|| * T)
    classical_rk_krylov_ops = float(n_dim * s_spar * at_prod)
    if "many_body_modes_m" in resolved:
        m_mb = int(resolved["many_body_modes_m"])
        classical_many_body_log2_ops = float(m_mb + math.log2(max(2.0, at_prod)))
    else:
        classical_many_body_log2_ops = math.log2(max(2.0, classical_rk_krylov_ops))

    # Linden, Montanaro & Shao [Zoo #446] Heat Equation regime check:
    # For parabolic heat equations in fixed low dimension d, classical random-walk/Monte-Carlo + fast solvers limit quantum speedup to at most quadratic!
    heat_at_most_quadratic = bool(fam == "parabolic_heat" and dim_d <= 4)
    in_superpoly_regime = bool(
        not heat_at_most_quadratic
        and (
            n_dim >= 32
            or "many_body_modes_m" in resolved
            or (fam == "hyperbolic_wave" and dim_d >= 4)
        )
    )

    return {
        "dimension_n": n_dim,
        "state_qubits_log2_n": q_log,
        "max_sparsity_s": s_spar,
        "spectral_norm_a_t": at_prod,
        "eigenvector_condition_kappa_v": kappa_v,
        "solution_growth_ratio_g": g_ratio,
        "recommended_bcow_taylor_order_k": k_taylor_est,
        "berry_2014_multistep_query_estimate": berry14_queries,
        "bcow_2017_taylor_query_estimate": bcow17_queries,
        "low_su_2026_qep_lchs_query_estimate": lchs_qep_queries,
        "babbush_costa_unitary_simulation_queries": oscillator_wave_queries,
        "childs_liu_spectral_gate_estimate": childs_liu_spectral_ops,
        "classical_ode_solver_ops_estimate": classical_rk_krylov_ops,
        "classical_many_body_log2_ops": classical_many_body_log2_ops,
        "heat_equation_at_most_quadratic_regime": heat_at_most_quadratic,
        "in_superpolynomial_quantum_speedup_regime": in_superpoly_regime,
    }


def analyze_linear_differential_equations(
    instance: Any = "inhomogeneous_damped_spiral_4",
    *,
    problem_type: str | None = None,
    generator_a: Any = None,
    initial_x0: Sequence[complex | float] | None = None,
    forcing_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    oscillator_masses: Sequence[float] | None = None,
    oscillator_wall_springs: Sequence[float] | None = None,
    oscillator_couplings: Sequence[Sequence[float | int]] | None = None,
    initial_displacements: Sequence[float] | None = None,
    initial_velocities: Sequence[float] | None = None,
    walsh_gamma_decay: float | None = None,
    walsh_diffusion_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[complex | float] | None = None,
    wave_speed: float | None = None,
    error_budget: float = 1e-5,
) -> dict[str, Any]:
    """Comprehensive Duhamel/Liouville/Lumer–Phillips/LCHS/Oscillator stability and
    quantum-complexity analyzer for *Solving Linear Differential Equations*
    (`solving_linear_differential_equations` / `linear_differential_equations`).

    - Evaluates exact $\\mathbf{x}(T) = e^{A T}\\mathbf{x}_0 + \\varphi_1(A T)\\,T\\,\\mathbf{b}$ (including
      singular/defective matrices where $A^{-1}$ does not exist!), $|x(T)\\rangle$, $\\langle x(T)|M|x(T)\\rangle$,
      $\\langle c, \\mathbf{x}(T)\\rangle$, $\\frac{1}{N}\\mathrm{Tr}(e^{A T})$, and coupled-oscillator energies.
    - Certifies **Duhamel's Variation-of-Constants Identity**, **Liouville–Jacobi–Abel Wronskian
      Determinant Formula** ($\\det e^{A T} = e^{\\mathrm{Tr}(A) T}$), **Dahlquist / Lumer–Phillips
      Logarithmic-Norm Contraction Bound** ($\\|e^{A T}\\|_2 \\le e^{\\mu_2(A) T}$), **Low–Su / LCHS
      Non-Commuting Cauchy–Fourier Integral Identity**, **Babbush–Costa Mechanical Energy Conservation**
      ($E(T) = E(0)$), and **Clader–Montanaro FEM Preconditioning Reduction**.
    - Scales analytically in $\\mathcal{O}(\\log N)$ time to $N = 2^{50} > 10^{15}$ variables on
      Walsh reaction-diffusion, expander coupled-oscillator, high-dimensional wave/heat PDE, FEM,
      and $1024$-mode ($2^{1024}$ Fock-space) free-fermion systems without dense matrices!
    """
    from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.common import (
        evaluate_linear_ode_exact,
        evaluate_parametric_linear_ode_exact,
    )

    resolved = resolve_linear_differential_specification(
        instance,
        problem_type=problem_type,
        generator_a=generator_a,
        initial_x0=initial_x0,
        forcing_b=forcing_b,
        probe_c=probe_c,
        evolution_time=evolution_time,
        observable=observable,
        oscillator_masses=oscillator_masses,
        oscillator_wall_springs=oscillator_wall_springs,
        oscillator_couplings=oscillator_couplings,
        initial_displacements=initial_displacements,
        initial_velocities=initial_velocities,
        walsh_gamma_decay=walsh_gamma_decay,
        walsh_diffusion_weights=walsh_diffusion_weights,
        circulant_first_row=circulant_first_row,
        wave_speed=wave_speed,
    )

    if resolved["generator_a"] is None:
        param_info = evaluate_parametric_linear_ode_exact(resolved)
        comp = estimate_linear_differential_complexity_profile(resolved, error_budget=error_budget)
        return {
            "label": resolved["label"],
            "ode_family": resolved["ode_family"],
            "problem_type": resolved["problem_type"],
            "analytical_parametric": True,
            **param_info,
            "complexity": comp,
        }

    exact = evaluate_linear_ode_exact(resolved)
    comp = estimate_linear_differential_complexity_profile(
        resolved,
        eigenvector_condition_kappa_v=exact["eigenvector_condition_kappa_v"],
        solution_growth_ratio_g=exact["solution_growth_ratio_g"],
        error_budget=error_budget,
    )
    return {
        "label": resolved["label"],
        "ode_family": resolved["ode_family"],
        "problem_type": resolved["problem_type"],
        "analytical_parametric": False,
        **exact,
        "complexity": comp,
    }
