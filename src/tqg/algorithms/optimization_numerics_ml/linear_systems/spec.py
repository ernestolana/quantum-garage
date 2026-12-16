"""Typed problem parameters, hyperparameters, structured/sparse/rectangular linear-system
builders, complexity/dequantization profiles, and scalable spectral analyzer for
*Linear Systems* (`linear_systems`).

Synthesizes all sparse, block-encoded, discrete-adiabatic, preconditioned, dense-Frobenius,
circulant/Walsh, quantum-logspace, and Moore–Penrose paradigms in the Quantum Algorithm Zoo
entry *Linear Systems* and its foundational references:
1. **Harrow–Hassidim–Lloyd (HHL) Sparse Matrix Inversion & $\\mathsf{BQP}$-Completeness**
   preparing $|x\\rangle = f(A)|b\\rangle / \\|f(A)|b\\rangle\\|_2$ and estimating $\\langle x | M | x \\rangle$
   in $\\mathcal{O}(\\kappa^2 \\log N)$ time for $s$-sparse Hermitian $A$ (extended to non-Hermitian
   and rectangular $A$ via Jordan–Wielandt dilation) [Harrow, Hassidim & Lloyd, *PRL* 103,
   150502 (2009), `arXiv:0811.3171` [Zoo #104]].
2. **Variable-Time Amplitude Amplification (VTAA)** reducing condition-number scaling to
   $\\mathcal{O}(\\kappa \\log^3 \\kappa \\log N)$ [Ambainis, *STACS 2012*, `arXiv:1010.4458` [Zoo #138]].
3. **Exponentially Improved Precision via Chebyshev / Fourier LCU & Quantum Singular Value
   Transformation (QSVT)** achieving $\\mathcal{O}(s \\kappa \\,\\mathrm{polylog}(s\\kappa/\\epsilon))$ and
   Moore–Penrose pseudoinverses $A^+ \\mathbf{b}$ [Childs, Kothari & Somma, *SIAM J. Comput.* 46,
   1920–1950 (2017), `arXiv:1511.02306` [Zoo #263]; Gilyén, Su, Low & Wiebe, *STOC 2019*,
   `arXiv:1806.01838` [Zoo #433]; Wiebe, Braun & Lloyd, *PRL* 109, 050505 (2012) [Zoo #169]].
4. **Optimal $\\mathcal{O}(\\kappa \\log(1/\\epsilon))$ Discrete-Adiabatic Theorem Solver**
   evolving along the projected nullspace Hamiltonian $H(s)$ without VTAA or $\\log\\kappa$ factors
   [Costa, An, Sanders, Su, Babbush & Berry, *PRX Quantum* 3, 040303 (2022), `arXiv:2111.08152` [Zoo #494]].
5. **SPAI Preconditioning, Dense Frobenius QSVE, Circulant/Toeplitz QFT, Tutte Embeddings,
   Quantum Logspace ($\\mathsf{BQL}$), and Low-Rank Dequantization Diagnostics**
   [Clader, Jacobs & Sprouse (2013) [Zoo #249]; Kerenidis & Prakash (2017, 2020) [Zoo #309, #359];
   Wossnig, Zhao & Prakash (2018) [Zoo #402]; Wan et al. (2018) [Zoo #297]; Berry (2014) [Zoo #156];
   Montanaro & Pallister (2016) [Zoo #296]; Ta-Shma (2013) [Zoo #220]; Fefferman & Lin (2018) [Zoo #279];
   Aaronson (2015) [Zoo #246]; Fukuzawa, Goodrich & Irani (2023) [Zoo #559]; Shetty et al. (2026) [Zoo #560];
   Apers & de Wolf (2022) [Zoo #566]; Chia et al. (2020, 2022) [Zoo #421, #678];
   Gilyén, Song & Tang (2022) [Zoo #644]; Bakshi & Tang (2024) [Zoo #677]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "linear_systems"

LinearSystemProblemType = Literal[
    "solution_state_expectation",
    "bilinear_overlap",
    "least_squares_moore_penrose",
    "preconditioned_spai_scattering",
    "solution_norm_witness",
    "dqc1_resolvent_trace",
    "spectral_propagator_witness",
]

MatrixFunctionType = Literal[
    "inverse",
    "moore_penrose",
    "tikhonov_ridge",
    "shifted_resolvent",
    "inverse_square_root",
]

LinearSystemsSynthesisMethod = Literal[
    "auto",
    "hhl_phase_estimation_inversion",
    "vtaa_variable_time_amplification",
    "cks_chebyshev_lcu_inversion",
    "qsvt_moore_penrose_pseudoinverse",
    "costa_optimal_discrete_adiabatic",
    "clader_preconditioned_spai",
    "wossnig_dense_frobenius_qsve",
    "hadamard_bilinear_interferometer",
    "circulant_walsh_qft_diagonal_solver",
    "dqc1_logspace_resolvent_trace",
    "semiclassical_spectral_interferometer",
]


def _walsh_hadamard_matrix(num_qubits: int) -> np.ndarray:
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float) / math.sqrt(2.0)
    out = h1
    for _ in range(max(1, num_qubits) - 1):
        out = np.kron(out, h1)
    return out if num_qubits >= 1 else np.ones((1, 1), dtype=float)


def _walsh_pauli_x_matrix(c0: float, x_weights: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Build $A = c_0 I + \\sum_{j=0}^{q-1} c_j X_j = H^{\\otimes q} \\mathrm{diag}(\\lambda_k) H^{\\otimes q}$
    where big-endian index $k \\in \\{0, \\dots, 2^q - 1\\}$ has eigenvalue
    $\\lambda_k = c_0 + \\sum_{j=0}^{q-1} c_j (-1)^{k_j}$.
    """
    q = len(x_weights)
    dim = 1 << q
    eigs = np.zeros(dim, dtype=float)
    for k in range(dim):
        val = float(c0)
        for j in range(q):
            bit_j = (k >> (q - 1 - j)) & 1
            val += float(x_weights[j]) * (-1.0 if bit_j else 1.0)
        eigs[k] = val
    hq = _walsh_hadamard_matrix(q)
    a_mat = hq @ np.diag(eigs) @ hq
    return a_mat, eigs


_NAMED_LINEAR_SYSTEM_INSTANCES: dict[str, dict[str, Any]] = {
    "hhl_dyadic_spd_4": {
        "canonical_name": "hhl_dyadic_spd_walsh_4x4",
        "matrix_family": "walsh_dyadic",
        "default_problem_type": "solution_state_expectation",
        "walsh_c0": 2.25,
        # Wait: exact dyadic eigenvalues {4, 2, 2, 1}? Let's check: (4+2+2+1)/4 = 2.25 -> non-additive!
        # Additive X-Pauli dyadic eigenvalues: c0 = 2.5, x_weights = [1.0, 0.5] -> eigs = {4.0, 3.0, 2.0, 1.0}!
        # Even better: integer eigenvalues {4, 3, 2, 1} on m_clk=3 (lam_scale=8 -> bins 4, 3, 2, 1 EXACTLY!!)!
        "walsh_c0": 2.5,
        "walsh_x_weights": [1.0, 0.5],
        "rhs_b": [1.0, 0.0, 0.0, 0.0],
        "probe_c": [1.0, 0.0, 0.0, 0.0],
        "observable_pauli": {"ZI": 1.0},
    },
    "hhl_indefinite_dyadic_4": {
        "canonical_name": "hhl_indefinite_signed_dyadic_4x4",
        "matrix_family": "general_sparse_hermitian",
        "default_problem_type": "solution_state_expectation",
        "matrix_a": (
            _walsh_hadamard_matrix(2)
            @ np.diag([2.0, -1.0, 4.0, -2.0])
            @ _walsh_hadamard_matrix(2)
        ).tolist(),
        "rhs_b": [0.5, 0.5, 0.5, -0.5],
        "probe_c": [1.0, 0.0, 0.0, 0.0],
        "observable_pauli": {"ZI": 1.0},
    },
    "cks_indefinite_sparse_4": {
        "canonical_name": "cks_indefinite_hermitian_4x4",
        "matrix_family": "general_sparse_hermitian",
        "default_problem_type": "solution_state_expectation",
        "matrix_a": [
            [2.0, -0.5, 0.2, 0.0],
            [-0.5, -1.5, 0.3, -0.1],
            [0.2, 0.3, 3.0, 0.4],
            [0.0, -0.1, 0.4, -2.5],
        ],
        "rhs_b": [1.0, -0.5, 0.5, 1.0],
        "probe_c": [0.5, 0.5, -0.5, 0.5],
        "observable_pauli": {"ZZ": 1.0},
    },
    "poisson_1d_fem_4": {
        "canonical_name": "poisson_1d_dirichlet_stiffness_4x4",
        "matrix_family": "tridiagonal_fem",
        "default_problem_type": "solution_state_expectation",
        "matrix_a": [
            [2.0, -1.0, 0.0, 0.0],
            [-1.0, 2.0, -1.0, 0.0],
            [0.0, -1.0, 2.0, -1.0],
            [0.0, 0.0, -1.0, 2.0],
        ],
        "rhs_b": [1.0, 0.0, 0.0, 1.0],
        "probe_c": [1.0, 0.0, 0.0, 1.0],
        "observable_pauli": {"IZ": 1.0},
    },
    "nonhermitian_advection_4": {
        "canonical_name": "nonhermitian_advection_diffusion_4x4",
        "matrix_family": "non_hermitian",
        "default_problem_type": "least_squares_moore_penrose",
        # Asymmetric convection-diffusion stencil [Berry 2014 [156]; HHL09 [104]]
        "matrix_a": [
            [2.5, -1.2, 0.0, 0.2],
            [-0.4, 2.5, -1.2, 0.0],
            [0.0, -0.4, 2.5, -1.2],
            [-0.3, 0.0, -0.4, 2.5],
        ],
        "rhs_b": [1.0, 0.5, -0.5, 0.0],
        "probe_c": [1.0, 0.0, 0.0, 0.0],
        "observable_pauli": {"ZI": 1.0},
    },
    "overdetermined_least_squares_4x2": {
        "canonical_name": "wiebe_braun_lloyd_least_squares_4x2",
        "matrix_family": "rectangular_least_squares",
        "default_problem_type": "least_squares_moore_penrose",
        "matrix_function": "moore_penrose",
        # 4x2 overdetermined regression design matrix [Wiebe, Braun & Lloyd 2012 [169]]
        "matrix_a": [
            [1.0, 2.0],
            [3.0, -1.0],
            [0.5, 1.5],
            [-1.0, 0.5],
        ],
        "rhs_b": [1.0, 0.0, -1.0, 2.0],
        "probe_c": [1.0, 0.0],
        "observable_pauli": {"ZI": 1.0},
    },
    "singular_rank_deficient_4": {
        "canonical_name": "gslw_singular_pseudoinverse_rank2_4x4",
        "matrix_family": "singular_pseudoinverse",
        "default_problem_type": "least_squares_moore_penrose",
        "matrix_function": "moore_penrose",
        # Rank-2 symmetric matrix with eigenvalues {3.0, 1.5, 0.0, 0.0}; rhs_b has nonzero kernel projection!
        "matrix_a": [
            [1.5, 1.5, 0.0, 0.0],
            [1.5, 1.5, 0.0, 0.0],
            [0.0, 0.0, 0.75, -0.75],
            [0.0, 0.0, -0.75, 0.75],
        ],
        "rhs_b": [1.0, 0.5, 1.0, 0.0],
        "probe_c": [1.0, 1.0, 0.0, 0.0],
        "observable_pauli": {"ZI": 1.0},
    },
    "clader_ill_conditioned_spai_4": {
        "canonical_name": "clader_spai_scattering_4x4",
        "matrix_family": "preconditioned_scattering",
        "default_problem_type": "preconditioned_spai_scattering",
        # Stiff graded block-tridiagonal scattering matrix (kappa(A) > 35, compressed to kappa(MA) < 2 by SPAI [249]!)
        "matrix_a": [
            [40.0, -4.0, 0.0, 0.0],
            [-4.0, 10.0, -0.5, 0.0],
            [0.0, -0.5, 2.5, -0.2],
            [0.0, 0.0, -0.2, 1.0],
        ],
        "rhs_b": [1.0, -0.5, 0.25, 0.5],
        "probe_c": [0.5, 0.5, 0.5, 0.5],
        "spai_max_nnz_per_row": 2,
        "observable_pauli": {"ZI": 1.0},
    },
    "circulant_toeplitz_4": {
        "canonical_name": "wan_circulant_toeplitz_4x4",
        "matrix_family": "circulant_toeplitz",
        "default_problem_type": "bilinear_overlap",
        # Symmetric circulant matrix C = circ(4.0, -1.0, 0.5, -1.0) diagonalized by QFT_4 [Wan et al. 2018 [297]]
        "circulant_first_row": [4.0, -1.0, 0.5, -1.0],
        "matrix_a": [
            [4.0, -1.0, 0.5, -1.0],
            [-1.0, 4.0, -1.0, 0.5],
            [0.5, -1.0, 4.0, -1.0],
            [-1.0, 0.5, -1.0, 4.0],
        ],
        "rhs_b": [1.0, 0.0, -0.5, 0.5],
        "probe_c": [1.0, 0.0, -0.5, 0.5],
        "observable_pauli": {"ZI": 1.0},
    },
    "walsh_z2_hypercube_8": {
        "canonical_name": "walsh_z2_screened_hypercube_8x8",
        "matrix_family": "walsh_dyadic",
        "default_problem_type": "bilinear_overlap",
        # Screened hypercube Helmholtz operator (5.0 I - 0.8 X_0 - 0.6 X_1 - 0.4 X_2) on 3 qubits (N = 8)
        "walsh_c0": 5.0,
        "walsh_x_weights": [-0.8, -0.6, -0.4],
        "rhs_b": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "probe_c": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "observable_pauli": {"ZII": 1.0},
    },
    "tutte_planar_wheel_4": {
        "canonical_name": "fukuzawa_tutte_planar_embedding_4x4",
        "matrix_family": "tutte_graph_embedding",
        "default_problem_type": "solution_state_expectation",
        # Interior Laplacian L_int of a 4-interior-vertex planar wheel/octahedral patch pinned to outer triangle [559]
        "matrix_a": [
            [4.0, -1.0, 0.0, -1.0],
            [-1.0, 4.0, -1.0, 0.0],
            [0.0, -1.0, 4.0, -1.0],
            [-1.0, 0.0, -1.0, 4.0],
        ],
        "rhs_b": [2.0, 1.0, 0.5, 1.5],
        "probe_c": [0.5, 0.5, 0.5, 0.5],
        "observable_pauli": {"ZI": 1.0},
    },
    "qsvm_kernel_ridge_4": {
        "canonical_name": "rebentrost_qsvm_tikhonov_kernel_4x4",
        "matrix_family": "qsvm_tikhonov",
        "default_problem_type": "solution_state_expectation",
        "matrix_function": "tikhonov_ridge",
        "tikhonov_mu": 0.25,
        # Positive-semidefinite RBF-like Gram kernel matrix K [Rebentrost, Mohseni & Lloyd 2014 [251]]
        "matrix_a": [
            [1.0, 0.8, 0.2, 0.1],
            [0.8, 1.0, 0.25, 0.15],
            [0.2, 0.25, 1.0, 0.85],
            [0.1, 0.15, 0.85, 1.0],
        ],
        "rhs_b": [1.0, 1.0, -1.0, -1.0],
        "probe_c": [1.0, 1.0, -1.0, -1.0],
        "observable_pauli": {"ZI": 1.0},
    },
    "low_rank_dequantizable_4": {
        "canonical_name": "cgl_tang_low_rank_dequantizable_4x4",
        "matrix_family": "low_rank_dequantizable",
        "default_problem_type": "least_squares_moore_penrose",
        "matrix_function": "moore_penrose",
        # Rank-2 matrix with ||A||_F / ||A||_2 = sqrt(1 + 0.64) = 1.2806 [Chia et al. [421, 678]; Bakshi & Tang [677]]
        "matrix_a": [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.6, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        "rhs_b": [1.0, 0.8, 0.0, 0.0],
        "probe_c": [1.0, 0.0, 0.0, 0.0],
        "observable_pauli": {"ZI": 1.0},
    },
}


def _parse_parametric_linear_system(name: str) -> dict[str, Any] | None:
    """Resolve high-scale parametric families (`walsh_dyadic_q50`, `fem_well_conditioned_q40`,
    `poisson_3d_grid_100`, `poisson_1d_n10000`, `dense_qsve_n65536`, `low_rank_r4_n65536`)
    analytically in $\\mathcal{O}(1)$–$\\mathcal{O}(q)$ time without allocating dense $N \\times N$ matrices!
    """
    s = name.strip().lower()

    m_wq = re.fullmatch(r"(?:walsh_dyadic_q|fem_well_conditioned_q)(\d+)", s)
    if m_wq:
        q_dim = max(1, int(m_wq.group(1)))
        n_dim = 1 << q_dim
        # Screened hypercube operator A = (2*q + 2) I - sum_{j=0}^{q-1} X_j:
        # Sparsity s = q + 1 = O(log N); eigenvalues lam_k = (2*q + 2) - (q - 2*|k|) = q + 2 + 2*|k| in [q + 2, 3*q + 2]!
        # Condition number kappa = (3*q + 2) / (q + 2) < 3.0 (strictly O(1) well-conditioned, full rank N = 2^q!!)!
        c0 = float(2 * q_dim + 2)
        xw = [-1.0] * q_dim
        s_min = float(q_dim + 2)
        s_max = float(3 * q_dim + 2)
        kappa = s_max / s_min
        # Exact <0...0| A^{-1} |0...0> = 2^{-q} sum_{w=0}^q C(q, w) / (q + 2 + 2*w) == (1/N) Tr(A^{-1})!
        trace_norm_inv = 0.0
        sum_sq_eigs = 0.0
        sum_inv_sq = 0.0
        lg_q = math.lgamma(q_dim + 1)
        for w in range(q_dim + 1):
            log2_prob = (lg_q - math.lgamma(w + 1) - math.lgamma(q_dim - w + 1)) / math.log(2.0) - q_dim
            prob_w = 2.0 ** log2_prob
            lam_w = float(q_dim + 2 + 2 * w)
            trace_norm_inv += prob_w / lam_w
            sum_inv_sq += prob_w / (lam_w * lam_w)
            sum_sq_eigs += prob_w * (lam_w * lam_w)
        # ||A||_F = sqrt(N * E[lam^2]) -> ||A||_F / ||A||_2 = sqrt(N) * sqrt(E[lam^2]) / s_max!
        frob_over_spec = math.sqrt(float(n_dim)) * math.sqrt(sum_sq_eigs) / s_max
        out: dict[str, Any] = {
            "canonical_name": f"parametric_screened_walsh_q{q_dim}",
            "matrix_family": "walsh_dyadic",
            "default_problem_type": "bilinear_overlap",
            "num_rows": n_dim,
            "num_cols": n_dim,
            "walsh_c0": c0,
            "walsh_x_weights": xw,
            "max_sparsity": q_dim + 1,
            "is_hermitian": True,
            "is_positive_definite": True,
            "matrix_rank": n_dim,
            "sigma_min": s_min,
            "sigma_max": s_max,
            "condition_number": kappa,
            "frobenius_over_spectral": frob_over_spec,
            "closed_form_quadratic_form": trace_norm_inv,
            "closed_form_solution_norm": math.sqrt(sum_inv_sq),
            "closed_form_normalized_trace": trace_norm_inv,
        }
        if q_dim <= 6:
            a_m, _ = _walsh_pauli_x_matrix(c0, xw)
            b_v = np.zeros(n_dim, dtype=float)
            b_v[0] = 1.0
            out["matrix_a"] = a_m
            out["rhs_b"] = b_v
            out["probe_c"] = b_v.copy()
        return out

    m_p3d = re.fullmatch(r"poisson_3d_grid_(\d+)", s)
    if m_p3d:
        l_side = max(2, int(m_p3d.group(1)))
        n_dim = l_side ** 3
        lam_1d_min = 2.0 * (1.0 - math.cos(math.pi / (l_side + 1)))
        lam_1d_max = 2.0 * (1.0 + math.cos(math.pi / (l_side + 1)))
        s_min = 3.0 * lam_1d_min
        s_max = 3.0 * lam_1d_max
        kappa = s_max / max(1e-15, s_min)
        # On 3D 7-point Laplacian, Tr(A^2) = N * (6^2 + 6 * 1^2) = 42 N asymptotically
        frob_over_spec = math.sqrt(42.0 * float(n_dim)) / s_max
        return {
            "canonical_name": f"parametric_poisson_3d_{l_side}x{l_side}x{l_side}",
            "matrix_family": "tridiagonal_fem",
            "default_problem_type": "solution_state_expectation",
            "num_rows": n_dim,
            "num_cols": n_dim,
            "max_sparsity": 7,
            "is_hermitian": True,
            "is_positive_definite": True,
            "matrix_rank": n_dim,
            "sigma_min": s_min,
            "sigma_max": s_max,
            "condition_number": kappa,
            "frobenius_over_spectral": frob_over_spec,
        }

    m_p1d = re.fullmatch(r"poisson_1d_n(\d+)", s)
    if m_p1d:
        n_dim = max(2, int(m_p1d.group(1)))
        s_min = 2.0 * (1.0 - math.cos(math.pi / (n_dim + 1)))
        s_max = 2.0 * (1.0 + math.cos(math.pi / (n_dim + 1)))
        kappa = s_max / max(1e-15, s_min)
        frob_over_spec = math.sqrt(float(6 * n_dim - 2)) / s_max
        out = {
            "canonical_name": f"parametric_poisson_1d_n{n_dim}",
            "matrix_family": "tridiagonal_fem",
            "default_problem_type": "solution_state_expectation",
            "num_rows": n_dim,
            "num_cols": n_dim,
            "max_sparsity": 3,
            "is_hermitian": True,
            "is_positive_definite": True,
            "matrix_rank": n_dim,
            "sigma_min": s_min,
            "sigma_max": s_max,
            "condition_number": kappa,
            "frobenius_over_spectral": frob_over_spec,
        }
        if n_dim <= 64:
            a_p = 2.0 * np.eye(n_dim, dtype=float)
            for idx in range(n_dim - 1):
                a_p[idx, idx + 1] = -1.0
                a_p[idx + 1, idx] = -1.0
            b_p = np.zeros(n_dim, dtype=float)
            b_p[0] = 1.0
            b_p[-1] = 1.0
            out["matrix_a"] = a_p
            out["rhs_b"] = b_p
            out["probe_c"] = b_p.copy()
        return out

    m_dense = re.fullmatch(r"dense_qsve_n(\d+)", s)
    if m_dense:
        n_dim = max(4, int(m_dense.group(1)))
        kappa = max(2.0, math.log2(n_dim))
        frob_over_spec = math.sqrt(float(n_dim)) / 1.5
        return {
            "canonical_name": f"parametric_wossnig_dense_qsve_n{n_dim}",
            "matrix_family": "dense_frobenius",
            "default_problem_type": "solution_state_expectation",
            "num_rows": n_dim,
            "num_cols": n_dim,
            "max_sparsity": n_dim,
            "is_hermitian": True,
            "is_positive_definite": True,
            "matrix_rank": n_dim,
            "sigma_min": 1.0 / kappa,
            "sigma_max": 1.0,
            "condition_number": kappa,
            "frobenius_over_spectral": frob_over_spec,
        }

    m_lr = re.fullmatch(r"low_rank_r(\d+)_n(\d+)", s)
    if m_lr:
        r_rank = max(1, int(m_lr.group(1)))
        n_dim = max(r_rank, int(m_lr.group(2)))
        kappa = 2.0
        frob_over_spec = math.sqrt(float(r_rank))
        return {
            "canonical_name": f"parametric_low_rank_r{r_rank}_n{n_dim}",
            "matrix_family": "low_rank_dequantizable",
            "default_problem_type": "least_squares_moore_penrose",
            "matrix_function": "moore_penrose",
            "num_rows": n_dim,
            "num_cols": n_dim,
            "max_sparsity": n_dim,
            "is_hermitian": True,
            "is_positive_definite": False,
            "matrix_rank": r_rank,
            "sigma_min": 1.0 / kappa,
            "sigma_max": 1.0,
            "condition_number": kappa,
            "frobenius_over_spectral": frob_over_spec,
        }

    return None


@dataclass(frozen=True)
class LinearSystemsParams:
    """Problem specification for *Linear Systems* (`linear_systems`)."""

    instance: Any = "hhl_dyadic_spd_4"
    problem_type: LinearSystemProblemType | None = None
    matrix_function: MatrixFunctionType | None = None
    matrix_a: Any = None
    rhs_b: list[complex | float] | None = None
    probe_c: list[complex | float] | None = None
    observable: Any = None
    walsh_c0: float | None = None
    walsh_x_weights: list[float] | None = None
    circulant_first_row: list[float] | None = None
    tikhonov_mu: float | None = None
    resolvent_shift_z: float | None = None
    singular_value_cutoff: float = 1e-8
    spai_max_nnz_per_row: int = 2
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearSystemsParams":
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

        has_custom = any(
            data.get(k) is not None
            for k in ("matrix_a", "walsh_c0", "walsh_x_weights", "circulant_first_row")
        )
        default_inst = None if has_custom else "hhl_dyadic_spd_4"

        rhs_raw = data.get("rhs_b")
        probe_raw = data.get("probe_c")
        wx_raw = data.get("walsh_x_weights")
        cf_raw = data.get("circulant_first_row")

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            matrix_function=data.get("matrix_function"),
            matrix_a=data.get("matrix_a"),
            rhs_b=[complex(x) if isinstance(x, complex) else float(x) for x in rhs_raw] if rhs_raw is not None else None,
            probe_c=[complex(x) if isinstance(x, complex) else float(x) for x in probe_raw] if probe_raw is not None else None,
            observable=data.get("observable"),
            walsh_c0=float(data["walsh_c0"]) if data.get("walsh_c0") is not None else None,
            walsh_x_weights=[float(x) for x in wx_raw] if wx_raw is not None else None,
            circulant_first_row=[float(x) for x in cf_raw] if cf_raw is not None else None,
            tikhonov_mu=float(data["tikhonov_mu"]) if data.get("tikhonov_mu") is not None else None,
            resolvent_shift_z=float(data["resolvent_shift_z"]) if data.get("resolvent_shift_z") is not None else None,
            singular_value_cutoff=float(data.get("singular_value_cutoff", 1e-8)),
            spai_max_nnz_per_row=int(data.get("spai_max_nnz_per_row", 2)),
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "dqc1_probe")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class LinearSystemsHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Linear Systems* (`linear_systems`)."""

    method: LinearSystemsSynthesisMethod = "auto"
    error_budget: float = 1e-5
    hhl_clock_qubits: int = 4
    vtaa_stages: int = 3
    vtaa_amplification_rounds: int = 1
    cks_max_terms: int | None = None
    qsvt_degree: int | None = None
    adiabatic_steps: int = 24
    adiabatic_filter_degree: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearSystemsHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-5)),
            hhl_clock_qubits=int(data.get("hhl_clock_qubits", 4)),
            vtaa_stages=int(data.get("vtaa_stages", 3)),
            vtaa_amplification_rounds=int(data.get("vtaa_amplification_rounds", 1)),
            cks_max_terms=int(data["cks_max_terms"]) if data.get("cks_max_terms") is not None else None,
            qsvt_degree=int(data["qsvt_degree"]) if data.get("qsvt_degree") is not None else None,
            adiabatic_steps=int(data.get("adiabatic_steps", 24)),
            adiabatic_filter_degree=int(data["adiabatic_filter_degree"]) if data.get("adiabatic_filter_degree") is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_linear_systems_specification(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    matrix_function: str | None = None,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    observable: Any = None,
    walsh_c0: float | None = None,
    walsh_x_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[float] | None = None,
    tikhonov_mu: float | None = None,
    resolvent_shift_z: float | None = None,
    singular_value_cutoff: float = 1e-8,
    spai_max_nnz_per_row: int = 2,
) -> dict[str, Any]:
    """Resolve named, parametric, or custom linear-system instances into a normalized descriptor."""
    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, np.ndarray) or (
        isinstance(instance, (list, tuple)) and len(instance) > 0 and isinstance(instance[0], (list, tuple, np.ndarray))
    ):
        matrix_a = instance
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_LINEAR_SYSTEM_INSTANCES:
            base = dict(_NAMED_LINEAR_SYSTEM_INSTANCES[key])
        else:
            parsed_p = _parse_parametric_linear_system(key)
            if parsed_p is not None:
                base = parsed_p
            else:
                raise ValueError(
                    f"Unknown Linear Systems instance '{instance}'. "
                    f"Available named presets: {sorted(_NAMED_LINEAR_SYSTEM_INSTANCES.keys())} "
                    f"(plus parametric 'walsh_dyadic_q<q>', 'fem_well_conditioned_q<q>', "
                    f"'poisson_3d_grid_<L>', 'poisson_1d_n<N>', 'dense_qsve_n<N>', 'low_rank_r<r>_n<N>')."
                )

    eff_wc0 = float(walsh_c0) if walsh_c0 is not None else base.get("walsh_c0")
    eff_wx = (
        [float(x) for x in walsh_x_weights]
        if walsh_x_weights is not None
        else (list(base["walsh_x_weights"]) if base.get("walsh_x_weights") is not None else None)
    )
    eff_circ = (
        [float(x) for x in circulant_first_row]
        if circulant_first_row is not None
        else (list(base["circulant_first_row"]) if base.get("circulant_first_row") is not None else None)
    )

    raw_a = matrix_a if matrix_a is not None else base.get("matrix_a")
    if raw_a is None and eff_wx is not None and len(eff_wx) <= 7:
        c0_v = float(eff_wc0 if eff_wc0 is not None else (sum(abs(x) for x in eff_wx) + 1.5))
        raw_a, _ = _walsh_pauli_x_matrix(c0_v, eff_wx)
        eff_wc0 = c0_v
        base.setdefault("matrix_family", "walsh_dyadic")
    elif raw_a is None and eff_circ is not None and len(eff_circ) <= 128:
        n_c = len(eff_circ)
        c_mat = np.zeros((n_c, n_c), dtype=float)
        for r_i in range(n_c):
            for c_i in range(n_c):
                c_mat[r_i, c_i] = eff_circ[(c_i - r_i) % n_c]
        raw_a = c_mat
        base.setdefault("matrix_family", "circulant_toeplitz")

    pt = str(problem_type or base.get("default_problem_type", "solution_state_expectation"))
    fam = str(base.get("matrix_family", "general_sparse_hermitian"))
    m_func = str(
        matrix_function
        or base.get(
            "matrix_function",
            "moore_penrose" if pt == "least_squares_moore_penrose" else "inverse",
        )
    )
    mu_tik = float(tikhonov_mu if tikhonov_mu is not None else base.get("tikhonov_mu", 0.1))
    z_shift = float(resolvent_shift_z if resolvent_shift_z is not None else base.get("resolvent_shift_z", 0.0))
    sv_cut = max(1e-13, float(singular_value_cutoff))
    spai_nnz = max(1, int(spai_max_nnz_per_row if spai_max_nnz_per_row != 2 else base.get("spai_max_nnz_per_row", 2)))
    obs_spec = observable if observable is not None else base.get("observable_pauli")

    if raw_a is not None:
        a_arr = np.asarray(raw_a, dtype=np.complex128)
        if a_arr.ndim != 2 or a_arr.shape[0] < 1 or a_arr.shape[1] < 1:
            raise ValueError(f"matrix_a must be a non-empty 2D matrix; got shape {a_arr.shape}.")
        m_rows, n_cols = int(a_arr.shape[0]), int(a_arr.shape[1])
        if rhs_b is not None:
            b_arr = np.asarray(rhs_b, dtype=np.complex128)
        elif base.get("rhs_b") is not None:
            b_arr = np.asarray(base["rhs_b"], dtype=np.complex128)
        else:
            b_arr = np.zeros(m_rows, dtype=np.complex128)
            b_arr[0] = 1.0
        if b_arr.shape != (m_rows,):
            raise ValueError(f"rhs_b length {len(b_arr)} must match matrix_a num_rows={m_rows}.")
        if float(np.linalg.norm(b_arr)) <= 1e-15:
            raise ValueError("rhs_b must be non-zero.")

        if probe_c is not None:
            c_arr = np.asarray(probe_c, dtype=np.complex128)
        elif base.get("probe_c") is not None:
            c_arr = np.asarray(base["probe_c"], dtype=np.complex128)
        else:
            c_arr = b_arr[:n_cols].copy() if n_cols <= m_rows else np.pad(b_arr, (0, n_cols - m_rows))
            if float(np.linalg.norm(c_arr)) <= 1e-15:
                c_arr = np.zeros(n_cols, dtype=np.complex128)
                c_arr[0] = 1.0
        if c_arr.shape != (n_cols,):
            raise ValueError(f"probe_c length {len(c_arr)} must match matrix_a num_cols={n_cols}.")

        is_sq = m_rows == n_cols
        is_herm = bool(is_sq and np.allclose(a_arr, a_arr.conj().T, atol=1e-11))
        row_nnz = [int(np.sum(np.abs(a_arr[r, :]) > 1e-13)) for r in range(m_rows)]
        col_nnz = [int(np.sum(np.abs(a_arr[:, c]) > 1e-13)) for c in range(n_cols)]
        sparsity_s = max(max(row_nnz, default=1), max(col_nnz, default=1), 1)

        svals = np.linalg.svd(a_arr, compute_uv=False)
        s_max = float(svals[0]) if len(svals) > 0 else 1.0
        nz_svals = svals[svals > sv_cut * max(1.0, s_max)]
        rank_a = int(len(nz_svals))
        s_min = float(nz_svals[-1]) if rank_a > 0 else 1.0
        kappa = s_max / max(1e-15, s_min) if rank_a > 0 else 1.0
        frob_norm = float(np.linalg.norm(a_arr, ord="fro"))
        frob_over_spec = frob_norm / max(1e-15, s_max)
        is_pd = bool(is_herm and rank_a == n_cols and float(np.min(np.linalg.eigvalsh(a_arr))) > sv_cut)
        label = str(base.get("canonical_name", f"custom_linear_system_{m_rows}x{n_cols}"))
    else:
        m_rows = int(base.get("num_rows", 8))
        n_cols = int(base.get("num_cols", m_rows))
        a_arr = None
        b_arr = None
        c_arr = None
        is_herm = bool(base.get("is_hermitian", True))
        is_pd = bool(base.get("is_positive_definite", True))
        sparsity_s = int(base.get("max_sparsity", max(2, int(round(math.log2(max(2, n_cols)))))))
        rank_a = int(base.get("matrix_rank", min(m_rows, n_cols)))
        s_min = float(base.get("sigma_min", 0.5))
        s_max = float(base.get("sigma_max", 1.5))
        kappa = float(base.get("condition_number", s_max / max(1e-15, s_min)))
        frob_norm = float(s_max * base.get("frobenius_over_spectral", math.sqrt(float(rank_a))))
        frob_over_spec = float(base.get("frobenius_over_spectral", math.sqrt(float(rank_a))))
        label = str(base.get("canonical_name", f"parametric_linear_system_{m_rows}x{n_cols}"))

    out_spec: dict[str, Any] = {
        "label": label,
        "matrix_family": fam,
        "problem_type": pt,
        "matrix_function": m_func,
        "num_rows": m_rows,
        "num_cols": n_cols,
        "max_dim": max(m_rows, n_cols),
        "matrix_a": a_arr,
        "rhs_b": b_arr,
        "probe_c": c_arr,
        "observable": obs_spec,
        "max_sparsity": sparsity_s,
        "is_square": m_rows == n_cols,
        "is_hermitian": is_herm,
        "is_positive_definite": is_pd,
        "matrix_rank": rank_a,
        "is_full_rank": rank_a == min(m_rows, n_cols),
        "sigma_min": s_min,
        "sigma_max": s_max,
        "condition_number": kappa,
        "frobenius_norm": frob_norm,
        "frobenius_over_spectral": frob_over_spec,
        "tikhonov_mu": mu_tik,
        "resolvent_shift_z": z_shift,
        "singular_value_cutoff": sv_cut,
        "spai_max_nnz_per_row": spai_nnz,
    }
    if eff_wc0 is not None and eff_wx is not None:
        out_spec["walsh_c0"] = float(eff_wc0)
        out_spec["walsh_x_weights"] = eff_wx
    if eff_circ is not None:
        out_spec["circulant_first_row"] = eff_circ
    for k_closed in (
        "closed_form_quadratic_form",
        "closed_form_solution_norm",
        "closed_form_normalized_trace",
    ):
        if k_closed in base:
            out_spec[k_closed] = base[k_closed]
    return out_spec


def estimate_linear_systems_complexity_profile(
    resolved: dict[str, Any],
    *,
    condition_number: float | None = None,
    max_sparsity: int | None = None,
    frobenius_over_spectral: float | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute concrete & asymptotic query/time/space bounds across HHL `[104]`, Ambainis VTAA `[138]`,
    CKS LCU `[263]`, GSLW QSVT `[433]`, Costa et al. Discrete Adiabatic `[494]`, Wossnig Dense QSVE `[402]`,
    Ta-Shma / Fefferman–Lin Quantum Logspace `[220, 279]`, Classical Conjugate Gradient, and
    CGL / GST / Bakshi–Tang Low-Rank Dequantization `[421, 644, 677, 678]`.
    """
    n_dim = max(2, int(resolved["max_dim"]))
    s_spar = max(1, int(max_sparsity if max_sparsity is not None else resolved["max_sparsity"]))
    kappa = max(1.0, float(condition_number if condition_number is not None else resolved["condition_number"]))
    frob_ratio = max(1.0, float(frobenius_over_spectral if frobenius_over_spectral is not None else resolved["frobenius_over_spectral"]))
    eps = max(1e-12, float(error_budget))
    log_n = max(1.0, math.log2(n_dim))
    log_k = max(1.0, math.log2(max(2.0, kappa)))
    log_inv_eps = max(1.0, math.log(max(2.0, 1.0 / eps)))

    # 1. HHL [Zoo #104]: O~(s^2 * kappa^2 * log(N) / eps)
    hhl_time_est = float((s_spar ** 2) * (kappa ** 2) * log_n / eps)
    # 2. Ambainis VTAA [Zoo #138]: O~(s * kappa * log^3(kappa) * log(N) / eps^3)
    vtaa_time_est = float(s_spar * kappa * (log_k ** 3) * log_n / (eps ** 3))
    # 3. Childs, Kothari & Somma [Zoo #263] & GSLW QSVT [Zoo #433]: O(s * kappa * log(kappa / eps) * log(N))
    cks_qsvt_queries = float(s_spar * kappa * math.log(max(2.0, kappa / eps)))
    # 4. Costa, An, Sanders, Su, Babbush & Berry [Zoo #494]: Strictly Optimal O(s * kappa * log(1 / eps))!
    costa_optimal_queries = float(s_spar * kappa * log_inv_eps)
    # 5. Wossnig, Zhao & Prakash [Zoo #402] Dense QSVE: O~(kappa * (||A||_F / ||A||_2) * log(N) / eps)
    wossnig_dense_qsve_time = float(kappa * frob_ratio * log_n / eps)
    # 6. Ta-Shma [Zoo #220] & Fefferman-Lin [Zoo #279] Quantum Logspace vs Classical NC^2 Space:
    quantum_bql_space_qubits = int(math.ceil(log_n) + math.ceil(math.log2(max(2.0, kappa / eps))) + 3)
    classical_nc2_space_bits = int(math.ceil((log_n ** 2)))
    # 7. Classical Conjugate Gradient [Shewchuk]: O(N * s * sqrt(kappa) * log(1/eps)) if HPD else O(N * s * kappa * log(1/eps))
    cg_kappa_factor = math.sqrt(kappa) if resolved.get("is_positive_definite", False) else kappa
    classical_cg_ops = float(n_dim * s_spar * cg_kappa_factor * log_inv_eps)
    # 8. Classical Low-Rank Dequantization [Gilyen-Song-Tang [644]; Bakshi-Tang [677]; CGL [678]]:
    #    Polylog(N) in dimension ONLY when ||A||_F / ||A||_2 = O(1), with poly(||A||_F/||A||_2, kappa, 1/eps) overhead!
    classical_dequantized_ops = float((frob_ratio ** 6) * (kappa ** 6) * log_n / (eps ** 4))

    is_sparse_regime = s_spar <= max(12, int(4.0 * log_n))
    is_well_cond = kappa <= max(25.0, (log_n ** 2))
    is_high_rank = frob_ratio >= max(2.5, 0.25 * math.sqrt(min(float(n_dim), 1024.0)))
    low_rank_deq = bool(n_dim >= 16 and frob_ratio <= 3.0)

    return {
        "matrix_dimension_n": n_dim,
        "row_sparsity_s": s_spar,
        "effective_condition_number_kappa": kappa,
        "frobenius_to_spectral_ratio": frob_ratio,
        "quantum_bql_space_qubits": quantum_bql_space_qubits,
        "classical_nc2_log2_space_bits": classical_nc2_space_bits,
        "hhl09_time_estimate": hhl_time_est,
        "ambainis_vtaa_time_estimate": vtaa_time_est,
        "cks_qsvt_query_estimate": cks_qsvt_queries,
        "costa_optimal_adiabatic_query_estimate": costa_optimal_queries,
        "wossnig_dense_qsve_time_estimate": wossnig_dense_qsve_time,
        "classical_conjugate_gradient_ops": classical_cg_ops,
        "classical_low_rank_dequantized_ops": classical_dequantized_ops,
        "in_superpolynomial_bqp_speedup_regime": bool(n_dim >= 16 and is_sparse_regime and is_well_cond and is_high_rank),
        "vulnerable_to_low_rank_dequantization": low_rank_deq,
    }


def analyze_linear_systems(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    matrix_function: str | None = None,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    observable: Any = None,
    walsh_c0: float | None = None,
    walsh_x_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[float] | None = None,
    tikhonov_mu: float | None = None,
    resolvent_shift_z: float | None = None,
    singular_value_cutoff: float = 1e-8,
    spai_max_nnz_per_row: int = 2,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Comprehensive algebraic, spectral, Moore–Penrose, SPAI-preconditioning, and
    quantum-vs-dequantized complexity analyzer for *Linear Systems* (`linear_systems`).

    - Evaluates exact $f(A)\\mathbf{b}$ (`inverse`, `moore_penrose`, `tikhonov_ridge`, `shifted_resolvent`,
      `inverse_square_root`), normalized solution expectation $\\langle x | M | x \\rangle$, bilinear
      overlap $\\langle c | f(A) | b \\rangle$, solution norm $\\|f(A)\\mathbf{b}\\|_2$, and normalized trace $\\frac{1}{N}\\mathrm{Tr}(f(A))$.
    - Certifies **Moore–Penrose Four Penrose Axioms**, **Jordan–Wielandt Hermitian Dilation**,
      **Kantorovich Quadratic Bound**, **Residual Conditioning Inequality**, and
      **Clader–Jacobs–Sprouse `[249]` Frobenius-Optimal SPAI Preconditioning** ($\\kappa(M A) \\ll \\kappa(A)$).
    - Scales analytically to **$N = 2^{50} > 10^{15}$ dimensions** on Walsh–Hadamard / screened
      elliptic operators (in $\\mathcal{O}(q)$ time) and $N = 10^6+$ PDE grids while diagnosing
      Aaronson's fine-print criteria `[246]` and low-rank classical dequantization `[421, 644, 677, 678]`.
    """
    from tqg.algorithms.optimization_numerics_ml.linear_systems.common import (
        evaluate_linear_system_exact,
        evaluate_parametric_linear_system_exact,
    )

    resolved = resolve_linear_systems_specification(
        instance,
        problem_type=problem_type,
        matrix_function=matrix_function,
        matrix_a=matrix_a,
        rhs_b=rhs_b,
        probe_c=probe_c,
        observable=observable,
        walsh_c0=walsh_c0,
        walsh_x_weights=walsh_x_weights,
        circulant_first_row=circulant_first_row,
        tikhonov_mu=tikhonov_mu,
        resolvent_shift_z=resolvent_shift_z,
        singular_value_cutoff=singular_value_cutoff,
        spai_max_nnz_per_row=spai_max_nnz_per_row,
    )

    if resolved["matrix_a"] is not None:
        exact_info = evaluate_linear_system_exact(resolved)
        exact_available = True
    else:
        exact_info = evaluate_parametric_linear_system_exact(resolved)
        exact_available = "closed_form_quadratic_form" in resolved

    comp = estimate_linear_systems_complexity_profile(
        resolved,
        condition_number=exact_info.get("condition_number", resolved["condition_number"]),
        max_sparsity=resolved["max_sparsity"],
        frobenius_over_spectral=resolved["frobenius_over_spectral"],
        error_budget=error_budget,
    )

    return {
        "label": resolved["label"],
        "matrix_family": resolved["matrix_family"],
        "problem_type": resolved["problem_type"],
        "matrix_function": resolved["matrix_function"],
        "num_rows": resolved["num_rows"],
        "num_cols": resolved["num_cols"],
        "max_sparsity": resolved["max_sparsity"],
        "is_hermitian": resolved["is_hermitian"],
        "is_positive_definite": resolved["is_positive_definite"],
        "matrix_rank": resolved["matrix_rank"],
        "is_full_rank": resolved["is_full_rank"],
        "exact_available": exact_available,
        **exact_info,
        "complexity": comp,
    }
