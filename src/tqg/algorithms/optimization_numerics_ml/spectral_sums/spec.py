"""Typed problem parameters, hyperparameters, matrix/graph preset builders, complexity
profiles, and scalable spectral-sum analyzer for *Estimating Determinants and Other
Spectral Sums* (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).

Synthesizes the Quantum Algorithm Zoo entry *Estimating Determinants and Other Spectral
Sums* (`Optimization, Numerics, and Machine Learning`, speedup: `Superpolynomial`) and
its foundational quantum linear-algebra and spectral-estimation references:
1. **Giovannetti, Lloyd & Maccone Quantum Spectral Sampling for Log-Determinants and
   Spectral Sums** (`[Zoo #528]`, `arXiv:2504.11049`): prepares a purified maximally mixed
   state $\\rho = I_N / N$ ($N = 2^n$) and applies sparse Hamiltonian simulation `[12, 245, 294]`
   inside Quantum Phase Estimation to sample eigenvalues $\\lambda_j$ uniformly with
   probability $1/N$, estimating $\\ln \\det(A) = \\sum_{j=1}^N \\ln \\lambda_j$ and general
   spectral sums $\\sum_{j=1}^N f(\\lambda_j)$ in $\\mathcal{O}(\\kappa s^2 \\Delta_f^2 / (|\\mu_f|^3 \\epsilon^3) \\log N)$
   gates — exponentially faster in $N$ than $\\Omega(N)$ classical stochastic trace estimators.
2. **Luongo & Shao Block-Encoded QSVT & Quantum Amplitude Estimation for Spectral Sums**
   (`[Zoo #527]`, *Proc. AAAI* 40(29):24178–24188, 2026; `arXiv:2011.06475`): combines
   Quantum Singular Value Transformation `[433]` polynomial approximations with purified
   quantum trace estimation and Quantum Amplitude Estimation `[18]` to achieve $\\mathcal{O}(\\epsilon^{-1})$
   precision scaling for:
   - **Log-determinant** $\\ln \\det(A)$ in $\\widetilde{\\mathcal{O}}(\\alpha \\kappa / \\epsilon)$ queries (Theorem 3.3);
   - **Schatten $p$-norms** $\\|A\\|_p = (\\sum_j \\sigma_j^p)^{1/p}$ for general rectangular matrices (Theorems 3.4–3.5);
   - **Von Neumann entropy** $H_{\\mathrm{vN}}(\\rho) = -\\mathrm{Tr}(\\rho \\ln \\rho)$ of PSD / Laplacian states (Theorem 3.6);
   - **Trace of the inverse** $\\mathrm{Tr}(A^{-1})$ in $\\widetilde{\\mathcal{O}}(\\alpha \\kappa^2 / \\epsilon)$ queries (Theorem 3.7);
   - **Spectral graph invariants**: Kirchhoff spanning-tree counts $\\tau(G) = \\det(\\mathcal{L}_G(i|i))$
     (Corollary 4.3) and undirected triangle counts $\\Delta(G) = \\frac{1}{6}\\mathrm{Tr}(A_G^3)$ (Corollaries 4.1–4.2).
3. **Mercator Power-Series LCU, Schwinger–Frullani Proper-Time Heat-Kernel Integrals,
   Jordan–Wielandt Non-Hermitian Singular-Value Dilations, $\\mathsf{DQC1}$ Purified Traces,
   and Zero-Toffoli Walsh–Hadamard / Circulant $\\mathrm{QFT}_N$ Diagonalizers** (`[104, 244, 263, 307, 382, 566]`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "estimating_determinants_and_other_spectral_sums"
SHORT_ALGO_SLUG = "spectral_sums"

SpectralSumProblemType = Literal[
    "log_determinant",
    "trace_inverse",
    "von_neumann_entropy",
    "schatten_p_norm",
    "exponential_partition_trace",
    "spanning_tree_log_count",
    "triangle_count_trace",
    "dqc1_characteristic_trace",
]

SpectralSumSynthesisMethod = Literal[
    "auto",
    "glm_quantum_spectral_sampling_qpe",
    "luongo_shao_qsvt_chebyshev_trace",
    "mercator_taylor_logdet_lcu",
    "schwinger_frullani_heat_kernel_lchs",
    "dqc1_purified_spectral_trace",
    "jordan_wielandt_schatten_singular_qsvt",
    "kirchhoff_laplacian_minor_logdet",
    "von_neumann_entropy_chebyshev_qsvt",
    "walsh_circulant_fourier_logdet",
    "coherent_qae_spectral_sum",
    "semiclassical_spectral_sum_interferometer",
]


def _walsh_hadamard_matrix(n_qubits: int) -> np.ndarray:
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float) / math.sqrt(2.0)
    out = h1
    for _ in range(n_qubits - 1):
        out = np.kron(out, h1)
    return out


def _hypercube_adjacency_and_laplacian(dim_q: int) -> tuple[np.ndarray, np.ndarray]:
    n_v = 1 << dim_q
    adj = np.zeros((n_v, n_v), dtype=float)
    lap = np.zeros((n_v, n_v), dtype=float)
    for u in range(n_v):
        for b in range(dim_q):
            v = u ^ (1 << b)
            if u < v:
                adj[u, v] = 1.0
                adj[v, u] = 1.0
                lap[u, u] += 1.0
                lap[v, v] += 1.0
                lap[u, v] -= 1.0
                lap[v, u] -= 1.0
    return adj, lap


def _build_named_presets() -> dict[str, dict[str, Any]]:
    h2 = _walsh_hadamard_matrix(2)
    # 1. Dyadic SPD 4x4: H^{\otimes 2} diag(0.25, 0.5, 0.75, 1.0) H^{\otimes 2}
    # Eigenvalues {1/4, 2/4, 3/4, 4/4} -> det(A) = 24 / 256 = 3 / 32, exact on 3-bit QPE with scale = 2.0!
    glm_dyadic_mat = h2 @ np.diag([0.25, 0.50, 0.75, 1.00]) @ h2

    # 2. Luongo-Shao 1D Poisson tridiagonal SPD 4x4: det = 55, ln(det) = ln(55)
    poisson_4 = np.array(
        [
            [3.0, -1.0, 0.0, 0.0],
            [-1.0, 3.0, -1.0, 0.0],
            [0.0, -1.0, 3.0, -1.0],
            [0.0, 0.0, -1.0, 3.0],
        ],
        dtype=float,
    )

    # 3. Walsh-Hadamard Z_2^2 SPD: 2.5 I - 0.4 X_0 - 0.6 X_1 + 0.2 X_0 X_1
    # Eigenvalues: 2.5 +- 0.4 +- 0.6 + 0.2*(+-1)*(+-1) -> {1.7, 2.1, 2.5, 3.7}
    walsh_4 = h2 @ np.diag([1.7, 2.5, 2.1, 3.7]) @ h2

    # 4. Symmetric Circulant Toeplitz 4x4 with first row [3.0, -0.5, 0.25, -0.5]
    # QFT_4 eigenvalues: {2.25, 2.75, 2.75, 4.25}
    circ_row = [3.0, -0.5, 0.25, -0.5]
    circ_4 = np.array([[circ_row[(j - i) % 4] for j in range(4)] for i in range(4)], dtype=float)

    # 5. Regularized Hilbert SPD 4x4: H_4 + 0.05 I_4 (moderately ill-conditioned SPD)
    hilb_4 = np.array([[1.0 / (i + j + 1.0) for j in range(4)] for i in range(4)], dtype=float) + 0.05 * np.eye(4)

    # 6. Non-Hermitian nonsingular 4x4 matrix B (real asymmetric with negative determinant & complex eigenvalues)
    nonherm_4 = np.array(
        [
            [2.2, 0.8, -0.3, 0.0],
            [-0.6, 1.9, 0.5, -0.2],
            [0.2, -0.4, 1.6, 0.7],
            [0.0, 0.3, -0.5, -1.8],
        ],
        dtype=float,
    )

    # 7. Tall rectangular 4x2 matrix for Schatten p-norm & Gram log-det
    rect_4x2 = np.array(
        [
            [1.5, 0.3],
            [-0.4, 1.2],
            [0.6, -0.5],
            [0.2, 0.8],
        ],
        dtype=float,
    )

    # 8. Unnormalized PSD density / graph-thermal operator 4x4 for Von Neumann entropy
    vn_psd_4 = np.array(
        [
            [1.8, -0.4, -0.2, 0.0],
            [-0.4, 1.4, -0.3, -0.1],
            [-0.2, -0.3, 1.1, -0.2],
            [0.0, -0.1, -0.2, 0.7],
        ],
        dtype=float,
    )

    # 9. Stiffness Green's SPD matrix 4x4 for Tr(A^{-1})
    green_4 = np.array(
        [
            [2.6, -0.7, -0.2, 0.0],
            [-0.7, 2.4, -0.5, -0.2],
            [-0.2, -0.5, 2.2, -0.6],
            [0.0, -0.2, -0.6, 2.0],
        ],
        dtype=float,
    )

    # 10. 3D Hypercube Q_3 (8 vertices, 12 edges): exact spanning trees tau(Q_3) = 384!
    adj_q3, lap_q3 = _hypercube_adjacency_and_laplacian(3)

    # 11. Complete graph K_4 (4 vertices, 6 edges): exact triangles = 4, spanning trees = 4^2 = 16!
    adj_k4 = np.ones((4, 4), dtype=float) - np.eye(4, dtype=float)
    lap_k4 = 4.0 * np.eye(4, dtype=float) - np.ones((4, 4), dtype=float)

    # 12. Shifted Ising/Heisenberg local Hamiltonian 4x4 for exponential partition trace Tr(e^{-beta A})
    heat_4 = np.array(
        [
            [2.4, -0.3, -0.3, 0.0],
            [-0.3, 1.6, -0.5, -0.3],
            [-0.3, -0.5, 1.6, -0.3],
            [0.0, -0.3, -0.3, 2.4],
        ],
        dtype=float,
    )

    return {
        "glm_dyadic_spd_4": {
            "canonical_name": "glm_dyadic_spd_4x4",
            "matrix_family": "walsh_hadamard_spd",
            "default_problem_type": "log_determinant",
            "matrix": glm_dyadic_mat,
            "walsh_eigenvalues": [0.25, 0.50, 0.75, 1.00],
            "row_sparsity": 4,
            "qpe_reference_scale": 2.0,
        },
        "luongo_shao_tridiagonal_spd_4": {
            "canonical_name": "luongo_shao_tridiagonal_spd_4x4",
            "matrix_family": "sparse_spd",
            "default_problem_type": "log_determinant",
            "matrix": poisson_4,
            "row_sparsity": 3,
        },
        "walsh_hadamard_z2_spd_4": {
            "canonical_name": "walsh_hadamard_z2_spd_4x4",
            "matrix_family": "walsh_hadamard_spd",
            "default_problem_type": "log_determinant",
            "matrix": walsh_4,
            "walsh_eigenvalues": [1.7, 2.5, 2.1, 3.7],
            "row_sparsity": 4,
        },
        "circulant_periodic_toeplitz_4": {
            "canonical_name": "circulant_periodic_toeplitz_4x4",
            "matrix_family": "circulant_spd",
            "default_problem_type": "log_determinant",
            "matrix": circ_4,
            "circulant_first_row": circ_row,
            "row_sparsity": 4,
        },
        "ill_conditioned_hilbert_spd_4": {
            "canonical_name": "regularized_hilbert_spd_4x4",
            "matrix_family": "ill_conditioned_spd",
            "default_problem_type": "log_determinant",
            "matrix": hilb_4,
            "row_sparsity": 4,
        },
        "nonhermitian_nonsingular_4": {
            "canonical_name": "nonhermitian_asymmetric_4x4",
            "matrix_family": "nonhermitian_general",
            "default_problem_type": "log_determinant",
            "matrix": nonherm_4,
            "row_sparsity": 3,
        },
        "rectangular_tall_singular_4x2": {
            "canonical_name": "rectangular_tall_4x2",
            "matrix_family": "rectangular_general",
            "default_problem_type": "schatten_p_norm",
            "matrix": rect_4x2,
            "schatten_p": 3.0,
            "row_sparsity": 2,
        },
        "von_neumann_gibbs_density_4": {
            "canonical_name": "von_neumann_psd_operator_4x4",
            "matrix_family": "psd_density",
            "default_problem_type": "von_neumann_entropy",
            "matrix": vn_psd_4,
            "row_sparsity": 4,
        },
        "trace_inverse_green_spd_4": {
            "canonical_name": "green_stiffness_spd_4x4",
            "matrix_family": "sparse_spd",
            "default_problem_type": "trace_inverse",
            "matrix": green_4,
            "row_sparsity": 3,
        },
        "kirchhoff_cube_q3_spanning_trees_8": {
            "canonical_name": "kirchhoff_hypercube_q3_8v_12e",
            "matrix_family": "graph_laplacian",
            "default_problem_type": "spanning_tree_log_count",
            "matrix": lap_q3,
            "adjacency_matrix": adj_q3,
            "row_sparsity": 4,
        },
        "complete_k4_triangles_and_trees_4": {
            "canonical_name": "complete_k4_graph_4v_6e",
            "matrix_family": "graph_adjacency",
            "default_problem_type": "triangle_count_trace",
            "matrix": adj_k4,
            "adjacency_matrix": adj_k4,
            "laplacian_matrix": lap_k4,
            "row_sparsity": 3,
        },
        "schwinger_heat_partition_4": {
            "canonical_name": "schwinger_local_hamiltonian_4x4",
            "matrix_family": "sparse_spd",
            "default_problem_type": "exponential_partition_trace",
            "matrix": heat_4,
            "inverse_temperature_beta": 0.6,
            "row_sparsity": 3,
        },
    }


_NAMED_SPECTRAL_SUM_INSTANCES: dict[str, dict[str, Any]] = _build_named_presets()


def _parse_parametric_spectral_instance(key: str) -> dict[str, Any] | None:
    """Parse analytically scalable spectral-sum families up to $N = 2^{60} > 10^{18}$ without
    allocating dense $N \\times N$ arrays when $N > 64$.
    """
    # 1. hypercube_spd_q<n> or walsh_z2_spd_q<n>: A = (1 + n) I_{2^n} - A_{Q_n} = I_{2^n} + L_{Q_n}
    # Eigenvalues: 1 + 2k with multiplicity C(n, k) for k = 0..n (strictly SPD, lambda_min=1, lambda_max=1+2n, sparsity=n+1)!
    m_hc = re.fullmatch(r"(?:hypercube_spd|walsh_z2_spd)_q(\d+)", key)
    if m_hc:
        q_dim = max(1, int(m_hc.group(1)))
        n_dim = 1 << q_dim
        spec: dict[str, Any] = {
            "canonical_name": f"hypercube_spd_q{q_dim}_{n_dim}d",
            "matrix_family": "parametric_hypercube_spd",
            "default_problem_type": "log_determinant",
            "dimension_n": n_dim,
            "dimension_m": n_dim,
            "hypercube_dim_q": q_dim,
            "mass_shift_mu": 1.0,
            "row_sparsity": q_dim + 1,
            "lambda_min": 1.0,
            "lambda_max": float(1 + 2 * q_dim),
        }
        if q_dim <= 5:
            _, lap_q = _hypercube_adjacency_and_laplacian(q_dim)
            spec["matrix"] = np.eye(n_dim, dtype=float) + lap_q
            spec["walsh_eigenvalues"] = [1.0 + 2.0 * int(x.bit_count()) for x in range(n_dim)]
        return spec

    # 2. hypercube_spanning_trees_q<n>: Kirchhoff spanning trees on Q_n (N = 2^n vertices, degree n)
    # Exact eigenvalues of L_{Q_n}: 2k with multiplicity C(n, k) for k = 1..n -> ln tau(Q_n) = -n ln 2 + sum_{k=1}^n C(n, k) ln(2k)!
    m_ht = re.fullmatch(r"hypercube_spanning_trees_q(\d+)", key)
    if m_ht:
        q_dim = max(1, int(m_ht.group(1)))
        n_dim = 1 << q_dim
        spec = {
            "canonical_name": f"hypercube_spanning_trees_q{q_dim}_{n_dim}v",
            "matrix_family": "parametric_hypercube_laplacian",
            "default_problem_type": "spanning_tree_log_count",
            "dimension_n": n_dim,
            "dimension_m": n_dim,
            "hypercube_dim_q": q_dim,
            "row_sparsity": q_dim + 1,
            "lambda_min": 2.0,
            "lambda_max": float(2 * q_dim),
        }
        if q_dim <= 5:
            adj_q, lap_q = _hypercube_adjacency_and_laplacian(q_dim)
            spec["matrix"] = lap_q
            spec["adjacency_matrix"] = adj_q
        return spec

    # 3. poisson_1d_spd_<N>: Tridiagonal 2 I_N - T_path -> exact det(A) = N + 1, eigenvalues 2 - 2 cos(k pi / (N + 1))!
    m_po = re.fullmatch(r"poisson_1d_spd_(\d+)", key)
    if m_po:
        n_dim = max(2, int(m_po.group(1)))
        l_min = 4.0 * (math.sin(0.5 * math.pi / (n_dim + 1)) ** 2)
        l_max = 4.0 * (math.cos(0.5 * math.pi / (n_dim + 1)) ** 2)
        spec = {
            "canonical_name": f"poisson_1d_dirichlet_spd_{n_dim}d",
            "matrix_family": "parametric_poisson_1d",
            "default_problem_type": "log_determinant",
            "dimension_n": n_dim,
            "dimension_m": n_dim,
            "row_sparsity": 3,
            "lambda_min": l_min,
            "lambda_max": l_max,
        }
        if n_dim <= 64:
            mat = 2.0 * np.eye(n_dim, dtype=float)
            for idx in range(n_dim - 1):
                mat[idx, idx + 1] = -1.0
                mat[idx + 1, idx] = -1.0
            spec["matrix"] = mat
        return spec

    # 4. complete_graph_k<N>: Complete graph K_N -> Cayley spanning trees tau(K_N) = N^{N-2}, triangles C(N, 3)!
    m_kn = re.fullmatch(r"complete_graph_k(\d+)", key)
    if m_kn:
        n_dim = max(3, int(m_kn.group(1)))
        spec = {
            "canonical_name": f"complete_graph_k{n_dim}",
            "matrix_family": "parametric_complete_graph",
            "default_problem_type": "spanning_tree_log_count",
            "dimension_n": n_dim,
            "dimension_m": n_dim,
            "row_sparsity": n_dim,
            "lambda_min": float(n_dim),
            "lambda_max": float(n_dim),
        }
        if n_dim <= 64:
            adj_k = np.ones((n_dim, n_dim), dtype=float) - np.eye(n_dim, dtype=float)
            lap_k = float(n_dim) * np.eye(n_dim, dtype=float) - np.ones((n_dim, n_dim), dtype=float)
            spec["matrix"] = lap_k
            spec["adjacency_matrix"] = adj_k
            spec["laplacian_matrix"] = lap_k
        return spec

    return None


@dataclass(frozen=True)
class SpectralSumsParams:
    """Problem specification parameters for *Estimating Determinants and Other Spectral Sums*."""

    instance: Any = "glm_dyadic_spd_4"
    problem_type: SpectralSumProblemType | None = None
    matrix: Any = None
    adjacency_matrix: Any = None
    dimension_n: int | None = None
    row_sparsity: int | None = None
    schatten_p: float | None = None
    inverse_temperature_beta: float | None = None
    mass_shift_mu: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpectralSumsParams":
        raw_ang = data.get("evaluation_angle")
        parsed_ang: float | sp.Basic | None
        if raw_ang is None:
            parsed_ang = None
        elif isinstance(raw_ang, sp.Basic):
            parsed_ang = raw_ang
        elif isinstance(raw_ang, str):
            try:
                parsed_ang = float(raw_ang)
            except ValueError:
                parsed_ang = sp.sympify(raw_ang)
        else:
            parsed_ang = float(raw_ang)

        return cls(
            instance=data.get("instance", "glm_dyadic_spd_4"),
            problem_type=data.get("problem_type"),
            matrix=data.get("matrix"),
            adjacency_matrix=data.get("adjacency_matrix"),
            dimension_n=int(data["dimension_n"]) if data.get("dimension_n") is not None else None,
            row_sparsity=int(data["row_sparsity"]) if data.get("row_sparsity") is not None else None,
            schatten_p=float(data["schatten_p"]) if data.get("schatten_p") is not None else None,
            inverse_temperature_beta=(
                float(data["inverse_temperature_beta"])
                if data.get("inverse_temperature_beta") is not None
                else None
            ),
            mass_shift_mu=float(data["mass_shift_mu"]) if data.get("mass_shift_mu") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "dqc1_probe")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class SpectralSumsHyperparams:
    """Compilation and algorithmic tuning hyperparameters for *Estimating Determinants and Other Spectral Sums*."""

    method: SpectralSumSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qpe_precision_bits: int = 4
    chebyshev_degree: int | None = None
    mercator_order_k: int = 12
    frullani_quadrature_nodes: int = 14
    qae_precision_bits: int = 4
    tapered_qpe_window: bool = False
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpectralSumsHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            qpe_precision_bits=int(data.get("qpe_precision_bits", 4)),
            chebyshev_degree=int(data["chebyshev_degree"]) if data.get("chebyshev_degree") is not None else None,
            mercator_order_k=int(data.get("mercator_order_k", 12)),
            frullani_quadrature_nodes=int(data.get("frullani_quadrature_nodes", 14)),
            qae_precision_bits=int(data.get("qae_precision_bits", 4)),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", False)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_spectral_sums_specification(
    instance: Any = "glm_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    matrix: Any = None,
    adjacency_matrix: Any = None,
    dimension_n: int | None = None,
    row_sparsity: int | None = None,
    schatten_p: float | None = None,
    inverse_temperature_beta: float | None = None,
    mass_shift_mu: float | None = None,
) -> dict[str, Any]:
    """Resolve named presets, parametric high-scale families, PauliHamiltonians, or explicit
    dense/sparse matrices into a normalized spectral-sum specification.
    """
    from tqg.core.operators import PauliHamiltonian

    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, (list, tuple, np.ndarray)) or isinstance(instance, PauliHamiltonian):
        matrix = instance if matrix is None else matrix
    elif isinstance(instance, (int, float)) and not isinstance(instance, bool):
        dimension_n = int(instance) if dimension_n is None else dimension_n
        base = _parse_parametric_spectral_instance(f"poisson_1d_spd_{max(2, int(dimension_n))}") or {}
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_SPECTRAL_SUM_INSTANCES:
            base = dict(_NAMED_SPECTRAL_SUM_INSTANCES[key])
        else:
            parsed = _parse_parametric_spectral_instance(key)
            if parsed is not None:
                base = parsed
            else:
                raise ValueError(
                    f"Unknown Spectral Sums instance '{instance}'. "
                    f"Available presets: {sorted(_NAMED_SPECTRAL_SUM_INSTANCES.keys())} "
                    f"(plus parametric 'hypercube_spd_q<n>', 'walsh_z2_spd_q<n>', "
                    f"'hypercube_spanning_trees_q<n>', 'poisson_1d_spd_<N>', 'complete_graph_k<N>')."
                )

    raw_mat = matrix if matrix is not None else base.get("matrix")
    mat_arr: np.ndarray | None = None
    if raw_mat is not None:
        if isinstance(raw_mat, PauliHamiltonian) or (isinstance(raw_mat, dict) and not isinstance(instance, dict)):
            mat_arr = np.asarray(PauliHamiltonian.from_any(raw_mat).to_matrix(), dtype=np.complex128)
        else:
            mat_arr = np.asarray(raw_mat, dtype=np.complex128)
            if mat_arr.ndim != 2 or mat_arr.shape[0] < 1 or mat_arr.shape[1] < 1:
                raise ValueError(f"Spectral sum matrix must be a non-empty 2D array; got shape {mat_arr.shape}.")

    raw_adj = adjacency_matrix if adjacency_matrix is not None else base.get("adjacency_matrix")
    adj_arr: np.ndarray | None = np.asarray(raw_adj, dtype=np.complex128) if raw_adj is not None else None
    lap_arr: np.ndarray | None = (
        np.asarray(base["laplacian_matrix"], dtype=np.complex128)
        if base.get("laplacian_matrix") is not None
        else None
    )

    if mass_shift_mu is not None and base.get("matrix_family") == "parametric_hypercube_spd":
        mu_val = float(mass_shift_mu)
        if mu_val <= 0.0:
            raise ValueError(f"mass_shift_mu must be strictly positive for SPD hypercube; got {mu_val}.")
        base["mass_shift_mu"] = mu_val
        q_hc = int(base["hypercube_dim_q"])
        base["lambda_min"] = mu_val
        base["lambda_max"] = mu_val + 2.0 * q_hc
        if mat_arr is not None and matrix is None:
            _, lap_q = _hypercube_adjacency_and_laplacian(q_hc)
            mat_arr = (mu_val * np.eye(1 << q_hc, dtype=float) + lap_q).astype(np.complex128)
            base["walsh_eigenvalues"] = [mu_val + 2.0 * int(x.bit_count()) for x in range(1 << q_hc)]
    elif mass_shift_mu is not None and mat_arr is not None and mat_arr.shape[0] == mat_arr.shape[1]:
        mat_arr = mat_arr + float(mass_shift_mu) * np.eye(mat_arr.shape[0], dtype=np.complex128)

    pt = str(problem_type or base.get("default_problem_type", "log_determinant"))
    valid_pts = {
        "log_determinant",
        "trace_inverse",
        "von_neumann_entropy",
        "schatten_p_norm",
        "exponential_partition_trace",
        "spanning_tree_log_count",
        "triangle_count_trace",
        "dqc1_characteristic_trace",
    }
    if pt not in valid_pts:
        raise ValueError(f"Unsupported problem_type='{pt}'. Valid options: {sorted(valid_pts)}.")

    p_val = float(schatten_p if schatten_p is not None else base.get("schatten_p", 2.0))
    if p_val <= 0.0:
        raise ValueError(f"Schatten norm exponent schatten_p must be strictly positive; got {p_val}.")

    beta_val = float(
        inverse_temperature_beta
        if inverse_temperature_beta is not None
        else base.get("inverse_temperature_beta", 0.5)
    )

    if mat_arr is not None:
        m_rows, n_cols = int(mat_arr.shape[0]), int(mat_arr.shape[1])
        is_square = m_rows == n_cols
        is_herm = bool(is_square and np.allclose(mat_arr, mat_arr.conj().T, atol=1e-11))
        nnz_per_row = int(np.max(np.sum(np.abs(mat_arr) > 1e-13, axis=1)))
        s_eff = int(row_sparsity) if row_sparsity is not None else max(1, int(base.get("row_sparsity", nnz_per_row)))
        fam = str(
            base.get(
                "matrix_family",
                "rectangular_general"
                if not is_square
                else ("sparse_spd" if is_herm else "nonhermitian_general"),
            )
        )
    else:
        n_cols = int(dimension_n if dimension_n is not None else base.get("dimension_n", 16))
        m_rows = int(base.get("dimension_m", n_cols))
        is_square = m_rows == n_cols
        is_herm = True
        s_eff = int(row_sparsity if row_sparsity is not None else base.get("row_sparsity", 3))
        fam = str(base.get("matrix_family", "parametric_poisson_1d"))

    if pt in ("spanning_tree_log_count", "triangle_count_trace") and not is_square:
        raise ValueError(f"Graph spectral problem_type='{pt}' requires a square matrix; got {m_rows}x{n_cols}.")

    # Auto-derive graph adjacency / Laplacian when switching between spanning_tree_log_count & triangle_count_trace
    if mat_arr is not None and is_square:
        if pt == "triangle_count_trace" and adj_arr is None:
            # Infer simple/weighted adjacency from Laplacian (off-diagonals <= 0, row sums ~ 0) or use mat_arr directly
            off_diag = mat_arr - np.diag(np.diag(mat_arr))
            if np.all(np.real(off_diag) <= 1e-12) and np.allclose(np.sum(mat_arr, axis=1), 0.0, atol=1e-9):
                adj_arr = -off_diag
            else:
                adj_arr = off_diag.copy()
        if pt == "spanning_tree_log_count" and lap_arr is None:
            if np.allclose(np.sum(mat_arr, axis=1), 0.0, atol=1e-9) and np.all(np.real(np.diag(mat_arr)) >= -1e-12):
                lap_arr = mat_arr
            elif adj_arr is not None:
                deg_v = np.sum(adj_arr, axis=1)
                lap_arr = np.diag(deg_v) - adj_arr
            else:
                off_a = np.abs(mat_arr - np.diag(np.diag(mat_arr)))
                lap_arr = np.diag(np.sum(off_a, axis=1)) - off_a

    label = str(base.get("canonical_name", f"custom_spectral_matrix_{m_rows}x{n_cols}"))
    out: dict[str, Any] = {
        "label": label,
        "matrix_family": fam,
        "problem_type": pt,
        "matrix": mat_arr,
        "adjacency_matrix": adj_arr,
        "laplacian_matrix": lap_arr,
        "dimension_m": m_rows,
        "dimension_n": n_cols,
        "is_square": is_square,
        "is_hermitian": is_herm,
        "row_sparsity": max(1, s_eff),
        "schatten_p": p_val,
        "inverse_temperature_beta": beta_val,
    }
    for opt_k in (
        "walsh_eigenvalues",
        "circulant_first_row",
        "qpe_reference_scale",
        "hypercube_dim_q",
        "mass_shift_mu",
        "lambda_min",
        "lambda_max",
    ):
        if opt_k in base:
            out[opt_k] = base[opt_k]
    return out


def estimate_spectral_sums_complexity_profile(
    resolved: dict[str, Any],
    *,
    condition_number: float | None = None,
    spectral_norm: float | None = None,
    normalized_mean_hint: float | None = None,
    spectral_std_hint: float | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute asymptotic and concrete query/gate complexity bounds across Giovannetti–Lloyd–Maccone
    `[528]` QPE spectral sampling, Luongo–Shao `[527]` QSVT + QAE spectral-sum theorems, and
    classical Stochastic Lanczos Quadrature (SLQ) / Chebyshev trace estimators.
    """
    n_dim = max(2, int(max(resolved["dimension_m"], resolved["dimension_n"])))
    s_row = max(1, int(resolved["row_sparsity"]))
    eps = max(1e-12, float(error_budget))
    pt = str(resolved["problem_type"])
    p_norm = float(resolved.get("schatten_p", 2.0))

    l_min = float(resolved.get("lambda_min", 1.0))
    l_max = float(resolved.get("lambda_max", max(2.0, float(s_row))))
    norm_a = float(spectral_norm if spectral_norm is not None else max(1e-9, l_max))
    kappa = float(
        condition_number
        if condition_number is not None
        else max(1.0, l_max / max(1e-12, abs(l_min)))
    )
    kappa = max(1.0, kappa)
    alpha_be = max(norm_a, float(s_row) * norm_a / max(1.0, math.sqrt(s_row)))

    mu_f = max(1e-4, abs(float(normalized_mean_hint)) if normalized_mean_hint is not None else 1.0)
    delta_f = max(1e-4, float(spectral_std_hint) if spectral_std_hint is not None else max(0.25, math.log(max(2.0, kappa))))

    n_qubits = max(1, int(math.ceil(math.log2(max(2, n_dim)))))
    lg_n = max(1.0, math.log2(max(2, n_dim)))

    # 1. Giovannetti, Lloyd & Maccone [Zoo #528] (arXiv:2504.11049) Quantum Spectral Sampling:
    #    N_mc = (2 Delta / (|mu| eps))^2, 2^m = 2 kappa (2 / (|mu| eps) + 1),
    #    Gate count #_LgD = O(16 kappa s^2 Delta^2 / (|mu|^3 eps^3) * log N * log^2(s^2 / eps))
    glm_mc_samples = float(((2.0 * delta_f) / (mu_f * eps)) ** 2)
    glm_qpe_steps = float(2.0 * kappa * (2.0 / (mu_f * eps) + 1.0))
    glm_total_gates = float(
        glm_mc_samples * glm_qpe_steps * (s_row ** 2) * lg_n * (math.log2(max(4.0, (s_row ** 2) / eps)) ** 2)
    )

    # 2. Luongo & Shao [Zoo #527] (arXiv:2011.06475) QSVT + Purified QAE Bounds:
    #    - Theorem 3.3 (Log-det): O~(alpha * kappa / eps * log(log(alpha*kappa)/eps))
    ls_logdet_queries = float(
        (alpha_be / max(1e-9, norm_a)) * kappa / eps * math.log2(max(2.0, math.log2(max(4.0, kappa)) / eps))
    )
    #    - Theorem 3.7 (Trace of A^{-1}): O~(alpha * kappa^2 * log(alpha*kappa/eps) / eps)
    ls_tr_inv_queries = float((alpha_be / max(1e-9, norm_a)) * (kappa ** 2) * math.log2(max(4.0, kappa / eps)) / eps)
    #    - Theorem 3.6 (Von Neumann entropy): O~(N * ||L|| * alpha * kappa / (eps * Tr(L)) * log^2(...))
    #      Note: for well-conditioned density/Laplacian where Tr(L) = Theta(N * ||L|| / kappa), ratio is O(kappa^2 / eps)!
    ls_vn_entropy_queries = float((kappa ** 2) / eps * (math.log2(max(4.0, kappa / eps)) ** 2))
    #    - Theorems 3.4-3.5 (Schatten p-norm): O~(kappa * sqrt(p) / eps) for general p
    ls_schatten_queries = float(kappa * math.sqrt(max(1.0, p_norm)) / eps * math.log2(max(4.0, kappa / eps)))
    #    - Corollary 4.3 (Spanning trees via Kirchhoff minor log-det): O~(N * alpha * d_max / eps) or O~(kappa_lap / eps) on rank-completed Laplacian
    ls_spanning_tree_queries = float(kappa * s_row / eps * math.log2(max(4.0, n_dim / eps)))

    if pt == "trace_inverse":
        active_qsvt_queries = ls_tr_inv_queries
    elif pt == "von_neumann_entropy":
        active_qsvt_queries = ls_vn_entropy_queries
    elif pt == "schatten_p_norm":
        active_qsvt_queries = ls_schatten_queries
    elif pt == "spanning_tree_log_count":
        active_qsvt_queries = ls_spanning_tree_queries
    else:
        active_qsvt_queries = ls_logdet_queries

    # 3. Classical Stochastic Lanczos Quadrature (SLQ) / Hutchinson Chebyshev trace estimator:
    #    O(nnz(A) * sqrt(kappa) * log(1/eps) / eps^2) = Omega(N * s) operations!
    classical_slq_ops = float(n_dim * s_row * math.sqrt(kappa) * math.log2(max(4.0, 1.0 / eps)) / (eps ** 2))

    return {
        "dimension_n": n_dim,
        "system_qubits_n": n_qubits,
        "purified_bell_qubits": 2 * n_qubits,
        "row_sparsity_s": s_row,
        "condition_number_kappa": kappa,
        "block_encoding_alpha": alpha_be,
        "glm_qpe_mc_samples": glm_mc_samples,
        "glm_qpe_grid_size": glm_qpe_steps,
        "glm_spectral_sampling_gates_estimate": glm_total_gates,
        "luongo_shao_logdet_query_estimate": ls_logdet_queries,
        "luongo_shao_trace_inverse_query_estimate": ls_tr_inv_queries,
        "luongo_shao_von_neumann_query_estimate": ls_vn_entropy_queries,
        "luongo_shao_schatten_query_estimate": ls_schatten_queries,
        "luongo_shao_spanning_tree_query_estimate": ls_spanning_tree_queries,
        "active_qsvt_qae_query_estimate": active_qsvt_queries,
        "classical_slq_chebyshev_ops_estimate": classical_slq_ops,
        "in_superpolynomial_speedup_regime": bool(
            n_dim >= 16 and s_row <= max(8, int(2 * lg_n + 2)) and kappa <= max(32.0, (lg_n ** 3))
        ),
    }


def analyze_spectral_sums(
    instance: Any = "glm_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    matrix: Any = None,
    adjacency_matrix: Any = None,
    dimension_n: int | None = None,
    row_sparsity: int | None = None,
    schatten_p: float | None = None,
    inverse_temperature_beta: float | None = None,
    mass_shift_mu: float | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive spectral, determinant, graph-invariant, and quantum-complexity analyzer
    for *Estimating Determinants and Other Spectral Sums* (`spectral_sums`).

    - Computes exact $\\ln \\det(A)$ (and principal complex phase $\\arg \\det(A)$ for non-Hermitian /
      indefinite nonsingular matrices), $\\det(A)$, $\\mathrm{Tr}(A^{-1})$, Von Neumann entropy
      $H_{\\mathrm{vN}}(\\rho)$, Schatten $p$-norms $\\|A\\|_p$, thermal traces $\\mathrm{Tr}(e^{-\\beta A})$,
      Kirchhoff spanning-tree counts $\\tau(G)$, and triangle counts $\\Delta(G) = \\frac{1}{6}\\mathrm{Tr}(A_G^3)$.
    - Certifies **Hadamard's Determinant Inequality**, **AM–GM & HM–AM Jensen Spectral Bounds**,
      **Jacobi's Variational Formula** $\\frac{d}{dt}\\ln\\det(A + tI)\\big|_{t=0} = \\mathrm{Tr}(A^{-1})$,
      and **Kirchhoff's Matrix-Tree Rank-Completion Identity**
      $\\det(\\mathcal{L}_G(0|0)) = \\frac{1}{N}\\det(\\mathcal{L}_G + \\frac{1}{N}\\mathbf{1}\\mathbf{1}^T) = \\tau(G)$.
    - Scales analytically to **$N = 2^{50} > 10^{15}$ dimensions** on parametric hypercube,
      Walsh–Hadamard, 1D Poisson, and complete-graph families without dense $N \\times N$ matrices!
    """
    from tqg.algorithms.optimization_numerics_ml.spectral_sums.common import (
        evaluate_parametric_spectral_sum_exact,
        evaluate_spectral_sum_exact,
    )

    resolved = resolve_spectral_sums_specification(
        instance,
        problem_type=problem_type,
        matrix=matrix,
        adjacency_matrix=adjacency_matrix,
        dimension_n=dimension_n,
        row_sparsity=row_sparsity,
        schatten_p=schatten_p,
        inverse_temperature_beta=inverse_temperature_beta,
        mass_shift_mu=mass_shift_mu,
    )

    if resolved.get("matrix") is None or max(resolved["dimension_m"], resolved["dimension_n"]) > 128:
        exact_info = evaluate_parametric_spectral_sum_exact(resolved)
    else:
        exact_info = evaluate_spectral_sum_exact(resolved)

    comp = estimate_spectral_sums_complexity_profile(
        resolved,
        condition_number=exact_info.get("condition_number"),
        spectral_norm=exact_info.get("spectral_norm"),
        normalized_mean_hint=exact_info.get("normalized_spectral_sum"),
        spectral_std_hint=exact_info.get("spectral_function_std"),
        error_budget=error_budget,
    )
    return {
        "label": resolved["label"],
        "matrix_family": resolved["matrix_family"],
        "problem_type": resolved["problem_type"],
        **exact_info,
        "complexity": comp,
    }
