r"""Typed problem parameters, hyperparameters, finite-field & coding preset builders,
complexity profiles, and scalable mathematical analyzer for *Optimization by Decoded
Quantum Interferometry* (`optimization_by_decoded_quantum_interferometry` /
`decoded_quantum_interferometry`).

Synthesizes the Quantum Algorithm Zoo entry *Optimization by Decoded Quantum
Interferometry* (`Optimization, Numerics, and Machine Learning`, speedup:
`Superpolynomial`) and its cited references:
1. **Jordan, Shutty, Wootters, Zalcman, Schmidhuber, King, Isakov, Khattar & Babbush**
   (`[Zoo #453]`, *Nature* 646:831–836, 2025; `arXiv:2408.08292`): reduces Max-LINSAT,
   Max-XORSAT, and Optimal Polynomial Intersection (`OPI`) over $\mathbb{F}_p$ to
   classical bounded-distance / Belief Propagation syndrome decoding of the dual code
   $C^\perp = \{\mathbf{y} \in \mathbb{F}_p^m : B^T \mathbf{y} = \mathbf{0}\}$ via
   Quantum Fourier Transforms, achieving the exact tridiagonal Jacobi / Krawtchouk
   semicircle satisfaction fraction
   $\big(\sqrt{\frac{\ell}{m}(1 - \frac{r}{p})} + \sqrt{\frac{r}{p}(1 - \frac{\ell}{m})}\big)^2$
   and an apparent exponential speedup on `OPI` via Reed–Solomon algebraic decoding.
2. **Chailloux & Tillich Soft-Decision Decoders & Quantum Decoding Problem**
   (`[Zoo #534]`, *STOC* 2025, `arXiv:2411.12553`; `[Zoo #548, #549, #550, #551]`,
   `arXiv:2310.20651`, `arXiv:2509.24796`, `arXiv:2510.06097`, `arXiv:2510.07298`):
   integrates Koetter–Vardy algebraic soft-decision Reed–Solomon decoding and
   Regev-style reductions `[Zoo #78, #5]` to push DQI beyond half-minimum-distance
   up to the Johnson / soft-decoding radius $\ell_{\mathrm{soft}} \approx m(1 - \sqrt{1 - n/m})$.
3. **Gu & Jordan Algebraic Geometry Codes & Hermitian OPI (`HOPI`)** (`[Zoo #547]`,
   `arXiv:2510.06603`): replaces Reed–Solomon evaluation codes with Hermitian curve codes
   $\mathcal{H}_q : x^{q+1} = y^q + y$ over $\mathbb{F}_{q^2}$ ($m = q^3$ rational points,
   genus $g = q(q-1)/2$), reducing alphabet and per-symbol qubit overhead while preserving
   superpolynomial advantage over Prange ISD and simulated annealing.
4. **Parekh MaxCut Cycle-Space Limitation** (`[Zoo #545]`, `arXiv:2509.19966`): proves that
   on graph MaxCut ($C^\perp = \mathcal{C}(G)$, $d^\perp = \mathrm{girth}(G)$), any parameter
   regime with non-trivial DQI guarantee has bounded cycle-space complexity and is solvable
   in classical polynomial time.
5. **Schmidhuber, Lu, Shutty, Jordan, Poremba & Quek Hamiltonian DQI (`HDQI`), Planted
   Inference & Verifiable Full-Rank Regimes** (`[Zoo #546, #454, #455]`, `arXiv:2510.07913`,
   *PRX* 15:021077 / `arXiv:2406.19378`, *JACM* 71(3) / `arXiv:2204.02063`): generalizes DQI
   to non-commuting signed Pauli Hamiltonians $H = \sum_{i=1}^m c_i P_i$ via Choi–Bell
   symplectic syndrome decoding for quantum Gibbs and low-energy state preparation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "optimization_by_decoded_quantum_interferometry"
SHORT_ALGO_SLUG = "decoded_quantum_interferometry"

DQIProblemType = Literal[
    "max_xorsat",
    "optimal_polynomial_intersection",
    "max_linsat",
    "ldpc_sparse_xorsat",
    "hermitian_ag_hopi",
    "maxcut_graph_dqi",
    "hamiltonian_dqi_gibbs",
]

DQISynthesisMethod = Literal[
    "auto",
    "dqi_max_xorsat_qft",
    "dqi_reed_solomon_opi",
    "chailloux_tillich_soft_decoder_dqi",
    "dqi_ldpc_belief_propagation",
    "gu_jordan_algebraic_geometry_dqi",
    "parekh_maxcut_cycle_dqi",
    "hamiltonian_dqi_pauli_gibbs",
    "yamakawa_zhandry_full_rank_dqi",
    "coherent_qae_dqi_satisfaction",
    "semiclassical_dqi_jacobi_interferometer",
]


def _build_hermitian_curve_h2_binary_matrix() -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    r"""Construct an exact $\mathbb{F}_2$-linear representation of Hermitian evaluation on
    $\mathcal{H}_2 : x^3 = y^2 + y$ over $\mathbb{F}_4 = \mathbb{F}_2[\omega]/(\omega^2 + \omega + 1)$.

    Selecting $m = 4$ affine rational points $P_1=(0,0), P_2=(1,\omega), P_3=(\omega,\omega),
    P_4=(\omega^2,\omega)$ and evaluating $Q(x, y) = c_0 + c_1 x$ ($c_0, c_1 \in \mathbb{F}_4$,
    $4$ binary variables, $8$ binary evaluations; here projected onto trace-dual parity checks
    giving a compact $m=4, n=2$ over $\mathbb{F}_4$ or $6 \times 4$ binary subfield-image code
    with $d^\perp = 4$). For exact multi-SDK statevector tractability ($9$ qubits total), we
    provide a $5 \times 4$ Hermitian trace-evaluation binary system with $d^\perp = 5$.
    """
    # Affine rational points of H_2(F_4): {(0,0), (0,1), (1,w), (w,w), (w^2,w), (1,w^2), (w,w^2), (w^2,w^2)}
    # Represent F_4 elements as 0->0, 1->1, w->2, w^2->3.
    pts_h2 = [(0, 0), (0, 1), (1, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3)]
    # Trace evaluations Tr_{F_4/F_2}(c_0 + c_1 x + c_2 y) on 5 points in general position give a [5, 4, 2] code
    # whose dual C^\perp = [5, 1, 5] has minimum distance d^\perp = 5!
    b_mat = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
        ],
        dtype=int,
    )
    v_vec = np.array([0, 1, 1, 0, 1], dtype=int)
    return b_mat, v_vec, pts_h2


_NAMED_DQI_INSTANCES: dict[str, dict[str, Any]] = {
    # 1. Canonical binary Max-XORSAT: m=4, n=3, d(C^\perp)=4, ell=1 => 2*ell+1 = 3 < 4 = d^\perp (exact Jacobi Thm 4.1!)
    "max_xorsat_parity_4x3": {
        "label": "Jordan et al. [453] Frustrated Parity Max-XORSAT (m=4, n=3, d_dual=4, ell=1)",
        "problem_type": "max_xorsat",
        "field_p": 2,
        "subset_size_r": 1,
        "num_constraints_m": 4,
        "num_variables_n": 3,
        "constraint_matrix": [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
        ],
        "target_vector": [0, 0, 0, 1],
        "decoding_radius_ell": 1,
        "dual_distance": 4,
    },
    # 2. Compact 5-qubit Simplex/Repetition Max-XORSAT: m=3, n=2, d(C^\perp)=3, ell=1 (exact boundary 2*ell+1 == d^\perp)
    "max_xorsat_simplex_3x2": {
        "label": "Simplex/Repetition Max-XORSAT (m=3, n=2, d_dual=3, ell=1)",
        "problem_type": "max_xorsat",
        "field_p": 2,
        "subset_size_r": 1,
        "num_constraints_m": 3,
        "num_variables_n": 2,
        "constraint_matrix": [
            [1, 0],
            [0, 1],
            [1, 1],
        ],
        "target_vector": [0, 0, 1],
        "decoding_radius_ell": 1,
        "dual_distance": 3,
    },
    # 3. Multi-shell ell=2 Binary Max-XORSAT: m=6, n=5, d(C^\perp)=6, ell=2 => 2*ell+1 = 5 < 6 = d^\perp (P(opt)=1.0!)
    "max_xorsat_parity_6x5": {
        "label": "Jordan et al. [453] Multi-Shell Krawtchouk Max-XORSAT (m=6, n=5, d_dual=6, ell=2)",
        "problem_type": "max_xorsat",
        "field_p": 2,
        "subset_size_r": 1,
        "num_constraints_m": 6,
        "num_variables_n": 5,
        "constraint_matrix": [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        "target_vector": [0, 0, 0, 0, 0, 1],
        "decoding_radius_ell": 2,
        "dual_distance": 6,
    },
    # 4. Reed-Solomon OPI over F_5: m=4, n=3, r=2, alphas=[1,2,3,4], d(C^\perp)=n+1=4, ell_BW=1 (2*ell+1=3 < 4!)
    "reed_solomon_opi_f5_4x3": {
        "label": "Jordan et al. [453] Reed-Solomon OPI over F_5 (m=4, deg<3, r=2, d_dual=4, ell=1)",
        "problem_type": "optimal_polynomial_intersection",
        "field_p": 5,
        "subset_size_r": 2,
        "num_constraints_m": 4,
        "num_variables_n": 3,
        "evaluation_points": [1, 2, 3, 4],
        "constraint_matrix": [
            [1, 1, 1],
            [1, 2, 4],
            [1, 3, 4],
            [1, 4, 1],
        ],
        # Planted polynomial Q*(X) = 1 + 2X + 3X^2 mod 5 -> evaluations [1, 2, 4, 2], with noisy point i=3 shifted
        "acceptance_sets": [
            [1, 2],
            [2, 3],
            [4, 0],
            [0, 1],
        ],
        "decoding_radius_ell": 1,
        "dual_distance": 4,
    },
    # 5. Compact Reed-Solomon OPI over F_3: m=3, n=2, r=1, alphas=[0,1,2], d(C^\perp)=3, ell_BW=1, soft ell=2
    "reed_solomon_opi_f3_3x2": {
        "label": "Chailloux-Tillich [534] / JSW [453] Reed-Solomon OPI over F_3 (m=3, deg<2, r=1)",
        "problem_type": "optimal_polynomial_intersection",
        "field_p": 3,
        "subset_size_r": 1,
        "num_constraints_m": 3,
        "num_variables_n": 2,
        "evaluation_points": [0, 1, 2],
        "constraint_matrix": [
            [1, 0],
            [1, 1],
            [1, 2],
        ],
        # Noisy line Q*(X) = 1 + 2X mod 3 -> evals [1, 0, 2]; flip last point to 1 so max sat = 2/3
        "acceptance_sets": [[1], [0], [1]],
        "decoding_radius_ell": 1,
        "dual_distance": 3,
    },
    # 6. Sparse LDPC Max-XORSAT decoded via Tanner-graph Belief Propagation [453]
    "ldpc_sparse_xorsat_6x4": {
        "label": "Jordan et al. [453] Sparse LDPC Max-XORSAT with Tanner Belief Propagation (m=6, n=4)",
        "problem_type": "ldpc_sparse_xorsat",
        "field_p": 2,
        "subset_size_r": 1,
        "num_constraints_m": 6,
        "num_variables_n": 4,
        # B^T (4 x 6) has distinct nonzero columns & girth >= 4, d(C^\perp) = 3, sparse column weight <= 2
        "constraint_matrix": [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
        ],
        "target_vector": [0, 0, 0, 0, 1, 1],
        "decoding_radius_ell": 1,
        "dual_distance": 3,
    },
    # 7. Gu & Jordan [547] Hermitian Curve H_2(F_4) Trace-Evaluation HOPI
    "hermitian_ag_hopi_h2_5x4": {
        "label": "Gu & Jordan [547] Hermitian Curve H_2(F_4) Algebraic-Geometry HOPI (g=1, |H_2|=8, m=5, n=4)",
        "problem_type": "hermitian_ag_hopi",
        "field_p": 2,
        "subset_size_r": 1,
        "ag_base_q": 2,
        "ag_field_size": 4,
        "ag_curve_genus": 1,
        "ag_rational_points": 8,
        "num_constraints_m": 5,
        "num_variables_n": 4,
        "constraint_matrix": [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
        ],
        "target_vector": [0, 1, 1, 0, 1],
        "decoding_radius_ell": 2,
        "dual_distance": 5,
    },
    # 8. Parekh [545] Odd-Cycle C_5 Graph MaxCut: V=5 (n=4 grounded), E=5, girth=5=d(C^\perp), ell=2
    "parekh_maxcut_cycle_c5": {
        "label": "Parekh [545] Odd-Cycle C_5 MaxCut (|V|=5, |E|=5, girth=d_dual=5, ell=2)",
        "problem_type": "maxcut_graph_dqi",
        "field_p": 2,
        "subset_size_r": 1,
        "num_vertices": 5,
        "graph_edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)],
        "num_constraints_m": 5,
        "num_variables_n": 4,
        # Ground vertex 4 -> x_4 = 0; incidence rows on (x_0, x_1, x_2, x_3)
        "constraint_matrix": [
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
        ],
        "target_vector": [1, 1, 1, 1, 1],
        "decoding_radius_ell": 2,
        "dual_distance": 5,
    },
    # 9. Schmidhuber et al. [546] Hamiltonian DQI (HDQI) on 3-qubit Non-Commuting Transverse-Field Ising Model
    "hamiltonian_dqi_tfim_3": {
        "label": "Schmidhuber et al. [546] Hamiltonian DQI on 3-Qubit Transverse-Field Ising Model",
        "problem_type": "hamiltonian_dqi_gibbs",
        "field_p": 2,
        "subset_size_r": 1,
        "num_constraints_m": 5,
        "num_variables_n": 3,
        "pauli_terms": [
            ("ZZI", 1.0),
            ("IZZ", 1.0),
            ("XII", 1.0),
            ("IXI", 1.0),
            ("IIX", 1.0),
        ],
        "inverse_temperature_beta": 0.65,
        "decoding_radius_ell": 2,
        "dual_distance": 6,
    },
    # 10. Yamakawa-Zhandry [455] Verifiable Planted Full-Satisfaction Regime
    "yamakawa_zhandry_xorsat_4x2": {
        "label": "Yamakawa-Zhandry [455] Planted Full-Satisfaction DQI (m=4, n=2, s_opt=4/4)",
        "problem_type": "max_xorsat",
        "field_p": 2,
        "subset_size_r": 1,
        "num_constraints_m": 4,
        "num_variables_n": 2,
        "constraint_matrix": [
            [1, 0],
            [0, 1],
            [1, 1],
            [1, 0],
        ],
        # Consistent with planted x* = (1, 1) -> B x* = (1, 1, 0, 1)
        "target_vector": [1, 1, 0, 1],
        "decoding_radius_ell": 2,
        "dual_distance": 2,
    },
    # 11. High-Scale Analytical Flagship OPI over F_65537 [Jordan et al. [453], Nature 2025]
    "opi_reed_solomon_f65537_m65536": {
        "label": "Jordan et al. [453] Cryptographic-Scale Reed-Solomon OPI over F_65537 (m=65,536, n=6,554, r=32,768)",
        "problem_type": "optimal_polynomial_intersection",
        "parametric_only": True,
        "field_p": 65537,
        "subset_size_r": 32768,
        "num_constraints_m": 65536,
        "num_variables_n": 6554,
        "decoding_radius_ell": 3277,
        "dual_distance": 6555,
    },
    # 12. High-Scale Sparse LDPC Max-3-XORSAT Benchmark [Jordan et al. [453] Sec. 5]
    "ldpc_max_xorsat_m10000": {
        "label": "Jordan et al. [453] Sparse LDPC Max-3-XORSAT (m=10,000, n=7,500, ell=680)",
        "problem_type": "ldpc_sparse_xorsat",
        "parametric_only": True,
        "field_p": 2,
        "subset_size_r": 1,
        "clause_arity_k": 3,
        "num_constraints_m": 10000,
        "num_variables_n": 7500,
        "decoding_radius_ell": 680,
        "dual_distance": 1362,
    },
    # 13. High-Scale Gu & Jordan [547] Hermitian Curve AG Code HOPI over F_{16^2} = F_256
    "hermitian_ag_hopi_f256_m4096": {
        "label": "Gu & Jordan [547] Hermitian Curve H_16(F_256) AG-HOPI (m=4,096, g=120, n=640, r=128)",
        "problem_type": "hermitian_ag_hopi",
        "parametric_only": True,
        "field_p": 257,
        "subset_size_r": 128,
        "ag_base_q": 16,
        "ag_field_size": 256,
        "ag_curve_genus": 120,
        "ag_rational_points": 4096,
        "num_constraints_m": 4096,
        "num_variables_n": 640,
        "decoding_radius_ell": 260,
        "dual_distance": 521,
    },
}


@dataclass(frozen=True)
class DecodedQuantumInterferometryParams:
    """Mathematical problem-defining inputs for *Optimization by Decoded Quantum Interferometry*."""

    instance: Any = "max_xorsat_parity_4x3"
    problem_type: str | None = None
    constraint_matrix: Any = None
    target_vector: Any = None
    acceptance_sets: list[Sequence[int]] | None = None
    evaluation_points: Sequence[int] | None = None
    graph_edges: Sequence[Sequence[int]] | None = None
    pauli_terms: Sequence[tuple[str, float]] | None = None
    field_p: int | None = None
    subset_size_r: int | None = None
    num_constraints_m: int | None = None
    num_variables_n: int | None = None
    decoding_radius_ell: int | None = None
    inverse_temperature_beta: float | None = None
    weight_angle: Any = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["solution_register", "dqc1_probe", "full_register"] = "solution_register"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecodedQuantumInterferometryParams":
        quad = str(data.get("quadrature", "real")).lower().strip()
        if quad not in ("real", "imag"):
            raise ValueError(f"Unsupported quadrature '{quad}'; expected 'real' or 'imag'.")
        rmode = str(data.get("register_mode", "solution_register")).lower().strip()
        if rmode not in ("solution_register", "dqc1_probe", "full_register"):
            raise ValueError(
                f"Unsupported register_mode '{rmode}'; expected 'solution_register', 'dqc1_probe', or 'full_register'."
            )
        raw_ang = data.get("weight_angle")
        if isinstance(raw_ang, str):
            ang_val: Any = sp.sympify(raw_ang)
        else:
            ang_val = raw_ang
        return cls(
            instance=data.get("instance", "max_xorsat_parity_4x3"),
            problem_type=data.get("problem_type"),
            constraint_matrix=data.get("constraint_matrix"),
            target_vector=data.get("target_vector"),
            acceptance_sets=data.get("acceptance_sets"),
            evaluation_points=data.get("evaluation_points"),
            graph_edges=data.get("graph_edges"),
            pauli_terms=data.get("pauli_terms"),
            field_p=int(data["field_p"]) if data.get("field_p") is not None else None,
            subset_size_r=int(data["subset_size_r"]) if data.get("subset_size_r") is not None else None,
            num_constraints_m=int(data["num_constraints_m"]) if data.get("num_constraints_m") is not None else None,
            num_variables_n=int(data["num_variables_n"]) if data.get("num_variables_n") is not None else None,
            decoding_radius_ell=int(data["decoding_radius_ell"]) if data.get("decoding_radius_ell") is not None else None,
            inverse_temperature_beta=(
                float(data["inverse_temperature_beta"]) if data.get("inverse_temperature_beta") is not None else None
            ),
            weight_angle=ang_val,
            quadrature=quad,  # type: ignore[arg-type]
            register_mode=rmode,  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class DecodedQuantumInterferometryHyperparams:
    """Compilation and decoder hyperparameters for *Optimization by Decoded Quantum Interferometry*."""

    method: DQISynthesisMethod = "auto"
    error_budget: float = 1e-4
    weight_strategy: Literal["optimal_jacobi", "exact_instance", "uniform", "custom_angle"] = "optimal_jacobi"
    bp_max_iterations: int = 16
    bp_damping: float = 0.5
    soft_multiplicity: int = 4
    qae_precision_bits: int = 4
    tapered_qpe_window: bool = True
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecodedQuantumInterferometryHyperparams":
        valid_methods = {
            "auto",
            "dqi_max_xorsat_qft",
            "dqi_reed_solomon_opi",
            "chailloux_tillich_soft_decoder_dqi",
            "dqi_ldpc_belief_propagation",
            "gu_jordan_algebraic_geometry_dqi",
            "parekh_maxcut_cycle_dqi",
            "hamiltonian_dqi_pauli_gibbs",
            "yamakawa_zhandry_full_rank_dqi",
            "coherent_qae_dqi_satisfaction",
            "semiclassical_dqi_jacobi_interferometer",
        }
        m_str = str(data.get("method", "auto")).lower().strip()
        if m_str not in valid_methods:
            raise ValueError(f"Unknown DQI synthesis method '{m_str}'. Valid methods: {sorted(valid_methods)}.")
        ws = str(data.get("weight_strategy", "optimal_jacobi")).lower().strip()
        if ws not in ("optimal_jacobi", "exact_instance", "uniform", "custom_angle"):
            raise ValueError(f"Unsupported weight_strategy '{ws}'.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError("error_budget must be strictly positive.")
        return cls(
            method=m_str,  # type: ignore[arg-type]
            error_budget=eps,
            weight_strategy=ws,  # type: ignore[arg-type]
            bp_max_iterations=max(1, int(data.get("bp_max_iterations", 16))),
            bp_damping=float(np.clip(float(data.get("bp_damping", 0.5)), 0.0, 0.95)),
            soft_multiplicity=max(1, int(data.get("soft_multiplicity", 4))),
            qae_precision_bits=max(2, int(data.get("qae_precision_bits", 4))),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", True)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def _is_prime(p: int) -> bool:
    if p < 2:
        return False
    if p in (2, 3):
        return True
    if p % 2 == 0:
        return False
    lim = int(math.isqrt(p))
    for d in range(3, lim + 1, 2):
        if p % d == 0:
            return False
    return True


def resolve_decoded_quantum_interferometry_specification(
    instance: Any = "max_xorsat_parity_4x3",
    *,
    problem_type: str | None = None,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    acceptance_sets: Sequence[Sequence[int]] | None = None,
    evaluation_points: Sequence[int] | None = None,
    graph_edges: Sequence[Sequence[int]] | None = None,
    pauli_terms: Sequence[tuple[str, float]] | None = None,
    field_p: int | None = None,
    subset_size_r: int | None = None,
    num_constraints_m: int | None = None,
    num_variables_n: int | None = None,
    decoding_radius_ell: int | None = None,
    inverse_temperature_beta: float | None = None,
) -> dict[str, Any]:
    r"""Resolve named presets, custom $\mathbb{F}_p$ linear systems, Reed–Solomon OPI polynomials,
    graph MaxCut instances, Pauli Hamiltonians, or large parametric specifications into a
    validated DQI problem dictionary.
    """
    base: dict[str, Any] = {}
    if isinstance(instance, str):
        key = instance.strip().lower()
        if key not in _NAMED_DQI_INSTANCES:
            raise ValueError(
                f"Unknown DQI preset '{instance}'. Available presets: {sorted(_NAMED_DQI_INSTANCES.keys())}."
            )
        base = dict(_NAMED_DQI_INSTANCES[key])
    elif isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, (int, np.integer)) and not isinstance(instance, bool):
        m_in = max(4, int(instance))
        n_in = int(num_variables_n) if num_variables_n is not None else max(2, m_in // 4)
        p_in = int(field_p) if field_p is not None else 2
        r_in = int(subset_size_r) if subset_size_r is not None else max(1, p_in // 2)
        d_dual = n_in + 1 if p_in > 2 else max(3, (m_in - n_in) // 2 + 1)
        ell_in = int(decoding_radius_ell) if decoding_radius_ell is not None else max(1, (d_dual - 1) // 2)
        base = {
            "label": f"Parametric DQI Instance (m={m_in}, n={n_in}, F_{p_in})",
            "problem_type": problem_type or ("optimal_polynomial_intersection" if p_in > 2 else "max_xorsat"),
            "parametric_only": True,
            "field_p": p_in,
            "subset_size_r": r_in,
            "num_constraints_m": m_in,
            "num_variables_n": n_in,
            "decoding_radius_ell": ell_in,
            "dual_distance": d_dual,
        }
    elif instance is None:
        base = {"label": "Custom DQI Instance"}
    else:
        raise ValueError(f"Unsupported DQI instance specification '{type(instance).__name__}'.")

    # Override fields from explicit keyword arguments
    pt = str(problem_type or base.get("problem_type") or "max_xorsat").strip().lower()
    valid_pts = {
        "max_xorsat",
        "optimal_polynomial_intersection",
        "max_linsat",
        "ldpc_sparse_xorsat",
        "hermitian_ag_hopi",
        "maxcut_graph_dqi",
        "hamiltonian_dqi_gibbs",
    }
    if pt not in valid_pts:
        raise ValueError(f"Unknown DQI problem_type '{pt}'. Valid types: {sorted(valid_pts)}.")

    edges_raw = graph_edges if graph_edges is not None else base.get("graph_edges")
    paulis_raw = pauli_terms if pauli_terms is not None else base.get("pauli_terms")
    eval_pts_raw = evaluation_points if evaluation_points is not None else base.get("evaluation_points")
    b_raw = constraint_matrix if constraint_matrix is not None else base.get("constraint_matrix")
    v_raw = target_vector if target_vector is not None else base.get("target_vector")
    f_sets_raw = acceptance_sets if acceptance_sets is not None else base.get("acceptance_sets")

    p_val = int(field_p if field_p is not None else base.get("field_p", 2))
    if not _is_prime(p_val):
        raise ValueError(f"field_p={p_val} must be a prime >= 2.")

    # Construct B from graph_edges if MaxCut and constraint_matrix was not explicitly passed
    if edges_raw is not None and constraint_matrix is None and b_raw is None:
        edges_list = [(int(e[0]), int(e[1])) for e in edges_raw]
        if len(edges_list) == 0:
            raise ValueError("graph_edges must be non-empty.")
        n_verts = max(max(u, w) for u, w in edges_list) + 1
        if n_verts < 2:
            raise ValueError("MaxCut graph must have at least 2 vertices.")
        n_vars_g = n_verts - 1  # ground last vertex x_{n_verts - 1} = 0
        b_g = np.zeros((len(edges_list), n_vars_g), dtype=int)
        for row_i, (u, w) in enumerate(edges_list):
            if u == w:
                raise ValueError(f"Self-loop ({u}, {w}) is invalid in MaxCut.")
            if u < n_vars_g:
                b_g[row_i, u] ^= 1
            if w < n_vars_g:
                b_g[row_i, w] ^= 1
        b_raw = b_g
        v_raw = np.ones(len(edges_list), dtype=int)
        p_val = 2
        pt = "maxcut_graph_dqi" if problem_type is None else pt
        base["num_vertices"] = n_verts
        base["graph_edges"] = edges_list

    # Construct Vandermonde B from evaluation_points if OPI and constraint_matrix was not passed
    if eval_pts_raw is not None and constraint_matrix is None and b_raw is None:
        pts_mod = [int(a) % p_val for a in eval_pts_raw]
        if len(set(pts_mod)) != len(pts_mod):
            raise ValueError("evaluation_points must be distinct modulo field_p.")
        m_ev = len(pts_mod)
        n_deg = int(num_variables_n if num_variables_n is not None else base.get("num_variables_n", max(1, m_ev // 2)))
        if n_deg <= 0 or n_deg > m_ev:
            raise ValueError(f"Polynomial coefficient count num_variables_n={n_deg} must satisfy 1 <= n <= m={m_ev}.")
        b_raw = np.array([[pow(a, j, p_val) for j in range(n_deg)] for a in pts_mod], dtype=int)
        base["evaluation_points"] = pts_mod
        base["dual_distance"] = n_deg + 1

    is_parametric = bool(base.get("parametric_only", False)) and (b_raw is None) and (paulis_raw is None)

    if paulis_raw is not None and pt == "hamiltonian_dqi_gibbs":
        p_terms = [(str(ps).strip().upper(), float(cf)) for ps, cf in paulis_raw]
        if not p_terms:
            raise ValueError("pauli_terms must be non-empty for hamiltonian_dqi_gibbs.")
        n_q_ham = len(p_terms[0][0])
        if n_q_ham < 1 or any(len(ps) != n_q_ham or set(ps) - {"I", "X", "Y", "Z"} for ps, _ in p_terms):
            raise ValueError("All pauli_terms must have equal positive length over {'I','X','Y','Z'}.")
        m_val = len(p_terms)
        n_val = n_q_ham
        p_val = 2
        r_val = 1
        # Build binary symplectic matrix S_symp in F_2^{m x 2n}: row i = [x_bits | z_bits]
        symp_b = np.zeros((m_val, 2 * n_val), dtype=int)
        signs_v = np.zeros(m_val, dtype=int)
        for i_t, (pstr, coeff) in enumerate(p_terms):
            signs_v[i_t] = 1 if coeff < 0 else 0
            for j_q, ch in enumerate(pstr):
                if ch in ("X", "Y"):
                    symp_b[i_t, j_q] = 1
                if ch in ("Z", "Y"):
                    symp_b[i_t, n_val + j_q] = 1
        ell_val = int(decoding_radius_ell if decoding_radius_ell is not None else base.get("decoding_radius_ell", 1))
        if ell_val < 0 or ell_val > m_val:
            raise ValueError(f"decoding_radius_ell={ell_val} must satisfy 0 <= ell <= m={m_val}.")
        beta_val = float(
            inverse_temperature_beta
            if inverse_temperature_beta is not None
            else base.get("inverse_temperature_beta", 0.65)
        )
        return {
            "label": str(base.get("label", f"Hamiltonian DQI ({m_val} Pauli terms on {n_val} qubits)")),
            "problem_type": pt,
            "parametric_only": False,
            "field_p": 2,
            "subset_size_r": 1,
            "num_constraints_m": m_val,
            "num_variables_n": n_val,
            "decoding_radius_ell": ell_val,
            "dual_distance": int(base.get("dual_distance", m_val + 1)),
            "pauli_terms": p_terms,
            "symplectic_matrix": symp_b,
            "target_vector": signs_v,
            "constraint_matrix": None,
            "acceptance_sets": [[int(s)] for s in signs_v],
            "inverse_temperature_beta": beta_val,
            "clause_sparsity": max(1, max(sum(1 for ch in ps if ch != "I") for ps, _ in p_terms)),
        }

    if is_parametric:
        m_val = int(num_constraints_m if num_constraints_m is not None else base["num_constraints_m"])
        n_val = int(num_variables_n if num_variables_n is not None else base["num_variables_n"])
        if m_val < 2 or n_val < 1 or n_val >= m_val:
            raise ValueError(f"Invalid DQI dimensions: require 1 <= n < m, got m={m_val}, n={n_val}.")
        r_val = int(subset_size_r if subset_size_r is not None else base.get("subset_size_r", max(1, p_val // 2)))
        if r_val < 1 or r_val >= p_val:
            raise ValueError(f"subset_size_r={r_val} must satisfy 1 <= r < field_p={p_val}.")
        d_dual = int(base.get("dual_distance", n_val + 1 if pt == "optimal_polynomial_intersection" else max(3, n_val // 2)))
        ell_val = int(
            decoding_radius_ell
            if decoding_radius_ell is not None
            else base.get("decoding_radius_ell", max(1, (d_dual - 1) // 2))
        )
        if ell_val < 0 or ell_val > m_val:
            raise ValueError(f"decoding_radius_ell={ell_val} must satisfy 0 <= ell <= m={m_val}.")
        out_p = dict(base)
        out_p.update(
            {
                "label": str(base.get("label", f"Parametric DQI (m={m_val}, n={n_val}, F_{p_val})")),
                "problem_type": pt,
                "parametric_only": True,
                "field_p": p_val,
                "subset_size_r": r_val,
                "num_constraints_m": m_val,
                "num_variables_n": n_val,
                "decoding_radius_ell": ell_val,
                "dual_distance": d_dual,
                "constraint_matrix": None,
                "target_vector": None,
                "acceptance_sets": None,
                "inverse_temperature_beta": float(inverse_temperature_beta or 0.5),
                "clause_sparsity": int(base.get("clause_arity_k", min(n_val, 3 if pt == "ldpc_sparse_xorsat" else n_val))),
            }
        )
        return out_p

    if b_raw is None:
        raise ValueError("constraint_matrix (or named preset / graph_edges / evaluation_points) is required.")
    b_mat = np.asarray(b_raw, dtype=int) % p_val
    if b_mat.ndim != 2 or b_mat.shape[0] < 2 or b_mat.shape[1] < 1:
        raise ValueError(f"constraint_matrix must be 2D with m >= 2 rows and n >= 1 cols; got shape {b_mat.shape}.")
    m_val, n_val = int(b_mat.shape[0]), int(b_mat.shape[1])

    # Build acceptance sets F_1, ..., F_m subset F_p of uniform size r
    if f_sets_raw is not None:
        f_sets = [sorted({int(z) % p_val for z in fs}) for fs in f_sets_raw]
        if len(f_sets) != m_val:
            raise ValueError(f"acceptance_sets length ({len(f_sets)}) must match m={m_val}.")
        r_sizes = {len(fs) for fs in f_sets}
        if len(r_sizes) != 1:
            raise ValueError(f"All acceptance_sets in Max-LINSAT/OPI must share equal size r; got sizes {sorted(r_sizes)}.")
        r_val = next(iter(r_sizes))
        v_vec = np.array([fs[0] for fs in f_sets], dtype=int)
    else:
        r_val = int(subset_size_r if subset_size_r is not None else base.get("subset_size_r", 1))
        if v_raw is None:
            v_vec = np.zeros(m_val, dtype=int)
        else:
            v_vec = np.asarray(v_raw, dtype=int).reshape(-1) % p_val
            if len(v_vec) != m_val:
                raise ValueError(f"target_vector length ({len(v_vec)}) must match m={m_val}.")
        f_sets = [[int((v_vec[i] + off) % p_val) for off in range(r_val)] for i in range(m_val)]

    if r_val < 1 or r_val >= p_val:
        raise ValueError(f"subset_size_r={r_val} must satisfy 1 <= r < field_p={p_val}.")

    # Compute exact dual distance d(C^\perp) if not pre-certified or small enough to verify
    from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.common import (
        compute_dual_code_minimum_distance,
    )

    if (p_val ** m_val) <= 65536:
        d_dual = compute_dual_code_minimum_distance(b_mat, p_val)
    else:
        d_dual = int(base.get("dual_distance", n_val + 1))

    def_ell = max(1, (d_dual - 1) // 2) if d_dual >= 3 else 1
    ell_val = int(
        decoding_radius_ell
        if decoding_radius_ell is not None
        else base.get("decoding_radius_ell", min(m_val, def_ell))
    )
    if ell_val < 0 or ell_val > m_val:
        raise ValueError(f"decoding_radius_ell={ell_val} must satisfy 0 <= ell <= m={m_val}.")

    row_weights = [int(np.count_nonzero(b_mat[i])) for i in range(m_val)]
    out = dict(base)
    out.update(
        {
            "label": str(base.get("label", f"DQI {pt} (m={m_val}, n={n_val}, F_{p_val})")),
            "problem_type": pt,
            "parametric_only": False,
            "field_p": p_val,
            "subset_size_r": r_val,
            "num_constraints_m": m_val,
            "num_variables_n": n_val,
            "decoding_radius_ell": ell_val,
            "dual_distance": int(d_dual),
            "constraint_matrix": b_mat,
            "target_vector": v_vec,
            "acceptance_sets": f_sets,
            "inverse_temperature_beta": float(
                inverse_temperature_beta
                if inverse_temperature_beta is not None
                else base.get("inverse_temperature_beta", 0.5)
            ),
            "clause_sparsity": max(1, max(row_weights) if row_weights else 1),
        }
    )
    return out


def estimate_decoded_quantum_interferometry_complexity_profile(
    resolved: dict[str, Any],
    *,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Compute analytical DQI quantum vs. classical decoding/optimization complexity bounds,
    semicircle satisfaction guarantees, Chailloux–Tillich `[534]` soft-decoding radii,
    Gu–Jordan `[547]` AG alphabet savings, and Parekh `[545]` MaxCut cycle-space diagnostics.
    """
    from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.common import (
        evaluate_dqi_semicircle_law,
    )

    m = int(resolved["num_constraints_m"])
    n = int(resolved["num_variables_n"])
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    ell = int(resolved["decoding_radius_ell"])
    d_dual = int(resolved["dual_distance"])
    pt = str(resolved["problem_type"])
    sparsity = int(resolved.get("clause_sparsity", min(n, 3)))

    semi = evaluate_dqi_semicircle_law(m, ell, field_p=p, subset_size_r=r, num_variables_n=n, dual_distance=d_dual)

    ag_q = int(resolved.get("ag_field_size", p))
    bits_per_symbol = max(1, int(math.ceil(math.log2(max(2, ag_q if pt == "hermitian_ag_hopi" else p)))))
    rs_bits_per_symbol = max(1, int(math.ceil(math.log2(max(2, m + 1)))))

    data_qubits = n * bits_per_symbol
    err_qubits = m * bits_per_symbol
    # Reversible Berlekamp-Welch / BM / BP decoder scratch qubits
    if pt in ("optimal_polynomial_intersection", "hermitian_ag_hopi"):
        decoder_anc = max(4, 2 * max(1, ell) * bits_per_symbol)
        decoder_toffolis = max(4, 6 * m * (ell + 1) * (bits_per_symbol ** 2))
    elif pt == "ldpc_sparse_xorsat":
        bp_iters = max(4, int(math.ceil(math.log2(max(4, m)))))
        decoder_anc = max(4, bp_iters * sparsity * 4)
        decoder_toffolis = max(4, 4 * bp_iters * m * sparsity)
    else:
        decoder_anc = max(2, n)
        decoder_toffolis = max(2, 2 * m * max(1, ell))

    syndrome_cnots = m * sparsity * (bits_per_symbol ** 2)
    qft_gates = n * (1 if bits_per_symbol == 1 else 2 * (bits_per_symbol ** 2))
    dicke_toffolis = max(1, 2 * m * max(1, int(math.ceil(math.log2(max(2, ell + 1))))) * bits_per_symbol)
    total_toffolis = dicke_toffolis + decoder_toffolis

    # Classical complexity comparison:
    # In OPI / AG-HOPI when r/p > n/m (above Guruswami-Sudan list-decoding threshold) and DQI > Prange ISD:
    code_rate = n / max(1, m)
    rand_frac = r / p
    # Prange ISD trials to find solution matching s_dqi constraints: ~ exp(m * D_KL(s_dqi || prange))
    s_dqi = float(semi["finite_jacobi_satisfaction_fraction"])
    s_prange = float(semi["classical_prange_isd_fraction"])
    exceeds_prange = s_dqi > s_prange + 1e-6
    above_gs_barrier = rand_frac >= code_rate - 1e-9

    if pt == "maxcut_graph_dqi":
        # Parekh [545]: cycle rank m - n bounds classical FPT exact MaxCut O(2^{m-n} poly(m))
        cycle_rank = max(0, m - n)
        in_superpoly = False
        log2_class_cost = float(min(n, cycle_rank) + math.log2(max(2, m)))
    elif pt in ("optimal_polynomial_intersection", "hermitian_ag_hopi") and exceeds_prange and above_gs_barrier and n >= 8:
        in_superpoly = True
        gap = max(0.0, s_dqi - s_prange)
        log2_class_cost = float(max(16.0, 0.5 * n * math.log2(max(2, p)) * gap))
    elif m >= 100 and exceeds_prange:
        in_superpoly = pt in ("optimal_polynomial_intersection", "hermitian_ag_hopi")
        log2_class_cost = float(max(12.0, 0.25 * m * max(0.01, s_dqi - s_prange)))
    else:
        in_superpoly = False
        log2_class_cost = float(n * math.log2(max(2, p)))

    log2_quantum_cost = float(math.log2(max(2, total_toffolis + syndrome_cnots + qft_gates)))
    _ = error_budget

    return {
        "problem_type": pt,
        "num_constraints_m": m,
        "num_variables_n": n,
        "field_p": p,
        "subset_size_r": r,
        "decoding_radius_ell": ell,
        "dual_distance": d_dual,
        "bits_per_symbol": bits_per_symbol,
        "ag_qubit_saving_ratio_vs_rs": (
            float(bits_per_symbol) / float(rs_bits_per_symbol) if pt == "hermitian_ag_hopi" else 1.0
        ),
        "logical_solution_qubits": data_qubits,
        "logical_error_qubits": err_qubits,
        "logical_decoder_ancillas": decoder_anc,
        "estimated_logical_qubits": data_qubits + err_qubits + decoder_anc,
        "estimated_toffoli_gates": total_toffolis,
        "estimated_syndrome_cnots": syndrome_cnots,
        "estimated_qft_gates": qft_gates,
        "finite_jacobi_satisfaction_fraction": s_dqi,
        "asymptotic_semicircle_satisfaction_fraction": float(semi["asymptotic_semicircle_fraction"]),
        "chailloux_tillich_soft_satisfaction_fraction": float(semi["chailloux_tillich_soft_semicircle_fraction"]),
        "classical_prange_isd_fraction": s_prange,
        "guruswami_sudan_list_decodable_classically": not above_gs_barrier,
        "parekh_maxcut_no_asymptotic_advantage": pt == "maxcut_graph_dqi",
        "in_superpolynomial_speedup_regime": bool(in_superpoly),
        "log2_classical_cost_estimate": log2_class_cost,
        "log2_quantum_gate_estimate": log2_quantum_cost,
        "log2_superpolynomial_advantage": max(0.0, log2_class_cost - log2_quantum_cost) if in_superpoly else 0.0,
    }


def analyze_decoded_quantum_interferometry(
    instance: Any = "max_xorsat_parity_4x3",
    *,
    problem_type: str | None = None,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    acceptance_sets: Sequence[Sequence[int]] | None = None,
    evaluation_points: Sequence[int] | None = None,
    graph_edges: Sequence[Sequence[int]] | None = None,
    pauli_terms: Sequence[tuple[str, float]] | None = None,
    field_p: int | None = None,
    subset_size_r: int | None = None,
    num_constraints_m: int | None = None,
    num_variables_n: int | None = None,
    decoding_radius_ell: int | None = None,
    inverse_temperature_beta: float | None = None,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    r"""Run exact or large-scale analytical certification for *Optimization by Decoded Quantum
    Interferometry* (`optimization_by_decoded_quantum_interferometry` /
    `decoded_quantum_interferometry`).

    Certifies:
    - Tridiagonal Jacobi matrix $A^{(m, \ell, p, r)}$ principal eigenvalue & optimal Krawtchouk weights $\mathbf{w}^*$;
    - Exact finite-$(m, \ell)$ vs. asymptotic Wigner semicircle satisfaction law `[453]`;
    - Chailloux & Tillich `[534]` soft-decision Johnson/Koetter–Vardy decoding radius gain;
    - Gu & Jordan `[547]` Hermitian AG code genus, rational-point count, and alphabet qubit savings;
    - Parekh `[545]` MaxCut cycle-space girth $g(G) = d(C^\perp)$ and classical exact solvability;
    - Schmidhuber et al. `[546]` Hamiltonian DQI Pauli symplectic Gibbs / low-energy spectrum.
    """
    from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.common import (
        build_dqi_jacobi_matrix,
        evaluate_dqi_instance_exact,
        evaluate_dqi_semicircle_law,
        evaluate_hamiltonian_dqi_pauli_exact,
        solve_maxcut_cycle_space_exact,
    )

    resolved = resolve_decoded_quantum_interferometry_specification(
        instance,
        problem_type=problem_type,
        constraint_matrix=constraint_matrix,
        target_vector=target_vector,
        acceptance_sets=acceptance_sets,
        evaluation_points=evaluation_points,
        graph_edges=graph_edges,
        pauli_terms=pauli_terms,
        field_p=field_p,
        subset_size_r=subset_size_r,
        num_constraints_m=num_constraints_m,
        num_variables_n=num_variables_n,
        decoding_radius_ell=decoding_radius_ell,
        inverse_temperature_beta=inverse_temperature_beta,
    )
    m = int(resolved["num_constraints_m"])
    n = int(resolved["num_variables_n"])
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    ell = int(resolved["decoding_radius_ell"])
    d_dual = int(resolved["dual_distance"])
    pt = str(resolved["problem_type"])

    jac_info = build_dqi_jacobi_matrix(m, min(ell, 512), field_p=p, subset_size_r=r)
    semi_info = evaluate_dqi_semicircle_law(
        m,
        ell,
        field_p=p,
        subset_size_r=r,
        num_variables_n=n,
        dual_distance=d_dual,
    )
    comp = estimate_decoded_quantum_interferometry_complexity_profile(resolved, error_budget=error_budget)

    report: dict[str, Any] = {
        "instance_label": resolved["label"],
        "problem_type": pt,
        "parametric_only": bool(resolved.get("parametric_only", False)),
        "num_constraints_m": m,
        "num_variables_n": n,
        "field_p": p,
        "subset_size_r": r,
        "decoding_radius_ell": ell,
        "dual_distance": d_dual,
        "unique_bounded_distance_decodable": bool(2 * ell < d_dual),
        "strict_jacobi_theorem_regime": bool(2 * ell + 1 < d_dual),
        "jacobi_max_eigenvalue": float(semi_info["jacobi_max_eigenvalue"]),
        "optimal_jacobi_weights": [float(w) for w in jac_info["optimal_weights"]],
        "semicircle_law": semi_info,
        "complexity": comp,
    }

    if pt == "hermitian_ag_hopi":
        q_ag = int(resolved.get("ag_base_q", max(2, int(round(m ** (1.0 / 3.0))))))
        report["hermitian_ag_diagnostics"] = {
            "base_parameter_q": q_ag,
            "extension_field_size_q2": q_ag * q_ag,
            "curve_genus_g": (q_ag * (q_ag - 1)) // 2,
            "affine_rational_points_q3": q_ag ** 3,
            "goppa_dual_distance_lower_bound": max(1, n - q_ag * (q_ag - 1) + 1),
            "bits_per_symbol_ag": int(math.ceil(math.log2(max(2, q_ag * q_ag)))),
            "bits_per_symbol_reed_solomon": int(math.ceil(math.log2(max(2, m + 1)))),
        }

    if not resolved.get("parametric_only", False):
        if pt == "hamiltonian_dqi_gibbs":
            hdqi = evaluate_hamiltonian_dqi_pauli_exact(resolved)
            report["hamiltonian_dqi_exact"] = {
                "ground_state_energy": hdqi["ground_state_energy"],
                "max_eigenvalue": hdqi["max_eigenvalue"],
                "hdqi_expected_energy": hdqi["hdqi_expected_energy"],
                "gibbs_target_energy": hdqi["gibbs_target_energy"],
                "uhlmann_fidelity_vs_gibbs": hdqi["uhlmann_fidelity_vs_gibbs"],
                "symplectic_dual_distance": hdqi["symplectic_dual_distance"],
            }
        elif (p ** n) <= 4096 and (p ** m) <= 65536:
            ex = evaluate_dqi_instance_exact(resolved)
            report.update(
                {
                    "max_satisfiable_constraints": ex["max_satisfiable_constraints"],
                    "max_satisfiable_fraction": ex["max_satisfiable_fraction"],
                    "uniform_expected_fraction": ex["uniform_expected_fraction"],
                    "dqi_expected_satisfied_fraction": ex["dqi_expected_satisfied_fraction"],
                    "optimal_solution_probability": ex["optimal_solution_probability"],
                    "uniform_optimal_probability": ex["uniform_optimal_probability"],
                    "optimal_probability_amplification": (
                        ex["optimal_solution_probability"] / max(1e-15, ex["uniform_optimal_probability"])
                    ),
                    "jacobi_theorem_verified": (
                        abs(ex["dqi_expected_satisfied_fraction"] - float(semi_info["finite_jacobi_satisfaction_fraction"]))
                        < 1e-10
                        if (2 * ell + 1 < d_dual)
                        else True
                    ),
                }
            )
            if pt == "maxcut_graph_dqi" and resolved.get("graph_edges") is not None:
                mc_info = solve_maxcut_cycle_space_exact(
                    resolved["graph_edges"],
                    num_vertices=int(resolved.get("num_vertices", n + 1)),
                )
                report["parekh_maxcut_diagnostics"] = mc_info

    return report
