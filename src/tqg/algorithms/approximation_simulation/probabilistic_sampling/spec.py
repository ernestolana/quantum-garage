"""Typed problem parameters, hyperparameters, distribution & circuit builders,
complexity profiles, annealing schedules, and analyzer for *Probabilistic Sampling*
(`probabilistic_sampling`).

Synthesizes all superpolynomial and polynomial quantum sampling paradigms in the
Quantum Algorithm Zoo entry *Probabilistic Sampling* and its foundational references:
1. **Instantaneous Quantum Polynomial-Time (IQP) & Shepherd–Bremner X-Programs**
   $|\\psi_{\\mathrm{IQP}}(P, \\boldsymbol{\\theta})\\rangle = H^{\\otimes n} \\exp\\!\\left(i \\sum_{r} \\theta_r Z^{p^{(r)}}\\right) H^{\\otimes n} |0^n\\rangle$,
   including binary matroid cycle spectra $\\ker_{\\mathbb{F}_2}(P_s^T)$, doubly-even Quadratic-Residue /
   Simplex secret-bias certification $\\Pr[s \\cdot y \\equiv 0] = \\cos^2(\\pi/8) \\approx 0.85355339$,
   and sparse / degree-2 Ising-graph IQP circuits whose exact classical simulation collapses
   $\\mathsf{PH}$ to $\\Sigma_3^p$ [Shepherd & Bremner (2009) [474]; Bremner, Jozsa & Shepherd (2010);
   Bremner, Montanaro & Shepherd (2016, 2017)].
2. **Aaronson–Arkhipov Linear-Optical BosonSampling & Matrix Permanents**
   sampling $N$-boson $m$-mode Fock states with probability
   $P_{\\mathrm{BS}}(S \\leftarrow T) = |\\mathrm{Perm}(U_{S,T})|^2 / (\\prod_i s_i! \\prod_j t_j!)$
   via first-quantized symmetric-subspace $U^{\\otimes N}$ interferometers and coherent permanent
   interferometry [Aaronson & Arkhipov (2011) [473]; Reck et al. (1994); Clements et al. (2016);
   Moylett, Linden & Turner (2017)].
3. **Random Circuit Sampling (RCS), Porter–Thomas Statistics & Linear XEB**
   brickwork universal random circuits exhibiting exponential Porter–Thomas bitstring statistics,
   anticoncentration, and Linear Cross-Entropy Benchmarking $\\mathcal{F}_{\\mathrm{XEB}} = 2^n \\sum_x q(x) p(x) - 1$
   [Boixo et al. (2018); Arute et al. (2019); Bouland, Fefferman, Nirkhe & Vazirani (2019)].
4. **Aaronson–Ambainis Forrelation & Bent-Function Fourier Sampling**
   $\\Phi(f, g) = 2^{-3n/2} \\sum_{x,y} f(x)(-1)^{x \\cdot y} g(y)$ separating quantum sampling from
   $\\mathsf{BPP}$ and $\\mathsf{PH}$ in query complexity [Aaronson (2010); Aaronson & Ambainis (2015)].
5. **Quantum Log-Concave Sampling & Normalizing Constant Estimation**
   preparing coherent Gibbs/qsample states $|\\pi_f\\rangle = Z_f^{-1/2} \\sum_x e^{-f(x)/2} |x\\rangle$
   and estimating $Z_f = \\sum_x e^{-f(x)}$ for $\\alpha$-strongly convex, $L$-smooth potentials
   ($\\kappa = L / \\alpha$) with polynomial quantum speedups via conditional Grover–Rudolph trees,
   geometric-cooling Quantum MALA / Szegedy walks, and coherent amplitude estimation
   [Childs, Li, Liu, Wang & Zhang (2022) [475]; Grover & Rudolph (2002); Wocjan & Abeyesinghe (2008)].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

from tqg.qec import _gf2_nullspace, _gf2_rref

SamplingDistributionType = Literal[
    "iqp_x_program",
    "iqp_ising",
    "boson_sampling",
    "random_circuit",
    "forrelation",
    "log_concave",
]

ProbabilisticSamplingMethod = Literal[
    "auto",
    "iqp_x_program",
    "iqp_degree2_ising",
    "iqp_amplitude_interferometer",
    "boson_sampling_fock",
    "permanent_interferometer",
    "random_circuit_sampling",
    "forrelation_fourier_sampling",
    "forrelation_driving_interferometer",
    "log_concave_grover_rudolph",
    "quantum_mala_walk",
    "log_concave_partition_qae",
]


def _deterministic_haar_unitary(dim: int, seed: int) -> np.ndarray:
    """Generate a deterministic Haar-distributed unitary matrix $U \\in \\mathrm{U}(\\text{dim})$ via QR."""
    rng = np.random.default_rng(int(seed))
    z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = np.where(np.abs(diag) > 1e-15, diag / np.abs(diag), 1.0 + 0.0j)
    return q * ph[None, :]


def _qft_interferometer_unitary(m: int) -> np.ndarray:
    """Discrete Fourier Transform passive linear-optical interferometer $U_{jk} = \\omega^{jk} / \\sqrt{m}$."""
    omega = np.exp(2j * math.pi / m)
    js = np.arange(m)[:, None]
    ks = np.arange(m)[None, :]
    return (omega ** (js * ks)) / math.sqrt(float(m))


_SHEPHERD_BREMNER_QR5_ACTIVE = [
    [1, 1, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [1, 1, 0, 0, 1],
    [1, 0, 1, 1, 0],
    [1, 0, 1, 0, 1],
    [1, 0, 0, 1, 1],
    [1, 1, 1, 1, 1],
]
# Verify columns 1..4 transpose has nullspace equal to [7, 3, 4] Simplex doubly-even code:
# Actually let's use exact H_s^T from [7, 4, 3] Hamming generator so ker(P_s^T) == [7, 3, 4] Simplex!
_HAMMING_7_4_GEN_T = [
    [1, 1, 0, 1],
    [1, 0, 1, 1],
    [1, 0, 0, 0],
    [0, 1, 1, 1],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
]
_SHEPHERD_BREMNER_P_MATRIX = [
    [1, *row] for row in _HAMMING_7_4_GEN_T
] + [
    [0, 1, 0, 1, 1],
    [0, 0, 1, 1, 0],
    [0, 1, 1, 0, 1],
]


_NAMED_SAMPLING_INSTANCES: dict[str, dict[str, Any]] = {
    # 1. Shepherd & Bremner (2009) [Zoo #474, arXiv:0809.0847] Verifiable X-Program (Bias == cos^2(pi/8)!)
    "shepherd_bremner_qr_5": {
        "canonical_name": "shepherd_bremner_simplex_qr_5q",
        "distribution_type": "iqp_x_program",
        "num_qubits": 5,
        "x_program_matrix": _SHEPHERD_BREMNER_P_MATRIX,
        "theta": math.pi / 8.0,
        "secret_vector": [1, 0, 0, 0, 0],
        "target_bitstring": "00000",
    },
    # 2. Bremner, Montanaro & Shepherd (2016) [arXiv:1504.07999] Degree-2 Ising IQP Instances
    "iqp_bms_k4": {
        "canonical_name": "bremner_montanaro_shepherd_k4_iqp",
        "distribution_type": "iqp_ising",
        "num_qubits": 4,
        "ising_edges": [
            (0, 1, math.pi / 4.0),
            (0, 2, math.pi / 4.0),
            (0, 3, math.pi / 4.0),
            (1, 2, math.pi / 4.0),
            (1, 3, math.pi / 4.0),
            (2, 3, math.pi / 4.0),
        ],
        "local_phases": [math.pi / 8.0, math.pi / 8.0, math.pi / 8.0, math.pi / 8.0],
        "target_bitstring": "0000",
    },
    "iqp_hypercube_6": {
        "canonical_name": "bms_sparse_prism_6q_iqp",
        "distribution_type": "iqp_ising",
        "num_qubits": 6,
        "ising_edges": [
            (0, 1, math.pi / 4.0),
            (1, 2, math.pi / 4.0),
            (2, 0, math.pi / 4.0),
            (3, 4, math.pi / 4.0),
            (4, 5, math.pi / 4.0),
            (5, 3, math.pi / 4.0),
            (0, 3, math.pi / 4.0),
            (1, 4, math.pi / 4.0),
            (2, 5, math.pi / 4.0),
        ],
        "local_phases": [math.pi / 8.0] * 6,
        "target_bitstring": "000000",
    },
    # 3. Aaronson & Arkhipov (2011) [Zoo #473, arXiv:1011.3245] BosonSampling Benchmarks
    "hong_ou_mandel_2": {
        "canonical_name": "hong_ou_mandel_2photon_2mode",
        "distribution_type": "boson_sampling",
        "num_modes": 2,
        "num_bosons": 2,
        "interferometer_kind": "beam_splitter_50_50",
        "input_fock_state": (1, 1),
        "target_fock_state": (1, 1),
    },
    "boson_qft_4m_3p": {
        "canonical_name": "aaronson_arkhipov_qft_4mode_3photon",
        "distribution_type": "boson_sampling",
        "num_modes": 4,
        "num_bosons": 3,
        "interferometer_kind": "qft",
        "input_fock_state": (1, 1, 1, 0),
        "target_fock_state": (1, 1, 1, 0),
    },
    "boson_haar_4m_2p": {
        "canonical_name": "aaronson_arkhipov_haar_4mode_2photon",
        "distribution_type": "boson_sampling",
        "num_modes": 4,
        "num_bosons": 2,
        "interferometer_kind": "haar",
        "seed": 17,
        "input_fock_state": (1, 1, 0, 0),
        "target_fock_state": (0, 1, 1, 0),
    },
    # 4. Boixo et al. (2018) / Arute et al. (2019) / Bouland et al. (2019) Random Circuit Sampling
    "rcs_boixo_4_d6": {
        "canonical_name": "boixo_brickwork_rcs_4q_d6",
        "distribution_type": "random_circuit",
        "num_qubits": 4,
        "circuit_depth": 6,
        "seed": 2019,
        "target_bitstring": "0101",
    },
    "rcs_supremacy_6_d8": {
        "canonical_name": "supremacy_brickwork_rcs_6q_d8",
        "distribution_type": "random_circuit",
        "num_qubits": 6,
        "circuit_depth": 8,
        "seed": 42,
        "target_bitstring": "010101",
    },
    # 5. Aaronson (2010) & Aaronson–Ambainis (2015) [arXiv:1411.5729] Forrelation / Fourier Sampling
    "forrelation_bent_4": {
        "canonical_name": "aaronson_ambainis_bent_forrelation_4q",
        "distribution_type": "forrelation",
        "num_qubits": 4,
        "oracle_pair_kind": "bent_correlated",
        "target_bitstring": "0000",
    },
    "forrelation_anti_bent_4": {
        "canonical_name": "aaronson_ambainis_anti_bent_forrelation_4q",
        "distribution_type": "forrelation",
        "num_qubits": 4,
        "oracle_pair_kind": "bent_anticorrelated",
        "target_bitstring": "0000",
    },
    "forrelation_unforrelated_4": {
        "canonical_name": "aaronson_ambainis_unforrelated_4q",
        "distribution_type": "forrelation",
        "num_qubits": 4,
        "oracle_pair_kind": "unforrelated",
        "target_bitstring": "0000",
    },
    # 6. Childs, Li, Liu, Wang & Zhang (2022) [Zoo #475, arXiv:2210.06539] Log-Concave Sampling
    "log_concave_gaussian_2d": {
        "canonical_name": "childs_et_al_anisotropic_gaussian_2d",
        "distribution_type": "log_concave",
        "dimension_d": 2,
        "bits_per_dim": 2,
        "box_radius": 2.0,
        "potential_kind": "correlated_quadratic",
        "strong_convexity_alpha": 1.0,
        "smoothness_l": 4.0,
        "precision_matrix": [[2.5, -1.5], [-1.5, 2.5]],  # eigenvalues 1.0 and 4.0 -> kappa = 4.0!
        "mean_vector": [0.35, -0.25],
    },
    "log_concave_separable_2d": {
        "canonical_name": "childs_et_al_separable_gaussian_2d",
        "distribution_type": "log_concave",
        "dimension_d": 2,
        "bits_per_dim": 2,
        "box_radius": 2.0,
        "potential_kind": "separable_quadratic",
        "strong_convexity_alpha": 1.0,
        "smoothness_l": 3.0,
        "precision_matrix": [[1.0, 0.0], [0.0, 3.0]],  # diagonal -> strictly separable!
        "mean_vector": [0.4, -0.3],
    },
    "log_concave_logistic_1d": {
        "canonical_name": "childs_et_al_bayesian_logistic_1d",
        "distribution_type": "log_concave",
        "dimension_d": 1,
        "bits_per_dim": 4,
        "box_radius": 2.5,
        "potential_kind": "bayesian_logistic",
        "strong_convexity_alpha": 1.0,
        "smoothness_l": 2.25,
        "logistic_features": [(1.4, 1), (0.9, 1), (-1.1, -1), (1.7, 1), (-0.6, 1)],
    },
}


def compute_log_concave_annealing_schedule(
    dimension_d: int,
    strong_convexity_alpha: float = 1.0,
    smoothness_l: float = 4.0,
    box_radius: float = 2.0,
) -> dict[str, Any]:
    """Construct the geometric inverse-temperature cooling schedule
    $0 < \\beta_1 < \\beta_2 < \\dots < \\beta_M = 1$ from **Childs, Li, Liu, Wang & Zhang**
    (`arXiv:2210.06539` [Zoo #475], Section 4 / Theorem 1.2) for Quantum Walk / MALA
    Simulated Annealing of an $\\alpha$-strongly convex, $L$-smooth potential $f : \\mathbb{R}^d \\to \\mathbb{R}$.

    Starts at $\\beta_1 = \\min\\!\\left(1, \\frac{1}{\\max(1, L R^2)}\\right)$ (warm Gaussian regime)
    and multiplies by $1 + \\frac{1}{\\sqrt{d}}$ until $\\beta_M = 1$, requiring only
    $M = \\mathcal{O}(\\sqrt{d} \\log(L R^2))$ annealing stages with bounded warm-start overlap!
    """
    d = max(1, int(dimension_d))
    alpha = max(1e-9, float(strong_convexity_alpha))
    lip_l = max(alpha, float(smoothness_l))
    kappa = lip_l / alpha
    r_box = max(0.25, float(box_radius))

    beta_init = min(0.5, 1.0 / max(2.0, lip_l * (r_box**2)))
    ratio = 1.0 + 1.0 / math.sqrt(float(d))
    betas: list[float] = [beta_init]
    cur = beta_init
    while cur < 1.0 - 1e-12:
        cur = min(1.0, cur * ratio)
        betas.append(float(cur))

    # Spectral gap of reversible MALA Markov chain scales as Omega(1 / (kappa * d)) [Zoo #475]
    classical_gap = 1.0 / max(1.0, kappa * d)
    quantum_szegedy_phase_gap = math.sqrt(classical_gap)

    return {
        "dimension_d": d,
        "condition_number_kappa": float(kappa),
        "strong_convexity_alpha": float(alpha),
        "smoothness_l": float(lip_l),
        "num_annealing_stages": len(betas),
        "inverse_temperatures": betas,
        "step_growth_ratio": float(ratio),
        "classical_mala_spectral_gap_lb": float(classical_gap),
        "quantum_szegedy_phase_gap_lb": float(quantum_szegedy_phase_gap),
        "quantum_sampling_queries_est": int(math.ceil(math.sqrt(kappa) * d * max(1.0, math.log2(kappa * d + 2.0)))),
        "classical_ula_first_order_queries_est": int(math.ceil(kappa * d)),
        "quantum_zeroth_order_uld_queries_est": int(math.ceil(math.sqrt(kappa) * (d**1.5))),
    }


def evaluate_shepherd_bremner_matroid_bias(
    x_program_matrix: Any,
    secret_vector: Sequence[int] | Any,
    theta: float = math.pi / 8.0,
) -> dict[str, Any]:
    """Exact polynomial/matroid-kernel evaluator for **Shepherd & Bremner's X-Program Bias Theorem**
    (`arXiv:0809.0847` [Zoo #474], Section 2 & Section 4):

    Given $P \\in \\mathbb{F}_2^{m \\times n}$, secret $s \\in \\mathbb{F}_2^n \\setminus \\{0\\}$, and angle $\\theta$:
    1. Filters to the active submatrix $P_s = \\{p^{(r)} : p^{(r)} \\cdot s \\equiv 1 \\pmod 2\\}$ ($m_s$ rows);
       all rows orthogonal to $s$ cancel **identically** regardless of $n$!
    2. Computes the binary matroid cycle code $\\mathcal{C}(P_s) = \\ker_{\\mathbb{F}_2}(P_s^T) \\subseteq \\mathbb{F}_2^{m_s}$
       (every $c \\in \\mathcal{C}(P_s)$ automatically has even Hamming weight $|c| \\equiv 0 \\pmod 2$!).
    3. Evaluates exact parity expectation and Shepherd–Bremner bias without $2^n$ statevector simulation:
       $$\\langle Z^s \\rangle = \\sum_{c \\in \\ker_{\\mathbb{F}_2}(P_s^T)} (\\cos 2\\theta)^{m_s - |c|} (-1)^{|c|/2} (\\sin 2\\theta)^{|c|},
       \\qquad \\Pr[s \\cdot y \\equiv 0] = \\frac{1 + \\langle Z^s \\rangle}{2}.$$
    """
    p_mat = np.asarray(x_program_matrix, dtype=int) % 2
    s_vec = np.asarray(secret_vector, dtype=int).reshape(-1) % 2
    if p_mat.ndim != 2 or p_mat.shape[1] != s_vec.shape[0]:
        raise ValueError("x_program_matrix shape (m, n) must match secret_vector length n.")

    odd_mask = ((p_mat @ s_vec) % 2) == 1
    p_s = p_mat[odd_mask]
    m_total = int(p_mat.shape[0])
    m_s = int(p_s.shape[0])
    m_cancelled = m_total - m_s

    if m_s == 0:
        return {
            "total_rows_m": m_total,
            "active_rows_ms": 0,
            "cancelled_orthogonal_rows": m_cancelled,
            "matroid_rank": 0,
            "matroid_nullity": 0,
            "all_cycles_even_weight": True,
            "is_doubly_even_code": True,
            "expected_z_parity": 1.0,
            "bias_prob_zero": 1.0,
            "classical_bound_exceeded": True,
        }

    _, pivs = _gf2_rref(p_s.T)
    rank_ps = len(pivs)
    null_basis = _gf2_nullspace(p_s.T).astype(int)
    nullity = int(null_basis.shape[0])

    if nullity > 20:
        return {
            "total_rows_m": m_total,
            "active_rows_ms": m_s,
            "cancelled_orthogonal_rows": m_cancelled,
            "matroid_rank": rank_ps,
            "matroid_nullity": nullity,
            "exact_cycle_sum_available": False,
        }

    c2 = math.cos(2.0 * float(theta))
    s2 = math.sin(2.0 * float(theta))
    wt_hist = [0] * (m_s + 1)
    all_even = True
    doubly_even = True
    exp_zs = 0.0

    cw = np.zeros(m_s, dtype=np.uint8)
    wt_hist[0] = 1
    exp_zs += c2**m_s
    prev_gray = 0
    for step in range(1, 1 << nullity):
        gray = step ^ (step >> 1)
        diff_bit = (gray ^ prev_gray).bit_length() - 1
        cw ^= null_basis[diff_bit].astype(np.uint8)
        w = int(np.sum(cw))
        wt_hist[w] += 1
        if w % 2 != 0:
            all_even = False
        else:
            if w % 4 != 0:
                doubly_even = False
            sign = -1.0 if ((w // 2) & 1) else 1.0
            exp_zs += sign * (c2 ** (m_s - w)) * (s2**w)
        prev_gray = gray

    bias_p0 = 0.5 * (1.0 + exp_zs)
    return {
        "total_rows_m": m_total,
        "active_rows_ms": m_s,
        "cancelled_orthogonal_rows": m_cancelled,
        "matroid_rank": rank_ps,
        "matroid_nullity": nullity,
        "cycle_weight_spectrum": wt_hist,
        "all_cycles_even_weight": all_even,
        "is_doubly_even_code": doubly_even,
        "expected_z_parity": float(exp_zs),
        "bias_prob_zero": float(bias_p0),
        "matches_cos_sq_pi_8": bool(abs(bias_p0 - math.cos(math.pi / 8.0) ** 2) <= 1e-11),
        "classical_bound_exceeded": bool(bias_p0 > 0.75 + 1e-9),
    }


def _parse_symbolic_or_float(val: Any, default_val: float) -> Any:
    if val is None:
        return default_val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, sp.Basic):
        return val
    if isinstance(val, str):
        expr = sp.sympify(val.strip())
        return float(expr.evalf()) if not expr.free_symbols else expr
    return float(val)


def resolve_probabilistic_sampling_specification(
    instance: Any = "shepherd_bremner_qr_5",
    *,
    distribution_type: str | None = None,
    num_qubits: int | None = None,
    x_program_matrix: Any = None,
    theta: Any = None,
    ising_edges: list[Any] | None = None,
    local_phases: list[float] | None = None,
    secret_vector: list[int] | None = None,
    num_modes: int | None = None,
    num_bosons: int | None = None,
    interferometer_unitary: Any = None,
    input_fock_state: Sequence[int] | None = None,
    target_fock_state: Sequence[int] | None = None,
    circuit_depth: int | None = None,
    seed: int | None = None,
    oracle_f_phases: list[int] | None = None,
    oracle_g_phases: list[int] | None = None,
    dimension_d: int | None = None,
    bits_per_dim: int | None = None,
    box_radius: float | None = None,
    strong_convexity_alpha: float | None = None,
    smoothness_l: float | None = None,
    precision_matrix: Any = None,
    mean_vector: list[float] | None = None,
    target_bitstring: str | None = None,
) -> dict[str, Any]:
    """Normalize named, parametric/regex, or custom specifications for *Probabilistic Sampling*."""
    # Check custom overrides first if instance is None or dict
    if isinstance(instance, dict):
        d_in = dict(instance)
        return resolve_probabilistic_sampling_specification(
            d_in.get("instance"),
            distribution_type=distribution_type or d_in.get("distribution_type"),
            num_qubits=num_qubits or d_in.get("num_qubits"),
            x_program_matrix=x_program_matrix if x_program_matrix is not None else d_in.get("x_program_matrix"),
            theta=theta if theta is not None else d_in.get("theta"),
            ising_edges=ising_edges if ising_edges is not None else d_in.get("ising_edges"),
            local_phases=local_phases if local_phases is not None else d_in.get("local_phases"),
            secret_vector=secret_vector if secret_vector is not None else d_in.get("secret_vector"),
            num_modes=num_modes or d_in.get("num_modes"),
            num_bosons=num_bosons or d_in.get("num_bosons"),
            interferometer_unitary=interferometer_unitary if interferometer_unitary is not None else d_in.get("interferometer_unitary"),
            input_fock_state=input_fock_state if input_fock_state is not None else d_in.get("input_fock_state"),
            target_fock_state=target_fock_state if target_fock_state is not None else d_in.get("target_fock_state"),
            circuit_depth=circuit_depth or d_in.get("circuit_depth"),
            seed=seed if seed is not None else d_in.get("seed"),
            oracle_f_phases=oracle_f_phases if oracle_f_phases is not None else d_in.get("oracle_f_phases"),
            oracle_g_phases=oracle_g_phases if oracle_g_phases is not None else d_in.get("oracle_g_phases"),
            dimension_d=dimension_d or d_in.get("dimension_d"),
            bits_per_dim=bits_per_dim or d_in.get("bits_per_dim"),
            box_radius=box_radius or d_in.get("box_radius"),
            strong_convexity_alpha=strong_convexity_alpha or d_in.get("strong_convexity_alpha"),
            smoothness_l=smoothness_l or d_in.get("smoothness_l"),
            precision_matrix=precision_matrix if precision_matrix is not None else d_in.get("precision_matrix"),
            mean_vector=mean_vector if mean_vector is not None else d_in.get("mean_vector"),
            target_bitstring=target_bitstring or d_in.get("target_bitstring"),
        )

    name_key = str(instance).strip().lower() if isinstance(instance, str) and instance.strip() else ""

    # Parametric scalable families (e.g., iqp_sparse_n500, boson_qft_m400_n20, rcs_brickwork_n100_d40, log_concave_gaussian_d50_b12)
    m_iqp_sp = re.fullmatch(r"iqp_sparse_n(\d+)", name_key)
    if m_iqp_sp:
        n_q = max(2, int(m_iqp_sp.group(1)))
        deg_sp = max(2, int(math.ceil(2.0 * math.log2(n_q))))
        edges_sp = [((i) % n_q, (i + step) % n_q, math.pi / 4.0) for step in range(1, min(n_q, deg_sp // 2 + 1)) for i in range(min(n_q, 64))]
        return {
            "label": name_key,
            "distribution_type": "iqp_ising",
            "num_qubits": n_q,
            "ising_edges": edges_sp,
            "num_ising_edges": (n_q * deg_sp) // 2,
            "local_phases": [math.pi / 8.0] * min(n_q, 64),
            "theta": _parse_symbolic_or_float(theta, math.pi / 8.0),
            "target_bitstring": target_bitstring or ("0" * min(n_q, 32)),
            "parametric_large_scale": n_q > 20,
        }

    m_bos_sc = re.fullmatch(r"boson_qft_m(\d+)_n(\d+)", name_key)
    if m_bos_sc:
        m_val = max(2, int(m_bos_sc.group(1)))
        n_bos = max(1, int(m_bos_sc.group(2)))
        q_per = max(1, int(math.ceil(math.log2(m_val))))
        in_fock = tuple(1 if i < n_bos else 0 for i in range(min(m_val, max(n_bos, 16))))
        return {
            "label": name_key,
            "distribution_type": "boson_sampling",
            "num_modes": m_val,
            "num_bosons": n_bos,
            "qubits_per_boson": q_per,
            "num_qubits": n_bos * q_per,
            "interferometer_kind": "qft",
            "interferometer_unitary": _qft_interferometer_unitary(m_val) if m_val <= 32 else None,
            "input_fock_state": in_fock,
            "target_fock_state": in_fock,
            "parametric_large_scale": (m_val > 16 or n_bos > 8 or n_bos * q_per > 16),
        }

    m_rcs_sc = re.fullmatch(r"rcs_brickwork_n(\d+)_d(\d+)", name_key)
    if m_rcs_sc:
        n_q = max(2, int(m_rcs_sc.group(1)))
        d_c = max(1, int(m_rcs_sc.group(2)))
        return {
            "label": name_key,
            "distribution_type": "random_circuit",
            "num_qubits": n_q,
            "circuit_depth": d_c,
            "seed": int(seed if seed is not None else 2019),
            "target_bitstring": target_bitstring or ("0" * min(n_q, 32)),
            "parametric_large_scale": n_q > 16,
        }

    m_lc_sc = re.fullmatch(r"log_concave_gaussian_d(\d+)_b(\d+)", name_key)
    if m_lc_sc:
        d_val = max(1, int(m_lc_sc.group(1)))
        b_val = max(1, int(m_lc_sc.group(2)))
        alpha_v = float(strong_convexity_alpha if strong_convexity_alpha is not None else 1.0)
        lip_v = float(smoothness_l if smoothness_l is not None else 5.0)
        return {
            "label": name_key,
            "distribution_type": "log_concave",
            "dimension_d": d_val,
            "bits_per_dim": b_val,
            "num_qubits": d_val * b_val,
            "box_radius": float(box_radius if box_radius is not None else 2.5),
            "potential_kind": "separable_quadratic",
            "strong_convexity_alpha": alpha_v,
            "smoothness_l": lip_v,
            "parametric_large_scale": (d_val * b_val) > 14,
        }

    # Custom user specification when explicit matrices / edges / unitaries / potentials are supplied
    has_custom = any(
        v is not None
        for v in (
            x_program_matrix,
            ising_edges,
            interferometer_unitary,
            oracle_f_phases,
            precision_matrix,
        )
    )
    if name_key in _NAMED_SAMPLING_INSTANCES and not (has_custom and name_key == "shepherd_bremner_qr_5" and distribution_type is not None):
        base = dict(_NAMED_SAMPLING_INSTANCES[name_key])
    elif not has_custom and not distribution_type and not name_key:
        base = dict(_NAMED_SAMPLING_INSTANCES["shepherd_bremner_qr_5"])
    elif name_key and name_key not in _NAMED_SAMPLING_INSTANCES and not has_custom and distribution_type is None:
        raise ValueError(
            f"Unknown Probabilistic Sampling instance '{instance}'. "
            f"Supported named instances: {sorted(_NAMED_SAMPLING_INSTANCES.keys())}."
        )
    else:
        base = {"canonical_name": name_key or "custom_probabilistic_sampling"}

    dt = str(
        distribution_type
        or base.get("distribution_type")
        or (
            "iqp_x_program"
            if x_program_matrix is not None
            else (
                "iqp_ising"
                if ising_edges is not None
                else (
                    "boson_sampling"
                    if (interferometer_unitary is not None or num_modes is not None or num_bosons is not None)
                    else (
                        "forrelation"
                        if oracle_f_phases is not None
                        else (
                            "log_concave"
                            if (precision_matrix is not None or dimension_d is not None)
                            else "random_circuit"
                        )
                    )
                )
            )
        )
    ).lower().strip()

    label = str(base.get("canonical_name", name_key or dt))

    if dt == "iqp_x_program":
        p_raw = x_program_matrix if x_program_matrix is not None else base.get("x_program_matrix", _SHEPHERD_BREMNER_P_MATRIX)
        p_arr = np.asarray(p_raw, dtype=int) % 2
        if p_arr.ndim != 2 or p_arr.shape[1] == 0:
            raise ValueError("x_program_matrix must be a non-empty 2D binary matrix of shape (m, n).")
        n_q = int(p_arr.shape[1])
        th_val = _parse_symbolic_or_float(theta if theta is not None else base.get("theta"), math.pi / 8.0)
        s_raw = secret_vector if secret_vector is not None else base.get("secret_vector")
        s_arr = (np.asarray(s_raw, dtype=int).reshape(-1) % 2) if s_raw is not None else None
        return {
            "label": label,
            "distribution_type": "iqp_x_program",
            "num_qubits": n_q,
            "x_program_matrix": p_arr,
            "theta": th_val,
            "secret_vector": s_arr,
            "target_bitstring": str(target_bitstring or base.get("target_bitstring") or ("0" * n_q)),
            "parametric_large_scale": n_q > 18,
        }

    if dt == "iqp_ising":
        raw_edges = ising_edges if ising_edges is not None else base.get("ising_edges", [(0, 1, math.pi / 4.0)])
        parsed_edges: list[tuple[int, int, float]] = []
        max_v = 0
        for e in raw_edges:
            u_i, v_i = int(e[0]), int(e[1])
            w_i = float(e[2]) if len(e) > 2 else (math.pi / 4.0)
            parsed_edges.append((u_i, v_i, w_i))
            max_v = max(max_v, u_i + 1, v_i + 1)
        n_q = int(num_qubits or base.get("num_qubits") or max(2, max_v))
        loc_ph = list(local_phases if local_phases is not None else base.get("local_phases", [math.pi / 8.0] * n_q))
        if len(loc_ph) < n_q:
            loc_ph.extend([0.0] * (n_q - len(loc_ph)))
        th_val = _parse_symbolic_or_float(theta, math.pi / 8.0)
        return {
            "label": label,
            "distribution_type": "iqp_ising",
            "num_qubits": n_q,
            "ising_edges": parsed_edges,
            "num_ising_edges": len(parsed_edges),
            "local_phases": [float(v) for v in loc_ph[:n_q]],
            "theta": th_val,
            "has_explicit_theta_override": theta is not None,
            "target_bitstring": str(target_bitstring or base.get("target_bitstring") or ("0" * n_q)),
            "parametric_large_scale": n_q > 18,
        }

    if dt == "boson_sampling":
        u_custom = interferometer_unitary if interferometer_unitary is not None else base.get("interferometer_unitary")
        if u_custom is not None:
            u_mat = np.asarray(u_custom, dtype=complex)
            m_val = int(u_mat.shape[0])
            kind_u = "custom"
        else:
            m_val = int(num_modes or base.get("num_modes", 4))
            kind_u = str(base.get("interferometer_kind", "qft"))
            if kind_u == "beam_splitter_50_50" and m_val == 2:
                u_mat = np.array([[1.0, 1.0j], [1.0j, 1.0]], dtype=complex) / math.sqrt(2.0)
            elif kind_u == "haar":
                u_mat = _deterministic_haar_unitary(m_val, int(seed if seed is not None else base.get("seed", 17)))
            else:
                u_mat = _qft_interferometer_unitary(m_val)
        n_bos = int(num_bosons or base.get("num_bosons") or (sum(input_fock_state) if input_fock_state is not None else min(2, m_val)))
        in_f = tuple(
            int(c)
            for c in (
                input_fock_state
                if input_fock_state is not None
                else base.get("input_fock_state", tuple(1 if i < n_bos else 0 for i in range(m_val)))
            )
        )
        if len(in_f) != m_val or sum(in_f) != n_bos:
            raise ValueError(f"input_fock_state {in_f} must have length num_modes={m_val} and sum num_bosons={n_bos}.")
        tgt_f = tuple(
            int(c)
            for c in (
                target_fock_state
                if target_fock_state is not None
                else base.get("target_fock_state", in_f)
            )
        )
        if len(tgt_f) != m_val or sum(tgt_f) != n_bos:
            raise ValueError(f"target_fock_state {tgt_f} must have length num_modes={m_val} and sum num_bosons={n_bos}.")
        q_per = max(1, int(math.ceil(math.log2(max(2, m_val)))))
        tot_q = n_bos * q_per
        return {
            "label": label,
            "distribution_type": "boson_sampling",
            "num_modes": m_val,
            "num_bosons": n_bos,
            "qubits_per_boson": q_per,
            "num_qubits": tot_q,
            "interferometer_kind": kind_u,
            "interferometer_unitary": u_mat,
            "input_fock_state": in_f,
            "target_fock_state": tgt_f,
            "parametric_large_scale": (tot_q > 14 or n_bos > 8),
        }

    if dt == "forrelation":
        n_q = int(num_qubits or base.get("num_qubits") or (int(round(math.log2(len(oracle_f_phases)))) if oracle_f_phases is not None else 4))
        dim = 1 << min(n_q, 20)
        kind_o = str(base.get("oracle_pair_kind", "custom" if oracle_f_phases is not None else "bent_correlated"))
        if n_q <= 16:
            if oracle_f_phases is not None and oracle_g_phases is not None:
                f_vec = np.array([1.0 if float(v) >= 0 else -1.0 for v in oracle_f_phases], dtype=float)
                g_vec = np.array([1.0 if float(v) >= 0 else -1.0 for v in oracle_g_phases], dtype=float)
            else:
                # Maiorana-McFarland bent function on even n_q (or semi-bent on odd n_q)
                half = n_q // 2
                f_vec = np.ones(dim, dtype=float)
                g_vec = np.ones(dim, dtype=float)
                for u in range(dim):
                    bits = [(u >> (n_q - 1 - j)) & 1 for j in range(n_q)]
                    ip = sum(bits[2 * p] * bits[2 * p + 1] for p in range(half)) % 2
                    f_val = -1.0 if ip else 1.0
                    f_vec[u] = f_val
                    if kind_o == "bent_correlated":
                        g_vec[u] = f_val
                    elif kind_o == "bent_anticorrelated":
                        g_vec[u] = -f_val
                    else:
                        # Exact orthogonal unforrelated pair: f(x) = (-1)^{x_0 x_1}, g(y) = (-1)^{(1-y_0)(1-y_1)} -> Phi(f, g) == 0!
                        f_vec[u] = -1.0 if (bits[0] * bits[1]) else 1.0
                        g_vec[u] = -1.0 if ((1 - bits[0]) * (1 - bits[1])) else 1.0
        else:
            f_vec = None
            g_vec = None
        return {
            "label": label,
            "distribution_type": "forrelation",
            "num_qubits": n_q,
            "oracle_pair_kind": kind_o,
            "oracle_f_phases": f_vec,
            "oracle_g_phases": g_vec,
            "target_bitstring": str(target_bitstring or base.get("target_bitstring") or ("0" * min(n_q, 32))),
            "parametric_large_scale": n_q > 16,
        }

    if dt == "log_concave":
        d_val = int(dimension_d or base.get("dimension_d", 2))
        b_val = int(bits_per_dim or base.get("bits_per_dim", 2))
        n_q = d_val * b_val
        r_box = float(box_radius or base.get("box_radius", 2.0))
        pot_kind = str(base.get("potential_kind", "correlated_quadratic" if precision_matrix is not None else "separable_quadratic"))
        prec_raw = precision_matrix if precision_matrix is not None else base.get("precision_matrix")
        if prec_raw is not None:
            q_mat = np.asarray(prec_raw, dtype=float)
            evals_q = np.linalg.eigvalsh(0.5 * (q_mat + q_mat.T))
            alpha_v = float(strong_convexity_alpha if strong_convexity_alpha is not None else max(1e-6, float(np.min(evals_q))))
            lip_v = float(smoothness_l if smoothness_l is not None else max(alpha_v, float(np.max(evals_q))))
            off_diag_norm = float(np.linalg.norm(q_mat - np.diag(np.diag(q_mat))))
            is_sep = off_diag_norm <= 1e-12
        else:
            q_mat = None
            alpha_v = float(strong_convexity_alpha if strong_convexity_alpha is not None else base.get("strong_convexity_alpha", 1.0))
            lip_v = float(smoothness_l if smoothness_l is not None else base.get("smoothness_l", 3.0))
            is_sep = pot_kind in ("separable_quadratic", "bayesian_logistic") and d_val >= 1
        mu_raw = mean_vector if mean_vector is not None else base.get("mean_vector", [0.0] * d_val)
        mu_vec = np.asarray(mu_raw, dtype=float).reshape(-1)
        if len(mu_vec) < d_val:
            mu_vec = np.pad(mu_vec, (0, d_val - len(mu_vec)))
        return {
            "label": label,
            "distribution_type": "log_concave",
            "dimension_d": d_val,
            "bits_per_dim": b_val,
            "num_qubits": n_q,
            "box_radius": r_box,
            "potential_kind": pot_kind,
            "is_separable": bool(is_sep),
            "strong_convexity_alpha": alpha_v,
            "smoothness_l": lip_v,
            "condition_number_kappa": float(lip_v / max(1e-9, alpha_v)),
            "precision_matrix": q_mat,
            "mean_vector": mu_vec[:d_val],
            "logistic_features": base.get("logistic_features", [(1.4, 1), (0.9, 1), (-1.1, -1)]),
            "target_bitstring": str(target_bitstring or ("0" * min(n_q, 32))),
            "parametric_large_scale": n_q > 14,
        }

    # Default: Random Circuit Sampling ("random_circuit")
    n_q = int(num_qubits or base.get("num_qubits", 4))
    d_c = int(circuit_depth or base.get("circuit_depth", 6))
    sd = int(seed if seed is not None else base.get("seed", 2019))
    return {
        "label": label,
        "distribution_type": "random_circuit",
        "num_qubits": n_q,
        "circuit_depth": d_c,
        "seed": sd,
        "target_bitstring": str(target_bitstring or base.get("target_bitstring") or ("0" * min(n_q, 32))),
        "parametric_large_scale": n_q > 16,
    }


@dataclass
class ProbabilisticSamplingParams:
    """Problem specification for *Probabilistic Sampling* (`probabilistic_sampling`)."""

    instance: Any = "shepherd_bremner_qr_5"
    distribution_type: SamplingDistributionType | None = None
    num_qubits: int | None = None
    x_program_matrix: Any = None
    theta: Any = None
    ising_edges: list[Any] | None = None
    local_phases: list[float] | None = None
    secret_vector: list[int] | None = None
    num_modes: int | None = None
    num_bosons: int | None = None
    interferometer_unitary: Any = None
    input_fock_state: tuple[int, ...] | None = None
    target_fock_state: tuple[int, ...] | None = None
    circuit_depth: int | None = None
    seed: int | None = None
    oracle_f_phases: list[int] | None = None
    oracle_g_phases: list[int] | None = None
    dimension_d: int | None = None
    bits_per_dim: int | None = None
    box_radius: float | None = None
    strong_convexity_alpha: float | None = None
    smoothness_l: float | None = None
    precision_matrix: Any = None
    mean_vector: list[float] | None = None
    target_bitstring: str | None = None
    estimate_normalizing_constant: bool = False
    quadrature: Literal["real", "imag"] = "real"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbabilisticSamplingParams:
        quad = str(data.get("quadrature", "real")).lower().strip()
        if quad not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad}'.")
        th_raw = data.get("theta", data.get("evaluation_angle"))
        th_parsed = _parse_symbolic_or_float(th_raw, math.pi / 8.0) if th_raw is not None else None
        in_f = tuple(int(v) for v in data["input_fock_state"]) if data.get("input_fock_state") is not None else None
        tgt_f = tuple(int(v) for v in data["target_fock_state"]) if data.get("target_fock_state") is not None else None
        return cls(
            instance=data.get("instance", "shepherd_bremner_qr_5"),
            distribution_type=data.get("distribution_type"),
            num_qubits=int(data["num_qubits"]) if data.get("num_qubits") is not None else None,
            x_program_matrix=data.get("x_program_matrix"),
            theta=th_parsed,
            ising_edges=data.get("ising_edges"),
            local_phases=data.get("local_phases"),
            secret_vector=data.get("secret_vector"),
            num_modes=int(data["num_modes"]) if data.get("num_modes") is not None else None,
            num_bosons=int(data["num_bosons"]) if data.get("num_bosons") is not None else None,
            interferometer_unitary=data.get("interferometer_unitary"),
            input_fock_state=in_f,
            target_fock_state=tgt_f,
            circuit_depth=int(data["circuit_depth"]) if data.get("circuit_depth") is not None else None,
            seed=int(data["seed"]) if data.get("seed") is not None else None,
            oracle_f_phases=data.get("oracle_f_phases"),
            oracle_g_phases=data.get("oracle_g_phases"),
            dimension_d=int(data["dimension_d"]) if data.get("dimension_d") is not None else None,
            bits_per_dim=int(data["bits_per_dim"]) if data.get("bits_per_dim") is not None else None,
            box_radius=float(data["box_radius"]) if data.get("box_radius") is not None else None,
            strong_convexity_alpha=float(data["strong_convexity_alpha"]) if data.get("strong_convexity_alpha") is not None else None,
            smoothness_l=float(data["smoothness_l"]) if data.get("smoothness_l") is not None else None,
            precision_matrix=data.get("precision_matrix"),
            mean_vector=data.get("mean_vector"),
            target_bitstring=data.get("target_bitstring"),
            estimate_normalizing_constant=bool(data.get("estimate_normalizing_constant", False)),
            quadrature=quad,  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class ProbabilisticSamplingHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *Probabilistic Sampling*."""

    method: ProbabilisticSamplingMethod = "auto"
    error_budget: float = 1e-4
    annealing_stages: int | None = None
    qae_ancillas: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbabilisticSamplingHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "iqp_x_program",
            "iqp_degree2_ising",
            "iqp_amplitude_interferometer",
            "boson_sampling_fock",
            "permanent_interferometer",
            "random_circuit_sampling",
            "forrelation_fourier_sampling",
            "forrelation_driving_interferometer",
            "log_concave_grover_rudolph",
            "quantum_mala_walk",
            "log_concave_partition_qae",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Probabilistic Sampling method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            annealing_stages=int(data["annealing_stages"]) if data.get("annealing_stages") is not None else None,
            qae_ancillas=int(data["qae_ancillas"]) if data.get("qae_ancillas") is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def estimate_probabilistic_sampling_complexity_profile(
    resolved: dict[str, Any],
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Compare classical #P / permanent / tensor-network / MCMC complexity against quantum sampling."""
    eps = max(1e-9, float(error_budget))
    dt = resolved["distribution_type"]

    if dt == "boson_sampling":
        m_val = int(resolved["num_modes"])
        n_bos = int(resolved["num_bosons"])
        q_tot = int(resolved["num_qubits"])
        # Ryser / Clifford-Clifford classical BosonSampling scales as O(N * 2^N) per permanent!
        ryser_ops = float(max(1, n_bos) * (2 ** min(n_bos, 500)))
        fock_dim = math.comb(m_val + n_bos - 1, n_bos) if (m_val + n_bos) <= 400 else float("inf")
        return {
            "complexity_regime": "Superpolynomial Hardness modulo PH Collapse & Permanent-of-Gaussians Conjecture [Aaronson & Arkhipov, Zoo #473]",
            "classical_ryser_permanent_ops": ryser_ops,
            "log2_classical_permanent_ops": float(n_bos + math.log2(max(1, n_bos))),
            "fock_hilbert_space_dim": fock_dim,
            "quantum_symmetric_subspace_qubits": q_tot,
            "quantum_clements_beamsplitters": (m_val * (m_val - 1)) // 2,
        }

    if dt in ("iqp_x_program", "iqp_ising"):
        n_q = int(resolved["num_qubits"])
        n_gates = (
            int(resolved["x_program_matrix"].shape[0])
            if dt == "iqp_x_program"
            else int(resolved.get("num_ising_edges", n_q))
        )
        return {
            "complexity_regime": "Superpolynomial IQP Sampling Hardness unless PH Collapses to Level 3 [Shepherd & Bremner, Zoo #474; BJS10; BMS16]",
            "classical_partition_sum_ops": float(2 ** min(n_q, 500)),
            "log2_classical_ops": n_q,
            "quantum_commuting_gates": n_gates,
            "quantum_qubits": n_q,
            "ph_collapse_level": 3,
        }

    if dt == "forrelation":
        n_q = int(resolved["num_qubits"])
        return {
            "complexity_regime": "Optimal Quantum-vs-BPP / PH Query Separation via Forrelation [Aaronson & Ambainis 2015]",
            "classical_randomized_query_lb": float((2 ** (0.5 * min(n_q, 500))) / max(1, n_q)),
            "quantum_oracle_queries": 2,
            "quantum_qubits": n_q,
        }

    if dt == "log_concave":
        sched = compute_log_concave_annealing_schedule(
            int(resolved["dimension_d"]),
            float(resolved["strong_convexity_alpha"]),
            float(resolved["smoothness_l"]),
            float(resolved["box_radius"]),
        )
        return {
            "complexity_regime": "Polynomial Speedup for Log-Concave Sampling & Quadratic 1/eps Normalizing Constant Speedup [Childs et al., Zoo #475]",
            **sched,
            "quantum_partition_queries_est": int(
                math.ceil(math.sqrt(sched["condition_number_kappa"]) * (sched["dimension_d"] ** 1.5) / eps)
            ),
            "classical_partition_mcmc_queries_est": int(
                math.ceil(sched["condition_number_kappa"] * (sched["dimension_d"] ** 2) / (eps * eps))
            ),
        }

    # Random Circuit Sampling
    n_q = int(resolved["num_qubits"])
    d_c = int(resolved.get("circuit_depth", 6))
    tw_est = min(n_q, d_c)
    return {
        "complexity_regime": "Quantum Supremacy / Random Circuit Sampling via Porter-Thomas Anticoncentration [Boixo et al. 2018; Bouland et al. 2019]",
        "classical_schrodinger_feynman_ops": float(2 ** min(tw_est, 500)) * float(n_q * d_c),
        "hilbert_space_dim": float(2 ** min(n_q, 500)),
        "quantum_qubits": n_q,
        "circuit_depth": d_c,
        "haar_expected_linear_xeb": float(((2.0 ** min(n_q, 60)) - 1.0) / ((2.0 ** min(n_q, 60)) + 1.0)),
    }


def analyze_probabilistic_sampling(
    instance: Any = "shepherd_bremner_qr_5",
    *,
    distribution_type: str | None = None,
    num_qubits: int | None = None,
    x_program_matrix: Any = None,
    theta: float | None = None,
    ising_edges: list[Any] | None = None,
    local_phases: list[float] | None = None,
    secret_vector: list[int] | None = None,
    num_modes: int | None = None,
    num_bosons: int | None = None,
    interferometer_unitary: Any = None,
    input_fock_state: Sequence[int] | None = None,
    target_fock_state: Sequence[int] | None = None,
    circuit_depth: int | None = None,
    seed: int | None = None,
    oracle_f_phases: list[int] | None = None,
    oracle_g_phases: list[int] | None = None,
    dimension_d: int | None = None,
    bits_per_dim: int | None = None,
    box_radius: float | None = None,
    strong_convexity_alpha: float | None = None,
    smoothness_l: float | None = None,
    precision_matrix: Any = None,
    mean_vector: list[float] | None = None,
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Comprehensive complexity-theoretic, algebraic, linear-optical, and convex-analytic
    analyzer for *Probabilistic Sampling* (`probabilistic_sampling`).

    - Evaluates **Shepherd–Bremner X-Program matroid cycle spectra** $\\ker_{\\mathbb{F}_2}(P_s^T)$ and
      certifies $\\Pr[s \\cdot y \\equiv 0] = \\cos^2(\\pi/8)$ [Shepherd & Bremner, Zoo #474].
    - Evaluates exact **Aaronson–Arkhipov BosonSampling** Fock distributions via Ryser permanents,
      verifying $\\sum_S P_{\\mathrm{BS}}(S \\leftarrow T) = 1$ and Hong–Ou–Mandel / Tichy suppression [Zoo #473].
    - Computes exact **Porter–Thomas / Linear XEB** $\\mathcal{F}_{\\mathrm{XEB}}(p, p)$ and collision
      entropy $H_2(p)$ for IQP and Random Circuit Sampling.
    - Evaluates exact **Aaronson–Ambainis Forrelation** $\\Phi(f, g)$ and Walsh–Hadamard bentness.
    - Computes **Childs–Li–Liu–Wang–Zhang** geometric annealing schedules, condition numbers $\\kappa = L/\\alpha$,
      exact discretized log-concave moments, and normalizing constants $Z_f$ [Zoo #475].
    - Scales analytically to **500–10,000+ qubits/modes** without exponential state allocation!
    """
    from tqg.algorithms.approximation_simulation.probabilistic_sampling.common import (
        compute_distribution_diagnostics,
        evaluate_boson_sampling_exact,
        evaluate_forrelation_exact,
        evaluate_iqp_distribution_exact,
        evaluate_log_concave_exact,
        evaluate_rcs_distribution_exact,
    )

    resolved = resolve_probabilistic_sampling_specification(
        instance,
        distribution_type=distribution_type,
        num_qubits=num_qubits,
        x_program_matrix=x_program_matrix,
        theta=theta,
        ising_edges=ising_edges,
        local_phases=local_phases,
        secret_vector=secret_vector,
        num_modes=num_modes,
        num_bosons=num_bosons,
        interferometer_unitary=interferometer_unitary,
        input_fock_state=input_fock_state,
        target_fock_state=target_fock_state,
        circuit_depth=circuit_depth,
        seed=seed,
        oracle_f_phases=oracle_f_phases,
        oracle_g_phases=oracle_g_phases,
        dimension_d=dimension_d,
        bits_per_dim=bits_per_dim,
        box_radius=box_radius,
        strong_convexity_alpha=strong_convexity_alpha,
        smoothness_l=smoothness_l,
        precision_matrix=precision_matrix,
        mean_vector=mean_vector,
    )
    dt = resolved["distribution_type"]
    comp = estimate_probabilistic_sampling_complexity_profile(resolved, error_budget=error_budget)

    if resolved.get("parametric_large_scale", False):
        out_large: dict[str, Any] = {
            "label": resolved["label"],
            "distribution_type": dt,
            "num_qubits": int(resolved["num_qubits"]),
            "exact_available": False,
            "complexity": comp,
        }
        if dt == "boson_sampling":
            out_large["num_modes"] = int(resolved["num_modes"])
            out_large["num_bosons"] = int(resolved["num_bosons"])
            out_large["in_no_collision_regime"] = bool(resolved["num_modes"] >= resolved["num_bosons"] ** 2)
        elif dt == "log_concave":
            out_large["dimension_d"] = int(resolved["dimension_d"])
            out_large["bits_per_dim"] = int(resolved["bits_per_dim"])
            out_large["annealing_schedule"] = compute_log_concave_annealing_schedule(
                int(resolved["dimension_d"]),
                float(resolved["strong_convexity_alpha"]),
                float(resolved["smoothness_l"]),
                float(resolved["box_radius"]),
            )
        return out_large

    if dt in ("iqp_x_program", "iqp_ising"):
        iqp_info = evaluate_iqp_distribution_exact(resolved)
        stats = compute_distribution_diagnostics(iqp_info["probabilities"], iqp_info["probabilities"])
        res_iqp: dict[str, Any] = {
            "label": resolved["label"],
            "distribution_type": dt,
            "num_qubits": int(resolved["num_qubits"]),
            "exact_available": True,
            "target_bitstring": resolved["target_bitstring"],
            "target_probability": iqp_info["target_probability"],
            "target_amplitude_real": iqp_info["target_amplitude_real"],
            "target_amplitude_imag": iqp_info["target_amplitude_imag"],
            **stats,
            "complexity": comp,
        }
        if dt == "iqp_x_program" and resolved.get("secret_vector") is not None:
            matroid = evaluate_shepherd_bremner_matroid_bias(
                resolved["x_program_matrix"],
                resolved["secret_vector"],
                float(resolved["theta"]),
            )
            res_iqp["shepherd_bremner_matroid"] = matroid
            res_iqp["secret_bias_prob_zero"] = matroid["bias_prob_zero"]
            res_iqp["secret_expected_z_parity"] = matroid["expected_z_parity"]
            res_iqp["matroid_statevector_agreement"] = bool(
                abs(iqp_info["secret_bias_prob_zero"] - matroid["bias_prob_zero"]) <= 1e-11
            )
        return res_iqp

    if dt == "boson_sampling":
        bs_info = evaluate_boson_sampling_exact(resolved)
        return {
            "label": resolved["label"],
            "distribution_type": dt,
            "num_modes": int(resolved["num_modes"]),
            "num_bosons": int(resolved["num_bosons"]),
            "num_qubits": int(resolved["num_qubits"]),
            "exact_available": True,
            **bs_info,
            "complexity": comp,
        }

    if dt == "forrelation":
        forr_info = evaluate_forrelation_exact(resolved)
        return {
            "label": resolved["label"],
            "distribution_type": dt,
            "num_qubits": int(resolved["num_qubits"]),
            "exact_available": True,
            **forr_info,
            "complexity": comp,
        }

    if dt == "log_concave":
        lc_info = evaluate_log_concave_exact(resolved)
        sched = compute_log_concave_annealing_schedule(
            int(resolved["dimension_d"]),
            float(resolved["strong_convexity_alpha"]),
            float(resolved["smoothness_l"]),
            float(resolved["box_radius"]),
        )
        return {
            "label": resolved["label"],
            "distribution_type": dt,
            "dimension_d": int(resolved["dimension_d"]),
            "bits_per_dim": int(resolved["bits_per_dim"]),
            "num_qubits": int(resolved["num_qubits"]),
            "is_separable": bool(resolved["is_separable"]),
            "exact_available": True,
            **lc_info,
            "annealing_schedule": sched,
            "complexity": comp,
        }

    # Random Circuit Sampling
    rcs_info = evaluate_rcs_distribution_exact(resolved)
    stats_rcs = compute_distribution_diagnostics(rcs_info["probabilities"], rcs_info["probabilities"])
    return {
        "label": resolved["label"],
        "distribution_type": dt,
        "num_qubits": int(resolved["num_qubits"]),
        "circuit_depth": int(resolved["circuit_depth"]),
        "exact_available": True,
        "target_bitstring": resolved["target_bitstring"],
        "target_probability": rcs_info["target_probability"],
        **stats_rcs,
        "complexity": comp,
    }
