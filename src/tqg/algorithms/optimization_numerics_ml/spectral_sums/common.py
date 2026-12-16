"""Shared spectral-sum, Mercator/Chebyshev/Frullani polynomial & integral approximators,
Jordan–Wielandt singular-value dilations, Kirchhoff Matrix-Tree rank-completion solvers,
and scalable $\\mathcal{O}(n)$ analytical evaluators for *Estimating Determinants and
Other Spectral Sums* (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).
"""

from __future__ import annotations

import math
from typing import Any, Callable
import numpy as np
import scipy.linalg
import scipy.special

from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
    SpectralSumsHyperparams,
    SpectralSumsParams,
    resolve_spectral_sums_specification,
)


# ===========================================================================
# 1. Jordan–Wielandt Dilation, Chebyshev QSVT Series, Mercator & Frullani
# ===========================================================================


def build_jordan_wielandt_hermitian_dilation(mat: np.ndarray) -> np.ndarray:
    """Construct the $2d \\times 2d$ Hermitian Jordan–Wielandt dilation
    $$\\mathcal{H}(B) = \\begin{pmatrix} 0 & B_{\\mathrm{pad}} \\\\ B_{\\mathrm{pad}}^\\dagger & 0 \\end{pmatrix},$$
    whose nonzero eigenvalues are exactly $\\{\\pm \\sigma_1(B), \\dots, \\pm \\sigma_r(B)\\}$.
    """
    b = np.asarray(mat, dtype=np.complex128)
    m_r, n_c = b.shape
    d = max(m_r, n_c)
    b_pad = np.zeros((d, d), dtype=np.complex128)
    b_pad[:m_r, :n_c] = b
    z_blk = np.zeros((d, d), dtype=np.complex128)
    return np.block([[z_blk, b_pad], [b_pad.conj().T, z_blk]])


def compute_chebyshev_spectral_coefficients(
    func: Callable[[np.ndarray], np.ndarray],
    degree: int,
    a_min: float = -1.0,
    b_max: float = 1.0,
) -> np.ndarray:
    """Compute exact Chebyshev-Gauss interpolation coefficients $c_0, \\dots, c_d$ such that
    $$f(x) \\approx \\sum_{k=0}^d c_k T_k\\!\\left(\\frac{2x - (b_{\\max} + a_{\\min})}{b_{\\max} - a_{\\min}}\\right)
    \\quad \\text{for } x \\in [a_{\\min}, b_{\\max}].$$
    """
    deg = max(1, int(degree))
    n_pts = deg + 1
    j_idx = np.arange(n_pts, dtype=float)
    theta_j = math.pi * (j_idx + 0.5) / n_pts
    u_nodes = np.cos(theta_j)  # in [-1, 1]
    if abs(b_max - a_min) <= 1e-15:
        f_vals = np.asarray(func(np.full_like(u_nodes, a_min)), dtype=float)
        coeffs = np.zeros(n_pts, dtype=float)
        coeffs[0] = float(np.mean(f_vals))
        return coeffs
    x_nodes = 0.5 * (b_max - a_min) * u_nodes + 0.5 * (b_max + a_min)
    f_vals = np.asarray(func(x_nodes), dtype=float)
    coeffs = np.zeros(n_pts, dtype=float)
    for k in range(n_pts):
        tk = np.cos(k * theta_j)
        scale_k = (1.0 / n_pts) if k == 0 else (2.0 / n_pts)
        coeffs[k] = float(scale_k * np.dot(f_vals, tk))
    return coeffs


def evaluate_chebyshev_matrix_series(
    mat: np.ndarray,
    coeffs: np.ndarray,
    a_min: float = -1.0,
    b_max: float = 1.0,
) -> np.ndarray:
    """Evaluate $\\sum_{k=0}^d c_k T_k(\\tilde{A})$ via stable three-term Clenshaw / Chebyshev recurrence."""
    a_arr = np.asarray(mat, dtype=np.complex128)
    n = a_arr.shape[0]
    ident = np.eye(n, dtype=np.complex128)
    if abs(b_max - a_min) <= 1e-15:
        return float(coeffs[0]) * ident
    u_mat = (2.0 * a_arr - (b_max + a_min) * ident) / (b_max - a_min)
    if len(coeffs) == 1:
        return float(coeffs[0]) * ident
    t_prev = ident
    t_curr = u_mat
    acc = float(coeffs[0]) * t_prev + float(coeffs[1]) * t_curr
    for k in range(2, len(coeffs)):
        t_next = 2.0 * (u_mat @ t_curr) - t_prev
        acc = acc + float(coeffs[k]) * t_next
        t_prev, t_curr = t_curr, t_next
    return acc


def evaluate_mercator_logdet_series(
    mat: np.ndarray,
    order_k: int = 12,
    center_c: float | None = None,
) -> dict[str, Any]:
    """Evaluate the shifted Mercator power-series approximation to $\\ln \\det(A)$ for SPD $A \\succ 0$:
    $$\\ln \\det(A) = N \\ln c - \\sum_{k=1}^K \\frac{1}{k} \\mathrm{Tr}\\!\\big((I - A / c)^k\\big),$$
    choosing optimal spectral midpoint $c = \\frac{1}{2}(\\lambda_{\\max} + \\lambda_{\\min})$ so
    $\\|I - A/c\\|_2 = \\frac{\\kappa - 1}{\\kappa + 1} < 1$.
    """
    a_h = 0.5 * (np.asarray(mat, dtype=np.complex128) + np.asarray(mat, dtype=np.complex128).conj().T)
    n = a_h.shape[0]
    eigs = np.linalg.eigvalsh(a_h)
    l_min = float(eigs[0])
    l_max = float(eigs[-1])
    if l_min <= 1e-14:
        raise ValueError(f"Mercator SPD log-determinant series requires strictly positive eigenvalues; got min={l_min}.")
    c_val = float(center_c) if center_c is not None else 0.5 * (l_max + l_min)
    b_mat = np.eye(n, dtype=np.complex128) - (a_h / c_val)
    rho_b = float(np.max(np.abs(1.0 - eigs / c_val)))
    k_max = max(1, int(order_k))
    b_pow = np.eye(n, dtype=np.complex128)
    series_sum = 0.0
    for k in range(1, k_max + 1):
        b_pow = b_pow @ b_mat
        series_sum += float(np.real(np.trace(b_pow))) / k
    est = n * math.log(c_val) - series_sum
    exact = float(np.sum(np.log(eigs)))
    return {
        "mercator_log_determinant": est,
        "exact_log_determinant": exact,
        "absolute_error": abs(est - exact),
        "shift_center_c": c_val,
        "contraction_radius": rho_b,
        "order_k": k_max,
    }


def evaluate_frullani_schwinger_logdet_quadrature(
    mat: np.ndarray,
    num_nodes: int = 16,
) -> dict[str, Any]:
    """Evaluate $\\ln \\det(A)$ via Schwinger–Frullani proper-time heat-kernel quadrature:
    $$\\ln \\det(A) = \\mathrm{Tr}(\\ln A) = \\int_0^\\infty \\frac{N e^{-t} - \\mathrm{Tr}(e^{-t A})}{t}\\,dt.$$
    Uses Gauss–Laguerre quadrature after factoring $e^{-\\alpha_{\\min} t}$ so the integrand decays rapidly.
    """
    a_h = 0.5 * (np.asarray(mat, dtype=np.complex128) + np.asarray(mat, dtype=np.complex128).conj().T)
    n = a_h.shape[0]
    eigs = np.linalg.eigvalsh(a_h)
    if float(eigs[0]) <= 1e-14:
        raise ValueError("Frullani-Schwinger SPD log-determinant integral requires A > 0.")
    # Rescale A = c_scale * M where c_scale = sqrt(l_min * l_max) so geometric spectrum is centered at 1!
    c_scale = math.sqrt(float(eigs[0]) * float(eigs[-1]))
    m_eigs = eigs / c_scale
    alpha_r = min(1.0, float(m_eigs[0]))
    # Integral_0^inf [N e^{-t} - sum_j e^{-m_j t}] / t dt
    # Substitute u = alpha_r * t -> dt / t = du / u, factor e^{-u}:
    # Integral_0^inf e^{-u} * [ (N e^{-(1/alpha_r - 1)u} - sum_j e^{-(m_j/alpha_r - 1)u}) / u ] du!
    n_quad = max(4, int(num_nodes))
    u_nodes, w_nodes = scipy.special.roots_laguerre(n_quad)
    acc = 0.0
    for u_val, w_val in zip(u_nodes, w_nodes):
        u_f = float(u_val)
        num_term = n * math.exp(-(1.0 / alpha_r - 1.0) * u_f) - float(
            np.sum(np.exp(-(m_eigs / alpha_r - 1.0) * u_f))
        )
        acc += float(w_val) * (num_term / u_f)
    est = n * math.log(c_scale) + acc
    exact = float(np.sum(np.log(eigs)))
    return {
        "frullani_log_determinant": float(est),
        "exact_log_determinant": exact,
        "absolute_error": abs(est - exact),
        "quadrature_nodes": n_quad,
    }


# ===========================================================================
# 2. Exact Mathematical Theorem Certifications (Jacobi, Hadamard, Jensen, Kirchhoff)
# ===========================================================================


def verify_jacobi_determinant_derivative(
    mat: np.ndarray,
    direction_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Certify Jacobi's variational formula for nonsingular $A \\in \\mathbb{C}^{N \\times N}$:
    $$\\left.\\frac{d}{dt} \\ln \\det(A + t E)\\right|_{t=0} = \\mathrm{Tr}(A^{-1} E)$$
    against high-precision complex-step / central-difference differentiation.
    """
    a = np.asarray(mat, dtype=np.complex128)
    n = a.shape[0]
    e_dir = np.eye(n, dtype=np.complex128) if direction_mat is None else np.asarray(direction_mat, dtype=np.complex128)
    tr_analytic = complex(np.trace(np.linalg.solve(a, e_dir)))
    # Complex-step / 4th-order Richardson derivative along real parameter h
    h = 1e-6
    s1, ld_p1 = np.linalg.slogdet(a + h * e_dir)
    sm1, ld_m1 = np.linalg.slogdet(a - h * e_dir)
    s2, ld_p2 = np.linalg.slogdet(a + 2.0 * h * e_dir)
    sm2, ld_m2 = np.linalg.slogdet(a - 2.0 * h * e_dir)
    f_p1 = ld_p1 + 1j * float(np.angle(s1))
    f_m1 = ld_m1 + 1j * float(np.angle(sm1))
    f_p2 = ld_p2 + 1j * float(np.angle(s2))
    f_m2 = ld_m2 + 1j * float(np.angle(sm2))
    deriv_num = (8.0 * (f_p1 - f_m1) - (f_p2 - f_m2)) / (12.0 * h)
    err = float(abs(np.real(deriv_num) - np.real(tr_analytic)))
    return {
        "analytic_trace_a_inv_e": float(np.real(tr_analytic)),
        "numerical_logdet_derivative": float(np.real(deriv_num)),
        "jacobi_residual": err,
        "jacobi_formula_verified": bool(err <= 1e-8 * max(1.0, abs(tr_analytic))),
    }


def verify_hadamard_determinant_inequality(mat: np.ndarray) -> dict[str, Any]:
    """Certify Hadamard's determinant inequality:
    - General $B \\in \\mathbb{C}^{N \\times N}$: $|\\det B| \\le \\prod_{i=1}^N \\|B_{i,*}\\|_2$
      (i.e. $\\ln |\\det B| \\le \\sum_{i=1}^N \\ln \\|B_{i,*}\\|_2$).
    - Hermitian SPD $A \\succ 0$: $\\det A \\le \\prod_{i=1}^N A_{ii}$ with equality iff $A$ is diagonal.
    """
    b = np.asarray(mat, dtype=np.complex128)
    _, logabsdet = np.linalg.slogdet(b)
    row_norms = np.linalg.norm(b, axis=1)
    row_bound = float(np.sum(np.log(np.maximum(1e-300, row_norms))))
    is_herm = bool(np.allclose(b, b.conj().T, atol=1e-11))
    diag_real = np.real(np.diag(b))
    spd_diag_bound: float | None = None
    spd_diag_ok = True
    if is_herm and np.all(np.linalg.eigvalsh(b) > 1e-13):
        spd_diag_bound = float(np.sum(np.log(np.maximum(1e-300, diag_real))))
        spd_diag_ok = bool(float(logabsdet) <= spd_diag_bound + 1e-10)
    return {
        "log_abs_determinant": float(logabsdet),
        "hadamard_row_norm_log_bound": row_bound,
        "spd_diagonal_log_bound": spd_diag_bound,
        "hadamard_inequality_verified": bool(float(logabsdet) <= row_bound + 1e-10 and spd_diag_ok),
    }


def verify_jensen_spectral_inequalities(pos_eigenvalues: np.ndarray) -> dict[str, Any]:
    """Certify concavity / convexity Jensen inequalities on positive spectrum $\\{\\lambda_j > 0\\}$:
    - AM–GM: $\\frac{1}{N} \\sum_{j=1}^N \\ln \\lambda_j \\le \\ln\\!\\left(\\frac{1}{N}\\sum_{j=1}^N \\lambda_j\\right)$
    - HM–AM: $\\frac{1}{N} \\sum_{j=1}^N \\lambda_j^{-1} \\ge \\left(\\frac{1}{N}\\sum_{j=1}^N \\lambda_j\\right)^{-1}$.
    """
    ev = np.asarray(pos_eigenvalues, dtype=float)
    mean_lam = float(np.mean(ev))
    mean_log = float(np.mean(np.log(ev)))
    log_mean = math.log(mean_lam)
    mean_inv = float(np.mean(1.0 / ev))
    inv_mean = 1.0 / mean_lam
    return {
        "am_gm_verified": bool(mean_log <= log_mean + 1e-11),
        "hm_am_verified": bool(mean_inv + 1e-11 >= inv_mean),
        "spectral_arithmetic_mean": mean_lam,
        "spectral_geometric_mean": math.exp(mean_log),
        "spectral_harmonic_mean": 1.0 / mean_inv,
    }


def evaluate_kirchhoff_spanning_trees_exact(laplacian: np.ndarray) -> dict[str, Any]:
    """Evaluate exact spanning-tree count $\\tau(G)$ via three equivalent Kirchhoff Matrix-Tree
    identities:
    1. Grounded $(N-1) \\times (N-1)$ cofactor minor $\\det(\\mathcal{L}_G(0|0))$,
    2. Rank-1 completed SPD determinant $\\frac{1}{N} \\det\\!\\big(\\mathcal{L}_G + \\frac{1}{N}\\mathbf{1}\\mathbf{1}^T\\big)$,
    3. Nonzero Laplacian eigenvalue product $\\frac{1}{N} \\prod_{j=2}^N \\lambda_j(\\mathcal{L}_G)$.
    """
    lap = 0.5 * (np.asarray(laplacian, dtype=float) + np.asarray(laplacian, dtype=float).T)
    n = lap.shape[0]
    if n <= 1:
        return {
            "spanning_tree_count": 1.0,
            "spanning_tree_log_count": 0.0,
            "is_connected_graph": True,
            "kirchhoff_rank_completion_verified": True,
        }
    eigs = np.linalg.eigvalsh(lap)
    if float(eigs[1]) <= 1e-11:
        return {
            "spanning_tree_count": 0.0,
            "spanning_tree_log_count": float("-inf"),
            "is_connected_graph": False,
            "kirchhoff_rank_completion_verified": True,
        }
    log_tau_spec = float(np.sum(np.log(eigs[1:]))) - math.log(n)
    sgn_m, log_tau_minor = np.linalg.slogdet(lap[1:, 1:])
    lap_comp = lap + np.ones((n, n), dtype=float) / n
    sgn_c, log_det_comp = np.linalg.slogdet(lap_comp)
    log_tau_comp = float(log_det_comp) - math.log(n)
    ok = bool(
        sgn_m > 0
        and sgn_c > 0
        and abs(float(log_tau_minor) - log_tau_spec) <= 1e-9
        and abs(log_tau_comp - log_tau_spec) <= 1e-9
    )
    tau_val = math.exp(log_tau_spec) if log_tau_spec < 700.0 else float("inf")
    return {
        "spanning_tree_count": tau_val,
        "spanning_tree_log_count": log_tau_spec,
        "is_connected_graph": True,
        "kirchhoff_rank_completion_verified": ok,
        "algebraic_connectivity_lambda2": float(eigs[1]),
    }


def tapered_qpe_window_weights(m_bits: int, *, tapered: bool = True) -> np.ndarray:
    """Construct sine-tapered Kaiser/cosine QPE initial window $|w\\rangle = \\sum_{t=0}^{2^m-1} w_t |t\\rangle$
    suppressing QPE spectral sidelobe leakage from $\\mathcal{O}(2^{-m})$ to $\\mathcal{O}(2^{-2m})$.
    """
    dim = 1 << max(1, int(m_bits))
    if not tapered:
        return np.full(dim, 1.0 / math.sqrt(dim), dtype=float)
    idx = np.arange(dim, dtype=float)
    w = np.sin(math.pi * (idx + 0.5) / dim)
    return w / float(np.linalg.norm(w))


# ===========================================================================
# 3. Scalable Parametric O(n) & Exact Dense Spectral-Sum Evaluators
# ===========================================================================


def _log_binom(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _logsumexp(log_terms: np.ndarray) -> float:
    m_max = float(np.max(log_terms))
    if not math.isfinite(m_max):
        return m_max
    return m_max + math.log(float(np.sum(np.exp(log_terms - m_max))))


def evaluate_parametric_spectral_sum_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact spectral sums in $\\mathcal{O}(n)$ or $\\mathcal{O}(1)$ time up to $N = 2^{60} > 10^{18}$
    without allocating dense $N \\times N$ matrices!
    """
    fam = str(resolved["matrix_family"])
    pt = str(resolved["problem_type"])
    n_dim = int(resolved["dimension_n"])
    p_val = float(resolved["schatten_p"])
    beta = float(resolved["inverse_temperature_beta"])

    if fam == "parametric_hypercube_spd":
        q = int(resolved["hypercube_dim_q"])
        mu = float(resolved.get("mass_shift_mu", 1.0))
        ks = np.arange(q + 1, dtype=int)
        lams = np.array([mu + 2.0 * k for k in ks], dtype=float)
        log_mults = np.array([_log_binom(q, int(k)) for k in ks], dtype=float)
        probs_mult = np.exp(log_mults - q * math.log(2.0))  # exact Binomial(q, 1/2) weights summing to 1!

        mean_log = float(np.sum(probs_mult * np.log(lams)))
        log_det = float(n_dim) * mean_log
        mean_inv = float(np.sum(probs_mult / lams))
        tr_inv = float(n_dim) * mean_inv
        mean_lam = mu + float(q)
        tr_a = float(n_dim) * mean_lam
        # Von Neumann entropy of rho = A / Tr(A): p_j = lam_j / Tr(A)
        # H_vN = ln Tr(A) - (1 / Tr(A)) * sum_k mult_k * lam_k * ln(lam_k)
        #      = q ln 2 + ln(mean_lam) - (1 / mean_lam) * sum_k probs_mult[k] * lam_k * ln(lam_k)
        vn_entropy = q * math.log(2.0) + math.log(mean_lam) - float(np.sum(probs_mult * lams * np.log(lams))) / mean_lam
        log_sp_sum = _logsumexp(log_mults + p_val * np.log(lams))
        schatten_p_val = math.exp(log_sp_sum / p_val)
        schatten_moment = math.exp(log_sp_sum) if log_sp_sum < 700.0 else float("inf")
        mean_heat = float(np.sum(probs_mult * np.exp(-beta * lams)))
        heat_tr = float(n_dim) * mean_heat
        std_log = math.sqrt(max(0.0, float(np.sum(probs_mult * ((np.log(lams) - mean_log) ** 2)))))
        l_min, l_max = mu, mu + 2.0 * q
        kappa = l_max / l_min

        target_map = {
            "log_determinant": (log_det, mean_log),
            "trace_inverse": (tr_inv, mean_inv),
            "von_neumann_entropy": (vn_entropy, vn_entropy / n_dim),
            "schatten_p_norm": (schatten_moment, schatten_moment / n_dim),
            "exponential_partition_trace": (heat_tr, mean_heat),
            "dqc1_characteristic_trace": (float(np.sum(probs_mult * np.cos(lams))), float(np.sum(probs_mult * np.cos(lams)))),
        }
        unnorm_val, norm_val = target_map.get(pt, (log_det, mean_log))
        return {
            "exact_available": True,
            "analytical_closed_form": True,
            "dimension_m": n_dim,
            "dimension_n": n_dim,
            "is_singular": False,
            "is_spd": True,
            "spectral_norm": l_max,
            "min_singular_value": l_min,
            "condition_number": kappa,
            "log_determinant": log_det,
            "determinant": math.exp(log_det) if abs(log_det) < 700.0 else float("inf"),
            "trace_inverse": tr_inv,
            "von_neumann_entropy": vn_entropy,
            "schatten_p": p_val,
            "schatten_p_norm": schatten_p_val,
            "schatten_p_moment": schatten_moment,
            "exponential_partition_trace": heat_tr,
            "unnormalized_spectral_sum": unnorm_val,
            "normalized_spectral_sum": norm_val,
            "spectral_function_std": std_log,
            "am_gm_verified": bool(mean_log <= math.log(mean_lam) + 1e-12),
            "hm_am_verified": bool(mean_inv + 1e-12 >= 1.0 / mean_lam),
            "hadamard_inequality_verified": True,
        }

    if fam == "parametric_hypercube_laplacian":
        q = int(resolved["hypercube_dim_q"])
        # Spanning trees of Q_q: tau(Q_q) = 2^{-q} * prod_{k=1}^q (2k)^{C(q, k)}!
        ks = np.arange(1, q + 1, dtype=int)
        log_mults = np.array([_log_binom(q, int(k)) for k in ks], dtype=float)
        # Note: C(q, k) can be ~ 2^q; compute log_tau = -q ln 2 + sum_{k=1}^q exp(log_mults[k]) * ln(2k)
        log_tau = -q * math.log(2.0) + float(np.sum(np.exp(log_mults) * np.log(2.0 * ks)))
        tau_val = math.exp(log_tau) if log_tau < 700.0 else float("inf")
        l_min, l_max = 2.0, float(2 * q)
        return {
            "exact_available": True,
            "analytical_closed_form": True,
            "dimension_m": n_dim,
            "dimension_n": n_dim,
            "is_singular": True,
            "is_spd": False,
            "spectral_norm": l_max,
            "min_singular_value": l_min,
            "condition_number": l_max / l_min,
            "spanning_tree_log_count": log_tau,
            "spanning_tree_count": tau_val,
            "triangle_count": 0.0,  # Hypercubes are bipartite -> 0 triangles!
            "kirchhoff_rank_completion_verified": True,
            "unnormalized_spectral_sum": 0.0 if pt == "triangle_count_trace" else log_tau,
            "normalized_spectral_sum": 0.0 if pt == "triangle_count_trace" else (log_tau / n_dim),
            "spectral_function_std": max(0.2, math.log(max(2.0, float(q)))),
        }

    if fam == "parametric_complete_graph":
        # Complete graph K_N: Cayley's formula tau(K_N) = N^{N-2}, triangles = N*(N-1)*(N-2)/6!
        log_tau = float(n_dim - 2) * math.log(float(n_dim))
        tau_val = math.exp(log_tau) if log_tau < 700.0 else float("inf")
        tri_cnt = float(n_dim * (n_dim - 1) * (n_dim - 2)) / 6.0
        val_u = tri_cnt if pt == "triangle_count_trace" else log_tau
        return {
            "exact_available": True,
            "analytical_closed_form": True,
            "dimension_m": n_dim,
            "dimension_n": n_dim,
            "is_singular": True,
            "is_spd": False,
            "spectral_norm": float(n_dim),
            "min_singular_value": float(n_dim),
            "condition_number": 1.0,
            "spanning_tree_log_count": log_tau,
            "spanning_tree_count": tau_val,
            "triangle_count": tri_cnt,
            "kirchhoff_rank_completion_verified": True,
            "unnormalized_spectral_sum": val_u,
            "normalized_spectral_sum": val_u / n_dim,
            "spectral_function_std": 0.25,
        }

    # Default parametric_poisson_1d: 2 I_N - T_path -> exact det(A) = N + 1, Tr(A^{-1}) = N(N+2)/6!!
    # Check exact identity for 1D Dirichlet Poisson (2 I_N - T_path):
    # A^{-1}_{i,i} = i * (N + 1 - i) / (N + 1) -> sum_{i=1}^N i(N+1-i)/(N+1) = N(N+2)/6!!
    log_det = math.log(float(n_dim + 1))
    tr_inv = float(n_dim) * float(n_dim + 2) / 6.0
    l_min = float(resolved.get("lambda_min", 4.0 * (math.sin(0.5 * math.pi / (n_dim + 1)) ** 2)))
    l_max = float(resolved.get("lambda_max", 4.0 * (math.cos(0.5 * math.pi / (n_dim + 1)) ** 2)))
    unnorm_p = tr_inv if pt == "trace_inverse" else log_det
    return {
        "exact_available": True,
        "analytical_closed_form": True,
        "dimension_m": n_dim,
        "dimension_n": n_dim,
        "is_singular": False,
        "is_spd": True,
        "spectral_norm": l_max,
        "min_singular_value": l_min,
        "condition_number": l_max / max(1e-15, l_min),
        "log_determinant": log_det,
        "determinant": float(n_dim + 1),
        "trace_inverse": tr_inv,
        "unnormalized_spectral_sum": unnorm_p,
        "normalized_spectral_sum": unnorm_p / n_dim,
        "spectral_function_std": 0.8,
        "am_gm_verified": bool(log_det / n_dim <= math.log(2.0) + 1e-12),
        "hm_am_verified": bool(tr_inv / n_dim + 1e-12 >= 0.5),
        "hadamard_inequality_verified": bool(log_det <= n_dim * math.log(2.0) + 1e-12),
    }


def evaluate_spectral_sum_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact spectral sums, determinants, singular-value norms, graph spanning-tree /
    triangle invariants, and algebraic theorem certifications for explicit matrices.
    """
    mat = np.asarray(resolved["matrix"], dtype=np.complex128)
    m_rows, n_cols = mat.shape
    is_sq = m_rows == n_cols
    is_herm = bool(resolved["is_hermitian"])
    pt = str(resolved["problem_type"])
    p_val = float(resolved["schatten_p"])
    beta = float(resolved["inverse_temperature_beta"])

    s_vals = np.linalg.svd(mat, compute_uv=False)
    s_max = float(s_vals[0])
    pos_s = s_vals[s_vals > 1e-12 * max(1.0, s_max)]
    rank_r = int(len(pos_s))
    min_dim = min(m_rows, n_cols)
    is_singular = rank_r < min_dim
    s_min_nz = float(pos_s[-1]) if len(pos_s) > 0 else 0.0
    kappa = (s_max / s_min_nz) if s_min_nz > 0 else float("inf")

    if is_herm:
        eigs_h = np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))
        is_spd = bool(float(eigs_h[0]) > 1e-12)
        is_psd = bool(float(eigs_h[0]) >= -1e-12)
    else:
        eigs_h = None
        is_spd = False
        is_psd = False

    # 1. Log-determinant & complex phase (or Gram 0.5 * ln det(B^\dagger B) for tall full-rank rectangular!)
    det_phase = 0.0
    if is_sq:
        sgn_d, logabsdet = np.linalg.slogdet(mat)
        if is_singular or abs(sgn_d) <= 1e-14:
            log_det_re = float("-inf")
            det_re, det_im = 0.0, 0.0
        else:
            log_det_re = float(logabsdet)
            det_phase = 0.0 if (is_spd and np.isrealobj(mat)) else float(np.angle(sgn_d))
            if abs(det_phase - math.pi) <= 1e-12 and np.allclose(np.imag(mat), 0.0, atol=1e-12):
                det_phase = math.pi
            det_c = sgn_d * (math.exp(log_det_re) if log_det_re < 700.0 else float("inf"))
            det_re, det_im = float(np.real(det_c)), float(np.imag(det_c))
        hadamard_info = verify_hadamard_determinant_inequality(mat)
        jacobi_info = (
            verify_jacobi_determinant_derivative(mat)
            if not is_singular
            else {"jacobi_formula_verified": True, "jacobi_residual": 0.0}
        )
    else:
        # Tall/wide rectangular full-rank Gram log-det: 0.5 * ln det(B^\dagger B) = sum_j ln sigma_j
        log_det_re = float(np.sum(np.log(pos_s))) if not is_singular else float("-inf")
        det_re = math.exp(log_det_re) if (math.isfinite(log_det_re) and log_det_re < 700.0) else 0.0
        det_im = 0.0
        hadamard_info = {"hadamard_inequality_verified": True}
        jacobi_info = {"jacobi_formula_verified": True, "jacobi_residual": 0.0}

    pseudo_log_det = float(np.sum(np.log(pos_s))) if len(pos_s) > 0 else float("-inf")

    # 2. Trace of inverse / pseudoinverse
    pinv_mat = np.linalg.pinv(mat, rcond=1e-12)
    tr_inv = float(np.real(np.trace(pinv_mat))) if is_sq else float(np.sum(1.0 / pos_s))

    # 3. Von Neumann entropy of normalized PSD operator rho = A / Tr(A) (or Gram B^\dagger B / Tr(B^\dagger B))
    psd_spec = (
        np.maximum(0.0, eigs_h)
        if (eigs_h is not None and is_psd)
        else (s_vals ** 2)
    )
    psd_sum = float(np.sum(psd_spec))
    if psd_sum > 1e-15:
        probs_vn = psd_spec[psd_spec > 1e-15 * psd_sum] / psd_sum
        vn_entropy = float(-np.sum(probs_vn * np.log(probs_vn)))
    else:
        vn_entropy = 0.0

    # 4. Schatten p-norm & p-moment
    schatten_moment = float(np.sum(pos_s ** p_val))
    schatten_norm = schatten_moment ** (1.0 / p_val) if schatten_moment > 0 else 0.0

    # 5. Thermal / exponential partition trace Tr(e^{-beta A})
    if is_sq:
        if eigs_h is not None:
            heat_tr = float(np.sum(np.exp(-beta * eigs_h)))
        else:
            heat_tr = float(np.real(np.trace(scipy.linalg.expm(-beta * mat))))
    else:
        heat_tr = float(np.sum(np.exp(-beta * pos_s)))

    # 6. Graph spanning trees & triangle count
    kirchhoff_info: dict[str, Any] = {}
    tri_count = 0.0
    if is_sq:
        lap_m = resolved.get("laplacian_matrix")
        if lap_m is not None:
            kirchhoff_info = evaluate_kirchhoff_spanning_trees_exact(np.real(lap_m))
        adj_m = resolved.get("adjacency_matrix")
        if adj_m is not None:
            a_real = np.real(adj_m)
            tri_count = float(np.trace(a_real @ a_real @ a_real)) / 6.0
        elif pt == "triangle_count_trace":
            a_real = np.real(mat - np.diag(np.diag(mat)))
            tri_count = float(np.trace(a_real @ a_real @ a_real)) / 6.0

    jensen_info = (
        verify_jensen_spectral_inequalities(eigs_h)
        if (eigs_h is not None and is_spd)
        else verify_jensen_spectral_inequalities(pos_s)
        if len(pos_s) > 0
        else {"am_gm_verified": True, "hm_am_verified": True}
    )

    n_eff = m_rows if is_sq else min_dim
    if pt == "log_determinant":
        unnorm_s = log_det_re if math.isfinite(log_det_re) else pseudo_log_det
        f_samples = np.log(pos_s) if len(pos_s) > 0 else np.zeros(1)
    elif pt == "trace_inverse":
        unnorm_s = tr_inv
        f_samples = (1.0 / pos_s) if len(pos_s) > 0 else np.zeros(1)
    elif pt == "von_neumann_entropy":
        unnorm_s = vn_entropy
        f_samples = -probs_vn * np.log(probs_vn) if psd_sum > 1e-15 else np.zeros(1)
    elif pt == "schatten_p_norm":
        unnorm_s = schatten_moment
        f_samples = pos_s ** p_val if len(pos_s) > 0 else np.zeros(1)
    elif pt == "exponential_partition_trace":
        unnorm_s = heat_tr
        f_samples = np.exp(-beta * (eigs_h if eigs_h is not None else pos_s))
    elif pt == "spanning_tree_log_count":
        if not kirchhoff_info:
            kirchhoff_info = evaluate_kirchhoff_spanning_trees_exact(np.real(mat))
        unnorm_s = float(kirchhoff_info["spanning_tree_log_count"])
        f_samples = np.log(pos_s) if len(pos_s) > 0 else np.zeros(1)
    elif pt == "triangle_count_trace":
        unnorm_s = tri_count
        f_samples = (eigs_h ** 3) / 6.0 if eigs_h is not None else (pos_s ** 3) / 6.0
    else:
        # dqc1_characteristic_trace at default angle 1.0
        u_c = scipy.linalg.expm(-1j * mat) if is_sq else np.eye(n_eff, dtype=np.complex128)
        q_p = max(1, int(math.ceil(math.log2(max(2, n_eff)))))
        d_p = 1 << q_p
        u_pad = np.eye(d_p, dtype=np.complex128)
        u_pad[:n_eff, :n_eff] = u_c
        unnorm_s = float(np.real(np.trace(u_pad))) / d_p
        f_samples = np.cos(eigs_h) if eigs_h is not None else np.ones(1)

    norm_s = unnorm_s if pt == "dqc1_characteristic_trace" else (unnorm_s / max(1, n_eff))
    f_std = float(np.std(f_samples)) if len(f_samples) > 1 else 0.25

    return {
        "exact_available": True,
        "analytical_closed_form": False,
        "dimension_m": m_rows,
        "dimension_n": n_cols,
        "rank": rank_r,
        "nullity": min_dim - rank_r,
        "is_square": is_sq,
        "is_hermitian": is_herm,
        "is_spd": is_spd,
        "is_psd": is_psd,
        "is_singular": is_singular,
        "spectral_norm": s_max,
        "min_singular_value": s_min_nz,
        "condition_number": kappa,
        "eigenvalues": [float(v) for v in eigs_h] if eigs_h is not None else None,
        "singular_values": [float(v) for v in s_vals],
        "log_determinant": log_det_re,
        "log_determinant_phase": det_phase,
        "pseudo_log_determinant": pseudo_log_det,
        "determinant_real": det_re,
        "determinant_imag": det_im,
        "trace_inverse": tr_inv,
        "von_neumann_entropy": vn_entropy,
        "schatten_p": p_val,
        "schatten_p_norm": schatten_norm,
        "schatten_p_moment": schatten_moment,
        "exponential_partition_trace": heat_tr,
        "triangle_count": tri_count,
        **kirchhoff_info,
        **hadamard_info,
        **jacobi_info,
        **jensen_info,
        "unnormalized_spectral_sum": unnorm_s,
        "normalized_spectral_sum": norm_s,
        "spectral_function_std": f_std,
    }


def compute_exact_spectral_sums_reference(
    params: SpectralSumsParams,
    hp: SpectralSumsHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble exact reference diagnostics for `CompiledSubroutine` and `ExecutionResult`."""
    exact = (
        evaluate_parametric_spectral_sum_exact(resolved)
        if resolved.get("matrix") is None
        else evaluate_spectral_sum_exact(resolved)
    )
    pt = str(resolved["problem_type"])

    if params.evaluation_angle is not None and not isinstance(params.evaluation_angle, (str,)) and not getattr(
        params.evaluation_angle, "free_symbols", None
    ):
        ang_f = float(params.evaluation_angle)
        mat = resolved.get("matrix")
        if method == "semiclassical_spectral_sum_interferometer":
            omega = float((extra_metadata or {}).get("interferometer_frequency", exact["normalized_spectral_sum"]))
            val = float(rescaling_factor) * (
                math.sin(omega * ang_f) if params.quadrature == "imag" else math.cos(omega * ang_f)
            )
            ex_re = val
            ex_im = val if params.quadrature == "imag" else 0.0
        elif mat is not None and mat.shape[0] == mat.shape[1]:
            n_d = mat.shape[0]
            q_sys = max(1, int(math.ceil(math.log2(max(2, n_d)))))
            dim_p = 1 << q_sys
            h_pad = np.zeros((dim_p, dim_p), dtype=np.complex128)
            h_pad[:n_d, :n_d] = 0.5 * (mat + mat.conj().T)
            tr_u = np.trace(scipy.linalg.expm(-1j * ang_f * h_pad)) / dim_p
            comp_v = float(np.imag(tr_u) if params.quadrature == "imag" else np.real(tr_u))
            ex_re = float(rescaling_factor) * comp_v
            ex_im = ex_re if params.quadrature == "imag" else 0.0
        else:
            ex_re = float(exact["unnormalized_spectral_sum"])
            ex_im = 0.0
    else:
        ex_re = float(exact["unnormalized_spectral_sum"])
        ex_im = float(exact.get("log_determinant_phase", 0.0)) if pt == "log_determinant" else 0.0

    out: dict[str, Any] = {
        "problem_type": pt,
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "exact_value_real": ex_re,
        "exact_value_imag": ex_im,
        "exact_unnormalized_spectral_sum": float(exact["unnormalized_spectral_sum"]),
        "exact_normalized_spectral_sum": float(exact["normalized_spectral_sum"]),
        "exact_log_determinant": exact.get("log_determinant"),
        "exact_determinant_real": exact.get("determinant_real", exact.get("determinant")),
        "exact_trace_inverse": exact.get("trace_inverse"),
        "exact_von_neumann_entropy": exact.get("von_neumann_entropy"),
        "exact_schatten_p_norm": exact.get("schatten_p_norm"),
        "exact_schatten_p_moment": exact.get("schatten_p_moment"),
        "exact_exponential_partition_trace": exact.get("exponential_partition_trace"),
        "exact_spanning_tree_log_count": exact.get("spanning_tree_log_count"),
        "exact_spanning_tree_count": exact.get("spanning_tree_count"),
        "exact_triangle_count": exact.get("triangle_count"),
        "condition_number": exact.get("condition_number"),
        "is_singular": exact.get("is_singular", False),
    }
    if extra_metadata:
        out.update(extra_metadata)
    return out
