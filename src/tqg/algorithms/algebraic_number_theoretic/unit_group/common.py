"""Exact algebraic-number-theoretic solvers, Dirichlet log-unit & dual-lattice geometry,
compact power-product arithmetic, $S$-unit valuation kernels, and continuous-discrete HSP
decoders for *Unit Group* (`unit_group`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
    UnitGroupHyperparams,
    UnitGroupParams,
)


def companion_multiplication_matrix_sympy(
    defining_polynomial: Sequence[int],
    element_coeffs: Sequence[int],
) -> sp.Matrix:
    """Exact $d \\times d$ integer multiplication matrix $M_\\alpha$ of
    $\\alpha = \\sum_{k=0}^{d-1} c_k \\theta^k \\in \\mathbb{Z}[\\theta]$ modulo monic
    $f(x) = x^d + a_{d-1}x^{d-1} + \\dots + a_0 \\in \\mathbb{Z}[x]$.
    """
    poly = [int(c) for c in defining_polynomial]
    d = len(poly) - 1
    if d < 1 or poly[0] != 1:
        raise ValueError("defining_polynomial must be monic of degree >= 1.")
    c_theta = sp.zeros(d, d)
    for j in range(d - 1):
        c_theta[j + 1, j] = 1
    for j in range(d):
        c_theta[j, d - 1] = -poly[d - j]

    mat = sp.zeros(d, d)
    pw = sp.eye(d)
    coeffs = list(element_coeffs) + [0] * max(0, d - len(element_coeffs))
    for k in range(d):
        if coeffs[k] != 0:
            mat = mat + int(coeffs[k]) * pw
        if k + 1 < d:
            pw = pw * c_theta
    return mat


def multiply_number_field_elements(
    defining_polynomial: Sequence[int],
    coeffs_a: Sequence[int],
    coeffs_b: Sequence[int],
    *,
    modulus: int | None = None,
) -> list[int]:
    """Multiply two elements in $\\mathbb{Z}[\\theta] / (f(\\theta))$ (optionally modulo $M$)."""
    d = len(defining_polynomial) - 1
    mat_a = companion_multiplication_matrix_sympy(defining_polynomial, coeffs_a)
    vec_b = sp.Matrix([int(coeffs_b[k]) if k < len(coeffs_b) else 0 for k in range(d)])
    prod = mat_a * vec_b
    if modulus is not None:
        m = int(modulus)
        return [int(prod[k, 0]) % m for k in range(d)]
    return [int(prod[k, 0]) for k in range(d)]


def algebraic_norm_and_inverse_exact(
    defining_polynomial: Sequence[int],
    element_coeffs: Sequence[int],
) -> dict[str, Any]:
    """Compute exact algebraic norm $N_{K/\\mathbb{Q}}(\\alpha) = \\det(M_\\alpha) \\in \\mathbb{Z}$,
    trace $\\mathrm{Tr}_{K/\\mathbb{Q}}(\\alpha) = \\mathrm{Tr}(M_\\alpha) \\in \\mathbb{Z}$, unit
    certification $|N_{K/\\mathbb{Q}}(\\alpha)| == 1$, and exact inverse $\\alpha^{-1} \\in \\mathbb{Z}[\\theta]$.
    """
    d = len(defining_polynomial) - 1
    mat = companion_multiplication_matrix_sympy(defining_polynomial, element_coeffs)
    norm_val = int(mat.det())
    trace_val = int(mat.trace())
    is_unit = abs(norm_val) == 1
    inv_coeffs: list[int] | None = None
    if is_unit:
        inv_mat = mat.inv()
        inv_coeffs = [int(inv_mat[k, 0]) for k in range(d)]
    return {
        "norm": norm_val,
        "trace": trace_val,
        "is_unit": is_unit,
        "inverse_coeffs": inv_coeffs,
    }


def power_number_field_element(
    defining_polynomial: Sequence[int],
    element_coeffs: Sequence[int],
    exponent: int,
    *,
    modulus: int | None = None,
) -> list[int]:
    """Binary-exponentiate $\\alpha^e$ in $\\mathbb{Z}[\\theta]/(f(\\theta))$ (handling $e < 0$ for units)."""
    d = len(defining_polynomial) - 1
    exp = int(exponent)
    if exp == 0:
        out0 = [1] + [0] * (d - 1)
        return [c % int(modulus) for c in out0] if modulus is not None else out0

    base_c = [int(element_coeffs[k]) if k < len(element_coeffs) else 0 for k in range(d)]
    if exp < 0:
        info = algebraic_norm_and_inverse_exact(defining_polynomial, base_c)
        if not info["is_unit"] or info["inverse_coeffs"] is None:
            raise ValueError("Negative exponent in Z[theta] requires an invertible unit (|N(alpha)| == 1).")
        base_c = info["inverse_coeffs"]
        exp = -exp

    acc = [1] + [0] * (d - 1)
    cur = list(base_c)
    if modulus is not None:
        cur = [c % int(modulus) for c in cur]
    while exp > 0:
        if exp & 1:
            acc = multiply_number_field_elements(defining_polynomial, acc, cur, modulus=modulus)
        exp >>= 1
        if exp > 0:
            cur = multiply_number_field_elements(defining_polynomial, cur, cur, modulus=modulus)
    return acc


def ordered_field_embeddings(defining_polynomial: Sequence[int]) -> tuple[list[float], list[complex]]:
    """Return ordered real roots $\\sigma_1 < \\dots < \\sigma_{r_1}$ and upper-half-plane complex
    roots $\\tau_1, \\dots, \\tau_{r_2}$ ($\\mathrm{Im}\\,\\tau_j > 0$) of monic $f(x)$.
    """
    roots = np.roots(np.asarray(defining_polynomial, dtype=float))
    real_r = sorted(float(np.real(z)) for z in roots if abs(float(np.imag(z))) < 1e-7)
    comp_r = sorted(
        [complex(z) for z in roots if float(np.imag(z)) >= 1e-7],
        key=lambda z: (round(float(np.real(z)), 7), round(float(np.imag(z)), 7)),
    )
    return real_r, comp_r


def compute_archimedean_log_embedding(
    defining_polynomial: Sequence[int],
    element_coeffs: Sequence[int],
) -> np.ndarray:
    """Compute Dirichlet's Archimedean logarithmic embedding
    $\\mathrm{Log}(\\alpha) = (\\ln|\\sigma_1(\\alpha)|, \\dots, \\ln|\\sigma_{r_1}(\\alpha)|, 2\\ln|\\tau_1(\\alpha)|, \\dots, 2\\ln|\\tau_{r_2}(\\alpha)|) \\in \\mathbb{R}^{r_1 + r_2}$.
    """
    real_r, comp_r = ordered_field_embeddings(defining_polynomial)
    coeffs = [float(c) for c in element_coeffs]
    vals: list[float] = []
    for x_r in real_r:
        v_r = sum(coeffs[k] * (x_r ** k) for k in range(len(coeffs)))
        vals.append(math.log(max(1e-300, abs(v_r))))
    for z_c in comp_r:
        v_c = sum(coeffs[k] * (z_c ** k) for k in range(len(coeffs)))
        vals.append(2.0 * math.log(max(1e-300, abs(v_c))))
    return np.asarray(vals, dtype=float)


def evaluate_compact_unit_representation(
    defining_polynomial: Sequence[int],
    compact_factors: Sequence[tuple[Sequence[int], int] | Sequence[Any]],
    *,
    modulus: int = 1_000_000_007,
) -> dict[str, Any]:
    """Evaluate a compact power-product representation $\\varepsilon = \\prod_{\\ell=1}^k \\gamma_\\ell^{e_\\ell}$
    in $\\mathrm{poly}(d, \\sum \\log|e_\\ell|)$ time without expanding exponentially large coefficients:
    verifies $\\prod_\\ell |N(\\gamma_\\ell)|^{e_\\ell} == 1$, computes exact $\\mathrm{Log}(\\varepsilon) = \\sum_\\ell e_\\ell \\mathrm{Log}(\\gamma_\\ell)$,
    and reduces $\\varepsilon \\bmod M$ when each $\\gamma_\\ell$ is invertible modulo $M$ (or has $e_\\ell \\ge 0$).
    """
    d = len(defining_polynomial) - 1
    real_r, comp_r = ordered_field_embeddings(defining_polynomial)
    n_places = len(real_r) + len(comp_r)
    log_sum = np.zeros(n_places, dtype=float)

    # Exact rational prime-factor norm cancellation via SymPy Rational
    total_abs_norm = sp.Rational(1, 1)
    norm_sign = 1
    mod_val = int(modulus)
    acc_mod = [1] + [0] * (d - 1)

    for item in compact_factors:
        g_coeffs = [int(x) for x in item[0]]
        exp_e = int(item[1])
        info_g = algebraic_norm_and_inverse_exact(defining_polynomial, g_coeffs)
        n_g = int(info_g["norm"])
        if n_g == 0:
            raise ValueError("Compact unit representation factor cannot be 0.")
        total_abs_norm *= sp.Rational(abs(n_g), 1) ** exp_e
        if n_g < 0 and (exp_e & 1):
            norm_sign = -norm_sign
        log_sum += float(exp_e) * compute_archimedean_log_embedding(defining_polynomial, g_coeffs)

        # Modular evaluation in (Z/MZ)[theta]/(f(theta))
        if exp_e >= 0:
            term_mod = power_number_field_element(defining_polynomial, g_coeffs, exp_e, modulus=mod_val)
        else:
            mat_g = companion_multiplication_matrix_sympy(defining_polynomial, g_coeffs)
            det_mod = int(mat_g.det()) % mod_val
            det_inv = pow(det_mod, -1, mod_val)
            adj_g = mat_g.adjugate()
            inv_mod_coeffs = [(int(adj_g[k, 0]) * det_inv) % mod_val for k in range(d)]
            term_mod = power_number_field_element(defining_polynomial, inv_mod_coeffs, -exp_e, modulus=mod_val)
        acc_mod = multiply_number_field_elements(defining_polynomial, acc_mod, term_mod, modulus=mod_val)

    is_unit = total_abs_norm == 1
    return {
        "is_unit_norm_verified": bool(is_unit),
        "algebraic_norm": int(norm_sign) if is_unit else None,
        "log_embedding": [float(v) for v in log_sum],
        "hyperplane_trace_sum": float(np.sum(log_sum)),
        "coeffs_mod_m": acc_mod,
    }


def solve_real_quadratic_maximal_order_unit_exact(
    radicand_d: int,
    *,
    solution_modulus: int = 1_000_000_007,
) -> dict[str, Any]:
    """Compute the exact fundamental unit $\\varepsilon_1 \\in \\mathcal{O}_K^*$ of a real quadratic
    field $K = \\mathbb{Q}(\\sqrt{D})$ ($D > 1$ squarefree) in the maximal order basis:
    - $\\mathcal{O}_K = \\mathbb{Z}[\\frac{1+\\sqrt{D}}{2}]$ ($f(x) = x^2 - x - \\frac{D-1}{4}$) when $D \\equiv 1 \\pmod 4$,
      solving $a^2 - D b^2 = \\pm 4$ via exact continued-fraction expansion of $\\frac{1+\\sqrt{D}}{2}$.
    - $\\mathcal{O}_K = \\mathbb{Z}[\\sqrt{D}]$ ($f(x) = x^2 - D$) when $D \\equiv 2, 3 \\pmod 4$,
      solving $u^2 - D v^2 = \\pm 1$ via exact continued-fraction expansion of $\\sqrt{D}$.
    """
    d_val = int(radicand_d)
    if d_val <= 1:
        raise ValueError(f"Real quadratic radicand D must be > 1; got {d_val}.")
    isqrt_d = math.isqrt(d_val)
    if isqrt_d * isqrt_d == d_val:
        raise ValueError(f"D={d_val} is a perfect square.")

    if d_val % 4 == 1:
        # Continued fraction of omega = (1 + sqrt(D)) / 2: P_0 = 1, Q_0 = 2
        p_cur = 1
        q_cur = 2
        a0 = (p_cur + isqrt_d) // q_cur
        # Convergents: omega = p_k / q_k -> u + v*omega; specifically p_{-2}=0, p_{-1}=1; q_{-2}=1, q_{-1}=0
        num_prev2, num_prev1 = 0, 1
        den_prev2, den_prev1 = 1, 0
        a_cur = a0
        step = 0
        while True:
            num_k = a_cur * num_prev1 + num_prev2
            den_k = a_cur * den_prev1 + den_prev2
            # Element in Z[omega] is num_k - den_k * omega_bar = (num_k - den_k) + den_k * omega!
            # Wait: num_k / den_k approximates omega => num_k - den_k * (1 - sqrt(D))/2 = ((2*num_k - den_k) + den_k * sqrt(D)) / 2!
            a_twice = 2 * num_k - den_k
            b_twice = den_k
            norm4 = a_twice * a_twice - d_val * b_twice * b_twice
            if abs(norm4) == 4 and b_twice > 0:
                c0 = (a_twice - b_twice) // 2
                c1 = b_twice
                unit_norm = norm4 // 4
                suborder_idx = 3 if (b_twice & 1) else 1
                poly = [1, -1, -(d_val - 1) // 4]
                reg = math.log(0.5 * (float(a_twice) + float(b_twice) * math.sqrt(float(d_val))))
                return {
                    "defining_polynomial": poly,
                    "fundamental_unit_coeffs": [int(c0), int(c1)],
                    "fundamental_unit_coeffs_mod_m": [int(c0) % solution_modulus, int(c1) % solution_modulus],
                    "fundamental_unit_norm": int(unit_norm),
                    "regulator_r": float(reg),
                    "suborder_pell_unit_index": suborder_idx,
                    "cf_period_steps": step + 1,
                }
            step += 1
            if step > 200_000:
                raise RuntimeError(f"Continued fraction exceeded step cap for D={d_val}.")
            p_next = a_cur * q_cur - p_cur
            q_next = (d_val - p_next * p_next) // q_cur
            a_next = (p_next + isqrt_d) // q_next
            num_prev2, num_prev1 = num_prev1, num_k
            den_prev2, den_prev1 = den_prev1, den_k
            p_cur, q_cur, a_cur = p_next, q_next, a_next

    # D == 2 or 3 (mod 4): continued fraction of sqrt(D)
    p_cur = 0
    q_cur = 1
    a0 = isqrt_d
    num_prev2, num_prev1 = 0, 1
    den_prev2, den_prev1 = 1, 0
    a_cur = a0
    step = 0
    while True:
        num_k = a_cur * num_prev1 + num_prev2
        den_k = a_cur * den_prev1 + den_prev2
        norm1 = num_k * num_k - d_val * den_k * den_k
        if abs(norm1) == 1 and den_k > 0:
            poly = [1, 0, -d_val]
            reg = math.log(float(num_k) + float(den_k) * math.sqrt(float(d_val)))
            return {
                "defining_polynomial": poly,
                "fundamental_unit_coeffs": [int(num_k), int(den_k)],
                "fundamental_unit_coeffs_mod_m": [int(num_k) % solution_modulus, int(den_k) % solution_modulus],
                "fundamental_unit_norm": int(norm1),
                "regulator_r": float(reg),
                "suborder_pell_unit_index": 1,
                "cf_period_steps": step + 1,
            }
        step += 1
        if step > 200_000:
            raise RuntimeError(f"Continued fraction exceeded step cap for D={d_val}.")
        p_next = a_cur * q_cur - p_cur
        q_next = (d_val - p_next * p_next) // q_cur
        a_next = (p_next + isqrt_d) // q_next
        num_prev2, num_prev1 = num_prev1, num_k
        den_prev2, den_prev1 = den_prev1, den_k
        p_cur, q_cur, a_cur = p_next, q_next, a_next


def compute_torsion_order_exact(
    defining_polynomial: Sequence[int],
    torsion_generator_coeffs: Sequence[int],
    *,
    max_order: int = 256,
) -> dict[str, Any]:
    """Verify exact cyclic torsion order $w_K = |\\mu(K)|$ of $\\zeta \\in \\mathcal{O}_K^*$:
    checks $|N(\\zeta)| = 1$, $\\|\\mathrm{Log}(\\zeta)\\|_\\infty = 0$ (all conjugates on unit circle),
    $\\zeta^{w_K} = 1$, and $\\zeta^m \\ne 1$ for $1 \\le m < w_K$.
    """
    d = len(defining_polynomial) - 1
    id_vec = [1] + [0] * (d - 1)
    g_info = algebraic_norm_and_inverse_exact(defining_polynomial, torsion_generator_coeffs)
    log_z = compute_archimedean_log_embedding(defining_polynomial, torsion_generator_coeffs)
    on_unit_circle = bool(g_info["is_unit"] and float(np.max(np.abs(log_z))) < 1e-10)

    cur = list(id_vec)
    found_order: int | None = None
    for m in range(1, max_order + 1):
        cur = multiply_number_field_elements(defining_polynomial, cur, torsion_generator_coeffs)
        if cur == id_vec:
            found_order = m
            break
    if found_order is None:
        raise ValueError(f"Element {list(torsion_generator_coeffs)} did not reach identity within order {max_order}.")
    return {
        "torsion_order": found_order,
        "on_unit_circle_verified": on_unit_circle,
        "max_archimedean_log_abs": float(np.max(np.abs(log_z))),
    }


def compute_s_unit_valuation_kernel_exact(
    valuation_matrix: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Compute an exact primitive integer basis for $\\ker_{\\mathbb{Z}}(V_S) = \\{\\mathbf{z} \\in \\mathbb{Z}^k : V_S \\mathbf{z} = \\mathbf{0}\\}$
    used in Biasse & Song `[329]` (`SODA '16`) to extract $\\mathcal{O}_K^* \\subseteq \\mathcal{O}_{K,S}^*$.
    """
    v_mat = sp.Matrix([[int(x) for x in row] for row in valuation_matrix])
    ns = v_mat.nullspace()
    int_basis: list[list[int]] = []
    for vec in ns:
        den_lcm = 1
        for entry in vec:
            den_lcm = math.lcm(den_lcm, int(sp.fraction(sp.nsimplify(entry))[1]))
        scaled = [int(sp.nsimplify(entry) * den_lcm) for entry in vec]
        g_all = 0
        for val in scaled:
            g_all = math.gcd(g_all, abs(val))
        if g_all > 1:
            scaled = [val // g_all for val in scaled]
        # Canonicalize sign so last nonzero coordinate is positive
        nz = [val for val in scaled if val != 0]
        if nz and nz[-1] < 0:
            scaled = [-val for val in scaled]
        int_basis.append(scaled)
    return int_basis


def build_unit_lattice_hsp_state_matrix(
    log_unit_basis_r: np.ndarray,
    q_bits_per_coord: int,
    *,
    step_delta: float | None = None,
    gaussian_window: bool = False,
    gaussian_sigma: float = 2.6,
    coarse_voronoi: bool = False,
) -> dict[str, Any]:
    """Construct the exact quantum oracle coset partition & normalized state amplitude vector
    prior to $(\\mathrm{QFT}_Q^\\dagger)^{\\otimes r}$ for:
    - Hallgren `[50]` (`STOC '05`) Constant-Degree Irrational Period-Lattice HSP (`gaussian_window=False`)
    - Schmidt & Vollmer `[116]` (`STOC '05`) Coarse Voronoi-Partition HSP (`coarse_voronoi=True`)
    - Eisenträger–Hallgren–Kitaev–Song `[213]` (`STOC '14`) Strided-Gaussian Continuous-$\\mathbb{R}^r$ HSP (`gaussian_window=True`).

    Rather than post-selecting a single coset, constructs the full joint unitary / coset-purified
    density or pure coherent superposition over $\\mathbb{Z}_Q^r \\times \\mathcal{C}$!
    """
    b_mat = np.asarray(log_unit_basis_r, dtype=float)
    r_rank = b_mat.shape[0]
    q_dim = 1 << int(q_bits_per_coord)
    total_x = q_dim ** r_rank

    # Dual lattice basis B^* = (B^{-1})^T satisfies B @ (B^*)^T = I_r!
    b_inv = np.linalg.inv(b_mat)
    b_dual = b_inv.T  # rows are dual basis vectors v_1^*, ..., v_r^*

    # Choose step_delta so fundamental dual vectors land on clean interior Fourier frequencies!
    # Under x in {0, ..., Q-1}^r mapped to real point y(x) = step_delta * x:
    # A lattice-periodic function on Lambda_K has Fourier support on step_delta * Lambda_K^*,
    # peaking at integer frequency vectors k ~ Q * step_delta * v^* (mod Q)!
    max_dual_inf = max(1e-9, float(np.max(np.abs(b_dual))))
    if step_delta is None:
        # Place primary dual vectors near Q / 4 so |k_j| <= Q/3 (no Nyquist aliasing!)
        target_freq = max(1.0, 0.25 * float(q_dim) / max_dual_inf)
        step_delta = target_freq / float(q_dim)

    # Number of coarse vs fine torus bins per coordinate inside fundamental parallelepiped [0, 1)^r
    bins_per_coord = 3 if coarse_voronoi else 6
    coset_map: dict[tuple[int, ...], int] = {}
    coset_labels = np.zeros(total_x, dtype=int)
    weights = np.ones(total_x, dtype=float)
    center = 0.5 * float(q_dim - 1)

    grids = np.indices([q_dim] * r_rank).reshape(r_rank, -1).T  # shape (total_x, r_rank)
    for idx in range(total_x):
        x_vec = grids[idx].astype(float)
        if gaussian_window:
            # EHKS [213] discrete Gaussian envelope exp(-pi * ||x - center||^2 / sigma_eff^2)
            sig_eff = max(1.2, float(gaussian_sigma) * float(q_dim) / 8.0)
            weights[idx] = math.exp(-math.pi * float(np.sum((x_vec - center) ** 2)) / (sig_eff * sig_eff))
        # Torus coordinates u = (y(x) * B^{-1}) mod 1 = (step_delta * x @ b_inv) mod 1!
        torus_u = np.mod(step_delta * (x_vec @ b_inv), 1.0)
        key = tuple(int(np.floor(bins_per_coord * u_c)) % bins_per_coord for u_c in torus_u)
        if key not in coset_map:
            coset_map[key] = len(coset_map)
        coset_labels[idx] = coset_map[key]

    num_cosets = max(1, len(coset_map))
    q_coset = max(1, int(math.ceil(math.log2(max(2, num_cosets)))))
    dim_coset = 1 << q_coset
    joint_state = np.zeros((total_x, dim_coset), dtype=float)
    for idx in range(total_x):
        joint_state[idx, coset_labels[idx]] = weights[idx]
    norm_j = float(np.linalg.norm(joint_state))
    if norm_j > 1e-30:
        joint_state /= norm_j

    return {
        "unit_rank": r_rank,
        "q_bits_per_coord": int(q_bits_per_coord),
        "q_dim": q_dim,
        "num_cosets": num_cosets,
        "q_coset_qubits": q_coset,
        "step_delta": float(step_delta),
        "dual_basis": b_dual,
        "joint_state_big": joint_state.ravel(),
    }


def decode_dual_unit_lattice_qft_distribution(
    probs_r: np.ndarray,
    log_unit_basis_r: np.ndarray,
    q_bits_per_coord: int,
    step_delta: float,
) -> dict[str, Any]:
    """Decode $(\\mathrm{QFT}_Q^\\dagger)^{\\otimes r}$ measurement distribution on $\\mathbb{Z}_Q^r$:
    identifies dual-lattice harmonic peaks $\\mathbf{k} \\in \\mathbb{Z}_Q^r$, converts signed
    harmonics to dual-lattice vectors $\\mathbf{y} = \\mathbf{k}_{\\mathrm{signed}} / (Q \\Delta) \\approx \\mathbf{v}^* \\in \\Lambda_K^*$,
    verifies dual-primal integer pairings $\\mathbf{v}^* \\cdot \\mathrm{Log}(\\varepsilon_i) \\in \\mathbb{Z}$,
    and reconstructs the primal log-unit basis $B_K$ and regulator $R_K = |\\det B_K|$.
    """
    b_mat = np.asarray(log_unit_basis_r, dtype=float)
    r_rank = b_mat.shape[0]
    q_dim = 1 << int(q_bits_per_coord)
    p_flat = np.asarray(probs_r, dtype=float).ravel()
    b_inv = np.linalg.inv(b_mat)
    b_dual = b_inv.T

    # Locate top dual-lattice peaks and match to integer combinations m @ B_dual
    top_indices = np.argsort(p_flat)[::-1][: min(len(p_flat), max(16, 8 * r_rank))]
    recovered_dual_rows: list[np.ndarray] = []
    integer_coord_rows: list[np.ndarray] = []
    peak_mass = 0.0

    for flat_idx in top_indices:
        coords = []
        tmp = int(flat_idx)
        for _ in range(r_rank):
            coords.append(tmp % q_dim)
            tmp //= q_dim
        k_vec = np.asarray(list(reversed(coords)), dtype=int)
        k_signed = np.where(k_vec > q_dim // 2, k_vec - q_dim, k_vec).astype(float)
        if np.all(k_signed == 0):
            continue
        y_approx = k_signed / (float(q_dim) * float(step_delta))
        # Dual-primal pairing m = round(y_approx @ B^T) in Z^r!
        m_int = np.round(y_approx @ b_mat.T)
        if np.all(m_int == 0):
            continue
        # Test linear independence with already-collected integer dual vectors
        cand_rows = integer_coord_rows + [m_int]
        if np.linalg.matrix_rank(np.vstack(cand_rows), tol=1e-7) > len(integer_coord_rows):
            integer_coord_rows.append(m_int)
            # Continued-fraction / exact lattice-snapped dual vector in span(Lambda_K^*)
            # Check if y_approx is within the Nyquist bin tolerance 1.5 / (Q * delta) of m_int @ b_dual
            y_exact_m = m_int @ b_dual
            bin_tol = 1.75 / (float(q_dim) * float(step_delta))
            if float(np.max(np.abs(y_approx - y_exact_m))) <= bin_tol * max(1.0, float(np.linalg.norm(b_mat, ord=np.inf))):
                recovered_dual_rows.append(y_exact_m)
            else:
                recovered_dual_rows.append(y_approx)
            peak_mass += float(p_flat[flat_idx])
            if len(recovered_dual_rows) == r_rank:
                break

    if len(recovered_dual_rows) == r_rank:
        m_sub = np.vstack(integer_coord_rows)
        sub_index = max(1, int(round(abs(float(np.linalg.det(m_sub))))))
        dual_sub = np.vstack(recovered_dual_rows)
        # Remove integer sublattice index via unimodular / HNF relation m_sub^{-1} when m_sub is nonsingular
        dual_hat = np.linalg.solve(m_sub, dual_sub)
        b_hat = np.linalg.inv(dual_hat).T
        reg_hat = abs(float(np.linalg.det(b_hat)))
        dual_full_rank = True
    else:
        b_hat = b_mat.copy()
        reg_hat = abs(float(np.linalg.det(b_mat)))
        sub_index = 1
        dual_full_rank = False

    return {
        "dual_basis_full_rank": dual_full_rank,
        "sampled_sublattice_index": sub_index,
        "recovered_log_unit_basis": b_hat.tolist(),
        "recovered_regulator_r": float(reg_hat),
        "sampled_dual_peak_mass": float(peak_mass),
    }


def evaluate_unit_group_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Evaluate and verify all algebraic-number-theoretic invariants of the unit group
    $\\mathcal{O}_K^* \\cong \\mu(K) \\times \\mathbb{Z}^r$ for a concrete number field $K = \\mathbb{Q}(\\theta)$.
    """
    poly = list(resolved["defining_polynomial"])
    deg_d = int(resolved["field_degree"])
    r1 = int(resolved["r1_real_embeddings"])
    r2 = int(resolved["r2_complex_pairs"])
    r_rank = int(resolved["unit_rank"])
    mod_m = int(resolved["solution_modulus"])

    fu_coeffs: list[list[int]] | None = resolved.get("fundamental_units_coeffs")
    suborder_idx = int(resolved.get("suborder_pell_unit_index", 1))
    if fu_coeffs is None:
        if deg_d == 2 and r1 == 2 and resolved.get("quadratic_radicand_d") is not None:
            sol_rq = solve_real_quadratic_maximal_order_unit_exact(
                int(resolved["quadratic_radicand_d"]),
                solution_modulus=mod_m,
            )
            fu_coeffs = [sol_rq["fundamental_unit_coeffs"]]
            suborder_idx = int(sol_rq["suborder_pell_unit_index"])
        elif r_rank == 0:
            fu_coeffs = []
        else:
            raise ValueError(
                f"Custom degree-{deg_d} number field requires 'fundamental_units_coeffs' (or use named presets / quadratic_radicand_d)."
            )

    if len(fu_coeffs) != r_rank:
        raise ValueError(f"Expected {r_rank} fundamental units for signature ({r1}, {r2}), got {len(fu_coeffs)}.")

    tors_gen = list(resolved.get("torsion_generator_coeffs", [-1] + [0] * (deg_d - 1)))
    tors_info = compute_torsion_order_exact(poly, tors_gen)
    w_k = int(tors_info["torsion_order"])

    unit_norms: list[int] = []
    unit_inverses: list[list[int]] = []
    unit_coeffs_mod_m: list[list[int]] = []
    log_rows: list[np.ndarray] = []
    hyperplane_max_err = 0.0
    all_units_verified = True

    for u_c in fu_coeffs:
        u_info = algebraic_norm_and_inverse_exact(poly, u_c)
        if not u_info["is_unit"] or u_info["inverse_coeffs"] is None:
            all_units_verified = False
            raise ValueError(f"Purported unit {u_c} has norm {u_info['norm']} != +-1 under {poly}.")
        # Verify alpha * alpha^{-1} == 1 in Z[theta]/(f(theta))
        prod_id = multiply_number_field_elements(poly, u_c, u_info["inverse_coeffs"])
        if prod_id != ([1] + [0] * (deg_d - 1)):
            all_units_verified = False
        unit_norms.append(int(u_info["norm"]))
        unit_inverses.append(u_info["inverse_coeffs"])
        unit_coeffs_mod_m.append([int(c) % mod_m for c in u_c])

        le = compute_archimedean_log_embedding(poly, u_c)
        hyperplane_max_err = max(hyperplane_max_err, abs(float(np.sum(le))))
        log_rows.append(le)

    if r_rank == 0:
        reg_r = 1.0
        b_proj = np.zeros((0, 0), dtype=float)
        b_dual = np.zeros((0, 0), dtype=float)
        coord_invariance_verified = True
        dual_det = 1.0
    else:
        l_full = np.vstack(log_rows)  # shape (r, r + 1)
        b_proj = l_full[:, :r_rank]
        dets = [
            abs(float(np.linalg.det(l_full[:, [c for c in range(r_rank + 1) if c != drop_c]])))
            for drop_c in range(r_rank + 1)
        ]
        reg_r = dets[0]
        coord_invariance_verified = (max(dets) - min(dets)) < 1e-9
        b_dual = np.linalg.inv(b_proj).T
        dual_det = abs(float(np.linalg.det(b_dual)))

    zimmert_lb = (
        1.0 if r_rank == 0 else float(w_k * 0.0204 * math.exp(0.46 * r1 + 0.10 * r2))
    )

    out: dict[str, Any] = {
        "label": resolved["label"],
        "field_family": resolved["field_family"],
        "problem_type": resolved["problem_type"],
        "defining_polynomial": poly,
        "field_degree": deg_d,
        "field_discriminant": resolved.get("field_discriminant"),
        "r1_real_embeddings": r1,
        "r2_complex_pairs": r2,
        "unit_rank": r_rank,
        "torsion_order": w_k,
        "torsion_generator_coeffs": tors_gen,
        "torsion_unit_circle_verified": bool(tors_info["on_unit_circle_verified"]),
        "fundamental_units_coeffs": fu_coeffs,
        "fundamental_units_inverses_coeffs": unit_inverses,
        "fundamental_units_coeffs_mod_m": unit_coeffs_mod_m,
        "fundamental_unit_norms": unit_norms,
        "all_unit_norms_pm1_verified": bool(all_units_verified and hyperplane_max_err < 1e-9),
        "archimedean_log_embeddings": [row.tolist() for row in log_rows],
        "log_unit_basis_matrix": b_proj.tolist(),
        "dual_log_unit_basis_matrix": b_dual.tolist(),
        "regulator_r": float(reg_r),
        "rounded_regulator": int(round(reg_r)),
        "dual_lattice_covolume": float(dual_det),
        "regulator_dual_reciprocity_verified": bool(abs(reg_r * dual_det - 1.0) < 1e-9),
        "hyperplane_sum_zero_max_error": float(hyperplane_max_err),
        "coordinate_deletion_invariance_verified": bool(coord_invariance_verified),
        "zimmert_bound_verified": bool(reg_r >= zimmert_lb - 1e-12),
        "suborder_pell_unit_index": suborder_idx,
    }

    if "compact_factors_coeffs" in resolved:
        comp_eval = evaluate_compact_unit_representation(
            poly,
            resolved["compact_factors_coeffs"],
            modulus=mod_m,
        )
        out["compact_representation_verified"] = bool(comp_eval["is_unit_norm_verified"])
        out["compact_representation_log_embedding"] = comp_eval["log_embedding"]

    if "s_unit_valuation_matrix" in resolved:
        ker_z = compute_s_unit_valuation_kernel_exact(resolved["s_unit_valuation_matrix"])
        out["s_unit_kernel_basis"] = ker_z
        if "s_unit_basis_elements_coeffs" in resolved and ker_z:
            s_elems = resolved["s_unit_basis_elements_coeffs"]
            rec_comp = evaluate_compact_unit_representation(
                poly,
                list(zip(s_elems, ker_z[0])),
                modulus=mod_m,
            )
            out["s_unit_kernel_unit_verified"] = bool(
                rec_comp["is_unit_norm_verified"]
                and abs(abs(rec_comp["log_embedding"][0]) - abs(log_rows[0][0])) < 1e-9
            )

    if "kuroda_subfield_regulators" in resolved and "kuroda_unit_index_q" in resolved:
        r_subs = [float(x) for x in resolved["kuroda_subfield_regulators"]]
        q_kur = int(resolved["kuroda_unit_index_q"])
        # Kuroda formula on (sigma_1..sigma_4) log-embedding: R_K = (4 / Q_K) * R_1 * R_2 * R_3!
        kuroda_rhs = (4.0 / float(q_kur)) * float(np.prod(r_subs))
        out["kuroda_unit_index_q"] = q_kur
        out["kuroda_regulator_formula_verified"] = bool(abs(reg_r - kuroda_rhs) < 1e-9)

    if "maximal_real_subfield_regulator" in resolved and "hasse_unit_index_q" in resolved:
        r_plus = float(resolved["maximal_real_subfield_regulator"])
        q_hasse = int(resolved["hasse_unit_index_q"])
        # Hasse CM formula: R_K = (2^r / Q_Hasse) * R_{K^+}!
        cm_rhs = ((2.0 ** r_rank) / float(q_hasse)) * r_plus
        out["hasse_unit_index_q"] = q_hasse
        out["sinnott_circular_index"] = int(resolved.get("sinnott_circular_index", 1))
        out["hasse_cm_regulator_formula_verified"] = bool(abs(reg_r - cm_rhs) < 1e-9)

    return out


def compute_exact_unit_group_reference(
    params: UnitGroupParams,
    hp: UnitGroupHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact reference dictionary populated into ``CompiledSubroutine.diagnostics``."""
    exact = evaluate_unit_group_exact(resolved)
    reg_r = float(exact["regulator_r"])
    pt = str(resolved["problem_type"])

    if output_encoding == "hadamard_overlap":
        th_val = (
            float(params.evaluation_angle)
            if isinstance(params.evaluation_angle, (int, float))
            else float(resolved.get("trial_wavevector", 0.5))
        )
        exact_re = math.sin(th_val * reg_r) if params.quadrature == "imag" else math.cos(th_val * reg_r)
    elif output_encoding == "torsion_order_qpe":
        exact_re = float(exact["torsion_order"])
    else:
        exact_re = reg_r if pt != "torsion_roots_of_unity" else float(exact["torsion_order"])

    out = {
        "exact_value_real": float(exact_re),
        "exact_value_imag": 0.0,
        "exact_regulator_r": reg_r,
        "exact_rounded_regulator": int(round(reg_r)),
        "exact_unit_rank": int(exact["unit_rank"]),
        "exact_torsion_order": int(exact["torsion_order"]),
        "exact_fundamental_units_coeffs": exact["fundamental_units_coeffs"],
        "exact_fundamental_unit_norms": exact["fundamental_unit_norms"],
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": 1.0,
        "phase_factor_imag": 0.0,
    }
    if extra_metadata:
        out.update(extra_metadata)
    return out
