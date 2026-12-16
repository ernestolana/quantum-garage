"""Shared finite-field Gauss & Jacobi sum evaluators, Borwein-accelerated Riemann /
Dirichlet eta weights, Ihara–Bass non-backtracking graph zeta matrices, Frobenius
Walsh–Pauli parity decompositions, HSP / QPE histogram decoders, and exact reference
diagnostics for *Zeta Functions* (`zeta_functions`).
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np

from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
    FiniteFieldGF,
    ZetaFunctionHyperparams,
    ZetaFunctionParams,
    point_counts_from_weil_polynomial,
    reconstruct_weil_from_cyclic_resultants,
    resolve_zeta_function_specification,
)


# ===========================================================================
# 1. van Dam [Zoo #87] & van Dam–Seroussi [Zoo #109] Fermat Gauss / Jacobi Sums
# ===========================================================================


def evaluate_fermat_jacobi_zeta_exact(
    p: int,
    field_power_a: int = 1,
    degree_d: int = 3,
    coeffs: Sequence[int] = (1, 1, 1),
) -> dict[str, Any]:
    """Evaluate exact finite-field Gauss sums $G(\\chi^a)$ and Jacobi-sum Frobenius eigenvalues
    for projective diagonal / Fermat curve $c_0 X_0^d + c_1 X_1^d + c_2 X_2^d = 0$ over $\\mathbb{F}_{p^a}$
    when $d \\mid (q - 1)$ [Weil (1949); van Dam (2004), Zoo #87; van Dam & Seroussi (2002), Zoo #109]:
    $$\\alpha_{a,b} = -\\chi(-1)^{a+b}\\,\\chi^{-a}(c_0)\\,\\chi^{-b}(c_1)\\,\\chi^{a+b}(c_2)\\,\\frac{G(\\chi^a)G(\\chi^b)}{G(\\chi^{a+b})}.$$
    """
    gf = FiniteFieldGF.get(p, field_power_a)
    q = gf.q
    d = int(degree_d)
    if (q - 1) % d != 0:
        raise ValueError(
            f"Direct base-field Jacobi-sum decomposition requires d={d} | (q-1)={q - 1} over GF({q})."
        )
    if len(coeffs) != 3:
        raise ValueError("Projective Fermat curve requires 3 homogeneous coefficients (c_0, c_1, c_2).")

    _, dlog = gf.discrete_log_table()
    c_els = [gf.embed_int(c) for c in coeffs]
    if any(ce == 0 for ce in c_els):
        raise ValueError("Non-singular projective Fermat curve requires all c_i != 0 in GF(q).")

    omega_d = cmath.exp(2j * math.pi / d)
    omega_p = cmath.exp(2j * math.pi / gf.p)

    def _chi(a_pow: int, x_el: int) -> complex:
        if x_el == 0:
            return 0.0 + 0.0j
        return omega_d ** ((a_pow * dlog[x_el]) % d)

    gauss_sums: dict[int, complex] = {}
    gauss_phases_rad: dict[int, float] = {}
    sqrt_q = math.sqrt(float(q))
    for a in range(1, d):
        g_val = sum(_chi(a, x) * (omega_p ** gf.trace_fp[x]) for x in range(1, q))
        gauss_sums[a] = g_val
        gauss_phases_rad[a] = float(cmath.phase(g_val))

    minus_one = gf.neg_tbl[gf.one]
    frobenius_roots: list[complex] = []
    pair_labels: list[tuple[int, int]] = []
    for a in range(1, d):
        for b in range(1, d):
            if (a + b) % d == 0:
                continue
            ab = (a + b) % d
            jacobi = (gauss_sums[a] * gauss_sums[b]) / gauss_sums[ab]
            pref = (
                _chi(-a, c_els[0])
                * _chi(-b, c_els[1])
                * _chi(a + b, c_els[2])
                * _chi(a + b, minus_one)
            )
            frobenius_roots.append(-pref * jacobi)
            pair_labels.append((a, b))

    # Expand L-polynomial Q(T) = prod_{(a,b)} (1 - alpha_{a,b} T)
    poly_t: list[complex] = [1.0 + 0.0j]
    for al in frobenius_roots:
        nxt = [0.0 + 0.0j] * (len(poly_t) + 1)
        for idx_p, pv in enumerate(poly_t):
            nxt[idx_p] += pv
            nxt[idx_p + 1] -= al * pv
        poly_t = nxt

    weil_int = [int(round(v.real)) for v in poly_t]
    genus = (d - 1) * (d - 2) // 2
    pts = point_counts_from_weil_polynomial(q, genus, weil_int, max_r=6)
    return {
        "field_q": q,
        "degree_d": d,
        "genus": genus,
        "gauss_sum_magnitudes": [float(abs(gauss_sums[a])) for a in range(1, d)],
        "gauss_sum_phases_rad": gauss_phases_rad,
        "sqrt_q": sqrt_q,
        "character_pairs": pair_labels,
        "jacobi_frobenius_roots_real": [float(z.real) for z in frobenius_roots],
        "jacobi_frobenius_roots_imag": [float(z.imag) for z in frobenius_roots],
        "weil_l_polynomial": weil_int,
        "point_counts_n_r": pts,
    }


# ===========================================================================
# 2. Borwein-Accelerated Dirichlet Eta & Riemann Zeta [van Dam, Zoo #87]
# ===========================================================================


def borwein_dirichlet_eta_weights(num_terms: int) -> list[float]:
    """Compute Peter Borwein's (2000) optimal Chebyshev-like alternating-series weights
    $w_k = (d_N - d_k) / d_N \\in (0, 1]$ ($k = 0, \\dots, N-1$) achieving $\\mathcal{O}(8^{-N})$
    error for the Dirichlet eta function $\\eta(s) = (1 - 2^{1-s})\\zeta(s)$ across $\\mathrm{Re}(s) > 0$.
    """
    n = max(1, int(num_terms))
    d_arr: list[int] = []
    acc = 0
    for k in range(n + 1):
        term = (math.factorial(n + k - 1) * (4**k)) // (math.factorial(n - k) * math.factorial(2 * k))
        acc += n * term
        d_arr.append(acc)
    dn = float(d_arr[n])
    return [(dn - float(d_arr[k])) / dn for k in range(n)]


def evaluate_riemann_dirichlet_exact(
    s_param: complex | float,
    num_terms: int = 16,
    *,
    use_borwein: bool = True,
) -> dict[str, Any]:
    """Evaluate finite-$N$ (or Borwein-accelerated) Dirichlet $\\eta_N(s)$ and Riemann $\\zeta_N(s)$
    alongside a 64-term high-precision Borwein reference value (exact to $< 10^{-45}$).
    """
    s = complex(s_param)
    n_t = max(1, int(num_terms))
    weights = borwein_dirichlet_eta_weights(n_t) if use_borwein else [1.0] * n_t
    eta_n = sum(((-1) ** k) * weights[k] * ((k + 1) ** (-s)) for k in range(n_t))

    ref_w = borwein_dirichlet_eta_weights(64)
    eta_ref = sum(((-1) ** k) * ref_w[k] * ((k + 1) ** (-s)) for k in range(64))

    conv_factor = 1.0 - (2.0 ** (1.0 - s))
    has_pole = abs(s - 1.0) < 1e-12
    zeta_n = eta_n / conv_factor if not has_pole and abs(conv_factor) > 1e-14 else complex(float("nan"), 0.0)
    zeta_ref = eta_ref / conv_factor if not has_pole and abs(conv_factor) > 1e-14 else complex(float("nan"), 0.0)

    # Exact closed-form check at positive even integers s = 2, 4, 6
    if abs(s - 2.0) < 1e-14:
        zeta_ref = complex((math.pi**2) / 6.0, 0.0)
        eta_ref = zeta_ref * conv_factor
    elif abs(s - 4.0) < 1e-14:
        zeta_ref = complex((math.pi**4) / 90.0, 0.0)
        eta_ref = zeta_ref * conv_factor

    w_norm = sum(weights[k] * ((k + 1) ** (-float(s.real))) for k in range(n_t))
    return {
        "s_real": float(s.real),
        "s_imag": float(s.imag),
        "num_terms": n_t,
        "use_borwein": use_borwein,
        "state_prep_l1_norm": float(w_norm),
        "eta_truncated_real": float(eta_n.real),
        "eta_truncated_imag": float(eta_n.imag),
        "eta_reference_real": float(eta_ref.real),
        "eta_reference_imag": float(eta_ref.imag),
        "zeta_truncated_real": float(zeta_n.real) if math.isfinite(zeta_n.real) else None,
        "zeta_truncated_imag": float(zeta_n.imag) if math.isfinite(zeta_n.imag) else None,
        "zeta_reference_real": float(zeta_ref.real) if math.isfinite(zeta_ref.real) else None,
        "zeta_reference_imag": float(zeta_ref.imag) if math.isfinite(zeta_ref.imag) else None,
        "zeta_abs_reference": float(abs(zeta_ref)) if math.isfinite(zeta_ref.real) else None,
        "truncation_error_abs": float(abs(zeta_n - zeta_ref)) if math.isfinite(zeta_n.real) else float(abs(eta_n - eta_ref)),
    }


# ===========================================================================
# 3. Ihara–Bass Graph Zeta Function & Hashimoto Non-Backtracking Matrix
# ===========================================================================


def evaluate_ihara_zeta_exact(
    num_vertices: int,
    edges: Sequence[tuple[int, int]],
    u_var: complex | float = 0.25,
    max_r: int = 6,
) -> dict[str, Any]:
    """Evaluate exact Ihara–Bass graph zeta function
    $$Z_G(u)^{-1} = (1 - u^2)^{|E|-|V|} \\det(I - u A_G + u^2(D_G - I)) = \\det(I - u B_G),$$
    non-backtracking closed walk counts $N_r^{\\mathrm{NBT}} = \\mathrm{Tr}(B_G^r)$, and
    Ramanujan **Graph Riemann Hypothesis** status ($|\\lambda| \\le 2\\sqrt{k-1}$ for $k$-regular $G$).
    """
    n_v = int(num_vertices)
    adj = np.zeros((n_v, n_v), dtype=float)
    dir_edges: list[tuple[int, int]] = []
    for u_i, v_i in edges:
        u0, v0 = int(u_i), int(v_i)
        adj[u0, v0] += 1.0
        adj[v0, u0] += 1.0
        dir_edges.append((u0, v0))
        dir_edges.append((v0, u0))

    degs = np.sum(adj, axis=1)
    deg_mat = np.diag(degs)
    m_e = len(edges)
    b_dim = len(dir_edges)
    b_mat = np.zeros((b_dim, b_dim), dtype=float)
    for i, (u1, v1) in enumerate(dir_edges):
        for j, (u2, v2) in enumerate(dir_edges):
            if v1 == u2 and v2 != u1:
                b_mat[i, j] = 1.0

    u_c = complex(u_var)
    bass_mat = np.eye(n_v, dtype=complex) - u_c * adj + (u_c**2) * (deg_mat - np.eye(n_v, dtype=complex))
    inv_zeta = ((1.0 - u_c**2) ** (m_e - n_v)) * complex(np.linalg.det(bass_mat))
    zeta_val = (1.0 / inv_zeta) if abs(inv_zeta) > 1e-14 else complex(float("inf"), 0.0)

    nbt_counts: list[int] = []
    b_pow = np.eye(b_dim, dtype=float)
    for _ in range(1, max(1, int(max_r)) + 1):
        b_pow = b_pow @ b_mat
        nbt_counts.append(int(round(float(np.trace(b_pow)))))

    is_regular = bool(np.allclose(degs, degs[0])) and degs[0] >= 2
    adj_eigs = np.linalg.eigvalsh(adj)
    k_reg = float(degs[0]) if is_regular else float(np.mean(degs))
    nontrivial = [abs(ev) for ev in adj_eigs if abs(abs(ev) - k_reg) > 1e-9]
    ramanujan_bound = 2.0 * math.sqrt(max(0.0, k_reg - 1.0)) if is_regular else None
    is_ramanujan = (
        bool(max(nontrivial, default=0.0) <= float(ramanujan_bound) + 1e-9)
        if (is_regular and ramanujan_bound is not None)
        else False
    )

    return {
        "num_vertices": n_v,
        "num_edges": m_e,
        "num_directed_edges": b_dim,
        "is_regular": is_regular,
        "regular_degree_k": int(round(k_reg)) if is_regular else None,
        "ramanujan_bound": ramanujan_bound,
        "satisfies_graph_riemann_hypothesis": is_ramanujan,
        "non_backtracking_walk_counts": nbt_counts,
        "hashimoto_matrix": b_mat,
        "zeta_inverse_real": float(inv_zeta.real),
        "zeta_inverse_imag": float(inv_zeta.imag),
        "ihara_zeta_real": float(zeta_val.real) if math.isfinite(zeta_val.real) else None,
        "ihara_zeta_imag": float(zeta_val.imag) if math.isfinite(zeta_val.imag) else None,
    }


# ===========================================================================
# 4. Walsh–Hadamard Pauli-Z Parity Decomposition & QPE / HSP Decoders
# ===========================================================================


def walsh_hadamard_1d(phases: Sequence[float]) -> list[float]:
    """Compute exact Walsh–Hadamard expansion coefficients $\\{\\hat{\\varphi}_s\\}_{s=0}^{2^m-1}$
    such that $\\varphi(x) = \\sum_{s=0}^{2^m-1} \\hat{\\varphi}_s (-1)^{\\mathrm{popcount}(s \\& x)}$
    on big-endian $m$-qubit integers $x \\in \\{0, \\dots, 2^m-1\\}$.
    """
    n = len(phases)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"walsh_hadamard_1d requires power-of-2 length (got {n}).")
    out = [float(v) for v in phases]
    step = 1
    while step < n:
        for i in range(0, n, step * 2):
            for j in range(step):
                u = out[i + j]
                v = out[i + j + step]
                out[i + j] = u + v
                out[i + j + step] = u - v
        step *= 2
    inv_n = 1.0 / float(n)
    return [v * inv_n for v in out]


def frobenius_walsh_pauli_terms(
    frobenius_angles: Sequence[float],
    extension_r: int = 1,
) -> tuple[int, list[tuple[tuple[int, ...], float]]]:
    """Decompose $U_{\\mathrm{Frob}}^r$ on $m_g = \\lceil\\log_2(\\max(1, g))\\rceil$ index wires
    plus 1 conjugate-pair wire into sparse Pauli-$Z$ parity rotations $(S_{\\mathrm{wires}}, \\gamma_S)$
    where basis state $|j\\rangle_{\\mathrm{idx}} |b\\rangle_{\\mathrm{conj}}$ ($b \\in \\{0, 1\\}$) receives
    phase $\\exp(+i (-1)^b r \\theta_j)$ for $0 \\le j < g$.

    Returns ``(num_coh_qubits, terms)`` where ``num_coh_qubits = m_g + 1`` and each ``S_wires``
    tuple indexes into ``[0, ..., m_g]`` (with ``m_g`` being the conjugate-pair qubit).
    """
    g = len(frobenius_angles)
    if g == 0:
        return 1, []
    m_g = int(math.ceil(math.log2(max(1, g))))
    dim_idx = 1 << m_g
    padded_idx = [float(extension_r) * float(frobenius_angles[j]) if j < g else 0.0 for j in range(dim_idx)]
    hat_idx = walsh_hadamard_1d(padded_idx)
    # Full phase is phi(j, b) = (-1)^b * padded_idx[j] = Z_conj * sum_s hat_idx[s] Z_idx^s!
    terms: list[tuple[tuple[int, ...], float]] = []
    conj_pos = m_g
    for mask, coeff in enumerate(hat_idx):
        if abs(coeff) < 1e-15:
            continue
        active_idx: list[int] = []
        for bit_k in range(m_g):
            # Big-endian bit bit_k corresponds to shift (m_g - 1 - bit_k)
            if (mask >> (m_g - 1 - bit_k)) & 1:
                active_idx.append(bit_k)
        active_idx.append(conj_pos)
        terms.append((tuple(active_idx), float(coeff)))
    return m_g + 1, terms


def decode_jacobian_hsp_probabilities(
    bitstring_probs: dict[str, float],
    hsp_bits_per_factor: int,
    num_factors: int,
    field_q: int,
    genus: int,
    known_other_resultants: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Decode Kitaev–Shor–Kedlaya Abelian HSP dual-character bitstring distribution on
    $\\mathrm{Jac}(C)(\\mathbb{F}_{q^r}) \\cong \\bigoplus_{\\ell=1}^k \\mathbb{Z}/d_\\ell\\mathbb{Z}$
    via continued-fraction / annihilator period recovery, reconstructing $|\\mathrm{Jac}| = \\prod_\\ell d_\\ell$
    and the Weil polynomial $Q_C(T)$ [Kedlaya, Zoo #64].
    """
    from fractions import Fraction

    m_bits = int(hsp_bits_per_factor)
    denom_grid = 1 << m_bits
    max_order_bound = int(math.ceil(((math.sqrt(field_q) + 1.0) ** (2 * max(1, genus)))))
    est_factors: list[int] = []

    for f_idx in range(num_factors):
        marginal: dict[int, float] = {}
        start = f_idx * m_bits
        end = start + m_bits
        for bs, pr in bitstring_probs.items():
            if len(bs) < end or pr <= 1e-12:
                continue
            y_val = int(bs[start:end], 2)
            marginal[y_val] = marginal.get(y_val, 0.0) + float(pr)

        # Peaks sit at round(k * 2^m / d_l); LCM of continued-fraction denominators recovers d_l!
        sorted_peaks = sorted(marginal.items(), key=lambda kv: -kv[1])
        lcm_d = 1
        for y_val, pr in sorted_peaks:
            if pr < 0.02 or y_val == 0:
                continue
            frac = Fraction(y_val, denom_grid).limit_denominator(max(2, max_order_bound))
            cand_lcm = math.lcm(lcm_d, frac.denominator)
            if cand_lcm <= max_order_bound:
                lcm_d = cand_lcm
        est_factors.append(max(1, lcm_d))

    est_order = 1
    for d_v in est_factors:
        est_order *= d_v

    out: dict[str, Any] = {
        "estimated_invariant_factors": est_factors,
        "estimated_jacobian_order": int(est_order),
    }
    if genus == 0:
        out["reconstructed_weil_polynomial"] = [1]
    elif genus == 1:
        out["reconstructed_weil_polynomial"] = reconstruct_weil_from_cyclic_resultants(field_q, 1, [est_order])
    elif known_other_resultants is not None and len(known_other_resultants) >= genus - 1:
        try:
            full_r = [est_order] + [int(x) for x in known_other_resultants]
            out["reconstructed_weil_polynomial"] = reconstruct_weil_from_cyclic_resultants(field_q, genus, full_r)
        except ValueError:
            pass
    return out


def decode_frobenius_qpe_probabilities(
    bitstring_probs: dict[str, float],
    qpe_bits: int,
    field_q: int,
    genus: int,
    extension_r: int = 1,
) -> dict[str, Any]:
    """Decode Frobenius eigenphase QPE histogram $\\{\\phi = y / 2^m\\}$ to estimate the trace
    $s_r = 2g\\,q^{r/2} \\sum_y P(y) \\cos(2\\pi r_{\\mathrm{eff}} y / 2^m)$ and point count $N_r = q^r + 1 - s_r$!
    """
    m_b = int(qpe_bits)
    denom = float(1 << m_b)
    mean_cos = 0.0
    for bs, pr in bitstring_probs.items():
        if not bs:
            continue
        y_val = int(bs[:m_b], 2)
        ang = 2.0 * math.pi * float(y_val) / denom
        mean_cos += float(pr) * math.cos(ang)
    scale = 2.0 * float(genus) * (float(field_q) ** (0.5 * float(extension_r)))
    s_r_est = scale * mean_cos
    n_r_est = (field_q**extension_r) + 1.0 - s_r_est
    return {
        "estimated_frobenius_trace": float(s_r_est),
        "estimated_point_count": float(n_r_est),
        "rounded_point_count": int(round(n_r_est)),
    }


# ===========================================================================
# 5. Unified Exact Reference Diagnostics Builder
# ===========================================================================


def compute_exact_zeta_reference(
    params: ZetaFunctionParams,
    hp: ZetaFunctionHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_offset: float = 0.0,
) -> dict[str, Any]:
    """Populate exact reference scalars, polynomials, point counts, and expected circuit observables."""
    zt = resolved["zeta_type"]
    diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "constant_offset": float(extra_offset),
        "output_encoding": output_encoding,
    }

    if zt == "riemann_dirichlet":
        s_c = complex(resolved["s_param"])
        m_q = int(resolved["truncation_qubits"])
        riem = evaluate_riemann_dirichlet_exact(s_c, num_terms=1 << m_q, use_borwein=hp.use_borwein_acceleration)
        eta_c = complex(riem["eta_truncated_real"], riem["eta_truncated_imag"])
        conv = 1.0 - (2.0 ** (1.0 - s_c))
        zeta_c = eta_c / conv if abs(conv) > 1e-14 else eta_c
        target_q = eta_c.real if params.quadrature == "real" else eta_c.imag
        diag.update(
            {
                "s_real": float(s_c.real),
                "s_imag": float(s_c.imag),
                "dirichlet_conversion_real": float(conv.real),
                "dirichlet_conversion_imag": float(conv.imag),
                "exact_eta_real": float(eta_c.real),
                "exact_eta_imag": float(eta_c.imag),
                "exact_zeta_real": float(zeta_c.real),
                "exact_zeta_imag": float(zeta_c.imag),
                "exact_zeta_reference_real": riem["zeta_reference_real"],
                "exact_zeta_reference_imag": riem["zeta_reference_imag"],
                "exact_primary_real": float(zeta_c.real),
                "exact_primary_imag": float(zeta_c.imag),
                "exact_measured_quadrature": float(target_q / max(abs(rescaling_factor), 1e-30)),
            }
        )
        return diag

    if zt == "ihara_graph":
        r_i = int(resolved["extension_r"])
        ihara = evaluate_ihara_zeta_exact(
            int(resolved["num_vertices"]),
            resolved["graph_edges"],
            resolved["zeta_variable_t"],
            max_r=max(6, r_i),
        )
        nbt_r = ihara["non_backtracking_walk_counts"][r_i - 1]
        diag.update(
            {
                "satisfies_graph_riemann_hypothesis": ihara["satisfies_graph_riemann_hypothesis"],
                "exact_non_backtracking_walks_r": int(nbt_r),
                "exact_ihara_zeta_real": ihara["ihara_zeta_real"],
                "exact_ihara_zeta_imag": ihara["ihara_zeta_imag"],
                "exact_primary_real": float(nbt_r),
                "exact_primary_imag": 0.0,
                "exact_measured_quadrature": float(nbt_r / max(abs(rescaling_factor), 1e-30))
                if params.quadrature == "real"
                else 0.0,
            }
        )
        return diag

    # Curve over GF(q)
    q_i = int(resolved["field_q"])
    r_i = int(resolved["extension_r"])
    g_i = int(resolved["genus"])
    weil_poly = list(resolved["weil_polynomial"])
    pts = list(resolved["point_counts"])
    cyc_res = list(resolved["cyclic_resultants"])
    n_r = int(pts[r_i - 1])
    s_r = int(q_i**r_i + 1 - n_r)
    jac_r = int(resolved["jacobian_order_r"])
    t_c = complex(resolved["zeta_variable_t"])
    q_at_t = sum(weil_poly[k] * (t_c**k) for k in range(len(weil_poly)))
    denom_t = (1.0 - t_c) * (1.0 - q_i * t_c)
    zeta_at_t = q_at_t / denom_t if abs(denom_t) > 1e-14 else q_at_t

    diag.update(
        {
            "field_q": q_i,
            "extension_r": r_i,
            "genus": g_i,
            "exact_weil_polynomial": weil_poly,
            "exact_point_counts": pts[:6],
            "exact_point_count_r": n_r,
            "exact_frobenius_trace_r": s_r,
            "exact_jacobian_order_r": jac_r,
            "exact_cyclic_resultants": cyc_res,
            "exact_l_polynomial_real": float(q_at_t.real),
            "exact_l_polynomial_imag": float(q_at_t.imag),
            "exact_zeta_at_t_real": float(zeta_at_t.real),
            "exact_zeta_at_t_imag": float(zeta_at_t.imag),
        }
    )

    if method == "zeta_resolvent_lcu":
        target_val = q_at_t.real if params.quadrature == "real" else q_at_t.imag
        diag["exact_primary_real"] = float(q_at_t.real)
        diag["exact_primary_imag"] = float(q_at_t.imag)
        diag["exact_measured_quadrature"] = float(target_val / max(abs(rescaling_factor), 1e-30))
    elif method == "kedlaya_jacobian_hsp":
        diag["exact_primary_real"] = float(jac_r)
        diag["exact_primary_imag"] = 0.0
    elif method in ("additive_character_point_count", "point_counting_qae"):
        diag["exact_primary_real"] = float(n_r)
        diag["exact_primary_imag"] = 0.0
        if output_encoding == "affine_character_overlap":
            aff_n = float(resolved.get("affine_points_r1") or 0)
            diag["exact_measured_quadrature"] = float(aff_n / max(abs(rescaling_factor), 1e-30)) if params.quadrature == "real" else 0.0
    else:
        # Frobenius trace methods: N_r = (q^r + 1) - s_r
        diag["exact_primary_real"] = float(n_r)
        diag["exact_primary_imag"] = 0.0
        if output_encoding == "frobenius_trace_overlap":
            diag["exact_measured_quadrature"] = (
                float(s_r / max(abs(rescaling_factor), 1e-30)) if (params.quadrature == "real" and g_i > 0) else 0.0
            )
    return diag
