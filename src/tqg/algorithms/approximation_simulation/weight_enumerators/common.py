"""Shared algebraic, finite-field Gauss-sum, MacWilliams / Krawtchouk transform,
Knill–Laflamme Pauli-network reduction, and Shor–Laflamme / Rains shadow primitives
for *Weight Enumerators* (`weight_enumerators`).
"""

from __future__ import annotations

import cmath
from itertools import product
import math
from typing import Any, Sequence
import numpy as np

from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
    WeightEnumeratorHyperparams,
    WeightEnumeratorParams,
    compute_cyclotomic_cosets,
    resolve_weight_enumerator_specification,
)
from tqg.qec import QECStabilizerCode, _gf2_nullspace, _gf2_rref


# ===========================================================================
# 1. GF(2) Linear Algebra & Knill–Laflamme [Zoo #65] Matrix Factorizations
# ===========================================================================


def gf2_rank_factorization(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor $A \\in \\mathbb{F}_2^{n \\times n}$ of $\\mathbb{F}_2$-rank $r$ as $A \\equiv X Y^T \\pmod 2$,
    where $X, Y \\in \\mathbb{F}_2^{n \\times r}$ both have full column rank $r$
    [Knill & Laflamme (2001), Zoo #65, Problem 4].
    """
    a = np.asarray(mat, dtype=int) % 2
    rref, pivs = _gf2_rref(a)
    r = len(pivs)
    if r == 0:
        return np.zeros((a.shape[0], 0), dtype=int), np.zeros((a.shape[1], 0), dtype=int)
    x_mat = (a[:, pivs] % 2).astype(int)
    y_mat = (rref[:r, :].T % 2).astype(int)
    return x_mat, y_mat


def knill_laflamme_full_rank_h2(h0: np.ndarray, h1: np.ndarray) -> np.ndarray:
    """Constructive implementation of **Lemma 6** of Knill & Laflamme (`arXiv:quant-ph/9909094` [Zoo #65]):
    Given $H_0, H_1 \\in \\mathbb{F}_2^{n \\times N}$ ($n \\ge N$) with $\\mathrm{diag}(H_0^T H_1) = I_N$,
    constructs a full-row-rank $H_2 \\in \\mathbb{F}_2^{n \\times N}$ satisfying
    $$\\mathrm{lwtr}(H_2^T H_1) = \\mathrm{lwtr}(H_0^T H_1) \\quad \\text{and} \\quad \\mathrm{diag}(H_2^T H_1) = I_N \\pmod 2.$$
    """
    h0_m = np.asarray(h0, dtype=int) % 2
    h1_m = np.asarray(h1, dtype=int) % 2
    n_rows, n_cols = h0_m.shape
    if n_rows < n_cols:
        raise ValueError(f"knill_laflamme_full_rank_h2 requires n_rows ({n_rows}) >= n_cols ({n_cols}).")

    target_prod = (h0_m.T @ h1_m) % 2
    if not np.array_equal(np.diag(target_prod), np.ones(n_cols, dtype=int)):
        raise ValueError("knill_laflamme_full_rank_h2 requires diag(H0^T H1) == I.")

    h2 = np.zeros_like(h0_m)
    chosen_span: list[np.ndarray] = []

    def _in_span(vec: np.ndarray, basis_vecs: list[np.ndarray]) -> bool:
        if not basis_vecs:
            return bool(np.all(vec == 0))
        mat_b = np.vstack(basis_vecs)
        _, piv_b = _gf2_rref(mat_b)
        _, piv_aug = _gf2_rref(np.vstack([mat_b, vec]))
        return len(piv_aug) == len(piv_b)

    # Construct columns c'_{N-1}, c'_{N-2}, ..., c'_0 backwards!
    for k in range(n_cols - 1, -1, -1):
        # Solve d_j^T c'_k = d_j^T c_k = (H0^T H1)_{k, j} for all 0 <= j <= k (row k of lwtr + diag!)
        d_sub = h1_m[:, : k + 1].T  # (k+1) x n_rows
        rhs = target_prod[k, : k + 1] % 2
        aug = np.hstack([d_sub, rhs[:, None]]).astype(np.uint8)
        rref_aug, piv_cols = _gf2_rref(aug)
        piv_vars = [c for c in piv_cols if c < n_rows]
        rank = len(piv_vars)
        free_vars = [c for c in range(n_rows) if c not in piv_vars]

        #Particular solution x_0
        x0 = np.zeros(n_rows, dtype=int)
        for idx_r, pv in enumerate(piv_vars):
            x0[pv] = int(rref_aug[idx_r, n_rows])

        # Homogeneous basis of ker(d_sub)
        null_vecs: list[np.ndarray] = []
        for fv in free_vars:
            nv = np.zeros(n_rows, dtype=int)
            nv[fv] = 1
            for idx_r, pv in enumerate(piv_vars):
                if rref_aug[idx_r, fv]:
                    nv[pv] = 1
            null_vecs.append(nv)

        # Search affine space x0 + span(null_vecs) for a vector outside span(chosen_span)
        selected: np.ndarray | None = None
        if not _in_span(x0, chosen_span):
            selected = x0
        else:
            for nv in null_vecs:
                cand = (x0 ^ nv) % 2
                if not _in_span(cand, chosen_span):
                    selected = cand
                    break
            if selected is None:
                for mask in range(1, 1 << min(12, len(null_vecs))):
                    cand = x0.copy()
                    for b_i in range(min(12, len(null_vecs))):
                        if (mask >> b_i) & 1:
                            cand ^= null_vecs[b_i]
                    if not _in_span(cand, chosen_span):
                        selected = cand
                        break
        if selected is None:
            selected = x0
        h2[:, k] = selected
        chosen_span.append(selected)

    return h2 % 2


# ===========================================================================
# 2. Classical Weight Spectrum, Krawtchouk / MacWilliams & QWGT Evaluators
# ===========================================================================


def krawtchouk_polynomial(n: int, k: int, x: int, q: int = 2) -> int:
    """Evaluate the $q$-ary Krawtchouk polynomial
    $$K_k(x; n, q) = \\sum_{j=0}^k (-1)^j (q - 1)^{k - j} \\binom{x}{j} \\binom{n - x}{k - j}.$$
    """
    total = 0
    for j in range(max(0, k - (n - x)), min(k, x) + 1):
        sign = -1 if (j & 1) else 1
        total += sign * ((q - 1) ** (k - j)) * math.comb(x, j) * math.comb(n - x, k - j)
    return int(total)


def macwilliams_dual_spectrum(primal_spectrum: Sequence[int], code_dimension_k: int, q: int = 2) -> list[int]:
    """Compute exact dual weight spectrum $B_w = \\frac{1}{q^k} \\sum_{i=0}^n A_i K_w(i; n, q)$ via Krawtchouk transform."""
    n = len(primal_spectrum) - 1
    denom = q**code_dimension_k
    dual: list[int] = []
    for w in range(n + 1):
        acc = sum(int(primal_spectrum[i]) * krawtchouk_polynomial(n, w, i, q=q) for i in range(n + 1))
        dual.append(int(round(acc / denom)))
    return dual


def evaluate_classical_weight_enumerator_exact(
    generator_matrix_g: np.ndarray,
    code_length_n: int,
    *,
    x_var: complex | float = 1.0,
    y_var: complex | float = 2.0,
) -> dict[str, Any]:
    """Enumerate all $2^k$ codewords of $G \\in \\mathbb{F}_2^{k \\times n}$ via fast Gray-code XOR stepping
    to obtain exact weight spectrum $\\{A_w\\}$ and $S_{\\mathcal{C}}(x, y) = \\sum_{w=0}^n A_w x^w y^{n - w}$.
    """
    g = np.asarray(generator_matrix_g, dtype=np.uint8) & 1
    k = int(g.shape[0])
    n = int(code_length_n)
    spectrum = [0] * (n + 1)

    if k == 0:
        spectrum[0] = 1
    else:
        cw = np.zeros(n, dtype=np.uint8)
        spectrum[0] = 1
        prev_gray = 0
        for step in range(1, 1 << k):
            gray = step ^ (step >> 1)
            diff_bit = (gray ^ prev_gray).bit_length() - 1
            cw ^= g[diff_bit]
            spectrum[int(np.sum(cw))] += 1
            prev_gray = gray

    xc, yc = complex(x_var), complex(y_var)
    s_val = sum(
        spectrum[w] * (xc**w) * (yc ** (n - w))
        for w in range(n + 1)
        if spectrum[w] != 0
    )
    min_d = next((w for w in range(1, n + 1) if spectrum[w] > 0), 0)
    return {
        "code_length_n": n,
        "code_dimension_k": k,
        "num_codewords": 1 << k,
        "minimum_distance": min_d,
        "weight_spectrum": spectrum,
        "enumerator_real": float(complex(s_val).real),
        "enumerator_imag": float(complex(s_val).imag),
        "enumerator_abs": float(abs(s_val)),
    }


def evaluate_qwgt_enumerator_exact(
    parity_matrix_a: np.ndarray,
    quadratic_matrix_b: np.ndarray,
    *,
    x_var: complex | float = 4.0,
    y_var: complex | float = 3.0,
    generator_matrix_g: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate exact Quadratically Signed Weight Enumerator [Knill & Laflamme, Zoo #65; Geraci, Zoo #45]:
    $$S(A, B, x, y) = \\sum_{c \\in \\mathbb{F}_2^n : A c = 0} (-1)^{c^T B c} x^{|c|} y^{n - |c|}.$$
    """
    a_mat = np.asarray(parity_matrix_a, dtype=int) % 2
    b_mat = np.asarray(quadratic_matrix_b, dtype=int) % 2
    n = int(a_mat.shape[1])
    g_mat = (
        np.asarray(generator_matrix_g, dtype=int) % 2
        if generator_matrix_g is not None
        else _gf2_nullspace(a_mat).astype(int)
    )
    k = int(g_mat.shape[0])
    xc, yc = complex(x_var), complex(y_var)

    pos_spectrum = [0] * (n + 1)
    neg_spectrum = [0] * (n + 1)
    total = 0.0j

    for u in range(1 << k):
        if k == 0:
            c = np.zeros(n, dtype=int)
        else:
            u_bits = np.array([(u >> (k - 1 - b)) & 1 for b in range(k)], dtype=int)
            c = (u_bits @ g_mat) % 2
        quad = int((c @ b_mat @ c) % 2)
        wt = int(np.sum(c))
        if quad == 0:
            pos_spectrum[wt] += 1
            total += (xc**wt) * (yc ** (n - wt))
        else:
            neg_spectrum[wt] += 1
            total -= (xc**wt) * (yc ** (n - wt))

    promise_threshold = 0.5 * ((abs(xc) ** 2 + abs(yc) ** 2) ** (0.5 * n))
    return {
        "code_length_n": n,
        "code_dimension_k": k,
        "num_codewords": 1 << k,
        "positive_sign_spectrum": pos_spectrum,
        "negative_sign_spectrum": neg_spectrum,
        "signed_net_spectrum": [pos_spectrum[w] - neg_spectrum[w] for w in range(n + 1)],
        "qwgt_real": float(total.real),
        "qwgt_imag": float(total.imag),
        "qwgt_abs": float(abs(total)),
        "qwgt_sign": 1 if total.real >= 0.0 else -1,
        "knill_laflamme_promise_threshold": float(promise_threshold),
        "satisfies_knill_laflamme_promise": bool(abs(total) >= promise_threshold - 1e-12),
    }


# ===========================================================================
# 3. Finite Field GF(q^k), McEliece Gauss Sums & Irreducible Cyclic Codes [Zoo #46]
# ===========================================================================


def _construct_prime_power_gf_tables(p: int, k: int) -> dict[str, Any]:
    """Construct multiplication/power tables and absolute trace $\\mathrm{Tr}_{\\mathbb{F}_{p^k}/\\mathbb{F}_p}(\\alpha^t)$
    for $\\mathbb{F}_{p^k}$ ($p$ prime, $p^k \\le 4096$) generated by a primitive element $\\alpha$.
    """
    order_mult = (p**k) - 1

    def _poly_mul_mod(a: list[int], b: list[int], mod_p: list[int]) -> list[int]:
        res = [0] * (2 * k - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        res[i + j] = (res[i + j] + ai * bj) % p
        for deg in range(2 * k - 2, k - 1, -1):
            coeff = res[deg] % p
            if coeff:
                for idx_m in range(k + 1):
                    res[deg - k + idx_m] = (res[deg - k + idx_m] - coeff * mod_p[idx_m]) % p
        return [c % p for c in res[:k]]

    # Find a monic primitive polynomial of degree k over F_p (so x = [0, 1, 0, ...] has order p^k - 1!)
    x_elem = [1 % p] if k == 1 else ([0, 1] + [0] * (k - 2))
    prim_mod: list[int] | None = None
    found_powers: list[list[int]] = []

    for coeffs_low in product(range(p), repeat=k):
        if coeffs_low[0] == 0:
            continue
        cand_mod = list(coeffs_low) + [1]
        if k == 1:
            # Find primitive root mod p
            g_root = (-coeffs_low[0]) % p
            if g_root == 0:
                continue
            powers_1 = [1]
            seen_1 = {1}
            cur_1 = 1
            for _ in range(1, order_mult):
                cur_1 = (cur_1 * g_root) % p
                if cur_1 in seen_1:
                    break
                seen_1.add(cur_1)
                powers_1.append(cur_1)
            if len(powers_1) == order_mult:
                prim_mod = cand_mod
                found_powers = [[v] for v in powers_1]
                break
            continue

        powers: list[list[int]] = [[1] + [0] * (k - 1)]
        seen = {tuple(powers[0])}
        cur = powers[0]
        ok = True
        for _ in range(1, order_mult):
            cur = _poly_mul_mod(cur, x_elem, cand_mod)
            t_cur = tuple(cur)
            if t_cur in seen:
                ok = False
                break
            seen.add(t_cur)
            powers.append(cur)
        if ok and _poly_mul_mod(cur, x_elem, cand_mod) == [1] + [0] * (k - 1):
            prim_mod = cand_mod
            found_powers = powers
            break

    if prim_mod is None:
        raise RuntimeError(f"Failed to locate primitive polynomial for GF({p}^{k}).")

    # Compute Tr_{GF(p^k)/GF(p)}(alpha^t) = sum_{j=0}^{k-1} (alpha^t)^{p^j} = sum_{j=0}^{k-1} alpha^{t * p^j mod (p^k-1)}!
    traces: list[int] = []
    for t in range(order_mult):
        acc_poly = [0] * k
        for j in range(k):
            exp_j = (t * (p**j)) % order_mult
            vec = found_powers[exp_j]
            for c_i in range(k):
                acc_poly[c_i] = (acc_poly[c_i] + vec[c_i]) % p
        traces.append(int(acc_poly[0]))

    return {
        "p": p,
        "k": k,
        "q_pow_k": p**k,
        "mult_order": order_mult,
        "primitive_polynomial": prim_mod,
        "traces_of_powers": traces,
    }


def evaluate_irreducible_cyclic_gauss_sums_exact(
    field_q: int = 2,
    extension_k: int = 3,
    index_n: int = 1,
    *,
    x_var: complex | float = 1.0,
    y_var: complex | float = 2.0,
) -> dict[str, Any]:
    """Evaluate exact finite-field Gauss sums $G_{\\mathbb{F}_{q^k}}(\\bar{\\chi}^a, \\psi_1)$ ($1 \\le a \\le d-1$),
    $q$-cyclotomic coset weights via McEliece's Theorem, and the exact weight enumerator polynomial
    $S_{\\mathcal{C}}(x, y)$ of an $[n, k]_q$ irreducible cyclic code ($n = (q^k - 1)/N$, $d = \\gcd(N, (q^k - 1)/(q - 1))$)
    [Geraci & Van Bussel (2007), Zoo #46; Geraci & Lidar (2008), Zoo #47].
    """
    q = int(field_q)
    k = int(extension_k)
    idx_n = int(index_n)
    # Factor prime characteristic p where q = p^e (standard case q prime)
    p = next(f for f in range(2, q + 1) if q % f == 0)
    e_q = round(math.log(q, p))
    if p**e_q != q:
        raise ValueError(f"field_q={q} must be a prime or prime power.")

    q_k = q**k
    if (q_k - 1) % idx_n != 0:
        raise ValueError(f"index_n={idx_n} must divide q^k - 1 = {q_k - 1}.")
    n_code = (q_k - 1) // idx_n
    d_ord = math.gcd(idx_n, (q_k - 1) // (q - 1))
    coset_info = compute_cyclotomic_cosets(idx_n, q)

    gf = _construct_prime_power_gf_tables(p, e_q * k)
    traces = gf["traces_of_powers"]
    mult_ord = q_k - 1

    # Additive character psi_1(alpha^t) = exp(2*pi*i * Tr_{GF(q^k)/GF(p)}(alpha^t) / p)
    ts = np.arange(mult_ord, dtype=np.int64)
    tr_arr = np.asarray(traces, dtype=np.int64)
    psi_vals = np.exp(2j * math.pi * tr_arr / p)

    gauss_sums: dict[int, complex] = {}
    gauss_norms_ok = True
    for a in range(1, d_ord):
        # bar_chi(alpha) = exp(2*pi*i / d_ord) -> bar_chi^a(alpha^t) = exp(2*pi*i * a * t / d_ord)
        chi_a = np.exp(2j * math.pi * ((a * ts) % d_ord) / d_ord)
        g_val = complex(np.sum(chi_a * psi_vals))
        gauss_sums[a] = g_val
        if abs(abs(g_val) - math.sqrt(q_k)) > 1e-8:
            gauss_norms_ok = False

    # McEliece's formula (Eq. 3 of Geraci & Van Bussel [Zoo #46]) evaluated ONLY on cyclotomic coset leaders!
    base_wt = (q_k * (q - 1)) / (q * idx_n)
    scale_wt = (q - 1) / (q * idx_n)
    spectrum_dict: dict[int, int] = {0: 1}
    coset_weights: list[dict[str, Any]] = []

    for leader, c_size in zip(coset_info["coset_leaders"], coset_info["coset_sizes"]):
        sum_g = 0.0j
        for a in range(1, d_ord):
            sum_g += cmath.exp(-2j * math.pi * a * leader / d_ord) * gauss_sums[a]
        w_exact_float = base_wt - scale_wt * sum_g.real
        w_int = int(round(w_exact_float))
        multiplicity = n_code * int(c_size)  # (q^k - 1)/N * |C_s| codewords share this exact weight!
        spectrum_dict[w_int] = spectrum_dict.get(w_int, 0) + multiplicity
        coset_weights.append(
            {
                "coset_leader": int(leader),
                "coset_size": int(c_size),
                "hamming_weight": w_int,
                "codeword_multiplicity": multiplicity,
            }
        )

    xc, yc = complex(x_var), complex(y_var)
    s_val = sum(cnt * (xc**w) * (yc ** (n_code - w)) for w, cnt in spectrum_dict.items())
    min_d = min((w for w in spectrum_dict if w > 0), default=0)
    full_spectrum = [spectrum_dict.get(w, 0) for w in range(n_code + 1)] if n_code <= 512 else None

    return {
        "field_q": q,
        "extension_k": k,
        "index_n": idx_n,
        "character_order_d": d_ord,
        "code_length_n": n_code,
        "code_dimension_k": k,
        "num_codewords": q_k,
        "minimum_distance": min_d,
        "cyclotomic_cosets": coset_info,
        "coset_weight_table": coset_weights,
        "gauss_sums": {
            f"a={a}": {"real": float(gv.real), "imag": float(gv.imag), "abs": float(abs(gv))}
            for a, gv in gauss_sums.items()
        },
        "gauss_sum_magnitude_sqrt_qk_verified": gauss_norms_ok,
        "sparse_weight_spectrum": {str(w): cnt for w, cnt in sorted(spectrum_dict.items())},
        "weight_spectrum": full_spectrum,
        "enumerator_real": float(complex(s_val).real),
        "enumerator_imag": float(complex(s_val).imag),
        "enumerator_abs": float(abs(s_val)),
        "psi_traces_table": traces,
    }


# ===========================================================================
# 4. Quantum Shor–Laflamme & Rains Shadow Weight Enumerators [Shi et al. 2025]
# ===========================================================================


def extract_symplectic_stabilizer_generators(resolved: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return binary symplectic stabilizer generators $(S_X, S_Z, \\text{phases})$ ($S_X, S_Z \\in \\mathbb{F}_2^{m \\times n}$,
    $\\text{phases} \\in \\{+1, -1\\}^m$) for any CSS, graph-state, or Pauli-string stabilizer code.
    """
    if "qec_code" in resolved:
        qec_c: QECStabilizerCode = resolved["qec_code"]
        rref_hx, piv_hx = _gf2_rref(qec_c.hx)
        rref_hz, piv_hz = _gf2_rref(qec_c.hz)
        hx_ind = rref_hx[: len(piv_hx)]
        hz_ind = rref_hz[: len(piv_hz)]
        n = qec_c.num_physical_qubits
        sx = np.vstack([hx_ind, np.zeros_like(hz_ind)]).astype(np.uint8) if (hx_ind.size or hz_ind.size) else np.zeros((0, n), dtype=np.uint8)
        sz = np.vstack([np.zeros_like(hx_ind), hz_ind]).astype(np.uint8) if (hx_ind.size or hz_ind.size) else np.zeros((0, n), dtype=np.uint8)
        return sx, sz, [1] * sx.shape[0]

    if "graph_edges" in resolved:
        n = int(resolved["num_qubits"])
        sx = np.eye(n, dtype=np.uint8)
        sz = np.zeros((n, n), dtype=np.uint8)
        for u, v in resolved["graph_edges"]:
            sz[int(u), int(v)] ^= 1
            sz[int(v), int(u)] ^= 1
        return sx, sz, [1] * n

    stabs: list[str] = list(resolved["stabilizers"])
    m = len(stabs)
    n = int(resolved["num_qubits"])
    sx = np.zeros((m, n), dtype=np.uint8)
    sz = np.zeros((m, n), dtype=np.uint8)
    signs: list[int] = []
    for r, raw_s in enumerate(stabs):
        s = raw_s.strip()
        sgn = -1 if s.startswith("-") else 1
        s_clean = s.lstrip("+-")
        signs.append(sgn)
        for c, ch in enumerate(s_clean.upper()):
            if ch == "X":
                sx[r, c] = 1
            elif ch == "Z":
                sz[r, c] = 1
            elif ch == "Y":
                sx[r, c] = 1
                sz[r, c] = 1
    return sx, sz, signs


def build_code_projector_matrix_big(resolved: dict[str, Any]) -> tuple[np.ndarray, int, int]:
    """Construct exact big-endian code projector $P_{\\mathcal{Q}} = \\prod_{j=1}^m \\frac{I + S_j}{2}$
    ($\\mathrm{Tr}(P_{\\mathcal{Q}}) = K = 2^k$) for small stabilizer codes ($n \\le 8$).
    """
    sx, sz, signs = extract_symplectic_stabilizer_generators(resolved)
    n = int(resolved["num_qubits"])
    m = int(sx.shape[0])
    k = n - m
    dim = 1 << n

    i2 = np.eye(2, dtype=complex)
    px = np.array([[0, 1], [1, 0]], dtype=complex)
    py = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pz = np.array([[1, 0], [0, -1]], dtype=complex)

    proj = np.eye(dim, dtype=complex)
    for r in range(m):
        op = np.array([[complex(signs[r])]], dtype=complex)
        for c in range(n):
            xb, zb = int(sx[r, c]), int(sz[r, c])
            g = py if (xb and zb) else (px if xb else (pz if zb else i2))
            op = np.kron(op, g)
        proj = 0.5 * (proj + proj @ op)
    return proj, n, 1 << k


def shor_laflamme_and_shadow_from_a_spectrum(
    a_spectrum: Sequence[float],
    num_qubits: int,
    code_dim_k_states: int,
) -> tuple[list[float], list[float]]:
    """Transform Shor–Laflamme $A_w(\\mathcal{Q})$ ($w = 0, \\dots, n$) into:
    - Dual Shor–Laflamme $B_w(\\mathcal{Q})$ via Quantum MacWilliams $B(x, y) = \\frac{K}{2^n} A(x + 3y, x - y)$,
    - Rains Shadow Enumerator $S_w(\\mathcal{Q})$ via $S(x, y) = \\frac{K}{2^n} A(x + 3y, y - x) \\ge 0$.
    """
    n = int(num_qubits)
    k_dim = int(code_dim_k_states)
    scale = float(k_dim) / float(1 << n)

    # Exact polynomial expansion in O(n^3) integer/float arithmetic (zero SymPy overhead!)
    b_spec = [0.0] * (n + 1)
    s_spec = [0.0] * (n + 1)
    for w in range(n + 1):
        aw = float(a_spectrum[w])
        if abs(aw) < 1e-15:
            continue
        # Expand (x + 3y)^{n - w} = sum_i C(n-w, i) 3^i x^{n-w-i} y^i
        p1 = [math.comb(n - w, i) * (3**i) for i in range(n - w + 1)]
        # Expand (x - y)^w = sum_j C(w, j) (-1)^j x^{w-j} y^j  AND  (y - x)^w = (-1)^w (x - y)^w!
        p2_b = [math.comb(w, j) * ((-1) ** j) for j in range(w + 1)]
        sign_s = -1.0 if (w & 1) else 1.0
        for i, c1 in enumerate(p1):
            for j, c2 in enumerate(p2_b):
                prod_c = aw * scale * c1 * c2
                b_spec[i + j] += prod_c
                s_spec[i + j] += sign_s * prod_c
    return b_spec, s_spec


def reconstruct_shor_laflamme_from_shadow_probabilities(
    zero_count_probs: Sequence[float],
    num_qubits: int,
    code_dim_k_states: int = 1,
) -> dict[str, Any]:
    """Invert the $n$-qubit parallelized SWAP / Bell singlet-count distribution $p_r = \\Pr(\\#\\text{triplets} = r)$
    [Shi, Guo, Zhang & Zhao (2025), `arXiv:2406.18280`] into:
    - Rains Shadow Enumerator $S_r(\\mathcal{Q}) = 2^n K p_r \\ge 0$,
    - Shor–Laflamme $A(x, y) = \\sum_{r=0}^n p_r (x + y)^r (x - 3y)^{n - r}$,
    - Shor–Laflamme $B(x, y) = K \\sum_{r=0}^n p_r (x + y)^r (3y - x)^{n - r}$,
    - Estimated quantum minimum distance $d(\\mathcal{Q})$ and $t$-uniformity!
    """
    n = int(num_qubits)
    k_dim = max(1, int(code_dim_k_states))
    probs = [float(zero_count_probs[r]) for r in range(n + 1)]
    s_spec = [(1 << n) * k_dim * probs[r] for r in range(n + 1)]

    a_spec = [0.0] * (n + 1)
    b_spec = [0.0] * (n + 1)
    for r in range(n + 1):
        pr = probs[r]
        if abs(pr) < 1e-15:
            continue
        # (x + y)^r = sum_i C(r, i) x^{r-i} y^i
        p_xy = [math.comb(r, i) for i in range(r + 1)]
        # (x - 3y)^{n-r} = sum_j C(n-r, j) (-3)^j x^{n-r-j} y^j
        p_a = [math.comb(n - r, j) * ((-3) ** j) for j in range(n - r + 1)]
        # (3y - x)^{n-r} = (-1)^{n-r} (x - 3y)^{n-r}
        sign_b = -1.0 if ((n - r) & 1) else 1.0
        for i, c1 in enumerate(p_xy):
            for j, c2 in enumerate(p_a):
                term = pr * c1 * c2
                a_spec[i + j] += term
                b_spec[i + j] += k_dim * sign_b * term

    if k_dim > 1:
        det_d = next((w for w in range(1, n + 1) if (b_spec[w] - a_spec[w]) > 0.25), n)
    else:
        # Pure state [[n, 0, d]]: quantum distance is min{w >= 1 : A_w > 0}!
        det_d = next((w for w in range(1, n + 1) if a_spec[w] > 0.25), n + 1)
    t_unif = 0
    if k_dim == 1:
        for w in range(1, n // 2 + 1):
            if abs(a_spec[w]) < 0.25:
                t_unif = w
            else:
                break

    return {
        "shor_laflamme_a": [float(v) for v in a_spec],
        "shor_laflamme_b": [float(v) for v in b_spec],
        "rains_shadow_s": [float(v) for v in s_spec],
        "shadow_inequalities_satisfied": bool(all(v >= -1e-9 for v in s_spec)),
        "detected_quantum_distance": int(det_d),
        "t_uniformity": int(t_unif),
    }


def evaluate_quantum_weight_enumerators_exact(
    resolved: dict[str, Any],
    *,
    x_var: complex | float = 1.0,
    y_var: complex | float = 2.0,
) -> dict[str, Any]:
    """Compute exact Shor–Laflamme $A_w(\\mathcal{Q}), B_w(\\mathcal{Q})$, Rains Shadow $S_w(\\mathcal{Q})$,
    quantum minimum distance $d(\\mathcal{Q})$, and $t$-uniformity via symplectic stabilizer enumeration!
    """
    sx, sz, _ = extract_symplectic_stabilizer_generators(resolved)
    n = int(resolved["num_qubits"])
    m = int(sx.shape[0])
    k_log = n - m
    k_dim = 1 << k_log

    a_spec = [0.0] * (n + 1)
    if m == 0:
        a_spec[0] = 1.0
    else:
        xv = np.zeros(n, dtype=np.uint8)
        zv = np.zeros(n, dtype=np.uint8)
        a_spec[0] = 1.0
        prev_gray = 0
        for step in range(1, 1 << m):
            gray = step ^ (step >> 1)
            bit = (gray ^ prev_gray).bit_length() - 1
            xv ^= sx[bit]
            zv ^= sz[bit]
            a_spec[int(np.sum(xv | zv))] += 1.0
            prev_gray = gray

    b_spec, s_spec = shor_laflamme_and_shadow_from_a_spectrum(a_spec, n, k_dim)
    if k_dim > 1:
        q_dist = next((w for w in range(1, n + 1) if (b_spec[w] - a_spec[w]) > 0.5), n)
    else:
        q_dist = next((w for w in range(1, n + 1) if a_spec[w] > 0.5), n + 1)

    t_unif = 0
    if k_dim == 1:
        for w in range(1, n // 2 + 1):
            if abs(a_spec[w]) < 0.5:
                t_unif = w
            else:
                break

    xc, yc = complex(x_var), complex(y_var)
    # Zoo homogeneous convention: x weights Pauli weight w, y weights n - w!
    a_val = sum(a_spec[w] * (xc**w) * (yc ** (n - w)) for w in range(n + 1))
    b_val = sum(b_spec[w] * (xc**w) * (yc ** (n - w)) for w in range(n + 1))
    s_val = sum(s_spec[w] * (xc**w) * (yc ** (n - w)) for w in range(n + 1))

    # Verify Quantum MacWilliams identity directly at (x_var, y_var):
    # With A_zoo(x, y) = sum_w A_w x^w y^{n-w} == A_SL(y, x), B_zoo(x, y) == (K / 2^n) * A_zoo(y - x, y + 3x)!
    a_mac_rhs = (k_dim / (2.0**n)) * sum(
        a_spec[w] * ((yc - xc) ** w) * ((yc + 3.0 * xc) ** (n - w)) for w in range(n + 1)
    )
    q_mac_ok = bool(abs(b_val - a_mac_rhs) <= 1e-8 * max(1.0, abs(b_val)))

    is_rains = resolved.get("enumerator_type") == "rains_shadow"
    target_val = s_val if is_rains else a_val

    return {
        "num_qubits": n,
        "num_logical_qubits": k_log,
        "code_subspace_dim": k_dim,
        "quantum_minimum_distance": int(q_dist),
        "t_uniformity": int(t_unif),
        "is_ame_state": bool(k_dim == 1 and t_unif == (n // 2)),
        "shor_laflamme_a": [float(round(v, 10)) for v in a_spec],
        "shor_laflamme_b": [float(round(v, 10)) for v in b_spec],
        "rains_shadow_s": [float(round(v, 10)) for v in s_spec],
        "shadow_inequalities_verified": bool(all(v >= -1e-9 for v in s_spec)),
        "shor_laflamme_b_ge_a_verified": bool(all(b_spec[w] >= a_spec[w] - 1e-9 for w in range(n + 1))),
        "quantum_macwilliams_verified": q_mac_ok,
        "shor_laflamme_a_value_real": float(complex(a_val).real),
        "shor_laflamme_a_value_imag": float(complex(a_val).imag),
        "shor_laflamme_b_value_real": float(complex(b_val).real),
        "shor_laflamme_b_value_imag": float(complex(b_val).imag),
        "rains_shadow_value_real": float(complex(s_val).real),
        "rains_shadow_value_imag": float(complex(s_val).imag),
        "enumerator_real": float(complex(target_val).real),
        "enumerator_imag": float(complex(target_val).imag),
        "enumerator_abs": float(abs(target_val)),
    }


def compute_exact_weight_enumerator_reference(
    params: WeightEnumeratorParams,
    hp: WeightEnumeratorHyperparams,
    *,
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_phase: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Compute exact target weight enumerator & spectrum reference values for diagnostics & validation."""
    resolved = resolve_weight_enumerator_specification(
        params.code,
        enumerator_type=params.enumerator_type,
        parity_matrix_a=params.parity_matrix_a,
        generator_matrix_g=params.generator_matrix_g,
        quadratic_matrix_b=params.quadratic_matrix_b,
        graph=params.graph,
        stabilizers=params.stabilizers,
        field_q=params.field_q,
        extension_k=params.extension_k,
        index_n=params.index_n,
    )
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]
    xc, yc = complex(params.x_var), complex(params.y_var)

    diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": float(extra_phase.real),
        "phase_factor_imag": float(extra_phase.imag),
        "x_var_real": float(xc.real),
        "x_var_imag": float(xc.imag),
        "y_var_real": float(yc.real),
        "y_var_imag": float(yc.imag),
    }

    if fam == "irreducible_cyclic":
        cyc = evaluate_irreducible_cyclic_gauss_sums_exact(
            resolved["field_q"], resolved["extension_k"], resolved["index_n"], x_var=xc, y_var=yc
        )
        s_ex = complex(cyc["enumerator_real"], cyc["enumerator_imag"])
        d_ord = int(cyc["character_order_d"])
        a_pow = int(params.gauss_character_power) % max(1, d_ord)
        if d_ord > 1 and a_pow == 0:
            a_pow = 1
        if d_ord > 1:
            g_dict = cyc["gauss_sums"][f"a={a_pow}"]
            g_c = complex(g_dict["real"], g_dict["imag"])
            q_meas = float((g_c.real if params.quadrature == "real" else g_c.imag) / max(rescaling_factor, 1e-30))
        else:
            q_meas = 1.0
        diag.update(
            {
                "exact_enumerator_real": float(s_ex.real),
                "exact_enumerator_imag": float(s_ex.imag),
                "exact_enumerator_abs": float(abs(s_ex)),
                "exact_minimum_distance": int(cyc["minimum_distance"]),
                "exact_measured_quadrature": q_meas,
                "character_order_d": d_ord,
                "field_q": int(cyc["field_q"]),
                "extension_k": int(cyc["extension_k"]),
                "index_n": int(cyc["index_n"]),
            }
        )
        return diag

    if fam.startswith("quantum"):
        if int(resolved["num_qubits"]) - int(resolved["num_logical_qubits"]) > 16:
            return diag
        q_ex = evaluate_quantum_weight_enumerators_exact(resolved, x_var=xc, y_var=yc)
        s_ex = complex(q_ex["enumerator_real"], q_ex["enumerator_imag"])
        # Expected <Z_0> on first SWAP/Bell wire: for SWAP wire 0, P(0) = sum_r (r/n)? No, on wire 0 specifically,
        # P(c_0 == 0) = (3 + sum_{P in X,Y,Z} Tr(P_0 rho)^2) / 4; keep exact spectra in diagnostics!
        diag.update(
            {
                "exact_enumerator_real": float(s_ex.real),
                "exact_enumerator_imag": float(s_ex.imag),
                "exact_enumerator_abs": float(abs(s_ex)),
                "exact_shor_laflamme_a": q_ex["shor_laflamme_a"],
                "exact_shor_laflamme_b": q_ex["shor_laflamme_b"],
                "exact_rains_shadow_s": q_ex["rains_shadow_s"],
                "exact_shor_laflamme_a_value_real": q_ex["shor_laflamme_a_value_real"],
                "exact_shor_laflamme_b_value_real": q_ex["shor_laflamme_b_value_real"],
                "exact_rains_shadow_value_real": q_ex["rains_shadow_value_real"],
                "exact_quantum_distance": int(q_ex["quantum_minimum_distance"]),
                "exact_t_uniformity": int(q_ex["t_uniformity"]),
                "code_subspace_dim": int(q_ex["code_subspace_dim"]),
                "num_code_qubits": int(q_ex["num_qubits"]),
            }
        )
        return diag

    n_c = int(resolved["code_length_n"])
    k_c = int(resolved["code_dimension_k"])
    if k_c > 16 and (n_c - k_c) > 16:
        return diag

    g_mat = resolved["generator_matrix_g"]
    b_mat = resolved.get("quadratic_matrix_b")
    if b_mat is not None and et != "dual_macwilliams":
        qwgt = evaluate_qwgt_enumerator_exact(
            resolved["effective_parity_matrix"], b_mat, x_var=xc, y_var=yc, generator_matrix_g=g_mat
        )
        s_ex = complex(qwgt["qwgt_real"], qwgt["qwgt_imag"])
        diag["exact_qwgt_sign"] = int(qwgt["qwgt_sign"])
        diag["knill_laflamme_promise_threshold"] = float(qwgt["knill_laflamme_promise_threshold"])
        diag["satisfies_knill_laflamme_promise"] = bool(qwgt["satisfies_knill_laflamme_promise"])
    else:
        cl = evaluate_classical_weight_enumerator_exact(g_mat, n_c, x_var=xc, y_var=yc)
        diag["exact_weight_spectrum"] = cl["weight_spectrum"]
        diag["exact_minimum_distance"] = int(cl["minimum_distance"])
        if et == "dual_macwilliams":
            dual_sp = macwilliams_dual_spectrum(cl["weight_spectrum"], k_c)
            diag["exact_dual_weight_spectrum"] = dual_sp
            s_ex = sum(dual_sp[w] * (xc**w) * (yc ** (n_c - w)) for w in range(n_c + 1))
        elif params.target_weight is not None and output_encoding == "probability_p0":
            tw = int(params.target_weight)
            s_ex = complex(float(cl["weight_spectrum"][tw]) if 0 <= tw <= n_c else 0.0, 0.0)
        else:
            s_ex = complex(cl["enumerator_real"], cl["enumerator_imag"])

    if output_encoding == "probability_p0":
        p0_ex = float(s_ex.real) / max(rescaling_factor, 1e-30)
        q_meas = float(2.0 * p0_ex - 1.0)
    elif output_encoding == "weight_spectrum_qpe":
        q_meas = 0.0
    else:
        raw_ov = s_ex / (extra_phase * max(rescaling_factor, 1e-30))
        q_meas = float(raw_ov.real if params.quadrature == "real" else raw_ov.imag)

    diag.update(
        {
            "exact_enumerator_real": float(s_ex.real),
            "exact_enumerator_imag": float(s_ex.imag),
            "exact_enumerator_abs": float(abs(s_ex)),
            "exact_qwgt_sign": 1 if s_ex.real >= 0.0 else -1,
            "exact_measured_quadrature": q_meas,
        }
    )
    return diag
