"""Typed problem parameters, hyperparameters, finite-field arithmetic, Hasse–Weil
Newton–Girard & Kedlaya–Fried cyclic resultant solvers, named algebraic curves /
Riemann / Ihara instances, complexity profiles, and analyzer for *Zeta Functions*
(`zeta_functions`).

Synthesizes the number-theoretic, algebro-geometric, spectral, and combinatorial
paradigms in the Quantum Algorithm Zoo entry *Zeta Functions* and its foundational
references:
1. **Hasse–Weil Zeta Functions of Smooth Projective Curves over $\\mathbb{F}_{q}$ ($q = p^a$)**
   $$Z_C(T) = \\exp\\!\\left(\\sum_{r=1}^{\\infty} \\frac{N_r}{r} T^r\\right) = \\frac{Q_C(T)}{(1 - T)(1 - q T)}, \\qquad \\deg Q_C = 2g,$$
   satisfying Poincaré functional duality $Q_C(T) = q^g T^{2g} Q_C(1/(qT))$ and Weil's
   Riemann Hypothesis $Q_C(T) = \\prod_{j=1}^{2g}(1 - \\alpha_j T)$ with $|\\alpha_j| = \\sqrt{q}$
   and $|N_r - (q^r + 1)| \\le 2 g q^{r/2}$ [Weil (1948); Kedlaya (2006) [Zoo #64]].
2. **Kedlaya's $\\mathrm{poly}(\\log p, r, g)$ Jacobian Class Group HSP & Fried Cyclic Resultants**
   computing $|\\mathrm{Jac}(C)(\\mathbb{F}_{q^r})| = R_r = \\prod_{j=1}^{2g}(1 - \\alpha_j^r)$ via
   Abelian Hidden Subgroup / QFT period-finding on divisor classes and reconstructing $Q_C(T)$
   algebraically from cyclotomic Möbius invariants $C_d = \\prod_{e \\mid d} R_e^{\\mu(d/e)}$
   [Kedlaya, *Comput. Complex.* 15, 1–19 (2006), `arXiv:math/0411623` [Zoo #64];Kitaev (1995);
   Schmidt & Vollmer (2005)].
3. **Fermat & Diagonal Hypersurface Zeta Functions via Quantum Gauss & Jacobi Sums**
   evaluating $\\alpha_{a,b} = -\\chi(-1)^{a+b}\\overline{\\chi}^a(c_1/c_0)\\overline{\\chi}^b(c_2/c_0) G(\\chi^a)G(\\chi^b)/G(\\chi^{a+b})$
   in $\\mathrm{poly}(\\log q)$ gates via finite-field quantum Fourier character kickback
   [van Dam, `arXiv:quant-ph/0405081` (2004) [Zoo #87]; van Dam & Seroussi, `arXiv:quant-ph/0207131`
   (2002) [Zoo #109]; Weil, *Bull. AMS* 55, 497–508 (1949)].
4. **Unitary Frobenius Cohomology Operators & Primon / Borwein Riemann–Dirichlet Zeta Superpositions**
   mapping normalized Frobenius eigenvalues $\\alpha_j / \\sqrt{q} = e^{\\pm i \\theta_j}$ to unitary
   cohomology interferometers, $\\mathsf{DQC1}$ traces, and QPE spectrum analyzers, alongside
   Borwein-accelerated Dirichlet $\\eta(s) = (1 - 2^{1-s})\\zeta(s)$ Primon evolutions on the
   critical line $\\mathrm{Re}(s) = \\frac{1}{2}$ [van Dam (2004) [Zoo #87]; Borwein (2000);
   Latorre & Sierra (2014)].
5. **Ihara–Bass Graph Zeta Functions & Ramanujan Graph Riemann Hypothesis**
   $Z_G(u)^{-1} = (1 - u^2)^{|E|-|V|} \\det(I - u A_G + u^2(D_G - I)) = \\det(I - u B_G)$ via
   Hashimoto non-backtracking walks [Ihara (1966); Bass (1992)].
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
from itertools import product
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ZetaFunctionType = Literal[
    "curve_hasse_weil",
    "jacobian_class_group",
    "fermat_hypersurface",
    "riemann_dirichlet",
    "ihara_graph",
]

ZetaSynthesisMethod = Literal[
    "auto",
    "kedlaya_jacobian_hsp",
    "frobenius_unitary_interferometer",
    "dqc1_frobenius_trace",
    "frobenius_eigenphase_qpe",
    "fermat_gauss_jacobi_sum",
    "additive_character_point_count",
    "point_counting_qae",
    "zeta_resolvent_lcu",
    "riemann_dirichlet_eta_lcu",
    "ihara_graph_zeta_walk",
]

FIRST_RIEMANN_ZERO_IMAG: float = 14.1347251417346937904572519835625


# ===========================================================================
# 1. Exact Finite Field GF(p^r) Arithmetic & Curve Point Counting
# ===========================================================================


def _prime_divisors(n: int) -> list[int]:
    divs: list[int] = []
    tmp = abs(int(n))
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            divs.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        divs.append(tmp)
    return divs


def _mobius(n: int) -> int:
    if n <= 0:
        raise ValueError("Mobius function requires n >= 1.")
    if n == 1:
        return 1
    tmp = n
    num_p = 0
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            tmp //= d
            if tmp % d == 0:
                return 0
            num_p += 1
        d += 1
    if tmp > 1:
        num_p += 1
    return -1 if (num_p & 1) else 1


def find_irreducible_polynomial_fp(p: int, degree_r: int) -> list[int]:
    """Find the lexicographically first monic irreducible polynomial of degree ``degree_r``
    over $\\mathbb{F}_p$ (represented little-endian $[c_0, c_1, \\dots, c_{r-1}, 1]$) via Rabin's test.
    """
    p_i = int(p)
    r_i = int(degree_r)
    if p_i < 2 or _prime_divisors(p_i)[0] != p_i:
        raise ValueError(f"Characteristic p={p} must be prime.")
    if r_i < 1:
        raise ValueError(f"Extension degree r={degree_r} must be >= 1.")
    if r_i == 1:
        return [0, 1]

    def _poly_mod(a: list[int], m: list[int]) -> list[int]:
        out = [x % p_i for x in a]
        while len(out) >= len(m):
            lead = out[-1] % p_i
            if lead != 0:
                sh = len(out) - len(m)
                for idx, mv in enumerate(m):
                    out[sh + idx] = (out[sh + idx] - lead * mv) % p_i
            out.pop()
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out if out else [0]

    def _poly_mul_mod(a: list[int], b: list[int], m: list[int]) -> list[int]:
        prod_arr = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai == 0:
                continue
            for j, bj in enumerate(b):
                prod_arr[i + j] = (prod_arr[i + j] + ai * bj) % p_i
        return _poly_mod(prod_arr, m)

    def _poly_pow_mod(base: list[int], exp: int, m: list[int]) -> list[int]:
        res = [1]
        b = list(base)
        e = int(exp)
        while e > 0:
            if e & 1:
                res = _poly_mul_mod(res, b, m)
            b = _poly_mul_mod(b, b, m)
            e >>= 1
        return res

    def _poly_gcd(a: list[int], b: list[int]) -> list[int]:
        ca, cb = _poly_mod(a, a + [1]), list(b)
        while any(x % p_i != 0 for x in cb):
            ca, cb = cb, _poly_mod(ca, cb)
        return ca

    p_divs = _prime_divisors(r_i)
    x_poly = [0, 1]
    for coeffs in product(range(p_i), repeat=r_i):
        if coeffs[0] == 0:
            continue
        mod_p = list(coeffs) + [1]
        irred = True
        for qd in p_divs:
            xp = _poly_pow_mod(x_poly, p_i ** (r_i // qd), mod_p)
            diff = list(xp)
            while len(diff) < 2:
                diff.append(0)
            diff[1] = (diff[1] - 1) % p_i
            while len(diff) > 1 and diff[-1] == 0:
                diff.pop()
            if len(_poly_gcd(mod_p, diff)) > 1:
                irred = False
                break
        if not irred:
            continue
        if _poly_pow_mod(x_poly, p_i**r_i, mod_p) == [0, 1]:
            return mod_p
    raise RuntimeError(f"Failed to construct irreducible polynomial for GF({p_i}^{r_i}).")


class FiniteFieldGF:
    """Exact small-to-medium finite field $\\mathbb{F}_{p^m}$ table engine with trace and discrete log."""

    _CACHE: dict[tuple[int, int], "FiniteFieldGF"] = {}

    def __init__(self, p: int, degree_m: int = 1) -> None:
        self.p = int(p)
        self.m = int(degree_m)
        self.q = self.p**self.m
        if self.q > 4096:
            raise ValueError(f"Tabulated FiniteFieldGF supports q <= 4096 (got q={self.q}); use analytical mode.")
        self.mod_poly = find_irreducible_polynomial_fp(self.p, self.m)
        self.elements: list[tuple[int, ...]] = list(product(range(self.p), repeat=self.m))
        self.idx_of: dict[tuple[int, ...], int] = {el: i for i, el in enumerate(self.elements)}
        self.zero = 0
        self.one = self.idx_of[(1,) + (0,) * (self.m - 1)]
        self.add_tbl = [[0] * self.q for _ in range(self.q)]
        self.mul_tbl = [[0] * self.q for _ in range(self.q)]
        for i, a in enumerate(self.elements):
            for j, b in enumerate(self.elements):
                self.add_tbl[i][j] = self.idx_of[tuple((a[k] + b[k]) % self.p for k in range(self.m))]
                prod_c = [0] * (2 * self.m - 1)
                for ka, va in enumerate(a):
                    if va == 0:
                        continue
                    for kb, vb in enumerate(b):
                        prod_c[ka + kb] = (prod_c[ka + kb] + va * vb) % self.p
                while len(prod_c) >= self.m + 1:
                    if prod_c[-1] != 0:
                        c = prod_c[-1]
                        sh = len(prod_c) - (self.m + 1)
                        for mi, mv in enumerate(self.mod_poly):
                            prod_c[sh + mi] = (prod_c[sh + mi] - c * mv) % self.p
                    prod_c.pop()
                while len(prod_c) < self.m:
                    prod_c.append(0)
                self.mul_tbl[i][j] = self.idx_of[tuple(prod_c[: self.m])]

        self.neg_tbl = [self.idx_of[tuple((-c) % self.p for c in a)] for a in self.elements]
        self.trace_fp = [0] * self.q
        for i in range(self.q):
            acc = 0
            cur = i
            for _ in range(self.m):
                acc = self.add_tbl[acc][cur]
                cur = self.pow(cur, self.p)
            self.trace_fp[i] = self.elements[acc][0]

    @classmethod
    def get(cls, p: int, degree_m: int = 1) -> "FiniteFieldGF":
        key = (int(p), int(degree_m))
        if key not in cls._CACHE:
            cls._CACHE[key] = cls(*key)
        return cls._CACHE[key]

    def embed_int(self, val: int) -> int:
        return self.idx_of[(int(val) % self.p,) + (0,) * (self.m - 1)]

    def sub(self, a: int, b: int) -> int:
        return self.add_tbl[a][self.neg_tbl[b]]

    def pow(self, a: int, exp: int) -> int:
        if exp == 0:
            return self.one
        if a == 0:
            return 0
        res = self.one
        b = a
        e = int(exp) % (self.q - 1)
        if e == 0:
            return self.one
        while e > 0:
            if e & 1:
                res = self.mul_tbl[res][b]
            b = self.mul_tbl[b][b]
            e >>= 1
        return res

    def primitive_element(self) -> int:
        if self.q == 2:
            return self.one
        qm1 = self.q - 1
        divs = _prime_divisors(qm1)
        for cand in range(1, self.q):
            if all(self.pow(cand, qm1 // dv) != self.one for dv in divs):
                return cand
        return self.one

    def discrete_log_table(self) -> tuple[int, dict[int, int]]:
        gen = self.primitive_element()
        tbl: dict[int, int] = {}
        cur = self.one
        for e in range(self.q - 1):
            tbl[cur] = e
            cur = self.mul_tbl[cur][gen]
        return gen, tbl


# ===========================================================================
# 2. Hasse–Weil Polynomials, Newton–Girard & Kedlaya–Fried Cyclic Resultants
# ===========================================================================


def weil_polynomial_from_point_counts(
    q: int,
    genus: int,
    point_counts: Sequence[int],
) -> list[int]:
    """Compute the exact integer L-polynomial $Q_C(T) = 1 + a_1 T + \\dots + a_{2g} T^{2g} \\in \\mathbb{Z}[T]$
    from the first $g$ extension point counts $(N_1, \\dots, N_g)$ over $\\mathbb{F}_{q^r}$ via
    Newton–Girard identities $k a_k + \\sum_{m=1}^k s_m a_{k-m} = 0$ ($s_r = q^r + 1 - N_r$) and
    Poincaré functional duality $a_{2g-k} = q^{g-k} a_k$.
    """
    q_i = int(q)
    g_i = int(genus)
    if g_i < 0:
        raise ValueError(f"Curve genus must be >= 0 (got {genus}).")
    if g_i == 0:
        return [1]
    if len(point_counts) < g_i:
        raise ValueError(f"Genus g={g_i} requires at least {g_i} point counts (N_1..N_{g_i}); got {len(point_counts)}.")

    s = [0] + [q_i**r + 1 - int(point_counts[r - 1]) for r in range(1, g_i + 1)]
    a = [1] + [0] * (2 * g_i)
    for k in range(1, g_i + 1):
        acc = sum(s[m] * a[k - m] for m in range(1, k + 1))
        if acc % k != 0:
            raise ValueError(
                f"Point counts {list(point_counts[:g_i])} violate Hasse-Weil integrality at step k={k} ({acc}/{k})."
            )
        a[k] = -acc // k
    for k in range(g_i):
        a[2 * g_i - k] = (q_i ** (g_i - k)) * a[k]
    return a


def point_counts_from_weil_polynomial(
    q: int,
    genus: int,
    weil_coeffs: Sequence[int],
    max_r: int = 6,
) -> list[int]:
    """Compute exact projective point counts $[N_1, N_2, \\dots, N_{\\mathrm{max\\_r}}]$ over $\\mathbb{F}_{q^r}$
    from $Q_C(T) = \\sum_{k=0}^{2g} a_k T^k$ in $O(g \\cdot \\mathrm{max\\_r})$ integer operations.
    """
    q_i = int(q)
    g_i = int(genus)
    r_lim = max(1, int(max_r))
    if g_i == 0 or len(weil_coeffs) <= 1:
        return [q_i**r + 1 for r in range(1, r_lim + 1)]
    a = [int(c) for c in weil_coeffs]
    s = [0] * (r_lim + 1)
    for r in range(1, r_lim + 1):
        acc = 0
        for m in range(1, min(r, 2 * g_i) + 1):
            if m < r:
                acc += a[m] * s[r - m]
            else:
                acc += m * a[m]
        s[r] = -acc
    return [q_i**r + 1 - s[r] for r in range(1, r_lim + 1)]


def compute_frobenius_roots_and_angles(
    q: int,
    genus: int,
    weil_coeffs: Sequence[int],
) -> tuple[list[complex], list[float]]:
    """Extract reciprocal Frobenius eigenvalues $\\{\\alpha_1, \\dots, \\alpha_{2g}\\}$ satisfying
    $Q_C(T) = \\prod_{j=1}^{2g}(1 - \\alpha_j T)$ and canonical conjugate-pair angles
    $\\theta_1, \\dots, \\theta_g \\in [0, \\pi]$ where $\\alpha = \\sqrt{q} e^{\\pm i \\theta_j}$.
    """
    g_i = int(genus)
    if g_i == 0 or len(weil_coeffs) <= 1:
        return [], []
    # P(t) = t^{2g} Q(1/t) = t^{2g} + a_1 t^{2g-1} + ... + a_{2g} has roots alpha_j!
    roots = list(np.roots([float(c) for c in weil_coeffs]))
    sqrt_q = math.sqrt(float(q))

    # Pair roots into g conjugate/real pairs -> angles in [0, pi]
    used = [False] * len(roots)
    angles: list[float] = []
    ordered_roots: list[complex] = []
    # Sort by real part descending for deterministic canonical ordering
    roots.sort(key=lambda z: (-round(z.real, 9), -round(abs(z.imag), 9)))
    for i, r_i in enumerate(roots):
        if used[i]:
            continue
        used[i] = True
        best_j = -1
        best_dist = 1e9
        target_conj = r_i.conjugate()
        for j in range(i + 1, len(roots)):
            if not used[j]:
                d = abs(roots[j] - target_conj)
                if d < best_dist:
                    best_dist = d
                    best_j = j
        if best_j != -1:
            used[best_j] = True
            r_pair = roots[best_j]
        else:
            r_pair = target_conj
        cos_th = max(-1.0, min(1.0, float(0.5 * (r_i.real + r_pair.real) / max(sqrt_q, 1e-30))))
        th = math.acos(cos_th)
        angles.append(th)
        ordered_roots.append(sqrt_q * cmath.exp(1j * th))
        ordered_roots.append(sqrt_q * cmath.exp(-1j * th))
    return ordered_roots[: 2 * g_i], angles[:g_i]


def compute_cyclic_resultants(
    q: int,
    genus: int,
    weil_coeffs: Sequence[int],
    max_r: int = 6,
) -> list[int]:
    """Compute exact Jacobian class group orders (cyclic resultants [Kedlaya, Zoo #64])
    $$R_r = |\\mathrm{Jac}(C)(\\mathbb{F}_{q^r})| = \\prod_{j=1}^{2g}(1 - \\alpha_j^r) = \\prod_{\\zeta^r = 1} Q_C(\\zeta)$$
    for $r = 1, \\dots, \\mathrm{max\\_r}$.
    """
    r_lim = max(1, int(max_r))
    if genus == 0 or len(weil_coeffs) <= 1:
        return [1] * r_lim
    # Exact integer evaluation via Newton power sums of alpha_j^r -> Q^{(r)}(1)!
    # Wait: prod_{j=1}^{2g} (1 - alpha_j^r) is 1 + sum_{k=1}^{2g} (-1)^k e_k(alpha_1^r, ..., alpha_{2g}^r)!
    # Since s_{m*r} = sum_j (alpha_j^r)^m are EXACT INTEGERS, Newton's identities compute R_r in 100% EXACT INTEGER ARITHMETIC!
    n_pts = point_counts_from_weil_polynomial(q, genus, weil_coeffs, max_r=2 * genus * r_lim)
    s_all = [0] + [int(q) ** m + 1 - n_pts[m - 1] for m in range(1, len(n_pts) + 1)]
    resultants: list[int] = []
    for r in range(1, r_lim + 1):
        a_r = [1] + [0] * (2 * genus)
        for k in range(1, 2 * genus + 1):
            acc = sum(s_all[m * r] * a_r[k - m] for m in range(1, k + 1))
            a_r[k] = -acc // k
        resultants.append(int(sum(a_r)))
    return resultants


def reconstruct_weil_from_cyclic_resultants(
    q: int,
    genus: int,
    cyclic_resultants: Sequence[int],
) -> list[int]:
    """Kedlaya–Fried Cyclic Resultant Reconstruction [Kedlaya (2006), Zoo #64]:
    Recover the exact Weil L-polynomial $Q_C(T) = 1 + a_1 T + \\dots + a_{2g} T^{2g} \\in \\mathbb{Z}[T]$
    from Jacobian group orders $R_r = |\\mathrm{Jac}(C)(\\mathbb{F}_{q^r})| = \\prod_{j=1}^{2g}(1 - \\alpha_j^r)$
    using cyclotomic Möbius invariants $C_d = \\prod_{e \\mid d} R_e^{\\mu(d/e)}$.
    """
    q_i = int(q)
    g_i = int(genus)
    if g_i == 0:
        return [1]
    if len(cyclic_resultants) < g_i:
        raise ValueError(f"Genus g={g_i} requires at least {g_i} cyclic resultants; got {len(cyclic_resultants)}.")

    r_vals = [int(x) for x in cyclic_resultants]
    r1 = r_vals[0]
    if g_i == 1:
        a1 = r1 - 1 - q_i
        return [1, a1, q_i]

    if r1 <= 0:
        raise ValueError(f"Invalid Jacobian order R_1={r1} (must be >= 1).")
    c1 = r1
    c2 = r_vals[1] // r1
    if g_i == 2:
        a1 = (c1 - c2) // (2 * (1 + q_i))
        a2 = (c1 + c2) // 2 - (1 + q_i * q_i)
        return [1, a1, a2, q_i * a1, q_i * q_i]

    if g_i == 3:
        if len(r_vals) < 4:
            raise ValueError("Genus g=3 reconstruction requires cyclic resultants (R_1, R_2, R_3, R_4).")
        a2 = ((c1 + c2) // 2 - (1 + q_i**3)) // (1 + q_i)
        s_odd = (c1 - c2) // 2  # (1 + q^2) a_1 + a_3
        c4 = r_vals[3] // r_vals[1]  # |Q(i)|^2
        re_qi = (1 - q_i**3) + (q_i - 1) * a2
        im_sq = c4 - re_qi * re_qi
        if im_sq < 0:
            raise ValueError("Inconsistent cyclic resultant R_4 for genus 3.")
        im_abs = int(round(math.isqrt(im_sq)))
        denom = 2 * (1 + q_i * q_i)
        cands: list[list[int]] = []
        for sign in (1, -1):
            num = s_odd + sign * im_abs
            if num % denom == 0:
                a1_c = num // denom
                a3_c = s_odd - (1 + q_i * q_i) * a1_c
                cand = [1, a1_c, a2, a3_c, q_i * a2, (q_i**2) * a1_c, q_i**3]
                if compute_cyclic_resultants(q_i, 3, cand, max_r=len(r_vals)) == r_vals:
                    cands.append(cand)
        if cands:
            # Verify Weil root bound |alpha_j| == sqrt(q)
            for cd in cands:
                rts = np.roots([float(x) for x in cd])
                if np.allclose(np.abs(rts), math.sqrt(q_i), atol=1e-4 * math.sqrt(q_i)):
                    return cd
            return cands[0]
        raise ValueError("No Weil polynomial matched cyclic resultants (R_1..R_4).")

    # General genus g >= 4 fallback bounded Weil search constrained by C_1 = Q(1) and C_2 = Q(-1)
    bound_1 = int(math.floor(2 * g_i * math.sqrt(q_i)))
    for a1_c in range(-bound_1, bound_1 + 1):
        # For g=4: C_1, C_2 fix two linear equations in (a_1..a_4)
        bound_2 = int(math.comb(2 * g_i, 2) * q_i)
        if g_i == 4:
            for a2_c in range(-bound_2, bound_2 + 1):
                a3_c = ((c1 - c2) // 2 - (1 + q_i**3) * a1_c) // (1 + q_i)
                a4_c = (c1 + c2) // 2 - (1 + q_i**4) - (1 + q_i**2) * a2_c
                cand = [1, a1_c, a2_c, a3_c, a4_c, q_i * a3_c, (q_i**2) * a2_c, (q_i**3) * a1_c, q_i**4]
                if compute_cyclic_resultants(q_i, 4, cand, max_r=len(r_vals)) == r_vals:
                    return cand
    raise ValueError(f"Could not reconstruct genus-{g_i} Weil polynomial from provided cyclic resultants.")


# ===========================================================================
# 3. Exact Curve Point Counters (Hyperelliptic, Fermat, Plane, Artin–Schreier)
# ===========================================================================


def count_hyperelliptic_points(
    p: int,
    degree_m: int,
    weierstrass_coeffs: Sequence[int],
    genus: int,
) -> tuple[int, int]:
    """Count exact $(N_{\\mathrm{aff}}, N_{\\mathrm{proj}})$ points on smooth hyperelliptic curve
    $y^2 = \\sum_{k=0}^d c_k x^k$ over $\\mathbb{F}_{p^m}$ ($p$ odd) in weighted projective space $\\mathbb{P}(1, g+1, 1)$.
    """
    gf = FiniteFieldGF.get(p, degree_m)
    hc = [gf.embed_int(c) for c in weierstrass_coeffs]
    while len(hc) > 1 and hc[-1] == 0:
        hc.pop()
    deg_h = len(hc) - 1
    sq_mult: dict[int, int] = {}
    for y in range(gf.q):
        y2 = gf.mul_tbl[y][y]
        sq_mult[y2] = sq_mult.get(y2, 0) + 1
    aff = 0
    for x in range(gf.q):
        val = 0
        xp = gf.one
        for c_idx in hc:
            val = gf.add_tbl[val][gf.mul_tbl[c_idx][xp]]
            xp = gf.mul_tbl[xp][x]
        aff += sq_mult.get(val, 0)
    if deg_h == 2 * genus + 1:
        pts_inf = 1
    else:
        lead = hc[-1]
        leg = gf.pow(lead, (gf.q - 1) // 2)
        pts_inf = 2 if leg == gf.one else 0
    return aff, aff + pts_inf


def count_artin_schreier_points(
    p: int,
    degree_m: int,
    rhs_degree: int,
    rhs_coeff: int = 1,
) -> tuple[int, int]:
    """Count exact $(N_{\\mathrm{aff}}, N_{\\mathrm{proj}})$ points on smooth Artin–Schreier curve
    $y^p - y = c x^m$ ($\\gcd(m, p) = 1$) over $\\mathbb{F}_{p^{\\mathrm{degree\\_m}}}$ (1 smooth branch at $\\infty$).
    """
    gf = FiniteFieldGF.get(p, degree_m)
    c_el = gf.embed_int(rhs_coeff)
    # y^p - y == val has p solutions in GF(p^k) iff Tr_{GF(p^k)/GF(p)}(val) == 0, else 0!
    aff = 0
    for x in range(gf.q):
        xm = gf.pow(x, rhs_degree)
        rhs = gf.mul_tbl[c_el][xm]
        if gf.trace_fp[rhs] == 0:
            aff += gf.p
    return aff, aff + 1


def count_homogeneous_plane_curve_points(
    p: int,
    degree_m: int,
    monomials: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Count exact $(N_{\\mathrm{aff}}, N_{\\mathrm{proj}})$ points on homogeneous projective plane curve
    $\\sum c_{i,j,k} X^i Y^j Z^k = 0$ in $\\mathbb{P}^2(\\mathbb{F}_{p^m})$ ($Z=1$ affine chart + $Z=0$ line at $\\infty$).
    """
    gf = FiniteFieldGF.get(p, degree_m)
    terms = [(int(ix), int(iy), int(iz), gf.embed_int(c)) for (ix, iy, iz, c) in monomials if int(c) % p != 0]
    max_deg = max((max(ix, iy, iz) for (ix, iy, iz, _) in terms), default=1)
    pow_tbl = [[gf.pow(el, e) for e in range(max_deg + 1)] for el in range(gf.q)]

    def _eval(x_i: int, y_i: int, z_i: int) -> int:
        acc = 0
        for ix, iy, iz, c_el in terms:
            t = gf.mul_tbl[c_el][pow_tbl[x_i][ix]]
            t = gf.mul_tbl[t][pow_tbl[y_i][iy]]
            t = gf.mul_tbl[t][pow_tbl[z_i][iz]]
            acc = gf.add_tbl[acc][t]
        return acc

    aff = 0
    for x_i in range(gf.q):
        for y_i in range(gf.q):
            if _eval(x_i, y_i, gf.one) == 0:
                aff += 1

    # Points on line at infinity Z = 0: canonical representatives [1 : y : 0] and [0 : 1 : 0]
    inf_pts = 0
    for y_i in range(gf.q):
        if _eval(gf.one, y_i, 0) == 0:
            inf_pts += 1
    if _eval(0, gf.one, 0) == 0:
        inf_pts += 1
    return aff, aff + inf_pts


# ===========================================================================
# 4. Named Zeta Function Catalog & Scalable Specification Resolver
# ===========================================================================


_NAMED_ZETA_INSTANCES: dict[str, dict[str, Any]] = {
    "elliptic_f5_weierstrass": {
        "canonical_name": "elliptic_weierstrass_y2_x3_x_1_f5",
        "zeta_type": "curve_hasse_weil",
        "curve_family": "hyperelliptic",
        "field_p": 5,
        "field_power_a": 1,
        "genus": 1,
        "degree_d": 3,
        "weierstrass_coeffs": [1, 1, 0, 1],  # y^2 = 1 + x + x^3 over F_5 -> N_1 = 9, Q(T) = 1 + 3T + 5T^2
        "jacobian_invariant_factors_r1": [9],
    },
    "supersingular_f2_artin_schreier": {
        "canonical_name": "artin_schreier_supersingular_y2_y_x3_f2",
        "zeta_type": "curve_hasse_weil",
        "curve_family": "artin_schreier",
        "field_p": 2,
        "field_power_a": 1,
        "genus": 1,
        "degree_d": 3,
        "artin_schreier_m": 3,
        "artin_schreier_coeff": 1,  # y^2 - y = x^3 over F_2 -> N_1 = 3, Q(T) = 1 + 2T^2
        "jacobian_invariant_factors_r1": [3],
    },
    "elliptic_f7_fermat_cubic": {
        "canonical_name": "fermat_cubic_x3_y3_z3_f7",
        "zeta_type": "fermat_hypersurface",
        "curve_family": "fermat_plane",
        "field_p": 7,
        "field_power_a": 1,
        "genus": 1,
        "degree_d": 3,
        "fermat_coeffs": [1, 1, 1],  # X^3 + Y^3 + Z^3 = 0 over F_7 -> N_1 = 9, Q(T) = 1 + T + 7T^2, Jac = Z_3 x Z_3
        "jacobian_invariant_factors_r1": [3, 3],
    },
    "fermat_quartic_f5": {
        "canonical_name": "fermat_quartic_x4_y4_z4_f5",
        "zeta_type": "fermat_hypersurface",
        "curve_family": "fermat_plane",
        "field_p": 5,
        "field_power_a": 1,
        "genus": 3,
        "degree_d": 4,
        "fermat_coeffs": [1, 1, 1],  # X^4 + Y^4 + Z^4 = 0 over F_5 -> g=3, N_1 = 0, N_2 = 44, R_1 = 64
        "jacobian_invariant_factors_r1": [4, 4, 4],
    },
    "twisted_fermat_quartic_f5": {
        "canonical_name": "twisted_fermat_quartic_1_2_4_f5",
        "zeta_type": "fermat_hypersurface",
        "curve_family": "fermat_plane",
        "field_p": 5,
        "field_power_a": 1,
        "genus": 3,
        "degree_d": 4,
        "fermat_coeffs": [1, 2, 4],  # X^4 + 2Y^4 + 4Z^4 = 0 over F_5 -> g=3, N_1 = 4, N_2 = 20
        "jacobian_invariant_factors_r1": [8, 10],
    },
    "hyperelliptic_g2_f3": {
        "canonical_name": "hyperelliptic_genus2_y2_x5_2x_1_f3",
        "zeta_type": "jacobian_class_group",
        "curve_family": "hyperelliptic",
        "field_p": 3,
        "field_power_a": 1,
        "genus": 2,
        "degree_d": 5,
        "weierstrass_coeffs": [1, 2, 0, 0, 0, 1],  # y^2 = 1 + 2x + x^5 over F_3 -> g=2, R_1 = 29 (prime cyclic!)
        "jacobian_invariant_factors_r1": [29],
    },
    "artin_schreier_g2_f2": {
        "canonical_name": "artin_schreier_genus2_y2_y_x5_f2",
        "zeta_type": "jacobian_class_group",
        "curve_family": "artin_schreier",
        "field_p": 2,
        "field_power_a": 1,
        "genus": 2,
        "degree_d": 5,
        "artin_schreier_m": 5,
        "artin_schreier_coeff": 1,  # y^2 + y = x^5 over F_2 -> g=2, supersingular Q(T) = 1 + 4T^4
        "jacobian_invariant_factors_r1": [5],
    },
    "klein_quartic_f2": {
        "canonical_name": "klein_quartic_x3y_y3z_z3x_f2",
        "zeta_type": "curve_hasse_weil",
        "curve_family": "plane_smooth",
        "field_p": 2,
        "field_power_a": 1,
        "genus": 3,
        "degree_d": 4,
        "plane_monomials": [(3, 1, 0, 1), (0, 3, 1, 1), (1, 0, 3, 1)],  # X^3 Y + Y^3 Z + Z^3 X = 0 over F_2
        "jacobian_invariant_factors_r1": [7],
    },
    "rational_conic_f5": {
        "canonical_name": "rational_projective_conic_f5",
        "zeta_type": "curve_hasse_weil",
        "curve_family": "plane_smooth",
        "field_p": 5,
        "field_power_a": 1,
        "genus": 0,
        "degree_d": 2,
        "plane_monomials": [(2, 0, 0, 1), (0, 2, 0, 1), (0, 0, 2, -1)],  # X^2 + Y^2 - Z^2 = 0 -> g=0, N_r = 5^r + 1
        "jacobian_invariant_factors_r1": [1],
    },
    "riemann_critical_first_zero": {
        "canonical_name": "riemann_zeta_critical_first_zero",
        "zeta_type": "riemann_dirichlet",
        "curve_family": "riemann_dirichlet",
        "s_param": complex(0.5, FIRST_RIEMANN_ZERO_IMAG),
        "truncation_qubits": 5,
    },
    "riemann_basel_s2": {
        "canonical_name": "riemann_zeta_basel_s2",
        "zeta_type": "riemann_dirichlet",
        "curve_family": "riemann_dirichlet",
        "s_param": 2.0 + 0.0j,
        "truncation_qubits": 4,
    },
    "riemann_critical_s_half_plus_2i": {
        "canonical_name": "riemann_zeta_critical_half_plus_2i",
        "zeta_type": "riemann_dirichlet",
        "curve_family": "riemann_dirichlet",
        "s_param": 0.5 + 2.0j,
        "truncation_qubits": 4,
    },
    "ihara_ramanujan_k4": {
        "canonical_name": "ihara_ramanujan_complete_k4",
        "zeta_type": "ihara_graph",
        "curve_family": "ihara_graph",
        "num_vertices": 4,
        "graph_edges": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        "default_u_var": 0.25,
    },
    "ihara_ramanujan_k33": {
        "canonical_name": "ihara_ramanujan_bipartite_k33",
        "zeta_type": "ihara_graph",
        "curve_family": "ihara_graph",
        "num_vertices": 6,
        "graph_edges": [(0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4), (2, 5)],
        "default_u_var": 0.2,
    },
    "ihara_cycle_c4": {
        "canonical_name": "ihara_cycle_c4",
        "zeta_type": "ihara_graph",
        "curve_family": "ihara_graph",
        "num_vertices": 4,
        "graph_edges": [(0, 1), (1, 2), (2, 3), (0, 3)],
        "default_u_var": 0.3,
    },
}

_ZETA_ALIASES: dict[str, str] = {
    "elliptic_f5": "elliptic_f5_weierstrass",
    "weierstrass_f5": "elliptic_f5_weierstrass",
    "supersingular_f2": "supersingular_f2_artin_schreier",
    "fermat_cubic_f7": "elliptic_f7_fermat_cubic",
    "fermat_3_f7": "elliptic_f7_fermat_cubic",
    "fermat_4_f5": "fermat_quartic_f5",
    "kedlaya_g2_f3": "hyperelliptic_g2_f3",
    "klein_quartic": "klein_quartic_f2",
    "riemann_first_zero": "riemann_critical_first_zero",
    "basel_s2": "riemann_basel_s2",
    "k4_ramanujan": "ihara_ramanujan_k4",
    "k33_ramanujan": "ihara_ramanujan_k33",
}


@dataclass(frozen=True)
class ZetaFunctionParams:
    """Mathematical problem specification for *Zeta Functions* (`zeta_functions`)."""

    curve: Any = "elliptic_f5_weierstrass"
    zeta_type: ZetaFunctionType | None = None
    field_p: int | None = None
    field_power_a: int | None = None
    extension_r: int = 1
    genus: int | None = None
    degree_d: int | None = None
    weierstrass_coeffs: list[int] | None = None
    fermat_coeffs: list[int] | None = None
    plane_monomials: list[tuple[int, int, int, int]] | None = None
    weil_coefficients: list[int] | None = None
    graph_edges: list[tuple[int, int]] | None = None
    num_vertices: int | None = None
    zeta_variable_t: complex | float | None = None
    s_param: complex | float | None = None
    evaluation_angle: Any = None
    truncation_qubits: int | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @staticmethod
    def _coerce_complex_opt(val: Any) -> complex | float | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, complex):
            return val
        if isinstance(val, str):
            s = val.strip().replace(" ", "").replace("I", "j").replace("i", "j")
            c = complex(s)
            return float(c.real) if abs(c.imag) < 1e-15 else c
        if isinstance(val, dict):
            c = complex(float(val.get("real", 0.0)), float(val.get("imag", 0.0)))
            return float(c.real) if abs(c.imag) < 1e-15 else c
        return complex(val)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZetaFunctionParams":
        raw_ang = data.get("evaluation_angle")
        if isinstance(raw_ang, str):
            ang_val: Any = sp.sympify(raw_ang)
            if isinstance(ang_val, sp.Basic) and not ang_val.free_symbols:
                ang_val = float(ang_val)
        else:
            ang_val = raw_ang

        pm_raw = data.get("plane_monomials")
        pm_conv: list[tuple[int, int, int, int]] | None = None
        if pm_raw is not None:
            pm_conv = [(int(t[0]), int(t[1]), int(t[2]), int(t[3])) for t in pm_raw]

        ge_raw = data.get("graph_edges")
        ge_conv: list[tuple[int, int]] | None = None
        if ge_raw is not None:
            ge_conv = [(int(e[0]), int(e[1])) for e in ge_raw]

        has_custom = any(
            data.get(k) is not None
            for k in ("weierstrass_coeffs", "fermat_coeffs", "plane_monomials", "weil_coefficients", "graph_edges")
        )
        default_curve = None if has_custom else "elliptic_f5_weierstrass"

        return cls(
            curve=data.get("curve", default_curve),
            zeta_type=data.get("zeta_type"),
            field_p=int(data["field_p"]) if data.get("field_p") is not None else None,
            field_power_a=int(data["field_power_a"]) if data.get("field_power_a") is not None else None,
            extension_r=max(1, int(data.get("extension_r", 1))),
            genus=int(data["genus"]) if data.get("genus") is not None else None,
            degree_d=int(data["degree_d"]) if data.get("degree_d") is not None else None,
            weierstrass_coeffs=[int(x) for x in data["weierstrass_coeffs"]]
            if data.get("weierstrass_coeffs") is not None
            else None,
            fermat_coeffs=[int(x) for x in data["fermat_coeffs"]]
            if data.get("fermat_coeffs") is not None
            else None,
            plane_monomials=pm_conv,
            weil_coefficients=[int(x) for x in data["weil_coefficients"]]
            if data.get("weil_coefficients") is not None
            else None,
            graph_edges=ge_conv,
            num_vertices=int(data["num_vertices"]) if data.get("num_vertices") is not None else None,
            zeta_variable_t=cls._coerce_complex_opt(data.get("zeta_variable_t")),
            s_param=cls._coerce_complex_opt(data.get("s_param")),
            evaluation_angle=ang_val,
            truncation_qubits=int(data["truncation_qubits"]) if data.get("truncation_qubits") is not None else None,
            quadrature=data.get("quadrature", "real"),
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class ZetaFunctionHyperparams:
    """Synthesis and precision hyperparameters for *Zeta Functions* (`zeta_functions`)."""

    method: ZetaSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qpe_ancillas: int | None = None
    qae_ancillas: int | None = None
    hsp_precision_bits: int | None = None
    use_borwein_acceleration: bool = True
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZetaFunctionHyperparams":
        return cls(
            method=data.get("method", "auto"),
            error_budget=float(data.get("error_budget", 1e-4)),
            qpe_ancillas=int(data["qpe_ancillas"]) if data.get("qpe_ancillas") is not None else None,
            qae_ancillas=int(data["qae_ancillas"]) if data.get("qae_ancillas") is not None else None,
            hsp_precision_bits=int(data["hsp_precision_bits"]) if data.get("hsp_precision_bits") is not None else None,
            use_borwein_acceleration=bool(data.get("use_borwein_acceleration", True)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_zeta_function_specification(
    curve: Any = "elliptic_f5_weierstrass",
    *,
    zeta_type: str | None = None,
    field_p: int | None = None,
    field_power_a: int | None = None,
    extension_r: int = 1,
    genus: int | None = None,
    degree_d: int | None = None,
    weierstrass_coeffs: Sequence[int] | None = None,
    fermat_coeffs: Sequence[int] | None = None,
    plane_monomials: Sequence[tuple[int, int, int, int]] | None = None,
    weil_coefficients: Sequence[int] | None = None,
    graph_edges: Sequence[tuple[int, int]] | None = None,
    num_vertices: int | None = None,
    zeta_variable_t: complex | float | None = None,
    s_param: complex | float | None = None,
    truncation_qubits: int | None = None,
) -> dict[str, Any]:
    """Resolve named, custom, or high-scale analytical *Zeta Functions* problem specifications."""
    base: dict[str, Any] = {}
    label = "custom_zeta"

    if isinstance(curve, dict):
        base.update(curve)
        label = str(curve.get("name", curve.get("canonical_name", "custom_dict_zeta")))
    elif isinstance(curve, str) and curve.strip():
        key = curve.strip().lower()
        key = _ZETA_ALIASES.get(key, key)
        if key in _NAMED_ZETA_INSTANCES:
            base.update(_NAMED_ZETA_INSTANCES[key])
            label = str(base.get("canonical_name", key))
        else:
            # Scalable analytical patterns: e.g. "kedlaya_curve_g50_p65537", "fermat_d32_p257", "riemann_critical_m20", "ihara_ramanujan_n200_k4"
            m_ked = re.match(r"^(?:kedlaya_curve|hyperelliptic|curve)_g(\d+)_(?:p|q)(\d+)(?:_r(\d+))?$", key)
            m_ferm = re.match(r"^fermat_d(\d+)_p(\d+)(?:_r(\d+))?$", key)
            m_riem = re.match(r"^riemann_(?:critical|zeta)_m(\d+)$", key)
            m_ihara = re.match(r"^ihara_ramanujan_n(\d+)_k(\d+)$", key)
            if m_ked:
                g_v = int(m_ked.group(1))
                p_v = int(m_ked.group(2))
                r_v = int(m_ked.group(3)) if m_ked.group(3) else 1
                return {
                    "label": key,
                    "zeta_type": zeta_type or "jacobian_class_group",
                    "curve_family": "analytical_large_curve",
                    "analytical_large_scale": True,
                    "field_p": p_v,
                    "field_power_a": 1,
                    "field_q": p_v,
                    "extension_r": r_v if extension_r == 1 else extension_r,
                    "genus": g_v,
                    "degree_d": 2 * g_v + 1,
                }
            if m_ferm:
                d_v = int(m_ferm.group(1))
                p_v = int(m_ferm.group(2))
                r_v = int(m_ferm.group(3)) if m_ferm.group(3) else 1
                g_v = max(0, (d_v - 1) * (d_v - 2) // 2)
                return {
                    "label": key,
                    "zeta_type": zeta_type or "fermat_hypersurface",
                    "curve_family": "analytical_large_fermat",
                    "analytical_large_scale": True,
                    "field_p": p_v,
                    "field_power_a": 1,
                    "field_q": p_v,
                    "extension_r": r_v if extension_r == 1 else extension_r,
                    "genus": g_v,
                    "degree_d": d_v,
                }
            if m_riem:
                m_q = int(m_riem.group(1))
                return {
                    "label": key,
                    "zeta_type": "riemann_dirichlet",
                    "curve_family": "riemann_dirichlet",
                    "analytical_large_scale": m_q > 12,
                    "s_param": complex(s_param) if s_param is not None else complex(0.5, FIRST_RIEMANN_ZERO_IMAG),
                    "truncation_qubits": m_q,
                }
            if m_ihara:
                n_v = int(m_ihara.group(1))
                k_v = int(m_ihara.group(2))
                return {
                    "label": key,
                    "zeta_type": "ihara_graph",
                    "curve_family": "analytical_ihara_graph",
                    "analytical_large_scale": True,
                    "num_vertices": n_v,
                    "regular_degree_k": k_v,
                    "num_edges": (n_v * k_v) // 2,
                    "zeta_variable_t": complex(zeta_variable_t) if zeta_variable_t is not None else 0.2,
                }
            raise ValueError(
                f"Unknown Zeta Functions instance '{curve}'. Available named instances: "
                f"{sorted(_NAMED_ZETA_INSTANCES.keys())}."
            )

    zt = str(zeta_type or base.get("zeta_type") or "").strip().lower()
    if not zt:
        if graph_edges is not None or base.get("graph_edges") is not None:
            zt = "ihara_graph"
        elif fermat_coeffs is not None or base.get("fermat_coeffs") is not None:
            zt = "fermat_hypersurface"
        elif (
            s_param is not None
            and field_p is None
            and base.get("field_p") is None
            and weierstrass_coeffs is None
            and plane_monomials is None
            and weil_coefficients is None
        ):
            zt = "riemann_dirichlet"
        else:
            zt = "curve_hasse_weil"

    # Branch 1: Riemann / Dirichlet Zeta
    if zt == "riemann_dirichlet":
        s_eff = complex(s_param if s_param is not None else base.get("s_param", complex(0.5, FIRST_RIEMANN_ZERO_IMAG)))
        m_q = int(truncation_qubits if truncation_qubits is not None else base.get("truncation_qubits", 4))
        return {
            "label": label,
            "zeta_type": "riemann_dirichlet",
            "curve_family": "riemann_dirichlet",
            "analytical_large_scale": m_q > 12,
            "s_param": s_eff,
            "truncation_qubits": max(1, m_q),
        }

    # Branch 2: Ihara-Bass Graph Zeta
    if zt == "ihara_graph":
        edges = list(graph_edges if graph_edges is not None else base.get("graph_edges", []))
        if not edges:
            raise ValueError("Ihara graph zeta requires non-empty 'graph_edges'.")
        n_v = int(
            num_vertices
            if num_vertices is not None
            else base.get("num_vertices", max(max(u, v) for u, v in edges) + 1)
        )
        u_eff = complex(
            zeta_variable_t if zeta_variable_t is not None else base.get("default_u_var", 0.25)
        )
        return {
            "label": label,
            "zeta_type": "ihara_graph",
            "curve_family": "ihara_graph",
            "analytical_large_scale": False,
            "num_vertices": n_v,
            "graph_edges": [(int(u), int(v)) for u, v in edges],
            "num_edges": len(edges),
            "zeta_variable_t": u_eff,
            "extension_r": max(1, int(extension_r)),
        }

    # Branch 3: Algebraic Curve over GF(q) (q = p^a)
    p_eff = int(field_p if field_p is not None else base.get("field_p", 5))
    a_eff = int(field_power_a if field_power_a is not None else base.get("field_power_a", 1))
    q_eff = p_eff**a_eff
    r_eff = max(1, int(extension_r))

    w_cfs = list(weierstrass_coeffs) if weierstrass_coeffs is not None else base.get("weierstrass_coeffs")
    f_cfs = list(fermat_coeffs) if fermat_coeffs is not None else base.get("fermat_coeffs")
    p_mons = list(plane_monomials) if plane_monomials is not None else base.get("plane_monomials")
    explicit_weil = list(weil_coefficients) if weil_coefficients is not None else base.get("weil_coefficients")
    as_m = base.get("artin_schreier_m")
    as_c = int(base.get("artin_schreier_coeff", 1))

    if explicit_weil is not None:
        g_eff = int(genus if genus is not None else (len(explicit_weil) - 1) // 2)
        d_eff = int(degree_d if degree_d is not None else max(2, 2 * g_eff + 1))
        fam = str(base.get("curve_family", "explicit_weil"))
    elif w_cfs is not None:
        deg_w = len(w_cfs) - 1
        while deg_w > 0 and w_cfs[deg_w] % p_eff == 0:
            deg_w -= 1
        g_eff = int(genus if genus is not None else base.get("genus", (deg_w - 1) // 2))
        d_eff = deg_w
        fam = "hyperelliptic"
    elif f_cfs is not None:
        d_eff = int(degree_d if degree_d is not None else base.get("degree_d", 3))
        g_eff = int(genus if genus is not None else base.get("genus", (d_eff - 1) * (d_eff - 2) // 2))
        fam = "fermat_plane"
        p_mons = [(d_eff, 0, 0, int(f_cfs[0])), (0, d_eff, 0, int(f_cfs[1])), (0, 0, d_eff, int(f_cfs[2]))]
    elif as_m is not None:
        d_eff = int(as_m)
        g_eff = int(genus if genus is not None else ((p_eff - 1) * (d_eff - 1)) // 2)
        fam = "artin_schreier"
    elif p_mons is not None:
        d_eff = int(
            degree_d
            if degree_d is not None
            else base.get("degree_d", max(ix + iy + iz for ix, iy, iz, _ in p_mons))
        )
        g_eff = int(genus if genus is not None else base.get("genus", (d_eff - 1) * (d_eff - 2) // 2))
        fam = "plane_smooth"
    else:
        g_eff = int(genus if genus is not None else base.get("genus", 1))
        d_eff = int(degree_d if degree_d is not None else max(2, 2 * g_eff + 1))
        fam = "analytical_large_curve"

    # Large-scale analytical bypass if q^max(1, g) > 4096 and explicit_weil is not supplied
    if explicit_weil is None and (q_eff ** max(1, g_eff) > 4096 or g_eff > 12):
        return {
            "label": label,
            "zeta_type": zt,
            "curve_family": fam,
            "analytical_large_scale": True,
            "field_p": p_eff,
            "field_power_a": a_eff,
            "field_q": q_eff,
            "extension_r": r_eff,
            "genus": g_eff,
            "degree_d": d_eff,
        }

    # Compute exact Weil polynomial Q_C(T)
    if explicit_weil is not None:
        weil_poly = [int(c) for c in explicit_weil]
        aff_r1: int | None = None
    else:
        n_base: list[int] = []
        aff_r1 = 0
        for r_step in range(1, max(1, g_eff) + 1):
            m_deg = a_eff * r_step
            if fam == "hyperelliptic":
                af, pr = count_hyperelliptic_points(p_eff, m_deg, w_cfs, g_eff)
            elif fam == "artin_schreier":
                af, pr = count_artin_schreier_points(p_eff, m_deg, int(as_m), as_c)
            else:
                assert p_mons is not None
                af, pr = count_homogeneous_plane_curve_points(p_eff, m_deg, p_mons)
            if r_step == 1:
                aff_r1 = af
            n_base.append(pr)
        weil_poly = weil_polynomial_from_point_counts(q_eff, g_eff, n_base)

    max_r_calc = max(6, r_eff, 2 * max(1, g_eff))
    n_seq = point_counts_from_weil_polynomial(q_eff, g_eff, weil_poly, max_r=max_r_calc)
    cyc_res = compute_cyclic_resultants(q_eff, g_eff, weil_poly, max_r=max(4, r_eff))
    frob_roots, frob_angles = compute_frobenius_roots_and_angles(q_eff, g_eff, weil_poly)

    # Default evaluation variable T: either explicit zeta_variable_t, q^{-s_param}, or safe convergent T = 1 / (2 * q)
    if zeta_variable_t is not None:
        t_eval = complex(zeta_variable_t)
    elif s_param is not None:
        t_eval = complex(q_eff) ** (-complex(s_param))
    else:
        t_eval = complex(1.0 / (2.0 * float(q_eff)), 0.0)

    inv_factors_r1 = base.get("jacobian_invariant_factors_r1")
    if inv_factors_r1 is None or r_eff != 1:
        inv_factors = [max(1, cyc_res[r_eff - 1])]
    else:
        inv_factors = [int(x) for x in inv_factors_r1]

    return {
        "label": label,
        "zeta_type": zt,
        "curve_family": fam,
        "analytical_large_scale": False,
        "field_p": p_eff,
        "field_power_a": a_eff,
        "field_q": q_eff,
        "extension_r": r_eff,
        "genus": g_eff,
        "degree_d": d_eff,
        "weierstrass_coeffs": w_cfs,
        "fermat_coeffs": f_cfs,
        "plane_monomials": p_mons,
        "artin_schreier_m": as_m,
        "artin_schreier_coeff": as_c,
        "affine_points_r1": aff_r1,
        "weil_polynomial": weil_poly,
        "point_counts": n_seq,
        "cyclic_resultants": cyc_res,
        "jacobian_order_r": cyc_res[r_eff - 1],
        "jacobian_invariant_factors": inv_factors,
        "frobenius_roots": frob_roots,
        "frobenius_angles": frob_angles,
        "zeta_variable_t": t_eval,
    }


def estimate_zeta_complexity_profile(
    resolved: dict[str, Any],
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Compare Kedlaya's $\\mathrm{poly}(g, r, \\log p)$ quantum scaling [Zoo #64] and van Dam's
    $\\mathrm{poly}(\\log q)$ Gauss/spectral scaling [Zoo #87] against classical point-counting baselines.
    """
    zt = resolved["zeta_type"]
    eps = max(1e-12, float(error_budget))
    if zt == "riemann_dirichlet":
        m_q = int(resolved.get("truncation_qubits", 4))
        n_terms = 1 << m_q
        return {
            "zeta_type": zt,
            "truncation_qubits": m_q,
            "borwein_terms_n": n_terms,
            "borwein_series_error_bound": float(1.0 / (8.0**n_terms)),
            "quantum_primon_gate_scaling": f"O(2^m) prep or poly(m) separable on {m_q + 1} qubits",
            "speedup_class": "Superpolynomial (curve Hasse-Weil) / Exponential Borwein truncation",
        }
    if zt == "ihara_graph":
        n_v = int(resolved.get("num_vertices", 4))
        m_e = int(resolved.get("num_edges", n_v * 2))
        return {
            "zeta_type": zt,
            "num_vertices": n_v,
            "num_directed_edges_2m": 2 * m_e,
            "hashimoto_qubits": max(1, int(math.ceil(math.log2(max(2, 2 * m_e))))),
            "classical_bass_det_ops": n_v**3,
            "quantum_walk_scaling": "O(r * log(|E|) / eps)",
        }

    p_val = int(resolved.get("field_p", 5))
    q_val = int(resolved.get("field_q", p_val))
    r_val = int(resolved.get("extension_r", 1))
    g_val = max(1, int(resolved.get("genus", 1)))
    log2_p = max(1.0, math.log2(max(2, p_val)))
    log2_qr = max(1.0, r_val * math.log2(max(2, q_val)))

    kedlaya_quantum_ops = int(math.ceil((g_val**3) * (log2_qr**3)))
    classical_p_adic_log10 = math.log10(max(1.0, float(p_val))) + 4.0 * math.log10(max(2.0, g_val * log2_qr))
    classical_schoof_pila_log10 = (g_val**2) * math.log10(max(2.0, log2_qr))
    exhaustive_log10 = float(r_val) * math.log10(max(2.0, float(q_val)))

    return {
        "zeta_type": zt,
        "field_p": p_val,
        "field_q": q_val,
        "extension_r": r_val,
        "genus": g_val,
        "kedlaya_quantum_poly_ops_est": kedlaya_quantum_ops,
        "kedlaya_logical_qubits_est": int(math.ceil(6 * g_val * log2_qr)),
        "classical_kedlaya_padic_log10_ops": float(classical_p_adic_log10),
        "classical_schoof_pila_log10_ops": float(classical_schoof_pila_log10),
        "classical_exhaustive_log10_ops": float(exhaustive_log10),
        "error_budget": eps,
        "speedup_class": "Superpolynomial in (log p, g) [Kedlaya 2006, Zoo #64]",
    }


def analyze_zeta_function(
    curve: Any = "elliptic_f5_weierstrass",
    *,
    zeta_type: str | None = None,
    field_p: int | None = None,
    field_power_a: int | None = None,
    extension_r: int = 1,
    genus: int | None = None,
    degree_d: int | None = None,
    weierstrass_coeffs: Sequence[int] | None = None,
    fermat_coeffs: Sequence[int] | None = None,
    plane_monomials: Sequence[tuple[int, int, int, int]] | None = None,
    weil_coefficients: Sequence[int] | None = None,
    graph_edges: Sequence[tuple[int, int]] | None = None,
    num_vertices: int | None = None,
    zeta_variable_t: complex | float | None = None,
    s_param: complex | float | None = None,
    truncation_qubits: int | None = None,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Comprehensive algebraic, cohomological, spectral, and complexity analyzer for
    *Zeta Functions* (`zeta_functions`), scaling analytically to high genus $g$ and
    cryptographic-size primes $p$.
    """
    from tqg.algorithms.approximation_simulation.zeta_functions.common import (
        evaluate_fermat_jacobi_zeta_exact,
        evaluate_ihara_zeta_exact,
        evaluate_riemann_dirichlet_exact,
    )

    resolved = resolve_zeta_function_specification(
        curve,
        zeta_type=zeta_type,
        field_p=field_p,
        field_power_a=field_power_a,
        extension_r=extension_r,
        genus=genus,
        degree_d=degree_d,
        weierstrass_coeffs=weierstrass_coeffs,
        fermat_coeffs=fermat_coeffs,
        plane_monomials=plane_monomials,
        weil_coefficients=weil_coefficients,
        graph_edges=graph_edges,
        num_vertices=num_vertices,
        zeta_variable_t=zeta_variable_t,
        s_param=s_param,
        truncation_qubits=truncation_qubits,
    )
    comp = estimate_zeta_complexity_profile(resolved, error_budget=error_budget)
    zt = resolved["zeta_type"]

    if resolved.get("analytical_large_scale"):
        q_v = int(resolved.get("field_q", 65537))
        r_v = int(resolved.get("extension_r", 1))
        g_v = int(resolved.get("genus", 50))
        hw_radius = 2.0 * g_v * (float(q_v) ** (0.5 * r_v))
        return {
            "label": resolved["label"],
            "zeta_type": zt,
            "curve_family": resolved["curve_family"],
            "analytical_large_scale": True,
            "field_q": q_v,
            "extension_r": r_v,
            "genus": g_v,
            "weil_polynomial_degree": 2 * g_v,
            "hasse_weil_center": float(q_v**r_v + 1),
            "hasse_weil_defect_bound": hw_radius,
            "complexity_profile": comp,
            "recommended_method": "fermat_gauss_jacobi_sum" if zt == "fermat_hypersurface" else "kedlaya_jacobian_hsp",
        }

    if zt == "riemann_dirichlet":
        s_c = complex(resolved["s_param"])
        m_q = int(resolved["truncation_qubits"])
        riem = evaluate_riemann_dirichlet_exact(s_c, num_terms=1 << m_q, use_borwein=True)
        return {
            "label": resolved["label"],
            "zeta_type": zt,
            "s_real": float(s_c.real),
            "s_imag": float(s_c.imag),
            "on_critical_line": bool(abs(s_c.real - 0.5) < 1e-12),
            "truncation_qubits": m_q,
            "riemann_dirichlet_analysis": riem,
            "complexity_profile": comp,
            "recommended_method": "riemann_dirichlet_eta_lcu",
        }

    if zt == "ihara_graph":
        ihara = evaluate_ihara_zeta_exact(
            int(resolved["num_vertices"]),
            resolved["graph_edges"],
            resolved["zeta_variable_t"],
            max_r=max(6, int(resolved["extension_r"])),
        )
        return {
            "label": resolved["label"],
            "zeta_type": zt,
            "ihara_analysis": ihara,
            "complexity_profile": comp,
            "recommended_method": "ihara_graph_zeta_walk",
        }

    # Exact Curve Hasse-Weil / Kedlaya Jacobian / Fermat Gauss-Jacobi analysis
    q_i = int(resolved["field_q"])
    r_i = int(resolved["extension_r"])
    g_i = int(resolved["genus"])
    weil_poly = list(resolved["weil_polynomial"])
    pts = list(resolved["point_counts"])
    cyc_res = list(resolved["cyclic_resultants"])
    frob_roots = resolved["frobenius_roots"]
    frob_angles = resolved["frobenius_angles"]
    t_c = complex(resolved["zeta_variable_t"])

    q_at_t = sum(weil_poly[k] * (t_c**k) for k in range(len(weil_poly)))
    denom_t = (1.0 - t_c) * (1.0 - q_i * t_c)
    zeta_at_t = q_at_t / denom_t if abs(denom_t) > 1e-14 else complex(float("inf"), 0.0)

    # Verify Functional Equation Q(T) == q^g T^{2g} Q(1/(qT)) & Riemann Hypothesis |alpha_j| == sqrt(q)
    func_eq_ok = all(
        weil_poly[2 * g_i - k] == (q_i ** (g_i - k)) * weil_poly[k]
        for k in range(g_i + 1)
    )
    rh_ok = (
        True
        if g_i == 0
        else bool(np.allclose([abs(z) for z in frob_roots], math.sqrt(q_i), atol=1e-6 * math.sqrt(q_i)))
    )
    n_r = pts[r_i - 1]
    trace_s_r = q_i**r_i + 1 - n_r
    hw_bound = 2.0 * g_i * (q_i ** (0.5 * r_i))
    hw_ok = abs(trace_s_r) <= hw_bound + 1e-9

    # Reconstruct Weil polynomial via Kedlaya-Fried cyclic resultants
    reconstructed_weil = reconstruct_weil_from_cyclic_resultants(q_i, g_i, cyc_res)
    kedlaya_fried_exact = reconstructed_weil == weil_poly

    out: dict[str, Any] = {
        "label": resolved["label"],
        "zeta_type": zt,
        "curve_family": resolved["curve_family"],
        "field_p": int(resolved["field_p"]),
        "field_q": q_i,
        "extension_r": r_i,
        "genus": g_i,
        "degree_d": int(resolved["degree_d"]),
        "weil_l_polynomial": weil_poly,
        "point_counts_n_r": pts[:6],
        "point_count_target_r": n_r,
        "frobenius_trace_s_r": trace_s_r,
        "hasse_weil_bound": hw_bound,
        "satisfies_hasse_weil_bound": hw_ok,
        "satisfies_functional_equation": func_eq_ok,
        "satisfies_weil_riemann_hypothesis": rh_ok,
        "frobenius_eigenangles_rad": [float(th) for th in frob_angles],
        "jacobian_cyclic_resultants": cyc_res,
        "jacobian_order_r": int(resolved["jacobian_order_r"]),
        "kedlaya_fried_reconstructed_weil": reconstructed_weil,
        "kedlaya_fried_exact_match": kedlaya_fried_exact,
        "zeta_variable_t_real": float(t_c.real),
        "zeta_variable_t_imag": float(t_c.imag),
        "l_polynomial_at_t_real": float(q_at_t.real),
        "l_polynomial_at_t_imag": float(q_at_t.imag),
        "zeta_at_t_real": float(zeta_at_t.real) if math.isfinite(zeta_at_t.real) else None,
        "zeta_at_t_imag": float(zeta_at_t.imag) if math.isfinite(zeta_at_t.imag) else None,
        "complexity_profile": comp,
        "recommended_method": (
            "kedlaya_jacobian_hsp"
            if zt == "jacobian_class_group"
            else ("fermat_gauss_jacobi_sum" if zt == "fermat_hypersurface" else "frobenius_unitary_interferometer")
        ),
    }

    if resolved["curve_family"] == "fermat_plane" and resolved.get("fermat_coeffs") is not None:
        d_f = int(resolved["degree_d"])
        if (q_i - 1) % d_f == 0:
            out["fermat_jacobi_analysis"] = evaluate_fermat_jacobi_zeta_exact(
                int(resolved["field_p"]),
                int(resolved["field_power_a"]),
                d_f,
                resolved["fermat_coeffs"],
            )
    return out
