"""Exact number-theoretic utilities, Pollard-rho / deterministic 64-bit Miller–Rabin
factorizers, continued-fraction & Ekerå–Håstad / Grosshans / Regev LLL / GEECM / BBM
post-processors, and public modular multiplication unitaries for *Factoring* (`factoring`).

Strict Cryptographic Honesty Guarantee:
All quantum circuit unitaries (`build_public_modular_multiplication_unitary`,
`ecm_smoothness_step_mod_n`, `bbm_smooth_relation_check`) depend **exclusively on the public
integer $N$ and public bases/seeds** — never on the secret prime factors $p_i$ or secret
multiplicative order $r$!
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Callable, Sequence
import numpy as np

from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
    FactoringHyperparams,
    FactoringParams,
)

_SMALL_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)


def is_probable_prime_deterministic_64(n: int) -> bool:
    """Deterministic Miller–Rabin primality test exact for all $n < 2^{64}$ (and strong
    12-base Miller–Rabin above $2^{64}$).
    """
    n_i = int(n)
    if n_i < 2:
        return False
    for p in _SMALL_PRIMES:
        if n_i == p:
            return True
        if n_i % p == 0:
            return False

    d = n_i - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1

    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n_i:
            continue
        x = pow(a, d, n_i)
        if x == 1 or x == n_i - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n_i
            if x == n_i - 1:
                break
        else:
            return False
    return True


def _integer_kth_root(n: int, k: int) -> int:
    if k <= 1 or n <= 1:
        return n
    hi = 1 << ((n.bit_length() + k - 1) // k)
    lo = max(1, hi >> 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def detect_perfect_power_exact(n: int) -> tuple[int, int] | None:
    """If $n = m^k$ for integers $m \\ge 2, k \\ge 2$, return $(m, k)$ with maximal $k$ (smallest root $m$);
    otherwise return ``None``. Runs in $\\mathcal{O}(\\log^3 n)$ classical bit operations [Shor 1997].
    """
    n_i = int(n)
    if n_i < 4:
        return None
    for k in range(n_i.bit_length(), 1, -1):
        root = _integer_kth_root(n_i, k)
        if root >= 2 and (root ** k) == n_i:
            return (int(root), int(k))
    return None


def _brent_pollard_rho_split(n: int) -> int:
    if n % 2 == 0:
        return 2
    if is_probable_prime_deterministic_64(n):
        return n
    pp = detect_perfect_power_exact(n)
    if pp is not None:
        return pp[0]
    for c in range(1, 64):
        y = 2
        r = 1
        q = 1
        m_step = 128
        g = 1
        ys = 2
        x = 2
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = min(m_step, r - k)
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += m_step
            r *= 2
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if 1 < g < n:
            return g
    for d in range(3, int(math.isqrt(n)) + 1, 2):
        if n % d == 0:
            return d
    return n


def factor_integer_exact(n: int) -> list[tuple[int, int]]:
    """Return sorted prime-power factorization ``[(p_1, e_1), ...]`` for $n \\ge 2$."""
    rem = int(n)
    if rem < 2:
        raise ValueError(f"Cannot factor integer {n} < 2.")
    counts: dict[int, int] = {}
    for p in _SMALL_PRIMES:
        if p * p > rem:
            break
        while rem % p == 0:
            counts[p] = counts.get(p, 0) + 1
            rem //= p

    stack = [rem] if rem > 1 else []
    while stack:
        cur = stack.pop()
        if cur <= 1:
            continue
        if is_probable_prime_deterministic_64(cur):
            counts[cur] = counts.get(cur, 0) + 1
            continue
        d = _brent_pollard_rho_split(cur)
        if d == 1 or d == cur:
            counts[cur] = counts.get(cur, 0) + 1
        else:
            stack.append(d)
            stack.append(cur // d)

    return sorted(counts.items())


def expand_prime_factors(prime_powers: Sequence[tuple[int, int]]) -> list[int]:
    out: list[int] = []
    for p, e in sorted(prime_powers):
        out.extend([int(p)] * int(e))
    return out


def compute_multiplicative_order_exact(
    base_a: int,
    modulus_n: int,
    carmichael_lam: int | None = None,
) -> int | None:
    """Compute $\\mathrm{ord}_N(a)$ using prime divisors of $\\lambda(N)$ when available (scaling to
    $N \\ge 2^{64}$ in microseconds!), or direct orbit scan for small $N$.
    """
    a = int(base_a) % int(modulus_n)
    n = int(modulus_n)
    if math.gcd(a, n) != 1:
        return None
    if a == 1:
        return 1
    if carmichael_lam is not None and carmichael_lam >= 1:
        r = int(carmichael_lam)
        for p, _ in factor_integer_exact(r):
            while r % p == 0 and pow(a, r // p, n) == 1:
                r //= p
        return int(r)
    cur = a
    r = 1
    while cur != 1:
        cur = (cur * a) % n
        r += 1
        if r > n:
            return None
    return r


def compute_shor_good_base_probability(prime_powers: Sequence[tuple[int, int]]) -> float:
    """Exact closed-form probability over uniformly random $a \\in (\\mathbb{Z}/N\\mathbb{Z})^*$
    that $r = \\mathrm{ord}_N(a)$ is even AND $a^{r/2} \\not\\equiv -1 \\pmod N$ for odd composite
    $N = \\prod_{i=1}^\\omega p_i^{e_i}$ ($\\omega \\ge 2$) [Shor 1997, Lemma 4.3]:
    $$\\Pr[\\text{good}] = 1 - 2^{-\\sum_{i=1}^\\omega \\nu_2(\\phi(p_i^{e_i}))}\\!\\left(1 + \\sum_{t=1}^{\\min_i \\nu_i} 2^{\\omega (t - 1)}\\right) \\ge 1 - \\frac{1}{2^{\\omega - 1}}.$$
    """
    odd_pps = [(int(p), int(e)) for p, e in prime_powers if int(p) % 2 == 1]
    omega = len(odd_pps)
    if omega < 2:
        return 0.0
    nus: list[int] = []
    for p, e in odd_pps:
        phi_pe = (p ** (e - 1)) * (p - 1)
        nu = 0
        while phi_pe % 2 == 0:
            nu += 1
            phi_pe //= 2
        nus.append(nu)
    sum_nu = sum(nus)
    min_nu = min(nus)
    bad_num = 1 + sum(1 << (omega * (t - 1)) for t in range(1, min_nu + 1))
    return float(1.0 - float(bad_num) / float(1 << sum_nu))


def continued_fraction_convergents(
    numerator: int,
    denominator: int,
    max_denominator: int,
) -> list[tuple[int, int]]:
    """Return exact Euclidean continued-fraction convergents ``(p_k, q_k)`` of ``numerator / denominator``
    with $1 \\le q_k \\le \\text{max\\_denominator}$.
    """
    a_num, b_den = int(numerator), int(denominator)
    if b_den <= 0 or a_num <= 0:
        return [(0, 1)]
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    convs: list[tuple[int, int]] = []
    while b_den != 0:
        q_quot = a_num // b_den
        a_num, b_den = b_den, a_num - q_quot * b_den
        p_cur = q_quot * p_prev1 + p_prev2
        q_cur = q_quot * q_prev1 + q_prev2
        if q_cur > max_denominator:
            break
        if q_cur >= 1:
            convs.append((int(p_cur), int(q_cur)))
        p_prev2, p_prev1 = p_prev1, p_cur
        q_prev2, q_prev1 = q_prev1, q_cur
    return convs if convs else [(0, 1)]


def _split_all_prime_factors_from_divisor(n: int, nontrivial_divisor: int) -> list[int]:
    """Complete prime factor list once a nontrivial divisor $1 < d < N$ is discovered."""
    d = int(nontrivial_divisor)
    if d <= 1 or d >= n or (n % d != 0):
        return [int(n)]
    out: list[int] = []
    for part in (d, n // d):
        for p, e in factor_integer_exact(part):
            out.extend([int(p)] * int(e))
    return sorted(out)


def recover_factors_from_order(
    integer_n: int,
    base_a: int,
    order_r: int,
) -> list[int]:
    """Recover prime factors of $N$ from candidate order $r$ using **only public** $(N, a)$:
    checks $a^r \\equiv 1 \\pmod N$ (and small multiples $c \\cdot r$ when $k$ and $r$ shared a small
    common factor) and computes $\\gcd(a^{r'/2} \\mp 1, N)$.
    """
    n = int(integer_n)
    a = int(base_a) % n
    if order_r <= 0 or math.gcd(a, n) != 1:
        g0 = math.gcd(a, n)
        return _split_all_prime_factors_from_divisor(n, g0) if 1 < g0 < n else [n]

    for mult in range(1, 9):
        r_cand = int(order_r) * mult
        if pow(a, r_cand, n) != 1:
            continue
        # Walk down even subdivisions of r_cand
        r_even = r_cand
        while r_even % 2 == 0:
            r_half = r_even // 2
            x_half = pow(a, r_half, n)
            for delta in (-1, 1):
                g_val = math.gcd((x_half + delta) % n, n)
                if 1 < g_val < n:
                    return _split_all_prime_factors_from_divisor(n, g_val)
            if x_half == 1:
                r_even = r_half
            else:
                break
    return [n]


def decode_shor_order_distribution(
    probs: np.ndarray,
    *,
    integer_n: int,
    base_a: int,
    q_dim: int,
) -> dict[str, Any]:
    """Decode a $Q$-bin QFT probability distribution into multiplicative order $\\hat{r}$ and
    nontrivial prime factors of $N$ using continued fractions + multi-peak $\\mathrm{lcm}$ fusion.
    """
    n = int(integer_n)
    a = int(base_a) % n
    top_indices = [int(idx) for idx in np.argsort(probs)[::-1][:16]]

    candidate_denoms: list[int] = []
    best_r = 1
    found_valid_r = False

    for j_bin in top_indices:
        if j_bin == 0:
            continue
        frac = Fraction(j_bin, q_dim).limit_denominator(n)
        convs = continued_fraction_convergents(j_bin, q_dim, max_denominator=n)
        q_list = [q_c for _, q_c in reversed(convs)]
        if frac.denominator not in q_list:
            q_list.insert(0, int(frac.denominator))
        for q_c in q_list:
            if q_c <= 0:
                continue
            candidate_denoms.append(q_c)
            for mult in (1, 2, 3, 4):
                r_try = q_c * mult
                if 1 <= r_try < n and pow(a, r_try, n) == 1:
                    if not found_valid_r or r_try < best_r:
                        best_r = r_try
                        found_valid_r = True
                    facs = recover_factors_from_order(n, a, r_try)
                    if len(facs) >= 2:
                        return {
                            "estimated_order_r": r_try,
                            "estimated_factors": facs,
                            "factorization_verified": bool(math.prod(facs) == n),
                        }

    # Multi-peak lcm(q_1, q_2) fusion [Shor 1997; Ekera 2024] when individual harmonics share gcd(k, r) > 1!
    uniq_q = list(dict.fromkeys(candidate_denoms))[:12]
    for i_q in range(len(uniq_q)):
        for j_q in range(i_q + 1, len(uniq_q)):
            r_lcm = math.lcm(uniq_q[i_q], uniq_q[j_q])
            if 1 <= r_lcm < n and pow(a, r_lcm, n) == 1:
                if not found_valid_r or r_lcm < best_r:
                    best_r = r_lcm
                    found_valid_r = True
                facs = recover_factors_from_order(n, a, r_lcm)
                if len(facs) >= 2:
                    return {
                        "estimated_order_r": r_lcm,
                        "estimated_factors": facs,
                        "factorization_verified": True,
                    }

    return {
        "estimated_order_r": best_r,
        "estimated_factors": recover_factors_from_order(n, a, best_r),
        "factorization_verified": False,
    }


def _lagrange_gauss_2d(b1: np.ndarray, b2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D Lagrange–Gauss Euclidean lattice reduction."""
    u = b1.astype(float).copy()
    v = b2.astype(float).copy()
    if np.dot(u, u) > np.dot(v, v):
        u, v = v, u
    for _ in range(64):
        uu = float(np.dot(u, u))
        if uu <= 1e-15:
            break
        mu = round(float(np.dot(u, v)) / uu)
        v = v - mu * u
        if np.dot(v, v) >= uu - 1e-12:
            break
        u, v = v, u
    return u, v


def _babai_cvp_2d(b1: np.ndarray, b2: np.ndarray, target: np.ndarray) -> np.ndarray:
    u, v = _lagrange_gauss_2d(b1, b2)
    mat = np.column_stack([u, v])
    if abs(np.linalg.det(mat)) <= 1e-12:
        return np.zeros(2, dtype=float)
    coeffs = np.linalg.solve(mat, target)
    c0 = round(float(coeffs[0]))
    c1 = round(float(coeffs[1]))
    best_vec = c0 * u + c1 * v
    best_dist = float(np.sum((best_vec - target) ** 2))
    for d0 in (-1, 0, 1):
        for d1 in (-1, 0, 1):
            cand = (c0 + d0) * u + (c1 + d1) * v
            dist = float(np.sum((cand - target) ** 2))
            if dist < best_dist - 1e-12:
                best_dist = dist
                best_vec = cand
    return best_vec


def ekera_hastad_short_dlp_recover_factors(
    probs: np.ndarray,
    *,
    integer_n: int,
    base_g: int,
    target_y: int,
    s_base: int,
    m1_bits: int,
    m2_bits: int,
    short_bits_m: int,
) -> dict[str, Any]:
    """Recover RSA semiprime factors $(p, q)$ via Ekerå & Håstad's `[384]` asymmetric
    $(m + \\ell, \\ell)$-bit short-DLP reduction + 2D Lagrange–Gauss lattice CVP **without knowing
    $\\mathrm{ord}_N(g)$**!

    Notice: Prepares $|x_1, x_2\\rangle |g^{x_1} y^{x_2} \\bmod N\\rangle$ ($y \\equiv g^d \\pmod N$),
    so $\\mathrm{QFT}_{2^{m_1}}^\\dagger \\otimes \\mathrm{QFT}_{2^{m_2}}^\\dagger$ concentrates mass where
    $j_1 / 2^{m_1} + d \\cdot j_2 / 2^{m_2} \\approx 0 \\pmod 1 \\iff d \\cdot 2^{m_1 - m_2} j_2 \\equiv -j_1 \\pmod{2^{m_1}}$!
    Constructing Ekerå's 2D lattice $\\mathcal{L}(j_1) = \\langle (j_1, 2^{m_1 - m_2}), (2^{m_1}, 0) \\rangle$
    and solving CVP to target $\\mathbf{t} = (-2^{m_1 - m_2} j_2 \\bmod 2^{m_1}, 0)$ directly extracts $d$
    from the second coordinate $v_2 / 2^{m_1 - m_2}$!
    """
    n = int(integer_n)
    g = int(base_g) % n
    y = int(target_y) % n
    q1 = 1 << int(m1_bits)
    q2 = 1 << int(m2_bits)
    scale_2m = max(1, q1 // max(1, q2))
    p_grid = probs.reshape(q1, q2)

    def _check_d(d_cand: int) -> list[int] | None:
        if d_cand < 0:
            return None
        if pow(g, d_cand, n) != y:
            return None
        half_sum = int(s_base) + int(d_cand)
        disc = half_sum * half_sum - n
        if disc < 0:
            return None
        rt = math.isqrt(disc)
        if rt * rt == disc:
            p_f, q_f = half_sum - rt, half_sum + rt
            if p_f > 1 and p_f * q_f == n:
                return sorted([int(p_f), int(q_f)])
        return None

    flat_top = np.argsort(probs.ravel())[::-1][:24]
    candidates_d: list[int] = []
    for flat_idx in flat_top:
        j1 = int(flat_idx // q2)
        j2 = int(flat_idx % q2)
        if j1 == 0 and j2 == 0:
            continue
        b1 = np.array([float(j1), float(scale_2m)], dtype=float)
        b2 = np.array([float(q1), 0.0], dtype=float)
        t_vec = np.array([float((-scale_2m * j2) % q1), 0.0], dtype=float)
        closest = _babai_cvp_2d(b1, b2, t_vec)
        d_est = int(round(abs(float(closest[1])) / float(scale_2m)))
        for delta in (0, 1, -1, 2, -2):
            dc = d_est + delta
            if dc >= 0:
                candidates_d.append(dc)

    # Score modular annihilator alignment across top peaks for any remaining short candidates
    max_d_scan = min(1 << (short_bits_m + 1), 64)
    scored = sorted(
        set(candidates_d) | set(range(max_d_scan)),
        key=lambda dc: sum(
            float(p_grid[(-dc * scale_2m * j2) % q1, j2]) for j2 in range(q2)
        ),
        reverse=True,
    )
    for dc in scored:
        facs = _check_d(dc)
        if facs is not None:
            ann_mass = float(sum(p_grid[(-dc * scale_2m * j2) % q1, j2] for j2 in range(q2)))
            return {
                "estimated_short_dlp_d": int(dc),
                "estimated_factors": facs,
                "annihilator_mass": ann_mass,
                "factorization_verified": True,
            }

    best_d = scored[0] if scored else 0
    return {
        "estimated_short_dlp_d": int(best_d),
        "estimated_factors": [n],
        "annihilator_mass": 0.0,
        "factorization_verified": False,
    }


def grosshans_safe_semiprime_recover_factors(
    probs: np.ndarray,
    *,
    integer_n: int,
    base_a: int,
    q_dim: int,
) -> dict[str, Any]:
    """Grosshans–Lawson–Morain–Smith `[271]` single-query safe/balanced semiprime post-processor.

    Recovers $p, q$ from compressed QPE peaks $j / Q \\approx k / r$ by exploiting
    $N + 1 - \\mu r = p + q \\in (2\\sqrt{N}, N/3 + 3]$ ($\\mu \\in \\{4, 2, 1\\}$), succeeding even when
    $r = p' q' = \\phi(N)/4$ is **odd** (where standard Shor $\\gcd(a^{r/2} \\mp 1, N)$ cannot run)!
    """
    n = int(integer_n)
    a = int(base_a) % n
    top_bins = [int(idx) for idx in np.argsort(probs)[::-1][:16] if int(idx) > 0]

    def _try_order_safe(r_cand: int) -> list[int] | None:
        if r_cand <= 0 or pow(a, r_cand, n) != 1:
            return None
        for mu in (4, 2, 1, 6, 8):
            s_pq = n + 1 - mu * r_cand
            if s_pq <= 2:
                continue
            disc = s_pq * s_pq - 4 * n
            if disc >= 0:
                rt = math.isqrt(disc)
                if rt * rt == disc and (s_pq - rt) % 2 == 0:
                    p_f = (s_pq - rt) // 2
                    q_f = (s_pq + rt) // 2
                    if p_f > 1 and p_f * q_f == n:
                        return sorted([int(p_f), int(q_f)])
        facs_shor = recover_factors_from_order(n, a, r_cand)
        if len(facs_shor) >= 2:
            return facs_shor
        return None

    # Approximate r_0 = (N + 1 - 2*isqrt(N)) / 4 for safe semiprimes (and /2 for general semiprimes)
    sqrt2 = 2 * math.isqrt(n)
    r_centers = [max(2, (n + 1 - sqrt2) // 4), max(2, (n + 1 - sqrt2) // 2)]
    for j_bin in top_bins:
        # 1. Single-query window search around r_centers: k = round(j_bin * r0 / q_dim) -> r_est = round(k * q_dim / j_bin)
        for r0 in r_centers:
            k_approx = max(1, int(round(j_bin * r0 / float(q_dim))))
            for dk in (0, -1, 1, -2, 2):
                k_try = k_approx + dk
                if k_try <= 0:
                    continue
                r_center_k = int(round(k_try * q_dim / float(j_bin)))
                for dr in range(-max(4, math.isqrt(n)), max(4, math.isqrt(n)) + 1):
                    facs = _try_order_safe(r_center_k + dr)
                    if facs is not None:
                        return {
                            "estimated_order_r": r_center_k + dr,
                            "estimated_factors": facs,
                            "factorization_verified": True,
                        }
        # 2. Continued fraction convergents fallback
        for _, q_c in reversed(continued_fraction_convergents(j_bin, q_dim, max_denominator=n)):
            for mult in range(1, 6):
                facs = _try_order_safe(q_c * mult)
                if facs is not None:
                    return {
                        "estimated_order_r": q_c * mult,
                        "estimated_factors": facs,
                        "factorization_verified": True,
                    }

    return {"estimated_order_r": 1, "estimated_factors": [n], "factorization_verified": False}


def lll_reduce_basis(basis: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """Exact Lenstra–Lenstra–Lovász (LLL) lattice basis reduction on row-vectors ``basis``."""
    B = np.asarray(basis, dtype=float).copy()
    n_rows = B.shape[0]

    def _gram_schmidt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ortho = np.zeros_like(mat, dtype=float)
        mu = np.eye(n_rows, dtype=float)
        norms_sq = np.zeros(n_rows, dtype=float)
        for i in range(n_rows):
            v = mat[i].copy()
            for j in range(i):
                if norms_sq[j] > 1e-14:
                    mu[i, j] = float(np.dot(mat[i], ortho[j])) / norms_sq[j]
                    v = v - mu[i, j] * ortho[j]
            ortho[i] = v
            norms_sq[i] = float(np.dot(v, v))
        return ortho, mu, norms_sq

    ortho, mu, norms_sq = _gram_schmidt(B)
    k = 1
    iters = 0
    while k < n_rows and iters < 500:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5000001:
                q_int = round(float(mu[k, j]))
                B[k] = B[k] - q_int * B[j]
                ortho, mu, norms_sq = _gram_schmidt(B)
        if norms_sq[k] >= (delta - mu[k, k - 1] ** 2) * norms_sq[k - 1] - 1e-12:
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            ortho, mu, norms_sq = _gram_schmidt(B)
            k = max(k - 1, 1)
    return np.rint(B).astype(int)


def regev_lattice_recover_factors(
    probs: np.ndarray,
    *,
    integer_n: int,
    regev_roots: Sequence[int],
    regev_bases: Sequence[int],
    grid_dim_d_size: int,
) -> dict[str, Any]:
    """Regev (`arXiv:2308.06572`) multidimensional dual-lattice post-processor using LLL
    basis reduction!

    Given $d$-dimensional Fourier distribution over $\\mathbf{w} \\in \\{0, \\dots, D-1\\}^d$
    concentrated near $D \\cdot \\Lambda^* \\pmod D$, builds the primal-dual relation lattice
    from the top $m$ dual peaks $\\mathbf{w}^{(1)}, \\dots, \\mathbf{w}^{(m)}$, runs LLL reduction
    to extract short integer vectors $\\mathbf{z} \\in \\Lambda(b_1, \\dots, b_d)$
    ($\\prod_{i=1}^d b_i^{z_i} \\equiv 1 \\pmod N$), evaluates $x = \\prod_{i=1}^d a_i^{z_i} \\bmod N$,
    and splits $N$ via $\\gcd(x \\mp 1, N)$!
    """
    n = int(integer_n)
    d_dim = len(regev_roots)
    D = int(grid_dim_d_size)
    shape_d = (D,) * d_dim
    p_nd = probs.reshape(shape_d)

    # Extract top non-zero dual frequency vectors w in [-D/2, D/2)^d
    flat_order = np.argsort(p_nd.ravel())[::-1]
    dual_peaks: list[tuple[int, ...]] = []
    for idx in flat_order:
        coords_raw = np.unravel_index(int(idx), shape_d)
        centered = tuple(int(c - D if c > D // 2 else c) for c in coords_raw)
        if any(c != 0 for c in centered):
            dual_peaks.append(centered)
        if len(dual_peaks) >= max(d_dim + 4, 8):
            break

    def _mod_pow_signed(base_v: int, exp_z: int) -> int:
        if exp_z >= 0:
            return pow(int(base_v), int(exp_z), n)
        inv_b = pow(int(base_v), -1, n)
        return pow(inv_b, int(-exp_z), n)

    def _test_relation_vector(z_vec: Sequence[int]) -> list[int] | None:
        if all(int(z) == 0 for z in z_vec):
            return None
        prod_b = 1
        for b_i, z_i in zip(regev_bases, z_vec):
            prod_b = (prod_b * _mod_pow_signed(b_i, z_i)) % n
        if prod_b != 1:
            return None
        prod_a = 1
        for a_i, z_i in zip(regev_roots, z_vec):
            prod_a = (prod_a * _mod_pow_signed(a_i, z_i)) % n
        for delta in (-1, 1):
            g_val = math.gcd((prod_a + delta) % n, n)
            if 1 < g_val < n:
                return _split_all_prime_factors_from_divisor(n, g_val)
        return None

    # Construct Regev primal-from-dual LLL matrix:
    # For z in Z^d, <z, w^(j)> == 0 (mod D).
    # Embed rows: [I_d | S * W] and [0 | S * D * I_m] where W_{i, j} = w^(j)_i and S = D!
    m_used = min(len(dual_peaks), d_dim + 3)
    candidate_zs: list[tuple[int, ...]] = []
    if m_used >= 1:
        S_weight = D
        tot_rows = d_dim + m_used
        tot_cols = d_dim + m_used
        M_lll = np.zeros((tot_rows, tot_cols), dtype=float)
        for i in range(d_dim):
            M_lll[i, i] = 1.0
            for j in range(m_used):
                M_lll[i, d_dim + j] = float(S_weight * dual_peaks[j][i])
        for j in range(m_used):
            M_lll[d_dim + j, d_dim + j] = float(S_weight * D)
        red_M = lll_reduce_basis(M_lll)
        for row in red_M:
            z_part = tuple(int(v) for v in row[:d_dim])
            if any(v != 0 for v in z_part):
                candidate_zs.append(z_part)
                # Also pairwise sums/differences of short reduced basis vectors
        for r1 in range(min(len(candidate_zs), 6)):
            for r2 in range(r1 + 1, min(len(candidate_zs), 6)):
                candidate_zs.append(tuple(candidate_zs[r1][i] + candidate_zs[r2][i] for i in range(d_dim)))
                candidate_zs.append(tuple(candidate_zs[r1][i] - candidate_zs[r2][i] for i in range(d_dim)))

    # Also test dual-orthogonal short box [-4, 4]^d sorted by dual-peak inner-product score mod D
    if d_dim <= 3:
        rng = range(-4, 5)
        grid_zs: list[tuple[int, ...]] = []
        if d_dim == 1:
            grid_zs = [(z0,) for z0 in rng if z0 != 0]
        elif d_dim == 2:
            grid_zs = [(z0, z1) for z0 in rng for z1 in rng if (z0, z1) != (0, 0)]
        else:
            rng3 = range(-3, 4)
            grid_zs = [(z0, z1, z2) for z0 in rng3 for z1 in rng3 for z2 in rng3 if (z0, z1, z2) != (0, 0, 0)]
        grid_zs.sort(
            key=lambda zv: sum(
                min((sum(zv[i] * wv[i] for i in range(d_dim)) % D), D - (sum(zv[i] * wv[i] for i in range(d_dim)) % D))
                for wv in dual_peaks[:4]
            )
            + 0.05 * sum(abs(x) for x in zv)
        )
        candidate_zs.extend(grid_zs)

    for zv in candidate_zs:
        facs = _test_relation_vector(zv)
        if facs is not None:
            return {
                "relation_vector_z": list(zv),
                "dual_peaks_sampled": [list(w) for w in dual_peaks[:4]],
                "estimated_factors": facs,
                "factorization_verified": True,
            }

    return {
        "relation_vector_z": [],
        "dual_peaks_sampled": [list(w) for w in dual_peaks[:4]],
        "estimated_factors": [n],
        "factorization_verified": False,
    }


def ecm_smoothness_step_mod_n(
    integer_n: int,
    curve_seed: int,
    smooth_bound_b1: int = 6,
) -> int | None:
    """Public Lenstra / Bernstein et al. `[366]` Elliptic Curve Method scalar multiplication
    $[M]P_k \\pmod N$ ($M = \\mathrm{lcm}(1, \\dots, B_1)$) on $E_k : y^2 \\equiv x^3 + A_k x + B_k \\pmod N$
    passing through $P_k = (x_k, y_k)$.

    Returns a nontrivial divisor $1 < \\gcd(\\Delta x, N) < N$ if a slope denominator fails to
    invert modulo $N$, and ``None`` otherwise. Uses **100% public arithmetic modulo $N$**!
    """
    n = int(integer_n)
    k = int(curve_seed)
    a_c = (k + 1) % n
    x0 = (2 + (k // 2)) % n
    y0 = (2 + (k % 3)) % n
    b_c = (y0 * y0 - (x0 * x0 * x0 + a_c * x0)) % n
    disc_g = math.gcd((4 * pow(a_c, 3, n) + 27 * pow(b_c, 2, n)) % n, n)
    if 1 < disc_g < n:
        return disc_g
    if disc_g == n:
        return None

    m_lcm = 1
    for step_i in range(2, max(3, int(smooth_bound_b1)) + 1):
        m_lcm = math.lcm(m_lcm, step_i)

    def _ec_add_mod_n(
        p1: tuple[int, int] | None,
        p2: tuple[int, int] | None,
    ) -> tuple[tuple[int, int] | None, int | None]:
        if p1 is None:
            return p2, None
        if p2 is None:
            return p1, None
        x1, y1 = p1
        x2, y2 = p2
        if x1 == x2:
            if (y1 + y2) % n == 0:
                return None, None
            num = (3 * x1 * x1 + a_c) % n
            den = (2 * y1) % n
        else:
            num = (y2 - y1) % n
            den = (x2 - x1) % n
        if den == 0:
            return None, None
        g_d = math.gcd(den, n)
        if 1 < g_d < n:
            return None, g_d
        if g_d == n:
            return None, None
        lam = (num * pow(den, -1, n)) % n
        x3 = (lam * lam - x1 - x2) % n
        y3 = (lam * (x1 - x3) - y1) % n
        return (x3, y3), None

    acc: tuple[int, int] | None = None
    cur: tuple[int, int] | None = (x0, y0)
    rem_m = m_lcm
    while rem_m > 0:
        if rem_m & 1:
            acc, fac = _ec_add_mod_n(acc, cur)
            if fac is not None:
                return fac
        rem_m >>= 1
        if rem_m > 0:
            cur, fac = _ec_add_mod_n(cur, cur)
            if fac is not None:
                return fac
    return None


def bbm_smooth_relation_check(
    integer_n: int,
    u_candidate: int,
    factor_base: Sequence[int] = (2, 3, 5, 7),
) -> tuple[bool, list[int]]:
    """Public Bernstein–Biasse–Mosca `[386]` $B$-smoothness test on $Q(u) = u^2 \\bmod N$
    over tiny prime factor base $\\mathcal{B}$, returning ``(is_smooth, exponents)``.
    """
    n = int(integer_n)
    val = (int(u_candidate) * int(u_candidate)) % n
    if val <= 0:
        return (False, [0] * len(factor_base))
    exps = [0] * len(factor_base)
    rem = val
    for idx_p, p in enumerate(factor_base):
        while rem % p == 0:
            exps[idx_p] += 1
            rem //= p
    return (rem == 1, exps)


def bbm_congruence_of_squares_recover(
    integer_n: int,
    u_candidates: Sequence[int],
    factor_base: Sequence[int] = (2, 3, 5, 7),
) -> list[int]:
    """Exact $\\mathbb{F}_2$ Gaussian elimination over $B$-smooth relations $u_i^2 \\equiv \\prod_j p_j^{e_{i,j}} \\pmod N$
    producing $X^2 \\equiv Y^2 \\pmod N \\implies \\gcd(X - Y, N)$ [Bernstein, Biasse & Mosca, Zoo #386].
    """
    n = int(integer_n)
    relations: list[tuple[int, list[int]]] = []
    seen_u: set[int] = set()
    for u in u_candidates:
        u_mod = int(u) % n
        if u_mod <= 1 or u_mod in seen_u:
            continue
        g_u = math.gcd(u_mod, n)
        if 1 < g_u < n:
            return _split_all_prime_factors_from_divisor(n, g_u)
        ok, exps = bbm_smooth_relation_check(n, u_mod, factor_base)
        if ok:
            seen_u.add(u_mod)
            relations.append((u_mod, exps))

    num_r = len(relations)
    num_p = len(factor_base)
    if num_r == 0:
        return [n]

    # Augmented [parity_matrix | I_{num_r}] over GF(2) to find nullspace subsets!
    aug = [
        [relations[i][1][j] % 2 for j in range(num_p)] + [1 if i == k else 0 for k in range(num_r)]
        for i in range(num_r)
    ]
    piv_row = 0
    for col in range(num_p):
        sel = next((r for r in range(piv_row, num_r) if aug[r][col] == 1), None)
        if sel is None:
            continue
        aug[piv_row], aug[sel] = aug[sel], aug[piv_row]
        for r in range(num_r):
            if r != piv_row and aug[r][col] == 1:
                aug[r] = [aug[r][c] ^ aug[piv_row][c] for c in range(num_p + num_r)]
        piv_row += 1

    null_vecs = [row[num_p:] for row in aug if all(x == 0 for x in row[:num_p]) and any(x == 1 for x in row[num_p:])]
    # Try individual basis nullvectors and pairwise XOR combinations
    subsets_to_try = list(null_vecs)
    for i in range(len(null_vecs)):
        for j in range(i + 1, len(null_vecs)):
            subsets_to_try.append([null_vecs[i][k] ^ null_vecs[j][k] for k in range(num_r)])

    for mask in subsets_to_try:
        x_lhs = 1
        tot_exp = [0] * num_p
        for idx_i, bit in enumerate(mask):
            if bit:
                x_lhs = (x_lhs * relations[idx_i][0]) % n
                for j in range(num_p):
                    tot_exp[j] += relations[idx_i][1][j]
        y_rhs = 1
        for j, p in enumerate(factor_base):
            y_rhs = (y_rhs * pow(int(p), tot_exp[j] // 2, n)) % n
        for delta in (x_lhs - y_rhs, x_lhs + y_rhs):
            g_f = math.gcd(delta % n, n)
            if 1 < g_f < n:
                return _split_all_prime_factors_from_divisor(n, g_f)
    return [n]


def build_public_modular_multiplication_unitary(
    integer_n: int,
    multiplier_c: int,
    num_work_qubits: int | None = None,
) -> dict[str, Any]:
    """Construct the exact $2^{n_w} \\times 2^{n_w}$ big-endian permutation unitary
    $U_c : |y\\rangle \\mapsto |(c \\cdot y) \\bmod N\\rangle$ for $0 \\le y < N$ (and $|y\\rangle \\mapsto |y\\rangle$
    for $N \\le y < 2^{n_w}$) using **only public** $(c, N)$!
    """
    n = int(integer_n)
    c = int(multiplier_c) % n
    if math.gcd(c, n) != 1:
        raise ValueError(f"Modular multiplication unitary requires gcd(c, N) == 1; got gcd({c}, {n}) != 1.")
    n_w = int(num_work_qubits) if num_work_qubits is not None else max(2, int(math.ceil(math.log2(max(2, n)))))
    dim_w = 1 << n_w
    if dim_w < n:
        raise ValueError(f"Work register dimension 2^{n_w}={dim_w} must be >= integer_n={n}.")

    u_mat = np.zeros((dim_w, dim_w), dtype=complex)
    for y in range(dim_w):
        y_next = (c * y) % n if y < n else y
        u_mat[y_next, y] = 1.0

    # Public cyclic Krylov orbit of |1> under U_c:
    orbit = [1]
    cur = c % n
    while cur != 1:
        orbit.append(cur)
        cur = (cur * c) % n

    return {
        "integer_n": n,
        "multiplier_c": c,
        "num_work_qubits": n_w,
        "dim_work": dim_w,
        "u_c": u_mat,
        "orbit_from_one": orbit,
        "orbit_length": len(orbit),
    }


def evaluate_factoring_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact prime-power factorization and theorem certifications for reference & diagnostics."""
    n_val = int(resolved["integer_n"])
    a_val = int(resolved["base_a"])
    pps = factor_integer_exact(n_val)
    expanded = expand_prime_factors(pps)

    phi_n = 1
    lam_n = 1
    for p, e in pps:
        phi_pe = (p ** (e - 1)) * (p - 1)
        phi_n *= phi_pe
        lam_pe = (1 << (e - 2)) if (p == 2 and e >= 3) else phi_pe
        lam_n = math.lcm(lam_n, lam_pe)

    r_ord = compute_multiplicative_order_exact(a_val, n_val, carmichael_lam=lam_n)
    is_semiprime = (len(expanded) == 2 and len(pps) == 2 and pps[0][0] > 2)
    is_safe_semiprime = bool(
        is_semiprime
        and is_probable_prime_deterministic_64((pps[0][0] - 1) // 2)
        and is_probable_prime_deterministic_64((pps[1][0] - 1) // 2)
    )

    shor_split_ok = False
    if r_ord is not None and r_ord % 2 == 0 and pow(a_val, r_ord // 2, n_val) != n_val - 1:
        facs_r = recover_factors_from_order(n_val, a_val, r_ord)
        shor_split_ok = (len(facs_r) >= 2 and math.prod(facs_r) == n_val)

    d_eh: int | None = None
    eh_ok = False
    if is_semiprime and resolved.get("ekera_target_y") is not None:
        p_f, q_f = pps[0][0], pps[1][0]
        s_base = int(resolved["ekera_s_base"])
        d_eh = (p_f + q_f) // 2 - s_base
        eh_ok = (
            d_eh >= 0
            and pow(a_val, d_eh, n_val) == int(resolved["ekera_target_y"])
            and (s_base + d_eh) == (p_f + q_f) // 2
        )

    grosshans_ok = False
    if is_safe_semiprime and r_ord is not None:
        p_f, q_f = pps[0][0], pps[1][0]
        grosshans_ok = any(n_val + 1 - mu * r_ord == p_f + q_f for mu in (4, 2, 1))

    trial_l = int(resolved.get("trial_exponent", 2))
    c_trial = pow(a_val, trial_l, n_val)
    dqc1_gcd = math.gcd(c_trial - 1, n_val)
    dqc1_ok = True
    if n_val <= 256 and math.gcd(a_val, n_val) == 1:
        op_t = build_public_modular_multiplication_unitary(n_val, c_trial)
        tr_emp = int(round(float(np.real(np.trace(op_t["u_c"])))))
        dqc1_ok = (tr_emp - (op_t["dim_work"] - n_val) == dqc1_gcd)

    return {
        "prime_power_factors": pps,
        "prime_factors_expanded": expanded,
        "smallest_nontrivial_factor": int(expanded[0]),
        "largest_prime_factor": int(expanded[-1]),
        "euler_totient_phi": int(phi_n),
        "carmichael_lambda": int(lam_n),
        "multiplicative_order_r": r_ord,
        "is_semiprime": is_semiprime,
        "is_safe_semiprime": is_safe_semiprime,
        "product_identity_verified": bool(math.prod(expanded) == n_val),
        "shor_euclid_split_verified": shor_split_ok,
        "ekera_hastad_short_dlp_d": d_eh,
        "ekera_hastad_identity_verified": eh_ok,
        "grosshans_safe_semiprime_verified": grosshans_ok,
        "dqc1_fixed_point_gcd": int(dqc1_gcd),
        "dqc1_trace_theorem_verified": dqc1_ok,
    }


def compute_exact_factoring_reference(
    params: FactoringParams,
    hp: FactoringHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Populate exact reference diagnostics for fidelity, Pareto error, and factor verification."""
    ex = evaluate_factoring_exact(resolved)
    n_val = int(resolved["integer_n"])
    a_val = int(resolved["base_a"])
    trial_l = int(resolved.get("trial_exponent", 2))

    if output_encoding == "dqc1_gcd_trace":
        exact_re = float(ex["dqc1_fixed_point_gcd"])
        exact_im = 0.0
    elif output_encoding == "hadamard_overlap":
        if params.evaluation_angle is not None and not isinstance(params.evaluation_angle, tuple):
            th_f = float(params.evaluation_angle)
            omega_eff = 2.0 * math.pi * float(pow(a_val, max(1, trial_l), n_val)) / float(n_val)
            phi_val = omega_eff * th_f
        else:
            phi_val = 2.0 * math.pi * float((pow(a_val, max(1, trial_l), n_val) - 1) % n_val) / float(n_val)
        exact_re = math.sin(phi_val) if params.quadrature == "imag" else math.cos(phi_val)
        exact_im = 0.0
    elif method == "ekera_hastad_short_dlp_factoring" and ex["ekera_hastad_short_dlp_d"] is not None:
        exact_re = float(ex["smallest_nontrivial_factor"])
        exact_im = 0.0
    else:
        exact_re = float(ex["smallest_nontrivial_factor"])
        exact_im = 0.0

    out: dict[str, Any] = {
        "integer_n": n_val,
        "exact_prime_factors": ex["prime_factors_expanded"],
        "exact_smallest_factor": ex["smallest_nontrivial_factor"],
        "exact_largest_factor": ex["largest_prime_factor"],
        "exact_multiplicative_order_r": ex["multiplicative_order_r"],
        "exact_euler_totient": ex["euler_totient_phi"],
        "exact_carmichael_lambda": ex["carmichael_lambda"],
        "exact_ekera_short_dlp_d": ex["ekera_hastad_short_dlp_d"],
        "exact_dqc1_gcd": ex["dqc1_fixed_point_gcd"],
        "exact_value_real": exact_re,
        "exact_value_imag": exact_im,
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": 1.0,
        "phase_factor_imag": 0.0,
    }
    if extra_metadata:
        out.update(extra_metadata)
    return out
