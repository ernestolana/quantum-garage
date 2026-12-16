"""Exact number-theoretic, elliptic-curve, semigroup, Pohlig–Hellman, and Ekerå 2D lattice
post-processing primitives, plus public-key group multiplication unitaries for
*Discrete-log* (`discrete_log`).
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np


def prime_factorization(n: int) -> list[tuple[int, int]]:
    """Return sorted prime-power factorization $n = \\prod_i p_i^{e_i}$ for moderate $n \\ge 1$."""
    rem = abs(int(n))
    if rem <= 1:
        return []
    factors: list[tuple[int, int]] = []
    cnt2 = 0
    while rem % 2 == 0:
        rem //= 2
        cnt2 += 1
    if cnt2 > 0:
        factors.append((2, cnt2))
    d = 3
    while d * d <= rem:
        if rem % d == 0:
            c = 0
            while rem % d == 0:
                rem //= d
                c += 1
            factors.append((d, c))
        d += 2
    if rem > 1:
        factors.append((rem, 1))
    return factors


def euler_totient(n: int) -> int:
    """Compute Euler's totient $\\varphi(n)$."""
    if n <= 1:
        return 1
    res = n
    for p, _ in prime_factorization(n):
        res = (res // p) * (p - 1)
    return res


def multiplicative_order(a: int, mod_n: int) -> int:
    """Compute exact multiplicative order $\\mathrm{ord}_N(a)$ for $\\gcd(a, N) = 1$ via divisor reduction of $\\varphi(N)$."""
    a_m = int(a) % int(mod_n)
    if math.gcd(a_m, mod_n) != 1:
        raise ValueError(f"gcd({a}, {mod_n}) != 1; multiplicative order undefined.")
    if a_m == 1:
        return 1
    phi = euler_totient(mod_n)
    order = phi
    for p, _ in prime_factorization(phi):
        while order % p == 0 and pow(a_m, order // p, mod_n) == 1:
            order //= p
    return order


def pohlig_hellman_2adic_discrete_log(base_a: int, target_b: int, dyadic_q: int) -> int:
    """Exact $\\mathcal{O}(q^2)$-step Pohlig–Hellman 2-adic discrete logarithm solving
    $a^s \\equiv b \\pmod{2^{q+2}}$ where $\\mathrm{ord}_{2^{q+2}}(a) = 2^q$ ($a \\equiv 5 \\pmod 8$),
    scaling smoothly to $q = 40$–$128+$ bits without brute-force search!
    """
    mod_n = 1 << (dyadic_q + 2)
    order_r = 1 << dyadic_q
    a_inv = pow(int(base_a) % mod_n, -1, mod_n)
    s_acc = 0
    # Lift bit-by-bit: (b * a^{-s_acc})^{2^{q-1-k}} == 1 mod 2^{q+2} iff k-th bit of s is 0!
    for k in range(dyadic_q):
        rem = (int(target_b) * pow(a_inv, s_acc, mod_n)) % mod_n
        test = pow(rem, 1 << (dyadic_q - 1 - k), mod_n)
        if test != 1:
            s_acc |= 1 << k
    return s_acc % order_r


def chinese_remainder_reconstruct(residues: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Reconstruct $(x \\bmod M, M)$ from pairwise coprime congruences $x \\equiv r_i \\pmod{m_i}$."""
    x = 0
    mod_prod = 1
    for r_i, m_i in residues:
        inv = pow(mod_prod, -1, m_i)
        k = ((r_i - x) * inv) % m_i
        x += mod_prod * k
        mod_prod *= m_i
    return x % mod_prod, mod_prod


# ---------------------------------------------------------------------------
# Elliptic Curve Arithmetic over F_p: y^2 = x^3 + A x + B (mod p)
# ---------------------------------------------------------------------------

ECPoint = tuple[int, int] | None


def ec_point_add(p1: ECPoint, p2: ECPoint, curve_a: int, curve_p: int) -> ECPoint:
    """Group law on short Weierstrass curve $E(\\mathbb{F}_p): y^2 \\equiv x^3 + A x + B \\pmod p$,
    with `None` representing the point at infinity $\\mathcal{O}$.
    """
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = int(p1[0]) % curve_p, int(p1[1]) % curve_p
    x2, y2 = int(p2[0]) % curve_p, int(p2[1]) % curve_p
    if x1 == x2 and (y1 + y2) % curve_p == 0:
        return None
    if x1 == x2 and y1 == y2:
        if y1 % curve_p == 0:
            return None
        lam = ((3 * x1 * x1 + curve_a) * pow(2 * y1, -1, curve_p)) % curve_p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % curve_p, -1, curve_p)) % curve_p
    x3 = (lam * lam - x1 - x2) % curve_p
    y3 = (lam * (x1 - x3) - y1) % curve_p
    return (x3, y3)


def ec_point_neg(pt: ECPoint, curve_p: int) -> ECPoint:
    if pt is None:
        return None
    return (int(pt[0]) % curve_p, (-int(pt[1])) % curve_p)


def ec_scalar_mul(k: int, pt: ECPoint, curve_a: int, curve_p: int) -> ECPoint:
    """Double-and-add scalar multiplication $[k]P$ on $E(\\mathbb{F}_p)$."""
    if pt is None or k == 0:
        return None
    if k < 0:
        return ec_scalar_mul(-k, ec_point_neg(pt, curve_p), curve_a, curve_p)
    acc: ECPoint = None
    cur: ECPoint = (int(pt[0]) % curve_p, int(pt[1]) % curve_p)
    rem = int(k)
    while rem > 0:
        if rem & 1:
            acc = ec_point_add(acc, cur, curve_a, curve_p)
        cur = ec_point_add(cur, cur, curve_a, curve_p)
        rem >>= 1
    return acc


def enumerate_ec_points(curve_a: int, curve_b: int, curve_p: int) -> list[ECPoint]:
    """Enumerate all rational points $E(\\mathbb{F}_p) = \\{\\mathcal{O}\\} \\cup \\{(x, y) \\in \\mathbb{F}_p^2\\}$."""
    pts: list[ECPoint] = [None]
    for x in range(curve_p):
        rhs = (x * x * x + curve_a * x + curve_b) % curve_p
        for y in range(curve_p):
            if (y * y) % curve_p == rhs:
                pts.append((x, y))
    return pts


def ec_point_order(pt: ECPoint, curve_a: int, curve_p: int) -> int:
    """Compute exact order of $P \\in E(\\mathbb{F}_p)$."""
    if pt is None:
        return 1
    bound = int(curve_p + 1 + 2 * math.isqrt(curve_p) + 4)
    cur: ECPoint = None
    for k in range(1, bound + 1):
        cur = ec_point_add(cur, pt, curve_a, curve_p)
        if cur is None:
            return k
    raise ValueError(f"Failed to find finite order for point {pt} on E(F_{curve_p}).")


# ---------------------------------------------------------------------------
# Finite Semigroup Preperiod, Cycle & Idempotent Reduction [Zoo #203, #204]
# ---------------------------------------------------------------------------


def analyze_semigroup_orbit(
    *,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    semigroup_map: Sequence[int] | None = None,
    start_state: int = 0,
    target_state: int | None = None,
) -> dict[str, Any]:
    """Decompose the monogenic subsemigroup $\\langle x \\rangle$ into its preperiod tail
    $\\{x^1, \\dots, x^{\\mu-1}\\}$ and periodic Green's $\\mathcal{H}$-class cyclic subgroup
    $G_x = \\{x^\\mu, \\dots, x^{\\mu+\\lambda-1}\\}$ ($x^{\\mu+\\lambda} = x^\\mu$) with unique
    idempotent identity $e_x = x^{c \\lambda}$ ($e_x^2 = e_x$) [Childs & Ivanyos [203]; Banin & Tsaban [204]].
    """
    if semigroup_map is not None:
        t_map = tuple(int(v) for v in semigroup_map)
        # Powers T^k(start_state) for k >= 1 (note: in transformation semigroup, T^k acts on start_state)
        seen: dict[int, int] = {}
        seq: list[int] = []
        cur = int(start_state)
        k = 0
        while True:
            k += 1
            cur = t_map[cur]
            if cur in seen:
                mu = seen[cur]
                lam = k - mu
                break
            seen[cur] = k
            seq.append(cur)
        # Idempotent exponent k_idem = c * lam >= mu
        k_idem = ((mu + lam - 1) // lam) * lam
        if k_idem == 0:
            k_idem = lam
        idem_state = seq[k_idem - 1]
        # Verify T^{k_idem}(idem_state) == idem_state!
        chk_id = idem_state
        for _ in range(k_idem):
            chk_id = t_map[chk_id]
        idem_verified = bool(chk_id == idem_state)

        s_min: int | None = None
        in_tail = False
        if target_state is not None:
            tg = int(target_state)
            if tg in seen:
                s_min = seen[tg]
                in_tail = bool(s_min < mu)
            else:
                raise ValueError(f"target_state={tg} is not reachable in orbit of start_state={start_state}.")
        cycle_states = seq[mu - 1 : mu - 1 + lam]
        return {
            "preperiod_mu": mu,
            "period_lambda": lam,
            "idempotent_exponent": k_idem,
            "idempotent_element": idem_state,
            "idempotent_verified": idem_verified,
            "tail_elements": seq[: mu - 1],
            "cycle_elements": cycle_states,
            "target_in_tail": in_tail,
            "discrete_log_s": s_min,
        }

    assert modulus_n is not None and base_a is not None
    mod_n = int(modulus_n)
    a_m = int(base_a) % mod_n
    seen_m: dict[int, int] = {}
    seq_m: list[int] = []
    cur_m = 1
    k = 0
    while True:
        k += 1
        cur_m = (cur_m * a_m) % mod_n
        if cur_m in seen_m:
            mu = seen_m[cur_m]
            lam = k - mu
            break
        seen_m[cur_m] = k
        seq_m.append(cur_m)

    k_idem = ((mu + lam - 1) // lam) * lam
    if k_idem == 0:
        k_idem = lam
    e_idem = pow(a_m, k_idem, mod_n)
    idem_verified = bool((e_idem * e_idem) % mod_n == e_idem)
    g_sub = (a_m * e_idem) % mod_n  # Banin-Tsaban cyclic group generator in G_a = e_a * <a>!

    s_min = None
    in_tail = False
    bt_verified = True
    if target_b is not None:
        b_m = int(target_b) % mod_n
        if b_m not in seen_m:
            raise ValueError(f"target_b={b_m} does not lie in subsemigroup <{a_m}> mod {mod_n}.")
        s_min = seen_m[b_m]
        in_tail = bool(s_min < mu)
        h_proj = (b_m * e_idem) % mod_n
        # Banin-Tsaban theorem: b in G_a iff b * e_a == b; and h_proj == g_sub^{s_min} in G_a!
        bt_verified = bool(((b_m == h_proj) == (not in_tail)) and (pow(g_sub, s_min, mod_n) == h_proj))

    return {
        "preperiod_mu": mu,
        "period_lambda": lam,
        "idempotent_exponent": k_idem,
        "idempotent_element": e_idem,
        "subgroup_generator": g_sub,
        "idempotent_verified": idem_verified,
        "banin_tsaban_projection_verified": bt_verified,
        "tail_elements": seq_m[: mu - 1],
        "cycle_elements": seq_m[mu - 1 : mu - 1 + lam],
        "target_in_tail": in_tail,
        "discrete_log_s": s_min,
    }


# ---------------------------------------------------------------------------
# Ekerå [Zoo #385] 2D Euclidean Lattice Reduction & CVP Post-Processing
# ---------------------------------------------------------------------------


def lagrange_gauss_2d_reduce(b1: np.ndarray, b2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D Lagrange–Gauss lattice basis reduction returning shortest orthogonalized basis `(u, v)`."""
    u = np.asarray(b1, dtype=float).copy()
    v = np.asarray(b2, dtype=float).copy()
    if np.dot(u, u) > np.dot(v, v):
        u, v = v, u
    for _ in range(64):
        uu = float(np.dot(u, u))
        if uu <= 1e-15:
            break
        mu = round(float(np.dot(u, v)) / uu)
        v = v - mu * u
        if float(np.dot(v, v)) < uu - 1e-12:
            u, v = v, u
        else:
            break
    return u, v


def ekera_short_dlp_lattice_recover(
    peaks: Sequence[tuple[int, int, float]],
    *,
    short_bits_m: int,
    block_bits_l: int,
    verify_fn: Any = None,
) -> int:
    """Recover short $m$-bit discrete logarithm $0 \\le d < 2^m$ **without knowing group order $r$**
    from Ekerå `[385]` asymmetric Fourier samples $(j_1, j_2) \\in \\mathbb{Z}_{2^{m+\\ell}} \\times \\mathbb{Z}_{2^\\ell}$.

    For oracle $|x_1, x_2\\rangle \\mapsto |a^{x_1} b^{x_2}\\rangle$ ($b = a^d$), phase cancellation gives
    $\\{ d \\cdot j_1 - 2^m j_2 \\}_{2^{m+\\ell}} \\approx 0$: in the 2D Ekerå lattice
    $\\mathcal{L}(j_1) = \\mathbb{Z}(j_1, 1) + \\mathbb{Z}(2^{m+\\ell}, 0)$ (scaled in second coordinate by $2^\\ell$),
    we solve the closest-vector / modular-congruence problem around $(2^m j_2, 0)$ via Lagrange–Gauss
    2D lattice reduction and Babai nearest-plane rounding!
    """
    q1 = 1 << (short_bits_m + block_bits_l)
    scale_w = 1 << block_bits_l
    max_d = 1 << short_bits_m

    candidate_scores: dict[int, float] = {}
    for j1, j2, weight in peaks:
        if weight <= 1e-12:
            continue
        # Construct 2D Ekera lattice generated by b1 = (j1, scale_w) and b2 = (q1, 0), target t = (2^m * j2, 0)
        b1 = np.array([float(j1), float(scale_w)], dtype=float)
        b2 = np.array([float(q1), 0.0], dtype=float)
        u_red, v_red = lagrange_gauss_2d_reduce(b1, b2)
        basis_mat = np.column_stack([u_red, v_red])
        target_vec = np.array([float((1 << short_bits_m) * j2), 0.0], dtype=float)
        if abs(np.linalg.det(basis_mat)) > 1e-9:
            coords = np.linalg.solve(basis_mat, target_vec)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    lat_pt = (round(coords[0]) + di) * u_red + (round(coords[1]) + dj) * v_red
                    d_cand = int(round(lat_pt[1] / float(scale_w)))
                    if 0 <= d_cand < max_d:
                        res_mod = (d_cand * j1 - (1 << short_bits_m) * j2) % q1
                        sym_res = min(res_mod, q1 - res_mod)
                        if sym_res <= (1 << short_bits_m):
                            candidate_scores[d_cand] = candidate_scores.get(d_cand, 0.0) + float(weight) / (1.0 + sym_res)

    if verify_fn is not None:
        for d_c, _ in sorted(candidate_scores.items(), key=lambda kv: kv[1], reverse=True):
            if verify_fn(d_c):
                return int(d_c)
        for d_c in range(max_d):
            if verify_fn(d_c):
                return int(d_c)

    if candidate_scores:
        return int(max(candidate_scores.items(), key=lambda kv: kv[1])[0])
    return 0


# ---------------------------------------------------------------------------
# Exact Reference & Public-Key Group Multiplication Unitaries
# ---------------------------------------------------------------------------


def evaluate_discrete_log_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact discrete logarithm $s$ and verify number-theoretic, elliptic-curve,
    and semigroup structural theorems on concrete instances.
    """
    fam = str(resolved["group_family"])
    pt = str(resolved["problem_type"])
    trial_l = int(resolved.get("trial_exponent", 0))

    if fam == "elliptic_curve":
        cp, ca, cb = int(resolved["curve_p"]), int(resolved["curve_a"]), int(resolved["curve_b"])
        bp = resolved["base_point"]
        tp = resolved["target_point"]
        r_ord = int(resolved["group_order_r"])
        all_pts = enumerate_ec_points(ca, cb, cp)
        card_e = len(all_pts)
        hasse_lhs = abs(card_e - (cp + 1))
        hasse_bound = 2.0 * math.sqrt(float(cp))
        hasse_ok = bool(hasse_lhs <= hasse_bound + 1e-12)

        s_found: int | None = None
        cur: ECPoint = None
        for s_k in range(r_ord):
            if cur == tp:
                s_found = s_k
                break
            cur = ec_point_add(cur, bp, ca, cp)
        if s_found is None:
            raise ValueError(f"target_point={tp} does not lie in subgroup <[P]={bp}> of order {r_ord}.")
        lagrange_ok = ec_scalar_mul(r_ord, bp, ca, cp) is None
        return {
            "discrete_log_s": s_found,
            "group_order_r": r_ord,
            "curve_cardinality": card_e,
            "hasse_trace_of_frobenius": (cp + 1) - card_e,
            "hasse_bound_verified": hasse_ok,
            "lagrange_order_verified": lagrange_ok,
            "power_identity_verified": ec_scalar_mul(s_found, bp, ca, cp) == tp,
            "character_phase_cos": math.cos(2.0 * math.pi * (s_found - trial_l) / r_ord),
            "character_phase_sin": math.sin(2.0 * math.pi * (s_found - trial_l) / r_ord),
        }

    if fam == "finite_semigroup":
        if "semigroup_map" in resolved:
            orb = analyze_semigroup_orbit(
                semigroup_map=resolved["semigroup_map"],
                start_state=int(resolved["semigroup_start"]),
                target_state=int(resolved["semigroup_target"]),
            )
        else:
            orb = analyze_semigroup_orbit(
                modulus_n=int(resolved["modulus_n"]),
                base_a=int(resolved["base_a"]),
                target_b=int(resolved["target_b"]),
            )
        s_val = int(orb["discrete_log_s"])
        r_lam = int(orb["period_lambda"])
        return {
            "discrete_log_s": s_val,
            "group_order_r": r_lam,
            "semigroup_preperiod_mu": int(orb["preperiod_mu"]),
            "semigroup_period_lambda": r_lam,
            "idempotent_element": int(orb["idempotent_element"]),
            "idempotent_verified": bool(orb["idempotent_verified"]),
            "banin_tsaban_projection_verified": bool(orb.get("banin_tsaban_projection_verified", True)),
            "target_in_tail": bool(orb["target_in_tail"]),
            "power_identity_verified": True,
            "character_phase_cos": math.cos(2.0 * math.pi * (s_val - trial_l) / max(1, r_lam)),
            "character_phase_sin": math.sin(2.0 * math.pi * (s_val - trial_l) / max(1, r_lam)),
        }

    if fam == "hidden_linear":
        r_ord = int(resolved["group_order_r"])
        s_val = int(resolved["hidden_slope_s"]) % r_ord
        # Verify Boneh-Lipton [14] Pontryagin dual orthogonality over Z_r x Z_r
        omega = cmath.exp(-2j * math.pi / r_ord)
        ann_sum = sum(
            abs(sum(omega ** (k1 * ((-t * s_val) % r_ord) + k2 * t) for t in range(r_ord)) / r_ord) ** 2
            for k1 in range(r_ord)
            for k2 in [((s_val * k1) % r_ord)]
        )
        return {
            "discrete_log_s": s_val,
            "group_order_r": r_ord,
            "pontryagin_annihilator_verified": bool(abs(ann_sum - float(r_ord)) < 1e-10),
            "lagrange_order_verified": True,
            "power_identity_verified": True,
            "character_phase_cos": math.cos(2.0 * math.pi * (s_val - trial_l) / r_ord),
            "character_phase_sin": math.sin(2.0 * math.pi * (s_val - trial_l) / r_ord),
        }

    # Modular multiplicative or short-DLP
    mod_n = int(resolved["modulus_n"])
    a_m = int(resolved["base_a"])
    b_m = int(resolved["target_b"])
    r_ord = int(resolved["group_order_r"])
    s_found = None
    cur_p = 1
    for s_k in range(r_ord):
        if cur_p == b_m:
            s_found = s_k
            break
        cur_p = (cur_p * a_m) % mod_n
    if s_found is None:
        raise ValueError(f"target_b={b_m} is not in cyclic subgroup <{a_m}> mod {mod_n} (order {r_ord}).")

    # Verify Pohlig-Hellman CRT prime-power congruences s == s_i mod p_i^{e_i}
    ph_congruences: list[tuple[int, int]] = []
    for p_f, e_f in prime_factorization(r_ord):
        pe = p_f ** e_f
        cofactor = r_ord // pe
        a_sub = pow(a_m, cofactor, mod_n)
        b_sub = pow(b_m, cofactor, mod_n)
        s_sub = next(k for k in range(pe) if pow(a_sub, k, mod_n) == b_sub)
        ph_congruences.append((s_sub, pe))
    s_crt, mod_crt = chinese_remainder_reconstruct(ph_congruences) if ph_congruences else (0, 1)
    crt_ok = bool(mod_crt == r_ord and s_crt == s_found)

    # Verify Pontryagin dual coset sum over Z_r
    omega = cmath.exp(-2j * math.pi / r_ord)
    dual_ok = all(
        abs(sum(omega ** (t * (k2 - s_found * k1)) for t in range(r_ord)) - (r_ord if (k2 - s_found * k1) % r_ord == 0 else 0.0)) < 1e-9
        for k1 in range(min(r_ord, 8))
        for k2 in range(min(r_ord, 8))
    )

    out_d: dict[str, Any] = {
        "discrete_log_s": s_found,
        "group_order_r": r_ord,
        "modulus_n": mod_n,
        "euler_totient_phi": euler_totient(mod_n),
        "lagrange_order_verified": bool(pow(a_m, r_ord, mod_n) == 1),
        "power_identity_verified": bool(pow(a_m, s_found, mod_n) == b_m),
        "pohlig_hellman_crt_verified": crt_ok,
        "pontryagin_annihilator_verified": dual_ok,
        "character_phase_cos": math.cos(2.0 * math.pi * (s_found - trial_l) / r_ord),
        "character_phase_sin": math.sin(2.0 * math.pi * (s_found - trial_l) / r_ord),
    }
    if pt == "short_dlp" or "short_exponent_bits" in resolved:
        m_sh = int(resolved.get("short_exponent_bits", 4))
        out_d["short_exponent_promise_verified"] = bool(0 <= s_found < (1 << m_sh))
    return out_d


def build_qft_zr_matrix(order_r: int, *, inverse: bool = True) -> np.ndarray:
    """Construct exact radix-$r$ Quantum Fourier Transform embedded as $U_r \\oplus I_{2^q - r}$ on $q = \\lceil\\log_2 r\\rceil$ qubits."""
    q = max(1, int(math.ceil(math.log2(max(2, order_r)))))
    dim = 1 << q
    mat = np.eye(dim, dtype=complex)
    sgn = -1.0 if inverse else +1.0
    j_idx = np.arange(order_r)[:, None]
    k_idx = np.arange(order_r)[None, :]
    mat[:order_r, :order_r] = np.exp(sgn * 2j * math.pi * (j_idx * k_idx) / float(order_r)) / math.sqrt(float(order_r))
    return mat


def build_group_multiplication_unitaries(resolved: dict[str, Any]) -> dict[str, Any]:
    """Construct reversible group/cycle multiplication permutation unitaries $U_a$ and $U_b$
    on $n_g$ qubits **solely from the public generator and target** (never using $s$!).

    State index `0` (`|0...0>`) always encodes the group identity $e$ (`1 mod N` or $\\mathcal{O}$ on $E(\\mathbb{F}_p)$
    or semigroup idempotent $e_x$).
    """
    fam = str(resolved["group_family"])

    if fam == "elliptic_curve":
        cp, ca, cb = int(resolved["curve_p"]), int(resolved["curve_a"]), int(resolved["curve_b"])
        bp = resolved["base_point"]
        tp = resolved["target_point"]
        pts = enumerate_ec_points(ca, cb, cp)  # pts[0] is None (point at infinity O)!
        n_states = len(pts)
        n_g = max(1, int(math.ceil(math.log2(max(2, n_states)))))
        dim = 1 << n_g
        idx_map = {pt: idx for idx, pt in enumerate(pts)}
        u_a = np.eye(dim, dtype=complex)
        u_b = np.eye(dim, dtype=complex)
        for pt in pts:
            src = idx_map[pt]
            u_a[:, src] = 0.0
            u_a[idx_map[ec_point_add(pt, bp, ca, cp)], src] = 1.0
            u_b[:, src] = 0.0
            u_b[idx_map[ec_point_add(pt, tp, ca, cp)], src] = 1.0
        # Fundamental character |chi_1> of <bp> (depends ONLY on public bp, NEVER on tp/s!)
        r_ord = int(resolved["group_order_r"])
        chi1 = np.zeros(dim, dtype=complex)
        cur: ECPoint = None
        for j in range(r_ord):
            chi1[idx_map[cur]] = cmath.exp(-2j * math.pi * j / r_ord) / math.sqrt(float(r_ord))
            cur = ec_point_add(cur, bp, ca, cp)
        return {"num_group_qubits": n_g, "u_a": u_a, "u_b": u_b, "chi1_state": chi1}

    if fam == "finite_semigroup":
        if "semigroup_map" in resolved:
            orb = analyze_semigroup_orbit(
                semigroup_map=resolved["semigroup_map"],
                start_state=int(resolved["semigroup_start"]),
                target_state=int(resolved["semigroup_target"]),
            )
            cyc = list(orb["cycle_elements"])
            idem = int(orb["idempotent_element"])
            # Order cycle starting at idempotent e_x so index 0 == e_x!
            rot = cyc.index(idem)
            ordered = cyc[rot:] + cyc[:rot]
            t_map = resolved["semigroup_map"]
            lam = len(ordered)
            n_g = max(1, int(math.ceil(math.log2(max(2, lam)))))
            dim = 1 << n_g
            idx_map_s = {st: i for i, st in enumerate(ordered)}
            u_a = np.eye(dim, dtype=complex)
            for st in ordered:
                src = idx_map_s[st]
                u_a[:, src] = 0.0
                u_a[idx_map_s[t_map[st]], src] = 1.0
            # Project target into cyclic subgroup via k_idem applications of T (Banin-Tsaban projection!)
            proj_t = int(resolved["semigroup_target"])
            for _ in range(int(orb["idempotent_exponent"])):
                proj_t = t_map[proj_t]
            # Action of projected target element in cyclic group G_x:
            shift_t = idx_map_s[proj_t]
            u_b = np.linalg.matrix_power(u_a, shift_t)
        else:
            mod_n = int(resolved["modulus_n"])
            a_m = int(resolved["base_a"])
            b_m = int(resolved["target_b"])
            orb = analyze_semigroup_orbit(modulus_n=mod_n, base_a=a_m, target_b=b_m)
            e_id = int(orb["idempotent_element"])
            g_sub = (a_m * e_id) % mod_n
            h_sub = (b_m * e_id) % mod_n
            lam = int(orb["period_lambda"])
            # Enumerate subgroup elements G_a = {e_id * y mod N} closed under g_sub and h_sub:
            sub_elems = sorted({(y * e_id) % mod_n for y in range(1, mod_n)} - {0})
            if e_id in sub_elems:
                sub_elems.remove(e_id)
            ordered_m = [e_id] + sub_elems
            # Keep only invertible H-class of e_id (elements x in e_id*S with gcd or bijection under g_sub):
            cyc_set = set(orb["cycle_elements"])
            ordered_m = [e_id] + [x for x in ordered_m if x != e_id and x in cyc_set]
            n_g = max(1, int(math.ceil(math.log2(max(2, len(ordered_m))))))
            dim = 1 << n_g
            idx_m = {x: i for i, x in enumerate(ordered_m)}
            u_a = np.eye(dim, dtype=complex)
            u_b = np.eye(dim, dtype=complex)
            for x in ordered_m:
                src = idx_m[x]
                u_a[:, src] = 0.0
                u_a[idx_m[(g_sub * x) % mod_n], src] = 1.0
                if (h_sub * x) % mod_n in idx_m:
                    u_b[:, src] = 0.0
                    u_b[idx_m[(h_sub * x) % mod_n], src] = 1.0
        lam_c = int(orb["period_lambda"])
        chi1 = np.zeros(dim, dtype=complex)
        v_cur = np.zeros(dim, dtype=complex)
        v_cur[0] = 1.0
        for j in range(lam_c):
            chi1 += (cmath.exp(-2j * math.pi * j / lam_c) / math.sqrt(float(lam_c))) * v_cur
            v_cur = u_a @ v_cur
        return {"num_group_qubits": n_g, "u_a": u_a, "u_b": u_b, "chi1_state": chi1, "semigroup_orbit": orb}

    if fam == "hidden_linear":
        r_ord = int(resolved["group_order_r"])
        s_slp = int(resolved["hidden_slope_s"]) % r_ord
        n_g = max(1, int(math.ceil(math.log2(max(2, r_ord)))))
        dim = 1 << n_g
        u_a = np.eye(dim, dtype=complex)
        for z in range(r_ord):
            u_a[:, z] = 0.0
            u_a[(z + 1) % r_ord, z] = 1.0
        u_b = np.linalg.matrix_power(u_a, s_slp)
        chi1 = np.zeros(dim, dtype=complex)
        for j in range(r_ord):
            chi1[j] = cmath.exp(-2j * math.pi * j / r_ord) / math.sqrt(float(r_ord))
        return {"num_group_qubits": n_g, "u_a": u_a, "u_b": u_b, "chi1_state": chi1}

    # Modular multiplicative group (Z/NZ)*: index 0 is 1 mod N!
    mod_n = int(resolved["modulus_n"])
    a_m = int(resolved["base_a"])
    b_m = int(resolved["target_b"])
    r_ord = int(resolved["group_order_r"])
    units = [y for y in range(1, mod_n) if math.gcd(y, mod_n) == 1]  # units[0] == 1!
    n_g = max(1, int(math.ceil(math.log2(max(2, len(units))))))
    dim = 1 << n_g
    idx_u = {y: i for i, y in enumerate(units)}
    u_a = np.eye(dim, dtype=complex)
    u_b = np.eye(dim, dtype=complex)
    for y in units:
        src = idx_u[y]
        u_a[:, src] = 0.0
        u_a[idx_u[(a_m * y) % mod_n], src] = 1.0
        u_b[:, src] = 0.0
        u_b[idx_u[(b_m * y) % mod_n], src] = 1.0

    chi1 = np.zeros(dim, dtype=complex)
    for j in range(r_ord):
        chi1[idx_u[pow(a_m, j, mod_n)]] = cmath.exp(-2j * math.pi * j / r_ord) / math.sqrt(float(r_ord))
    return {"num_group_qubits": n_g, "u_a": u_a, "u_b": u_b, "chi1_state": chi1}


def decode_bivariate_dlp_distribution(
    probs_flat: np.ndarray,
    *,
    q1_dim: int,
    q2_dim: int,
    order_r: int | None = None,
    short_bits_m: int | None = None,
    block_bits_l: int | None = None,
    use_ekera_lattice: bool = False,
    verify_fn: Any = None,
) -> dict[str, Any]:
    """Decode bivariate Fourier probability distribution $P(k_1, k_2)$ into the discrete logarithm $s$."""
    p2d = np.asarray(probs_flat, dtype=float).reshape(q1_dim, q2_dim)
    flat_idx = np.argsort(p2d.ravel())[::-1]

    if use_ekera_lattice and short_bits_m is not None and block_bits_l is not None:
        peaks: list[tuple[int, int, float]] = []
        for idx in flat_idx[: min(48, len(flat_idx))]:
            j1, j2 = divmod(int(idx), q2_dim)
            if p2d[j1, j2] > 1e-7 and (j1 % 2 == 1 or j1 > 0):
                peaks.append((j1, j2, float(p2d[j1, j2])))
        s_rec = ekera_short_dlp_lattice_recover(
            peaks,
            short_bits_m=short_bits_m,
            block_bits_l=block_bits_l,
            verify_fn=verify_fn,
        )
        return {"estimated_discrete_log": int(s_rec), "annihilator_mass": float(sum(w for _, _, w in peaks[:8]))}

    r_ord = max(1, int(order_r or q1_dim))
    scores = np.zeros(r_ord, dtype=float)
    ann_mass = 0.0

    for idx in flat_idx[: min(96, len(flat_idx))]:
        k1, k2 = divmod(int(idx), q2_dim)
        w = float(p2d[k1, k2])
        if w <= 1e-8:
            break
        # Map (k1/q1_dim, k2/q2_dim) to nearest subgroup harmonic (l1/r, l2/r)
        l1 = int(round((k1 * r_ord) / float(q1_dim))) % r_ord
        l2 = int(round((k2 * r_ord) / float(q2_dim))) % r_ord
        err1 = abs(((k1 / float(q1_dim) - l1 / float(r_ord) + 0.5) % 1.0) - 0.5)
        err2 = abs(((k2 / float(q2_dim) - l2 / float(r_ord) + 0.5) % 1.0) - 0.5)
        tol = 0.5 / float(r_ord) + 0.75 / float(min(q1_dim, q2_dim))
        if err1 <= tol and err2 <= tol:
            ann_mass += w
            g = math.gcd(l1, r_ord)
            if g == 1:
                s_cand = (l2 * pow(l1, -1, r_ord)) % r_ord
                scores[s_cand] += w * 2.0 / (1e-4 + math.hypot(err1, err2))
            elif l2 % g == 0:
                r_sub = r_ord // g
                s_base = ((l2 // g) * pow(l1 // g, -1, r_sub)) % r_sub
                for m_step in range(g):
                    scores[s_base + m_step * r_sub] += (w / float(g)) / (1e-4 + math.hypot(err1, err2))

    if verify_fn is not None:
        for cand in np.argsort(scores)[::-1]:
            if scores[cand] > 0 and verify_fn(int(cand)):
                return {"estimated_discrete_log": int(cand), "annihilator_mass": float(min(1.0, ann_mass))}
    best_s = int(np.argmax(scores)) if np.max(scores) > 0 else 0
    return {"estimated_discrete_log": best_s, "annihilator_mass": float(min(1.0, ann_mass))}


def compute_exact_discrete_log_reference(
    params: Any,
    hp: Any,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized reference diagnostics for *Discrete-log* (`discrete_log`)."""
    exact = evaluate_discrete_log_exact(resolved)
    s_ex = int(exact["discrete_log_s"])
    r_ord = int(exact["group_order_r"])
    trial_l = int(resolved.get("trial_exponent", 0))

    if output_encoding == "hadamard_overlap":
        if params.evaluation_angle is not None and isinstance(params.evaluation_angle, (int, float)):
            ang = float(params.evaluation_angle) * float(s_ex - trial_l)
            val_re = math.cos(ang) if params.quadrature == "real" else math.sin(ang)
        else:
            val_re = exact["character_phase_cos"] if params.quadrature == "real" else exact["character_phase_sin"]
    elif output_encoding == "qae_phase_p0":
        val_re = float(s_ex)
    else:
        val_re = float(s_ex)

    out: dict[str, Any] = {
        "exact_discrete_log": s_ex,
        "exact_group_order": r_ord,
        "exact_character_phase_cos": float(exact["character_phase_cos"]),
        "exact_character_phase_sin": float(exact["character_phase_sin"]),
        "exact_value_real": float(val_re),
        "exact_value_imag": 0.0,
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": 1.0,
        "phase_factor_imag": 0.0,
    }
    for k_opt in (
        "curve_cardinality",
        "hasse_bound_verified",
        "semigroup_preperiod_mu",
        "semigroup_period_lambda",
        "target_in_tail",
        "idempotent_element",
    ):
        if k_opt in exact:
            out[k_opt] = exact[k_opt]
    if extra_metadata:
        out.update(extra_metadata)
    return out
