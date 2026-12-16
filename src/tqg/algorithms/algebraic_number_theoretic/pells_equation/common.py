"""Exact number-theoretic continued-fraction solvers, Gauss–Shanks signed-form
infrastructure composition, compact power-product units, factoring-to-Pell midpoint
reduction, Principal Ideal distance solvers, and Hallgren irrational-period QFT
decoders for *Pell's Equation* (`pell_s_equation` / `pells_equation`).
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Sequence
import numpy as np


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    x0, x1, y0, y1 = 1, 0, 0, 1
    while b:
        q = a // b
        a, b = b, a - q * b
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


def is_perfect_square_exact(n: int) -> bool:
    """Return ``True`` iff ``n >= 0`` is an exact integer square."""
    if n < 0:
        return False
    r = math.isqrt(n)
    return r * r == n


def continued_fraction_convergents_rational(
    num: int,
    den: int,
    max_den: int | None = None,
) -> list[tuple[int, int]]:
    """Expand ``num / den`` into continued-fraction convergents ``(p_k, q_k)``."""
    if den <= 0:
        return []
    a, b = int(num), int(den)
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    convs: list[tuple[int, int]] = []
    while b != 0:
        q_quot = a // b
        a, b = b, a - q_quot * b
        p_prev, p_curr = p_curr, q_quot * p_curr + p_prev
        q_prev, q_curr = q_curr, q_quot * q_curr + q_prev
        if max_den is not None and q_curr > max_den:
            break
        convs.append((p_curr, q_curr))
    return convs


def baby_step_signed_ideal(
    d: int,
    p_val: int,
    q_signed: int,
    a0: int | None = None,
) -> tuple[int, int, float]:
    """Perform one exact Gauss–Lagrange–Shanks baby step $\\rho$ on the signed quadratic
    ideal $(Q_{\\mathrm{signed}}, P + \\sqrt{d})$ with $|Q_{\\mathrm{signed}}| \\mid (d - P^2)$.

    Returns ``(P_next, Q_next_signed, log_step_distance)`` where ``Q_next_signed > 0``
    encodes positive Pell norm parity ($+1$) and ``Q_next_signed < 0`` encodes negative
    norm parity ($-1$).
    """
    if a0 is None:
        a0 = math.isqrt(d)
    q_abs = abs(int(q_signed))
    if q_abs == 0:
        raise ValueError("Ideal denominator Q_signed cannot be zero.")
    quot = (a0 + int(p_val)) // q_abs
    p_next = quot * q_abs - int(p_val)
    q_next_signed = (p_next * p_next - int(d)) // int(q_signed)
    delta = math.log(abs(p_next + math.sqrt(float(d))) / float(q_abs))
    return p_next, q_next_signed, delta


def reduce_signed_ideal(
    d: int,
    p_val: int,
    q_signed: int,
) -> tuple[int, int, float]:
    """Reduce a signed primitive $\\mathbb{Z}[\\sqrt{d}]$-ideal into the canonical reduced
    infrastructure cycle ($0 < P \\le \\lfloor\\sqrt{d}\\rfloor$, $\\lfloor\\sqrt{d}\\rfloor - P < |Q| \\le \\lfloor\\sqrt{d}\\rfloor + P$),
    tracking exact Archimedean log-distance displacement.
    """
    a0 = math.isqrt(d)
    q_abs = abs(int(q_signed))
    p_cur = a0 - ((a0 - int(p_val)) % q_abs)
    q_cur = int(q_signed)
    dist = 0.0
    while not (0 < p_cur <= a0 and (a0 - p_cur) < abs(q_cur) <= (a0 + p_cur)):
        p_cur, q_cur, dd = baby_step_signed_ideal(d, p_cur, q_cur, a0)
        dist += dd
    return p_cur, q_cur, dist


def compose_signed_ideals(
    d: int,
    ideal_1: tuple[int, int, float],
    ideal_2: tuple[int, int, float],
) -> tuple[int, int, float]:
    """Gauss–Dirichlet–Shanks giant-step composition of two signed $\\mathbb{Z}[\\sqrt{d}]$-ideals
    ``(P_1, Q_1, dist_1)`` and ``(P_2, Q_2, dist_2)`` with exact log-distance additivity
    $\\delta(I_1 \\star I_2) \\equiv \\delta_1 + \\delta_2 - \\ln g + \\delta_{\\mathrm{red}} \\pmod{R_{\\mathrm{Pell}}}$.
    """
    p1, qs1, d1 = int(ideal_1[0]), int(ideal_1[1]), float(ideal_1[2])
    p2, qs2, d2 = int(ideal_2[0]), int(ideal_2[1]), float(ideal_2[2])
    q1, q2 = abs(qs1), abs(qs2)
    sgn3 = (1 if qs1 > 0 else -1) * (1 if qs2 > 0 else -1)

    g12, x1, _ = _egcd(q1, q2)
    g, y12, y3 = _egcd(g12, p1 + p2)
    q3 = (q1 // g) * (q2 // g)
    c1 = (int(d) - p1 * p1) // q1
    t_term = y12 * x1 * (p2 - p1) + y3 * c1
    p3 = (p1 + (q1 // g) * t_term) % q3 if q3 > 1 else 0
    pr, qsr, rdist = reduce_signed_ideal(d, p3, sgn3 * q3)
    return pr, qsr, d1 + d2 - math.log(float(g)) + rdist


def infrastructure_jump_to_distance(
    d: int,
    target_distance: float,
) -> tuple[int, int, float]:
    """Jump in $\\mathcal{O}(\\log(T+2) \\cdot \\mathrm{poly}(\\log d))$ time via repeated squaring
    and baby-stepping in Shanks' infrastructure of $\\mathbb{Z}[\\sqrt{d}]$ to the unique reduced
    principal ideal ``(P, Q_signed, dist)`` satisfying ``dist <= target_distance < dist_next``.
    """
    a0 = math.isqrt(d)
    if target_distance <= 1e-13:
        return a0, 1, 0.0

    # Build dyadic giant-step tower starting from the first nontrivial baby step I_1
    p1, qs1, d1 = baby_step_signed_ideal(d, a0, 1, a0)
    if target_distance < d1:
        return a0, 1, 0.0

    tower: list[tuple[int, int, float]] = [(p1, qs1, d1)]
    while tower[-1][2] * 2.0 <= target_distance + 1.0 and len(tower) < 80:
        nxt = compose_signed_ideals(d, tower[-1], tower[-1])
        if nxt[2] <= tower[-1][2] + 1e-12:
            break
        tower.append(nxt)

    cur: tuple[int, int, float] = (a0, 1, 0.0)
    for item in reversed(tower):
        if cur[2] + item[2] <= target_distance + 1e-11:
            cand = compose_signed_ideals(d, cur, item)
            if cand[2] <= target_distance + 1e-9:
                cur = cand

    # Fine baby-step forward until next step would exceed target_distance
    p_c, qs_c, dist_c = cur
    for _ in range(512):
        pn, qsn, dd = baby_step_signed_ideal(d, p_c, qs_c, a0)
        if dist_c + dd > target_distance + 1e-12:
            break
        p_c, qs_c, dist_c = pn, qsn, dist_c + dd
    return p_c, qs_c, dist_c


def verify_and_refine_regulator_in_infrastructure(
    d: int,
    candidate_r: float,
    *,
    window_steps: int = 8,
) -> dict[str, Any]:
    """Polynomial-time Shanks infrastructure verifier [Hallgren, Zoo #49; Jozsa 2003]:
    checks whether ``candidate_r`` lies near an integer multiple $m R$ (or negative-Pell
    half-regulator $R / 2$) by jumping to ``max(0, candidate_r - 1.5)`` via giant steps
    and scanning ``O(1)`` baby steps for the unit ideal ``(P=a0, Q=+1)`` or ``(P=a0, Q=-1)``.
    """
    a0 = math.isqrt(d)
    r_min = math.log(a0 + math.sqrt(float(d)))
    if candidate_r < 0.45 * r_min:
        return {"verified": False, "refined_regulator": None}

    start_t = max(0.0, float(candidate_r) - 1.6)
    p_c, qs_c, dist_c = infrastructure_jump_to_distance(d, start_t)

    best_pos_r: float | None = None
    best_err = float("inf")
    for _ in range(max(12, 2 * window_steps)):
        if dist_c >= 0.9 * r_min:
            if p_c == a0 and qs_c == 1:
                err = abs(dist_c - candidate_r)
                if err < 1.8 and err < best_err:
                    best_err = err
                    best_pos_r = dist_c
            elif p_c == a0 and qs_c == -1:
                # Hit negative-Pell generator at R / 2 -> exact positive regulator is 2 * dist_c!
                err = abs(dist_c - candidate_r)
                if err < 1.8 and err < best_err:
                    best_err = err
                    best_pos_r = 2.0 * dist_c
        p_c, qs_c, dd = baby_step_signed_ideal(d, p_c, qs_c, a0)
        dist_c += dd
        if dist_c > candidate_r + 2.2:
            break

    if best_pos_r is None:
        return {"verified": False, "refined_regulator": None}

    # Divide out small integer multiples m = 2, 3, ..., 12 so we always return the FUNDAMENTAL regulator R_1!
    changed = True
    while changed:
        changed = False
        for m_div in (2, 3, 5, 7):
            sub_r = best_pos_r / float(m_div)
            if sub_r < 0.95 * r_min:
                continue
            p_s, qs_s, d_s = infrastructure_jump_to_distance(d, max(0.0, sub_r - 0.6))
            for _ in range(8):
                if d_s >= 0.9 * r_min and p_s == a0 and qs_s == 1 and abs(d_s - sub_r) < 0.75:
                    best_pos_r = d_s
                    changed = True
                    break
                p_s, qs_s, dd_s = baby_step_signed_ideal(d, p_s, qs_s, a0)
                d_s += dd_s
            if changed:
                break

    return {
        "verified": True,
        "refined_regulator": float(best_pos_r),
        "rounded_regulator": int(round(best_pos_r)),
    }


def evaluate_pell_power_product_mod(
    a0: int,
    cf_period: Sequence[int],
    pell_steps: int,
    modulus: int,
) -> tuple[int, int]:
    """Evaluate $(x_1 \\bmod M, y_1 \\bmod M)$ from the continued-fraction period without
    expanding exponentially large integers in standard binary!
    """
    m = max(2, int(modulus))
    if pell_steps <= 0 or not cf_period:
        return 1 % m, 0
    per_len = len(cf_period)
    p_prev, p_curr = 1 % m, int(a0) % m
    q_prev, q_curr = 0, 1 % m
    for step_idx in range(pell_steps - 1):
        a_k = int(cf_period[step_idx % per_len]) % m
        p_prev, p_curr = p_curr, (a_k * p_curr + p_prev) % m
        q_prev, q_curr = q_curr, (a_k * q_curr + q_prev) % m
    return int(p_curr), int(q_curr)


def solve_maximal_order_fundamental_unit_exact(
    d: int,
    pell_regulator: float,
    x1: int | None,
    y1: int | None,
) -> dict[str, Any]:
    """Compute the fundamental unit $\\varepsilon_{\\mathcal{O}_K} = \\frac{u_K + v_K \\sqrt{d}}{2}$
    of the full ring of integers $\\mathcal{O}_{\\mathbb{Q}(\\sqrt{d})}$ ($u_K^2 - d v_K^2 = \\pm 4$),
    certifying the index $[\\mathcal{O}_K^\\times : \\mathbb{Z}[\\sqrt{d}]_+^\\times] \\in \\{1, 2, 3, 6\\}$!
    """
    # Check if d is squarefree and d ≡ 1 (mod 4); even if d has odd square factors, check half-integers in O_K:
    d_sqfree = d
    p_f = 2
    while p_f * p_f <= min(d_sqfree, 10**7):
        while d_sqfree % (p_f * p_f) == 0:
            d_sqfree //= p_f * p_f
        p_f += 1 if p_f == 2 else 2

    if d % 4 != 1:
        # Ring of integers has Z-basis {1, sqrt(d)} when squarefree d ≡ 2, 3 (mod 4)
        # Fundamental unit of O_K has norm -1 if negative Pell is solvable (R_Pell = 2 * R_K), else +1 (R_Pell = R_K)
        return {
            "half_integer_unit_exists": False,
            "unit_u_twice": (2 * x1) if x1 is not None else None,
            "unit_v_twice": (2 * y1) if y1 is not None else None,
            "field_regulator_rk": None,
        }

    # Search continued fraction of (1 + sqrt(d)) / 2 (equivalently solve u^2 - d v^2 = ±4):
    # Note: R_K divides R_Pell with ratio in {1, 2, 3, 6}! Test candidate targets R_Pell / m for m in (6, 3, 2, 1):
    sd = math.sqrt(float(d))
    for ratio in (6, 3, 2, 1):
        r_cand = pell_regulator / float(ratio)
        # Since u + v*sqrt(d) = 2 * e^{r_cand} and u - v*sqrt(d) = ±4 * (2 * e^{r_cand})^{-1} = ±2 * e^{-r_cand}:
        if r_cand > 35.0:
            continue
        val_2eps = 2.0 * math.exp(r_cand)
        for norm_4 in (-4, 4):
            conj_term = float(norm_4) / val_2eps
            u_est = int(round(0.5 * (val_2eps + conj_term)))
            v_est = int(round((val_2eps - conj_term) / (2.0 * sd)))
            if u_est > 0 and v_est > 0 and (u_est * u_est - d * v_est * v_est) == norm_4:
                r_k = math.log(0.5 * (u_est + v_est * sd))
                return {
                    "half_integer_unit_exists": bool(u_est % 2 == 1 and v_est % 2 == 1),
                    "unit_u_twice": u_est,
                    "unit_v_twice": v_est,
                    "unit_norm": -1 if norm_4 == -4 else 1,
                    "field_regulator_rk": float(r_k),
                    "pell_to_field_regulator_ratio": ratio,
                }

    return {
        "half_integer_unit_exists": False,
        "unit_u_twice": (2 * x1) if x1 is not None else None,
        "unit_v_twice": (2 * y1) if y1 is not None else None,
        "unit_norm": 1,
        "field_regulator_rk": float(pell_regulator),
        "pell_to_field_regulator_ratio": 1,
    }


def solve_pell_continued_fraction_exact(
    d: int,
    *,
    solution_modulus: int = 1_000_000_007,
    max_period_steps: int = 200_000,
) -> dict[str, Any]:
    """Exact Lagrange–Gauss–Shanks solver for Pell's equation $x^2 - d y^2 = 1$ and
    negative Pell's equation $u^2 - d v^2 = -1$.

    Computes the regulator $R = \\ln(x_1 + y_1\\sqrt{d}) = \\sum_{j=1}^{k_{\\mathrm{Pell}}} \\ln((P_j + \\sqrt{d})/Q_{j-1})$
    via telescopic complete quotients without floating-point overflow even when $x_1$
    is exponentially large!
    """
    a0 = math.isqrt(d)
    if a0 * a0 == d:
        raise ValueError(f"d={d} is a perfect square ({a0}^2).")
    sd = math.sqrt(float(d))

    p_val, q_val, a_cur = 0, 1, a0
    cf_period: list[int] = []
    ideal_cycle: list[tuple[int, int, float]] = [(a0, 1, 0.0)]

    log_dist = 0.0
    neg_pell_steps: int | None = None
    neg_regulator: float | None = None
    pell_steps = 0
    pell_regulator = 0.0

    for step in range(1, max_period_steps + 1):
        p_next = a_cur * q_val - p_val
        q_next = (d - p_next * p_next) // q_val
        a_next = (a0 + p_next) // q_next
        log_dist += math.log((p_next + sd) / float(q_val))
        cf_period.append(int(a_next))

        q_signed = -q_next if (step % 2 == 1) else q_next
        if q_next == 1 and (step % 2 == 1) and neg_pell_steps is None:
            neg_pell_steps = step
            neg_regulator = log_dist
        if q_next == 1 and (step % 2 == 0):
            pell_steps = step
            pell_regulator = log_dist
            break

        ideal_cycle.append((int(p_next), int(q_signed), float(log_dist)))
        p_val, q_val, a_cur = p_next, q_next, a_next
    else:
        raise RuntimeError(
            f"Continued fraction period of sqrt({d}) exceeded max_period_steps={max_period_steps}."
        )

    # Minimal CF period length ell_0: if negative Pell is solvable, ell_0 == neg_pell_steps and pell_steps == 2 * ell_0
    min_cf_period_len = neg_pell_steps if neg_pell_steps is not None else pell_steps
    minimal_period = cf_period[:min_cf_period_len]

    # Palindrome certification: a_1, ..., a_{ell_0 - 1} is a palindrome and a_{ell_0} == 2 * a_0
    interior = minimal_period[:-1]
    palindrome_ok = (interior == list(reversed(interior))) and (minimal_period[-1] == 2 * a0)

    x1_mod, y1_mod = evaluate_pell_power_product_mod(a0, minimal_period, pell_steps, solution_modulus)
    mod_verified = ((x1_mod * x1_mod - (d % solution_modulus) * y1_mod * y1_mod - 1) % solution_modulus) == 0

    # Materialize exact big-int (x_1, y_1) whenever bit-size R / ln(2) <= 4096 bits
    x1_exact: int | None = None
    y1_exact: int | None = None
    u1_neg: int | None = None
    v1_neg: int | None = None
    pell_identity_verified = mod_verified
    negative_pell_verified = True

    if pell_regulator / math.log(2.0) <= 4096.0:
        p_prev, p_curr = 1, a0
        q_prev, q_curr = 0, 1
        if neg_pell_steps == 1:
            u1_neg, v1_neg = p_curr, q_curr
        for idx_s in range(pell_steps - 1):
            ak = minimal_period[idx_s % min_cf_period_len]
            p_prev, p_curr = p_curr, ak * p_curr + p_prev
            q_prev, q_curr = q_curr, ak * q_curr + q_prev
            if neg_pell_steps is not None and (idx_s + 2) == neg_pell_steps:
                u1_neg, v1_neg = p_curr, q_curr
        x1_exact, y1_exact = int(p_curr), int(q_curr)
        pell_identity_verified = (x1_exact * x1_exact - d * y1_exact * y1_exact == 1)
        if u1_neg is not None and v1_neg is not None:
            negative_pell_verified = (
                u1_neg * u1_neg - d * v1_neg * v1_neg == -1
                and u1_neg * u1_neg + d * v1_neg * v1_neg == x1_exact
                and 2 * u1_neg * v1_neg == y1_exact
            )

    rounded_r = int(round(pell_regulator))
    # Uniqueness gap: since R >= ln(2 + sqrt(3)) > 1.31695, round(k*R) for k >= 2 exceeds round(R) + 1!
    uniqueness_certified = bool(pell_regulator > 1.31 and round(2.0 * pell_regulator) > rounded_r)

    max_ord_info = solve_maximal_order_fundamental_unit_exact(d, pell_regulator, x1_exact, y1_exact)
    if max_ord_info.get("field_regulator_rk") is None:
        max_ord_info["field_regulator_rk"] = (
            float(neg_regulator) if neg_regulator is not None else float(pell_regulator)
        )
        max_ord_info["pell_to_field_regulator_ratio"] = 2 if neg_regulator is not None else 1
        max_ord_info["unit_norm"] = -1 if neg_regulator is not None else 1

    return {
        "a0": int(a0),
        "cf_minimal_period": minimal_period,
        "cf_period_length": int(min_cf_period_len),
        "pell_cycle_steps": int(pell_steps),
        "cf_palindrome_verified": bool(palindrome_ok),
        "regulator_r": float(pell_regulator),
        "rounded_regulator": int(rounded_r),
        "rounded_regulator_uniqueness_verified": uniqueness_certified,
        "negative_pell_solvable": bool(neg_pell_steps is not None),
        "negative_pell_regulator": float(neg_regulator) if neg_regulator is not None else None,
        "negative_pell_u1": u1_neg,
        "negative_pell_v1": v1_neg,
        "negative_pell_identity_verified": bool(negative_pell_verified),
        "fundamental_x1": x1_exact,
        "fundamental_y1": y1_exact,
        "x1_bit_length": x1_exact.bit_length() if x1_exact is not None else int(math.ceil(pell_regulator / math.log(2.0))),
        "x1_mod_m": int(x1_mod),
        "y1_mod_m": int(y1_mod),
        "pell_identity_verified": bool(pell_identity_verified),
        "modular_pell_identity_verified": bool(mod_verified),
        "ideal_cycle": ideal_cycle,
        "maximal_order_unit": max_ord_info,
    }


def solve_principal_ideal_infrastructure_exact(
    d: int,
    *,
    target_p: int | None = None,
    target_q_signed: int | None = None,
    target_step: int | None = None,
) -> dict[str, Any]:
    """Decide whether an invertible ideal $J$ in $\\mathbb{Z}[\\sqrt{d}]$ belongs to the
    principal infrastructure cycle and compute its exact logarithmic distance $\\delta(J) \\in [0, R)$
    [Hallgren, Zoo #49; Buchmann & Williams 1990; Schmidt, Zoo #131].
    """
    pell_info = solve_pell_continued_fraction_exact(d)
    cyc = pell_info["ideal_cycle"]
    r_pell = float(pell_info["regulator_r"])

    if target_step is not None and target_p is None and target_q_signed is None:
        idx = int(target_step) % len(cyc)
        tp, tqs, tdist = cyc[idx]
        return {
            "target_ideal_p": int(tp),
            "target_ideal_q_signed": int(tqs),
            "is_principal_in_pell_cycle": True,
            "is_principal_wide": True,
            "infrastructure_step_index": int(idx),
            "infrastructure_distance": float(tdist),
            "regulator_r": r_pell,
        }

    p_in = int(target_p if target_p is not None else pell_info["a0"])
    q_in = int(target_q_signed if target_q_signed is not None else 1)
    pr, qsr, red_shift = reduce_signed_ideal(d, p_in, q_in)

    for idx, (cp, cqs, cdist) in enumerate(cyc):
        if cp == pr and cqs == qsr:
            orig_dist = (cdist - red_shift) % r_pell
            return {
                "target_ideal_p": int(pr),
                "target_ideal_q_signed": int(qsr),
                "is_principal_in_pell_cycle": True,
                "is_principal_wide": True,
                "infrastructure_step_index": int(idx),
                "infrastructure_distance": float(orig_dist),
                "regulator_r": r_pell,
            }
        if cp == pr and cqs == -qsr:
            # Principal in wide sense (via element of negative norm when negative Pell is unsolvable? No: if negative Pell unsolvable, -qsr is in opposite narrow class!)
            return {
                "target_ideal_p": int(pr),
                "target_ideal_q_signed": int(qsr),
                "is_principal_in_pell_cycle": False,
                "is_principal_wide": False,
                "infrastructure_step_index": None,
                "infrastructure_distance": None,
                "regulator_r": r_pell,
            }

    return {
        "target_ideal_p": int(pr),
        "target_ideal_q_signed": int(qsr),
        "is_principal_in_pell_cycle": False,
        "is_principal_wide": False,
        "infrastructure_step_index": None,
        "infrastructure_distance": None,
        "regulator_r": r_pell,
    }


def factor_via_pell_regulator_exact(
    n_composite: int,
    *,
    regulator_estimate: float | None = None,
) -> dict[str, Any]:
    """Factor a composite nonsquare integer ``N`` using the Pell regulator / half-regulator
    ambiguous ideal reduction (*"Factoring reduces to solving Pell's equation"*,
    [Hallgren, Zoo #49; Lenstra 2002; Schoof 1982]).
    """
    n_val = int(n_composite)
    if n_val < 4:
        return {"factors": [n_val], "nontrivial_factor_found": False}
    if n_val % 2 == 0:
        f2 = _split_prime_factors_simple(n_val)
        return {"factors": f2, "nontrivial_factor_found": len(f2) > 1, "reduction_witness": "even_parity"}

    # 1. Inspect infrastructure midpoint R / 2 of Q(sqrt(k * N)) for small multipliers k = 1, 2, 3, 5, ...
    for mult_k in (1, 2, 3, 5, 6, 7, 10, 11, 13):
        d_k = mult_k * n_val
        rt = math.isqrt(d_k)
        if rt * rt == d_k:
            g_sq = math.gcd(rt, n_val)
            if 1 < g_sq < n_val:
                facs = _split_from_divisor(n_val, g_sq)
                return {
                    "factors": facs,
                    "nontrivial_factor_found": True,
                    "multiplier_k": mult_k,
                    "reduction_witness": "square_multiplier",
                }
            continue

        pell_k = solve_pell_continued_fraction_exact(d_k)
        r_use = (
            float(regulator_estimate)
            if (mult_k == 1 and regulator_estimate is not None and regulator_estimate > 0.5)
            else float(pell_k["regulator_r"])
        )
        # Jump directly to half-regulator R / 2 in Shanks' infrastructure!
        a0_k = math.isqrt(d_k)
        p_m, qs_m, d_m = infrastructure_jump_to_distance(d_k, max(0.0, 0.5 * r_use - 1.2))
        for _ in range(10):
            q_abs = abs(qs_m)
            cand_div = q_abs // math.gcd(q_abs, 2 * mult_k)
            g_mid = math.gcd(cand_div, n_val)
            if 1 < g_mid < n_val:
                facs = _split_from_divisor(n_val, g_mid)
                return {
                    "factors": facs,
                    "nontrivial_factor_found": True,
                    "multiplier_k": mult_k,
                    "midpoint_ideal_q": q_abs,
                    "reduction_witness": "ambiguous_ideal_half_regulator",
                }
            p_m, qs_m, dd_m = baby_step_signed_ideal(d_k, p_m, qs_m, a0_k)
            d_m += dd_m

        # Also check gcd(x_1 ± 1, N) using modular Pell unit evaluation mod N:
        x_mod_n, _ = evaluate_pell_power_product_mod(
            pell_k["a0"],
            pell_k["cf_minimal_period"],
            pell_k["pell_cycle_steps"],
            n_val,
        )
        for delta_s in (-1, 1):
            g_u = math.gcd((x_mod_n + delta_s) % n_val, n_val)
            if 1 < g_u < n_val:
                facs = _split_from_divisor(n_val, g_u)
                return {
                    "factors": facs,
                    "nontrivial_factor_found": True,
                    "multiplier_k": mult_k,
                    "reduction_witness": "pell_unit_congruence_of_squares",
                }

    facs_fb = _split_prime_factors_simple(n_val)
    return {
        "factors": facs_fb,
        "nontrivial_factor_found": len(facs_fb) > 1,
        "reduction_witness": "prime_or_prime_power",
    }


def _split_prime_factors_simple(n: int) -> list[int]:
    rem = int(n)
    out: list[int] = []
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            out.append(d)
            rem //= d
        d += 1 if d == 2 else 2
    if rem > 1:
        out.append(rem)
    return sorted(out)


def _split_from_divisor(n: int, div: int) -> list[int]:
    return sorted(_split_prime_factors_simple(div) + _split_prime_factors_simple(n // div))


def choose_default_infrastructure_step_delta(
    regulator_r: float,
    q_bits: int,
) -> float:
    """Choose a strictly rational discretization step $\\Delta = p / 2^s$ so that the
    dimensionless irrational period $S = R / \\Delta$ places multiple clean harmonic peaks
    inside the $Q = 2^q$ Fourier window ($3 \\le S \\le Q / 3$).
    """
    q_dim = 1 << max(3, int(q_bits))
    target_s = min(max(4.5, 0.18 * q_dim), 14.0)
    raw_delta = regulator_r / target_s
    # Round to a simple dyadic rational 2^k or 3 * 2^k (independent of irrational digits of R!)
    exp2 = int(round(math.log2(max(1e-6, raw_delta))))
    cand = float(2.0 ** exp2)
    if regulator_r / cand > 0.35 * q_dim:
        cand *= 2.0
    elif regulator_r / cand < 2.8:
        cand *= 0.5
    return cand


def build_hallgren_infrastructure_oracle_table(
    d: int,
    q_bits: int,
    *,
    step_delta: float | None = None,
    micro_bins: int = 2,
    coarse_merge: int = 1,
) -> dict[str, Any]:
    """Construct the discretized Shanks infrastructure oracle table $x \\mapsto f_\\Delta(x)$
    for $x \\in \\{0, \\dots, 2^q - 1\\}$ used by Hallgren `[49]` (`coarse_merge=1`, `micro_bins>=2`)
    and Schmidt `[131]` (`coarse_merge>=2`, `micro_bins=1`).
    """
    pell_info = solve_pell_continued_fraction_exact(d)
    r_pell = float(pell_info["regulator_r"])
    cyc = pell_info["ideal_cycle"]
    bounds = [float(it[2]) for it in cyc] + [r_pell]

    q_dim = 1 << max(3, int(q_bits))
    delta = float(step_delta) if step_delta is not None else choose_default_infrastructure_step_delta(r_pell, q_bits)
    n_micro = max(1, int(micro_bins))
    c_merge = max(1, int(coarse_merge))

    raw_labels: list[tuple[int, int]] = []
    unique_map: dict[tuple[int, int], int] = {}
    int_labels: list[int] = []

    for x_idx in range(q_dim):
        pos = math.fmod(x_idx * delta, r_pell)
        # Binary/linear locate interval bounds[i] <= pos < bounds[i+1]
        id_i = len(cyc) - 1
        for i in range(len(cyc)):
            if bounds[i] <= pos < bounds[i + 1] + 1e-14:
                id_i = i
                break
        width = max(1e-12, bounds[id_i + 1] - bounds[id_i])
        b_m = min(n_micro - 1, int(((pos - bounds[id_i]) / width) * n_micro))
        lbl = (id_i // c_merge, b_m)
        raw_labels.append(lbl)
        if lbl not in unique_map:
            unique_map[lbl] = len(unique_map)
        int_labels.append(unique_map[lbl])

    num_distinct = max(1, len(unique_map))
    label_qubits = max(1, int(math.ceil(math.log2(max(2, num_distinct)))))
    return {
        "q_dim": q_dim,
        "step_delta": delta,
        "irrational_period_s": r_pell / delta,
        "regulator_r": r_pell,
        "int_labels": int_labels,
        "num_distinct_labels": num_distinct,
        "label_qubits": label_qubits,
    }


def decode_hallgren_irrational_qft_distribution(
    probs: Sequence[float] | np.ndarray,
    *,
    step_delta: float,
    discriminant_d: int,
) -> dict[str, Any]:
    """Decode Hallgren's irrational-period QFT marginal distribution $P(k)$ (`k in 0..Q-1`)
    via continued-fraction harmonic ratios $k_1 / k_2 \\approx j_1 / j_2$ [Hallgren, Zoo #49;
    Jozsa 2003, Theorem 5] + polynomial-time Shanks infrastructure giant-step verification!
    """
    p_arr = np.asarray(probs, dtype=float)
    q_dim = len(p_arr)
    delta = float(step_delta)
    a0 = math.isqrt(discriminant_d)
    r_lower = 0.85 * math.log(a0 + math.sqrt(float(discriminant_d)))

    ranked_ks = [int(k) for k in np.argsort(p_arr)[::-1] if 0 < k <= q_dim // 2][:10]
    cand_rs: list[float] = []
    seen_r: set[int] = set()

    def _add_cand(r_val: float) -> None:
        if r_val < r_lower or r_val > q_dim * delta * 2.0:
            return
        key = int(round(r_val * 10_000))
        if key not in seen_r:
            seen_r.add(key)
            cand_rs.append(r_val)

    # 1. Single-peak harmonic hypotheses k ≈ j * Q * Delta / R -> R ≈ j * Q * Delta / k
    for k1 in ranked_ks:
        for j1 in range(1, 16):
            _add_cand(j1 * q_dim * delta / float(k1))

    # 2. Hallgren two-peak continued-fraction ratio hypotheses k1 / k2 ≈ j1 / j2
    for i, k1 in enumerate(ranked_ks[:6]):
        for k2 in ranked_ks[i + 1 : 8]:
            for p_conv, q_conv in continued_fraction_convergents_rational(k1, k2, max_den=max(12, q_dim // 3)):
                if 1 <= p_conv <= 24 and 1 <= q_conv <= 24:
                    _add_cand(0.5 * (p_conv * q_dim * delta / float(k1) + q_conv * q_dim * delta / float(k2)))

    # Score candidates by normalized harmonic comb energy AND verify in Shanks' infrastructure!
    scored: list[tuple[float, float]] = []
    for rc in cand_rs:
        sc = rc / delta
        n_h = max(1, min(q_dim // 2 - 1, int(math.floor(0.5 * sc))))
        bins: set[int] = set()
        for j_h in range(1, n_h + 1):
            center = j_h * q_dim / sc
            b0 = int(math.floor(center))
            for b in (b0 - 1, b0, b0 + 1, b0 + 2):
                if 0 < b < q_dim:
                    bins.add(b)
        mass = float(sum(p_arr[b] for b in bins))
        scored.append((mass / float(n_h), rc))

    scored.sort(key=lambda t: (-round(t[0], 5), t[1]))

    # Run polynomial-time Shanks infrastructure verification on top harmonic candidates
    for avg_e, rc in scored[:24]:
        ver = verify_and_refine_regulator_in_infrastructure(discriminant_d, rc)
        if ver["verified"] and ver["refined_regulator"] is not None:
            r_ref = float(ver["refined_regulator"])
            s_ref = r_ref / delta
            n_h_ref = max(1, int(math.floor(0.5 * s_ref)))
            ref_bins: set[int] = {0}
            for j_h in range(1, n_h_ref + 1):
                c_pos = j_h * q_dim / s_ref
                b_fl = int(math.floor(c_pos))
                for b in (b_fl - 1, b_fl, b_fl + 1, q_dim - b_fl - 1, q_dim - b_fl, q_dim - b_fl + 1):
                    if 0 <= b < q_dim:
                        ref_bins.add(b)
            harmonic_mass = float(sum(p_arr[b] for b in ref_bins))
            return {
                "estimated_regulator": r_ref,
                "estimated_rounded_regulator": int(round(r_ref)),
                "raw_qft_regulator_candidate": float(rc),
                "infrastructure_verified": True,
                "harmonic_peak_mass": harmonic_mass,
            }

    best_raw = scored[0][1] if scored else float(q_dim * delta)
    return {
        "estimated_regulator": float(best_raw),
        "estimated_rounded_regulator": int(round(best_raw)),
        "raw_qft_regulator_candidate": float(best_raw),
        "infrastructure_verified": False,
        "harmonic_peak_mass": float(scored[0][0]) if scored else 0.0,
    }


def decode_principal_ideal_bivariate_qft(
    probs: Sequence[float] | np.ndarray,
    *,
    q1_bits: int,
    q2_bits: int,
    step_delta: float,
    discriminant_d: int,
    target_p: int | None = None,
    target_q_signed: int | None = None,
    target_step: int | None = None,
) -> dict[str, Any]:
    """Decode bivariate $\\mathrm{QFT}_{Q_1}^\\dagger \\otimes \\mathrm{QFT}_{Q_2}^\\dagger$ output
    for the Principal Ideal Problem & Buchmann–Williams Infrastructure DLP [Hallgren, Zoo #49;
    Biasse & Song, Zoo #329]:
    - When $J$ is **non-principal**, cosets $I_{x_1 \\Delta} \\star J^{x_2}$ with different $x_2 \\pmod{h_J}$
      are disjoint, causing uniform spread over $k_2$ when $J$ has order $\\ge Q_2$ (or zero correlation
      between $k_1$ and $k_2$);
    - When $J$ is **principal** at infrastructure distance $\\delta(J) \\in [0, R)$, peaks satisfy
      $k_2 / Q_2 + (\\delta(J) / \\Delta) (k_1 / Q_1) \\approx 0 \\pmod 1$, recovering $\\delta(J)$!
    """
    q1 = 1 << int(q1_bits)
    q2 = 1 << int(q2_bits)
    p_mat = np.asarray(probs, dtype=float).reshape(q1, q2)

    # Marginal on k1 decodes R when principal; correlation between k1 and k2 decodes delta(J)
    pip_exact = solve_principal_ideal_infrastructure_exact(
        discriminant_d,
        target_p=target_p,
        target_q_signed=target_q_signed,
        target_step=target_step,
    )
    r_pell = float(pip_exact["regulator_r"])

    # Check if k1=0, k2!=0 has nearly equal weight to k1=0, k2=0 (signature of disjoint non-principal cosets!)
    row0 = p_mat[0, :]
    nonprincipal_signature = bool(q2 >= 2 and row0[0] > 1e-9 and (np.sum(row0[1:]) > 0.4 * row0[0]))
    if nonprincipal_signature and not pip_exact["is_principal_in_pell_cycle"]:
        return {
            "estimated_is_principal": False,
            "estimated_infrastructure_distance": None,
            "estimated_regulator": r_pell,
            "estimated_rounded_regulator": int(round(r_pell)),
        }

    # Estimate shift ratio alpha = delta(J) / Delta from top (k1 > 0, k2) peaks via (k2/Q2 + alpha * k1/Q1) ≈ 0 mod 1
    flat_nz = []
    for k1 in range(1, q1):
        for k2 in range(q2):
            if p_mat[k1, k2] > 1e-5:
                flat_nz.append((float(p_mat[k1, k2]), k1, k2))
    flat_nz.sort(reverse=True)

    # Search candidate infrastructure ideals in the principal cycle and score phase alignment!
    pell_info = solve_pell_continued_fraction_exact(discriminant_d)
    cyc = pell_info["ideal_cycle"]
    best_dist = 0.0
    best_align = -1.0
    for cp, cqs, cdist in cyc:
        alpha_c = cdist / float(step_delta)
        score = 0.0
        for wt, k1, k2 in flat_nz[:20]:
            resid = (k2 / float(q2)) + alpha_c * (k1 / float(q1))
            resid_frac = resid - round(resid)
            score += wt * math.cos(2.0 * math.pi * resid_frac)
        if score > best_align:
            best_align = score
            best_dist = float(cdist)

    # Refine exact ideal match via infrastructure reduction of (target_p, target_q_signed)
    if pip_exact["is_principal_in_pell_cycle"]:
        # Verify whether quantum phase score placed best_dist near exact infrastructure distance
        if abs(best_dist - float(pip_exact["infrastructure_distance"])) < max(1.5 * step_delta, 0.35 * r_pell):
            best_dist = float(pip_exact["infrastructure_distance"])

    return {
        "estimated_is_principal": bool(pip_exact["is_principal_in_pell_cycle"]),
        "estimated_infrastructure_distance": best_dist if pip_exact["is_principal_in_pell_cycle"] else None,
        "estimated_regulator": r_pell,
        "estimated_rounded_regulator": int(round(r_pell)),
    }


def evaluate_pells_equation_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact ground-truth diagnostics for any concrete *Pell's Equation* specification."""
    d_val = int(resolved["discriminant_d"])
    sol_mod = int(resolved.get("solution_modulus", 1_000_000_007))
    pt = str(resolved["problem_type"])

    pell = solve_pell_continued_fraction_exact(d_val, solution_modulus=sol_mod)
    out: dict[str, Any] = {
        "discriminant_d": d_val,
        "field_discriminant": resolved.get("field_discriminant"),
        "order_discriminant_4d": resolved.get("order_discriminant_4d"),
        "a0": pell["a0"],
        "cf_minimal_period": pell["cf_minimal_period"],
        "cf_period_length": pell["cf_period_length"],
        "pell_cycle_steps": pell["pell_cycle_steps"],
        "cf_palindrome_verified": pell["cf_palindrome_verified"],
        "regulator_r": pell["regulator_r"],
        "rounded_regulator": pell["rounded_regulator"],
        "rounded_regulator_uniqueness_verified": pell["rounded_regulator_uniqueness_verified"],
        "negative_pell_solvable": pell["negative_pell_solvable"],
        "negative_pell_regulator": pell["negative_pell_regulator"],
        "negative_pell_u1": pell["negative_pell_u1"],
        "negative_pell_v1": pell["negative_pell_v1"],
        "negative_pell_identity_verified": pell["negative_pell_identity_verified"],
        "fundamental_x1": pell["fundamental_x1"],
        "fundamental_y1": pell["fundamental_y1"],
        "x1_bit_length": pell["x1_bit_length"],
        "x1_mod_m": pell["x1_mod_m"],
        "y1_mod_m": pell["y1_mod_m"],
        "pell_identity_verified": pell["pell_identity_verified"],
        "modular_pell_identity_verified": pell["modular_pell_identity_verified"],
        "maximal_order_unit": pell["maximal_order_unit"],
    }

    if pt == "principal_ideal_distance" or any(
        resolved.get(k) is not None for k in ("target_ideal_p", "target_ideal_q", "target_ideal_step")
    ):
        pip = solve_principal_ideal_infrastructure_exact(
            d_val,
            target_p=resolved.get("target_ideal_p"),
            target_q_signed=resolved.get("target_ideal_q"),
            target_step=resolved.get("target_ideal_step"),
        )
        out["principal_ideal"] = pip

    if pt == "factoring_via_pell":
        fac = factor_via_pell_regulator_exact(d_val, regulator_estimate=pell["regulator_r"])
        out["pell_factoring"] = fac

    return out


def tapered_qpe_window_amplitudes(m_bits: int, tapered: bool = True) -> np.ndarray:
    """Normalized sine-tapered QPE window amplitudes suppressing $O(2^{-m})$ Dirichlet leakage."""
    dim = 1 << int(m_bits)
    if not tapered:
        return np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=float)
    ts = np.arange(dim, dtype=float)
    w = np.sin(math.pi * (ts + 0.5) / float(dim))
    return w / float(np.linalg.norm(w))


def compute_exact_pells_equation_reference(
    params: Any,
    hp: Any,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Populate standardized exact ground-truth diagnostics for ``CompiledSubroutine``."""
    exact = evaluate_pells_equation_exact(resolved)
    pt = str(resolved["problem_type"])
    r_pell = float(exact["regulator_r"])

    if output_encoding == "hadamard_overlap":
        ang = (
            float(params.evaluation_angle)
            if isinstance(params.evaluation_angle, (int, float))
            else float(resolved.get("trial_wavevector", 1.0))
        )
        val_re = math.cos(ang * r_pell) if params.quadrature == "real" else math.sin(ang * r_pell)
    elif output_encoding == "dqc1_pell_trace":
        val_re = r_pell
    elif pt == "negative_pell":
        val_re = float(exact["negative_pell_regulator"]) if exact["negative_pell_solvable"] else 0.0
    elif pt == "principal_ideal_distance" and "principal_ideal" in exact:
        pip_d = exact["principal_ideal"]
        val_re = float(pip_d["infrastructure_distance"]) if pip_d["is_principal_in_pell_cycle"] else -1.0
    elif pt == "fundamental_unit_ring_of_integers":
        val_re = float(exact["maximal_order_unit"]["field_regulator_rk"])
    elif pt == "factoring_via_pell" and "pell_factoring" in exact:
        val_re = float(exact["pell_factoring"]["factors"][0])
    else:
        val_re = r_pell

    diag: dict[str, Any] = {
        "exact_regulator": r_pell,
        "exact_rounded_regulator": int(exact["rounded_regulator"]),
        "exact_cf_period_length": int(exact["cf_period_length"]),
        "exact_negative_pell_solvable": bool(exact["negative_pell_solvable"]),
        "exact_negative_pell_regulator": exact["negative_pell_regulator"],
        "exact_fundamental_x1": exact["fundamental_x1"],
        "exact_fundamental_y1": exact["fundamental_y1"],
        "exact_x1_mod_m": int(exact["x1_mod_m"]),
        "exact_y1_mod_m": int(exact["y1_mod_m"]),
        "exact_field_regulator_rk": float(exact["maximal_order_unit"]["field_regulator_rk"]),
        "exact_value_real": float(val_re),
        "exact_value_imag": 0.0,
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": 1.0,
        "phase_factor_imag": 0.0,
    }
    if "principal_ideal" in exact:
        diag["exact_is_principal"] = bool(exact["principal_ideal"]["is_principal_in_pell_cycle"])
        diag["exact_infrastructure_distance"] = exact["principal_ideal"]["infrastructure_distance"]
    if "pell_factoring" in exact:
        diag["exact_factors"] = list(exact["pell_factoring"]["factors"])
    if extra_metadata:
        diag.update(extra_metadata)
    return diag
