"""Exact algebraic-number-theoretic solvers, reduced binary quadratic form arithmetic,
Gauss composition, Smith Normal Form (SNF) relation-lattice reduction, dual-character
HSP distributions, and analytic class-number verification for *Class Group* (`class_group`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
    ClassGroupHyperparams,
    ClassGroupParams,
)


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm returning $(g, x, y)$ with $g = \\gcd(|a|, |b|) = ax + by$."""
    old_r, r = int(a), int(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return (-old_r, -old_s, -old_t)
    return (old_r, old_s, old_t)


def reduce_binary_quadratic_form(a: int, b: int, c: int) -> tuple[int, int, int]:
    """Reduce a positive-definite binary quadratic form $(a, b, c)$ of discriminant
    $\\Delta = b^2 - 4ac < 0$ to its unique Gauss-reduced representative satisfying
    $-a < b \\le a \\le c$ (and $b \\ge 0$ when $a = c$).
    """
    a, b, c = int(a), int(b), int(c)
    if a <= 0 or b * b - 4 * a * c >= 0:
        raise ValueError(f"Form ({a}, {b}, {c}) is not positive-definite (D = {b*b - 4*a*c}).")
    while True:
        if a > c or (a == c and b < 0):
            a, c = c, a
            b = -b
        if -a < b <= a:
            break
        q = (a - b) // (2 * a)
        b_new = b + 2 * a * q
        while b_new <= -a:
            b_new += 2 * a
            q += 1
        while b_new > a:
            b_new -= 2 * a
            q -= 1
        c = c + b * q + a * q * q
        b = b_new
    if a == c and b < 0:
        b = -b
    return (a, b, c)


def principal_binary_quadratic_form(discriminant: int) -> tuple[int, int, int]:
    """Return the unique principal reduced form $1_{\\mathrm{Cl}}$ of negative discriminant $\\Delta < 0$."""
    d = int(discriminant)
    if d >= 0 or d % 4 not in (0, 1):
        raise ValueError(f"Discriminant {d} must be negative and congruent to 0 or 1 mod 4.")
    if d % 4 == 0:
        return (1, 0, -d // 4)
    return (1, 1, (1 - d) // 4)


def enumerate_reduced_binary_quadratic_forms(discriminant: int) -> list[tuple[int, int, int]]:
    """Enumerate all primitive reduced positive-definite binary quadratic forms of
    negative discriminant $\\Delta < 0$. Their count equals the exact class number $h(\\Delta)$.
    """
    d = int(discriminant)
    if d >= 0 or d % 4 not in (0, 1):
        raise ValueError(f"Discriminant {d} must be negative and congruent to 0 or 1 mod 4.")
    forms: list[tuple[int, int, int]] = []
    max_a = int(math.isqrt((-d) // 3))
    for a in range(1, max_a + 1):
        for b in range(-a + 1, a + 1):
            if (b * b - d) % (4 * a) == 0:
                c = (b * b - d) // (4 * a)
                if c < a or (c == a and b < 0):
                    continue
                if math.gcd(math.gcd(a, abs(b)), c) == 1:
                    forms.append((a, b, c))
    return sorted(forms)


def compose_binary_quadratic_forms(
    f1: tuple[int, int, int],
    f2: tuple[int, int, int],
    discriminant: int,
) -> tuple[int, int, int]:
    """Compute the reduced Gauss-Dirichlet composition $[f_1] \\cdot [f_2]$ in $\\mathrm{Cl}(\\Delta)$."""
    d_disc = int(discriminant)
    a1, b1, c1 = (int(f1[0]), int(f1[1]), int(f1[2]))
    a2, b2, c2 = (int(f2[0]), int(f2[1]), int(f2[2]))
    s = (b1 + b2) // 2
    n = (b1 - b2) // 2
    d, _u, v = _egcd(a1, a2)
    if d == 1:
        a3 = a1 * a2
        b3 = b2 + 2 * a2 * v * n
    else:
        g, x, y = _egcd(d, s)
        a3 = (a1 * a2) // (g * g)
        b3 = b2 + (2 * a2 // g) * (x * v * n - y * c2)
    b3 %= 2 * a3
    if b3 > a3:
        b3 -= 2 * a3
    c3 = (b3 * b3 - d_disc) // (4 * a3)
    return reduce_binary_quadratic_form(a3, b3, c3)


def power_binary_quadratic_form(
    form: tuple[int, int, int],
    exponent: int,
    discriminant: int,
) -> tuple[int, int, int]:
    """Compute $[f]^e$ in $\\mathrm{Cl}(\\Delta)$ by binary squaring (supports $e \\le 0$)."""
    ident = principal_binary_quadratic_form(discriminant)
    e = int(exponent)
    if e == 0:
        return ident
    base = form
    if e < 0:
        base = reduce_binary_quadratic_form(form[0], -form[1], form[2])
        e = -e
    acc = ident
    cur = base
    while e > 0:
        if e & 1:
            acc = compose_binary_quadratic_forms(acc, cur, discriminant)
        e >>= 1
        if e > 0:
            cur = compose_binary_quadratic_forms(cur, cur, discriminant)
    return acc


def compute_form_order_exact(
    form: tuple[int, int, int],
    discriminant: int,
    *,
    max_order: int = 4096,
) -> int:
    """Exact multiplicative order of reduced binary quadratic form $[f] \\in \\mathrm{Cl}(\\Delta)$."""
    ident = principal_binary_quadratic_form(discriminant)
    cur = ident
    for k in range(1, max_order + 1):
        cur = compose_binary_quadratic_forms(cur, form, discriminant)
        if cur == ident:
            return k
    raise RuntimeError(f"Order of form {form} for D={discriminant} exceeded {max_order}.")


def smith_normal_form_class_group(relation_matrix: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Compute the exact Smith Normal Form (SNF) of an integer relation matrix
    $M \\in \\mathbb{Z}^{m \\times s}$ whose rows generate $L_{\\mathrm{rel}} = \\ker(\\varphi) \\subset \\mathbb{Z}^s$.

    Returns invariant factors $d_1 \\mid d_2 \\mid \\cdots \\mid d_k$ ($d_j > 1$), exact class
    number $h_K = \\prod_j d_j$, group rank $k$, cyclic indicator, and canonical structure string.
    """
    mat = sp.Matrix([[int(v) for v in row] for row in relation_matrix])
    if mat.rows == 0 or mat.cols == 0:
        return {
            "snf_diagonal": [],
            "invariant_factors": [],
            "class_number": 1,
            "abelian_rank": 0,
            "is_cyclic": True,
            "structure_string": "{1}",
        }
    snf = smith_normal_form(mat)
    diag = [abs(int(snf[i, i])) for i in range(min(snf.rows, snf.cols)) if int(snf[i, i]) != 0]
    inv_factors = sorted(d for d in diag if d > 1)
    h_val = int(math.prod(inv_factors)) if inv_factors else 1
    struct_str = " × ".join(f"Z/{d}Z" for d in inv_factors) if inv_factors else "{1}"
    return {
        "snf_diagonal": diag,
        "invariant_factors": inv_factors,
        "class_number": h_val,
        "abelian_rank": len(inv_factors),
        "is_cyclic": len(inv_factors) <= 1,
        "structure_string": struct_str,
    }


def _infer_abelian_invariants_from_element_orders(orders: Sequence[int]) -> list[int]:
    """Recover exact invariant factors $d_1 \\mid \\cdots \\mid d_k$ of a small finite Abelian
    group from its multiset of element orders via prime-power Sylow decomposition.
    """
    n = len(orders)
    if n <= 1:
        return []
    # Factor n into prime powers
    prime_powers: dict[int, int] = {}
    tmp = n
    p = 2
    while p * p <= tmp:
        if tmp % p == 0:
            e = 0
            while tmp % p == 0:
                tmp //= p
                e += 1
            prime_powers[p] = e
        p += 1
    if tmp > 1:
        prime_powers[tmp] = 1

    # For each prime p, count elements of order dividing p^j to find p-primary elementary divisors
    p_divisors: dict[int, list[int]] = {}
    for p, total_e in prime_powers.items():
        # Number of elements with x^{p^j} = 1 is p^{sum_i min(j, a_i)}
        # Wait: in G = G_p x G_{p'}, the number of elements whose order divides p^j
        # is exactly |{x in G_p : x^{p^j} = 1}|!
        counts_exp: list[int] = []
        for j in range(1, total_e + 1):
            pj = p ** j
            cnt = sum(1 for o in orders if pj % o == 0)
            exp_j = int(round(math.log(cnt, p)))
            counts_exp.append(exp_j)
        # Number of cyclic factors of order >= p^j is counts_exp[j-1] - counts_exp[j-2]
        ge_counts = [counts_exp[0]] + [counts_exp[j] - counts_exp[j - 1] for j in range(1, len(counts_exp))]
        # Convert conjugate partition to elementary divisor exponents
        rank_p = ge_counts[0] if ge_counts else 0
        exps: list[int] = []
        for idx in range(rank_p):
            exps.append(sum(1 for c in ge_counts if c > idx))
        p_divisors[p] = sorted([p ** e for e in exps])

    max_rank = max((len(v) for v in p_divisors.values()), default=0)
    inv_factors = [1] * max_rank
    for p, divs in p_divisors.items():
        pad = [1] * (max_rank - len(divs)) + list(divs)
        for i in range(max_rank):
            inv_factors[i] *= pad[i]
    return [d for d in inv_factors if d > 1]


def build_gauss_composition_permutation_unitary(
    forms: Sequence[tuple[int, int, int]],
    generator_form: tuple[int, int, int],
    discriminant: int,
) -> tuple[np.ndarray, int]:
    """Build the $2^m \\times 2^m$ unitary permutation matrix $U_{[\\mathfrak{a}]}$ acting on
    reduced binary quadratic forms $|[\\mathfrak{b}]\\rangle \\mapsto |[\\mathfrak{a} \\cdot \\mathfrak{b}]\\rangle$
    embedded into $m = \\lceil \\log_2(\\max(2, h)) \\rceil$ qubits (identity on unused basis states).
    """
    h = len(forms)
    m = max(1, int(math.ceil(math.log2(max(2, h)))))
    dim = 1 << m
    index_of = {f: idx for idx, f in enumerate(forms)}
    u_mat = np.eye(dim, dtype=np.complex128)
    for idx, f in enumerate(forms):
        prod = compose_binary_quadratic_forms(generator_form, f, discriminant)
        jdx = index_of[prod]
        u_mat[:, idx] = 0.0
        u_mat[jdx, idx] = 1.0
    return u_mat, m


def build_dual_relation_lattice_qft_distribution(
    invariant_factors: Sequence[int],
    qft_size: int = 8,
) -> dict[str, Any]:
    """Compute the exact dual-character QFT sampling distribution for a 1- or 2-generator
    class group $\\mathrm{Cl}(\\mathcal{O}_K) \\cong \\mathbb{Z}/d_1\\mathbb{Z} \\times \\cdots$.

    For a cyclic factor of order $d$, measuring $\\mathrm{QFT}_Q^\\dagger$ on the uniform
    coset state $|x_0 + d\\mathbb{Z}\\rangle$ concentrates probability sharply at dual
    frequencies $y \\approx k Q / d$ ($k = 0, \\dots, d-1$).
    """
    q = max(2, int(qft_size))
    factors = [int(d) for d in invariant_factors if int(d) > 1]
    if not factors:
        # Trivial class group h = 1 -> uniform over Z_Q -> QFT^dagger peaks at y = 0 with prob 1
        probs = np.zeros(q, dtype=float)
        probs[0] = 1.0
        return {
            "qft_size": q,
            "invariant_factors": [],
            "peak_indices": [0],
            "probabilities": probs.tolist(),
            "peak_probability_sum": 1.0,
        }

    d0 = factors[-1]  # largest invariant factor (exponent of the group)
    # Uniform coset state |c_0> = (1/sqrt(M)) sum_{k: k*d0 < Q} |k*d0>
    ks = [k * d0 for k in range((q + d0 - 1) // d0) if k * d0 < q]
    state = np.zeros(q, dtype=np.complex128)
    state[ks] = 1.0 / math.sqrt(len(ks))
    # Inverse QFT: (1/sqrt(Q)) sum_x exp(-2pi i x y / Q) state[x]
    xs = np.arange(q, dtype=float)
    ys = np.arange(q, dtype=float)
    iqft = np.exp(-2j * math.pi * np.outer(ys, xs) / float(q)) / math.sqrt(float(q))
    amps = iqft @ state
    probs = np.abs(amps) ** 2
    peaks = sorted(set(int(round(k * q / float(d0))) % q for k in range(d0)))
    return {
        "qft_size": q,
        "invariant_factors": factors,
        "dominant_order": d0,
        "peak_indices": peaks,
        "probabilities": [float(p) for p in probs],
        "peak_probability_sum": float(sum(probs[p] for p in peaks)),
    }


def evaluate_class_group_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact classical reference invariants for *Class Group* (`class_group`)."""
    deg = int(resolved.get("field_degree", 2))
    disc = resolved.get("field_discriminant")

    out: dict[str, Any] = {
        "canonical_name": resolved["canonical_name"],
        "field_family": resolved["field_family"],
        "field_degree": deg,
        "field_discriminant": disc,
    }

    # Imaginary quadratic exact binary quadratic form enumeration & Gauss composition
    if deg == 2 and disc is not None and int(disc) < 0 and int(disc) % 4 in (0, 1) and abs(int(disc)) <= 20000:
        d_val = int(disc)
        forms = enumerate_reduced_binary_quadratic_forms(d_val)
        ident = principal_binary_quadratic_form(d_val)
        orders = [compute_form_order_exact(f, d_val) for f in forms]
        inv_factors = _infer_abelian_invariants_from_element_orders(orders)
        h_val = len(forms)
        # Pick a maximum-order generator form
        max_ord = max(orders)
        gen_idx = orders.index(max_ord)
        gen_form = forms[gen_idx]
        struct_str = " × ".join(f"Z/{d}Z" for d in inv_factors) if inv_factors else "{1}"

        out.update(
            {
                "reduced_forms": [list(f) for f in forms],
                "principal_form": list(ident),
                "element_orders": orders,
                "class_number": h_val,
                "invariant_factors": inv_factors,
                "abelian_rank": len(inv_factors),
                "is_cyclic": len(inv_factors) <= 1,
                "structure_string": struct_str,
                "generator_form": list(gen_form),
                "generator_order": max_ord,
                "genus_2_rank": resolved.get("genus_2_rank"),
                "exact_solver": "gauss_reduced_binary_quadratic_forms",
            }
        )
    elif resolved.get("relation_matrix") is not None:
        snf_res = smith_normal_form_class_group(resolved["relation_matrix"])
        out.update(
            {
                "class_number": snf_res["class_number"],
                "invariant_factors": snf_res["invariant_factors"],
                "abelian_rank": snf_res["abelian_rank"],
                "is_cyclic": snf_res["is_cyclic"],
                "structure_string": snf_res["structure_string"],
                "snf_diagonal": snf_res["snf_diagonal"],
                "generator_order": snf_res["invariant_factors"][-1] if snf_res["invariant_factors"] else 1,
                "exact_solver": "smith_normal_form_relation_lattice",
            }
        )
    else:
        inv_f = list(resolved.get("expected_invariant_factors", [1]))
        inv_f = [d for d in inv_f if d > 1]
        h_val = int(math.prod(inv_f)) if inv_f else 1
        out.update(
            {
                "class_number": h_val,
                "invariant_factors": inv_f,
                "abelian_rank": len(inv_f),
                "is_cyclic": len(inv_f) <= 1,
                "structure_string": " × ".join(f"Z/{d}Z" for d in inv_f) if inv_f else "{1}",
                "generator_order": inv_f[-1] if inv_f else 1,
                "exact_solver": "tabulated_number_field_invariants",
            }
        )

    # Verify relation matrix SNF consistency if both exist
    if resolved.get("relation_matrix") is not None and "snf_diagonal" not in out:
        snf_check = smith_normal_form_class_group(resolved["relation_matrix"])
        out["snf_verification"] = snf_check
        out["snf_matches_exact"] = (
            snf_check["invariant_factors"] == out["invariant_factors"]
            and snf_check["class_number"] == out["class_number"]
        )

    return out


def compute_exact_class_group_reference(
    params: ClassGroupParams,
    hp: ClassGroupHyperparams,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact reference observables, character phases, and dual-lattice frequencies
    for circuit verification across all synthesis methods.
    """
    exact = evaluate_class_group_exact(resolved)
    h_val = max(1, int(exact["class_number"]))
    inv_factors = list(exact["invariant_factors"])
    gen_order = max(1, int(exact.get("generator_order", inv_factors[-1] if inv_factors else 1)))
    # Fundamental character phase phi = 1 / gen_order (or 0 if trivial PID h=1)
    character_phase = 0.0 if gen_order == 1 else (1.0 / float(gen_order))
    phase_scale = 2.0 * math.pi * character_phase if gen_order > 1 else (2.0 * math.pi / 4.0)

    qft_q = 1 << max(2, int(hp.qft_precision_qubits))
    qft_dist = build_dual_relation_lattice_qft_distribution(inv_factors, qft_size=qft_q)

    # Analytic interferometer expectation <Z_0>(theta) = cos(theta * phase_scale)
    eval_angle = params.evaluation_angle if params.evaluation_angle is not None else 1.0
    if isinstance(eval_angle, sp.Basic) and eval_angle.free_symbols:
        interferometer_z0 = None
        interferometer_grad = None
    else:
        th = float(eval_angle)
        interferometer_z0 = float(math.cos(th * phase_scale))
        interferometer_grad = float(-phase_scale * math.sin(th * phase_scale))

    return {
        "exact_invariants": exact,
        "class_number": h_val,
        "invariant_factors": inv_factors,
        "generator_order": gen_order,
        "character_phase": character_phase,
        "phase_scale": phase_scale,
        "qft_dual_distribution": qft_dist,
        "interferometer_expectation_z0": interferometer_z0,
        "interferometer_analytic_grad": interferometer_grad,
    }
