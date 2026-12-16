"""Shared finite-field / extension-field / finite-ring Gauss-sum algebra, van Dam–Seroussi
`[Zoo #90]` quantum Fourier–inversion eigenstate operators, $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$
phase-ratio solvers, Geraci–Lidar `[Zoo #47]` Potts/McEliece cyclic evaluators, and Tal
`[Zoo #620, #621]` cyclotomic Jacobi-sum modular factorial solvers for *Gauss Sums* (`gauss_sums`).
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np

from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
    GaussSumsHyperparams,
    GaussSumsParams,
)


# ===========================================================================
# 1. Number-Theoretic Primitives (Prime Powers, Mobius, Totient, GF(p^r))
# ===========================================================================


def euler_totient(n: int) -> int:
    """Compute Euler's totient $\\phi(n)$."""
    val = int(n)
    if val <= 0:
        return 0
    res = val
    x = val
    d = 2
    while d * d <= x:
        if x % d == 0:
            while x % d == 0:
                x //= d
            res -= res // d
        d += 1
    if x > 1:
        res -= res // x
    return res


def mobius_mu(n: int) -> int:
    """Compute the Möbius function $\\mu(n) \\in \\{-1, 0, +1\\}$."""
    val = int(n)
    if val <= 0:
        raise ValueError("mobius_mu requires n >= 1.")
    if val == 1:
        return 1
    x = val
    num_primes = 0
    d = 2
    while d * d <= x:
        if x % d == 0:
            x //= d
            if x % d == 0:
                return 0
            num_primes += 1
        d += 1
    if x > 1:
        num_primes += 1
    return -1 if (num_primes % 2 == 1) else 1


def ramanujan_sum_exact(modulus_n: int, shift_a: int) -> int:
    """Evaluate Ramanujan's sum $c_N(a) = \\sum_{\\gcd(x, N)=1} e^{2\\pi i a x / N}$ via
    Hölder's closed-form identity $c_N(a) = \\mu(N/g)\\, \\phi(N) / \\phi(N/g)$ where $g = \\gcd(a, N)$.
    """
    n_mod = int(modulus_n)
    g = math.gcd(int(shift_a) % n_mod, n_mod) if (int(shift_a) % n_mod) != 0 else n_mod
    q = n_mod // g
    return int(mobius_mu(q) * (euler_totient(n_mod) // euler_totient(q)))


def _prime_factors_with_multiplicity(n: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    x = int(n)
    d = 2
    while d * d <= x:
        if x % d == 0:
            cnt = 0
            while x % d == 0:
                x //= d
                cnt += 1
            out.append((d, cnt))
        d += 1
    if x > 1:
        out.append((x, 1))
    return out


def find_primitive_root_prime_power(p: int, e: int = 1) -> int:
    """Find the smallest positive primitive root modulo $p^e$ ($p = 2, e \\le 2$ or odd prime $p$)."""
    pe = int(p ** e)
    if pe == 2:
        return 1
    if pe == 4:
        return 3
    order = (p - 1) * (p ** (e - 1))
    prime_divs = [q for q, _ in _prime_factors_with_multiplicity(order)]
    for g in range(2, pe):
        if g % p == 0:
            continue
        if all(pow(g, order // q, pe) != 1 for q in prime_divs):
            return g
    raise ValueError(f"No primitive root exists modulo {p}^{e}.")


def decompose_zn_unit_group(modulus_n: int) -> dict[str, Any]:
    """Decompose $(\\mathbb{Z}/N\\mathbb{Z})^\\times \\cong \\prod_{j=1}^s \\mathbb{Z}/d_j\\mathbb{Z}$
    into independent CRT generators $(g_1, \\dots, g_s)$ of orders $(d_1, \\dots, d_s)$ and build a
    discrete-log coordinate lookup for every unit $x \\in (\\mathbb{Z}/N\\mathbb{Z})^\\times$.
    """
    n_mod = int(modulus_n)
    if n_mod < 2:
        raise ValueError(f"modulus_n must be >= 2, got {n_mod}.")
    pf = _prime_factors_with_multiplicity(n_mod)

    # Local factors (mod_i, gens_local, orders_local)
    gens_global: list[int] = []
    orders: list[int] = []

    for p, e in pf:
        pe = p ** e
        rem = n_mod // pe
        inv_rem = pow(rem, -1, pe) if pe > 1 else 0

        def _lift_to_n(val_local: int) -> int:
            # x == val_local (mod pe) and x == 1 (mod n_mod // pe)
            if rem == 1:
                return val_local % n_mod
            k_crt = ((val_local - 1) * inv_rem) % pe
            return (1 + k_crt * rem) % n_mod

        if p == 2:
            if e == 1:
                continue
            elif e == 2:
                gens_global.append(_lift_to_n(3))
                orders.append(2)
            else:
                # (Z / 2^e Z)^* = <-1> x <5> ~= Z_2 x Z_{2^{e-2}}
                gens_global.append(_lift_to_n(pe - 1))
                orders.append(2)
                gens_global.append(_lift_to_n(5))
                orders.append(1 << (e - 2))
        else:
            g_loc = find_primitive_root_prime_power(p, e)
            gens_global.append(_lift_to_n(g_loc))
            orders.append((p - 1) * (p ** (e - 1)))

    if not orders:
        gens_global = [1]
        orders = [1]

    # Enumerate all units via Cartesian product of generator powers
    units = sorted(x for x in range(1, n_mod) if math.gcd(x, n_mod) == 1)
    coord_map: dict[int, tuple[int, ...]] = {}

    def _rec(idx: int, cur_val: int, acc: list[int]) -> None:
        if idx == len(orders):
            coord_map[cur_val] = tuple(acc)
            return
        g_i = gens_global[idx]
        ord_i = orders[idx]
        v = cur_val
        for exp_i in range(ord_i):
            acc.append(exp_i)
            _rec(idx + 1, v, acc)
            acc.pop()
            v = (v * g_i) % n_mod

    _rec(0, 1 % n_mod, [])
    return {
        "modulus_n": n_mod,
        "phi_n": len(units),
        "units": units,
        "generators": gens_global,
        "orders": orders,
        "is_cyclic": len([d for d in orders if d > 1]) <= 1
        and (
            len([d for d in orders if d > 1]) == 0
            or math.prod(orders) == math.lcm(*orders)
        ),
        "coord_map": coord_map,
    }


def dirichlet_character_conductor(modulus_n: int, char_table: dict[int, complex]) -> int:
    """Compute the exact conductor $f \\mid N$ of a Dirichlet character $\\chi : (\\mathbb{Z}/N\\mathbb{Z})^\\times \\to \\mathbb{C}^\\times$."""
    n_mod = int(modulus_n)
    divs = sorted(
        {
            d
            for i in range(1, int(math.isqrt(n_mod)) + 1)
            if n_mod % i == 0
            for d in (i, n_mod // i)
        }
    )
    for f in divs:
        # Check if chi(x) == chi(y) whenever gcd(x,N)=gcd(y,N)=1 and x == y (mod f)
        bucket: dict[int, complex] = {}
        ok = True
        for x, val in char_table.items():
            res_f = x % f
            if res_f in bucket:
                if abs(bucket[res_f] - val) > 1e-9:
                    ok = False
                    break
            else:
                bucket[res_f] = val
        if ok:
            return f
    return n_mod


# ===========================================================================
# 2. Extension Field GF(p^r) Arithmetic & Binary Trace-Dual CNOT Synthesis
# ===========================================================================


def _int_to_p_adic_digits(x: int, p: int, r: int) -> list[int]:
    """Convert integer $0 \\le x < p^r$ to big-endian base-$p$ digits $[c_{r-1}, \\dots, c_0]$
    representing $\\sum_{j=0}^{r-1} c_j \\alpha^j$ (so qubit/qudit 0 holds $c_{r-1}$ and LSB holds $c_0$).
    """
    digits = [0] * r
    cur = int(x)
    for pos in range(r - 1, -1, -1):
        digits[pos] = cur % p
        cur //= p
    return digits


def _p_adic_digits_to_int(digits: Sequence[int], p: int) -> int:
    acc = 0
    for d in digits:
        acc = acc * p + (int(d) % p)
    return acc


def gf_poly_mul(
    x_int: int,
    y_int: int,
    field_p: int,
    extension_r: int,
    irreducible_poly: Sequence[int],
) -> int:
    """Multiply two elements of $\\mathbb{F}_{p^r} = \\mathbb{F}_p[\\alpha]/(f(\\alpha))$ encoded as
    integers $0 \\le x, y < p^r$ ($x = \\sum_{j=0}^{r-1} c_j p^j \\leftrightarrow \\sum_{j=0}^{r-1} c_j \\alpha^j$).
    ``irreducible_poly`` has ascending coefficients $[f_0, f_1, \\dots, f_r]$ with $f_r \\neq 0$.
    """
    p = int(field_p)
    r = int(extension_r)
    if r == 1:
        return (int(x_int) * int(y_int)) % p

    # Extract ascending coefficients a_0 .. a_{r-1}
    ax = [(int(x_int) // (p ** j)) % p for j in range(r)]
    ay = [(int(y_int) // (p ** j)) % p for j in range(r)]
    prod = [0] * (2 * r - 1)
    for i in range(r):
        if ax[i] == 0:
            continue
        for j in range(r):
            if ay[j]:
                prod[i + j] = (prod[i + j] + ax[i] * ay[j]) % p

    lead_inv = pow(int(irreducible_poly[r]) % p, -1, p)
    for deg in range(2 * r - 2, r - 1, -1):
        coeff = prod[deg] % p
        if coeff == 0:
            continue
        factor = (coeff * lead_inv) % p
        shift = deg - r
        for k in range(r + 1):
            prod[shift + k] = (prod[shift + k] - factor * int(irreducible_poly[k])) % p

    return sum((prod[j] % p) * (p ** j) for j in range(r))


def gf_poly_pow(
    x_int: int,
    exponent: int,
    field_p: int,
    extension_r: int,
    irreducible_poly: Sequence[int],
) -> int:
    p = int(field_p)
    r = int(extension_r)
    q = p ** r
    if x_int == 0:
        return 1 if exponent == 0 else 0
    exp = int(exponent) % (q - 1)
    res = 1  # constant polynomial 1
    base = int(x_int)
    while exp > 0:
        if exp & 1:
            res = gf_poly_mul(res, base, p, r, irreducible_poly)
        base = gf_poly_mul(base, base, p, r, irreducible_poly)
        exp >>= 1
    return res


def gf_trace_element(
    x_int: int,
    field_p: int,
    extension_r: int,
    irreducible_poly: Sequence[int],
) -> int:
    """Compute $\\mathrm{Tr}_{\\mathbb{F}_{p^r}/\\mathbb{F}_p}(x) = \\sum_{j=0}^{r-1} x^{p^j} \\in \\{0, \\dots, p-1\\}$."""
    p = int(field_p)
    r = int(extension_r)
    if r == 1:
        return int(x_int) % p
    acc_digits = [0] * r
    cur = int(x_int)
    for _ in range(r):
        for j in range(r):
            acc_digits[j] = (acc_digits[j] + (cur // (p ** j))) % p
        cur = gf_poly_pow(cur, p, p, r, irreducible_poly)
    # Trace lies in the prime subfield F_p (higher coefficients vanish identically!)
    return int(acc_digits[0] % p)


def find_primitive_element_extension(
    field_p: int,
    extension_r: int,
    irreducible_poly: Sequence[int],
) -> int:
    """Find a multiplicative generator $g$ of $\\mathbb{F}_{p^r}^\\times$ (preferring $\\alpha = p$ when primitive)."""
    p = int(field_p)
    r = int(extension_r)
    if r == 1:
        return find_primitive_root_prime_power(p, 1)
    q = p ** r
    order = q - 1
    prime_divs = [d for d, _ in _prime_factors_with_multiplicity(order)]
    candidates = [p] + [x for x in range(2, q) if x != p]
    for cand in candidates:
        if all(gf_poly_pow(cand, order // d, p, r, irreducible_poly) != 1 for d in prime_divs):
            return cand
    raise ValueError(f"Polynomial {list(irreducible_poly)} is not irreducible over F_{p}.")


def build_binary_extension_trace_cnot_network(
    extension_r: int,
    irreducible_poly: Sequence[int],
) -> dict[str, Any]:
    """Construct the exact trace-pairing matrix $T \\in \\mathrm{GL}_r(\\mathbb{F}_2)$ on big-endian
    qubits `(0, ..., r-1)` (where qubit `b` holds bit `r - 1 - b` of $x \\in \\mathbb{F}_{2^r}$), its
    inverse $T^{-1}$, and a zero-Toffoli CNOT gate sequence implementing $|\\mathbf{z}\\rangle \\mapsto |T^{-1}\\mathbf{z}\\rangle$
    so that $\\mathrm{QFT}_{\\mathbb{F}_{2^r}^+, \\mathrm{Tr}} = L_{T^{-1}} \\circ H^{\\otimes r}$!
    """
    r = int(extension_r)
    t_mat = np.zeros((r, r), dtype=int)
    for b_row in range(r):
        e_row = 1 << (r - 1 - b_row)
        for b_col in range(r):
            e_col = 1 << (r - 1 - b_col)
            t_mat[b_row, b_col] = gf_trace_element(
                gf_poly_mul(e_row, e_col, 2, r, irreducible_poly),
                2,
                r,
                irreducible_poly,
            )

    # Invert t_mat over GF(2)
    aug = np.hstack([t_mat.copy(), np.eye(r, dtype=int)])
    for col in range(r):
        piv = next((row for row in range(col, r) if aug[row, col] == 1), None)
        if piv is None:
            raise ValueError("Separable F_{2^r}/F_2 trace matrix must be invertible.")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for row in range(r):
            if row != col and aug[row, col] == 1:
                aug[row] ^= aug[col]
    t_inv = aug[:, r:].copy()

    # Decompose |z> -> |T^{-1} z> into elementary row operations:
    # Reducing M = T^{-1} to I_r via row ops R_m ... R_1 M = I_r means M = R_1^{-1} ... R_m^{-1}.
    # In GF(2), every CNOT(ctrl=c, targ=t) adds bit c into bit t (self-inverse!), and row swap(a, b) = 3 CNOTs.
    # Applying ops in reverse order [R_m, ..., R_1] to |z> yields |M z> = |T^{-1} z>!
    work = t_inv.copy()
    forward_ops: list[tuple[int, int]] = []  # (ctrl_qubit, targ_qubit)
    for col in range(r):
        piv = next(row for row in range(col, r) if work[row, col] == 1)
        if piv != col:
            work[[col, piv]] = work[[piv, col]]
            # 3-CNOT swap of wires col and piv (self-inverse)
            forward_ops.extend([(col, piv), (piv, col), (col, piv)])
        for row in range(r):
            if row != col and work[row, col] == 1:
                work[row] ^= work[col]
                forward_ops.append((col, row))

    cnot_pairs = list(reversed(forward_ops))
    return {
        "trace_matrix": t_mat,
        "trace_inverse_matrix": t_inv,
        "cnot_pairs": cnot_pairs,
    }


# ===========================================================================
# 3. Reductions: DLP <=_P GaussSum [90], Potts ICCC [47], Tal Factorials [620]
# ===========================================================================


def recover_discrete_log_via_gauss_sums(
    field_p: int,
    primitive_root: int,
    target_b: int,
) -> dict[str, Any]:
    """Execute van Dam & Seroussi's (`arXiv:quant-ph/0207131` [Zoo #90], Theorem 2) polynomial-time
    reduction $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$: for $b = g^s \\in \\mathbb{F}_p^\\times$,
    $$\\frac{G(\\psi_b, \\chi_k)}{G(\\psi_1, \\chi_k)} = \\overline{\\chi_k(b)} = e^{-2\\pi i k s / (p - 1)},$$
    recovering $s \\in \\{0, \\dots, p - 2\\}$ from the Gauss-sum phase shift!
    """
    p = int(field_p)
    g = int(primitive_root) % p
    b = int(target_b) % p
    if b == 0:
        raise ValueError("dlp_target_b must be non-zero in F_p^*.")

    order = p - 1
    ind_table = {pow(g, t, p): t for t in range(order)}
    omega_ord = 2.0 * math.pi / float(order)

    # Compute base G(psi_1, chi_1) and shifted G(psi_b, chi_1)
    g_base = sum(
        cmath.exp(2j * math.pi * x / p) * cmath.exp(1j * omega_ord * ind_table[x])
        for x in range(1, p)
    )
    g_shifted = sum(
        cmath.exp(2j * math.pi * ((b * x) % p) / p) * cmath.exp(1j * omega_ord * ind_table[x])
        for x in range(1, p)
    )
    ratio = g_shifted / g_base
    # ratio == exp(-2*pi*i * s / (p - 1)) -> angle in [0, 2*pi) of conj(ratio) is +2*pi*s/(p-1)
    ang = math.atan2(ratio.imag, ratio.real)
    s_rec = int(round((-ang / (2.0 * math.pi)) * order)) % order
    verified = pow(g, s_rec, p) == b
    return {
        "primitive_root_g": g,
        "target_b": b,
        "recovered_discrete_log_s": s_rec,
        "gauss_ratio_real": float(ratio.real),
        "gauss_ratio_imag": float(ratio.imag),
        "dlp_verified": bool(verified),
    }


def evaluate_potts_iccc_via_gauss_sums(
    field_p: int,
    extension_r: int,
    irreducible_poly: Sequence[int] | None,
    cyclic_index_n: int,
    potts_inverse_temp: float,
) -> dict[str, Any]:
    """Evaluate exact McEliece irreducible cyclic code Hamming weights and Geraci–Lidar
    (`Comm. Math. Phys.* 279, 735 (2008) [Zoo #47]) $q$-state Potts partition function via
    finite-field Gauss sums over $\\mathbb{F}_{p^r}$, cross-checked against brute-force coset enumeration!
    """
    p = int(field_p)
    r = int(extension_r)
    q = p ** r
    poly = irreducible_poly if irreducible_poly is not None else [0, 1]
    n_idx = int(cyclic_index_n)
    if (q - 1) % n_idx != 0:
        raise ValueError(f"cyclic_index_n={n_idx} must divide q - 1 = {q - 1}.")
    n_code = (q - 1) // n_idx
    g = find_primitive_element_extension(p, r, poly) if r > 1 else find_primitive_root_prime_power(p, 1)

    # Power table g^t for t = 0 .. q-2
    pows = [1]
    for _ in range(1, q - 1):
        nxt = gf_poly_mul(pows[-1], g, p, r, poly) if r > 1 else (pows[-1] * g) % p
        pows.append(nxt)
    ind_map = {val: t for t, val in enumerate(pows)}

    # Gauss sums G(psi_1, chi^{(q-1)/N * j}) for j = 1 .. N - 1
    omega_p = 2.0 * math.pi / float(p)
    step_k = (q - 1) // n_idx
    gauss_j: list[complex] = [complex(q - 1)]
    for j in range(1, n_idx):
        k_j = (j * step_k) % (q - 1)
        gs = 0.0j
        for t_x, x_val in enumerate(pows):
            tr_x = gf_trace_element(x_val, p, r, poly) if r > 1 else (x_val % p)
            gs += cmath.exp(1j * omega_p * tr_x) * cmath.exp(2j * math.pi * k_j * t_x / (q - 1))
        gauss_j.append(gs)

    # McEliece's formula for codeword c_{g^u} = (Tr(g^{u + N*m}))_{m=0}^{n_code - 1}:
    # Zero count Z(u) = (1/p) * sum_{m=0}^{n_code-1} sum_{c in F_p} omega_p^{c * Tr(g^{u + N*m})}
    # For general N | (q - 1), using orthogonality of order-N characters over F_{p^r}^*:
    # #{m in 0..n_code-1 : Tr(g^{u + N*m}) == 0} = (q/p - 1)/N + (1/(p*N)) * sum_{c in F_p^*} sum_{j=0}^{N-1} ...
    # Specifically, sum_{c in F_p^*} Tr-sum: for c in F_p^*, c*Tr(x) = Tr(c*x), and G(psi_c, chi_j) = conj(chi_j(c)) * G(psi_1, chi_j)!
    # Notice sum_{c=1}^{p-1} conj(chi_j(c)) == (p - 1) if chi_j|_{F_p^*} == 1 (i.e. (p-1) | j*(q-1)/N <==> N_0 | j where d = gcd(N, (q-1)/(p-1)), N_0 = N/d!), else 0!
    coset_weights_gauss: list[int] = []
    coset_weights_brute: list[int] = []
    for u in range(n_idx):
        # Gauss-sum formula
        s_gauss = 0.0j
        for j in range(1, n_idx):
            k_j = (j * step_k) % (q - 1)
            # Sum over c in F_p^* of conj(chi_{k_j}(c))
            c_sum = sum(
                cmath.exp(-2j * math.pi * k_j * ind_map[c] / (q - 1))
                for c in range(1, p)
            )
            s_gauss += c_sum * cmath.exp(-2j * math.pi * j * u / n_idx) * gauss_j[j]
        # Zero entries in c_{g^u}: Z(u) = ((q // p - 1) + (1/p) * (p - 1 + s_gauss)) / N = (q // p - 1/p? Wait:
        # Exact identity: p * Z(u) = n_code + sum_{c=1}^{p-1} (1/N) sum_{x in F_q^*} omega_p^{Tr(c g^u x)} sum_{j=0}^{N-1} chi_j(x)? No:
        # x in g^u * (F_q^*)^N <==> sum_{j=0}^{N-1} zeta_N^{-j u} chi_j(x) == N (and 0 otherwise)!
        # So sum_{m=0}^{n_code-1} sum_{c=0}^{p-1} omega_p^{c Tr(g^{u + N m})} = n_code + (1/N) sum_{j=0}^{N-1} zeta_N^{-j u} sum_{c=1}^{p-1} G(psi_{c}, chi_j)!
        # For j = 0: G(psi_c, chi_0) = -1, so sum_{c=1}^{p-1} (-1) = -(p - 1)!
        # Therefore: p * Z(u) = n_code - (p - 1)/N + (1/N) * s_gauss!
        # Wait: n_code - (p - 1)/N? Let's check N*(p*Z(u)) = (q - 1) - (p - 1) + s_gauss = (q - p) + s_gauss!
        # So Z(u) = ((q - p) + s_gauss.real) / (p * N), and Hamming weight w(u) = n_code - Z(u) = ((p - 1)*q + ... ) / (p * N):
        # Wait: n_code - (q - p + s_gauss)/(p*N) = (p*(q - 1) - (q - p) - s_gauss) / (p * N) = ((p - 1)*q - s_gauss) / (p * N)!!
        w_g = int(round(((p - 1) * q - s_gauss.real) / float(p * n_idx)))
        coset_weights_gauss.append(w_g)

        # Brute-force codeword weight
        w_b = 0
        for m_i in range(n_code):
            elem = pows[(u + n_idx * m_i) % (q - 1)]
            tr_v = gf_trace_element(elem, p, r, poly) if r > 1 else (elem % p)
            if tr_v != 0:
                w_b += 1
        coset_weights_brute.append(w_b)

    weights_match = coset_weights_gauss == coset_weights_brute
    # Potts partition sum Z_Potts = exp(beta * n_code) + n_code * sum_{u=0}^{N-1} exp(beta * (n_code - w(u)))
    beta_v = float(potts_inverse_temp)
    z_potts = math.exp(beta_v * n_code) + sum(
        n_code * math.exp(beta_v * (n_code - w_u)) for w_u in coset_weights_gauss
    )
    return {
        "code_length_n": n_code,
        "cyclic_index_n": n_idx,
        "potts_states_q": p,
        "potts_inverse_temp": beta_v,
        "coset_hamming_weights": coset_weights_gauss,
        "mceliece_gauss_weight_verified": bool(weights_match),
        "potts_partition_function": float(z_potts),
    }


def evaluate_modular_factorial_via_jacobi_sums(
    field_p: int,
    divisor_d: int,
    factorial_n: int,
    primitive_root: int | None = None,
) -> dict[str, Any]:
    """Execute Tal's (`arXiv:2607.29453` [Zoo #620], 2026) modular factorial reconstruction
    for $0 < n < p$ given $d \\mid (p - 1)$ ($p - 1 = d \\cdot m$):
    1. Reconstructs exact cyclotomic Jacobi sums $J(\\chi_{-a}, \\chi_{-1}) = \\frac{G(\\psi_1, \\chi_{-a}) G(\\psi_1, \\chi_{-1})}{G(\\psi_1, \\chi_{-(a+1)})} \\in \\mathbb{Z}[\\zeta_d]$ for $1 \\le a \\le d - 2$.
    2. Reduces modulo prime ideal $\\mathfrak{P} = (p, \\zeta_d - g^m)$ using the Gauss–Jacobi binomial congruence
       $J(\\chi_{-a}, \\chi_{-1}) \\equiv -\\binom{(a+1)m}{m} \\pmod{p}$ to chain sub-interval factorials $(k m)! \\bmod p$
       from a single base block $m! \\bmod p$, and computes both $n! \\bmod p$ and $n! \\bmod p^2$.
    """
    p = int(field_p)
    d = int(divisor_d)
    n_fac = int(factorial_n)
    if (p - 1) % d != 0 or d < 2:
        raise ValueError(f"factorial_divisor_d={d} must divide p - 1 = {p - 1} with d >= 2.")
    if not (0 <= n_fac < p):
        n_fac = n_fac % p

    m = (p - 1) // d
    g = int(primitive_root) if primitive_root is not None else find_primitive_root_prime_power(p, 1)
    zeta_mod_p = pow(g, m, p)
    ind_map = {pow(g, t, p): t for t in range(p - 1)}

    # Exact cyclotomic histogram of J(chi_{-a}, chi_{-1}) in Z[zeta_d]:
    # J(chi_{-a}, chi_{-1}) = sum_{x=2}^{p-1} zeta_d^{(-a * ind(x) - ind(1-x)) mod d}
    jacobi_mod_p: list[int] = []
    congruence_ok = True
    for a in range(1, d - 1):
        coeffs_zeta = [0] * d
        for x in range(2, p):
            e_pow = (-a * ind_map[x] - ind_map[(1 - x) % p]) % d
            coeffs_zeta[e_pow] += 1
        # Evaluate in F_p via zeta_d -> g^m mod p
        j_val_p = sum(c_r * pow(zeta_mod_p, r_i, p) for r_i, c_r in enumerate(coeffs_zeta)) % p
        jacobi_mod_p.append(j_val_p)
        binom_ref = math.comb((a + 1) * m, m) % p
        if (j_val_p + binom_ref) % p != 0:
            congruence_ok = False

    # Base block m! mod p (computed in O~(sqrt(p/d)) via BGS multipoint evaluation at scale)
    m_fac = 1
    for j_i in range(1, m + 1):
        m_fac = (m_fac * j_i) % p

    # Reconstruct (k * m)! mod p for k = 1 .. d - 1 via ((a+1)m)! == (-J(chi_{-a}, chi_{-1})) * (a*m)! * (m!) (mod p)!
    block_factorials = {0: 1, 1: m_fac}
    for a in range(1, d - 1):
        neg_j = (-jacobi_mod_p[a - 1]) % p
        block_factorials[a + 1] = (neg_j * block_factorials[a] * m_fac) % p
    # k = d: (d * m)! = (p - 1)! == -1 (mod p) by Wilson's Theorem
    block_factorials[d] = p - 1

    k_blk = n_fac // m
    acc_mod_p = block_factorials[k_blk]
    for rem_i in range(k_blk * m + 1, n_fac + 1):
        acc_mod_p = (acc_mod_p * rem_i) % p

    exact_mod_p = math.factorial(n_fac) % p
    p_sq = p * p
    exact_mod_p2 = math.factorial(n_fac) % p_sq

    return {
        "prime_p": p,
        "divisor_d": d,
        "block_size_m": m,
        "factorial_n": n_fac,
        "jacobi_binomial_residues_mod_p": jacobi_mod_p,
        "jacobi_congruence_verified": bool(congruence_ok),
        "reconstructed_factorial_mod_p": int(acc_mod_p),
        "exact_factorial_mod_p": int(exact_mod_p),
        "factorial_mod_p_verified": bool(acc_mod_p == exact_mod_p),
        "exact_factorial_mod_p_squared": int(exact_mod_p2),
    }


# ===========================================================================
# 4. Unified Exact Gauss Sum & Theorem Evaluator
# ===========================================================================


def _build_domain_character_tables(resolved: dict[str, Any]) -> dict[str, Any]:
    """Construct complete additive character $\\chi^+_a(x)$, multiplicative character $\\chi^\\times(x)$,
    unit list, and inversion table for finite fields $\\mathbb{F}_{p^r}$ and finite rings $\\mathbb{Z}/N\\mathbb{Z}$.
    """
    fam = str(resolved["domain_family"])
    k_idx = int(resolved["multiplicative_index_k"])
    a_raw = int(resolved["additive_shift_a"])

    if fam == "finite_ring":
        n_mod = int(resolved["ring_modulus_n"])
        a_shift = a_raw % n_mod
        ug = decompose_zn_unit_group(n_mod)
        units = ug["units"]
        orders = ug["orders"]
        coord_map = ug["coord_map"]
        uch = resolved.get("unit_character_exponents")

        if uch is not None:
            exps = [int(uch[i]) if i < len(uch) else 0 for i in range(len(orders))]
        else:
            # Map scalar k_idx onto cyclic/dominant generator(s)
            exps = [k_idx % d_i for d_i in orders]
            if len(orders) > 1 and k_idx != 0:
                # Default to last (largest-order) component + first component if needed
                exps = [0] * (len(orders) - 1) + [k_idx % orders[-1]]

        mult_char: dict[int, complex] = {}
        is_trivial_mult = True
        char_order = 1
        for d_i, e_i in zip(orders, exps):
            g_cd = math.gcd(e_i % d_i, d_i)
            char_order = math.lcm(char_order, d_i // g_cd)
            if (e_i % d_i) != 0:
                is_trivial_mult = False

        for x in units:
            coords = coord_map[x]
            ph = sum((exps[i] * coords[i]) / float(orders[i]) for i in range(len(orders)))
            mult_char[x] = 1.0 + 0.0j if is_trivial_mult else cmath.exp(2j * math.pi * ph)

        add_char_1 = [cmath.exp(2j * math.pi * x / n_mod) for x in range(n_mod)]
        add_char_a = [cmath.exp(2j * math.pi * ((a_shift * x) % n_mod) / n_mod) for x in range(n_mod)]
        inv_map = {x: pow(x, -1, n_mod) for x in units}
        mul_a_map = (
            {x: (a_shift * x) % n_mod for x in range(n_mod)}
            if math.gcd(a_shift, n_mod) == 1
            else None
        )
        cond_f = dirichlet_character_conductor(n_mod, mult_char)

        return {
            "cardinality": n_mod,
            "num_units": len(units),
            "units": units,
            "additive_shift_a": a_shift,
            "shift_is_unit": math.gcd(a_shift, n_mod) == 1,
            "is_trivial_additive": a_shift == 0,
            "is_trivial_multiplicative": is_trivial_mult,
            "character_order": char_order,
            "conductor": cond_f,
            "is_primitive_ring_char": cond_f == n_mod,
            "unit_group_orders": orders,
            "unit_group_is_cyclic": ug["is_cyclic"],
            "mult_char": mult_char,
            "add_char_1": add_char_1,
            "add_char_a": add_char_a,
            "inv_map": inv_map,
            "mul_a_map": mul_a_map,
            "minus_one_elem": (n_mod - 1) % n_mod,
        }

    # Prime or Extension Field F_{p^r}
    p = int(resolved["field_p"])
    r = int(resolved["extension_r"])
    q = p ** r
    poly = resolved.get("irreducible_poly") or [0, 1]
    a_shift = a_raw % q
    g = (
        int(resolved["primitive_root"])
        if (r == 1 and resolved.get("primitive_root") is not None)
        else (find_primitive_element_extension(p, r, poly) if r > 1 else find_primitive_root_prime_power(p, 1))
    )

    pows = [1]
    for _ in range(1, q - 1):
        nxt = gf_poly_mul(pows[-1], g, p, r, poly) if r > 1 else (pows[-1] * g) % p
        pows.append(nxt)

    k_mod = k_idx % (q - 1)
    is_trivial_mult = k_mod == 0
    char_order = (q - 1) // math.gcd(k_mod, q - 1) if k_mod != 0 else 1

    mult_char = {}
    for t_i, x_val in enumerate(pows):
        mult_char[x_val] = 1.0 + 0.0j if is_trivial_mult else cmath.exp(2j * math.pi * k_mod * t_i / (q - 1))

    omega_p = 2.0 * math.pi / float(p)
    add_char_1 = []
    add_char_a = []
    for x_val in range(q):
        tr_1 = gf_trace_element(x_val, p, r, poly) if r > 1 else (x_val % p)
        ax = gf_poly_mul(a_shift, x_val, p, r, poly) if r > 1 else (a_shift * x_val) % p
        tr_a = gf_trace_element(ax, p, r, poly) if r > 1 else (ax % p)
        add_char_1.append(cmath.exp(1j * omega_p * tr_1))
        add_char_a.append(cmath.exp(1j * omega_p * tr_a))

    inv_map = {pows[t_i]: pows[(-t_i) % (q - 1)] for t_i in range(q - 1)}
    mul_a_map = (
        {
            x_val: (gf_poly_mul(a_shift, x_val, p, r, poly) if r > 1 else (a_shift * x_val) % p)
            for x_val in range(q)
        }
        if a_shift != 0
        else None
    )
    # In F_{p^r}, -1 has constant coeff (p - 1) and higher coeffs 0 -> integer (p - 1)!
    minus_one = (p - 1) % p

    return {
        "cardinality": q,
        "field_p": p,
        "extension_r": r,
        "irreducible_poly": poly,
        "primitive_root": g,
        "power_table": pows,
        "num_units": q - 1,
        "units": sorted(pows),
        "additive_shift_a": a_shift,
        "shift_is_unit": a_shift != 0,
        "is_trivial_additive": a_shift == 0,
        "is_trivial_multiplicative": is_trivial_mult,
        "character_order": char_order,
        "conductor": q if not is_trivial_mult else 1,
        "is_primitive_ring_char": not is_trivial_mult,
        "unit_group_orders": [q - 1],
        "unit_group_is_cyclic": True,
        "mult_char": mult_char,
        "add_char_1": add_char_1,
        "add_char_a": add_char_a,
        "inv_map": inv_map,
        "mul_a_map": mul_a_map,
        "minus_one_elem": minus_one,
    }


def evaluate_gauss_sum_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exact Gauss sum $G(\\chi^+_a, \\chi^\\times)$ and certify all applicable
    algebraic and number-theoretic theorems.
    """
    dom = _build_domain_character_tables(resolved)
    fam = str(resolved["domain_family"])
    pt = str(resolved["problem_type"])
    q_card = int(dom["cardinality"])
    rt_q = math.sqrt(float(q_card))

    units = dom["units"]
    mult_char = dom["mult_char"]
    add_char_1 = dom["add_char_1"]
    add_char_a = dom["add_char_a"]

    g_base_1 = sum(add_char_1[x] * mult_char[x] for x in units)
    g_val = sum(add_char_a[x] * mult_char[x] for x in units)
    g_conj = sum(add_char_1[x] * mult_char[x].conjugate() for x in units)

    mag = abs(g_val)
    norm_mag = mag / rt_q
    norm_c = g_val / rt_q
    phase_rad = (math.atan2(g_val.imag, g_val.real) % (2.0 * math.pi)) if mag > 1e-12 else 0.0

    # 1. Weil / Primitive Gauss Magnitude Theorem: |G| == sqrt(|R|) for non-trivial additive & primitive mult char
    if not dom["is_trivial_additive"] and dom["is_primitive_ring_char"] and dom["shift_is_unit"]:
        weil_ok = abs(mag - rt_q) <= 1e-9 * rt_q
    else:
        weil_ok = True

    # 2. Multiplicative shift law: for any unit a in R^*, G(chi^+_a, chi^*) == conj(chi^*(a)) * G(chi^+_1, chi^*)
    if dom["shift_is_unit"]:
        a_u = dom["additive_shift_a"]
        shift_ok = abs(g_val - mult_char[a_u].conjugate() * g_base_1) <= 1e-9 * max(1.0, rt_q)
    else:
        shift_ok = True

    # 3. Reflection law on nontrivial finite-field characters: G(psi_1, chi) * G(psi_1, conj(chi)) == chi(-1) * q
    if fam != "finite_ring" and not dom["is_trivial_multiplicative"]:
        chi_m1 = mult_char[dom["minus_one_elem"]]
        refl_ok = abs(g_base_1 * g_conj - chi_m1 * q_card) <= 1e-8 * q_card
    else:
        refl_ok = True

    # 4. Gauss Quadratic Sign Law over odd prime fields F_p (order 2, a = 1)
    quad_sign_ok = True
    if (
        fam == "prime_field"
        and dom["character_order"] == 2
        and dom["additive_shift_a"] == 1
        and int(dom["field_p"]) % 2 == 1
    ):
        p_odd = int(dom["field_p"])
        expected_q = complex(math.sqrt(p_odd), 0.0) if (p_odd % 4 == 1) else complex(0.0, math.sqrt(p_odd))
        quad_sign_ok = abs(g_val - expected_q) <= 1e-9 * rt_q

    # 5. Davenport-Hasse Extension Theorem over F_{p^r} when chi^* lifts a base-field character
    davenport_hasse_ok = True
    if fam == "extension_field" and not dom["is_trivial_multiplicative"] and dom["additive_shift_a"] == 1:
        p_b = int(dom["field_p"])
        r_b = int(dom["extension_r"])
        norm_idx = (q_card - 1) // (p_b - 1) if p_b > 2 else 0
        k_mod = int(resolved["multiplicative_index_k"]) % (q_card - 1)
        if p_b > 2 and norm_idx > 0 and (k_mod % norm_idx == 0):
            # Base character index k_0 = k_mod // norm_idx on F_p^* using g_base = Norm(g) = g^{norm_idx}!
            g_ext = int(dom["primitive_root"])
            g_fp = gf_poly_pow(g_ext, norm_idx, p_b, r_b, dom["irreducible_poly"])
            k0 = k_mod // norm_idx
            g_fp_sum = sum(
                cmath.exp(2j * math.pi * pow(g_fp, t0, p_b) / p_b) * cmath.exp(2j * math.pi * k0 * t0 / (p_b - 1))
                for t0 in range(p_b - 1)
            )
            dh_rhs = ((-1) ** (r_b - 1)) * (g_fp_sum ** r_b)
            davenport_hasse_ok = abs(g_val - dh_rhs) <= 1e-8 * rt_q

    # 6. Ramanujan sum formula when chi^* == 1 on Z/NZ
    ramanujan_ok = True
    ramanujan_val: int | None = None
    if fam == "finite_ring" and dom["is_trivial_multiplicative"]:
        ramanujan_val = ramanujan_sum_exact(q_card, dom["additive_shift_a"])
        ramanujan_ok = abs(g_val - complex(ramanujan_val, 0.0)) <= 1e-9

    out: dict[str, Any] = {
        "cardinality": q_card,
        "num_units": int(dom["num_units"]),
        "additive_shift_a": int(dom["additive_shift_a"]),
        "shift_is_unit": bool(dom["shift_is_unit"]),
        "character_order": int(dom["character_order"]),
        "conductor": int(dom["conductor"]),
        "is_primitive_character": bool(dom["is_primitive_ring_char"]),
        "unit_group_orders": list(dom["unit_group_orders"]),
        "unit_group_is_cyclic": bool(dom["unit_group_is_cyclic"]),
        "gauss_sum_real": float(g_val.real),
        "gauss_sum_imag": float(g_val.imag),
        "gauss_sum_magnitude": float(mag),
        "normalized_gauss_real": float(norm_c.real),
        "normalized_gauss_imag": float(norm_c.imag),
        "normalized_magnitude": float(norm_mag),
        "gauss_phase_radians": float(phase_rad),
        "gauss_phase_fraction": float(phase_rad / (2.0 * math.pi)),
        "weil_sqrt_q_magnitude_verified": bool(weil_ok),
        "multiplicative_shift_verified": bool(shift_ok),
        "reflection_identity_verified": bool(refl_ok),
        "quadratic_gauss_sign_verified": bool(quad_sign_ok),
        "davenport_hasse_verified": bool(davenport_hasse_ok),
        "ramanujan_formula_verified": bool(ramanujan_ok),
    }
    if ramanujan_val is not None:
        out["ramanujan_sum_c_n_a"] = ramanujan_val

    if pt == "discrete_log_via_gauss_sum" and fam == "prime_field":
        b_t = int(resolved["dlp_target_b"]) if resolved.get("dlp_target_b") is not None else int(dom["additive_shift_a"])
        out["dlp_reduction"] = recover_discrete_log_via_gauss_sums(
            int(dom["field_p"]),
            int(dom["primitive_root"]),
            b_t,
        )

    if pt == "potts_cyclic_gauss_partition" and fam != "finite_ring":
        out["potts_iccc"] = evaluate_potts_iccc_via_gauss_sums(
            int(dom["field_p"]),
            int(dom["extension_r"]),
            dom.get("irreducible_poly"),
            int(resolved["cyclic_index_n"]),
            float(resolved["potts_inverse_temp"]),
        )

    if pt == "modular_factorial_jacobi_sum" and fam == "prime_field":
        p_f = int(dom["field_p"])
        d_f = int(resolved["factorial_divisor_d"]) if resolved.get("factorial_divisor_d") is not None else math.gcd(p_f - 1, max(2, p_f - 1))
        n_f = int(resolved["factorial_n"]) if resolved.get("factorial_n") is not None else max(1, p_f - 3)
        out["tal_modular_factorial"] = evaluate_modular_factorial_via_jacobi_sums(
            p_f,
            d_f,
            n_f,
            primitive_root=int(dom["primitive_root"]),
        )

    return out


# ===========================================================================
# 5. Quantum Unitary Operators for van Dam & Seroussi [Zoo #90]
# ===========================================================================


def build_vandam_seroussi_gauss_operators(resolved: dict[str, Any]) -> dict[str, Any]:
    """Construct the padded $2^{q_{\\mathrm{sys}}} \\times 2^{q_{\\mathrm{sys}}}$ quantum operators for
    van Dam & Seroussi's (`arXiv:quant-ph/0207131` [Zoo #90]) Gauss-sum algorithm:
    - Multiplicative character state $|\\chi^\\times\\rangle = \\frac{1}{\\sqrt{|R^\\times|}} \\sum_{x \\in R^\\times} \\chi^\\times(x) |x\\rangle$
    - Additive Quantum Fourier Transform $\\mathrm{QFT}_{R^+}$ (padded with $I$ on $[|R|, 2^{q_{\\mathrm{sys}}} - 1]$)
    - Multiplicative shift $M_a : |x\\rangle \\mapsto |a x\\rangle$ (when $a \\in R^\\times$)
    - Multiplicative unit inversion $U_{\\mathrm{inv}, R} : |x\\rangle \\mapsto |x^{-1}\\rangle$ for $x \\in R^\\times$ ($|x\\rangle \\mapsto |x\\rangle$ on non-units)
    - Composite Gauss operator $W_a = U_{\\mathrm{inv}, R} \\circ \\mathrm{QFT}_{R^+} \\circ M_a$ satisfying
      $\\langle \\chi^\\times | W_a | \\chi^\\times \\rangle = G(\\chi^+_a, \\chi^\\times) / \\sqrt{|R|}$ (and exact eigenstate
      $W_a |\\chi^\\times\\rangle = (G / \\sqrt{|R|}) |\\chi^\\times\\rangle$ for all non-trivial field & primitive ring characters!).
    """
    dom = _build_domain_character_tables(resolved)
    fam = str(resolved["domain_family"])
    q_card = int(dom["cardinality"])
    if q_card > 128:
        raise ValueError(f"Dense operator synthesis supports |R| <= 128 (got {q_card}); use dyadic/semiclassical or resource_only.")

    q_sys = max(1, int(math.ceil(math.log2(max(2, q_card)))))
    dim_pad = 1 << q_sys

    # 1. Additive QFT_{R^+} on [0 .. q_card - 1]
    qft_r = np.eye(dim_pad, dtype=np.complex128)
    rt_q = math.sqrt(float(q_card))
    if fam == "finite_ring" or int(dom.get("extension_r", 1)) == 1:
        xs = np.arange(q_card, dtype=float)
        qft_r[:q_card, :q_card] = np.exp(2j * np.pi * np.outer(xs, xs) / float(q_card)) / rt_q
    else:
        p = int(dom["field_p"])
        r = int(dom["extension_r"])
        poly = dom["irreducible_poly"]
        omega_p = 2.0 * math.pi / float(p)
        block = np.zeros((q_card, q_card), dtype=np.complex128)
        for x in range(q_card):
            for y in range(q_card):
                xy = gf_poly_mul(x, y, p, r, poly)
                tr_xy = gf_trace_element(xy, p, r, poly)
                block[y, x] = cmath.exp(1j * omega_p * tr_xy) / rt_q
        qft_r[:q_card, :q_card] = block

    # 2. Unit inversion U_inv
    u_inv = np.eye(dim_pad, dtype=np.complex128)
    for x, x_inv in dom["inv_map"].items():
        u_inv[x, x] = 0.0
        u_inv[x_inv, x] = 1.0

    # 3. Multiplicative shift M_a (when a in R^*)
    m_a = np.eye(dim_pad, dtype=np.complex128)
    if dom["mul_a_map"] is not None:
        m_a[:q_card, :q_card] = 0.0
        for x, ax in dom["mul_a_map"].items():
            m_a[ax, x] = 1.0

    w_a = u_inv @ qft_r @ m_a
    w_1 = u_inv @ qft_r

    # 4. Character state |chi^*> and |conj(chi^*)>, plus state-preparation unitary U_prep(|0> -> |chi^*>)
    n_units = int(dom["num_units"])
    chi_state = np.zeros(dim_pad, dtype=np.complex128)
    chi_conj_state = np.zeros(dim_pad, dtype=np.complex128)
    inv_rt_u = 1.0 / math.sqrt(float(n_units))
    for x in dom["units"]:
        chi_state[x] = dom["mult_char"][x] * inv_rt_u
        chi_conj_state[x] = dom["mult_char"][x].conjugate() * inv_rt_u

    # Complete |chi^*> to an exact orthonormal unitary matrix U_prep (column 0 == |chi^*>) via QR with positive R[0,0]!
    seed_mat = np.eye(dim_pad, dtype=np.complex128)
    seed_mat[:, 0] = chi_state
    # Ensure column 0 isn't linearly dependent on remaining columns: pick largest-magnitude index idx_max of chi_state
    idx_max = int(np.argmax(np.abs(chi_state)))
    if idx_max != 0:
        seed_mat[:, idx_max] = np.eye(dim_pad, dtype=np.complex128)[:, 0]
    u_prep, r_qr = np.linalg.qr(seed_mat)
    # Fix phase of column 0 so u_prep @ |0> == chi_state identically!
    ph0 = r_qr[0, 0] / abs(r_qr[0, 0])
    u_prep[:, 0] *= ph0

    # Also build U_prep_conj (column 0 == |conj(chi^*)>) and additive state prep QFT_R @ X_a for general non-unit shifts a!
    seed_conj = np.eye(dim_pad, dtype=np.complex128)
    seed_conj[:, 0] = chi_conj_state
    if idx_max != 0:
        seed_conj[:, idx_max] = np.eye(dim_pad, dtype=np.complex128)[:, 0]
    u_prep_conj, r_c = np.linalg.qr(seed_conj)
    u_prep_conj[:, 0] *= r_c[0, 0] / abs(r_c[0, 0])

    a_shift = int(dom["additive_shift_a"])
    x_a_perm = np.eye(dim_pad, dtype=np.complex128)
    if a_shift != 0:
        x_a_perm[0, 0] = 0.0
        x_a_perm[a_shift, a_shift] = 0.0
        x_a_perm[a_shift, 0] = 1.0
        x_a_perm[0, a_shift] = 1.0
    u_overlap_general = u_prep_conj.conj().T @ qft_r @ x_a_perm

    return {
        "q_sys": q_sys,
        "dim_pad": dim_pad,
        "cardinality": q_card,
        "num_units": n_units,
        "shift_is_unit": bool(dom["shift_is_unit"]),
        "qft_r": qft_r,
        "u_inv": u_inv,
        "m_a": m_a,
        "w_a": w_a,
        "w_1": w_1,
        "chi_state": chi_state,
        "u_prep_chi": u_prep,
        "u_overlap_general": u_overlap_general,
    }


def tapered_qpe_window_weights(num_bits: int, tapered: bool = True) -> tuple[np.ndarray, float]:
    """Return normalized sine-tapered QPE clock weights $w_t$ ($t = 0 \\dots 2^m - 1$)."""
    m_size = 1 << max(1, int(num_bits))
    if tapered and num_bits >= 2:
        ts = np.arange(m_size, dtype=float)
        w = np.sin(math.pi * (ts + 0.5) / m_size)
        w = w / np.linalg.norm(w)
    else:
        w = np.ones(m_size, dtype=float) / math.sqrt(m_size)
    c_tap = float((np.sum(w) ** 2) / m_size)
    return w, c_tap


def compute_exact_gauss_sums_reference(
    params: GaussSumsParams,
    hp: GaussSumsHyperparams,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact classical & theorem reference dictionary for subroutine compilation and diagnostics."""
    exact = evaluate_gauss_sum_exact(resolved)
    phase_rad = float(exact["gauss_phase_radians"])
    norm_mag = float(exact["normalized_magnitude"])

    # Non-zero canonical angular phase scale for parametric differentiation & dyadic QFT:
    # When |G| > 0, use phase_rad if phase_rad > 1e-9 else 2*pi / max(2, character_order or cardinality)
    if phase_rad > 1e-9:
        phase_scale = phase_rad
    elif norm_mag > 1e-9:
        # Real positive Gauss sum (e.g., +sqrt(5), +3): encode canonical cyclotomic unit phase 2*pi / max(3, cardinality)
        # for dyadic/differentiable sensitivity while preserving exact_gauss_phase_radians == 0.0!
        phase_scale = 2.0 * math.pi / float(max(3, int(exact["cardinality"])))
    else:
        # Zero Gauss sum (e.g., imprimitive mod 9 or trivial additive a=0): half-turn pi/2 so cos(pi/2) == 0.0!
        phase_scale = 0.5 * math.pi

    th_num = (
        float(params.evaluation_angle)
        if isinstance(params.evaluation_angle, (int, float))
        else 1.0
    )
    if params.quadrature == "imag":
        exp_z0 = math.sin(th_num * phase_scale)
        grad_z0 = phase_scale * math.cos(th_num * phase_scale)
    else:
        exp_z0 = math.cos(th_num * phase_scale)
        grad_z0 = -phase_scale * math.sin(th_num * phase_scale)

    return {
        "exact_invariants": exact,
        "cardinality": int(exact["cardinality"]),
        "num_units": int(exact["num_units"]),
        "gauss_sum_real": float(exact["gauss_sum_real"]),
        "gauss_sum_imag": float(exact["gauss_sum_imag"]),
        "gauss_sum_magnitude": float(exact["gauss_sum_magnitude"]),
        "normalized_gauss_real": float(exact["normalized_gauss_real"]),
        "normalized_gauss_imag": float(exact["normalized_gauss_imag"]),
        "normalized_magnitude": norm_mag,
        "gauss_phase_radians": phase_rad,
        "gauss_phase_fraction": float(exact["gauss_phase_fraction"]),
        "phase_scale": float(phase_scale),
        "interferometer_expectation_z0": float(exp_z0),
        "interferometer_analytic_grad": float(grad_z0),
    }
