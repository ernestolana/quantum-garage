"""Shared representation-theoretic builders, Standard & Semistandard Young Tableaux,
Young–Yamanouchi orthogonal generators, Beals $S_n$ QFT, Alternating $A_n$ Clifford
splittings, Bacon–Chuang–Harrow Schur–Weyl & Gelfand–Tsetlin bases, $\\mathrm{Spin}(2m)$
Majorana generators, Clements Givens decompositions, and exact Kronecker / LR / Kostka /
Plethysm / Character-Row-Sum evaluators for *Matrix Elements and Multiplicity Coefficients
of Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations, product
import math
from typing import Any, Sequence
import numpy as np
from scipy.linalg import expm

from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import (
    GroupRepresentationHyperparams,
    GroupRepresentationParams,
    conjugate_partition,
    decompose_permutation_adjacent_transpositions,
    enumerate_partitions,
    hook_length_dimension,
    is_self_conjugate_partition,
    normalize_partition,
    resolve_group_representation_specification,
    weyl_unitary_irrep_dimension,
)


# ===========================================================================
# 1. Standard Young Tableaux & Young–Yamanouchi Orthogonal Irreps of S_n / A_n
# ===========================================================================


def generate_standard_young_tableaux(partition: Sequence[int]) -> list[dict[int, tuple[int, int]]]:
    """Generate all Standard Young Tableaux (SYTs) of shape $\\lambda \\vdash n$ ordered canonically
    by Yamanouchi word $(r_n, r_{n-1}, \\dots, r_1)$ (so the subgroup chain $S_1 \\subset \\dots \\subset S_n$
    is strictly block-adapted, matching Beals [Zoo #196] and Jordan [Zoo #106]).
    """
    lam = normalize_partition(partition)
    n = sum(lam)
    if n == 0:
        return [{}]

    def _build(k: int) -> list[tuple[tuple[int, ...], dict[int, tuple[int, int]]]]:
        if k == 0:
            return [(tuple([0] * len(lam)), {})]
        prev = _build(k - 1)
        out: list[tuple[tuple[int, ...], dict[int, tuple[int, int]]]] = []
        for shape, pos in prev:
            for r in range(len(lam)):
                c = shape[r]
                if c < lam[r] and (r == 0 or shape[r - 1] > c):
                    ns = list(shape)
                    ns[r] += 1
                    np_d = dict(pos)
                    np_d[k] = (r, c)
                    out.append((tuple(ns), np_d))
        return out

    syts = [pos for _, pos in _build(n)]
    syts.sort(key=lambda p: tuple(p[k][0] for k in range(n, 0, -1)))
    return syts


def young_orthogonal_adjacent_generator(
    partition: Sequence[int],
    r_index_1based: int,
    syts: list[dict[int, tuple[int, int]]] | None = None,
) -> np.ndarray:
    """Build Young's exact real orthogonal symmetric matrix $\\rho_\\lambda(s_r)$ for Coxeter
    generator $s_r = (r, r+1)$ ($1 \\le r \\le n-1$) via axial distance $\\Delta_r(T) = \\mathrm{ct}(r+1) - \\mathrm{ct}(r)$:
    $$\\rho_\\lambda(s_r)|T\\rangle = \\frac{1}{\\Delta_r(T)}|T\\rangle + \\sqrt{1 - \\frac{1}{\\Delta_r(T)^2}}|s_r T\\rangle.$$
    """
    lam = normalize_partition(partition)
    if syts is None:
        syts = generate_standard_young_tableaux(lam)
    d = len(syts)
    n = sum(lam)
    if not (1 <= r_index_1based < n):
        raise ValueError(f"Coxeter generator index r={r_index_1based} out of range 1..{n - 1}.")
    key_map = {tuple(p[k] for k in range(1, n + 1)): idx for idx, p in enumerate(syts)}
    mat = np.zeros((d, d), dtype=float)
    for idx, p in enumerate(syts):
        r1, c1 = p[r_index_1based]
        r2, c2 = p[r_index_1based + 1]
        axial = float((c2 - r2) - (c1 - r1))
        mat[idx, idx] = 1.0 / axial
        swapped = tuple(
            p[r_index_1based + 1]
            if k == r_index_1based
            else (p[r_index_1based] if k == r_index_1based + 1 else p[k])
            for k in range(1, n + 1)
        )
        if swapped in key_map:
            j = key_map[swapped]
            if j != idx:
                mat[j, idx] = math.sqrt(max(0.0, 1.0 - 1.0 / (axial * axial)))
    return mat


def young_orthogonal_irrep_matrix(
    partition: Sequence[int],
    perm: Sequence[int],
    syts: list[dict[int, tuple[int, int]]] | None = None,
) -> np.ndarray:
    """Evaluate exact $d_\\lambda \\times d_\\lambda$ Young–Yamanouchi orthogonal matrix $\\rho_\\lambda(\\pi)$."""
    lam = normalize_partition(partition)
    if syts is None:
        syts = generate_standard_young_tableaux(lam)
    d = len(syts)
    n = sum(lam)
    if n <= 1:
        return np.ones((1, 1), dtype=float)
    p_info = decompose_permutation_adjacent_transpositions(perm)
    gens = {r: young_orthogonal_gen_cached(lam, r, syts) for r in set(p_info["coxeter_word"])}
    mat = np.eye(d, dtype=float)
    for r in p_info["coxeter_word"]:
        mat = mat @ gens[r]
    return mat


def young_orthogonal_gen_cached(
    lam: tuple[int, ...],
    r: int,
    syts: list[dict[int, tuple[int, int]]],
) -> np.ndarray:
    return young_orthogonal_adjacent_generator(lam, r, syts)


def build_beals_symmetric_qft_matrix(degree_n: int) -> dict[str, Any]:
    """Construct exact Peter–Weyl / Beals Quantum Fourier Transform $U_{\\mathrm{QFT}_{S_n}}$
    on $\\mathbb{C}[S_n]$ ($\\dim = n!$) satisfying
    $$U_{\\mathrm{QFT}_{S_n}} L(h) U_{\\mathrm{QFT}_{S_n}}^\\dagger = \\bigoplus_{\\lambda \\vdash n} \\left(\\rho_\\lambda(h) \\otimes I_{d_\\lambda}\\right),$$
    where $L(h)|g\\rangle = |h g\\rangle$ is the left-regular representation [Beals 1997, Zoo #196].
    """
    n = int(degree_n)
    perms = list(permutations(range(n)))
    order_g = len(perms)
    perm_to_idx = {p: idx for idx, p in enumerate(perms)}
    parts = enumerate_partitions(n)

    rows: list[list[float]] = []
    block_offsets: dict[tuple[int, ...], tuple[int, int]] = {}
    cursor = 0
    for lam in parts:
        syts = generate_standard_young_tableaux(lam)
        d = len(syts)
        block_offsets[lam] = (cursor, d)
        scale = math.sqrt(d / float(order_g))
        mats = [young_orthogonal_irrep_matrix(lam, p, syts) for p in perms]
        # Basis order |(lam, mult_j, row_i)> so each fixed mult_j carries an exact copy of rho_lam(h)!
        for j_mult in range(d):
            for i_row in range(d):
                rows.append([scale * float(mats[g_idx][i_row, j_mult]) for g_idx in range(order_g)])
        cursor += d * d

    u_qft = np.asarray(rows, dtype=complex)
    return {
        "u_qft": u_qft,
        "permutations": perms,
        "perm_to_idx": perm_to_idx,
        "block_offsets": block_offsets,
        "order": order_g,
    }


def build_alternating_clifford_splitting(
    partition: Sequence[int],
) -> dict[str, Any]:
    """Construct Jordan's [Zoo #106] Clifford-theory splitting basis for $\\rho_\\lambda|_{A_n}$:
    - If $\\lambda \\ne \\lambda'$, $\\rho_\\lambda|_{A_n}$ is already irreducible of dimension $d_\\lambda$.
    - If $\\lambda = \\lambda'$ ($n \\ge 2$), constructs the bipartite SYT-transpose intertwiner
      $J_\\lambda|T\\rangle = \\varepsilon(T)|T^t\\rangle$ satisfying $J_\\lambda \\rho_\\lambda(s_r) = -\\rho_\\lambda(s_r) J_\\lambda$
      for all $1 \\le r < n$, normalizes the Hermitian involution $S_\\lambda \\in \\{J_\\lambda, -i J_\\lambda\\}$
      ($S_\\lambda^2 = I$), and returns the unitary $U_{\\mathrm{split}}$ block-diagonalizing every
      even $\\pi \\in A_n$ into $\\rho_\\lambda^+(\\pi) \\oplus \\rho_\\lambda^-(\\pi)$ of dimension $d_\\lambda / 2$ each!
    """
    lam = normalize_partition(partition)
    syts = generate_standard_young_tableaux(lam)
    d = len(syts)
    n = sum(lam)
    if not is_self_conjugate_partition(lam) or d < 2:
        return {
            "is_split": False,
            "u_split": np.eye(d, dtype=complex),
            "plus_indices": list(range(d)),
            "minus_indices": list(range(d)),
            "irrep_dimension": d,
        }

    key_map = {tuple(p[k] for k in range(1, n + 1)): idx for idx, p in enumerate(syts)}
    eps = [0] * d
    for start in range(d):
        if eps[start] != 0:
            continue
        eps[start] = 1
        queue = [start]
        while queue:
            u = queue.pop(0)
            p = syts[u]
            for r in range(1, n):
                sk = tuple(p[r + 1] if k == r else (p[r] if k == r + 1 else p[k]) for k in range(1, n + 1))
                if sk in key_map and key_map[sk] != u:
                    v = key_map[sk]
                    if eps[v] == 0:
                        eps[v] = -eps[u]
                        queue.append(v)

    j_mat = np.zeros((d, d), dtype=complex)
    for idx, p in enumerate(syts):
        tk = tuple((p[k][1], p[k][0]) for k in range(1, n + 1))
        j_mat[key_map[tk], idx] = float(eps[idx])

    j2_sign = 1 if float(np.real((j_mat @ j_mat)[0, 0])) > 0.0 else -1
    s_herm = j_mat if j2_sign == 1 else (-1j * j_mat)
    evals, evecs = np.linalg.eigh(s_herm)
    plus_cols = [i for i, ev in enumerate(evals) if ev > 0.0]
    minus_cols = [i for i, ev in enumerate(evals) if ev <= 0.0]
    u_split = evecs[:, plus_cols + minus_cols]
    half = d // 2
    return {
        "is_split": True,
        "j_square_sign": j2_sign,
        "u_split": u_split,
        "plus_indices": list(range(half)),
        "minus_indices": list(range(half, d)),
        "irrep_dimension": half,
    }


# ===========================================================================
# 2. Bacon–Chuang–Harrow Schur–Weyl, Gelfand–Tsetlin, Spinor & Fermionic Irreps
# ===========================================================================


def build_schur_weyl_and_gelfand_tsetlin_basis(
    partition: Sequence[int],
    lie_rank_d: int,
) -> dict[str, Any]:
    """Construct the canonical Gelfand–Tsetlin / Schur–Weyl isometric basis
    $B_{\\mathrm{GT}} \\in \\mathbb{C}^{d^k \\times m_\\lambda^d}$ ($k = |\\lambda|$) inside $(\\mathbb{C}^d)^{\\otimes k}$
    and full Schur unitary $U_{\\mathrm{Schur}} \\in U(d^k)$ decoupling
    $$U_{\\mathrm{Schur}} (U^{\\otimes k}) U_{\\mathrm{Schur}}^\\dagger = \\bigoplus_{\\mu \\vdash_d k} \\left(Q_\\mu(U) \\otimes I_{d_\\mu}\\right)$$
    [Bacon, Chuang & Harrow 2007, Zoo #197; Jordan 2008, Zoo #106].
    """
    lam = normalize_partition(partition)
    d = int(lie_rank_d)
    k = sum(lam)
    dim_tot = d**k
    if k == 0:
        return {
            "b_gt": np.ones((1, 1), dtype=complex),
            "u_schur": np.ones((1, 1), dtype=complex),
            "block_offsets": {(): (0, 1, 1)},
            "tensor_dim": 1,
        }

    # Build permutation action L(pi) on (C^d)^{\otimes k}: L(pi)|i_0...i_{k-1}> = |i_{pi^{-1}(0)}...i_{pi^{-1}(k-1)}>
    perms = list(permutations(range(k)))
    p_mats: dict[tuple[int, ...], np.ndarray] = {}
    for perm in perms:
        inv_p = [0] * k
        for idx, val in enumerate(perm):
            inv_p[val] = idx
        p_m = np.zeros((dim_tot, dim_tot), dtype=float)
        for tup in product(range(d), repeat=k):
            in_idx = 0
            out_idx = 0
            for pos_q in range(k):
                in_idx = in_idx * d + tup[pos_q]
                out_idx = out_idx * d + tup[inv_p[pos_q]]
            p_m[out_idx, in_idx] = 1.0
        p_mats[perm] = p_m

    # Lie algebra generators E_{a,b} on (C^d)^{\otimes k} for canonical Gelfand-Tsetlin weight/Casimir resolution
    def _lie_gen(a: int, b: int) -> np.ndarray:
        e_ab = np.zeros((d, d), dtype=complex)
        e_ab[a, b] = 1.0
        id_d = np.eye(d, dtype=complex)
        acc = np.zeros((dim_tot, dim_tot), dtype=complex)
        for slot in range(k):
            op = np.array([[1.0]], dtype=complex)
            for s2 in range(k):
                op = np.kron(op, e_ab if s2 == slot else id_d)
            acc += op
        return acc

    h_diag_ops = [_lie_gen(a, a) for a in range(d)]
    sub_casimirs: list[np.ndarray] = []
    for r_sub in range(2, d):
        c_sub = np.zeros((dim_tot, dim_tot), dtype=complex)
        for a in range(r_sub):
            for b in range(r_sub):
                c_sub += _lie_gen(a, b) @ _lie_gen(b, a)
        sub_casimirs.append(c_sub)

    schur_cols: list[np.ndarray] = []
    block_offsets: dict[tuple[int, ...], tuple[int, int, int]] = {}
    target_b_gt: np.ndarray | None = None
    cursor = 0

    for mu in enumerate_partitions(k):
        if len(mu) > d:
            continue
        m_weyl = weyl_unitary_irrep_dimension(mu, d)
        if m_weyl == 0:
            continue
        syts_mu = generate_standard_young_tableaux(mu)
        d_mu = len(syts_mu)
        fact_k = float(math.factorial(k))
        irrep_mats = {p: young_orthogonal_irrep_matrix(mu, p, syts_mu) for p in perms}

        # Matrix unit E_{0,0}^mu projects onto canonical SYT p_0 subspace (dim = m_weyl)
        e_00 = (d_mu / fact_k) * sum(irrep_mats[p][0, 0] * p_mats[p] for p in perms if abs(irrep_mats[p][0, 0]) > 1e-15)
        evals_e, evecs_e = np.linalg.eigh(e_00)
        b_0 = evecs_e[:, [i for i, ev in enumerate(evals_e) if ev > 0.5]]

        # Resolve canonical Gelfand-Tsetlin basis inside Im(E_{0,0}^mu) via commuting U(1)^d weights + sub-chain Casimirs!
        combo = np.zeros((m_weyl, m_weyl), dtype=complex)
        for idx_h, h_op in enumerate(h_diag_ops):
            combo += (10.0 ** (d - idx_h)) * (b_0.conj().T @ h_op @ b_0)
        for idx_c, c_op in enumerate(sub_casimirs):
            combo += (0.173 ** (idx_c + 1)) * (b_0.conj().T @ c_op @ b_0)
        _, w_gt = np.linalg.eigh(combo)
        # Order highest-weight first (descending eigenvalue of combo)
        b_mu_0 = b_0 @ w_gt[:, ::-1]
        # Fix deterministic phase convention on each GT basis vector (first nonzero entry real positive)
        for col_i in range(m_weyl):
            vec = b_mu_0[:, col_i]
            nz = next((val for val in vec if abs(val) > 1e-10), 1.0 + 0.0j)
            b_mu_0[:, col_i] = vec * np.exp(-1j * np.angle(nz))

        if mu == lam:
            target_b_gt = b_mu_0

        # Transport p_0 -> p_r via matrix units E_{r, 0}^mu = (d_mu / k!) sum_pi rho_mu(pi)_{r, 0} L(pi)!
        # Basis order |(mu, q_gt, p_syt)> so U^{\otimes k} -> Q_mu(U) \otimes I_{d_mu}!
        block_offsets[mu] = (cursor, m_weyl, d_mu)
        b_by_p: list[np.ndarray] = [b_mu_0]
        for r_syt in range(1, d_mu):
            e_r0 = (d_mu / fact_k) * sum(
                irrep_mats[p][r_syt, 0] * p_mats[p] for p in perms if abs(irrep_mats[p][r_syt, 0]) > 1e-15
            )
            b_by_p.append(e_r0 @ b_mu_0)
        for q_gt in range(m_weyl):
            for r_syt in range(d_mu):
                schur_cols.append(b_by_p[r_syt][:, q_gt])
        cursor += m_weyl * d_mu

    u_schur = np.column_stack(schur_cols).conj().T  # rows are <mu, q_gt, p_syt|
    assert target_b_gt is not None
    return {
        "b_gt": target_b_gt,
        "u_schur": u_schur,
        "block_offsets": block_offsets,
        "tensor_dim": dim_tot,
    }


def majorana_pauli_bilinear(num_qubits_m: int, a: int, b: int) -> tuple[str, complex]:
    """Express Majorana bilinear $\\gamma_a \\gamma_b$ ($0 \\le a < b < 2m$) on $m$ qubits in big-endian
    Pauli string convention:
    $$\\gamma_{2q} = Z_0 \\cdots Z_{q-1} X_q, \\qquad \\gamma_{2q+1} = Z_0 \\cdots Z_{q-1} Y_q.$$
    Since $(\\gamma_a \\gamma_b)^\\dagger = -\\gamma_a \\gamma_b$ and $(\\gamma_a \\gamma_b)^2 = -I$,
    $\\gamma_a \\gamma_b = i \\cdot s_{ab} P_{ab}$ where $s_{ab} \\in \\{\\pm 1\\}$ and $P_{ab} \\in \\{I,X,Y,Z\\}^{\\otimes m}$!
    Thus $\\exp(\\frac{\\theta}{2} \\gamma_a \\gamma_b) = \\exp(i \\frac{s_{ab}\\theta}{2} P_{ab}) = R_{P_{ab}}(-s_{ab}\\theta)$!
    """
    if not (0 <= a < b < 2 * num_qubits_m):
        raise ValueError(f"Invalid Majorana indices ({a}, {b}) for 2m={2 * num_qubits_m}.")
    qa, pa_idx = divmod(a, 2)
    qb, pb_idx = divmod(b, 2)
    chars = ["I"] * num_qubits_m
    if qa == qb:
        # X_q Y_q = +i Z_q
        chars[qa] = "Z"
        return "".join(chars), 1j
    # qa < qb:
    # gamma_a = Z_{0..qa-1} (X or Y)_{qa}
    # gamma_b = Z_{0..qa-1} Z_{qa} Z_{qa+1..qb-1} (X or Y)_{qb}
    # Product at qa: X_{qa} Z_{qa} = -i Y_{qa} (if pa_idx==0); Y_{qa} Z_{qa} = +i X_{qa} (if pa_idx==1)!
    if pa_idx == 0:
        chars[qa] = "Y"
        coeff = -1j
    else:
        chars[qa] = "X"
        coeff = 1j
    for q_mid in range(qa + 1, qb):
        chars[q_mid] = "Z"
    chars[qb] = "X" if pb_idx == 0 else "Y"
    return "".join(chars), coeff


def evaluate_spinor_irrep_matrix(
    skew_generator: np.ndarray,
    spinor_chirality: int = 1,
    angle_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate exact $\\mathrm{Spin}(2m)$ Dirac & chiral Weyl spinor matrices via
    $S(\\exp(\\alpha X)) = \\exp\\!\\left(\\frac{\\alpha}{2} \\sum_{0 \\le a < b < 2m} X_{ab} \\gamma_a \\gamma_b\\right)$
    [Jordan 2008, Zoo #106].
    """
    x_mat = np.asarray(skew_generator, dtype=float)
    dim_2m = int(x_mat.shape[0])
    m_q = dim_2m // 2
    pauli_1q = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    gen_anti = np.zeros((1 << m_q, 1 << m_q), dtype=complex)
    terms: list[tuple[str, float]] = []
    for a in range(dim_2m):
        for b in range(a + 1, dim_2m):
            val = float(x_mat[a, b])
            if abs(val) > 1e-15:
                p_str, coeff = majorana_pauli_bilinear(m_q, a, b)
                # gamma_a gamma_b = coeff * P_str, where coeff in {+i, -i}
                sign_im = float(np.imag(coeff))
                terms.append((p_str, val * sign_im))
                op = np.array([[1.0]], dtype=complex)
                for ch in p_str:
                    op = np.kron(op, pauli_1q[ch])
                gen_anti += 0.5 * angle_scale * val * coeff * op

    s_dirac = expm(gen_anti)
    if spinor_chirality == 0:
        basis_indices = list(range(1 << m_q))
        s_block = s_dirac
    else:
        # Chiral operator Z^{\otimes m} has eigenvalue +1 on even-Hamming-weight bitstrings, -1 on odd!
        want_parity = 0 if spinor_chirality == 1 else 1
        basis_indices = [z for z in range(1 << m_q) if (z.bit_count() % 2) == want_parity]
        s_block = s_dirac[np.ix_(basis_indices, basis_indices)]

    return {
        "dirac_matrix": s_dirac,
        "irrep_matrix": s_block,
        "basis_bitstrings": basis_indices,
        "pauli_terms": terms,
    }


def decompose_so2m_adjacent_givens(
    skew_generator: np.ndarray,
    angle_scale: float = 1.0,
) -> dict[str, Any]:
    """Factor $R = \\exp(\\alpha X) \\in SO(2m)$ into exact adjacent plane rotations
    $G_{p, p+1}(\\theta_s)$ ($0 \\le p < 2m - 1$) whose $\\mathrm{Spin}(2m)$ lifts are pure
    nearest-neighbor 1Q $Z_q$ ($p = 2q$) and 2Q $X_q X_{q+1}$ ($p = 2q + 1$) Pauli rotations,
    along with the exact $\\mathrm{Spin}(2m) \\to SO(2m)$ double-cover sheet sign $\\sigma \\in \\{+1, -1\\}$.
    """
    x_scaled = float(angle_scale) * np.asarray(skew_generator, dtype=float)
    r_orth = expm(x_scaled)
    n_dim = int(r_orth.shape[0])
    m_q = n_dim // 2
    w_mat = r_orth.copy()
    planes: list[tuple[int, float]] = []

    for col in range(n_dim - 1):
        for row in range(n_dim - 1, col, -1):
            a_v, b_v = float(w_mat[row - 1, col]), float(w_mat[row, col])
            if abs(b_v) > 1e-15:
                th = math.atan2(b_v, a_v)
                c_v, s_v = math.cos(th), math.sin(th)
                g_rot = np.array([[c_v, s_v], [-s_v, c_v]], dtype=float)
                w_mat[[row - 1, row], :] = g_rot @ w_mat[[row - 1, row], :]
                planes.append((row - 1, -th))

    diag_signs = [1 if float(w_mat[i, i]) >= 0.0 else -1 for i in range(n_dim)]
    neg_ops: list[tuple[int, float]] = []
    for i in range(n_dim - 1):
        if diag_signs[i] == -1:
            diag_signs[i] *= -1
            diag_signs[i + 1] *= -1
            neg_ops.append((i, math.pi))

    circuit_planes = neg_ops + list(reversed(planes))
    exact_dirac = evaluate_spinor_irrep_matrix(skew_generator, spinor_chirality=0, angle_scale=angle_scale)["dirac_matrix"]

    i2 = np.eye(2, dtype=complex)
    x2 = np.array([[0, 1], [1, 0]], dtype=complex)
    z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    u_prod = np.eye(1 << m_q, dtype=complex)
    for p_idx, ang in circuit_planes:
        q_idx = p_idx // 2
        op = np.array([[1.0]], dtype=complex)
        if p_idx % 2 == 0:
            for k in range(m_q):
                op = np.kron(op, z2 if k == q_idx else i2)
        else:
            for k in range(m_q):
                op = np.kron(op, x2 if k in (q_idx, q_idx + 1) else i2)
        u_prod = expm(0.5j * ang * op) @ u_prod

    # Resolve Spin(2m) double-cover +/-1 sheet sign via Frobenius inner product (or first nonzero entry if trace=0)
    ov = float(np.real(np.trace(exact_dirac.conj().T @ u_prod)))
    if abs(ov) > 1e-10:
        branch_sign = 1.0 if ov >= 0.0 else -1.0
    else:
        flat_ex = exact_dirac.ravel()
        flat_pr = u_prod.ravel()
        idx_max = int(np.argmax(np.abs(flat_ex)))
        branch_sign = 1.0 if float(np.real(np.conj(flat_ex[idx_max]) * flat_pr[idx_max])) >= 0.0 else -1.0

    return {
        "circuit_planes": circuit_planes,
        "branch_sign": branch_sign,
    }


def decompose_unitary_givens_rotations(u_mat: np.ndarray) -> dict[str, Any]:
    """Decompose $U \\in U(d)$ into adjacent $2 \\times 2$ complex Givens beam-splitters and a terminal
    diagonal phase layer so $U = D(\\vec{\\varphi}) \\cdot G_1^\\dagger G_2^\\dagger \\cdots G_M^\\dagger$,
    enabling polynomial-size particle-conserving matchgate synthesis of $\\Lambda^k U$ [Jordan 2008, Zoo #106].
    """
    u_work = np.asarray(u_mat, dtype=complex).copy()
    d = int(u_work.shape[0])
    # Left-nullify sub-diagonal entries column by column using adjacent 2x2 unitaries on rows (r-1, r):
    # G_s @ ... @ G_1 @ U = diag(e^{i phi_0}, ..., e^{i phi_{d-1}}) => U = G_1^dag @ ... @ G_s^dag @ D!
    left_gates: list[tuple[int, np.ndarray]] = []
    for col in range(d - 1):
        for row in range(d - 1, col, -1):
            a_val = u_work[row - 1, col]
            b_val = u_work[row, col]
            if abs(b_val) <= 1e-15:
                continue
            r_norm = math.hypot(abs(a_val), abs(b_val))
            # 2x2 unitary [[conj(a), conj(b)], [-b, a]] / r_norm maps [a, b]^T -> [r_norm, 0]^T!
            g2 = np.array(
                [[np.conj(a_val) / r_norm, np.conj(b_val) / r_norm], [-b_val / r_norm, a_val / r_norm]],
                dtype=complex,
            )
            u_work[[row - 1, row], :] = g2 @ u_work[[row - 1, row], :]
            left_gates.append((row - 1, g2))

    diag_phases = [float(np.angle(u_work[i, i])) for i in range(d)]
    # U = G_1^dag @ ... @ G_M^dag @ D; in quantum circuit order (right-to-left matrix multiplication),
    # apply D FIRST, then G_M^dag, ..., G_1^dag!
    circuit_2mode_ops = [(mode_p, g2.conj().T) for mode_p, g2 in reversed(left_gates)]
    return {
        "diag_phases": diag_phases,
        "circuit_2mode_unitaries": circuit_2mode_ops,
    }


def fock_wedge_subsets(lie_rank_d: int, wedge_degree_k: int) -> list[tuple[int, ...]]:
    """Lexicographic $k$-element mode subsets $I = (i_1 < \\dots < i_k) \\subset \\{0, \\dots, d-1\\}$."""
    return list(combinations(range(int(lie_rank_d)), int(wedge_degree_k)))


# ===========================================================================
# 3. Exact Multiplicity Coefficients & Character Table Row Sums
# ===========================================================================


def compute_symmetric_character_table(degree_n: int) -> dict[str, Any]:
    """Compute the exact integer character table $\\chi^\\lambda(C_\\mu)$ of $S_n$ across all
    partitions $\\lambda, \\mu \\vdash n$.
    """
    n = int(degree_n)
    parts = enumerate_partitions(n)
    class_sizes: dict[tuple[int, ...], int] = {}
    class_reps: dict[tuple[int, ...], tuple[int, ...]] = {}
    for mu in parts:
        cnt = Counter(mu)
        z_mu = math.prod((j**mj) * math.factorial(mj) for j, mj in cnt.items()) if n > 0 else 1
        class_sizes[mu] = math.factorial(n) // z_mu if n > 0 else 1
        arr = list(range(n))
        cur = 0
        for part in mu:
            if part > 1:
                for i in range(part - 1):
                    arr[cur + i] = cur + i + 1
                arr[cur + part - 1] = cur
            cur += part
        class_reps[mu] = tuple(arr)

    table: dict[tuple[int, ...], dict[tuple[int, ...], int]] = {}
    for lam in parts:
        syts = generate_standard_young_tableaux(lam)
        table[lam] = {}
        for mu in parts:
            mat = young_orthogonal_irrep_matrix(lam, class_reps[mu], syts)
            table[lam][mu] = int(round(float(np.trace(mat))))

    return {
        "partitions": parts,
        "class_sizes": class_sizes,
        "class_reps": class_reps,
        "characters": table,
    }


def evaluate_kronecker_coefficient_exact(
    lam: Sequence[int],
    mu: Sequence[int],
    nu: Sequence[int],
) -> dict[str, Any]:
    """Compute exact Kronecker coefficient $g_{\\lambda\\mu\\nu} = \\frac{1}{n!}\\sum_{C_\\tau} |C_\\tau|\\,\\chi^\\lambda(C_\\tau)\\chi^\\mu(C_\\tau)\\chi^\\nu(C_\\tau)$
    and the full tensor decomposition $\\lambda \\otimes \\mu = \\bigoplus_{\\tau \\vdash n} g_{\\lambda\\mu\\tau}\\,\\tau$
    [Bravyi et al. 2024, Zoo #460].
    """
    l_p, m_p, n_p = normalize_partition(lam), normalize_partition(mu), normalize_partition(nu)
    n = sum(l_p)
    ch_data = compute_symmetric_character_table(n)
    parts = ch_data["partitions"]
    cs = ch_data["class_sizes"]
    ch = ch_data["characters"]
    fact_n = math.factorial(n)

    spectrum: dict[str, int] = {}
    probs: dict[str, float] = {}
    d_l = hook_length_dimension(l_p)
    d_m = hook_length_dimension(m_p)
    d_n = hook_length_dimension(n_p)
    g_target = 0
    for tau in parts:
        g_tau = sum(cs[c_mu] * ch[l_p][c_mu] * ch[m_p][c_mu] * ch[tau][c_mu] for c_mu in parts) // fact_n
        d_tau = hook_length_dimension(tau)
        key_s = str(list(tau))
        spectrum[key_s] = int(g_tau)
        probs[key_s] = float((d_tau * g_tau) / max(1, d_l * d_m))
        if tau == n_p:
            g_target = int(g_tau)

    return {
        "kronecker_coefficient": g_target,
        "normalized_sampling_probability": float((d_n * g_target) / max(1, d_l * d_m)),
        "qma_witness_density": float(g_target / max(1, d_l * d_m)),
        "normalized_symmetric_kronecker": float(g_target / max(1, d_l * d_m * d_n)),
        "tensor_decomposition": spectrum,
        "isotypic_probabilities": probs,
        "dimension_sum_identity_verified": (
            sum(hook_length_dimension(tau) * spectrum[str(list(tau))] for tau in parts) == d_l * d_m
        ),
    }


def evaluate_kostka_number_exact(lam: Sequence[int], weight: Sequence[int]) -> int:
    """Count Semistandard Young Tableaux $|\\mathrm{SSYT}(\\lambda, \\mu)| = K_{\\lambda, \\mu}$ exactly
    [Larocca & Havlíček 2025, Theorem 1, Zoo #516].
    """
    l_p = normalize_partition(lam)
    rem_w = [int(x) for x in weight if int(x) > 0]
    if sum(l_p) != sum(rem_w):
        return 0
    grid = [[-1] * row_len for row_len in l_p]
    cells = [(r, c) for r in range(len(l_p)) for c in range(l_p[r])]

    def _fill(idx: int) -> int:
        if idx == len(cells):
            return 1
        r, c = cells[idx]
        min_v = 1
        if c > 0:
            min_v = max(min_v, grid[r][c - 1])
        if r > 0:
            min_v = max(min_v, grid[r - 1][c] + 1)
        tot = 0
        for v in range(min_v, len(rem_w) + 1):
            if rem_w[v - 1] > 0:
                rem_w[v - 1] -= 1
                grid[r][c] = v
                tot += _fill(idx + 1)
                rem_w[v - 1] += 1
        return tot

    return _fill(0)


def evaluate_littlewood_richardson_exact(
    lam: Sequence[int],
    mu: Sequence[int],
    nu: Sequence[int],
) -> dict[str, Any]:
    """Compute exact Littlewood–Richardson coefficient $c^\\lambda_{\\mu\\nu} = \\langle \\rho_\\lambda \\downarrow_{S_m \\times S_k}^{S_{m+k}}, \\rho_\\mu \\boxtimes \\rho_\\nu \\rangle$
    and construct the $S_m \\times S_k$ isotypic projector on $\\mathcal{V}_\\lambda$ [Larocca & Havlíček 2025, Zoo #516].
    """
    l_p, m_p, n_p = normalize_partition(lam), normalize_partition(mu), normalize_partition(nu)
    m_sz, k_sz = sum(m_p), sum(n_p)
    syts_l = generate_standard_young_tableaux(l_p)
    syts_m = generate_standard_young_tableaux(m_p)
    syts_n = generate_standard_young_tableaux(n_p)
    d_l, d_m, d_n = len(syts_l), len(syts_m), len(syts_n)

    perms_m = list(permutations(range(m_sz)))
    perms_k = list(permutations(range(k_sz)))
    chars_m = {p: float(np.trace(young_orthogonal_irrep_matrix(m_p, p, syts_m))) for p in perms_m}
    chars_k = {p: float(np.trace(young_orthogonal_irrep_matrix(n_p, p, syts_n))) for p in perms_k}

    proj = np.zeros((d_l, d_l), dtype=float)
    denom = float(max(1, math.factorial(m_sz) * math.factorial(k_sz)))
    scale = (d_m * d_n) / denom
    for p1 in perms_m:
        if abs(chars_m[p1]) < 1e-14:
            continue
        for p2 in perms_k:
            if abs(chars_k[p2]) < 1e-14:
                continue
            p_comb = tuple(list(p1) + [m_sz + x for x in p2])
            proj += scale * chars_m[p1] * chars_k[p2] * young_orthogonal_irrep_matrix(l_p, p_comb, syts_l)

    tr_p = int(round(float(np.trace(proj))))
    c_lr = tr_p // max(1, d_m * d_n)
    return {
        "littlewood_richardson_coefficient": c_lr,
        "isotypic_projector": proj,
        "projector_rank": tr_p,
        "gpe_acceptance_probability": float(tr_p / max(1, d_l)),
    }


def evaluate_plethysm_wreath_exact(
    lam: Sequence[int],
    mu: Sequence[int],
    nu: Sequence[int],
) -> dict[str, Any]:
    """Compute exact Plethysm coefficient $a^\\nu_{\\lambda[\\mu]}$ and construct the wreath-product
    $S_b \\wr S_a \\le S_{ab}$ isotypic projector on $\\mathcal{V}_\\nu$ [Larocca & Havlíček 2025, Zoo #516].
    """
    l_p, m_p, n_p = normalize_partition(lam), normalize_partition(mu), normalize_partition(nu)
    a_sz, b_sz = sum(l_p), sum(m_p)
    syts_l = generate_standard_young_tableaux(l_p)
    syts_m = generate_standard_young_tableaux(m_p)
    syts_n = generate_standard_young_tableaux(n_p)
    d_l, d_m, d_n = len(syts_l), len(syts_m), len(syts_n)
    d_wr_irrep = d_l * (d_m**a_sz)

    perms_b = list(permutations(range(b_sz)))
    perms_a = list(permutations(range(a_sz)))
    mats_b = {p: young_orthogonal_irrep_matrix(m_p, p, syts_m) for p in perms_b}
    chars_a = {p: float(np.trace(young_orthogonal_irrep_matrix(l_p, p, syts_l))) for p in perms_a}

    order_wr = float((math.factorial(b_sz) ** a_sz) * math.factorial(a_sz))
    scale = d_wr_irrep / order_wr
    proj = np.zeros((d_n, d_n), dtype=float)

    for gs in product(perms_b, repeat=a_sz):
        for sig in perms_a:
            if abs(chars_a[sig]) < 1e-14:
                continue
            visited = [False] * a_sz
            tr_wr = chars_a[sig]
            for r in range(a_sz):
                if not visited[r]:
                    cyc = []
                    cur = r
                    while not visited[cur]:
                        visited[cur] = True
                        cyc.append(cur)
                        cur = sig[cur]
                    prod_m = np.eye(d_m, dtype=float)
                    for c_i in cyc:
                        prod_m = mats_b[gs[c_i]] @ prod_m
                    tr_wr *= float(np.trace(prod_m))
            if abs(tr_wr) < 1e-14:
                continue
            p_ab = tuple(sig[r] * b_sz + gs[r][s] for r in range(a_sz) for s in range(b_sz))
            proj += scale * tr_wr * young_orthogonal_irrep_matrix(n_p, p_ab, syts_n)

    tr_p = int(round(float(np.trace(proj))))
    a_pleth = tr_p // max(1, d_wr_irrep)
    return {
        "plethysm_coefficient": a_pleth,
        "wreath_irrep_dimension": d_wr_irrep,
        "isotypic_projector": proj,
        "projector_rank": tr_p,
        "gpe_acceptance_probability": float(tr_p / max(1, d_n)),
    }


def evaluate_exact_group_representation_quantity(resolved: dict[str, Any]) -> dict[str, Any]:
    """Master exact evaluator across all 10 group representation & multiplicity problem types."""
    pt = resolved["problem_type"]

    if pt == "symmetric_irrep_element":
        lam = resolved["partition"]
        perm = resolved["permutation_info"]["permutation"]
        r_i, c_i = int(resolved["row_index"]), int(resolved["col_index"])
        syts = generate_standard_young_tableaux(lam)
        d = len(syts)
        if not (0 <= r_i < d and 0 <= c_i < d):
            raise ValueError(f"(row_index={r_i}, col_index={c_i}) out of bounds for irrep dim {d}.")
        mat = young_orthogonal_irrep_matrix(lam, perm, syts)
        val = complex(float(mat[r_i, c_i]), 0.0)
        is_orth = bool(np.allclose(mat @ mat.T, np.eye(d), atol=1e-12))
        return {
            "degree_n": resolved["degree_n"],
            "partition": lam,
            "irrep_dimension": d,
            "coxeter_word": resolved["permutation_info"]["coxeter_word"],
            "permutation_sign": resolved["permutation_info"]["sign"],
            "character_value": float(np.trace(mat)),
            "orthogonality_verified": is_orth,
            "target_value_real": float(val.real),
            "target_value_imag": float(val.imag),
            "target_value_abs": float(abs(val)),
        }

    if pt == "alternating_irrep_element":
        lam = resolved["partition"]
        perm = resolved["permutation_info"]["permutation"]
        r_i, c_i = int(resolved["row_index"]), int(resolved["col_index"])
        syts = generate_standard_young_tableaux(lam)
        sn_mat = young_orthogonal_irrep_matrix(lam, perm, syts)
        split = build_alternating_clifford_splitting(lam)
        u_sp = split["u_split"]
        full_sp = u_sp.conj().T @ sn_mat @ u_sp
        idxs = split["plus_indices"] if resolved["alternating_branch"] == 1 else split["minus_indices"]
        sub_mat = full_sp[np.ix_(idxs, idxs)]
        d_sub = int(sub_mat.shape[0])
        if not (0 <= r_i < d_sub and 0 <= c_i < d_sub):
            raise ValueError(f"(row_index={r_i}, col_index={c_i}) out of bounds for A_n irrep dim {d_sub}.")
        val = complex(sub_mat[r_i, c_i])
        return {
            "degree_n": resolved["degree_n"],
            "partition": lam,
            "is_self_conjugate_split": split["is_split"],
            "alternating_branch": resolved["alternating_branch"],
            "irrep_dimension": d_sub,
            "character_value_real": float(np.real(np.trace(sub_mat))),
            "character_value_imag": float(np.imag(np.trace(sub_mat))),
            "unitarity_verified": bool(np.allclose(sub_mat @ sub_mat.conj().T, np.eye(d_sub), atol=1e-12)),
            "target_value_real": float(val.real),
            "target_value_imag": float(val.imag),
            "target_value_abs": float(abs(val)),
        }

    if pt == "unitary_lie_irrep_element":
        lam = resolved["partition"]
        d_val = int(resolved["lie_rank_d"])
        k_wt = int(resolved["tensor_power_k"])
        u_mat = np.asarray(resolved["unitary_matrix"], dtype=complex)
        r_i, c_i = int(resolved["row_index"]), int(resolved["col_index"])
        sw = build_schur_weyl_and_gelfand_tsetlin_basis(lam, d_val)
        b_gt = sw["b_gt"]
        u_pow = np.array([[1.0]], dtype=complex)
        for _ in range(k_wt):
            u_pow = np.kron(u_pow, u_mat)
        q_mat = b_gt.conj().T @ u_pow @ b_gt
        dim_w = int(q_mat.shape[0])
        if not (0 <= r_i < dim_w and 0 <= c_i < dim_w):
            raise ValueError(f"(row_index={r_i}, col_index={c_i}) out of bounds for U({d_val}) irrep dim {dim_w}.")
        val = complex(q_mat[r_i, c_i])
        return {
            "partition": lam,
            "lie_rank_d": d_val,
            "tensor_power_k": k_wt,
            "irrep_dimension": dim_w,
            "schur_sn_multiplicity": resolved["schur_sn_multiplicity"],
            "character_schur_polynomial_real": float(np.real(np.trace(q_mat))),
            "character_schur_polynomial_imag": float(np.imag(np.trace(q_mat))),
            "unitarity_verified": bool(np.allclose(q_mat @ q_mat.conj().T, np.eye(dim_w), atol=1e-11)),
            "target_value_real": float(val.real),
            "target_value_imag": float(val.imag),
            "target_value_abs": float(abs(val)),
        }

    if pt == "orthogonal_spinor_element":
        sp_info = evaluate_spinor_irrep_matrix(
            resolved["skew_generator"],
            spinor_chirality=int(resolved["spinor_chirality"]),
        )
        s_mat = sp_info["irrep_matrix"]
        dim_s = int(s_mat.shape[0])
        r_i, c_i = int(resolved["row_index"]), int(resolved["col_index"])
        if not (0 <= r_i < dim_s and 0 <= c_i < dim_s):
            raise ValueError(f"(row_index={r_i}, col_index={c_i}) out of bounds for spinor dim {dim_s}.")
        val = complex(s_mat[r_i, c_i])
        return {
            "orthogonal_dim": resolved["orthogonal_dim"],
            "num_spinor_qubits": resolved["num_spinor_qubits"],
            "spinor_chirality": resolved["spinor_chirality"],
            "irrep_dimension": dim_s,
            "unitarity_verified": bool(np.allclose(s_mat @ s_mat.conj().T, np.eye(dim_s), atol=1e-12)),
            "target_value_real": float(val.real),
            "target_value_imag": float(val.imag),
            "target_value_abs": float(abs(val)),
        }

    if pt == "exterior_fermionic_element":
        d_val = int(resolved["lie_rank_d"])
        k_wed = int(resolved["wedge_degree_k"])
        u_mat = np.asarray(resolved["unitary_matrix"], dtype=complex)
        subs = fock_wedge_subsets(d_val, k_wed)
        dim_ext = len(subs)
        r_i, c_i = int(resolved["row_index"]), int(resolved["col_index"])
        if not (0 <= r_i < dim_ext and 0 <= c_i < dim_ext):
            raise ValueError(f"(row_index={r_i}, col_index={c_i}) out of bounds for exterior dim {dim_ext}.")
        row_sub, col_sub = subs[r_i], subs[c_i]
        sub_u = u_mat[np.ix_(row_sub, col_sub)] if k_wed > 0 else np.ones((1, 1), dtype=complex)
        det_val = complex(np.linalg.det(sub_u))
        return {
            "lie_rank_d": d_val,
            "wedge_degree_k": k_wed,
            "irrep_dimension": dim_ext,
            "row_subset": row_sub,
            "col_subset": col_sub,
            "slater_determinant_real": float(det_val.real),
            "slater_determinant_imag": float(det_val.imag),
            "target_value_real": float(det_val.real),
            "target_value_imag": float(det_val.imag),
            "target_value_abs": float(abs(det_val)),
        }

    if pt == "kronecker_coefficient":
        kr = evaluate_kronecker_coefficient_exact(
            resolved["partition"],
            resolved["second_partition"],
            resolved["third_partition"],
        )
        return {
            "degree_n": resolved["degree_n"],
            "partition": resolved["partition"],
            "second_partition": resolved["second_partition"],
            "third_partition": resolved["third_partition"],
            "dim_lambda": resolved["dim_lambda"],
            "dim_mu": resolved["dim_mu"],
            "dim_nu": resolved["dim_nu"],
            **kr,
            "multiplicity_coefficient": kr["kronecker_coefficient"],
            "target_value_real": float(kr["kronecker_coefficient"]),
            "target_value_imag": 0.0,
            "target_value_abs": float(kr["kronecker_coefficient"]),
        }

    if pt == "littlewood_richardson":
        lr = evaluate_littlewood_richardson_exact(
            resolved["partition"],
            resolved["second_partition"],
            resolved["third_partition"],
        )
        return {
            "degree_n": resolved["degree_n"],
            "partition": resolved["partition"],
            "second_partition": resolved["second_partition"],
            "third_partition": resolved["third_partition"],
            "dim_lambda": resolved["dim_lambda"],
            "dim_mu": resolved["dim_mu"],
            "dim_nu": resolved["dim_nu"],
            "littlewood_richardson_coefficient": lr["littlewood_richardson_coefficient"],
            "gpe_acceptance_probability": lr["gpe_acceptance_probability"],
            "multiplicity_coefficient": lr["littlewood_richardson_coefficient"],
            "target_value_real": float(lr["littlewood_richardson_coefficient"]),
            "target_value_imag": 0.0,
            "target_value_abs": float(lr["littlewood_richardson_coefficient"]),
        }

    if pt == "kostka_number":
        k_val = evaluate_kostka_number_exact(resolved["partition"], resolved["second_partition"])
        d_l = int(resolved["dim_lambda"])
        return {
            "degree_n": resolved["degree_n"],
            "partition": resolved["partition"],
            "weight_composition": resolved["second_partition"],
            "dim_lambda": d_l,
            "kostka_number": k_val,
            "gpe_acceptance_probability": float(k_val / max(1, d_l)),
            "multiplicity_coefficient": k_val,
            "target_value_real": float(k_val),
            "target_value_imag": 0.0,
            "target_value_abs": float(k_val),
        }

    if pt == "plethysm_coefficient":
        pl = evaluate_plethysm_wreath_exact(
            resolved["partition"],
            resolved["second_partition"],
            resolved["third_partition"],
        )
        return {
            "degree_n": resolved["degree_n"],
            "outer_partition": resolved["partition"],
            "inner_partition": resolved["second_partition"],
            "target_partition": resolved["third_partition"],
            "dim_lambda": resolved["dim_lambda"],
            "dim_mu": resolved["dim_mu"],
            "dim_nu": resolved["dim_nu"],
            "plethysm_coefficient": pl["plethysm_coefficient"],
            "wreath_irrep_dimension": pl["wreath_irrep_dimension"],
            "gpe_acceptance_probability": pl["gpe_acceptance_probability"],
            "multiplicity_coefficient": pl["plethysm_coefficient"],
            "target_value_real": float(pl["plethysm_coefficient"]),
            "target_value_imag": 0.0,
            "target_value_abs": float(pl["plethysm_coefficient"]),
        }

    # character_row_sum [Bravyi et al. 2024, Zoo #460, Theorem 3]
    lam = resolved["partition"]
    n_deg = int(resolved["degree_n"])
    ch_data = compute_symmetric_character_table(n_deg)
    row_chars = ch_data["characters"][lam]
    row_sum = int(sum(row_chars.values()))
    d_l = int(resolved["dim_lambda"])
    fact_n = math.factorial(n_deg)
    return {
        "degree_n": n_deg,
        "partition": lam,
        "dim_lambda": d_l,
        "character_row_sum": row_sum,
        "non_negativity_verified": bool(row_sum >= 0),
        "conjugation_projector_rank": d_l * row_sum,
        "gpe_acceptance_probability": float((d_l * row_sum) / max(1, fact_n)),
        "multiplicity_coefficient": row_sum,
        "target_value_real": float(row_sum),
        "target_value_imag": 0.0,
        "target_value_abs": float(row_sum),
    }


def build_subgroup_multiplicity_projector(resolved: dict[str, Any]) -> dict[str, Any]:
    """Construct the exact parent space dimension $D_\\alpha$, target irrep dimension $d_\\beta$,
    orthogonal accepting projector $\\Pi_\\beta \\in \\mathbb{R}^{D_\\alpha \\times D_\\alpha}$, and
    eigenbasis unitary $U_\\Pi$ for Kostka, Littlewood–Richardson, Plethysm, Kronecker, and
    Bravyi Character-Row-Sum multiplicity GPE / QAE circuits [Zoo #460, #515, #516].
    """
    pt = resolved["problem_type"]
    if pt == "kostka_number":
        lam = resolved["partition"]
        wt = resolved["second_partition"]
        syts = generate_standard_young_tableaux(lam)
        d_alpha = len(syts)
        d_beta = 1
        blocks: list[list[int]] = []
        cur = 0
        for w_i in wt:
            blocks.append(list(range(cur, cur + w_i)))
            cur += w_i
        sub_perms = [
            tuple(x for blk_p in combo for x in blk_p)
            for combo in product(*(permutations(b) for b in blocks))
        ]
        proj = sum(young_orthogonal_irrep_matrix(lam, p, syts) for p in sub_perms) / float(len(sub_perms))
    elif pt == "littlewood_richardson":
        lr = evaluate_littlewood_richardson_exact(
            resolved["partition"], resolved["second_partition"], resolved["third_partition"]
        )
        proj = lr["isotypic_projector"]
        d_alpha = int(proj.shape[0])
        d_beta = int(resolved["dim_mu"]) * int(resolved["dim_nu"])
    elif pt == "plethysm_coefficient":
        pl = evaluate_plethysm_wreath_exact(
            resolved["partition"], resolved["second_partition"], resolved["third_partition"]
        )
        proj = pl["isotypic_projector"]
        d_alpha = int(proj.shape[0])
        d_beta = int(pl["wreath_irrep_dimension"])
    elif pt == "kronecker_coefficient":
        lam = resolved["partition"]
        mu = resolved["second_partition"]
        nu = resolved["third_partition"]
        n_deg = int(resolved["degree_n"])
        syts_l = generate_standard_young_tableaux(lam)
        syts_m = generate_standard_young_tableaux(mu)
        syts_n = generate_standard_young_tableaux(nu)
        d_alpha = len(syts_l) * len(syts_m)
        d_beta = len(syts_n)
        fact_n = float(math.factorial(n_deg))
        proj = np.zeros((d_alpha, d_alpha), dtype=float)
        for p in permutations(range(n_deg)):
            chi_nu = float(np.trace(young_orthogonal_irrep_matrix(nu, p, syts_n)))
            if abs(chi_nu) > 1e-14:
                proj += (d_beta / fact_n) * chi_nu * np.kron(
                    young_orthogonal_irrep_matrix(lam, p, syts_l),
                    young_orthogonal_irrep_matrix(mu, p, syts_m),
                )
    elif pt == "character_row_sum":
        lam = resolved["partition"]
        n_deg = int(resolved["degree_n"])
        syts_l = generate_standard_young_tableaux(lam)
        d_beta = len(syts_l)
        all_p = list(permutations(range(n_deg)))
        p_idx = {p: i for i, p in enumerate(all_p)}
        d_alpha = len(all_p)
        fact_n = float(d_alpha)
        proj = np.zeros((d_alpha, d_alpha), dtype=float)
        for g in all_p:
            chi_l = float(np.trace(young_orthogonal_irrep_matrix(lam, g, syts_l)))
            if abs(chi_l) <= 1e-14:
                continue
            inv_g = [0] * n_deg
            for idx, v in enumerate(g):
                inv_g[v] = idx
            c_mat = np.zeros((d_alpha, d_alpha), dtype=float)
            for x_i, x_p in enumerate(all_p):
                conj_x = tuple(g[x_p[inv_g[k]]] for k in range(n_deg))
                c_mat[p_idx[conj_x], x_i] = 1.0
            proj += (d_beta / fact_n) * chi_l * c_mat
    else:
        raise ValueError(f"Problem type '{pt}' is a matrix-element problem, not a multiplicity problem.")

    evals, evecs = np.linalg.eigh(0.5 * (proj + proj.T))
    acc_cols = [i for i, ev in enumerate(evals) if ev > 0.5]
    rej_cols = [i for i, ev in enumerate(evals) if ev <= 0.5]
    u_eig = evecs[:, acc_cols + rej_cols].astype(complex)
    rank_r = len(acc_cols)
    return {
        "d_alpha": d_alpha,
        "d_beta": d_beta,
        "rank_r": rank_r,
        "multiplicity": rank_r // max(1, d_beta),
        "u_eig": u_eig,
    }


def build_kronecker_jucys_murphy_isotypic_unitary(
    lam: Sequence[int],
    mu: Sequence[int],
) -> dict[str, Any]:
    """Simultaneously diagonalize the commuting diagonal Jucys–Murphy operators
    $X_k^{(\\lambda \\otimes \\mu)} = \\sum_{1 \\le j < k} \\rho_\\lambda((j, k)) \\otimes \\rho_\\mu((j, k))$
    ($k = 2, \\dots, n$) on $\\mathcal{V}_\\lambda \\otimes \\mathcal{V}_\\mu$ to map every joint
    eigenstate to its exact partition shape $\\tau \\vdash n$ [Bravyi et al. 2024, Zoo #460; LH 2025, Zoo #516].
    """
    l_p, m_p = normalize_partition(lam), normalize_partition(mu)
    n_deg = sum(l_p)
    parts = enumerate_partitions(n_deg)
    part_to_idx = {p: i for i, p in enumerate(parts)}
    syts_l = generate_standard_young_tableaux(l_p)
    syts_m = generate_standard_young_tableaux(m_p)
    d_tot = len(syts_l) * len(syts_m)

    if n_deg <= 1:
        return {
            "d_total": 1,
            "partitions": parts,
            "part_to_idx": part_to_idx,
            "u_jm": np.ones((1, 1), dtype=complex),
            "state_partition_indices": [0],
        }

    jm_ops: list[np.ndarray] = []
    for k in range(1, n_deg):
        xk = np.zeros((d_tot, d_tot), dtype=float)
        for j in range(k):
            arr = list(range(n_deg))
            arr[j], arr[k] = arr[k], arr[j]
            tr_p = tuple(arr)
            xk += np.kron(
                young_orthogonal_irrep_matrix(l_p, tr_p, syts_l),
                young_orthogonal_irrep_matrix(m_p, tr_p, syts_m),
            )
        jm_ops.append(xk)

    combo = sum(((idx + 1.0) * (1.41421356 ** idx)) * op for idx, op in enumerate(jm_ops))
    _, v_joint = np.linalg.eigh(combo)

    state_part_indices: list[int] = []
    for col in range(d_tot):
        vec = v_joint[:, col]
        cts = [0] + [int(round(float(vec.T @ op @ vec))) for op in jm_ops]
        shape: list[int] = []
        for c_val in cts:
            for r in range(len(shape) + 1):
                c_pos = shape[r] if r < len(shape) else 0
                if (r == 0 or c_pos < shape[r - 1]) and (c_pos - r) == c_val:
                    if r < len(shape):
                        shape[r] += 1
                    else:
                        shape.append(1)
                    break
        state_part_indices.append(part_to_idx[tuple(shape)])

    return {
        "d_total": d_tot,
        "partitions": parts,
        "part_to_idx": part_to_idx,
        "u_jm": v_joint.astype(complex),
        "state_partition_indices": state_part_indices,
    }


def compute_exact_group_rep_reference(
    params: GroupRepresentationParams,
    hp: GroupRepresentationHyperparams,
    resolved: dict[str, Any],
    *,
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_phase: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Attach exact reference diagnostics (`exact_value_real`, `exact_value_imag`,
    `exact_multiplicity`, etc.) to compiled subroutines when tractable.
    """
    out: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": float(extra_phase.real),
        "phase_factor_imag": float(extra_phase.imag),
        "selected_method": method,
    }
    try:
        ex = evaluate_exact_group_representation_quantity(resolved)
    except Exception:
        return out

    out["exact_value_real"] = float(ex["target_value_real"])
    out["exact_value_imag"] = float(ex["target_value_imag"])
    out["exact_value_abs"] = float(ex["target_value_abs"])
    if "multiplicity_coefficient" in ex:
        out["exact_multiplicity"] = int(ex["multiplicity_coefficient"])
    if "kronecker_coefficient" in ex:
        out["exact_kronecker_coefficient"] = int(ex["kronecker_coefficient"])
        out["exact_normalized_kronecker_prob"] = float(ex["normalized_sampling_probability"])
        out["exact_tensor_decomposition"] = ex["tensor_decomposition"]
    if "character_value" in ex:
        out["exact_character_value"] = float(ex["character_value"])
    return out
