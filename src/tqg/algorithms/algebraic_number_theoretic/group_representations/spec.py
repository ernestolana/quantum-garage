"""Typed problem parameters, hyperparameters, symmetric/alternating/Lie group builders,
hook-length & Weyl dimension utilities, complexity profiles, and representation-theoretic
analyzer for *Matrix Elements and Multiplicity Coefficients of Group Representations*
(`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

Synthesizes all representation-theoretic, algebraic-combinatorial, and quantum Fourier /
Schur / Generalized Phase Estimation paradigms from the Quantum Algorithm Zoo entry and its
six foundational references:
1. **Symmetric Group $S_n$ Quantum Fourier Transform & Direct Young–Yamanouchi Synthesis**
   conjugating the regular representation $L(\\pi)|g\\rangle = |\\pi g\\rangle$ by Beals'
   $\\mathrm{QFT}_{S_n}$ [Beals (1997) [196]] or synthesizing Young's orthogonal adjacent
   transposition matrices $\\rho_\\lambda(s_r)$ directly on $\\lceil \\log_2 d_\\lambda \\rceil$ qubits
   with additive precision $\\epsilon$ and exponential worst-case speedup [Jordan (2008) [106]].
2. **Alternating Group $A_n$ Self-Conjugate Clifford Splitting** decomposing $\\rho_\\lambda|_{A_n}
   \\cong \\rho_\\lambda^+ \\oplus \\rho_\\lambda^-$ ($\\dim = d_\\lambda / 2$) via the bipartite SYT
   transpose intertwiner $J_\\lambda$ ($J_\\lambda \\rho_\\lambda(s_r) J_\\lambda^{-1} = -\\rho_\\lambda(s_r)$)
   [Jordan (2008) [106]].
3. **Quantum Schur Transform & Polynomial-Weight Compact Lie Irreps ($U(d), SU(d), SO(2m), \\Lambda^k U$)**
   decoupling $(\\mathbb{C}^d)^{\\otimes k} \\cong \\bigoplus_{\\lambda \\vdash_d k} \\mathcal{Q}_\\lambda^d
   \\otimes \\mathcal{P}_\\lambda$ [Bacon, Chuang & Harrow (2007) [197]], direct Gelfand–Tsetlin
   basis synthesis, chiral Weyl spinor Majorana Pauli networks $\\exp(\\frac{1}{2}\\sum_{a<b} X_{ab}\\gamma_a\\gamma_b)$
   for $SO(2m)$, and particle-conserving Givens matchgates for exterior Slater determinants $\\det(U_{I,J})$
   [Jordan (2008) [106]].
4. **Kronecker Coefficients $g_{\\lambda\\mu\\nu}$ & Character Table Row Sums $R_\\lambda$**
   measuring normalized Kronecker probabilities $p(\\nu \\mid \\lambda, \\mu) = \\frac{d_\\nu g_{\\lambda\\mu\\nu}}{d_\\lambda d_\\mu}$
   via commuting Jucys–Murphy Generalized Phase Estimation (GPE), QMA witness rank projectors, and
   Burnside conjugation multiplicities $R_\\lambda = \\sum_{\\mu \\vdash n} \\chi^\\lambda(C_\\mu)$
   [Bravyi, Chowdhury, Gosset, Havlíček & Zhu (2024) [460]].
5. **Unified Symmetric-Group Multiplicity Coefficients (Kostka $K_{\\lambda\\mu}$, Littlewood–Richardson
   $c^\\lambda_{\\mu\\nu}$, Plethysm $a^\\nu_{\\lambda[\\mu]}$) & Classical-vs-Quantum Complexity Regimes**
   via subgroup restriction GPE along $S_\\mu \\le S_n$, $S_m \\times S_k \\le S_{m+k}$, and wreath
   products $S_b \\wr S_a \\le S_{ab}$, incorporating Greta Panova's polynomial-time classical bounds
   and remaining quantum gaps [Larocca & Havlíček (2025) [516]; Panova (2026) [515]].
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "matrix_elements_and_multiplicity_coefficients_of_group_representations"

GroupRepProblemType = Literal[
    "symmetric_irrep_element",
    "alternating_irrep_element",
    "unitary_lie_irrep_element",
    "orthogonal_spinor_element",
    "exterior_fermionic_element",
    "kronecker_coefficient",
    "littlewood_richardson",
    "kostka_number",
    "plethysm_coefficient",
    "character_row_sum",
]

GroupRepSynthesisMethod = Literal[
    "auto",
    "young_yamanouchi_direct",
    "beals_symmetric_qft",
    "alternating_clifford_split",
    "schur_weyl_transform",
    "gelfand_tsetlin_lie_direct",
    "spinor_majorana_pauli_network",
    "fermionic_givens_exterior",
    "kronecker_jucys_murphy_gpe",
    "subgroup_multiplicity_gpe",
    "multiplicity_qae",
]


_SAFE_SYMPY_LOCALS: dict[str, Any] = {
    "pi": sp.pi,
    "theta": sp.Symbol("theta", real=True),
    "phi": sp.Symbol("phi", real=True),
    "alpha": sp.Symbol("alpha", real=True),
    "t": sp.Symbol("t", real=True),
}


def _sympify_angle_safe(expr_str: str) -> sp.Basic:
    s = str(expr_str).strip()
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/().\s]+", s):
        raise ValueError(f"Unsafe symbolic angle expression: '{expr_str}'.")
    return sp.sympify(s, locals=_SAFE_SYMPY_LOCALS)


# ===========================================================================
# 1. Exact Combinatorial & Representation-Theoretic Dimension Scalers
# ===========================================================================


def normalize_partition(part: Sequence[int] | int) -> tuple[int, ...]:
    """Normalize an integer partition $\\lambda = (\\lambda_1 \\ge \\lambda_2 \\ge \\dots > 0)$."""
    if isinstance(part, int):
        if part < 0:
            raise ValueError(f"Partition entries must be non-negative, got {part}.")
        return (int(part),) if part > 0 else ()
    vals = [int(x) for x in part if int(x) != 0]
    if any(x < 0 for x in vals):
        raise ValueError(f"Partition entries must be non-negative, got {list(part)}.")
    if any(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
        vals = sorted(vals, reverse=True)
    return tuple(vals)


def enumerate_partitions(n: int) -> list[tuple[int, ...]]:
    """Enumerate all integer partitions $\\lambda \\vdash n$ in reverse-lexicographic order."""
    n_int = int(n)
    if n_int < 0:
        raise ValueError(f"Partition weight n must be >= 0, got {n_int}.")

    def _rec(rem: int, max_part: int) -> list[tuple[int, ...]]:
        if rem == 0:
            return [()]
        out: list[tuple[int, ...]] = []
        for p in range(min(rem, max_part), 0, -1):
            for tail in _rec(rem - p, p):
                out.append((p,) + tail)
        return out

    return _rec(n_int, n_int)


def conjugate_partition(partition: Sequence[int]) -> tuple[int, ...]:
    """Compute the transpose (conjugate) partition $\\lambda'$ where $\\lambda'_c = |\\{r : \\lambda_r > c\\}|$."""
    lam = normalize_partition(partition)
    if not lam:
        return ()
    return tuple(sum(1 for row_len in lam if row_len > c) for c in range(lam[0]))


def is_self_conjugate_partition(partition: Sequence[int]) -> bool:
    """Return ``True`` iff $\\lambda = \\lambda'$ (splitting $\\rho_\\lambda|_{A_n} \\cong \\rho_\\lambda^+ \\oplus \\rho_\\lambda^-$)."""
    lam = normalize_partition(partition)
    return lam == conjugate_partition(lam)


def hook_length_dimension(partition: Sequence[int]) -> int:
    """Evaluate exact symmetric-group irrep dimension $d_\\lambda = |\\mathrm{SYT}(\\lambda)|$ via the
    Frame–Robinson–Thrall hook-length formula:
    $$d_\\lambda = \\frac{n!}{\\prod_{(r, c) \\in \\lambda} h_\\lambda(r, c)}.$$
    Scales cleanly to $n = 1{,}000+$ in exact Python big-integer arithmetic.
    """
    lam = normalize_partition(partition)
    n = sum(lam)
    if n <= 1:
        return 1
    conj = conjugate_partition(lam)
    denom = 1
    for r, row_len in enumerate(lam):
        for c in range(row_len):
            hook = (row_len - c - 1) + (conj[c] - r - 1) + 1
            denom *= hook
    return math.factorial(n) // denom


def weyl_unitary_irrep_dimension(highest_weight: Sequence[int], lie_rank_d: int) -> int:
    """Evaluate exact compact unitary / special unitary irrep dimension $\\dim Q_{\\vec{m}}^{U(d)}$
    via Weyl's dimension formula:
    $$\\dim Q_{\\vec{m}}^{U(d)} = \\prod_{1 \\le i < j \\le d} \\frac{m_i - m_j + j - i}{j - i}.$$
    Accepts any weakly decreasing integer highest weight $m_1 \\ge m_2 \\ge \\dots \\ge m_d$
    (including negative integers for rational $U(d)$ representations).
    """
    d = int(lie_rank_d)
    if d < 1:
        raise ValueError(f"lie_rank_d must be >= 1, got {d}.")
    w_in = [int(x) for x in highest_weight]
    if len(w_in) > d:
        if any(x != 0 for x in w_in[d:]):
            return 0
        w_in = w_in[:d]
    m_vec = w_in + [0] * (d - len(w_in))
    if any(m_vec[i] < m_vec[i + 1] for i in range(d - 1)):
        raise ValueError(f"Highest weight {m_vec} must be weakly decreasing (m_1 >= ... >= m_d).")
    num = 1
    den = 1
    for i in range(d):
        for j in range(i + 1, d):
            num *= m_vec[i] - m_vec[j] + (j - i)
            den *= j - i
    return num // den


def decompose_permutation_adjacent_transpositions(
    perm: Sequence[int],
) -> dict[str, Any]:
    """Validate 0-indexed permutation $\\pi \\in S_n$ (`perm[i] = \\pi(i)`) and decompose it into
    1-indexed Coxeter generators $s_r = (r, r+1)$ ($1 \\le r \\le n-1$) such that
    $\\pi = s_{r_1} s_{r_2} \\cdots s_{r_L}$, returning inversion count $L$, parity $\\mathrm{sgn}(\\pi)$,
    and cycle-type partition.
    """
    arr = [int(x) for x in perm]
    n = len(arr)
    if sorted(arr) != list(range(n)):
        raise ValueError(f"Invalid permutation {arr}: expected a bijection on 0..{n - 1}.")
    work = list(arr)
    swaps_rev: list[int] = []
    for i in range(n):
        for j in range(n - 1 - i):
            if work[j] > work[j + 1]:
                work[j], work[j + 1] = work[j + 1], work[j]
                swaps_rev.append(j + 1)
    coxeter_word = list(reversed(swaps_rev))

    visited = [False] * n
    cycles: list[int] = []
    for i in range(n):
        if not visited[i]:
            ln = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = arr[cur]
                ln += 1
            cycles.append(ln)
    cycle_type = tuple(sorted(cycles, reverse=True))
    cnt = Counter(cycle_type)
    centralizer_order = math.prod((j**mj) * math.factorial(mj) for j, mj in cnt.items()) if n > 0 else 1
    return {
        "degree_n": n,
        "permutation": tuple(arr),
        "coxeter_word": tuple(coxeter_word),
        "inversion_count": len(coxeter_word),
        "sign": -1 if (len(coxeter_word) % 2 == 1) else 1,
        "is_even": (len(coxeter_word) % 2 == 0),
        "cycle_type": cycle_type,
        "centralizer_order": int(centralizer_order),
        "conjugacy_class_size": int(math.factorial(n) // centralizer_order) if n > 0 else 1,
    }


# ===========================================================================
# 2. Built-In Named Gallery of Group Representation & Multiplicity Instances
# ===========================================================================


def _unitary_3cycle_su3() -> np.ndarray:
    """Deterministic special unitary $U \\in SU(3)$ with nontrivial off-diagonal mixing."""
    from scipy.linalg import expm

    h_mat = np.array(
        [
            [0.25, 0.30 - 0.15j, 0.10 + 0.20j],
            [0.30 + 0.15j, -0.40, 0.25 - 0.10j],
            [0.10 - 0.20j, 0.25 + 0.10j, 0.15],
        ],
        dtype=complex,
    )
    return expm(1j * h_mat)


def _unitary_su2_demo() -> np.ndarray:
    """Deterministic special unitary $U \\in SU(2)$: $R_Y(2\\pi/5) R_Z(\\pi/3)$."""
    th = 2.0 * math.pi / 5.0
    ph = math.pi / 3.0
    ry = np.array([[math.cos(0.5 * th), -math.sin(0.5 * th)], [math.sin(0.5 * th), math.cos(0.5 * th)]], dtype=complex)
    rz = np.array([[ np.exp(-0.5j * ph), 0.0], [0.0, np.exp(0.5j * ph)]], dtype=complex)
    return ry @ rz


def _unitary_u4_slater() -> np.ndarray:
    """Deterministic 4-mode unitary $U \\in U(4)$ for $\\Lambda^2(\\mathbb{C}^4)$ Slater-determinant tests."""
    qft4 = np.array([[np.exp(2j * math.pi * r * c / 4.0) / 2.0 for c in range(4)] for r in range(4)], dtype=complex)
    phases = np.diag([1.0, np.exp(0.3j), np.exp(-0.5j), np.exp(0.7j)])
    return qft4 @ phases


_NAMED_GROUP_REP_INSTANCES: dict[str, dict[str, Any]] = {
    # 1. Symmetric Group S_n Irrep Matrix Elements [Beals 1997, Zoo #196; Jordan 2008, Zoo #106]
    "s3_standard_2_1": {
        "canonical_name": "symmetric_s3_standard_irrep_2_1",
        "problem_type": "symmetric_irrep_element",
        "partition": (2, 1),
        "permutation": (1, 2, 0),  # 3-cycle (0 1 2): rho_{0,0} = -1/2, rho_{1,0} = +sqrt(3)/2
        "row_index": 0,
        "col_index": 0,
    },
    "s3_standard_offdiag_2_1": {
        "canonical_name": "symmetric_s3_standard_offdiag_2_1",
        "problem_type": "symmetric_irrep_element",
        "partition": (2, 1),
        "permutation": (1, 2, 0),
        "row_index": 1,
        "col_index": 0,
    },
    "s4_hook_3_1": {
        "canonical_name": "symmetric_s4_standard_hook_3_1",
        "problem_type": "symmetric_irrep_element",
        "partition": (3, 1),
        "permutation": (1, 2, 3, 0),  # 4-cycle
        "row_index": 0,
        "col_index": 0,
    },
    "s4_self_dual_2_2": {
        "canonical_name": "symmetric_s4_self_conjugate_2_2",
        "problem_type": "symmetric_irrep_element",
        "partition": (2, 2),
        "permutation": (1, 2, 0, 3),  # even 3-cycle
        "row_index": 0,
        "col_index": 0,
    },
    "s5_hard_staircase_3_2": {
        "canonical_name": "symmetric_s5_irrep_3_2",
        "problem_type": "symmetric_irrep_element",
        "partition": (3, 2),
        "permutation": (1, 2, 3, 4, 0),  # 5-cycle
        "row_index": 0,
        "col_index": 1,
    },
    # 2. Alternating Group A_n Irrep Matrix Elements [Jordan 2008, Zoo #106]
    "a3_cyclic_chiral_2_1_plus": {
        "canonical_name": "alternating_a3_split_chiral_2_1_plus",
        "problem_type": "alternating_irrep_element",
        "partition": (2, 1),
        "permutation": (1, 2, 0),  # even 3-cycle in A_3 -> 1D complex eigenvalue exp(+i 2pi/3) or exp(-i 2pi/3)
        "alternating_branch": 1,
        "row_index": 0,
        "col_index": 0,
    },
    "a4_self_conjugate_2_2_plus": {
        "canonical_name": "alternating_a4_split_2_2_plus",
        "problem_type": "alternating_irrep_element",
        "partition": (2, 2),
        "permutation": (1, 2, 0, 3),  # even 3-cycle in A_4
        "alternating_branch": 1,
        "row_index": 0,
        "col_index": 0,
    },
    "a4_triplet_3_1": {
        "canonical_name": "alternating_a4_unsplit_triplet_3_1",
        "problem_type": "alternating_irrep_element",
        "partition": (3, 1),
        "permutation": (1, 2, 0, 3),
        "alternating_branch": 1,
        "row_index": 0,
        "col_index": 0,
    },
    # 3. Compact Unitary / Special Unitary Polynomial-Weight Irreps [BCH 2007, Zoo #197; Jordan 2008, Zoo #106]
    "su2_spin_three_halves_3": {
        "canonical_name": "su2_symmetric_spin_3_2_irrep",
        "problem_type": "unitary_lie_irrep_element",
        "partition": (3,),
        "lie_rank_d": 2,
        "unitary_matrix": "su2_demo",
        "row_index": 0,
        "col_index": 0,
    },
    "su2_mixed_doublet_2_1": {
        "canonical_name": "u2_mixed_schur_2_1_irrep",
        "problem_type": "unitary_lie_irrep_element",
        "partition": (2, 1),
        "lie_rank_d": 2,
        "unitary_matrix": "su2_demo",
        "row_index": 0,
        "col_index": 0,
    },
    "su3_adjoint_octet_2_1": {
        "canonical_name": "su3_gelfand_tsetlin_octet_2_1",
        "problem_type": "unitary_lie_irrep_element",
        "partition": (2, 1),
        "lie_rank_d": 3,
        "unitary_matrix": "su3_demo",
        "row_index": 0,
        "col_index": 0,
    },
    # 4. Special Orthogonal Spinor & Exterior Fermionic Irreps [Jordan 2008, Zoo #106]
    "so4_chiral_spinor_plus": {
        "canonical_name": "so4_weyl_spinor_plus_majorana",
        "problem_type": "orthogonal_spinor_element",
        "orthogonal_dim": 4,
        "spinor_chirality": 1,
        "skew_generator": [
            [0.0, 0.7, -0.3, 0.2],
            [-0.7, 0.0, 0.4, -0.5],
            [0.3, -0.4, 0.0, 0.6],
            [-0.2, 0.5, -0.6, 0.0],
        ],
        "row_index": 0,
        "col_index": 0,
    },
    "so6_dirac_spinor": {
        "canonical_name": "so6_dirac_spinor_majorana",
        "problem_type": "orthogonal_spinor_element",
        "orthogonal_dim": 6,
        "spinor_chirality": 0,  # full 8-dim Dirac spinor on 3 qubits
        "skew_generator": [
            [0.0, 0.5, -0.2, 0.0, 0.3, 0.0],
            [-0.5, 0.0, 0.4, -0.1, 0.0, 0.2],
            [0.2, -0.4, 0.0, 0.35, -0.15, 0.0],
            [0.0, 0.1, -0.35, 0.0, 0.45, -0.25],
            [-0.3, 0.0, 0.15, -0.45, 0.0, 0.3],
            [0.0, -0.2, 0.0, 0.25, -0.3, 0.0],
        ],
        "row_index": 0,
        "col_index": 0,
    },
    "u4_exterior_wedge2_slater": {
        "canonical_name": "u4_exterior_wedge2_slater_determinant",
        "problem_type": "exterior_fermionic_element",
        "lie_rank_d": 4,
        "wedge_degree_k": 2,
        "unitary_matrix": "u4_slater",
        "row_index": 0,  # Fock subset {0, 1}
        "col_index": 0,  # Fock subset {0, 1}
    },
    # 5. Kronecker, Littlewood-Richardson, Kostka, Plethysm & Character Row Sums [Zoo #460, #515, #516]
    "kronecker_s3_21_21_21": {
        "canonical_name": "kronecker_s3_standard_square",
        "problem_type": "kronecker_coefficient",
        "partition": (2, 1),
        "second_partition": (2, 1),
        "third_partition": (2, 1),  # g((2,1),(2,1),(2,1)) = 1
    },
    "kronecker_s4_31_31_31": {
        "canonical_name": "kronecker_s4_hook_square",
        "problem_type": "kronecker_coefficient",
        "partition": (3, 1),
        "second_partition": (3, 1),
        "third_partition": (3, 1),  # g((3,1),(3,1),(3,1)) = 1
    },
    "kronecker_s5_mult2_32_311_311": {
        "canonical_name": "kronecker_s5_higher_multiplicity_2",
        "problem_type": "kronecker_coefficient",
        "partition": (3, 2),
        "second_partition": (3, 1, 1),
        "third_partition": (3, 1, 1),  # g((3,2),(3,1,1),(3,1,1)) = 2!
    },
    "littlewood_richardson_s4_31_2_11": {
        "canonical_name": "lr_s4_hook_31_from_2_and_11",
        "problem_type": "littlewood_richardson",
        "partition": (3, 1),
        "second_partition": (2,),
        "third_partition": (1, 1),  # c^{(3,1)}_{(2),(1,1)} = 1
    },
    "littlewood_richardson_s6_mult2_321_21_21": {
        "canonical_name": "lr_s6_staircase_multiplicity_2",
        "problem_type": "littlewood_richardson",
        "partition": (3, 2, 1),
        "second_partition": (2, 1),
        "third_partition": (2, 1),  # c^{(3,2,1)}_{(2,1),(2,1)} = 2!
    },
    "kostka_s4_31_weight_211": {
        "canonical_name": "kostka_s4_31_weight_211_mult2",
        "problem_type": "kostka_number",
        "partition": (3, 1),
        "second_partition": (2, 1, 1),  # K_{(3,1),(2,1,1)} = 2
    },
    "plethysm_s4_sym2_sym2_22": {
        "canonical_name": "plethysm_s4_sym2_of_sym2_to_22",
        "problem_type": "plethysm_coefficient",
        "partition": (2,),         # outer lambda |- a=2
        "second_partition": (2,),  # inner mu |- b=2
        "third_partition": (2, 2), # target nu |- ab=4: a^{(2,2)}_{(2)[(2)]} = 1
    },
    "character_row_sum_s4_22": {
        "canonical_name": "bravyi_character_row_sum_s4_22",
        "problem_type": "character_row_sum",
        "partition": (2, 2),  # R_{(2,2)} = 3
    },
    # 6. High-Scale Analytical QRE Instances (100 - 200+ group degree, zero dense matrices!)
    "jordan_sn_staircase_n190": {
        "canonical_name": "jordan_s190_staircase_irrep",
        "problem_type": "symmetric_irrep_element",
        "partition": tuple(range(19, 0, -1)),  # n = 19*20/2 = 190, d_lam ~ 10^149!
        "permutation": tuple(list(range(1, 190)) + [0]),
        "row_index": 0,
        "col_index": 0,
    },
    "schur_su8_polyweight_n120": {
        "canonical_name": "bch_schur_su8_weight120",
        "problem_type": "unitary_lie_irrep_element",
        "partition": (35, 25, 20, 15, 10, 8, 5, 2),  # n = 120, d = 8
        "lie_rank_d": 8,
        "row_index": 0,
        "col_index": 0,
    },
    "spinor_so200_majorana": {
        "canonical_name": "jordan_so200_chiral_spinor_100q",
        "problem_type": "orthogonal_spinor_element",
        "orthogonal_dim": 200,
        "spinor_chirality": 1,
        "row_index": 0,
        "col_index": 0,
    },
    "kronecker_gpe_s120_hook": {
        "canonical_name": "bcghz_kronecker_s120_three_row",
        "problem_type": "kronecker_coefficient",
        "partition": (110, 6, 4),
        "second_partition": (110, 6, 4),
        "third_partition": (108, 8, 4),
    },
}


def resolve_group_representation_specification(
    instance: Any = "s3_standard_2_1",
    *,
    problem_type: str | None = None,
    partition: Sequence[int] | None = None,
    second_partition: Sequence[int] | None = None,
    third_partition: Sequence[int] | None = None,
    permutation: Sequence[int] | None = None,
    lie_rank_d: int | None = None,
    unitary_matrix: Any = None,
    orthogonal_dim: int | None = None,
    skew_generator: Any = None,
    spinor_chirality: int | None = None,
    alternating_branch: int | None = None,
    wedge_degree_k: int | None = None,
    row_index: int | None = None,
    col_index: int | None = None,
) -> dict[str, Any]:
    """Resolve named or custom group representation / multiplicity specifications into canonical metadata."""
    base: dict[str, Any] = {}
    label = "custom_group_representation"
    if isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key not in _NAMED_GROUP_REP_INSTANCES:
            raise ValueError(
                f"Unknown group representation instance '{instance}'. "
                f"Available named instances: {sorted(_NAMED_GROUP_REP_INSTANCES)}."
            )
        base = dict(_NAMED_GROUP_REP_INSTANCES[key])
        label = str(base["canonical_name"])
    elif isinstance(instance, dict):
        base = dict(instance)
        label = str(base.get("canonical_name", "dict_group_representation"))

    pt_raw = problem_type or base.get("problem_type", "symmetric_irrep_element")
    pt_map: dict[str, GroupRepProblemType] = {
        "symmetric_irrep_element": "symmetric_irrep_element",
        "symmetric": "symmetric_irrep_element",
        "sn_irrep": "symmetric_irrep_element",
        "young_yamanouchi": "symmetric_irrep_element",
        "alternating_irrep_element": "alternating_irrep_element",
        "alternating": "alternating_irrep_element",
        "an_irrep": "alternating_irrep_element",
        "unitary_lie_irrep_element": "unitary_lie_irrep_element",
        "unitary": "unitary_lie_irrep_element",
        "su_n": "unitary_lie_irrep_element",
        "u_n": "unitary_lie_irrep_element",
        "schur": "unitary_lie_irrep_element",
        "orthogonal_spinor_element": "orthogonal_spinor_element",
        "so_n": "orthogonal_spinor_element",
        "spinor": "orthogonal_spinor_element",
        "exterior_fermionic_element": "exterior_fermionic_element",
        "exterior": "exterior_fermionic_element",
        "slater": "exterior_fermionic_element",
        "kronecker_coefficient": "kronecker_coefficient",
        "kronecker": "kronecker_coefficient",
        "littlewood_richardson": "littlewood_richardson",
        "lr_coefficient": "littlewood_richardson",
        "kostka_number": "kostka_number",
        "kostka": "kostka_number",
        "plethysm_coefficient": "plethysm_coefficient",
        "plethysm": "plethysm_coefficient",
        "character_row_sum": "character_row_sum",
        "row_sum": "character_row_sum",
    }
    s_pt = str(pt_raw).lower().strip()
    if s_pt not in pt_map:
        raise ValueError(f"Unsupported problem_type '{pt_raw}'. Supported: {sorted(pt_map)}.")
    pt = pt_map[s_pt]

    r_idx = int(row_index if row_index is not None else base.get("row_index", 0))
    c_idx = int(col_index if col_index is not None else base.get("col_index", 0))

    if pt == "orthogonal_spinor_element":
        skew_in = skew_generator if skew_generator is not None else base.get("skew_generator")
        if skew_in is not None:
            skew_arr = np.asarray(skew_in, dtype=float)
            if skew_arr.ndim != 2 or skew_arr.shape[0] != skew_arr.shape[1] or skew_arr.shape[0] % 2 != 0:
                raise ValueError("skew_generator for SO(2m) spinor must be an even-dimensional square matrix.")
            skew_arr = 0.5 * (skew_arr - skew_arr.T)
            dim_2m = int(skew_arr.shape[0])
        else:
            dim_2m = int(orthogonal_dim if orthogonal_dim is not None else base.get("orthogonal_dim", 4))
            if dim_2m < 2 or dim_2m % 2 != 0:
                raise ValueError(f"orthogonal_dim for SO(2m) spinor must be an even integer >= 2, got {dim_2m}.")
            skew_arr = None
            if dim_2m <= 16:
                skew_arr = np.zeros((dim_2m, dim_2m), dtype=float)
                for a in range(dim_2m - 1):
                    skew_arr[a, a + 1] = 0.45 / (1.0 + 0.2 * a)
                    skew_arr[a + 1, a] = -skew_arr[a, a + 1]
        m_qubits = dim_2m // 2
        chir = int(spinor_chirality if spinor_chirality is not None else base.get("spinor_chirality", 1))
        if chir not in (-1, 0, 1):
            raise ValueError(f"spinor_chirality must be -1, 0, or +1, got {chir}.")
        irrep_dim = 1 << (m_qubits if chir == 0 else max(0, m_qubits - 1))
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "SO(2m)",
            "orthogonal_dim": dim_2m,
            "num_spinor_qubits": m_qubits,
            "spinor_chirality": chir,
            "skew_generator": skew_arr,
            "irrep_dimension": irrep_dim,
            "row_index": r_idx,
            "col_index": c_idx,
        }

    if pt == "exterior_fermionic_element":
        d_val = int(lie_rank_d if lie_rank_d is not None else base.get("lie_rank_d", 4))
        k_wed = int(
            wedge_degree_k
            if wedge_degree_k is not None
            else (sum(partition) if partition is not None else base.get("wedge_degree_k", 2))
        )
        if not (0 <= k_wed <= d_val):
            raise ValueError(f"wedge_degree_k ({k_wed}) must satisfy 0 <= k <= lie_rank_d ({d_val}).")
        u_raw = unitary_matrix if unitary_matrix is not None else base.get("unitary_matrix")
        u_mat: np.ndarray | None = None
        if isinstance(u_raw, str):
            u_mat = _unitary_u4_slater() if u_raw == "u4_slater" else (_unitary_su2_demo() if d_val == 2 else _unitary_3cycle_su3())
        elif u_raw is not None:
            u_mat = np.asarray(u_raw, dtype=complex)
        elif d_val <= 12:
            u_mat = np.fft.fft(np.eye(d_val, dtype=complex)) / math.sqrt(d_val)
        irrep_dim = math.comb(d_val, k_wed)
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "U(d)_exterior",
            "lie_rank_d": d_val,
            "wedge_degree_k": k_wed,
            "partition": tuple([1] * k_wed),
            "unitary_matrix": u_mat,
            "irrep_dimension": irrep_dim,
            "row_index": r_idx,
            "col_index": c_idx,
        }

    lam = normalize_partition(partition if partition is not None else base.get("partition", (2, 1)))
    if not lam:
        raise ValueError("Primary partition lambda must be non-empty.")

    if pt == "unitary_lie_irrep_element":
        d_val = int(lie_rank_d if lie_rank_d is not None else base.get("lie_rank_d", max(2, len(lam))))
        if len(lam) > d_val:
            raise ValueError(f"Partition {lam} has {len(lam)} rows > lie_rank_d={d_val} (zero representation of U({d_val})).")
        k_wt = sum(lam)
        u_raw = unitary_matrix if unitary_matrix is not None else base.get("unitary_matrix")
        u_mat_u: np.ndarray | None = None
        if isinstance(u_raw, str):
            u_mat_u = _unitary_su2_demo() if u_raw == "su2_demo" else (_unitary_3cycle_su3() if u_raw == "su3_demo" else _unitary_u4_slater())
        elif u_raw is not None:
            u_mat_u = np.asarray(u_raw, dtype=complex)
        elif d_val <= 8:
            u_mat_u = _unitary_su2_demo() if d_val == 2 else (_unitary_3cycle_su3() if d_val == 3 else np.fft.fft(np.eye(d_val, dtype=complex)) / math.sqrt(d_val))
        dim_weyl = weyl_unitary_irrep_dimension(lam, d_val)
        dim_sn = hook_length_dimension(lam)
        return {
            "label": label,
            "problem_type": pt,
            "group_family": f"SU({d_val})/U({d_val})",
            "partition": lam,
            "lie_rank_d": d_val,
            "tensor_power_k": k_wt,
            "unitary_matrix": u_mat_u,
            "irrep_dimension": dim_weyl,
            "schur_sn_multiplicity": dim_sn,
            "row_index": r_idx,
            "col_index": c_idx,
        }

    if pt in ("symmetric_irrep_element", "alternating_irrep_element"):
        n_deg = sum(lam)
        perm_in = permutation if permutation is not None else base.get("permutation")
        if perm_in is None:
            # Default nontrivial even cycle so both S_n and A_n work seamlessly
            perm_in = tuple([1, 2, 0] + list(range(3, n_deg))) if n_deg >= 3 else tuple(reversed(range(n_deg)))
        perm_info = decompose_permutation_adjacent_transpositions(perm_in)
        if perm_info["degree_n"] != n_deg:
            raise ValueError(
                f"Permutation length ({perm_info['degree_n']}) must match partition weight |lambda| = {n_deg}."
            )
        if pt == "alternating_irrep_element" and not perm_info["is_even"]:
            raise ValueError(f"Alternating group A_{n_deg} requires an even permutation (sgn=+1), got {list(perm_in)} with sgn=-1.")
        d_sn = hook_length_dimension(lam)
        self_conj = is_self_conjugate_partition(lam)
        branch = int(alternating_branch if alternating_branch is not None else base.get("alternating_branch", 1))
        if branch not in (-1, 1):
            raise ValueError(f"alternating_branch must be +1 or -1, got {branch}.")
        eff_dim = (d_sn // 2) if (pt == "alternating_irrep_element" and self_conj and d_sn >= 2) else d_sn
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "A_n" if pt == "alternating_irrep_element" else "S_n",
            "degree_n": n_deg,
            "partition": lam,
            "is_self_conjugate": self_conj,
            "alternating_branch": branch,
            "permutation_info": perm_info,
            "sn_irrep_dimension": d_sn,
            "irrep_dimension": eff_dim,
            "row_index": r_idx,
            "col_index": c_idx,
        }

    if pt == "kronecker_coefficient":
        n_deg = sum(lam)
        mu = normalize_partition(second_partition if second_partition is not None else base.get("second_partition", lam))
        nu = normalize_partition(third_partition if third_partition is not None else base.get("third_partition", lam))
        if sum(mu) != n_deg or sum(nu) != n_deg:
            raise ValueError(f"Kronecker partitions {lam}, {mu}, {nu} must all partition the same n={n_deg}.")
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "S_n_kronecker",
            "degree_n": n_deg,
            "partition": lam,
            "second_partition": mu,
            "third_partition": nu,
            "dim_lambda": hook_length_dimension(lam),
            "dim_mu": hook_length_dimension(mu),
            "dim_nu": hook_length_dimension(nu),
        }

    if pt == "littlewood_richardson":
        n_deg = sum(lam)
        mu = normalize_partition(second_partition if second_partition is not None else base.get("second_partition", (n_deg - 1,)))
        nu = normalize_partition(third_partition if third_partition is not None else base.get("third_partition", (1,)))
        if sum(mu) + sum(nu) != n_deg:
            raise ValueError(
                f"Littlewood-Richardson requires |lambda| ({n_deg}) == |mu| ({sum(mu)}) + |nu| ({sum(nu)})."
            )
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "S_n_littlewood_richardson",
            "degree_n": n_deg,
            "partition": lam,
            "second_partition": mu,
            "third_partition": nu,
            "dim_lambda": hook_length_dimension(lam),
            "dim_mu": hook_length_dimension(mu),
            "dim_nu": hook_length_dimension(nu),
        }

    if pt == "kostka_number":
        n_deg = sum(lam)
        raw_wt = second_partition if second_partition is not None else base.get("second_partition", tuple([1] * n_deg))
        wt_tuple = tuple(int(x) for x in raw_wt if int(x) > 0)
        if sum(wt_tuple) != n_deg:
            raise ValueError(f"Kostka weight composition {wt_tuple} must sum to |lambda| = {n_deg}.")
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "S_n_kostka",
            "degree_n": n_deg,
            "partition": lam,
            "second_partition": wt_tuple,
            "dim_lambda": hook_length_dimension(lam),
        }

    if pt == "plethysm_coefficient":
        mu = normalize_partition(second_partition if second_partition is not None else base.get("second_partition", (2,)))
        a_deg = sum(lam)
        b_deg = sum(mu)
        n_deg = a_deg * b_deg
        nu = normalize_partition(third_partition if third_partition is not None else base.get("third_partition", (n_deg,)))
        if sum(nu) != n_deg:
            raise ValueError(f"Plethysm requires |nu| ({sum(nu)}) == |lambda|*|mu| = {a_deg}*{b_deg} = {n_deg}.")
        return {
            "label": label,
            "problem_type": pt,
            "group_family": "S_b_wreath_S_a_plethysm",
            "degree_n": n_deg,
            "outer_degree_a": a_deg,
            "inner_degree_b": b_deg,
            "partition": lam,
            "second_partition": mu,
            "third_partition": nu,
            "dim_lambda": hook_length_dimension(lam),
            "dim_mu": hook_length_dimension(mu),
            "dim_nu": hook_length_dimension(nu),
        }

    # character_row_sum
    n_deg = sum(lam)
    return {
        "label": label,
        "problem_type": "character_row_sum",
        "group_family": "S_n_character_row_sum",
        "degree_n": n_deg,
        "partition": lam,
        "dim_lambda": hook_length_dimension(lam),
    }


# ===========================================================================
# 3. Typed Dataclasses & Complexity / Analytical Analyzer
# ===========================================================================


@dataclass
class GroupRepresentationParams:
    """Problem parameters for *Matrix Elements and Multiplicity Coefficients of Group Representations*."""

    instance: Any = "s3_standard_2_1"
    problem_type: GroupRepProblemType | None = None
    partition: tuple[int, ...] | None = None
    second_partition: tuple[int, ...] | None = None
    third_partition: tuple[int, ...] | None = None
    permutation: tuple[int, ...] | None = None
    lie_rank_d: int | None = None
    unitary_matrix: Any = None
    orthogonal_dim: int | None = None
    skew_generator: Any = None
    spinor_chirality: int | None = None
    alternating_branch: int | None = None
    wedge_degree_k: int | None = None
    row_index: int | None = None
    col_index: int | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroupRepresentationParams:
        quad = str(data.get("quadrature", "real")).lower().strip()
        if quad not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad}'.")

        ang_raw = data.get("evaluation_angle")
        ang_parsed: float | sp.Basic | None = None
        if ang_raw is not None:
            if isinstance(ang_raw, (int, float)):
                ang_parsed = float(ang_raw)
            elif isinstance(ang_raw, sp.Basic):
                ang_parsed = float(ang_raw.evalf()) if not ang_raw.free_symbols else ang_raw
            else:
                ex = _sympify_angle_safe(str(ang_raw))
                ang_parsed = float(ex.evalf()) if not ex.free_symbols else ex

        has_custom = any(
            data.get(k) is not None
            for k in (
                "partition",
                "permutation",
                "unitary_matrix",
                "skew_generator",
                "orthogonal_dim",
                "second_partition",
                "third_partition",
            )
        )
        inst_def = None if has_custom else "s3_standard_2_1"
        part_in = data.get("partition")
        sec_in = data.get("second_partition")
        thd_in = data.get("third_partition")
        perm_in = data.get("permutation")

        return cls(
            instance=data.get("instance", inst_def),
            problem_type=data.get("problem_type"),
            partition=tuple(int(x) for x in part_in) if part_in is not None else None,
            second_partition=tuple(int(x) for x in sec_in) if sec_in is not None else None,
            third_partition=tuple(int(x) for x in thd_in) if thd_in is not None else None,
            permutation=tuple(int(x) for x in perm_in) if perm_in is not None else None,
            lie_rank_d=int(data["lie_rank_d"]) if data.get("lie_rank_d") is not None else None,
            unitary_matrix=data.get("unitary_matrix"),
            orthogonal_dim=int(data["orthogonal_dim"]) if data.get("orthogonal_dim") is not None else None,
            skew_generator=data.get("skew_generator"),
            spinor_chirality=int(data["spinor_chirality"]) if data.get("spinor_chirality") is not None else None,
            alternating_branch=int(data["alternating_branch"]) if data.get("alternating_branch") is not None else None,
            wedge_degree_k=int(data["wedge_degree_k"]) if data.get("wedge_degree_k") is not None else None,
            row_index=int(data["row_index"]) if data.get("row_index") is not None else None,
            col_index=int(data["col_index"]) if data.get("col_index") is not None else None,
            evaluation_angle=ang_parsed,
            quadrature=quad,  # type: ignore[arg-type]
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class GroupRepresentationHyperparams:
    """Synthesis and precision hyperparameters for *Group Representations*."""

    method: GroupRepSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qae_ancillas: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroupRepresentationHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "young_yamanouchi_direct",
            "beals_symmetric_qft",
            "alternating_clifford_split",
            "schur_weyl_transform",
            "gelfand_tsetlin_lie_direct",
            "spinor_majorana_pauli_network",
            "fermionic_givens_exterior",
            "kronecker_jucys_murphy_gpe",
            "subgroup_multiplicity_gpe",
            "multiplicity_qae",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Group Representations method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        qae_b = data.get("qae_ancillas", data.get("qae_precision_bits"))
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            qae_ancillas=int(qae_b) if qae_b is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def estimate_group_representation_complexity_profile(
    resolved: dict[str, Any],
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Compare classical representation / multiplicity complexity against quantum QFT, Schur,
    Young–Yamanouchi, Majorana spinor, and Generalized Phase Estimation scaling [Zoo #106, #196, #197, #460, #515, #516].
    """
    eps = max(1e-9, float(error_budget))
    pt = resolved["problem_type"]

    if pt in ("symmetric_irrep_element", "alternating_irrep_element"):
        n_deg = int(resolved["degree_n"])
        d_ir = int(resolved["irrep_dimension"])
        log2_d = float(math.log2(max(1, d_ir)))
        q_qubits = 1 + max(1, int(math.ceil(log2_d)))
        return {
            "complexity_regime": (
                "Superpolynomial Worst-Case Speedup for Irrep Matrix Elements via Young-Yamanouchi / QFT_{S_n} "
                "[Beals 1997, Zoo #196; Jordan 2008, Zoo #106] (note: average-case & normalized characters are classically tractable)"
            ),
            "group_degree_n": n_deg,
            "irrep_dimension": d_ir,
            "log2_irrep_dimension": log2_d,
            "quantum_logical_qubits": q_qubits,
            "quantum_coxeter_steps_bound": n_deg * (n_deg - 1) // 2,
            "hadamard_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
            "qae_queries_for_eps": int(math.ceil(math.pi / eps)),
        }

    if pt == "unitary_lie_irrep_element":
        d_val = int(resolved["lie_rank_d"])
        k_wt = int(resolved["tensor_power_k"])
        dim_w = int(resolved["irrep_dimension"])
        return {
            "complexity_regime": (
                "Superpolynomial Worst-Case Speedup for Polynomial-Weight U(d)/SU(d) Irreps via Quantum Schur / "
                "Gelfand-Tsetlin Transform [Bacon, Chuang & Harrow 2007, Zoo #197; Jordan 2008, Zoo #106]"
            ),
            "lie_rank_d": d_val,
            "polynomial_weight_k": k_wt,
            "weyl_irrep_dimension": dim_w,
            "log2_weyl_dimension": float(math.log2(max(1, dim_w))),
            "gelfand_tsetlin_qubits": 1 + max(1, int(math.ceil(math.log2(max(2, dim_w))))),
            "schur_weyl_qubits": 1 + max(1, k_wt * int(math.ceil(math.log2(max(2, d_val))))),
            "hadamard_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
        }

    if pt == "orthogonal_spinor_element":
        dim_2m = int(resolved["orthogonal_dim"])
        m_q = int(resolved["num_spinor_qubits"])
        return {
            "complexity_regime": (
                "Exponential Worst-Case Speedup for SO(2m)/Spin(2m) Spinor Matrix Elements via Zero-Toffoli "
                "Jordan-Wigner Majorana Rotations [Jordan 2008, Zoo #106]"
            ),
            "orthogonal_dim": dim_2m,
            "spinor_qubits": m_q,
            "log2_spinor_dimension": max(0, m_q - (0 if resolved["spinor_chirality"] == 0 else 1)),
            "givens_plane_rotations": dim_2m * (dim_2m - 1) // 2,
            "toffoli_count": 0,
            "hadamard_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
        }

    if pt == "exterior_fermionic_element":
        d_val = int(resolved["lie_rank_d"])
        k_wed = int(resolved["wedge_degree_k"])
        return {
            "complexity_regime": (
                "Fermionic Givens Matchgate Realization of Exterior Wedge \\Lambda^k U(d) "
                "(Slater Determinants vs Symmetric Bosonic Permanents) [Jordan 2008, Zoo #106]"
            ),
            "modes_d": d_val,
            "fermions_k": k_wed,
            "exterior_dimension": int(resolved["irrep_dimension"]),
            "clements_givens_gates": d_val * (d_val - 1) // 2,
        }

    # Multiplicity & Character Row Sum problems [BCGHZ 2024, Zoo #460; LH 2025, Zoo #516; Panova 2026, Zoo #515]
    n_deg = int(resolved["degree_n"])
    if pt == "kronecker_coefficient":
        d_l = int(resolved["dim_lambda"])
        d_m = int(resolved["dim_mu"])
        d_n = int(resolved["dim_nu"])
        ratio = float((d_l * d_m) / max(1, d_n))
        # Check Panova (2026) [515] bounded-depth parameter k = n - nu_1
        k_depth = max(1, n_deg - int(resolved["third_partition"][0]))
        return {
            "complexity_regime": (
                "Normalized Kronecker & GPE Multiplicity Sampling [BCGHZ 2024, Zoo #460; Larocca & Havlicek 2025, Zoo #516] "
                "with Panova (2026) [Zoo #515] Classical-vs-Quantum Depth Analysis"
            ),
            "degree_n": n_deg,
            "dimension_ratio_d_alpha_over_d_beta": ratio,
            "panova_depth_k": k_depth,
            "quantum_gpe_poly_degree_est": 4 + 2 * k_depth,
            "panova_classical_exp_k2_degree_est": 4 * (k_depth * k_depth) + 1,
            "normalized_additive_shots_for_eps": int(math.ceil(1.0 / (eps * eps))),
            "exact_integer_gpe_shots_bound": float(min(1e30, max(1.0, ratio * ratio))),
            "positivity_complexity_class": "NP-hard and contained in QMA [IMW 2017; BCGHZ 2024, Zoo #460]",
        }

    if pt == "kostka_number":
        return {
            "complexity_regime": (
                "Kostka Multiplicity via Young-Subgroup GPE (in FP classically when d_lambda <= poly(n)) "
                "[Larocca & Havlicek 2025, Theorem 1, Zoo #516; Panova 2026, Zoo #515]"
            ),
            "degree_n": n_deg,
            "dim_lambda": int(resolved["dim_lambda"]),
            "classical_poly_when_poly_dim": True,
        }

    if pt == "littlewood_richardson":
        ratio_lr = float(int(resolved["dim_lambda"]) / max(1, int(resolved["dim_mu"]) * int(resolved["dim_nu"])))
        return {
            "complexity_regime": (
                "Littlewood-Richardson Multiplicity via S_m x S_k Restriction GPE "
                "(#P-complete in general; positivity in P via Knutson-Tao saturation) [LH 2025, Zoo #516; Panova 2026, Zoo #515]"
            ),
            "degree_n": n_deg,
            "dimension_ratio_d_alpha_over_d_beta": ratio_lr,
        }

    if pt == "plethysm_coefficient":
        a_d = int(resolved["outer_degree_a"])
        ratio_pl = float(int(resolved["dim_nu"]) / max(1, int(resolved["dim_lambda"]) * (int(resolved["dim_mu"]) ** a_d)))
        return {
            "complexity_regime": (
                "Plethysm Multiplicity a^nu_{lambda[mu]} via Wreath-Product S_b wr S_a GPE "
                "[Larocca & Havlicek 2025, Zoo #516; Panova 2026, Zoo #515]"
            ),
            "degree_n": n_deg,
            "dimension_ratio_d_alpha_over_d_beta": ratio_pl,
        }

    return {
        "complexity_regime": "Symmetric-Group Character Table Row Sum R_lambda via Burnside Conjugation Projector [BCGHZ 2024, Theorem 3, Zoo #460]",
        "degree_n": n_deg,
        "dim_lambda": int(resolved["dim_lambda"]),
    }


def analyze_group_representation(
    instance: Any = "s3_standard_2_1",
    *,
    problem_type: str | None = None,
    partition: Sequence[int] | None = None,
    second_partition: Sequence[int] | None = None,
    third_partition: Sequence[int] | None = None,
    permutation: Sequence[int] | None = None,
    lie_rank_d: int | None = None,
    unitary_matrix: Any = None,
    orthogonal_dim: int | None = None,
    skew_generator: Any = None,
    spinor_chirality: int | None = None,
    alternating_branch: int | None = None,
    wedge_degree_k: int | None = None,
    row_index: int | None = None,
    col_index: int | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive algebraic, combinatorial, and complexity-theoretic analyzer for
    *Matrix Elements and Multiplicity Coefficients of Group Representations*
    (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

    - Computes exact hook-length $S_n / A_n$ dimensions $d_\\lambda$, Weyl $U(d)/SU(d)$ dimensions
      $\\dim Q_\\lambda$, and $\\mathrm{Spin}(2m)$ chiral spinor dimensions up to $n = 10{,}000+$
      without exponential state enumeration!
    - For tractable instances, evaluates exact Young–Yamanouchi / $A_n$ Clifford-split / Gelfand–Tsetlin /
      Majorana spinor / Slater-determinant matrix elements, verifying unitarity and homomorphism identities.
    - Evaluates exact Kronecker $g_{\\lambda\\mu\\nu}$, Littlewood–Richardson $c^\\lambda_{\\mu\\nu}$,
      Kostka $K_{\\lambda\\mu}$, Plethysm $a^\\nu_{\\lambda[\\mu]}$, and Character Row Sums $R_\\lambda$,
      alongside Panova's `[515]` and Larocca–Havlíček's `[516]` classical-vs-quantum scaling profiles.
    """
    from tqg.algorithms.algebraic_number_theoretic.group_representations.common import (
        evaluate_exact_group_representation_quantity,
    )

    resolved = resolve_group_representation_specification(
        instance,
        problem_type=problem_type,
        partition=partition,
        second_partition=second_partition,
        third_partition=third_partition,
        permutation=permutation,
        lie_rank_d=lie_rank_d,
        unitary_matrix=unitary_matrix,
        orthogonal_dim=orthogonal_dim,
        skew_generator=skew_generator,
        spinor_chirality=spinor_chirality,
        alternating_branch=alternating_branch,
        wedge_degree_k=wedge_degree_k,
        row_index=row_index,
        col_index=col_index,
    )
    pt = resolved["problem_type"]
    comp = estimate_group_representation_complexity_profile(resolved, error_budget=error_budget)

    # Check tractability threshold so n = 100..10,000+ returns instantaneously!
    tractable = True
    if pt in ("symmetric_irrep_element", "alternating_irrep_element"):
        tractable = int(resolved["degree_n"]) <= 8 and int(resolved["sn_irrep_dimension"]) <= 128
    elif pt == "unitary_lie_irrep_element":
        d_v = int(resolved["lie_rank_d"])
        k_v = int(resolved["tensor_power_k"])
        tractable = (d_v**k_v) <= 256 and resolved.get("unitary_matrix") is not None
    elif pt == "orthogonal_spinor_element":
        tractable = int(resolved["num_spinor_qubits"]) <= 7 and resolved.get("skew_generator") is not None
    elif pt == "exterior_fermionic_element":
        tractable = int(resolved["lie_rank_d"]) <= 10 and resolved.get("unitary_matrix") is not None
    elif pt in ("kronecker_coefficient", "character_row_sum"):
        tractable = int(resolved["degree_n"]) <= 6
    elif pt == "littlewood_richardson":
        tractable = int(resolved["degree_n"]) <= 6
    elif pt == "kostka_number":
        tractable = int(resolved["degree_n"]) <= 7 and int(resolved["dim_lambda"]) <= 64
    elif pt == "plethysm_coefficient":
        tractable = int(resolved["degree_n"]) <= 6

    if not tractable:
        out_large: dict[str, Any] = {
            "label": resolved["label"],
            "problem_type": pt,
            "group_family": resolved["group_family"],
            "exact_available": False,
            "complexity": comp,
        }
        for k_meta in (
            "degree_n",
            "partition",
            "second_partition",
            "third_partition",
            "irrep_dimension",
            "sn_irrep_dimension",
            "dim_lambda",
            "dim_mu",
            "dim_nu",
            "lie_rank_d",
            "orthogonal_dim",
            "num_spinor_qubits",
            "is_self_conjugate",
        ):
            if k_meta in resolved:
                val = resolved[k_meta]
                # Keep JSON-safe (convert huge >64-bit ints to string alongside log10 if needed, though Python int is fine)
                out_large[k_meta] = val
                if isinstance(val, int) and val > 0 and k_meta in ("irrep_dimension", "sn_irrep_dimension", "dim_lambda"):
                    out_large[f"log10_{k_meta}"] = float(math.log10(val))
        return out_large

    exact_info = evaluate_exact_group_representation_quantity(resolved)
    return {
        "label": resolved["label"],
        "problem_type": pt,
        "group_family": resolved["group_family"],
        "exact_available": True,
        **exact_info,
        "complexity": comp,
    }
