"""Typed problem parameters, hyperparameters, classical & quantum code builders,
cyclotomic coset utilities, complexity profiles, and coding-theoretic analyzer for
*Weight Enumerators* (`weight_enumerators`).

Synthesizes all coding-theoretic, statistical-mechanical, number-theoretic, and quantum
error-correction paradigms in the Quantum Algorithm Zoo entry *Weight Enumerators* and
its foundational references:
1. **Quadratically Signed Weight Enumerators (QWGTs) & Canonical BQP / DQC1 Problems**
   $S(A, B, x, y) = \\sum_{c : A c = 0} (-1)^{c^T B c} x^{|c|} y^{n - |c|}$, including
   Knill & Laflamme's $\\mathsf{BQP}$-complete problem $S(A, \\mathrm{lwtr}(A), k, l)$ ($\\mathrm{diag}(A) = I_n$)
   and one-clean-qubit $\\mathsf{DQC1}$ bi-kernel problem $S([A; A^T], \\mathrm{lwtr}(A), k, l)$
   [Knill & Laflamme (2001) [65]].
2. **Classical Linear Code Weight Enumerators & MacWilliams Fourier Duality**
   $S_{\\mathcal{C}}(x, y) = \\sum_{c \\in \\mathcal{C}} x^{|c|} y^{n - |c|}$ and
   $S_{\\mathcal{C}^\\perp}(x, y) = \\frac{1}{|\\mathcal{C}|} S_{\\mathcal{C}}(y - x, y + x)$
   [MacWilliams (1963); Geraci & Van Bussel (2007) [46]].
3. **Graph Cycle-Space (Eulerian) & Cut-Space Ising / Potts Weight Enumerators**
   connecting zero-field Ising & Potts partition functions to binary linear code weight enumerators
   [Geraci (2008) [45]; Lidar (2004) [67]; Aharonov, Arad, Eban & Landau (2007) [3]].
4. **Irreducible Cyclic Code Weight Enumerators via Cyclotomic Cosets & Quantum Gauss Sums**
   evaluating exact codeword weights in $O(k^{2 s} (\\log q)^2)$ via McEliece's theorem and
   van Dam–Seroussi finite-field Gauss sums [Geraci & Van Bussel (2007) [46]; Geraci & Lidar (2008) [47];
   van Dam & Seroussi (2002) [109]].
5. **Quantum Shor–Laflamme, Rains Unitary & Shadow Weight Enumerators** $A_w(\\mathcal{Q}), B_w(\\mathcal{Q}), S_w(\\mathcal{Q})$
   via $n$-qubit parallelized SWAP and ancilla-free transversal Bell measurements for QEC code distance
   certification and $t$-uniform multipartite entanglement [Shor & Laflamme (1997); Rains (1998, 1999);
   Shi, Guo, Zhang & Zhao (2025)].
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import numpy as np
import sympy as sp

from tqg.qec import (
    QECStabilizerCode,
    _gf2_nullspace,
    _gf2_rref,
    bivariate_bicycle_qldpc_code,
    rotated_surface_code,
    steane_color_code,
)

EnumeratorType = Literal[
    "classical",
    "qwgt",
    "knill_laflamme_bqp",
    "knill_laflamme_dqc1",
    "dual_macwilliams",
    "cyclic_coset",
    "graph_ising",
    "shor_laflamme",
    "rains_shadow",
]

WeightEnumeratorSynthesisMethod = Literal[
    "auto",
    "knill_laflamme_pauli_network",
    "qwgt_control_free_clifford",
    "qwgt_clifford_interferometer",
    "dqc1_knill_laflamme_trace",
    "macwilliams_dual_interferometer",
    "geraci_van_bussel_cyclic_gauss",
    "graph_cycle_ising_enumerator",
    "qae_weight_enumerator",
    "fourier_weight_spectrum_qpe",
    "parallel_swap_shor_laflamme",
    "transversal_bell_shadow",
]


_NAMED_WEIGHT_ENUMERATOR_CODES: dict[str, dict[str, Any]] = {
    "repetition_3": {
        "canonical_name": "binary_repetition_3_1_3",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "parity_matrix_a": [
            [1, 1, 0],
            [0, 1, 1],
        ],
    },
    "repetition_5": {
        "canonical_name": "binary_repetition_5_1_5",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "parity_matrix_a": [
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
        ],
    },
    "parity_4": {
        "canonical_name": "single_parity_check_4_3_2",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "parity_matrix_a": [[1, 1, 1, 1]],
    },
    "hamming_7_4": {
        "canonical_name": "hamming_7_4_3",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "parity_matrix_a": [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
    },
    "simplex_7_3": {
        "canonical_name": "simplex_dual_hamming_7_3_4",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "generator_matrix_g": [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
    },
    "extended_hamming_8_4": {
        "canonical_name": "extended_hamming_rm_1_3_self_dual_8_4_4",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "parity_matrix_a": [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
    },
    "reed_muller_1_3": {
        "canonical_name": "extended_hamming_rm_1_3_self_dual_8_4_4",
        "code_family": "binary_linear",
        "default_enumerator": "classical",
        "parity_matrix_a": [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
    },
    "golay_24_12": {
        "canonical_name": "extended_binary_golay_24_12_8",
        "code_family": "binary_linear_golay24",
        "default_enumerator": "classical",
    },
    # Knill & Laflamme (2001) [Zoo #65] canonical BQP-complete & DQC1 QWGT instances (diag(A) = I_n)
    "knill_laflamme_bqp_4": {
        "canonical_name": "knill_laflamme_bqp_complete_4bit",
        "code_family": "knill_laflamme",
        "default_enumerator": "knill_laflamme_bqp",
        # diag(A) = I_4, rank 2 over F_2 -> 4 codewords with S(A, lwtr(A), 4, 3) = 321 >= 0.5 * 5^4 = 312.5!
        "parity_matrix_a": [
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 1, 1],
            [0, 1, 1, 1],
        ],
    },
    "knill_laflamme_bqp_negative_4": {
        "canonical_name": "knill_laflamme_bqp_negative_sign_4bit",
        "code_family": "knill_laflamme",
        "default_enumerator": "knill_laflamme_bqp",
        # Interleaved diag(A) = I_4 where S(A, lwtr(A), 4, 3) = -463, |S| = 463 >= 312.5 with NEGATIVE sign!
        "parity_matrix_a": [
            [1, 0, 1, 0],
            [1, 1, 1, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
        ],
    },
    "knill_laflamme_dqc1_4": {
        "canonical_name": "knill_laflamme_dqc1_one_bit_4bit",
        "code_family": "knill_laflamme",
        "default_enumerator": "knill_laflamme_dqc1",
        "parity_matrix_a": [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 0],
            [1, 1, 0, 1],
        ],
    },
    # Geraci (2008) [Zoo #45] & Lidar (2004) [Zoo #67] Graph Cycle-Space / Ising Weight Enumerators
    "geraci_cycle_c4": {
        "canonical_name": "geraci_eulerian_cycle_c4",
        "code_family": "graph_ising",
        "default_enumerator": "graph_ising",
        "num_vertices": 4,
        "edges": [(0, 1), (1, 2), (2, 3), (0, 3)],
    },
    "geraci_diamond": {
        "canonical_name": "geraci_eulerian_diamond_g4",
        "code_family": "graph_ising",
        "default_enumerator": "graph_ising",
        "num_vertices": 4,
        "edges": [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)],
    },
    "geraci_k4": {
        "canonical_name": "geraci_complete_k4_cycle_code",
        "code_family": "graph_ising",
        "default_enumerator": "graph_ising",
        "num_vertices": 4,
        "edges": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    },
    # Geraci & Van Bussel (2007) [Zoo #46] & Geraci & Lidar (2008) [Zoo #47] Irreducible Cyclic Codes
    "cyclic_simplex_7_3": {
        "canonical_name": "irreducible_cyclic_simplex_7_3",
        "code_family": "irreducible_cyclic",
        "default_enumerator": "cyclic_coset",
        "field_q": 2,
        "extension_k": 3,
        "index_n": 1,  # n = (2^3 - 1)/1 = 7, d = gcd(1, 7) = 1
    },
    "cyclic_21_6": {
        "canonical_name": "irreducible_cyclic_21_6_index3",
        "code_family": "irreducible_cyclic",
        "default_enumerator": "cyclic_coset",
        "field_q": 2,
        "extension_k": 6,
        "index_n": 3,  # n = (2^6 - 1)/3 = 21, d = gcd(3, 63) = 3 -> nontrivial Gauss sums over GF(64)!
    },
    "cyclic_13_3_ternary": {
        "canonical_name": "irreducible_cyclic_ternary_13_3",
        "code_family": "irreducible_cyclic",
        "default_enumerator": "cyclic_coset",
        "field_q": 3,
        "extension_k": 3,
        "index_n": 2,  # n = (3^3 - 1)/2 = 13, d = gcd(2, 13) = 1
    },
    "cyclic_8_2_ternary": {
        "canonical_name": "irreducible_cyclic_ternary_4_2_index2",
        "code_family": "irreducible_cyclic",
        "default_enumerator": "cyclic_coset",
        "field_q": 3,
        "extension_k": 2,
        "index_n": 2,  # n = (3^2 - 1)/2 = 4, d = gcd(2, 4) = 2 -> quadratic Gauss sum over GF(9)!
    },
    # Quantum Error-Correcting Codes & Multipartite Entangled States [Shor & Laflamme 1997; Rains 1999; Shi et al. 2025]
    "ghz_3": {
        "canonical_name": "ghz_state_3_0_2",
        "code_family": "quantum_stabilizer",
        "default_enumerator": "shor_laflamme",
        "stabilizers": ["ZZI", "IZZ", "XXX"],
    },
    "ame_5_2_ring": {
        "canonical_name": "ame_5_2_cluster_ring_5_0_3",
        "code_family": "quantum_stabilizer",
        "default_enumerator": "shor_laflamme",
        "graph_edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)],
        "num_qubits": 5,
    },
    "repetition_3_quantum": {
        "canonical_name": "quantum_bit_flip_code_3_1_1",
        "code_family": "quantum_css",
        "default_enumerator": "shor_laflamme",
        "hx": np.zeros((0, 3), dtype=np.uint8),
        "hz": [[1, 1, 0], [0, 1, 1]],
        "lx": [[1, 1, 1]],
        "lz": [[1, 0, 0]],
        "distance": 1,
    },
    "four_qubit_4_2_2": {
        "canonical_name": "quantum_error_detecting_4_2_2",
        "code_family": "quantum_css",
        "default_enumerator": "shor_laflamme",
        "hx": [[1, 1, 1, 1]],
        "hz": [[1, 1, 1, 1]],
        "lx": [[1, 1, 0, 0], [1, 0, 1, 0]],
        "lz": [[0, 1, 0, 1], [0, 0, 1, 1]],
        "distance": 2,
    },
    "five_qubit_5_1_3": {
        "canonical_name": "laflamme_perfect_code_5_1_3",
        "code_family": "quantum_stabilizer",
        "default_enumerator": "shor_laflamme",
        "stabilizers": ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
        "logical_z": "ZZZZZ",
        "logical_x": "XXXXX",
    },
    "steane_7_1_3": {
        "canonical_name": "steane_color_code_7_1_3",
        "code_family": "quantum_qec_builtin",
        "default_enumerator": "shor_laflamme",
        "builder": "steane",
    },
    "rotated_surface_3": {
        "canonical_name": "rotated_surface_code_9_1_3",
        "code_family": "quantum_qec_builtin",
        "default_enumerator": "shor_laflamme",
        "builder": "surface_3",
    },
    "bivariate_bicycle_72_12_6": {
        "canonical_name": "bivariate_bicycle_qldpc_72_12_6",
        "code_family": "quantum_qec_builtin",
        "default_enumerator": "shor_laflamme",
        "builder": "bb_72",
    },
}


def _build_golay_24_generator() -> np.ndarray:
    """Construct the canonical $[24, 12, 8]$ self-dual Extended Binary Golay Code generator $G = [I_{12} \\mid P]$."""
    # Paley / icosahedral circulant-bordered 12x12 matrix P over GF(2) (P^T = P, P^2 = I mod 2)
    c11 = [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0]  # quadratic residues mod 11 indicator shifted
    p_mat = np.zeros((12, 12), dtype=int)
    p_mat[0, 0] = 0
    p_mat[0, 1:] = 1
    p_mat[1:, 0] = 1
    for r in range(11):
        for c in range(11):
            p_mat[1 + r, 1 + c] = c11[(c - r) % 11]
    return np.hstack([np.eye(12, dtype=int), p_mat]) % 2


def _euler_totient(n: int) -> int:
    res = n
    x = n
    f = 2
    while f * f <= x:
        if x % f == 0:
            while x % f == 0:
                x //= f
            res -= res // f
        f += 1
    if x > 1:
        res -= res // x
    return res


def _multiplicative_order(q: int, f: int) -> int:
    if f <= 1:
        return 1
    if math.gcd(q, f) != 1:
        raise ValueError(f"gcd(q={q}, f={f}) != 1; multiplicative order undefined.")
    cur = q % f
    k = 1
    while cur != 1:
        cur = (cur * q) % f
        k += 1
    return k


def compute_cyclotomic_cosets(modulus_n: int, field_q: int = 2) -> dict[str, Any]:
    """Compute $q$-cyclotomic cosets of $\\{0, 1, \\dots, N-1\\}$ in $O(N)$ time and verify
    Euler's totient counting formula $N_C = \\sum_{f \\mid N} \\phi(f) / \\mathrm{ord}_q(f)$
    [Geraci & Van Bussel (2007), Zoo #46].
    """
    n_mod = int(modulus_n)
    q_val = int(field_q)
    if n_mod < 1:
        raise ValueError(f"modulus_n must be >= 1, got {n_mod}.")
    if q_val < 2 or math.gcd(n_mod, q_val) != 1:
        raise ValueError(f"compute_cyclotomic_cosets requires field_q >= 2 coprime to modulus_n ({q_val}, {n_mod}).")

    # Divisors of N for exact Euler-totient formula N_C = sum_{f | N} phi(f) / ord_q(f)
    divs: list[int] = []
    r_lim = int(math.isqrt(n_mod))
    for d in range(1, r_lim + 1):
        if n_mod % d == 0:
            divs.append(d)
            if d * d != n_mod:
                divs.append(n_mod // d)
    euler_count = sum(_euler_totient(f) // _multiplicative_order(q_val, f) for f in divs)

    if n_mod > 50_000:
        # For huge N (e.g., N = 358,701 in Geraci & Van Bussel [Zoo #46]), still fast in O(N) Python array!
        visited = bytearray(n_mod)
        leaders: list[int] = []
        sizes: list[int] = []
        for s in range(n_mod):
            if visited[s]:
                continue
            leaders.append(s)
            cur = s
            sz = 0
            while not visited[cur]:
                visited[cur] = 1
                sz += 1
                cur = (cur * q_val) % n_mod
            sizes.append(sz)
        return {
            "modulus_n": n_mod,
            "field_q": q_val,
            "num_cosets": len(leaders),
            "euler_formula_count": euler_count,
            "euler_formula_verified": len(leaders) == euler_count,
            "coset_leaders": leaders,
            "coset_sizes": sizes,
        }

    visited = bytearray(n_mod)
    cosets: list[list[int]] = []
    for s in range(n_mod):
        if visited[s]:
            continue
        orbit: list[int] = []
        cur = s
        while not visited[cur]:
            visited[cur] = 1
            orbit.append(cur)
            cur = (cur * q_val) % n_mod
        cosets.append(orbit)

    return {
        "modulus_n": n_mod,
        "field_q": q_val,
        "num_cosets": len(cosets),
        "euler_formula_count": euler_count,
        "euler_formula_verified": len(cosets) == euler_count,
        "coset_leaders": [c[0] for c in cosets],
        "coset_sizes": [len(c) for c in cosets],
        "cosets": cosets,
    }


def _sympify_angle_safe(s: str) -> sp.Basic:
    clean = s.strip()
    if clean.isidentifier():
        return sp.Symbol(clean, real=True)
    toks = set(re.findall(r"[A-Za-z_]\\w*", clean))
    reserved = {"sin", "cos", "tan", "exp", "log", "sqrt", "pi", "E", "I"}
    loc = {t: sp.Symbol(t, real=True) for t in toks if t not in reserved}
    return sp.sympify(clean, locals=loc)


def _graph_incidence_matrix(num_vertices: int, edges: list[tuple[int, int]]) -> np.ndarray:
    d_mat = np.zeros((num_vertices, len(edges)), dtype=int)
    for idx_e, (u, v) in enumerate(edges):
        if int(u) != int(v):
            d_mat[int(u), idx_e] ^= 1
            d_mat[int(v), idx_e] ^= 1
    return d_mat


def resolve_weight_enumerator_specification(
    code: Any = "hamming_7_4",
    *,
    enumerator_type: str | None = None,
    parity_matrix_a: Any = None,
    generator_matrix_g: Any = None,
    quadratic_matrix_b: Any = None,
    graph: Any = None,
    stabilizers: list[str] | None = None,
    field_q: int = 2,
    extension_k: int = 3,
    index_n: int = 1,
) -> dict[str, Any]:
    """Normalize any classical linear code, QWGT matrix pair, graph cycle/cut model, irreducible
    cyclic code, or quantum `QECStabilizerCode` / stabilizer list into a canonical descriptor.
    """
    # 1. Direct QECStabilizerCode instance from `tqg.qec`
    if isinstance(code, QECStabilizerCode):
        return {
            "label": code.name,
            "code_family": "quantum_css",
            "enumerator_type": enumerator_type or "shor_laflamme",
            "qec_code": code,
            "hx": code.hx,
            "hz": code.hz,
            "lx": code.lx,
            "lz": code.lz,
            "num_qubits": code.num_physical_qubits,
            "num_logical_qubits": code.num_logical_qubits,
            "distance_hint": code.distance,
        }

    # 2. Explicit quantum stabilizer strings
    if stabilizers is not None or (
        isinstance(code, (list, tuple)) and len(code) > 0 and isinstance(code[0], str)
    ):
        stabs = list(stabilizers if stabilizers is not None else code)
        n_q = len(stabs[0].lstrip("+-"))
        return {
            "label": f"stabilizer_{n_q}_{n_q - len(stabs)}",
            "code_family": "quantum_stabilizer",
            "enumerator_type": enumerator_type or "shor_laflamme",
            "stabilizers": stabs,
            "num_qubits": n_q,
            "num_logical_qubits": max(0, n_q - len(stabs)),
        }

    # 3. Explicit parity-check matrix A or generator matrix G (or numpy array passed as `code`)
    if parity_matrix_a is not None or generator_matrix_g is not None or isinstance(code, np.ndarray) or (
        isinstance(code, (list, tuple)) and len(code) > 0 and isinstance(code[0], (list, tuple, np.ndarray))
    ):
        if generator_matrix_g is not None and parity_matrix_a is None:
            g_mat = np.asarray(generator_matrix_g, dtype=int) % 2
            rref_g, piv_g = _gf2_rref(g_mat)
            g_basis = rref_g[: len(piv_g)].astype(int)
            a_mat = _gf2_nullspace(g_basis).astype(int) if g_basis.size else np.eye(g_mat.shape[1], dtype=int)
            if a_mat.shape[0] == 0:
                a_mat = np.zeros((1, g_mat.shape[1]), dtype=int)
        else:
            raw_a = parity_matrix_a if parity_matrix_a is not None else code
            a_mat = np.asarray(raw_a, dtype=int) % 2
            if a_mat.ndim == 1:
                a_mat = a_mat[None, :]
            g_basis = _gf2_nullspace(a_mat).astype(int)

        n_c = int(a_mat.shape[1])
        is_sq_diag_i = (a_mat.shape[0] == n_c) and np.array_equal(np.diag(a_mat) % 2, np.ones(n_c, dtype=int))

        b_mat: np.ndarray | None = None
        if isinstance(quadratic_matrix_b, str) and quadratic_matrix_b.lower() in ("lwtr", "lower", "strict_lower"):
            if a_mat.shape[0] != n_c:
                raise ValueError("quadratic_matrix_b='lwtr' requires a square parity_matrix_a.")
            b_mat = np.tril(a_mat, -1) % 2
        elif quadratic_matrix_b is not None:
            b_mat = np.asarray(quadratic_matrix_b, dtype=int) % 2
        elif enumerator_type in ("knill_laflamme_bqp", "knill_laflamme_dqc1"):
            if a_mat.shape[0] != n_c:
                raise ValueError(f"enumerator_type='{enumerator_type}' requires a square parity_matrix_a.")
            b_mat = np.tril(a_mat, -1) % 2

        eff_enum = enumerator_type or ("qwgt" if b_mat is not None else "classical")
        if eff_enum == "knill_laflamme_dqc1":
            a_bi = np.vstack([a_mat, a_mat.T]) % 2
            g_bi = _gf2_nullspace(a_bi).astype(int)
            return {
                "label": f"knill_laflamme_dqc1_{n_c}bit",
                "code_family": "knill_laflamme",
                "enumerator_type": eff_enum,
                "parity_matrix_a": a_mat,
                "effective_parity_matrix": a_bi,
                "generator_matrix_g": g_bi,
                "quadratic_matrix_b": b_mat if b_mat is not None else np.tril(a_mat, -1) % 2,
                "code_length_n": n_c,
                "code_dimension_k": int(g_bi.shape[0]),
                "has_unit_diagonal": is_sq_diag_i,
            }

        return {
            "label": f"linear_code_{n_c}_{g_basis.shape[0]}",
            "code_family": "knill_laflamme" if eff_enum == "knill_laflamme_bqp" else "binary_linear",
            "enumerator_type": eff_enum,
            "parity_matrix_a": a_mat,
            "effective_parity_matrix": a_mat,
            "generator_matrix_g": g_basis,
            "quadratic_matrix_b": b_mat,
            "code_length_n": n_c,
            "code_dimension_k": int(g_basis.shape[0]),
            "has_unit_diagonal": is_sq_diag_i,
        }

    # 4. Explicit graph cycle/cut specification [Geraci, Zoo #45; Lidar, Zoo #67]
    if graph is not None or (isinstance(code, dict) and "edges" in code):
        src_g = graph if graph is not None else code
        raw_e = src_g["edges"] if isinstance(src_g, dict) else src_g
        edges = [(int(e[0]), int(e[1])) for e in raw_e]
        n_v = int(src_g["num_vertices"]) if (isinstance(src_g, dict) and "num_vertices" in src_g) else (
            max((max(u, v) for u, v in edges), default=0) + 1
        )
        inc = _graph_incidence_matrix(n_v, edges)
        g_cyc = _gf2_nullspace(inc).astype(int)
        return {
            "label": f"graph_cycle_G{n_v}_{len(edges)}e",
            "code_family": "graph_ising",
            "enumerator_type": enumerator_type or "graph_ising",
            "num_vertices": n_v,
            "edges": edges,
            "parity_matrix_a": inc,
            "effective_parity_matrix": inc,
            "generator_matrix_g": g_cyc,
            "quadratic_matrix_b": None,
            "code_length_n": len(edges),
            "code_dimension_k": int(g_cyc.shape[0]),
            "has_unit_diagonal": False,
        }

    # 5. Explicit cyclic_coset specification without named preset
    if enumerator_type == "cyclic_coset" and (
        code is None or (isinstance(code, str) and not code.lower().startswith("cyclic_"))
    ):
        q_v, k_v, idx_n = int(field_q), int(extension_k), int(index_n)
        if (q_v**k_v - 1) % idx_n != 0:
            raise ValueError(f"index_n={idx_n} must divide q^k - 1 = {q_v**k_v - 1}.")
        n_cw = (q_v**k_v - 1) // idx_n
        return {
            "label": f"irreducible_cyclic_q{q_v}_k{k_v}_N{idx_n}",
            "code_family": "irreducible_cyclic",
            "enumerator_type": "cyclic_coset",
            "field_q": q_v,
            "extension_k": k_v,
            "index_n": idx_n,
            "code_length_n": n_cw,
            "code_dimension_k": k_v,
        }

    # 6. Named presets & parametric patterns (`repetition_<n>`, `parity_<n>`, `hamming_<r>`, `rotated_surface_<d>`)
    key = str(code or "hamming_7_4").lower().strip()

    m_rep = re.match(r"^repetition_(\d+)$", key)
    if m_rep and key not in _NAMED_WEIGHT_ENUMERATOR_CODES:
        n_r = max(2, int(m_rep.group(1)))
        a_r = np.zeros((n_r - 1, n_r), dtype=int)
        for i in range(n_r - 1):
            a_r[i, i] = 1
            a_r[i, i + 1] = 1
        g_r = np.ones((1, n_r), dtype=int)
        return {
            "label": key,
            "code_family": "binary_linear",
            "enumerator_type": enumerator_type or "classical",
            "parity_matrix_a": a_r,
            "effective_parity_matrix": a_r,
            "generator_matrix_g": g_r,
            "quadratic_matrix_b": None,
            "code_length_n": n_r,
            "code_dimension_k": 1,
            "has_unit_diagonal": False,
        }

    m_par = re.match(r"^parity_(\d+)$", key)
    if m_par and key not in _NAMED_WEIGHT_ENUMERATOR_CODES:
        n_p = max(2, int(m_par.group(1)))
        a_p = np.ones((1, n_p), dtype=int)
        g_p = _gf2_nullspace(a_p).astype(int)
        return {
            "label": key,
            "code_family": "binary_linear",
            "enumerator_type": enumerator_type or "classical",
            "parity_matrix_a": a_p,
            "effective_parity_matrix": a_p,
            "generator_matrix_g": g_p,
            "quadratic_matrix_b": None,
            "code_length_n": n_p,
            "code_dimension_k": n_p - 1,
            "has_unit_diagonal": False,
        }

    m_ham = re.match(r"^hamming_r(\d+)$", key)
    if m_ham:
        r_h = max(2, int(m_ham.group(1)))
        n_h = (1 << r_h) - 1
        cols = [
            [(col_v >> b) & 1 for b in range(r_h)]
            for col_v in range(1, n_h + 1)
        ]
        a_h = np.array(cols, dtype=int).T
        g_h = _gf2_nullspace(a_h).astype(int) if n_h <= 256 else np.zeros((0, n_h), dtype=int)
        return {
            "label": f"hamming_{n_h}_{n_h - r_h}_3",
            "code_family": "binary_linear",
            "enumerator_type": enumerator_type or "classical",
            "parity_matrix_a": a_h,
            "effective_parity_matrix": a_h,
            "generator_matrix_g": g_h,
            "quadratic_matrix_b": None,
            "code_length_n": n_h,
            "code_dimension_k": n_h - r_h,
            "has_unit_diagonal": False,
        }

    m_surf = re.match(r"^rotated_surface_(\d+)$", key)
    if m_surf and key not in _NAMED_WEIGHT_ENUMERATOR_CODES:
        d_s = int(m_surf.group(1))
        sc = rotated_surface_code(d_s)
        return resolve_weight_enumerator_specification(sc, enumerator_type=enumerator_type)

    if key not in _NAMED_WEIGHT_ENUMERATOR_CODES:
        raise ValueError(
            f"Unknown Weight Enumerators code '{code}'. Supported: {sorted(_NAMED_WEIGHT_ENUMERATOR_CODES)}, "
            f"'repetition_<n>', 'parity_<n>', 'hamming_r<r>', 'rotated_surface_<d>', or explicit matrices/QECStabilizerCode."
        )

    base = _NAMED_WEIGHT_ENUMERATOR_CODES[key]
    fam = base["code_family"]
    eff_enum = enumerator_type or base["default_enumerator"]

    if fam == "binary_linear_golay24":
        g24 = _build_golay_24_generator()
        return {
            "label": base["canonical_name"],
            "code_family": "binary_linear",
            "enumerator_type": eff_enum,
            "parity_matrix_a": g24,  # Self-dual: H == G!
            "effective_parity_matrix": g24,
            "generator_matrix_g": g24,
            "quadratic_matrix_b": np.asarray(quadratic_matrix_b, dtype=int) % 2 if quadratic_matrix_b is not None else None,
            "code_length_n": 24,
            "code_dimension_k": 12,
            "has_unit_diagonal": False,
        }

    if fam == "quantum_qec_builtin":
        b_tag = base["builder"]
        qec_obj = (
            steane_color_code()
            if b_tag == "steane"
            else (rotated_surface_code(3) if b_tag == "surface_3" else bivariate_bicycle_qldpc_code())
        )
        return resolve_weight_enumerator_specification(qec_obj, enumerator_type=eff_enum)

    if fam == "quantum_css":
        hx_m = np.asarray(base["hx"], dtype=np.uint8) & 1
        hz_m = np.asarray(base["hz"], dtype=np.uint8) & 1
        lx_m = np.asarray(base["lx"], dtype=np.uint8) & 1
        lz_m = np.asarray(base["lz"], dtype=np.uint8) & 1
        qec_c = QECStabilizerCode(
            name=base["canonical_name"],
            hx=hx_m,
            hz=hz_m,
            lx=lx_m,
            lz=lz_m,
            distance=int(base["distance"]),
        )
        return resolve_weight_enumerator_specification(qec_c, enumerator_type=eff_enum)

    if fam == "quantum_stabilizer":
        if "graph_edges" in base:
            n_q = int(base["num_qubits"])
            return {
                "label": base["canonical_name"],
                "code_family": "quantum_stabilizer",
                "enumerator_type": eff_enum,
                "graph_edges": list(base["graph_edges"]),
                "num_qubits": n_q,
                "num_logical_qubits": 0,
            }
        stabs_b = list(base["stabilizers"])
        n_q = len(stabs_b[0])
        return {
            "label": base["canonical_name"],
            "code_family": "quantum_stabilizer",
            "enumerator_type": eff_enum,
            "stabilizers": stabs_b,
            "logical_x": base.get("logical_x"),
            "logical_z": base.get("logical_z"),
            "num_qubits": n_q,
            "num_logical_qubits": max(0, n_q - len(stabs_b)),
        }

    if fam == "irreducible_cyclic":
        q_v = int(base["field_q"])
        k_v = int(base["extension_k"])
        idx_n = int(base["index_n"])
        return {
            "label": base["canonical_name"],
            "code_family": "irreducible_cyclic",
            "enumerator_type": eff_enum,
            "field_q": q_v,
            "extension_k": k_v,
            "index_n": idx_n,
            "code_length_n": (q_v**k_v - 1) // idx_n,
            "code_dimension_k": k_v,
        }

    if fam == "graph_ising":
        n_v = int(base["num_vertices"])
        ed = list(base["edges"])
        inc = _graph_incidence_matrix(n_v, ed)
        g_cyc = _gf2_nullspace(inc).astype(int)
        return {
            "label": base["canonical_name"],
            "code_family": "graph_ising",
            "enumerator_type": eff_enum,
            "num_vertices": n_v,
            "edges": ed,
            "parity_matrix_a": inc,
            "effective_parity_matrix": inc,
            "generator_matrix_g": g_cyc,
            "quadratic_matrix_b": np.asarray(quadratic_matrix_b, dtype=int) % 2 if quadratic_matrix_b is not None else None,
            "code_length_n": len(ed),
            "code_dimension_k": int(g_cyc.shape[0]),
            "has_unit_diagonal": False,
        }

    # `binary_linear` or `knill_laflamme`
    if "parity_matrix_a" in base:
        a_m = np.asarray(base["parity_matrix_a"], dtype=int) % 2
        g_m = _gf2_nullspace(a_m).astype(int)
    else:
        g_m = np.asarray(base["generator_matrix_g"], dtype=int) % 2
        a_m = _gf2_nullspace(g_m).astype(int)

    n_c = int(a_m.shape[1])
    is_sq_diag = (a_m.shape[0] == n_c) and np.array_equal(np.diag(a_m) % 2, np.ones(n_c, dtype=int))

    if quadratic_matrix_b is not None:
        if isinstance(quadratic_matrix_b, str) and quadratic_matrix_b.lower() in ("lwtr", "lower"):
            b_m: np.ndarray | None = np.tril(a_m, -1) % 2
        else:
            b_m = np.asarray(quadratic_matrix_b, dtype=int) % 2
    elif eff_enum in ("knill_laflamme_bqp", "knill_laflamme_dqc1"):
        b_m = np.tril(a_m, -1) % 2
    else:
        b_m = None

    if eff_enum == "knill_laflamme_dqc1":
        a_bi = np.vstack([a_m, a_m.T]) % 2
        g_bi = _gf2_nullspace(a_bi).astype(int)
        return {
            "label": base["canonical_name"],
            "code_family": fam,
            "enumerator_type": eff_enum,
            "parity_matrix_a": a_m,
            "effective_parity_matrix": a_bi,
            "generator_matrix_g": g_bi,
            "quadratic_matrix_b": b_m if b_m is not None else np.tril(a_m, -1) % 2,
            "code_length_n": n_c,
            "code_dimension_k": int(g_bi.shape[0]),
            "has_unit_diagonal": is_sq_diag,
        }

    return {
        "label": base["canonical_name"],
        "code_family": fam,
        "enumerator_type": eff_enum,
        "parity_matrix_a": a_m,
        "effective_parity_matrix": a_m,
        "generator_matrix_g": g_m,
        "quadratic_matrix_b": b_m,
        "code_length_n": n_c,
        "code_dimension_k": int(g_m.shape[0]),
        "has_unit_diagonal": is_sq_diag,
    }


@dataclass
class WeightEnumeratorParams:
    """Mathematical problem-defining inputs for *Weight Enumerators* (`weight_enumerators`).

    Follows the Quantum Algorithm Zoo polynomial convention
    $$S_{\\mathcal{C}}(x, y) = \\sum_{c \\in \\mathcal{C}} x^{|c|} y^{n - |c|}, \\qquad
      S(A, B, x, y) = \\sum_{c : A c = 0} (-1)^{c^T B c} x^{|c|} y^{n - |c|},$$
    where $x$ weights ones ($|c|$) and $y$ weights zeros ($n - |c|$).
    """

    code: Any = "hamming_7_4"
    enumerator_type: EnumeratorType | None = None
    parity_matrix_a: Any = None
    generator_matrix_g: Any = None
    quadratic_matrix_b: Any = None
    graph: Any = None
    stabilizers: list[str] | None = None
    x_var: float | complex = 1.0
    y_var: float | complex = 2.0
    evaluation_angle: float | sp.Basic | None = None
    target_weight: int | None = None
    field_q: int = 2
    extension_k: int = 3
    index_n: int = 1
    gauss_character_power: int = 1
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "probe_and_system"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightEnumeratorParams:
        et_raw = data.get("enumerator_type")
        et_val: EnumeratorType | None = None
        if et_raw is not None:
            s_et = str(et_raw).lower().strip()
            aliases: dict[str, EnumeratorType] = {
                "classical": "classical",
                "linear": "classical",
                "hamming": "classical",
                "qwgt": "qwgt",
                "quadratically_signed": "qwgt",
                "knill_laflamme": "knill_laflamme_bqp",
                "knill_laflamme_bqp": "knill_laflamme_bqp",
                "bqp_qwgt": "knill_laflamme_bqp",
                "knill_laflamme_dqc1": "knill_laflamme_dqc1",
                "dqc1_qwgt": "knill_laflamme_dqc1",
                "dual": "dual_macwilliams",
                "dual_macwilliams": "dual_macwilliams",
                "macwilliams": "dual_macwilliams",
                "cyclic": "cyclic_coset",
                "cyclic_coset": "cyclic_coset",
                "irreducible_cyclic": "cyclic_coset",
                "graph": "graph_ising",
                "graph_ising": "graph_ising",
                "eulerian": "graph_ising",
                "shor_laflamme": "shor_laflamme",
                "quantum": "shor_laflamme",
                "qec": "shor_laflamme",
                "shadow": "rains_shadow",
                "rains_shadow": "rains_shadow",
            }
            if s_et not in aliases:
                raise ValueError(f"Unsupported enumerator_type '{et_raw}'. Valid: {sorted(aliases)}")
            et_val = aliases[s_et]

        def _parse_val(v: Any, default_f: float) -> float | complex:
            if v is None:
                return default_f
            if isinstance(v, complex):
                return v if abs(v.imag) > 1e-15 else float(v.real)
            if isinstance(v, (int, float)):
                return float(v)
            cv = complex(str(v).strip())
            return cv if abs(cv.imag) > 1e-15 else float(cv.real)

        # Default (k=4, l=3) when canonical Knill-Laflamme BQP/DQC1 problem is requested without explicit x/y
        has_xy = ("x_var" in data and data["x_var"] is not None) or ("x" in data and data["x"] is not None)
        code_in = data.get("code")
        is_kl_default = (
            not has_xy
            and (
                et_val in ("knill_laflamme_bqp", "knill_laflamme_dqc1")
                or (isinstance(code_in, str) and code_in.lower().startswith("knill_laflamme_"))
            )
        )
        def_x = 4.0 if is_kl_default else 1.0
        def_y = 3.0 if is_kl_default else 2.0

        raw_x = data.get("x_var", data.get("x", def_x))
        raw_y = data.get("y_var", data.get("y", def_y))
        x_p = _parse_val(raw_x, def_x)
        y_p = _parse_val(raw_y, def_y)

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
            if isinstance(ang_parsed, float) and not has_xy:
                x_p = math.sin(0.5 * ang_parsed)
                y_p = math.cos(0.5 * ang_parsed)

        quad_raw = str(data.get("quadrature", "real")).lower().strip()
        if quad_raw not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad_raw}'.")

        has_custom = any(
            data.get(k) is not None
            for k in ("parity_matrix_a", "generator_matrix_g", "graph", "stabilizers")
        )
        c_def = None if has_custom else "hamming_7_4"

        return cls(
            code=data.get("code", c_def),
            enumerator_type=et_val,
            parity_matrix_a=data.get("parity_matrix_a"),
            generator_matrix_g=data.get("generator_matrix_g"),
            quadratic_matrix_b=data.get("quadratic_matrix_b"),
            graph=data.get("graph"),
            stabilizers=data.get("stabilizers"),
            x_var=x_p,
            y_var=y_p,
            evaluation_angle=ang_parsed,
            target_weight=int(data["target_weight"]) if data.get("target_weight") is not None else None,
            field_q=int(data.get("field_q", 2)),
            extension_k=int(data.get("extension_k", 3)),
            index_n=int(data.get("index_n", 1)),
            gauss_character_power=int(data.get("gauss_character_power", 1)),
            quadrature=quad_raw,  # type: ignore[arg-type]
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class WeightEnumeratorHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *Weight Enumerators*."""

    method: WeightEnumeratorSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qae_ancillas: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightEnumeratorHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "knill_laflamme_pauli_network",
            "qwgt_control_free_clifford",
            "qwgt_clifford_interferometer",
            "dqc1_knill_laflamme_trace",
            "macwilliams_dual_interferometer",
            "geraci_van_bussel_cyclic_gauss",
            "graph_cycle_ising_enumerator",
            "qae_weight_enumerator",
            "fourier_weight_spectrum_qpe",
            "parallel_swap_shor_laflamme",
            "transversal_bell_shadow",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Weight Enumerators method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        qae_bits = data.get("qae_ancillas", data.get("qae_precision_bits"))
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            qae_ancillas=int(qae_bits) if qae_bits is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def estimate_weight_enumerator_complexity_profile(
    resolved: dict[str, Any],
    x_var: complex | float = 1.0,
    y_var: complex | float = 2.0,
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Compare classical `#P` state-sum complexity against BQP / DQC1 / Gauss-sum / SWAP-test quantum scaling."""
    eps = max(1e-9, float(error_budget))
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]

    if fam == "irreducible_cyclic":
        q_v = int(resolved["field_q"])
        k_v = int(resolved["extension_k"])
        idx_n = int(resolved["index_n"])
        cos = compute_cyclotomic_cosets(idx_n, q_v)
        return {
            "complexity_regime": "Superpolynomial Exact Evaluation via Cyclotomic Cosets & Quantum Gauss Sums [Zoo #46, #47, #109]",
            "classical_codeword_sum_ops": int(q_v**k_v),
            "cyclotomic_cosets_nc": int(cos["num_cosets"]),
            "geraci_van_bussel_quantum_ops_est": int(max(1, cos["num_cosets"]) * max(4, int(math.ceil(k_v * math.log2(q_v))) ** 2)),
        }

    if fam.startswith("quantum"):
        n_q = int(resolved["num_qubits"])
        k_l = int(resolved["num_logical_qubits"])
        return {
            "complexity_regime": "Quantum Shor-Laflamme & Shadow Weight Enumerators via Parallel SWAP / Bell Test [Shi et al. 2025]",
            "classical_pauli_enumeration_ops": float(4 ** min(n_q, 200)),
            "log2_classical_pauli_ops": 2 * n_q,
            "transversal_bell_qubits": 2 * (n_q + k_l),
            "parallel_swap_qubits": 3 * n_q + 2 * k_l,
            "shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
        }

    n_c = int(resolved["code_length_n"])
    k_c = int(resolved["code_dimension_k"])
    norm_xy = math.sqrt(abs(complex(x_var)) ** 2 + abs(complex(y_var)) ** 2)
    if et == "knill_laflamme_dqc1":
        return {
            "complexity_regime": "One-Clean-Qubit (DQC1) QWGT Sign & Additive Estimation [Knill & Laflamme, Zoo #65, Problem 4]",
            "classical_codeword_ops": float(2 ** min(k_c, 500)),
            "additive_scale": float(norm_xy ** min(n_c, 250)),
            "knill_laflamme_promise_threshold": float(0.5 * (norm_xy ** min(n_c, 250))),
            "dqc1_shots_for_sign": 16,
            "dqc1_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
        }
    if et == "knill_laflamme_bqp":
        return {
            "complexity_regime": "BQP-Complete QWGT Sign & Additive Estimation [Knill & Laflamme, Zoo #65, Problem 3]",
            "classical_codeword_ops": float(2 ** min(k_c, 500)),
            "additive_scale": float(norm_xy ** min(n_c, 250)),
            "knill_laflamme_promise_threshold": float(0.5 * (norm_xy ** min(n_c, 250))),
            "bqp_shots_for_sign": 16,
            "bqp_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
            "qae_coherent_queries_for_eps": int(math.ceil(math.pi / eps)),
        }

    dual_k = n_c - k_c
    return {
        "complexity_regime": "Classical / Quadratically Signed Code Weight Enumerator [Zoo #65, #45]",
        "primal_code_dimension_k": k_c,
        "dual_code_dimension": dual_k,
        "classical_min_primal_dual_ops": float(2 ** min(min(k_c, dual_k), 500)),
        "interferometer_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
        "qae_coherent_queries_for_eps": int(math.ceil(math.pi / eps)),
    }


def analyze_weight_enumerator(
    code: Any = "hamming_7_4",
    *,
    enumerator_type: str | None = None,
    parity_matrix_a: Any = None,
    generator_matrix_g: Any = None,
    quadratic_matrix_b: Any = None,
    graph: Any = None,
    stabilizers: list[str] | None = None,
    x_var: float | complex = 1.0,
    y_var: float | complex = 2.0,
    field_q: int = 2,
    extension_k: int = 3,
    index_n: int = 1,
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Comprehensive algebraic, coding-theoretic, statistical-mechanical, and quantum QEC analyzer
    for *Weight Enumerators* (`weight_enumerators`).

    - Computes exact weight spectra $\\{A_w\\}$, minimum distance $d$, dual spectra $\\{B_w\\}$, and
      verifies the **MacWilliams Identity** $S_{\\mathcal{C}^\\perp}(x, y) = |\\mathcal{C}|^{-1} S_{\\mathcal{C}}(y - x, y + x)$.
    - Evaluates exact **Quadratically Signed Weight Enumerators** $S(A, B, x, y)$, checking
      Knill & Laflamme's $\\mathsf{BQP}$-complete promise $|S(A, \\mathrm{lwtr}(A), k, l)| \\ge \\frac{1}{2}(k^2 + l^2)^{n/2}$ [Zoo #65].
    - Verifies **Geraci / Lidar Graph Cycle-Ising Duality** $Z_{\\mathrm{Ising}}(G; \\beta, J) = 2^{|V|} S_{\\mathcal{C}_{\\mathrm{cycle}}(G)}(\\sinh(-\\beta J), \\cosh(-\\beta J))$ [Zoo #45, #67].
    - Evaluates exact **Irreducible Cyclic Code** weight spectra via $q$-cyclotomic cosets and
      McEliece finite-field Gauss sums $G_{\\mathbb{F}_{q^k}}(\\bar{\\chi}^a, \\psi_1)$ [Geraci & Van Bussel, Zoo #46].
    - Computes **Shor–Laflamme** $A_w(\\mathcal{Q}), B_w(\\mathcal{Q})$ and **Rains Shadow** $S_w(\\mathcal{Q}) \\ge 0$
      quantum weight enumerators, verifying Quantum MacWilliams duality, Rains' Shadow Inequalities,
      quantum minimum distance $d(\\mathcal{Q})$, and $t$-uniformity!
    - Scales analytically to **10,000+ bits / qubits** via Singleton, Hamming, Gilbert–Varshamov,
      and Quantum Singleton bounds without exponential state enumeration!
    """
    from tqg.algorithms.approximation_simulation.weight_enumerators.common import (
        evaluate_classical_weight_enumerator_exact,
        evaluate_irreducible_cyclic_gauss_sums_exact,
        evaluate_quantum_weight_enumerators_exact,
        evaluate_qwgt_enumerator_exact,
        macwilliams_dual_spectrum,
    )

    resolved = resolve_weight_enumerator_specification(
        code,
        enumerator_type=enumerator_type,
        parity_matrix_a=parity_matrix_a,
        generator_matrix_g=generator_matrix_g,
        quadratic_matrix_b=quadratic_matrix_b,
        graph=graph,
        stabilizers=stabilizers,
        field_q=field_q,
        extension_k=extension_k,
        index_n=index_n,
    )
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]
    xc, yc = complex(x_var), complex(y_var)
    comp = estimate_weight_enumerator_complexity_profile(resolved, xc, yc, error_budget=error_budget)

    # 1. Irreducible Cyclic Codes via Cyclotomic Cosets & Gauss Sums [Zoo #46, #47]
    if fam == "irreducible_cyclic":
        cyc = evaluate_irreducible_cyclic_gauss_sums_exact(
            resolved["field_q"],
            resolved["extension_k"],
            resolved["index_n"],
            x_var=xc,
            y_var=yc,
        )
        return {
            "label": resolved["label"],
            "code_family": fam,
            "enumerator_type": et,
            "exact_available": True,
            **cyc,
            "complexity": comp,
        }

    # 2. Quantum Stabilizer / CSS Codes [Shor & Laflamme 1997; Rains 1999; Shi et al. 2025]
    if fam.startswith("quantum"):
        n_q = int(resolved["num_qubits"])
        k_l = int(resolved["num_logical_qubits"])
        num_stabs = n_q - k_l
        if num_stabs > 18:
            # High-rate qLDPC / large surface code (e.g. [[72, 12, 6]] Bivariate Bicycle -> 2^60 stabilizers):
            # return exact analytical bounds & stabilizer weight profile in O(m * n)!
            qec_c: QECStabilizerCode | None = resolved.get("qec_code")
            row_weights_x = [int(np.sum(r)) for r in qec_c.hx] if qec_c is not None else []
            row_weights_z = [int(np.sum(r)) for r in qec_c.hz] if qec_c is not None else []
            q_singleton_bound = (n_q - k_l) // 2 + 1
            return {
                "label": resolved["label"],
                "code_family": fam,
                "enumerator_type": et,
                "num_qubits": n_q,
                "num_logical_qubits": k_l,
                "encoding_rate": float(k_l / max(1, n_q)),
                "exact_available": False,
                "distance_hint": resolved.get("distance_hint"),
                "quantum_singleton_upper_bound": q_singleton_bound,
                "max_x_check_weight": max(row_weights_x, default=0),
                "max_z_check_weight": max(row_weights_z, default=0),
                "complexity": comp,
            }

        q_info = evaluate_quantum_weight_enumerators_exact(resolved, x_var=xc, y_var=yc)
        return {
            "label": resolved["label"],
            "code_family": fam,
            "enumerator_type": et,
            "exact_available": True,
            **q_info,
            "complexity": comp,
        }

    # 3. Classical Binary Linear / QWGT / Knill-Laflamme / Graph Cycle-Ising Codes
    n_c = int(resolved["code_length_n"])
    k_c = int(resolved["code_dimension_k"])
    dual_k = n_c - k_c
    b_mat = resolved.get("quadratic_matrix_b")

    if n_c > 128 or min(k_c, dual_k) > 18 or (b_mat is not None and k_c > 18):
        singleton_ub = n_c - k_c + 1
        return {
            "label": resolved["label"],
            "code_family": fam,
            "enumerator_type": et,
            "code_length_n": n_c,
            "code_dimension_k": k_c,
            "dual_dimension": dual_k,
            "macwilliams_dual_compression_bits": max(0, k_c - dual_k),
            "code_rate": float(k_c / max(1, n_c)),
            "exact_available": False,
            "singleton_distance_upper_bound": singleton_ub,
            "complexity": comp,
        }

    # Exact classical spectrum (using dual + MacWilliams automatically if k_c > n_c / 2 and k_c > 14!)
    g_mat = resolved["generator_matrix_g"]
    a_eff = resolved["effective_parity_matrix"]
    if b_mat is None and k_c > dual_k and k_c > 12:
        rref_a, piv_a = _gf2_rref(a_eff)
        dual_spec = evaluate_classical_weight_enumerator_exact(
            rref_a[: len(piv_a)].astype(int), n_c, x_var=xc, y_var=yc
        )["weight_spectrum"]
        primal_spec = macwilliams_dual_spectrum(dual_spec, dual_k)
        s_val = sum(
            primal_spec[w] * (xc**w) * (yc ** (n_c - w))
            for w in range(n_c + 1)
            if primal_spec[w] != 0
        )
        min_d = next((w for w in range(1, n_c + 1) if primal_spec[w] > 0), 0)
        cl_info: dict[str, Any] = {
            "code_length_n": n_c,
            "code_dimension_k": k_c,
            "num_codewords": 1 << k_c,
            "minimum_distance": min_d,
            "weight_spectrum": primal_spec,
            "dual_weight_spectrum": dual_spec,
            "enumerator_real": float(complex(s_val).real),
            "enumerator_imag": float(complex(s_val).imag),
            "enumerator_abs": float(abs(s_val)),
        }
    else:
        cl_info = evaluate_classical_weight_enumerator_exact(g_mat, n_c, x_var=xc, y_var=yc)
        dual_spec = macwilliams_dual_spectrum(cl_info["weight_spectrum"], k_c)
        cl_info["dual_weight_spectrum"] = dual_spec

    # Verify classical MacWilliams identity S_{C^\perp}(x, y) == (1 / |C|) * S_C(y - x, y + x)!
    s_dual_direct = sum(dual_spec[w] * (xc**w) * (yc ** (n_c - w)) for w in range(n_c + 1))
    s_primal_shifted = sum(
        cl_info["weight_spectrum"][w] * ((yc - xc) ** w) * ((yc + xc) ** (n_c - w))
        for w in range(n_c + 1)
    ) / (2.0**k_c)
    macwilliams_ok = bool(abs(s_dual_direct - s_primal_shifted) <= 1e-8 * max(1.0, abs(s_dual_direct)))

    out_d: dict[str, Any] = {
        "label": resolved["label"],
        "code_family": fam,
        "enumerator_type": et,
        "exact_available": True,
        **cl_info,
        "dual_enumerator_real": float(complex(s_dual_direct).real),
        "dual_enumerator_imag": float(complex(s_dual_direct).imag),
        "is_self_dual": bool(k_c * 2 == n_c and cl_info["weight_spectrum"] == dual_spec),
        "macwilliams_identity_verified": macwilliams_ok,
    }

    if b_mat is not None:
        qwgt_info = evaluate_qwgt_enumerator_exact(
            a_eff, b_mat, x_var=xc, y_var=yc, generator_matrix_g=g_mat
        )
        out_d["qwgt"] = qwgt_info
        out_d["enumerator_real"] = qwgt_info["qwgt_real"]
        out_d["enumerator_imag"] = qwgt_info["qwgt_imag"]
        out_d["enumerator_abs"] = qwgt_info["qwgt_abs"]
        out_d["qwgt_sign"] = qwgt_info["qwgt_sign"]
        out_d["satisfies_knill_laflamme_promise"] = qwgt_info["satisfies_knill_laflamme_promise"]

    if et == "dual_macwilliams":
        out_d["enumerator_real"] = float(complex(s_dual_direct).real)
        out_d["enumerator_imag"] = float(complex(s_dual_direct).imag)
        out_d["enumerator_abs"] = float(abs(s_dual_direct))

    if fam == "graph_ising" and "edges" in resolved and resolved["num_vertices"] <= 12:
        from tqg.algorithms.approximation_simulation.partition_functions.common import (
            evaluate_classical_ising_partition_exact,
        )

        n_v = int(resolved["num_vertices"])
        ed_g = [(u, v, -1.0) for u, v in resolved["edges"]]
        beta_test = 0.45
        z_ising = evaluate_classical_ising_partition_exact(n_v, ed_g, {}, 0.0, beta=beta_test)[
            "partition_function_real"
        ]
        sh, ch = math.sinh(beta_test), math.cosh(beta_test)
        z_from_cycle_we = (2.0**n_v) * sum(
            cl_info["weight_spectrum"][w] * (sh**w) * (ch ** (n_c - w))
            for w in range(n_c + 1)
        )
        out_d["geraci_cycle_ising_duality_verified"] = bool(
            abs(z_ising - z_from_cycle_we) <= 1e-9 * max(1.0, abs(z_ising))
        )

    out_d["complexity"] = comp
    return out_d
