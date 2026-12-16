"""Core topological, Temperley–Lieb, Iwahori–Hecke, Tutte/Potts, Quantum-Double, and
Khovanov Hodge Laplacian representations for *Knot Invariants* (`knot_invariants`).
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import numpy as np

from tqg.algorithms.approximation_simulation.knot_invariants.spec import (
    KnotInvariantsHyperparams,
    KnotInvariantsParams,
    resolve_knot_or_braid,
    resolve_planar_graph,
)
from tqg.core.operators import PauliHamiltonian


# ---------------------------------------------------------------------------
# 1. Link Topology: Component Count & Oriented Writhe (Trace & Plat Closures)
# ---------------------------------------------------------------------------


def analyze_link_topology(
    braid_word: list[int],
    num_strands: int,
    closure: str = "trace",
) -> tuple[int, int]:
    """Compute `(num_components, oriented_writhe)` of the trace or plat closure of `braid_word`."""
    n = int(num_strands)
    if closure == "trace":
        inv_perm = list(range(n))
        for g in braid_word:
            i = abs(g) - 1
            inv_perm[i], inv_perm[i + 1] = inv_perm[i + 1], inv_perm[i]
        visited = [False] * n
        comps = 0
        for s in range(n):
            if not visited[s]:
                comps += 1
                curr = s
                while not visited[curr]:
                    visited[curr] = True
                    curr = inv_perm[curr]
        writhe = sum(1 if g > 0 else -1 for g in braid_word)
        return comps, writhe

    if n % 2 != 0:
        raise ValueError(f"Plat closure requires even num_strands, got {n}.")
    inv_perm = list(range(n))
    crossings: list[tuple[int, int, int]] = []
    for g in braid_word:
        i = abs(g) - 1
        eps = 1 if g > 0 else -1
        s_left, s_right = inv_perm[i], inv_perm[i + 1]
        crossings.append((s_left, s_right, eps))
        inv_perm[i], inv_perm[i + 1] = s_right, s_left

    bottom_to_top = [0] * n
    for top_p, bot_s in enumerate(inv_perm):
        bottom_to_top[bot_s] = top_p
    top_to_bottom = inv_perm

    visited = [False] * n
    dir_bot = [0] * n
    comps = 0
    for start_s in range(n):
        if visited[start_s]:
            continue
        comps += 1
        curr = start_s
        while not visited[curr]:
            visited[curr] = True
            dir_bot[curr] = +1
            top_p = bottom_to_top[curr]
            b2 = top_to_bottom[top_p ^ 1]
            visited[b2] = True
            dir_bot[b2] = -1
            curr = b2 ^ 1

    writhe = sum(eps * dir_bot[s_l] * dir_bot[s_r] for s_l, s_r, eps in crossings)
    return comps, writhe


# ---------------------------------------------------------------------------
# 2. AJL Temperley–Lieb Path Model & Local Step-Qubit Representations
# ---------------------------------------------------------------------------


def ajl_root_constants(level_k: int, theta_override: float | None = None) -> tuple[complex, complex, float, dict[int, float]]:
    """Return `(t, A, d, lambda_dict)` for $t = e^{i\\theta}$ ($\\theta = 2\\pi / k$ by default)."""
    if theta_override is not None:
        theta = float(theta_override)
        half_ang = 0.5 * theta  # corresponds to pi / k
        t = cmath.exp(1j * theta)
        A = 1j * cmath.exp(-0.25j * theta)
        d = 2.0 * math.cos(half_ang)
        lam = {v: math.sin(v * half_ang) for v in range(max(level_k, 8) + 2)}
        return t, A, d, lam

    k = int(level_k)
    t = cmath.exp(2j * math.pi / k)
    A = 1j * cmath.exp(-1j * math.pi / (2 * k))
    d = 2.0 * math.cos(math.pi / k)
    lam = {v: math.sin(math.pi * v / k) if 1 <= v <= k - 1 else 0.0 for v in range(k + 2)}
    return t, A, d, lam


def enumerate_ajl_paths(
    num_strands: int,
    level_k: int,
    *,
    closure: str = "trace",
) -> list[tuple[int, ...]]:
    """Enumerate valid Bratteli paths $(p_0=1, p_1, \\dots, p_n)$ on $G_k$ ($1 \\le p_s \\le k-1$)."""
    paths: list[list[int]] = [[1]]
    for _ in range(num_strands):
        nxt: list[list[int]] = []
        for p in paths:
            v = p[-1]
            for dv in (-1, 1):
                nv = v + dv
                if 1 <= nv <= level_k - 1:
                    nxt.append(p + [nv])
        paths = nxt
    if closure == "plat":
        paths = [p for p in paths if p[-1] == 1]
    return [tuple(p) for p in paths]


def build_compact_ajl_generators(
    paths: list[tuple[int, ...]],
    num_strands: int,
    level_k: int,
) -> dict[int, np.ndarray]:
    """Construct compact unitary braid generators $R_i = A I + A^{-1} E_i$ on `paths` (padded to $2^m$)."""
    _, A, _, lam = ajl_root_constants(level_k)
    dim_p = len(paths)
    m_qubits = max(1, int(math.ceil(math.log2(max(2, dim_p)))))
    full_dim = 1 << m_qubits
    idx_map = {p: idx for idx, p in enumerate(paths)}

    gens: dict[int, np.ndarray] = {}
    for i in range(1, num_strands):
        R = np.eye(full_dim, dtype=complex)
        for idx in range(dim_p):
            R[idx, idx] = A
        for idx, p in enumerate(paths):
            a, b_v, c_v = p[i - 1], p[i], p[i + 1]
            if a != c_v:
                continue
            for b2 in (a - 1, a + 1):
                if 1 <= b2 <= level_k - 1:
                    p2 = p[:i] + (b2,) + p[i + 1 :]
                    jdx = idx_map.get(p2)
                    if jdx is not None:
                        R[jdx, idx] += (1.0 / A) * math.sqrt(lam[b_v] * lam[b2]) / lam[a]
        gens[i] = R
    return gens


def step_bits_to_path(bits: tuple[int, ...]) -> tuple[int, ...]:
    """Decode $n-1$ binary step qubits (`0` $\\mapsto +1$, `1` $\\mapsto -1$) starting from $(p_0=1, p_1=2)$."""
    p = [1, 2]
    for b in bits:
        p.append(p[-1] + (1 if b == 0 else -1))
    return tuple(p)


def is_valid_ajl_path(path: tuple[int, ...], level_k: int) -> bool:
    return all(1 <= v <= level_k - 1 for v in path)


def build_step_local_generator_matrix(
    i_gen: int,
    num_strands: int,
    level_k: int,
    theta_override: float | None = None,
) -> tuple[tuple[int, ...], np.ndarray]:
    """Build the minimal-locality unitary matrix for Artin generator $\\sigma_{i_{\\text{gen}}}$
    on the $(n-1)$-qubit step register $q_0, \\dots, q_{n-2}$!

    - $i_{\\text{gen}} = 1$: acts on **1 qubit** `(0,)`!
    - $i_{\\text{gen}} = 2$: acts on **2 qubits** `(0, 1)`!
    - $i_{\\text{gen}} \\ge 3$: acts on **`i_gen` qubits** `(0, ..., i_gen - 1)` (only prefix height + 2 active step bits)!
    """
    _, A, _, lam = ajl_root_constants(level_k, theta_override=theta_override)
    if i_gen == 1:
        # Step qubit 0: bit 0 -> p=(1,2,3) [eig = A], bit 1 -> p=(1,2,1) [cup_1, eig = -A^-3]
        eig0 = A
        eig1 = -1.0 / (A**3)
        return (0,), np.array([[eig0, 0.0], [0.0, eig1]], dtype=complex)

    loc_wires = tuple(range(i_gen))
    m_loc = len(loc_wires)
    dim_loc = 1 << m_loc
    R_loc = A * np.eye(dim_loc, dtype=complex)

    for z in range(dim_loc):
        bits = tuple((z >> (m_loc - 1 - b)) & 1 for b in range(m_loc))
        p = step_bits_to_path(bits)
        if theta_override is None and not is_valid_ajl_path(p, level_k):
            continue
        if theta_override is not None and any(v <= 0 for v in p):
            continue
        a, b_v, c_v = p[i_gen - 1], p[i_gen], p[i_gen + 1]
        if a != c_v:
            continue
        for b2 in (a - 1, a + 1):
            valid_b2 = (1 <= b2 <= level_k - 1) if theta_override is None else (b2 >= 1 and lam.get(b2, 0.0) > 0)
            if valid_b2 and abs(lam[a]) > 1e-14:
                b_list = list(bits)
                if b2 == a + 1:
                    b_list[i_gen - 2], b_list[i_gen - 1] = 0, 1
                else:
                    b_list[i_gen - 2], b_list[i_gen - 1] = 1, 0
                z2 = 0
                for bit in b_list:
                    z2 = (z2 << 1) | bit
                R_loc[z2, z] += (1.0 / A) * math.sqrt(max(0.0, lam[b_v] * lam[b2])) / lam[a]
    return loc_wires, R_loc


def evaluate_ajl_jones_exact(
    braid_word: list[int],
    num_strands: int,
    level_k: int,
    *,
    closure: str = "trace",
    theta_override: float | None = None,
) -> tuple[complex, complex]:
    """Return exact `(jones_value, normalized_kauffman_bracket)` via the AJL representation."""
    _, A, d, lam = ajl_root_constants(level_k, theta_override=theta_override)
    _, writhe = analyze_link_topology(braid_word, num_strands, closure=closure)

    if theta_override is not None:
        # Evaluate via step-qubit representation for continuous theta
        m_sys = max(1, num_strands - 1)
        dim = 1 << m_sys
        U = np.eye(dim, dtype=complex)
        for g in braid_word:
            i_g = abs(g)
            loc_w, r_loc = build_step_local_generator_matrix(i_g, num_strands, level_k, theta_override=theta_override)
            if g < 0:
                r_loc = r_loc.conj().T
            rem = m_sys - len(loc_w)
            full_r = np.kron(r_loc, np.eye(1 << rem, dtype=complex)) if rem > 0 else r_loc
            U = full_r @ U
        if closure == "plat":
            plat_bits = tuple(1 if s % 2 == 0 else 0 for s in range(m_sys))
            p_idx = 0
            for bit in plat_bits:
                p_idx = (p_idx << 1) | bit
            amp = U[p_idx, p_idx]
            bracket = (d ** (num_strands // 2 - 1)) * amp
        else:
            weights = np.zeros(dim, dtype=float)
            for z in range(dim):
                bits = tuple((z >> (m_sys - 1 - b)) & 1 for b in range(m_sys))
                p = step_bits_to_path(bits)
                if all(v >= 1 for v in p):
                    weights[z] = lam[p[-1]] / lam[1]
            markov_tr = np.sum(weights * np.diag(U)) / (d**num_strands)
            bracket = (d ** (num_strands - 1)) * markov_tr
        jones = ((-A**3) ** (-writhe)) * bracket
        return complex(jones), complex(bracket)

    paths = enumerate_ajl_paths(num_strands, level_k, closure=closure)
    gens = build_compact_ajl_generators(paths, num_strands, level_k)
    full_dim = next(iter(gens.values())).shape[0] if gens else 2
    U = np.eye(full_dim, dtype=complex)
    for g in braid_word:
        r_mat = gens[abs(g)]
        U = (r_mat if g > 0 else r_mat.conj().T) @ U

    if closure == "plat":
        plat_path = tuple(1 if s % 2 == 0 else 2 for s in range(num_strands + 1))
        p_idx = paths.index(plat_path)
        amp = U[p_idx, p_idx]
        bracket = (d ** (num_strands // 2 - 1)) * amp
    else:
        weights = np.array([lam[p[-1]] / lam[1] for p in paths], dtype=float)
        markov_tr = np.sum(weights * np.diag(U)[: len(paths)]) / (d**num_strands)
        bracket = (d ** (num_strands - 1)) * markov_tr

    jones = ((-A**3) ** (-writhe)) * bracket
    return complex(jones), complex(bracket)


# ---------------------------------------------------------------------------
# 3. Wocjan–Yard [Zoo #93] Unitary Iwahori–Hecke SU(N)_k HOMFLY-PT Model
# ---------------------------------------------------------------------------


def _q_int(m: int, theta_q: float) -> float:
    return math.sin(m * theta_q) / math.sin(theta_q)


def _schur_q_dim(lam_part: tuple[int, ...], rank_n: int, theta_q: float) -> float:
    padded = list(lam_part) + [0] * (rank_n - len(lam_part))
    prod = 1.0
    for i in range(rank_n):
        for j in range(i + 1, rank_n):
            prod *= _q_int(padded[i] - padded[j] + (j - i), theta_q) / _q_int(j - i, theta_q)
    return prod


def build_wocjan_yard_hecke_model(
    num_strands: int,
    rank_n: int = 3,
    level_k: int = 4,
) -> tuple[list[tuple[tuple[int, ...], ...]], dict[int, np.ndarray], np.ndarray, complex, float]:
    """Build Wocjan–Yard [93] unitary Young-diagram path space, Hecke generators $G_i$,
    Schur Markov weights, $q = e^{i\\pi/(N+k)}$, and $[N]_q$.
    """
    level_L = int(rank_n + level_k)
    theta_q = math.pi / level_L
    q = cmath.exp(1j * theta_q)

    def _add_boxes(lam_p: tuple[int, ...]) -> list[tuple[int, ...]]:
        res: list[tuple[int, ...]] = []
        for r in range(rank_n):
            if r == 0 or lam_p[r] < lam_p[r - 1]:
                cand = list(lam_p)
                cand[r] += 1
                if cand[0] - cand[-1] <= level_k:
                    res.append(tuple(cand))
        return res

    paths_l: list[list[tuple[int, ...]]] = [[tuple([0] * rank_n)]]
    for _ in range(num_strands):
        nxt = [p + [nl] for p in paths_l for nl in _add_boxes(p[-1])]
        paths_l = nxt
    paths = [tuple(p) for p in paths_l]
    dim_p = len(paths)
    m_q = max(1, int(math.ceil(math.log2(max(2, dim_p)))))
    full_dim = 1 << m_q
    idx_map = {p: idx for idx, p in enumerate(paths)}

    gens: dict[int, np.ndarray] = {}
    for i in range(1, num_strands):
        G = np.eye(full_dim, dtype=complex)
        visited: set[int] = set()
        for idx, p in enumerate(paths):
            if idx in visited:
                continue
            lam_prev, lam_mid, lam_next = p[i - 1], p[i], p[i + 1]
            r1 = next(r for r in range(rank_n) if lam_mid[r] > lam_prev[r])
            c1 = (lam_mid[r1] - 1) - r1
            r2 = next(r for r in range(rank_n) if lam_next[r] > lam_mid[r])
            c2 = (lam_next[r2] - 1) - r2
            d_ax = c2 - c1
            cand_mid = list(lam_prev)
            cand_mid[r2] += 1
            p_alt = p[:i] + (tuple(cand_mid),) + p[i + 1 :]
            if r1 == r2:
                G[idx, idx] = q
                visited.add(idx)
            elif d_ax == -1 and p_alt not in idx_map:
                G[idx, idx] = -1.0 / q
                visited.add(idx)
            elif p_alt not in idx_map:
                dq = _q_int(abs(d_ax), theta_q)
                G[idx, idx] = (q ** abs(d_ax) if d_ax > 0 else -(q ** (-abs(d_ax)))) / dq
                visited.add(idx)
            else:
                jdx = idx_map[p_alt]
                i_pos, i_neg, d_pos = (idx, jdx, d_ax) if d_ax > 0 else (jdx, idx, -d_ax)
                dq = _q_int(d_pos, theta_q)
                off = math.sqrt(max(0.0, 1.0 - 1.0 / (dq * dq)))
                G[i_pos, i_pos] = (q**d_pos) / dq
                G[i_neg, i_neg] = -(q ** (-d_pos)) / dq
                G[i_pos, i_neg] = off
                G[i_neg, i_pos] = off
                visited.add(i_pos)
                visited.add(i_neg)
        gens[i] = G

    weights = np.array([_schur_q_dim(p[-1], rank_n, theta_q) for p in paths], dtype=float)
    d_n = _q_int(rank_n, theta_q)
    return paths, gens, weights, q, d_n


def evaluate_wocjan_yard_homfly_exact(
    braid_word: list[int],
    num_strands: int,
    *,
    rank_n: int = 3,
    level_k: int = 4,
) -> complex:
    paths, gens, weights, q, d_n = build_wocjan_yard_hecke_model(num_strands, rank_n=rank_n, level_k=level_k)
    full_dim = next(iter(gens.values())).shape[0] if gens else 2
    U = np.eye(full_dim, dtype=complex)
    for g in braid_word:
        gm = gens[abs(g)]
        U = (gm if g > 0 else gm.conj().T) @ U
    writhe = sum(1 if g > 0 else -1 for g in braid_word)
    homfly = (q ** (-rank_n * writhe)) * (np.sum(weights * np.diag(U)[: len(paths)]) / d_n)
    return complex(homfly)


# ---------------------------------------------------------------------------
# 4. Planar Graph Tutte / Potts [Zoo #3] & Finite-Group Quantum Double [Zoo #174]
# ---------------------------------------------------------------------------


def evaluate_planar_potts_exact(
    num_vertices: int,
    edges: list[tuple[int, int]],
    potts_q: float = 2.0,
    potts_angle: float = 0.7,
) -> complex:
    """Exact Fortuin–Kasteleyn $Q$-state Potts / Tutte partition function $Z_{\\text{Potts}}(G; Q, e^{i\\phi}-1)$."""
    v = cmath.exp(1j * float(potts_angle)) - 1.0
    m = len(edges)
    total = 0.0j
    for mask in range(1 << m):
        parent = list(range(num_vertices))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        comps = num_vertices
        used = 0
        for e_i, (u, w) in enumerate(edges):
            if (mask >> e_i) & 1:
                used += 1
                ru, rw = _find(u), _find(w)
                if ru != rw:
                    parent[rw] = ru
                    comps -= 1
        total += (potts_q**comps) * (v**used)
    return complex(total)


def build_quantum_double_r_matrix(group_name: str, cocycle_twist: float = 0.0) -> tuple[int, int, np.ndarray]:
    """Construct the 2-strand unitary braiding $R$-matrix on $(\\mathbb{C}^{2^b})^{\\otimes 2}$ for
    Drinfeld quantum double $D(G)$ link invariants [Krovi & Russell, Zoo #174].

    Returns `(group_order, qubits_per_strand, R_2strand_unitary)`.
    For $G = S_3$, implements Wirtinger conjugation $(a, b) \\mapsto (a b a^{-1}, a)$ with optional
    abelianization sign-character phase $e^{i \\omega \\,\\mathrm{sgn}(a)\\mathrm{sgn}(b)}$, counting
    Fox 3-coloring / $S_3$ fundamental-group representations!
    For cyclic $G = \\mathbb{Z}_m$, implements twisted $D(\\mathbb{Z}_m)$ anyonic Gauss-sum braiding
    $(a, b) \\mapsto e^{i (2\\pi / m + \\omega) a b} |b, a\\rangle$!
    """
    g_key = group_name.lower().strip()
    if g_key in ("z2", "z3", "z4"):
        m_ord = int(g_key[1:])
        b_q = 1 if m_ord == 2 else 2
        d_reg = 1 << b_q
        R = np.eye(d_reg * d_reg, dtype=complex)
        # Clear valid G x G block and populate twisted cyclic swap
        for a in range(m_ord):
            for b in range(m_ord):
                R[a * d_reg + b, a * d_reg + b] = 0.0
        ang_base = (2.0 * math.pi / m_ord) + float(cocycle_twist)
        for a in range(m_ord):
            for b in range(m_ord):
                src = a * d_reg + b
                dst = b * d_reg + a
                R[dst, src] = cmath.exp(1j * ang_base * a * b)
        return m_ord, b_q, R

    # Non-abelian S_3 (6 permutations of (0, 1, 2), encoded in b_q = 3 qubits per strand, d_reg = 8)
    elems = [
        (0, 1, 2),
        (1, 2, 0),
        (2, 0, 1),
        (1, 0, 2),
        (0, 2, 1),
        (2, 1, 0),
    ]
    sgn = [1, 1, 1, -1, -1, -1]
    elem_idx = {perm: i for i, perm in enumerate(elems)}

    def _mul(p: tuple[int, int, int], q: tuple[int, int, int]) -> tuple[int, int, int]:
        return (p[q[0]], p[q[1]], p[q[2]])

    def _inv(p: tuple[int, int, int]) -> tuple[int, int, int]:
        out = [0, 0, 0]
        for idx, v in enumerate(p):
            out[v] = idx
        return (out[0], out[1], out[2])

    b_q = 3
    d_reg = 8
    R = np.eye(d_reg * d_reg, dtype=complex)
    for a in range(6):
        for b in range(6):
            R[a * d_reg + b, a * d_reg + b] = 0.0
    for a in range(6):
        for b in range(6):
            pa, pb = elems[a], elems[b]
            conj = _mul(_mul(pa, pb), _inv(pa))
            c_idx = elem_idx[conj]
            src = a * d_reg + b
            dst = c_idx * d_reg + a
            phase = cmath.exp(1j * float(cocycle_twist) * sgn[a] * sgn[b])
            R[dst, src] = phase
    return 6, b_q, R


def evaluate_quantum_double_exact(
    braid_word: list[int],
    num_strands: int,
    group_name: str = "s3",
    cocycle_twist: float = 0.0,
) -> tuple[complex, complex]:
    """Return `(normalized_trace, unnormalized_homomorphism_sum)` for $D(G)$ on `braid_word`."""
    g_ord, b_q, r2 = build_quantum_double_r_matrix(group_name, cocycle_twist=cocycle_twist)
    d_reg = 1 << b_q
    tot_q = num_strands * b_q
    dim = 1 << tot_q
    # Restrict trace strictly to valid G^n basis states!
    valid_indices: list[int] = []
    for z in range(dim):
        ok = True
        tmp = z
        for _ in range(num_strands):
            if (tmp & (d_reg - 1)) >= g_ord:
                ok = False
                break
            tmp >>= b_q
        if ok:
            valid_indices.append(z)

    U = np.eye(dim, dtype=complex)
    for g in braid_word:
        i_s = abs(g) - 1
        r_use = r2 if g > 0 else r2.conj().T
        left_d = 1 << (i_s * b_q)
        right_d = 1 << ((num_strands - 2 - i_s) * b_q)
        op = np.kron(np.kron(np.eye(left_d, dtype=complex), r_use), np.eye(right_d, dtype=complex))
        U = op @ U

    raw_sum = sum(U[idx, idx] for idx in valid_indices)
    norm_tr = raw_sum / (g_ord**num_strands)
    return complex(norm_tr), complex(raw_sum)


# ---------------------------------------------------------------------------
# 5. Khovanov Homology Cube-of-Resolutions & Hodge Laplacian [Zoo #510, #511]
# ---------------------------------------------------------------------------


def _resolve_trace_smoothing_cycles(braid_word: list[int], num_strands: int, bitmask: int) -> list[list[tuple[int, int]]]:
    C = len(braid_word)
    if C == 0:
        return [[(0, s)] for s in range(num_strands)]

    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def _find(x: tuple[int, int]) -> tuple[int, int]:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for c, g in enumerate(braid_word):
        i = abs(g) - 1
        bit = (bitmask >> c) & 1
        nxt_c = (c + 1) % C
        for s in range(num_strands):
            if s != i and s != i + 1:
                _union((c, s), (nxt_c, s))
        is_cup_cap = (bit == 1) if g > 0 else (bit == 0)
        if not is_cup_cap:
            _union((c, i), (nxt_c, i))
            _union((c, i + 1), (nxt_c, i + 1))
        else:
            _union((c, i), (c, i + 1))
            _union((nxt_c, i), (nxt_c, i + 1))

    comps: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c in range(C):
        for s in range(num_strands):
            r = _find((c, s))
            comps.setdefault(r, []).append((c, s))
    return sorted(comps.values(), key=lambda pts: min(pts))


def build_khovanov_hodge_laplacian(
    braid_word: list[int],
    num_strands: int,
    homological_degree: int = 0,
    quantum_grading: int = 1,
) -> tuple[np.ndarray, int, int, float]:
    """Construct the Hermitian Khovanov Hodge Laplacian $\\Delta_{i,j} = d_{i-1} d_{i-1}^\\dagger + d_i^\\dagger d_i$
    on bigraded cochain space $C^{i,j}(L)$ [Cade & Crichigno #510; Schmidhuber et al. #511].

    Returns `(laplacian_matrix, chain_dim, exact_betti_number, spectral_gap)`.
    """
    C = len(braid_word)
    n_pos = sum(1 for g in braid_word if g > 0)
    n_neg = C - n_pos

    cycles_of: dict[int, list[list[tuple[int, int]]]] = {}
    pt_to_cyc: dict[int, dict[tuple[int, int], int]] = {}
    basis_by_ij: dict[tuple[int, int], list[tuple[int, tuple[int, ...]]]] = {}

    for v in range(1 << C):
        i_deg = v.bit_count() - n_neg
        if i_deg not in (homological_degree - 1, homological_degree, homological_degree + 1):
            continue
        cycs = _resolve_trace_smoothing_cycles(braid_word, num_strands, v)
        cycles_of[v] = cycs
        p2c: dict[tuple[int, int], int] = {}
        for c_idx, pts in enumerate(cycs):
            for pt in pts:
                p2c[pt] = c_idx
        pt_to_cyc[v] = p2c
        k_c = len(cycs)
        for s_mask in range(1 << k_c):
            signs = tuple(1 if ((s_mask >> idx) & 1) == 0 else -1 for idx in range(k_c))
            j_deg = sum(signs) + i_deg + n_pos - n_neg
            if j_deg == quantum_grading:
                basis_by_ij.setdefault((i_deg, j_deg), []).append((v, signs))

    def _diff(i_src: int) -> np.ndarray:
        src = basis_by_ij.get((i_src, quantum_grading), [])
        dst = basis_by_ij.get((i_src + 1, quantum_grading), [])
        if not src or not dst:
            return np.zeros((len(dst), len(src)), dtype=float)
        dst_idx = {st: idx for idx, st in enumerate(dst)}
        D = np.zeros((len(dst), len(src)), dtype=float)
        for col, (v, signs) in enumerate(src):
            for m in range(C):
                if (v >> m) & 1:
                    continue
                v2 = v | (1 << m)
                if v2 not in cycles_of:
                    continue
                koszul = -1.0 if (v & ((1 << m) - 1)).bit_count() % 2 == 1 else 1.0
                c_src, c_dst = cycles_of[v], cycles_of[v2]
                p2c_s, p2c_d = pt_to_cyc[v], pt_to_cyc[v2]
                i_st = abs(braid_word[m]) - 1
                nxt_m = (m + 1) % max(1, C)
                act_pts = [(m, i_st), (m, i_st + 1), (nxt_m, i_st), (nxt_m, i_st + 1)] if C > 0 else []
                s_act = sorted({p2c_s[pt] for pt in act_pts})
                d_act = sorted({p2c_d[pt] for pt in act_pts})
                passive = {si: p2c_d[pts[0]] for si, pts in enumerate(c_src) if si not in s_act}

                if len(s_act) == 2 and len(d_act) == 1:
                    s1, s2 = signs[s_act[0]], signs[s_act[1]]
                    if s1 == -1 and s2 == -1:
                        continue
                    s_out = 1 if (s1 == 1 and s2 == 1) else -1
                    ns = [0] * len(c_dst)
                    for ps, pd in passive.items():
                        ns[pd] = signs[ps]
                    ns[d_act[0]] = s_out
                    r = dst_idx.get((v2, tuple(ns)))
                    if r is not None:
                        D[r, col] += koszul
                elif len(s_act) == 1 and len(d_act) == 2:
                    s0 = signs[s_act[0]]
                    branches = [(1, -1), (-1, 1)] if s0 == 1 else [(-1, -1)]
                    for sb1, sb2 in branches:
                        ns = [0] * len(c_dst)
                        for ps, pd in passive.items():
                            ns[pd] = signs[ps]
                        ns[d_act[0]], ns[d_act[1]] = sb1, sb2
                        r = dst_idx.get((v2, tuple(ns)))
                        if r is not None:
                            D[r, col] += koszul
        return D

    states_ij = basis_by_ij.get((homological_degree, quantum_grading), [])
    dim_c = len(states_ij)
    if dim_c == 0:
        return np.array([[2.0]], dtype=float), 0, 0, 2.0

    d_in = _diff(homological_degree - 1)
    d_out = _diff(homological_degree)
    lap = (d_in @ d_in.T) + (d_out.T @ d_out)
    evals = np.linalg.eigvalsh(lap)
    betti = int(np.sum(evals < 1e-8))
    nonzero = evals[evals >= 1e-8]
    gap = float(np.min(nonzero)) if len(nonzero) > 0 else 2.0
    return lap, dim_c, betti, gap


def build_khovanov_hodge_hamiltonian(
    braid_word: list[int],
    num_strands: int,
    homological_degree: int = 0,
    quantum_grading: int = 1,
) -> tuple[PauliHamiltonian, dict[str, Any]]:
    """Embed $\\Delta_{i,j}$ into a qubit `PauliHamiltonian` $H_{\\text{Hodge}} \\succeq 0$, padding any
    auxiliary basis states ($\\dim C^{i,j} \\dots 2^m - 1$) with positive penalty $+\\lambda_{\\text{pad}}$
    so $\\dim \\ker H_{\\text{Hodge}} \\equiv \\beta_{i,j}(L)$ identically!
    """
    lap, dim_c, betti, gap = build_khovanov_hodge_laplacian(
        braid_word, num_strands, homological_degree=homological_degree, quantum_grading=quantum_grading
    )
    m_q = max(1, int(math.ceil(math.log2(max(2, dim_c)))))
    full_dim = 1 << m_q
    pad_penalty = max(2.0, float(np.max(np.linalg.eigvalsh(lap))) if dim_c > 0 else 2.0)
    full_mat = pad_penalty * np.eye(full_dim, dtype=complex)
    if dim_c > 0:
        full_mat[:dim_c, :dim_c] = lap.astype(complex)
    ham = PauliHamiltonian.from_matrix(full_mat, endianness="big", label=f"KhovanovHodge_{homological_degree}_{quantum_grading}")
    meta = {
        "chain_dimension": dim_c,
        "padded_qubit_dimension": full_dim,
        "num_hodge_qubits": m_q,
        "exact_betti_number": betti,
        "hodge_spectral_gap": gap,
        "pad_penalty": pad_penalty,
    }
    return ham, meta


def compute_khovanov_homology_table(braid_word: list[int], num_strands: int) -> dict[str, Any]:
    """Compute the complete bigraded Khovanov Betti table and verify Euler categorification of Jones!"""
    C = len(braid_word)
    n_pos = sum(1 for g in braid_word if g > 0)
    n_neg = C - n_pos
    min_i, max_i = -n_neg, C - n_neg
    max_circles = C + num_strands
    min_j = -max_circles + min_i + n_pos - n_neg
    max_j = max_circles + max_i + n_pos - n_neg

    betti_table: dict[str, int] = {}
    min_gap = float("inf")
    total_rank = 0
    q_test = cmath.exp(1j * math.pi / 7)
    euler_sum = 0.0j

    for i_deg in range(min_i, max_i + 1):
        for j_deg in range(min_j, max_j + 1):
            # Parity constraint: j - i - (n_pos - n_neg) == #circles mod 2
            _, dim_c, b_ij, gap = build_khovanov_hodge_laplacian(braid_word, num_strands, i_deg, j_deg)
            if dim_c > 0 and b_ij < dim_c:
                min_gap = min(min_gap, gap)
            if b_ij > 0:
                betti_table[f"({i_deg}, {j_deg})"] = b_ij
                total_rank += b_ij
                euler_sum += ((-1) ** i_deg) * (q_test**j_deg) * b_ij

    num_comps, _ = analyze_link_topology(braid_word, num_strands, closure="trace")
    j_ref, _ = evaluate_ajl_jones_exact(braid_word, num_strands, 7, closure="trace")
    # For links with L components under t^{1/2} = -q, Khovanov Euler/(q+q^-1) matches (-1)^{L-1} V_L(q^2)
    categorified_jones = ((-1) ** (num_comps - 1)) * (euler_sum / (q_test + 1.0 / q_test))
    return {
        "betti_numbers": betti_table,
        "total_homology_rank": total_rank,
        "min_nonzero_hodge_gap": float(min_gap if math.isfinite(min_gap) else 2.0),
        "categorifies_jones_verified": bool(abs(categorified_jones - j_ref) < 1e-8),
    }


# ---------------------------------------------------------------------------
# 6. Exact Reference & Diagnostic Payload Builder for ExecutionEngine
# ---------------------------------------------------------------------------


def _probe_density_matrix(raw_overlap: complex, quadrature: str) -> np.ndarray:
    """Exact $2 \\times 2$ reduced density matrix on the interferometric probe wire after final $H$."""
    if quadrature == "real":
        re_v, im_v = float(raw_overlap.real), float(raw_overlap.imag)
        return np.array(
            [[0.5 * (1.0 + re_v), 0.5j * im_v], [-0.5j * im_v, 0.5 * (1.0 - re_v)]],
            dtype=complex,
        )
    re_v, im_v = float(raw_overlap.real), float(raw_overlap.imag)
    return np.array(
        [[0.5 * (1.0 + im_v), -0.5j * re_v], [0.5j * re_v, 0.5 * (1.0 - im_v)]],
        dtype=complex,
    )


def compute_exact_knot_reference(
    params: KnotInvariantsParams,
    hp: KnotInvariantsHyperparams,
    *,
    method: str,
) -> dict[str, Any]:
    """Compute exact topological invariant, raw circuit expectation `<Z_probe>`, rescaling factor,
    and target probe/register density matrix for `ExecutionEngine` validation.
    """
    bw, n, label = resolve_knot_or_braid(
        knot=params.knot,
        braid_word=params.braid_word,
        num_strands=params.num_strands,
        closure=params.closure,
    )
    num_comps, writhe = analyze_link_topology(bw, n, closure=params.closure)
    theta_num = float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else None

    diag: dict[str, Any] = {
        "knot_label": label,
        "braid_word": bw,
        "num_strands": n,
        "num_crossings": len(bw),
        "num_components": num_comps,
        "writhe": writhe,
    }

    if params.invariant_type == "tutte_potts" or method == "planar_tutte_potts":
        n_v, edges, g_lbl = resolve_planar_graph(params.planar_graph)
        z_potts = evaluate_planar_potts_exact(n_v, edges, potts_q=params.potts_states_q, potts_angle=params.potts_angle)
        scale = float(params.potts_states_q**n_v)
        raw_overlap = z_potts / scale
        meas_q = float(raw_overlap.real if params.quadrature == "real" else raw_overlap.imag)
        rho_probe = _probe_density_matrix(raw_overlap, params.quadrature)
        diag.update(
            {
                "planar_graph_label": g_lbl,
                "exact_invariant_real": float(z_potts.real),
                "exact_invariant_imag": float(z_potts.imag),
                "exact_invariant_abs": float(abs(z_potts)),
                "exact_measured_quadrature": meas_q,
                "rescaling_factor": scale,
                "writhe_phase_real": 1.0,
                "writhe_phase_imag": 0.0,
                "exact_reference_density_matrix": rho_probe if params.register_mode == "dqc1_probe" else None,
            }
        )
        return diag

    if params.invariant_type == "quantum_double" or method == "quantum_double_finite_group":
        norm_tr, raw_hom = evaluate_quantum_double_exact(
            bw, n, group_name=params.quantum_double_group, cocycle_twist=params.cocycle_twist
        )
        raw_overlap = norm_tr
        scale = 1.0
        meas_q = float(raw_overlap.real if params.quadrature == "real" else raw_overlap.imag)
        diag.update(
            {
                "quantum_double_group": params.quantum_double_group,
                "exact_homomorphism_sum_real": float(raw_hom.real),
                "exact_invariant_real": float(norm_tr.real),
                "exact_invariant_imag": float(norm_tr.imag),
                "exact_invariant_abs": float(abs(norm_tr)),
                "exact_measured_quadrature": meas_q,
                "rescaling_factor": scale,
                "writhe_phase_real": 1.0,
                "writhe_phase_imag": 0.0,
                "exact_reference_density_matrix": _probe_density_matrix(raw_overlap, params.quadrature)
                if params.register_mode == "dqc1_probe"
                else None,
            }
        )
        return diag

    if params.invariant_type == "khovanov_homology" or method in ("khovanov_hodge_qpe", "khovanov_hodge_qsvt"):
        ham, h_meta = build_khovanov_hodge_hamiltonian(
            bw, n, homological_degree=params.homological_degree, quantum_grading=params.quantum_grading
        )
        betti = int(h_meta["exact_betti_number"])
        full_dim = int(h_meta["padded_qubit_dimension"])
        evals = np.linalg.eigvalsh(ham.to_matrix("big"))
        if hp.prethermalize_beta > 1e-12:
            boltz = np.exp(-hp.prethermalize_beta * np.maximum(0.0, evals))
            part_z = float(np.sum(boltz))
            kernel_prob = float(betti) / max(part_z, 1e-30)
            scale = part_z
        else:
            kernel_prob = float(betti) / float(full_dim)
            scale = float(full_dim)
        diag.update(
            {
                **h_meta,
                "exact_betti_number": betti,
                "exact_invariant_real": float(betti),
                "exact_invariant_imag": 0.0,
                "exact_invariant_abs": float(betti),
                "exact_kernel_probability": kernel_prob,
                "exact_measured_quadrature": 2.0 * kernel_prob - 1.0,
                "rescaling_factor": scale,
                "writhe_phase_real": 1.0,
                "writhe_phase_imag": 0.0,
            }
        )
        return diag

    if params.invariant_type == "homfly_pt" or method == "wocjan_yard_homfly":
        k_wzw = max(2, params.root_of_unity_k - params.homfly_rank_n)
        homfly = evaluate_wocjan_yard_homfly_exact(bw, n, rank_n=params.homfly_rank_n, level_k=k_wzw)
        _, _, _, q, d_n = build_wocjan_yard_hecke_model(n, rank_n=params.homfly_rank_n, level_k=k_wzw)
        w_phase = q ** (-params.homfly_rank_n * writhe)
        scale = float(d_n ** (n - 1))
        raw_tr = homfly / (w_phase * scale)
        meas_q = float(raw_tr.real if params.quadrature == "real" else raw_tr.imag)
        diag.update(
            {
                "homfly_rank_n": params.homfly_rank_n,
                "exact_invariant_real": float(homfly.real),
                "exact_invariant_imag": float(homfly.imag),
                "exact_invariant_abs": float(abs(homfly)),
                "exact_measured_quadrature": meas_q,
                "rescaling_factor": scale,
                "writhe_phase_real": float(w_phase.real),
                "writhe_phase_imag": float(w_phase.imag),
                "exact_reference_density_matrix": _probe_density_matrix(raw_tr, params.quadrature)
                if params.register_mode == "dqc1_probe"
                else None,
            }
        )
        return diag

    # Default: Jones polynomial & Kauffman bracket via AJL representations
    jones, bracket = evaluate_ajl_jones_exact(
        bw, n, params.root_of_unity_k, closure=params.closure, theta_override=theta_num
    )
    _, A, d, lam = ajl_root_constants(params.root_of_unity_k, theta_override=theta_num)
    w_phase = (1.0 + 0.0j) if params.invariant_type == "kauffman_bracket" else ((-A**3) ** (-writhe))
    target_inv = bracket if params.invariant_type == "kauffman_bracket" else jones

    if method == "dqc1_shor_jordan":
        paths = enumerate_ajl_paths(n, params.root_of_unity_k, closure="trace")
        m_q = max(1, int(math.ceil(math.log2(max(2, len(paths))))))
        w_max = max((lam[p[-1]] / lam[1] for p in paths), default=1.0)
        scale = float((1 << m_q) * w_max / d)
        raw_tr = bracket / scale
        meas_q = float(raw_tr.real if params.quadrature == "real" else raw_tr.imag)
    elif method == "swap_twirled_jones_norm":
        exp_pow = (n // 2 - 1) if params.closure == "plat" else (n - 1)
        scale_amp = float(d ** max(0, exp_pow))
        raw_tr = bracket / scale_amp
        scale = scale_amp * scale_amp
        meas_q = float(abs(raw_tr) ** 2)
    else:
        exp_pow = (n // 2 - 1) if params.closure == "plat" else (n - 1)
        scale = float(d ** max(0, exp_pow))
        raw_tr = bracket / scale
        meas_q = float(raw_tr.real if params.quadrature == "real" else raw_tr.imag)

    diag.update(
        {
            "root_of_unity_k": params.root_of_unity_k,
            "loop_parameter_d": float(d),
            "exact_jones_real": float(jones.real),
            "exact_jones_imag": float(jones.imag),
            "exact_kauffman_bracket_real": float(bracket.real),
            "exact_kauffman_bracket_imag": float(bracket.imag),
            "exact_invariant_real": float(target_inv.real),
            "exact_invariant_imag": float(target_inv.imag),
            "exact_invariant_abs": float(abs(target_inv)),
            "exact_measured_quadrature": meas_q,
            "rescaling_factor": scale,
            "writhe_phase_real": float(w_phase.real),
            "writhe_phase_imag": float(w_phase.imag),
            "exact_reference_density_matrix": _probe_density_matrix(raw_tr, params.quadrature)
            if (params.register_mode == "dqc1_probe" and method != "swap_twirled_jones_norm")
            else None,
        }
    )
    return diag
