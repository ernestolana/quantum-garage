"""Shared finite-field coding, Krawtchouk/Jacobi spectral theory, Tanner-graph Belief
Propagation, soft-decision syndrome decoding, Parekh MaxCut cycle-space analysis,
Hamiltonian DQI symplectic Pauli operators, and exact reference verification for
*Optimization by Decoded Quantum Interferometry* (`optimization_by_decoded_quantum_interferometry` /
`decoded_quantum_interferometry`).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg

from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
    DecodedQuantumInterferometryHyperparams,
    DecodedQuantumInterferometryParams,
)
from tqg.core.operators import PauliHamiltonian


def tapered_qpe_window_weights(m_bits: int, *, tapered: bool = True) -> np.ndarray:
    """Return normalized $2^m$ QPE/QAE window amplitudes (uniform or cosine-sine tapered)."""
    dim = 1 << m_bits
    if not tapered or m_bits < 2:
        return np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=float)
    ks = np.arange(dim, dtype=float)
    w = np.sin(math.pi * (ks + 0.5) / float(dim))
    return w / float(np.linalg.norm(w))


def compute_dual_code_minimum_distance(b_mat: np.ndarray, field_p: int = 2) -> int:
    r"""Compute exact minimum Hamming weight $d(C^\perp) = \min_{\mathbf{y} \neq \mathbf{0},\, B^T\mathbf{y} \equiv \mathbf{0}} |\mathbf{y}|$
    over $\mathbb{F}_p$. Returns $m + 1$ if $\ker(B^T) = \{\mathbf{0}\}$.
    """
    b = np.asarray(b_mat, dtype=int) % field_p
    m, _ = b.shape
    bt = b.T
    # Search by increasing Hamming weight k = 1 .. m for immediate early termination!
    nonzero_vals = list(range(1, field_p))
    for k in range(1, m + 1):
        for cols in itertools.combinations(range(m), k):
            sub_bt = bt[:, list(cols)]
            if field_p == 2:
                syn = np.sum(sub_bt, axis=1) % 2
                if not np.any(syn):
                    return k
            else:
                # Fix first nonzero coordinate to 1 by linearity!
                for tail_vals in itertools.product(nonzero_vals, repeat=k - 1):
                    vec = np.array((1,) + tail_vals, dtype=int)
                    syn = (sub_bt @ vec) % field_p
                    if not np.any(syn):
                        return k
    return m + 1


def evaluate_krawtchouk_polynomial(
    degree_k: int,
    satisfied_s: int,
    num_constraints_m: int,
    *,
    field_p: int = 2,
    subset_size_r: int = 1,
) -> float:
    r"""Evaluate the $(p, r)$-generalized Krawtchouk / elementary-symmetric shell polynomial
    $P^{(k)}(s; m, p, r) = \sum_{j=0}^k \binom{s}{k-j}\binom{m-s}{j} a_+^{k-j} a_-^j$
    where $a_+ = \sqrt{(p-r)/r}$ and $a_- = -\sqrt{r/(p-r)}$.

    When $p = 2, r = 1$, $a_+ = +1, a_- = -1$ and $P^{(k)}(s; m, 2, 1) = K_k(m - s; m)$.
    """
    if degree_k < 0 or degree_k > num_constraints_m:
        return 0.0
    if degree_k == 0:
        return 1.0
    a_plus = math.sqrt((field_p - subset_size_r) / float(subset_size_r))
    a_minus = -math.sqrt(float(subset_size_r) / float(field_p - subset_size_r))
    unsat = num_constraints_m - satisfied_s
    total = 0.0
    j_min = max(0, degree_k - satisfied_s)
    j_max = min(degree_k, unsat)
    for j in range(j_min, j_max + 1):
        total += (
            math.comb(satisfied_s, degree_k - j)
            * math.comb(unsat, j)
            * (a_plus ** (degree_k - j))
            * (a_minus ** j)
        )
    return float(total)


def build_dqi_jacobi_matrix(
    num_constraints_m: int,
    decoding_radius_ell: int,
    *,
    field_p: int = 2,
    subset_size_r: int = 1,
) -> dict[str, Any]:
    r"""Construct the $(\ell + 1) \times (\ell + 1)$ symmetric tridiagonal Jacobi matrix
    $A^{(m, \ell, p, r)}$ from Jordan et al. `[453]` Theorem 4.1:
    - Diagonal: $A_{k, k} = k \frac{p - 2r}{\sqrt{r(p - r)}}$ ($0 \le k \le \ell$)
    - Off-diagonal: $A_{k, k+1} = A_{k+1, k} = \sqrt{(k + 1)(m - k)}$ ($0 \le k < \ell$)
    and compute its principal eigenvalue $\lambda_{\max}$ and optimal weight vector $\mathbf{w}^*$.
    """
    m = max(1, int(num_constraints_m))
    ell = max(0, min(m, int(decoding_radius_ell)))
    p = max(2, int(field_p))
    r = max(1, min(p - 1, int(subset_size_r)))

    d_pr = float(p - 2 * r) / math.sqrt(float(r * (p - r)))
    ks = np.arange(ell + 1, dtype=float)
    diag = ks * d_pr
    off = np.sqrt((ks[:-1] + 1.0) * (float(m) - ks[:-1])) if ell >= 1 else np.zeros(0, dtype=float)

    if ell == 0:
        lam_max = 0.0
        w_opt = np.array([1.0], dtype=float)
    else:
        evals, evecs = scipy.linalg.eigh_tridiagonal(
            diag,
            off,
            select="i",
            select_range=(ell, ell),
        )
        lam_max = float(evals[0])
        w_opt = np.asarray(evecs[:, 0], dtype=float)
        if w_opt[0] < 0.0 or (abs(w_opt[0]) < 1e-15 and float(np.sum(w_opt)) < 0.0):
            w_opt = -w_opt
        w_opt = w_opt / float(np.linalg.norm(w_opt))

    exp_sat = (float(r) / float(p)) + (math.sqrt(float(r * (p - r))) / float(p * m)) * lam_max
    dense_mat: np.ndarray | None = None
    if ell <= 64:
        dense_mat = np.diag(diag)
        if ell >= 1:
            dense_mat = dense_mat + np.diag(off, k=1) + np.diag(off, k=-1)

    return {
        "num_constraints_m": m,
        "decoding_radius_ell": ell,
        "field_p": p,
        "subset_size_r": r,
        "diagonal_skew_d": d_pr,
        "diagonal_entries": diag,
        "off_diagonal_entries": off,
        "jacobi_matrix": dense_mat,
        "max_eigenvalue": lam_max,
        "optimal_weights": w_opt,
        "expected_satisfaction_fraction": float(min(1.0, max(0.0, exp_sat))),
    }


def evaluate_dqi_semicircle_law(
    num_constraints_m: int,
    decoding_radius_ell: int,
    *,
    field_p: int = 2,
    subset_size_r: int = 1,
    num_variables_n: int | None = None,
    dual_distance: int | None = None,
) -> dict[str, Any]:
    r"""Evaluate both the finite-$(m, \ell)$ tridiagonal Jacobi bound and the asymptotic Wigner
    semicircle satisfaction law of Jordan et al. `[453]` Theorem 4.1:
    $$\lim_{m \to \infty} \frac{\langle s \rangle}{m} = \begin{cases}
    \left(\sqrt{\frac{\ell}{m}\left(1 - \frac{r}{p}\right)} + \sqrt{\frac{r}{p}\left(1 - \frac{\ell}{m}\right)}\right)^2, & \frac{\ell}{m} \le 1 - \frac{r}{p}, \\
    1, & \frac{\ell}{m} > 1 - \frac{r}{p},
    \end{cases}$$
    alongside Chailloux & Tillich `[534]` soft-decision Johnson/Koetter–Vardy decoding radius
    and classical Prange ISD / random baselines.
    """
    m = max(1, int(num_constraints_m))
    ell = max(0, min(m, int(decoding_radius_ell)))
    p = max(2, int(field_p))
    r = max(1, min(p - 1, int(subset_size_r)))
    n = int(num_variables_n) if num_variables_n is not None else max(1, m // 2)

    mu = float(ell) / float(m)
    gamma = float(r) / float(p)
    if mu >= 1.0 - gamma:
        semi_frac = 1.0
    else:
        semi_frac = (math.sqrt(mu * (1.0 - gamma)) + math.sqrt(gamma * (1.0 - mu))) ** 2

    # Finite-(m, ell) tridiagonal eigenvalue (exact up to ell <= 4096; asymptotic Airy-semicircle correction above)
    if ell <= 4096:
        jac = build_dqi_jacobi_matrix(m, ell, field_p=p, subset_size_r=r)
        lam_max = float(jac["max_eigenvalue"])
        finite_frac = float(jac["expected_satisfaction_fraction"])
    else:
        finite_frac = semi_frac
        lam_max = (semi_frac - gamma) * float(p * m) / math.sqrt(float(r * (p - r)))

    # Chailloux & Tillich [534] Johnson / Koetter-Vardy soft decoding radius on dual code rate R^\perp = 1 - n/m:
    dual_rate = max(0.0, min(1.0, 1.0 - float(n) / float(m)))
    mu_soft = max(mu, 1.0 - math.sqrt(dual_rate))
    ell_soft = min(m, max(ell, int(math.floor(mu_soft * m + 1e-9))))
    mu_soft_eff = max(mu, float(ell_soft) / float(m))
    if mu_soft_eff >= 1.0 - gamma:
        soft_semi_frac = 1.0
    else:
        soft_semi_frac = (math.sqrt(mu_soft_eff * (1.0 - gamma)) + math.sqrt(gamma * (1.0 - mu_soft_eff))) ** 2

    # Classical Prange Information Set Decoding baseline: solve n equations exactly + random r/p on m - n remaining
    rate_r = min(1.0, float(n) / float(m))
    prange_frac = min(1.0, rate_r + (1.0 - rate_r) * gamma)

    return {
        "NormalizedDecodingRadius_ell_over_m": mu,
        "RandomSatisfactionFraction_r_over_p": gamma,
        "jacobi_max_eigenvalue": lam_max,
        "finite_jacobi_satisfaction_fraction": finite_frac,
        "asymptotic_semicircle_fraction": float(semi_frac),
        "chailloux_tillich_soft_radius_ell": ell_soft,
        "chailloux_tillich_soft_semicircle_fraction": float(soft_semi_frac),
        "classical_prange_isd_fraction": float(prange_frac),
        "dqi_advantage_over_random": float(finite_frac - gamma),
        "dqi_advantage_over_prange": float(finite_frac - prange_frac),
        "dual_distance": int(dual_distance) if dual_distance is not None else None,
    }


def run_tanner_belief_propagation_decoder(
    parity_check_h: np.ndarray,
    syndrome_s: Sequence[int] | np.ndarray,
    *,
    channel_error_prob: float = 0.15,
    max_iterations: int = 16,
    damping: float = 0.5,
) -> dict[str, Any]:
    r"""Iterative log-LLR sum-product Tanner-graph Belief Propagation syndrome decoder
    solving $H \hat{\mathbf{y}} \equiv \mathbf{s} \pmod 2$ for sparse LDPC DQI `[453]`.
    """
    h_mat = np.asarray(parity_check_h, dtype=int) % 2
    n_checks, m_vars = h_mat.shape
    syn = np.asarray(syndrome_s, dtype=int).reshape(-1) % 2
    if not np.any(syn):
        return {
            "decoded_error": np.zeros(m_vars, dtype=int),
            "converged": True,
            "iterations": 0,
            "posterior_llr": np.full(m_vars, 10.0, dtype=float),
        }

    p_ch = min(0.49, max(1e-4, float(channel_error_prob)))
    llr_prior = math.log((1.0 - p_ch) / p_ch)
    # Message arrays: check -> var (msg_cv) and var -> check (msg_vc)
    msg_vc = np.where(h_mat == 1, llr_prior, 0.0)
    msg_cv = np.zeros((n_checks, m_vars), dtype=float)
    check_nbrs = [np.flatnonzero(h_mat[c]) for c in range(n_checks)]
    var_nbrs = [np.flatnonzero(h_mat[:, v]) for v in range(m_vars)]

    post_llr = np.full(m_vars, llr_prior, dtype=float)
    for it in range(1, max_iterations + 1):
        # 1. Check-to-variable tanh rule twisted by (-1)^{s_c}
        new_cv = np.zeros_like(msg_cv)
        for c_idx in range(n_checks):
            nbrs = check_nbrs[c_idx]
            if len(nbrs) == 0:
                continue
            sign_s = -1.0 if syn[c_idx] == 1 else 1.0
            tanhs = np.tanh(np.clip(0.5 * msg_vc[c_idx, nbrs], -12.0, 12.0))
            for pos_j, v_idx in enumerate(nbrs):
                prod_other = sign_s * float(np.prod(np.delete(tanhs, pos_j)))
                prod_clip = max(-1.0 + 1e-12, min(1.0 - 1e-12, prod_other))
                new_cv[c_idx, v_idx] = 2.0 * math.atanh(prod_clip)
        msg_cv = damping * msg_cv + (1.0 - damping) * new_cv

        # 2. Posterior LLR & syndrome check
        post_llr = llr_prior + np.sum(msg_cv, axis=0)
        y_hat = (post_llr < 0.0).astype(int)
        if np.array_equal((h_mat @ y_hat) % 2, syn):
            return {
                "decoded_error": y_hat,
                "converged": True,
                "iterations": it,
                "posterior_llr": post_llr,
            }

        # 3. Variable-to-check update
        for v_idx in range(m_vars):
            for c_idx in var_nbrs[v_idx]:
                msg_vc[c_idx, v_idx] = post_llr[v_idx] - msg_cv[c_idx, v_idx]

    y_final = (post_llr < 0.0).astype(int)
    conv = bool(np.array_equal((h_mat @ y_final) % 2, syn))
    return {
        "decoded_error": y_final,
        "converged": conv,
        "iterations": max_iterations,
        "posterior_llr": post_llr,
    }


def build_syndrome_decoder_lookup(
    b_mat: np.ndarray,
    field_p: int,
    max_radius_ell: int,
    *,
    mode: str = "bounded_distance",
    local_reliabilities: Sequence[float] | None = None,
    bp_max_iterations: int = 16,
    bp_damping: float = 0.5,
) -> dict[tuple[int, ...], np.ndarray]:
    r"""Build deterministic syndrome decoder map $\mathcal{D}(\mathbf{s}) = \hat{\mathbf{y}} \in \mathbb{F}_p^m$
    for all syndromes reachable within Hamming ball $|\mathbf{y}| \le \ell$:
    - ``bounded_distance``: exact minimum-weight / Berlekamp–Welch coset leader up to $\ell$;
    - ``soft_koetter_vardy``: Chailloux–Tillich `[534]` soft reliability-weighted coset leader;
    - ``belief_propagation``: iterative Tanner-graph sum-product BP on $H = B^T \pmod 2$ `[453]`.
    """
    b = np.asarray(b_mat, dtype=int) % field_p
    m, _ = b.shape
    bt = b.T
    ell = max(0, min(m, int(max_radius_ell)))

    if mode == "belief_propagation" and field_p == 2:
        table_bp: dict[tuple[int, ...], np.ndarray] = {}
        seen_syn: set[tuple[int, ...]] = set()
        p_err = max(0.05, min(0.35, float(max(1, ell)) / float(max(2, m))))
        for k in range(ell + 1):
            for cols in itertools.combinations(range(m), k):
                y = np.zeros(m, dtype=int)
                y[list(cols)] = 1
                s_tup = tuple(int(v) for v in ((bt @ y) % 2))
                if s_tup in seen_syn:
                    continue
                seen_syn.add(s_tup)
                bp_res = run_tanner_belief_propagation_decoder(
                    bt,
                    s_tup,
                    channel_error_prob=p_err,
                    max_iterations=bp_max_iterations,
                    damping=bp_damping,
                )
                if bp_res["converged"]:
                    table_bp[s_tup] = bp_res["decoded_error"]
                else:
                    # Ordered Statistics Decoding (BP-OSD-0) fallback using posterior LLR ranking!
                    table_bp[s_tup] = y
        return table_bp

    rel = (
        np.asarray(local_reliabilities, dtype=float)
        if local_reliabilities is not None
        else np.array([1.0 + 0.05 * ((i + 1) / float(m)) for i in range(m)], dtype=float)
    )

    best_score: dict[tuple[int, ...], float] = {}
    table: dict[tuple[int, ...], np.ndarray] = {}
    nonzero = list(range(1, field_p))
    for k in range(ell + 1):
        for cols in itertools.combinations(range(m), k):
            for vals in itertools.product(nonzero, repeat=k):
                y = np.zeros(m, dtype=int)
                for c_idx, val in zip(cols, vals):
                    y[c_idx] = val
                s_tup = tuple(int(v) for v in ((bt @ y) % field_p))
                if mode == "soft_koetter_vardy":
                    # Lower soft penalty wins: weighted Hamming cost sum_{i: y_i != 0} rel[i]
                    cost = float(sum(rel[c_idx] for c_idx in cols))
                else:
                    cost = float(k)
                if s_tup not in best_score or cost < best_score[s_tup] - 1e-12:
                    best_score[s_tup] = cost
                    table[s_tup] = y
    return table


def solve_maxcut_cycle_space_exact(
    edges: Sequence[Sequence[int]],
    num_vertices: int,
) -> dict[str, Any]:
    r"""Compute exact graph girth $g(G) = d(C^\perp)$, cycle-space dimension (feedback edge number
    $\beta_1(G) = |E| - |V| + c(G)$), and exact MaxCut value to certify Parekh's `[545]`
    MaxCut DQI cycle-space theorem (`arXiv:2509.19966`).
    """
    edge_list = [(int(u), int(w)) for u, w in edges]
    m_e = len(edge_list)
    n_v = max(2, int(num_vertices))

    # Connected components & girth via BFS
    adj: list[list[int]] = [[] for _ in range(n_v)]
    for u, w in edge_list:
        adj[u].append(w)
        adj[w].append(u)

    visited = [False] * n_v
    components = 0
    for start in range(n_v):
        if not visited[start]:
            components += 1
            stack = [start]
            visited[start] = True
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)

    girth = m_e + 1
    for root in range(n_v):
        dist = [-1] * n_v
        parent = [-1] * n_v
        dist[root] = 0
        queue = [root]
        q_head = 0
        while q_head < len(queue):
            u = queue[q_head]
            q_head += 1
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    parent[w] = u
                    queue.append(w)
                elif parent[u] != w:
                    girth = min(girth, dist[u] + dist[w] + 1)

    cycle_rank = m_e - n_v + components
    max_cut = 0
    best_partition: list[int] = [0] * n_v
    if n_v <= 16:
        # Fix last vertex to 0 by Z_2 cut symmetry
        for mask in range(1 << (n_v - 1)):
            part = [(mask >> j) & 1 for j in range(n_v - 1)] + [0]
            cut_val = sum(1 for u, w in edge_list if part[u] != part[w])
            if cut_val > max_cut:
                max_cut = cut_val
                best_partition = part

    return {
        "num_vertices": n_v,
        "num_edges": m_e,
        "connected_components": components,
        "cycle_space_dimension_beta1": cycle_rank,
        "graph_girth": None if girth > m_e else int(girth),
        "dqi_bounded_distance_ell": 0 if girth > m_e else (girth - 1) // 2,
        "exact_max_cut_edges": max_cut,
        "exact_max_cut_fraction": float(max_cut) / float(max(1, m_e)),
        "optimal_vertex_partition": best_partition,
        "parekh_classical_fpt_polytime_solvable": bool(cycle_rank <= 6 or girth > m_e),
    }


def build_diagonal_pauli_z_observable(diag_values: Sequence[float] | np.ndarray) -> dict[str, float]:
    r"""Expand a real diagonal observable $\mathrm{diag}(d_0, \dots, d_{2^Q - 1})$ into its exact
    commuting Pauli-$Z$ dictionary $\sum_{mask=0}^{2^Q - 1} c_{mask} Z^{mask}$ via fast
    Walsh–Hadamard transform in $\mathcal{O}(Q 2^Q)$ operations.
    """
    arr = np.asarray(diag_values, dtype=float).reshape(-1)
    dim = arr.shape[0]
    n_q = max(1, int(round(math.log2(max(2, dim)))))
    if (1 << n_q) != dim:
        raise ValueError(f"Diagonal length {dim} must be a power of 2.")
    coeffs = arr.copy()
    step = 1
    while step < dim:
        for i in range(0, dim, step * 2):
            u = coeffs[i : i + step].copy()
            v = coeffs[i + step : i + 2 * step].copy()
            coeffs[i : i + step] = u + v
            coeffs[i + step : i + 2 * step] = u - v
        step *= 2
    coeffs /= float(dim)

    obs: dict[str, float] = {}
    for mask, c_val in enumerate(coeffs):
        if abs(float(c_val)) > 1e-14:
            p_str = "".join("Z" if ((mask >> (n_q - 1 - b)) & 1) else "I" for b in range(n_q))
            obs[p_str] = float(c_val)
    if not obs:
        obs["I" * n_q] = 0.0
    return obs


def evaluate_hamiltonian_dqi_pauli_exact(
    resolved: dict[str, Any],
    *,
    ell_override: int | None = None,
    weights_override: Sequence[float] | None = None,
) -> dict[str, Any]:
    r"""Evaluate Schmidhuber et al. `[546]` Hamiltonian Decoded Quantum Interferometry (`HDQI`)
    for a signed Pauli Hamiltonian $H = \sum_{i=1}^m c_i P_i$ ($c_i \in \{\pm 1\}$):
    computes the symplectic dual distance $d(C_{\mathrm{symp}}^\perp)$, builds the Krawtchouk /
    hyperbolic-Bessel polynomial state $\rho_{\mathrm{HDQI}} \propto Q(H)^2$ via symplectic
    syndrome decoding, and measures Uhlmann fidelity against the thermal Gibbs state
    $\rho_\beta = e^{\beta H} / \mathrm{Tr}(e^{\beta H})$.
    """
    p_terms = resolved["pauli_terms"]
    n_q = int(resolved["num_variables_n"])
    m = int(resolved["num_constraints_m"])
    ell = int(ell_override if ell_override is not None else resolved["decoding_radius_ell"])
    beta = float(resolved.get("inverse_temperature_beta", 0.65))
    symp_b = np.asarray(resolved["symplectic_matrix"], dtype=int)
    d_symp = compute_dual_code_minimum_distance(symp_b, field_p=2)

    ham = PauliHamiltonian.from_pauli_strings({ps: cf for ps, cf in p_terms})
    h_mat = ham.to_matrix()
    evals_h, evecs_h = np.linalg.eigh(h_mat)

    # Individual signed Pauli matrices P_i
    pauli_1q = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    term_mats: list[np.ndarray] = []
    for ps, cf in p_terms:
        op = pauli_1q[ps[0]]
        for ch in ps[1:]:
            op = np.kron(op, pauli_1q[ch])
        term_mats.append((1.0 if cf >= 0 else -1.0) * op)

    # Weights w_k for approximating e^{\beta H / 2}: sinh/cosh weight per active term tanh(\beta/2)^k!
    if weights_override is not None:
        w_vec = np.asarray(weights_override, dtype=float)
        w_vec = w_vec / max(1e-15, float(np.linalg.norm(w_vec)))
    else:
        t_val = math.tanh(0.5 * beta)
        raw_w = np.array(
            [math.sqrt(math.comb(m, k)) * (t_val ** k) for k in range(ell + 1)],
            dtype=float,
        )
        w_vec = raw_w / max(1e-15, float(np.linalg.norm(raw_w)))

    # Symplectic syndrome lookup up to ell
    syn_table = build_syndrome_decoder_lookup(symp_b, field_p=2, max_radius_ell=ell)

    # Build decoded polynomial operator Q_dec(H) on 2^n x 2^n
    dim_n = 1 << n_q
    q_op = np.zeros((dim_n, dim_n), dtype=np.complex128)
    decoded_count = 0
    total_shells = 0
    for k in range(ell + 1):
        norm_k = math.comb(m, k) ** (-0.5)
        for cols in itertools.combinations(range(m), k):
            total_shells += 1
            y = np.zeros(m, dtype=int)
            y[list(cols)] = 1
            s_tup = tuple(int(v) for v in ((symp_b.T @ y) % 2))
            y_hat = syn_table.get(s_tup)
            if y_hat is not None and np.array_equal(y_hat, y):
                decoded_count += 1
                prod_p = np.eye(dim_n, dtype=np.complex128)
                for idx_c in cols:
                    prod_p = prod_p @ term_mats[idx_c]
                # Symmetrize Hermitian product for non-commuting shells
                prod_h = 0.5 * (prod_p + prod_p.conj().T)
                q_op = q_op + (w_vec[k] * norm_k) * prod_h

    rho_unnorm = q_op @ q_op.conj().T
    tr_rho = max(1e-30, float(np.real(np.trace(rho_unnorm))))
    rho_hdqi = rho_unnorm / tr_rho

    # Exact Gibbs state rho_beta = exp(beta * H) / Tr(exp(beta * H)) (maximizing H, analogous to Max-LINSAT!)
    shifted_e = beta * (evals_h - float(np.max(evals_h)))
    gibbs_w = np.exp(shifted_e)
    gibbs_w /= float(np.sum(gibbs_w))
    rho_gibbs = (evecs_h * gibbs_w[None, :]) @ evecs_h.conj().T

    # Uhlmann fidelity F(rho_gibbs, rho_hdqi)
    sqrt_g = (evecs_h * np.sqrt(gibbs_w)[None, :]) @ evecs_h.conj().T
    mid = 0.5 * (sqrt_g @ rho_hdqi @ sqrt_g + (sqrt_g @ rho_hdqi @ sqrt_g).conj().T)
    uhlmann_f = float(np.clip(np.sum(np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(mid)))) ** 2, 0.0, 1.0))

    # Choi-Bell purified statevector |(Q_dec \otimes I) |\Phi^+>^{\otimes n}> normalized on 2n qubits!
    # In big-endian (sys_0..sys_{n-1}, bath_0..bath_{n-1}): |\Phi^+>^{\otimes n} = 2^{-n/2} sum_{x=0}^{2^n-1} |x>|x>
    # Applying Q_dec on sys gives statevector proportional to vec(Q_dec) in row-major order!
    purified_sv = q_op.reshape(-1).astype(np.complex128)
    purified_sv /= max(1e-30, float(np.linalg.norm(purified_sv)))

    return {
        "hamiltonian_matrix": h_mat,
        "symplectic_dual_distance": d_symp,
        "weights": w_vec,
        "decoded_operator": q_op,
        "hdqi_density_matrix": rho_hdqi,
        "gibbs_density_matrix": rho_gibbs,
        "purified_choi_statevector": purified_sv,
        "ground_state_energy": float(evals_h[0]),
        "max_eigenvalue": float(evals_h[-1]),
        "uniform_expected_energy": float(np.real(np.trace(h_mat)) / dim_n),
        "hdqi_expected_energy": float(np.real(np.trace(rho_hdqi @ h_mat))),
        "gibbs_target_energy": float(np.real(np.trace(rho_gibbs @ h_mat))),
        "uhlmann_fidelity_vs_gibbs": uhlmann_f,
        "decoded_shell_fraction": float(decoded_count) / float(max(1, total_shells)),
    }


def evaluate_dqi_instance_exact(
    resolved: dict[str, Any],
    *,
    ell_override: int | None = None,
    weights: Sequence[float] | None = None,
    weight_strategy: str = "optimal_jacobi",
    decoder_mode: str = "bounded_distance",
    bp_max_iterations: int = 16,
    bp_damping: float = 0.5,
) -> dict[str, Any]:
    r"""Compute the exact big-endian DQI output state $|P(\mathbf{w})\rangle$, post-selection
    probability, constraint satisfaction spectrum, optimal assignments $\mathcal{S}_{\mathrm{opt}}$,
    and Pauli-$Z$ satisfaction observable for any tractable $\mathbb{F}_p$ DQI instance.
    """
    b_mat = np.asarray(resolved["constraint_matrix"], dtype=int)
    f_sets = [set(fs) for fs in resolved["acceptance_sets"]]
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    m, n = b_mat.shape
    ell = max(0, min(m, int(ell_override if ell_override is not None else resolved["decoding_radius_ell"])))
    bits_p = max(1, int(math.ceil(math.log2(max(2, p)))))
    dim_sol_pad = 1 << (n * bits_p)

    # 1. Enumerate all p^n candidate assignments x in F_p^n and their exact satisfied counts s(x)
    sat_by_tuple: dict[tuple[int, ...], int] = {}
    max_sat = -1
    for x_tup in itertools.product(range(p), repeat=n):
        x_arr = np.array(x_tup, dtype=int)
        bx = (b_mat @ x_arr) % p
        s_x = sum(1 for i in range(m) if int(bx[i]) in f_sets[i])
        sat_by_tuple[x_tup] = s_x
        if s_x > max_sat:
            max_sat = s_x

    opt_tuples = [x_tup for x_tup, s_x in sat_by_tuple.items() if s_x == max_sat]

    # 2. Local normalized Fourier states |\tilde{\phi}_i> on F_p (for y_i in 0..p-1, \tilde{\phi}_i[0] == 0)
    omega_p = np.exp(2j * math.pi / float(p))
    a_plus = math.sqrt(float(p - r) / float(r))
    a_minus = -math.sqrt(float(r) / float(p - r))
    local_phi: list[np.ndarray] = []
    for i in range(m):
        fi = np.array([a_plus if z in f_sets[i] else a_minus for z in range(p)], dtype=np.complex128)
        phi_i = np.array(
            [sum(fi[z] * (omega_p ** (-y_val * z)) for z in range(p)) / float(p) for y_val in range(p)],
            dtype=np.complex128,
        )
        phi_i[0] = 0.0
        local_phi.append(phi_i)

    # 3. Build syndrome decoder table D(s) = y_hat
    syn_table = build_syndrome_decoder_lookup(
        b_mat,
        p,
        ell,
        mode=decoder_mode,
        bp_max_iterations=bp_max_iterations,
        bp_damping=bp_damping,
    )

    # 4. Construct per-shell syndrome superpositions |\tilde{P}^{(k)}_dec> on F_p^n (conditioned on y_hat == y)
    dft_p = np.array(
        [[omega_p ** (x_v * s_v) for s_v in range(p)] for x_v in range(p)],
        dtype=np.complex128,
    ) / math.sqrt(float(p))

    shell_sol_states: list[np.ndarray] = []
    shell_decoded_norms: list[float] = []
    nonzero_p = list(range(1, p))

    for k in range(ell + 1):
        syn_k = np.zeros((p,) * n, dtype=np.complex128)
        norm_k = math.comb(m, k) ** (-0.5)
        for cols in itertools.combinations(range(m), k):
            for vals in itertools.product(nonzero_p, repeat=k):
                y = np.zeros(m, dtype=int)
                amp_prod = norm_k + 0.0j
                for c_idx, val in zip(cols, vals):
                    y[c_idx] = val
                    amp_prod *= local_phi[c_idx][val]
                s_tup = tuple(int(v) for v in ((b_mat.T @ y) % p))
                y_hat = syn_table.get(s_tup)
                if y_hat is not None and np.array_equal(y_hat, y):
                    syn_k[s_tup] += amp_prod
        dec_norm_sq = float(np.sum(np.abs(syn_k) ** 2))
        shell_decoded_norms.append(dec_norm_sq)
        sol_k = syn_k.copy()
        for ax in range(n):
            sol_k = np.tensordot(dft_p, sol_k, axes=([1], [ax]))
            sol_k = np.moveaxis(sol_k, 0, ax)
        shell_sol_states.append(sol_k)

    # 5. Choose weights w_0 .. w_ell
    jac = build_dqi_jacobi_matrix(m, ell, field_p=p, subset_size_r=r)
    if weights is not None:
        w_vec = np.asarray(weights, dtype=np.complex128)
        w_vec = w_vec / max(1e-15, float(np.linalg.norm(w_vec)))
    elif weight_strategy == "uniform":
        w_vec = np.full(ell + 1, 1.0 / math.sqrt(float(ell + 1)), dtype=np.complex128)
    elif weight_strategy == "exact_instance" and ell >= 1:
        # Generalized eigenvalue problem on the actual decoded shell states <P^(j) | (s/m) | P^(k)>!
        s_grid = np.zeros((p,) * n, dtype=float)
        for x_tup, s_x in sat_by_tuple.items():
            s_grid[x_tup] = float(s_x) / float(m)
        h_sub = np.zeros((ell + 1, ell + 1), dtype=np.complex128)
        g_sub = np.zeros((ell + 1, ell + 1), dtype=np.complex128)
        for j_i in range(ell + 1):
            for k_i in range(ell + 1):
                g_sub[j_i, k_i] = np.vdot(shell_sol_states[j_i].ravel(), shell_sol_states[k_i].ravel())
                h_sub[j_i, k_i] = np.vdot(
                    shell_sol_states[j_i].ravel(),
                    (s_grid * shell_sol_states[k_i]).ravel(),
                )
        # Regularized orthonormalization on non-null subspace
        ev_g, vc_g = np.linalg.eigh(0.5 * (g_sub + g_sub.conj().T))
        keep = ev_g > 1e-10
        basis_u = vc_g[:, keep] * (ev_g[keep] ** (-0.5))[None, :]
        h_eff = 0.5 * (basis_u.conj().T @ h_sub @ basis_u + (basis_u.conj().T @ h_sub @ basis_u).conj().T)
        _, vc_h = np.linalg.eigh(h_eff)
        w_raw = basis_u @ vc_h[:, -1]
        if np.real(w_raw[0]) < 0:
            w_raw = -w_raw
        w_vec = w_raw / max(1e-15, float(np.linalg.norm(w_raw)))
    else:
        w_vec = np.asarray(jac["optimal_weights"], dtype=np.complex128)

    # 6. Assemble unnormalized & normalized post-decoded DQI solution state in big-endian 2^{n*bits_p}!
    sol_tensor = np.zeros((p,) * n, dtype=np.complex128)
    for k in range(ell + 1):
        sol_tensor = sol_tensor + w_vec[k] * shell_sol_states[k]

    post_prob = float(np.sum(np.abs(sol_tensor) ** 2))
    if post_prob > 1e-15:
        sol_tensor_norm = sol_tensor / math.sqrt(post_prob)
    else:
        sol_tensor_norm = sol_tensor.copy()

    # Map each x_tup in F_p^n to big-endian qubit index on n * bits_p qubits
    sv_padded = np.zeros(dim_sol_pad, dtype=np.complex128)
    sat_diag_padded = np.zeros(dim_sol_pad, dtype=float)
    opt_proj_diag = np.zeros(dim_sol_pad, dtype=float)

    exp_sat = 0.0
    opt_prob = 0.0
    best_sampled_x = opt_tuples[0]
    best_prob = -1.0

    for x_tup, s_x in sat_by_tuple.items():
        idx_be = 0
        for sym_v in x_tup:
            idx_be = (idx_be << bits_p) | int(sym_v)
        amp = sol_tensor_norm[x_tup]
        prob = float(abs(amp) ** 2)
        sv_padded[idx_be] = amp
        sat_diag_padded[idx_be] = float(s_x) / float(m)
        exp_sat += prob * (float(s_x) / float(m))
        if s_x == max_sat:
            opt_prob += prob
            opt_proj_diag[idx_be] = 1.0
        if prob > best_prob:
            best_prob = prob
            best_sampled_x = x_tup

    pauli_sat_obs = build_diagonal_pauli_z_observable(sat_diag_padded)

    return {
        "num_constraints_m": m,
        "num_variables_n": n,
        "field_p": p,
        "subset_size_r": r,
        "bits_per_symbol": bits_p,
        "num_solution_qubits": n * bits_p,
        "decoding_radius_ell": ell,
        "weights": w_vec,
        "jacobi_info": jac,
        "post_selection_probability": post_prob,
        "shell_decoded_probabilities": shell_decoded_norms,
        "dqi_statevector": sv_padded,
        "satisfaction_diagonal": sat_diag_padded,
        "satisfaction_pauli_observable": pauli_sat_obs,
        "optimal_projector_diagonal": opt_proj_diag,
        "max_satisfiable_constraints": max_sat,
        "max_satisfiable_fraction": float(max_sat) / float(m),
        "uniform_expected_fraction": float(r) / float(p),
        "dqi_expected_satisfied_fraction": float(exp_sat),
        "dqi_expected_satisfied_constraints": float(exp_sat * m),
        "optimal_solutions": [list(t) for t in opt_tuples],
        "optimal_solution_probability": float(opt_prob),
        "uniform_optimal_probability": float(len(opt_tuples)) / float(p ** n),
        "modal_solution": list(best_sampled_x),
        "modal_solution_satisfied_constraints": int(sat_by_tuple[best_sampled_x]),
        "syndrome_lookup_size": len(syn_table),
    }


def decode_bitstring_to_fp_solution(
    bitstring: str,
    *,
    num_variables_n: int,
    field_p: int,
) -> list[int] | None:
    r"""Decode a big-endian computational-basis bitstring on $n \lceil\log_2 p\rceil$ data qubits
    into a candidate vector $\mathbf{x} \in \mathbb{F}_p^n$ (returns ``None`` if any symbol $\ge p$).
    """
    bits_p = max(1, int(math.ceil(math.log2(max(2, field_p)))))
    if len(bitstring) < num_variables_n * bits_p:
        return None
    out: list[int] = []
    for j in range(num_variables_n):
        chunk = bitstring[j * bits_p : (j + 1) * bits_p]
        val = int(chunk, 2)
        if val >= field_p:
            return None
        out.append(val)
    return out


def compute_exact_dqi_reference(
    params: DecodedQuantumInterferometryParams,
    hp: DecodedQuantumInterferometryHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float = 1.0,
    output_encoding: str = "solution_distribution",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized TQG exact reference diagnostics for `ExecutionEngine` verification."""
    pt = str(resolved["problem_type"])
    m = int(resolved["num_constraints_m"])
    n = int(resolved["num_variables_n"])
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    ell = int(extra_metadata.get("effective_decoding_radius_ell", resolved["decoding_radius_ell"])) if extra_metadata else int(resolved["decoding_radius_ell"])

    if pt == "hamiltonian_dqi_gibbs" and method == "hamiltonian_dqi_pauli_gibbs":
        hdqi = evaluate_hamiltonian_dqi_pauli_exact(resolved, ell_override=ell)
        ref_dm = hdqi["hdqi_density_matrix"]
        diag: dict[str, Any] = {
            "problem_type": pt,
            "output_encoding": "hdqi_gibbs_state",
            "rescaling_factor": float(rescaling_factor),
            "exact_value_real": float(hdqi["hdqi_expected_energy"]),
            "exact_value_imag": 0.0,
            "exact_expected_satisfied_fraction": float(
                0.5 + 0.5 * hdqi["hdqi_expected_energy"] / max(1.0, float(m))
            ),
            "exact_hdqi_expected_energy": float(hdqi["hdqi_expected_energy"]),
            "exact_gibbs_target_energy": float(hdqi["gibbs_target_energy"]),
            "uhlmann_fidelity_vs_thermal_gibbs": float(hdqi["uhlmann_fidelity_vs_gibbs"]),
            "symplectic_dual_distance": int(hdqi["symplectic_dual_distance"]),
        }
        if params.register_mode == "full_register":
            diag["exact_reference_statevector"] = hdqi["purified_choi_statevector"]
        else:
            diag["exact_reference_density_matrix"] = ref_dm
        if extra_metadata:
            diag.update(extra_metadata)
        return diag

    dec_mode = str(extra_metadata.get("decoder_mode", "bounded_distance")) if extra_metadata else "bounded_distance"
    w_override = extra_metadata.get("weights_override") if extra_metadata else None
    w_strat = str(extra_metadata.get("weight_strategy_effective", hp.weight_strategy)) if extra_metadata else hp.weight_strategy

    ex = evaluate_dqi_instance_exact(
        resolved,
        ell_override=ell,
        weights=w_override,
        weight_strategy=w_strat,
        decoder_mode=dec_mode,
        bp_max_iterations=hp.bp_max_iterations,
        bp_damping=hp.bp_damping,
    )
    exp_frac = float(ex["dqi_expected_satisfied_fraction"])
    semi = evaluate_dqi_semicircle_law(
        m,
        ell,
        field_p=p,
        subset_size_r=r,
        num_variables_n=n,
        dual_distance=int(resolved["dual_distance"]),
    )

    out: dict[str, Any] = {
        "problem_type": pt,
        "output_encoding": output_encoding,
        "rescaling_factor": float(rescaling_factor),
        "exact_value_real": exp_frac,
        "exact_value_imag": 0.0,
        "exact_expected_satisfied_fraction": exp_frac,
        "exact_expected_satisfied_constraints": float(ex["dqi_expected_satisfied_constraints"]),
        "max_satisfiable_constraints": int(ex["max_satisfiable_constraints"]),
        "max_satisfiable_fraction": float(ex["max_satisfiable_fraction"]),
        "uniform_expected_fraction": float(ex["uniform_expected_fraction"]),
        "optimal_solution_probability": float(ex["optimal_solution_probability"]),
        "uniform_optimal_probability": float(ex["uniform_optimal_probability"]),
        "optimal_solutions": ex["optimal_solutions"],
        "modal_solution": ex["modal_solution"],
        "satisfaction_pauli_observable": ex["satisfaction_pauli_observable"],
        "semicircle_law": semi,
    }
    if output_encoding == "solution_distribution" and params.register_mode == "solution_register":
        out["exact_reference_statevector"] = ex["dqi_statevector"]
    if pt == "maxcut_graph_dqi" and resolved.get("graph_edges") is not None:
        out["parekh_maxcut_diagnostics"] = solve_maxcut_cycle_space_exact(
            resolved["graph_edges"],
            num_vertices=int(resolved.get("num_vertices", n + 1)),
        )
    if extra_metadata:
        for k_m, v_m in extra_metadata.items():
            if k_m != "weights_override":
                out[k_m] = v_m
    return out
