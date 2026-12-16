"""Shared combinatorial string-rewriting matrix builders, Thue monoid word-problem BFS,
Janzing–Wocjan promise diagnostics, random-walk / Laplacian generators, central-difference
Cauchy weights, and exact reference evaluators for *String Rewriting* (`string_rewriting`).
"""

from __future__ import annotations

from collections import deque
import itertools
import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg

from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
    StringRewritingHyperparams,
    StringRewritingParams,
    evaluate_cyk_cfg_derivations,
    resolve_string_rewriting_specification,
)


def encode_string_to_basis_index(
    s: str,
    alphabet: Sequence[str],
    qubits_per_symbol: int,
) -> int:
    """Encode string $s \\in \\Sigma^L$ into big-endian $n$-qubit computational basis integer ($n = L q_{\\mathrm{sym}}$)."""
    char_map = {ch: i for i, ch in enumerate(alphabet)}
    idx = 0
    for ch in s:
        if ch not in char_map:
            raise ValueError(f"Character '{ch}' in '{s}' is not in alphabet {list(alphabet)}.")
        idx = (idx << qubits_per_symbol) | char_map[ch]
    return int(idx)


def decode_basis_index_to_string(
    index: int,
    string_length_l: int,
    alphabet: Sequence[str],
    qubits_per_symbol: int,
) -> str | None:
    """Decode an $n$-qubit computational basis integer back into $s \\in \\Sigma^L$ (or ``None`` if any slot is out of range)."""
    mask = (1 << qubits_per_symbol) - 1
    chars: list[str] = []
    cur = int(index)
    for _ in range(string_length_l):
        code = cur & mask
        if code >= len(alphabet):
            return None
        chars.append(str(alphabet[code]))
        cur >>= qubits_per_symbol
    chars.reverse()
    return "".join(chars)


def compute_thue_congruence_component(
    source_string: str,
    resolved: dict[str, Any],
    *,
    max_states: int = 2048,
) -> dict[str, Any]:
    """Explore the reachable monoid / Thue congruence component from ``source_string`` via BFS,
    returning congruence class size and exact geodesic (minimum-step) distances to ``target_string``
    and ``compare_string``.
    """
    L = int(resolved["string_length_l"])
    rules: list[tuple[str, str, complex]] = list(resolved["rules"])
    symmetric = bool(resolved["symmetric"])
    boundary = str(resolved["boundary"])

    dist: dict[str, int] = {source_string: 0}
    q: deque[str] = deque([source_string])
    truncated = False

    while q:
        cur = q.popleft()
        d_cur = dist[cur]
        for u, v, w in rules:
            if abs(w) < 1e-15:
                continue
            k = len(u)
            if k > L:
                continue
            max_p = L if (boundary == "periodic" and L > k) else (L - k + 1)
            pairs = [(u, v)] + ([(v, u)] if (symmetric and u != v) else [])
            for pat, rep in pairs:
                for p in range(max_p):
                    if p + k <= L:
                        if cur[p : p + k] == pat:
                            nxt = cur[:p] + rep + cur[p + k :]
                        else:
                            continue
                    else:
                        wrap = (p + k) - L
                        if cur[p:] + cur[:wrap] == pat:
                            nxt_list = list(cur)
                            for off, ch_r in enumerate(rep):
                                nxt_list[(p + off) % L] = ch_r
                            nxt = "".join(nxt_list)
                        else:
                            continue
                    if nxt not in dist:
                        if len(dist) >= max_states:
                            truncated = True
                            break
                        dist[nxt] = d_cur + 1
                        q.append(nxt)
                if truncated:
                    break
            if truncated:
                break
        if truncated:
            break

    t_s = resolved["target_string"]
    tp_s = resolved.get("compare_string")
    return {
        "congruence_class_size": len(dist),
        "bfs_truncated": truncated,
        "target_in_same_congruence_class": t_s in dist,
        "compare_in_same_congruence_class": (tp_s in dist) if tp_s is not None else None,
        "geodesic_distance_to_target": dist.get(t_s),
        "geodesic_distance_to_compare": dist.get(tp_s) if tp_s is not None else None,
    }


def enumerate_combinatorial_rewriting_matrix(
    resolved: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Construct the exact $|\\Sigma|^L \\times |\\Sigma|^L$ transition operator $A_{\\mathcal{R}}$
    on $\\Sigma^L$ where $(A_{\\mathcal{R}})_{y, x}$ sums rule weights over all single-step
    rewritings $x \\xrightarrow{r, p} y$.
    """
    L = int(resolved["string_length_l"])
    alphabet = list(resolved["alphabet"])
    rules: list[tuple[str, str, complex]] = list(resolved["rules"])
    symmetric = bool(resolved["symmetric"])
    boundary = str(resolved["boundary"])

    all_strs = ["".join(p) for p in itertools.product(alphabet, repeat=L)]
    str_to_i = {s: i for i, s in enumerate(all_strs)}
    dim_s = len(all_strs)
    mat = np.zeros((dim_s, dim_s), dtype=complex)

    for x_i, x in enumerate(all_strs):
        for u, v, w in rules:
            k = len(u)
            if k > L:
                continue
            max_p = L if (boundary == "periodic" and L > k) else (L - k + 1)
            for p in range(max_p):
                if p + k <= L:
                    sub = x[p : p + k]
                    if sub == u:
                        y = x[:p] + v + x[p + k :]
                        mat[str_to_i[y], x_i] += complex(w)
                    if symmetric and u != v and sub == v:
                        y = x[:p] + u + x[p + k :]
                        mat[str_to_i[y], x_i] += complex(w).conjugate()
                else:
                    wrap = (p + k) - L
                    sub = x[p:] + x[:wrap]
                    if sub == u:
                        yl = list(x)
                        for off, ch_r in enumerate(v):
                            yl[(p + off) % L] = ch_r
                        mat[str_to_i["".join(yl)], x_i] += complex(w)
                    if symmetric and u != v and sub == v:
                        yl = list(x)
                        for off, ch_r in enumerate(u):
                            yl[(p + off) % L] = ch_r
                        mat[str_to_i["".join(yl)], x_i] += complex(w).conjugate()

    return mat, all_strs, str_to_i


def build_lazy_markov_and_laplacian_matrices(
    adj_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct the symmetric lazy-regularized Markov walk matrix
    $P_{\\mathcal{R}} = I - \\frac{1}{d_{\\max}} \\mathcal{L}_{\\mathcal{R}}$ (doubly stochastic
    on undirected unweighted rewriting graphs!) and graph Laplacian $\\mathcal{L}_{\\mathcal{R}} = D - A_{\\mathcal{R}}$
    [Janzing & Wocjan (2006), Zoo #58, `arXiv:quant-ph/0610235`].
    """
    a_real = np.real(adj_mat)
    abs_deg = np.sum(np.abs(a_real), axis=0)
    d_max = max(1.0, float(np.max(abs_deg)))
    deg_diag = np.diag(np.sum(a_real, axis=0))
    lap = deg_diag - a_real
    # Symmetric regularized random walk: at each step pick 1 of d_max slots; if active rewrite exists, take it, else self-loop!
    p_walk = np.eye(a_real.shape[0], dtype=float) - (lap / d_max)
    return p_walk, lap, d_max


def compute_central_difference_weights(order_m: int, step_dt: float) -> list[tuple[float, complex]]:
    """Compute high-order Vandermonde central finite-difference stencil $\\{(t_\\ell, w_\\ell)\\}$
    satisfying $\\sum_{\\ell=-K}^K w_\\ell e^{-i H t_\\ell} = H^m + \\mathcal{O}(\\delta t^{2K + 1 - m})$.
    """
    m = max(0, int(order_m))
    if m == 0:
        return [(0.0, 1.0 + 0.0j)]
    k_hw = max(3, (m + 1) // 2 + 1)
    grid = np.arange(-k_hw, k_hw + 1, dtype=float)
    n_pts = len(grid)
    v_mat = np.vstack([grid**p for p in range(n_pts)])
    rhs = np.zeros(n_pts, dtype=float)
    rhs[m] = float(math.factorial(m))
    c_tilde = scipy.linalg.solve(v_mat, rhs)
    dt = max(1e-4, float(step_dt))
    times = grid * dt
    weights = ((1.0j**m) / (dt**m)) * c_tilde.astype(complex)
    max_w = float(np.max(np.abs(weights)))
    return [
        (float(t_v), complex(w_v))
        for t_v, w_v in zip(times, weights)
        if abs(w_v) > 1e-13 * max_w
    ]


def evaluate_string_rewriting_exact(
    resolved: dict[str, Any],
    steps: int,
    *,
    growth_base_c: float | None = None,
    promise_gap_eps: float = 0.05,
    walk_time: float = 1.0,
) -> dict[str, Any]:
    """Compute exact combinatorial & spectral quantities for *String Rewriting* (`string_rewriting`)."""
    fam = resolved["grammar_family"]
    pt = str(resolved["problem_type"])
    m = max(0, int(steps))

    if fam == "context_free_grammar" or pt == "cfg_derivation_diff":
        cyk = evaluate_cyk_cfg_derivations(
            resolved["cfg_binary_rules"],
            resolved["cfg_terminal_rules"],
            resolved["target_string"],
            resolved["compare_string"],
            start_symbol=resolved["start_symbol"],
        )
        diff_v = float(cyk["derivation_difference"])
        return {
            **cyk,
            "steps": m,
            "exact_target_real": diff_v,
            "exact_target_imag": 0.0,
            "exact_delta_sign": 1 if diff_v >= 0.0 else -1,
        }

    adj_mat, _, str_to_i = enumerate_combinatorial_rewriting_matrix(resolved)
    s_str = resolved["source_string"]
    t_str = resolved["target_string"]
    tp_str = resolved.get("compare_string")

    i_s = str_to_i[s_str]
    i_t = str_to_i[t_str]
    i_tp = str_to_i[tp_str] if (tp_str is not None and tp_str in str_to_i) else None

    op_norm_2 = float(np.linalg.norm(adj_mat, ord=2))
    delta_trajectory: list[complex] = []
    cur_pow = np.eye(adj_mat.shape[0], dtype=complex)
    for step_p in range(m + 1):
        if step_p > 0:
            cur_pow = cur_pow @ adj_mat
        d_p = cur_pow[i_t, i_s] - (cur_pow[i_tp, i_s] if i_tp is not None else 0.0j)
        delta_trajectory.append(complex(d_p))

    n_st = complex(cur_pow[i_t, i_s])
    n_stp = complex(cur_pow[i_tp, i_s]) if i_tp is not None else 0.0j
    n_return = complex(cur_pow[i_s, i_s])
    delta_m = n_st - n_stp
    closed_trace_norm = complex(np.trace(cur_pow)) / float(adj_mat.shape[0])

    # Janzing-Wocjan [Zoo #59] growth base c: |Delta(n)| <= c^n for all 1 <= n <= m
    min_growth_c = max(
        [abs(delta_trajectory[p]) ** (1.0 / p) for p in range(1, m + 1) if abs(delta_trajectory[p]) > 1e-15],
        default=1.0,
    )
    eff_c = float(growth_base_c) if growth_base_c is not None else max(1.0, op_norm_2, min_growth_c)
    growth_promise_ok = all(
        abs(delta_trajectory[p]) <= (eff_c**p) + 1e-9 for p in range(1, m + 1)
    )
    gap_threshold = float(promise_gap_eps) * (eff_c**m)
    gap_promise_ok = bool(abs(delta_m) >= gap_threshold - 1e-12)

    # Random-walk mixing & continuous-time walk [Janzing & Wocjan, Zoo #58]
    p_walk, lap, d_max = build_lazy_markov_and_laplacian_matrices(adj_mat)
    pm_mat = np.linalg.matrix_power(p_walk, m)
    rw_diff = float(pm_mat[i_t, i_s] - (pm_mat[i_tp, i_s] if i_tp is not None else 0.0))

    ct_mat = scipy.linalg.expm(-float(walk_time) * lap)
    ct_diff = float(ct_mat[i_t, i_s] - (ct_mat[i_tp, i_s] if i_tp is not None else 0.0))

    u_mat = scipy.linalg.expm(-1j * float(walk_time) * adj_mat)
    unitary_diff = complex(u_mat[i_t, i_s] - (u_mat[i_tp, i_s] if i_tp is not None else 0.0j))

    if pt in ("path_difference", "directed_path_difference"):
        target_val = delta_m
    elif pt in ("derivation_count", "directed_derivation"):
        target_val = n_st
    elif pt == "return_count":
        target_val = n_return
    elif pt == "random_walk_mixing_diff":
        target_val = complex(rw_diff, 0.0)
    elif pt == "continuous_time_walk_diff":
        target_val = complex(ct_diff, 0.0)
    elif pt == "unitary_transition_diff":
        target_val = unitary_diff
    elif pt == "closed_loop_trace":
        target_val = closed_trace_norm
    else:
        target_val = delta_m

    return {
        "steps": m,
        "source_string": s_str,
        "target_string": t_str,
        "compare_string": tp_str,
        "spectral_norm_2": op_norm_2,
        "max_rewrite_degree": d_max,
        "derivation_count_target_real": float(n_st.real),
        "derivation_count_target_imag": float(n_st.imag),
        "derivation_count_compare_real": float(n_stp.real),
        "derivation_count_compare_imag": float(n_stp.imag),
        "return_count_source_real": float(n_return.real),
        "path_difference_delta_real": float(delta_m.real),
        "path_difference_delta_imag": float(delta_m.imag),
        "path_difference_sign": 1 if delta_m.real >= 0.0 else -1,
        "delta_trajectory_real": [float(v.real) for v in delta_trajectory],
        "growth_base_c": eff_c,
        "minimum_empirical_growth_base": float(min_growth_c),
        "satisfies_janzing_wocjan_growth_promise": bool(growth_promise_ok),
        "janzing_wocjan_gap_threshold": float(gap_threshold),
        "satisfies_janzing_wocjan_gap_promise": bool(gap_promise_ok),
        "random_walk_mixing_diff": rw_diff,
        "continuous_time_walk_diff": ct_diff,
        "unitary_transition_diff_real": float(unitary_diff.real),
        "unitary_transition_diff_imag": float(unitary_diff.imag),
        "normalized_closed_loop_trace_real": float(closed_trace_norm.real),
        "exact_closed_loop_total_count": float(np.real(np.trace(cur_pow))),
        "exact_target_real": float(target_val.real),
        "exact_target_imag": float(target_val.imag),
        "exact_delta_sign": 1 if target_val.real >= 0.0 else -1,
    }


def compute_exact_string_rewriting_reference(
    params: StringRewritingParams,
    hp: StringRewritingHyperparams,
    *,
    resolved: dict[str, Any],
    steps: int,
    method: str,
    rescaling_factor: float,
    output_encoding: str,
) -> dict[str, Any]:
    """Compute exact reference diagnostics for *String Rewriting* (`string_rewriting`)."""
    fam = resolved["grammar_family"]
    sigma = int(resolved["alphabet_size"])
    L = int(resolved["string_length_l"])
    n_sys = int(resolved["num_system_qubits"])

    base_diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "steps": int(steps),
    }
    if fam != "context_free_grammar" and ((sigma ** min(L, 20)) > 1024 or n_sys > 10):
        return base_diag

    wt = float(params.evaluation_angle) if isinstance(params.evaluation_angle, (int, float)) else float(params.walk_time)
    ex = evaluate_string_rewriting_exact(
        resolved,
        steps,
        growth_base_c=params.growth_base_c,
        promise_gap_eps=params.promise_gap_eps,
        walk_time=wt,
    )
    base_diag.update(ex)
    return base_diag


def reconstruct_delta_from_jw_qpe_probabilities(
    probs: Sequence[float] | np.ndarray,
    *,
    num_phase_bits: int,
    qpe_scale_bound: float,
    steps: int,
    has_probe: bool = True,
    endpoint_scale: float = 1.0,
) -> dict[str, Any]:
    """Decode the uncontrolled Janzing–Wocjan QPE probability vector (`probe`, `phase_bits`)
    into the full derivation-difference trajectory $\\{\\hat{\\Delta}(n)\\}_{n=0}^m$ [Zoo #59, `arXiv:0705.1180`].
    """
    r_bits = int(num_phase_bits)
    n_bins = 1 << r_bits
    p_arr = np.asarray(probs, dtype=float)

    if has_probe:
        p0 = p_arr[:n_bins]
        p1 = p_arr[n_bins : 2 * n_bins]
        signed_weights = float(endpoint_scale) * (p0 - p1)
    else:
        signed_weights = float(endpoint_scale) * p_arr[:n_bins]

    half_bins = 1 << (r_bits - 1)
    lam_grid = np.array(
        [
            2.0 * float(qpe_scale_bound) * ((k / n_bins) if k < half_bins else (k / n_bins - 1.0))
            for k in range(n_bins)
        ],
        dtype=float,
    )
    m_max = max(0, int(steps))
    trajectory = [float(np.dot(signed_weights, lam_grid**p)) for p in range(m_max + 1)]
    return {
        "estimated_delta_trajectory": trajectory,
        "estimated_step_value": float(trajectory[m_max]),
        "qpe_phase_resolution": float(2.0 * qpe_scale_bound / n_bins),
    }

