"""Shared algebraic, $\\mathbb{Z}_q$ Fourier-duality, Normalized Gram–Schmidt Orthogonalization
(NGSO), $\\mathrm{SIS}^\\infty \\leftrightarrow \\mathsf{C|LWE\\rangle}$ dual reductions, Arora–Ge / Gaussian
elimination secret solvers, and Aharonov–Ta-Shma / Regev coset-overlap primitives for
*Lattice Problems by Filtering* (`lattice_problems_by_filtering`).
"""

from __future__ import annotations

import cmath
from itertools import product
import math
from typing import Any, Sequence
import numpy as np

from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import (
    LatticeFilteringHyperparams,
    LatticeFilteringParams,
    resolve_lattice_filtering_specification,
)


# ===========================================================================
# 1. Discrete Fourier Transform over Z_q & Error Amplitude Profiles [Zoo #498]
# ===========================================================================


def build_qft_zq_matrix(modulus_q: int, inverse: bool = False) -> np.ndarray:
    """Return the exact $q \\times q$ unitary Quantum Fourier Transform over $\\mathbb{Z}_q$:
    $$(F_q)_{y, x} = \\frac{1}{\\sqrt{q}} \\exp\\!\\left(\\pm \\frac{2\\pi i x y}{q}\\right).$$
    """
    q = int(modulus_q)
    idx = np.arange(q, dtype=float)
    sign = -1.0 if inverse else 1.0
    grid = np.outer(idx, idx)
    return np.exp(sign * 2j * math.pi * grid / q) / math.sqrt(q)


def embed_qudit_unitary_on_qubits(u_q: np.ndarray) -> tuple[np.ndarray, int]:
    """Embed a $q \\times q$ unitary $U_q$ into $2^b \\times 2^b$ ($b = \\lceil \\log_2 q \\rceil$) by
    acting identically on computational basis states $|k\\rangle$ for $q \\le k < 2^b$.
    """
    q = int(u_q.shape[0])
    b_bits = max(1, int(math.ceil(math.log2(max(2, q)))))
    dim = 1 << b_bits
    u_pad = np.eye(dim, dtype=complex)
    u_pad[:q, :q] = np.asarray(u_q, dtype=complex)
    return u_pad, b_bits


def build_error_amplitude_profile(
    modulus_q: int,
    *,
    error_profile: str = "bounded_uniform",
    bound_b: int = 1,
    laplace_scale: float = 1.0,
    gaussian_width: float = 1.15,
    edcp_gap_c: int = 1,
) -> dict[str, Any]:
    """Construct a normalized $\\mathbb{Z}_q$ error amplitude vector $f \\in \\mathbb{C}^q$ ($\\|f\\|_2 = 1$)
    and its $\\mathrm{DFT}_q$ $\\widehat{f} = F_q f$ across all CLZ22 / Regev regimes.
    """
    q = int(modulus_q)
    ep = str(error_profile).lower().strip()
    fq = build_qft_zq_matrix(q)

    raw = np.zeros(q, dtype=complex)
    support: list[int] = []

    if ep in ("bounded_uniform", "dual_bounded_uniform"):
        b_eff = min(max(0, int(bound_b)), (q - 1) // 2)
        for e in range(-b_eff, b_eff + 1):
            idx = e % q
            raw[idx] = 1.0
            support.append(idx)
        raw /= np.linalg.norm(raw)
        if ep == "dual_bounded_uniform":
            # Error state amplitude is g = F_q f_box, so F_q^dagger g == f_box has rank 2B + 1!
            amps = fq @ raw
        else:
            amps = raw
    elif ep in ("binary_01", "dual_binary_01"):
        for idx in (0, 1 % q):
            raw[idx] = 1.0
            if idx not in support:
                support.append(idx)
        raw /= np.linalg.norm(raw)
        amps = (fq @ raw) if ep == "dual_binary_01" else raw
    elif ep == "edcp_truncated_uniform":
        c_eff = max(1, min(q - 1, int(edcp_gap_c)))
        for j in range(q - c_eff):
            raw[j] = 1.0
            support.append(j)
        amps = raw / np.linalg.norm(raw)
    elif ep == "laplace":
        sig = max(1e-3, float(laplace_scale))
        for x in range(q):
            dist_q = min(x, q - x)
            raw[x] = math.exp(-dist_q / sig)
            support.append(x)
        amps = raw / np.linalg.norm(raw)
    elif ep == "discrete_gaussian":
        w = max(1e-3, float(gaussian_width))
        # Periodized discrete Gaussian sum_{k in -2..2} exp(-pi (x + k q)^2 / w^2)
        for x in range(q):
            acc = sum(math.exp(-math.pi * ((x + k * q) / w) ** 2) for k in range(-3, 4))
            raw[x] = acc
            if acc > 1e-14:
                support.append(x)
        amps = raw / np.linalg.norm(raw)
    else:
        raise ValueError(f"Unknown error_profile '{error_profile}'.")

    dft_amps = fq @ amps
    mags = np.abs(dft_amps)
    rank = int(np.sum(mags > 1e-10))
    eta_min = float(np.min(mags))
    eta_nonzero_min = float(np.min(mags[mags > 1e-10])) if rank > 0 else 0.0

    return {
        "modulus_q": q,
        "error_profile": ep,
        "amplitudes": amps,
        "dft_amplitudes": dft_amps,
        "dft_rank": rank,
        "eta_min_dft": eta_min,
        "eta_nonzero_min_dft": eta_nonzero_min,
        "support_indices": support,
    }


# ===========================================================================
# 2. CLZ22 Normalized Gram–Schmidt Orthogonalization (NGSO) Filtering Unitary
# ===========================================================================


def gram_schmidt_filtering_unitary(
    f_amps: Sequence[complex] | np.ndarray,
    shift_y: int = 0,
    *,
    hidden_x: int = 0,
) -> dict[str, Any]:
    """Construct the exact CLZ22 Gram–Schmidt Filtering Unitary
    $$U_y = \\sum_{j=0}^{q-1} |j\\rangle\\langle \\alpha_{y, j}| \\in U(q), \\qquad
      |\\alpha_{y, j}\\rangle = \\widetilde{\\mathrm{GS}}(|\\psi_{y+j \\bmod q}\\rangle) \\quad (0 \\le j < r),$$
    where $|\\psi_x\\rangle = \\sum_{e \\in \\mathbb{Z}_q} f(e)|x + e \\bmod q\\rangle$ and $r = \\mathrm{rank}(\\{|\\psi_x\\rangle\\})$.
    Completes $\\{|\\alpha_{y, j}\\rangle\\}_{j=r}^{q-1}$ to an exact unitary basis of $\\mathbb{C}^q$ when $r < q$.
    """
    f = np.asarray(f_amps, dtype=complex)
    f = f / max(float(np.linalg.norm(f)), 1e-30)
    q = len(f)
    y = int(shift_y) % q
    x_hid = int(hidden_x) % q

    psi_family = [np.roll(f, x) for x in range(q)]

    alphas: list[np.ndarray] = []
    gs_norms: list[float] = []
    for j in range(q):
        vec = psi_family[(y + j) % q].copy()
        for a_prev in alphas:
            vec = vec - np.vdot(a_prev, vec) * a_prev
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-10:
            gs_norms.append(nrm)
            alphas.append(vec / nrm)

    r_rank = len(alphas)
    # Complete orthonormal basis of C^q if r_rank < q (rank-deficient dual bounded-uniform case!)
    if r_rank < q:
        for e_idx in range(q):
            if len(alphas) == q:
                break
            cand = np.zeros(q, dtype=complex)
            cand[e_idx] = 1.0
            for a_prev in alphas:
                cand = cand - np.vdot(a_prev, cand) * a_prev
            c_nrm = float(np.linalg.norm(cand))
            if c_nrm > 1e-10:
                alphas.append(cand / c_nrm)

    u_y = np.vstack([a_vec.conj() for a_vec in alphas])  # row j is <alpha_{y, j}|
    decisive_idx = max(0, r_rank - 1)
    decisive_norm = float(gs_norms[decisive_idx]) if gs_norms else 1.0

    # Verify zero-false-positive filtering across ALL x in Z_q!
    zero_fp_ok = True
    excluded_by_outcome: dict[int, list[int]] = {0: []}
    for k in range(1, r_rank):
        excluded_by_outcome[k] = [(y + t) % q for t in range(k)]
    for k in range(r_rank, q):
        excluded_by_outcome[k] = list(range(q))

    for x_test in range(q):
        probs_x = np.abs(u_y @ psi_family[x_test]) ** 2
        for k_out in range(1, r_rank):
            if probs_x[k_out] > 1e-12 and x_test in excluded_by_outcome[k_out]:
                zero_fp_ok = False
                break
        if r_rank == q and probs_x[q - 1] > 1e-12 and x_test != (y + q - 1) % q:
            zero_fp_ok = False

    # Verify CLZ22 Lemma GSO norm lower bounds:
    # - Full rank (r == q): ||GS(|psi_{y+q-1}>)||_2 >= eta = min_z |f_hat(z)|
    # - Rank r < q with uniform DFT magnitudes 1/sqrt(r): ||GS(|psi_{y+r-1}>)||_2 >= q / (r^{1.5} * 2^{q - r})
    fq = build_qft_zq_matrix(q)
    f_hat = fq @ f
    eta_val = float(np.min(np.abs(f_hat)))
    if r_rank == q:
        norm_lb = eta_val
        norm_bound_ok = bool(decisive_norm >= norm_lb - 1e-11)
    else:
        c_def = q - r_rank
        nz_mags = np.abs(f_hat)[np.abs(f_hat) > 1e-10]
        if len(nz_mags) == r_rank and np.allclose(nz_mags, 1.0 / math.sqrt(r_rank), atol=1e-8):
            norm_lb = float(q / ((r_rank**1.5) * (2.0**c_def)))
            norm_bound_ok = bool(decisive_norm >= norm_lb - 1e-11)
        else:
            norm_lb = 0.0
            norm_bound_ok = bool(decisive_norm > 0.0)

    # Single-vector Householder reflection R_y mapping |psi_y> -> e^{i phi} |0>
    psi_y = psi_family[y]
    e0 = np.zeros(q, dtype=complex)
    e0[0] = 1.0
    ov0 = np.vdot(e0, psi_y)
    phase0 = ov0 / abs(ov0) if abs(ov0) > 1e-15 else (1.0 + 0.0j)
    target0 = phase0 * e0
    diff_h = psi_y - target0
    dnrm = float(np.linalg.norm(diff_h))
    if dnrm > 1e-14:
        w_h = diff_h / dnrm
        householder_u = np.eye(q, dtype=complex) - 2.0 * np.outer(w_h, w_h.conj())
    else:
        householder_u = np.eye(q, dtype=complex)
    # Remove phase0 on |0> so R_y |psi_y> == |0> with exact +1 phase!
    householder_u[0, :] *= phase0.conjugate()

    # Exact Parseval identity: E_{y in Z_q}[Pr[M_st(R_y |psi_x>) != 0]] = 1 - sum_z |f_hat(z)|^4
    avg_rej = float(1.0 - np.sum(np.abs(f_hat) ** 4))

    probs_hidden = np.abs(u_y @ psi_family[x_hid]) ** 2
    remaining_candidates_at_decisive = [
        (y + t) % q for t in range(decisive_idx, q)
    ]

    return {
        "modulus_q": q,
        "shift_y": y,
        "hidden_x": x_hid,
        "psi_hidden": psi_family[x_hid],
        "unitary_u_y": u_y,
        "householder_u_y": householder_u,
        "subspace_rank": r_rank,
        "gso_norms": gs_norms,
        "decisive_outcome": decisive_idx,
        "decisive_gso_norm": decisive_norm,
        "clz22_norm_lower_bound": float(norm_lb),
        "clz22_norm_bound_verified": norm_bound_ok,
        "zero_false_positive_verified": zero_fp_ok,
        "excluded_by_outcome": excluded_by_outcome,
        "remaining_candidates_at_decisive": remaining_candidates_at_decisive,
        "outcome_probabilities": [float(p) for p in probs_hidden],
        "decisive_outcome_probability": float(probs_hidden[decisive_idx]),
        "householder_nonzero_probability": float(1.0 - abs(np.vdot(psi_y, psi_family[x_hid])) ** 2),
        "householder_avg_rejection_prob": avg_rej,
    }


# ===========================================================================
# 3. Primal–Dual Lattice QFT Reduction: C|LWE> <-> SIS^infty [Zoo #498, #78]
# ===========================================================================


def verify_primal_dual_lattice_qft(
    matrix_a: Any,
    modulus_q: int,
    *,
    bound_b: int = 1,
    support_mode: str = "symmetric",
) -> dict[str, Any]:
    """Construct the exact $\\mathsf{C|LWE\\rangle}$ superposition
    $$|\\Psi_{\\mathrm{C|LWE\\rangle}}\\rangle \\propto \\sum_{\\mathbf{u} \\in \\mathbb{Z}_q^n} \\bigotimes_{i=1}^m |\\psi_{(\\mathbf{u}^T A)_i}\\rangle$$
    and verify Regev `[78]` / CLZ22 Lemma `SIStoLWEstate` that $(\\mathrm{QFT}_q^\\dagger)^{\\otimes m} |\\Psi_{\\mathrm{C|LWE\\rangle}}\\rangle$
    equals the uniform superposition over all short primal lattice solutions
    $\\mathbf{z} \\in \\Lambda_q^\\perp(A) \\cap \\mathcal{S}_\\beta^m$ ($A \\mathbf{z} \\equiv \\mathbf{0} \\pmod q$).
    """
    q = int(modulus_q)
    a_mat = np.asarray(matrix_a, dtype=int) % q
    if a_mat.ndim == 1:
        a_mat = a_mat[None, :]
    n, m = a_mat.shape

    if support_mode == "binary_01":
        allowed_set = {0, 1 % q}
        ep = "dual_binary_01"
    else:
        b_eff = min(max(0, int(bound_b)), (q - 1) // 2)
        allowed_set = {(e % q) for e in range(-b_eff, b_eff + 1)}
        ep = "dual_bounded_uniform"

    prof = build_error_amplitude_profile(q, error_profile=ep, bound_b=bound_b)
    g_dual = prof["amplitudes"]  # = F_q f_box
    psi_shifts = [np.roll(g_dual, x) for x in range(q)]

    # Enumerate dual rowspace Lambda_q(A) = {u^T A mod q} and primal kernel Lambda_q^\perp(A)
    rowspace_set: set[tuple[int, ...]] = set()
    clwe_tensor = np.zeros([q] * m, dtype=complex)
    for u_tup in product(range(q), repeat=n):
        u_arr = np.asarray(u_tup, dtype=int)
        ua = tuple(int(v) % q for v in (u_arr @ a_mat) % q)
        rowspace_set.add(ua)
        term = psi_shifts[ua[0]]
        for idx_col in range(1, m):
            term = np.multiply.outer(term, psi_shifts[ua[idx_col]])
        clwe_tensor += term

    clwe_norm = float(np.linalg.norm(clwe_tensor))
    clwe_state = clwe_tensor / max(clwe_norm, 1e-30)

    # Apply (F_q^dagger)^{\otimes m} axis by axis
    fq_dag = build_qft_zq_matrix(q, inverse=True)
    primal_state = clwe_state.copy()
    for ax in range(m):
        primal_state = np.tensordot(fq_dag, primal_state, axes=([1], [ax]))
        primal_state = np.moveaxis(primal_state, 0, ax)

    # Enumerate exact primal kernel Lambda_q^\perp(A) and short SIS solutions
    kernel_count = 0
    short_solutions: list[tuple[int, ...]] = []
    nonzero_short_solutions: list[tuple[int, ...]] = []
    ideal_primal = np.zeros([q] * m, dtype=complex)

    for z_tup in product(range(q), repeat=m):
        z_arr = np.asarray(z_tup, dtype=int)
        if np.all((a_mat @ z_arr) % q == 0):
            kernel_count += 1
            if all(zi in allowed_set for zi in z_tup):
                short_solutions.append(z_tup)
                ideal_primal[z_tup] = 1.0
                if any(zi != 0 for zi in z_tup):
                    nonzero_short_solutions.append(z_tup)

    ideal_primal /= max(float(np.linalg.norm(ideal_primal)), 1e-30)
    # Global phase-invariant state fidelity |<ideal | primal>|^2
    fid = float(abs(np.vdot(ideal_primal.ravel(), primal_state.ravel())) ** 2)
    duality_cardinality_ok = (len(rowspace_set) * kernel_count) == (q**m)

    # Convert short solutions to centered signed integers in (-q/2, q/2] for human readability
    centered_nonzero = [
        tuple((zi - q if zi > q // 2 else zi) for zi in sol)
        for sol in nonzero_short_solutions
    ]

    return {
        "dimension_n": n,
        "num_samples_m": m,
        "modulus_q": q,
        "dual_lattice_cardinality": len(rowspace_set),
        "primal_kernel_cardinality": kernel_count,
        "lattice_duality_cardinality_verified": duality_cardinality_ok,
        "num_short_sis_solutions": len(short_solutions),
        "num_nonzero_short_sis_solutions": len(nonzero_short_solutions),
        "short_sis_solutions_mod_q": [list(s) for s in short_solutions],
        "nonzero_short_sis_solutions_signed": [list(s) for s in centered_nonzero],
        "primal_dual_qft_fidelity": fid,
        "primal_dual_qft_exact_match": bool(abs(fid - 1.0) < 1e-11),
        "clwe_tensor": clwe_state,
        "primal_sis_tensor": primal_state,
    }


# ===========================================================================
# 4. Multi-Sample S|LWE> Secret Recovery via CLZ22 Quantum Filtering
# ===========================================================================


def _mod_inverse(a: int, q: int) -> int:
    a_mod = int(a) % q
    if math.gcd(a_mod, q) != 1:
        raise ValueError(f"{a} is not invertible mod {q}.")
    return pow(a_mod, -1, q)


def solve_slwe_secret_by_filtering(
    matrix_a: Any,
    secret_s: Sequence[int],
    modulus_q: int,
    *,
    error_profile: str = "bounded_uniform",
    bound_b: int = 1,
    laplace_scale: float = 1.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute CLZ22's end-to-end $\\mathsf{S|LWE\\rangle}$ quantum filtering solver over $m$ samples
    (Theorem `solvingLWEstate` & Corollary `solvingLWEstate_Buniform`):
    1. For each sample column $\\mathbf{a}_i \\in \\mathbb{Z}_q^n$, draw random filter shift $y_i \\leftarrow \\mathbb{Z}_q$,
       apply $U_{y_i}$ to $|\\psi_{\\langle \\mathbf{a}_i, \\mathbf{s}\\rangle \\bmod q}\\rangle$, and sample outcome $k_i \\in \\{0, \\dots, q-1\\}$.
    2. Every outcome $k_i \\ge 1$ eliminates $k_i$ candidate values with **zero false positives**;
       every decisive outcome $k_i = q - 1$ yields the **exact noiseless linear equation**
       $\\langle \\mathbf{a}_i, \\mathbf{s}\\rangle \\equiv y_i + q - 1 \\pmod q$!
    3. Solve the harvested linear equations via modular Gaussian elimination over $\\mathbb{Z}_q$ (prime $q$).
    """
    q = int(modulus_q)
    a_mat = np.asarray(matrix_a, dtype=int) % q  # shape: n x m
    if a_mat.ndim == 1:
        a_mat = a_mat[:, None]
    n, m = a_mat.shape
    s_true = np.asarray(secret_s, dtype=int) % q

    prof = build_error_amplitude_profile(
        q, error_profile=error_profile, bound_b=bound_b, laplace_scale=laplace_scale
    )
    if prof["dft_rank"] < q:
        raise ValueError(
            f"solve_slwe_secret_by_filtering requires full DFT rank q={q} (got rank={prof['dft_rank']})."
        )
    f_amps = prof["amplitudes"]

    # Precompute GSO unitaries U_y for all y in Z_q
    u_by_y = {
        y: gram_schmidt_filtering_unitary(f_amps, shift_y=y)["unitary_u_y"]
        for y in range(q)
    }
    psi_by_x = {x: np.roll(f_amps, x) for x in range(q)}

    rng = np.random.default_rng(seed)
    eq_rows: list[np.ndarray] = []
    eq_rhs: list[int] = []
    false_exclusions = 0
    total_filtered_candidates = 0

    for idx_m in range(m):
        a_col = a_mat[:, idx_m]
        x_true = int((a_col @ s_true) % q)
        y_i = int(rng.integers(0, q))
        probs = np.abs(u_by_y[y_i] @ psi_by_x[x_true]) ** 2
        probs /= np.sum(probs)
        outcome = int(rng.choice(q, p=probs))
        total_filtered_candidates += outcome

        # Check zero-false-positive guarantee
        excluded = {(y_i + t) % q for t in range(outcome)}
        if x_true in excluded:
            false_exclusions += 1

        if outcome == q - 1:
            eq_rows.append(a_col.copy())
            eq_rhs.append((y_i + q - 1) % q)

    # Modular Gaussian elimination over Z_q (prime q)
    recovered_s: list[int] | None = None
    rank_eq = 0
    if len(eq_rows) > 0:
        aug = np.column_stack([np.vstack(eq_rows) % q, np.asarray(eq_rhs, dtype=int) % q])
        num_r = aug.shape[0]
        piv_row = 0
        piv_cols: list[int] = []
        for col in range(n):
            if piv_row >= num_r:
                break
            found = next(
                (r for r in range(piv_row, num_r) if math.gcd(int(aug[r, col]), q) == 1),
                None,
            )
            if found is None:
                continue
            if found != piv_row:
                aug[[piv_row, found]] = aug[[found, piv_row]]
            inv_p = _mod_inverse(int(aug[piv_row, col]), q)
            aug[piv_row] = (aug[piv_row] * inv_p) % q
            for r in range(num_r):
                if r != piv_row and aug[r, col] % q != 0:
                    aug[r] = (aug[r] - int(aug[r, col]) * aug[piv_row]) % q
            piv_cols.append(col)
            piv_row += 1
        rank_eq = len(piv_cols)
        if rank_eq == n:
            sol = [0] * n
            for r_i, pc in enumerate(piv_cols):
                sol[pc] = int(aug[r_i, n]) % q
            recovered_s = sol

    return {
        "dimension_n": n,
        "num_samples_m": m,
        "modulus_q": q,
        "decisive_equations_collected": len(eq_rows),
        "linear_system_rank": rank_eq,
        "total_filtered_candidates": total_filtered_candidates,
        "false_exclusions": false_exclusions,
        "true_secret": [int(v) for v in s_true],
        "recovered_secret": recovered_s,
        "exact_secret_recovered": recovered_s == [int(v) for v in s_true],
    }


# ===========================================================================
# 5. Regev [78] & Aharonov–Ta-Shma [5] BDD / coGAPSVP Coset Overlap & Duality
# ===========================================================================


def evaluate_bdd_coset_overlap_exact(
    lattice_basis: Any,
    modulus_q: int,
    target_t: Sequence[int],
    *,
    gaussian_width: float = 1.15,
) -> dict[str, Any]:
    """Evaluate the Aharonov–Ta-Shma `[5]` / Regev `[78]` lattice coset-overlap witness
    $$\\langle \\psi_{\\mathcal{L}} | \\psi_{\\mathcal{L} + \\mathbf{t}} \\rangle
      = \\sum_{\\mathbf{y} \\in \\mathbb{Z}_q^n} |\\widehat{\\psi}_{\\mathcal{L}}(\\mathbf{y})|^2 \\exp\\!\\left(\\frac{2\\pi i \\langle \\mathbf{y}, \\mathbf{t}\\rangle}{q}\\right)$$
    and verify exact Poisson / Plancherel primal-dual equivalence over $\\mathbb{Z}_q^n$.
    """
    q = int(modulus_q)
    b_mat = np.asarray(lattice_basis, dtype=int) % q
    if b_mat.ndim == 1:
        b_mat = b_mat[None, :]
    num_gen, n = b_mat.shape
    t_arr = np.asarray(target_t, dtype=int) % q
    if t_arr.size < n:
        t_arr = np.pad(t_arr, (0, n - t_arr.size)) % q
    t_arr = t_arr[:n]

    # Generate all points of L = {u @ B mod q : u in Z_q^{num_gen}} subset Z_q^n
    lat_points: set[tuple[int, ...]] = set()
    for coeffs in product(range(q), repeat=num_gen):
        pt = tuple(int(v) % q for v in (np.asarray(coeffs, dtype=int) @ b_mat) % q)
        lat_points.add(pt)

    # Construct discrete Gaussian superposition centered around L:
    # psi_L(x) propto sum_{v in L} rho_w(x - v mod q)
    w = max(1e-3, float(gaussian_width))
    rho_1d = np.array(
        [sum(math.exp(-math.pi * ((d + k * q) / w) ** 2) for k in range(-3, 4)) for d in range(q)],
        dtype=float,
    )

    psi_l = np.zeros([q] * n, dtype=complex)
    for x_tup in product(range(q), repeat=n):
        acc = 0.0
        for v_tup in lat_points:
            prod_g = 1.0
            for xi, vi in zip(x_tup, v_tup):
                prod_g *= rho_1d[(xi - vi) % q]
            acc += prod_g
        psi_l[x_tup] = acc
    psi_l /= max(float(np.linalg.norm(psi_l)), 1e-30)

    # Shifted coset state |psi_{L + t}>: amplitude at x is psi_L((x - t) mod q)
    psi_lt = psi_l.copy()
    for ax in range(n):
        psi_lt = np.roll(psi_lt, int(t_arr[ax]), axis=ax)

    primal_overlap = complex(np.vdot(psi_l.ravel(), psi_lt.ravel()))

    # Dual QFT state hat_psi_L = QFT_q^{\otimes n} |psi_L>
    fq = build_qft_zq_matrix(q)
    psi_hat = psi_l.copy()
    for ax in range(n):
        psi_hat = np.tensordot(fq, psi_hat, axes=([1], [ax]))
        psi_hat = np.moveaxis(psi_hat, 0, ax)

    # Note: psi_lt[x] = psi_l[x - t], so hat_psi_lt[y] = exp(+2*pi*i <y, t>/q) * hat_psi_l[y],
    # hence <psi_L | psi_{L+t}> = sum_y |hat_psi_L(y)|^2 exp(+2*pi*i <y, t>/q)!
    dual_overlap = 0.0j
    for y_tup in product(range(q), repeat=n):
        yt = sum(yi * int(ti) for yi, ti in zip(y_tup, t_arr)) % q
        dual_overlap += (abs(psi_hat[y_tup]) ** 2) * cmath.exp(2j * math.pi * yt / q)

    # Minimum Lee / torus l_2 distance from t to L
    min_dist = min(
        math.sqrt(sum(min(( int(t_arr[i]) - vi ) % q, (vi - int(t_arr[i])) % q) ** 2 for i, vi in enumerate(v_tup)))
        for v_tup in lat_points
    )

    return {
        "dimension_n": n,
        "modulus_q": q,
        "lattice_cardinality": len(lat_points),
        "target_in_lattice": tuple(int(v) for v in t_arr) in lat_points,
        "torus_distance_to_lattice": float(min_dist),
        "coset_overlap_real": float(primal_overlap.real),
        "coset_overlap_imag": float(primal_overlap.imag),
        "coset_overlap_abs": float(abs(primal_overlap)),
        "dual_fourier_overlap_real": float(dual_overlap.real),
        "dual_fourier_overlap_imag": float(dual_overlap.imag),
        "poisson_duality_verified": bool(abs(primal_overlap - dual_overlap) < 1e-11),
        "psi_lattice": psi_l,
        "psi_shifted_coset": psi_lt,
        "psi_dual_fourier": psi_hat,
    }


def compute_exact_lattice_filtering_reference(
    params: LatticeFilteringParams,
    hp: LatticeFilteringHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_phase: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Compute exact target observables, filtering distributions, SIS kernel probabilities,
    or coset overlaps for `CompiledSubroutine.diagnostics` and Pareto benchmarking.
    """
    pt = str(resolved["problem_type"])
    q = int(resolved["modulus_q"])
    m = int(resolved["num_samples_m"])
    n = int(resolved["dimension_n"])
    ep = str(resolved["error_profile"])

    diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": float(extra_phase.real),
        "phase_factor_imag": float(extra_phase.imag),
    }

    if q > 64 or (pt in ("sis_infty_duality", "clwe_uncomputation") and (q**m) > 1024) or (
        pt == "bdd_coset_overlap" and (q**n) > 1024
    ):
        return diag

    if pt == "bdd_coset_overlap":
        bdd = evaluate_bdd_coset_overlap_exact(
            resolved["lattice_basis"], q, resolved["target_t"], gaussian_width=resolved["gaussian_width"]
        )
        ex_re = float(bdd["coset_overlap_real"])
        ex_im = float(bdd["coset_overlap_imag"])
        diag.update(
            {
                "target_in_lattice": bool(bdd["target_in_lattice"]),
                "torus_distance_to_lattice": float(bdd["torus_distance_to_lattice"]),
                "exact_coset_overlap_real": ex_re,
                "exact_coset_overlap_imag": ex_im,
                "exact_value_real": ex_re,
                "exact_value_imag": ex_im,
                "exact_value_abs": float(bdd["coset_overlap_abs"]),
                "poisson_duality_verified": bool(bdd["poisson_duality_verified"]),
            }
        )
        return diag

    if pt in ("sis_infty_duality", "clwe_uncomputation") and resolved["matrix_a"] is not None:
        supp_mode = "binary_01" if "binary_01" in ep else "symmetric"
        sis = verify_primal_dual_lattice_qft(
            resolved["matrix_a"], q, bound_b=resolved["bound_b"], support_mode=supp_mode
        )
        # Valid SIS mass is 1.0 in noiseless execution!
        b_bits = int(resolved["bits_per_modulus"])
        valid_indices: list[int] = []
        nonzero_indices: list[int] = []
        for sol in sis["short_sis_solutions_mod_q"]:
            flat_idx = 0
            for coord in sol:
                flat_idx = (flat_idx << b_bits) | int(coord)
            valid_indices.append(flat_idx)
            if any(int(c) != 0 for c in sol):
                nonzero_indices.append(flat_idx)

        nonzero_prob = float(len(nonzero_indices) / max(1, len(valid_indices)))
        target_val = 1.0 if pt == "clwe_uncomputation" else nonzero_prob
        diag.update(
            {
                "valid_sis_bitstring_indices": valid_indices,
                "nonzero_sis_bitstring_indices": nonzero_indices,
                "short_sis_solutions_mod_q": sis["short_sis_solutions_mod_q"],
                "nonzero_short_sis_solutions_signed": sis["nonzero_short_sis_solutions_signed"],
                "exact_valid_sis_probability": 1.0,
                "exact_nonzero_sis_probability": nonzero_prob,
                "exact_value_real": float(target_val),
                "exact_value_imag": 0.0,
                "exact_value_abs": float(target_val),
            }
        )
        return diag

    # S|LWE> linear/polynomial filtering or EDCP -> S|LWE>
    eff_ep_1d = "edcp_truncated_uniform" if pt == "edcp_coset_filtering" else ep
    prof = build_error_amplitude_profile(
        q,
        error_profile=eff_ep_1d,
        bound_b=resolved["bound_b"],
        laplace_scale=resolved["laplace_scale"],
        gaussian_width=resolved["gaussian_width"],
        edcp_gap_c=resolved["edcp_gap_c"],
    )
    f_use = prof["dft_amplitudes"] if pt == "edcp_coset_filtering" else prof["amplitudes"]
    gso = gram_schmidt_filtering_unitary(
        f_use,
        shift_y=resolved["filter_shift_y"],
        hidden_x=resolved["hidden_inner_product_x"],
    )

    if method == "householder_single_shot_filter":
        ex_val = float(gso["householder_nonzero_probability"])
    elif pt == "edcp_coset_filtering":
        # Exact average decisive filtering probability across uniform dual coset measurement a in Z_q^n:
        # after QFT_q \otimes QFT_q^{\otimes n}, conditioned on a in Z_q^n, the first register is |psi_{-<a, s> mod q}^{(D_hat)}>!
        s_vec = resolved["secret_s"]
        u_y_edcp = gso["unitary_u_y"]
        dec_idx = int(gso["decisive_outcome"])
        acc_p = 0.0
        for a_tup in product(range(q), repeat=n):
            x_a = (-sum(ai * int(si) for ai, si in zip(a_tup, s_vec))) % q
            psi_xa = np.roll(f_use, x_a)
            acc_p += float(abs(np.vdot(u_y_edcp[dec_idx].conj(), psi_xa)) ** 2)
        ex_val = acc_p / float(q**n)
    else:
        ex_val = float(gso["decisive_outcome_probability"])

    diag.update(
        {
            "gso_subspace_rank": int(gso["subspace_rank"]),
            "decisive_outcome_index": int(gso["decisive_outcome"]),
            "decisive_gso_norm": float(gso["decisive_gso_norm"]),
            "outcome_probabilities": gso["outcome_probabilities"],
            "remaining_candidates_at_decisive": gso["remaining_candidates_at_decisive"],
            "zero_false_positive_verified": bool(gso["zero_false_positive_verified"]),
            "exact_decisive_probability": ex_val,
            "exact_value_real": ex_val,
            "exact_value_imag": 0.0,
            "exact_value_abs": abs(ex_val),
        }
    )
    return diag
