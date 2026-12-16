"""Shared algebraic, Ryser matrix-permanent, Clements optical beam-splitter decomposition,
Porter–Thomas / Linear XEB, Forrelation Walsh–Hadamard, and Log-Concave Boltzmann primitives
for *Probabilistic Sampling* (`probabilistic_sampling`).
"""

from __future__ import annotations

import cmath
import itertools
import math
from typing import Any, Sequence
import numpy as np

from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
    ProbabilisticSamplingHyperparams,
    ProbabilisticSamplingParams,
    evaluate_shepherd_bremner_matroid_bias,
    resolve_probabilistic_sampling_specification,
)


# ===========================================================================
# 1. Ryser Matrix Permanent, Hafnian & Clements Beam-Splitter Decomposition
# ===========================================================================


def ryser_permanent(matrix: np.ndarray) -> complex:
    """Compute the exact matrix permanent $\\mathrm{Perm}(A) = \\sum_{\\sigma \\in S_N} \\prod_{i=1}^N A_{i, \\sigma(i)}$
    in $\\mathcal{O}(N 2^N)$ operations using **Ryser's inclusion–exclusion formula** with Gray-code stepping
    [Ryser (1963); Aaronson & Arkhipov (2011) [Zoo #473]].
    """
    a = np.asarray(matrix, dtype=complex)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"ryser_permanent requires a square matrix, got shape {a.shape}.")
    n = int(a.shape[0])
    if n == 0:
        return 1.0 + 0.0j
    if n == 1:
        return complex(a[0, 0])

    row_comb = np.zeros(n, dtype=complex)
    total = 0.0 + 0.0j
    prev_gray = 0
    sign = 1
    for step in range(1, 1 << n):
        gray = step ^ (step >> 1)
        diff = gray ^ prev_gray
        col = diff.bit_length() - 1
        if gray > prev_gray:
            row_comb += a[:, col]
        else:
            row_comb -= a[:, col]
        sign = -sign
        total += sign * complex(np.prod(row_comb))
        prev_gray = gray
    return ((-1) ** n) * total


def decompose_unitary_clements_beamsplitters(unitary: np.ndarray) -> dict[str, Any]:
    """Decompose an $m$-mode passive linear-optical interferometer $U \\in \\mathrm{U}(m)$ into at most
    $m(m-1)/2$ nearest-neighbor two-mode Givens / Mach–Zehnder beam splitters $T_{p, p+1}(\\theta, \\phi)$
    and an output single-mode phase screen $D = \\mathrm{diag}(e^{i \\delta_0}, \\dots, e^{i \\delta_{m-1}})$
    such that $U = D \\prod_{(p, q, \\theta, \\phi)} T_{p, q}^\\dagger(\\theta, \\phi)$ [Reck et al. (1994);
    Clements et al. (2016)].
    """
    u_work = np.asarray(unitary, dtype=complex).copy()
    m = int(u_work.shape[0])
    gates: list[tuple[int, int, float, float]] = []

    # Nullify strictly lower-triangular entries column-by-column via right/left Givens rotations
    for col in range(m - 1):
        for row in range(m - 1, col, -1):
            a_val = u_work[row - 1, col]
            b_val = u_work[row, col]
            if abs(b_val) <= 1e-15:
                continue
            theta = math.atan2(abs(b_val), abs(a_val))
            phi = cmath.phase(a_val) - cmath.phase(b_val) if abs(a_val) > 1e-15 else -cmath.phase(b_val)
            # Givens rotation G rows (row-1, row) zeroing u_work[row, col]:
            c = math.cos(theta)
            s = math.sin(theta)
            ep = cmath.exp(1j * phi)
            g_2x2 = np.array([[c, s * ep], [-s * ep.conjugate(), c]], dtype=complex)
            u_work[[row - 1, row], :] = g_2x2 @ u_work[[row - 1, row], :]
            gates.append((row - 1, row, float(theta), float(phi)))

    diag_phases = [float(cmath.phase(u_work[i, i])) for i in range(m)]
    # Reconstruct U = prod_{reversed} G^\dagger @ diag(e^{i delta})
    u_rec = np.diag([cmath.exp(1j * ph) for ph in diag_phases])
    for p_mode, q_mode, th, ph in reversed(gates):
        c, s = math.cos(th), math.sin(th)
        ep = cmath.exp(1j * ph)
        g_dag = np.array([[c, -s * ep], [s * ep.conjugate(), c]], dtype=complex)
        u_rec[[p_mode, q_mode], :] = g_dag @ u_rec[[p_mode, q_mode], :]

    rec_err = float(np.linalg.norm(u_rec - unitary))
    return {
        "num_modes": m,
        "beamsplitters": gates,
        "num_beamsplitters": len(gates),
        "output_mode_phases": diag_phases,
        "reconstruction_frobenius_error": rec_err,
    }


def build_symmetric_boson_statevector_big(
    fock_state: Sequence[int],
    qubits_per_boson: int,
) -> np.ndarray:
    """Construct the exact normalized first-quantized symmetric bosonic state
    $|\\Psi_{\\mathrm{sym}}(T)\\rangle = \\frac{1}{\\sqrt{|\\mathcal{P}(T)|}} \\sum_{(i_1, \\dots, i_N) \\in \\mathcal{P}(T)} |i_1\\rangle \\otimes \\dots \\otimes |i_N\\rangle$
    in big-endian $N \\cdot q_m$-qubit computational basis [Moylett, Linden & Turner (2017)].
    """
    occ = [int(c) for c in fock_state]
    n_bos = sum(occ)
    rad = 1 << int(qubits_per_boson)
    dim_tot = rad**n_bos
    base_tuple = [mode_idx for mode_idx, cnt in enumerate(occ) for _ in range(cnt)]
    distinct_perms = sorted(set(itertools.permutations(base_tuple)))
    psi = np.zeros(dim_tot, dtype=complex)
    amp = 1.0 / math.sqrt(float(len(distinct_perms)))
    for tup in distinct_perms:
        idx = 0
        for m_i in tup:
            idx = (idx << qubits_per_boson) | int(m_i)
        psi[idx] = amp
    return psi


def aggregate_qubit_probs_to_fock_distribution(
    probs_big: np.ndarray,
    num_modes: int,
    num_bosons: int,
    qubits_per_boson: int,
) -> dict[str, float]:
    """Map $2^{N q_m}$ particle-register probabilities onto exact $m$-mode Fock state probabilities
    $\\{ \"s_1,...,s_m\" : P(S) \\}$ by histogramming particle mode indices.
    """
    mask = (1 << qubits_per_boson) - 1
    fock_probs: dict[tuple[int, ...], float] = {}
    for idx_flat, pr in enumerate(probs_big):
        p_f = float(pr)
        if p_f <= 0.0:
            continue
        tmp = idx_flat
        modes = [0] * num_bosons
        valid = True
        for b_pos in range(num_bosons - 1, -1, -1):
            m_i = tmp & mask
            if m_i >= num_modes:
                valid = False
                break
            modes[b_pos] = m_i
            tmp >>= qubits_per_boson
        if not valid:
            continue
        hist = [0] * num_modes
        for m_i in modes:
            hist[m_i] += 1
        key_t = tuple(hist)
        fock_probs[key_t] = fock_probs.get(key_t, 0.0) + p_f

    return {",".join(str(x) for x in k): float(v) for k, v in sorted(fock_probs.items())}


def evaluate_boson_sampling_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the exact Aaronson–Arkhipov BosonSampling Fock distribution
    $P_{\\mathrm{BS}}(S \\leftarrow T) = |\\mathrm{Perm}(U_{S,T})|^2 / (\\prod_i s_i! \\prod_j t_j!)$
    across all $\\binom{m + N - 1}{N}$ output Fock configurations via Ryser permanents [Zoo #473].
    """
    u_mat = np.asarray(resolved["interferometer_unitary"], dtype=complex)
    m = int(resolved["num_modes"])
    n_bos = int(resolved["num_bosons"])
    t_in = tuple(int(c) for c in resolved["input_fock_state"])
    s_tgt = tuple(int(c) for c in resolved["target_fock_state"])

    cols_idx = [j for j, cnt in enumerate(t_in) for _ in range(cnt)]
    fact_t = math.prod(math.factorial(c) for c in t_in)

    fock_states = [s for s in itertools.product(range(n_bos + 1), repeat=m) if sum(s) == n_bos]
    fock_dist: dict[str, float] = {}
    collision_free_prob = 0.0
    suppressed_states = 0
    tgt_perm = 0.0 + 0.0j
    tgt_prob = 0.0

    for s_tup in fock_states:
        rows_idx = [i for i, cnt in enumerate(s_tup) for _ in range(cnt)]
        sub_u = u_mat[np.ix_(rows_idx, cols_idx)]
        perm_v = ryser_permanent(sub_u)
        denom = math.prod(math.factorial(c) for c in s_tup) * fact_t
        pr = float((abs(perm_v) ** 2) / denom)
        key_s = ",".join(str(x) for x in s_tup)
        fock_dist[key_s] = pr
        if max(s_tup) <= 1:
            collision_free_prob += pr
        if pr <= 1e-13:
            suppressed_states += 1
        if s_tup == s_tgt:
            tgt_perm = perm_v
            tgt_prob = pr

    clements = decompose_unitary_clements_beamsplitters(u_mat)
    total_prob = float(sum(fock_dist.values()))
    return {
        "num_fock_outcomes": len(fock_states),
        "fock_distribution": fock_dist,
        "unitarity_probability_sum": total_prob,
        "unitarity_verified": bool(abs(total_prob - 1.0) <= 1e-10),
        "collision_free_probability": float(collision_free_prob),
        "num_destructive_suppressed_fock_states": suppressed_states,
        "input_fock_state": list(t_in),
        "target_fock_state": list(s_tgt),
        "target_permanent_real": float(tgt_perm.real),
        "target_permanent_imag": float(tgt_perm.imag),
        "target_permanent_abs": float(abs(tgt_perm)),
        "target_fock_probability": float(tgt_prob),
        "clements_num_beamsplitters": clements["num_beamsplitters"],
        "clements_reconstruction_error": clements["reconstruction_frobenius_error"],
    }


# ===========================================================================
# 2. Statistical Diagnostics: TVD, Linear XEB, Porter–Thomas & Collision Entropy
# ===========================================================================


def compute_linear_xeb(
    empirical_probs: np.ndarray,
    ideal_probs: np.ndarray,
) -> float:
    """Compute **Linear Cross-Entropy Benchmarking** fidelity
    $$\\mathcal{F}_{\\mathrm{XEB}}(q, p_{\\mathrm{ideal}}) = 2^n \\sum_{x=0}^{2^n - 1} q(x)\\, p_{\\mathrm{ideal}}(x) - 1$$
    [Boixo et al., *Nature Physics* 14, 595 (2018); Arute et al., *Nature* 574, 505 (2019)].
    Equals $0$ identically for the uniform distribution $q(x) = 2^{-n}$ and $\\approx 1$ for Porter–Thomas states.
    """
    q = np.asarray(empirical_probs, dtype=float).reshape(-1)
    p = np.asarray(ideal_probs, dtype=float).reshape(-1)
    dim = float(len(p))
    return float(dim * float(np.dot(q, p)) - 1.0)


def compute_total_variation_distance(
    empirical_probs: np.ndarray,
    ideal_probs: np.ndarray,
) -> float:
    """Compute Total Variation Distance $\\mathrm{TVD}(q, p) = \\frac{1}{2} \\|q - p\\|_1 = \\frac{1}{2} \\sum_x |q(x) - p(x)|$."""
    q = np.asarray(empirical_probs, dtype=float).reshape(-1)
    p = np.asarray(ideal_probs, dtype=float).reshape(-1)
    return float(0.5 * np.sum(np.abs(q - p)))


def compute_distribution_diagnostics(
    empirical_probs: np.ndarray,
    ideal_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute TVD, Linear XEB, classical Bhattacharyya fidelity, collision probability,
    Rényi-2 collision entropy, Shannon entropy, and anticoncentration fraction ($p(x) \\ge 1 / (2 \\cdot 2^n)$).
    """
    q = np.maximum(0.0, np.asarray(empirical_probs, dtype=float).reshape(-1))
    p = np.maximum(0.0, np.asarray(ideal_probs, dtype=float).reshape(-1))
    if np.sum(q) > 1e-15:
        q = q / float(np.sum(q))
    if np.sum(p) > 1e-15:
        p = p / float(np.sum(p))
    dim = len(p)
    tvd = compute_total_variation_distance(q, p)
    xeb = compute_linear_xeb(q, p)
    ideal_self_xeb = compute_linear_xeb(p, p)
    bhatt = float(np.sum(np.sqrt(q * p)) ** 2)
    coll_prob = float(np.sum(q * q))
    renyi2 = float(-math.log2(max(1e-30, coll_prob)))
    nz_q = q[q > 1e-30]
    shannon = float(-np.sum(nz_q * np.log2(nz_q)))
    anticonc_frac = float(np.mean(p >= (0.5 / float(dim))))
    return {
        "total_variation_distance": tvd,
        "linear_xeb": xeb,
        "ideal_self_linear_xeb": ideal_self_xeb,
        "classical_bhattacharyya_fidelity": bhatt,
        "collision_probability": coll_prob,
        "collision_entropy_bits": renyi2,
        "shannon_entropy_bits": shannon,
        "anticoncentration_fraction_half_mean": anticonc_frac,
    }


# ===========================================================================
# 3. Exact IQP, Brickwork RCS, Forrelation & Log-Concave Reference Evaluators
# ===========================================================================


def _fwht_inplace(vec: np.ndarray) -> np.ndarray:
    """Normalized unitary Fast Walsh–Hadamard Transform $H^{\\otimes n} |\\psi\\rangle$ in $O(n 2^n)$."""
    out = np.asarray(vec, dtype=complex).copy()
    dim = len(out)
    h = 1
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    while h < dim:
        for i in range(0, dim, h * 2):
            x = out[i : i + h].copy()
            y = out[i + h : i + 2 * h].copy()
            out[i : i + h] = (x + y) * inv_sqrt2
            out[i + h : i + 2 * h] = (x - y) * inv_sqrt2
        h *= 2
    return out


def evaluate_iqp_distribution_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Compute exact $n$-qubit IQP statevector $|\\psi_{\\mathrm{IQP}}\\rangle$, Born probabilities $p(y)$,
    and target amplitude via $O(n 2^n)$ Fast Walsh–Hadamard Transform [Shepherd & Bremner, Zoo #474].
    """
    n = int(resolved["num_qubits"])
    dim = 1 << n
    dt = resolved["distribution_type"]
    xs = np.array([[(u >> (n - 1 - j)) & 1 for j in range(n)] for u in range(dim)], dtype=int)

    if dt == "iqp_x_program":
        p_mat = np.asarray(resolved["x_program_matrix"], dtype=int) % 2
        th = float(resolved["theta"])
        phases = np.zeros(dim, dtype=float)
        for r_idx in range(p_mat.shape[0]):
            par = (xs @ p_mat[r_idx]) % 2
            phases += th * (1.0 - 2.0 * par)
        diag_u = np.exp(1j * phases)
    else:
        th_scale = float(resolved["theta"]) if resolved.get("has_explicit_theta_override") else 1.0
        phases = np.zeros(dim, dtype=float)
        loc_ph = resolved["local_phases"]
        for j in range(n):
            if abs(loc_ph[j]) > 1e-15:
                phases += (th_scale * float(loc_ph[j])) * xs[:, j]
        for u_i, v_i, gamma in resolved["ising_edges"]:
            phases += (th_scale * float(gamma)) * (xs[:, u_i] * xs[:, v_i])
        diag_u = np.exp(1j * phases)

    psi = _fwht_inplace(diag_u / (2.0 ** (0.5 * n)))
    probs = np.abs(psi) ** 2

    b_str = str(resolved.get("target_bitstring", "0" * n))
    tgt_idx = int(b_str, 2) if len(b_str) == n else 0
    tgt_amp = complex(psi[tgt_idx])

    secret_bias = 0.5
    secret_zs = 0.0
    if resolved.get("secret_vector") is not None:
        s_vec = np.asarray(resolved["secret_vector"], dtype=int) % 2
        s_par = (xs @ s_vec) % 2
        secret_bias = float(np.sum(probs[s_par == 0]))
        secret_zs = float(np.sum(probs * (1.0 - 2.0 * s_par)))

    return {
        "statevector": psi,
        "diagonal_unitary": diag_u,
        "probabilities": probs,
        "target_index": tgt_idx,
        "target_amplitude_real": float(tgt_amp.real),
        "target_amplitude_imag": float(tgt_amp.imag),
        "target_probability": float(probs[tgt_idx]),
        "secret_bias_prob_zero": secret_bias,
        "secret_expected_z_parity": secret_zs,
    }


def generate_boixo_rcs_layer_schedule(num_qubits: int, depth: int, seed: int = 2019) -> list[dict[str, Any]]:
    """Generate a deterministic Boixo–Arute brickwork Random Circuit Sampling gate schedule:
    - Layer 0: Hadamard wall $H^{\\otimes n}$.
    - Layers $d = 1, \\dots, D$: non-repeating 1Q gates chosen from $\\{\\sqrt{X}, \\sqrt{Y}, T\\}$
      followed by staggered nearest-neighbor `CZ` entanglers (`(0,1), (2,3), ...` on odd layers,
      `(1,2), (3,4), ...` on even layers) [Boixo et al., *Nature Physics* 14, 595 (2018)].
    """
    rng = np.random.default_rng(int(seed))
    choices = ("sx", "sy", "t")
    prev_gate = [""] * num_qubits
    layers: list[dict[str, Any]] = []
    for layer_idx in range(int(depth)):
        one_q: list[tuple[int, str]] = []
        for q in range(num_qubits):
            if layer_idx == 0:
                one_q.append((q, "h"))
                prev_gate[q] = "h"
            else:
                valid = [g for g in choices if g != prev_gate[q]]
                picked = str(valid[int(rng.integers(0, len(valid)))])
                one_q.append((q, picked))
                prev_gate[q] = picked
        offset = layer_idx % 2
        cz_pairs = [(q, q + 1) for q in range(offset, num_qubits - 1, 2)]
        layers.append({"one_qubit": one_q, "cz_pairs": cz_pairs})
    return layers


def evaluate_rcs_distribution_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Simulate the exact $n$-qubit Boixo–Arute brickwork RCS statevector and output distribution."""
    n = int(resolved["num_qubits"])
    d_c = int(resolved["circuit_depth"])
    sd = int(resolved["seed"])
    layers = generate_boixo_rcs_layer_schedule(n, d_c, sd)

    h_g = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    # RX(pi/2) = exp(-i pi/4 X), RY(pi/2) = exp(-i pi/4 Y), T = diag(1, exp(i pi/4))
    c4 = math.cos(math.pi / 4.0)
    s4 = math.sin(math.pi / 4.0)
    rx_pi2 = np.array([[c4, -1j * s4], [-1j * s4, c4]], dtype=complex)
    ry_pi2 = np.array([[c4, -s4], [s4, c4]], dtype=complex)
    t_g = np.array([[1.0, 0.0], [0.0, cmath.exp(1j * math.pi / 4.0)]], dtype=complex)
    gate_map = {"h": h_g, "sx": rx_pi2, "sy": ry_pi2, "t": t_g}

    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1.0 + 0.0j

    for lyr in layers:
        for q, gname in lyr["one_qubit"]:
            mat = gate_map[gname]
            psi = np.moveaxis(np.tensordot(mat, psi, axes=([1], [q])), 0, q)
        for q0, q1 in lyr["cz_pairs"]:
            slc: list[Any] = [slice(None)] * n
            slc[q0] = 1
            slc[q1] = 1
            psi[tuple(slc)] *= -1.0

    psi_flat = psi.reshape(-1)
    probs = np.abs(psi_flat) ** 2
    b_str = str(resolved.get("target_bitstring", "0" * n))
    tgt_idx = int(b_str, 2) if len(b_str) == n else 0
    return {
        "statevector": psi_flat,
        "probabilities": probs,
        "target_index": tgt_idx,
        "target_probability": float(probs[tgt_idx]),
    }


def evaluate_forrelation_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exact Aaronson–Ambainis Forrelation $\\Phi(f, g) = 2^{-3n/2} \\sum_{x, y} f(x)(-1)^{x \\cdot y} g(y)$
    and 3-Hadamard Fourier sampling distribution $|\\psi_{\\mathrm{forr}}\\rangle = H^{\\otimes n} U_g H^{\\otimes n} U_f H^{\\otimes n} |0^n\\rangle$
    [Aaronson & Ambainis, *SICOMP* 47, 982 (2015)].
    """
    n = int(resolved["num_qubits"])
    f_vec = np.asarray(resolved["oracle_f_phases"], dtype=complex)
    g_vec = np.asarray(resolved["oracle_g_phases"], dtype=complex)
    dim = 1 << n

    psi0 = np.ones(dim, dtype=complex) / math.sqrt(float(dim))
    f_hat = _fwht_inplace(f_vec * psi0)  # amplitude_y = 2^{-n} sum_x (-1)^{x.y} f(x)
    psi_out = _fwht_inplace(g_vec * f_hat)
    probs = np.abs(psi_out) ** 2
    phi_fg = float(psi_out[0].real)

    # Check Walsh-Hadamard bentness: |2^{-n/2} sum_x (-1)^{x.y} f(x)| == 1 for all y iff |f_hat[y]| == 2^{-n/2}
    is_bent = bool(np.allclose(np.abs(f_hat), 1.0 / math.sqrt(float(dim)), atol=1e-11))
    return {
        "forrelation_phi": phi_fg,
        "forrelation_abs": abs(phi_fg),
        "forrelation_sign": 1 if phi_fg >= 0.0 else -1,
        "zero_bitstring_probability": float(probs[0]),
        "satisfies_yes_promise": bool(abs(phi_fg) >= 0.6 - 1e-12),
        "satisfies_no_promise": bool(abs(phi_fg) <= 0.05 + 1e-12),
        "is_bent_oracle_f": is_bent,
        "statevector": psi_out,
        "probabilities": probs,
    }


def evaluate_log_concave_potential_grid(resolved: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Evaluate strongly convex potential $f(x_u)$ on the $d$-dimensional cell-centered grid
    $[-R, R]^d$ with $2^b$ points per coordinate ($2^{d b}$ grid points total).
    """
    d = int(resolved["dimension_d"])
    b = int(resolved["bits_per_dim"])
    r_box = float(resolved["box_radius"])
    m_pts = 1 << b
    step_h = (2.0 * r_box) / float(m_pts)
    axis_1d = -r_box + (np.arange(m_pts, dtype=float) + 0.5) * step_h
    axes = [axis_1d.copy() for _ in range(d)]

    grids = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([g.reshape(-1) for g in grids], axis=1)  # shape (2^{d*b}, d)

    pot_kind = resolved["potential_kind"]
    if pot_kind == "bayesian_logistic":
        alpha = float(resolved["strong_convexity_alpha"])
        x0 = coords[:, 0]
        f_vals = 0.5 * alpha * (x0**2)
        for feat_w, lbl_y in resolved["logistic_features"]:
            z_arg = -float(lbl_y) * float(feat_w) * x0
            f_vals += np.where(z_arg > 30.0, z_arg, np.log1p(np.exp(np.minimum(z_arg, 30.0))))
    else:
        mu = np.asarray(resolved["mean_vector"], dtype=float)
        diff = coords - mu[None, :]
        if resolved.get("precision_matrix") is not None:
            q_mat = np.asarray(resolved["precision_matrix"], dtype=float)
            f_vals = 0.5 * np.einsum("ui,ij,uj->u", diff, q_mat, diff)
        else:
            alpha = float(resolved["strong_convexity_alpha"])
            lip_l = float(resolved["smoothness_l"])
            diag_q = np.linspace(alpha, lip_l, d)
            f_vals = 0.5 * np.sum((diff**2) * diag_q[None, :], axis=1)

    return f_vals, coords, axes


def evaluate_log_concave_exact(resolved: dict[str, Any]) -> dict[str, Any]:
    """Evaluate exact discretized log-concave Boltzmann distribution $\\pi_f(x_u) = e^{-f(x_u)} / Z_f$,
    qsample state $|\\pi_f\\rangle = Z_f^{-1/2} \\sum_u e^{-f(x_u)/2} |u\\rangle$, discrete normalizing constant $Z_f$,
    Riemann integral $\\int e^{-f(x)} dx \\approx h^d Z_f$, mean $\\mathbb{E}_{\\pi}[x]$, and expected energy
    [Childs, Li, Liu, Wang & Zhang (2022) [Zoo #475]].
    """
    f_vals, coords, _ = evaluate_log_concave_potential_grid(resolved)
    d = int(resolved["dimension_d"])
    b = int(resolved["bits_per_dim"])
    r_box = float(resolved["box_radius"])
    step_h = (2.0 * r_box) / float(1 << b)

    f_min = float(np.min(f_vals))
    shifted_weights = np.exp(-(f_vals - f_min))
    z_shifted = float(np.sum(shifted_weights))
    z_discrete = float(math.exp(-f_min) * z_shifted)
    z_integral_est = float((step_h**d) * z_discrete)

    probs = shifted_weights / z_shifted
    qsample_sv = np.sqrt(probs).astype(complex)
    mean_est = [float(v) for v in (probs @ coords)]
    mean_f = float(np.dot(probs, f_vals))

    return {
        "f_min": f_min,
        "normalizing_constant_z": z_discrete,
        "continuous_integral_z_est": z_integral_est,
        "grid_cell_volume": float(step_h**d),
        "posterior_mean": mean_est,
        "expected_potential_f": mean_f,
        "qsample_statevector": qsample_sv,
        "probabilities": probs,
        "coordinates": coords,
        "potential_values": f_vals,
    }


def compute_exact_probabilistic_sampling_reference(
    params: ProbabilisticSamplingParams,
    hp: ProbabilisticSamplingHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    rescaling_factor: float = 1.0,
    output_encoding: str = "bitstring_sampling",
) -> dict[str, Any]:
    """Populate exact reference probabilities,permanents, biases, Forrelations, and normalizing
    constants in `CompiledSubroutine.diagnostics` across all 11 synthesis strategies.
    """
    _ = hp
    dt = resolved["distribution_type"]
    diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "distribution_type": dt,
    }
    if resolved.get("parametric_large_scale", False):
        return diag

    if dt in ("iqp_x_program", "iqp_ising"):
        iqp = evaluate_iqp_distribution_exact(resolved)
        stats = compute_distribution_diagnostics(iqp["probabilities"], iqp["probabilities"])
        diag.update(
            {
                "exact_probabilities": [float(v) for v in iqp["probabilities"]],
                "exact_target_probability": iqp["target_probability"],
                "exact_target_amplitude_real": iqp["target_amplitude_real"],
                "exact_target_amplitude_imag": iqp["target_amplitude_imag"],
                "exact_self_linear_xeb": stats["ideal_self_linear_xeb"],
                "target_bitstring": resolved["target_bitstring"],
            }
        )
        if resolved.get("secret_vector") is not None:
            s_vec = [int(x) for x in resolved["secret_vector"]]
            diag["secret_vector"] = s_vec
            diag["exact_secret_bias_prob_zero"] = iqp["secret_bias_prob_zero"]
            diag["exact_secret_expected_z_parity"] = iqp["secret_expected_z_parity"]
            if dt == "iqp_x_program":
                matroid = evaluate_shepherd_bremner_matroid_bias(
                    resolved["x_program_matrix"], s_vec, float(resolved["theta"])
                )
                diag["matroid_nullity"] = matroid["matroid_nullity"]
                diag["is_doubly_even_code"] = matroid["is_doubly_even_code"]
        return diag

    if dt == "boson_sampling":
        bs = evaluate_boson_sampling_exact(resolved)
        diag.update(
            {
                "num_modes": int(resolved["num_modes"]),
                "num_bosons": int(resolved["num_bosons"]),
                "qubits_per_boson": int(resolved["qubits_per_boson"]),
                "exact_fock_distribution": bs["fock_distribution"],
                "exact_target_fock_probability": bs["target_fock_probability"],
                "exact_permanent_real": bs["target_permanent_real"],
                "exact_permanent_imag": bs["target_permanent_imag"],
                "exact_permanent_abs": bs["target_permanent_abs"],
                "exact_collision_free_probability": bs["collision_free_probability"],
                "target_fock_key": ",".join(str(x) for x in resolved["target_fock_state"]),
            }
        )
        return diag

    if dt == "forrelation":
        forr = evaluate_forrelation_exact(resolved)
        diag.update(
            {
                "exact_probabilities": [float(v) for v in forr["probabilities"]],
                "exact_forrelation_phi": forr["forrelation_phi"],
                "exact_forrelation_sign": forr["forrelation_sign"],
                "exact_zero_probability": forr["zero_bitstring_probability"],
                "is_bent_oracle_f": forr["is_bent_oracle_f"],
            }
        )
        return diag

    if dt == "log_concave":
        lc = evaluate_log_concave_exact(resolved)
        diag.update(
            {
                "dimension_d": int(resolved["dimension_d"]),
                "bits_per_dim": int(resolved["bits_per_dim"]),
                "box_radius": float(resolved["box_radius"]),
                "exact_probabilities": [float(v) for v in lc["probabilities"]],
                "exact_normalizing_constant_z": lc["normalizing_constant_z"],
                "exact_continuous_integral_z": lc["continuous_integral_z_est"],
                "exact_posterior_mean": lc["posterior_mean"],
                "exact_expected_potential_f": lc["expected_potential_f"],
                "f_min": lc["f_min"],
            }
        )
        return diag

    # Random Circuit Sampling
    rcs = evaluate_rcs_distribution_exact(resolved)
    stats_r = compute_distribution_diagnostics(rcs["probabilities"], rcs["probabilities"])
    diag.update(
        {
            "exact_probabilities": [float(v) for v in rcs["probabilities"]],
            "exact_target_probability": rcs["target_probability"],
            "exact_self_linear_xeb": stats_r["ideal_self_linear_xeb"],
            "target_bitstring": resolved["target_bitstring"],
        }
    )
    return diag
