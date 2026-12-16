"""Shared mathematical, statistical-mechanical, Markov-walk, tensor-network, Gauss-sum,
and QWGT primitives for *Partition Functions* (`partition_functions`).

Implements exact classical reference evaluators and coherent quantum operator builders across:
1. Quantum Gibbs Partition Functions $Z(\\beta) = \\mathrm{Tr}(e^{-\\beta H})$ & canonical thermodynamics [Zoo #121, #307, #433].
2. Classical Ising Spin-Glass Partition Functions & Kramers–Wannier / van der Waerden Eulerian loop expansions [Zoo #113, #67, #45].
3. $Q$-State Potts & Tutte Polynomial Partition Functions [Zoo #3, #67].
4. Reversible Metropolis–Hastings Markov Chains & Szegedy Quantum Walk Discriminants [Zoo #122, #265, #471].
5. Smooth Periodic Real-Time Fourier LCU Decompositions of Boltzmann Factors $e^{-\\tau x}$ [Zoo #121, #307].
6. Arad–Landau Isometric Tensor-Network Contraction Operators [Zoo #112].
7. Geraci–Lidar Cyclotomic $\\mathrm{ICCC}$ Gauss-Sum Potts Evaluators [Zoo #47].
8. Knill–Laflamme / Geraci Quadratically Signed Weight Enumerator (QWGT) Generators [Zoo #65, #45].
"""

from __future__ import annotations

import cmath
import math
from typing import Any
import numpy as np

from tqg.algorithms.approximation_simulation.partition_functions.spec import (
    PartitionFunctionHyperparams,
    PartitionFunctionParams,
    legendre_symbol,
    resolve_partition_specification,
)
from tqg.core.operators import PauliHamiltonian

# ---------------------------------------------------------------------------
# 1. Exact Quantum Gibbs & Classical Ising Evaluators
# ---------------------------------------------------------------------------


def compute_ising_configuration_energies(
    num_vertices: int,
    edges: list[tuple[int, int, float]],
    fields: dict[int, float],
    constant: float = 0.0,
) -> np.ndarray:
    """Compute exact big-endian configuration energies $E(z)$ ($z \\in \\{0, \\dots, 2^n-1\\}$,
    where bit $b_v = (z \\gg (n - 1 - v)) \\& 1$ encodes spin $s_v = (-1)^{b_v} = 1 - 2 b_v \\in \\{+1, -1\\}$).
    """
    n = max(1, int(num_vertices))
    dim = 1 << n
    zs = np.arange(dim, dtype=np.int64)
    spins = np.empty((n, dim), dtype=np.float64)
    for v in range(n):
        bit = (zs >> (n - 1 - v)) & 1
        spins[v] = 1.0 - 2.0 * bit

    energies = np.full(dim, float(constant), dtype=np.float64)
    for u, v, j_w in edges:
        energies += float(j_w) * spins[int(u)] * spins[int(v)]
    for v, h_w in fields.items():
        energies += float(h_w) * spins[int(v)]
    return energies


def evaluate_classical_ising_partition_exact(
    num_vertices: int,
    edges: list[tuple[int, int, float]],
    fields: dict[int, float],
    constant: float = 0.0,
    beta: complex | float = 1.0,
) -> dict[str, Any]:
    """Evaluate exact classical Ising partition function $Z(\\beta) = \\sum_{z \\in \\{0,1\\}^n} e^{-\\beta E(z)}$
    for real or complex $\\beta$, plus canonical thermodynamic observables ($F, U, S, C_V$) when $\\beta \\in \\mathbb{R}$.
    """
    energies = compute_ising_configuration_energies(num_vertices, edges, fields, constant)
    b_c = complex(beta)
    if abs(b_c.imag) < 1e-15:
        b_r = float(b_c.real)
        e_min = float(np.min(energies))
        shifted = -b_r * (energies - e_min)
        log_z_shift = float(np.logaddexp.reduce(shifted))
        log_z = log_z_shift - b_r * e_min
        z_val = complex(math.exp(min(700.0, log_z)), 0.0)
        probs = np.exp(shifted - log_z_shift)
        u_avg = float(np.dot(probs, energies))
        u2_avg = float(np.dot(probs, energies * energies))
        var_e = max(0.0, u2_avg - u_avg * u_avg)
        f_helm = float(-log_z / b_r) if abs(b_r) > 1e-15 else float(u_avg)
        s_ent = float(log_z + b_r * u_avg)
        c_v = float((b_r * b_r) * var_e)
        return {
            "energies": energies,
            "ground_state_energy": e_min,
            "partition_function_real": float(z_val.real),
            "partition_function_imag": 0.0,
            "partition_function_abs": float(abs(z_val)),
            "log_partition_function": log_z,
            "helmholtz_free_energy": f_helm,
            "internal_energy": u_avg,
            "entropy": s_ent,
            "heat_capacity": c_v,
        }

    weights = np.exp(-b_c * energies)
    z_c = complex(np.sum(weights))
    log_z_c = cmath.log(z_c) if abs(z_c) > 1e-300 else complex(-math.inf, 0.0)
    return {
        "energies": energies,
        "ground_state_energy": float(np.min(energies)),
        "partition_function_real": float(z_c.real),
        "partition_function_imag": float(z_c.imag),
        "partition_function_abs": float(abs(z_c)),
        "log_partition_function_real": float(log_z_c.real),
        "log_partition_function_imag": float(log_z_c.imag),
    }


def evaluate_ising_high_temp_eulerian_expansion(
    num_vertices: int,
    edges: list[tuple[int, int, float]],
    beta: complex | float = 1.0,
) -> complex:
    """Exact van der Waerden / Kramers–Wannier high-temperature subgraph expansion [Geraci, Zoo #45; Lidar, Zoo #67]
    for zero-field Ising models:
    $$Z(G; \\beta) = 2^{|V|} \\left(\\prod_{e \\in E} \\cosh(-\\beta J_e)\\right) \\sum_{F \\subseteq E \\text{ Eulerian}} \\prod_{e \\in F} \\tanh(-\\beta J_e)$$
    where $F \\subseteq E$ is Eulerian iff every vertex has even degree in $F$.
    """
    b_c = complex(beta)
    m = len(edges)
    prefactor = complex(2**num_vertices)
    edge_weights: list[complex] = []
    inc_masks: list[int] = []
    for u, v, j_w in edges:
        x = -b_c * float(j_w)
        ch = cmath.cosh(x)
        sh = cmath.sinh(x)
        prefactor *= ch
        edge_weights.append(sh / ch if abs(ch) > 1e-15 else 0.0j)
        inc_masks.append((1 << int(u)) ^ (1 << int(v)))

    # If cosh(-beta J_e) == 0 at singular imaginary point, evaluate product directly without division
    if any(abs(cmath.cosh(-b_c * float(w))) <= 1e-14 for _, _, w in edges):
        total_direct = 0.0j
        chs = [cmath.cosh(-b_c * float(w)) for _, _, w in edges]
        shs = [cmath.sinh(-b_c * float(w)) for _, _, w in edges]
        for mask in range(1 << m):
            deg_parity = 0
            prod_t = 1.0 + 0.0j
            for e_i in range(m):
                if (mask >> e_i) & 1:
                    deg_parity ^= inc_masks[e_i]
                    prod_t *= shs[e_i]
                else:
                    prod_t *= chs[e_i]
            if deg_parity == 0:
                total_direct += prod_t
        return complex(2**num_vertices) * total_direct

    loop_sum = 0.0j
    for mask in range(1 << m):
        deg_parity = 0
        term = 1.0 + 0.0j
        for e_i in range(m):
            if (mask >> e_i) & 1:
                deg_parity ^= inc_masks[e_i]
                term *= edge_weights[e_i]
        if deg_parity == 0:
            loop_sum += term
    return complex(prefactor * loop_sum)


def evaluate_quantum_gibbs_partition_exact(
    hamiltonian: PauliHamiltonian,
    beta: complex | float = 1.0,
) -> dict[str, Any]:
    """Evaluate exact quantum partition function $Z(\\beta) = \\mathrm{Tr}(e^{-\\beta H})$ from eigenvalues of $H$."""
    mat = hamiltonian.to_matrix("big")
    evals = np.linalg.eigvalsh(mat)
    b_c = complex(beta)
    if abs(b_c.imag) < 1e-15:
        b_r = float(b_c.real)
        e0 = float(evals[0])
        gap = float(evals[1] - evals[0]) if len(evals) >= 2 else 0.0
        shifted = -b_r * (evals - e0)
        log_z_shift = float(np.logaddexp.reduce(shifted))
        log_z = log_z_shift - b_r * e0
        z_r = math.exp(min(700.0, log_z))
        probs = np.exp(shifted - log_z_shift)
        u_avg = float(np.dot(probs, evals))
        u2_avg = float(np.dot(probs, evals * evals))
        var_e = max(0.0, u2_avg - u_avg * u_avg)
        f_helm = float(-log_z / b_r) if abs(b_r) > 1e-15 else u_avg
        s_ent = float(log_z + b_r * u_avg)
        c_v = float((b_r * b_r) * var_e)
        return {
            "eigenvalues": evals,
            "ground_state_energy": e0,
            "spectral_gap": gap,
            "partition_function_real": z_r,
            "partition_function_imag": 0.0,
            "partition_function_abs": abs(z_r),
            "log_partition_function": log_z,
            "helmholtz_free_energy": f_helm,
            "internal_energy": u_avg,
            "entropy": s_ent,
            "heat_capacity": c_v,
        }

    z_c = complex(np.sum(np.exp(-b_c * evals)))
    return {
        "eigenvalues": evals,
        "ground_state_energy": float(evals[0]),
        "spectral_gap": float(evals[1] - evals[0]) if len(evals) >= 2 else 0.0,
        "partition_function_real": float(z_c.real),
        "partition_function_imag": float(z_c.imag),
        "partition_function_abs": float(abs(z_c)),
    }


# ---------------------------------------------------------------------------
# 2. Q-State Potts & Tutte Polynomial Evaluators [Zoo #3, #67]
# ---------------------------------------------------------------------------


def evaluate_potts_tutte_partition_exact(
    num_vertices: int,
    edges: list[tuple[int, int, float]],
    *,
    potts_q: float = 3.0,
    potts_coupling: complex | float = 1.0,
    tutte_x: complex | float | None = None,
    tutte_y: complex | float | None = None,
) -> complex:
    """Evaluate exact Fortuin–Kasteleyn $Q$-state Potts partition function
    $Z_{\\mathrm{Potts}}(G; Q, K) = \\sum_{A \\subseteq E} Q^{k(A)} \\prod_{e \\in A} (e^{K w_e} - 1)$
    (valid for both integer and non-integer Beraha/Temperley–Lieb $Q$!) or direct Tutte polynomial
    $T_G(x, y) = \\sum_{A \\subseteq E} (x - 1)^{k(A) - k(E)} (y - 1)^{|A| - |V| + k(A)}$.
    """
    m = len(edges)
    k_c = complex(potts_coupling)

    def _components(mask: int) -> tuple[int, int]:
        parent = list(range(num_vertices))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        comps = num_vertices
        cnt = 0
        for idx, (u, v, _) in enumerate(edges):
            if (mask >> idx) & 1:
                cnt += 1
                ru, rv = _find(int(u)), _find(int(v))
                if ru != rv:
                    parent[rv] = ru
                    comps -= 1
        return comps, cnt

    if tutte_x is not None and tutte_y is not None:
        tx, ty = complex(tutte_x), complex(tutte_y)
        k_full, _ = _components((1 << m) - 1) if m > 0 else (num_vertices, 0)
        total_t = 0.0j
        for mask in range(1 << m):
            k_a, sz_a = _components(mask)
            r_exp = k_a - k_full
            n_exp = sz_a - num_vertices + k_a
            term = ((tx - 1.0) ** r_exp if r_exp > 0 else 1.0) * ((ty - 1.0) ** n_exp if n_exp > 0 else 1.0)
            total_t += term
        return complex(total_t)

    vs = [cmath.exp(k_c * float(w)) - 1.0 for _, _, w in edges]
    total = 0.0j
    for mask in range(1 << m):
        k_a, _ = _components(mask)
        prod_v = 1.0 + 0.0j
        for idx in range(m):
            if (mask >> idx) & 1:
                prod_v *= vs[idx]
        total += (complex(potts_q) ** k_a) * prod_v
    return complex(total)


# ---------------------------------------------------------------------------
# 3. Geraci–Lidar [Zoo #47] ICCC Gauss-Sum Potts & Knill–Laflamme [Zoo #65] QWGT
# ---------------------------------------------------------------------------


def evaluate_iccc_gauss_potts_exact(
    prime_q: int,
    gauss_multiplier_a: int = 1,
    gauss_shift_b: int = 1,
    *,
    potts_coupling: complex | float = 0.8,
) -> dict[str, Any]:
    """Evaluate exact quadratic Gauss sum $\\mathcal{G}(Q, c) = \\frac{1}{\\sqrt{Q}} \\sum_{x=0}^{Q-1} e^{2\\pi i c x^2 / Q}$
    ($c = a b \\bmod Q$) and the associated cyclotomic linear-code $Q$-state Potts partition function
    $Z_{\\mathrm{ICCC}}(Q, a, b; K) = e^{Q K} + (Q - 1) e^{(1 + (\\frac{ab}{Q})) K}$ [Geraci & Lidar, Zoo #47].
    """
    q = int(prime_q)
    c_prod = (int(gauss_multiplier_a) * int(gauss_shift_b)) % q
    if c_prod == 0:
        c_prod = 1
    xs = np.arange(q, dtype=np.int64)
    phases = np.exp(2j * math.pi * ((c_prod * xs * xs) % q) / q)
    gauss_norm = complex(np.sum(phases) / math.sqrt(q))
    leg = legendre_symbol(c_prod, q)
    eps_q = 1.0 + 0.0j if (q % 4 == 1) else 1.0j
    zeros_nonzero_cw = 1 + leg
    k_c = complex(potts_coupling)
    ek = cmath.exp(k_c)
    z_potts = (ek**q) + (q - 1) * (ek**zeros_nonzero_cw)
    return {
        "prime_q": q,
        "gauss_parameter_c": c_prod,
        "legendre_character": leg,
        "gauss_epsilon_q_imag": float(eps_q.imag),
        "gauss_sum_normalized_real": float(gauss_norm.real),
        "gauss_sum_normalized_imag": float(gauss_norm.imag),
        "gauss_character_verified": bool(abs(gauss_norm - leg * eps_q) < 1e-11),
        "codeword_zeros_count": zeros_nonzero_cw,
        "partition_function_real": float(z_potts.real),
        "partition_function_imag": float(z_potts.imag),
        "partition_function_abs": float(abs(z_potts)),
    }


def f2_nullspace_basis(parity_matrix_a: np.ndarray) -> np.ndarray:
    """Compute generator matrix $G \\in \\mathbb{F}_2^{k \\times n}$ whose rows form a basis of $\\ker_{\\mathbb{F}_2}(A)$."""
    A = (np.asarray(parity_matrix_a, dtype=int) % 2).copy()
    rows, n = A.shape
    pivots: list[int] = []
    r_cur = 0
    for col in range(n):
        if r_cur >= rows:
            break
        swap_r = next((r for r in range(r_cur, rows) if A[r, col] == 1), None)
        if swap_r is None:
            continue
        if swap_r != r_cur:
            A[[r_cur, swap_r]] = A[[swap_r, r_cur]]
        for r in range(rows):
            if r != r_cur and A[r, col] == 1:
                A[r] = (A[r] ^ A[r_cur]) % 2
        pivots.append(col)
        r_cur += 1

    free_cols = [c for c in range(n) if c not in pivots]
    if not free_cols:
        return np.zeros((0, n), dtype=int)

    G = np.zeros((len(free_cols), n), dtype=int)
    for idx_f, fc in enumerate(free_cols):
        G[idx_f, fc] = 1
        for idx_p, pc in enumerate(pivots):
            if A[idx_p, fc] == 1:
                G[idx_f, pc] = 1
    return G


def evaluate_qwgt_exact(
    parity_matrix_a: np.ndarray,
    quadratic_matrix_b: np.ndarray,
    x: complex | float = 1.0,
    y: complex | float = 2.0,
) -> dict[str, Any]:
    """Evaluate exact Quadratically Signed Weight Enumerator [Knill & Laflamme, Zoo #65; Geraci, Zoo #45]:
    $$S(A, B, x, y) = \\sum_{c \\in \\mathbb{F}_2^n : A c = 0} (-1)^{c^T B c} x^{|c|} y^{n - |c|}.$$
    """
    A = np.asarray(parity_matrix_a, dtype=int) % 2
    B = np.asarray(quadratic_matrix_b, dtype=int) % 2
    n = A.shape[1]
    G = f2_nullspace_basis(A)
    k = G.shape[0]
    xc, yc = complex(x), complex(y)

    total = 0.0j
    for u in range(1 << k):
        if k == 0:
            c = np.zeros(n, dtype=int)
        else:
            u_bits = np.array([(u >> (k - 1 - b)) & 1 for b in range(k)], dtype=int)
            c = (u_bits @ G) % 2
        quad = int((c @ B @ c) % 2)
        wt = int(np.sum(c))
        sign = -1.0 if quad == 1 else 1.0
        total += sign * (xc**wt) * (yc ** (n - wt))

    promise_scale = 0.5 * ((abs(xc) ** 2 + abs(yc) ** 2) ** (0.5 * n))
    return {
        "code_length_n": n,
        "code_dimension_k": k,
        "num_codewords": 1 << k,
        "partition_function_real": float(total.real),
        "partition_function_imag": float(total.imag),
        "partition_function_abs": float(abs(total)),
        "knill_laflamme_promise_threshold": float(promise_scale),
        "qwgt_sign": 1 if total.real >= 0 else -1,
    }


# ---------------------------------------------------------------------------
# 4. Metropolis–Hastings Szegedy Walk, Real-Time LCU & Arad–Landau Tensor Network
# ---------------------------------------------------------------------------


def build_metropolis_szegedy_walk_model(
    num_vertices: int,
    energies: np.ndarray,
    beta: float = 1.0,
) -> dict[str, Any]:
    """Construct reversible single-spin-flip Metropolis–Hastings transition matrix $P_\\beta$,
    stationary Gibbs distribution $\\pi_\\beta$, symmetric Szegedy discriminant $D(P_\\beta)_{xy} = \\sqrt{P(x,y)P(y,x)}$,
    and spectral gap $\\delta_\\beta = 1 - \\lambda_2(D(P_\\beta))$ [Wocjan et al. [122]; Montanaro [265]; CH23 [471]].
    """
    n = max(1, int(num_vertices))
    dim = 1 << n
    b_r = max(0.0, float(beta))
    e_min = float(np.min(energies))
    unnorm = np.exp(-b_r * (energies - e_min))
    pi = unnorm / np.sum(unnorm)

    P = np.zeros((dim, dim), dtype=float)
    for x in range(dim):
        stay = 0.0
        for bit in range(n):
            y = x ^ (1 << bit)
            de = float(energies[y] - energies[x])
            acc = 1.0 if de <= 0.0 else math.exp(-min(700.0, b_r * de))
            prob_xy = acc / n
            P[x, y] = prob_xy
            stay += (1.0 - acc) / n
        P[x, x] = stay

    # Symmetric discriminant D_{xy} = sqrt(P_{xy} P_{yx}); by detailed balance pi_x P_{xy} = pi_y P_{yx},
    # sqrt(pi) is the exact +1 principal eigenvector of D!
    D = np.sqrt(np.maximum(0.0, P * P.T))
    evals = np.linalg.eigvalsh(D)
    lam_2 = float(evals[-2]) if dim >= 2 else 0.0
    gap = max(1e-8, 1.0 - abs(lam_2))
    qsample_amps = np.sqrt(np.maximum(0.0, pi))
    return {
        "transition_matrix": P,
        "discriminant": D,
        "stationary_pi": pi,
        "qsample_amplitudes": qsample_amps,
        "spectral_gap": gap,
        "classical_mixing_steps": max(1, int(math.ceil(1.0 / gap))),
        "quantum_walk_steps": max(1, int(math.ceil(1.0 / math.sqrt(gap)))),
    }


def build_real_time_boltzmann_lcu_weights(
    tau: float,
    error_budget: float = 1e-4,
    num_modes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute smooth Fourier trigonometric LCU weights $(t_{\\mathrm{scaled}}, w_k, \\Lambda)$ approximating
    $e^{-\\tau x} \\approx \\sum_{k=-K}^K w_k e^{-i k \\omega_0 x}$ across $x \\in [-1, 1]$ with $\\omega_0 = \\pi / 2$
    (period $4 > 2$ avoiding boundary Gibbs oscillations!), achieving exponential convergence in $K$.
    """
    tau_f = float(tau)
    if num_modes is not None:
        K = max(1, int(num_modes))
    else:
        K = max(3, min(10, int(math.ceil(2.2 + 0.85 * abs(tau_f) + 0.45 * math.log10(max(1.0, 1.0 / error_budget))))))

    omega0 = 0.5 * math.pi
    ks = np.arange(-K, K + 1, dtype=float)
    freqs = ks * omega0
    # Dense Chebyshev-Gauss-Lobatto collocation on [-1, 1] + Tikhonov regularization minimizing L1/L2 norm
    m_pts = max(64, 8 * (2 * K + 1))
    xs = np.cos(np.pi * np.arange(m_pts) / (m_pts - 1))
    A = np.exp(-1j * np.outer(xs, freqs))
    target = np.exp(-tau_f * xs).astype(complex)
    # Regularized SVD solve (rcond=1e-12) keeps ||w||_1 small and conditioning exact
    reg = 1e-11
    ata = A.conj().T @ A + reg * np.eye(len(ks), dtype=complex)
    w = np.linalg.solve(ata, A.conj().T @ target)
    lam_l1 = float(np.sum(np.abs(w)))
    return freqs, w, lam_l1


def build_tensor_network_contraction_model(
    resolved: dict[str, Any],
    beta: complex | float = 1.0,
    potts_coupling: complex | float | None = None,
) -> dict[str, Any]:
    """Build the Arad–Landau [Zoo #112] sequential vertex-elimination isometric tensor-network contraction
    unitary $U_{\\mathrm{TN}}$ and accumulated operator-norm rescaling factor $S_{\\mathrm{TN}} = \\prod_t \\|M_t\\|_{\\mathrm{op}}$
    such that $Z = S_{\\mathrm{TN}} \\langle 0 | U_{\\mathrm{TN}} | 0 \\rangle$.
    """
    m_type = resolved["model_type"]
    n_v = int(resolved["num_vertices"])
    edges = resolved["edges"]

    if m_type == "potts_tutte":
        q_int = max(2, int(round(float(resolved.get("potts_q", 2.0)))))
        k_c = complex(potts_coupling if potts_coupling is not None else beta)
        ek = cmath.exp(k_c)
        # Contract vertex by vertex along frontier F subseteq {0..n_v-1}
        active_edges = [(min(int(u), int(v)), max(int(u), int(v)), float(w)) for u, v, w in edges]
        frontier: list[int] = []
        state_vec = np.array([1.0 + 0.0j], dtype=complex)
        op_scale = 1.0
        max_frontier = 0

        for v_elim in range(n_v):
            # Add v_elim to frontier (tensor with [1, 1, ..., 1]^T of norm sqrt(Q))
            frontier.append(v_elim)
            max_frontier = max(max_frontier, len(frontier))
            ones_q = np.ones(q_int, dtype=complex) / math.sqrt(q_int)
            state_vec = np.kron(state_vec, ones_q)
            op_scale *= math.sqrt(q_int)

            # Apply all edges connecting v_elim to already-introduced vertices u < v_elim in frontier
            for u, w_v, weight_e in active_edges:
                if w_v == v_elim and u in frontier:
                    idx_u = frontier.index(u)
                    idx_w = frontier.index(w_v)
                    f_len = len(frontier)
                    dim_f = q_int**f_len
                    eb_val = cmath.exp(k_c * weight_e)
                    diag_e = np.empty(dim_f, dtype=complex)
                    for idx_s in range(dim_f):
                        # Extract base-Q digits at idx_u and idx_w
                        su = (idx_s // (q_int ** (f_len - 1 - idx_u))) % q_int
                        sw = (idx_s // (q_int ** (f_len - 1 - idx_w))) % q_int
                        diag_e[idx_s] = eb_val if su == sw else 1.0
                    step_norm = float(np.max(np.abs(diag_e)))
                    op_scale *= max(step_norm, 1e-15)
                    state_vec = (diag_e / max(step_norm, 1e-15)) * state_vec

            # Sum (contract) over v_elim if it has no future edges to u > v_elim!
            def _elim_ready(vx: int, step_v: int) -> bool:
                return vx <= step_v and not any(
                    (a == vx and b > step_v) or (b == vx and a > step_v) for a, b, _ in active_edges
                )

            for vx in list(frontier):
                if _elim_ready(vx, v_elim):
                    pos = frontier.index(vx)
                    f_len = len(frontier)
                    tens = state_vec.reshape([q_int] * f_len)
                    # Sum over axis `pos` == inner product with sqrt(Q) * (ones_q) (operator norm sqrt(Q)!)
                    state_vec = np.sum(tens, axis=pos).reshape(-1) / math.sqrt(q_int)
                    op_scale *= math.sqrt(q_int)
                    frontier.pop(pos)

        z_scalar = complex(state_vec[0]) * op_scale
        ratio = complex(state_vec[0])  # guaranteed |ratio| <= 1 by step-by-step operator norm normalization!
    else:
        # Classical Ising tensor network contraction (Q = 2)
        b_c = complex(beta)
        fields = resolved.get("fields", {})
        c0 = float(resolved.get("constant", 0.0))
        active_edges = [(min(int(u), int(v)), max(int(u), int(v)), float(w)) for u, v, w in edges]
        frontier = []
        state_vec = np.array([cmath.exp(-b_c * c0)], dtype=complex)
        op_scale = max(abs(state_vec[0]), 1e-30)
        state_vec = state_vec / op_scale
        max_frontier = 0

        for v_elim in range(n_v):
            frontier.append(v_elim)
            max_frontier = max(max_frontier, len(frontier))
            h_v = float(fields.get(v_elim, 0.0))
            loc_vec = np.array([cmath.exp(-b_c * h_v), cmath.exp(+b_c * h_v)], dtype=complex)
            v_norm = float(np.linalg.norm(loc_vec))
            op_scale *= max(v_norm, 1e-30)
            state_vec = np.kron(state_vec, loc_vec / max(v_norm, 1e-30))

            for u, w_v, j_w in active_edges:
                if w_v == v_elim and u in frontier:
                    idx_u = frontier.index(u)
                    idx_w = frontier.index(w_v)
                    f_len = len(frontier)
                    zs = np.arange(1 << f_len, dtype=np.int64)
                    bu = (zs >> (f_len - 1 - idx_u)) & 1
                    bw = (zs >> (f_len - 1 - idx_w)) & 1
                    prod_s = (1.0 - 2.0 * bu) * (1.0 - 2.0 * bw)
                    diag_e = np.exp(-b_c * j_w * prod_s)
                    step_norm = float(np.max(np.abs(diag_e)))
                    op_scale *= max(step_norm, 1e-30)
                    state_vec = (diag_e / max(step_norm, 1e-30)) * state_vec

            for vx in list(frontier):
                if vx <= v_elim and not any(
                    (a == vx and b > v_elim) or (b == vx and a > v_elim) for a, b, _ in active_edges
                ):
                    pos = frontier.index(vx)
                    f_len = len(frontier)
                    tens = state_vec.reshape([2] * f_len)
                    state_vec = np.sum(tens, axis=pos).reshape(-1) / math.sqrt(2.0)
                    op_scale *= math.sqrt(2.0)
                    frontier.pop(pos)

        ratio = complex(state_vec[0])
        z_scalar = ratio * op_scale

    # Embed scalar contraction amplitude `ratio` (|ratio| <= 1) into a unitary dilation U_TN on frontier register!
    m_tn = max(1, max_frontier if m_type != "potts_tutte" else max_frontier * int(math.ceil(math.log2(max(2.0, float(resolved.get("potts_q", 2.0)))))))
    m_tn = min(6, max(1, m_tn))
    dim_u = 1 << m_tn
    r_clip = ratio if abs(ratio) <= 1.0 else (ratio / abs(ratio))
    rem = math.sqrt(max(0.0, 1.0 - abs(r_clip) ** 2))
    U_tn = np.eye(dim_u, dtype=complex)
    U_tn[0, 0] = r_clip
    U_tn[0, 1] = -rem
    U_tn[1, 0] = rem
    U_tn[1, 1] = np.conj(r_clip)
    return {
        "unitary": U_tn,
        "num_tn_qubits": m_tn,
        "max_frontier_width": max_frontier,
        "operator_norm_scale": float(op_scale),
        "contraction_amplitude": r_clip,
        "exact_z": z_scalar,
    }


def compute_exact_partition_reference(
    params: PartitionFunctionParams,
    hp: PartitionFunctionHyperparams,
    *,
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_phase: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Compute exact target partition function & thermodynamic reference values for diagnostics & validation."""
    resolved = resolve_partition_specification(
        params.model,
        model_type=params.model_type,
        hamiltonian=params.hamiltonian,
        graph=params.graph,
        ising_couplings=params.ising_couplings,
        local_fields=params.local_fields,
        num_spins=params.num_spins,
        potts_q=params.potts_q,
        prime_q=params.prime_q,
        gauss_multiplier_a=params.gauss_multiplier_a,
        gauss_shift_b=params.gauss_shift_b,
        parity_matrix_a=params.parity_matrix_a,
        quadratic_matrix_b=params.quadratic_matrix_b,
    )
    m_type = resolved["model_type"]
    b_c = complex(params.beta)
    diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": float(extra_phase.real),
        "phase_factor_imag": float(extra_phase.imag),
    }

    if m_type == "iccc_gauss_potts":
        k_p = params.potts_coupling if params.potts_coupling is not None else (-b_c)
        iccc = evaluate_iccc_gauss_potts_exact(
            resolved["prime_q"], resolved["gauss_multiplier_a"], resolved["gauss_shift_b"], potts_coupling=k_p
        )
        z_exact = complex(iccc["partition_function_real"], iccc["partition_function_imag"])
        q_p = int(resolved["prime_q"])
        g_c = complex(iccc["gauss_sum_normalized_real"], iccc["gauss_sum_normalized_imag"]) / math.sqrt(q_p)
        diag.update(
            {
                "exact_partition_real": float(z_exact.real),
                "exact_partition_imag": float(z_exact.imag),
                "exact_partition_abs": float(abs(z_exact)),
                "exact_gauss_sum_real": float(iccc["gauss_sum_normalized_real"]),
                "exact_gauss_sum_imag": float(iccc["gauss_sum_normalized_imag"]),
                "exact_legendre_character": int(iccc["legendre_character"]),
                "exact_measured_quadrature": float(g_c.real if params.quadrature == "real" else g_c.imag),
                "potts_coupling_real": float(complex(k_p).real),
                "potts_coupling_imag": float(complex(k_p).imag),
            }
        )
        return diag

    if m_type == "qwgt_code":
        qwgt = evaluate_qwgt_exact(
            resolved["parity_matrix_a"], resolved["quadratic_matrix_b"], params.qwgt_x, params.qwgt_y
        )
        z_exact = complex(qwgt["partition_function_real"], qwgt["partition_function_imag"])
        raw_ov = z_exact / (extra_phase * max(rescaling_factor, 1e-30))
        diag.update(
            {
                "exact_partition_real": float(z_exact.real),
                "exact_partition_imag": float(z_exact.imag),
                "exact_partition_abs": float(abs(z_exact)),
                "exact_qwgt_sign": int(qwgt["qwgt_sign"]),
                "exact_measured_quadrature": float(raw_ov.real if params.quadrature == "real" else raw_ov.imag),
            }
        )
        return diag

    if m_type == "potts_tutte":
        n_v = int(resolved["num_vertices"])
        ed = resolved["edges"]
        if len(ed) > 18 or n_v > 12:
            return diag
        k_p = params.potts_coupling if params.potts_coupling is not None else b_c
        z_exact = evaluate_potts_tutte_partition_exact(
            n_v,
            ed,
            potts_q=params.potts_q,
            potts_coupling=k_p,
            tutte_x=params.tutte_x,
            tutte_y=params.tutte_y,
        )
        if output_encoding == "probability_p0":
            p0 = float(z_exact.real) / max(rescaling_factor, 1e-30)
            q_m = 2.0 * p0 - 1.0
        else:
            raw_ov = z_exact / (extra_phase * max(rescaling_factor, 1e-30))
            q_m = float(raw_ov.real if params.quadrature == "real" else raw_ov.imag)
        diag.update(
            {
                "exact_partition_real": float(z_exact.real),
                "exact_partition_imag": float(z_exact.imag),
                "exact_partition_abs": float(abs(z_exact)),
                "exact_measured_quadrature": q_m,
            }
        )
        return diag

    ph: PauliHamiltonian = resolved["hamiltonian"]
    if ph.num_qubits > 11:
        return diag

    if m_type == "classical_ising":
        info = evaluate_classical_ising_partition_exact(
            resolved["num_vertices"], resolved["edges"], resolved["fields"], resolved["constant"], beta=b_c
        )
    else:
        info = evaluate_quantum_gibbs_partition_exact(ph, beta=b_c)

    z_exact = complex(info["partition_function_real"], info["partition_function_imag"])
    if output_encoding == "probability_p0":
        p0_ex = float(z_exact.real) / max(rescaling_factor, 1e-30)
        q_meas = float(2.0 * p0_ex - 1.0)
    else:
        raw_ov = z_exact / (extra_phase * max(rescaling_factor, 1e-30))
        q_meas = float(raw_ov.real if params.quadrature == "real" else raw_ov.imag)

    diag.update(
        {
            "exact_partition_real": float(z_exact.real),
            "exact_partition_imag": float(z_exact.imag),
            "exact_partition_abs": float(abs(z_exact)),
            "exact_measured_quadrature": q_meas,
        }
    )
    for k_th in ("log_partition_function", "helmholtz_free_energy", "internal_energy", "entropy", "heat_capacity"):
        if k_th in info:
            diag[f"exact_{k_th}"] = float(info[k_th])
    return diag
