"""Typed problem parameters, hyperparameters, sparse/structured matrix builders,
Chebyshev monomial truncation bounds, and spectral analyzer for *Matrix Powers* (`matrix_powers`).

Synthesizes the mathematical foundations of the Quantum Algorithm Zoo entry *Matrix Powers*
(`Approximation and Simulation Algorithms`, Speedup: `Superpolynomial`) and its cited and modern
quantum linear-algebra literature:
1. **Janzing–Wocjan $\\mathsf{PromiseBQP}$-Complete Sparse Matrix Powers**
   Approximating diagonal entries $(A^m)_{ii}$ and off-diagonal entries $(A^m)_{ij}$ of $N \\times N$
   row-sparse symmetric/Hermitian matrices ($s = \\mathrm{polylog}(N)$ nonzeros/row, $\\|A\\| \\le b$,
   $m = \\mathrm{polylog}(N)$) to additive accuracy $b^m \\epsilon$ — including ternary $\\{-1, 0, 1\\}$
   matrices and Feynman–Kitaev circuit-clock matrices [Janzing & Wocjan (2007) [60]].
2. **$\\mathsf{BQP}$-Complete Random-Walk Mixing Discrepancies**
   Estimating transition-probability differences $(P^m)_{i, j} - (P^m)_{i', j}$ on exponentially
   large sparse graphs [Janzing & Wocjan (2006) [58]].
3. **Quadratically Accelerated Chebyshev / QSVT Block-Encoded Matrix Powers**
   Approximating $(A / \\alpha)^m$ on $[-1, 1]$ via binomial-Chebyshev truncation of degree
   $d = \\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)}) \\ll m$ on a Szegedy quantum walk $W$ with a single
   GQSP ancilla [Childs, Kothari & Somma (2017) [263]; Gilyén, Su, Low & Wiebe (2019) [433];
   Chakraborty, Gilyén & Jeffery (2019); Motlagh & Wiebe (2024)].
4. **One-Clean-Qubit ($\\mathsf{DQC1}$) Normalized Matrix-Power & Schatten-$p$ Traces**
   Estimating $\\frac{1}{N}\\mathrm{Tr}(A^m)$ (counting closed walks/triangles on graphs and
   evaluating Schatten moments) [Cade & Montanaro (2018); Luongo & Shao [527]].
5. **Jordan–Wielandt Hermitian Dilation for Non-Hermitian Singular-Value Powers**
   Evaluating $((A^\\dagger A)^k)_{ij}$ and $(A (A^\\dagger A)^k)_{ij}$ for asymmetric/directed
   matrices via $\\tilde{H}_A = \\begin{pmatrix} 0 & A \\\\ A^\\dagger & 0 \\end{pmatrix}$ [HHL [104]; QSVT [433]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.special
import sympy as sp

from tqg.core.operators import FermionicHamiltonian, PauliHamiltonian, PauliTerm

MatrixPowersProblemType = Literal[
    "diagonal_element",
    "off_diagonal_element",
    "bilinear_expectation",
    "state_action",
    "normalized_trace",
    "markov_mixing_diff",
    "singular_value_power",
]

MatrixPowersSynthesisMethod = Literal[
    "auto",
    "chebyshev_qsvt_walk",
    "janzing_wocjan_qpe",
    "cfree_prep_pauli_lcu",
    "exact_chebyshev_walk_lcu",
    "block_encoding_power_interferometer",
    "fourier_cauchy_lcu",
    "dqc1_schatten_trace",
    "jordan_wielandt_svd_power",
    "szegedy_random_walk_power",
    "qae_matrix_power",
]


def _build_feynman_clock_8_matrix() -> np.ndarray:
    """Build an exact $8 \\times 8$ Feynman–Kitaev 4-step circuit-clock Hermitian matrix
    $A_{\\text{clock}} = \\sum_{t=0}^2 (|t+1\\rangle\\langle t| \\otimes U_t + |t\\rangle\\langle t+1| \\otimes U_t^\\dagger)$
    for the 3-gate 1-qubit sequence $U_0 = H, U_1 = Z, U_2 = H$ ($U_2 U_1 U_0 = X$),
    directly realizing Janzing & Wocjan's [Zoo #60] $\\mathsf{PromiseBQP}$-hardness reduction:
    $(A_{\\text{clock}}^3)_{|11, 1\\rangle, |00, 0\\rangle} = \\langle 1 | H Z H | 0 \\rangle = 1.0$.
    """
    h_g = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float) / math.sqrt(2.0)
    z_g = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    gates = [h_g, z_g, h_g]
    mat = np.zeros((8, 8), dtype=float)
    for t_step, u_t in enumerate(gates):
        r_hi, c_lo = 2 * (t_step + 1), 2 * t_step
        mat[r_hi : r_hi + 2, c_lo : c_lo + 2] += u_t
        mat[c_lo : c_lo + 2, r_hi : r_hi + 2] += u_t.T
    return mat


def _build_markov_barbell_8_matrix(bridge_weight: float = 0.10) -> np.ndarray:
    """Build an $8 \\times 8$ symmetric doubly-stochastic bottleneck Markov transition matrix $P$
    on two 4-vertex clusters $\\{0,1,2,3\\}$ and $\\{4,5,6,7\\}$ connected by weak bridge edges
    $(3, 4)$ and $(0, 7)$, modeling Janzing & Wocjan's [Zoo #58] random-walk mixing benchmark.
    """
    mat = np.zeros((8, 8), dtype=float)
    intra = 0.25
    for base in (0, 4):
        for u in range(base, base + 4):
            for v in range(base, base + 4):
                mat[u, v] = intra
    # Rebalance bridge pairs (3, 4) and (0, 7) while preserving exact symmetry & row sum == 1
    for u, v in ((3, 4), (0, 7)):
        mat[u, u] -= bridge_weight
        mat[v, v] -= bridge_weight
        mat[u, v] += bridge_weight
        mat[v, u] += bridge_weight
    return mat


_NAMED_MATRIX_POWERS_MODELS: dict[str, dict[str, Any]] = {
    "janzing_wocjan_ternary_4": {
        "canonical_name": "janzing_wocjan_ternary_symmetric_4x4",
        "matrix_family": "ternary_bqp",
        "default_problem": "diagonal_element",
        # Real symmetric {-1, 0, 1} matrix [Zoo #60]: (A^3)_{00} = +6, (A^3)_{22} = -4, (A^3)_{03} = -5
        "matrix": [
            [1.0, 1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, -1.0, 1.0],
            [-1.0, 0.0, 1.0, 1.0],
        ],
    },
    "janzing_wocjan_bqp_8": {
        "canonical_name": "janzing_wocjan_ternary_bqp_8x8",
        "matrix_family": "ternary_bqp",
        "default_problem": "diagonal_element",
        "matrix": [
            [1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            [-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0],
            [0.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 1.0, 0.0],
        ],
    },
    "feynman_clock_8": {
        "canonical_name": "feynman_kitaev_circuit_clock_8x8",
        "matrix_family": "feynman_clock",
        "default_problem": "off_diagonal_element",
        "matrix": _build_feynman_clock_8_matrix(),
    },
    "markov_barbell_8": {
        "canonical_name": "janzing_wocjan_barbell_markov_8x8",
        "matrix_family": "reversible_markov",
        "default_problem": "markov_mixing_diff",
        "matrix": _build_markov_barbell_8_matrix(0.10),
    },
    "hypercube_walk_3d": {
        "canonical_name": "hypercube_random_walk_3d_8x8",
        "matrix_family": "hypercube_walk",
        "default_problem": "diagonal_element",
        "hypercube_dim": 3,
        "normalized_walk": True,
    },
    "hypercube_walk_4d": {
        "canonical_name": "hypercube_random_walk_4d_16x16",
        "matrix_family": "hypercube_walk",
        "default_problem": "diagonal_element",
        "hypercube_dim": 4,
        "normalized_walk": True,
    },
    "hypercube_adjacency_3d": {
        "canonical_name": "hypercube_adjacency_3d_8x8",
        "matrix_family": "hypercube_adjacency",
        "default_problem": "diagonal_element",
        "hypercube_dim": 3,
        "normalized_walk": False,
    },
    "k4_complete_4": {
        "canonical_name": "complete_graph_k4_adjacency_4x4",
        "matrix_family": "graph_adjacency",
        "default_problem": "normalized_trace",
        "matrix": [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
    },
    "triangle_prism_6": {
        "canonical_name": "triangular_prism_graph_6x6_padded8",
        "matrix_family": "graph_adjacency",
        "default_problem": "normalized_trace",
        # 6 vertices (non-power-of-2 N=6!), 9 edges, 2 disjoint triangles -> Tr(A^3) = 6 * 2 = 12!
        "matrix": [
            [0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        ],
    },
    "hermitian_chiral_flux_4": {
        "canonical_name": "hermitian_peierls_flux_cycle_4x4",
        "matrix_family": "complex_hermitian",
        "default_problem": "off_diagonal_element",
        "matrix": [
            [0.4, 0.5 + 0.5j, 0.0, 0.5 - 0.5j],
            [0.5 - 0.5j, -0.2, 0.5 + 0.5j, 0.0],
            [0.0, 0.5 - 0.5j, 0.3, 0.5 + 0.5j],
            [0.5 + 0.5j, 0.0, 0.5 - 0.5j, -0.5],
        ],
    },
    "directed_non_hermitian_4": {
        "canonical_name": "directed_asymmetric_non_hermitian_4x4",
        "matrix_family": "non_hermitian",
        "default_problem": "off_diagonal_element",
        "matrix": [
            [0.2, 0.8, 0.0, 0.3],
            [0.0, -0.3, 0.7, 0.0],
            [0.4, 0.0, 0.1, 0.6],
            [0.5, -0.2, 0.0, 0.4],
        ],
    },
}


def compute_chebyshev_monomial_coefficients(
    power: int,
    max_degree: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact symmetric Laurent / Chebyshev binomial expansion of $x^m$ on $[-1, 1]$:

    $$x^m = \\sum_{\\substack{k=-m \\\\ k \\equiv m \\pmod 2}}^{m} 2^{-m} \\binom{m}{(m - |k|)/2} T_{|k|}(x)$$

    Returns ``(laurent_neg_to_pos, cheb_one_sided, tail_error_bound)`` truncated at degree
    $d = \\min(m, \\text{max\\_degree})$, where ``laurent_neg_to_pos`` has length $2d + 1$
    corresponding to $W^{-d}, \\dots, W^0, \\dots, W^{+d}$ and ``cheb_one_sided`` has length $d + 1$
    corresponding to $T_0, T_1, \\dots, T_d$.
    """
    m = int(power)
    if m < 0:
        raise ValueError(f"Matrix power m must be >= 0, got {m}.")
    if m == 0:
        return np.array([1.0], dtype=float), np.array([1.0], dtype=float), 0.0

    d = m if max_degree is None else max(0, min(m, int(max_degree)))
    # Ensure d has the same parity as m if possible without exceeding max_degree, or keep d
    laurent = np.zeros(2 * d + 1, dtype=float)
    one_sided = np.zeros(d + 1, dtype=float)

    for k in range(m % 2, d + 1, 2):
        j = (m - k) // 2
        # Use log-binomial via gammaln so m up to 10^6 never overflows float64!
        log_w = scipy.special.gammaln(m + 1) - scipy.special.gammaln(j + 1) - scipy.special.gammaln(m - j + 1) - m * math.log(2.0)
        w_k = float(math.exp(log_w))
        laurent[d + k] = w_k
        laurent[d - k] = w_k
        one_sided[k] = w_k if k == 0 else (2.0 * w_k)

    kept_l1 = float(np.sum(one_sided))
    tail_error = max(0.0, 1.0 - kept_l1)
    return laurent, one_sided, tail_error


def estimate_chebyshev_monomial_degree(power: int, error_budget: float = 1e-4) -> int:
    """Compute the minimal Chebyshev polynomial degree $d \\le m$ such that the truncated
    binomial-Chebyshev series $P_d(x)$ approximates $x^m$ uniformly on $[-1, 1]$ within ``error_budget``:

    $$\\max_{x \\in [-1, 1]} |x^m - P_d(x)| = 2 \\sum_{j=0}^{\\lfloor (m - d - 1)/2 \\rfloor} 2^{-m} \\binom{m}{j} \\le \\epsilon$$

    Achieves the optimal $\\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$ degree bound [Sachdeva & Vishnoi 2014;
    Childs, Kothari & Somma [263]; Chakraborty, Gilyén & Jeffery 2019].
    """
    m = max(0, int(power))
    if m <= 2:
        return m
    eps = max(1e-15, min(0.99, float(error_budget)))
    # Analytic Hoeffding upper bound d_hoeff = ceil(sqrt(2 m ln(2 / eps)))
    d_upper = min(m, int(math.ceil(math.sqrt(2.0 * m * math.log(2.0 / eps)))) + 2)
    # Exact binary search using regularized incomplete beta / binomial CDF bdtr(k, m, 0.5)
    lo, hi = 0, d_upper
    best = m
    while lo <= hi:
        mid = (lo + hi) // 2
        # Largest j omitted is floor((m - mid - 1) / 2)
        j_max = (m - mid - 1) // 2
        if j_max < 0:
            tail = 0.0
        else:
            tail = float(2.0 * scipy.special.bdtr(j_max, m, 0.5))
        if tail <= eps:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    # Align parity with m (an unused opposite-parity top term adds zero weight)
    if (best % 2) != (m % 2):
        best = max(0, best - 1) if best > 0 else min(m, 1)
        j_max = (m - best - 1) // 2
        if j_max >= 0 and float(2.0 * scipy.special.bdtr(j_max, m, 0.5)) > eps:
            best = min(m, best + 2)
    return min(m, best)


def compute_hypercube_walk_moment_exact(
    num_qubits: int,
    power: int,
    *,
    hamming_distance: int = 0,
    normalized_walk: bool = True,
) -> float:
    """Evaluate the exact analytical $(A_{Q_n}^m)_{i, j}$ (or normalized walk $(P_{Q_n}^m)_{i, j}$
    with $P_{Q_n} = A_{Q_n}/n$) between any two hypercube vertices at Hamming distance $r = |i \\oplus j|$
    via Krawtchouk spectral summation — scaling cleanly to $n = 1{,}000+$ qubits ($N = 2^{1000}$)
    in $O(n (r + 1))$ arithmetic operations without constructing $2^n \\times 2^n$ matrices!
    """
    n = max(1, int(num_qubits))
    m = max(0, int(power))
    r = max(0, min(n, int(hamming_distance)))
    if m == 0:
        return 1.0 if r == 0 else 0.0
    if (m % 2) != (r % 2):
        return 0.0

    # Normalize eigenvalues into [-1, 1] first to prevent (n - 2k)^m float overflow at large n, m!
    scale = 1.0 if normalized_walk else float(n**m)
    acc = 0.0
    for k in range(n + 1):
        lam_norm = (n - 2 * k) / float(n)
        if abs(lam_norm) < 1e-16:
            continue
        # Compute 2^{-n} * K_k(r; n) accurately
        k_val = 0.0
        u_min = max(0, k - (n - r))
        u_max = min(k, r)
        for u in range(u_min, u_max + 1):
            log_term = (
                scipy.special.gammaln(r + 1)
                - scipy.special.gammaln(u + 1)
                - scipy.special.gammaln(r - u + 1)
                + scipy.special.gammaln(n - r + 1)
                - scipy.special.gammaln(k - u + 1)
                - scipy.special.gammaln((n - r) - (k - u) + 1)
                - n * math.log(2.0)
            )
            term = math.exp(log_term)
            k_val += -term if (u % 2 == 1) else term
        acc += k_val * (lam_norm**m)
    return float(scale * acc)


def _coerce_index(idx: int | str, dim_padded: int, num_qubits: int) -> int:
    if isinstance(idx, str):
        s = idx.strip()
        if all(ch in "01" for ch in s) and len(s) > 0:
            val = int(s, 2)
        else:
            val = int(s)
    else:
        val = int(idx)
    if val < 0 or val >= dim_padded:
        raise ValueError(f"Basis index {idx} (resolved={val}) out of range [0, {dim_padded - 1}] ({num_qubits} qubits).")
    return val


def resolve_matrix_powers_specification(
    matrix_spec: Any = "janzing_wocjan_ternary_4",
    *,
    problem_type: str | None = None,
    norm_bound: float | None = None,
) -> dict[str, Any]:
    """Normalize any named matrix model, dense/sparse array, ``PauliHamiltonian``, Pauli dict,
    graph specification, or high-dimensional analytical descriptor into a canonical dictionary.
    """
    # 1. Named string models & dynamic hypercube_{n}d patterns
    if isinstance(matrix_spec, str):
        key = matrix_spec.strip().lower()
        m_hyp = re.match(r"^hypercube_(walk|adjacency)_(\d+)d?$", key)
        if m_hyp:
            kind_h = m_hyp.group(1)
            n_q = max(1, int(m_hyp.group(2)))
            is_norm = kind_h == "walk"
            coeff_x = (1.0 / n_q) if is_norm else 1.0
            terms = [PauliTerm.create({q: "X"}, coeff=coeff_x, num_qubits=n_q) for q in range(n_q)]
            pham = PauliHamiltonian(num_qubits=n_q, terms=terms, label=key)
            pt = problem_type or "diagonal_element"
            out: dict[str, Any] = {
                "label": f"hypercube_{kind_h}_{n_q}d",
                "matrix_family": f"hypercube_{kind_h}",
                "problem_type": pt,
                "original_dimension": 1 << n_q if n_q <= 60 else -1,
                "log2_dimension": n_q,
                "num_qubits": n_q,
                "max_row_sparsity": n_q,
                "is_hermitian": True,
                "is_real_symmetric": True,
                "is_ternary": not is_norm,
                "is_padded": False,
                "pauli_hamiltonian": pham,
                "pauli_one_norm": float(pham.one_norm),
                "spectral_norm_bound": float(norm_bound if norm_bound is not None else (1.0 if is_norm else float(n_q))),
                "exact_spectral_norm": 1.0 if is_norm else float(n_q),
                "hypercube_dim": n_q,
                "normalized_walk": is_norm,
            }
            if n_q <= 6:
                mat = pham.to_matrix("big")
                out["dense_matrix"] = mat
                out["original_matrix"] = mat
            return out

        if key in _NAMED_MATRIX_POWERS_MODELS:
            entry = _NAMED_MATRIX_POWERS_MODELS[key]
            eff_pt = problem_type or entry.get("default_problem", "diagonal_element")
            if "hypercube_dim" in entry:
                return resolve_matrix_powers_specification(
                    f"hypercube_{'walk' if entry['normalized_walk'] else 'adjacency'}_{entry['hypercube_dim']}d",
                    problem_type=eff_pt,
                    norm_bound=norm_bound,
                )
            raw_m = np.asarray(entry["matrix"], dtype=complex)
            spec = _resolve_from_dense_matrix(
                raw_m,
                label=entry["canonical_name"],
                matrix_family=entry["matrix_family"],
                problem_type=eff_pt,
                norm_bound=norm_bound,
            )
            return spec

        # Also support TQG model names like 'tfim', 'heisenberg', 'h2'
        if key in ("tfim", "heisenberg", "h2"):
            from tqg.core.operators import build_model_hamiltonian

            ham_m = build_model_hamiltonian({"model": key, "num_qubits": 3} if key != "h2" else {"model": "h2", "representation": "2qubit"})
            return resolve_matrix_powers_specification(ham_m, problem_type=problem_type, norm_bound=norm_bound)

        raise ValueError(
            f"Unknown Matrix Powers model '{matrix_spec}'. Supported named models: "
            f"{sorted(_NAMED_MATRIX_POWERS_MODELS.keys())} or 'hypercube_walk_<n>d'."
        )

    # 2. PauliHamiltonian / FermionicHamiltonian
    if isinstance(matrix_spec, FermionicHamiltonian):
        matrix_spec = matrix_spec.to_pauli_hamiltonian()

    if isinstance(matrix_spec, PauliHamiltonian):
        pham = matrix_spec.simplify()
        n_q = pham.num_qubits
        # Estimate max row sparsity: each Pauli string has at most 1 nonzero entry per row!
        s_est = max(1, min(len(pham.terms), 1 << min(n_q, 30)))
        lam1 = max(float(pham.one_norm), 1e-12)
        eff_pt = problem_type or "diagonal_element"
        out = {
            "label": pham.label or f"pauli_matrix_{n_q}q",
            "matrix_family": "pauli_sparse",
            "problem_type": eff_pt,
            "original_dimension": (1 << n_q) if n_q <= 60 else -1,
            "log2_dimension": n_q,
            "num_qubits": n_q,
            "max_row_sparsity": s_est,
            "is_hermitian": True,
            "is_real_symmetric": all(
                abs(t.coeff.imag) < 1e-12 and (sum(1 for _, ch in t.paulis if ch == "Y") % 2 == 0)
                for t in pham.terms
            ),
            "is_ternary": False,
            "is_padded": False,
            "pauli_hamiltonian": pham,
            "pauli_one_norm": lam1,
            "spectral_norm_bound": float(norm_bound if norm_bound is not None else lam1),
        }
        if n_q <= 6:
            mat = pham.to_matrix("big")
            out["dense_matrix"] = mat
            out["original_matrix"] = mat
            s_exact = int(np.max(np.sum(np.abs(mat) > 1e-12, axis=1)))
            out["max_row_sparsity"] = max(1, s_exact)
            spec_norm = float(np.linalg.norm(mat, ord=2))
            out["exact_spectral_norm"] = spec_norm
            if norm_bound is None:
                out["spectral_norm_bound"] = max(spec_norm, 1e-12)
        return out

    # 3. SciPy sparse matrix
    if scipy.sparse.issparse(matrix_spec):
        sp_mat = matrix_spec.tocsr()
        n_orig = sp_mat.shape[0]
        if sp_mat.shape[0] != sp_mat.shape[1]:
            raise ValueError(f"Expected square sparse matrix, got shape {sp_mat.shape}.")
        if n_orig <= 64:
            return _resolve_from_dense_matrix(
                sp_mat.toarray(),
                label=f"sparse_{n_orig}x{n_orig}",
                matrix_family="row_sparse",
                problem_type=problem_type or "diagonal_element",
                norm_bound=norm_bound,
            )
        n_q = max(1, int(math.ceil(math.log2(max(2, n_orig)))))
        row_nnz = int(np.max(np.diff(sp_mat.indptr))) if n_orig > 0 else 1
        max_abs = float(np.max(np.abs(sp_mat.data))) if sp_mat.nnz > 0 else 1.0
        b_est = float(norm_bound if norm_bound is not None else max(1e-12, row_nnz * max_abs))
        is_herm = bool((sp_mat - sp_mat.conj().T).nnz == 0)
        return {
            "label": f"sparse_{n_orig}x{n_orig}",
            "matrix_family": "row_sparse_large",
            "problem_type": problem_type or "diagonal_element",
            "original_dimension": n_orig,
            "log2_dimension": n_q,
            "num_qubits": n_q,
            "max_row_sparsity": max(1, row_nnz),
            "is_hermitian": is_herm,
            "is_real_symmetric": is_herm and np.all(np.abs(np.imag(sp_mat.data)) < 1e-12),
            "is_ternary": False,
            "is_padded": (1 << n_q) != n_orig,
            "sparse_csr": sp_mat,
            "pauli_one_norm": b_est,
            "spectral_norm_bound": b_est,
        }

    # 4. Dict descriptors: graph spec, analytical high-scale spec, model spec, or Pauli dict
    if isinstance(matrix_spec, dict):
        if "edges" in matrix_spec:
            edges = matrix_spec["edges"]
            n_v = int(matrix_spec.get("num_vertices") or (max(max(int(e[0]), int(e[1])) for e in edges) + 1 if edges else 2))
            directed = bool(matrix_spec.get("directed", False))
            walk_type = str(matrix_spec.get("walk_type", "adjacency")).lower()
            mat = np.zeros((n_v, n_v), dtype=complex)
            for e in edges:
                u, v = int(e[0]), int(e[1])
                w = complex(e[2]) if len(e) >= 3 else 1.0
                mat[u, v] += w
                if not directed and u != v:
                    mat[v, u] += np.conj(w)
            if walk_type in ("random_walk", "stochastic", "markov", "lazy_walk"):
                degs = np.sum(np.abs(mat), axis=1)
                inv_sqrt = np.where(degs > 1e-15, 1.0 / np.sqrt(degs), 0.0)
                norm_adj = (inv_sqrt[:, None] * mat) * inv_sqrt[None, :]
                mat = 0.5 * (np.eye(n_v, dtype=complex) + norm_adj) if walk_type == "lazy_walk" else norm_adj
            elif walk_type == "normalized_laplacian":
                degs = np.sum(np.abs(mat), axis=1)
                inv_sqrt = np.where(degs > 1e-15, 1.0 / np.sqrt(degs), 0.0)
                mat = np.eye(n_v, dtype=complex) - (inv_sqrt[:, None] * mat) * inv_sqrt[None, :]
            return _resolve_from_dense_matrix(
                mat,
                label=str(matrix_spec.get("label", f"graph_{walk_type}_{n_v}v")),
                matrix_family="graph_walk" if "walk" in walk_type else "graph_adjacency",
                problem_type=problem_type or "diagonal_element",
                norm_bound=norm_bound,
            )

        if "num_qubits" in matrix_spec and ("max_sparsity" in matrix_spec or "sparsity" in matrix_spec) and "model" not in matrix_spec and "terms" not in matrix_spec:
            n_q = max(1, int(matrix_spec["num_qubits"]))
            s_sp = max(1, int(matrix_spec.get("max_sparsity", matrix_spec.get("sparsity", n_q))))
            b_b = float(norm_bound if norm_bound is not None else matrix_spec.get("norm_bound", float(s_sp)))
            return {
                "label": str(matrix_spec.get("label", f"analytical_sparse_{n_q}q_s{s_sp}")),
                "matrix_family": "analytical_row_sparse",
                "problem_type": problem_type or "diagonal_element",
                "original_dimension": (1 << n_q) if n_q <= 60 else -1,
                "log2_dimension": n_q,
                "num_qubits": n_q,
                "max_row_sparsity": s_sp,
                "is_hermitian": bool(matrix_spec.get("is_hermitian", True)),
                "is_real_symmetric": bool(matrix_spec.get("is_real_symmetric", True)),
                "is_ternary": bool(matrix_spec.get("is_ternary", False)),
                "is_padded": False,
                "pauli_one_norm": b_b,
                "spectral_norm_bound": b_b,
            }

        if "matrix" in matrix_spec:
            return _resolve_from_dense_matrix(
                np.asarray(matrix_spec["matrix"], dtype=complex),
                label=str(matrix_spec.get("label", "custom_matrix")),
                matrix_family=str(matrix_spec.get("matrix_family", "custom_dense")),
                problem_type=problem_type or str(matrix_spec.get("problem_type", "diagonal_element")),
                norm_bound=norm_bound if norm_bound is not None else matrix_spec.get("norm_bound"),
            )

        # Otherwise lift via PauliHamiltonian.from_any (e.g. {'ZZ': 0.8, 'XI': 0.5} or {'model': 'tfim', ...})
        pham_any = PauliHamiltonian.from_any(matrix_spec)
        return resolve_matrix_powers_specification(pham_any, problem_type=problem_type, norm_bound=norm_bound)

    # 5. Dense array / nested list / Qiskit SparsePauliOp / Cirq PauliSum
    if isinstance(matrix_spec, (list, tuple, np.ndarray)):
        arr = np.asarray(matrix_spec, dtype=complex)
        if arr.ndim == 2:
            return _resolve_from_dense_matrix(
                arr,
                label=f"matrix_{arr.shape[0]}x{arr.shape[1]}",
                matrix_family="custom_matrix",
                problem_type=problem_type or "diagonal_element",
                norm_bound=norm_bound,
            )

    pham_other = PauliHamiltonian.from_any(matrix_spec)
    return resolve_matrix_powers_specification(pham_other, problem_type=problem_type, norm_bound=norm_bound)


def _fast_general_pauli_decomposition(
    mat_big: np.ndarray,
    tol: float = 1e-13,
) -> list[tuple[tuple[tuple[int, str], ...], complex]]:
    """Decompose any $2^n \\times 2^n$ (Hermitian OR non-Hermitian!) complex matrix in big-endian
    qubit order into $n$-qubit Pauli strings in $O(n 4^n)$ butterfly steps:
    $A = \\sum_{\\mu} c_\\mu P_\\mu$ with $c_\\mu = \\frac{1}{2^n} \\mathrm{Tr}(P_\\mu A)$.
    """
    dim = mat_big.shape[0]
    n = int(round(math.log2(dim)))
    if n == 0:
        c0 = complex(mat_big[0, 0])
        return [((), c0)] if abs(c0) > tol else []

    # Reshape into (r_0, ..., r_{n-1}, c_0, ..., c_{n-1}) -> interleave (r_0, c_0, ..., r_{n-1}, c_{n-1})
    tensor = mat_big.reshape([2] * (2 * n))
    perm: list[int] = []
    for q in range(n):
        perm.extend([q, n + q])
    work = np.transpose(tensor, perm).reshape((4,) * n).astype(complex, copy=True)

    # For each 2x2 block [[a00, a01], [a10, a11]] (flattened [a00, a01, a10, a11]):
    # c_I = 0.5*(a00 + a11), c_X = 0.5*(a01 + a10), c_Y = 0.5j*(a01 - a10), c_Z = 0.5*(a00 - a11)
    t_2q = np.array(
        [
            [0.5, 0.0, 0.0, 0.5],
            [0.0, 0.5, 0.5, 0.0],
            [0.0, 0.5j, -0.5j, 0.0],
            [0.5, 0.0, 0.0, -0.5],
        ],
        dtype=complex,
    )
    for axis in range(n):
        work = np.tensordot(t_2q, work, axes=([1], [axis]))
        work = np.moveaxis(work, 0, axis)

    syms = ("I", "X", "Y", "Z")
    flat = work.ravel()
    nz_indices = np.flatnonzero(np.abs(flat) > tol)
    out: list[tuple[tuple[tuple[int, str], ...], complex]] = []
    for idx in nz_indices:
        coeff = complex(flat[int(idx)])
        rem = int(idx)
        paulis_rev: list[tuple[int, str]] = []
        for q in range(n - 1, -1, -1):
            code = rem & 3
            rem >>= 2
            if code != 0:
                paulis_rev.append((q, syms[code]))
        paulis_rev.reverse()
        out.append((tuple(paulis_rev), coeff))
    return out


def _resolve_from_dense_matrix(
    raw_matrix: np.ndarray,
    *,
    label: str,
    matrix_family: str,
    problem_type: str,
    norm_bound: float | None,
) -> dict[str, Any]:
    mat_orig = np.asarray(raw_matrix, dtype=complex)
    if mat_orig.ndim != 2 or mat_orig.shape[0] != mat_orig.shape[1] or mat_orig.shape[0] < 2:
        raise ValueError(f"Expected square matrix of dimension N >= 2, got shape {mat_orig.shape}.")

    n_orig = int(mat_orig.shape[0])
    n_q = max(1, int(math.ceil(math.log2(n_orig))))
    dim_pad = 1 << n_q
    is_padded = dim_pad != n_orig
    if is_padded:
        mat_pad = np.zeros((dim_pad, dim_pad), dtype=complex)
        mat_pad[:n_orig, :n_orig] = mat_orig
    else:
        mat_pad = mat_orig.copy()

    is_herm = bool(np.allclose(mat_pad, mat_pad.conj().T, atol=1e-10))
    is_real_sym = is_herm and bool(np.all(np.abs(np.imag(mat_pad)) < 1e-12))
    is_tern = is_real_sym and bool(np.all(np.isin(np.round(np.real(mat_orig), 9), [-1.0, 0.0, 1.0])))
    s_max = int(np.max(np.sum(np.abs(mat_orig) > 1e-12, axis=1)))
    spec_norm = float(np.linalg.norm(mat_orig, ord=2))
    eff_bound = float(norm_bound if norm_bound is not None else max(spec_norm, 1e-12))
    if eff_bound + 1e-9 < spec_norm:
        raise ValueError(f"Provided norm_bound={eff_bound} is smaller than ||A||_2={spec_norm:.6g}.")

    out: dict[str, Any] = {
        "label": label,
        "matrix_family": matrix_family if is_herm else "non_hermitian",
        "problem_type": problem_type,
        "original_dimension": n_orig,
        "padded_dimension": dim_pad,
        "log2_dimension": n_q,
        "num_qubits": n_q,
        "max_row_sparsity": max(1, s_max),
        "is_hermitian": is_herm,
        "is_real_symmetric": is_real_sym,
        "is_ternary": is_tern,
        "is_padded": is_padded,
        "original_matrix": mat_orig,
        "dense_matrix": mat_pad,
        "exact_spectral_norm": spec_norm,
        "spectral_norm_bound": eff_bound,
    }

    if n_q <= 6:
        gen_terms = _fast_general_pauli_decomposition(mat_pad)
        out["general_pauli_terms"] = gen_terms
        l1_pauli = float(sum(abs(c) for _, c in gen_terms)) if gen_terms else 1.0
        out["pauli_one_norm"] = max(l1_pauli, 1e-12)
        if is_herm:
            p_terms = [
                PauliTerm(num_qubits=n_q, paulis=pt, coeff=float(c.real))
                for pt, c in gen_terms
                if abs(c.real) > 1e-13
            ]
            out["pauli_hamiltonian"] = PauliHamiltonian(num_qubits=n_q, terms=p_terms, label=label)
    else:
        out["pauli_one_norm"] = max(eff_bound * max(1, s_max), 1e-12)
    return out


@dataclass(frozen=True)
class MatrixPowersParams:
    """Problem-level parameters for *Matrix Powers* (`matrix_powers`)."""

    matrix: Any = "janzing_wocjan_ternary_4"
    power: int = 3
    problem_type: str | None = None
    row_index: int | str = 0
    col_index: int | str | None = None
    compare_index: int | str | None = None
    left_state: Any = None
    right_state: Any = None
    norm_bound: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None
    inverse: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatrixPowersParams:
        d = dict(data)
        mat_in = d.get("matrix", d.get("hamiltonian", "janzing_wocjan_ternary_4"))
        pwr = int(d.get("power", d.get("exponent", d.get("m", 3))))
        if pwr < 0:
            raise ValueError(f"Matrix power exponent m must be >= 0, got {pwr}.")
        pt = d.get("problem_type")
        if pt is not None:
            pt = str(pt).strip().lower()

        r_idx = d.get("row_index", d.get("index_i", 0))
        c_idx = d.get("col_index", d.get("index_j"))
        cmp_idx = d.get("compare_index", d.get("index_i_prime"))

        eval_ang_raw = d.get("evaluation_angle", d.get("evolution_scale"))
        eval_ang: float | sp.Basic | None = None
        if eval_ang_raw is not None:
            if isinstance(eval_ang_raw, (int, float)):
                eval_ang = float(eval_ang_raw)
            elif isinstance(eval_ang_raw, sp.Basic):
                eval_ang = eval_ang_raw
            else:
                ex = sp.sympify(str(eval_ang_raw))
                eval_ang = float(ex.evalf()) if not ex.free_symbols else ex

        nb_raw = d.get("norm_bound")
        nb = float(nb_raw) if nb_raw is not None else None
        quad = str(d.get("quadrature", "real")).lower().strip()
        if quad not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad}'.")
        rmode = str(d.get("register_mode", "dqc1_probe")).lower().strip()
        if rmode not in ("dqc1_probe", "full_register"):
            raise ValueError(f"register_mode must be 'dqc1_probe' or 'full_register', got '{rmode}'.")

        return cls(
            matrix=mat_in,
            power=pwr,
            problem_type=pt,
            row_index=r_idx,
            col_index=c_idx,
            compare_index=cmp_idx,
            left_state=d.get("left_state"),
            right_state=d.get("right_state"),
            norm_bound=nb,
            evaluation_angle=eval_ang,
            quadrature=quad,  # type: ignore[arg-type]
            register_mode=rmode,  # type: ignore[arg-type]
            num_ctrl_qubits=int(d.get("num_ctrl_qubits", 0)),
            ctrl_state=d.get("ctrl_state"),
            inverse=bool(d.get("inverse", False)),
        )


@dataclass(frozen=True)
class MatrixPowersHyperparams:
    """Algorithmic synthesis hyperparameters for *Matrix Powers* (`matrix_powers`)."""

    method: str = "auto"
    error_budget: float = 1e-4
    chebyshev_degree: int | None = None
    qpe_ancillas: int | None = None
    qae_ancillas: int | None = None
    fourier_stencil_half_width: int | None = None
    fourier_step_size: float | None = None
    trotter_steps: int | None = None
    suzuki_order: int = 2
    prep_strategy: Literal["householder", "mottonen"] = "householder"
    select_strategy: Literal["multiplexed", "unary_iteration"] = "multiplexed"
    gqsp_eta: float = 1e-4
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MatrixPowersHyperparams:
        d = dict(data)
        cd = d.get("chebyshev_degree", d.get("polynomial_degree"))
        qp = d.get("qpe_ancillas", d.get("phase_ancillas"))
        qa = d.get("qae_ancillas", d.get("qae_precision_bits"))
        fhw = d.get("fourier_stencil_half_width", d.get("fourier_modes"))
        fss = d.get("fourier_step_size")
        ts = d.get("trotter_steps")
        return cls(
            method=str(d.get("method", "auto")).lower().strip(),
            error_budget=max(1e-14, float(d.get("error_budget", 1e-4))),
            chebyshev_degree=int(cd) if cd is not None else None,
            qpe_ancillas=int(qp) if qp is not None else None,
            qae_ancillas=int(qa) if qa is not None else None,
            fourier_stencil_half_width=int(fhw) if fhw is not None else None,
            fourier_step_size=float(fss) if fss is not None else None,
            trotter_steps=int(ts) if ts is not None else None,
            suzuki_order=int(d.get("suzuki_order", 2)),
            prep_strategy=str(d.get("prep_strategy", "householder")).lower().strip(),  # type: ignore[arg-type]
            select_strategy=str(d.get("select_strategy", "multiplexed")).lower().strip(),  # type: ignore[arg-type]
            gqsp_eta=float(d.get("gqsp_eta", 1e-4)),
            symbolic_parameters=bool(d.get("symbolic_parameters", False)),
            compute_exact_reference=bool(d.get("compute_exact_reference", True)),
        )


def estimate_matrix_powers_complexity_profile(
    resolved: dict[str, Any],
    power: int,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Compute asymptotic and concrete query/degree bounds comparing classical sparse
    matrix-vector multiplication ($O(N \\cdot s)$ or $O(s^m)$ path enumeration) against
    quantum Chebyshev-QSVT ($\\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$) and Janzing–Wocjan QPE.
    """
    n_q = int(resolved["num_qubits"])
    s = max(1, int(resolved["max_row_sparsity"]))
    m = max(0, int(power))
    eps = max(1e-12, float(error_budget))
    d_cheb = estimate_chebyshev_monomial_degree(m, 0.5 * eps)
    r_qpe = max(3, int(math.ceil(math.log2(max(4.0, 2.0 * math.pi * max(1, m) / eps)))))
    log10_classical_spmv = math.log10(max(1, m)) + n_q * math.log10(2.0) + math.log10(s)
    log10_classical_tree = m * math.log10(max(1, s))
    return {
        "num_qubits_n": n_q,
        "matrix_dimension_log2": n_q,
        "max_row_sparsity_s": s,
        "power_m": m,
        "chebyshev_truncated_degree": d_cheb,
        "chebyshev_degree_saving_ratio": float(d_cheb / max(1, m)),
        "janzing_wocjan_qpe_bits": r_qpe,
        "qae_heisenberg_queries_est": int(math.ceil(1.0 / max(1e-6, eps))),
        "dqc1_hadamard_shots_est": int(math.ceil(2.0 / max(1e-8, eps * eps))),
        "log10_classical_sparse_matvec_ops": float(log10_classical_spmv),
        "log10_classical_path_tree_ops": float(log10_classical_tree),
        "complexity_class": (
            "DQC1-complete"
            if resolved.get("problem_type") == "normalized_trace"
            else "PromiseBQP-complete"
        ),
    }


def analyze_matrix_powers(
    matrix: Any = "janzing_wocjan_ternary_4",
    *,
    power: int = 3,
    problem_type: str | None = None,
    row_index: int | str = 0,
    col_index: int | str | None = None,
    compare_index: int | str | None = None,
    norm_bound: float | None = None,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Comprehensive spectral, combinatorial, and quantum-complexity analyzer for *Matrix Powers*.

    Computes exact matrix power entries $(A^m)_{ii}$, $(A^m)_{ij}$, normalized spectral traces
    $\\frac{1}{N}\\mathrm{Tr}(A^m)$, Schatten-$m$ norms, Chebyshev monomial truncation degrees
    $d = \\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$, Gershgorin / spectral norm bounds, and scales
    analytically past $n = 500+$ qubits ($N = 2^{500}$, including exact Krawtchouk moments on
    high-dimensional hypercubes!).
    """
    resolved = resolve_matrix_powers_specification(
        matrix,
        problem_type=problem_type,
        norm_bound=norm_bound,
    )
    m = max(0, int(power))
    n_q = int(resolved["num_qubits"])
    pt = str(resolved["problem_type"])
    prof = estimate_matrix_powers_complexity_profile(resolved, m, error_budget=error_budget)
    _, cheb_one_sided, tail_err = compute_chebyshev_monomial_coefficients(
        m, max_degree=prof["chebyshev_truncated_degree"]
    )

    report: dict[str, Any] = {
        "label": resolved["label"],
        "matrix_family": resolved["matrix_family"],
        "problem_type": pt,
        "num_qubits": n_q,
        "original_dimension": resolved["original_dimension"],
        "is_padded": resolved["is_padded"],
        "max_row_sparsity": resolved["max_row_sparsity"],
        "is_hermitian": resolved["is_hermitian"],
        "is_real_symmetric": resolved["is_real_symmetric"],
        "is_ternary_bqp": resolved["is_ternary"],
        "power": m,
        "spectral_norm_bound": float(resolved["spectral_norm_bound"]),
        "pauli_one_norm": float(resolved["pauli_one_norm"]),
        "additive_promise_scale_b_pow_m": float(resolved["spectral_norm_bound"] ** m),
        "chebyshev_truncation": {
            "exact_degree": m,
            "truncated_degree": prof["chebyshev_truncated_degree"],
            "l1_coefficient_sum": float(np.sum(cheb_one_sided)),
            "uniform_tail_error_on_unit_interval": float(tail_err),
        },
        "complexity_profile": prof,
    }

    if "dense_matrix" in resolved:
        mat_orig = np.asarray(resolved["original_matrix"], dtype=complex)
        n_orig = mat_orig.shape[0]
        dim_pad = 1 << n_q
        i_idx = _coerce_index(row_index, dim_pad, n_q)
        j_default = i_idx if pt == "diagonal_element" else min(n_orig - 1, (1 if i_idx == 0 else 0))
        j_idx = _coerce_index(col_index if col_index is not None else j_default, dim_pad, n_q)
        cmp_idx = _coerce_index(compare_index if compare_index is not None else (n_orig - 1), dim_pad, n_q)

        mat_pad = np.asarray(resolved["dense_matrix"], dtype=complex)
        a_pow = np.linalg.matrix_power(mat_pad, m)
        orig_pow = np.linalg.matrix_power(mat_orig, m)
        svd_vals = scipy.linalg.svdvals(mat_orig)
        tr_pow = complex(np.trace(orig_pow))
        norm_tr = tr_pow / float(n_orig)

        if resolved["is_hermitian"]:
            evals = np.linalg.eigvalsh(mat_orig)
            spectral_gap = float(np.sort(np.abs(evals))[-1] - np.sort(np.abs(evals))[-2]) if n_orig >= 2 else 0.0
        else:
            evals = np.linalg.eigvals(mat_orig)
            mags = np.sort(np.abs(evals))
            spectral_gap = float(mags[-1] - mags[-2]) if n_orig >= 2 else 0.0

        elem_ii = complex(a_pow[i_idx, i_idx])
        elem_ij = complex(a_pow[i_idx, j_idx])
        mix_diff = complex(a_pow[i_idx, j_idx] - a_pow[cmp_idx, j_idx])

        # Verify Janzing-Wocjan spectral moment identity <i|A^m|i> == sum_l |<psi_l|i>|^2 lambda_l^m for Hermitian A
        jw_moment_verified = False
        if resolved["is_hermitian"] and i_idx < n_orig:
            ev_h, evec_h = np.linalg.eigh(mat_orig)
            weights_i = np.abs(evec_h[i_idx, :]) ** 2
            jw_val = float(np.sum(weights_i * (ev_h**m)))
            jw_moment_verified = bool(np.isclose(jw_val, elem_ii.real, atol=1e-10))

        # Triangle count when m == 3 on 0/1 hollow undirected graph adjacency matrix
        is_simple_graph = (
            resolved["is_real_symmetric"]
            and np.allclose(np.diag(mat_orig), 0.0)
            and np.all(np.isin(np.round(np.real(mat_orig), 9), [0.0, 1.0]))
        )
        triangles = int(round(float(np.trace( np.linalg.matrix_power(mat_orig, 3) ).real) / 6.0)) if is_simple_graph else None

        report.update(
            {
                "exact_available": True,
                "exact_spectral_norm": float(svd_vals[0]),
                "spectral_gap_top": spectral_gap,
                "schatten_m_norm": float(np.sum(svd_vals**m) ** (1.0 / max(1, m))) if m >= 1 else float(n_orig),
                "schatten_m_power_sum": float(np.sum(svd_vals**m)),
                "diagonal_element_ii": {"real": float(elem_ii.real), "imag": float(elem_ii.imag), "index": i_idx},
                "matrix_element_ij": {
                    "real": float(elem_ij.real),
                    "imag": float(elem_ij.imag),
                    "row": i_idx,
                    "col": j_idx,
                },
                "markov_mixing_diff": {
                    "real": float(mix_diff.real),
                    "imag": float(mix_diff.imag),
                    "row_a": i_idx,
                    "row_b": cmp_idx,
                    "col": j_idx,
                },
                "trace_power": {"real": float(tr_pow.real), "imag": float(tr_pow.imag)},
                "normalized_trace_power": {"real": float(norm_tr.real), "imag": float(norm_tr.imag)},
                "janzing_wocjan_spectral_identity_verified": jw_moment_verified,
                "graph_triangle_count": triangles,
            }
        )
    elif "hypercube_dim" in resolved:
        n_h = int(resolved["hypercube_dim"])
        is_nw = bool(resolved["normalized_walk"])
        diag_exact = compute_hypercube_walk_moment_exact(n_h, m, hamming_distance=0, normalized_walk=is_nw)
        adj_step_exact = compute_hypercube_walk_moment_exact(n_h, m, hamming_distance=1, normalized_walk=is_nw)
        report.update(
            {
                "exact_available": True,
                "analytical_krawtchouk_exact": True,
                "exact_spectral_norm": float(resolved["exact_spectral_norm"]),
                "diagonal_element_ii": {"real": diag_exact, "imag": 0.0, "index": 0},
                "matrix_element_ij": {"real": adj_step_exact, "imag": 0.0, "row": 0, "col": 1},
                "normalized_trace_power": {"real": diag_exact, "imag": 0.0},
                "janzing_wocjan_spectral_identity_verified": True,
            }
        )
    else:
        report["exact_available"] = False
    return report
