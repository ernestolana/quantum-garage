"""Exact linear-algebraic reference evaluators, state-endpoint resolvers, Jordan–Wielandt
chiral dilations, Fornberg central-difference stencils, and QPE/QAE moment decoders for
*Matrix Powers* (`matrix_powers`).
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.linalg

from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    MatrixPowersHyperparams,
    MatrixPowersParams,
    _coerce_index,
    compute_chebyshev_monomial_coefficients,
    compute_hypercube_walk_moment_exact,
    resolve_matrix_powers_specification,
)
from tqg.core.operators import PauliHamiltonian, PauliTerm


def resolve_state_vector_big(
    state_spec: Any,
    num_qubits: int,
    *,
    default_index: int = 0,
) -> np.ndarray:
    """Resolve a computational basis index, bitstring, named state ('zero', 'plus', 'ghz'),
    or 1D complex vector into a normalized $2^n$ big-endian statevector.
    """
    dim = 1 << num_qubits
    if state_spec is None:
        vec = np.zeros(dim, dtype=complex)
        vec[default_index] = 1.0
        return vec
    if isinstance(state_spec, (int, np.integer)):
        idx = _coerce_index(int(state_spec), dim, num_qubits)
        vec = np.zeros(dim, dtype=complex)
        vec[idx] = 1.0
        return vec
    if isinstance(state_spec, str):
        s = state_spec.strip().lower()
        if s == "zero":
            vec = np.zeros(dim, dtype=complex)
            vec[0] = 1.0
            return vec
        if s in ("plus", "uniform"):
            return np.ones(dim, dtype=complex) / math.sqrt(float(dim))
        if s == "ghz":
            vec = np.zeros(dim, dtype=complex)
            vec[0] = 1.0 / math.sqrt(2.0)
            vec[-1] = 1.0 / math.sqrt(2.0)
            return vec
        idx = _coerce_index(state_spec, dim, num_qubits)
        vec = np.zeros(dim, dtype=complex)
        vec[idx] = 1.0
        return vec

    arr = np.asarray(state_spec, dtype=complex).ravel()
    if arr.shape[0] > dim:
        raise ValueError(f"State vector length {arr.shape[0]} exceeds padded Hilbert dimension {dim}.")
    if arr.shape[0] < dim:
        pad = np.zeros(dim, dtype=complex)
        pad[: arr.shape[0]] = arr
        arr = pad
    nrm = float(np.linalg.norm(arr))
    if nrm < 1e-15:
        raise ValueError("State vector must have non-zero Euclidean norm.")
    return arr / nrm


def resolve_problem_endpoints(
    params: MatrixPowersParams,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    """Resolve ``(problem_type, u_vec, v_vec, row_i, col_j, cmp_i, endpoint_scale, is_basis_pair)``
    for the requested Matrix Powers task on $n$ qubits.
    """
    n_q = int(resolved["num_qubits"])
    pt = str(params.problem_type or resolved.get("problem_type", "diagonal_element")).lower().strip()
    n_orig = int(resolved.get("original_dimension", 1 << n_q))
    if n_orig <= 0:
        n_orig = 1 << min(n_q, 30)

    if n_q > 14:
        # High-qubit resource_only regime: avoid allocating 2^n statevectors!
        i_idx = int(params.row_index) if isinstance(params.row_index, int) else 0
        j_def = i_idx if pt == "diagonal_element" else (1 if i_idx == 0 else 0)
        j_idx = int(params.col_index) if isinstance(params.col_index, int) else j_def
        cmp_idx = int(params.compare_index) if isinstance(params.compare_index, int) else max(0, j_idx ^ 1)
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": j_idx,
            "cmp_i": cmp_idx,
            "u_vec": None,
            "v_vec": None,
            "endpoint_scale": math.sqrt(2.0) if (pt == "markov_mixing_diff" and i_idx != cmp_idx) else 1.0,
            "is_basis_pair": params.left_state is None and params.right_state is None and pt != "markov_mixing_diff",
            "is_same_state": (pt == "diagonal_element") or (i_idx == j_idx and pt == "off_diagonal_element"),
        }

    dim = 1 << n_q
    i_idx = _coerce_index(params.row_index, dim, n_q)
    j_default = i_idx if pt == "diagonal_element" else min(n_orig - 1, (1 if i_idx == 0 else 0))
    j_idx = _coerce_index(params.col_index if params.col_index is not None else j_default, dim, n_q)
    cmp_default = min(n_orig - 1, max(0, n_orig - 1 if i_idx != n_orig - 1 else 0))
    cmp_idx = _coerce_index(params.compare_index if params.compare_index is not None else cmp_default, dim, n_q)

    if pt == "diagonal_element":
        j_idx = i_idx
        u_vec = resolve_state_vector_big(i_idx, n_q)
        v_vec = u_vec.copy()
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": i_idx,
            "cmp_i": cmp_idx,
            "u_vec": u_vec,
            "v_vec": v_vec,
            "endpoint_scale": 1.0,
            "is_basis_pair": True,
            "is_same_state": True,
        }

    if pt in ("off_diagonal_element", "singular_value_power"):
        u_vec = resolve_state_vector_big(i_idx, n_q)
        v_vec = resolve_state_vector_big(j_idx, n_q)
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": j_idx,
            "cmp_i": cmp_idx,
            "u_vec": u_vec,
            "v_vec": v_vec,
            "endpoint_scale": 1.0,
            "is_basis_pair": True,
            "is_same_state": (i_idx == j_idx),
        }

    if pt == "markov_mixing_diff":
        v_vec = resolve_state_vector_big(j_idx, n_q)
        if i_idx == cmp_idx:
            u_vec = resolve_state_vector_big(i_idx, n_q)
            ep_scale = 0.0
        else:
            u_vec = np.zeros(dim, dtype=complex)
            u_vec[i_idx] = 1.0 / math.sqrt(2.0)
            u_vec[cmp_idx] = -1.0 / math.sqrt(2.0)
            ep_scale = math.sqrt(2.0)
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": j_idx,
            "cmp_i": cmp_idx,
            "u_vec": u_vec,
            "v_vec": v_vec,
            "endpoint_scale": ep_scale,
            "is_basis_pair": False,
            "is_same_state": False,
        }

    if pt == "bilinear_expectation":
        u_vec = resolve_state_vector_big(params.left_state, n_q, default_index=i_idx)
        v_vec = resolve_state_vector_big(
            params.right_state if params.right_state is not None else params.left_state,
            n_q,
            default_index=j_idx,
        )
        same = bool(np.allclose(u_vec, v_vec, atol=1e-13))
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": j_idx,
            "cmp_i": cmp_idx,
            "u_vec": u_vec,
            "v_vec": v_vec,
            "endpoint_scale": 1.0,
            "is_basis_pair": False,
            "is_same_state": same,
        }

    if pt == "state_action":
        v_vec = resolve_state_vector_big(params.right_state, n_q, default_index=i_idx)
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": i_idx,
            "cmp_i": cmp_idx,
            "u_vec": v_vec,
            "v_vec": v_vec,
            "endpoint_scale": 1.0,
            "is_basis_pair": params.right_state is None,
            "is_same_state": True,
        }

    if pt == "normalized_trace":
        u_vec = resolve_state_vector_big(0, n_q)
        return {
            "problem_type": pt,
            "row_i": i_idx,
            "col_j": j_idx,
            "cmp_i": cmp_idx,
            "u_vec": u_vec,
            "v_vec": u_vec,
            "endpoint_scale": 1.0,
            "is_basis_pair": True,
            "is_same_state": True,
        }

    raise ValueError(
        f"Unknown Matrix Powers problem_type '{pt}'. Expected one of "
        "{'diagonal_element', 'off_diagonal_element', 'bilinear_expectation', "
        "'state_action', 'normalized_trace', 'markov_mixing_diff', 'singular_value_power'}."
    )


def build_jordan_wielandt_hermitian_dilation(
    mat_big: np.ndarray,
    label: str = "jordan_wielandt_dilation",
) -> tuple[PauliHamiltonian, np.ndarray]:
    """Construct the $(n+1)$-qubit Hermitian chiral dilation of a general (possibly non-Hermitian)
    $2^n \\times 2^n$ matrix $A$:

    $$\\tilde{H}_A = \\begin{pmatrix} 0 & A \\\\ A^\\dagger & 0 \\end{pmatrix}$$

    where chiral wire ``0`` indexes the $2 \\times 2$ outer block ($|0\\rangle$ top, $|1\\rangle$ bottom)
    and wires ``1..n`` index the $2^n$-dimensional system space.
    Satisfies $\\tilde{H}_A^{2k} = \\mathrm{diag}((A A^\\dagger)^k, (A^\\dagger A)^k)$ and
    $\\tilde{H}_A^{2k+1} = \\begin{pmatrix} 0 & A(A^\\dagger A)^k \\\\ A^\\dagger(A A^\\dagger)^k & 0 \\end{pmatrix}$.
    """
    from tqg.algorithms.approximation_simulation.matrix_powers.spec import _fast_general_pauli_decomposition

    dim = mat_big.shape[0]
    zeros = np.zeros((dim, dim), dtype=complex)
    dilated = np.block([[zeros, mat_big], [mat_big.conj().T, zeros]])
    n_dil = int(round(math.log2(2 * dim)))
    p_raw = _fast_general_pauli_decomposition(dilated)
    terms = [
        PauliTerm(num_qubits=n_dil, paulis=pt, coeff=float(c.real))
        for pt, c in p_raw
        if abs(c.real) > 1e-13
    ]
    return PauliHamiltonian(num_qubits=n_dil, terms=terms, label=label), dilated


def compute_central_difference_derivative_weights(
    power: int,
    half_width: int | None = None,
    step_dt: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute central finite-difference LCU weights $(t_\\ell, w_\\ell)$ for $\\ell = -K \\dots K$
    such that $\\sum_{\\ell=-K}^K w_\\ell e^{-i A t_\\ell} = A^m + \\mathcal{O}(\\delta t^{2K + 1 - m})$.
    """
    m = max(0, int(power))
    if m == 0:
        return np.array([0.0], dtype=float), np.array([1.0 + 0.0j], dtype=complex)

    k_hw = half_width if half_width is not None else max(2, (m + 1) // 2 + 1)
    k_hw = max((m + 1) // 2, int(k_hw))
    grid = np.arange(-k_hw, k_hw + 1, dtype=float)
    n_pts = len(grid)
    # Solve Vandermonde system sum_l c_tilde[l] * grid[l]^p = m! * delta_{p, m} for p = 0 .. 2*k_hw
    v_mat = np.vstack([grid**p for p in range(n_pts)])
    rhs = np.zeros(n_pts, dtype=float)
    rhs[m] = float(math.factorial(m))
    c_tilde = scipy.linalg.solve(v_mat, rhs)
    dt = max(1e-4, float(step_dt))
    times = grid * dt
    # Since d^m/dt^m exp(-i A t)|_{t=0} = (-i)^m A^m, A^m = (i)^m * d^m/dt^m exp(-i A t)|_{t=0}!
    weights = ((1.0j**m) / (dt**m)) * c_tilde.astype(complex)
    # Drop near-zero weights (e.g. l=0 for odd m)
    keep = np.abs(weights) > 1e-13 * np.max(np.abs(weights))
    return times[keep], weights[keep]


def reconstruct_moments_from_jw_qpe_probabilities(
    probs_big: np.ndarray,
    *,
    num_phase_bits: int,
    qpe_scale_bound: float,
    power: int,
    has_probe: bool = False,
    endpoint_scale: float = 1.0,
) -> dict[str, Any]:
    """Decode Janzing–Wocjan [Zoo #60] phase-estimation outcome probabilities into
    $\\langle u | A^m | v \\rangle$ and the simultaneous moment vector $\\{\\langle u | A^p | v \\rangle\\}_{p=0}^m$.

    - When ``has_probe=False`` (diagonal / same-state case, ``len(probs_big) == 2^r``):
      $\\widehat{M}_p = \\sum_{k=0}^{2^r - 1} P(k) \\hat{\\lambda}_k^p$.
    - When ``has_probe=True`` (single-circuit uncontrolled-QPE off-diagonal / mixing case,
      ``len(probs_big) == 2^{r+1}`` where MSB is ``probe`` $\\in \\{0, 1\\}$):
      $\\widehat{M}_p = \\text{endpoint\\_scale} \\cdot \\sum_{k=0}^{2^r - 1} (P(0, k) - P(1, k)) \\hat{\\lambda}_k^p$.
    """
    r = max(1, int(num_phase_bits))
    n_bins = 1 << r
    arr = np.asarray(probs_big, dtype=float).ravel()

    if has_probe:
        p0 = arr[:n_bins]
        p1 = arr[n_bins : 2 * n_bins]
        signed_weights = float(endpoint_scale) * (p0 - p1)
    else:
        signed_weights = float(endpoint_scale) * arr[:n_bins]

    ks = np.arange(n_bins, dtype=int)
    ks_signed = np.where(ks < (n_bins // 2), ks, ks - n_bins)
    eig_grid = (2.0 * float(qpe_scale_bound) / float(n_bins)) * ks_signed.astype(float)

    m = max(0, int(power))
    moments = [float(np.dot(signed_weights, eig_grid**p)) for p in range(m + 1)]
    return {
        "estimated_power_value": float(moments[m]),
        "estimated_moment_table": moments,
        "qpe_eigenvalue_grid_min": float(np.min(eig_grid)),
        "qpe_eigenvalue_grid_max": float(np.max(eig_grid)),
        "qpe_phase_resolution": float(2.0 * qpe_scale_bound / n_bins),
    }


def evaluate_exact_matrix_power_quantity(
    params: MatrixPowersParams,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact classical ground-truth quantities for small-to-moderate $N$ (or analytical
    hypercube walks at arbitrary $n$) for validation and diagnostics.
    """
    endpoints = resolve_problem_endpoints(params, resolved)
    pt = endpoints["problem_type"]
    m = params.power

    if "dense_matrix" not in resolved:
        if "hypercube_dim" in resolved and pt in ("diagonal_element", "off_diagonal_element", "normalized_trace"):
            n_h = int(resolved["hypercube_dim"])
            is_nw = bool(resolved["normalized_walk"])
            dist = 0 if pt in ("diagonal_element", "normalized_trace") else (endpoints["row_i"] ^ endpoints["col_j"]).bit_count()
            val_h = compute_hypercube_walk_moment_exact(n_h, m, hamming_distance=dist, normalized_walk=is_nw)
            return {
                "exact_available": True,
                "exact_target_complex": complex(val_h, 0.0),
                "exact_statevector": None,
            }
        return {"exact_available": False, "exact_target_complex": None, "exact_statevector": None}

    mat_pad = np.asarray(resolved["dense_matrix"], dtype=complex)
    mat_orig = np.asarray(resolved["original_matrix"], dtype=complex)
    n_orig = int(mat_orig.shape[0])

    if pt == "singular_value_power":
        # Even m = 2k -> ((A^\dagger A)^k)_{i, j}; Odd m = 2k+1 -> (A (A^\dagger A)^k)_{i, j}
        k_half = m // 2
        ata_k = np.linalg.matrix_power(mat_pad.conj().T @ mat_pad, k_half)
        op_mat = ata_k if (m % 2 == 0) else (mat_pad @ ata_k)
        target_c = complex(op_mat[endpoints["row_i"], endpoints["col_j"]])
        return {
            "exact_available": True,
            "exact_target_complex": target_c,
            "exact_statevector": None,
        }

    a_pow = np.linalg.matrix_power(mat_pad, m)
    if pt == "normalized_trace":
        if m == 0:
            tr_c = complex(float(n_orig), 0.0)
        else:
            tr_c = complex(np.trace(np.linalg.matrix_power(mat_orig, m)))
        return {
            "exact_available": True,
            "exact_target_complex": tr_c / float(n_orig),
            "exact_unnormalized_trace": tr_c,
            "exact_statevector": None,
        }

    if pt == "state_action":
        v_vec = endpoints["v_vec"]
        raw_out = a_pow @ v_vec
        nrm = float(np.linalg.norm(raw_out))
        norm_sv = raw_out / nrm if nrm > 1e-15 else v_vec.copy()
        return {
            "exact_available": True,
            "exact_target_complex": complex(nrm, 0.0),
            "exact_action_norm": nrm,
            "exact_statevector": norm_sv,
        }

    u_vec = endpoints["u_vec"]
    v_vec = endpoints["v_vec"]
    ep_scale = float(endpoints["endpoint_scale"])
    if abs(ep_scale) < 1e-15:
        target_c = 0.0j
    else:
        target_c = ep_scale * complex(np.vdot(u_vec, a_pow @ v_vec))
    return {
        "exact_available": True,
        "exact_target_complex": target_c,
        "exact_statevector": None,
    }


def compute_exact_matrix_powers_reference(
    params: MatrixPowersParams,
    hp: MatrixPowersHyperparams,
    resolved: dict[str, Any],
    *,
    method: str,
    rescaling_factor: float,
    output_encoding: str,
    extra_phase: complex = 1.0 + 0.0j,
) -> dict[str, Any]:
    """Assemble standardized reference diagnostics for a compiled *Matrix Powers* subroutine."""
    _ = hp, method
    ex = evaluate_exact_matrix_power_quantity(params, resolved)
    diag: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": float(extra_phase.real),
        "phase_factor_imag": float(extra_phase.imag),
    }
    if not ex.get("exact_available"):
        return diag

    target_c: complex = ex["exact_target_complex"]
    diag["exact_target_real"] = float(target_c.real)
    diag["exact_target_imag"] = float(target_c.imag)
    diag["exact_target_abs"] = float(abs(target_c))
    diag["exact_power_element_real"] = float(target_c.real)
    diag["exact_power_element_imag"] = float(target_c.imag)
    if "exact_unnormalized_trace" in ex:
        utr = ex["exact_unnormalized_trace"]
        diag["exact_unnormalized_trace_real"] = float(utr.real)
        diag["exact_unnormalized_trace_imag"] = float(utr.imag)
    if ex.get("exact_statevector") is not None:
        diag["exact_reference_statevector"] = ex["exact_statevector"]
        diag["exact_action_norm"] = float(ex["exact_action_norm"])

    # Compute expected raw probe expectation <Z_0> for Hadamard-overlap & QAE benchmarks
    if output_encoding == "hadamard_overlap" and rescaling_factor > 1e-30:
        unphased = target_c / extra_phase if abs(extra_phase) > 1e-15 else target_c
        expected_q = float(unphased.real if params.quadrature == "real" else unphased.imag) / float(rescaling_factor)
        diag["exact_measured_quadrature"] = float(np.clip(expected_q, -1.0, 1.0))
    return diag
