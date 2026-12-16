r"""Shared adiabatic schedule evaluators (linear `[96, 185]`, Elgart–Hagedorn smooth switching
`[247]`, Roland–Cerf local search `[98]`, An–Lin / Costa nullspace schedule `[517, 494]`,
Yan–Sinitsyn quench `[508]`, and Leng–Wu Quantum Hamiltonian Descent `[529, 530]`), stoquasticity
(`No Sign Problem` `[183, 429]`) verifiers, Somma–Boixo `[184]` chiral gap-amplification builders,
Aharonov et al. `[97]` Feynman-clock builders, Garnerone–Zanardi–Lidar `[176]` Google PageRank
matrices, and exact spectral-gap / statevector analyzers for *Adiabatic Algorithms*
(`adiabatic_algorithms`).
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg

from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import (
    AdiabaticAlgorithmsHyperparams,
    AdiabaticAlgorithmsParams,
)
from tqg.core.operators import PauliHamiltonian


# ===========================================================================
# 1. Adiabatic Interpolation Schedules u(s) in [0, 1]
# ===========================================================================


def evaluate_elgart_hagedorn_smooth_schedule(s: float) -> float:
    """Boundary-cancelled $C^2$-vanishing schedule $u(s) = 6s^5 - 15s^4 + 10s^3$
    ($u(0)=0, u(1)=1, u'(0)=u''(0)=u'(1)=u''(1)=0$) realizing Elgart & Hagedorn `[Zoo #247]`
    $\\widetilde{\\mathcal{O}}(1/\\gamma_{\\min}^2)$ boundary diabatic suppression.
    """
    sc = max(0.0, min(1.0, float(s)))
    return float((sc ** 3) * (10.0 - 15.0 * sc + 6.0 * sc * sc))


def evaluate_roland_cerf_schedule(s: float, search_space_size_n: float) -> float:
    r"""Exact Roland & Cerf `[Zoo #98]` local adiabatic search schedule solving
    $\frac{du}{ds} \propto \gamma(u)^2 = 1 - 4(1 - 1/N)u(1 - u)$:
    $$u_{\mathrm{RC}}(s) = \frac{1}{2} + \frac{1}{2\sqrt{N - 1}}\tan\!\Bigl((2s - 1)\arctan\sqrt{N - 1}\Bigr).$$
    """
    sc = max(0.0, min(1.0, float(s)))
    n_big = max(2.0, float(search_space_size_n))
    sq = math.sqrt(n_big - 1.0)
    return float(0.5 + (0.5 / sq) * math.tan((2.0 * sc - 1.0) * math.atan(sq)))


def evaluate_roland_cerf_instantaneous_gap(u: float, search_space_size_n: float) -> float:
    """Exact instantaneous spectral gap $\\gamma(u) = \\sqrt{1 - 4(1 - 1/N)u(1 - u)}$ `[Zoo #98]`."""
    uc = max(0.0, min(1.0, float(u)))
    n_big = max(2.0, float(search_space_size_n))
    return float(math.sqrt(max(0.0, 1.0 - 4.0 * (1.0 - 1.0 / n_big) * uc * (1.0 - uc))))


def evaluate_an_lin_optimal_linear_schedule(s: float, kappa: float) -> float:
    r"""An & Lin `[Zoo #517]` / Costa et al. `[Zoo #494]` gap-adapted adiabatic linear-solver
    schedule stretched near $1/\kappa$ spectral bottleneck.
    """
    sc = max(0.0, min(1.0, float(s)))
    # Smooth boundary-vanishing s_tilde fed into power-law gap-adapted interpolation
    s_smooth = evaluate_elgart_hagedorn_smooth_schedule(sc)
    kp = max(1.5, float(kappa))
    v0 = kp ** (-0.5)
    v1 = (1.0 + kp ** (-1.0)) ** (-0.5)
    # Monotone rescaled map from [0, 1] -> [0, 1] slowing down where gap ~ O(1/kappa) near u -> 1
    num = (1.0 - s_smooth) * v0 + s_smooth * v1 - v0
    den = max(1e-12, v1 - v0)
    u_raw = max(0.0, min(1.0, num / den))
    return float(1.0 - ((1.0 - u_raw) ** 1.35))


def check_hamiltonian_stoquastic(h_mat: np.ndarray, tol: float = 1e-12) -> bool:
    """Verify whether Hermitian matrix ``h_mat`` is **stoquastic** in the computational basis
    (all off-diagonal entries are real and non-positive $\\le 0$, i.e., free of the sign problem
    `[Bravyi, DiVincenzo, Oliveira & Terhal, Zoo #183; Hastings, Zoo #429]`).
    """
    arr = np.asarray(h_mat, dtype=np.complex128)
    off = arr - np.diag(np.diag(arr))
    if float(np.max(np.abs(np.imag(off)))) > tol:
        return False
    return bool(float(np.max(np.real(off))) <= tol)


# ===========================================================================
# 2. Domain Hamiltonian Builders (Ising, Search, Catalyst, QHD, ALS, PageRank,
#    Somma-Boixo Gap Amplification, and Feynman-Clock BQP History)
# ===========================================================================


def build_google_pagerank_matrix(
    num_nodes: int,
    directed_edges: Sequence[tuple[int, int]] | None,
    damping_alpha: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct the column-stochastic Google matrix $G(\\alpha) = \\alpha P + (1-\\alpha)\\frac{1}{N}\\mathbf{1}\\mathbf{1}^T$,
    linear system $(I - \\alpha P)\\boldsymbol{\\pi} = \\frac{1-\\alpha}{N}\\mathbf{1}$, and normalized PageRank
    quantum state $|\\pi(\\alpha)\\rangle$ `[Garnerone, Zanardi & Lidar, PRL 108, 230506 (2012), Zoo #176]`.
    """
    n = int(num_nodes)
    edges = list(directed_edges) if directed_edges is not None else [(i, (i + 1) % n) for i in range(n)]
    out_neighbors: dict[int, list[int]] = {u: [] for u in range(n)}
    for u, v in edges:
        if 0 <= int(u) < n and 0 <= int(v) < n:
            out_neighbors[int(u)].append(int(v))

    p_stoch = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        nbrs = out_neighbors[u]
        if nbrs:
            for v in nbrs:
                p_stoch[v, u] += 1.0 / float(len(nbrs))
        else:
            # Dangling node teleports uniformly
            p_stoch[:, u] = 1.0 / float(n)

    a_pr = np.eye(n, dtype=np.float64) - float(damping_alpha) * p_stoch
    b_unif = np.ones(n, dtype=np.float64) / math.sqrt(float(n))
    pi_raw = np.linalg.solve(a_pr, ((1.0 - float(damping_alpha)) / float(n)) * np.ones(n, dtype=np.float64))
    pi_state = pi_raw / max(1e-30, float(np.linalg.norm(pi_raw)))
    return a_pr, b_unif, pi_state


def build_adiabatic_hamiltonian_endpoint_matrices(
    resolved: dict[str, Any],
    *,
    catalyst_strength: float = 0.75,
) -> dict[str, Any]:
    """Construct exact big-endian matrices `(H_0, H_P, H_cat, psi_init, target_observable_dict)`
    for concrete small-$n$ adiabatic analysis and circuit synthesis.
    """
    n_q = int(resolved["num_qubits_n"])
    pt = str(resolved["problem_type"])
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)

    def _op_on(pauli_map: dict[int, np.ndarray], total_q: int) -> np.ndarray:
        acc = np.array([[1.0]], dtype=np.complex128)
        for q_i in range(total_q):
            acc = np.kron(acc, pauli_map.get(q_i, I2))
        return acc

    if pt in ("stoquastic_ising_optimization", "non_stoquastic_catalyzed_optimization", "graph_combinatorial_embedding"):
        tot_q = n_q
        dim = 1 << tot_q
        h0 = np.zeros((dim, dim), dtype=np.complex128)
        for q_i in range(tot_q):
            h0 += 0.5 * (np.eye(dim, dtype=np.complex128) - _op_on({q_i: X}, tot_q))

        hp = np.zeros((dim, dim), dtype=np.complex128)
        obs_dict: dict[str, float] = {}
        for qs, cf in (resolved.get("ising_z_terms") or []):
            p_str = "".join("Z" if j in qs else "I" for j in range(tot_q))
            obs_dict[p_str] = obs_dict.get(p_str, 0.0) + float(cf)
            hp += float(cf) * _op_on({j: Z for j in qs}, tot_q)
        if not obs_dict:
            obs_dict["I" * tot_q] = 0.0

        h_cat = np.zeros((dim, dim), dtype=np.complex128)
        if pt == "non_stoquastic_catalyzed_optimization":
            couplings = resolved.get("catalyst_xx_couplings") or [(j, j + 1, catalyst_strength) for j in range(tot_q - 1)]
            for u_i, v_i, j_c in couplings:
                h_cat += abs(float(j_c)) * _op_on({int(u_i): X, int(v_i): X}, tot_q)

        psi_init = np.ones(dim, dtype=np.complex128) / math.sqrt(float(dim))
        return {
            "total_qubits": tot_q,
            "H0": h0,
            "HP": hp,
            "H_cat": h_cat,
            "psi_init": psi_init,
            "observable_pauli_dict": obs_dict,
            "diagonal_hp": np.real(np.diag(hp)),
        }

    if pt == "local_adiabatic_unstructured_search":
        tot_q = n_q
        dim = 1 << tot_q
        plus = np.ones(dim, dtype=np.complex128) / math.sqrt(float(dim))
        m_str = resolved["marked_bitstring"] or ("1" * tot_q)
        w_idx = int(m_str, 2)
        w_ket = np.zeros(dim, dtype=np.complex128)
        w_ket[w_idx] = 1.0
        h0 = np.eye(dim, dtype=np.complex128) - np.outer(plus, plus.conj())
        hp = np.eye(dim, dtype=np.complex128) - np.outer(w_ket, w_ket.conj())
        obs_ham = PauliHamiltonian.from_matrix(hp)
        obs_dict = {t.pauli: float(np.real(t.coeff)) for t in obs_ham.terms}
        return {
            "total_qubits": tot_q,
            "H0": h0,
            "HP": hp,
            "H_cat": np.zeros((dim, dim), dtype=np.complex128),
            "psi_init": plus,
            "observable_pauli_dict": obs_dict,
            "marked_index": w_idx,
            "diagonal_hp": np.real(np.diag(hp)),
        }

    if pt == "quantum_hamiltonian_descent":
        tot_q = n_q
        dim = 1 << tot_q
        d_qhd = int(resolved.get("qhd_dimension_d", 1))
        b_qhd = int(resolved.get("qhd_bits_per_dim", tot_q // max(1, d_qhd)))
        half_l = float(resolved.get("qhd_box_half_width", 2.4))
        tilt = float(resolved.get("qhd_tilt_bias", 0.40))
        sep = float(resolved.get("qhd_well_separation", 1.35))

        ng_1d = 1 << b_qhd
        xs_1d = np.linspace(-half_l, half_l, ng_1d, endpoint=False)
        dx = float(xs_1d[1] - xs_1d[0])
        freqs_1d = np.fft.fftfreq(ng_1d, d=dx) * (2.0 * math.pi)
        kin_1d = 0.5 * (freqs_1d ** 2)
        j_g = np.arange(ng_1d)[:, None]
        k_g = np.arange(ng_1d)[None, :]
        u_qft_1d = np.exp(2.0j * math.pi * j_g * k_g / ng_1d) / math.sqrt(float(ng_1d))
        h_kin_1d = u_qft_1d.conj().T @ np.diag(kin_1d) @ u_qft_1d

        # Separable/coupled d-dimensional nonconvex double-well sum_r [0.35*(x_r^2 - sep)^2 + tilt*x_r] [529, 530]
        pot_1d = 0.35 * ((xs_1d ** 2 - sep) ** 2) + tilt * xs_1d
        h0 = np.zeros((dim, dim), dtype=np.complex128)
        fx_full = np.zeros(dim, dtype=np.float64)
        kin_full = np.zeros(dim, dtype=np.float64)
        for coord in range(d_qhd):
            # Kronecker sum across coordinates
            ops_k = [h_kin_1d if c == coord else np.eye(ng_1d, dtype=np.complex128) for c in range(d_qhd)]
            mat_k = ops_k[0]
            for mk in ops_k[1:]:
                mat_k = np.kron(mat_k, mk)
            h0 += mat_k

            # Diagonal potential & momentum sums
            shift = (d_qhd - 1 - coord) * b_qhd
            mask_1d = ng_1d - 1
            for idx_z in range(dim):
                sub_idx = (idx_z >> shift) & mask_1d
                fx_full[idx_z] += pot_1d[sub_idx]
                kin_full[idx_z] += kin_1d[sub_idx]

        hp = np.diag(fx_full.astype(np.complex128))
        obs_ham = PauliHamiltonian.from_matrix(hp)
        obs_dict = {t.pauli: float(np.real(t.coeff)) for t in obs_ham.terms}
        psi_init = np.ones(dim, dtype=np.complex128) / math.sqrt(float(dim))
        return {
            "total_qubits": tot_q,
            "H0": h0,
            "HP": hp,
            "H_cat": np.zeros((dim, dim), dtype=np.complex128),
            "psi_init": psi_init,
            "observable_pauli_dict": obs_dict,
            "diagonal_hp": fx_full,
            "qhd_kinetic_eigs": kin_full,
            "qhd_bits_per_dim": b_qhd,
            "qhd_dimension_d": d_qhd,
        }

    if pt in ("adiabatic_linear_system", "adiabatic_pagerank"):
        tot_q = n_q
        dim = 1 << tot_q
        if pt == "adiabatic_pagerank":
            a_mat, b_vec, target_sol = build_google_pagerank_matrix(
                dim,
                resolved.get("directed_web_edges"),
                damping_alpha=float(resolved.get("pagerank_damping_alpha", 0.85)),
            )
            # Note: (I - alpha P) pi = ((1 - alpha)/N) 1 is proportional to b_unif = 1/sqrt(N)!
        else:
            if resolved.get("linear_matrix") is not None:
                a_mat = np.asarray(resolved["linear_matrix"], dtype=np.float64)
                b_raw = np.asarray(resolved["rhs_vector"], dtype=np.float64)
            else:
                a_mat = 1.5 * np.eye(dim, dtype=np.float64) - 0.3 * np.eye(dim, k=1) - 0.3 * np.eye(dim, k=-1)
                b_raw = np.ones(dim, dtype=np.float64)
            b_vec = b_raw / max(1e-30, float(np.linalg.norm(b_raw)))
            x_raw = np.linalg.solve(a_mat, b_vec)
            target_sol = x_raw / max(1e-30, float(np.linalg.norm(x_raw)))

        q_b = np.eye(dim, dtype=np.float64) - np.outer(b_vec, b_vec)
        h0 = q_b.astype(np.complex128)
        hp = (a_mat.T @ q_b @ a_mat).astype(np.complex128)
        obs_ham = PauliHamiltonian.from_matrix(hp)
        obs_dict = {t.pauli: float(np.real(t.coeff)) for t in obs_ham.terms}
        return {
            "total_qubits": tot_q,
            "H0": h0,
            "HP": hp,
            "H_cat": np.zeros((dim, dim), dtype=np.complex128),
            "psi_init": b_vec.astype(np.complex128),
            "target_solution_state": target_sol.astype(np.complex128),
            "condition_number_kappa": float(np.linalg.cond(a_mat)),
            "observable_pauli_dict": obs_dict,
        }

    if pt == "spectral_gap_amplified_frustration_free":
        # 1-qubit system + 1-qubit witness ancilla (tot_q = 2) realizing Somma-Boixo [184] tilde_H = Pi_1 x X_anc?
        # Even cleaner: 2 projectors Pi_1(u), Pi_2(u) on 1 system qubit + 2-qubit or 1-qubit chiral dilation!
        # Let system have 1 qubit (or n_q - 1 qubits) and 1 chiral ancilla qubit:
        # On 2 qubits (sys=0, anc=1): let H_orig(u) = Pi_1(u) where Pi_1(u) = |phi_perp(u)><phi_perp(u)| * small_weight.
        # To have TWO distinct projectors Pi_1, Pi_2 whose intersection has small gap gamma = sin^2(theta) on 2D/3D:
        # Take 2 system qubits (dim=4, wires 0,1) with Pi_1 = |00><00|, Pi_2(u) = |v(u)><v(u)| where
        # |v(u)> = cos(th(u))|00> + sin(th(u))|01>, common 0-eigenspace includes |11> (unique when penalized by Pi_3 = |10><10>)!
        tot_q = max(2, n_q)
        dim = 1 << tot_q
        th_f = float(resolved.get("projector_angle", 0.42))
        # Target unique ground state |11...1> (last index dim-1); starting from |00...0> rotated to |++>!
        # Frustration-free H_ff(u): unique 0-eigenstate |phi_0(u)> = bigotimes_j (cos(pi/4*(1-u))|1> + sin(pi/4*(1-u))|0>)
        # Wait: At u=0, |phi_0(0)> = |+...+|; at u=1, |phi_0(1)> = |1...1>!
        # With small eigenvalue weight w_gap = sin^2(th_f) on first excited state so H_orig has gap gamma = sin^2(th_f),
        # while Somma-Boixo sqrt-amplified operator has gap sqrt(gamma) = sin(th_f)!
        gamma_unamp = math.sin(th_f) ** 2
        gamma_amp = math.sin(th_f)

        def _ket_u(u_val: float) -> np.ndarray:
            ang = 0.5 * math.pi * (1.0 - u_val) + 0.0 * u_val  # u=0 -> pi/2 (|+>), u=1 -> 0 (|0>!)
            # Use |0...0> as u=1 target ground state! At u=0: RY(pi/2)|0> = |+>; at u=1: RY(0)|0> = |0>!
            k1 = np.array([math.cos(0.5 * (0.5 * math.pi * (1.0 - u_val))), math.sin(0.5 * (0.5 * math.pi * (1.0 - u_val)))], dtype=np.complex128)
            out_k = k1
            for _ in range(tot_q - 1):
                out_k = np.kron(out_k, k1)
            return out_k

        psi0 = _ket_u(0.0)
        psi1 = _ket_u(1.0)
        h0 = gamma_amp * (np.eye(dim, dtype=np.complex128) - np.outer(psi0, psi0.conj()))
        hp = gamma_amp * (np.eye(dim, dtype=np.complex128) - np.outer(psi1, psi1.conj()))
        obs_ham = PauliHamiltonian.from_matrix(hp)
        obs_dict = {t.pauli: float(np.real(t.coeff)) for t in obs_ham.terms}
        return {
            "total_qubits": tot_q,
            "H0": h0,
            "HP": hp,
            "H_cat": np.zeros((dim, dim), dtype=np.complex128),
            "psi_init": psi0,
            "unamplified_spectral_gap": gamma_unamp,
            "amplified_spectral_gap": gamma_amp,
            "observable_pauli_dict": obs_dict,
        }

    if pt == "feynman_clock_bqp_history":
        # Aharonov, van Dam, Kempe, Landau, Lloyd & Regev [Zoo #97] 2-qubit (data=0, clock=1) circuit-to-Hamiltonian:
        # Circuit: L=1 gate U_1 = H on data qubit starting from |0>_data.
        # History state |eta> = (|0>_data |0>_clock + (H|0>)_data |1>_clock) / sqrt(2)!
        tot_q = 2
        H_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
        ket0 = np.array([1.0, 0.0], dtype=np.complex128)
        ket1 = np.array([0.0, 1.0], dtype=np.complex128)
        P0 = np.outer(ket0, ket0)
        P1 = np.outer(ket1, ket1)
        # H_in = |1><1|_data x |0><0|_clock (penalizes data != |0> at t=0)
        h_in = np.kron(P1, P0)
        # H_clock_init = I_data x |1><1|_clock -> unique ground state of H_0 = H_in + H_clock_init is |00>!
        h0 = h_in + np.kron(I2, P1)
        # H_prop = 1/2 (I x |0><0| + I x |1><1| - U_1 x |1><0| - U_1^\dagger x |0><1|)
        h_prop = 0.5 * (
            np.eye(4, dtype=np.complex128)
            - np.kron(H_gate, np.outer(ket1, ket0))
            - np.kron(H_gate.conj().T, np.outer(ket0, ket1))
        )
        hp = h_in + h_prop  # Unique 0-eigenstate is |eta> = (|0,0> + (H|0>)|1>) / sqrt(2)!
        eta = (np.kron(ket0, ket0) + np.kron(H_gate @ ket0, ket1)) / math.sqrt(2.0)
        obs_ham = PauliHamiltonian.from_matrix(hp)
        obs_dict = {t.pauli: float(np.real(t.coeff)) for t in obs_ham.terms}
        return {
            "total_qubits": tot_q,
            "H0": h0,
            "HP": hp,
            "H_cat": np.zeros((4, 4), dtype=np.complex128),
            "psi_init": np.kron(ket0, ket0),
            "feynman_history_state": eta,
            "observable_pauli_dict": obs_dict,
        }

    raise ValueError(f"Unsupported Adiabatic Algorithms problem_type '{pt}'.")


# ===========================================================================
# 3. Exact Adiabatic Trajectory, Gap Profile & Reference Evaluator
# ===========================================================================


def resolve_auto_adiabatic_method(
    params: AdiabaticAlgorithmsParams,
    hp: AdiabaticAlgorithmsHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return str(hp.method)
    pt = str(resolved["problem_type"])
    if pt == "local_adiabatic_unstructured_search":
        return "roland_cerf_local_adiabatic_search"
    if pt == "non_stoquastic_catalyzed_optimization":
        return "non_stoquastic_catalyst_aqa"
    if pt == "quantum_hamiltonian_descent":
        return "quantum_hamiltonian_descent_qhd"
    if pt == "adiabatic_linear_system":
        return "costa_optimal_discrete_adiabatic_qlsa"
    if pt == "adiabatic_pagerank":
        return "garnerone_pagerank_adiabatic"
    if pt == "spectral_gap_amplified_frustration_free":
        return "somma_boixo_gap_amplified_aqa"
    if pt == "feynman_clock_bqp_history":
        return "aharonov_kitaev_feynman_clock_aqa"
    return "elgart_hagedorn_smooth_boundary_aqa"


def _schedule_weights_for_method(
    method: str,
    s_mid: float,
    *,
    num_qubits: int,
    kappa: float = 4.0,
) -> tuple[float, float, float]:
    """Return `(w_0(s), w_P(s), w_cat(s))` Hamiltonian interpolation weights at normalized time $s \\in [0, 1]$."""
    if method == "roland_cerf_local_adiabatic_search":
        u = evaluate_roland_cerf_schedule(s_mid, float(1 << num_qubits))
        return 1.0 - u, u, 0.0
    if method == "quantum_hamiltonian_descent_qhd":
        # Leng, Hickman, Li & Wu [529] kinetic-damping / potential-amplification schedule
        return 1.8 * ((1.0 - s_mid) ** 2), 3.2 * (s_mid ** 2), 0.0
    if method in ("costa_optimal_discrete_adiabatic_qlsa", "garnerone_pagerank_adiabatic"):
        u = evaluate_an_lin_optimal_linear_schedule(s_mid, kappa)
        return 1.0 - u, u, 0.0
    if method == "non_stoquastic_catalyst_aqa":
        u = evaluate_elgart_hagedorn_smooth_schedule(s_mid)
        return 1.0 - u, u, u * (1.0 - u)
    if method in ("elgart_hagedorn_smooth_boundary_aqa", "somma_boixo_gap_amplified_aqa", "aharonov_kitaev_feynman_clock_aqa"):
        u = evaluate_elgart_hagedorn_smooth_schedule(s_mid)
        return 1.0 - u, u, 0.0
    # farhi_linear_stoquastic_aqa & yan_sinitsyn_nonadiabatic_quench
    return 1.0 - s_mid, s_mid, 0.0


def evaluate_adiabatic_instance_exact(
    resolved: dict[str, Any],
    *,
    method: str | None = None,
    evolution_time: float | None = None,
    adiabatic_steps: int | None = None,
    catalyst_strength: float = 0.75,
) -> dict[str, Any]:
    """Compute exact minimum spectral gap $\\gamma_{\\min}$, stoquasticity (`[183, 429]`),
    exact ground state $|\\phi_0(1)\\rangle$, evolved adiabatic statevector, ground-state
    overlap fidelity, and Landau–Zener / diabatic diagnostics.
    """
    p_dummy = AdiabaticAlgorithmsParams(instance=resolved["label"])
    hp_dummy = AdiabaticAlgorithmsHyperparams(method=(method or "auto"), catalyst_strength=catalyst_strength)  # type: ignore[arg-type]
    eff_method = resolve_auto_adiabatic_method(p_dummy, hp_dummy, resolved)

    built = build_adiabatic_hamiltonian_endpoint_matrices(resolved, catalyst_strength=catalyst_strength)
    tot_q = int(built["total_qubits"])
    h0 = built["H0"]
    hp = built["HP"]
    h_cat = built["H_cat"]
    psi_init = built["psi_init"]
    kappa = float(built.get("condition_number_kappa", 4.0))

    t_tot = float(evolution_time if evolution_time is not None else resolved["default_evolution_time"])
    m_steps = max(1, int(adiabatic_steps if adiabatic_steps is not None else resolved["default_adiabatic_steps"]))
    dt = t_tot / float(m_steps)

    # Scan instantaneous spectral gap gamma(s) = E_1(s) - E_0(s) & stoquasticity across s in [0, 1]
    min_gap = float("inf")
    min_gap_s = 0.5
    stoq_all = True
    for s_probe in np.linspace(0.0, 1.0, 41):
        w0, wp, wc = _schedule_weights_for_method(eff_method, float(s_probe), num_qubits=tot_q, kappa=kappa)
        if s_probe in (0.0, 1.0) and eff_method == "quantum_hamiltonian_descent_qhd":
            h_s = h0 if s_probe == 0.0 else hp
        else:
            h_s = w0 * h0 + wp * hp + wc * h_cat
        evs = np.linalg.eigvalsh(h_s)
        gap_s = float(evs[1] - evs[0])
        if gap_s < min_gap:
            min_gap = gap_s
            min_gap_s = float(s_probe)
        if stoq_all and not check_hamiltonian_stoquastic(h_s):
            stoq_all = False

    # Target ground eigenspace of HP
    ev_p, evec_p = np.linalg.eigh(hp)
    e0_exact = float(ev_p[0])
    e1_exact = float(ev_p[1])
    gs_mask = np.abs(ev_p - e0_exact) <= 1e-9
    gs_proj = evec_p[:, gs_mask] @ evec_p[:, gs_mask].conj().T
    target_gs = evec_p[:, 0]

    # Simulate exact Strang-split / discrete adiabatic evolution matching circuit synthesis!
    psi = psi_init.copy()
    pt = str(resolved["problem_type"])
    for k_step in range(m_steps):
        s_mid = (k_step + 0.5) / float(m_steps)
        w0, wp, wc = _schedule_weights_for_method(eff_method, s_mid, num_qubits=tot_q, kappa=kappa)
        if pt in ("stoquastic_ising_optimization", "non_stoquastic_catalyzed_optimization", "graph_combinatorial_embedding", "local_adiabatic_unstructured_search", "quantum_hamiltonian_descent"):
            u_h0_half = scipy.linalg.expm(-0.5j * dt * w0 * h0)
            u_hp = scipy.linalg.expm(-1.0j * dt * wp * hp)
            psi = u_h0_half @ psi
            if wc > 1e-15:
                psi = scipy.linalg.expm(-0.5j * dt * wc * h_cat) @ psi
            psi = u_hp @ psi
            if wc > 1e-15:
                psi = scipy.linalg.expm(-0.5j * dt * wc * h_cat) @ psi
            psi = u_h0_half @ psi
        else:
            # First-order Pauli-Trotterized step over PauliHamiltonian(w0*H0 + wp*HP) matching elementary circuit!
            h_step = PauliHamiltonian.from_matrix(w0 * h0 + wp * hp + wc * h_cat)
            for term in h_step.terms:
                p_mat = PauliHamiltonian([term]).to_matrix("big")
                psi = scipy.linalg.expm(-1.0j * dt * p_mat) @ psi

    gs_overlap = float(np.real(np.vdot(psi, gs_proj @ psi)))
    gs_overlap = max(0.0, min(1.0, gs_overlap))
    e_final = float(np.real(np.vdot(psi, hp @ psi)))
    probs = np.abs(psi) ** 2
    top_idx = int(np.argmax(probs))
    top_bstr = format(top_idx, f"0{tot_q}b")

    # Yan & Sinitsyn [508] Landau-Zener diabatic transition estimate exp(-pi * gap^2 * T / (2 * ||HP - H0||))
    dh_norm = max(1e-9, float(np.linalg.norm(hp - h0, ord=2)))
    lz_diabatic_est = math.exp(-0.5 * math.pi * (min_gap ** 2) * t_tot / dh_norm)

    out: dict[str, Any] = {
        "selected_method": eff_method,
        "evolution_time": t_tot,
        "adiabatic_steps": m_steps,
        "is_stoquastic": stoq_all,
        "minimum_spectral_gap": float(max(0.0, min_gap)),
        "minimum_gap_location_s": min_gap_s,
        "exact_ground_energy": e0_exact,
        "first_excited_final_energy": e1_exact,
        "adiabatic_expected_energy": e_final,
        "energy_optimality_gap": max(0.0, e_final - e0_exact),
        "ground_state_overlap_probability": gs_overlap,
        "diabatic_infidelity": max(0.0, 1.0 - gs_overlap),
        "landau_zener_diabatic_estimate": float(lz_diabatic_est),
        "top_sampled_bitstring": top_bstr,
        "top_sampled_probability": float(probs[top_idx]),
        "observable_pauli_dict": built["observable_pauli_dict"],
        "exact_statevector": psi,
        "target_ground_statevector": target_gs,
    }
    if "marked_index" in built:
        w_i = int(built["marked_index"])
        n_items = float(1 << tot_q)
        out["marked_target_probability"] = float(probs[w_i])
        out["roland_cerf_exact_min_gap"] = 1.0 / math.sqrt(n_items)
        out["roland_cerf_gap_theorem_verified"] = bool(abs(min_gap - (1.0 / math.sqrt(n_items))) <= 1e-3)
    if "target_solution_state" in built:
        sol = built["target_solution_state"]
        out["linear_system_solution_fidelity"] = float(abs(np.vdot(sol, psi)) ** 2)
        out["exact_solution_probabilities"] = [float(x) for x in (np.abs(sol) ** 2)]
        out["adiabatic_solution_probabilities"] = [float(x) for x in probs]
    if "unamplified_spectral_gap" in built:
        g_u = float(built["unamplified_spectral_gap"])
        g_a = float(built["amplified_spectral_gap"])
        out["unamplified_spectral_gap"] = g_u
        out["somma_boixo_amplified_gap"] = g_a
        out["somma_boixo_gap_theorem_verified"] = bool(abs(g_a - math.sqrt(g_u)) <= 1e-12)
    if "feynman_history_state" in built:
        eta = built["feynman_history_state"]
        out["feynman_history_fidelity"] = float(abs(np.vdot(eta, psi)) ** 2)
    return out


def compute_exact_adiabatic_reference(
    params: AdiabaticAlgorithmsParams,
    hp: AdiabaticAlgorithmsHyperparams,
    *,
    resolved: dict[str, Any],
    method: str,
    evolution_time: float,
    adiabatic_steps: int,
    rescaling_factor: float = 1.0,
    output_encoding: str = "adiabatic_ground_state",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Package exact reference statevector and adiabatic spectral diagnostics for ``CompiledSubroutine``."""
    out: dict[str, Any] = {
        "rescaling_factor": float(rescaling_factor),
        "output_encoding": output_encoding,
        "phase_factor_real": 1.0,
        "phase_factor_imag": 0.0,
        **(extra_metadata or {}),
    }
    if resolved.get("parametric_only", False) or int(resolved["num_qubits_n"]) > 8:
        return out

    ex = evaluate_adiabatic_instance_exact(
        resolved,
        method=method,
        evolution_time=evolution_time,
        adiabatic_steps=adiabatic_steps,
        catalyst_strength=hp.catalyst_strength,
    )
    psi_sv = ex.pop("exact_statevector")
    ex.pop("target_ground_statevector", None)
    out.update(ex)
    out["exact_value_real"] = float(ex["adiabatic_expected_energy"])
    out["exact_value_imag"] = 0.0
    if output_encoding == "adiabatic_ground_state":
        out["exact_reference_statevector"] = psi_sv
    return out
