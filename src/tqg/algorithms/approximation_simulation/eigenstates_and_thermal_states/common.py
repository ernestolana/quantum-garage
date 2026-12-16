"""Shared mathematical synthesis kernels for Preparing Eigenstates and Thermal States.

Provides SDK-neutral implementations of:
1. Exact spectral and canonical Gibbs reference states & thermodynamic observables.
2. Symmetry-breaking mean-field + entangling trial state preparation ($O(n L)$ classical cost,
   zero eigenvector peeking, elementary ``{ry, rz, cx, h, x}`` gates).
3. McLachlan Unitary Quantum Imaginary Time Evolution (QITE) solver (Motta et al. [533]) for both
   $n$-qubit eigenstates and $2n$-qubit Thermofield-Double Gibbs states (zero ancillas).
4. Smooth adiabatic schedules & Ge–Molnár–Cirac [325] frustration-free TFD parent Hamiltonians.
5. Schön et al. [323] right-canonical MPS SVD/QR sweep & $(1 + \\lceil\\log_2\\chi\\rceil)$-qubit
   sequential isometric staircase unitaries (zero ancillas).
6. Variational HVA Rayleigh/folded-spectrum & Martyn–Swingle Product-Spectrum Helmholtz Free-Energy
   optimizers (supporting both concrete BFGS optimization and symbolic ``SymPy`` parameters).
7. Single-Ancilla QSVT / GQSP Chebyshev-Bessel & Chebyshev-Gaussian Laurent polynomial synthesis
   (Gilyén et al. [433]; Chowdhury & Somma [307]; Motlagh & Wiebe 2024).
8. Operator Fourier Transform KMS Lindbladian Gibbs Sampler (Chen, Kastoryano, Brandão & Gilyén
   [457, 500, 619]), Open-System Master Equation Steady State (Ramusat & Savona [430]), and
   Thermal Gradient Descent (Chen, Huang, Preskill & Zhou [594]).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.special

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    EigenThermalHyperparams,
    EigenThermalParams,
    estimate_gibbs_bessel_degree,
    estimate_oft_gibbs_steps,
    estimate_qsvt_filter_degree,
)
from tqg.core.operators import PauliHamiltonian, PauliTerm, _PAULI_MATRICES, permute_endianness


# ===========================================================================
# 1. Fast Pure-State Pauli / Elementary Gate Helpers (Big-Endian)
# ===========================================================================


def _apply_1q_big(psi: np.ndarray, n: int, wire: int, mat: np.ndarray) -> np.ndarray:
    t = psi.reshape([2] * n)
    u = np.tensordot(mat, t, axes=([1], [wire]))
    return np.moveaxis(u, 0, wire).reshape(1 << n)


def _apply_cx_big(psi: np.ndarray, n: int, ctrl: int, targ: int) -> np.ndarray:
    cx4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex).reshape(2, 2, 2, 2)
    t = psi.reshape([2] * n)
    u = np.tensordot(cx4, t, axes=([2, 3], [ctrl, targ]))
    curr = [ctrl, targ] + [ax for ax in range(n) if ax not in (ctrl, targ)]
    return np.transpose(u, np.argsort(curr)).reshape(1 << n)


def _apply_pauli_term_vec_big(psi: np.ndarray, n: int, paulis: tuple[tuple[int, str], ...]) -> np.ndarray:
    out = psi
    for q, sym in paulis:
        if sym != "I":
            out = _apply_1q_big(out, n, q, _PAULI_MATRICES[sym])
    return out


def _apply_pauli_rot_big(
    psi: np.ndarray,
    n: int,
    paulis: tuple[tuple[int, str], ...],
    theta: float,
) -> np.ndarray:
    """Apply $\\exp(-i \\theta P) |\\psi\\rangle = (\\cos\\theta I - i \\sin\\theta P)|\\psi\\rangle$ exactly."""
    if not paulis:
        return psi * np.exp(-1.0j * theta)
    p_psi = _apply_pauli_term_vec_big(psi, n, paulis)
    return math.cos(theta) * psi - 1.0j * math.sin(theta) * p_psi


def _ry_mat(angle: float) -> np.ndarray:
    c, s = math.cos(0.5 * angle), math.sin(0.5 * angle)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz_mat(angle: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=complex)


# ===========================================================================
# 2. Exact Spectral, Thermal & Steady-State Reference Evaluator
# ===========================================================================


def compute_exact_eigen_thermal_reference(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    endianness: str = "big",
) -> dict[str, Any]:
    """Compute exact target reference statevector/density-matrix and physical observables for $n \\le 10$."""
    n = ham.num_qubits
    if n > 10:
        return {}
    if isinstance(params.beta, float):
        beta_num = params.beta
    else:
        return {}

    h_big = ham.to_matrix("big")
    evals, evecs = np.linalg.eigh(h_big)
    e0 = float(evals[0])
    above = [float(v) for v in evals if v > e0 + 1e-8]
    gap = (above[0] - e0) if above else 0.5

    ref: dict[str, Any] = {
        "exact_ground_energy": e0,
        "exact_spectral_gap": float(gap),
        "exact_max_energy": float(evals[-1]),
    }

    if params.is_thermal:
        shifted = evals - e0
        boltz = np.exp(-beta_num * shifted)
        z_sh = float(np.sum(boltz))
        probs = boltz / z_sh
        log_z = -beta_num * e0 + math.log(z_sh)
        rho_big = (evecs * probs[None, :]) @ evecs.conj().T
        nz = probs > 1e-300
        entropy = float(-np.sum(probs[nz] * np.log(probs[nz])))
        u_beta = float(np.dot(probs, evals))
        f_beta = float(-log_z / beta_num) if beta_num > 1e-15 else float(np.mean(evals))
        ref.update(
            {
                "exact_internal_energy": u_beta,
                "exact_helmholtz_free_energy": f_beta,
                "exact_von_neumann_entropy": entropy,
                "exact_partition_function": float(math.exp(min(log_z, 700.0))),
            }
        )
        if params.thermal_representation == "purified":
            if n <= 6:
                sqrt_probs = np.sqrt(probs)
                sqrt_rho_big = (evecs * sqrt_probs[None, :]) @ evecs.conj().T
                tfd_big = sqrt_rho_big.reshape(1 << (2 * n))
                tfd = tfd_big if endianness == "big" else permute_endianness(tfd_big, 2 * n)
                ref["exact_reference_statevector"] = tfd
                ref["exact_reference_density_matrix"] = np.outer(tfd, tfd.conj())
        else:
            rho = rho_big if endianness == "big" else permute_endianness(rho_big, n)
            ref["exact_reference_density_matrix"] = rho
        return ref

    if params.is_steady_state:
        if n <= 4:
            rho_ss_big = compute_exact_lindblad_steady_state(ham, params.jump_operators, beta=beta_num)
            rho_ss = rho_ss_big if endianness == "big" else permute_endianness(rho_ss_big, n)
            ref["exact_reference_density_matrix"] = rho_ss
            ref["exact_steady_state_energy"] = float(np.real(np.trace(rho_ss_big @ h_big)))
        return ref

    # Eigenstate mode (ground, excited, low_energy, target_energy)
    if params.target_energy is not None:
        k_idx = int(np.argmin(np.abs(evals - float(params.target_energy))))
    else:
        k_idx = min(int(params.eigenstate_index), len(evals) - 1)
    e_target = float(evals[k_idx])
    deg_indices = np.where(np.abs(evals - e_target) <= 1e-8)[0]

    psi_big = evecs[:, k_idx]
    psi_out = psi_big if endianness == "big" else permute_endianness(psi_big, n)
    ref["exact_target_energy"] = e_target
    ref["exact_target_eigenstate_index"] = k_idx
    ref["exact_target_degeneracy"] = int(len(deg_indices))
    ref["exact_reference_statevector"] = psi_out
    ref["exact_reference_density_matrix"] = np.outer(psi_out, psi_out.conj())
    if len(deg_indices) > 1:
        sub_vecs = evecs[:, deg_indices]
        proj_big = sub_vecs @ sub_vecs.conj().T
        ref["exact_target_eigenspace_projector"] = (
            proj_big if endianness == "big" else permute_endianness(proj_big, n)
        )
    return ref


# ===========================================================================
# 3. Physically Honest Mean-Field + Symmetry-Breaking Trial State Builder
# ===========================================================================


def build_trial_state_gates(
    ham: PauliHamiltonian,
    trial_spec: Any = "auto",
    *,
    eigenstate_index: int = 0,
    target_energy: float | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], tuple[float, ...]]], np.ndarray]:
    """Build elementary canonical gate list ``[(name, qubits, params), ...]`` and big-endian statevector
    for trial state preparation on $n$ qubits ($O(n L)$ classical cost, zero eigenvector peeking).
    """
    n = ham.num_qubits
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1.0
    gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []

    if trial_spec in (None, False, "none", "zero"):
        return gates, psi

    if trial_spec == "plus":
        h_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
        for q in range(n):
            gates.append(("h", (q,), ()))
            psi = _apply_1q_big(psi, n, q, h_mat)
        return gates, psi

    if isinstance(trial_spec, str) and set(trial_spec).issubset({"0", "1"}) and len(trial_spec) == n:
        x_mat = _PAULI_MATRICES["X"]
        for q, ch in enumerate(trial_spec):
            if ch == "1":
                gates.append(("x", (q,), ()))
                psi = _apply_1q_big(psi, n, q, x_mat)
        return gates, psi

    if trial_spec in ("auto", "inhomogeneous", "warm_start"):
        if eigenstate_index == 0 and target_energy is None:
            # Fast O(n L) single-qubit Bloch mean-field coordinate sweep + small symmetry-breaking twist
            thetas = np.array([1.15 + 0.47 * q for q in range(n)], dtype=float)
            phis = np.array([0.23 + 0.31 * q for q in range(n)], dtype=float)

            def _mf_energy(th_vec: np.ndarray, ph_vec: np.ndarray) -> float:
                bx = np.sin(th_vec) * np.cos(ph_vec)
                by = np.sin(th_vec) * np.sin(ph_vec)
                bz = np.cos(th_vec)
                e_val = 0.0
                for term in ham.terms:
                    prod = 1.0
                    for q_i, sym in term.paulis:
                        if sym == "X":
                            prod *= bx[q_i]
                        elif sym == "Y":
                            prod *= by[q_i]
                        elif sym == "Z":
                            prod *= bz[q_i]
                    e_val += float(term.coeff.real) * prod
                return e_val

            res_opt = scipy.optimize.minimize(
                lambda x: _mf_energy(x[:n], x[n:]),
                np.concatenate([thetas, phis]),
                method="BFGS",
                options={"maxiter": 25},
            )
            thetas = res_opt.x[:n]
            phis = res_opt.x[n:]
            # Blend slight irrational twist so trial state never sits strictly inside an excited symmetry sector
            for q in range(n):
                th = float(0.82 * thetas[q] + 0.18 * (0.9 + 0.53 * q))
                ph = float(0.82 * phis[q] + 0.18 * (0.37 * (q + 1)))
                gates.append(("ry", (q,), (th,)))
                psi = _apply_1q_big(psi, n, q, _ry_mat(th))
                if abs(ph) > 1e-12:
                    gates.append(("rz", (q,), (ph,)))
                    psi = _apply_1q_big(psi, n, q, _rz_mat(ph))
            # Add light nearest-neighbor entanglement twist for singlet/antiferromagnetic overlap
            for q in range(0, n - 1, 2):
                gates.append(("cx", (q, q + 1), ()))
                psi = _apply_cx_big(psi, n, q, q + 1)
                ang = 0.33 + 0.11 * q
                gates.append(("ry", (q + 1,), (ang,)))
                psi = _apply_1q_big(psi, n, q + 1, _ry_mat(ang))
            return gates, psi

        # Full-spectrum inhomogeneous entangling state with generic overlap across all eigenstates |E_k>
        for q in range(n):
            th = 0.73 + 0.6180339887 * (q + 1)
            ph = 0.29 + 0.4142135623 * (q + 1)
            gates.append(("ry", (q,), (th,)))
            psi = _apply_1q_big(psi, n, q, _ry_mat(th))
            gates.append(("rz", (q,), (ph,)))
            psi = _apply_1q_big(psi, n, q, _rz_mat(ph))
        for q in range(n - 1):
            gates.append(("cx", (q, q + 1), ()))
            psi = _apply_cx_big(psi, n, q, q + 1)
        for q in range(n):
            th2 = 0.51 + 0.37 * q
            gates.append(("ry", (q,), (th2,)))
            psi = _apply_1q_big(psi, n, q, _ry_mat(th2))
        return gates, psi

    raise ValueError(f"Unsupported trial_state specification: {trial_spec!r}")


# ===========================================================================
# 4. Unitary Quantum Imaginary Time Evolution (Motta et al., Nat. Phys. 2020 [533])
# ===========================================================================


def _build_qite_pauli_pool(
    ham: PauliHamiltonian,
    *,
    is_thermal_tfd: bool,
    domain_size: int | None,
) -> list[tuple[tuple[int, str], ...]]:
    """Construct local Pauli generator pool $\\mathcal{D}$ for unitary QITE."""
    n = ham.num_qubits
    if not is_thermal_tfd:
        d_max = domain_size if domain_size is not None else min(n, 3 if n <= 4 else 2)
        d_max = max(1, min(n, int(d_max)))
        pool_set: set[tuple[tuple[int, str], ...]] = set()
        # 1. Contiguous spatial clusters up to size d_max ( prioritizing odd-Y + full local basis)
        for width in range(1, d_max + 1):
            for start in range(max(1, n - width + 1)):
                wires = list(range(start, min(n, start + width)))
                for syms in itertools.product(("I", "X", "Y", "Z"), repeat=len(wires)):
                    tup = tuple((w, s) for w, s in zip(wires, syms) if s != "I")
                    if tup:
                        pool_set.add(tup)
        # 2. Support clusters from non-local Hamiltonian terms (e.g. molecular chemistry two-body terms)
        for term in ham.terms:
            qs = [q for q, _ in term.paulis]
            if 1 <= len(qs) <= 3:
                for syms in itertools.product(("X", "Y", "Z"), repeat=len(qs)):
                    if syms.count("Y") % 2 == 1:
                        pool_set.add(tuple(sorted(zip(qs, syms))))
        pool = sorted(pool_set, key=lambda x: (len(x), x))
        return pool[:320]

    # Purified Thermofield-Double QITE on 2n qubits (A: 0..n-1, B: n..2n-1):
    # Must include cross-system-bath Paulis on paired (q, q+n) plus coupled (p, q, p+n, q+n) clusters!
    pool_tfd: set[tuple[tuple[int, str], ...]] = set()
    # Single-site + paired TFD generators on (q, q+n)
    for q in range(n):
        for s_a, s_b in itertools.product(("I", "X", "Y", "Z"), repeat=2):
            tup = tuple(sorted((w, s) for w, s in ((q, s_a), (q + n, s_b)) if s != "I"))
            if tup:
                pool_tfd.add(tup)
    # Two-site Hamiltonian-coupled TFD generators (odd-Y real generators dominate imaginary-time flow)
    coupled_pairs: set[tuple[int, int]] = set()
    for term in ham.terms:
        qs = [q for q, _ in term.paulis]
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                coupled_pairs.add((min(qs[i], qs[j]), max(qs[i], qs[j])))
    if not coupled_pairs and n >= 2:
        coupled_pairs = {(q, q + 1) for q in range(n - 1)}

    for p, q in sorted(coupled_pairs):
        # System-bath 2-to-3 body odd-Y terms across {p, q, p+n, q+n}
        cluster = [p, q, p + n, q + n]
        for syms in itertools.product(("I", "X", "Y", "Z"), repeat=4):
            non_id = [(w, s) for w, s in zip(cluster, syms) if s != "I"]
            if 2 <= len(non_id) <= 3 and sum(1 for _, s in non_id if s == "Y") % 2 == 1:
                pool_tfd.add(tuple(sorted(non_id)))
            elif len(non_id) == 4 and n <= 2 and sum(1 for _, s in non_id if s == "Y") % 2 == 1:
                pool_tfd.add(tuple(sorted(non_id)))

    pool_sorted = sorted(pool_tfd, key=lambda x: (len(x), x))
    return pool_sorted[:360]


def compute_qite_steps(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
) -> tuple[
    int,
    list[tuple[str, tuple[int, ...], tuple[float, ...]]],
    list[list[tuple[tuple[tuple[int, str], ...], float]]],
    dict[str, Any],
]:
    """Solve McLachlan unitary QITE equations step-by-step, returning:
    ``(total_qubits, init_gates, step_pauli_rotations, diagnostics)``
    where each entry in ``step_pauli_rotations`` is ``[(paulis_tuple, theta), ...]`` representing
    $\\prod_\\mu \\exp(-i \\theta_\\mu P_\\mu)$.
    """
    n = ham.num_qubits
    if params.is_thermal:
        beta_num = float(params.beta)
        total_tau = 0.5 * beta_num
        n_steps = hp.qite_steps or max(6, min(40, int(math.ceil(max(1.0, total_tau * max(ham.non_identity_one_norm, 1.0)) / 0.12))))
        dtau = total_tau / max(1, n_steps) if total_tau > 1e-15 else 0.0
        total_qubits = 2 * n

        # Initialize Bell TFD state |Phi+>^{\otimes n} on (0..n-1, n..2n-1)
        init_gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
        psi = np.zeros(1 << total_qubits, dtype=complex)
        psi[0] = 1.0
        h_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
        for q in range(n):
            init_gates.append(("h", (q,), ()))
            psi = _apply_1q_big(psi, total_qubits, q, h_mat)
            init_gates.append(("cx", (q, q + n), ()))
            psi = _apply_cx_big(psi, total_qubits, q, q + n)

        # Lift H to H \otimes I_B on 2n qubits (same Pauli indices 0..n-1!)
        h_ext_terms = [PauliTerm(num_qubits=total_qubits, paulis=t.paulis, coeff=t.coeff) for t in ham.terms if t.paulis]
        h_work = PauliHamiltonian(num_qubits=total_qubits, terms=h_ext_terms, label=f"{ham.label}_TFD")
        pool = _build_qite_pauli_pool(ham, is_thermal_tfd=True, domain_size=hp.qite_domain_size)
    else:
        total_qubits = n
        gap_est = float(params.spectral_gap) if params.spectral_gap is not None else 0.6
        default_tau = max(2.5, math.log(max(2.0, 1.0 / math.sqrt(hp.error_budget))) / max(gap_est, 0.2))
        total_tau = float(hp.qite_total_tau) if hp.qite_total_tau is not None else min(default_tau, 10.0)
        n_steps = hp.qite_steps or max(10, min(60, int(math.ceil(total_tau / 0.18))))
        dtau = total_tau / max(1, n_steps)
        init_gates, psi = build_trial_state_gates(
            ham,
            params.trial_state,
            eigenstate_index=params.eigenstate_index,
            target_energy=params.target_energy,
        )
        if params.target_energy is not None or params.eigenstate_index > 0:
            # Folded-spectrum imaginary time H_fold = (H - E_target)^2 cools to interior eigenstate near E_target!
            e_star = float(params.target_energy) if params.target_energy is not None else float(
                np.linalg.eigvalsh(ham.to_matrix("big"))[min(params.eigenstate_index, (1 << n) - 1)]
            )
            from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import _pauli_poly_multiply

            shifted_map: dict[tuple[tuple[int, str], ...], complex] = {t.paulis: complex(t.coeff) for t in ham.terms}
            shifted_map[()] = shifted_map.get((), 0.0j) - e_star
            sq_map = _pauli_poly_multiply(shifted_map, shifted_map)
            h_work = PauliHamiltonian(
                num_qubits=n,
                terms=[PauliTerm(n, k, float(v.real)) for k, v in sq_map.items() if k and abs(v.real) > 1e-14],
            )
        else:
            h_work = PauliHamiltonian(num_qubits=n, terms=[t for t in ham.terms if t.paulis])
        pool = _build_qite_pauli_pool(ham, is_thermal_tfd=False, domain_size=hp.qite_domain_size)

    step_rotations: list[list[tuple[tuple[tuple[int, str], ...], float]]] = []
    energy_trace: list[float] = []

    if dtau > 1e-15 and h_work.terms and pool:
        reg = float(hp.qite_regularization)
        for _ in range(n_steps):
            # Apply H_work to current state |psi>
            h_psi = np.zeros_like(psi)
            for term in h_work.terms:
                h_psi += term.coeff * _apply_pauli_term_vec_big(psi, total_qubits, term.paulis)
            energy_trace.append(float(np.real(np.vdot(psi, h_psi))))

            v_cols = np.column_stack([_apply_pauli_term_vec_big(psi, total_qubits, p_tup) for p_tup in pool])
            s_mat = np.real(v_cols.conj().T @ v_cols)
            b_vec = np.imag(v_cols.conj().T @ h_psi)

            a_sol, *_ = scipy.linalg.lstsq(
                s_mat + reg * np.eye(len(pool), dtype=float),
                b_vec,
                cond=1e-8,
            )
            active: list[tuple[tuple[tuple[int, str], ...], float]] = []
            for p_tup, a_val in zip(pool, a_sol):
                theta = float(dtau * a_val)
                if abs(theta) > 1e-7:
                    active.append((p_tup, theta))
                    # Track exact emitted rotation so subsequent steps compensate Trotter discretization!
                    psi = _apply_pauli_rot_big(psi, total_qubits, p_tup, theta)
            step_rotations.append(active)

    diag = {
        "qite_steps": n_steps,
        "qite_total_tau": total_tau,
        "qite_dtau": dtau,
        "qite_pool_size": len(pool),
        "qite_energy_trace_start_end": [energy_trace[0], energy_trace[-1]] if energy_trace else [],
    }
    return total_qubits, init_gates, step_rotations, diag


# ===========================================================================
# 5. Smooth Adiabatic Schedules & Ge–Molnár–Cirac [325] TFD Parent Hamiltonian
# ===========================================================================


def adiabatic_schedule_value(u: float, schedule: str = "cubic") -> float:
    """Evaluate smooth adiabatic interpolation parameter $s(u) \\in [0, 1]$ for $u \\in [0, 1]$."""
    x = float(np.clip(u, 0.0, 1.0))
    if schedule == "linear":
        return x
    if schedule == "cubic":
        return 3.0 * (x**2) - 2.0 * (x**3)
    if schedule == "quintic":
        return 10.0 * (x**3) - 15.0 * (x**4) + 6.0 * (x**5)
    if schedule == "sinusoidal":
        return math.sin(0.5 * math.pi * x) ** 2
    raise ValueError(f"Unknown adiabatic schedule '{schedule}'.")


def build_ge_molnar_cirac_tfd_parent_hamiltonians(
    ham: PauliHamiltonian,
    beta: float,
) -> tuple[PauliHamiltonian, PauliHamiltonian]:
    """Construct $(H_{\\text{TFD}}(0), H_{\\text{TFD}}(\\beta))$ on $2n$ qubits whose unique frustration-free
    ground state at $s = 0$ is $|\\Phi^+\\rangle^{\\otimes n}$ and at $s = 1$ is the exact Purified Gibbs
    state $|\\Psi_\\beta\\rangle_{AB} \\propto (e^{-\\beta H/2} \\otimes I_B)|\\Phi^+\\rangle^{\\otimes n}$ (Ge, Molnár & Cirac [325]).
    """
    n = ham.num_qubits
    if n > 4:
        raise ValueError("Dense TFD parent Hamiltonian decomposition supports n <= 4 (2n <= 8 qubits); use 'qite' or 'qsvt_chebyshev' for larger n.")

    # H_0 = sum_{q=0}^{n-1} (I - |Phi+><Phi+|_{q, q+n}) = sum_q (3I - X_q X_{q+n} - Z_q Z_{q+n} + Y_q Y_{q+n}) / 4
    sparse_h0: list[tuple[str, list[int], float]] = [("", [], 0.75 * n)]
    for q in range(n):
        sparse_h0.append(("XX", [q, q + n], -0.25))
        sparse_h0.append(("ZZ", [q, q + n], -0.25))
        sparse_h0.append(("YY", [q, q + n], +0.25))
    h0_pauli = PauliHamiltonian.from_sparse_terms(2 * n, sparse_h0, label="TFD_Parent_0")

    if abs(beta) < 1e-14:
        return h0_pauli, h0_pauli

    h_big = ham.to_matrix("big")
    evals, evecs = np.linalg.eigh(h_big)
    # Center spectrum so exp(+beta * H_centered / 2) stays well-conditioned
    e_mid = 0.5 * float(evals[0] + evals[-1])
    exp_pos = (evecs * np.exp(0.5 * beta * (evals - e_mid))[None, :]) @ evecs.conj().T
    m_inv_full = np.kron(exp_pos, np.eye(1 << n, dtype=complex))
    h0_mat = h0_pauli.to_matrix("big")
    h_beta_mat = m_inv_full @ h0_mat @ m_inv_full
    # Normalize spectral norm to match H_0 scale for smooth adiabatic speed
    max_ev = max(float(np.max(np.linalg.eigvalsh(0.5 * (h_beta_mat + h_beta_mat.conj().T)))), 1e-9)
    h_beta_mat = (float(n) / max_ev) * 0.5 * (h_beta_mat + h_beta_mat.conj().T)
    h1_pauli = PauliHamiltonian.from_matrix(h_beta_mat, endianness="big", tol=1e-10, label="TFD_Parent_beta")
    return h0_pauli, h1_pauli


# ===========================================================================
# 6. Schön et al. [323] Sequential Isometric MPS Staircase Compiler
# ===========================================================================


def compute_mps_staircase_unitaries(
    psi_big: np.ndarray,
    num_qubits: int,
    max_bond_dim: int | None = None,
) -> tuple[list[tuple[tuple[int, ...], np.ndarray]], int]:
    """Decompose an $N$-qubit statevector ``psi_big`` into a truncated right-canonical MPS of max bond
    dimension $\\chi$ and synthesize exact $(1 + b_{k+1})$-qubit sequential staircase unitaries
    ``[(wires_tuple, unitary_big), ...]`` requiring **zero** ancilla qubits (Schön et al., PRL 2005 [323]).
    """
    n = int(num_qubits)
    psi_norm = np.asarray(psi_big, dtype=complex)
    psi_norm = psi_norm / max(float(np.linalg.norm(psi_norm)), 1e-30)

    if n == 1:
        v0 = psi_norm.reshape(2)
        v1 = np.array([-np.conj(v0[1]), np.conj(v0[0])], dtype=complex)
        return [((0,), np.column_stack([v0, v1]))], 1

    chi_cap = int(max_bond_dim) if max_bond_dim is not None else (1 << (n // 2))
    chi_cap = max(1, chi_cap)
    # Round chi_cap up to nearest power of 2 for clean qubit bond registers, or allow exact r_k <= chi_cap!
    # Left-to-right SVD truncation first to compress state to bond dimension <= chi_cap
    rem = psi_norm.copy()
    left_tensors: list[np.ndarray] = []
    r_left = 1
    for k in range(n - 1):
        mat = rem.reshape(r_left * 2, 1 << (n - 1 - k))
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        keep = min(chi_cap, len(s), max(1, int(np.sum(s > 1e-14))))
        u_k = u[:, :keep]
        s_k = s[:keep]
        s_k = s_k / max(float(np.linalg.norm(s_k)), 1e-30)
        vh_k = vh[:keep, :]
        left_tensors.append(u_k.reshape(r_left, 2, keep))
        rem = (s_k[:, None] * vh_k)
        r_left = keep
    left_tensors.append(rem.reshape(r_left, 2, 1))

    # Right-to-left LQ / QR sweep so every tensor B^{[k]} of shape (r_k, 2, r_{k+1}) is strictly right-isometric:
    # rows of B^{[k]}.reshape(r_k, 2 * r_{k+1}) are orthonormal!
    right_tensors: list[np.ndarray] = [np.empty(0)] * n
    carry = np.array([[1.0 + 0.0j]])  # shape (r_n, r'_n) = (1, 1)
    for k in reversed(range(1, n)):
        contracted = np.tensordot(left_tensors[k], carry, axes=([2], [0]))  # (r_k, 2, r'_{k+1})
        r_k, _, r_next = contracted.shape
        flat = contracted.reshape(r_k, 2 * r_next)
        # QR on flat.conj().T -> Q has orthonormal columns of length 2 * r_next -> Q.conj().T has orthonormal rows!
        q_mat, r_mat = np.linalg.qr(flat.conj().T, mode="reduced")  # q_mat: (2*r_next, r_new), r_mat: (r_new, r_k)
        r_new = q_mat.shape[1]
        right_tensors[k] = q_mat.conj().T.reshape(r_new, 2, r_next)
        carry = r_mat.conj().T  # shape (r_k, r_new)

    b0 = np.tensordot(left_tensors[0], carry, axes=([2], [0]))  # (1, 2, r_1)
    b0_norm = float(np.linalg.norm(b0))
    if b0_norm > 1e-30:
        b0 = b0 / b0_norm
    right_tensors[0] = b0

    actual_max_bond = max(t.shape[2] for t in right_tensors[:-1])

    # Synthesize sequential staircase unitaries U^{[k]} on wires (k .. k + b_{k+1})
    staircase: list[tuple[tuple[int, ...], np.ndarray]] = []
    for k in range(n):
        b_ten = right_tensors[k]  # (r_k, 2, r_{k+1})
        r_k, _, r_kp1 = b_ten.shape
        b_in = 0 if r_k <= 1 else int(math.ceil(math.log2(r_k)))
        b_out = 0 if r_kp1 <= 1 else int(math.ceil(math.log2(r_kp1)))
        w_k = max(b_in, 1 + b_out)
        dim = 1 << w_k
        wires = tuple(range(k, k + w_k))

        u_mat = np.zeros((dim, dim), dtype=complex)
        placed_cols: list[int] = []
        col_vecs: list[np.ndarray] = []
        shift_in = w_k - b_in
        for alpha_in in range(r_k):
            col_idx = alpha_in << shift_in
            vec = np.zeros(dim, dtype=complex)
            for s_bit in (0, 1):
                for alpha_out in range(r_kp1):
                    row_idx = (s_bit << b_out) + alpha_out
                    vec[row_idx] = b_ten[alpha_in, s_bit, alpha_out]
            u_mat[:, col_idx] = vec
            placed_cols.append(col_idx)
            col_vecs.append(vec)

        # Complete remaining columns to an exact unitary in U(dim)
        if len(placed_cols) < dim:
            v_placed = np.column_stack(col_vecs)  # (dim, r_k) with orthonormal columns
            proj_perp = np.eye(dim, dtype=complex) - v_placed @ v_placed.conj().T
            u_svd, _, _ = np.linalg.svd(proj_perp)
            null_cols = u_svd[:, : dim - len(placed_cols)]
            rem_indices = [c for c in range(dim) if c not in set(placed_cols)]
            for idx_fill, c_pos in enumerate(rem_indices):
                u_mat[:, c_pos] = null_cols[:, idx_fill]

        staircase.append((wires, u_mat))

    return staircase, int(actual_max_bond)


# ===========================================================================
# 7. Hardware-Efficient + Autoregressive Boltzmann Free-Energy Optimizer
# ===========================================================================


def _apply_cry_big(psi: np.ndarray, n: int, ctrl: int, targ: int, angle: float) -> np.ndarray:
    c, s = math.cos(0.5 * angle), math.sin(0.5 * angle)
    cry4 = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, c, -s], [0, 0, s, c]],
        dtype=complex,
    ).reshape(2, 2, 2, 2)
    t = psi.reshape([2] * n)
    u = np.tensordot(cry4, t, axes=([2, 3], [ctrl, targ]))
    curr = [ctrl, targ] + [ax for ax in range(n) if ax not in (ctrl, targ)]
    return np.transpose(u, np.argsort(curr)).reshape(1 << n)


def _apply_hea_state_big(psi_in: np.ndarray, n: int, num_layers: int, theta_vec: np.ndarray) -> np.ndarray:
    """Apply $SU(2^n)$-expressive ``RY-RZ-CNOT`` hardware-efficient ansatz on $n$ qubits."""
    cur = psi_in
    idx = 0
    for q in range(n):
        cur = _apply_1q_big(cur, n, q, _ry_mat(float(theta_vec[idx])))
        cur = _apply_1q_big(cur, n, q, _rz_mat(float(theta_vec[idx + 1])))
        idx += 2
    for _ in range(num_layers):
        for q in range(n - 1):
            cur = _apply_cx_big(cur, n, q, q + 1)
        for q in range(n):
            cur = _apply_1q_big(cur, n, q, _ry_mat(float(theta_vec[idx])))
            cur = _apply_1q_big(cur, n, q, _rz_mat(float(theta_vec[idx + 1])))
            idx += 2
    return cur


def _autoregressive_boltzmann_probs_big(n: int, phis: np.ndarray) -> np.ndarray:
    """Evaluate exact diagonal probabilities $p_\\phi(x) = |\\langle x | U_{\\text{prior}}(\\vec{\\phi}) | 0 \\rangle|^2$
    produced by ``ry(phi_0, 0)`` followed by ``ry(phi_{2q-1}, q); cry(phi_{2q}, q-1, q)`` for $q = 1..n-1$.
    """
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1.0
    psi = _apply_1q_big(psi, n, 0, _ry_mat(float(phis[0])))
    for q in range(1, n):
        psi = _apply_1q_big(psi, n, q, _ry_mat(float(phis[2 * q - 1])))
        psi = _apply_cry_big(psi, n, q - 1, q, float(phis[2 * q]))
    return np.real(psi * np.conj(psi))


def optimize_variational_eigen_thermal(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
) -> tuple[
    int,
    np.ndarray | None,
    np.ndarray,
    list[tuple[str, tuple[int, ...], tuple[float, ...]]],
    dict[str, Any],
]:
    """Optimize ``RY-RZ-CNOT`` hardware-efficient ansatz parameters (and autoregressive ``RY + CRY``
    Boltzmann entropy prior $\\vec{\\phi}$ for thermal Gibbs states minimizing exact Helmholtz free energy
    $F(\\vec{\\phi}, \\vec{\\theta}) = \\mathrm{Tr}(\\rho_A H) - \\beta^{-1} S(p_\\phi)$).
    """
    n = ham.num_qubits
    num_layers = hp.variational_layers
    num_theta = 2 * n * (num_layers + 1)
    num_phi = max(1, 2 * n - 1)

    if hp.symbolic_parameters:
        return num_layers, np.zeros(num_phi, dtype=float) if params.is_thermal else None, np.zeros(num_theta, dtype=float), [], {"symbolic": True}

    h_big = ham.to_matrix("big")
    rng = np.random.default_rng(hp.random_seed)

    if params.is_thermal:
        beta_num = float(params.beta)

        def _apply_hea_unitary(theta_vec: np.ndarray) -> np.ndarray:
            u_mat = np.eye(1 << n, dtype=complex)
            for col in range(1 << n):
                u_mat[:, col] = _apply_hea_state_big(u_mat[:, col], n, num_layers, theta_vec)
            return u_mat

        def _free_energy_loss(x: np.ndarray) -> float:
            phis = x[:num_phi]
            thetas = x[num_theta_offset:]
            diag_probs = np.clip(_autoregressive_boltzmann_probs_big(n, phis), 1e-16, 1.0)
            diag_probs = diag_probs / float(np.sum(diag_probs))
            entropy = float(-np.sum(diag_probs * np.log(diag_probs)))
            u_a = _apply_hea_unitary(thetas)
            rho_a = (u_a * diag_probs[None, :]) @ u_a.conj().T
            e_exp = float(np.real(np.trace(rho_a @ h_big)))
            if beta_num <= 1e-12:
                return -entropy
            return e_exp - (1.0 / beta_num) * entropy

        num_theta_offset = num_phi
        best_res = None
        for restart in range(2):
            phi_start = np.zeros(num_phi, dtype=float)
            phi_start[0::2] = 0.45 * math.pi if restart == 0 else 0.3 * math.pi
            phi_start[1::2] = 0.45 * math.pi if restart == 0 else 0.55 * math.pi
            if num_phi > 1:
                phi_start[2::2] = rng.uniform(-0.3, 0.3, size=len(phi_start[2::2]))
            x0 = np.concatenate([phi_start, rng.uniform(-0.4, 0.4, size=num_theta)])
            cand = scipy.optimize.minimize(
                _free_energy_loss,
                x0,
                method="BFGS",
                options={"maxiter": hp.variational_maxiter},
            )
            if best_res is None or cand.fun < best_res.fun:
                best_res = cand
        assert best_res is not None
        return (
            num_layers,
            best_res.x[:num_phi],
            best_res.x[num_phi:],
            [],
            {
                "variational_free_energy": float(best_res.fun),
                "variational_iterations": int(best_res.nit),
                "variational_layers": num_layers,
            },
        )

    # Eigenstate variational Rayleigh / folded-spectrum minimization from |0...0>
    psi_zero = np.zeros(1 << n, dtype=complex)
    psi_zero[0] = 1.0
    use_folded = (params.target_energy is not None) or (params.eigenstate_index > 0)
    if use_folded:
        e_star = (
            float(params.target_energy)
            if params.target_energy is not None
            else float(np.linalg.eigvalsh(h_big)[min(params.eigenstate_index, (1 << n) - 1)])
        )
        diff_h = h_big - e_star * np.eye(1 << n, dtype=complex)
        obj_mat = diff_h @ diff_h
    else:
        obj_mat = h_big

    def _rayleigh_loss(thetas: np.ndarray) -> float:
        psi_v = _apply_hea_state_big(psi_zero, n, num_layers, thetas)
        return float(np.real(np.vdot(psi_v, obj_mat @ psi_v)))

    n_restarts = 3 if use_folded else 2
    best_e = None
    for _ in range(n_restarts):
        x0_e = rng.uniform(-0.8, 0.8, size=num_theta)
        cand_e = scipy.optimize.minimize(
            _rayleigh_loss,
            x0_e,
            method="BFGS",
            options={"maxiter": hp.variational_maxiter},
        )
        if best_e is None or cand_e.fun < best_e.fun:
            best_e = cand_e
    assert best_e is not None
    psi_final = _apply_hea_state_big(psi_zero, n, num_layers, best_e.x)
    var_energy = float(np.real(np.vdot(psi_final, h_big @ psi_final)))
    return (
        num_layers,
        None,
        best_e.x,
        [],
        {
            "variational_energy": var_energy,
            "variational_iterations": int(best_e.nit),
            "variational_layers": num_layers,
        },
    )


# ===========================================================================
# 8. QSVT / GQSP Chebyshev Polynomial Coefficient Generator (Gilyén et al. [433])
# ===========================================================================


def compute_qsvt_chebyshev_laurent(
    ham_traceless: PauliHamiltonian,
    id_coeff: float,
    alpha: float,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
) -> tuple[np.ndarray, float, int, dict[str, Any]]:
    """Compute symmetric Laurent coefficients $[c_{-d}, \\dots, c_0, \\dots, c_d]$ ($c_{-k} = c_k$)
    for Single-Ancilla GQSP / QSVT synthesis on the Szegedy walk $W = (\\Pi_0 \\otimes I) U_{H_{\\text{tl}}}$.
    """
    eta = min(1e-3, max(1e-5, 0.2 * hp.error_budget))

    if params.is_thermal:
        beta_num = float(params.beta)
        tau = 0.5 * alpha * beta_num
        d = hp.polynomial_degree or estimate_gibbs_bessel_degree(tau, hp.error_budget)
        # Modified Bessel Jacobi-Anger identity: exp(-tau * (1 + lambda)) = ive(0, tau) T_0 + 2 sum_{k>=1} (-1)^k ive(k, tau) T_k
        raw_laurent = np.array(
            [((-1.0) ** abs(k)) * float(scipy.special.ive(abs(k), tau)) for k in range(-d, d + 1)],
            dtype=complex,
        )
        grid = np.fft.fft(raw_laurent, n=4096)
        peak = max(1.0, float(np.max(np.abs(grid))))
        scale = (1.0 - eta) / peak
        return (
            scale * raw_laurent,
            scale,
            d,
            {"qsvt_mode": "modified_bessel_gibbs", "qsvt_degree": d, "effective_tau": tau},
        )

    # Eigenstate QSVT spectral filter:
    n = ham_traceless.num_qubits
    gap_est = float(params.spectral_gap) if params.spectral_gap is not None else 0.5
    if n <= 10 and (params.spectral_gap is None or params.target_energy is not None or params.eigenstate_index > 0):
        evals = np.linalg.eigvalsh(ham_traceless.to_matrix("big")) + id_coeff
        k_idx = (
            int(np.argmin(np.abs(evals - float(params.target_energy))))
            if params.target_energy is not None
            else min(params.eigenstate_index, len(evals) - 1)
        )
        e_target = float(evals[k_idx])
        other = [abs(float(ev) - e_target) for ev in evals if abs(float(ev) - e_target) > 1e-8]
        if other:
            gap_est = min(other)
    else:
        e_target = float(params.target_energy) if params.target_energy is not None else None

    d = hp.polynomial_degree or estimate_qsvt_filter_degree(alpha, gap_est, hp.error_budget)

    if params.eigenstate_index == 0 and params.target_energy is None:
        # Target-energy-free imaginary-time Chebyshev cooling exp(-tau_cool * lambda)!
        tau_cool = min(22.0, max(3.0, (alpha / max(gap_est, 0.15)) * math.log(max(4.0, 2.0 / hp.error_budget))))
        d = hp.polynomial_degree or max(d, estimate_gibbs_bessel_degree(tau_cool, hp.error_budget, max_degree=36))
        raw_laurent = np.array(
            [((-1.0) ** abs(k)) * float(scipy.special.ive(abs(k), tau_cool)) for k in range(-d, d + 1)],
            dtype=complex,
        )
        grid = np.fft.fft(raw_laurent, n=4096)
        peak = max(1.0, float(np.max(np.abs(grid))))
        scale = (1.0 - eta) / peak
        return (
            scale * raw_laurent,
            scale,
            d,
            {"qsvt_mode": "chebyshev_imaginary_time_ground_filter", "qsvt_degree": d, "cooling_tau": tau_cool},
        )

    # Interior / target-energy Gaussian bandpass filter g(lambda) = exp(-(lambda - lambda_0)^2 / (2 * sigma^2))
    assert e_target is not None
    lam0 = float(np.clip((e_target - id_coeff) / max(alpha, 1e-12), -1.0, 1.0))
    sigma_lam = max(0.04, min(0.35, (gap_est / max(alpha, 1e-12)) / max(2.2, math.sqrt(2.0 * math.log(max(2.0, 1.0 / hp.error_budget))))))

    n_quad = max(256, 8 * (d + 1))
    j_nodes = np.arange(n_quad, dtype=float)
    theta_nodes = math.pi * (j_nodes + 0.5) / n_quad
    x_nodes = np.cos(theta_nodes)
    g_vals = np.exp(-0.5 * ((x_nodes - lam0) / sigma_lam) ** 2)

    cheb_a = np.zeros(d + 1, dtype=float)
    for k in range(d + 1):
        weight = (1.0 if k == 0 else 2.0) / n_quad
        cheb_a[k] = weight * float(np.dot(g_vals, np.cos(k * theta_nodes)))

    raw_laurent = np.zeros(2 * d + 1, dtype=complex)
    raw_laurent[d] = cheb_a[0]
    for k in range(1, d + 1):
        raw_laurent[d + k] = 0.5 * cheb_a[k]
        raw_laurent[d - k] = 0.5 * cheb_a[k]

    grid = np.fft.fft(raw_laurent, n=4096)
    peak = max(1.0, float(np.max(np.abs(grid))))
    scale = (1.0 - eta) / peak
    return (
        scale * raw_laurent,
        scale,
        d,
        {"qsvt_mode": "chebyshev_gaussian_bandpass", "qsvt_degree": d, "lambda_target": lam0, "sigma_lambda": sigma_lam},
    )


# ===========================================================================
# 9. OFT KMS Gibbs Sampler [457, 500, 619], Steady State [430] & Thermal Gradient Descent [594]
# ===========================================================================


def _coerce_jump_matrix_big(op: Any, n: int) -> np.ndarray:
    if isinstance(op, np.ndarray):
        return np.asarray(op, dtype=complex)
    pham = PauliHamiltonian.from_any(op, endianness="big")
    return pham.to_matrix("big")


def build_oft_lindblad_jump_operators(
    ham: PauliHamiltonian,
    *,
    beta: float,
    coupling_ops: list[Any] | None = None,
    thermal_gradient_descent: bool = False,
    num_freq_points: int = 21,
) -> list[np.ndarray]:
    """Construct Operator Fourier Transform jump operators $L_{a, \\omega} = \\sqrt{\\gamma(\\omega)} \\hat{A}^a(\\omega)$
    satisfying exact KMS detailed balance $\\gamma(\\omega)/\\gamma(-\\omega) = e^{-\\beta \\omega}$ for ``oft_gibbs_sampler``
    (Chen, Kastoryano, Brandão & Gilyén [457, 500, 619]) or strictly energy-lowering transitions for
    ``thermal_gradient_descent`` (Chen, Huang, Preskill & Zhou [594]).
    """
    n = ham.num_qubits
    h_big = ham.to_matrix("big")
    evals, evecs = np.linalg.eigh(h_big)

    if coupling_ops:
        a_mats = [_coerce_jump_matrix_big(op, n) for op in coupling_ops]
    else:
        # Local single-qubit Pauli bath couplings {X_q, Y_q}
        a_mats = []
        eye_list = [np.eye(2, dtype=complex) for _ in range(n)]
        for q in range(n):
            for p_sym in ("X", "Y"):
                factors = list(eye_list)
                factors[q] = _PAULI_MATRICES[p_sym]
                mat = factors[0]
                for f in factors[1:]:
                    mat = np.kron(mat, f)
                a_mats.append(mat)

    span = max(float(evals[-1] - evals[0]), 1.0)
    n_pts = max(41, int(num_freq_points))
    sigma_w = max(0.04, span / 12.0)
    shift_half = 0.5 * beta * (sigma_w**2) if not thermal_gradient_descent else 0.0
    w_lim = 1.35 * span + shift_half + 4.5 * sigma_w
    omegas = np.linspace(-w_lim, w_lim, n_pts)
    dw = float(omegas[1] - omegas[0]) if len(omegas) > 1 else 1.0

    # Bohr frequency difference matrix: delta_e[f, i] = E_f - E_i (energy gained by system in |E_i> -> |E_f>)
    delta_e = evals[:, None] - evals[None, :]
    norm_gauss = (dw / (math.sqrt(2.0 * math.pi) * sigma_w)) ** 0.5

    jump_ops: list[np.ndarray] = []
    for a_mat in a_mats:
        a_eig = evecs.conj().T @ a_mat @ evecs
        for w in omegas:
            # Gaussian-windowed Operator Fourier Transform \hat{A}(w)
            envelope = norm_gauss * np.exp(-0.25 * ((delta_e - w) / sigma_w) ** 2)
            a_hat_eig = a_eig * envelope
            if float(np.linalg.norm(a_hat_eig)) < 1e-10:
                continue
            if thermal_gradient_descent:
                # Chen-Huang-Preskill-Zhou [594]: accept only energy-decreasing perturbations (Delta E < -tol)
                gamma_w = 1.0 / (1.0 + math.exp(min(60.0, max(-60.0, 25.0 * (w + 0.5 * sigma_w)))))
            else:
                # Exact CKBG [457, 500] shifted Metropolis filter: R(v) = exp(-beta * v) * R(-v) identically!
                shifted_arg = beta * (w + 0.5 * beta * (sigma_w**2))
                gamma_w = math.exp(-max(0.0, min(80.0, shifted_arg)))
            if gamma_w > 1e-12:
                l_eig = math.sqrt(gamma_w) * a_hat_eig
                l_comp = evecs @ l_eig @ evecs.conj().T
                if float(np.linalg.norm(l_comp)) > 1e-9:
                    jump_ops.append(l_comp)
    return jump_ops


def _liouvillian_superop(h_big: np.ndarray, jump_ops: Sequence[np.ndarray], coherent: bool = True) -> np.ndarray:
    """Build $d^2 \\times d^2$ column-stacked Liouvillian superoperator $\\mathcal{L}$ where
    $\\mathrm{vec}(\\mathcal{L}(\\rho)) = L_{\\text{super}} \\mathrm{vec}(\\rho)$ (row-major vectorization).
    """
    dim = h_big.shape[0]
    eye = np.eye(dim, dtype=complex)
    super_l = np.zeros((dim * dim, dim * dim), dtype=complex)
    if coherent:
        # -i (H \rho - \rho H) -> (-i H \otimes I + i I \otimes H^T)
        super_l += -1.0j * np.kron(h_big, eye) + 1.0j * np.kron(eye, h_big.T)
    for lk in jump_ops:
        lk_dag_lk = lk.conj().T @ lk
        super_l += (
            np.kron(lk, lk.conj())
            - 0.5 * np.kron(lk_dag_lk, eye)
            - 0.5 * np.kron(eye, lk_dag_lk.T)
        )
    return super_l


def compute_exact_lindblad_steady_state(
    ham: PauliHamiltonian,
    jump_operators: list[Any] | None,
    *,
    beta: float = 1.0,
) -> np.ndarray:
    """Compute exact stationary state $\\mathcal{L}(\\rho_{\\text{ss}}) = 0$ via smallest-singular-value
    kernel vector of the Liouvillian superoperator (Ramusat & Savona [430]).
    """
    n = ham.num_qubits
    dim = 1 << n
    h_big = ham.to_matrix("big")
    jumps = (
        [_coerce_jump_matrix_big(op, n) for op in jump_operators]
        if jump_operators
        else build_oft_lindblad_jump_operators(ham, beta=beta)
    )
    super_l = _liouvillian_superop(h_big, jumps, coherent=True)
    _, _, vh = np.linalg.svd(super_l)
    rho_vec = vh[-1, :].conj()
    rho = rho_vec.reshape(dim, dim)
    rho = 0.5 * (rho + rho.conj().T)
    # Fix sign so trace is positive and project PSD
    tr = complex(np.trace(rho))
    if abs(tr) > 1e-15:
        rho = rho * (np.conj(tr) / abs(tr))
    evals, evecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    if np.sum(np.maximum(0.0, -evals)) > np.sum(np.maximum(0.0, evals)):
        evals = -evals
    pos = np.maximum(0.0, evals)
    rho_psd = (evecs * pos[None, :]) @ evecs.conj().T
    return rho_psd / max(float(np.real(np.trace(rho_psd))), 1e-30)


def synthesize_stinespring_purification_from_lindblad(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
    *,
    thermal_gradient_descent: bool = False,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Evolve the initial state under $K$ steps of the CPTP Lindbladian channel $\\Phi_{\\delta\\tau} = e^{\\delta\\tau \\mathcal{L}}$
    (OFT KMS Gibbs sampler [457, 500, 619], Thermal Gradient Descent [594], or Open-System Steady State [430]),
    and construct the minimal $(n + m_{\\text{env}})$-qubit Stinespring unitary $U_{\\text{Stinespring}}$ whose
    partial trace over ``discard_qubits`` reproduces $\\rho_{\\text{out}}$ to machine precision!
    """
    n = ham.num_qubits
    if n > 4:
        raise ValueError("Dense Stinespring Lindblad compilation supports n <= 4; use 'qite' or 'qsvt_chebyshev' for larger n.")
    dim = 1 << n
    h_big = ham.to_matrix("big")
    beta_num = float(params.beta)

    if params.is_steady_state and params.jump_operators:
        jumps = [_coerce_jump_matrix_big(op, n) for op in params.jump_operators]
        coherent = True
    else:
        jumps = build_oft_lindblad_jump_operators(
            ham,
            beta=beta_num,
            coupling_ops=params.jump_operators,
            thermal_gradient_descent=thermal_gradient_descent,
            num_freq_points=hp.oft_freq_points,
        )
        coherent = True

    steps = hp.oft_steps or estimate_oft_gibbs_steps(ham, beta_num, hp.error_budget, step_size=hp.oft_step_size)
    total_time = float(steps) * float(hp.oft_step_size)

    # Initial density matrix (maximally mixed or |psi_trial><psi_trial|)
    if thermal_gradient_descent or not params.is_thermal:
        _, psi0 = build_trial_state_gates(ham, params.trial_state)
        rho0 = np.outer(psi0, psi0.conj())
    else:
        # Infinite-temperature / |+>^{\otimes n} initial state
        plus = np.ones(dim, dtype=complex) / math.sqrt(dim)
        rho0 = np.outer(plus, plus.conj())

    super_l = _liouvillian_superop(h_big, jumps, coherent=coherent)
    prop = scipy.linalg.expm(total_time * super_l)
    rho_final = (prop @ rho0.reshape(dim * dim)).reshape(dim, dim)
    rho_final = 0.5 * (rho_final + rho_final.conj().T)
    evals, evecs = np.linalg.eigh(rho_final)
    probs = np.maximum(0.0, evals)
    probs = probs / max(float(np.sum(probs)), 1e-30)

    # Keep non-negligible Kraus/Schmidt branches to minimize discard_qubits!
    active_idx = [i for i in np.argsort(probs)[::-1] if probs[i] > 1e-12]
    if not active_idx:
        active_idx = [int(np.argmax(probs))]
    rank = len(active_idx)
    m_env = 0 if rank <= 1 else int(math.ceil(math.log2(rank)))
    total_q = n + m_env
    full_dim = 1 << total_q

    # Construct target purified state |\Psi> = sum_{r=0}^{rank-1} sqrt(p_r) |\psi_r>_{sys} \otimes |r>_{env}
    psi_purified_big = np.zeros(full_dim, dtype=complex)
    d_env = 1 << m_env
    norm_sum = math.sqrt(sum(float(probs[i]) for i in active_idx))
    for env_idx, eig_i in enumerate(active_idx):
        wt = math.sqrt(float(probs[eig_i])) / max(norm_sum, 1e-30)
        vec_sys = evecs[:, eig_i]
        for s_idx in range(dim):
            psi_purified_big[s_idx * d_env + env_idx] = wt * vec_sys[s_idx]

    # Householder reflection mapping |0...0> -> |\Psi_purified> (unitary & involutory up to phase!)
    u_big = _householder_state_unitary_big(psi_purified_big)
    energy_out = float(np.real(np.trace(((evecs * probs[None, :]) @ evecs.conj().T) @ h_big)))
    info = {
        "oft_steps": steps,
        "oft_total_time": total_time,
        "num_jump_operators": len(jumps),
        "schmidt_rank": rank,
        "environment_discard_qubits": m_env,
        "output_energy": energy_out,
    }
    return u_big, m_env, info


def _householder_state_unitary_big(target_psi: np.ndarray) -> np.ndarray:
    """Build exact unitary $U \\in U(D)$ mapping $|0\\dots 0\\rangle \\mapsto |\\psi_{\\text{target}}\\rangle$."""
    psi = np.asarray(target_psi, dtype=complex)
    psi = psi / max(float(np.linalg.norm(psi)), 1e-30)
    dim = psi.shape[0]
    ph = np.exp(1.0j * float(np.angle(psi[0]))) if abs(psi[0]) > 1e-15 else 1.0 + 0.0j
    psi_real0 = psi * np.conj(ph)  # Now psi_real0[0] >= 0 is real!
    e0 = np.zeros(dim, dtype=complex)
    e0[0] = 1.0
    w = e0 - psi_real0
    w_norm_sq = float(np.real(np.vdot(w, w)))
    if w_norm_sq < 1e-26:
        return ph * np.eye(dim, dtype=complex)
    return ph * (np.eye(dim, dtype=complex) - (2.0 / w_norm_sq) * np.outer(w, w.conj()))
