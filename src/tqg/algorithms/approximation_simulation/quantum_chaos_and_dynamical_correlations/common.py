"""Shared mathematical kernels, observable resolvers, 1D Haar brickwork generators,
Lewis et al. [611] window-propagation classical OTOC estimator, and exact reference
evaluators for Quantum Chaos and Dynamical Correlations.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.linalg

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    build_trial_state_gates,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.spec import (
    QuantumChaosHyperparams,
    QuantumChaosParams,
    estimate_brickwork_window_radius,
)
from tqg.core.operators import PauliHamiltonian, PauliTerm, _PAULI_MATRICES, permute_endianness


def resolve_local_unitary_observable(
    spec: Any,
    num_qubits: int,
    *,
    default_wire: int = 0,
    default_pauli: str = "Z",
    endianness: str = "big",
) -> tuple[PauliTerm | None, np.ndarray | None]:
    """Resolve an observable specification into either a unit-magnitude ``PauliTerm``
    (with phase $\\pm 1$ or $e^{i\\phi}$) or a dense $2^n \\times 2^n$ big-endian unitary matrix
    (only allocated when $n \\le 10$ or when ``spec`` is a dense matrix).
    """
    if spec is None:
        pt = PauliTerm.create({default_wire: default_pauli}, coeff=1.0, num_qubits=num_qubits)
        u_mat = pt.to_matrix("big") if num_qubits <= 10 else None
        return pt, u_mat

    if isinstance(spec, PauliTerm):
        phase = spec.coeff / abs(spec.coeff) if abs(spec.coeff) > 1e-15 else 1.0
        pt = PauliTerm(num_qubits=num_qubits, paulis=spec.paulis, coeff=phase)
        return pt, (pt.to_matrix("big") if num_qubits <= 10 else None)

    if isinstance(spec, np.ndarray):
        mat = np.asarray(spec, dtype=complex)
        if mat.shape == (2, 2) and num_qubits > 1:
            # Lift single-qubit 2x2 unitary onto default_wire
            full = np.array([[1.0 + 0.0j]])
            for q in range(num_qubits):
                full = np.kron(full, mat if q == default_wire else np.eye(2, dtype=complex))
            return None, full
        expected = 1 << num_qubits
        if mat.shape != (expected, expected):
            raise ValueError(f"Unitary observable matrix shape {mat.shape} != {(expected, expected)}.")
        u_big = mat if endianness == "big" else permute_endianness(mat, num_qubits)
        return None, u_big

    if isinstance(spec, str):
        s = spec.strip().upper()
        if len(s) == 1 and s in ("I", "X", "Y", "Z"):
            pt = PauliTerm.create({default_wire: s}, coeff=1.0, num_qubits=num_qubits)
            return pt, (pt.to_matrix("big") if num_qubits <= 10 else None)
        if len(s) >= 2 and s[0] in ("X", "Y", "Z") and s[1:].isdigit():
            w_idx = int(s[1:])
            if w_idx >= num_qubits:
                raise ValueError(f"Observable wire {w_idx} out of range for num_qubits={num_qubits}.")
            pt = PauliTerm.create({w_idx: s[0]}, coeff=1.0, num_qubits=num_qubits)
            return pt, (pt.to_matrix("big") if num_qubits <= 10 else None)
        pt = PauliTerm.create(s, coeff=1.0, num_qubits=num_qubits, string_endianness=endianness)
        return pt, (pt.to_matrix("big") if num_qubits <= 10 else None)

    pham = PauliHamiltonian.from_any(spec, endianness=endianness)
    if len(pham.terms) == 0:
        pt = PauliTerm(num_qubits=num_qubits, paulis=(), coeff=1.0)
        return pt, (pt.to_matrix("big") if num_qubits <= 10 else None)
    if len(pham.terms) == 1:
        t0 = pham.terms[0]
        phase = t0.coeff / abs(t0.coeff) if abs(t0.coeff) > 1e-15 else 1.0
        pt = PauliTerm(num_qubits=num_qubits, paulis=t0.paulis, coeff=phase)
        return pt, (pt.to_matrix("big") if num_qubits <= 10 else None)

    # Multi-term Hermitian sum: check if unitary (M^\dagger M == I) when n <= 10
    if num_qubits <= 10:
        mat_big = pham.to_matrix("big")
        if np.allclose(mat_big.conj().T @ mat_big, np.eye(1 << num_qubits), atol=1e-8):
            return None, mat_big
        # Convert Hermitian observable O into local unitary exp(-i * (pi/2) * O / ||O||)
        evals = np.linalg.eigvalsh(mat_big)
        scale = max(float(np.max(np.abs(evals))), 1e-12)
        return None, scipy.linalg.expm(-0.5j * math.pi * mat_big / scale)
    raise ValueError("For num_qubits > 10, local observables must be single Pauli strings/terms.")


def transpose_pauli_term(pt: PauliTerm) -> PauliTerm:
    """Return computational-basis transpose $P^T = (-1)^{\\#_Y(P)} P$ of a ``PauliTerm``."""
    y_cnt = sum(1 for _, sym in pt.paulis if sym == "Y")
    sgn = -1.0 if (y_cnt % 2 == 1) else 1.0
    return PauliTerm(num_qubits=pt.num_qubits, paulis=pt.paulis, coeff=sgn * pt.coeff)


def transpose_pauli_hamiltonian(ham: PauliHamiltonian) -> PauliHamiltonian:
    """Return computational-basis transpose $H^T$ of a ``PauliHamiltonian`` in $O(L)$ time."""
    return PauliHamiltonian(
        num_qubits=ham.num_qubits,
        terms=[transpose_pauli_term(t) for t in ham.terms],
        label=f"{ham.label}_T",
    )


def resolve_perturbed_hamiltonian(
    ham: PauliHamiltonian,
    params: QuantumChaosParams,
    endianness: str = "big",
) -> PauliHamiltonian:
    """Resolve $H' = H_{\\text{perturbed}}$ or $H + \\delta V_{\\text{pert}}$ for Loschmidt echoes & LDOS."""
    if params.perturbed_hamiltonian is not None:
        return PauliHamiltonian.from_any(params.perturbed_hamiltonian, endianness=endianness)
    if params.perturbation is not None:
        v_p = PauliHamiltonian.from_any(params.perturbation, endianness=endianness)
    else:
        n = ham.num_qubits
        # Generic symmetry-breaking local Z+X field perturbation
        sparse = [("Z", [q], 1.0) for q in range(n)] + [("X", [0], 0.5)]
        v_p = PauliHamiltonian.from_sparse_terms(n, sparse, label="DefaultEchoPerturbation")
    return (ham + float(params.perturbation_strength) * v_p).simplify()


def sample_1d_haar_brickwork_layers(
    num_qubits: int,
    depth: int,
    seed: int = 42,
) -> list[list[tuple[int, int, np.ndarray]]]:
    """Sample ``depth`` layers of Haar-random $U(4)$ two-qubit gates in a 1D brickwork geometry
    (Mezzadri 2007 QR Haar measure; Lewis, Mele, de Wolf, McClean & Abbas [611]).

    Returns ``layers`` where ``layers[l]`` is ``[(q, q + 1, u4_big), ...]``.
    """
    n = int(num_qubits)
    if n < 2:
        raise ValueError(f"1D brickwork circuit requires num_qubits >= 2, got {n}.")
    rng = np.random.default_rng(seed)
    layers: list[list[tuple[int, int, np.ndarray]]] = []
    for l_idx in range(int(depth)):
        offset = l_idx % 2
        layer: list[tuple[int, int, np.ndarray]] = []
        for q in range(offset, n - 1, 2):
            z = (rng.standard_normal((4, 4)) + 1.0j * rng.standard_normal((4, 4))) / math.sqrt(2.0)
            q_mat, r_mat = np.linalg.qr(z)
            d_diag = np.diag(r_mat)
            ph = np.where(np.abs(d_diag) > 1e-15, d_diag / np.abs(d_diag), 1.0 + 0.0j)
            u4 = q_mat * ph[None, :]
            layer.append((q, q + 1, u4))
        layers.append(layer)
    return layers


def estimate_1d_brickwork_otoc_classical(
    num_qubits: int,
    depth: int = 4,
    *,
    operator_w: Any = None,
    operator_v: Any = None,
    window_radius: int | None = None,
    target_mse: float = 1e-3,
    seed: int = 42,
    layers: list[list[tuple[int, int, np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """Provably polynomial-time classical **Window-Propagation** algorithm for first-order
    infinite-temperature OTOCs $\\mathrm{OTOC}^{(1)} = \\frac{1}{2^n}\\mathrm{Tr}(W^\\dagger(U) V^\\dagger W(U) V)$
    in 1D Haar-random brickwork circuits (Lewis, Mele, de Wolf, McClean & Abbas, 2026 [Zoo #611]).

    Propagates $W$ backward through the 1D brickwork layers inside a bounded spatial window
    $S_{\\text{win}} = [a, b]$ ($|S_{\\text{win}}| \\le 9$), applying exact $U_{q,q+1}^\\dagger(\\cdot)U_{q,q+1}$
    for interior gates and the unital conditional-expectation channel
    $\\Phi_{\\text{bdy}}(\\cdot) = \\frac{1}{2}\\mathrm{Tr}_{\\text{out}}[U^\\dagger(\\cdot \\otimes I_{\\text{out}})U]$
    for boundary-straddling gates. Runs in milliseconds even at $n = 50$–$100+$ qubits!
    """
    n = int(num_qubits)
    bw_layers = layers if layers is not None else sample_1d_haar_brickwork_layers(n, depth, seed=seed)
    d_eff = len(bw_layers)

    w_pt, _ = resolve_local_unitary_observable(operator_w, n, default_wire=n // 2, default_pauli="Z")
    v_pt, _ = resolve_local_unitary_observable(operator_v, n, default_wire=min(n - 1, n // 2 + 1), default_pauli="X")
    if w_pt is None or v_pt is None or len(w_pt.paulis) > 2 or len(v_pt.paulis) > 2:
        raise ValueError("Classical 1D brickwork window propagation expects local Pauli observables W and V.")

    if not w_pt.paulis or not v_pt.paulis:
        return {
            "num_qubits": n,
            "depth": d_eff,
            "otoc_estimate": 1.0,
            "scrambling_commutator_sq": 0.0,
            "window_qubits": 0,
            "outside_light_cone": True,
            "retained_operator_weight": 1.0,
        }

    w_wires = [q for q, _ in w_pt.paulis]
    v_wires = [q for q, _ in v_pt.paulis]
    min_w, max_w = min(w_wires), max(w_wires)
    min_v, max_v = min(v_wires), max(v_wires)

    # Strict causal light-cone check: after d_eff brickwork layers, support of W(U) is within [min_w - d_eff, max_w + d_eff]
    if max_v < (min_w - d_eff) or min_v > (max_w + d_eff):
        return {
            "num_qubits": n,
            "depth": d_eff,
            "otoc_estimate": 1.0,
            "scrambling_commutator_sq": 0.0,
            "window_qubits": 0,
            "outside_light_cone": True,
            "retained_operator_weight": 1.0,
        }

    r_pad = window_radius if window_radius is not None else estimate_brickwork_window_radius(d_eff, target_mse, n)
    # Build contiguous window containing W and V, capped at 8 qubits for fast O(4^w) tensor contraction
    span_lo = min(min_w, min_v)
    span_hi = max(max_w, max_v)
    if (span_hi - span_lo + 1) > 8:
        # Center 8-qubit window around W; if V doesn't fit, scrambling between distant W, V inside deep cone -> ~0
        a = max(0, min(n - 8, min_w - 3))
        b = min(n - 1, a + 7)
    else:
        a = max(0, span_lo - r_pad)
        b = min(n - 1, span_hi + r_pad)
        while (b - a + 1) > 8:
            if (b - span_hi) >= (span_lo - a) and b > span_hi:
                b -= 1
            elif a < span_lo:
                a += 1
            else:
                break

    w_len = b - a + 1
    dim_w = 1 << w_len

    # Initialize local operator W_win on [a, b]
    op_mat = np.array([[1.0 + 0.0j]])
    w_dict = w_pt.pauli_dict
    for q in range(a, b + 1):
        op_mat = np.kron(op_mat, _PAULI_MATRICES[w_dict.get(q, "I")])
    op_mat = w_pt.coeff * op_mat

    def _conj_interior(mat: np.ndarray, loc_q: int, u4: np.ndarray) -> np.ndarray:
        """Apply $u_4^\\dagger O u_4$ on adjacent window wires ``(loc_q, loc_q + 1)``."""
        ten = mat.reshape([2] * (2 * w_len))
        u_dag = u4.conj().T.reshape(2, 2, 2, 2)
        u_ket = u4.reshape(2, 2, 2, 2)
        # Left multiply by u_dag on ket axes (loc_q, loc_q + 1)
        t1 = np.tensordot(u_dag, ten, axes=([2, 3], [loc_q, loc_q + 1]))
        order1 = [loc_q, loc_q + 1] + [ax for ax in range(2 * w_len) if ax not in (loc_q, loc_q + 1)]
        ten1 = np.transpose(t1, np.argsort(order1))
        # Right multiply by u4 on bra axes (w_len + loc_q, w_len + loc_q + 1):
        # (M @ U)_{..., b0, b1} = sum_{k0, k1} M_{..., k0, k1} U_{k0, k1, b0, b1}
        b0, b1 = w_len + loc_q, w_len + loc_q + 1
        t2 = np.tensordot(ten1, u_ket, axes=([b0, b1], [0, 1]))
        rem_axes = [ax for ax in range(2 * w_len) if ax not in (b0, b1)] + [b0, b1]
        return np.transpose(t2, np.argsort(rem_axes)).reshape(dim_w, dim_w)

    def _conj_boundary(mat: np.ndarray, loc_q: int, u4: np.ndarray, out_is_left: bool) -> np.ndarray:
        """Apply $\\frac{1}{2}\\mathrm{Tr}_{\\text{out}}[u_4^\\dagger (O \\otimes I_{\\text{out}}) u_4]$ on boundary wire ``loc_q``."""
        # Build 4x4 superoperator S_{(i',j'), (i,j)} mapping |i><j| -> (1/2) Tr_out[u4^\dagger (|i><j| \otimes I) u4]
        u_dag = u4.conj().T.reshape(2, 2, 2, 2)
        u_ket = u4.reshape(2, 2, 2, 2)
        if out_is_left:
            # Qubit order in u4 is (out, in=loc_q)
            # (u_dag @ (I_out \otimes |i><j|) @ u4)_{o, i', o, j'} = sum_{m} u_dag[o, i', m, i] * u_ket[m, j, o, j']
            sup = 0.5 * np.einsum("oimi,mjoj->ipjp", u_dag.reshape(2, 2, 2, 2), u_ket) if False else None
            _ = sup
            sup4 = np.zeros((2, 2, 2, 2), dtype=complex)
            for i_in in range(2):
                for j_in in range(2):
                    blk = np.zeros((4, 4), dtype=complex)
                    for o_m in range(2):
                        blk[(o_m << 1) | i_in, (o_m << 1) | j_in] = 1.0
                    conj_blk = (u4.conj().T @ blk @ u4).reshape(2, 2, 2, 2)
                    # Trace over axis 0 and axis 2 (the left 'out' qubit)
                    sup4[:, :, i_in, j_in] = 0.5 * (conj_blk[0, :, 0, :] + conj_blk[1, :, 1, :])
        else:
            # Qubit order in u4 is (in=loc_q, out)
            sup4 = np.zeros((2, 2, 2, 2), dtype=complex)
            for i_in in range(2):
                for j_in in range(2):
                    blk = np.zeros((4, 4), dtype=complex)
                    for o_m in range(2):
                        blk[(i_in << 1) | o_m, (j_in << 1) | o_m] = 1.0
                    conj_blk = (u4.conj().T @ blk @ u4).reshape(2, 2, 2, 2)
                    # Trace over axis 1 and axis 3 (the right 'out' qubit)
                    sup4[:, :, i_in, j_in] = 0.5 * (conj_blk[:, 0, :, 0] + conj_blk[:, 1, :, 1])

        ten = mat.reshape([2] * (2 * w_len))
        b_ax = w_len + loc_q
        t_new = np.tensordot(sup4, ten, axes=([2, 3], [loc_q, b_ax]))
        order = [loc_q, b_ax] + [ax for ax in range(2 * w_len) if ax not in (loc_q, b_ax)]
        return np.transpose(t_new, np.argsort(order)).reshape(dim_w, dim_w)

    # Propagate W backward from top layer D-1 down to layer 0
    for layer in reversed(bw_layers):
        for q0, q1, u4 in layer:
            in0 = a <= q0 <= b
            in1 = a <= q1 <= b
            if in0 and in1:
                op_mat = _conj_interior(op_mat, q0 - a, u4)
            elif in1 and not in0:
                op_mat = _conj_boundary(op_mat, 0, u4, out_is_left=True)
            elif in0 and not in1:
                op_mat = _conj_boundary(op_mat, w_len - 1, u4, out_is_left=False)

    retained_weight = float(np.real(np.trace(op_mat.conj().T @ op_mat)) / dim_w)
    if min_v < a or max_v > b:
        otoc_est = 0.0
    else:
        v_dict = v_pt.pauli_dict
        v_win = np.array([[1.0 + 0.0j]])
        for q in range(a, b + 1):
            v_win = np.kron(v_win, _PAULI_MATRICES[v_dict.get(q, "I")])
        v_win = v_pt.coeff * v_win
        otoc_est = float(np.real(np.trace(op_mat.conj().T @ v_win.conj().T @ op_mat @ v_win)) / dim_w)

    exact_cone = (a == 0 or min_w - d_eff >= a) and (b == n - 1 or max_w + d_eff <= b)
    return {
        "num_qubits": n,
        "depth": d_eff,
        "window_range": [a, b],
        "window_qubits": w_len,
        "outside_light_cone": False,
        "exact_inside_light_cone": bool(exact_cone),
        "retained_operator_weight": retained_weight,
        "otoc_estimate": otoc_est,
        "scrambling_commutator_sq": float(max(0.0, 1.0 - otoc_est)),
    }


def compute_exact_chaos_reference(
    params: QuantumChaosParams,
    hp: QuantumChaosHyperparams,
    *,
    method: str,
    endianness: str = "big",
    qpe_ancillas_used: int = 4,
    brickwork_layers: list[list[tuple[int, int, np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """Compute exact reference dynamical correlator / OTOC / Loschmidt echo / LDOS values and
    corresponding ``exact_reference_statevector`` or ``exact_reference_density_matrix`` for $n \\le 8$.
    """
    if not isinstance(params.evolution_time, (int, float)):
        return {}

    if method == "haar_brickwork" or params.hamiltonian is None:
        n = int(params.num_qubits or (PauliHamiltonian.from_any(params.hamiltonian).num_qubits if params.hamiltonian is not None else 4))
        if n > 8:
            return {}
        bw = brickwork_layers or sample_1d_haar_brickwork_layers(n, params.brickwork_depth, seed=hp.random_seed)
        dim = 1 << n
        u_fwd = np.eye(dim, dtype=complex)
        for layer in bw:
            for q0, q1, u4 in layer:
                # Apply u4 on adjacent (q0, q1) in big-endian
                g_full = np.eye(1, dtype=complex)
                q = 0
                while q < n:
                    if q == q0:
                        g_full = np.kron(g_full, u4)
                        q += 2
                    else:
                        g_full = np.kron(g_full, np.eye(2, dtype=complex))
                        q += 1
                u_fwd = g_full @ u_fwd
        ham: PauliHamiltonian | None = None
    else:
        ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
        n = ham.num_qubits
        if n > 8:
            return {}
        dim = 1 << n
        t_num = float(params.evolution_time)
        u_fwd = scipy.linalg.expm(-1.0j * ham.to_matrix("big") * t_num)

    t_num = float(params.evolution_time)
    u_dag = u_fwd.conj().T

    # Build initial system pure state |psi_0> or ensemble density matrix rho_S
    if ham is not None:
        _, psi_sys = build_trial_state_gates(ham, params.system_state)
    else:
        psi_sys = np.zeros(dim, dtype=complex)
        if isinstance(params.system_state, str) and len(params.system_state) == n and set(params.system_state).issubset({"0", "1"}):
            psi_sys[int(params.system_state, 2)] = 1.0
        elif params.system_state == "plus":
            psi_sys[:] = 1.0 / math.sqrt(dim)
        else:
            psi_sys[0] = 1.0

    if params.ensemble == "infinite_temperature":
        rho_sys = np.eye(dim, dtype=complex) / dim
        sqrt_rho_sys = np.eye(dim, dtype=complex) / math.sqrt(dim)
    elif params.ensemble == "pure_state":
        rho_sys = np.outer(psi_sys, psi_sys.conj())
        sqrt_rho_sys = rho_sys
    else:
        assert ham is not None
        evals, evecs = np.linalg.eigh(ham.to_matrix("big"))
        boltz = np.exp(-float(params.beta) * (evals - evals[0]))
        probs = boltz / float(np.sum(boltz))
        rho_sys = (evecs * probs[None, :]) @ evecs.conj().T
        sqrt_rho_sys = (evecs * np.sqrt(probs)[None, :]) @ evecs.conj().T

    # 1. Direct zero-ancilla Loschmidt Echo statevector M(t)|psi_0>
    if method == "direct_echo":
        assert ham is not None
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        u_pert = scipy.linalg.expm(-1.0j * h_pert.to_matrix("big") * t_num)
        m_echo = u_dag @ u_pert
        psi_out_big = m_echo @ psi_sys
        amp = complex(np.vdot(psi_sys, psi_out_big))
        f_bar = complex(np.trace(m_echo) / dim)
        psi_out = psi_out_big if endianness == "big" else permute_endianness(psi_out_big, n)
        return {
            "exact_correlator_real": float(amp.real),
            "exact_correlator_imag": float(amp.imag),
            "exact_loschmidt_echo": float(abs(amp) ** 2),
            "exact_haar_averaged_fidelity": float((dim * (abs(f_bar) ** 2) + 1.0) / (dim + 1.0)),
            "exact_reference_statevector": psi_out,
            "exact_reference_density_matrix": np.outer(psi_out, psi_out.conj()),
        }

    # 2. Local Density of States QPE [Emerson, Lloyd, Poulin & Cory #610]
    if method == "ldos_qpe" or params.correlation_type == "ldos":
        assert ham is not None
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        evals_p, evecs_p = np.linalg.eigh(h_pert.to_matrix("big"))
        m_pe = int(qpe_ancillas_used)
        n_bins = 1 << m_pe
        span = max(1.35 * float(evals_p[-1] - evals_p[0]), 1.0)
        e_low = float(evals_p[0]) - 0.15 * span
        t0 = -2.0 * math.pi / span

        # Exact QPE output state on (pe_register \otimes sys):
        # |Psi_qpe> = (1 / 2^m) sum_{y=0}^{2^m-1} sum_{k=0}^{2^m-1} e^{-2pi i k y / 2^m} |y>_pe (e^{-i (H_pert - e_low) k t0} |psi_sys>)
        overlaps = evecs_p.conj().T @ psi_sys  # length dim
        # Eigenvalue E_a has theta_a = -(E_a - e_low) * t0 / (2*pi) = (E_a - e_low) / span in [0, 1)
        thetas = (evals_p - e_low) / span
        # Amplitude A_{y, a} = overlaps[a] * (1 / 2^m) * sum_{k=0}^{2^m-1} exp(2pi i k (theta_a - y / 2^m))
        ks = np.arange(n_bins, dtype=float)[:, None, None]  # (2^m, 1, 1)
        ys = np.arange(n_bins, dtype=float)[None, :, None]  # (1, 2^m, 1)
        ths = thetas[None, None, :]  # (1, 1, dim)
        ker = np.mean(np.exp(2.0j * math.pi * ks * (ths - ys / n_bins)), axis=0)  # (2^m, dim)
        weighted = ker * overlaps[None, :]  # (2^m, dim) in eigenbasis (orthonormal!)
        rho_pe_big = weighted @ weighted.conj().T  # (2^m, 2^m) exact reduced DM on PE register!
        ldos_bins = [float(np.real(rho_pe_big[b, b])) for b in range(n_bins)]
        rho_pe = rho_pe_big if endianness == "big" else permute_endianness(rho_pe_big, m_pe)
        return {
            "exact_ldos_window_probabilities": ldos_bins,
            "exact_ldos_energy_grid": [float(e_low + (b / n_bins) * span) for b in range(n_bins)],
            "exact_reference_density_matrix": rho_pe,
        }

    # 3. Compute exact complex target correlator C = Re(C) + i Im(C)
    extra: dict[str, Any] = {}
    if params.correlation_type == "loschmidt_echo":
        assert ham is not None
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        u_pert = scipy.linalg.expm(-1.0j * h_pert.to_matrix("big") * t_num)
        m_op = u_dag @ u_pert
        c_trace = complex(np.trace(rho_sys @ m_op))
        f_bar = complex(np.trace(m_op) / dim)
        haar_fid = float((dim * (abs(f_bar) ** 2) + 1.0) / (dim + 1.0))
        extra["exact_loschmidt_echo"] = float(abs(c_trace) ** 2)
        extra["exact_haar_averaged_fidelity"] = haar_fid
        if method == "swap_twirled_otoc":
            # CSWAP test on two copies directly measures Tr(rho_1 rho_2) = |Tr(M)/2^n|^2 (for infinite temp) or |<psi|M|psi>|^2!
            sq_val = float(abs(c_trace) ** 2)
            c_val = complex(sq_val, 0.0)
        else:
            c_val = c_trace

    elif params.correlation_type == "multi_time_correlator":
        assert ham is not None
        ops_raw = params.correlator_operators or [params.operator_v or "Z0", params.operator_w or "Z0"]
        times_raw = params.correlator_times or [0.0, t_num]
        if len(ops_raw) != len(times_raw):
            raise ValueError("correlator_operators and correlator_times must have the same length.")
        h_mat = ham.to_matrix("big")
        m_prod = np.eye(dim, dtype=complex)
        for op_spec, tj in zip(ops_raw, times_raw):
            _, op_mat = resolve_local_unitary_observable(op_spec, n, default_wire=0, default_pauli="Z", endianness=endianness)
            assert op_mat is not None
            u_j = scipy.linalg.expm(-1.0j * h_mat * float(tj))
            op_heis = u_j.conj().T @ op_mat @ u_j
            # C_m = Tr(rho O_{m-1}(t_{m-1}) ... O_0(t_0)) -> left-multiply each subsequent Heisenberg operator
            m_prod = op_heis @ m_prod
        c_val = complex(np.trace(rho_sys @ m_prod))

    else:  # correlation_type == "otoc"
        _, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        _, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
        assert w_mat is not None and v_mat is not None
        w_t = u_dag @ w_mat @ u_fwd
        single_cycle = w_t.conj().T @ v_mat.conj().T @ w_t @ v_mat
        m_op = np.linalg.matrix_power(single_cycle, int(params.otoc_order))
        if method == "tfd_purified_otoc" or params.ensemble == "thermally_regulated":
            # Thermally regulated correlator Tr(rho_beta^{1/2} W^\dagger(t) V^\dagger rho_beta^{1/2} W(t) V)
            c_val = complex(
                np.trace(sqrt_rho_sys @ (w_t.conj().T @ v_mat.conj().T) @ sqrt_rho_sys @ (w_t @ v_mat))
            )
        elif method == "swap_twirled_otoc":
            # CSWAP purity/squared-trace probe: measures |Tr(rho M_op)|^2
            raw_c = complex(np.trace(rho_sys @ m_op))
            c_val = complex(float(abs(raw_c) ** 2), 0.0)
        else:
            c_val = complex(np.trace(rho_sys @ m_op))
        extra["exact_scrambling_commutator_sq"] = float(max(0.0, 1.0 - c_val.real))

    # Build exact 2x2 DQC1 probe density matrix after quadrature gate + final Hadamard H(0):
    # Pre-H state is (I + Re(C') X + Im(C') Y) / 2 where C' = C (for real) or -i C = Im(C) - i Re(C) (for imag)
    c_eff = c_val if params.quadrature == "real" else (-1.0j * c_val)
    a_re = float(np.clip(c_eff.real, -1.0, 1.0))
    b_im = float(np.clip(c_eff.imag, -1.0, 1.0))
    # H ((I + a X + b Y)/2) H = (I + a Z - b Y)/2 = [[1 + a, i b], [-i b, 1 - a]] / 2
    rho_probe = 0.5 * np.array(
        [[1.0 + a_re, 1.0j * b_im], [-1.0j * b_im, 1.0 - a_re]],
        dtype=complex,
    )

    out_ref: dict[str, Any] = {
        "exact_correlator_real": float(c_val.real),
        "exact_correlator_imag": float(c_val.imag),
        "exact_measured_quadrature": a_re,
        **extra,
    }
    if params.register_mode == "dqc1_probe":
        out_ref["exact_reference_density_matrix"] = rho_probe
    return out_ref
