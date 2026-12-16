"""Single-Ancilla Generalized Quantum Signal Processing (GQSP) engine (Item 7).

Implements Motlagh & Wiebe, *PRX Quantum* **5**, 020368 (2024):
1. Outer complementary polynomial $\\tilde{Q}(z)$ synthesis via high-resolution Kolmogorov–Wiener
   cepstral FFT spectral factorization ($|\\tilde{P}(e^{i\\omega})|^2 + |\\tilde{Q}(e^{i\\omega})|^2 = 1$).
2. Exact $2 \\times 2$ orthogonal-column degree-stripping recursion yielding $R_0, R_1, \\dots, R_{2d} \\in U(2)$.
3. Single-ancilla GQSP circuit synthesis for Jacobi-Anger Hamiltonian simulation on the Szegedy
   walk operator $W = (\\Pi_0 \\otimes I) U_H$, achieving $(1 - \\eta)^2 > 99.9\\%$ single-shot success
   probability using **only 1 GQSP ancilla qubit**!
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.special
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate

from tqg.core.ir import AncillaContract
from tqg.core.operators import PauliHamiltonian


def spectral_factor_complementary_polynomial(
    p_coeffs: np.ndarray,
    n_fft: int = 8192,
) -> np.ndarray:
    """Given degree-$M$ polynomial $\\tilde{P}(z) = \\sum_{m=0}^M p_m z^m$ with $|\\tilde{P}(e^{i\\omega})| < 1$,
    compute minimum-phase degree-$M$ polynomial $\\tilde{Q}(z) = \\sum_{m=0}^M q_m z^m$ satisfying
    $|\\tilde{P}(e^{i\\omega})|^2 + |\\tilde{Q}(e^{i\\omega})|^2 = 1$ via cepstral Hilbert projection.
    """
    M = len(p_coeffs) - 1
    n_grid = max(n_fft, 1 << (int(math.ceil(math.log2(max(64, 16 * (M + 1)))))))
    padded_p = np.zeros(n_grid, dtype=complex)
    padded_p[: M + 1] = p_coeffs
    # Note: numpy.fft.fft computes sum_m p_m exp(-2pi i m k / N), i.e., evaluates at z_k = exp(-2pi i k / N)
    p_vals = np.fft.fft(padded_p)
    rem = np.maximum(1.0 - np.abs(p_vals) ** 2, 1e-30)
    log_mag = 0.5 * np.log(rem)

    # Cepstral coefficients via IFFT; keep causal non-negative powers z^0, z^1, ...
    cepstrum = np.fft.ifft(log_mag)
    causal = np.zeros(n_grid, dtype=complex)
    causal[0] = cepstrum[0]
    causal[1 : n_grid // 2] = 2.0 * cepstrum[1 : n_grid // 2]
    causal[n_grid // 2] = cepstrum[n_grid // 2]

    q_vals = np.exp(np.fft.fft(causal))
    q_full = np.fft.ifft(q_vals)
    return q_full[: M + 1]


def compute_gqsp_su2_gates(laurent_neg_to_pos: np.ndarray) -> list[np.ndarray]:
    """Compute exact $2 \\times 2$ unitary matrices $[R_0, R_1, \\dots, R_{2d}] \\in U(2)$ such that:

    $$R_{2d} \\begin{pmatrix} z & 0 \\\\ 0 & 1 \\end{pmatrix} \\cdots R_1 \\begin{pmatrix} z & 0 \\\\ 0 & 1 \\end{pmatrix} R_0 \\begin{pmatrix} z^{-d} \\\\ 0 \\end{pmatrix}
    = \\begin{pmatrix} P(z) \\\\ Q(z) \\end{pmatrix}$$

    where ``laurent_neg_to_pos`` holds $[c_{-d}, c_{-d+1}, \\dots, c_0, \\dots, c_d]$.
    """
    p_tilde = np.asarray(laurent_neg_to_pos, dtype=complex).copy()
    M = len(p_tilde) - 1
    q_tilde = spectral_factor_complementary_polynomial(p_tilde)

    a = p_tilde.copy()
    b = q_tilde.copy()
    r_gates_rev: list[np.ndarray] = []

    for m in range(M, 0, -1):
        vm = np.array([a[m], b[m]], dtype=complex)
        v0 = np.array([a[0], b[0]], dtype=complex)
        norm_vm = float(np.linalg.norm(vm))
        norm_v0 = float(np.linalg.norm(v0))

        if norm_v0 >= norm_vm and norm_v0 > 1e-15:
            # Anchor on v0 (whose |b_0| >= sqrt(2*eta) is O(10^-2), avoiding tiny-leading-Bessel cancellation!)
            u1 = v0 / norm_v0
            u0 = np.array([np.conj(u1[1]), -np.conj(u1[0])], dtype=complex)
            if norm_vm > 1e-15:
                ph = np.vdot(u0, vm)
                if abs(ph) > 1e-30:
                    u0 = u0 * (ph / abs(ph))
        elif norm_vm > 1e-15:
            u0 = vm / norm_vm
            u1 = np.array([-np.conj(u0[1]), np.conj(u0[0])], dtype=complex)
            if norm_v0 > 1e-15:
                ph = np.vdot(u1, v0)
                if abs(ph) > 1e-30:
                    u1 = u1 * (ph / abs(ph))
        else:
            u0 = np.array([1.0, 0.0], dtype=complex)
            u1 = np.array([0.0, 1.0], dtype=complex)

        r_m = np.column_stack([u0, u1])
        r_gates_rev.append(r_m)

        # Apply R_m^\dagger to coefficient pairs (a_j, b_j) for j = 0..m
        stacked = np.vstack([a[: m + 1], b[: m + 1]])  # (2, m + 1)
        transformed = r_m.conj().T @ stacked
        # Top row has degree 1..m (index 0 is 0 -> shift down by z^{-1}); bottom row has degree 0..m-1
        a = transformed[0, 1 : m + 1]
        b = transformed[1, 0:m]

    # Base degree 0: column 0 is [a[0], b[0]]^T (normalized to unit length for numerical safety)
    c0 = np.array([a[0], b[0]], dtype=complex)
    c0 = c0 / max(float(np.linalg.norm(c0)), 1e-15)
    c1 = np.array([-np.conj(c0[1]), np.conj(c0[0])], dtype=complex)
    r_0 = np.column_stack([c0, c1])

    return [r_0] + list(reversed(r_gates_rev))


def evaluate_gqsp_scalar(r_gates: list[np.ndarray], z: complex, d: int) -> complex:
    """Verify GQSP gate sequence at scalar $z \\in \\mathbb{C}$ ($|z| = 1$), returning $(0,0)$ entry $P(z)$."""
    vec = np.array([z ** (-d), 0.0], dtype=complex)
    vec = r_gates[0] @ vec
    shift = np.array([[z, 0.0], [0.0, 1.0]], dtype=complex)
    for r_m in r_gates[1:]:
        vec = r_m @ (shift @ vec)
    return complex(vec[0])


def build_single_ancilla_gqsp_circuit(
    ham: PauliHamiltonian,
    t_eff: float,
    degree: int,
    *,
    eta: float = 1e-4,
    prep_strategy: str = "householder",
    select_strategy: str = "multiplexed",
) -> tuple[QuantumCircuit, AncillaContract, dict[str, Any]]:
    """Construct Single-Ancilla GQSP Hamiltonian Simulation circuit on ``n + m_block + 1`` qubits."""
    from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
        _build_hermitian_block_encoding_and_walk,
    )
    from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

    n = ham.num_qubits
    _, raw_walk_qc, alpha, m_block, work_wires = _build_hermitian_block_encoding_and_walk(
        ham,
        prep_strategy=prep_strategy,
        select_strategy=select_strategy,
    )
    # Lower walk_qc into elementary 1Q/2Q canonical gates first so inverse() and control(1)
    # never trigger whole-gate clean-ancilla synthesis heuristics inside composite gates!
    walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
    tau = alpha * t_eff
    d = max(1, int(degree))

    # Symmetric Laurent Jacobi-Anger coefficients: c_k = (1 - eta) * (-i)^{|k|} * J_{|k|}(tau) for k = -d..d
    raw_laurent = np.array(
        [((-1.0j) ** abs(k)) * float(scipy.special.jv(abs(k), tau)) for k in range(-d, d + 1)],
        dtype=complex,
    )
    # Bound max modulus on unit circle cleanly <= 1 - eta
    grid = np.fft.fft(raw_laurent, n=4096)
    peak = max(1.0, float(np.max(np.abs(grid))))
    scale = (1.0 - eta) / peak
    laurent = scale * raw_laurent

    r_gates = compute_gqsp_su2_gates(laurent)

    n_walk = walk_qc.num_qubits  # n + m_block + len(work_wires)
    gqsp_wire = n_walk
    total_qubits = n_walk + 1
    qc = QuantumCircuit(total_qubits, name="gqsp_ham_sim")
    walk_wires = list(range(n_walk))

    walk_gate = walk_qc.to_gate(label="W")
    walk_inv_gate = walk_qc.inverse().to_gate(label="W_dg")
    c1_walk = walk_gate.control(1)

    # 1. Apply W^{-d} unconditionally on walk_wires
    for _ in range(d):
        qc.append(walk_inv_gate, walk_wires)

    # 2. Apply R_0 on single GQSP ancilla, then 2d interleaved (c0-W -> R_m) layers
    # Implement |0><0|_gqsp \otimes W + |1><1|_gqsp \otimes I via X -> controlled-W -> X
    qc.append(UnitaryGate(r_gates[0], label="R_0"), [gqsp_wire])
    for idx, r_m in enumerate(r_gates[1:], start=1):
        qc.x(gqsp_wire)
        qc.append(c1_walk, [gqsp_wire] + walk_wires)
        qc.x(gqsp_wire)
        qc.append(UnitaryGate(r_m, label=f"R_{idx}"), [gqsp_wire])

    all_anc = tuple(range(n, total_qubits))
    contract = AncillaContract(
        ancilla_qubits=all_anc,
        post_select_state="0" * len(all_anc),
        subnormalization=1.0 / scale,
    )
    info = {
        "gqsp_degree": d,
        "gqsp_ancilla_qubits": 1,
        "block_ancilla_qubits": m_block,
        "unary_work_qubits": len(work_wires),
        "gqsp_scale": scale,
        "expected_success_probability": scale * scale,
    }
    return qc, contract, info
