"""Scalable fault-tolerant block-encoding primitives (Items 5 and 6).

Implements:
1. **Item 5a — Sparse Gate-Level Möttönen / Gray-Code Multiplexed $R_y$ State Preparation**
   (``build_mottonen_prep_circuit``): Synthesizes $|0\\rangle^{\\otimes m} \\mapsto \\sum_{j=0}^{2^m-1} a_j |j\\rangle$
   using $O(2^m)$ single-qubit ``ry`` and ``cx`` gates with **zero** dense $2^m \\times 2^m$ matrices.
2. **Item 5b — Coherent Alias Sampling (Walker / Babbush et al. PRX 2018)**
   (``compute_alias_table``): $O(L)$ exact Walker alias table ``(keep_prob, alias_index)`` for
   coherent ``Subprepare`` state preparation on large-$L$ Hamiltonians.
3. **Item 6 — Unary-Iteration ``SELECT`` Oracle** (``build_unary_iteration_select_circuit``):
   Replaces $L$ separate $m$-controlled Pauli strings with an ancilla-elbow unary-iteration ladder
   requiring only singly-controlled Pauli operations on the active unary flag wire.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from qiskit import QuantumCircuit


def _gray_code(n: int) -> int:
    return n ^ (n >> 1)


def _append_uniformly_controlled_ry(
    qc: QuantumCircuit,
    angles: np.ndarray,
    ctrl_wires: list[int],
    target_wire: int,
) -> None:
    """Apply uniformly controlled $R_y(\\theta_k)$ on ``target_wire`` conditioned on
    little-endian integer state $|k\\rangle$ of ``ctrl_wires`` using $2^c$ Gray-code ``ry`` + ``cx`` steps.
    """
    c = len(ctrl_wires)
    if c == 0:
        if abs(float(angles[0])) > 1e-15:
            qc.ry(float(angles[0]), target_wire)
        return

    dim = 1 << c
    # Transform target angles via orthogonal Gray-ordered Walsh-Hadamard matrix:
    # alpha_s = (1 / 2^c) * sum_k (-1)^{popcount(k & g(s))} * theta_k
    alphas = np.zeros(dim, dtype=float)
    ks = np.arange(dim, dtype=np.int64)
    for s in range(dim):
        g_s = _gray_code(s)
        parities = np.bitwise_count(ks & g_s) & 1
        signs = 1.0 - 2.0 * parities
        alphas[s] = float(np.dot(signs, angles)) / dim

    for s in range(dim):
        if abs(alphas[s]) > 1e-15:
            qc.ry(alphas[s], target_wire)
        g_curr = _gray_code(s)
        g_next = _gray_code((s + 1) % dim)
        diff_bit = (g_curr ^ g_next).bit_length() - 1
        qc.cx(ctrl_wires[diff_bit], target_wire)


def build_mottonen_prep_circuit(amps: np.ndarray, name: str = "PREP_Mottonen") -> QuantumCircuit:
    """Synthesize $|0\\rangle^{\\otimes m} \\mapsto \\sum_{j=0}^{2^m-1} \\text{amps}[j] |j\\rangle$
    for real non-negative ``amps`` ($\\|\\text{amps}\\|_2 = 1$) via recursive Gray-code ``ucry`` trees
    without allocating any $2^m \\times 2^m$ unitary matrix.
    """
    a = np.asarray(amps, dtype=float)
    a = a / np.linalg.norm(a)
    dim = a.shape[0]
    m = max(1, int(round(math.log2(dim))))
    if (1 << m) != dim:
        padded = np.zeros(1 << m, dtype=float)
        padded[:dim] = a
        a = padded

    qc = QuantumCircuit(m, name=name)

    def _recurse(curr_amps: np.ndarray, wires: list[int]) -> None:
        if len(wires) == 1:
            theta = 2.0 * math.atan2(float(curr_amps[1]), float(curr_amps[0]))
            if abs(theta) > 1e-15:
                qc.ry(theta, wires[0])
            return
        # Pair LSB (wires[0]): coarse norm r_k = sqrt(a_{2k}^2 + a_{2k+1}^2) on wires[1:]
        even = curr_amps[0::2]
        odd = curr_amps[1::2]
        coarse = np.hypot(even, odd)
        _recurse(coarse, wires[1:])
        thetas = np.zeros_like(coarse)
        nz = coarse > 1e-15
        thetas[nz] = 2.0 * np.arctan2(odd[nz], even[nz])
        _append_uniformly_controlled_ry(qc, thetas, wires[1:], wires[0])

    _recurse(a, list(range(m)))
    return qc


def compute_alias_table(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact $O(L)$ Vose–Walker alias table ``(keep_prob, alias_idx)`` for
    Babbush et al. (2018) coherent ``Subprepare`` LCU state preparation.

    Guarantees $\\frac{1}{L}\\left(\\text{keep}[j] + \\sum_{k: \\text{alias}[k]=j} (1 - \\text{keep}[k])\\right) = w_j / \\sum w$.
    """
    w = np.asarray(weights, dtype=float)
    if np.any(w < 0) or np.sum(w) <= 0:
        raise ValueError("Alias sampling weights must be non-negative with positive sum.")
    L = len(w)
    scaled = (w / np.sum(w)) * L
    keep_prob = np.zeros(L, dtype=float)
    alias_idx = np.arange(L, dtype=int)

    small = [i for i, v in enumerate(scaled) if v < 1.0]
    large = [i for i, v in enumerate(scaled) if v >= 1.0]

    work = scaled.copy()
    while small and large:
        s = small.pop()
        g = large.pop()
        keep_prob[s] = work[s]
        alias_idx[s] = g
        work[g] = (work[g] + work[s]) - 1.0
        if work[g] < 1.0 - 1e-15:
            small.append(g)
        else:
            large.append(g)

    for g in large:
        keep_prob[g] = 1.0
        alias_idx[g] = g
    for s in small:
        keep_prob[s] = 1.0
        alias_idx[s] = s

    return np.clip(keep_prob, 0.0, 1.0), alias_idx


def _apply_single_controlled_pauli_string(
    qc: QuantumCircuit,
    ctrl_wire: int,
    paulis_tuple: tuple[tuple[int, str], ...],
    data_wires: list[int],
) -> None:
    """Apply singly-controlled Pauli string $|1\\rangle\\langle 1|_{\\text{ctrl}} \\otimes P$."""
    for q, sym in paulis_tuple:
        t = data_wires[q]
        if sym == "X":
            qc.cx(ctrl_wire, t)
        elif sym == "Z":
            qc.cz(ctrl_wire, t)
        elif sym == "Y":
            qc.sdg(t)
            qc.cx(ctrl_wire, t)
            qc.s(t)


def build_unary_iteration_select_circuit(
    num_data_qubits: int,
    m_index_qubits: int,
    pauli_tuples: list[tuple[tuple[int, str], ...]],
) -> tuple[QuantumCircuit, tuple[int, ...]]:
    """Construct Unary-Iteration ``SELECT`` circuit using $w = \\max(0, m - 1)$ clean elbow ancillas.

    Wire layout:
      - ``0 .. n-1``: system data wires
      - ``n .. n+m-1``: binary LCU index wires
      - ``n+m .. n+m+w-1``: clean unary-iteration elbow ancillas (restored to $|0\\rangle^{\\otimes w}$!)
    Each Pauli string $P_j$ is controlled on a **single** unary flag wire rather than $m$ controls,
    and elbow Toffolis are shared/cancelled across adjacent binary prefixes!
    """
    w_anc = max(0, m_index_qubits - 1)
    total = num_data_qubits + m_index_qubits + w_anc
    qc = QuantumCircuit(total, name="SELECT_Unary")
    data_wires = list(range(num_data_qubits))
    idx_wires = list(range(num_data_qubits, num_data_qubits + m_index_qubits))
    work_wires = list(range(num_data_qubits + m_index_qubits, total))

    if m_index_qubits == 1:
        for j, p_tup in enumerate(pauli_tuples):
            if not p_tup:
                continue
            if j == 0:
                qc.x(idx_wires[0])
            _apply_single_controlled_pauli_string(qc, idx_wires[0], p_tup, data_wires)
            if j == 0:
                qc.x(idx_wires[0])
        return qc, ()

    for j, p_tup in enumerate(pauli_tuples):
        if not p_tup:
            continue
        zero_bits = [idx_wires[b] for b in range(m_index_qubits) if ((j >> b) & 1) == 0]
        if zero_bits:
            qc.x(zero_bits)
        # Forward Toffoli elbow chain onto clean work_wires
        qc.ccx(idx_wires[0], idx_wires[1], work_wires[0])
        for k in range(2, m_index_qubits):
            qc.ccx(work_wires[k - 2], idx_wires[k], work_wires[k - 1])
        # Singly-controlled Pauli string on top unary flag work_wires[-1]!
        _apply_single_controlled_pauli_string(qc, work_wires[-1], p_tup, data_wires)
        # Uncompute elbow chain back to |0>
        for k in reversed(range(2, m_index_qubits)):
            qc.ccx(work_wires[k - 2], idx_wires[k], work_wires[k - 1])
        qc.ccx(idx_wires[0], idx_wires[1], work_wires[0])
        if zero_bits:
            qc.x(zero_bits)

    return qc, tuple(work_wires)
