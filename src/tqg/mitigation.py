"""Expanded IR-Level Quantum Error Suppression & Mitigation Suite (Item 13).

Implements:
1. **Local / Per-Gate Probabilistic Unitary Folding** (``fold_local_probabilistic``) supporting
   arbitrary continuous noise scale factors $s \\ge 1.0$, plus **Exponential ZNE Extrapolation**
   (``extrapolate_zne_exponential``).
2. **Exact 2-Qubit Pauli Twirling** (``pauli_twirl_ir``): Conjugates ``cx`` and ``cz`` gates by
   random Pauli pairs using exact Clifford propagation tables—leaving the ideal unitary
   mathematically invariant while converting coherent errors into stochastic Pauli channels.
3. **Idle-Window Dynamical Decoupling** (``insert_dynamical_decoupling``): Inserts phase-balanced
   ``CPMG`` ($X - X = +I$) or ``XY4`` ($Y - X - Y - X - Y - X - Y - X = +I$ / sign-compensated $XY4$)
   echo sequences on idle qubits during multi-qubit entangling moments.
4. **Probabilistic Error Cancellation (PEC)** (``mitigate_pec_depolarizing``) & **Readout
   Confusion-Matrix Inversion** (``mitigate_readout_counts``).
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.optimize

from tqg.core.ir import QuantumInstruction, QuantumIRCircuit, invert_instruction

# Exact Pauli propagation tables across CX(0 -> 1):
# Pre-Pauli (P0, P1) before CX equals CX followed by Post-Pauli (Q0, Q1)!
# Generator rules: X_0 I_1 -> X_0 X_1; I_0 X_1 -> I_0 X_1; Z_0 I_1 -> Z_0 I_1; I_0 Z_1 -> Z_0 Z_1 (all with +1 sign!)
# Note: Check Y_0 I_1 = i X_0 Z_0 I_1 -> i (X_0 X_1)(Z_0 I_1) = (i X_0 Z_0) X_1 = + Y_0 X_1!
# Wait: let's compute the exact 16-entry CX and CZ conjugation tables programmatically from 4x4 matrices
# at module import so sign errors are mathematically impossible!
_P1 = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_CX_MAT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
_CZ_MAT = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)


def _build_twirl_table(gate_mat: np.ndarray) -> list[tuple[str, str, str, str, float]]:
    """Precompute all 16 tuples ``(p0, p1, q0, q1, phase_angle)`` such that
    $e^{i \\phi} (Q_0 \\otimes Q_1) G (P_0 \\otimes P_1) = G$ identically!
    """
    table: list[tuple[str, str, str, str, float]] = []
    labels = ["I", "X", "Y", "Z"]
    for p0 in labels:
        for p1 in labels:
            p_pre = np.kron(_P1[p0], _P1[p1])
            # We want Q such that Q @ G @ P_pre == e^{-i phi} G  <=>  G @ P_pre @ G^\dagger = s * Q
            conj = gate_mat @ p_pre @ gate_mat.conj().T
            for q0 in labels:
                for q1 in labels:
                    q_post = np.kron(_P1[q0], _P1[q1])
                    tr = np.trace(q_post.conj().T @ conj) / 4.0
                    if abs(abs(tr) - 1.0) < 1e-12:
                        # Q @ G @ P_pre = conj @ G ? Wait: conj = G P_pre G^\dagger => conj @ G = G P_pre!
                        # Since conj = tr * Q_post and Q_post^2 = I:
                        # (tr^* Q_post) @ G @ P_pre = (tr^* Q_post) @ (tr Q_post @ G) = |tr|^2 G = G!
                        phase = float(np.angle(np.conj(tr)))
                        table.append((p0, p1, q0, q1, phase))
                        break
    return table


_CX_TWIRL_TABLE = _build_twirl_table(_CX_MAT)
_CZ_TWIRL_TABLE = _build_twirl_table(_CZ_MAT)


def _emit_single_pauli(out: list[QuantumInstruction], sym: str, wire: int) -> None:
    if sym != "I":
        out.append(QuantumInstruction(sym.lower(), (wire,)))


def pauli_twirl_ir(ir: QuantumIRCircuit, seed: int | None = 42) -> QuantumIRCircuit:
    """Apply exact random 2-qubit Pauli twirling around every ``cx`` and ``cz`` gate in ``ir``."""
    rng = np.random.default_rng(seed)
    out: list[QuantumInstruction] = []
    gp = float(ir.global_phase)

    for inst in ir.instructions:
        if inst.name in ("cx", "cz"):
            tbl = _CX_TWIRL_TABLE if inst.name == "cx" else _CZ_TWIRL_TABLE
            p0, p1, q0, q1, ph = tbl[int(rng.integers(0, len(tbl)))]
            w0, w1 = inst.qubits
            _emit_single_pauli(out, p0, w0)
            _emit_single_pauli(out, p1, w1)
            out.append(inst)
            _emit_single_pauli(out, q0, w0)
            _emit_single_pauli(out, q1, w1)
            gp += ph
        else:
            out.append(inst)

    return QuantumIRCircuit(
        num_qubits=ir.num_qubits,
        instructions=out,
        global_phase=gp,
        num_clbits=ir.num_clbits,
        data_qubits=ir.data_qubits,
        ancilla_contract=ir.ancilla_contract,
        name=f"{ir.name}_twirled",
    )


def fold_local_probabilistic(
    ir: QuantumIRCircuit,
    scale_factor: float,
    *,
    two_qubit_only: bool = True,
    seed: int | None = 42,
) -> QuantumIRCircuit:
    """Fold individual gates probabilistically ($G \\mapsto G (G^\\dagger G)^k$) to realize any continuous
    real ZNE noise amplification factor $s \\ge 1.0$.
    """
    if scale_factor < 1.0 - 1e-12:
        raise ValueError(f"scale_factor must be >= 1.0, got {scale_factor}.")
    if abs(scale_factor - 1.0) < 1e-12:
        return ir

    rng = np.random.default_rng(seed)
    # Expected gate multiplicity = 1 + 2 * (k_int + p_rem) = scale_factor => mean_pairs = (s - 1)/2
    mean_pairs = 0.5 * (scale_factor - 1.0)
    k_int = int(math.floor(mean_pairs))
    p_rem = mean_pairs - k_int

    out: list[QuantumInstruction] = []
    for inst in ir.instructions:
        if inst.name in ("measure", "reset") or (two_qubit_only and len(inst.qubits) < 2):
            out.append(inst)
            continue
        pairs = k_int + (1 if rng.random() < p_rem else 0)
        out.append(inst)
        if pairs > 0:
            inv = invert_instruction(inst)
            for _ in range(pairs):
                out.append(inv)
                out.append(inst)

    return QuantumIRCircuit(
        num_qubits=ir.num_qubits,
        instructions=out,
        global_phase=ir.global_phase,
        num_clbits=ir.num_clbits,
        data_qubits=ir.data_qubits,
        ancilla_contract=ir.ancilla_contract,
        name=f"{ir.name}_lfold_{scale_factor:.2f}",
    )


def extrapolate_zne_exponential(
    scale_factors: list[float],
    values: list[float],
) -> float:
    """Extrapolate noisy expectation values $E(s) \\approx a + b e^{-c s}$ (or pure $b e^{-c s}$) to $s \\to 0$."""
    xs = np.asarray(scale_factors, dtype=float)
    ys = np.asarray(values, dtype=float)
    if len(xs) < 2:
        return float(ys[0])

    # Fit 2-parameter decaying exponential y(s) = y0 * exp(-c * s) when signs match, or 3-param asymptotic fit
    if len(xs) >= 3:
        import warnings

        try:
            def _model(s: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
                return a + b * np.exp(-c * s)

            p0 = [0.0, float(ys[0]), 0.1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = scipy.optimize.curve_fit(
                    _model,
                    xs,
                    ys,
                    p0=p0,
                    bounds=([-2.0, -4.0, 1e-5], [2.0, 4.0, 10.0]),
                    maxfev=2000,
                )
            val = float(popt[0] + popt[1])
            if abs(val) <= 1.5:
                return val
        except Exception:
            pass

    if np.all(ys > 1e-8) or np.all(ys < -1e-8):
        sgn = 1.0 if ys[0] > 0 else -1.0
        slope, intercept = np.polyfit(xs, np.log(np.abs(ys)), deg=1)
        _ = slope
        return float(sgn * math.exp(intercept))

    _, intercept = np.polyfit(xs, ys, deg=1)
    return float(intercept)


def insert_dynamical_decoupling(
    ir: QuantumIRCircuit,
    sequence: str = "XY4",
) -> QuantumIRCircuit:
    """Partition ``ir`` into parallel gate moments and insert phase-exact ``CPMG`` ($X-X$) or
    ``XY4`` ($X-Y-X-Y$ with global $+\\pi$ compensation since $Y X Y X = -I$) on idle wires during
    entangling moments!
    """
    seq_u = sequence.upper()
    if seq_u not in ("CPMG", "XY4"):
        raise ValueError(f"Unsupported dynamical decoupling sequence '{sequence}'; expected 'CPMG' or 'XY4'.")

    # Group instructions greedily into disjoint-qubit moments
    moments: list[list[QuantumInstruction]] = []
    curr: list[QuantumInstruction] = []
    busy: set[int] = set()
    for inst in ir.instructions:
        if set(inst.qubits) & busy:
            moments.append(curr)
            curr = [inst]
            busy = set(inst.qubits)
        else:
            curr.append(inst)
            busy.update(inst.qubits)
    if curr:
        moments.append(curr)

    out: list[QuantumInstruction] = []
    gp = float(ir.global_phase)
    all_wires = set(range(ir.num_qubits))

    for mom in moments:
        has_2q = any(len(i.qubits) >= 2 for i in mom)
        active = {q for i in mom for q in i.qubits}
        out.extend(mom)
        if has_2q:
            idle = sorted(all_wires - active)
            for w in idle:
                if seq_u == "CPMG":
                    out.append(QuantumInstruction("x", (w,)))
                    out.append(QuantumInstruction("x", (w,)))
                else:
                    # Y X Y X = (i XZ) X (i XZ) X = - X Z X X Z X = - X Z Z X = -I => add pi to global_phase!
                    out.extend(
                        [
                            QuantumInstruction("x", (w,)),
                            QuantumInstruction("y", (w,)),
                            QuantumInstruction("x", (w,)),
                            QuantumInstruction("y", (w,)),
                        ]
                    )
                    gp += math.pi

    return QuantumIRCircuit(
        num_qubits=ir.num_qubits,
        instructions=out,
        global_phase=gp,
        num_clbits=ir.num_clbits,
        data_qubits=ir.data_qubits,
        ancilla_contract=ir.ancilla_contract,
        name=f"{ir.name}_dd_{seq_u}",
    )


def mitigate_readout_counts(
    counts: dict[str, int],
    readout_error: float,
) -> dict[str, float]:
    """Invert symmetric per-qubit readout bit-flip confusion matrix $M_1^{\\otimes n}$ on empirical shot counts."""
    total = sum(counts.values())
    if total == 0:
        return {}
    sample_key = next(iter(counts.keys()))
    n = len(sample_key)
    p = float(readout_error)
    if p <= 0.0:
        return {k: v / total for k, v in counts.items()}
    if abs(1.0 - 2.0 * p) < 1e-9:
        raise ValueError("Readout confusion matrix is singular at readout_error = 0.5.")

    prob_vec = np.zeros(1 << n, dtype=float)
    for bstr, cnt in counts.items():
        prob_vec[int(bstr, 2)] = cnt / total

    m1_inv = np.array([[1.0 - p, -p], [-p, 1.0 - p]], dtype=float) / (1.0 - 2.0 * p)
    # Apply Kronecker factor M_1^{-1} along each of the n tensor axes in O(n 2^n) time!
    tensor = prob_vec.reshape([2] * n)
    for ax in range(n):
        tensor = np.tensordot(m1_inv, tensor, axes=([1], [ax]))
        tensor = np.moveaxis(tensor, 0, ax)

    clipped = np.maximum(tensor.reshape(1 << n), 0.0)
    norm = float(np.sum(clipped))
    if norm > 1e-15:
        clipped /= norm
    return {format(idx, f"0{n}b"): float(val) for idx, val in enumerate(clipped) if val > 1e-9}


def mitigate_pec_depolarizing(
    ir: QuantumIRCircuit,
    observable: Any,
    two_qubit_depolarizing: float,
    *,
    initial_state: Any = None,
    num_samples: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Monte-Carlo Probabilistic Error Cancellation (PEC) estimator inverting 1Q-per-wire 2Q depolarizing noise.

    For single-qubit depolarizing channel $\\mathcal{E}_p(\\rho) = (1 - p)\\rho + \\frac{p}{3}(X\\rho X + Y\\rho Y + Z\\rho Z)$
    (where Qiskit/Cirq Kraus parameter ``p_kraus`` has $\\mathcal{E}(\\rho) = (1 - 3 p_k/4)\\rho + (p_k/4)(X\\rho X + Y\\rho Y + Z\\rho Z)$,
    i.e., $p_{\\text{pauli}} = 3 p_k / 4$), the exact inverse superoperator is:
    $$\\mathcal{E}^{-1}(\\rho) = \\eta_0 \\rho - \\eta_1 (X\\rho X + Y\\rho Y + Z\\rho Z), \\quad
    \\eta_0 = \\frac{1 - p_k / 2}{1 - p_k}, \\quad \\eta_1 = \\frac{p_k / 4}{1 - p_k}, \\quad \\gamma = \\eta_0 + 3\\eta_1 = \\frac{1 + p_k/2}{1 - p_k}.$$
    Returns ``(pec_mitigated_expectation, one_norm_overhead_gamma_total)``.
    """
    from tqg.config import NoiseConfig, PlatformConfig, TQGConfig
    from tqg.core.operators import PauliHamiltonian
    from tqg.core.subroutine import CompiledSubroutine
    from tqg.execution.runner import ExecutionEngine

    pk = float(two_qubit_depolarizing)
    if pk <= 0.0:
        sub = CompiledSubroutine("pec_0", "pec", "qiskit", ir)
        res = ExecutionEngine().execute(
            sub, TQGConfig(parameters={"initial_state": initial_state, "observables": [observable]})
        )
        return float(res.expectation_values[0]), 1.0

    eta0 = (1.0 - 0.5 * pk) / (1.0 - pk)
    eta1 = (0.25 * pk) / (1.0 - pk)
    gamma_1q = eta0 + 3.0 * eta1
    probs = np.array([eta0 / gamma_1q, eta1 / gamma_1q, eta1 / gamma_1q, eta1 / gamma_1q], dtype=float)
    signs = [1.0, -1.0, -1.0, -1.0]
    paulis = ["i", "x", "y", "z"]

    n_2q_wires = sum(len(inst.qubits) for inst in ir.instructions if len(inst.qubits) >= 2)
    gamma_total = gamma_1q ** n_2q_wires

    rng = np.random.default_rng(seed)
    pham = PauliHamiltonian.from_any(observable)
    engine = ExecutionEngine()
    plat = PlatformConfig(
        mode="density_matrix",
        noise=NoiseConfig(enabled=True, two_qubit_depolarizing=pk),
    )

    estimates: list[float] = []
    for _ in range(num_samples):
        sampled_insts: list[QuantumInstruction] = []
        sgn_prod = 1.0
        for inst in ir.instructions:
            sampled_insts.append(inst)
            if len(inst.qubits) >= 2:
                for w in inst.qubits:
                    choice = int(rng.choice(4, p=probs))
                    sgn_prod *= signs[choice]
                    if choice > 0:
                        sampled_insts.append(QuantumInstruction(paulis[choice], (w,)))
        s_ir = QuantumIRCircuit(num_qubits=ir.num_qubits, instructions=sampled_insts, global_phase=ir.global_phase)
        s_sub = CompiledSubroutine("pec_traj", "pec", "qiskit", s_ir)
        r = engine.execute(
            s_sub,
            TQGConfig(parameters={"initial_state": initial_state, "observables": [pham]}, platform=plat),
        )
        estimates.append(gamma_total * sgn_prod * float(r.expectation_values[0]))

    return float(np.mean(estimates)), float(gamma_total)
