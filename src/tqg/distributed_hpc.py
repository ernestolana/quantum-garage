"""Hybrid HPC–Quantum & Distributed Multi-QPU Orchestration (Frontier 5):
1. Exact Quasi-Probability Gate Knitting (``knit_bipartite_circuit``): cuts cross-partition
   entangling gates (``cz``, ``cx``) across two smaller QPU subregisters ($n_A + n_B = N$) with optimal
   sampling overhead $\\gamma = 3^K$ per Mitarai & Fujii (2021), reconstructing exact $N$-qubit
   Pauli Hamiltonian expectation values without cross-QPU quantum links.
2. Entanglement-Assisted Distributed Gate Teleportation (``compile_distributed_gate_teleportation``):
   lowers cross-QPU entangling gates into shared ``ebit`` Bell pairs, mid-circuit measurements, and
   classical feed-forward ``MultiLevelDialectProgram`` schedules.
3. Hybrid Quantum Krylov Subspace Diagonalization (``quantum_krylov_diagonalize``): generates real-time
   evolved Krylov states $|\\psi_k\\rangle = e^{-i H k \\Delta t}|\\psi_0\\rangle$ via TQG subroutines and
   solves the regularized generalized eigenvalue problem $\\tilde{H} v = E S v$ on the classical HPC host.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg

import tqg
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm, _PAULI_MATRICES
from tqg.dialects import (
    ConditionalOp,
    DialectLevel,
    DynamicOp,
    GateOp,
    MidCircuitMeasureOp,
    MultiLevelDialectProgram,
)
from tqg.simulators import _gate_matrix_1q, _gate_matrix_2q


# ===========================================================================
# 1. Exact Multi-QPU Quasi-Probability Gate Knitting (Gamma = 3 per CZ/CX)
# ===========================================================================

# Optimal 6-term superoperator decomposition of U_CZ(rho) = CZ rho CZ^dagger:
#   U_CZ = +1/2 (S  x S ) + 1/2 (Sdg x Sdg)
#          +1/2 (I  x D_Z) - 1/2 (Z   x D_Z)
#          +1/2 (D_Z x I ) - 1/2 (D_Z x Z  )
# where D_Z(sigma) = Pi_0 sigma Pi_0 - Pi_1 sigma Pi_1 (projective Z measurement weighted by (-1)^m).
_CZ_KNIT_CHANNELS: tuple[tuple[float, str, str], ...] = (
    (0.5, "s", "s"),
    (0.5, "sdg", "sdg"),
    (0.5, "id", "proj_z"),
    (-0.5, "z", "proj_z"),
    (0.5, "proj_z", "id"),
    (-0.5, "proj_z", "z"),
)


def _expand_cross_2q_to_cx_cz(
    ir: QuantumIRCircuit,
    part_a_set: set[int],
) -> list[QuantumInstruction]:
    """Expand cross-partition controlled rotations (``cp``, ``crz``, ``cry``, ``crx``, ``swap``)
    into ``cx``/``cz`` + local 1Q rotations.
    """
    out: list[QuantumInstruction] = []
    for inst in ir.instructions:
        if len(inst.qubits) == 2 and ((inst.qubits[0] in part_a_set) != (inst.qubits[1] in part_a_set)):
            nm = inst.name
            q0, q1 = inst.qubits
            if nm in ("cx", "cz"):
                out.append(inst)
            elif nm == "swap":
                out.extend(
                    [
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("cx", (q1, q0)),
                        QuantumInstruction("cx", (q0, q1)),
                    ]
                )
            elif nm == "cp":
                ang = float(inst.params[0])
                out.extend(
                    [
                        QuantumInstruction("p", (q0,), (0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("p", (q1,), (-0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("p", (q1,), (0.5 * ang,)),
                    ]
                )
            elif nm == "crz":
                ang = float(inst.params[0])
                out.extend(
                    [
                        QuantumInstruction("rz", (q1,), (0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("rz", (q1,), (-0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                    ]
                )
            elif nm == "cry":
                ang = float(inst.params[0])
                out.extend(
                    [
                        QuantumInstruction("ry", (q1,), (0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("ry", (q1,), (-0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                    ]
                )
            elif nm == "crx":
                ang = float(inst.params[0])
                out.extend(
                    [
                        QuantumInstruction("h", (q1,)),
                        QuantumInstruction("rz", (q1,), (0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("rz", (q1,), (-0.5 * ang,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("h", (q1,)),
                    ]
                )
            else:
                raise ValueError(f"Unsupported cross-partition 2Q gate '{nm}'; decompose to CX/CZ first.")
        else:
            out.append(inst)
    return out


def _normalize_cross_gates_to_cz(
    ir: QuantumIRCircuit,
    part_a_set: set[int],
) -> list[QuantumInstruction]:
    """Rewrite cross-partition ``cx(c, t)`` into ``h(t); cz(c, t); h(t)`` so all cut gates are ``cz``."""
    expanded = _expand_cross_2q_to_cx_cz(ir, part_a_set)
    out: list[QuantumInstruction] = []
    for inst in expanded:
        if len(inst.qubits) == 2 and ((inst.qubits[0] in part_a_set) != (inst.qubits[1] in part_a_set)):
            if inst.name == "cz":
                out.append(inst)
            elif inst.name == "cx":
                c, t = inst.qubits
                out.append(QuantumInstruction("h", (t,)))
                out.append(QuantumInstruction("cz", (c, t)))
                out.append(QuantumInstruction("h", (t,)))
        else:
            out.append(inst)
    return out


def _apply_1q_pure(psi: np.ndarray, n: int, wire: int, mat: np.ndarray) -> np.ndarray:
    t = psi.reshape([2] * n)
    u = np.tensordot(mat, t, axes=([1], [wire]))
    return np.moveaxis(u, 0, wire).reshape(1 << n)


def _apply_2q_pure(psi: np.ndarray, n: int, w0: int, w1: int, mat4: np.ndarray) -> np.ndarray:
    t = psi.reshape([2] * n)
    g = mat4.reshape(2, 2, 2, 2)
    u = np.tensordot(g, t, axes=([2, 3], [w0, w1]))
    curr = [w0, w1] + [ax for ax in range(n) if ax not in (w0, w1)]
    return np.transpose(u, np.argsort(curr)).reshape(1 << n)


def _evolve_local_subcircuit_branches(
    num_local_qubits: int,
    ops: Sequence[tuple[str, tuple[int, ...], tuple[float, ...]]],
    psi_init: np.ndarray,
) -> list[tuple[float, np.ndarray]]:
    """Evolve a local partition subcircuit containing unitary gates and ``proj_z`` signed projections,
    returning weighted unnormalized/normalized pure state branches ``[(coeff_weight, psi_branch), ...]``.
    """
    branches: list[tuple[float, np.ndarray]] = [(1.0, psi_init.copy())]
    n = num_local_qubits

    for name, qs, params in ops:
        if name == "id":
            continue
        if name == "proj_z":
            w = qs[0]
            next_branches: list[tuple[float, np.ndarray]] = []
            for weight, vec in branches:
                tensor = vec.reshape([2] * n)
                for m in (0, 1):
                    slc = [slice(None)] * n
                    slc[w] = m
                    prob = float(np.sum(np.abs(tensor[tuple(slc)]) ** 2))
                    if prob > 1e-30:
                        proj_t = np.zeros_like(tensor)
                        proj_t[tuple(slc)] = tensor[tuple(slc)] / math.sqrt(prob)
                        sign = 1.0 if m == 0 else -1.0
                        next_branches.append((weight * sign * prob, proj_t.reshape(1 << n)))
            branches = next_branches
        elif len(qs) == 1:
            mat = _gate_matrix_1q(name, params)
            branches = [(wt, _apply_1q_pure(vec, n, qs[0], mat)) for wt, vec in branches]
        elif len(qs) == 2:
            mat4 = _gate_matrix_2q(name, params)
            branches = [(wt, _apply_2q_pure(vec, n, qs[0], qs[1], mat4)) for wt, vec in branches]
        else:
            raise ValueError(f"Unsupported local gate arity in subcircuit: '{name}' on {qs}.")

    return branches


def _pauli_string_expval(psi: np.ndarray, n: int, pauli_map: dict[int, str]) -> float:
    ket = psi.copy()
    for q, p_char in pauli_map.items():
        if p_char != "I":
            ket = _apply_1q_pure(ket, n, q, _PAULI_MATRICES[p_char])
    return float(np.real(np.vdot(psi, ket)))


@dataclass
class CircuitKnittingResult:
    """Result of multi-QPU quasi-probability gate knitting."""

    expectation_value: float
    num_cut_gates: int
    gamma_sampling_overhead: float
    shot_inflation_factor: float
    num_subcircuit_configurations: int
    partition_sizes: tuple[int, int]


def knit_bipartite_circuit(
    ir: QuantumIRCircuit,
    partition_a_qubits: Sequence[int],
    observable: PauliHamiltonian,
    *,
    initial_state_a: np.ndarray | None = None,
    initial_state_b: np.ndarray | None = None,
    force_python: bool = False,
) -> CircuitKnittingResult:
    """Cut all cross-partition gates between ``partition_a_qubits`` and its complement, execute
    independent smaller subcircuits on QPU A ($n_A$ qubits) and QPU B ($n_B$ qubits), and reconstruct
    the exact $N$-qubit expectation value $\\langle O \\rangle$.
    """
    part_a = sorted(set(int(q) for q in partition_a_qubits))
    part_a_set = set(part_a)
    part_b = [q for q in range(ir.num_qubits) if q not in part_a_set]
    n_a, n_b = len(part_a), len(part_b)
    if n_a == 0 or n_b == 0:
        raise ValueError("Both QPU partitions must contain at least 1 qubit.")

    map_a = {q: idx for idx, q in enumerate(part_a)}
    map_b = {q: idx for idx, q in enumerate(part_b)}

    psi_a0 = (
        np.asarray(initial_state_a, dtype=complex)
        if initial_state_a is not None
        else np.eye(1, 1 << n_a, 0, dtype=complex).ravel()
    )
    psi_b0 = (
        np.asarray(initial_state_b, dtype=complex)
        if initial_state_b is not None
        else np.eye(1, 1 << n_b, 0, dtype=complex).ravel()
    )

    norm_insts = _normalize_cross_gates_to_cz(ir, part_a_set)
    cut_indices = [
        idx
        for idx, inst in enumerate(norm_insts)
        if len(inst.qubits) == 2 and ((inst.qubits[0] in part_a_set) != (inst.qubits[1] in part_a_set))
    ]
    num_cuts = len(cut_indices)
    cut_pos_map = {inst_idx: cut_k for cut_k, inst_idx in enumerate(cut_indices)}

    gamma = float(3**num_cuts)
    num_configs = int(6**num_cuts)
    total_expval = 0.0

    # Pre-split observable terms into local Pauli maps on A and B
    split_terms: list[tuple[complex, dict[int, str], dict[int, str]]] = []
    for term in observable.terms:
        pa: dict[int, str] = {}
        pb: dict[int, str] = {}
        for q, ch in term.pauli_dict.items():
            if ch != "I":
                if q in part_a_set:
                    pa[map_a[q]] = ch
                else:
                    pb[map_b[q]] = ch
        split_terms.append((term.coeff, pa, pb))

    from tqg.native_accel import knit_evaluate_bipartite_fast

    fast_knit = knit_evaluate_bipartite_fast(
        norm_insts,
        part_a_set,
        map_a,
        map_b,
        n_a,
        n_b,
        psi_a0,
        psi_b0,
        split_terms,
        force_python=force_python,
    )
    if fast_knit is not None:
        return CircuitKnittingResult(
            expectation_value=float(fast_knit[0]),
            num_cut_gates=num_cuts,
            gamma_sampling_overhead=gamma,
            shot_inflation_factor=float(gamma**2),
            num_subcircuit_configurations=num_configs,
            partition_sizes=(n_a, n_b),
        )

    for choice_tuple in itertools.product(range(6), repeat=num_cuts):
        coeff_prod = 1.0
        ops_a: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
        ops_b: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []

        for idx, inst in enumerate(norm_insts):
            if idx in cut_pos_map:
                c_idx = choice_tuple[cut_pos_map[idx]]
                w_c, op_first, op_second = _CZ_KNIT_CHANNELS[c_idx]
                coeff_prod *= w_c
                q0, q1 = inst.qubits
                if q0 in part_a_set:
                    ops_a.append((op_first, (map_a[q0],), ()))
                    ops_b.append((op_second, (map_b[q1],), ()))
                else:
                    ops_b.append((op_first, (map_b[q0],), ()))
                    ops_a.append((op_second, (map_a[q1],), ()))
            else:
                ps = tuple(float(p) for p in inst.params)
                if inst.qubits[0] in part_a_set:
                    ops_a.append((inst.name, tuple(map_a[q] for q in inst.qubits), ps))
                else:
                    ops_b.append((inst.name, tuple(map_b[q] for q in inst.qubits), ps))

        branches_a = _evolve_local_subcircuit_branches(n_a, ops_a, psi_a0)
        branches_b = _evolve_local_subcircuit_branches(n_b, ops_b, psi_b0)

        for term_coeff, pa, pb in split_terms:
            exp_a = sum(wt * _pauli_string_expval(va, n_a, pa) for wt, va in branches_a)
            exp_b = sum(wt * _pauli_string_expval(vb, n_b, pb) for wt, vb in branches_b)
            total_expval += coeff_prod * float(np.real(term_coeff)) * exp_a * exp_b

    return CircuitKnittingResult(
        expectation_value=float(total_expval),
        num_cut_gates=num_cuts,
        gamma_sampling_overhead=gamma,
        shot_inflation_factor=float(gamma**2),
        num_subcircuit_configurations=num_configs,
        partition_sizes=(n_a, n_b),
    )


# ===========================================================================
# 2. Entanglement-Assisted Distributed Gate Teleportation Compiler
# ===========================================================================


def compile_distributed_gate_teleportation(
    ir: QuantumIRCircuit,
    partition_a_qubits: Sequence[int],
) -> tuple[MultiLevelDialectProgram, dict[str, int]]:
    """Compile cross-partition ``cx``/``cz`` gates into Bell-pair (``ebit``) generation, local CNOTs,
    mid-circuit measurements with reset, and classical feed-forward ``ConditionalOp``s.

    Allocates 2 communication qubits ``ebit_a = N`` and ``ebit_b = N + 1`` (reused via reset across
    every non-local entangling gate) and 2 classical bits ``cbit 0, 1``.
    """
    part_a_set = set(int(q) for q in partition_a_qubits)
    n = ir.num_qubits
    ebit_a, ebit_b = n, n + 1
    ops: list[DynamicOp] = []
    ebits_consumed = 0

    def _emit_teleported_cx(ctrl: int, targ: int) -> None:
        nonlocal ebits_consumed
        ebits_consumed += 1
        comm_ctrl = ebit_a if (ctrl in part_a_set) else ebit_b
        comm_targ = ebit_b if (ctrl in part_a_set) else ebit_a

        # 1. Distribute fresh Bell pair |Phi+> on (comm_ctrl, comm_targ)
        ops.append(GateOp(QuantumInstruction("h", (comm_ctrl,))))
        ops.append(GateOp(QuantumInstruction("cx", (comm_ctrl, comm_targ))))
        # 2. Local CNOTs on each QPU
        ops.append(GateOp(QuantumInstruction("cx", (ctrl, comm_ctrl))))
        ops.append(GateOp(QuantumInstruction("cx", (comm_targ, targ))))
        # 3. Measure comm_ctrl in Z basis -> cbit 0 (and reset comm_ctrl); feed-forward X Correction
        ops.append(MidCircuitMeasureOp(comm_ctrl, 0, reset_after=True))
        ops.append(
            ConditionalOp(
                cbit=0,
                expected_value=1,
                then_ops=(
                    GateOp(QuantumInstruction("x", (comm_targ,))),
                    GateOp(QuantumInstruction("x", (targ,))),
                ),
            )
        )
        # 4. Measure comm_targ in X basis -> cbit 1 (and reset comm_targ); feed-forward Z Correction
        ops.append(GateOp(QuantumInstruction("h", (comm_targ,))))
        ops.append(MidCircuitMeasureOp(comm_targ, 1, reset_after=True))
        ops.append(
            ConditionalOp(
                cbit=1,
                expected_value=1,
                then_ops=(GateOp(QuantumInstruction("z", (ctrl,))),),
            )
        )

    for inst in _expand_cross_2q_to_cx_cz(ir, part_a_set):
        if len(inst.qubits) == 2 and ((inst.qubits[0] in part_a_set) != (inst.qubits[1] in part_a_set)):
            q0, q1 = inst.qubits
            if inst.name == "cx":
                _emit_teleported_cx(q0, q1)
            elif inst.name == "cz":
                ops.append(GateOp(QuantumInstruction("h", (q1,))))
                _emit_teleported_cx(q0, q1)
                ops.append(GateOp(QuantumInstruction("h", (q1,))))
            else:
                raise ValueError(f"Decompose cross-QPU gate '{inst.name}' into CX/CZ before teleportation.")
        else:
            ops.append(GateOp(inst))

    prog = MultiLevelDialectProgram(
        num_qubits=n + 2,
        num_clbits=2,
        level=DialectLevel.CONTROL_FLOW,
        ops=ops,
        global_phase=float(ir.global_phase),
        name=f"{ir.name}_teleported",
    )
    return prog, {"ebits_consumed": ebits_consumed, "comm_qubits": 2, "data_qubits": n}


# ===========================================================================
# 3. Hybrid HPC–Quantum Real-Time Krylov Subspace Diagonalization (QKSD)
# ===========================================================================


@dataclass
class KrylovDiagonalizationResult:
    """Result of Hybrid Quantum Krylov Subspace Diagonalization."""

    ground_energy: float
    eigenvalues: list[float]
    exact_ground_energy: float
    absolute_error: float
    effective_subspace_rank: int
    krylov_dim: int


def quantum_krylov_diagonalize(
    hamiltonian: PauliHamiltonian,
    *,
    reference_state: np.ndarray | None = None,
    krylov_dim: int = 6,
    dt: float = 0.45,
    method: str = "suzuki_trotter",
    suzuki_order: int = 2,
    error_budget: float = 1e-6,
    regularization_threshold: float = 1e-9,
) -> KrylovDiagonalizationResult:
    """Compute ground and low-lying eigenvalues of ``hamiltonian`` via real-time Quantum Krylov
    Subspace Diagonalization ($|\\psi_k\\rangle = U(k \\Delta t)|\\psi_0\\rangle$) coupled with regularized
    generalized eigensolving on the classical HPC host.
    """
    n = hamiltonian.num_qubits
    dim = 1 << n
    h_mat = hamiltonian.to_matrix(endianness="big")
    exact_evals = np.linalg.eigvalsh(h_mat)
    exact_e0 = float(exact_evals[0])

    if reference_state is None:
        # Prepare a balanced superposition with non-zero overlap across symmetry sectors
        rng = np.random.default_rng(7)
        psi0 = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
        psi0 /= np.linalg.norm(psi0)
    else:
        psi0 = np.asarray(reference_state, dtype=complex).copy()
        psi0 /= np.linalg.norm(psi0)

    # Generate step propagator subroutine U(dt) via TQG's HamiltonianSimulation engine
    step_sub = tqg.build_hamiltonian_subroutine(
        hamiltonian,
        time=dt,
        method=method,
        suzuki_order=suzuki_order,
        error_budget=error_budget,
    )
    u_dt = step_sub.to_unitary(endianness="big")
    if u_dt.shape[0] > dim:
        # Project onto |0>_ancilla block if block-encoded method was chosen
        u_dt = u_dt[:dim, :dim]

    krylov_vecs: list[np.ndarray] = [psi0]
    curr = psi0
    for _ in range(1, krylov_dim):
        curr = u_dt @ curr
        curr /= max(float(np.linalg.norm(curr)), 1e-30)
        krylov_vecs.append(curr)

    # Assemble K x K Gram matrix S_{jk} = <psi_j | psi_k> and projected H_{jk} = <psi_j | H | psi_k>
    k_mat = np.column_stack(krylov_vecs)  # (dim, K)
    s_gram = k_mat.conj().T @ k_mat
    h_proj = k_mat.conj().T @ (h_mat @ k_mat)
    s_gram = 0.5 * (s_gram + s_gram.conj().T)
    h_proj = 0.5 * (h_proj + h_proj.conj().T)

    # Canonical Löwdin orthogonalization with singular-value thresholding (HPC numerical stability)
    s_evals, s_evecs = scipy.linalg.eigh(s_gram)
    keep = s_evals > regularization_threshold * max(1.0, float(np.max(s_evals)))
    x_orth = s_evecs[:, keep] / np.sqrt(s_evals[keep])[None, :]
    h_eff = x_orth.conj().T @ h_proj @ x_orth
    h_eff = 0.5 * (h_eff + h_eff.conj().T)
    krylov_evals = np.sort(np.real(scipy.linalg.eigvalsh(h_eff)))

    e0 = float(krylov_evals[0])
    return KrylovDiagonalizationResult(
        ground_energy=e0,
        eigenvalues=[float(v) for v in krylov_evals],
        exact_ground_energy=exact_e0,
        absolute_error=abs(e0 - exact_e0),
        effective_subspace_rank=int(np.sum(keep)),
        krylov_dim=krylov_dim,
    )
