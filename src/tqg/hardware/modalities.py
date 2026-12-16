"""Hardware-Modality-Specific Compilers: Trapped-Ion ($R_{XX}$) & Neutral-Atom (`CCZ` / Zone) (Item 14)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm


@dataclass(frozen=True)
class ModalityInstruction:
    """Hardware-modality native instruction (e.g., trapped-ion ``rxx`` or neutral-atom ``ccz``)."""

    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass
class ModalityProgram:
    """Compiled modality-specific circuit with native gate metrics and lossless ``to_ir()`` lowering."""

    modality: str
    num_qubits: int
    instructions: list[ModalityInstruction]
    global_phase: float = 0.0
    shuttling_moves: int = 0

    def native_gate_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for inst in self.instructions:
            counts[inst.name] = counts.get(inst.name, 0) + 1
        return counts

    def to_ir(self) -> QuantumIRCircuit:
        """Lower modality-native gates (`rxx`, `ccz`) into canonical ``QuantumIRCircuit`` for universal verification."""
        out: list[QuantumInstruction] = []
        gp = self.global_phase
        for inst in self.instructions:
            if inst.name == "rxx":
                # exp(-i theta/2 X \otimes X) = H_0 H_1 CX_{0,1} Rz(theta)_1 CX_{0,1} H_0 H_1
                q0, q1 = inst.qubits
                theta = inst.params[0]
                out.extend(
                    [
                        QuantumInstruction("h", (q0,)),
                        QuantumInstruction("h", (q1,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("rz", (q1,), (theta,)),
                        QuantumInstruction("cx", (q0, q1)),
                        QuantumInstruction("h", (q0,)),
                        QuantumInstruction("h", (q1,)),
                    ]
                )
            elif inst.name == "ccz":
                q0, q1, q2 = inst.qubits
                out.extend(
                    [
                        QuantumInstruction("h", (q2,)),
                        QuantumInstruction("ccx", (q0, q1, q2)),
                        QuantumInstruction("h", (q2,)),
                    ]
                )
            else:
                out.append(QuantumInstruction(inst.name, inst.qubits, inst.params))
        return QuantumIRCircuit(num_qubits=self.num_qubits, instructions=out, global_phase=gp, name=f"{self.modality}_prog")


def compile_hamiltonian_trapped_ion(
    hamiltonian: Any,
    evolution_time: float,
    *,
    trotter_steps: int = 4,
    suzuki_order: int = 2,
) -> ModalityProgram:
    """Compile Pauli Hamiltonian evolution directly into all-to-all Trapped-Ion Mølmer–Sørensen ``rxx`` gates.

    - 2-body Pauli terms $c P_i P_j$ compile into **a single native ``rxx(2 c dt)`` gate** (1 entangling
      gate instead of 2 CNOTs!).
    - $w$-body Pauli strings ($w \\ge 3$) use an $X$-basis Mølmer–Sørensen parity fountain around ``rx(2 c dt)``.
    """
    ham = PauliHamiltonian.from_any(hamiltonian)
    n = ham.num_qubits
    insts: list[ModalityInstruction] = []
    gp = 0.0

    def _emit_term_ion(term: PauliTerm, dt: float) -> None:
        nonlocal gp
        c = float(term.coeff.real)
        if not term.paulis:
            gp += -c * dt
            return
        active = list(term.paulis)
        # Rotate each active qubit from P_q basis into X basis (Z -> H, Y -> Rz(-pi/2))
        # Check: Rz(-pi/2)^\dagger X Rz(-pi/2) = diag(e^{i pi/4}, e^{-i pi/4}) X diag(e^{-i pi/4}, e^{i pi/4}) = -Y;
        # Using Ry(-pi/2) for Z (Ry(-pi/2) X Ry(pi/2) = -Z) -> easiest exact basis map to X:
        # H Z H = X  =>  Z = H X H
        # S X S^\dagger = Y  =>  applying S^\dagger before X and S after X conjugates X -> S X S^\dagger = Y!
        for q, sym in active:
            if sym == "Z":
                insts.append(ModalityInstruction("h", (q,)))
            elif sym == "Y":
                insts.append(ModalityInstruction("sdg", (q,)))

        if len(active) == 1:
            insts.append(ModalityInstruction("rx", (active[0][0],), (2.0 * c * dt,)))
        elif len(active) == 2:
            # Direct single Mølmer-Sørensen R_XX(2 * c * dt) gate!
            insts.append(ModalityInstruction("rxx", (active[0][0], active[1][0]), (2.0 * c * dt,)))
        else:
            # X-basis CNOT ladder: since CX(ctrl, targ) maps X_ctrl X_targ -> X_ctrl, target=ctrl!
            root = active[0][0]
            for q, _ in active[1:]:
                insts.append(ModalityInstruction("cx", (root, q)))
            insts.append(ModalityInstruction("rx", (root,), (2.0 * c * dt,)))
            for q, _ in reversed(active[1:]):
                insts.append(ModalityInstruction("cx", (root, q)))

        for q, sym in reversed(active):
            if sym == "Z":
                insts.append(ModalityInstruction("h", (q,)))
            elif sym == "Y":
                insts.append(ModalityInstruction("s", (q,)))

    dt = float(evolution_time) / trotter_steps
    for _ in range(trotter_steps):
        if suzuki_order == 1:
            for t in ham.terms:
                _emit_term_ion(t, dt)
        else:
            for t in ham.terms:
                _emit_term_ion(t, 0.5 * dt)
            for t in reversed(ham.terms):
                _emit_term_ion(t, 0.5 * dt)

    return ModalityProgram(modality="trapped_ion", num_qubits=n, instructions=insts, global_phase=gp)


def compile_ir_neutral_atom(ir: QuantumIRCircuit, *, interaction_radius: int = 2) -> ModalityProgram:
    """Compile a ``QuantumIRCircuit`` into Neutral-Atom Rydberg native ``cz`` + ``ccz`` instructions,
    accounting for atom-zone shuttling moves whenever interacting atoms exceed ``interaction_radius``.
    """
    insts: list[ModalityInstruction] = []
    shuttles = 0
    for op in ir.instructions:
        n = op.name
        qs = op.qubits
        ps = tuple(float(p) for p in op.params)
        if len(qs) >= 2 and (max(qs) - min(qs)) > interaction_radius:
            shuttles += 2  # Shuttle into Rydberg zone and return to storage zone

        if n == "cx":
            # Native Rydberg CZ conjugation: CX(0, 1) = H(1) CZ(0, 1) H(1)
            insts.append(ModalityInstruction("h", (qs[1],)))
            insts.append(ModalityInstruction("cz", qs))
            insts.append(ModalityInstruction("h", (qs[1],)))
        elif n == "ccx":
            # Native 3-atom Rydberg blockade CCZ: CCX(0, 1, 2) = H(2) CCZ(0, 1, 2) H(2)
            insts.append(ModalityInstruction("h", (qs[2],)))
            insts.append(ModalityInstruction("ccz", qs))
            insts.append(ModalityInstruction("h", (qs[2],)))
        else:
            insts.append(ModalityInstruction(n, qs, ps))

    return ModalityProgram(
        modality="neutral_atom",
        num_qubits=ir.num_qubits,
        instructions=insts,
        global_phase=float(ir.global_phase),
        shuttling_moves=shuttles,
    )
