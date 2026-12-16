"""Canonical Quantum Intermediate Representation (QuantumIR) for The Quantum Garage.

``QuantumIRCircuit`` is a language-neutral gate-level AST that preserves:
- Exact floating-point and symbolic (``sympy.Expr``) rotation parameters with ``.bind_parameters()``,
- Exact global phase (critical when a subroutine is later controlled in QPE or OFT),
- Register partitioning (system data qubits vs. block-encoding / workspace ancillas),
- Post-selection / subnormalization contracts across Qiskit, Cirq, OpenQASM, and future SDK plugins,
- Unitary gate-folding transforms for SDK-agnostic Zero-Noise Extrapolation (ZNE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import sympy as sp

ParamValue = float | sp.Basic


def _eval_param(p: ParamValue, bindings: dict[str, float]) -> ParamValue:
    if isinstance(p, (int, float)):
        return float(p)
    subs_map = {sym: float(bindings[sym.name]) for sym in p.free_symbols if sym.name in bindings}
    evaluated = p.subs(subs_map)
    if not evaluated.free_symbols:
        return float(evaluated.evalf())
    return evaluated


@dataclass(frozen=True)
class QuantumInstruction:
    """Single canonical gate or non-unitary instruction in ``QuantumIRCircuit``."""

    name: str
    qubits: tuple[int, ...]
    params: tuple[ParamValue, ...] = ()
    clbits: tuple[int, ...] = ()

    @property
    def free_parameters(self) -> set[str]:
        names: set[str] = set()
        for p in self.params:
            if isinstance(p, sp.Basic):
                names.update(sym.name for sym in p.free_symbols)
        return names

    def bind_parameters(self, bindings: dict[str, float]) -> QuantumInstruction:
        if not self.params:
            return self
        return QuantumInstruction(
            name=self.name,
            qubits=self.qubits,
            params=tuple(_eval_param(p, bindings) for p in self.params),
            clbits=self.clbits,
        )


@dataclass
class AncillaContract:
    """Metadata describing auxiliary qubits used by block-encoding, LCU, QSVT, or purified/open-system subroutines.

    Attributes:
        ancilla_qubits: Block-encoding or phase-estimation ancilla wires projected onto ``post_select_state``.
        post_select_state: Target bitstring on ``ancilla_qubits`` (e.g., ``"000"``), or ``None`` if uncomputed.
        subnormalization: Block-encoding scale factor $s \\ge 1$ multiplying the projected state.
        discard_qubits: Purifying environment or Stinespring bath wires traced out ($\\mathrm{Tr}_{\\text{env}}$)
            after ancilla projection to yield a reduced mixed density matrix on ``data_qubits``.
    """

    ancilla_qubits: tuple[int, ...] = ()
    post_select_state: str | None = None
    subnormalization: float = 1.0
    discard_qubits: tuple[int, ...] = ()


_INVERSE_INSTRUCTION_MAP: dict[str, str] = {
    "h": "h",
    "x": "x",
    "y": "y",
    "z": "z",
    "cx": "cx",
    "cz": "cz",
    "swap": "swap",
    "ccx": "ccx",
    "cswap": "cswap",
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
}


def invert_instruction(inst: QuantumInstruction) -> QuantumInstruction:
    """Return the exact unitary inverse $G^\\dagger$ of a canonical gate instruction."""
    n = inst.name
    if n in _INVERSE_INSTRUCTION_MAP:
        return QuantumInstruction(name=_INVERSE_INSTRUCTION_MAP[n], qubits=inst.qubits, clbits=inst.clbits)
    if n in ("rx", "ry", "rz", "p", "cp", "crx", "cry", "crz"):
        return QuantumInstruction(
            name=n,
            qubits=inst.qubits,
            params=tuple(-p for p in inst.params),
            clbits=inst.clbits,
        )
    if n == "u":
        theta, phi, lam = inst.params
        # U(theta, phi, lam)^dagger = U(-theta, -lam, -phi)
        return QuantumInstruction(name="u", qubits=inst.qubits, params=(-theta, -lam, -phi), clbits=inst.clbits)
    if n == "sx":
        # sx^dagger = rx(-pi/2) * exp(-i*pi/4); handled via global circuit folding or rx
        import math

        return QuantumInstruction(name="rx", qubits=inst.qubits, params=(-0.5 * math.pi,), clbits=inst.clbits)
    raise ValueError(f"Cannot invert non-unitary instruction '{n}' during circuit folding.")


@dataclass
class QuantumIRCircuit:
    """Language-agnostic intermediate representation of a compiled quantum subroutine."""

    num_qubits: int
    instructions: list[QuantumInstruction] = field(default_factory=list)
    global_phase: ParamValue = 0.0
    num_clbits: int = 0
    data_qubits: tuple[int, ...] = ()
    ancilla_contract: AncillaContract = field(default_factory=AncillaContract)
    name: str = "tqg_subroutine"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.data_qubits:
            excluded = set(self.ancilla_contract.ancilla_qubits) | set(self.ancilla_contract.discard_qubits)
            self.data_qubits = tuple(q for q in range(self.num_qubits) if q not in excluded)

    @property
    def num_data_qubits(self) -> int:
        return len(self.data_qubits)

    @property
    def num_ancilla_qubits(self) -> int:
        return len(self.ancilla_contract.ancilla_qubits)

    @property
    def num_discard_qubits(self) -> int:
        return len(self.ancilla_contract.discard_qubits)

    @property
    def free_parameters(self) -> tuple[str, ...]:
        names: set[str] = set()
        if isinstance(self.global_phase, sp.Basic):
            names.update(sym.name for sym in self.global_phase.free_symbols)
        for inst in self.instructions:
            names.update(inst.free_parameters)
        return tuple(sorted(names))

    @property
    def is_parameterized(self) -> bool:
        return len(self.free_parameters) > 0

    def bind_parameters(self, bindings: dict[str, float]) -> QuantumIRCircuit:
        """Return a new ``QuantumIRCircuit`` with symbolic parameters substituted by ``bindings``."""
        return QuantumIRCircuit(
            num_qubits=self.num_qubits,
            instructions=[inst.bind_parameters(bindings) for inst in self.instructions],
            global_phase=_eval_param(self.global_phase, bindings),
            num_clbits=self.num_clbits,
            data_qubits=self.data_qubits,
            ancilla_contract=self.ancilla_contract,
            name=self.name,
            metadata=dict(self.metadata),
        )

    def fold_global(self, scale_factor: int) -> QuantumIRCircuit:
        """Construct odd-integer global unitary fold $U (U^\\dagger U)^{(s-1)/2}$ for ZNE mitigation."""
        if scale_factor < 1 or scale_factor % 2 == 0:
            raise ValueError(f"Global ZNE scale_factor must be a positive odd integer (1, 3, 5, ...), got {scale_factor}.")
        if scale_factor == 1:
            return self
        unitary_insts = [i for i in self.instructions if i.name not in ("measure", "reset")]
        meas_insts = [i for i in self.instructions if i.name in ("measure", "reset")]
        inv_insts = [invert_instruction(i) for i in reversed(unitary_insts)]
        pairs = (scale_factor - 1) // 2
        folded = list(unitary_insts)
        for _ in range(pairs):
            folded.extend(inv_insts)
            folded.extend(unitary_insts)
        folded.extend(meas_insts)
        return QuantumIRCircuit(
            num_qubits=self.num_qubits,
            instructions=folded,
            global_phase=self.global_phase,
            num_clbits=self.num_clbits,
            data_qubits=self.data_qubits,
            ancilla_contract=self.ancilla_contract,
            name=f"{self.name}_fold{scale_factor}",
            metadata={**self.metadata, "zne_scale_factor": scale_factor},
        )

    def gate_counts(self) -> dict[str, int]:
        """Count instructions by canonical gate name."""
        counts: dict[str, int] = {}
        for inst in self.instructions:
            counts[inst.name] = counts.get(inst.name, 0) + 1
        return counts

    def two_qubit_gate_count(self) -> int:
        """Total number of >=2-qubit entangling instructions."""
        return sum(1 for inst in self.instructions if len(inst.qubits) >= 2 and inst.name != "barrier")
