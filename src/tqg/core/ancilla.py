"""Workspace Ancilla Pool & Width-Recycling Subroutine Composer (Item 9).

Allows multiple ancilla-bearing subroutines (e.g., Unary-Iteration SELECT, LCU, GQSP, or
compute-uncompute blocks) to share and recycle clean auxiliary qubits across sequential stages
so total circuit width scales as $n_{\\text{sys}} + \\max_i m_i$ rather than $n_{\\text{sys}} + \\sum_i m_i$.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from tqg.core.ir import AncillaContract, QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine


@dataclass
class AncillaPool:
    """Dynamic allocator and recycler for clean workspace ancilla wires."""

    num_system_qubits: int
    _free_clean: list[int] = field(default_factory=list)
    _in_use: set[int] = field(default_factory=set)
    _next_wire: int = field(init=False)
    peak_ancillas: int = 0

    def __post_init__(self) -> None:
        self._next_wire = self.num_system_qubits

    @property
    def total_allocated_qubits(self) -> int:
        return self._next_wire

    def acquire_clean(self, count: int) -> tuple[int, ...]:
        """Acquire ``count`` clean $|0\\rangle$-initialized ancilla wire indices (reusing freed wires first)."""
        chosen: list[int] = []
        while len(chosen) < count and self._free_clean:
            w = self._free_clean.pop(0)
            self._in_use.add(w)
            chosen.append(w)
        while len(chosen) < count:
            w = self._next_wire
            self._next_wire += 1
            self._in_use.add(w)
            chosen.append(w)
        self.peak_ancillas = max(self.peak_ancillas, len(self._in_use))
        return tuple(chosen)

    def release_clean(self, wires: tuple[int, ...] | list[int]) -> None:
        """Return uncomputed $|0\\rangle$ ancilla wires back to the reusable clean pool."""
        for w in wires:
            if w not in self._in_use:
                raise ValueError(f"Wire {w} is not currently marked as an active ancilla.")
            self._in_use.remove(w)
            if w not in self._free_clean:
                self._free_clean.append(w)
        self._free_clean.sort()


class PooledCircuitBuilder:
    """Composes multiple ``CompiledSubroutine`` blocks onto system wires while recycling clean ancillas."""

    def __init__(self, num_system_qubits: int, name: str = "pooled_pipeline") -> None:
        self.num_system_qubits = num_system_qubits
        self.name = name
        self.pool = AncillaPool(num_system_qubits=num_system_qubits)
        self._instructions: list[QuantumInstruction] = []
        self._global_phase: float = 0.0
        self._persistent_ancillas: list[int] = []
        self._persistent_discards: list[int] = []
        self._post_select_bits: list[str] = []
        self._subnorm: float = 1.0

    def append_subroutine(
        self,
        subroutine: CompiledSubroutine,
        system_wires: tuple[int, ...] | list[int] | None = None,
        *,
        ancillas_uncomputed: bool | None = None,
        reset_post_selected: bool = False,
    ) -> None:
        """Append ``subroutine``, dynamically mapping its ancilla wires from ``self.pool``.

        - If the subroutine's ancillas are cleanly uncomputed (`post_select_state is None`, or
          `ancillas_uncomputed=True`), its ancillas are immediately returned to ``self.pool`` for reuse!
        - If `reset_post_selected=True`, emits a `reset` on ancillas and recycles them as well.
        """
        sys_w = tuple(system_wires) if system_wires is not None else tuple(range(self.num_system_qubits))
        if len(sys_w) != subroutine.ir.num_data_qubits:
            raise ValueError(
                f"Expected {subroutine.ir.num_data_qubits} system wires, got {len(sys_w)}."
            )

        m_anc = subroutine.ir.num_ancilla_qubits
        m_disc = subroutine.ir.num_discard_qubits
        borrowed = self.pool.acquire_clean(m_anc) if m_anc > 0 else ()
        borrowed_disc = self.pool.acquire_clean(m_disc) if m_disc > 0 else ()

        wire_map: dict[int, int] = {}
        for local_i, target_w in zip(subroutine.ir.data_qubits, sys_w):
            wire_map[local_i] = target_w
        for local_a, pool_w in zip(subroutine.ir.ancilla_contract.ancilla_qubits, borrowed):
            wire_map[local_a] = pool_w
        for local_d, pool_d in zip(subroutine.ir.ancilla_contract.discard_qubits, borrowed_disc):
            wire_map[local_d] = pool_d

        self._global_phase = self._global_phase + float(subroutine.ir.global_phase)
        for inst in subroutine.ir.instructions:
            mapped_qs = tuple(wire_map[q] for q in inst.qubits)
            self._instructions.append(QuantumInstruction(inst.name, mapped_qs, inst.params, inst.clbits))

        is_clean = (
            ancillas_uncomputed
            if ancillas_uncomputed is not None
            else (subroutine.ancilla_contract.post_select_state is None)
        )
        if m_anc > 0:
            if is_clean:
                self.pool.release_clean(borrowed)
            elif reset_post_selected:
                for w in borrowed:
                    self._instructions.append(QuantumInstruction("reset", (w,)))
                self.pool.release_clean(borrowed)
            else:
                self._persistent_ancillas.extend(borrowed)
                self._post_select_bits.append(subroutine.ancilla_contract.post_select_state or ("0" * m_anc))
                self._subnorm *= subroutine.ancilla_contract.subnormalization
        if m_disc > 0:
            if reset_post_selected:
                for w in borrowed_disc:
                    self._instructions.append(QuantumInstruction("reset", (w,)))
                self.pool.release_clean(borrowed_disc)
            else:
                self._persistent_discards.extend(borrowed_disc)

    def build_subroutine(self) -> CompiledSubroutine:
        contract = AncillaContract(
            ancilla_qubits=tuple(self._persistent_ancillas),
            post_select_state="".join(self._post_select_bits) if self._persistent_ancillas else None,
            subnormalization=self._subnorm,
            discard_qubits=tuple(self._persistent_discards),
        )
        ir = QuantumIRCircuit(
            num_qubits=self.pool.total_allocated_qubits,
            instructions=list(self._instructions),
            global_phase=self._global_phase,
            data_qubits=tuple(range(self.num_system_qubits)),
            ancilla_contract=contract,
            name=self.name,
            metadata={"peak_ancillas": self.pool.peak_ancillas},
        )
        return CompiledSubroutine(
            name=self.name,
            algorithm_slug="composite_pipeline",
            source_language="qiskit",
            ir=ir,
            diagnostics={"peak_ancillas": self.pool.peak_ancillas, "total_qubits": ir.num_qubits},
        )
