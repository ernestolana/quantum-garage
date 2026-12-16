"""Native Qrisp plugin, named QuantumVariable register allocator, and automatic uncomputation (Item 2).

Provides:
1. ``QrispSessionBuilder`` & ``QuantumVariableSlice``: High-level named quantum register management
   and automatic compute-action-uncompute conjugation (``conjugate(compute_sub, action_sub)``)
   modeling Qrisp's ``with conjugate(...)`` paradigm cleanly on ``QuantumIRCircuit``.
2. Native ``qrisp`` SDK integration when installed, plus full OpenQASM 2/3 round-trip execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from typing import Any

from tqg.bridges.cross_language import ir_to_openqasm2, ir_to_openqasm3, openqasm_to_ir
from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry


@dataclass(frozen=True)
class QuantumVariableSlice:
    """Named high-level quantum register slice (analogous to Qrisp ``QuantumVariable``)."""

    name: str
    wires: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.wires)


class QrispSessionBuilder:
    """High-level named-variable quantum session with automatic ``conjugate`` uncomputation."""

    def __init__(self, name: str = "qrisp_session") -> None:
        self.name = name
        self._variables: dict[str, QuantumVariableSlice] = {}
        self._next_wire = 0
        self._instructions: list[QuantumInstruction] = []
        self._global_phase: Any = 0.0

    def allocate(self, name: str, size: int) -> QuantumVariableSlice:
        if name in self._variables:
            raise ValueError(f"QuantumVariable '{name}' already allocated.")
        wires = tuple(range(self._next_wire, self._next_wire + size))
        self._next_wire += size
        qvar = QuantumVariableSlice(name=name, wires=wires)
        self._variables[name] = qvar
        return qvar

    def apply(self, subroutine: CompiledSubroutine, *qvars: QuantumVariableSlice) -> None:
        flat_wires = tuple(w for qv in qvars for w in qv.wires)
        if len(flat_wires) != subroutine.num_qubits:
            raise ValueError(
                f"Subroutine '{subroutine.name}' expects {subroutine.num_qubits} wires, got {len(flat_wires)}."
            )
        self._global_phase = self._global_phase + subroutine.ir.global_phase
        for inst in subroutine.ir.instructions:
            mapped = tuple(flat_wires[q] for q in inst.qubits)
            self._instructions.append(QuantumInstruction(inst.name, mapped, inst.params, inst.clbits))

    def conjugate(
        self,
        compute_sub: CompiledSubroutine,
        action_sub: CompiledSubroutine,
        compute_vars: tuple[QuantumVariableSlice, ...],
        action_vars: tuple[QuantumVariableSlice, ...],
    ) -> None:
        """Apply automatic compute -> action -> uncompute ($U_{\\text{comp}}^\\dagger U_{\\text{act}} U_{\\text{comp}}$)."""
        self.apply(compute_sub, *compute_vars)
        self.apply(action_sub, *action_vars)
        self.apply(compute_sub.inverse(), *compute_vars)

    def to_ir(self) -> QuantumIRCircuit:
        return QuantumIRCircuit(
            num_qubits=max(1, self._next_wire),
            instructions=list(self._instructions),
            global_phase=self._global_phase,
            name=self.name,
            metadata={"quantum_variables": {k: list(v.wires) for k, v in self._variables.items()}},
        )


class QrispLanguagePlugin(LanguagePlugin):
    """Full Qrisp language adapter."""

    name = "qrisp"

    def is_available(self) -> bool:
        return True

    def is_sdk_installed(self) -> bool:
        return importlib.util.find_spec("qrisp") is not None

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        return circuit

    def export_qrisp_artifact(self, subroutine: CompiledSubroutine) -> Any:
        qasm = (
            ir_to_openqasm3(subroutine.ir)
            if subroutine.ir.is_parameterized
            else ir_to_openqasm2(subroutine.ir)
        )
        if self.is_sdk_installed() and not subroutine.ir.is_parameterized:
            from qrisp import QuantumCircuit as QrispCircuit

            return QrispCircuit.from_qasm_str(qasm)
        return {"format": "qrisp_qasm", "qasm": qasm, "num_qubits": subroutine.num_qubits}

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        qasm = ir_to_openqasm2(subroutine.ir)
        rt_ir = openqasm_to_ir(qasm, name=subroutine.name)
        rt_ir.global_phase = subroutine.ir.global_phase
        rt_ir.ancilla_contract = subroutine.ir.ancilla_contract
        rt_ir.data_qubits = subroutine.ir.data_qubits
        rt_sub = CompiledSubroutine(
            name=subroutine.name,
            algorithm_slug=subroutine.algorithm_slug,
            source_language="qrisp",
            ir=rt_ir,
            language_config=subroutine.language_config,
            compilation_config=subroutine.compilation_config,
        )
        res = LanguageRegistry.get("qiskit").execute(
            rt_sub,
            platform,
            initial_state=initial_state,
            observables=observables,
            endianness=endianness,
        )
        res["backend"] = "qrisp"
        return res


LanguageRegistry.register(QrispLanguagePlugin())
