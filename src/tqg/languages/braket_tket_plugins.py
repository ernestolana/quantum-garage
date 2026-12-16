"""Amazon Braket and Quantinuum TKET language plugins and bidirectional IR codecs (Item 3)."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

from tqg.bridges.cross_language import ir_to_openqasm3, openqasm3_to_ir
from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.ir import ParamValue, QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry


def ir_to_braket_qasm3(ir: QuantumIRCircuit) -> str:
    """Export ``QuantumIRCircuit`` to Amazon Braket OpenQASM 3.0 program text."""
    return ir_to_openqasm3(ir)


def braket_to_ir(program_or_qasm: Any, *, name: str = "braket_subroutine") -> QuantumIRCircuit:
    """Convert an Amazon Braket ``Circuit`` or Braket OpenQASM 3.0 string into ``QuantumIRCircuit``."""
    if isinstance(program_or_qasm, str):
        return openqasm3_to_ir(program_or_qasm, name=name)
    if hasattr(program_or_qasm, "to_ir"):
        qasm_obj = program_or_qasm.to_ir("OPENQASM")
        return openqasm3_to_ir(qasm_obj.source, name=name)
    raise TypeError(f"Unsupported Braket program type {type(program_or_qasm)}.")


def ir_to_tket_dict(ir: QuantumIRCircuit) -> dict[str, Any]:
    """Export ``QuantumIRCircuit`` into a structured Quantinuum TKET-compatible JSON circuit schema
    (expressing angles in half-turns $\\theta / \\pi$ per TKET convention).
    """
    commands: list[dict[str, Any]] = []
    for inst in ir.instructions:
        half_turns = [p / math.pi for p in inst.params]
        commands.append(
            {
                "op": inst.name.upper(),
                "qubits": list(inst.qubits),
                "params_half_turns": [float(v) if isinstance(v, (int, float)) else str(v) for v in half_turns],
                "clbits": list(inst.clbits),
            }
        )
    gp_ht = ir.global_phase / math.pi
    return {
        "schema": "tqg.tket.v1",
        "name": ir.name,
        "num_qubits": ir.num_qubits,
        "num_clbits": ir.num_clbits,
        "phase_half_turns": float(gp_ht) if isinstance(gp_ht, (int, float)) else str(gp_ht),
        "commands": commands,
    }


def tket_dict_to_ir(data: dict[str, Any]) -> QuantumIRCircuit:
    """Import a Quantinuum TKET JSON circuit dictionary (angles in half-turns) into ``QuantumIRCircuit``."""
    import sympy as sp

    def _from_ht(val: Any) -> ParamValue:
        if isinstance(val, (int, float)):
            return float(val) * math.pi
        ex = sp.sympify(str(val)) * math.pi
        return float(ex.evalf()) if not ex.free_symbols else ex

    instructions: list[QuantumInstruction] = []
    for cmd in data.get("commands", []):
        op_l = str(cmd["op"]).lower()
        qs = tuple(int(q) for q in cmd["qubits"])
        cs = tuple(int(c) for c in cmd.get("clbits", ()))
        ps = tuple(_from_ht(v) for v in cmd.get("params_half_turns", ()))
        instructions.append(QuantumInstruction(op_l, qs, ps, cs))

    gp = _from_ht(data.get("phase_half_turns", 0.0))
    return QuantumIRCircuit(
        num_qubits=int(data["num_qubits"]),
        instructions=instructions,
        global_phase=gp,
        num_clbits=int(data.get("num_clbits", 0)),
        name=str(data.get("name", "tket_subroutine")),
    )


class BraketLanguagePlugin(LanguagePlugin):
    """Amazon Braket SDK adapter."""

    name = "braket"

    def is_available(self) -> bool:
        return True

    def is_sdk_installed(self) -> bool:
        return importlib.util.find_spec("braket") is not None

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        return circuit

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        qasm3 = ir_to_braket_qasm3(subroutine.ir)
        rt_ir = braket_to_ir(qasm3, name=subroutine.name)
        rt_ir.ancilla_contract = subroutine.ir.ancilla_contract
        rt_ir.data_qubits = subroutine.ir.data_qubits
        rt_sub = CompiledSubroutine(
            name=subroutine.name,
            algorithm_slug=subroutine.algorithm_slug,
            source_language="braket",
            ir=rt_ir,
            language_config=subroutine.language_config,
            compilation_config=subroutine.compilation_config,
        )
        res = LanguageRegistry.get("qiskit").execute(
            rt_sub, platform, initial_state=initial_state, observables=observables, endianness=endianness
        )
        res["backend"] = "braket"
        return res


class TKETLanguagePlugin(LanguagePlugin):
    """Quantinuum TKET adapter."""

    name = "tket"

    def is_available(self) -> bool:
        return True

    def is_sdk_installed(self) -> bool:
        return importlib.util.find_spec("pytket") is not None

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        return circuit

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        tk_dict = ir_to_tket_dict(subroutine.ir)
        rt_ir = tket_dict_to_ir(tk_dict)
        rt_ir.ancilla_contract = subroutine.ir.ancilla_contract
        rt_ir.data_qubits = subroutine.ir.data_qubits
        rt_sub = CompiledSubroutine(
            name=subroutine.name,
            algorithm_slug=subroutine.algorithm_slug,
            source_language="tket",
            ir=rt_ir,
            language_config=subroutine.language_config,
            compilation_config=subroutine.compilation_config,
        )
        res = LanguageRegistry.get("qiskit").execute(
            rt_sub, platform, initial_state=initial_state, observables=observables, endianness=endianness
        )
        res["backend"] = "tket"
        return res


LanguageRegistry.register(BraketLanguagePlugin())
LanguageRegistry.register(TKETLanguagePlugin())
