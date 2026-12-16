"""Native PennyLane plugin, bidirectional tape codecs, and differentiable gradient engine (Item 1).

Provides:
1. Bidirectional ``QuantumIRCircuit <-> PennyLane`` conversion (producing live ``pennylane``
   operations/QNodes when ``pennylane`` is installed, and a lightweight differentiable tape
   representation in all environments).
2. Exact analytic **Parameter-Shift Rule** and **Finite-Difference / Statevector** gradient
   computation ``compute_observable_gradients`` on symbolic ``CompiledSubroutine`` templates.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.ir import AncillaContract, ParamValue, QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry
from tqg.languages.cirq_plugin import post_select_statevector, reduce_statevector_with_contract


@dataclass(frozen=True)
class PennyLaneOpSpec:
    """SDK-portable descriptor of a PennyLane quantum operation."""

    op_name: str
    wires: tuple[int, ...]
    params: tuple[ParamValue, ...] = ()


_IR_TO_PML_GATE: dict[str, str] = {
    "h": "Hadamard",
    "x": "PauliX",
    "y": "PauliY",
    "z": "PauliZ",
    "s": "S",
    "t": "T",
    "sx": "SX",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "p": "PhaseShift",
    "u": "U3",
    "cx": "CNOT",
    "cz": "CZ",
    "swap": "SWAP",
    "cp": "ControlledPhaseShift",
    "crx": "CRX",
    "cry": "CRY",
    "crz": "CRZ",
    "ccx": "Toffoli",
    "cswap": "CSWAP",
}

_PML_TO_IR_GATE: dict[str, str] = {v.lower(): k for k, v in _IR_TO_PML_GATE.items()}
_PML_TO_IR_GATE.update({"x": "x", "y": "y", "z": "z", "i": "id", "identity": "id"})


def ir_to_pennylane_specs(ir: QuantumIRCircuit) -> list[PennyLaneOpSpec]:
    """Convert ``QuantumIRCircuit`` into an ordered list of ``PennyLaneOpSpec`` instructions."""
    specs: list[PennyLaneOpSpec] = []
    for inst in ir.instructions:
        n = inst.name
        if n == "sdg":
            specs.append(PennyLaneOpSpec("PhaseShift", inst.qubits, (-0.5 * math.pi,)))
        elif n == "tdg":
            specs.append(PennyLaneOpSpec("PhaseShift", inst.qubits, (-0.25 * math.pi,)))
        elif n in _IR_TO_PML_GATE:
            specs.append(PennyLaneOpSpec(_IR_TO_PML_GATE[n], inst.qubits, inst.params))
        elif n in ("measure", "reset"):
            continue
        else:
            raise ValueError(f"Unsupported IR gate '{n}' for PennyLane conversion.")
    return specs


def pennylane_to_ir(
    ops_or_qscript: Sequence[Any],
    *,
    num_qubits: int | None = None,
    global_phase: ParamValue = 0.0,
    name: str = "pennylane_subroutine",
    ancilla_contract: AncillaContract | None = None,
) -> QuantumIRCircuit:
    """Convert PennyLane ``Operation`` objects or ``PennyLaneOpSpec`` items into ``QuantumIRCircuit``."""
    ops = getattr(ops_or_qscript, "operations", ops_or_qscript)
    instructions: list[QuantumInstruction] = []
    max_wire = 0

    for op in ops:
        if isinstance(op, PennyLaneOpSpec):
            op_name = op.op_name
            wires = tuple(int(w) for w in op.wires)
            raw_params = op.params
        else:
            op_name = str(getattr(op, "name", type(op).__name__))
            wires = tuple(int(w) for w in op.wires)
            raw_params = tuple(op.parameters)

        if wires:
            max_wire = max(max_wire, max(wires))
        low = op_name.lower()
        if low == "globalphase":
            # PennyLane GlobalPhase(phi) applies exp(-i * phi)
            p0 = raw_params[0]
            val = float(p0) if isinstance(p0, (int, float, np.number)) else sp.sympify(p0)
            global_phase = global_phase - val
            continue
        if low in ("id", "identity"):
            continue
        if low not in _PML_TO_IR_GATE:
            raise ValueError(f"Unsupported PennyLane operation '{op_name}' in pennylane_to_ir.")
        ir_name = _PML_TO_IR_GATE[low]
        parsed_params: list[ParamValue] = []
        for p in raw_params:
            if isinstance(p, (int, float, np.number)):
                parsed_params.append(float(p))
            else:
                ex = sp.sympify(p)
                parsed_params.append(float(ex.evalf()) if not ex.free_symbols else ex)
        instructions.append(QuantumInstruction(ir_name, wires, tuple(parsed_params)))

    n_q = num_qubits if num_qubits is not None else (max_wire + 1)
    return QuantumIRCircuit(
        num_qubits=max(1, n_q),
        instructions=instructions,
        global_phase=global_phase,
        name=name,
        ancilla_contract=ancilla_contract or AncillaContract(),
    )


def compute_observable_gradients(
    subroutine: CompiledSubroutine,
    bindings: dict[str, float],
    observable: Any,
    *,
    initial_state: Any = None,
    method: str = "parameter_shift",
    shift_eps: float = 1e-7,
) -> dict[str, float]:
    """Compute exact differentiable gradients $\\partial \\langle \\psi(\\vec{\\theta}) | O | \\psi(\\vec{\\theta}) \\rangle / \\partial \\theta_k$.

    When ``method='parameter_shift'``, applies the exact gate-by-gate chain-rule Parameter-Shift Rule
    on single-parameter Pauli/phase rotations ($\\pm \\pi / 2$ shift per elementary rotation occurrence,
    summed with exact symbolic Jacobian $\\partial \\alpha_m / \\partial \\theta_k$!).
    """
    from tqg.execution.runner import ExecutionEngine
    from tqg.config import TQGConfig

    pham = PauliHamiltonian.from_any(observable)
    engine = ExecutionEngine()

    def _eval_ir(ir_concrete: QuantumIRCircuit) -> float:
        sub_c = CompiledSubroutine(
            name=subroutine.name,
            algorithm_slug=subroutine.algorithm_slug,
            source_language=subroutine.source_language,
            ir=ir_concrete,
            language_config=subroutine.language_config,
            compilation_config=subroutine.compilation_config,
        )
        cfg = TQGConfig(
            language=subroutine.language_config,
            parameters={"initial_state": initial_state, "observables": [pham]},
        )
        res = engine.execute(sub_c, cfg)
        assert res.expectation_values is not None
        return float(res.expectation_values[0])

    grads: dict[str, float] = {}
    free_syms = {name: sp.Symbol(name, real=True) for name in subroutine.free_parameters}

    if method == "finite_diff":
        for pname in subroutine.free_parameters:
            b_plus = {**bindings, pname: bindings[pname] + shift_eps}
            b_minus = {**bindings, pname: bindings[pname] - shift_eps}
            val_p = _eval_ir(subroutine.ir.bind_parameters(b_plus))
            val_m = _eval_ir(subroutine.ir.bind_parameters(b_minus))
            grads[pname] = (val_p - val_m) / (2.0 * shift_eps)
        return grads

    # Exact Chain-Rule Parameter-Shift across all elementary gates in QuantumIRCircuit!
    base_bound_insts = [inst.bind_parameters(bindings) for inst in subroutine.ir.instructions]
    base_gp = float(sp.sympify(subroutine.ir.global_phase).subs(bindings).evalf()) if isinstance(subroutine.ir.global_phase, sp.Basic) else float(subroutine.ir.global_phase)

    # Controlled rotations have 4 eigenvalues (0, +-1/2), using 4-term parameter-shift rule:
    # df/dx = c1 [f(x + s1) - f(x - s1)] - c2 [f(x + s2) - f(x - s2)]
    four_term_gates = {"cp", "crx", "cry", "crz"}
    s1 = 0.5 * math.pi
    s2 = 1.5 * math.pi
    c1 = (math.sqrt(2.0) + 1.0) / (4.0 * math.sqrt(2.0))
    c2 = (math.sqrt(2.0) - 1.0) / (4.0 * math.sqrt(2.0))

    for pname in subroutine.free_parameters:
        total_grad = 0.0
        for idx, orig_inst in enumerate(subroutine.ir.instructions):
            if pname not in orig_inst.free_parameters:
                continue
            for p_idx, p_expr in enumerate(orig_inst.params):
                if not isinstance(p_expr, sp.Basic):
                    continue
                matching_syms = [s for s in p_expr.free_symbols if s.name == pname]
                if not matching_syms:
                    continue
                sym = matching_syms[0]
                deriv_expr = sp.diff(p_expr, sym)
                subs_map = {s: float(bindings[s.name]) for s in deriv_expr.free_symbols if s.name in bindings}
                d_alpha = float(deriv_expr.subs(subs_map).evalf())
                if abs(d_alpha) < 1e-16:
                    continue

                def _shifted_eval(delta: float) -> float:
                    mut_insts = list(base_bound_insts)
                    cur_params = list(mut_insts[idx].params)
                    cur_params[p_idx] = float(cur_params[p_idx]) + delta
                    mut_insts[idx] = QuantumInstruction(
                        orig_inst.name, orig_inst.qubits, tuple(cur_params), orig_inst.clbits
                    )
                    ir_shift = QuantumIRCircuit(
                        num_qubits=subroutine.num_qubits,
                        instructions=mut_insts,
                        global_phase=base_gp,
                        data_qubits=subroutine.ir.data_qubits,
                        ancilla_contract=subroutine.ir.ancilla_contract,
                    )
                    return _eval_ir(ir_shift)

                if orig_inst.name in four_term_gates:
                    # Note: cp(lam) = exp(i lam |11><11|) has generator eigenvalues {0, 1} => 2-term shift!
                    if orig_inst.name == "cp":
                        g_local = 0.5 * (_shifted_eval(0.5 * math.pi) - _shifted_eval(-0.5 * math.pi))
                    else:
                        g_local = c1 * (_shifted_eval(s1) - _shifted_eval(-s1)) - c2 * (
                            _shifted_eval(s2) - _shifted_eval(-s2)
                        )
                else:
                    # Standard 2-eigenvalue generator (rx, ry, rz, p, u): exact pi/2 parameter shift!
                    g_local = 0.5 * (_shifted_eval(0.5 * math.pi) - _shifted_eval(-0.5 * math.pi))

                total_grad += d_alpha * g_local
        grads[pname] = float(total_grad)
    return grads


class PennyLaneLanguagePlugin(LanguagePlugin):
    """Full PennyLane language adapter (uses live ``pennylane`` if installed, or TQG tape simulator)."""

    name = "pennylane"

    def is_available(self) -> bool:
        return True

    def is_sdk_installed(self) -> bool:
        return importlib.util.find_spec("pennylane") is not None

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
        if self.is_sdk_installed() and not platform.noise.enabled and platform.mode == "statevector":
            import pennylane as qml

            specs = ir_to_pennylane_specs(subroutine.ir)
            dev = qml.device("default.qubit", wires=subroutine.num_qubits)
            n_data = subroutine.ir.num_data_qubits

            @qml.qnode(dev)
            def qnode() -> Any:
                if isinstance(initial_state, str):
                    for i, b in enumerate(initial_state):
                        if b == "1":
                            qml.PauliX(wires=subroutine.ir.data_qubits[i])
                for sp_op in specs:
                    gate_cls = getattr(qml, sp_op.op_name)
                    gate_cls(*[float(p) for p in sp_op.params], wires=list(sp_op.wires))
                return qml.state()

            sv_big = np.asarray(qnode(), dtype=complex) * np.exp(1.0j * float(subroutine.ir.global_phase))
            sys_sv, sys_rho, succ = reduce_statevector_with_contract(
                sv_big,
                subroutine.num_qubits,
                subroutine.ir.data_qubits,
                subroutine.ir.ancilla_contract.ancilla_qubits,
                subroutine.ir.ancilla_contract.post_select_state,
                subroutine.ir.ancilla_contract.subnormalization,
                subroutine.ir.ancilla_contract.discard_qubits,
            )
            out: dict[str, Any] = {
                "backend": "pennylane",
                "mode": platform.mode,
                "post_selection_probability": succ,
            }
            if sys_rho is not None:
                out["density_matrix"] = sys_rho if endianness == "big" else permute_endianness(sys_rho, n_data)
                if observables:
                    out["expectation_values"] = [
                        float(np.real(np.trace(sys_rho @ PauliHamiltonian.from_any(o, endianness=endianness).to_matrix("big"))))
                        for o in observables
                    ]
                return out
            assert sys_sv is not None
            out["statevector"] = sys_sv if endianness == "big" else permute_endianness(sys_sv, n_data)
            if observables:
                psi = sys_sv / max(np.linalg.norm(sys_sv), 1e-15)
                out["expectation_values"] = [
                    float(np.real(np.vdot(psi, PauliHamiltonian.from_any(o, endianness=endianness).to_matrix("big") @ psi)))
                    for o in observables
                ]
            return out

        # Delegate execution via TQG's built-in Qiskit statevector/density-matrix simulator while validating PennyLane tape specs
        specs = ir_to_pennylane_specs(subroutine.ir)
        roundtrip_ir = pennylane_to_ir(
            specs,
            num_qubits=subroutine.num_qubits,
            global_phase=subroutine.ir.global_phase,
            name=subroutine.name,
            ancilla_contract=subroutine.ir.ancilla_contract,
        )
        rt_sub = CompiledSubroutine(
            name=subroutine.name,
            algorithm_slug=subroutine.algorithm_slug,
            source_language="pennylane",
            ir=roundtrip_ir,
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
        res["backend"] = "pennylane"
        res["pennylane_ops_count"] = len(specs)
        return res


LanguageRegistry.register(PennyLaneLanguagePlugin())
