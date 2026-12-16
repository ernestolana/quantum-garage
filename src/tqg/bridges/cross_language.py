"""Bidirectional cross-language subroutine bridge for The Quantum Garage
(Qiskit <-> QuantumIR <-> Cirq / OpenQASM 2 & 3 / Unitary).

Supports both concrete floating-point angles and symbolic ``sympy`` parameter expressions,
while preserving global phase and ancilla post-selection contracts.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence
import numpy as np
import sympy as sp

from tqg.core.ir import AncillaContract, ParamValue, QuantumIRCircuit, QuantumInstruction
from tqg.core.operators import permute_endianness

if TYPE_CHECKING:
    from tqg.core.subroutine import CompiledSubroutine

CANONICAL_BASIS_GATES: list[str] = [
    "u",
    "p",
    "rx",
    "ry",
    "rz",
    "h",
    "x",
    "y",
    "z",
    "s",
    "sdg",
    "t",
    "tdg",
    "sx",
    "cx",
    "cz",
    "swap",
    "cp",
    "crx",
    "cry",
    "crz",
    "ccx",
    "cswap",
]


def _qiskit_param_to_ir(p: Any) -> ParamValue:
    if isinstance(p, (int, float, np.number)):
        return float(p)
    if isinstance(p, sp.Basic):
        return float(p) if not p.free_symbols else p
    # Qiskit Parameter / ParameterExpression exposes .sympify()
    if hasattr(p, "sympify"):
        expr = sp.sympify(p.sympify())
        return float(expr) if not expr.free_symbols else expr
    return float(p)


def _ir_param_to_qiskit(p: ParamValue, param_table: dict[str, Any]) -> Any:
    if isinstance(p, (int, float, np.number)):
        return float(p)
    if not p.free_symbols:
        return float(p.evalf())
    from qiskit.circuit import Parameter

    # Build algebraic Qiskit ParameterExpression from SymPy expression
    sym_subs: dict[sp.Symbol, Any] = {}
    for sym in p.free_symbols:
        if sym.name not in param_table:
            param_table[sym.name] = Parameter(sym.name)
        sym_subs[sym] = param_table[sym.name]

    def _build_qexpr(expr: sp.Basic) -> Any:
        if isinstance(expr, sp.Symbol):
            return sym_subs[expr]
        if expr.is_Number or not expr.free_symbols:
            return float(expr.evalf())
        if isinstance(expr, sp.Add):
            acc = _build_qexpr(expr.args[0])
            for a in expr.args[1:]:
                acc = acc + _build_qexpr(a)
            return acc
        if isinstance(expr, sp.Mul):
            acc = _build_qexpr(expr.args[0])
            for a in expr.args[1:]:
                acc = acc * _build_qexpr(a)
            return acc
        if isinstance(expr, sp.Pow):
            base_q = _build_qexpr(expr.args[0])
            exp_arg = expr.args[1]
            if exp_arg == -1:
                return 1.0 / base_q
            if exp_arg.is_Integer and int(exp_arg) > 0:
                acc = base_q
                for _ in range(int(exp_arg) - 1):
                    acc = acc * base_q
                return acc
            if exp_arg.is_Integer and int(exp_arg) < 0:
                acc = base_q
                for _ in range(abs(int(exp_arg)) - 1):
                    acc = acc * base_q
                return 1.0 / acc
        func_map = {
            sp.sin: "sin",
            sp.cos: "cos",
            sp.tan: "tan",
            sp.asin: "arcsin",
            sp.acos: "arccos",
            sp.atan: "arctan",
            sp.exp: "exp",
        }
        if type(expr) in func_map and len(expr.args) == 1:
            inner = _build_qexpr(expr.args[0])
            method_name = func_map[type(expr)]
            if hasattr(inner, method_name):
                return getattr(inner, method_name)()
        raise ValueError(
            f"Unsupported symbolic expression '{expr}' for Qiskit ParameterExpression; "
            "bind parameters via subroutine.bind_parameters(...) before exporting."
        )

    return _build_qexpr(p)


def _lower_to_canonical_basis(circuit: Any, optimization_level: int = 0) -> Any:
    """Lower arbitrary Qiskit instructions into ``CANONICAL_BASIS_GATES`` while preserving
    exact $2^n \\times 2^n$ subroutine unitarity on all input states.
    """
    from qiskit import QuantumCircuit, transpile

    passthrough = set(CANONICAL_BASIS_GATES) | {"id", "barrier", "measure", "reset"}
    if all(inst.operation.name.lower() in passthrough for inst in circuit.data):
        return circuit

    q_index = {q: idx for idx, q in enumerate(circuit.qubits)}
    c_index = {c: idx for idx, c in enumerate(circuit.clbits)}
    flat = (
        QuantumCircuit(circuit.num_qubits, circuit.num_clbits, name=circuit.name)
        if circuit.num_clbits > 0
        else QuantumCircuit(circuit.num_qubits, name=circuit.name)
    )
    flat.global_phase = circuit.global_phase

    for inst in circuit.data:
        op = inst.operation
        op_name = op.name.lower()
        qs = [q_index[q] for q in inst.qubits]
        cs = [c_index[c] for c in inst.clbits]
        if op_name in passthrough:
            flat.append(op, qs, cs)
            continue
        has_params = any(
            not isinstance(p, (int, float, np.number, np.ndarray)) for p in getattr(op, "params", ())
        )
        local_qc = QuantumCircuit(len(qs))
        local_qc.append(op, list(range(len(qs))))
        lowered_op = transpile(
            local_qc.decompose() if has_params else local_qc,
            basis_gates=CANONICAL_BASIS_GATES,
            optimization_level=0 if has_params else optimization_level,
        )
        flat.compose(lowered_op, qubits=qs, inplace=True)

    return flat


def qiskit_to_ir(
    circuit: Any,
    *,
    name: str | None = None,
    data_qubits: tuple[int, ...] | None = None,
    ancilla_contract: AncillaContract | None = None,
    optimization_level: int = 0,
    metadata: dict[str, Any] | None = None,
) -> QuantumIRCircuit:
    """Lower an arbitrary Qiskit ``QuantumCircuit`` (concrete or parameterized) into ``QuantumIRCircuit``."""
    lowered = _lower_to_canonical_basis(circuit, optimization_level=optimization_level)

    q_index = {q: idx for idx, q in enumerate(lowered.qubits)}
    c_index = {c: idx for idx, c in enumerate(lowered.clbits)}

    instructions: list[QuantumInstruction] = []
    for inst in lowered.data:
        op = inst.operation
        op_name = op.name.lower()
        if op_name in ("id", "barrier"):
            continue
        qs = tuple(q_index[q] for q in inst.qubits)
        cs = tuple(c_index[c] for c in inst.clbits)
        params = tuple(_qiskit_param_to_ir(p) for p in op.params)
        instructions.append(QuantumInstruction(name=op_name, qubits=qs, params=params, clbits=cs))

    return QuantumIRCircuit(
        num_qubits=lowered.num_qubits,
        instructions=instructions,
        global_phase=_qiskit_param_to_ir(lowered.global_phase),
        num_clbits=lowered.num_clbits,
        data_qubits=data_qubits or (),
        ancilla_contract=ancilla_contract or AncillaContract(),
        name=name or circuit.name or "tqg_subroutine",
        metadata=metadata or {},
    )


def cirq_to_ir(
    circuit: Any,
    *,
    qubits: Sequence[Any] | None = None,
    name: str = "cirq_subroutine",
    data_qubits: tuple[int, ...] | None = None,
    ancilla_contract: AncillaContract | None = None,
    metadata: dict[str, Any] | None = None,
) -> QuantumIRCircuit:
    """Convert an arbitrary Cirq ``Circuit`` (concrete or symbolic) into a phase-exact ``QuantumIRCircuit``."""
    import cirq

    qs = list(qubits) if qubits is not None else sorted(circuit.all_qubits())
    if not qs:
        qs = [cirq.LineQubit(0)]
    q_map = {q: idx for idx, q in enumerate(qs)}
    n_qubits = len(qs)

    instructions: list[QuantumInstruction] = []
    global_phase: ParamValue = 0.0

    def _to_ir_val(val: Any) -> ParamValue:
        if isinstance(val, (int, float, np.number)):
            return float(val)
        expr = sp.sympify(val)
        return float(expr.evalf()) if not expr.free_symbols else expr

    def _visit_op(op: Any) -> None:
        nonlocal global_phase
        gate = op.gate
        if gate is None or isinstance(gate, cirq.IdentityGate):
            return
        wires = tuple(q_map[q] for q in op.qubits)

        if isinstance(gate, cirq.GlobalPhaseGate):
            coeff = gate.coefficient
            if isinstance(coeff, (int, float, complex, np.number)):
                global_phase = global_phase + float(np.angle(complex(coeff)))
            return
        if isinstance(gate, cirq.HPowGate) and gate.exponent == 1 and gate.global_shift == 0:
            instructions.append(QuantumInstruction("h", wires))
            return
        if isinstance(gate, cirq.XPowGate):
            exp_v = _to_ir_val(gate.exponent)
            if exp_v == 1.0 and gate.global_shift == 0:
                instructions.append(QuantumInstruction("x", wires))
            elif exp_v == 0.5 and gate.global_shift == 0:
                instructions.append(QuantumInstruction("sx", wires))
            else:
                angle = math.pi * exp_v
                instructions.append(QuantumInstruction("rx", wires, (angle,)))
                shift_ph = math.pi * exp_v * (float(gate.global_shift) + 0.5)
                global_phase = global_phase + shift_ph
            return
        if isinstance(gate, cirq.YPowGate):
            exp_v = _to_ir_val(gate.exponent)
            if exp_v == 1.0 and gate.global_shift == 0:
                instructions.append(QuantumInstruction("y", wires))
            else:
                angle = math.pi * exp_v
                instructions.append(QuantumInstruction("ry", wires, (angle,)))
                shift_ph = math.pi * exp_v * (float(gate.global_shift) + 0.5)
                global_phase = global_phase + shift_ph
            return
        if isinstance(gate, cirq.ZPowGate):
            exp_v = _to_ir_val(gate.exponent)
            if exp_v == 1.0 and gate.global_shift == 0:
                instructions.append(QuantumInstruction("z", wires))
            elif gate.global_shift == 0:
                instructions.append(QuantumInstruction("p", wires, (math.pi * exp_v,)))
            else:
                angle = math.pi * exp_v
                instructions.append(QuantumInstruction("rz", wires, (angle,)))
                shift_ph = math.pi * exp_v * (float(gate.global_shift) + 0.5)
                global_phase = global_phase + shift_ph
            return
        if isinstance(gate, cirq.CXPowGate) and gate.exponent == 1 and gate.global_shift == 0:
            instructions.append(QuantumInstruction("cx", wires))
            return
        if isinstance(gate, cirq.CZPowGate) and gate.global_shift == 0:
            exp_v = _to_ir_val(gate.exponent)
            if exp_v == 1.0:
                instructions.append(QuantumInstruction("cz", wires))
            else:
                instructions.append(QuantumInstruction("cp", wires, (math.pi * exp_v,)))
            return
        if isinstance(gate, cirq.SwapPowGate) and gate.exponent == 1 and gate.global_shift == 0:
            instructions.append(QuantumInstruction("swap", wires))
            return
        if isinstance(gate, cirq.CCXPowGate) and gate.exponent == 1 and gate.global_shift == 0:
            instructions.append(QuantumInstruction("ccx", wires))
            return
        if isinstance(gate, cirq.CSwapGate):
            instructions.append(QuantumInstruction("cswap", wires))
            return
        if isinstance(gate, cirq.MeasurementGate):
            instructions.append(QuantumInstruction("measure", (wires[0],), (), (0,)))
            return
        if isinstance(gate, cirq.ResetChannel):
            instructions.append(QuantumInstruction("reset", wires))
            return

        # Recursively decompose composite Cirq operations (PauliSumExponential, PhasedXZ, ControlledGate, MatrixGate)
        decomposed = cirq.decompose_once(op, default=None)
        if decomposed is not None:
            for sub_op in decomposed:
                _visit_op(sub_op)
            return

        # Fallback for opaque non-decomposable numeric gates via Qiskit UnitaryGate lowering
        if cirq.has_unitary(op):
            from qiskit import QuantumCircuit
            from qiskit.circuit.library import UnitaryGate

            u_big = cirq.unitary(op)
            u_little = permute_endianness(u_big, len(wires))
            local_qc = QuantumCircuit(len(wires))
            local_qc.append(UnitaryGate(u_little), list(range(len(wires))))
            sub_ir = qiskit_to_ir(local_qc)
            global_phase = global_phase + sub_ir.global_phase
            for sub_inst in sub_ir.instructions:
                remapped = tuple(wires[i] for i in sub_inst.qubits)
                instructions.append(
                    QuantumInstruction(sub_inst.name, remapped, sub_inst.params, sub_inst.clbits)
                )
            return

        raise ValueError(f"Cannot convert Cirq operation {op!r} into QuantumIRCircuit.")

    for op in circuit.all_operations():
        _visit_op(op)

    if isinstance(global_phase, sp.Basic) and not global_phase.free_symbols:
        global_phase = float(global_phase.evalf())

    return QuantumIRCircuit(
        num_qubits=n_qubits,
        instructions=instructions,
        global_phase=global_phase,
        data_qubits=data_qubits or (),
        ancilla_contract=ancilla_contract or AncillaContract(),
        name=name,
        metadata=metadata or {},
    )


def ir_to_qiskit(ir: QuantumIRCircuit) -> Any:
    """Reconstruct an exact Qiskit ``QuantumCircuit`` (concrete or parameterized) from ``QuantumIRCircuit``."""
    from qiskit import QuantumCircuit

    qc = (
        QuantumCircuit(ir.num_qubits, ir.num_clbits, name=ir.name)
        if ir.num_clbits > 0
        else QuantumCircuit(ir.num_qubits, name=ir.name)
    )
    param_table: dict[str, Any] = {}
    qc.global_phase = _ir_param_to_qiskit(ir.global_phase, param_table)

    for inst in ir.instructions:
        n = inst.name
        q = inst.qubits
        p = [_ir_param_to_qiskit(val, param_table) for val in inst.params]
        if n == "u":
            qc.u(p[0], p[1], p[2], q[0])
        elif n == "p":
            qc.p(p[0], q[0])
        elif n == "rx":
            qc.rx(p[0], q[0])
        elif n == "ry":
            qc.ry(p[0], q[0])
        elif n == "rz":
            qc.rz(p[0], q[0])
        elif n == "h":
            qc.h(q[0])
        elif n == "x":
            qc.x(q[0])
        elif n == "y":
            qc.y(q[0])
        elif n == "z":
            qc.z(q[0])
        elif n == "s":
            qc.s(q[0])
        elif n == "sdg":
            qc.sdg(q[0])
        elif n == "t":
            qc.t(q[0])
        elif n == "tdg":
            qc.tdg(q[0])
        elif n == "sx":
            qc.sx(q[0])
        elif n == "cx":
            qc.cx(q[0], q[1])
        elif n == "cz":
            qc.cz(q[0], q[1])
        elif n == "swap":
            qc.swap(q[0], q[1])
        elif n == "cp":
            qc.cp(p[0], q[0], q[1])
        elif n == "crx":
            qc.crx(p[0], q[0], q[1])
        elif n == "cry":
            qc.cry(p[0], q[0], q[1])
        elif n == "crz":
            qc.crz(p[0], q[0], q[1])
        elif n == "ccx":
            qc.ccx(q[0], q[1], q[2])
        elif n == "cswap":
            qc.cswap(q[0], q[1], q[2])
        elif n == "reset":
            qc.reset(q[0])
        elif n == "measure":
            qc.measure(q[0], inst.clbits[0])
        else:
            raise ValueError(f"Unsupported IR instruction '{n}' when building Qiskit circuit.")
    return qc


def ir_to_cirq_ops(ir: QuantumIRCircuit, qubits: Sequence[Any]) -> list[Any]:
    """Emit phase-exact Cirq operations (concrete or symbolic ``sympy``) for ``ir`` mapped onto ``qubits``."""
    import cirq

    if len(qubits) < ir.num_qubits:
        raise ValueError(f"Expected at least {ir.num_qubits} Cirq qubits, got {len(qubits)}.")

    ops: list[Any] = []
    total_phase: ParamValue = ir.global_phase

    for inst in ir.instructions:
        n = inst.name
        q = inst.qubits
        p = inst.params
        if n == "u":
            theta, phi, lam = p[0], p[1], p[2]
            ops.append(cirq.rz(lam).on(qubits[q[0]]))
            ops.append(cirq.ry(theta).on(qubits[q[0]]))
            ops.append(cirq.rz(phi).on(qubits[q[0]]))
            total_phase = total_phase + 0.5 * (phi + lam)
        elif n == "p":
            ops.append(cirq.ZPowGate(exponent=p[0] / math.pi).on(qubits[q[0]]))
        elif n == "rx":
            ops.append(cirq.rx(p[0]).on(qubits[q[0]]))
        elif n == "ry":
            ops.append(cirq.ry(p[0]).on(qubits[q[0]]))
        elif n == "rz":
            ops.append(cirq.rz(p[0]).on(qubits[q[0]]))
        elif n == "h":
            ops.append(cirq.H(qubits[q[0]]))
        elif n == "x":
            ops.append(cirq.X(qubits[q[0]]))
        elif n == "y":
            ops.append(cirq.Y(qubits[q[0]]))
        elif n == "z":
            ops.append(cirq.Z(qubits[q[0]]))
        elif n == "s":
            ops.append(cirq.S(qubits[q[0]]))
        elif n == "sdg":
            ops.append((cirq.S**-1).on(qubits[q[0]]))
        elif n == "t":
            ops.append(cirq.T(qubits[q[0]]))
        elif n == "tdg":
            ops.append((cirq.T**-1).on(qubits[q[0]]))
        elif n == "sx":
            ops.append(cirq.XPowGate(exponent=0.5).on(qubits[q[0]]))
        elif n == "cx":
            ops.append(cirq.CNOT(qubits[q[0]], qubits[q[1]]))
        elif n == "cz":
            ops.append(cirq.CZ(qubits[q[0]], qubits[q[1]]))
        elif n == "swap":
            ops.append(cirq.SWAP(qubits[q[0]], qubits[q[1]]))
        elif n == "cp":
            ops.append(cirq.CZPowGate(exponent=p[0] / math.pi).on(qubits[q[0]], qubits[q[1]]))
        elif n == "crx":
            ops.append(cirq.rx(p[0]).on(qubits[q[1]]).controlled_by(qubits[q[0]]))
        elif n == "cry":
            ops.append(cirq.ry(p[0]).on(qubits[q[1]]).controlled_by(qubits[q[0]]))
        elif n == "crz":
            ops.append(cirq.rz(p[0]).on(qubits[q[1]]).controlled_by(qubits[q[0]]))
        elif n == "ccx":
            ops.append(cirq.CCX(qubits[q[0]], qubits[q[1]], qubits[q[2]]))
        elif n == "cswap":
            ops.append(cirq.CSWAP(qubits[q[0]], qubits[q[1]], qubits[q[2]]))
        elif n == "reset":
            ops.append(cirq.reset(qubits[q[0]]))
        elif n == "measure":
            key = f"c{inst.clbits[0]}" if inst.clbits else f"m{q[0]}"
            ops.append(cirq.measure(qubits[q[0]], key=key))
        else:
            raise ValueError(f"Unsupported IR instruction '{n}' when building Cirq operations.")

    if isinstance(total_phase, (int, float, np.number)):
        wrapped = (float(total_phase) + math.pi) % (2.0 * math.pi) - math.pi
        if abs(wrapped) > 1e-13:
            ops.append(cirq.global_phase_operation(np.exp(1.0j * wrapped)))
    elif isinstance(total_phase, sp.Basic) and not total_phase.free_symbols:
        wrapped = (float(total_phase.evalf()) + math.pi) % (2.0 * math.pi) - math.pi
        if abs(wrapped) > 1e-13:
            ops.append(cirq.global_phase_operation(np.exp(1.0j * wrapped)))
    return ops


def ir_to_cirq(ir: QuantumIRCircuit, qubits: Sequence[Any] | None = None) -> Any:
    """Reconstruct a phase-exact Cirq ``Circuit`` on ``qubits`` (or ``cirq.LineQubit.range(n)``)."""
    import cirq

    qs = list(qubits) if qubits is not None else list(cirq.LineQubit.range(ir.num_qubits))
    ops = ir_to_cirq_ops(ir, qs)
    circuit = cirq.Circuit(ops)
    missing = [q for q in qs[: ir.num_qubits] if q not in circuit.all_qubits()]
    if missing:
        circuit.append(cirq.I.on_each(*missing))
    return circuit


def ir_to_openqasm2(ir: QuantumIRCircuit) -> str:
    """Export ``QuantumIRCircuit`` to standard OpenQASM 2.0 text."""
    if ir.is_parameterized:
        raise ValueError("OpenQASM 2.0 does not support unbound symbolic parameters; use 'openqasm3' or bind_parameters().")
    from qiskit import qasm2

    return qasm2.dumps(ir_to_qiskit(ir))


def ir_to_openqasm3(ir: QuantumIRCircuit) -> str:
    """Export ``QuantumIRCircuit`` (including symbolic ``input angle`` parameters & ``gphase``) to OpenQASM 3.0 text."""
    from qiskit import qasm3

    dumped = qasm3.dumps(ir_to_qiskit(ir))
    has_nonzero_gp = (
        (isinstance(ir.global_phase, (int, float)) and abs(ir.global_phase) > 1e-13)
        or (isinstance(ir.global_phase, sp.Basic) and ir.global_phase != 0)
    )
    if has_nonzero_gp and "gphase" not in dumped:
        dumped = dumped.rstrip() + f"\ngphase({ir.global_phase});\n"
    return dumped


def openqasm_to_ir(qasm_text: str, *, name: str = "qasm_imported") -> QuantumIRCircuit:
    """Parse OpenQASM 2.0 or OpenQASM 3.0 text (including symbolic ``input angle/float`` declarations,
    ``gphase``, standard gates, ``qubit[n]``/``qreg``, ``bit[n]``/``creg``, ``measure``, and ``reset``)
    into a canonical ``QuantumIRCircuit`` without external parser dependencies.
    """
    import re

    # Strip line and block comments
    cleaned = re.sub(r"//[^\n]*", "", qasm_text)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S)

    qregs: dict[str, list[int]] = {}
    cregs: dict[str, list[int]] = {}
    symbols: dict[str, sp.Symbol] = {}
    next_q = 0
    next_c = 0
    instructions: list[QuantumInstruction] = []
    global_phase: ParamValue = 0.0

    alias_gate_map = {
        "u3": "u",
        "phase": "p",
        "u1": "p",
        "cnot": "cx",
        "toffoli": "ccx",
        "fredkin": "cswap",
        "id": "id",
    }

    def _parse_expr(expr_str: str) -> ParamValue:
        local_ns: dict[str, Any] = {"pi": sp.Float(math.pi), "π": sp.Float(math.pi), **symbols}
        expr = sp.sympify(expr_str.strip(), locals=local_ns)
        return float(expr.evalf()) if not expr.free_symbols else expr

    def _resolve_bit(token: str, reg_table: dict[str, list[int]]) -> int:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$", token.strip())
        if m:
            return reg_table[m.group(1)][int(m.group(2))]
        t = token.strip()
        if t in reg_table and len(reg_table[t]) == 1:
            return reg_table[t][0]
        raise ValueError(f"Cannot resolve register operand '{token}'.")

    for raw_stmt in cleaned.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        upper = stmt.upper()
        if upper.startswith("OPENQASM") or upper.startswith("INCLUDE") or upper.startswith("GATE "):
            continue
        if stmt.startswith("#pragma"):
            continue

        # OpenQASM 3 input declarations: input float[64] theta  OR  input angle[64] t
        m_in = re.match(r"^input\s+(?:float|angle)(?:\s*\[\s*\d+\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)$", stmt)
        if m_in:
            sym_name = m_in.group(1)
            symbols[sym_name] = sp.Symbol(sym_name, real=True)
            continue

        # Qubit declarations: qubit[4] q  OR  qubit q  OR  qreg q[4]
        m_q3 = re.match(r"^qubit(?:\s*\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)$", stmt)
        if m_q3:
            cnt = int(m_q3.group(1)) if m_q3.group(1) else 1
            qregs[m_q3.group(2)] = list(range(next_q, next_q + cnt))
            next_q += cnt
            continue
        m_q2 = re.match(r"^qreg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$", stmt)
        if m_q2:
            cnt = int(m_q2.group(2))
            qregs[m_q2.group(1)] = list(range(next_q, next_q + cnt))
            next_q += cnt
            continue

        # Classical bit declarations: bit[4] c  OR  creg c[4]
        m_c3 = re.match(r"^bit(?:\s*\[\s*(\d+)\s*\])?\s+([A-Za-z_][A-Za-z0-9_]*)$", stmt)
        if m_c3:
            cnt = int(m_c3.group(1)) if m_c3.group(1) else 1
            cregs[m_c3.group(2)] = list(range(next_c, next_c + cnt))
            next_c += cnt
            continue
        m_c2 = re.match(r"^creg\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]$", stmt)
        if m_c2:
            cnt = int(m_c2.group(2))
            cregs[m_c2.group(1)] = list(range(next_c, next_c + cnt))
            next_c += cnt
            continue

        # Global phase: gphase(expr)
        m_gp = re.match(r"^gphase\s*\((.*)\)$", stmt)
        if m_gp:
            global_phase = global_phase + _parse_expr(m_gp.group(1))
            continue

        # Measure: c[0] = measure q[0]  OR  measure q[0] -> c[0]
        m_meas3 = re.match(r"^([^\s=]+)\s*=\s*measure\s+([^\s]+)$", stmt)
        if m_meas3:
            c_wire = _resolve_bit(m_meas3.group(1), cregs)
            q_wire = _resolve_bit(m_meas3.group(2), qregs)
            instructions.append(QuantumInstruction("measure", (q_wire,), (), (c_wire,)))
            continue
        m_meas2 = re.match(r"^measure\s+([^\s-]+)\s*->\s*([^\s]+)$", stmt)
        if m_meas2:
            q_wire = _resolve_bit(m_meas2.group(1), qregs)
            c_wire = _resolve_bit(m_meas2.group(2), cregs)
            instructions.append(QuantumInstruction("measure", (q_wire,), (), (c_wire,)))
            continue

        if stmt.startswith("barrier"):
            continue
        if stmt.startswith("reset "):
            q_tok = stmt[len("reset ") :].strip()
            instructions.append(QuantumInstruction("reset", (_resolve_bit(q_tok, qregs),)))
            continue

        # General gate call: name(p1, p2) q[0], q[1]  OR  name q[0], q[1]
        m_gate = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s*\((.*?)\))?\s+(.+)$", stmt)
        if not m_gate:
            raise ValueError(f"Unrecognized OpenQASM statement: '{stmt}'")
        raw_gname = m_gate.group(1).lower()
        gname = alias_gate_map.get(raw_gname, raw_gname)
        if gname == "id":
            continue
        param_str = m_gate.group(2)
        qarg_str = m_gate.group(3)

        params: tuple[ParamValue, ...] = ()
        if param_str is not None and param_str.strip():
            params = tuple(_parse_expr(part) for part in param_str.split(","))
        qubits = tuple(_resolve_bit(qt, qregs) for qt in qarg_str.split(","))

        if gname == "u2" and len(params) == 2:
            gname = "u"
            params = (0.5 * math.pi, params[0], params[1])

        if gname not in CANONICAL_BASIS_GATES:
            raise ValueError(f"Unsupported OpenQASM gate '{raw_gname}' in statement '{stmt}'.")
        instructions.append(QuantumInstruction(gname, qubits, params))

    if isinstance(global_phase, sp.Basic) and not global_phase.free_symbols:
        global_phase = float(global_phase.evalf())

    return QuantumIRCircuit(
        num_qubits=max(1, next_q),
        instructions=instructions,
        global_phase=global_phase,
        num_clbits=next_c,
        name=name,
    )


def openqasm3_to_ir(qasm3_text: str, *, name: str = "qasm3_imported") -> QuantumIRCircuit:
    """Parse OpenQASM 3.0 text into a canonical ``QuantumIRCircuit``."""
    return openqasm_to_ir(qasm3_text, name=name)


def ir_to_unitary(ir: QuantumIRCircuit, endianness: str = "big") -> np.ndarray:
    """Compute exact dense $2^n \\times 2^n$ unitary matrix for concrete ``ir``."""
    if ir.is_parameterized:
        raise ValueError(
            f"Cannot compute numeric unitary for parameterized subroutine (free={ir.free_parameters}); "
            "call bind_parameters(...) first."
        )
    from qiskit.quantum_info import Operator

    qc = ir_to_qiskit(ir)
    mat_little = Operator(qc).data
    if endianness == "little":
        return mat_little
    if endianness == "big":
        return permute_endianness(mat_little, ir.num_qubits)
    raise ValueError(f"Unknown endianness '{endianness}'.")


def convert_subroutine(
    subroutine: CompiledSubroutine,
    *,
    target_language: str,
    bridge_mode: str = "ir_direct",
    qubits: Sequence[Any] | None = None,
    endianness: str = "big",
) -> Any:
    """Translate a ``CompiledSubroutine`` into any supported target SDK or representation."""
    target = target_language.lower().strip()
    if target == "ir":
        return subroutine.ir
    if target == "qiskit":
        if (
            subroutine.source_language == "qiskit"
            and subroutine.native_artifact is not None
            and bridge_mode == "ir_direct"
            and not subroutine.ir.is_parameterized
        ):
            return subroutine.native_artifact.copy()
        return ir_to_qiskit(subroutine.ir)
    if target == "qiskit_gate":
        return subroutine.to_qiskit_gate()
    if target == "openqasm2":
        return ir_to_openqasm2(subroutine.ir)
    if target == "openqasm3":
        return ir_to_openqasm3(subroutine.ir)
    if target == "unitary":
        return ir_to_unitary(subroutine.ir, endianness=endianness)
    if target == "cirq_gate":
        return subroutine.to_cirq_gate()
    if target == "pennylane":
        from tqg.languages.pennylane_plugin import ir_to_pennylane_specs

        return ir_to_pennylane_specs(subroutine.ir)
    if target == "qrisp":
        from tqg.languages.qrisp_plugin import QrispLanguagePlugin

        return QrispLanguagePlugin().export_qrisp_artifact(subroutine)
    if target == "braket":
        from tqg.languages.braket_tket_plugins import ir_to_braket_qasm3

        return ir_to_braket_qasm3(subroutine.ir)
    if target == "tket":
        from tqg.languages.braket_tket_plugins import ir_to_tket_dict

        return ir_to_tket_dict(subroutine.ir)
    if target == "qir":
        from tqg.resource_estimation import ir_to_qir

        return ir_to_qir(subroutine.ir)
    if target == "cirq":
        import cirq

        qs = list(qubits) if qubits is not None else list(cirq.LineQubit.range(subroutine.num_qubits))
        if bridge_mode == "ir_direct":
            return ir_to_cirq(subroutine.ir, qubits=qs)
        if bridge_mode == "openqasm2":
            from cirq.contrib.qasm_import import circuit_from_qasm

            qasm_str = ir_to_openqasm2(subroutine.ir)
            imported = circuit_from_qasm(qasm_str)
            mapping = {cirq.NamedQubit(f"q_{i}"): qs[i] for i in range(subroutine.num_qubits)}
            remapped = imported.transform_qubits(lambda q: mapping.get(q, q))
            if isinstance(subroutine.ir.global_phase, (int, float)) and abs(subroutine.ir.global_phase) > 1e-13:
                remapped.append(cirq.global_phase_operation(np.exp(1.0j * subroutine.ir.global_phase)))
            return remapped
        if bridge_mode == "unitary":
            u_big = ir_to_unitary(subroutine.ir, endianness="big")
            return cirq.Circuit(cirq.MatrixGate(u_big, name=subroutine.name).on(*qs[: subroutine.num_qubits]))
        raise ValueError(f"Unsupported bridge_mode '{bridge_mode}' for target='cirq'.")

    raise ValueError(
        f"Unsupported target_language '{target_language}'. Supported targets: "
        "qiskit, qiskit_gate, cirq, cirq_gate, openqasm2, openqasm3, unitary, ir."
    )
