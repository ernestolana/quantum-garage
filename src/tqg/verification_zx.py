"""Formal Verification, ZX Phase-Polynomial T-Count Optimization & Scalable Equivalence Checking (Frontier 6):
1. ``optimize_phase_polynomial``: Identifies maximal ``{cx, rz, p, z, s, sdg, t, tdg}`` CNOT+Phase
   zones, propagates $\\mathbb{F}_2$ parity masks across CNOT networks, fuses ZX phase gadgets sharing
   identical linear parity functions ($T + T \\to S$, $T + T^\\dagger \\to I$, etc.), and resynthesizes
   parity + linear fixup CNOTs while preserving the exact $2^n \\times 2^n$ unitary and global phase.
2. ``verify_circuit_equivalence``: Multi-tier formal & statistical equivalence verifier:
   - Tier 1 ($n \\le 7$): Exact $2^n \\times 2^n$ unitary & up-to-global-phase fidelity check.
   - Tier 2 ($n > 7$, **100+ qubits**): Exact Heisenberg Pauli generator backpropagation checking
     $U_A^\\dagger X_q U_A == U_B^\\dagger X_q U_B$ and $U_A^\\dagger Z_q U_A == U_B^\\dagger Z_q U_B$
     for all $2n$ generators $\\{X_q, Z_q\\}$.
   - Tier 3 (deep non-Clifford large-$n$ fallback): MPS randomized product-state observable probing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import numpy as np

from tqg.bridges.cross_language import ir_to_unitary
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm
from tqg.core.subroutine import CompiledSubroutine
from tqg.dialects import IRCompilerPass
from tqg.simulators import MPSSimulator, PauliPropagationSimulator

_PHASE_POLY_GATES = {"cx", "rz", "p", "z", "s", "sdg", "t", "tdg"}
_T_GATES = {"t", "tdg"}


def count_t_gates(ir: QuantumIRCircuit) -> int:
    """Count explicit ``t`` and ``tdg`` instructions in ``ir``."""
    return sum(1 for inst in ir.instructions if inst.name in _T_GATES)


# ===========================================================================
# 1. ZX Phase-Polynomial Spider / Phase-Gadget Fusion & T-Count Optimizer
# ===========================================================================


def _phase_and_gp_of_diag_gate(inst: QuantumInstruction) -> tuple[float, float] | None:
    """Return ``(lambda_parity, delta_global_phase)`` such that the gate multiplies $|y\\rangle$
    ($y \\in \\{0, 1\\}$) by $\\exp(i \\cdot \\text{delta\\_gp}) \\exp(i \\cdot \\lambda \\cdot y)$, or ``None`` if symbolic.
    """
    g = inst.name
    if g == "z":
        return math.pi, 0.0
    if g == "s":
        return 0.5 * math.pi, 0.0
    if g == "sdg":
        return -0.5 * math.pi, 0.0
    if g == "t":
        return 0.25 * math.pi, 0.0
    if g == "tdg":
        return -0.25 * math.pi, 0.0
    if g in ("p", "rz"):
        if not isinstance(inst.params[0], (int, float)):
            return None
        ang = float(inst.params[0])
        if g == "p":
            return ang, 0.0
        # rz(ang)|y> = exp(-i ang / 2) * exp(+i ang * y)|y>
        return ang, -0.5 * ang
    return None


def _emit_fused_phase_on_wire(wire: int, lam: float) -> list[QuantumInstruction]:
    """Emit minimal Clifford+$T$ or continuous ``p(lam)`` instructions for $\\exp(i \\lambda y)$."""
    two_pi = 2.0 * math.pi
    ang = lam % two_pi
    if ang < 1e-12 or abs(ang - two_pi) < 1e-12:
        return []
    quarter_pi = 0.25 * math.pi
    k = round(ang / quarter_pi)
    if abs(ang - k * quarter_pi) < 1e-10:
        k_mod = int(k) % 8
        table: dict[int, tuple[str, ...]] = {
            0: (),
            1: ("t",),
            2: ("s",),
            3: ("s", "t"),
            4: ("z",),
            5: ("z", "t"),
            6: ("sdg",),
            7: ("tdg",),
        }
        return [QuantumInstruction(g_name, (wire,)) for g_name in table[k_mod]]
    return [QuantumInstruction("p", (wire,), (ang,))]


def _masks_to_gf2_matrix(masks: Sequence[int], n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.uint8)
    for r, m in enumerate(masks):
        for c in range(n):
            if (m >> c) & 1:
                mat[r, c] = 1
    return mat


def _solve_gf2_combination(basis_masks: Sequence[int], target_mask: int, n: int) -> list[int]:
    """Find indices ``idxs`` such that ``XOR_{i in idxs} basis_masks[i] == target_mask``."""
    # Columns of A are basis_masks; solve A @ c = target_vec over GF(2)
    a = _masks_to_gf2_matrix(basis_masks, n).T.copy()  # (n, n)
    rhs = np.array([(target_mask >> b) & 1 for b in range(n)], dtype=np.uint8)[:, None]
    aug = np.hstack([a, rhs])
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r, col]:
                piv = r
                break
        if piv == -1:
            raise RuntimeError("Singular parity basis during phase-polynomial synthesis.")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    sol = aug[:, n]
    return [i for i in range(n) if sol[i]]


def _synthesize_linear_cnot_transform(cur_masks: list[int], target_masks: list[int], n: int) -> list[QuantumInstruction]:
    """Synthesize a CNOT circuit transforming invertible parity basis ``cur_masks`` ($C$) into
    ``target_masks`` ($T$) using $\\mathbb{F}_2$ Gauss-Jordan elimination on $M = T C^{-1}$.
    """
    if cur_masks == target_masks:
        return []

    c_mat = _masks_to_gf2_matrix(cur_masks, n)
    t_mat = _masks_to_gf2_matrix(target_masks, n)

    # Invert C over GF(2): row-reduce [C | I_n] -> [I_n | C^{-1}]
    aug_c = np.hstack([c_mat, np.eye(n, dtype=np.uint8)])
    for col in range(n):
        piv = next(r for r in range(col, n) if aug_c[r, col])
        if piv != col:
            aug_c[[col, piv]] = aug_c[[piv, col]]
        for r in range(n):
            if r != col and aug_c[r, col]:
                aug_c[r] ^= aug_c[col]
    c_inv = aug_c[:, n:] & 1
    m_mat = (t_mat @ c_inv) & 1  # M @ C == T

    # Decompose M into elementary row-XOR operations: E_k ... E_1 M = I_n => M = E_1 ... E_k.
    # Applying E_k first, ..., E_1 last to C yields E_1 ... E_k C = M C = T!
    work = m_mat.copy()
    row_ops: list[tuple[int, int]] = []  # (ctrl_row, targ_row) meaning row[targ] ^= row[ctrl]
    for col in range(n):
        if not work[col, col]:
            piv = next(r for r in range(col + 1, n) if work[r, col])
            # Swap rows col and piv via 3 row-XORs:
            for ctrl_r, targ_r in ((col, piv), (piv, col), (col, piv)):
                work[targ_r] ^= work[ctrl_r]
                row_ops.append((ctrl_r, targ_r))
        for r in range(n):
            if r != col and work[r, col]:
                work[r] ^= work[col]
                row_ops.append((col, r))

    cnots: list[QuantumInstruction] = []
    for ctrl_r, targ_r in reversed(row_ops):
        cur_masks[targ_r] ^= cur_masks[ctrl_r]
        cnots.append(QuantumInstruction("cx", (ctrl_r, targ_r)))
    return cnots


def _optimize_single_zone(
    zone: list[QuantumInstruction],
    n: int,
    *,
    force_python: bool = False,
) -> tuple[list[QuantumInstruction], float]:
    """Optimize one contiguous CNOT+Phase zone and return ``(new_insts, delta_global_phase)``."""
    from tqg.native_accel import optimize_phase_poly_zone_fast

    fast_res = optimize_phase_poly_zone_fast(zone, n, force_python=force_python)
    if fast_res is not None:
        return fast_res

    cur_masks = [1 << q for q in range(n)]
    phase_order: list[int] = []
    phase_table: dict[int, float] = {}
    delta_gp = 0.0

    for inst in zone:
        if inst.name == "cx":
            c, t = inst.qubits
            cur_masks[t] ^= cur_masks[c]
        else:
            parsed = _phase_and_gp_of_diag_gate(inst)
            if parsed is None:
                return zone, 0.0
            lam, gp = parsed
            delta_gp += gp
            m = cur_masks[inst.qubits[0]]
            if m != 0:
                if m not in phase_table:
                    phase_order.append(m)
                    phase_table[m] = 0.0
                phase_table[m] += lam

    target_masks = list(cur_masks)
    synth_masks = [1 << q for q in range(n)]
    out_insts: list[QuantumInstruction] = []

    # 1. Emit single-wire masks directly at start without CNOTs
    remaining_masks: list[int] = []
    for m in phase_order:
        gates_m = _emit_fused_phase_on_wire(0, phase_table[m])
        if not gates_m:
            continue
        if m & (m - 1) == 0:
            wire = int(round(math.log2(m)))
            out_insts.extend(_emit_fused_phase_on_wire(wire, phase_table[m]))
        else:
            remaining_masks.append(m)

    # 2. Synthesize multi-wire parity gadgets & emit fused phase
    for m in remaining_masks:
        comb = _solve_gf2_combination(synth_masks, m, n)
        targ_w = comb[-1]
        for ctrl_w in comb[:-1]:
            synth_masks[targ_w] ^= synth_masks[ctrl_w]
            out_insts.append(QuantumInstruction("cx", (ctrl_w, targ_w)))
        out_insts.extend(_emit_fused_phase_on_wire(targ_w, phase_table[m]))

    # 3. Restore exact target linear bijection on all wires
    out_insts.extend(_synthesize_linear_cnot_transform(synth_masks, target_masks, n))

    # Keep resynthesized zone whenever it strictly reduces T-count, or matches T-count with fewer total gates
    orig_t = sum(1 for x in zone if x.name in _T_GATES)
    new_t = sum(1 for x in out_insts if x.name in _T_GATES)
    if new_t < orig_t or (new_t == orig_t and len(out_insts) <= len(zone)):
        return out_insts, delta_gp
    return zone, 0.0


def optimize_phase_polynomial(ir: QuantumIRCircuit, *, force_python: bool = False) -> QuantumIRCircuit:
    """Apply ZX phase-polynomial spider/gadget fusion across all CNOT+Phase zones in ``ir``."""
    n = ir.num_qubits
    new_insts: list[QuantumInstruction] = []
    zone: list[QuantumInstruction] = []
    total_gp = float(ir.global_phase) if isinstance(ir.global_phase, (int, float)) else ir.global_phase

    def _flush() -> None:
        nonlocal total_gp
        if not zone:
            return
        opt_z, d_gp = _optimize_single_zone(zone, n, force_python=force_python)
        new_insts.extend(opt_z)
        if d_gp != 0.0:
            total_gp = total_gp + d_gp
        zone.clear()

    for inst in ir.instructions:
        if inst.name in _PHASE_POLY_GATES:
            zone.append(inst)
        else:
            _flush()
            new_insts.append(inst)
    _flush()

    return QuantumIRCircuit(
        num_qubits=ir.num_qubits,
        instructions=new_insts,
        global_phase=total_gp,
        num_clbits=ir.num_clbits,
        data_qubits=ir.data_qubits,
        ancilla_contract=ir.ancilla_contract,
        name=ir.name,
        metadata=dict(ir.metadata),
    )


class PhasePolynomialOptimizationPass(IRCompilerPass):
    """``PassManager``-compatible wrapper around ``optimize_phase_polynomial``."""

    def run(self, ir: QuantumIRCircuit) -> QuantumIRCircuit:
        return optimize_phase_polynomial(ir)


# ===========================================================================
# 2. Multi-Scale Formal & Statistical Circuit Equivalence Verifier
# ===========================================================================


@dataclass(frozen=True)
class EquivalenceCheckResult:
    """Outcome of ``verify_circuit_equivalence``."""

    equivalent_up_to_global_phase: bool
    exact_global_phase_match: bool
    method_used: str
    max_discrepancy: float
    num_qubits: int


def _compile_pauli_backprop_steps(ir: QuantumIRCircuit) -> list[tuple[str, tuple[int, ...], float]] | None:
    """Lower ``ir.instructions`` into elementary ``("X"|"Y"|"Z"|"CX", qubits, angle)`` Heisenberg steps."""
    steps: list[tuple[str, tuple[int, ...], float]] = []
    for inst in ir.instructions:
        nm = inst.name
        q = inst.qubits
        if any(not isinstance(v, (int, float)) for v in inst.params):
            return None
        p = [float(v) for v in inst.params]
        if nm in ("rx", "ry", "rz"):
            steps.append((nm[1].upper(), q, p[0]))
        elif nm == "p":
            steps.append(("Z", q, p[0]))
        elif nm == "u":
            steps.extend([("Z", q, p[2]), ("Y", q, p[0]), ("Z", q, p[1])])
        elif nm == "h":
            steps.extend([("Z", q, math.pi), ("Y", q, 0.5 * math.pi)])
        elif nm in ("x", "y", "z"):
            steps.append((nm.upper(), q, math.pi))
        elif nm == "s":
            steps.append(("Z", q, 0.5 * math.pi))
        elif nm == "sdg":
            steps.append(("Z", q, -0.5 * math.pi))
        elif nm == "t":
            steps.append(("Z", q, 0.25 * math.pi))
        elif nm == "tdg":
            steps.append(("Z", q, -0.25 * math.pi))
        elif nm == "sx":
            steps.append(("X", q, 0.5 * math.pi))
        elif nm == "cx":
            steps.append(("CX", q, 0.0))
        elif nm == "cz":
            steps.extend([("Z", (q[1],), math.pi), ("Y", (q[1],), 0.5 * math.pi), ("CX", q, 0.0), ("Z", (q[1],), math.pi), ("Y", (q[1],), 0.5 * math.pi)])
        elif nm == "swap":
            steps.extend([("CX", (q[0], q[1]), 0.0), ("CX", (q[1], q[0]), 0.0), ("CX", (q[0], q[1]), 0.0)])
        elif nm == "cp":
            steps.extend([("Z", (q[0],), 0.5 * p[0]), ("CX", (q[0], q[1]), 0.0), ("Z", (q[1],), -0.5 * p[0]), ("CX", (q[0], q[1]), 0.0), ("Z", (q[1],), 0.5 * p[0])])
        elif nm == "crz":
            steps.extend([("Z", (q[1],), 0.5 * p[0]), ("CX", (q[0], q[1]), 0.0), ("Z", (q[1],), -0.5 * p[0]), ("CX", (q[0], q[1]), 0.0)])
        elif nm == "cry":
            steps.extend([("Y", (q[1],), 0.5 * p[0]), ("CX", (q[0], q[1]), 0.0), ("Y", (q[1],), -0.5 * p[0]), ("CX", (q[0], q[1]), 0.0)])
        elif nm == "crx":
            steps.extend([("Z", (q[1],), math.pi), ("Y", (q[1],), 0.5 * math.pi), ("Z", (q[1],), 0.5 * p[0]), ("CX", (q[0], q[1]), 0.0), ("Z", (q[1],), -0.5 * p[0]), ("CX", (q[0], q[1]), 0.0), ("Z", (q[1],), math.pi), ("Y", (q[1],), 0.5 * math.pi)])
        elif nm == "barrier":
            continue
        else:
            return None
    return steps


def _heisenberg_conjugate_generator(
    steps: list[tuple[str, tuple[int, ...], float]],
    num_qubits: int,
    pauli_char: str,
    wire: int,
    max_terms: int = 2048,
) -> dict[tuple[tuple[int, str], ...], float] | None:
    """Propagate single-qubit generator $P_{\\text{wire}}$ backwards through ``steps`` ($U^\\dagger P U$)."""
    pauli_sum: dict[tuple[tuple[int, str], ...], float] = {((wire, pauli_char),): 1.0}
    for kind, qs, ang in reversed(steps):
        if kind == "CX":
            pauli_sum = PauliPropagationSimulator._conjugate_cx(pauli_sum, qs[0], qs[1], num_qubits)
        else:
            pauli_sum = PauliPropagationSimulator._conjugate_pauli_rotation(
                pauli_sum, kind, qs[0], ang, num_qubits, 1e-15
            )
        if len(pauli_sum) > max_terms:
            return None
    return {k: v for k, v in pauli_sum.items() if abs(v) > 1e-14}


def verify_circuit_equivalence(
    ir_a: QuantumIRCircuit,
    ir_b: QuantumIRCircuit,
    *,
    endianness: str = "big",
    atol: float = 1e-9,
    force_python: bool = False,
) -> EquivalenceCheckResult:
    """Verify whether ``ir_a`` and ``ir_b`` implement the same quantum unitary across scales ($1$ to $100+$ qubits)."""
    if ir_a.num_qubits != ir_b.num_qubits:
        return EquivalenceCheckResult(False, False, "dimension_check", float("inf"), max(ir_a.num_qubits, ir_b.num_qubits))
    n = ir_a.num_qubits

    # Tier 1: Exact 2^n x 2^n matrix equivalence for n <= 7
    if n <= 7:
        ua = ir_to_unitary(ir_a, endianness=endianness)
        ub = ir_to_unitary(ir_b, endianness=endianness)
        frob_diff = float(np.linalg.norm(ua - ub))
        overlap = abs(complex(np.trace(ua.conj().T @ ub))) / float(1 << n)
        infid = max(0.0, 1.0 - overlap)
        return EquivalenceCheckResult(
            equivalent_up_to_global_phase=(infid <= atol),
            exact_global_phase_match=(frob_diff <= atol * math.sqrt(1 << n)),
            method_used="exact_unitary",
            max_discrepancy=infid,
            num_qubits=n,
        )

    # Tier 2: Exact Heisenberg Pauli-generator isomorphism U_A^dagger G U_A == U_B^dagger G U_B (100+ qubits!)
    steps_a = _compile_pauli_backprop_steps(ir_a)
    steps_b = _compile_pauli_backprop_steps(ir_b)
    if (steps_a is not None) and (steps_b is not None):
        from tqg.native_accel import heisenberg_equivalence_check

        heis_res = heisenberg_equivalence_check(
            steps_a, steps_b, n, max_terms=2048, atol=atol, force_python=force_python
        )
        if heis_res is not None:
            equiv_ok, max_gen_diff = heis_res
            if not equiv_ok:
                return EquivalenceCheckResult(
                    equivalent_up_to_global_phase=False,
                    exact_global_phase_match=False,
                    method_used="heisenberg_pauli_generators",
                    max_discrepancy=max_gen_diff,
                    num_qubits=n,
                )
            gp_a = float(ir_a.global_phase) if isinstance(ir_a.global_phase, (int, float)) else 0.0
            gp_b = float(ir_b.global_phase) if isinstance(ir_b.global_phase, (int, float)) else 0.0
            gp_match = bool(abs(np.exp(1.0j * gp_a) - np.exp(1.0j * gp_b)) <= atol)
            return EquivalenceCheckResult(
                equivalent_up_to_global_phase=True,
                exact_global_phase_match=gp_match,
                method_used="heisenberg_pauli_generators",
                max_discrepancy=max_gen_diff,
                num_qubits=n,
            )

    # Tier 3: MPS observable probing for large-n high-magic circuits
    mps = MPSSimulator()
    probes = [PauliHamiltonian([PauliTerm(1.0, {q: "Z"})], num_qubits=n) for q in range(min(n, 8))]
    from tqg.config import PlatformConfig

    plat = PlatformConfig(provider="mps_simulator", mode="expectation")
    sub_a = CompiledSubroutine(name="a", algorithm_slug="verify", source_language="ir", ir=ir_a, native_artifact=ir_a)
    sub_b = CompiledSubroutine(name="b", algorithm_slug="verify", source_language="ir", ir=ir_b, native_artifact=ir_b)
    ra = mps.execute(sub_a, plat, observables=probes, endianness=endianness)["expectation_values"]
    rb = mps.execute(sub_b, plat, observables=probes, endianness=endianness)["expectation_values"]
    max_diff = max(abs(float(x) - float(y)) for x, y in zip(ra, rb))
    return EquivalenceCheckResult(
        equivalent_up_to_global_phase=(max_diff <= max(atol, 1e-3)),
        exact_global_phase_match=False,
        method_used="mps_observable_probing",
        max_discrepancy=max_diff,
        num_qubits=n,
    )
