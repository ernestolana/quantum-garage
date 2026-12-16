"""Differentiable End-to-End Autograd & Variational Optimization Bridge (`tqg.autograd`).

Provides SDK-agnostic automatic differentiation and variational optimization across:
1. `CompiledSubroutine` & `QuantumIRCircuit`:
   - Exact $O(G)$ reverse-mode Adjoint Statevector Differentiation with full `sympy` chain-rule
     Jacobians for shared/non-linear symbolic gate angle expressions.
   - Exact gauge-invariant Fubini–Study metric tensor $g_{ij}(\\boldsymbol{\\theta})$ for Quantum Natural Gradient.
   - Cross-SDK (`qiskit`, `cirq`, `pennylane`, `qrisp`) & noisy/mitigated `ExecutionEngine`
     2-term / 4-term Parameter-Shift subroutine batch differentiation and 2-eval SPSA gradients.
2. Non-Qubit Paradigms (`GaussianCVProgram` symplectic $2M \\times 2M$ chain rule and heterogeneous
   `QuditCircuit` `qudit_givens_rotation` / generator reverse-mode adjoint differentiation).
3. Pure-NumPy `AdamOptimizer`, `QuantumNaturalGradientOptimizer`, `optimize_variational_subroutine`,
   and dynamic `torch.autograd.Function` / `jax.custom_vjp` wrappers when `torch` or `jax` is installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import math
from typing import Any, Callable, Literal, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from tqg.config import LanguageConfig, PlatformConfig, TQGConfig
from tqg.core.ir import ParamValue, QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm, _PAULI_MATRICES
from tqg.core.subroutine import CompiledSubroutine
from tqg.execution.runner import ExecutionEngine
from tqg.paradigms import GaussianCVProgram, QuditCircuit, qudit_givens_rotation
from tqg.simulators import _gate_matrix_1q, _gate_matrix_2q

HAS_TORCH: bool = importlib.util.find_spec("torch") is not None
HAS_JAX: bool = importlib.util.find_spec("jax") is not None


# ============================================================================
# Local Gate & Analytical Derivative Matrices
# ============================================================================

_CCX_MAT = np.eye(8, dtype=np.complex128)
_CCX_MAT[6, 6] = 0.0
_CCX_MAT[7, 7] = 0.0
_CCX_MAT[6, 7] = 1.0
_CCX_MAT[7, 6] = 1.0

_CSWAP_MAT = np.eye(8, dtype=np.complex128)
_CSWAP_MAT[5, 5] = 0.0
_CSWAP_MAT[6, 6] = 0.0
_CSWAP_MAT[5, 6] = 1.0
_CSWAP_MAT[6, 5] = 1.0


def _gate_unitary_local(name: str, params: Sequence[float]) -> np.ndarray:
    if name == "ccx":
        return _CCX_MAT
    if name == "cswap":
        return _CSWAP_MAT
    if name in ("cx", "cz", "swap", "cp", "crx", "cry", "crz"):
        return _gate_matrix_2q(name, params)
    return _gate_matrix_1q(name, params)


def _gate_param_derivatives_local(name: str, params: Sequence[float]) -> list[np.ndarray]:
    """Return exact local derivative matrices `[dG / d(params[m])]` for a canonical gate."""
    if name == "rx":
        a = params[0]
        c, s = math.cos(0.5 * a), math.sin(0.5 * a)
        return [0.5 * np.array([[-s, -1.0j * c], [-1.0j * c, -s]], dtype=np.complex128)]
    if name == "ry":
        a = params[0]
        c, s = math.cos(0.5 * a), math.sin(0.5 * a)
        return [0.5 * np.array([[-s, -c], [c, -s]], dtype=np.complex128)]
    if name == "rz":
        a = params[0]
        return [
            0.5
            * np.array(
                [[-1.0j * np.exp(-0.5j * a), 0.0], [0.0, 1.0j * np.exp(0.5j * a)]],
                dtype=np.complex128,
            )
        ]
    if name == "p":
        a = params[0]
        return [np.array([[0.0, 0.0], [0.0, 1.0j * np.exp(1.0j * a)]], dtype=np.complex128)]
    if name == "u":
        th, ph, lm = params[0], params[1], params[2]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        e_ph = np.exp(1.0j * ph)
        e_lm = np.exp(1.0j * lm)
        e_pl = np.exp(1.0j * (ph + lm))
        d_th = 0.5 * np.array(
            [[-s, -e_lm * c], [e_ph * c, -e_pl * s]],
            dtype=np.complex128,
        )
        d_ph = np.array(
            [[0.0, 0.0], [1.0j * e_ph * s, 1.0j * e_pl * c]],
            dtype=np.complex128,
        )
        d_lm = np.array(
            [[0.0, -1.0j * e_lm * s], [0.0, 1.0j * e_pl * c]],
            dtype=np.complex128,
        )
        return [d_th, d_ph, d_lm]
    if name == "cp":
        a = params[0]
        out = np.zeros((4, 4), dtype=np.complex128)
        out[3, 3] = 1.0j * np.exp(1.0j * a)
        return [out]
    if name in ("crx", "cry", "crz"):
        sub_d = _gate_param_derivatives_local(name[1:], params)[0]
        out = np.zeros((4, 4), dtype=np.complex128)
        out[2:, 2:] = sub_d
        return [out]
    return []


def _apply_local_op(psi: np.ndarray, n: int, wires: tuple[int, ...], mat: np.ndarray) -> np.ndarray:
    k = len(wires)
    t = psi.reshape([2] * n)
    if k == 1:
        u = np.tensordot(mat, t, axes=([1], [wires[0]]))
        return np.moveaxis(u, 0, wires[0]).reshape(1 << n)
    op_t = mat.reshape([2] * (2 * k))
    u = np.tensordot(op_t, t, axes=(list(range(k, 2 * k)), list(wires)))
    curr = list(wires) + [ax for ax in range(n) if ax not in wires]
    return np.transpose(u, np.argsort(curr)).reshape(1 << n)


def _apply_pauli_hamiltonian_ket(psi: np.ndarray, ham: PauliHamiltonian, n: int, wire_map: tuple[int, ...]) -> np.ndarray:
    """Compute $\\hat{O} |\\psi\\rangle$ in $O(L \\cdot 2^n)$ without building a dense $2^n \\times 2^n$ matrix."""
    out = np.zeros_like(psi)
    for term in ham.terms:
        ket = psi
        for local_q, sym in term.paulis:
            if sym != "I":
                ket = _apply_local_op(ket, n, (wire_map[local_q],), _PAULI_MATRICES[sym])
        out = out + complex(term.coeff) * ket
    return out


# ============================================================================
# Parameter Resolution & SymPy Chain-Rule Jacobian Compiler
# ============================================================================


def _coerce_ir_and_subroutine(target: CompiledSubroutine | QuantumIRCircuit) -> tuple[QuantumIRCircuit, CompiledSubroutine]:
    if isinstance(target, CompiledSubroutine):
        return target.ir, target
    if isinstance(target, QuantumIRCircuit):
        sub = CompiledSubroutine(
            name=target.name,
            algorithm_slug="variational_ir",
            source_language="ir",
            ir=target,
        )
        return target, sub
    raise TypeError(f"Expected CompiledSubroutine or QuantumIRCircuit, got {type(target)}.")


def resolve_parameter_bindings(
    ir: QuantumIRCircuit,
    params: dict[str, float] | Sequence[float] | np.ndarray,
    parameter_names: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, float]]:
    """Normalize parameter values into `(ordered_names, theta_vec, bindings_dict)`."""
    if isinstance(params, dict):
        names = tuple(parameter_names) if parameter_names is not None else (
            ir.free_parameters if ir.free_parameters else tuple(sorted(params.keys()))
        )
        vec = np.asarray([float(params[nm]) for nm in names], dtype=np.float64)
        bindings = {nm: float(val) for nm, val in zip(names, vec)}
        return names, vec, bindings

    names = tuple(parameter_names) if parameter_names is not None else ir.free_parameters
    vec = np.asarray(params, dtype=np.float64).ravel()
    if len(names) != vec.shape[0]:
        raise ValueError(
            f"Parameter vector length {vec.shape[0]} does not match free_parameters {names} (len={len(names)})."
        )
    bindings = {nm: float(val) for nm, val in zip(names, vec)}
    return names, vec, bindings


def _eval_sympy_float(expr: ParamValue, subs_map: dict[sp.Symbol, float]) -> float:
    if isinstance(expr, (int, float, np.number)):
        return float(expr)
    val = expr.subs(subs_map)
    return float(val.evalf())


def _compile_gate_parameter_jacobians(
    unitary_insts: Sequence[QuantumInstruction],
    param_names: tuple[str, ...],
    bindings: dict[str, float],
) -> tuple[list[tuple[float, ...]], list[np.ndarray]]:
    """Evaluate concrete gate angles and `(len(inst.params), P)` chain-rule Jacobians at `bindings`."""
    p_dim = len(param_names)
    sym_objs = {nm: sp.Symbol(nm, real=True) for nm in param_names}
    all_syms: dict[str, sp.Symbol] = dict(sym_objs)
    for inst in unitary_insts:
        for p in inst.params:
            if isinstance(p, sp.Basic):
                for s in p.free_symbols:
                    all_syms[s.name] = s  # preserve exact Symbol instance in expression

    subs_map = {all_syms[nm]: float(val) for nm, val in bindings.items() if nm in all_syms}
    param_index = {nm: idx for idx, nm in enumerate(param_names)}

    concrete_angles: list[tuple[float, ...]] = []
    jacobians: list[np.ndarray] = []

    for inst in unitary_insts:
        m_len = len(inst.params)
        if m_len == 0:
            concrete_angles.append(())
            jacobians.append(np.zeros((0, p_dim), dtype=np.float64))
            continue

        angs = tuple(_eval_sympy_float(p, subs_map) for p in inst.params)
        jac = np.zeros((m_len, p_dim), dtype=np.float64)
        for m_idx, p_expr in enumerate(inst.params):
            if isinstance(p_expr, sp.Basic) and p_expr.free_symbols:
                for f_sym in p_expr.free_symbols:
                    col = param_index.get(f_sym.name)
                    if col is not None:
                        d_expr = sp.diff(p_expr, f_sym)
                        jac[m_idx, col] = _eval_sympy_float(d_expr, subs_map)
        concrete_angles.append(angs)
        jacobians.append(jac)

    return concrete_angles, jacobians


def _prepare_initial_statevector(n: int, initial_state: np.ndarray | str | None, endianness: str = "big") -> np.ndarray:
    dim = 1 << n
    if initial_state is None:
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0
        return psi
    if isinstance(initial_state, str):
        bits = initial_state if len(initial_state) == n else initial_state.ljust(n, "0")[:n]
        idx = int(bits, 2) if endianness == "big" else int(bits[::-1], 2)
        psi = np.zeros(dim, dtype=np.complex128)
        psi[idx] = 1.0
        return psi
    arr = np.asarray(initial_state, dtype=np.complex128).ravel()
    if arr.shape[0] != dim:
        raise ValueError(f"Initial statevector length {arr.shape[0]} != 2^{n} ({dim}).")
    return arr / max(float(np.linalg.norm(arr)), 1e-30)


# ============================================================================
# 1. Exact O(G) Adjoint Statevector Differentiation & Fubini-Study QNG Metric
# ============================================================================


def adjoint_value_and_grad(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    params: dict[str, float] | Sequence[float] | np.ndarray,
    *,
    parameter_names: Sequence[str] | None = None,
    initial_state: np.ndarray | str | None = None,
    endianness: str = "big",
) -> tuple[float, np.ndarray]:
    """Compute exact expectation value and gradient in $O(G)$ gate operations via reverse-mode adjoint propagation."""
    ir, _ = _coerce_ir_and_subroutine(target)
    names, _, bindings = resolve_parameter_bindings(ir, params, parameter_names)
    p_dim = len(names)
    n = ir.num_qubits

    pham = PauliHamiltonian.from_any(observable, endianness=endianness)
    if pham.num_qubits == n:
        wire_map = tuple(range(n))
    elif pham.num_qubits == ir.num_data_qubits:
        wire_map = ir.data_qubits
    else:
        raise ValueError(
            f"Observable num_qubits={pham.num_qubits} matches neither total qubits ({n}) nor data qubits ({ir.num_data_qubits})."
        )

    unitary_insts = [inst for inst in ir.instructions if inst.name not in ("measure", "reset", "barrier")]
    angles_per_gate, jacs_per_gate = _compile_gate_parameter_jacobians(unitary_insts, names, bindings)

    # Forward statevector evolution (accelerated in Rust when 1Q/2Q)
    bound_ir = ir.bind_parameters(bindings)
    psi = _prepare_initial_statevector(n, initial_state, endianness=endianness)
    if all(len(inst.qubits) in (1, 2) for inst in unitary_insts):
        from tqg.native_accel import statevector_evolve_fast

        # Evolve without global_phase first so reverse uncomputation matches gate-by-gate
        no_gp_ir = QuantumIRCircuit(n, bound_ir.instructions, global_phase=0.0)
        psi_end = statevector_evolve_fast(no_gp_ir, initial_state=psi)
    else:
        psi_end = psi.copy()
        for inst, angs in zip(unitary_insts, angles_per_gate):
            psi_end = _apply_local_op(psi_end, n, inst.qubits, _gate_unitary_local(inst.name, angs))

    def _reverse_adjoint_for_operator(op_ket_fn: Callable[[np.ndarray], np.ndarray]) -> tuple[float, np.ndarray]:
        ket = psi_end.copy()
        lam = op_ket_fn(ket)
        exp_val = float(np.real(np.vdot(ket, lam)))
        grad_vec = np.zeros(p_dim, dtype=np.float64)
        if p_dim == 0:
            return exp_val, grad_vec

        for idx in range(len(unitary_insts) - 1, -1, -1):
            inst = unitary_insts[idx]
            angs = angles_per_gate[idx]
            jac = jacs_per_gate[idx]
            u_gate = _gate_unitary_local(inst.name, angs)
            u_dag = u_gate.conj().T

            # Step ket backwards before gate idx: |psi_{k-1}> = G_k^\dagger |psi_k>
            ket = _apply_local_op(ket, n, inst.qubits, u_dag)

            if jac.size > 0 and np.any(jac):
                d_mats = _gate_param_derivatives_local(inst.name, angs)
                for m_i, d_mat in enumerate(d_mats):
                    if np.any(jac[m_i]):
                        d_ket = _apply_local_op(ket, n, inst.qubits, d_mat)
                        dc_dalpha = 2.0 * float(np.real(np.vdot(lam, d_ket)))
                        grad_vec += dc_dalpha * jac[m_i]

            # Step costate backwards: |lambda_{k-1}> = G_k^\dagger |lambda_k>
            lam = _apply_local_op(lam, n, inst.qubits, u_dag)

        return exp_val, grad_vec

    anc_qs = ir.ancilla_contract.ancilla_qubits
    post_bits = ir.ancilla_contract.post_select_state
    if anc_qs and post_bits is not None:
        # Exact quotient rule for ancilla post-selection: <O>_ps = <psi| Pi_anc O Pi_anc |psi> / <psi| Pi_anc |psi>
        proj_mask = np.ones(1 << n, dtype=np.float64)
        indices = np.arange(1 << n)
        for bit_pos, ch in zip(anc_qs, post_bits):
            target_b = 1 if ch == "1" else 0
            wire_bit = (indices >> (n - 1 - bit_pos)) & 1
            proj_mask *= (wire_bit == target_b).astype(np.float64)

        num_val, num_grad = _reverse_adjoint_for_operator(
            lambda v: proj_mask * _apply_pauli_hamiltonian_ket(proj_mask * v, pham, n, wire_map)
        )
        den_val, den_grad = _reverse_adjoint_for_operator(lambda v: proj_mask * v)
        denom = max(den_val, 1e-30)
        val = num_val / denom
        grad = (num_grad * denom - num_val * den_grad) / (denom * denom)
        return float(val), grad

    return _reverse_adjoint_for_operator(lambda v: _apply_pauli_hamiltonian_ket(v, pham, n, wire_map))


def compute_fubini_study_metric(
    target: CompiledSubroutine | QuantumIRCircuit,
    params: dict[str, float] | Sequence[float] | np.ndarray,
    *,
    parameter_names: Sequence[str] | None = None,
    initial_state: np.ndarray | str | None = None,
    endianness: str = "big",
    regularization: float = 0.0,
) -> np.ndarray:
    """Compute the exact $P \\times P$ Quantum Natural Gradient (QNG) Fubini–Study metric tensor:

    $$g_{ij}(\\boldsymbol{\\theta}) = \\operatorname{Re}\\left[\\langle \\partial_i \\psi | \\partial_j \\psi \\rangle - \\langle \\partial_i \\psi | \\psi \\rangle \\langle \\psi | \\partial_j \\psi \\rangle\\right]$$
    """
    ir, _ = _coerce_ir_and_subroutine(target)
    names, _, bindings = resolve_parameter_bindings(ir, params, parameter_names)
    p_dim = len(names)
    if p_dim == 0:
        return np.zeros((0, 0), dtype=np.float64)

    n = ir.num_qubits
    unitary_insts = [inst for inst in ir.instructions if inst.name not in ("measure", "reset", "barrier")]
    angles_per_gate, jacs_per_gate = _compile_gate_parameter_jacobians(unitary_insts, names, bindings)

    psi = _prepare_initial_statevector(n, initial_state, endianness=endianness)
    tangents = [np.zeros(1 << n, dtype=np.complex128) for _ in range(p_dim)]

    for inst, angs, jac in zip(unitary_insts, angles_per_gate, jacs_per_gate):
        u_gate = _gate_unitary_local(inst.name, angs)
        for j in range(p_dim):
            if np.any(tangents[j]):
                tangents[j] = _apply_local_op(tangents[j], n, inst.qubits, u_gate)

        if jac.size > 0 and np.any(jac):
            d_mats = _gate_param_derivatives_local(inst.name, angs)
            for m_i, d_mat in enumerate(d_mats):
                if np.any(jac[m_i]):
                    d_psi = _apply_local_op(psi, n, inst.qubits, d_mat)
                    for j in range(p_dim):
                        c_mj = jac[m_i, j]
                        if c_mj != 0.0:
                            tangents[j] = tangents[j] + c_mj * d_psi

        psi = _apply_local_op(psi, n, inst.qubits, u_gate)

    t_mat = np.column_stack(tangents)  # shape (2^n, P)
    gram = t_mat.conj().T @ t_mat      # <d_i psi | d_j psi>
    beta = t_mat.conj().T @ psi        # <d_i psi | psi>
    metric = np.real(gram - np.outer(beta, beta.conj()))
    metric = 0.5 * (metric + metric.T)
    if regularization > 0.0:
        metric = metric + float(regularization) * np.eye(p_dim, dtype=np.float64)
    return metric


# ============================================================================
# 2. Cross-SDK & Hardware Parameter-Shift + Two-Perturbation SPSA Gradients
# ============================================================================

_FOUR_TERM_GATES = {"crx", "cry", "crz"}
_C1_4TERM = (math.sqrt(2.0) + 1.0) / (4.0 * math.sqrt(2.0))
_C2_4TERM = (math.sqrt(2.0) - 1.0) / (4.0 * math.sqrt(2.0))


def _execute_bound_subroutine_expectation(
    sub: CompiledSubroutine,
    observable: Any,
    *,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
) -> float:
    plat = platform or PlatformConfig(
        provider="cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator",
        mode="statevector",
    )
    cfg = TQGConfig(
        algorithm=sub.algorithm_slug if sub.algorithm_slug in ("simulating_quantum_hamiltonian_dynamics",) else "simulating_quantum_hamiltonian_dynamics",
        name=sub.name,
        language=LanguageConfig(
            source_language=sub.source_language,
            target_language=target_language,
            endianness=endianness,  # type: ignore[arg-type]
        ),
        parameters={"initial_state": initial_state, "observables": [observable]},
        platform=plat,
    )
    res = ExecutionEngine().execute(sub, cfg)
    if not res.expectation_values:
        raise RuntimeError(f"Execution backend '{res.executed_language}' returned no expectation values.")
    return float(res.expectation_values[0])


def generate_parameter_shift_batch(
    target: CompiledSubroutine | QuantumIRCircuit,
    params: dict[str, float] | Sequence[float] | np.ndarray,
    *,
    parameter_names: Sequence[str] | None = None,
) -> tuple[CompiledSubroutine, list[tuple[int, float, CompiledSubroutine]]]:
    """Generate exact parameter-shifted `CompiledSubroutine` instances `(param_idx, weight, shifted_sub)`.

    Handles shared symbolic `sympy` gate expressions via chain-rule accumulation and automatically
    applies the exact 2-term shift ($\\pm \\pi/2$) for `{rx, ry, rz, p, u, cp}` and the exact 4-term
    shift ($\\pm \\pi/2, \\pm 3\\pi/2$) for 3-eigenvalue controlled gates `{crx, cry, crz}`.
    """
    ir, base_sub = _coerce_ir_and_subroutine(target)
    names, _, bindings = resolve_parameter_bindings(ir, params, parameter_names)
    bound_base = base_sub.bind_parameters(bindings)
    if not names:
        return bound_base, []

    # Map instructions while preserving non-unitary ops in place
    insts = bound_base.ir.instructions
    orig_insts = ir.instructions
    _, jacs = _compile_gate_parameter_jacobians(orig_insts, names, bindings)

    shifted_items: list[tuple[int, float, CompiledSubroutine]] = []

    def _make_shifted_sub(inst_idx: int, param_slot: int, delta_angle: float, tag: str) -> CompiledSubroutine:
        new_insts = list(insts)
        target_inst = new_insts[inst_idx]
        new_params = list(target_inst.params)
        new_params[param_slot] = float(new_params[param_slot]) + delta_angle
        new_insts[inst_idx] = QuantumInstruction(
            name=target_inst.name,
            qubits=target_inst.qubits,
            params=tuple(new_params),
            clbits=target_inst.clbits,
        )
        s_ir = QuantumIRCircuit(
            num_qubits=bound_base.ir.num_qubits,
            instructions=new_insts,
            global_phase=bound_base.ir.global_phase,
            num_clbits=bound_base.ir.num_clbits,
            data_qubits=bound_base.ir.data_qubits,
            ancilla_contract=bound_base.ir.ancilla_contract,
            name=f"{bound_base.name}_{tag}",
            metadata=dict(bound_base.ir.metadata),
        )
        return CompiledSubroutine(
            name=s_ir.name,
            algorithm_slug=base_sub.algorithm_slug,
            source_language=base_sub.source_language,
            ir=s_ir,
            language_config=base_sub.language_config,
            compilation_config=base_sub.compilation_config,
        )

    half_pi = 0.5 * math.pi
    three_half_pi = 1.5 * math.pi

    for k_idx, (inst, jac) in enumerate(zip(orig_insts, jacs)):
        if jac.size == 0 or not np.any(jac):
            continue
        for m_slot in range(len(inst.params)):
            row = jac[m_slot]
            if not np.any(row):
                continue
            if inst.name in _FOUR_TERM_GATES:
                shifts = [
                    (+half_pi, +_C1_4TERM, f"g{k_idx}p{m_slot}_pp1"),
                    (-half_pi, -_C1_4TERM, f"g{k_idx}p{m_slot}_pm1"),
                    (+three_half_pi, -_C2_4TERM, f"g{k_idx}p{m_slot}_pp3"),
                    (-three_half_pi, +_C2_4TERM, f"g{k_idx}p{m_slot}_pm3"),
                ]
            else:
                shifts = [
                    (+half_pi, +0.5, f"g{k_idx}p{m_slot}_plus"),
                    (-half_pi, -0.5, f"g{k_idx}p{m_slot}_minus"),
                ]
            built = [(w_s, _make_shifted_sub(k_idx, m_slot, d_ang, lbl)) for d_ang, w_s, lbl in shifts]
            for p_j, chain_factor in enumerate(row):
                if abs(chain_factor) > 1e-16:
                    for w_s, s_sub in built:
                        shifted_items.append((p_j, float(chain_factor * w_s), s_sub))

    return bound_base, shifted_items


def parameter_shift_value_and_grad(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    params: dict[str, float] | Sequence[float] | np.ndarray,
    *,
    parameter_names: Sequence[str] | None = None,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
) -> tuple[float, np.ndarray]:
    """Evaluate expectation value and exact parameter-shift gradient across any SDK or noisy backend."""
    ir, _ = _coerce_ir_and_subroutine(target)
    names, _, _ = resolve_parameter_bindings(ir, params, parameter_names)
    bound_base, batch = generate_parameter_shift_batch(target, params, parameter_names=names)

    base_val = _execute_bound_subroutine_expectation(
        bound_base,
        observable,
        target_language=target_language,
        platform=platform,
        initial_state=initial_state,
        endianness=endianness,
    )
    grad = np.zeros(len(names), dtype=np.float64)
    # Cache identical shifted subroutine evaluations when parameters share a gate
    eval_cache: dict[int, float] = {}
    for p_idx, weight, s_sub in batch:
        key = id(s_sub)
        if key not in eval_cache:
            eval_cache[key] = _execute_bound_subroutine_expectation(
                s_sub,
                observable,
                target_language=target_language,
                platform=platform,
                initial_state=initial_state,
                endianness=endianness,
            )
        grad[p_idx] += weight * eval_cache[key]
    return base_val, grad


def spsa_value_and_grad(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    params: dict[str, float] | Sequence[float] | np.ndarray,
    *,
    parameter_names: Sequence[str] | None = None,
    perturbation: float = 0.05,
    spsa_samples: int = 1,
    seed: int = 42,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
) -> tuple[float, np.ndarray]:
    """Two-perturbation Simultaneous Perturbation Stochastic Approximation (`SPSA`) gradient."""
    ir, base_sub = _coerce_ir_and_subroutine(target)
    names, theta, bindings = resolve_parameter_bindings(ir, params, parameter_names)
    p_dim = len(names)
    bound_base = base_sub.bind_parameters(bindings)
    base_val = _execute_bound_subroutine_expectation(
        bound_base,
        observable,
        target_language=target_language,
        platform=platform,
        initial_state=initial_state,
        endianness=endianness,
    )
    if p_dim == 0:
        return base_val, np.zeros(0, dtype=np.float64)

    rng = np.random.default_rng(seed)
    eps = float(perturbation)
    grad_acc = np.zeros(p_dim, dtype=np.float64)
    n_samp = max(1, int(spsa_samples))

    for _ in range(n_samp):
        delta = rng.choice(np.array([-1.0, 1.0]), size=p_dim)
        bind_plus = {nm: float(theta[i] + eps * delta[i]) for i, nm in enumerate(names)}
        bind_minus = {nm: float(theta[i] - eps * delta[i]) for i, nm in enumerate(names)}

        val_p = _execute_bound_subroutine_expectation(
            base_sub.bind_parameters(bind_plus),
            observable,
            target_language=target_language,
            platform=platform,
            initial_state=initial_state,
            endianness=endianness,
        )
        val_m = _execute_bound_subroutine_expectation(
            base_sub.bind_parameters(bind_minus),
            observable,
            target_language=target_language,
            platform=platform,
            initial_state=initial_state,
            endianness=endianness,
        )
        grad_acc += ((val_p - val_m) / (2.0 * eps)) / delta

    return base_val, grad_acc / float(n_samp)


# ============================================================================
# 3. Differentiable Non-Qubit Paradigms (Gaussian CV & Heterogeneous Qudits)
# ============================================================================


@dataclass
class ParameterizedGaussianCVProgram:
    """Differentiable $M$-mode Gaussian photonic program with exact $2M \\times 2M$ symplectic chain rule."""

    num_modes: int
    num_parameters: int
    ops: list[tuple[str, tuple[int, ...], tuple[int | None, ...], tuple[float, ...]]] = field(default_factory=list)

    def squeeze(self, mode: int, r_param: int | None = None, *, r_const: float = 0.0, phi_param: int | None = None, phi_const: float = 0.0) -> None:
        self.ops.append(("squeeze", (int(mode),), (r_param, phi_param), (float(r_const), float(phi_const))))

    def phase_shift(self, mode: int, theta_param: int | None = None, *, theta_const: float = 0.0) -> None:
        self.ops.append(("phase_shift", (int(mode),), (theta_param,), (float(theta_const),)))

    def beamsplitter(
        self,
        mode_a: int,
        mode_b: int,
        theta_param: int | None = None,
        *,
        theta_const: float = 0.25 * math.pi,
        phi_param: int | None = None,
        phi_const: float = 0.0,
    ) -> None:
        self.ops.append(
            ("beamsplitter", (int(mode_a), int(mode_b)), (theta_param, phi_param), (float(theta_const), float(phi_const)))
        )

    def displace(
        self,
        mode: int,
        re_param: int | None = None,
        im_param: int | None = None,
        *,
        re_const: float = 0.0,
        im_const: float = 0.0,
    ) -> None:
        self.ops.append(("displace", (int(mode),), (re_param, im_param), (float(re_const), float(im_const))))

    def build_program(self, params: Sequence[float] | np.ndarray) -> GaussianCVProgram:
        theta = np.asarray(params, dtype=np.float64).ravel()
        cv = GaussianCVProgram(self.num_modes)
        for kind, modes, p_idxs, consts in self.ops:
            if kind == "squeeze":
                r = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                ph = float(theta[p_idxs[1]]) if p_idxs[1] is not None else consts[1]
                cv.squeeze(modes[0], r, ph)
            elif kind == "phase_shift":
                ang = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                cv.phase_shift(modes[0], ang)
            elif kind == "beamsplitter":
                th = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                ph = float(theta[p_idxs[1]]) if p_idxs[1] is not None else consts[1]
                cv.beamsplitter(modes[0], modes[1], th, ph)
            elif kind == "displace":
                re_v = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                im_v = float(theta[p_idxs[1]]) if p_idxs[1] is not None else consts[1]
                cv.displace(modes[0], complex(re_v, im_v))
        return cv

    def value_and_grad(
        self,
        params: Sequence[float] | np.ndarray,
        *,
        photon_number_weights: Sequence[float] | None = None,
        linear_quadrature_weights: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute exact observable expectation and gradient via $2M \\times 2M$ symplectic tangent propagation."""
        theta = np.asarray(params, dtype=np.float64).ravel()
        if theta.shape[0] != self.num_parameters:
            raise ValueError(f"Expected {self.num_parameters} CV parameters, got {theta.shape[0]}.")

        dim = 2 * self.num_modes
        p_dim = self.num_parameters
        mean = np.zeros(dim, dtype=np.float64)
        cov = np.eye(dim, dtype=np.float64)
        d_mean = np.zeros((p_dim, dim), dtype=np.float64)
        d_cov = np.zeros((p_dim, dim, dim), dtype=np.float64)

        for kind, modes, p_idxs, consts in self.ops:
            if kind == "displace":
                m0 = modes[0]
                re_v = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                im_v = float(theta[p_idxs[1]]) if p_idxs[1] is not None else consts[1]
                mean[2 * m0] += 2.0 * re_v
                mean[2 * m0 + 1] += 2.0 * im_v
                if p_idxs[0] is not None:
                    d_mean[p_idxs[0], 2 * m0] += 2.0
                if p_idxs[1] is not None:
                    d_mean[p_idxs[1], 2 * m0 + 1] += 2.0
                continue

            s_mat = np.eye(dim, dtype=np.float64)
            ds_list: list[tuple[int, np.ndarray]] = []

            if kind == "phase_shift":
                m0 = modes[0]
                ang = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                ct, st = math.cos(ang), math.sin(ang)
                s_mat[2 * m0 : 2 * m0 + 2, 2 * m0 : 2 * m0 + 2] = np.array([[ct, st], [-st, ct]])
                if p_idxs[0] is not None:
                    ds = np.zeros((dim, dim), dtype=np.float64)
                    ds[2 * m0 : 2 * m0 + 2, 2 * m0 : 2 * m0 + 2] = np.array([[-st, ct], [-ct, -st]])
                    ds_list.append((p_idxs[0], ds))

            elif kind == "squeeze":
                m0 = modes[0]
                r = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                ph = float(theta[p_idxs[1]]) if p_idxs[1] is not None else consts[1]
                ch, sh = math.cosh(r), math.sinh(r)
                cp, sp_v = math.cos(ph), math.sin(ph)
                s_mat[2 * m0 : 2 * m0 + 2, 2 * m0 : 2 * m0 + 2] = np.array(
                    [[ch - sh * cp, -sh * sp_v], [-sh * sp_v, ch + sh * cp]]
                )
                if p_idxs[0] is not None:
                    ds_r = np.zeros((dim, dim), dtype=np.float64)
                    ds_r[2 * m0 : 2 * m0 + 2, 2 * m0 : 2 * m0 + 2] = np.array(
                        [[sh - ch * cp, -ch * sp_v], [-ch * sp_v, sh + ch * cp]]
                    )
                    ds_list.append((p_idxs[0], ds_r))
                if p_idxs[1] is not None:
                    ds_p = np.zeros((dim, dim), dtype=np.float64)
                    ds_p[2 * m0 : 2 * m0 + 2, 2 * m0 : 2 * m0 + 2] = np.array(
                        [[sh * sp_v, -sh * cp], [-sh * cp, -sh * sp_v]]
                    )
                    ds_list.append((p_idxs[1], ds_p))

            elif kind == "beamsplitter":
                ma, mb = modes
                th = float(theta[p_idxs[0]]) if p_idxs[0] is not None else consts[0]
                ph = float(theta[p_idxs[1]]) if p_idxs[1] is not None else consts[1]
                ct, st = math.cos(th), math.sin(th)
                cp, sp_v = math.cos(ph), math.sin(ph)
                ia, ib = 2 * ma, 2 * mb
                rot_p = np.array([[cp, sp_v], [-sp_v, cp]])
                s_mat[ia : ia + 2, ia : ia + 2] = ct * np.eye(2)
                s_mat[ib : ib + 2, ib : ib + 2] = ct * np.eye(2)
                s_mat[ia : ia + 2, ib : ib + 2] = -st * rot_p.T
                s_mat[ib : ib + 2, ia : ia + 2] = st * rot_p

                if p_idxs[0] is not None:
                    ds_t = np.zeros((dim, dim), dtype=np.float64)
                    ds_t[ia : ia + 2, ia : ia + 2] = -st * np.eye(2)
                    ds_t[ib : ib + 2, ib : ib + 2] = -st * np.eye(2)
                    ds_t[ia : ia + 2, ib : ib + 2] = -ct * rot_p.T
                    ds_t[ib : ib + 2, ia : ia + 2] = ct * rot_p
                    ds_list.append((p_idxs[0], ds_t))
                if p_idxs[1] is not None:
                    drot_p = np.array([[-sp_v, cp], [-cp, -sp_v]])
                    ds_p = np.zeros((dim, dim), dtype=np.float64)
                    ds_p[ia : ia + 2, ib : ib + 2] = -st * drot_p.T
                    ds_p[ib : ib + 2, ia : ia + 2] = st * drot_p
                    ds_list.append((p_idxs[1], ds_p))

            # Propagate existing parameter tangents through s_mat
            for j in range(p_dim):
                d_mean[j] = s_mat @ d_mean[j]
                d_cov[j] = s_mat @ d_cov[j] @ s_mat.T
            # Add local gate derivatives dS * mean and dS * cov * S^T + S * cov * dS^T
            s_cov_t = (s_mat @ cov).T  # cov^T @ S^T = cov @ S^T
            for p_idx, ds in ds_list:
                d_mean[p_idx] += ds @ mean
                term = ds @ s_cov_t
                d_cov[p_idx] += term + term.T

            mean = s_mat @ mean
            cov = s_mat @ cov @ s_mat.T

        w_modes = (
            np.asarray(photon_number_weights, dtype=np.float64)
            if photon_number_weights is not None
            else np.ones(self.num_modes, dtype=np.float64)
        )
        val = 0.0
        grad = np.zeros(p_dim, dtype=np.float64)
        for m_i in range(self.num_modes):
            wm = float(w_modes[m_i])
            if wm == 0.0:
                continue
            q_i, p_i = 2 * m_i, 2 * m_i + 1
            n_m = 0.25 * (cov[q_i, q_i] + cov[p_i, p_i] + mean[q_i] ** 2 + mean[p_i] ** 2) - 0.5
            val += wm * n_m
            grad += wm * 0.25 * (
                d_cov[:, q_i, q_i]
                + d_cov[:, p_i, p_i]
                + 2.0 * mean[q_i] * d_mean[:, q_i]
                + 2.0 * mean[p_i] * d_mean[:, p_i]
            )

        if linear_quadrature_weights is not None:
            lw = np.asarray(linear_quadrature_weights, dtype=np.float64).ravel()
            val += float(lw @ mean)
            grad += d_mean @ lw

        return float(val), grad


@dataclass
class ParameterizedQuditCircuit:
    """Differentiable heterogeneous qudit circuit ($\\bigotimes_k \\mathbb{C}^{d_k}$) supporting analytic
    reverse-mode adjoint gradients through `qudit_givens_rotation` and Hamiltonian evolutions.
    """

    dims: tuple[int, ...]
    num_parameters: int
    ops: list[dict[str, Any]] = field(default_factory=list)

    def append_fixed(self, unitary: np.ndarray, wires: Sequence[int]) -> None:
        self.ops.append({"kind": "fixed", "wires": tuple(int(w) for w in wires), "unitary": np.asarray(unitary, dtype=np.complex128)})

    def append_givens_rotation(
        self,
        wire: int,
        level_a: int,
        level_b: int,
        theta_param: int | None = None,
        *,
        theta_const: float = 0.0,
        phi_param: int | None = None,
        phi_const: float = 0.0,
    ) -> None:
        self.ops.append(
            {
                "kind": "givens",
                "wires": (int(wire),),
                "level_a": int(level_a),
                "level_b": int(level_b),
                "theta_param": theta_param,
                "theta_const": float(theta_const),
                "phi_param": phi_param,
                "phi_const": float(phi_const),
            }
        )

    def append_hamiltonian_evolution(
        self,
        h_matrix: np.ndarray,
        time_param: int,
        wires: Sequence[int],
    ) -> None:
        self.ops.append(
            {
                "kind": "ham_evol",
                "wires": tuple(int(w) for w in wires),
                "h_matrix": np.asarray(h_matrix, dtype=np.complex128),
                "time_param": int(time_param),
            }
        )

    def build_circuit(self, params: Sequence[float] | np.ndarray) -> QuditCircuit:
        theta = np.asarray(params, dtype=np.float64).ravel()
        qc = QuditCircuit(dims=self.dims)
        for spec in self.ops:
            if spec["kind"] == "fixed":
                qc.append(spec["unitary"], spec["wires"])
            elif spec["kind"] == "givens":
                w = spec["wires"][0]
                d = self.dims[w]
                th = float(theta[spec["theta_param"]]) if spec["theta_param"] is not None else spec["theta_const"]
                ph = float(theta[spec["phi_param"]]) if spec["phi_param"] is not None else spec["phi_const"]
                qc.append(qudit_givens_rotation(d, spec["level_a"], spec["level_b"], th, ph), [w])
            elif spec["kind"] == "ham_evol":
                t_val = float(theta[spec["time_param"]])
                qc.append_hamiltonian_evolution(spec["h_matrix"], t_val, spec["wires"])
        return qc

    def _apply_qudit_op(self, psi: np.ndarray, wires: tuple[int, ...], mat: np.ndarray) -> np.ndarray:
        n = len(self.dims)
        k = len(wires)
        sub_dims = [self.dims[w] for w in wires]
        tensor = psi.reshape(self.dims)
        op_t = mat.reshape(sub_dims + sub_dims)
        contracted = np.tensordot(op_t, tensor, axes=(list(range(k, 2 * k)), list(wires)))
        curr_axes = list(wires) + [ax for ax in range(n) if ax not in wires]
        return np.transpose(contracted, np.argsort(curr_axes)).reshape(-1)

    def value_and_grad(
        self,
        params: Sequence[float] | np.ndarray,
        observable_matrix: np.ndarray,
        *,
        initial_levels: Sequence[int] | np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute exact reverse-mode adjoint gradient on heterogeneous qudit circuit."""
        theta = np.asarray(params, dtype=np.float64).ravel()
        if theta.shape[0] != self.num_parameters:
            raise ValueError(f"Expected {self.num_parameters} qudit parameters, got {theta.shape[0]}.")

        qc = self.build_circuit(theta)
        ket = qc.simulate(initial_levels=initial_levels)
        obs = np.asarray(observable_matrix, dtype=np.complex128)
        lam = obs @ ket
        val = float(np.real(np.vdot(ket, lam)))
        grad = np.zeros(self.num_parameters, dtype=np.float64)

        for spec in reversed(self.ops):
            ws = spec["wires"]
            if spec["kind"] == "fixed":
                u_mat = spec["unitary"]
                ket = self._apply_qudit_op(ket, ws, u_mat.conj().T)
                lam = self._apply_qudit_op(lam, ws, u_mat.conj().T)
            elif spec["kind"] == "givens":
                w = ws[0]
                d = self.dims[w]
                la, lb = spec["level_a"], spec["level_b"]
                th = float(theta[spec["theta_param"]]) if spec["theta_param"] is not None else spec["theta_const"]
                ph = float(theta[spec["phi_param"]]) if spec["phi_param"] is not None else spec["phi_const"]
                u_mat = qudit_givens_rotation(d, la, lb, th, ph)
                ket = self._apply_qudit_op(ket, ws, u_mat.conj().T)

                c, s = math.cos(0.5 * th), math.sin(0.5 * th)
                if spec["theta_param"] is not None:
                    du_dth = np.zeros((d, d), dtype=np.complex128)
                    du_dth[la, la] = -0.5 * s
                    du_dth[la, lb] = -0.5 * np.exp(-1.0j * ph) * c
                    du_dth[lb, la] = 0.5 * np.exp(1.0j * ph) * c
                    du_dth[lb, lb] = -0.5 * s
                    dk = self._apply_qudit_op(ket, ws, du_dth)
                    grad[spec["theta_param"]] += 2.0 * float(np.real(np.vdot(lam, dk)))
                if spec["phi_param"] is not None:
                    du_dph = np.zeros((d, d), dtype=np.complex128)
                    du_dph[la, lb] = 1.0j * np.exp(-1.0j * ph) * s
                    du_dph[lb, la] = 1.0j * np.exp(1.0j * ph) * s
                    dk = self._apply_qudit_op(ket, ws, du_dph)
                    grad[spec["phi_param"]] += 2.0 * float(np.real(np.vdot(lam, dk)))

                lam = self._apply_qudit_op(lam, ws, u_mat.conj().T)
            elif spec["kind"] == "ham_evol":
                t_val = float(theta[spec["time_param"]])
                h_mat = spec["h_matrix"]
                u_mat = scipy.linalg.expm(-1.0j * h_mat * t_val)
                ket = self._apply_qudit_op(ket, ws, u_mat.conj().T)
                # d/dt exp(-i H t) = (-i H) U(t) = U(t) (-i H) since H commutes with exp(-i H t)
                du_dt = (-1.0j * h_mat) @ u_mat
                dk = self._apply_qudit_op(ket, ws, du_dt)
                grad[spec["time_param"]] += 2.0 * float(np.real(np.vdot(lam, dk)))
                lam = self._apply_qudit_op(lam, ws, u_mat.conj().T)

        return val, grad


# ============================================================================
# Unified Dispatcher, Optimizers & PyTorch / JAX Custom-VJP Wrappers
# ============================================================================


def value_and_grad(
    target: CompiledSubroutine | QuantumIRCircuit | ParameterizedQuditCircuit | ParameterizedGaussianCVProgram,
    observable: Any = None,
    params: dict[str, float] | Sequence[float] | np.ndarray = (),
    *,
    method: Literal["adjoint", "parameter_shift", "spsa"] = "adjoint",
    parameter_names: Sequence[str] | None = None,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
    spsa_perturbation: float = 0.05,
    spsa_samples: int = 1,
    seed: int = 42,
) -> tuple[float, np.ndarray]:
    """Unified automatic differentiation entrypoint across all TQG circuit & paradigm abstractions."""
    if isinstance(target, ParameterizedGaussianCVProgram):
        weights = observable if isinstance(observable, Sequence) else None
        return target.value_and_grad(params, photon_number_weights=weights)  # type: ignore[arg-type]
    if isinstance(target, ParameterizedQuditCircuit):
        return target.value_and_grad(params, observable, initial_levels=initial_state)  # type: ignore[arg-type]

    if method == "adjoint":
        return adjoint_value_and_grad(
            target,
            observable,
            params,
            parameter_names=parameter_names,
            initial_state=initial_state,
            endianness=endianness,
        )
    if method == "parameter_shift":
        return parameter_shift_value_and_grad(
            target,
            observable,
            params,
            parameter_names=parameter_names,
            target_language=target_language,
            platform=platform,
            initial_state=initial_state,
            endianness=endianness,
        )
    if method == "spsa":
        return spsa_value_and_grad(
            target,
            observable,
            params,
            parameter_names=parameter_names,
            perturbation=spsa_perturbation,
            spsa_samples=spsa_samples,
            seed=seed,
            target_language=target_language,
            platform=platform,
            initial_state=initial_state,
            endianness=endianness,
        )
    raise ValueError(f"Unknown differentiation method '{method}'; expected 'adjoint', 'parameter_shift', or 'spsa'.")


class AdamOptimizer:
    """Pure-NumPy bias-corrected Adam optimizer for variational quantum subroutines."""

    def __init__(
        self,
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self._m: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._step = 0

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        theta = np.asarray(params, dtype=np.float64).copy()
        g = np.asarray(grad, dtype=np.float64)
        if self._m is None or self._v is None:
            self._m = np.zeros_like(theta)
            self._v = np.zeros_like(theta)
        self._step += 1
        self._m = self.beta1 * self._m + (1.0 - self.beta1) * g
        self._v = self.beta2 * self._v + (1.0 - self.beta2) * (g * g)
        m_hat = self._m / (1.0 - self.beta1**self._step)
        v_hat = self._v / (1.0 - self.beta2**self._step)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class QuantumNaturalGradientOptimizer:
    """Pure-NumPy Quantum Natural Gradient (QNG) optimizer preconditioned by the regularized
    Fubini–Study metric tensor $(g(\\boldsymbol{\\theta}) + \\lambda I)^{-1} \\nabla C(\\boldsymbol{\\theta})$.
    """

    def __init__(self, lr: float = 0.1, regularization: float = 1e-3) -> None:
        self.lr = float(lr)
        self.regularization = float(regularization)

    def step(self, params: np.ndarray, grad: np.ndarray, metric_tensor: np.ndarray) -> np.ndarray:
        theta = np.asarray(params, dtype=np.float64).copy()
        g = np.asarray(grad, dtype=np.float64)
        p_dim = theta.shape[0]
        reg_metric = np.asarray(metric_tensor, dtype=np.float64) + self.regularization * np.eye(p_dim)
        nat_grad = scipy.linalg.solve(reg_metric, g, assume_a="pos")
        return theta - self.lr * nat_grad


@dataclass
class VariationalOptimizationResult:
    """Summary artifact returned by `optimize_variational_subroutine`."""

    initial_value: float
    optimal_value: float
    optimal_parameters: np.ndarray
    parameter_names: tuple[str, ...]
    optimal_bindings: dict[str, float]
    bound_subroutine: CompiledSubroutine
    value_history: list[float]
    grad_norm_history: list[float]
    iterations: int
    optimizer_used: str
    diff_method: str


def optimize_variational_subroutine(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    initial_params: dict[str, float] | Sequence[float] | np.ndarray | None = None,
    *,
    optimizer: Literal["adam", "qng", "gd"] = "qng",
    diff_method: Literal["adjoint", "parameter_shift", "spsa"] = "adjoint",
    max_iters: int = 60,
    lr: float = 0.12,
    qng_regularization: float = 1e-3,
    grad_tol: float = 1e-6,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
    seed: int = 42,
) -> VariationalOptimizationResult:
    """Optimize a parameterized TQG subroutine to minimize $\\langle \\psi(\\boldsymbol{\\theta}) | \\hat{O} | \\psi(\\boldsymbol{\\theta}) \\rangle$."""
    ir, base_sub = _coerce_ir_and_subroutine(target)
    names = ir.free_parameters
    if initial_params is None:
        rng = np.random.default_rng(seed)
        theta = rng.uniform(-0.2, 0.2, size=len(names))
    else:
        names, theta, _ = resolve_parameter_bindings(ir, initial_params)

    adam = AdamOptimizer(lr=lr)
    qng = QuantumNaturalGradientOptimizer(lr=lr, regularization=qng_regularization)

    val_hist: list[float] = []
    gnorm_hist: list[float] = []
    best_val = float("inf")
    best_theta = theta.copy()

    for step_idx in range(max_iters):
        val, grad = value_and_grad(
            base_sub,
            observable,
            theta,
            method=diff_method,
            parameter_names=names,
            target_language=target_language,
            platform=platform,
            initial_state=initial_state,
            endianness=endianness,
            seed=seed + step_idx,
        )
        gnorm = float(np.linalg.norm(grad))
        val_hist.append(val)
        gnorm_hist.append(gnorm)
        if val < best_val:
            best_val = val
            best_theta = theta.copy()
        if gnorm <= grad_tol:
            break

        if optimizer == "qng":
            g_mat = compute_fubini_study_metric(
                base_sub, theta, parameter_names=names, initial_state=initial_state, endianness=endianness
            )
            theta = qng.step(theta, grad, g_mat)
        elif optimizer == "adam":
            theta = adam.step(theta, grad)
        elif optimizer == "gd":
            theta = theta - lr * grad
        else:
            raise ValueError(f"Unsupported optimizer '{optimizer}'; choose 'qng', 'adam', or 'gd'.")

    final_val, final_grad = value_and_grad(
        base_sub,
        observable,
        theta,
        method=diff_method,
        parameter_names=names,
        target_language=target_language,
        platform=platform,
        initial_state=initial_state,
        endianness=endianness,
        seed=seed + max_iters,
    )
    val_hist.append(final_val)
    gnorm_hist.append(float(np.linalg.norm(final_grad)))
    if final_val < best_val:
        best_val = final_val
        best_theta = theta.copy()

    opt_bindings = {nm: float(v) for nm, v in zip(names, best_theta)}
    return VariationalOptimizationResult(
        initial_value=float(val_hist[0]),
        optimal_value=float(best_val),
        optimal_parameters=best_theta,
        parameter_names=names,
        optimal_bindings=opt_bindings,
        bound_subroutine=base_sub.bind_parameters(opt_bindings),
        value_history=val_hist,
        grad_norm_history=gnorm_hist,
        iterations=len(val_hist) - 1,
        optimizer_used=optimizer,
        diff_method=diff_method,
    )


def build_custom_vjp_pair(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    *,
    method: Literal["adjoint", "parameter_shift", "spsa"] = "adjoint",
    parameter_names: Sequence[str] | None = None,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
) -> tuple[Callable[[np.ndarray], tuple[float, np.ndarray]], Callable[[np.ndarray, float], np.ndarray]]:
    """Construct `(fwd_fn, bwd_fn)` implementing an exact scalar Vector-Jacobian Product (VJP)."""

    def _fwd(theta_arr: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = value_and_grad(
            target,
            observable,
            theta_arr,
            method=method,
            parameter_names=parameter_names,
            target_language=target_language,
            platform=platform,
            initial_state=initial_state,
            endianness=endianness,
        )
        return val, grad

    def _bwd(saved_grad: np.ndarray, cotangent: float) -> np.ndarray:
        return float(cotangent) * np.asarray(saved_grad, dtype=np.float64)

    return _fwd, _bwd


def to_torch_function(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    *,
    method: Literal["adjoint", "parameter_shift", "spsa"] = "adjoint",
    parameter_names: Sequence[str] | None = None,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
) -> Callable[[Any], Any]:
    """Wrap a parameterized TQG subroutine as a differentiable `torch.autograd.Function` callable."""
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is not installed in the active environment.")
    import torch  # type: ignore[import-not-found]

    fwd_fn, bwd_fn = build_custom_vjp_pair(
        target,
        observable,
        method=method,
        parameter_names=parameter_names,
        target_language=target_language,
        platform=platform,
        initial_state=initial_state,
        endianness=endianness,
    )

    class _TQGSubroutineTorchFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, theta_tensor: Any) -> Any:  # type: ignore[override]
            theta_np = theta_tensor.detach().cpu().numpy().astype(np.float64)
            val, grad_np = fwd_fn(theta_np)
            ctx.saved_grad_np = grad_np
            ctx.input_dtype = theta_tensor.dtype
            ctx.input_device = theta_tensor.device
            return torch.tensor(val, dtype=theta_tensor.dtype, device=theta_tensor.device)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:  # type: ignore[override]
            cot = float(grad_output.detach().cpu().item())
            vjp = bwd_fn(ctx.saved_grad_np, cot)
            return torch.as_tensor(vjp, dtype=ctx.input_dtype, device=ctx.input_device)

    return _TQGSubroutineTorchFn.apply


def to_jax_callable(
    target: CompiledSubroutine | QuantumIRCircuit,
    observable: Any,
    *,
    method: Literal["adjoint", "parameter_shift", "spsa"] = "adjoint",
    parameter_names: Sequence[str] | None = None,
    target_language: str = "qiskit",
    platform: PlatformConfig | None = None,
    initial_state: Any = None,
    endianness: str = "big",
) -> Callable[[Any], Any]:
    """Wrap a parameterized TQG subroutine as a `@jax.custom_vjp` differentiable function."""
    if not HAS_JAX:
        raise ImportError("JAX (`jax`) is not installed in the active environment.")
    import jax  # type: ignore[import-not-found]
    import jax.numpy as jnp  # type: ignore[import-not-found]

    ir, _ = _coerce_ir_and_subroutine(target)
    names = tuple(parameter_names) if parameter_names is not None else ir.free_parameters
    p_dim = len(names)
    fwd_fn, _ = build_custom_vjp_pair(
        target,
        observable,
        method=method,
        parameter_names=names,
        target_language=target_language,
        platform=platform,
        initial_state=initial_state,
        endianness=endianness,
    )

    val_shape = jax.ShapeDtypeStruct((), jnp.float64)
    grad_shape = jax.ShapeDtypeStruct((p_dim,), jnp.float64)

    def _host_eval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v, g = fwd_fn(np.asarray(x, dtype=np.float64))
        return np.asarray(v, dtype=np.float64), np.asarray(g, dtype=np.float64)

    @jax.custom_vjp
    def _qfn(theta_jax: Any) -> Any:
        v, _ = jax.pure_callback(_host_eval, (val_shape, grad_shape), theta_jax)
        return v

    def _qfn_fwd(theta_jax: Any) -> tuple[Any, Any]:
        v, g = jax.pure_callback(_host_eval, (val_shape, grad_shape), theta_jax)
        return v, g

    def _qfn_bwd(res_grad: Any, cotangent: Any) -> tuple[Any]:
        return (cotangent * res_grad,)

    _qfn.defvjp(_qfn_fwd, _qfn_bwd)
    return _qfn


__all__ = [
    "HAS_TORCH",
    "HAS_JAX",
    "resolve_parameter_bindings",
    "adjoint_value_and_grad",
    "compute_fubini_study_metric",
    "generate_parameter_shift_batch",
    "parameter_shift_value_and_grad",
    "spsa_value_and_grad",
    "ParameterizedGaussianCVProgram",
    "ParameterizedQuditCircuit",
    "value_and_grad",
    "AdamOptimizer",
    "QuantumNaturalGradientOptimizer",
    "VariationalOptimizationResult",
    "optimize_variational_subroutine",
    "build_custom_vjp_pair",
    "to_torch_function",
    "to_jax_callable",
]
