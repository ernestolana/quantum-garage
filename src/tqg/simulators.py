"""High-Performance Classical Quantum Simulators (Item 15):
1. ``MPSSimulator`` (``provider="mps_simulator"``): SVD-truncated Matrix Product State tensor
   network simulator ($O(n \\chi^3)$) capable of simulating **30–60+ qubit** low-entanglement circuits.
2. ``StabilizerSimulator`` (``provider="stabilizer_simulator"``): Aaronson–Gottesman $\\mathbb{F}_2$
   binary symplectic tableau simulator capable of simulating **100+ qubit** Clifford circuits in milliseconds.
3. ``PauliPropagationSimulator`` (``provider="pauli_propagation"``): Sparse Heisenberg-picture
   Pauli backpropagation $U^\\dagger O U$ with weight and magnitude truncation for **25–50+ qubit** observables.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np

from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm, _PAULI_MATRICES
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry

_SWAP_MAT = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


def _gate_matrix_1q(name: str, params: Sequence[float]) -> np.ndarray:
    if name == "h":
        return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    if name in ("x", "y", "z"):
        return _PAULI_MATRICES[name.upper()].copy()
    if name == "s":
        return np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=complex)
    if name == "sdg":
        return np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=complex)
    if name == "t":
        return np.array([[1.0, 0.0], [0.0, np.exp(0.25j * math.pi)]], dtype=complex)
    if name == "tdg":
        return np.array([[1.0, 0.0], [0.0, np.exp(-0.25j * math.pi)]], dtype=complex)
    if name == "sx":
        return 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=complex)
    if name == "rx":
        c, s = math.cos(0.5 * params[0]), math.sin(0.5 * params[0])
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=complex)
    if name == "ry":
        c, s = math.cos(0.5 * params[0]), math.sin(0.5 * params[0])
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == "rz":
        return np.array([[np.exp(-0.5j * params[0]), 0.0], [0.0, np.exp(0.5j * params[0])]], dtype=complex)
    if name == "p":
        return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * params[0])]], dtype=complex)
    if name == "u":
        th, ph, lm = params[0], params[1], params[2]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        return np.array(
            [
                [c, -np.exp(1.0j * lm) * s],
                [np.exp(1.0j * ph) * s, np.exp(1.0j * (ph + lm)) * c],
            ],
            dtype=complex,
        )
    raise ValueError(f"Unsupported 1Q gate '{name}' in MPS simulator.")


def _gate_matrix_2q(name: str, params: Sequence[float]) -> np.ndarray:
    if name == "cx":
        return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    if name == "cz":
        return np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
    if name == "swap":
        return _SWAP_MAT.copy()
    if name == "cp":
        return np.diag([1.0, 1.0, 1.0, np.exp(1.0j * params[0])]).astype(complex)
    if name in ("crx", "cry", "crz"):
        sub = _gate_matrix_1q(name[1:], params)
        out = np.eye(4, dtype=complex)
        out[2:, 2:] = sub
        return out
    raise ValueError(f"Unsupported 2Q gate '{name}' in MPS simulator.")


class MPSSimulator(LanguagePlugin):
    """Matrix Product State (MPS) tensor-network simulator with configurable ``max_bond_dim``."""

    name = "mps"

    def is_available(self) -> bool:
        return True

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        return circuit

    @staticmethod
    def _apply_adjacent_2q(
        tensors: list[np.ndarray],
        site: int,
        gate_4x4: np.ndarray,
        max_bond_dim: int,
        cutoff: float,
    ) -> None:
        """Contract ``tensors[site]`` ``(chi_L, 2, chi_M)`` and ``tensors[site+1]`` ``(chi_M, 2, chi_R)``,
        apply ``gate_4x4``, and split via truncated SVD.
        """
        a = tensors[site]
        b = tensors[site + 1]
        chi_l, _, _ = a.shape
        _, _, chi_r = b.shape
        theta = np.tensordot(a, b, axes=([2], [0]))  # (chi_l, 2, 2, chi_r)
        g = gate_4x4.reshape(2, 2, 2, 2)
        updated = np.einsum("pqrs,irsk->ipqk", g, theta)
        mat = updated.reshape(chi_l * 2, 2 * chi_r)
        u, s_vals, vh = np.linalg.svd(mat, full_matrices=False)
        keep = s_vals > cutoff
        k = max(1, min(max_bond_dim, int(np.sum(keep))))
        u_k = u[:, :k]
        s_k = s_vals[:k]
        s_k = s_k / max(float(np.linalg.norm(s_k)), 1e-30) * float(np.linalg.norm(s_vals))
        vh_k = vh[:k, :]
        sqrt_s = np.sqrt(s_k)
        tensors[site] = (u_k * sqrt_s[None, :]).reshape(chi_l, 2, k)
        tensors[site + 1] = (sqrt_s[:, None] * vh_k).reshape(k, 2, chi_r)

    @classmethod
    def _expectation_pauli_term(cls, tensors: list[np.ndarray], term: PauliTerm) -> float:
        p_map = term.pauli_dict
        env = np.array([[1.0 + 0.0j]])  # shape (chi_bra, chi_ket)
        for q, t_q in enumerate(tensors):
            op = _PAULI_MATRICES[p_map.get(q, "I")]
            # env[a, b] * conj(t_q[a, p, a']) * op[p, q_s] * t_q[b, q_s, b'] -> new_env[a', b']
            env = np.einsum("ab,apc,pq,bqd->cd", env, np.conj(t_q), op, t_q)
        return float(np.real(term.coeff * env[0, 0]))

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        ir = subroutine.ir
        n = ir.num_qubits
        max_chi = int(platform.extra_options.get("max_bond_dim", 64))
        cutoff = float(platform.extra_options.get("svd_cutoff", 1e-12))

        bits = initial_state if isinstance(initial_state, str) else ("0" * n)
        tensors: list[np.ndarray] = []
        for i in range(n):
            vec = np.array([0.0, 1.0], dtype=complex) if (i < len(bits) and bits[i] == "1") else np.array([1.0, 0.0], dtype=complex)
            tensors.append(vec.reshape(1, 2, 1))

        for inst in ir.instructions:
            if inst.name in ("measure", "reset"):
                continue
            qs = inst.qubits
            ps = [float(v) for v in inst.params]
            if len(qs) == 1:
                g1 = _gate_matrix_1q(inst.name, ps)
                tensors[qs[0]] = np.einsum("pq,aqb->apb", g1, tensors[qs[0]])
            elif len(qs) == 2:
                q0, q1 = qs
                g2 = _gate_matrix_2q(inst.name, ps)
                if q0 > q1:
                    # Conjugate by SWAP for reversed orientation
                    g2 = _SWAP_MAT @ g2 @ _SWAP_MAT
                    q0, q1 = q1, q0
                # Route q0 adjacent to q1 - 1 via SWAP chain
                for pos in range(q0, q1 - 1):
                    self._apply_adjacent_2q(tensors, pos, _SWAP_MAT, max_chi, cutoff)
                self._apply_adjacent_2q(tensors, q1 - 1, g2, max_chi, cutoff)
                for pos in reversed(range(q0, q1 - 1)):
                    self._apply_adjacent_2q(tensors, pos, _SWAP_MAT, max_chi, cutoff)
            else:
                raise ValueError(f"Decompose >=3Q instruction '{inst.name}' before MPS simulation.")

        max_actual_bond = max(t.shape[2] for t in tensors)
        out: dict[str, Any] = {
            "backend": "mps",
            "mode": platform.mode,
            "max_bond_dim_used": max_actual_bond,
        }
        if n <= 12 and platform.mode == "statevector":
            sv = tensors[0]  # (1, 2, chi_1)
            for t_q in tensors[1:]:
                sv = np.tensordot(sv, t_q, axes=([-1], [0]))
            sv_flat = sv.reshape(1 << n) * np.exp(1.0j * float(ir.global_phase))
            out["statevector"] = sv_flat
        if observables:
            exps: list[float] = []
            for obs in observables:
                pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                val = sum(self._expectation_pauli_term(tensors, t) for t in pham.terms)
                exps.append(float(val))
            out["expectation_values"] = exps
        return out


class StabilizerSimulator(LanguagePlugin):
    """Aaronson–Gottesman CHP $\\mathbb{F}_2$ Tableau Simulator for 100+ qubit Clifford circuits."""

    name = "stabilizer"

    def is_available(self) -> bool:
        return True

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
        from tqg.native_accel import stabilizer_evolve_and_eval

        force_py = bool(platform.extra_options.get("force_python", False))
        return stabilizer_evolve_and_eval(
            subroutine.ir,
            initial_state=initial_state,
            observables=observables,
            endianness=endianness,
            return_tableau=bool(platform.extra_options.get("return_tableau", False)),
            force_python=force_py,
        )


class PauliPropagationSimulator(LanguagePlugin):
    """Sparse Heisenberg-Picture Pauli Propagation Simulator $O \\mapsto U^\\dagger O U$."""

    name = "pauli_propagation"

    def is_available(self) -> bool:
        return True

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        return circuit

    @staticmethod
    def _commutes_1q(pauli_a: str, pauli_b: str) -> bool:
        return pauli_a == "I" or pauli_b == "I" or pauli_a == pauli_b

    @classmethod
    def _conjugate_pauli_rotation(
        cls,
        state: dict[tuple[tuple[int, str], ...], float],
        axis: str,
        wire: int,
        angle: float,
        max_weight: int,
        min_coeff: float,
    ) -> dict[tuple[tuple[int, str], ...], float]:
        """Apply Heisenberg conjugation $R_{\\text{axis}}(\\theta)^\\dagger P R_{\\text{axis}}(\\theta)$:
        - If $[P_{\\text{wire}}, \\sigma_{\\text{axis}}] = 0$: unchanged!
        - If $\\{P_{\\text{wire}}, \\sigma_{\\text{axis}}\\} = 0$: $\\cos(\\theta) P + \\sin(\\theta) (-i/2 [\\sigma_{\\text{axis}}, P]) = \\cos(\\theta) P + \\sin(\\theta) (i \\sigma_{\\text{axis}} P)$?
          Check: $e^{+i \\frac{\\theta}{2} X} Z e^{-i \\frac{\\theta}{2} X} = \\cos(\\theta) Z + \\sin(\\theta) Y$!
          Check $i X Z = i (-i Y) = +Y$!! Exact for ALL $(X, Y, Z)$!
        """
        from tqg.core.operators import _PAULI_MULT

        c_th = math.cos(angle)
        s_th = math.sin(angle)
        if abs(s_th) < 1e-15 and abs(c_th - 1.0) < 1e-15:
            return state

        nxt: dict[tuple[tuple[int, str], ...], float] = {}
        for key, coeff in state.items():
            d = dict(key)
            pw = d.get(wire, "I")
            if cls._commutes_1q(pw, axis):
                nxt[key] = nxt.get(key, 0.0) + coeff
            else:
                if abs(c_th * coeff) >= min_coeff:
                    nxt[key] = nxt.get(key, 0.0) + c_th * coeff
                ph, p_rot = _PAULI_MULT[(axis, pw)]
                # i * axis * pw has real sign (1j * ph).real in {+1, -1}
                rot_sign = float((1.0j * ph).real)
                d_new = dict(d)
                d_new[wire] = p_rot
                new_key = tuple(sorted(d_new.items()))
                if len(new_key) <= max_weight and abs(s_th * coeff) >= min_coeff:
                    nxt[new_key] = nxt.get(new_key, 0.0) + coeff * s_th * rot_sign
        return {k: v for k, v in nxt.items() if abs(v) >= min_coeff}

    @classmethod
    def _conjugate_cx(
        cls,
        state: dict[tuple[tuple[int, str], ...], float],
        ctrl: int,
        targ: int,
        max_weight: int,
    ) -> dict[tuple[tuple[int, str], ...], float]:
        from tqg.core.operators import _PAULI_MULT

        # Single-qubit Heisenberg rules for CX(ctrl, targ):
        # X_c -> X_c X_t; Z_c -> Z_c; Y_c = i X_c Z_c -> i (X_c X_t) Z_c = Y_c X_t
        # X_t -> X_t; Z_t -> Z_c Z_t; Y_t = i X_t Z_t -> i X_t (Z_c Z_t) = Z_c Y_t
        rules_c = {"I": ("I", "I"), "X": ("X", "X"), "Z": ("Z", "I"), "Y": ("Y", "X")}
        rules_t = {"I": ("I", "I"), "X": ("I", "X"), "Z": ("Z", "Z"), "Y": ("Z", "Y")}

        nxt: dict[tuple[tuple[int, str], ...], float] = {}
        for key, coeff in state.items():
            d = dict(key)
            pc = d.pop(ctrl, "I")
            pt = d.pop(targ, "I")
            if pc == "I" and pt == "I":
                nxt[key] = nxt.get(key, 0.0) + coeff
                continue
            c1, t1 = rules_c[pc]
            c2, t2 = rules_t[pt]
            ph_c, out_c = _PAULI_MULT[(c1, c2)]
            ph_t, out_t = _PAULI_MULT[(t1, t2)]
            sgn = float((ph_c * ph_t).real)
            if out_c != "I":
                d[ctrl] = out_c
            if out_t != "I":
                d[targ] = out_t
            new_key = tuple(sorted(d.items()))
            if len(new_key) <= max_weight:
                nxt[new_key] = nxt.get(new_key, 0.0) + sgn * coeff
        return nxt

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        from tqg.native_accel import pauli_propagation_eval

        ir = subroutine.ir
        n = ir.num_qubits
        max_weight = int(platform.extra_options.get("max_pauli_weight", n))
        min_coeff = float(platform.extra_options.get("min_coeff", 1e-14))
        force_py = bool(platform.extra_options.get("force_python", False))
        return pauli_propagation_eval(
            ir,
            initial_state=initial_state,
            observables=observables,
            endianness=endianness,
            max_weight=max_weight,
            min_coeff=min_coeff,
            force_python=force_py,
        )


LanguageRegistry.register(MPSSimulator())
LanguageRegistry.register(StabilizerSimulator())
LanguageRegistry.register(PauliPropagationSimulator())
