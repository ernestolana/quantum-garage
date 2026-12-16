"""Cirq language plugin and reusable ``TQGSubroutineGate`` for The Quantum Garage.

Imports ``cirq`` lazily/optionally so ``import tqg`` succeeds even in environments where
only the base dependencies (``qiskit``, ``numpy``, ``scipy``, ``pyyaml``) are installed.
"""

from __future__ import annotations

import importlib.util
from typing import Any, Sequence
import numpy as np

from tqg.bridges.cross_language import ir_to_cirq, ir_to_cirq_ops
from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.operators import PauliHamiltonian, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry

try:
    import cirq as _cirq
except ImportError:  # pragma: no cover
    _cirq = None  # type: ignore[assignment]


if _cirq is not None:

    class TQGSubroutineGate(_cirq.Gate):
        """First-class ``cirq.Gate`` wrapping any TQG ``CompiledSubroutine``."""

        def __init__(self, subroutine: CompiledSubroutine, label: str | None = None) -> None:
            super().__init__()
            self.subroutine = subroutine
            self.label = label or subroutine.name

        def _num_qubits_(self) -> int:
            return self.subroutine.num_qubits

        def _decompose_(self, qubits: Sequence[Any]) -> Any:
            return ir_to_cirq_ops(self.subroutine.ir, qubits)

        def __pow__(self, exponent: Any) -> TQGSubroutineGate:
            if isinstance(exponent, (int, np.integer)):
                exp_i = int(exponent)
                if exp_i == 1:
                    return self
                if exp_i == -1:
                    return TQGSubroutineGate(self.subroutine.inverse(), label=f"{self.label}†")
                return TQGSubroutineGate(self.subroutine.power(exp_i), label=f"{self.label}**{exp_i}")
            return NotImplemented

        def _circuit_diagram_info_(self, args: Any) -> Any:
            anc = set(self.subroutine.ir.ancilla_contract.ancilla_qubits)
            disc = set(self.subroutine.ir.ancilla_contract.discard_qubits)
            wire_symbols: list[str] = []
            for idx in range(self.subroutine.num_qubits):
                role = "anc" if idx in anc else ("bath" if idx in disc else "sys")
                wire_symbols.append(f"{self.label}[{role}:0]" if idx == 0 else f"[{role}:{idx}]")
            return _cirq.CircuitDiagramInfo(wire_symbols=tuple(wire_symbols))

else:

    class TQGSubroutineGate:  # type: ignore[no-redef]
        """Placeholder raised when ``cirq`` is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("Cirq is not installed. Install with `pip install the-quantum-garage[cirq]`.")


def get_tqg_cirq_gate_class() -> type[Any]:
    if _cirq is None:
        raise RuntimeError("Cirq is not installed. Install with `pip install the-quantum-garage[cirq]`.")
    return TQGSubroutineGate


def post_select_statevector(
    full_state: np.ndarray,
    num_qubits: int,
    data_qubits: Sequence[int],
    ancilla_qubits: Sequence[int],
    post_select_state: str | None,
    subnormalization: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Project a big-endian $2^n$ statevector onto ``ancilla_qubits == post_select_state``."""
    if not ancilla_qubits or post_select_state is None:
        return full_state, 1.0

    tensor = full_state.reshape([2] * num_qubits)
    perm = list(ancilla_qubits) + list(data_qubits)
    reordered = np.transpose(tensor, perm)
    idx_tuple = tuple(int(ch) for ch in post_select_state) + (slice(None),) * len(data_qubits)
    projected = reordered[idx_tuple].reshape(1 << len(data_qubits))
    success_prob = float(np.vdot(projected, projected).real)
    rescaled = projected * float(subnormalization)
    return rescaled, success_prob


def reduce_statevector_with_contract(
    full_state_big: np.ndarray,
    num_qubits: int,
    data_qubits: Sequence[int],
    ancilla_qubits: Sequence[int],
    post_select_state: str | None,
    subnormalization: float = 1.0,
    discard_qubits: Sequence[int] = (),
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Project ``ancilla_qubits`` onto ``post_select_state`` and, if ``discard_qubits`` is non-empty,
    trace out ``discard_qubits`` to return ``(None, rho_data_big, success_prob)``; otherwise return
    ``(psi_data_big, None, success_prob)``.
    """
    if not discard_qubits:
        sv, prob = post_select_statevector(
            full_state_big,
            num_qubits,
            data_qubits,
            ancilla_qubits,
            post_select_state,
            subnormalization,
        )
        return sv, None, prob

    tensor = full_state_big.reshape([2] * num_qubits)
    anc_list = list(ancilla_qubits)
    data_list = list(data_qubits)
    disc_list = list(discard_qubits)
    perm = anc_list + data_list + disc_list
    reordered = np.transpose(tensor, perm)
    if anc_list and post_select_state is not None:
        idx_tuple = tuple(int(ch) for ch in post_select_state) + (slice(None),) * (len(data_list) + len(disc_list))
        sub_tensor = reordered[idx_tuple]
    else:
        # Trace over un-postselected ancillas together with discard_qubits
        if anc_list:
            reordered = np.transpose(tensor, data_list + anc_list + disc_list)
            mat = reordered.reshape(1 << len(data_list), 1 << (len(anc_list) + len(disc_list)))
            rho = mat @ mat.conj().T
            tr = float(np.real(np.trace(rho)))
            if tr > 1e-30:
                rho = rho / tr
            return None, rho, 1.0
        sub_tensor = reordered

    mat = sub_tensor.reshape(1 << len(data_list), 1 << len(disc_list))
    success_prob = float(np.sum(np.abs(mat) ** 2))
    if success_prob > 1e-30:
        mat_norm = mat / np.sqrt(success_prob)
        rho_data = mat_norm @ mat_norm.conj().T
    else:
        rho_data = np.zeros((1 << len(data_list), 1 << len(data_list)), dtype=complex)
    return None, rho_data, success_prob


def reduce_density_matrix_with_contract(
    full_rho_big: np.ndarray,
    num_qubits: int,
    data_qubits: Sequence[int],
    ancilla_qubits: Sequence[int],
    post_select_state: str | None,
    discard_qubits: Sequence[int] = (),
) -> tuple[np.ndarray, float]:
    """Post-select ``ancilla_qubits == post_select_state`` (if specified) and partial-trace ``discard_qubits``
    on a big-endian $2^N \\times 2^N$ density matrix.
    """
    anc_list = list(ancilla_qubits)
    disc_list = list(discard_qubits)
    data_list = list(data_qubits)
    if not anc_list and not disc_list:
        return full_rho_big, 1.0

    tensor = full_rho_big.reshape([2] * (2 * num_qubits))
    if anc_list and post_select_state is not None:
        ket_order = anc_list + disc_list + data_list
        bra_order = [q + num_qubits for q in ket_order]
        reordered = np.transpose(tensor, ket_order + bra_order)
        bits = tuple(int(ch) for ch in post_select_state)
        rem = len(disc_list) + len(data_list)
        idx = bits + (slice(None),) * rem + bits + (slice(None),) * rem
        sub = reordered[idx]
        d_disc = 1 << len(disc_list)
        d_data = 1 << len(data_list)
        sub4 = sub.reshape(d_disc, d_data, d_disc, d_data)
        rho_unnorm = np.trace(sub4, axis1=0, axis2=2)
        prob = float(np.real(np.trace(rho_unnorm)))
        rho_data = rho_unnorm / prob if prob > 1e-30 else np.zeros((d_data, d_data), dtype=complex)
        return rho_data, prob

    traced_wires = anc_list + disc_list
    ket_order = traced_wires + data_list
    bra_order = [q + num_qubits for q in ket_order]
    reordered = np.transpose(tensor, ket_order + bra_order)
    d_tr = 1 << len(traced_wires)
    d_data = 1 << len(data_list)
    sub4 = reordered.reshape(d_tr, d_data, d_tr, d_data)
    rho_data = np.trace(sub4, axis1=0, axis2=2)
    tr = float(np.real(np.trace(rho_data)))
    if tr > 1e-30:
        rho_data = rho_data / tr
    return rho_data, 1.0


def marginalize_counts_with_contract(
    counts_big: dict[str, int],
    data_qubits: Sequence[int],
    ancilla_qubits: Sequence[int],
    post_select_state: str | None,
    discard_qubits: Sequence[int] = (),
    endianness: str = "big",
) -> tuple[dict[str, int], float]:
    """Condition big-endian bitstring counts on ``ancilla_qubits == post_select_state`` and marginalize
    onto ``data_qubits``.
    """
    total_shots = sum(counts_big.values())
    if not ancilla_qubits and not discard_qubits:
        out_c = (
            counts_big
            if endianness == "big"
            else {k[::-1]: v for k, v in counts_big.items()}
        )
        return out_c, 1.0

    filtered_counts: dict[str, int] = {}
    accepted = 0
    for bstr_big, cnt in counts_big.items():
        if ancilla_qubits and post_select_state is not None:
            anc_bits = "".join(bstr_big[q] for q in ancilla_qubits)
            if anc_bits != post_select_state:
                continue
        accepted += cnt
        data_bits_big = "".join(bstr_big[q] for q in data_qubits)
        key = data_bits_big if endianness == "big" else data_bits_big[::-1]
        filtered_counts[key] = filtered_counts.get(key, 0) + cnt
    prob = accepted / max(1, total_shots) if (ancilla_qubits and post_select_state is not None) else 1.0
    return filtered_counts, prob


class CirqLanguagePlugin(LanguagePlugin):
    """Cirq adapter for circuit optimization and simulation in The Quantum Garage."""

    name = "cirq"

    def is_available(self) -> bool:
        return importlib.util.find_spec("cirq") is not None

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        import cirq

        if compilation.optimization_level >= 2 and not cirq.is_parameterized(circuit):
            circuit = cirq.merge_single_qubit_gates_to_phxz(circuit)
            circuit = cirq.drop_negligible_operations(circuit)
            circuit = cirq.drop_empty_moments(circuit)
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
        import cirq

        qs = list(cirq.LineQubit.range(subroutine.num_qubits))
        circuit = ir_to_cirq(subroutine.ir, qubits=qs)

        n_data = subroutine.ir.num_data_qubits
        init_vec_full: np.ndarray | None = None
        if isinstance(initial_state, str):
            prep_ops = [
                cirq.X(qs[subroutine.ir.data_qubits[i]])
                for i, bit in enumerate(initial_state)
                if bit == "1"
            ]
            if prep_ops:
                circuit = cirq.Circuit(prep_ops) + circuit
        elif isinstance(initial_state, (list, tuple, np.ndarray)):
            vec = np.asarray(initial_state, dtype=complex)
            if endianness == "little":
                vec = permute_endianness(vec, n_data)
            vec = vec / np.linalg.norm(vec)
            if subroutine.num_qubits == n_data:
                init_vec_full = vec
            else:
                aux_qs = list(subroutine.ir.ancilla_contract.ancilla_qubits) + list(
                    subroutine.ir.ancilla_contract.discard_qubits
                )
                data_qs = list(subroutine.ir.data_qubits)
                perm = aux_qs + data_qs
                inv_perm = np.argsort(perm)
                temp = np.zeros([2] * len(perm), dtype=complex)
                temp[(0,) * len(aux_qs) + (slice(None),) * len(data_qs)] = vec.reshape([2] * len(data_qs))
                init_vec_full = np.transpose(temp, inv_perm).reshape(1 << subroutine.num_qubits)

        noisy = platform.noise.enabled
        if noisy:
            noisy_ops: list[Any] = []
            for op in circuit.all_operations():
                noisy_ops.append(op)
                n_q = len(op.qubits)
                if n_q == 1 and platform.noise.one_qubit_depolarizing > 0:
                    noisy_ops.append(cirq.depolarize(platform.noise.one_qubit_depolarizing).on(op.qubits[0]))
                elif n_q >= 2 and platform.noise.two_qubit_depolarizing > 0:
                    for q_op in op.qubits:
                        noisy_ops.append(cirq.depolarize(platform.noise.two_qubit_depolarizing).on(q_op))
                if platform.noise.phase_damping > 0:
                    for q_op in op.qubits:
                        noisy_ops.append(cirq.phase_damp(platform.noise.phase_damping).on(q_op))
            circuit = cirq.Circuit(noisy_ops)

        mode = platform.mode
        out: dict[str, Any] = {"backend": "cirq", "mode": mode}

        if mode == "unitary":
            u_big = cirq.unitary(circuit)
            out["unitary"] = u_big if endianness == "big" else permute_endianness(u_big, subroutine.num_qubits)
            return out

        if mode == "shots":
            meas_circuit = circuit.copy()
            if platform.noise.enabled and platform.noise.readout_error > 0:
                meas_circuit.append(cirq.bit_flip(platform.noise.readout_error).on_each(*qs))
            meas_circuit.append(cirq.measure(*qs, key="m"))
            sim = (
                cirq.DensityMatrixSimulator(dtype=np.complex128, seed=platform.seed_simulator)
                if noisy
                else cirq.Simulator(dtype=np.complex128, seed=platform.seed_simulator)
            )
            if init_vec_full is not None:
                prep_gate = cirq.StatePreparationChannel(init_vec_full)
                meas_circuit = cirq.Circuit(prep_gate.on(*qs)) + meas_circuit
            res = sim.run(meas_circuit, repetitions=platform.shots)
            bits = res.measurements["m"]
            raw_counts_big: dict[str, int] = {}
            for row in bits:
                bstr_big = "".join(str(int(b)) for b in row)
                raw_counts_big[bstr_big] = raw_counts_big.get(bstr_big, 0) + 1
            counts, succ_prob = marginalize_counts_with_contract(
                raw_counts_big,
                subroutine.ir.data_qubits,
                subroutine.ir.ancilla_contract.ancilla_qubits,
                subroutine.ir.ancilla_contract.post_select_state,
                subroutine.ir.ancilla_contract.discard_qubits,
                endianness=endianness,
            )
            denom = max(1, sum(counts.values()))
            out["counts"] = counts
            out["probabilities"] = {k: v / denom for k, v in counts.items()}
            out["post_selection_probability"] = succ_prob
            return out

        if noisy or mode == "density_matrix":
            dsim = cirq.DensityMatrixSimulator(dtype=np.complex128, seed=platform.seed_simulator)
            dres = dsim.simulate(circuit, qubit_order=qs, initial_state=init_vec_full)
            rho_full_big = dres.final_density_matrix
            rho, succ_prob = reduce_density_matrix_with_contract(
                rho_full_big,
                subroutine.num_qubits,
                subroutine.ir.data_qubits,
                subroutine.ir.ancilla_contract.ancilla_qubits,
                subroutine.ir.ancilla_contract.post_select_state,
                subroutine.ir.ancilla_contract.discard_qubits,
            )
            out["density_matrix"] = rho if endianness == "big" else permute_endianness(rho, n_data)
            out["post_selection_probability"] = succ_prob
            if observables:
                exps = []
                for obs in observables:
                    pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                    obs_mat = pham.to_matrix(endianness="big")
                    exps.append(float(np.real(np.trace(rho @ obs_mat))))
                out["expectation_values"] = exps
            return out

        sim = cirq.Simulator(dtype=np.complex128, seed=platform.seed_simulator)
        sres = sim.simulate(circuit, qubit_order=qs, initial_state=init_vec_full)
        sv_big = np.asarray(sres.final_state_vector, dtype=complex)
        sys_sv_big, sys_rho_big, succ_prob = reduce_statevector_with_contract(
            sv_big,
            subroutine.num_qubits,
            subroutine.ir.data_qubits,
            subroutine.ir.ancilla_contract.ancilla_qubits,
            subroutine.ir.ancilla_contract.post_select_state,
            subroutine.ir.ancilla_contract.subnormalization,
            subroutine.ir.ancilla_contract.discard_qubits,
        )
        out["raw_statevector"] = sv_big if endianness == "big" else permute_endianness(sv_big, subroutine.num_qubits)
        out["post_selection_probability"] = succ_prob
        if sys_rho_big is not None:
            out["density_matrix"] = sys_rho_big if endianness == "big" else permute_endianness(sys_rho_big, n_data)
            if observables:
                exps = []
                for obs in observables:
                    pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                    obs_mat = pham.to_matrix(endianness="big")
                    exps.append(float(np.real(np.trace(sys_rho_big @ obs_mat))))
                out["expectation_values"] = exps
            return out

        assert sys_sv_big is not None
        out["statevector"] = sys_sv_big if endianness == "big" else permute_endianness(sys_sv_big, n_data)

        if observables:
            norm_sq = float(np.vdot(sys_sv_big, sys_sv_big).real)
            psi = sys_sv_big / np.sqrt(norm_sq) if norm_sq > 1e-15 else sys_sv_big
            exps = []
            for obs in observables:
                pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                obs_mat = pham.to_matrix(endianness="big")
                exps.append(float(np.real(np.vdot(psi, obs_mat @ psi))))
            out["expectation_values"] = exps
        return out


LanguageRegistry.register(CirqLanguagePlugin())
