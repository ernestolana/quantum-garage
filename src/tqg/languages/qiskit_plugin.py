"""Qiskit language plugin for circuit compilation, noisy emulation, and hardware execution."""

from __future__ import annotations

import importlib.util
import os
from typing import Any
import numpy as np

from tqg.bridges.cross_language import ir_to_qiskit
from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.operators import PauliHamiltonian, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry
from tqg.languages.cirq_plugin import (
    marginalize_counts_with_contract,
    post_select_statevector,
    reduce_density_matrix_with_contract,
    reduce_statevector_with_contract,
)


def build_coupling_map(spec: str | list[list[int]] | None, num_qubits: int) -> Any:
    """Resolve declarative topology name or edge list into a Qiskit ``CouplingMap``."""
    if spec is None or spec == "all_to_all":
        return None
    from qiskit.transpiler import CouplingMap

    if isinstance(spec, list):
        return CouplingMap(spec)
    name = spec.lower().strip()
    if name == "linear":
        return CouplingMap.from_line(num_qubits)
    if name == "ring":
        return CouplingMap.from_ring(num_qubits) if num_qubits >= 3 else CouplingMap.from_line(num_qubits)
    if name == "grid":
        rows = int(np.floor(np.sqrt(num_qubits)))
        cols = int(np.ceil(num_qubits / max(1, rows)))
        return CouplingMap.from_grid(rows, cols)
    raise ValueError(
        f"Unknown coupling_map '{spec}'; expected None, 'all_to_all', 'linear', 'ring', 'grid', or edge list."
    )


def simulate_noisy_density_matrix_qiskit(qc: Any, init_dm_little: Any, platform: PlatformConfig) -> Any:
    """Simulate a circuit with 1Q/2Q depolarizing and phase-damping channels via ``qiskit.quantum_info``."""
    from qiskit import transpile
    from qiskit.quantum_info import DensityMatrix, Kraus, SuperOp
    from tqg.bridges.cross_language import CANONICAL_BASIS_GATES

    lowered = transpile(qc, basis_gates=CANONICAL_BASIS_GATES, optimization_level=0)
    dm = DensityMatrix(init_dm_little)
    q_idx = {q: i for i, q in enumerate(lowered.qubits)}

    p1 = platform.noise.one_qubit_depolarizing
    p2 = platform.noise.two_qubit_depolarizing
    gamma = platform.noise.phase_damping

    # 1Q depolarizing Kraus operators: sqrt(1 - 3p/4) I, sqrt(p/4) X, sqrt(p/4) Y, sqrt(p/4) Z
    k_dep1 = None
    if p1 > 0:
        s0 = np.sqrt(max(0.0, 1.0 - 0.75 * p1))
        sp = np.sqrt(0.25 * p1)
        k_dep1 = Kraus(
            [
                s0 * np.eye(2, dtype=complex),
                sp * np.array([[0, 1], [1, 0]], dtype=complex),
                sp * np.array([[0, -1j], [1j, 0]], dtype=complex),
                sp * np.array([[1, 0], [0, -1]], dtype=complex),
            ]
        )

    k_phase = None
    if gamma > 0:
        k_phase = Kraus(
            [
                np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex),
                np.array([[0.0, 0.0], [0.0, np.sqrt(gamma)]], dtype=complex),
            ]
        )

    k_dep2_single = None
    if p2 > 0:
        s0 = np.sqrt(max(0.0, 1.0 - 0.75 * p2))
        sp = np.sqrt(0.25 * p2)
        k_dep2_single = Kraus(
            [
                s0 * np.eye(2, dtype=complex),
                sp * np.array([[0, 1], [1, 0]], dtype=complex),
                sp * np.array([[0, -1j], [1j, 0]], dtype=complex),
                sp * np.array([[1, 0], [0, -1]], dtype=complex),
            ]
        )

    for inst in lowered.data:
        op = inst.operation
        if op.name.lower() in ("barrier", "id", "measure"):
            continue
        wires = [q_idx[q] for q in inst.qubits]
        dm = dm.evolve(SuperOp(op), qargs=wires)
        if len(wires) == 1 and k_dep1 is not None:
            dm = dm.evolve(k_dep1, qargs=wires)
        elif len(wires) >= 2 and k_dep2_single is not None:
            for w in wires:
                dm = dm.evolve(k_dep2_single, qargs=[w])
        if k_phase is not None:
            for w in wires:
                dm = dm.evolve(k_phase, qargs=[w])

    return dm


class QiskitLanguagePlugin(LanguagePlugin):
    """Native Qiskit compilation and execution adapter for The Quantum Garage."""

    name = "qiskit"

    def is_available(self) -> bool:
        return importlib.util.find_spec("qiskit") is not None

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        from qiskit import transpile
        from tqg.bridges.cross_language import _lower_to_canonical_basis

        cmap = build_coupling_map(compilation.coupling_map, circuit.num_qubits)
        if (
            compilation.basis_gates is None
            and cmap is None
            and compilation.layout_method is None
            and compilation.routing_method is None
        ):
            return _lower_to_canonical_basis(circuit, optimization_level=compilation.optimization_level)

        safe_flat = _lower_to_canonical_basis(circuit, optimization_level=0)
        return transpile(
            safe_flat,
            basis_gates=compilation.basis_gates,
            coupling_map=cmap,
            layout_method=compilation.layout_method,
            routing_method=compilation.routing_method,
            approximation_degree=compilation.approximation_degree,
            optimization_level=compilation.optimization_level,
            seed_transpiler=compilation.seed_transpiler,
        )

    def _build_initial_state_little(
        self,
        subroutine: CompiledSubroutine,
        initial_state: Any,
        endianness: str,
    ) -> np.ndarray:
        n_total = subroutine.num_qubits
        n_data = subroutine.ir.num_data_qubits
        if initial_state is None:
            vec_big_data = np.zeros(1 << n_data, dtype=complex)
            vec_big_data[0] = 1.0
        elif isinstance(initial_state, str):
            if len(initial_state) != n_data:
                raise ValueError(f"Initial bitstring '{initial_state}' length != num_data_qubits ({n_data}).")
            idx = int(initial_state, 2) if endianness == "big" else int(initial_state[::-1], 2)
            vec_big_data = np.zeros(1 << n_data, dtype=complex)
            vec_big_data[idx] = 1.0
        else:
            arr = np.asarray(initial_state, dtype=complex)
            arr = arr / np.linalg.norm(arr)
            vec_big_data = arr if endianness == "big" else permute_endianness(arr, n_data)

        if n_total == n_data:
            full_big = vec_big_data
        else:
            aux_qs = list(subroutine.ir.ancilla_contract.ancilla_qubits) + list(
                subroutine.ir.ancilla_contract.discard_qubits
            )
            data_qs = list(subroutine.ir.data_qubits)
            perm = aux_qs + data_qs
            inv_perm = np.argsort(perm)
            temp = np.zeros([2] * n_total, dtype=complex)
            temp[(0,) * len(aux_qs) + (slice(None),) * len(data_qs)] = vec_big_data.reshape([2] * n_data)
            full_big = np.transpose(temp, inv_perm).reshape(1 << n_total)

        return permute_endianness(full_big, n_total)

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        from qiskit import QuantumCircuit
        from qiskit.primitives import StatevectorEstimator, StatevectorSampler
        from qiskit.quantum_info import DensityMatrix, Operator, Statevector

        qc = subroutine.to_qiskit_circuit()
        n_total = subroutine.num_qubits
        n_data = subroutine.ir.num_data_qubits
        mode = platform.mode
        out: dict[str, Any] = {"backend": "qiskit", "mode": mode}

        if mode == "hardware_dry_run":
            isa_qc = self.optimize_circuit(qc, subroutine.compilation_config)
            out["isa_depth"] = isa_qc.depth()
            out["isa_ops"] = dict(isa_qc.count_ops())
            out["ready_for_qpu"] = True
            return out

        if mode == "ibm_runtime":
            token = os.environ.get(platform.credentials_env_var)
            if not token:
                raise RuntimeError(
                    f"IBM Quantum execution requested (mode='ibm_runtime'), but environment variable "
                    f"'{platform.credentials_env_var}' is not set. Set it or use mode='hardware_dry_run'."
                )
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

            service = QiskitRuntimeService(channel="ibm_quantum", token=token)
            backend = service.backend(platform.backend_name)
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

            pm = generate_preset_pass_manager(
                backend=backend,
                optimization_level=subroutine.compilation_config.optimization_level,
            )
            meas_qc = qc.copy()
            meas_qc.measure_all()
            isa_qc = pm.run(meas_qc)
            sampler = SamplerV2(mode=backend)
            job = sampler.run([isa_qc], shots=platform.shots)
            res = job.result()[0]
            counts = res.data.meas.get_counts()
            out["counts"] = counts
            out["job_id"] = job.job_id()
            return out

        if mode == "unitary":
            u_little = Operator(qc).data
            out["unitary"] = u_little if endianness == "little" else permute_endianness(u_little, n_total)
            return out

        init_little = self._build_initial_state_little(subroutine, initial_state, endianness)

        # Multi-trajectory stochastic channel ensemble (e.g., qDRIFT ensemble_size > 1)
        if subroutine.ensemble_circuits and len(subroutine.ensemble_circuits) > 1:
            rho_accum_big = np.zeros((1 << n_data, 1 << n_data), dtype=complex)
            for ir_traj in subroutine.ensemble_circuits:
                qc_traj = ir_to_qiskit(ir_traj)
                sv_little = Statevector(init_little).evolve(qc_traj).data
                sv_big = permute_endianness(sv_little, n_total)
                sys_big, _ = post_select_statevector(
                    sv_big,
                    n_total,
                    ir_traj.data_qubits,
                    ir_traj.ancilla_contract.ancilla_qubits,
                    ir_traj.ancilla_contract.post_select_state,
                    ir_traj.ancilla_contract.subnormalization,
                )
                rho_accum_big += np.outer(sys_big, sys_big.conj())
            rho_big = rho_accum_big / len(subroutine.ensemble_circuits)
            out["density_matrix"] = rho_big if endianness == "big" else permute_endianness(rho_big, n_data)
            out["ensemble_size"] = len(subroutine.ensemble_circuits)
            if observables:
                exps = []
                for obs in observables:
                    pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                    exps.append(float(np.real(np.trace(rho_big @ pham.to_matrix("big")))))
                out["expectation_values"] = exps
            return out

        if platform.noise.enabled or mode == "density_matrix":
            if platform.noise.enabled:
                dm_little_obj = simulate_noisy_density_matrix_qiskit(qc, DensityMatrix(init_little), platform)
            else:
                dm_little_obj = DensityMatrix(init_little).evolve(qc)
            rho_full_little = dm_little_obj.data
            rho_full_big = permute_endianness(rho_full_little, n_total)
            rho_big, succ_prob = reduce_density_matrix_with_contract(
                rho_full_big,
                n_total,
                subroutine.ir.data_qubits,
                subroutine.ir.ancilla_contract.ancilla_qubits,
                subroutine.ir.ancilla_contract.post_select_state,
                subroutine.ir.ancilla_contract.discard_qubits,
            )
            out["density_matrix"] = rho_big if endianness == "big" else permute_endianness(rho_big, n_data)
            out["post_selection_probability"] = succ_prob
            if observables:
                exps = []
                for obs in observables:
                    pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                    exps.append(float(np.real(np.trace(rho_big @ pham.to_matrix("big")))))
                out["expectation_values"] = exps
            return out

        if mode == "shots":
            prep_qc = QuantumCircuit(n_total)
            prep_qc.initialize(init_little, list(range(n_total)))
            full_qc = prep_qc.compose(qc)
            full_qc.measure_all()
            sampler = StatevectorSampler(seed=platform.seed_simulator)
            pub_res = sampler.run([full_qc], shots=platform.shots).result()[0]
            raw_counts = pub_res.data.meas.get_counts()
            raw_counts_big: dict[str, int] = {}
            for bstr_little, cnt in raw_counts.items():
                key_big = bstr_little[::-1]
                raw_counts_big[key_big] = raw_counts_big.get(key_big, 0) + int(cnt)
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

        if mode == "estimator" and observables:
            prep_qc = QuantumCircuit(n_total)
            prep_qc.initialize(init_little, list(range(n_total)))
            full_qc = prep_qc.compose(qc)
            estimator = StatevectorEstimator(seed=platform.seed_simulator)
            q_obs = [PauliHamiltonian.from_any(o, endianness=endianness).to_qiskit() for o in observables]
            est_res = estimator.run([(full_qc, q_obs)]).result()[0]
            out["expectation_values"] = [float(v) for v in np.atleast_1d(est_res.data.evs)]
            return out

        # Default: exact Statevector simulation with automatic ancilla projection & bath partial trace
        sv_little = Statevector(init_little).evolve(qc).data
        sv_big = permute_endianness(sv_little, n_total)
        sys_sv_big, sys_rho_big, succ_prob = reduce_statevector_with_contract(
            sv_big,
            n_total,
            subroutine.ir.data_qubits,
            subroutine.ir.ancilla_contract.ancilla_qubits,
            subroutine.ir.ancilla_contract.post_select_state,
            subroutine.ir.ancilla_contract.subnormalization,
            subroutine.ir.ancilla_contract.discard_qubits,
        )
        out["raw_statevector"] = sv_big if endianness == "big" else sv_little
        out["post_selection_probability"] = succ_prob
        if sys_rho_big is not None:
            out["density_matrix"] = sys_rho_big if endianness == "big" else permute_endianness(sys_rho_big, n_data)
            if observables:
                exps = []
                for obs in observables:
                    pham = PauliHamiltonian.from_any(obs, endianness=endianness)
                    exps.append(float(np.real(np.trace(sys_rho_big @ pham.to_matrix("big")))))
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
                exps.append(float(np.real(np.vdot(psi, pham.to_matrix("big") @ psi))))
            out["expectation_values"] = exps
        return out


LanguageRegistry.register(QiskitLanguagePlugin())
