"""Declarative Multi-Subroutine DAG Workflow Engine (Item 18).

Allows chaining multiple quantum subroutines (`hadamard_prep`, `pauli_x`, `hamiltonian_simulation`
with optional controls/inverse/amplification, `qft`, `iqft`) across named quantum registers in a
single declarative YAML/JSON/dict pipeline specification, automatically allocating registers and
recycling workspace ancillas via ``AncillaPool``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any
import yaml

import tqg
from tqg.config import LanguageConfig, MitigationConfig, NoiseConfig, PlatformConfig, TQGConfig
from tqg.core.ancilla import AncillaPool
from tqg.core.ir import AncillaContract, QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.execution.runner import ExecutionEngine, ExecutionResult


def _build_qft_ir(num_qubits: int, inverse: bool = False) -> QuantumIRCircuit:
    """Construct exact big-endian QFT (or inverse QFT) ``QuantumIRCircuit`` on ``num_qubits``."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFTGate
    from tqg.bridges.cross_language import qiskit_to_ir

    qc = QuantumCircuit(num_qubits, name="iqft" if inverse else "qft")
    qft_g = QFTGate(num_qubits).inverse() if inverse else QFTGate(num_qubits)
    # Reverse wire order so QFT MSB aligns with TQG/Cirq big-endian wire 0!
    qc.append(qft_g, list(reversed(range(num_qubits))))
    return qiskit_to_ir(qc, name=qc.name)


@dataclass
class SubroutineDAG:
    """Multi-stage declarative quantum subroutine pipeline."""

    name: str
    registers: dict[str, int]
    stages: list[dict[str, Any]]
    platform: dict[str, Any] = field(default_factory=dict)
    observables: list[Any] | None = None

    def compile(self) -> tuple[CompiledSubroutine, dict[str, tuple[int, ...]]]:
        reg_wires: dict[str, tuple[int, ...]] = {}
        cursor = 0
        for r_name, size in self.registers.items():
            reg_wires[r_name] = tuple(range(cursor, cursor + int(size)))
            cursor += int(size)

        pool = AncillaPool(num_system_qubits=cursor)
        instructions: list[QuantumInstruction] = []
        global_phase = 0.0
        persistent_anc: list[int] = []
        persistent_disc: list[int] = []
        post_bits: list[str] = []
        subnorm = 1.0

        def _resolve_wires(target_spec: str | list[str | int]) -> tuple[int, ...]:
            if isinstance(target_spec, str):
                if "[" in target_spec:
                    r_n, idx_s = target_spec.rstrip("]").split("[")
                    return (reg_wires[r_n][int(idx_s)],)
                return reg_wires[target_spec]
            out_w: list[int] = []
            for item in target_spec:
                if isinstance(item, int):
                    out_w.append(item)
                else:
                    out_w.extend(_resolve_wires(item))
            return tuple(out_w)

        for stg in self.stages:
            kind = str(stg["type"]).lower()
            targets = _resolve_wires(stg["targets"])

            if kind == "hadamard":
                for w in targets:
                    instructions.append(QuantumInstruction("h", (w,)))
                continue
            if kind == "pauli_x":
                for w in targets:
                    instructions.append(QuantumInstruction("x", (w,)))
                continue
            if kind in ("qft", "iqft"):
                qft_ir = _build_qft_ir(len(targets), inverse=(kind == "iqft"))
                global_phase += float(qft_ir.global_phase)
                for inst in qft_ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(targets[q] for q in inst.qubits), inst.params)
                    )
                continue
            if kind == "hamiltonian_simulation":
                sub = tqg.build_hamiltonian_subroutine(
                    stg["hamiltonian"],
                    time=stg.get("evolution_time", 1.0),
                    method=stg.get("method", "commuting_trotter"),
                    source_language=stg.get("source_language", "qiskit"),
                    suzuki_order=int(stg.get("suzuki_order", 2)),
                    trotter_steps=stg.get("trotter_steps"),
                    error_budget=float(stg.get("error_budget", 1e-4)),
                    inverse=bool(stg.get("inverse", False)),
                )
                if stg.get("amplify"):
                    sub = sub.amplify()
                ctrls: tuple[int, ...] = ()
                if "controls" in stg and stg["controls"]:
                    ctrls = _resolve_wires(stg["controls"])
                    sub = sub.controlled(num_ctrl_qubits=len(ctrls), ctrl_state=stg.get("ctrl_state"))

                m_anc = sub.ir.num_ancilla_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                data_targets = ctrls + targets
                wire_map: dict[int, int] = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, data_targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                continue

            if kind in (
                "preparing_eigenstates_and_thermal_states",
                "eigenstate_preparation",
                "thermal_state_preparation",
            ):
                st_type = str(
                    stg.get(
                        "state_type",
                        "thermal" if kind == "thermal_state_preparation" else "ground_state",
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "preparing_eigenstates_and_thermal_states",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "hamiltonian": stg["hamiltonian"],
                            "state_type": st_type,
                            "beta": stg.get("beta", 1.0),
                            "eigenstate_index": int(stg.get("eigenstate_index", 0)),
                            "target_energy": stg.get("target_energy"),
                            "thermal_representation": stg.get("thermal_representation", "mixed"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "qite"),
                            "error_budget": float(stg.get("error_budget", 1e-3)),
                        },
                    }
                )
                if stg.get("amplify"):
                    sub = sub.amplify()
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "quantum_chaos_and_dynamical_correlations",
                "quantum_chaos",
                "otoc",
                "loschmidt_echo",
            ):
                default_ct = "loschmidt_echo" if kind == "loschmidt_echo" else "otoc"
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "quantum_chaos_and_dynamical_correlations",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "hamiltonian": stg.get("hamiltonian"),
                            "evolution_time": stg.get("evolution_time", 1.0),
                            "correlation_type": stg.get("correlation_type", default_ct),
                            "ensemble": stg.get("ensemble", "infinite_temperature"),
                            "operator_w": stg.get("operator_w"),
                            "operator_v": stg.get("operator_v"),
                            "perturbation": stg.get("perturbation"),
                            "perturbation_strength": float(stg.get("perturbation_strength", 0.2)),
                            "beta": float(stg.get("beta", 1.0)),
                            "quadrature": stg.get("quadrature", "real"),
                            "system_state": stg.get("system_state", "zero"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-3)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "knot_invariants",
                "jones_polynomial",
                "kauffman_bracket",
                "homfly_pt",
                "khovanov_homology",
            ):
                inv_default = "khovanov_homology" if kind == "khovanov_homology" else ("homfly_pt" if kind == "homfly_pt" else "jones")
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "knot_invariants",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "knot": stg.get("knot", "trefoil" if stg.get("braid_word") is None else None),
                            "braid_word": stg.get("braid_word"),
                            "num_strands": stg.get("num_strands"),
                            "closure": stg.get("closure", "trace"),
                            "invariant_type": stg.get("invariant_type", inv_default),
                            "root_of_unity_k": int(stg.get("root_of_unity_k", 5)),
                            "quadrature": stg.get("quadrature", "real"),
                            "homological_degree": int(stg.get("homological_degree", 0)),
                            "quantum_grading": int(stg.get("quantum_grading", 1)),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "three_manifold_invariants",
                "turaev_viro",
                "wrt_invariant",
                "mapping_torus",
            ):
                inv_def = "wrt" if kind == "wrt_invariant" else "turaev_viro"
                pres_def = "mapping_torus" if kind == "mapping_torus" else stg.get("presentation")
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "three_manifold_invariants",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "manifold": stg.get("manifold", "poincare_sphere"),
                            "presentation": pres_def,
                            "invariant_type": stg.get("invariant_type", inv_def),
                            "modular_category": stg.get("modular_category", "su2_k"),
                            "root_of_unity_r": int(stg.get("root_of_unity_r", 5)),
                            "normalization": stg.get("normalization", "tqft"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "partition_functions",
                "partition_function",
                "ising_partition_function",
                "potts_partition_function",
                "quantum_partition_function",
                "free_energy",
            ):
                mt_def = (
                    "potts_tutte"
                    if kind == "potts_partition_function"
                    else (
                        "quantum_gibbs"
                        if kind in ("quantum_partition_function", "free_energy") and stg.get("hamiltonian") is not None
                        else stg.get("model_type")
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "partition_functions",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "model": stg.get("model", "square_2x2" if stg.get("hamiltonian") is None else None),
                            "model_type": mt_def,
                            "hamiltonian": stg.get("hamiltonian"),
                            "beta": stg.get("beta", 1.0),
                            "imaginary_beta": stg.get("imaginary_beta"),
                            "potts_q": float(stg.get("potts_q", 3.0)),
                            "potts_coupling": stg.get("potts_coupling"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "weight_enumerators",
                "weight_enumerator",
                "qwgt",
                "shor_laflamme_enumerator",
            ):
                et_def = (
                    "shor_laflamme"
                    if kind == "shor_laflamme_enumerator"
                    else ("qwgt" if kind == "qwgt" else stg.get("enumerator_type"))
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "weight_enumerators",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "code": stg.get("code", "hamming_7_4"),
                            "enumerator_type": et_def,
                            "parity_matrix_a": stg.get("parity_matrix_a"),
                            "quadratic_matrix_b": stg.get("quadratic_matrix_b"),
                            "x_var": stg.get("x_var", 4.0 if et_def in ("knill_laflamme_bqp", "knill_laflamme_dqc1") else 1.0),
                            "y_var": stg.get("y_var", 3.0 if et_def in ("knill_laflamme_bqp", "knill_laflamme_dqc1") else 2.0),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "matrix_powers",
                "matrix_power",
                "matrix_power_element",
                "matrix_power_trace",
            ):
                pt_def = "normalized_trace" if kind == "matrix_power_trace" else stg.get("problem_type")
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "matrix_powers",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "matrix": stg.get("matrix", "janzing_wocjan_ternary_4"),
                            "power": int(stg.get("power", 3)),
                            "problem_type": pt_def,
                            "row_index": stg.get("row_index", 0),
                            "col_index": stg.get("col_index"),
                            "compare_index": stg.get("compare_index"),
                            "norm_bound": stg.get("norm_bound"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "chebyshev_degree": stg.get("chebyshev_degree"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                if stg.get("amplify"):
                    sub = sub.amplify()
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "string_rewriting",
                "thue_system",
                "semi_thue",
                "rewriting_path_difference",
            ):
                pt_sr = (
                    "directed_derivation"
                    if kind == "semi_thue"
                    else stg.get("problem_type")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "string_rewriting",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "system": stg.get("system", "janzing_wocjan_bqp_4"),
                            "steps": stg.get("steps"),
                            "problem_type": pt_sr,
                            "rules": stg.get("rules"),
                            "source_string": stg.get("source_string"),
                            "target_string": stg.get("target_string"),
                            "compare_string": stg.get("compare_string"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "chebyshev_degree": stg.get("chebyshev_degree"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "probabilistic_sampling",
                "iqp_sampling",
                "boson_sampling",
                "log_concave_sampling",
                "forrelation",
            ):
                dt_ps = (
                    "boson_sampling"
                    if kind == "boson_sampling"
                    else (
                        "log_concave"
                        if kind == "log_concave_sampling"
                        else ("forrelation" if kind == "forrelation" else stg.get("distribution_type"))
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "probabilistic_sampling",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "shepherd_bremner_qr_5"),
                            "distribution_type": dt_ps,
                            "theta": stg.get("theta"),
                            "target_bitstring": stg.get("target_bitstring"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "zeta_functions",
                "zeta_function",
                "hasse_weil_zeta",
                "kedlaya_zeta",
                "riemann_zeta",
                "ihara_zeta",
            ):
                zt_dag = (
                    "jacobian_class_group"
                    if kind == "kedlaya_zeta"
                    else (
                        "riemann_dirichlet"
                        if kind == "riemann_zeta"
                        else ("ihara_graph" if kind == "ihara_zeta" else stg.get("zeta_type"))
                    )
                )
                default_curve_dag = (
                    "riemann_critical_first_zero"
                    if zt_dag == "riemann_dirichlet"
                    else ("ihara_ramanujan_k4" if zt_dag == "ihara_graph" else "elliptic_f5_weierstrass")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "zeta_functions",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "curve": stg.get("curve", default_curve_dag),
                            "zeta_type": zt_dag,
                            "field_p": stg.get("field_p"),
                            "extension_r": int(stg.get("extension_r", 1)),
                            "genus": stg.get("genus"),
                            "s_param": stg.get("s_param"),
                            "zeta_variable_t": stg.get("zeta_variable_t"),
                            "truncation_qubits": stg.get("truncation_qubits"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "matrix_elements_and_multiplicity_coefficients_of_group_representations",
                "group_representations",
                "group_representation",
                "kronecker_coefficient",
                "kronecker_coefficients",
                "schur_transform",
                "young_yamanouchi",
            ):
                pt_gr = (
                    "kronecker_coefficient"
                    if kind in ("kronecker_coefficient", "kronecker_coefficients")
                    else ("unitary_lie_irrep_element" if kind == "schur_transform" else stg.get("problem_type"))
                )
                def_inst_gr = (
                    "kronecker_s3_21_21_21"
                    if pt_gr == "kronecker_coefficient"
                    else ("su2_spin_three_halves_3" if pt_gr == "unitary_lie_irrep_element" else "s3_standard_2_1")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", def_inst_gr),
                            "problem_type": pt_gr,
                            "partition": stg.get("partition"),
                            "second_partition": stg.get("second_partition"),
                            "third_partition": stg.get("third_partition"),
                            "permutation": stg.get("permutation"),
                            "row_index": stg.get("row_index"),
                            "col_index": stg.get("col_index"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "lattice_problems_by_filtering",
                "lattice_filtering",
                "slwe_filtering",
                "sis_infty_filtering",
                "edcp_filtering",
                "regev_lattice_duality",
            ):
                pt_lf = (
                    "sis_infty_duality"
                    if kind == "sis_infty_filtering"
                    else (
                        "edcp_coset_filtering"
                        if kind == "edcp_filtering"
                        else ("bdd_coset_overlap" if kind == "regev_lattice_duality" else stg.get("problem_type"))
                    )
                )
                def_inst_lf = (
                    "clz_sis_binary_f3_m2"
                    if pt_lf == "sis_infty_duality"
                    else (
                        "clz_edcp_q5_c2"
                        if pt_lf == "edcp_coset_filtering"
                        else (
                            "regev_bdd_dyadic_q4_in_lattice"
                            if pt_lf == "bdd_coset_overlap"
                            else "clz_slwe_uniform_q5_b1"
                        )
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "lattice_problems_by_filtering",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", def_inst_lf),
                            "problem_type": pt_lf,
                            "dimension_n": stg.get("dimension_n"),
                            "num_samples_m": stg.get("num_samples_m"),
                            "modulus_q": stg.get("modulus_q"),
                            "bound_b": stg.get("bound_b"),
                            "error_profile": stg.get("error_profile"),
                            "filter_shift_y": stg.get("filter_shift_y"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "electrical_resistance",
                "effective_resistance",
                "electrical_network",
                "span_program_resistance",
                "foster_leverage_trace",
            ):
                pt_er = (
                    "foster_leverage_trace"
                    if kind == "foster_leverage_trace"
                    else (
                        "st_connectivity_witness"
                        if kind == "span_program_resistance"
                        else stg.get("problem_type")
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "electrical_resistance",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "network": stg.get("network", "series_parallel_diamond_4"),
                            "problem_type": pt_er,
                            "num_vertices": stg.get("num_vertices"),
                            "edges": stg.get("edges"),
                            "source_vertex": stg.get("source_vertex"),
                            "target_vertex": stg.get("target_vertex"),
                            "probe_vertices": stg.get("probe_vertices"),
                            "probe_edge": stg.get("probe_edge"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "discrete_log",
                "discrete_logarithm",
                "elliptic_curve_dlp",
                "short_discrete_log",
                "semigroup_dlp",
            ):
                pt_dl = (
                    "elliptic_curve_dlp"
                    if kind == "elliptic_curve_dlp"
                    else (
                        "short_discrete_log"
                        if kind == "short_discrete_log"
                        else ("semigroup_dlp" if kind == "semigroup_dlp" else stg.get("problem_type"))
                    )
                )
                if pt_dl == "short_discrete_log":
                    pt_dl = "short_dlp"
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "discrete_log",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "character_witness_mod7"),
                            "problem_type": pt_dl,
                            "modulus_n": stg.get("modulus_n"),
                            "base_a": stg.get("base_a"),
                            "target_b": stg.get("target_b"),
                            "trial_exponent": stg.get("trial_exponent"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "factoring",
                "integer_factorization",
                "prime_factorization",
                "rsa_semiprime",
                "safe_semiprime",
                "small_factor_ecm",
            ):
                pt_fac = (
                    "rsa_semiprime"
                    if kind == "rsa_semiprime"
                    else (
                        "safe_semiprime"
                        if kind == "safe_semiprime"
                        else ("small_factor_ecm" if kind == "small_factor_ecm" else stg.get("problem_type"))
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "factoring",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "residue_witness_mod21"),
                            "problem_type": pt_fac,
                            "integer_n": stg.get("integer_n"),
                            "base_a": stg.get("base_a"),
                            "trial_exponent": stg.get("trial_exponent"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "pells_equation",
                "pell_s_equation",
                "pell_equation",
                "pell_regulator",
                "negative_pell",
                "principal_ideal_pell",
                "pell_factoring",
            ):
                pt_pell = (
                    "negative_pell"
                    if kind == "negative_pell"
                    else (
                        "principal_ideal_distance"
                        if kind == "principal_ideal_pell"
                        else ("factoring_via_pell" if kind == "pell_factoring" else stg.get("problem_type"))
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "pell_s_equation",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "phase_witness_d2"),
                            "problem_type": pt_pell,
                            "discriminant_d": stg.get("discriminant_d"),
                            "target_ideal_p": stg.get("target_ideal_p"),
                            "target_ideal_q": stg.get("target_ideal_q"),
                            "target_ideal_step": stg.get("target_ideal_step"),
                            "trial_wavevector": stg.get("trial_wavevector"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "principal_ideal",
                "principal_ideal_problem",
                "arbitrary_degree_pip",
                "cyclotomic_short_pip",
                "factoring_via_pip",
            ):
                pt_pip = (
                    "arbitrary_degree_pip"
                    if kind == "arbitrary_degree_pip"
                    else (
                        "cyclotomic_short_pip"
                        if kind == "cyclotomic_short_pip"
                        else ("factoring_via_pip" if kind == "factoring_via_pip" else stg.get("problem_type"))
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "principal_ideal",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "pip_phase_witness_d17"),
                            "problem_type": pt_pip,
                            "discriminant_d": stg.get("discriminant_d"),
                            "ideal_p": stg.get("ideal_p"),
                            "ideal_q": stg.get("ideal_q"),
                            "target_ideal_step": stg.get("target_ideal_step"),
                            "trial_wavevector": stg.get("trial_wavevector"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "unit_group",
                "number_field_unit_group",
                "cubic_unit_group",
                "arbitrary_degree_unit_group",
                "cyclotomic_unit_group",
                "torsion_roots_of_unity",
            ):
                pt_ug = (
                    kind
                    if kind in ("cubic_unit_group", "arbitrary_degree_unit_group", "cyclotomic_unit_group", "torsion_roots_of_unity")
                    else stg.get("problem_type")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "unit_group",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "regulator_witness_d17"),
                            "problem_type": pt_ug,
                            "quadratic_radicand_d": stg.get("quadratic_radicand_d"),
                            "defining_polynomial": stg.get("defining_polynomial"),
                            "cyclotomic_conductor_m": stg.get("cyclotomic_conductor_m"),
                            "trial_wavevector": stg.get("trial_wavevector"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "class_group",
                "ideal_class_group",
                "imaginary_quadratic_class_group",
                "real_quadratic_class_group",
                "noncyclic_class_group",
                "cubic_class_group",
                "arbitrary_degree_class_group",
                "cyclotomic_class_group",
            ):
                pt_cg = (
                    kind
                    if kind
                    in (
                        "imaginary_quadratic_class_group",
                        "real_quadratic_class_group",
                        "noncyclic_class_group",
                        "cubic_class_group",
                        "arbitrary_degree_class_group",
                        "cyclotomic_class_group",
                    )
                    else stg.get("problem_type")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "class_group",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "iq_disc_neg23_h3"),
                            "problem_type": pt_cg,
                            "field_discriminant": stg.get("field_discriminant"),
                            "defining_polynomial": stg.get("defining_polynomial"),
                            "cyclotomic_conductor_m": stg.get("cyclotomic_conductor_m"),
                            "evaluation_angle": stg.get("evaluation_angle"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "gauss_sums",
                "gauss_sum",
                "prime_field_gauss_sum",
                "extension_field_gauss_sum",
                "finite_ring_unit_gauss_sum",
                "discrete_log_via_gauss_sum",
                "potts_cyclic_gauss_partition",
                "modular_factorial_jacobi_sum",
            ):
                pt_gs = (
                    kind
                    if kind
                    in (
                        "prime_field_gauss_sum",
                        "extension_field_gauss_sum",
                        "finite_ring_unit_gauss_sum",
                        "discrete_log_via_gauss_sum",
                        "potts_cyclic_gauss_partition",
                        "modular_factorial_jacobi_sum",
                    )
                    else stg.get("problem_type")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "gauss_sums",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "f5_quartic_primitive"),
                            "problem_type": pt_gs,
                            "field_p": stg.get("field_p"),
                            "extension_r": stg.get("extension_r"),
                            "ring_modulus_n": stg.get("ring_modulus_n"),
                            "multiplicative_index_k": stg.get("multiplicative_index_k"),
                            "additive_shift_a": stg.get("additive_shift_a"),
                            "evaluation_angle": stg.get("evaluation_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "structured_lattices",
                "algebraically_structured_lattice_problems",
                "cyclotomic_short_generator",
                "cyclotomic_ideal_svp",
                "number_field_phs_ideal_svp",
                "module_lattice_svp",
                "stickelberger_class_relation",
                "lattice_theta_phase_witness",
            ):
                pt_sl = (
                    kind
                    if kind
                    in (
                        "cyclotomic_short_generator",
                        "cyclotomic_ideal_svp",
                        "number_field_phs_ideal_svp",
                        "module_lattice_svp",
                        "stickelberger_class_relation",
                        "lattice_theta_phase_witness",
                    )
                    else stg.get("problem_type")
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "algebraically_structured_lattice_problems",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "cyc_m8_short_generator"),
                            "problem_type": pt_sl,
                            "cyclotomic_conductor_m": stg.get("cyclotomic_conductor_m"),
                            "defining_polynomial": stg.get("defining_polynomial"),
                            "module_rank_k": stg.get("module_rank_k"),
                            "twist_parameter": float(stg.get("twist_parameter", 1.0)),
                            "evaluation_angle": stg.get("evaluation_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "linear_systems",
                "linear_system",
                "hhl",
                "qlsa",
                "moore_penrose_pseudoinverse",
                "dqc1_resolvent_trace",
            ):
                pt_ls = (
                    "least_squares_moore_penrose"
                    if kind == "moore_penrose_pseudoinverse"
                    else (
                        "dqc1_resolvent_trace"
                        if kind == "dqc1_resolvent_trace"
                        else stg.get("problem_type")
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "linear_systems",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "hhl_dyadic_spd_4"),
                            "problem_type": pt_ls,
                            "matrix_function": stg.get("matrix_function"),
                            "matrix_a": stg.get("matrix_a"),
                            "rhs_b": stg.get("rhs_b"),
                            "probe_c": stg.get("probe_c"),
                            "evaluation_angle": stg.get("evaluation_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "semiclassical_spectral_interferometer"),
                            "error_budget": float(stg.get("error_budget", 1e-5)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "solving_linear_differential_equations",
                "linear_differential_equations",
                "linear_differential_equation",
                "linear_ode",
                "coupled_harmonic_oscillators",
                "hyperbolic_wave_equation",
                "dqc1_propagator_trace",
            ):
                pt_ode = (
                    "coupled_harmonic_oscillators"
                    if kind == "coupled_harmonic_oscillators"
                    else (
                        "hyperbolic_wave_equation"
                        if kind == "hyperbolic_wave_equation"
                        else (
                            "dqc1_propagator_trace"
                            if kind == "dqc1_propagator_trace"
                            else stg.get("problem_type")
                        )
                    )
                )
                def_m_ode = (
                    "babbush_coupled_oscillators"
                    if pt_ode == "coupled_harmonic_oscillators"
                    else (
                        "costa_wave_equation_hamiltonian"
                        if pt_ode == "hyperbolic_wave_equation"
                        else (
                            "dqc1_propagator_trace"
                            if pt_ode == "dqc1_propagator_trace"
                            else stg.get("method", "semiclassical_ode_interferometer")
                        )
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "solving_linear_differential_equations",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "inhomogeneous_damped_spiral_4"),
                            "problem_type": pt_ode,
                            "generator_a": stg.get("generator_a"),
                            "initial_x0": stg.get("initial_x0"),
                            "forcing_b": stg.get("forcing_b"),
                            "probe_c": stg.get("probe_c"),
                            "evolution_time": stg.get("evolution_time"),
                            "evaluation_angle": stg.get("evaluation_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": def_m_ode,
                            "error_budget": float(stg.get("error_budget", 1e-5)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "solving_nonlinear_differential_equations",
                "nonlinear_differential_equations",
                "nonlinear_differential_equation",
                "nonlinear_ode",
                "carleman_linearization",
                "nonlinear_schrodinger_ode",
                "vlasov_equation",
                "quantum_sde",
                "black_scholes_pde",
            ):
                pt_nl = (
                    "nonlinear_schrodinger_mean_field"
                    if kind == "nonlinear_schrodinger_ode"
                    else (
                        "vlasov_poisson_plasma_pde"
                        if kind == "vlasov_equation"
                        else (
                            "stochastic_sde_mlmc_payoff"
                            if kind == "quantum_sde"
                            else (
                                "black_scholes_option_ite"
                                if kind == "black_scholes_pde"
                                else stg.get("problem_type")
                            )
                        )
                    )
                )
                def_m_nl = (
                    "lloyd_nonlinear_schrodinger_mean_field"
                    if pt_nl == "nonlinear_schrodinger_mean_field"
                    else (
                        "engel_vlasov_hermite_hamiltonian"
                        if pt_nl == "vlasov_poisson_plasma_pde"
                        else (
                            "sde_multilevel_monte_carlo_qae"
                            if pt_nl == "stochastic_sde_mlmc_payoff"
                            else (
                                "gonzalez_conde_black_scholes_ite"
                                if pt_nl == "black_scholes_option_ite"
                                else stg.get("method", "semiclassical_nonlinear_interferometer")
                            )
                        )
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "solving_nonlinear_differential_equations",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "carleman_dissipative_quadratic_2"),
                            "problem_type": pt_nl,
                            "linear_f1": stg.get("linear_f1"),
                            "quadratic_f2": stg.get("quadratic_f2"),
                            "driving_f0": stg.get("driving_f0"),
                            "initial_u0": stg.get("initial_u0"),
                            "probe_c": stg.get("probe_c"),
                            "evolution_time": stg.get("evolution_time"),
                            "evaluation_angle": stg.get("evaluation_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": def_m_nl,
                            "carleman_order": int(stg.get("carleman_order", 3)),
                            "error_budget": float(stg.get("error_budget", 1e-5)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "spectral_sums",
                "spectral_sum",
                "estimating_determinants_and_other_spectral_sums",
                "log_determinant",
                "determinant_estimation",
                "von_neumann_entropy",
                "schatten_p_norm",
                "spanning_tree_log_count",
                "triangle_count_trace",
                "dqc1_characteristic_trace",
            ):
                pt_ss = (
                    kind
                    if kind
                    in (
                        "log_determinant",
                        "von_neumann_entropy",
                        "schatten_p_norm",
                        "spanning_tree_log_count",
                        "triangle_count_trace",
                        "dqc1_characteristic_trace",
                    )
                    else stg.get("problem_type")
                )
                def_m_ss = stg.get("method", "semiclassical_spectral_sum_interferometer")
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "estimating_determinants_and_other_spectral_sums",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "glm_dyadic_spd_4"),
                            "problem_type": pt_ss,
                            "matrix": stg.get("matrix"),
                            "adjacency_matrix": stg.get("adjacency_matrix"),
                            "schatten_p": stg.get("schatten_p"),
                            "inverse_temperature_beta": stg.get("inverse_temperature_beta"),
                            "evaluation_angle": stg.get("evaluation_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": def_m_ss,
                            "error_budget": float(stg.get("error_budget", 1e-5)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "decoded_quantum_interferometry",
                "optimization_by_decoded_quantum_interferometry",
                "dqi",
                "optimal_polynomial_intersection",
                "max_xorsat",
                "max_linsat",
                "hermitian_ag_hopi",
                "maxcut_graph_dqi",
                "hamiltonian_dqi_gibbs",
            ):
                pt_dqi = (
                    kind
                    if kind
                    in (
                        "optimal_polynomial_intersection",
                        "max_xorsat",
                        "max_linsat",
                        "hermitian_ag_hopi",
                        "maxcut_graph_dqi",
                        "hamiltonian_dqi_gibbs",
                    )
                    else stg.get("problem_type")
                )
                def_m_dqi = stg.get("method", "dqi_max_xorsat_qft")
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "optimization_by_decoded_quantum_interferometry",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "max_xorsat_parity_4x3"),
                            "problem_type": pt_dqi,
                            "constraint_matrix": stg.get("constraint_matrix"),
                            "target_vector": stg.get("target_vector"),
                            "acceptance_sets": stg.get("acceptance_sets"),
                            "evaluation_points": stg.get("evaluation_points"),
                            "graph_edges": stg.get("graph_edges"),
                            "pauli_terms": stg.get("pauli_terms"),
                            "field_p": stg.get("field_p"),
                            "subset_size_r": stg.get("subset_size_r"),
                            "decoding_radius_ell": stg.get("decoding_radius_ell"),
                            "weight_angle": stg.get("weight_angle"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": def_m_dqi,
                            "error_budget": float(stg.get("error_budget", 1e-5)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "quantum_approximate_optimization",
                "qaoa",
                "maxcut_qaoa",
                "max_e3lin2_qaoa",
                "labs_qaoa",
                "ksat_qaoa",
                "sherrington_kirkpatrick_qaoa",
            ):
                pt_qaoa = (
                    "max_e3lin2"
                    if kind == "max_e3lin2_qaoa"
                    else (
                        "labs_merit_factor"
                        if kind == "labs_qaoa"
                        else (
                            "boolean_ksat"
                            if kind == "ksat_qaoa"
                            else (
                                "sherrington_kirkpatrick"
                                if kind == "sherrington_kirkpatrick_qaoa"
                                else stg.get("problem_type")
                            )
                        )
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "quantum_approximate_optimization",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", "ring_of_disagreements_c4"),
                            "problem_type": pt_qaoa,
                            "num_variables_n": stg.get("num_variables_n"),
                            "graph_edges": stg.get("graph_edges"),
                            "lin2_clauses": stg.get("lin2_clauses"),
                            "ksat_clauses": stg.get("ksat_clauses"),
                            "sk_couplings": stg.get("sk_couplings"),
                            "hamming_weight_k": stg.get("hamming_weight_k"),
                            "depth_p": stg.get("depth_p"),
                            "gammas": stg.get("gammas"),
                            "betas": stg.get("betas"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            if kind in (
                "adiabatic_algorithms",
                "quantum_annealing",
                "roland_cerf_search",
                "quantum_hamiltonian_descent",
                "adiabatic_pagerank",
                "adiabatic_linear_solver",
            ):
                import tqg

                pt_adiab = (
                    "local_adiabatic_unstructured_search"
                    if kind == "roland_cerf_search"
                    else (
                        "quantum_hamiltonian_descent"
                        if kind == "quantum_hamiltonian_descent"
                        else (
                            "adiabatic_pagerank"
                            if kind == "adiabatic_pagerank"
                            else (
                                "adiabatic_linear_system"
                                if kind == "adiabatic_linear_solver"
                                else stg.get("problem_type")
                            )
                        )
                    )
                )
                default_inst = (
                    "roland_cerf_search_4q_target1011"
                    if kind == "roland_cerf_search"
                    else (
                        "leng_wu_qhd_nonconvex_double_well_4q"
                        if kind == "quantum_hamiltonian_descent"
                        else (
                            "garnerone_pagerank_directed_4node"
                            if kind == "adiabatic_pagerank"
                            else (
                                "costa_an_lin_spd_linear_system_2q"
                                if kind == "adiabatic_linear_solver"
                                else "farhi_gapped_ising_chain_3"
                            )
                        )
                    )
                )
                sub = tqg.compile_subroutine(
                    {
                        "algorithm": "adiabatic_algorithms",
                        "language": {"source_language": stg.get("source_language", "qiskit")},
                        "parameters": {
                            "instance": stg.get("instance", default_inst),
                            "problem_type": pt_adiab,
                            "num_qubits_n": stg.get("num_qubits_n"),
                            "ising_z_terms": stg.get("ising_z_terms"),
                            "catalyst_xx_couplings": stg.get("catalyst_xx_couplings"),
                            "marked_bitstring": stg.get("marked_bitstring"),
                            "linear_matrix": stg.get("linear_matrix"),
                            "rhs_vector": stg.get("rhs_vector"),
                            "directed_web_edges": stg.get("directed_web_edges"),
                            "pagerank_damping_alpha": stg.get("pagerank_damping_alpha"),
                            "qhd_dimension_d": stg.get("qhd_dimension_d"),
                            "qhd_bits_per_dim": stg.get("qhd_bits_per_dim"),
                            "evolution_time": stg.get("evolution_time"),
                            "adiabatic_steps": stg.get("adiabatic_steps"),
                            "quadrature": stg.get("quadrature", "real"),
                        },
                        "hyperparameters": {
                            "method": stg.get("method", "auto"),
                            "error_budget": float(stg.get("error_budget", 1e-4)),
                        },
                    }
                )
                m_anc = sub.ir.num_ancilla_qubits
                m_disc = sub.ir.num_discard_qubits
                borrowed = pool.acquire_clean(m_anc) if m_anc > 0 else ()
                borrowed_disc = pool.acquire_clean(m_disc) if m_disc > 0 else ()
                wire_map = {}
                for loc_d, phys_d in zip(sub.ir.data_qubits, targets):
                    wire_map[loc_d] = phys_d
                for loc_a, phys_a in zip(sub.ir.ancilla_contract.ancilla_qubits, borrowed):
                    wire_map[loc_a] = phys_a
                for loc_b, phys_b in zip(sub.ir.ancilla_contract.discard_qubits, borrowed_disc):
                    wire_map[loc_b] = phys_b

                global_phase += float(sub.ir.global_phase)
                for inst in sub.ir.instructions:
                    instructions.append(
                        QuantumInstruction(inst.name, tuple(wire_map[q] for q in inst.qubits), inst.params)
                    )
                if m_anc > 0:
                    if sub.ancilla_contract.post_select_state is None:
                        pool.release_clean(borrowed)
                    else:
                        persistent_anc.extend(borrowed)
                        post_bits.append(sub.ancilla_contract.post_select_state)
                        subnorm *= sub.ancilla_contract.subnormalization
                if m_disc > 0:
                    persistent_disc.extend(borrowed_disc)
                continue

            raise ValueError(f"Unsupported DAG stage type '{kind}'.")

        contract = AncillaContract(
            ancilla_qubits=tuple(persistent_anc),
            post_select_state="".join(post_bits) if persistent_anc else None,
            subnormalization=subnorm,
            discard_qubits=tuple(persistent_disc),
        )
        ir = QuantumIRCircuit(
            num_qubits=pool.total_allocated_qubits,
            instructions=instructions,
            global_phase=global_phase,
            data_qubits=tuple(range(cursor)),
            ancilla_contract=contract,
            name=self.name,
            metadata={"registers": {k: list(v) for k, v in reg_wires.items()}},
        )
        compiled = CompiledSubroutine(
            name=self.name,
            algorithm_slug="dag_workflow",
            source_language="qiskit",
            ir=ir,
            diagnostics={"registers": {k: list(v) for k, v in reg_wires.items()}, "peak_ancillas": pool.peak_ancillas},
        )
        return compiled, reg_wires

    def run(self) -> ExecutionResult:
        compiled, _ = self.compile()
        plat_d = dict(self.platform)
        noise_d = dict(plat_d.pop("noise", {}))
        mit_d = dict(plat_d.pop("mitigation", {}))
        cfg = TQGConfig(
            name=self.name,
            algorithm="dag_workflow",
            language=LanguageConfig(target_language=plat_d.pop("target_language", "qiskit")),
            parameters={"observables": self.observables},
            platform=PlatformConfig(noise=NoiseConfig(**noise_d), mitigation=MitigationConfig(**mit_d), **plat_d),
        )
        return ExecutionEngine().execute(compiled, cfg)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubroutineDAG:
        return cls(
            name=str(data.get("name", "tqg_dag")),
            registers={str(k): int(v) for k, v in data["registers"].items()},
            stages=list(data["stages"]),
            platform=dict(data.get("platform", {})),
            observables=data.get("observables"),
        )

    @classmethod
    def from_yaml(cls, path_or_str: str | Path) -> SubroutineDAG:
        p = Path(str(path_or_str))
        raw = yaml.safe_load(p.read_text(encoding="utf-8") if (p.exists() and p.is_file()) else str(path_or_str))
        return cls.from_dict(raw)
