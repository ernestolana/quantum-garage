"""Verification and validation tests for Evolution Items 5 through 10."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Statevector

import tqg
from tqg.core.ancilla import PooledCircuitBuilder
from tqg.core.block_encoding import build_mottonen_prep_circuit, compute_alias_table
from tqg.core.gqsp import compute_gqsp_su2_gates, evaluate_gqsp_scalar
from tqg.resource_estimation import estimate_fault_tolerant_resources


def test_item_05_sparse_mottonen_prep_and_coherent_alias_sampling() -> None:
    rng = np.random.default_rng(42)
    weights = rng.uniform(0.05, 2.0, size=11)

    # 1. Exact Vose-Walker alias table reconstruction
    keep, alias = compute_alias_table(weights)
    L = len(weights)
    reconstructed = np.zeros(L, dtype=float)
    for k in range(L):
        reconstructed[k] += keep[k] / L
        reconstructed[alias[k]] += (1.0 - keep[k]) / L
    assert np.allclose(reconstructed, weights / np.sum(weights), atol=1e-13)

    # 2. Sparse gate-level Möttönen PREP (zero UnitaryGate matrices, pure ry + cx!)
    amps = np.sqrt(np.pad(weights, (0, 16 - L)) / np.sum(weights))
    prep_qc = build_mottonen_prep_circuit(amps)
    assert set(prep_qc.count_ops().keys()) <= {"ry", "cx"}
    sv = Statevector.from_label("0000").evolve(prep_qc).data
    assert np.allclose(sv.real, amps, atol=1e-12)
    assert np.allclose(sv.imag, 0.0, atol=1e-12)


def test_item_06_unary_iteration_select_in_lcu_and_qubitization() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings(
        {"II": 0.25, "ZI": -0.4, "XX": 0.55, "YY": -0.3, "ZZ": 0.45}
    )
    res_lcu = tqg.simulate_hamiltonian(
        ham,
        time=0.6,
        source_language="qiskit",
        method="lcu_taylor",
        prep_strategy="mottonen",
        select_strategy="unary_iteration",
        error_budget=1e-7,
        initial_state="10",
    )
    assert res_lcu.fidelity_vs_exact > 1.0 - 1e-8
    assert res_lcu.diagnostics["prep_strategy"] == "mottonen"
    assert res_lcu.diagnostics["select_strategy"] == "unary_iteration"


def test_item_07_single_ancilla_gqsp_motlagh_wiebe() -> None:
    # 1. Scalar Laurent polynomial verification of GQSP SU(2) stripping
    import scipy.special

    tau = 1.8
    d = 12
    raw = np.array([((-1.0j) ** abs(k)) * scipy.special.jv(abs(k), tau) for k in range(-d, d + 1)], dtype=complex)
    scale = 0.999
    r_gates = compute_gqsp_su2_gates(scale * raw)
    for theta in np.linspace(0.0, np.pi, 9):
        z = np.exp(1.0j * theta)
        got = evaluate_gqsp_scalar(r_gates, z, d)
        target = scale * np.exp(-1.0j * tau * np.cos(theta))
        assert abs(got - target) < 1e-7

    # 2. Full Single-Ancilla GQSP Hamiltonian Simulation (1 QSP ancilla, >99.9% success probability!)
    ham = tqg.h2_molecular_hamiltonian("2qubit")
    res_gqsp = tqg.simulate_hamiltonian(
        ham,
        time=1.2,
        source_language="qiskit",
        method="gqsp",
        error_budget=1e-8,
        initial_state="01",
    )
    assert res_gqsp.diagnostics["gqsp_ancilla_qubits"] == 1
    assert res_gqsp.post_selection_probability > 0.998
    assert res_gqsp.fidelity_vs_exact > 1.0 - 1e-8


def test_item_08_fixed_point_amplitude_amplification_no_overrotation() -> None:
    ham = tqg.h2_molecular_hamiltonian("2qubit")
    sub_lcu = tqg.build_hamiltonian_subroutine(
        ham,
        time=0.85,
        source_language="qiskit",
        method="lcu_taylor",
        error_budget=1e-7,
    )
    # Apply high-round Fixed-Point AA (L=3 => 7 queries): standard Grover/OAA would over-rotate,
    # whereas Yoder-Low-Chuang FPAA stays strictly inside the high-probability passband!
    fp_sub = sub_lcu.amplify_fixed_point(target_delta=0.1, rounds=3)
    res_fp = tqg.ExecutionEngine().execute(
        fp_sub,
        tqg.TQGConfig(parameters={"hamiltonian": ham, "evolution_time": 0.85, "initial_state": "01"}),
    )
    assert res_fp.post_selection_probability >= 1.0 - 0.1**2 - 1e-3
    assert res_fp.fidelity_vs_exact > 1.0 - 1e-8


def test_item_09_ancilla_pool_reuses_clean_workspace_wires() -> None:
    ham1 = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 0.8, "XI": 0.4})
    ham2 = tqg.PauliHamiltonian.from_pauli_strings({"XX": 0.6, "IZ": -0.5})

    # Amplify two LCU subroutines to ~unit success probability, then compose sequentially with reset/reuse
    s1 = tqg.build_hamiltonian_subroutine(ham1, time=0.4, method="gqsp", error_budget=1e-6)
    s2 = tqg.build_hamiltonian_subroutine(ham2, time=0.4, method="gqsp", error_budget=1e-6)
    m1 = s1.ir.num_ancilla_qubits
    m2 = s2.ir.num_ancilla_qubits
    assert m1 >= 2 and m2 >= 2

    builder = PooledCircuitBuilder(num_system_qubits=2, name="recycled_two_stage")
    builder.append_subroutine(s1, ancillas_uncomputed=True)
    builder.append_subroutine(s2, ancillas_uncomputed=True)
    combined = builder.build_subroutine()

    # Without pooling, width would be 2 + m1 + m2; with AncillaPool recycling, width is 2 + max(m1, m2)!
    assert combined.num_qubits == 2 + max(m1, m2)
    assert combined.num_qubits < 2 + m1 + m2


def test_item_10_logical_resource_estimation_100q_and_llvm_qir_export() -> None:
    # 1. Scale analytically to a 100-qubit Transverse-Field Ising chain in milliseconds!
    ham_100q = tqg.transverse_field_ising(100, j_coupling=1.0, h_field=0.5)
    report = estimate_fault_tolerant_resources(ham_100q, evolution_time=10.0, method="gqsp", error_budget=1e-8)
    assert report.logical_data_qubits == 100
    assert report.t_gates_total > 0
    assert report.surface_code_distance >= 7
    assert report.physical_qubits_est > 10_000

    # Also test compilation_mode="resource_only" via TQGConfig
    cfg = tqg.TQGConfig(
        parameters={"hamiltonian": ham_100q, "evolution_time": 5.0},
        hyperparameters={"method": "gqsp", "error_budget": 1e-6},
        compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
    )
    sub_re = tqg.compile_subroutine(cfg)
    assert sub_re.diagnostics["resource_estimate"]["logical_data_qubits"] == 100

    # 2. LLVM QIR Base Profile (.ll) export check
    small_sub = tqg.build_hamiltonian_subroutine({"ZZ": 1.0, "XI": 0.5}, time=0.5, trotter_steps=1)
    qir_ll = small_sub.to_language("qir")
    assert "%Qubit = type opaque" in qir_ll
    assert "@__quantum__qis__cnot__body" in qir_ll
    assert '"qir_profiles"="base_profile"' in qir_ll
