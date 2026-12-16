"""Verification and validation tests for Evolution Items 1 through 4."""

from __future__ import annotations

import math
import numpy as np

import tqg
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.variational import (
    build_hamiltonian_variational_ansatz,
    build_symbolic_time_dependent_subroutine,
)
from tqg.bridges.cross_language import openqasm3_to_ir, openqasm_to_ir
from tqg.languages.braket_tket_plugins import braket_to_ir, ir_to_braket_qasm3, ir_to_tket_dict, tket_dict_to_ir
from tqg.languages.pennylane_plugin import compute_observable_gradients, ir_to_pennylane_specs, pennylane_to_ir
from tqg.languages.qrisp_plugin import QrispSessionBuilder


def test_item_01_native_pennylane_engine_bidirectional_ir_and_gradients() -> None:
    ham = tqg.heisenberg_xyz(2, jx=0.8, jy=0.6, jz=1.1, hz=0.35)
    res = tqg.simulate_hamiltonian(
        ham,
        time=0.75,
        source_language="pennylane",
        target_language="pennylane",
        method="commuting_trotter",
        suzuki_order=2,
        initial_state="10",
        observables=[{"ZI": 1.0}],
    )
    assert res.executed_language == "pennylane"
    assert res.fidelity_vs_exact > 0.9999

    # Bidirectional IR <-> PennyLane specs unitary equivalence
    sub = tqg.build_hamiltonian_subroutine(ham, time=0.5, source_language="pennylane")
    specs = ir_to_pennylane_specs(sub.ir)
    rt_ir = pennylane_to_ir(specs, num_qubits=2, global_phase=sub.ir.global_phase)
    assert np.allclose(sub.to_unitary("big"), tqg.bridges.ir_to_unitary(rt_ir, "big"), atol=1e-11)

    # Exact Parameter-Shift gradient == Finite-Difference gradient to < 1e-6!
    ansatz = build_hamiltonian_variational_ansatz(ham, layers=1)
    pt = {name: 0.35 * (i + 1) for i, name in enumerate(ansatz.free_parameters)}
    g_ps = compute_observable_gradients(ansatz, pt, {"ZI": 1.0}, initial_state="10", method="parameter_shift")
    g_fd = compute_observable_gradients(ansatz, pt, {"ZI": 1.0}, initial_state="10", method="finite_diff")
    for k in pt:
        assert abs(g_ps[k] - g_fd[k]) < 1e-6


def test_item_02_native_qrisp_engine_quantum_variables_and_conjugation() -> None:
    ham = tqg.transverse_field_ising(3, j_coupling=0.9, h_field=0.5)
    res = tqg.simulate_hamiltonian(
        ham,
        time=0.6,
        source_language="qrisp",
        target_language="qrisp",
        initial_state="101",
    )
    assert res.executed_language == "qrisp"
    assert res.fidelity_vs_exact > 0.9999

    # Test QrispSessionBuilder QuantumVariable allocation + automatic compute-action-uncompute conjugation
    sess = QrispSessionBuilder("conj_test")
    qv = sess.allocate("reg", 2)
    comp = tqg.build_hamiltonian_subroutine({"XI": 0.7, "IX": 0.4}, time=0.5, source_language="qrisp")
    act = tqg.build_hamiltonian_subroutine({"ZZ": 0.9}, time=0.3, source_language="qrisp")
    sess.conjugate(comp, act, (qv,), (qv,))
    u_sess = tqg.bridges.ir_to_unitary(sess.to_ir(), "big")
    u_comp = comp.to_unitary("big")
    u_act = act.to_unitary("big")
    # Circuit order: comp -> act -> comp^\dagger => matrix u_comp^\dagger @ u_act @ u_comp
    assert np.allclose(u_sess, u_comp.conj().T @ u_act @ u_comp, atol=1e-11)


def test_item_03_braket_tket_plugins_and_openqasm3_roundtrip_importer() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings({"II": -0.25, "ZZ": 0.9, "XY": 0.45})

    # 1. Concrete & symbolic OpenQASM 3.0 roundtrip (ir -> openqasm3 -> openqasm3_to_ir -> ir)
    sym_sub = tqg.build_hamiltonian_subroutine(ham, time="1.5 * theta", source_language="qiskit", trotter_steps=2)
    qasm3_str = sym_sub.to_language("openqasm3")
    imported_ir = openqasm3_to_ir(qasm3_str)
    assert imported_ir.free_parameters == ("theta",)
    u_orig = sym_sub.bind_parameters({"theta": 0.4}).to_unitary("big")
    u_imp = tqg.bridges.ir_to_unitary(imported_ir.bind_parameters({"theta": 0.4}), "big")
    assert np.allclose(u_orig, u_imp, atol=1e-11)

    # OpenQASM 2.0 roundtrip
    conc_sub = sym_sub.bind_parameters({"theta": 0.4})
    qasm2_str = conc_sub.to_language("openqasm2")
    u_imp2 = tqg.bridges.ir_to_unitary(openqasm_to_ir(qasm2_str), "big")
    # OpenQASM 2 omits gphase, so check up to global phase
    overlap = abs(np.trace(u_orig.conj().T @ u_imp2)) / 4.0
    assert abs(overlap - 1.0) < 1e-11

    # 2. Amazon Braket & Quantinuum TKET plugins execution & bidirectional roundtrip
    for target_sdk in ("braket", "tket"):
        r = tqg.simulate_hamiltonian(ham, time=0.6, target_language=target_sdk, initial_state="01")
        assert r.executed_language == target_sdk
        assert r.fidelity_vs_exact > 0.9999

    tk_dict = ir_to_tket_dict(sym_sub.ir)
    tk_rt = tket_dict_to_ir(tk_dict).bind_parameters({"theta": 0.4})
    assert np.allclose(u_orig, tqg.bridges.ir_to_unitary(tk_rt, "big"), atol=1e-11)

    bk_qasm = ir_to_braket_qasm3(sym_sub.ir)
    bk_rt = braket_to_ir(bk_qasm).bind_parameters({"theta": 0.4})
    assert np.allclose(u_orig, tqg.bridges.ir_to_unitary(bk_rt, "big"), atol=1e-11)


def test_item_04_nonlinear_symbolic_qiskit_cirq_and_symbolic_time_dependent() -> None:
    # 1. Non-linear symbolic expressions (Omega * cos(w * tau)) compiled once, bound to concrete pulses,
    #    and exported directly to Qiskit ParameterExpression (.cos()) and Cirq!
    td_sub = build_symbolic_time_dependent_subroutine(
        components=[
            ("Omega * cos(w * tau)", {"XI": 1.0, "IX": 1.0}),
            ("J_zz", {"ZZ": 1.0}),
        ],
        evolution_time=0.8,
        steps=12,
    )
    assert set(td_sub.free_parameters) == {"J_zz", "Omega", "w"}

    # Verify Qiskit ParameterExpression export handles non-linear cos(w * tau_mid)!
    q_param_qc = td_sub.to_qiskit_circuit()
    assert len(q_param_qc.parameters) == 3

    # Bind pulse parameters and compare against high-res TimeDependentHamiltonian exact propagator
    Omega_v, w_v, J_v = 0.7, 1.8, 0.9
    bound = td_sub.bind_parameters({"Omega": Omega_v, "w": w_v, "J_zz": J_v})

    ref_td = tqg.TimeDependentHamiltonian(
        num_qubits=2,
        components=[
            (lambda tau: Omega_v * math.cos(w_v * tau), tqg.PauliHamiltonian.from_pauli_strings({"XI": 1.0, "IX": 1.0})),
            (lambda _tau: J_v, tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 1.0})),
        ],
    )
    u_exact = ref_td.exact_unitary(0.8, endianness="big")
    u_sim = bound.to_unitary("big")
    assert np.linalg.norm(u_sim - u_exact, ord=2) < 2e-3
