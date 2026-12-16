"""Verification of Qiskit-to-Cirq cross-language subroutine bridge and Cirq manual workflows."""

from __future__ import annotations

import cirq
import numpy as np
import pytest

import tqg


@pytest.mark.parametrize("bridge_mode", ["ir_direct", "openqasm2", "unitary"])
def test_qiskit_cirq_phase_exact_unitary_equivalence(bridge_mode: str) -> None:
    # Include non-zero identity term (-0.45 II) to rigorously test global phase preservation!
    ham = tqg.PauliHamiltonian.from_pauli_strings(
        {"II": -0.45, "ZZ": 0.8, "XI": 0.35, "IY": -0.25, "XY": 0.4}
    )
    sub = tqg.compile_subroutine(
        {
            "name": "bridge_check",
            "language": {
                "source_language": "qiskit",
                "target_language": "cirq",
                "bridge_mode": bridge_mode,
            },
            "parameters": {"hamiltonian": ham, "evolution_time": 0.95},
            "hyperparameters": {"method": "suzuki_trotter", "suzuki_order": 2, "trotter_steps": 3},
        }
    )

    u_qiskit = sub.to_unitary(endianness="big")
    cirq_circuit = sub.to_language("cirq", bridge_mode=bridge_mode)
    u_cirq = cirq.unitary(cirq_circuit)
    assert np.allclose(u_qiskit, u_cirq, atol=1e-11)


def test_cirq_subroutine_gate_controls_inverse_powers_and_ancillas() -> None:
    qs = cirq.LineQubit.range(2)
    ctrl = cirq.NamedQubit("ctrl")
    h_cirq = -0.6 * cirq.PauliString() + 0.9 * cirq.Z(qs[0]) * cirq.Z(qs[1]) + 0.4 * cirq.X(qs[0])

    sub = tqg.compile_subroutine(
        {
            "language": {"source_language": "qiskit", "target_language": "cirq"},
            "parameters": {"hamiltonian": h_cirq, "evolution_time": 0.7},
            "hyperparameters": {"method": "exact_matrix"},
        }
    )
    gate = sub.to_cirq_gate()

    # 1. U * U^{-1} == I in Cirq
    inv_check = cirq.Circuit(gate.on(*qs), (gate ** -1).on(*qs))
    assert np.allclose(cirq.unitary(inv_check), np.eye(4), atol=1e-11)

    # 2. Controlled gate preserves global -> relative phase kickback in Hadamard test
    ht = cirq.Circuit(cirq.X(qs[1]), cirq.H(ctrl), gate.on(*qs).controlled_by(ctrl), cirq.H(ctrl))
    sv = cirq.Simulator(dtype=np.complex128).simulate(ht, qubit_order=[ctrl, *qs]).final_state_vector
    p0 = float(np.sum(np.abs(sv[:4]) ** 2))
    re_cirq = 2.0 * p0 - 1.0

    psi_01 = np.array([0.0, 1.0, 0.0, 0.0], dtype=complex)
    u_exact = sub.diagnostics["exact_reference_unitary"]
    re_exact = float(np.real(np.vdot(psi_01, u_exact @ psi_01)))
    assert abs(re_cirq - re_exact) < 1e-11

    # 3. Qubitization + Jacobi-Anger QSP executed directly on Cirq Simulator via tqg.run
    res_qsp_cirq = tqg.run(
        {
            "language": {"source_language": "qiskit", "target_language": "cirq"},
            "parameters": {
                "hamiltonian": tqg.h2_molecular_hamiltonian("2qubit"),
                "evolution_time": 1.1,
                "initial_state": "10",
                "observables": [{"ZI": 1.0}, {"XX": 1.0}],
            },
            "hyperparameters": {"method": "qubitization_qsp", "error_budget": 1e-8},
            "platform": {"provider": "cirq_simulator", "mode": "statevector"},
        }
    )
    assert res_qsp_cirq.executed_language == "cirq"
    assert res_qsp_cirq.fidelity_vs_exact > 1.0 - 1e-9
