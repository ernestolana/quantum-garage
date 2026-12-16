"""Example 02: Using the Qiskit Hamiltonian Simulation Subroutine Directly in Cirq.

Demonstrates:
1. Passing a Cirq ``PauliSum`` into TQG and exporting a phase-exact ``cirq.Circuit``.
2. Wrapping the compiled subroutine as a ``TQGSubroutineGate`` inside a Cirq Hadamard test
   to extract real(⟨ψ|e^{-iHt}|ψ⟩) including global-to-relative phase kickback!
3. Executing directly via ``tqg.run`` with ``target_language='cirq'``.
"""

from __future__ import annotations

import cirq
import numpy as np
import tqg


def main() -> None:
    # 1. Cirq PauliSum -> Qiskit synthesis -> Cirq Circuit
    qs = cirq.LineQubit.range(2)
    h_cirq = (
        -0.4 * cirq.PauliString()  # Identity energy offset!
        + 0.7 * cirq.Z(qs[0]) * cirq.Z(qs[1])
        + 0.35 * (cirq.X(qs[0]) + cirq.X(qs[1]))
    )
    t_evol = 1.1

    sub = tqg.compile_subroutine(
        {
            "name": "cirq_ising_sub",
            "language": {"source_language": "qiskit", "target_language": "cirq"},
            "parameters": {"hamiltonian": h_cirq, "evolution_time": t_evol},
            "hyperparameters": {"method": "suzuki_trotter", "suzuki_order": 4, "trotter_steps": 4},
        }
    )

    cirq_circuit = sub.to_cirq_circuit(qubits=qs)
    sv_cirq = cirq.Simulator(dtype=np.complex128).simulate(cirq_circuit, qubit_order=qs).final_state_vector
    sv_exact = sub.diagnostics["exact_reference_statevector"]
    print(f"1. Statevector L2 error in Cirq vs exact exp(-iHt)|00>: {np.linalg.norm(sv_cirq - sv_exact):.3e}")

    # 2. Controlled TQGSubroutineGate inside a Cirq Hadamard Test
    ctrl = cirq.NamedQubit("anc_ctrl")
    u_gate = sub.to_cirq_gate()

    hadamard_test = cirq.Circuit(
        cirq.X(qs[0]),                        # Prepare |psi> = |10>
        cirq.H(ctrl),
        u_gate.on(*qs).controlled_by(ctrl),   # Controlled e^{-iHt} (tests global phase kickback!)
        cirq.H(ctrl),
    )
    ht_sv = cirq.Simulator(dtype=np.complex128).simulate(hadamard_test, qubit_order=[ctrl, *qs]).final_state_vector
    prob_0 = float(np.sum(np.abs(ht_sv[:4]) ** 2))
    re_loschmidt_cirq = 2.0 * prob_0 - 1.0

    psi_10 = np.array([0.0, 0.0, 1.0, 0.0], dtype=complex)
    u_exact = sub.diagnostics["exact_reference_unitary"]
    re_loschmidt_exact = float(np.real(np.vdot(psi_10, u_exact @ psi_10)))
    print(
        f"2. Hadamard Test Re<10|e^(-iHt)|10>: Cirq={re_loschmidt_cirq:+.6f} "
        f"| Exact={re_loschmidt_exact:+.6f} | Diff={abs(re_loschmidt_cirq - re_loschmidt_exact):.3e}"
    )


if __name__ == "__main__":
    main()
