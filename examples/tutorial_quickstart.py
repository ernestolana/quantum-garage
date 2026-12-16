"""TQG Tutorial Quickstart: Simulate a 4-qubit Ising magnet as a reusable quantum subroutine.

Run:  python examples/tutorial_quickstart.py
"""

from __future__ import annotations

import numpy as np

import tqg


def main() -> None:
    # Step 1 - Describe the physics: a 4-spin transverse-field Ising chain.
    ham = tqg.transverse_field_ising(4, j_coupling=1.0, h_field=0.7)
    print(f"[1] Hamiltonian: {ham.num_qubits} qubits, {len(ham.terms)} Pauli terms")

    # Step 2 - Compile exp(-i H t) into a reusable, language-neutral subroutine.
    sub = tqg.build_hamiltonian_subroutine(
        ham, time=0.8, method="suzuki_trotter", suzuki_order=2, error_budget=1e-4
    )
    print(f"[2] Compiled: {sub.num_qubits} qubits, {len(sub.ir.instructions)} gates")

    # Step 3 - Check it against the exact propagator.
    from scipy.linalg import expm

    u_exact = expm(-1j * 0.8 * ham.to_matrix(endianness="big"))
    u_tqg = sub.to_unitary("big")
    phase = np.vdot(u_exact.ravel(), u_tqg.ravel())
    phase /= abs(phase)
    err = np.linalg.norm(u_tqg - phase * u_exact, 2)
    print(f"[3] Operator-norm error vs exact: {err:.2e}")

    # Step 4 - Export to other languages.
    qasm = sub.to_language("openqasm3")
    print(f"[4] OpenQASM 3 export: {len(qasm.splitlines())} lines; Cirq circuit: "
          f"{len(sub.to_cirq_circuit())} moments")

    # Step 5 - Run on a simulator and read observables.
    res = tqg.simulate_hamiltonian(
        ham,
        time=0.8,
        initial_state="0000",
        observables=[{"ZIII": 1.0}, {"ZZII": 1.0}],
        error_budget=1e-5,
    )
    print(f"[5] fidelity={res.fidelity_vs_exact:.8f}  <Z0>={res.expectation_values[0]:+.4f}  "
          f"<Z0Z1>={res.expectation_values[1]:+.4f}")


if __name__ == "__main__":
    main()
