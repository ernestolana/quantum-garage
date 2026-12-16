"""Example 03: OS Feasibility Showcase — Fermionic H2 Dynamics & Thermal Operator Fourier Transform.

Demonstrates why TQG's subroutine abstraction (controlled, powered, and invertible across SDKs)
serves as an operating system primitive for higher-level algorithms:
1. Second-quantized Fermionic hopping + Hubbard interaction mapped via Jordan-Wigner.
2. Operator Fourier Transform (the core subroutine consumer in Chen et al. 2023 /
   Classiq's Quantum Thermal State Preparation) built by composing controlled powered
   TQG HamiltonianSimulation subroutines inside Cirq!
"""

from __future__ import annotations

import math
import cirq
import numpy as np
import tqg


def run_fermionic_demo() -> None:
    # 2-mode spinless fermion hopping + interaction: -t_hop (a_0^+ a_1 + a_1^+ a_0) + U n_0 n_1
    ferm_h = tqg.FermionicHamiltonian(
        num_modes=2,
        one_body={(0, 1): -0.8, (1, 0): -0.8},
        two_body={(0, 1, 1, 0): 1.2, (1, 0, 0, 1): 1.2},  # n_0 n_1 = a_0^+ a_1^+ a_1 a_0
        constant=0.15,
        label="FermionDimers_2m",
    )
    res = tqg.run(
        {
            "language": {"source_language": "qiskit", "target_language": "cirq"},
            "parameters": {
                "hamiltonian": ferm_h,
                "evolution_time": 0.9,
                "initial_state": "10",  # 1 fermion in orbital 0
                "observables": [{"ZI": 1.0}, {"IZ": 1.0}],
            },
            "hyperparameters": {"method": "qubitization_qsp", "error_budget": 1e-8},
        }
    )
    print(
        f"1. Fermionic Jordan-Wigner + Qubitization QSP (executed in Cirq): "
        f"fidelity={res.fidelity_vs_exact:.8f}, <Z0, Z1>={[round(x, 4) for x in res.expectation_values]}"
    )


def run_operator_fourier_transform_demo() -> None:
    """Reproduce the Operator Fourier Transform primitive from Thermal State Preparation
    using TQG's controlled, invertible HamiltonianSimulation subroutine inside Cirq.

    Toy Hamiltonian from Classiq's thermal tutorial: H = Z_0 Z_1 + Z_1 (eigenvalues +2, 0, -2, 0).
    Applying jump operator O = H_0 (x) H_1 from |00> (E_0 = +2) jumps to E = 0 (Delta w = -2)
    and E = -2 (Delta w = -4).
    """
    ham = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 1.0, "IZ": 1.0}, label="ThermalToyH")
    n_freq = 4
    N = 1 << n_freq
    w0 = 1.0  # Energy resolution bin = 1.0 => t0 = 2*pi / (N * w0)
    t0 = 2.0 * math.pi / (N * w0)

    freq_qs = cirq.LineQubit.range(n_freq)
    sys_qs = [cirq.LineQubit(10), cirq.LineQubit(11)]

    oft_circuit = cirq.Circuit()
    # Uniform superposition over frequency/time register
    oft_circuit.append(cirq.H.on_each(*freq_qs))

    # Pre-jump evolution: e^{-i H t} where t = sum_b 2^b * b_bit * t0
    # Note: freq_qs[0] is MSB in Cirq QFT convention, so bit index k has weight 2^{n_freq - 1 - k}
    forward_gates = []
    for k in range(n_freq):
        power_time = (1 << (n_freq - 1 - k)) * t0
        sub = tqg.compile_subroutine(
            {
                "name": f"U_2pow{n_freq - 1 - k}",
                "parameters": {"hamiltonian": ham, "evolution_time": power_time},
                "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 1, "trotter_steps": 1},
            }
        )
        gate = sub.to_cirq_gate()
        forward_gates.append((freq_qs[k], gate))
        oft_circuit.append(gate.on(*sys_qs).controlled_by(freq_qs[k]))

    # Apply scrambling jump operator A = H (x) H on system register
    oft_circuit.append([cirq.H(sys_qs[0]), cirq.H(sys_qs[1])])

    # Post-jump evolution: e^{+i H t} O e^{-i H t} (within_apply pattern)
    for ctrl_q, gate in reversed(forward_gates):
        oft_circuit.append((gate ** -1).on(*sys_qs).controlled_by(ctrl_q))

    # Inverse QFT on frequency register extracts Bohr energy difference Delta E
    oft_circuit.append(cirq.qft(*freq_qs, inverse=True))

    sv = cirq.Simulator(dtype=np.complex128).simulate(oft_circuit, qubit_order=[*freq_qs, *sys_qs]).final_state_vector
    probs_freq = np.sum(np.abs(sv.reshape(N, 4)) ** 2, axis=1)

    print("2. Thermal Operator Fourier Transform Bohr Frequency Spectrum (from |00>, E=+2):")
    for idx in np.argsort(probs_freq)[::-1][:4]:
        signed_bin = idx if idx < N // 2 else idx - N
        delta_omega = signed_bin * w0
        print(f"   Bohr shift Delta_omega = {delta_omega:+4.1f}  |  probability = {probs_freq[idx]:.4f}")


if __name__ == "__main__":
    run_fermionic_demo()
    run_operator_fourier_transform_demo()
