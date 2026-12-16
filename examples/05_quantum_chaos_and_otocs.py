"""Example 05: Quantum Chaos and Dynamical Correlations across Qiskit & Cirq.

Demonstrates TQG's third Quantum Algorithm Zoo reference implementation
(`quantum_chaos_and_dynamical_correlations`) across DQC1 infinite-temperature OTOCs,
Swingle control-free interferometers, Haar-averaged Loschmidt echoes, QPE Local Density
of States (LDOS), and 60-qubit 1D Haar brickwork classical window propagation.
"""

from __future__ import annotations

import tqg


def main() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings(
        {"ZZ": -1.0, "XI": -1.05, "IX": -1.05, "ZI": -0.5, "IZ": -0.5},
        label="MixedFieldIsing_2q",
    )

    # 1. Scrambling & Chaos Profile (OTOC, Loschmidt echo, MSS bound, SFF)
    ana = tqg.analyze_quantum_chaos_and_correlations(
        ham,
        operator_w="Z0",
        operator_v="X1",
        times=[0.0, 0.5, 1.0],
        beta=1.2,
    )
    print(
        f"1. Exact OTOC(t=1.0) = {ana['otoc_infinite_temp'][-1]:.6f}, "
        f"Scrambling <[W(t),V]^2>/2 = {ana['scrambling_commutator_sq'][-1]:.6f}, "
        f"MSS Bound Satisfied = {ana['satisfies_mss_bound']}"
    )

    # 2. Infinite-Temperature DQC1 OTOC via Swingle Control-Free Interferometer [Zoo #607]
    otoc_res = tqg.estimate_otoc(
        ham,
        time=1.0,
        operator_w="Z0",
        operator_v="X1",
        ensemble="infinite_temperature",
        method="swingle_interferometric",
        error_budget=1e-5,
    )
    print(
        f"2. Swingle DQC1 OTOC(t=1.0): Re[F] = {otoc_res.expectation_values[0]:.6f} "
        f"(exact = {otoc_res.diagnostics['exact_correlator_real']:.6f}), "
        f"2Q gates = {otoc_res.resources['two_qubit_gates']}"
    )

    # 3. Haar-Averaged Loschmidt Echo Fidelity Decay in Cirq [Poulin et al., Zoo #606]
    echo_cirq = tqg.estimate_loschmidt_echo(
        ham,
        time=0.8,
        perturbation={"ZI": 0.9, "IX": 0.5},
        perturbation_strength=0.35,
        ensemble="infinite_temperature",
        source_language="cirq",
        target_language="cirq",
        error_budget=1e-4,
    )
    print(
        f"3. Cirq Native Haar-Averaged Fidelity Decay: "
        f"F_bar = {echo_cirq.diagnostics['estimated_haar_averaged_fidelity']:.6f} "
        f"(exact = {echo_cirq.diagnostics['exact_haar_averaged_fidelity']:.6f})"
    )

    # 4. 60-Qubit 1D Haar-Random Brickwork Classical Window Propagation [Lewis et al., Zoo #611]
    bw_60q = tqg.estimate_1d_brickwork_otoc_classical(
        60,
        depth=5,
        operator_w="Z30",
        operator_v="X32",
        seed=42,
    )
    print(
        f"4. 60-Qubit 1D Brickwork Window Propagation (depth=5, window={bw_60q['window_qubits']}q): "
        f"OTOC^(1) = {bw_60q['otoc_estimate']:.6f}"
    )


if __name__ == "__main__":
    main()
