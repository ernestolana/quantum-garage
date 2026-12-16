"""Example 01: Deep Tuning of the Qiskit Hamiltonian Simulation Subroutine in TQG.

Benchmarks product formulas, commuting cliques, qDRIFT channel ensembles, LCU Taylor
block-encoding, Qubitization + Jacobi-Anger QSP, interaction picture, hardware topology
compilation, and noisy density-matrix emulation on a unified problem specification.
"""

from __future__ import annotations

import tqg


def main() -> None:
    ham = tqg.heisenberg_xyz(num_qubits=2, jx=0.9, jy=0.6, jz=1.2, hz=0.35)
    t_evol = 0.85

    print("=== 1. Comparing Synthesis Methods on 2-Qubit Anisotropic Heisenberg Model ===")
    methods = [
        ("lie_trotter", {"error_budget": 1e-3}),
        ("suzuki_trotter", {"suzuki_order": 2, "error_budget": 1e-4}),
        ("commuting_trotter", {"suzuki_order": 4, "error_budget": 1e-5}),
        ("qdrift", {"qdrift_samples": 160, "qdrift_ensemble_size": 40, "random_seed": 7}),
        ("lcu_taylor", {"error_budget": 1e-6}),
        ("qubitization_qsp", {"error_budget": 1e-8}),
        ("interaction_picture", {"error_budget": 1e-4}),
        ("exact_matrix", {}),
    ]

    for method_name, hp_extra in methods:
        res = tqg.run(
            {
                "name": f"heis_{method_name}",
                "parameters": {
                    "hamiltonian": ham,
                    "evolution_time": t_evol,
                    "initial_state": "10",
                    "observables": [{"ZI": 1.0}, {"ZZ": 1.0}],
                },
                "hyperparameters": {"method": method_name, **hp_extra},
            }
        )
        print(
            f"  {method_name:<20} | qubits={res.resources['num_qubits']} "
            f"(anc={res.resources['num_ancilla_qubits']}) | "
            f"2Q_gates={res.resources['two_qubit_gates']:<4} | "
            f"fidelity={res.fidelity_vs_exact:.8f} | <Z0>={res.expectation_values[0]:+.4f}"
        )

    print("\n=== 2. Hardware Topology Dry-Run & Noisy Simulation ===")
    tfim_4q = tqg.transverse_field_ising(4, j_coupling=1.0, h_field=0.5)
    noisy_res = tqg.run(
        {
            "parameters": {
                "hamiltonian": tfim_4q,
                "evolution_time": 0.5,
                "initial_state": "0000",
                "observables": [{"ZIII": 1.0}],
            },
            "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 2, "trotter_steps": 3},
            "compilation": {"optimization_level": 2, "coupling_map": "linear"},
            "platform": {
                "mode": "density_matrix",
                "noise": {
                    "enabled": True,
                    "one_qubit_depolarizing": 0.001,
                    "two_qubit_depolarizing": 0.008,
                },
            },
        }
    )
    print(
        f"  Linear-mapped noisy TFIM (4q): 2Q_gates={noisy_res.resources['two_qubit_gates']}, "
        f"noisy fidelity={noisy_res.fidelity_vs_exact:.5f}, <Z0>={noisy_res.expectation_values[0]:+.4f}"
    )


if __name__ == "__main__":
    main()
