"""Example 08: Partition Functions (Complex-Ising IQP, Quantum Gibbs Free Energy, Potts/Tutte & Gauss Sums).

Demonstrates TQG's sixth Quantum Algorithm Zoo reference implementation (`partition_functions`)
across:
1. BQP-complete Complex-Coupling Sherrington–Kirkpatrick Spin-Glass Partition Function in Native Cirq
   [Van den Nest, Dür, Raussendorf & Briegel, Zoo #113; Lidar, Zoo #67]
2. Non-Commuting Quantum Transverse-Field Ising Partition Function Z(beta) = Tr(exp(-beta H)) & Free Energy
   via Single-Ancilla GQSP Modified-Bessel & Poulin–Wocjan Telescoping [Zoo #121, #307, #433]
3. Exact Cross-Model Ising == Q=2 Potts Duality & Arad–Landau Tensor-Network Contraction [Zoo #3, #112]
4. Superpolynomial-in-Q Cyclotomic ICCC Potts Partition Function via Quantum Gauss Sums [Geraci & Lidar, Zoo #47]
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. BQP-Complete Complex-Temperature Spin Glass in Native Cirq (Control-Free Van den Nest [Zoo #113])
    sk_res = tqg.estimate_ising_partition_function(
        "k4_spin_glass",
        beta=0.65j,
        method="vdn_cluster_spin",
        source_language="cirq",
        target_language="cirq",
    )
    print(
        f"1. Cirq Control-Free SK Spin-Glass Z(0.65i): "
        f"est={sk_res.diagnostics['estimated_partition_real']:.6f} + {sk_res.diagnostics['estimated_partition_imag']:.6f}i "
        f"(exact={sk_res.diagnostics['exact_partition_real']:.6f} + {sk_res.diagnostics['exact_partition_imag']:.6f}i), "
        f"2Q gates={sk_res.resources['two_qubit_gates']}"
    )

    # 2. Non-Commuting Quantum TFIM Partition Function & Helmholtz Free Energy [Poulin & Wocjan, Zoo #121]
    ham_tfim = tqg.transverse_field_ising(2, j_coupling=1.0, h_field=0.75)
    fe_res = tqg.estimate_free_energy(ham_tfim, beta=1.25, method="qsvt_gibbs_trace")
    print(
        f"2. Quantum TFIM (beta=1.25): Z_est={fe_res.diagnostics['estimated_partition_real']:.6f} "
        f"(exact={fe_res.diagnostics['exact_partition_real']:.6f}), "
        f"F_est={fe_res.diagnostics['estimated_helmholtz_free_energy']:.6f} "
        f"(exact={fe_res.diagnostics['exact_helmholtz_free_energy']:.6f})"
    )

    # 3. Treewidth-Compressed Arad-Landau Tensor-Network Contraction on 6-Spin 2x3 Lattice [Zoo #112]
    tn_res = tqg.estimate_ising_partition_function(
        "square_2x3",
        beta=0.5,
        method="tensor_network_contraction",
    )
    print(
        f"3. Arad-Landau 2x3 Ising Tensor-Network (6 spins -> {tn_res.resources['num_qubits']} circuit qubits!): "
        f"Z_est={tn_res.diagnostics['estimated_partition_real']:.6f} "
        f"(exact={tn_res.diagnostics['exact_partition_real']:.6f})"
    )

    # 4. Cyclotomic ICCC Potts Partition Function via Quantum Gauss Sum [Geraci & Lidar, Zoo #47]
    iccc_res = tqg.estimate_potts_partition_function("iccc_7", potts_coupling=0.6)
    print(
        f"4. Geraci-Lidar ICCC(Q=7) Gauss-Sum Potts: "
        f"GaussSum_imag={iccc_res.diagnostics['estimated_gauss_sum_imag']:.6f}, "
        f"Z_est={iccc_res.diagnostics['estimated_partition_real']:.6f} "
        f"(exact={iccc_res.diagnostics['exact_partition_real']:.6f})"
    )


if __name__ == "__main__":
    main()
