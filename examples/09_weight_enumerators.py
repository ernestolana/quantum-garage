"""Example 09: Weight Enumerators (BQP/DQC1 QWGTs, MacWilliams Duals, Cyclotomic Cyclic Codes & Shor-Laflamme QEC).

Demonstrates TQG's seventh Quantum Algorithm Zoo reference implementation (`weight_enumerators`)
across:
1. BQP-complete Knill-Laflamme Quadratically Signed Weight Enumerators S(A, lwtr(A), 4, 3) in Native Cirq
   [Knill & Laflamme (2001), Zoo #65]
2. High-Rate Hamming [7, 4, 3] Classical & Dual Weight Enumerators via MacWilliams Quantum Fourier Duality
   [MacWilliams (1963); Geraci & Van Bussel, Zoo #46]
3. Exact [21, 6]_2 Irreducible Cyclic Code Weight Enumerator via Cyclotomic Cosets & GF(64) Quantum Gauss Sums
   [Geraci & Van Bussel (2007), Zoo #46; van Dam & Seroussi, Zoo #109]
4. Ancilla-Free Transversal Bell Measurement for Shor-Laflamme & Rains Shadow Quantum Weight Enumerators
   and Minimum-Distance Certification on the [[5, 1, 3]] Perfect Code & [[5, 0, 3]] AME(5, 2) Ring State
   [Shor & Laflamme (1997); Rains (1999); Shi, Guo, Zhang & Zhao (2025)]
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. BQP-Complete Knill-Laflamme QWGT S(A, lwtr(A), 4, 3) in Native Cirq [Zoo #65]
    kl_res = tqg.estimate_qwgt(
        "knill_laflamme_bqp_4",
        x_var=4.0,
        y_var=3.0,
        method="knill_laflamme_pauli_network",
        source_language="cirq",
        target_language="cirq",
    )
    print(
        f"1. Cirq BQP-Complete Knill-Laflamme S(A, lwtr(A), 4, 3): "
        f"est={kl_res.diagnostics['estimated_enumerator_real']:.4f} "
        f"(exact={kl_res.diagnostics['exact_enumerator_real']:.4f}, "
        f"sign={kl_res.diagnostics['estimated_qwgt_sign']}, "
        f"promise_met={kl_res.diagnostics['satisfies_knill_laflamme_promise']})"
    )

    # 2. Hamming [7, 4, 3] Weight Enumerator via MacWilliams Dual Fourier Transform [Zoo #46]
    ham_res = tqg.estimate_weight_enumerator(
        "hamming_7_4",
        x_var=1.5,
        y_var=2.5,
        method="macwilliams_dual_interferometer",
    )
    print(
        f"2. Hamming [7, 4, 3] MacWilliams Dual Evaluator S_C(1.5, 2.5): "
        f"est={ham_res.diagnostics['estimated_enumerator_real']:.6f} "
        f"(exact={ham_res.diagnostics['exact_enumerator_real']:.6f}), "
        f"dual_pivots={ham_res.diagnostics['dual_generators_used']}"
    )

    # 3. [21, 6]_2 Irreducible Cyclic Code via Cyclotomic Cosets & GF(64) Quantum Gauss Sum [Zoo #46]
    cyc_res = tqg.estimate_weight_enumerator(
        "cyclic_21_6",
        x_var=1.2,
        y_var=1.8,
        method="geraci_van_bussel_cyclic_gauss",
    )
    print(
        f"3. Geraci-Van Bussel [21, 6]_2 Cyclic Code ({cyc_res.resources['num_qubits']} circuit qubits!): "
        f"coset_weights={cyc_res.diagnostics['estimated_coset_weights']}, "
        f"S_est={cyc_res.diagnostics['estimated_enumerator_real']:.4f} "
        f"(exact={cyc_res.diagnostics['exact_enumerator_real']:.4f})"
    )

    # 4. Shor-Laflamme & Rains Shadow Quantum Weight Enumerators on [[5, 1, 3]] Perfect Code [Shi et al. 2025]
    qec_res = tqg.estimate_quantum_weight_enumerator("five_qubit_5_1_3", method="transversal_bell_shadow")
    print(
        f"4. [[5, 1, 3]] Perfect Code Transversal Bell Test: "
        f"A_w={[round(v, 2) for v in qec_res.diagnostics['estimated_shor_laflamme_a']]}, "
        f"B_w={[round(v, 2) for v in qec_res.diagnostics['estimated_shor_laflamme_b']]}, "
        f"certified_distance={qec_res.diagnostics['estimated_quantum_distance']}"
    )


if __name__ == "__main__":
    main()
