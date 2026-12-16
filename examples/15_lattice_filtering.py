"""End-to-end showcase of *Lattice Problems by Filtering* (`lattice_problems_by_filtering` / `lattice_filtering`)
across Qiskit, Cirq, PennyLane, and Qrisp:
1. Chen–Liu–Zhandry (EUROCRYPT 2022 [498]) Full-Rank Gram–Schmidt S|LWE> Filtering & Secret Recovery
2. CLZ22 Binary F_3-SIS & l_infty-SIS via Primal–Dual QFT_q^m & Coherent Secret Uncomputation
3. Regev [78] & Aharonov–Ta-Shma [5] Dyadic Dual-Lattice Phase-Kickback BDD Coset Witness on Cirq
4. High-Scale Analytical Fault-Tolerant Resource Estimation (n = 512, q = 1031)
"""

from __future__ import annotations

import numpy as np
import tqg


def main() -> None:
    print("=== 1. CLZ22 Full-Rank S|LWE> Gram-Schmidt Filtering (q=5, B=1) ===")
    ana = tqg.analyze_lattice_filtering("clz_slwe_uniform_q5_b1")
    print(f"DFT rank = {ana['dft_rank']}, eta = {ana['eta_min_dft']:.6f}, zero-FP = {ana['zero_false_positive_verified']}")
    res_slwe = tqg.estimate_slwe_filtering("clz_slwe_uniform_q5_b1")
    print(
        f"Decisive outcome s={res_slwe.diagnostics['decisive_outcome_index']}: "
        f"est_prob={res_slwe.diagnostics['estimated_decisive_probability']:.6f} "
        f"(exact={res_slwe.diagnostics['exact_decisive_probability']:.6f})"
    )

    # Multi-sample Z_5 secret recovery with zero false exclusions
    rng = np.random.default_rng(7)
    mat_a = rng.integers(0, 5, size=(3, 45))
    rec = tqg.solve_slwe_secret_by_filtering(mat_a, [2, 4, 1], modulus_q=5, bound_b=1, seed=7)
    print(f"Secret recovery: true={rec['true_secret']} -> recovered={rec['recovered_secret']} (false_exclusions={rec['false_exclusions']})")

    print("\n=== 2. CLZ22 Binary F_3-SIS & Coherent Secret Uncomputation ===")
    res_sis = tqg.estimate_sis_infty_filtering("clz_sis_binary_f3_m3")
    print(
        f"Binary F_3-SIS valid kernel mass = {res_sis.diagnostics['estimated_valid_sis_probability']:.6f}, "
        f"nonzero solutions = {res_sis.diagnostics['nonzero_short_sis_solutions_signed']}"
    )

    print("\n=== 3. Regev / Aharonov-Ta-Shma BDD Coset Overlap on Cirq ===")
    res_in = tqg.estimate_bdd_coset_overlap("regev_bdd_dyadic_q4_in_lattice", target_language="cirq")
    res_far = tqg.estimate_bdd_coset_overlap("regev_bdd_dyadic_q4_far_coset", target_language="cirq")
    print(
        f"t in L overlap = {res_in.diagnostics['estimated_coset_overlap_real']:.6f} vs "
        f"deep-hole coset t not in L overlap = {res_far.diagnostics['estimated_coset_overlap_real']:.6f}"
    )

    print("\n=== 4. Fault-Tolerant QRE at Cryptographic Dimension (n=512, q=1031) ===")
    qre = tqg.estimate_lattice_filtering_resources(
        dimension_n=512, num_samples_m=2048, modulus_q=1031, method="primal_dual_qft_sis"
    )
    print(
        f"Logical qubits = {qre.total_logical_qubits}, T-gates = {qre.t_gates_total:,}, "
        f"Surface-code d = {qre.surface_code_distance}, Physical qubits = {qre.physical_qubits_est:,}"
    )


if __name__ == "__main__":
    main()
