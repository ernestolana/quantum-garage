"""End-to-end demonstration of Quantum Approximate Optimization (`quantum_approximate_optimization`)
in The Quantum Garage across Qiskit, Cirq, PennyLane, and Qrisp.

Showcases:
1. Farhi-Goldstone-Gutmann [242] MaxCut & Jordan-Wigner ring-of-disagreements (2p+1)/(2p+2) theorem.
2. Triangle-free 3-regular K_{3,3} high-girth tree-lightcone QAOA [242, 452, 531].
3. Bounded-occurrence Max-E3LIN2 parity-gadget QAOA [243, 260, 300].
4. Shaydulin et al. [451] LABS Barker-5 quartic sidelobe QAOA & Grover Minimum Finding [18].
5. Boulebnane et al. [532] spin-boson Sherrington-Kirkpatrick 1-factorization parallel matching QAOA.
6. Multi-SDK equivalence, differentiable SymPy variational gradients, and high-scale Fault-Tolerant QRE.
"""

from __future__ import annotations

import sympy as sp
import tqg


def main() -> None:
    print("=== 1. Ring of Disagreements C_6 (Farhi-Goldstone-Gutmann [242] p=1 & p=2) ===")
    r_p1 = tqg.solve_qaoa_maxcut("ring_of_disagreements_c6", depth_p=1, target_language="cirq")
    r_p2 = tqg.solve_qaoa_maxcut("ring_of_disagreements_c6", depth_p=2, target_language="qiskit")
    print(f"  C_6 p=1: <C>={r_p1.diagnostics['estimated_objective_value']:.6f} (ratio={r_p1.diagnostics['approximation_ratio']:.6f}, exact 3/4=0.750000)")
    print(f"  C_6 p=2: <C>={r_p2.diagnostics['estimated_objective_value']:.6f} (ratio={r_p2.diagnostics['approximation_ratio']:.6f}, exact 5/6=0.833333)")

    print("\n=== 2. Triangle-Free 3-Regular K_{3,3} & High-Girth n=1000, g=16 [242, 531] ===")
    r_k33 = tqg.solve_qaoa_high_girth_maxcut("triangle_free_3regular_k33", depth_p=1)
    ana_hg = tqg.analyze_quantum_approximate_optimization("high_girth_3regular_n1000_g16", depth_p=7)
    print(f"  K_{{3,3}} p=1 per-edge cut: {r_k33.diagnostics['estimated_objective_value'] / 9.0:.8f} (1/2 + 1/(3*sqrt(3)) = 0.69245009)")
    print(f"  n=1000, g=16, p=7 cut lower bound: {ana_hg['qaoa_expected_cut_fraction_lower_bound']:.6f} | speedup={ana_hg['complexity']['in_superpolynomial_speedup_regime']}")

    print("\n=== 3. Bounded-Occurrence Max-E3LIN2 [243, 300] & LABS Barker-5 [451] ===")
    r_lin2 = tqg.solve_qaoa_max_e3lin2("fgg_max_e3lin2_bounded_4v_4c")
    r_labs = tqg.solve_qaoa_labs("labs_barker_n5", depth_p=2)
    print(f"  Max-E3LIN2 (4v, 4c): <C>={r_lin2.diagnostics['estimated_objective_value']:.4f} / 4.0")
    print(f"  LABS N=5: <E_LABS>={r_labs.diagnostics['estimated_sidelobe_energy']:.4f} (opt E_min=2.0, best sampled F={r_labs.diagnostics['best_sampled_merit_factor']:.2f})")

    print("\n=== 4. Multi-SDK Unitary Equivalence & Symbolic Autograd ===")
    g0, b0 = sp.Symbol("gamma_0", real=True), sp.Symbol("beta_0", real=True)
    sub_sym = tqg.build_quantum_approximate_optimization_subroutine(
        "ring_of_disagreements_c4",
        gammas=(g0,),
        betas=(b0,),
        source_language="pennylane",
    )
    obs_c4 = {"ZZII": -0.5, "IZZI": -0.5, "IIZZ": -0.5, "ZIIZ": -0.5, "IIII": 2.0}
    val_adj, grad_adj = tqg.value_and_grad(sub_sym, obs_c4, {"beta_0": 0.35, "gamma_0": 0.70}, method="adjoint")
    print(f"  Symbolic C_4 <C>(0.70, 0.35) = {val_adj:.6f}, grad = {[round(float(x), 6) for x in grad_adj]}")

    qre_labs = tqg.estimate_quantum_approximate_optimization_resources(
        "labs_sidelobe_n64",
        method="grover_minimum_finding_qaoa",
        grover_iterations=500,
    )
    print(f"  Fault-Tolerant QRE (LABS N=64 Grover-QAOA): logical={qre_labs.total_logical_qubits}, physical={qre_labs.physical_qubits_est:,}")


if __name__ == "__main__":
    main()
