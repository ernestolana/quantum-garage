"""End-to-end demonstration of *Estimating Determinants and Other Spectral Sums*
(`estimating_determinants_and_other_spectral_sums` / `spectral_sums`) in TQG.

Demonstrates:
1. Giovannetti, Lloyd & Maccone `[528]` QPE Quantum Spectral Sampling for $\\ln \\det(A)$
2. Luongo & Shao `[527]` QSVT Chebyshev Block-Encoding for $\\ln \\det(A)$, $\\mathrm{Tr}(A^{-1})$,
   Von Neumann entropy $H_{\\mathrm{vN}}(\\rho)$, Schatten $p$-norms $\\|B\\|_p$, and Kirchhoff
   Matrix-Tree spanning-tree counts $\\tau(Q_3) = 384$
3. Multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`), `SymPy` parameter differentiation,
   and analytical scaling to $N = 2^{50} > 10^{15}$ dimensions + Fault-Tolerant QRE.
"""

from __future__ import annotations

import math
import sympy as sp
import tqg


def main() -> None:
    print("=== 1. Exact Analyzer & N = 2^50 Analytical Hypercube Scaling ===")
    ana_spd = tqg.analyze_spectral_sums("luongo_shao_tridiagonal_spd_4")
    ana_q50 = tqg.analyze_spectral_sums("hypercube_spd_q50")
    print(f"  1D Poisson 4x4: det(A) = {ana_spd['determinant_real']:.6f}, ln det(A) = {ana_spd['log_determinant']:.8f}")
    print(
        f"  Hypercube Q_50 (N = {ana_q50['dimension_n']:,}): "
        f"ln det(I + L_Q50) = {ana_q50['log_determinant']:.6e}, "
        f"superpoly speedup = {ana_q50['complexity']['in_superpolynomial_speedup_regime']}"
    )

    print("\n=== 2. GLM [528] QPE Spectral Sampling & Luongo-Shao [527] QSVT Log-Determinant ===")
    res_glm = tqg.estimate_log_determinant(
        "glm_dyadic_spd_4",
        method="glm_quantum_spectral_sampling_qpe",
        qpe_precision_bits=3,
    )
    res_ls = tqg.estimate_log_determinant(
        "luongo_shao_tridiagonal_spd_4",
        method="luongo_shao_qsvt_chebyshev_trace",
        chebyshev_degree=18,
    )
    print(
        f"  GLM QPE (dyadic 4x4): est = {res_glm.diagnostics['estimated_log_determinant']:.10f} "
        f"(exact ln(3/32) = {math.log(3.0 / 32.0):.10f})"
    )
    print(
        f"  Luongo-Shao QSVT (Poisson 4x4): est = {res_ls.diagnostics['estimated_log_determinant']:.10f} "
        f"(exact ln(55) = {math.log(55.0):.10f})"
    )

    print("\n=== 3. Von Neumann Entropy, Rectangular Schatten 3-Norm & Kirchhoff Q_3 Spanning Trees ===")
    res_vn = tqg.estimate_von_neumann_entropy("von_neumann_gibbs_density_4")
    res_sp = tqg.estimate_schatten_spectral_sum("rectangular_tall_singular_4x2", schatten_p=3.0)
    res_tree = tqg.estimate_spanning_tree_count("kirchhoff_cube_q3_spanning_trees_8")
    print(f"  Von Neumann H_vN(rho): est = {res_vn.diagnostics['estimated_von_neumann_entropy']:.8f}")
    print(f"  Schatten ||B||_3 (4x2): est = {res_sp.diagnostics['estimated_schatten_p_norm']:.8f}")
    print(
        f"  Hypercube Q_3 spanning trees: est tau(Q_3) = {res_tree.diagnostics['estimated_spanning_tree_count']:.4f} "
        f"(exact = 384.0)"
    )

    print("\n=== 4. Multi-SDK Equivalence, Autograd & N = 2^40 Fault-Tolerant QRE ===")
    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_spectral_sums_subroutine(
        "walsh_hadamard_z2_spd_4",
        evaluation_angle=theta,
        quadrature="imag",
        register_mode="full_register",
        method="walsh_circulant_fourier_logdet",
        source_language="pennylane",
    )
    _, grad_adj = tqg.value_and_grad(sub_sym, {"ZIIII": 1.0}, {"theta": 0.25}, method="adjoint")
    _, grad_ps = tqg.value_and_grad(sub_sym, {"ZIIII": 1.0}, {"theta": 0.25}, method="parameter_shift")
    qre = tqg.estimate_spectral_sums_resources("hypercube_spd_q40", error_budget=1e-3)
    print(f"  d<Z_0>/dtheta (theta=0.25): adjoint={float(grad_adj[0]):.10f}, param_shift={float(grad_ps[0]):.10f}")
    print(
        f"  N = 2^40 QRE: {qre.total_logical_qubits} logical qubits, "
        f"d = {qre.surface_code_distance}, {qre.physical_qubits_est:,} physical qubits"
    )
    assert abs(res_glm.diagnostics["estimated_log_determinant"] - math.log(3.0 / 32.0)) < 1e-9
    assert abs(res_ls.diagnostics["estimated_log_determinant"] - math.log(55.0)) < 1e-6
    assert abs(res_tree.diagnostics["estimated_spanning_tree_count"] - 384.0) < 1e-6
    assert abs(float(grad_adj[0]) - float(grad_ps[0])) < 1e-10


if __name__ == "__main__":
    main()
