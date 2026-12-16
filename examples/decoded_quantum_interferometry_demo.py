r"""End-to-end demonstration of *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`) in TQG.

Demonstrates:
1. Jordan, Shutty, Wootters et al. `[453]` (*Nature* 2025) Binary Max-XORSAT & $\mathbb{F}_5$
   Reed–Solomon Optimal Polynomial Intersection (`OPI`), matching the exact tridiagonal
   Krawtchouk/Jacobi semicircle theorem and amplifying optimal solution probability to $1.0$.
2. Chailloux & Tillich `[534]` (*STOC* 2025) Koetter–Vardy soft-decision decoding, Gu & Jordan
   `[547]` Hermitian curve `HOPI`, Parekh `[545]` MaxCut cycle-space analysis, and Schmidhuber
   et al. `[546]` Hamiltonian DQI (`HDQI`) Pauli Gibbs preparation.
3. Multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`), symbolic `SymPy` Krawtchouk
   angle differentiation (`adjoint` == `parameter_shift`), and $m = 65{,}536$ $\mathbb{F}_{65537}$ QRE.
"""

from __future__ import annotations

import math
import sympy as sp
import tqg


def main() -> None:
    print("=== 1. Exact Krawtchouk/Jacobi Analyzer & Cryptographic F_65537 Reed-Solomon OPI ===")
    ana_xor = tqg.analyze_decoded_quantum_interferometry("max_xorsat_parity_6x5")
    ana_opi64k = tqg.analyze_decoded_quantum_interferometry("opi_reed_solomon_f65537_m65536")
    print(
        f"  Max-XORSAT (m=6, n=5, ell=2): E[s/m] = {ana_xor['dqi_expected_satisfied_fraction']:.8f}, "
        f"P(opt) = {ana_xor['optimal_solution_probability']:.6f} "
        f"(uniform = {ana_xor['uniform_optimal_probability']:.6f})"
    )
    print(
        f"  F_65537 OPI (m=65,536, n=6,554): semicircle = "
        f"{ana_opi64k['semicircle_law']['asymptotic_semicircle_fraction']:.8f} "
        f"(1/2 + sqrt(19)/20 = {0.5 + math.sqrt(19.0) / 20.0:.8f}), "
        f"soft KV = {ana_opi64k['semicircle_law']['chailloux_tillich_soft_semicircle_fraction']:.8f}, "
        f"superpoly = {ana_opi64k['complexity']['in_superpolynomial_speedup_regime']}"
    )

    print("\n=== 2. Binary Max-XORSAT, F_5 Reed-Solomon OPI & Chailloux-Tillich [534] Soft Decoder ===")
    res_xor = tqg.solve_dqi_max_xorsat("max_xorsat_parity_4x3", source_language="cirq", target_language="cirq")
    res_opi = tqg.estimate_dqi_polynomial_intersection("reed_solomon_opi_f5_4x3")
    res_soft = tqg.estimate_dqi_soft_decoded_opi("reed_solomon_opi_f3_3x2")
    print(
        f"  Cirq Max-XORSAT (4x3): E[s/m] = {res_xor.diagnostics['estimated_satisfied_fraction']:.8f}, "
        f"P(opt) = {res_xor.diagnostics['sampled_optimal_probability']:.6f}, "
        f"best x = {res_xor.diagnostics['best_sampled_solution']}"
    )
    print(
        f"  F_5 OPI (BW ell=1): E[s/m] = {res_opi.diagnostics['estimated_satisfied_fraction']:.8f}, "
        f"fidelity = {res_opi.fidelity_vs_exact:.8f}"
    )
    print(
        f"  F_3 Soft OPI [534]: E[s/m] = {res_soft.diagnostics['estimated_satisfied_fraction']:.8f}"
    )

    print("\n=== 3. Gu-Jordan [547] Hermitian AG-HOPI, Parekh [545] MaxCut & Schmidhuber [546] HDQI ===")
    res_ag = tqg.estimate_dqi_hermitian_ag_hopi("hermitian_ag_hopi_h2_5x4")
    res_mc = tqg.estimate_dqi_maxcut_cycle("parekh_maxcut_cycle_c5")
    res_hdqi = tqg.estimate_hamiltonian_dqi_gibbs("hamiltonian_dqi_tfim_3")
    print(f"  Hermitian H_2(F_4) HOPI: E[s/m] = {res_ag.diagnostics['estimated_satisfied_fraction']:.8f}")
    print(
        f"  Parekh C_5 MaxCut: E[cut/m] = {res_mc.diagnostics['estimated_satisfied_fraction']:.8f} "
        f"(max cut = 4/5 = 0.80, girth = {res_mc.diagnostics['parekh_maxcut_diagnostics']['graph_girth']})"
    )
    print(
        f"  HDQI TFIM-3 Gibbs: <H> = {res_hdqi.diagnostics['estimated_hdqi_energy']:.6f}, "
        f"Uhlmann F(rho_HDQI, rho_Gibbs) = {res_hdqi.diagnostics['uhlmann_fidelity_vs_thermal_gibbs']:.6f}"
    )

    print("\n=== 4. Symbolic Krawtchouk Angle Autograd & F_65537 Fault-Tolerant QRE ===")
    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_decoded_quantum_interferometry_subroutine(
        "max_xorsat_parity_4x3",
        weight_angle=theta,
        register_mode="full_register",
        method="dqi_max_xorsat_qft",
        source_language="pennylane",
    )
    obs_sat = {"ZZZIIII": -0.125, "ZIIIIII": 0.125, "IZIIIII": 0.125, "IIZIIII": 0.125, "IIIIIII": 0.5}
    _, grad_adj = tqg.value_and_grad(sub_sym, obs_sat, {"theta": 0.7}, method="adjoint")
    _, grad_ps = tqg.value_and_grad(sub_sym, obs_sat, {"theta": 0.7}, method="parameter_shift")
    qre = tqg.estimate_decoded_quantum_interferometry_resources("opi_reed_solomon_f65537_m65536", error_budget=1e-3)
    print(f"  dE[s/m]/dtheta (theta=0.7): adjoint={float(grad_adj[0]):.10f}, param_shift={float(grad_ps[0]):.10f}")
    print(
        f"  F_65537 OPI QRE: {qre.total_logical_qubits:,} logical qubits, "
        f"d = {qre.surface_code_distance}, {qre.physical_qubits_est:,} physical qubits"
    )
    assert abs(res_xor.diagnostics["estimated_satisfied_fraction"] - 0.75) < 1e-9
    assert abs(float(grad_adj[0]) - 0.25 * math.cos(0.7)) < 1e-10
    assert abs(float(grad_adj[0]) - float(grad_ps[0])) < 1e-10


if __name__ == "__main__":
    main()
