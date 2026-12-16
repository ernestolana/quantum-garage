"""End-to-end demonstration of *Solving Linear Differential Equations*
(`solving_linear_differential_equations` / `linear_differential_equations`) in The Quantum Garage:
- Berry [156] + HHL [104] multistep history-state QLSA vs. Berry-Childs-Ostrander-Wang [410] Taylor QLSA
- Low & Su [459] Quantum Eigenvalue Processing (QEP) / Cauchy-Fourier LCHS on non-normal ODEs
- Babbush, Berry, Kothari, Somma & Wiebe [440] coupled classical harmonic oscillators (unitary energy conservation)
- Costa, Jordan & Ostrander [369] hyperbolic wave equation & Clader-Montanaro [249, 296] preconditioned FEM
- Linden, Montanaro & Shao [446] DQC1 heat-kernel trace & N = 2^40 Fault-Tolerant Surface-Code QRE
"""

from __future__ import annotations

import cirq
import numpy as np
import sympy as sp

import tqg


def main() -> None:
    # 1. Exact Duhamel/Liouville/Lumer-Phillips analysis + N = 2^40 expander oscillators vs 3D heat PDE [446]
    ana_ode = tqg.analyze_linear_differential_equations("inhomogeneous_damped_spiral_4")
    ana_osc = tqg.analyze_linear_differential_equations("expander_oscillators_q40")
    ana_heat = tqg.analyze_linear_differential_equations("heat_pde_3d_grid_64")
    print(
        f"[Duhamel & Liouville] ||x(T)||={ana_ode['exact_solution_norm']:.6f}, "
        f"duhamel_ok={ana_ode['duhamel_variation_of_constants_verified']}, "
        f"liouville_ok={ana_ode['liouville_jacobi_wronskian_verified']}"
    )
    print(
        f"[Scale N=2^40] Expander oscillators superpoly={ana_osc['complexity']['in_superpolynomial_quantum_speedup_regime']} | "
        f"3D heat quadratic-capped [446]={ana_heat['complexity']['heat_equation_at_most_quadratic_regime']}"
    )

    # 2. BCOW Taylor [410], Low-Su LCHS [459], Babbush Oscillators [440] & DQC1 Heat Trace [446]
    res_bcow = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="bcow_taylor_series_qlsa",
        taylor_order_k=6,
    )
    res_lchs = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="low_su_eigenvalue_processing",
    )
    res_babbush = tqg.estimate_coupled_harmonic_oscillators("babbush_expander_oscillators_4")
    res_trace = tqg.estimate_dqc1_ode_propagator_trace("heat_equation_dirichlet_4")
    print(
        f"[BCOW17 [410]] Taylor k=6 fidelity={res_bcow.fidelity_vs_exact:.6f}, "
        f"<Z0>={res_bcow.diagnostics['estimated_observable_expectation']:.6f}"
    )
    print(
        f"[LowSu26 [459]] LCHS fidelity={res_lchs.fidelity_vs_exact:.6f}, "
        f"<Z0>={res_lchs.diagnostics['estimated_observable_expectation']:.6f}"
    )
    print(
        f"[Babbush24 [440]] Coupled oscillators fidelity={res_babbush.fidelity_vs_exact:.6f}, "
        f"p_succ={res_babbush.post_selection_probability:.4f}, "
        f"E_tot={res_babbush.diagnostics['exact_total_mechanical_energy']:.6f}"
    )
    print(
        f"[LMS22 [446]] DQC1 heat trace est={res_trace.diagnostics['estimated_normalized_trace']:.6f} "
        f"(exact={res_trace.diagnostics['exact_normalized_trace_real']:.6f})"
    )

    # 3. Cross-SDK Cirq complex128 execution & SymPy Adjoint vs Parameter-Shift differentiation
    sub_cirq = tqg.build_linear_differential_equations_subroutine(
        "walsh_reaction_diffusion_8",
        method="childs_liu_spectral_chebyshev",
        evaluation_angle=0.35,
        source_language="cirq",
    )
    sim = cirq.Simulator(dtype=np.complex128)
    sv_cirq = sim.simulate(sub_cirq.to_cirq_circuit()).final_state_vector
    assert np.isclose(np.linalg.norm(sv_cirq), 1.0, atol=1e-12)

    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_linear_differential_equations_subroutine(
        "inhomogeneous_damped_spiral_4",
        method="semiclassical_ode_interferometer",
        evaluation_angle=theta,
        source_language="pennylane",
    )
    obs = tqg.PauliHamiltonian.from_any({"ZI": 1.0})
    v_adj, g_adj = tqg.value_and_grad(sub_sym, obs, {"theta": 0.48}, method="adjoint")
    v_ps, g_ps = tqg.value_and_grad(sub_sym, obs, {"theta": 0.48}, method="parameter_shift")
    assert np.isclose(v_adj, v_ps, atol=1e-10) and np.isclose(g_adj[0], g_ps[0], atol=1e-10)

    # 4. Fault-Tolerant QRE at N = 2^30 expander coupled oscillators
    qre = tqg.estimate_linear_differential_equations_resources(
        "expander_oscillators_q30",
        method="babbush_coupled_oscillators",
        error_budget=1e-6,
    )
    print(
        f"[FT-QRE N=2^30] logical_qubits={qre.total_logical_qubits}, "
        f"T_gates={qre.t_gates_total}, code_distance={qre.surface_code_distance}"
    )


if __name__ == "__main__":
    main()
