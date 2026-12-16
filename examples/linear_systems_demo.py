"""End-to-end demonstration of *Linear Systems* (`linear_systems`) in The Quantum Garage:
- Harrow-Hassidim-Lloyd [104] signed QPE with clean clock uncomputation
- Ambainis [138] Variable-Time Amplitude Amplification (VTAA)
- Childs-Kothari-Somma [263] odd Chebyshev LCU & Gilyen-Su-Low-Wiebe [433] QSVT Moore-Penrose least squares
- Costa-An-Sanders-Su-Babbush-Berry [494] optimal O(kappa log(1/epsilon)) discrete-adiabatic solver
- Clader-Jacobs-Sprouse [249] SPAI preconditioning & N = 2^40 Fault-Tolerant Surface-Code QRE
"""

from __future__ import annotations

import cirq
import numpy as np
import sympy as sp

import tqg


def main() -> None:
    # 1. Exact spectral, SPAI preconditioning & N = 2^40 BQP-speedup vs low-rank dequantization analysis
    ana_spai = tqg.analyze_linear_systems("clader_ill_conditioned_spai_4")
    ana_high = tqg.analyze_linear_systems("fem_well_conditioned_q40")
    ana_lowr = tqg.analyze_linear_systems("low_rank_r4_n65536")
    print(
        f"[SPAI [249]] kappa(A)={ana_spai['spai_original_condition_number']:.2f} -> "
        f"kappa(MA)={ana_spai['spai_preconditioned_condition_number']:.2f} "
        f"({ana_spai['spai_condition_reduction_factor']:.1f}x reduction)"
    )
    print(
        f"[Scale N=2^40] BQP speedup={ana_high['complexity']['in_superpolynomial_bqp_speedup_regime']} | "
        f"Low-rank r=4 dequantizable={ana_lowr['complexity']['vulnerable_to_low_rank_dequantization']}"
    )

    # 2. HHL [104], CKS Chebyshev [263], Costa Optimal Adiabatic [494] & Rectangular Moore-Penrose [433]
    res_hhl = tqg.estimate_linear_systems(
        "hhl_dyadic_spd_4",
        method="hhl_phase_estimation_inversion",
        hhl_clock_qubits=3,
    )
    res_costa = tqg.estimate_linear_systems(
        "cks_indefinite_sparse_4",
        method="costa_optimal_discrete_adiabatic",
    )
    res_mp = tqg.estimate_moore_penrose_least_squares("overdetermined_least_squares_4x2")
    print(
        f"[HHL09 [104]] fidelity={res_hhl.fidelity_vs_exact:.6f}, "
        f"clock_clean={res_hhl.diagnostics.get('clean_clock_zero_probability', 1.0):.6f}"
    )
    print(
        f"[Costa22 [494]] indefinite fidelity={res_costa.fidelity_vs_exact:.6f}, "
        f"p_succ={res_costa.post_selection_probability:.4f}"
    )
    print(
        f"[QSVT Moore-Penrose [433]] 4x2 least-squares fidelity={res_mp.fidelity_vs_exact:.6f}, "
        f"<Z0>={res_mp.diagnostics['estimated_observable_expectation']:.6f}"
    )

    # 3. Cross-SDK Cirq complex128 execution & SymPy Parameter-Shift vs Adjoint differentiation
    sub_cirq = tqg.build_linear_systems_subroutine(
        "walsh_z2_hypercube_8",
        method="circulant_walsh_qft_diagonal_solver",
        evaluation_angle=0.35,
        source_language="cirq",
    )
    sim = cirq.Simulator(dtype=np.complex128)
    sv_cirq = sim.simulate(sub_cirq.to_cirq_circuit()).final_state_vector
    assert np.isclose(np.linalg.norm(sv_cirq), 1.0, atol=1e-12)

    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_linear_systems_subroutine(
        "hhl_dyadic_spd_4",
        method="semiclassical_spectral_interferometer",
        evaluation_angle=theta,
        source_language="pennylane",
    )
    obs = tqg.PauliHamiltonian.from_any({"ZI": 1.0})
    v_adj, g_adj = tqg.value_and_grad(sub_sym, obs, {"theta": 0.55}, method="adjoint")
    v_ps, g_ps = tqg.value_and_grad(sub_sym, obs, {"theta": 0.55}, method="parameter_shift")
    assert np.isclose(v_adj, v_ps, atol=1e-10) and np.isclose(g_adj[0], g_ps[0], atol=1e-10)

    # 4. Fault-Tolerant QRE at N = 2^30 unknowns
    qre = tqg.estimate_linear_systems_resources(
        "fem_well_conditioned_q30",
        method="costa_optimal_discrete_adiabatic",
        error_budget=1e-6,
    )
    print(
        f"[FT-QRE N=2^30] logical_qubits={qre.total_logical_qubits}, "
        f"T_gates={qre.t_gates_total}, code_distance={qre.surface_code_distance}"
    )


if __name__ == "__main__":
    main()
