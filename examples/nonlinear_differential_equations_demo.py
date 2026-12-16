"""End-to-end demonstration of *Solving Nonlinear Differential Equations*
(`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`) in The Quantum Garage:
- Liu et al. [426] Carleman Euler QLSA vs. Krovi [441] log-norm Carleman Taylor QLSA (including defective ODEs)
- Liu, An, Fang, Wang, Low & Jordan [434] Carleman reaction-diffusion PDEs & Cole-Hopf viscous Burgers
- Lloyd et al. [427] Gross-Pitaevskii / NLSE BBGKY mean-field partial-trace solver & Engel et al. [417] Vlasov plasma
- An et al. [443] SDE MLMC QAE, Xu et al. [444, 445] turbulent PDF QAE & Gonzalez-Conde [449] Black-Scholes Garman ITE
- Cross-SDK Cirq complex128 execution, SymPy differentiation, & N = 2^40 Fault-Tolerant Surface-Code QRE
"""

from __future__ import annotations

import cirq
import numpy as np
import sympy as sp

import tqg


def main() -> None:
    # 1. Exact Carleman / Krovi log-norm / supercritical barrier / N = 2^50 Bernoulli analysis
    ana_carl = tqg.analyze_nonlinear_differential_equations("carleman_dissipative_quadratic_2")
    ana_def = tqg.analyze_nonlinear_differential_equations("krovi_defective_dissipative_2")
    ana_sup = tqg.analyze_nonlinear_differential_equations("supercritical_norm_blowup_2")
    ana_q50 = tqg.analyze_nonlinear_differential_equations("bernoulli_logistic_q50")
    print(
        f"[Carleman [426, 441]] R={ana_carl['krovi_log_norm_ratio_r']:.4f} < 1, "
        f"errs={ [round(e, 6) for e in ana_carl['carleman_truncation_errors']] }, "
        f"defective_diag={ana_def['is_diagonalizable']}"
    )
    print(
        f"[Supercritical R>1] R={ana_sup['reynolds_ratio_r']:.4f}, "
        f"blowup_warn={ana_sup['complexity']['unitarity_norm_blowup_warning']} | "
        f"[Bernoulli N=2^50] ||u(T)||={ana_q50['exact_solution_norm']:.6f}"
    )

    # 2. Krovi Taylor [441], Lloyd NLSE [427], Engel Vlasov [417], SDE MLMC [443] & Black-Scholes ITE [449]
    res_krovi = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        method="krovi_carleman_taylor_qlsa",
        carleman_order=4,
        taylor_order_k=5,
    )
    res_nlse = tqg.estimate_nonlinear_schrodinger_mean_field("gross_pitaevskii_nlse_2", mean_field_copies=4)
    res_vlasov = tqg.estimate_vlasov_plasma_equation("vlasov_landau_hermite_4")
    res_sde = tqg.estimate_stochastic_sde_mlmc("sde_cir_nonlinear_mlmc_4")
    res_bs = tqg.estimate_black_scholes_ite("black_scholes_garman_ite_4")
    print(
        f"[Krovi23 [441]] Carleman nc=4 fidelity={res_krovi.fidelity_vs_exact:.6f}, "
        f"<Z0>={res_krovi.diagnostics['estimated_observable_expectation']:.6f}"
    )
    print(
        f"[Lloyd20 [427]] BBGKY m=4 Uhlmann fidelity={res_nlse.fidelity_vs_exact:.6f} | "
        f"[Engel19 [417]] Vlasov fidelity={res_vlasov.fidelity_vs_exact:.6f}"
    )
    print(
        f"[An21 [443]] SDE MLMC QAE payoff={res_sde.diagnostics['estimated_sde_expected_payoff']:.6f} | "
        f"[GonzalezConde24 [449]] Garman ITE fidelity={res_bs.fidelity_vs_exact:.6f}"
    )

    # 3. Cross-SDK Cirq complex128 execution & SymPy Adjoint vs Parameter-Shift differentiation
    sub_cirq = tqg.build_nonlinear_differential_equations_subroutine(
        "vlasov_landau_hermite_4",
        method="engel_vlasov_hermite_hamiltonian",
        evaluation_angle=0.4,
        source_language="cirq",
    )
    sv_cirq = cirq.Simulator(dtype=np.complex128).simulate(sub_cirq.to_cirq_circuit()).final_state_vector
    assert np.isclose(np.linalg.norm(sv_cirq), 1.0, atol=1e-12)

    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_nonlinear_differential_equations_subroutine(
        "carleman_dissipative_quadratic_2",
        method="semiclassical_nonlinear_interferometer",
        evaluation_angle=theta,
        source_language="pennylane",
    )
    obs = tqg.PauliHamiltonian.from_any({"ZI": 1.0})
    v_adj, g_adj = tqg.value_and_grad(sub_sym, obs, {"theta": 0.45}, method="adjoint")
    v_ps, g_ps = tqg.value_and_grad(sub_sym, obs, {"theta": 0.45}, method="parameter_shift")
    assert np.isclose(v_adj, v_ps, atol=1e-10) and np.isclose(g_adj[0], g_ps[0], atol=1e-10)

    # 4. Fault-Tolerant QRE at N = 2^40 dissipative Carleman system
    qre = tqg.estimate_nonlinear_differential_equations_resources(
        "bernoulli_logistic_q40",
        method="krovi_carleman_taylor_qlsa",
        error_budget=1e-6,
    )
    print(
        f"[FT-QRE N=2^40] logical_qubits={qre.total_logical_qubits}, "
        f"T_gates={qre.t_gates_total:,}, d_sc={qre.surface_code_distance}, "
        f"physical_qubits={qre.physical_qubits_est:,}"
    )


if __name__ == "__main__":
    main()
