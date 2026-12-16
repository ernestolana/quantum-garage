r"""Comprehensive verification & validation suite for *Solving Nonlinear Differential Equations*
(`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Optimization, Numerics, and Machine Learning`),
   `Superpolynomial` speedup metadata, aliases, all cited Zoo references
   `[18, 104, 410, 411, 417, 426, 427, 434, 441, 443, 444, 445, 447, 448, 449, 450]`,
   and all 4 native SDKs (`qiskit`, `cirq`, `pennylane`, `qrisp`).
2. Exact Carleman Leibniz derivative & Krovi `[441]` logarithmic-norm $\mu_2(A_j^j) = j\,\mu_2(F_1)$
   (including strictly non-diagonalizable Jordan blocks), Liu et al. `[426]` $R < 1$ convergence vs.
   $R > 1$ supercritical norm-growth barrier, closed-form Bernoulli ODEs, Cole–Hopf viscous Burgers
   PDEs, Lloyd `[427]` BBGKY mean-field partial-trace convergence, Engel `[417]` Vlasov Hermitianization,
   An `[443]` SDE MLMC variance reduction, Xu `[444, 445]` turbulent PDF Arrhenius rates, Gonzalez-Conde
   `[449]` discrete Garman Black–Scholes ITE, $N = 2^{50} > 10^{15}$ analytical scaling, and edge cases.
3. All 11 Quantum Synthesis Strategies (`carleman_euler_history_qlsa`, `krovi_carleman_taylor_qlsa`,
   `reaction_diffusion_carleman_lchs`, `lloyd_nonlinear_schrodinger_mean_field`,
   `leyton_osborne_euler_tree`, `engel_vlasov_hermite_hamiltonian`, `sde_multilevel_monte_carlo_qae`,
   `turbulent_mixing_pdf_qae`, `gonzalez_conde_black_scholes_ite`, `dqc1_carleman_propagator_trace`,
   `semiclassical_nonlinear_interferometer`).
4. Full TQG Operating System Integration:
   - Multi-SDK parity + `tqg.verify_circuit_equivalence` + `cirq.Simulator(dtype=np.complex128)` + `TQGSubroutineGate`
   - `.controlled()` and `.inverse()` unitarity
   - Symbolic `SymPy` OpenQASM 3.0 + `.bind_parameters()` + `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`shots`) + noisy density-matrix simulation with ZNE mitigation
   - `NonlinearDifferentialEquationsDialectOp` (`lower_to_logical_ir` + `lower_to_pulse_schedule` OpenQASM 3 `defcal`)
   - `SubroutineDAG`, $N = 2^{40}$ Fault-Tolerant QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     Pareto benchmark, SVG card, `tqg` CLI, and `examples/nonlinear_differential_equations_demo.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np
import pytest
import sympy as sp

import tqg
from tqg.benchmark import render_subroutine_svg_card, run_nonlinear_differential_equations_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.core.operators import PauliHamiltonian
from tqg.dialects import MultiLevelDialectProgram, NonlinearDifferentialEquationsDialectOp
from tqg.resource_estimation import estimate_nonlinear_differential_equations_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG


def test_zoo_catalog_references_theorems_edge_cases_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "solving_nonlinear_differential_equations" in slugs

    for alias in (
        "solving_nonlinear_differential_equations",
        "nonlinear_differential_equations",
        "nonlinear_ode",
        "nonlinear_pde",
        "carleman_linearization",
        "krovi_carleman_ode",
        "nonlinear_schrodinger_ode",
        "vlasov_equation",
        "quantum_sde",
        "black_scholes_pde",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "solving_nonlinear_differential_equations"
        assert entry.category == "Optimization, Numerics, and Machine Learning"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in (
            "18", "104", "410", "411", "417", "426", "427", "434",
            "441", "443", "444", "445", "447", "448", "449", "450",
        ):
            assert f"[{cite_num}]" in refs_joined

    # Certify Carleman Leibniz, Krovi log-norm, NLSE norm, Vlasov Hermitianization, Cole-Hopf & Garman ITE across all 11 presets
    for preset in (
        "carleman_dissipative_quadratic_2",
        "krovi_defective_dissipative_2",
        "bernoulli_exact_logistic_4",
        "supercritical_norm_blowup_2",
        "fisher_kpp_reaction_diffusion_4",
        "viscous_burgers_cole_hopf_4",
        "gross_pitaevskii_nlse_2",
        "vlasov_landau_hermite_4",
        "sde_cir_nonlinear_mlmc_4",
        "xu_turbulent_arrhenius_mixing_4",
        "black_scholes_garman_ite_4",
    ):
        ana = tqg.analyze_nonlinear_differential_equations(preset)
        assert ana["carleman_leibniz_verified"] is True
        assert ana["krovi_log_norm_identity_verified"] is True
        assert ana["nlse_norm_conservation_verified"] is True
        assert ana["vlasov_hermitianization_verified"] is True
        assert ana["garman_black_scholes_ite_verified"] is True

    # Non-diagonalizable Jordan block [Krovi 2023 [441]]: not diagonalizable yet R_log < 1 and Carleman converges!
    ana_def = tqg.analyze_nonlinear_differential_equations("krovi_defective_dissipative_2")
    assert ana_def["is_diagonalizable"] is False
    assert ana_def["krovi_log_norm_ratio_r"] < 1.0
    assert ana_def["carleman_truncation_errors"][-1] < ana_def["carleman_truncation_errors"][0]

    # Supercritical R > 1 regime [Liu et al. [426]]: flags unitarity/norm-blowup boundary!
    ana_sup = tqg.analyze_nonlinear_differential_equations("supercritical_norm_blowup_2")
    assert ana_sup["reynolds_ratio_r"] > 1.0
    assert ana_sup["complexity"]["carleman_r_lt_1_convergent"] is False
    assert ana_sup["complexity"]["unitarity_norm_blowup_warning"] is True

    # Exact Bernoulli & Cole-Hopf Burgers identities
    ana_bern = tqg.analyze_nonlinear_differential_equations("bernoulli_exact_logistic_4")
    assert ana_bern["bernoulli_closed_form_verified"] is True
    ana_burg = tqg.analyze_nonlinear_differential_equations("viscous_burgers_cole_hopf_4")
    assert ana_burg["cole_hopf_burgers_verified"] is True

    # Zero evolution_time=0.0 edge case: u(0) == initial_u0
    ana_t0 = tqg.analyze_nonlinear_differential_equations("carleman_dissipative_quadratic_2", evolution_time=0.0)
    assert ana_t0["exact_solution_norm"] == pytest.approx(math.hypot(0.55, 0.35), abs=1e-12)

    # High-scale O(log N) analytical analyzer at N = 2^50, 3D reaction-diffusion, 65536-mode Vlasov, & 200D SDE MLMC
    ana_q50 = tqg.analyze_nonlinear_differential_equations("bernoulli_logistic_q50")
    assert ana_q50["analytical_parametric"] is True and ana_q50["dimension_n"] == (1 << 50)
    assert ana_q50["complexity"]["in_superpolynomial_quantum_speedup_regime"] is True

    ana_rd3d = tqg.analyze_nonlinear_differential_equations("reaction_diffusion_3d_grid_64")
    assert ana_rd3d["dimension_n"] == 64 ** 3 and ana_rd3d["complexity"]["carleman_r_lt_1_convergent"] is True

    ana_sde200 = tqg.analyze_nonlinear_differential_equations("sde_basket_dim_200")
    assert ana_sde200["complexity"]["in_qae_quadratic_speedup_regime"] is True
    assert ana_sde200["complexity"]["quantum_qae_mlmc_queries_est"] < ana_sde200["complexity"]["classical_monte_carlo_samples_est"]

    # Validation edge cases
    with pytest.raises(ValueError):
        tqg.analyze_nonlinear_differential_equations("carleman_dissipative_quadratic_2", evolution_time=-0.2)
    with pytest.raises(ValueError):
        tqg.analyze_nonlinear_differential_equations(
            "carleman_dissipative_quadratic_2",
            initial_u0=[0.0, 0.0],
            driving_f0=[0.0, 0.0],
        )
    with pytest.raises(ValueError):
        tqg.analyze_nonlinear_differential_equations("nonexistent_nonlinear_preset_xyz")


def test_all_eleven_synthesis_strategies_and_convergence() -> None:
    # 1 & 2. Liu et al. [426] Carleman Euler QLSA vs. Krovi [441] Carleman Taylor QLSA (monotone in n_C & idling boost!)
    res_eul_p0 = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        method="carleman_euler_history_qlsa",
        carleman_order=2,
        history_steps_m=3,
        idling_steps_p=0,
    )
    res_eul_p3 = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        method="carleman_euler_history_qlsa",
        carleman_order=2,
        history_steps_m=3,
        idling_steps_p=3,
    )
    assert res_eul_p3.diagnostics["idling_overlap_fraction"] > res_eul_p0.diagnostics["idling_overlap_fraction"]

    res_kr_nc1 = tqg.estimate_nonlinear_differential_equations(
        "krovi_defective_dissipative_2",
        method="krovi_carleman_taylor_qlsa",
        carleman_order=1,
        taylor_order_k=5,
    )
    res_kr_nc4 = tqg.estimate_nonlinear_differential_equations(
        "krovi_defective_dissipative_2",
        method="krovi_carleman_taylor_qlsa",
        carleman_order=4,
        taylor_order_k=5,
    )
    assert res_kr_nc4.diagnostics["normalized_state_l2_error"] < res_kr_nc1.diagnostics["normalized_state_l2_error"]
    assert res_kr_nc4.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)

    # 3. Liu, An, Fang, Wang, Low & Jordan [434] Reaction-Diffusion Carleman LCHS (state + bilinear overlap)
    res_rd = tqg.estimate_nonlinear_differential_equations(
        "fisher_kpp_reaction_diffusion_4",
        method="reaction_diffusion_carleman_lchs",
        carleman_order=3,
    )
    assert res_rd.fidelity_vs_exact == pytest.approx(1.0, abs=1e-5)

    res_ov = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        problem_type="solution_bilinear_overlap",
        method="reaction_diffusion_carleman_lchs",
        carleman_order=4,
    )
    assert res_ov.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_ov.diagnostics["exact_bilinear_overlap_real"], abs=1e-3
    )

    # 4. Lloyd et al. [427] Gross-Pitaevskii / NLSE BBGKY Mean-Field: m=4 strictly beats m=2!
    res_gp2 = tqg.estimate_nonlinear_schrodinger_mean_field("gross_pitaevskii_nlse_2", mean_field_copies=2)
    res_gp4 = tqg.estimate_nonlinear_schrodinger_mean_field("gross_pitaevskii_nlse_2", mean_field_copies=4)
    assert res_gp4.post_selection_probability == pytest.approx(1.0, abs=1e-12)
    assert res_gp4.fidelity_vs_exact > res_gp2.fidelity_vs_exact
    assert res_gp4.fidelity_vs_exact > 0.99

    # 5. Leyton & Osborne [411] Multi-Copy Forward-Euler Polynomial Tree
    res_lo2 = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        method="leyton_osborne_euler_tree",
        euler_tree_steps=2,
    )
    res_lo12 = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        method="leyton_osborne_euler_tree",
        euler_tree_steps=12,
    )
    assert res_lo12.diagnostics["normalized_state_l2_error"] < res_lo2.diagnostics["normalized_state_l2_error"]

    # 6. Engel, Smith & Parker [417] Vlasov-Poisson Hermite Plasma (pure unitary, p_succ == 1.0!)
    res_vl = tqg.estimate_vlasov_plasma_equation("vlasov_landau_hermite_4")
    assert res_vl.post_selection_probability == pytest.approx(1.0, abs=1e-12)
    assert res_vl.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    # 7 & 8. An et al. [443] SDE MLMC QAE & Xu et al. [444, 445] Turbulent Mixing PDF QAE
    res_sde = tqg.estimate_stochastic_sde_mlmc("sde_cir_nonlinear_mlmc_4")
    assert res_sde.diagnostics["estimated_sde_expected_payoff"] == pytest.approx(
        res_sde.diagnostics["exact_sde_expected_payoff"], abs=1e-10
    )
    assert res_sde.diagnostics["mlmc_variance_reduction_factor"] > 1.0

    res_turb = tqg.estimate_turbulent_reacting_pdf("xu_turbulent_arrhenius_mixing_4")
    assert res_turb.diagnostics["estimated_reactant_conversion_rate"] == pytest.approx(
        res_turb.diagnostics["exact_reactant_conversion_rate"], abs=1e-10
    )

    # 9. Gonzalez-Conde et al. [449] Black-Scholes Garman Imaginary-Time Evolution
    res_bs = tqg.estimate_black_scholes_ite("black_scholes_garman_ite_4")
    assert res_bs.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    # 10 & 11. DQC1 Carleman Propagator Trace & Semiclassical Nonlinear Interferometer
    res_tr = tqg.estimate_dqc1_carleman_trace("carleman_dissipative_quadratic_2")
    assert res_tr.diagnostics["estimated_normalized_trace"] == pytest.approx(
        res_tr.diagnostics["exact_normalized_trace_real"], abs=1e-10
    )

    res_semi = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        problem_type="solution_bilinear_overlap",
        method="semiclassical_nonlinear_interferometer",
    )
    assert res_semi.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_semi.diagnostics["exact_bilinear_overlap_real"], abs=1e-10
    )


def test_multi_sdk_circuit_equivalence_and_execution_parity() -> None:
    # 1. Exact IR equivalence across all 4 native SDKs (qiskit, cirq, pennylane, qrisp) + Cirq complex128 + TQGSubroutineGate
    for method_name, inst_name, extra_kw in (
        ("semiclassical_nonlinear_interferometer", "carleman_dissipative_quadratic_2", {}),
        ("semiclassical_nonlinear_interferometer", "carleman_dissipative_quadratic_2", {"evaluation_angle": 0.37}),
        ("engel_vlasov_hermite_hamiltonian", "vlasov_landau_hermite_4", {"evaluation_angle": 0.29}),
    ):
        subs = {
            sdk: tqg.build_nonlinear_differential_equations_subroutine(
                inst_name,
                method=method_name,
                source_language=sdk,
                **extra_kw,
            )
            for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
        }
        ref_ir = subs["qiskit"].ir
        for sdk_other in ("cirq", "pennylane", "qrisp"):
            eq = tqg.verify_circuit_equivalence(ref_ir, subs[sdk_other].ir, atol=1e-10)
            assert eq.equivalent_up_to_global_phase is True
            assert eq.max_discrepancy < 1e-10

        sim = cirq.Simulator(dtype=np.complex128)
        cirq_c = subs["cirq"].to_cirq_circuit()
        sv_direct = sim.simulate(cirq_c).final_state_vector
        qs_gate = cirq.LineQubit.range(subs["qiskit"].num_qubits)
        sv_gate = sim.simulate(cirq.Circuit(subs["qiskit"].to_cirq_gate().on(*qs_gate))).final_state_vector
        assert np.allclose(sv_direct, sv_gate, atol=1e-11)

    # 2. End-to-end execution parity across all 4 SDKs on Krovi Carleman Taylor QLSA
    exps_krovi = []
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_nonlinear_differential_equations(
            "carleman_dissipative_quadratic_2",
            method="krovi_carleman_taylor_qlsa",
            carleman_order=3,
            taylor_order_k=4,
            source_language=sdk,
            target_language=sdk,
        )
        assert r_sdk.fidelity_vs_exact == pytest.approx(1.0, abs=1e-5)
        exps_krovi.append(r_sdk.diagnostics["estimated_observable_expectation"])
    assert np.allclose(exps_krovi, exps_krovi[0], atol=1e-6)


def test_controlled_and_inverse_unitaries() -> None:
    sub = tqg.build_nonlinear_differential_equations_subroutine(
        "vlasov_landau_hermite_4",
        method="engel_vlasov_hermite_hamiltonian",
        evaluation_angle=0.41,
    )
    inv_sub = sub.inverse()
    u = cirq.unitary(sub.to_cirq_circuit())
    u_inv = cirq.unitary(inv_sub.to_cirq_circuit())
    assert np.allclose(u @ u_inv, np.eye(u.shape[0]), atol=1e-10)

    ctrl_sub = sub.controlled(1)
    assert ctrl_sub.num_qubits == sub.num_qubits + 1
    u_ctrl = cirq.unitary(ctrl_sub.to_cirq_circuit())
    dim = u.shape[0]
    assert np.allclose(u_ctrl[:dim, :dim], np.eye(dim), atol=1e-10)
    assert np.allclose(u_ctrl[dim:, dim:], u, atol=1e-10)


def test_symbolic_openqasm3_and_value_and_grad() -> None:
    theta = sp.Symbol("theta", real=True)
    for quad in ("real", "imag"):
        sub = tqg.build_nonlinear_differential_equations_subroutine(
            "carleman_dissipative_quadratic_2",
            method="semiclassical_nonlinear_interferometer",
            evaluation_angle=theta,
            quadrature=quad,
            source_language="pennylane",
        )
        assert sub.ir.is_parameterized and sub.free_parameters == ("theta",)
        qasm3 = sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3 and "theta" in qasm3

        bound = sub.bind_parameters({"theta": 0.52})
        assert not bound.ir.is_parameterized

        obs = PauliHamiltonian.from_any({"ZI": 1.0})
        th_val = 0.52
        omega = float(sub.ir.metadata["phase_scale"])
        if quad == "real":
            expected_val = math.cos(th_val * omega)
            expected_grad = -omega * math.sin(th_val * omega)
        else:
            expected_val = math.sin(th_val * omega)
            expected_grad = omega * math.cos(th_val * omega)

        v_adj, g_adj = tqg.value_and_grad(sub, obs, {"theta": th_val}, method="adjoint")
        v_ps, g_ps = tqg.value_and_grad(sub, obs, {"theta": th_val}, method="parameter_shift")
        assert v_adj == pytest.approx(expected_val, abs=1e-10)
        assert v_ps == pytest.approx(expected_val, abs=1e-10)
        assert float(g_adj[0]) == pytest.approx(expected_grad, abs=1e-10)
        assert float(g_ps[0]) == pytest.approx(expected_grad, abs=1e-10)


def test_shots_and_zne_error_mitigation() -> None:
    res_shots = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        problem_type="solution_bilinear_overlap",
        method="semiclassical_nonlinear_interferometer",
        mode="shots",
        shots=4096,
    )
    assert res_shots.counts is not None and sum(res_shots.counts.values()) == 4096
    assert res_shots.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_shots.diagnostics["exact_bilinear_overlap_real"], abs=0.07
    )

    res_zne = tqg.estimate_nonlinear_differential_equations(
        "carleman_dissipative_quadratic_2",
        problem_type="solution_bilinear_overlap",
        method="semiclassical_nonlinear_interferometer",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    assert res_zne.unmitigated_expectation_values is not None
    exact_z = res_zne.diagnostics["exact_bilinear_overlap_real"] / res_zne.diagnostics["rescaling_factor"]
    err_mit = abs(res_zne.expectation_values[0] - exact_z)
    err_unmit = abs(res_zne.unmitigated_expectation_values[0] - exact_z)
    assert err_mit < err_unmit


def test_dialect_dag_qre_benchmark_cache_and_drift(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram -> logical IR & pulse schedule (OpenQASM 3 defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            NonlinearDifferentialEquationsDialectOp(
                qubits=(0, 1),
                instance="carleman_dissipative_quadratic_2",
                evaluation_angle=0.45,
                method="semiclassical_nonlinear_interferometer",
            )
        ],
        name="nonlinear_ode_dialect_test",
    )
    ir_logical = prog.lower_to_logical_ir()
    assert ir_logical.num_qubits == 2 and len(ir_logical.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 2. SubroutineDAG
    dag = SubroutineDAG(
        name="nonlinear_ode_dag",
        registers={"probe": 1},
        stages=[
            {
                "type": "nonlinear_differential_equations",
                "targets": "probe",
                "instance": "carleman_dissipative_quadratic_2",
                "problem_type": "solution_bilinear_overlap",
                "method": "semiclassical_nonlinear_interferometer",
            }
        ],
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 2

    # 3. High-scale QRE & compilation_mode='resource_only' across all 4 SDKs
    rep_krovi = estimate_nonlinear_differential_equations_resources(
        "bernoulli_logistic_q40",
        method="krovi_carleman_taylor_qlsa",
        error_budget=1e-6,
    )
    rep_liu = estimate_nonlinear_differential_equations_resources(
        "bernoulli_logistic_q40",
        method="carleman_euler_history_qlsa",
        error_budget=1e-6,
    )
    rep_vlasov = estimate_nonlinear_differential_equations_resources(
        "vlasov_hermite_modes_65536",
        method="engel_vlasov_hermite_hamiltonian",
        error_budget=1e-6,
    )
    assert rep_krovi.total_logical_qubits > 40
    assert rep_krovi.toffoli_gates < rep_liu.toffoli_gates
    assert rep_vlasov.physical_qubits_est > 10_000

    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        sub_ro = tqg.build_nonlinear_differential_equations_subroutine(
            "bernoulli_logistic_q50",
            method="reaction_diffusion_carleman_lchs",
            source_language=sdk,
            compilation_mode="resource_only",
        )
        assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 4. Pareto benchmark & SVG card
    pts = run_nonlinear_differential_equations_benchmark("carleman_dissipative_quadratic_2")
    assert len(pts) >= 5 and any(p.pareto_optimal for p in pts)
    sub_card = tqg.build_nonlinear_differential_equations_subroutine(
        "vlasov_landau_hermite_4",
        method="engel_vlasov_hermite_hamiltonian",
    )
    svg = render_subroutine_svg_card(sub_card)
    assert "<svg" in svg and "solving_nonlinear_differential_equations" in svg.lower()

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "tqg_nl_ode_cache")
    cfg = tqg.TQGConfig(
        algorithm="solving_nonlinear_differential_equations",
        name="cached_nl_ode",
        parameters={"instance": "carleman_dissipative_quadratic_2", "evaluation_angle": 0.4},
        hyperparameters={"method": "semiclassical_nonlinear_interferometer"},
    )
    c1 = tqg.compile_subroutine(cfg)
    cache.put("nonlinear_ode_cached_key", c1)
    c2 = cache.get("nonlinear_ode_cached_key", cfg)
    assert c2 is not None
    assert c1.to_language("openqasm2") == c2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_res, _meta = mgr.compile(cfg)
    assert comp_res is not None


def test_cli_and_example_script(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info", "nonlinear_differential_equations"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "Solving Nonlinear Differential Equations" in out_info and "Superpolynomial" in out_info

    rc_bench = cli_main(["bench", "--algorithm", "nonlinear_differential_equations", "--json"])
    assert rc_bench == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert isinstance(bench_data, list) and len(bench_data) >= 5

    rc_launch_qk = cli_main(["launch", "configs/krovi_carleman_dissipative_qiskit.yaml"])
    assert rc_launch_qk == 0
    _ = capsys.readouterr()

    rc_launch_cq = cli_main(["launch", "configs/vlasov_plasma_hermite_cirq.yaml"])
    assert rc_launch_cq == 0
    _ = capsys.readouterr()

    rc_exp = cli_main(["export", "configs/vlasov_plasma_hermite_cirq.yaml", "--format", "openqasm2"])
    assert rc_exp == 0
    assert "OPENQASM 2.0" in capsys.readouterr().out

    proc = subprocess.run(
        [sys.executable, "examples/nonlinear_differential_equations_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "[Krovi23 [441]]" in proc.stdout and "[Engel19 [417]]" in proc.stdout
