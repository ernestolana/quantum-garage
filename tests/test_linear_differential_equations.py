r"""Comprehensive verification & validation suite for *Solving Linear Differential Equations*
(`solving_linear_differential_equations` / `linear_differential_equations`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Optimization, Numerics, and Machine Learning`),
   `Superpolynomial` speedup metadata, aliases, all 19 cited Zoo references
   `[104, 156, 245, 249, 296, 369, 410, 412, 413, 414, 415, 416, 440, 442, 446, 459, 512, 513, 514]`,
   and all 4 native SDKs (`qiskit`, `cirq`, `pennylane`, `qrisp`).
2. Exact Duhamel variation-of-constants $\varphi_1(A T)$ (including singular defective $\det A = 0$),
   Liouville–Jacobi–Abel Wronskian $\det(e^{A T}) = e^{\mathrm{Tr}(A) T}$, Dahlquist / Lumer–Phillips
   logarithmic-norm contraction, Low–Su `[459]` / LCHS Cauchy–Fourier integral, Babbush `[440]` &
   Costa `[369]` mechanical energy conservation, Clader–Montanaro `[249, 296]` FEM preconditioning,
   $N = 2^{50} > 10^{15}$ analytical scaling, Linden et al. `[446]` heat-speedup regime, and edge cases.
3. All 11 Quantum Synthesis Strategies (`berry_multistep_history_qlsa`, `bcow_taylor_series_qlsa`,
   `low_su_eigenvalue_processing`, `babbush_coupled_oscillators`, `costa_wave_equation_hamiltonian`,
   `childs_liu_spectral_chebyshev`, `time_marching_block_encoding`, `fem_preconditioned_elliptic_qlsa`,
   `compressed_gaussian_shadow_ode`, `dqc1_propagator_trace`, `semiclassical_ode_interferometer`).
4. Full TQG Operating System Integration:
   - Multi-SDK parity + `tqg.verify_circuit_equivalence` + `cirq.Simulator(dtype=np.complex128)` + `TQGSubroutineGate`
   - `.controlled()` and `.inverse()` unitarity
   - Symbolic `SymPy` OpenQASM 3.0 + `.bind_parameters()` + `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`shots`) + noisy density-matrix simulation with ZNE mitigation
   - `LinearDifferentialEquationsDialectOp` (`lower_to_logical_ir` + `lower_to_pulse_schedule` OpenQASM 3 `defcal`)
   - `SubroutineDAG`, $N = 2^{40}$ Fault-Tolerant QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     Pareto benchmark, SVG card, `tqg` CLI, and `examples/linear_differential_equations_demo.py`.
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
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations import (
    build_bcow_taylor_history_system,
    build_berry_multistep_history_system,
    build_fem_spai_preconditioner,
    evaluate_lchs_cauchy_propagator,
    solve_duhamel_ode_exact,
)
from tqg.benchmark import render_subroutine_svg_card, run_linear_differential_equations_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.core.operators import PauliHamiltonian
from tqg.dialects import LinearDifferentialEquationsDialectOp, MultiLevelDialectProgram
from tqg.resource_estimation import estimate_linear_differential_equations_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG


def test_zoo_catalog_references_theorems_edge_cases_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "solving_linear_differential_equations" in slugs

    for alias in (
        "solving_linear_differential_equations",
        "linear_differential_equations",
        "linear_ode",
        "quantum_ode",
        "linear_pde",
        "berry_ode",
        "bcow_taylor_ode",
        "lchs",
        "coupled_harmonic_oscillators",
        "time_marching_ode",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "solving_linear_differential_equations"
        assert entry.category == "Optimization, Numerics, and Machine Learning"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in (
            "104", "156", "245", "249", "296", "369", "410", "412", "413", "414",
            "415", "416", "440", "442", "446", "459", "512", "513", "514",
        ):
            assert f"[{cite_num}]" in refs_joined

    # Certify Duhamel, Liouville-Jacobi, Lumer-Phillips, LCHS, Oscillator energy & FEM SPAI across presets
    for preset in (
        "inhomogeneous_damped_spiral_4",
        "singular_nilpotent_driven_4",
        "babbush_expander_oscillators_4",
        "costa_wave_1d_dirichlet_4",
        "walsh_reaction_diffusion_8",
        "periodic_advection_diffusion_4",
        "helmholtz_fem_1d_4",
        "heat_equation_dirichlet_4",
        "free_fermion_kitaev_bdg_4",
    ):
        ana = tqg.analyze_linear_differential_equations(preset)
        assert ana["duhamel_variation_of_constants_verified"] is True
        assert ana["liouville_jacobi_wronskian_verified"] is True
        assert ana["lumer_phillips_log_norm_bound_verified"] is True
        assert ana["lchs_cauchy_integral_verified"] is True
        assert ana["oscillator_energy_conservation_verified"] is True

    # Singular defective generator (det A == 0): A^{-1} does not exist, yet Duhamel phi_1(A T) is exact!
    ana_sing = tqg.analyze_linear_differential_equations("singular_nilpotent_driven_4")
    assert ana_sing["is_singular_generator"] is True
    assert ana_sing["exact_solution_norm"] > 0.1

    # Clader-Montanaro [249, 296] FEM SPAI condition-number reduction
    ana_fem = tqg.analyze_linear_differential_equations("helmholtz_fem_1d_4")
    assert ana_fem["fem_preconditioner_reduction_verified"] is True
    assert ana_fem["fem_condition_reduction_factor"] > 3.0

    # Zero evolution_time edge case: x(0) == initial_x0 exactly
    ana_t0 = tqg.analyze_linear_differential_equations("inhomogeneous_damped_spiral_4", evolution_time=0.0)
    assert ana_t0["exact_solution_norm"] == pytest.approx(math.sqrt(1.0 + 0.25 + 0.0625 + 0.25), abs=1e-12)

    # High-scale O(log N) analytical analyzer at N = 2^50, expander oscillators, 5D wave PDE, 3D heat PDE [446], & 1024-mode free fermions [513]
    ana_q50 = tqg.analyze_linear_differential_equations("walsh_reaction_diffusion_q50")
    assert ana_q50["analytical_parametric"] is True and ana_q50["dimension_n"] == (1 << 50)
    assert 0.0 < ana_q50["exact_normalized_propagator_trace"] < 1.0

    ana_osc40 = tqg.analyze_linear_differential_equations("expander_oscillators_q40")
    assert ana_osc40["complexity"]["in_superpolynomial_quantum_speedup_regime"] is True

    ana_wave5d = tqg.analyze_linear_differential_equations("wave_pde_5d_grid_16")
    assert ana_wave5d["complexity"]["in_superpolynomial_quantum_speedup_regime"] is True

    ana_heat3d = tqg.analyze_linear_differential_equations("heat_pde_3d_grid_64")
    assert ana_heat3d["complexity"]["heat_equation_at_most_quadratic_regime"] is True
    assert ana_heat3d["complexity"]["in_superpolynomial_quantum_speedup_regime"] is False

    ana_ff1024 = tqg.analyze_linear_differential_equations("free_fermion_modes_1024")
    assert ana_ff1024["fock_space_log2_dim"] == 1024 and ana_ff1024["qubit_count_q"] == 11

    # Validation edge cases
    with pytest.raises(ValueError):
        tqg.analyze_linear_differential_equations("inhomogeneous_damped_spiral_4", evolution_time=-0.5)
    with pytest.raises(ValueError):
        tqg.analyze_linear_differential_equations(
            "inhomogeneous_damped_spiral_4",
            initial_x0=[0.0, 0.0, 0.0, 0.0],
            forcing_b=[0.0, 0.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError):
        tqg.analyze_linear_differential_equations("nonexistent_ode_preset_xyz")


def test_all_eleven_synthesis_strategies_and_convergence() -> None:
    # 1. Berry [156] Multistep History QLSA: 4th-order Gauss-Legendre beats 1st-order Backward Euler, and idling steps boost p_succ!
    res_b1 = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="berry_multistep_history_qlsa",
        history_steps_m=3,
        idling_steps_p=1,
        multistep_order=1,
    )
    res_b4 = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="berry_multistep_history_qlsa",
        history_steps_m=4,
        idling_steps_p=4,
        multistep_order=4,
    )
    assert res_b4.diagnostics["normalized_state_l2_error"] < res_b1.diagnostics["normalized_state_l2_error"]
    assert res_b4.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)
    assert res_b4.diagnostics["final_idling_overlap_probability"] > res_b1.diagnostics["final_idling_overlap_probability"]

    # 2. BCOW [410] Truncated Taylor-Series History QLSA: k=6 strictly beats k=1, plus singular driven ODE!
    res_tk1 = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="bcow_taylor_series_qlsa",
        history_steps_m=2,
        taylor_order_k=1,
    )
    res_tk6 = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="bcow_taylor_series_qlsa",
        history_steps_m=2,
        taylor_order_k=6,
    )
    assert res_tk6.diagnostics["normalized_state_l2_error"] < res_tk1.diagnostics["normalized_state_l2_error"]
    assert res_tk6.fidelity_vs_exact == pytest.approx(1.0, abs=1e-8)

    res_sing = tqg.estimate_linear_differential_equations(
        "singular_nilpotent_driven_4",
        method="bcow_taylor_series_qlsa",
        taylor_order_k=6,
    )
    assert res_sing.fidelity_vs_exact == pytest.approx(1.0, abs=1e-7)

    # 3. Low & Su [459] Quantum Eigenvalue Processing / LCHS (state expectation + signed bilinear overlap)
    res_lchs = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="low_su_eigenvalue_processing",
        lchs_quadrature_nodes=180,
    )
    assert res_lchs.fidelity_vs_exact == pytest.approx(1.0, abs=1e-5)

    res_ov_re = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        problem_type="solution_bilinear_overlap",
        method="low_su_eigenvalue_processing",
        quadrature="real",
    )
    assert res_ov_re.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_ov_re.diagnostics["exact_bilinear_overlap_real"], abs=2e-3
    )

    # 4 & 5. Babbush [440] Coupled Classical Harmonic Oscillators & Costa [369] Wave Equation (pure unitary, p_succ == 1.0!)
    res_osc = tqg.estimate_coupled_harmonic_oscillators("babbush_expander_oscillators_4")
    assert res_osc.post_selection_probability == pytest.approx(1.0, abs=1e-12)
    assert res_osc.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)
    assert res_osc.diagnostics["estimated_final_kinetic_energy"] == pytest.approx(
        res_osc.diagnostics["exact_final_kinetic_energy"], abs=1e-10
    )

    res_wave = tqg.estimate_hyperbolic_wave_equation("costa_wave_1d_dirichlet_4")
    assert res_wave.post_selection_probability == pytest.approx(1.0, abs=1e-12)
    assert res_wave.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    # 6. Childs & Liu [416] / CLO [442] Spectral QFT & Walsh-Hadamard PDEs (homogeneous QFT_4 + inhomogeneous Walsh_8)
    res_qft_pde = tqg.estimate_linear_differential_equations(
        "periodic_advection_diffusion_4",
        forcing_b=[0.0, 0.0, 0.0, 0.0],
        method="childs_liu_spectral_chebyshev",
    )
    assert res_qft_pde.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    res_walsh_hom = tqg.estimate_linear_differential_equations(
        "walsh_reaction_diffusion_8",
        forcing_b=[0.0] * 8,
        method="childs_liu_spectral_chebyshev",
    )
    assert res_walsh_hom.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    # 7. Quantum Time-Marching Block-Encoding (without history clock ancillas)
    res_tm1 = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="time_marching_block_encoding",
        time_marching_steps=1,
    )
    res_tm6 = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        method="time_marching_block_encoding",
        time_marching_steps=6,
    )
    assert res_tm6.diagnostics["normalized_state_l2_error"] < res_tm1.diagnostics["normalized_state_l2_error"]
    assert res_tm6.fidelity_vs_exact == pytest.approx(1.0, abs=1e-7)

    # 8. Clader [249] & Montanaro-Pallister [296] Preconditioned FEM Elliptic/Helmholtz Solver
    res_fem = tqg.estimate_preconditioned_fem_pde("helmholtz_fem_1d_4", fem_preconditioner="spai")
    assert res_fem.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)
    assert res_fem.diagnostics["fem_condition_reduction_factor"] > 3.0

    # 9. Stroeks [513] / Barthe [514] / Somma [512] Compressed Majorana BdG / Shadow Dynamics
    res_bdg = tqg.estimate_linear_differential_equations(
        "free_fermion_kitaev_bdg_4",
        method="compressed_gaussian_shadow_ode",
    )
    assert res_bdg.post_selection_probability == pytest.approx(1.0, abs=1e-12)
    assert res_bdg.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    # 10. Linden, Montanaro & Shao [446] DQC1 Heat-Kernel & Propagator Trace
    res_tr = tqg.estimate_dqc1_ode_propagator_trace("heat_equation_dirichlet_4")
    assert res_tr.diagnostics["estimated_normalized_trace"] == pytest.approx(
        res_tr.diagnostics["exact_normalized_trace_real"], abs=1e-10
    )


def test_multi_sdk_circuit_equivalence_and_execution_parity() -> None:
    # 1. Exact IR equivalence across all 4 native SDKs (qiskit, cirq, pennylane, qrisp) + Cirq complex128 + TQGSubroutineGate
    for method_name, inst_name, extra_kw in (
        ("semiclassical_ode_interferometer", "inhomogeneous_damped_spiral_4", {}),
        ("semiclassical_ode_interferometer", "inhomogeneous_damped_spiral_4", {"evaluation_angle": 0.42}),
        ("childs_liu_spectral_chebyshev", "walsh_reaction_diffusion_8", {"evaluation_angle": 0.31}),
        ("babbush_coupled_oscillators", "babbush_expander_oscillators_4", {"evaluation_angle": 0.27}),
    ):
        subs = {
            sdk: tqg.build_linear_differential_equations_subroutine(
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

    # 2. End-to-end execution parity across all 4 SDKs on BCOW Taylor QLSA & Babbush Coupled Oscillators
    exps_bcow = []
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_linear_differential_equations(
            "inhomogeneous_damped_spiral_4",
            method="bcow_taylor_series_qlsa",
            taylor_order_k=5,
            source_language=sdk,
            target_language=sdk,
        )
        assert r_sdk.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)
        exps_bcow.append(r_sdk.diagnostics["estimated_observable_expectation"])
    assert np.allclose(exps_bcow, exps_bcow[0], atol=1e-6)


def test_controlled_and_inverse_unitaries() -> None:
    sub = tqg.build_linear_differential_equations_subroutine(
        "walsh_reaction_diffusion_8",
        method="childs_liu_spectral_chebyshev",
        evaluation_angle=0.47,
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
        sub = tqg.build_linear_differential_equations_subroutine(
            "inhomogeneous_damped_spiral_4",
            method="semiclassical_ode_interferometer",
            evaluation_angle=theta,
            quadrature=quad,
            source_language="pennylane",
        )
        assert sub.ir.is_parameterized and sub.free_parameters == ("theta",)
        qasm3 = sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3 and "theta" in qasm3

        bound = sub.bind_parameters({"theta": 0.58})
        assert not bound.ir.is_parameterized

        obs = PauliHamiltonian.from_any({"ZI": 1.0})
        th_val = 0.58
        omega = float(sub.diagnostics["phase_scale"])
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
    res_shots = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        problem_type="solution_bilinear_overlap",
        method="semiclassical_ode_interferometer",
        mode="shots",
        shots=4096,
    )
    assert res_shots.counts is not None and sum(res_shots.counts.values()) == 4096
    assert res_shots.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_shots.diagnostics["exact_bilinear_overlap_real"], abs=0.07
    )

    res_zne = tqg.estimate_linear_differential_equations(
        "inhomogeneous_damped_spiral_4",
        problem_type="solution_bilinear_overlap",
        method="semiclassical_ode_interferometer",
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
            LinearDifferentialEquationsDialectOp(
                qubits=(0, 1),
                instance="inhomogeneous_damped_spiral_4",
                evaluation_angle=0.45,
                method="semiclassical_ode_interferometer",
            )
        ],
        name="linear_ode_dialect_test",
    )
    ir_logical = prog.lower_to_logical_ir()
    assert ir_logical.num_qubits == 2 and len(ir_logical.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 2. SubroutineDAG
    dag = SubroutineDAG(
        name="linear_ode_dag",
        registers={"probe": 1},
        stages=[
            {
                "type": "linear_differential_equations",
                "targets": "probe",
                "instance": "inhomogeneous_damped_spiral_4",
                "problem_type": "solution_bilinear_overlap",
                "method": "semiclassical_ode_interferometer",
            }
        ],
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 2

    # 3. High-scale QRE & compilation_mode='resource_only' across all 4 SDKs
    rep_bcow = estimate_linear_differential_equations_resources(
        "walsh_reaction_diffusion_q40",
        method="bcow_taylor_series_qlsa",
        error_budget=1e-6,
    )
    rep_berry = estimate_linear_differential_equations_resources(
        "walsh_reaction_diffusion_q40",
        method="berry_multistep_history_qlsa",
        error_budget=1e-6,
    )
    rep_wave = estimate_linear_differential_equations_resources(
        "wave_pde_3d_grid_100",
        method="costa_wave_equation_hamiltonian",
        error_budget=1e-6,
    )
    assert rep_bcow.total_logical_qubits > 40
    assert rep_bcow.toffoli_gates < rep_berry.toffoli_gates
    assert rep_wave.physical_qubits_est > 10_000

    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        sub_ro = tqg.build_linear_differential_equations_subroutine(
            "walsh_reaction_diffusion_q50",
            method="low_su_eigenvalue_processing",
            source_language=sdk,
            compilation_mode="resource_only",
        )
        assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 4. Pareto benchmark & SVG card
    pts = run_linear_differential_equations_benchmark("inhomogeneous_damped_spiral_4")
    assert len(pts) >= 5 and any(p.pareto_optimal for p in pts)
    sub_card = tqg.build_linear_differential_equations_subroutine(
        "babbush_expander_oscillators_4",
        method="babbush_coupled_oscillators",
    )
    svg = render_subroutine_svg_card(sub_card)
    assert "<svg" in svg and "solving_linear_differential_equations" in svg.lower()

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "tqg_ode_cache")
    cfg = tqg.TQGConfig(
        algorithm="solving_linear_differential_equations",
        name="cached_ode",
        parameters={"instance": "inhomogeneous_damped_spiral_4", "evaluation_angle": 0.4},
        hyperparameters={"method": "semiclassical_ode_interferometer"},
    )
    c1 = tqg.compile_subroutine(cfg)
    cache.put("linear_ode_cached_key", c1)
    c2 = cache.get("linear_ode_cached_key", cfg)
    assert c2 is not None
    assert c1.to_language("openqasm2") == c2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_res, _meta = mgr.compile(cfg)
    assert comp_res is not None


def test_cli_and_example_script(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info", "linear_differential_equations"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "Solving Linear Differential Equations" in out_info and "Superpolynomial" in out_info

    rc_bench = cli_main(["bench", "--algorithm", "linear_differential_equations", "--json"])
    assert rc_bench == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert isinstance(bench_data, list) and len(bench_data) >= 5

    rc_launch_qk = cli_main(["launch", "configs/bcow_damped_spiral_ode_qiskit.yaml"])
    assert rc_launch_qk == 0
    _ = capsys.readouterr()

    rc_launch_cq = cli_main(["launch", "configs/babbush_coupled_oscillators_cirq.yaml"])
    assert rc_launch_cq == 0
    _ = capsys.readouterr()

    rc_exp = cli_main(["export", "configs/babbush_coupled_oscillators_cirq.yaml", "--format", "openqasm2"])
    assert rc_exp == 0
    assert "OPENQASM 2.0" in capsys.readouterr().out

    proc = subprocess.run(
        [sys.executable, "examples/linear_differential_equations_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "[BCOW17 [410]]" in proc.stdout and "[Babbush24 [440]]" in proc.stdout
