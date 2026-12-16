r"""Comprehensive verification & validation suite for *Linear Systems* (`linear_systems`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Optimization, Numerics, and Machine Learning`),
   `Superpolynomial` speedup metadata, aliases, cited Zoo references [104, 138, 156, 169, 220,
   246, 249, 251, 263, 279, 296, 297, 309, 402, 421, 433, 494, 559, 560, 566, 644, 677, 678],
   $N = 2^{50} > 10^{15}$ analytical scaling, and Aaronson / CGL–GST–BT low-rank dequantization vs.
   high-rank sparse $\mathsf{BQP}$-complete speedup diagnostics.
2. Exact Moore–Penrose four Penrose axioms, normal-equation orthogonality, Jordan–Wielandt
   Hermitian dilation, Kantorovich quadratic bound, perturbation conditioning bound, Clader [249]
   SPAI condition-number reduction, CKS17 [263] binomial-Chebyshev polynomial accuracy, Costa22 [494]
   nullspace gap, Wossnig [402] Frobenius block-encoding, and validation edge cases.
3. All 11 Quantum Synthesis Strategies across HPD, indefinite Hermitian, non-Hermitian, singular,
   rectangular $4 \times 2$ least-squares, ill-conditioned SPAI, Walsh $\mathbb{Z}_2^q$, circulant,
   QSVM Tikhonov ridge, Tutte planar wheel, and $\mathsf{BQL}$ trace instances.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq` (`dtype=np.complex128`), `pennylane`, and `qrisp` parity +
     `TQGSubroutineGate` + `tqg.verify_circuit_equivalence` + `.controlled()` / `.inverse()`
   - Symbolic `SymPy` `evaluation_angle=theta`, OpenQASM 3.0, `.bind_parameters()`, and
     `tqg.value_and_grad` (`adjoint` vs. `parameter_shift` on both `real` and `imag` quadratures)
   - Finite-shot sampling and noisy density-matrix simulation with ZNE mitigation
   - `MultiLevelDialectProgram` (`LinearSystemsDialectOp` -> `lower_to_logical_ir` +
     `lower_to_pulse_schedule` OpenQASM 3 `defcal`), `SubroutineDAG`, high-scale QRE,
     `SubroutineCache` / `DriftAwareCompilationManager`, CLI (`info`, `launch`, `export`, `bench`),
     and `examples/linear_systems_demo.py`.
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
from tqg.algorithms.optimization_numerics_ml.linear_systems import (
    build_costa_adiabatic_operators,
    build_jordan_wielandt_dilation,
    build_spai_preconditioner,
    build_wossnig_frobenius_block_encoding,
    compute_cks_chebyshev_coefficients,
)
from tqg.benchmark import render_subroutine_svg_card, run_linear_systems_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.core.operators import PauliHamiltonian
from tqg.dialects import LinearSystemsDialectOp, MultiLevelDialectProgram
from tqg.resource_estimation import estimate_linear_systems_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_and_dequantization_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "linear_systems" in slugs

    for alias in (
        "linear_systems",
        "linear_system",
        "hhl",
        "qlsa",
        "quantum_linear_systems",
        "matrix_inversion",
        "moore_penrose_pseudoinverse",
        "vtaa_linear_systems",
        "cks_linear_systems",
        "adiabatic_linear_systems",
        "preconditioned_linear_systems",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "linear_systems"
        assert entry.category == "Optimization, Numerics, and Machine Learning"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in (
            "104",
            "138",
            "156",
            "169",
            "220",
            "246",
            "249",
            "251",
            "263",
            "279",
            "296",
            "297",
            "309",
            "402",
            "421",
            "433",
            "494",
            "559",
            "560",
            "566",
            "644",
            "677",
            "678",
        ):
            assert f"[{cite_num}]" in refs_joined

    # 1. Exact theorems across HPD, rectangular least-squares, singular, non-Hermitian, and SPAI presets
    for preset in (
        "hhl_dyadic_spd_4",
        "cks_indefinite_sparse_4",
        "poisson_1d_fem_4",
        "nonhermitian_advection_4",
        "overdetermined_least_squares_4x2",
        "singular_rank_deficient_4",
        "tutte_planar_wheel_4",
        "qsvm_kernel_ridge_4",
    ):
        ana = tqg.analyze_linear_systems(preset)
        assert ana["moore_penrose_axioms_verified"] is True
        assert ana["jordan_wielandt_dilation_verified"] is True
        assert ana["kantorovich_inequality_verified"] is True
        assert ana["perturbation_condition_bound_verified"] is True

    # Clader-Jacobs-Sprouse [249] SPAI condition-number compression
    ana_spai = tqg.analyze_linear_systems("clader_ill_conditioned_spai_4")
    assert ana_spai["spai_condition_reduction_verified"] is True
    assert ana_spai["spai_condition_reduction_factor"] > 15.0

    # CKS17 [263], Wossnig [402], Jordan-Wielandt [104, 433] & Costa22 [494] operator helpers
    cks = compute_cks_chebyshev_coefficients(4.0, error_budget=1e-7)
    assert cks["max_domain_error"] < 1e-6 and cks["polynomial_degree"] % 2 == 1

    a_rect = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 1.5], [-1.0, 0.5]])
    h_jw = build_jordan_wielandt_dilation(a_rect)
    assert np.allclose(h_jw, h_jw.conj().T, atol=1e-13)
    wzp = build_wossnig_frobenius_block_encoding(a_rect)
    assert wzp["kp_frobenius_identity_verified"] is True

    spai_direct = build_spai_preconditioner(np.diag([25.0, 5.0, 1.0]), max_nnz_per_row=1)
    assert np.isclose(spai_direct["preconditioned_condition_number"], 1.0, atol=1e-12)

    costa_ops = build_costa_adiabatic_operators(
        np.diag([2.0, -1.0]),
        np.array([1.0, 1.0]) / math.sqrt(2.0),
        adiabatic_steps=12,
    )
    assert costa_ops["terminal_spectral_gap"] > 0.2

    # 2. High-scale N = 2^50 > 10^15 analytical scaling & low-rank dequantization vs BQP-speedup regimes
    ana_q50 = tqg.analyze_linear_systems("walsh_dyadic_q50")
    assert ana_q50["exact_available"] is True and ana_q50["num_rows"] == (1 << 50)
    assert ana_q50["complexity"]["in_superpolynomial_bqp_speedup_regime"] is True
    assert ana_q50["complexity"]["vulnerable_to_low_rank_dequantization"] is False
    assert (
        ana_q50["complexity"]["quantum_bql_space_qubits"]
        < ana_q50["complexity"]["classical_nc2_log2_space_bits"]
    )

    ana_lr = tqg.analyze_linear_systems("low_rank_r4_n65536")
    assert ana_lr["complexity"]["vulnerable_to_low_rank_dequantization"] is True
    assert ana_lr["complexity"]["in_superpolynomial_bqp_speedup_regime"] is False

    # 3. Edge cases & alternate spectral functions (shifted_resolvent, inverse_square_root)
    ana_res = tqg.analyze_linear_systems(
        "poisson_1d_fem_4",
        matrix_function="shifted_resolvent",
        resolvent_shift_z=-1.0,
    )
    assert ana_res["solution_norm"] > 0.0
    ana_isqrt = tqg.analyze_linear_systems("hhl_dyadic_spd_4", matrix_function="inverse_square_root")
    assert ana_isqrt["solution_norm"] > 0.0

    with pytest.raises(ValueError, match="non-zero"):
        tqg.analyze_linear_systems("hhl_dyadic_spd_4", rhs_b=[0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Unknown Linear Systems instance"):
        tqg.analyze_linear_systems("nonexistent_linear_preset_xyz")


def test_all_eleven_synthesis_strategies_and_problem_types() -> None:
    # 1. HHL [104] on HPD dyadic (exact clean clock uncomputation!) & indefinite signed dyadic & non-Hermitian
    res_hhl_spd = tqg.estimate_linear_systems(
        "hhl_dyadic_spd_4",
        method="hhl_phase_estimation_inversion",
        hhl_clock_qubits=3,
    )
    assert res_hhl_spd.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)
    assert res_hhl_spd.diagnostics["clean_clock_zero_probability"] == pytest.approx(1.0, abs=1e-10)
    assert res_hhl_spd.diagnostics["estimated_observable_expectation"] == pytest.approx(
        res_hhl_spd.diagnostics["exact_observable_expectation"], abs=1e-10
    )
    assert res_hhl_spd.diagnostics["estimated_solution_norm"] == pytest.approx(
        res_hhl_spd.diagnostics["exact_solution_norm"], abs=1e-10
    )

    res_hhl_indef = tqg.estimate_linear_systems(
        "hhl_indefinite_dyadic_4",
        method="hhl_phase_estimation_inversion",
        hhl_clock_qubits=4,
    )
    assert res_hhl_indef.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)
    assert res_hhl_indef.diagnostics["clean_clock_zero_probability"] == pytest.approx(1.0, abs=1e-10)

    # 2. Ambainis VTAA [138]: verifies coherent amplitude amplification boosts post-selection success probability!
    res_vtaa_0 = tqg.estimate_linear_systems(
        "poisson_1d_fem_4",
        method="vtaa_variable_time_amplification",
        vtaa_amplification_rounds=0,
    )
    res_vtaa_1 = tqg.estimate_linear_systems(
        "poisson_1d_fem_4",
        method="vtaa_variable_time_amplification",
        vtaa_amplification_rounds=1,
    )
    assert res_vtaa_1.post_selection_probability > 2.5 * res_vtaa_0.post_selection_probability
    assert res_vtaa_1.fidelity_vs_exact == pytest.approx(1.0, abs=1e-8)
    assert res_vtaa_1.diagnostics["estimated_solution_norm"] == pytest.approx(
        res_vtaa_1.diagnostics["exact_solution_norm"], rel=1e-4
    )

    # 3. CKS17 Chebyshev LCU [263] & Costa22 Optimal Discrete Adiabatic [494] on non-dyadic indefinite Hermitian
    for m_indef in ("cks_chebyshev_lcu_inversion", "costa_optimal_discrete_adiabatic"):
        res_ind = tqg.estimate_linear_systems("cks_indefinite_sparse_4", method=m_indef, error_budget=1e-6)
        assert res_ind.fidelity_vs_exact == pytest.approx(1.0, abs=1e-5)
        assert res_ind.diagnostics["estimated_observable_expectation"] == pytest.approx(
            res_ind.diagnostics["exact_observable_expectation"], abs=1e-4
        )
    res_costa = tqg.estimate_linear_systems("cks_indefinite_sparse_4", method="costa_optimal_discrete_adiabatic")
    assert res_costa.post_selection_probability > 0.85

    # 4. QSVT Moore-Penrose [433, 169] on rectangular 4x2 least-squares, singular rank-2, non-Hermitian & Tikhonov QSVM
    for inst_mp in (
        "overdetermined_least_squares_4x2",
        "singular_rank_deficient_4",
        "nonhermitian_advection_4",
        "qsvm_kernel_ridge_4",
        "tutte_planar_wheel_4",
    ):
        res_mp = tqg.estimate_linear_systems(inst_mp, method="qsvt_moore_penrose_pseudoinverse", error_budget=1e-7)
        assert res_mp.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)
        assert res_mp.diagnostics["estimated_observable_expectation"] == pytest.approx(
            res_mp.diagnostics["exact_observable_expectation"], abs=1e-5
        )

    # 5. Clader SPAI [249] & Wossnig Dense Frobenius QSVE [402]
    res_spai = tqg.estimate_preconditioned_linear_system("clader_ill_conditioned_spai_4")
    assert res_spai.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)
    assert res_spai.diagnostics["spai_condition_reduction_factor"] > 15.0

    res_wzp = tqg.estimate_linear_systems("qsvm_kernel_ridge_4", method="wossnig_dense_frobenius_qsve")
    assert res_wzp.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)
    assert res_wzp.diagnostics["kp_frobenius_identity_verified"] is True

    # 6. Hadamard Bilinear Interferometer (<c | A^{-1} | b> real & complex imaginary!)
    a_cplx = [[2.0, 0.5j], [-0.5j, 3.0]]
    b_cplx = [1.0, 0.0]
    c_cplx = [0.0, 1.0]
    res_bi_re = tqg.estimate_bilinear_linear_overlap(
        None, matrix_a=a_cplx, rhs_b=b_cplx, probe_c=c_cplx, quadrature="real"
    )
    res_bi_im = tqg.estimate_bilinear_linear_overlap(
        None, matrix_a=a_cplx, rhs_b=b_cplx, probe_c=c_cplx, quadrature="imag"
    )
    assert res_bi_re.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_bi_re.diagnostics["exact_bilinear_overlap_real"], abs=1e-5
    )
    assert res_bi_im.diagnostics["estimated_bilinear_overlap_imag"] == pytest.approx(
        res_bi_im.diagnostics["exact_bilinear_overlap_imag"], abs=1e-5
    )

    # 7. Walsh Z_2^q & Circulant QFT_N diagonal solvers [297] + Ta-Shma BQL DQC1 trace [220, 279]
    res_walsh = tqg.estimate_linear_systems(
        "walsh_z2_hypercube_8",
        problem_type="solution_state_expectation",
        method="circulant_walsh_qft_diagonal_solver",
    )
    assert res_walsh.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    res_circ = tqg.estimate_linear_systems(
        "circulant_toeplitz_4",
        problem_type="solution_state_expectation",
        method="circulant_walsh_qft_diagonal_solver",
    )
    assert res_circ.fidelity_vs_exact == pytest.approx(1.0, abs=1e-10)

    res_tr = tqg.estimate_dqc1_resolvent_trace("hhl_dyadic_spd_4")
    assert res_tr.diagnostics["estimated_normalized_trace"] == pytest.approx(
        res_tr.diagnostics["exact_normalized_trace_real"], abs=1e-5
    )


def test_multi_sdk_parity_cirq_complex128_and_circuit_equivalence() -> None:
    # 1. Exact gate-level equivalence across Qiskit, Cirq, PennyLane & Qrisp on both native zero-Toffoli methods
    for method_name, inst_name, extra_kw in (
        ("semiclassical_spectral_interferometer", "hhl_dyadic_spd_4", {"evaluation_angle": 0.42}),
        ("circulant_walsh_qft_diagonal_solver", "walsh_z2_hypercube_8", {"evaluation_angle": 0.31}),
    ):
        subs = {
            sdk: tqg.build_linear_systems_subroutine(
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

        # Direct Cirq Simulator with dtype=np.complex128 + TQGSubroutineGate composition
        sim = cirq.Simulator(dtype=np.complex128)
        cirq_c = subs["cirq"].to_cirq_circuit()
        sv_direct = sim.simulate(cirq_c).final_state_vector
        qs_gate = cirq.LineQubit.range(subs["qiskit"].num_qubits)
        sv_gate = sim.simulate(cirq.Circuit(subs["qiskit"].to_cirq_gate().on(*qs_gate))).final_state_vector
        assert np.allclose(sv_direct, sv_gate, atol=1e-11)

    # 2. End-to-end execution parity across all 4 target SDKs on QSVT Moore-Penrose
    exps = []
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_linear_systems(
            "overdetermined_least_squares_4x2",
            method="qsvt_moore_penrose_pseudoinverse",
            source_language=sdk,
            target_language=sdk,
        )
        assert r_sdk.fidelity_vs_exact == pytest.approx(1.0, abs=1e-6)
        exps.append(r_sdk.diagnostics["estimated_observable_expectation"])
    assert np.allclose(exps, exps[0], atol=1e-6)


def test_controlled_and_inverse_unitaries() -> None:
    sub = tqg.build_linear_systems_subroutine(
        "walsh_z2_hypercube_8",
        method="circulant_walsh_qft_diagonal_solver",
        evaluation_angle=0.53,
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
        sub = tqg.build_linear_systems_subroutine(
            "hhl_dyadic_spd_4",
            method="semiclassical_spectral_interferometer",
            evaluation_angle=theta,
            quadrature=quad,
            source_language="pennylane",
        )
        assert sub.ir.is_parameterized
        qasm3 = sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3 and "theta" in qasm3

        bound = sub.bind_parameters({"theta": 0.64})
        assert not bound.ir.is_parameterized

        obs = PauliHamiltonian.from_any({"ZI": 1.0})
        th_val = 0.64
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
    res_shots = tqg.estimate_linear_systems(
        "hhl_dyadic_spd_4",
        problem_type="bilinear_overlap",
        method="semiclassical_spectral_interferometer",
        mode="shots",
        shots=4096,
    )
    assert res_shots.counts is not None and sum(res_shots.counts.values()) == 4096
    assert res_shots.diagnostics["estimated_bilinear_overlap_real"] == pytest.approx(
        res_shots.diagnostics["exact_bilinear_overlap_real"], abs=0.06
    )

    res_zne = tqg.estimate_linear_systems(
        "hhl_dyadic_spd_4",
        problem_type="bilinear_overlap",
        method="semiclassical_spectral_interferometer",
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
            LinearSystemsDialectOp(
                qubits=(0, 1),
                instance="hhl_dyadic_spd_4",
                evaluation_angle=0.5,
                method="semiclassical_spectral_interferometer",
            )
        ],
        name="linear_systems_dialect_test",
    )
    ir_logical = prog.lower_to_logical_ir()
    assert ir_logical.num_qubits == 2 and len(ir_logical.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 2. SubroutineDAG
    dag = SubroutineDAG(
        name="linear_systems_dag",
        registers={"probe": 1},
        stages=[
            {
                "type": "linear_systems",
                "targets": "probe",
                "instance": "hhl_dyadic_spd_4",
                "problem_type": "bilinear_overlap",
                "method": "semiclassical_spectral_interferometer",
            }
        ],
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 2

    # 3. High-scale QRE & compilation_mode='resource_only' across all 4 SDKs
    rep_opt = estimate_linear_systems_resources(
        "fem_well_conditioned_q40",
        method="costa_optimal_discrete_adiabatic",
        error_budget=1e-6,
    )
    rep_hhl = estimate_linear_systems_resources(
        "fem_well_conditioned_q40",
        method="hhl_phase_estimation_inversion",
        error_budget=1e-6,
    )
    rep_3d = estimate_linear_systems_resources(
        "poisson_3d_grid_100",
        method="clader_preconditioned_spai",
        error_budget=1e-6,
    )
    assert rep_opt.total_logical_qubits > 40
    assert rep_opt.toffoli_gates < rep_hhl.toffoli_gates
    assert rep_3d.physical_qubits_est > 10_000

    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        sub_ro = tqg.build_linear_systems_subroutine(
            "walsh_dyadic_q50",
            method="costa_optimal_discrete_adiabatic",
            source_language=sdk,
            compilation_mode="resource_only",
        )
        assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 4. Pareto benchmark & SVG card
    pts = run_linear_systems_benchmark("hhl_dyadic_spd_4")
    assert len(pts) >= 5 and any(p.pareto_optimal for p in pts)
    sub_card = tqg.build_linear_systems_subroutine(
        "hhl_dyadic_spd_4",
        method="hhl_phase_estimation_inversion",
        hhl_clock_qubits=3,
    )
    svg = render_subroutine_svg_card(sub_card)
    assert "<svg" in svg and "linear_systems" in svg.lower()

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "tqg_ls_cache")
    cfg = tqg.TQGConfig(
        algorithm="linear_systems",
        name="cached_ls",
        parameters={"instance": "hhl_dyadic_spd_4", "evaluation_angle": 0.4},
        hyperparameters={"method": "semiclassical_spectral_interferometer"},
    )
    c1 = tqg.compile_subroutine(cfg)
    cache.put("linear_systems_cached_key", c1)
    c2 = cache.get("linear_systems_cached_key", cfg)
    assert c2 is not None
    assert c1.to_language("openqasm2") == c2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_res, _meta = mgr.compile(cfg)
    assert comp_res is not None


def test_cli_and_example_script(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info", "linear_systems"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "Linear Systems" in out_info and "Superpolynomial" in out_info

    rc_bench = cli_main(["bench", "--algorithm", "linear_systems", "--json"])
    assert rc_bench == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert isinstance(bench_data, list) and len(bench_data) >= 5

    rc_launch_qk = cli_main(["launch", "configs/hhl_dyadic_spd_qiskit.yaml"])
    assert rc_launch_qk == 0
    _ = capsys.readouterr()

    rc_launch_cq = cli_main(["launch", "configs/walsh_linear_systems_cirq.yaml"])
    assert rc_launch_cq == 0
    _ = capsys.readouterr()

    rc_exp = cli_main(["export", "configs/walsh_linear_systems_cirq.yaml", "--format", "openqasm2"])
    assert rc_exp == 0
    assert "OPENQASM 2.0" in capsys.readouterr().out

    proc = subprocess.run(
        [sys.executable, "examples/linear_systems_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "[HHL09 [104]]" in proc.stdout and "[Costa22 [494]]" in proc.stdout
