r"""Comprehensive verification & validation suite for *Estimating Determinants and Other
Spectral Sums* (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Optimization, Numerics, and Machine Learning`),
   `Superpolynomial` speedup metadata, all aliases, all cited Zoo references
   `[12, 18, 104, 244, 245, 263, 294, 297, 307, 382, 433, 459, 527, 528, 566]`,
   and all 4 native SDKs (`qiskit`, `cirq`, `pennylane`, `qrisp`).
2. Exact spectral-sum & determinant theorems: Hadamard determinant inequality, AM–GM & HM–AM
   Jensen bounds, Jacobi variational derivative $\frac{d}{dt}\ln\det(A + t E)\big|_{t=0} = \mathrm{Tr}(A^{-1}E)$,
   shifted Mercator series & Schwinger–Frullani quadrature convergence, Kirchhoff Matrix-Tree
   rank-completion $\det(\mathcal{L}_G(0|0)) = \frac{1}{N}\det(\mathcal{L}_G + \frac{1}{N}\mathbf{1}\mathbf{1}^T) = \tau(G)$,
   Jordan–Wielandt singular-value dilations, $N = 2^{50} > 10^{15}$ analytical scaling, and edge cases.
3. All 11 Quantum Synthesis Strategies (`glm_quantum_spectral_sampling_qpe`,
   `luongo_shao_qsvt_chebyshev_trace`, `mercator_taylor_logdet_lcu`,
   `schwinger_frullani_heat_kernel_lchs`, `dqc1_purified_spectral_trace`,
   `jordan_wielandt_schatten_singular_qsvt`, `kirchhoff_laplacian_minor_logdet`,
   `von_neumann_entropy_chebyshev_qsvt`, `walsh_circulant_fourier_logdet`,
   `coherent_qae_spectral_sum`, `semiclassical_spectral_sum_interferometer`).
4. Full TQG Operating System Integration:
   - Multi-SDK parity + `tqg.verify_circuit_equivalence` + `cirq.Simulator(dtype=np.complex128)` + `TQGSubroutineGate`
   - `.controlled()` and `.inverse()` unitarity
   - Symbolic `SymPy` OpenQASM 3.0 + `.bind_parameters()` + `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`shots`) + noisy density-matrix simulation with ZNE mitigation
   - `SpectralSumsDialectOp` (`lower_to_logical_ir` + `lower_to_pulse_schedule` OpenQASM 3 `defcal`)
   - `SubroutineDAG`, $N = 2^{40}$ Fault-Tolerant QRE + `resource_only`, `SubroutineCache`,
     `DriftAwareCompilationManager`, Pareto benchmark, SVG card, `tqg` CLI, and `examples/spectral_sums_demo.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np
import pytest
import scipy.linalg
import sympy as sp

import tqg
from tqg.benchmark import render_subroutine_svg_card, run_spectral_sums_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import MultiLevelDialectProgram, SpectralSumsDialectOp
from tqg.resource_estimation import estimate_spectral_sums_resources
from tqg.telemetry import CalibrationTelemetrySnapshot, DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_edge_cases_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "estimating_determinants_and_other_spectral_sums" in slugs

    for alias in (
        "estimating_determinants_and_other_spectral_sums",
        "spectral_sums",
        "spectral_sum",
        "determinant_estimation",
        "estimating_determinants",
        "log_determinant",
        "logdet",
        "luongo_shao_spectral_sums",
        "giovannetti_lloyd_maccone_determinant",
        "quantum_spectral_sampling",
        "von_neumann_entropy",
        "schatten_spectral_sum",
        "kirchhoff_spanning_trees",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "estimating_determinants_and_other_spectral_sums"
        assert entry.category == "Optimization, Numerics, and Machine Learning"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("12", "18", "104", "244", "245", "263", "294", "297", "307", "382", "433", "459", "527", "528", "566"):
            assert f"{cite_num}" in refs_joined

    # Verify all 12 named presets & exact theorem certifications
    for preset in (
        "glm_dyadic_spd_4",
        "luongo_shao_tridiagonal_spd_4",
        "walsh_hadamard_z2_spd_4",
        "circulant_periodic_toeplitz_4",
        "ill_conditioned_hilbert_spd_4",
        "nonhermitian_nonsingular_4",
        "rectangular_tall_singular_4x2",
        "von_neumann_gibbs_density_4",
        "trace_inverse_green_spd_4",
        "kirchhoff_cube_q3_spanning_trees_8",
        "complete_k4_triangles_and_trees_4",
        "schwinger_heat_partition_4",
    ):
        ana = tqg.analyze_spectral_sums(preset)
        assert ana["exact_available"] is True
        assert ana["hadamard_inequality_verified"] is True
        assert ana["jacobi_formula_verified"] is True
        assert ana["am_gm_verified"] is True
        assert ana["hm_am_verified"] is True

    # Check exact closed-form values on canonical benchmarks
    ana_p4 = tqg.analyze_spectral_sums("luongo_shao_tridiagonal_spd_4")
    assert math.isclose(ana_p4["log_determinant"], math.log(55.0), rel_tol=1e-13)
    merc = tqg.evaluate_mercator_logdet_series(
        tqg.resolve_spectral_sums_specification("luongo_shao_tridiagonal_spd_4")["matrix"],
        order_k=26,
    )
    assert merc["absolute_error"] < 1e-8
    frul = tqg.evaluate_frullani_schwinger_logdet_quadrature(
        tqg.resolve_spectral_sums_specification("luongo_shao_tridiagonal_spd_4")["matrix"],
        num_nodes=24,
    )
    assert frul["absolute_error"] < 1e-8

    ana_nh = tqg.analyze_spectral_sums("nonhermitian_nonsingular_4")
    assert ana_nh["determinant_real"] < 0.0
    assert math.isclose(abs(ana_nh["log_determinant_phase"]), math.pi, rel_tol=1e-12)

    ana_q3 = tqg.analyze_spectral_sums("kirchhoff_cube_q3_spanning_trees_8")
    assert ana_q3["kirchhoff_rank_completion_verified"] is True
    assert math.isclose(ana_q3["spanning_tree_count"], 384.0, rel_tol=1e-12)

    ana_k4 = tqg.analyze_spectral_sums("complete_k4_triangles_and_trees_4")
    assert math.isclose(ana_k4["triangle_count"], 4.0, rel_tol=1e-12)
    assert math.isclose(ana_k4["spanning_tree_count"], 16.0, rel_tol=1e-12)

    # High-scale N = 2^50 > 10^15 analytical scaling without dense matrices
    ana_q50 = tqg.analyze_spectral_sums("hypercube_spd_q50")
    assert ana_q50["dimension_n"] == (1 << 50)
    assert ana_q50["analytical_closed_form"] is True
    assert ana_q50["complexity"]["in_superpolynomial_speedup_regime"] is True
    assert ana_q50["log_determinant"] > 1e15

    ana_trees_q50 = tqg.analyze_spectral_sums("hypercube_spanning_trees_q50")
    assert ana_trees_q50["dimension_n"] == (1 << 50)
    assert ana_trees_q50["spanning_tree_log_count"] > 1e15

    ana_pois_1m = tqg.analyze_spectral_sums("poisson_1d_spd_1000000")
    assert math.isclose(ana_pois_1m["log_determinant"], math.log(1_000_001.0), rel_tol=1e-13)

    # Edge cases: singular matrix, disconnected graph, and validation errors
    sing_mat = np.array([[2.0, 2.0], [2.0, 2.0]], dtype=float)
    ana_sing = tqg.analyze_spectral_sums(matrix=sing_mat, problem_type="log_determinant")
    assert ana_sing["is_singular"] is True
    assert ana_sing["determinant_real"] == 0.0
    assert math.isclose(ana_sing["pseudo_log_determinant"], math.log(4.0), rel_tol=1e-12)

    disc_lap = np.diag([1.0, 1.0, 0.0, 0.0]) - np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=float
    )
    kirch_disc = tqg.evaluate_kirchhoff_spanning_trees_exact(disc_lap)
    assert kirch_disc["is_connected_graph"] is False and kirch_disc["spanning_tree_count"] == 0.0

    with pytest.raises(ValueError):
        tqg.analyze_spectral_sums("unknown_nonexistent_preset_xyz")
    with pytest.raises(ValueError):
        tqg.analyze_spectral_sums("glm_dyadic_spd_4", schatten_p=-1.5)
    with pytest.raises(ValueError):
        tqg.analyze_spectral_sums("rectangular_tall_singular_4x2", problem_type="spanning_tree_log_count")


def test_all_eleven_quantum_synthesis_strategies() -> None:
    # 1. GLM [528] QPE Spectral Sampling (exact on 3-bit dyadic SPD)
    res_glm = tqg.estimate_log_determinant(
        "glm_dyadic_spd_4",
        method="glm_quantum_spectral_sampling_qpe",
        qpe_precision_bits=3,
    )
    assert math.isclose(res_glm.diagnostics["estimated_log_determinant"], math.log(3.0 / 32.0), rel_tol=1e-10)

    # 2. Luongo-Shao [527] QSVT Chebyshev Trace (log-det & trace-inverse)
    res_ls = tqg.estimate_log_determinant(
        "luongo_shao_tridiagonal_spd_4",
        method="luongo_shao_qsvt_chebyshev_trace",
        chebyshev_degree=20,
    )
    assert abs(res_ls.diagnostics["estimated_log_determinant"] - math.log(55.0)) < 1e-6

    res_inv = tqg.estimate_trace_inverse(
        "trace_inverse_green_spd_4",
        method="luongo_shao_qsvt_chebyshev_trace",
        chebyshev_degree=20,
    )
    assert abs(res_inv.diagnostics["estimated_trace_inverse"] - res_inv.diagnostics["exact_trace_inverse"]) < 1e-6

    # 3. Shifted Mercator Power-Series LCU
    res_merc = tqg.estimate_log_determinant(
        "luongo_shao_tridiagonal_spd_4",
        method="mercator_taylor_logdet_lcu",
        mercator_order_k=18,
    )
    assert abs(res_merc.diagnostics["estimated_log_determinant"] - math.log(55.0)) < 1e-5

    # 4. Schwinger-Frullani Proper-Time Heat-Kernel Integrator
    res_frul = tqg.estimate_log_determinant(
        "luongo_shao_tridiagonal_spd_4",
        method="schwinger_frullani_heat_kernel_lchs",
        frullani_quadrature_nodes=20,
    )
    assert abs(res_frul.diagnostics["estimated_log_determinant"] - math.log(55.0)) < 1e-5

    res_heat = tqg.estimate_spectral_sums(
        "schwinger_heat_partition_4",
        problem_type="exponential_partition_trace",
        method="schwinger_frullani_heat_kernel_lchs",
    )
    assert abs(res_heat.diagnostics["estimated_partition_trace"] - res_heat.diagnostics["exact_exponential_partition_trace"]) < 1e-9

    # 5. DQC1 Purified Spectral Trace
    res_dqc1 = tqg.estimate_log_determinant(
        "walsh_hadamard_z2_spd_4",
        method="dqc1_purified_spectral_trace",
    )
    assert abs(res_dqc1.diagnostics["estimated_log_determinant"] - res_dqc1.diagnostics["exact_log_determinant"]) < 1e-10

    # 6. Jordan-Wielandt Singular-Value QSVT (Non-Hermitian & Rectangular)
    res_jw_nh = tqg.estimate_log_determinant(
        "nonhermitian_nonsingular_4",
        method="jordan_wielandt_schatten_singular_qsvt",
    )
    assert abs(res_jw_nh.diagnostics["estimated_log_determinant"] - res_jw_nh.diagnostics["exact_log_determinant"]) < 1e-9

    res_jw_rect = tqg.estimate_schatten_spectral_sum(
        "rectangular_tall_singular_4x2",
        schatten_p=3.0,
        method="jordan_wielandt_schatten_singular_qsvt",
    )
    assert abs(res_jw_rect.diagnostics["estimated_schatten_p_norm"] - res_jw_rect.diagnostics["exact_schatten_p_norm"]) < 1e-9

    # 7. Kirchhoff Laplacian Minor & Triangle Count
    res_trees = tqg.estimate_spanning_tree_count("kirchhoff_cube_q3_spanning_trees_8")
    assert abs(res_trees.diagnostics["estimated_spanning_tree_count"] - 384.0) < 1e-6

    res_tri = tqg.estimate_triangle_count_trace("complete_k4_triangles_and_trees_4")
    assert abs(res_tri.diagnostics["estimated_triangle_count"] - 4.0) < 1e-9

    # 8. Von Neumann Entropy Chebyshev QSVT
    res_vn = tqg.estimate_von_neumann_entropy("von_neumann_gibbs_density_4", chebyshev_degree=24)
    assert abs(res_vn.diagnostics["estimated_von_neumann_entropy"] - res_vn.diagnostics["exact_von_neumann_entropy"]) < 1e-7

    # 9. Walsh-Hadamard & Circulant QFT Diagonalizer
    res_walsh = tqg.estimate_log_determinant("walsh_hadamard_z2_spd_4", method="walsh_circulant_fourier_logdet")
    assert abs(res_walsh.diagnostics["estimated_log_determinant"] - res_walsh.diagnostics["exact_log_determinant"]) < 1e-10

    res_circ = tqg.estimate_log_determinant("circulant_periodic_toeplitz_4", method="walsh_circulant_fourier_logdet")
    assert abs(res_circ.diagnostics["estimated_log_determinant"] - res_circ.diagnostics["exact_log_determinant"]) < 1e-10

    # 10. Coherent Grover-QAE Spectral Sum
    res_qae = tqg.estimate_log_determinant(
        "luongo_shao_tridiagonal_spd_4",
        method="coherent_qae_spectral_sum",
        qae_precision_bits=5,
    )
    assert abs(res_qae.diagnostics["estimated_log_determinant"] - math.log(55.0)) < 0.25

    # 11. Semiclassical 2-Qubit Zero-Toffoli Interferometer
    res_sc = tqg.estimate_log_determinant(
        "luongo_shao_tridiagonal_spd_4",
        method="semiclassical_spectral_sum_interferometer",
    )
    assert abs(res_sc.diagnostics["estimated_log_determinant"] - math.log(55.0)) < 1e-11


def test_multi_sdk_parity_circuit_equivalence_controls_inverse_and_autograd() -> None:
    subs = {
        sdk: tqg.build_spectral_sums_subroutine(
            "walsh_hadamard_z2_spd_4",
            evaluation_angle=0.33,
            quadrature="imag",
            method="walsh_circulant_fourier_logdet",
            source_language=sdk,
            optimization_level=0,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    vals = {}
    for sdk, sub in subs.items():
        if sdk != "qiskit":
            eq = tqg.verify_circuit_equivalence(subs["qiskit"].ir, sub.ir, atol=1e-10)
            assert eq.equivalent_up_to_global_phase is True, f"Circuit equivalence failed for {sdk}: {eq}"
            assert eq.max_discrepancy < 1e-10
        r_sdk = tqg.estimate_spectral_sums(
            "walsh_hadamard_z2_spd_4",
            evaluation_angle=0.33,
            quadrature="imag",
            method="walsh_circulant_fourier_logdet",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        vals[sdk] = r_sdk.diagnostics["estimated_value_real"]

    for sdk in ("cirq", "pennylane", "qrisp"):
        assert abs(vals[sdk] - vals["qiskit"]) < 1e-11

    # Direct Cirq TQGSubroutineGate & cirq.Simulator(dtype=np.complex128) verification
    sub_cirq = tqg.build_spectral_sums_subroutine(
        "glm_dyadic_spd_4",
        method="semiclassical_spectral_sum_interferometer",
        source_language="cirq",
    )
    qs = cirq.LineQubit.range(sub_cirq.num_qubits)
    gate_cirq = tqg.TQGSubroutineGate(sub_cirq)
    c_wrap = cirq.Circuit(gate_cirq.on(*qs))
    sv_c = cirq.Simulator(dtype=np.complex128).simulate(c_wrap, qubit_order=qs).final_state_vector
    z0_c = 2.0 * float(np.sum(np.abs(sv_c.reshape(2, -1)[0]) ** 2)) - 1.0
    assert abs(sub_cirq.diagnostics["rescaling_factor"] * z0_c - math.log(3.0 / 32.0)) < 1e-11

    # .inverse() and .controlled() unitarity
    inv_sub = sub_cirq.inverse()
    c_id = cirq.Circuit()
    sub_cirq.compose_into(c_id, qubits=qs)
    inv_sub.compose_into(c_id, qubits=qs)
    sv_id = cirq.Simulator(dtype=np.complex128).simulate(c_id, qubit_order=qs).final_state_vector
    assert abs(abs(sv_id[0]) - 1.0) < 1e-12

    ctrl_sub = sub_cirq.controlled(num_ctrl_qubits=1, ctrl_state="1")
    qs_ctrl = cirq.LineQubit.range(ctrl_sub.num_qubits)
    c_off = cirq.Circuit()
    ctrl_sub.compose_into(c_off, qubits=qs_ctrl)
    sv_off = cirq.Simulator(dtype=np.complex128).simulate(c_off, qubit_order=qs_ctrl).final_state_vector
    assert abs(abs(sv_off[0]) - 1.0) < 1e-12

    # Symbolic SymPy OpenQASM 3.0 export + .bind_parameters() + Adjoint vs Parameter-Shift Autograd
    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_spectral_sums_subroutine(
        "walsh_hadamard_z2_spd_4",
        evaluation_angle=theta,
        quadrature="imag",
        register_mode="full_register",
        method="walsh_circulant_fourier_logdet",
        source_language="qiskit",
    )
    qasm3 = sub_sym.to_language("openqasm3")
    assert "OPENQASM 3" in qasm3 and "theta" in qasm3

    bound = sub_sym.bind_parameters({"theta": 0.0})
    qs_b = cirq.LineQubit.range(bound.num_qubits)
    sv_b0 = cirq.Simulator(dtype=np.complex128).simulate(bound.to_language("cirq"), qubit_order=qs_b).final_state_vector
    z0_at_0 = 2.0 * float(np.sum(np.abs(sv_b0.reshape(2, -1)[0]) ** 2)) - 1.0
    assert abs(z0_at_0) < 1e-12

    val_adj, grad_adj = tqg.value_and_grad(sub_sym, {"ZIIII": 1.0}, {"theta": 0.0}, method="adjoint")
    val_ps, grad_ps = tqg.value_and_grad(sub_sym, {"ZIIII": 1.0}, {"theta": 0.0}, method="parameter_shift")
    assert abs(val_adj - val_ps) < 1e-12
    assert abs(float(grad_adj[0]) - float(grad_ps[0])) < 1e-11
    # At theta=0, d/dtheta Im((1/4) Tr(e^{-i theta A})) = -(1/4) Tr(A) = -2.5!
    assert abs(float(grad_adj[0]) - (-2.5)) < 1e-11


def test_shots_zne_mitigation_dialects_dag_qre_cache_telemetry_and_cli(tmp_path: Path) -> None:
    # 1. Finite-shot sampling & ZNE error mitigation
    res_shots = tqg.estimate_log_determinant(
        "glm_dyadic_spd_4",
        method="semiclassical_spectral_sum_interferometer",
        mode="shots",
        shots=8192,
    )
    assert abs(res_shots.diagnostics["estimated_log_determinant"] - math.log(3.0 / 32.0)) < 0.12

    res_unmit = tqg.estimate_spectral_sums(
        "luongo_shao_tridiagonal_spd_4",
        method="semiclassical_spectral_sum_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.03,
        zne_enabled=False,
    )
    res_zne = tqg.estimate_spectral_sums(
        "luongo_shao_tridiagonal_spd_4",
        method="semiclassical_spectral_sum_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.03,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    exact_ld = math.log(55.0)
    assert abs(res_zne.diagnostics["estimated_log_determinant"] - exact_ld) < abs(
        res_unmit.diagnostics["estimated_log_determinant"] - exact_ld
    )

    # 2. MultiLevelDialectProgram -> Logical IR -> PulseSchedule (OpenQASM 3 defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            SpectralSumsDialectOp(
                qubits=(0, 1),
                instance="glm_dyadic_spd_4",
                problem_type="log_determinant",
                method="semiclassical_spectral_sum_interferometer",
            )
        ],
    )
    ir_low = prog.lower_to_logical_ir()
    assert ir_low.num_qubits == 2 and len(ir_low.instructions) >= 5
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 3. SubroutineDAG multi-stage workflow with AncillaPool clean borrow/release
    dag = SubroutineDAG.from_dict(
        {
            "name": "spectral_sums_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "spectral_sums",
                    "targets": ["probe"],
                    "instance": "glm_dyadic_spd_4",
                    "problem_type": "log_determinant",
                    "method": "semiclassical_spectral_sum_interferometer",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 2
    assert len(dag_res.expectation_values) == 1

    # 4. High-scale N = 2^40 QRE & compilation_mode="resource_only"
    qre_ls = estimate_spectral_sums_resources(
        "hypercube_spd_q40",
        method="luongo_shao_qsvt_chebyshev_trace",
        error_budget=1e-4,
    )
    qre_glm = estimate_spectral_sums_resources(
        "hypercube_spd_q40",
        method="glm_quantum_spectral_sampling_qpe",
        error_budget=1e-4,
    )
    assert qre_ls.total_logical_qubits > 80
    assert qre_ls.surface_code_distance >= 7
    assert qre_ls.query_or_step_count < qre_glm.query_or_step_count  # O(1/eps) vs O(1/eps^3)!

    sub_ro = tqg.build_spectral_sums_subroutine(
        "hypercube_spd_q45",
        method="luongo_shao_qsvt_chebyshev_trace",
        compilation_mode="resource_only",
    )
    assert sub_ro.num_qubits > 90
    assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "ss_cache")
    cfg_c = tqg.TQGConfig(
        algorithm="estimating_determinants_and_other_spectral_sums",
        parameters={"instance": "glm_dyadic_spd_4"},
        hyperparameters={"method": "semiclassical_spectral_sum_interferometer"},
    )
    sub1 = tqg.compile_subroutine(cfg_c)
    cache.put("spectral_sums_cached_key", sub1)
    sub2 = cache.get("spectral_sums_cached_key", cfg_c)
    assert sub2 is not None
    assert sub1.to_language("openqasm2") == sub2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_init, _meta = mgr.compile(cfg_c)
    assert comp_init is not None and comp_init.num_qubits == sub1.num_qubits

    # 6. Pareto benchmark, SVG card, CLI, YAML launch files & demo script
    pts = run_spectral_sums_benchmark("glm_dyadic_spd_4")
    assert len(pts) >= 5 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(sub1)
    assert "<svg" in svg and "estimating_determinants_and_other_spectral_sums" in svg

    assert cli_main(["info", "spectral_sums"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "glm_dyadic_spectral_sums_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "walsh_logdet_spectral_sums_cirq.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "spectral_sums", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "spectral_sums_demo.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Demo failed:\n{proc.stderr}\n{proc.stdout}"
