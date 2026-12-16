r"""End-to-end verification suite for *Quantum Approximate Optimization*
(`quantum_approximate_optimization` / `qaoa`).

Covers:
1. Quantum Algorithm Zoo catalog registration, `Superpolynomial` speedup metadata, aliases,
   and all cited Zoo references `[242, 243, 260, 300, 301, 302, 314, 451, 452, 476, 531, 532, 18]`.
2. Exact Wang–Hadfield–FGG $p=1$ closed-form MaxCut theorem, FGG `[242]` Jordan–Wigner
   ring-of-disagreements $(2p+1)/(2p+2)$ theorem, Shaydulin et al. `[451]` LABS Barker-4/5 optima
   & $N=64$ scaling advantage, Farhi–Gutmann–Ranard–Villalonga `[531]` high-girth $3$-regular
   bounds, Boulebnane et al. `[532]` spin-boson Sherrington–Kirkpatrick Parisi limit, Yang et al.
   `[314]` Pontryagin bang-bang switching functions, Farhi–Harrow `[302]` IQP anti-concentration,
   and validation edge cases.
3. All 11 quantum synthesis strategies across MaxCut, `Max-E3LIN2`, `LABS`, Boolean $3$-SAT,
   high-girth $3$-regular MaxCut & MIS, Sherrington–Kirkpatrick 1-factorization, Wecker pre-annealed
   ramps, warm-start cut relaxations, Hamming-conserving Dicke-$XY$ mixers, Grover-QAOA, and 2Q
   expectation interferometers.
4. Multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`), `verify_circuit_equivalence`,
   `cirq.Simulator(dtype=np.complex128)`, `.controlled()` / `.inverse()`, symbolic `SymPy`
   OpenQASM 3.0 export, and `value_and_grad` (`adjoint` vs. `parameter_shift`).
5. Shots + ZNE mitigation, `MultiLevelDialectProgram` (`lower_to_logical_ir` +
   `lower_to_pulse_schedule`), `SubroutineDAG`, high-scale QRE, `SubroutineCache`,
   `DriftAwareCompilationManager`, Pareto benchmarks, SVG cards, CLI, YAML configs & demo.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np
import pytest
import sympy as sp

import tqg
from tqg.benchmark import (
    render_subroutine_svg_card,
    run_quantum_approximate_optimization_benchmark,
)
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import MultiLevelDialectProgram, QuantumApproximateOptimizationDialectOp
from tqg.resource_estimation import estimate_quantum_approximate_optimization_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_and_high_scale_analyzer() -> None:
    entry = tqg.ZooRegistry.get_entry("quantum_approximate_optimization")
    assert entry.title == "Quantum Approximate Optimization"
    assert entry.category == "Optimization, Numerics, and Machine Learning"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}

    for alias in (
        "qaoa",
        "quantum_approximate_optimization_algorithm",
        "maxcut_qaoa",
        "max_e3lin2",
        "max_e3lin2_qaoa",
        "labs_qaoa",
        "low_autocorrelation_binary_sequences",
        "ksat_qaoa",
        "sherrington_kirkpatrick_qaoa",
        "spin_boson_qaoa",
        "high_girth_maxcut_qaoa",
        "warm_start_qaoa",
        "xy_mixer_qaoa",
    ):
        assert tqg.ZooRegistry.resolve_slug(alias) == "quantum_approximate_optimization"

    refs_joined = " ".join(entry.key_references)
    for cite_tag in (
        "[242]",
        "1411.4028",
        "[243]",
        "1412.6062",
        "[260]",
        "1505.03424",
        "[300]",
        "1601.01744",
        "[301]",
        "1605.05370",
        "[302]",
        "1602.07674",
        "[314]",
        "1607.06473",
        "[451]",
        "eadm6761",
        "[452]",
        "2110.14206",
        "[476]",
        "2208.06909",
        "[531]",
        "2503.12789",
        "[532]",
        "2505.07929",
        "[18]",
    ):
        assert cite_tag in refs_joined, f"Missing cited Zoo reference {cite_tag}"

    # 1. Exact FGG [242] Ring of Disagreements (2p+1)/(2p+2) & p=1 closed-form MaxCut theorem
    ana_c6_p1 = tqg.analyze_quantum_approximate_optimization("ring_of_disagreements_c6", depth_p=1)
    assert ana_c6_p1["p1_closed_form_theorem_verified"] is True
    assert np.isclose(ana_c6_p1["approximation_ratio"], 0.75, atol=1e-10)
    assert abs(ana_c6_p1["pontryagin_switching_functions"][0]) < 1e-10

    ana_c6_p2 = tqg.analyze_quantum_approximate_optimization("ring_of_disagreements_c6", depth_p=2)
    assert np.isclose(ana_c6_p2["approximation_ratio"], 5.0 / 6.0, atol=1e-4)

    # Weighted MaxCut with triangles: verify general weighted p=1 closed-form theorem!
    ana_w5 = tqg.analyze_quantum_approximate_optimization(
        "weighted_maxcut_butterfly_5",
        depth_p=1,
        gammas=[0.62],
        betas=[0.33],
    )
    assert ana_w5["p1_closed_form_theorem_verified"] is True
    assert np.isclose(ana_w5["p1_closed_form_expectation"], ana_w5["qaoa_expected_objective"], atol=1e-12)

    # 2. Triangle-free 3-regular K_{3,3} exact p=1 bound 1/2 + 1/(3*sqrt(3)) = 0.6924500897...
    ana_k33 = tqg.analyze_quantum_approximate_optimization("triangle_free_3regular_k33", depth_p=1)
    assert ana_k33["p1_closed_form_theorem_verified"] is True
    assert np.isclose(
        ana_k33["qaoa_expected_objective"] / 9.0,
        0.5 + 1.0 / (3.0 * math.sqrt(3.0)),
        atol=1e-11,
    )

    # 3. Shaydulin et al. [451] LABS Barker-5 exact optimum E_min=2.0, Merit Factor F=6.25
    ana_b5 = tqg.analyze_quantum_approximate_optimization("labs_barker_n5", depth_p=2)
    assert np.isclose(ana_b5["optimal_labs_sidelobe_energy"], 2.0, atol=1e-12)
    assert np.isclose(ana_b5["optimal_labs_merit_factor"], 6.25, atol=1e-12)
    assert ana_b5["qaoa_expected_objective"] < ana_b5["uniform_expected_objective"] - 1.5

    # 4. High-scale analytical benchmarks: n=1000 g=16 3-regular [531], LABS N=64 [451], 8-SAT n=200 [476], Spin-Boson SK [532]
    ana_hg1k = tqg.analyze_quantum_approximate_optimization("high_girth_3regular_n1000_g16", depth_p=7)
    assert ana_hg1k["high_girth_diagnostics"]["exceeds_prior_classical_girth16_bound"] is True
    assert ana_hg1k["complexity"]["in_superpolynomial_speedup_regime"] is True

    ana_labs64 = tqg.analyze_quantum_approximate_optimization("labs_sidelobe_n64")
    assert ana_labs64["complexity"]["in_superpolynomial_speedup_regime"] is True
    assert ana_labs64["complexity"]["log2_quantum_scaling_advantage"] > 9.0

    ana_8sat = tqg.analyze_quantum_approximate_optimization("random_ksat_k8_n200")
    assert ana_8sat["complexity"]["in_superpolynomial_speedup_regime"] is True
    assert ana_8sat["complexity"]["log2_quantum_scaling_advantage"] > 5.5

    sk_p1 = tqg.evaluate_spin_boson_sk_limit(1)
    sk_p160 = tqg.evaluate_spin_boson_sk_limit(160)
    assert np.isclose(sk_p1["sk_energy_constant_nu_p"], 1.0 / math.sqrt(math.e), atol=1e-12)
    assert sk_p160["relative_residual_eps"] <= 0.022 + 1e-4

    # 5. Validation edge cases
    with pytest.raises(ValueError, match="Self-loop"):
        tqg.analyze_quantum_approximate_optimization(None, graph_edges=[(0, 0, 1.0), (0, 1, 1.0)])
    with pytest.raises(ValueError, match="distinct"):
        tqg.analyze_quantum_approximate_optimization(None, lin2_clauses=[((0, 0, 1), 1, 1.0)])
    with pytest.raises(ValueError, match="Duplicate variable"):
        tqg.analyze_quantum_approximate_optimization(None, ksat_clauses=[(((0, 1), (0, -1)), 1.0)])
    with pytest.raises(ValueError, match="hamming_weight_k"):
        tqg.analyze_quantum_approximate_optimization("ring_of_disagreements_c4", hamming_weight_k=4)
    with pytest.raises(ValueError, match="depth_p"):
        tqg.analyze_quantum_approximate_optimization("ring_of_disagreements_c4", depth_p=0)
    with pytest.raises(ValueError, match="Unknown QAOA preset"):
        tqg.analyze_quantum_approximate_optimization("nonexistent_qaoa_preset")


def test_all_eleven_quantum_synthesis_strategies() -> None:
    # 1. farhi_standard_qaoa [242]: C_4 p=1 => <C>=3.0, p=2 => <C>=4.0 (exact!)
    r1_p1 = tqg.solve_qaoa_maxcut("ring_of_disagreements_c4", depth_p=1)
    r1_p2 = tqg.solve_qaoa_maxcut("ring_of_disagreements_c4", depth_p=2)
    assert np.isclose(r1_p1.diagnostics["estimated_objective_value"], 3.0, atol=1e-10)
    assert np.isclose(r1_p2.diagnostics["estimated_objective_value"], 4.0, atol=1e-6)
    assert r1_p1.fidelity_vs_exact is not None and r1_p1.fidelity_vs_exact > 1.0 - 1e-11

    # 2. max_e3lin2_bounded_degree_qaoa [243, 300]: 4v, 4c parity system (unique solution 1000 satisfies all 4 clauses)
    r2 = tqg.solve_qaoa_max_e3lin2("fgg_max_e3lin2_bounded_4v_4c", depth_p=1)
    assert r2.diagnostics["estimated_objective_value"] > 2.85
    assert r2.diagnostics["best_sampled_objective"] == 4.0
    assert r2.fidelity_vs_exact is not None and r2.fidelity_vs_exact > 1.0 - 1e-11

    # 3. labs_quartic_sidelobe_qaoa [451]: Barker-4 (E_min=2.0, F_max=4.0)
    r3 = tqg.solve_qaoa_labs("labs_barker_n4", depth_p=2)
    assert r3.diagnostics["estimated_sidelobe_energy"] < 3.0
    assert np.isclose(r3.diagnostics["best_sampled_merit_factor"], 4.0, atol=1e-9)
    assert r3.fidelity_vs_exact is not None and r3.fidelity_vs_exact > 1.0 - 1e-11

    # 4. boulebnane_ksat_clause_qaoa [476]: Planted 3-SAT (4v, 6c, all 6 clauses satisfiable)
    r4 = tqg.solve_qaoa_boolean_ksat("boulebnane_3sat_planted_4v_6c", depth_p=2)
    assert r4.diagnostics["estimated_objective_value"] > 5.55
    assert r4.diagnostics["best_sampled_objective"] == 6.0
    assert r4.diagnostics["best_sampled_bitstring"] in r4.diagnostics["optimal_bitstrings"]
    assert r4.fidelity_vs_exact is not None and r4.fidelity_vs_exact > 1.0 - 1e-11

    # 5. high_girth_tree_fixed_angle_qaoa [452, 531]: K_{3,3} training-free universal tree angle
    r5 = tqg.solve_qaoa_high_girth_maxcut("triangle_free_3regular_k33", depth_p=1)
    assert np.isclose(
        r5.diagnostics["estimated_objective_value"] / 9.0,
        0.5 + 1.0 / (3.0 * math.sqrt(3.0)),
        atol=1e-11,
    )

    # 6. sk_spin_boson_swap_network_qaoa [452, 532]: 1-factorization parallel matching SK spin glass
    r6 = tqg.solve_qaoa_sherrington_kirkpatrick("sherrington_kirkpatrick_n4_planted", depth_p=2)
    assert r6.diagnostics["parallel_1factor_matching_rounds"] == 3
    assert r6.diagnostics["approximation_ratio"] > 0.85
    assert r6.fidelity_vs_exact is not None and r6.fidelity_vs_exact > 1.0 - 1e-11

    # 7. wecker_preannealed_multi_angle_qaoa [301]: monotonic ramp improvement p=1 -> p=3
    r7_p1 = tqg.estimate_quantum_approximate_optimization(
        "weighted_maxcut_butterfly_5",
        depth_p=1,
        method="wecker_preannealed_multi_angle_qaoa",
    )
    r7_p3 = tqg.estimate_quantum_approximate_optimization(
        "weighted_maxcut_butterfly_5",
        depth_p=3,
        method="wecker_preannealed_multi_angle_qaoa",
    )
    assert r7_p3.diagnostics["estimated_objective_value"] > r7_p1.diagnostics["estimated_objective_value"]

    # 8. warm_start_sdp_qaoa [314]: beats standard p=1 QAOA on weighted butterfly graph
    r8 = tqg.estimate_quantum_approximate_optimization(
        "weighted_maxcut_butterfly_5",
        depth_p=1,
        method="warm_start_sdp_qaoa",
    )
    assert r8.diagnostics["approximation_ratio"] > 0.85
    assert r8.fidelity_vs_exact is not None and r8.fidelity_vs_exact > 1.0 - 1e-11

    # 9. xy_hamming_constrained_qaoa: strict Hamming-weight k=2 conservation (0.00e+00 leakage!)
    r9 = tqg.estimate_quantum_approximate_optimization(
        "balanced_bisection_k4_hamming2",
        depth_p=2,
        method="xy_hamming_constrained_qaoa",
    )
    assert np.isclose(r9.diagnostics["sampled_feasible_probability"], 1.0, atol=1e-12)
    assert r9.diagnostics["approximation_ratio"] > 0.98
    assert r9.fidelity_vs_exact is not None and r9.fidelity_vs_exact > 1.0 - 1e-11

    # 10. grover_minimum_finding_qaoa [451, 476, 18]: amplifies optimal sampling probability on K_{3,3}
    r10 = tqg.estimate_quantum_approximate_optimization(
        "triangle_free_3regular_k33",
        depth_p=1,
        method="grover_minimum_finding_qaoa",
        grover_iterations=1,
    )
    r10_base = tqg.solve_qaoa_high_girth_maxcut("triangle_free_3regular_k33", depth_p=1)
    assert r10.diagnostics["sampled_optimal_probability"] > r10_base.diagnostics["sampled_optimal_probability"] + 0.45
    assert r10.fidelity_vs_exact is not None and r10.fidelity_vs_exact > 1.0 - 1e-11

    # 11. semiclassical_qaoa_expectation_interferometer (2Q zero-Toffoli)
    r11 = tqg.estimate_quantum_approximate_optimization(
        "ring_of_disagreements_c4",
        depth_p=1,
        method="semiclassical_qaoa_expectation_interferometer",
    )
    assert np.isclose(r11.diagnostics["estimated_objective_value"], 3.0, atol=1e-11)


def test_multi_sdk_parity_circuit_equivalence_controls_inverse_and_autograd() -> None:
    subs = {
        sdk: tqg.build_quantum_approximate_optimization_subroutine(
            "ring_of_disagreements_c4",
            gammas=(0.65,),
            betas=(0.38,),
            method="farhi_standard_qaoa",
            source_language=sdk,
            optimization_level=0,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    exact_c4 = tqg.evaluate_p1_maxcut_closed_form(
        4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 1.0)], 0.65, 0.38
    )
    for sdk, sub in subs.items():
        if sdk != "qiskit":
            eq = tqg.verify_circuit_equivalence(subs["qiskit"].ir, sub.ir, atol=1e-10)
            assert eq.equivalent_up_to_global_phase is True, f"Equivalence failed for {sdk}: {eq}"
            assert eq.max_discrepancy < 1e-10
        r_sdk = tqg.estimate_quantum_approximate_optimization(
            "ring_of_disagreements_c4",
            gammas=(0.65,),
            betas=(0.38,),
            method="farhi_standard_qaoa",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        assert abs(r_sdk.diagnostics["estimated_objective_value"] - exact_c4) < 1e-11

    # Direct Cirq TQGSubroutineGate & cirq.Simulator(dtype=np.complex128) verification
    sub_cirq = subs["cirq"]
    qs = cirq.LineQubit.range(sub_cirq.num_qubits)
    gate_cirq = tqg.TQGSubroutineGate(sub_cirq)
    sv_c = cirq.Simulator(dtype=np.complex128).simulate(cirq.Circuit(gate_cirq.on(*qs)), qubit_order=qs).final_state_vector
    assert abs(float(np.linalg.norm(sv_c)) - 1.0) < 1e-13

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
    g0, b0 = sp.Symbol("gamma_0", real=True), sp.Symbol("beta_0", real=True)
    sub_sym = tqg.build_quantum_approximate_optimization_subroutine(
        "ring_of_disagreements_c4",
        gammas=(g0,),
        betas=(b0,),
        method="farhi_standard_qaoa",
        source_language="pennylane",
    )
    qasm3 = sub_sym.to_language("openqasm3")
    assert "OPENQASM 3" in qasm3 and "gamma_0" in qasm3 and "beta_0" in qasm3

    bound_opt = sub_sym.bind_parameters({"gamma_0": 0.25 * math.pi, "beta_0": 0.125 * math.pi})
    assert not bound_opt.ir.is_parameterized

    # Exact C_4 p=1 analytical expectation: <C>(gamma, beta) = 2 + sin(4*beta) * sin(2*gamma)
    obs_c4 = {"ZZII": -0.5, "IZZI": -0.5, "IIZZ": -0.5, "ZIIZ": -0.5, "IIII": 2.0}
    pt_bind = {"beta_0": 0.31, "gamma_0": 0.58}
    val_adj, grad_adj = tqg.value_and_grad(sub_sym, obs_c4, pt_bind, method="adjoint")
    val_ps, grad_ps = tqg.value_and_grad(sub_sym, obs_c4, pt_bind, method="parameter_shift")
    # free_parameters sorted alphabetically: ('beta_0', 'gamma_0')
    expected_val = 2.0 + math.sin(4.0 * 0.31) * math.sin(2.0 * 0.58)
    expected_db = 4.0 * math.cos(4.0 * 0.31) * math.sin(2.0 * 0.58)
    expected_dg = 2.0 * math.sin(4.0 * 0.31) * math.cos(2.0 * 0.58)
    assert abs(val_adj - expected_val) < 1e-11
    assert abs(val_adj - val_ps) < 1e-11
    assert np.allclose(grad_adj, grad_ps, atol=1e-10)
    assert np.allclose(grad_adj, [expected_db, expected_dg], atol=1e-10)


def test_shots_zne_mitigation_dialects_dag_qre_cache_telemetry_and_cli(tmp_path: Path) -> None:
    # 1. Finite-shot sampling & ZNE error mitigation
    res_shots = tqg.solve_qaoa_maxcut(
        "ring_of_disagreements_c4",
        depth_p=1,
        mode="shots",
        shots=4096,
    )
    assert abs(res_shots.diagnostics["estimated_objective_value"] - 3.0) < 0.15
    assert res_shots.diagnostics["best_sampled_objective"] == 4.0

    res_unmit = tqg.estimate_quantum_approximate_optimization(
        "ring_of_disagreements_c4",
        method="semiclassical_qaoa_expectation_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.04,
        zne_enabled=False,
    )
    res_zne = tqg.estimate_quantum_approximate_optimization(
        "ring_of_disagreements_c4",
        method="semiclassical_qaoa_expectation_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.04,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(res_zne.diagnostics["estimated_objective_value"] - 3.0) < abs(
        res_unmit.diagnostics["estimated_objective_value"] - 3.0
    )

    # 2. MultiLevelDialectProgram -> Logical IR -> PulseSchedule (OpenQASM 3 defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=4,
        ops=[
            QuantumApproximateOptimizationDialectOp(
                qubits=(0, 1, 2, 3),
                instance="ring_of_disagreements_c4",
                depth_p=1,
                method="farhi_standard_qaoa",
            )
        ],
    )
    ir_low = prog.lower_to_logical_ir()
    assert ir_low.num_qubits == 4 and len(ir_low.instructions) >= 12
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 3. SubroutineDAG multi-stage workflow
    dag = SubroutineDAG.from_dict(
        {
            "name": "qaoa_ring_c4_dag",
            "registers": {"q": 4},
            "stages": [
                {
                    "type": "quantum_approximate_optimization",
                    "targets": ["q"],
                    "instance": "ring_of_disagreements_c4",
                    "depth_p": 1,
                    "method": "farhi_standard_qaoa",
                }
            ],
            "observables": [{"ZZII": -0.5, "IZZI": -0.5, "IIZZ": -0.5, "ZIIZ": -0.5, "IIII": 2.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 4
    assert np.isclose(dag_res.expectation_values[0], 3.0, atol=1e-10)

    # 4. High-scale LABS N=64 & 8-SAT n=200 QRE + compilation_mode="resource_only"
    qre_labs = estimate_quantum_approximate_optimization_resources(
        "labs_sidelobe_n64",
        method="labs_quartic_sidelobe_qaoa",
        error_budget=1e-4,
    )
    qre_grover = estimate_quantum_approximate_optimization_resources(
        "labs_sidelobe_n64",
        method="grover_minimum_finding_qaoa",
        grover_iterations=250,
        error_budget=1e-4,
    )
    assert qre_labs.total_logical_qubits == 64
    assert qre_labs.surface_code_distance >= 7
    assert qre_grover.t_gates_total > 100 * qre_labs.t_gates_total

    sub_ro = tqg.build_quantum_approximate_optimization_subroutine(
        "high_girth_3regular_n1000_g16",
        depth_p=7,
        method="high_girth_tree_fixed_angle_qaoa",
        compilation_mode="resource_only",
    )
    assert sub_ro.num_qubits == 1000
    assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "qaoa_cache")
    cfg_c = tqg.TQGConfig(
        algorithm="quantum_approximate_optimization",
        parameters={"instance": "ring_of_disagreements_c4", "depth_p": 1},
        hyperparameters={"method": "farhi_standard_qaoa"},
    )
    sub1 = tqg.compile_subroutine(cfg_c)
    cache.put("qaoa_cached_key", sub1)
    sub2 = cache.get("qaoa_cached_key", cfg_c)
    assert sub2 is not None
    assert sub1.to_language("openqasm2") == sub2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_init, _meta = mgr.compile(cfg_c)
    assert comp_init is not None and comp_init.num_qubits == sub1.num_qubits

    # 6. Pareto benchmark, SVG card, CLI, YAML launch files & demo script
    pts = run_quantum_approximate_optimization_benchmark("ring_of_disagreements_c4")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(sub1)
    assert "<svg" in svg and "quantum_approximate_optimization" in svg

    assert cli_main(["info", "quantum_approximate_optimization"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "farhi_qaoa_ring_maxcut_cirq.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "shaydulin_labs_barker_qaoa_qiskit.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "quantum_approximate_optimization", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "quantum_approximate_optimization_demo.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
