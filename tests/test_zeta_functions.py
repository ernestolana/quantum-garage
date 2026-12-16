"""Comprehensive verification suite for the *Zeta Functions* (`zeta_functions`) subroutine package:
- Quantum Algorithm Zoo metadata, aliases, and primary references [Kedlaya 2006 (#64); van Dam 2004 (#87); van Dam & Seroussi 2002 (#109)]
- Exact Hasse-Weil rationality, Poincaré functional equation, Weil Riemann Hypothesis, Newton-Girard recurrences, and g=0..3 edge cases
- Kedlaya-Fried cyclic resultant theorem & Abelian HSP divisor-class order recovery (`kedlaya_jacobian_hsp`)
- Zero-Toffoli Walsh-Pauli Frobenius interferometry (`frobenius_unitary_interferometer`), purified DQC1 trace (`dqc1_frobenius_trace`), and QPE (`frobenius_eigenphase_qpe`)
- van Dam / van Dam-Seroussi finite-field Gauss & Jacobi sum Fermat evaluator (`fermat_gauss_jacobi_sum`), additive characters (`additive_character_point_count`), Grover-QAE (`point_counting_qae`), and L-polynomial LCU (`zeta_resolvent_lcu`)
- Borwein-accelerated Primon Riemann/Dirichlet critical-line superpositions (`riemann_dirichlet_eta_lcu`) & Ihara-Bass Ramanujan graph walks (`ihara_graph_zeta_walk`)
- Multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`), `.controlled()` / `.inverse()`, symbolic `SymPy` OpenQASM 3.0 + Parameter-Shift gradients, shots + ZNE mitigation, dialects, DAGs, 2048-bit high-scale QRE, cache, Pareto benchmarks, SVG cards, CLI, and example script execution.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import subprocess
import sys
import cirq
import numpy as np
import sympy as sp

import tqg
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients


def test_zoo_catalog_metadata_aliases_and_references() -> None:
    entry = tqg.ZooRegistry.get_entry("zeta_functions")
    assert entry.title == "Zeta Functions"
    assert entry.category == "Approximation and Simulation Algorithms"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
    refs_joined = " ".join(entry.key_references)
    assert "Kedlaya (2006)" in refs_joined and "[64]" in refs_joined
    assert "van Dam (2004)" in refs_joined and "[87]" in refs_joined
    assert "van Dam & Seroussi (2002)" in refs_joined and "[109]" in refs_joined

    for alias in (
        "Zeta Functions",
        "zeta_function",
        "hasse_weil_zeta",
        "curve_zeta_function",
        "kedlaya_zeta",
        "weil_polynomial",
        "fermat_zeta",
        "van_dam_zeta",
        "riemann_zeta",
        "ihara_zeta",
    ):
        assert tqg.ZooRegistry.resolve_slug(alias) == "zeta_functions"

    sub_obj = tqg.load_subroutine("zeta_functions")
    assert isinstance(sub_obj, tqg.ZetaFunctions)
    assert set(sub_obj.available_engines()) == {"cirq", "pennylane", "qiskit", "qrisp"}


def test_exact_hasse_weil_kedlaya_fried_fermat_borwein_and_ihara_theorems() -> None:
    # 1. Genus-0 edge case: smooth projective conic X^2 + Y^2 - Z^2 = 0 over F_5 -> Q(T) = 1, N_r = 5^r + 1
    ana_g0 = tqg.analyze_zeta_function("rational_conic_f5")
    assert ana_g0["genus"] == 0
    assert ana_g0["weil_l_polynomial"] == [1]
    assert ana_g0["point_counts_n_r"][:4] == [6, 26, 126, 626]
    assert ana_g0["satisfies_functional_equation"] is True
    assert ana_g0["satisfies_weil_riemann_hypothesis"] is True

    # 2. Supersingular characteristic-2 Artin-Schreier curve y^2 + y = x^3 over F_2 -> Q(T) = 1 + 2T^2
    ana_ss = tqg.analyze_zeta_function("supersingular_f2_artin_schreier")
    assert ana_ss["weil_l_polynomial"] == [1, 0, 2]
    assert ana_ss["frobenius_trace_s_r"] == 0
    assert ana_ss["satisfies_weil_riemann_hypothesis"] is True

    # 3. Genus-2 Hyperelliptic curve over F_3 & Kedlaya-Fried cyclic resultant reconstruction
    ana_g2 = tqg.analyze_zeta_function("hyperelliptic_g2_f3")
    assert ana_g2["weil_l_polynomial"] == [1, 3, 7, 9, 9]
    assert ana_g2["jacobian_cyclic_resultants"][:4] == [29, 145, 551, 6525]
    assert ana_g2["kedlaya_fried_exact_match"] is True
    assert tqg.reconstruct_weil_from_cyclic_resultants(3, 2, [29, 145]) == [1, 3, 7, 9, 9]

    # 4. Genus-3 Fermat quartics over F_5 (including N_1 = 0 point-less curve!) & van Dam Gauss/Jacobi theorem
    ana_f4 = tqg.analyze_zeta_function("fermat_quartic_f5")
    assert ana_f4["point_counts_n_r"][:2] == [0, 44]
    assert ana_f4["weil_l_polynomial"] == [1, -6, 27, -68, 135, -150, 125]
    assert ana_f4["kedlaya_fried_exact_match"] is True
    fj = ana_f4["fermat_jacobi_analysis"]
    assert fj["weil_l_polynomial"] == [1, -6, 27, -68, 135, -150, 125]
    assert np.allclose(fj["gauss_sum_magnitudes"], math.sqrt(5.0), atol=1e-12)

    # Hurwitz-Serre maximal Klein quartic X^3 Y + Y^3 Z + Z^3 X = 0 over F_2 -> N_3(F_8) = 24!
    ana_klein = tqg.analyze_zeta_function("klein_quartic_f2", extension_r=3)
    assert ana_klein["point_counts_n_r"][:3] == [3, 5, 24]
    assert ana_klein["point_count_target_r"] == 24
    assert ana_klein["kedlaya_fried_exact_match"] is True

    # 5. Ihara-Bass determinant identity & Ramanujan Graph Riemann Hypothesis (K_4, K_{3,3} vs C_4)
    ih_k4 = tqg.evaluate_ihara_zeta_exact(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], u_var=0.2)
    assert ih_k4["satisfies_graph_riemann_hypothesis"] is True
    assert ih_k4["non_backtracking_walk_counts"][:3] == [0, 0, 24]  # 8 triangles * 3 start edges * 2 orientations? Wait: 4*3*2 = 24!
    b_k4 = ih_k4["hashimoto_matrix"]
    det_hash = np.linalg.det(np.eye(b_k4.shape[0]) - 0.2 * b_k4)
    assert np.isclose(det_hash, ih_k4["zeta_inverse_real"], atol=1e-12)

    ih_c4 = tqg.analyze_zeta_function("ihara_cycle_c4")
    assert ih_c4["ihara_analysis"]["non_backtracking_walk_counts"][3] == 8


def test_all_ten_synthesis_methods_numerical_accuracy() -> None:
    # 1. kedlaya_jacobian_hsp on genus-2 hyperelliptic curve (prime Jacobian order 29!) & dyadic Fermat quartic
    res_ked = tqg.estimate_curve_zeta("hyperelliptic_g2_f3", method="kedlaya_jacobian_hsp")
    assert res_ked.diagnostics["estimated_jacobian_order_r"] == 29
    assert res_ked.diagnostics["reconstructed_weil_polynomial"] == [1, 3, 7, 9, 9]
    assert np.isclose(res_ked.diagnostics["estimated_point_count_r"], 7.0)

    res_ked_f4 = tqg.estimate_curve_zeta("fermat_quartic_f5", method="kedlaya_jacobian_hsp")
    assert res_ked_f4.diagnostics["estimated_jacobian_order_r"] == 64
    assert res_ked_f4.diagnostics["estimated_invariant_factors"] == [4, 4, 4]

    # 2. frobenius_unitary_interferometer (including g=0 conic & g=3 Klein quartic over F_8)
    res_frob_g0 = tqg.estimate_curve_zeta("rational_conic_f5", extension_r=2, method="frobenius_unitary_interferometer")
    assert np.isclose(res_frob_g0.diagnostics["estimated_point_count_r"], 26.0, atol=1e-11)

    res_frob_g3 = tqg.estimate_curve_zeta("klein_quartic_f2", extension_r=3, method="frobenius_unitary_interferometer")
    assert np.isclose(res_frob_g3.diagnostics["estimated_point_count_r"], 24.0, atol=1e-11)

    # 3. dqc1_frobenius_trace (purified cohomology bath with zero spectator leakage on g=3, 2g=6 != 2^3!)
    res_dqc1 = tqg.estimate_curve_zeta("twisted_fermat_quartic_f5", extension_r=2, method="dqc1_frobenius_trace")
    assert np.isclose(res_dqc1.diagnostics["estimated_point_count_r"], 20.0, atol=1e-11)

    # 4. frobenius_eigenphase_qpe
    res_qpe = tqg.estimate_curve_zeta(
        "supersingular_f2_artin_schreier",
        method="frobenius_eigenphase_qpe",
        qpe_ancillas=5,
    )
    assert res_qpe.diagnostics["rounded_point_count_r"] == 3
    assert np.isclose(res_qpe.diagnostics["estimated_point_count_r"], 3.0, atol=1e-11)

    # 5. fermat_gauss_jacobi_sum [van Dam #87; van Dam & Seroussi #109]
    res_ferm = tqg.estimate_fermat_zeta("twisted_fermat_quartic_f5", extension_r=1)
    assert np.isclose(res_ferm.diagnostics["estimated_point_count_r"], 4.0, atol=1e-11)

    # 6. additive_character_point_count over F_5
    res_char = tqg.estimate_curve_zeta("elliptic_f5_weierstrass", method="additive_character_point_count")
    assert np.isclose(res_char.diagnostics["estimated_affine_points"], 8.0, atol=1e-10)
    assert np.isclose(res_char.diagnostics["estimated_point_count_r"], 9.0, atol=1e-10)

    # 7. point_counting_qae [Brassard et al. #18]
    res_qae = tqg.estimate_curve_zeta("supersingular_f2_artin_schreier", method="point_counting_qae", qae_ancillas=5)
    assert res_qae.diagnostics["rounded_point_count_r"] == 3

    # 8. zeta_resolvent_lcu at complex T = 0.1 + 0.05j
    res_lcu = tqg.estimate_zeta_function(
        "elliptic_f5_weierstrass",
        zeta_variable_t=0.1 + 0.05j,
        method="zeta_resolvent_lcu",
    )
    assert np.isclose(
        res_lcu.diagnostics["estimated_l_polynomial_real"],
        res_lcu.diagnostics["exact_l_polynomial_real"],
        atol=1e-11,
    )

    # 9. riemann_dirichlet_eta_lcu at Basel s=2 and first critical-line zero s_1 = 1/2 + 14.13472514i
    res_basel = tqg.estimate_riemann_zeta("riemann_basel_s2")
    assert np.isclose(res_basel.diagnostics["estimated_zeta_real"], (math.pi**2) / 6.0, atol=1e-10)

    res_z1 = tqg.estimate_riemann_zeta("riemann_critical_first_zero")
    assert res_z1.diagnostics["estimated_zeta_abs"] < 1e-13

    # 10. ihara_graph_zeta_walk on Ramanujan K_4 at length r = 3 (24 closed prime triangles)
    res_ihara = tqg.estimate_zeta_function(
        "ihara_ramanujan_k4",
        extension_r=3,
        method="ihara_graph_zeta_walk",
    )
    assert res_ihara.diagnostics["satisfies_graph_riemann_hypothesis"] is True
    assert np.isclose(res_ihara.diagnostics["estimated_non_backtracking_walks_r"], 24.0, atol=1e-10)


def test_multi_sdk_parity_cirq_gate_qasm2_and_qir_export() -> None:
    estimates = []
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        tgt = "cirq" if sdk == "cirq" else "qiskit"
        res = tqg.estimate_curve_zeta(
            "hyperelliptic_g2_f3",
            extension_r=2,
            method="frobenius_unitary_interferometer",
            source_language=sdk,
            target_language=tgt,
        )
        estimates.append(res.diagnostics["estimated_point_count_r"])
    assert np.allclose(estimates, 15.0, atol=1e-10)

    # Composable Cirq TQGSubroutineGate & QIR / OpenQASM 2.0 export
    sub_cirq = tqg.build_zeta_function_subroutine(
        "elliptic_f5_weierstrass",
        method="frobenius_unitary_interferometer",
        source_language="cirq",
        target_language="cirq",
    )
    gate = sub_cirq.to_cirq_gate()
    qs = cirq.LineQubit.range(sub_cirq.num_qubits)
    c_wrap = cirq.Circuit(gate.on(*qs))
    sv_wrap = cirq.Simulator().simulate(c_wrap).final_state_vector
    p0 = float(np.sum(np.abs(sv_wrap[: len(sv_wrap) // 2]) ** 2))
    p1 = float(np.sum(np.abs(sv_wrap[len(sv_wrap) // 2 :]) ** 2))
    s1_cirq = sub_cirq.diagnostics["rescaling_factor"] * (p0 - p1)
    assert np.isclose(6.0 - s1_cirq, 9.0, atol=1e-10)

    qasm2 = sub_cirq.to_language("openqasm2")
    qir_ll = sub_cirq.to_language("qir")
    assert "OPENQASM 2.0;" in qasm2
    assert "__quantum__qis__" in qir_ll


def test_controlled_and_inverse_subroutine_algebra() -> None:
    sub = tqg.build_zeta_function_subroutine(
        "elliptic_f5_weierstrass",
        method="frobenius_unitary_interferometer",
        register_mode="full_register",
    )
    u_mat = sub.to_unitary("big")
    u_inv = sub.inverse().to_unitary("big")
    assert np.allclose(u_mat @ u_inv, np.eye(u_mat.shape[0]), atol=1e-11)

    c_sub = sub.controlled(num_ctrl_qubits=1, ctrl_state="1")
    u_ctrl = c_sub.to_unitary("big")
    half = u_ctrl.shape[0] // 2
    assert np.allclose(u_ctrl[:half, :half], np.eye(half), atol=1e-11)
    assert np.allclose(u_ctrl[half:, half:], u_mat, atol=1e-11)


def test_symbolic_openqasm3_and_parameter_shift_gradients() -> None:
    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_zeta_function_subroutine(
        "hyperelliptic_g2_f3",
        evaluation_angle=theta,
        method="frobenius_unitary_interferometer",
        source_language="pennylane",
    )
    assert sub_sym.ir.is_parameterized is True
    qasm3 = sub_sym.to_language("openqasm3")
    assert "OPENQASM 3.0;" in qasm3 and "input" in qasm3 and "theta" in qasm3

    bound = sub_sym.bind_parameters({"theta": 1.0})
    assert bound.ir.is_parameterized is False

    # Exact Parameter-Shift derivative d/d(theta) <Z_probe> = -(1/g) sum_{j=1}^g theta_j sin(theta_j * theta)
    val_pt = 0.65
    grads = compute_observable_gradients(sub_sym, {"theta": val_pt}, {"Z": 1.0}, method="parameter_shift")
    ana = tqg.analyze_zeta_function("hyperelliptic_g2_f3")
    angs = ana["frobenius_eigenangles_rad"]
    exact_grad = -sum(th * math.sin(th * val_pt) for th in angs) / len(angs)
    assert np.isclose(grads["theta"], exact_grad, atol=1e-10)

    # Also test symbolic critical-line height t on 1-qubit Dirichlet/Riemann Primon superposition
    t_sym = sp.Symbol("t", real=True)
    sub_riem_sym = tqg.build_zeta_function_subroutine(
        "riemann_basel_s2",
        truncation_qubits=1,
        evaluation_angle=t_sym,
        method="riemann_dirichlet_eta_lcu",
        source_language="pennylane",
    )
    t_pt = 1.3
    grad_t = compute_observable_gradients(sub_riem_sym, {"t": t_pt}, {"Z": 1.0}, method="parameter_shift")
    w2 = tqg.borwein_dirichlet_eta_weights(2)
    p0, p1 = w2[0] * 1.0, w2[1] * (2.0**-2.0)
    exact_dt = (p1 * math.log(2.0) * math.sin(t_pt * math.log(2.0))) / (p0 + p1)
    assert np.isclose(grad_t["t"], exact_dt, atol=1e-10)


def test_shot_sampling_and_zne_noise_mitigation() -> None:
    shot_res = tqg.estimate_curve_zeta(
        "elliptic_f5_weierstrass",
        method="frobenius_unitary_interferometer",
        mode="shots",
        shots=8192,
    )
    assert shot_res.diagnostics["rounded_point_count_r"] == 9
    assert abs(shot_res.diagnostics["estimated_point_count_r"] - 9.0) < 0.35

    zne_res = tqg.estimate_zeta_function(
        "elliptic_f5_weierstrass",
        method="frobenius_unitary_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    exact_z = zne_res.diagnostics["exact_measured_quadrature"]
    mit_err = abs(zne_res.expectation_values[0] - exact_z)
    unmit_err = abs(zne_res.unmitigated_expectation_values[0] - exact_z)
    assert mit_err < unmit_err


def test_dialect_lowering_dag_workflow_qre_cache_benchmark_and_cli(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram lowering ZetaFunctionDialectOp
    sub_ref = tqg.build_zeta_function_subroutine("elliptic_f5_weierstrass", method="frobenius_unitary_interferometer")
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=sub_ref.num_qubits,
        level=tqg.DialectLevel.ALGORITHMIC,
        ops=[
            tqg.ZetaFunctionDialectOp(
                qubits=tuple(range(sub_ref.num_qubits)),
                curve="elliptic_f5_weierstrass",
                method="frobenius_unitary_interferometer",
            )
        ],
    )
    ir_low = prog.lower_to_logical_ir()
    eq_rep = tqg.verify_circuit_equivalence(ir_low, sub_ref.ir)
    assert eq_rep.equivalent_up_to_global_phase is True and eq_rep.exact_global_phase_match is True

    # 2. Declarative SubroutineDAG execution with workspace recycling
    dag = tqg.SubroutineDAG.from_dict(
        {
            "name": "zeta_dag_pipeline",
            "registers": {"probe": 1},
            "observables": [{"Z": 1.0}],
            "stages": [
                {
                    "type": "zeta_functions",
                    "curve": "elliptic_f5_weierstrass",
                    "method": "frobenius_unitary_interferometer",
                    "targets": "probe",
                }
            ],
        }
    )
    dag_res = dag.run()
    assert np.isclose(dag_res.expectation_values[0], sub_ref.diagnostics["exact_measured_quadrature"], atol=1e-10)

    # 3. High-scale analytical resource_only mode, 2048-bit prime QRE & compilation cache
    sub_ro = tqg.build_zeta_function_subroutine(
        "kedlaya_curve_g50_p65537",
        compilation_mode="resource_only",
    )
    assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"
    assert sub_ro.num_qubits > 500

    qre_2048 = tqg.estimate_zeta_function_resources(
        field_p=(1 << 2048) + 981,
        genus=80,
        method="kedlaya_jacobian_hsp",
    )
    assert qre_2048.total_logical_qubits > 500_000
    assert qre_2048.surface_code_distance >= 19
    assert qre_2048.physical_qubits_est > 100_000_000

    c_cfg = {"algorithm": "zeta_functions", "parameters": {"curve": "elliptic_f5_weierstrass"}}
    s1 = tqg.compile_subroutine(c_cfg, use_cache=True)
    s2 = tqg.compile_subroutine(c_cfg, use_cache=True)
    assert s1.ir.num_qubits == s2.ir.num_qubits

    # 4. Pareto benchmark & SVG resource card
    pts = tqg.run_zeta_functions_benchmark("elliptic_f7_fermat_cubic")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = tqg.render_subroutine_svg_card(sub_ref)
    assert "<svg" in svg and "zeta_functions" in svg

    # 5. CLI (info, launch YAML, bench --json) & Example 13 execution
    repo_root = Path(__file__).resolve().parents[1]
    assert cli_main(["info", "zeta_functions"]) == 0
    assert cli_main(["launch", str(repo_root / "configs" / "frobenius_curve_zeta_cirq.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "zeta_functions", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(repo_root / "examples" / "13_zeta_functions.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Kedlaya Genus-2 Hyperelliptic" in proc.stdout
    assert "Riemann First Zero" in proc.stdout
