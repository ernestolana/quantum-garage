r"""End-to-end verification suite for *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`).

Covers:
1. Quantum Algorithm Zoo catalog registration, `Superpolynomial` speedup metadata, aliases,
   and all 13 cited Zoo references `[453, 534, 547, 545, 546, 454, 455, 78, 5, 548, 549, 550, 551]`.
2. Exact Krawtchouk/Jacobi tridiagonal theorems, Wigner semicircle law, Reed–Solomon dual
   distance, Chailloux–Tillich soft-decoding Johnson radius, Gu–Jordan Hermitian AG savings,
   Parekh MaxCut cycle-space girth, Tanner Belief Propagation, and validation edge cases.
3. All 10 quantum synthesis strategies across Max-XORSAT, $\mathbb{F}_5$/$\mathbb{F}_3$ OPI,
   soft decoding, LDPC BP, Hermitian AG HOPI, MaxCut, Hamiltonian DQI Pauli Gibbs,
   Yamakawa–Zhandry full-rank DQI, Grover-QAE, and 2Q Jacobi interferometers.
4. Multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`), `verify_circuit_equivalence`,
   `cirq.Simulator(dtype=np.complex128)`, `.controlled()` / `.inverse()`, symbolic `SymPy`
   OpenQASM 3.0 export, and `value_and_grad` (`adjoint` vs. `parameter_shift`).
5. Shots + ZNE mitigation, `MultiLevelDialectProgram` (`lower_to_logical_ir` +
   `lower_to_pulse_schedule`), `SubroutineDAG`, cryptographic-scale QRE, `SubroutineCache`,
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
    run_decoded_quantum_interferometry_benchmark,
)
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import DecodedQuantumInterferometryDialectOp, MultiLevelDialectProgram
from tqg.resource_estimation import estimate_decoded_quantum_interferometry_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_and_high_scale_analyzer() -> None:
    entry = tqg.ZooRegistry.get_entry("optimization_by_decoded_quantum_interferometry")
    assert entry.title == "Optimization by Decoded Quantum Interferometry"
    assert entry.category == "Optimization, Numerics, and Machine Learning"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}

    for alias in (
        "decoded_quantum_interferometry",
        "dqi",
        "optimal_polynomial_intersection",
        "opi",
        "max_linsat",
        "max_xorsat",
        "chailloux_tillich_soft_dqi",
        "hermitian_hopi",
        "algebraic_geometry_dqi",
        "parekh_maxcut_dqi",
        "hamiltonian_dqi",
        "hdqi",
        "quantum_decoding_problem",
    ):
        assert tqg.ZooRegistry.resolve_slug(alias) == "optimization_by_decoded_quantum_interferometry"

    refs_joined = " ".join(entry.key_references)
    for cite_tag in (
        "[453]",
        "2408.08292",
        "[534]",
        "2411.12553",
        "[547]",
        "2510.06603",
        "[545]",
        "2509.19966",
        "[546]",
        "2510.07913",
        "[454]",
        "[455]",
        "[78]",
        "[5]",
        "[548]",
        "[549]",
        "[550]",
        "[551]",
    ):
        assert cite_tag in refs_joined, f"Missing cited Zoo reference {cite_tag}"

    # 1. Exact Jacobi Theorem 4.1 when 2*ell + 1 < d(C^perp): m=6, n=5, d^perp=6, ell=2 => P(opt)=1.0!
    ana_6x5 = tqg.analyze_decoded_quantum_interferometry("max_xorsat_parity_6x5")
    assert ana_6x5["dual_distance"] == 6
    assert ana_6x5["strict_jacobi_theorem_regime"] is True
    assert ana_6x5["jacobi_theorem_verified"] is True
    assert np.isclose(ana_6x5["dqi_expected_satisfied_fraction"], 5.0 / 6.0, atol=1e-12)
    assert np.isclose(ana_6x5["optimal_solution_probability"], 1.0, atol=1e-12)

    # 2. Exact F_5 Reed-Solomon OPI (m=4, n=3, r=2, d^perp=4, ell=1): 2*ell+1 = 3 < 4
    ana_f5 = tqg.analyze_decoded_quantum_interferometry("reed_solomon_opi_f5_4x3")
    assert ana_f5["dual_distance"] == 4
    assert ana_f5["jacobi_theorem_verified"] is True
    assert ana_f5["dqi_expected_satisfied_fraction"] > ana_f5["uniform_expected_fraction"]
    assert ana_f5["optimal_probability_amplification"] > 4.0

    # 3. Krawtchouk polynomial & semicircle exact radical 1/2 + sqrt(19)/20 at m=20000, ell=1000, p=2, r=1
    assert tqg.evaluate_krawtchouk_polynomial(0, 3, 5) == 1.0
    assert np.isclose(tqg.evaluate_krawtchouk_polynomial(1, 4, 6, field_p=2, subset_size_r=1), 2.0)
    semi_opi = tqg.evaluate_dqi_semicircle_law(65536, 3277, field_p=65537, subset_size_r=32768, num_variables_n=6554)
    assert np.isclose(semi_opi["asymptotic_semicircle_fraction"], 0.5 + math.sqrt(19.0) / 20.0, atol=2e-4)
    assert semi_opi["chailloux_tillich_soft_radius_ell"] > 3277
    assert semi_opi["chailloux_tillich_soft_semicircle_fraction"] > semi_opi["asymptotic_semicircle_fraction"]

    # 4. High-scale analytical benchmarks: F_65537 OPI, m=10,000 LDPC, and F_256 Hermitian AG-HOPI
    ana_64k = tqg.analyze_decoded_quantum_interferometry("opi_reed_solomon_f65537_m65536")
    assert ana_64k["complexity"]["in_superpolynomial_speedup_regime"] is True
    assert ana_64k["complexity"]["log2_superpolynomial_advantage"] > 20.0

    ana_ldpc = tqg.analyze_decoded_quantum_interferometry("ldpc_max_xorsat_m10000")
    assert ana_ldpc["semicircle_law"]["asymptotic_semicircle_fraction"] > 0.75

    ana_ag = tqg.analyze_decoded_quantum_interferometry("hermitian_ag_hopi_f256_m4096")
    assert ana_ag["hermitian_ag_diagnostics"]["curve_genus_g"] == 120
    assert ana_ag["hermitian_ag_diagnostics"]["bits_per_symbol_ag"] == 8
    assert ana_ag["hermitian_ag_diagnostics"]["bits_per_symbol_reed_solomon"] >= 12
    assert ana_ag["complexity"]["ag_qubit_saving_ratio_vs_rs"] < 0.70

    # 5. Edge-case validation errors
    with pytest.raises(ValueError, match="prime"):
        tqg.analyze_decoded_quantum_interferometry(None, constraint_matrix=[[1, 0], [0, 1]], field_p=4)
    with pytest.raises(ValueError, match="distinct"):
        tqg.analyze_decoded_quantum_interferometry(
            None,
            problem_type="optimal_polynomial_intersection",
            evaluation_points=[1, 1, 2],
            field_p=5,
            num_variables_n=2,
        )
    with pytest.raises(ValueError, match="Self-loop"):
        tqg.analyze_decoded_quantum_interferometry(None, graph_edges=[(0, 0), (0, 1)])
    with pytest.raises(ValueError, match="Unknown DQI preset"):
        tqg.analyze_decoded_quantum_interferometry("nonexistent_dqi_preset")


def test_all_ten_quantum_synthesis_strategies() -> None:
    # 1. dqi_max_xorsat_qft (Jordan et al. [453]): m=4, n=3, d^perp=4, ell=1 => E[s/m] = 0.75, P(opt) = 1.0
    r1 = tqg.solve_dqi_max_xorsat("max_xorsat_parity_4x3")
    assert np.isclose(r1.diagnostics["estimated_satisfied_fraction"], 0.75, atol=1e-10)
    assert np.isclose(r1.diagnostics["sampled_optimal_probability"], 1.0, atol=1e-10)
    assert r1.fidelity_vs_exact is not None and r1.fidelity_vs_exact > 1.0 - 1e-10

    # Boundary 2*ell + 1 == d^perp on max_xorsat_simplex_3x2 with exact_instance weights => P(opt) = 1.0!
    r1_ex = tqg.solve_dqi_max_xorsat("max_xorsat_simplex_3x2", weight_strategy="exact_instance")
    assert np.isclose(r1_ex.diagnostics["estimated_satisfied_fraction"], 2.0 / 3.0, atol=1e-10)
    assert np.isclose(r1_ex.diagnostics["sampled_optimal_probability"], 1.0, atol=1e-10)

    # 2. dqi_reed_solomon_opi (Jordan et al. [453]): F_5 Reed-Solomon OPI
    r2 = tqg.estimate_dqi_polynomial_intersection("reed_solomon_opi_f5_4x3")
    jac_f5 = tqg.evaluate_dqi_semicircle_law(4, 1, field_p=5, subset_size_r=2, num_variables_n=3)
    assert np.isclose(
        r2.diagnostics["estimated_satisfied_fraction"],
        jac_f5["finite_jacobi_satisfaction_fraction"],
        atol=1e-10,
    )
    assert r2.fidelity_vs_exact is not None and r2.fidelity_vs_exact > 1.0 - 1e-10

    # 3. chailloux_tillich_soft_decoder_dqi (Chailloux & Tillich [534]): F_3 OPI soft KV vs BW
    r3_bw = tqg.estimate_dqi_polynomial_intersection("reed_solomon_opi_f3_3x2")
    r3_soft = tqg.estimate_dqi_soft_decoded_opi("reed_solomon_opi_f3_3x2")
    assert r3_soft.diagnostics["estimated_satisfied_fraction"] > r3_bw.diagnostics["estimated_satisfied_fraction"] + 1e-3
    assert np.isclose(
        r3_soft.diagnostics["estimated_satisfied_fraction"],
        r3_soft.diagnostics["exact_expected_satisfied_fraction"],
        atol=1e-10,
    )
    assert r3_soft.fidelity_vs_exact is not None and r3_soft.fidelity_vs_exact > 1.0 - 1e-10

    # 4. dqi_ldpc_belief_propagation (Jordan et al. [453]): Tanner-graph Belief Propagation
    r4 = tqg.estimate_dqi_ldpc_belief_propagation("ldpc_sparse_xorsat_6x4")
    assert r4.diagnostics["estimated_satisfied_fraction"] > r4.diagnostics["uniform_expected_fraction"] + 0.10
    assert r4.diagnostics["best_sampled_satisfied_constraints"] == r4.diagnostics["max_satisfiable_constraints"]
    assert r4.fidelity_vs_exact is not None and r4.fidelity_vs_exact > 1.0 - 1e-10

    # 5. gu_jordan_algebraic_geometry_dqi (Gu & Jordan [547]): Hermitian H_2(F_4) HOPI
    r5 = tqg.estimate_dqi_hermitian_ag_hopi("hermitian_ag_hopi_h2_5x4", weight_strategy="exact_instance")
    assert np.isclose(r5.diagnostics["estimated_satisfied_fraction"], 0.80, atol=1e-9)
    assert np.isclose(r5.diagnostics["sampled_optimal_probability"], 1.0, atol=1e-9)

    # 6. parekh_maxcut_cycle_dqi (Parekh [545]): Odd-cycle C_5 MaxCut (max cut = 4/5 = 0.80)
    r6 = tqg.estimate_dqi_maxcut_cycle("parekh_maxcut_cycle_c5", weight_strategy="exact_instance")
    assert np.isclose(r6.diagnostics["estimated_satisfied_fraction"], 0.80, atol=1e-9)
    assert r6.diagnostics["parekh_maxcut_diagnostics"]["graph_girth"] == 5
    assert r6.diagnostics["parekh_maxcut_diagnostics"]["parekh_classical_fpt_polytime_solvable"] is True

    # 7. hamiltonian_dqi_pauli_gibbs (Schmidhuber et al. [546]): 3-qubit non-commuting TFIM Gibbs
    r7 = tqg.estimate_hamiltonian_dqi_gibbs("hamiltonian_dqi_tfim_3")
    assert r7.diagnostics["estimated_hdqi_energy"] > 1.5
    assert r7.diagnostics["uhlmann_fidelity_vs_thermal_gibbs"] > 0.90
    assert r7.fidelity_vs_exact is not None and r7.fidelity_vs_exact > 1.0 - 1e-10

    # 8. yamakawa_zhandry_full_rank_dqi (Yamakawa & Zhandry [455]): full-satisfaction planted secret
    r8 = tqg.estimate_decoded_quantum_interferometry(
        "yamakawa_zhandry_xorsat_4x2",
        method="yamakawa_zhandry_full_rank_dqi",
    )
    assert np.isclose(r8.diagnostics["estimated_satisfied_fraction"], 1.0, atol=1e-9)
    assert r8.diagnostics["best_sampled_solution"] == [1, 1]

    # 9. coherent_qae_dqi_satisfaction (Brassard et al. [18] Grover-QAE)
    r9 = tqg.estimate_decoded_quantum_interferometry(
        "max_xorsat_parity_4x3",
        method="coherent_qae_dqi_satisfaction",
        qae_precision_bits=4,
    )
    assert abs(r9.diagnostics["estimated_satisfied_fraction"] - 0.75) < 0.08

    # 10. semiclassical_dqi_jacobi_interferometer (2Q zero-Toffoli)
    r10 = tqg.estimate_decoded_quantum_interferometry(
        "reed_solomon_opi_f5_4x3",
        method="semiclassical_dqi_jacobi_interferometer",
    )
    assert np.isclose(
        r10.diagnostics["estimated_satisfied_fraction"],
        jac_f5["finite_jacobi_satisfaction_fraction"],
        atol=1e-11,
    )


def test_multi_sdk_parity_circuit_equivalence_controls_inverse_and_autograd() -> None:
    # Full 7-qubit elementary gate-level binary DQI circuit equivalence across all 4 SDKs!
    subs = {
        sdk: tqg.build_decoded_quantum_interferometry_subroutine(
            "max_xorsat_parity_4x3",
            weight_angle=1.1,
            method="dqi_max_xorsat_qft",
            source_language=sdk,
            optimization_level=0,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    vals = {}
    for sdk, sub in subs.items():
        if sdk != "qiskit":
            eq = tqg.verify_circuit_equivalence(subs["qiskit"].ir, sub.ir, atol=1e-10)
            assert eq.equivalent_up_to_global_phase is True, f"Equivalence failed for {sdk}: {eq}"
            assert eq.max_discrepancy < 1e-10
        r_sdk = tqg.estimate_decoded_quantum_interferometry(
            "max_xorsat_parity_4x3",
            weight_angle=1.1,
            method="dqi_max_xorsat_qft",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        vals[sdk] = r_sdk.diagnostics["estimated_satisfied_fraction"]

    exact_theta_sat = 0.5 + 0.25 * math.sin(1.1)
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        assert abs(vals[sdk] - exact_theta_sat) < 1e-11

    # Direct Cirq TQGSubroutineGate & cirq.Simulator(dtype=np.complex128) verification
    sub_cirq = subs["cirq"]
    qs = cirq.LineQubit.range(sub_cirq.num_qubits)
    gate_cirq = tqg.TQGSubroutineGate(sub_cirq)
    sv_c = cirq.Simulator(dtype=np.complex128).simulate(cirq.Circuit(gate_cirq.on(*qs)), qubit_order=qs).final_state_vector
    # Verify error register (last 4 qubits) has 0.00e+00 uncomputation leakage!
    sv_reshaped = sv_c.reshape(8, 16)
    err_leakage = 1.0 - float(np.sum(np.abs(sv_reshaped[:, 0]) ** 2))
    assert err_leakage < 1e-13

    # .inverse() and .controlled() unitarity
    inv_sub = sub_cirq.inverse()
    c_id = cirq.Circuit()
    sub_cirq.compose_into(c_id, qubits=qs)
    inv_sub.compose_into(c_id, qubits=qs)
    sv_id = cirq.Simulator(dtype=np.complex128).simulate(c_id, qubit_order=qs).final_state_vector
    assert abs(abs(sv_id[0]) - 1.0) < 1e-12

    sub_2q = tqg.build_decoded_quantum_interferometry_subroutine(
        "max_xorsat_parity_4x3",
        method="semiclassical_dqi_jacobi_interferometer",
        source_language="cirq",
    )
    ctrl_sub = sub_2q.controlled(num_ctrl_qubits=1, ctrl_state="1")
    qs_ctrl = cirq.LineQubit.range(ctrl_sub.num_qubits)
    c_off = cirq.Circuit()
    ctrl_sub.compose_into(c_off, qubits=qs_ctrl)
    sv_off = cirq.Simulator(dtype=np.complex128).simulate(c_off, qubit_order=qs_ctrl).final_state_vector
    assert abs(abs(sv_off[0]) - 1.0) < 1e-12

    # Symbolic SymPy OpenQASM 3.0 export + .bind_parameters() + Adjoint vs Parameter-Shift Autograd
    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_decoded_quantum_interferometry_subroutine(
        "max_xorsat_parity_4x3",
        weight_angle=theta,
        register_mode="full_register",
        method="dqi_max_xorsat_qft",
        source_language="pennylane",
    )
    qasm3 = sub_sym.to_language("openqasm3")
    assert "OPENQASM 3" in qasm3 and "theta" in qasm3

    bound_pi2 = sub_sym.bind_parameters({"theta": 0.5 * math.pi})
    assert not bound_pi2.ir.is_parameterized

    obs_sat = {"ZZZIIII": -0.125, "ZIIIIII": 0.125, "IZIIIII": 0.125, "IIZIIII": 0.125, "IIIIIII": 0.5}
    val_adj, grad_adj = tqg.value_and_grad(sub_sym, obs_sat, {"theta": 0.6}, method="adjoint")
    val_ps, grad_ps = tqg.value_and_grad(sub_sym, obs_sat, {"theta": 0.6}, method="parameter_shift")
    assert abs(val_adj - (0.5 + 0.25 * math.sin(0.6))) < 1e-11
    assert abs(val_adj - val_ps) < 1e-11
    assert abs(float(grad_adj[0]) - float(grad_ps[0])) < 1e-11
    assert abs(float(grad_adj[0]) - 0.25 * math.cos(0.6)) < 1e-11


def test_shots_zne_mitigation_dialects_dag_qre_cache_telemetry_and_cli(tmp_path: Path) -> None:
    # 1. Finite-shot sampling & ZNE error mitigation
    res_shots = tqg.solve_dqi_max_xorsat(
        "max_xorsat_parity_4x3",
        mode="shots",
        shots=4096,
    )
    assert abs(res_shots.diagnostics["estimated_satisfied_fraction"] - 0.75) < 0.05
    assert res_shots.diagnostics["best_sampled_satisfied_constraints"] == 3

    res_unmit = tqg.estimate_decoded_quantum_interferometry(
        "max_xorsat_parity_4x3",
        method="semiclassical_dqi_jacobi_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.04,
        zne_enabled=False,
    )
    res_zne = tqg.estimate_decoded_quantum_interferometry(
        "max_xorsat_parity_4x3",
        method="semiclassical_dqi_jacobi_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.04,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(res_zne.diagnostics["estimated_satisfied_fraction"] - 0.75) < abs(
        res_unmit.diagnostics["estimated_satisfied_fraction"] - 0.75
    )

    # 2. MultiLevelDialectProgram -> Logical IR -> PulseSchedule (OpenQASM 3 defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            DecodedQuantumInterferometryDialectOp(
                qubits=(0, 1),
                instance="max_xorsat_parity_4x3",
                method="semiclassical_dqi_jacobi_interferometer",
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
            "name": "dqi_max_xorsat_dag",
            "registers": {"sol": 3},
            "stages": [
                {
                    "type": "decoded_quantum_interferometry",
                    "targets": ["sol"],
                    "instance": "max_xorsat_parity_4x3",
                    "method": "dqi_max_xorsat_qft",
                }
            ],
            "observables": [{"ZII": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 7
    assert len(dag_res.expectation_values) == 1

    # 4. High-scale F_65537 OPI & F_256 Hermitian AG QRE + compilation_mode="resource_only"
    qre_rs = estimate_decoded_quantum_interferometry_resources(
        "opi_reed_solomon_f65537_m65536",
        method="dqi_reed_solomon_opi",
        error_budget=1e-4,
    )
    qre_soft = estimate_decoded_quantum_interferometry_resources(
        "opi_reed_solomon_f65537_m65536",
        method="chailloux_tillich_soft_decoder_dqi",
        error_budget=1e-4,
    )
    assert qre_rs.total_logical_qubits > 1_000_000
    assert qre_rs.surface_code_distance >= 7
    assert qre_soft.toffoli_gates > qre_rs.toffoli_gates

    sub_ro = tqg.build_decoded_quantum_interferometry_subroutine(
        "ldpc_max_xorsat_m10000",
        method="dqi_ldpc_belief_propagation",
        compilation_mode="resource_only",
    )
    assert sub_ro.num_qubits > 17_000
    assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "dqi_cache")
    cfg_c = tqg.TQGConfig(
        algorithm="optimization_by_decoded_quantum_interferometry",
        parameters={"instance": "max_xorsat_parity_4x3"},
        hyperparameters={"method": "dqi_max_xorsat_qft"},
    )
    sub1 = tqg.compile_subroutine(cfg_c)
    cache.put("dqi_cached_key", sub1)
    sub2 = cache.get("dqi_cached_key", cfg_c)
    assert sub2 is not None
    assert sub1.to_language("openqasm2") == sub2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_init, _meta = mgr.compile(cfg_c)
    assert comp_init is not None and comp_init.num_qubits == sub1.num_qubits

    # 6. Pareto benchmark, SVG card, CLI, YAML launch files & demo script
    pts = run_decoded_quantum_interferometry_benchmark("max_xorsat_parity_4x3")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(sub1)
    assert "<svg" in svg and "optimization_by_decoded_quantum_interferometry" in svg

    assert cli_main(["info", "decoded_quantum_interferometry"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "jsw_dqi_max_xorsat_cirq.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "jsw_reed_solomon_opi_f5_qiskit.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "decoded_quantum_interferometry", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "decoded_quantum_interferometry_demo.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
