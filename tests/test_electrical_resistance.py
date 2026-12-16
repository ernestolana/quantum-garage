r"""Comprehensive verification & validation suite for *Electrical Resistance* (`electrical_resistance`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Oracular Algorithms`), `Exponential` speedup metadata,
   aliases, all cited Zoo references [18, 104, 210, 263, 280, 433], $N = 2^{40} > 10^{12}$-vertex
   analytical hypercube scaling, and Wang's $\Omega(1/\sqrt{\lambda_2})$ bottleneck lower bound.
2. Exact Kirchhoff, Thomson, Dirichlet, Foster, All-Minors Matrix-Tree, Cheeger, Rayleigh Monotonicity,
   Metric Triangle Inequality, Commute-Time, and Kron Schur-Complement Invariance theorems + edge cases
   (parallel edges, `s == t`, and disconnected components).
3. All 10 Quantum Synthesis Strategies:
   - `cayley_hypercube_fourier_circuit` on 3D Resistor Cube $Q_3$ ($7/12, 3/4, 5/6\,\Omega$), $Q_4$ ($2/3\,\Omega$),
     and anisotropic $\mathbb{Z}_2^3$ Cayley networks.
   - `wang_quantum_walk_kernel` [Wang, Zoo #210] with tapered QPE convergence ($m = 3 \to 5$).
   - `ito_jeffery_span_program` [Ito & Jeffery, Zoo #280] certifying both $st$-connectivity and $R_{s,t}(G)$.
   - `hhl_laplacian_pseudoinverse` [Wang, Zoo #210; HHL09, Zoo #104] with clean uncomputed clock ancillas.
   - `qsvt_laplacian_resolvent` [CKS17, Zoo #263; GSLW19, Zoo #433] for $R_{s,t}$, Joule power, signed
     node voltages $V_{u,w}$, and signed negative/zero Wheatstone bridge currents $i_{1 \to 2}$.
   - `electrical_flow_state_tomography` preparing Thomson's minimum-energy flow $|\theta\rangle$.
   - `heat_kernel_integrated_propagator` via Schwinger Gauss–Laguerre Laplace quadrature.
   - `series_parallel_star_mesh_reducer` compressing 6-vertex resistive ladders onto 2 qubits.
   - `dqc1_foster_kirchhoff_trace` certifying $\sum_{e \in E} w_e R_e(G) = n - c_{\mathrm{comp}}(G)$.
   - `effective_resistance_qae` [Brassard et al., Zoo #18] Heisenberg precision scaling.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift gradients
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `ElectricalResistanceDialectOp`,
     `SubroutineDAG`, $N = 2^{20}$-vertex Fault-Tolerant QRE, Disk Cache, YAML CLI (`info`, `launch`, `export`,
     `bench`), and `examples/16_electrical_resistance.py`!
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np

import tqg
from tqg.algorithms.oracular.electrical_resistance import (
    build_ito_jeffery_span_program_operators,
    build_wang_quantum_walk_operators,
    kron_schur_complement_reduction,
)
from tqg.benchmark import render_subroutine_svg_card, run_electrical_resistance_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_electrical_resistance_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "electrical_resistance" in slugs

    for alias in (
        "electrical_resistance",
        "effective_resistance",
        "electrical_network",
        "resistive_network",
        "wang_electrical_resistance",
        "span_program_resistance",
        "kirchhoff_effective_resistance",
        "electrical_flow",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "electrical_resistance"
        assert entry.category == "Oracular Algorithms"
        assert entry.speedup == "Exponential"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("210", "104", "280", "18", "263", "433"):
            assert f"[{cite_num}]" in refs_joined

    # Verify all classical/algebraic duality & spectral theorems on unbalanced Wheatstone bridge (R_03 = 170/71)
    ana_wb = tqg.analyze_electrical_resistance("wheatstone_bridge_unbalanced")
    assert np.isclose(ana_wb["effective_resistance"], 170.0 / 71.0, atol=1e-12)
    assert np.isclose(ana_wb["probe_current"], 2.0 / 71.0, atol=1e-12)
    assert np.isclose(ana_wb["foster_leverage_sum"], 3.0, atol=1e-11)
    assert ana_wb["thomson_principle_verified"] is True
    assert ana_wb["dirichlet_principle_verified"] is True
    assert ana_wb["foster_theorem_verified"] is True
    assert ana_wb["matrix_tree_theorem_verified"] is True
    assert ana_wb["cheeger_inequality_verified"] is True
    assert ana_wb["kron_reduction_verified"] is True
    assert ana_wb["metric_triangle_inequality_verified"] is True

    # Rayleigh monotonicity: decreasing bridge resistor from 5 Ohm -> 1 Ohm cannot increase R_{0,3}
    ana_lower_r = tqg.analyze_electrical_resistance(
        network=None,
        num_vertices=4,
        edges=[(0, 1, 1.0), (0, 2, 2.0), (1, 2, 1.0), (1, 3, 3.0), (2, 3, 4.0)],
        source_vertex=0,
        target_vertex=3,
    )
    assert ana_lower_r["effective_resistance"] < ana_wb["effective_resistance"]

    # Parallel multi-edge fusion & s == t edge case
    ana_parallel = tqg.analyze_electrical_resistance(
        network=None,
        num_vertices=2,
        edges=[(0, 1, 2.0), (0, 1, 3.0), (0, 1, 6.0)],  # 1/2 + 1/3 + 1/6 = 1 S -> R = 1.0 Ohm!
        source_vertex=0,
        target_vertex=1,
    )
    assert np.isclose(ana_parallel["effective_resistance"], 1.0, atol=1e-12)

    ana_same = tqg.analyze_electrical_resistance("wheatstone_bridge_unbalanced", source_vertex=2, target_vertex=2)
    assert ana_same["effective_resistance"] == 0.0

    # High-scale O(q^2) hypercube analyzer at N = 2^40 = 1,099,511,627,776 vertices & Wang bottleneck lower bound
    ana_q40 = tqg.analyze_electrical_resistance("hypercube_q40")
    assert ana_q40["exact_available"] is True and ana_q40["num_vertices"] == (1 << 40)
    assert ana_q40["complexity"]["in_exponential_speedup_expander_regime"] is True

    ana_bb_small = tqg.analyze_electrical_resistance("wang_barbell_40")
    ana_bb_large = tqg.analyze_electrical_resistance("wang_barbell_400")
    assert (
        ana_bb_large["complexity"]["wang_spectral_gap_lower_bound_queries"]
        > 5.0 * ana_bb_small["complexity"]["wang_spectral_gap_lower_bound_queries"]
    )


def test_hypercube_fourier_resistor_cube_and_kron_star_mesh_reducer() -> None:
    # 1. Iconic 3D Unit Resistor Cube Q_3 (7/12, 3/4, 5/6 Ohm) & 4D Hypercube Q_4 (2/3 Ohm)
    for net_name, expected_r in (
        ("resistor_cube_q3_edge", 7.0 / 12.0),
        ("resistor_cube_q3_face", 3.0 / 4.0),
        ("resistor_cube_q3_body", 5.0 / 6.0),
        ("hypercube_q4_antipodal", 2.0 / 3.0),
    ):
        res = tqg.estimate_effective_resistance(net_name, method="cayley_hypercube_fourier_circuit")
        assert np.isclose(res.diagnostics["estimated_effective_resistance"], expected_r, atol=1e-10)

    # Anisotropic Z_2^3 Cayley resistor cube with generator resistances (1, 2, 4) Ohm
    res_aniso = tqg.estimate_effective_resistance("cayley_z2_anisotropic_3d", method="cayley_hypercube_fourier_circuit")
    assert np.isclose(
        res_aniso.diagnostics["estimated_effective_resistance"],
        res_aniso.diagnostics["exact_effective_resistance"],
        atol=1e-10,
    )

    # 2. Kron Schur-Complement 2-Qubit Star-Mesh Reducer on 6-vertex resistive ladder (compresses to 2 qubits, 0 Toffolis!)
    res_ladder = tqg.estimate_effective_resistance("ladder_network_6", method="series_parallel_star_mesh_reducer")
    assert res_ladder.resources["num_qubits"] == 2
    assert res_ladder.resources["gate_counts"].get("ccx", 0) == 0
    assert np.isclose(
        res_ladder.diagnostics["estimated_effective_resistance"],
        res_ladder.diagnostics["exact_effective_resistance"],
        atol=1e-10,
    )


def test_wang_quantum_walk_ito_jeffery_span_program_and_qae() -> None:
    # 1. Direct operator verification of Wang [Zoo #210] walk & Ito-Jeffery [Zoo #280] span program
    qw_ops = build_wang_quantum_walk_operators(
        4,
        [(0, 1, 1.0), (0, 2, 2.0), (1, 2, 5.0), (1, 3, 3.0), (2, 3, 4.0)],
        np.array([1.0, 0.0, 0.0, -1.0]),
        walk_reg_lambda=0.5,
    )
    assert np.allclose(qw_ops["walk_unitary"].T @ qw_ops["walk_unitary"], np.eye(1 << qw_ops["num_walk_qubits"]), atol=1e-12)

    sp_ops = build_ito_jeffery_span_program_operators(
        4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], 0, 3, beta=1.2
    )
    assert sp_ops["is_diagonal_adjacency_oracle"] is True

    # 2. Wang Quantum Walk QPE convergence: 5 QPE bits strictly beats 3 QPE bits on Wheatstone bridge
    r_w3 = tqg.estimate_effective_resistance(
        "wheatstone_bridge_unbalanced", method="wang_quantum_walk_kernel", walk_qpe_bits=3, walk_reg_lambda=1.0
    )
    r_w5 = tqg.estimate_effective_resistance(
        "wheatstone_bridge_unbalanced", method="wang_quantum_walk_kernel", walk_qpe_bits=5, walk_reg_lambda=1.0
    )
    ex_wb = 170.0 / 71.0
    assert abs(r_w5.diagnostics["estimated_effective_resistance"] - ex_wb) < abs(
        r_w3.diagnostics["estimated_effective_resistance"] - ex_wb
    )
    assert abs(r_w5.diagnostics["estimated_effective_resistance"] - ex_wb) < 2e-3

    # 3. Ito & Jeffery [Zoo #280] Weighted Adjacency Span Program: connected recovery + disconnected certification
    r_ij_conn = tqg.estimate_effective_resistance(
        "series_parallel_diamond_4", method="ito_jeffery_span_program", span_qpe_bits=5, span_program_beta=1.4
    )
    assert r_ij_conn.diagnostics["estimated_st_connected"] is True
    assert abs(r_ij_conn.diagnostics["estimated_effective_resistance"] - 2.0) < 5e-3

    r_ij_disc = tqg.estimate_electrical_resistance(
        "disconnected_two_components_4", method="ito_jeffery_span_program", span_qpe_bits=4
    )
    assert r_ij_disc.diagnostics["estimated_st_connected"] is False
    assert r_ij_disc.diagnostics["estimated_effective_resistance"] is None
    assert r_ij_disc.diagnostics["estimated_value_real"] == 0.0

    # 4. Coherent Grover-QAE [Zoo #18]: 6 ancillas beats 2 ancillas
    r_qae2 = tqg.estimate_effective_resistance("series_parallel_diamond_4", method="effective_resistance_qae", qae_ancillas=2)
    r_qae6 = tqg.estimate_effective_resistance("series_parallel_diamond_4", method="effective_resistance_qae", qae_ancillas=6)
    assert abs(r_qae6.diagnostics["estimated_effective_resistance"] - 2.0) <= abs(
        r_qae2.diagnostics["estimated_effective_resistance"] - 2.0
    )
    assert abs(r_qae6.diagnostics["estimated_effective_resistance"] - 2.0) < 0.08


def test_hhl_qsvt_voltages_currents_thomson_flow_heat_kernel_and_foster_dqc1() -> None:
    # 1. Wang-HHL [Zoo #210, #104] with clean uncomputed clock ancillas on K_4 (uniform spectrum -> exact bin match!)
    r_hhl = tqg.estimate_effective_resistance("complete_k4_unit", method="hhl_laplacian_pseudoinverse", hhl_clock_qubits=4)
    assert abs(r_hhl.diagnostics["estimated_effective_resistance"] - 0.5) < 0.05
    assert r_hhl.diagnostics.get("clean_ancilla_zero_probability", 1.0) > 0.95

    # 2. Chebyshev-QSVT [Zoo #263, #433]: R_{0,3}, signed node voltage V_{1,2}, negative & zero bridge currents!
    r_qsvt = tqg.estimate_effective_resistance("wheatstone_bridge_unbalanced", method="qsvt_laplacian_resolvent")
    assert np.isclose(r_qsvt.diagnostics["estimated_effective_resistance"], 170.0 / 71.0, atol=1e-4)

    r_volt = tqg.estimate_node_voltage(
        "wheatstone_bridge_unbalanced", probe_vertices=(2, 1), method="qsvt_laplacian_resolvent"
    )
    assert np.isclose(r_volt.diagnostics["estimated_probe_voltage"], -10.0 / 71.0, atol=1e-4)

    r_curr_pos = tqg.estimate_edge_current(
        "wheatstone_bridge_unbalanced", probe_edge=(1, 2), method="qsvt_laplacian_resolvent"
    )
    assert np.isclose(r_curr_pos.diagnostics["estimated_probe_current"], 2.0 / 71.0, atol=1e-4)

    r_curr_neg = tqg.estimate_edge_current(
        "wheatstone_bridge_unbalanced", probe_edge=(2, 1), method="qsvt_laplacian_resolvent"
    )
    assert np.isclose(r_curr_neg.diagnostics["estimated_probe_current"], -2.0 / 71.0, atol=1e-4)

    r_curr_bal = tqg.estimate_edge_current(
        "wheatstone_bridge_balanced", probe_edge=(1, 2), method="qsvt_laplacian_resolvent"
    )
    assert abs(r_curr_bal.diagnostics["estimated_probe_current"]) < 1e-10

    # 3. Thomson Minimum-Energy Electrical Flow State Tomography |theta>
    r_flow = tqg.estimate_electrical_resistance(
        "wheatstone_bridge_unbalanced",
        problem_type="dissipated_power",
        method="electrical_flow_state_tomography",
    )
    assert np.isclose(r_flow.diagnostics["estimated_dissipated_power"], 170.0 / 71.0, atol=1e-10)
    shares = r_flow.diagnostics["estimated_edge_power_shares"]
    assert len(shares) == 5 and np.isclose(sum(shares), 1.0, atol=1e-10)

    # 4. Schwinger Heat-Kernel Integrated Propagator (Gauss-Laguerre Laplace quadrature)
    r_hk = tqg.estimate_effective_resistance(
        "wheatstone_bridge_unbalanced", method="heat_kernel_integrated_propagator", heat_kernel_quadrature_nodes=14
    )
    assert np.isclose(r_hk.diagnostics["estimated_effective_resistance"], 170.0 / 71.0, atol=1e-5)

    # 5. DQC1 One-Clean-Qubit Foster Leverage Trace: sum_e w_e R_e == n - c_comp(G)!
    r_foster_conn = tqg.estimate_electrical_resistance(
        "wheatstone_bridge_unbalanced",
        problem_type="foster_leverage_trace",
        method="dqc1_foster_kirchhoff_trace",
    )
    assert np.isclose(r_foster_conn.diagnostics["estimated_foster_leverage_sum"], 3.0, atol=1e-10)

    r_foster_disc = tqg.estimate_electrical_resistance(
        "disconnected_two_components_4",
        problem_type="foster_leverage_trace",
        method="dqc1_foster_kirchhoff_trace",
    )
    assert np.isclose(r_foster_disc.diagnostics["estimated_foster_leverage_sum"], 2.0, atol=1e-10)  # 4 vertices - 2 components = 2!


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp engines + TQGSubroutineGate + .controlled()/.inverse()
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_effective_resistance(
            "series_parallel_diamond_4",
            method="series_parallel_star_mesh_reducer",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert np.isclose(r_sdk.diagnostics["estimated_effective_resistance"], 2.0, atol=1e-10)

    sub_cirq = tqg.build_electrical_resistance_subroutine(
        "series_parallel_diamond_4", method="series_parallel_star_mesh_reducer", source_language="cirq"
    )
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic evaluation_angle="theta" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + Parameter-Shift!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_electrical_resistance_subroutine(
            "resistor_cube_q3_body",
            evaluation_angle="theta",
            method="cayley_hypercube_fourier_circuit",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"theta": 0.4})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"theta": 0.4}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"theta": 0.4}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    # 3. Finite-shot sampling & Noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_effective_resistance(
        "resistor_cube_q3_body",
        method="cayley_hypercube_fourier_circuit",
        mode="shots",
        shots=8192,
    )
    assert abs(r_shots.diagnostics["estimated_effective_resistance"] - 5.0 / 6.0) < 0.06

    r_zne = tqg.estimate_effective_resistance(
        "series_parallel_diamond_4",
        method="series_parallel_star_mesh_reducer",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    exact_z = 2.0 / float(r_zne.diagnostics["rescaling_factor"])
    assert r_zne.unmitigated_expectation_values is not None
    assert abs(r_zne.expectation_values[0] - exact_z) <= abs(
        r_zne.unmitigated_expectation_values[0] - exact_z
    ) + 1e-6

    # 4. Multi-Level Dialect IR, SubroutineDAG, N=2^20 QRE, Disk Cache, Pareto Benchmark & SVG Card
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=2,
        name="er_dialect_test",
        ops=[
            tqg.ElectricalResistanceDialectOp(
                qubits=(0, 1),
                network="series_parallel_diamond_4",
                method="series_parallel_star_mesh_reducer",
            )
        ],
    )
    gate_ir = prog.lower_to_logical_ir()
    assert gate_ir.num_qubits == 2 and len(gate_ir.instructions) > 0

    dag = SubroutineDAG.from_dict(
        {
            "name": "electrical_resistance_pipeline",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "electrical_resistance",
                    "targets": "probe",
                    "network": "series_parallel_diamond_4",
                    "method": "series_parallel_star_mesh_reducer",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and np.isclose(dag_res.expectation_values[0], 2.0 / 9.0, atol=1e-9)

    qre_m1 = estimate_electrical_resistance_resources("hypercube_q20", method="wang_quantum_walk_kernel")
    assert qre_m1.total_logical_qubits > 40
    assert qre_m1.physical_qubits_est > qre_m1.total_logical_qubits
    assert qre_m1.surface_code_distance >= 7

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="electrical_resistance",
            parameters={"network": "hypercube_q20"},
            hyperparameters={"method": "cayley_hypercube_fourier_circuit"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits >= 24

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "er_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="electrical_resistance",
        parameters={"network": "resistor_cube_q3_body"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits == 4

    pts = run_electrical_resistance_benchmark("resistor_cube_q3_body")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(s1)
    assert "<svg" in svg

    # 5. CLI (`info`, `launch`, `export --format qir`, `bench`) & Example 16 end-to-end execution
    assert cli_main(["info", "electrical_resistance"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "resistor_cube_fourier_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "series_parallel_kron_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "series_parallel_kron_cirq.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "electrical_resistance"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "16_electrical_resistance.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Body diagonal (5/6)" in proc.stdout
