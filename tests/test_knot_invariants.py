r"""Comprehensive verification & validation suite for *Knot Invariants* (`knot_invariants`).

Covers:
1. Quantum Algorithm Zoo catalog registration, speedup metadata, aliases, and all 10 refs
   [2, 3, 4, 41, 42, 83, 93, 174, 510, 511].
2. Topological Reidemeister I/II/III invariance, mirror chirality, amphichirality, Burau
   Alexander baseline, and 2,000-strand analytical fusion-dimension scaling (`analyze_knot_invariants`).
3. BQP-complete Plat-Closure & DQC1-complete Trace-Closure Jones polynomials across roots of unity:
   - `ajl_control_free` [Kitaev 1997; AJL, Zoo #4] (control-free 2Q gate advantage!)
   - `ajl_step_local` [AJL, Zoo #4; Aharonov & Arad, Zoo #2]
   - `fibonacci_anyon_braiding` [Freedman, Kitaev, Larsen & Wang, Zoo #41, #42] (compact qubit reduction!)
   - `dqc1_shor_jordan` [Shor & Jordan, Zoo #83] (one clean qubit + maximally mixed register!)
   - `swap_twirled_jones_norm` phase-insensitive $|V_L|^2$ overlap test.
4. Generalized Topological Invariants:
   - `wocjan_yard_homfly` [Wocjan & Yard, Zoo #93] unitary Iwahori–Hecke $SU(N)_k$ HOMFLY-PT ($N=2,3,4$)
   - `planar_tutte_potts` [Aharonov, Arad, Eban & Landau, Zoo #3] planar Tutte / $Q$-state Potts ($Q=2,4$)
   - `quantum_double_finite_group` [Krovi & Russell, Zoo #174] Drinfeld $D(S_3)$ Fox 3-coloring & $D(\mathbb{Z}_3)$.
5. Graded Khovanov Homology & Pre-Thermalized Hodge Laplacians [Cade & Crichigno #510; Schmidhuber et al. #511]:
   - Exact bigraded Betti tables & Euler categorification of Jones
   - `khovanov_hodge_qsvt` & `khovanov_hodge_qpe` + Gibbs pre-thermalization kernel amplification!
6. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` composition
   - Symbolic `SymPy` `evaluation_angle="theta"` OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `KnotInvariantDialectOp`,
     `SubroutineDAG`, 500-strand Fault-Tolerant QRE, Disk Cache, YAML configs, CLI & Pareto Benchmark!
"""

from __future__ import annotations

import cmath
import math
from pathlib import Path
import cirq
import numpy as np
import pytest

import tqg
from tqg.benchmark import run_knot_invariants_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_knot_invariant_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_metadata_reidemeister_invariance_and_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "knot_invariants" in slugs

    for alias in (
        "knot_invariants",
        "jones_polynomial",
        "aharonov_jones_landau",
        "ajl",
        "kauffman_bracket",
        "homfly_pt",
        "tutte_polynomial",
        "khovanov_homology",
        "anyonic_braiding",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "knot_invariants"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("2", "3", "4", "41", "42", "83", "93", "174", "510", "511"):
            assert f"[{cite_num}]" in refs_joined

    # Reidemeister I, II, III topological invariance via quantum circuit evaluation!
    r_base = tqg.estimate_jones_polynomial(braid_word=[1, 2, 1], num_strands=3, closure="trace", root_of_unity_k=7)
    # Apply R-III (1,2,1 -> 2,1,2) + R-II insertion (1, -1) -> must produce identical Jones polynomial!
    r_equiv = tqg.estimate_jones_polynomial(
        braid_word=[2, 1, 2, 1, -1], num_strands=3, closure="trace", root_of_unity_k=7
    )
    assert np.isclose(
        r_base.diagnostics["estimated_invariant_real"],
        r_equiv.diagnostics["estimated_invariant_real"],
        atol=1e-10,
    )
    assert np.isclose(
        r_base.diagnostics["estimated_invariant_imag"],
        r_equiv.diagnostics["estimated_invariant_imag"],
        atol=1e-10,
    )

    # Mirror chirality: V(left_trefoil) == conj(V(right_trefoil)); amphichirality: Im(V(figure_eight)) == 0
    r_right = tqg.estimate_jones_polynomial("right_trefoil", root_of_unity_k=5)
    r_left = tqg.estimate_jones_polynomial("left_trefoil", root_of_unity_k=5)
    assert np.isclose(r_right.diagnostics["estimated_invariant_real"], r_left.diagnostics["estimated_invariant_real"], atol=1e-10)
    assert np.isclose(r_right.diagnostics["estimated_invariant_imag"], -r_left.diagnostics["estimated_invariant_imag"], atol=1e-10)

    r_fig8 = tqg.estimate_jones_polynomial("figure_eight", root_of_unity_k=5)
    assert abs(r_fig8.diagnostics["estimated_invariant_imag"]) < 1e-10

    # Analyzer + 2,000-strand fusion dimension scaling without dense matrices
    ana = tqg.analyze_knot_invariants("trefoil", roots_of_unity_k=[5, 7], homfly_rank_n=3)
    assert ana["writhe"] == 3 and ana["num_components"] == 1
    assert ana["khovanov_homology"]["categorifies_jones_verified"] is True
    assert "alexander_polynomial_at_first_k" in ana

    ana_2000 = tqg.analyze_knot_invariants([1, -2, 3], num_strands=2000, closure="plat", compute_khovanov=False)
    assert ana_2000["num_strands"] == 2000 and ana_2000["exact_available"] is False
    assert ana_2000["fusion_space_dimensions"]["k=5"] > 10**100


@pytest.mark.parametrize("method", ["ajl_control_free", "ajl_step_local", "fibonacci_anyon_braiding"])
def test_bqp_plat_closure_jones_methods_and_gate_qubit_advantages(method: str) -> None:
    for knot_name, k_val in [("trefoil", 5), ("figure_eight", 7), ("cinquefoil", 5)]:
        res = tqg.estimate_jones_polynomial(
            knot_name,
            closure="plat",
            root_of_unity_k=k_val,
            method=method,
        )
        t = cmath.exp(2j * math.pi / k_val)
        if knot_name == "trefoil":
            exact_j = t + t**3 - t**4
        elif knot_name == "figure_eight":
            exact_j = (t**-2) - (t**-1) + 1.0 - t + (t**2)
        else:
            exact_j = (t**2) + (t**4) - (t**5) + (t**6) - (t**7)

        assert np.isclose(res.diagnostics["estimated_invariant_real"], exact_j.real, atol=1e-9)
        assert np.isclose(res.diagnostics["estimated_invariant_imag"], exact_j.imag, atol=1e-9)
        assert res.fidelity_vs_exact is not None and res.fidelity_vs_exact > 0.999999

    if method == "ajl_control_free":
        # Verify control-free vacuum-anchor interferometry uses strictly fewer 2Q gates than controlled step-local!
        sub_cf = tqg.build_knot_invariant_subroutine("cinquefoil", closure="plat", method="ajl_control_free")
        sub_ctrl = tqg.build_knot_invariant_subroutine("cinquefoil", closure="plat", method="ajl_step_local")
        assert sub_cf.resource_summary()["two_qubit_gates"] < sub_ctrl.resource_summary()["two_qubit_gates"]

    if method == "fibonacci_anyon_braiding":
        # On 6-strand Fibonacci plat closure (dim = F_5 = 5 -> 3 compact qubits vs 5 step qubits!), fewer qubits!
        sub_fib = tqg.build_knot_invariant_subroutine(
            braid_word=[2, 4, 2], num_strands=6, closure="plat", root_of_unity_k=5, method="fibonacci_anyon_braiding"
        )
        sub_step = tqg.build_knot_invariant_subroutine(
            braid_word=[2, 4, 2], num_strands=6, closure="plat", root_of_unity_k=5, method="ajl_step_local"
        )
        assert sub_fib.num_qubits < sub_step.num_qubits


@pytest.mark.parametrize(
    "method",
    ["dqc1_shor_jordan", "ajl_control_free", "ajl_step_local", "fibonacci_anyon_braiding"],
)
def test_dqc1_trace_closure_quadratures_and_swap_twirled_norm(method: str) -> None:
    k_val = 5
    t = cmath.exp(2j * math.pi / k_val)
    exact_borromean = -(t**-3) + 3.0 * (t**-2) - 2.0 * (t**-1) + 4.0 - 2.0 * t + 3.0 * (t**2) - (t**3)

    res_re = tqg.estimate_jones_polynomial(
        "borromean_rings", closure="trace", root_of_unity_k=k_val, quadrature="real", method=method
    )
    res_im = tqg.estimate_jones_polynomial(
        "borromean_rings", closure="trace", root_of_unity_k=k_val, quadrature="imag", method=method
    )
    assert np.isclose(res_re.diagnostics["estimated_invariant_real"], exact_borromean.real, atol=1e-9)
    assert np.isclose(res_im.expectation_values[0], res_im.diagnostics["exact_measured_quadrature"], atol=1e-9)

    if method == "dqc1_shor_jordan":
        # Check phase-insensitive |V_L|^2 swap_twirled_jones_norm on both plat and trace closures!
        for clos in ("plat", "trace"):
            r_norm = tqg.estimate_jones_polynomial(
                "trefoil", closure=clos, root_of_unity_k=7, method="swap_twirled_jones_norm"
            )
            t7 = cmath.exp(2j * math.pi / 7)
            j7 = t7 + t7**3 - t7**4
            assert np.isclose(r_norm.diagnostics["estimated_invariant_abs"], abs(j7), atol=1e-9)


def test_homfly_pt_planar_tutte_potts_and_quantum_double_invariants() -> None:
    # 1. Wocjan-Yard [Zoo #93] SU(N) HOMFLY-PT for N = 2, 3, 4 on Trefoil & Figure-Eight
    for rank_n in (2, 3, 4):
        res_h = tqg.estimate_knot_invariant(
            "trefoil",
            invariant_type="homfly_pt",
            homfly_rank_n=rank_n,
            root_of_unity_k=9,
            method="wocjan_yard_homfly",
        )
        q = cmath.exp(1j * math.pi / 9)
        alpha = q**rank_n
        z = q - 1.0 / q
        exact_homfly_trefoil = (2.0 * (alpha**-2) - (alpha**-4)) + (alpha**-2) * (z**2)
        assert np.isclose(res_h.diagnostics["estimated_invariant_real"], exact_homfly_trefoil.real, atol=1e-9)
        assert np.isclose(res_h.diagnostics["estimated_invariant_imag"], exact_homfly_trefoil.imag, atol=1e-9)

    # 2. Aharonov-Arad-Eban-Landau [Zoo #3] Planar Graph Tutte / Potts (Q=2 Ising on K_4, Q=4 Potts on K_3)
    for g_name, q_states in [("tetrahedron", 2), ("triangle", 4)]:
        r_potts = tqg.estimate_knot_invariant(
            invariant_type="tutte_potts",
            planar_graph=g_name,
            potts_states_q=q_states,
            potts_angle=0.65,
            method="planar_tutte_potts",
        )
        assert np.isclose(
            r_potts.diagnostics["estimated_invariant_real"],
            r_potts.diagnostics["exact_invariant_real"],
            atol=1e-9,
        )
        assert np.isclose(
            r_potts.diagnostics["estimated_invariant_imag"],
            r_potts.diagnostics["exact_invariant_imag"],
            atol=1e-9,
        )

    # 3. Krovi & Russell [Zoo #174] Drinfeld Quantum Double D(S_3) Fox 3-Colorability & D(Z_3)
    r_unk_s3 = tqg.estimate_knot_invariant("unknot", invariant_type="quantum_double", quantum_double_group="s3")
    r_tref_s3 = tqg.estimate_knot_invariant("trefoil", invariant_type="quantum_double", quantum_double_group="s3")
    # Unknot has |Hom(Z, S_3)| = 6 => norm 6/36 = 1/6; Trefoil has 12 homomorphisms (6 constant + 6 Fox 3-colorings) => 12/36 = 1/3!
    assert np.isclose(r_unk_s3.diagnostics["estimated_invariant_real"], 6.0 / 36.0, atol=1e-9)
    assert np.isclose(r_tref_s3.diagnostics["estimated_invariant_real"], 12.0 / 36.0, atol=1e-9)

    r_z3 = tqg.estimate_knot_invariant(
        "trefoil", invariant_type="quantum_double", quantum_double_group="z3", cocycle_twist=0.3
    )
    assert np.isclose(r_z3.diagnostics["estimated_invariant_real"], r_z3.diagnostics["exact_invariant_real"], atol=1e-9)


def test_khovanov_homology_hodge_qsvt_qpe_and_prethermalization() -> None:
    """Validate Cade & Crichigno [510] + Schmidhuber, Reilly, Zanardi, Lloyd & Lauda (2025) [511]."""
    # Check Figure-Eight full Poincaré Betti table & categorification
    kh_f8 = tqg.compute_khovanov_homology_table([1, -2, 1, -2], 3)
    assert kh_f8["total_homology_rank"] == 6
    assert kh_f8["categorifies_jones_verified"] is True

    # Non-trivial Betti number beta_{0, 1}(Trefoil) == 1 and trivial beta_{1, 1}(Trefoil) == 0 via GQSP & QPE
    for m_kh in ("khovanov_hodge_qsvt", "khovanov_hodge_qpe"):
        r_b1 = tqg.estimate_khovanov_betti("trefoil", homological_degree=0, quantum_grading=1, method=m_kh)
        assert abs(r_b1.diagnostics["estimated_betti_number"] - 1.0) < 3e-2

    r_b0 = tqg.estimate_khovanov_betti("trefoil", homological_degree=1, quantum_grading=3, method="khovanov_hodge_qsvt")
    assert abs(r_b0.diagnostics["estimated_betti_number"] - 0.0) < 3e-2

    # Verify Schmidhuber et al. [511] Gibbs Pre-Thermalization amplifies kernel hit probability!
    r_cold = tqg.estimate_khovanov_betti(
        "trefoil", homological_degree=2, quantum_grading=5, prethermalize_beta=0.0, method="khovanov_hodge_qsvt", qsvt_degree=8
    )
    r_pretherm = tqg.estimate_khovanov_betti(
        "trefoil", homological_degree=2, quantum_grading=5, prethermalize_beta=1.5, method="khovanov_hodge_qsvt", qsvt_degree=8
    )
    assert r_pretherm.diagnostics["estimated_kernel_probability"] > r_cold.diagnostics["estimated_kernel_probability"]
    assert abs(r_pretherm.diagnostics["estimated_betti_number"] - 1.0) < 5e-2


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Cirq, PennyLane, and Qrisp engines + Cirq TQGSubroutineGate + .controlled()/.inverse()
    for sdk in ("cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_jones_polynomial(
            "trefoil",
            closure="trace",
            root_of_unity_k=5,
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert np.isclose(
            r_sdk.diagnostics["estimated_invariant_real"],
            r_sdk.diagnostics["exact_invariant_real"],
            atol=1e-9,
        )

    sub_cirq = tqg.build_knot_invariant_subroutine("figure_eight", closure="plat", source_language="cirq")
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"), np.eye(1 << sub_cirq.num_qubits), atol=1e-11)
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic evaluation_angle="theta" -> OpenQASM 3.0 -> bind_parameters -> exact Parameter-Shift!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_knot_invariant_subroutine(
            "trefoil",
            closure="trace",
            evaluation_angle="theta",
            method="ajl_step_local",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        theta_5 = 2.0 * math.pi / 5.0
        bound = sym_sub.bind_parameters({"theta": theta_5})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"theta": 1.15}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"theta": 1.15}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    # 3. Finite-shot sampling & Noisy density-matrix simulation + ZNE error mitigation
    shot_res = tqg.estimate_jones_polynomial("trefoil", closure="plat", mode="shots", shots=4096)
    assert abs(shot_res.diagnostics["estimated_quadrature_from_shots"] - shot_res.diagnostics["exact_measured_quadrature"]) < 0.06

    exact_exp = tqg.estimate_jones_polynomial("figure_eight", closure="plat", root_of_unity_k=5).expectation_values[0]
    mit_res = tqg.estimate_jones_polynomial(
        "figure_eight",
        closure="plat",
        root_of_unity_k=5,
        mode="density_matrix",
        two_qubit_depolarizing=0.012,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(mit_res.expectation_values[0] - exact_exp) < abs(mit_res.unmitigated_expectation_values[0] - exact_exp)

    # 4. Multi-level dialect lowering + Declarative SubroutineDAG
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=4,
        ops=[
            tqg.KnotInvariantDialectOp(
                qubits=(0, 1, 2, 3),
                knot="figure_eight",
                closure="plat",
                root_of_unity_k=5,
            )
        ],
    )
    assert prog.lower_to_logical_ir().num_qubits == 4

    dag = SubroutineDAG.from_dict(
        {
            "name": "jones_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "jones_polynomial",
                    "targets": "probe",
                    "knot": "trefoil",
                    "closure": "trace",
                    "root_of_unity_k": 5,
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and len(dag_res.expectation_values) == 1

    # 5. 500-strand Fault-Tolerant QRE + compilation_mode='resource_only' + Disk Cache + YAML CLI + Bench
    qre_cf = estimate_knot_invariant_resources(500, num_crossings=1500, method="ajl_control_free")
    qre_ctrl = estimate_knot_invariant_resources(500, num_crossings=1500, method="ajl_step_local")
    qre_fib = estimate_knot_invariant_resources(500, num_crossings=1500, level_k=5, method="fibonacci_anyon_braiding")
    assert qre_cf.t_gates_total < qre_ctrl.t_gates_total
    assert qre_fib.logical_data_qubits < qre_cf.logical_data_qubits

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="knot_invariants",
            parameters={"braid_word": [1, -2, 3], "num_strands": 500, "closure": "plat"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == qre_cf.total_logical_qubits

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "knot_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="knot_invariants",
        parameters={"knot": "trefoil", "closure": "plat"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    pts_plat = run_knot_invariants_benchmark("figure_eight", closure="plat")
    pts_kh = run_knot_invariants_benchmark("trefoil", invariant_type="khovanov_homology")
    assert len(pts_plat) >= 4 and any(p.pareto_optimal for p in pts_plat)
    assert len(pts_kh) >= 4 and any(p.pareto_optimal for p in pts_kh)

    assert cli_main(["info", "knot_invariants"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "trefoil_jones_dqc1_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "figure_eight_plat_jones_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "trefoil_jones_dqc1_qiskit.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "knot_invariants"]) == 0
