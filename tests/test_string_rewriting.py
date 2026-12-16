r"""Comprehensive verification & validation suite for *String Rewriting* (`string_rewriting`).

Covers:
1. Quantum Algorithm Zoo catalog registration, `Superpolynomial` speedup metadata, aliases,
   all cited Zoo references (`[58, 59]`, plus `[18, 60, 244, 263, 382, 433]`), Parikh letter-count
   monoid invariants, Thue congruence geodesic distances, and $L = 500+$ analytical scaling.
2. Janzing & Wocjan $\mathsf{PromiseBQP}$-Complete String Rewriting Problem (`arXiv:0705.1180` [Zoo #59]):
   - Positive (`janzing_wocjan_bqp_4`, $\Delta(3) = +14$) and negative (`janzing_wocjan_negative_4`,
     $\Delta(3) = -14$) path-difference & sign determination across `chebyshev_qsvt_rewriting`,
     `cfree_pauli_rewriting_lcu`, `local_rule_brickwork_trotter`, `sequential_rule_block_encoding`,
     and `janzing_wocjan_qpe` (decoding the full trajectory $\{\Delta(0), \dots, \Delta(3)\}$!).
   - Signed Hadamard-like interference (`janzing_wocjan_signed_interference_3`), identical-target
     ($t = t' \implies \Delta(m) = 0$) and $m = 0$ edge cases, and coherent Grover-QAE precision scaling.
3. Random-Walk Mixing, Directed Semi-Thue Feynman Clocks, Context-Free Grammars & $\mathsf{DQC1}$ Traces:
   - Janzing & Wocjan (`arXiv:quant-ph/0610235` [Zoo #58]) discrete-time $(P_{\mathcal{R}}^m)_{t,s} - (P_{\mathcal{R}}^m)_{t',s}$
     and continuous-time Laplacian decay $e^{-\mathcal{L}_{\mathcal{R}} T}$ (`random_walk_mixing_rewriting`).
   - Directed Semi-Thue irreversible grammars (`semi_thue_directed_4`) via ballistic Feynman-clock
     Hermitian dilations (`jordan_wielandt_semi_thue`), `cfree_pauli_rewriting_lcu`, and `sequential_rule_block_encoding`.
   - Chomsky Normal Form Context-Free Grammars (`cfg_catalan_ambiguous` Catalan sequence $[1, 1, 2, 5, 14]$
     & `cfg_dyck_parentheses`) via `cfg_pda_configuration_walk` and `evaluate_cyk_cfg_derivations`.
   - Character-purified $\mathsf{DQC1}$ closed-loop derivation trace (`dqc1_closed_derivation_trace`) on
     ternary $|\Sigma| = 3 < 4$ (`janzing_wocjan_cursor_ternary_3`) with zero spectator-symbol leakage.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift gradients
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `StringRewritingDialectOp`,
     `SubroutineDAG`, 500-char Fault-Tolerant QRE, `resource_only` compilation, Disk Cache, YAML CLI
     (`info`, `launch`, `export`, `bench`), and `examples/11_string_rewriting.py`!
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np

import tqg
from tqg.algorithms.approximation_simulation.string_rewriting import (
    evaluate_cyk_cfg_derivations,
)
from tqg.benchmark import run_string_rewriting_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_string_rewriting_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_parikh_monoid_invariants_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "string_rewriting" in slugs

    for alias in (
        "string_rewriting",
        "string_rewriting_system",
        "thue_system",
        "semi_thue",
        "janzing_wocjan_string_rewriting",
        "rewriting_path_difference",
        "grammar_derivation",
        "context_free_grammar",
        "word_problem",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "string_rewriting"
        assert entry.category == "Approximation and Simulation Algorithms"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("18", "58", "59", "60", "244", "263", "382", "433"):
            assert f"[{cite_num}]" in refs_joined

    # Thue Abelian swap ("ab" <-> "ba") conserves Parikh letter counts (#a, #b):
    # "abba" -> "baab" is reachable (geodesic distance 2), whereas "aaab" is certified unreachable!
    ana_thue = tqg.analyze_string_rewriting(
        "thue_abelian_swap_4",
        source_string="abba",
        target_string="baab",
        compare_string="aaab",
        steps=2,
    )
    assert ana_thue["exact_available"] is True
    assert ana_thue["parikh_invariants"]["rules_conserve_letter_counts"] is True
    assert ana_thue["parikh_invariants"]["target_permitted_by_parikh"] is True
    assert ana_thue["parikh_invariants"]["compare_permitted_by_parikh"] is False
    assert ana_thue["thue_congruence"]["geodesic_distance_to_target"] == 2
    assert ana_thue["thue_congruence"]["geodesic_distance_to_compare"] is None

    # Scalable analyzer handles 500-character strings (2^500 states!) in milliseconds
    ana_500 = tqg.analyze_string_rewriting(
        "binary_swap_L500",
        source_string="1" + "0" * 499,
        target_string="11" + "0" * 498,
        steps=50,
    )
    assert ana_500["exact_available"] is False
    assert ana_500["string_length_l"] == 500
    assert ana_500["num_system_qubits"] == 500
    assert ana_500["chebyshev_degree"] < 50


def test_janzing_wocjan_promise_bqp_path_difference_qpe_and_qae() -> None:
    # 1. Positive PromiseBQP instance: N_3(0100->0101)=17, N_3(0100->1111)=3 => Delta(3) = +14 [Zoo #59]
    r_cheb = tqg.estimate_rewriting_path_difference("janzing_wocjan_bqp_4", steps=3, method="chebyshev_qsvt_rewriting")
    r_cfree = tqg.estimate_rewriting_path_difference("janzing_wocjan_bqp_4", steps=3, method="cfree_pauli_rewriting_lcu")
    r_brick = tqg.estimate_rewriting_path_difference("janzing_wocjan_bqp_4", steps=3, method="local_rule_brickwork_trotter")
    r_seq = tqg.estimate_rewriting_path_difference("janzing_wocjan_bqp_4", steps=3, method="sequential_rule_block_encoding")

    assert np.isclose(r_cheb.diagnostics["exact_target_real"], 14.0, atol=1e-9)
    assert r_cheb.diagnostics["satisfies_janzing_wocjan_growth_promise"] is True
    assert r_cheb.diagnostics["satisfies_janzing_wocjan_gap_promise"] is True

    for r in (r_cheb, r_cfree, r_seq):
        assert np.isclose(r.diagnostics["estimated_rewriting_real"], 14.0, atol=1e-8)
        assert r.diagnostics["estimated_delta_sign"] == 1
    assert abs(r_brick.diagnostics["estimated_rewriting_real"] - 14.0) < 0.05
    assert r_brick.diagnostics["estimated_delta_sign"] == 1

    # 2. Negative PromiseBQP instance: Delta(3) = 3 - 17 = -14 (unambiguous negative sign!)
    r_neg = tqg.estimate_rewriting_path_difference(
        "janzing_wocjan_negative_4", steps=3, method="chebyshev_qsvt_rewriting"
    )
    assert np.isclose(r_neg.diagnostics["estimated_rewriting_real"], -14.0, atol=1e-8)
    assert r_neg.diagnostics["estimated_delta_sign"] == -1

    # 3. Signed Hadamard-like interference rules (+/-1 weights) & edge cases (t == t', steps == 0)
    r_sgn = tqg.estimate_rewriting_path_difference(
        "janzing_wocjan_signed_interference_3", steps=2, method="chebyshev_qsvt_rewriting"
    )
    assert np.isclose(
        r_sgn.diagnostics["estimated_rewriting_real"],
        r_sgn.diagnostics["exact_target_real"],
        atol=1e-9,
    )

    r_zero_diff = tqg.estimate_rewriting_path_difference(
        "janzing_wocjan_bqp_4",
        target_string="0101",
        compare_string="0101",
        steps=3,
        method="cfree_pauli_rewriting_lcu",
    )
    assert np.isclose(r_zero_diff.diagnostics["estimated_rewriting_real"], 0.0, atol=1e-12)

    r_m0 = tqg.estimate_grammar_derivations(
        "janzing_wocjan_bqp_4",
        source_string="0100",
        target_string="0100",
        steps=0,
        method="chebyshev_qsvt_rewriting",
    )
    assert np.isclose(r_m0.diagnostics["estimated_rewriting_real"], 1.0, atol=1e-12)

    # 4. Uncontrolled Janzing-Wocjan QPE simultaneously decodes Delta(0..3) [Zoo #59]
    r_qpe = tqg.estimate_string_rewriting(
        "janzing_wocjan_bqp_4", steps=3, method="janzing_wocjan_qpe", qpe_ancillas=6
    )
    traj_est = r_qpe.diagnostics["estimated_delta_trajectory"]
    traj_ex = r_qpe.diagnostics["delta_trajectory_real"]
    assert len(traj_est) == 4
    assert r_qpe.diagnostics["estimated_delta_sign"] == 1
    assert abs(traj_est[3] - traj_ex[3]) < 1.0
    assert abs(traj_est[1] - traj_ex[1]) < 0.15

    # 5. Coherent Grover-QAE (`qae_rewriting_amplitude` [Zoo #18]): 5 ancillas strictly beats 2 ancillas
    r_qae_coarse = tqg.estimate_rewriting_path_difference(
        "thue_abelian_swap_4",
        steps=1,
        source_string="abba",
        target_string="baba",
        compare_string="aabb",
        method="qae_rewriting_amplitude",
        qae_ancillas=2,
    )
    r_qae_fine = tqg.estimate_rewriting_path_difference(
        "thue_abelian_swap_4",
        steps=1,
        source_string="abba",
        target_string="baba",
        compare_string="aabb",
        method="qae_rewriting_amplitude",
        qae_ancillas=5,
    )
    ex_thue = r_qae_fine.diagnostics["exact_target_real"]
    assert abs(r_qae_fine.diagnostics["estimated_rewriting_real"] - ex_thue) < abs(
        r_qae_coarse.diagnostics["estimated_rewriting_real"] - ex_thue
    )


def test_random_walk_mixing_semi_thue_feynman_clock_cfg_cyk_and_ternary_dqc1() -> None:
    # 1. Janzing & Wocjan [Zoo #58, quant-ph/0610235] discrete-time & continuous-time random-walk mixing
    r_rw_disc = tqg.estimate_string_rewriting(
        "random_walk_rewriting_4",
        steps=2,
        problem_type="random_walk_mixing_diff",
        method="random_walk_mixing_rewriting",
    )
    assert np.isclose(
        r_rw_disc.diagnostics["estimated_rewriting_real"],
        r_rw_disc.diagnostics["exact_target_real"],
        atol=1e-9,
    )

    r_rw_ct = tqg.estimate_string_rewriting(
        "random_walk_rewriting_4",
        walk_time=0.75,
        problem_type="continuous_time_walk_diff",
        method="random_walk_mixing_rewriting",
    )
    assert np.isclose(
        r_rw_ct.diagnostics["estimated_rewriting_real"],
        r_rw_ct.diagnostics["exact_target_real"],
        atol=1e-9,
    )

    # 2. Directed Semi-Thue grammar ("10"->"01", "11"->"10"): 1100 -> 0101 has exact directed paths, 0101 -> 1100 has 0!
    r_st_clk = tqg.estimate_string_rewriting(
        "semi_thue_directed_4",
        steps=3,
        problem_type="directed_derivation",
        method="jordan_wielandt_semi_thue",
    )
    r_st_lcu = tqg.estimate_string_rewriting(
        "semi_thue_directed_4",
        steps=3,
        problem_type="directed_derivation",
        method="cfree_pauli_rewriting_lcu",
    )
    r_st_rev = tqg.estimate_string_rewriting(
        "semi_thue_directed_4",
        source_string="0101",
        target_string="1100",
        steps=3,
        problem_type="directed_derivation",
        method="jordan_wielandt_semi_thue",
    )
    assert r_st_clk.diagnostics["exact_target_real"] > 0.0
    assert np.isclose(r_st_clk.diagnostics["estimated_rewriting_real"], r_st_clk.diagnostics["exact_target_real"], atol=1e-8)
    assert np.isclose(r_st_lcu.diagnostics["estimated_rewriting_real"], r_st_clk.diagnostics["exact_target_real"], atol=1e-8)
    assert np.isclose(r_st_rev.diagnostics["estimated_rewriting_real"], 0.0, atol=1e-9)

    # 3. Chomsky Normal Form Context-Free Grammars: Catalan C_{L-1} = [1, 1, 2, 5, 14] & PDA derivation walk
    catalan_seq = [
        evaluate_cyk_cfg_derivations([("S", "S", "S")], [("S", "a")], "a" * ln)["target_parse_trees"]
        for ln in range(1, 6)
    ]
    assert catalan_seq == [1, 1, 2, 5, 14]

    r_cfg = tqg.estimate_string_rewriting("cfg_catalan_ambiguous", method="cfg_pda_configuration_walk")
    assert np.isclose(r_cfg.diagnostics["estimated_rewriting_real"], 5.0, atol=1e-9)

    r_dyck = tqg.estimate_string_rewriting("cfg_dyck_parentheses", method="cfg_pda_configuration_walk")
    assert np.isclose(r_dyck.diagnostics["estimated_rewriting_real"], r_dyck.diagnostics["exact_target_real"], atol=1e-9)

    # 4. Character-Purified DQC1 Closed-Loop Trace on Ternary |Sigma|=3 < 4 (`janzing_wocjan_cursor_ternary_3`)
    r_dqc1_3 = tqg.estimate_string_rewriting(
        "janzing_wocjan_cursor_ternary_3",
        steps=2,
        problem_type="closed_loop_trace",
        method="dqc1_closed_derivation_trace",
    )
    assert r_dqc1_3.diagnostics["character_purified_dqc1_bath"] is True
    assert r_dqc1_3.diagnostics["exact_closed_loop_total_count"] > 0.0
    assert np.isclose(
        r_dqc1_3.diagnostics["estimated_closed_loop_total_count"],
        r_dqc1_3.diagnostics["exact_closed_loop_total_count"],
        atol=1e-8,
    )


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp parity + TQGSubroutineGate + controlled/inverse
    sdk_vals: list[float] = []
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_string_rewriting(
            "janzing_wocjan_bqp_4",
            problem_type="unitary_transition_diff",
            walk_time=0.55,
            method="local_rule_brickwork_trotter",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        sdk_vals.append(float(r_sdk.diagnostics["estimated_rewriting_real"]))
    assert np.allclose(sdk_vals, sdk_vals[0], atol=1e-8)

    sub_cirq = tqg.build_string_rewriting_subroutine(
        "janzing_wocjan_bqp_4",
        problem_type="unitary_transition_diff",
        walk_time=0.55,
        method="local_rule_brickwork_trotter",
        source_language="cirq",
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
        sym_sub = tqg.build_string_rewriting_subroutine(
            "thue_abelian_swap_4",
            evaluation_angle="theta",
            method="local_rule_brickwork_trotter",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"theta": 0.7})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"theta": 0.7}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"theta": 0.7}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    # 3. Finite-shot sampling & Noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_rewriting_path_difference(
        "janzing_wocjan_bqp_4",
        steps=3,
        method="cfree_pauli_rewriting_lcu",
        mode="shots",
        shots=8192,
    )
    assert r_shots.diagnostics["estimated_delta_sign"] == 1
    assert abs(r_shots.diagnostics["estimated_rewriting_real"] - 14.0) < 6.0

    r_zne = tqg.estimate_string_rewriting(
        "thue_abelian_swap_4",
        steps=1,
        source_string="abba",
        target_string="baba",
        compare_string="aabb",
        method="cfree_pauli_rewriting_lcu",
        mode="density_matrix",
        two_qubit_depolarizing=0.015,
        zne_enabled=True,
    )
    assert r_zne.unmitigated_expectation_values is not None
    exact_z = r_zne.diagnostics["exact_target_real"] / r_zne.diagnostics["rescaling_factor"]
    assert abs(r_zne.expectation_values[0] - exact_z) <= abs(
        r_zne.unmitigated_expectation_values[0] - exact_z
    ) + 1e-5

    # 4. Multi-Level Dialect IR, SubroutineDAG, 500-char QRE, resource_only, Disk Cache & Pareto Benchmark
    sub_ref = tqg.build_string_rewriting_subroutine(
        "thue_abelian_swap_4", steps=1, method="cfree_pauli_rewriting_lcu"
    )
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=sub_ref.num_qubits,
        name="sr_dialect_test",
        ops=[
            tqg.StringRewritingDialectOp(
                qubits=tuple(range(sub_ref.num_qubits)),
                system="thue_abelian_swap_4",
                steps=1,
                method="cfree_pauli_rewriting_lcu",
            )
        ],
    )
    gate_ir = prog.lower_to_logical_ir()
    assert gate_ir.num_qubits == sub_ref.num_qubits and len(gate_ir.instructions) > 0

    dag = SubroutineDAG.from_dict(
        {
            "name": "string_rewriting_pipeline",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "string_rewriting",
                    "targets": "probe",
                    "system": "janzing_wocjan_bqp_4",
                    "steps": 3,
                    "method": "cfree_pauli_rewriting_lcu",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    sub_dag_ref = tqg.build_string_rewriting_subroutine(
        "janzing_wocjan_bqp_4", steps=3, method="cfree_pauli_rewriting_lcu"
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and np.isclose(
        dag_res.expectation_values[0],
        14.0 / sub_dag_ref.diagnostics["rescaling_factor"],
        atol=1e-8,
    )

    qre_500 = estimate_string_rewriting_resources("binary_swap_L500", steps=80, method="chebyshev_qsvt_rewriting")
    assert qre_500.logical_data_qubits == 500
    assert qre_500.query_or_step_count < 80
    assert qre_500.physical_qubits_est > qre_500.total_logical_qubits
    assert qre_500.surface_code_distance >= 7

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="string_rewriting",
            parameters={"system": "binary_swap_L500", "steps": 80},
            hyperparameters={"method": "chebyshev_qsvt_rewriting"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == qre_500.total_logical_qubits

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "sr_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="string_rewriting",
        parameters={"system": "thue_abelian_swap_4", "steps": 2},
        hyperparameters={"method": "cfree_pauli_rewriting_lcu"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    pts = run_string_rewriting_benchmark("janzing_wocjan_bqp_4", steps=2)
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)

    # 5. CLI (`info`, `launch`, `export --format qir`, `bench`) & Example 11 end-to-end execution
    assert cli_main(["info", "string_rewriting"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "janzing_wocjan_string_rewriting_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "thue_brickwork_string_rewriting_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "thue_brickwork_string_rewriting_cirq.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "string_rewriting"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "11_string_rewriting.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CYK_exact=5" in proc.stdout and "sign=1" in proc.stdout
