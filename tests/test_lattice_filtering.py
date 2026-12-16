"""Comprehensive verification suite for *Lattice Problems by Filtering*
(`lattice_problems_by_filtering` / `lattice_filtering`):
1. Quantum Algorithm Zoo catalog registration, `Exponential` speedup metadata, aliases, and all cited references
   [Chen, Liu & Zhandry EUROCRYPT 2022 (#498); Regev (#78); Aharonov & Ta-Shma (#5); Arora & Ge; Brassard et al. (#18)].
2. Exact CLZ22 Gram–Schmidt S|LWE> linear filtering, zero-false-positive verification, GSO norm lower bounds,
   Fourier-diagonal shift-cancellation factorization, Householder 1-shot Parseval identity, QAE, and Z_q secret recovery.
3. Rank-deficient (r = 2B+1 = q - c) Arora–Ge polynomial filtering, SIS^infty & binary F_3-SIS primal-dual QFT_q^m
   reductions, coherent secret uncomputation, and EDCP -> S|LWE> dualization.
4. Regev & Aharonov–Ta-Shma BDD / coGAPSVP primal-dual coset-overlap witnesses & Poisson summation duality.
5. Multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`), `.controlled()`, `.inverse()`, symbolic `SymPy`
   OpenQASM 3.0 & Parameter-Shift gradients, shots + ZNE mitigation, dialects, DAGs, QRE, cache, CLI, and examples.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import cirq
import numpy as np
import pytest

import tqg
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_metadata_aliases_and_references() -> None:
    entry = tqg.ZooRegistry.get_entry("lattice_problems_by_filtering")
    assert entry.title == "Lattice Problems by Filtering"
    assert entry.category == "Optimization, Numerics, and Machine Learning"
    assert entry.speedup == "Exponential"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
    refs_joined = " | ".join(entry.key_references)
    for token in ("Chen, Liu & Zhandry", "[498]", "Regev", "[78]", "Aharonov & Ta-Shma", "[5]", "Arora & Ge", "[18]"):
        assert token in refs_joined

    for alias in (
        "lattice_filtering",
        "sis_infty_filtering",
        "sis_filtering",
        "slwe_filtering",
        "clwe_filtering",
        "quantum_lwe_filtering",
        "edcp_filtering",
        "extrapolated_dihedral_coset",
        "regev_lattice_duality",
        "aharonov_tashma_lattice",
    ):
        assert tqg.ZooRegistry.resolve_slug(alias) == "lattice_problems_by_filtering"

    sub_node = tqg.load_subroutine("lattice_filtering")
    assert isinstance(sub_node, tqg.LatticeProblemsByFiltering)
    assert set(tqg.LatticeProblemsByFiltering.available_engines()) == {"cirq", "pennylane", "qiskit", "qrisp"}


def test_clz22_gram_schmidt_slwe_theorems_fourier_factorization_and_secret_recovery() -> None:
    # 1. Full-rank bounded-uniform S|LWE> (q=5, B=1, gcd(2B+1, q) = 1 -> rank = 5)
    ana = tqg.analyze_lattice_filtering("clz_slwe_uniform_q5_b1")
    assert ana["dft_rank"] == 5
    assert ana["eta_min_dft"] > 0.1
    assert ana["zero_false_positive_verified"] is True
    assert ana["clz22_gso_norm_lower_bound_verified"] is True
    assert ana["decisive_gso_norm"] >= ana["eta_min_dft"] - 1e-12

    res_gso = tqg.estimate_slwe_filtering("clz_slwe_uniform_q5_b1", method="gram_schmidt_slwe_filter")
    res_fdf = tqg.estimate_slwe_filtering("clz_slwe_uniform_q5_b1", method="fourier_diagonal_filter")
    assert np.allclose(
        res_gso.diagnostics["estimated_outcome_probabilities"],
        res_fdf.diagnostics["estimated_outcome_probabilities"],
        atol=1e-11,
    )
    assert np.isclose(
        res_gso.diagnostics["estimated_decisive_probability"],
        res_gso.diagnostics["exact_decisive_probability"],
        atol=1e-11,
    )
    assert res_gso.diagnostics["remaining_candidates_at_decisive"] == [3]  # <a, s> = (1*2 + 2*3) mod 5 == 3!

    # 2. Discrete Laplace S|LWE> over Z_7
    res_lap = tqg.estimate_slwe_filtering("clz_slwe_laplace_q7")
    assert res_lap.diagnostics["gso_subspace_rank"] == 7
    assert np.isclose(
        res_lap.diagnostics["estimated_decisive_probability"],
        res_lap.diagnostics["exact_decisive_probability"],
        atol=1e-11,
    )
    assert res_lap.diagnostics["remaining_candidates_at_decisive"] == [4]

    # 3. Coherent Grover-QAE on decisive filtering probability
    res_qae = tqg.estimate_slwe_filtering(
        "clz_slwe_uniform_q5_b1",
        method="filtered_outcome_qae",
        qae_ancillas=5,
    )
    assert abs(
        res_qae.diagnostics["estimated_decisive_probability"]
        - res_gso.diagnostics["exact_decisive_probability"]
    ) < 1.5e-2

    # 4. Multi-sample modular Gaussian elimination secret recovery with ZERO false exclusions
    rng = np.random.default_rng(19)
    a_mat = rng.integers(0, 5, size=(3, 50))
    secret = [4, 2, 3]
    rec = tqg.solve_slwe_secret_by_filtering(a_mat, secret, modulus_q=5, bound_b=1, seed=19)
    assert rec["false_exclusions"] == 0
    assert rec["exact_secret_recovered"] is True
    assert rec["recovered_secret"] == secret


def test_clz22_rank_deficient_poly_filter_householder_parseval_sis_uncompute_and_edcp() -> None:
    # 1. Rank-deficient dual bounded-uniform (q=5, B=1 -> rank = 2B+1 = 3, c = 2)
    ana_poly = tqg.analyze_lattice_filtering("clz_slwe_poly_dual_q5_b1")
    assert ana_poly["gso_subspace_rank"] == 3
    assert ana_poly["decisive_outcome_index"] == 2
    assert ana_poly["zero_false_positive_verified"] is True
    assert ana_poly["clz22_gso_norm_lower_bound_verified"] is True
    # Exact Parseval 1-shot rejection E_y[Pr[s != 0]] == 1 - 1/(2B+1) = 2/3!
    assert np.isclose(ana_poly["householder_avg_rejection_prob"], 2.0 / 3.0, atol=1e-12)

    res_poly = tqg.estimate_slwe_filtering(
        "clz_slwe_poly_dual_q5_b1",
        problem_type="slwe_polynomial_filtering",
    )
    assert len(res_poly.diagnostics["remaining_candidates_at_decisive"]) == 3  # c + 1 = 3 Arora-Ge roots!
    assert 0 in res_poly.diagnostics["remaining_candidates_at_decisive"]
    assert np.isclose(
        res_poly.diagnostics["estimated_decisive_probability"],
        res_poly.diagnostics["exact_decisive_probability"],
        atol=1e-11,
    )

    # Verify average Householder rejection probability across all y in Z_5 equals 2/3!
    rej_vals = [
        tqg.estimate_lattice_filtering(
            "clz_slwe_poly_dual_q5_b1",
            filter_shift_y=y_val,
            method="householder_single_shot_filter",
        ).diagnostics["estimated_rejection_probability"]
        for y_val in range(5)
    ]
    assert np.isclose(float(np.mean(rej_vals)), 2.0 / 3.0, atol=1e-11)

    # 2. Binary F_3-SIS & l_infty-SIS over Z_5 via Primal-Dual QFT_q^m
    res_f3 = tqg.estimate_sis_infty_filtering("clz_sis_binary_f3_m3")
    assert np.isclose(res_f3.diagnostics["estimated_valid_sis_probability"], 1.0, atol=1e-11)
    assert np.isclose(res_f3.diagnostics["estimated_nonzero_sis_probability"], 2.0 / 3.0, atol=1e-11)

    res_sis5 = tqg.estimate_sis_infty_filtering("clz_sis_infty_q5_b1")
    assert np.isclose(res_sis5.diagnostics["estimated_valid_sis_probability"], 1.0, atol=1e-11)
    assert np.isclose(res_sis5.diagnostics["estimated_nonzero_sis_probability"], 2.0 / 3.0, atol=1e-11)

    # 3. Coherent secret uncomputation sum_u |phi_u>|u> -> |C|LWE>>|0> -> SIS kernel
    sub_uncomp = tqg.build_lattice_filtering_subroutine("clz_clwe_uncompute_q3")
    assert sub_uncomp.ir.num_ancilla_qubits == 2  # Cleanly uncomputed Z_3 secret register!
    assert sub_uncomp.ancilla_contract.post_select_state is None
    res_uncomp = tqg.estimate_lattice_filtering("clz_clwe_uncompute_q3")
    assert res_uncomp.post_selection_probability == 1.0
    assert np.isclose(res_uncomp.diagnostics["estimated_valid_sis_probability"], 1.0, atol=1e-11)
    assert np.isclose(res_uncomp.diagnostics["estimated_nonzero_sis_probability"], 0.5, atol=1e-11)

    # 4. Extrapolated Dihedral Coset Problem (EDCP -> S|LWE>)
    res_edcp = tqg.estimate_lattice_filtering("clz_edcp_q5_c2")
    assert np.isclose(
        res_edcp.diagnostics["estimated_decisive_probability"],
        res_edcp.diagnostics["exact_decisive_probability"],
        atol=1e-11,
    )


def test_regev_aharonov_tashma_bdd_coset_overlap_and_validation_errors() -> None:
    res_in = tqg.estimate_bdd_coset_overlap("regev_bdd_dyadic_q4_in_lattice")
    res_far = tqg.estimate_bdd_coset_overlap("regev_bdd_dyadic_q4_far_coset")
    assert np.isclose(res_in.diagnostics["estimated_coset_overlap_real"], 1.0, atol=1e-11)
    assert 0.0 < res_far.diagnostics["estimated_coset_overlap_real"] < 0.75

    # Primal coset swap (`aharonov_tashma_coset_swap`) == Dual phase kickback (`regev_dual_phase_interferometer`) == Dyadic Clifford!
    r_dyad = tqg.estimate_bdd_coset_overlap("aharonov_tashma_bdd_2d_q4", method="dyadic_qubit_clifford_filter")
    r_regev = tqg.estimate_bdd_coset_overlap("aharonov_tashma_bdd_2d_q4", method="regev_dual_phase_interferometer")
    r_ats = tqg.estimate_bdd_coset_overlap("aharonov_tashma_bdd_2d_q4", method="aharonov_tashma_coset_swap")
    assert np.isclose(r_dyad.diagnostics["estimated_coset_overlap_real"], r_ats.diagnostics["estimated_coset_overlap_real"], atol=1e-11)
    assert np.isclose(r_regev.diagnostics["estimated_coset_overlap_real"], r_ats.diagnostics["estimated_coset_overlap_real"], atol=1e-11)

    # Non-dyadic modulus q=5 BDD coset overlap
    r_q5 = tqg.estimate_bdd_coset_overlap(
        lattice_basis=[[5]],
        modulus_q=5,
        target_t=[2],
        gaussian_width=1.1,
        method="regev_dual_phase_interferometer",
    )
    assert np.isclose(
        r_q5.diagnostics["estimated_coset_overlap_real"],
        r_q5.diagnostics["exact_coset_overlap_real"],
        atol=1e-11,
    )

    # Edge-case validation errors
    with pytest.raises(ValueError, match="modulus_q"):
        tqg.analyze_lattice_filtering(modulus_q=1, dimension_n=2)
    with pytest.raises(ValueError, match="bound_b"):
        tqg.analyze_lattice_filtering(modulus_q=5, bound_b=5, dimension_n=2)
    with pytest.raises(ValueError, match="Unknown Lattice Problems by Filtering"):
        tqg.analyze_lattice_filtering("nonexistent_lattice_preset_xyz")
    with pytest.raises(ValueError, match="power-of-two"):
        tqg.build_lattice_filtering_subroutine(
            lattice_basis=[[5]], modulus_q=5, target_t=[1], method="dyadic_qubit_clifford_filter"
        )


def test_multi_sdk_parity_controls_symbolic_gradients_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Multi-SDK parity across all 4 native engines (`qiskit`, `cirq`, `pennylane`, `qrisp`)
    vals_bdd: dict[str, float] = {}
    vals_slwe: dict[str, float] = {}
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_b = tqg.estimate_bdd_coset_overlap(
            "aharonov_tashma_bdd_2d_q4",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        vals_bdd[sdk] = float(r_b.diagnostics["estimated_coset_overlap_real"])

        r_s = tqg.estimate_slwe_filtering(
            "clz_slwe_uniform_q5_b1",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        vals_slwe[sdk] = float(r_s.diagnostics["estimated_decisive_probability"])

    for sdk in ("cirq", "pennylane", "qrisp"):
        assert np.isclose(vals_bdd[sdk], vals_bdd["qiskit"], atol=1e-10)
        assert np.isclose(vals_slwe[sdk], vals_slwe["qiskit"], atol=1e-10)

    # 2. `.inverse()`, `.controlled()`, and `TQGSubroutineGate` composition in Cirq
    sub_cirq = tqg.build_lattice_filtering_subroutine(
        "regev_bdd_dyadic_q4_far_coset",
        source_language="cirq",
        target_language="cirq",
    )
    u_c = sub_cirq.to_unitary("big")
    u_inv = sub_cirq.inverse().to_unitary("big")
    assert np.allclose(u_inv @ u_c, np.eye(u_c.shape[0]), atol=1e-11)
    c_sub = sub_cirq.controlled(num_ctrl_qubits=1)
    assert c_sub.num_qubits == sub_cirq.num_qubits + 1
    qs_gate = cirq.LineQubit.range(sub_cirq.num_qubits)
    cirq_embedded = cirq.Circuit(sub_cirq.to_cirq_gate().on(*qs_gate))
    assert np.allclose(cirq.unitary(cirq_embedded), u_c, atol=1e-10)

    # 3. Symbolic `SymPy` parameters, OpenQASM 3.0 export, `.bind_parameters()`, & Parameter-Shift gradients
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_lattice_filtering_subroutine(
            "regev_bdd_dyadic_q4_far_coset",
            evaluation_angle="theta",
            method="dyadic_qubit_clifford_filter",
            source_language=sdk_sym,
        )
        assert sym_sub.free_parameters == ("theta",)
        qasm3_txt = sym_sub.to_language("openqasm3")
        assert "input" in qasm3_txt and "theta" in qasm3_txt
        bound_1 = sym_sub.bind_parameters({"theta": 1.0})
        assert not bound_1.ir.is_parameterized

    sym_pl = tqg.build_lattice_filtering_subroutine(
        "regev_bdd_dyadic_q4_far_coset",
        evaluation_angle="theta",
        method="dyadic_qubit_clifford_filter",
        source_language="pennylane",
    )
    g_ps = compute_observable_gradients(sym_pl, {"theta": 0.7}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_pl, {"theta": 0.7}, {"Z": 1.0}, method="finite_diff")
    assert abs(g_ps["theta"]) > 0.05
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-6)

    # Also verify symbolic Fourier-diagonal filter at theta=0 recovers exact CLZ22 probabilities
    sym_fdf = tqg.build_lattice_filtering_subroutine(
        "clz_slwe_laplace_dyadic_q4",
        method="fourier_diagonal_filter",
        symbolic_parameters=True,
    )
    assert sym_fdf.free_parameters == ("theta",)
    bound_fdf = sym_fdf.bind_parameters({"theta": 0.0})
    sv_fdf = bound_fdf.to_unitary("big")[:, 0]
    res_ref_q4 = tqg.estimate_slwe_filtering("clz_slwe_laplace_dyadic_q4", method="gram_schmidt_slwe_filter")
    assert np.allclose(np.abs(sv_fdf) ** 2, res_ref_q4.diagnostics["estimated_outcome_probabilities"], atol=1e-11)

    # 4. Finite-shot sampling & Noisy density-matrix simulation + Richardson ZNE mitigation
    r_shots = tqg.estimate_bdd_coset_overlap("regev_bdd_dyadic_q4_in_lattice", mode="shots", shots=2048)
    assert abs(r_shots.diagnostics["estimated_coset_overlap_real"] - 1.0) < 0.05

    r_zne = tqg.estimate_bdd_coset_overlap(
        "regev_bdd_dyadic_q4_in_lattice",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    assert r_zne.unmitigated_expectation_values is not None
    assert abs(r_zne.expectation_values[0] - 1.0) <= abs(r_zne.unmitigated_expectation_values[0] - 1.0) + 1e-6

    # 5. MultiLevelDialectProgram (`LatticeFilteringDialectOp`) & `SubroutineDAG` with AncillaPool reuse
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=3,
        ops=[tqg.LatticeFilteringDialectOp(qubits=(0, 1, 2), instance="clz_slwe_uniform_q5_b1")],
    )
    ir_low = prog.lower_to_logical_ir()
    assert ir_low.num_qubits == 3 and len(ir_low.instructions) > 0

    dag = tqg.SubroutineDAG(
        name="lattice_filtering_pipeline",
        registers={"data": 4},
        stages=[
            {"type": "lattice_filtering", "instance": "clz_clwe_uncompute_q3", "targets": "data"},
            {"type": "regev_lattice_duality", "instance": "regev_bdd_dyadic_q4_in_lattice", "targets": "data[0]"},
        ],
    )
    dag_sub, reg_map = dag.compile()
    assert reg_map["data"] == (0, 1, 2, 3)
    # Stage 1 borrows 2 clean ancillas and releases them back to AncillaPool, so Stage 2 reuses them!
    assert dag_sub.num_qubits == 6

    # 6. High-scale analytical QRE, `resource_only` compilation (n=2000), cache hit, Pareto bench & SVG card
    ana_big = tqg.analyze_lattice_filtering("sis_infty_n1000_m4000_q1031_b514")
    assert ana_big["exact_available"] is False
    assert ana_big["dimension_n"] == 1000

    qre_hi = tqg.estimate_lattice_filtering_resources(
        dimension_n=512, num_samples_m=2048, modulus_q=1031, method="primal_dual_qft_sis"
    )
    assert qre_hi.total_logical_qubits > 20_000
    assert qre_hi.physical_qubits_est > 1_000_000

    ro_sub = tqg.build_lattice_filtering_subroutine(
        "slwe_n2000_q1031_b514",
        compilation_mode="resource_only",
    )
    assert ro_sub.ir.metadata["compilation_mode"] == "resource_only"

    c1 = tqg.build_lattice_filtering_subroutine("clz_slwe_uniform_q5_b1", use_cache=True)
    c2 = tqg.build_lattice_filtering_subroutine("clz_slwe_uniform_q5_b1", use_cache=True)
    assert c1.ir.num_qubits == c2.ir.num_qubits

    pts = tqg.run_lattice_filtering_benchmark("clz_slwe_uniform_q5_b1")
    assert len(pts) >= 3 and any(p.pareto_optimal for p in pts)
    svg = tqg.render_subroutine_svg_card(c1)
    assert "<svg" in svg and "lattice_filtering" in svg

    # 7. CLI (`info`, `launch`, `bench`, `export`) & Example 15 execution
    assert cli_main(["info", "lattice_filtering"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "clz_slwe_gram_schmidt_filter_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "clz_sis_infty_duality_cirq.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "lattice_filtering", "--json"]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "clz_slwe_gram_schmidt_filter_qiskit.yaml"), "--format", "openqasm2"]) == 0

    ex_proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "15_lattice_filtering.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Secret recovery: true=[2, 4, 1] -> recovered=[2, 4, 1]" in ex_proc.stdout
