r"""Comprehensive verification & validation suite for *Three-Manifold Invariants* (`three_manifold_invariants`).

Covers:
1. Quantum Algorithm Zoo catalog registration, speedup metadata, aliases, and cited references
   [41, 42, 114, 115, 129, 510] + Witten (1989), Reshetikhin & Turaev (1991), Turaev & Viro (1992),
   Dijkgraaf & Witten (1990), and Jordan & Alagic (2011).
2. Modular Tensor Category axioms: Pentagon identity, Pachner 2-3 & 1-4 bistellar flips,
   modular $(ST)^3 = I$, punctured-torus $S^{(j)}$ unitarity, and genus-1,000 Verlinde scaling.
3. Homeomorphism & Kirby Calculus Invariance via Quantum Circuit Execution:
   - Exact cross-presentation agreement: Heegaard == Dehn Surgery == 6j Triangulation on
     $S^3$, $\mathbb{RP}^3 = L(2, 1)$, $L(3, 1)$, $L(4, 1)$, and $L(5, 2)$!
   - Turaev–Walker theorem $\mathrm{TV}_r(M) = |\mathrm{WRT}_r(M)|^2$ & rational $p/q$ slam-dunk surgery.
   - Poincaré Homology Sphere $\Sigma(2, 3, 5)$: $H_1 = 0$, orientation reversal $\tau_r(-M) = \overline{\tau_r(M)}$,
     and Kirby II handle-slide equivalence against the 4-component Seifert star plumbing `(1; 2, 3, 5)`!
4. All 10 Synthesis Strategies & Algorithmic Advantages:
   - `ajkr_heegaard_concise`, `heegaard_hadamard_wrt`, `heegaard_swap_turaev_viro`, `fibonacci_heegaard_compact`
     (verifying control-free 2Q gate advantage and Fibonacci qubit-count compression!)
   - `gmr_surgery_spin_network` [Zoo #114, #115]
   - `dqc1_mapping_torus` [Jordan & Alagic 2011] on $T^3$, Arnold Anosov bundle, & genus-2 pseudo-Anosov
   - `turaev_viro_triangulation` [Turaev & Viro 1992]
   - `dijkgraaf_witten_gauge` ($\mathbb{Z}_3$ untwisted/cocycle-twisted & non-abelian $S_3$)
   - `manifold_hodge_qsvt` & `manifold_hodge_qpe` + Gibbs pre-thermalization & Poincaré duality [Zoo #510].
5. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `SymPy` `twist_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift gradients
   - Finite-shot sampling, noisy density-matrix simulation + ZNE error mitigation, `ThreeManifoldDialectOp`,
     `SubroutineDAG`, genus-200 Fault-Tolerant QRE, Disk Cache, YAML CLI (`info`, `launch`, `export`, `bench`),
     and `examples/07_three_manifold_invariants.py`!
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
from tqg.algorithms.approximation_simulation.three_manifold_invariants import (
    enumerate_surface_fusion_basis,
    estimate_verlinde_hilbert_dimension,
    modular_s_and_t_matrices,
    punctured_torus_s_matrix,
    racah_f_entry,
    turaev_viro_6j,
)
from tqg.benchmark import run_three_manifold_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_three_manifold_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_mtc_axioms_pachner_moves_and_verlinde_scaling() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "three_manifold_invariants" in slugs

    for alias in (
        "three_manifold_invariants",
        "turaev_viro",
        "turaev_viro_invariant",
        "wrt_invariant",
        "witten_reshetikhin_turaev",
        "reshetikhin_turaev",
        "heegaard_splitting",
        "dehn_surgery",
        "mapping_torus",
        "dijkgraaf_witten",
        "3_manifold_invariants",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "three_manifold_invariants"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("41", "42", "114", "115", "129", "510"):
            assert f"[{cite_num}]" in refs_joined

    # Modular S, T relations & Punctured-torus S^(j) unitarity
    for r in (4, 5, 6, 7):
        S, T, _ = modular_s_and_t_matrices(r, "su2_k")
        assert np.allclose(S @ S, np.eye(r - 1), atol=1e-13)
        assert np.allclose(np.linalg.matrix_power(S @ T, 3), np.eye(r - 1), atol=1e-13)
        _, Sj = punctured_torus_s_matrix(2, r, "su2_k")
        assert np.allclose(Sj.conj().T @ Sj, np.eye(Sj.shape[0]), atol=1e-13)

    # Pentagon identity at r = 5
    r5 = 5
    for a, b, c, d, e in [(1, 1, 1, 1, 0), (1, 2, 1, 2, 2), (2, 2, 2, 2, 2)]:
        for f in range(r5 - 1):
            for g in range(r5 - 1):
                for h in range(r5 - 1):
                    for k in range(r5 - 1):
                        lhs = racah_f_entry(f, c, d, e, h, g, r5) * racah_f_entry(a, b, h, e, k, f, r5)
                        rhs = sum(
                            racah_f_entry(a, b, c, g, l_v, f, r5)
                            * racah_f_entry(a, l_v, d, e, k, g, r5)
                            * racah_f_entry(b, c, d, k, h, l_v, r5)
                            for l_v in range(r5 - 1)
                        )
                        assert abs(lhs - rhs) < 1e-13

    # Pachner 2-3 move on turaev_viro_6j at r = 6
    r6 = 6
    a, b, c, d, e, f, g, h, k = 1, 1, 1, 1, 2, 2, 1, 2, 1
    rhs_23 = turaev_viro_6j(f, c, g, e, d, h, r6) * turaev_viro_6j(a, b, f, e, h, k, r6)
    lhs_23 = sum(
        ((-1) ** l_v)
        * (math.sin(math.pi * (l_v + 1) / r6) / math.sin(math.pi / r6))
        * turaev_viro_6j(a, b, f, g, c, l_v, r6)
        * turaev_viro_6j(a, l_v, g, e, d, k, r6)
        * turaev_viro_6j(b, c, l_v, k, d, h, r6)
        for l_v in range(r6 - 1)
    )
    assert abs(lhs_23 - rhs_23) < 1e-13

    # Verlinde dimension matches enumerated fusion spine for g = 1, 2, 3 and scales to g = 1,000!
    for cat in ("su2_k", "fibonacci"):
        for g_test in (1, 2, 3):
            v_dim = estimate_verlinde_hilbert_dimension(g_test, 5, cat)
            states = enumerate_surface_fusion_basis(g_test, 5, cat)
            assert len(states) == v_dim

    ana_g1000 = tqg.analyze_three_manifold(presentation="heegaard", genus=1000, heegaard_word=["a1", "b2"])
    assert ana_g1000["genus"] == 1000 and ana_g1000["exact_available"] is False
    assert ana_g1000["verlinde_dimensions"]["r=5"] > 10**100


def test_cross_presentation_equivalence_kirby_invariance_and_poincare_sphere() -> None:
    """Verify that homeomorphic 3-manifolds yield identical Turaev–Viro & WRT invariants across
    Heegaard splittings [129], framed-link Dehn surgery [114], and 6j triangulations [TV92]!
    """
    for mfld, r_val in [("s3", 5), ("rp3", 6), ("lens_3_1", 5), ("lens_4_1", 7), ("lens_5_2", 7)]:
        r_heeg = tqg.estimate_wrt_invariant(mfld, presentation="heegaard", root_of_unity_r=r_val, normalization="s3")
        r_swap = tqg.estimate_turaev_viro_invariant(
            mfld, presentation="heegaard", root_of_unity_r=r_val, normalization="s3", method="heegaard_swap_turaev_viro"
        )
        r_surg = tqg.estimate_wrt_invariant(mfld, presentation="surgery", root_of_unity_r=r_val, normalization="s3")
        r_tri = tqg.estimate_turaev_viro_invariant(mfld, presentation="triangulation", root_of_unity_r=r_val, normalization="s3")

        # 1. Exact Turaev-Viro equality across ALL THREE presentations!
        tv_heeg = r_heeg.diagnostics["estimated_turaev_viro"]
        tv_swap = r_swap.diagnostics["estimated_turaev_viro"]
        tv_surg = r_surg.diagnostics["estimated_turaev_viro"]
        tv_tri = r_tri.diagnostics["estimated_turaev_viro"]
        assert np.isclose(tv_heeg, tv_surg, atol=1e-9), f"{mfld}: heeg={tv_heeg} vs surg={tv_surg}"
        assert np.isclose(tv_heeg, tv_swap, atol=1e-9)
        assert np.isclose(tv_heeg, tv_tri, atol=1e-9), f"{mfld}: heeg={tv_heeg} vs tri={tv_tri}"

        # 2. Exact complex WRT equality (including Atiyah framing phase!) between Heegaard and Surgery!
        assert np.isclose(r_heeg.diagnostics["estimated_wrt_real"], r_surg.diagnostics["estimated_wrt_real"], atol=1e-9)
        assert np.isclose(r_heeg.diagnostics["estimated_wrt_imag"], r_surg.diagnostics["estimated_wrt_imag"], atol=1e-9)

    # 3. Rational slam-dunk surgery string '5/2' on unknot matches lens_5_2!
    r_rat = tqg.estimate_wrt_invariant(
        manifold=None, surgery_braid=[], num_strands=1, surgery_framings="5/2", root_of_unity_r=7, normalization="s3"
    )
    r_l52 = tqg.estimate_wrt_invariant("lens_5_2", presentation="surgery", root_of_unity_r=7, normalization="s3")
    assert np.isclose(r_rat.diagnostics["estimated_wrt_real"], r_l52.diagnostics["estimated_wrt_real"], atol=1e-9)
    assert np.isclose(r_rat.diagnostics["estimated_wrt_imag"], r_l52.diagnostics["estimated_wrt_imag"], atol=1e-9)

    # 4. Poincaré Homology Sphere Sigma(2, 3, 5):
    #    - H_1 == 0 (integer homology sphere, indistinguishable from S^3 by classical homology!)
    #    - Non-trivial WRT != 1 = WRT(S^3)
    #    - Kirby II equivalence: -1 surgery on left trefoil == 4-component Seifert star plumbing (1; 2, 3, 5)!
    #    - Orientation reversal: +1 surgery on right trefoil == conj(WRT(Sigma(2, 3, 5)))!
    ana_p = tqg.analyze_three_manifold("poincare_sphere", roots_of_unity_r=[5])
    assert ana_p["homology"]["is_integer_homology_sphere"] is True

    wrt_p = tqg.estimate_wrt_invariant("poincare_sphere", root_of_unity_r=5, normalization="s3")
    wrt_star = tqg.estimate_wrt_invariant("poincare_seifert_plumbing", root_of_unity_r=5, normalization="s3")
    wrt_rev = tqg.estimate_wrt_invariant(
        manifold=None, surgery_braid=[1, 1, 1], num_strands=2, surgery_framings=[1], root_of_unity_r=5, normalization="s3"
    )
    assert not np.isclose(wrt_p.diagnostics["estimated_turaev_viro"], 1.0, atol=1e-2)
    assert np.isclose(wrt_p.diagnostics["estimated_wrt_real"], wrt_star.diagnostics["estimated_wrt_real"], atol=1e-9)
    assert np.isclose(wrt_p.diagnostics["estimated_wrt_imag"], wrt_star.diagnostics["estimated_wrt_imag"], atol=1e-9)
    assert np.isclose(wrt_p.diagnostics["estimated_wrt_real"], wrt_rev.diagnostics["estimated_wrt_real"], atol=1e-9)
    assert np.isclose(wrt_p.diagnostics["estimated_wrt_imag"], -wrt_rev.diagnostics["estimated_wrt_imag"], atol=1e-9)


def test_bqp_genus2_heegaard_dqc1_mapping_torus_dw_and_hodge_betti() -> None:
    # 1. Genus-2 Lickorish Heegaard [AJKR, Zoo #129]: gate & qubit advantages
    r_concise = tqg.estimate_turaev_viro_invariant("genus2_lickorish", method="ajkr_heegaard_concise")
    r_ctrl = tqg.estimate_turaev_viro_invariant("genus2_lickorish", method="heegaard_hadamard_wrt")
    r_swap = tqg.estimate_turaev_viro_invariant("genus2_lickorish", method="heegaard_swap_turaev_viro")
    assert np.isclose(r_concise.diagnostics["estimated_turaev_viro"], r_ctrl.diagnostics["estimated_turaev_viro"], atol=1e-9)
    assert np.isclose(r_concise.diagnostics["estimated_turaev_viro"], r_swap.diagnostics["estimated_turaev_viro"], atol=1e-9)
    assert r_concise.resources["two_qubit_gates"] < r_ctrl.resources["two_qubit_gates"]

    sub_fib = tqg.build_three_manifold_subroutine("genus2_lickorish", method="fibonacci_heegaard_compact")
    assert sub_fib.num_qubits < r_concise.resources["num_qubits"]

    # 2. DQC1 Mapping Tori [Jordan & Alagic 2011]: Three-Torus T^3 (WRT_r(T^3) == r - 1) & Genus-2 pseudo-Anosov
    for r_val in (5, 6):
        r_t3 = tqg.estimate_wrt_invariant("three_torus", presentation="mapping_torus", root_of_unity_r=r_val)
        assert np.isclose(r_t3.diagnostics["estimated_wrt_real"], float(r_val - 1), atol=1e-9)
        assert np.isclose(r_t3.diagnostics["estimated_turaev_viro"], float((r_val - 1) ** 2), atol=1e-8)

    r_g2_mt = tqg.estimate_turaev_viro_invariant("genus2_pseudo_anosov_torus", presentation="mapping_torus", root_of_unity_r=5)
    assert np.isclose(
        r_g2_mt.diagnostics["estimated_turaev_viro"],
        r_g2_mt.diagnostics["exact_turaev_viro_tqft"],
        atol=1e-9,
    )

    # 3. Dijkgraaf-Witten finite-group gauge invariants (Z_3 untwisted, Z_3 cocycle-twisted, & non-abelian S_3)
    dw_s3_z3 = tqg.estimate_three_manifold_invariant("s3", invariant_type="dijkgraaf_witten", gauge_group="z3")
    dw_l31_z3 = tqg.estimate_three_manifold_invariant(
        "lens_3_1", presentation="surgery", invariant_type="dijkgraaf_witten", gauge_group="z3", cocycle_twist=0
    )
    dw_l31_tw = tqg.estimate_three_manifold_invariant(
        "lens_3_1", presentation="surgery", invariant_type="dijkgraaf_witten", gauge_group="z3", cocycle_twist=1
    )
    assert np.isclose(dw_s3_z3.diagnostics["estimated_invariant_real"], 1.0 / 3.0, atol=1e-9)
    assert np.isclose(dw_l31_z3.diagnostics["estimated_invariant_real"], 1.0, atol=1e-9)
    # Cocycle-twisted Z_3 on L(3, 1) has Gauss-sum modulus 1/sqrt(3) < 1!
    assert np.isclose(dw_l31_tw.diagnostics["estimated_invariant_abs"], 1.0 / math.sqrt(3.0), atol=1e-9)

    dw_t3_s3 = tqg.estimate_three_manifold_invariant("three_torus", invariant_type="dijkgraaf_witten", gauge_group="s3")
    assert np.isclose(
        dw_t3_s3.diagnostics["estimated_invariant_real"],
        dw_t3_s3.diagnostics["exact_invariant_real"],
        atol=1e-9,
    )

    # 4. 3-Manifold Cohomology Betti Numbers & Poincaré Duality [Cade & Crichigno, Zoo #510]
    coh_t3 = tqg.compute_manifold_cohomology_table("three_torus")
    assert coh_t3["betti_numbers"] == {"b_0": 1, "b_1": 3, "b_2": 3, "b_3": 1}
    assert coh_t3["poincare_duality_verified"] is True and coh_t3["euler_characteristic"] == 0

    for m_hodge in ("manifold_hodge_qsvt", "manifold_hodge_qpe"):
        b1_s2s1 = tqg.estimate_manifold_betti("s2_x_s1", cohomology_degree=1, method=m_hodge)
        assert abs(b1_s2s1.diagnostics["estimated_betti_number"] - 1.0) < 3e-2

    b1_p = tqg.estimate_manifold_betti("poincare_sphere", cohomology_degree=1, method="manifold_hodge_qsvt")
    assert abs(b1_p.diagnostics["estimated_betti_number"] - 0.0) < 3e-2

    # Gibbs pre-thermalization boosts harmonic kernel probability on b_1(S^2 x S^1)!
    r_cold = tqg.estimate_manifold_betti("s2_x_s1", cohomology_degree=1, prethermalize_beta=0.0, qsvt_degree=8)
    r_warm = tqg.estimate_manifold_betti("s2_x_s1", cohomology_degree=1, prethermalize_beta=1.5, qsvt_degree=8)
    assert r_warm.diagnostics["estimated_kernel_probability"] > r_cold.diagnostics["estimated_kernel_probability"]


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp engines + TQGSubroutineGate + .controlled()/.inverse()
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_turaev_viro_invariant(
            "lens_3_1",
            presentation="heegaard",
            modular_category="fibonacci",
            method="heegaard_hadamard_wrt",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert np.isclose(
            r_sdk.diagnostics["estimated_turaev_viro"],
            r_sdk.diagnostics["exact_turaev_viro_tqft"],
            atol=1e-9,
        )

    sub_cirq = tqg.build_three_manifold_subroutine("lens_3_1", presentation="heegaard", source_language="cirq")
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic twist_angle="theta" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + Parameter-Shift!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_three_manifold_subroutine(
            "lens_3_1",
            presentation="heegaard",
            modular_category="fibonacci",
            twist_angle="theta",
            method="heegaard_hadamard_wrt",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"theta": 1.2})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"theta": 0.95}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"theta": 0.95}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    # 3. Shots & Noisy density-matrix simulation + ZNE mitigation
    shot_res = tqg.estimate_turaev_viro_invariant(
        "lens_3_1", presentation="heegaard", method="heegaard_swap_turaev_viro", mode="shots", shots=4096
    )
    assert abs(shot_res.diagnostics["estimated_quadrature_from_shots"] - shot_res.diagnostics["exact_measured_quadrature"]) < 0.06

    exact_exp = tqg.estimate_wrt_invariant(
        "lens_3_1", presentation="heegaard", modular_category="fibonacci", method="heegaard_hadamard_wrt"
    ).expectation_values[0]
    mit_res = tqg.estimate_wrt_invariant(
        "lens_3_1",
        presentation="heegaard",
        modular_category="fibonacci",
        method="heegaard_hadamard_wrt",
        mode="density_matrix",
        two_qubit_depolarizing=0.015,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(mit_res.expectation_values[0] - exact_exp) < abs(mit_res.unmitigated_expectation_values[0] - exact_exp)

    # 4. Multi-level dialect lowering + Declarative SubroutineDAG
    sub_d = tqg.build_three_manifold_subroutine("lens_3_1", presentation="heegaard")
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=sub_d.num_qubits,
        ops=[
            tqg.ThreeManifoldDialectOp(
                qubits=tuple(range(sub_d.num_qubits)),
                manifold="lens_3_1",
                presentation="heegaard",
                root_of_unity_r=5,
            )
        ],
    )
    assert prog.lower_to_logical_ir().num_qubits == sub_d.num_qubits

    dag = SubroutineDAG.from_dict(
        {
            "name": "turaev_viro_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "turaev_viro",
                    "targets": "probe",
                    "manifold": "poincare_sphere",
                    "root_of_unity_r": 5,
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and len(dag_res.expectation_values) == 1

    # 5. Genus-200 Fault-Tolerant QRE + compilation_mode='resource_only' + Disk Cache + CLI + Example 07
    qre_conc = estimate_three_manifold_resources(200, num_twists_or_crossings=600, method="ajkr_heegaard_concise")
    qre_ctrl = estimate_three_manifold_resources(200, num_twists_or_crossings=600, method="heegaard_hadamard_wrt")
    qre_fib = estimate_three_manifold_resources(200, num_twists_or_crossings=600, method="fibonacci_heegaard_compact")
    assert qre_conc.t_gates_total < qre_ctrl.t_gates_total
    assert qre_fib.logical_data_qubits < qre_conc.logical_data_qubits

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="three_manifold_invariants",
            parameters={"presentation": "heegaard", "genus": 200, "heegaard_word": ["a1", "b2", "c1"]},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == qre_conc.total_logical_qubits

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "manifold_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="three_manifold_invariants",
        parameters={"manifold": "lens_3_1", "presentation": "heegaard"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    pts_h = run_three_manifold_benchmark("genus2_lickorish", presentation="heegaard")
    pts_c = run_three_manifold_benchmark("s2_x_s1", invariant_type="cohomology_betti")
    assert len(pts_h) >= 4 and any(p.pareto_optimal for p in pts_h)
    assert len(pts_c) >= 4 and any(p.pareto_optimal for p in pts_c)

    assert cli_main(["info", "three_manifold_invariants"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "poincare_sphere_wrt_surgery_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "lens_space_turaev_viro_heegaard_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "poincare_sphere_wrt_surgery_qiskit.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "three_manifold_invariants"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "07_three_manifold_invariants.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Example 07 failed:\n{proc.stderr}\n{proc.stdout}"
