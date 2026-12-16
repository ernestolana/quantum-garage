"""Comprehensive mathematical, multi-SDK, compiler-OS, and CLI test suite for
*Class Group* (`class_group`).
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
from tqg.benchmark import render_subroutine_svg_card, run_class_group_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.core.operators import PauliHamiltonian
from tqg.dialects import ClassGroupDialectOp, MultiLevelDialectProgram
from tqg.telemetry import DriftAwareCompilationManager
from tqg.resource_estimation import estimate_class_group_resources
from tqg.workflows import SubroutineDAG
from tqg.zoo.catalog import ZooRegistry


def test_class_group_zoo_metadata_and_aliases() -> None:
    entry = ZooRegistry.get_entry("class_group")
    assert entry.slug == "class_group"
    assert entry.title == "Class Group"
    assert entry.category == "Algebraic and Number Theoretic Algorithms"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
    refs_joined = " ".join(entry.key_references)
    assert "[50]" in refs_joined and "Hallgren" in refs_joined
    assert "[329]" in refs_joined and "Biasse & Song" in refs_joined
    for alias in (
        "Class Group",
        "ideal_class_group",
        "hallgren_class_group",
        "biasse_song_class_group",
        "noncyclic_class_group",
    ):
        assert ZooRegistry.resolve_slug(alias) == "class_group"


def test_class_group_exact_theorems_and_edge_cases() -> None:
    # 1. Heegner PID: Delta = -163 -> h = 1, trivial class group {1}
    ana_pid = tqg.analyze_class_group("iq_disc_neg163_heegner_pid")
    ex_pid = ana_pid["exact_invariants"]
    assert ex_pid["class_number"] == 1
    assert ex_pid["invariant_factors"] == []
    assert ex_pid["structure_string"] == "{1}"

    # 2. Cyclic imaginary quadratic: Delta = -23 -> h = 3, Z/3Z; Delta = -39 -> h = 4, Z/4Z
    ana_23 = tqg.analyze_class_group("iq_disc_neg23_h3")
    assert ana_23["exact_invariants"]["class_number"] == 3
    assert ana_23["exact_invariants"]["invariant_factors"] == [3]
    assert ana_23["exact_invariants"]["is_cyclic"] is True

    ana_39 = tqg.analyze_class_group("iq_disc_neg39_h4_cyclic")
    assert ana_39["exact_invariants"]["class_number"] == 4
    assert ana_39["exact_invariants"]["invariant_factors"] == [4]
    assert ana_39["exact_invariants"]["is_cyclic"] is True

    # 3. Non-cyclic imaginary quadratic: Delta = -84 -> Z/2Z x Z/2Z (genus 2-rank = t-1 = 2)
    ana_84 = tqg.analyze_class_group("iq_disc_neg84_z2xz2")
    ex_84 = ana_84["exact_invariants"]
    assert ex_84["class_number"] == 4
    assert ex_84["invariant_factors"] == [2, 2]
    assert ex_84["is_cyclic"] is False
    assert ex_84["genus_2_rank"] == 2
    assert ex_84["snf_matches_exact"] is True

    # 4. Non-cyclic order 12: Delta = -255 -> Z/2Z x Z/6Z
    ana_255 = tqg.analyze_class_group("iq_disc_neg255_z2xz6")
    ex_255 = ana_255["exact_invariants"]
    assert ex_255["class_number"] == 12
    assert ex_255["invariant_factors"] == [2, 6]
    assert ex_255["is_cyclic"] is False
    assert ex_255["snf_matches_exact"] is True

    # 5. Gauss binary quadratic form composition group laws on Delta = -23
    forms = tqg.enumerate_reduced_binary_quadratic_forms(-23)
    ident = tqg.principal_binary_quadratic_form(-23)
    assert len(forms) == 3 and ident == (1, 1, 6)
    gen = (2, 1, 3)
    assert tqg.compute_form_order_exact(gen, -23) == 3
    assert tqg.power_binary_quadratic_form(gen, 3, -23) == ident
    inv_gen = tqg.power_binary_quadratic_form(gen, -1, -23)
    assert tqg.compose_binary_quadratic_forms(gen, inv_gen, -23) == ident

    # 6. Smith Normal Form on custom non-diagonal relation matrix for Z/2Z x Z/6Z
    snf_res = tqg.smith_normal_form_class_group([[6, 0], [0, 2], [6, 2]])
    assert snf_res["invariant_factors"] == [2, 6]
    assert snf_res["class_number"] == 12

    # 7. Real quadratic, cubic, cyclotomic, and cryptographic-scale scalable analysis
    assert tqg.analyze_class_group("rq_disc40_q_sqrt10_h2")["exact_invariants"]["class_number"] == 2
    assert tqg.analyze_class_group("cubic_q_cbrt7_h3")["exact_invariants"]["class_number"] == 3
    assert tqg.analyze_class_group("cyclotomic_q_zeta29_z2x3")["exact_invariants"]["invariant_factors"] == [2, 2, 2]
    ana_2048 = tqg.analyze_class_group("iq_vdf_2048bit")
    assert ana_2048["parametric_only"] is True
    assert ana_2048["complexity_profile"]["log2_superpolynomial_advantage"] > 0.0


def test_class_group_multi_sdk_parity_and_cirq_complex128() -> None:
    subs = {
        sdk: tqg.build_class_group_subroutine(
            "iq_disc_neg39_h4_cyclic",
            method="compiled_dyadic_class_group_circuit",
            source_language=sdk,
            qft_precision_qubits=3,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    ref_ir = subs["qiskit"].ir
    for sdk in ("cirq", "pennylane", "qrisp"):
        eq = tqg.verify_circuit_equivalence(ref_ir, subs[sdk].ir)
        assert eq.equivalent_up_to_global_phase, f"Parity mismatch for {sdk}: {eq}"

    # Direct Cirq simulation with explicit dtype=np.complex128
    cirq_circ = subs["cirq"].to_cirq_circuit()
    sim = cirq.Simulator(dtype=np.complex128)
    cirq_sv = sim.simulate(cirq_circ).final_state_vector
    tqg_sv = np.asarray(
        tqg.ExecutionEngine().execute(subs["qiskit"], tqg.TQGConfig(algorithm="class_group")).statevector,
        dtype=np.complex128,
    )
    fidelity = float(abs(np.vdot(cirq_sv, tqg_sv)) ** 2)
    assert fidelity == pytest.approx(1.0, abs=1e-10)


def test_class_group_synthesis_methods_gauss_noncyclic_clean_ancilla_dqc1() -> None:
    # 1. Hallgren HSP on Delta = -23 (h = 3)
    res_h = tqg.estimate_imaginary_quadratic_class_group("iq_disc_neg23_h3", method="hallgren_class_group_hsp")
    assert res_h.diagnostics["class_number"] == 3
    assert res_h.diagnostics["dominant_peak_probability"] > 0.25

    # 2. Gauss form order-finding QPE on Delta = -23 (order 3)
    res_g = tqg.estimate_class_group("iq_disc_neg23_h3", method="gauss_form_order_qpe", num_phase_qubits=3)
    assert res_g.diagnostics["generator_order"] == 3

    # 3. Non-cyclic 2-register HSP on Delta = -84 (Z/2Z x Z/2Z)
    res_nc = tqg.estimate_noncyclic_class_group("iq_disc_neg84_z2xz2")
    assert res_nc.diagnostics["invariant_factors"] == [2, 2]

    # 4. Biasse & Song arbitrary-degree S-unit HSP on Q(zeta_23)
    res_bs = tqg.estimate_arbitrary_degree_class_group("cyclotomic_q_zeta23_h3")
    assert res_bs.diagnostics["class_number"] == 3

    # 5. Kitaev clean-ancilla character QPE -> ancilla uncomputed cleanly to |0>
    sub_k = tqg.build_class_group_subroutine(
        "iq_disc_neg39_h4_cyclic",
        method="kitaev_class_character_qpe",
        num_phase_qubits=3,
    )
    assert sub_k.diagnostics["clean_ancilla_zero_probability"] == pytest.approx(1.0)
    sv_k = np.asarray(
        tqg.ExecutionEngine().execute(sub_k, tqg.TQGConfig(algorithm="class_group")).statevector,
        dtype=np.complex128,
    )
    # Last qubit is clean ancilla (LSB in big-endian -> even indices have ancilla == |0>)
    prob_anc0 = float(np.sum(np.abs(sv_k[0::2]) ** 2))
    assert prob_anc0 == pytest.approx(1.0, abs=1e-10)

    # 6. DQC1 trace witness
    sub_dqc1 = tqg.build_class_group_subroutine(
        "iq_disc_neg15_h2",
        method="dqc1_class_group_trace_witness",
    )
    res_d = tqg.ExecutionEngine().execute(sub_dqc1, tqg.TQGConfig(algorithm="class_group"))
    rho_d = np.asarray(res_d.density_matrix, dtype=np.complex128)
    exp_z0 = float(np.real(rho_d[0, 0] - rho_d[1, 1]))
    assert exp_z0 == pytest.approx(sub_dqc1.diagnostics["dqc1_expectation_z0"], abs=1e-10)


def test_class_group_controlled_and_inverse() -> None:
    sub = tqg.build_class_group_subroutine(
        "iq_disc_neg23_h3",
        method="semiclassical_class_interferometer",
        evaluation_angle=0.65,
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


def test_class_group_symbolic_qasm3_and_value_and_grad() -> None:
    theta = sp.Symbol("theta", real=True)
    sub = tqg.build_class_group_subroutine(
        "iq_disc_neg23_h3",
        method="semiclassical_class_interferometer",
        evaluation_angle=theta,
        source_language="pennylane",
    )
    assert sub.ir.is_parameterized
    qasm3 = sub.to_language("openqasm3")
    assert "OPENQASM 3.0" in qasm3 and "theta" in qasm3

    obs = PauliHamiltonian.from_any({"ZI": 1.0})
    th_val = 0.73
    phase_scale = float(sub.diagnostics["phase_scale"])
    expected_val = math.cos(th_val * phase_scale)
    expected_grad = -phase_scale * math.sin(th_val * phase_scale)

    v_adj, g_adj = tqg.value_and_grad(sub, obs, {"theta": th_val}, method="adjoint")
    v_ps, g_ps = tqg.value_and_grad(sub, obs, {"theta": th_val}, method="parameter_shift")
    assert v_adj == pytest.approx(expected_val, abs=1e-10)
    assert v_ps == pytest.approx(expected_val, abs=1e-10)
    assert float(g_adj[0]) == pytest.approx(expected_grad, abs=1e-10)
    assert float(g_ps[0]) == pytest.approx(expected_grad, abs=1e-10)


def test_class_group_shots_and_zne_mitigation() -> None:
    res = tqg.estimate_class_group(
        "iq_disc_neg23_h3",
        method="semiclassical_class_interferometer",
        evaluation_angle=0.5,
        mode="shots",
        shots=2048,
        zne_enabled=True,
    )
    assert res.counts is not None and sum(res.counts.values()) == 2048
    assert res.diagnostics["class_number"] == 3


def test_class_group_dialect_dag_qre_benchmark_cache_and_drift(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram -> logical IR & pulse schedule
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            ClassGroupDialectOp(
                qubits=(0, 1),
                instance="iq_disc_neg23_h3",
                evaluation_angle=0.5,
                method="semiclassical_class_interferometer",
            )
        ],
        name="class_group_dialect_test",
    )
    ir_logical = prog.lower_to_logical_ir()
    assert ir_logical.num_qubits == 2 and len(ir_logical.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 2. SubroutineDAG
    dag = SubroutineDAG(
        name="class_group_dag",
        registers={"cl": 3},
        stages=[
            {
                "type": "class_group",
                "targets": "cl",
                "instance": "iq_disc_neg39_h4_cyclic",
                "method": "compiled_dyadic_class_group_circuit",
            }
        ],
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 3

    # 3. High-scale QRE & resource_only mode
    rep_2048 = estimate_class_group_resources(
        "iq_vdf_2048bit",
        method="hallgren_class_group_hsp",
        error_budget=1e-6,
    )
    rep_arb = estimate_class_group_resources(
        "arbitrary_degree_deg16_512bit",
        method="biasse_song_s_unit_class_group_hsp",
        error_budget=1e-6,
    )
    assert rep_2048.total_logical_qubits > 2000
    assert rep_arb.toffoli_gates > 0
    sub_ro = tqg.build_class_group_subroutine(
        "iq_vdf_2048bit",
        method="hallgren_class_group_hsp",
        compilation_mode="resource_only",
    )
    assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 4. Pareto benchmark & SVG card
    pts = run_class_group_benchmark("iq_disc_neg23_h3")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    sub_card = tqg.build_class_group_subroutine("iq_disc_neg39_h4_cyclic", method="compiled_dyadic_class_group_circuit")
    svg = render_subroutine_svg_card(sub_card)
    assert "<svg" in svg and "class_group" in svg.lower()

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "tqg_cg_cache")
    cfg = tqg.TQGConfig(
        algorithm="class_group",
        name="cached_cg",
        parameters={"instance": "iq_disc_neg23_h3", "evaluation_angle": 0.4},
        hyperparameters={"method": "semiclassical_class_interferometer"},
    )
    c1 = tqg.compile_subroutine(cfg)
    cache.put("class_group_cached_key", c1)
    c2 = cache.get("class_group_cached_key", cfg)
    assert c2 is not None
    assert c1.to_language("openqasm2") == c2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_res, _meta = mgr.compile(cfg)
    assert comp_res is not None


def test_class_group_cli_and_example_script(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info", "class_group"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "Class Group" in out_info

    rc_bench = cli_main(["bench", "--algorithm", "class_group", "--json"])
    assert rc_bench == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert isinstance(bench_data, list) and len(bench_data) >= 4

    rc_launch = cli_main(["launch", "configs/class_group_hallgren_iq.yaml"])
    assert rc_launch == 0

    proc = subprocess.run(
        [sys.executable, "examples/class_group_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "Hallgren [50]" in proc.stdout and "Biasse-Song [329]" in proc.stdout
