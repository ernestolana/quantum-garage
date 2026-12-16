"""Comprehensive mathematical, multi-SDK, compiler-OS, and CLI test suite for
*Algebraically Structured Lattice Problems* (`structured_lattices` / `algebraically_structured_lattice_problems`).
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
from tqg.benchmark import render_subroutine_svg_card, run_structured_lattices_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.core.operators import PauliHamiltonian
from tqg.dialects import MultiLevelDialectProgram, StructuredLatticesDialectOp
from tqg.resource_estimation import estimate_structured_lattices_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG
from tqg.zoo.catalog import ZooRegistry


def test_structured_lattices_zoo_metadata_and_aliases() -> None:
    entry = ZooRegistry.get_entry("structured_lattices")
    assert entry.slug == "algebraically_structured_lattice_problems"
    assert entry.title == "Algebraically Structured Lattice Problems"
    assert entry.category == "Algebraic and Number Theoretic Algorithms"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
    refs_joined = " ".join(entry.key_references)
    for cite_tag in ("[596]", "[597]", "[329]", "[598]", "[599]", "[600]"):
        assert cite_tag in refs_joined
    assert "Cramer, Ducas, Peikert & Regev" in refs_joined
    assert "Cramer, Ducas & Wesolowski" in refs_joined
    assert "Biasse & Song" in refs_joined
    assert "Pellet-Mary, Hanrot & Stehle" in refs_joined
    assert "Ducas, Plancon & Wesolowski" in refs_joined
    assert "Bernard & Roux-Langlois" in refs_joined

    for alias in (
        "Algebraically Structured Lattice Problems",
        "structured_lattices",
        "structured_lattice",
        "ideal_lattices",
        "ideal_svp",
        "module_lattices",
        "module_svp",
        "cyclotomic_ideal_svp",
        "stickelberger_ideal_svp",
        "twisted_phs",
    ):
        assert ZooRegistry.resolve_slug(alias) == "algebraically_structured_lattice_problems"


def test_structured_lattices_exact_theorems_and_edge_cases() -> None:
    # 1. Prime-power cyclotomic Q(zeta_8) [CDPR16 #596]: covolume = 17 * 16 = 272, Babai CVP recovers g = 2 + zeta_8!
    ana_m8 = tqg.analyze_structured_lattices("cyc_m8_short_generator")
    ex_m8 = ana_m8["exact_invariants"]
    assert ex_m8["covolume"] == pytest.approx(272.0, abs=1e-7)
    assert ex_m8["covolume_identity_verified"] is True
    assert ex_m8["am_gm_and_minkowski_verified"] is True
    assert ex_m8["decoded_unit_exponents"] == [3]
    assert ex_m8["hidden_generator_recovered"] is True
    assert ex_m8["recovered_short_vector_norm"] == pytest.approx(math.sqrt(20.0), abs=1e-9)
    assert ex_m8["lambda1_exact"] == pytest.approx(math.sqrt(20.0), abs=1e-9)
    assert ex_m8["torsion_isometry_verified"] is True
    assert ex_m8["stickelberger_verified"] is True

    # 2. Prime cyclotomic Q(zeta_5): ||1 + zeta_5^2 + 2*zeta_5^3||_2 == sqrt(14) = lambda_1, covolume = 11 * sqrt(125)
    ex_m5 = tqg.analyze_structured_lattices("cyc_m5_prime_principal_svp")["exact_invariants"]
    assert ex_m5["covolume"] == pytest.approx(11.0 * math.sqrt(125.0), abs=1e-7)
    assert ex_m5["recovered_short_vector_norm"] == pytest.approx(math.sqrt(14.0), abs=1e-9)
    assert ex_m5["lambda1_exact"] == pytest.approx(math.sqrt(14.0), abs=1e-9)
    assert ex_m5["hidden_generator_recovered"] is True

    # 3. Rank-2 log-unit lattice in Q(zeta_9) (m = 9 = 3^2, degree n = 6, unit rank r = 2)
    ana_m9 = tqg.analyze_structured_lattices("cyc_m9_prime_power_svp")
    ex_m9 = ana_m9["exact_invariants"]
    assert ana_m9["unit_rank_r"] == 2
    assert ex_m9["decoded_unit_exponents"] == [2, -1]
    assert ex_m9["hidden_generator_recovered"] is True
    assert ex_m9["covolume_identity_verified"] is True

    # 4. Composite non-prime-power conductor m = 12 [CDW21 #597]: covolume = 13 * 12 = 156
    ex_m12 = tqg.analyze_structured_lattices("cyc_m12_composite_conductor_svp")["exact_invariants"]
    assert ex_m12["covolume"] == pytest.approx(156.0, abs=1e-7)
    assert ex_m12["hidden_generator_recovered"] is True
    assert ex_m12["stickelberger_verified"] is True

    # 5. Non-principal prime ideal p_2 = <2, w> in Q(sqrt(-15)) (h_K = 2): principalization p_2^2 = (2) hits exact lambda_1!
    ex_d15 = tqg.analyze_structured_lattices("iq_d15_nonprincipal_ideal_svp")["exact_invariants"]
    assert ex_d15["is_principal_ideal"] is False and ex_d15["class_number"] == 2
    assert ex_d15["covolume"] == pytest.approx(2.0 * math.sqrt(15.0), abs=1e-8)
    assert ex_d15["lambda1_exact"] == pytest.approx(math.sqrt(8.0), abs=1e-9)
    assert ex_d15["approximation_factor_achieved"] == pytest.approx(1.0, abs=1e-9)

    # 6. Twisted-PHS Ostrowski product formula [BR20 #600] on real quadratic Q(sqrt(13)) & non-Galois cubic Q(cbrt(2))
    ana_d13 = tqg.analyze_structured_lattices("rq_d13_twisted_phs_svp", twist_parameter=1.2)
    ex_d13 = ana_d13["exact_invariants"]
    assert ex_d13["ostrowski_product_formula_verified"] is True
    assert ana_d13["complexity_profile"]["twisted_phs_log2_approx_factor"] < ana_d13["complexity_profile"]["phs_log2_approx_factor"]

    ex_cubic = tqg.analyze_structured_lattices("cubic_cbrt2_phs_ideal_svp")["exact_invariants"]
    assert ex_cubic["covolume"] == pytest.approx(17.0 * math.sqrt(108.0), abs=1e-7)
    assert ex_cubic["ostrowski_product_formula_verified"] is True
    assert ex_cubic["hidden_generator_recovered"] is True

    # 7. Kummer's non-PID cyclotomic field Q(zeta_23) (h_23 = 3) Stickelberger ideal generators [CDW21 #597]
    ex_m23 = tqg.analyze_structured_lattices("cyc_m23_stickelberger_nonprincipal")["exact_invariants"]
    assert ex_m23["class_number"] == 3 and ex_m23["stickelberger_verified"] is True
    st_3 = tqg.compute_stickelberger_generators(23, multiplier_c=3)
    assert st_3["stickelberger_weight_identity_verified"] is True

    # 8. Rank-2 module lattices over Z[i] (4D) and Z[zeta_8] (8D): Steinitz covolume det(psi^k(M)) = N(M) * |Delta_K|^{k/2}
    ex_mod_zi = tqg.analyze_structured_lattices("module_rank2_zi_svp")["exact_invariants"]
    assert ex_mod_zi["lattice_dimension"] == 4
    assert ex_mod_zi["covolume"] == pytest.approx(40.0, abs=1e-7)
    assert ex_mod_zi["module_steinitz_covolume_verified"] is True

    ex_mod_c8 = tqg.analyze_structured_lattices("module_rank2_cyc8_svp")["exact_invariants"]
    assert ex_mod_c8["lattice_dimension"] == 8
    assert ex_mod_c8["covolume"] == pytest.approx(17.0 * 256.0, abs=1e-6)
    assert ex_mod_c8["module_steinitz_covolume_verified"] is True

    # 9. Degenerate unit-rank r = 0 edge case: Gaussian integers Z[i]
    ana_zi = tqg.analyze_structured_lattices("degenerate_trivial_unit_lattice_zi")
    assert ana_zi["unit_rank_r"] == 0
    assert ana_zi["exact_invariants"]["lambda1_exact"] == pytest.approx(math.sqrt(10.0), abs=1e-9)

    # 10. Cryptographic & high-degree scalable parametric analysis (m=2048 -> 1024D, Kyber k=3 -> 768D)
    ana_fhe = tqg.analyze_structured_lattices("cyc_m2048_crypto_1024d")
    assert ana_fhe["parametric_only"] is True
    assert ana_fhe["complexity_profile"]["in_superpolynomial_quantum_regime"] is True
    assert ana_fhe["complexity_profile"]["log2_superpolynomial_advantage"] > 20.0

    ana_kyb = tqg.analyze_structured_lattices("module_lwe_kyber_k3_n256")
    assert ana_kyb["lattice_dimension"] == 768
    assert ana_kyb["complexity_profile"]["in_superpolynomial_quantum_regime"] is True


def test_structured_lattices_multi_sdk_parity_and_cirq_complex128() -> None:
    subs = {
        sdk: tqg.build_structured_lattices_subroutine(
            "cyc_m8_short_generator",
            method="compiled_dyadic_log_unit_circuit",
            source_language=sdk,
            qft_precision_qubits=3,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    ref_ir = subs["qiskit"].ir
    for sdk in ("cirq", "pennylane", "qrisp"):
        eq = tqg.verify_circuit_equivalence(ref_ir, subs[sdk].ir)
        assert eq.equivalent_up_to_global_phase, f"Parity mismatch for {sdk}: {eq}"

    cirq_circ = subs["cirq"].to_cirq_circuit()
    sim = cirq.Simulator(dtype=np.complex128)
    cirq_sv = sim.simulate(cirq_circ).final_state_vector
    tqg_sv = np.asarray(
        tqg.ExecutionEngine().execute(
            subs["qiskit"],
            tqg.TQGConfig(algorithm="algebraically_structured_lattice_problems"),
        ).statevector,
        dtype=np.complex128,
    )
    fidelity = float(abs(np.vdot(cirq_sv, tqg_sv)) ** 2)
    assert fidelity == pytest.approx(1.0, abs=1e-10)
    target_bin = int(subs["cirq"].diagnostics["dyadic_target_bin"])
    assert float(abs(cirq_sv[target_bin]) ** 2) == pytest.approx(1.0, abs=1e-10)


def test_structured_lattices_all_synthesis_methods_and_clean_ancilla() -> None:
    # 1. CDPR16 [596] cyclotomic short-generator HSP
    res_cdpr = tqg.estimate_cyclotomic_short_generator_svp("cyc_m8_short_generator", hsp_grid_qubits=2)
    assert res_cdpr.diagnostics["decoded_hsp_relation_slope"] == 3
    assert res_cdpr.diagnostics["hidden_generator_recovered"] is True
    assert res_cdpr.diagnostics["dominant_peak_probability"] == pytest.approx(1.0, abs=1e-9)

    # 2. CDW21 [597] Stickelberger class-relation HSP (composite m=12 and Kummer m=23)
    res_cdw = tqg.estimate_stickelberger_ideal_svp("cyc_m12_composite_conductor_svp", hsp_grid_qubits=2)
    assert res_cdw.diagnostics["phase_estimation_error"] == pytest.approx(0.0, abs=1e-9)

    res_m23 = tqg.estimate_structured_lattices(
        "cyc_m23_stickelberger_nonprincipal",
        method="cdw_stickelberger_ideal_svp_hsp",
    )
    assert res_m23.diagnostics["stickelberger_verified"] is True
    assert res_m23.diagnostics["decoded_hsp_relation_slope"] == 1

    # 3. Biasse & Song [329] S-unit lattice HSP
    res_bs = tqg.estimate_structured_lattices(
        "cubic_cbrt2_phs_ideal_svp",
        method="biasse_song_s_unit_lattice_hsp",
    )
    assert res_bs.diagnostics["ostrowski_product_formula_verified"] is True

    # 4. PHS19 [598] & Twisted-PHS [600] QPE + Module Steinitz filtration QPE
    res_phs = tqg.estimate_structured_lattices(
        "iq_d15_nonprincipal_ideal_svp",
        method="phs_preprocessed_ideal_svp_qpe",
        num_phase_qubits=4,
    )
    assert res_phs.diagnostics["phase_estimation_error"] < 0.08

    res_tw = tqg.estimate_phs_number_field_ideal_svp(
        "rq_d13_twisted_phs_svp",
        twist_parameter=1.25,
        num_phase_qubits=4,
    )
    assert res_tw.diagnostics["ostrowski_product_formula_verified"] is True
    assert res_tw.diagnostics["phase_estimation_error"] < 0.08

    res_mod = tqg.estimate_module_lattice_svp("module_rank2_zi_svp", num_phase_qubits=4)
    assert res_mod.diagnostics["module_steinitz_covolume_verified"] is True
    assert res_mod.diagnostics["phase_estimation_error"] < 0.08

    # 5. Kitaev clean-ancilla log-unit QPE -> workspace ancillas uncomputed cleanly to |00>!
    sub_k = tqg.build_structured_lattices_subroutine(
        "cyc_m8_short_generator",
        method="kitaev_clean_ancilla_log_unit_qpe",
        num_phase_qubits=3,
    )
    assert sub_k.diagnostics["clean_ancilla_zero_probability"] == pytest.approx(1.0)
    sv_k = np.asarray(
        tqg.ExecutionEngine().execute(
            sub_k,
            tqg.TQGConfig(algorithm="algebraically_structured_lattice_problems"),
        ).statevector,
        dtype=np.complex128,
    )
    n_anc = len(sub_k.ir.ancilla_contract.ancilla_qubits)
    stride = 1 << n_anc
    prob_anc0 = float(np.sum(np.abs(sv_k[0::stride]) ** 2))
    assert prob_anc0 == pytest.approx(1.0, abs=1e-10)

    # 6. DQC1 trace witness across SDKs
    for quad in ("real", "imag"):
        sub_dqc1 = tqg.build_structured_lattices_subroutine(
            "cyc_m8_short_generator",
            method="dqc1_ideal_theta_trace_witness",
            quadrature=quad,
            source_language="cirq",
        )
        res_d = tqg.ExecutionEngine().execute(
            sub_dqc1,
            tqg.TQGConfig(algorithm="algebraically_structured_lattice_problems"),
        )
        rho_d = np.asarray(res_d.density_matrix, dtype=np.complex128)
        exp_z0 = float(np.real(rho_d[0, 0] - rho_d[1, 1]))
        assert exp_z0 == pytest.approx(sub_dqc1.diagnostics["dqc1_expectation_z0"], abs=1e-10)


def test_structured_lattices_controlled_and_inverse() -> None:
    sub = tqg.build_structured_lattices_subroutine(
        "cyc_m8_short_generator",
        method="semiclassical_log_unit_interferometer",
        evaluation_angle=0.62,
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


def test_structured_lattices_symbolic_qasm3_and_value_and_grad() -> None:
    theta = sp.Symbol("theta", real=True)
    for quad in ("real", "imag"):
        sub = tqg.build_structured_lattices_subroutine(
            "cyc_m8_short_generator",
            method="semiclassical_log_unit_interferometer",
            evaluation_angle=theta,
            quadrature=quad,
            source_language="pennylane",
        )
        assert sub.ir.is_parameterized
        qasm3 = sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3 and "theta" in qasm3

        obs = PauliHamiltonian.from_any({"ZI": 1.0})
        th_val = 0.68
        phase_scale = float(sub.diagnostics["phase_scale"])
        if quad == "real":
            expected_val = math.cos(th_val * phase_scale)
            expected_grad = -phase_scale * math.sin(th_val * phase_scale)
        else:
            expected_val = math.sin(th_val * phase_scale)
            expected_grad = phase_scale * math.cos(th_val * phase_scale)

        v_adj, g_adj = tqg.value_and_grad(sub, obs, {"theta": th_val}, method="adjoint")
        v_ps, g_ps = tqg.value_and_grad(sub, obs, {"theta": th_val}, method="parameter_shift")
        assert v_adj == pytest.approx(expected_val, abs=1e-10)
        assert v_ps == pytest.approx(expected_val, abs=1e-10)
        assert float(g_adj[0]) == pytest.approx(expected_grad, abs=1e-10)
        assert float(g_ps[0]) == pytest.approx(expected_grad, abs=1e-10)


def test_structured_lattices_shots_and_zne_mitigation() -> None:
    res = tqg.estimate_structured_lattices(
        "cyc_m8_short_generator",
        method="semiclassical_log_unit_interferometer",
        evaluation_angle=0.5,
        mode="shots",
        shots=2048,
        zne_enabled=True,
    )
    assert res.counts is not None and sum(res.counts.values()) == 2048
    assert res.diagnostics["recovered_short_vector_norm"] == pytest.approx(math.sqrt(20.0), abs=1e-10)


def test_structured_lattices_dialect_dag_qre_benchmark_cache_and_drift(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram -> logical IR & pulse schedule
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            StructuredLatticesDialectOp(
                qubits=(0, 1),
                instance="cyc_m8_short_generator",
                evaluation_angle=0.5,
                method="semiclassical_log_unit_interferometer",
            )
        ],
        name="structured_lattices_dialect_test",
    )
    ir_logical = prog.lower_to_logical_ir()
    assert ir_logical.num_qubits == 2 and len(ir_logical.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 2. SubroutineDAG
    dag = SubroutineDAG(
        name="structured_lattices_dag",
        registers={"lat": 3},
        stages=[
            {
                "type": "structured_lattices",
                "targets": "lat",
                "instance": "cyc_m12_composite_conductor_svp",
                "method": "compiled_dyadic_log_unit_circuit",
            }
        ],
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 3

    # 3. High-scale QRE & resource_only mode across SDKs
    rep_1024 = estimate_structured_lattices_resources(
        "cyc_m2048_crypto_1024d",
        method="cdw_stickelberger_ideal_svp_hsp",
        error_budget=1e-6,
    )
    rep_mod = estimate_structured_lattices_resources(
        "module_lwe_kyber_k3_n256",
        method="module_to_ideal_filtration_qpe",
        error_budget=1e-6,
    )
    assert rep_1024.total_logical_qubits > 5000
    assert rep_mod.toffoli_gates > 0
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        sub_ro = tqg.build_structured_lattices_subroutine(
            "cyc_m2048_crypto_1024d",
            method="cdw_stickelberger_ideal_svp_hsp",
            source_language=sdk,
            compilation_mode="resource_only",
        )
        assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 4. Pareto benchmark & SVG card
    pts = run_structured_lattices_benchmark("cyc_m8_short_generator")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    sub_card = tqg.build_structured_lattices_subroutine(
        "cyc_m12_composite_conductor_svp",
        method="compiled_dyadic_log_unit_circuit",
    )
    svg = render_subroutine_svg_card(sub_card)
    assert "<svg" in svg and "algebraically_structured_lattice_problems" in svg.lower()

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "tqg_sl_cache")
    cfg = tqg.TQGConfig(
        algorithm="structured_lattices",
        name="cached_sl",
        parameters={"instance": "cyc_m8_short_generator", "evaluation_angle": 0.4},
        hyperparameters={"method": "semiclassical_log_unit_interferometer"},
    )
    c1 = tqg.compile_subroutine(cfg)
    cache.put("structured_lattices_cached_key", c1)
    c2 = cache.get("structured_lattices_cached_key", cfg)
    assert c2 is not None
    assert c1.to_language("openqasm2") == c2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_res, _meta = mgr.compile(cfg)
    assert comp_res is not None


def test_structured_lattices_cli_and_example_script(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info", "structured_lattices"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "Algebraically Structured Lattice Problems" in out_info

    rc_bench = cli_main(["bench", "--algorithm", "structured_lattices", "--json"])
    assert rc_bench == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert isinstance(bench_data, list) and len(bench_data) >= 4

    rc_launch_qk = cli_main(["launch", "configs/cdpr_structured_lattice_m8_qiskit.yaml"])
    assert rc_launch_qk == 0
    rc_launch_cq = cli_main(["launch", "configs/structured_lattices_dyadic_m12_cirq.yaml"])
    assert rc_launch_cq == 0

    proc = subprocess.run(
        [sys.executable, "examples/structured_lattices_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "CDW21 [597]" in proc.stdout and "Kummer Stickelberger Q(zeta_23)" in proc.stdout
