"""Comprehensive mathematical, multi-SDK, compiler-OS, and CLI test suite for
*Gauss Sums* (`gauss_sums`).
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
from tqg.benchmark import render_subroutine_svg_card, run_gauss_sums_benchmark
from tqg.cache import SubroutineCache
from tqg.cli import main as cli_main
from tqg.core.operators import PauliHamiltonian
from tqg.dialects import GaussSumsDialectOp, MultiLevelDialectProgram
from tqg.resource_estimation import estimate_gauss_sums_resources
from tqg.telemetry import DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG
from tqg.zoo.catalog import ZooRegistry


def test_gauss_sums_zoo_metadata_and_aliases() -> None:
    entry = ZooRegistry.get_entry("gauss_sums")
    assert entry.slug == "gauss_sums"
    assert entry.title == "Gauss Sums"
    assert entry.category == "Algebraic and Number Theoretic Algorithms"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
    refs_joined = " ".join(entry.key_references)
    assert "[90]" in refs_joined and "van Dam & Seroussi" in refs_joined
    assert "[47]" in refs_joined and "Geraci & Lidar" in refs_joined
    assert "[620]" in refs_joined and "[621]" in refs_joined and "Tal" in refs_joined
    for alias in (
        "Gauss Sums",
        "gauss_sum",
        "finite_field_gauss_sum",
        "finite_ring_gauss_sum",
        "vandam_seroussi_gauss_sum",
        "jacobi_sum",
        "modular_factorial_gauss_sum",
    ):
        assert ZooRegistry.resolve_slug(alias) == "gauss_sums"


def test_gauss_sums_exact_theorems_and_edge_cases() -> None:
    # 1. Prime field Weil |G| = sqrt(p), shift & reflection laws, and Gauss quadratic sign theorem
    ana_f5 = tqg.analyze_gauss_sums("f5_quartic_primitive")
    ex_f5 = ana_f5["exact_invariants"]
    assert ex_f5["gauss_sum_magnitude"] == pytest.approx(math.sqrt(5.0), abs=1e-11)
    assert ex_f5["weil_sqrt_q_magnitude_verified"] is True
    assert ex_f5["multiplicative_shift_verified"] is True
    assert ex_f5["reflection_identity_verified"] is True

    ana_f5_q = tqg.analyze_gauss_sums("f5_quadratic_legendre")["exact_invariants"]
    assert ana_f5_q["gauss_sum_real"] == pytest.approx(math.sqrt(5.0), abs=1e-11)
    assert ana_f5_q["gauss_sum_imag"] == pytest.approx(0.0, abs=1e-11)
    assert ana_f5_q["quadratic_gauss_sign_verified"] is True

    ana_f7_q = tqg.analyze_gauss_sums("f7_quadratic_imaginary")["exact_invariants"]
    assert ana_f7_q["gauss_sum_real"] == pytest.approx(0.0, abs=1e-11)
    assert ana_f7_q["gauss_sum_imag"] == pytest.approx(math.sqrt(7.0), abs=1e-11)
    assert ana_f7_q["quadratic_gauss_sign_verified"] is True

    # 2. Extension fields F_{2^r} (non-cyclic additive group) & Davenport-Hasse lift over F_9
    ana_gf8 = tqg.analyze_gauss_sums("gf8_extension_septic")["exact_invariants"]
    assert ana_gf8["gauss_sum_magnitude"] == pytest.approx(math.sqrt(8.0), abs=1e-11)
    tr_net = tqg.build_binary_extension_trace_cnot_network(3, [1, 1, 0, 1])
    assert np.array_equal((tr_net["trace_matrix"] @ tr_net["trace_inverse_matrix"]) % 2, np.eye(3, dtype=int))

    ana_gf9 = tqg.analyze_gauss_sums("gf9_davenport_hasse_lifted")["exact_invariants"]
    assert ana_gf9["gauss_sum_real"] == pytest.approx(3.0, abs=1e-11)
    assert ana_gf9["gauss_sum_imag"] == pytest.approx(0.0, abs=1e-11)
    assert ana_gf9["davenport_hasse_verified"] is True

    # 3. Finite-ring unit Gauss sums: non-cyclic Z/8Z, primitive & imprimitive Z/9Z, CRT Z/12Z, Ramanujan Z/15Z
    ex_z8 = tqg.analyze_gauss_sums("ring_z8_primitive_even")["exact_invariants"]
    assert ex_z8["unit_group_is_cyclic"] is False
    assert ex_z8["gauss_sum_real"] == pytest.approx(math.sqrt(8.0), abs=1e-11)

    ex_z9_prim = tqg.analyze_gauss_sums("ring_z9_primitive_sextic")["exact_invariants"]
    assert ex_z9_prim["conductor"] == 9 and ex_z9_prim["gauss_sum_magnitude"] == pytest.approx(3.0, abs=1e-11)

    ex_z9_imp = tqg.analyze_gauss_sums("ring_z9_imprimitive_zero")["exact_invariants"]
    assert ex_z9_imp["conductor"] == 3 and ex_z9_imp["is_primitive_character"] is False
    assert ex_z9_imp["gauss_sum_magnitude"] == pytest.approx(0.0, abs=1e-11)

    ex_z12 = tqg.analyze_gauss_sums("ring_z12_crt_primitive")["exact_invariants"]
    assert ex_z12["gauss_sum_magnitude"] == pytest.approx(math.sqrt(12.0), abs=1e-11)

    ex_z15 = tqg.analyze_gauss_sums("ring_z15_ramanujan_sum")["exact_invariants"]
    assert ex_z15["ramanujan_sum_c_n_a"] == -2
    assert ex_z15["gauss_sum_real"] == pytest.approx(-2.0, abs=1e-11)
    assert ex_z15["ramanujan_formula_verified"] is True

    # 4. Degenerate trivial additive character a=0 -> G == 0
    ex_deg = tqg.analyze_gauss_sums("degenerate_trivial_additive_f7")["exact_invariants"]
    assert ex_deg["gauss_sum_magnitude"] == pytest.approx(0.0, abs=1e-11)

    # 5. Reductions: DLP <=_P GaussSum [90], Geraci-Lidar Potts [47], Tal Jacobi Modular Factorials [620, 621]
    dlp_info = tqg.analyze_gauss_sums("dlp_via_gauss_f11")["exact_invariants"]["dlp_reduction"]
    assert dlp_info["recovered_discrete_log_s"] == 7 and dlp_info["dlp_verified"] is True

    potts_info = tqg.analyze_gauss_sums("potts_iccc_gf9_index2")["exact_invariants"]["potts_iccc"]
    assert potts_info["mceliece_gauss_weight_verified"] is True
    assert potts_info["potts_partition_function"] > 0.0

    tal_info = tqg.analyze_gauss_sums("tal_factorial_p13_d3")["exact_invariants"]["tal_modular_factorial"]
    assert tal_info["jacobi_congruence_verified"] is True
    assert tal_info["reconstructed_factorial_mod_p"] == (math.factorial(10) % 13) == 6
    assert tal_info["exact_factorial_mod_p_squared"] == (math.factorial(10) % 169) == 32

    # 6. Cryptographic & high-degree scalable parametric analysis
    ana_2048 = tqg.analyze_gauss_sums("fp_gauss_2048bit")
    assert ana_2048["parametric_only"] is True
    assert ana_2048["complexity_profile"]["log2_superpolynomial_advantage"] > 0.0
    ana_tal_512 = tqg.analyze_gauss_sums("tal_factorial_512bit")
    assert ana_tal_512["complexity_profile"]["breaks_sqrt_p_barrier"] is True


def test_gauss_sums_multi_sdk_parity_and_cirq_complex128() -> None:
    subs = {
        sdk: tqg.build_gauss_sums_subroutine(
            "f5_quartic_primitive",
            method="compiled_dyadic_gauss_circuit",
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
        tqg.ExecutionEngine().execute(subs["qiskit"], tqg.TQGConfig(algorithm="gauss_sums")).statevector,
        dtype=np.complex128,
    )
    fidelity = float(abs(np.vdot(cirq_sv, tqg_sv)) ** 2)
    assert fidelity == pytest.approx(1.0, abs=1e-10)


def test_gauss_sums_all_synthesis_methods_and_clean_ancilla() -> None:
    # 1. van Dam & Seroussi [90] QPE & Hadamard test (real + imag quadratures + degenerate/Ramanujan)
    res_qpe = tqg.estimate_gauss_sums("f5_quartic_primitive", method="vandam_seroussi_qpe", num_phase_qubits=4)
    assert res_qpe.diagnostics["phase_estimation_error"] < 0.08

    res_re = tqg.estimate_gauss_sums("f5_quartic_primitive", method="vandam_seroussi_hadamard_test", quadrature="real")
    res_im = tqg.estimate_gauss_sums("f5_quartic_primitive", method="vandam_seroussi_hadamard_test", quadrature="imag")
    assert res_re.diagnostics["decoded_quadrature_value"] == pytest.approx(res_re.diagnostics["gauss_sum_real"], abs=1e-9)
    assert res_im.diagnostics["decoded_quadrature_value"] == pytest.approx(res_im.diagnostics["gauss_sum_imag"], abs=1e-9)

    res_deg = tqg.estimate_gauss_sums("degenerate_trivial_additive_f7", method="vandam_seroussi_hadamard_test")
    assert res_deg.diagnostics["decoded_quadrature_value"] == pytest.approx(0.0, abs=1e-10)

    # 2. Binary extension F_{2^3} trace-dual H^3 + GL_3(F_2) CNOT QFT
    res_gf8 = tqg.estimate_gauss_sums("gf8_extension_septic", method="binary_extension_trace_fourier")
    assert res_gf8.diagnostics["decoded_quadrature_value"] == pytest.approx(res_gf8.diagnostics["gauss_sum_real"], abs=1e-9)

    # 3. Finite-ring unit Gauss sums (primitive Z/8Z, imprimitive zero Z/9Z, Ramanujan Z/15Z)
    res_z8 = tqg.estimate_finite_ring_gauss_sum("ring_z8_primitive_even", num_phase_qubits=4)
    assert res_z8.diagnostics["estimated_phase_radians"] == pytest.approx(0.0, abs=1e-9)

    res_z9_zero = tqg.estimate_finite_ring_gauss_sum("ring_z9_imprimitive_zero")
    assert res_z9_zero.diagnostics["decoded_quadrature_value"] == pytest.approx(0.0, abs=1e-10)

    res_z15_ram = tqg.estimate_finite_ring_gauss_sum("ring_z15_ramanujan_sum")
    assert res_z15_ram.diagnostics["decoded_quadrature_value"] == pytest.approx(-2.0, abs=1e-9)

    # 4. DLP <=_P GaussSum phase-shift QPE, Geraci-Lidar Potts, and Tal Jacobi factorial QPE
    res_dlp = tqg.estimate_dlp_via_gauss_sums("dlp_via_gauss_f11", num_phase_qubits=4)
    assert res_dlp.diagnostics["recovered_discrete_log_s"] == 7
    assert res_dlp.diagnostics["phase_estimation_error"] < 0.08

    res_potts = tqg.estimate_gauss_sums("potts_iccc_gf9_index2", method="potts_iccc_gauss_interferometer")
    assert res_potts.diagnostics["decoded_quadrature_value"] == pytest.approx(3.0, abs=1e-9)
    assert res_potts.diagnostics["potts_partition_function"] > 0.0

    res_tal = tqg.estimate_modular_factorial_gauss("tal_factorial_p13_d3", num_phase_qubits=4)
    assert res_tal.diagnostics["reconstructed_factorial_mod_p"] == 6
    assert res_tal.diagnostics["phase_estimation_error"] < 0.08

    # 5. Kitaev clean-ancilla character QPE -> finite-field character register uncomputed cleanly to |0...0>!
    sub_k = tqg.build_gauss_sums_subroutine(
        "f5_quartic_primitive",
        method="kitaev_clean_ancilla_gauss_qpe",
        num_phase_qubits=3,
    )
    assert sub_k.diagnostics["clean_ancilla_zero_probability"] == pytest.approx(1.0)
    sv_k = np.asarray(
        tqg.ExecutionEngine().execute(sub_k, tqg.TQGConfig(algorithm="gauss_sums")).statevector,
        dtype=np.complex128,
    )
    # System ancillas are the trailing q_sys = 3 qubits (LSBs in big-endian -> indices divisible by 8 have |000>_sys!)
    n_anc = len(sub_k.ir.ancilla_contract.ancilla_qubits)
    stride = 1 << n_anc
    prob_anc0 = float(np.sum(np.abs(sv_k[0::stride]) ** 2))
    assert prob_anc0 == pytest.approx(1.0, abs=1e-10)

    # 6. DQC1 trace witness
    sub_dqc1 = tqg.build_gauss_sums_subroutine("f5_quartic_primitive", method="dqc1_gauss_trace_witness")
    res_d = tqg.ExecutionEngine().execute(sub_dqc1, tqg.TQGConfig(algorithm="gauss_sums"))
    rho_d = np.asarray(res_d.density_matrix, dtype=np.complex128)
    exp_z0 = float(np.real(rho_d[0, 0] - rho_d[1, 1]))
    assert exp_z0 == pytest.approx(sub_dqc1.diagnostics["dqc1_expectation_z0"], abs=1e-10)


def test_gauss_sums_controlled_and_inverse() -> None:
    sub = tqg.build_gauss_sums_subroutine(
        "f5_quartic_primitive",
        method="semiclassical_gauss_interferometer",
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


def test_gauss_sums_symbolic_qasm3_and_value_and_grad() -> None:
    theta = sp.Symbol("theta", real=True)
    for quad in ("real", "imag"):
        sub = tqg.build_gauss_sums_subroutine(
            "f5_quartic_primitive",
            method="semiclassical_gauss_interferometer",
            evaluation_angle=theta,
            quadrature=quad,
            source_language="pennylane",
        )
        assert sub.ir.is_parameterized
        qasm3 = sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3 and "theta" in qasm3

        obs = PauliHamiltonian.from_any({"ZI": 1.0})
        th_val = 0.71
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


def test_gauss_sums_shots_and_zne_mitigation() -> None:
    res = tqg.estimate_gauss_sums(
        "f5_quartic_primitive",
        method="semiclassical_gauss_interferometer",
        evaluation_angle=0.5,
        mode="shots",
        shots=2048,
        zne_enabled=True,
    )
    assert res.counts is not None and sum(res.counts.values()) == 2048
    assert res.diagnostics["gauss_sum_magnitude"] == pytest.approx(math.sqrt(5.0), abs=1e-10)


def test_gauss_sums_dialect_dag_qre_benchmark_cache_and_drift(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram -> logical IR & pulse schedule
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            GaussSumsDialectOp(
                qubits=(0, 1),
                instance="f5_quartic_primitive",
                evaluation_angle=0.5,
                method="semiclassical_gauss_interferometer",
            )
        ],
        name="gauss_sums_dialect_test",
    )
    ir_logical = prog.lower_to_logical_ir()
    assert ir_logical.num_qubits == 2 and len(ir_logical.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert "defcal" in pulse_sched.to_openqasm3_defcal()

    # 2. SubroutineDAG
    dag = SubroutineDAG(
        name="gauss_sums_dag",
        registers={"gs": 3},
        stages=[
            {
                "type": "gauss_sums",
                "targets": "gs",
                "instance": "gf8_extension_septic",
                "method": "compiled_dyadic_gauss_circuit",
            }
        ],
    )
    dag_res = dag.run()
    assert dag_res.resources["num_qubits"] == 3

    # 3. High-scale QRE & resource_only mode
    rep_2048 = estimate_gauss_sums_resources(
        "fp_gauss_2048bit",
        method="vandam_seroussi_qpe",
        error_budget=1e-6,
    )
    rep_tal = estimate_gauss_sums_resources(
        "tal_factorial_512bit",
        method="tal_jacobi_factorial_qpe",
        error_budget=1e-6,
    )
    assert rep_2048.total_logical_qubits > 4000
    assert rep_tal.toffoli_gates > 0
    sub_ro = tqg.build_gauss_sums_subroutine(
        "fp_gauss_2048bit",
        method="vandam_seroussi_qpe",
        compilation_mode="resource_only",
    )
    assert sub_ro.ir.metadata["compilation_mode"] == "resource_only"

    # 4. Pareto benchmark & SVG card
    pts = run_gauss_sums_benchmark("f5_quartic_primitive")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    sub_card = tqg.build_gauss_sums_subroutine("gf8_extension_septic", method="compiled_dyadic_gauss_circuit")
    svg = render_subroutine_svg_card(sub_card)
    assert "<svg" in svg and "gauss_sums" in svg.lower()

    # 5. SubroutineCache & DriftAwareCompilationManager
    cache = SubroutineCache(disk_dir=tmp_path / "tqg_gs_cache")
    cfg = tqg.TQGConfig(
        algorithm="gauss_sums",
        name="cached_gs",
        parameters={"instance": "f5_quartic_primitive", "evaluation_angle": 0.4},
        hyperparameters={"method": "semiclassical_gauss_interferometer"},
    )
    c1 = tqg.compile_subroutine(cfg)
    cache.put("gauss_sums_cached_key", c1)
    c2 = cache.get("gauss_sums_cached_key", cfg)
    assert c2 is not None
    assert c1.to_language("openqasm2") == c2.to_language("openqasm2")

    mgr = DriftAwareCompilationManager()
    comp_res, _meta = mgr.compile(cfg)
    assert comp_res is not None


def test_gauss_sums_cli_and_example_script(capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info", "gauss_sums"])
    assert rc_info == 0
    out_info = capsys.readouterr().out
    assert "Gauss Sums" in out_info

    rc_bench = cli_main(["bench", "--algorithm", "gauss_sums", "--json"])
    assert rc_bench == 0
    bench_data = json.loads(capsys.readouterr().out)
    assert isinstance(bench_data, list) and len(bench_data) >= 4

    rc_launch_qk = cli_main(["launch", "configs/vandam_seroussi_gauss_f5_qiskit.yaml"])
    assert rc_launch_qk == 0
    rc_launch_cq = cli_main(["launch", "configs/gauss_sums_dyadic_gf8_cirq.yaml"])
    assert rc_launch_cq == 0

    proc = subprocess.run(
        [sys.executable, "examples/gauss_sums_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "van Dam-Seroussi [90]" in proc.stdout and "Tal [620]" in proc.stdout
