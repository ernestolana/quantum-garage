r"""Comprehensive verification & validation suite for *Factoring* (`factoring`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Algebraic and Number Theoretic Algorithms`),
   `Superpolynomial` speedup metadata, all aliases, all 13 cited Zoo references
   [82, 125, 431, 384, 271, 366, 386, 542, 252, 362, 248, 124, 254] plus Regev
   (`arXiv:2308.06572`), 64-bit Cunningham $2^{64}-1$ exact factorization, and cryptographic
   RSA-2048 / multi-prime post-quantum RSA superpolynomial speedup bounds.
2. Exact Shor Good-Base CRT Probability, Euclid Half-Order Splitting, Ekerå–Håstad Short-DLP
   Reduction, Grosshans Safe-Semiprime Odd-Order Identity, Parker–Plenio $\mathsf{DQC1}$ Trace
   Fixed-Point Theorem, LLL Lattice Reduction, and Classical Pre-Checks (parity, primality,
   perfect prime powers, lucky $\gcd(a, N) > 1$, and invalid input rejection).
3. All 10 Quantum Synthesis Strategies:
   - `shor_order_finding_qft` [Shor, Zoo #82, #125] on $N = 15, 21, 35$ & lucky-$\gcd$ inputs.
   - `kitaev_eigenstate_order_qpe` [Shor, Zoo #82; Kitaev 1995] with clean uncomputed ancillas.
   - `ekera_hastad_short_dlp_factoring` [Ekerå & Håstad, Zoo #384; Gidney & Ekerå, Zoo #431] without $\mathrm{ord}_N(g)$.
   - `grosshans_safe_semiprime_single_query` [Grosshans et al., Zoo #271] including odd-order $r = 15$ on $N = 77$.
   - `regev_multidimensional_gaussian_lattice` [Regev, `arXiv:2308.06572`] 2D Discrete Gaussian + LLL reduction.
   - `grover_elliptic_curve_ecm` [Bernstein et al., Zoo #366] GEECM on three-prime $N = 105 = 3 \times 5 \times 7$.
   - `bernstein_biasse_mosca_low_resource` [BBM, Zoo #386] smooth-relation Grover sieve + $\mathbb{F}_2$ nullspace.
   - `compiled_modular_involution_qpe` (zero-Toffoli `{X, H, RZ, CNOT}` CNOT fanout & dyadic QFT).
   - `parker_plenio_dqc1_order_trace` (One-Clean-Qubit $\mathsf{DQC1}$ trace $\gcd(a^\ell - 1, N)$).
   - `griffiths_niu_semiclassical_residue_witness` (2-qubit real & imaginary modular residue phase witness).
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `cirq.Simulator(dtype=np.complex128)`
   - `tqg.verify_circuit_equivalence`, `TQGSubroutineGate`, `.controlled()`, & `.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`mode="shots"`) & noisy density-matrix simulation with ZNE mitigation
   - `MultiLevelDialectProgram` (`lower_to_logical_ir` + `lower_to_pulse_schedule`), `SubroutineDAG`,
     Gidney–Ekerå [431] RSA-2048 QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     YAML CLI (`info`, `launch`, `export`, `bench`), and `examples/18_factoring.py`!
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
from tqg.algorithms.algebraic_number_theoretic.factoring import (
    build_public_modular_multiplication_unitary,
    compute_shor_good_base_probability,
    continued_fraction_convergents,
    detect_perfect_power_exact,
    factor_integer_exact,
    lll_reduce_basis,
)
from tqg.benchmark import render_subroutine_svg_card, run_factoring_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import DialectLevel, FactoringDialectOp, MultiLevelDialectProgram
from tqg.pulse_control import compile_ir_to_pulse_schedule
from tqg.resource_estimation import estimate_factoring_resources
from tqg.telemetry import CalibrationTelemetrySnapshot, DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_edge_cases_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "factoring" in slugs

    for alias in (
        "factoring",
        "integer_factorization",
        "prime_factorization",
        "shor_factoring",
        "order_finding",
        "ekera_hastad_factoring",
        "gidney_ekera_factoring",
        "safe_semiprime_factoring",
        "grover_ecm_factoring",
        "regev_factoring",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "factoring"
        assert entry.category == "Algebraic and Number Theoretic Algorithms"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("82", "125", "431", "384", "271", "366", "386", "542", "252", "362", "248", "124", "254"):
            assert f"[{cite_num}]" in refs_joined
        assert "2308.06572" in refs_joined

    # Exact Shor good-base probability vs exhaustive enumeration over (Z/NZ)*
    for n_chk in (15, 21, 45, 105):
        ana_n = tqg.analyze_factoring(n_chk)
        assert ana_n["product_identity_verified"] is True
        assert ana_n["shor_good_base_theorem_verified"] is True
        units = [a for a in range(1, n_chk) if math.gcd(a, n_chk) == 1]
        emp_good = sum(
            1
            for a in units
            for r in [next(k for k in range(1, n_chk + 1) if pow(a, k, n_chk) == 1)]
            if (r % 2 == 0 and pow(a, r // 2, n_chk) != n_chk - 1)
        ) / len(units)
        assert np.isclose(ana_n["shor_good_base_probability_exact"], emp_good, atol=1e-12)

    # Continued fractions, LLL basis reduction, and classical Shor pre-checks (even, prime, prime power)
    convs = continued_fraction_convergents(43, 64, max_denominator=15)
    assert (2, 3) in convs
    red = lll_reduce_basis(np.array([[1, 13], [0, 8]]))
    assert int(np.min(np.sum(red * red, axis=1))) == 8
    assert detect_perfect_power_exact(81) == (3, 4)
    assert factor_integer_exact(105) == [(3, 1), (5, 1), (7, 1)]

    # Edge cases: even composite (28), prime (17), prime power (49 = 7^2), lucky gcd, and invalid inputs
    res_even = tqg.estimate_factoring(28)
    assert res_even.diagnostics["estimated_factors"] == [2, 2, 7]
    assert res_even.diagnostics["classical_prereduction_applied"] == "even_parity"

    res_prime = tqg.estimate_factoring(17)
    assert res_prime.diagnostics["estimated_factors"] == [17]
    assert res_prime.diagnostics["classical_prereduction_applied"] == "prime"

    res_pp = tqg.estimate_factoring(49)
    assert res_pp.diagnostics["estimated_factors"] == [7, 7]
    assert res_pp.diagnostics["classical_prereduction_applied"] == "perfect_power"

    res_lucky = tqg.estimate_factoring(instance=None, integer_n=15, base_a=6, method="shor_order_finding_qft")
    assert res_lucky.diagnostics["estimated_factors"] == [3, 5]

    with pytest.raises(ValueError):
        tqg.analyze_factoring(1)
    with pytest.raises(ValueError):
        tqg.analyze_factoring(instance=None, integer_n=15, base_a=1)

    # High-scale 64-bit Cunningham 2^64 - 1 exact factorization & RSA-2048 / PQRSA-4096 complexity regimes
    ana_c64 = tqg.analyze_factoring("cunningham_2p64_minus1")
    assert ana_c64["exact_available"] is True
    assert ana_c64["prime_factors"] == [3, 5, 17, 257, 641, 65537, 6700417]
    assert ana_c64["product_identity_verified"] is True
    assert ana_c64["shor_good_base_probability_exact"] > 0.98

    ana_rsa2048 = tqg.analyze_factoring("rsa_2048")
    assert ana_rsa2048["complexity"]["in_superpolynomial_quantum_advantage_regime"] is True
    assert ana_rsa2048["complexity"]["ross_selinger_rz_t_count_with_factoring"] < ana_rsa2048["complexity"]["ross_selinger_rz_t_count_without_factoring"]

    ana_pqrsa = tqg.analyze_factoring("pqrsa_multiprime_4096_p24")
    assert ana_pqrsa["complexity"]["geecm_beats_shor_for_small_factor"] is True


def test_all_ten_factoring_synthesis_strategies() -> None:
    # Public modular multiplication operator unitarity & orbit verification
    op15 = build_public_modular_multiplication_unitary(15, 2)
    assert np.allclose(op15["u_c"].conj().T @ op15["u_c"], np.eye(16), atol=1e-12)
    assert op15["orbit_from_one"] == [1, 2, 4, 8]

    # 1. Shor [82, 125] Order-Finding QFT across N = 15, 21, 35
    for inst, expected in (
        ("shor_15_canonical", [3, 5]),
        ("shor_21_semiprime", [3, 7]),
        ("shor_35_semiprime", [5, 7]),
    ):
        r_sh = tqg.estimate_factoring(inst, method="shor_order_finding_qft")
        assert r_sh.diagnostics["estimated_factors"] == expected
        assert r_sh.diagnostics["factorization_verified"] is True

    # 2. Kitaev Clean-Ancilla Character QPE (clean ancilla zero probability == 1.0)
    r_kit = tqg.estimate_factoring("shor_21_semiprime", method="kitaev_eigenstate_order_qpe")
    assert r_kit.diagnostics["estimated_factors"] == [3, 7]
    assert r_kit.diagnostics.get("clean_ancilla_zero_probability", 0.0) > 0.999

    # 3. Ekera-Hastad [384] & Gidney-Ekera [431] Short-DLP RSA Factoring (without knowing ord_N(g))
    for eh_inst, expected in (("ekera_hastad_15", [3, 5]), ("ekera_hastad_33", [3, 11])):
        r_eh = tqg.estimate_rsa_factoring(eh_inst, method="ekera_hastad_short_dlp_factoring")
        assert r_eh.diagnostics["estimated_factors"] == expected
        assert r_eh.diagnostics["factorization_verified"] is True

    # 4. Grosshans-Lawson-Morain-Smith [271] Single-Query Safe Semiprime (including ODD order r = 15 on N = 77!)
    r_gr35 = tqg.estimate_safe_semiprime_factoring("grosshans_safe_35", method="grosshans_safe_semiprime_single_query")
    assert r_gr35.diagnostics["estimated_factors"] == [5, 7]
    r_gr77 = tqg.estimate_safe_semiprime_factoring("grosshans_safe_77", method="grosshans_safe_semiprime_single_query")
    assert r_gr77.diagnostics["estimated_factors"] == [7, 11]
    assert r_gr77.diagnostics["exact_multiplicative_order_r"] == 15  # odd order!

    # 5. Regev (arXiv:2308.06572) Multidimensional Discrete-Gaussian + LLL Lattice Factoring
    for reg_inst, expected in (("regev_lattice_35", [5, 7]), ("regev_lattice_15", [3, 5])):
        r_reg = tqg.estimate_regev_factoring(reg_inst, method="regev_multidimensional_gaussian_lattice")
        assert r_reg.diagnostics["estimated_factors"] == expected
        assert len(r_reg.diagnostics["relation_vector_z"]) == 2

    # 6. Bernstein et al. [366] Grover-Accelerated Elliptic Curve Factorization (GEECM)
    r_ecm = tqg.estimate_ecm_factoring("geecm_multiprime_105", method="grover_elliptic_curve_ecm")
    assert r_ecm.diagnostics["estimated_factors"] == [3, 5, 7]

    # 7. Bernstein-Biasse-Mosca [386] Sublinear-Qubit Smooth Sieve + GF(2) Congruence of Squares
    r_bbm = tqg.estimate_factoring("bbm_smooth_sieve_35", method="bernstein_biasse_mosca_low_resource")
    assert r_bbm.diagnostics["estimated_factors"] == [5, 7]

    # 8. Zero-Toffoli Compiled CNOT Modular Involution & Dyadic Order QPE
    r_inv = tqg.estimate_factoring("shor_15_involution_a4", method="compiled_modular_involution_qpe")
    assert r_inv.diagnostics["estimated_factors"] == [3, 5]
    assert r_inv.diagnostics["involution_cnot_compiled"] is True

    # 9. Parker-Plenio DQC1 Modular Fixed-Point GCD Trace: Tr(U_{2^2 mod 15}) - 1 == gcd(4 - 1, 15) == 3
    r_dqc1 = tqg.estimate_factoring("dqc1_gcd_trace_15", method="parker_plenio_dqc1_order_trace")
    assert r_dqc1.diagnostics["estimated_dqc1_gcd"] == 3
    assert r_dqc1.diagnostics["estimated_factors"] == [3, 5]
    assert np.isclose(r_dqc1.diagnostics["estimated_value_real"], 3.0, atol=1e-9)

    # 10. Griffiths-Niu Semiclassical Modular Residue Witness (real & imag quadratures)
    r_wit_re = tqg.estimate_factoring("residue_witness_mod21", method="griffiths_niu_semiclassical_residue_witness", quadrature="real")
    assert np.isclose(r_wit_re.diagnostics["estimated_residue_overlap"], 1.0, atol=1e-9)
    r_wit_im = tqg.estimate_factoring(
        instance=None,
        integer_n=15,
        base_a=2,
        trial_exponent=1,
        method="griffiths_niu_semiclassical_residue_witness",
        quadrature="imag",
    )
    assert np.isclose(r_wit_im.diagnostics["estimated_residue_overlap"], math.sin(2.0 * math.pi / 15.0), atol=1e-9)


def test_multi_sdk_parity_equivalence_controls_inverses_symbolic_autograd_and_zne() -> None:
    # 1. 4-SDK native compilation & circuit equivalence (Qiskit, Cirq, PennyLane, Qrisp)
    subs = {
        sdk: tqg.build_factoring_subroutine(
            "shor_15_involution_a4",
            method="compiled_modular_involution_qpe",
            source_language=sdk,
            target_language=sdk if sdk in ("qiskit", "cirq") else "qiskit",
            optimization_level=0,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    for sdk_other in ("cirq", "pennylane", "qrisp"):
        eq = tqg.verify_circuit_equivalence(subs["qiskit"].ir, subs[sdk_other].ir)
        assert eq.equivalent_up_to_global_phase is True, f"Equivalence mismatch between qiskit and {sdk_other}: {eq}"

    # Direct Cirq Simulator(dtype=np.complex128) + TQGSubroutineGate verification
    sub_cirq = subs["cirq"]
    qs_c = cirq.LineQubit.range(sub_cirq.num_qubits)
    gate_cirq = sub_cirq.to_cirq_gate()
    assert isinstance(gate_cirq, tqg.TQGSubroutineGate)
    sim_c = cirq.Simulator(dtype=np.complex128)
    sv_native = sim_c.simulate(sub_cirq.to_cirq_circuit()).final_state_vector
    sv_gate = sim_c.simulate(cirq.Circuit(gate_cirq.on(*qs_c))).final_state_vector
    assert abs(np.vdot(sv_native, sv_gate)) > 1.0 - 1e-10

    # End-to-end execution parity across Qiskit & Cirq
    r_q = tqg.estimate_factoring("shor_15_involution_a4", source_language="qiskit", target_language="qiskit")
    r_c = tqg.estimate_factoring("shor_15_involution_a4", source_language="cirq", target_language="cirq")
    r_pl = tqg.estimate_factoring("shor_15_involution_a4", source_language="pennylane", target_language="qiskit")
    r_qr = tqg.estimate_factoring("shor_15_involution_a4", source_language="qrisp", target_language="qiskit")
    assert r_q.diagnostics["estimated_factors"] == [3, 5]
    assert r_c.diagnostics["estimated_factors"] == [3, 5]
    assert r_pl.diagnostics["estimated_factors"] == [3, 5]
    assert r_qr.diagnostics["estimated_factors"] == [3, 5]

    # 2. .controlled() and .inverse() subroutine composition
    sub_wit = tqg.build_factoring_subroutine(
        "dqc1_gcd_trace_15",
        method="griffiths_niu_semiclassical_residue_witness",
    )
    ctrl_sub = sub_wit.controlled(num_ctrl_qubits=1)
    assert ctrl_sub.num_qubits == sub_wit.num_qubits + 1
    # Verify U * U^dag == I via Cirq Simulator(dtype=np.complex128)
    inv_sub = sub_wit.inverse()
    qs_2 = cirq.LineQubit.range(sub_wit.num_qubits)
    rt_circ = cirq.Circuit(sub_wit.to_cirq_circuit(qs_2), inv_sub.to_cirq_circuit(qs_2))
    sv_id = sim_c.simulate(rt_circ).final_state_vector
    assert abs(sv_id[0]) > 1.0 - 1e-12

    # 3. Symbolic SymPy evaluation_angle="theta", OpenQASM 3.0 export, & Adjoint vs Parameter-Shift gradients
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_factoring_subroutine(
            instance=None,
            integer_n=15,
            base_a=2,
            trial_exponent=2,
            evaluation_angle="theta",
            register_mode="full_register",
            method="griffiths_niu_semiclassical_residue_witness",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized is True and sym_sub.free_parameters == ("theta",)
        qasm3_str = sym_sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3_str and "theta" in qasm3_str

    theta_val = 0.7
    bound_sub = sym_sub.bind_parameters({"theta": theta_val})
    assert bound_sub.ir.is_parameterized is False

    v_adj, g_adj = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="adjoint")
    v_ps, g_ps = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="parameter_shift")
    omega_exact = 2.0 * math.pi * float(pow(2, 2, 15)) / 15.0
    assert np.isclose(v_adj, math.cos(omega_exact * theta_val), atol=1e-9)
    assert np.isclose(v_adj, v_ps, atol=1e-9)
    assert np.isclose(float(np.asarray(g_adj).ravel()[0]), -omega_exact * math.sin(omega_exact * theta_val), atol=1e-8)
    assert np.allclose(g_ps, g_adj, atol=1e-8)

    # 4. Finite-shot sampling (mode="shots") & noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_factoring(
        "shor_15_canonical",
        method="shor_order_finding_qft",
        mode="shots",
        shots=2048,
    )
    assert r_shots.diagnostics["estimated_factors"] == [3, 5]

    r_zne = tqg.estimate_factoring(
        "residue_witness_mod21",
        method="griffiths_niu_semiclassical_residue_witness",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    assert len(r_zne.expectation_values) == 1 and len(r_zne.unmitigated_expectation_values) == 1
    assert abs(r_zne.expectation_values[0] - 1.0) <= abs(r_zne.unmitigated_expectation_values[0] - 1.0) + 1e-6


def test_dialects_pulse_dag_qre_cache_telemetry_cli_and_example(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram (FactoringDialectOp -> Logical IR -> Pulse Schedule + defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        level=DialectLevel.ALGORITHMIC,
        ops=[FactoringDialectOp(qubits=(0, 1), instance="residue_witness_mod21")],
        name="factoring_dialect_test",
    )
    ir_low = prog.lower_to_logical_ir()
    assert ir_low.num_qubits == 2 and len(ir_low.instructions) >= 4
    pulse_sched = prog.lower_to_pulse_schedule()
    assert pulse_sched.total_duration_ns > 0.0 and "defcal" in pulse_sched.to_openqasm3_defcal()
    pulse_direct = compile_ir_to_pulse_schedule(ir_low)
    assert "defcal" in pulse_direct.to_openqasm3_defcal()

    # 2. SubroutineDAG multi-stage execution
    dag = SubroutineDAG.from_dict(
        {
            "name": "factoring_witness_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "factoring",
                    "targets": "probe",
                    "instance": "residue_witness_mod21",
                    "method": "griffiths_niu_semiclassical_residue_witness",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert np.isclose(dag_res.expectation_values[0], 1.0, atol=1e-9)

    # 3. High-scale QRE & compilation_mode="resource_only" at RSA-2048 & RSA-4096
    sub_ro = tqg.build_factoring_subroutine(
        "rsa_2048",
        method="ekera_hastad_short_dlp_factoring",
        compilation_mode="resource_only",
    )
    qre_dict = sub_ro.diagnostics["resource_estimate"]
    assert qre_dict["total_logical_qubits"] == 3 * 2048 + math.ceil(0.002 * 2048 * 11.0) + 16
    assert 5_000_000 <= qre_dict["physical_qubits_est"] <= 45_000_000

    qre_regev = estimate_factoring_resources("rsa_4096", method="regev_multidimensional_gaussian_lattice")
    qre_shor = estimate_factoring_resources("rsa_4096", method="shor_order_finding_qft")
    assert qre_regev.toffoli_gates < qre_shor.toffoli_gates

    qre_bbm = estimate_factoring_resources("rsa_4096", method="bernstein_biasse_mosca_low_resource")
    assert qre_bbm.total_logical_qubits < 1024  # sublinear O(n^{2/3}) logical qubits!

    # 4. Pareto benchmark & SVG resource card
    pts = run_factoring_benchmark("shor_15_canonical")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(tqg.build_factoring_subroutine("shor_15_involution_a4"))
    assert "<svg" in svg and "factoring" in svg

    # 5. SubroutineCache & DriftAwareCompilationManager
    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "fac_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="factoring",
        parameters={"instance": "shor_15_involution_a4"},
        hyperparameters={"method": "compiled_modular_involution_qpe"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    drift_mgr = DriftAwareCompilationManager(cache=SubroutineCache())
    snap_ok = CalibrationTelemetrySnapshot.from_hardware_snapshot("ibm_eagle_patch", epoch_id="ep1")
    _, st1 = drift_mgr.compile(cfg_cache, telemetry=snap_ok)
    assert st1["cache_hit"] is False
    _, st2 = drift_mgr.compile(cfg_cache, telemetry=snap_ok)
    assert st2["cache_hit"] is True
    bad_q = st1["physical_qubits"][0]
    snap_degraded = CalibrationTelemetrySnapshot(
        device_name=snap_ok.device_name,
        modality=snap_ok.modality,
        epoch_id="ep2",
        num_qubits=snap_ok.num_qubits,
        basis_gates=snap_ok.basis_gates,
        qubits={**snap_ok.qubits, bad_q: tqg.QubitCalibrationRecord(qubit=bad_q, t1_us=5.0, t2_us=4.0, readout_error=0.25)},
        couplers=snap_ok.couplers,
    )
    _, st3 = drift_mgr.compile(cfg_cache, telemetry=snap_degraded)
    assert st3["cache_invalidated"] is True and drift_mgr.recompilations_triggered == 1

    # 6. CLI commands (`info`, `launch`, `export`, `bench`) & `examples/18_factoring.py`
    assert cli_main(["info", "factoring"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "shor_factoring_15_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "factoring_involution_15_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "shor_factoring_15_qiskit.yaml"), "--format", "openqasm2"]) == 0
    assert cli_main(["bench", "--algorithm", "factoring", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "18_factoring.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Example failed:\n{proc.stderr}\n{proc.stdout}"
    assert "RSA-2048 Gidney-Ekera QRE" in proc.stdout
