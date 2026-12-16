r"""Comprehensive verification & validation suite for *Discrete-log* (`discrete_log`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Algebraic and Number Theoretic Algorithms`),
   `Superpolynomial` speedup metadata, all aliases, all seven cited Zoo references
   [82, 109, 14, 385, 432, 203, 204], $N = 2^{42} > 4.39 \times 10^{12}$ exact 2-adic
   lifting, and cryptographic NIST P-256 / MODP-2048 superpolynomial speedup bounds.
2. Exact Lagrange, Pohlig–Hellman CRT, Pontryagin Dual Annihilator, Hasse Elliptic-Curve,
   and Semigroup Idempotent / Banin–Tsaban Projection theorems + edge cases ($s = 0$, $s = 1$,
   non-coprime modular rejection, and singular Weierstrass curve rejection).
3. All 10 Quantum Synthesis Strategies:
   - `shor_bivariate_qft` [Shor, Zoo #82] on primitive, composite-modulus, and $s=0$ instances.
   - `kitaev_phase_kickback_qpe` [Shor, Zoo #82; Kitaev 1995] with clean uncomputed ancillas.
   - `ekera_short_dlp_asymmetric` [Ekerå, Zoo #385] recovering short $m$-bit $s$ without group order $r$.
   - `elliptic_curve_proos_zalka` [Proos & Zalka, Zoo #109; Roetteler et al., Zoo #432] on $E(\mathbb{F}_5), E(\mathbb{F}_7), E(\mathbb{F}_{11})$.
   - `semigroup_childs_ivanyos_hsp` [Childs & Ivanyos, Zoo #203] on periodic cycles, non-invertible tails, and $\rho$-maps.
   - `banin_tsaban_semigroup_reduction` [Banin & Tsaban, Zoo #204] via idempotent subgroup compression.
   - `boneh_lipton_hidden_linear_hsp` [Boneh & Lipton, Zoo #14] achieving 100% annihilator mass on $\mathbb{Z}_5 \times \mathbb{Z}_5$.
   - `pohlig_hellman_dyadic_lifting` (zero-Toffoli elementary `{H, RZ, CNOT}` Fourier lifting).
   - `griffiths_niu_semiclassical_interferometer` (2-qubit real & imaginary character phase witness).
   - `character_amplitude_estimation_qae` [Brassard et al., Zoo #18] Heisenberg precision convergence.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `cirq.Simulator(dtype=np.complex128)`
   - `tqg.verify_circuit_equivalence`, `TQGSubroutineGate`, `.controlled()`, & `.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`mode="shots"`) & noisy density-matrix simulation with ZNE mitigation
   - `MultiLevelDialectProgram` (`lower_to_logical_ir` + `lower_to_pulse_schedule`), `SubroutineDAG`,
     Roetteler et al. [432] NIST P-256 QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     YAML CLI (`info`, `launch`, `export`, `bench`), and `examples/17_discrete_log.py`!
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
from tqg.algorithms.algebraic_number_theoretic.discrete_log import (
    analyze_semigroup_orbit,
    build_group_multiplication_unitaries,
    ec_point_add,
    ec_scalar_mul,
    ekera_short_dlp_lattice_recover,
    pohlig_hellman_2adic_discrete_log,
)
from tqg.benchmark import render_subroutine_svg_card, run_discrete_log_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache
from tqg.cli import main as cli_main
from tqg.resource_estimation import estimate_discrete_log_resources
from tqg.telemetry import CalibrationTelemetrySnapshot, DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_edge_cases_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "discrete_log" in slugs

    for alias in (
        "discrete_log",
        "discrete_logarithm",
        "shor_discrete_log",
        "elliptic_curve_dlp",
        "ecdlp",
        "short_discrete_log",
        "ekera_short_dlp",
        "semigroup_dlp",
        "boneh_lipton",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "discrete_log"
        assert entry.category == "Algebraic and Number Theoretic Algorithms"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("82", "109", "14", "385", "432", "203", "204"):
            assert f"[{cite_num}]" in refs_joined

    # Modular & Pohlig-Hellman CRT & Pontryagin dual theorems
    ana_m7 = tqg.analyze_discrete_log("shor_mod7_primitive")
    assert ana_m7["discrete_log_s"] == 4 and ana_m7["group_order_r"] == 6
    assert ana_m7["lagrange_order_verified"] is True
    assert ana_m7["power_identity_verified"] is True
    assert ana_m7["pohlig_hellman_crt_verified"] is True
    assert ana_m7["pontryagin_annihilator_verified"] is True

    # Elliptic-curve Hasse theorem & group law on prime-order E(F_11)
    ana_ec = tqg.analyze_discrete_log("ec_f11_prime_ord13")
    assert ana_ec["discrete_log_s"] == 7 and ana_ec["curve_cardinality"] == 13
    assert ana_ec["hasse_bound_verified"] is True
    assert ana_ec["lagrange_order_verified"] is True
    assert ec_point_add((2, 7), (2, 4), 1, 11) is None  # P + (-P) == O!

    # Semigroup idempotent & Banin-Tsaban projection theorem [Zoo #203, #204]
    orb_sg = analyze_semigroup_orbit(modulus_n=24, base_a=2, target_b=16)
    assert orb_sg["preperiod_mu"] == 3 and orb_sg["period_lambda"] == 2
    assert orb_sg["idempotent_element"] == 16 and orb_sg["idempotent_verified"] is True
    assert orb_sg["banin_tsaban_projection_verified"] is True

    # Edge cases: s = 0 (target_b = 1), s = 1 (target_b = base_a), non-coprime error, singular curve error
    ana_s0 = tqg.analyze_discrete_log(instance=None, modulus_n=11, base_a=2, target_b=1)
    assert ana_s0["discrete_log_s"] == 0
    ana_s1 = tqg.analyze_discrete_log(instance=None, modulus_n=11, base_a=2, target_b=2)
    assert ana_s1["discrete_log_s"] == 1

    with pytest.raises(ValueError):
        tqg.analyze_discrete_log(instance=None, problem_type="modular_dlp", modulus_n=12, base_a=2, target_b=4)
    with pytest.raises(ValueError):
        tqg.analyze_discrete_log(
            instance=None, problem_type="elliptic_curve_dlp", curve_p=5, curve_a=0, curve_b=0, base_point=(0, 0)
        )

    # High-scale O(q^2) 2-adic discrete log at N = 2^42 > 4.39e12 & NIST P-256 superpolynomial regime
    ana_2ad = tqg.analyze_discrete_log("dyadic_2adic_q40")
    assert ana_2ad["exact_available"] is True and ana_2ad["modulus_n"] == (1 << 42)
    assert ana_2ad["power_identity_verified"] is True
    assert pohlig_hellman_2adic_discrete_log(5, pow(5, 12345678901, 1 << 42), 40) == 12345678901

    ana_p256 = tqg.analyze_discrete_log("nist_p256")
    assert ana_p256["complexity"]["roetteler_et_al_ecdlp_qubits"] == 9 * 256 + 2 * 8 + 10
    assert ana_p256["complexity"]["in_superpolynomial_quantum_advantage_regime"] is True


def test_shor_kitaev_ekera_boneh_lipton_ecdlp_semigroup_and_qae_strategies() -> None:
    # 1. Public-key multiplication operators verify U_b == U_a^s without peeking at s
    grp_ops = build_group_multiplication_unitaries(
        tqg.algorithms.algebraic_number_theoretic.discrete_log.resolve_discrete_log_specification("shor_mod7_primitive")
    )
    assert np.allclose(np.linalg.matrix_power(grp_ops["u_a"], 4), grp_ops["u_b"], atol=1e-12)

    # 2. Shor [Zoo #82] Bivariate QFT on primitive, composite-modulus (Z/15Z)*, and s=0 edge case
    r_shor7 = tqg.estimate_discrete_log("shor_mod7_primitive", method="shor_bivariate_qft")
    assert r_shor7.diagnostics["estimated_discrete_log"] == 4

    r_shor15 = tqg.estimate_discrete_log("shor_mod15_composite", method="shor_bivariate_qft")
    assert r_shor15.diagnostics["estimated_discrete_log"] == 3

    r_shor_s0 = tqg.estimate_discrete_log(
        instance=None, modulus_n=5, base_a=2, target_b=1, method="shor_bivariate_qft"
    )
    assert r_shor_s0.diagnostics["estimated_discrete_log"] == 0

    # 3. Kitaev [Zoo #82] Single-Register Character QPE with clean ancilla uncomputation
    r_kit = tqg.estimate_discrete_log("shor_mod9_prime_power", method="kitaev_phase_kickback_qpe")
    assert r_kit.diagnostics["estimated_discrete_log"] == 5
    assert r_kit.diagnostics.get("clean_ancilla_zero_probability", 1.0) > 0.999

    # 4. Ekera [Zoo #385] Short-DLP Asymmetric QFT + 2D Lattice CVP (without knowing group order r!)
    r_ek = tqg.estimate_short_discrete_log("ekera_short_mod23_m3", method="ekera_short_dlp_asymmetric")
    assert r_ek.diagnostics["estimated_discrete_log"] == 5
    assert ekera_short_dlp_lattice_recover([(27, 8, 1.0)], short_bits_m=3, block_bits_l=4) in range(8)

    # 5. Proos-Zalka [Zoo #109] & Roetteler et al. [Zoo #432] Elliptic Curve DLP across F_5, F_7, F_11
    for ec_inst, expected_s in (
        ("ec_f5_weierstrass_ord9", 5),
        ("ec_f7_weierstrass_ord6", 4),
        ("ec_f11_prime_ord13", 7),
    ):
        r_ec = tqg.estimate_elliptic_curve_dlp(ec_inst, method="elliptic_curve_proos_zalka")
        assert r_ec.diagnostics["estimated_discrete_log"] == expected_s

    # 6. Childs & Ivanyos [Zoo #203] + Banin & Tsaban [Zoo #204] Semigroup DLP (cycle, tail, and rho-map)
    r_sg_ci_cyc = tqg.estimate_semigroup_dlp("semigroup_mod24_cycle", method="semigroup_childs_ivanyos_hsp")
    assert r_sg_ci_cyc.diagnostics["estimated_discrete_log"] == 4

    r_sg_ci_tail = tqg.estimate_semigroup_dlp("semigroup_mod24_tail", method="semigroup_childs_ivanyos_hsp")
    assert r_sg_ci_tail.diagnostics["estimated_discrete_log"] == 2
    assert r_sg_ci_tail.diagnostics["semigroup_tail_branch"] is True

    r_sg_bt_map = tqg.estimate_semigroup_dlp("semigroup_map_6_rho", method="banin_tsaban_semigroup_reduction")
    assert r_sg_bt_map.diagnostics["estimated_discrete_log"] == 5

    # 7. Boneh & Lipton [Zoo #14] Exact-Radix Hidden Linear HSP (zero spectral leakage: annihilator_mass == 1.0!)
    r_bl = tqg.estimate_discrete_log("boneh_lipton_hlf_r5", method="boneh_lipton_hidden_linear_hsp")
    assert r_bl.diagnostics["estimated_discrete_log"] == 3
    assert np.isclose(r_bl.diagnostics["annihilator_mass"], 1.0, atol=1e-10)

    # 8. Zero-Toffoli Pohlig-Hellman Dyadic Lifting & Griffiths-Niu Semiclassical Interferometer (real + imag)
    r_ph17 = tqg.estimate_discrete_log("shor_mod17_fermat", method="pohlig_hellman_dyadic_lifting")
    assert r_ph17.diagnostics["estimated_discrete_log"] == 4
    assert r_ph17.resources["gate_counts"].get("ccx", 0) == 0

    r_gn_re = tqg.estimate_discrete_log(
        "shor_mod7_primitive",
        problem_type="character_phase_witness",
        trial_exponent=3,
        quadrature="real",
        method="griffiths_niu_semiclassical_interferometer",
    )
    r_gn_im = tqg.estimate_discrete_log(
        "shor_mod7_primitive",
        problem_type="character_phase_witness",
        trial_exponent=3,
        quadrature="imag",
        method="griffiths_niu_semiclassical_interferometer",
    )
    assert np.isclose(r_gn_re.diagnostics["estimated_character_overlap"], math.cos(2.0 * math.pi / 6.0), atol=1e-10)
    assert np.isclose(r_gn_im.diagnostics["estimated_character_overlap"], math.sin(2.0 * math.pi / 6.0), atol=1e-10)

    # 9. Coherent Grover-QAE [Zoo #18]: 6 ancillas strictly improves or matches 2 ancillas
    r_qae2 = tqg.estimate_discrete_log("shor_mod7_primitive", method="character_amplitude_estimation_qae", qae_ancillas=2)
    r_qae6 = tqg.estimate_discrete_log("shor_mod7_primitive", method="character_amplitude_estimation_qae", qae_ancillas=6)
    assert abs(r_qae6.diagnostics["estimated_value_real"] - 4.0) <= abs(
        r_qae2.diagnostics["estimated_value_real"] - 4.0
    ) + 1e-9
    assert r_qae6.diagnostics["estimated_discrete_log"] == 4


def test_multi_sdk_equivalence_autograd_shots_zne_pulse_dag_qre_drift_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp parity + Cirq complex128 + verify_circuit_equivalence + .controlled()/.inverse()
    subs_by_sdk: dict[str, tqg.CompiledSubroutine] = {}
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        sub_s = tqg.build_discrete_log_subroutine(
            "shor_mod5_dyadic",
            method="pohlig_hellman_dyadic_lifting",
            source_language=sdk,
        )
        subs_by_sdk[sdk] = sub_s
        r_sdk = tqg.estimate_discrete_log(
            "shor_mod5_dyadic",
            method="pohlig_hellman_dyadic_lifting",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert r_sdk.diagnostics["estimated_discrete_log"] == 3

    eq_rep = tqg.verify_circuit_equivalence(subs_by_sdk["qiskit"].ir, subs_by_sdk["cirq"].ir)
    assert eq_rep.equivalent_up_to_global_phase is True

    sub_cirq = subs_by_sdk["cirq"]
    c_qs = cirq.LineQubit.range(sub_cirq.num_qubits)
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*c_qs))
    sv_c128 = cirq.Simulator(dtype=np.complex128).simulate(c_circ, qubit_order=c_qs).final_state_vector
    assert np.isclose(abs(sv_c128[3]) ** 2, 1.0, atol=1e-12)
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic evaluation_angle="theta" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + value_and_grad (adjoint vs parameter_shift)!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_discrete_log_subroutine(
            "shor_mod7_primitive",
            evaluation_angle="theta",
            register_mode="full_register",
            method="griffiths_niu_semiclassical_interferometer",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"theta": 0.35})
        assert not bound.ir.is_parameterized

    val_adj, grad_adj = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": 0.35}, method="adjoint")
    val_ps, grad_ps = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": 0.35}, method="parameter_shift")
    assert np.isclose(val_adj, val_ps, atol=1e-9)
    assert np.allclose(grad_adj, grad_ps, atol=1e-8)

    # 3. Finite-shot sampling & Noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_discrete_log(
        "shor_mod7_primitive",
        method="shor_bivariate_qft",
        mode="shots",
        shots=4096,
    )
    assert r_shots.diagnostics["estimated_discrete_log"] == 4

    r_zne = tqg.estimate_discrete_log(
        "character_witness_mod7",
        method="griffiths_niu_semiclassical_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.025,
        zne_enabled=True,
    )
    assert r_zne.unmitigated_expectation_values is not None
    assert abs(r_zne.expectation_values[0] - 1.0) <= abs(r_zne.unmitigated_expectation_values[0] - 1.0) + 1e-6

    # 4. MultiLevelDialectProgram (lower_to_logical_ir + lower_to_pulse_schedule) & SubroutineDAG
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=2,
        name="dl_dialect_pulse_test",
        ops=[
            tqg.DiscreteLogDialectOp(
                qubits=(0, 1),
                instance="character_witness_mod7",
                method="griffiths_niu_semiclassical_interferometer",
            )
        ],
    )
    gate_ir = prog.lower_to_logical_ir()
    assert gate_ir.num_qubits == 2 and len(gate_ir.instructions) > 0
    pulse_sched = prog.lower_to_pulse_schedule()
    assert pulse_sched.total_duration_ns > 0.0 and "defcal" in pulse_sched.to_openqasm3_defcal()

    dag = SubroutineDAG.from_dict(
        {
            "name": "discrete_log_witness_pipeline",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "discrete_log",
                    "targets": "probe",
                    "instance": "character_witness_mod7",
                    "method": "griffiths_niu_semiclassical_interferometer",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and np.isclose(dag_res.expectation_values[0], 1.0, atol=1e-9)

    # 5. High-Scale Fault-Tolerant QRE (NIST P-256 [432], MODP-2048 [82], Ekera [385]) & resource_only mode
    qre_p256 = estimate_discrete_log_resources("nist_p256", method="elliptic_curve_proos_zalka")
    assert qre_p256.total_logical_qubits == 9 * 256 + 2 * 8 + 10
    assert qre_p256.toffoli_gates == 448 * (256 ** 3) * 8 + 4090 * (256 ** 3)
    assert qre_p256.surface_code_distance >= 15

    qre_ek = estimate_discrete_log_resources("ekera_short_n2048_m256", method="ekera_short_dlp_asymmetric")
    qre_sh = estimate_discrete_log_resources("modp_dh_2048", method="shor_bivariate_qft")
    assert qre_ek.toffoli_gates < qre_sh.toffoli_gates

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="discrete_log",
            parameters={"instance": "nist_p256"},
            hyperparameters={"method": "elliptic_curve_proos_zalka"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == 2330

    # 6. SubroutineCache & DriftAwareCompilationManager
    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "dl_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="discrete_log",
        parameters={"instance": "shor_mod5_dyadic"},
        hyperparameters={"method": "pohlig_hellman_dyadic_lifting"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits == 2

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

    # 7. Pareto Benchmark, SVG Card, CLI (`info`, `launch`, `export --format qir`, `bench`), & Example 17
    pts = run_discrete_log_benchmark("shor_mod7_primitive")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(s1)
    assert "<svg" in svg

    assert cli_main(["info", "discrete_log"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "shor_discrete_log_mod7_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "discrete_log_dyadic_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "discrete_log_dyadic_cirq.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "discrete_log"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "17_discrete_log.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NIST P-256 ECDLP QRE" in proc.stdout
