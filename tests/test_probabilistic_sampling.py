r"""Comprehensive verification & validation suite for *Probabilistic Sampling* (`probabilistic_sampling`).

Covers:
1. Quantum Algorithm Zoo catalog registration, `Superpolynomial` speedup metadata, aliases,
   cited Zoo references [473, 474, 475, 18, 122], Clements optical decomposition, and 500+ qubit /
   400-mode analytical scaling (`iqp_sparse_n500`, `boson_qft_m400_n20`, `log_concave_gaussian_d50_b12`).
2. Instantaneous Quantum Polynomial-Time (IQP) & Shepherd–Bremner X-Programs [Zoo #474, `arXiv:0809.0847`]:
   - Orthogonal-row cancellation, even-weight matroid cycle code $\ker_{\mathbb{F}_2}(P_s^T)$, and exact
     Simplex / Quadratic-Residue secret bias $\Pr[s \cdot y \equiv 0] = \cos^2(\pi/8) \approx 0.85355339$.
   - Sparse / degree-2 Ising IQP (`iqp_degree2_ising`, BMS16 `arXiv:1504.07999`) & PostIQP complex
     transition amplitude interferometer (`iqp_amplitude_interferometer`, real & imag quadratures).
3. Aaronson & Arkhipov Linear-Optical BosonSampling & Permanents [Zoo #473, `arXiv:1011.3245`]:
   - Hong–Ou–Mandel 2-boson destructive interference ($\mathrm{Perm}(U_{\mathrm{BS}}) = 0$, $P(1,1) = 0$).
   - Zero-post-selection symmetric-subspace 3-photon 4-mode QFT BosonSampling (`boson_sampling_fock`)
     reproducing all $\binom{4+3-1}{3} = 20$ Fock probabilities to machine precision.
   - Coherent complex permanent interferometer (`permanent_interferometer`) on Haar optical unitaries.
4. Random Circuit Sampling (RCS), Linear XEB & Aaronson–Ambainis Forrelation:
   - Brickwork RCS (`random_circuit_sampling`), uniform XEB baseline ($0.0$), depolarizing XEB scaling.
   - Bent-function Forrelation (`forrelation_fourier_sampling` & signed `forrelation_driving_interferometer`)
     across $\Phi = +1$, $\Phi = -1$, and unforrelated $\Phi = 0$.
5. Childs, Li, Liu, Wang & Zhang Log-Concave Sampling & Normalizing Constants [Zoo #475, `arXiv:2210.06539`]:
   - Geometric annealing schedule (`compute_log_concave_annealing_schedule`), separable Grover–Rudolph
     2Q-gate savings, exact phase-matched `quantum_mala_walk`, and coherent `log_concave_partition_qae` $Z_f$.
6. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `SymPy` `theta="theta"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift gradients
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `ProbabilisticSamplingDialectOp`,
     `SubroutineDAG`, high-scale Fault-Tolerant QRE, Disk Cache, YAML CLI (`info`, `launch`, `export`, `bench`),
     and `examples/12_probabilistic_sampling.py`!
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np

import tqg
from tqg.algorithms.approximation_simulation.probabilistic_sampling import (
    compute_linear_xeb,
    compute_log_concave_annealing_schedule,
    decompose_unitary_clements_beamsplitters,
    evaluate_shepherd_bremner_matroid_bias,
    ryser_permanent,
)
from tqg.benchmark import run_probabilistic_sampling_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_probabilistic_sampling_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_clements_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "probabilistic_sampling" in slugs

    for alias in (
        "probabilistic_sampling",
        "iqp_sampling",
        "iqp_x_program",
        "boson_sampling",
        "random_circuit_sampling",
        "quantum_supremacy_sampling",
        "forrelation",
        "log_concave_sampling",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "probabilistic_sampling"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("473", "474", "475", "18", "122"):
            assert f"[{cite_num}]" in refs_joined

    # Clements optical beam-splitter decomposition on 5x5 unitary (<= 10 Mach-Zehnder beam splitters)
    ana_bs = tqg.analyze_probabilistic_sampling("boson_haar_4m_2p")
    assert ana_bs["unitarity_verified"] is True
    assert ana_bs["clements_num_beamsplitters"] <= 6
    assert ana_bs["clements_reconstruction_error"] < 1e-12

    # Scalable analytical mode on 500-qubit IQP, 20-boson 400-mode BosonSampling, & 600-qubit Log-Concave
    ana_iqp500 = tqg.analyze_probabilistic_sampling("iqp_sparse_n500")
    assert ana_iqp500["exact_available"] is False and ana_iqp500["num_qubits"] == 500
    assert ana_iqp500["complexity"]["ph_collapse_level"] == 3

    ana_bs400 = tqg.analyze_probabilistic_sampling("boson_qft_m400_n20")
    assert ana_bs400["exact_available"] is False
    assert ana_bs400["num_modes"] == 400 and ana_bs400["num_bosons"] == 20
    assert ana_bs400["in_no_collision_regime"] is True

    ana_lc600 = tqg.analyze_probabilistic_sampling("log_concave_gaussian_d50_b12")
    assert ana_lc600["exact_available"] is False and ana_lc600["num_qubits"] == 600
    assert ana_lc600["annealing_schedule"]["num_annealing_stages"] > 5


def test_shepherd_bremner_iqp_matroid_bias_ising_and_postiqp_interferometer() -> None:
    # 1. Shepherd & Bremner [Zoo #474, arXiv:0809.0847] Verifiable X-Program: Pr[s.y == 0] == cos^2(pi/8)
    ana_sb = tqg.analyze_probabilistic_sampling("shepherd_bremner_qr_5")
    matroid = ana_sb["shepherd_bremner_matroid"]
    assert matroid["cancelled_orthogonal_rows"] == 3
    assert matroid["all_cycles_even_weight"] is True
    assert matroid["is_doubly_even_code"] is True
    assert matroid["matches_cos_sq_pi_8"] is True
    assert ana_sb["matroid_statevector_agreement"] is True

    r_sb = tqg.estimate_iqp_sampling("shepherd_bremner_qr_5")
    assert r_sb.diagnostics["total_variation_distance"] < 1e-12
    assert np.isclose(r_sb.diagnostics["estimated_secret_bias_prob_zero"], math.cos(math.pi / 8.0) ** 2, atol=1e-11)
    assert np.isclose(r_sb.diagnostics["estimated_secret_expected_z_parity"], 1.0 / math.sqrt(2.0), atol=1e-11)

    # Verify adding arbitrary extra rows orthogonal to s=[1,0,0] leaves <Z^s> == 1/sqrt(2) invariant!
    m_check = evaluate_shepherd_bremner_matroid_bias(
        [[1, 0, 0], [0, 1, 1], [0, 0, 1]], [1, 0, 0], theta=math.pi / 8.0
    )
    assert m_check["cancelled_orthogonal_rows"] == 2 and np.isclose(
        m_check["bias_prob_zero"], math.cos(math.pi / 8.0) ** 2, atol=1e-12
    )

    # 2. Degree-2 Ising IQP (`iqp_bms_k4`) & PostIQP complex amplitude interferometer
    r_k4 = tqg.estimate_iqp_sampling("iqp_bms_k4", target_language="cirq")
    assert r_k4.diagnostics["total_variation_distance"] < 1e-12

    r_amp_re = tqg.estimate_probabilistic_sampling(
        "iqp_bms_k4", target_bitstring="0110", method="iqp_amplitude_interferometer", quadrature="real"
    )
    r_amp_im = tqg.estimate_probabilistic_sampling(
        "iqp_bms_k4", target_bitstring="0110", method="iqp_amplitude_interferometer", quadrature="imag"
    )
    amp_c = complex(
        r_amp_re.diagnostics["estimated_target_amplitude_real"],
        r_amp_im.diagnostics["estimated_target_amplitude_imag"],
    )
    assert np.isclose(amp_c.real, r_amp_re.diagnostics["exact_target_amplitude_real"], atol=1e-10)
    assert np.isclose(amp_c.imag, r_amp_im.diagnostics["exact_target_amplitude_imag"], atol=1e-10)
    assert np.isclose(abs(amp_c) ** 2, r_amp_re.diagnostics["exact_target_probability"], atol=1e-10)


def test_aaronson_arkhipov_boson_sampling_hom_and_permanent_interferometer() -> None:
    # 1. Hong-Ou-Mandel 2-photon 50:50 beam splitter: Perm(U_BS) == 0 -> P(1,1) == 0, P(2,0) == P(0,2) == 0.5
    r_hom = tqg.estimate_boson_sampling("hong_ou_mandel_2")
    fock_hom = r_hom.diagnostics["estimated_fock_distribution"]
    assert r_hom.diagnostics["fock_total_variation_distance"] < 1e-12
    assert abs(fock_hom.get("1,1", 0.0)) < 1e-12
    assert np.isclose(fock_hom["2,0"], 0.5, atol=1e-11)
    assert np.isclose(fock_hom["0,2"], 0.5, atol=1e-11)

    # 2. 3-photon 4-mode QFT BosonSampling (zero post-selection on 6 qubits, 20 Fock configurations)
    r_qft = tqg.estimate_boson_sampling("boson_qft_4m_3p")
    assert r_qft.resources["num_qubits"] == 6
    assert r_qft.post_selection_probability == 1.0
    assert r_qft.diagnostics["fock_total_variation_distance"] < 1e-11

    # 3. Complex Haar permanent interferometer (`permanent_interferometer`) matching Ryser permanent
    r_perm_re = tqg.estimate_boson_sampling(
        "boson_haar_4m_2p", method="permanent_interferometer", quadrature="real"
    )
    r_perm_im = tqg.estimate_boson_sampling(
        "boson_haar_4m_2p", method="permanent_interferometer", quadrature="imag"
    )
    est_perm = complex(
        r_perm_re.diagnostics["estimated_permanent_real"],
        r_perm_im.diagnostics["estimated_permanent_imag"],
    )
    ex_perm = complex(
        r_perm_re.diagnostics["exact_permanent_real"],
        r_perm_re.diagnostics["exact_permanent_imag"],
    )
    assert np.isclose(est_perm, ex_perm, atol=1e-9)
    assert np.isclose(abs(est_perm) ** 2, r_perm_re.diagnostics["exact_target_fock_probability"], atol=1e-9)

    # Verify standalone Ryser permanent & Clements helper
    u_3 = np.array([[1, 1, 1], [1, np.exp(2j * math.pi / 3), np.exp(4j * math.pi / 3)], [1, np.exp(4j * math.pi / 3), np.exp(2j * math.pi / 3)]]) / math.sqrt(3.0)
    assert abs(ryser_permanent(u_3)) > 0.5
    clem = decompose_unitary_clements_beamsplitters(u_3)
    assert clem["reconstruction_frobenius_error"] < 1e-12


def test_rcs_linear_xeb_and_forrelation_signed_and_sampling() -> None:
    # 1. Brickwork Random Circuit Sampling & Linear XEB identities
    r_rcs = tqg.estimate_probabilistic_sampling("rcs_boixo_4_d6")
    assert r_rcs.diagnostics["total_variation_distance"] < 1e-12
    p_ideal = np.asarray(r_rcs.diagnostics["exact_probabilities"])
    assert abs(compute_linear_xeb(np.ones_like(p_ideal) / len(p_ideal), p_ideal)) < 1e-14
    assert r_rcs.diagnostics["linear_xeb"] > 0.25

    # 2. Aaronson-Ambainis Forrelation: bent (+1), anti-bent (-1), and unforrelated (0)
    r_f_yes = tqg.estimate_probabilistic_sampling("forrelation_bent_4", method="forrelation_fourier_sampling")
    assert np.isclose(r_f_yes.diagnostics["estimated_zero_probability"], 1.0, atol=1e-12)

    r_f_no = tqg.estimate_probabilistic_sampling("forrelation_unforrelated_4", method="forrelation_fourier_sampling")
    assert np.isclose(r_f_no.diagnostics["estimated_zero_probability"], 0.0, atol=1e-12)

    r_drv_pos = tqg.estimate_probabilistic_sampling("forrelation_bent_4", method="forrelation_driving_interferometer")
    r_drv_neg = tqg.estimate_probabilistic_sampling("forrelation_anti_bent_4", method="forrelation_driving_interferometer")
    assert np.isclose(r_drv_pos.diagnostics["estimated_forrelation_phi"], 1.0, atol=1e-10)
    assert r_drv_pos.diagnostics["estimated_forrelation_sign"] == 1
    assert np.isclose(r_drv_neg.diagnostics["estimated_forrelation_phi"], -1.0, atol=1e-10)
    assert r_drv_neg.diagnostics["estimated_forrelation_sign"] == -1


def test_childs_log_concave_grover_rudolph_mala_walk_and_partition_z() -> None:
    # 1. Separable 2D Gaussian: factorized Grover-Rudolph uses strictly fewer 2Q gates than coupled Gaussian!
    r_sep = tqg.estimate_log_concave_sampling("log_concave_separable_2d", method="log_concave_grover_rudolph")
    r_cpl = tqg.estimate_log_concave_sampling("log_concave_gaussian_2d", method="log_concave_grover_rudolph")
    assert r_sep.diagnostics["total_variation_distance"] < 1e-12
    assert r_cpl.diagnostics["total_variation_distance"] < 1e-12
    assert r_sep.resources["two_qubit_gates"] < r_cpl.resources["two_qubit_gates"]

    # 2. Geometric-cooling Quantum MALA / Simulated Annealing walk (`quantum_mala_walk` [Zoo #475])
    sched = compute_log_concave_annealing_schedule(dimension_d=4, strong_convexity_alpha=1.0, smoothness_l=9.0)
    assert sched["condition_number_kappa"] == 9.0 and sched["inverse_temperatures"][-1] == 1.0

    r_mala = tqg.estimate_log_concave_sampling("log_concave_logistic_1d", method="quantum_mala_walk")
    assert r_mala.diagnostics["total_variation_distance"] < 1e-11
    assert np.allclose(
        r_mala.diagnostics["estimated_posterior_mean"],
        r_mala.diagnostics["exact_posterior_mean"],
        atol=1e-9,
    )

    # 3. Coherent Normalizing Constant Z_f & Continuous Riemann Integral (`log_concave_partition_qae` [Zoo #475])
    r_zf = tqg.estimate_log_concave_sampling("log_concave_logistic_1d", estimate_normalizing_constant=True)
    assert np.isclose(
        r_zf.diagnostics["estimated_normalizing_constant_z"],
        r_zf.diagnostics["exact_normalizing_constant_z"],
        rtol=1e-9,
    )
    assert np.isclose(
        r_zf.diagnostics["estimated_continuous_integral_z"],
        r_zf.diagnostics["exact_continuous_integral_z"],
        rtol=1e-9,
    )


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Multi-SDK parity across Qiskit, Cirq, PennyLane, and Qrisp + TQGSubroutineGate + controlled / inverse
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_iqp_sampling(
            "shepherd_bremner_qr_5",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert r_sdk.diagnostics["total_variation_distance"] < 1e-11
        assert np.isclose(
            r_sdk.diagnostics["estimated_secret_bias_prob_zero"], math.cos(math.pi / 8.0) ** 2, atol=1e-10
        )

    r_cirq_forr = tqg.estimate_probabilistic_sampling(
        "forrelation_bent_4", source_language="cirq", target_language="cirq"
    )
    assert np.isclose(r_cirq_forr.diagnostics["estimated_zero_probability"], 1.0, atol=1e-12)

    sub_cirq = tqg.build_probabilistic_sampling_subroutine("iqp_bms_k4", source_language="cirq")
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic theta="theta" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + Parameter-Shift gradients!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_probabilistic_sampling_subroutine(
            "shepherd_bremner_qr_5",
            theta="theta",
            method="iqp_x_program",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"theta": math.pi / 8.0})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"theta": 0.31}, {"ZIIII": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"theta": 0.31}, {"ZIIII": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    # 3. Finite-shot sampling & Noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_iqp_sampling("shepherd_bremner_qr_5", mode="shots", shots=8192)
    assert r_shots.diagnostics["estimated_secret_bias_prob_zero"] > 0.80
    assert r_shots.diagnostics["total_variation_distance"] < 0.08

    r_zne = tqg.estimate_iqp_sampling(
        "shepherd_bremner_qr_5",
        mode="density_matrix",
        two_qubit_depolarizing=0.008,
        zne_enabled=True,
    )
    ideal_zs = 1.0 / math.sqrt(2.0)
    assert r_zne.unmitigated_expectation_values is not None
    assert abs(r_zne.expectation_values[0] - ideal_zs) <= abs(
        r_zne.unmitigated_expectation_values[0] - ideal_zs
    ) + 1e-6

    # 4. Multi-Level Dialect IR, SubroutineDAG, High-Scale QRE, Disk Cache & Pareto Benchmark
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=5,
        name="ps_dialect_test",
        ops=[
            tqg.ProbabilisticSamplingDialectOp(
                qubits=tuple(range(5)),
                instance="shepherd_bremner_qr_5",
                method="iqp_x_program",
            )
        ],
    )
    gate_ir = prog.lower_to_logical_ir()
    assert gate_ir.num_qubits == 5 and len(gate_ir.instructions) > 0

    dag = SubroutineDAG.from_dict(
        {
            "name": "probabilistic_sampling_pipeline",
            "registers": {"sys": 5},
            "stages": [
                {
                    "type": "probabilistic_sampling",
                    "targets": "sys",
                    "instance": "shepherd_bremner_qr_5",
                }
            ],
            "observables": [{"ZIIII": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None
    assert np.isclose(dag_res.expectation_values[0], 1.0 / math.sqrt(2.0), atol=1e-9)

    qre_bs = estimate_probabilistic_sampling_resources("boson_qft_m400_n20", method="boson_sampling_fock")
    assert qre_bs.logical_data_qubits == 20 * 9
    assert qre_bs.physical_qubits_est > qre_bs.total_logical_qubits
    assert qre_bs.surface_code_distance >= 7

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="probabilistic_sampling",
            parameters={"instance": "iqp_sparse_n500"},
            hyperparameters={"method": "iqp_degree2_ising"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == 500

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "ps_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="probabilistic_sampling",
        parameters={"instance": "shepherd_bremner_qr_5"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits == 5

    pts = run_probabilistic_sampling_benchmark("log_concave_separable_2d")
    assert len(pts) >= 3 and any(p.pareto_optimal for p in pts)

    # 5. CLI (`info`, `launch`, `export --format qir`, `bench`) & Example 12 end-to-end execution
    assert cli_main(["info", "probabilistic_sampling"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "shepherd_bremner_iqp_cirq.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "aaronson_arkhipov_boson_sampling_qiskit.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "shepherd_bremner_iqp_cirq.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "probabilistic_sampling"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "12_probabilistic_sampling.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "fock_tvd=" in proc.stdout and "Z_f=" in proc.stdout
