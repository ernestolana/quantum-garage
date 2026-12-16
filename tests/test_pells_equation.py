r"""Comprehensive verification & validation suite for *Pell's Equation* (`pell_s_equation` / `pells_equation`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Algebraic and Number Theoretic Algorithms`),
   `Superpolynomial` speedup metadata, all aliases, all cited Zoo & arXiv references
   (`Hallgren [49, 50]`, `Schmidt [131]` (`arXiv:0912.4807`), `Jozsa` (`arXiv:quant-ph/0302134`),
   `Schmidt & Vollmer [116]`, `Biasse & Song [329]`, `EHKS [213]`, `Buchmann & Williams`, `Lenstra`),
   and parametric 4096+ bit Richaud–Degert & Buchmann–Williams superpolynomial complexity profiles.
2. Exact Number-Theoretic & Infrastructure Identities:
   - Telescopic complete-quotient regulator identity $\sum_{j=1}^{k_{\mathrm{Pell}}} \ln((P_j + \sqrt{d})/Q_{j-1}) == \ln(x_1 + y_1\sqrt{d})$
     across $d \in \{2, 3, 5, 7, 13, 21, 61, 109\}$ (Bhaskara II / Fermat 10- & 15-digit challenges).
   - Continued-fraction palindrome $a_1, \dots, a_{\ell-1}$, $a_\ell = 2 a_0$, and uniqueness of $\lfloor R \rceil$.
   - Negative Pell solvability $u_1^2 - d v_1^2 = -1 \iff \ell(\sqrt{d})$ is odd, and $(u_1 + v_1\sqrt{d})^2 = x_1 + y_1\sqrt{d}$.
   - Maximal-order $\mathcal{O}_{\mathbb{Q}(\sqrt{d})}^\times$ fundamental unit ratios $R_{\mathrm{Pell}} / R_K \in \{1, 2, 3, 6\}$.
   - Exact Gauss–Shanks signed-form ideal composition groupoid (`compose_signed_ideals`), binary
     giant-step jumping (`infrastructure_jump_to_distance`), and invalid input rejection.
3. All 10 Quantum Synthesis Strategies:
   - `hallgren_irrational_hsp_qft` [Hallgren, Zoo #49; Jozsa 2003] on $d = 2, 3, 13, 61$.
   - `schmidt_compressed_regulator_hsp` [Schmidt, Zoo #131] certifying reduced workspace qubit count.
   - `kitaev_infrastructure_eigenstate_qpe` with clean uncomputed ancillas (`clean_ancilla_zero_probability == 1.0`).
   - `principal_ideal_bivariate_hsp` [Hallgren #49; Biasse & Song #329] distinguishing principal vs. non-principal ideals.
   - `pell_factoring_ambiguous_midpoint` [Hallgren #49; Lenstra 2002] splitting composite $N = 21, 35, 77$.
   - `negative_pell_parity_qpe` [Hallgren #50; Schmidt & Vollmer #116] certifying $d = 13$ solvable vs. $d = 7$ unsolvable.
   - `archimedean_unit_lattice_gaussian` [Hallgren #50; EHKS #213] Discrete-Gaussian log-unit lattice QFT.
   - `compiled_rd_type_regulator_circuit` zero-Toffoli dyadic Fourier synthesis.
   - `dqc1_pell_trace_witness` One-Clean-Qubit ($\mathsf{DQC1}$) hyperbolic Pell unit trace.
   - `semiclassical_infrastructure_interferometer` 2-qubit real & imaginary quadrature phase witness.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `cirq.Simulator(dtype=np.complex128)`
   - `tqg.verify_circuit_equivalence`, `TQGSubroutineGate`, `.controlled()`, & `.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`mode="shots"`) & noisy density-matrix simulation with ZNE mitigation
   - `MultiLevelDialectProgram` (`lower_to_logical_ir` + `lower_to_pulse_schedule`), `SubroutineDAG`,
     high-scale 2048/4096-bit QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     YAML CLI (`info`, `launch`, `export`, `bench`), and `examples/19_pells_equation.py`!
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
from tqg.algorithms.algebraic_number_theoretic.pells_equation import (
    baby_step_signed_ideal,
    compose_signed_ideals,
    factor_via_pell_regulator_exact,
    infrastructure_jump_to_distance,
    is_perfect_square_exact,
    solve_pell_continued_fraction_exact,
    verify_and_refine_regulator_in_infrastructure,
)
from tqg.benchmark import render_subroutine_svg_card, run_pells_equation_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import DialectLevel, MultiLevelDialectProgram, PellsEquationDialectOp
from tqg.pulse_control import compile_ir_to_pulse_schedule
from tqg.resource_estimation import estimate_pells_equation_resources
from tqg.telemetry import CalibrationTelemetrySnapshot, DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_infrastructure_and_edge_cases() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "pell_s_equation" in slugs

    for alias in (
        "pell_s_equation",
        "pells_equation",
        "pell_equation",
        "hallgren_pell",
        "pell_regulator",
        "quadratic_regulator",
        "negative_pell",
        "principal_ideal_pell",
        "buchmann_williams",
        "pell_factoring",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "pell_s_equation"
        assert entry.title == "Pell's Equation"
        assert entry.category == "Algebraic and Number Theoretic Algorithms"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_tok in ("49", "131", "50", "116", "329", "213"):
            assert f"[{cite_tok}]" in refs_joined
        assert "0912.4807" in refs_joined and "0302134" in refs_joined
        assert "Buchmann" in refs_joined and "Lenstra" in refs_joined

    assert is_perfect_square_exact(0) is True
    assert is_perfect_square_exact(49) is True
    assert is_perfect_square_exact(61) is False

    # Exact Pell solutions, CF palindromes, negative Pell parity, & maximal-order units
    expected_pell = {
        2: (3, 2, True, 2),
        3: (2, 1, False, 1),
        5: (9, 4, True, 6),
        7: (8, 3, False, 1),
        13: (649, 180, True, 6),
        21: (55, 12, False, 3),
        61: (1_766_319_049, 226_153_980, True, 6),
        109: (158_070_671_986_249, 15_140_424_455_100, True, 6),
    }
    for d_chk, (x1_exp, y1_exp, neg_ok, rk_ratio) in expected_pell.items():
        ana = tqg.analyze_pells_equation(d_chk)
        assert ana["fundamental_x1"] == x1_exp and ana["fundamental_y1"] == y1_exp
        assert ana["pell_identity_verified"] is True
        assert ana["modular_pell_identity_verified"] is True
        assert ana["cf_palindrome_verified"] is True
        assert ana["rounded_regulator_uniqueness_verified"] is True
        assert ana["negative_pell_solvable"] is neg_ok
        assert ana["negative_pell_identity_verified"] is True
        assert ana["maximal_order_unit"]["pell_to_field_regulator_ratio"] == rk_ratio
        r_direct = math.log(x1_exp + y1_exp * math.sqrt(float(d_chk)))
        assert np.isclose(ana["regulator_r"], r_direct, atol=1e-11)
        assert ana["rounded_regulator"] == round(r_direct)

    # Exact Gauss-Shanks signed-form ideal composition + binary giant-step jump on d = 61
    pell_61 = solve_pell_continued_fraction_exact(61)
    cyc_61 = pell_61["ideal_cycle"]
    r_61 = pell_61["regulator_r"]
    i_a, i_b = cyc_61[4], cyc_61[9]
    pc, qsc, dc = compose_signed_ideals(61, i_a, i_b)
    dc_mod = dc % r_61
    assert any(
        it[0] == pc and it[1] == qsc and np.isclose(it[2], dc_mod, atol=1e-9)
        for it in cyc_61
    )
    pj, qsj, dj = infrastructure_jump_to_distance(61, cyc_61[14][2] + 1e-6)
    assert (pj, qsj) == (cyc_61[14][0], cyc_61[14][1]) and np.isclose(dj, cyc_61[14][2], atol=1e-9)
    ver_sub = verify_and_refine_regulator_in_infrastructure(61, 2.0 * r_61 + 0.12)
    assert ver_sub["verified"] is True and np.isclose(ver_sub["refined_regulator"], r_61, atol=1e-10)

    # High-bit parametric 4096-bit Richaud-Degert & Buchmann-Williams superpolynomial regime
    ana_4k = tqg.analyze_pells_equation("rd_plus1_b4096")
    assert ana_4k["bit_length_n"] >= 4095 and ana_4k["modular_pell_identity_verified"] is True
    assert ana_4k["complexity"]["in_superpolynomial_speedup_regime"] is True
    assert ana_4k["complexity"]["breaks_buchmann_williams_cryptosystem"] is True

    ana_m2k = tqg.analyze_pells_equation("rd_minus1_b2048")
    assert ana_m2k["negative_pell_solvable"] is False and ana_m2k["modular_pell_identity_verified"] is True

    # Edge-case validation: reject perfect squares, d < 2, and invalid Z[sqrt(d)] ideals
    for bad_d in (0, 1, -5, 4, 9, 25):
        with pytest.raises(ValueError):
            tqg.analyze_pells_equation(bad_d)
    with pytest.raises(ValueError):
        tqg.analyze_pells_equation(instance=None, discriminant_d=15, target_ideal_p=2, target_ideal_q=5)


def test_all_ten_quantum_synthesis_strategies_end_to_end() -> None:
    # 1. hallgren_irrational_hsp_qft [Zoo #49] across d = 2, 3, 13, 61
    for d_inst, exp_round, exp_x1 in (
        ("pell_d2_silver_ratio", 2, 3),
        ("pell_d3_archimedes", 1, 2),
        ("pell_d13_narayana_odd", 7, 649),
        ("pell_d61_bhaskara_fermat", 22, 1_766_319_049),
    ):
        res_h = tqg.estimate_pells_equation(d_inst, method="hallgren_irrational_hsp_qft", qft_qubits=7)
        assert res_h.diagnostics["estimated_rounded_regulator"] == exp_round
        assert res_h.diagnostics["estimated_fundamental_x1"] == exp_x1
        assert res_h.diagnostics["pell_solution_verified"] is True

    # 2. schmidt_compressed_regulator_hsp [Zoo #131]: fewer qubits than Hallgren on d = 61!
    sub_hallgren = tqg.build_pells_equation_subroutine(
        "pell_d61_bhaskara_fermat",
        method="hallgren_irrational_hsp_qft",
        qft_qubits=6,
        micro_offset_bins=2,
    )
    sub_schmidt = tqg.build_pells_equation_subroutine(
        "pell_d61_bhaskara_fermat",
        method="schmidt_compressed_regulator_hsp",
        qft_qubits=6,
        schmidt_coarse_merge=4,
    )
    assert sub_schmidt.num_qubits < sub_hallgren.num_qubits
    res_schmidt = tqg.estimate_pells_equation(
        "pell_d61_bhaskara_fermat",
        method="schmidt_compressed_regulator_hsp",
        qft_qubits=6,
    )
    assert res_schmidt.diagnostics["estimated_rounded_regulator"] == 22
    assert res_schmidt.diagnostics["estimated_fundamental_x1"] == 1_766_319_049

    # 3. kitaev_infrastructure_eigenstate_qpe with clean uncomputed ancillas
    res_kit = tqg.estimate_pells_equation(
        "pell_d13_narayana_odd",
        method="kitaev_infrastructure_eigenstate_qpe",
        qpe_bits=6,
    )
    assert res_kit.diagnostics["estimated_rounded_regulator"] == 7
    assert res_kit.diagnostics["estimated_fundamental_x1"] == 649
    assert np.isclose(res_kit.diagnostics["clean_ancilla_zero_probability"], 1.0, atol=1e-10)

    # 4. principal_ideal_bivariate_hsp [Zoo #49, #329]: principal step vs non-principal genus
    res_pip_p = tqg.estimate_principal_ideal_distance("pip_buchmann_williams_d13")
    assert res_pip_p.diagnostics["estimated_is_principal"] is True
    assert np.isclose(
        res_pip_p.diagnostics["estimated_infrastructure_distance"],
        res_pip_p.diagnostics["exact_infrastructure_distance"],
        atol=1e-9,
    )
    res_pip_np = tqg.estimate_principal_ideal_distance("pip_nonprincipal_d15_genus")
    assert res_pip_np.diagnostics["estimated_is_principal"] is False
    assert res_pip_np.diagnostics["estimated_infrastructure_distance"] is None

    # 5. pell_factoring_ambiguous_midpoint [Zoo #49; Lenstra 2002]
    for fac_inst, exp_facs in (
        ("factor_via_pell_21", [3, 7]),
        ("factor_via_pell_35", [5, 7]),
        ("factor_via_pell_77", [7, 11]),
    ):
        res_f = tqg.estimate_pell_factoring(fac_inst)
        assert res_f.diagnostics["estimated_factors"] == exp_facs
        assert res_f.diagnostics["factorization_verified"] is True

    # 6. negative_pell_parity_qpe [Zoo #50, #116]: d = 13 solvable (18, 5) vs d = 7 unsolvable
    res_neg13 = tqg.estimate_negative_pell("pell_d13_narayana_odd")
    assert res_neg13.diagnostics["estimated_negative_pell_solvable"] is True
    assert res_neg13.diagnostics["estimated_negative_pell_solution"] == (18, 5)
    res_neg7 = tqg.estimate_negative_pell("pell_d7_even_period")
    assert res_neg7.diagnostics["estimated_negative_pell_solvable"] is False
    assert res_neg7.diagnostics["estimated_negative_pell_solution"] is None

    # 7. archimedean_unit_lattice_gaussian [Zoo #50, #213]
    res_gauss = tqg.estimate_pells_equation(
        "pell_d5_golden_field",
        method="archimedean_unit_lattice_gaussian",
        qft_qubits=6,
    )
    assert res_gauss.diagnostics["estimated_rounded_regulator"] == 3
    assert np.isclose(
        res_gauss.diagnostics["estimated_field_regulator_rk"],
        math.log(0.5 * (1.0 + math.sqrt(5.0))),
        atol=1e-10,
    )

    # 8. compiled_rd_type_regulator_circuit (Zero-Toffoli)
    sub_rd = tqg.build_pells_equation_subroutine("rd_fermat_d17", method="compiled_rd_type_regulator_circuit")
    assert all(inst.name.lower() not in ("ccx", "toffoli") for inst in sub_rd.ir.instructions)
    res_rd = tqg.estimate_pells_equation("rd_fermat_d17", method="compiled_rd_type_regulator_circuit")
    assert res_rd.diagnostics["estimated_rounded_regulator"] == 4
    assert res_rd.diagnostics["estimated_fundamental_x1"] == 33

    # 9. dqc1_pell_trace_witness (One-Clean-Qubit DQC1 Hyperbolic Trace)
    res_dqc1 = tqg.estimate_pells_equation("pell_d2_silver_ratio", method="dqc1_pell_trace_witness")
    assert res_dqc1.diagnostics["estimated_rounded_regulator"] == 2
    assert res_dqc1.diagnostics["estimated_fundamental_x1"] == 3

    # 10. semiclassical_infrastructure_interferometer (Real & Imaginary Quadratures)
    r_d2 = math.log(3.0 + 2.0 * math.sqrt(2.0))
    res_re = tqg.estimate_pells_equation(
        "phase_witness_d2",
        evaluation_angle=0.45,
        quadrature="real",
        method="semiclassical_infrastructure_interferometer",
    )
    res_im = tqg.estimate_pells_equation(
        "phase_witness_d2",
        evaluation_angle=0.45,
        quadrature="imag",
        method="semiclassical_infrastructure_interferometer",
    )
    assert np.isclose(res_re.diagnostics["estimated_phase_overlap"], math.cos(0.45 * r_d2), atol=1e-10)
    assert np.isclose(res_im.diagnostics["estimated_phase_overlap"], math.sin(0.45 * r_d2), atol=1e-10)


def test_multi_sdk_equivalence_controls_inverses_symbolic_autograd_and_zne() -> None:
    # 1. Native multi-SDK compilation & circuit equivalence across Qiskit, Cirq, PennyLane, and Qrisp
    subs = {
        sdk: tqg.build_pells_equation_subroutine(
            "rd_fermat_d17",
            method="compiled_rd_type_regulator_circuit",
            qft_qubits=5,
            source_language=sdk,
            target_language=sdk if sdk in ("qiskit", "cirq") else "qiskit",
            optimization_level=0,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    for sdk, s_obj in subs.items():
        assert s_obj.diagnostics["engine"] == f"{sdk}_native"
        eq = tqg.verify_circuit_equivalence(subs["qiskit"].ir, s_obj.ir)
        assert eq.equivalent_up_to_global_phase is True, f"SDK '{sdk}' diverged from Qiskit: {eq}"

    # Verify TQGSubroutineGate inside Cirq Simulator(dtype=np.complex128)
    sub_cirq = subs["cirq"]
    gate_cirq = sub_cirq.to_cirq_gate()
    qs_c = cirq.LineQubit.range(sub_cirq.num_qubits)
    sim_c = cirq.Simulator(dtype=np.complex128)
    sv_native = sim_c.simulate(sub_cirq.to_cirq_circuit()).final_state_vector
    sv_gate = sim_c.simulate(cirq.Circuit(gate_cirq.on(*qs_c))).final_state_vector
    assert abs(np.vdot(sv_native, sv_gate)) > 1.0 - 1e-10

    # End-to-end execution parity across all 4 source SDKs
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        target = "cirq" if sdk == "cirq" else "qiskit"
        r_sdk = tqg.estimate_pells_equation(
            "rd_fermat_d17",
            method="compiled_rd_type_regulator_circuit",
            qft_qubits=5,
            source_language=sdk,
            target_language=target,
        )
        assert r_sdk.diagnostics["estimated_rounded_regulator"] == 4
        assert r_sdk.diagnostics["estimated_fundamental_x1"] == 33

    # 2. .controlled() and .inverse() subroutine composition
    sub_wit = tqg.build_pells_equation_subroutine(
        "phase_witness_d2",
        evaluation_angle=0.6,
        method="semiclassical_infrastructure_interferometer",
    )
    ctrl_sub = sub_wit.controlled(num_ctrl_qubits=1)
    assert ctrl_sub.num_qubits == sub_wit.num_qubits + 1
    inv_sub = sub_wit.inverse()
    qs_2 = cirq.LineQubit.range(sub_wit.num_qubits)
    rt_circ = cirq.Circuit(sub_wit.to_cirq_circuit(qs_2), inv_sub.to_cirq_circuit(qs_2))
    sv_id = sim_c.simulate(rt_circ).final_state_vector
    assert abs(sv_id[0]) > 1.0 - 1e-12

    # 3. Symbolic SymPy evaluation_angle="theta", OpenQASM 3.0 export, & Adjoint vs Parameter-Shift gradients
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_pells_equation_subroutine(
            instance=None,
            discriminant_d=2,
            evaluation_angle="theta",
            register_mode="full_register",
            method="semiclassical_infrastructure_interferometer",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized is True and sym_sub.free_parameters == ("theta",)
        qasm3_str = sym_sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3_str and "theta" in qasm3_str

    theta_val = 0.65
    bound_sub = sym_sub.bind_parameters({"theta": theta_val})
    assert bound_sub.ir.is_parameterized is False

    r_d2 = math.log(3.0 + 2.0 * math.sqrt(2.0))
    v_adj, g_adj = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="adjoint")
    v_ps, g_ps = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="parameter_shift")
    assert np.isclose(v_adj, math.cos(r_d2 * theta_val), atol=1e-9)
    assert np.isclose(v_adj, v_ps, atol=1e-9)
    assert np.isclose(float(np.asarray(g_adj).ravel()[0]), -r_d2 * math.sin(r_d2 * theta_val), atol=1e-8)
    assert np.allclose(g_ps, g_adj, atol=1e-8)

    # 4. Finite-shot sampling (mode="shots") & noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_pells_equation(
        "pell_d2_silver_ratio",
        method="hallgren_irrational_hsp_qft",
        qft_qubits=6,
        mode="shots",
        shots=2048,
    )
    assert r_shots.diagnostics["estimated_rounded_regulator"] == 2
    assert r_shots.diagnostics["estimated_fundamental_x1"] == 3

    r_zne = tqg.estimate_pells_equation(
        "phase_witness_d2",
        trial_wavevector=0.0,
        method="semiclassical_infrastructure_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    assert len(r_zne.expectation_values) == 1 and len(r_zne.unmitigated_expectation_values) == 1
    assert abs(r_zne.expectation_values[0] - 1.0) <= abs(r_zne.unmitigated_expectation_values[0] - 1.0) + 1e-6


def test_dialects_pulse_dag_qre_cache_telemetry_cli_and_example(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram (PellsEquationDialectOp -> Logical IR -> Pulse Schedule + defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        level=DialectLevel.ALGORITHMIC,
        ops=[PellsEquationDialectOp(qubits=(0, 1), instance="phase_witness_d2", trial_wavevector=0.0)],
        name="pells_equation_dialect_test",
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
            "name": "pells_equation_witness_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "pells_equation",
                    "targets": "probe",
                    "instance": "phase_witness_d2",
                    "trial_wavevector": 0.0,
                    "method": "semiclassical_infrastructure_interferometer",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert np.isclose(dag_res.expectation_values[0], 1.0, atol=1e-9)

    # 3. High-scale QRE & compilation_mode="resource_only" at 2048 & 4096 bits
    sub_ro = tqg.build_pells_equation_subroutine(
        "buchmann_williams_2048",
        method="hallgren_irrational_hsp_qft",
        compilation_mode="resource_only",
    )
    qre_dict = sub_ro.diagnostics["resource_estimate"]
    assert qre_dict["total_logical_qubits"] > 10_000
    assert qre_dict["physical_qubits_est"] > 5_000_000

    qre_hallgren = estimate_pells_equation_resources("hallgren_4096", method="hallgren_irrational_hsp_qft")
    qre_schmidt = estimate_pells_equation_resources("hallgren_4096", method="schmidt_compressed_regulator_hsp")
    assert qre_schmidt.total_logical_qubits < qre_hallgren.total_logical_qubits
    assert qre_schmidt.toffoli_gates < qre_hallgren.toffoli_gates

    qre_rd = estimate_pells_equation_resources("rd_plus1_b4096", method="compiled_rd_type_regulator_circuit")
    assert qre_rd.toffoli_gates == 0

    # 4. Pareto benchmark & SVG resource card
    pts = run_pells_equation_benchmark("pell_d2_silver_ratio")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(tqg.build_pells_equation_subroutine("rd_fermat_d17"))
    assert "<svg" in svg and "pell_s_equation" in svg

    # 5. SubroutineCache & DriftAwareCompilationManager
    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "pell_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="pell_s_equation",
        parameters={"instance": "rd_fermat_d17"},
        hyperparameters={"method": "compiled_rd_type_regulator_circuit", "qft_qubits": 5},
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

    # 6. CLI commands (`info`, `launch`, `export`, `bench`) & `examples/19_pells_equation.py`
    assert cli_main(["info", "pells_equation"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "hallgren_pell_d13_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "pell_richaud_degert_d17_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "pell_richaud_degert_d17_cirq.yaml"), "--format", "openqasm2"]) == 0
    assert cli_main(["bench", "--algorithm", "pells_equation", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "19_pells_equation.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Example failed:\n{proc.stderr}\n{proc.stdout}"
    assert "2048-bit Hallgren qubits=" in proc.stdout
