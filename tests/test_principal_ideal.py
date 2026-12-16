r"""Comprehensive verification & validation suite for *Principal Ideal* (`principal_ideal`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Algebraic and Number Theoretic Algorithms`),
   `Superpolynomial` speedup metadata, all aliases, all cited Zoo & arXiv references
   (`Hallgren [49, 50]`, `Schmidt [131]` (`arXiv:0912.4807`), `Biasse & Song [329]`,
   `Schmidt & Vollmer [116]`, `EHKS [213]`, `Jozsa` (`arXiv:quant-ph/0302134`),
   `Cramer, Ducas, Peikert & Regev` (`arXiv:1511.04845`), `Buchmann & Williams`),
   and parametric 4096+ bit & degree-128+ superpolynomial complexity profiles.
2. Exact Algebraic-Number-Theoretic, $S$-Unit HNF, Cyclotomic CVP & Reduction Identities:
   - $\mathbb{Z}[\sqrt{d}]$ invertibility $\gcd(Q, 2P, (d - P^2)/Q) = 1$, exact generator reconstruction
     $I = \alpha\mathbb{Z}[\sqrt{d}]$, module equality $|u^2 - d v^2| == Q$ & $u \equiv P v \pmod Q$,
     and universal uniqueness of $\lfloor \ln\alpha \rceil$ ($R_{\mathrm{Pell}}(d) > 1.3169 > 1$).
   - Negative-norm principal generators ($d = 3, I = (2, 1 + \sqrt{3})$), Dedekind/genus non-principal
     ideals ($d = 10, 15$), and Bhaskara–Fermat challenges ($d = 61, 109$).
   - Biasse–Song `[329]` integer Hermite Normal Form (`HNF`) membership & class-group orders on
     $\mathbb{Q}(\sqrt[3]{2})$ ($h = 1$) and $\mathbb{Q}(\sqrt[3]{7})$ ($\mathfrak{p}_3$ order 3 vs $\mathfrak{p}_3^3 = (3)$).
   - Cramer–Ducas–Peikert–Regev cyclotomic log-unit Babai CVP short-generator recovery on
     $\mathbb{Q}(\zeta_8)$ (rank 1) and $\mathbb{Q}(\zeta_7)$ (rank 2).
   - Imaginary-quadratic ($d = -5$) class-group orders & Cornacchia norm generators, plus the
     Quantum Algorithm Zoo reduction chain $\mathrm{Factoring} \le_P \mathrm{Pell} \le_P \mathrm{PIP}$.
3. All 10 Quantum Synthesis Strategies end-to-end.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `cirq.Simulator(dtype=np.complex128)`
   - `tqg.verify_circuit_equivalence`, `TQGSubroutineGate`, `.controlled()`, & `.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`mode="shots"`) & noisy density-matrix simulation with ZNE mitigation
   - `MultiLevelDialectProgram` (`lower_to_logical_ir` + `lower_to_pulse_schedule`), `SubroutineDAG`,
     high-scale 2048/4096-bit & degree-64 QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     YAML CLI (`info`, `launch`, `export`, `bench`), and `examples/20_principal_ideal.py`.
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
from tqg.algorithms.algebraic_number_theoretic.principal_ideal import (
    check_z_sqrtd_ideal_invertible,
    hermite_normal_form_int,
    ideal_from_z_sqrtd_generator,
    solve_arbitrary_degree_s_unit_pip_exact,
    solve_cyclotomic_short_pip_exact,
    solve_imaginary_quadratic_principal_ideal_exact,
    solve_pell_and_factoring_via_pip_exact,
    solve_real_quadratic_principal_ideal_exact,
)
from tqg.benchmark import render_subroutine_svg_card, run_principal_ideal_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import DialectLevel, MultiLevelDialectProgram, PrincipalIdealDialectOp
from tqg.pulse_control import compile_ir_to_pulse_schedule
from tqg.resource_estimation import estimate_principal_ideal_resources
from tqg.telemetry import CalibrationTelemetrySnapshot, DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_theorems_invertibility_and_edge_cases() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "principal_ideal" in slugs

    for alias in (
        "principal_ideal",
        "pip",
        "principal_ideal_problem",
        "hallgren_principal_ideal",
        "schmidt_principal_ideal",
        "biasse_song_pip",
        "s_unit_principal_ideal",
        "short_principal_ideal",
        "cyclotomic_pip",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "principal_ideal"
        assert entry.title == "Principal Ideal"
        assert entry.category == "Algebraic and Number Theoretic Algorithms"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_tok in ("49", "131", "329", "50", "116", "213"):
            assert f"[{cite_tok}]" in refs_joined
        assert "0912.4807" in refs_joined and "0302134" in refs_joined and "1511.04845" in refs_joined
        assert "Buchmann" in refs_joined and "Cramer" in refs_joined

    # Verify Z[sqrt(d)] invertibility criterion gcd(Q, 2P, (d - P^2)/Q) == 1
    assert check_z_sqrtd_ideal_invertible(13, 1, 4) is True
    # Non-invertible ideal in non-maximal order Z[sqrt(8)]: [2, 2 + sqrt(8)] has C = (8-4)/2 = 2 -> gcd(2, 4, 2) = 2 > 1!
    assert check_z_sqrtd_ideal_invertible(8, 2, 2) is False

    # Verify round-trip HNF basis construction & exact generator reconstruction across Z[sqrt(d)]
    for d_chk, u_in, v_in in ((2, 5, 3), (3, 1, 1), (13, 11, 3), (17, 5, 1), (61, 41, 5)):
        p_hnf, q_hnf = ideal_from_z_sqrtd_generator(d_chk, u_in, v_in)
        sol = solve_real_quadratic_principal_ideal_exact(d_chk, ideal_p=p_hnf, ideal_q=q_hnf)
        assert sol["is_invertible"] is True and sol["is_principal"] is True
        assert sol["module_equality_verified"] is True
        assert sol["rounded_log_alpha_uniqueness_verified"] is True
        u_rec, v_rec = sol["canonical_generator_u"], sol["canonical_generator_v"]
        assert abs(u_rec * u_rec - d_chk * v_rec * v_rec) == q_hnf
        assert (u_rec - p_hnf * v_rec) % q_hnf == 0
        assert sol["rounded_log_alpha"] == round(math.log(u_rec + v_rec * math.sqrt(float(d_chk))))

    # Verify non-principal ideals in Z[sqrt(10)] and Z[sqrt(15)]
    for np_inst in ("pip_d10_nonprincipal_ramified", "pip_d15_nonprincipal_genus"):
        ana_np = tqg.analyze_principal_ideal(np_inst)
        assert ana_np["is_principal"] is False and ana_np["canonical_log_alpha"] is None

    # Verify HNF & Biasse-Song [329] arbitrary-degree S-unit solver on Q(cbrt(2)) and Q(cbrt(7))
    h_mat, u_mat = hermite_normal_form_int([[3, 0], [0, 1]])
    assert abs(round(np.linalg.det(u_mat))) == 1 and int(h_mat[0, 0]) == 3
    ana_c2 = tqg.analyze_principal_ideal("biasse_song_cubic_q_cbrt2")
    assert ana_c2["is_principal"] is True and ana_c2["hnf_membership_verified"] is True
    ana_c7_np = tqg.analyze_principal_ideal("biasse_song_cubic_q_cbrt7_nonprincipal")
    assert ana_c7_np["is_principal"] is False and ana_c7_np["class_group_ideal_order"] == 3
    ana_c7_p = tqg.analyze_principal_ideal("biasse_song_cubic_q_cbrt7_cube")
    assert ana_c7_p["is_principal"] is True and ana_c7_p["class_group_ideal_order"] == 1

    # Verify Cyclotomic Short PIP (Q(zeta_8) & Q(zeta_7)), Imaginary Quadratic (d=-5), & Reduction Chain
    ana_z7 = tqg.analyze_principal_ideal("cyclotomic_q_zeta7_rank2_pip")
    assert ana_z7["short_generator_recovered_exact"] is True
    assert ana_z7["recovered_unit_exponents"] == [3, -2]

    iq_np = solve_imaginary_quadratic_principal_ideal_exact(-5, 1, 2)
    iq_p = solve_imaginary_quadratic_principal_ideal_exact(-5, 2, 9)
    assert iq_np["is_principal"] is False and iq_np["class_group_ideal_order"] == 2
    assert iq_p["is_principal"] is True and iq_p["cornacchia_norm_verified"] is True

    red_77 = solve_pell_and_factoring_via_pip_exact(77)
    assert red_77["reduction_chain_verified"] is True and red_77["factors"] == [7, 11]

    # High-bit & high-degree parametric regimes (4096-bit RD, degree-128 number field, cyclotomic m=512)
    ana_4k = tqg.analyze_principal_ideal("pip_rd_b4096")
    assert ana_4k["bit_length_n"] >= 4095 and ana_4k["modular_generator_norm_verified"] is True
    assert ana_4k["complexity"]["in_superpolynomial_speedup_regime"] is True
    assert ana_4k["complexity"]["schmidt_qubit_savings_over_hallgren"] > 4000

    ana_deg128 = tqg.analyze_principal_ideal("biasse_song_deg128_b2048")
    assert ana_deg128["field_degree"] == 128 and ana_deg128["complexity"]["polynomial_in_field_degree"] is True
    ana_cyc512 = tqg.analyze_principal_ideal("cyclotomic_m512")
    assert ana_cyc512["field_degree"] == 256 and ana_cyc512["unit_rank"] == 127

    # Edge-case validation: reject d in {0, 1}, positive squares, non-divisible norms, & non-invertible ideals
    for bad_d in (0, 1, 4, 9, 36):
        with pytest.raises(ValueError):
            tqg.analyze_principal_ideal(bad_d)
    with pytest.raises(ValueError):
        tqg.analyze_principal_ideal(instance=None, discriminant_d=13, ideal_p=2, ideal_q=5)
    with pytest.raises(ValueError):
        tqg.analyze_principal_ideal(instance=None, discriminant_d=8, ideal_p=2, ideal_q=2)


def test_all_ten_quantum_synthesis_strategies_end_to_end() -> None:
    # 1. hallgren_bivariate_pip_hsp [Zoo #49]: principal (d=2, 3, 13, 61) & non-principal (d=10, 15)
    for inst_p in (
        "pip_d2_principal_norm7",
        "pip_d3_norm_minus2_principal",
        "pip_d13_principal_gen",
        "pip_d61_exponential_challenge",
    ):
        res_h = tqg.estimate_principal_ideal(inst_p, method="hallgren_bivariate_pip_hsp")
        assert res_h.diagnostics["estimated_is_principal"] is True
        assert res_h.diagnostics["estimated_rounded_log_alpha"] == res_h.diagnostics["exact_rounded_log_alpha"]
        assert np.isclose(
            res_h.diagnostics["estimated_log_alpha"],
            res_h.diagnostics["exact_log_alpha"],
            atol=1e-9,
        )

    for inst_np in ("pip_d10_nonprincipal_ramified", "pip_d15_nonprincipal_genus"):
        res_np = tqg.estimate_principal_ideal(inst_np, method="hallgren_bivariate_pip_hsp")
        assert res_np.diagnostics["estimated_is_principal"] is False
        assert res_np.diagnostics["estimated_rounded_log_alpha"] is None

    # 2. schmidt_reduced_form_pip [Zoo #131, arXiv:0912.4807]: strictly fewer qubits than Hallgren on d = 61!
    sub_hallgren = tqg.build_principal_ideal_subroutine(
        "pip_d61_exponential_challenge",
        method="hallgren_bivariate_pip_hsp",
        q1_qft_qubits=5,
        q2_pip_qubits=2,
        micro_offset_bins=2,
    )
    sub_schmidt = tqg.build_principal_ideal_subroutine(
        "pip_d61_exponential_challenge",
        method="schmidt_reduced_form_pip",
        q1_qft_qubits=5,
        q2_pip_qubits=2,
        schmidt_coarse_merge=4,
    )
    assert sub_schmidt.num_qubits < sub_hallgren.num_qubits
    res_sch = tqg.estimate_principal_ideal(
        "pip_d61_exponential_challenge",
        method="schmidt_reduced_form_pip",
        schmidt_coarse_merge=4,
    )
    assert res_sch.diagnostics["estimated_is_principal"] is True
    assert res_sch.diagnostics["estimated_rounded_log_alpha"] == res_sch.diagnostics["exact_rounded_log_alpha"]

    # 3. kitaev_shift_eigenstate_pip_qpe with clean uncomputed ancillas (clean_ancilla_zero_probability == 1.0)
    res_kit = tqg.estimate_principal_ideal(
        "pip_d13_principal_gen",
        method="kitaev_shift_eigenstate_pip_qpe",
        qpe_bits=6,
    )
    assert res_kit.diagnostics["estimated_is_principal"] is True
    assert res_kit.diagnostics["estimated_rounded_log_alpha"] == 3
    assert np.isclose(res_kit.diagnostics["clean_ancilla_zero_probability"], 1.0, atol=1e-10)

    res_kit_np = tqg.estimate_principal_ideal(
        "pip_d10_nonprincipal_ramified",
        method="kitaev_shift_eigenstate_pip_qpe",
    )
    assert res_kit_np.diagnostics["estimated_is_principal"] is False

    # 4. biasse_song_s_unit_pip [Zoo #329]: Q(cbrt(2)) principal vs Q(cbrt(7)) order-3 non-principal
    res_bs_p = tqg.estimate_arbitrary_degree_pip("biasse_song_cubic_q_cbrt2")
    assert res_bs_p.diagnostics["estimated_is_principal"] is True
    assert res_bs_p.diagnostics["estimated_class_group_order"] == 1
    res_bs_np = tqg.estimate_arbitrary_degree_pip("biasse_song_cubic_q_cbrt7_nonprincipal")
    assert res_bs_np.diagnostics["estimated_is_principal"] is False
    assert res_bs_np.diagnostics["estimated_class_group_order"] == 3

    # 5. cyclotomic_short_generator_pip [CDPR16 + Biasse & Song #329]: Q(zeta_8) & Q(zeta_7)
    for cyc_inst, exp_coeffs, exp_u in (
        ("cyclotomic_q_zeta8_short_pip", [2, 1, 0, 0], [5]),
        ("cyclotomic_q_zeta7_rank2_pip", [3, 1, 0, 0, 0, 0], [3, -2]),
    ):
        res_cyc = tqg.estimate_cyclotomic_short_generator(cyc_inst)
        assert res_cyc.diagnostics["short_generator_verified"] is True
        assert res_cyc.diagnostics["recovered_short_generator_coeffs"] == exp_coeffs
        assert res_cyc.diagnostics["recovered_unit_exponents"] == exp_u

    # 6. pell_and_factoring_via_pip [Zoo #49]: Factoring <= Pell <= PIP on N = 21 and N = 77
    for fac_inst, exp_facs in (("factor_via_pip_21", [3, 7]), ("factor_via_pip_77", [7, 11])):
        res_f = tqg.estimate_pip_factoring(fac_inst)
        assert res_f.diagnostics["estimated_factors"] == exp_facs
        assert res_f.diagnostics["factorization_verified"] is True

    # 7. imaginary_quadratic_class_hsp (d = -5): non-principal order-2 vs principal Cornacchia
    res_iq_np = tqg.estimate_principal_ideal("imag_quad_d_minus5_nonprincipal", method="imaginary_quadratic_class_hsp")
    assert res_iq_np.diagnostics["estimated_is_principal"] is False
    assert res_iq_np.diagnostics["estimated_class_group_order"] == 2
    res_iq_p = tqg.estimate_principal_ideal("imag_quad_d_minus5_principal", method="imaginary_quadratic_class_hsp")
    assert res_iq_p.diagnostics["estimated_is_principal"] is True
    assert res_iq_p.diagnostics["estimated_class_group_order"] == 1

    # 8. compiled_dyadic_generator_circuit (Zero-Toffoli)
    sub_dy = tqg.build_principal_ideal_subroutine("pip_d17_dyadic_principal", method="compiled_dyadic_generator_circuit")
    assert all(inst.name.lower() not in ("ccx", "toffoli") for inst in sub_dy.ir.instructions)
    res_dy = tqg.estimate_principal_ideal("pip_d17_dyadic_principal", method="compiled_dyadic_generator_circuit")
    assert res_dy.diagnostics["estimated_is_principal"] is True
    assert res_dy.diagnostics["estimated_rounded_log_alpha"] == 2

    # 9. dqc1_ideal_norm_trace_witness (One-Clean-Qubit DQC1 Trace)
    res_dqc1_p = tqg.estimate_principal_ideal("pip_d17_dyadic_principal", method="dqc1_ideal_norm_trace_witness")
    res_dqc1_np = tqg.estimate_principal_ideal("pip_d15_nonprincipal_genus", method="dqc1_ideal_norm_trace_witness")
    assert res_dqc1_p.diagnostics["estimated_is_principal"] is True and res_dqc1_p.diagnostics["estimated_rounded_log_alpha"] == 2
    assert res_dqc1_np.diagnostics["estimated_is_principal"] is False

    # 10. semiclassical_pip_phase_interferometer (Real & Imaginary Quadratures)
    log_d17 = math.log(3.0 + math.sqrt(17.0))
    res_re = tqg.estimate_principal_ideal(
        "pip_phase_witness_d17",
        evaluation_angle=0.5,
        quadrature="real",
        method="semiclassical_pip_phase_interferometer",
    )
    res_im = tqg.estimate_principal_ideal(
        "pip_phase_witness_d17",
        evaluation_angle=0.5,
        quadrature="imag",
        method="semiclassical_pip_phase_interferometer",
    )
    assert np.isclose(res_re.diagnostics["estimated_phase_overlap"], math.cos(0.5 * log_d17), atol=1e-10)
    assert np.isclose(res_im.diagnostics["estimated_phase_overlap"], math.sin(0.5 * log_d17), atol=1e-10)


def test_multi_sdk_equivalence_controls_inverses_symbolic_autograd_and_zne() -> None:
    # 1. Native multi-SDK compilation & circuit equivalence across Qiskit, Cirq, PennyLane, and Qrisp
    subs = {
        sdk: tqg.build_principal_ideal_subroutine(
            "pip_d17_dyadic_principal",
            method="compiled_dyadic_generator_circuit",
            dyadic_phase_qubits=5,
            source_language=sdk,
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
        r_sdk = tqg.estimate_principal_ideal(
            "pip_d17_dyadic_principal",
            method="compiled_dyadic_generator_circuit",
            dyadic_phase_qubits=5,
            source_language=sdk,
            target_language=target,
        )
        assert r_sdk.diagnostics["estimated_is_principal"] is True
        assert r_sdk.diagnostics["estimated_rounded_log_alpha"] == 2

    # 2. .controlled() and .inverse() subroutine composition
    sub_wit = tqg.build_principal_ideal_subroutine(
        "pip_phase_witness_d17",
        evaluation_angle=0.55,
        method="semiclassical_pip_phase_interferometer",
    )
    ctrl_sub = sub_wit.controlled(num_ctrl_qubits=1)
    assert ctrl_sub.num_qubits == sub_wit.num_qubits + 1
    inv_sub = sub_wit.inverse()
    qs_2 = cirq.LineQubit.range(sub_wit.num_qubits)
    rt_circ = cirq.Circuit(sub_wit.to_cirq_circuit(qs_2), inv_sub.to_cirq_circuit(qs_2))
    sv_id = sim_c.simulate(rt_circ).final_state_vector
    assert abs(sv_id[0]) > 1.0 - 1e-12

    # 3. Symbolic SymPy evaluation_angle="theta", OpenQASM 3.0 export, & Adjoint vs Parameter-Shift gradients
    sym_subs = {
        sdk_sym: tqg.build_principal_ideal_subroutine(
            "pip_phase_witness_d17",
            evaluation_angle="theta",
            register_mode="full_register",
            method="semiclassical_pip_phase_interferometer",
            source_language=sdk_sym,
        )
        for sdk_sym in ("qiskit", "cirq", "pennylane")
    }
    for sdk_sym, sym_sub in sym_subs.items():
        assert sym_sub.ir.is_parameterized is True and sym_sub.free_parameters == ("theta",)
        qasm3_str = sym_sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3_str and "theta" in qasm3_str

    theta_val = 0.65
    log_d17 = math.log(3.0 + math.sqrt(17.0))
    for sdk_sym, sym_sub in sym_subs.items():
        bound_sub = sym_sub.bind_parameters({"theta": theta_val})
        assert bound_sub.ir.is_parameterized is False
        v_adj, g_adj = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="adjoint")
        v_ps, g_ps = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="parameter_shift")
        assert np.isclose(v_adj, math.cos(log_d17 * theta_val), atol=1e-9), f"{sdk_sym} value mismatch"
        assert np.isclose(v_adj, v_ps, atol=1e-9)
        assert np.isclose(float(np.asarray(g_adj).ravel()[0]), -log_d17 * math.sin(log_d17 * theta_val), atol=1e-8)
        assert np.allclose(g_ps, g_adj, atol=1e-8)

    # 4. Finite-shot sampling (mode="shots") & noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_principal_ideal(
        "pip_d17_dyadic_principal",
        method="compiled_dyadic_generator_circuit",
        dyadic_phase_qubits=5,
        mode="shots",
        shots=2048,
    )
    assert r_shots.diagnostics["estimated_is_principal"] is True
    assert r_shots.diagnostics["estimated_rounded_log_alpha"] == 2

    r_zne = tqg.estimate_principal_ideal(
        "pip_phase_witness_d17",
        trial_wavevector=0.0,
        method="semiclassical_pip_phase_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    assert len(r_zne.expectation_values) == 1 and len(r_zne.unmitigated_expectation_values) == 1
    assert abs(r_zne.expectation_values[0] - 1.0) <= abs(r_zne.unmitigated_expectation_values[0] - 1.0) + 1e-6


def test_dialects_pulse_dag_qre_cache_telemetry_cli_and_example(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram (PrincipalIdealDialectOp -> Logical IR -> Pulse Schedule + defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        level=DialectLevel.ALGORITHMIC,
        ops=[PrincipalIdealDialectOp(qubits=(0, 1), instance="pip_phase_witness_d17", trial_wavevector=0.0)],
        name="principal_ideal_dialect_test",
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
            "name": "principal_ideal_witness_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "principal_ideal",
                    "targets": "probe",
                    "instance": "pip_phase_witness_d17",
                    "trial_wavevector": 0.0,
                    "method": "semiclassical_pip_phase_interferometer",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert np.isclose(dag_res.expectation_values[0], 1.0, atol=1e-9)

    # 3. High-scale QRE & compilation_mode="resource_only" at 2048/4096 bits & degree 64
    sub_ro = tqg.build_principal_ideal_subroutine(
        "hallgren_pip_2048",
        method="hallgren_bivariate_pip_hsp",
        compilation_mode="resource_only",
    )
    qre_dict = sub_ro.diagnostics["resource_estimate"]
    assert qre_dict["total_logical_qubits"] > 12_000
    assert qre_dict["physical_qubits_est"] > 5_000_000

    qre_hallgren = estimate_principal_ideal_resources(4096, method="hallgren_bivariate_pip_hsp")
    qre_schmidt = estimate_principal_ideal_resources(4096, method="schmidt_reduced_form_pip")
    assert qre_schmidt.total_logical_qubits < qre_hallgren.total_logical_qubits
    assert qre_schmidt.toffoli_gates < qre_hallgren.toffoli_gates

    qre_bs = estimate_principal_ideal_resources("biasse_song_deg64_pip", method="biasse_song_s_unit_pip")
    assert qre_bs.total_logical_qubits > 50_000

    qre_dy = estimate_principal_ideal_resources("pip_rd_b4096", method="compiled_dyadic_generator_circuit")
    assert qre_dy.toffoli_gates == 0

    # 4. Pareto benchmark & SVG resource card
    pts = run_principal_ideal_benchmark("pip_d13_principal_gen")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(tqg.build_principal_ideal_subroutine("pip_d17_dyadic_principal"))
    assert "<svg" in svg and "principal_ideal" in svg

    # 5. SubroutineCache & DriftAwareCompilationManager
    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "pip_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="principal_ideal",
        parameters={"instance": "pip_d17_dyadic_principal"},
        hyperparameters={"method": "compiled_dyadic_generator_circuit", "dyadic_phase_qubits": 5},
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

    # 6. CLI commands (`info`, `launch`, `export`, `bench`) & `examples/20_principal_ideal.py`
    assert cli_main(["info", "principal_ideal"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "hallgren_principal_ideal_d13_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "principal_ideal_dyadic_d17_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "principal_ideal_dyadic_d17_cirq.yaml"), "--format", "openqasm2"]) == 0
    assert cli_main(["bench", "--algorithm", "principal_ideal", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "20_principal_ideal.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Example failed:\n{proc.stderr}\n{proc.stdout}"
    assert "2048-bit Hallgren qubits=" in proc.stdout
