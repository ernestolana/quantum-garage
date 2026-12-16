r"""Comprehensive verification & validation suite for *Unit Group* (`unit_group`).

Covers:
1. Quantum Algorithm Zoo catalog registration (`Algebraic and Number Theoretic Algorithms`),
   `Superpolynomial` speedup metadata, all aliases, all cited Zoo & arXiv references
   (`Hallgren [50, 49]`, `Schmidt & Vollmer [116]`, `Schmidt [131]` (`arXiv:0912.4807`),
   `Eisenträger, Hallgren, Kitaev & Song [213]` (`arXiv:1107.2189`), `Biasse & Song [329]`,
   `Dirichlet`, `Zimmert`, `Kuroda`, `Cramer, Ducas, Peikert & Regev` (`arXiv:1511.04845`)),
   and parametric 4096+ bit & degree-128+ superpolynomial complexity profiles.
2. Exact Algebraic-Number-Theoretic, Dirichlet Unit-Lattice, Compact Power-Product,
   $S$-Unit Kernel, Kuroda, Hasse-CM, & Zimmert Identities:
   - Exact companion multiplication matrices, algebraic norms $|N_{K/\mathbb{Q}}(\varepsilon_i)| = 1$,
     integer inverses $\varepsilon_i \varepsilon_i^{-1} = 1$, trace-zero hyperplane identity
     $\sum_{j=1}^{r_1+r_2} \mathrm{Log}_j(\varepsilon_i) = 0$, coordinate-deletion invariance of
     regulator $R_K = |\det B_K|$, and dual-lattice reciprocity $\det B_K^* = 1 / R_K$.
   - Maximal-order quadratic fundamental units ($D \equiv 1 \pmod 4$ vs. $D \equiv 2,3 \pmod 4$)
     including suborder Pell index $[\mathcal{O}_K^* : \mathbb{Z}[\sqrt{D}]^*] = 3$ on $D = 5, 13, 61$,
     and polynomial-time compact power-product evaluation ($\prod_\ell \gamma_\ell^{e_\ell}$).
   - Dedekind plastic cubic ($\Delta_K = -23$, minimum cubic regulator $R_K \approx 0.28119957$),
     pure cubic $\mathbb{Q}(\sqrt[3]{2})$ with Biasse–Song `[329]` $S$-unit valuation kernel
     $\mathcal{O}_K^* = \ker_{\mathbb{Z}}(V_S)$, and rank-2 totally real cubics ($\Delta_K = 49, 81$).
   - Kuroda's biquadratic regulator formula $R_K = \frac{4}{Q_K} R_1 R_2 R_3$ ($Q_K = 4$) on
     $\mathbb{Q}(\sqrt{2}, \sqrt{3})$ ($d = 4, r = 3$) and rank-4 totally real quintic ($\Delta_K = 14641$).
   - Hasse CM & Sinnott circular-unit formulas $R_K = \frac{2^r}{Q_{\mathrm{Hasse}}} R_{K^+}$ on
     $\mathbb{Q}(\zeta_5), \mathbb{Q}(\zeta_8), \mathbb{Q}(\zeta_7)$, and torsion rank-$0$ fields
     $\mathbb{Q}(i)$ ($w_K = 4$), $\mathbb{Q}(\zeta_3)$ ($w_K = 6$), and $\mathbb{Q}(\sqrt{-5})$ ($w_K = 2$).
3. All 10 Quantum Synthesis Strategies end-to-end.
4. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `cirq.Simulator(dtype=np.complex128)`
   - `tqg.verify_circuit_equivalence`, `TQGSubroutineGate`, `.controlled()`, & `.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, &
     `tqg.value_and_grad` (`adjoint` vs. `parameter_shift`)
   - Finite-shot sampling (`mode="shots"`) & noisy density-matrix simulation with ZNE mitigation
   - `MultiLevelDialectProgram` (`lower_to_logical_ir` + `lower_to_pulse_schedule`), `SubroutineDAG`,
     high-scale 2048/4096-bit & degree-64 QRE, `SubroutineCache`, `DriftAwareCompilationManager`,
     YAML CLI (`info`, `launch`, `export`, `bench`), and `examples/21_unit_group.py`.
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
from tqg.algorithms.algebraic_number_theoretic.unit_group import (
    algebraic_norm_and_inverse_exact,
    compute_s_unit_valuation_kernel_exact,
    compute_torsion_order_exact,
    evaluate_compact_unit_representation,
    multiply_number_field_elements,
    solve_real_quadratic_maximal_order_unit_exact,
)
from tqg.benchmark import render_subroutine_svg_card, run_unit_group_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache
from tqg.cli import main as cli_main
from tqg.dialects import DialectLevel, MultiLevelDialectProgram, UnitGroupDialectOp
from tqg.pulse_control import compile_ir_to_pulse_schedule
from tqg.resource_estimation import estimate_unit_group_resources
from tqg.telemetry import CalibrationTelemetrySnapshot, DriftAwareCompilationManager
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_references_dirichlet_theorems_and_edge_cases() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "unit_group" in slugs

    for alias in (
        "unit_group",
        "unit_group_of_a_number_field",
        "number_field_unit_group",
        "fundamental_units",
        "dirichlet_unit_group",
        "hallgren_unit_group",
        "schmidt_vollmer_unit_group",
        "ehks_unit_group",
        "arbitrary_degree_unit_group",
        "cyclotomic_unit_group",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "unit_group"
        assert entry.title == "Unit Group"
        assert entry.category == "Algebraic and Number Theoretic Algorithms"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_tok in ("50", "116", "213", "329", "49", "131"):
            assert f"[{cite_tok}]" in refs_joined
        assert "1107.2189" in refs_joined and "0912.4807" in refs_joined and "1511.04845" in refs_joined
        assert "Dirichlet" in refs_joined and "Zimmert" in refs_joined and "Kuroda" in refs_joined

    # 1. Verify maximal-order real quadratic solver across D == 1 (mod 4) & D == 2, 3 (mod 4)
    for d_rad, expected_norm, expected_idx in ((5, -1, 3), (2, -1, 1), (3, 1, 1), (13, -1, 3), (21, 1, 3), (61, -1, 3)):
        sol = solve_real_quadratic_maximal_order_unit_exact(d_rad)
        assert sol["fundamental_unit_norm"] == expected_norm
        assert sol["suborder_pell_unit_index"] == expected_idx
        u_info = algebraic_norm_and_inverse_exact(sol["defining_polynomial"], sol["fundamental_unit_coeffs"])
        assert u_info["is_unit"] is True and u_info["norm"] == expected_norm
        assert multiply_number_field_elements(
            sol["defining_polynomial"],
            sol["fundamental_unit_coeffs"],
            u_info["inverse_coeffs"],
        ) == [1, 0]

    # 2. Verify compact representation & S-unit valuation kernel
    ana_61 = tqg.analyze_unit_group("unit_q_sqrt61_compact")
    assert ana_61["compact_representation_verified"] is True
    assert ana_61["all_unit_norms_pm1_verified"] is True
    assert ana_61["regulator_dual_reciprocity_verified"] is True
    assert ana_61["zimmert_bound_verified"] is True

    # High-exponent compact representation (e = 2^60) evaluated in O(log e) modular & log operations
    comp_big = evaluate_compact_unit_representation([1, 0, -2], [([1, 1], 1 << 20), ([1, 1], -(1 << 20) + 2)])
    assert comp_big["is_unit_norm_verified"] is True
    assert np.isclose(abs(comp_big["log_embedding"][0]), 2.0 * math.log(1.0 + math.sqrt(2.0)), atol=1e-9)

    ana_c2 = tqg.analyze_unit_group("cubic_pure_q_cbrt2")
    assert ana_c2["s_unit_kernel_unit_verified"] is True
    assert compute_s_unit_valuation_kernel_exact([[1, 0, 1], [0, 1, 0]]) == [[-1, 0, 1]]

    # 3. Verify Dedekind plastic cubic (Delta=-23), Shanks/Abelian rank-2 cubics, Kuroda biquadratic & quintic
    ana_pl = tqg.analyze_unit_group("cubic_plastic_disc_minus23")
    assert ana_pl["unit_rank"] == 1 and np.isclose(ana_pl["regulator_r"], 0.2811995743, atol=1e-8)
    assert ana_pl["zimmert_bound_verified"] is True

    ana_c49 = tqg.analyze_unit_group("cubic_real_shanks_disc49")
    assert ana_c49["unit_rank"] == 2 and ana_c49["coordinate_deletion_invariance_verified"] is True
    assert np.isclose(ana_c49["regulator_r"], 0.5254546821, atol=1e-8)

    ana_bi = tqg.analyze_unit_group("biquadratic_q_sqrt2_sqrt3")
    assert ana_bi["unit_rank"] == 3 and ana_bi["kuroda_regulator_formula_verified"] is True

    ana_q5 = tqg.analyze_unit_group("quintic_real_disc14641")
    assert ana_q5["unit_rank"] == 4 and ana_q5["coordinate_deletion_invariance_verified"] is True

    # 4. Verify Cyclotomic Hasse-CM & Torsion rank-0 fields
    for cyc_inst, exp_r, exp_w in (("cyclotomic_q_zeta5", 1, 10), ("cyclotomic_q_zeta8", 1, 8), ("cyclotomic_q_zeta7", 2, 14)):
        ana_cyc = tqg.analyze_unit_group(cyc_inst)
        assert ana_cyc["unit_rank"] == exp_r and ana_cyc["torsion_order"] == exp_w
        assert ana_cyc["hasse_cm_regulator_formula_verified"] is True

    for tors_inst, exp_w in (("torsion_gaussian_q_i", 4), ("torsion_eisenstein_q_zeta3", 6), ("torsion_imag_quad_d_minus5", 2)):
        ana_t = tqg.analyze_unit_group(tors_inst)
        assert ana_t["unit_rank"] == 0 and ana_t["torsion_order"] == exp_w
        assert ana_t["regulator_r"] == 1.0 and ana_t["torsion_unit_circle_verified"] is True
        t_chk = compute_torsion_order_exact(ana_t["defining_polynomial"], ana_t["torsion_generator_coeffs"])
        assert t_chk["torsion_order"] == exp_w

    # 5. Parametric 4096-bit & degree-128 regimes + validation guards
    ana_rd4k = tqg.analyze_unit_group("unit_rd_b4096")
    assert ana_rd4k["parametric_only"] is True and ana_rd4k["rounded_regulator"] == 1420
    assert ana_rd4k["complexity_profile"]["in_superpolynomial_quantum_speedup_regime"] is True

    ana_deg128 = tqg.analyze_unit_group("ehks_deg128_unit")
    assert ana_deg128["field_degree"] == 128 and ana_deg128["unit_rank"] == 127

    ana_cy512 = tqg.analyze_unit_group("cyclotomic_m512_unit")
    assert ana_cy512["field_degree"] == 256 and ana_cy512["torsion_order"] == 512

    with pytest.raises(ValueError, match="perfect square"):
        tqg.analyze_unit_group(quadratic_radicand_d=9)
    with pytest.raises(ValueError, match="monic"):
        tqg.analyze_unit_group(defining_polynomial=[2, 0, -1])
    with pytest.raises(ValueError, match="parametric benchmark"):
        tqg.estimate_unit_group("ehks_deg64_unit")


def test_all_ten_synthesis_methods_end_to_end() -> None:
    # 1. Hallgren [50] constant-degree irrational period-lattice HSP
    r1 = tqg.estimate_real_quadratic_unit_group(
        "unit_q_sqrt13_maximal_order",
        method="hallgren_regulator_lattice_hsp",
        qft_qubits_per_coord=4,
    )
    assert r1.diagnostics["dual_basis_full_rank"] is True
    assert np.isclose(r1.diagnostics["estimated_regulator_r"], math.log(0.5 * (3.0 + math.sqrt(13.0))), atol=1e-6)
    assert r1.diagnostics["estimated_fundamental_unit_norms"] == [-1]

    # 2. Schmidt & Vollmer [116] coarse Voronoi HSP (rank 1 & rank 2)
    r2_rq = tqg.estimate_unit_group("unit_q_sqrt3_positive_norm", method="schmidt_vollmer_voronoi_hsp", qft_qubits_per_coord=4)
    assert np.isclose(r2_rq.diagnostics["estimated_regulator_r"], math.log(2.0 + math.sqrt(3.0)), atol=1e-6)
    r2_cub = tqg.estimate_cubic_unit_group("cubic_real_shanks_disc49", method="schmidt_vollmer_voronoi_hsp", qft_qubits_per_coord=3)
    assert r2_cub.diagnostics["estimated_unit_rank"] == 2
    assert np.isclose(r2_cub.diagnostics["estimated_regulator_r"], 0.5254546821, atol=1e-6)

    # 3. EHKS [213] arbitrary-degree Strided-Gaussian HSP (rank 3 biquadratic & rank 4 quintic)
    r3_bi = tqg.estimate_arbitrary_degree_unit_group("biquadratic_q_sqrt2_sqrt3")
    assert r3_bi.diagnostics["estimated_unit_rank"] == 3
    assert np.isclose(r3_bi.diagnostics["estimated_regulator_r"], 2.660898580, atol=1e-5)

    r3_q5 = tqg.estimate_arbitrary_degree_unit_group("quintic_real_disc14641")
    assert r3_q5.diagnostics["estimated_unit_rank"] == 4
    assert np.isclose(r3_q5.diagnostics["estimated_regulator_r"], 1.635694126, atol=1e-5)

    # 4. Biasse & Song [329] S-unit valuation-kernel HSP
    r4 = tqg.estimate_cubic_unit_group("cubic_pure_q_cbrt2", method="biasse_song_s_unit_kernel_hsp")
    assert np.isclose(r4.diagnostics["s_unit_kernel_zero_valuation_prob"], 1.0, atol=1e-9)
    assert r4.diagnostics["s_unit_kernel_basis"] == [[-1, 0, 1]]
    assert np.isclose(r4.diagnostics["estimated_regulator_r"], math.log(1.0 + 2.0 ** (1.0 / 3.0) + 4.0 ** (1.0 / 3.0)), atol=1e-6)

    # 5. Kitaev clean-ancilla Archimedean character QPE
    r5 = tqg.estimate_unit_group("unit_q_sqrt17_dyadic", method="kitaev_archimedean_character_qpe", qpe_bits=5)
    assert np.isclose(r5.diagnostics["clean_ancilla_zero_probability"], 1.0, atol=1e-10)
    assert np.isclose(r5.diagnostics["estimated_regulator_r"], math.log(4.0 + math.sqrt(17.0)), atol=1e-6)

    # 6. Cyclotomic circular-unit Galois QFT
    r6 = tqg.estimate_cyclotomic_unit_group("cyclotomic_q_zeta7", qft_qubits_per_coord=3)
    assert r6.diagnostics["estimated_torsion_order"] == 14
    assert np.isclose(r6.diagnostics["estimated_regulator_r"], 2.101818728, atol=1e-5)

    # 7. Torsion roots-of-unity multiplicative-order QPE
    for t_inst, w_exp in (("torsion_gaussian_q_i", 4), ("torsion_eisenstein_q_zeta3", 6), ("torsion_imag_quad_d_minus5", 2)):
        r7 = tqg.estimate_torsion_unit_group(t_inst, qpe_bits=5)
        assert r7.diagnostics["estimated_torsion_order"] == w_exp
        assert r7.diagnostics["estimated_unit_rank"] == 0

    # 8. Zero-Toffoli dyadic unit-lattice circuit
    r8 = tqg.estimate_unit_group("unit_q_sqrt17_dyadic", method="compiled_dyadic_unit_lattice_circuit", dyadic_phase_qubits=5)
    assert r8.diagnostics["estimated_rounded_regulator"] == 2

    # 9. DQC1 regulator trace witness
    r9 = tqg.estimate_unit_group("unit_q_sqrt5_golden", method="dqc1_regulator_trace_witness", dqc1_mixed_qubits=2)
    assert np.isclose(r9.diagnostics["estimated_regulator_r"], math.log(0.5 * (1.0 + math.sqrt(5.0))), atol=1e-6)

    # 10. Semiclassical regulator interferometer (real & imag quadratures)
    reg_17 = math.log(4.0 + math.sqrt(17.0))
    r10_re = tqg.estimate_unit_group(
        "regulator_witness_d17",
        evaluation_angle=0.6,
        quadrature="real",
        method="semiclassical_regulator_interferometer",
    )
    r10_im = tqg.estimate_unit_group(
        "regulator_witness_d17",
        evaluation_angle=0.6,
        quadrature="imag",
        method="semiclassical_regulator_interferometer",
    )
    assert np.isclose(r10_re.diagnostics["estimated_phase_overlap"], math.cos(0.6 * reg_17), atol=1e-9)
    assert np.isclose(r10_im.diagnostics["estimated_phase_overlap"], math.sin(0.6 * reg_17), atol=1e-9)


def test_multi_sdk_parity_equivalence_controls_symbolic_gradients_and_zne() -> None:
    # 1. Exact 4-SDK circuit parity + tqg.verify_circuit_equivalence + Cirq complex128 simulator + TQGSubroutineGate
    subs_dy = {
        sdk: tqg.build_unit_group_subroutine(
            "unit_q_sqrt17_dyadic",
            method="compiled_dyadic_unit_lattice_circuit",
            dyadic_phase_qubits=4,
            source_language=sdk,
        )
        for sdk in ("qiskit", "cirq", "pennylane", "qrisp")
    }
    for sdk_other in ("cirq", "pennylane", "qrisp"):
        eq = tqg.verify_circuit_equivalence(subs_dy["qiskit"].ir, subs_dy[sdk_other].ir)
        assert eq.equivalent_up_to_global_phase is True, f"Equivalence mismatch between qiskit and {sdk_other}: {eq}"

    cirq_sim = cirq.Simulator(dtype=np.complex128)
    cirq_circ = subs_dy["cirq"].to_cirq_circuit()
    sv_cirq = cirq_sim.simulate(cirq_circ).final_state_vector
    c_gate = subs_dy["cirq"].to_cirq_gate()
    qs_g = cirq.LineQubit.range(subs_dy["cirq"].num_qubits)
    sv_gate = cirq_sim.simulate(cirq.Circuit(c_gate.on(*qs_g))).final_state_vector
    assert np.isclose(abs(np.vdot(sv_cirq, sv_gate)), 1.0, atol=1e-11)

    for sdk_exec in ("qiskit", "cirq"):
        r_sdk = tqg.estimate_unit_group(
            "unit_q_sqrt17_dyadic",
            method="compiled_dyadic_unit_lattice_circuit",
            source_language=sdk_exec,
            target_language=sdk_exec,
        )
        assert r_sdk.diagnostics["estimated_rounded_regulator"] == 2

    # 2. .controlled() & .inverse() algebraic identity U * U^\dagger == I
    base_sub = tqg.build_unit_group_subroutine(
        "regulator_witness_d17",
        evaluation_angle=0.7,
        register_mode="full_register",
        method="semiclassical_regulator_interferometer",
    )
    ctrl_sub = base_sub.controlled(1)
    assert ctrl_sub.num_qubits == base_sub.num_qubits + 1
    inv_sub = base_sub.inverse()
    roundtrip_ir = tqg.QuantumIRCircuit(
        num_qubits=base_sub.num_qubits,
        instructions=list(base_sub.ir.instructions) + list(inv_sub.ir.instructions),
    )
    id_ir = tqg.QuantumIRCircuit(num_qubits=base_sub.num_qubits, instructions=[])
    assert tqg.verify_circuit_equivalence(roundtrip_ir, id_ir).equivalent_up_to_global_phase is True

    # 3. Symbolic SymPy evaluation_angle="theta", OpenQASM 3.0, .bind_parameters(), & value_and_grad parity
    sym_subs = {
        sdk_sym: tqg.build_unit_group_subroutine(
            "regulator_witness_d17",
            evaluation_angle="theta",
            register_mode="full_register",
            method="semiclassical_regulator_interferometer",
            source_language=sdk_sym,
        )
        for sdk_sym in ("qiskit", "cirq", "pennylane")
    }
    for sdk_sym, sym_sub in sym_subs.items():
        assert sym_sub.ir.is_parameterized is True and sym_sub.free_parameters == ("theta",)
        qasm3_str = sym_sub.to_language("openqasm3")
        assert "OPENQASM 3.0" in qasm3_str and "theta" in qasm3_str

    theta_val = 0.55
    reg_17 = math.log(4.0 + math.sqrt(17.0))
    for sdk_sym, sym_sub in sym_subs.items():
        bound_sub = sym_sub.bind_parameters({"theta": theta_val})
        assert bound_sub.ir.is_parameterized is False
        v_adj, g_adj = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="adjoint")
        v_ps, g_ps = tqg.value_and_grad(sym_sub, {"ZI": 1.0}, {"theta": theta_val}, method="parameter_shift")
        assert np.isclose(v_adj, math.cos(reg_17 * theta_val), atol=1e-9), f"{sdk_sym} value mismatch"
        assert np.isclose(v_adj, v_ps, atol=1e-9)
        assert np.isclose(float(np.asarray(g_adj).ravel()[0]), -reg_17 * math.sin(reg_17 * theta_val), atol=1e-8)
        assert np.allclose(g_ps, g_adj, atol=1e-8)

    # 4. Finite-shot sampling (mode="shots") & noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_unit_group(
        "unit_q_sqrt17_dyadic",
        method="compiled_dyadic_unit_lattice_circuit",
        dyadic_phase_qubits=5,
        mode="shots",
        shots=2048,
    )
    assert r_shots.diagnostics["estimated_rounded_regulator"] == 2

    r_zne = tqg.estimate_unit_group(
        "regulator_witness_d17",
        trial_wavevector=0.0,
        method="semiclassical_regulator_interferometer",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
    )
    assert len(r_zne.expectation_values) == 1 and len(r_zne.unmitigated_expectation_values) == 1
    assert abs(r_zne.expectation_values[0] - 1.0) <= abs(r_zne.unmitigated_expectation_values[0] - 1.0) + 1e-6


def test_dialects_pulse_dag_qre_cache_telemetry_cli_and_example(tmp_path: Path) -> None:
    # 1. MultiLevelDialectProgram (UnitGroupDialectOp -> Logical IR -> Pulse Schedule + defcal)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        level=DialectLevel.ALGORITHMIC,
        ops=[UnitGroupDialectOp(qubits=(0, 1), instance="regulator_witness_d17", trial_wavevector=0.0)],
        name="unit_group_dialect_test",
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
            "name": "unit_group_witness_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "unit_group",
                    "targets": "probe",
                    "instance": "regulator_witness_d17",
                    "trial_wavevector": 0.0,
                    "method": "semiclassical_regulator_interferometer",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert np.isclose(dag_res.expectation_values[0], 1.0, atol=1e-9)

    # 3. High-scale QRE & compilation_mode="resource_only" at 2048/4096 bits & degree 64
    sub_ro = tqg.build_unit_group_subroutine(
        "hallgren_unit_2048",
        method="hallgren_regulator_lattice_hsp",
        compilation_mode="resource_only",
    )
    qre_dict = sub_ro.diagnostics["resource_estimate"]
    assert qre_dict["total_logical_qubits"] > 12_000
    assert qre_dict["physical_qubits_est"] > 5_000_000

    qre_hallgren = estimate_unit_group_resources(4096, method="hallgren_regulator_lattice_hsp")
    qre_sv = estimate_unit_group_resources(4096, method="schmidt_vollmer_voronoi_hsp")
    assert qre_sv.total_logical_qubits < qre_hallgren.total_logical_qubits
    assert qre_sv.toffoli_gates < qre_hallgren.toffoli_gates

    qre_ehks = estimate_unit_group_resources("ehks_deg64_unit", method="ehks_continuous_gaussian_hsp")
    assert qre_ehks.total_logical_qubits > 50_000

    qre_dy = estimate_unit_group_resources("unit_rd_b4096", method="compiled_dyadic_unit_lattice_circuit")
    assert qre_dy.toffoli_gates == 0

    # 4. Pareto benchmark & SVG resource card
    pts = run_unit_group_benchmark("unit_q_sqrt13_maximal_order")
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)
    svg = render_subroutine_svg_card(tqg.build_unit_group_subroutine("unit_q_sqrt17_dyadic"))
    assert "<svg" in svg and "unit_group" in svg

    # 5. SubroutineCache & DriftAwareCompilationManager
    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "ug_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="unit_group",
        parameters={"instance": "unit_q_sqrt17_dyadic"},
        hyperparameters={"method": "compiled_dyadic_unit_lattice_circuit", "dyadic_phase_qubits": 5},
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

    # 6. CLI commands (`info`, `launch`, `export`, `bench`) & `examples/21_unit_group.py`
    assert cli_main(["info", "unit_group"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "hallgren_unit_group_d13_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "unit_group_dyadic_d17_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "unit_group_dyadic_d17_cirq.yaml"), "--format", "openqasm2"]) == 0
    assert cli_main(["bench", "--algorithm", "unit_group", "--json"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "21_unit_group.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Example failed:\n{proc.stderr}\n{proc.stdout}"
    assert "2048-bit Hallgren [50] qubits=" in proc.stdout
