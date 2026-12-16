"""Comprehensive verification suite for *Matrix Elements and Multiplicity Coefficients
of Group Representations* (`matrix_elements_and_multiplicity_coefficients_of_group_representations`):
- Quantum Algorithm Zoo metadata, category, speedup, aliases, and all 6 cited references
- Exact hook-length, Weyl dimension, Young-Yamanouchi homomorphism, Grand Orthogonality & edge cases
- Beals QFT_{S_n}, Jordan A_n self-conjugate Clifford splitting, BCH Schur transform, Gelfand-Tsetlin SU(3),
  zero-Toffoli Spin(2m) Majorana Givens spinors, and Clements exterior Slater-determinant matchgates
- Kronecker (including g=2 in S_5), Littlewood-Richardson (including c=2 in S_6), Kostka, Plethysm
  (S_b wr S_a), Character Row Sums, and Grover-QAE multiplicity estimation
- Native multi-SDK parity (`qiskit`, `cirq`, `pennylane`, `qrisp`) + `TQGSubroutineGate`
- `.controlled()` and `.inverse()` algebraic verification
- Symbolic `SymPy` OpenQASM 3.0 round-trip & analytic PennyLane Parameter-Shift Lie-derivative gradients
- Shot sampling, depolarizing Kraus noise & Zero-Noise Extrapolation (ZNE) error mitigation
- `GroupRepresentationDialectOp`, `SubroutineDAG`, high-scale QRE (`S_190`, `SU(8)`, `SO(200)`),
  compilation cache, Pareto benchmarks, SVG cards, CLI (`tqg`), and `examples/14_group_representations.py`.
"""

from __future__ import annotations

import cmath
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
from tqg.algorithms.algebraic_number_theoretic.group_representations import (
    ALGO_SLUG,
    GroupRepresentations,
    analyze_group_representation,
    build_beals_symmetric_qft_matrix,
    enumerate_partitions,
    hook_length_dimension,
    is_self_conjugate_partition,
    weyl_unitary_irrep_dimension,
    young_orthogonal_irrep_matrix,
)
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients


def test_zoo_catalog_metadata_aliases_and_references() -> None:
    entry = tqg.ZooRegistry.get_entry(ALGO_SLUG)
    assert entry.title == "Matrix Elements and Multiplicity Coefficients of Group Representations"
    assert entry.category == "Algebraic and Number Theoretic Algorithms"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}

    refs_joined = " ".join(entry.key_references)
    for cite_tag in ("[196]", "[197]", "[106]", "[460]", "[516]", "[515]"):
        assert cite_tag in refs_joined

    for alias in (
        "group_representations",
        "irreducible_representations",
        "kronecker_coefficients",
        "schur_transform",
        "young_yamanouchi",
        "gelfand_tsetlin",
        "littlewood_richardson",
        "plethysm_coefficients",
        "kostka_numbers",
    ):
        assert tqg.ZooRegistry.resolve_slug(alias) == ALGO_SLUG

    sub_node = tqg.load_subroutine("group_representations")
    assert isinstance(sub_node, GroupRepresentations)
    assert set(GroupRepresentations.available_engines()) == {"cirq", "pennylane", "qiskit", "qrisp"}


def test_exact_representation_theorems_and_validation_edge_cases() -> None:
    # 1. Burnside / Peter-Weyl sum of squares: sum_{lam |- n} d_lam^2 == n!
    for n in range(1, 7):
        lams = enumerate_partitions(n)
        assert sum(hook_length_dimension(lam) ** 2 for lam in lams) == math.factorial(n)

    # 2. Weyl dimension formula for SU(3) fundamental (3), symmetric (6), and adjoint octet (8)
    assert weyl_unitary_irrep_dimension((1,), 3) == 3
    assert weyl_unitary_irrep_dimension((2,), 3) == 6
    assert weyl_unitary_irrep_dimension((2, 1), 3) == 8
    assert is_self_conjugate_partition((3, 2, 1)) is True
    assert is_self_conjugate_partition((3, 1)) is False

    # 3. Young-Yamanouchi homomorphism & Beals QFT_{S_3} block-diagonalization
    m_p1 = young_orthogonal_irrep_matrix((3, 1), (1, 2, 3, 0))
    m_p2 = young_orthogonal_irrep_matrix((3, 1), (1, 0, 3, 2))
    m_prod = young_orthogonal_irrep_matrix((3, 1), tuple([1, 2, 3, 0][k] for k in (1, 0, 3, 2)))
    assert np.allclose(m_prod, m_p1 @ m_p2, atol=1e-12)

    qft3 = build_beals_symmetric_qft_matrix(3)["u_qft"]
    assert np.allclose(qft3 @ qft3.conj().T, np.eye(6), atol=1e-12)

    # 4. Edge cases: 1D sign representation of S_3 on odd permutation gives -1.0
    sign_res = tqg.estimate_irrep_matrix_element(
        None,
        problem_type="symmetric_irrep_element",
        partition=(1, 1, 1),
        permutation=(1, 0, 2),
        row_index=0,
        col_index=0,
    )
    assert np.isclose(sign_res.diagnostics["estimated_value_real"], -1.0, atol=1e-12)

    # Odd permutation rejected for alternating group A_n
    with pytest.raises(ValueError, match="even permutation"):
        tqg.analyze_group_representation(
            None,
            problem_type="alternating_irrep_element",
            partition=(2, 1),
            permutation=(1, 0, 2),
        )


def test_symmetric_alternating_unitary_spinor_and_slater_matrix_elements() -> None:
    # 1. Young-Yamanouchi vs Beals QFT_{S_n} exact agreement on off-diagonal S_3 (2,1)_{1,0} = +sqrt(3)/2
    yy = tqg.estimate_irrep_matrix_element("s3_standard_offdiag_2_1", method="young_yamanouchi_direct")
    bqft = tqg.estimate_irrep_matrix_element("s3_standard_offdiag_2_1", method="beals_symmetric_qft")
    assert np.isclose(yy.diagnostics["estimated_value_real"], math.sqrt(3.0) / 2.0, atol=1e-10)
    assert np.isclose(bqft.diagnostics["estimated_value_real"], math.sqrt(3.0) / 2.0, atol=1e-10)

    # 2. S_5 5D staircase (3,2) off-diagonal matrix element
    s5_res = tqg.estimate_irrep_matrix_element("s5_hard_staircase_3_2", method="young_yamanouchi_direct")
    assert np.isclose(
        s5_res.diagnostics["estimated_value_real"],
        s5_res.diagnostics["exact_value_real"],
        atol=1e-10,
    )

    # 3. Alternating Group A_3 ~= Z_3 self-conjugate split (2,1)^+ (complex cube root of unity!)
    a3_re = tqg.estimate_irrep_matrix_element("a3_cyclic_chiral_2_1_plus", quadrature="real")
    a3_im = tqg.estimate_irrep_matrix_element("a3_cyclic_chiral_2_1_plus", quadrature="imag")
    assert np.isclose(a3_re.diagnostics["estimated_value_real"], -0.5, atol=1e-10)
    assert np.isclose(abs(a3_im.diagnostics["estimated_value_imag"]), math.sqrt(3.0) / 2.0, atol=1e-10)

    # 4. Bacon-Chuang-Harrow Schur transform vs Jordan Gelfand-Tsetlin direct on U(2) (2,1) & SU(3) octet!
    sw_u2 = tqg.estimate_irrep_matrix_element("su2_mixed_doublet_2_1", method="schur_weyl_transform")
    gt_u2 = tqg.estimate_irrep_matrix_element("su2_mixed_doublet_2_1", method="gelfand_tsetlin_lie_direct")
    assert np.isclose(sw_u2.diagnostics["estimated_value_real"], gt_u2.diagnostics["estimated_value_real"], atol=1e-10)
    assert np.isclose(sw_u2.diagnostics["estimated_value_imag"], gt_u2.diagnostics["estimated_value_imag"], atol=1e-10)

    su3_oct = tqg.estimate_irrep_matrix_element("su3_adjoint_octet_2_1", method="gelfand_tsetlin_lie_direct")
    assert np.isclose(su3_oct.diagnostics["estimated_value_real"], su3_oct.diagnostics["exact_value_real"], atol=1e-10)
    assert np.isclose(su3_oct.diagnostics["estimated_value_imag"], su3_oct.diagnostics["exact_value_imag"], atol=1e-10)

    # 5. SO(6)/Spin(6) Dirac spinor (with negative double-cover sheet branch) & U(4) exterior Slater determinant
    so6_res = tqg.estimate_irrep_matrix_element("so6_dirac_spinor", method="spinor_majorana_pauli_network")
    assert so6_res.diagnostics["toffoli_free"] is True
    assert np.isclose(so6_res.diagnostics["estimated_value_real"], so6_res.diagnostics["exact_value_real"], atol=1e-10)
    assert np.isclose(so6_res.diagnostics["estimated_value_imag"], so6_res.diagnostics["exact_value_imag"], atol=1e-10)

    ext_res = tqg.estimate_irrep_matrix_element("u4_exterior_wedge2_slater", method="fermionic_givens_exterior")
    assert np.isclose(ext_res.diagnostics["estimated_value_real"], ext_res.diagnostics["exact_value_real"], atol=1e-10)
    assert np.isclose(ext_res.diagnostics["estimated_value_imag"], ext_res.diagnostics["exact_value_imag"], atol=1e-10)


def test_kronecker_lr_kostka_plethysm_row_sum_and_qae_multiplicities() -> None:
    # 1. Higher-multiplicity S_5 Kronecker g((3,2),(3,1,1),(3,1,1)) == 2 via Jucys-Murphy GPE & Subgroup GPE
    kr_jm = tqg.estimate_kronecker_coefficient("kronecker_s5_mult2_32_311_311", method="kronecker_jucys_murphy_gpe")
    assert np.isclose(kr_jm.diagnostics["estimated_multiplicity"], 2.0, atol=1e-10)
    assert np.isclose(kr_jm.diagnostics["estimated_normalized_kronecker_prob"], 0.4, atol=1e-10)
    assert kr_jm.diagnostics["estimated_multiplicity_rounded"] == 2

    kr_sub = tqg.estimate_kronecker_coefficient("kronecker_s3_21_21_21", method="subgroup_multiplicity_gpe")
    assert np.isclose(kr_sub.diagnostics["estimated_multiplicity"], 1.0, atol=1e-10)

    # 2. Tapered Grover-QAE on Kronecker witness space
    kr_qae = tqg.estimate_kronecker_coefficient(
        "kronecker_s3_21_21_21",
        method="multiplicity_qae",
        qae_ancillas=5,
    )
    assert abs(kr_qae.diagnostics["estimated_multiplicity"] - 1.0) < 0.15

    # 3. Littlewood-Richardson c^{(3,2,1)}_{(2,1),(2,1)} == 2 in S_6!
    lr_s6 = tqg.estimate_multiplicity_coefficient("littlewood_richardson_s6_mult2_321_21_21")
    assert np.isclose(lr_s6.diagnostics["estimated_multiplicity"], 2.0, atol=1e-10)

    # 4. Kostka K_{(3,1),(2,1,1)} == 2, Plethysm a^{(2,2)}_{(2)[(2)]} == 1, Character Row Sum R_{(2,2)} == 3!
    kostka_res = tqg.estimate_multiplicity_coefficient("kostka_s4_31_weight_211")
    assert np.isclose(kostka_res.diagnostics["estimated_multiplicity"], 2.0, atol=1e-10)

    pleth_res = tqg.estimate_multiplicity_coefficient("plethysm_s4_sym2_sym2_22")
    assert np.isclose(pleth_res.diagnostics["estimated_multiplicity"], 1.0, atol=1e-10)

    row_res = tqg.estimate_multiplicity_coefficient("character_row_sum_s4_22")
    assert np.isclose(row_res.diagnostics["estimated_multiplicity"], 3.0, atol=1e-10)


def test_multi_sdk_parity_controlled_and_inverse_algebra() -> None:
    vals_re: list[float] = []
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        sub = tqg.build_group_representation_subroutine(
            "so4_chiral_spinor_plus",
            method="spinor_majorana_pauli_network",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        assert sub.source_language == sdk
        res = tqg.estimate_irrep_matrix_element(
            "so4_chiral_spinor_plus",
            method="spinor_majorana_pauli_network",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else "qiskit",
        )
        vals_re.append(float(res.diagnostics["estimated_value_real"]))

    for v in vals_re[1:]:
        assert np.isclose(v, vals_re[0], atol=1e-10)

    # Verify TQGSubroutineGate inside a Cirq circuit, plus .inverse() and .controlled()!
    sub_yy = tqg.build_group_representation_subroutine(
        "s3_standard_2_1",
        method="young_yamanouchi_direct",
        source_language="cirq",
        target_language="cirq",
    )
    c_gate = sub_yy.to_cirq_gate()
    qs = cirq.LineQubit.range(sub_yy.num_qubits)
    u_fwd = cirq.unitary(cirq.Circuit(c_gate.on(*qs)))
    u_inv = cirq.unitary(sub_yy.inverse().to_cirq_circuit(qs))
    assert np.allclose(u_fwd @ u_inv, np.eye(1 << sub_yy.num_qubits), atol=1e-10)

    sub_ctrl = sub_yy.controlled(num_ctrl_qubits=1, ctrl_state=1)
    assert sub_ctrl.num_qubits == sub_yy.num_qubits + 1
    u_ctrl = cirq.unitary(sub_ctrl.to_cirq_circuit())
    half = 1 << sub_yy.num_qubits
    assert np.allclose(u_ctrl[:half, :half], np.eye(half), atol=1e-10)
    assert np.allclose(u_ctrl[half:, half:], u_fwd, atol=1e-10)


def test_symbolic_openqasm3_and_pennylane_parameter_shift_gradients() -> None:
    theta = sp.Symbol("theta", real=True)
    sub_sym = tqg.build_group_representation_subroutine(
        "so4_chiral_spinor_plus",
        method="spinor_majorana_pauli_network",
        evaluation_angle=theta,
        symbolic_parameters=True,
        source_language="pennylane",
    )
    assert sub_sym.ir.is_parameterized
    qasm3_txt = sub_sym.to_language("openqasm3")
    assert "OPENQASM 3.0;" in qasm3_txt and "input float[64] theta;" in qasm3_txt

    th0 = 0.65
    g_ps = compute_observable_gradients(sub_sym, {"theta": th0}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sub_sym, {"theta": th0}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    bound = sub_sym.bind_parameters({"theta": th0})
    assert not bound.ir.is_parameterized


def test_shot_sampling_and_zne_error_mitigation() -> None:
    shot_res = tqg.estimate_kronecker_coefficient(
        "kronecker_s3_21_21_21",
        mode="shots",
        shots=4096,
    )
    assert abs(shot_res.diagnostics["estimated_multiplicity"] - 1.0) < 0.12

    noisy_unmit = tqg.estimate_irrep_matrix_element(
        "s3_standard_offdiag_2_1",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=False,
    )
    noisy_zne = tqg.estimate_irrep_matrix_element(
        "s3_standard_offdiag_2_1",
        mode="density_matrix",
        two_qubit_depolarizing=0.02,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    exact_v = math.sqrt(3.0) / 2.0
    err_unmit = abs(noisy_unmit.expectation_values[0] - exact_v)
    err_zne = abs(noisy_zne.expectation_values[0] - exact_v)
    assert err_zne < err_unmit


def test_dialect_lowering_dag_workflow_qre_cache_and_cli() -> None:
    # 1. Multi-level Dialect lowering
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=2,
        level=tqg.DialectLevel.ALGORITHMIC,
        ops=[
            tqg.GroupRepresentationDialectOp(
                qubits=(0, 1),
                instance="s3_standard_2_1",
                method="young_yamanouchi_direct",
            )
        ],
    )
    ir_low = prog.lower_to_logical_ir()
    assert ir_low.num_qubits == 2 and len(ir_low.instructions) > 0

    # 2. Declarative SubroutineDAG execution
    dag = tqg.SubroutineDAG.from_dict(
        {
            "name": "group_rep_pipeline",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "group_representations",
                    "targets": "probe",
                    "instance": "s3_standard_2_1",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert np.isclose(dag_res.expectation_values[0], -0.5, atol=1e-10)

    # 3. High-scale analytical QRE & resource_only mode (S_190, SU(8) k=120, SO(200))
    ana_big = analyze_group_representation("jordan_sn_staircase_n190")
    assert ana_big["exact_available"] is False
    assert ana_big["log10_irrep_dimension"] > 140.0

    qre_s190 = tqg.estimate_group_representation_resources("jordan_sn_staircase_n190")
    qre_so200 = tqg.estimate_group_representation_resources("spinor_so200_majorana", method="spinor_majorana_pauli_network")
    assert qre_s190.total_logical_qubits > 500 and qre_s190.physical_qubits_est > 100_000
    assert qre_so200.logical_data_qubits == 100 and qre_so200.toffoli_gates == 0

    ro_gt = tqg.compile_subroutine(
        {
            "algorithm": ALGO_SLUG,
            "parameters": {"instance": "schur_su8_polyweight_n120"},
            "compilation": {"compilation_mode": "resource_only"},
        }
    )
    ro_sw = tqg.compile_subroutine(
        {
            "algorithm": ALGO_SLUG,
            "parameters": {"instance": "schur_su8_polyweight_n120"},
            "hyperparameters": {"method": "schur_weyl_transform"},
            "compilation": {"compilation_mode": "resource_only"},
        }
    )
    assert ro_gt.ir.metadata["compilation_mode"] == "resource_only"
    assert ro_gt.num_qubits > 100 and ro_sw.num_qubits > ro_gt.num_qubits

    # 4. Compilation cache, Pareto benchmark & SVG card
    s_cached1 = tqg.compile_subroutine({"algorithm": "group_representations", "parameters": {"instance": "s3_standard_2_1"}}, use_cache=True)
    s_cached2 = tqg.compile_subroutine({"algorithm": "group_representations", "parameters": {"instance": "s3_standard_2_1"}}, use_cache=True)
    assert s_cached2.diagnostics.get("cache_hit") in ("memory", "disk") and s_cached2.ir == s_cached1.ir

    pts = tqg.run_group_representations_benchmark("s3_standard_2_1")
    assert len(pts) >= 2 and any(p.pareto_optimal for p in pts)
    svg = tqg.render_subroutine_svg_card(s_cached1)
    assert "<svg" in svg

    # 5. CLI (`info`, `launch`, `bench`) and example script
    repo_root = Path(__file__).resolve().parents[1]
    assert cli_main(["info", "group_representations"]) == 0
    assert cli_main(["launch", str(repo_root / "configs" / "symmetric_group_young_yamanouchi_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(repo_root / "configs" / "spinor_majorana_so4_cirq.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "group_representations", "--json"]) == 0

    ex_proc = subprocess.run(
        [sys.executable, str(repo_root / "examples" / "14_group_representations.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ex_proc.returncode == 0, ex_proc.stderr
    assert "S_190 Staircase QRE" in ex_proc.stdout
