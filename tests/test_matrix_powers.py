r"""Comprehensive verification & validation suite for *Matrix Powers* (`matrix_powers`).

Covers:
1. Quantum Algorithm Zoo catalog registration, `Superpolynomial` speedup metadata, aliases,
   verified Zoo references [12, 18, 58, 59, 60, 104, 244, 263, 382, 433, 527], quadratic
   $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ Chebyshev monomial degree bounds, and $N = 2^{500}$
   analytical Krawtchouk hypercube scaling.
2. Janzing & Wocjan $\mathsf{PromiseBQP}$-Complete Sparse Matrix Powers [Zoo #60, `arXiv:quant-ph/0606229`]:
   - Positive & negative diagonal entries $(A^3)_{00} = +6$ and $(A^3)_{22} = -4$ plus off-diagonal
     $(A^3)_{03} = -5$ on ternary $\{-1, 0, 1\}$ symmetric matrices across `chebyshev_qsvt_walk`,
     `cfree_prep_pauli_lcu`, `exact_chebyshev_walk_lcu`, `block_encoding_power_interferometer`,
     `fourier_cauchy_lcu`, and `janzing_wocjan_qpe`.
   - Strict 2Q-gate and depth reduction of uncontrolled-`PREP` conjugation (`cfree_prep_pauli_lcu`)
     vs sequential block-encoding powers (`block_encoding_power_interferometer`).
   - Simultaneous moment table $\{(A^p)_{ij}\}_{p=0}^m$ & phase convergence in `janzing_wocjan_qpe`
     (both diagonal and single-circuit uncontrolled-QPE off-diagonal!).
   - Feynman–Kitaev circuit-clock reduction (`feynman_clock_8`): $\langle 111 | A_{\text{clock}}^3 | 000 \rangle = 1.0$.
3. Quadratic Chebyshev Truncation, State Action + Amplitude Amplification, & Coherent QAE:
   - High power $m = 16$ approximated via degree $d = 8 < 16$ in `chebyshev_qsvt_walk`.
   - Block-encoded `apply_matrix_power` preparing $A^3 |v\rangle / \|A^3 |v\rangle\|_2$ with coherent
     Brassard–Høyer–Mosca–Tapp Amplitude Amplification (`amplify=True`) boosting success probability.
   - Coherent Quantum Amplitude Estimation (`qae_matrix_power` [Zoo #18]) precision scaling.
4. Complex Hermitian Peierls Flux, Non-Hermitian Directed & Jordan–Wielandt SVD Powers,
   Random-Walk Mixing Discrepancies [Zoo #58], `scipy.sparse` & Non-Power-of-2 $\mathsf{DQC1}$ Traces:
   - Complex off-diagonal real & imaginary quadratures on `hermitian_chiral_flux_4`.
   - Directed $(A^2)_{02}$ and singular-value $((A^\dagger A)^1)_{00}, (A(A^\dagger A)^1)_{01}$ on `directed_non_hermitian_4`.
   - Bottleneck Markov mixing discrepancy $(P^3)_{0,1} - (P^3)_{7,1}$ on `markov_barbell_8` (`szegedy_random_walk_power`).
   - Non-power-of-2 ($N = 6$) `triangle_prism_6` $\mathsf{DQC1}$ trace (`dqc1_schatten_trace`) & `scipy.sparse.csr_matrix`.
5. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `evaluation_angle="tau"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift moment extraction
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `MatrixPowersDialectOp`,
     `SubroutineDAG`, $N = 2^{500}$ Fault-Tolerant QRE, Disk Cache, YAML CLI (`info`, `launch`, `export`, `bench`),
     and `examples/10_matrix_powers.py`.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np
import scipy.sparse

import tqg
from tqg.algorithms.approximation_simulation.matrix_powers import (
    compute_chebyshev_monomial_coefficients,
    compute_hypercube_walk_moment_exact,
    estimate_chebyshev_monomial_degree,
)
from tqg.benchmark import run_matrix_powers_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_matrix_powers_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_chebyshev_degree_bounds_and_hypercube_500d_scaling() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "matrix_powers" in slugs

    for alias in (
        "matrix_powers",
        "matrix_power",
        "janzing_wocjan",
        "janzing_wocjan_matrix_powers",
        "sparse_matrix_powers",
        "matrix_power_element",
        "matrix_power_trace",
        "schatten_moment",
        "chebyshev_matrix_power",
        "random_walk_mixing",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "matrix_powers"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("12", "18", "58", "59", "60", "104", "244", "263", "382", "433", "527"):
            assert f"[{cite_num}]" in refs_joined

    # Verify exact binomial-Chebyshev expansion of x^m on [-1, 1] and O(sqrt(m log(1/eps))) degree bound!
    xs = np.linspace(-1.0, 1.0, 41)
    for m_chk in (0, 1, 2, 5, 8):
        _, one_sided, tail_0 = compute_chebyshev_monomial_coefficients(m_chk)
        assert abs(tail_0) < 1e-14
        cheb_vals = np.polynomial.chebyshev.chebval(xs, one_sided)
        assert np.allclose(cheb_vals, xs**m_chk, atol=1e-13)

    d_400 = estimate_chebyshev_monomial_degree(400, error_budget=1e-4)
    assert d_400 < 95  # O(sqrt(400 * 2 * ln(2e4))) ~ 89 << 400!
    _, trunc_coeffs, tail_400 = compute_chebyshev_monomial_coefficients(400, max_degree=d_400)
    assert tail_400 <= 1e-4
    assert np.max(np.abs(np.polynomial.chebyshev.chebval(xs, trunc_coeffs) - (xs**400))) <= 1e-4

    # Verify analytical Krawtchouk hypercube moment formula matches dense matrix power at n=4, and scales to n=500!
    ana_h4 = tqg.analyze_matrix_powers("hypercube_walk_4d", power=6)
    kraw_h4_diag = compute_hypercube_walk_moment_exact(4, 6, hamming_distance=0, normalized_walk=True)
    kraw_h4_d2 = compute_hypercube_walk_moment_exact(4, 6, hamming_distance=2, normalized_walk=True)
    r_h4_d2 = tqg.analyze_matrix_powers("hypercube_walk_4d", power=6, problem_type="off_diagonal_element", row_index="0000", col_index="0011")
    assert np.isclose(ana_h4["diagonal_element_ii"]["real"], kraw_h4_diag, atol=1e-13)
    assert np.isclose(r_h4_d2["matrix_element_ij"]["real"], kraw_h4_d2, atol=1e-13)

    ana_500 = tqg.analyze_matrix_powers("hypercube_walk_500d", power=8)
    assert ana_500["exact_available"] is True and ana_500["analytical_krawtchouk_exact"] is True
    assert ana_500["num_qubits"] == 500 and ana_500["max_row_sparsity"] == 500
    assert ana_500["diagonal_element_ii"]["real"] > 0.0


def test_janzing_wocjan_bqp_diagonal_off_diagonal_qpe_and_feynman_clock() -> None:
    # 1. Ternary {-1, 0, 1} symmetric matrix [Zoo #60]: (A^3)_{00} = +6, (A^3)_{22} = -4, (A^3)_{03} = -5
    ana_jw = tqg.analyze_matrix_powers("janzing_wocjan_ternary_4", power=3, row_index=0, col_index=3)
    assert ana_jw["is_ternary_bqp"] is True and ana_jw["janzing_wocjan_spectral_identity_verified"] is True
    assert np.isclose(ana_jw["diagonal_element_ii"]["real"], 6.0)
    assert np.isclose(ana_jw["matrix_element_ij"]["real"], -5.0)

    r_gqsp = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="chebyshev_qsvt_walk")
    r_cfree = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="cfree_prep_pauli_lcu")
    r_ckslcu = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="exact_chebyshev_walk_lcu")
    r_seq = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="block_encoding_power_interferometer")
    r_four = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="fourier_cauchy_lcu")

    for res_m, tol in ((r_gqsp, 1e-3), (r_cfree, 1e-9), (r_ckslcu, 1e-9), (r_seq, 1e-9), (r_four, 2e-2)):
        assert np.isclose(res_m.diagnostics["estimated_power_real"], 6.0, atol=tol)
        assert res_m.diagnostics["estimated_power_sign"] == 1

    # Uncontrolled-PREP conjugation strictly beats m-fold block-encoding interferometer in qubits, 2Q gates, & depth!
    assert r_cfree.resources["num_qubits"] < r_seq.resources["num_qubits"]
    assert r_cfree.resources["two_qubit_gates"] < r_seq.resources["two_qubit_gates"]
    assert r_cfree.resources["depth"] < r_seq.resources["depth"]

    # Negative-sign odd diagonal entry (A^3)_{22} = -4 & off-diagonal entry (A^3)_{03} = -5
    r_neg = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=2, method="chebyshev_qsvt_walk")
    r_off = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, col_index=3, method="chebyshev_qsvt_walk")
    assert r_neg.diagnostics["estimated_power_sign"] == -1
    assert np.isclose(r_neg.diagnostics["estimated_power_real"], -4.0, atol=1e-3)
    assert r_off.diagnostics["estimated_power_sign"] == -1
    assert np.isclose(r_off.diagnostics["estimated_power_real"], -5.0, atol=1e-3)

    # 2. Janzing-Wocjan Unwrapped QPE [Zoo #60]: simultaneous moments & phase precision scaling (4 bits vs 7 bits)
    r_qpe_4 = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="janzing_wocjan_qpe", qpe_ancillas=4)
    r_qpe_7 = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0, method="janzing_wocjan_qpe", qpe_ancillas=7)
    assert abs(r_qpe_7.diagnostics["estimated_power_real"] - 6.0) < abs(r_qpe_4.diagnostics["estimated_power_real"] - 6.0)
    assert abs(r_qpe_7.diagnostics["estimated_power_real"] - 6.0) < 0.25
    # Simultaneous moment table [1, A_{00}=1, (A^2)_{00}=3, (A^3)_{00}=6]!
    mtab = r_qpe_7.diagnostics["estimated_moment_table"]
    assert np.allclose(mtab, [1.0, 1.0, 3.0, 6.0], atol=0.25)

    # Single-circuit uncontrolled-QPE off-diagonal estimation (A^3)_{03} = -5!
    r_qpe_off = tqg.estimate_matrix_power_element(
        "janzing_wocjan_ternary_4", power=3, row_index=0, col_index=3, method="janzing_wocjan_qpe", qpe_ancillas=7
    )
    assert r_qpe_off.diagnostics["estimated_power_sign"] == -1
    assert abs(r_qpe_off.diagnostics["estimated_power_real"] - (-5.0)) < 0.25

    # 3. Feynman-Kitaev Circuit-Clock PromiseBQP Reduction (`feynman_clock_8`): <111|A_clock^3|000> = <1|HZH|0> = 1.0
    r_clk = tqg.estimate_matrix_power_element("feynman_clock_8", power=3, row_index="111", col_index="000")
    assert np.isclose(r_clk.diagnostics["estimated_power_real"], 1.0, atol=1e-3)


def test_chebyshev_sqrt_m_truncation_state_action_amplification_and_qae() -> None:
    # 1. Quadratic O(sqrt(m)) Chebyshev truncation: m = 16 with degree d = 8 < 16 on 3D hypercube walk
    r_trunc = tqg.estimate_matrix_power_element(
        "hypercube_walk_3d", power=16, row_index=0, method="chebyshev_qsvt_walk", chebyshev_degree=8
    )
    assert r_trunc.diagnostics["chebyshev_degree"] == 8
    assert abs(r_trunc.diagnostics["estimated_power_real"] - r_trunc.diagnostics["exact_target_real"]) < 0.04

    # 2. Block-encoded State Action |psi_m> = A^m |v> / ||A^m |v>|| + BHMT Amplitude Amplification
    r_act_raw = tqg.apply_matrix_power("janzing_wocjan_ternary_4", power=2, initial_state="01", amplify=False)
    r_act_amp = tqg.apply_matrix_power("janzing_wocjan_ternary_4", power=2, initial_state="01", amplify=True)
    assert r_act_raw.fidelity_vs_exact is not None and r_act_raw.fidelity_vs_exact > 1.0 - 1e-8
    assert r_act_amp.fidelity_vs_exact is not None and r_act_amp.fidelity_vs_exact > 1.0 - 1e-8
    assert r_act_amp.post_selection_probability > r_act_raw.post_selection_probability

    # 3. Coherent Quantum Amplitude Estimation (`qae_matrix_power` [Zoo #18]): 5 bits beats 2 bits
    r_qae_2 = tqg.estimate_matrix_power("janzing_wocjan_ternary_4", power=2, row_index=0, method="qae_matrix_power", qae_ancillas=2)
    r_qae_5 = tqg.estimate_matrix_power("janzing_wocjan_ternary_4", power=2, row_index=0, method="qae_matrix_power", qae_ancillas=5)
    assert abs(r_qae_5.diagnostics["estimated_power_real"] - 3.0) < abs(r_qae_2.diagnostics["estimated_power_real"] - 3.0) + 1e-9
    assert abs(r_qae_5.diagnostics["estimated_power_real"] - 3.0) < 0.35


def test_complex_hermitian_non_hermitian_svd_markov_mixing_and_dqc1_traces() -> None:
    # 1. Complex Hermitian Peierls-flux matrix (`hermitian_chiral_flux_4`): both real & imag quadratures!
    r_re = tqg.estimate_matrix_power_element(
        "hermitian_chiral_flux_4", power=3, row_index=0, col_index=1, quadrature="real", method="chebyshev_qsvt_walk"
    )
    r_im = tqg.estimate_matrix_power_element(
        "hermitian_chiral_flux_4", power=3, row_index=0, col_index=1, quadrature="imag", method="chebyshev_qsvt_walk"
    )
    assert abs(r_im.diagnostics["exact_target_imag"]) > 0.1
    assert np.isclose(r_re.diagnostics["estimated_power_real"], r_re.diagnostics["exact_target_real"], atol=1e-3)
    assert np.isclose(r_im.diagnostics["estimated_power_imag"], r_im.diagnostics["exact_target_imag"], atol=1e-3)

    # 2. Non-Hermitian asymmetric matrix (`directed_non_hermitian_4`): directed A^2 & Jordan-Wielandt SVD powers
    r_dir_lcu = tqg.estimate_matrix_power_element(
        "directed_non_hermitian_4", power=2, row_index=0, col_index=2, method="cfree_prep_pauli_lcu"
    )
    r_dir_seq = tqg.estimate_matrix_power_element(
        "directed_non_hermitian_4", power=2, row_index=0, col_index=2, method="block_encoding_power_interferometer"
    )
    assert np.isclose(r_dir_lcu.diagnostics["estimated_power_real"], 0.56, atol=1e-9)
    assert np.isclose(r_dir_seq.diagnostics["estimated_power_real"], 0.56, atol=1e-9)

    r_svd_even = tqg.estimate_matrix_power(
        "directed_non_hermitian_4",
        power=2,
        problem_type="singular_value_power",
        row_index=0,
        col_index=0,
        method="jordan_wielandt_svd_power",
    )
    r_svd_odd = tqg.estimate_matrix_power(
        "directed_non_hermitian_4",
        power=3,
        problem_type="singular_value_power",
        row_index=0,
        col_index=1,
        method="jordan_wielandt_svd_power",
    )
    assert np.isclose(r_svd_even.diagnostics["estimated_power_real"], r_svd_even.diagnostics["exact_target_real"], atol=1e-3)
    assert np.isclose(r_svd_odd.diagnostics["estimated_power_real"], r_svd_odd.diagnostics["exact_target_real"], atol=1e-3)

    # 3. Janzing & Wocjan [Zoo #58] Reversible Markov Mixing Discrepancy (P^3)_{0,1} - (P^3)_{7,1}
    r_mix = tqg.estimate_matrix_power(
        "markov_barbell_8",
        power=3,
        problem_type="markov_mixing_diff",
        row_index=0,
        compare_index=7,
        col_index=1,
        method="szegedy_random_walk_power",
    )
    assert r_mix.diagnostics["exact_target_real"] > 0.05
    assert np.isclose(r_mix.diagnostics["estimated_power_real"], r_mix.diagnostics["exact_target_real"], atol=1e-3)

    # 4. Non-Power-of-2 (N=6) DQC1 Schatten Trace (`triangle_prism_6`) & SciPy CSR Sparse Input
    r_prism = tqg.estimate_matrix_power_trace("triangle_prism_6", power=3, method="dqc1_schatten_trace")
    assert r_prism.diagnostics["original_dimension"] == 6
    assert np.isclose(r_prism.diagnostics["estimated_power_real"], 2.0, atol=1e-9)  # Tr(A^3)/6 = 12/6 = 2.0
    assert np.isclose(r_prism.diagnostics["estimated_unnormalized_trace_real"], 12.0, atol=1e-8)

    csr_mat = scipy.sparse.csr_matrix(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]  # N=3 triangle K_3 -> Tr(A^3) = 6!
    )
    r_csr = tqg.estimate_matrix_power_trace(csr_mat, power=3)
    assert np.isclose(r_csr.diagnostics["estimated_unnormalized_trace_real"], 6.0, atol=1e-8)


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp engines + Cirq TQGSubroutineGate + .controlled()/.inverse()
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_matrix_power_element(
            "janzing_wocjan_ternary_4",
            power=3,
            row_index=0,
            method="cfree_prep_pauli_lcu",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert np.isclose(r_sdk.diagnostics["estimated_power_real"], 6.0, atol=1e-8)

    # Native Cirq 1-ancilla path on 2-Pauli-term matrix
    ham_2t = tqg.PauliHamiltonian.from_pauli_strings({"XI": 0.6, "ZZ": 0.8})
    r_cirq_1a = tqg.estimate_matrix_power_element(
        ham_2t, power=1, row_index=0, method="cfree_prep_pauli_lcu", source_language="cirq", target_language="cirq"
    )
    assert np.isclose(r_cirq_1a.diagnostics["estimated_power_real"], 0.8, atol=1e-9)

    sub_cirq = tqg.build_matrix_powers_subroutine(ham_2t, power=1, method="cfree_prep_pauli_lcu", source_language="cirq")
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic evaluation_angle="tau" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + Parameter-Shift moment!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_matrix_powers_subroutine(
            "janzing_wocjan_ternary_4",
            power=1,
            row_index=0,
            evaluation_angle="tau",
            quadrature="imag",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("tau",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"tau": 0.3})
        assert not bound.ir.is_parameterized

    # At tau=0, -d/dtau Im <0| exp(-i A tau) |0>|_{tau=0} == A_{00} = 1.0!
    g_ps0 = compute_observable_gradients(sym_sub, {"tau": 0.0}, {"Z": 1.0}, method="parameter_shift")
    assert np.isclose(-g_ps0["tau"], 1.0, atol=1e-9)

    g_ps = compute_observable_gradients(sym_sub, {"tau": 0.4}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"tau": 0.4}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["tau"], g_fd["tau"], atol=1e-5)

    # 3. Finite-shot sampling & Noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_matrix_power_element(
        "janzing_wocjan_ternary_4", power=3, row_index=0, method="cfree_prep_pauli_lcu", mode="shots", shots=8192
    )
    assert r_shots.diagnostics["estimated_power_sign"] == 1
    assert abs(r_shots.diagnostics["estimated_power_real"] - 6.0) < 0.6

    r_zne = tqg.estimate_matrix_power_element(
        ham_2t,
        power=1,
        row_index=0,
        method="cfree_prep_pauli_lcu",
        mode="density_matrix",
        two_qubit_depolarizing=0.015,
        zne_enabled=True,
    )
    exact_q = r_zne.diagnostics["exact_measured_quadrature"]
    assert r_zne.unmitigated_expectation_values is not None
    assert abs(r_zne.expectation_values[0] - exact_q) <= abs(r_zne.unmitigated_expectation_values[0] - exact_q) + 1e-6

    # 4. Multi-Level Dialect IR, SubroutineDAG, 500-qubit QRE, Disk Cache & Pareto Benchmark
    sub_ref = tqg.build_matrix_powers_subroutine("janzing_wocjan_ternary_4", power=2, method="cfree_prep_pauli_lcu")
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=sub_ref.num_qubits,
        name="mp_dialect_test",
        ops=[
            tqg.MatrixPowersDialectOp(
                qubits=tuple(range(sub_ref.num_qubits)),
                matrix="janzing_wocjan_ternary_4",
                power=2,
                row_index=0,
                method="cfree_prep_pauli_lcu",
            )
        ],
    )
    gate_ir = prog.lower_to_logical_ir()
    assert gate_ir.num_qubits == sub_ref.num_qubits and len(gate_ir.instructions) > 0

    dag = SubroutineDAG.from_dict(
        {
            "name": "matrix_powers_pipeline",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "matrix_powers",
                    "targets": "probe",
                    "matrix": "janzing_wocjan_ternary_4",
                    "power": 3,
                    "row_index": 0,
                    "method": "cfree_prep_pauli_lcu",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and np.isclose(dag_res.expectation_values[0], 12.0 / 35.0, atol=1e-9)

    qre_500 = estimate_matrix_powers_resources("hypercube_walk_500d", power=200, method="chebyshev_qsvt_walk")
    assert qre_500.logical_data_qubits == 500
    assert qre_500.query_or_step_count < 200  # 2 * d_cheb < 200 demonstrates quadratic query speedup!
    assert qre_500.physical_qubits_est > qre_500.total_logical_qubits
    assert qre_500.surface_code_distance >= 7

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="matrix_powers",
            parameters={"matrix": "hypercube_walk_500d", "power": 200},
            hyperparameters={"method": "chebyshev_qsvt_walk"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == qre_500.total_logical_qubits

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "mp_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="matrix_powers",
        parameters={"matrix": "janzing_wocjan_ternary_4", "power": 3, "row_index": 0},
        hyperparameters={"method": "cfree_prep_pauli_lcu"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    pts = run_matrix_powers_benchmark("janzing_wocjan_ternary_4", power=3)
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)

    # 5. CLI (`info`, `launch`, `export --format qir`, `bench`) & Example 10 end-to-end execution
    assert cli_main(["info", "matrix_powers"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "janzing_wocjan_matrix_powers_qiskit.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "hypercube_walk_matrix_powers_cirq.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "hypercube_walk_matrix_powers_cirq.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "matrix_powers"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "10_matrix_powers.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "triangles=2" in proc.stdout
