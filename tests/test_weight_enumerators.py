r"""Comprehensive verification & validation suite for *Weight Enumerators* (`weight_enumerators`).

Covers:
1. Quantum Algorithm Zoo catalog registration, `Superpolynomial` speedup metadata, aliases,
   all cited Zoo references [3, 18, 45, 46, 47, 65, 67, 109], cyclotomic coset counting
   (including Geraci & Van Bussel's $N = 358{,}701$ paper benchmark), and $500+$ bit analytical scaling.
2. Knill & Laflamme Quadratically Signed Weight Enumerators (QWGTs) [Zoo #65, `arXiv:quant-ph/9909094`]:
   - $\mathsf{BQP}$-complete $S(A, \mathrm{lwtr}(A), k, l)$ on positive & negative sign instances
     across `knill_laflamme_pauli_network`, `qwgt_control_free_clifford`, and `qwgt_clifford_interferometer`,
     verifying the strict 2Q-gate and depth reduction of vacuum-anchored control-free synthesis.
   - Constructive Lemma 6 invertible reduction (`knill_laflamme_full_rank_h2`).
   - $\mathsf{DQC1}$ one-clean-qubit bi-kernel $S([A; A^T], \mathrm{lwtr}(A), k, l)$ via $\mathbb{F}_2$
     rank factorization $A = X Y^T$ on $r + 1$ qubits (`dqc1_knill_laflamme_trace`).
3. Classical Weight Enumerators, MacWilliams Dual Transform, QPE Spectrum & Coherent QAE:
   - Self-dual $[8, 4, 4]$ Extended Hamming & $[24, 12, 8]$ Extended Binary Golay ($A_8 = 759, A_{12} = 2576$).
   - MacWilliams dual interferometer (`macwilliams_dual_interferometer`) on $[7, 4, 3]$ Hamming at complex $(x, y)$.
   - Full Hamming-weight distribution & minimum distance via `fourier_weight_spectrum_qpe`.
   - Coherent Quantum Amplitude Estimation (`qae_weight_enumerator` [Zoo #18]) for codeword counting & precision scaling.
4. Statistical-Mechanical Graph-Ising & Cyclotomic Gauss-Sum Cyclic Code Enumerators:
   - Geraci / Lidar graph cycle-Ising duality (`graph_cycle_ising_enumerator` [Zoo #45, #67]) in unitary & complex regimes.
   - Geraci & Van Bussel irreducible cyclic codes (`geraci_van_bussel_cyclic_gauss` [Zoo #46, #47, #109])
     over binary $\mathbb{F}_{64}$ (`cyclic_21_6` compressed to 7 qubits) and ternary $\mathbb{F}_9$ (`cyclic_8_2_ternary`).
5. Quantum Shor–Laflamme & Rains Shadow Enumerators for QEC Distance & Multipartite Entanglement:
   - Parallelized SWAP (`parallel_swap_shor_laflamme`) vs ancilla-free Transversal Bell (`transversal_bell_shadow`)
     on $[[5, 1, 3]]$, $[[4, 2, 2]]$, and 2-uniform `ame_5_2_ring`, plus direct `tqg.qec.QECStabilizerCode` ingestion.
6. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `SymPy` `evaluation_angle="theta"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift gradients
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `WeightEnumeratorDialectOp`,
     `SubroutineDAG`, 511-bit Fault-Tolerant QRE, Disk Cache, YAML CLI (`info`, `launch`, `export`, `bench`),
     and `examples/09_weight_enumerators.py`!
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import cirq
import numpy as np

import tqg
from tqg.algorithms.approximation_simulation.weight_enumerators import (
    compute_cyclotomic_cosets,
    knill_laflamme_full_rank_h2,
)
from tqg.benchmark import run_weight_enumerators_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_weight_enumerator_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_cyclotomic_cosets_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "weight_enumerators" in slugs

    for alias in (
        "weight_enumerators",
        "weight_enumerator",
        "qwgt",
        "quadratically_signed_weight_enumerator",
        "macwilliams_enumerator",
        "cyclic_weight_enumerator",
        "shor_laflamme_enumerator",
        "rains_shadow_enumerator",
        "quantum_weight_enumerator",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "weight_enumerators"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("3", "18", "45", "46", "47", "65", "67", "109"):
            assert f"[{cite_num}]" in refs_joined

    # Geraci & Van Bussel [Zoo #46, arXiv:cs/0703129] exact paper benchmark:
    # N = 358,701 = 3 * 13 * 9197 over GF(2) has exactly N_C = 546 cyclotomic cosets!
    cosets_gvb = compute_cyclotomic_cosets(358701, field_q=2)
    assert cosets_gvb["num_cosets"] == 546 and cosets_gvb["euler_formula_verified"] is True

    cosets_21 = compute_cyclotomic_cosets(21, field_q=2)
    assert cosets_21["num_cosets"] == 6 and cosets_21["euler_formula_verified"] is True

    # Exact dual MacWilliams spectrum on [31, 26, 3] Hamming code (2^26 = 67M codewords via 5-bit dual!)
    ana_31 = tqg.analyze_weight_enumerator("hamming_r5", x_var=1.0, y_var=2.0)
    assert ana_31["exact_available"] is True and ana_31["minimum_distance"] == 3
    assert ana_31["weight_spectrum"][3] == 155

    # Scalable analyzer handles [511, 502, 3] Hamming code (2^502 codewords!) analytically in milliseconds
    ana_511 = tqg.analyze_weight_enumerator("hamming_r9", x_var=1.0, y_var=2.0)
    assert ana_511["exact_available"] is False
    assert ana_511["code_length_n"] == 511 and ana_511["code_dimension_k"] == 502
    assert ana_511["dual_dimension"] == 9
    assert ana_511["macwilliams_dual_compression_bits"] == 493


def test_knill_laflamme_bqp_lemma6_dqc1_and_control_free_gate_advantage() -> None:
    # 1. BQP-complete Problem 3: S(A, lwtr(A), k=4, l=3) [Knill & Laflamme, Zoo #65]
    r_pauli = tqg.estimate_qwgt("knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, method="knill_laflamme_pauli_network")
    r_cfree = tqg.estimate_qwgt("knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, method="qwgt_control_free_clifford")
    r_ctrl = tqg.estimate_qwgt("knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, method="qwgt_clifford_interferometer")

    assert np.isclose(r_pauli.diagnostics["exact_enumerator_real"], 321.0, atol=1e-9)
    assert r_pauli.diagnostics["satisfies_knill_laflamme_promise"] is True
    for r in (r_pauli, r_cfree, r_ctrl):
        assert np.isclose(r.diagnostics["estimated_enumerator_real"], 321.0, atol=1e-9)
        assert r.diagnostics["estimated_qwgt_sign"] == 1

    # Vacuum-anchored control-free Clifford strictly beats controlled QWGT and Pauli networks in 2Q gates & depth!
    assert r_cfree.resources["two_qubit_gates"] < r_ctrl.resources["two_qubit_gates"]
    assert r_cfree.resources["two_qubit_gates"] < r_pauli.resources["two_qubit_gates"]
    assert r_cfree.resources["depth"] < r_ctrl.resources["depth"]

    # 2. Negative-sign BQP instance: resolves negative sign unambiguously via Hadamard interference
    r_neg_pauli = tqg.estimate_qwgt(
        "knill_laflamme_bqp_negative_4", x_var=4.0, y_var=3.0, method="knill_laflamme_pauli_network"
    )
    r_neg_cfree = tqg.estimate_qwgt(
        "knill_laflamme_bqp_negative_4", x_var=4.0, y_var=3.0, method="qwgt_control_free_clifford"
    )
    assert r_neg_pauli.diagnostics["exact_qwgt_sign"] == -1
    assert r_neg_pauli.diagnostics["estimated_qwgt_sign"] == -1
    assert r_neg_cfree.diagnostics["estimated_qwgt_sign"] == -1
    assert np.isclose(
        r_neg_pauli.diagnostics["estimated_enumerator_real"],
        r_neg_pauli.diagnostics["exact_enumerator_real"],
        atol=1e-9,
    )
    assert np.isclose(
        r_neg_cfree.diagnostics["estimated_enumerator_real"],
        r_neg_pauli.diagnostics["exact_enumerator_real"],
        atol=1e-9,
    )

    # 3. Constructive Lemma 6 of Knill & Laflamme (quant-ph/9909094): full-rank H2 preserving lwtr(H0^T H1) & diag == I
    h0 = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.int8)  # rank 1 < 3!
    h1 = np.array([[1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 1]], dtype=np.int8)
    h2 = knill_laflamme_full_rank_h2(h0, h1)
    assert np.linalg.matrix_rank(h2.astype(float)) == 3
    prod_orig = (h0.T @ h1) % 2
    prod_new = (h2.T @ h1) % 2
    assert np.array_equal(np.diag(prod_new), np.ones(3, dtype=int))
    assert np.array_equal(np.tril(prod_new, -1), np.tril(prod_orig, -1))

    # 4. DQC1 One-Clean-Qubit Problem 4: S([A; A^T], lwtr(A), k, l) via F_2 rank factorization A = X Y^T
    r_dqc1 = tqg.estimate_weight_enumerator(
        "knill_laflamme_dqc1_4",
        enumerator_type="knill_laflamme_dqc1",
        x_var=4.0,
        y_var=3.0,
        method="dqc1_knill_laflamme_trace",
    )
    assert r_dqc1.diagnostics["dqc1_compressed_rank_qubits"] == 3
    assert r_dqc1.resources["num_qubits"] == 7  # 1 probe + 2*r = 7 purified qubits < 1 + 2*4 = 9 naive qubits!
    assert np.isclose(
        r_dqc1.diagnostics["estimated_enumerator_real"],
        r_dqc1.diagnostics["exact_enumerator_real"],
        atol=1e-9,
    )


def test_classical_macwilliams_self_dual_golay_fourier_qpe_and_qae() -> None:
    # 1. Self-dual [8, 4, 4] Extended Hamming & [24, 12, 8] Extended Binary Golay codes
    ana_eh = tqg.analyze_weight_enumerator("extended_hamming_8_4", x_var=1.2, y_var=2.3)
    assert ana_eh["is_self_dual"] is True and ana_eh["macwilliams_identity_verified"] is True
    assert ana_eh["minimum_distance"] == 4

    ana_golay = tqg.analyze_weight_enumerator("golay_24_12", x_var=1.0, y_var=2.0)
    assert ana_golay["is_self_dual"] is True and ana_golay["macwilliams_identity_verified"] is True
    assert ana_golay["minimum_distance"] == 8
    spec_golay = ana_golay["weight_spectrum"]
    assert spec_golay[0] == 1 and spec_golay[8] == 759 and spec_golay[12] == 2576 and spec_golay[24] == 1

    # 2. MacWilliams Dual Interferometer on [7, 4, 3] Hamming at complex (x, y)
    x_c, y_c = 1.3 + 0.4j, 2.1 - 0.3j
    r_mac = tqg.estimate_weight_enumerator(
        "hamming_7_4", x_var=x_c, y_var=y_c, method="macwilliams_dual_interferometer"
    )
    r_pri = tqg.estimate_weight_enumerator(
        "hamming_7_4", x_var=x_c, y_var=y_c, method="qwgt_control_free_clifford"
    )
    assert r_mac.diagnostics["dual_generators_used"] == 3
    assert np.isclose(r_mac.diagnostics["estimated_enumerator_real"], r_mac.diagnostics["exact_enumerator_real"], atol=1e-9)
    assert np.isclose(r_mac.diagnostics["estimated_enumerator_imag"], r_mac.diagnostics["exact_enumerator_imag"], atol=1e-9)
    assert np.isclose(r_pri.diagnostics["estimated_enumerator_real"], r_mac.diagnostics["exact_enumerator_real"], atol=1e-9)

    # 3. Full Hamming-Weight Distribution & Minimum Distance via Fourier QPE (`fourier_weight_spectrum_qpe`)
    r_qpe = tqg.estimate_weight_enumerator(
        "hamming_7_4", x_var=1.5, y_var=2.5, method="fourier_weight_spectrum_qpe"
    )
    est_spec = [int(round(v)) for v in r_qpe.diagnostics["estimated_weight_spectrum"]]
    assert est_spec == [1, 0, 0, 7, 7, 0, 0, 1]
    assert r_qpe.diagnostics["estimated_minimum_distance"] == 3
    assert np.isclose(r_qpe.diagnostics["estimated_enumerator_real"], 2104.0, atol=1e-9)

    # 4. Coherent Quantum Amplitude Estimation (`qae_weight_enumerator` [Brassard et al., Zoo #18]):
    #    Target-weight counting A_3 = 7 & Heisenberg precision scaling (6 ancillas beats 2 ancillas)
    r_qae_w3 = tqg.estimate_weight_enumerator(
        "hamming_7_4", target_weight=3, method="qae_weight_enumerator", qae_ancillas=6
    )
    assert abs(r_qae_w3.diagnostics["estimated_target_weight_count"] - 7.0) < 0.35

    r_qae_coarse = tqg.estimate_weight_enumerator(
        "simplex_7_3", x_var=1.2, y_var=1.8, method="qae_weight_enumerator", qae_ancillas=2
    )
    r_qae_fine = tqg.estimate_weight_enumerator(
        "simplex_7_3", x_var=1.2, y_var=1.8, method="qae_weight_enumerator", qae_ancillas=6
    )
    ex_s7 = r_qae_fine.diagnostics["exact_enumerator_real"]
    assert abs(r_qae_fine.diagnostics["estimated_enumerator_real"] - ex_s7) < abs(
        r_qae_coarse.diagnostics["estimated_enumerator_real"] - ex_s7
    )


def test_geraci_graph_ising_duality_and_cyclic_gauss_sums() -> None:
    # 1. Geraci / Lidar Graph Cycle-Space Ising Duality [Zoo #45, #67]
    ana_dia = tqg.analyze_weight_enumerator("geraci_diamond", x_var=0.8, y_var=0.6j)
    assert ana_dia["geraci_cycle_ising_duality_verified"] is True

    # Unitary imaginary-Ising regime (|x|^2 + |y|^2 = 1, Re(x* y) = 0 -> zero edge-dilation ancillas!)
    r_g_unitary = tqg.estimate_weight_enumerator(
        "geraci_diamond",
        x_var=math.cos(0.6),
        y_var=1j * math.sin(0.6),
        method="graph_cycle_ising_enumerator",
    )
    assert r_g_unitary.resources["num_qubits"] == 5  # 1 Hadamard ancilla + 4 vertices
    assert np.isclose(
        r_g_unitary.diagnostics["estimated_enumerator_real"],
        r_g_unitary.diagnostics["exact_enumerator_real"],
        atol=1e-9,
    )

    # General complex weight regime via non-unitary edge block-encoding dilation
    r_g_cplx = tqg.estimate_weight_enumerator(
        "geraci_diamond",
        x_var=1.4,
        y_var=0.7 + 0.3j,
        method="graph_cycle_ising_enumerator",
    )
    assert np.isclose(
        r_g_cplx.diagnostics["estimated_enumerator_real"],
        r_g_cplx.diagnostics["exact_enumerator_real"],
        atol=1e-9,
    )
    assert np.isclose(
        r_g_cplx.diagnostics["estimated_enumerator_imag"],
        r_g_cplx.diagnostics["exact_enumerator_imag"],
        atol=1e-9,
    )

    # 2. Geraci & Van Bussel Irreducible Cyclic Codes via Cyclotomic Cosets & Gauss Sums [Zoo #46, #47, #109]
    #    Binary [21, 6, 8]_2 code over GF(64): compressed from 21 codeword bits to 3 nonzero cosets (7 qubits)!
    r_cyc21 = tqg.estimate_weight_enumerator(
        "cyclic_21_6",
        x_var=1.1 + 0.2j,
        y_var=1.7 - 0.1j,
        method="geraci_van_bussel_cyclic_gauss",
    )
    assert r_cyc21.resources["num_qubits"] <= 7  # < 21 code bits!
    assert set(r_cyc21.diagnostics["estimated_coset_weights"]) == {8, 12}
    assert np.isclose(
        r_cyc21.diagnostics["estimated_enumerator_real"],
        r_cyc21.diagnostics["exact_enumerator_real"],
        atol=1e-8,
    )
    assert np.isclose(
        r_cyc21.diagnostics["estimated_enumerator_imag"],
        r_cyc21.diagnostics["exact_enumerator_imag"],
        atol=1e-8,
    )

    #    Ternary (q = 3) [4, 2]_3 irreducible cyclic code over GF(9): exact nonzero weights {2, 4}
    r_cyc_q3 = tqg.estimate_weight_enumerator(
        "cyclic_8_2_ternary",
        x_var=1.5,
        y_var=2.0,
        method="geraci_van_bussel_cyclic_gauss",
    )
    assert set(r_cyc_q3.diagnostics["estimated_coset_weights"]) == {2, 4}
    assert np.isclose(
        r_cyc_q3.diagnostics["estimated_enumerator_real"],
        r_cyc_q3.diagnostics["exact_enumerator_real"],
        atol=1e-8,
    )


def test_quantum_shor_laflamme_rains_shadow_and_qec_distance() -> None:
    # 1. [[5, 1, 3]] Perfect Code: Transversal Bell Shadow vs Parallelized SWAP [Shi et al. 2025]
    r_bell = tqg.estimate_quantum_weight_enumerator(
        "five_qubit_5_1_3", x_var=2.0, y_var=1.0, method="transversal_bell_shadow"
    )
    r_swap = tqg.estimate_quantum_weight_enumerator(
        "five_qubit_5_1_3", x_var=2.0, y_var=1.0, method="parallel_swap_shor_laflamme"
    )
    assert r_bell.resources["num_qubits"] == 12 and r_swap.resources["num_qubits"] == 17
    assert r_bell.resources["gate_counts"].get("cswap", 0) == 0
    assert r_swap.resources["gate_counts"]["cswap"] == 5

    for r_q in (r_bell, r_swap):
        assert np.allclose(r_q.diagnostics["estimated_shor_laflamme_a"], [1, 0, 0, 0, 15, 0], atol=1e-8)
        assert np.allclose(r_q.diagnostics["estimated_shor_laflamme_b"], [1, 0, 0, 30, 15, 18], atol=1e-8)
        assert all(v >= -1e-12 for v in r_q.diagnostics["estimated_rains_shadow_s"])
        assert r_q.diagnostics["estimated_quantum_distance"] == 3
        assert np.isclose(
            r_q.diagnostics["estimated_enumerator_real"],
            r_q.diagnostics["exact_enumerator_real"],
            atol=1e-8,
        )

    # 2. Genuine 2-uniform 5-qubit AME(5, 2) cluster ring state (`ame_5_2_ring`): A_1 = A_2 = 0, d = 3
    ana_ame = tqg.analyze_weight_enumerator("ame_5_2_ring")
    assert ana_ame["is_ame_state"] is True and ana_ame["quantum_minimum_distance"] == 3
    r_ame = tqg.estimate_quantum_weight_enumerator("ame_5_2_ring", method="transversal_bell_shadow")
    assert r_ame.resources["num_qubits"] == 10  # pure state k=0 -> 2*5 = 10 qubits!
    assert r_ame.diagnostics["estimated_quantum_distance"] == 3

    # 3. Mixed 4-qubit [[4, 2, 2]] error-detecting code projector rho = P_Q / 4 (k = 2 > 0)
    r_422 = tqg.estimate_quantum_weight_enumerator("four_qubit_4_2_2", method="transversal_bell_shadow")
    assert np.allclose(r_422.diagnostics["estimated_shor_laflamme_a"], [1, 0, 0, 0, 3], atol=1e-8)
    assert np.allclose(r_422.diagnostics["estimated_shor_laflamme_b"], [1, 0, 18, 24, 21], atol=1e-8)
    assert r_422.diagnostics["estimated_quantum_distance"] == 2

    # 4. Direct tqg.qec.QECStabilizerCode interoperability: Steane [[7, 1, 3]] & Bivariate Bicycle [[72, 12, 6]]
    ana_steane = tqg.analyze_weight_enumerator(tqg.steane_color_code())
    assert ana_steane["shor_laflamme_a"] == [1.0, 0.0, 0.0, 0.0, 21.0, 0.0, 42.0, 0.0]
    assert ana_steane["quantum_minimum_distance"] == 3
    assert ana_steane["quantum_macwilliams_verified"] is True
    assert ana_steane["shadow_inequalities_verified"] is True

    ana_bb72 = tqg.analyze_weight_enumerator(tqg.bivariate_bicycle_qldpc_code())
    assert ana_bb72["exact_available"] is False
    assert ana_bb72["num_qubits"] == 72 and ana_bb72["num_logical_qubits"] == 12


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp engines + Cirq Transversal Bell + TQGSubroutineGate
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_qwgt(
            "knill_laflamme_bqp_4",
            x_var=4.0,
            y_var=3.0,
            method="knill_laflamme_pauli_network",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert np.isclose(r_sdk.diagnostics["estimated_enumerator_real"], 321.0, atol=1e-9)

    r_cirq_bell = tqg.estimate_quantum_weight_enumerator(
        "ghz_3", source_language="cirq", target_language="cirq", method="transversal_bell_shadow"
    )
    assert np.allclose(r_cirq_bell.diagnostics["estimated_shor_laflamme_a"], [1, 0, 3, 4], atol=1e-8)

    sub_cirq = tqg.build_weight_enumerator_subroutine(
        "knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, source_language="cirq"
    )
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic evaluation_angle="theta" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + Parameter-Shift!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_weight_enumerator_subroutine(
            "knill_laflamme_bqp_4",
            evaluation_angle="theta",
            method="knill_laflamme_pauli_network",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("theta",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"theta": 1.1})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"theta": 1.1}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"theta": 1.1}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["theta"], g_fd["theta"], atol=1e-5)

    # 3. Finite-shot sampling & Noisy density-matrix simulation with ZNE mitigation
    r_shots = tqg.estimate_qwgt("knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, mode="shots", shots=8192)
    assert r_shots.diagnostics["estimated_qwgt_sign"] == 1
    assert abs(r_shots.diagnostics["estimated_enumerator_real"] - 321.0) < 40.0

    r_zne = tqg.estimate_qwgt(
        "knill_laflamme_bqp_4",
        x_var=4.0,
        y_var=3.0,
        method="qwgt_control_free_clifford",
        mode="density_matrix",
        two_qubit_depolarizing=0.015,
        zne_enabled=True,
    )
    assert r_zne.unmitigated_expectation_values is not None
    assert abs(r_zne.expectation_values[0] - 321.0 / 625.0) <= abs(
        r_zne.unmitigated_expectation_values[0] - 321.0 / 625.0
    ) + 1e-6

    # 4. Multi-Level Dialect IR, SubroutineDAG, 511-bit QRE, Disk Cache & Pareto Benchmark
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=8,
        name="we_dialect_test",
        ops=[
            tqg.WeightEnumeratorDialectOp(
                qubits=tuple(range(8)),
                code="hamming_7_4",
                x_var=1.5,
                y_var=2.5,
                method="macwilliams_dual_interferometer",
            )
        ],
    )
    gate_ir = prog.lower_to_logical_ir()
    assert gate_ir.num_qubits == 8 and len(gate_ir.instructions) > 0

    dag = SubroutineDAG.from_dict(
        {
            "name": "weight_enumerator_pipeline",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "weight_enumerators",
                    "targets": "probe",
                    "code": "knill_laflamme_bqp_4",
                    "x_var": 4.0,
                    "y_var": 3.0,
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and np.isclose(dag_res.expectation_values[0], 321.0 / 625.0, atol=1e-9)

    qre_511 = estimate_weight_enumerator_resources("hamming_r9", method="macwilliams_dual_interferometer")
    assert qre_511.total_logical_qubits == 512
    assert qre_511.physical_qubits_est > qre_511.total_logical_qubits
    assert qre_511.surface_code_distance >= 7

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="weight_enumerators",
            parameters={"code": "hamming_r9", "x_var": 1.0, "y_var": 2.0},
            hyperparameters={"method": "macwilliams_dual_interferometer"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == 512

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "we_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="weight_enumerators",
        parameters={"code": "hamming_7_4", "x_var": 1.5, "y_var": 2.5},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits == 8

    pts = run_weight_enumerators_benchmark("hamming_7_4", x_var=1.5, y_var=2.5)
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)

    # 5. CLI (`info`, `launch`, `export --format qir`, `bench`) & Example 09 end-to-end execution
    assert cli_main(["info", "weight_enumerators"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "knill_laflamme_qwgt_cirq.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "hamming_macwilliams_qiskit.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "knill_laflamme_qwgt_cirq.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "weight_enumerators"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "09_weight_enumerators.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "certified_distance=3" in proc.stdout
