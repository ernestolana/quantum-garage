r"""Comprehensive verification & validation suite for *Partition Functions* (`partition_functions`).

Covers:
1. Quantum Algorithm Zoo catalog registration, speedup metadata, aliases, and all cited references
   [3, 45, 47, 65, 67, 112, 113, 121, 122, 265, 307, 433, 471].
2. Statistical-Mechanical Dualities & Exact Theorems via Quantum Circuit Execution:
   - BQP-complete complex-temperature Ising spin glasses (`vdn_cluster_spin` vs `iqp_complex_ising`
     2Q-gate advantage [Van den Nest et al., Zoo #113; Lidar, Zoo #67]) and mixed complex $\beta = \beta_R + i\beta_I$.
   - Kramers–Wannier / van der Waerden high-temperature Eulerian loop expansion [Zoo #45, #67] and
     exact Ising $\equiv Q=2$ Potts duality ($Z_{\mathrm{Ising}}(G; \beta, J, 0) = e^{\beta J |E|} Z_{\mathrm{Potts}}(G; 2, -2\beta J)$) [Zoo #3].
   - Treewidth qubit compression in Arad–Landau isometric tensor-network contraction [Zoo #112].
3. Quantum Many-Body Gibbs Partition Functions, Free Energy & MCMC / QAE Speedups:
   - Non-commuting TFIM, Heisenberg XYZ & $H_2$ molecular $Z(\beta) = \mathrm{Tr}(e^{-\beta H})$ and
     Helmholtz free energy $F(\beta) = -\beta^{-1}\ln Z(\beta)$ across `qsvt_gibbs_trace` [Zoo #121, #307, #433],
     `poulin_wocjan_telescoping` [Zoo #121, #122], and `dqc1_fourier_trace` (composing `HamiltonianSimulation`).
   - Szegedy quantum-walk Metropolis MCMC (`quantum_walk_mcmc` [Zoo #122, #265]) & sublinear coherent QAE
     Heisenberg precision scaling (`qae_chebyshev_mcmc` [Cornelissen & Hamoudi, Zoo #471]).
4. Potts / Tutte Plane, Cyclotomic Gauss-Sum Potts & QWGT Coding-Theory Partition Functions:
   - $Q$-state Potts, Beraha non-integer $Q = \varphi^2$, and Tutte spanning-tree count $T_G(1, 1)$ (`tutte_potts_tl` [Zoo #3]).
   - Cyclotomic $\mathrm{ICCC}_Q$ Potts via Quantum Gauss Sums ($Q = 5, 7$ quadratic residues vs non-residues) [Geraci & Lidar, Zoo #47].
   - Quadratically Signed Weight Enumerator $S(A, B, x, y)$ Clifford-bias interferometer [Geraci, Zoo #45; Knill & Laflamme, Zoo #65].
5. Full TQG Operating System Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` + `.controlled()`/`.inverse()`
   - Symbolic `SymPy` `imaginary_beta="gamma"`, OpenQASM 3.0, `.bind_parameters()`, & Parameter-Shift energy-moment derivatives
   - Finite-shot sampling, noisy density-matrix simulation + ZNE mitigation, `PartitionFunctionDialectOp`,
     `SubroutineDAG`, 500-spin Fault-Tolerant QRE, Disk Cache, YAML CLI (`info`, `launch`, `export`, `bench`),
     and `examples/08_partition_functions.py`!
"""

from __future__ import annotations

import cmath
import math
from pathlib import Path
import subprocess
import sys
import cirq
import numpy as np

import tqg
from tqg.benchmark import run_partition_functions_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_partition_function_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_chebyshev_cooling_and_high_scale_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "partition_functions" in slugs

    for alias in (
        "partition_functions",
        "partition_function",
        "ising_partition_function",
        "potts_partition_function",
        "gibbs_partition_function",
        "quantum_partition_function",
        "free_energy",
        "qwgt_partition_function",
        "gauss_sum_potts",
    ):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "partition_functions"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("3", "45", "47", "65", "67", "112", "113", "121", "122", "265", "307", "433", "471"):
            assert f"[{cite_num}]" in refs_joined

    # Chebyshev cooling schedule uses O(sqrt(n)) stages vs O(n) naive stages [Zoo #122, #265, #471]
    sched = tqg.compute_chebyshev_cooling_schedule(beta=1.5, num_qubits=400, energy_norm=400.0)
    assert sched["chebyshev_asymptotic_stages"] < sched["naive_linear_stages"] // 5

    # Analyzer scales analytically to 1,000+ qubits without 2^n allocation
    ana_large = tqg.analyze_partition_function(
        hamiltonian=tqg.transverse_field_ising(500, j_coupling=1.0, h_field=0.5),
        beta=0.4,
    )
    assert ana_large["num_qubits"] == 500 and ana_large["exact_available"] is False
    assert ana_large["high_temp_cumulant_log_z"] > 500 * math.log(2.0)


def test_bqp_complex_ising_vdn_gate_advantage_dualities_and_treewidth_tn() -> None:
    # 1. BQP-complete imaginary-temperature Sherrington-Kirkpatrick spin glass [Van den Nest et al., Zoo #113]:
    #    Control-free `vdn_cluster_spin` matches `iqp_complex_ising` and `tensor_network_contraction`
    #    with strictly fewer 2-qubit entangling gates!
    r_vdn = tqg.estimate_ising_partition_function("k5_spin_glass", beta=0.55j, method="vdn_cluster_spin")
    r_iqp = tqg.estimate_ising_partition_function("k5_spin_glass", beta=0.55j, method="iqp_complex_ising")
    r_tn = tqg.estimate_ising_partition_function("k5_spin_glass", beta=0.55j, method="tensor_network_contraction")

    z_ex_re = r_vdn.diagnostics["exact_partition_real"]
    z_ex_im = r_vdn.diagnostics["exact_partition_imag"]
    for r in (r_vdn, r_iqp, r_tn):
        assert np.isclose(r.diagnostics["estimated_partition_real"], z_ex_re, atol=1e-9)
        assert np.isclose(r.diagnostics["estimated_partition_imag"], z_ex_im, atol=1e-9)
    assert r_vdn.resources["two_qubit_gates"] < r_iqp.resources["two_qubit_gates"]

    # 2. Mixed complex inverse temperature beta = 0.35 + 0.7j (simultaneous decay + sign oscillation!)
    r_cplx_iqp = tqg.estimate_ising_partition_function("square_2x2", beta=0.35 + 0.7j, method="iqp_complex_ising")
    r_cplx_tn = tqg.estimate_ising_partition_function("square_2x2", beta=0.35 + 0.7j, method="tensor_network_contraction")
    assert np.isclose(r_cplx_iqp.diagnostics["estimated_partition_real"], r_cplx_iqp.diagnostics["exact_partition_real"], atol=1e-9)
    assert np.isclose(r_cplx_iqp.diagnostics["estimated_partition_imag"], r_cplx_iqp.diagnostics["exact_partition_imag"], atol=1e-9)
    assert np.isclose(r_cplx_tn.diagnostics["estimated_partition_real"], r_cplx_iqp.diagnostics["exact_partition_real"], atol=1e-9)

    # 3. Kramers-Wannier / Eulerian loop expansion [Zoo #45, #67] & Ising == Q=2 Potts duality [Zoo #3]!
    ana_c4 = tqg.analyze_partition_function("cycle_4", beta=0.45 + 0.3j)
    assert ana_c4["duality_verifications"]["eulerian_high_temp_verified"] is True
    assert ana_c4["duality_verifications"]["ising_potts_q2_duality_verified"] is True

    beta_d = 0.4j
    j0 = -1.0  # ferromagnetic cycle_4 has J_e = -1.0
    z_ising_c4 = tqg.estimate_ising_partition_function("cycle_4", beta=beta_d, method="vdn_cluster_spin")
    z_potts_c4 = tqg.estimate_potts_partition_function(
        "cycle_4", potts_q=2, potts_coupling=-2.0 * beta_d * j0, method="tutte_potts_tl"
    )
    z_i = complex(z_ising_c4.diagnostics["estimated_partition_real"], z_ising_c4.diagnostics["estimated_partition_imag"])
    z_p = complex(z_potts_c4.diagnostics["estimated_partition_real"], z_potts_c4.diagnostics["estimated_partition_imag"])
    assert np.isclose(z_i, cmath.exp(beta_d * j0 * 4) * z_p, atol=1e-9)

    # 4. Arad-Landau [Zoo #112] treewidth qubit compression on 6-spin path_6 & square_2x3!
    r_path6_tn = tqg.estimate_ising_partition_function("path_6", beta=0.6, method="tensor_network_contraction")
    r_path6_mcmc = tqg.estimate_ising_partition_function("path_6", beta=0.6, method="quantum_walk_mcmc")
    assert r_path6_tn.resources["num_qubits"] < r_path6_mcmc.resources["num_qubits"]
    assert np.isclose(r_path6_tn.diagnostics["estimated_partition_real"], r_path6_tn.diagnostics["exact_partition_real"], atol=1e-9)
    assert np.isclose(r_path6_mcmc.diagnostics["estimated_partition_real"], r_path6_mcmc.diagnostics["exact_partition_real"], atol=1e-9)


def test_quantum_gibbs_free_energy_telescoping_szegedy_mcmc_and_qae() -> None:
    # 1. Non-commuting Quantum Hamiltonians: H2 molecule & Heisenberg XYZ across GQSP, Telescoping & DQC1 LCU!
    ham_h2 = tqg.h2_molecular_hamiltonian("2qubit")
    r_gqsp = tqg.estimate_free_energy(ham_h2, beta=1.4, method="qsvt_gibbs_trace", error_budget=1e-6)
    r_pw = tqg.estimate_free_energy(ham_h2, beta=1.4, method="poulin_wocjan_telescoping", error_budget=1e-4)
    r_dqc1 = tqg.estimate_free_energy(ham_h2, beta=1.4, method="dqc1_fourier_trace", fourier_modes=6, error_budget=1e-5)

    exact_z = r_gqsp.diagnostics["exact_partition_real"]
    exact_f = r_gqsp.diagnostics["exact_helmholtz_free_energy"]
    assert np.isclose(r_gqsp.diagnostics["estimated_partition_real"], exact_z, rtol=1e-4)
    assert np.isclose(r_gqsp.diagnostics["estimated_helmholtz_free_energy"], exact_f, atol=1e-4)
    assert np.isclose(r_pw.diagnostics["estimated_partition_real"], exact_z, rtol=1.5e-2)
    assert np.isclose(r_dqc1.diagnostics["estimated_partition_real"], exact_z, rtol=5e-3)

    # Poulin-Wocjan telescoping boosts final-stage success probability vs direct cold GQSP!
    assert r_pw.diagnostics["estimated_success_probability"] > r_gqsp.diagnostics["estimated_success_probability"]

    # 2. Szegedy Quantum Walk MCMC (`quantum_walk_mcmc` [Zoo #122, #265]): quadratic mixing speedup
    r_walk = tqg.estimate_ising_partition_function("frustrated_triangle", beta=0.9, method="quantum_walk_mcmc")
    assert np.isclose(r_walk.diagnostics["estimated_partition_real"], r_walk.diagnostics["exact_partition_real"], atol=1e-9)
    assert r_walk.diagnostics["quantum_szegedy_steps"] <= r_walk.diagnostics["classical_mixing_steps"]

    # 3. Coherent Quantum Amplitude Estimation (`qae_chebyshev_mcmc` [Cornelissen & Hamoudi, Zoo #471]):
    #    6-bit QAE achieves tighter accuracy than coarse 2-bit QAE!
    r_qae_coarse = tqg.estimate_ising_partition_function(
        "triangle_ising", beta=0.5, method="qae_chebyshev_mcmc", qae_ancillas=2
    )
    r_qae_fine = tqg.estimate_ising_partition_function(
        "triangle_ising", beta=0.5, method="qae_chebyshev_mcmc", qae_ancillas=6
    )
    z_tri = r_qae_fine.diagnostics["exact_partition_real"]
    err_fine = abs(r_qae_fine.diagnostics["estimated_partition_real"] - z_tri)
    err_coarse = abs(r_qae_coarse.diagnostics["estimated_partition_real"] - z_tri)
    assert err_fine < err_coarse and err_fine / z_tri < 0.03


def test_potts_tutte_spanning_trees_gauss_sum_iccc_and_qwgt() -> None:
    # 1. Q=3 Potts (real & complex coupling), non-integer Beraha Q = phi^2, & Tutte spanning trees T_G(1, 1)!
    r_p3 = tqg.estimate_potts_partition_function("potts_diamond", potts_q=3, potts_coupling=0.5 + 0.4j)
    assert np.isclose(r_p3.diagnostics["estimated_partition_real"], r_p3.diagnostics["exact_partition_real"], atol=1e-9)
    assert np.isclose(r_p3.diagnostics["estimated_partition_imag"], r_p3.diagnostics["exact_partition_imag"], atol=1e-9)

    phi_sq = 4.0 * (math.cos(math.pi / 5.0) ** 2)
    r_beraha = tqg.estimate_potts_partition_function("potts_triangle", potts_q=phi_sq, potts_coupling=0.6j)
    assert np.isclose(r_beraha.diagnostics["estimated_partition_real"], r_beraha.diagnostics["exact_partition_real"], atol=1e-9)

    # Diamond graph (K_4 minus 1 edge) has exactly 8 spanning trees -> T_diamond(1, 1) == 8!
    r_trees = tqg.estimate_potts_partition_function("potts_diamond", tutte_x=1.0, tutte_y=1.0)
    assert np.isclose(r_trees.diagnostics["estimated_partition_real"], 8.0, atol=1e-9)

    # 2. Cyclotomic ICCC Potts via Quantum Gauss Sums [Geraci & Lidar, Zoo #47]:
    #    Test Q=5 (1 mod 4: Gauss sum = +/-1) and Q=7 (3 mod 4: Gauss sum = +/-i) on residues & non-residues!
    iccc_5_res = tqg.estimate_partition_function(
        "iccc_5", gauss_multiplier_a=1, gauss_shift_b=1, potts_coupling=0.5
    )  # ab = 1 (quadratic residue mod 5 -> +1)
    iccc_5_non = tqg.estimate_partition_function(
        "iccc_5", gauss_multiplier_a=2, gauss_shift_b=1, potts_coupling=0.5
    )  # ab = 2 (non-residue mod 5 -> -1)
    assert iccc_5_res.diagnostics["estimated_legendre_character"] == 1
    assert iccc_5_non.diagnostics["estimated_legendre_character"] == -1
    assert np.isclose(iccc_5_res.diagnostics["estimated_partition_real"], iccc_5_res.diagnostics["exact_partition_real"], atol=1e-9)
    assert np.isclose(iccc_5_non.diagnostics["estimated_partition_real"], iccc_5_non.diagnostics["exact_partition_real"], atol=1e-9)

    iccc_7_res = tqg.estimate_partition_function("iccc_7", gauss_multiplier_a=2, gauss_shift_b=1, potts_coupling=0.4)  # 2 is residue mod 7 -> +i
    iccc_7_non = tqg.estimate_partition_function("iccc_7", gauss_multiplier_a=3, gauss_shift_b=1, potts_coupling=0.4)  # 3 is non-residue mod 7 -> -i
    assert np.isclose(iccc_7_res.diagnostics["estimated_gauss_sum_imag"], 1.0 / 1.0, atol=1e-9)
    assert np.isclose(iccc_7_non.diagnostics["estimated_gauss_sum_imag"], -1.0, atol=1e-9)
    assert np.isclose(iccc_7_non.diagnostics["estimated_partition_real"], iccc_7_non.diagnostics["exact_partition_real"], atol=1e-9)

    # 3. Quadratically Signed Weight Enumerator S(A, B, x, y) [Geraci, Zoo #45; Knill & Laflamme, Zoo #65]
    r_qwgt = tqg.estimate_partition_function(
        "qwgt_knill_laflamme_4", model_type="qwgt_code", qwgt_x=1.5, qwgt_y=2.5, method="qwgt_ising_code"
    )
    assert np.isclose(r_qwgt.diagnostics["estimated_partition_real"], r_qwgt.diagnostics["exact_partition_real"], atol=1e-9)
    assert r_qwgt.diagnostics["estimated_qwgt_sign"] == r_qwgt.diagnostics["exact_qwgt_sign"]


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_cli(tmp_path: Path) -> None:
    # 1. Native Qiskit, Cirq, PennyLane, and Qrisp engines + TQGSubroutineGate + .controlled()/.inverse()
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_ising_partition_function(
            "triangle_ising",
            beta=0.6j,
            method="iqp_complex_ising",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
        )
        assert np.isclose(
            r_sdk.diagnostics["estimated_partition_real"],
            r_sdk.diagnostics["exact_partition_real"],
            atol=1e-9,
        )

    sub_cirq = tqg.build_partition_function_subroutine("k4_spin_glass", beta=0.65j, source_language="cirq")
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1
    assert np.allclose(
        sub_cirq.inverse().to_unitary("big") @ sub_cirq.to_unitary("big"),
        np.eye(1 << sub_cirq.num_qubits),
        atol=1e-11,
    )
    assert sub_cirq.controlled(1).num_qubits == sub_cirq.num_qubits + 1

    # 2. Symbolic imaginary_beta="gamma" across Qiskit, Cirq, PennyLane + OpenQASM 3.0 + Parameter-Shift energy moment!
    for sdk_sym in ("qiskit", "cirq", "pennylane"):
        sym_sub = tqg.build_partition_function_subroutine(
            "ferro_dimer",
            imaginary_beta="gamma",
            method="iqp_complex_ising",
            source_language=sdk_sym,
        )
        assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("gamma",)
        assert "input" in sym_sub.to_language("openqasm3")
        bound = sym_sub.bind_parameters({"gamma": 0.75})
        assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"gamma": 0.75}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"gamma": 0.75}, {"Z": 1.0}, method="finite_diff")
    # For ferro_dimer (E in {-1, -1, +1, +1}), Re(Z(i gamma))/4 = cos(gamma), so d/dgamma <Z_probe> = -sin(gamma)!
    assert np.isclose(g_ps["gamma"], -math.sin(0.75), atol=1e-6)
    assert np.isclose(g_ps["gamma"], g_fd["gamma"], atol=1e-5)

    # 3. Shots & Noisy density-matrix simulation + ZNE mitigation
    shot_res = tqg.estimate_ising_partition_function("ferro_dimer", beta=0.5j, mode="shots", shots=4096)
    assert abs(shot_res.diagnostics["estimated_quadrature_from_shots"] - shot_res.diagnostics["exact_measured_quadrature"]) < 0.06

    exact_exp = tqg.estimate_ising_partition_function(
        "triangle_ising", beta=0.5j, method="iqp_complex_ising"
    ).expectation_values[0]
    mit_res = tqg.estimate_ising_partition_function(
        "triangle_ising",
        beta=0.5j,
        method="iqp_complex_ising",
        mode="density_matrix",
        two_qubit_depolarizing=0.015,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(mit_res.expectation_values[0] - exact_exp) < abs(mit_res.unmitigated_expectation_values[0] - exact_exp)

    # 4. Multi-level dialect lowering + Declarative SubroutineDAG
    sub_d = tqg.build_partition_function_subroutine("square_2x2", beta=0.6j, method="vdn_cluster_spin")
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=sub_d.num_qubits,
        ops=[
            tqg.PartitionFunctionDialectOp(
                qubits=tuple(range(sub_d.num_qubits)),
                model="square_2x2",
                beta=0.6j,
                method="vdn_cluster_spin",
            )
        ],
    )
    assert prog.lower_to_logical_ir().num_qubits == sub_d.num_qubits

    dag = SubroutineDAG.from_dict(
        {
            "name": "partition_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "ising_partition_function",
                    "targets": "probe",
                    "model": "square_2x2",
                    "beta": 0.0,
                    "imaginary_beta": 0.65,
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and len(dag_res.expectation_values) == 1

    # 5. 500-spin Fault-Tolerant QRE + compilation_mode='resource_only' + Disk Cache + CLI + Example 08
    qre_vdn = estimate_partition_function_resources(num_spins=500, num_edges=2500, method="vdn_cluster_spin")
    qre_iqp = estimate_partition_function_resources(num_spins=500, num_edges=2500, method="iqp_complex_ising")
    qre_tn = estimate_partition_function_resources(num_spins=500, num_edges=950, treewidth=25, method="tensor_network_contraction")
    qre_gauss = estimate_partition_function_resources(prime_q=1_000_003, model_type="iccc_gauss_potts", method="gauss_sum_iccc_potts")
    assert qre_vdn.t_gates_total < qre_iqp.t_gates_total
    assert qre_tn.logical_data_qubits == 25
    assert qre_gauss.logical_data_qubits == 20  # ceil(log2(1,000,003)) == 20 qubits!

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="partition_functions",
            parameters={"hamiltonian": tqg.transverse_field_ising(120), "beta": 1.0},
            hyperparameters={"method": "qsvt_gibbs_trace"},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits > 240

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "partition_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="partition_functions",
        parameters={"model": "square_2x2", "beta": 0.6j},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    pts_ising = run_partition_functions_benchmark("k4_spin_glass", beta=0.65j)
    pts_q = run_partition_functions_benchmark("h2", model_type="quantum_gibbs", beta=0.9)
    assert len(pts_ising) >= 4 and any(p.pareto_optimal for p in pts_ising)
    assert len(pts_q) >= 4 and any(p.pareto_optimal for p in pts_q)

    assert cli_main(["info", "partition_functions"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "ising_complex_iqp_cirq.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "tfim_quantum_partition_qiskit.yaml")]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "tfim_quantum_partition_qiskit.yaml"), "--format", "qir"]) == 0
    assert cli_main(["bench", "--algorithm", "partition_functions"]) == 0

    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "08_partition_functions.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Example 08 failed:\n{proc.stderr}\n{proc.stdout}"
