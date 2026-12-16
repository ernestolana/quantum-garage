r"""Comprehensive verification & validation suite for Quantum Chaos and Dynamical Correlations
(`quantum_chaos_and_dynamical_correlations`).

Covers:
1. Quantum Algorithm Zoo catalog registration, speedup metadata, aliases, and refs [606–611].
2. Scrambling, butterfly light-cone, MSS chaos bound, LDOS, and SFF analyzer (`analyze_quantum_chaos_and_correlations`),
   including 200-qubit algebraic BCH commutator scaling.
3. All OTOC synthesis families & ensembles:
   - `swingle_interferometric` [Swingle et al., Zoo #607] (control-free evolution gate reduction!)
   - `dqc1_hadamard_trace` [Knill–Laflamme 1998; Poulin et al., Zoo #606; Roy Moulik & Strelchuk, Zoo #608]
     including 8-point $\mathrm{OTOC}^{(2)}$ (`otoc_order=2`) and non-Hermitian local unitaries!
   - `tfd_purified_otoc` [Maldacena–Shenker–Stanford 2016; Swingle et al. #607] parallel transpose-channel
     thermally regulated OTOC composing `PreparingEigenstatesAndThermalStates` + `HamiltonianSimulation`!
   - `gqsp_interferometric` optimal Single-Ancilla GQSP block-encoded OTOC & Loschmidt echo!
   - `swap_twirled_otoc` phase-insensitive $|C|^2$ CSWAP / doubled-channel test!
4. Loschmidt Echoes (`direct_echo` & Haar-averaged DQC1 fidelity decay [Zoo #606]),
   `pedernales_multitime` 2-time & 3-time correlation functions (`real` & `imag` quadratures [Zoo #609]),
   and `ldos_qpe` QPE spectral-window Local Density of States sampling [Emerson et al., Zoo #610].
5. 1D Haar-random brickwork OTOC & provably polynomial-time classical window propagation (`haar_brickwork`
   & `estimate_1d_brickwork_otoc_classical` at $n=4$ exact and $n=60$ qubits [Lewis et al., Zoo #611]).
6. Full TQG OS Integration:
   - Native `qiskit`, `cirq`, `pennylane`, and `qrisp` engines + `TQGSubroutineGate` composition
   - Symbolic `SymPy` `time='t'` OpenQASM 3.0 export, `.bind_parameters()`, & Parameter-Shift $\partial_t F(t)$
   - DQC1 finite-shot sampling + noisy density-matrix simulation with ZNE error mitigation
   - `QuantumChaosDialectOp`, `SubroutineDAG`, 500-qubit Fault-Tolerant QRE, Disk Cache, CLI & Pareto Benchmark!
"""

from __future__ import annotations

from pathlib import Path
import cirq
import numpy as np
import pytest

import tqg
from tqg.benchmark import run_quantum_chaos_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.languages.pennylane_plugin import compute_observable_gradients
from tqg.resource_estimation import estimate_quantum_chaos_resources
from tqg.workflows import SubroutineDAG


def _chaotic_mixed_field_ising(num_qubits: int = 3) -> tqg.PauliHamiltonian:
    """Non-integrable mixed-field Ising chain H = -J sum Z_i Z_{i+1} - h_x sum X_i - h_z sum Z_i."""
    sparse = []
    for i in range(num_qubits - 1):
        sparse.append(("ZZ", [i, i + 1], -1.0))
    for i in range(num_qubits):
        sparse.append(("X", [i], -1.05))
        sparse.append(("Z", [i], -0.5))
    return tqg.PauliHamiltonian.from_sparse_terms(num_qubits, sparse, label=f"ChaoticIsing_{num_qubits}q")


def test_zoo_catalog_metadata_aliases_and_chaos_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "quantum_chaos_and_dynamical_correlations" in slugs

    for alias in ("quantum_chaos", "otoc", "loschmidt_echo", "scrambling", "local_density_of_states"):
        entry = tqg.ZooRegistry.get_entry(alias)
        assert entry.slug == "quantum_chaos_and_dynamical_correlations"
        assert entry.speedup == "Superpolynomial"
        assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
        refs_joined = " ".join(entry.key_references)
        for cite_num in ("606", "607", "608", "609", "610", "611"):
            assert cite_num in refs_joined

    # Validate scrambling vs integrable conservation & MSS chaos bound
    chaotic_h = _chaotic_mixed_field_ising(3)
    ana = tqg.analyze_quantum_chaos_and_correlations(
        chaotic_h,
        operator_w="Z0",
        operator_v="X2",
        times=[0.0, 0.4, 0.8, 1.4],
        beta=1.2,
    )
    assert ana["exact_available"] is True
    assert np.isclose(ana["otoc_infinite_temp"][0], 1.0, atol=1e-12)
    assert np.isclose(ana["loschmidt_echo_pure"][0], 1.0, atol=1e-12)
    assert np.isclose(ana["haar_averaged_fidelity_decay"][0], 1.0, atol=1e-12)
    # Information scrambles across the chain from site 0 to site 2 by t = 1.4
    assert ana["scrambling_commutator_sq"][-1] > 0.2
    assert ana["satisfies_mss_bound"] is True

    # Commuting Hamiltonian with Z observables never scrambles Z0 against Z2
    diag_h = tqg.PauliHamiltonian.from_pauli_strings({"ZZI": -1.0, "IZZ": -1.0})
    ana_int = tqg.analyze_quantum_chaos_and_correlations(diag_h, operator_w="Z0", operator_v="Z2", times=[0.0, 1.5, 3.0])
    assert np.allclose(ana_int["otoc_infinite_temp"], 1.0, atol=1e-12)

    # 200-qubit analytical BCH commutator scaling without 2^200 matrices
    big_h = tqg.transverse_field_ising(200, j_coupling=1.0, h_field=0.7)
    ana_200 = tqg.analyze_quantum_chaos_and_correlations(big_h)
    assert ana_200["num_qubits"] == 200 and ana_200["exact_available"] is False
    assert ana_200["short_time_hw_commutator_norm_sq"] > 0.0


@pytest.mark.parametrize(
    "method",
    [
        "swingle_interferometric",
        "dqc1_hadamard_trace",
        "gqsp_interferometric",
    ],
)
def test_dqc1_infinite_temperature_otoc_methods_and_gate_advantage(method: str) -> None:
    ham = _chaotic_mixed_field_ising(2)
    res = tqg.estimate_otoc(
        ham,
        time=0.75,
        operator_w="Z0",
        operator_v="X1",
        ensemble="infinite_temperature",
        method=method,
        error_budget=1e-5,
    )
    exact_re = res.diagnostics["exact_correlator_real"]
    assert res.expectation_values is not None
    assert abs(res.expectation_values[0] - exact_re) < 3e-3
    assert res.fidelity_vs_exact is not None and res.fidelity_vs_exact > 0.9999

    if method == "swingle_interferometric":
        sub_dqc1 = tqg.build_quantum_chaos_subroutine(ham, time=0.75, method="dqc1_hadamard_trace", error_budget=1e-4)
        sub_sw = tqg.build_quantum_chaos_subroutine(ham, time=0.75, method="swingle_interferometric", error_budget=1e-4)
        assert sub_sw.resource_summary()["two_qubit_gates"] < sub_dqc1.resource_summary()["two_qubit_gates"]


def test_pure_thermal_and_tfd_regulated_otocs_plus_nonhermitian_and_higher_order() -> None:
    ham = tqg.heisenberg_xyz(2, jx=0.9, jy=0.6, jz=1.2, hz=0.35)

    # 1. Pure-state OTOC (real & imag quadratures) with non-Hermitian S-gate observable V!
    s_gate_2x2 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=complex)
    for quad in ("real", "imag"):
        r_pure = tqg.estimate_otoc(
            ham,
            time=0.65,
            operator_w="X0",
            operator_v=s_gate_2x2,
            ensemble="pure_state",
            system_state="plus",
            quadrature=quad,
            method="swingle_interferometric",
            error_budget=1e-5,
        )
        target_v = r_pure.diagnostics["exact_measured_quadrature"]
        assert abs(r_pure.expectation_values[0] - target_v) < 3e-3

    # 2. Thermal Gibbs OTOC & Parallel Transpose-Channel Thermofield-Double Regulated OTOC
    r_gibbs = tqg.estimate_otoc(
        ham,
        time=0.6,
        operator_w="Z0",
        operator_v="X1",
        ensemble="thermal_gibbs",
        beta=1.1,
        method="swingle_interferometric",
        error_budget=1e-4,
    )
    assert abs(r_gibbs.expectation_values[0] - r_gibbs.diagnostics["exact_correlator_real"]) < 1.5e-2

    r_tfd = tqg.estimate_otoc(
        ham,
        time=0.6,
        operator_w="Z0",
        operator_v="X1",
        ensemble="thermally_regulated",
        beta=1.1,
        method="tfd_purified_otoc",
        error_budget=1e-4,
    )
    assert abs(r_tfd.expectation_values[0] - r_tfd.diagnostics["exact_correlator_real"]) < 1.5e-2

    # 3. Second-order (8-point) OTOC^(2) via DQC1 Hadamard trace
    r_k2 = tqg.estimate_otoc(
        ham,
        time=0.5,
        operator_w="Z0",
        operator_v="X1",
        otoc_order=2,
        method="dqc1_hadamard_trace",
        error_budget=1e-5,
    )
    assert abs(r_k2.expectation_values[0] - r_k2.diagnostics["exact_correlator_real"]) < 5e-3


def test_loschmidt_echo_haar_fidelity_multitime_correlators_and_ldos_qpe() -> None:
    ham = tqg.transverse_field_ising(2, j_coupling=1.0, h_field=0.6)
    pert = tqg.PauliHamiltonian.from_pauli_strings({"ZI": 0.8, "IX": 0.4})

    # 1. Zero-ancilla Direct Loschmidt Echo M(t)|psi_0>
    res_dir = tqg.estimate_loschmidt_echo(
        ham,
        time=0.9,
        perturbation=pert,
        perturbation_strength=0.35,
        ensemble="pure_state",
        method="direct_echo",
        error_budget=1e-5,
    )
    assert res_dir.resources["num_ancilla_qubits"] == 0
    assert res_dir.statevector is not None
    echo_prob = float(abs(res_dir.statevector[0]) ** 2)
    assert np.isclose(echo_prob, res_dir.diagnostics["exact_loschmidt_echo"], atol=2e-3)
    assert res_dir.fidelity_vs_exact > 0.9999

    # 2. Haar-averaged fidelity decay [Poulin et al., Zoo #606] via DQC1, GQSP, & Swap-Twirled |f_bar|^2
    for m_echo in ("dqc1_hadamard_trace", "gqsp_interferometric", "swap_twirled_otoc"):
        res_haar = tqg.estimate_loschmidt_echo(
            ham,
            time=0.8,
            perturbation=pert,
            perturbation_strength=0.4,
            ensemble="infinite_temperature",
            method=m_echo,
            error_budget=1e-5,
        )
        assert np.isclose(
            res_haar.diagnostics["estimated_haar_averaged_fidelity"],
            res_haar.diagnostics["exact_haar_averaged_fidelity"],
            atol=4e-3,
        )

    # 3. Pedernales et al. [Zoo #609] 2-time (control-free evolution!) & 3-time dynamical correlators
    for quad in ("real", "imag"):
        r_2t = tqg.estimate_dynamical_correlator(
            ham,
            correlation_type="multi_time_correlator",
            correlator_operators=["X0", "Z1"],
            correlator_times=[0.2, 0.85],
            ensemble="pure_state",
            system_state="plus",
            quadrature=quad,
            method="pedernales_multitime",
            error_budget=1e-5,
        )
        assert abs(r_2t.expectation_values[0] - r_2t.diagnostics["exact_measured_quadrature"]) < 3e-3

    r_3t = tqg.estimate_dynamical_correlator(
        ham,
        correlation_type="multi_time_correlator",
        correlator_operators=["Z0", "X1", "Z0"],
        correlator_times=[0.1, 0.5, 0.9],
        ensemble="infinite_temperature",
        method="pedernales_multitime",
        error_budget=1e-5,
    )
    assert abs(r_3t.expectation_values[0] - r_3t.diagnostics["exact_correlator_real"]) < 4e-3

    # 4. Emerson-Lloyd-Poulin-Cory [Zoo #610] QPE Local Density of States spectral window sampler
    res_ldos = tqg.estimate_dynamical_correlator(
        ham,
        correlation_type="ldos",
        perturbation=pert,
        perturbation_strength=0.3,
        method="ldos_qpe",
        qpe_ancillas=4,
        error_budget=1e-5,
    )
    assert res_ldos.density_matrix is not None and res_ldos.density_matrix.shape == (16, 16)
    assert res_ldos.fidelity_vs_exact > 0.999
    sim_bins = np.real(np.diag(res_ldos.density_matrix))
    assert np.allclose(sim_bins, res_ldos.diagnostics["exact_ldos_window_probabilities"], atol=2e-3)


def test_1d_haar_brickwork_quantum_and_60_qubit_classical_window_propagation() -> None:
    """Validate Lewis, Mele, de Wolf, McClean & Abbas (2026) [Zoo #611] 1D Haar brickwork OTOC^(1)."""
    # 1. Exact agreement between quantum circuit and classical window propagation on 4 qubits (depth 2)
    res_bw = tqg.estimate_otoc(
        num_qubits=4,
        brickwork_depth=2,
        operator_w="Z1",
        operator_v="X2",
        ensemble="infinite_temperature",
        method="haar_brickwork",
        random_seed=123,
    )
    q_otoc = res_bw.expectation_values[0]
    win_info = res_bw.diagnostics["classical_window_propagation"]
    assert win_info["exact_inside_light_cone"] is True
    assert np.isclose(q_otoc, win_info["otoc_estimate"], atol=1e-10)
    assert np.isclose(q_otoc, res_bw.diagnostics["exact_correlator_real"], atol=1e-10)

    # 2. Polynomial-time 60-qubit classical window propagation (both outside & inside light-cone!)
    out_cone = tqg.estimate_1d_brickwork_otoc_classical(
        60,
        depth=4,
        operator_w="Z10",
        operator_v="X50",
        seed=7,
    )
    assert out_cone["outside_light_cone"] is True and out_cone["otoc_estimate"] == 1.0

    in_cone_60q = tqg.estimate_1d_brickwork_otoc_classical(
        60,
        depth=5,
        operator_w="Z30",
        operator_v="X32",
        window_radius=3,
        seed=7,
    )
    assert in_cone_60q["num_qubits"] == 60
    assert -1.0 <= in_cone_60q["otoc_estimate"] <= 1.0
    assert in_cone_60q["scrambling_commutator_sq"] > 0.1


def test_multi_sdk_symbolic_gradients_shots_zne_dialects_dag_qre_and_bench(tmp_path: Path) -> None:
    ham = _chaotic_mixed_field_ising(2)

    # 1. Native Cirq, PennyLane, and Qrisp engines + Cirq TQGSubroutineGate
    for sdk in ("cirq", "pennylane", "qrisp"):
        r_sdk = tqg.estimate_otoc(
            ham,
            time=0.6,
            operator_w="Z0",
            operator_v="X1",
            source_language=sdk,
            target_language="cirq" if sdk == "cirq" else sdk,
            error_budget=1e-4,
        )
        assert abs(r_sdk.expectation_values[0] - r_sdk.diagnostics["exact_correlator_real"]) < 4e-3

    sub_cirq = tqg.build_quantum_chaos_subroutine(ham, time=0.6, source_language="cirq")
    c_gate = sub_cirq.to_cirq_gate()
    c_circ = cirq.Circuit(c_gate.on(*cirq.LineQubit.range(sub_cirq.num_qubits)))
    assert len(list(c_circ.all_operations())) == 1

    # 2. Symbolic time="t" template -> OpenQASM 3.0 -> bind_parameters -> exact Parameter-Shift dF/dt!
    sym_sub = tqg.build_quantum_chaos_subroutine(
        ham,
        time="t",
        ensemble="pure_state",
        operator_w="Z0",
        operator_v="X1",
        source_language="pennylane",
        trotter_steps=2,
    )
    assert sym_sub.ir.is_parameterized and sym_sub.free_parameters == ("t",)
    assert "input" in sym_sub.to_language("openqasm3")
    bound = sym_sub.bind_parameters({"t": 0.55})
    assert not bound.ir.is_parameterized

    g_ps = compute_observable_gradients(sym_sub, {"t": 0.55}, {"Z": 1.0}, method="parameter_shift")
    g_fd = compute_observable_gradients(sym_sub, {"t": 0.55}, {"Z": 1.0}, method="finite_diff")
    assert np.isclose(g_ps["t"], g_fd["t"], atol=1e-4)

    # 3. Finite-shot DQC1 sampling & Noisy density-matrix simulation + ZNE mitigation
    shot_res = tqg.estimate_otoc(ham, time=0.5, mode="shots", shots=4096)
    assert abs(shot_res.diagnostics["estimated_quadrature_from_shots"] - shot_res.diagnostics["exact_correlator_real"]) < 0.06

    exact_otoc = tqg.estimate_otoc(ham, time=0.5, trotter_steps=2).expectation_values[0]
    mit_otoc = tqg.estimate_otoc(
        ham,
        time=0.5,
        trotter_steps=2,
        mode="density_matrix",
        two_qubit_depolarizing=0.012,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(mit_otoc.expectation_values[0] - exact_otoc) < abs(
        mit_otoc.unmitigated_expectation_values[0] - exact_otoc
    )

    # 4. Multi-level dialect lowering + Declarative SubroutineDAG
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=3,
        ops=[
            tqg.QuantumChaosDialectOp(
                hamiltonian=ham,
                qubits=(0, 1, 2),
                evolution_time=0.5,
                ensemble="pure_state",
                method="swingle_interferometric",
            )
        ],
    )
    assert prog.lower_to_logical_ir().num_qubits == 3

    dag = SubroutineDAG.from_dict(
        {
            "name": "dqc1_otoc_dag",
            "registers": {"probe": 1},
            "stages": [
                {
                    "type": "otoc",
                    "targets": "probe",
                    "hamiltonian": {"ZZ": -1.0, "XI": -1.0, "IX": -1.0},
                    "evolution_time": 0.6,
                    "ensemble": "infinite_temperature",
                }
            ],
            "observables": [{"Z": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.expectation_values is not None and len(dag_res.expectation_values) == 1

    # 5. 500-qubit Fault-Tolerant QRE + compilation_mode='resource_only' + Disk Cache + CLI Bench
    ham_500 = tqg.transverse_field_ising(500, j_coupling=1.0, h_field=0.8)
    qre_sw = estimate_quantum_chaos_resources(ham_500, evolution_time=2.0, method="swingle_interferometric")
    qre_dqc1 = estimate_quantum_chaos_resources(ham_500, evolution_time=2.0, method="dqc1_hadamard_trace")
    assert qre_sw.logical_data_qubits == 500
    assert qre_sw.t_gates_total < qre_dqc1.t_gates_total

    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="quantum_chaos_and_dynamical_correlations",
            parameters={"hamiltonian": ham_500, "evolution_time": 2.0},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.num_qubits == qre_sw.total_logical_qubits

    GLOBAL_SUBROUTINE_CACHE.clear()
    c_dir = tmp_path / "chaos_cache"
    cfg_cache = tqg.TQGConfig(
        algorithm="quantum_chaos_and_dynamical_correlations",
        parameters={"hamiltonian": ham, "evolution_time": 0.5},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(c_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_cache)
    s2 = tqg.compile_subroutine(cfg_cache)
    assert s2.diagnostics.get("cache_hit") in ("memory", "disk") and s1.num_qubits == s2.num_qubits

    pts = run_quantum_chaos_benchmark(ham, evolution_time=0.6)
    assert len(pts) >= 5 and any(p.pareto_optimal for p in pts)
    assert cli_main(["info", "quantum_chaos"]) == 0
    assert cli_main(["bench", "--algorithm", "otoc", "--model", "tfim", "--qubits", "2", "--time", "0.6"]) == 0
