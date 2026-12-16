r"""Comprehensive verification & validation tests for Preparing Eigenstates and Thermal States
(`preparing_eigenstates_and_thermal_states`).

Covers:
1. Quantum Algorithm Zoo catalog registration, speedup metadata, aliases, and 18 key references.
2. Ground-state & interior excited-state synthesis across all algorithmic families:
   - `qsvt_chebyshev` (Gilyén et al. [433], Ge-Tura-Cirac [373]) + BHMT `.amplify()`
   - `qite` (Motta et al. [533], ground & folded-spectrum excited states, 0 ancillas)
   - `adiabatic` (Aspuru-Guzik [102], linear/cubic/quintic/sinusoidal smooth schedules)
   - `qpe_projection` (Aspuru-Guzik [102] composing `HamiltonianSimulation` + `.amplify()`)
   - `lcu_time_filter` (Ge-Tura-Cirac [373], Householder & Möttönen PREP)
   - `thermal_gradient_descent` (Chen, Huang, Preskill & Zhou [594])
   - `mps_sequential` (Schön et al. [323] zero-ancilla right-canonical MPS staircase)
   - `variational_free_energy` (HVA Rayleigh & folded-spectrum VQE + symbolic `SymPy` binding)
   - `exact_state` & degenerate ground-state eigenspace projector validation
3. Canonical Thermal / Gibbs ($\rho_\beta = e^{-\beta H}/Z(\beta)$ & Purified TFD $|\Psi_\beta\rangle_{AB}$)
   and Open-System Lindblad Steady States (`steady_state` [430]):
   - Monotonicity of internal energy $U(\beta)$ and exact high/low temperature limits
   - `qsvt_chebyshev` modified-Bessel Gibbs (`mixed` & `purified` + `.amplify()` without weight distortion)
   - `qite` deterministic $2n$-qubit Thermofield-Double Gibbs
   - `adiabatic` Ge–Molnár–Cirac [325] frustration-free TFD parent Hamiltonian
   - `lcu_time_filter` imaginary-time Taylor LCU (`multiplexed` & `unary_iteration`)
   - `oft_gibbs_sampler` KMS shifted detailed-balance Lindbladian (Chen et al. [457, 500, 619])
   - `mps_sequential` & `variational_free_energy` Martyn–Swingle Helmholtz Free-Energy VQE
4. Full TQG OS Integration:
   - Native `cirq`, `pennylane`, and `qrisp` engines + cross-language Qiskit <-> Cirq `TQGSubroutineGate`
   - Shot marginalization over `discard_qubits` & `ancilla_qubits`, noisy simulation + ZNE
   - `EigenThermalDialectOp` + `HamEvolutionDialectOp` thermal quench & `SubroutineDAG` YAML workflow
   - 500-qubit analytical Fault-Tolerant QRE (`compilation_mode='resource_only'`), Disk Cache, CLI & Benchmarks
"""

from __future__ import annotations

from pathlib import Path
import cirq
import numpy as np
import pytest

import tqg
from tqg.benchmark import run_eigen_thermal_benchmark
from tqg.cache import GLOBAL_SUBROUTINE_CACHE
from tqg.cli import main as cli_main
from tqg.resource_estimation import estimate_eigenstate_thermal_resources
from tqg.workflows import SubroutineDAG

ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_and_thermodynamic_analyzer() -> None:
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    slugs = {e.slug for e in active}
    assert "simulating_quantum_hamiltonian_dynamics" in slugs
    assert "preparing_eigenstates_and_thermal_states" in slugs

    entry = tqg.ZooRegistry.get_entry("thermal_state_preparation")
    assert entry.slug == "preparing_eigenstates_and_thermal_states"
    assert entry.speedup == "Superpolynomial"
    assert set(entry.implemented_languages) == {"qiskit", "cirq", "pennylane", "qrisp"}
    assert len(entry.key_references) >= 15

    # Thermodynamic monotonicity & exact beta -> 0 / beta -> inf limits
    ham = tqg.heisenberg_xyz(2, jx=1.0, jy=0.8, jz=1.2, hz=0.4)
    th_zero = tqg.analyze_spectrum_and_thermodynamics(ham, beta=0.0)
    th_mid = tqg.analyze_spectrum_and_thermodynamics(ham, beta=1.5)
    th_cold = tqg.analyze_spectrum_and_thermodynamics(ham, beta=25.0)

    assert np.isclose(th_zero["von_neumann_entropy"], 2.0 * np.log(2.0), atol=1e-10)
    assert th_zero["internal_energy"] > th_mid["internal_energy"] > th_cold["internal_energy"]
    assert np.isclose(th_cold["internal_energy"], th_cold["ground_energy"], atol=1e-6)


@pytest.mark.parametrize(
    "method,min_fidelity",
    [
        ("qsvt_chebyshev", 0.9995),
        ("qite", 0.995),
        ("adiabatic", 0.99),
        ("qpe_projection", 0.999),
        ("lcu_time_filter", 0.995),
        ("thermal_gradient_descent", 0.99),
        ("mps_sequential", 0.999999),
        ("variational_free_energy", 0.999),
        ("exact_state", 0.999999),
    ],
)
def test_all_ground_state_methods_on_entangled_hamiltonian(method: str, min_fidelity: float) -> None:
    # 2-qubit H2 molecular Hamiltonian has an entangled ground state
    h2 = tqg.h2_molecular_hamiltonian("2qubit")
    exact_e0 = tqg.analyze_spectrum_and_thermodynamics(h2)["ground_energy"]

    res = tqg.prepare_eigenstate(
        h2,
        method=method,
        observables=[h2],
        error_budget=1e-5,
    )
    assert res.fidelity_vs_exact is not None
    assert res.fidelity_vs_exact >= min_fidelity, f"{method} fidelity={res.fidelity_vs_exact}"
    assert abs(res.expectation_values[0] - exact_e0) < 2e-2


def test_heisenberg_singlet_and_degenerate_ground_subspace() -> None:
    # 1. Antiferromagnetic Heisenberg singlet |01> - |10> (orthogonal to |00> and |++>!)
    heis = tqg.heisenberg_xyz(2, jx=1.0, jy=1.0, jz=1.0, hz=0.0)
    res_singlet = tqg.prepare_eigenstate(heis, method="qsvt_chebyshev", observables=[heis], error_budget=1e-6)
    assert res_singlet.fidelity_vs_exact > 0.9999
    assert np.isclose(res_singlet.expectation_values[0], -3.0, atol=1e-4)

    # 2. Degenerate ferromagnetic Ising H = -Z_0 Z_1 (2-dimensional ground space span{|00>, |11>})
    ferro = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": -1.0})
    res_deg = tqg.prepare_eigenstate(ferro, method="adiabatic", observables=[ferro], error_budget=1e-4)
    assert res_deg.fidelity_vs_exact > 0.995
    assert np.isclose(res_deg.expectation_values[0], -1.0, atol=1e-2)


@pytest.mark.parametrize("method", ["qsvt_chebyshev", "qpe_projection", "lcu_time_filter", "qite", "mps_sequential", "variational_free_energy"])
def test_interior_excited_eigenstate_preparation(method: str) -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 1.1, "XI": 0.45, "IZ": -0.35})
    evals = np.linalg.eigvalsh(ham.to_matrix("big"))
    e1 = float(evals[1])

    res = tqg.prepare_eigenstate(
        ham,
        state_type="excited_state",
        eigenstate_index=1,
        method=method,
        observables=[ham],
        error_budget=1e-5,
    )
    assert res.fidelity_vs_exact > 0.985, f"Excited state failed for {method}: {res.fidelity_vs_exact}"
    assert abs(res.expectation_values[0] - e1) < 2.5e-2


@pytest.mark.parametrize(
    "method,min_fidelity",
    [
        ("qsvt_chebyshev", 0.9999),
        ("qite", 0.995),
        ("adiabatic", 0.99),
        ("lcu_time_filter", 0.999),
        ("oft_gibbs_sampler", 0.998),
        ("mps_sequential", 0.999999),
        ("variational_free_energy", 0.99),
        ("exact_state", 0.999999),
    ],
)
def test_all_thermal_gibbs_state_methods_mixed_and_purified(method: str, min_fidelity: float) -> None:
    tfim = tqg.transverse_field_ising(2, j_coupling=0.9, h_field=0.55)
    beta = 1.2
    thermo = tqg.analyze_spectrum_and_thermodynamics(tfim, beta=beta)

    res_mixed = tqg.prepare_thermal_state(
        tfim,
        beta=beta,
        thermal_representation="mixed",
        method=method,
        observables=[tfim],
        error_budget=1e-5,
    )
    assert res_mixed.density_matrix is not None
    assert res_mixed.density_matrix.shape == (4, 4)
    assert res_mixed.fidelity_vs_exact >= min_fidelity, f"{method} Uhlmann fidelity={res_mixed.fidelity_vs_exact}"
    assert abs(res_mixed.expectation_values[0] - thermo["internal_energy"]) < 3.5e-2

    # Also test Purified 2n-qubit Thermofield-Double statevector for TFD-capable methods
    if method in ("qsvt_chebyshev", "qite", "mps_sequential", "exact_state"):
        res_pur = tqg.prepare_thermal_state(
            tfim,
            beta=beta,
            thermal_representation="purified",
            method=method,
            error_budget=1e-5,
        )
        assert res_pur.statevector is not None
        assert res_pur.statevector.shape == (16,)
        assert res_pur.fidelity_vs_exact >= min_fidelity


def test_bhmt_state_preparation_amplitude_amplification_preserves_boltzmann_weights() -> None:
    """Verify Poulin-Wocjan [121] / BHMT state-preparation amplitude amplification boosts success
    probability without Chebyshev-distorting non-unitary Gibbs Boltzmann weights!
    """
    ham = tqg.h2_molecular_hamiltonian("2qubit")
    sub_raw = tqg.build_thermal_state_subroutine(ham, beta=1.6, method="qsvt_chebyshev", error_budget=1e-6)
    cfg = tqg.TQGConfig(
        algorithm="preparing_eigenstates_and_thermal_states",
        parameters={"hamiltonian": ham, "state_type": "thermal", "beta": 1.6, "observables": [ham]},
    )
    res_raw = tqg.ExecutionEngine().execute(sub_raw, cfg)

    sub_amp = sub_raw.amplify(rounds=1)
    res_amp = tqg.ExecutionEngine().execute(sub_amp, cfg)

    assert res_amp.post_selection_probability > res_raw.post_selection_probability
    assert res_amp.fidelity_vs_exact > 0.9999
    assert np.isclose(res_amp.expectation_values[0], res_raw.expectation_values[0], atol=1e-5)


def test_open_system_lindblad_steady_state_ramusat_savona() -> None:
    # Driven-dissipative 1-qubit optical Bloch model: H = 0.6 X, L = sqrt(gamma) |0><1|
    ham = tqg.PauliHamiltonian.from_pauli_strings({"X": 0.6})
    sigma_minus = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex) * 0.8
    res = tqg.run(
        {
            "algorithm": "preparing_eigenstates_and_thermal_states",
            "parameters": {
                "hamiltonian": ham,
                "state_type": "steady_state",
                "jump_operators": [sigma_minus],
                "observables": [{"Z": 1.0}],
            },
            "hyperparameters": {"method": "oft_gibbs_sampler", "oft_steps": 50, "oft_step_size": 0.5},
        }
    )
    assert res.fidelity_vs_exact > 0.9999
    # Exact analytical optical Bloch steady-state inversion: <Z>_ss = gamma^2 / (gamma^2 + 8 * Omega^2)
    gamma = 0.8**2
    omega = 0.6
    exact_bloch_z = (gamma**2) / (gamma**2 + 8.0 * (omega**2))
    assert np.isclose(res.expectation_values[0], exact_bloch_z, atol=1e-3)


def test_multi_sdk_engines_symbolic_binding_shots_and_zne() -> None:
    ham = tqg.transverse_field_ising(2, j_coupling=0.8, h_field=0.5)

    # 1. Native Cirq, PennyLane, and Qrisp engines on both Eigenstate and Thermal states
    for sdk in ("cirq", "pennylane", "qrisp"):
        r_eig = tqg.prepare_eigenstate(ham, method="qite", source_language=sdk, target_language=sdk)
        assert r_eig.fidelity_vs_exact > 0.995

        r_th = tqg.prepare_thermal_state(ham, beta=1.0, method="qite", source_language=sdk, target_language="cirq")
        assert r_th.fidelity_vs_exact > 0.995

    # 2. Symbolic Variational Free-Energy template -> OpenQASM 3.0 & fast parameter binding
    sym_sub = tqg.build_thermal_state_subroutine(
        ham,
        beta=1.0,
        method="variational_free_energy",
        source_language="cirq",
        symbolic_parameters=True,
        variational_layers=1,
    )
    assert sym_sub.ir.is_parameterized
    assert "phi_0" in sym_sub.free_parameters
    qasm3 = sym_sub.to_language("openqasm3")
    assert "input" in qasm3 and "phi_0" in qasm3
    bound = sym_sub.bind_parameters({p: 0.4 for p in sym_sub.free_parameters})
    assert not bound.ir.is_parameterized

    # 3. Shots mode marginalizing bath discard_qubits on both Qiskit & Cirq
    for target_sdk in ("qiskit", "cirq"):
        shot_res = tqg.prepare_thermal_state(
            tqg.PauliHamiltonian.from_pauli_strings({"ZI": -1.2, "IZ": -1.2}),
            beta=2.5,
            method="exact_state",
            target_language=target_sdk,
            mode="shots",
            shots=2048,
        )
        assert shot_res.counts is not None
        assert all(len(k) == 2 for k in shot_res.counts)  # 2 system qubits (bath qubits marginalized!)
        assert shot_res.probabilities["00"] > 0.85

    # 4. Noisy density-matrix execution + ZNE error mitigation
    exact_gs = tqg.prepare_eigenstate(ham, method="qite", observables=[ham])
    mit_gs = tqg.prepare_eigenstate(
        ham,
        method="qite",
        observables=[ham],
        mode="density_matrix",
        two_qubit_depolarizing=0.015,
        zne_enabled=True,
        zne_scale_factors=[1, 3, 5],
    )
    assert abs(mit_gs.expectation_values[0] - exact_gs.expectation_values[0]) < abs(
        mit_gs.unmitigated_expectation_values[0] - exact_gs.expectation_values[0]
    )


def test_dialect_lowering_dag_workflow_qre_cache_and_cli(tmp_path: Path) -> None:
    ham_prep = tqg.transverse_field_ising(2, j_coupling=1.0, h_field=0.4)
    ham_quench = tqg.transverse_field_ising(2, j_coupling=1.0, h_field=1.5)

    # 1. Multi-level dialect program: prepare ground state of H_prep, then quench with H_quench!
    prog = tqg.MultiLevelDialectProgram(
        num_qubits=2,
        ops=[
            tqg.EigenThermalDialectOp(hamiltonian=ham_prep, qubits=(0, 1), state_type="ground_state", method="qite"),
            tqg.HamEvolutionDialectOp(hamiltonian=ham_quench, evolution_time=0.5, qubits=(0, 1)),
        ],
    )
    quench_ir = prog.lower_to_logical_ir()
    assert quench_ir.num_qubits == 2 and len(quench_ir.instructions) > 4

    # 2. Declarative SubroutineDAG: prepare mixed Gibbs state, then evolve under quench Hamiltonian
    dag = SubroutineDAG.from_dict(
        {
            "name": "thermal_quench_dag",
            "registers": {"sys": 2},
            "stages": [
                {
                    "type": "thermal_state_preparation",
                    "targets": "sys",
                    "hamiltonian": {"ZZ": -1.0, "XI": -0.5, "IX": -0.5},
                    "beta": 1.2,
                    "method": "qite",
                },
                {
                    "type": "hamiltonian_simulation",
                    "targets": "sys",
                    "hamiltonian": {"ZZ": -1.0, "XI": -1.5, "IX": -1.5},
                    "evolution_time": 0.4,
                },
            ],
            "observables": [{"ZI": 1.0}],
        }
    )
    dag_res = dag.run()
    assert dag_res.density_matrix is not None and dag_res.density_matrix.shape == (4, 4)

    # 3. 400-qubit Fault-Tolerant Logical & Surface-Code Resource Estimation in milliseconds
    from tqg.domains.physics_and_opt import lattice_heisenberg_2d

    ham_400q = lattice_heisenberg_2d("square", 20, 20)
    assert ham_400q.num_qubits == 400
    re_rep = estimate_eigenstate_thermal_resources(
        ham_400q,
        state_type="ground_state",
        spectral_gap=0.25,
        method="qsvt_chebyshev",
        error_budget=1e-6,
    )
    assert re_rep.logical_data_qubits == 400
    assert re_rep.t_gates_total > 1000
    assert re_rep.surface_code_distance >= 7

    # Also via compilation_mode='resource_only'
    ro_sub = tqg.compile_subroutine(
        tqg.TQGConfig(
            algorithm="preparing_eigenstates_and_thermal_states",
            parameters={"hamiltonian": ham_400q, "state_type": "thermal", "beta": 2.0},
            compilation=tqg.CompilationConfig(compilation_mode="resource_only"),
        )
    )
    assert ro_sub.ir.num_data_qubits == 400

    # 4. Disk cache round-trip preserving discard_qubits + Pareto benchmark + CLI YAML launches
    GLOBAL_SUBROUTINE_CACHE.clear()
    cache_dir = tmp_path / "eigen_thermal_cache"
    cfg_c = tqg.TQGConfig(
        algorithm="preparing_eigenstates_and_thermal_states",
        parameters={"hamiltonian": ham_prep, "state_type": "thermal", "beta": 1.1},
        hyperparameters={"method": "qite"},
        compilation=tqg.CompilationConfig(use_cache=True, cache_dir=str(cache_dir)),
    )
    s1 = tqg.compile_subroutine(cfg_c)
    s2 = tqg.compile_subroutine(cfg_c)
    assert s2.ir.ancilla_contract.discard_qubits == (2, 3)
    assert s1.num_qubits == s2.num_qubits == 4

    pts = run_eigen_thermal_benchmark({"model": "h2", "representation": "2qubit"}, state_type="thermal", beta=1.2)
    assert len(pts) >= 4 and any(p.pareto_optimal for p in pts)

    assert cli_main(["info", "preparing_eigenstates_and_thermal_states"]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "h2_ground_state_qsvt.yaml")]) == 0
    assert cli_main(["launch", str(ROOT / "configs" / "tfim_thermal_gibbs_cirq.yaml")]) == 0
    assert cli_main(["bench", "--algorithm", "thermal_state_preparation", "--model", "h2", "--beta", "1.2"]) == 0
