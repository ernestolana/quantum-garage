"""Verification and validation tests for Evolution Items 11 through 15."""

from __future__ import annotations

from pathlib import Path
import numpy as np

import tqg
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.execution.hardware_jobs import HardwareJobHandle, submit_async
from tqg.hardware import (
    apply_hardware_snapshot,
    compile_hamiltonian_trapped_ion,
    compile_ir_neutral_atom,
    list_hardware_snapshots,
)
from tqg.mitigation import (
    insert_dynamical_decoupling,
    mitigate_pec_depolarizing,
    mitigate_readout_counts,
    pauli_twirl_ir,
)


def test_item_11_async_hardware_job_manager_and_disk_persistence(tmp_path: Path) -> None:
    cfg = tqg.TQGConfig(
        name="async_test",
        parameters={
            "hamiltonian": tqg.h2_molecular_hamiltonian("2qubit"),
            "evolution_time": 0.6,
            "initial_state": "01",
            "observables": [{"ZI": 1.0}],
        },
        hyperparameters={"method": "commuting_trotter", "suzuki_order": 2},
    )
    handle = submit_async(cfg)
    summary = handle.wait(timeout=15.0)
    assert handle.status() == "COMPLETED"
    assert summary["fidelity_vs_exact"] > 0.9999

    ckpt = tmp_path / "job_ckpt.json"
    handle.save(ckpt)
    restored = HardwareJobHandle.load(ckpt)
    assert restored.job_id == handle.job_id
    assert restored.wait()["expectation_values"] == summary["expectation_values"]


def test_item_12_calibrated_hardware_snapshots_ci_emulation() -> None:
    snaps = list_hardware_snapshots()
    assert {"ibm_eagle_patch", "ibm_heron_tunable", "google_sycamore_grid", "quantinuum_h1_ion"} <= set(snaps)

    base_cfg = {
        "parameters": {
            "hamiltonian": tqg.transverse_field_ising(3, j_coupling=0.8, h_field=0.4),
            "evolution_time": 0.4,
            "initial_state": "101",
            "observables": [{"ZII": 1.0}],
        },
        "hyperparameters": {"method": "commuting_trotter", "trotter_steps": 2},
    }
    ion_cfg = apply_hardware_snapshot(base_cfg, "quantinuum_h1_ion")
    eagle_cfg = apply_hardware_snapshot(base_cfg, "ibm_eagle_patch")
    res_ion = tqg.run(ion_cfg)
    res_eagle = tqg.run(eagle_cfg)
    # Higher-fidelity trapped-ion snapshot should achieve higher noisy fidelity than Eagle superconducting patch
    assert res_ion.fidelity_vs_exact > res_eagle.fidelity_vs_exact > 0.85


def test_item_13_local_zne_twirling_dd_pec_and_readout_mitigation() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 1.0, "XI": 0.5, "IY": 0.4})
    sub = tqg.build_hamiltonian_subroutine(ham, time=0.5, trotter_steps=2)
    u_exact_ir = sub.to_unitary("big")

    # 1. Exact unitary invariance of Pauli Twirling and Dynamical Decoupling (CPMG & XY4)!
    twirled = pauli_twirl_ir(sub.ir, seed=99)
    dd_xy4 = insert_dynamical_decoupling( QuantumIRCircuit(3, sub.ir.instructions), sequence="XY4")
    dd_cpmg = insert_dynamical_decoupling(QuantumIRCircuit(3, sub.ir.instructions), sequence="CPMG")
    assert np.allclose(tqg.bridges.ir_to_unitary(twirled, "big"), u_exact_ir, atol=1e-11)
    assert np.allclose(
        tqg.bridges.ir_to_unitary(dd_xy4, "big"),
        tqg.bridges.ir_to_unitary(dd_cpmg, "big"),
        atol=1e-11,
    )

    # 2. Local probabilistic ZNE with non-integer scale factors + exponential extrapolation
    ref = tqg.simulate_hamiltonian(ham, time=0.5, trotter_steps=2, initial_state="10", observables=[{"ZI": 1.0}])
    exact_ev = ref.expectation_values[0]

    zne_cfg = tqg.TQGConfig(
        parameters={"hamiltonian": ham, "evolution_time": 0.5, "initial_state": "10", "observables": [{"ZI": 1.0}]},
        hyperparameters={"method": "commuting_trotter", "trotter_steps": 2},
        platform=tqg.PlatformConfig(
            mode="density_matrix",
            noise=tqg.NoiseConfig(enabled=True, two_qubit_depolarizing=0.015),
            mitigation=tqg.MitigationConfig(
                zne_enabled=True,
                folding_mode="local",
                scale_factors=[1.0, 2.0, 3.0],
                extrapolation="exponential",
                pauli_twirling=True,
            ),
        ),
    )
    zne_res = tqg.run(zne_cfg)
    assert abs(zne_res.expectation_values[0] - exact_ev) < abs(zne_res.unmitigated_expectation_values[0] - exact_ev)

    # 3. Probabilistic Error Cancellation (PEC) recovers noisy expectation value
    pec_val, gamma_tot = mitigate_pec_depolarizing(
        sub.ir, {"ZI": 1.0}, two_qubit_depolarizing=0.02, initial_state="10", num_samples=250, seed=7
    )
    assert gamma_tot > 1.0
    assert abs(pec_val - exact_ev) < 0.05

    # 4. Readout confusion-matrix inversion recovers exact bitstring distribution from blurred probabilities
    p_ro = 0.08
    # Ideal |10> on 2 qubits blurred by symmetric 8% bit-flip error:
    # P(10)=(1-p)^2, P(11)=p(1-p), P(00)=p(1-p), P(01)=p^2
    N_shots = 100_000
    noisy_counts = {
        "10": round(N_shots * ((1 - p_ro) ** 2)),
        "11": round(N_shots * p_ro * (1 - p_ro)),
        "00": round(N_shots * p_ro * (1 - p_ro)),
        "01": round(N_shots * (p_ro**2)),
    }
    mit_probs = mitigate_readout_counts(noisy_counts, readout_error=p_ro)
    assert abs(mit_probs["10"] - 1.0) < 1e-4


def test_item_14_trapped_ion_rxx_and_neutral_atom_ccz_compilers() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings({"ZZI": 0.7, "IYY": -0.5, "XYZ": 0.3, "XII": 0.4})
    ion_prog = compile_hamiltonian_trapped_ion(ham, evolution_time=0.6, trotter_steps=6, suzuki_order=2)
    assert ion_prog.native_gate_counts().get("rxx", 0) > 0

    u_ion = tqg.bridges.ir_to_unitary(ion_prog.to_ir(), "big")
    u_exact = ham.exact_unitary(0.6, "big")
    assert np.linalg.norm(u_ion - u_exact, ord=2) < 5e-3

    # Neutral-atom compiler maps CCX -> native CCZ + tracks long-range atom-shuttling moves
    raw_ir = QuantumIRCircuit(
        num_qubits=4,
        instructions=[QuantumInstruction("ccx", (0, 1, 3)), QuantumInstruction("cx", (0, 3))],
    )
    atom_prog = compile_ir_neutral_atom(raw_ir, interaction_radius=1)
    assert atom_prog.native_gate_counts()["ccz"] == 1
    assert atom_prog.native_gate_counts()["cz"] == 1
    assert atom_prog.shuttling_moves == 4
    assert np.allclose(
        tqg.bridges.ir_to_unitary(raw_ir, "big"),
        tqg.bridges.ir_to_unitary(atom_prog.to_ir(), "big"),
        atol=1e-12,
    )


def test_item_15_high_performance_mps_stabilizer_and_pauli_propagation_simulators() -> None:
    # 1. Cross-validate MPS and Pauli Propagation against exact Statevector on 5 qubits
    ham_5q = tqg.transverse_field_ising(5, j_coupling=0.8, h_field=0.5)
    obs = [{"ZIIII": 1.0}, {"ZZIII": 1.0}]
    base_sub = tqg.build_hamiltonian_subroutine(ham_5q, time=0.4, trotter_steps=3)

    sv_res = tqg.ExecutionEngine().execute(
        base_sub, tqg.TQGConfig(parameters={"initial_state": "10101", "observables": obs})
    )
    mps_res = tqg.ExecutionEngine().execute(
        base_sub,
        tqg.TQGConfig(
            parameters={"initial_state": "10101", "observables": obs},
            platform=tqg.PlatformConfig(provider="mps_simulator"),
        ),
    )
    pp_res = tqg.ExecutionEngine().execute(
        base_sub,
        tqg.TQGConfig(
            parameters={"initial_state": "10101", "observables": obs},
            platform=tqg.PlatformConfig(provider="pauli_propagation"),
        ),
    )
    assert np.allclose(mps_res.expectation_values, sv_res.expectation_values, atol=1e-9)
    assert np.allclose(pp_res.expectation_values, sv_res.expectation_values, atol=1e-7)

    # 2. Scale MPS Simulator to a **32-qubit** 1D TFIM Trotter circuit (impossible for dense 2^32 statevector!)
    ham_32q = tqg.transverse_field_ising(32, j_coupling=0.7, h_field=0.4)
    sub_32q = tqg.build_hamiltonian_subroutine(ham_32q, time=0.25, trotter_steps=2, optimization_level=0)
    obs_32q = [{"Z" + "I" * 31: 1.0}]
    mps_32 = tqg.ExecutionEngine().execute(
        sub_32q,
        tqg.TQGConfig(
            parameters={"initial_state": "0" * 32, "observables": obs_32q},
            platform=tqg.PlatformConfig(provider="mps_simulator", extra_options={"max_bond_dim": 16}),
        ),
    )
    assert 0.8 < mps_32.expectation_values[0] <= 1.0

    # 3. Scale Aaronson-Gottesman Stabilizer Simulator to a **100-qubit** GHZ Clifford circuit!
    ghz_insts = [QuantumInstruction("h", (0,))] + [QuantumInstruction("cx", (i, i + 1)) for i in range(99)]
    ghz_sub = CompiledSubroutine("ghz_100q", "ghz", "qiskit", QuantumIRCircuit(100, ghz_insts))
    obs_ghz = [
        tqg.PauliHamiltonian.from_sparse_terms(100, [("Z", [0], 1.0)]),
        tqg.PauliHamiltonian.from_sparse_terms(100, [("ZZ", [0, 99], 1.0)]),
    ]
    stab_res = tqg.ExecutionEngine().execute(
        ghz_sub,
        tqg.TQGConfig(
            parameters={"observables": obs_ghz},
            platform=tqg.PlatformConfig(provider="stabilizer_simulator"),
        ),
    )
    # On 100-qubit GHZ (|0...0> + |1...1>)/sqrt(2): <Z_0> == 0.0 and <Z_0 Z_99> == +1.0!
    assert abs(stab_res.expectation_values[0] - 0.0) < 1e-12
    assert abs(stab_res.expectation_values[1] - 1.0) < 1e-12
