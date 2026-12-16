"""Comprehensive numerical verification of all 9 Qiskit Hamiltonian Simulation methods."""

from __future__ import annotations

import math
import numpy as np
import pytest

import tqg
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
    _build_hermitian_block_encoding_and_walk,
)
from tqg.bridges.cross_language import qiskit_to_ir, ir_to_unitary


def test_suzuki_order_hierarchy_and_commuting_exactness() -> None:
    # Commuting Hamiltonian must be 100% exact in a single step!
    h_comm = tqg.PauliHamiltonian.from_pauli_strings({"ZZI": 0.8, "IZZ": -0.6, "ZIZ": 0.4, "XXX": 0.5})
    res_comm = tqg.run(
        {
            "parameters": {"hamiltonian": h_comm, "evolution_time": 1.7, "initial_state": "011"},
            "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 1, "trotter_steps": 1},
        }
    )
    assert res_comm.fidelity_vs_exact > 1.0 - 1e-12

    # Non-commuting Heisenberg: 4th-order Suzuki must beat 2nd-order and 1st-order at equal step count
    h_nc = tqg.heisenberg_xyz(3, jx=0.9, jy=0.6, jz=1.2, hz=0.5)
    errs = {}
    for m, order in [("lie_trotter", 1), ("suzuki_trotter", 2), ("suzuki_trotter", 4)]:
        r = tqg.run(
            {
                "parameters": {"hamiltonian": h_nc, "evolution_time": 0.6, "initial_state": "101"},
                "hyperparameters": {"method": m, "suzuki_order": order, "trotter_steps": 4},
            }
        )
        errs[(m, order)] = r.l2_error_vs_exact
    assert errs[("suzuki_trotter", 4)] < errs[("suzuki_trotter", 2)] < errs[("lie_trotter", 1)]
    assert errs[("suzuki_trotter", 4)] < 1e-4


def test_lcu_taylor_and_qubitization_qsp_high_precision() -> None:
    ham = tqg.PauliHamiltonian.from_pauli_strings(
        {"II": 0.35, "ZI": -0.45, "XX": 0.6, "YY": -0.25, "ZZ": 0.5}
    )
    # 1. Verify Hermitian block-encoding U_H^2 = I and Szegedy walk <0|W^2|0> = T_2(H/alpha)
    u_h_qc, walk_qc, alpha, _, _ = _build_hermitian_block_encoding_and_walk(ham)
    u_h_mat = ir_to_unitary(qiskit_to_ir(u_h_qc), endianness="big")
    assert np.allclose(u_h_mat, u_h_mat.conj().T, atol=1e-11)
    assert np.allclose(u_h_mat @ u_h_mat, np.eye(u_h_mat.shape[0]), atol=1e-11)

    walk_mat = ir_to_unitary(qiskit_to_ir(walk_qc), endianness="big")
    # Data wires are 0..1, block ancillas are 2..m+1 -> top-left block when ancillas=0 is indices ::2^m?
    # Wait: in big-endian (q0, q1, anc0, anc1, ...), ancillas==0 corresponds to indices where lower m bits == 0!
    m_anc = walk_qc.num_qubits - ham.num_qubits
    stride = 1 << m_anc
    h_norm = ham.to_matrix("big") / alpha
    t2_exact = 2.0 * (h_norm @ h_norm) - np.eye(4)
    w2_proj = (walk_mat @ walk_mat)[0::stride, 0::stride]
    assert np.allclose(w2_proj, t2_exact, atol=1e-11)

    # 2. Verify full LCU Taylor and Qubitization + Jacobi-Anger QSP simulations
    for method in ("lcu_taylor", "qubitization_qsp", "exact_matrix", "interaction_picture"):
        res = tqg.run(
            {
                "parameters": {"hamiltonian": ham, "evolution_time": 0.8, "initial_state": "01"},
                "hyperparameters": {"method": method, "error_budget": 1e-8},
            }
        )
        assert res.fidelity_vs_exact > 1.0 - 1e-9, f"Method {method} fidelity={res.fidelity_vs_exact}"
        assert res.l2_error_vs_exact < 1e-4


def test_qdrift_channel_ensemble_and_time_dependent_hamiltonian() -> None:
    ham = tqg.transverse_field_ising(2, j_coupling=0.8, h_field=0.5)
    res_qdrift = tqg.run(
        {
            "parameters": {
                "hamiltonian": ham,
                "evolution_time": 0.5,
                "initial_state": "00",
                "observables": [{"ZI": 1.0}],
            },
            "hyperparameters": {
                "method": "qdrift",
                "qdrift_samples": 80,
                "qdrift_ensemble_size": 30,
                "random_seed": 11,
            },
        }
    )
    assert res_qdrift.fidelity_vs_exact > 0.99

    # Time-dependent driven Hamiltonian H(t) = cos(2t) Z_0 Z_1 + sin(t) (X_0 + X_1)
    h_zz = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": 1.0})
    h_x = tqg.PauliHamiltonian.from_pauli_strings({"XI": 0.6, "IX": 0.6})
    td_ham = tqg.TimeDependentHamiltonian(
        num_qubits=2,
        components=[(lambda t: math.cos(2.0 * t), h_zz), (lambda t: math.sin(t), h_x)],
    )
    res_td = tqg.run(
        {
            "parameters": {"hamiltonian": td_ham, "evolution_time": 0.9, "initial_state": "10"},
            "hyperparameters": {
                "method": "time_dependent",
                "trotter_steps": 16,
                "time_dependent_quadrature": "gauss_legendre_2",
            },
        }
    )
    assert res_td.fidelity_vs_exact > 1.0 - 1e-6


def test_execution_modes_shots_estimator_dryrun_and_noise() -> None:
    ham = tqg.h2_molecular_hamiltonian("2qubit")
    base_params = {
        "hamiltonian": ham,
        "evolution_time": 0.7,
        "initial_state": "01",
        "observables": [{"ZI": 1.0}, {"XX": 1.0}],
    }
    sv_res = tqg.run({"parameters": base_params, "platform": {"mode": "statevector"}})
    est_res = tqg.run({"parameters": base_params, "platform": {"mode": "estimator"}})
    assert np.allclose(sv_res.expectation_values, est_res.expectation_values, atol=1e-10)

    shot_res = tqg.run({"parameters": base_params, "platform": {"mode": "shots", "shots": 4000}})
    assert sum(shot_res.counts.values()) == 4000

    dry_res = tqg.run(
        {
            "parameters": base_params,
            "compilation": {"optimization_level": 2, "basis_gates": ["cx", "rz", "sx", "x"], "coupling_map": "linear"},
            "platform": {"mode": "hardware_dry_run"},
        }
    )
    assert dry_res.raw_backend_data["ready_for_qpu"] is True

    noisy_res = tqg.run(
        {
            "parameters": base_params,
            "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 2, "trotter_steps": 2},
            "platform": {
                "mode": "density_matrix",
                "noise": {"enabled": True, "one_qubit_depolarizing": 0.002, "two_qubit_depolarizing": 0.005},
            },
        }
    )
    assert 0.85 < noisy_res.fidelity_vs_exact < 1.0
