"""Verification and validation tests for Evolution Items 16 through 18."""

from __future__ import annotations

import math
import numpy as np

from tqg.domains import (
    bose_hubbard_1d,
    fermi_hubbard_2d,
    fermionic_from_fcidump,
    lattice_heisenberg_2d,
    qubo_to_ising_hamiltonian,
    taper_z2_symmetries,
)
from tqg.workflows import SubroutineDAG

# Standard STO-3G H2 at R = 0.735 Angstrom spatial integrals in FCIDUMP format (Szabo & Ostlund / PySCF)
H2_STO3G_FCIDUMP = """&FCI NORB=2,NELEC=2,MS2=0,
  ORBSYM=1,1,
  ISYM=1,
 &END
   0.6757101548  1  1  1  1
   0.1809311998  2  1  2  1
   0.6645817302  2  2  1  1
   0.6985737227  2  2  2  2
  -1.2563390730  1  1  0  0
  -0.4718960073  2  2  0  0
   0.7199689944  0  0  0  0
"""


def test_item_16_fcidump_parity_bravyi_kitaev_isospectrality_and_z2_tapering() -> None:
    ferm_h2 = fermionic_from_fcidump(H2_STO3G_FCIDUMP, label="H2_FCIDUMP")
    assert ferm_h2.num_modes == 4

    h_jw = ferm_h2.to_pauli_hamiltonian("jordan_wigner")
    h_par = ferm_h2.to_pauli_hamiltonian("parity")
    h_bk = ferm_h2.to_pauli_hamiltonian("bravyi_kitaev")

    eigs_jw = np.linalg.eigvalsh(h_jw.to_matrix("big"))
    eigs_par = np.linalg.eigvalsh(h_par.to_matrix("big"))
    eigs_bk = np.linalg.eigvalsh(h_bk.to_matrix("big"))

    # Jordan-Wigner, Parity, and Bravyi-Kitaev must have 100% identical eigenspectra!
    assert np.allclose(eigs_jw, eigs_par, atol=1e-12)
    assert np.allclose(eigs_jw, eigs_bk, atol=1e-12)
    assert abs(float(eigs_jw[0]) - (-1.137306)) < 1e-3

    # Automatic Z2 symmetry tapering on Parity-mapped H2 reduces 4 qubits -> 2 qubits (or <=3)
    # while preserving the exact FCI ground-state energy!
    tapered_h, sector = taper_z2_symmetries(h_par)
    assert tapered_h.num_qubits < h_par.num_qubits
    assert len(sector) >= 1
    e0_tapered = float(np.min(np.linalg.eigvalsh(tapered_h.to_matrix("big"))))
    assert abs(e0_tapered - float(eigs_par[0])) < 1e-12


def test_item_17_2d_lattices_bosonic_encodings_and_qubo_importer() -> None:
    # 1. 2D Square, Honeycomb, and Kagome Heisenberg & 2D Fermi-Hubbard
    h_sq = lattice_heisenberg_2d("square", 2, 3)
    h_hc = lattice_heisenberg_2d("honeycomb", 2, 2)
    h_kg = lattice_heisenberg_2d("kagome", 2, 1)
    assert h_sq.num_qubits == 6
    assert h_hc.num_qubits == 8
    assert h_kg.num_qubits == 6

    hub_2d = fermi_hubbard_2d(2, 2, t_hop=1.0, u_onsite=3.0, mapping="bravyi_kitaev")
    assert hub_2d.num_qubits == 8

    # 2. Bose-Hubbard Binary vs Gray-code Fock encodings must be exactly isospectral!
    bh_bin = bose_hubbard_1d(num_sites=2, qubits_per_site=2, t_hop=0.8, u_onsite=2.5, encoding="binary")
    bh_gray = bose_hubbard_1d(num_sites=2, qubits_per_site=2, t_hop=0.8, u_onsite=2.5, encoding="gray")
    assert np.allclose(
        np.linalg.eigvalsh(bh_bin.to_matrix("big")),
        np.linalg.eigvalsh(bh_gray.to_matrix("big")),
        atol=1e-12,
    )

    # 3. Exact QUBO -> Ising equivalence across all 2^n binary assignments
    Q = np.array([[-2.0, 1.5, -0.8], [0.5, -1.2, 2.2], [-0.4, 0.0, 0.9]], dtype=float)
    c0 = 0.75
    h_ising = qubo_to_ising_hamiltonian(Q, constant=c0)
    diag = np.real(np.diag(h_ising.to_matrix("big")))
    for idx in range(8):
        x = np.array([(idx >> (2 - b)) & 1 for b in range(3)], dtype=float)
        qubo_val = float(x @ Q @ x + c0)
        assert abs(diag[idx] - qubo_val) < 1e-12


def test_item_18_declarative_multi_subroutine_dag_qpe_workflow() -> None:
    """Build a complete 3-bit Quantum Phase Estimation pipeline purely as a declarative YAML
    SubroutineDAG (Hadamard -> 3 controlled powered HamiltonianSimulation stages -> InverseQFT)
    and verify exact eigenvalue phase readout!
    """
    t0 = -2.0 * math.pi
    yaml_spec = f"""
name: declarative_qpe_3bit
registers:
  phase: 3
  system: 2
stages:
  - type: hadamard
    targets: phase
  - type: hamiltonian_simulation
    controls: "phase[0]"
    targets: system
    hamiltonian:
      II: 0.25
      ZZ: 0.50
    evolution_time: {4 * t0}
    method: commuting_trotter
    suzuki_order: 1
    trotter_steps: 1
  - type: hamiltonian_simulation
    controls: "phase[1]"
    targets: system
    hamiltonian:
      II: 0.25
      ZZ: 0.50
    evolution_time: {2 * t0}
    method: commuting_trotter
    suzuki_order: 1
    trotter_steps: 1
  - type: hamiltonian_simulation
    controls: "phase[2]"
    targets: system
    hamiltonian:
      II: 0.25
      ZZ: 0.50
    evolution_time: {1 * t0}
    method: commuting_trotter
    suzuki_order: 1
    trotter_steps: 1
  - type: iqft
    targets: phase
platform:
  mode: statevector
"""
    dag = SubroutineDAG.from_yaml(yaml_spec)
    res = dag.run()
    assert res.statevector is not None
    # Eigenvalue on |00> is 0.25 + 0.50 = 0.75 = 6 / 8 => phase register collapses to |110> (bin 6)!
    probs_phase = np.sum(np.abs(res.statevector.reshape(8, 4)) ** 2, axis=1)
    assert int(np.argmax(probs_phase)) == 6
    assert probs_phase[6] > 1.0 - 1e-10
