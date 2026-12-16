"""Unit tests for TQG operators, Fermionic Jordan-Wigner mappings, H2 benchmarks, and TQGConfig."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import tqg


def test_pauli_commutators_and_cliques() -> None:
    ham = tqg.heisenberg_xyz(3, jx=0.9, jy=0.7, jz=1.3, hz=0.4)
    cliques = ham.commuting_groups()
    assert len(cliques) >= 2

    reconstructed = np.zeros((8, 8), dtype=complex)
    for grp in cliques:
        for i, t1 in enumerate(grp.terms):
            for t2 in grp.terms[i + 1 :]:
                assert t1.commutes_with(t2)
                assert t1.commutator(t2) is None
        reconstructed += grp.to_matrix("big")

    assert np.allclose(reconstructed, ham.to_matrix("big"), atol=1e-12)
    assert ham.commutator_bound_alpha() > 0.0


def test_matrix_pauli_roundtrip_and_sdk_lifting() -> None:
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    herm = 0.5 * (raw + raw.conj().T)

    pham = tqg.PauliHamiltonian.from_matrix(herm, endianness="big")
    assert np.allclose(pham.to_matrix("big"), herm, atol=1e-11)

    # Roundtrip via Qiskit SparsePauliOp and Cirq PauliSum
    from_qiskit = tqg.PauliHamiltonian.from_any(pham.to_qiskit())
    from_cirq = tqg.PauliHamiltonian.from_any(pham.to_cirq())
    assert np.allclose(from_qiskit.to_matrix("big"), herm, atol=1e-11)
    assert np.allclose(from_cirq.to_matrix("big"), herm, atol=1e-11)


def test_h2_molecular_ground_state_and_fermionic_jw() -> None:
    h2_2q = tqg.h2_molecular_hamiltonian("2qubit")
    h2_4q = tqg.h2_molecular_hamiltonian("4qubit_jw")
    e0_2q = float(np.min(np.linalg.eigvalsh(h2_2q.to_matrix("big"))))
    e0_4q = float(np.min(np.linalg.eigvalsh(h2_4q.to_matrix("big"))))
    # Equilibrium STO-3G H2 FCI ground-state energy is ~ -1.13727 Ha
    assert abs(e0_2q - (-1.13727)) < 2e-3
    assert abs(e0_4q - (-1.13727)) < 2e-3

    # Fermionic Hamiltonian Hermiticity & number conservation check
    ferm = tqg.FermionicHamiltonian(
        num_modes=3,
        one_body={(0, 1): -1.0, (1, 0): -1.0, (1, 2): -0.5, (2, 1): -0.5},
        two_body={(0, 1, 1, 0): 0.8, (1, 0, 0, 1): 0.8},
        constant=0.25,
    )
    jw_ham = ferm.to_pauli_hamiltonian()
    mat = jw_ham.to_matrix("big")
    assert np.allclose(mat, mat.conj().T, atol=1e-12)


def test_config_serialization_and_validation(tmp_path: Path) -> None:
    cfg = tqg.TQGConfig(
        name="cfg_test",
        language=tqg.LanguageConfig(source_language="qiskit", target_language="cirq"),
        parameters={"hamiltonian": {"ZZ": 1.0, "XI": 0.5}, "evolution_time": 0.6},
        hyperparameters={"method": "suzuki_trotter", "suzuki_order": 4},
        compilation=tqg.CompilationConfig(optimization_level=2),
        platform=tqg.PlatformConfig(shots=1024),
    )
    yaml_file = tmp_path / "test_launch.yaml"
    json_file = tmp_path / "test_launch.json"
    cfg.to_yaml(yaml_file)
    cfg.to_json(json_file)

    loaded_y = tqg.TQGConfig.from_yaml(yaml_file)
    loaded_j = tqg.TQGConfig.from_json(json_file)
    assert loaded_y.language.target_language == "cirq"
    assert loaded_j.hyperparameters["suzuki_order"] == 4

    with pytest.raises(ValueError):
        tqg.TQGConfig(compilation=tqg.CompilationConfig(optimization_level=9)).validate()
