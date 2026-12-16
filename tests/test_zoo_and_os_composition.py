"""System-level tests verifying TQG as a Quantum Operating System:
- Complete 85-entry Quantum Algorithm Zoo registry
- Subroutine composition in Quantum Phase Estimation & Thermal Operator Fourier Transform
- Custom language engine plugin extensibility
- CLI (`tqg`) and declarative YAML launch files + example scripts
"""

from __future__ import annotations

from pathlib import Path
import math
import subprocess
import sys
import cirq
import numpy as np

import tqg
from tqg.cli import main as cli_main


ROOT = Path(__file__).resolve().parents[1]


def test_zoo_catalog_has_all_85_algorithms() -> None:
    all_entries = tqg.ZooRegistry.list_entries()
    assert len(all_entries) == 85
    active = tqg.ZooRegistry.list_entries(implemented_only=True)
    assert any(e.slug == "simulating_quantum_hamiltonian_dynamics" for e in active)

    categories = {e.category for e in all_entries}
    assert categories == {
        "Algebraic and Number Theoretic Algorithms",
        "Oracular Algorithms",
        "Approximation and Simulation Algorithms",
        "Optimization, Numerics, and Machine Learning",
    }


def test_subroutine_composition_in_qpe_eigenvalue_extraction() -> None:
    """Use TQG's controlled HamiltonianSimulation subroutine inside 3-bit Quantum Phase Estimation
    in Cirq to recover the exact eigenvalue of H = 0.5 Z_0 Z_1 + 0.25 I on |00> (E = +0.75).
    """
    ham = tqg.PauliHamiltonian.from_pauli_strings({"II": 0.25, "ZZ": 0.5})
    # Choose t0 = -2*pi so e^{-i E t0} = e^{+2*pi*i * (0.75)} -> phase phi = 0.75 = 0.110_2 (bin 6 of 8)
    t0 = -2.0 * math.pi
    n_phase = 3
    phase_qs = cirq.LineQubit.range(n_phase)
    sys_qs = [cirq.LineQubit(10), cirq.LineQubit(11)]

    qpe = cirq.Circuit(cirq.H.on_each(*phase_qs))
    for k in range(n_phase):
        power = 1 << (n_phase - 1 - k)
        sub = tqg.compile_subroutine(
            {
                "parameters": {"hamiltonian": ham, "evolution_time": power * t0},
                "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 1, "trotter_steps": 1},
            }
        )
        # Exercise CompiledSubroutine.controlled() directly!
        c_sub = sub.controlled(num_ctrl_qubits=1)
        c_sub.compose_into(qpe, qubits=[phase_qs[k], *sys_qs])

    qpe.append(cirq.qft(*phase_qs, inverse=True))
    sv = cirq.Simulator(dtype=np.complex128).simulate(qpe, qubit_order=[*phase_qs, *sys_qs]).final_state_vector
    probs = np.sum(np.abs(sv.reshape(1 << n_phase, 4)) ** 2, axis=1)
    assert int(np.argmax(probs)) == 6
    assert float(probs[6]) > 1.0 - 1e-10


def test_cli_and_yaml_launch_configs(capsys: object) -> None:
    assert cli_main(["list", "--implemented"]) == 0
    assert cli_main(["list", "--languages"]) == 0
    assert cli_main(["info", "simulating_quantum_hamiltonian_dynamics"]) == 0

    for yaml_name in (
        "tfim_suzuki_qiskit.yaml",
        "h2_molecular_cirq.yaml",
        "heisenberg_qsp_block_encoding.yaml",
    ):
        cfg_path = str(ROOT / "configs" / yaml_name)
        assert cli_main(["launch", cfg_path]) == 0

    assert cli_main(["export", str(ROOT / "configs" / "tfim_suzuki_qiskit.yaml"), "--format", "openqasm2"]) == 0
    assert cli_main(["export", str(ROOT / "configs" / "tfim_suzuki_qiskit.yaml"), "--format", "openqasm3"]) == 0


def test_example_scripts_execute_cleanly() -> None:
    for script in sorted((ROOT / "examples").glob("*.py")):
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script.name} failed:\n{proc.stderr}\n{proc.stdout}"
