# Manual: Using the Hamiltonian Simulation Subroutine in Cirq

The Quantum Garage (**TQG**) supports **both** a native Cirq synthesis engine (`source_language="cirq"`) and Qiskit-backed cross-language synthesis (`source_language="qiskit"`, `target_language="cirq"`) for advanced block-encoding methods (`lcu_taylor`, `qubitization_qsp`) through TQG's phase-exact bidirectional `QuantumIR` bridge. You can pass Cirq `PauliSum` objects (or TQG Hamiltonians), use symbolic evolution times (`evolution_time="t"`), embed compiled subroutines into arbitrary `cirq.Circuit` workflows as a native `cirq.Gate`, or execute directly on `cirq.Simulator` and `cirq.DensityMatrixSimulator` (with optional Zero-Noise Extrapolation).

---

## 1. Installation

From the repository root inside your virtual environment:

```bash
pip install -e ".[cirq]"
```

---

## 2. Quickstart: Export as a `cirq.Circuit`

Compile any Hamiltonian time-evolution $U(t) = e^{-i H t}$ and emit a phase-exact `cirq.Circuit` mapped onto your chosen `cirq.Qid` register:

```python
import cirq
import tqg

# 1. Define qubits and Hamiltonian (accepts Cirq PauliSum or TQG PauliHamiltonian)
qubits = cirq.LineQubit.range(3)
H_cirq = (
    -1.0 * cirq.Z(qubits[0]) * cirq.Z(qubits[1])
    - 1.0 * cirq.Z(qubits[1]) * cirq.Z(qubits[2])
    - 0.5 * (cirq.X(qubits[0]) + cirq.X(qubits[1]) + cirq.X(qubits[2]))
)

# 2. Configure and compile the subroutine
cfg = tqg.TQGConfig(
    name="tfim_3q",
    language=tqg.LanguageConfig(source_language="qiskit", target_language="cirq"),
    parameters={"hamiltonian": H_cirq, "evolution_time": 0.8},
    hyperparameters={
        "method": "suzuki_trotter",
        "suzuki_order": 2,
        "error_budget": 1e-4,
    },
)
subroutine = tqg.compile_subroutine(cfg)

# 3. Obtain a native cirq.Circuit on your qubits and simulate in Cirq
circuit = subroutine.to_cirq_circuit(qubits=qubits)
result = cirq.Simulator().simulate(circuit, qubit_order=qubits)
print("Final statevector:", result.final_state_vector.round(4))
```

---

## 3. Composable Subroutine Gate (`TQGSubroutineGate`)

To use Hamiltonian simulation as a **reusable subroutine** inside larger algorithms (such as Hadamard tests, Quantum Phase Estimation, Loschmidt echoes, or Operator Fourier Transform), convert it to a `cirq.Gate` via `.to_cirq_gate()`:

```python
import cirq
import tqg

ctrl = cirq.NamedQubit("ctrl")
sys_q = cirq.LineQubit.range(2)

sub = tqg.compile_subroutine({
    "name": "H2_evol",
    "parameters": {
        "hamiltonian": tqg.h2_molecular_hamiltonian("2qubit"),
        "evolution_time": 0.5,
    },
    "hyperparameters": {"method": "commuting_trotter", "suzuki_order": 2, "trotter_steps": 4},
})

# Wrap as a first-class cirq.Gate
U_gate = sub.to_cirq_gate()

# Compose controlled, powered, and inverse subroutines in a standard Cirq circuit
hadamard_test = cirq.Circuit(
    cirq.X(sys_q[0]),                             # Prepare initial system state |10>
    cirq.H(ctrl),                                 # Prepare control superposition
    U_gate.on(*sys_q).controlled_by(ctrl),        # Controlled e^{-iHt} (preserves global->relative phase!)
    (U_gate ** -1).on(*sys_q).controlled_by(ctrl, control_values=[0]),  # Optional inverse U^\dagger
    cirq.H(ctrl),
)
```

Supported Cirq gate protocols on `U_gate`:
- `U_gate.on(*qubits)` — Place on any wire topology (`LineQubit`, `GridQubit`, `NamedQubit`).
- `U_gate.on(*qubits).controlled_by(*ctrls)` — Multi-controlled evolution with exact eigenvalue global-to-relative phase preservation.
- `cirq.inverse(U_gate)` or `U_gate ** -1` — Exact adjoint $e^{+iHt}$.
- `U_gate ** k` — Integer power $U(t)^k$.
- `cirq.decompose(U_gate.on(*qubits))` — Expand into native Cirq elementary gates.

---

## 4. End-to-End Execution & Noisy Simulation via `tqg.run`

You can also let TQG orchestrate Cirq simulation, observable expectation values, and hardware noise emulation directly:

```python
import tqg

res = tqg.run({
    "language": {"source_language": "qiskit", "target_language": "cirq"},
    "parameters": {
        "hamiltonian": tqg.heisenberg_xyz(3, jx=1.0, jy=0.8, jz=1.2),
        "evolution_time": 0.6,
        "initial_state": "100",
        "observables": [{"ZII": 1.0}, {"IZZ": 1.0}],
    },
    "hyperparameters": {"method": "suzuki_trotter", "suzuki_order": 4, "trotter_steps": 3},
    "platform": {
        "provider": "cirq_simulator",
        "mode": "statevector",  # or "shots", "density_matrix", "unitary"
        "noise": {"enabled": False, "two_qubit_depolarizing": 0.005},
    },
})

print("Fidelity vs exact exp(-iHt):", res.fidelity_vs_exact)
print("Observable <Z_0>, <Z_1 Z_2>:", res.expectation_values)
```

---

## 5. Key Configuration & Tuning Knobs

| Layer | Option | Values & Behavior |
| :--- | :--- | :--- |
| **`language`** | `bridge_mode` | `"ir_direct"` (default, lossless gate AST + global phase), `"openqasm2"`, `"unitary"` (`cirq.MatrixGate`). |
| **`parameters`** | `hamiltonian` | `cirq.PauliSum`, `tqg.PauliHamiltonian`, `tqg.FermionicHamiltonian`, `tqg.TimeDependentHamiltonian`, `np.ndarray`, or dict. |
| **`parameters`** | `evolution_time` | Float $t$ (supports forward and backward time; set `inverse=True` for $U^\dagger$). |
| **`hyperparameters`** | `method` | `"lie_trotter"`, `"suzuki_trotter"`, `"commuting_trotter"`, `"qdrift"`, `"lcu_taylor"`, `"qubitization_qsp"`, `"interaction_picture"`, `"time_dependent"`, `"exact_matrix"`, `"auto"`. |
| **`hyperparameters`** | `suzuki_order` | `1` or any positive even integer (`2`, `4`, `6`, ...). |
| **`hyperparameters`** | `error_budget` | Target $\epsilon > 0$; auto-sizes Trotter steps, qDRIFT samples, Taylor order $K$, or Jacobi-Anger degree $d$. |
| **`platform`** | `mode` | `"statevector"`, `"density_matrix"`, `"shots"`, `"unitary"`. |

> **Block-Encoding Methods (`lcu_taylor`, `qubitization_qsp`) in Cirq:**
> These methods allocate auxiliary block qubits (`sub.ancilla_contract.ancilla_qubits`) after the system data wires (`0 .. n-1`). When running via `tqg.run(...)`, TQG automatically post-selects `ancilla == 0...0` and rescales by `sub.ancilla_contract.subnormalization`. When running `cirq.Simulator` manually, pass `qubits` of length `sub.num_qubits` and call `tqg.languages.cirq_plugin.post_select_statevector(...)` on the resulting statevector.

---

## 6. Registering a Native Cirq Engine (Future Extension)

When adding a native Cirq synthesis backend alongside `qiskit_impl.py`, register it without changing caller code:

```python
from tqg.algorithms.approximation_simulation.hamiltonian_simulation import HamiltonianSimulation

HamiltonianSimulation.register_engine("cirq", compile_cirq_hamiltonian_simulation)
```
