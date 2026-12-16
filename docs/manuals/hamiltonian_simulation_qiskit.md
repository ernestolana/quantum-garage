# Manual: Tuning Hamiltonian Simulation in Qiskit

This reference covers native Qiskit subroutine configuration, compilation, hardware transpilation, and composition in **The Quantum Garage (TQG)**.

---

## 1. Compiling & Composing in Qiskit

```python
from qiskit import QuantumCircuit
import tqg

H = tqg.transverse_field_ising(num_qubits=4, j_coupling=1.0, h_field=0.7)

sub = tqg.compile_subroutine({
    "name": "tfim_4q_suzuki4",
    "language": {"source_language": "qiskit", "target_language": "qiskit"},
    "parameters": {"hamiltonian": H, "evolution_time": 1.0},
    "hyperparameters": {
        "method": "commuting_trotter",
        "suzuki_order": 4,
        "error_budget": 1e-4,
        "cx_structure": "fountain",
    },
    "compilation": {
        "optimization_level": 2,
        "coupling_map": "linear",
    },
})

# Use as a Qiskit QuantumCircuit or embed on a subset of qubits in a larger parent circuit
parent = QuantumCircuit(6)
sub.compose_into(parent, qubits=[1, 2, 3, 4], as_gate=True)
print(sub.resource_summary())
```

---

## 2. Synthesis Methods Summary

- **`lie_trotter` / `suzuki_trotter`**: Deterministic product formulas via `PauliEvolutionGate` with automatic commutator error-bound step sizing ($\alpha_{\text{comm}}$).
- **`commuting_trotter`**: Greedy graph-coloring clique partition of mutually commuting Pauli strings followed by $2k$-order recursive Suzuki splitting.
- **`qdrift`**: Stochastic Pauli sampling proportional to $|c_j|/\lambda$; set `qdrift_ensemble_size > 1` for multi-trajectory quantum channel averaging.
- **`lcu_taylor`**: Algebraic Pauli-group expansion of $\sum_{k=0}^K (-iHt)^k/k!$ realized via `PREP`–`SELECT`–`PREP†` ancilla block-encoding.
- **`qubitization_qsp`**: Hermitian involution block-encoding $U_H$, Szegedy walk $W = (\Pi_0 \otimes I)U_H$, and binary-exponentiated Jacobi-Anger Bessel synthesis.
- **`interaction_picture`**: Rotating-frame Strang splitting $H = H_0 + V$ for stiff Hamiltonians ($\|H_0\| \gg \|V\|$).
- **`time_dependent`**: Ordered time-slicing (`midpoint`, `left_riemann`, or 4th-order `gauss_legendre_2`) for `TimeDependentHamiltonian`.
- **`exact_matrix`**: Exact Padé matrix exponential compiled into a `UnitaryGate`.

---

## 3. Execution Modes & Real Hardware

Configure `platform.mode` in `TQGConfig`:
- `"statevector"` / `"density_matrix"` / `"shots"` / `"estimator"` / `"unitary"`: Local exact, shot-sampled, or Kraus-noisy simulation.
- `"hardware_dry_run"`: Transpile to target topology & basis gates (`basis_gates=["ecr", "rz", "sx", "x"]`, `coupling_map="ring"`) and inspect ISA depth/gate counts offline.
- `"ibm_runtime"`: Execute on real IBM Quantum QPUs via `qiskit-ibm-runtime` using the token stored in `os.environ[platform.credentials_env_var]`.
