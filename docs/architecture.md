# Architecture: The Quantum Garage (TQG)

**The Quantum Garage (TQG)** is architected as a modular, language-agnostic **subroutine operating system** for quantum computing. Rather than coupling quantum algorithms to a single SDK, fixed qubit layout, or monolithic state-preparation-and-measurement script, TQG separates quantum software into seven orthogonal layers.

---

## 1. Core Architectural Layers

| Architectural Layer | TQG Components | Module | Purpose |
| :--- | :--- | :--- | :--- |
| **Composable Subroutines** | `QuantumSubroutine` & `CompiledSubroutine` | `tqg.core.subroutine` | Modular unitary/channel blocks that never assume ownership of the full circuit; support `.compose_into()`, `.controlled()`, `.inverse()`, and `.power()`. |
| **Language-Agnostic Quantum Types** | `PauliHamiltonian`, `FermionicHamiltonian`, `TimeDependentHamiltonian` | `tqg.core.operators` | SDK-neutral mathematical problem definitions with automatic lifting from Qiskit `SparsePauliOp`, Cirq `PauliSum`, NumPy matrices, or declarative dicts. |
| **Canonical Intermediate Representation** | `QuantumIRCircuit` + `AncillaContract` | `tqg.core.ir` | Lossless gate-level AST preserving exact floating-point angles, global phase (essential when subroutines are controlled), and block-encoding ancilla post-selection contracts. |
| **Declarative Configuration System** | `TQGConfig` (`.yaml` / `.json`) | `tqg.config` | Five orthogonal configuration planes: `LanguageConfig`, `parameters`, `hyperparameters`, `CompilationConfig`, and `PlatformConfig` (+ `NoiseConfig`). |
| **SDK Language Plugins** | `LanguagePlugin` & `LanguageRegistry` | `tqg.languages` | Uniform SDK adapter interface (`qiskit`, `cirq`, plus plugin hooks for `pennylane`, `qrisp`, etc.). |
| **Cross-Language Bridge** | `convert_subroutine` & `TQGSubroutineGate` | `tqg.bridges` | Zero-friction consumption of a subroutine written in one SDK (e.g., Qiskit) as a first-class circuit or `Gate` in another SDK (e.g., Cirq). |
| **Algorithm Catalog & CLI** | `ZooRegistry` (all 85 Zoo algorithms) & `tqg` CLI | `tqg.zoo`, `tqg.cli` | Discovery, inspection, declarative execution (`tqg launch`), and OpenQASM 2/3 export (`tqg export`). |

---

## 2. Why Subroutines Must Preserve Global Phase & Ancilla Contracts

Standalone quantum demos typically initialize $|0\rangle^{\otimes n}$, evolve, and measure in the Z basis—discarding global phase and hardcoding qubit indices `0..n-1`. That design breaks immediately when an algorithm is used **as a subroutine**:

1. **Global-to-Relative Phase Kickback**: In Quantum Phase Estimation (QPE), Hadamard tests, Loschmidt echoes, and Quantum Thermal State Preparation's **Operator Fourier Transform** (`short.classiq.io/thermal_state_preparation`), an identity term $c_0 I$ in $H$ imparts $e^{-i c_0 t}$ on the target register. Under `subroutine.controlled(num_ctrl_qubits=1)`, this global phase becomes a physical relative phase on the control wire. `QuantumIRCircuit.global_phase` and `ir_to_cirq_ops` preserve this phase to machine precision across languages.
2. **Block-Encoding Ancilla Contracts**: Modern optimal simulation algorithms—such as **LCU Truncated Taylor** and **Qubitization + Jacobi-Anger QSP/GQSP** (`short.classiq.io/simulation`, PennyLane Codebook)—embed non-unitary polynomials inside a larger unitary $U_{(s, m, \epsilon)}$ using $m$ auxiliary block qubits. `AncillaContract` explicitly tracks `ancilla_qubits`, `post_select_state`, and `subnormalization` $s$, allowing both Qiskit and Cirq executors (or parent Oblivious Amplitude Amplification wrappers) to project or amplify the target block cleanly.

---

## 3. Directory Layout & Scaling to All 85 Quantum Algorithm Zoo Entries

`src/tqg/algorithms/` is partitioned into the exact four categories of Stephen Jordan's [Quantum Algorithm Zoo](https://quantumalgorithmzoo.org):

1. `algebraic_number_theoretic/` (15 cataloged algorithms: Factoring, Discrete-log, Pell's Equation, ...)
2. `oracular/` (40 cataloged algorithms: Searching, Abelian/Non-Abelian HSP, Welded Tree, ...)
3. `approximation_simulation/` (12 cataloged algorithms: **Simulating Quantum Hamiltonian Dynamics**, **Preparing Eigenstates and Thermal States**, **Quantum Chaos and Dynamical Correlations**, **Knot Invariants**, **Three-manifold Invariants**, **Partition Functions**, ...)
4. `optimization_numerics_ml/` (18 cataloged algorithms: Linear Systems, QAOA, Semidefinite Programming, Differential Equations, ...)

Adding a new algorithm or adding a native Cirq/PennyLane/Qrisp engine for an existing algorithm requires zero changes to `TQGConfig`, `ExecutionEngine`, or existing subroutines:
- **New language engine for an existing algorithm**: Add `<lang>_impl.py` inside the algorithm package and call `SubroutineClass.register_engine("<lang>", compile_fn)`.
- **New Zoo algorithm**: Subclass `QuantumSubroutine` and call `ZooRegistry.register_subroutine(slug, SubroutineClass)`.
