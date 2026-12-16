# The Quantum Garage (TQG) — A Practical Tutorial

*For engineers, programmers, computer scientists, and physicists. No prior quantum-programming-framework experience needed.*

TQG (v0.32) is a toolbox where **quantum algorithms are reusable subroutines**. You describe a problem, TQG synthesizes a quantum circuit, and you can export it to Qiskit, Cirq, OpenQASM, or run it on a simulator. It can be used as a **Python library**, from the **`tqg` command line**, or through an **MCP server** (so AI assistants can call it as tools).

---

## 1. Mental Model (60 seconds)

```text
 Problem spec ──► Algorithm (synthesis method + hyperparameters) ──► Quantum IR (language-neutral circuit)
 (Hamiltonian,         "which recipe, how accurate?"                          │
  graph, number…)                                              ┌──────────────┼───────────────┐
                                                           Qiskit / Cirq   OpenQASM / QIR   Simulators / hardware
```

- **Subroutine**: a compiled, composable circuit block (`CompiledSubroutine`). It can be inverted, controlled, powered, amplified, and embedded in bigger circuits.
- **IR (intermediate representation)**: one neutral circuit format, so any algorithm works with any quantum language.
- **Three verbs** repeated across all algorithms: **analyze** (cheap classical diagnostics and resource estimates), **compile** (build the circuit), **estimate/run** (execute and return numbers).

> **Qubit order**: TQG uses "big-endian" order (`"ZIII"` means Z on the first qubit), the textbook convention. Conversion to Qiskit's order is automatic.

---

## 2. Install

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"      # add extras: pennylane, qrisp, aer as needed
.\.venv\Scripts\tqg list                     # sanity check
```

Entry points: `tqg` (CLI) and `tqg-mcp` (MCP server).

---

## 3. The Algorithms Implemented So Far (29 of 85 Quantum Algorithm Zoo entries)

Plain-language idea, then where it matters. "Speedup" is the Zoo's classification versus the best known classical methods.

### Simulation & Physics
| Algorithm | Intuition | Practical use |
|---|---|---|
| **Simulating Quantum Hamiltonian Dynamics** | Make a quantum computer *play out* how a quantum system evolves in time (`e^{-iHt}`) by chopping time into small gate-sized steps. 10 strategies from simple Trotter to optimal signal-processing. | Materials, chemistry reactions, battery/catalyst design, nuclear physics. Core building block for most other entries. |
| **Preparing Eigenstates & Thermal States** | Prepare the lowest-energy (or any specific) state, or a "warm" mixed state at temperature `1/β`. | Molecular ground-state energies, starting states for simulations, quantum statistical mechanics. |
| **Quantum Chaos & Dynamical Correlations** | Measure how fast information scrambles (OTOCs, Loschmidt echo) by running time forward, poking, and running it backward. | Black-hole-inspired physics, thermalization studies, benchmarking device complexity. |
| **Partition Functions** | Count weighted configurations of a system (Potts / Tutte). | Statistical physics, network reliability, phase transitions. |
| **Adiabatic Algorithms** | Slowly morph an easy problem into a hard one so the system stays in its best state. | Optimization, annealing hardware workflows. |

### Optimization, Numerics & ML
| Algorithm | Intuition | Practical use |
|---|---|---|
| **Linear Systems** (HHL-family) | Solve `A x = b`, returning a quantum state encoding `x` for sparse `A`. | Engineering simulation, regression, when you need *properties* of `x` rather than every entry. |
| **Linear / Nonlinear Differential Equations** | Encode a time-stepping ODE/PDE (Carleman linearization for nonlinear) into a big linear problem. | Fluid dynamics, plasma, epidemic and reaction models. |
| **Spectral Sums** (determinants, traces, entropy) | Estimate `tr f(A)` quantities: log-det, trace of inverse, von Neumann entropy, spanning-tree counts. | Gaussian processes, network science, quantum information. |
| **Quantum Approximate Optimization (QAOA)** | Alternate "problem" and "mixer" rotations with tunable angles to find good solutions to combinatorial problems (MaxCut, k-SAT, SK model). | Logistics, scheduling, portfolio and graph problems. |
| **Decoded Quantum Interferometry (DQI)** | Turn optimization into a coding-theory decoding problem solved coherently. | Max-XORSAT, polynomial intersection, structured optimization. |
| **Lattice Problems by Filtering** | Use quantum filtering to search lattices for short vectors. | Cryptanalysis research, integer programming. |

### Algebra & Number Theory
| Algorithm | Intuition | Practical use |
|---|---|---|
| **Factoring** (Shor and variants) | Find the hidden period of modular multiplication, which reveals factors. TQG also gives resource estimates (e.g., RSA-2048 scale). | Cryptography risk assessment; migration planning to post-quantum crypto. |
| **Discrete Logarithm** | Same period-finding trick for `g^x = h`. | Elliptic-curve/DH cryptanalysis planning. |
| **Pell's Equation, Principal Ideal, Unit Group, Class Group** | Period finding in number fields. | Computational number theory; underpin cryptanalysis of some lattice schemes. |
| **Gauss Sums** | Estimate sums of roots of unity over finite fields. | Number theory, coding theory. |
| **Algebraically Structured Lattice Problems** | Exploit ring structure in ideal/module lattices. | Post-quantum cryptography security analysis. |
| **Group Representations** | Estimate matrix elements and multiplicities of group representations. | Symmetry analysis in physics and chemistry. |

### Topology, Counting & Graph-Type Problems
| Algorithm | Intuition | Practical use |
|---|---|---|
| **Knot Invariants** (Jones, HOMFLY, Khovanov) | Evaluate a knot's polynomial by running its braid as a circuit. | Topology, DNA/polymer entanglement, topological quantum computing. |
| **Three-manifold Invariants** | Same idea for 3D spaces (Turaev–Viro/surgery). | Mathematical physics. |
| **Zeta Functions** | Count points on algebraic varieties over finite fields. | Number theory, coding theory. |
| **Weight Enumerators** | Count codewords of each weight in a code. | Error-correcting code design. |
| **String Rewriting** | Evaluate rewriting/group-word problems via quantum walks of operators. | Formal languages, algebraic computing. |
| **Matrix Powers** | Estimate entries of `A^k`. | Graph walk counts, Markov chains. |
| **Probabilistic Sampling** | Sample from hard distributions. | Statistical inference, Monte Carlo acceleration. |
| **Electrical Resistance** | Effective resistance of a network through a quantum walk. | Network design, graph analysis. |

Everything is searchable at runtime: `tqg list`, `tqg info <slug>`, or the MCP tool `list_zoo_algorithms`.

### Cross-cutting capabilities (work with every algorithm)
- **Languages**: Qiskit, Cirq, PennyLane, Qrisp, OpenQASM 2/3, LLVM QIR, plus a binary plug-in interface for foreign toolchains.
- **Simulators**: exact statevector, noisy, MPS (30–60+ qubits), stabilizer (100+ qubits), Pauli propagation.
- **Error handling**: zero-noise extrapolation, twirling, dynamical decoupling, readout mitigation.
- **Fault-tolerance tools**: surface/qLDPC codes with BP-OSD decoding, lattice-surgery scheduling, resource estimation.
- **Scale-out and verification**: multi-QPU circuit knitting, T-count optimization, circuit equivalence checking (100+ qubits).
- **Beyond qubits**: qudits, continuous-variable photonics, neutral-atom analog programs.
- **Developer tools**: autodifferentiation, pulse compilation, hardware-drift telemetry, Rust acceleration (optional).

---

## 4. Step-by-Step Example: A Quantum Magnet

**Scenario**: Four spins in a line interact with their neighbors (strength `J = 1`) while a sideways magnetic field (`h = 0.7`) tries to flip them. This is the **transverse-field Ising model**, a standard test of materials physics. Question: *start with all spins "up" (`|0000⟩`); after time `t = 0.8`, what is the average orientation of spin 0 and the correlation between spins 0 and 1?*

The complete script is [tutorial_quickstart.py](../examples/tutorial_quickstart.py).

### 4A. Using TQG as a Python library

**Step 1 — Describe the physics.**
```python
import tqg
ham = tqg.transverse_field_ising(4, j_coupling=1.0, h_field=0.7)
# H = −Σ Z_i Z_{i+1}  −  0.7 Σ X_i     (7 Pauli terms)
```
Any Hamiltonian works: a dictionary like `{"ZZII": -1.0, "XIII": -0.7}`, a Qiskit `SparsePauliOp`, a Cirq `PauliSum`, a fermionic or molecular model (`tqg.h2_molecular_hamiltonian()`), or a time-dependent one.

**Step 2 — Compile the subroutine** (the circuit for `e^{-iHt}`).
```python
sub = tqg.build_hamiltonian_subroutine(
    ham, time=0.8,
    method="suzuki_trotter", suzuki_order=2,   # recipe + accuracy knob
    error_budget=1e-4,                          # TQG picks the step count
)
print(sub.num_qubits, len(sub.ir.instructions))   # 4 qubits, gate list
```
*Knobs to explore*: `method` (`lie_trotter`, `qdrift`, `lcu_taylor`, `qubitization_qsp`, `gqsp`, `exact_matrix`, …), `target_language` (`"qiskit"`, `"cirq"`), `num_ctrl_qubits`, `inverse`, `coupling_map` and `basis_gates` for a real chip's connectivity. A tighter `error_budget` means more gates (the quickstart's 1e-4 budget yields ~3,300 gates; loosen it to shrink the circuit).

**Step 3 — Validate against the exact answer** (possible because the system is tiny).
```python
u_tqg = sub.to_unitary("big")   # compare with scipy.linalg.expm(-1j*0.8*H)
# measured operator-norm error: ~6e-6  (within the requested budget)
```

**Step 4 — Export to anything.**
```python
qasm  = sub.to_language("openqasm3")     # text for other toolchains
cirq_c = sub.to_cirq_circuit()           # Cirq circuit
qk_c   = sub.to_qiskit_circuit()         # Qiskit circuit
```
Also usable as a block inside your own circuit: `sub.compose_into(parent, qubits=[...])`, `sub.controlled()`, `sub.inverse()`, `sub.power(3)`.

**Step 5 — Run it.**
```python
res = tqg.simulate_hamiltonian(
    ham, time=0.8, initial_state="0000",
    observables=[{"ZIII": 1.0}, {"ZZII": 1.0}],
)
print(res.fidelity_vs_exact, res.expectation_values)
# fidelity ≈ 1.00000000, ⟨Z0⟩ ≈ +0.5439, ⟨Z0Z1⟩ ≈ +0.4940
```
Switch to noisy or mitigated execution by adding `two_qubit_depolarizing=0.005, zne_enabled=True`, or `mode="shots", shots=4096`.

**Step 6 (optional) — Try a different algorithm with the same pattern.** Every algorithm exposes `analyze_*`, `build_*_subroutine`, and `estimate_*`. For example, QAOA:
```python
res = tqg.solve_qaoa_maxcut("ring_of_disagreements_c4", depth_p=2)   # MaxCut on a 4-node ring
print(res.expectation_values)   # expected cut value ≈ 4.0 (the maximum for a 4-node ring)
```
and see [`examples/`](../examples) (21 numbered demos plus more) and [`docs/manuals/`](manuals) (one manual per algorithm).

### 4B. Using TQG through the MCP server

MCP (Model Context Protocol) lets an AI assistant or any program call TQG's **98 tools** with JSON. The same example, as an agent would do it:

**Step 1 — Start the server.**
```powershell
tqg-mcp                       # stdio transport (default for AI clients)
# or: tqg mcp --transport http   # Streamable HTTP
```

**Step 2 — Register it with your AI client** (generic config; key names vary by client):
```json
{
  "mcpServers": {
    "quantum-garage": { "command": "tqg-mcp" }
  }
}
```
Then simply ask the assistant: *"Use the quantum-garage tools to simulate a 4-spin Ising chain for t = 0.8 and report ⟨Z₀⟩."* The assistant will chain the tools below.

**Step 3 — What happens on the wire** (JSON-RPC, one message per line). The runnable client is [tutorial_mcp_client.py](../examples/tutorial_mcp_client.py):

1. `initialize` → server replies with its name/version (`the-quantum-garage`, `0.32.0`), then the client sends `notifications/initialized`.
2. `tools/list` → 98 tools. Naming pattern per algorithm: `analyze_<x>`, `compile_<x>_subroutine`, `estimate_<x>`; plus utilities (`list_zoo_algorithms`, `get_algorithm_info`, `estimate_logical_resources`, `optimize_and_verify_circuit`, `compile_qec_and_decode`, `knit_or_teleport_multi_qpu`, …).
3. `tools/call` **analyze** (free, instant sanity check):
```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
  "name":"analyze_hamiltonian",
  "arguments":{"hamiltonian":{"ZZII":-1,"IZZI":-1,"IIZZ":-1,"XIII":-0.7,"IXII":-0.7,"IIXI":-0.7,"IIIX":-0.7},
               "evolution_time":0.8}}}
```
   Returns `num_qubits`, `one_norm`, `commutator_bound_alpha`, `estimated_resources`, and so on, which helps an agent choose a method *before* spending compute.
4. `tools/call` **simulate**:
```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{
  "name":"simulate_hamiltonian",
  "arguments":{"hamiltonian":{...same...},"evolution_time":0.8,
               "method":"suzuki_trotter","initial_state":"0000",
               "observables":[{"ZIII":1.0}]}}}
```
   Returns `expectation_values` (≈ `[0.5439]`, matching the library), `fidelity_vs_exact` (≈ 1), `resources`, `counts`.

   Run `python examples/tutorial_mcp_client.py` to see the whole exchange (tested: server `0.32.0`, 98 tools, fidelity 0.99999999999).

Tip: tool results arrive as JSON text in `result.content[0].text`. Other `compile_*` tools take `export_format` (e.g., `"openqasm3"`) so an agent can hand a circuit to another system.

### 4C. Using the command line (quick checks)
```powershell
tqg list                       # all Zoo entries and plugins
tqg info simulating_quantum_hamiltonian_dynamics
tqg launch my_config.yaml      # run a declarative config
tqg export ...                 # OpenQASM / QIR export
tqg verify | qec | krylov | multi-qpu | pulse | telemetry   # advanced tools
```
Run `tqg <command> --help` for options.

---

## 5. Choosing Your Path

| You are a… | Start with |
|---|---|
| Software engineer | Section 4A, then `tqg launch` YAML configs and the MCP server |
| Computer scientist | `analyze_*` resource estimates, `docs/theoretical_foundations.md`, QAOA/DQI examples |
| Physicist / chemist | Hamiltonian simulation, eigenstate/thermal states, chaos (OTOC) manuals in `docs/manuals/` |
| Cryptography / math | Factoring, discrete log, lattice examples and logical resource estimates |
| AI-agent builder | Section 4B and the MCP prompts and resources exposed by the server |

## 6. Honest Caveats
- Everything here runs on **classical simulators** unless you wire real hardware; exact verification only works for small qubit counts.
- Quantum speedups are *asymptotic* and need fault-tolerant machines; for toy sizes classical code is faster. TQG's resource estimators tell you where the crossover is.
- 29 of 85 Zoo algorithms are implemented; the remaining are added incrementally via the same analyze/compile/estimate pattern.

## 7. Where to Go Next
- Examples: [`examples/`](../examples) · Per-algorithm manuals: [`docs/manuals/`](manuals) · Design: [`docs/architecture.md`](architecture.md)
- Reproduce this tutorial: `python examples/tutorial_quickstart.py` and `python examples/tutorial_mcp_client.py`.
