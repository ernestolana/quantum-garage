# Manual: Knot Invariants & Khovanov Homology in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Knot Invariants** (`knot_invariants`) as a composable, multi-SDK quantum subroutine covering every complexity regime and topological invariant family in the Zoo entry and its ten cited references (`[2, 3, 4, 41, 42, 83, 93, 174, 510, 511]`):

- **BQP-Complete Plat-Closure Jones Polynomial** $V_L(e^{i 2\pi / k})$ via Chern–Simons $SU(2)_{k-2}$ / Fibonacci anyonic braiding and Temperley–Lieb $TL_n(d)$ path models (`ajl_control_free`, `ajl_step_local`, `fibonacci_anyon_braiding`).
- **DQC1-Complete Trace-Closure Jones Polynomial** on one clean qubit plus a maximally mixed register (`dqc1_shor_jordan`).
- **Two-Variable HOMFLY-PT Polynomial** $P_L(q^N, q - q^{-1})$ via unitary Iwahori–Hecke $H_n(q)$ Young-lattice path representations (`wocjan_yard_homfly`).
- **Planar Graph Tutte Polynomial & $Q$-State Potts Partition Function** (`planar_tutte_potts`).
- **Drinfeld Quantum Double $D(G)$ Link Invariants** for cyclic ($\mathbb{Z}_m$) and non-abelian ($S_3$ Fox 3-coloring) finite groups (`quantum_double_finite_group`).
- **Graded Khovanov Homology Betti Numbers** $\beta_{i, j}(L) = \dim H^{i, j}(L)$ via the cube-of-resolutions supersymmetric Hodge Laplacian $\Delta_{i, j} = d_{i-1} d_{i-1}^\dagger + d_i^\dagger d_i$ with optional Gibbs pre-thermalization and QPE / Single-Ancilla GQSP kernel projection (`khovanov_hodge_qsvt`, `khovanov_hodge_qpe`).

---

## 1. Quickstart: Jones Polynomial (Plat & Trace Closures) in Qiskit & Cirq

```python
import cirq
import tqg

# 1. BQP-complete Plat-Closure Jones Polynomial of Figure-Eight (4_1) in Cirq [Zoo #41, #42, #4]
plat_res = tqg.estimate_jones_polynomial(
    "figure_eight",
    closure="plat",
    root_of_unity_k=5,
    method="ajl_control_free",
    source_language="cirq",
    target_language="cirq",
)
print("V_{4_1}(exp(2pi i/5)):", plat_res.diagnostics["estimated_invariant_real"])

# 2. DQC1-complete Trace-Closure Jones Polynomial of Trefoil (3_1) [Shor & Jordan, Zoo #83]
dqc1_res = tqg.estimate_jones_polynomial(
    "trefoil",
    closure="trace",
    root_of_unity_k=5,
    method="dqc1_shor_jordan",
)
print(
    "V_{3_1}(exp(2pi i/5)):",
    complex(dqc1_res.diagnostics["estimated_invariant_real"], dqc1_res.diagnostics["estimated_invariant_imag"]),
)

# 3. Package as a composable Cirq Gate on arbitrary wires
sub = tqg.build_knot_invariant_subroutine("figure_eight", closure="plat", source_language="cirq")
circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq.LineQubit.range(sub.num_qubits)))
```

---

## 2. Quickstart: HOMFLY-PT, Planar Tutte/Potts, Quantum Doubles & Khovanov Homology

```python
import tqg

# 1. SU(3) HOMFLY-PT Polynomial via Wocjan & Yard Unitary Hecke Representation [Zoo #93]
homfly = tqg.estimate_knot_invariant(
    "trefoil",
    invariant_type="homfly_pt",
    homfly_rank_n=3,
    root_of_unity_k=9,
    method="wocjan_yard_homfly",
)

# 2. Planar Graph Q-State Potts / Tutte Partition Function on K_4 [Aharonov et al., Zoo #3]
potts = tqg.estimate_knot_invariant(
    invariant_type="tutte_potts",
    planar_graph="tetrahedron",
    potts_states_q=2,
    potts_angle=0.7,
)

# 3. Non-Abelian S_3 Quantum Double (Fox 3-Colorings) [Krovi & Russell, Zoo #174]
qd_s3 = tqg.estimate_knot_invariant("trefoil", invariant_type="quantum_double", quantum_double_group="s3")

# 4. Pre-Thermalized Khovanov Homology Betti Number beta_{0, 1}(3_1) = 1 [Schmidhuber et al., Zoo #511]
kh = tqg.estimate_khovanov_betti(
    "trefoil",
    homological_degree=0,
    quantum_grading=1,
    prethermalize_beta=1.2,
    method="khovanov_hodge_qsvt",
)
print("Estimated Khovanov Betti beta_(0,1):", kh.diagnostics["estimated_betti_number"])
```

---

## 3. Synthesis Methods Reference

| `method` | Target Invariant & Closure | Complexity Regime | Key Zoo References |
| :--- | :--- | :--- | :--- |
| `ajl_control_free` | Jones / Kauffman (plat & trace; **zero** controlled braid gates!) | $\mathsf{BQP}$ / $\mathsf{DQC1}$ | Kitaev (1997), Aharonov, Jones & Landau [4] |
| `ajl_step_local` | Jones / Kauffman on $(n-1)$ local step qubits (+ symbolic $\theta$) | $\mathsf{BQP}$ / $\mathsf{DQC1}$ | Aharonov, Jones & Landau [4], Aharonov & Arad [2] |
| `fibonacci_anyon_braiding` | Compact anyonic fusion-tree basis ($\lceil\log_2\dim\mathcal{H}_{n,k}\rceil$ qubits) | $\mathsf{BQP}$-complete ($k \ge 5, k \ne 6$) | Freedman, Kitaev, Larsen & Wang [41, 42] |
| `dqc1_shor_jordan` | Trace-closure Jones on 1 clean qubit + maximally mixed register | $\mathsf{DQC1}$-complete | Shor & Jordan (2008) [83] |
| `wocjan_yard_homfly` | Two-variable $SU(N)_k$ HOMFLY-PT polynomial $P_L(q^N, q-q^{-1})$ | $\mathsf{BQP}$ / $\mathsf{DQC1}$ | Wocjan & Yard (2008) [93] |
| `planar_tutte_potts` | Planar graph Tutte polynomial & $Q$-state Potts partition function | $\mathsf{BQP}$ (selected Tutte points) | Aharonov, Arad, Eban & Landau (2007) [3] |
| `quantum_double_finite_group` | Drinfeld quantum double $D(G)$ ($G = \mathbb{Z}_m, S_3$) link invariants | Polynomial quantum time | Krovi & Russell (2015) [174] |
| `khovanov_hodge_qsvt` | Graded Khovanov Betti numbers $\beta_{i,j}(L)$ via GQSP kernel filter | $\mathsf{DQC1}$ / $\mathsf{BQP}$-hard | Cade & Crichigno [510], Schmidhuber et al. [511] |
| `khovanov_hodge_qpe` | Graded Khovanov Betti numbers $\beta_{i,j}(L)$ via QPE kernel projection | $\mathsf{DQC1}$ / $\mathsf{BQP}$-hard | Cade & Crichigno [510], Schmidhuber et al. [511] |
| `swap_twirled_jones_norm` | Phase-insensitive $\|V_L(e^{i 2\pi/k})\|^2$ / Turaev–Viro norm test | $\mathsf{BQP}$ / $\mathsf{DQC1}$ | Freedman et al. [41, 42] |
