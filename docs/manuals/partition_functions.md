# Manual: Partition Functions & Statistical Mechanics in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Partition Functions** (`partition_functions`) as a composable, multi-SDK quantum subroutine covering every statistical-mechanical, quantum-thermal, Markov-walk, tensor-network, Gauss-sum, and coding-theoretic paradigm in the Zoo entry and its cited literature (`[3, 45, 47, 65, 67, 112, 113, 121, 122, 265, 307, 433, 471]`):

- **$\mathsf{BQP}$-Complete Complex-Parameter Ising & Spin-Glass Partition Functions** $Z_{\mathrm{Ising}}(G; \beta, \{J_{uv}\}, \{h_v\}) = \sum_{s \in \{\pm 1\}^n} e^{-\beta E(s)}$ via diagonal IQP evolution (`iqp_complex_ising`) and control-free eigenstate-anchored Van den Nest cluster circuits (`vdn_cluster_spin`), overcoming the classical Monte Carlo sign problem at imaginary/complex $\beta$.
- **Quantum Many-Body Gibbs Partition Functions & Helmholtz Free Energy** $Z(\beta) = \mathrm{Tr}(e^{-\beta H})$ and $F(\beta) = -\beta^{-1}\ln Z(\beta)$ via Single-Ancilla GQSP modified-Bessel block-encodings (`qsvt_gibbs_trace`), Poulin–Wocjan Chebyshev cooling + McLachlan QITE thermalization (`poulin_wocjan_telescoping`), and $\mathsf{DQC1}$ smooth real-time Fourier LCU traces (`dqc1_fourier_trace`).
- **Szegedy Quantum-Walk MCMC & Sublinear Tapered Quantum Amplitude Estimation** achieving quadratic speedups in both Markov mixing ($1/\delta \to 1/\sqrt{\delta}$) and precision ($1/\epsilon^2 \to 1/\epsilon$) across $O(\sqrt{n})$ Chebyshev cooling stages (`quantum_walk_mcmc`, `qae_chebyshev_mcmc`).
- **$Q$-State Potts Model & Tutte Plane Partition Functions** $Z_{\mathrm{Potts}}(G; Q, K)$ and $T_G(x, y)$ (`tutte_potts_tl`).
- **$\mathsf{BQP}$-Complete Arad–Landau Isometric Tensor-Network Contractions** scaling with graph treewidth (`tensor_network_contraction`).
- **Cyclotomic $\mathrm{ICCC}_Q$ Potts Partition Functions via Quantum Gauss Sums** $\mathcal{G}(Q, ab)$ in $\mathrm{poly}(\log Q)$ gates (`gauss_sum_iccc_potts`) and **Quadratically Signed Weight Enumerators (QWGTs)** $S(A, B, x, y)$ (`qwgt_ising_code`).

---

## 1. Quickstart: Complex-Ising Spin Glasses & Quantum Gibbs Free Energy

```python
import cirq
import tqg

# 1. BQP-complete Sherrington-Kirkpatrick spin glass at imaginary beta = 0.65i in Cirq [Van den Nest et al., Zoo #113]
sk_res = tqg.estimate_ising_partition_function(
    "k4_spin_glass",
    beta=0.65j,
    method="vdn_cluster_spin",
    source_language="cirq",
    target_language="cirq",
)
print(
    "Z_SK(0.65i):",
    complex(sk_res.diagnostics["estimated_partition_real"], sk_res.diagnostics["estimated_partition_imag"]),
)

# 2. Non-commuting Quantum H2 Partition Function Z(beta) & Helmholtz Free Energy F(beta) [Poulin & Wocjan, Zoo #121]
fe_res = tqg.estimate_free_energy(tqg.h2_molecular_hamiltonian("2qubit"), beta=1.4, method="qsvt_gibbs_trace")
print("Z(1.4):", fe_res.diagnostics["estimated_partition_real"])
print("F(1.4):", fe_res.diagnostics["estimated_helmholtz_free_energy"])

# 3. Package as a composable Cirq Gate on arbitrary wires
sub = tqg.build_partition_function_subroutine("square_2x2", beta=0.6j, source_language="cirq")
circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq.LineQubit.range(sub.num_qubits)))
```

---

## 2. Quickstart: Potts/Tutte Plane, Treewidth Tensor Networks, Gauss Sums & QWGTs

```python
import tqg

# 1. Q=3 Potts & Tutte spanning-tree count T_G(1, 1) on the Diamond graph [Aharonov et al., Zoo #3]
potts = tqg.estimate_potts_partition_function("potts_diamond", potts_q=3, potts_coupling=0.5 + 0.4j)
trees = tqg.estimate_potts_partition_function("potts_diamond", tutte_x=1.0, tutte_y=1.0)
print("Spanning trees T_diamond(1,1):", trees.diagnostics["estimated_partition_real"])

# 2. Treewidth-compressed Arad-Landau Tensor-Network Contraction on 6-spin path_6 [Arad & Landau, Zoo #112]
tn = tqg.estimate_ising_partition_function("path_6", beta=0.6, method="tensor_network_contraction")
print(f"6-spin path contracted on {tn.resources['num_qubits']} qubits -> Z = {tn.diagnostics['estimated_partition_real']:.6f}")

# 3. Cyclotomic ICCC(Q=7) Potts via Quantum Gauss Sums [Geraci & Lidar, Zoo #47]
iccc = tqg.estimate_potts_partition_function("iccc_7", potts_coupling=0.5)

# 4. Quadratically Signed Weight Enumerator S(A, B, x, y) [Geraci, Zoo #45; Knill & Laflamme, Zoo #65]
qwgt = tqg.estimate_partition_function("qwgt_knill_laflamme_4", model_type="qwgt_code", qwgt_x=1.5, qwgt_y=2.5)
```

---

## 3. Synthesis Methods Reference

| `method` | Model Family & Target | Complexity Regime | Key Zoo References |
| :--- | :--- | :--- | :--- |
| `vdn_cluster_spin` | Complex-temperature Ising ($\beta = i\gamma$, control-free edges!) | $\mathsf{BQP}$-complete | Van den Nest, Dür, Raussendorf & Briegel [113] |
| `iqp_complex_ising` | Controlled Diagonal IQP Ising (real/complex $\beta$ + symbolic $\gamma$) | $\mathsf{BQP}$-complete | Van den Nest et al. [113], Lidar [67] |
| `qsvt_gibbs_trace` | Quantum $Z(\beta) = \mathrm{Tr}(e^{-\beta H})$ & $F(\beta)$ via GQSP Bessel | Optimal in $\beta \|H\|$ & $\log(1/\epsilon)$ | Poulin & Wocjan [121], Chowdhury & Somma [307], Gilyén et al. [433] |
| `poulin_wocjan_telescoping` | Chebyshev cooling schedule + unitary QITE warm ratio | $O(\sqrt{n})$ stages | Poulin & Wocjan [121], Wocjan et al. [122] |
| `dqc1_fourier_trace` | Quantum $Z(\beta)$ via $\mathsf{DQC1}$ real-time `HamiltonianSimulation` LCU | $\mathsf{DQC1}$ / $\mathsf{BQP}$ | Poulin & Wocjan [121], Chowdhury & Somma [307] |
| `quantum_walk_mcmc` | Reversible Metropolis–Hastings Szegedy walk qsample estimator | $O(1/\sqrt{\delta})$ mixing speedup | Wocjan et al. [122], Montanaro [265] |
| `qae_chebyshev_mcmc` | Tapered nearly-unbiased Quantum Amplitude Estimation (QAE) | $\tilde{O}(\sqrt{n} / (\sqrt{\delta}\epsilon))$ | Cornelissen & Hamoudi [471], Montanaro [265] |
| `tutte_potts_tl` | $Q$-state Potts & Tutte polynomial $T_G(x, y)$ | $\mathsf{BQP}$-complete / FPRAS | Aharonov, Arad, Eban & Landau [3], Lidar [67] |
| `tensor_network_contraction` | Sequential vertex-elimination isometric tensor-network contraction | $\mathsf{BQP}$-complete (treewidth-aware) | Arad & Landau [112] |
| `gauss_sum_iccc_potts` | Exact cyclotomic $\mathrm{ICCC}_Q$ code Potts via Gauss sums $\mathcal{G}(Q, ab)$ | $\mathrm{poly}(\log Q)$ vs. $O(Q)$ | Geraci & Lidar [47] |
| `qwgt_ising_code` | Quadratically Signed Weight Enumerator $S(A, B, x, y)$ | $\mathsf{BQP}$-complete | Geraci [45], Knill & Laflamme [65], Lidar [67] |
