# Manual: Weight Enumerators, MacWilliams Duals & Quantum Error-Correcting Code Spectra in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Weight Enumerators** (`weight_enumerators`) as a composable, multi-SDK quantum subroutine covering every algebraic coding-theoretic, statistical-mechanical, cyclotomic Gauss-sum, and quantum error-correction (QEC) paradigm in the Zoo entry and its cited literature (`[3, 18, 45, 46, 47, 65, 67, 109]`, plus MacWilliams 1963, Shor & Laflamme 1997, Rains 1998/1999, and Shi, Guo, Zhang & Zhao 2025):

- **$\mathsf{BQP}$-Complete & $\mathsf{DQC1}$ Quadratically Signed Weight Enumerators (QWGTs)**
  $$S(A, B, x, y) = \sum_{c \in \mathbb{F}_2^n : A c = 0} (-1)^{c^T B c}\, x^{|c|} y^{n - |c|}$$
  including Knill & Laflamme's canonical $\mathsf{BQP}$-complete problem $S(A, \mathrm{lwtr}(A), k, l)$ (`knill_laflamme_pauli_network`), vacuum-anchored control-free Clifford interferometers (`qwgt_control_free_clifford`), and $\mathbb{F}_2$-rank-factored one-clean-qubit $\mathsf{DQC1}$ traces $S([A; A^T], \mathrm{lwtr}(A), k, l)$ (`dqc1_knill_laflamme_trace`).
- **Classical Linear Code Weight Enumerators & MacWilliams Dual Transforms** evaluating primal $S_{\mathcal{C}}(x, y)$ (`qwgt_control_free_clifford`, `qwgt_clifford_interferometer`) or compressing high-rate $[n, k]$ codes to $n - k$ dual generators via $S_{\mathcal{C}}(x, y) = \frac{1}{2^{n-k}} S_{\mathcal{C}^\perp}(y - x, y + x)$ (`macwilliams_dual_interferometer`).
- **Coherent Quantum Amplitude Estimation & Fourier Weight-Spectrum QPE** for Heisenberg-limited codeword counting at a target Hamming weight $w$ (`qae_weight_enumerator`) and single-circuit recovery of the full weight distribution $\{A_0, \dots, A_n\}$ and minimum distance $d(\mathcal{C})$ (`fourier_weight_spectrum_qpe`).
- **Graph Cycle-Space (Eulerian) & Cut-Space Ising Weight Enumerators** linking binary graph incidence codes to complex/real Ising spin partition functions (`graph_cycle_ising_enumerator`).
- **Irreducible Cyclic Code Weight Enumerators via Cyclotomic Cosets & Quantum Gauss Sums** compressing exponential codeword sums over $\mathbb{F}_{q^k}$ to $N_C = \sum_{f \mid N} \phi(f)/\mathrm{ord}_q(f)$ cyclotomic cosets (`geraci_van_bussel_cyclic_gauss`).
- **Quantum Shor–Laflamme & Rains Shadow Weight Enumerators** $A_w(\mathcal{Q}), B_w(\mathcal{Q}), S_w(\mathcal{Q})$ for stabilizer, CSS (`tqg.qec.QECStabilizerCode`), and multipartite AME states via $n$-qubit parallelized SWAP tests (`parallel_swap_shor_laflamme`) and ancilla-free pure-Clifford transversal Bell measurements (`transversal_bell_shadow`).

---

## 1. Quickstart: $\mathsf{BQP}$-Complete QWGTs & MacWilliams Dual Compression

```python
import cirq
import tqg

# 1. BQP-complete Knill-Laflamme S(A, lwtr(A), 4, 3) = 321 in Cirq [Knill & Laflamme, Zoo #65]
kl_res = tqg.estimate_qwgt(
    "knill_laflamme_bqp_4",
    x_var=4.0,
    y_var=3.0,
    method="knill_laflamme_pauli_network",
    source_language="cirq",
    target_language="cirq",
)
print("S(A, lwtr(A), 4, 3):", kl_res.diagnostics["estimated_enumerator_real"], "sign:", kl_res.diagnostics["estimated_qwgt_sign"])

# 2. Evaluate [7, 4, 3] Hamming code via its 3-generator [7, 3, 4] Simplex dual [MacWilliams 1963; Zoo #46]
mac_res = tqg.estimate_weight_enumerator("hamming_7_4", x_var=1.5, y_var=2.5, method="macwilliams_dual_interferometer")
print("S_Hamming(1.5, 2.5):", mac_res.diagnostics["estimated_enumerator_real"])

# 3. Package as a composable Cirq Gate on arbitrary wires
sub = tqg.build_weight_enumerator_subroutine("knill_laflamme_bqp_4", x_var=4.0, y_var=3.0, source_language="cirq")
circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq.LineQubit.range(sub.num_qubits)))
```

---

## 2. Quickstart: Cyclotomic Cyclic Codes & Quantum QEC Distance Certification

```python
import tqg

# 1. Irreducible [21, 6, 8]_2 cyclic code over GF(64) compressed to 7 qubits via Quantum Gauss Sums [Zoo #46, #47]
cyc = tqg.estimate_weight_enumerator("cyclic_21_6", x_var=1.2, y_var=1.8, method="geraci_van_bussel_cyclic_gauss")
print("Coset weights:", cyc.diagnostics["estimated_coset_weights"], "S:", cyc.diagnostics["estimated_enumerator_real"])

# 2. Certify quantum distance d = 3 of the [[5, 1, 3]] Laflamme perfect code via ancilla-free Transversal Bell test
qec = tqg.estimate_quantum_weight_enumerator("five_qubit_5_1_3", method="transversal_bell_shadow")
print("Shor-Laflamme A_w:", qec.diagnostics["estimated_shor_laflamme_a"])
print("Shor-Laflamme B_w:", qec.diagnostics["estimated_shor_laflamme_b"])
print("Certified quantum distance d:", qec.diagnostics["estimated_quantum_distance"])

# 3. Direct integration with tqg.qec.QECStabilizerCode (Steane [[7, 1, 3]] & Bivariate Bicycle [[72, 12, 6]])
steane_ana = tqg.analyze_weight_enumerator(tqg.steane_color_code())
```

---

## 3. Synthesis Methods Reference

| `method` | Code Family & Target | Complexity Regime | Key References |
| :--- | :--- | :--- | :--- |
| `knill_laflamme_pauli_network` | $S(A, \mathrm{lwtr}(A), k, l)$ ($\mathrm{diag}(A)=I_n$, + symbolic $\theta$) | $\mathsf{BQP}$-complete | Knill & Laflamme [65] |
| `dqc1_knill_laflamme_trace` | Bi-kernel $S([A; A^T], \mathrm{lwtr}(A), k, l)$ via $A = X Y^T$ on $r$ qubits | $\mathsf{DQC1}$ | Knill & Laflamme [65] |
| `qwgt_control_free_clifford` | Vacuum-anchored $S(A, B, x, y)$ (uncontrolled code fanout + $CZ$) | $\mathsf{BQP}$-complete | Knill & Laflamme [65], Geraci [45] |
| `qwgt_clifford_interferometer` | Controlled-$W_{\mathrm{QWGT}}$ Hadamard interferometer | $\mathsf{BQP}$-complete | Geraci [45], Knill & Laflamme [65] |
| `macwilliams_dual_interferometer` | Primal $S_{\mathcal{C}}(x, y)$ via dual code $\mathcal{C}^\perp$ ($n - k$ pivots) | Dual Fourier compression | MacWilliams (1963), Geraci & Van Bussel [46] |
| `geraci_van_bussel_cyclic_gauss` | Irreducible $[n, k]_q$ cyclic code via cyclotomic cosets & Gauss sums | $\mathrm{poly}(k \log q)$ per coset | Geraci & Van Bussel [46], Geraci & Lidar [47], van Dam & Seroussi [109] |
| `graph_cycle_ising_enumerator` | Graph cycle/Eulerian code $S_{\mathcal{C}(G)}(x, y)$ via Ising spins | $\mathsf{BQP}$-complete | Geraci [45], Lidar [67], Aharonov et al. [3] |
| `fourier_weight_spectrum_qpe` | Full weight distribution $\{A_0, \dots, A_n\}$ & $d(\mathcal{C})$ | Coherent QFT spectrum | Brassard et al. [18] |
| `qae_weight_enumerator` | Coherent QAE for $S_{\mathcal{C}}(x, y)$ ($x, y > 0$) or fixed-$w$ count $A_w$ | $O(1/\epsilon)$ Heisenberg scaling | Brassard, Høyer, Mosca & Tapp [18] |
| `parallel_swap_shor_laflamme` | Quantum $A_w(\mathcal{Q}), B_w(\mathcal{Q}), S_w(\mathcal{Q})$ ($n$ SWAP ancillas) | Constant measurement depth | Shor & Laflamme (1997), Rains (1999), Shi et al. (2025) |
| `transversal_bell_shadow` | Ancilla-free pure-Clifford transversal Bell test on $\rho_{\mathcal{Q}}^{\otimes 2}$ | Zero SWAP ancillas, 2Q Clifford | Rains (1999), Shi, Guo, Zhang & Zhao (2025) |
