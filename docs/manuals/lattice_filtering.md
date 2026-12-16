# Lattice Problems by Filtering Manual (`lattice_problems_by_filtering`)

This manual covers The Quantum Garage's end-to-end multi-SDK implementation of the Quantum Algorithm Zoo entry **[Lattice Problems by Filtering](https://quantumalgorithmzoo.org/#lattice_filtering)** (`lattice_problems_by_filtering` / `lattice_filtering`) across **Qiskit**, **Cirq**, **PennyLane**, and **Qrisp**.

---

## 1. Mathematical Overview & Quantum Speedup Regimes

While worst-case lattice problems ($\mathrm{SVP}$, $\mathrm{CVP}$) are $\mathsf{NP}$-hard and standard Learning with Errors ($\mathrm{LWE}$) parameter regimes secure NIST post-quantum cryptography, **Chen, Liu, and Zhandry (EUROCRYPT 2022 [498], `arXiv:2108.11015`)** combined **Regev's [78]** and **Aharonov & Ta-Shma's [5]** primal–dual Quantum Fourier Transform ($\mathrm{QFT}_q$) reductions with **Gram–Schmidt quantum filtering measurements** to achieve **exponential quantum speedups** on several average-case and promise lattice variants lacking known polynomial-time classical algorithms:

1. **Full-Rank $\mathsf{S|LWE\rangle}$ & $\mathsf{C|LWE\rangle}$ Linear Equation Filtering**:
   - Given shifted error states $|\psi_x\rangle = \sum_{e \in \mathbb{Z}_q} f(e)|x + e \bmod q\rangle$ with $\eta := \min_{z \in \mathbb{Z}_q}|\widehat{f}(z)| > 0$ (e.g., bounded-uniform $[-B, B]$ with $\gcd(2B+1, q) = 1$ or discrete Laplace $e^{-|e|_q / \sigma}$), the Normalized Gram–Schmidt Orthogonalization (NGSO) unitary
     $$U_y = \sum_{j=0}^{q-1} |j\rangle\langle \alpha_{y, j}|, \qquad |\alpha_{y, j}\rangle = \widetilde{\mathrm{GS}}(|\psi_{y+j \bmod q}\rangle)$$
     eliminates $k$ candidate values of $x = \langle \mathbf{a}, \mathbf{s}\rangle \bmod q$ upon outcome $k$ with **zero false positives**, and at $k = q - 1$ deterministically yields the noiseless linear equation $\langle \mathbf{a}, \mathbf{s}\rangle \equiv y + q - 1 \pmod q$ with $\|\mathrm{GS}(|\psi_{y+q-1}\rangle)\|_2 \ge \eta$ in $m = \Omega(n q / \eta^2)$ samples.
2. **Rank-Deficient ($r = 2B+1 = q - c$) Polynomial Filtering & Wide $\mathrm{SIS}^\infty_{n, m, q, (q-c)/2}$**:
   - For dual bounded-uniform amplitudes $\widehat{f}_{\mathrm{box}}$ of rank $r = 2B + 1 = q - c < q$ (including binary $\mathbf{z} \in \{0, 1\}^m$ over $\mathbb{F}_3$), outcome $s = r - 1$ rules out $q - c - 1$ residues with $\|\mathrm{GS}(|\psi_{y+2B}\rangle)\|_2 \ge \frac{q}{(2B+1)^{3/2} 2^c}$, yielding degree-$(c+1)$ Arora–Ge polynomial equations in $m = \Omega((q-c)^3 n^{c+1} q \log q)$ samples.
   - Coherent secret uncomputation ($\sum_{\mathbf{u}} |\phi_{\mathbf{u}}\rangle|\mathbf{u}\rangle \mapsto |\Psi_{\mathrm{C|LWE\rangle}}\rangle|\mathbf{0}\rangle$) followed by $(\mathrm{QFT}_q^\dagger)^{\otimes m}$ projects **100% of probability mass** onto short primal kernel solutions $\mathbf{z} \in \Lambda_q^\perp(A) \cap [-\beta, \beta]^m$.
3. **Extrapolated Dihedral Coset Problem ($\mathrm{EDCP}_{n, m, q, D} \to \mathsf{S|LWE\rangle}$)**:
   - Applying $\mathrm{QFT}_q \otimes \mathrm{QFT}_q^{\otimes n}$ maps $\sum_{j \in \mathbb{Z}_q} D(j)|j\rangle|\mathbf{x} + j\mathbf{s} \bmod q\rangle$ directly onto dual $\mathsf{S|LWE\rangle}$ states with amplitude profile $\widehat{D}$.
4. **Bounded Distance Decoding ($\mathrm{BDD}$) & $\mathrm{coGAPSVP}$ Coset-Overlap Witnesses**:
   - Evaluates $\langle \psi_{\mathcal{L}} | \psi_{\mathcal{L} + \mathbf{t}}\rangle = \sum_{\mathbf{y} \in \mathcal{L}^*} |\widehat{\psi}_{\mathcal{L}}(\mathbf{y})|^2 \exp(2\pi i \langle \mathbf{y}, \mathbf{t}\rangle / q)$ via Aharonov–Ta-Shma primal coset swaps or Regev's zero-Toffoli dual-lattice `{RZ, CNOT}` phase kickback.

---

## 2. Synthesis Strategies (10 Methods)

| Method | Target Problem(s) | Key Mechanism |
| :--- | :--- | :--- |
| `gram_schmidt_slwe_filter` | `slwe_linear_filtering`, `slwe_polynomial_filtering` | Exact NGSO unitary $U_y$ on $\lceil\log_2 q\rceil$ qubits |
| `fourier_diagonal_filter` | `slwe_linear_filtering`, `slwe_polynomial_filtering` | Universal spectral factorization $U_y = (U_0 F_q^\dagger) D_{-y} F_q$ + `SymPy` $\theta$ |
| `householder_single_shot_filter` | `slwe_linear_filtering`, `slwe_polynomial_filtering` | 2D Householder reflection $R_y$ with Parseval $1 - \frac{1}{2\beta+1}$ rejection |
| `primal_dual_qft_sis` | `sis_infty_duality` | Dual $\mathsf{C|LWE\rangle} \xrightarrow{(\mathrm{QFT}_q^\dagger)^{\otimes m}} \Lambda_q^\perp(A) \cap [-\beta, \beta]^m$ |
| `coherent_secret_uncompute` | `clwe_uncomputation`, `sis_infty_duality` | Reversible secret erasure $|\mathbf{u}\rangle \mapsto |\mathbf{0}\rangle$ + $(\mathrm{QFT}_q^\dagger)^{\otimes m}$ |
| `edcp_qft_filter` | `edcp_coset_filtering` | $\mathrm{QFT}_q \otimes \mathrm{QFT}_q^{\otimes n}$ EDCP-to-$\mathsf{S|LWE\rangle}$ reduction + NGSO filter |
| `aharonov_tashma_coset_swap` | `bdd_coset_overlap` | Primal Hadamard coset-shift interferometer $|0\rangle|\psi_{\mathcal{L}}\rangle + |1\rangle|\psi_{\mathcal{L}+\mathbf{t}}\rangle$ |
| `regev_dual_phase_interferometer` | `bdd_coset_overlap` | Dual-lattice $\mathcal{L}^*$ phase-kickback witness + `SymPy` $\theta$ |
| `dyadic_qubit_clifford_filter` | `bdd_coset_overlap` | Zero-Toffoli `{RY, RZ, CNOT, H}` dyadic $q = 2^b$ dual-lattice interferometer |
| `filtered_outcome_qae` | `slwe_linear_filtering`, `slwe_polynomial_filtering` | Coherent Grover-QAE on decisive filtering probability $\Pr[s = r - 1]$ |

---

## 3. Quickstart Python & CLI Usage

```python
import tqg

# 1. Analyze GSO norms, zero-false-positive filtering, and sample complexity
ana = tqg.analyze_lattice_filtering("clz_slwe_uniform_q5_b1")

# 2. Compile & execute S|LWE> filtering, Binary F_3-SIS, and Cirq BDD coset overlap
slwe_res = tqg.estimate_slwe_filtering("clz_slwe_uniform_q5_b1")
sis_res = tqg.estimate_sis_infty_filtering("clz_sis_binary_f3_m3")
bdd_res = tqg.estimate_bdd_coset_overlap("regev_bdd_dyadic_q4_in_lattice", target_language="cirq")

# 3. High-scale analytical Fault-Tolerant QRE (n = 512, q = 1031)
qre = tqg.estimate_lattice_filtering_resources(dimension_n=512, num_samples_m=2048, modulus_q=1031)
```

```bash
tqg info lattice_filtering
tqg launch configs/clz_slwe_gram_schmidt_filter_qiskit.yaml
tqg launch configs/clz_sis_infty_duality_cirq.yaml
tqg bench --algorithm lattice_filtering
```
