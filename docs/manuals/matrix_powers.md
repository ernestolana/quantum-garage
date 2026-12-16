# Manual: Matrix Powers, Chebyshev-QSVT Walks, Random-Walk Mixing & $\mathsf{DQC1}$ Schatten Traces in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Matrix Powers** (`matrix_powers`) as a composable, multi-SDK quantum subroutine covering every matrix-analytic, quantum-walk, polynomial block-encoding, and trace-estimation paradigm in the Zoo entry and its foundational and modern literature (`[12, 18, 58, 59, 60, 104, 244, 263, 382, 433, 527]`, plus Cade & Montanaro 2018, Chakraborty, Gilyén & Jeffery 2019, and Motlagh & Wiebe 2024):

- **Janzing–Wocjan $\mathsf{PromiseBQP}$-Complete Sparse Matrix Powers**
  $$(A^m)_{ii} = \langle i | A^m | i \rangle, \qquad (A^m)_{ij} = \langle i | A^m | j \rangle$$
  for exponentially large $N \times N$ row-sparse symmetric/Hermitian matrices ($s = \mathrm{polylog}(N)$ nonzeros per row, $\|A\|_2 \le b$, $m = \mathrm{polylog}(N)$) to additive accuracy $\epsilon b^m$, including ternary $\{-1, 0, 1\}$ matrices and Feynman–Kitaev circuit-clock reductions (`janzing_wocjan_qpe`, `chebyshev_qsvt_walk`, `cfree_prep_pauli_lcu`).
- **Quadratically Accelerated $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ Binomial-Chebyshev GQSP / QSVT**
  expanding $x^m = \sum_{k \equiv m \pmod 2} 2^{-m}\binom{m}{(m-|k|)/2} T_{|k|}(x)$ on the Szegedy walk $W = (R_0 \otimes I)U_A$ and truncating at degree $d = \lceil \sqrt{2 m \ln(2/\epsilon)} \rceil \ll m$ with **1 GQSP ancilla qubit** (`chebyshev_qsvt_walk`, `exact_chebyshev_walk_lcu`).
- **$\mathsf{BQP}$-Complete Random-Walk Mixing Discrepancies** $(P^m)_{i, j} - (P^m)_{i', j}$ on reversible Markov chains and sparse graphs (`szegedy_random_walk_power`).
- **One-Clean-Qubit ($\mathsf{DQC1}$) Normalized Matrix-Power & Schatten-$m$ Traces** $\frac{1}{N}\mathrm{Tr}(A^m)$ for spectral moment estimation and closed-walk / triangle counting, including automatic zero-padding for non-power-of-two $N$ (`dqc1_schatten_trace`).
- **Non-Hermitian Directed Powers & Jordan–Wielandt Singular-Value Powers** evaluating directed $(A^m)_{ij}$ (`cfree_prep_pauli_lcu`, `block_encoding_power_interferometer`) and singular-value powers $((A^\dagger A)^k)_{ij}$ / $(A(A^\dagger A)^k)_{ij}$ via $\tilde{H}_A = \begin{pmatrix} 0 & A \\ A^\dagger & 0 \end{pmatrix}$ (`jordan_wielandt_svd_power`).
- **Block-Encoded State Action & Amplitude Amplification** preparing $|\psi_m\rangle = \frac{A^m |v\rangle}{\|A^m |v\rangle\|_2}$ (`apply_matrix_power(..., amplify=True)`).

---

## 1. Quickstart: $\mathsf{PromiseBQP}$ Matrix Elements & $\mathcal{O}(\sqrt{m})$ Chebyshev Truncation

```python
import cirq
import tqg

# 1. Janzing & Wocjan [Zoo #60] ternary {-1, 0, 1} matrix power: (A^3)_{00} = +6, (A^3)_{22} = -4
res_diag = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0)
res_off = tqg.estimate_matrix_power_element(
    "janzing_wocjan_ternary_4", power=3, row_index=0, col_index=3, target_language="cirq"
)
print("(A^3)_00:", res_diag.diagnostics["estimated_power_real"], "(A^3)_03:", res_off.diagnostics["estimated_power_real"])

# 2. Quadratic O(sqrt(m)) Chebyshev-GQSP truncation: m = 16 evaluated at Chebyshev degree d = 8 < 16!
res_cheb = tqg.estimate_matrix_power_element(
    "hypercube_walk_3d", power=16, row_index=0, method="chebyshev_qsvt_walk", chebyshev_degree=8
)

# 3. Package as a composable Cirq Gate on arbitrary wires
sub = tqg.build_matrix_powers_subroutine("hypercube_walk_3d", power=2, source_language="cirq")
circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq.LineQubit.range(sub.num_qubits)))
```

---

## 2. Quickstart: $\mathsf{DQC1}$ Graph Traces, Non-Hermitian SVD Powers & State Action

```python
import tqg

# 1. DQC1 triangle counting on N=6 triangular prism (auto-padded to 8x8): Tr(A^3) = 6 * 2 = 12
tri = tqg.estimate_matrix_power_trace("triangle_prism_6", power=3)
print("Tr(A^3):", tri.diagnostics["estimated_unnormalized_trace_real"])

# 2. Non-Hermitian singular-value power ((A^dagger A)^1)_{00} via Jordan-Wielandt chiral dilation
svd = tqg.estimate_matrix_power(
    "directed_non_hermitian_4",
    power=2,
    problem_type="singular_value_power",
    row_index=0,
    col_index=0,
    method="jordan_wielandt_svd_power",
)

# 3. Prepare normalized state A^2 |01> / ||A^2 |01>|| boosted by BHMT Amplitude Amplification
state_res = tqg.apply_matrix_power("janzing_wocjan_ternary_4", power=2, initial_state="01", amplify=True)
print("Fidelity:", state_res.fidelity_vs_exact, "Success prob:", state_res.post_selection_probability)
```

---

## 3. Synthesis Methods Reference

| `method` | Matrix Class & Target | Complexity Regime | Key References |
| :--- | :--- | :--- | :--- |
| `chebyshev_qsvt_walk` | Hermitian $(A^m)_{ij}$ & $A^m\|v\rangle$ via 1-ancilla GQSP | $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ walk steps | Gilyén et al. [433], CGJ (2019), MW (2024) |
| `janzing_wocjan_qpe` | Simultaneous moments $\{(A^p)_{ij}\}_{p=0}^m$ via unwrapped QPE | $\mathsf{PromiseBQP}$-complete | Janzing & Wocjan [60] |
| `cfree_prep_pauli_lcu` | Hermitian & non-Hermitian $(A^m)_{ij}$ (uncontrolled `PREP`) | Zero `PREP` probe controls | Berry et al. [244], CKS [263] |
| `exact_chebyshev_walk_lcu` | Binary-exponentiated $W^{2^b}$ positive-binomial Chebyshev LCU | Unit Chebyshev $L_1 = 1$ | Childs, Kothari & Somma [263] |
| `block_encoding_power_interferometer` | Direct $m$-fold sequential $(U_A)^m$ block-encoding power | $\mathcal{O}(m)$ queries, general $A$ | Low & Chuang [382], QSVT [433] |
| `fourier_cauchy_lcu` | Central-difference LCU over $e^{-i A t_\ell}$ (+ symbolic $\tau$) | Zero Pauli-index block ancillas | CKS [263], Ge, Tura & Cirac [373] |
| `dqc1_schatten_trace` | Normalized trace $\frac{1}{N}\mathrm{Tr}(A^m)$ & Schatten moments | $\mathsf{DQC1}$-complete | Cade & Montanaro (2018), [527] |
| `jordan_wielandt_svd_power` | Non-Hermitian $((A^\dagger A)^k)_{ij}$ & $(A(A^\dagger A)^k)_{ij}$ | $(n+1)$-qubit chiral dilation | Harrow, Hassidim & Lloyd [104], QSVT [433] |
| `szegedy_random_walk_power` | Reversible Markov walk $P^m$ & mixing $(P^m)_{ij} - (P^m)_{i'j}$ | $\mathsf{BQP}$-complete mixing | Janzing & Wocjan [58] |
| `qae_matrix_power` | Coherent QAE over matrix-power overlap oracle | $\mathcal{O}(1/\epsilon)$ Heisenberg scaling | Brassard, Høyer, Mosca & Tapp [18] |
