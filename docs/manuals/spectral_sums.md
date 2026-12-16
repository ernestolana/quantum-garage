# Estimating Determinants and Other Spectral Sums Manual (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`)

## 1. Overview & Mathematical Formulation

Given sparse-oracle or block-encoding access to an $N \times N$ ($N = 2^n$) Hermitian matrix $A$ with row sparsity $s = \mathrm{poly}(n)$ and eigenvalues $\lambda_1, \dots, \lambda_N$ (or a general nonsingular / rectangular matrix $B \in \mathbb{C}^{M \times N}$ with singular values $\sigma_1, \dots, \sigma_r$), quantum spectral-sum algorithms estimate

$$S_f(A) = \mathrm{Tr}(f(A)) = \sum_{j=1}^N f(\lambda_j), \qquad \bar{S}_f(A) = \frac{1}{N} \sum_{j=1}^N f(\lambda_j),$$

with **superpolynomial quantum speedups** over classical $\Omega(N s)$ Stochastic Lanczos Quadrature (SLQ) and Chebyshev-Hutchinson trace estimators (`[527, 528]`):

- **Log-Determinant (`log_determinant`)**: For SPD $A \succ 0$, $\ln \det(A) = \mathrm{Tr}(\ln A) = \sum_{j=1}^N \ln \lambda_j$; for general nonsingular $B \in \mathbb{C}^{N \times N}$, $\ln |\det B| = \frac{1}{2}\ln\det(B^\dagger B) = \sum_{j=1}^N \ln \sigma_j(B)$ with determinant phase $\arg \det(B) \equiv \sum_{j=1}^N \arg \mu_j \pmod{2\pi}$.
- **Trace of the Inverse (`trace_inverse`)**: $\mathrm{Tr}(A^{-1}) = \sum_{j=1}^N \lambda_j^{-1}$ (`[527]`, Theorem 3.7), satisfying Jacobi's variational identity $\left.\frac{d}{dt}\ln\det(A + t E)\right|_{t=0} = \mathrm{Tr}(A^{-1} E)$.
- **Von Neumann Entropy (`von_neumann_entropy`)**: For normalized PSD state $\rho = A / \mathrm{Tr}(A)$, $H_{\mathrm{vN}}(\rho) = -\mathrm{Tr}(\rho \ln \rho) = -\sum_{j: p_j > 0} p_j \ln p_j$ (`[527]`, Theorem 3.6; `[528]`).
- **Schatten $p$-Norms (`schatten_p_norm`)**: $\|B\|_p = \left(\sum_{j=1}^r \sigma_j(B)^p\right)^{1/p}$ (`[527]`, Theorems 3.4–3.5).
- **Thermal Partition Trace (`exponential_partition_trace`)**: $Z(\beta) = \mathrm{Tr}(e^{-\beta A}) = \sum_{j=1}^N e^{-\beta \lambda_j}$ (`[528, 307]`).
- **Kirchhoff Graph Spanning Trees & Triangle Counts (`spanning_tree_log_count`, `triangle_count_trace`)**: By Kirchhoff's Matrix-Tree Theorem (`[527]`, Corollaries 4.1–4.3), $\tau(G) = \det(\mathcal{L}_G(0|0)) = \frac{1}{N}\det\!\big(\mathcal{L}_G + \frac{1}{N}\mathbf{1}\mathbf{1}^T\big)$ and $\Delta(G) = \frac{1}{6}\mathrm{Tr}(A_G^3)$.

---

## 2. The 11 Quantum Synthesis Strategies

1. **`glm_quantum_spectral_sampling_qpe`** — *Giovannetti, Lloyd & Maccone (`[528]`) Maximally Mixed QPE Spectral Sampler*:
   Prepares $n$ Bell pairs $|\Phi^+\rangle^{\otimes n}$ purifying $\rho = I_N/N$, applies $m$-bit QPE on $e^{i 2\pi \tilde{A}/\Lambda}$ via sparse Hamiltonian simulation (`[12, 245, 294]`), and coherently transduces $f(\tilde{\lambda}_k)$ onto the probe register in $\mathcal{O}(\kappa s^2 \Delta_f^2 / (|\mu_f|^3 \epsilon^3) \log N)$ gates.
2. **`luongo_shao_qsvt_chebyshev_trace`** — *Luongo & Shao (`[527]`) + Gilyén–Su–Low–Wiebe (`[433]`) QSVT Chebyshev Block-Encoding*:
   Synthesizes Chebyshev polynomial approximations $P_d(A/\alpha) \approx f(A)$ inside a purified block-encoding Hadamard test, achieving $\widetilde{\mathcal{O}}(\alpha \kappa / \epsilon)$ query complexity when paired with QAE.
3. **`mercator_taylor_logdet_lcu`** — *Shifted Mercator Power-Series Block-Encoding LCU (`[527, 244]`)*:
   Centers $A = c(I - B)$ at $c = \frac{1}{2}(\lambda_{\max} + \lambda_{\min})$ so $\|B\|_2 = \frac{\kappa - 1}{\kappa + 1} < 1$, evaluating $\ln \det(A) = N \ln c - \sum_{k=1}^K \frac{1}{k}\mathrm{Tr}(B^k)$.
4. **`schwinger_frullani_heat_kernel_lchs`** — *Schwinger–Frullani Proper-Time Heat-Kernel & Differentiable Pauli Propagator (`[528, 307, 459]`)*:
   Integrates $\ln \det(A) = \int_0^\infty \frac{N e^{-t} - \mathrm{Tr}(e^{-tA})}{t}\,dt$ via Gauss–Laguerre quadrature and supports symbolic `SymPy` characteristic traces $\frac{1}{2^n}\mathrm{Tr}(e^{-i\theta A})$ across Qiskit, Cirq, PennyLane, and Qrisp.
5. **`dqc1_purified_spectral_trace`** — *Knill–Laflamme One-Clean-Qubit ($\mathsf{DQC1}$) Purified Spectral Trace*:
   Encodes $U_{\mathrm{spec}} = \exp(i \arccos(f(A)/\gamma))$ on $1 + 2n$ qubits without block-encoding post-selection ancillas.
6. **`jordan_wielandt_schatten_singular_qsvt`** — *Non-Hermitian & Rectangular Jordan–Wielandt Singular-Value QSVT (`[527, 104, 433]`)*:
   Embeds rectangular/non-Hermitian $B$ into $\mathcal{H}(B) = \bigl(\begin{smallmatrix} 0 & B \\ B^\dagger & 0 \end{smallmatrix}\bigr)$ with eigenvalues $\{\pm \sigma_j\}$, evaluating even QSVT polynomials $\frac{1}{2}f(|\lambda|)$ without squaring $\kappa(B)$.
7. **`kirchhoff_laplacian_minor_logdet`** — *Luongo–Shao (`[527]`, Cor. 4.1–4.3) Kirchhoff Minor & Triangle Estimator*:
   Evaluates grounded Laplacian cofactor minors $\ln \det(\mathcal{L}_G(0|0)) = \ln \tau(G)$ and cubic adjacency traces $\frac{1}{6}\mathrm{Tr}(A_G^3) = \Delta(G)$.
8. **`von_neumann_entropy_chebyshev_qsvt`** — *Luongo–Shao (`[527]`, Thm. 3.6) Von Neumann Entropy QSVT*:
   Applies singularity-smoothed Chebyshev series for $\phi(x) = -x \ln x$ to normalized PSD states $\rho = A / \mathrm{Tr}(A)$.
9. **`walsh_circulant_fourier_logdet`** — *Zero-Toffoli Walsh–Hadamard $H^{\otimes n}$ & Circulant $\mathrm{QFT}_N$ Diagonalizer (`[297]`)*:
   Diagonalizes $\mathbb{Z}_2^n$ Walsh–Hadamard operators using zero Toffolis and periodic Toeplitz matrices via $\mathrm{QFT}_N$.
10. **`coherent_qae_spectral_sum`** — *Luongo–Shao (`[527]`) + Brassard et al. (`[18]`) Coherent Grover-QAE*:
    Boosts spectral-sum amplitude estimation from $\mathcal{O}(\epsilon^{-2})$ Monte Carlo sampling to $\mathcal{O}(\epsilon^{-1})$ Grover queries.
11. **`semiclassical_spectral_sum_interferometer`** — *2-Qubit Zero-Toffoli Differentiable Spectral Interferometer*:
    Synthesizes `{H, CNOT, RZ}` circuits identically across Qiskit, Cirq, PennyLane, and Qrisp with OpenQASM 3.0 export and exact `adjoint` / `parameter_shift` gradients.

---

## 3. Quickstart Python, Multi-SDK & CLI Usage

```python
import sympy as sp
import tqg

# 1. Exact spectral / Kirchhoff / Hadamard / Jacobi certifications & N = 2^50 analytical scaling
ana = tqg.analyze_spectral_sums("luongo_shao_tridiagonal_spd_4")
ana_q50 = tqg.analyze_spectral_sums("hypercube_spd_q50")

# 2. GLM [528] QPE spectral sampling & Luongo-Shao [527] QSVT log-determinant, entropy & spanning trees
res_glm = tqg.estimate_log_determinant("glm_dyadic_spd_4", method="glm_quantum_spectral_sampling_qpe", qpe_precision_bits=3)
res_ls = tqg.estimate_log_determinant("luongo_shao_tridiagonal_spd_4", method="luongo_shao_qsvt_chebyshev_trace")
res_vn = tqg.estimate_von_neumann_entropy("von_neumann_gibbs_density_4")
res_trees = tqg.estimate_spanning_tree_count("kirchhoff_cube_q3_spanning_trees_8")

# 3. Symbolic SymPy differentiation & N = 2^40 Fault-Tolerant Surface-Code QRE
theta = sp.Symbol("theta", real=True)
sub = tqg.build_spectral_sums_subroutine("walsh_hadamard_z2_spd_4", evaluation_angle=theta, quadrature="imag", register_mode="full_register")
val, grad = tqg.value_and_grad(sub, {"ZIIII": 1.0}, {"theta": 0.3}, method="parameter_shift")
qre = tqg.estimate_spectral_sums_resources("hypercube_spd_q40", error_budget=1e-4)
```

```bash
tqg info spectral_sums
tqg launch configs/glm_dyadic_spectral_sums_qiskit.yaml
tqg launch configs/walsh_logdet_spectral_sums_cirq.yaml
tqg bench --algorithm spectral_sums
```

---

## 4. Key References

- **[527]** A. Luongo and C. Shao, *"Quantum algorithms for spectral sums"*, Proc. AAAI 40(29):24178–24188 (2026), `arXiv:2011.06475`.
- **[528]** V. Giovannetti, S. Lloyd, and L. Maccone, *"A quantum algorithm for estimating the determinant"*, `arXiv:2504.11049` (2025).
- **[433]** A. Gilyén, Y. Su, G. H. Low, and N. Wiebe, *"Quantum singular value transformation and beyond"*, STOC 2019, `arXiv:1806.01838`.
- **[12, 245, 294, 382]** D. W. Berry et al. (2007, 2015) and G. H. Low & I. L. Chuang (2017, 2019) — Sparse Hamiltonian simulation & QSP/Qubitization.
- **[18, 104, 244, 263, 297, 307, 566]** Brassard et al. (2002) QAE; Harrow, Hassidim & Lloyd (2009); Berry et al. (2015) LCU; Childs, Kothari & Somma (2017); Wan et al. (2018); Chowdhury & Somma (2017); Apers & de Wolf (2022).
