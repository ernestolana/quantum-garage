# Linear Systems (`linear_systems`) Manual

Comprehensive guide to **The Quantum Garage** (`tqg`) implementation of the Quantum Algorithm Zoo entry **Linear Systems** (`Optimization, Numerics, and Machine Learning`, speedup: **Superpolynomial**).

---

## 1. Mathematical Problem & Speedup Regimes

Given sparse-oracle, block-encoding, or Frobenius row-norm access to an $N \times N$ (or rectangular $M \times N$) matrix $A$ with row sparsity $s$, effective condition number $\kappa = \|A\|_2 \|A^+\|_2$, and state preparation $U_b|0\rangle = |b\rangle$:
- **Solution-State Expectation** (`solution_state_expectation`): Prepare $|x\rangle = \frac{f(A)|b\rangle}{\|f(A)|b\rangle\|_2}$ (default $f(\lambda) = 1/\lambda$) and evaluate $\langle x | M | x \rangle$ (`[104]`).
- **Bilinear Overlap & Quadratic Action** (`bilinear_overlap`): Estimate $\langle c | f(A) | b \rangle$ and $\mathbf{b}^\dagger A^{-1}\mathbf{b}$ without post-selection (`[263, 433]`).
- **Moore–Penrose Least Squares & Regularized Regression** (`least_squares_moore_penrose`): Compute $A^+ \mathbf{b} = \arg\min_{\mathbf{x}} \|A\mathbf{x} - \mathbf{b}\|_2$ on rectangular, non-Hermitian, or rank-deficient matrices via Jordan–Wielandt dilation $\mathcal{H}(A) = \bigl(\begin{smallmatrix}0 & A \\ A^\dagger & 0\end{smallmatrix}\bigr)$ and QSVT singular-value thresholding, or Tikhonov / QSVM ridge $(K + \mu I)^{-1}\mathbf{y}$ (`[169, 251, 338, 433]`).
- **SPAI Preconditioned Scattering** (`preconditioned_spai_scattering`): Construct Clader–Jacobs–Sprouse row-parallel Frobenius-optimal Sparse Approximate Inverse preconditioners $M$ minimizing $\|M A - I\|_F^2$ so $\kappa(M A) \ll \kappa(A)$ (`[249]`).
- **Quantum Logspace ($\mathsf{BQL}$) Resolvent Trace** (`dqc1_resolvent_trace`): Estimate $\frac{1}{N}\mathrm{Tr}(f(A))$ in $\mathcal{O}(\log N)$ space (`[220, 279]`).
- **Aaronson Fine-Print & Low-Rank Dequantization Diagnostics** (`analyze_linear_systems`): Certifies high-rank sparse $\mathsf{BQP}$-complete superpolynomial quantum speedup (`\|A\|_F / \|A\|_2 = \Theta(\sqrt{N})`) vs. low-rank classical $\ell_2$-sampling dequantization (`[246, 421, 644, 677, 678]`).

---

## 2. Synthesis Strategies (11 Engines)

| Method | Scaling & Core Mechanism | Primary References |
| :--- | :--- | :--- |
| `hhl_phase_estimation_inversion` | $\widetilde{\mathcal{O}}(s^2 \kappa^2 \log N / \epsilon)$ signed two's-complement QPE + $R_Y(2\arccos(\gamma/\tilde{\lambda}_k))$ + inverse-QPE clock uncomputation | Harrow, Hassidim & Lloyd `[104]` |
| `vtaa_variable_time_amplification` | $\widetilde{\mathcal{O}}(s \kappa \log^3 \kappa \log N)$ dyadic stopping-time shells + coherent Grover/Oblivious Amplitude Amplification | Ambainis `[138]` |
| `cks_chebyshev_lcu_inversion` | $\mathcal{O}(s \kappa \log(\kappa/\epsilon))$ odd binomial-Chebyshev polynomial LCU $g_{j_0,b}(A/\alpha)$ | Childs, Kothari & Somma `[263]` |
| `qsvt_moore_penrose_pseudoinverse` | $\mathcal{O}(s \kappa \log(\kappa/\epsilon))$ QSVT singular-value threshold + Jordan–Wielandt dilation for general/singular/rectangular $A^+$ | Gilyén, Su, Low & Wiebe `[433]`; Wiebe et al. `[169]` |
| `costa_optimal_discrete_adiabatic` | Strictly optimal $\mathcal{O}(s \kappa \log(1/\epsilon))$ discrete-adiabatic nullspace evolution on $H(s)$ + Chebyshev $\ker H(1)$ filter | Costa, An, Sanders, Su, Babbush & Berry `[494]` |
| `clader_preconditioned_spai` | Row-parallel Frobenius-optimal Sparse Approximate Inverse $(M A)\mathbf{x} = M\mathbf{b}$ compressing $\kappa(A) \to \kappa(M A)$ | Clader, Jacobs & Sprouse `[249]` |
| `wossnig_dense_frobenius_qsve` | $\widetilde{\mathcal{O}}(\kappa \|A\|_F \log N / \epsilon)$ KP-tree Frobenius row-norm $(U_P, U_Q)$ block-encoding | Kerenidis & Prakash `[309]`; Wossnig et al. `[402]` |
| `hadamard_bilinear_interferometer` | Post-selection-free Hadamard block-encoding test for $\mathrm{Re}/\mathrm{Im}\langle c | f(A) | b \rangle$ (supports shots & ZNE) | CKS `[263]`; GSLW `[433]` |
| `circulant_walsh_qft_diagonal_solver` | Zero-Toffoli Walsh–Hadamard $H^{\otimes q}$ ($\mathbb{Z}_2^q$) and $\mathrm{QFT}_N$ Circulant/Toeplitz diagonalizer | Wan et al. `[297]` |
| `dqc1_logspace_resolvent_trace` | $\mathcal{O}(\log N)$-qubit $\mathsf{BQL}$ / $\mathsf{DQC1}$ purified normalized trace $\frac{1}{N}\mathrm{Tr}(f(A))$ | Ta-Shma `[220]`; Fefferman & Lin `[279]` |
| `semiclassical_spectral_interferometer` | 2-qubit `{X, H, RZ, CNOT}` differentiable spectral-action interferometer (`SymPy` OpenQASM 3.0 + `value_and_grad`) | Multi-SDK native (`qiskit`, `cirq`, `pennylane`, `qrisp`) |

---

## 3. Python API Quickstart

```python
import sympy as sp
import tqg

# 1. Exact spectral, Moore-Penrose, SPAI, and high-scale (N = 2^50) dequantization analysis
ana_spai = tqg.analyze_linear_systems("clader_ill_conditioned_spai_4")
ana_q50 = tqg.analyze_linear_systems("walsh_dyadic_q50")

# 2. Solve HPD & indefinite Hermitian systems via HHL [104], CKS [263], and Costa Optimal Adiabatic [494]
res_hhl = tqg.estimate_linear_systems("hhl_dyadic_spd_4", method="hhl_phase_estimation_inversion", hhl_clock_qubits=3)
res_costa = tqg.estimate_linear_systems("cks_indefinite_sparse_4", method="costa_optimal_discrete_adiabatic")

# 3. Rectangular Moore-Penrose least squares [169, 433] & SPAI preconditioning [249]
res_ls = tqg.estimate_moore_penrose_least_squares("overdetermined_least_squares_4x2")
res_prec = tqg.estimate_preconditioned_linear_system("clader_ill_conditioned_spai_4")

# 4. Symbolic SymPy differentiation (Adjoint == Parameter-Shift) across Qiskit, Cirq, PennyLane & Qrisp
theta = sp.Symbol("theta", real=True)
sub_sym = tqg.build_linear_systems_subroutine(
    "hhl_dyadic_spd_4",
    method="semiclassical_spectral_interferometer",
    evaluation_angle=theta,
    source_language="pennylane",
)
val, grad = tqg.value_and_grad(sub_sym, tqg.PauliHamiltonian.from_any({"ZI": 1.0}), {"theta": 0.6}, method="parameter_shift")

# 5. Fault-Tolerant Surface-Code QRE at N = 2^30 unknowns
qre = tqg.estimate_linear_systems_resources("fem_well_conditioned_q30", method="costa_optimal_discrete_adiabatic")
```
