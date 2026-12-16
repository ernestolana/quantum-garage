# Matrix Elements and Multiplicity Coefficients of Group Representations Manual (`group_representations`)

**Quantum Algorithm Zoo Canonical Slug**: `matrix_elements_and_multiplicity_coefficients_of_group_representations`  
**Quantum Algorithm Zoo Category**: Algebraic and Number Theoretic Algorithms  
**Speedup Class**: Superpolynomial (`[106, 196, 197, 460, 515, 516]`)  
**Native SDK Engines**: Qiskit, Google Cirq, PennyLane, Qrisp

---

## 1. Mathematical Overview

All unitary representations of finite groups and compact Lie groups decompose into direct sums of irreducible representations (**irreps**). Conjugating the regular representation $L(g)|h\rangle = |g h\rangle$ by the group's Quantum Fourier Transform yields $\bigoplus_\lambda (\rho_\lambda(g) \otimes I_{d_\lambda})$ (`[196]`), while on tensor space $(\mathbb{C}^d)^{\otimes k}$, **Schur–Weyl duality** via the Quantum Schur Transform decouples $U^{\otimes k}$ and $S_k$ simultaneously (`[197]`):

$$
U_{\mathrm{Schur}}\,(U^{\otimes k} \cdot P_\pi)\,U_{\mathrm{Schur}}^\dagger = \bigoplus_{\lambda \vdash_d k} Q_\lambda(U) \otimes \rho_\lambda(\pi).
$$

- **Worst-Case Superpolynomial Matrix-Element Speedups (`[106]`, `arXiv:0811.0562`)**: Direct synthesis of Young's orthogonal Coxeter generators $\rho_\lambda(s_r)$ on $\lceil \log_2 d_\lambda \rceil$ qubits ($S_n$), bipartite SYT-transpose Clifford splittings $\rho_\lambda|_{A_n} \cong \rho_\lambda^+ \oplus \rho_\lambda^-$ ($A_n$), Gelfand–Tsetlin patterns ($U(d), SU(d)$), nearest-neighbor Majorana Givens networks ($SO(2m) / \mathrm{Spin}(2m)$), and particle-conserving Clements matchgates ($\Lambda^k U(d)$) approximates individual unitary matrix elements to additive error $\epsilon$ in $\mathrm{poly}(n, 1/\epsilon)$ time even when $d_\lambda \sim \sqrt{n!}$ or $2^{m-1}$ is exponentially large.
- **Kronecker, Littlewood–Richardson, Kostka, Plethysm & Row-Sum Multiplicities (`[460, 516, 515]`)**: Given parent irrep $\alpha$ of $G$ and target irrep $\beta$ of $H \le G$, Generalized Phase Estimation (GPE) over commuting Jucys–Murphy or subgroup projectors measures acceptance probability $p = \frac{d_\beta \cdot \mathrm{mult}(\beta, \alpha\downarrow_H^G)}{d_\alpha}$, approximating normalized Kronecker coefficients $\tilde{g}_{\lambda\mu\nu}$ (`[460]`), Kostka $K_{\lambda\mu}$ ($H = S_\mu$), Littlewood–Richardson $c^\lambda_{\mu\nu}$ ($H = S_m \times S_k$), Plethysm $a^\nu_{\lambda[\mu]}$ ($H = S_b \wr S_a$, `[516]`), and Burnside character row sums $R_\lambda = \sum_{\mu \vdash n}\chi^\lambda(C_\mu) \ge 0$ (`[460]`), while tracking Greta Panova's polynomial-time classical bounds (`[515]`).

---

## 2. Synthesis Strategies (`method`)

| Method | Paradigm | Key Properties |
| :--- | :--- | :--- |
| `young_yamanouchi_direct` | Direct Young–Yamanouchi Coxeter Synthesis | $\lceil\log_2 d_\lambda\rceil$ qubits, zero-Toffoli `CZ + CRY` for 2D irreps, symbolic `SymPy` flows (`[106]`). |
| `beals_symmetric_qft` | Beals $\mathrm{QFT}_{S_n}$ Regular Conjugation | Conjugates $L(\pi)|g\rangle = |\pi g\rangle$ into $\bigoplus_\lambda \rho_\lambda(\pi) \otimes I_{d_\lambda}$ (`[196]`). |
| `alternating_clifford_split` | $A_n$ Self-Conjugate Clifford Splitting | Bipartite SYT-transpose intertwiner $J_\lambda$ splitting $\lambda = \lambda'$ into $\rho_\lambda^\pm$ (`[106]`). |
| `schur_weyl_transform` | Bacon–Chuang–Harrow Quantum Schur Transform | Decouples $U^{\otimes k}$ on $(\mathbb{C}^d)^{\otimes k}$ into $Q_\lambda(U) \otimes I_{d_\lambda}$ (`[197]`). |
| `gelfand_tsetlin_lie_direct` | Direct Gelfand–Tsetlin Compact Lie Irrep | Evaluates $Q_\lambda(U)_{q,q'}$ on $\lceil\log_2 m_\lambda^d\rceil$ qubits without $S_k$ multiplicity ancillas (`[106]`). |
| `spinor_majorana_pauli_network` | Zero-Toffoli $\mathrm{Spin}(2m)$ Majorana Givens | Nearest-neighbor $Z_q$ & $X_q X_{q+1}$ Pauli rotations, native Qiskit/Cirq/PennyLane/Qrisp + gradients (`[106]`). |
| `fermionic_givens_exterior` | Clements Fermionic Matchgates ($\Lambda^k U$) | Evaluates Slater determinants $\det(U_{I, J})$ on weight-$k$ Fock states (`[106]`). |
| `kronecker_jucys_murphy_gpe` | Commuting Jucys–Murphy Isotypic GPE | Samples $p(\tau) = \frac{d_\tau g_{\lambda\mu\tau}}{d_\lambda d_\mu}$ across all $\tau \vdash n$ simultaneously (`[460]`). |
| `subgroup_multiplicity_gpe` | Larocca–Havlíček Subgroup / Wreath GPE | Evaluates Kostka, Littlewood–Richardson, Plethysm, Kronecker & Character Row Sums (`[516, 460]`). |
| `multiplicity_qae` | Sine-Tapered Grover-QAE Witness Counting | Quadratic $\mathcal{O}(1/2^m)$ speedup over QMA witness space (`[18, 460]`). |

---

## 3. Python Quickstart

```python
import sympy as sp
import tqg

# 1. Approximate S_4 hook (3,1) & Cirq zero-Toffoli SO(4) chiral spinor matrix elements
s4_res = tqg.estimate_irrep_matrix_element("s4_hook_3_1", method="young_yamanouchi_direct")
so4_res = tqg.estimate_irrep_matrix_element("so4_chiral_spinor_plus", target_language="cirq")

# 2. Estimate higher-multiplicity S_5 Kronecker g((3,2),(3,1,1),(3,1,1)) = 2 & S_6 LR c = 2
kron_res = tqg.estimate_kronecker_coefficient("kronecker_s5_mult2_32_311_311")
lr_res = tqg.estimate_multiplicity_coefficient("littlewood_richardson_s6_mult2_321_21_21")

# 3. Symbolic SymPy Lie-flow OpenQASM 3.0 export & PennyLane Parameter-Shift gradients
from tqg.languages.pennylane_plugin import compute_observable_gradients

sub_sym = tqg.build_group_representation_subroutine(
    "so4_chiral_spinor_plus",
    evaluation_angle=sp.Symbol("theta", real=True),
    symbolic_parameters=True,
    source_language="pennylane",
)
grads = compute_observable_gradients(sub_sym, {"theta": 0.6}, {"Z": 1.0}, method="parameter_shift")
```
