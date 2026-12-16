# Zeta Functions Manual (`zeta_functions`)

**Quantum Algorithm Zoo Category**: Approximation and Simulation Algorithms  
**Speedup Class**: Superpolynomial in $(\log p, g)$ (`[64]`, `[87]`)  
**Native SDK Engines**: Qiskit, Google Cirq, PennyLane, Qrisp

---

## 1. Mathematical Overview

Let $C$ be a smooth projective geometrically irreducible algebraic curve of genus $g$ over a finite field $\mathbb{F}_q$ ($q = p^a$; for a smooth plane curve $f(x, y) = 0$ of degree $d$, $g = \frac{1}{2}(d-1)(d-2)$). Letting $N_r = |C(\mathbb{F}_{q^r})|$ denote the number of projective solutions over $\mathbb{F}_{q^r}$, the **Hasse–Weil zeta function** is

$$
Z_C(T) = \exp\!\left(\sum_{r=1}^{\infty} \frac{N_r}{r} T^r\right) = \frac{Q_C(T)}{(1 - T)(1 - qT)},
$$

where $Q_C(T) = 1 + a_1 T + \dots + a_{2g} T^{2g} \in \mathbb{Z}[T]$ satisfies:
- **Poincaré Functional Duality**: $Q_C(T) = q^g T^{2g} Q_C(1/(qT))$, i.e., $a_{2g-k} = q^{g-k} a_k$.
- **Weil's Riemann Hypothesis**: $Q_C(T) = \prod_{j=1}^{2g} (1 - \alpha_j T)$ with $|\alpha_j| = \sqrt{q}$, placing all zeros of $\zeta_C(s) = Z_C(q^{-s})$ on the critical line $\mathrm{Re}(s) = \frac{1}{2}$ and enforcing the **Hasse–Weil bound** $|N_r - (q^r + 1)| \le 2 g q^{r/2}$.
- **Kedlaya's Theorem (`[64]`, `arXiv:math/0411623`)**: Quantum Abelian Hidden Subgroup / QFT period-finding on the divisor class group $\mathrm{Jac}(C)(\mathbb{F}_{q^r})$ determines the cyclic resultants $R_r = |\mathrm{Jac}(C)(\mathbb{F}_{q^r})| = \prod_{j=1}^{2g}(1 - \alpha_j^r)$ and reconstructs $Q_C(T)$ in $\mathrm{poly}(\log p, r, g)$ time.
- **van Dam's Gauss/Jacobi & Spectral Zeta Framework (`[87]`, `arXiv:quant-ph/0405081`)**: Evaluates Fermat / diagonal hypersurface zeta functions via $\mathrm{poly}(\log q)$ quantum Gauss & Jacobi sums (`[109]`), probes normalized unitary Frobenius operators $U_{\mathrm{Frob}} = q^{-1/2}\mathrm{Frob}_q$, and evaluates critical-line Riemann $\zeta(s)$ / Dirichlet $\eta(s)$ Primon evolutions.

---

## 2. Synthesis Strategies (`method`)

| Method | Paradigm | Key Properties |
| :--- | :--- | :--- |
| `kedlaya_jacobian_hsp` | Abelian HSP / QFT on $\mathrm{Jac}(C)(\mathbb{F}_{q^r})$ | Recovers invariant factors, $R_r = |\mathrm{Jac}|$, and $Q_C(T)$ via Fried cyclic resultants (`[64]`). |
| `frobenius_unitary_interferometer` | Zero-Toffoli Walsh–Pauli Frobenius | $2 + \lceil\log_2 g\rceil$ qubits, pure `CNOT + RZ` parity gadgets, symbolic `SymPy` gradients (`[87]`). |
| `dqc1_frobenius_trace` | One-Clean-Qubit Purified Trace | Evaluates $\frac{1}{2g}\mathrm{Tr}(U_{\mathrm{Frob}}^r)$ on purified cohomology bath with zero spectator leakage. |
| `frobenius_eigenphase_qpe` | Uncontrolled Cohomology QPE | Samples $\pm\theta_j / (2\pi)$ simultaneously in one shot to decode $s_r$ and $N_r$. |
| `fermat_gauss_jacobi_sum` | Quantum Gauss & Jacobi Sums | Exact $(d-1)(d-2) = 2g$ character-pair Jacobi phases for $c_0 X_0^d + c_1 X_1^d + c_2 X_2^d = 0$ (`[87, 109]`). |
| `additive_character_point_count` | Orthogonal Character Interferometer | Evaluates $\frac{1}{q}\sum_{z,x,y}\omega_p^{\mathrm{Tr}(zf(x,y))} = N_{\mathrm{aff}}(f; \mathbb{F}_q)$ directly. |
| `point_counting_qae` | Sine-Windowed Grover-QAE | Quadratic speedup $O(1/2^m)$ coherent projective solution counting (`[18]`). |
| `zeta_resolvent_lcu` | Hasse–Weil $Q_C(T)$ Block-Encoding | Evaluates $Q_C(T)$ and $Z_C(T)$ at arbitrary complex $T \in \mathbb{C}$. |
| `riemann_dirichlet_eta_lcu` | Borwein Primon Critical-Line LCU | Certifies Riemann $\zeta(\frac{1}{2} + it)$ to $<10^{-14}$ on 6 qubits (`truncation_qubits=5`). |
| `ihara_graph_zeta_walk` | Hashimoto Edge-Walk Interferometer | Evaluates $\mathrm{Tr}(B_G^r)$, $Z_G(u)$, and Ramanujan Graph Riemann Hypothesis status. |

---

## 3. Python Quickstart

```python
import sympy as sp
import tqg
from tqg.languages.pennylane_plugin import compute_observable_gradients

# 1. Exact algebraic & Kedlaya-Fried cyclic resultant analysis
analysis = tqg.analyze_zeta_function("hyperelliptic_g2_f3")
print(analysis["weil_l_polynomial"], analysis["jacobian_cyclic_resultants"])

# 2. Kedlaya Jacobian HSP & Cirq Walsh-Pauli Frobenius point counting
ked_res = tqg.estimate_curve_zeta("hyperelliptic_g2_f3", method="kedlaya_jacobian_hsp")
frob_res = tqg.estimate_curve_zeta("twisted_fermat_quartic_f5", extension_r=2, target_language="cirq")

# 3. Certify first nontrivial Riemann zero s_1 = 1/2 + 14.13472514i on 6 qubits
riem_res = tqg.estimate_riemann_zeta("riemann_critical_first_zero")

# 4. Differentiable PennyLane subroutine with exact Parameter-Shift gradient
theta = sp.Symbol("theta", real=True)
sub_pl = tqg.build_zeta_function_subroutine(
    "elliptic_f5_weierstrass",
    evaluation_angle=theta,
    source_language="pennylane",
)
grads = compute_observable_gradients(sub_pl, {"theta": 0.7}, {"Z": 1.0})

# 5. Fault-Tolerant QRE for a genus-50 curve over a 256-bit cryptographic prime
qre = tqg.estimate_zeta_function_resources(field_p=2**256 - 189, genus=50, method="kedlaya_jacobian_hsp")
```
