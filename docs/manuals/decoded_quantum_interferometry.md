# Optimization by Decoded Quantum Interferometry (`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`)

**Quantum Algorithm Zoo Category**: *Optimization, Numerics, and Machine Learning*  
**Speedup**: *Superpolynomial*  
**Native Engines**: `qiskit`, `cirq`, `pennylane`, `qrisp`

---

## 1. Mathematical Overview

**Decoded Quantum Interferometry (DQI)**, introduced by Jordan, Shutty, Wootters, Zalcman, Schmidhuber, King, Isakov, Khattar & Babbush `[453]` (*Nature* 646:831–836, 2025; `arXiv:2408.08292`), reduces combinatorial and algebraic optimization problems over finite fields $\mathbb{F}_p$ to classical **syndrome decoding** of the dual linear code $C^\perp = \{\mathbf{y} \in \mathbb{F}_p^m : B^T \mathbf{y} \equiv \mathbf{0} \pmod p\}$ via Quantum Fourier Transforms.

Given $B \in \mathbb{F}_p^{m \times n}$ ($m > n$) and acceptance subsets $F_1, \dots, F_m \subset \mathbb{F}_p$ of size $|F_i| = r$ ($1 \le r < p$), **Max-LINSAT** seeks $\mathbf{x} \in \mathbb{F}_p^n$ maximizing $s(\mathbf{x}) = |\{i \in \{1,\dots,m\} : (B\mathbf{x})_i \in F_i\}|$. DQI prepares the Krawtchouk-weighted quantum state:

$$|P(\mathbf{w})\rangle = \sum_{k=0}^\ell w_k |P^{(k)}\rangle = \frac{1}{p^{n/2}} \sum_{\mathbf{x} \in \mathbb{F}_p^n} \left(\sum_{k=0}^\ell w_k \binom{m}{k}^{-1/2} P^{(k)}(s(\mathbf{x}); m, p, r)\right) |\mathbf{x}\rangle$$

by:
1. Preparing the weighted Fourier-Dicke error shell superposition $\sum_{k=0}^\ell w_k |\tilde{P}^{(k)}\rangle_{\mathrm{err}}$;
2. Computing the syndrome $\mathbf{s} = B^T \mathbf{y} \bmod p$ reversibly into the $n$-symbol solution register;
3. Coherently uncomputing the error register $|\mathbf{y} - \mathcal{D}(\mathbf{s})\rangle \mapsto |\mathbf{0}\rangle$ via a classical reversible decoder $\mathcal{D}$ for $C^\perp$ (exact whenever $2\ell < d(C^\perp)$);
4. Applying $\mathrm{QFT}_{\mathbb{F}_p}^{\otimes n}$ (`H^{\otimes n}` for $p = 2$) to interfere syndrome amplitudes onto high-satisfaction solutions $\mathbf{x}$.

### Tridiagonal Krawtchouk/Jacobi Matrix & Semicircle Theorem (`[453]` Theorem 4.1)

Whenever $2\ell + 1 < d(C^\perp)$, the expected fraction of satisfied constraints is governed **exactly** by the principal eigenvalue $\lambda_{\max}(A^{(m, \ell, p, r)})$ of the $(\ell + 1) \times (\ell + 1)$ symmetric tridiagonal Jacobi matrix with diagonal $A_{k,k} = k\frac{p - 2r}{\sqrt{r(p-r)}}$ and off-diagonal $A_{k, k+1} = \sqrt{(k+1)(m-k)}$, converging as $m \to \infty$ (for $\ell / m \le 1 - r/p$) to the **semicircle law**:

$$\lim_{m \to \infty} \frac{\langle s \rangle}{m} = \left(\sqrt{\frac{\ell}{m}\left(1 - \frac{r}{p}\right)} + \sqrt{\frac{r}{p}\left(1 - \frac{\ell}{m}\right)}\right)^2.$$

For **Optimal Polynomial Intersection (`OPI`)** over $\mathbb{F}_p$, $B$ is a Vandermonde generator of a $[m, n, m-n+1]_p$ Reed–Solomon code whose dual $C^\perp$ has distance $d(C^\perp) = n + 1$, efficiently decodable up to $\ell_{\mathrm{BW}} = \lfloor n/2 \rfloor$ via Berlekamp–Welch — outperforming Prange ISD and Guruswami–Sudan list decoding in polynomial time when $n/m < r/p$.

---

## 2. Synthesis Strategies (10 Concrete Engines)

| Strategy (`method`) | Primary References | Core Mechanism |
|---|---|---|
| `dqi_max_xorsat_qft` | Jordan et al. `[453]` | Binary Max-XORSAT Dicke shells + `CNOT` syndrome + reversible syndrome lookup + $H^{\otimes n}$ |
| `dqi_reed_solomon_opi` | Jordan et al. `[453]` | $\mathbb{F}_p$ Optimal Polynomial Intersection via Reed–Solomon Berlekamp–Welch decoding + $\mathrm{QFT}_p^{\otimes n}$ |
| `chailloux_tillich_soft_decoder_dqi` | Chailloux & Tillich `[534, 548–551]`, Regev `[78, 5]` | Koetter–Vardy soft-decision / Johnson-radius decoding $\ell_{\mathrm{soft}} = \lfloor m(1 - \sqrt{1 - n/m}) \rfloor$ |
| `dqi_ldpc_belief_propagation` | Jordan et al. `[453]` | Sparse LDPC Max-$k$-XORSAT with iterative log-LLR sum-product Tanner-graph Belief Propagation |
| `gu_jordan_algebraic_geometry_dqi` | Gu & Jordan `[547]` | Hermitian curve $\mathcal{H}_q : x^{q+1} = y^q + y$ over $\mathbb{F}_{q^2}$ (`HOPI`), reducing symbol qubit overhead |
| `parekh_maxcut_cycle_dqi` | Parekh `[545]` | Graph MaxCut via cycle-space decoding ($d^\perp = \mathrm{girth}(G)$) + classical FPT cycle-rank certification |
| `hamiltonian_dqi_pauli_gibbs` | Schmidhuber et al. `[546, 454]` | Non-commuting signed Pauli Hamiltonian Gibbs/low-energy state preparation via Choi–Bell symplectic decoding |
| `yamakawa_zhandry_full_rank_dqi` | Yamakawa & Zhandry `[455]` | Full-satisfaction planted regime ($\ell \ge m(1 - r/p)$) concentrating amplitude on $s(\mathbf{x}) = m$ |
| `coherent_qae_dqi_satisfaction` | Brassard et al. `[18]`, JSW `[453]` | Coherent Grover Quantum Amplitude Estimation achieving $\mathcal{O}(1/\epsilon)$ satisfaction precision |
| `semiclassical_dqi_jacobi_interferometer` | JSW `[453]` | 2-qubit zero-Toffoli differentiable `{H, CNOT, RZ}` Jacobi interferometer across all 4 SDKs |

---

## 3. Python API & CLI Usage

```python
import sympy as sp
import tqg

# 1. Exact & Cryptographic-Scale Analytical Certification (F_65537 Reed-Solomon OPI)
report = tqg.analyze_decoded_quantum_interferometry("opi_reed_solomon_f65537_m65536")

# 2. Multi-SDK Execution (Qiskit, Cirq, PennyLane, Qrisp)
res_xor = tqg.solve_dqi_max_xorsat("max_xorsat_parity_4x3", source_language="cirq", target_language="cirq")
res_opi = tqg.estimate_dqi_polynomial_intersection("reed_solomon_opi_f5_4x3")
res_soft = tqg.estimate_dqi_soft_decoded_opi("reed_solomon_opi_f3_3x2")
res_hdqi = tqg.estimate_hamiltonian_dqi_gibbs("hamiltonian_dqi_tfim_3")

# 3. Symbolic Krawtchouk Angle Differentiation & Surface-Code QRE
theta = sp.Symbol("theta", real=True)
sub = tqg.build_decoded_quantum_interferometry_subroutine(
    "max_xorsat_parity_4x3",
    weight_angle=theta,
    register_mode="full_register",
    source_language="pennylane",
)
qre = tqg.estimate_decoded_quantum_interferometry_resources("opi_reed_solomon_f65537_m65536")
```

```powershell
tqg info decoded_quantum_interferometry
tqg launch configs/jsw_dqi_max_xorsat_cirq.yaml
tqg launch configs/jsw_reed_solomon_opi_f5_qiskit.yaml
tqg bench --algorithm decoded_quantum_interferometry
```
