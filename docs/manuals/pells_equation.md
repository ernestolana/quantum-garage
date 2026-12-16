# Pell's Equation Manual (`pell_s_equation` / `pells_equation`)

## 1. Mathematical Overview & Quantum Algorithm Zoo Context

Given an $n$-bit positive nonsquare integer $d$ ($2 \le d < 2^n$), **Pell's equation** is the quadratic Diophantine equation:

$$x^2 - d y^2 = 1.$$

Every positive integer solution $(x_k, y_k)$ satisfies $x_k + y_k \sqrt{d} = (x_1 + y_1 \sqrt{d})^k$ ($k \ge 1$), where $(x_1, y_1)$ is the **fundamental solution** minimizing $\varepsilon_1 = x_1 + y_1 \sqrt{d} > 1$. Because the **Pell regulator**

$$R = \ln(x_1 + y_1 \sqrt{d}) = \sum_{j=1}^{k_{\mathrm{Pell}}} \ln\left(\frac{P_j + \sqrt{d}}{Q_{j-1}}\right)$$

can grow as $\mathcal{O}(\sqrt{d}\log d) = \mathcal{O}(2^{n/2} n)$, writing down $(x_1, y_1)$ in standard binary requires $\Theta(e^R)$ bits in the worst case. However, since $R \ge \ln(2 + \sqrt{3}) \approx 1.316958 > 1$, the rounded integer $\lfloor R \rceil$ (and $O(1)$ fractional bits of $R$, paired with a polynomial-size power-product representation) **uniquely identifies $(x_1, y_1)$**.

- **Quantum Speedup (`Superpolynomial`)**: Hallgren `[49]` proved that a quantum computer computes $\lfloor R \rceil$ (and $R$ to $\mathrm{poly}(n)$ bits of precision) in $\mathrm{poly}(n)$ time via **irrational-period Abelian Hidden Subgroup QFT over $\mathbb{R}$** on Shanks' infrastructure of reduced principal ideals in $\mathbb{Z}[\sqrt{d}]$. No polynomial-time classical algorithm is known: Shanks' infrastructure baby-step/giant-step runs in $\widetilde{\mathcal{O}}(d^{1/4}) = 2^{\Omega(n/4)}$ time, while Buchmann's subexponential class-group sieve requires $L_d[1/2, \sqrt{2}]$ time under GRH.
- **Cryptographic & Number-Theoretic Reductions**:
  1. **Breaks the Buchmann–Williams Cryptosystem** [Buchmann & Williams, *CRYPTO '89* (1990)] via polynomial-time regulator and Principal Ideal / infrastructure discrete-logarithm recovery.
  2. **Integer Factoring Reduces to Pell's Equation** [Hallgren `[49]`; Lenstra 2002]: jumping to the half-regulator midpoint $R / 2$ in Shanks' infrastructure of $\mathbb{Z}[\sqrt{k N}]$ yields an involutory ambiguous ideal $I = \overline{I}$ splitting composite $N$.
  3. **Principal Ideal Problem (`PIP`)** [Hallgren `[49]`; Schmidt `[131]`; Biasse & Song `[329]`] and **Negative Pell ($x^2 - d y^2 = -1$) / Maximal-Order Unit Group $\mathcal{O}_{\mathbb{Q}(\sqrt{d})}^\times$** [Hallgren `[50]`; Schmidt & Vollmer `[116]`].

---

## 2. Ten Composable Quantum Synthesis Strategies

| Method | Paradigm & Reference | Output Encoding | Key Advantage |
| :--- | :--- | :--- | :--- |
| `hallgren_irrational_hsp_qft` | Hallgren `[49]`; Jozsa (`quant-ph/0302134`) | `hallgren_irrational_qft` | Canonical $\mathrm{poly}(n)$ irrational-period QFT over $(I_x, b_x)$ + continued-fraction & Shanks giant-step verification |
| `schmidt_compressed_regulator_hsp` | Schmidt `[131]` (`arXiv:0912.4807`) | `hallgren_irrational_qft` | Many-to-one coarse-partitioned infrastructure oracle cutting workspace qubits & Toffoli count |
| `kitaev_infrastructure_eigenstate_qpe` | Kitaev (1995); Hallgren `[49]` | `kitaev_infrastructure_qpe` | Telescoped local baby-step unitary $V_\kappa$ ($V_\kappa^{L_{\mathrm{Pell}}} = e^{2\pi i \kappa R}I$) with clean uncomputed ancillas |
| `principal_ideal_bivariate_hsp` | Hallgren `[49]`; Biasse & Song `[329]` | `principal_ideal_bivariate_qft` | Bivariate $\mathrm{QFT}_{Q_1}^\dagger \otimes \mathrm{QFT}_{Q_2}^\dagger$ certifying principality and recovering $\delta(J) \in [0, R)$ |
| `pell_factoring_ambiguous_midpoint` | Hallgren `[49]`; Lenstra (2002) | `pell_factoring_qft` | Factors composite $N$ via quantum regulator estimation + $R/2$ ambiguous ideal splitting |
| `negative_pell_parity_qpe` | Hallgren `[50]`; Schmidt & Vollmer `[116]` | `negative_pell_parity_qpe` | Norm-sign involution parity QPE deciding $x^2 - d y^2 = -1$ solvability and extracting $(u_1, v_1)$ |
| `archimedean_unit_lattice_gaussian` | Hallgren `[50]`; EHKS14 `[213]` | `hallgren_irrational_qft` | Smooth Discrete-Gaussian log-unit lattice wavepacket suppressing Dirichlet boundary sidelobes |
| `compiled_rd_type_regulator_circuit` | Richaud (1866); Degert (1958) | `compiled_rd_dyadic_phase` | Zero-Toffoli `{H, RZ, CNOT}` dyadic Fourier synthesis across Qiskit, Cirq, PennyLane & Qrisp |
| `dqc1_pell_trace_witness` | Knill & Laflamme (1998) | `dqc1_pell_trace` | One-Clean-Qubit ($\mathsf{DQC1}$) purified hyperbolic Pell unit trace estimator |
| `semiclassical_infrastructure_interferometer` | Griffiths & Niu (1996) | `hadamard_overlap` | 2-qubit Toffoli-free $\cos(\theta R) / \sin(\theta R)$ interferometer supporting `SymPy` differentiation & OpenQASM 3.0 |

---

## 3. Python Library & CLI Quickstart

```python
import tqg

# 1. Exact & high-scale mathematical analysis (including 4096-bit Richaud-Degert!)
ana_61 = tqg.analyze_pells_equation("pell_d61_bhaskara_fermat")
ana_4k = tqg.analyze_pells_equation("rd_plus1_b4096")

# 2. Hallgren [49] irrational-period HSP & Schmidt [131] low-qubit regulator HSP
res_h = tqg.estimate_pells_equation("pell_d13_narayana_odd", method="hallgren_irrational_hsp_qft")
res_s = tqg.estimate_pells_equation("pell_d61_bhaskara_fermat", method="schmidt_compressed_regulator_hsp")

# 3. Negative Pell, Principal Ideal Problem (Buchmann-Williams DLP), and Factoring-via-Pell
res_neg = tqg.estimate_negative_pell("pell_d13_narayana_odd")
res_pip = tqg.estimate_principal_ideal_distance("pip_buchmann_williams_d13")
res_fac = tqg.estimate_pell_factoring("factor_via_pell_77")

# 4. Fault-Tolerant Surface-Code QRE at 2048-bit Buchmann-Williams scale
qre = tqg.estimate_pells_equation_resources("buchmann_williams_2048", method="schmidt_compressed_regulator_hsp")
```

```bash
tqg info pells_equation
tqg launch configs/hallgren_pell_d13_qiskit.yaml
tqg launch configs/pell_richaud_degert_d17_cirq.yaml
tqg bench --algorithm pells_equation
```
