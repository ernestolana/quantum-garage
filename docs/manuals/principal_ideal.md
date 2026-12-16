# Principal Ideal Manual (`principal_ideal`)

**Quantum Algorithm Zoo Category**: *Algebraic and Number Theoretic Algorithms* — **Superpolynomial Speedup**

Given an $n$-bit nonsquare integer $d$ and an invertible ideal $I = Q\mathbb{Z} + (P + \sqrt{d})\mathbb{Z}$ of the quadratic order $\mathbb{Z}[\sqrt{d}]$ (or a fractional/integral ideal of a number field $K / \mathbb{Q}$ of arbitrary degree $m = [K : \mathbb{Q}]$), the **Principal Ideal Problem (`PIP`)** asks whether there exists $\alpha \in K^\times$ such that $I = \alpha \mathcal{O}$ and, when principal, computes the **unique rounded log-generator** $\lfloor \ln \alpha \rceil = \lfloor \ln \alpha + \frac{1}{2} \rfloor$. Even when $\alpha = u + v\sqrt{d}$ has $2^{\Theta(n)}$ digits and cannot be written down in standard binary in polynomial time, $\lfloor \ln \alpha \rceil$ uniquely identifies $\alpha$ modulo unit multiplication because $R_{\mathrm{Pell}}(d) > 1.3169 > 1$ for all nonsquare $d \ge 2$. Moreover, $\mathrm{Factoring} \le_P \mathrm{Pell} \le_P \mathrm{PIP}$.

---

## 1. Ten Composable Synthesis Strategies

| Method | Paradigm & Primary References | Key Capability |
| :--- | :--- | :--- |
| `hallgren_bivariate_pip_hsp` | Hallgren (`[49]`, *STOC '02* / *J. ACM* '07); Jozsa (`arXiv:quant-ph/0302134`) | Bivariate $(\mathrm{QFT}_{Q_1}^\dagger \otimes \mathrm{QFT}_{Q_2}^\dagger)$ over Shanks' infrastructure $(I_{x_1 \Delta} \star I^{x_2}, b_{x_1, x_2})$ deciding principality and recovering $\lfloor \ln \alpha \rceil$ |
| `schmidt_reduced_form_pip` | Schmidt (`[131]`, `arXiv:0912.4807`); Schmidt & Vollmer (`[116]`) | Many-to-one coarse reduced-form PIP omitting micro-offset bins to cut at least $2\log_2 \Delta$ logical qubits |
| `kitaev_shift_eigenstate_pip_qpe` | Kitaev (1995); Hallgren (`[49]`) | Telescoped cycle-translation QPE with exact clean-ancilla uncomputation $|\chi_0\rangle \mapsto |0\rangle^{\otimes n_s}$ |
| `biasse_song_s_unit_pip` | Biasse & Song (`[329]`, *SODA '16*); EHKS (`[213]`); Hallgren (`[50]`) | Arbitrary-degree number-field $S$-unit continuous-discrete HSP + integer Hermite Normal Form (`HNF`) membership |
| `cyclotomic_short_generator_pip` | Cramer, Ducas, Peikert & Regev (*EUROCRYPT '16*, `arXiv:1511.04845`); Biasse & Song (`[329]`) | Quantum Archimedean log-embedding QFT + cyclotomic log-unit lattice Babai CVP recovering short generators $g \in \mathbb{Z}[\zeta_m]$ |
| `pell_and_factoring_via_pip` | Hallgren (`[49]`); Quantum Algorithm Zoo | Explicit two-step hardness reduction $\mathrm{Factoring}(N) \le_P \mathrm{Pell}(N) \le_P \mathrm{PIP}(\mathbb{Z}[\sqrt{N}], J)$ |
| `imaginary_quadratic_class_hsp` | Gauss (1801); Biasse & Song (`[329]`) | Finite Abelian class-group HSP for $d < 0$ certifying $\mathrm{ord}_{\mathrm{Cl}}(I)$ and Cornacchia norm generators $u^2 + |d|v^2 = Q$ |
| `compiled_dyadic_generator_circuit` | Zero-Toffoli Dyadic Synthesis | Gate-for-gate identical `{X, H, RZ, CNOT}` principality-flagged dyadic circuits across Qiskit, Cirq, PennyLane, and Qrisp |
| `dqc1_ideal_norm_trace_witness` | Knill & Laflamme (1998) | One-Clean-Qubit ($\mathsf{DQC1}$) purified ideal-norm & generator trace estimator |
| `semiclassical_pip_phase_interferometer` | Griffiths & Niu (1996) | 2-qubit Toffoli-free interferometer measuring $\cos(\theta \ln \alpha)$ / $\sin(\theta \ln \alpha)$ with symbolic `SymPy` differentiation |

---

## 2. Python Library Quickstart

```python
import tqg

# 1. Exact algebraic-number-theoretic & complexity analysis (real quadratic, cubic, cyclotomic, or 4096-bit RD)
ana = tqg.analyze_principal_ideal("pip_d13_principal_gen")
ana_4k = tqg.analyze_principal_ideal("pip_rd_b4096")

# 2. Hallgren [49] vs Schmidt [131] real-quadratic Principal Ideal execution
res_p = tqg.estimate_principal_ideal("pip_d61_exponential_challenge", method="schmidt_reduced_form_pip")
res_np = tqg.estimate_principal_ideal("pip_d10_nonprincipal_ramified", method="hallgren_bivariate_pip_hsp")

# 3. Biasse-Song [329] arbitrary-degree number-field S-unit PIP & Cyclotomic Short PIP
res_deg3 = tqg.estimate_arbitrary_degree_pip("biasse_song_cubic_q_cbrt2")
res_spip = tqg.estimate_cyclotomic_short_generator("cyclotomic_q_zeta7_rank2_pip")

# 4. Multi-SDK compilation & Fault-Tolerant Surface-Code QRE
sub_cirq = tqg.build_principal_ideal_subroutine("pip_d17_dyadic_principal", source_language="cirq")
qre_2k = tqg.estimate_principal_ideal_resources("schmidt_pip_2048", method="schmidt_reduced_form_pip")
```
