# Algebraically Structured Lattice Problems (`structured_lattices`) Manual

## 1. Mathematical Foundation

Let $K = \mathbb{Q}(\theta) \cong \mathbb{Q}[x]/(f(x))$ be a number field of degree $n = r_1 + 2 r_2$ with ring of integers $\mathcal{O}_K$, field discriminant $\Delta_K$, and Dirichlet unit rank $r = r_1 + r_2 - 1$. Under the **canonical Minkowski embedding** $\sigma : K \to \mathbb{C}^n$, passing to real coordinates $\psi(\alpha) = (\sigma_1(\alpha), \dots, \sigma_{r_1}(\alpha), \sqrt{2}\operatorname{Re}\sigma_{r_1+1}(\alpha), \sqrt{2}\operatorname{Im}\sigma_{r_1+1}(\alpha), \dots) \in \mathbb{R}^n$ preserves Euclidean norms isometrically ($\|\psi(\alpha)\|_2 = \|\sigma(\alpha)\|_2 = \sqrt{\mathrm{Tr}_{K/\mathbb{Q}}(\alpha\overline{\alpha})}$).

Every nonzero ideal $\mathfrak{I} \subseteq \mathcal{O}_K$ embeds as a full-rank **ideal lattice** $\psi(\mathfrak{I}) \subseteq \mathbb{R}^n$ (the rank-$1$ case of rank-$k$ $\mathcal{O}_K$-**module lattices** $\psi^{\oplus k}(M) \subseteq \mathbb{R}^{k n}$) with exact covolume and shortest-vector bounds:

$$\det(\psi(\mathfrak{I})) = N(\mathfrak{I})\sqrt{|\Delta_K|}, \qquad \sqrt{n}\,N(\mathfrak{I})^{1/n} \le \lambda_1(\psi(\mathfrak{I})) \le \sqrt{n}\left(\frac{2}{\pi}\right)^{r_2/n} |\Delta_K|^{1/(2n)} N(\mathfrak{I})^{1/n}.$$

Under the trace-zero Archimedean logarithmic map $\mathrm{Log}_0 : K^\times \to H_0 \subseteq \mathbb{R}^{r_1+r_2}$, units $u \in \mathcal{O}_K^\times$ form the log-unit lattice $\Lambda_{\mathrm{unit}} = \mathrm{Log}_0(\mathcal{O}_K^\times)$ of rank $r$, and roots of unity $\pm\zeta_m^j$ act as exact Euclidean isometries ($\|\psi(\pm\zeta_m^j g)\|_2 = \|\psi(g)\|_2$).

## 2. Quantum Algorithms & Synthesis Methods

1. **Cramer–Ducas–Peikert–Regev Cyclotomic Short-Generator HSP (`cdpr_cyclotomic_short_generator_hsp`, `[596, 329]`)**:
   Combines Biasse & Song's continuous-discrete Abelian HSP principal-ideal / $S$-unit solver with Babai nearest-plane CVP decoding on the nearly orthogonal cyclotomic log-unit lattice $\Lambda_{\mathrm{cyc}}$ to recover short hidden generators $g$ from scrambled generators $\alpha = g u$ and achieve quantum polynomial-time $\exp(\widetilde{\mathcal{O}}(\sqrt{n}))$-Approx-SVP in prime-power cyclotomic rings.
2. **Cramer–Ducas–Wesolowski Stickelberger Ideal-SVP HSP (`cdw_stickelberger_ideal_svp_hsp`, `[597, 599]`)**:
   Extends $\exp(\widetilde{\mathcal{O}}(\sqrt{n}))$-Approx-SVP to arbitrary ideals and composite cyclotomic conductors $m$ by sampling class-group relations via quantum Abelian HSP and reducing modulo short generators $\theta_c = \sum_{\gcd(a,m)=1}\lfloor c a/m\rfloor\tau_a^{-1} \in \mathbb{Z}[G]$ of the Stickelberger ideal $\mathcal{S}_m$, incorporating Ducas–Plançon–Wesolowski `[599]` concrete shortness refinements.
3. **Biasse–Song Arbitrary-Degree $S$-Unit Lattice HSP (`biasse_song_s_unit_lattice_hsp`, `[329]`)**:
   Samples the combined prime-ideal $S$-valuation and Archimedean log-unit relation lattice $\Lambda_S^\perp$ in $\mathrm{poly}(n, \log|\Delta_K|, \log N(\mathfrak{I}))$ quantum time.
4. **Pellet-Mary–Hanrot–Stehlé Preprocessed Ideal-SVP QPE (`phs_preprocessed_ideal_svp_qpe`, `[598]`)**:
   Uses field-dependent log-$S$-unit relation-lattice preprocessing to achieve continuous quantum/classical time-approximation tradeoffs across arbitrary number fields.
5. **Bernard–Roux-Langlois Twisted-PHS Product-Formula QPE (`twisted_phs_product_formula_qpe`, `[600]`)**:
   Embeds Archimedean and finite $\mathfrak{p}$-adic places jointly onto Ostrowski's product-formula hyperplane $\sum_{v \in M_K}\ln|\alpha|_v = 0$ with twist weight $\tau_{\mathrm{twist}}$, tightening concrete approximation factors.
6. **Module-to-Ideal Steinitz Filtration QPE (`module_to_ideal_filtration_qpe`)**:
   Reduces rank-$k$ $\mathcal{O}_K$-module lattices $M \subseteq K^k$ of dimension $k n$ into coupled rank-$1$ ideal-lattice blocks via Steinitz filtration and coherent phase estimation.
7. **Kitaev Clean-Ancilla Log-Unit QPE (`kitaev_clean_ancilla_log_unit_qpe`)**:
   Uncomputes the log-unit eigenstate workspace register cleanly back to $|0\dots 0\rangle$ (`clean_ancilla_zero_probability == 1.0`).
8. **Zero-Toffoli Dyadic Log-Unit Circuit (`compiled_dyadic_log_unit_circuit`)**:
   Toffoli-free `{H, RZ, CNOT}` dyadic Fourier circuit compiled identically across Qiskit, Cirq, PennyLane, and Qrisp.
9. **$\mathsf{DQC1}$ Ideal-Theta Trace Witness (`dqc1_ideal_theta_trace_witness`)**:
   One-clean-qubit purified trace witness over maximally mixed canonical ideal-lattice basis registers.
10. **Differentiable Semiclassical Log-Unit Interferometer (`semiclassical_log_unit_interferometer`)**:
    2-qubit differentiable `{H, Sdg, RZ, CNOT}` interferometer supporting `SymPy` symbolic parameters, OpenQASM 3.0 export, and exact `tqg.value_and_grad` (`adjoint` and `parameter_shift`).

## 3. Quick Usage

```python
import tqg

# Exact canonical-Minkowski, Stickelberger & complexity analysis
ana = tqg.analyze_structured_lattices("cyc_m8_short_generator")
ana_stick = tqg.analyze_structured_lattices("cyc_m23_stickelberger_nonprincipal")

# Multi-SDK compilation & execution
res = tqg.estimate_structured_lattices("cyc_m8_short_generator")
res_stick = tqg.estimate_stickelberger_ideal_svp("cyc_m12_composite_conductor_svp")
res_phs = tqg.estimate_phs_number_field_ideal_svp("rq_d13_twisted_phs_svp")
res_mod = tqg.estimate_module_lattice_svp("module_rank2_zi_svp")

# Cryptographic-scale Fault-Tolerant QRE
qre = tqg.estimate_structured_lattices_resources("cyc_m2048_crypto_1024d", method="cdw_stickelberger_ideal_svp_hsp")
```

## 4. Key References

- **[596]** Ronald Cramer, Léo Ducas, Chris Peikert, and Oded Regev, *Recovering Short Generators of Principal Ideals in Cyclotomic Rings*, *EUROCRYPT 2016*, LNCS 9666, pp. 559–585 (`arXiv:1507.02262`).
- **[597]** Ronald Cramer, Léo Ducas, and Benjamin Wesolowski, *Mildly Short Vectors in Cyclotomic Ideal Lattices in Quantum Polynomial Time*, *J. ACM* 68(2):8 (2021) (`arXiv:1711.06109`; earlier version *EUROCRYPT 2017*).
- **[329]** Jean-François Biasse and Fang Song, *Efficient quantum algorithms for computing class groups and solving the principal ideal problem in arbitrary degree number fields*, *SODA '16*, pp. 893–902 (2016).
- **[598]** Alice Pellet-Mary, Guillaume Hanrot, and Damien Stehlé, *Approx-SVP in Ideal Lattices with Pre-processing*, *EUROCRYPT 2019*, LNCS 11477, pp. 685–716 (IACR ePrint `2019/215`).
- **[599]** Léo Ducas, Maxime Plançon, and Benjamin Wesolowski, *On the Shortness of Vectors to Be Found by the Ideal-SVP Quantum Algorithm*, *CRYPTO 2019*, LNCS 11692, pp. 322–351 (IACR ePrint `2019/234`).
- **[600]** Olivier Bernard and Adeline Roux-Langlois, *Twisted-PHS: Using the Product Formula to Solve Approx-SVP in Ideal Lattices*, *ASIACRYPT 2020*, LNCS 12492, pp. 349–380 (IACR ePrint `2020/1081`).
