# Unit Group Manual (`unit_group`)

**Quantum Algorithm Zoo Category**: *Algebraic and Number Theoretic Algorithms* — **Superpolynomial Speedup**

Given a number field $K = \mathbb{Q}(\theta)$ defined by a monic irreducible polynomial $f(x) \in \mathbb{Z}[x]$ of degree $d = r_1 + 2 r_2$ and discriminant $\Delta_K$, **Dirichlet's Unit Theorem** states that the invertible elements of the ring of integers $\mathcal{O}_K$ decompose as $\mathcal{O}_K^* \cong \mu(K) \times \mathbb{Z}^r$, where $\mu(K) \cong \mathbb{Z} / w_K \mathbb{Z}$ is the finite cyclic torsion subgroup of roots of unity and $r = r_1 + r_2 - 1$ is the **Dirichlet unit rank**. Under the Archimedean logarithmic embedding $\mathrm{Log}(\alpha) = (\ln|\sigma_1(\alpha)|, \dots, \ln|\sigma_{r_1}(\alpha)|, 2\ln|\tau_1(\alpha)|, \dots, 2\ln|\tau_{r_2}(\alpha)|)$, $\Lambda_K = \mathrm{Log}(\mathcal{O}_K^*)$ is a full-rank $r$-dimensional lattice of covolume $R_K = |\det B_K|$ (**regulator**) inside the trace-zero hyperplane $\sum_{j=1}^{r_1+r_2} y_j = 0$. Because fundamental units $\varepsilon_i$ can have $2^{\Theta(\log|\Delta_K|)}$ bits in standard polynomial basis, quantum algorithms output generators in **compact power-product representation** $\prod_\ell \gamma_\ell^{e_\ell}$ in $\mathrm{poly}(d, \log|\Delta_K|)$ time — achieving a **superpolynomial speedup** over classical $\widetilde{\mathcal{O}}(|\Delta_K|^{1/2})$ Voronoï–Buchmann walks and $L_{|\Delta_K|}[1/2, c]$ index-calculus sieves.

---

## 1. Ten Composable Synthesis Strategies

| Method | Paradigm & Primary References | Key Capability |
| :--- | :--- | :--- |
| `hallgren_regulator_lattice_hsp` | Hallgren (`[50]`, *STOC '05*); Hallgren (`[49]`, *J. ACM* '07) | Constant-degree $(\mathrm{QFT}_Q^\dagger)^{\otimes r}$ over Voronoï/Shanks reduced ideals sampling dual log-unit lattice $\Lambda_K^* = (B_K^{-1})^T$ ($\det B_K^* = 1/R_K$) |
| `schmidt_vollmer_voronoi_hsp` | Schmidt & Vollmer (`[116]`, *STOC '05*); Schmidt (`[131]`, `arXiv:0912.4807`) | Coarse-partitioned reduced Voronoï minima omitting micro-offset bins to cut $\ge 2 r \log_2|\Delta_K|$ logical qubits |
| `ehks_continuous_gaussian_hsp` | Eisenträger, Hallgren, Kitaev & Song (`[213]`, *STOC '14*, `arXiv:1107.2189`) | Arbitrary-degree continuous-$\mathbb{R}^r$ Strided-Gaussian lattice HSP running in $\mathrm{poly}(d, \log|\Delta_K|)$ time |
| `biasse_song_s_unit_kernel_hsp` | Biasse & Song (`[329]`, *SODA '16*) | Continuous-discrete $S$-unit HSP + unimodular integer kernel extraction $\mathcal{O}_K^* = \ker(V_S : \mathcal{O}_{K,S}^* \to \mathbb{Z}^{|S|})$ |
| `kitaev_archimedean_character_qpe` | Kitaev (1995); Hallgren (`[50]`) | Telescoped Archimedean character QPE with exact inverse-conjugation uncomputation $|\chi\rangle \mapsto |00\rangle$ |
| `cyclotomic_circular_unit_qft` | EHKS (`[213]`); Biasse & Song (`[329]`); CDPR16 (`arXiv:1511.04845`) | Cyclotomic circular-unit Galois log-lattice QFT certifying Hasse CM $Q_{\mathrm{Hasse}}$ & Sinnott $h_K^+$ indices |
| `torsion_roots_of_unity_qpe` | Multiplicative-Order QPE on $\mathcal{O}_K$ | Resolves exact cyclic roots-of-unity order $w_K = |\mu(K)| \in \{2, 4, 6, 8, 10, 14, \dots\}$ |
| `compiled_dyadic_unit_lattice_circuit` | Zero-Toffoli Dyadic Synthesis | Gate-for-gate identical `{X, H, RZ, CNOT}` rank-flagged dyadic regulator circuits across Qiskit, Cirq, PennyLane, and Qrisp |
| `dqc1_regulator_trace_witness` | Knill & Laflamme (1998) | One-Clean-Qubit ($\mathsf{DQC1}$) purified Archimedean regulator trace estimator |
| `semiclassical_regulator_interferometer` | Griffiths & Niu (1996) | 2-qubit Toffoli-free interferometer measuring $\cos(\theta R_K)$ / $\sin(\theta R_K)$ with symbolic `SymPy` differentiation |

---

## 2. Python Library Quickstart

```python
import tqg

# 1. Exact Dirichlet unit-lattice, Kuroda, Hasse-CM & 4096-bit / degree-128 complexity analysis
ana = tqg.analyze_unit_group("biquadratic_q_sqrt2_sqrt3")
ana_4k = tqg.analyze_unit_group("unit_rd_b4096")

# 2. Hallgren [50] vs Schmidt-Vollmer [116] real-quadratic & cubic unit-group execution
res_rq = tqg.estimate_unit_group("unit_q_sqrt61_compact", method="schmidt_vollmer_voronoi_hsp")
res_cub = tqg.estimate_cubic_unit_group("cubic_real_shanks_disc49")

# 3. EHKS [213] arbitrary-degree, Cyclotomic Q(zeta_7) & Torsion roots-of-unity QPE
res_deg5 = tqg.estimate_arbitrary_degree_unit_group("quintic_real_disc14641")
res_cyc = tqg.estimate_cyclotomic_unit_group("cyclotomic_q_zeta7")
res_tors = tqg.estimate_torsion_unit_group("torsion_eisenstein_q_zeta3")

# 4. Multi-SDK compilation & Fault-Tolerant Surface-Code QRE
sub_cirq = tqg.build_unit_group_subroutine("unit_q_sqrt17_dyadic", source_language="cirq")
qre_ehks = tqg.estimate_unit_group_resources("ehks_deg64_unit", method="ehks_continuous_gaussian_hsp")
```
