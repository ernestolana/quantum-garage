# Gauss Sums (`gauss_sums`) Manual

## 1. Mathematical Foundation

Let $\mathbb{F}_q$ ($q = p^r$) be a finite field with nonzero multiplicative group $\mathbb{F}_q^\times \cong \mathbb{Z}/(q-1)\mathbb{Z}$ and (Abelian, not necessarily cyclic) additive group $\mathbb{F}_q^+ \cong (\mathbb{Z}/p\mathbb{Z})^r$. Given an additive character $\chi^+_a(x) = \omega_p^{\mathrm{Tr}_{\mathbb{F}_q/\mathbb{F}_p}(a x)}$ ($\omega_p = e^{2\pi i / p}$) and a multiplicative character $\chi^\times_k : \mathbb{F}_q^\times \to \mathbb{C}^\times$, the **Gauss sum** is their inner product:

$$G(\chi^+_a, \chi^\times_k) = \sum_{x \neq 0 \in \mathbb{F}_q} \chi^+_a(x)\, \chi^\times_k(x).$$

More generally, for any finite ring $R$ (such as $R = \mathbb{Z}/N\mathbb{Z}$), its group of invertible units $R^\times = (\mathbb{Z}/N\mathbb{Z})^\times$ supports **finite-ring unit Gauss sums**:

$$G_N(\chi^+_a, \chi^\times) = \sum_{x \in (\mathbb{Z}/N\mathbb{Z})^\times} e^{2\pi i a x / N}\, \chi^\times(x).$$

For non-trivial $\chi^+_a$ and primitive $\chi^\times$, $|G| = \sqrt{|R|}$, so $G = \sqrt{|R|}\, e^{i\varphi(a, \chi^\times)}$. Under the van Dam–Seroussi operator $W_a = U_{\mathrm{inv}} \circ \mathrm{QFT}_{R^+} \circ M_a$, the multiplicative character superposition $|\chi^\times\rangle = |R^\times|^{-1/2}\sum_{x \in R^\times}\chi^\times(x)|x\rangle$ satisfies the exact eigenstate law:

$$W_a |\chi^\times\rangle = \frac{G(\chi^+_a, \chi^\times)}{\sqrt{|R|}}\, |\chi^\times\rangle = e^{i\varphi(a, \chi^\times)} |\chi^\times\rangle.$$

## 2. Quantum Algorithms & Synthesis Methods

1. **van Dam & Seroussi Eigenstate QPE (`vandam_seroussi_qpe`, `[90]`)**:
   Estimates $\varphi(a, \chi^\times)$ to polynomial precision in $\mathrm{poly}(\log|R|, 1/\epsilon)$ quantum time via phase estimation on $W_a = U_{\mathrm{inv}} \circ \mathrm{QFT}_{R^+} \circ M_a$, achieving a **superpolynomial speedup** over known classical algorithms.
2. **van Dam & Seroussi Hadamard Interferometer (`vandam_seroussi_hadamard_test`, `[90]`)**:
   Directly estimates $\mathrm{Re}(G)$ and $\mathrm{Im}(G)$ via controlled-$W_a$ (and unit-overlap kernels for non-unit shifts $a \notin R^\times$ and degenerate/imprimitive characters).
3. **Binary Extension Trace-Dual Fourier Circuit (`binary_extension_trace_fourier`, `[90]`)**:
   Synthesizes $\mathrm{QFT}_{\mathbb{F}_{2^r}^+, \mathrm{Tr}} = L_{T^{-1}} \circ H^{\otimes r}$ over non-cyclic $\mathbb{F}_{2^r}^+ \cong \mathbb{Z}_2^r$ using Hadamards and Gaussian-eliminated $\mathrm{GL}_r(\mathbb{F}_2)$ CNOT gates with zero QFT rotations.
4. **Finite-Ring Unit Character Estimator (`finite_ring_unit_character_qpe`, `[90]`)**:
   Evaluates unit Gauss sums over $(\mathbb{Z}/N\mathbb{Z})^\times \cong \prod_j \mathbb{Z}/d_j\mathbb{Z}$, spanning primitive characters, imprimitive zeros ($\mathbb{Z}/9\mathbb{Z}$), CRT factorizations ($\mathbb{Z}/12\mathbb{Z}$), and Ramanujan sums $c_N(a)$.
5. **Discrete-Log Reduction Phase-Shift QPE (`dlp_via_gauss_phase_shift`, `[90]`)**:
   Implements $\mathrm{DLP} \le_P \mathrm{GaussSum}$ via $W_b^\dagger W_1 |\chi_1\rangle = e^{+2\pi i s/(p-1)} |\chi_1\rangle$ to recover $s = \log_g(b) \pmod{p-1}$.
6. **Geraci–Lidar Potts & Cyclic Code Interferometer (`potts_iccc_gauss_interferometer`, `[47, 46]`)**:
   Evaluates $\mathrm{ICCC}_\varepsilon$ $q$-state Potts partition functions and exact McEliece irreducible cyclic code Hamming weights via finite-field Gauss sums.
7. **Tal Cyclotomic Jacobi-Sum Factorial QPE (`tal_jacobi_factorial_qpe`, `[620, 621]`)**:
   Reconstructs cyclotomic Jacobi sums $J(\chi_{-a}, \chi_{-1}) \equiv -\binom{(a+1)m}{m} \pmod{\mathfrak{P}}$ when $d \mid (p-1)$ ($p-1 = d m$) to compute $n! \bmod p$ and $n! \bmod p^2$ in $\widetilde{\mathcal{O}}(d^c + \sqrt{p/d})$ time below the $\mathcal{O}(\sqrt{p})$ barrier.
8. **Clean-Ancilla Eigenstate Uncomputation (`kitaev_clean_ancilla_gauss_qpe`)**:
   Uncomputes the multi-qubit $|\chi^\times\rangle$ register cleanly back to $|0\dots 0\rangle$ (`clean_ancilla_zero_probability == 1.0`).
9. **Zero-Toffoli Dyadic Gauss Circuit (`compiled_dyadic_gauss_circuit`)**:
   Toffoli-free `{H, RZ, CNOT}` dyadic Fourier circuit compiled identically across Qiskit, Cirq, PennyLane, and Qrisp.
10. **$\mathsf{DQC1}$ Gauss Trace Witness (`dqc1_gauss_trace_witness`)**:
    One-clean-qubit purified trace witness over maximally mixed character registers.
11. **Differentiable Semiclassical Gauss Interferometer (`semiclassical_gauss_interferometer`)**:
    2-qubit differentiable `{H, Sdg, RZ, CNOT}` interferometer supporting `SymPy` symbolic parameters, OpenQASM 3.0 export, and exact `tqg.value_and_grad` (`adjoint` and `parameter_shift`).

## 3. Quick Usage

```python
import tqg

# Exact number-theoretic & complexity analysis
ana = tqg.analyze_gauss_sums("f5_quartic_primitive")
ana_fac = tqg.analyze_gauss_sums("tal_factorial_p13_d3")

# Multi-SDK compilation & execution
res = tqg.estimate_gauss_sums("f5_quartic_primitive", method="vandam_seroussi_qpe")
res_ring = tqg.estimate_finite_ring_gauss_sum("ring_z8_primitive_even")
res_dlp = tqg.estimate_dlp_via_gauss_sums("dlp_via_gauss_f11")
res_tal = tqg.estimate_modular_factorial_gauss("tal_factorial_p13_d3")

# Cryptographic-scale Fault-Tolerant QRE
qre = tqg.estimate_gauss_sums_resources("fp_gauss_2048bit", method="vandam_seroussi_qpe")
```

## 4. Key References

- **[90]** Wim van Dam and Gadiel Seroussi, *Efficient quantum algorithms for estimating Gauss sums*, `arXiv:quant-ph/0207131` (2002).
- **[47]** Joseph Geraci and Daniel A. Lidar, *On the exact evaluation of certain instances of the Potts partition function by quantum computers*, *Comm. Math. Phys.* 279, 735 (2008) (`arXiv:quant-ph/0703023`).
- **[620]** Yann Tal, *Quantum Algorithms for Modular Factorials*, `arXiv:2607.29453` (2026).
- **[621]** Yann Tal, *Computing Modular Factorials Below the Square-Root Barrier*, *ECCC* Report TR26-211 (2026).
- **[46]** Joseph Geraci and Frank Van Bussel, *A Note on the Efficient Approximation of Weight Enumerators for Linear Codes by Quantum Computers*, `arXiv:quant-ph/0702084` (2007).
- **[89]** Wim van Dam, Sean Hallgren, and Lawrence Ip, *Quantum algorithms for some hidden shift problems*, *SIAM J. Comput.* 36(3):763–778 (2006) (`arXiv:quant-ph/0211140`).
