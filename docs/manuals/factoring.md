# Factoring Manual (`factoring`)

> **Quantum Algorithm Zoo Category**: *Algebraic and Number Theoretic Algorithms* — **Superpolynomial Speedup**

Given an $n$-bit integer $N \ge 2$, TQG's `factoring` subroutine computes the prime factorization $N = \prod_{i=1}^\omega p_i^{e_i}$ in $\widetilde{\mathcal{O}}(n^3)$ quantum time (or $\mathcal{O}(n^{3/2})$ gates per run via Regev's multidimensional lattice algorithm), achieving a **superpolynomial speedup** over heuristic General Number Field Sieve $2^{\widetilde{\mathcal{O}}(n^{1/3})}$ and Harvey–Hittmeir's rigorous deterministic $\mathcal{O}(2^{n/5 + o(1)})$ classical upper bound `[542]`.

---

## 1. Supported Synthesis Strategies (10 Paradigms)

| Method (`method=...`) | Primary Literature | Core Quantum Mechanism & Post-Processing |
| :--- | :--- | :--- |
| `shor_order_finding_qft` | Shor `[82, 125]` | Coherent modular exponentiation $\|x\rangle\|a^x \bmod N\rangle$ + $\mathrm{QFT}_{2^m}^\dagger$, continued-fraction convergents + multi-peak $\mathrm{lcm}$ fusion, and $\gcd(a^{r/2} \mp 1, N)$. |
| `kitaev_eigenstate_order_qpe` | Shor `[82]`; Kitaev (1995) | Prepares fundamental multiplicative character $\|\chi_1\rangle$ on $n_w$ clean ancillas ($U_a\|\chi_1\rangle = e^{2\pi i / r}\|\chi_1\rangle$) with exact ancilla uncomputation $\|\chi_1\rangle \mapsto \|0\rangle^{\otimes n_w}$. |
| `ekera_hastad_short_dlp_factoring` | Ekerå & Håstad `[384]`; Gidney & Ekerå `[431]` | Public reduction $y \equiv g^{(N+1)/2 - s_{\mathrm{base}}} \equiv g^d \pmod N$ ($d = (p+q)/2 - s_{\mathrm{base}}$) with asymmetric $(m+\ell, \ell)$-bit QFT and 2D Lagrange–Gauss lattice CVP **without knowing $\mathrm{ord}_N(g)$**. |
| `grosshans_safe_semiprime_single_query` | Grosshans, Lawson, Morain & Smith `[271]` | Compressed single-query QPE for safe semiprimes $N = (2p'+1)(2q'+1)$ using $N + 1 - 4 r = p + q$, succeeding even when $r = p' q'$ is **odd**. |
| `regev_multidimensional_gaussian_lattice` | Regev (`arXiv:2308.06572`, 2024) | Prepares $d$-dimensional Discrete Gaussian $\|\mathbf{z}\rangle\|\prod_{i=1}^d b_i^{z_i} \bmod N\rangle$ ($b_i = a_i^2 \bmod N$), $(\mathrm{QFT}_D^\dagger)^{\otimes d}$, and LLL dual-lattice basis reduction ($\mathcal{O}(n^{3/2})$ gates/run). |
| `grover_elliptic_curve_ecm` | Bernstein, Heninger, Lou & Valenta `[366]` | Grover-accelerated Elliptic Curve Factorization (`GEECM`) amplifying $B_1$-smooth Weierstrass curve seeds $E_k(\mathbb{Z}/N\mathbb{Z})$ in $L_p[1/2, 1]$ operations. |
| `bernstein_biasse_mosca_low_resource` | Bernstein, Biasse & Mosca `[386]` | Sublinear-qubit Grover $B$-smoothness relation search + exact $\mathbb{F}_2$ Gaussian elimination congruence of squares $X^2 \equiv Y^2 \pmod N$. |
| `compiled_modular_involution_qpe` | Vandersypen et al. (2001); Beauregard (2003) | Zero-Toffoli elementary `{X, H, RZ, CNOT}` CNOT modular involution / dyadic Fourier order circuit native across Qiskit, Cirq, PennyLane, and Qrisp. |
| `parker_plenio_dqc1_order_trace` | Parker & Plenio (2000) | One-Clean-Qubit ($\mathsf{DQC1}$) purified modular fixed-point trace evaluating $\mathrm{Tr}(U_{a^\ell \bmod N}) - (2^{n_w} - N) = \gcd(a^\ell - 1, N)$. |
| `griffiths_niu_semiclassical_residue_witness` | Griffiths & Niu (1996) | 2-qubit zero-Toffoli `{H, X, Sdg, RZ, CNOT}` modular residue phase interferometer with symbolic `SymPy` differentiation and pulse-schedule lowering. |

---

## 2. Python Quickstart

```python
import tqg

# 1. Exact number-theoretic & complexity analysis (scales to 64-bit Cunningham & RSA-2048/4096)
ana_15 = tqg.analyze_factoring("shor_15_canonical")
ana_c64 = tqg.analyze_factoring("cunningham_2p64_minus1")

# 2. Multi-paradigm quantum factorization across Qiskit, Cirq, PennyLane & Qrisp
res_shor = tqg.estimate_factoring("shor_15_canonical", method="shor_order_finding_qft")
res_cirq = tqg.estimate_factoring("shor_15_involution_a4", target_language="cirq")
res_eh = tqg.estimate_rsa_factoring("ekera_hastad_33")
res_safe = tqg.estimate_safe_semiprime_factoring("grosshans_safe_77")
res_regev = tqg.estimate_regev_factoring("regev_lattice_35")
res_ecm = tqg.estimate_ecm_factoring("geecm_multiprime_105")

# 3. Fault-Tolerant QRE for 2048-bit RSA (Gidney & Ekera [431] vs Regev [2024])
qre_rsa2048 = tqg.estimate_factoring_resources("rsa_2048", method="ekera_hastad_short_dlp_factoring")
```

---

## 3. CLI & MCP Server Usage

```bash
tqg info factoring
tqg launch configs/shor_factoring_15_qiskit.yaml
tqg launch configs/factoring_involution_15_cirq.yaml
tqg bench --algorithm factoring
tqg bench --algorithm rsa_semiprime
tqg bench --algorithm safe_semiprime
```

MCP tools: `analyze_factoring`, `compile_factoring_subroutine`, `estimate_factoring`, plus `estimate_logical_resources(algorithm="factoring")`, `run_pareto_benchmark(algorithm="factoring")`, `render_subroutine_card(algorithm="factoring")`, resource `tqg://manuals/factoring`, and prompt `evaluate_factoring_workflow`.
