# Discrete-log Manual (`discrete_log`)

## 1. Overview & Quantum Algorithm Zoo Context

Given $n$-bit numbers $a, b, N$ with the promise $b \equiv a^s \pmod N$ (or an elliptic-curve point pair $(P, Q = [s]P)$ over $\mathbb{F}_p$, or a finite semigroup pair $(x, y = x^s)$), the **Discrete-log** problem asks to determine the discrete logarithm $s$.

- **Quantum Algorithm Zoo Category**: *Algebraic and Number Theoretic Algorithms* (`tqg.algorithms.algebraic_number_theoretic.discrete_log`)
- **Speedup**: **Superpolynomial** — $\mathrm{poly}(n)$ quantum time [Shor, *SIAM J. Comput.* 26(5):1484–1509 (1997) `[82]`] versus classical subexponential Number Field Sieve $L_N[1/3, (64/9)^{1/3}]$ for modular groups and $\mathcal{O}(\sqrt{r})$ Pollard-rho on elliptic curves `[109, 432]`, short-exponent groups `[385]`, hidden linear functions `[14]`, and finite semigroups `[203, 204]`.
- **Cryptographic Resource Benchmark**: On an $n$-bit prime-field elliptic curve $E(\mathbb{F}_p)$, discrete logarithms require at most **$9n + 2\lceil\log_2 n\rceil + 10$ logical qubits** and **$448 n^3 \log_2 n + 4090 n^3$ Toffoli gates** [Roetteler, Naehrig, Svore & Lauter, *ASIACRYPT 2017* `[432]`; Proos & Zalka `[109]`].

---

## 2. Ten Synthesis Strategies

| Method | Core Mathematical Mechanism | Primary Regime / Output Encoding |
| :--- | :--- | :--- |
| `shor_bivariate_qft` | Shor's `[82]` bivariate $|x_1, x_2\rangle|a^{x_1} b^{x_2} \bmod N\rangle$ + $\mathrm{QFT}_Q^\dagger \otimes \mathrm{QFT}_Q^\dagger$ sampling $k_2 \equiv s k_1 \pmod r$ | General modular groups (`bivariate_qft`) |
| `kitaev_phase_kickback_qpe` | Single-register eigenstate QPE $U_b|\chi_1\rangle = e^{2\pi i s/r}|\chi_1\rangle$ with clean ancilla uncomputation `[82]` | Half exponent-qubit footprint (`univariate_qpe`) |
| `ekera_short_dlp_asymmetric` | Ekerå's `[385]` asymmetric $(m+\ell, \ell)$-bit QFT + 2D Lagrange–Gauss lattice CVP **without group order $r$** | Short $m$-bit exponents $0 \le s < 2^m$ (`ekera_asymmetric_qft`) |
| `elliptic_curve_proos_zalka` | Coherent Weierstrass point-addition HSP $|[x_1]P + [x_2]Q\rangle$ on $E(\mathbb{F}_p)$ `[109, 432]` | Elliptic curve cryptography (`bivariate_qft`) |
| `semigroup_childs_ivanyos_hsp` | Childs & Ivanyos `[203]` coherent tail-threshold search ($s < \mu$) + periodic $\mathcal{H}$-class HSP ($s \ge \mu$) | Transformation & non-coprime semigroups (`bivariate_qft`) |
| `banin_tsaban_semigroup_reduction` | Banin & Tsaban `[204]` idempotent projection $(g_x = x e_x, h_y = y e_x)$ onto $G_x = e_x \langle x \rangle$ | Compressed semigroup-to-group QPE (`univariate_qpe`) |
| `boneh_lipton_hidden_linear_hsp` | Boneh & Lipton `[14]` exact-radix $\mathrm{QFT}_r^\dagger \otimes \mathrm{QFT}_r^\dagger$ over $\mathbb{Z}_r \times \mathbb{Z}_r$ (zero leakage) | Hidden linear functions (`boneh_lipton_radix_r`) |
| `pohlig_hellman_dyadic_lifting` | Zero-Toffoli elementary `{H, RZ, CNOT}` dyadic & Pohlig–Hellman Fourier phase lifting | Dyadic / smooth subgroups (`direct_integer_bitstring`) |
| `griffiths_niu_semiclassical_interferometer` | Zero-Toffoli 2-qubit `{H, X, Sdg, RZ, CNOT}` character-overlap interferometer & symbolic `SymPy` propagator | Pulse lowering, OpenQASM 3.0 & ZNE (`hadamard_overlap`) |
| `character_amplitude_estimation_qae` | Coherent Grover-QAE on normalized discrete-log character amplitude `[18, 82]` | Heisenberg $\mathcal{O}(1/\epsilon)$ scaling (`qae_phase_p0`) |

---

## 3. Python Library Quickstart

```python
import tqg

# 1. Exact group order, Pohlig-Hellman CRT, Hasse bound, and classical-vs-quantum scaling
ana = tqg.analyze_discrete_log("ec_f11_prime_ord13")
print(ana["discrete_log_s"], ana["curve_cardinality"], ana["hasse_bound_verified"])

# 2. Shor modular DLP on Qiskit and zero-Toffoli dyadic lifting on Cirq
res_mod = tqg.estimate_discrete_log("shor_mod7_primitive", method="shor_bivariate_qft")
res_cirq = tqg.estimate_discrete_log("shor_mod5_dyadic", method="pohlig_hellman_dyadic_lifting", target_language="cirq")

# 3. Ekera [385] short discrete log without knowing group order r
res_short = tqg.estimate_short_discrete_log("ekera_short_mod23_m3")

# 4. Semigroup DLP [203, 204] across both periodic cycle and non-invertible tail
res_sg = tqg.estimate_semigroup_dlp("semigroup_mod24_cycle", method="banin_tsaban_semigroup_reduction")

# 5. NIST P-256 ECDLP [432] & 2048-bit MODP Fault-Tolerant Surface-Code QRE
qre_ecc = tqg.estimate_discrete_log_resources("nist_p256", method="elliptic_curve_proos_zalka")
```

---

## 4. CLI & YAML Workflows

```bash
tqg info discrete_log
tqg launch configs/shor_discrete_log_mod7_qiskit.yaml
tqg launch configs/discrete_log_dyadic_cirq.yaml
tqg bench --algorithm discrete_log
tqg export configs/discrete_log_dyadic_cirq.yaml --format qir
```
