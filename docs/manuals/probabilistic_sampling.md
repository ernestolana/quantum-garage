# Probabilistic Sampling Manual (`probabilistic_sampling`)

**Quantum Algorithm Zoo Category**: *Approximation and Simulation Algorithms*  
**Speedup Class**: *Superpolynomial* (modulo $\mathsf{PH}$ collapse to $\Sigma_3^p$ for IQP & BosonSampling; optimal query separation vs. $\mathsf{PH}$ for Forrelation; polynomial $\sqrt{\kappa}$ and quadratic $1/\varepsilon$ speedups for Log-Concave Sampling & Normalizing Constants)  
**Native Engines**: `qiskit`, `cirq`, `pennylane`, `qrisp`

---

## 1. Mathematical & Complexity Overview

Unlike decision or search problems, **Probabilistic Sampling** asks an algorithm to output bitstrings (or bosonic mode configurations) distributed according to a target probability law $p(x)$ within Total Variation Distance $\mathrm{TVD}(q, p) = \frac{1}{2}\sum_x |q(x) - p(x)| \le \varepsilon$. TQG synthesizes all five foundational paradigms from the Quantum Algorithm Zoo entry and its cited literature:

1. **Instantaneous Quantum Polynomial-Time (IQP) & Shepherd–Bremner X-Programs** (`[474]` Shepherd & Bremner, *Proc. R. Soc. A* 465, 1413, 2009; Bremner, Jozsa & Shepherd 2010; Bremner, Montanaro & Shepherd 2016):
   $$|\psi_{\mathrm{IQP}}(P, \boldsymbol{\theta})\rangle = H^{\otimes n} \exp\!\left(i \sum_{r=0}^{m-1} \theta_r Z^{p^{(r)}}\right) H^{\otimes n} |0^n\rangle.$$
   For any secret vector $s \in \mathbb{F}_2^n \setminus \{0\}$, rows orthogonal to $s$ cancel identically and the directional parity expectation reduces to the binary matroid cycle code $\mathcal{C}(P_s) = \ker_{\mathbb{F}_2}(P_s^T)$:
   $$\langle Z^s \rangle = \sum_{c \in \ker_{\mathbb{F}_2}(P_s^T)} (\cos 2\theta)^{m_s - |c|} (-1)^{|c|/2} (\sin 2\theta)^{|c|}, \qquad \Pr[s \cdot y \equiv 0] = \frac{1 + \langle Z^s \rangle}{2}.$$
   At $\theta = \pi/8$ on doubly-even Quadratic-Residue / $[7, 3, 4]$ Simplex codes (`"shepherd_bremner_qr_5"`), quantum sampling achieves $\Pr[s \cdot y \equiv 0] = \cos^2(\pi/8) \approx 0.85355339$, exceeding the $0.75$ classical bound.
2. **Aaronson–Arkhipov BosonSampling & Matrix Permanents** (`[473]` Aaronson & Arkhipov, *STOC* 2011; Reck et al. 1994; Clements et al. 2016; Moylett, Linden & Turner 2017):
   $$P_{\mathrm{BS}}(S \leftarrow T) = \frac{|\mathrm{Perm}(U_{S, T})|^2}{\prod_{i=1}^m s_i! \prod_{j=1}^m t_j!}.$$
   TQG encodes $N$ indistinguishable bosons across $m$ optical modes in the symmetric subspace $|\Psi_{\mathrm{sym}}(T)\rangle$ on $N \lceil\log_2 m\rceil$ qubits (`boson_sampling_fock`) with **100% single-shot validity (zero post-selection)**, and evaluates complex permanents $\mathrm{Perm}(U_{S,T}) \in \mathbb{C}$ via `permanent_interferometer`.
3. **Random Circuit Sampling (RCS) & Linear Cross-Entropy Benchmarking (XEB)** (Boixo et al. 2018; Arute et al. 2019; Bouland et al. 2019):
   $$\mathcal{F}_{\mathrm{XEB}}(q, p_{\mathrm{ideal}}) = 2^n \sum_{x \in \{0,1\}^n} q(x)\, p_{\mathrm{ideal}}(x) - 1.$$
4. **Aaronson–Ambainis Forrelation & Bent-Function Fourier Sampling** (Aaronson 2010; Aaronson & Ambainis, *SICOMP* 2015):
   $$\Phi(f, g) = \frac{1}{2^{3n/2}} \sum_{x, y \in \{0,1\}^n} f(x)(-1)^{x \cdot y} g(y).$$
5. **Quantum Log-Concave Sampling & Normalizing Constants** (`[475]` Childs, Li, Liu, Wang & Zhang, *NeurIPS* 35, 23205, 2022; Grover & Rudolph 2002; Wocjan & Abeyesinghe 2008 `[122]`):
   Prepares coherent qsample states $|\pi_f\rangle = Z_f^{-1/2} \sum_u e^{-f(x_u)/2} |u\rangle$ for $\alpha$-strongly convex, $L$-smooth potentials ($\kappa = L/\alpha$) via factorized marginal Grover–Rudolph trees (`log_concave_grover_rudolph`) or geometric-cooling phase-matched Quantum MALA / Simulated Annealing walks (`quantum_mala_walk`, $\widetilde{\mathcal{O}}(\kappa^{1/2} d)$ queries), and estimates $Z_f = \sum_u e^{-f(x_u)}$ via `log_concave_partition_qae` ($\widetilde{\mathcal{O}}(\kappa^{1/2} d^{3/2}/\varepsilon)$).

---

## 2. Synthesis Strategies (11 Methods)

| Method | Paradigm | Ancillas | Output Encoding |
| :--- | :--- | :---: | :--- |
| `iqp_x_program` | Shepherd–Bremner Commuting $Z^p$ IQP (`[474]`, symbolic `theta`) | $0$ | `bitstring_sampling` |
| `iqp_degree2_ising` | BMS Sparse / Degree-2 Ising IQP (symbolic `theta`) | $0$ | `bitstring_sampling` |
| `iqp_amplitude_interferometer` | Zero-Toffoli PostIQP Amplitude Hadamard Test | $1$ | `iqp_amplitude_overlap` |
| `boson_sampling_fock` | Symmetric-Subspace $U^{\otimes N}$ BosonSampling (`[473]`) | $0$ | `boson_fock_sampling` |
| `permanent_interferometer` | Coherent Complex Permanent $\mathrm{Perm}(U_{S,T})$ (`[473]`) | $1$ | `permanent_hadamard_overlap` |
| `random_circuit_sampling` | Boixo–Arute $\{\sqrt{X}, \sqrt{Y}, T\} + CZ$ Brickwork RCS | $0$ | `bitstring_sampling` |
| `forrelation_fourier_sampling` | Zero-Ancilla 3-Hadamard Bent-Function Forrelation | $0$ | `forrelation_sampling` |
| `forrelation_driving_interferometer` | Signed 1-Probe Aaronson–Ambainis Forrelation | $1$ | `forrelation_hadamard_overlap` |
| `log_concave_grover_rudolph` | Separable / Conditional Marginal Grover–Rudolph (`[475]`) | $0$ | `log_concave_qsample` |
| `quantum_mala_walk` | Geometric-Cooling Phase-Matched Quantum MALA Walk (`[475]`) | $0$ | `log_concave_qsample` |
| `log_concave_partition_qae` | Sub-Unitary Boltzmann Normalizing Constant $Z_f$ (`[475]`) | $2$ | `partition_hadamard_overlap` |

---

## 3. Python API Quickstart

```python
import tqg

# 1. Analyze Shepherd-Bremner X-program matroid cycles & cos^2(pi/8) bias without circuit execution
info = tqg.analyze_probabilistic_sampling("shepherd_bremner_qr_5")

# 2. Execute IQP, BosonSampling, and Log-Concave Sampling across Qiskit, Cirq, PennyLane, or Qrisp
res_iqp = tqg.estimate_iqp_sampling("shepherd_bremner_qr_5", target_language="cirq")
res_bs = tqg.estimate_boson_sampling("boson_qft_4m_3p")
res_lc = tqg.estimate_log_concave_sampling("log_concave_logistic_1d", estimate_normalizing_constant=True)

# 3. High-scale analytical Fault-Tolerant QRE (e.g. 20-boson 400-mode BosonSampling or 600-qubit Log-Concave)
qre = tqg.estimate_probabilistic_sampling_resources("boson_qft_m400_n20", method="boson_sampling_fock")
```
