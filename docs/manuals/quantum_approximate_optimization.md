# Quantum Approximate Optimization (`quantum_approximate_optimization` / `qaoa`)

Reference manual for **The Quantum Garage (TQG)** implementation of **Quantum Approximate Optimization** under *Optimization, Numerics, and Machine Learning* in the [Quantum Algorithm Zoo](https://quantumalgorithmzoo.org/).

---

## 1. Theoretical Foundations & Cited Zoo Literature

Given an $n$-variable combinatorial objective $C(z) = \sum_{\alpha=1}^m C_\alpha(z)$ on $z \in \{0, 1\}^n$, substituting $z_j \mapsto \frac{1 - Z_j}{2}$ yields a diagonal Pauli-$Z$ cost Hamiltonian $C = c_0 I + \sum_{\emptyset \ne S} c_S \prod_{j \in S} Z_j$. Alternating phase-separator evolutions $U_C(\gamma_l) = e^{-i \gamma_l C}$ with non-commuting mixer evolutions $U_B(\beta_l) = e^{-i \beta_l B}$ (canonically $B = \sum_{j=0}^{n-1} X_j$) from $|+\rangle^{\otimes n}$ prepares:

$$|\boldsymbol{\gamma}, \boldsymbol{\beta}\rangle = \prod_{l=1}^{p}^{\leftarrow} \left(e^{-i \beta_l B} e^{-i \gamma_l C}\right) |+\rangle^{\otimes n}.$$

TQG covers all 12 cited Quantum Algorithm Zoo references `[242, 243, 260, 300, 301, 302, 314, 451, 452, 476, 531, 532]` plus `[18]`:

- **MaxCut & Ring of Disagreements `[242]`**: Farhi, Goldstone & Gutmann (`arXiv:1411.4028`) establish monotonic convergence $\lim_{p \to \infty} \max F_p = \max_z C(z)$, the Jordan–Wigner free-fermion ring optimum $\frac{2p+1}{2p+2}$ on even cycles $C_n$ ($n > 2p$), and the triangle-free $3$-regular $p=1$ bound $\frac{1}{2} + \frac{1}{3\sqrt{3}} \approx 0.69245$.
- **Bounded-Occurrence `Max-E3LIN2` `[243, 260, 300]`**: 3-body parity-ladder QAOA for $z_a \oplus z_b \oplus z_c = b_m$ achieving $\frac{1}{2} + \Omega(D^{-3/4})$ worst-case (`[243]`) and $\frac{1}{2} + \frac{1}{2\sqrt{3eD}}$ typical (`[300]`) satisfaction vs. classical $\frac{1}{2} + \Omega(D^{-1/2})$ polynomials (`[260]`).
- **Pre-Annealed Schedules, IQP Sampling Hardness & Pontryagin Control `[301, 302, 314]`**: Smooth adiabatic parameter transfer (`[301]`), $p=1$ output distribution classical sampling intractability under Polynomial Hierarchy non-collapse (`[302]`), and Pontryagin minimum-principle bang-bang optimality $\Phi_l = \langle \psi_l | i [B, C] | \psi_l \rangle$ (`[314]`).
- **Low Autocorrelation Binary Sequences (`LABS`) & Random $k$-SAT Scaling Advantage `[451, 476, 18]`**: Shaydulin et al. (*Science Advances* 2024 `[451]`) minimize quartic sidelobe energy $E_{\mathrm{LABS}}(Z) = \sum_{k=1}^{N-1} (\sum_{i=0}^{N-1-k} Z_i Z_{i+k})^2$ via 2-body + 4-body parity gadgets and Grover Minimum Finding in $\mathcal{O}(1.21^N)$ vs. $\mathcal{O}(1.34^N)$ classical scaling; Boulebnane & Montanaro (*PRX Quantum* 2024 `[476]`) solve random $8$-SAT in $\mathcal{O}(2^{0.2890 n})$ vs. WalkSAT $\mathcal{O}(2^{0.3192 n})$.
- **High-Girth Regular Tree Recursion & Spin-Boson Sherrington–Kirkpatrick Limit `[452, 531, 532]`**: Basso et al. (`[452]`) & Farhi–Gutmann–Ranard–Villalonga (`arXiv:2503.12789` `[531]`) derive universal fixed-angle tree-lightcone bounds on girth $g \ge 16$ $3$-regular graphs at $p \ge 7$ exceeding prior classical constructive bounds; Boulebnane et al. (*Phys. Rev. Lett.* 136, 240601 (2026) `[532]`) map infinite-size Sherrington–Kirkpatrick QAOA onto a spin coupled to $p$ bosonic modes achieving $(1 - \epsilon) P_*$ (Parisi constant $P_* \approx 0.7631667$) at depth $p = \mathcal{O}(1/\epsilon^{1.13})$.

---

## 2. Synthesis Strategies (11 Methods)

| Method | Description | Primary Citations |
| :--- | :--- | :--- |
| `farhi_standard_qaoa` | $p$-layer Ising CNOT-RZ-CNOT phase separators + $R_X(2\beta_l)$ transverse-field mixers | `[242]` |
| `max_e3lin2_bounded_degree_qaoa` | 4-CNOT 3-body parity ladders for bounded-occurrence `Max-E3LIN2` | `[243, 260, 300]` |
| `labs_quartic_sidelobe_qaoa` | 2-body + 6-CNOT 4-body parity gadgets minimizing $E_{\mathrm{LABS}}(s)$ & maximizing merit factor $\mathcal{F}(s)$ | `[451]` |
| `boulebnane_ksat_clause_qaoa` | Collected diagonal Walsh–Pauli clause projectors for Boolean $k$-SAT | `[476]` |
| `high_girth_tree_fixed_angle_qaoa` | Training-free universal tree-lightcone schedules for high-girth regular MaxCut & MIS | `[452, 531]` |
| `sk_spin_boson_swap_network_qaoa` | Linear-depth $\mathcal{O}(n)$ round-robin 1-factorization parallel matchings for all-to-all SK spin glasses | `[452, 532]` |
| `wecker_preannealed_multi_angle_qaoa` | Smooth pre-annealed linear adiabatic ramp schedules | `[301]` |
| `warm_start_sdp_qaoa` | Spectral cut-relaxation initial state $\bigotimes_j R_Y(\theta_j)|0\rangle$ + aligned $R_Y R_Z R_Y^\dagger$ mixers | `[314]` |
| `xy_hamming_constrained_qaoa` | Dicke state $|D^n_k\rangle$ + magnetization-conserving ring $XY$ mixers ($[\sum_j Z_j, U_{XY}] = 0$) | `[242]` |
| `grover_minimum_finding_qaoa` | Coherent Grover-amplified QAOA reflections $G = U_{\mathrm{QAOA}}(2|0^n\rangle\langle 0^n|-I)U_{\mathrm{QAOA}}^\dagger S_{\mathrm{opt}}$ | `[451, 476, 18]` |
| `semiclassical_qaoa_expectation_interferometer` | 2-qubit zero-Toffoli Hadamard expectation interferometer for pulse lowering & ZNE | `[242]` |

---

## 3. Python API, Multi-SDK & CLI Quickstart

```python
import sympy as sp
import tqg

# 1. Analyze high-girth 3-regular n=1000, g=16 MaxCut [531] & Sherrington-Kirkpatrick spin-boson limit [532]
ana_hg = tqg.analyze_quantum_approximate_optimization("high_girth_3regular_n1000_g16", depth_p=7)
sk_160 = tqg.evaluate_spin_boson_sk_limit(160)

# 2. Execute multi-SDK QAOA across MaxCut, Max-E3LIN2, LABS, and Boolean 3-SAT
res_cut = tqg.solve_qaoa_maxcut("ring_of_disagreements_c6", depth_p=2, target_language="cirq")
res_labs = tqg.solve_qaoa_labs("labs_barker_n5", depth_p=2)
res_sat = tqg.solve_qaoa_boolean_ksat("boulebnane_3sat_planted_4v_6c", method="grover_minimum_finding_qaoa")

# 3. Symbolic SymPy OpenQASM 3.0 export & exact Adjoint / Parameter-Shift gradients
g0, b0 = sp.symbols("gamma_0 beta_0", real=True)
sub_sym = tqg.build_quantum_approximate_optimization_subroutine(
    "ring_of_disagreements_c4",
    gammas=(g0,),
    betas=(b0,),
    source_language="pennylane",
)
qasm3 = sub_sym.to_language("openqasm3")
```

CLI commands:

```bash
tqg info quantum_approximate_optimization
tqg launch configs/farhi_qaoa_ring_maxcut_cirq.yaml
tqg launch configs/shaydulin_labs_barker_qaoa_qiskit.yaml
tqg bench --algorithm quantum_approximate_optimization
```
