# Solving Linear Differential Equations Manual (`solving_linear_differential_equations` / `linear_differential_equations`)

## 1. Overview & Mathematical Formulation

Given oracle or block-encoding access to an $N \times N$ generator $A(t)$, initial vector $\mathbf{x}(0) = \mathbf{x}_0 \in \mathbb{C}^N$, and driving vector $\mathbf{b}(t) \in \mathbb{C}^N$ for the first-order linear differential system

$$\frac{d}{dt}\mathbf{x}(t) = A(t)\mathbf{x}(t) + \mathbf{b}(t), \qquad t \in [0, T],$$

quantum linear differential equation solvers prepare the normalized amplitude state $|x(T)\rangle = \mathbf{x}(T) / \|\mathbf{x}(T)\|_2$ on $\lceil \log_2 N \rceil$ qubits and estimate observables $\langle x(T) | M | x(T) \rangle$, signed/complex bilinear overlaps $\langle \mathbf{c}, \mathbf{x}(T) \rangle$, mechanical oscillator energies $E(T)$, boundary-value PDE observables, and $\mathcal{O}(\log N)$-qubit $\mathsf{DQC1}$ propagator traces $\frac{1}{N}\mathrm{Tr}(e^{A T})$ with **superpolynomial (and $\mathsf{BQP}$-complete exponential) quantum speedups** over classical $\mathcal{O}(T\,\mathrm{poly}\,N)$ solvers.

For autonomous systems $A(t) \equiv A, \mathbf{b}(t) \equiv \mathbf{b}$, the exact Duhamel variation-of-constants solution is given by

$$\mathbf{x}(T) = e^{A T}\mathbf{x}_0 + \varphi_1(A T)\,T\,\mathbf{b}, \qquad \varphi_1(Z) = \sum_{j=0}^{\infty}\frac{Z^j}{(j + 1)!},$$

which remains well-defined and exact even when $A$ is singular ($\det A = 0$) or defective.

---

## 2. The 11 Quantum Synthesis Strategies

1. **`berry_multistep_history_qlsa`** — *Berry (`[156]`) + Harrow–Hassidim–Lloyd (`[104]`) Linear Multistep History-State QLSA*:
   Discretizes $[0, T]$ into $m$ steps of size $h = T/m$ using Backward Euler (`multistep_order=1`), Crank–Nicolson Padé-(1,1) (`multistep_order=2`), or $A$-stable Gauss–Legendre Padé-(2,2) (`multistep_order=4`), appends $p$ final-time amplitude-boosting idling steps $\mathbf{x}_{m+1} = \dots = \mathbf{x}_{m+p} = \mathbf{x}_m$, and inverts the $(m + p + 1)N \times (m + p + 1)N$ history system $L_{\mathrm{hist}}\mathbf{X} = \mathbf{B}$.
2. **`bcow_taylor_series_qlsa`** — *Berry, Childs, Ostrander & Wang (`[410]`) Truncated Taylor-Series History QLSA*:
   Divides $[0, T]$ into $m \approx \lceil \|A\| T \rceil$ segments and expands each step to Taylor order $k = \mathcal{O}(\frac{\log(T/\epsilon)}{\log\log(T/\epsilon)})$ via sub-step equations $\mathbf{y}_{i,j} - \frac{h}{j}A\mathbf{y}_{i,j-1} = h\,\delta_{j,1}\mathbf{b}$, exponentially improving precision dependence from $\mathrm{poly}(1/\epsilon)$ to $\mathrm{polylog}(1/\epsilon)$.
3. **`low_su_eigenvalue_processing`** — *Low & Su (`[459]`) Quantum Eigenvalue Processing (QEP) & Cauchy–Fourier LCHS*:
   Decomposes dissipative non-normal generators $A = -L + i H$ ($L = -\frac{A + A^\dagger}{2} \succeq 0$, $H = \frac{A - A^\dagger}{2i}$, $[L, H] \ne 0$) into a stretched-exponential Cauchy–Fourier Linear Combination of Hamiltonian Simulations without history-state clock registers.
4. **`babbush_coupled_oscillators`** — *Babbush, Berry, Kothari, Somma & Wiebe (`[440]`) Coupled Classical Harmonic Oscillators*:
   Maps $M_{\mathrm{mass}}\ddot{\mathbf{q}}(t) + F\mathbf{q}(t) = \mathbf{0}$ onto exact unitary Schrödinger evolution $i\dot{\boldsymbol{\psi}}(t) = H_{\mathrm{osc}}\boldsymbol{\psi}(t)$ with $H_{\mathrm{osc}} = -\bigl(\begin{smallmatrix}0 & B \\ B^\dagger & 0\end{smallmatrix}\bigr)$ (`0` post-selection, exact energy conservation $E(T) = E(0)$, $\mathsf{BQP}$-complete exponential speedup via `[245]`).
5. **`costa_wave_equation_hamiltonian`** — *Costa, Jordan & Ostrander (`[369]`) Hyperbolic Wave Equation*:
   Discretizes $\partial_t^2 \phi = c^2 \nabla^2 \phi$ via finite-difference incidence matrices into $H_{\mathrm{wave}} = -c\bigl(\begin{smallmatrix}0 & B \\ B^T & 0\end{smallmatrix}\bigr)$ simulated via `[245]`, achieving polynomial speedup in fixed $d$ and exponential speedup in spatial dimension $d$.
6. **`childs_liu_spectral_chebyshev`** — *Childs & Liu (`[416]`) & Childs, Liu & Ostrander (`[442]`) Spectral / Chebyshev PDEs*:
   Applies global Fourier $\mathrm{QFT}_N$, zero-Toffoli Walsh–Hadamard $H^{\otimes q}$, and spectral Duhamel transformations achieving $\mathrm{polylog}(1/\epsilon)$ spatial mode convergence.
7. **`time_marching_block_encoding`** — *Quantum Time-Marching Propagator*:
   Composes short-time Taylor step block-encodings $(M_{\Delta t}/\alpha)^m$ on $\lceil\log_2 N\rceil + \mathcal{O}(1)$ qubits without allocating history clock registers.
8. **`fem_preconditioned_elliptic_qlsa`** — *Clader–Jacobs–Sprouse (`[249]`) & Montanaro–Pallister (`[296]`) Preconditioned FEM*:
   Solves elliptic/Poisson/Helmholtz finite-element systems (`[249, 296, 412, 413, 414, 442]`) $(P A)\mathbf{u} = -P\mathbf{b}$ with Frobenius-optimal SPAI or Jacobi preconditioning.
9. **`compressed_gaussian_shadow_ode`** — *Compressed Free-Fermion (`[513]`), Gaussian Bosonic (`[514]`), CV (`[415]`), & Shadow (`[512]`) Dynamics*:
   Compresses $2^M$-dimensional many-body quadratic/shadow dynamical systems onto $\mathcal{O}(\log M)$ mode qubits.
10. **`dqc1_propagator_trace`** — *Linden, Montanaro & Shao (`[446]`) $\mathsf{DQC1}$ Propagator & Heat-Kernel Trace*:
    Estimates $\frac{1}{N}\mathrm{Tr}(e^{A T})$ using one clean probe qubit and a purified maximally entangled bath, paired with heat-equation quadratic-speedup diagnostics.
11. **`semiclassical_ode_interferometer`** — *Zero-Toffoli Differentiable Spectral-Action Interferometer*:
    Synthesizes 2-qubit `{X, H, RZ, CNOT, Sdg}` circuits identically across Qiskit, Cirq, PennyLane, and Qrisp with `SymPy` OpenQASM 3.0 export and exact `adjoint` / `parameter_shift` gradients (`tqg.value_and_grad`).

---

## 3. Quickstart Python, Multi-SDK & CLI Usage

```python
import cirq
import numpy as np
import sympy as sp
import tqg

# 1. Exact Duhamel/Liouville/Lumer-Phillips analysis & N = 2^40 expander oscillator profile
ana = tqg.analyze_linear_differential_equations("inhomogeneous_damped_spiral_4")
ana_osc = tqg.analyze_linear_differential_equations("expander_oscillators_q40")

# 2. BCOW [410] Taylor QLSA, Low-Su [459] LCHS, & Babbush [440] Coupled Oscillators
res_bcow = tqg.estimate_linear_differential_equations(
    "inhomogeneous_damped_spiral_4",
    method="bcow_taylor_series_qlsa",
    taylor_order_k=6,
)
res_osc = tqg.estimate_coupled_harmonic_oscillators("babbush_expander_oscillators_4")
res_trace = tqg.estimate_dqc1_ode_propagator_trace("heat_equation_dirichlet_4")

# 3. Cross-SDK Cirq complex128 execution & SymPy Adjoint / Parameter-Shift gradients
sub_cirq = tqg.build_linear_differential_equations_subroutine(
    "walsh_reaction_diffusion_8",
    method="childs_liu_spectral_chebyshev",
    evaluation_angle=0.35,
    source_language="cirq",
)
sv = cirq.Simulator(dtype=np.complex128).simulate(sub_cirq.to_cirq_circuit()).final_state_vector

theta = sp.Symbol("theta", real=True)
sub_sym = tqg.build_linear_differential_equations_subroutine(
    "inhomogeneous_damped_spiral_4",
    method="semiclassical_ode_interferometer",
    evaluation_angle=theta,
    source_language="pennylane",
)
v_adj, g_adj = tqg.value_and_grad(sub_sym, tqg.PauliHamiltonian.from_any({"ZI": 1.0}), {"theta": 0.5}, method="adjoint")
```

### CLI & Fault-Tolerant QRE

```bash
tqg info linear_differential_equations
tqg launch configs/bcow_damped_spiral_ode_qiskit.yaml
tqg launch configs/babbush_coupled_oscillators_cirq.yaml
tqg bench --algorithm linear_differential_equations
```

---

## 4. Key References

- `[104]` A. W. Harrow, A. Hassidim & S. Lloyd, *PRL* 103, 150502 (2009), `arXiv:0811.3171`.
- `[156]` D. W. Berry, *J. Phys. A: Math. Theor.* 47, 105301 (2014), `arXiv:1010.2745`.
- `[245]` D. W. Berry, A. M. Childs & R. Kothari, *FOCS 2015*, pp. 792–809, `arXiv:1501.01715`.
- `[249]` B. D. Clader, B. C. Jacobs & C. R. Sprouse, *PRL* 110, 250504 (2013), `arXiv:1301.2340`.
- `[296]` A. Montanaro & S. Pallister, *PRA* 93, 032324 (2016), `arXiv:1512.05903`.
- `[369]` P. C. S. Costa, S. Jordan & A. Ostrander, *PRA* 99, 012323 (2019), `arXiv:1711.05394`.
- `[410]` D. W. Berry, A. M. Childs, A. Ostrander & G. Wang, *Commun. Math. Phys.* 356, 1057–1081 (2017), `arXiv:1701.03684`.
- `[412]` Y. Cao, A. Papageorgiou, I. Petras, J. Traub & S. Kais, *New J. Phys.* 15, 013021 (2013), `arXiv:1207.2485`.
- `[413]` S. Wang et al., *Quantum Inf. Process.* 19, 170 (2020), `arXiv:1910.09756`.
- `[414]` A. Scherer et al., *Quantum Inf. Process.* 16, 60 (2017), `arXiv:1505.06552`.
- `[415]` J. M. Arrazola, T. Kalajdzievski, C. Weedbrook & S. Lloyd, *PRA* 100, 032306 (2019), `arXiv:1809.02622`.
- `[416]` A. M. Childs & J.-P. Liu, *Commun. Math. Phys.* 375, 1427–1457 (2020), `arXiv:1901.00961`.
- `[440]` R. Babbush, D. W. Berry, R. Kothari, R. D. Somma & N. Wiebe, *PRX* 13, 041041 (2024), `arXiv:2303.13012`.
- `[442]` A. M. Childs, J.-P. Liu & A. Ostrander, *Quantum* 5, 574 (2021), `arXiv:2002.07868`.
- `[446]` N. Linden, A. Montanaro & C. Shao, *Commun. Math. Phys.* 395, 601 (2022), `arXiv:2004.06516`.
- `[459]` G. H. Low & Y. Su, *SIAM J. Comput.* 55(1), 135–215 (2026), `arXiv:2401.06240`.
- `[512]` R. D. Somma, R. King, R. Kothari, T. E. O'Brien & R. Babbush, *Nat. Commun.* 16, 2690 (2025), `arXiv:2407.21775`.
- `[513]` M. Stroeks, D. Lenterman, B. M. Terhal & Y. Herasymenko, *Phys. Rev. Res.* 7, 043176 (2025), `arXiv:2409.04550`.
- `[514]` A. Barthe, M. Cerezo, A. T. Sornborger, M. Larocca & D. García-Martín, *PRL* 134, 070604 (2025), `arXiv:2407.06290`.
