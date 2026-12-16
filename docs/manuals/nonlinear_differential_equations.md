# Solving Nonlinear Differential Equations Manual (`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`)

## 1. Overview & Mathematical Formulation

Given oracle or block-encoding access to an $N$-dimensional quadratic/polynomial nonlinear differential equation

$$\frac{d\mathbf{u}}{dt} = \mathbf{F}_0(t) + F_1 \mathbf{u} + F_2(\mathbf{u} \otimes \mathbf{u}), \qquad \mathbf{u}(0) = \mathbf{u}_0 \in \mathbb{C}^N, \quad t \in [0, T],$$

(or nonlinear reaction–diffusion PDE, Gross–Pitaevskii / nonlinear Schrödinger equation, Vlasov–Poisson plasma kinetic equation, financial stochastic differential equation, or turbulent-mixing PDF), quantum nonlinear differential equation algorithms prepare $|u(T)\rangle = \mathbf{u}(T)/\|\mathbf{u}(T)\|_2$ on $\mathcal{O}(\log N)$ qubits and estimate observables $\langle u(T)|M|u(T)\rangle$, bilinear overlaps $\langle \mathbf{c}, \mathbf{u}(T)\rangle$, Monte Carlo / MLMC payoffs, and $\mathsf{DQC1}$ Carleman propagator traces with **superpolynomial** (and $\mathcal{O}(\epsilon^{-1})$ Quantum Amplitude Estimation) speedups over classical solvers.

Under **Carleman linearization** (`[426, 441, 434]`), Kronecker-power vectors $\mathbf{y}_j(t) = \mathbf{u}(t)^{\otimes j} \in \mathbb{C}^{N^j}$ ($1 \le j \le n_C$) evolve under a block-tridiagonal Kronecker-sum generator $\mathcal{A}_{n_C}$ of dimension $\Delta(N, n_C) = \sum_{j=1}^{n_C} N^j$. When $F_1$ is dissipative with logarithmic norm $\mu_2(F_1) = \lambda_{\max}((F_1 + F_1^\dagger)/2) \le -\alpha_1 < 0$ (satisfying $\mu_2(A_j^j) = j\,\mu_2(F_1)$ even for non-diagonalizable $F_1$ `[441]`) and the effective nonlinearity-to-dissipation ratio

$$R = \frac{1}{\alpha_1}\left(\|F_2\|_2 \|\mathbf{u}_0\|_2 + \frac{\|\mathbf{F}_0\|_2}{\|\mathbf{u}_0\|_2}\right) < 1,$$

the Carleman truncation error decays **exponentially** in $n_C = \mathcal{O}(\log(1/\epsilon)/\log(1/R))$. Conversely, when $R \ge 1$ or $\|\mathbf{u}(t)\|_2$ grows/shrinks exponentially fast, unitarity imposes fundamental norm-conditioning barriers diagnosed automatically by `tqg.analyze_nonlinear_differential_equations`.

---

## 2. The 11 Quantum Synthesis Strategies

1. **`carleman_euler_history_qlsa`** — *Liu, Kolden, Krovi, Loureiro, Trivisa & Childs (`[426]`) + HHL (`[104]`) Carleman Euler History QLSA*:
   Constructs $\mathcal{A}_{n_C}$ and solves the $(m + p + 1)\Delta \times (m + p + 1)\Delta$ Carleman Euler history-state linear system with $p$ final-time amplitude-boosting idling steps, achieving $\mathcal{O}(T^2)$ scaling under the corrected $R < 1$ theorem.
2. **`krovi_carleman_taylor_qlsa`** — *Krovi (`[441]`) + BCOW (`[410]`) Log-Norm Carleman Truncated-Taylor QLSA*:
   Uses logarithmic-norm contraction bounds $\mu_2(A_j^j) = j\,\mu_2(F_1) < 0$ to handle defective/non-diagonalizable matrices without $\kappa_V$ overhead, solving degree-$k$ Taylor Carleman history systems with $\mathrm{polylog}(1/\epsilon)$ precision scaling.
3. **`reaction_diffusion_carleman_lchs`** — *Liu, An, Fang, Wang, Low & Jordan (`[434]`) Reaction–Diffusion Carleman LCHS*:
   Propagates discretized nonlinear reaction–diffusion PDEs ($\partial_t u = D\nabla^2 u + f(u)$, Fisher–KPP, viscous Burgers with exact Cole–Hopf cross-checks) via history-clock-free Cauchy–Fourier Linear Combinations of Hamiltonian Simulations.
4. **`lloyd_nonlinear_schrodinger_mean_field`** — *Lloyd et al. (`[427]`) Gross–Pitaevskii / NLSE BBGKY Mean-Field Solver*:
   Evolves $m$ symmetric copies $|\psi_0\rangle^{\otimes m}$ under two-body contact Hamiltonian $H_{\mathrm{BBGKY}}$ in pure unitary $\mathcal{O}(T^2/\epsilon)$ time, recovering $|\psi_{\mathrm{NLSE}}(T)\rangle\langle\psi_{\mathrm{NLSE}}(T)|$ via partial trace over $m - 1$ bath copies with error $\mathcal{O}(1/(m-1))$.
5. **`leyton_osborne_euler_tree`** — *Leyton & Osborne (`[411]`) Multi-Copy Forward-Euler Polynomial Tree*:
   Implements recursive quadratic Segre transformations $|u_s\rangle^{\otimes 2} \mapsto |u_{s+1}\rangle$ over $m$ Euler steps (consuming $2^m$ virtual state copies, exponential in $T$).
6. **`engel_vlasov_hermite_hamiltonian`** — *Engel, Smith & Parker (`[417]`) Linearized Vlasov–Poisson Plasma Kinetic Solver*:
   Applies diagonal similarity rescaling $g = D_{\mathrm{scale}} f$ in Fourier–Hermite velocity space to map the non-Hermitian Vlasov–Poisson operator onto an exact Hermitian tridiagonal Hamiltonian $H_{\mathrm{Vlasov}}$, simulating electrostatic oscillations and Landau damping with zero post-selection.
7. **`sde_multilevel_monte_carlo_qae`** — *An et al. (`[443]`), Kaneko et al. (`[447]`), Rebentrost et al. (`[448]`), & Bouland et al. (`[450]`) SDE MLMC QAE*:
   Replaces classical $\mathcal{O}(\epsilon^{-2})$ Monte Carlo / Multilevel Monte Carlo simulation of nonlinear financial Itô SDEs with Quantum Amplitude Estimation (`[18]`), achieving $\widetilde{\mathcal{O}}(\epsilon^{-1})$ precision.
8. **`turbulent_mixing_pdf_qae`** — *Xu, Daley, Givi & Somma (`[444, 445]`) Turbulent Reacting Flow PDF QAE*:
   Evaluates Fokker–Planck / IEM turbulent scalar mixing PDFs and nonlinear Arrhenius reactant conversion rates $\langle\dot{\omega}(Y)\rangle_T$ with quadratic $\mathcal{O}(\epsilon^{-1})$ precision speedup.
9. **`gonzalez_conde_black_scholes_ite`** — *Gonzalez-Conde, Rodríguez-Rozas, Solano & Sanz (`[449]`) Black–Scholes Garman Imaginary-Time Evolution*:
   Applies the discrete Garman similarity gauge transform $H_{\mathrm{ITE}} = -G L_{\mathrm{BS}} G^{-1} \succ 0$ to map option price dynamics onto positive-definite imaginary-time Schrödinger evolution.
10. **`dqc1_carleman_propagator_trace`** — *One-Clean-Qubit ($\mathsf{DQC1}$) Carleman Propagator Trace*:
    Estimates $\frac{1}{2^q}\mathrm{Tr}(\Pi_1 e^{\mathcal{A}_{n_C} T}\Pi_1)$ using one clean probe qubit and a purified maximally entangled bath.
11. **`semiclassical_nonlinear_interferometer`** — *Zero-Toffoli Differentiable Nonlinear Interferometer*:
    Synthesizes 2-qubit `{X, H, RZ, CNOT, Sdg}` circuits identically across Qiskit, Cirq, PennyLane, and Qrisp with `SymPy` OpenQASM 3.0 export and exact `adjoint` / `parameter_shift` gradients (`tqg.value_and_grad`).

---

## 3. Quickstart Python, Multi-SDK & CLI Usage

```python
import cirq
import numpy as np
import sympy as sp
import tqg

# 1. Exact Carleman / Krovi log-norm analysis & N = 2^50 analytical Bernoulli scaling
ana = tqg.analyze_nonlinear_differential_equations("carleman_dissipative_quadratic_2")
ana_q50 = tqg.analyze_nonlinear_differential_equations("bernoulli_logistic_q50")

# 2. Krovi [441] Carleman Taylor, Lloyd [427] NLSE BBGKY, Engel [417] Vlasov, & An [443] SDE MLMC QAE
res_krovi = tqg.estimate_nonlinear_differential_equations(
    "carleman_dissipative_quadratic_2",
    method="krovi_carleman_taylor_qlsa",
    carleman_order=4,
    taylor_order_k=5,
)
res_nlse = tqg.estimate_nonlinear_schrodinger_mean_field("gross_pitaevskii_nlse_2", mean_field_copies=4)
res_vlasov = tqg.estimate_vlasov_plasma_equation("vlasov_landau_hermite_4")
res_sde = tqg.estimate_stochastic_sde_mlmc("sde_cir_nonlinear_mlmc_4")
res_bs = tqg.estimate_black_scholes_ite("black_scholes_garman_ite_4")

# 3. Cross-SDK Cirq complex128 execution & SymPy Adjoint / Parameter-Shift gradients
sub_cirq = tqg.build_nonlinear_differential_equations_subroutine(
    "vlasov_landau_hermite_4",
    method="engel_vlasov_hermite_hamiltonian",
    evaluation_angle=0.4,
    source_language="cirq",
)
sv = cirq.Simulator(dtype=np.complex128).simulate(sub_cirq.to_cirq_circuit()).final_state_vector

theta = sp.Symbol("theta", real=True)
sub_sym = tqg.build_nonlinear_differential_equations_subroutine(
    "carleman_dissipative_quadratic_2",
    method="semiclassical_nonlinear_interferometer",
    evaluation_angle=theta,
    source_language="pennylane",
)
v_adj, g_adj = tqg.value_and_grad(sub_sym, tqg.PauliHamiltonian.from_any({"ZI": 1.0}), {"theta": 0.45}, method="adjoint")
```

### CLI & Fault-Tolerant QRE

```bash
tqg info nonlinear_differential_equations
tqg launch configs/krovi_carleman_dissipative_qiskit.yaml
tqg launch configs/vlasov_plasma_hermite_cirq.yaml
tqg bench --algorithm nonlinear_differential_equations
tqg bench --algorithm nonlinear_schrodinger_ode
tqg bench --algorithm vlasov_equation
```

---

## 4. Key References

- `[411]` Leyton & Osborne (2008), `arXiv:0812.4423`.
- `[417]` Engel, Smith & Parker, *Phys. Rev. A* 100, 062315 (2019), `arXiv:1907.09418`.
- `[426]` Liu, Kolden, Krovi, Loureiro, Trivisa & Childs, *PNAS* 118(35), e2026805118 (2021), `arXiv:2011.03185` (Correction `doi:10.1073/pnas.2615307123`).
- `[427]` Lloyd, De Palma, Gokler, Kiani, Liu, Marvian, Tennie & Palmer (2020), `arXiv:2011.06571`.
- `[434]` Liu, An, Fang, Wang, Low & Jordan, *Commun. Math. Phys.* 404, 963–1020 (2023), `arXiv:2205.01141`.
- `[441]` Krovi, *Quantum* 7:913 (2023), `arXiv:2202.01054`.
- `[443]` An, Linden, Liu, Montanaro, Shao & Wang, *Quantum* 5:481 (2021), `arXiv:2012.06283`.
- `[444, 445]` Xu, Daley, Givi & Somma, *AIAA J.* 56, 687 (2018); *Combust. Theory Model.* 23, 1090 (2019).
- `[447, 448, 450]` Kaneko et al., *QIP* 20:185 (2021); Rebentrost, Gupt & Bromley, *PRA* 98, 022321 (2018); Bouland et al., `arXiv:2011.06492` (2020).
- `[449]` Gonzalez-Conde, Rodríguez-Rozas, Solano & Sanz, *Phys. Rev. Research* 5, 043220 (2024), `arXiv:2101.04023`.
