# Electrical Resistance Manual (`electrical_resistance`)

## 1. Overview & Quantum Algorithm Zoo Context

Given oracle access to a weighted undirected graph $G = (V, E, r)$ on $n = |V|$ vertices of maximum degree $d$ with positive edge resistances $r_e > 0$ (conductances $w_e = 1/r_e$, resistance ratio $c = r_{\max}/r_{\min}$, and Cheeger expansion $\phi(G)$ / normalized Laplacian spectral gap $\lambda_2(\mathcal{L}_G) \ge \phi(G)^2/2$), the **Electrical Resistance** problem asks to approximate the **effective resistance** $R_{s,t}(G)$ between two vertices $s, t \in V$ within multiplicative error $1 + \epsilon$, as well as induced **node voltages** $V_{u,w}$, **edge currents** $i_e$, and **dissipated Joule power** $\mathcal{E}(\mathbf{i})$.

- **Quantum Algorithm Zoo Category**: *Oracular Algorithms* (`tqg.algorithms.oracular.electrical_resistance`)
- **Speedup**: **Exponential** in sparse expander networks — $\mathrm{poly}(\log n, d, c, 1/\phi, 1/\epsilon)$ quantum time versus $\Omega(n)$ classical algorithms [Wang, *QIC* 17, 987–1026 (2017) `[210]`], complemented by $\widetilde{\mathcal{O}}(n\sqrt{R_{s,t}}/\epsilon^{3/2})$ and $\widetilde{\mathcal{O}}(n\sqrt{R_{s,t}/\lambda_2}/\epsilon)$ upper bounds in $\mathcal{O}(\log n)$ space in the **adjacency query model** via approximate span programs [Ito & Jeffery, *Algorithmica* 81, 2158–2195 (2019) `[280]`].
- **Matching Optimality Lower Bound**: On bounded-degree bottleneck graphs with normalized spectral gap $\lambda_2(\mathcal{L}_G)$, any quantum algorithm requires $\Omega(1/\sqrt{\lambda_2})$ queries [Wang `[210]`, Theorem 8].

---

## 2. Ten Synthesis Strategies

| Method | Core Mathematical Mechanism | Primary Regime / Output Encoding |
| :--- | :--- | :--- |
| `wang_quantum_walk_kernel` | Wang's `[210]` augmented-hyperedge Szegedy walk $U_{\mathrm{Wang}} = (I - 2AA^\dagger)(2BB^\dagger - I)$ with sine-tapered QPE ($p_0 = (1 + \lambda_{\mathrm{reg}} R_{s,t})^{-1}$) | Sparse graphs (`wang_walk_qpe`) |
| `ito_jeffery_span_program` | Ito & Jeffery's `[280]` / Belovs' weighted adjacency-oracle span program $U(\mathcal{P}^\beta, G) = R_{\ker\tilde{A}_{\beta, K_n}} R_{H(G)}$ | Adjacency query model & $st$-connectivity (`span_program_qpe`) |
| `hhl_laplacian_pseudoinverse` | Wang–HHL `[210, 104]` QPE + $\sqrt{\gamma/\tilde{\lambda}_k}$ inversion + clean clock uncomputation | Sparse Laplacian $L_G \mathbf{v} = \mathbf{i}_{\mathrm{ext}}$ (`probability_p0`) |
| `qsvt_laplacian_resolvent` | $\mathcal{O}(\kappa \log(1/\epsilon))$ Neumann–Chebyshev polynomial Laplacian pseudoinverse block-encoding `[263, 433]` | $R_{s,t}$, Joule power, signed $V_{u,w}$ & signed $i_e$ (`hadamard_overlap`) |
| `electrical_flow_state_tomography` | Coherent Thomson minimum-energy flow state $|\theta\rangle \propto \sum_e \sqrt{r_e}\,i_e |e\rangle$ | Edge power share & spectral sparsification leverage (`flow_state_distribution`) |
| `heat_kernel_integrated_propagator` | Schwinger Laplace heat-kernel quadrature $\int_0^\infty e^{-t L_G}\Pi_{\mathbf{1}^\perp}\,dt$ & symbolic `SymPy` Pauli propagator | Differentiable Parameter-Shift & OpenQASM 3.0 (`hadamard_overlap`) |
| `cayley_hypercube_fourier_circuit` | Zero-Toffoli dipole preparation + Walsh–Hadamard $H^{\otimes q}$ exact spectral diagonalization | $N = 2^q$ Hypercubes $Q_q$ & $\mathbb{Z}_2^q$ Cayley networks (`probability_p0`) |
| `series_parallel_star_mesh_reducer` | Exact Kron Schur-complement $L_{\mathrm{red}} = L_{TT} - L_{TI} L_{II}^+ L_{IT}$ 2-qubit Toffoli-free interferometer | Series-parallel, ladder & terminal-compressed networks (`hadamard_overlap`) |
| `dqc1_foster_kirchhoff_trace` | One-clean-qubit $\mathsf{DQC1}$ purified edge-cut reflection $\frac{1}{2^{q_E}}\mathrm{Tr}(2\Pi_{\mathrm{im}(C_G^T)} - I)$ | Foster's topological invariant $\sum_e w_e R_e = n - c_{\mathrm{comp}}$ (`foster_dqc1_trace`) |
| `effective_resistance_qae` | Sine-tapered Brassard–Høyer–Mosca–Tapp Grover-QAE `[18]` | Heisenberg $\mathcal{O}(1/\epsilon)$ precision scaling (`qae_resistance_p0`) |

---

## 3. Python Library Quickstart

```python
import tqg

# 1. Exact Kirchhoff / Thomson / Dirichlet / Foster / Matrix-Tree / Cheeger analysis
ana = tqg.analyze_electrical_resistance("wheatstone_bridge_unbalanced")
print(ana["effective_resistance"], ana["foster_leverage_sum"], ana["matrix_tree_theorem_verified"])

# 2. 3D Unit Resistor Cube Q_3 (exact 5/6 Ohm across body diagonal) on Qiskit or Cirq
res_cube = tqg.estimate_effective_resistance(
    "resistor_cube_q3_body",
    method="cayley_hypercube_fourier_circuit",
    target_language="qiskit",
)

# 3. Signed bridge current i_(2->1) = -2/71 A on an unbalanced Wheatstone bridge
res_curr = tqg.estimate_edge_current(
    "wheatstone_bridge_unbalanced",
    probe_edge=(2, 1),
    method="qsvt_laplacian_resolvent",
)

# 4. Ito & Jeffery [280] Adjacency Span Program certifying connectivity vs disconnection
res_disc = tqg.estimate_electrical_resistance(
    "disconnected_two_components_4",
    method="ito_jeffery_span_program",
)
assert res_disc.diagnostics["estimated_st_connected"] is False

# 5. Analytical hypercube (N = 2^40 vertices!) & Fault-Tolerant Surface-Code QRE
ana_q40 = tqg.analyze_electrical_resistance("hypercube_q40")
qre = tqg.estimate_electrical_resistance_resources("hypercube_q20", method="wang_quantum_walk_kernel")
```

---

## 4. CLI & YAML Workflows

```bash
tqg info electrical_resistance
tqg launch configs/resistor_cube_fourier_qiskit.yaml
tqg launch configs/series_parallel_kron_cirq.yaml
tqg bench --algorithm electrical_resistance
tqg export configs/series_parallel_kron_cirq.yaml --format qir
```
