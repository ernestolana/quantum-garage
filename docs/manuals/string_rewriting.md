# Manual: String Rewriting, Thue / Semi-Thue Grammars & $\mathsf{PromiseBQP}$ Path Differences in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **String Rewriting** (`string_rewriting`, Category: *Approximation and Simulation Algorithms*, Speedup: *Superpolynomial*) as a composable, multi-SDK quantum subroutine covering every combinatorial, formal-grammar, random-walk, and quantum linear-algebra paradigm in the Zoo entry and its cited literature (`[58, 59]`, plus `[18, 60, 244, 263, 382, 433]`, Chomsky 1959, and Motlagh & Wiebe 2024):

- **Janzing–Wocjan $\mathsf{PromiseBQP}$-Complete Derivation-Path Difference $\Delta(m)$**
  $$\Delta(m) = N_m(s \to t) - N_m(s \to t') = \langle t | H_{\mathcal{R}}^m | s \rangle - \langle t' | H_{\mathcal{R}}^m | s \rangle$$
  for symmetric length-preserving $k$-local Thue string rewriting systems $\mathcal{R} = \{u_r \leftrightarrow v_r\}$ on $\Sigma^L$, determining $\mathrm{sign}(\Delta(m)) \in \{+1, -1\}$ under the uniform growth ($|\Delta(n)| \le c^n$) and gap ($|\Delta(m)| \ge \varepsilon c^m$) promises [Janzing & Wocjan (2010), Zoo #59, `arXiv:0705.1180`].
- **Zero-Toffoli Three-String Endpoint Interferometer** preparing $\frac{1}{\sqrt{2}}(|0\rangle_{\mathrm{probe}}\frac{|t\rangle - |t'\rangle}{\sqrt{2}} + |1\rangle_{\mathrm{probe}}|s\rangle)$ using **only 1Q/2Q Clifford gates (`H`, `X`, `CX`, `CH`, `CZ`) and zero 3-qubit Toffolis** for any string length $L$.
- **Quadratically Accelerated $\mathcal{O}(\sqrt{m \log(1/\epsilon)})$ Chebyshev-GQSP/QSVT Rewriting Walks** (`chebyshev_qsvt_rewriting`) and **Uncontrolled Janzing–Wocjan QPE** (`janzing_wocjan_qpe`) decoding the entire trajectory $\{\Delta(0), \dots, \Delta(m)\}$ from a single circuit.
- **$\mathsf{BQP}$-Complete Sparse Rewriting-Graph Random-Walk Mixing & Continuous-Time Decay** $(P_{\mathcal{R}}^m)_{t,s} - (P_{\mathcal{R}}^m)_{t',s}$ and $\langle t | e^{-\mathcal{L}_{\mathcal{R}} T} | s \rangle - \langle t' | e^{-\mathcal{L}_{\mathcal{R}} T} | s \rangle$ [Janzing & Wocjan (2006), Zoo #58, `arXiv:quant-ph/0610235`].
- **Directed Irreversible Semi-Thue Grammars ($u \to v$)** via **Ballistic Feynman-Clock Hermitian Dilations** (`jordan_wielandt_semi_thue`), control-free `PREP` Pauli LCUs (`cfree_pauli_rewriting_lcu`), and $m$-step rule block-encodings (`sequential_rule_block_encoding`).
- **Context-Free Grammars (CFGs) in Chomsky Normal Form & Pushdown Automata (PDA)** (`cfg_pda_configuration_walk`) paired with exact $\mathcal{O}(L^3 |P|)$ CYK inside-chart parse-tree counting, plus **Character-Purified $\mathsf{DQC1}$ Closed-Loop Derivation Traces** (`dqc1_closed_derivation_trace`) eliminating spectator-symbol leakage when $|\Sigma| < 2^{q_{\mathrm{sym}}}$.

---

## 1. Quickstart: $\mathsf{PromiseBQP}$ Path Differences & Janzing–Wocjan QPE

```python
import cirq
import tqg

# 1. Estimate Delta(3) = N_3("0100"->"0101") - N_3("0100"->"1111") = 17 - 3 = +14 [Zoo #59]
res = tqg.estimate_rewriting_path_difference(
    "janzing_wocjan_bqp_4",
    steps=3,
    method="chebyshev_qsvt_rewriting",
)
print("Delta(3):", res.diagnostics["estimated_rewriting_real"], "sign:", res.diagnostics["estimated_delta_sign"])

# 2. Decode the entire trajectory {Delta(0), Delta(1), Delta(2), Delta(3)} in one QPE circuit
qpe = tqg.estimate_string_rewriting("janzing_wocjan_bqp_4", steps=3, method="janzing_wocjan_qpe", qpe_ancillas=6)
print("Trajectory:", qpe.diagnostics["estimated_delta_trajectory"])

# 3. Export as a native Cirq TQGSubroutineGate on arbitrary LineQubits
sub = tqg.build_string_rewriting_subroutine("janzing_wocjan_bqp_4", steps=3, source_language="cirq")
circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq.LineQubit.range(sub.num_qubits)))
```

---

## 2. Quickstart: Directed Semi-Thue Clocks, CFGs & High-Scale Word Problems

```python
import tqg

# 1. Directed Semi-Thue bubble-sort grammar ("10"->"01", "11"->"10") via Ballistic Feynman Clock
semi = tqg.estimate_string_rewriting("semi_thue_directed_4", steps=3, method="jordan_wielandt_semi_thue")
print("Directed paths N_3(1100 -> 0011):", semi.diagnostics["estimated_rewriting_real"])

# 2. Ambiguous Catalan Context-Free Grammar (S -> S S | a) with CYK inside-chart verification
cfg = tqg.estimate_string_rewriting("cfg_catalan_ambiguous", method="cfg_pda_configuration_walk")
print("Catalan parse-tree diff:", cfg.diagnostics["estimated_rewriting_real"])

# 3. Analytical Parikh invariants & QRE scaling on 500-character strings (2^500 state space!)
ana_500 = tqg.analyze_string_rewriting("binary_swap_L500", steps=40)
qre_500 = tqg.estimate_string_rewriting_resources("binary_swap_L500", steps=40)
```

---

## 3. Synthesis Methods Reference

| `method` | Grammar Family & Target | Complexity Regime | Key References |
| :--- | :--- | :--- | :--- |
| `chebyshev_qsvt_rewriting` | Symmetric Thue $\Delta(m), N_m(s\to t)$ via $\mathcal{O}(\sqrt{m\log(1/\epsilon)})$ GQSP walk | $\mathsf{PromiseBQP}$-complete | Janzing & Wocjan [59], Gilyén et al. [433], Motlagh & Wiebe (2024) |
| `janzing_wocjan_qpe` | Uncontrolled QPE on $e^{i\pi H_{\mathcal{R}}/b_{\mathrm{eff}}}$ decoding $\{\Delta(n)\}_{n=0}^m$ | $\mathsf{PromiseBQP}$-complete | Janzing & Wocjan (2010) [59] |
| `cfree_pauli_rewriting_lcu` | Control-free `PREP` Pauli-algebra LCU for $(H_{\mathcal{R}})^m$ & $(T_{\mathcal{R}})^m$ | Exact $m$-step LCU | Berry et al. [244], Childs et al. [263] |
| `local_rule_brickwork_trotter` | Translationally invariant brickwork Cauchy LCU + symbolic `SymPy` $\theta$ | $\mathrm{poly}(L, m)$ local gates | Janzing & Wocjan [59], Childs et al. [263] |
| `sequential_rule_block_encoding` | Step-by-step rule-position block-encoding $(U_{\mathcal{R}})^m$ | Thue & Semi-Thue | Low & Chuang [382] |
| `random_walk_mixing_rewriting` | Discrete $(P_{\mathcal{R}}^m)_{t,s}-(P_{\mathcal{R}}^m)_{t',s}$ & continuous $e^{-\mathcal{L}_{\mathcal{R}} T}$ | $\mathsf{BQP}$-complete | Janzing & Wocjan (2006) [58] |
| `jordan_wielandt_semi_thue` | Ballistic Feynman-clock Hermitian dilation $H_{\mathrm{clock}}$ for directed $u \to v$ | Exact Semi-Thue GQSP | Janzing & Wocjan [59, 60], QSVT [433] |
| `cfg_pda_configuration_walk` | Chomsky Normal Form CFG / Pushdown Automaton derivation overlap + CYK | Formal grammar / PDA | Zoo String Rewriting, Chomsky (1959) |
| `dqc1_closed_derivation_trace` | Character-purified $\mathsf{DQC1}$ trace $|\Sigma|^{-L}\mathrm{Tr}_{\Sigma^L}(H_{\mathcal{R}}^m)$ | $\mathsf{DQC1}$ | Janzing & Wocjan [59] |
| `qae_rewriting_amplitude` | Sign-preserving coherent Grover-QAE over rewriting overlap oracle | $\mathcal{O}(1/\epsilon)$ Heisenberg | Brassard, Høyer, Mosca & Tapp [18] |
