# Manual: Three-Manifold Invariants & Topological Quantum Field Theory in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Three-manifold Invariants** (`three_manifold_invariants`) as a composable, multi-SDK quantum subroutine covering every topological presentation, invariant family, and complexity regime in the Zoo entry and its cited literature (`[41, 42, 114, 115, 129, 510]`, Witten 1989, Reshetikhin & Turaev 1991, Turaev & Viro 1992, Dijkgraaf & Witten 1990, Jordan & Alagic 2011):

- **BQP-Complete Heegaard-Splitting Turaev–Viro Invariant** $\mathrm{TV}_{\mathcal{C}}(H_g \cup_h H_g) = |Z_{\mathcal{C}}(M)|^2$ via genus-$g$ Lickorish Dehn twists in $SU(2)_{r-2}$ and Fibonacci modular tensor categories (`ajkr_heegaard_concise`, `heegaard_hadamard_wrt`, `heegaard_swap_turaev_viro`, `fibonacci_heegaard_compact`).
- **Framed-Link Dehn Surgery Witten–Reshetikhin–Turaev (WRT) Invariant** $\tau_r(M_L)$ via Kirby $\Omega$-color $q$-deformed $SU(2)_q$ quantum spin networks (`gmr_surgery_spin_network`), verifying the Turaev–Walker theorem $|\tau_r(M)|^2 = \mathcal{D}^2 \mathrm{TV}_r^{\mathrm{TQFT}}(M)$ and rational $p/q$ Hirzebruch–Jung slam-dunk surgery.
- **DQC1-Complete Mapping-Torus Invariants** $Z_{\mathcal{C}}(M_h) = \mathrm{Tr}_{\mathcal{H}(\Sigma_g)}(\rho_{\mathcal{C}}(h))$ on one clean qubit plus a maximally mixed surface register (`dqc1_mapping_torus`).
- **Pachner-Invariant Tetrahedral $6j$ Triangulation State Sums** $\mathrm{TV}_r(\mathcal{T})$ (`turaev_viro_triangulation`).
- **Dijkgraaf–Witten Finite-Group Gauge Invariants** $Z_{\mathrm{DW}}^{G, \omega}(M)$ for cyclic ($\mathbb{Z}_m$ with 3-cocycle twists) and non-abelian ($S_3$) groups (`dijkgraaf_witten_gauge`).
- **3-Manifold Cohomology Betti Numbers** $b_p(M) = \dim H^p(M; \mathbb{R})$ ($p \in \{0, 1, 2, 3\}$) via supersymmetric de Rham–Hodge Laplacians $\Delta_p = d_{p-1} d_{p-1}^\dagger + d_p^\dagger d_p$ with optional Gibbs pre-thermalization and QPE / Single-Ancilla GQSP kernel projection (`manifold_hodge_qsvt`, `manifold_hodge_qpe`).

---

## 1. Quickstart: Heegaard Turaev–Viro & Dehn Surgery WRT in Qiskit & Cirq

```python
import cirq
import tqg

# 1. BQP-complete Genus-2 Lickorish Heegaard Turaev-Viro invariant in Cirq [Alagic et al., Zoo #129]
heeg_res = tqg.estimate_turaev_viro_invariant(
    "genus2_lickorish",
    presentation="heegaard",
    root_of_unity_r=5,
    method="ajkr_heegaard_concise",
    source_language="cirq",
    target_language="cirq",
)
print("TV_5(H_2 U_h H_2):", heeg_res.diagnostics["estimated_turaev_viro"])

# 2. Poincaré Homology Sphere Sigma(2, 3, 5) WRT invariant via Kirby-Color Surgery [Garnerone et al., Zoo #114]
wrt_res = tqg.estimate_wrt_invariant(
    "poincare_sphere",
    presentation="surgery",
    root_of_unity_r=5,
    normalization="s3",
    method="gmr_surgery_spin_network",
)
print(
    "tau_5(Sigma(2,3,5)):",
    complex(wrt_res.diagnostics["estimated_wrt_real"], wrt_res.diagnostics["estimated_wrt_imag"]),
)

# 3. Package as a composable Cirq Gate on arbitrary wires
sub = tqg.build_three_manifold_subroutine("lens_3_1", presentation="heegaard", source_language="cirq")
circuit = cirq.Circuit(sub.to_cirq_gate().on(*cirq.LineQubit.range(sub.num_qubits)))
```

---

## 2. Quickstart: Cross-Presentation Equivalence, Mapping Tori, Gauge Theory & Hodge Betti Numbers

```python
import tqg

# 1. Homeomorphic 3-manifold presentations (Heegaard == Surgery == 6j Triangulation) yield identical TV_r(M)!
for pres in ("heegaard", "surgery", "triangulation"):
    res = tqg.estimate_turaev_viro_invariant("lens_3_1", presentation=pres, root_of_unity_r=5, normalization="s3")
    print(f"L(3,1) [{pres:<13}] -> TV_5 = {res.diagnostics['estimated_turaev_viro']:.6f}")

# 2. DQC1-Complete Mapping Torus on Arnold's Anosov Torus Bundle [Jordan & Alagic 2011]
mt = tqg.estimate_wrt_invariant("arnold_cat_mapping_torus", presentation="mapping_torus", root_of_unity_r=5)

# 3. Cocycle-Twisted Z_3 & Non-Abelian S_3 Dijkgraaf-Witten Gauge Invariants [Dijkgraaf & Witten 1990]
dw = tqg.estimate_three_manifold_invariant(
    "lens_3_1",
    presentation="surgery",
    invariant_type="dijkgraaf_witten",
    gauge_group="z3",
    cocycle_twist=1,
)

# 4. Pre-Thermalized 3-Manifold Cohomology Betti Number b_1(S^2 x S^1) = 1 [Cade & Crichigno, Zoo #510]
betti = tqg.estimate_manifold_betti(
    "s2_x_s1",
    cohomology_degree=1,
    prethermalize_beta=1.2,
    method="manifold_hodge_qsvt",
)
print("Estimated b_1(S^2 x S^1):", betti.diagnostics["estimated_betti_number"])
```

---

## 3. Synthesis Methods Reference

| `method` | Presentation & Target Invariant | Complexity Regime | Key Zoo References |
| :--- | :--- | :--- | :--- |
| `ajkr_heegaard_concise` | Genus-$g$ Heegaard WRT & TV (control-free vacuum anchor!) | $\mathsf{BQP}$-complete ($r \ge 5, r \ne 6$) | Alagic, Jordan, König & Reichardt [129] |
| `heegaard_hadamard_wrt` | Controlled Lickorish Heegaard Hadamard test (+ symbolic $\theta$) | $\mathsf{BQP}$-complete | Alagic et al. [129], Freedman et al. [41, 42] |
| `heegaard_swap_turaev_viro` | Direct single-circuit two-copy SWAP test for $\mathrm{TV}_{\mathcal{C}}(M)$ | $\mathsf{BQP}$-complete | Alagic, Jordan, König & Reichardt [129] |
| `fibonacci_heegaard_compact` | Compact Fibonacci MTC spine ($\lceil\log_2\dim\mathcal{H}_{\mathrm{Fib}}(\Sigma_g)\rceil$ qubits) | $\mathsf{BQP}$-complete | Alagic et al. [129], Freedman et al. [41, 42] |
| `gmr_surgery_spin_network` | Framed-link Dehn surgery WRT & TV via Kirby $\Omega$-color $6j$ spin networks | Polynomial quantum time | Garnerone, Marzuoli & Rasetti [114], Kauffman & Lomonaco [115] |
| `dqc1_mapping_torus` | Mapping torus $M_h$ on 1 clean qubit + maximally mixed surface register | $\mathsf{DQC1}$-complete | Jordan & Alagic (2011) |
| `turaev_viro_triangulation` | Coherent edge-coloring quantum $6j$-symbol state-sum interferometer | $\mathsf{BQP}$-complete | Turaev & Viro (1992), Kauffman & Lomonaco [115] |
| `dijkgraaf_witten_gauge` | Flat $G$-bundle holonomy & 3-cocycle gauge circuit ($G \in \{\mathbb{Z}_m, S_3\}$) | `#P`-hard (general non-abelian $G$) / `P` (abelian) | Dijkgraaf & Witten (1990), Krovi & Russell [174] |
| `manifold_hodge_qsvt` | 3-manifold Betti numbers $b_p(M)$ ($p=0..3$) via GQSP kernel filter | $\mathsf{DQC1}$ / $\mathsf{BQP}$-hard | Cade & Crichigno (2024) [510] |
| `manifold_hodge_qpe` | 3-manifold Betti numbers $b_p(M)$ ($p=0..3$) via QPE kernel projection | $\mathsf{DQC1}$ / $\mathsf{BQP}$-hard | Cade & Crichigno (2024) [510] |
