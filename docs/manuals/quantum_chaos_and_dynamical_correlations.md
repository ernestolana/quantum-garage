# Manual: Quantum Chaos and Dynamical Correlations in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Quantum Chaos and Dynamical Correlations** (`quantum_chaos_and_dynamical_correlations`) as a composable, multi-SDK subroutine supporting Out-of-Time-Order Correlators (OTOCs, $\mathrm{OTOC}^{(k)}$), Haar-averaged and pure-state Loschmidt echoes (fidelity decay), $m$-time dynamical correlation functions, QPE coarse-grained Local Density of States (LDOS) spectral windows, Thermofield-Double thermally regulated OTOCs, and 1D Haar-random brickwork circuits with polynomial-time classical window propagation.

---

## 1. Quickstart: Infinite-Temperature DQC1 & Thermally Regulated OTOCs

```python
import tqg

ham = tqg.transverse_field_ising(3, j_coupling=1.0, h_field=0.8)

# 1. Infinite-temperature DQC1 OTOC via Swingle control-free interferometer [Zoo #607]
res_dqc1 = tqg.estimate_otoc(
    ham,
    time=0.9,
    operator_w="Z0",
    operator_v="X2",
    ensemble="infinite_temperature",
    method="swingle_interferometric",
    error_budget=1e-5,
)
print("Re[F(t)]:", res_dqc1.expectation_values[0])
print("Scrambling <[W(t),V]^2>/2:", res_dqc1.diagnostics["estimated_scrambling_commutator_sq"])

# 2. Maldacena-Shenker-Stanford Thermally Regulated OTOC on Thermofield Double
res_reg = tqg.estimate_otoc(
    ham,
    time=0.9,
    operator_w="Z0",
    operator_v="X2",
    ensemble="thermally_regulated",
    beta=1.25,
    method="tfd_purified_otoc",
)
print("Regulated F_reg(t):", res_reg.expectation_values[0])
```

---

## 2. Quickstart: Loschmidt Echoes, Multi-Time Correlators & LDOS

```python
import cirq
import tqg

heis = tqg.heisenberg_xyz(2, jx=1.0, jy=0.7, jz=1.2, hz=0.3)

# 1. Haar-averaged fidelity decay in Cirq [Poulin et al., Zoo #606]
echo = tqg.estimate_loschmidt_echo(
    heis,
    time=0.8,
    perturbation={"ZI": 0.8, "IX": 0.4},
    perturbation_strength=0.35,
    ensemble="infinite_temperature",
    source_language="cirq",
    target_language="cirq",
)
print("Haar-averaged fidelity F_bar(t):", echo.diagnostics["estimated_haar_averaged_fidelity"])

# 2. QPE Local Density of States spectral window overlaps [Emerson et al., Zoo #610]
ldos = tqg.estimate_dynamical_correlator(
    heis,
    correlation_type="ldos",
    perturbation={"ZI": 0.8},
    perturbation_strength=0.3,
    method="ldos_qpe",
    qpe_ancillas=4,
)
print("Coarse-grained LDOS bins:", ldos.density_matrix.diagonal().real.round(4))

# 3. Provably polynomial-time 60-qubit 1D Haar brickwork OTOC^(1) [Lewis et al., Zoo #611]
bw = tqg.estimate_1d_brickwork_otoc_classical(60, depth=5, operator_w="Z30", operator_v="X32")
print("60-qubit 1D brickwork OTOC^(1):", bw["otoc_estimate"])
```

---

## 3. Synthesis Methods Reference

| `method` | Primary Observables | Auxiliary Qubits | Key Zoo References |
| :--- | :--- | :--- | :--- |
| `swingle_interferometric` | 4-point OTOC ($k=1$, zero controlled $e^{-iHt}$!) | 1 probe ($+n$ bath for DQC1/thermal) | Swingle, Bentsen, Schleier-Smith & Hayden [607] |
| `dqc1_hadamard_trace` | $\mathrm{OTOC}^{(k)}$ ($k \ge 1$) & Loschmidt Echo | 1 clean DQC1 qubit ($+n$ purifying bath) | Knill–Laflamme (1998), Poulin et al. [606], Roy Moulik–Strelchuk [608] |
| `direct_echo` | Pure-state Loschmidt Echo $M(t)\|\psi_0\rangle$ | **0** ancilla qubits | Poulin, Blume-Kohout, Laflamme & Ollivier [606] |
| `tfd_purified_otoc` | Parallel transpose-channel regulated OTOC | 1 probe $+ n$ TFD bath | Maldacena, Shenker & Stanford (2016), Swingle et al. [607] |
| `pedernales_multitime` | $m$-time dynamical correlators ($m \ge 2$) | 1 probe ($+n$ bath for mixed/DQC1) | Pedernales et al. [609], Somma et al. (2002) |
| `ldos_qpe` | Coarse-grained Local Density of States (LDOS) | $m_{\text{pe}}$ QPE window qubits | Emerson, Lloyd, Poulin & Cory [610] |
| `swap_twirled_otoc` | Phase-insensitive $\|C\|^2$ & $\bar{F}_{\text{Haar}}(t)$ | 1 probe + doubled system copy | Poulin et al. [606], Hosur, Qi, Roberts & Yoshida (2016) |
| `gqsp_interferometric` | Optimal $\mathcal{O}(\alpha t + \log(1/\epsilon))$ OTOC & Echo | 1 probe + GQSP block ancillas | Motlagh & Wiebe (2024), Low & Chuang [382] |
| `haar_brickwork` | 1D Haar-random $U(4)$ brickwork $\mathrm{OTOC}^{(1)}$ | 1 probe ($+n$ bath) + classical window [611] | Lewis, Mele, de Wolf, McClean & Abbas (2026) [611] |
