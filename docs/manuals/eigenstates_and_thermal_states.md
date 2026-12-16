# Manual: Preparing Eigenstates and Thermal States in TQG

**The Quantum Garage (TQG)** implements the Quantum Algorithm Zoo entry **Preparing Eigenstates and Thermal States** (`preparing_eigenstates_and_thermal_states`) as a first-class, multi-SDK subroutine supporting ground states, excited/interior eigenstates, canonical Gibbs thermal states ($\rho_\beta = e^{-\beta H}/Z(\beta)$ and purified Thermofield-Double states $|\Psi_\beta\rangle_{AB}$), sequential MPS tensor-network states, and open-system Lindbladian equilibrium states.

---

## 1. Quickstart: Ground & Excited Eigenstates

```python
import tqg

h2 = tqg.h2_molecular_hamiltonian("2qubit")

# 1. Ground state via Single-Ancilla QSVT Chebyshev Filter + BHMT Amplitude Amplification
gs = tqg.prepare_eigenstate(
    h2,
    method="qsvt_chebyshev",
    observables=[h2],
    error_budget=1e-6,
    amplify=True,
)
print("Ground-state fidelity:", gs.fidelity_vs_exact, "<H>:", gs.expectation_values[0])

# 2. First excited eigenstate (k = 1) via Coherent QPE Projection
exc = tqg.prepare_eigenstate(
    h2,
    state_type="excited_state",
    eigenstate_index=1,
    method="qpe_projection",
    observables=[h2],
)
print("Excited-state fidelity:", exc.fidelity_vs_exact, "<H>:", exc.expectation_values[0])
```

---

## 2. Quickstart: Mixed & Purified Gibbs Thermal States

```python
import cirq
import tqg

tfim = tqg.transverse_field_ising(2, j_coupling=1.0, h_field=0.6)

# Mixed reduced Gibbs state rho_beta = exp(-beta H) / Z(beta) on n = 2 qubits (executed natively in Cirq)
mixed_res = tqg.prepare_thermal_state(
    tfim,
    beta=1.25,
    thermal_representation="mixed",
    method="qite",
    source_language="cirq",
    target_language="cirq",
    observables=[tfim],
)
print("Uhlmann Gibbs fidelity:", mixed_res.fidelity_vs_exact)

# Purified Thermofield-Double subroutine |\Psi_beta>_{AB} on 2n = 4 qubits, exported as a Cirq Gate
tfd_sub = tqg.build_thermal_state_subroutine(
    tfim,
    beta=1.25,
    thermal_representation="purified",
    method="mps_sequential",
)
tfd_gate = tfd_sub.to_cirq_gate()
circuit = cirq.Circuit(tfd_gate.on(*cirq.LineQubit.range(4)))
```

---

## 3. Synthesis Methods Reference

| `method` | Target States | Auxiliary Qubits | Key Zoo References |
| :--- | :--- | :--- | :--- |
| `qsvt_chebyshev` | Ground, Excited ($E_*$), Thermal (Mixed/TFD) | $m_{\text{blk}} + 1$ (+ $n$ bath for thermal) | Gilyén et al. [433], Poulin–Wocjan [121], Chowdhury–Somma [307] |
| `qite` | Ground, Excited (folded), Thermal (Mixed/TFD) | **0** post-selection ancillas ($+n$ bath for thermal) | Motta et al., *Nature Physics* 2020 [533] |
| `adiabatic` | Ground, Thermal (Ge–Molnár–Cirac TFD parent) | **0** post-selection ancillas ($+n$ bath for thermal) | Aspuru-Guzik et al. [102], Ge–Molnár–Cirac [325] |
| `qpe_projection` | Ground & Excited ($k \ge 0$) | $m_{\text{pe}}$ phase ancillas | Aspuru-Guzik et al. [102], Berry et al. [380], Poulin et al. [381] |
| `lcu_time_filter` | Ground, Excited ($E_*$), Thermal | $\lceil\log_2(2M+1)\rceil$ LCU ancillas | Ge, Tura & Cirac [373], Chowdhury & Somma [307] |
| `oft_gibbs_sampler` | Mixed Gibbs & Lindbladian `steady_state` | $\le n$ Stinespring bath `discard_qubits` | Chen, Kastoryano, Brandão & Gilyén [457, 500, 619], Ramusat–Savona [430] |
| `thermal_gradient_descent` | Ground & Local Energy Minima | $\le n$ Stinespring bath `discard_qubits` | Chen, Huang, Preskill & Zhou, *Nature Physics* 2025 [594] |
| `mps_sequential` | Ground, Excited, Thermal (Mixed/TFD) | **0** post-selection ancillas | Schön, Solano, Verstraete, Cirac & Wolf [323–328] |
| `variational_free_energy` | Ground, Excited, Thermal (concrete or `SymPy`) | **0** post-selection ancillas | Martyn & Swingle (2019), Autoregressive Free-Energy VQE |
| `exact_state` | Exact reference baseline + `resource_only` QRE | **0** post-selection ancillas | Scales analytically to 10,000+ logical qubits |
