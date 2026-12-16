"""Example 04: Preparing Eigenstates and Thermal States across Qiskit & Cirq.

Demonstrates TQG's second Quantum Algorithm Zoo reference implementation
(`preparing_eigenstates_and_thermal_states`) across eigenstate filtering,
amplitude amplification, purified & mixed Gibbs states, and KMS Lindblad sampling.
"""

from __future__ import annotations

import tqg


def main() -> None:
    h2 = tqg.h2_molecular_hamiltonian("2qubit")
    thermo = tqg.analyze_spectrum_and_thermodynamics(h2, beta=2.0)
    print(
        f"1. H2 Exact Ground Energy E0 = {thermo['ground_energy']:.6f}, "
        f"Thermal U(beta=2.0) = {thermo['internal_energy']:.6f}, "
        f"F(beta=2.0) = {thermo['helmholtz_free_energy']:.6f}"
    )

    # Ground state via Single-Ancilla QSVT Chebyshev Filter + BHMT Amplitude Amplification
    gs_res = tqg.prepare_eigenstate(
        h2,
        method="qsvt_chebyshev",
        observables=[h2],
        error_budget=1e-6,
        amplify=True,
    )
    print(
        f"2. QSVT Ground State (Amplified): fidelity={gs_res.fidelity_vs_exact:.8f}, "
        f"<H>={gs_res.expectation_values[0]:.6f}, P_succ={gs_res.post_selection_probability:.4f}"
    )

    # First excited state via Coherent QPE Projection
    exc_res = tqg.prepare_eigenstate(
        h2,
        state_type="excited_state",
        eigenstate_index=1,
        method="qpe_projection",
        observables=[h2],
        error_budget=1e-4,
    )
    print(
        f"3. QPE Excited State (k=1): fidelity={exc_res.fidelity_vs_exact:.6f}, "
        f"<H>={exc_res.expectation_values[0]:.6f} (exact E1={thermo['first_excited_energy']:.6f})"
    )

    # Mixed Gibbs Thermal State in Cirq via Zero-Post-Selection Unitary QITE on Thermofield Double
    tfim = tqg.transverse_field_ising(2, j_coupling=1.0, h_field=0.6)
    tfim_th = tqg.analyze_spectrum_and_thermodynamics(tfim, beta=1.25)
    gibbs_cirq = tqg.prepare_thermal_state(
        tfim,
        beta=1.25,
        method="qite",
        source_language="cirq",
        target_language="cirq",
        observables=[tfim],
    )
    print(
        f"4. Cirq Native Unitary-QITE Gibbs State (beta=1.25): "
        f"Uhlmann fidelity={gibbs_cirq.fidelity_vs_exact:.6f}, "
        f"<H>_beta={gibbs_cirq.expectation_values[0]:.6f} (exact={tfim_th['internal_energy']:.6f})"
    )

    # Noncommutative KMS Operator Fourier Transform Gibbs Sampler (Chen et al. 2023/2025)
    oft_res = tqg.prepare_thermal_state(
        tfim,
        beta=1.25,
        method="oft_gibbs_sampler",
        observables=[tfim],
        error_budget=1e-4,
    )
    print(
        f"5. KMS OFT Gibbs Sampler: Uhlmann fidelity={oft_res.fidelity_vs_exact:.6f}, "
        f"<H>_beta={oft_res.expectation_values[0]:.6f}"
    )


if __name__ == "__main__":
    main()
