"""End-to-end showcase of *Factoring* (`factoring`) across
Qiskit, Cirq, PennyLane, and Qrisp:
1. Shor [82, 125] Order-Finding QFT, Kitaev Clean-Ancilla Character QPE & Zero-Toffoli CNOT Involution
2. Ekera-Hastad [384] / Gidney-Ekera [431] Short-DLP RSA Factoring & Grosshans et al. [271] Safe Semiprimes
3. Regev (arXiv:2308.06572) Multidimensional Gaussian LLL Lattice Factoring, GEECM [366] & BBM [386] Sieve
4. Exact 64-bit Cunningham 2^64 - 1 Factorization & RSA-2048 Fault-Tolerant QRE [431]
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Shor [82, 125] Order-Finding, Kitaev Character QPE & Zero-Toffoli Involution ===")
    for inst_name, method_name, sdk in (
        ("shor_15_canonical", "shor_order_finding_qft", "qiskit"),
        ("shor_21_semiprime", "kitaev_eigenstate_order_qpe", "qiskit"),
        ("shor_15_involution_a4", "compiled_modular_involution_qpe", "cirq"),
    ):
        res = tqg.estimate_factoring(inst_name, method=method_name, target_language=sdk)
        print(
            f"  {inst_name:<22} ({method_name:<32}, {sdk}): "
            f"factors = {res.diagnostics['estimated_factors']} "
            f"(exact = {res.diagnostics['exact_prime_factors']})"
        )

    print("\n=== 2. Ekera-Hastad [384] Short-DLP RSA & Grosshans [271] Odd-Order Safe Semiprime ===")
    res_eh = tqg.estimate_rsa_factoring("ekera_hastad_33", method="ekera_hastad_short_dlp_factoring")
    res_safe = tqg.estimate_safe_semiprime_factoring("grosshans_safe_77", method="grosshans_safe_semiprime_single_query")
    print(
        f"  ekera_hastad_33 (N=33) : factors = {res_eh.diagnostics['estimated_factors']} "
        f"(short d = {res_eh.diagnostics.get('estimated_short_dlp_d')}) | "
        f"grosshans_safe_77 (N=77, odd r=15) : factors = {res_safe.diagnostics['estimated_factors']}"
    )

    print("\n=== 3. Regev Multidimensional Gaussian LLL, Grover-ECM [366] & BBM [386] Sieve ===")
    res_reg = tqg.estimate_regev_factoring("regev_lattice_35", method="regev_multidimensional_gaussian_lattice")
    res_ecm = tqg.estimate_ecm_factoring("geecm_multiprime_105", method="grover_elliptic_curve_ecm")
    res_bbm = tqg.estimate_factoring("bbm_smooth_sieve_35", method="bernstein_biasse_mosca_low_resource")
    print(
        f"  Regev 2D Gaussian (N=35) : factors = {res_reg.diagnostics['estimated_factors']} "
        f"(z = {res_reg.diagnostics.get('relation_vector_z')}) | "
        f"GEECM (N=105) : {res_ecm.diagnostics['estimated_factors']} | "
        f"BBM Sieve (N=35) : {res_bbm.diagnostics['estimated_factors']}"
    )

    print("\n=== 4. Exact 64-bit Cunningham 2^64 - 1 & RSA-2048 Fault-Tolerant QRE [431] ===")
    ana_c64 = tqg.analyze_factoring("cunningham_2p64_minus1")
    qre_ge = tqg.estimate_factoring_resources("rsa_2048", method="ekera_hastad_short_dlp_factoring")
    qre_reg = tqg.estimate_factoring_resources("rsa_2048", method="regev_multidimensional_gaussian_lattice")
    print(
        f"  2^64 - 1 primes ({len(ana_c64['prime_factors'])}) = {ana_c64['prime_factors']} "
        f"(good-base prob = {ana_c64['shor_good_base_probability_exact']:.6f}) | "
        f"RSA-2048 Gidney-Ekera QRE: logical_qubits={qre_ge.total_logical_qubits}, "
        f"toffolis={qre_ge.toffoli_gates:,}, phys_qubits={qre_ge.physical_qubits_est:,} | "
        f"Regev RSA-2048 toffolis/run={qre_reg.toffoli_gates:,}"
    )


if __name__ == "__main__":
    main()
