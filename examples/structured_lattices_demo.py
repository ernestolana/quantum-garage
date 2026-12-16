"""End-to-end demonstration of *Algebraically Structured Lattice Problems*
(`structured_lattices` / `algebraically_structured_lattice_problems`) in The Quantum Garage (TQG).

Showcases:
1. Exact canonical Minkowski covolume identities det(psi(I)) = N(I) sqrt(|Delta_K|), AM-GM &
   Minkowski bounds, CDPR16 [596] cyclotomic log-unit Babai CVP short-generator recovery,
   CDW21 [597] Stickelberger class relations (including Kummer's Q(zeta_23), h_23 = 3),
   BR20 [600] Twisted-PHS Ostrowski product formula, and rank-k O_K-module Steinitz covolumes.
2. Multi-SDK synthesis parity (Qiskit, Cirq, PennyLane, Qrisp) on zero-Toffoli dyadic
   log-unit Fourier circuits.
3. Cryptographic-scale Fault-Tolerant QRE for FHE cyclotomic ideal lattices (m=2048, n=1024)
   and Kyber-scale rank-3 module lattices (768D).
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Exact Structured Lattice & Number-Field Analysis (CDPR16, CDW21, Twisted-PHS, Modules) ===")
    for inst in (
        "cyc_m8_short_generator",
        "cyc_m12_composite_conductor_svp",
        "cyc_m9_prime_power_svp",
        "iq_d15_nonprincipal_ideal_svp",
        "rq_d13_twisted_phs_svp",
        "cubic_cbrt2_phs_ideal_svp",
        "module_rank2_zi_svp",
    ):
        ana = tqg.analyze_structured_lattices(inst)
        ex = ana["exact_invariants"]
        print(
            f"  {inst:32s} -> dim={ana['lattice_dimension']:2d}, "
            f"covol={ex['covolume']:8.3f}, lambda_1={ex['lambda1_exact']:.4f}, "
            f"approx_factor={ex['approximation_factor_achieved']:.4f}"
        )

    ana_m23 = tqg.analyze_structured_lattices("cyc_m23_stickelberger_nonprincipal")
    st = ana_m23["exact_invariants"]["stickelberger_info"]
    print(
        f"  Kummer Stickelberger Q(zeta_23) [597]: h_23=3, ||theta_2||_1={st['theta_c_l1_norm']}, "
        f"weight_verified={st['stickelberger_weight_identity_verified']}"
    )

    print("\n=== 2. Multi-SDK Execution & Parity (Zero-Toffoli Dyadic Log-Unit Circuit) ===")
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        res = tqg.estimate_structured_lattices(
            "cyc_m8_short_generator",
            method="compiled_dyadic_log_unit_circuit",
            source_language=sdk,
        )
        print(
            f"  SDK={sdk:9s}: qubits={res.resources['num_qubits']}, "
            f"2Q={res.resources['two_qubit_gates']}, "
            f"recovered_norm={res.diagnostics['recovered_short_vector_norm']:.4f}"
        )

    print("\n=== 3. Fault-Tolerant QRE (CDPR16 [596], CDW21 [597] & Module-SVP) ===")
    rep_fhe = tqg.estimate_structured_lattices_resources(
        "cyc_m2048_crypto_1024d",
        method="cdw_stickelberger_ideal_svp_hsp",
        error_budget=1e-6,
    )
    rep_mod = tqg.estimate_structured_lattices_resources(
        "module_lwe_kyber_k3_n256",
        method="module_to_ideal_filtration_qpe",
        error_budget=1e-6,
    )
    print(
        f"  CDW21 [597] m=2048 (1024D Ideal-SVP): logical_qubits={rep_fhe.total_logical_qubits}, "
        f"toffoli={rep_fhe.toffoli_gates:,}, d_sc={rep_fhe.surface_code_distance}"
    )
    print(
        f"  Module-SVP (k=3, n=256 -> 768D):      logical_qubits={rep_mod.total_logical_qubits}, "
        f"toffoli={rep_mod.toffoli_gates:,}, d_sc={rep_mod.surface_code_distance}"
    )


if __name__ == "__main__":
    main()
