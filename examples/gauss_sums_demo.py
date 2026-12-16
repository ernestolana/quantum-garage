"""End-to-end demonstration of *Gauss Sums* (`gauss_sums`) in The Quantum Garage (TQG).

Showcases:
1. Exact Gauss-sum algebraic invariants across prime fields (Weil |G| = sqrt(p) & Gauss
   quadratic sign law), extension fields F_{p^r} (non-cyclic additive group & Davenport-Hasse
   theorem), composite finite rings Z/NZ (non-cyclic units, imprimitive zeros, Ramanujan sums),
   DLP <=_P GaussSum [90], Geraci-Lidar [47] Potts/McEliece cyclic weights, and Tal [620, 621]
   cyclotomic Jacobi-sum modular factorials n! mod p and n! mod p^2.
2. Multi-SDK synthesis parity (Qiskit, Cirq, PennyLane, Qrisp) on zero-Toffoli dyadic and
   differentiable 2-qubit Gauss-phase interferometers.
3. Cryptographic-scale Fault-Tolerant QRE for van Dam & Seroussi [90] (2048-bit prime field &
   GF(2^256) trace-dual binary extension) and Tal [620] sub-sqrt(p) modular factorials.
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Exact Gauss Sum & Reduction Analysis (Fields, Rings, Potts, Factorials) ===")
    for inst in (
        "f5_quartic_primitive",
        "f7_quadratic_imaginary",
        "gf9_davenport_hasse_lifted",
        "ring_z8_primitive_even",
        "ring_z15_ramanujan_sum",
        "dlp_via_gauss_f11",
        "potts_iccc_gf9_index2",
        "tal_factorial_p13_d3",
    ):
        ana = tqg.analyze_gauss_sums(inst)
        ex = ana["exact_invariants"]
        print(
            f"  {inst:28s} -> |R|={ana['cardinality']:2d}, "
            f"G = {ex['gauss_sum_real']:+.4f} {ex['gauss_sum_imag']:+.4f}i, "
            f"|G|/sqrt(|R|) = {ex['normalized_magnitude']:.4f}"
        )

    print("\n=== 2. Multi-SDK Execution & Parity (Zero-Toffoli Dyadic Gauss Circuit) ===")
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        res = tqg.estimate_gauss_sums(
            "f5_quartic_primitive",
            method="compiled_dyadic_gauss_circuit",
            source_language=sdk,
        )
        print(
            f"  SDK={sdk:9s}: qubits={res.resources['num_qubits']}, "
            f"2Q={res.resources['two_qubit_gates']}, |G|={res.diagnostics['gauss_sum_magnitude']:.4f}"
        )

    print("\n=== 3. Fault-Tolerant QRE (van Dam-Seroussi [90] & Tal [620]) ===")
    rep_vds = tqg.estimate_gauss_sums_resources(
        "fp_gauss_2048bit",
        method="vandam_seroussi_qpe",
        error_budget=1e-6,
    )
    rep_gf2 = tqg.estimate_gauss_sums_resources(
        "gf2_ext_256",
        method="binary_extension_trace_fourier",
        error_budget=1e-6,
    )
    rep_tal = tqg.estimate_gauss_sums_resources(
        "tal_factorial_512bit",
        method="tal_jacobi_factorial_qpe",
        error_budget=1e-6,
    )
    print(
        f"  van Dam-Seroussi [90] 2048-bit F_p: logical_qubits={rep_vds.total_logical_qubits}, "
        f"toffoli={rep_vds.toffoli_gates:,}, d_sc={rep_vds.surface_code_distance}"
    )
    print(
        f"  van Dam-Seroussi [90] GF(2^256):    logical_qubits={rep_gf2.total_logical_qubits}, "
        f"toffoli={rep_gf2.toffoli_gates:,}, d_sc={rep_gf2.surface_code_distance}"
    )
    print(
        f"  Tal [620] 512-bit Modular Factorial: logical_qubits={rep_tal.total_logical_qubits}, "
        f"toffoli={rep_tal.toffoli_gates:,}, d_sc={rep_tal.surface_code_distance}"
    )


if __name__ == "__main__":
    main()
