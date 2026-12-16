"""End-to-end demonstration of *Class Group* (`class_group`) in The Quantum Garage (TQG).

Showcases:
1. Exact Gauss reduced binary quadratic form enumeration & Smith Normal Form (SNF)
   decomposition for cyclic (Delta = -23, Cl ~= Z/3Z) and non-cyclic (Delta = -84,
   Cl ~= Z/2Z x Z/2Z; Delta = -255, Cl ~= Z/2Z x Z/6Z) imaginary quadratic fields.
2. Multi-SDK synthesis parity (Qiskit, Cirq, PennyLane, Qrisp) on zero-Toffoli dyadic
   and differentiable 2-qubit ideal-class interferometers.
3. Fault-tolerant logical & surface-code physical resource estimation for Hallgren [50]
   (2048-bit VDF imaginary quadratic class group) vs Biasse & Song [329] (arbitrary-degree
   degree-16 512-bit number field).
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Exact Class Group Analysis (Cyclic, Non-Cyclic, Cyclotomic) ===")
    for inst in ("iq_disc_neg23_h3", "iq_disc_neg84_z2xz2", "iq_disc_neg255_z2xz6", "cyclotomic_q_zeta23_h3"):
        ana = tqg.analyze_class_group(inst)
        ex = ana["exact_invariants"]
        print(
            f"  {inst:26s} -> deg={ana['field_degree']:2d}, h={ex['class_number']:2d}, "
            f"Cl(O_K) ~= {ex['structure_string']}"
        )

    print("\n=== 2. Multi-SDK Execution & Parity (Zero-Toffoli Dyadic Class Group Circuit) ===")
    for sdk in ("qiskit", "cirq", "pennylane", "qrisp"):
        res = tqg.estimate_class_group(
            "iq_disc_neg39_h4_cyclic",
            method="compiled_dyadic_class_group_circuit",
            source_language=sdk,
        )
        print(
            f"  SDK={sdk:9s}: qubits={res.resources['num_qubits']}, "
            f"2Q={res.resources['two_qubit_gates']}, h={res.diagnostics['class_number']}"
        )

    print("\n=== 3. Fault-Tolerant QRE (Hallgren [50] vs Biasse & Song [329]) ===")
    rep_iq = tqg.estimate_class_group_resources(
        "iq_vdf_2048bit",
        method="hallgren_class_group_hsp",
        error_budget=1e-6,
    )
    rep_arb = tqg.estimate_class_group_resources(
        "arbitrary_degree_deg16_512bit",
        method="biasse_song_s_unit_class_group_hsp",
        error_budget=1e-6,
    )
    print(
        f"  Hallgren [50] 2048-bit IQ: logical_qubits={rep_iq.total_logical_qubits}, "
        f"toffoli={rep_iq.toffoli_gates:,}, d_sc={rep_iq.surface_code_distance}"
    )
    print(
        f"  Biasse-Song [329] deg-16 512-bit: logical_qubits={rep_arb.total_logical_qubits}, "
        f"toffoli={rep_arb.toffoli_gates:,}, d_sc={rep_arb.surface_code_distance}"
    )


if __name__ == "__main__":
    main()
