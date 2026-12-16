"""Example 06: Knot Invariants, HOMFLY-PT, Quantum Doubles & Khovanov Homology across Qiskit & Cirq.

Demonstrates TQG's fourth Quantum Algorithm Zoo reference implementation (`knot_invariants`)
across BQP-complete plat closures [Freedman et al. #41, #42; AJL #4], DQC1-complete trace closures
[Shor & Jordan #83], SU(3) HOMFLY-PT polynomials [Wocjan & Yard #93], S_3 Fox 3-coloring quantum
doubles [Krovi & Russell #174], and pre-thermalized Khovanov Homology Betti numbers [Schmidhuber et al. #511].
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. Topological & Homological Profile of the Trefoil Knot (3_1)
    ana = tqg.analyze_knot_invariants("trefoil", closure="trace", roots_of_unity_k=[5, 7], homfly_rank_n=3)
    print(
        f"1. Trefoil (3_1): writhe={ana['writhe']}, components={ana['num_components']}, "
        f"Khovanov Betti={ana['khovanov_homology']['betti_numbers']}, "
        f"Categorifies Jones={ana['khovanov_homology']['categorifies_jones_verified']}"
    )

    # 2. BQP-Complete Plat-Closure Jones Polynomial of Figure-Eight (4_1) in Native Cirq [Zoo #41, #42, #4]
    plat_res = tqg.estimate_jones_polynomial(
        "figure_eight",
        closure="plat",
        root_of_unity_k=5,
        method="ajl_control_free",
        source_language="cirq",
        target_language="cirq",
    )
    print(
        f"2. Cirq Control-Free Plat Figure-Eight V(exp(2pi i/5)): "
        f"est={plat_res.diagnostics['estimated_invariant_real']:.6f} "
        f"(exact={plat_res.diagnostics['exact_invariant_real']:.6f}), "
        f"2Q gates={plat_res.resources['two_qubit_gates']}"
    )

    # 3. DQC1-Complete Trace-Closure Jones Polynomial of Trefoil [Shor & Jordan, Zoo #83]
    dqc1_res = tqg.estimate_jones_polynomial(
        "trefoil",
        closure="trace",
        root_of_unity_k=5,
        method="dqc1_shor_jordan",
    )
    print(
        f"3. Shor-Jordan DQC1 Trace Trefoil V(exp(2pi i/5)): "
        f"est={dqc1_res.diagnostics['estimated_invariant_real']:.6f} + "
        f"{dqc1_res.diagnostics['estimated_invariant_imag']:.6f}i "
        f"(exact={dqc1_res.diagnostics['exact_invariant_real']:.6f} + "
        f"{dqc1_res.diagnostics['exact_invariant_imag']:.6f}i)"
    )

    # 4. Graded Khovanov Homology Betti Number beta_{0, 1}(3_1) = 1 via Single-Ancilla GQSP [Zoo #511]
    kh_res = tqg.estimate_khovanov_betti(
        "trefoil",
        homological_degree=0,
        quantum_grading=1,
        prethermalize_beta=1.2,
        method="khovanov_hodge_qsvt",
        qsvt_degree=8,
    )
    print(
        f"4. Pre-Thermalized Khovanov Homology beta_(0,1)(Trefoil): "
        f"est={kh_res.diagnostics['estimated_betti_number']:.4f} "
        f"(exact={kh_res.diagnostics['exact_betti_number']})"
    )


if __name__ == "__main__":
    main()
