"""End-to-end showcase of *Unit Group* (`unit_group`) across
Qiskit, Cirq, PennyLane, and Qrisp:
1. Hallgren [50] Constant-Degree Unit HSP, Schmidt-Vollmer [116] Coarse Voronoi HSP & Cirq Dyadic Circuits
2. Dedekind Plastic Cubic (Minimum Cubic Regulator Delta = -23), Rank-2 Totally Real Cubic (Delta = 49) & Biasse-Song [329] S-Unit Kernel
3. Eisentrager-Hallgren-Kitaev-Song [213] Arbitrary-Degree Strided-Gaussian HSP (Rank-3 Biquadratic & Rank-4 Quintic)
4. Cyclotomic Circular-Unit Galois QFT (Q(zeta_7)), Torsion Roots-of-Unity QPE (Q(zeta_3), w_K = 6) & 2048-Bit / Degree-64 QRE
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Hallgren [50], Schmidt-Vollmer [116] & Cirq Zero-Toffoli Dyadic ===")
    for inst_name, method_name, sdk in (
        ("unit_q_sqrt13_maximal_order", "hallgren_regulator_lattice_hsp", "qiskit"),
        ("unit_q_sqrt61_compact", "schmidt_vollmer_voronoi_hsp", "qiskit"),
        ("unit_q_sqrt17_dyadic", "compiled_dyadic_unit_lattice_circuit", "cirq"),
    ):
        res = tqg.estimate_unit_group(inst_name, method=method_name, target_language=sdk)
        print(
            f"  {inst_name:<30} ({method_name:<36}, {sdk}): "
            f"r={res.diagnostics['estimated_unit_rank']}, w_K={res.diagnostics['estimated_torsion_order']}, "
            f"R_K={res.diagnostics['estimated_regulator_r']:.6f} "
            f"(round={res.diagnostics['estimated_rounded_regulator']})"
        )

    print("\n=== 2. Cubic Unit Groups (Plastic Delta=-23, Shanks Rank-2 Delta=49 & S-Unit Kernel) ===")
    res_plas = tqg.estimate_cubic_unit_group("cubic_plastic_disc_minus23", method="schmidt_vollmer_voronoi_hsp")
    res_shanks = tqg.estimate_cubic_unit_group("cubic_real_shanks_disc49", method="ehks_continuous_gaussian_hsp")
    res_sunit = tqg.estimate_cubic_unit_group("cubic_pure_q_cbrt2", method="biasse_song_s_unit_kernel_hsp")
    print(
        f"  Plastic (Delta=-23) R_K={res_plas.diagnostics['estimated_regulator_r']:.6f} | "
        f"Shanks (Delta=49, r=2) R_K={res_shanks.diagnostics['estimated_regulator_r']:.6f} | "
        f"Q(cbrt(2)) S-unit kernel={res_sunit.diagnostics.get('s_unit_kernel_basis')}"
    )

    print("\n=== 3. EHKS [213] Arbitrary-Degree Unit Group, Cyclotomic Q(zeta_7) & Torsion QPE ===")
    res_bi = tqg.estimate_arbitrary_degree_unit_group("biquadratic_q_sqrt2_sqrt3")
    res_cyc = tqg.estimate_cyclotomic_unit_group("cyclotomic_q_zeta7")
    res_tors = tqg.estimate_torsion_unit_group("torsion_eisenstein_q_zeta3")
    print(
        f"  Q(sqrt2, sqrt3) (d=4, r=3) R_K={res_bi.diagnostics['estimated_regulator_r']:.6f} | "
        f"Q(zeta_7) (d=6, r=2, w_K={res_cyc.diagnostics['estimated_torsion_order']}) R_K={res_cyc.diagnostics['estimated_regulator_r']:.6f} | "
        f"Q(zeta_3) torsion w_K={res_tors.diagnostics['estimated_torsion_order']}"
    )

    print("\n=== 4. 4096-Bit Parametric Analyzer & 2048-Bit / Degree-64 Fault-Tolerant QRE ===")
    ana_rd4k = tqg.analyze_unit_group("unit_rd_b4096")
    qre_h = tqg.estimate_unit_group_resources("hallgren_unit_2048", method="hallgren_regulator_lattice_hsp")
    qre_sv = tqg.estimate_unit_group_resources("schmidt_vollmer_unit_2048", method="schmidt_vollmer_voronoi_hsp")
    qre_ehks = tqg.estimate_unit_group_resources("ehks_deg64_unit", method="ehks_continuous_gaussian_hsp")
    print(
        f"  unit_rd_b4096 round(R_K)={ana_rd4k['rounded_regulator']} | "
        f"2048-bit Hallgren [50] qubits={qre_h.total_logical_qubits} vs Schmidt-Vollmer [116] qubits={qre_sv.total_logical_qubits} | "
        f"Degree-64 EHKS [213] qubits={qre_ehks.total_logical_qubits}"
    )


if __name__ == "__main__":
    main()
