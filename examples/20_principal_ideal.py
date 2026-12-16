"""End-to-end showcase of *Principal Ideal* (`principal_ideal`) across
Qiskit, Cirq, PennyLane, and Qrisp:
1. Hallgren [49] Bivariate Continuous-Discrete Abelian HSP, Schmidt [131] Low-Qubit Reduced-Form PIP & Cirq Dyadic Circuits
2. Non-Principal Dedekind/Genus Ideals (d = 10, 15) & Negative-Norm Principal Generators (d = 3)
3. Biasse & Song [329] Arbitrary-Degree Number-Field S-Unit Lattice PIP (Q(cbrt(2)) & Q(cbrt(7))) & Cyclotomic Short PIP (Q(zeta_8), Q(zeta_7))
4. Hardness Reduction Chain Factoring <= Pell <= Principal Ideal (N = 21, 77) & 2048-Bit / Degree-64 Fault-Tolerant QRE
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Hallgren [49] Bivariate PIP, Schmidt [131] Reduced-Form PIP & Cirq Dyadic ===")
    for inst_name, method_name, sdk in (
        ("pip_d13_principal_gen", "hallgren_bivariate_pip_hsp", "qiskit"),
        ("pip_d61_exponential_challenge", "schmidt_reduced_form_pip", "qiskit"),
        ("pip_d17_dyadic_principal", "compiled_dyadic_generator_circuit", "cirq"),
    ):
        res = tqg.estimate_principal_ideal(inst_name, method=method_name, target_language=sdk)
        print(
            f"  {inst_name:<30} ({method_name:<34}, {sdk}): "
            f"principal={res.diagnostics['estimated_is_principal']}, "
            f"round(ln alpha)={res.diagnostics['estimated_rounded_log_alpha']} "
            f"(ln alpha={res.diagnostics['estimated_log_alpha']:.6f})"
        )

    print("\n=== 2. Non-Principal Ideals & Negative-Norm Principal Generators ===")
    res_np10 = tqg.estimate_principal_ideal("pip_d10_nonprincipal_ramified", method="hallgren_bivariate_pip_hsp")
    res_d3 = tqg.estimate_principal_ideal("pip_d3_norm_minus2_principal", method="hallgren_bivariate_pip_hsp")
    print(
        f"  d=10 I=(2, sqrt(10)) principal={res_np10.diagnostics['estimated_is_principal']} | "
        f"d=3 I=(2, 1+sqrt(3)) principal={res_d3.diagnostics['estimated_is_principal']} "
        f"(gen={res_d3.diagnostics.get('estimated_generator_u')}+{res_d3.diagnostics.get('estimated_generator_v')}*sqrt(3))"
    )

    print("\n=== 3. Biasse-Song [329] Arbitrary-Degree S-Unit PIP & Cyclotomic Short PIP ===")
    res_bs_p = tqg.estimate_arbitrary_degree_pip("biasse_song_cubic_q_cbrt2")
    res_bs_np = tqg.estimate_arbitrary_degree_pip("biasse_song_cubic_q_cbrt7_nonprincipal")
    res_cyc = tqg.estimate_cyclotomic_short_generator("cyclotomic_q_zeta7_rank2_pip")
    print(
        f"  Q(cbrt(2)) principal={res_bs_p.diagnostics['estimated_is_principal']} "
        f"(round(ln alpha)={res_bs_p.diagnostics['estimated_rounded_log_alpha']}) | "
        f"Q(cbrt(7)) p_3 principal={res_bs_np.diagnostics['estimated_is_principal']} "
        f"(order={res_bs_np.diagnostics.get('estimated_class_group_order')}) | "
        f"Q(zeta_7) short gen={res_cyc.diagnostics.get('recovered_short_generator_coeffs')}"
    )

    print("\n=== 4. Reduction Chain Factoring <= Pell <= PIP & 2048-Bit / Degree-64 QRE ===")
    res_fac = tqg.estimate_principal_ideal("factor_via_pip_77", method="pell_and_factoring_via_pip")
    ana_rd4k = tqg.analyze_principal_ideal("pip_rd_b4096")
    qre_h = tqg.estimate_principal_ideal_resources("hallgren_pip_2048", method="hallgren_bivariate_pip_hsp")
    qre_s = tqg.estimate_principal_ideal_resources("schmidt_pip_2048", method="schmidt_reduced_form_pip")
    qre_bs = tqg.estimate_principal_ideal_resources("biasse_song_deg64_pip", method="biasse_song_s_unit_pip")
    print(
        f"  Factor N=77 via PIP={res_fac.diagnostics.get('estimated_factors')} | "
        f"pip_rd_b4096 round(ln alpha)={ana_rd4k['rounded_log_alpha']} | "
        f"2048-bit Hallgren qubits={qre_h.total_logical_qubits} vs Schmidt [131] qubits={qre_s.total_logical_qubits} | "
        f"Degree-64 Biasse-Song [329] qubits={qre_bs.total_logical_qubits}"
    )


if __name__ == "__main__":
    main()
