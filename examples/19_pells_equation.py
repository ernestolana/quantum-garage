"""End-to-end showcase of *Pell's Equation* (`pell_s_equation` / `pells_equation`) across
Qiskit, Cirq, PennyLane, and Qrisp:
1. Hallgren [49] Irrational-Period Abelian HSP QFT, Schmidt [131] Low-Qubit HSP & Richaud-Degert Dyadic Circuits
2. Negative Pell (x^2 - d y^2 = -1) Norm-Sign QPE & Maximal-Order Fundamental Units (d = 5, 13, 61)
3. Principal Ideal Problem (PIP) / Buchmann-Williams DLP [49, 329] & Factoring-via-Pell Midpoint Reduction
4. Parametric 4096-Bit Richaud-Degert Regulator & Buchmann-Williams 2048-Bit Fault-Tolerant QRE
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Hallgren [49] Irrational-Period HSP, Schmidt [131] Low-Qubit HSP & Cirq Dyadic ===")
    for inst_name, method_name, sdk in (
        ("pell_d2_silver_ratio", "hallgren_irrational_hsp_qft", "qiskit"),
        ("pell_d61_bhaskara_fermat", "schmidt_compressed_regulator_hsp", "qiskit"),
        ("rd_fermat_d17", "compiled_rd_type_regulator_circuit", "cirq"),
    ):
        res = tqg.estimate_pells_equation(inst_name, method=method_name, target_language=sdk)
        print(
            f"  {inst_name:<25} ({method_name:<35}, {sdk}): "
            f"round(R) = {res.diagnostics['estimated_rounded_regulator']} "
            f"(R_est = {res.diagnostics['estimated_regulator']:.6f}, "
            f"exact (x1, y1) = ({res.diagnostics['exact_fundamental_x1']}, {res.diagnostics['exact_fundamental_y1']}))"
        )

    print("\n=== 2. Negative Pell (x^2 - d y^2 = -1) Parity QPE & Maximal-Order Units ===")
    res_neg13 = tqg.estimate_negative_pell("pell_d13_narayana_odd", method="negative_pell_parity_qpe")
    res_neg7 = tqg.estimate_negative_pell("pell_d7_even_period", method="negative_pell_parity_qpe")
    ana_d5 = tqg.analyze_pells_equation("pell_d5_golden_field")
    print(
        f"  d=13 negative Pell solvable = {res_neg13.diagnostics['estimated_negative_pell_solvable']} "
        f"(u1, v1 = {res_neg13.diagnostics.get('estimated_negative_pell_solution')}) | "
        f"d=7 solvable = {res_neg7.diagnostics['estimated_negative_pell_solvable']} | "
        f"d=5 R_Pell / R_K = {ana_d5['maximal_order_unit']['pell_to_field_regulator_ratio']}"
    )

    print("\n=== 3. Principal Ideal Problem (PIP) [49, 329] & Factoring-via-Pell Reduction ===")
    res_pip_yes = tqg.estimate_principal_ideal_distance("pip_buchmann_williams_d13")
    res_pip_no = tqg.estimate_principal_ideal_distance("pip_nonprincipal_d15_genus")
    res_fac = tqg.estimate_pell_factoring("factor_via_pell_77")
    print(
        f"  d=13 step-3 principal = {res_pip_yes.diagnostics['estimated_is_principal']} "
        f"(dist = {res_pip_yes.diagnostics['estimated_infrastructure_distance']:.6f}) | "
        f"d=15 (3, 3+sqrt(15)) principal = {res_pip_no.diagnostics['estimated_is_principal']} | "
        f"Factor N=77 via Pell midpoint = {res_fac.diagnostics['estimated_factors']}"
    )

    print("\n=== 4. 4096-Bit Parametric Richaud-Degert & Buchmann-Williams 2048-Bit QRE ===")
    ana_rd4k = tqg.analyze_pells_equation("rd_plus1_b4096")
    qre_h = tqg.estimate_pells_equation_resources("buchmann_williams_2048", method="hallgren_irrational_hsp_qft")
    qre_s = tqg.estimate_pells_equation_resources("buchmann_williams_2048", method="schmidt_compressed_regulator_hsp")
    print(
        f"  rd_plus1_b4096 : round(R) = {ana_rd4k['rounded_regulator']} (modular Pell verified = {ana_rd4k['modular_pell_identity_verified']}) | "
        f"2048-bit Hallgren qubits={qre_h.total_logical_qubits} vs Schmidt [131] qubits={qre_s.total_logical_qubits}, "
        f"phys_qubits={qre_s.physical_qubits_est:,}"
    )


if __name__ == "__main__":
    main()
