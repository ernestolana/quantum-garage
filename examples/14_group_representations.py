"""Example 14: Matrix Elements and Multiplicity Coefficients of Group Representations.

Demonstrates TQG's twelfth Quantum Algorithm Zoo reference implementation
(`matrix_elements_and_multiplicity_coefficients_of_group_representations`) across:
1. Symmetric Group S_n Young-Yamanouchi vs Beals QFT_{S_n} matrix elements [Beals (1997), Zoo #196; Jordan (2008), Zoo #106]
2. Alternating Group A_n self-conjugate Clifford splitting & Compact Lie SU(3) Gelfand-Tsetlin octet [Jordan (2008), Zoo #106; BCH (2007), Zoo #197]
3. Native Cirq Zero-Toffoli Spin(4) / SO(4) Chiral Weyl Spinor Majorana Givens network [Jordan (2008), Zoo #106]
4. Higher-multiplicity S_5 Kronecker g_{(3,2),(3,1,1),(3,1,1)} = 2 Jucys-Murphy GPE, S_6 Littlewood-Richardson
   c^{(3,2,1)}_{(2,1),(2,1)} = 2, S_2 wr S_2 Plethysm, and S_{190} staircase analytical QRE [Zoo #460, #515, #516]!
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. Symmetric Group S_4 Hook (3,1) & Beals QFT_{S_3} [Zoo #196, #106]
    yy_res = tqg.estimate_irrep_matrix_element("s4_hook_3_1", method="young_yamanouchi_direct")
    qft_res = tqg.estimate_irrep_matrix_element("s3_standard_offdiag_2_1", method="beals_symmetric_qft")
    print(
        f"1. S_4 Hook (3,1) YY: est={yy_res.diagnostics['estimated_value_real']:.6f} "
        f"(exact={yy_res.diagnostics['exact_value_real']:.6f}) | "
        f"Beals QFT S_3 (2,1)_[1,0]: est={qft_res.diagnostics['estimated_value_real']:.6f} "
        f"(exact={qft_res.diagnostics['exact_value_real']:.6f})"
    )

    # 2. Native Cirq Zero-Toffoli SO(4) Chiral Spinor + SU(3) Adjoint Octet [Zoo #106, #197]
    spin_res = tqg.estimate_irrep_matrix_element(
        "so4_chiral_spinor_plus",
        method="spinor_majorana_pauli_network",
        source_language="cirq",
        target_language="cirq",
    )
    su3_res = tqg.estimate_irrep_matrix_element("su3_adjoint_octet_2_1", method="gelfand_tsetlin_lie_direct")
    print(
        f"2. Cirq SO(4) Spinor+: est=({spin_res.diagnostics['estimated_value_real']:.6f}, "
        f"{spin_res.diagnostics['estimated_value_imag']:.6f}i) | "
        f"SU(3) Octet GT_[0,0]: est=({su3_res.diagnostics['estimated_value_real']:.6f}, "
        f"{su3_res.diagnostics['estimated_value_imag']:.6f}i)"
    )

    # 3. Kronecker g=2 in S_5 via Jucys-Murphy GPE & Plethysm Sym^2(Sym^2) via S_2 wr S_2 [Zoo #460, #516]
    kron_res = tqg.estimate_kronecker_coefficient("kronecker_s5_mult2_32_311_311")
    pleth_res = tqg.estimate_multiplicity_coefficient("plethysm_s4_sym2_sym2_22")
    print(
        f"3. S_5 Kronecker g((3,2),(3,1,1),(3,1,1)): est={kron_res.diagnostics['estimated_multiplicity']:.4f} "
        f"(exact={kron_res.diagnostics['exact_multiplicity']}) | "
        f"Plethysm a^(2,2)_(2)[(2)]: est={pleth_res.diagnostics['estimated_multiplicity']:.4f}"
    )

    # 4. High-Scale Fault-Tolerant QRE on S_190 Staircase Irrep (d_lam ~ 10^149!) [Zoo #106]
    qre = tqg.estimate_group_representation_resources("jordan_sn_staircase_n190", method="young_yamanouchi_direct")
    ana = tqg.analyze_group_representation("jordan_sn_staircase_n190")
    print(
        f"4. S_190 Staircase QRE: log10(d_lam)={ana['log10_irrep_dimension']:.2f}, "
        f"logical_qubits={qre.total_logical_qubits}, physical_qubits_est={qre.physical_qubits_est:,}"
    )


if __name__ == "__main__":
    main()
