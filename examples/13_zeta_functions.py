"""Example 13: Zeta Functions (Kedlaya Jacobian HSP, Frobenius Cohomology, Fermat Gauss/Jacobi Sums & Riemann Critical Line).

Demonstrates TQG's eleventh Quantum Algorithm Zoo reference implementation (`zeta_functions`)
across:
1. Kedlaya's poly(log p, r, g) Abelian HSP on Jac(C)(F_{q^r}) & Fried Cyclic Resultant Reconstruction
   on a smooth genus-2 hyperelliptic curve y^2 = x^5 + 2x + 1 over F_3 [Kedlaya (2006), Zoo #64]
2. Zero-Toffoli Walsh-Pauli Frobenius Cohomology Interferometer in Native Cirq on Twisted Fermat Quartic
   X^4 + 2Y^4 + 4Z^4 = 0 over F_{5^2} (genus 3) [van Dam (2004), Zoo #87; Weil (1948)]
3. van Dam / van Dam-Seroussi Finite-Field Quantum Gauss & Jacobi Sum Evaluator for Fermat Quartic
   [van Dam (2004), Zoo #87; van Dam & Seroussi (2002), Zoo #109]
4. Borwein-Accelerated Primon Riemann Zeta Superposition certifying the first nontrivial zero
   s_1 = 1/2 + 14.13472514i to < 1e-14 on 6 qubits + Ihara-Bass Ramanujan K_4 walk & 256-bit QRE!
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. Kedlaya Abelian HSP on Jac(C)(F_3) + Fried Cyclic Resultant Reconstruction [Zoo #64]
    ked_res = tqg.estimate_curve_zeta(
        "hyperelliptic_g2_f3",
        method="kedlaya_jacobian_hsp",
    )
    print(
        f"1. Kedlaya Genus-2 Hyperelliptic over F_3: "
        f"|Jac|_est={ked_res.diagnostics['estimated_jacobian_order_r']} "
        f"(exact={ked_res.diagnostics['exact_jacobian_order_r']}), "
        f"Q(T)={ked_res.diagnostics['reconstructed_weil_polynomial']}"
    )

    # 2. Native Cirq Zero-Toffoli Walsh-Pauli Frobenius Cohomology over F_{5^2} (genus 3)
    frob_res = tqg.estimate_curve_zeta(
        "twisted_fermat_quartic_f5",
        extension_r=2,
        method="frobenius_unitary_interferometer",
        source_language="cirq",
        target_language="cirq",
    )
    print(
        f"2. Cirq Frobenius Genus-3 Twisted Fermat over F_25: "
        f"N_2_est={frob_res.diagnostics['estimated_point_count_r']:.4f} "
        f"(exact={frob_res.diagnostics['exact_point_count_r']}), "
        f"2Q_gates={frob_res.resources['two_qubit_gates']}"
    )

    # 3. van Dam / van Dam-Seroussi Fermat Gauss & Jacobi Sum Evaluator [Zoo #87, #109]
    ferm_res = tqg.estimate_fermat_zeta(
        "fermat_quartic_f5",
        extension_r=2,
    )
    print(
        f"3. van Dam Fermat Quartic X^4+Y^4+Z^4=0 over F_25: "
        f"N_2_est={ferm_res.diagnostics['estimated_point_count_r']:.4f} "
        f"(exact={ferm_res.diagnostics['exact_point_count_r']})"
    )

    # 4. Borwein Primon Riemann Zeta at First Nontrivial Critical-Line Zero s_1 [Zoo #87]
    riem_res = tqg.estimate_riemann_zeta("riemann_critical_first_zero")
    z_abs = abs(
        complex(
            riem_res.diagnostics["estimated_zeta_real"],
            riem_res.diagnostics["estimated_zeta_imag"],
        )
    )
    qre = tqg.estimate_zeta_function_resources(
        field_p=(1 << 256) - 189,
        genus=50,
        method="kedlaya_jacobian_hsp",
    )
    print(
        f"4. Riemann First Zero |zeta(1/2 + 14.134725i)|={z_abs:.3e} on {riem_res.resources['num_qubits']} qubits | "
        f"256-bit g=50 QRE: {qre.total_logical_qubits} logical qubits, d_sc={qre.surface_code_distance}"
    )


if __name__ == "__main__":
    main()
