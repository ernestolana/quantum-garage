"""End-to-end showcase of *Discrete-log* (`discrete_log`) across
Qiskit, Cirq, PennyLane, and Qrisp:
1. Shor [82] Modular Discrete-Log & Kitaev Clean-Ancilla Character QPE (b = a^s mod N)
2. Elliptic Curve Discrete-Log (ECDLP) [109, 432] on E(F_7) & Prime-Order E(F_11)
3. Ekera [385] Short Discrete-Log without Group Order + Childs-Ivanyos / Banin-Tsaban [203, 204] Semigroups
4. Exact 2-Adic DLP at N = 2^42 > 4.39T & NIST P-256 / 2048-bit MODP Fault-Tolerant QRE
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. Shor [82] Modular Discrete-Log & Kitaev Clean-Ancilla QPE ===")
    for inst_name, method_name in (
        ("shor_mod7_primitive", "shor_bivariate_qft"),
        ("shor_mod9_prime_power", "kitaev_phase_kickback_qpe"),
        ("shor_mod17_fermat", "pohlig_hellman_dyadic_lifting"),
    ):
        res = tqg.estimate_discrete_log(inst_name, method=method_name)
        print(
            f"  {inst_name:<22} ({method_name:<28}): s_est = {res.diagnostics['estimated_discrete_log']} "
            f"(exact = {res.diagnostics['exact_discrete_log']}, r = {res.diagnostics['exact_group_order']})"
        )

    print("\n=== 2. Elliptic Curve Discrete-Log (ECDLP) [109, 432] ===")
    for curve_inst in ("ec_f7_weierstrass_ord6", "ec_f11_prime_ord13"):
        ana_ec = tqg.analyze_discrete_log(curve_inst)
        res_ec = tqg.estimate_elliptic_curve_dlp(curve_inst, method="elliptic_curve_proos_zalka")
        print(
            f"  {curve_inst:<24}: s_est = {res_ec.diagnostics['estimated_discrete_log']} "
            f"(exact = {ana_ec['discrete_log_s']}, |E(F_p)| = {ana_ec['curve_cardinality']}, "
            f"Hasse = {ana_ec['hasse_bound_verified']})"
        )

    print("\n=== 3. Ekera [385] Short-DLP (Unknown Order) & Semigroup DLP [203, 204] ===")
    res_ek = tqg.estimate_short_discrete_log("ekera_short_mod23_m3", method="ekera_short_dlp_asymmetric")
    res_sg_cyc = tqg.estimate_semigroup_dlp("semigroup_mod24_cycle", method="banin_tsaban_semigroup_reduction")
    res_sg_tail = tqg.estimate_semigroup_dlp("semigroup_mod24_tail", method="semigroup_childs_ivanyos_hsp")
    print(
        f"  Ekera Short-DLP mod 23 : s_est = {res_ek.diagnostics['estimated_discrete_log']} "
        f"(exact = {res_ek.diagnostics['exact_discrete_log']}) | "
        f"Semigroup mod 24 cycle s_est = {res_sg_cyc.diagnostics['estimated_discrete_log']}, "
        f"tail s_est = {res_sg_tail.diagnostics['estimated_discrete_log']}"
    )

    print("\n=== 4. 2-Adic DLP at N = 2^42 & NIST P-256 / 2048-bit MODP QRE [432] ===")
    ana_2ad = tqg.analyze_discrete_log("dyadic_2adic_q40")
    qre_p256 = tqg.estimate_discrete_log_resources("nist_p256", method="elliptic_curve_proos_zalka")
    qre_dh2048 = tqg.estimate_discrete_log_resources("modp_dh_2048", method="shor_bivariate_qft")
    print(
        f"  dyadic_2adic_q40 (N={ana_2ad['modulus_n']:,}) verified={ana_2ad['power_identity_verified']} | "
        f"NIST P-256 ECDLP QRE: logical_qubits={qre_p256.total_logical_qubits}, "
        f"toffolis={qre_p256.toffoli_gates:,} | "
        f"MODP-2048 logical_qubits={qre_dh2048.total_logical_qubits}"
    )


if __name__ == "__main__":
    main()
