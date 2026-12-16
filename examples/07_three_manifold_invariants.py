"""Example 07: Three-Manifold Invariants (Turaev–Viro, WRT Surgery, Mapping Tori & Cohomology).

Demonstrates TQG's fifth Quantum Algorithm Zoo reference implementation (`three_manifold_invariants`)
across:
1. BQP-complete Genus-2 Heegaard Turaev–Viro invariants [Alagic, Jordan, König & Reichardt, Zoo #129]
2. Framed-Link Dehn Surgery WRT & Turaev–Viro invariants of the Poincaré Homology Sphere Sigma(2, 3, 5)
   [Garnerone, Marzuoli & Rasetti, Zoo #114; Kauffman & Lomonaco, Zoo #115]
3. Exact cross-presentation agreement (Heegaard == Surgery == 6j Triangulation) on Lens Space L(5, 2)
4. DQC1-complete Mapping Torus trace on Arnold's Anosov Torus Bundle [Jordan & Alagic 2011]
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. Analyze Poincaré Homology Sphere Sigma(2, 3, 5) (H_1 = 0 integer homology sphere!)
    ana = tqg.analyze_three_manifold("poincare_sphere", roots_of_unity_r=[5, 7], gauge_group="s3")
    r5 = ana["quantum_invariants"]["r=5"]
    print(
        f"1. Poincare Sphere Sigma(2,3,5): integer_homology_sphere={ana['homology']['is_integer_homology_sphere']}, "
        f"|tau_5|^2={r5['turaev_viro_s3']:.6f}, Turaev-Walker(|Z|^2==TV)={r5['turaev_walker_verified']}"
    )

    # 2. BQP-Complete Genus-2 Lickorish Heegaard Turaev-Viro in Native Cirq [Zoo #129]
    heeg_res = tqg.estimate_turaev_viro_invariant(
        "genus2_lickorish",
        presentation="heegaard",
        root_of_unity_r=5,
        method="ajkr_heegaard_concise",
        source_language="cirq",
        target_language="cirq",
    )
    print(
        f"2. Cirq Control-Free Genus-2 Heegaard TV_5(M): "
        f"est={heeg_res.diagnostics['estimated_turaev_viro']:.6f} "
        f"(exact={heeg_res.diagnostics['exact_turaev_viro_tqft']:.6f}), "
        f"2Q gates={heeg_res.resources['two_qubit_gates']}"
    )

    # 3. Cross-Presentation Equivalence on Lens Space L(3, 1) (Heegaard == Surgery == 6j Triangulation)
    tv_h = tqg.estimate_turaev_viro_invariant("lens_3_1", presentation="heegaard", root_of_unity_r=5).diagnostics["estimated_turaev_viro"]
    tv_s = tqg.estimate_turaev_viro_invariant("lens_3_1", presentation="surgery", root_of_unity_r=5).diagnostics["estimated_turaev_viro"]
    tv_t = tqg.estimate_turaev_viro_invariant("lens_3_1", presentation="triangulation", root_of_unity_r=5).diagnostics["estimated_turaev_viro"]
    print(f"3. Lens L(3,1) TV_5 equivalence: Heegaard={tv_h:.6f}, Surgery={tv_s:.6f}, Triangulation={tv_t:.6f}")

    # 4. DQC1-Complete Mapping Torus WRT & Turaev-Viro [Jordan & Alagic 2011]
    mt_res = tqg.estimate_wrt_invariant("arnold_cat_mapping_torus", presentation="mapping_torus", root_of_unity_r=5)
    print(
        f"4. DQC1 Arnold Anosov Mapping Torus WRT_5: "
        f"est={mt_res.diagnostics['estimated_wrt_real']:.6f} + {mt_res.diagnostics['estimated_wrt_imag']:.6f}i "
        f"(exact={mt_res.diagnostics['exact_wrt_tqft_real']:.6f} + {mt_res.diagnostics['exact_wrt_tqft_imag']:.6f}i)"
    )


if __name__ == "__main__":
    main()
