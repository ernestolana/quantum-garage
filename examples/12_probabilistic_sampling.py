"""End-to-end demonstration of *Probabilistic Sampling* (`probabilistic_sampling`) in TQG:

1. Shepherd & Bremner (2009) [Zoo #474, arXiv:0809.0847] Verifiable X-Program IQP Sampling
   certifying the exact binary-matroid Simplex secret bias Pr[s . y == 0] == cos^2(pi/8) ≈ 0.85355339.
2. Aaronson & Arkhipov (2011) [Zoo #473, arXiv:1011.3245] 3-Photon 4-Mode QFT BosonSampling
   via zero-post-selection symmetric-subspace interferometry & Hong-Ou-Mandel permanent suppression.
3. Boixo et al. (2018) / Bouland et al. (2019) Brickwork Random Circuit Sampling & Linear XEB.
4. Aaronson & Ambainis (2015) Bent-Function Forrelation (sampling & signed driving interferometer).
5. Childs, Li, Liu, Wang & Zhang (2022) [Zoo #475, arXiv:2210.06539] Log-Concave Bayesian Logistic
   & Separable Gaussian Sampling + Normalizing Constant Z_f Estimation.
"""

from __future__ import annotations

import math
import tqg


def main() -> None:
    print("=== 1. Shepherd-Bremner [Zoo #474] Verifiable X-Program IQP Sampling ===")
    r_iqp = tqg.estimate_iqp_sampling("shepherd_bremner_qr_5", target_language="cirq")
    bias = r_iqp.diagnostics["estimated_secret_bias_prob_zero"]
    tvd_iqp = r_iqp.diagnostics["total_variation_distance"]
    print(f"  bias={bias:.8f} (cos^2(pi/8)={math.cos(math.pi/8)**2:.8f}), TVD={tvd_iqp:.2e}")

    print("\n=== 2. Aaronson-Arkhipov [Zoo #473] 3-Photon 4-Mode QFT BosonSampling ===")
    r_bs = tqg.estimate_boson_sampling("boson_qft_4m_3p")
    print(
        f"  qubits={r_bs.resources['num_qubits']}, fock_tvd={r_bs.diagnostics['fock_total_variation_distance']:.2e}, "
        f"P(1,1,1,0)={r_bs.diagnostics['estimated_target_fock_probability']:.6f}"
    )

    print("\n=== 3. Brickwork Random Circuit Sampling & Linear XEB ===")
    r_rcs = tqg.estimate_probabilistic_sampling("rcs_boixo_4_d6", target_language="cirq")
    print(
        f"  linear_xeb={r_rcs.diagnostics['linear_xeb']:.6f}, "
        f"collision_entropy={r_rcs.diagnostics['collision_entropy_bits']:.4f} bits"
    )

    print("\n=== 4. Aaronson-Ambainis Signed Forrelation Interferometer ===")
    r_forr = tqg.estimate_probabilistic_sampling("forrelation_anti_bent_4", method="forrelation_driving_interferometer")
    print(f"  signed_forrelation_phi={r_forr.diagnostics['estimated_forrelation_phi']:.6f}")

    print("\n=== 5. Childs et al. [Zoo #475] Log-Concave Sampling & Normalizing Constant Z_f ===")
    r_lc = tqg.estimate_log_concave_sampling("log_concave_logistic_1d", method="quantum_mala_walk")
    r_zf = tqg.estimate_log_concave_sampling("log_concave_logistic_1d", estimate_normalizing_constant=True)
    print(
        f"  mala_tvd={r_lc.diagnostics['total_variation_distance']:.2e}, "
        f"Z_f={r_zf.diagnostics['estimated_normalizing_constant_z']:.6f} "
        f"(exact={r_zf.diagnostics['exact_normalizing_constant_z']:.6f})"
    )


if __name__ == "__main__":
    main()
