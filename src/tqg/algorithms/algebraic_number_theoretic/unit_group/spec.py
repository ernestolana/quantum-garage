"""Typed problem parameters, hyperparameters, number-field & unit-lattice presets,
superpolynomial complexity profiles, and scalable algebraic-number-theoretic analyzer for
*Unit Group* (`unit_group`).

Synthesizes all constant-degree, arbitrary-degree, cyclotomic, and torsion unit-group
paradigms in the Quantum Algorithm Zoo entry *Unit Group* and its foundational references:
1. **Hallgren's `[50]` & Schmidt–Vollmer's `[116]` Constant-Degree Irrational Period-Lattice
   Abelian HSP Algorithms**, computing a system of fundamental generators in compact
   representation for the unit group $\\mathcal{O}_K^* \\cong \\mu(K) \\times \\mathbb{Z}^r$
   ($r = r_1 + r_2 - 1$) of any number field $K = \\mathbb{Q}(\\theta)$ of fixed degree $d = r_1 + 2 r_2$
   in $\\mathrm{poly}(\\log|\\Delta_K|)$ quantum time via continuous-discrete Fourier sampling of the
   dual log-unit lattice $\\Lambda_K^* = (B_K^{-1})^T$ over Voronoï/Shanks reduced ideals —
   achieving a **superpolynomial quantum speedup** over classical $\\widetilde{\\mathcal{O}}(|\\Delta_K|^{1/2})$
   Voronoï–Buchmann infrastructure walks and $L_{|\\Delta_K|}[1/2, c]$ subexponential sieves
   [Hallgren, *STOC '05*, pp. 468–474 (2005) [Zoo #50];
   Schmidt & Vollmer, *STOC '05*, pp. 475–480 (2005) [Zoo #116];
   Schmidt, `arXiv:0912.4807` (2009) [Zoo #131];
   Hallgren, *J. ACM* 54(1):4 (2007) [Zoo #49]].
2. **Eisenträger, Hallgren, Kitaev & Song's `[213]` Arbitrary-Degree Continuous-$\\mathbb{R}^r$
   Strided-Gaussian HSP Algorithm**, achieving $\\mathrm{poly}(d, \\log|\\Delta_K|)$ scaling in BOTH
   field degree $d = [K : \\mathbb{Q}]$ and $\\log|\\Delta_K|$ by encoding real lattices via
   Lipschitz-continuous Gaussian-weighted superpositions over ideal lattices
   [Eisenträger, Hallgren, Kitaev & Song, *STOC '14*, pp. 293–302 (2014) [Zoo #213];
   `arXiv:1107.2189`].
3. **Biasse & Song's `[329]` Arbitrary-Degree $S$-Unit Valuation-Kernel HSP Algorithm**,
   extracting $\\mathcal{O}_K^* = \\ker(\\mathbf{v}_S : \\mathcal{O}_{K,S}^* \\to \\mathbb{Z}^{|S|})$ via
   continuous-discrete $S$-unit HSP sampling and unimodular integer kernel reduction, together
   with **Cyclotomic Circular-Unit Log-Lattices** ($C_K \\subseteq \\mathcal{O}_{\\mathbb{Q}(\\zeta_m)}^*$
   certifying Hasse $Q_{\\mathrm{Hasse}}$ and Sinnott $[\\mathcal{O}_K^+{}^* : C_K^+] = h_K^+$ indices)
   [Biasse & Song, *SODA '16*, pp. 893–902 (2016) [Zoo #329];
   Cramer, Ducas, Peikert & Regev, *EUROCRYPT '16* (`arXiv:1511.04845`)].
4. **Dirichlet's Unit Theorem, Zimmert's Universal Regulator Bound, Kuroda's Biquadratic
   Regulator Formula, Torsion Subgroup $\\mu(K)$ Multiplicative-Order QPE, Clean-Ancilla
   Archimedean Character QPE, Zero-Toffoli Dyadic Unit-Lattice Circuits, $\\mathsf{DQC1}$
   Regulator Traces, and Differentiable Semiclassical Archimedean Interferometers**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import sympy as sp

ALGO_SLUG = "unit_group"

UnitGroupProblemType = Literal[
    "real_quadratic_unit_group",
    "cubic_unit_group",
    "arbitrary_degree_unit_group",
    "cyclotomic_unit_group",
    "torsion_roots_of_unity",
    "regulator_phase_witness",
]

UnitGroupSynthesisMethod = Literal[
    "auto",
    "hallgren_regulator_lattice_hsp",
    "schmidt_vollmer_voronoi_hsp",
    "ehks_continuous_gaussian_hsp",
    "biasse_song_s_unit_kernel_hsp",
    "kitaev_archimedean_character_qpe",
    "cyclotomic_circular_unit_qft",
    "torsion_roots_of_unity_qpe",
    "compiled_dyadic_unit_lattice_circuit",
    "dqc1_regulator_trace_witness",
    "semiclassical_regulator_interferometer",
]


def _euler_totient(m: int) -> int:
    n = max(1, int(m))
    res = n
    p = 2
    tmp = n
    while p * p <= tmp:
        if tmp % p == 0:
            while tmp % p == 0:
                tmp //= p
            res -= res // p
        p += 1
    if tmp > 1:
        res -= res // tmp
    return res


def _cyclotomic_discriminant_log2(m: int) -> float:
    """Exact $\\log_2 |\\Delta_{\\mathbb{Q}(\\zeta_m)}|$ via $\\prod_{p^a \\parallel m} p^{\\varphi(m)(a - 1/(p-1))}$."""
    n = max(3, int(m))
    phi_m = _euler_totient(n)
    lg = 0.0
    tmp = n
    p = 2
    while p * p <= tmp:
        if tmp % p == 0:
            a = 0
            while tmp % p == 0:
                tmp //= p
                a += 1
            lg += phi_m * (float(a) - 1.0 / float(p - 1)) * math.log2(float(p))
        p += 1
    if tmp > 1:
        lg += phi_m * (1.0 - 1.0 / float(tmp - 1)) * math.log2(float(tmp))
    return max(2.0, lg)


_NAMED_UNIT_GROUP_INSTANCES: dict[str, dict[str, Any]] = {
    "unit_q_sqrt5_golden": {
        "canonical_name": "unit_q_sqrt5_golden_ratio_disc5",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_unit_group",
        "defining_polynomial": [1, -1, -1],  # x^2 - x - 1 = 0, theta = (1 + sqrt(5))/2
        "field_discriminant": 5,
        "quadratic_radicand_d": 5,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        "fundamental_units_coeffs": [[0, 1]],  # phi = (1 + sqrt(5))/2, N(phi) = -1, R_K = ln(phi) = 0.481211825
    },
    "unit_q_sqrt2_silver": {
        "canonical_name": "unit_q_sqrt2_silver_ratio_disc8",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_unit_group",
        "defining_polynomial": [1, 0, -2],  # x^2 - 2 = 0
        "field_discriminant": 8,
        "quadratic_radicand_d": 2,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        "fundamental_units_coeffs": [[1, 1]],  # 1 + sqrt(2), N = -1, R_K = ln(1 + sqrt(2)) = 0.881373587
    },
    "unit_q_sqrt3_positive_norm": {
        "canonical_name": "unit_q_sqrt3_norm_plus1_disc12",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_unit_group",
        "defining_polynomial": [1, 0, -3],  # x^2 - 3 = 0
        "field_discriminant": 12,
        "quadratic_radicand_d": 3,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        "fundamental_units_coeffs": [[2, 1]],  # 2 + sqrt(3), N = +1, R_K = ln(2 + sqrt(3)) = 1.316957897
    },
    "unit_q_sqrt13_maximal_order": {
        "canonical_name": "unit_q_sqrt13_maximal_order_disc13",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_unit_group",
        "defining_polynomial": [1, -1, -3],  # x^2 - x - 3 = 0, theta = (1 + sqrt(13))/2
        "field_discriminant": 13,
        "quadratic_radicand_d": 13,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        # eps_1 = 1 + theta = (3 + sqrt(13))/2, N = -1, index [O_K^* : Z[sqrt(13)]^*] = 3!
        "fundamental_units_coeffs": [[1, 1]],
        "suborder_pell_unit_index": 3,
    },
    "unit_q_sqrt17_dyadic": {
        "canonical_name": "unit_q_sqrt17_richaud_degert_disc17",
        "field_family": "richaud_degert_unit",
        "default_problem_type": "real_quadratic_unit_group",
        "defining_polynomial": [1, -1, -4],  # x^2 - x - 4 = 0, theta = (1 + sqrt(17))/2
        "field_discriminant": 17,
        "quadratic_radicand_d": 17,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        "fundamental_units_coeffs": [[3, 2]],  # 3 + 2*theta = 4 + sqrt(17), N = -1, R_K = ln(4 + sqrt(17))
    },
    "unit_q_sqrt61_compact": {
        "canonical_name": "unit_q_sqrt61_compact_power_product_disc61",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_unit_group",
        "defining_polynomial": [1, -1, -15],  # x^2 - x - 15 = 0, theta = (1 + sqrt(61))/2
        "field_discriminant": 61,
        "quadratic_radicand_d": 61,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        # eps_1 = 17 + 5*theta = (39 + 5*sqrt(61))/2 = (2 + theta)^1 * (3 + theta)^2 * 3^{-2}, N = -1!
        "fundamental_units_coeffs": [[17, 5]],
        "suborder_pell_unit_index": 3,
        "compact_factors_coeffs": [[[2, 1], 1], [[3, 1], 2], [[3, 0], -2]],
    },
    "cubic_plastic_disc_minus23": {
        "canonical_name": "cubic_dedekind_plastic_min_regulator_disc_minus23",
        "field_family": "complex_cubic",
        "default_problem_type": "cubic_unit_group",
        "defining_polynomial": [1, 0, -1, -1],  # x^3 - x - 1 = 0, Delta_K = -23 (minimum cubic regulator!)
        "field_discriminant": -23,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0, 0],
        "fundamental_units_coeffs": [[0, 1, 0]],  # eps_1 = theta, N(theta) = +1, R_K = ln(1.3247179572...) = 0.281199574
    },
    "cubic_pure_q_cbrt2": {
        "canonical_name": "cubic_pure_q_cbrt2_disc_minus108",
        "field_family": "complex_cubic",
        "default_problem_type": "cubic_unit_group",
        "defining_polynomial": [1, 0, 0, -2],  # x^3 - 2 = 0, Delta_K = -108
        "field_discriminant": -108,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0, 0],
        "fundamental_units_coeffs": [[1, 1, 1]],  # eps_1 = 1 + theta + theta^2 = (theta - 1)^{-1}, N = +1
        # S-unit generators gamma_1 = theta (v_{p2}=1, v_{p3}=0), gamma_2 = theta + 1 (v_{p2}=0, v_{p3}=1),
        # gamma_3 = (theta + 1)^3 / 3? Or gamma_3 = 1 + theta + theta^2 (v_{p2}=0, v_{p3}=0 -> kernel generator!)
        "s_unit_valuation_matrix": [
            [1, 0, 1],   # v_{p2}(theta, theta+1, theta*(1+theta+theta^2)) = [1, 0, 1]
            [0, 1, 0],   # v_{p3}(theta, theta+1, theta*(1+theta+theta^2)) = [0, 1, 0]
        ],
        "s_unit_basis_elements_coeffs": [
            [0, 1, 0],      # gamma_1 = theta (norm 2)
            [1, 1, 0],      # gamma_2 = 1 + theta (norm 3)
            [2, 1, 1],      # gamma_3 = theta * (1 + theta + theta^2) = theta + theta^2 + 2 (norm 2); gamma_3 * gamma_1^{-1} = 1 + theta + theta^2!
        ],
    },
    "cubic_real_shanks_disc49": {
        "canonical_name": "cubic_totally_real_shanks_disc49",
        "field_family": "totally_real_cubic",
        "default_problem_type": "cubic_unit_group",
        "defining_polynomial": [1, -1, -2, 1],  # x^3 - x^2 - 2x + 1 = 0, Q(2 cos(2pi/7)), Delta_K = 49
        "field_discriminant": 49,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0, 0],
        "fundamental_units_coeffs": [[0, 1, 0], [-1, 1, 0]],  # R_K = 0.525454682
    },
    "cubic_real_abelian_disc81": {
        "canonical_name": "cubic_totally_real_abelian_disc81",
        "field_family": "totally_real_cubic",
        "default_problem_type": "cubic_unit_group",
        "defining_polynomial": [1, 0, -3, 1],  # x^3 - 3x + 1 = 0, Q(2 cos(2pi/9)), Delta_K = 81
        "field_discriminant": 81,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0, 0],
        "fundamental_units_coeffs": [[0, 1, 0], [-2, 0, 1]],  # R_K = 0.849287451
    },
    "biquadratic_q_sqrt2_sqrt3": {
        "canonical_name": "biquadratic_totally_real_q_sqrt2_sqrt3_disc2304",
        "field_family": "arbitrary_degree_number_field",
        "default_problem_type": "arbitrary_degree_unit_group",
        "defining_polynomial": [1, 0, -4, 0, 1],  # x^4 - 4x^2 + 1 = 0, theta = (sqrt(6)+sqrt(2))/2, Delta_K = 2304
        "field_discriminant": 2304,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0, 0, 0],
        "fundamental_units_coeffs": [
            [0, 1, 0, 0],       # theta = sqrt(2 + sqrt(3))
            [1, -3, 0, 1],      # 1 + sqrt(2)
            [-2, -3, 1, 1],     # sqrt(3) + sqrt(2) = sqrt(5 + 2*sqrt(6))
        ],
        "kuroda_subfield_regulators": [
            math.log(1.0 + math.sqrt(2.0)),
            math.log(2.0 + math.sqrt(3.0)),
            math.log(5.0 + 2.0 * math.sqrt(6.0)),
        ],
        "kuroda_unit_index_q": 4,
    },
    "quintic_real_disc14641": {
        "canonical_name": "quintic_totally_real_ehks_disc14641",
        "field_family": "arbitrary_degree_number_field",
        "default_problem_type": "arbitrary_degree_unit_group",
        "defining_polynomial": [1, 1, -4, -3, 3, 1],  # Q(2 cos(2pi/11)), d = 5, r = 4, Delta_K = 11^4 = 14641
        "field_discriminant": 14641,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0, 0, 0, 0],
        "fundamental_units_coeffs": [
            [0, 1, 0, 0, 0],
            [-2, 0, 1, 0, 0],
            [0, -3, 0, 1, 0],
            [2, 0, -4, 0, 1],
        ],
    },
    "cyclotomic_q_zeta5": {
        "canonical_name": "cyclotomic_q_zeta5_rank1_disc125",
        "field_family": "cyclotomic",
        "default_problem_type": "cyclotomic_unit_group",
        "defining_polynomial": [1, 1, 1, 1, 1],  # Phi_5(x), d = 4, r = 1, w_K = 10
        "field_discriminant": 125,
        "cyclotomic_conductor_m": 5,
        "torsion_order": 10,
        "torsion_generator_coeffs": [0, 0, 0, -1],  # -zeta_5^3 has order 10
        "fundamental_units_coeffs": [[1, 1, 0, 0]],  # 1 + zeta_5, R_K = 2*ln(phi) = 0.962423650
        "maximal_real_subfield_regulator": math.log(0.5 * (1.0 + math.sqrt(5.0))),
        "hasse_unit_index_q": 1,
        "sinnott_circular_index": 1,
    },
    "cyclotomic_q_zeta8": {
        "canonical_name": "cyclotomic_q_zeta8_rank1_disc256",
        "field_family": "cyclotomic",
        "default_problem_type": "cyclotomic_unit_group",
        "defining_polynomial": [1, 0, 0, 0, 1],  # Phi_8(x) = x^4 + 1, d = 4, r = 1, w_K = 8
        "field_discriminant": 256,
        "cyclotomic_conductor_m": 8,
        "torsion_order": 8,
        "torsion_generator_coeffs": [0, 1, 0, 0],  # zeta_8 has order 8
        "fundamental_units_coeffs": [[1, 1, 0, -1]],  # 1 + zeta_8 - zeta_8^3 = 1 + sqrt(2), R_K = 2*ln(1+sqrt(2))
        "maximal_real_subfield_regulator": math.log(1.0 + math.sqrt(2.0)),
        "hasse_unit_index_q": 1,
        "sinnott_circular_index": 1,
    },
    "cyclotomic_q_zeta7": {
        "canonical_name": "cyclotomic_q_zeta7_rank2_disc_minus16807",
        "field_family": "cyclotomic",
        "default_problem_type": "cyclotomic_unit_group",
        "defining_polynomial": [1, 1, 1, 1, 1, 1, 1],  # Phi_7(x), d = 6, r = 2, w_K = 14
        "field_discriminant": -16807,
        "cyclotomic_conductor_m": 7,
        "torsion_order": 14,
        "torsion_generator_coeffs": [0, -1, 0, 0, 0, 0],  # -zeta_7 has order 14
        "fundamental_units_coeffs": [
            [1, 1, 0, 0, 0, 0],     # 1 + zeta_7 = (1 - zeta_7^2)/(1 - zeta_7)
            [1, 1, 1, 0, 0, 0],     # 1 + zeta_7 + zeta_7^2 = (1 - zeta_7^3)/(1 - zeta_7)
        ],
        "maximal_real_subfield_regulator": 0.5254546821225727,
        "hasse_unit_index_q": 1,
        "sinnott_circular_index": 1,
    },
    "torsion_gaussian_q_i": {
        "canonical_name": "torsion_gaussian_q_i_order4",
        "field_family": "imaginary_quadratic_torsion",
        "default_problem_type": "torsion_roots_of_unity",
        "defining_polynomial": [1, 0, 1],  # x^2 + 1 = 0, Z[i]^* = {+-1, +-i}
        "field_discriminant": -4,
        "quadratic_radicand_d": -1,
        "torsion_order": 4,
        "torsion_generator_coeffs": [0, 1],  # i
        "fundamental_units_coeffs": [],
    },
    "torsion_eisenstein_q_zeta3": {
        "canonical_name": "torsion_eisenstein_q_zeta3_order6",
        "field_family": "imaginary_quadratic_torsion",
        "default_problem_type": "torsion_roots_of_unity",
        "defining_polynomial": [1, 1, 1],  # x^2 + x + 1 = 0, Z[zeta_3]^* has order 6
        "field_discriminant": -3,
        "quadratic_radicand_d": -3,
        "torsion_order": 6,
        "torsion_generator_coeffs": [1, 1],  # 1 + zeta_3 = -zeta_3^2 has order 6
        "fundamental_units_coeffs": [],
    },
    "torsion_imag_quad_d_minus5": {
        "canonical_name": "torsion_imag_quadratic_q_sqrt_minus5_order2",
        "field_family": "imaginary_quadratic_torsion",
        "default_problem_type": "torsion_roots_of_unity",
        "defining_polynomial": [1, 0, 5],  # x^2 + 5 = 0, O_K^* = {+-1}
        "field_discriminant": -20,
        "quadratic_radicand_d": -5,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        "fundamental_units_coeffs": [],
    },
    "regulator_witness_d17": {
        "canonical_name": "regulator_phase_witness_disc17",
        "field_family": "richaud_degert_unit",
        "default_problem_type": "regulator_phase_witness",
        "defining_polynomial": [1, -1, -4],
        "field_discriminant": 17,
        "quadratic_radicand_d": 17,
        "torsion_order": 2,
        "torsion_generator_coeffs": [-1, 0],
        "fundamental_units_coeffs": [[3, 2]],
        "trial_wavevector": 0.5,
    },
}


def _parse_parametric_unit_group(name: str) -> dict[str, Any] | None:
    """Resolve scalable high-bit & high-degree parametric benchmarks (`hallgren_unit_2048`,
    `schmidt_vollmer_unit_2048`, `unit_rd_b4096`, `ehks_deg64_unit`, `biasse_song_deg64_unit`,
    `cyclotomic_m512_unit`) analytically in $\\mathcal{O}(1)$ memory!
    """
    s = name.strip().lower()

    m_rd = re.fullmatch(r"unit_rd_b(\d+)", s)
    if m_rd:
        b_bits = max(5, int(m_rd.group(1)))
        k_exp = max(2, (b_bits - 1) // 2)
        # D = 2^{2k} + 1 == 1 (mod 4) for k >= 1; fundamental unit 2^k + sqrt(2^{2k} + 1) has norm -1!
        # Exact regulator R_K = asinh(2^k) = k*ln(2) + ln(2) + log1p(sqrt(1 + 2^{-2k}) - 1)/...
        corr = math.log(0.5 * (1.0 + math.sqrt(1.0 + (2.0 ** (-2 * min(k_exp, 500))))))
        reg_exact = float(k_exp) * math.log(2.0) + math.log(2.0) + corr
        return {
            "canonical_name": f"parametric_richaud_degert_unit_{2 * k_exp + 1}b",
            "field_family": "richaud_degert_unit",
            "default_problem_type": "real_quadratic_unit_group",
            "field_degree": 2,
            "r1_real_embeddings": 2,
            "r2_complex_pairs": 0,
            "unit_rank": 1,
            "torsion_order": 2,
            "bit_length_n": 2 * k_exp + 1,
            "rd_exponent_k": k_exp,
            "closed_form_regulator": reg_exact,
            "fundamental_unit_norm": -1,
            "parametric_only": True,
        }

    m_hsv = re.fullmatch(r"(?:hallgren|schmidt_vollmer)_unit_(\d+)", s)
    if m_hsv:
        n_bits = max(8, int(m_hsv.group(1)))
        return {
            "canonical_name": f"parametric_constant_degree_unit_{n_bits}b",
            "field_family": "real_quadratic",
            "default_problem_type": "real_quadratic_unit_group",
            "field_degree": 2,
            "r1_real_embeddings": 2,
            "r2_complex_pairs": 0,
            "unit_rank": 1,
            "torsion_order": 2,
            "bit_length_n": n_bits,
            "parametric_only": True,
        }

    m_deg = re.fullmatch(r"(?:ehks|biasse_song)_deg(\d+)_unit", s)
    if m_deg:
        deg_d = max(2, int(m_deg.group(1)))
        # Totally real field of degree d: r1 = d, r2 = 0, unit rank r = d - 1
        n_bits = max(8, int(round(2.0 * deg_d * max(1.0, math.log2(deg_d)))))
        return {
            "canonical_name": f"parametric_arbitrary_degree_unit_d{deg_d}_r{deg_d - 1}",
            "field_family": "arbitrary_degree_number_field",
            "default_problem_type": "arbitrary_degree_unit_group",
            "field_degree": deg_d,
            "r1_real_embeddings": deg_d,
            "r2_complex_pairs": 0,
            "unit_rank": deg_d - 1,
            "torsion_order": 2,
            "bit_length_n": n_bits,
            "parametric_only": True,
        }

    m_cyc = re.fullmatch(r"cyclotomic_m(\d+)_unit", s)
    if m_cyc:
        m_cond = max(3, int(m_cyc.group(1)))
        phi_m = _euler_totient(m_cond)
        r2 = max(1, phi_m // 2)
        w_k = m_cond if (m_cond % 2 == 0) else (2 * m_cond)
        n_bits = max(4, int(math.ceil(_cyclotomic_discriminant_log2(m_cond))))
        return {
            "canonical_name": f"parametric_cyclotomic_unit_m{m_cond}_deg{phi_m}",
            "field_family": "cyclotomic",
            "default_problem_type": "cyclotomic_unit_group",
            "cyclotomic_conductor_m": m_cond,
            "field_degree": phi_m,
            "r1_real_embeddings": 0,
            "r2_complex_pairs": r2,
            "unit_rank": max(0, r2 - 1),
            "torsion_order": w_k,
            "bit_length_n": n_bits,
            "hasse_unit_index_q": 1 if len({p for p in range(2, min(m_cond + 1, 2000)) if m_cond % p == 0 and all(p % q != 0 for q in range(2, int(math.isqrt(p)) + 1))}) <= 1 else 2,
            "parametric_only": True,
        }

    return None


@dataclass(frozen=True)
class UnitGroupParams:
    """Problem specification for *Unit Group* (`unit_group`)."""

    instance: Any = "unit_q_sqrt5_golden"
    problem_type: UnitGroupProblemType | None = None
    defining_polynomial: list[int] | None = None
    quadratic_radicand_d: int | None = None
    field_discriminant: int | None = None
    bit_length_n: int | None = None
    field_degree: int | None = None
    cyclotomic_conductor_m: int | None = None
    fundamental_units_coeffs: list[list[int]] | None = None
    torsion_order: int | None = None
    solution_modulus: int = 1_000_000_007
    trial_wavevector: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["qft_readout", "full_register"] = "qft_readout"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitGroupParams":
        raw_ang = data.get("evaluation_angle")
        parsed_ang: float | sp.Basic | None = None
        if raw_ang is not None:
            if isinstance(raw_ang, (int, float)):
                parsed_ang = float(raw_ang)
            elif isinstance(raw_ang, sp.Basic):
                parsed_ang = raw_ang
            elif isinstance(raw_ang, str):
                s_a = raw_ang.strip()
                try:
                    parsed_ang = float(s_a)
                except ValueError:
                    parsed_ang = sp.sympify(s_a)

        raw_poly = data.get("defining_polynomial")
        parsed_poly = [int(c) for c in raw_poly] if raw_poly is not None else None
        raw_fu = data.get("fundamental_units_coeffs")
        parsed_fu = [[int(x) for x in row] for row in raw_fu] if raw_fu is not None else None

        has_custom = any(
            x is not None
            for x in (
                parsed_poly,
                data.get("quadratic_radicand_d"),
                data.get("field_discriminant"),
                data.get("bit_length_n"),
                data.get("field_degree"),
                data.get("cyclotomic_conductor_m"),
            )
        )
        default_inst = None if has_custom else "unit_q_sqrt5_golden"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            defining_polynomial=parsed_poly,
            quadratic_radicand_d=int(data["quadratic_radicand_d"]) if data.get("quadratic_radicand_d") is not None else None,
            field_discriminant=int(data["field_discriminant"]) if data.get("field_discriminant") is not None else None,
            bit_length_n=int(data["bit_length_n"]) if data.get("bit_length_n") is not None else None,
            field_degree=int(data["field_degree"]) if data.get("field_degree") is not None else None,
            cyclotomic_conductor_m=int(data["cyclotomic_conductor_m"]) if data.get("cyclotomic_conductor_m") is not None else None,
            fundamental_units_coeffs=parsed_fu,
            torsion_order=int(data["torsion_order"]) if data.get("torsion_order") is not None else None,
            solution_modulus=int(data.get("solution_modulus", 1_000_000_007)),
            trial_wavevector=float(data["trial_wavevector"]) if data.get("trial_wavevector") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "qft_readout")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class UnitGroupHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Unit Group*."""

    method: UnitGroupSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qft_qubits_per_coord: int = 4
    gaussian_sigma: float = 2.6
    qpe_bits: int = 5
    dyadic_phase_qubits: int = 5
    dqc1_mixed_qubits: int = 2
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitGroupHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            qft_qubits_per_coord=int(data.get("qft_qubits_per_coord", 4)),
            gaussian_sigma=float(data.get("gaussian_sigma", 2.6)),
            qpe_bits=int(data.get("qpe_bits", 5)),
            dyadic_phase_qubits=int(data.get("dyadic_phase_qubits", 5)),
            dqc1_mixed_qubits=int(data.get("dqc1_mixed_qubits", 2)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def _squarefree_kernel(n: int) -> int:
    if n == 0:
        raise ValueError("Quadratic radicand D must be nonzero.")
    sgn = -1 if n < 0 else 1
    m = abs(int(n))
    out = 1
    p = 2
    while p * p <= m:
        cnt = 0
        while m % p == 0:
            m //= p
            cnt ^= 1
        if cnt:
            out *= p
        p += 1
    if m > 1:
        out *= m
    return sgn * out


def resolve_unit_group_specification(
    instance: Any = "unit_q_sqrt5_golden",
    *,
    problem_type: str | None = None,
    defining_polynomial: Sequence[int] | None = None,
    quadratic_radicand_d: int | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    fundamental_units_coeffs: Sequence[Sequence[int]] | None = None,
    torsion_order: int | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
) -> dict[str, Any]:
    """Resolve named, parametric, or custom number-field definitions into a normalized Unit Group specification."""
    import numpy as np

    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_UNIT_GROUP_INSTANCES:
            base = dict(_NAMED_UNIT_GROUP_INSTANCES[key])
        else:
            parsed = _parse_parametric_unit_group(key)
            if parsed is not None:
                base = parsed
            else:
                raise ValueError(
                    f"Unknown Unit Group instance '{instance}'. "
                    f"Available named presets: {sorted(_NAMED_UNIT_GROUP_INSTANCES.keys())} "
                    f"(plus parametric 'hallgren_unit_<bits>', 'schmidt_vollmer_unit_<bits>', "
                    f"'unit_rd_b<bits>', 'ehks_deg<d>_unit', 'biasse_song_deg<d>_unit', 'cyclotomic_m<m>_unit')."
                )

    poly: list[int] | None = (
        [int(c) for c in defining_polynomial]
        if defining_polynomial is not None
        else (list(base["defining_polynomial"]) if base.get("defining_polynomial") is not None else None)
    )
    q_rad = int(quadratic_radicand_d) if quadratic_radicand_d is not None else base.get("quadratic_radicand_d")
    m_cond = int(cyclotomic_conductor_m) if cyclotomic_conductor_m is not None else base.get("cyclotomic_conductor_m")

    if poly is None and q_rad is not None:
        d_sf = _squarefree_kernel(q_rad)
        if abs(d_sf) == 1 and d_sf > 0:
            raise ValueError("quadratic_radicand_d cannot be a positive perfect square.")
        q_rad = d_sf
        if d_sf % 4 == 1:
            # Maximal order Z[(1 + sqrt(D))/2]: minimal polynomial x^2 - x - (D - 1)/4 = 0!
            poly = [1, -1, -(d_sf - 1) // 4]
            disc_auto = d_sf
        else:
            poly = [1, 0, -d_sf]
            disc_auto = 4 * d_sf
        base.setdefault("field_discriminant", disc_auto)
        if d_sf < 0:
            base.setdefault("field_family", "imaginary_quadratic_torsion")
            base.setdefault("default_problem_type", "torsion_roots_of_unity")
            base.setdefault("torsion_order", 4 if d_sf == -1 else (6 if d_sf == -3 else 2))
        else:
            base.setdefault("field_family", "real_quadratic")
            base.setdefault("default_problem_type", "real_quadratic_unit_group")
            base.setdefault("torsion_order", 2)

    if poly is None and m_cond is not None and m_cond <= 36 and not base.get("parametric_only", False):
        x_sym = sp.Symbol("x")
        cyc_p = sp.Poly(sp.cyclotomic_poly(m_cond, x_sym), x_sym)
        poly = [int(c) for c in cyc_p.all_coeffs()]
        base.setdefault("field_family", "cyclotomic")
        base.setdefault("default_problem_type", "cyclotomic_unit_group")
        base.setdefault("torsion_order", m_cond if m_cond % 2 == 0 else 2 * m_cond)

    if poly is not None:
        if len(poly) < 3 or poly[0] != 1:
            raise ValueError("defining_polynomial must be monic of degree >= 2 with leading coefficient 1.")
        deg_d = len(poly) - 1
        roots = np.roots(np.asarray(poly, dtype=float))
        r1 = sum(1 for z in roots if abs(float(np.imag(z))) < 1e-7)
        r2 = (deg_d - r1) // 2
        if r1 + 2 * r2 != deg_d:
            raise ValueError(f"Invalid root signature ({r1}, {r2}) for degree-{deg_d} polynomial {poly}.")
        unit_rank = r1 + r2 - 1
        if torsion_order is not None:
            w_k = int(torsion_order)
        elif base.get("torsion_order") is not None:
            w_k = int(base["torsion_order"])
        elif r1 >= 1:
            w_k = 2
        elif m_cond is not None:
            w_k = m_cond if m_cond % 2 == 0 else 2 * m_cond
        else:
            w_k = 2

        if field_discriminant is not None:
            disc_val: int | None = int(field_discriminant)
        elif base.get("field_discriminant") is not None:
            disc_val = int(base["field_discriminant"])
        else:
            x_sym = sp.Symbol("x")
            disc_val = int(sp.discriminant(sp.Poly(poly, x_sym)))

        n_bits = (
            int(bit_length_n)
            if bit_length_n is not None
            else int(base.get("bit_length_n", max(2, abs(disc_val).bit_length())))
        )
        parametric_only = False
    else:
        deg_d = int(field_degree if field_degree is not None else base.get("field_degree", 2))
        r1 = int(base.get("r1_real_embeddings", deg_d))
        r2 = int(base.get("r2_complex_pairs", (deg_d - r1) // 2))
        unit_rank = int(base.get("unit_rank", max(0, r1 + r2 - 1)))
        w_k = int(torsion_order if torsion_order is not None else base.get("torsion_order", 2))
        disc_val = int(field_discriminant) if field_discriminant is not None else base.get("field_discriminant")
        n_bits = int(
            bit_length_n
            if bit_length_n is not None
            else base.get("bit_length_n", max(4, abs(disc_val).bit_length() if disc_val is not None else 64))
        )
        parametric_only = True

    fam = str(base.get("field_family", "real_quadratic" if (deg_d == 2 and r1 == 2) else "arbitrary_degree_number_field"))
    pt_default = base.get(
        "default_problem_type",
        "torsion_roots_of_unity"
        if unit_rank == 0
        else (
            "real_quadratic_unit_group"
            if deg_d == 2
            else ("cubic_unit_group" if deg_d == 3 else ("cyclotomic_unit_group" if fam == "cyclotomic" else "arbitrary_degree_unit_group"))
        ),
    )
    pt = str(problem_type or pt_default)

    fu_coeffs = (
        [[int(c) for c in row] for row in fundamental_units_coeffs]
        if fundamental_units_coeffs is not None
        else (
            [[int(c) for c in row] for row in base["fundamental_units_coeffs"]]
            if base.get("fundamental_units_coeffs") is not None
            else None
        )
    )

    label = str(base.get("canonical_name", f"custom_number_field_deg{deg_d}_bits{n_bits}"))
    out: dict[str, Any] = {
        "label": label,
        "field_family": fam,
        "problem_type": pt,
        "defining_polynomial": poly,
        "quadratic_radicand_d": q_rad,
        "cyclotomic_conductor_m": m_cond,
        "field_degree": deg_d,
        "r1_real_embeddings": r1,
        "r2_complex_pairs": r2,
        "unit_rank": unit_rank,
        "torsion_order": w_k,
        "torsion_generator_coeffs": base.get("torsion_generator_coeffs", [-1] + [0] * max(0, deg_d - 1)),
        "field_discriminant": disc_val,
        "bit_length_n": max(2, n_bits),
        "fundamental_units_coeffs": fu_coeffs,
        "solution_modulus": max(2, int(solution_modulus)),
        "trial_wavevector": float(trial_wavevector if trial_wavevector is not None else base.get("trial_wavevector", 0.5)),
        "parametric_only": parametric_only,
    }
    for k_extra in (
        "suborder_pell_unit_index",
        "compact_factors_coeffs",
        "s_unit_valuation_matrix",
        "s_unit_basis_elements_coeffs",
        "kuroda_subfield_regulators",
        "kuroda_unit_index_q",
        "maximal_real_subfield_regulator",
        "hasse_unit_index_q",
        "sinnott_circular_index",
        "rd_exponent_k",
        "closed_form_regulator",
        "fundamental_unit_norm",
    ):
        if k_extra in base:
            out[k_extra] = base[k_extra]
    return out


def estimate_unit_group_complexity_profile(
    resolved: dict[str, Any],
    *,
    regulator_hint: float | None = None,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Compute asymptotic & concrete query/gate/space complexity bounds across Hallgren `[50]`,
    Schmidt & Vollmer `[116]`, Eisenträger–Hallgren–Kitaev–Song `[213]`, Biasse & Song `[329]`,
    and classical Voronoï–Buchmann / subexponential $L_{|\\Delta_K|}[1/2, c]$ algorithms.
    """
    deg_d = max(2, int(resolved["field_degree"]))
    r1 = int(resolved["r1_real_embeddings"])
    r2 = int(resolved["r2_complex_pairs"])
    r_rank = max(0, int(resolved["unit_rank"]))
    w_k = max(2, int(resolved["torsion_order"]))
    n_bits = max(2, int(resolved["bit_length_n"]))
    eps = max(1e-15, float(error_budget))
    lg_eps = max(1.0, math.log2(2.0 / eps))

    # Zimmert (1981) universal lower bound: R_K / w_K >= 0.0204 * exp(0.46 * r1 + 0.10 * r2)
    zimmert_lb = 1.0 if r_rank == 0 else float(w_k * 0.0204 * math.exp(min(300.0, 0.46 * r1 + 0.10 * r2)))
    # Landau / Louboutin upper bound log_2(R_K) <= 0.5 * n_bits + d * log_2(n_bits)
    regulator_log2_ub = 0.0 if r_rank == 0 else (0.5 * float(n_bits) + 0.5 * float(deg_d) * math.log2(max(2, n_bits)))
    reg_val = float(regulator_hint) if (regulator_hint is not None and regulator_hint > 0) else zimmert_lb

    # 1. Hallgren [50] / Schmidt & Vollmer [116] constant-degree HSP: poly(n_bits) * d^{O(d^2)}
    const_deg_exp = min(80.0, 0.35 * float(deg_d * deg_d) * math.log2(max(2, deg_d)))
    hallgren_stoc05_ops = float((max(1, r_rank) ** 2) * (n_bits ** 3) * (2.0 ** const_deg_exp) * lg_eps)
    schmidt_vollmer_qubits = int((3 * max(1, r_rank) + 2) * n_bits + max(4, int(lg_eps)))
    hallgren_stoc05_qubits = int((5 * max(1, r_rank) + 2) * n_bits + max(6, int(lg_eps)))

    # 2. Eisentrager, Hallgren, Kitaev & Song [213] (STOC '14) arbitrary-degree continuous-R^r HSP: poly(d, n_bits)!
    ehks_stoc14_ops = float((deg_d ** 4) * (n_bits ** 3) * lg_eps)
    ehks_stoc14_qubits = int(max(1, r_rank) * (2 * n_bits + int(math.ceil(4.0 * math.log2(max(2, deg_d)))) + 8) + 2 * deg_d * n_bits)

    # 3. Biasse & Song [329] (SODA '16) S-unit valuation-kernel HSP (under GRH: |S| = O(log^2 |Delta_K|)): poly(d, n_bits)
    s_card_est = max(2, int(min(2048, round(0.5 * ((n_bits * 0.693) ** 2) / max(1.0, float(deg_d))))))
    biasse_song_ops = float((deg_d ** 3) * (s_card_est ** 1.5) * (n_bits ** 2) * lg_eps)

    # 4. Classical Voronoi-Buchmann infrastructure walk: O~(|Delta_K|^{1/2}) -> log2 = 0.5 * n_bits!
    classical_voronoi_log2_ops = 0.5 * float(n_bits) + 2.0 * math.log2(max(2, deg_d))
    # 5. Classical Buchmann subexponential index-calculus L_{|Delta_K|}[1/2, c]: exp(c * sqrt(ln|Delta| * ln ln|Delta|))
    ln_disc = max(2.0, float(n_bits) * math.log(2.0))
    classical_subexp_log2_ops = 1.442695 * (1.22 * math.sqrt(ln_disc * max(1.0, math.log(ln_disc))) + deg_d * math.log(max(2, deg_d)))

    return {
        "field_degree_d": deg_d,
        "signature_r1_r2": [r1, r2],
        "dirichlet_unit_rank_r": r_rank,
        "torsion_order_w_k": w_k,
        "discriminant_bit_length_n": n_bits,
        "zimmert_regulator_lower_bound": zimmert_lb,
        "landau_regulator_log2_upper_bound": regulator_log2_ub,
        "regulator_estimate": reg_val,
        "hallgren_stoc05_gate_estimate": hallgren_stoc05_ops,
        "hallgren_stoc05_logical_qubits": hallgren_stoc05_qubits,
        "schmidt_vollmer_logical_qubits": schmidt_vollmer_qubits,
        "ehks_arbitrary_degree_gate_estimate": ehks_stoc14_ops,
        "ehks_arbitrary_degree_logical_qubits": ehks_stoc14_qubits,
        "biasse_song_s_unit_gate_estimate": biasse_song_ops,
        "classical_voronoi_buchmann_log2_ops": classical_voronoi_log2_ops,
        "classical_buchmann_subexponential_log2_ops": classical_subexp_log2_ops,
        "in_superpolynomial_quantum_speedup_regime": bool(
            (n_bits >= 32 and r_rank >= 1) or deg_d >= 8
        ),
    }


def analyze_unit_group(
    instance: Any = "unit_q_sqrt5_golden",
    *,
    problem_type: str | None = None,
    defining_polynomial: Sequence[int] | None = None,
    quadratic_radicand_d: int | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    fundamental_units_coeffs: Sequence[Sequence[int]] | None = None,
    torsion_order: int | None = None,
    solution_modulus: int = 1_000_000_007,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Comprehensive algebraic-number-theoretic, Dirichlet log-unit lattice, and quantum
    complexity analyzer for *Unit Group* (`unit_group`).

    - Computes exact signature $(r_1, r_2)$, Dirichlet unit rank $r = r_1 + r_2 - 1$, torsion
      roots-of-unity subgroup $\\mu(K) \\cong \\mathbb{Z}/w_K\\mathbb{Z}$, fundamental units
      $\\{\\varepsilon_1, \\dots, \\varepsilon_r\\}$ in compact & $\\mathbb{Z}[\\theta]$ basis representations,
      Archimedean logarithmic embeddings $\\mathrm{Log}(\\varepsilon_i)$, regulator $R_K = |\\det B_K|$,
      and dual log-unit lattice basis $B_K^* = (B_K^{-1})^T$ ($\\det B_K^* = 1 / R_K$).
    - Certifies **Norm $\\pm 1$ Unit Integrality** ($|N_{K/\\mathbb{Q}}(\\varepsilon_i)| = 1$),
      **Product-Formula Trace-Zero Hyperplane Identity** ($\\sum_{j=1}^{r_1+r_2} \\mathrm{Log}_j(\\varepsilon_i) = 0$),
      **Coordinate-Deletion Invariance** of $R_K$, **Zimmert's Universal Regulator Bound**,
      **Kuroda's Biquadratic Regulator Formula** ($R_K = \\frac{4}{Q_K} R_1 R_2 R_3$),
      **Hasse CM & Sinnott Cyclotomic Circular-Unit Indices**, and **Biasse–Song $S$-Unit Valuation Kernel**.
    - Scales analytically to **4096+ bit discriminants** (`unit_rd_b4096`, `hallgren_unit_4096`)
      and **degree $d = 128+$ number fields** (`ehks_deg128_unit`, `cyclotomic_m512_unit`) in
      $\\mathcal{O}(1)$ memory!
    """
    from tqg.algorithms.algebraic_number_theoretic.unit_group.common import (
        evaluate_unit_group_exact,
    )

    has_custom = any(
        x is not None
        for x in (
            defining_polynomial,
            quadratic_radicand_d,
            field_discriminant,
            bit_length_n,
            field_degree,
            cyclotomic_conductor_m,
        )
    )
    eff_inst = None if (has_custom and instance == "unit_q_sqrt5_golden") else instance
    resolved = resolve_unit_group_specification(
        eff_inst,
        problem_type=problem_type,
        defining_polynomial=defining_polynomial,
        quadratic_radicand_d=quadratic_radicand_d,
        field_discriminant=field_discriminant,
        bit_length_n=bit_length_n,
        field_degree=field_degree,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        fundamental_units_coeffs=fundamental_units_coeffs,
        torsion_order=torsion_order,
        solution_modulus=solution_modulus,
    )

    if resolved.get("parametric_only", False):
        r_closed = resolved.get("closed_form_regulator")
        comp = estimate_unit_group_complexity_profile(
            resolved,
            regulator_hint=r_closed,
            error_budget=error_budget,
        )
        return {
            "label": resolved["label"],
            "field_family": resolved["field_family"],
            "problem_type": resolved["problem_type"],
            "field_degree": resolved["field_degree"],
            "r1_real_embeddings": resolved["r1_real_embeddings"],
            "r2_complex_pairs": resolved["r2_complex_pairs"],
            "unit_rank": resolved["unit_rank"],
            "torsion_order": resolved["torsion_order"],
            "bit_length_n": resolved["bit_length_n"],
            "regulator_r": float(r_closed) if r_closed is not None else comp["regulator_estimate"],
            "rounded_regulator": int(round(r_closed)) if r_closed is not None else None,
            "fundamental_unit_norm": resolved.get("fundamental_unit_norm"),
            "zimmert_bound_verified": bool(
                r_closed is None or float(r_closed) >= comp["zimmert_regulator_lower_bound"] - 1e-12
            ),
            "parametric_only": True,
            "complexity_profile": comp,
        }

    exact = evaluate_unit_group_exact(resolved)
    comp = estimate_unit_group_complexity_profile(
        resolved,
        regulator_hint=exact["regulator_r"],
        error_budget=error_budget,
    )
    return {
        **exact,
        "parametric_only": False,
        "complexity_profile": comp,
    }
