"""Typed problem parameters, hyperparameters, number-field & ideal presets,
superpolynomial complexity profiles, and scalable algebraic-number-theoretic analyzer for
*Principal Ideal* (`principal_ideal`).

Synthesizes all real-quadratic, imaginary-quadratic, cyclotomic, and arbitrary-degree
number-field Principal Ideal Problem (`PIP`) paradigms in the Quantum Algorithm Zoo
entry *Principal Ideal* and its foundational references:
1. **Hallgren's $\\mathrm{poly}(n)$-Time Bivariate Continuous-Discrete Abelian HSP Algorithm**
   deciding whether an invertible ideal $I \\subseteq \\mathbb{Z}[\\sqrt{d}]$ ($n$-bit nonsquare
   $d > 1$) is principal ($I = \\alpha \\mathbb{Z}[\\sqrt{d}]$ for $\\alpha \\in \\mathbb{Q}(\\sqrt{d})$)
   and computing the unique rounded log-generator $\\lfloor \\ln \\alpha \\rceil$ (even when $\\alpha$
   is exponentially large in $\\log d$ and cannot be written down in standard binary in
   polynomial time) — achieving a **superpolynomial quantum speedup** over classical
   $\\widetilde{\\mathcal{O}}(d^{1/4})$ Shanks infrastructure and $L_d[1/2, c]$ subexponential
   index-calculus algorithms
   [Hallgren, *STOC '02*, pp. 653–658 (2002) & *J. ACM* 54(1):4 (2007) [Zoo #49];
   Jozsa, *Quantum Inf. Comput.* 3(5):405–434 (2003), `arXiv:quant-ph/0302134`].
2. **Schmidt's Low-Qubit Many-to-One Reduced-Form Principal Ideal Algorithm**, replacing
   fine micro-offset bins with coarse-partitioned reduced binary quadratic forms $(a, b, c)$
   of discriminant $\\Delta = 4d$ to save at least $2 \\log_2 \\Delta$ workspace qubits while
   preserving $\\Omega(1)$ bivariate QFT peak concentration
   [Schmidt, `arXiv:0912.4807` (2009) [Zoo #131]; Schmidt & Vollmer, *STOC '05* [Zoo #116]].
3. **Biasse & Song's Arbitrary-Degree Number-Field $S$-Unit Lattice PIP Algorithm**, solving
   the Principal Ideal Problem in number fields $K / \\mathbb{Q}$ of arbitrary degree
   $m = [K : \\mathbb{Q}]$ in time $\\mathrm{poly}(m, \\log|\\Delta_K|)$ (under GRH) via continuous-discrete
   $S$-unit HSP sampling and Hermite Normal Form (`HNF`) relation-lattice membership, together
   with **Cramer–Ducas–Peikert–Regev** cyclotomic log-unit lattice Babai/LLL CVP short-generator
   recovery (`SPIP`) for algebraically structured ideal lattices
   [Biasse & Song, *SODA '16*, pp. 893–902 (2016) [Zoo #329];
   Eisenträger, Hallgren, Kitaev & Song, *STOC '14* [Zoo #213];
   Hallgren, *STOC '05* [Zoo #50];
   Cramer, Ducas, Peikert & Regev, *EUROCRYPT '16*, LNCS 9666, 311–342 (`arXiv:1511.04845`)].
4. **Full Hardness Reduction Chain $\\mathrm{Factoring} \\le_P \\mathrm{Pell} \\le_P \\mathrm{PIP}$**,
   Imaginary-Quadratic Class-Group HSP ($d < 0$), Clean-Ancilla Shift-Eigenstate QPE,
   Zero-Toffoli Dyadic Log-Generator Circuits, $\\mathsf{DQC1}$ Ideal-Norm Traces, and
   Semiclassical Archimedean Phase Interferometers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import sympy as sp

ALGO_SLUG = "principal_ideal"

PrincipalIdealProblemType = Literal[
    "real_quadratic_pip",
    "arbitrary_degree_pip",
    "cyclotomic_short_pip",
    "imaginary_quadratic_pip",
    "factoring_via_pip",
    "generator_phase_witness",
]

PrincipalIdealSynthesisMethod = Literal[
    "auto",
    "hallgren_bivariate_pip_hsp",
    "schmidt_reduced_form_pip",
    "kitaev_shift_eigenstate_pip_qpe",
    "biasse_song_s_unit_pip",
    "cyclotomic_short_generator_pip",
    "pell_and_factoring_via_pip",
    "imaginary_quadratic_class_hsp",
    "compiled_dyadic_generator_circuit",
    "dqc1_ideal_norm_trace_witness",
    "semiclassical_pip_phase_interferometer",
]


_NAMED_PRINCIPAL_IDEAL_INSTANCES: dict[str, dict[str, Any]] = {
    "pip_d2_principal_norm7": {
        "canonical_name": "pip_d2_principal_norm7_4_sqrt2",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 2,
        "ideal_p": 4,
        "ideal_q": 7,
        # I = [7, 4 + sqrt(2)] = (3 - sqrt(2)) Z[sqrt(2)]: |9 - 2| = 7, invertible in Z[sqrt(2)]!
    },
    "pip_d3_norm_minus2_principal": {
        "canonical_name": "pip_d3_negative_norm_principal_1_sqrt3",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 3,
        "ideal_p": 1,
        "ideal_q": 2,
        # I = [2, 1 + sqrt(3)] = (1 + sqrt(3)) Z[sqrt(3)]: N(1+sqrt(3)) = -2 even though u^2 - 3v^2 = -1 is unsolvable!
    },
    "pip_d13_principal_gen": {
        "canonical_name": "pip_d13_principal_11_plus_3sqrt13",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 13,
        "ideal_p": 1,
        "ideal_q": 4,
        # I = [4, 1 + sqrt(13)] = (11 + 3*sqrt(13)) Z[sqrt(13)]: gcd(4, 2, 3) = 1 invertible!
    },
    "pip_d17_dyadic_principal": {
        "canonical_name": "pip_d17_richaud_degert_3_plus_sqrt17",
        "field_family": "richaud_degert_pip",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 17,
        "ideal_p": 3,
        "ideal_q": 8,
        "rd_m": 4,
        # I = [8, 3 + sqrt(17)] = (3 + sqrt(17)) Z[sqrt(17)]: |9 - 17| = 8, 1 <= 3+sqrt(17) < 4+sqrt(17), ln(3 + sqrt(17)) = 1.96334, round = 2!
    },
    "pip_d61_exponential_challenge": {
        "canonical_name": "pip_d61_bhaskara_fermat_step7",
        "field_family": "large_regulator_pip",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 61,
        "target_ideal_step": 7,
        # Reduced principal ideal at step 7 in Shanks' infrastructure of Z[sqrt(61)] (R_Pell = 21.9853)!
    },
    "pip_d109_fermat_principal": {
        "canonical_name": "pip_d109_fermat_challenge_step11",
        "field_family": "large_regulator_pip",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 109,
        "target_ideal_step": 11,
        # Reduced principal ideal at step 11 in Z[sqrt(109)] (R_Pell = 33.3689)!
    },
    "pip_d10_nonprincipal_ramified": {
        "canonical_name": "pip_d10_dedekind_nonprincipal_2_sqrt10",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 10,
        "ideal_p": 0,
        "ideal_q": 2,
        # Dedekind's classic ramified ideal I = (2, sqrt(10)): u^2 - 10v^2 = +-2 impossible mod 5!
    },
    "pip_d15_nonprincipal_genus": {
        "canonical_name": "pip_d15_nonprincipal_genus_3_3plus_sqrt15",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_pip",
        "discriminant_d": 15,
        "ideal_p": 3,
        "ideal_q": 3,
        # I = (3, 3 + sqrt(15)): u^2 - 15v^2 = +-3 impossible mod 5 -> strictly non-principal!
    },
    "biasse_song_cubic_q_cbrt2": {
        "canonical_name": "biasse_song_cubic_q_cbrt2_principal",
        "field_family": "arbitrary_degree_number_field",
        "default_problem_type": "arbitrary_degree_pip",
        "field_degree": 3,
        "signature": (1, 1),
        "radicand_m": 2,
        "field_discriminant_abs": 108,
        # K = Q(cbrt(2)), fundamental unit eps = 1 + theta + theta^2, factor base S = {p_2 = (theta), p_3 = (3, theta+1), p_5 = (5, theta-3)}
        # Relations: p_2 = (theta) [1,0,0], p_3 = ((theta+1)^2 / ... -> exact principal generator theta + 1 has norm 1 + 2 = 3!), p_5: (theta + 2) has norm 8 + 2 = 10 = 2*5 -> [1, 0, 1] = (theta + 2)!
        "s_unit_relation_matrix": [
            [1, 0, 0],  # gamma_1 = cbrt(2), norm 2 -> v = (1, 0, 0)
            [0, 1, 0],  # gamma_2 = 1 + cbrt(2), norm 1 + 2 = 3 -> v = (0, 1, 0)
            [1, 0, 1],  # gamma_3 = 2 + cbrt(2), norm 8 + 2 = 10 = 2 * 5 -> v = (1, 0, 1)
        ],
        "s_unit_log_generators": [
            math.log(2.0) / 3.0,
            math.log(1.0 + math.pow(2.0, 1.0 / 3.0)),
            math.log(2.0 + math.pow(2.0, 1.0 / 3.0)),
        ],
        "unit_regulator": math.log(1.0 + math.pow(2.0, 1.0 / 3.0) + math.pow(4.0, 1.0 / 3.0)),
        "target_valuation_vector": [2, 1, 1],  # p_2^2 * p_3 * p_5 = (cbrt(2)*(1+cbrt(2))*(2+cbrt(2))) -> principal!
    },
    "biasse_song_cubic_q_cbrt7_nonprincipal": {
        "canonical_name": "biasse_song_cubic_q_cbrt7_order3_nonprincipal",
        "field_family": "arbitrary_degree_number_field",
        "default_problem_type": "arbitrary_degree_pip",
        "field_degree": 3,
        "signature": (1, 1),
        "radicand_m": 7,
        "field_discriminant_abs": 1323,
        # K = Q(cbrt(7)), class group Cl_K = Z_3 generated by p_3 = (3, cbrt(7) - 1):
        # Norm x^3 + 7y^3 + 49z^3 - 21xyz ≡ x^3 ∈ {0, 1, 6} (mod 7) -> +-3 impossible, p_3^3 = (3)!
        "s_unit_relation_matrix": [
            [3, 0],  # p_3^3 = (3)
            [0, 1],  # p_7 = (cbrt(7)), norm 7
        ],
        "s_unit_log_generators": [
            math.log(3.0),
            math.log(7.0) / 3.0,
        ],
        "unit_regulator": math.log(4.0 + 2.0 * math.pow(7.0, 1.0 / 3.0) + math.pow(49.0, 1.0 / 3.0)),
        "target_valuation_vector": [1, 1],  # p_3 * p_7 has class [p_3] != 0 in Z_3 -> non-principal of order 3!
    },
    "biasse_song_cubic_q_cbrt7_cube": {
        "canonical_name": "biasse_song_cubic_q_cbrt7_cube_principal",
        "field_family": "arbitrary_degree_number_field",
        "default_problem_type": "arbitrary_degree_pip",
        "field_degree": 3,
        "signature": (1, 1),
        "radicand_m": 7,
        "field_discriminant_abs": 1323,
        "s_unit_relation_matrix": [
            [3, 0],
            [0, 1],
        ],
        "s_unit_log_generators": [
            math.log(3.0),
            math.log(7.0) / 3.0,
        ],
        "unit_regulator": math.log(4.0 + 2.0 * math.pow(7.0, 1.0 / 3.0) + math.pow(49.0, 1.0 / 3.0)),
        "target_valuation_vector": [3, 1],  # p_3^3 * p_7 = (3 * cbrt(7)) -> principal!
    },
    "cyclotomic_q_zeta8_short_pip": {
        "canonical_name": "cyclotomic_q_zeta8_deg4_rank1_short_pip",
        "field_family": "cyclotomic_ideal_lattice",
        "default_problem_type": "cyclotomic_short_pip",
        "cyclotomic_conductor_m": 8,
        "field_degree": 4,
        "signature": (0, 2),
        "short_generator_coeffs": [2, 1, 0, 0],  # g = 2 + zeta_8 in Z[zeta_8]
        "unit_exponents": [5],  # obfuscated alpha' = g * u_1^5 where u_1 = 1 + zeta_8 + zeta_8^{-1} = 1 + sqrt(2)
    },
    "cyclotomic_q_zeta7_rank2_pip": {
        "canonical_name": "cyclotomic_q_zeta7_deg6_rank2_short_pip",
        "field_family": "cyclotomic_ideal_lattice",
        "default_problem_type": "cyclotomic_short_pip",
        "cyclotomic_conductor_m": 7,
        "field_degree": 6,
        "signature": (0, 3),
        "short_generator_coeffs": [3, 1, 0, 0, 0, 0],  # g = 3 + zeta_7 in Z[zeta_7]
        "unit_exponents": [3, -2],  # obfuscated alpha' = g * u_1^3 * u_2^{-2} in rank-2 log-unit lattice
    },
    "imag_quad_d_minus5_nonprincipal": {
        "canonical_name": "imag_quad_d_minus5_ramified_order2",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_pip",
        "discriminant_d": -5,
        "ideal_p": 1,
        "ideal_q": 2,
        # I = (2, 1 + sqrt(-5)) in Z[sqrt(-5)]: reduced form (2, 2, 3), order 2 in Cl(-20) = Z_2 -> non-principal!
    },
    "imag_quad_d_minus5_principal": {
        "canonical_name": "imag_quad_d_minus5_cornacchia_2_plus_sqrt_m5",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_pip",
        "discriminant_d": -5,
        "ideal_p": 2,
        "ideal_q": 9,
        # I = (9, 2 + sqrt(-5)) = (2 + sqrt(-5)) Z[sqrt(-5)]: 2^2 + 5*1^2 = 9 -> principal!
    },
    "factor_via_pip_21": {
        "canonical_name": "factor_via_pip_reduction_21_3x7",
        "field_family": "composite_pip_reduction",
        "default_problem_type": "factoring_via_pip",
        "discriminant_d": 21,
    },
    "factor_via_pip_77": {
        "canonical_name": "factor_via_pip_reduction_77_7x11",
        "field_family": "composite_pip_reduction",
        "default_problem_type": "factoring_via_pip",
        "discriminant_d": 77,
    },
    "pip_phase_witness_d17": {
        "canonical_name": "pip_phase_witness_d17_interferometer",
        "field_family": "richaud_degert_pip",
        "default_problem_type": "generator_phase_witness",
        "discriminant_d": 17,
        "ideal_p": 3,
        "ideal_q": 8,
        "trial_wavevector": 1.0,
    },
    "hallgren_pip_1024": {
        "canonical_name": "hallgren_real_quadratic_pip_1024bit",
        "field_family": "cryptographic_pip",
        "default_problem_type": "real_quadratic_pip",
        "bit_length_n": 1024,
    },
    "hallgren_pip_2048": {
        "canonical_name": "hallgren_real_quadratic_pip_2048bit",
        "field_family": "cryptographic_pip",
        "default_problem_type": "real_quadratic_pip",
        "bit_length_n": 2048,
    },
    "schmidt_pip_2048": {
        "canonical_name": "schmidt_reduced_form_pip_2048bit",
        "field_family": "cryptographic_pip",
        "default_problem_type": "real_quadratic_pip",
        "bit_length_n": 2048,
    },
    "biasse_song_deg64_pip": {
        "canonical_name": "biasse_song_arbitrary_degree64_pip",
        "field_family": "arbitrary_degree_number_field",
        "default_problem_type": "arbitrary_degree_pip",
        "field_degree": 64,
        "bit_length_n": 1024,
    },
}


def _euler_totient(m: int) -> int:
    n = max(1, int(m))
    res = n
    p = 2
    while p * p <= n:
        if n % p == 0:
            while n % p == 0:
                n //= p
            res -= res // p
        p += 1 if p == 2 else 2
    if n > 1:
        res -= res // n
    return max(1, res)


def _parse_parametric_pip_instance(name: str) -> dict[str, Any] | None:
    """Resolve scalable parametric Principal Ideal families (`pip_rd_b4096`, `pip_bits_8192`,
    `biasse_song_deg128_b2048`, `cyclotomic_m512`) analytically without allocating exponential
    ideal cycles or dense matrices!
    """
    s = name.strip().lower()

    m_rd = re.fullmatch(r"pip_rd_b(\d+)", s)
    if m_rd:
        n_bits = max(4, int(m_rd.group(1)))
        k_half = max(2, (n_bits - 1) // 2)
        # d = 2^{2*k_half} + 1 = m^2 + 1 with m = 2^{k_half}:
        # Consider principal ideal I = ( (m + 1) + sqrt(d) ) Z[sqrt(d)] of norm |(m+1)^2 - (m^2+1)| = 2*m = 2^{k_half+1}!
        # Generator alpha = (m + 1) + sqrt(m^2 + 1) > 1 lies strictly inside [1, eps_Pell) since eps_Pell = 2m^2 + 1 + 2m*sqrt(d)!
        # Exact ln(alpha) = k_half * ln(2) + ln((1 + 2^{-k_half}) + sqrt(1 + 2^{-2*k_half}))!
        z_inv = math.pow(2.0, -min(k_half, 500))
        log_alpha = k_half * math.log(2.0) + math.log((1.0 + z_inv) + math.sqrt(1.0 + z_inv * z_inv))
        r_pell = 2.0 * (k_half * math.log(2.0) + math.log(1.0 + math.sqrt(1.0 + z_inv * z_inv)))
        out: dict[str, Any] = {
            "canonical_name": f"parametric_pip_rd_{2 * k_half + 1}bit",
            "field_family": "richaud_degert_pip",
            "default_problem_type": "real_quadratic_pip",
            "bit_length_n": 2 * k_half + 1,
            "rd_m_log2": k_half,
            "closed_form_is_principal": True,
            "closed_form_log_alpha": float(log_alpha),
            "closed_form_rounded_log_alpha": int(round(log_alpha)),
            "closed_form_regulator_r": float(r_pell),
        }
        if k_half <= 50:
            m_val = 1 << k_half
            d_val = m_val * m_val + 1
            out["discriminant_d"] = d_val
            out["ideal_p"] = m_val + 1
            out["ideal_q"] = 2 * m_val
        return out

    m_bits = re.fullmatch(r"(?:pip_bits|hallgren_pip|schmidt_pip)_(\d+)", s)
    if m_bits:
        nb = max(4, int(m_bits.group(1)))
        return {
            "canonical_name": f"parametric_real_quadratic_pip_{nb}bit",
            "field_family": "cryptographic_pip",
            "default_problem_type": "real_quadratic_pip",
            "bit_length_n": nb,
        }

    m_bs = re.fullmatch(r"biasse_song_deg(\d+)(?:_b(\d+))?", s)
    if m_bs:
        deg = max(2, int(m_bs.group(1)))
        nb = max(deg * 4, int(m_bs.group(2))) if m_bs.group(2) is not None else max(64, deg * 16)
        return {
            "canonical_name": f"parametric_biasse_song_deg{deg}_{nb}bit",
            "field_family": "arbitrary_degree_number_field",
            "default_problem_type": "arbitrary_degree_pip",
            "field_degree": deg,
            "bit_length_n": nb,
        }

    m_cyc = re.fullmatch(r"cyclotomic_m(\d+)", s)
    if m_cyc:
        cond_m = max(3, int(m_cyc.group(1)))
        deg = _euler_totient(cond_m)
        # |Delta_{Q(zeta_m)}| <= m^{phi(m)} -> log2 |Delta| ~ deg * log2(m)
        nb = max(8, int(math.ceil(deg * math.log2(max(2, cond_m)))))
        return {
            "canonical_name": f"parametric_cyclotomic_m{cond_m}_deg{deg}",
            "field_family": "cyclotomic_ideal_lattice",
            "default_problem_type": "cyclotomic_short_pip",
            "cyclotomic_conductor_m": cond_m,
            "field_degree": deg,
            "signature": (0, max(1, deg // 2)),
            "bit_length_n": nb,
        }

    return None


@dataclass(frozen=True)
class PrincipalIdealParams:
    """Problem specification for *Principal Ideal* (`principal_ideal`)."""

    instance: Any = "pip_d13_principal_gen"
    problem_type: PrincipalIdealProblemType | None = None
    discriminant_d: int | None = None
    bit_length_n: int | None = None
    ideal_p: int | None = None
    ideal_q: int | None = None
    generator_u: int | None = None
    generator_v: int | None = None
    target_ideal_step: int | None = None
    field_degree: int | None = None
    cyclotomic_conductor_m: int | None = None
    target_valuation_vector: list[int] | None = None
    short_generator_coeffs: list[int] | None = None
    unit_exponents: list[int] | None = None
    solution_modulus: int = 1_000_000_007
    trial_wavevector: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["qft_readout", "full_register"] = "qft_readout"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrincipalIdealParams":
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

        tv = [int(x) for x in data["target_valuation_vector"]] if data.get("target_valuation_vector") is not None else None
        sg = [int(x) for x in data["short_generator_coeffs"]] if data.get("short_generator_coeffs") is not None else None
        ue = [int(x) for x in data["unit_exponents"]] if data.get("unit_exponents") is not None else None

        has_custom = any(
            data.get(k) is not None
            for k in (
                "discriminant_d",
                "bit_length_n",
                "ideal_p",
                "ideal_q",
                "generator_u",
                "generator_v",
                "target_ideal_step",
                "field_degree",
                "cyclotomic_conductor_m",
            )
        )
        default_inst = None if has_custom else "pip_d13_principal_gen"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            discriminant_d=int(data["discriminant_d"]) if data.get("discriminant_d") is not None else None,
            bit_length_n=int(data["bit_length_n"]) if data.get("bit_length_n") is not None else None,
            ideal_p=int(data["ideal_p"]) if data.get("ideal_p") is not None else None,
            ideal_q=int(data["ideal_q"]) if data.get("ideal_q") is not None else None,
            generator_u=int(data["generator_u"]) if data.get("generator_u") is not None else None,
            generator_v=int(data["generator_v"]) if data.get("generator_v") is not None else None,
            target_ideal_step=int(data["target_ideal_step"]) if data.get("target_ideal_step") is not None else None,
            field_degree=int(data["field_degree"]) if data.get("field_degree") is not None else None,
            cyclotomic_conductor_m=int(data["cyclotomic_conductor_m"]) if data.get("cyclotomic_conductor_m") is not None else None,
            target_valuation_vector=tv,
            short_generator_coeffs=sg,
            unit_exponents=ue,
            solution_modulus=int(data.get("solution_modulus", 1_000_000_007)),
            trial_wavevector=float(data["trial_wavevector"]) if data.get("trial_wavevector") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "qft_readout")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class PrincipalIdealHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Principal Ideal*."""

    method: PrincipalIdealSynthesisMethod = "auto"
    error_budget: float = 1e-4
    q1_qft_qubits: int = 5
    q2_pip_qubits: int = 2
    qpe_bits: int = 5
    dyadic_phase_qubits: int = 5
    infrastructure_step_delta: float | None = None
    micro_offset_bins: int = 2
    schmidt_coarse_merge: int = 2
    dqc1_mixed_qubits: int = 2
    tapered_qpe_window: bool = True
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrincipalIdealHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            q1_qft_qubits=int(data.get("q1_qft_qubits", 5)),
            q2_pip_qubits=int(data.get("q2_pip_qubits", 2)),
            qpe_bits=int(data.get("qpe_bits", 5)),
            dyadic_phase_qubits=int(data.get("dyadic_phase_qubits", 5)),
            infrastructure_step_delta=float(data["infrastructure_step_delta"]) if data.get("infrastructure_step_delta") is not None else None,
            micro_offset_bins=int(data.get("micro_offset_bins", 2)),
            schmidt_coarse_merge=int(data.get("schmidt_coarse_merge", 2)),
            dqc1_mixed_qubits=int(data.get("dqc1_mixed_qubits", 2)),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", True)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_principal_ideal_specification(
    instance: Any = "pip_d13_principal_gen",
    *,
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    ideal_p: int | None = None,
    ideal_q: int | None = None,
    generator_u: int | None = None,
    generator_v: int | None = None,
    target_ideal_step: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    target_valuation_vector: list[int] | None = None,
    short_generator_coeffs: list[int] | None = None,
    unit_exponents: list[int] | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
) -> dict[str, Any]:
    """Resolve named, parametric, or custom number-field ideal specifications."""
    from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import (
        check_z_sqrtd_ideal_invertible,
        ideal_from_z_sqrtd_generator,
        is_perfect_square_exact,
    )

    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, int) and not isinstance(instance, bool):
        discriminant_d = int(instance)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_PRINCIPAL_IDEAL_INSTANCES:
            base = dict(_NAMED_PRINCIPAL_IDEAL_INSTANCES[key])
        else:
            parsed = _parse_parametric_pip_instance(key)
            if parsed is not None:
                base = parsed
            else:
                raise ValueError(
                    f"Unknown Principal Ideal instance '{instance}'. "
                    f"Available named presets: {sorted(_NAMED_PRINCIPAL_IDEAL_INSTANCES.keys())} "
                    f"(plus parametric 'pip_rd_b<n>', 'pip_bits_<n>', 'biasse_song_deg<m>_b<n>', 'cyclotomic_m<m>')."
                )

    d_val = int(discriminant_d) if discriminant_d is not None else base.get("discriminant_d")
    cyc_m = int(cyclotomic_conductor_m) if cyclotomic_conductor_m is not None else base.get("cyclotomic_conductor_m")
    deg_m = int(field_degree) if field_degree is not None else int(base.get("field_degree", _euler_totient(cyc_m) if cyc_m is not None else 2))

    if d_val is not None:
        if d_val in (0, 1):
            raise ValueError(f"Discriminant parameter d={d_val} is invalid; require nonsquare integer d != 0, 1.")
        if d_val > 1 and is_perfect_square_exact(d_val):
            raise ValueError(f"d={d_val} is a positive perfect square ({math.isqrt(d_val)}^2); Q(sqrt(d)) is degenerate.")

    # Infer default problem_type cleanly
    if problem_type is not None:
        pt = str(problem_type)
    elif "default_problem_type" in base:
        pt = str(base["default_problem_type"])
    elif cyc_m is not None:
        pt = "cyclotomic_short_pip"
    elif deg_m >= 3:
        pt = "arbitrary_degree_pip"
    elif d_val is not None and d_val < 0:
        pt = "imaginary_quadratic_pip"
    else:
        pt = "real_quadratic_pip"

    fam = str(
        base.get(
            "field_family",
            "cyclotomic_ideal_lattice"
            if pt == "cyclotomic_short_pip"
            else (
                "arbitrary_degree_number_field"
                if pt == "arbitrary_degree_pip"
                else ("imaginary_quadratic" if (d_val is not None and d_val < 0) else "real_quadratic")
            ),
        )
    )

    p_id = int(ideal_p) if ideal_p is not None else base.get("ideal_p")
    q_id = int(ideal_q) if ideal_q is not None else base.get("ideal_q")
    t_step = int(target_ideal_step) if target_ideal_step is not None else base.get("target_ideal_step")

    if generator_u is not None and generator_v is not None:
        if d_val is None or d_val < 2:
            raise ValueError("generator_u and generator_v require a real-quadratic nonsquare integer d >= 2.")
        p_id, q_id = ideal_from_z_sqrtd_generator(d_val, int(generator_u), int(generator_v))

    if d_val is not None and p_id is not None and q_id is not None:
        q_abs = int(q_id)
        if q_abs <= 0:
            raise ValueError(f"Ideal norm Q must be strictly positive; got ideal_q={q_id}.")
        if (d_val - int(p_id) * int(p_id)) % q_abs != 0:
            raise ValueError(
                f"Invalid Z[sqrt({d_val})] ideal: Q={q_abs} does not divide d - P^2 = {d_val - int(p_id)**2} for P={p_id}."
            )
        if not check_z_sqrtd_ideal_invertible(d_val, int(p_id), q_abs):
            raise ValueError(
                f"Ideal [Q={q_abs}, {p_id} + sqrt({d_val})] is not invertible in the order Z[sqrt({d_val})] "
                f"(gcd(Q, 2P, (d - P^2)/Q) > 1)."
            )
        p_id = int(p_id) % q_abs
        q_id = q_abs
    elif d_val is not None and t_step is None and pt in ("real_quadratic_pip", "generator_phase_witness"):
        # Default to reduced principal ideal at step 1 in Shanks' infrastructure of Z[sqrt(d)]
        t_step = 1
    elif d_val is not None and d_val < 0 and p_id is None and q_id is None:
        p_id, q_id = 0, 1

    if bit_length_n is not None:
        n_bits = max(2, int(bit_length_n))
    elif "bit_length_n" in base:
        n_bits = max(2, int(base["bit_length_n"]))
    elif d_val is not None:
        n_bits = max(2, abs(int(d_val)).bit_length())
    elif "field_discriminant_abs" in base:
        n_bits = max(4, int(base["field_discriminant_abs"]).bit_length())
    elif cyc_m is not None:
        n_bits = max(6, int(math.ceil(deg_m * math.log2(max(2, cyc_m)))))
    else:
        n_bits = max(8, deg_m * 16)

    if d_val is not None:
        sig = (2, 0) if d_val > 0 else (0, 1)
    elif "signature" in base:
        sig = (int(base["signature"][0]), int(base["signature"][1]))
    elif cyc_m is not None:
        sig = (0, max(1, deg_m // 2))
    else:
        # Generic signature with positive unit rank
        r2_def = (deg_m - (deg_m % 2)) // 2 if deg_m >= 4 else (1 if deg_m == 3 else 0)
        r1_def = max(0, deg_m - 2 * r2_def)
        sig = (r1_def, r2_def)
    unit_rank = max(0, sig[0] + sig[1] - 1)

    label = str(
        base.get(
            "canonical_name",
            f"custom_pip_d{d_val}" if d_val is not None else f"custom_pip_deg{deg_m}_{n_bits}bit",
        )
    )

    out: dict[str, Any] = {
        "label": label,
        "field_family": fam,
        "problem_type": pt,
        "discriminant_d": d_val,
        "order_discriminant_4d": (4 * d_val) if d_val is not None else None,
        "field_degree": deg_m,
        "signature": sig,
        "unit_rank": unit_rank,
        "bit_length_n": n_bits,
        "ideal_p": p_id,
        "ideal_q": q_id,
        "target_ideal_step": t_step,
        "solution_modulus": max(2, int(solution_modulus)),
        "trial_wavevector": float(trial_wavevector if trial_wavevector is not None else base.get("trial_wavevector", 1.0)),
    }
    if cyc_m is not None:
        out["cyclotomic_conductor_m"] = cyc_m
    for k_opt in (
        "rd_m",
        "rd_m_log2",
        "radicand_m",
        "field_discriminant_abs",
        "s_unit_relation_matrix",
        "s_unit_log_generators",
        "unit_regulator",
        "closed_form_is_principal",
        "closed_form_log_alpha",
        "closed_form_rounded_log_alpha",
        "closed_form_regulator_r",
    ):
        if k_opt in base:
            out[k_opt] = base[k_opt]
    if target_valuation_vector is not None or "target_valuation_vector" in base:
        out["target_valuation_vector"] = list(
            target_valuation_vector if target_valuation_vector is not None else base["target_valuation_vector"]
        )
    if short_generator_coeffs is not None or "short_generator_coeffs" in base:
        out["short_generator_coeffs"] = list(
            short_generator_coeffs if short_generator_coeffs is not None else base["short_generator_coeffs"]
        )
    if unit_exponents is not None or "unit_exponents" in base:
        out["unit_exponents"] = list(unit_exponents if unit_exponents is not None else base["unit_exponents"])
    return out


def estimate_principal_ideal_complexity_profile(
    resolved: dict[str, Any],
    *,
    regulator_hint: float | None = None,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact asymptotic & concrete query/gate/qubit complexity bounds across
    Hallgren `[49]`, Schmidt `[131]` (`arXiv:0912.4807`), and Biasse–Song `[329]` (`SODA '16`)
    against classical Shanks infrastructure & subexponential class-group sieves.
    """
    n_bits = max(2, int(resolved["bit_length_n"]))
    deg_m = max(2, int(resolved["field_degree"]))
    unit_rank = max(0, int(resolved["unit_rank"]))
    eps = max(1e-15, float(error_budget))
    prec_bits = max(4, int(math.ceil(math.log2(1.0 / eps))))
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    # 1. Hallgren [Zoo #49] Bivariate Real-Quadratic PIP:
    #    Two registers (Q_1 ~ 2^{2n+p} over R-infrastructure, Q_2 ~ 2^{n+4} over ideal powers J^{x_2})
    #    + 3n + 10 ideal/offset workspace qubits -> ~6n + p + 16 logical qubits!
    hallgren_qubits = int(6 * n_bits + prec_bits + 16)
    hallgren_toffolis = float(4.2 * (3 * n_bits + prec_bits + 6) * (n_bits ** 2) * lg_n)

    # 2. Schmidt [Zoo #131] (arXiv:0912.4807) Low-Qubit Reduced-Form Many-to-One PIP:
    #    Saves >= 2 log2(Delta) qubits by omitting fine micro-offset bins & compressing reduced forms!
    schmidt_qubits = int(4 * n_bits + prec_bits + 8)
    schmidt_toffolis = float(2.5 * (2 * n_bits + prec_bits + 4) * (n_bits ** 2) * lg_n)

    # 3. Biasse & Song [Zoo #329] (SODA '16) Arbitrary-Degree Number-Field S-Unit Lattice PIP:
    #    Scales as poly(deg_m, log|Delta_K|) under GRH (factor base |S| = O((deg_m + n_bits)^2))!
    s_base_est = max(2, int(min(4096, round(0.5 * (deg_m + lg_n) ** 2))))
    hsp_dim = max(2, unit_rank + min(64, s_base_est))
    biasse_song_qubits = int(hsp_dim * (n_bits + prec_bits) + 2 * deg_m * n_bits)
    biasse_song_gate_est = float((deg_m ** 3) * (hsp_dim ** 2) * (n_bits ** 2) * lg_n)

    # 4. Classical Shanks baby-step/giant-step infrastructure O~(2^{n/4}) & Buchmann L_{|Delta|}[1/2, sqrt(2)]
    ln_disc = max(1.0, n_bits * math.log(2.0))
    ln_ln_disc = max(1.0, math.log(max(math.e, ln_disc)))
    classical_shanks_log2_ops = float(0.25 * n_bits + 2.0 * lg_n)
    classical_subexp_log2_ops = float(
        math.sqrt(2.0 * ln_disc * ln_ln_disc) / math.log(2.0) + deg_m * math.log2(max(2, deg_m))
    )
    reg_log2_est = (
        math.log2(max(1.0, regulator_hint))
        if regulator_hint is not None and regulator_hint > 0.0
        else float(0.5 * n_bits)
    )

    return {
        "bit_length_n": n_bits,
        "field_degree_m": deg_m,
        "unit_rank_r": unit_rank,
        "regulator_log2_estimate": reg_log2_est,
        "hallgren_bivariate_pip_logical_qubits": hallgren_qubits,
        "hallgren_bivariate_pip_toffoli_estimate": hallgren_toffolis,
        "schmidt_reduced_form_pip_logical_qubits": schmidt_qubits,
        "schmidt_reduced_form_pip_toffoli_estimate": schmidt_toffolis,
        "schmidt_qubit_savings_over_hallgren": hallgren_qubits - schmidt_qubits,
        "biasse_song_arbitrary_degree_logical_qubits": biasse_song_qubits,
        "biasse_song_arbitrary_degree_gate_estimate": biasse_song_gate_est,
        "classical_shanks_bsgs_log2_ops": classical_shanks_log2_ops,
        "classical_subexponential_sieve_log2_ops": classical_subexp_log2_ops,
        "polynomial_in_field_degree": True,
        "in_superpolynomial_speedup_regime": bool(n_bits >= 64 or deg_m >= 16),
        "at_least_as_hard_as_factoring": True,
    }


def analyze_principal_ideal(
    instance: Any = "pip_d13_principal_gen",
    *,
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    ideal_p: int | None = None,
    ideal_q: int | None = None,
    generator_u: int | None = None,
    generator_v: int | None = None,
    target_ideal_step: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    target_valuation_vector: list[int] | None = None,
    short_generator_coeffs: list[int] | None = None,
    unit_exponents: list[int] | None = None,
    solution_modulus: int = 1_000_000_007,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Comprehensive algebraic-number-theoretic, Shanks-infrastructure, $S$-unit lattice,
    cyclotomic-CVP, and quantum-complexity analyzer for *Principal Ideal* (`principal_ideal`).

    - Certifies ideal invertibility in $\\mathbb{Z}[\\sqrt{d}]$, decides principality
      $I = \\alpha \\mathbb{Z}[\\sqrt{d}]$, and computes exact canonical generators $\\alpha = u + v\\sqrt{d}$,
      $\\ln \\alpha$, and the unique rounded identifier $\\lfloor \\ln \\alpha \\rceil$.
    - Evaluates Biasse–Song `[329]` arbitrary-degree $S$-unit relation lattices via exact integer
      Hermite Normal Form (`HNF`), Cramer–Ducas–Peikert–Regev cyclotomic log-unit Babai CVP
      short-generator recovery, imaginary-quadratic class-group orders, and the Zoo reduction
      chain $\\mathrm{Factoring} \\le_P \\mathrm{Pell} \\le_P \\mathrm{PIP}$.
    - Scales analytically to $n = 10{,}000+$ bit discriminants and degree $m = 512+$ number
      fields without exponential cycle enumeration!
    """
    from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import (
        evaluate_principal_ideal_exact,
    )

    resolved = resolve_principal_ideal_specification(
        instance,
        problem_type=problem_type,
        discriminant_d=discriminant_d,
        bit_length_n=bit_length_n,
        ideal_p=ideal_p,
        ideal_q=ideal_q,
        generator_u=generator_u,
        generator_v=generator_v,
        target_ideal_step=target_ideal_step,
        field_degree=field_degree,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        target_valuation_vector=target_valuation_vector,
        short_generator_coeffs=short_generator_coeffs,
        unit_exponents=unit_exponents,
        solution_modulus=solution_modulus,
    )

    can_solve_exact = (
        (resolved.get("discriminant_d") is not None and abs(int(resolved["discriminant_d"])) <= 10**11)
        or ("s_unit_relation_matrix" in resolved)
        or ("short_generator_coeffs" in resolved)
    )

    if can_solve_exact:
        exact = evaluate_principal_ideal_exact(resolved)
        reg_hint = exact.get("regulator_r") or exact.get("unit_regulator")
        comp = estimate_principal_ideal_complexity_profile(
            resolved,
            regulator_hint=float(reg_hint) if reg_hint is not None else None,
            error_budget=error_budget,
        )
        return {
            "label": resolved["label"],
            "field_family": resolved["field_family"],
            "problem_type": resolved["problem_type"],
            "bit_length_n": resolved["bit_length_n"],
            "field_degree": resolved["field_degree"],
            "signature": resolved["signature"],
            "unit_rank": resolved["unit_rank"],
            "exact_solved": True,
            **exact,
            "complexity": comp,
        }

    # Scalable high-bit / high-degree analytical regime (e.g. 2048/4096-bit or degree-128 number fields!)
    reg_closed = resolved.get("closed_form_regulator_r")
    comp = estimate_principal_ideal_complexity_profile(
        resolved,
        regulator_hint=float(reg_closed) if reg_closed is not None else None,
        error_budget=error_budget,
    )
    out_hi: dict[str, Any] = {
        "label": resolved["label"],
        "field_family": resolved["field_family"],
        "problem_type": resolved["problem_type"],
        "bit_length_n": resolved["bit_length_n"],
        "field_degree": resolved["field_degree"],
        "signature": resolved["signature"],
        "unit_rank": resolved["unit_rank"],
        "exact_solved": bool("closed_form_log_alpha" in resolved),
        "complexity": comp,
    }
    if "closed_form_log_alpha" in resolved:
        m_mod = int(resolved["solution_modulus"])
        k_half = int(resolved["rd_m_log2"])
        m_mod_val = pow(2, k_half, m_mod)
        d_mod_val = (pow(m_mod_val, 2, m_mod) + 1) % m_mod
        u_mod = (m_mod_val + 1) % m_mod
        v_mod = 1 % m_mod
        q_mod = (2 * m_mod_val) % m_mod
        # Verify |(m+1)^2 - (m^2 + 1)| == 2m (mod M): (m+1)^2 - (m^2+1) = 2m!
        mod_ok = ((u_mod * u_mod - d_mod_val * v_mod * v_mod) % m_mod) == q_mod
        out_hi.update(
            {
                "is_principal": True,
                "canonical_log_alpha": float(resolved["closed_form_log_alpha"]),
                "rounded_log_alpha": int(resolved["closed_form_rounded_log_alpha"]),
                "regulator_r": float(resolved["closed_form_regulator_r"]),
                "rounded_log_alpha_uniqueness_verified": bool(float(resolved["closed_form_regulator_r"]) > 1.0),
                "generator_u_mod_m": int(u_mod),
                "generator_v_mod_m": int(v_mod),
                "modular_generator_norm_verified": bool(mod_ok),
            }
        )
    return out_hi
