"""Typed problem parameters, hyperparameters, finite-field / extension-field / finite-ring
specifications, complexity profiles, and number-theoretic analyzer for *Gauss Sums* (`gauss_sums`).

Synthesizes all algebraic, number-theoretic, coding/statistical-mechanics, and sub-square-root
modular-factorial paradigms in the Quantum Algorithm Zoo entry *Gauss Sums* and its foundational
references:
1. **Finite-Field Gauss Sums $G(\\chi^+, \\chi^\\times)$ over Prime & Extension Fields $\\mathbb{F}_q$ ($q = p^r$)**
   evaluating $G(\\chi^+_a, \\chi^\\times_k) = \\sum_{x \\neq 0 \\in \\mathbb{F}_q} \\chi^+_a(x)\\, \\chi^\\times_k(x)$ to
   polynomial precision in $\\mathrm{poly}(\\log q, 1/\\epsilon)$ quantum time via the interaction of
   the additive Quantum Fourier Transform $\\mathrm{QFT}_{\\mathbb{F}_q^+}$ (including non-cyclic
   $\\mathbb{F}_{p^r}^+ \\cong (\\mathbb{Z}/p\\mathbb{Z})^r$) and multiplicative characters
   [van Dam & Seroussi (`arXiv:quant-ph/0207131`, 2002) [Zoo #90]; van Dam, Hallgren & Ip (2006) [Zoo #89]].
2. **Gauss Sums over Units of Finite Rings $R^\\times = (\\mathbb{Z}/N\\mathbb{Z})^\\times$**
   evaluating $G_N(\\chi^+_a, \\chi^\\times) = \\sum_{x \\in (\\mathbb{Z}/N\\mathbb{Z})^\\times} e^{2\\pi i a x / N} \\chi^\\times(x)$
   across primitive, imprimitive, non-cyclic unit groups, twisted Chinese Remainder factorizations,
   and Ramanujan sums $c_N(a)$ [van Dam & Seroussi (2002) [Zoo #90], Sec. 5].
3. **Reduction from Discrete Logarithm to Gauss Sum Estimation ($\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$)**
   recovering $s = \\log_g(b) \\pmod{q - 1}$ from the multiplicative phase shift
   $G(\\chi^+_b, \\chi^\\times_k) = \\overline{\\chi^\\times_k(b)}\\, G(\\chi^+_1, \\chi^\\times_k)$
   [van Dam & Seroussi (2002) [Zoo #90], Theorem 2].
4. **Potts Partition Functions & Irreducible Cyclic Code Weight Spectra via Gauss Sums**
   evaluating exact McEliece codeword Hamming weights and $q$-state Potts partition functions on
   Irreducible Cyclic Cocycle Code ($\\mathrm{ICCC}_\\varepsilon$) graphs [Geraci & Lidar,
   *Comm. Math. Phys.* 279, 735 (2008) [Zoo #47]; Geraci & Van Bussel (2007) [Zoo #46]].
5. **Modular Factorials $n! \\bmod p$ and $n! \\bmod p^2$ via Cyclotomic Gauss/Jacobi Phase Estimation**
   breaking the $\\mathcal{O}(\\sqrt{p})$ barrier to $\\widetilde{\\mathcal{O}}(d^c + \\sqrt{p/d})$ when
   $d \\mid (p - 1)$ via exact cyclotomic Jacobi-sum reconstruction $J(\\chi_{-a}, \\chi_{-1}) \\equiv -\\binom{(a+1)m}{m} \\pmod{\\mathfrak{P}}$,
   alongside matching-form classical exponent comparisons [Tal (`arXiv:2607.29453`, 2026) [Zoo #620];
   Tal (*ECCC* TR26-211, 2026) [Zoo #621]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import sympy as sp

ALGO_SLUG = "gauss_sums"

GaussSumsProblemType = Literal[
    "prime_field_gauss_sum",
    "extension_field_gauss_sum",
    "finite_ring_unit_gauss_sum",
    "discrete_log_via_gauss_sum",
    "potts_cyclic_gauss_partition",
    "modular_factorial_jacobi_sum",
    "gauss_phase_witness",
]

GaussSumsSynthesisMethod = Literal[
    "auto",
    "vandam_seroussi_qpe",
    "vandam_seroussi_hadamard_test",
    "binary_extension_trace_fourier",
    "finite_ring_unit_character_qpe",
    "dlp_via_gauss_phase_shift",
    "potts_iccc_gauss_interferometer",
    "tal_jacobi_factorial_qpe",
    "kitaev_clean_ancilla_gauss_qpe",
    "compiled_dyadic_gauss_circuit",
    "dqc1_gauss_trace_witness",
    "semiclassical_gauss_interferometer",
]


# Canonical irreducible polynomials (ascending coefficients c_0 + c_1 x + ... + c_r x^r over F_p)
_DEFAULT_IRREDUCIBLE_POLYS: dict[tuple[int, int], list[int]] = {
    (2, 2): [1, 1, 1],              # x^2 + x + 1 over F_2 (primitive alpha = x)
    (2, 3): [1, 1, 0, 1],           # x^3 + x + 1 over F_2 (primitive alpha = x)
    (2, 4): [1, 1, 0, 0, 1],        # x^4 + x + 1 over F_2 (primitive alpha = x)
    (2, 5): [1, 0, 1, 0, 0, 1],     # x^5 + x^2 + 1 over F_2 (primitive alpha = x)
    (2, 6): [1, 1, 0, 0, 0, 0, 1],  # x^6 + x + 1 over F_2 (primitive alpha = x)
    (3, 2): [2, 1, 1],              # x^2 + x + 2 over F_3 (Conway primitive polynomial; alpha = x has order 8!)
    (3, 3): [1, 2, 0, 1],           # x^3 + 2x + 1 over F_3 (primitive alpha = x, order 26)
    (5, 2): [2, 4, 1],              # x^2 + 4x + 2 over F_5 (Conway primitive polynomial; alpha = x has order 24)
}


_NAMED_GAUSS_SUM_INSTANCES: dict[str, dict[str, Any]] = {
    "f5_quartic_primitive": {
        "canonical_name": "prime_field_f5_quartic_k1",
        "domain_family": "prime_field",
        "default_problem_type": "prime_field_gauss_sum",
        "field_p": 5,
        "extension_r": 1,
        "primitive_root": 2,
        "multiplicative_index_k": 1,
        "additive_shift_a": 1,
    },
    "f5_quadratic_legendre": {
        "canonical_name": "prime_field_f5_quadratic_legendre",
        "domain_family": "prime_field",
        "default_problem_type": "prime_field_gauss_sum",
        "field_p": 5,
        "extension_r": 1,
        "primitive_root": 2,
        "multiplicative_index_k": 2,  # Order 2 -> exact +sqrt(5) since 5 == 1 (mod 4)
        "additive_shift_a": 1,
    },
    "f7_quadratic_imaginary": {
        "canonical_name": "prime_field_f7_quadratic_imaginary",
        "domain_family": "prime_field",
        "default_problem_type": "prime_field_gauss_sum",
        "field_p": 7,
        "extension_r": 1,
        "primitive_root": 3,
        "multiplicative_index_k": 3,  # Order 2 -> exact +i*sqrt(7) since 7 == 3 (mod 4)
        "additive_shift_a": 1,
    },
    "f7_cubic_character": {
        "canonical_name": "prime_field_f7_cubic_k2",
        "domain_family": "prime_field",
        "default_problem_type": "prime_field_gauss_sum",
        "field_p": 7,
        "extension_r": 1,
        "primitive_root": 3,
        "multiplicative_index_k": 2,  # Order 3 over F_7^*
        "additive_shift_a": 1,
    },
    "f13_sextic_character": {
        "canonical_name": "prime_field_f13_sextic_k2",
        "domain_family": "prime_field",
        "default_problem_type": "prime_field_gauss_sum",
        "field_p": 13,
        "extension_r": 1,
        "primitive_root": 2,
        "multiplicative_index_k": 2,  # Order 6 over F_13^*
        "additive_shift_a": 1,
    },
    "gf4_extension_cubic": {
        "canonical_name": "binary_extension_gf4_cubic_k1",
        "domain_family": "extension_field",
        "default_problem_type": "extension_field_gauss_sum",
        "field_p": 2,
        "extension_r": 2,
        "irreducible_poly": [1, 1, 1],
        "multiplicative_index_k": 1,  # Order 3 over GF(4)^*, |G| = 2
        "additive_shift_a": 1,
    },
    "gf8_extension_septic": {
        "canonical_name": "binary_extension_gf8_septic_k1",
        "domain_family": "extension_field",
        "default_problem_type": "extension_field_gauss_sum",
        "field_p": 2,
        "extension_r": 3,
        "irreducible_poly": [1, 1, 0, 1],
        "multiplicative_index_k": 1,  # Order 7 over GF(8)^*, |G| = 2*sqrt(2)
        "additive_shift_a": 1,
    },
    "gf9_davenport_hasse_lifted": {
        "canonical_name": "ternary_extension_gf9_davenport_hasse_k4",
        "domain_family": "extension_field",
        "default_problem_type": "extension_field_gauss_sum",
        "field_p": 3,
        "extension_r": 2,
        "irreducible_poly": [2, 1, 1],
        "multiplicative_index_k": 4,  # Lifted quadratic character chi_leg o Norm: Davenport-Hasse -> -(i*sqrt(3))^2 = +3!
        "additive_shift_a": 1,
    },
    "ring_z8_primitive_even": {
        "canonical_name": "finite_ring_z8_noncyclic_units_primitive",
        "domain_family": "finite_ring",
        "default_problem_type": "finite_ring_unit_gauss_sum",
        "ring_modulus_n": 8,
        # (Z/8Z)^* = <-1> x <5> ~= Z_2 x Z_2; [0, 1] gives chi_8^+(1)=chi_8^+(7)=+1, chi_8^+(3)=chi_8^+(5)=-1 -> G_8 = +2*sqrt(2)!
        "unit_character_exponents": [0, 1],
        "additive_shift_a": 1,
    },
    "ring_z9_primitive_sextic": {
        "canonical_name": "finite_ring_z9_prime_square_primitive",
        "domain_family": "finite_ring",
        "default_problem_type": "finite_ring_unit_gauss_sum",
        "ring_modulus_n": 9,
        "multiplicative_index_k": 1,  # Primitive mod 9 (conductor 9) -> |G_9| = 3
        "additive_shift_a": 1,
    },
    "ring_z9_imprimitive_zero": {
        "canonical_name": "finite_ring_z9_imprimitive_conductor3_zero",
        "domain_family": "finite_ring",
        "default_problem_type": "finite_ring_unit_gauss_sum",
        "ring_modulus_n": 9,
        "multiplicative_index_k": 3,  # Order 2 mod 9 (conductor f=3, gcd(3, 9/3)=3 > 1) -> exact G_9 == 0!
        "additive_shift_a": 1,
    },
    "ring_z12_crt_primitive": {
        "canonical_name": "finite_ring_z12_crt_twisted_primitive",
        "domain_family": "finite_ring",
        "default_problem_type": "finite_ring_unit_gauss_sum",
        "ring_modulus_n": 12,
        "unit_character_exponents": [1, 1],  # chi_4 * chi_3 on (Z/12Z)^* = {1, 5, 7, 11} -> |G_12| = 2*sqrt(3)!
        "additive_shift_a": 1,
    },
    "ring_z15_ramanujan_sum": {
        "canonical_name": "finite_ring_z15_ramanujan_trivial_char",
        "domain_family": "finite_ring",
        "default_problem_type": "finite_ring_unit_gauss_sum",
        "ring_modulus_n": 15,
        "multiplicative_index_k": 0,  # Trivial multiplicative character -> Ramanujan sum c_15(a)
        "additive_shift_a": 3,        # c_15(3) = mu(5) * phi(15)/phi(5) = -1 * 8/4 = -2!
    },
    "dlp_via_gauss_f11": {
        "canonical_name": "dlp_reduction_via_gauss_sum_f11_g2_b7",
        "domain_family": "prime_field",
        "default_problem_type": "discrete_log_via_gauss_sum",
        "field_p": 11,
        "extension_r": 1,
        "primitive_root": 2,
        "multiplicative_index_k": 1,
        "additive_shift_a": 7,
        "dlp_target_b": 7,  # 2^7 = 128 == 7 (mod 11) -> discrete log s = 7!
    },
    "potts_iccc_gf9_index2": {
        "canonical_name": "geraci_lidar_potts_iccc_gf9_index2",
        "domain_family": "extension_field",
        "default_problem_type": "potts_cyclic_gauss_partition",
        "field_p": 3,
        "extension_r": 2,
        "irreducible_poly": [2, 1, 1],
        "multiplicative_index_k": 4,  # index N = 2 divides 3^2 - 1 = 8 -> char of order 2 has index (8/2)*1 = 4
        "additive_shift_a": 1,
        "cyclic_index_n": 2,
        "potts_inverse_temp": 0.6,
    },
    "tal_factorial_p13_d3": {
        "canonical_name": "tal_modular_factorial_p13_d3_n10",
        "domain_family": "prime_field",
        "default_problem_type": "modular_factorial_jacobi_sum",
        "field_p": 13,
        "extension_r": 1,
        "primitive_root": 2,
        "multiplicative_index_k": 4,  # Order d=3 character index (13-1)/3 = 4
        "additive_shift_a": 1,
        "factorial_n": 10,
        "factorial_divisor_d": 3,
    },
    "degenerate_trivial_additive_f7": {
        "canonical_name": "degenerate_zero_additive_shift_f7",
        "domain_family": "prime_field",
        "default_problem_type": "prime_field_gauss_sum",
        "field_p": 7,
        "extension_r": 1,
        "primitive_root": 3,
        "multiplicative_index_k": 1,
        "additive_shift_a": 0,  # Trivial additive character + nontrivial multiplicative -> exact G == 0!
    },
}


def _parse_parametric_gauss_instance(name: str) -> dict[str, Any] | None:
    """Resolve cryptographic / high-degree parametric benchmarks (`fp_gauss_2048bit`,
    `gf2_ext_256`, `ring_zn_2048bit`, `tal_factorial_512bit`) analytically in O(1) memory!
    """
    s = name.strip().lower()

    m_fp = re.fullmatch(r"fp_gauss_(\d+)bit", s)
    if m_fp:
        n_bits = max(4, int(m_fp.group(1)))
        return {
            "canonical_name": f"parametric_prime_field_gauss_{n_bits}bit",
            "domain_family": "prime_field",
            "default_problem_type": "prime_field_gauss_sum",
            "bit_length_n": n_bits,
            "extension_r": 1,
            "parametric_only": n_bits > 16,
            "field_p": (1 << n_bits) - 1 if n_bits <= 16 else None,
            "multiplicative_index_k": 1,
            "additive_shift_a": 1,
        }

    m_gf2 = re.fullmatch(r"gf2_ext_(\d+)", s)
    if m_gf2:
        r_deg = max(2, int(m_gf2.group(1)))
        out: dict[str, Any] = {
            "canonical_name": f"parametric_binary_extension_gf2_{r_deg}",
            "domain_family": "extension_field",
            "default_problem_type": "extension_field_gauss_sum",
            "field_p": 2,
            "extension_r": r_deg,
            "bit_length_n": r_deg,
            "parametric_only": r_deg > 6,
            "multiplicative_index_k": 1,
            "additive_shift_a": 1,
        }
        if (2, r_deg) in _DEFAULT_IRREDUCIBLE_POLYS:
            out["irreducible_poly"] = list(_DEFAULT_IRREDUCIBLE_POLYS[(2, r_deg)])
        return out

    m_zn = re.fullmatch(r"ring_zn_(\d+)bit", s)
    if m_zn:
        n_bits = max(4, int(m_zn.group(1)))
        return {
            "canonical_name": f"parametric_finite_ring_units_{n_bits}bit",
            "domain_family": "finite_ring",
            "default_problem_type": "finite_ring_unit_gauss_sum",
            "bit_length_n": n_bits,
            "extension_r": 1,
            "parametric_only": n_bits > 14,
            "ring_modulus_n": (1 << n_bits) - 1 if n_bits <= 14 else None,
            "multiplicative_index_k": 1,
            "additive_shift_a": 1,
        }

    m_tal = re.fullmatch(r"tal_factorial_(\d+)bit", s)
    if m_tal:
        n_bits = max(8, int(m_tal.group(1)))
        # Tal [620]: optimal balancing divisor q | (p - 1) of size q ~ p^{1/(2c+1)} (with c >= 1, e.g. c=2 -> p^{1/5})
        div_bits = max(2, n_bits // 5)
        return {
            "canonical_name": f"parametric_tal_modular_factorial_{n_bits}bit",
            "domain_family": "prime_field",
            "default_problem_type": "modular_factorial_jacobi_sum",
            "bit_length_n": n_bits,
            "extension_r": 1,
            "factorial_divisor_bits": div_bits,
            "parametric_only": True,
            "multiplicative_index_k": 1,
            "additive_shift_a": 1,
        }

    return None


@dataclass(frozen=True)
class GaussSumsParams:
    """Problem specification for *Gauss Sums* (`gauss_sums`)."""

    instance: Any = "f5_quartic_primitive"
    problem_type: GaussSumsProblemType | None = None
    field_p: int | None = None
    extension_r: int | None = None
    irreducible_poly: list[int] | None = None
    ring_modulus_n: int | None = None
    bit_length_n: int | None = None
    primitive_root: int | None = None
    multiplicative_index_k: int | None = None
    unit_character_exponents: list[int] | None = None
    additive_shift_a: int | None = None
    dlp_target_b: int | None = None
    cyclic_index_n: int | None = None
    potts_inverse_temp: float | None = None
    factorial_n: int | None = None
    factorial_divisor_d: int | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GaussSumsParams":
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

        irred = [int(c) for c in data["irreducible_poly"]] if data.get("irreducible_poly") is not None else None
        uch = [int(c) for c in data["unit_character_exponents"]] if data.get("unit_character_exponents") is not None else None

        has_custom = any(
            data.get(k) is not None
            for k in ("field_p", "ring_modulus_n", "bit_length_n", "irreducible_poly")
        )
        default_inst = None if has_custom else "f5_quartic_primitive"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            field_p=int(data["field_p"]) if data.get("field_p") is not None else None,
            extension_r=int(data["extension_r"]) if data.get("extension_r") is not None else None,
            irreducible_poly=irred,
            ring_modulus_n=int(data["ring_modulus_n"]) if data.get("ring_modulus_n") is not None else None,
            bit_length_n=int(data["bit_length_n"]) if data.get("bit_length_n") is not None else None,
            primitive_root=int(data["primitive_root"]) if data.get("primitive_root") is not None else None,
            multiplicative_index_k=int(data["multiplicative_index_k"]) if data.get("multiplicative_index_k") is not None else None,
            unit_character_exponents=uch,
            additive_shift_a=int(data["additive_shift_a"]) if data.get("additive_shift_a") is not None else None,
            dlp_target_b=int(data["dlp_target_b"]) if data.get("dlp_target_b") is not None else None,
            cyclic_index_n=int(data["cyclic_index_n"]) if data.get("cyclic_index_n") is not None else None,
            potts_inverse_temp=float(data["potts_inverse_temp"]) if data.get("potts_inverse_temp") is not None else None,
            factorial_n=int(data["factorial_n"]) if data.get("factorial_n") is not None else None,
            factorial_divisor_d=int(data["factorial_divisor_d"]) if data.get("factorial_divisor_d") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class GaussSumsHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Gauss Sums*."""

    method: GaussSumsSynthesisMethod = "auto"
    error_budget: float = 1e-4
    num_phase_qubits: int = 4
    qft_precision_qubits: int = 3
    tapered_qpe_window: bool = True
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GaussSumsHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            num_phase_qubits=int(data.get("num_phase_qubits", 4)),
            qft_precision_qubits=int(data.get("qft_precision_qubits", 3)),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", True)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_gauss_sums_specification(
    instance: Any = "f5_quartic_primitive",
    *,
    problem_type: str | None = None,
    field_p: int | None = None,
    extension_r: int | None = None,
    irreducible_poly: Sequence[int] | None = None,
    ring_modulus_n: int | None = None,
    bit_length_n: int | None = None,
    primitive_root: int | None = None,
    multiplicative_index_k: int | None = None,
    unit_character_exponents: Sequence[int] | None = None,
    additive_shift_a: int | None = None,
    dlp_target_b: int | None = None,
    cyclic_index_n: int | None = None,
    potts_inverse_temp: float | None = None,
    factorial_n: int | None = None,
    factorial_divisor_d: int | None = None,
) -> dict[str, Any]:
    """Normalize named, parametric, or custom finite-field / extension-field / finite-ring
    Gauss sum specifications into a canonical descriptor.
    """
    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, (int, float)) and not isinstance(instance, bool):
        val = int(instance)
        if val >= 64:
            base = {
                "canonical_name": f"parametric_prime_field_gauss_{val}bit",
                "domain_family": "prime_field",
                "default_problem_type": "prime_field_gauss_sum",
                "bit_length_n": val,
                "extension_r": 1,
                "parametric_only": True,
            }
        else:
            base = {
                "canonical_name": f"custom_prime_field_f{max(2, val)}",
                "domain_family": "prime_field",
                "default_problem_type": "prime_field_gauss_sum",
                "field_p": max(2, val),
                "extension_r": 1,
            }
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_GAUSS_SUM_INSTANCES:
            base = dict(_NAMED_GAUSS_SUM_INSTANCES[key])
        else:
            parsed_p = _parse_parametric_gauss_instance(key)
            if parsed_p is not None:
                base = parsed_p
            else:
                raise ValueError(
                    f"Unknown Gauss Sums instance '{instance}'. "
                    f"Supported presets: {sorted(_NAMED_GAUSS_SUM_INSTANCES.keys())} "
                    f"(plus parametric 'fp_gauss_<bits>bit', 'gf2_ext_<r>', 'ring_zn_<bits>bit', 'tal_factorial_<bits>bit')."
                )

    mod_n = int(ring_modulus_n) if ring_modulus_n is not None else base.get("ring_modulus_n")
    p_val = int(field_p) if field_p is not None else base.get("field_p")
    r_val = int(extension_r) if extension_r is not None else int(base.get("extension_r", 1))
    if r_val < 1:
        raise ValueError(f"extension_r must be >= 1, got {r_val}.")

    if mod_n is not None and field_p is None:
        fam = "finite_ring"
        default_pt = "finite_ring_unit_gauss_sum"
        if mod_n < 2:
            raise ValueError(f"ring_modulus_n must be >= 2, got {mod_n}.")
    elif r_val > 1:
        fam = "extension_field"
        default_pt = "extension_field_gauss_sum"
    else:
        fam = str(base.get("domain_family", "prime_field"))
        default_pt = str(base.get("default_problem_type", "prime_field_gauss_sum"))

    pt = str(problem_type or base.get("default_problem_type", default_pt))
    if pt == "finite_ring_unit_gauss_sum" and mod_n is None and p_val is not None:
        mod_n = p_val
        fam = "finite_ring"

    parametric_only = bool(base.get("parametric_only", False))
    if bit_length_n is not None and int(bit_length_n) > 20 and p_val is None and mod_n is None:
        parametric_only = True

    if not parametric_only:
        if fam == "finite_ring":
            if mod_n is None:
                mod_n = 8
            card_size = int(mod_n)
            n_bits = max(1, int(math.ceil(math.log2(max(2, card_size)))))
        else:
            if p_val is None:
                p_val = 5
            if p_val < 2:
                raise ValueError(f"field_p must be a prime >= 2, got {p_val}.")
            card_size = int(p_val ** r_val)
            n_bits = max(1, int(math.ceil(math.log2(max(2, card_size)))))
            if card_size > (1 << 16):
                parametric_only = True
    else:
        card_size = None
        if bit_length_n is not None:
            n_bits = max(2, int(bit_length_n))
        elif p_val is not None:
            n_bits = max(2, int(math.ceil(r_val * math.log2(max(2, p_val)))))
        else:
            n_bits = max(4, int(base.get("bit_length_n", 256)))

    irred_poly: list[int] | None = None
    if fam == "extension_field" and not parametric_only:
        if irreducible_poly is not None:
            irred_poly = [int(c) % int(p_val) for c in irreducible_poly]
        elif base.get("irreducible_poly") is not None:
            irred_poly = [int(c) % int(p_val) for c in base["irreducible_poly"]]
        elif (int(p_val), r_val) in _DEFAULT_IRREDUCIBLE_POLYS:
            irred_poly = list(_DEFAULT_IRREDUCIBLE_POLYS[(int(p_val), r_val)])
        else:
            raise ValueError(
                f"Provide explicit irreducible_poly of degree {r_val} over F_{p_val} "
                f"(built-in defaults cover {sorted(_DEFAULT_IRREDUCIBLE_POLYS.keys())})."
            )

    k_idx = (
        int(multiplicative_index_k)
        if multiplicative_index_k is not None
        else int(base.get("multiplicative_index_k", 1))
    )
    a_shift = (
        int(additive_shift_a)
        if additive_shift_a is not None
        else int(base.get("additive_shift_a", 1))
    )
    uch_exp = (
        [int(c) for c in unit_character_exponents]
        if unit_character_exponents is not None
        else (list(base["unit_character_exponents"]) if base.get("unit_character_exponents") is not None else None)
    )
    prim_g = int(primitive_root) if primitive_root is not None else base.get("primitive_root")
    dlp_b = int(dlp_target_b) if dlp_target_b is not None else base.get("dlp_target_b")
    if pt == "discrete_log_via_gauss_sum" and dlp_b is None:
        dlp_b = a_shift if a_shift != 0 else 2
    if dlp_b is not None and additive_shift_a is None and "additive_shift_a" not in base:
        a_shift = dlp_b

    cyc_n = int(cyclic_index_n) if cyclic_index_n is not None else int(base.get("cyclic_index_n", 2))
    potts_b = float(potts_inverse_temp) if potts_inverse_temp is not None else float(base.get("potts_inverse_temp", 0.6))
    fac_n = int(factorial_n) if factorial_n is not None else base.get("factorial_n")
    fac_d = int(factorial_divisor_d) if factorial_divisor_d is not None else base.get("factorial_divisor_d")

    label = str(
        base.get(
            "canonical_name",
            f"custom_{fam}_n{mod_n if fam == 'finite_ring' else f'{p_val}^{r_val}'}_k{k_idx}_a{a_shift}",
        )
    )

    out: dict[str, Any] = {
        "label": label,
        "domain_family": fam,
        "problem_type": pt,
        "parametric_only": parametric_only,
        "bit_length_n": n_bits,
        "cardinality": card_size,
        "field_p": p_val,
        "extension_r": r_val,
        "irreducible_poly": irred_poly,
        "ring_modulus_n": mod_n,
        "primitive_root": prim_g,
        "multiplicative_index_k": k_idx,
        "unit_character_exponents": uch_exp,
        "additive_shift_a": a_shift,
        "dlp_target_b": dlp_b,
        "cyclic_index_n": cyc_n,
        "potts_inverse_temp": potts_b,
        "factorial_n": fac_n,
        "factorial_divisor_d": fac_d,
    }
    if "factorial_divisor_bits" in base:
        out["factorial_divisor_bits"] = int(base["factorial_divisor_bits"])
    return out


def estimate_gauss_sums_complexity_profile(
    resolved: dict[str, Any],
    *,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute exact asymptotic & concrete query/gate complexity bounds across van Dam & Seroussi
    `[90]`, Geraci & Lidar `[47]`, and Tal `[620, 621]` (modular factorials).
    """
    n_bits = max(2, int(resolved["bit_length_n"]))
    r_deg = max(1, int(resolved.get("extension_r") or 1))
    fam = str(resolved["domain_family"])
    pt = str(resolved["problem_type"])
    eps = max(1e-12, float(error_budget))

    prec_bits = max(2, int(math.ceil(math.log2(1.0 / eps))))
    inv_eps = 1.0 / eps
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    # 1. van Dam & Seroussi [Zoo #90]: poly(log q, 1/eps) quantum Gauss-sum estimation
    # Each application of W_a = U_inv o QFT_{R^+} o M_a uses O(n^2 log n) bit operations (extended GCD / modular inv + QFT);
    # QPE / QAE to additive phase accuracy eps uses O(1/eps) controlled W_a calls -> O((1/eps) * n^2 log n) gates!
    vds_register_qubits = int(2 * n_bits + prec_bits + 4)
    vds_gate_estimate = float(inv_eps * (n_bits ** 2) * lg_n)
    is_binary_ext = fam == "extension_field" and resolved.get("field_p") == 2

    # 2. Classical direct / index-calculus barrier [Zoo #90]:
    # Direct summation requires Theta(q) = Theta(2^n) operations; reducing DLP to Gauss sums implies any classical
    # general estimator faces at least subexponential L_q[1/3, c] (number field sieve) or Omega(2^{n/2}) generic barrier!
    log2_classical_direct_sum = float(n_bits)
    # Subexponential NFS heuristic log2 L_q[1/3, (64/9)^{1/3}] for DLP lower bound comparison:
    ln_q = float(n_bits) * math.log(2.0)
    ln_ln_q = max(0.1, math.log(max(2.0, ln_q)))
    log2_classical_nfs_dlp_barrier = float(
        ((64.0 / 9.0) ** (1.0 / 3.0)) * (ln_q ** (1.0 / 3.0)) * (ln_ln_q ** (2.0 / 3.0)) / math.log(2.0)
    )
    log2_quantum_gates = math.log2(max(2.0, vds_gate_estimate))
    log2_superpoly_advantage = max(0.0, max(log2_classical_nfs_dlp_barrier, 0.5 * n_bits if n_bits <= 64 else log2_classical_nfs_dlp_barrier) - log2_quantum_gates)

    out: dict[str, Any] = {
        "bit_length_n": n_bits,
        "extension_degree_r": r_deg,
        "precision_bits": prec_bits,
        "vandam_seroussi_qubits_estimate": vds_register_qubits,
        "vandam_seroussi_gate_estimate": vds_gate_estimate,
        "additive_qft_toffoli_free": bool(is_binary_ext),
        "log2_classical_direct_sum_ops": log2_classical_direct_sum,
        "log2_classical_nfs_dlp_barrier_ops": log2_classical_nfs_dlp_barrier,
        "log2_quantum_gate_ops": log2_quantum_gates,
        "log2_superpolynomial_advantage": log2_superpoly_advantage,
        "speedup_class": "Superpolynomial",
    }

    if pt == "modular_factorial_jacobi_sum":
        # Tal [Zoo #620] (`arXiv:2607.29453`, 2026) & [Zoo #621] (`ECCC TR26-211`, 2026):
        # Given prime p (~2^n) and divisor d | (p - 1), classical Strassen-BGS multipoint evaluation takes O~(p^{1/2});
        # Tal [620] achieves O~(d^c + sqrt(p / d)) via cyclotomic Jacobi sum reconstruction (exponent c/(2c+1) < 1/2 when d ~ p^{1/(2c+1)}).
        if resolved.get("factorial_divisor_d") is not None:
            div_bits = math.log2(max(2, int(resolved["factorial_divisor_d"])))
        else:
            div_bits = float(resolved.get("factorial_divisor_bits", max(2.0, 0.2 * n_bits)))
        log2_sqrt_p_barrier = 0.5 * n_bits
        # With c = 2.0 model exponent: log2(d^c + sqrt(p/d)) = max(c * log2(d), 0.5 * (n - log2(d)))
        c_exp = 2.0
        log2_tal_quantum = max(c_exp * div_bits, 0.5 * max(1.0, n_bits - div_bits)) + 2.0 * lg_n
        out.update(
            {
                "tal_divisor_log2_d": div_bits,
                "log2_traditional_sqrt_p_ops": log2_sqrt_p_barrier,
                "log2_tal_jacobi_factorial_ops": log2_tal_quantum,
                "breaks_sqrt_p_barrier": bool(div_bits > 0.0 and c_exp * div_bits < log2_sqrt_p_barrier and 0.5 * (n_bits - div_bits) < log2_sqrt_p_barrier),
                "classical_matching_form_note": (
                    "Tal [621] (ECCC TR26-211, 2026) achieves classical bounds of the same O~(d^{c'} + sqrt(p/d)) form; "
                    "remaining advantage depends on exact polynomial exponents c vs c'."
                ),
            }
        )

    return out


def analyze_gauss_sums(
    instance: Any = "f5_quartic_primitive",
    *,
    problem_type: str | None = None,
    method: str = "auto",
    field_p: int | None = None,
    extension_r: int | None = None,
    irreducible_poly: Sequence[int] | None = None,
    ring_modulus_n: int | None = None,
    bit_length_n: int | None = None,
    primitive_root: int | None = None,
    multiplicative_index_k: int | None = None,
    unit_character_exponents: Sequence[int] | None = None,
    additive_shift_a: int | None = None,
    dlp_target_b: int | None = None,
    cyclic_index_n: int | None = None,
    potts_inverse_temp: float | None = None,
    factorial_n: int | None = None,
    factorial_divisor_d: int | None = None,
    target_error: float = 1e-3,
) -> dict[str, Any]:
    """Scalable number-theoretic and quantum-complexity analyzer for *Gauss Sums* (`gauss_sums`).

    - Evaluates exact complex Gauss sums $G(\\chi^+_a, \\chi^\\times_k)$, normalized magnitudes
      $|G| / \\sqrt{|R|}$, Gauss phase angles $\\varphi \\in [0, 2\\pi)$, and certifies:
      **Weil / Gauss $|G| = \\sqrt{q}$ Magnitude Theorem**, **Gauss Quadratic Sign Law**
      ($+\\sqrt{p}$ vs $+i\\sqrt{p}$), **Multiplicative Scaling Shift Identity**,
      **Reflection Identity** $G(\\psi_1, \\chi) G(\\psi_1, \\overline{\\chi}) = \\chi(-1) q$,
      **Stickelberger / Davenport–Hasse Extension Theorem**, **Ramanujan Sum Formula** $c_N(a)$,
      **$\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$ Phase-Ratio Recovery** `[90]`,
      **Geraci–Lidar $\\mathrm{ICCC}_\\varepsilon$ Potts / McEliece Weight Duality** `[47]`, and
      **Tal's Cyclotomic Jacobi-Sum Modular Factorial Congruence** $J(\\chi_{-a}, \\chi_{-1}) \\equiv -\\binom{(a+1)m}{m} \\pmod{\\mathfrak{P}}$ `[620, 621]`.
    - Scales analytically in $\\mathcal{O}(1)$ memory to cryptographic 2048-bit prime fields,
      2048-bit finite rings $\\mathbb{Z}/N\\mathbb{Z}$, and 1024-bit binary extensions $\\mathbb{F}_{2^r}$.
    """
    from tqg.algorithms.algebraic_number_theoretic.gauss_sums.common import (
        evaluate_gauss_sum_exact,
    )

    resolved = resolve_gauss_sums_specification(
        instance,
        problem_type=problem_type,
        field_p=field_p,
        extension_r=extension_r,
        irreducible_poly=irreducible_poly,
        ring_modulus_n=ring_modulus_n,
        bit_length_n=bit_length_n,
        primitive_root=primitive_root,
        multiplicative_index_k=multiplicative_index_k,
        unit_character_exponents=unit_character_exponents,
        additive_shift_a=additive_shift_a,
        dlp_target_b=dlp_target_b,
        cyclic_index_n=cyclic_index_n,
        potts_inverse_temp=potts_inverse_temp,
        factorial_n=factorial_n,
        factorial_divisor_d=factorial_divisor_d,
    )
    comp = estimate_gauss_sums_complexity_profile(resolved, error_budget=target_error)

    if resolved["parametric_only"]:
        return {
            "instance_label": resolved["label"],
            "domain_family": resolved["domain_family"],
            "problem_type": resolved["problem_type"],
            "parametric_only": True,
            "bit_length_n": resolved["bit_length_n"],
            "selected_method": method if method != "auto" else "vandam_seroussi_qpe",
            "complexity_profile": comp,
        }

    exact = evaluate_gauss_sum_exact(resolved)
    return {
        "instance_label": resolved["label"],
        "domain_family": resolved["domain_family"],
        "problem_type": resolved["problem_type"],
        "parametric_only": False,
        "bit_length_n": resolved["bit_length_n"],
        "cardinality": resolved["cardinality"],
        "selected_method": method,
        "exact_invariants": exact,
        "complexity_profile": comp,
    }
