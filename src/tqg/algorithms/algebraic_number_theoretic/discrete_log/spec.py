"""Typed problem parameters, hyperparameters, algebraic group/curve/semigroup presets,
superpolynomial complexity profiles, and high-scale number-theoretic analyzer for
*Discrete-log* (`discrete_log`).

Synthesizes all modular, elliptic-curve, short-exponent, hidden-linear, and semigroup
discrete-logarithm paradigms in the Quantum Algorithm Zoo entry *Discrete-log* and its
seven cited foundational references:
1. **Shor's Polynomial-Time Modular Discrete Logarithm Algorithm** solving
   $b \\equiv a^s \\pmod N$ in $\\mathrm{poly}(n)$ quantum time ($n = \\lceil\\log_2 N\\rceil$)
   via bivariate modular exponentiation $|x_1, x_2\\rangle|a^{x_1} b^{x_2} \\bmod N\\rangle$ and
   $\\mathrm{QFT}^\\dagger \\otimes \\mathrm{QFT}^\\dagger$, achieving a **superpolynomial speedup**
   over classical Number Field Sieve $L_N[1/3, (64/9)^{1/3}]$ algorithms
   [Shor, *SIAM J. Comput.* 26(5):1484–1509 (1997), `arXiv:quant-ph/9508027` [Zoo #82];
   Kitaev (`arXiv:quant-ph/9511026`, 1995); Mosca & Ekert (1998)].
2. **Boneh & Lipton Cryptanalysis of Hidden Linear Functions** solving
   $f(x_1, x_2) = \\psi(x_1 + s x_2 \\bmod r)$ over $\\mathbb{Z}_r \\times \\mathbb{Z}_r$ by
   exact-radix Fourier sampling of the annihilator subgroup
   $H^\\perp = \\{(k_1, s k_1 \\bmod r) : k_1 \\in \\mathbb{Z}_r\\}$
   [Boneh & Lipton, *CRYPTO '95*, LNCS 963, 424–437 (1995) [Zoo #14]].
3. **Elliptic Curve Discrete Logarithm Problem (`ECDLP`)** solving $Q = [s]P$ on
   $E(\\mathbb{F}_p): y^2 \\equiv x^3 + A x + B \\pmod p$ with at most
   $9n + 2\\lceil\\log_2 n\\rceil + 10$ logical qubits and
   $448 n^3 \\log_2 n + 4090 n^3$ Toffoli gates
   [Proos & Zalka, *Quantum Inf. Comput.* 3(4):317–344 (2003), `arXiv:quant-ph/0301141` [Zoo #109];
   Roetteler, Naehrig, Svore & Lauter, *ASIACRYPT 2017*, `arXiv:1706.06752` [Zoo #432]].
4. **Ekerå's Short Discrete Logarithm Algorithm & Lattice Post-Processing** recovering
   short $m$-bit exponents $0 \\le s < 2^m$ **without knowing the group order $r$** via
   asymmetric $(m + \\ell, \\ell)$-bit exponent registers and 2D Euclidean lattice CVP
   reduction [Ekerå, *Des. Codes Cryptogr.* 88(11):2313–2335 (2020), `ePrint 2017/1122` [Zoo #385]].
5. **Semigroup Discrete Logarithms** solving $x^s = y$ in finite transformation and
   non-invertible modular semigroups with nontrivial preperiod tail $\\mu$ and periodic
   Green's $\\mathcal{H}$-class subgroup $G_x = e_x \\langle x \\rangle$ of period $\\lambda$
   [Childs & Ivanyos, *J. Math. Cryptol.* 8(4):405–416 (2014), `arXiv:1310.6238` [Zoo #203];
   Banin & Tsaban, *Des. Codes Cryptogr.* 81:75–82 (2016), `arXiv:1310.7903` [Zoo #204]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import sympy as sp

ALGO_SLUG = "discrete_log"

DiscreteLogProblemType = Literal[
    "modular_dlp",
    "short_dlp",
    "elliptic_curve_dlp",
    "semigroup_dlp",
    "hidden_linear_hsp",
    "character_phase_witness",
]

DiscreteLogSynthesisMethod = Literal[
    "auto",
    "shor_bivariate_qft",
    "kitaev_phase_kickback_qpe",
    "ekera_short_dlp_asymmetric",
    "elliptic_curve_proos_zalka",
    "semigroup_childs_ivanyos_hsp",
    "banin_tsaban_semigroup_reduction",
    "boneh_lipton_hidden_linear_hsp",
    "pohlig_hellman_dyadic_lifting",
    "griffiths_niu_semiclassical_interferometer",
    "character_amplitude_estimation_qae",
]


_NAMED_DISCRETE_LOG_INSTANCES: dict[str, dict[str, Any]] = {
    "shor_mod5_dyadic": {
        "canonical_name": "shor_f5_primitive_a2_b3_s3",
        "group_family": "modular_multiplicative",
        "default_problem_type": "modular_dlp",
        "modulus_n": 5,
        "base_a": 2,
        "target_b": 3,  # 2^3 = 8 == 3 mod 5; ord_5(2) = 4 (dyadic 2^2)
    },
    "shor_mod7_primitive": {
        "canonical_name": "shor_f7_primitive_a3_b4_s4",
        "group_family": "modular_multiplicative",
        "default_problem_type": "modular_dlp",
        "modulus_n": 7,
        "base_a": 3,
        "target_b": 4,  # 3^4 = 81 == 4 mod 7; ord_7(3) = 6 = 2 * 3
    },
    "shor_mod9_prime_power": {
        "canonical_name": "shor_z9_units_a2_b5_s5",
        "group_family": "modular_multiplicative",
        "default_problem_type": "modular_dlp",
        "modulus_n": 9,
        "base_a": 2,
        "target_b": 5,  # 2^5 = 32 == 5 mod 9; ord_9(2) = phi(9) = 6
    },
    "shor_mod15_composite": {
        "canonical_name": "shor_z15_noncyclic_a2_b8_s3",
        "group_family": "modular_multiplicative",
        "default_problem_type": "modular_dlp",
        "modulus_n": 15,
        "base_a": 2,
        "target_b": 8,  # (Z/15Z)* ~= Z_4 x Z_2; ord_15(2) = 4, 2^3 == 8 mod 15
    },
    "shor_mod17_fermat": {
        "canonical_name": "shor_f17_fermat_dyadic_a3_b13_s4",
        "group_family": "modular_multiplicative",
        "default_problem_type": "modular_dlp",
        "modulus_n": 17,
        "base_a": 3,
        "target_b": 13,  # 3^4 = 81 == 13 mod 17; ord_17(3) = 16 = 2^4
    },
    "ekera_short_mod23_m3": {
        "canonical_name": "ekera_short_dlp_mod23_a2_b9_s5_m3",
        "group_family": "short_exponent_modular",
        "default_problem_type": "short_dlp",
        "modulus_n": 23,
        "base_a": 2,
        "target_b": 9,  # 2^5 = 32 == 9 mod 23; ord_23(2) = 11 (unknown to solver!), short s = 5 < 2^3
        "short_exponent_bits": 3,
    },
    "ec_f5_weierstrass_ord9": {
        "canonical_name": "ecdlp_f5_y2_x3_x_1_ord9_s5",
        "group_family": "elliptic_curve",
        "default_problem_type": "elliptic_curve_dlp",
        "curve_p": 5,
        "curve_a": 1,
        "curve_b": 1,
        "base_point": (0, 1),
        "target_point": (0, 4),  # Wait: let's check [5](0,1) or resolve dynamically if secret_s_hint not needed; let's compute exact!
        # Let's check on E(F_5): y^2 = x^3 + x + 1:
        # [1]P=(0,1), [2]P=(4,2), [3]P=(2,1), [4]P=(3,4), [5]P=(3,1), [6]P=(2,4), [7]P=(4,3), [8]P=(0,4), [9]P=O!
    },
    "ec_f7_weierstrass_ord6": {
        "canonical_name": "ecdlp_f7_y2_x3_2x_3_ord6_s4",
        "group_family": "elliptic_curve",
        "default_problem_type": "elliptic_curve_dlp",
        "curve_p": 7,
        "curve_a": 2,
        "curve_b": 3,
        "base_point": (2, 1),
        "scalar_s_preset": 4,
    },
    "ec_f11_prime_ord13": {
        "canonical_name": "ecdlp_f11_y2_x3_x_6_prime_ord13_s7",
        "group_family": "elliptic_curve",
        "default_problem_type": "elliptic_curve_dlp",
        "curve_p": 11,
        "curve_a": 1,
        "curve_b": 6,
        "base_point": (2, 7),
        "scalar_s_preset": 7,
    },
    "semigroup_mod24_cycle": {
        "canonical_name": "semigroup_z24_noncoprime_a2_b16_s4",
        "group_family": "finite_semigroup",
        "default_problem_type": "semigroup_dlp",
        "modulus_n": 24,
        "base_a": 2,
        "target_b": 16,  # 2^1=2, 2^2=4 (tail), 2^3=8, 2^4=16, 2^5=8 (cycle len 2, idempotent e=16, minimal s=4)
    },
    "semigroup_mod24_tail": {
        "canonical_name": "semigroup_z24_noncoprime_tail_a2_b4_s2",
        "group_family": "finite_semigroup",
        "default_problem_type": "semigroup_dlp",
        "modulus_n": 24,
        "base_a": 2,
        "target_b": 4,  # 2^2 = 4 lies in non-periodic preperiod tail (s = 2 < mu = 3)!
    },
    "semigroup_map_6_rho": {
        "canonical_name": "semigroup_transformation_rho_6states_s5",
        "group_family": "finite_semigroup",
        "default_problem_type": "semigroup_dlp",
        "semigroup_map": (1, 2, 3, 4, 5, 3),  # 0->1->2->3->4->5->3 (tail mu=3, cycle {3,4,5} len 3)
        "semigroup_start": 0,
        "semigroup_target": 5,  # T^5(0) = 5 -> minimal s = 5
    },
    "boneh_lipton_hlf_r5": {
        "canonical_name": "boneh_lipton_hidden_linear_r5_s3",
        "group_family": "hidden_linear",
        "default_problem_type": "hidden_linear_hsp",
        "group_order_r": 5,
        "hidden_slope_s": 3,
    },
    "character_witness_mod7": {
        "canonical_name": "character_phase_witness_f7_a3_b2_s2",
        "group_family": "modular_multiplicative",
        "default_problem_type": "character_phase_witness",
        "modulus_n": 7,
        "base_a": 3,
        "target_b": 2,  # 3^2 = 9 == 2 mod 7 -> s = 2
        "trial_exponent": 2,
    },
}

# Set exact target_point for ec_f5_weierstrass_ord9 via scalar_s_preset = 5 so it is guaranteed exact!
_NAMED_DISCRETE_LOG_INSTANCES["ec_f5_weierstrass_ord9"].pop("target_point", None)
_NAMED_DISCRETE_LOG_INSTANCES["ec_f5_weierstrass_ord9"]["scalar_s_preset"] = 5


_CURVE_STANDARDS: dict[str, tuple[int, str]] = {
    "nist_p256": (256, "nist_secp256r1_256b"),
    "secp256k1": (256, "secp256k1_256b"),
    "curve25519": (255, "curve25519_255b"),
    "nist_p384": (384, "nist_secp384r1_384b"),
    "nist_p521": (521, "nist_secp521r1_521b"),
}


def _parse_parametric_discrete_log(name: str) -> dict[str, Any] | None:
    """Resolve scalable cryptographic and number-theoretic parametric families
    (`modp_dh_2048`, `nist_p256`, `ecdlp_p384`, `ekera_short_n2048_m256`,
    `dyadic_2adic_q40`, `semigroup_rho_t100000_c1048576`) analytically without
    allocating exponential state tables.
    """
    s = name.strip().lower()

    if s in _CURVE_STANDARDS:
        n_bits, cname = _CURVE_STANDARDS[s]
        return {
            "canonical_name": cname,
            "group_family": "elliptic_curve",
            "default_problem_type": "elliptic_curve_dlp",
            "bit_length_n": n_bits,
            "group_order_bits": n_bits,
            "parametric_only": True,
        }

    m_ec = re.fullmatch(r"ecdlp_p(\d+)", s)
    if m_ec:
        n_bits = max(4, int(m_ec.group(1)))
        return {
            "canonical_name": f"parametric_ecdlp_prime_{n_bits}b",
            "group_family": "elliptic_curve",
            "default_problem_type": "elliptic_curve_dlp",
            "bit_length_n": n_bits,
            "group_order_bits": n_bits,
            "parametric_only": True,
        }

    m_dh = re.fullmatch(r"modp_dh_(\d+)", s)
    if m_dh:
        n_bits = max(8, int(m_dh.group(1)))
        return {
            "canonical_name": f"parametric_safe_prime_modp_dh_{n_bits}b",
            "group_family": "modular_multiplicative",
            "default_problem_type": "modular_dlp",
            "bit_length_n": n_bits,
            "group_order_bits": max(4, n_bits - 1),
            "parametric_only": True,
        }

    m_ek = re.fullmatch(r"ekera_short_n(\d+)_m(\d+)", s)
    if m_ek:
        n_bits = max(8, int(m_ek.group(1)))
        m_bits = max(2, min(n_bits, int(m_ek.group(2))))
        return {
            "canonical_name": f"parametric_ekera_short_dlp_n{n_bits}b_m{m_bits}b",
            "group_family": "short_exponent_modular",
            "default_problem_type": "short_dlp",
            "bit_length_n": n_bits,
            "group_order_bits": max(4, n_bits - 1),
            "short_exponent_bits": m_bits,
            "parametric_only": True,
        }

    m_sg = re.fullmatch(r"semigroup_rho_t(\d+)_c(\d+)", s)
    if m_sg:
        mu_t = max(1, int(m_sg.group(1)))
        lam_c = max(2, int(m_sg.group(2)))
        tot_st = mu_t + lam_c
        n_bits = max(2, int(math.ceil(math.log2(max(2, tot_st)))))
        return {
            "canonical_name": f"parametric_semigroup_rho_tail{mu_t}_cycle{lam_c}",
            "group_family": "finite_semigroup",
            "default_problem_type": "semigroup_dlp",
            "bit_length_n": n_bits,
            "group_order_r": lam_c,
            "group_order_bits": max(1, int(math.ceil(math.log2(lam_c)))),
            "semigroup_preperiod_mu": mu_t,
            "semigroup_period_lambda": lam_c,
            "parametric_only": True,
        }

    m_2ad = re.fullmatch(r"dyadic_2adic_q(\d+)", s)
    if m_2ad:
        q_exp = max(1, int(m_2ad.group(1)))
        mod_n = 1 << (q_exp + 2)
        order_r = 1 << q_exp
        # Deterministic golden-ratio odd/non-trivial 2-adic test exponent in [1, 2^q - 1]:
        s_det = max(1, ((order_r * 0x9E3779B97F4A7C15) >> 64) % order_r)
        if q_exp >= 2 and (s_det % 2 == 0):
            s_det = (s_det + 1) % order_r
        b_val = pow(5, s_det, mod_n)
        return {
            "canonical_name": f"dyadic_2adic_units_q{q_exp}_order2pow{q_exp}",
            "group_family": "dyadic_2adic",
            "default_problem_type": "modular_dlp",
            "modulus_n": mod_n,
            "base_a": 5,
            "target_b": b_val,
            "group_order_r": order_r,
            "bit_length_n": q_exp + 2,
            "group_order_bits": q_exp,
            "dyadic_power_q": q_exp,
            "parametric_only": bool(q_exp > 6),
        }

    return None


@dataclass(frozen=True)
class DiscreteLogParams:
    """Problem specification for *Discrete-log* (`discrete_log`)."""

    instance: Any = "shor_mod7_primitive"
    problem_type: DiscreteLogProblemType | None = None
    modulus_n: int | None = None
    base_a: int | None = None
    target_b: int | None = None
    group_order_r: int | None = None
    short_exponent_bits: int | None = None
    curve_p: int | None = None
    curve_a: int | None = None
    curve_b: int | None = None
    base_point: tuple[int, int] | None = None
    target_point: tuple[int, int] | None = None
    semigroup_map: tuple[int, ...] | None = None
    semigroup_start: int | None = None
    semigroup_target: int | None = None
    hidden_slope_s: int | None = None
    trial_exponent: int | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["exponent_readout", "dqc1_probe", "full_register"] = "exponent_readout"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiscreteLogParams":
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

        bp = data.get("base_point")
        parsed_bp = (int(bp[0]), int(bp[1])) if bp is not None else None
        tp = data.get("target_point")
        parsed_tp = (int(tp[0]), int(tp[1])) if tp is not None else None
        sg_map = tuple(int(x) for x in data["semigroup_map"]) if data.get("semigroup_map") is not None else None

        has_custom = any(
            x is not None
            for x in (
                data.get("modulus_n"),
                data.get("curve_p"),
                sg_map,
                data.get("hidden_slope_s"),
            )
        )
        default_inst = None if has_custom else "shor_mod7_primitive"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            modulus_n=int(data["modulus_n"]) if data.get("modulus_n") is not None else None,
            base_a=int(data["base_a"]) if data.get("base_a") is not None else None,
            target_b=int(data["target_b"]) if data.get("target_b") is not None else None,
            group_order_r=int(data["group_order_r"]) if data.get("group_order_r") is not None else None,
            short_exponent_bits=int(data["short_exponent_bits"]) if data.get("short_exponent_bits") is not None else None,
            curve_p=int(data["curve_p"]) if data.get("curve_p") is not None else None,
            curve_a=int(data["curve_a"]) if data.get("curve_a") is not None else None,
            curve_b=int(data["curve_b"]) if data.get("curve_b") is not None else None,
            base_point=parsed_bp,
            target_point=parsed_tp,
            semigroup_map=sg_map,
            semigroup_start=int(data["semigroup_start"]) if data.get("semigroup_start") is not None else None,
            semigroup_target=int(data["semigroup_target"]) if data.get("semigroup_target") is not None else None,
            hidden_slope_s=int(data["hidden_slope_s"]) if data.get("hidden_slope_s") is not None else None,
            trial_exponent=int(data["trial_exponent"]) if data.get("trial_exponent") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "exponent_readout")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class DiscreteLogHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Discrete-log* (`discrete_log`)."""

    method: DiscreteLogSynthesisMethod = "auto"
    error_budget: float = 1e-4
    exponent_qubits: int | None = None
    ekera_runs_tradeoff_s: int = 1
    uncompute_character_ancilla: bool = True
    qae_ancillas: int = 4
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiscreteLogHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            exponent_qubits=int(data["exponent_qubits"]) if data.get("exponent_qubits") is not None else None,
            ekera_runs_tradeoff_s=max(1, int(data.get("ekera_runs_tradeoff_s", 1))),
            uncompute_character_ancilla=bool(data.get("uncompute_character_ancilla", True)),
            qae_ancillas=max(2, int(data.get("qae_ancillas", 4))),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_discrete_log_specification(
    instance: Any = "shor_mod7_primitive",
    *,
    problem_type: str | None = None,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    group_order_r: int | None = None,
    short_exponent_bits: int | None = None,
    curve_p: int | None = None,
    curve_a: int | None = None,
    curve_b: int | None = None,
    base_point: tuple[int, int] | None = None,
    target_point: tuple[int, int] | None = None,
    semigroup_map: Sequence[int] | None = None,
    semigroup_start: int | None = None,
    semigroup_target: int | None = None,
    hidden_slope_s: int | None = None,
    trial_exponent: int | None = None,
) -> dict[str, Any]:
    """Resolve named, parametric, or custom modular / elliptic-curve / semigroup / hidden-linear
    instances into a normalized Discrete-Log problem specification.
    """
    from tqg.algorithms.algebraic_number_theoretic.discrete_log.common import (
        analyze_semigroup_orbit,
        ec_point_order,
        ec_scalar_mul,
        multiplicative_order,
    )

    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_DISCRETE_LOG_INSTANCES:
            base = dict(_NAMED_DISCRETE_LOG_INSTANCES[key])
        else:
            parsed_p = _parse_parametric_discrete_log(key)
            if parsed_p is not None:
                base = parsed_p
            else:
                raise ValueError(
                    f"Unknown Discrete-log instance '{instance}'. "
                    f"Available named presets: {sorted(_NAMED_DISCRETE_LOG_INSTANCES.keys())} "
                    f"(plus parametric 'modp_dh_<bits>', 'nist_p256', 'curve25519', 'ecdlp_p<bits>', "
                    f"'ekera_short_n<bits>_m<mbits>', 'dyadic_2adic_q<q>', 'semigroup_rho_t<mu>_c<lam>')."
                )

    eff_mod_n = int(modulus_n) if modulus_n is not None else base.get("modulus_n")
    eff_a = int(base_a) if base_a is not None else base.get("base_a")
    eff_b = int(target_b) if target_b is not None else base.get("target_b")
    eff_cp = int(curve_p) if curve_p is not None else base.get("curve_p")
    eff_ca = int(curve_a) if curve_a is not None else base.get("curve_a")
    eff_cb = int(curve_b) if curve_b is not None else base.get("curve_b")
    eff_bp = (int(base_point[0]), int(base_point[1])) if base_point is not None else base.get("base_point")
    eff_tp = (int(target_point[0]), int(target_point[1])) if target_point is not None else base.get("target_point")
    eff_sg_map = tuple(int(x) for x in semigroup_map) if semigroup_map is not None else base.get("semigroup_map")
    eff_sg_start = int(semigroup_start) if semigroup_start is not None else base.get("semigroup_start")
    eff_sg_target = int(semigroup_target) if semigroup_target is not None else base.get("semigroup_target")
    eff_hl_s = int(hidden_slope_s) if hidden_slope_s is not None else base.get("hidden_slope_s")
    eff_r = int(group_order_r) if group_order_r is not None else base.get("group_order_r")
    eff_short_m = int(short_exponent_bits) if short_exponent_bits is not None else base.get("short_exponent_bits")
    eff_trial = int(trial_exponent) if trial_exponent is not None else int(base.get("trial_exponent", 0))

    # Infer problem_type & group_family when custom arguments are supplied
    if problem_type is not None:
        pt = str(problem_type)
    elif "default_problem_type" in base:
        pt = str(base["default_problem_type"])
    elif eff_cp is not None:
        pt = "elliptic_curve_dlp"
    elif eff_sg_map is not None or (eff_mod_n is not None and eff_a is not None and math.gcd(eff_a, eff_mod_n) > 1):
        pt = "semigroup_dlp"
    elif eff_hl_s is not None:
        pt = "hidden_linear_hsp"
    elif eff_short_m is not None:
        pt = "short_dlp"
    else:
        pt = "modular_dlp"

    if "group_family" in base:
        fam = str(base["group_family"])
    elif pt == "elliptic_curve_dlp" or eff_cp is not None:
        fam = "elliptic_curve"
    elif pt == "semigroup_dlp":
        fam = "finite_semigroup"
    elif pt == "hidden_linear_hsp":
        fam = "hidden_linear"
    elif pt == "short_dlp":
        fam = "short_exponent_modular"
    else:
        fam = "modular_multiplicative"

    if base.get("parametric_only"):
        n_bits = int(base["bit_length_n"])
        r_bits = int(base.get("group_order_bits", n_bits))
        out_param: dict[str, Any] = {
            "label": str(base.get("canonical_name", base.get("label", f"parametric_discrete_log_{n_bits}b"))),
            "group_family": fam,
            "problem_type": pt,
            "bit_length_n": n_bits,
            "group_order_bits": r_bits,
            "parametric_only": True,
            "trial_exponent": eff_trial,
        }
        for k_copy in (
            "modulus_n",
            "base_a",
            "target_b",
            "group_order_r",
            "short_exponent_bits",
            "dyadic_power_q",
            "semigroup_preperiod_mu",
            "semigroup_period_lambda",
        ):
            if k_copy in base:
                out_param[k_copy] = base[k_copy]
        return out_param

    # Concrete mathematical validation & structural resolution
    if fam == "elliptic_curve" or pt == "elliptic_curve_dlp":
        if eff_cp is None or eff_ca is None or eff_cb is None or eff_bp is None:
            raise ValueError("Elliptic Curve DLP requires curve_p, curve_a, curve_b, and base_point.")
        disc = (4 * pow(eff_ca, 3, eff_cp) + 27 * pow(eff_cb, 2, eff_cp)) % eff_cp
        if eff_cp <= 3 or disc == 0:
            raise ValueError(f"Singular or invalid Weierstrass curve over F_{eff_cp} (4A^3 + 27B^2 == 0 mod p).")
        if (eff_bp[1] * eff_bp[1] - (eff_bp[0] ** 3 + eff_ca * eff_bp[0] + eff_cb)) % eff_cp != 0:
            raise ValueError(f"base_point {eff_bp} does not lie on E(F_{eff_cp}).")
        ord_p = eff_r if eff_r is not None else ec_point_order(eff_bp, eff_ca, eff_cp)
        if eff_tp is None and "scalar_s_preset" in base:
            eff_tp = ec_scalar_mul(int(base["scalar_s_preset"]), eff_bp, eff_ca, eff_cp)
        if eff_tp is not None and (eff_tp[1] * eff_tp[1] - (eff_tp[0] ** 3 + eff_ca * eff_tp[0] + eff_cb)) % eff_cp != 0:
            raise ValueError(f"target_point {eff_tp} does not lie on E(F_{eff_cp}).")
        n_bits = max(1, int(math.ceil(math.log2(max(2, eff_cp)))))
        r_bits = max(1, int(math.ceil(math.log2(max(2, ord_p)))))
        return {
            "label": str(base.get("canonical_name", f"custom_ecdlp_fp{eff_cp}_ord{ord_p}")),
            "group_family": "elliptic_curve",
            "problem_type": pt,
            "curve_p": eff_cp,
            "curve_a": eff_ca,
            "curve_b": eff_cb,
            "base_point": eff_bp,
            "target_point": eff_tp,
            "group_order_r": ord_p,
            "bit_length_n": n_bits,
            "group_order_bits": r_bits,
            "trial_exponent": eff_trial,
            "parametric_only": False,
        }

    if fam == "finite_semigroup" or pt == "semigroup_dlp":
        if eff_sg_map is not None:
            m_states = len(eff_sg_map)
            if m_states < 2 or any(not (0 <= v < m_states) for v in eff_sg_map):
                raise ValueError("semigroup_map must map [0..M-1] into [0..M-1] with M >= 2.")
            st_x0 = int(eff_sg_start if eff_sg_start is not None else 0)
            st_tg = int(eff_sg_target if eff_sg_target is not None else eff_sg_map[st_x0])
            orb = analyze_semigroup_orbit(semigroup_map=eff_sg_map, start_state=st_x0, target_state=st_tg)
            n_bits = max(1, int(math.ceil(math.log2(max(2, m_states)))))
            return {
                "label": str(base.get("canonical_name", f"custom_semigroup_map_{m_states}st")),
                "group_family": "finite_semigroup",
                "problem_type": "semigroup_dlp",
                "semigroup_map": eff_sg_map,
                "semigroup_start": st_x0,
                "semigroup_target": st_tg,
                "group_order_r": int(orb["period_lambda"]),
                "semigroup_preperiod_mu": int(orb["preperiod_mu"]),
                "semigroup_period_lambda": int(orb["period_lambda"]),
                "bit_length_n": n_bits,
                "group_order_bits": max(1, int(math.ceil(math.log2(max(2, int(orb["period_lambda"])))))),
                "trial_exponent": eff_trial,
                "parametric_only": False,
            }
        if eff_mod_n is None or eff_a is None or eff_b is None:
            raise ValueError("Modular semigroup DLP requires modulus_n, base_a, and target_b.")
        orb = analyze_semigroup_orbit(modulus_n=eff_mod_n, base_a=eff_a, target_b=eff_b)
        n_bits = max(1, int(math.ceil(math.log2(max(2, eff_mod_n)))))
        return {
            "label": str(base.get("canonical_name", f"custom_semigroup_mod{eff_mod_n}_a{eff_a}_b{eff_b}")),
            "group_family": "finite_semigroup",
            "problem_type": "semigroup_dlp",
            "modulus_n": eff_mod_n,
            "base_a": eff_a % eff_mod_n,
            "target_b": eff_b % eff_mod_n,
            "group_order_r": int(orb["period_lambda"]),
            "semigroup_preperiod_mu": int(orb["preperiod_mu"]),
            "semigroup_period_lambda": int(orb["period_lambda"]),
            "bit_length_n": n_bits,
            "group_order_bits": max(1, int(math.ceil(math.log2(max(2, int(orb["period_lambda"])))))),
            "trial_exponent": eff_trial,
            "parametric_only": False,
        }

    if fam == "hidden_linear" or pt == "hidden_linear_hsp":
        r_ord = int(eff_r if eff_r is not None else 5)
        if r_ord < 2:
            raise ValueError(f"group_order_r must be >= 2; got {r_ord}.")
        s_slp = int(eff_hl_s if eff_hl_s is not None else 1) % r_ord
        r_bits = max(1, int(math.ceil(math.log2(r_ord))))
        return {
            "label": str(base.get("canonical_name", f"custom_hidden_linear_r{r_ord}_s{s_slp}")),
            "group_family": "hidden_linear",
            "problem_type": "hidden_linear_hsp",
            "group_order_r": r_ord,
            "hidden_slope_s": s_slp,
            "bit_length_n": r_bits,
            "group_order_bits": r_bits,
            "trial_exponent": eff_trial,
            "parametric_only": False,
        }

    # Modular multiplicative DLP or Short-DLP: b = a^s mod N with gcd(a, N) == 1
    if eff_mod_n is None or eff_a is None or eff_b is None:
        raise ValueError("Modular Discrete-log requires modulus_n, base_a, and target_b.")
    if eff_mod_n < 3:
        raise ValueError(f"modulus_n must be >= 3; got {eff_mod_n}.")
    a_mod = eff_a % eff_mod_n
    b_mod = eff_b % eff_mod_n
    if math.gcd(a_mod, eff_mod_n) != 1 or math.gcd(b_mod, eff_mod_n) != 1:
        raise ValueError(
            f"base_a={a_mod} and target_b={b_mod} must be coprime to modulus_n={eff_mod_n} for group DLP "
            f"(use problem_type='semigroup_dlp' when gcd(a, N) > 1)."
        )
    r_ord = eff_r if eff_r is not None else multiplicative_order(a_mod, eff_mod_n)
    n_bits = max(2, int(math.ceil(math.log2(eff_mod_n))))
    r_bits = max(1, int(math.ceil(math.log2(max(2, r_ord)))))
    is_dyadic = (r_ord >= 2) and ((r_ord & (r_ord - 1)) == 0)
    out_mod: dict[str, Any] = {
        "label": str(base.get("canonical_name", f"custom_modular_dlp_n{eff_mod_n}_a{a_mod}_b{b_mod}")),
        "group_family": "dyadic_2adic" if (base.get("group_family") == "dyadic_2adic" or is_dyadic) else fam,
        "problem_type": pt,
        "modulus_n": eff_mod_n,
        "base_a": a_mod,
        "target_b": b_mod,
        "group_order_r": r_ord,
        "bit_length_n": n_bits,
        "group_order_bits": r_bits,
        "trial_exponent": eff_trial,
        "parametric_only": False,
    }
    if is_dyadic:
        out_mod["dyadic_power_q"] = int(round(math.log2(r_ord)))
    if eff_short_m is not None or pt == "short_dlp":
        out_mod["short_exponent_bits"] = int(eff_short_m if eff_short_m is not None else max(2, (r_bits + 1) // 2))
    return out_mod


def estimate_discrete_log_complexity_profile(
    resolved: dict[str, Any],
    *,
    ekera_runs_tradeoff_s: int = 1,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute exact & asymptotic quantum vs. classical complexity bounds across Shor `[82]`,
    Proos–Zalka `[109]`, Roetteler–Naehrig–Svore–Lauter `[432]`, Ekerå `[385]`, and
    Childs–Ivanyos / Banin–Tsaban `[203, 204]`.
    """
    n_bits = max(2, int(resolved["bit_length_n"]))
    r_bits = max(1, int(resolved.get("group_order_bits", n_bits)))
    fam = str(resolved["group_family"])
    pt = str(resolved["problem_type"])
    s_trade = max(1, int(ekera_runs_tradeoff_s))
    eps = max(1e-12, float(error_budget))

    # 1. Shor [Zoo #82] Modular DLP: ~2n exponent qubits + n..2n arithmetic workspace, O(n^3) gates
    shor_logical_qubits = 4 * n_bits + 2
    shor_toffoli_est = int(4 * (n_bits ** 3))

    # 2. Roetteler, Naehrig, Svore & Lauter [Zoo #432] Exact ECDLP Upper Bound vs Proos-Zalka [Zoo #109]
    rnsl17_ecdlp_qubits = int(9 * n_bits + 2 * max(1, math.ceil(math.log2(max(2, n_bits)))) + 10)
    rnsl17_ecdlp_toffolis = int(round(448.0 * (n_bits ** 3) * max(1.0, math.log2(max(2, n_bits))) + 4090.0 * (n_bits ** 3)))
    proos_zalka_ecdlp_qubits = int(7 * n_bits + 4)

    # 3. Ekera [Zoo #385] Short-DLP: exponent length m + 2*ceil(m/s) instead of 2*r_bits!
    m_short = int(resolved.get("short_exponent_bits", max(2, r_bits // 2)))
    l_ell = max(2, int(math.ceil(m_short / float(s_trade))))
    ekera_exponent_qubits = m_short + 2 * l_ell
    ekera_total_qubits = n_bits + ekera_exponent_qubits + 2
    ekera_toffoli_est = int(round(1.5 * ekera_exponent_qubits * (n_bits ** 2)))

    # 4. Classical subexponential Number Field Sieve L_N[1/3, (64/9)^{1/3}] vs Pollard-rho sqrt(pi * 2^{r_bits} / 2)
    ln_n = float(n_bits) * math.log(2.0)
    ln_ln_n = math.log(max(1.01, ln_n))
    c_nfs = (64.0 / 9.0) ** (1.0 / 3.0)
    classical_nfs_log2_ops = float(c_nfs * (ln_n ** (1.0 / 3.0)) * (ln_ln_n ** (2.0 / 3.0)) / math.log(2.0))
    classical_pollard_rho_log2_ops = 0.5 * float(r_bits) + 0.3257

    quantum_active_toffolis = (
        rnsl17_ecdlp_toffolis
        if (fam == "elliptic_curve" or pt == "elliptic_curve_dlp")
        else (ekera_toffoli_est if pt == "short_dlp" else shor_toffoli_est)
    )
    classical_best_log2_ops = (
        classical_pollard_rho_log2_ops
        if (fam in ("elliptic_curve", "hidden_linear", "finite_semigroup") or pt == "short_dlp")
        else min(classical_nfs_log2_ops, classical_pollard_rho_log2_ops)
    )
    if pt == "short_dlp":
        classical_best_log2_ops = 0.5 * float(m_short) + 0.3257

    quantum_log2_ops = math.log2(max(2.0, float(quantum_active_toffolis) * math.log2(2.0 / eps)))

    return {
        "bit_length_n": n_bits,
        "group_order_bits": r_bits,
        "short_exponent_bits_m": m_short,
        "ekera_block_length_l": l_ell,
        "shor_modular_logical_qubits": shor_logical_qubits,
        "shor_modular_toffoli_estimate": shor_toffoli_est,
        "proos_zalka_ecdlp_qubits": proos_zalka_ecdlp_qubits,
        "roetteler_et_al_ecdlp_qubits": rnsl17_ecdlp_qubits,
        "roetteler_et_al_ecdlp_toffolis": rnsl17_ecdlp_toffolis,
        "ekera_short_dlp_exponent_qubits": ekera_exponent_qubits,
        "ekera_short_dlp_total_qubits": ekera_total_qubits,
        "ekera_short_dlp_toffolis": ekera_toffoli_est,
        "classical_nfs_log2_ops": classical_nfs_log2_ops,
        "classical_pollard_rho_log2_ops": classical_pollard_rho_log2_ops,
        "classical_best_log2_ops": classical_best_log2_ops,
        "quantum_log2_gate_ops": quantum_log2_ops,
        "in_superpolynomial_quantum_advantage_regime": bool(classical_best_log2_ops > quantum_log2_ops + 8.0),
    }


def analyze_discrete_log(
    instance: Any = "shor_mod7_primitive",
    *,
    problem_type: str | None = None,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    group_order_r: int | None = None,
    short_exponent_bits: int | None = None,
    curve_p: int | None = None,
    curve_a: int | None = None,
    curve_b: int | None = None,
    base_point: tuple[int, int] | None = None,
    target_point: tuple[int, int] | None = None,
    semigroup_map: Sequence[int] | None = None,
    semigroup_start: int | None = None,
    semigroup_target: int | None = None,
    hidden_slope_s: int | None = None,
    trial_exponent: int | None = None,
    ekera_runs_tradeoff_s: int = 1,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive algebraic, elliptic-curve, semigroup, and quantum-complexity analyzer
    for *Discrete-log* (`discrete_log`).

    - Computes exact discrete logarithms $s$, subgroup orders $r$, prime-power Pohlig–Hellman
      CRT decompositions, elliptic-curve cardinalities $|E(\\mathbb{F}_p)|$ with Hasse bound
      certification, and semigroup preperiod/cycle/idempotent $(\\mu, \\lambda, e_x)$ invariants.
    - Certifies **Lagrange's Subgroup Order Theorem**, **Pontryagin Dual Annihilator Orthogonality**
      ($H^\\perp = \\{(k_1, s k_1 \\bmod r)\\}$), **Pohlig–Hellman CRT Reconstruction**, **Hasse's
      Theorem** ($||E(\\mathbb{F}_p)| - (p + 1)| \\le 2\\sqrt{p}$), and **Green's $\\mathcal{H}$-Class
      Idempotent Subgroup Reduction** ($e_x^2 = e_x$, $[203, 204]$).
    - Scales analytically to **2048/4096-bit Diffie–Hellman**, **NIST P-256 / P-384 / P-521 ECDLP**
      (`[109, 432]`), **Ekerå short-exponent DLP** (`[385]`), and **exact $\\mathcal{O}(q^2)$
      2-adic discrete logarithms at $N = 2^{42} > 4 \\times 10^{12}$** (`dyadic_2adic_q40`).
    """
    from tqg.algorithms.algebraic_number_theoretic.discrete_log.common import (
        evaluate_discrete_log_exact,
        pohlig_hellman_2adic_discrete_log,
    )

    resolved = resolve_discrete_log_specification(
        instance,
        problem_type=problem_type,
        modulus_n=modulus_n,
        base_a=base_a,
        target_b=target_b,
        group_order_r=group_order_r,
        short_exponent_bits=short_exponent_bits,
        curve_p=curve_p,
        curve_a=curve_a,
        curve_b=curve_b,
        base_point=base_point,
        target_point=target_point,
        semigroup_map=semigroup_map,
        semigroup_start=semigroup_start,
        semigroup_target=semigroup_target,
        hidden_slope_s=hidden_slope_s,
        trial_exponent=trial_exponent,
    )
    comp = estimate_discrete_log_complexity_profile(
        resolved,
        ekera_runs_tradeoff_s=ekera_runs_tradeoff_s,
        error_budget=error_budget,
    )

    if resolved.get("parametric_only"):
        if resolved["group_family"] == "dyadic_2adic" and "dyadic_power_q" in resolved:
            q_exp = int(resolved["dyadic_power_q"])
            mod_n = int(resolved["modulus_n"])
            a_val = int(resolved["base_a"])
            b_val = int(resolved["target_b"])
            r_ord = int(resolved["group_order_r"])
            s_exact = pohlig_hellman_2adic_discrete_log(a_val, b_val, q_exp)
            verified = pow(a_val, s_exact, mod_n) == b_val
            return {
                "label": resolved["label"],
                "group_family": resolved["group_family"],
                "problem_type": resolved["problem_type"],
                "bit_length_n": resolved["bit_length_n"],
                "modulus_n": mod_n,
                "group_order_r": r_ord,
                "exact_available": True,
                "discrete_log_s": s_exact,
                "power_identity_verified": verified,
                "lagrange_order_verified": pow(a_val, r_ord, mod_n) == 1,
                "pohlig_hellman_crt_verified": verified,
                "complexity": comp,
            }
        return {
            "label": resolved["label"],
            "group_family": resolved["group_family"],
            "problem_type": resolved["problem_type"],
            "bit_length_n": resolved["bit_length_n"],
            "group_order_bits": resolved["group_order_bits"],
            "exact_available": False,
            "discrete_log_s": None,
            "complexity": comp,
        }

    exact = evaluate_discrete_log_exact(resolved)
    return {
        "label": resolved["label"],
        "group_family": resolved["group_family"],
        "problem_type": resolved["problem_type"],
        "bit_length_n": resolved["bit_length_n"],
        "exact_available": True,
        **exact,
        "complexity": comp,
    }
