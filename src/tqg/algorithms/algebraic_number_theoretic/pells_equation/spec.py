"""Typed problem parameters, hyperparameters, real-quadratic discriminant presets,
superpolynomial complexity profiles, and scalable number-theoretic analyzer for
*Pell's Equation* (`pell_s_equation` / `pells_equation`).

Synthesizes all real-quadratic number-field, irrational-period Abelian HSP, Shanks
infrastructure, and cryptographic reduction paradigms in the Quantum Algorithm Zoo
entry *Pell's Equation* and its foundational references:
1. **Hallgren's $\\mathrm{poly}(n)$-Time Irrational-Period Abelian HSP Algorithm** for solving
   Pell's equation $x^2 - d y^2 = 1$ on an $n$-bit positive nonsquare integer $d$ by computing
   the rounded regulator $\\lfloor R \\rceil$ (and $R = \\ln(x_1 + y_1\\sqrt{d})$ to $\\mathrm{poly}(n)$
   precision, uniquely identifying the exponentially large fundamental solution $(x_1, y_1)$) —
   achieving a **superpolynomial quantum speedup** over $\\widetilde{\\mathcal{O}}(d^{1/4})$ Shanks
   infrastructure and $L_d[1/2, \\sqrt{2}]$ subexponential index-calculus algorithms and breaking
   the **Buchmann–Williams** real-quadratic cryptosystem
   [Hallgren, *STOC '02*, pp. 653–658 (2002) & *J. ACM* 54(1):4 (2007) [Zoo #49];
   Jozsa, *Quantum Inf. Comput.* 3(5):405–434 (2003), `arXiv:quant-ph/0302134`;
   Buchmann & Williams, *CRYPTO '89*, LNCS 435, 335–343 (1990)].
2. **Schmidt's Low-Qubit Many-to-One Regulator & Principal Ideal Algorithm** reducing quantum
   register width by coarse-partitioning Shanks' infrastructure without fine offset bins while
   preserving constructive QFT interference at $k / Q \\approx j \\Delta / R$
   [Schmidt, `arXiv:0912.4807` (2009) [Zoo #131]].
3. **Principal Ideal Problem (`PIP`), Buchmann–Williams Infrastructure DLP, Negative Pell
   ($x^2 - d y^2 = -1$), Maximal-Order Unit Group $\\mathcal{O}_{\\mathbb{Q}(\\sqrt{d})}^\\times$, and
   Factoring-to-Pell Reduction** via half-regulator ambiguous reduced ideals $I = \\overline{I}$
   [Hallgren, *STOC '05* [Zoo #50]; Schmidt & Vollmer, *STOC '05* [Zoo #116];
   Biasse & Song, *SODA '16* [Zoo #329]; Eisenträger, Hallgren, Kitaev & Song, *STOC '14* [Zoo #213];
   Lenstra, *Notices AMS* 49(2):182–192 (2002)].
4. **Exact Gauss–Shanks Signed-Form Infrastructure Composition, Compact Power-Product Modular
   Units, Richaud–Degert Closed-Form Regulators (scaling past $n = 10{,}000$ bits), $\\mathsf{DQC1}$
   Hyperbolic Pell Matrix Traces, and Semiclassical Infrastructure Interferometers**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import sympy as sp

ALGO_SLUG = "pell_s_equation"

PellsEquationProblemType = Literal[
    "pell_regulator",
    "negative_pell",
    "principal_ideal_distance",
    "factoring_via_pell",
    "fundamental_unit_ring_of_integers",
    "regulator_phase_witness",
]

PellsEquationSynthesisMethod = Literal[
    "auto",
    "hallgren_irrational_hsp_qft",
    "schmidt_compressed_regulator_hsp",
    "kitaev_infrastructure_eigenstate_qpe",
    "principal_ideal_bivariate_hsp",
    "pell_factoring_ambiguous_midpoint",
    "negative_pell_parity_qpe",
    "archimedean_unit_lattice_gaussian",
    "compiled_rd_type_regulator_circuit",
    "dqc1_pell_trace_witness",
    "semiclassical_infrastructure_interferometer",
]


_NAMED_PELLS_EQUATION_INSTANCES: dict[str, dict[str, Any]] = {
    "pell_d2_silver_ratio": {
        "canonical_name": "pell_d2_silver_ratio_x3_y2",
        "discriminant_family": "richaud_degert",
        "default_problem_type": "pell_regulator",
        "discriminant_d": 2,
        # Fundamental Pell solution (3, 2): 9 - 2*4 = 1; negative Pell (1, 1): 1 - 2 = -1; R = ln(3 + 2*sqrt(2)) = 1.762747174039086, round(R) = 2
    },
    "pell_d3_archimedes": {
        "canonical_name": "pell_d3_archimedes_x2_y1",
        "discriminant_family": "richaud_degert",
        "default_problem_type": "pell_regulator",
        "discriminant_d": 3,
        # Fundamental Pell solution (2, 1): 4 - 3*1 = 1; negative Pell unsolvable (even CF period 2); R = ln(2 + sqrt(3)) = 1.3169578969248166, round(R) = 1
    },
    "pell_d5_golden_field": {
        "canonical_name": "pell_d5_golden_field_x9_y4",
        "discriminant_family": "congruent_1_mod_4",
        "default_problem_type": "fundamental_unit_ring_of_integers",
        "discriminant_d": 5,
        # Pell (9, 4), negative Pell (2, 1), O_{Q(sqrt(5))}^* fundamental unit phi = (1 + sqrt(5))/2 (u=1, v=1, u^2 - 5v^2 = -4), R_Pell = 6 * R_K!
    },
    "pell_d7_even_period": {
        "canonical_name": "pell_d7_even_period_x8_y3",
        "discriminant_family": "general_nonsquare",
        "default_problem_type": "negative_pell",
        "discriminant_d": 7,
        # CF(sqrt(7)) = [2; 1, 1, 1, 4] (period 4 even -> x^2 - 7y^2 = -1 unsolvable; positive Pell (8, 3))
    },
    "pell_d13_narayana_odd": {
        "canonical_name": "pell_d13_narayana_odd_x649_y180",
        "discriminant_family": "congruent_1_mod_4",
        "default_problem_type": "negative_pell",
        "discriminant_d": 13,
        # CF(sqrt(13)) = [3; 1, 1, 1, 1, 6] (period 5 odd -> negative Pell (18, 5), positive Pell (649, 180), R = 7.168579895, round(R) = 7)
    },
    "pell_d21_wide_order_3rk": {
        "canonical_name": "pell_d21_wide_order_3rk_x55_y12",
        "discriminant_family": "congruent_1_mod_4",
        "default_problem_type": "fundamental_unit_ring_of_integers",
        "discriminant_d": 21,
        # O_{Q(sqrt(21))}^* unit (5 + sqrt(21))/2 (25 - 21 = +4), cube gives Pell fundamental unit 55 + 12*sqrt(21), R_Pell = 3 * R_K!
    },
    "pell_d61_bhaskara_fermat": {
        "canonical_name": "pell_d61_bhaskara_fermat_10digit",
        "discriminant_family": "large_regulator_challenge",
        "default_problem_type": "pell_regulator",
        "discriminant_d": 61,
        # Bhaskara II (1150) & Fermat (1657): x_1 = 1,766,319,049, y_1 = 226,153,980, R = 21.985310765318626, round(R) = 22
    },
    "pell_d109_fermat_challenge": {
        "canonical_name": "pell_d109_fermat_challenge_15digit",
        "discriminant_family": "large_regulator_challenge",
        "default_problem_type": "pell_regulator",
        "discriminant_d": 109,
        # Fermat (1657): x_1 = 158,070,671,986,249, y_1 = 15,140,424,455,100, R = 33.368881167, round(R) = 33
    },
    "pip_buchmann_williams_d13": {
        "canonical_name": "pip_buchmann_williams_d13_step3",
        "discriminant_family": "principal_ideal_challenge",
        "default_problem_type": "principal_ideal_distance",
        "discriminant_d": 13,
        "target_ideal_step": 3,
    },
    "pip_nonprincipal_d15_genus": {
        "canonical_name": "pip_nonprincipal_d15_genus_q3",
        "discriminant_family": "principal_ideal_challenge",
        "default_problem_type": "principal_ideal_distance",
        "discriminant_d": 15,
        # J = (3, 3 + sqrt(15)): 15 - 9 = 6 is divisible by Q=3, reduced in Z[sqrt(15)], strictly non-principal (x^2 - 15y^2 = +-3 impossible mod 5)!
        "target_ideal_p": 3,
        "target_ideal_q": 3,
    },
    "factor_via_pell_21": {
        "canonical_name": "factor_via_pell_21_3x7",
        "discriminant_family": "composite_factoring_reduction",
        "default_problem_type": "factoring_via_pell",
        "discriminant_d": 21,
    },
    "factor_via_pell_35": {
        "canonical_name": "factor_via_pell_35_5x7",
        "discriminant_family": "composite_factoring_reduction",
        "default_problem_type": "factoring_via_pell",
        "discriminant_d": 35,
    },
    "factor_via_pell_77": {
        "canonical_name": "factor_via_pell_77_7x11",
        "discriminant_family": "composite_factoring_reduction",
        "default_problem_type": "factoring_via_pell",
        "discriminant_d": 77,
    },
    "rd_fermat_d17": {
        "canonical_name": "rd_fermat_d17_x33_y8",
        "discriminant_family": "richaud_degert",
        "default_problem_type": "pell_regulator",
        "discriminant_d": 17,
        "rd_m": 4,
        "rd_r": 1,
    },
    "phase_witness_d2": {
        "canonical_name": "phase_witness_d2_interferometer",
        "discriminant_family": "richaud_degert",
        "default_problem_type": "regulator_phase_witness",
        "discriminant_d": 2,
        "trial_wavevector": 1.0,
    },
    "buchmann_williams_1024": {
        "canonical_name": "buchmann_williams_cryptanalytic_1024bit",
        "discriminant_family": "cryptographic_real_quadratic",
        "default_problem_type": "pell_regulator",
        "bit_length_n": 1024,
    },
    "buchmann_williams_2048": {
        "canonical_name": "buchmann_williams_cryptanalytic_2048bit",
        "discriminant_family": "cryptographic_real_quadratic",
        "default_problem_type": "pell_regulator",
        "bit_length_n": 2048,
    },
    "hallgren_4096": {
        "canonical_name": "hallgren_real_quadratic_4096bit",
        "discriminant_family": "cryptographic_real_quadratic",
        "default_problem_type": "pell_regulator",
        "bit_length_n": 4096,
    },
}


def _parse_parametric_pell_instance(name: str) -> dict[str, Any] | None:
    """Resolve scalable parametric families (`rd_plus1_b4096`, `rd_minus1_b2048`,
    `buchmann_williams_3072`, `pell_bits_8192`) analytically without allocating huge
    continued-fraction tables when $d$ has thousands of bits!
    """
    s = name.strip().lower()

    m_rd_p = re.fullmatch(r"rd_plus1_b(\d+)", s)
    if m_rd_p:
        n_bits = max(4, int(m_rd_p.group(1)))
        k_half = max(1, (n_bits - 1) // 2)
        # d = 2^{2*k_half} + 1 = m^2 + 1 with m = 2^{k_half}:
        # Negative Pell: u_1 = m, v_1 = 1 (m^2 - (m^2+1)*1 = -1);
        # Positive Pell: x_1 = 2*m^2 + 1, y_1 = 2*m;
        # Exact regulator R = 2 * ln(m + sqrt(m^2 + 1)) = 2 * (k_half * ln(2) + ln(1 + sqrt(1 + 2^{-2*k_half})))!
        corr = math.log1p(math.sqrt(1.0 + math.pow(2.0, -2 * min(k_half, 500))))
        r_exact = 2.0 * (k_half * math.log(2.0) + corr)
        out: dict[str, Any] = {
            "canonical_name": f"parametric_rd_plus1_{2 * k_half + 1}bit",
            "discriminant_family": "richaud_degert",
            "default_problem_type": "pell_regulator",
            "bit_length_n": 2 * k_half + 1,
            "rd_m_log2": k_half,
            "rd_r": 1,
            "closed_form_regulator": r_exact,
            "closed_form_rounded_regulator": int(round(r_exact)),
            "closed_form_cf_period": 1,
            "closed_form_negative_pell_solvable": True,
        }
        if k_half <= 60:
            m_val = 1 << k_half
            out["discriminant_d"] = m_val * m_val + 1
            out["rd_m"] = m_val
        return out

    m_rd_m = re.fullmatch(r"rd_minus1_b(\d+)", s)
    if m_rd_m:
        n_bits = max(4, int(m_rd_m.group(1)))
        k_half = max(2, n_bits // 2)
        # d = 2^{2*k_half} - 1 = m^2 - 1 with m = 2^{k_half}:
        # Positive Pell: x_1 = m, y_1 = 1; CF = [m-1; 1, 2(m-1)] (period 2 even -> negative Pell unsolvable!)
        corr = math.log1p(math.sqrt(max(0.0, 1.0 - math.pow(2.0, -2 * min(k_half, 500)))))
        r_exact = k_half * math.log(2.0) + corr
        out = {
            "canonical_name": f"parametric_rd_minus1_{2 * k_half}bit",
            "discriminant_family": "richaud_degert",
            "default_problem_type": "pell_regulator",
            "bit_length_n": 2 * k_half,
            "rd_m_log2": k_half,
            "rd_r": -1,
            "closed_form_regulator": r_exact,
            "closed_form_rounded_regulator": int(round(r_exact)),
            "closed_form_cf_period": 2,
            "closed_form_negative_pell_solvable": False,
        }
        if k_half <= 60:
            m_val = 1 << k_half
            out["discriminant_d"] = m_val * m_val - 1
            out["rd_m"] = m_val
        return out

    m_bw = re.fullmatch(r"(?:buchmann_williams|pell_bits|hallgren)_(\d+)", s)
    if m_bw:
        n_bits = max(4, int(m_bw.group(1)))
        return {
            "canonical_name": f"parametric_real_quadratic_{n_bits}bit",
            "discriminant_family": "cryptographic_real_quadratic",
            "default_problem_type": "pell_regulator",
            "bit_length_n": n_bits,
        }

    return None


@dataclass(frozen=True)
class PellsEquationParams:
    """Problem specification for *Pell's Equation* (`pell_s_equation` / `pells_equation`)."""

    instance: Any = "pell_d2_silver_ratio"
    problem_type: PellsEquationProblemType | None = None
    discriminant_d: int | None = None
    bit_length_n: int | None = None
    target_ideal_p: int | None = None
    target_ideal_q: int | None = None
    target_ideal_step: int | None = None
    solution_modulus: int = 1_000_000_007
    trial_wavevector: float | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["qft_readout", "full_register"] = "qft_readout"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PellsEquationParams":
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

        has_custom = any(
            data.get(k) is not None
            for k in ("discriminant_d", "bit_length_n", "target_ideal_p", "target_ideal_q", "target_ideal_step")
        )
        default_inst = None if has_custom else "pell_d2_silver_ratio"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            discriminant_d=int(data["discriminant_d"]) if data.get("discriminant_d") is not None else None,
            bit_length_n=int(data["bit_length_n"]) if data.get("bit_length_n") is not None else None,
            target_ideal_p=int(data["target_ideal_p"]) if data.get("target_ideal_p") is not None else None,
            target_ideal_q=int(data["target_ideal_q"]) if data.get("target_ideal_q") is not None else None,
            target_ideal_step=int(data["target_ideal_step"]) if data.get("target_ideal_step") is not None else None,
            solution_modulus=int(data.get("solution_modulus", 1_000_000_007)),
            trial_wavevector=float(data["trial_wavevector"]) if data.get("trial_wavevector") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "qft_readout")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class PellsEquationHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Pell's Equation*."""

    method: PellsEquationSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qft_qubits: int = 7
    pip_second_qubits: int = 3
    infrastructure_step_delta: float | None = None
    micro_offset_bins: int = 2
    schmidt_coarse_merge: int = 2
    qpe_bits: int = 6
    gaussian_sigma_ratio: float = 0.28
    dqc1_mixed_qubits: int = 2
    tapered_qpe_window: bool = True
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PellsEquationHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            qft_qubits=int(data.get("qft_qubits", 7)),
            pip_second_qubits=int(data.get("pip_second_qubits", 3)),
            infrastructure_step_delta=(
                float(data["infrastructure_step_delta"])
                if data.get("infrastructure_step_delta") is not None
                else None
            ),
            micro_offset_bins=int(data.get("micro_offset_bins", 2)),
            schmidt_coarse_merge=int(data.get("schmidt_coarse_merge", 2)),
            qpe_bits=int(data.get("qpe_bits", 6)),
            gaussian_sigma_ratio=float(data.get("gaussian_sigma_ratio", 0.28)),
            dqc1_mixed_qubits=int(data.get("dqc1_mixed_qubits", 2)),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", True)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_pells_equation_specification(
    instance: Any = "pell_d2_silver_ratio",
    *,
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    target_ideal_p: int | None = None,
    target_ideal_q: int | None = None,
    target_ideal_step: int | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
) -> dict[str, Any]:
    """Resolve named, parametric, integer, or custom specifications for *Pell's Equation*."""
    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, int) and not isinstance(instance, bool):
        discriminant_d = int(instance) if discriminant_d is None else int(discriminant_d)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_PELLS_EQUATION_INSTANCES:
            base = dict(_NAMED_PELLS_EQUATION_INSTANCES[key])
        else:
            parsed_p = _parse_parametric_pell_instance(key)
            if parsed_p is not None:
                base = parsed_p
            elif key.isdigit():
                discriminant_d = int(key) if discriminant_d is None else int(discriminant_d)
            else:
                raise ValueError(
                    f"Unknown Pell's Equation instance '{instance}'. "
                    f"Available named presets: {sorted(_NAMED_PELLS_EQUATION_INSTANCES.keys())} "
                    f"(plus parametric 'rd_plus1_b<n>', 'rd_minus1_b<n>', 'buchmann_williams_<n>', or integer d)."
                )

    d_val = int(discriminant_d) if discriminant_d is not None else base.get("discriminant_d")
    if d_val is not None:
        if d_val < 2:
            raise ValueError(
                f"Pell's equation requires a positive nonsquare integer d >= 2; got d={d_val}."
            )
        rt = math.isqrt(d_val)
        if rt * rt == d_val:
            raise ValueError(
                f"Pell's equation requires a nonsquare integer d; got perfect square d={d_val} = {rt}^2 "
                f"(where only the trivial solution x=1, y=0 exists)."
            )
        n_bits = int(bit_length_n) if bit_length_n is not None else max(2, d_val.bit_length())
    else:
        n_bits = int(bit_length_n) if bit_length_n is not None else int(base.get("bit_length_n", 1024))
        if n_bits < 2:
            raise ValueError(f"bit_length_n must be >= 2; got {n_bits}.")

    pt = str(problem_type or base.get("default_problem_type", "pell_regulator"))
    fam = str(base.get("discriminant_family", "general_nonsquare"))
    if d_val is not None and fam == "general_nonsquare":
        rt = math.isqrt(d_val)
        rem = d_val - rt * rt
        if rem in (1, 2, 4) or (4 * rt) % max(1, rem) == 0:
            fam = "richaud_degert"
        elif d_val % 4 == 1:
            fam = "congruent_1_mod_4"

    tp = int(target_ideal_p) if target_ideal_p is not None else base.get("target_ideal_p")
    tq = int(target_ideal_q) if target_ideal_q is not None else base.get("target_ideal_q")
    tstep = int(target_ideal_step) if target_ideal_step is not None else base.get("target_ideal_step")
    if tp is not None and tq is not None and d_val is not None:
        if tq == 0 or (d_val - tp * tp) % abs(tq) != 0:
            raise ValueError(
                f"Invalid Z[sqrt({d_val})] ideal (Q={tq}, P={tp}): |Q| must divide d - P^2 = {d_val - tp * tp}."
            )

    sol_mod = max(2, int(solution_modulus))
    tw = float(trial_wavevector) if trial_wavevector is not None else float(base.get("trial_wavevector", 1.0))

    if d_val is not None:
        # Squarefree kernel d_0 where d = f^2 * d_0 -> fundamental discriminant Delta_K
        d_sqfree = d_val
        f_cond = 1
        p_div = 2
        while p_div * p_div <= min(d_sqfree, 10**8):
            sq = p_div * p_div
            while d_sqfree % sq == 0:
                d_sqfree //= sq
                f_cond *= p_div
            p_div += 1 if p_div == 2 else 2
        field_disc = d_sqfree if (d_sqfree % 4 == 1) else (4 * d_sqfree)
        order_disc = 4 * d_val
    else:
        field_disc = None
        order_disc = None

    label = str(
        base.get(
            "canonical_name",
            f"custom_pell_d{d_val}" if d_val is not None else f"parametric_pell_{n_bits}bit",
        )
    )
    out: dict[str, Any] = {
        "label": label,
        "discriminant_family": fam,
        "problem_type": pt,
        "discriminant_d": d_val,
        "bit_length_n": n_bits,
        "field_discriminant": field_disc,
        "order_discriminant_4d": order_disc,
        "target_ideal_p": tp,
        "target_ideal_q": tq,
        "target_ideal_step": tstep,
        "solution_modulus": sol_mod,
        "trial_wavevector": tw,
    }
    for k_opt in (
        "rd_m",
        "rd_m_log2",
        "rd_r",
        "closed_form_regulator",
        "closed_form_rounded_regulator",
        "closed_form_cf_period",
        "closed_form_negative_pell_solvable",
    ):
        if k_opt in base:
            out[k_opt] = base[k_opt]
    return out


def estimate_pells_equation_complexity_profile(
    resolved: dict[str, Any],
    *,
    regulator_hint: float | None = None,
    error_budget: float = 1e-4,
) -> dict[str, Any]:
    """Compute asymptotic & concrete quantum vs. classical complexity profiles across
    Hallgren `[49]`, Schmidt `[131]`, Shanks $O(d^{1/4})$ infrastructure, and Buchmann's
    $L_d[1/2, \\sqrt{2}]$ subexponential index-calculus algorithm.
    """
    n_bits = max(2, int(resolved["bit_length_n"]))
    eps = max(1e-15, float(error_budget))
    lg_n = max(1.0, math.log2(max(2, n_bits)))
    ln2 = math.log(2.0)

    if regulator_hint is not None and math.isfinite(regulator_hint) and regulator_hint > 0.0:
        log2_reg = math.log2(max(1.0, regulator_hint))
        solution_bits_est = max(2, int(math.ceil(regulator_hint / ln2)))
    elif resolved.get("closed_form_regulator") is not None:
        r_cf = float(resolved["closed_form_regulator"])
        log2_reg = math.log2(max(1.0, r_cf))
        solution_bits_est = max(2, int(math.ceil(r_cf / ln2)))
    else:
        # Worst-case Brauer-Siegel / Schur upper bound: R = O(sqrt(d) * log(d)) -> log2(R) ≈ n / 2!
        log2_reg = 0.5 * n_bits + 0.5 * lg_n
        solution_bits_est = int(min(10**18, round(math.pow(2.0, min(58.0, 0.5 * n_bits)))))

    prec_bits = max(4, int(math.ceil(math.log2(1.0 / eps))))
    # Hallgren [Zoo #49]: QFT register size q = O(n + log(1/eps)) bits; each ideal giant step takes O(q)
    # Gauss compositions of O(n)-bit ideals, each composition costing O(n^2) (schoolbook) or O(n log n) gates:
    hallgren_qft_qubits = int(2 * n_bits + prec_bits + 6)
    hallgren_ideal_qubits = int(3 * n_bits + 8)
    # Schmidt [Zoo #131] many-to-one coarse partitioning saves micro-offset & auxiliary ideal-window qubits:
    schmidt_total_qubits = int(3 * n_bits + prec_bits + 6)
    hallgren_gate_estimate = float((n_bits + prec_bits) ** 2 * (n_bits ** 2) * lg_n)
    schmidt_gate_estimate = float(0.62 * hallgren_gate_estimate)

    # Classical bounds:
    # 1. Naive continued fraction expansion: Theta(R) = O~(2^{n/2}) steps
    classical_cf_log2_ops = float(log2_reg + 2.0 * lg_n)
    # 2. Shanks' baby-step / giant-step in the infrastructure: O~(d^{1/4}) = 2^{n/4 + O(log n)}
    classical_shanks_bsgs_log2_ops = float(0.25 * n_bits + 2.0 * lg_n)
    # 3. Buchmann's subexponential class-group / regulator sieve (under GRH): L_d[1/2, sqrt(2)]
    ln_d = n_bits * ln2
    ln_ln_d = math.log(max(math.e, ln_d))
    buchmann_sieve_log2_ops = float(math.sqrt(2.0 * ln_d * ln_ln_d) / ln2)

    return {
        "bit_length_n": n_bits,
        "log2_regulator_estimate": float(log2_reg),
        "fundamental_unit_decimal_digits_est": max(1, int(round(solution_bits_est * math.log10(2.0)))),
        "hallgren_qft_register_qubits": hallgren_qft_qubits,
        "hallgren_total_logical_qubits": hallgren_qft_qubits + hallgren_ideal_qubits,
        "schmidt_compressed_logical_qubits": schmidt_total_qubits,
        "hallgren_poly_gate_estimate": hallgren_gate_estimate,
        "schmidt_poly_gate_estimate": schmidt_gate_estimate,
        "classical_continued_fraction_log2_ops": classical_cf_log2_ops,
        "classical_shanks_bsgs_log2_ops": classical_shanks_bsgs_log2_ops,
        "classical_buchmann_subexp_sieve_log2_ops": buchmann_sieve_log2_ops,
        "quantum_gate_log2_ops": float(math.log2(max(2.0, hallgren_gate_estimate))),
        "in_superpolynomial_speedup_regime": bool(
            buchmann_sieve_log2_ops > math.log2(max(2.0, hallgren_gate_estimate)) + 4.0
        ),
        "breaks_buchmann_williams_cryptosystem": True,
    }


def analyze_pells_equation(
    instance: Any = "pell_d2_silver_ratio",
    *,
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    target_ideal_p: int | None = None,
    target_ideal_q: int | None = None,
    target_ideal_step: int | None = None,
    solution_modulus: int = 1_000_000_007,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive algebraic number-theoretic, Shanks infrastructure, and quantum-complexity
    analyzer for *Pell's Equation* (`pell_s_equation` / `pells_equation`).

    - Computes exact continued-fraction expansion $\\sqrt{d} = [a_0; \\overline{a_1, \\dots, a_\\ell}]$,
      exact Pell regulator $R = \\ln(x_1 + y_1\\sqrt{d}) = \\sum_{j=1}^{k_{\\mathrm{Pell}}} \\ln((P_j + \\sqrt{d})/Q_{j-1})$,
      unique rounded integer identifier $\\lfloor R \\rceil$, fundamental Pell unit $(x_1, y_1)$
      (exact integers when moderate, plus compact $2 \\times 2$ power-product & modular residues
      $(x_1 \\bmod M, y_1 \\bmod M)$ even when $x_1$ has millions of digits!).
    - Certifies **Negative Pell Solvability** ($x^2 - d y^2 = -1 \\iff \\ell(\\sqrt{d})$ is odd),
      **Maximal-Order Fundamental Unit** $\\varepsilon_{\\mathcal{O}_K} \\in \\mathcal{O}_{\\mathbb{Q}(\\sqrt{d})}^\\times$
      for $d \\equiv 1 \\pmod 4$ ($R_{\\mathrm{Pell}} / R_K \\in \\{1, 2, 3, 6\\}$),
      **Principal Ideal Principality & Buchmann–Williams Infrastructure Distance** $\\delta(J) \\in [0, R)$,
      and **Factoring-via-Pell Reduction** on composite $d = N$.
    - Scales analytically to **$n = 10{,}000+$ bits** ($d > 2^{10000}$) on Richaud–Degert and
      cryptographic Buchmann–Williams families without big-float overflow!
    """
    from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
        evaluate_pells_equation_exact,
    )

    resolved = resolve_pells_equation_specification(
        instance,
        problem_type=problem_type,
        discriminant_d=discriminant_d,
        bit_length_n=bit_length_n,
        target_ideal_p=target_ideal_p,
        target_ideal_q=target_ideal_q,
        target_ideal_step=target_ideal_step,
        solution_modulus=solution_modulus,
    )

    if resolved.get("discriminant_d") is None:
        r_cf = resolved.get("closed_form_regulator")
        comp = estimate_pells_equation_complexity_profile(
            resolved,
            regulator_hint=r_cf,
            error_budget=error_budget,
        )
        out_large: dict[str, Any] = {
            "label": resolved["label"],
            "discriminant_family": resolved["discriminant_family"],
            "problem_type": resolved["problem_type"],
            "bit_length_n": resolved["bit_length_n"],
            "exact_available": r_cf is not None,
            "analytical_high_bit_formula": True,
            "regulator_r": float(r_cf) if r_cf is not None else None,
            "rounded_regulator": int(resolved["closed_form_rounded_regulator"]) if r_cf is not None else None,
            "cf_period_length": resolved.get("closed_form_cf_period"),
            "negative_pell_solvable": resolved.get("closed_form_negative_pell_solvable"),
            "complexity": comp,
        }
        if resolved.get("rd_m_log2") is not None and resolved.get("rd_r") in (1, -1):
            k_h = int(resolved["rd_m_log2"])
            mod_m = int(resolved["solution_modulus"])
            m_mod = pow(2, k_h, mod_m)
            d_mod = (m_mod * m_mod + int(resolved["rd_r"])) % mod_m
            if int(resolved["rd_r"]) == 1:
                x_mod = (2 * m_mod * m_mod + 1) % mod_m
                y_mod = (2 * m_mod) % mod_m
            else:
                x_mod = m_mod % mod_m
                y_mod = 1 % mod_m
            out_large["x1_mod_m"] = x_mod
            out_large["y1_mod_m"] = y_mod
            out_large["modular_pell_identity_verified"] = bool((x_mod * x_mod - d_mod * y_mod * y_mod - 1) % mod_m == 0)
        return out_large

    exact = evaluate_pells_equation_exact(resolved)
    comp = estimate_pells_equation_complexity_profile(
        resolved,
        regulator_hint=exact["regulator_r"],
        error_budget=error_budget,
    )
    return {
        "label": resolved["label"],
        "discriminant_family": resolved["discriminant_family"],
        "problem_type": resolved["problem_type"],
        "bit_length_n": resolved["bit_length_n"],
        "exact_available": True,
        **exact,
        "complexity": comp,
    }
