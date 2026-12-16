"""Typed problem parameters, hyperparameters, semiprime/multiprime/Cunningham presets,
superpolynomial complexity profiles, and high-scale number-theoretic analyzer for
*Factoring* (`factoring`).

Synthesizes all order-finding, short-discrete-logarithm, safe-semiprime, multidimensional
Gaussian lattice, Grover-ECM, low-resource smooth-sieve, and $\\mathsf{DQC1}$ trace paradigms in
the Quantum Algorithm Zoo entry *Factoring* and its cited foundational references:
1. **Shor's Polynomial-Time Order-Finding & Prime Factorization Algorithm** solving
   $N = \\prod_{i=1}^\\omega p_i^{e_i}$ in $\\widetilde{\\mathcal{O}}(n^3)$ quantum time ($n = \\lceil\\log_2 N\\rceil$)
   via coherent modular exponentiation $|x\\rangle|a^x \\bmod N\\rangle$, $\\mathrm{QFT}_{2^m}^\\dagger$,
   continued-fraction order recovery, and Euclidean $\\gcd(a^{r/2} \\mp 1, N)$ splitting — achieving
   a **superpolynomial quantum speedup** over heuristic General Number Field Sieve
   $2^{\\widetilde{\\mathcal{O}}(n^{1/3})}$ and Harvey–Hittmeir's rigorous deterministic
   $\\mathcal{O}(2^{n/5 + o(1)})$ classical bound
   [Shor, *FOCS* 1994 [Zoo #125]; Shor, *SIAM J. Comput.* 26(5):1484–1509 (1997),
   `arXiv:quant-ph/9508027` [Zoo #82]; Harvey & Hittmeir, *Math. Comp.* 91:1367–1379 (2022) [Zoo #542];
   Pollard (1974) [Zoo #252]; Strassen (1976) [Zoo #362]].
2. **Ekerå–Håstad Short-DLP Reduction & Gidney–Ekerå Windowed RSA Factoring** reducing
   semiprime factorization $N = p q$ to a short discrete logarithm $y \\equiv g^d \\pmod N$
   ($y \\equiv g^{(N+1)/2 - s_{\\mathrm{base}}} \\pmod N$, $d = (p+q)/2 - s_{\\mathrm{base}}$)
   solved in $1.5 n$ exponent steps and 2D Lagrange–Gauss lattice CVP without knowing $\\mathrm{ord}_N(g)$
   [Ekerå & Håstad, *PQCrypto 2017*, LNCS 10346, 347–363 [Zoo #384];
   Gidney & Ekerå, *Quantum* 5:433 (2021), `arXiv:1905.09749` [Zoo #431]].
3. **Grosshans–Lawson–Morain–Smith Single-Query Safe-Semiprime Factoring** recovering
   $p + q = N + 1 - 4 r$ for safe semiprimes $N = (2p'+1)(2q'+1)$ with compressed exponent width
   even when $r = p' q'$ is odd
   [Grosshans, Lawson, Morain & Smith, `arXiv:1511.04385` (2015) [Zoo #271]].
4. **Grover-Accelerated Elliptic Curve Factorization (`GEECM`) & Sublinear-Qubit Smooth Sieves**
   finding small prime factors in $L_p[1/2, 1]$ quantum operations or $o(n)$ logical qubits
   [Bernstein, Heninger, Lou & Valenta, *PQCrypto 2017* [Zoo #366];
   Bernstein, Biasse & Mosca, *PQCrypto 2017* [Zoo #386]; Bernstein, Buchmann & Dahmen (2009) [Zoo #248]].
5. **Regev's Multidimensional Discrete-Gaussian Lattice Factoring & Downstream Reductions**
   achieving $\\mathcal{O}(n^{3/2})$ quantum gates per run via $d$-dimensional Gaussian superpositions
   and LLL dual-lattice post-processing, alongside matrix-group membership `[124]` and Ross–Selinger
   Clifford+$T$ Diophantine norm synthesis `[254]`
   [Regev, `arXiv:2308.06572` (2024); Babai, Beals & Seress, *STOC 2009* [Zoo #124];
   Ross & Selinger, *QIC* 16:901–953 (2016), `arXiv:1403.2975` [Zoo #254]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import sympy as sp

ALGO_SLUG = "factoring"

FactoringProblemType = Literal[
    "prime_factorization",
    "rsa_semiprime",
    "safe_semiprime",
    "small_factor_ecm",
    "multidimensional_lattice",
    "dqc1_gcd_trace_witness",
]

FactoringSynthesisMethod = Literal[
    "auto",
    "shor_order_finding_qft",
    "kitaev_eigenstate_order_qpe",
    "ekera_hastad_short_dlp_factoring",
    "grosshans_safe_semiprime_single_query",
    "regev_multidimensional_gaussian_lattice",
    "grover_elliptic_curve_ecm",
    "bernstein_biasse_mosca_low_resource",
    "compiled_modular_involution_qpe",
    "parker_plenio_dqc1_order_trace",
    "griffiths_niu_semiclassical_residue_witness",
]


_NAMED_FACTORING_INSTANCES: dict[str, dict[str, Any]] = {
    "shor_15_canonical": {
        "canonical_name": "shor_15_3x5_a2_ord4",
        "number_family": "semiprime",
        "default_problem_type": "prime_factorization",
        "integer_n": 15,
        "base_a": 2,  # ord_15(2) = 4; 2^2 = 4 != -1 mod 15 -> gcd(4-+1, 15) = {3, 5}
    },
    "shor_15_involution_a4": {
        "canonical_name": "shor_15_3x5_a4_involution_cnot",
        "number_family": "semiprime",
        "default_problem_type": "prime_factorization",
        "integer_n": 15,
        "base_a": 4,  # ord_15(4) = 2; zero-Toffoli CNOT involution |0001> <-> |0100>
    },
    "shor_21_semiprime": {
        "canonical_name": "shor_21_3x7_a2_ord6",
        "number_family": "semiprime",
        "default_problem_type": "prime_factorization",
        "integer_n": 21,
        "base_a": 2,  # ord_21(2) = 6; 2^3 = 8 != -1 mod 21 -> gcd(8-+1, 21) = {7, 3}
    },
    "shor_35_semiprime": {
        "canonical_name": "shor_35_5x7_a2_ord12",
        "number_family": "semiprime",
        "default_problem_type": "prime_factorization",
        "integer_n": 35,
        "base_a": 2,  # ord_35(2) = 12; 2^6 = 29 != -1 mod 35 -> gcd(29-+1, 35) = {7, 5}
    },
    "ekera_hastad_15": {
        "canonical_name": "ekera_hastad_15_3x5_short_dlp",
        "number_family": "rsa_semiprime",
        "default_problem_type": "rsa_semiprime",
        "integer_n": 15,
        "base_a": 2,  # s_base = 3, d = (3+5)/2 - 3 = 1, y = 2^5 mod 15 = 2
        "short_exponent_bits": 2,
    },
    "ekera_hastad_33": {
        "canonical_name": "ekera_hastad_33_3x11_short_dlp",
        "number_family": "rsa_semiprime",
        "default_problem_type": "rsa_semiprime",
        "integer_n": 33,
        "base_a": 2,  # s_base = 4, d = (3+11)/2 - 4 = 3 < 2^2, ord_33(2) = 10 > 3
        "short_exponent_bits": 2,
    },
    "grosshans_safe_35": {
        "canonical_name": "grosshans_safe_semiprime_35_5x7_a4",
        "number_family": "safe_semiprime",
        "default_problem_type": "safe_semiprime",
        "integer_n": 35,
        "base_a": 4,  # 5 = 2*2+1, 7 = 2*3+1; ord_35(4) = 6 = p'*q'; 36 - 4*6 = 12 = 5+7
    },
    "grosshans_safe_77": {
        "canonical_name": "grosshans_safe_semiprime_77_7x11_odd_ord15",
        "number_family": "safe_semiprime",
        "default_problem_type": "safe_semiprime",
        "integer_n": 77,
        "base_a": 4,  # 7 = 2*3+1, 11 = 2*5+1; odd ord_77(4) = 15 = p'*q'; 78 - 4*15 = 18 = 7+11!
    },
    "regev_lattice_35": {
        "canonical_name": "regev_2d_gaussian_lattice_35_5x7",
        "number_family": "semiprime",
        "default_problem_type": "multidimensional_lattice",
        "integer_n": 35,
        "base_a": 2,
        "regev_roots": [2, 3],  # b = [4, 9] mod 35; z = (1, 1) -> 4*9 = 1 mod 35, x = 6 -> gcd(6-+1, 35) = {5, 7}
    },
    "regev_lattice_15": {
        "canonical_name": "regev_2d_gaussian_lattice_15_3x5",
        "number_family": "semiprime",
        "default_problem_type": "multidimensional_lattice",
        "integer_n": 15,
        "base_a": 2,
        "regev_roots": [2, 7],  # b = [4, 4] mod 15; z = (1, -1) -> x = 2 * 7^{-1} = 11 mod 15 -> gcd(11-+1, 15) = {5, 3}
    },
    "geecm_multiprime_105": {
        "canonical_name": "bernstein_geecm_multiprime_105_3x5x7",
        "number_family": "multiprime",
        "default_problem_type": "small_factor_ecm",
        "integer_n": 105,
        "base_a": 2,
        "ecm_smooth_bound": 6,
    },
    "bbm_smooth_sieve_35": {
        "canonical_name": "bbm_low_resource_smooth_sieve_35_5x7",
        "number_family": "semiprime",
        "default_problem_type": "prime_factorization",
        "integer_n": 35,
        "base_a": 2,
    },
    "dqc1_gcd_trace_15": {
        "canonical_name": "parker_plenio_dqc1_gcd_trace_15_ell2",
        "number_family": "semiprime",
        "default_problem_type": "dqc1_gcd_trace_witness",
        "integer_n": 15,
        "base_a": 2,
        "trial_exponent": 2,  # Tr(U_{2^2 mod 15}) - (16 - 15) = gcd(4 - 1, 15) = 3!
    },
    "residue_witness_mod21": {
        "canonical_name": "griffiths_niu_residue_witness_21_ell6",
        "number_family": "semiprime",
        "default_problem_type": "dqc1_gcd_trace_witness",
        "integer_n": 21,
        "base_a": 2,
        "trial_exponent": 6,  # 2^6 == 1 mod 21 -> cos(Phi) == +1.0!
    },
    "cunningham_2p64_minus1": {
        "canonical_name": "cunningham_2p64_minus1_7primes",
        "number_family": "cunningham_mersenne",
        "default_problem_type": "prime_factorization",
        "integer_n": (1 << 64) - 1,
        "base_a": 3,
    },
}


def _parse_parametric_factoring_instance(name: str) -> dict[str, Any] | None:
    """Resolve scalable cryptographic and number-theoretic parametric families (`rsa_2048`,
    `safe_rsa_2048`, `pqrsa_multiprime_4096`, `cunningham_2p64_minus1`) without exponential memory!
    """
    s = name.strip().lower()

    m_rsa = re.fullmatch(r"rsa[_-]?(\d+)", s)
    if m_rsa:
        n_bits = max(8, int(m_rsa.group(1)))
        return {
            "canonical_name": f"parametric_rsa_{n_bits}",
            "number_family": "rsa_semiprime",
            "default_problem_type": "rsa_semiprime",
            "parametric_only": True,
            "bit_length_n": n_bits,
            "short_exponent_bits": max(2, n_bits // 2),
            "smallest_prime_bits_hint": max(4, n_bits // 2),
            "num_prime_factors_hint": 2,
        }

    m_srsa = re.fullmatch(r"safe[_-]?rsa[_-]?(\d+)", s)
    if m_srsa:
        n_bits = max(8, int(m_srsa.group(1)))
        return {
            "canonical_name": f"parametric_safe_rsa_{n_bits}",
            "number_family": "safe_semiprime",
            "default_problem_type": "safe_semiprime",
            "parametric_only": True,
            "bit_length_n": n_bits,
            "short_exponent_bits": max(2, n_bits // 2),
            "smallest_prime_bits_hint": max(4, n_bits // 2),
            "num_prime_factors_hint": 2,
        }

    m_pqrsa = re.fullmatch(r"pqrsa(?:[_-]?multiprime)?[_-](\d+)(?:_p(\d+))?", s)
    if m_pqrsa:
        n_bits = max(16, int(m_pqrsa.group(1)))
        p_bits = int(m_pqrsa.group(2)) if m_pqrsa.group(2) is not None else max(16, int(round(math.sqrt(n_bits) * 2.0)))
        p_bits = min(n_bits // 2, max(4, p_bits))
        return {
            "canonical_name": f"parametric_pqrsa_{n_bits}_p{p_bits}",
            "number_family": "multiprime",
            "default_problem_type": "small_factor_ecm",
            "parametric_only": True,
            "bit_length_n": n_bits,
            "smallest_prime_bits_hint": p_bits,
            "num_prime_factors_hint": max(2, n_bits // p_bits),
        }

    m_cun = re.fullmatch(r"cunningham_2p(\d+)_minus1", s)
    if m_cun:
        k_exp = max(4, int(m_cun.group(1)))
        if k_exp <= 64:
            n_val = (1 << k_exp) - 1
            return {
                "canonical_name": f"cunningham_2p{k_exp}_minus1",
                "number_family": "cunningham_mersenne",
                "default_problem_type": "prime_factorization",
                "integer_n": n_val,
                "base_a": 3 if math.gcd(3, n_val) == 1 else 5,
            }
        return {
            "canonical_name": f"parametric_cunningham_2p{k_exp}_minus1",
            "number_family": "cunningham_mersenne",
            "default_problem_type": "prime_factorization",
            "parametric_only": True,
            "bit_length_n": k_exp,
            "smallest_prime_bits_hint": max(4, k_exp // 4),
            "num_prime_factors_hint": max(2, int(round(math.log2(k_exp)))),
        }

    return None


@dataclass(frozen=True)
class FactoringParams:
    """Problem specification for *Factoring* (`factoring`)."""

    instance: Any = "shor_15_canonical"
    problem_type: FactoringProblemType | None = None
    integer_n: int | None = None
    base_a: int | None = None
    short_exponent_bits: int | None = None
    regev_roots: tuple[int, ...] | None = None
    ecm_smooth_bound: int | None = None
    trial_exponent: int | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["exponent_readout", "full_register"] = "exponent_readout"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactoringParams":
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

        raw_roots = data.get("regev_roots")
        parsed_roots = tuple(int(x) for x in raw_roots) if raw_roots is not None else None

        has_custom = any(
            data.get(k) is not None for k in ("integer_n", "regev_roots")
        )
        default_inst = None if has_custom else "shor_15_canonical"

        return cls(
            instance=data.get("instance", default_inst),
            problem_type=data.get("problem_type"),
            integer_n=int(data["integer_n"]) if data.get("integer_n") is not None else None,
            base_a=int(data["base_a"]) if data.get("base_a") is not None else None,
            short_exponent_bits=int(data["short_exponent_bits"]) if data.get("short_exponent_bits") is not None else None,
            regev_roots=parsed_roots,
            ecm_smooth_bound=int(data["ecm_smooth_bound"]) if data.get("ecm_smooth_bound") is not None else None,
            trial_exponent=int(data["trial_exponent"]) if data.get("trial_exponent") is not None else None,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "exponent_readout")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class FactoringHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Factoring* (`factoring`)."""

    method: FactoringSynthesisMethod = "auto"
    error_budget: float = 1e-4
    exponent_qubits: int | None = None
    ekera_runs_tradeoff_s: int = 1
    regev_grid_qubits: int = 3
    regev_gaussian_width: float | None = None
    ecm_curve_qubits: int = 3
    sieve_qubits: int = 4
    tapered_qpe_window: bool = False
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactoringHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            exponent_qubits=int(data["exponent_qubits"]) if data.get("exponent_qubits") is not None else None,
            ekera_runs_tradeoff_s=max(1, int(data.get("ekera_runs_tradeoff_s", 1))),
            regev_grid_qubits=max(2, int(data.get("regev_grid_qubits", 3))),
            regev_gaussian_width=float(data["regev_gaussian_width"]) if data.get("regev_gaussian_width") is not None else None,
            ecm_curve_qubits=max(2, int(data.get("ecm_curve_qubits", 3))),
            sieve_qubits=max(2, int(data.get("sieve_qubits", 4))),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", False)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_factoring_specification(
    instance: Any = "shor_15_canonical",
    *,
    problem_type: str | None = None,
    integer_n: int | None = None,
    base_a: int | None = None,
    short_exponent_bits: int | None = None,
    regev_roots: Sequence[int] | None = None,
    ecm_smooth_bound: int | None = None,
    trial_exponent: int | None = None,
) -> dict[str, Any]:
    """Resolve named, raw-integer, parametric, or custom inputs into a normalized *Factoring* specification."""
    from tqg.algorithms.algebraic_number_theoretic.factoring.common import (
        detect_perfect_power_exact,
        is_probable_prime_deterministic_64,
    )

    base: dict[str, Any] = {}
    if isinstance(instance, bool):
        raise ValueError("Boolean is not a valid factoring instance; pass an integer >= 2 or preset name.")
    if isinstance(instance, int):
        base = {"integer_n": int(instance), "canonical_name": f"custom_integer_{int(instance)}"}
    elif isinstance(instance, dict):
        base = dict(instance)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key.isdigit():
            val_int = int(key)
            base = {"integer_n": val_int, "canonical_name": f"custom_integer_{val_int}"}
        elif key in _NAMED_FACTORING_INSTANCES:
            base = dict(_NAMED_FACTORING_INSTANCES[key])
        else:
            parsed_p = _parse_parametric_factoring_instance(key)
            if parsed_p is not None:
                base = parsed_p
            else:
                raise ValueError(
                    f"Unknown Factoring instance '{instance}'. "
                    f"Available named presets: {sorted(_NAMED_FACTORING_INSTANCES.keys())} "
                    f"(plus raw integers >= 2 and parametric 'rsa_<bits>', 'safe_rsa_<bits>', "
                    f"'pqrsa_multiprime_<bits>', 'cunningham_2p<k>_minus1')."
                )

    if base.get("parametric_only", False) and integer_n is None:
        n_bits = int(base["bit_length_n"])
        pt_par = str(problem_type or base.get("default_problem_type", base.get("problem_type", "rsa_semiprime")))
        m_sh = int(short_exponent_bits if short_exponent_bits is not None else base.get("short_exponent_bits", max(2, n_bits // 2)))
        return {
            "label": str(base.get("canonical_name", base.get("label", f"parametric_rsa_{n_bits}"))),
            "number_family": str(base.get("number_family", "rsa_semiprime")),
            "problem_type": pt_par,
            "parametric_only": True,
            "integer_n": None,
            "bit_length_n": n_bits,
            "short_exponent_bits": m_sh,
            "smallest_prime_bits_hint": int(base.get("smallest_prime_bits_hint", max(4, n_bits // 2))),
            "num_prime_factors_hint": int(base.get("num_prime_factors_hint", 2)),
            "classical_prereduction_type": "none",
            "classical_trivial_factor": None,
        }

    n_val = int(integer_n if integer_n is not None else base.get("integer_n", 15))
    if n_val < 2:
        raise ValueError(f"Factoring requires an integer N >= 2; got integer_n={n_val}.")

    n_bits = max(2, int(n_val.bit_length()))
    pt = str(problem_type or base.get("default_problem_type", "prime_factorization"))
    fam = str(base.get("number_family", "rsa_semiprime" if pt == "rsa_semiprime" else ("safe_semiprime" if pt == "safe_semiprime" else "semiprime")))

    # Classical polynomial-time Shor pre-checks [Shor 1997, Sec. 4]:
    # 1. Parity (2 | N), 2. Primality (Miller-Rabin), 3. Exact prime/integer power (N = m^k, k >= 2)
    prereduction_type = "none"
    trivial_factor: int | None = None
    perfect_power = detect_perfect_power_exact(n_val)
    is_prime_n = is_probable_prime_deterministic_64(n_val)
    if is_prime_n:
        prereduction_type = "prime"
        trivial_factor = n_val
        fam = "prime"
    elif n_val % 2 == 0:
        prereduction_type = "even_parity"
        trivial_factor = 2
        fam = "even_composite"
    elif perfect_power is not None:
        prereduction_type = "perfect_power"
        trivial_factor = int(perfect_power[0])
        fam = "prime_power"

    # Choose or validate public base a in {2, ..., N - 1}
    raw_a = base_a if base_a is not None else base.get("base_a")
    if raw_a is None:
        chosen_a = 2
        if n_val > 2:
            for cand_a in range(2, min(n_val, 64)):
                if math.gcd(cand_a, n_val) == 1:
                    chosen_a = cand_a
                    break
    else:
        chosen_a = int(raw_a) % n_val
        if chosen_a <= 1:
            raise ValueError(f"Multiplicative base_a mod N must lie in [2, {n_val - 1}]; got base_a={raw_a}.")

    g_an = math.gcd(chosen_a, n_val)
    if 1 < g_an < n_val and prereduction_type == "none":
        prereduction_type = "lucky_gcd_base"
        trivial_factor = g_an

    # Public Ekera-Hastad [384] target y = g^((N+1)//2 - s_base) mod N for odd N:
    s_base = max(1, math.isqrt(n_val) - 1)
    m_short = int(
        short_exponent_bits
        if short_exponent_bits is not None
        else base.get("short_exponent_bits", max(2, (n_bits + 1) // 2))
    )
    ekera_target_y: int | None = None
    if n_val % 2 == 1 and g_an == 1 and (n_val + 1) // 2 > s_base:
        ekera_target_y = pow(chosen_a, (n_val + 1) // 2 - s_base, n_val)

    # Public Regev [arXiv:2308.06572] roots a_1, ..., a_d and squared bases b_i = a_i^2 mod N:
    raw_r = list(regev_roots) if regev_roots is not None else list(base.get("regev_roots", []))
    if not raw_r and n_val >= 5:
        for cand_r in range(2, min(n_val, 80)):
            if math.gcd(cand_r, n_val) == 1:
                raw_r.append(cand_r)
                if len(raw_r) >= 2:
                    break
    regev_a = tuple(int(x) % n_val for x in raw_r if math.gcd(int(x), n_val) == 1)
    regev_b = tuple(pow(x, 2, n_val) for x in regev_a)

    b1_ecm = max(3, int(ecm_smooth_bound if ecm_smooth_bound is not None else base.get("ecm_smooth_bound", 6)))
    trial_l = max(1, int(trial_exponent if trial_exponent is not None else base.get("trial_exponent", 2)))

    label = str(base.get("canonical_name", f"factoring_N{n_val}_a{chosen_a}"))

    return {
        "label": label,
        "number_family": fam,
        "problem_type": pt,
        "parametric_only": False,
        "integer_n": n_val,
        "bit_length_n": n_bits,
        "base_a": chosen_a,
        "gcd_base_n": g_an,
        "short_exponent_bits": m_short,
        "ekera_s_base": s_base,
        "ekera_target_y": ekera_target_y,
        "regev_roots": regev_a,
        "regev_bases": regev_b,
        "ecm_smooth_bound": b1_ecm,
        "trial_exponent": trial_l,
        "classical_prereduction_type": prereduction_type,
        "classical_trivial_factor": trivial_factor,
        "perfect_power_decomposition": perfect_power,
        "is_prime_n": is_prime_n,
    }


def estimate_factoring_complexity_profile(
    resolved: dict[str, Any],
    *,
    ekera_runs_tradeoff_s: int = 1,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute asymptotic and concrete logical/classical complexity bounds across
    Shor `[82, 125]`, Gidney–Ekerå `[431]`, Ekerå–Håstad `[384]`, Grosshans et al. `[271]`,
    Bernstein et al. GEECM `[366]`, Bernstein–Biasse–Mosca `[386]`, Regev (`arXiv:2308.06572`),
    Ross–Selinger `[254]`, GNFS, and Harvey–Hittmeir `[542]`.
    """
    n_bits = max(2, int(resolved["bit_length_n"]))
    p_small_bits = max(2, int(resolved.get("smallest_prime_bits_hint", max(2, n_bits // 2))))
    s_trade = max(1, int(ekera_runs_tradeoff_s))
    eps = max(1e-15, float(error_budget))

    ln_n = float(n_bits) * math.log(2.0)
    ln_ln_n = math.log(max(math.e, ln_n))
    ln_p = float(p_small_bits) * math.log(2.0)
    ln_ln_p = math.log(max(math.e, ln_p))
    lg_n = max(1.0, math.log2(max(2, n_bits)))

    # 1. Shor [82, 125] / Beauregard (2n + 3 qubits, O(n^3 log n) gates)
    beauregard_qubits = 2 * n_bits + 3
    shor_schoolbook_qubits = 4 * n_bits + 2
    shor_toffoli_est = int(round(4.0 * (n_bits ** 3)))

    # 2. Gidney & Ekera [431] + Ekera & Hastad [384] windowed RSA semiprime factoring:
    # ~3n + ceil(0.002 * n * lg(n)) + 16 logical qubits; ~3.6 * n^3 / lg(n) Toffolis (~2.81e9 at n=2048!)
    m_eh = max(2, n_bits // 2)
    l_eh = max(2, int(math.ceil(m_eh / float(s_trade))))
    ekera_hastad_exp_bits = m_eh + 2 * l_eh
    gidney_ekera_logical_qubits = int(3 * n_bits + math.ceil(0.002 * n_bits * lg_n) + 16)
    gidney_ekera_toffoli_est = max(4, int(round(3.6 * (n_bits ** 3) / lg_n)))

    # 3. Grosshans, Lawson, Morain & Smith [271] single-query safe-semiprime exponent steps (~0.5 n vs 2n)
    grosshans_single_query_exp_bits = max(3, (n_bits // 2) + 3)

    # 4. Regev (arXiv:2308.06572) multidimensional Gaussian factoring:
    # d = ceil(sqrt(n)), O(n^{3/2}) gates per run across ~(sqrt(n) + 4) quantum runs
    regev_dim_d = max(2, int(math.ceil(math.sqrt(n_bits))))
    regev_gates_per_run = int(round(12.0 * (n_bits ** 1.5) * lg_n))
    regev_expected_runs = regev_dim_d + 4

    # 5. Bernstein, Heninger, Lou & Valenta [366] Grover-ECM vs Classical Lenstra ECM (log2 ops):
    geecm_log2_ops = float(math.sqrt(ln_p * ln_ln_p) / math.log(2.0) + 2.0 * math.log2(max(2, n_bits)))
    classical_ecm_log2_ops = float(math.sqrt(2.0 * ln_p * ln_ln_p) / math.log(2.0) + 2.0 * math.log2(max(2, n_bits)))

    # 6. Bernstein, Biasse & Mosca [386] sublinear-qubit factoring: O(n^{2/3}) logical qubits!
    bbm_sublinear_qubits = max(4, int(round(2.5 * (n_bits ** (2.0 / 3.0)))))
    bbm_log2_ops = float(((1.5 ** (1.0 / 3.0)) * (ln_n ** (1.0 / 3.0)) * (ln_ln_n ** (2.0 / 3.0))) / math.log(2.0))

    # 7. Classical heuristic GNFS L_N[1/3, (64/9)^{1/3}] vs rigorous Harvey-Hittmeir [542] O(N^{1/5} polylog N):
    gnfs_log2_ops = float((((64.0 / 9.0) ** (1.0 / 3.0)) * (ln_n ** (1.0 / 3.0)) * (ln_ln_n ** (2.0 / 3.0))) / math.log(2.0))
    harvey_hittmeir_log2_ops = float(0.2 * n_bits + 3.2 * lg_n)
    pollard_strassen_log2_ops = float(0.25 * n_bits + 2.0 * lg_n)

    # 8. Ross & Selinger [254] single-qubit R_Z synthesis T-count with vs without factoring oracle:
    ross_selinger_t_with_factoring = int(math.ceil(3.0 * math.log2(1.0 / eps)))
    ross_selinger_t_without_factoring = int(math.ceil(4.0 * math.log2(1.0 / eps)))

    q_shor_log2 = math.log2(max(2, shor_toffoli_est))
    return {
        "bit_length_n": n_bits,
        "beauregard_shor_logical_qubits": beauregard_qubits,
        "shor_schoolbook_logical_qubits": shor_schoolbook_qubits,
        "shor_toffoli_gates_est": shor_toffoli_est,
        "ekera_hastad_exponent_qubits": ekera_hastad_exp_bits,
        "gidney_ekera_logical_qubits": gidney_ekera_logical_qubits,
        "gidney_ekera_toffoli_gates_est": gidney_ekera_toffoli_est,
        "grosshans_safe_semiprime_exponent_qubits": grosshans_single_query_exp_bits,
        "regev_lattice_dimension_d": regev_dim_d,
        "regev_gates_per_run_est": regev_gates_per_run,
        "regev_expected_runs": regev_expected_runs,
        "bernstein_bbm_sublinear_logical_qubits": bbm_sublinear_qubits,
        "bernstein_bbm_log2_ops": bbm_log2_ops,
        "grover_ecm_log2_ops": geecm_log2_ops,
        "classical_ecm_log2_ops": classical_ecm_log2_ops,
        "classical_gnfs_log2_ops": gnfs_log2_ops,
        "harvey_hittmeir_rigorous_classical_log2_ops": harvey_hittmeir_log2_ops,
        "pollard_strassen_classical_log2_ops": pollard_strassen_log2_ops,
        "ross_selinger_rz_t_count_with_factoring": ross_selinger_t_with_factoring,
        "ross_selinger_rz_t_count_without_factoring": ross_selinger_t_without_factoring,
        "geecm_beats_shor_for_small_factor": bool(geecm_log2_ops < q_shor_log2 and n_bits >= 64),
        "in_superpolynomial_quantum_advantage_regime": bool(n_bits >= 64 and gnfs_log2_ops > q_shor_log2 + 8.0),
    }


def analyze_factoring(
    instance: Any = "shor_15_canonical",
    *,
    problem_type: str | None = None,
    integer_n: int | None = None,
    base_a: int | None = None,
    short_exponent_bits: int | None = None,
    regev_roots: Sequence[int] | None = None,
    ecm_smooth_bound: int | None = None,
    trial_exponent: int | None = None,
    ekera_runs_tradeoff_s: int = 1,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive number-theoretic, order-finding, lattice, and cryptographic complexity
    analyzer for *Factoring* (`factoring`).

    - Computes exact prime-power factorization $N = \\prod_{i=1}^\\omega p_i^{e_i}$ up to $N \\ge 2^{64}$
      (including Cunningham $2^{64}-1$), Euler totient $\\phi(N)$, Carmichael function $\\lambda(N)$,
      multiplicative order $r = \\mathrm{ord}_N(a)$, and classical parity / primality / $k$-th power pre-checks.
    - Certifies **Shor's Good-Base Probability Theorem** ($\\Pr[2 \\mid r \\wedge a^{r/2} \\not\\equiv -1 \\pmod N] = 1 - P_{\\mathrm{bad}}(N) \\ge 1 - 2^{-(\\omega-1)}$),
      **Euclid Half-Order Splitting** ($\\gcd(a^{r/2} \\mp 1, N)$), **Ekerå–Håstad Short-DLP Identity**
      ($y \\equiv g^d \\pmod N$ with $d = (p+q)/2 - s_{\\mathrm{base}}$), **Grosshans Safe-Semiprime Single-Query
      Identity** ($N + 1 - 4 r = p + q$), and **Parker–Plenio $\\mathsf{DQC1}$ Trace Fixed-Point Identity**
      ($\\mathrm{Tr}(U_{a^\\ell \\bmod N}) - (2^{n_w} - N) = \\gcd(a^\\ell - 1, N)$).
    - Scales analytically to 1024/2048/4096-bit RSA, safe-semiprime, and multi-prime post-quantum RSA moduli!
    """
    from tqg.algorithms.algebraic_number_theoretic.factoring.common import (
        compute_shor_good_base_probability,
        evaluate_factoring_exact,
    )

    resolved = resolve_factoring_specification(
        instance,
        problem_type=problem_type,
        integer_n=integer_n,
        base_a=base_a,
        short_exponent_bits=short_exponent_bits,
        regev_roots=regev_roots,
        ecm_smooth_bound=ecm_smooth_bound,
        trial_exponent=trial_exponent,
    )
    comp = estimate_factoring_complexity_profile(
        resolved,
        ekera_runs_tradeoff_s=ekera_runs_tradeoff_s,
        error_budget=error_budget,
    )

    if resolved.get("parametric_only", False):
        omega_h = int(resolved.get("num_prime_factors_hint", 2))
        return {
            "label": resolved["label"],
            "number_family": resolved["number_family"],
            "problem_type": resolved["problem_type"],
            "bit_length_n": resolved["bit_length_n"],
            "exact_available": False,
            "shor_good_base_lower_bound": 1.0 - (2.0 ** (-(omega_h - 1))) if omega_h >= 2 else 0.0,
            "complexity": comp,
        }

    ex = evaluate_factoring_exact(resolved)
    pps: list[tuple[int, int]] = ex["prime_power_factors"]
    n_val = int(resolved["integer_n"])
    is_odd_multi_prime = (n_val % 2 == 1) and (len(pps) >= 2)
    p_good_exact = compute_shor_good_base_probability(pps) if is_odd_multi_prime else 0.0
    p_good_lb = (1.0 - (2.0 ** (-(len(pps) - 1)))) if is_odd_multi_prime else 0.0

    return {
        "label": resolved["label"],
        "number_family": resolved["number_family"],
        "problem_type": resolved["problem_type"],
        "integer_n": n_val,
        "bit_length_n": resolved["bit_length_n"],
        "base_a": resolved["base_a"],
        "exact_available": True,
        "prime_factors": ex["prime_factors_expanded"],
        "distinct_prime_factors": [p for p, _ in pps],
        "prime_power_factorization": pps,
        "euler_totient_phi": ex["euler_totient_phi"],
        "carmichael_lambda": ex["carmichael_lambda"],
        "multiplicative_order_r": ex["multiplicative_order_r"],
        "classical_prereduction_type": resolved["classical_prereduction_type"],
        "classical_trivial_factor": resolved["classical_trivial_factor"],
        "is_prime": bool(resolved["is_prime_n"]),
        "is_semiprime": bool(ex["is_semiprime"]),
        "is_safe_semiprime": bool(ex["is_safe_semiprime"]),
        "shor_good_base_probability_exact": p_good_exact,
        "shor_good_base_theorem_verified": bool(not is_odd_multi_prime or p_good_exact + 1e-12 >= p_good_lb),
        "product_identity_verified": bool(ex["product_identity_verified"]),
        "shor_euclid_split_verified": bool(ex["shor_euclid_split_verified"]),
        "ekera_hastad_short_dlp_d": ex["ekera_hastad_short_dlp_d"],
        "ekera_hastad_identity_verified": bool(ex["ekera_hastad_identity_verified"]),
        "grosshans_safe_semiprime_verified": bool(ex["grosshans_safe_semiprime_verified"]),
        "dqc1_fixed_point_gcd": ex["dqc1_fixed_point_gcd"],
        "dqc1_trace_theorem_verified": bool(ex["dqc1_trace_theorem_verified"]),
        "complexity": comp,
    }
