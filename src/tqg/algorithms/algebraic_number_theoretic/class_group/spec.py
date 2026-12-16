"""Typed problem parameters, hyperparameters, number-field & class-group presets,
superpolynomial complexity profiles, and scalable algebraic-number-theoretic analyzer for
*Class Group* (`class_group`).

Synthesizes all constant-degree, arbitrary-degree, binary-quadratic-form, non-cyclic
Abelian, and cyclotomic class-group paradigms in the Quantum Algorithm Zoo entry
*Class Group* and its foundational references:
1. **Hallgren's `[50]` Constant-Degree Class Group Abelian HSP Algorithm**, computing a
   system of generators and exact Abelian structure
   $\\mathrm{Cl}(\\mathcal{O}_K) \\cong \\mathbb{Z}/d_1\\mathbb{Z} \\times \\cdots \\times \\mathbb{Z}/d_k\\mathbb{Z}$
   for the ideal class group of the ring of integers $\\mathcal{O}_K$ of any constant-degree
   number field $K = \\mathbb{Q}(\\theta)$ in $\\mathrm{poly}(\\log|\\Delta_K|)$ quantum time
   via Abelian hidden subgroup Fourier sampling over $\\mathbb{Z}^s \\times \\mathbb{R}^r$
   and Smith Normal Form relation-lattice reduction — achieving a **superpolynomial quantum
   speedup** over classical $\\widetilde{\\mathcal{O}}(|\\Delta_K|^{1/4})$ baby-step giant-step
   and $L_{|\\Delta_K|}[1/2, c]$ Hafner–McCurley / Buchmann subexponential index-calculus
   algorithms [Hallgren, *STOC '05*, pp. 468–474 (2005) [Zoo #50];
   Hallgren, *J. ACM* 54(1):4 (2007) [Zoo #49]].
2. **Biasse & Song's `[329]` Arbitrary-Degree $S$-Unit Relation-Lattice HSP Algorithm**,
   achieving $\\mathrm{poly}(d, \\log|\\Delta_K|)$ quantum runtime in BOTH field degree
   $d = [K:\\mathbb{Q}]$ and $\\log|\\Delta_K|$ by computing the $S$-unit group
   $\\mathcal{O}_{K,S}^*$ via the Eisenträger–Hallgren–Kitaev–Song `[213]` continuous-$\\mathbb{R}^r$
   HSP oracle and extracting $\\mathrm{Cl}(\\mathcal{O}_K) \\cong \\mathbb{Z}^s / \\mathrm{im}(V_S)$
   from the Smith Normal Form of the prime-ideal valuation matrix $V_S$
   [Biasse & Song, *SODA '16*, pp. 893–902 (2016) [Zoo #329];
   Eisenträger, Hallgren, Kitaev & Song, *STOC '14*, pp. 293–302 (2014) [Zoo #213]].
3. **Schmidt & Vollmer's `[116]` Coarse-Partitioned Class Group HSP**, reducing workspace
   qubits over $\\mathbb{Z}^s \\times \\mathbb{R}^r$ [Schmidt & Vollmer, *STOC '05*, pp. 475–480 (2005)].
4. **Gauss Composition & Reduced Binary Quadratic Form Order-Finding QPE, Non-Cyclic
   Product-Group Dual-Character HSP, Kitaev Clean-Ancilla Ideal-Class Character QPE,
   Zero-Toffoli Dyadic Class-Group Fourier Circuits, $\\mathsf{DQC1}$ Class-Group Trace
   Witnesses, and Differentiable Semiclassical Ideal-Class Interferometers**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import sympy as sp

ALGO_SLUG = "class_group"

ClassGroupProblemType = Literal[
    "imaginary_quadratic_class_group",
    "real_quadratic_class_group",
    "noncyclic_class_group",
    "cubic_class_group",
    "arbitrary_degree_class_group",
    "cyclotomic_class_group",
    "class_character_witness",
]

ClassGroupSynthesisMethod = Literal[
    "auto",
    "hallgren_class_group_hsp",
    "biasse_song_s_unit_class_group_hsp",
    "schmidt_vollmer_class_group_hsp",
    "gauss_form_order_qpe",
    "noncyclic_abelian_class_group_hsp",
    "kitaev_class_character_qpe",
    "compiled_dyadic_class_group_circuit",
    "dqc1_class_group_trace_witness",
    "semiclassical_class_interferometer",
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


def _distinct_prime_factors_count(n: int) -> int:
    x = abs(int(n))
    if x < 2:
        return 0
    cnt = 0
    p = 2
    while p * p <= x:
        if x % p == 0:
            cnt += 1
            while x % p == 0:
                x //= p
        p += 1
    if x > 1:
        cnt += 1
    return cnt


_NAMED_CLASS_GROUP_INSTANCES: dict[str, dict[str, Any]] = {
    "iq_disc_neg15_h2": {
        "canonical_name": "iq_q_sqrt_neg15_disc_neg15_h2",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, -1, 4],  # x^2 - x + 4 = 0, Delta = -15
        "field_discriminant": -15,
        "torsion_order": 2,
        "expected_invariant_factors": [2],
        "expected_class_number": 2,
        "factor_base_norms": [2],
        "relation_matrix": [[2]],
    },
    "iq_disc_neg20_h2": {
        "canonical_name": "iq_q_sqrt_neg5_disc_neg20_h2",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, 0, 5],  # x^2 + 5 = 0, Delta = -20
        "field_discriminant": -20,
        "torsion_order": 2,
        "expected_invariant_factors": [2],
        "expected_class_number": 2,
        "factor_base_norms": [2],
        "relation_matrix": [[2]],
    },
    "iq_disc_neg23_h3": {
        "canonical_name": "iq_q_sqrt_neg23_disc_neg23_h3",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, -1, 6],  # x^2 - x + 6 = 0, Delta = -23
        "field_discriminant": -23,
        "torsion_order": 2,
        "expected_invariant_factors": [3],
        "expected_class_number": 3,
        "factor_base_norms": [2],
        "relation_matrix": [[3]],
    },
    "iq_disc_neg39_h4_cyclic": {
        "canonical_name": "iq_q_sqrt_neg39_disc_neg39_z4",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, -1, 10],  # x^2 - x + 10 = 0, Delta = -39
        "field_discriminant": -39,
        "torsion_order": 2,
        "expected_invariant_factors": [4],
        "expected_class_number": 4,
        "factor_base_norms": [2],
        "relation_matrix": [[4]],
    },
    "iq_disc_neg47_h5": {
        "canonical_name": "iq_q_sqrt_neg47_disc_neg47_h5",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, -1, 12],  # x^2 - x + 12 = 0, Delta = -47
        "field_discriminant": -47,
        "torsion_order": 2,
        "expected_invariant_factors": [5],
        "expected_class_number": 5,
        "factor_base_norms": [2],
        "relation_matrix": [[5]],
    },
    "iq_disc_neg71_h7": {
        "canonical_name": "iq_q_sqrt_neg71_disc_neg71_h7",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, -1, 18],  # x^2 - x + 18 = 0, Delta = -71
        "field_discriminant": -71,
        "torsion_order": 2,
        "expected_invariant_factors": [7],
        "expected_class_number": 7,
        "factor_base_norms": [2],
        "relation_matrix": [[7]],
    },
    "iq_disc_neg84_z2xz2": {
        "canonical_name": "iq_q_sqrt_neg21_disc_neg84_z2xz2",
        "field_family": "noncyclic_imaginary_quadratic",
        "default_problem_type": "noncyclic_class_group",
        "defining_polynomial": [1, 0, 21],  # x^2 + 21 = 0, Delta = -84, Cl = Z_2 x Z_2
        "field_discriminant": -84,
        "torsion_order": 2,
        "expected_invariant_factors": [2, 2],
        "expected_class_number": 4,
        "factor_base_norms": [2, 3],
        "relation_matrix": [[2, 0], [0, 2]],
    },
    "iq_disc_neg104_h6": {
        "canonical_name": "iq_q_sqrt_neg26_disc_neg104_z6",
        "field_family": "imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, 0, 26],  # x^2 + 26 = 0, Delta = -104, Cl = Z_6
        "field_discriminant": -104,
        "torsion_order": 2,
        "expected_invariant_factors": [6],
        "expected_class_number": 6,
        "factor_base_norms": [3],
        "relation_matrix": [[6]],
    },
    "iq_disc_neg163_heegner_pid": {
        "canonical_name": "iq_q_sqrt_neg163_heegner_pid_h1",
        "field_family": "imaginary_quadratic_pid",
        "default_problem_type": "imaginary_quadratic_class_group",
        "defining_polynomial": [1, -1, 41],  # x^2 - x + 41 = 0, Delta = -163, h = 1 (Heegner PID)
        "field_discriminant": -163,
        "torsion_order": 2,
        "expected_invariant_factors": [],
        "expected_class_number": 1,
        "factor_base_norms": [2],
        "relation_matrix": [[1]],
    },
    "iq_disc_neg255_z2xz6": {
        "canonical_name": "iq_q_sqrt_neg255_disc_neg255_z2xz6",
        "field_family": "noncyclic_imaginary_quadratic",
        "default_problem_type": "noncyclic_class_group",
        "defining_polynomial": [1, -1, 64],  # x^2 - x + 64 = 0, Delta = -255, Cl = Z_2 x Z_6 (h = 12)
        "field_discriminant": -255,
        "torsion_order": 2,
        "expected_invariant_factors": [2, 6],
        "expected_class_number": 12,
        "factor_base_norms": [2, 3],
        "relation_matrix": [[6, 0], [0, 2], [6, 2]],
    },
    "rq_disc40_q_sqrt10_h2": {
        "canonical_name": "rq_q_sqrt10_disc40_h2",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_class_group",
        "defining_polynomial": [1, 0, -10],  # x^2 - 10 = 0, Delta = 40, h = 2, eps = 3 + sqrt(10)
        "field_discriminant": 40,
        "torsion_order": 2,
        "expected_invariant_factors": [2],
        "expected_class_number": 2,
        "regulator": math.log(3.0 + math.sqrt(10.0)),
        "factor_base_norms": [2, 3],
        "relation_matrix": [[2, 0], [1, 1], [0, 2]],
    },
    "rq_disc316_q_sqrt79_h3": {
        "canonical_name": "rq_q_sqrt79_disc316_h3",
        "field_family": "real_quadratic",
        "default_problem_type": "real_quadratic_class_group",
        "defining_polynomial": [1, 0, -79],  # x^2 - 79 = 0, Delta = 316, h = 3, eps = 80 + 9*sqrt(79)
        "field_discriminant": 316,
        "torsion_order": 2,
        "expected_invariant_factors": [3],
        "expected_class_number": 3,
        "regulator": math.log(80.0 + 9.0 * math.sqrt(79.0)),
        "factor_base_norms": [3],
        "relation_matrix": [[3]],
    },
    "cubic_q_cbrt7_h3": {
        "canonical_name": "cubic_pure_q_cbrt7_disc_neg1323_h3",
        "field_family": "pure_cubic",
        "default_problem_type": "cubic_class_group",
        "defining_polynomial": [1, 0, 0, -7],  # x^3 - 7 = 0, Delta = -1323, r1=1, r2=1, r=1, h = 3
        "field_discriminant": -1323,
        "torsion_order": 2,
        "expected_invariant_factors": [3],
        "expected_class_number": 3,
        "regulator": math.log(2.0 + (7.0 ** (1.0 / 3.0)) + 0.0) if False else 1.7917594692,
        "factor_base_norms": [2, 3],
        "relation_matrix": [[3, 0], [1, 1], [0, 3]],
    },
    "cubic_q_cbrt11_h2": {
        "canonical_name": "cubic_pure_q_cbrt11_disc_neg3267_h2",
        "field_family": "pure_cubic",
        "default_problem_type": "cubic_class_group",
        "defining_polynomial": [1, 0, 0, -11],  # x^3 - 11 = 0, Delta = -3267, h = 2
        "field_discriminant": -3267,
        "torsion_order": 2,
        "expected_invariant_factors": [2],
        "expected_class_number": 2,
        "regulator": 5.588212,
        "factor_base_norms": [2],
        "relation_matrix": [[2]],
    },
    "cyclotomic_q_zeta23_h3": {
        "canonical_name": "cyclotomic_q_zeta23_deg22_h3",
        "field_family": "cyclotomic",
        "default_problem_type": "cyclotomic_class_group",
        "cyclotomic_conductor_m": 23,
        "field_degree": 22,
        "r1": 0,
        "r2": 11,
        "unit_rank": 10,
        "torsion_order": 46,
        "expected_invariant_factors": [3],
        "expected_class_number": 3,
        "factor_base_norms": [2, 47],
        "relation_matrix": [[3, 0], [0, 1]],
    },
    "cyclotomic_q_zeta29_z2x3": {
        "canonical_name": "cyclotomic_q_zeta29_deg28_z2x3",
        "field_family": "cyclotomic",
        "default_problem_type": "cyclotomic_class_group",
        "cyclotomic_conductor_m": 29,
        "field_degree": 28,
        "r1": 0,
        "r2": 14,
        "unit_rank": 13,
        "torsion_order": 58,
        "expected_invariant_factors": [2, 2, 2],
        "expected_class_number": 8,
        "factor_base_norms": [59, 233, 349],
        "relation_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
    },
    "cyclotomic_q_zeta37_irregular_h37": {
        "canonical_name": "cyclotomic_q_zeta37_deg36_irregular_h37",
        "field_family": "cyclotomic",
        "default_problem_type": "cyclotomic_class_group",
        "cyclotomic_conductor_m": 37,
        "field_degree": 36,
        "r1": 0,
        "r2": 18,
        "unit_rank": 17,
        "torsion_order": 74,
        "expected_invariant_factors": [37],
        "expected_class_number": 37,
        "factor_base_norms": [149],
        "relation_matrix": [[37]],
    },
    "iq_cryptographic_256bit": {
        "canonical_name": "iq_cryptographic_256bit_class_group",
        "field_family": "cryptographic_imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "field_degree": 2,
        "r1": 0,
        "r2": 1,
        "unit_rank": 0,
        "bit_length_n": 256,
        "log2_discriminant": 256.0,
        "torsion_order": 2,
        "parametric_only": True,
    },
    "iq_vdf_2048bit": {
        "canonical_name": "iq_vdf_2048bit_class_group",
        "field_family": "cryptographic_imaginary_quadratic",
        "default_problem_type": "imaginary_quadratic_class_group",
        "field_degree": 2,
        "r1": 0,
        "r2": 1,
        "unit_rank": 0,
        "bit_length_n": 2048,
        "log2_discriminant": 2048.0,
        "torsion_order": 2,
        "parametric_only": True,
    },
    "arbitrary_degree_deg16_512bit": {
        "canonical_name": "arbitrary_degree_deg16_512bit_class_group",
        "field_family": "arbitrary_degree_scalable",
        "default_problem_type": "arbitrary_degree_class_group",
        "field_degree": 16,
        "r1": 0,
        "r2": 8,
        "unit_rank": 7,
        "bit_length_n": 512,
        "log2_discriminant": 512.0,
        "torsion_order": 2,
        "parametric_only": True,
    },
}

_ALIASES: dict[str, str] = {
    "disc_neg15": "iq_disc_neg15_h2",
    "q_sqrt_neg15": "iq_disc_neg15_h2",
    "disc_neg20": "iq_disc_neg20_h2",
    "q_sqrt_neg5": "iq_disc_neg20_h2",
    "disc_neg23": "iq_disc_neg23_h3",
    "q_sqrt_neg23": "iq_disc_neg23_h3",
    "disc_neg39": "iq_disc_neg39_h4_cyclic",
    "q_sqrt_neg39": "iq_disc_neg39_h4_cyclic",
    "disc_neg47": "iq_disc_neg47_h5",
    "disc_neg71": "iq_disc_neg71_h7",
    "disc_neg84": "iq_disc_neg84_z2xz2",
    "q_sqrt_neg21": "iq_disc_neg84_z2xz2",
    "noncyclic_z2xz2": "iq_disc_neg84_z2xz2",
    "disc_neg104": "iq_disc_neg104_h6",
    "disc_neg163": "iq_disc_neg163_heegner_pid",
    "heegner_163": "iq_disc_neg163_heegner_pid",
    "disc_neg255": "iq_disc_neg255_z2xz6",
    "noncyclic_z2xz6": "iq_disc_neg255_z2xz6",
    "q_sqrt10": "rq_disc40_q_sqrt10_h2",
    "q_sqrt79": "rq_disc316_q_sqrt79_h3",
    "q_cbrt7": "cubic_q_cbrt7_h3",
    "q_cbrt11": "cubic_q_cbrt11_h2",
    "q_zeta23": "cyclotomic_q_zeta23_h3",
    "q_zeta29": "cyclotomic_q_zeta29_z2x3",
    "q_zeta37": "cyclotomic_q_zeta37_irregular_h37",
    "iq_256bit": "iq_cryptographic_256bit",
    "iq_2048bit": "iq_vdf_2048bit",
    "vdf_2048bit": "iq_vdf_2048bit",
}


def _infer_signature_from_polynomial(defining_polynomial: Sequence[int]) -> tuple[int, int, int, int]:
    import numpy as np

    poly = [int(c) for c in defining_polynomial]
    deg = len(poly) - 1
    if deg < 1:
        raise ValueError("defining_polynomial must have degree >= 1.")
    roots = np.roots(np.asarray(poly, dtype=float))
    r1 = sum(1 for z in roots if abs(float(np.imag(z))) < 1e-7)
    r2 = (deg - r1) // 2
    r = max(0, r1 + r2 - 1)
    return deg, r1, r2, r


def _exact_discriminant_from_polynomial(defining_polynomial: Sequence[int]) -> int:
    x = sp.Symbol("x")
    poly_expr = sum(int(c) * (x ** (len(defining_polynomial) - 1 - i)) for i, c in enumerate(defining_polynomial))
    return int(sp.discriminant(sp.Poly(poly_expr, x)))


def resolve_class_group_specification(
    instance: str | int = "iq_disc_neg23_h3",
    *,
    problem_type: ClassGroupProblemType | None = None,
    defining_polynomial: Sequence[int] | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    relation_matrix: Sequence[Sequence[int]] | None = None,
    expected_invariant_factors: Sequence[int] | None = None,
    factor_base_norms: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Resolve a named preset, discriminant integer, custom polynomial, cyclotomic conductor,
    or cryptographic-scale bit-length specification into a normalized *Class Group* descriptor.
    """
    raw = str(instance).strip() if not isinstance(instance, int) else f"disc_{instance}"
    key = _ALIASES.get(raw.lower(), raw.lower())

    if isinstance(instance, int) and field_discriminant is None:
        field_discriminant = int(instance)

    # Dynamic pattern parsing: e.g. "iq_512bit", "arbitrary_deg12_1024bit", "cyclotomic_m64"
    m_iq = re.fullmatch(r"(?:iq|class_group)_(\d+)bit", key)
    m_arb = re.fullmatch(r"arbitrary_deg(\d+)_(\d+)bit", key)
    m_cyc = re.fullmatch(r"cyclotomic_(?:m|zeta)(\d+)", key)

    spec: dict[str, Any]
    if key in _NAMED_CLASS_GROUP_INSTANCES:
        spec = dict(_NAMED_CLASS_GROUP_INSTANCES[key])
    elif m_iq:
        bits = max(16, int(m_iq.group(1)))
        spec = {
            "canonical_name": f"iq_cryptographic_{bits}bit_class_group",
            "field_family": "cryptographic_imaginary_quadratic",
            "default_problem_type": "imaginary_quadratic_class_group",
            "field_degree": 2,
            "r1": 0,
            "r2": 1,
            "unit_rank": 0,
            "bit_length_n": bits,
            "log2_discriminant": float(bits),
            "torsion_order": 2,
            "parametric_only": True,
        }
    elif m_arb:
        deg = max(2, int(m_arb.group(1)))
        bits = max(32, int(m_arb.group(2)))
        r2 = deg // 2
        r1 = deg - 2 * r2
        spec = {
            "canonical_name": f"arbitrary_degree_deg{deg}_{bits}bit_class_group",
            "field_family": "arbitrary_degree_scalable",
            "default_problem_type": "arbitrary_degree_class_group",
            "field_degree": deg,
            "r1": r1,
            "r2": r2,
            "unit_rank": max(0, r1 + r2 - 1),
            "bit_length_n": bits,
            "log2_discriminant": float(bits),
            "torsion_order": 2,
            "parametric_only": True,
        }
    elif m_cyc or cyclotomic_conductor_m is not None:
        m_val = int(cyclotomic_conductor_m) if cyclotomic_conductor_m is not None else int(m_cyc.group(1))
        phi_m = _euler_totient(m_val)
        r2 = max(1, phi_m // 2)
        r1 = 0 if m_val >= 3 else 1
        lg_d = _cyclotomic_discriminant_log2(m_val)
        spec = {
            "canonical_name": f"cyclotomic_q_zeta{m_val}_deg{phi_m}",
            "field_family": "cyclotomic",
            "default_problem_type": "cyclotomic_class_group",
            "cyclotomic_conductor_m": m_val,
            "field_degree": phi_m,
            "r1": r1,
            "r2": r2,
            "unit_rank": max(0, r1 + r2 - 1),
            "bit_length_n": max(8, int(math.ceil(lg_d))),
            "log2_discriminant": lg_d,
            "torsion_order": m_val if m_val % 2 == 0 else 2 * m_val,
            "parametric_only": True,
        }
    elif defining_polynomial is not None:
        poly = [int(c) for c in defining_polynomial]
        deg, r1, r2, r = _infer_signature_from_polynomial(poly)
        disc = int(field_discriminant) if field_discriminant is not None else _exact_discriminant_from_polynomial(poly)
        spec = {
            "canonical_name": f"custom_deg{deg}_disc{disc}",
            "field_family": "imaginary_quadratic" if (deg == 2 and disc < 0) else ("real_quadratic" if deg == 2 else "custom_number_field"),
            "default_problem_type": (
                "imaginary_quadratic_class_group"
                if (deg == 2 and disc < 0)
                else ("real_quadratic_class_group" if deg == 2 else "arbitrary_degree_class_group")
            ),
            "defining_polynomial": poly,
            "field_discriminant": disc,
            "field_degree": deg,
            "r1": r1,
            "r2": r2,
            "unit_rank": r,
            "torsion_order": 2,
        }
    elif field_discriminant is not None:
        disc = int(field_discriminant)
        if disc < 0 and disc % 4 in (0, 1):
            poly = [1, 0, -disc // 4] if disc % 4 == 0 else [1, -1, (1 - disc) // 4]
            spec = {
                "canonical_name": f"iq_custom_disc{disc}",
                "field_family": "imaginary_quadratic",
                "default_problem_type": "imaginary_quadratic_class_group",
                "defining_polynomial": poly,
                "field_discriminant": disc,
                "field_degree": 2,
                "r1": 0,
                "r2": 1,
                "unit_rank": 0,
                "torsion_order": 4 if disc == -4 else (6 if disc == -3 else 2),
            }
        else:
            raise ValueError(
                f"Fundamental discriminant {disc} must satisfy D < 0 and D ≡ 0 or 1 (mod 4) "
                "when defining_polynomial is omitted."
            )
    else:
        raise ValueError(
            f"Unknown Class Group instance '{instance}'. "
            f"Supported presets: {sorted(_NAMED_CLASS_GROUP_INSTANCES.keys())}."
        )

    # Apply explicit overrides
    if defining_polynomial is not None:
        spec["defining_polynomial"] = [int(c) for c in defining_polynomial]
    if field_discriminant is not None:
        spec["field_discriminant"] = int(field_discriminant)
    if field_degree is not None:
        spec["field_degree"] = int(field_degree)
    if relation_matrix is not None:
        spec["relation_matrix"] = [[int(v) for v in row] for row in relation_matrix]
    if expected_invariant_factors is not None:
        spec["expected_invariant_factors"] = [int(v) for v in expected_invariant_factors]
        spec["expected_class_number"] = int(math.prod(spec["expected_invariant_factors"])) if spec["expected_invariant_factors"] else 1
    if factor_base_norms is not None:
        spec["factor_base_norms"] = [int(p) for p in factor_base_norms]

    # Normalize derived invariants
    if "defining_polynomial" in spec and "field_degree" not in spec:
        deg, r1, r2, r = _infer_signature_from_polynomial(spec["defining_polynomial"])
        spec["field_degree"] = deg
        spec["r1"] = r1
        spec["r2"] = r2
        spec["unit_rank"] = r

    deg = int(spec.get("field_degree", 2))
    r1 = int(spec.get("r1", 0))
    r2 = int(spec.get("r2", deg // 2))
    r = int(spec.get("unit_rank", max(0, r1 + r2 - 1)))
    spec["field_degree"] = deg
    spec["r1"] = r1
    spec["r2"] = r2
    spec["unit_rank"] = r

    if "log2_discriminant" not in spec:
        if "field_discriminant" in spec:
            spec["log2_discriminant"] = max(2.0, math.log2(max(2, abs(int(spec["field_discriminant"])))))
        elif "cyclotomic_conductor_m" in spec:
            spec["log2_discriminant"] = _cyclotomic_discriminant_log2(int(spec["cyclotomic_conductor_m"]))
        else:
            spec["log2_discriminant"] = float(bit_length_n or 32)
    if bit_length_n is not None:
        spec["bit_length_n"] = int(bit_length_n)
        spec["log2_discriminant"] = max(float(spec["log2_discriminant"]), float(bit_length_n))
    else:
        spec["bit_length_n"] = int(spec.get("bit_length_n", max(4, int(math.ceil(float(spec["log2_discriminant"]))))))

    spec["problem_type"] = str(problem_type or spec.get("default_problem_type", "imaginary_quadratic_class_group"))
    spec["label"] = str(spec["canonical_name"])
    spec.setdefault("parametric_only", False)
    spec.setdefault("torsion_order", 2)

    # Minkowski bound M_K = (d! / d^d) * (4/pi)^{r2} * sqrt(|Delta_K|)
    # Compute log2(M_K) stably even for cryptographic discriminants
    log2_minkowski = (
        math.lgamma(deg + 1) / math.log(2.0)
        - deg * math.log2(max(1, deg))
        + r2 * math.log2(4.0 / math.pi)
        + 0.5 * float(spec["log2_discriminant"])
    )
    spec["log2_minkowski_bound"] = max(0.0, log2_minkowski)
    # Bach GRH bound B_GRH = 12 * (ln |Delta_K|)^2
    ln_disc = float(spec["log2_discriminant"]) * math.log(2.0)
    spec["bach_grh_bound"] = max(2.0, 12.0 * (ln_disc ** 2))
    # Estimated factor base size under GRH ~ B_GRH / ln(B_GRH)
    b_grh = spec["bach_grh_bound"]
    spec["estimated_factor_base_size"] = max(
        len(spec.get("factor_base_norms", [])),
        max(1, int(round(b_grh / max(1.0, math.log(b_grh))))),
    )
    if "field_discriminant" in spec and int(spec["field_discriminant"]) < 0 and deg == 2:
        t_primes = _distinct_prime_factors_count(int(spec["field_discriminant"]))
        spec["genus_2_rank"] = max(0, t_primes - 1)
    return spec


@dataclass
class ClassGroupParams:
    """Typed problem parameters for *Class Group* (`class_group`)."""

    instance: str | int = "iq_disc_neg23_h3"
    problem_type: ClassGroupProblemType | None = None
    defining_polynomial: tuple[int, ...] | None = None
    field_discriminant: int | None = None
    bit_length_n: int | None = None
    field_degree: int | None = None
    cyclotomic_conductor_m: int | None = None
    relation_matrix: tuple[tuple[int, ...], ...] | None = None
    expected_invariant_factors: tuple[int, ...] | None = None
    factor_base_norms: tuple[int, ...] | None = None
    generator_index: int = 1
    evaluation_angle: float | sp.Basic | None = None
    num_ctrl_qubits: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ClassGroupParams":
        d = dict(data or {})
        poly = d.get("defining_polynomial")
        rmat = d.get("relation_matrix")
        invf = d.get("expected_invariant_factors")
        fbn = d.get("factor_base_norms")
        return cls(
            instance=d.get("instance", "iq_disc_neg23_h3"),
            problem_type=d.get("problem_type"),
            defining_polynomial=tuple(int(c) for c in poly) if poly is not None else None,
            field_discriminant=int(d["field_discriminant"]) if d.get("field_discriminant") is not None else None,
            bit_length_n=int(d["bit_length_n"]) if d.get("bit_length_n") is not None else None,
            field_degree=int(d["field_degree"]) if d.get("field_degree") is not None else None,
            cyclotomic_conductor_m=(
                int(d["cyclotomic_conductor_m"]) if d.get("cyclotomic_conductor_m") is not None else None
            ),
            relation_matrix=tuple(tuple(int(v) for v in row) for row in rmat) if rmat is not None else None,
            expected_invariant_factors=tuple(int(v) for v in invf) if invf is not None else None,
            factor_base_norms=tuple(int(v) for v in fbn) if fbn is not None else None,
            generator_index=int(d.get("generator_index", 1)),
            evaluation_angle=d.get("evaluation_angle"),
            num_ctrl_qubits=int(d.get("num_ctrl_qubits", 0)),
        )


@dataclass
class ClassGroupHyperparams:
    """Typed algorithmic & synthesis hyperparameters for *Class Group* (`class_group`)."""

    method: ClassGroupSynthesisMethod = "auto"
    num_phase_qubits: int = 3
    qft_precision_qubits: int = 3
    target_error: float = 1e-3
    error_budget: float = 1e-3
    symbolic_parameters: bool = False
    include_noncyclic_second_register: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ClassGroupHyperparams":
        d = dict(data or {})
        err = max(1e-12, float(d.get("error_budget", d.get("target_error", 1e-3))))
        return cls(
            method=str(d.get("method", "auto")),  # type: ignore[arg-type]
            num_phase_qubits=max(1, int(d.get("num_phase_qubits", 3))),
            qft_precision_qubits=max(2, int(d.get("qft_precision_qubits", 3))),
            target_error=err,
            error_budget=err,
            symbolic_parameters=bool(d.get("symbolic_parameters", False)),
            include_noncyclic_second_register=bool(d.get("include_noncyclic_second_register", True)),
        )


def estimate_class_group_complexity_profile(
    resolved: dict[str, Any],
    *,
    method: str = "auto",
    target_error: float = 1e-3,
) -> dict[str, Any]:
    """Compute asymptotic and concrete logical complexity profiles comparing quantum
    polynomial-time algorithms (`Hallgren [50]`, `Biasse–Song [329]`, `Schmidt–Vollmer [116]`)
    against classical subexponential $L_{|\\Delta_K|}[1/2, c]$ index-calculus / Hafner–McCurley
    and $\\widetilde{\\mathcal{O}}(|\\Delta_K|^{1/4})$ baby-step giant-step algorithms.
    """
    deg = max(2, int(resolved.get("field_degree", 2)))
    r = max(0, int(resolved.get("unit_rank", 0)))
    n_bits = max(4, int(resolved.get("bit_length_n", 16)))
    log2_disc = max(4.0, float(resolved.get("log2_discriminant", n_bits)))
    ln_disc = log2_disc * math.log(2.0)
    ln_ln_disc = max(1.0, math.log(max(math.e, ln_disc)))

    # Classical subexponential L_{|Delta_K|}[1/2, sqrt(2)] (Hafner-McCurley / Buchmann)
    c_subexp = math.sqrt(2.0) if deg == 2 else math.sqrt(2.0 + 0.5 * math.log(deg))
    log2_classical_subexp = (c_subexp * math.sqrt(ln_disc * ln_ln_disc)) / math.log(2.0)
    # Classical deterministic/BSGS O(|Delta_K|^{1/4}) for quadratic / O(|Delta_K|^{1/2}) general
    log2_classical_bsgs = 0.25 * log2_disc if deg == 2 else 0.5 * log2_disc

    # Quantum complexity:
    # Hallgren [50] constant-degree: poly(log |Delta_K|), exponential in d (2^{O(d^2)})
    # Biasse & Song [329] arbitrary-degree: poly(d, log |Delta_K|)
    eps_inv_log = max(1.0, math.log2(1.0 / max(1e-12, target_error)))
    if method in ("biasse_song_s_unit_class_group_hsp",) or (method == "auto" and deg >= 4):
        quantum_regime = "arbitrary_degree_poly_d_log_disc_biasse_song_329"
        # Logical qubits: O(d * log |Delta_K| + s * log(s))
        logical_qubits = int(max(12, round(3.5 * deg * log2_disc + 24.0 * eps_inv_log)))
        # Toffoli count: ~ O(d^3 * (log |Delta_K|)^3 * log(1/eps))
        toffoli_count = int(max(100, round(45.0 * (deg ** 3) * (log2_disc ** 2.5) * eps_inv_log)))
    elif method == "schmidt_vollmer_class_group_hsp":
        quantum_regime = "constant_degree_coarse_voronoi_schmidt_vollmer_116"
        logical_qubits = int(max(10, round((2.2 * deg + 1.5 * max(1, r)) * log2_disc + 12.0 * eps_inv_log)))
        toffoli_count = int(max(80, round(32.0 * (deg ** 2.5) * (log2_disc ** 3.0) * eps_inv_log)))
    elif method == "compiled_dyadic_class_group_circuit":
        quantum_regime = "zero_toffoli_dyadic_class_group_fourier"
        logical_qubits = max(2, min(8, int(math.ceil(math.log2(max(2, int(resolved.get("expected_class_number", 4))))))))
        toffoli_count = 0
    elif method == "semiclassical_class_interferometer":
        quantum_regime = "semiclassical_2q_differentiable_class_interferometer"
        logical_qubits = 2
        toffoli_count = 0
    elif method == "dqc1_class_group_trace_witness":
        quantum_regime = "dqc1_one_clean_qubit_class_trace"
        logical_qubits = max(2, 1 + min(4, int(math.ceil(math.log2(max(2, int(resolved.get("expected_class_number", 4))))))))
        toffoli_count = int(max(4, 6 * logical_qubits))
    else:
        quantum_regime = "constant_degree_poly_log_disc_hallgren_50"
        deg_factor = 1.0 if deg <= 3 else (2.0 ** min(16, deg - 3))
        logical_qubits = int(max(10, round(3.0 * deg * log2_disc + 16.0 * eps_inv_log)))
        toffoli_count = int(max(80, round(28.0 * deg_factor * (log2_disc ** 3.0) * eps_inv_log)))

    log2_quantum_ops = math.log2(max(2.0, float(toffoli_count)))
    speedup_log2 = max(0.0, log2_classical_subexp - log2_quantum_ops)

    return {
        "algorithm_slug": ALGO_SLUG,
        "field_degree": deg,
        "unit_rank": r,
        "bit_length_n": n_bits,
        "log2_discriminant": log2_disc,
        "quantum_regime": quantum_regime,
        "speedup_class": "Superpolynomial",
        "estimated_logical_qubits": logical_qubits,
        "estimated_toffoli_count": toffoli_count,
        "estimated_t_count": 4 * toffoli_count,
        "log2_quantum_ops": log2_quantum_ops,
        "log2_classical_subexponential_l_half": log2_classical_subexp,
        "log2_classical_bsgs": log2_classical_bsgs,
        "log2_superpolynomial_advantage": speedup_log2,
        "references": [
            "Hallgren (STOC '05) [Zoo #50]: poly(log |Delta_K|) constant-degree class group HSP",
            "Biasse & Song (SODA '16) [Zoo #329]: poly(d, log |Delta_K|) arbitrary-degree S-unit class group HSP",
            "Schmidt & Vollmer (STOC '05) [Zoo #116]: low-qubit coarse-partitioned Voronoi class group HSP",
            "Eisentrager, Hallgren, Kitaev & Song (STOC '14) [Zoo #213]: continuous-R^r Strided-Gaussian HSP",
        ],
    }


def analyze_class_group(
    instance: str | int = "iq_disc_neg23_h3",
    *,
    problem_type: ClassGroupProblemType | None = None,
    method: ClassGroupSynthesisMethod = "auto",
    defining_polynomial: Sequence[int] | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    relation_matrix: Sequence[Sequence[int]] | None = None,
    target_error: float = 1e-3,
) -> dict[str, Any]:
    """Scalable algebraic-number-theoretic analyzer for *Class Group* (`class_group`).

    Returns exact ideal class group invariants (reduced binary quadratic forms, Gauss
    composition structure, Smith Normal Form invariant factors, class number $h_K$,
    genus $2$-rank, Minkowski/Bach bounds) for tractable instances, and full asymptotic
    complexity / QRE profiles for arbitrary-degree and cryptographic-scale instances
    (e.g., 2048-bit VDF class groups or degree-16+ number fields) without allocating
    exponential statevectors.
    """
    from tqg.algorithms.algebraic_number_theoretic.class_group.common import (
        evaluate_class_group_exact,
    )

    resolved = resolve_class_group_specification(
        instance,
        problem_type=problem_type,
        defining_polynomial=defining_polynomial,
        field_discriminant=field_discriminant,
        bit_length_n=bit_length_n,
        field_degree=field_degree,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        relation_matrix=relation_matrix,
    )
    complexity = estimate_class_group_complexity_profile(
        resolved,
        method=method,
        target_error=target_error,
    )
    exact_info: dict[str, Any] | None = None
    if not resolved.get("parametric_only", False):
        exact_info = evaluate_class_group_exact(resolved)
    return {
        "algorithm": ALGO_SLUG,
        "canonical_name": resolved["canonical_name"],
        "field_family": resolved["field_family"],
        "problem_type": resolved["problem_type"],
        "field_degree": resolved["field_degree"],
        "signature": (resolved["r1"], resolved["r2"]),
        "unit_rank": resolved["unit_rank"],
        "field_discriminant": resolved.get("field_discriminant"),
        "log2_discriminant": resolved["log2_discriminant"],
        "log2_minkowski_bound": resolved["log2_minkowski_bound"],
        "bach_grh_bound": resolved["bach_grh_bound"],
        "estimated_factor_base_size": resolved["estimated_factor_base_size"],
        "parametric_only": bool(resolved.get("parametric_only", False)),
        "exact_invariants": exact_info,
        "complexity_profile": complexity,
    }
