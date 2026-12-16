"""Typed problem parameters, hyperparameters, lattice & error-profile builders,
complexity profiles, and mathematical analyzer for *Lattice Problems by Filtering*
(`lattice_problems_by_filtering` / `lattice_filtering`).

Synthesizes all average-case and worst-case quantum lattice paradigms in the Quantum
Algorithm Zoo entry *Lattice Problems by Filtering* (`#lattice_filtering`) and its
cited references:
1. **Gram–Schmidt Quantum Filtering for $\\mathsf{S|LWE\\rangle}$ & $\\mathsf{C|LWE\\rangle}$**
   $U_y = \\sum_{j=0}^{q-1} |j\\rangle\\langle \\alpha_{y, j}|$ with $|\alpha_{y,j}\\rangle = \\widetilde{\\mathrm{GS}}(|\\psi_{y+j}\\rangle)$,
   achieving zero-false-positive candidate elimination and exact linear equation recovery
   $(\\mathbf{u}^T A)_i \\equiv y_i + q - 1 \\pmod q$ when $\\eta = \\min_{z \\in \\mathbb{Z}_q} |\\widehat{f}(z)| > 0$
   (bounded-uniform $[-B, B]$ with $\\gcd(2B+1, q)=1$ and discrete Laplace profiles) in
   $m = \\Omega(n q / \\eta^2)$ quantum samples [Chen, Liu & Zhandry, EUROCRYPT 2022 [498], `arXiv:2108.11015`].
2. **Rank-Deficient ($r = 2B+1 = q - c$) Polynomial Filtering & Arora–Ge Reduction**
   filtering $2B = q - c - 1$ residues per measurement on dual bounded-uniform amplitudes
   $\\widehat{f}$ with $\\|\\mathrm{GS}(|\\psi_{y+2B}\\rangle)\\|_2 \\ge \\frac{q}{(2B+1)^{3/2} 2^c}$, reducing to degree-$(c+1)$
   Arora–Ge polynomial systems in $m = \\Omega((q-c)^3 n^{c+1} q \\log q)$ [Chen, Liu & Zhandry [498]; Arora & Ge 2011].
3. **Short Integer Solution ($\\mathrm{SIS}^\\infty_{n, m, q, \\beta}$ & Binary $\\mathbb{F}_3$-$\\mathrm{SIS}$) via Primal–Dual $\\mathrm{QFT}_q^{\\otimes m}$**
   mapping $\\mathsf{C|LWE\\rangle}$ dual superpositions $\\sum_{\\mathbf{u}, \\mathbf{e}} \\widehat{f}(\\mathbf{e})|\\mathbf{u}^T A + \\mathbf{e}\\rangle$
   under $(\\mathrm{QFT}_q^\\dagger)^{\\otimes m}$ directly onto short primal kernel vectors $\\Lambda_q^\\perp(A) \\cap [-\\beta, \\beta]^m$,
   together with coherent secret uncomputation $\\sum_{\\mathbf{u}} |\\phi_{\\mathbf{u}}\\rangle|\\mathbf{u}\\rangle \\mapsto \\sum_{\\mathbf{u}} |\\phi_{\\mathbf{u}}\\rangle|\\mathbf{0}\\rangle$
   and single-shot $1 - \\frac{1}{2\\beta+1}$ Householder rejection [Chen, Liu & Zhandry [498]; Regev, FOCS 2002 [78]].
4. **Extrapolated Dihedral Coset Problem ($\\mathrm{EDCP}_{n, m, q, D} \\to \\mathsf{S|LWE\\rangle}$)**
   applying $\\mathrm{QFT}_q \\otimes \\mathrm{QFT}_q^{\\otimes n}$ to $\\sum_{j \\in \\mathbb{Z}_q} D(j)|j\\rangle|\\mathbf{x} + j\\mathbf{s}\\rangle$
   and solving the resulting dual $\\mathsf{S|LWE\\rangle}$ states via Gram–Schmidt filtering [Chen, Liu & Zhandry [498]].
5. **Primal–Dual Lattice QFT Reductions & Bounded Distance Decoding / $\\mathrm{coGAPSVP}$ Coset Overlap**
   comparing $|\\psi_{\\mathcal{L}}\\rangle$ and $|\\psi_{\\mathcal{L}+\\mathbf{t}}\\rangle$ via Aharonov–Ta-Shma coset-shift
   interferometry and Regev's dual-lattice $\\mathrm{QFT}_q^{\\otimes n}$ phase-kickback witness
   $\\sum_{\\mathbf{y} \\in \\mathcal{L}^*} |\\widehat{\\psi}_{\\mathcal{L}}(\\mathbf{y})|^2 \\cos(2\\pi \\langle \\mathbf{y}, \\mathbf{t}\\rangle / q)$
   [Regev, FOCS 2002 [78]; Aharonov & Ta-Shma, STOC 2003 [5]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import numpy as np
import sympy as sp

ALGO_SLUG = "lattice_problems_by_filtering"

LatticeFilteringProblemType = Literal[
    "slwe_linear_filtering",
    "slwe_polynomial_filtering",
    "sis_infty_duality",
    "clwe_uncomputation",
    "edcp_coset_filtering",
    "bdd_coset_overlap",
]

ErrorProfileType = Literal[
    "bounded_uniform",
    "dual_bounded_uniform",
    "binary_01",
    "dual_binary_01",
    "laplace",
    "discrete_gaussian",
    "edcp_truncated_uniform",
]

LatticeFilteringMethod = Literal[
    "auto",
    "gram_schmidt_slwe_filter",
    "householder_single_shot_filter",
    "fourier_diagonal_filter",
    "primal_dual_qft_sis",
    "coherent_secret_uncompute",
    "edcp_qft_filter",
    "aharonov_tashma_coset_swap",
    "regev_dual_phase_interferometer",
    "dyadic_qubit_clifford_filter",
    "filtered_outcome_qae",
]


_NAMED_LATTICE_FILTERING_INSTANCES: dict[str, dict[str, Any]] = {
    # 1. CLZ22 Corollary solvingLWEstate_Buniform: gcd(2B+1, q) = gcd(3, 5) = 1 -> full DFT rank = 5!
    "clz_slwe_uniform_q5_b1": {
        "canonical_name": "clz_slwe_bounded_uniform_n2_q5_b1",
        "problem_type": "slwe_linear_filtering",
        "dimension_n": 2,
        "num_samples_m": 1,
        "modulus_q": 5,
        "bound_b": 1,
        "error_profile": "bounded_uniform",
        "secret_s": (2, 3),
        "sample_vector_a": (1, 2),  # <a, s> mod 5 = (2 + 6) mod 5 = 3
        "filter_shift_y": 4,        # y + (q - 1) mod 5 = (4 + 4) mod 5 = 3 == <a, s> mod 5!
    },
    # 2. CLZ22 Discrete Laplace S|LWE>: non-vanishing positive DFT over Z_7
    "clz_slwe_laplace_q7": {
        "canonical_name": "clz_slwe_discrete_laplace_n2_q7",
        "problem_type": "slwe_linear_filtering",
        "dimension_n": 2,
        "num_samples_m": 1,
        "modulus_q": 7,
        "bound_b": 2,
        "laplace_scale": 1.25,
        "error_profile": "laplace",
        "secret_s": (4, 1),
        "sample_vector_a": (2, 3),  # <a, s> mod 7 = 11 mod 7 = 4
        "filter_shift_y": 5,        # y + 6 mod 7 = 4 == <a, s> mod 7!
    },
    # 3. CLZ22 Dyadic q=4 Laplace S|LWE> (power-of-two modulus -> exact 2-qubit register, zero padding!)
    "clz_slwe_laplace_dyadic_q4": {
        "canonical_name": "clz_slwe_discrete_laplace_dyadic_n2_q4",
        "problem_type": "slwe_linear_filtering",
        "dimension_n": 2,
        "num_samples_m": 1,
        "modulus_q": 4,
        "bound_b": 1,
        "laplace_scale": 1.1,
        "error_profile": "laplace",
        "secret_s": (1, 2),
        "sample_vector_a": (1, 1),  # <a, s> mod 4 = 3
        "filter_shift_y": 0,        # y + 3 mod 4 = 3 == <a, s> mod 4!
    },
    # 4. CLZ22 Theorem theLWEstatementneeded & Lemma rank: dual bounded uniform over Z_5, rank = 2B+1 = 3, c = 2!
    "clz_slwe_poly_dual_q5_b1": {
        "canonical_name": "clz_slwe_dual_uniform_poly_filter_q5_b1_c2",
        "problem_type": "slwe_polynomial_filtering",
        "dimension_n": 2,
        "num_samples_m": 1,
        "modulus_q": 5,
        "bound_b": 1,
        "error_profile": "dual_bounded_uniform",
        "secret_s": (1, 3),
        "sample_vector_a": (2, 1),  # <a, s> mod 5 = 0
        "filter_shift_y": 3,        # y + 2B = 3 + 2 = 5 == 0 mod 5 -> outcome s=2B=2 fires!
    },
    # 5. CLZ22 Flagship Motivating Example: Binary SIS over F_3 (Az = 0 mod 3, z in {0, 1}^m \ {0})
    "clz_sis_binary_f3_m2": {
        "canonical_name": "clz_sis_binary_f3_n1_m2",
        "problem_type": "sis_infty_duality",
        "dimension_n": 1,
        "num_samples_m": 2,
        "modulus_q": 3,
        "bound_b": 1,
        "error_profile": "dual_binary_01",
        "matrix_a": [[1, 2]],  # z0 + 2*z1 = 0 mod 3 in {0,1}^2 -> z=(0,0) and nonzero z=(1,1)!
    },
    "clz_sis_binary_f3_m3": {
        "canonical_name": "clz_sis_binary_f3_n1_m3",
        "problem_type": "sis_infty_duality",
        "dimension_n": 1,
        "num_samples_m": 3,
        "modulus_q": 3,
        "bound_b": 1,
        "error_profile": "dual_binary_01",
        "matrix_a": [[1, 2, 1]],  # z0 + 2*z1 + z2 = 0 mod 3 in {0,1}^3 -> (0,0,0), (1,1,0), (0,1,1)!
    },
    # 6. CLZ22 Theorem SISwithpolymod / Lemma SIStoLWEstate: l_infty-SIS over Z_5 with beta = 1 < 5/2
    "clz_sis_infty_q5_b1": {
        "canonical_name": "clz_sis_infty_n1_m2_q5_b1",
        "problem_type": "sis_infty_duality",
        "dimension_n": 1,
        "num_samples_m": 2,
        "modulus_q": 5,
        "bound_b": 1,
        "error_profile": "dual_bounded_uniform",
        "matrix_a": [[1, 4]],  # z0 + 4*z1 = 0 mod 5 in {-1, 0, 1}^2 -> (0,0), (1,1), (4,4) == (-1,-1)!
    },
    # 7. CLZ22 Theorem LWEstateuncomputeu: Coherent secret uncomputation sum_u |phi_u>|u> -> |C|LWE>>|0>
    "clz_clwe_uncompute_q3": {
        "canonical_name": "clz_clwe_secret_uncomputation_n1_m2_q3",
        "problem_type": "clwe_uncomputation",
        "dimension_n": 1,
        "num_samples_m": 2,
        "modulus_q": 3,
        "bound_b": 1,
        "error_profile": "dual_binary_01",
        "matrix_a": [[1, 2]],
    },
    # 8. CLZ22 Definition EDCP & Theorem DCPwithpolymod: Extrapolated Dihedral Coset Problem -> S|LWE>
    "clz_edcp_q5_c2": {
        "canonical_name": "clz_edcp_truncated_uniform_n1_q5_c2",
        "problem_type": "edcp_coset_filtering",
        "dimension_n": 1,
        "num_samples_m": 1,
        "modulus_q": 5,
        "bound_b": 1,
        "edcp_gap_c": 2,  # D uniform on [0, q-c) = {0, 1, 2}
        "error_profile": "edcp_truncated_uniform",
        "secret_s": (3,),
        "coset_offset_x": (2,),
        "filter_shift_y": 1,
    },
    # 9. Regev [78] & Aharonov-Ta-Shma [5] Primal-Dual Lattice QFT & BDD Coset Overlap
    "regev_bdd_dyadic_q4_in_lattice": {
        "canonical_name": "regev_aharonov_tashma_bdd_1d_q4_in_lattice",
        "problem_type": "bdd_coset_overlap",
        "dimension_n": 1,
        "num_samples_m": 1,
        "modulus_q": 4,
        "gaussian_width": 1.15,
        "error_profile": "discrete_gaussian",
        "lattice_basis": [[2]],  # L = {0, 2} subset Z_4
        "target_t": (2,),        # t in L -> exact coset overlap = +1.0!
    },
    "regev_bdd_dyadic_q4_far_coset": {
        "canonical_name": "regev_aharonov_tashma_bdd_1d_q4_far_coset",
        "problem_type": "bdd_coset_overlap",
        "dimension_n": 1,
        "num_samples_m": 1,
        "modulus_q": 4,
        "gaussian_width": 1.15,
        "error_profile": "discrete_gaussian",
        "lattice_basis": [[2]],  # L = {0, 2} subset Z_4
        "target_t": (1,),        # dist(t, L) = 1 (deep hole!) -> strongly suppressed coset overlap!
    },
    "aharonov_tashma_bdd_2d_q4": {
        "canonical_name": "aharonov_tashma_checkerboard_d2_q4",
        "problem_type": "bdd_coset_overlap",
        "dimension_n": 2,
        "num_samples_m": 1,
        "modulus_q": 4,
        "gaussian_width": 1.2,
        "error_profile": "discrete_gaussian",
        "lattice_basis": [[2, 0], [1, 1]],  # D_2 checkerboard mod 4: z0 + z1 = 0 mod 2 (8 points in Z_4^2)
        "target_t": (1, 0),                 # odd-parity coset t not in L!
    },
    # 10. High-Scale Analytical Cryptographic-Parameter Instances (no dense q^m allocation!)
    "clz_sis_polymod_n128_q257": {
        "canonical_name": "clz_sis_infty_polymod_n128_q257_c2",
        "problem_type": "sis_infty_duality",
        "dimension_n": 128,
        "num_samples_m": 4096,
        "modulus_q": 257,
        "bound_b": 127,  # 2B + 1 = 255 = q - 2 (c = 2 constant gap!)
        "error_profile": "dual_bounded_uniform",
    },
    "clz_slwe_laplace_n256_q521": {
        "canonical_name": "clz_slwe_laplace_n256_q521",
        "problem_type": "slwe_linear_filtering",
        "dimension_n": 256,
        "num_samples_m": 8192,
        "modulus_q": 521,
        "bound_b": 64,
        "laplace_scale": 16.0,
        "error_profile": "laplace",
    },
}


def _sympify_angle_safe(s: str) -> sp.Basic:
    clean = s.strip()
    if clean.isidentifier():
        return sp.Symbol(clean, real=True)
    toks = set(re.findall(r"[A-Za-z_]\w*", clean))
    reserved = {"sin", "cos", "tan", "exp", "log", "sqrt", "pi", "E", "I"}
    loc = {t: sp.Symbol(t, real=True) for t in toks if t not in reserved}
    return sp.sympify(clean, locals=loc)


def _is_power_of_two(x: int) -> bool:
    return x >= 2 and (x & (x - 1)) == 0


def resolve_lattice_filtering_specification(
    instance: Any = "clz_slwe_uniform_q5_b1",
    *,
    problem_type: str | None = None,
    dimension_n: int | None = None,
    num_samples_m: int | None = None,
    modulus_q: int | None = None,
    bound_b: int | None = None,
    error_profile: str | None = None,
    laplace_scale: float | None = None,
    gaussian_width: float | None = None,
    edcp_gap_c: int | None = None,
    matrix_a: Any = None,
    lattice_basis: Any = None,
    secret_s: Any = None,
    sample_vector_a: Any = None,
    target_t: Any = None,
    coset_offset_x: Any = None,
    filter_shift_y: int | None = None,
) -> dict[str, Any]:
    """Normalize named presets, parametric strings (`slwe_n<N>_q<Q>_b<B>`, `sis_infty_n<N>_m<M>_q<Q>_b<B>`,
    `edcp_n<N>_q<Q>`, `bdd_lattice_n<N>_q<Q>`), or custom matrices/vectors into a canonical descriptor.
    """
    base: dict[str, Any] = {}

    if isinstance(instance, dict):
        base = dict(instance)
    elif instance is not None:
        key = str(instance).lower().strip()
        if key in _NAMED_LATTICE_FILTERING_INSTANCES:
            base = dict(_NAMED_LATTICE_FILTERING_INSTANCES[key])
        else:
            m_slwe = re.match(r"^slwe_n(\d+)_q(\d+)(?:_b(\d+))?$", key)
            m_sis = re.match(r"^sis_infty_n(\d+)_m(\d+)_q(\d+)(?:_b(\d+))?$", key)
            m_edcp = re.match(r"^edcp_n(\d+)_q(\d+)(?:_c(\d+))?$", key)
            m_bdd = re.match(r"^bdd_lattice_n(\d+)_q(\d+)$", key)
            if m_slwe:
                n_v = max(1, int(m_slwe.group(1)))
                q_v = max(3, int(m_slwe.group(2)))
                b_v = int(m_slwe.group(3)) if m_slwe.group(3) else max(1, (q_v - 3) // 2)
                ep_def = "bounded_uniform" if math.gcd(2 * b_v + 1, q_v) == 1 else "laplace"
                base = {
                    "canonical_name": key,
                    "problem_type": "slwe_linear_filtering",
                    "dimension_n": n_v,
                    "num_samples_m": 1,
                    "modulus_q": q_v,
                    "bound_b": min(b_v, (q_v - 1) // 2),
                    "error_profile": ep_def,
                }
            elif m_sis:
                n_v = max(1, int(m_sis.group(1)))
                m_v = max(2, int(m_sis.group(2)))
                q_v = max(3, int(m_sis.group(3)))
                b_v = int(m_sis.group(4)) if m_sis.group(4) else max(1, (q_v - 2) // 2)
                base = {
                    "canonical_name": key,
                    "problem_type": "sis_infty_duality",
                    "dimension_n": n_v,
                    "num_samples_m": m_v,
                    "modulus_q": q_v,
                    "bound_b": min(b_v, max(1, (q_v - 1) // 2)),
                    "error_profile": "dual_binary_01" if q_v == 3 else "dual_bounded_uniform",
                }
            elif m_edcp:
                n_v = max(1, int(m_edcp.group(1)))
                q_v = max(3, int(m_edcp.group(2)))
                c_v = int(m_edcp.group(3)) if m_edcp.group(3) else 1
                base = {
                    "canonical_name": key,
                    "problem_type": "edcp_coset_filtering",
                    "dimension_n": n_v,
                    "num_samples_m": 1,
                    "modulus_q": q_v,
                    "edcp_gap_c": min(max(1, c_v), q_v - 2),
                    "error_profile": "edcp_truncated_uniform",
                }
            elif m_bdd:
                n_v = max(1, int(m_bdd.group(1)))
                q_v = max(2, int(m_bdd.group(2)))
                base = {
                    "canonical_name": key,
                    "problem_type": "bdd_coset_overlap",
                    "dimension_n": n_v,
                    "num_samples_m": 1,
                    "modulus_q": q_v,
                    "gaussian_width": 1.2,
                    "error_profile": "discrete_gaussian",
                }
            else:
                raise ValueError(
                    f"Unknown Lattice Problems by Filtering instance '{instance}'. "
                    f"Supported presets: {sorted(_NAMED_LATTICE_FILTERING_INSTANCES)}, "
                    f"parametric 'slwe_n<N>_q<Q>_b<B>', 'sis_infty_n<N>_m<M>_q<Q>_b<B>', "
                    f"'edcp_n<N>_q<Q>', 'bdd_lattice_n<N>_q<Q>', or custom matrix/lattice parameters."
                )

    pt_aliases: dict[str, LatticeFilteringProblemType] = {
        "slwe": "slwe_linear_filtering",
        "slwe_linear": "slwe_linear_filtering",
        "slwe_linear_filtering": "slwe_linear_filtering",
        "slwe_poly": "slwe_polynomial_filtering",
        "slwe_polynomial": "slwe_polynomial_filtering",
        "slwe_polynomial_filtering": "slwe_polynomial_filtering",
        "sis": "sis_infty_duality",
        "sis_infty": "sis_infty_duality",
        "sis_infty_duality": "sis_infty_duality",
        "clwe": "clwe_uncomputation",
        "clwe_uncomputation": "clwe_uncomputation",
        "edcp": "edcp_coset_filtering",
        "edcp_coset_filtering": "edcp_coset_filtering",
        "bdd": "bdd_coset_overlap",
        "bdd_coset_overlap": "bdd_coset_overlap",
        "cogapsvp": "bdd_coset_overlap",
    }
    raw_pt = problem_type or base.get("problem_type")
    if raw_pt is None:
        if lattice_basis is not None or target_t is not None:
            eff_pt: LatticeFilteringProblemType = "bdd_coset_overlap"
        elif matrix_a is not None:
            eff_pt = "sis_infty_duality"
        else:
            eff_pt = "slwe_linear_filtering"
    else:
        s_pt = str(raw_pt).lower().strip()
        if s_pt not in pt_aliases:
            raise ValueError(f"Unsupported problem_type '{raw_pt}'. Valid: {sorted(pt_aliases)}")
        eff_pt = pt_aliases[s_pt]

    q_val = int(modulus_q if modulus_q is not None else base.get("modulus_q", 5))
    if q_val < 2:
        raise ValueError(f"modulus_q must be >= 2, got {q_val}.")

    mat_a_raw = matrix_a if matrix_a is not None else base.get("matrix_a")
    lat_b_raw = lattice_basis if lattice_basis is not None else base.get("lattice_basis")

    if mat_a_raw is not None:
        a_arr = np.asarray(mat_a_raw, dtype=int) % q_val
        if a_arr.ndim == 1:
            a_arr = a_arr[None, :]
        n_val = int(dimension_n if dimension_n is not None else a_arr.shape[0])
        m_val = int(num_samples_m if num_samples_m is not None else a_arr.shape[1])
    elif lat_b_raw is not None:
        b_arr = np.asarray(lat_b_raw, dtype=int)
        if b_arr.ndim == 1:
            b_arr = b_arr[None, :]
        n_val = int(dimension_n if dimension_n is not None else b_arr.shape[1])
        m_val = int(num_samples_m if num_samples_m is not None else 1)
        a_arr = None
    else:
        a_arr = None
        b_arr = None
        n_val = int(dimension_n if dimension_n is not None else base.get("dimension_n", 2))
        m_val = int(num_samples_m if num_samples_m is not None else base.get("num_samples_m", 1))

    if lat_b_raw is not None:
        b_arr = np.asarray(lat_b_raw, dtype=int)
        if b_arr.ndim == 1:
            b_arr = b_arr[None, :]
    elif eff_pt == "bdd_coset_overlap" and n_val <= 16:
        b_arr = np.eye(n_val, dtype=int) * max(1, q_val // 2)
    else:
        b_arr = None

    def_b = max(1, (q_val - 2) // 2) if q_val >= 4 else 1
    b_bound = int(bound_b if bound_b is not None else base.get("bound_b", def_b))
    if b_bound < 0 or b_bound >= q_val:
        raise ValueError(f"bound_b must satisfy 0 <= bound_b < modulus_q ({q_val}), got {b_bound}.")

    ep_default_map: dict[str, str] = {
        "slwe_linear_filtering": "bounded_uniform" if math.gcd(2 * b_bound + 1, q_val) == 1 and (2 * b_bound + 1) < q_val else "laplace",
        "slwe_polynomial_filtering": "dual_binary_01" if q_val == 3 else "dual_bounded_uniform",
        "sis_infty_duality": "dual_binary_01" if q_val == 3 else "dual_bounded_uniform",
        "clwe_uncomputation": "dual_binary_01" if q_val == 3 else "dual_bounded_uniform",
        "edcp_coset_filtering": "edcp_truncated_uniform",
        "bdd_coset_overlap": "discrete_gaussian",
    }
    eff_ep = str(error_profile or base.get("error_profile") or ep_default_map[eff_pt]).lower().strip()
    allowed_ep = {
        "bounded_uniform",
        "dual_bounded_uniform",
        "binary_01",
        "dual_binary_01",
        "laplace",
        "discrete_gaussian",
        "edcp_truncated_uniform",
    }
    if eff_ep not in allowed_ep:
        raise ValueError(f"Unsupported error_profile '{eff_ep}'. Supported: {sorted(allowed_ep)}")

    lap_s = float(laplace_scale if laplace_scale is not None else base.get("laplace_scale", max(0.8, 0.25 * q_val)))
    gw = float(gaussian_width if gaussian_width is not None else base.get("gaussian_width", 1.15))
    c_edcp = int(edcp_gap_c if edcp_gap_c is not None else base.get("edcp_gap_c", max(1, q_val - (2 * b_bound + 1))))
    c_edcp = max(1, min(q_val - 1, c_edcp))

    sec_raw = secret_s if secret_s is not None else base.get("secret_s")
    if sec_raw is not None:
        s_vec = tuple(int(v) % q_val for v in sec_raw)
    elif n_val <= 64:
        s_vec = tuple((i + 1) % q_val for i in range(n_val))
    else:
        s_vec = ()

    vec_a_raw = sample_vector_a if sample_vector_a is not None else base.get("sample_vector_a")
    if vec_a_raw is not None:
        a_vec = tuple(int(v) % q_val for v in vec_a_raw)
    elif a_arr is not None and a_arr.shape[1] >= 1:
        a_vec = tuple(int(v) % q_val for v in a_arr[:, 0])
    elif n_val <= 64:
        a_vec = tuple(1 if i == 0 else (2 % q_val if i == 1 else 0) for i in range(n_val))
    else:
        a_vec = ()

    tgt_raw = target_t if target_t is not None else base.get("target_t")
    if tgt_raw is not None:
        t_vec = tuple(int(v) % q_val for v in (tgt_raw if isinstance(tgt_raw, (list, tuple, np.ndarray)) else [tgt_raw]))
    elif n_val <= 64:
        t_vec = tuple([1 % q_val] + [0] * (n_val - 1))
    else:
        t_vec = ()

    x_off_raw = coset_offset_x if coset_offset_x is not None else base.get("coset_offset_x")
    if x_off_raw is not None:
        x_off = tuple(int(v) % q_val for v in (x_off_raw if isinstance(x_off_raw, (list, tuple, np.ndarray)) else [x_off_raw]))
    elif n_val <= 64:
        x_off = tuple([0] * n_val)
    else:
        x_off = ()

    inner_x = int(sum(ai * si for ai, si in zip(a_vec, s_vec)) % q_val) if (a_vec and s_vec) else 0

    if filter_shift_y is not None:
        y_shift = int(filter_shift_y) % q_val
    elif "filter_shift_y" in base and base["filter_shift_y"] is not None:
        y_shift = int(base["filter_shift_y"]) % q_val
    else:
        # Default shift y aligns the decisive GSO vector r - 1 with hidden x = <a, s> mod q!
        if eff_ep in ("dual_bounded_uniform",):
            r_est = min(q_val, 2 * b_bound + 1)
        elif eff_ep in ("binary_01", "dual_binary_01"):
            r_est = min(q_val, 2)
        elif eff_ep == "edcp_truncated_uniform":
            r_est = max(1, q_val - c_edcp)
        else:
            r_est = q_val
        y_shift = (inner_x - (r_est - 1)) % q_val

    bits_per_mod = max(1, int(math.ceil(math.log2(q_val))))
    label = str(base.get("canonical_name") or f"{eff_pt}_n{n_val}_m{m_val}_q{q_val}")

    return {
        "label": label,
        "problem_type": eff_pt,
        "dimension_n": n_val,
        "num_samples_m": m_val,
        "modulus_q": q_val,
        "bits_per_modulus": bits_per_mod,
        "is_dyadic_modulus": _is_power_of_two(q_val),
        "bound_b": b_bound,
        "error_profile": eff_ep,
        "laplace_scale": lap_s,
        "gaussian_width": gw,
        "edcp_gap_c": c_edcp,
        "matrix_a": a_arr,
        "lattice_basis": b_arr,
        "secret_s": s_vec,
        "sample_vector_a": a_vec,
        "hidden_inner_product_x": inner_x,
        "target_t": t_vec,
        "coset_offset_x": x_off,
        "filter_shift_y": y_shift,
    }


@dataclass
class LatticeFilteringParams:
    """Mathematical problem-defining inputs for *Lattice Problems by Filtering*
    (`lattice_problems_by_filtering`).
    """

    instance: Any = "clz_slwe_uniform_q5_b1"
    problem_type: LatticeFilteringProblemType | None = None
    dimension_n: int | None = None
    num_samples_m: int | None = None
    modulus_q: int | None = None
    bound_b: int | None = None
    error_profile: ErrorProfileType | None = None
    laplace_scale: float | None = None
    gaussian_width: float | None = None
    edcp_gap_c: int | None = None
    matrix_a: Any = None
    lattice_basis: Any = None
    secret_s: Any = None
    sample_vector_a: Any = None
    target_t: Any = None
    coset_offset_x: Any = None
    filter_shift_y: int | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatticeFilteringParams:
        ang_raw = data.get("evaluation_angle")
        ang_parsed: float | sp.Basic | None = None
        if ang_raw is not None:
            if isinstance(ang_raw, (int, float)):
                ang_parsed = float(ang_raw)
            elif isinstance(ang_raw, sp.Basic):
                ang_parsed = float(ang_raw.evalf()) if not ang_raw.free_symbols else ang_raw
            else:
                ex = _sympify_angle_safe(str(ang_raw))
                ang_parsed = float(ex.evalf()) if not ex.free_symbols else ex

        quad_raw = str(data.get("quadrature", "real")).lower().strip()
        if quad_raw not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad_raw}'.")

        has_custom = any(
            data.get(k) is not None
            for k in ("matrix_a", "lattice_basis", "modulus_q", "dimension_n", "target_t")
        )
        inst_def = None if has_custom and "instance" not in data else data.get("instance", "clz_slwe_uniform_q5_b1")

        return cls(
            instance=inst_def,
            problem_type=data.get("problem_type"),
            dimension_n=int(data["dimension_n"]) if data.get("dimension_n") is not None else None,
            num_samples_m=int(data["num_samples_m"]) if data.get("num_samples_m") is not None else None,
            modulus_q=int(data["modulus_q"]) if data.get("modulus_q") is not None else None,
            bound_b=int(data["bound_b"]) if data.get("bound_b") is not None else None,
            error_profile=data.get("error_profile"),
            laplace_scale=float(data["laplace_scale"]) if data.get("laplace_scale") is not None else None,
            gaussian_width=float(data["gaussian_width"]) if data.get("gaussian_width") is not None else None,
            edcp_gap_c=int(data["edcp_gap_c"]) if data.get("edcp_gap_c") is not None else None,
            matrix_a=data.get("matrix_a"),
            lattice_basis=data.get("lattice_basis"),
            secret_s=data.get("secret_s"),
            sample_vector_a=data.get("sample_vector_a"),
            target_t=data.get("target_t"),
            coset_offset_x=data.get("coset_offset_x"),
            filter_shift_y=int(data["filter_shift_y"]) if data.get("filter_shift_y") is not None else None,
            evaluation_angle=ang_parsed,
            quadrature=quad_raw,  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class LatticeFilteringHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *Lattice Problems by Filtering*."""

    method: LatticeFilteringMethod = "auto"
    error_budget: float = 1e-4
    qae_ancillas: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LatticeFilteringHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "gram_schmidt_slwe_filter",
            "householder_single_shot_filter",
            "fourier_diagonal_filter",
            "primal_dual_qft_sis",
            "coherent_secret_uncompute",
            "edcp_qft_filter",
            "aharonov_tashma_coset_swap",
            "regev_dual_phase_interferometer",
            "dyadic_qubit_clifford_filter",
            "filtered_outcome_qae",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Lattice Filtering method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        qae_bits = data.get("qae_ancillas", data.get("qae_precision_bits"))
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            qae_ancillas=int(qae_bits) if qae_bits is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def estimate_lattice_filtering_complexity_profile(
    resolved: dict[str, Any],
    *,
    eta_min_dft: float | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compare classical BKZ / sieve / Arora–Ge complexity against CLZ22 quantum filtering & Regev QFT scaling."""
    n = int(resolved["dimension_n"])
    q = int(resolved["modulus_q"])
    b = int(resolved["bound_b"])
    pt = str(resolved["problem_type"])
    ep = str(resolved["error_profile"])
    eps = max(1e-9, float(error_budget))

    supp_size = 2 if "binary_01" in ep else min(q, 2 * b + 1)
    c_gap = max(0, q - supp_size)

    # Classical lattice sieving / BKZ heuristic exponent 0.292 * n and Arora-Ge n^{supp_size} linearization
    classical_sieve_log2_ops = float(0.292 * n)
    arora_ge_degree = supp_size
    arora_ge_log2_ops = float(supp_size * math.log2(max(2, n)) + 2.0 * math.log2(max(2, q)))

    if pt in ("sis_infty_duality", "slwe_polynomial_filtering", "clwe_uncomputation") or c_gap > 0 and "dual" in ep:
        c_eff = max(1, c_gap)
        log10_poly_m = (
            3.0 * math.log10(max(1, supp_size))
            + (c_eff + 1) * math.log10(max(2, n))
            + math.log10(max(2, q))
            + math.log10(max(1.0, math.log2(q)))
        )
        clz_samples = 10**18 if log10_poly_m >= 18.0 else int(math.ceil(10.0**log10_poly_m))
        const_mod_denom = max(0.05, 0.9 - 1.0 / max(2, supp_size))
        log10_const_q_m = (
            max(1, q - 1) * math.log10(max(2, n))
            + 2.0 * math.log10(max(2, q))
            + math.log10(max(1.0, math.log2(q)) / const_mod_denom)
        )
        clz_const_q_samples = 10**18 if log10_const_q_m >= 18.0 else int(math.ceil(10.0**log10_const_q_m))
        return {
            "complexity_regime": (
                "CLZ22 Polynomial-Time Quantum Filtering for Wide SIS^infty / Rank-Deficient C|LWE> "
                "[Chen, Liu & Zhandry, EUROCRYPT 2022, Zoo #498]"
            ),
            "classical_bkz_sieve_log2_ops": classical_sieve_log2_ops,
            "classical_arora_ge_unfiltered_degree": arora_ge_degree,
            "classical_arora_ge_log2_ops": arora_ge_log2_ops,
            "filtered_polynomial_degree": c_eff + 1,
            "clz22_polymod_quantum_samples_m": clz_samples,
            "clz22_constant_mod_quantum_samples_m": clz_const_q_samples,
            "post_quantum_crypto_safe_note": (
                "Applies to wide m = poly(n^{c+1}, q) / beta = (q - c)/2 regime; standard NIST PQC (ML-KEM / ML-DSA) unaffected."
            ),
        }

    if pt == "bdd_coset_overlap":
        return {
            "complexity_regime": (
                "Primal-Dual Lattice QFT & Coset Overlap Witness for BDD / coGAPSVP "
                "[Regev 2002, Zoo #78; Aharonov & Ta-Shma 2003, Zoo #5]"
            ),
            "classical_bkz_sieve_log2_ops": classical_sieve_log2_ops,
            "interferometer_shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
            "qae_coherent_queries_for_eps": int(math.ceil(math.pi / eps)),
            "dual_qft_gate_complexity_per_coord": int(max(1, math.ceil(math.log2(q))) ** 2),
        }

    # Full-rank S|LWE> or EDCP -> S|LWE>
    if eta_min_dft is not None and eta_min_dft > 1e-15:
        eta_est = float(eta_min_dft)
    elif ep == "bounded_uniform":
        # CLZ22 Corollary solvingLWEstate_Buniform: eta >= Omega(1 / (q^{3/2} sqrt(2B+1))) -> m = O(n q^4 (2B+1))
        eta_est = 1.0 / max(1.0, (q**1.5) * math.sqrt(max(1, 2 * b + 1)))
    else:
        # Discrete Laplace scale sigma: eta = min_z |f_hat(z)| = Theta(1 / (sigma^2 sqrt(q)))
        sig = max(1.0, float(resolved["laplace_scale"]))
        eta_est = 1.0 / max(1.0, sig * math.sqrt(q))

    clz_slwe_m = int(min(10**18, math.ceil(n * q / max(eta_est * eta_est, 1e-30))))
    return {
        "complexity_regime": (
            "CLZ22 Full-Rank Gram-Schmidt Quantum Filtering for S|LWE> / EDCP "
            "[Chen, Liu & Zhandry, EUROCRYPT 2022, Zoo #498]"
        ),
        "classical_bkz_sieve_log2_ops": classical_sieve_log2_ops,
        "classical_arora_ge_log2_ops": arora_ge_log2_ops,
        "eta_min_dft_estimate": float(eta_est),
        "clz22_quantum_samples_m": clz_slwe_m,
        "qae_coherent_queries_for_eps": int(math.ceil(math.pi / eps)),
    }


def analyze_lattice_filtering(
    instance: Any = "clz_slwe_uniform_q5_b1",
    *,
    problem_type: str | None = None,
    dimension_n: int | None = None,
    num_samples_m: int | None = None,
    modulus_q: int | None = None,
    bound_b: int | None = None,
    error_profile: str | None = None,
    laplace_scale: float | None = None,
    gaussian_width: float | None = None,
    edcp_gap_c: int | None = None,
    matrix_a: Any = None,
    lattice_basis: Any = None,
    secret_s: Any = None,
    sample_vector_a: Any = None,
    target_t: Any = None,
    coset_offset_x: Any = None,
    filter_shift_y: int | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive algebraic, Fourier-duality, Gram–Schmidt filtering, and complexity analyzer
    for *Lattice Problems by Filtering* (`lattice_problems_by_filtering`).

    - Computes exact error amplitude DFT spectra $\\{\\widehat{f}(z)\\}_{z \\in \\mathbb{Z}_q}$, subspace rank $r$,
      Normalized Gram–Schmidt Orthogonalization $U_y$, and verifies CLZ22's **zero-false-positive
      candidate elimination** and **GSO norm lower bounds** [Zoo #498].
    - Verifies exact **Parseval single-shot rejection** $\\mathbb{E}_{y}[\\Pr[s \\neq 0]] = 1 - \\sum_z |\\widehat{f}(z)|^4$
      ($= 1 - \\frac{1}{2\\beta+1}$ for dual bounded-uniform amplitudes).
    - Verifies **Regev / CLZ22 Primal–Dual $\\mathrm{QFT}_q^{\\otimes m}$ Lattice Reduction** mapping
      $\\mathsf{C|LWE\\rangle}$ superpositions onto exact $\\mathrm{SIS}^\\infty$ short kernel solutions
      $\\Lambda_q^\\perp(A) \\cap [-\\beta, \\beta]^m$ [Zoo #78, #498].
    - Verifies **Aharonov–Ta-Shma Coset Overlap & Poisson Summation**
      $\\langle \\psi_{\\mathcal{L}} | \\psi_{\\mathcal{L}+\\mathbf{t}}\\rangle = \\sum_{\\mathbf{y} \\in \\mathbb{Z}_q^n} |\\widehat{\\psi}_{\\mathcal{L}}(\\mathbf{y})|^2 \\omega_q^{\\langle \\mathbf{y}, \\mathbf{t}\\rangle}$ [Zoo #5].
    - Scales analytically to **$n = 100$–$10{,}000+$ lattice dimensions** and large moduli $q$ without
      allocating $q^m$ statevectors!
    """
    from tqg.algorithms.optimization_numerics_ml.lattice_filtering.common import (
        build_error_amplitude_profile,
        evaluate_bdd_coset_overlap_exact,
        gram_schmidt_filtering_unitary,
        verify_primal_dual_lattice_qft,
    )

    resolved = resolve_lattice_filtering_specification(
        instance,
        problem_type=problem_type,
        dimension_n=dimension_n,
        num_samples_m=num_samples_m,
        modulus_q=modulus_q,
        bound_b=bound_b,
        error_profile=error_profile,
        laplace_scale=laplace_scale,
        gaussian_width=gaussian_width,
        edcp_gap_c=edcp_gap_c,
        matrix_a=matrix_a,
        lattice_basis=lattice_basis,
        secret_s=secret_s,
        sample_vector_a=sample_vector_a,
        target_t=target_t,
        coset_offset_x=coset_offset_x,
        filter_shift_y=filter_shift_y,
    )

    n = int(resolved["dimension_n"])
    m = int(resolved["num_samples_m"])
    q = int(resolved["modulus_q"])
    b = int(resolved["bound_b"])
    pt = str(resolved["problem_type"])
    ep = str(resolved["error_profile"])

    # Large-scale analytical fast path when q > 256 or (SIS/BDD multi-register q^m > 4096)
    if q > 256 or (pt in ("sis_infty_duality", "clwe_uncomputation") and (q**m) > 4096) or (
        pt == "bdd_coset_overlap" and (q**n) > 4096
    ):
        eta_fast: float | None = None
        if q <= 2048 and pt in ("slwe_linear_filtering", "slwe_polynomial_filtering", "edcp_coset_filtering"):
            prof = build_error_amplitude_profile(
                q,
                error_profile=ep,
                bound_b=b,
                laplace_scale=resolved["laplace_scale"],
                gaussian_width=resolved["gaussian_width"],
                edcp_gap_c=resolved["edcp_gap_c"],
            )
            eta_fast = float(prof["eta_min_dft"])
        comp_hi = estimate_lattice_filtering_complexity_profile(resolved, eta_min_dft=eta_fast, error_budget=error_budget)
        return {
            "label": resolved["label"],
            "problem_type": pt,
            "dimension_n": n,
            "num_samples_m": m,
            "modulus_q": q,
            "bits_per_modulus": resolved["bits_per_modulus"],
            "bound_b": b,
            "error_profile": ep,
            "exact_available": False,
            "minkowski_lambda1_upper_bound": float(math.sqrt(n) * (q ** (max(0, m - n) / max(1, m)))),
            "complexity": comp_hi,
        }

    # Exact 1D error profile + Gram-Schmidt filtering diagnostics
    eff_ep_1d = "edcp_truncated_uniform" if pt == "edcp_coset_filtering" else ep
    prof_1d = build_error_amplitude_profile(
        q,
        error_profile=eff_ep_1d,
        bound_b=b,
        laplace_scale=resolved["laplace_scale"],
        gaussian_width=resolved["gaussian_width"],
        edcp_gap_c=resolved["edcp_gap_c"],
    )
    f_for_filter = prof_1d["dft_amplitudes"] if pt == "edcp_coset_filtering" else prof_1d["amplitudes"]
    gso_info = gram_schmidt_filtering_unitary(
        f_for_filter,
        shift_y=resolved["filter_shift_y"],
        hidden_x=resolved["hidden_inner_product_x"],
    )
    comp = estimate_lattice_filtering_complexity_profile(
        resolved, eta_min_dft=float(prof_1d["eta_min_dft"]), error_budget=error_budget
    )

    out: dict[str, Any] = {
        "label": resolved["label"],
        "problem_type": pt,
        "dimension_n": n,
        "num_samples_m": m,
        "modulus_q": q,
        "bits_per_modulus": resolved["bits_per_modulus"],
        "is_dyadic_modulus": resolved["is_dyadic_modulus"],
        "bound_b": b,
        "error_profile": ep,
        "exact_available": True,
        "dft_rank": int(prof_1d["dft_rank"]),
        "eta_min_dft": float(prof_1d["eta_min_dft"]),
        "gso_subspace_rank": int(gso_info["subspace_rank"]),
        "decisive_outcome_index": int(gso_info["decisive_outcome"]),
        "decisive_gso_norm": float(gso_info["decisive_gso_norm"]),
        "decisive_outcome_probability_at_aligned_x": float(gso_info["decisive_gso_norm"] ** 2),
        "zero_false_positive_verified": bool(gso_info["zero_false_positive_verified"]),
        "clz22_gso_norm_lower_bound_verified": bool(gso_info["clz22_norm_bound_verified"]),
        "householder_avg_rejection_prob": float(gso_info["householder_avg_rejection_prob"]),
        "complexity": comp,
    }

    if pt in ("sis_infty_duality", "clwe_uncomputation") and resolved["matrix_a"] is not None:
        supp_mode = "binary_01" if "binary_01" in ep else "symmetric"
        sis_info = verify_primal_dual_lattice_qft(
            resolved["matrix_a"], q, bound_b=b, support_mode=supp_mode
        )
        out["primal_dual_sis"] = sis_info
        out["primal_dual_qft_verified"] = bool(sis_info["primal_dual_qft_exact_match"])
        out["num_short_sis_solutions"] = int(sis_info["num_short_sis_solutions"])
        out["num_nonzero_short_sis_solutions"] = int(sis_info["num_nonzero_short_sis_solutions"])

    if pt == "bdd_coset_overlap" and resolved["lattice_basis"] is not None:
        bdd_info = evaluate_bdd_coset_overlap_exact(
            resolved["lattice_basis"],
            q,
            resolved["target_t"],
            gaussian_width=resolved["gaussian_width"],
        )
        out["bdd_coset_overlap"] = bdd_info
        out["poisson_fourier_duality_verified"] = bool(bdd_info["poisson_duality_verified"])

    return out
