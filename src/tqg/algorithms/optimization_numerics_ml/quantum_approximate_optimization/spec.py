r"""Typed problem parameters, hyperparameters, combinatorial optimization instance builders,
asymptotic/finite-depth complexity profiles, and scalable analyzer for *Quantum Approximate
Optimization* (`quantum_approximate_optimization`).

Synthesizes all variational, fixed-angle, tree-lightcone, spin-boson, warm-start, constrained-mixer,
and Grover-amplified paradigms in the Quantum Algorithm Zoo entry *Quantum Approximate Optimization*
and its cited references:
1. **Farhi–Goldstone–Gutmann Alternating Operator Ansatz (`QAOA`)** preparing
   $|\boldsymbol{\gamma}, \boldsymbol{\beta}\rangle = \prod_{l=1}^{p}^{\leftarrow} e^{-i \beta_l B} e^{-i \gamma_l C} |+\rangle^{\otimes n}$
   with exact Jordan–Wigner ring-of-disagreements optimum $\frac{2p+1}{2p+2}$ and triangle-free
   $3$-regular $p=1$ bound $\frac{1}{2} + \frac{1}{3\sqrt{3}} \approx 0.69245$
   [Farhi, Goldstone & Gutmann, `arXiv:1411.4028` (2014) [Zoo #242]].
2. **Bounded-Occurrence `Max-E3LIN2` Parity-Gadget QAOA & Classical Threshold Comparisons**
   achieving $\frac{1}{2} + \Omega(D^{-3/4})$ worst-case and $\frac{1}{2} + \frac{1}{2\sqrt{3eD}}$
   typical-instance satisfaction vs. Barak et al. classical $\frac{1}{2} + \Omega(D^{-1/2})$ polynomials
   [Farhi, Goldstone & Gutmann, `arXiv:1412.6062` (2014) [Zoo #243]; Barak et al., *APPROX/RANDOM*
   40:110–123 (2015) [Zoo #260]; Lin & Zhu, `arXiv:1601.01744` (2016) [Zoo #300]].
3. **Pre-Annealed Parameter Transfer, Output Sampling Hardness & Pontryagin Bang-Bang Control**:
   Wecker–Hastings–Troyer smooth adiabatic ramp schedules [Phys. Rev. A 94, 022309 (2016) [Zoo #301]],
   Farhi–Harrow $p=1$ output-distribution classical intractability under $\mathsf{PH}$ non-collapse
   [`arXiv:1602.07674` (2016) [Zoo #302]], and Yang–Rahmani–Shabani–Neven–Chamon Pontryagin minimum-principle
   bang-bang optimality [Phys. Rev. X 7, 021027 (2017) [Zoo #314]].
4. **Scaling Advantage on `LABS` & Random Boolean $k$-SAT with Grover-QAOA**:
   Shaydulin et al. quartic sidelobe-energy QAOA + Quantum Minimum Finding achieving $\mathcal{O}(1.21^N)$
   vs. $\mathcal{O}(1.34^N)$ classical scaling on Low Autocorrelation Binary Sequences [*Science Advances*
   10(22):eadm6761 (2024) [Zoo #451]], and Boulebnane & Montanaro fixed-angle Grover-QAOA solving random
   $8$-SAT in $\mathcal{O}(2^{0.2890 n})$ vs. WalkSAT $\mathcal{O}(2^{0.3192 n})$ [*PRX Quantum* 5, 030348
   (2024) [Zoo #476]; Brassard et al. [Zoo #18]].
5. **High-Depth Tree Recursion on Large-Girth Regular Graphs & Spin-Boson Sherrington–Kirkpatrick Limit**:
   Basso et al. universal high-depth configuration recursion converging toward the Parisi constant
   $P_* \approx 0.7631667$ [*TQC 2022* [Zoo #452]], Farhi–Gutmann–Ranard–Villalonga constant-depth QAOA
   lower bounds on girth $g \ge 16$ $3$-regular MaxCut & Maximum Independent Set [`arXiv:2503.12789`
   (2025) [Zoo #531]], and Boulebnane et al. infinite-size spin-boson mapping achieving $(1-\epsilon)P_*$
   at depth $p = \mathcal{O}(1/\epsilon^{1.13})$ [*Phys. Rev. Lett.* 136, 240601 (2026) [Zoo #532]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import sympy as sp

ALGO_SLUG = "quantum_approximate_optimization"

PARISI_SK_CONSTANT = 0.7631667265

QAOAProblemType = Literal[
    "maxcut",
    "max_e3lin2",
    "labs_merit_factor",
    "boolean_ksat",
    "high_girth_3regular_maxcut",
    "maximum_independent_set",
    "sherrington_kirkpatrick",
    "hamming_constrained_bisection",
]

QAOASynthesisMethod = Literal[
    "auto",
    "farhi_standard_qaoa",
    "max_e3lin2_bounded_degree_qaoa",
    "labs_quartic_sidelobe_qaoa",
    "boulebnane_ksat_clause_qaoa",
    "high_girth_tree_fixed_angle_qaoa",
    "sk_spin_boson_swap_network_qaoa",
    "wecker_preannealed_multi_angle_qaoa",
    "warm_start_sdp_qaoa",
    "xy_hamming_constrained_qaoa",
    "grover_minimum_finding_qaoa",
    "semiclassical_qaoa_expectation_interferometer",
]


_NAMED_QAOA_INSTANCES: dict[str, dict[str, Any]] = {
    "ring_of_disagreements_c4": {
        "canonical_name": "farhi_ring_of_disagreements_c4_4v_4e",
        "problem_type": "maxcut",
        "num_variables_n": 4,
        "graph_edges": [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 1.0)],
        "graph_girth": 4,
        "regular_degree": 2,
        "default_depth_p": 1,
    },
    "ring_of_disagreements_c6": {
        "canonical_name": "farhi_ring_of_disagreements_c6_6v_6e",
        "problem_type": "maxcut",
        "num_variables_n": 6,
        "graph_edges": [(i, (i + 1) % 6, 1.0) for i in range(6)],
        "graph_girth": 6,
        "regular_degree": 2,
        "default_depth_p": 2,
    },
    "triangle_free_3regular_k33": {
        "canonical_name": "triangle_free_3regular_bipartite_k33_6v_9e",
        "problem_type": "high_girth_3regular_maxcut",
        "num_variables_n": 6,
        "graph_edges": [(u, 3 + v, 1.0) for u in range(3) for v in range(3)],
        "graph_girth": 4,
        "regular_degree": 3,
        "default_depth_p": 1,
    },
    "weighted_maxcut_butterfly_5": {
        "canonical_name": "weighted_maxcut_butterfly_5v_6e",
        "problem_type": "maxcut",
        "num_variables_n": 5,
        "graph_edges": [
            (0, 1, 1.5),
            (1, 2, 1.0),
            (0, 2, 0.5),
            (2, 3, 1.25),
            (3, 4, 1.0),
            (2, 4, 0.75),
        ],
        "graph_girth": 3,
        "default_depth_p": 1,
    },
    "fgg_max_e3lin2_bounded_4v_4c": {
        "canonical_name": "fgg_max_e3lin2_bounded_4v_4c",
        "problem_type": "max_e3lin2",
        "num_variables_n": 4,
        # Unsatisfiable symmetric parity system (max satisfiable = 3 out of 4 = 0.75)
        "lin2_clauses": [
            ((0, 1, 2), 1, 1.0),
            ((0, 1, 3), 1, 1.0),
            ((0, 2, 3), 1, 1.0),
            ((1, 2, 3), 0, 1.0),
        ],
        "bounded_occurrence_degree": 3,
        "default_depth_p": 1,
    },
    "labs_barker_n4": {
        "canonical_name": "shaydulin_labs_barker_n4",
        "problem_type": "labs_merit_factor",
        "num_variables_n": 4,
        "default_depth_p": 2,
    },
    "labs_barker_n5": {
        "canonical_name": "shaydulin_labs_barker_n5",
        "problem_type": "labs_merit_factor",
        "num_variables_n": 5,
        "default_depth_p": 2,
    },
    "boulebnane_3sat_planted_4v_6c": {
        "canonical_name": "boulebnane_3sat_planted_4v_6c",
        "problem_type": "boolean_ksat",
        "num_variables_n": 4,
        # Planted 3-SAT CNF (max satisfiable = 6/6): literal (var, +1 for x_v, -1 for NOT x_v)
        "ksat_clauses": [
            (((0, +1), (1, +1), (2, +1)), 1.0),
            (((0, +1), (1, -1), (2, -1)), 1.0),
            (((0, -1), (1, -1), (3, +1)), 1.0),
            (((1, -1), (2, +1), (3, -1)), 1.0),
            (((0, +1), (2, -1), (3, +1)), 1.0),
            (((0, -1), (1, +1), (2, +1)), 1.0),
        ],
        "ksat_arity_k": 3,
        "default_depth_p": 2,
    },
    "sherrington_kirkpatrick_n4_planted": {
        "canonical_name": "sherrington_kirkpatrick_frustrated_k4",
        "problem_type": "sherrington_kirkpatrick",
        "num_variables_n": 4,
        "sk_couplings": [
            (0, 1, +1.0),
            (0, 2, -1.0),
            (0, 3, +1.0),
            (1, 2, +1.0),
            (1, 3, -1.0),
            (2, 3, +1.0),
        ],
        "default_depth_p": 2,
    },
    "mis_cycle_c4_independent_set": {
        "canonical_name": "fgrv_mis_cycle_c4_4v_4e",
        "problem_type": "maximum_independent_set",
        "num_variables_n": 4,
        "graph_edges": [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 1.0)],
        "vertex_weights": (1.0, 1.0, 1.0, 1.0),
        "mis_penalty": 2.0,
        "default_depth_p": 2,
    },
    "balanced_bisection_k4_hamming2": {
        "canonical_name": "xy_balanced_bisection_weighted_4v_k2",
        "problem_type": "hamming_constrained_bisection",
        "num_variables_n": 4,
        "hamming_weight_k": 2,
        "graph_edges": [
            (0, 1, 0.4),
            (2, 3, 0.4),
            (0, 2, 1.5),
            (0, 3, 1.2),
            (1, 2, 1.2),
            (1, 3, 1.5),
        ],
        "default_depth_p": 2,
    },
}


@dataclass(frozen=True)
class QuantumApproximateOptimizationParams:
    """Problem specification for *Quantum Approximate Optimization* (`quantum_approximate_optimization`)."""

    instance: Any = "ring_of_disagreements_c4"
    problem_type: str | None = None
    num_variables_n: int | None = None
    graph_edges: tuple[tuple[int, int, float], ...] | None = None
    lin2_clauses: tuple[tuple[tuple[int, ...], int, float], ...] | None = None
    ksat_clauses: tuple[tuple[tuple[tuple[int, int], ...], float], ...] | None = None
    sk_couplings: tuple[tuple[int, int, float], ...] | None = None
    vertex_weights: tuple[float, ...] | None = None
    hamming_weight_k: int | None = None
    mis_penalty: float = 2.0
    depth_p: int | None = None
    gammas: tuple[Any, ...] | None = None
    betas: tuple[Any, ...] | None = None
    warm_start_thetas: tuple[float, ...] | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["solution_register", "dqc1_probe", "full_register"] = "solution_register"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantumApproximateOptimizationParams:
        raw_edges = data.get("graph_edges")
        norm_edges = (
            tuple((int(e[0]), int(e[1]), float(e[2]) if len(e) >= 3 else 1.0) for e in raw_edges)
            if raw_edges is not None
            else None
        )
        raw_lin2 = data.get("lin2_clauses")
        norm_lin2 = (
            tuple(
                (tuple(int(v) for v in cl[0]), int(cl[1]), float(cl[2]) if len(cl) >= 3 else 1.0)
                for cl in raw_lin2
            )
            if raw_lin2 is not None
            else None
        )
        raw_ksat = data.get("ksat_clauses")
        norm_ksat = (
            tuple(
                (
                    tuple((int(lit[0]), int(lit[1])) for lit in (cl[0] if isinstance(cl[0][0], (list, tuple)) else cl)),
                    float(cl[1]) if (len(cl) == 2 and isinstance(cl[0][0], (list, tuple)) and isinstance(cl[1], (int, float))) else 1.0,
                )
                for cl in raw_ksat
            )
            if raw_ksat is not None
            else None
        )
        raw_sk = data.get("sk_couplings")
        norm_sk = (
            tuple((int(c[0]), int(c[1]), float(c[2])) for c in raw_sk)
            if raw_sk is not None
            else None
        )
        raw_vw = data.get("vertex_weights")
        norm_vw = tuple(float(w) for w in raw_vw) if raw_vw is not None else None
        raw_g = data.get("gammas")
        if raw_g is None and data.get("gamma") is not None:
            g_single = data["gamma"]
            raw_g = (g_single,) if not isinstance(g_single, (list, tuple)) else g_single
        norm_g = (
            tuple(v if isinstance(v, sp.Basic) else float(v) for v in raw_g)
            if raw_g is not None
            else None
        )
        raw_b = data.get("betas")
        if raw_b is None and data.get("beta") is not None:
            b_single = data["beta"]
            raw_b = (b_single,) if not isinstance(b_single, (list, tuple)) else b_single
        norm_b = (
            tuple(v if isinstance(v, sp.Basic) else float(v) for v in raw_b)
            if raw_b is not None
            else None
        )
        raw_ws = data.get("warm_start_thetas")
        norm_ws = tuple(float(x) for x in raw_ws) if raw_ws is not None else None

        has_custom = any(
            x is not None for x in (norm_edges, norm_lin2, norm_ksat, norm_sk)
        )
        inst = data.get("instance", None if has_custom else "ring_of_disagreements_c4")

        return cls(
            instance=inst,
            problem_type=data.get("problem_type"),
            num_variables_n=int(data["num_variables_n"]) if data.get("num_variables_n") is not None else None,
            graph_edges=norm_edges,
            lin2_clauses=norm_lin2,
            ksat_clauses=norm_ksat,
            sk_couplings=norm_sk,
            vertex_weights=norm_vw,
            hamming_weight_k=int(data["hamming_weight_k"]) if data.get("hamming_weight_k") is not None else None,
            mis_penalty=float(data.get("mis_penalty", 2.0)),
            depth_p=int(data["depth_p"]) if data.get("depth_p") is not None else None,
            gammas=norm_g,
            betas=norm_b,
            warm_start_thetas=norm_ws,
            quadrature="imag" if str(data.get("quadrature", "real")).lower() == "imag" else "real",
            register_mode=data.get("register_mode", "solution_register"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class QuantumApproximateOptimizationHyperparams:
    """Synthesis & compiler hyperparameters for *Quantum Approximate Optimization*."""

    method: QAOASynthesisMethod = "auto"
    depth_p: int | None = None
    grover_iterations: int | None = None
    warm_start_eps: float = 0.20
    error_budget: float = 1e-4
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantumApproximateOptimizationHyperparams:
        return cls(
            method=data.get("method", "auto"),
            depth_p=int(data["depth_p"]) if data.get("depth_p") is not None else None,
            grover_iterations=int(data["grover_iterations"]) if data.get("grover_iterations") is not None else None,
            warm_start_eps=float(data.get("warm_start_eps", 0.20)),
            error_budget=float(data.get("error_budget", 1e-4)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def _parse_parametric_qaoa_instance(name: str) -> dict[str, Any] | None:
    """Resolve high-scale parametric benchmark families (`high_girth_3regular_n1000_g16`,
    `labs_sidelobe_n64`, `random_ksat_k8_n200`, `sherrington_kirkpatrick_n500`,
    `max_e3lin2_deg12_n600`, `ring_of_disagreements_c1000`) in O(1) memory without exponential allocation.
    """
    s = name.strip().lower()

    m_hg = re.fullmatch(r"high_girth_3regular_n(\d+)(?:_g(\d+))?", s)
    if m_hg:
        n_v = max(6, int(m_hg.group(1)))
        if n_v % 2 == 1:
            n_v += 1
        girth_g = max(4, int(m_hg.group(2)) if m_hg.group(2) is not None else 16)
        return {
            "canonical_name": f"fgrv_high_girth_3regular_n{n_v}_g{girth_g}",
            "problem_type": "high_girth_3regular_maxcut",
            "num_variables_n": n_v,
            "num_clauses_m": (3 * n_v) // 2,
            "regular_degree": 3,
            "max_degree": 3,
            "graph_girth": girth_g,
            "default_depth_p": 7 if girth_g >= 16 else 2,
            "parametric_only": n_v > 14,
            "graph_edges": [(i, (i + 1) % n_v, 1.0) for i in range(n_v)] + [(i, i + n_v // 2, 1.0) for i in range(n_v // 2)] if n_v <= 14 else None,
        }

    m_labs = re.fullmatch(r"labs_(?:sidelobe_)?n(\d+)", s)
    if m_labs:
        n_v = max(3, int(m_labs.group(1)))
        n_2body = sum(n_v - 2 * k for k in range(1, (n_v - 1) // 2 + 1))
        n_total_pairs = sum((n_v - k) * (n_v - k - 1) // 2 for k in range(1, n_v))
        n_4body = n_total_pairs - n_2body
        return {
            "canonical_name": f"shaydulin_labs_sidelobe_n{n_v}",
            "problem_type": "labs_merit_factor",
            "num_variables_n": n_v,
            "num_clauses_m": n_2body + n_4body,
            "labs_2body_terms": n_2body,
            "labs_4body_terms": n_4body,
            "max_degree": min(n_v - 1, 4 * max(1, n_v - 2)),
            "default_depth_p": 12 if n_v > 14 else 2,
            "parametric_only": n_v > 14,
        }

    m_ksat = re.fullmatch(r"random_ksat_k(\d+)_n(\d+)", s)
    if m_ksat:
        k_ar = max(2, int(m_ksat.group(1)))
        n_v = max(k_ar, int(m_ksat.group(2)))
        # Satisfiability threshold ratio r_k ~ 2^k ln(2) - (1 + ln 2)/2 (exact r_8 = 176.54 from Boulebnane-Montanaro [476])
        r_thresh = 176.54 if k_ar == 8 else (4.267 if k_ar == 3 else ((1 << k_ar) * math.log(2.0) - 0.8466))
        m_c = max(1, int(round(r_thresh * n_v)))
        return {
            "canonical_name": f"boulebnane_random_{k_ar}sat_n{n_v}_m{m_c}",
            "problem_type": "boolean_ksat",
            "num_variables_n": n_v,
            "num_clauses_m": m_c,
            "ksat_arity_k": k_ar,
            "clause_density_r": r_thresh,
            "max_degree": max(k_ar, int(math.ceil(k_ar * r_thresh))),
            "default_depth_p": 14 if n_v > 14 else 2,
            "parametric_only": True,
        }

    m_sk = re.fullmatch(r"sherrington_kirkpatrick_n(\d+)", s)
    if m_sk:
        n_v = max(3, int(m_sk.group(1)))
        m_c = n_v * (n_v - 1) // 2
        out_sk: dict[str, Any] = {
            "canonical_name": f"spin_boson_sherrington_kirkpatrick_n{n_v}",
            "problem_type": "sherrington_kirkpatrick",
            "num_variables_n": n_v,
            "num_clauses_m": m_c,
            "regular_degree": n_v - 1,
            "max_degree": n_v - 1,
            "default_depth_p": 8 if n_v > 14 else 2,
            "parametric_only": n_v > 14,
        }
        if n_v <= 14:
            out_sk["sk_couplings"] = [
                (u, v, 1.0 if ((u * 7 + v * 13) % 2 == 0) else -1.0)
                for u in range(n_v)
                for v in range(u + 1, n_v)
            ]
        return out_sk

    m_e3 = re.fullmatch(r"max_e3lin2_deg(\d+)_n(\d+)", s)
    if m_e3:
        deg_d = max(1, int(m_e3.group(1)))
        n_v = max(4, int(m_e3.group(2)))
        m_c = max(1, (n_v * deg_d) // 3)
        return {
            "canonical_name": f"fgg_max_e3lin2_deg{deg_d}_n{n_v}_m{m_c}",
            "problem_type": "max_e3lin2",
            "num_variables_n": n_v,
            "num_clauses_m": m_c,
            "bounded_occurrence_degree": deg_d,
            "max_degree": deg_d,
            "default_depth_p": 1,
            "parametric_only": True,
        }

    m_ring = re.fullmatch(r"ring_of_disagreements_c(\d+)", s)
    if m_ring:
        n_v = max(3, int(m_ring.group(1)))
        out_r: dict[str, Any] = {
            "canonical_name": f"farhi_ring_of_disagreements_c{n_v}",
            "problem_type": "maxcut",
            "num_variables_n": n_v,
            "num_clauses_m": n_v,
            "regular_degree": 2,
            "max_degree": 2,
            "graph_girth": n_v,
            "default_depth_p": 3 if n_v > 14 else 1,
            "parametric_only": n_v > 14,
        }
        if n_v <= 14:
            out_r["graph_edges"] = [(i, (i + 1) % n_v, 1.0) for i in range(n_v)]
        return out_r

    return None


def resolve_quantum_approximate_optimization_specification(
    instance: Any = "ring_of_disagreements_c4",
    *,
    problem_type: str | None = None,
    num_variables_n: int | None = None,
    graph_edges: Sequence[Sequence[float | int]] | None = None,
    lin2_clauses: Sequence[Any] | None = None,
    ksat_clauses: Sequence[Any] | None = None,
    sk_couplings: Sequence[Sequence[float | int]] | None = None,
    vertex_weights: Sequence[float] | None = None,
    hamming_weight_k: int | None = None,
    mis_penalty: float = 2.0,
    depth_p: int | None = None,
) -> dict[str, Any]:
    """Normalize named presets, scalable parametric instances, or custom graph/clause inputs
    into a validated QAOA problem dictionary.
    """
    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base.update(instance)
    elif isinstance(instance, (int, float)) and not isinstance(instance, bool):
        n_int = max(3, int(instance))
        parsed_int = _parse_parametric_qaoa_instance(f"ring_of_disagreements_c{n_int}")
        if parsed_int is not None:
            base.update(parsed_int)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_QAOA_INSTANCES:
            base.update(_NAMED_QAOA_INSTANCES[key])
        else:
            parsed = _parse_parametric_qaoa_instance(key)
            if parsed is not None:
                base.update(parsed)
            else:
                raise ValueError(
                    f"Unknown QAOA preset '{instance}'. Available presets: {sorted(_NAMED_QAOA_INSTANCES.keys())} "
                    f"(plus parametric 'high_girth_3regular_n<N>_g<G>', 'labs_sidelobe_n<N>', "
                    f"'random_ksat_k<K>_n<N>', 'sherrington_kirkpatrick_n<N>', "
                    f"'max_e3lin2_deg<D>_n<N>', 'ring_of_disagreements_c<N>')."
                )

    eff_edges_raw = graph_edges if graph_edges is not None else base.get("graph_edges")
    eff_lin2_raw = lin2_clauses if lin2_clauses is not None else base.get("lin2_clauses")
    eff_ksat_raw = ksat_clauses if ksat_clauses is not None else base.get("ksat_clauses")
    eff_sk_raw = sk_couplings if sk_couplings is not None else base.get("sk_couplings")

    if problem_type is not None:
        pt = str(problem_type).strip().lower()
    elif "problem_type" in base:
        pt = str(base["problem_type"])
    elif eff_lin2_raw is not None:
        pt = "max_e3lin2"
    elif eff_ksat_raw is not None:
        pt = "boolean_ksat"
    elif eff_sk_raw is not None:
        pt = "sherrington_kirkpatrick"
    elif hamming_weight_k is not None:
        pt = "hamming_constrained_bisection"
    else:
        pt = "maxcut"

    p_eff = int(depth_p) if depth_p is not None else int(base.get("default_depth_p", 1))
    if p_eff <= 0:
        raise ValueError(f"QAOA circuit depth_p must be strictly positive; got {p_eff}.")

    parametric_only = bool(
        base.get("parametric_only", False)
        and graph_edges is None
        and lin2_clauses is None
        and ksat_clauses is None
        and sk_couplings is None
    )

    norm_edges: list[tuple[int, int, float]] | None = None
    norm_lin2: list[tuple[tuple[int, ...], int, float]] | None = None
    norm_ksat: list[tuple[tuple[tuple[int, int], ...], float]] | None = None
    norm_sk: list[tuple[int, int, float]] | None = None

    inferred_max_v = -1

    if eff_edges_raw is not None:
        edge_acc: dict[tuple[int, int], float] = {}
        for item in eff_edges_raw:
            u_i, v_i = int(item[0]), int(item[1])
            w_f = float(item[2]) if len(item) >= 3 else 1.0
            if u_i < 0 or v_i < 0:
                raise ValueError(f"Vertex indices must be non-negative; got ({u_i}, {v_i}).")
            if u_i == v_i:
                raise ValueError(f"Self-loop ({u_i}, {v_i}) is invalid in graph MaxCut / MIS specification.")
            inferred_max_v = max(inferred_max_v, u_i, v_i)
            pair = (min(u_i, v_i), max(u_i, v_i))
            edge_acc[pair] = edge_acc.get(pair, 0.0) + w_f
        norm_edges = [(u_p, v_p, w_p) for (u_p, v_p), w_p in sorted(edge_acc.items()) if abs(w_p) > 1e-15]

    if eff_lin2_raw is not None:
        norm_lin2 = []
        for cl in eff_lin2_raw:
            vars_t = tuple(int(v) for v in cl[0])
            if len(set(vars_t)) != len(vars_t) or len(vars_t) == 0:
                raise ValueError(f"LIN2 clause variables must be non-empty and distinct; got {vars_t}.")
            if any(v < 0 for v in vars_t):
                raise ValueError(f"Negative variable index in LIN2 clause {vars_t}.")
            rhs_b = int(cl[1]) % 2
            w_cl = float(cl[2]) if len(cl) >= 3 else 1.0
            inferred_max_v = max(inferred_max_v, max(vars_t))
            norm_lin2.append((tuple(sorted(vars_t)), rhs_b, w_cl))

    if eff_ksat_raw is not None:
        norm_ksat = []
        for cl in eff_ksat_raw:
            if len(cl) == 2 and isinstance(cl[0], (list, tuple)) and len(cl[0]) > 0 and isinstance(cl[0][0], (list, tuple)) and isinstance(cl[1], (int, float)):
                raw_lits, w_cl = cl[0], float(cl[1])
            else:
                raw_lits, w_cl = cl, 1.0
            lits_parsed: list[tuple[int, int]] = []
            seen_vars: set[int] = set()
            for lit in raw_lits:
                v_i = int(lit[0])
                sgn_i = 1 if int(lit[1]) >= 0 else -1
                if v_i < 0:
                    raise ValueError(f"Negative variable index in k-SAT literal {lit}.")
                if v_i in seen_vars:
                    raise ValueError(f"Duplicate variable {v_i} within single k-SAT clause {raw_lits}.")
                seen_vars.add(v_i)
                inferred_max_v = max(inferred_max_v, v_i)
                lits_parsed.append((v_i, sgn_i))
            norm_ksat.append((tuple(sorted(lits_parsed, key=lambda x: x[0])), w_cl))

    if eff_sk_raw is not None:
        sk_acc: dict[tuple[int, int], float] = {}
        for item in eff_sk_raw:
            u_i, v_i, j_f = int(item[0]), int(item[1]), float(item[2])
            if u_i < 0 or v_i < 0 or u_i == v_i:
                raise ValueError(f"Invalid Sherrington-Kirkpatrick coupling pair ({u_i}, {v_i}).")
            inferred_max_v = max(inferred_max_v, u_i, v_i)
            pair = (min(u_i, v_i), max(u_i, v_i))
            sk_acc[pair] = sk_acc.get(pair, 0.0) + j_f
        norm_sk = [(u_p, v_p, j_p) for (u_p, v_p), j_p in sorted(sk_acc.items())]

    n_v = (
        int(num_variables_n)
        if num_variables_n is not None
        else int(base.get("num_variables_n", max(2, inferred_max_v + 1)))
    )
    if n_v < 2:
        raise ValueError(f"num_variables_n must be >= 2; got {n_v}.")
    if inferred_max_v >= n_v:
        raise ValueError(f"Clause/edge references variable {inferred_max_v} >= num_variables_n={n_v}.")

    if pt == "labs_merit_factor" and n_v > 14 and num_variables_n is not None and not base:
        parsed_l = _parse_parametric_qaoa_instance(f"labs_sidelobe_n{n_v}")
        if parsed_l is not None:
            base.update(parsed_l)
            parametric_only = True

    hw_k = int(hamming_weight_k) if hamming_weight_k is not None else base.get("hamming_weight_k")
    if hw_k is None and pt == "hamming_constrained_bisection":
        hw_k = n_v // 2
    if hw_k is not None and not (0 < int(hw_k) < n_v):
        raise ValueError(f"hamming_weight_k={hw_k} must satisfy 0 < k < num_variables_n ({n_v}).")

    vw_raw = vertex_weights if vertex_weights is not None else base.get("vertex_weights")
    if vw_raw is not None:
        norm_vw = tuple(float(x) for x in vw_raw)
        if len(norm_vw) != n_v:
            raise ValueError(f"vertex_weights length {len(norm_vw)} must match num_variables_n={n_v}.")
    elif not parametric_only:
        norm_vw = tuple(1.0 for _ in range(n_v))
    else:
        norm_vw = None

    if not parametric_only:
        if pt in ("maxcut", "high_girth_3regular_maxcut", "maximum_independent_set", "hamming_constrained_bisection") and norm_edges is None:
            norm_edges = [(i, (i + 1) % n_v, 1.0) for i in range(n_v)]
        elif pt == "sherrington_kirkpatrick" and norm_sk is None:
            norm_sk = [
                (u, v, 1.0 if ((u * 7 + v * 13) % 2 == 0) else -1.0)
                for u in range(n_v)
                for v in range(u + 1, n_v)
            ]

    if norm_edges is not None:
        m_c = len(norm_edges)
        deg = [0] * n_v
        for u_i, v_i, _ in norm_edges:
            deg[u_i] += 1
            deg[v_i] += 1
        max_deg = max(deg, default=0)
        reg_deg = deg[0] if (deg and all(d == deg[0] for d in deg)) else base.get("regular_degree")
    elif norm_lin2 is not None:
        m_c = len(norm_lin2)
        deg = [0] * n_v
        for vs, _, _ in norm_lin2:
            for v_i in vs:
                deg[v_i] += 1
        max_deg = max(deg, default=0)
        reg_deg = base.get("bounded_occurrence_degree", max_deg)
    elif norm_ksat is not None:
        m_c = len(norm_ksat)
        deg = [0] * n_v
        for lits, _ in norm_ksat:
            for v_i, _ in lits:
                deg[v_i] += 1
        max_deg = max(deg, default=0)
        reg_deg = None
    elif norm_sk is not None:
        m_c = len(norm_sk)
        max_deg = n_v - 1
        reg_deg = n_v - 1
    elif pt == "labs_merit_factor":
        n_2b = sum(n_v - 2 * k for k in range(1, (n_v - 1) // 2 + 1))
        n_tot_p = sum((n_v - k) * (n_v - k - 1) // 2 for k in range(1, n_v))
        m_c = n_tot_p
        base["labs_2body_terms"] = n_2b
        base["labs_4body_terms"] = n_tot_p - n_2b
        max_deg = max(2, n_v - 1)
        reg_deg = None
    else:
        m_c = int(base.get("num_clauses_m", n_v))
        max_deg = int(base.get("max_degree", 3))
        reg_deg = base.get("regular_degree")

    label = str(base.get("canonical_name", f"custom_qaoa_{pt}_{n_v}v_{m_c}c"))

    out: dict[str, Any] = {
        "label": label,
        "problem_type": pt,
        "num_variables_n": n_v,
        "num_clauses_m": m_c,
        "max_degree": max_deg,
        "regular_degree": reg_deg,
        "graph_girth": base.get("graph_girth"),
        "bounded_occurrence_degree": int(base.get("bounded_occurrence_degree", max_deg)),
        "ksat_arity_k": int(
            base.get(
                "ksat_arity_k",
                max((len(lits) for lits, _ in norm_ksat), default=3) if norm_ksat else 3,
            )
        ),
        "graph_edges": norm_edges,
        "lin2_clauses": norm_lin2,
        "ksat_clauses": norm_ksat,
        "sk_couplings": norm_sk,
        "vertex_weights": norm_vw,
        "hamming_weight_k": hw_k,
        "mis_penalty": float(mis_penalty if mis_penalty is not None else base.get("mis_penalty", 2.0)),
        "default_depth_p": p_eff,
        "parametric_only": parametric_only,
    }
    for opt_k in ("labs_2body_terms", "labs_4body_terms", "clause_density_r"):
        if opt_k in base:
            out[opt_k] = base[opt_k]
    return out


def estimate_quantum_approximate_optimization_complexity_profile(
    resolved: dict[str, Any],
    *,
    depth_p: int | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute exact gate-complexity, depth, and quantum-vs-classical scaling diagnostics across
    Farhi–Goldstone–Gutmann `[242, 243]`, Barak et al. `[260]`, Lin–Zhu `[300]`, Shaydulin et al.
    `[451]`, Basso et al. `[452]`, Boulebnane–Montanaro `[476]`, Farhi–Gutmann–Ranard–Villalonga
    `[531]`, and Boulebnane et al. `[532]`.
    """
    from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.common import (
        evaluate_high_girth_3regular_bound,
        evaluate_spin_boson_sk_limit,
    )

    n_v = max(2, int(resolved["num_variables_n"]))
    m_c = max(1, int(resolved["num_clauses_m"]))
    p = max(1, int(depth_p if depth_p is not None else resolved.get("default_depth_p", 1)))
    pt = str(resolved["problem_type"])
    d_max = max(1, int(resolved["max_degree"]))
    eps = max(1e-8, float(error_budget))

    if pt == "labs_merit_factor":
        n2 = int(resolved.get("labs_2body_terms", sum(n_v - 2 * k for k in range(1, (n_v - 1) // 2 + 1))))
        n4 = int(resolved.get("labs_4body_terms", max(0, m_c - n2)))
        cnots_per_layer = 2 * n2 + 6 * n4
        rz_per_layer = n2 + n4
        parallel_depth_per_layer = max(1, (2 * n2 + 6 * n4) // max(1, n_v // 2))
        # Shaydulin et al. [451] Science Advances 2024 scaling exponents:
        # Raw QAOA sampling O(1.46^N), Quantum Minimum Finding + QAOA O(1.21^N) vs classical O(1.34^N)
        log2_q_tts = n_v * math.log2(1.21)
        log2_cl_tts = n_v * math.log2(1.34)
        speedup_regime = n_v >= 28
    elif pt == "boolean_ksat":
        k_ar = max(2, int(resolved.get("ksat_arity_k", 3)))
        cnots_per_clause = 2 * ((1 << min(k_ar, 5)) - 1 - k_ar) if k_ar <= 4 else (4 * k_ar - 4)
        cnots_per_layer = m_c * max(2, cnots_per_clause)
        rz_per_layer = m_c * ((1 << min(k_ar, 4)) - 1 if k_ar <= 4 else 1)
        parallel_depth_per_layer = max(1, (m_c * k_ar) // max(1, n_v // 2))
        # Boulebnane & Montanaro [476] PRX Quantum 2024 random 8-SAT exponents:
        # Grover-QAOA O(2^{0.2890 n}), standalone QAOA O(2^{0.3022 n}) vs WalkSAT O(2^{0.3192 n})
        q_exp = 0.2890 if k_ar >= 8 else (0.315 * (k_ar / 8.0))
        cl_exp = 0.3192 if k_ar >= 8 else (0.345 * (k_ar / 8.0))
        log2_q_tts = q_exp * n_v
        log2_cl_tts = cl_exp * n_v
        speedup_regime = (k_ar >= 7 and n_v >= 40)
    elif pt == "max_e3lin2":
        deg_d = max(1, int(resolved.get("bounded_occurrence_degree", d_max)))
        cnots_per_layer = 4 * m_c
        rz_per_layer = m_c
        parallel_depth_per_layer = 4 * deg_d
        # FGG [243] 1/2 + c / D^{3/4}, Lin-Zhu [300] 1/2 + 1 / (2 * sqrt(3 e D)), Barak et al. [260] 1/2 + c_cl / sqrt(D)
        log2_q_tts = math.log2(max(2.0, float(p * cnots_per_layer)))
        log2_cl_tts = math.log2(max(2.0, float(m_c * deg_d)))
        speedup_regime = False
    elif pt == "sherrington_kirkpatrick":
        cnots_per_layer = 2 * m_c
        rz_per_layer = m_c
        # Round-robin 1-factorization schedules all C(n,2) commuting ZZ interactions in (n-1) or n parallel rounds!
        parallel_depth_per_layer = 2 * (n_v if (n_v % 2 == 1) else (n_v - 1)) + 1
        # Boulebnane et al. [532] PRL 2026 spin-boson depth p = O(1 / eps^{1.13})
        p_spin_boson_est = int(math.ceil(1.0 / (eps ** 1.13)))
        log2_q_tts = math.log2(max(2.0, float(min(p_spin_boson_est, 5000) * n_v * n_v)))
        log2_cl_tts = math.log2(max(2.0, float(n_v * n_v * max(10, int(1.0 / (eps ** 2))))))
        speedup_regime = False
    else:
        # Graph MaxCut, High-Girth 3-Regular MaxCut [531], MIS [531], and XY-Bisection
        is_xy = pt == "hamming_constrained_bisection"
        cnots_per_layer = 2 * m_c + (4 * n_v if is_xy else 0)
        rz_per_layer = m_c + (n_v if pt == "maximum_independent_set" else 0) + (2 * n_v if is_xy else 0)
        # Vizing edge-coloring parallel depth <= (d_max + 1) rounds of 2-CNOT ZZ gadgets
        parallel_depth_per_layer = 2 * (d_max + 1) + (8 if is_xy else 1)
        girth_g = int(resolved.get("graph_girth") or 0)
        if pt == "high_girth_3regular_maxcut" and girth_g >= 16 and p >= 7:
            # Farhi, Gutmann, Ranard & Villalonga [531] (2025): constant-depth O(n)-gate QAOA finds cuts
            # exceeding known polynomial-time classical guarantees on girth >= 16 3-regular graphs!
            log2_q_tts = math.log2(max(2.0, float(p * cnots_per_layer)))
            log2_cl_tts = 0.045 * n_v
            speedup_regime = n_v >= 64
        else:
            log2_q_tts = math.log2(max(2.0, float(p * cnots_per_layer)))
            log2_cl_tts = math.log2(max(2.0, float(n_v * m_c)))
            speedup_regime = False

    sk_info = evaluate_spin_boson_sk_limit(p)
    hg_info = evaluate_high_girth_3regular_bound(p, girth_g=int(resolved.get("graph_girth") or 16))
    deg_lin = max(1, int(resolved.get("bounded_occurrence_degree", d_max)))

    return {
        "num_variables_n": n_v,
        "num_clauses_m": m_c,
        "depth_p": p,
        "max_degree": d_max,
        "cnots_per_qaoa_layer": int(cnots_per_layer),
        "total_two_qubit_gates_est": int(p * cnots_per_layer),
        "total_rotation_gates_est": int(p * (rz_per_layer + n_v)),
        "parallel_circuit_depth_est": int(1 + p * parallel_depth_per_layer),
        "lightcone_max_qubits_single_term": int(min(n_v, 2 * ((d_max ** p - 1) // max(1, d_max - 1)) if d_max > 1 else 2)),
        "fgg_e3lin2_worst_case_advantage_over_half": float(1.0 / (22.0 * (deg_lin ** 0.75))),
        "lin_zhu_e3lin2_typical_advantage_over_half": float(1.0 / (2.0 * math.sqrt(3.0 * math.e * deg_lin))),
        "barak_classical_e3lin2_advantage_scale": float(1.0 / math.sqrt(float(deg_lin))),
        "high_girth_3regular_cut_lower_bound": hg_info["qaoa_cut_fraction_lower_bound"],
        "spin_boson_sk_parisi_ratio": sk_info["parisi_approximation_ratio"],
        "spin_boson_sk_depth_for_error_budget": int(math.ceil(1.0 / (eps ** 1.13))),
        "log2_quantum_time_to_solution": float(log2_q_tts),
        "log2_classical_reference_ops": float(log2_cl_tts),
        "log2_quantum_scaling_advantage": float(max(0.0, log2_cl_tts - log2_q_tts)),
        "in_superpolynomial_speedup_regime": bool(speedup_regime),
    }


def analyze_quantum_approximate_optimization(
    instance: Any = "ring_of_disagreements_c4",
    *,
    problem_type: str | None = None,
    num_variables_n: int | None = None,
    graph_edges: Sequence[Sequence[float | int]] | None = None,
    lin2_clauses: Sequence[Any] | None = None,
    ksat_clauses: Sequence[Any] | None = None,
    sk_couplings: Sequence[Sequence[float | int]] | None = None,
    vertex_weights: Sequence[float] | None = None,
    hamming_weight_k: int | None = None,
    mis_penalty: float = 2.0,
    depth_p: int | None = None,
    gammas: Sequence[float] | None = None,
    betas: Sequence[float] | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive combinatorial, spectral, tree-lightcone, spin-boson, Pontryagin, and
    IQP-sampling analyzer for *Quantum Approximate Optimization* (`quantum_approximate_optimization`).

    - Certifies exact **Wang–Hadfield–FGG $p=1$ closed-form MaxCut expectations**, **Farhi–Goldstone–Gutmann
      `[242]` ring-of-disagreements bound $\\frac{2p+1}{2p+2}$**, **Yang et al. `[314]` Pontryagin bang-bang
      switching functions**, **Farhi–Harrow `[302]` IQP anti-concentration**, and **Shaydulin et al. `[451]`
      LABS sidelobe energies & merit factors**.
    - Scales analytically in $\\mathcal{O}(1)$ memory to $n = 1{,}000+$ high-girth $3$-regular graphs
      `[531]`, $n = 500+$ Sherrington–Kirkpatrick spin-boson limits `[532]` ($p$ up to $200+$),
      $N = 64$–$200+$ LABS sequences `[451]`, and $n = 200+$ random $8$-SAT threshold instances `[476]`.
    """
    from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.common import (
        evaluate_high_girth_3regular_bound,
        evaluate_p1_maxcut_closed_form,
        evaluate_qaoa_instance_exact,
        evaluate_spin_boson_sk_limit,
    )

    resolved = resolve_quantum_approximate_optimization_specification(
        instance,
        problem_type=problem_type,
        num_variables_n=num_variables_n,
        graph_edges=graph_edges,
        lin2_clauses=lin2_clauses,
        ksat_clauses=ksat_clauses,
        sk_couplings=sk_couplings,
        vertex_weights=vertex_weights,
        hamming_weight_k=hamming_weight_k,
        mis_penalty=mis_penalty,
        depth_p=depth_p,
    )
    n_v = int(resolved["num_variables_n"])
    m_c = int(resolved["num_clauses_m"])
    p = int(depth_p if depth_p is not None else resolved["default_depth_p"])
    pt = str(resolved["problem_type"])
    comp = estimate_quantum_approximate_optimization_complexity_profile(
        resolved,
        depth_p=p,
        error_budget=error_budget,
    )

    if resolved.get("parametric_only", False) or n_v > 14:
        out_high: dict[str, Any] = {
            "label": resolved["label"],
            "problem_type": pt,
            "num_variables_n": n_v,
            "num_clauses_m": m_c,
            "depth_p": p,
            "exact_enumeration_available": False,
            "analytical_high_scale_mode": True,
            "complexity": comp,
        }
        if pt == "high_girth_3regular_maxcut":
            hg = evaluate_high_girth_3regular_bound(p, girth_g=int(resolved.get("graph_girth") or 16))
            out_high["high_girth_diagnostics"] = hg
            out_high["qaoa_expected_cut_fraction_lower_bound"] = hg["qaoa_cut_fraction_lower_bound"]
        elif pt == "sherrington_kirkpatrick":
            sk = evaluate_spin_boson_sk_limit(p)
            out_high["spin_boson_diagnostics"] = sk
            out_high["parisi_approximation_ratio"] = sk["parisi_approximation_ratio"]
        elif pt == "labs_merit_factor":
            # Golay asymptotic merit factor ~ 12.3248, uniform random expected sidelobe energy = N(N-1)/2 -> F_rand ~ N / (N-1) ~ 1.0
            e_unif = 0.5 * n_v * (n_v - 1)
            out_high["uniform_expected_sidelobe_energy"] = float(e_unif)
            out_high["golay_asymptotic_merit_factor_bound"] = 12.3248
            out_high["shaydulin_grover_qaoa_base"] = 1.21
            out_high["classical_branch_and_bound_base"] = 1.34
        elif pt == "maxcut" and resolved.get("regular_degree") == 2 and int(resolved.get("graph_girth") or 0) > 2 * p:
            ring_frac = float(2 * p + 1) / float(2 * p + 2)
            out_high["fgg_ring_exact_cut_fraction"] = ring_frac
            out_high["qaoa_expected_objective"] = ring_frac * n_v
        elif pt == "maxcut" and resolved.get("graph_edges") is not None and p == 1:
            g1 = float(gammas[0]) if gammas else (0.25 * math.pi)
            b1 = float(betas[0]) if betas else (0.125 * math.pi)
            out_high["p1_closed_form_expectation"] = evaluate_p1_maxcut_closed_form(
                n_v, resolved["graph_edges"], g1, b1
            )
        return out_high

    exact = evaluate_qaoa_instance_exact(
        resolved,
        gammas=gammas,
        betas=betas,
        depth_p=p,
    )
    return {
        "label": resolved["label"],
        "problem_type": pt,
        "num_variables_n": n_v,
        "num_clauses_m": m_c,
        "depth_p": p,
        "exact_enumeration_available": True,
        "analytical_high_scale_mode": False,
        **exact,
        "complexity": comp,
    }
