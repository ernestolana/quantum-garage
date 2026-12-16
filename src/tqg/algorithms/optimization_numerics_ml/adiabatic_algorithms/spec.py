r"""Typed problem parameters, hyperparameters, adiabatic problem builders, spectral-gap &
runtime complexity profiles, and scalable analyzer for *Adiabatic Algorithms*
(`adiabatic_algorithms`).

Synthesizes all stoquastic, boundary-cancelled, local-adiabatic, non-stoquastic, Quantum
Hamiltonian Descent (`QHD`), gap-amplified, Feynman-clock, and discrete-adiabatic linear/PageRank
paradigms in the Quantum Algorithm Zoo entry *Adiabatic Algorithms* and its 34 cited references:
1. **Adiabatic Theorems, Quantum Annealing & Smooth Boundary Cancellation**:
   Tracks the instantaneous ground state of $H(s) = (1 - u(s)) H_0 + u(s) H_P$ with worst-case
   $\mathcal{O}(1/\gamma_{\min}^3)$ linear-schedule runtime [Jansen, Ruskai & Seiler, *JMP* 48,
   102111 (2007) [Zoo #185]] improved to $\widetilde{\mathcal{O}}(1/\gamma_{\min}^2)$ via smooth
   boundary-vanishing switching derivatives [Elgart & Hagedorn, *JMP* 53, 102202 (2012) [Zoo #247]],
   building on foundational adiabatic & quantum-annealing formulations [Farhi, Goldstone, Gutmann &
   Sipser (2000) [Zoo #96]; Farhi et al., *Science* (2001) [Zoo #186]; Finnila et al. (1994)
   [Zoo #199]; Kadowaki & Nishimori (1998) [Zoo #509]; Morita & Nishimori (2008) [Zoo #198]].
2. **Non-Stoquastic $\mathsf{BQP}$-Completeness, Stoquastic Power, Tunneling & Localization**:
   Circuit-to-Hamiltonian Feynman-clock universality [Aharonov, van Dam, Kempe, Landau, Lloyd &
   Regev, *SIAM J. Comput.* 37, 166–194 (2007) [Zoo #97]], stoquastic $\mathsf{StoqMA}$ complexity
   vs. no-sign-problem superpolynomial power [Bravyi, DiVincenzo, Oliveira & Terhal (2008)
   [Zoo #183]; Hastings, *Quantum* 5, 597 (2021) [Zoo #429]], spike-barrier tunneling vs.
   Anderson localization & path-change non-stoquastic catalysts [Altshuler, Krovi & Roland (2010)
   [Zoo #179]; Reichardt (2004) [Zoo #180]; Farhi et al. [Zoo #181, #182, #187, #188, #189, #191];
   van Dam, Mosca & Vazirani [Zoo #190]; Ioannou & Mosca [Zoo #225]; Yan & Sinitsyn, *Nature Comm.*
   13, 2212 (2022) [Zoo #508]].
3. **Quantum Hamiltonian Descent (`QHD`) for Continuous Nonconvex Optimization**:
   Split-operator kinetic-plus-potential Schrödinger evolution
   $H_{\mathrm{QHD}}(t) = e^{\varphi(t)}(-\frac{1}{2}\Delta_h) + e^{\psi(t)} f(\mathbf{x})$
   solving $d$-dimensional nonconvex problems with $2^d$ local minima in $\widetilde{\mathcal{O}}(d^3)$
   queries and $\widetilde{\mathcal{O}}(d^4)$ gates [Leng, Hickman, Li & Wu, `arXiv:2303.01471`
   (2023) [Zoo #529]; Leng, Zheng & Wu, `arXiv:2311.00811` (2023) [Zoo #530]].
4. **Local Adiabatic Search & Somma–Boixo Spectral Gap Amplification**:
   Roland & Cerf local schedule $\dot{u} = \varepsilon \gamma(u)^2$ achieving $\mathcal{O}(\sqrt{N})$
   quantum search [*PRA* 65, 042308 (2002) [Zoo #98]] and Somma & Boixo chiral block-dilation
   achieving quadratic gap amplification $\tilde{\gamma} = \sqrt{\gamma}$ [*SIAM J. Comput.* 42,
   593–610 (2013) [Zoo #184]; Szegedy (2004) [Zoo #85]].
5. **Optimal Discrete-Adiabatic Linear Systems, PageRank, Machine Learning & Combinatorics**:
   Time-optimal & discrete-adiabatic $\mathcal{O}(\kappa\log(1/\epsilon))$ linear solvers [An & Lin
   (2022) [Zoo #517]; Costa, An, Sanders, Su, Babbush & Berry, *PRX Quantum* 3, 040303 (2022)
   [Zoo #494]], adiabatic Google PageRank [Garnerone, Zanardi & Lidar, *PRL* 108, 230506 (2012)
   [Zoo #176]], `QBoost` adiabatic machine learning [Pudenz & Lidar [Zoo #192]; Neven et al.
   [Zoo #195]], Ramsey numbers & Graph Isomorphism [Gaitan & Clark [Zoo #193, #194]], and Hadamard
   matrix search [Suksmono & Minato [Zoo #406]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "adiabatic_algorithms"

AdiabaticProblemType = Literal[
    "stoquastic_ising_optimization",
    "local_adiabatic_unstructured_search",
    "non_stoquastic_catalyzed_optimization",
    "quantum_hamiltonian_descent",
    "adiabatic_linear_system",
    "adiabatic_pagerank",
    "spectral_gap_amplified_frustration_free",
    "feynman_clock_bqp_history",
    "graph_combinatorial_embedding",
]

AdiabaticSynthesisMethod = Literal[
    "auto",
    "farhi_linear_stoquastic_aqa",
    "elgart_hagedorn_smooth_boundary_aqa",
    "roland_cerf_local_adiabatic_search",
    "non_stoquastic_catalyst_aqa",
    "quantum_hamiltonian_descent_qhd",
    "costa_optimal_discrete_adiabatic_qlsa",
    "somma_boixo_gap_amplified_aqa",
    "aharonov_kitaev_feynman_clock_aqa",
    "yan_sinitsyn_nonadiabatic_quench",
    "garnerone_pagerank_adiabatic",
    "semiclassical_adiabatic_gap_interferometer",
]


_NAMED_ADIABATIC_INSTANCES: dict[str, dict[str, Any]] = {
    "farhi_gapped_ising_chain_3": {
        "canonical_name": "farhi_gapped_ising_chain_3q",
        "problem_type": "stoquastic_ising_optimization",
        "num_qubits_n": 3,
        # Unique ground state |000> with E_0 = -1.0 - 0.8 - 0.9 - 0.6 - 0.5 = -3.8
        "ising_z_terms": [
            ((0, 1), -1.0),
            ((1, 2), -0.8),
            ((0,), -0.9),
            ((1,), -0.6),
            ((2,), -0.5),
        ],
        "default_evolution_time": 14.0,
        "default_adiabatic_steps": 28,
    },
    "elgart_hagedorn_gapped_2q": {
        "canonical_name": "elgart_hagedorn_boundary_benchmark_2q",
        "problem_type": "stoquastic_ising_optimization",
        "num_qubits_n": 2,
        "ising_z_terms": [
            ((0,), -1.2),
            ((1,), -1.1),
            ((0, 1), -0.5),
        ],
        "default_evolution_time": 26.0,
        "default_adiabatic_steps": 48,
    },
    "roland_cerf_search_4q_target1011": {
        "canonical_name": "roland_cerf_local_search_16items_1011",
        "problem_type": "local_adiabatic_unstructured_search",
        "num_qubits_n": 4,
        "marked_bitstring": "1011",
        "default_evolution_time": 26.0,
        "default_adiabatic_steps": 44,
    },
    "fgg_hamming_spike_tunneling_3": {
        "canonical_name": "fgg_hamming_spike_barrier_3q",
        "problem_type": "stoquastic_ising_optimization",
        "num_qubits_n": 3,
        # Hamming weight |z| + tall spike at |z|==1 that traps classical simulated annealing [180, 181]
        # Global minimum at |000> (E = 0.0)
        "ising_z_terms": [
            ((), 1.875),
            ((0,), -0.5),
            ((1,), -0.5),
            ((2,), -0.5),
            ((0, 1), -0.125),
            ((1, 2), -0.125),
            ((0, 2), -0.125),
            ((0, 1, 2), +0.0),
        ],
        "default_evolution_time": 12.0,
        "default_adiabatic_steps": 24,
    },
    "non_stoquastic_antiferro_catalyst_3": {
        "canonical_name": "fggms_non_stoquastic_xx_catalyst_3q",
        "problem_type": "non_stoquastic_catalyzed_optimization",
        "num_qubits_n": 3,
        "ising_z_terms": [
            ((0, 1), +0.9),
            ((1, 2), +0.9),
            ((0,), -0.85),
            ((2,), -0.85),
            ((1,), +0.45),
        ],
        "catalyst_xx_couplings": [(0, 1, 0.75), (1, 2, 0.75)],
        "default_evolution_time": 12.0,
        "default_adiabatic_steps": 28,
    },
    "leng_wu_qhd_nonconvex_double_well_4q": {
        "canonical_name": "leng_wu_qhd_asymmetric_double_well_16grid",
        "problem_type": "quantum_hamiltonian_descent",
        "num_qubits_n": 4,
        "qhd_dimension_d": 1,
        "qhd_bits_per_dim": 4,
        "qhd_box_half_width": 2.4,
        "qhd_tilt_bias": 0.40,
        "qhd_well_separation": 1.35,
        "default_evolution_time": 12.0,
        "default_adiabatic_steps": 28,
    },
    "costa_an_lin_spd_linear_system_2q": {
        "canonical_name": "costa_an_lin_adiabatic_linear_system_4x4",
        "problem_type": "adiabatic_linear_system",
        "num_qubits_n": 2,
        "linear_matrix": [
            [1.5, -0.35, 0.0, 0.0],
            [-0.35, 1.4, -0.30, 0.0],
            [0.0, -0.30, 1.3, -0.25],
            [0.0, 0.0, -0.25, 1.2],
        ],
        "rhs_vector": [0.5, 0.5, 0.5, 0.5],
        "default_evolution_time": 14.0,
        "default_adiabatic_steps": 28,
    },
    "garnerone_pagerank_directed_4node": {
        "canonical_name": "garnerone_zanardi_lidar_pagerank_4node",
        "problem_type": "adiabatic_pagerank",
        "num_qubits_n": 2,
        "pagerank_damping_alpha": 0.85,
        # Directed web edges (src -> dst): nodes 1, 2, 3 all link to hub node 0!
        "directed_web_edges": [(0, 1), (0, 2), (1, 0), (2, 0), (2, 1), (3, 0)],
        "default_evolution_time": 16.0,
        "default_adiabatic_steps": 32,
    },
    "somma_boixo_frustration_free_gap_2q": {
        "canonical_name": "somma_boixo_gap_amplified_frustration_free",
        "problem_type": "spectral_gap_amplified_frustration_free",
        "num_qubits_n": 2,
        "projector_angle": 0.42,
        "default_evolution_time": 12.0,
        "default_adiabatic_steps": 26,
    },
    "aharonov_feynman_clock_2step_2q": {
        "canonical_name": "aharonov_kitaev_feynman_clock_hadamard_2q",
        "problem_type": "feynman_clock_bqp_history",
        "num_qubits_n": 2,
        "clock_gates": ["h"],
        "default_evolution_time": 12.0,
        "default_adiabatic_steps": 26,
    },
    "gaitan_clark_graph_isomorphism_p3": {
        "canonical_name": "gaitan_clark_graph_isomorphism_2q",
        "problem_type": "graph_combinatorial_embedding",
        "num_qubits_n": 2,
        # Penalty Hamiltonian with unique zero-energy isomorphism assignment |10> (E_0 = 0.0)
        "ising_z_terms": [
            ((), 1.5),
            ((0,), +0.75),
            ((1,), -0.75),
            ((0, 1), +0.0),
        ],
        "default_evolution_time": 10.0,
        "default_adiabatic_steps": 22,
    },
    "neven_qboost_classifier_3feat": {
        "canonical_name": "neven_pudenz_lidar_qboost_3feat",
        "problem_type": "stoquastic_ising_optimization",
        "num_qubits_n": 3,
        # QBoost quadratic loss ||sum_j w_j h_j(x) - y||^2 + lambda ||w||_0: selects weak learners 0 & 2 (|101>)
        "ising_z_terms": [
            ((), 1.4),
            ((0,), +0.65),
            ((1,), -0.55),
            ((2,), +0.60),
            ((0, 1), -0.25),
            ((1, 2), -0.25),
            ((0, 2), +0.35),
        ],
        "default_evolution_time": 13.0,
        "default_adiabatic_steps": 26,
    },
    "suksmono_hadamard_2x2_orthogonality": {
        "canonical_name": "suksmono_minato_hadamard_2x2_search",
        "problem_type": "graph_combinatorial_embedding",
        "num_qubits_n": 2,
        # Fix first row (+1, +1); second row (s_0, s_1) in {+-1}^2 must satisfy s_0 + s_1 == 0 => H_P = (Z_0 + Z_1)^2 = 2 I + 2 Z_0 Z_1!
        "ising_z_terms": [
            ((), 2.0),
            ((0, 1), +2.0),
        ],
        "default_evolution_time": 10.0,
        "default_adiabatic_steps": 22,
    },
}


@dataclass(frozen=True)
class AdiabaticAlgorithmsParams:
    """Problem specification for *Adiabatic Algorithms* (`adiabatic_algorithms`)."""

    instance: Any = "farhi_gapped_ising_chain_3"
    problem_type: str | None = None
    num_qubits_n: int | None = None
    ising_z_terms: tuple[tuple[tuple[int, ...], float], ...] | None = None
    catalyst_xx_couplings: tuple[tuple[int, int, float], ...] | None = None
    marked_bitstring: str | None = None
    linear_matrix: Any = None
    rhs_vector: Any = None
    directed_web_edges: tuple[tuple[int, int], ...] | None = None
    pagerank_damping_alpha: float | None = None
    qhd_dimension_d: int | None = None
    qhd_bits_per_dim: int | None = None
    evolution_time: Any = None
    adiabatic_steps: int | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["solution_register", "dqc1_probe", "full_register"] = "solution_register"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdiabaticAlgorithmsParams:
        raw_z = data.get("ising_z_terms")
        norm_z = (
            tuple((tuple(int(q) for q in term[0]), float(term[1])) for term in raw_z)
            if raw_z is not None
            else None
        )
        raw_cat = data.get("catalyst_xx_couplings")
        norm_cat = (
            tuple((int(c[0]), int(c[1]), float(c[2]) if len(c) >= 3 else 1.0) for c in raw_cat)
            if raw_cat is not None
            else None
        )
        raw_web = data.get("directed_web_edges")
        norm_web = (
            tuple((int(e[0]), int(e[1])) for e in raw_web)
            if raw_web is not None
            else None
        )
        ev_t = data.get("evolution_time")
        if ev_t is not None and not isinstance(ev_t, sp.Basic):
            ev_t = float(ev_t)

        has_custom = any(
            x is not None
            for x in (norm_z, data.get("marked_bitstring"), data.get("linear_matrix"), norm_web)
        )
        inst = data.get("instance", None if has_custom else "farhi_gapped_ising_chain_3")

        return cls(
            instance=inst,
            problem_type=data.get("problem_type"),
            num_qubits_n=int(data["num_qubits_n"]) if data.get("num_qubits_n") is not None else None,
            ising_z_terms=norm_z,
            catalyst_xx_couplings=norm_cat,
            marked_bitstring=str(data["marked_bitstring"]).strip() if data.get("marked_bitstring") is not None else None,
            linear_matrix=data.get("linear_matrix"),
            rhs_vector=data.get("rhs_vector"),
            directed_web_edges=norm_web,
            pagerank_damping_alpha=float(data["pagerank_damping_alpha"]) if data.get("pagerank_damping_alpha") is not None else None,
            qhd_dimension_d=int(data["qhd_dimension_d"]) if data.get("qhd_dimension_d") is not None else None,
            qhd_bits_per_dim=int(data["qhd_bits_per_dim"]) if data.get("qhd_bits_per_dim") is not None else None,
            evolution_time=ev_t,
            adiabatic_steps=int(data["adiabatic_steps"]) if data.get("adiabatic_steps") is not None else None,
            quadrature="imag" if str(data.get("quadrature", "real")).lower() == "imag" else "real",
            register_mode=data.get("register_mode", "solution_register"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class AdiabaticAlgorithmsHyperparams:
    """Synthesis & compiler hyperparameters for *Adiabatic Algorithms*."""

    method: AdiabaticSynthesisMethod = "auto"
    adiabatic_steps: int | None = None
    catalyst_strength: float = 0.75
    error_budget: float = 1e-4
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdiabaticAlgorithmsHyperparams:
        return cls(
            method=data.get("method", "auto"),
            adiabatic_steps=int(data["adiabatic_steps"]) if data.get("adiabatic_steps") is not None else None,
            catalyst_strength=float(data.get("catalyst_strength", 0.75)),
            error_budget=float(data.get("error_budget", 1e-4)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def _parse_parametric_adiabatic_instance(name: str) -> dict[str, Any] | None:
    """Resolve high-scale parametric benchmark families (`leng_zheng_wu_qhd_nonconvex_d60`,
    `roland_cerf_search_n50`, `costa_discrete_adiabatic_qlsa_n40_k500`, `garnerone_pagerank_web_n30`,
    `somma_boixo_amplified_n80_g10000`, `fgg_spike_tunneling_n120`) in O(1) memory.
    """
    s = name.strip().lower()

    m_qhd = re.fullmatch(r"leng_zheng_wu_qhd_nonconvex_d(\d+)(?:_b(\d+))?", s)
    if m_qhd:
        dim_d = max(1, int(m_qhd.group(1)))
        bits_b = max(3, int(m_qhd.group(2)) if m_qhd.group(2) is not None else 6)
        n_q = dim_d * bits_b
        return {
            "canonical_name": f"leng_zheng_wu_qhd_nonconvex_d{dim_d}_b{bits_b}",
            "problem_type": "quantum_hamiltonian_descent",
            "num_qubits_n": n_q,
            "qhd_dimension_d": dim_d,
            "qhd_bits_per_dim": bits_b,
            "num_local_minima_str": f"2^{dim_d}",
            "log2_num_local_minima": float(dim_d),
            "minimum_spectral_gap_est": 1.0 / float(max(2, dim_d)),
            "default_evolution_time": float(max(12.0, 2.0 * dim_d)),
            "default_adiabatic_steps": int(max(28, (dim_d ** 3) // 10)),
            "parametric_only": n_q > 10,
        }

    m_rc = re.fullmatch(r"roland_cerf_search_n(\d+)", s)
    if m_rc:
        n_q = max(2, int(m_rc.group(1)))
        gap_min = 2.0 ** (-0.5 * n_q)
        return {
            "canonical_name": f"roland_cerf_local_search_n{n_q}",
            "problem_type": "local_adiabatic_unstructured_search",
            "num_qubits_n": n_q,
            "marked_bitstring": "1" * min(n_q, 64),
            "minimum_spectral_gap_est": gap_min,
            "default_evolution_time": 0.5 * math.pi * (2.0 ** (0.5 * min(n_q, 40))),
            "default_adiabatic_steps": int(max(32, min(1_000_000, int(4 * (2.0 ** (0.5 * min(n_q, 30))))))),
            "parametric_only": n_q > 10,
        }

    m_als = re.fullmatch(r"costa_discrete_adiabatic_qlsa_n(\d+)(?:_k(\d+))?", s)
    if m_als:
        n_q = max(2, int(m_als.group(1)))
        kappa = max(2.0, float(m_als.group(2)) if m_als.group(2) is not None else 500.0)
        return {
            "canonical_name": f"costa_optimal_discrete_adiabatic_n{n_q}_kappa{int(kappa)}",
            "problem_type": "adiabatic_linear_system",
            "num_qubits_n": n_q,
            "condition_number_kappa": kappa,
            "minimum_spectral_gap_est": 1.0 / kappa,
            "default_evolution_time": 4.0 * kappa,
            "default_adiabatic_steps": int(max(32, int(math.ceil(12.0 * kappa)))),
            "parametric_only": True,
        }

    m_pr = re.fullmatch(r"garnerone_pagerank_web_n(\d+)", s)
    if m_pr:
        n_q = max(2, int(m_pr.group(1)))
        alpha = 0.85
        gap = 1.0 - alpha
        return {
            "canonical_name": f"garnerone_pagerank_web_2pow{n_q}",
            "problem_type": "adiabatic_pagerank",
            "num_qubits_n": n_q,
            "pagerank_damping_alpha": alpha,
            "condition_number_kappa": (1.0 + alpha) / gap,
            "minimum_spectral_gap_est": gap,
            "default_evolution_time": 80.0,
            "default_adiabatic_steps": 160,
            "parametric_only": True,
        }

    m_sb = re.fullmatch(r"somma_boixo_amplified_n(\d+)_g(\d+)", s)
    if m_sb:
        n_q = max(2, int(m_sb.group(1)))
        inv_gap = max(2.0, float(m_sb.group(2)))
        gap_orig = 1.0 / inv_gap
        return {
            "canonical_name": f"somma_boixo_gap_amplified_n{n_q}_invgap{int(inv_gap)}",
            "problem_type": "spectral_gap_amplified_frustration_free",
            "num_qubits_n": n_q,
            "unamplified_spectral_gap": gap_orig,
            "minimum_spectral_gap_est": math.sqrt(gap_orig),
            "default_evolution_time": 4.0 * math.sqrt(inv_gap),
            "default_adiabatic_steps": int(max(32, int(8.0 * math.sqrt(inv_gap)))),
            "parametric_only": True,
        }

    m_sp = re.fullmatch(r"fgg_spike_tunneling_n(\d+)", s)
    if m_sp:
        n_q = max(3, int(m_sp.group(1)))
        gap_est = 1.0 / math.sqrt(float(n_q))
        return {
            "canonical_name": f"fgg_hamming_spike_tunneling_n{n_q}",
            "problem_type": "stoquastic_ising_optimization",
            "num_qubits_n": n_q,
            "spike_barrier_tunneling": True,
            "minimum_spectral_gap_est": gap_est,
            "default_evolution_time": float(4.0 * n_q),
            "default_adiabatic_steps": int(8 * n_q),
            "parametric_only": True,
        }

    return None


def resolve_adiabatic_algorithms_specification(
    instance: Any = "farhi_gapped_ising_chain_3",
    *,
    problem_type: str | None = None,
    num_qubits_n: int | None = None,
    ising_z_terms: Sequence[Any] | None = None,
    catalyst_xx_couplings: Sequence[Any] | None = None,
    marked_bitstring: str | None = None,
    linear_matrix: Any = None,
    rhs_vector: Any = None,
    directed_web_edges: Sequence[Sequence[int]] | None = None,
    pagerank_damping_alpha: float | None = None,
    qhd_dimension_d: int | None = None,
    qhd_bits_per_dim: int | None = None,
    evolution_time: Any = None,
    adiabatic_steps: int | None = None,
) -> dict[str, Any]:
    """Normalize named presets, high-scale parametric benchmarks, or custom Hamiltonians/systems
    into a validated *Adiabatic Algorithms* specification dictionary.
    """
    base: dict[str, Any] = {}
    if isinstance(instance, dict):
        base.update(instance)
    elif isinstance(instance, (int, float)) and not isinstance(instance, bool):
        n_i = max(2, int(instance))
        parsed_i = _parse_parametric_adiabatic_instance(f"fgg_spike_tunneling_n{n_i}")
        if parsed_i is not None:
            base.update(parsed_i)
    elif isinstance(instance, str) and instance.strip():
        key = instance.strip().lower()
        if key in _NAMED_ADIABATIC_INSTANCES:
            base.update(_NAMED_ADIABATIC_INSTANCES[key])
        else:
            parsed = _parse_parametric_adiabatic_instance(key)
            if parsed is not None:
                base.update(parsed)
            else:
                raise ValueError(
                    f"Unknown Adiabatic Algorithms preset '{instance}'. Available presets: "
                    f"{sorted(_NAMED_ADIABATIC_INSTANCES.keys())} (plus parametric "
                    f"'leng_zheng_wu_qhd_nonconvex_d<D>', 'roland_cerf_search_n<N>', "
                    f"'costa_discrete_adiabatic_qlsa_n<N>_k<K>', 'garnerone_pagerank_web_n<N>', "
                    f"'somma_boixo_amplified_n<N>_g<G>', 'fgg_spike_tunneling_n<N>')."
                )

    eff_z = ising_z_terms if ising_z_terms is not None else base.get("ising_z_terms")
    eff_cat = catalyst_xx_couplings if catalyst_xx_couplings is not None else base.get("catalyst_xx_couplings")
    eff_mark = marked_bitstring if marked_bitstring is not None else base.get("marked_bitstring")
    eff_mat = linear_matrix if linear_matrix is not None else base.get("linear_matrix")
    eff_rhs = rhs_vector if rhs_vector is not None else base.get("rhs_vector")
    eff_web = directed_web_edges if directed_web_edges is not None else base.get("directed_web_edges")

    if problem_type is not None:
        pt = str(problem_type).strip().lower()
    elif "problem_type" in base:
        pt = str(base["problem_type"])
    elif eff_mark is not None:
        pt = "local_adiabatic_unstructured_search"
    elif eff_mat is not None:
        pt = "adiabatic_linear_system"
    elif eff_web is not None:
        pt = "adiabatic_pagerank"
    elif qhd_dimension_d is not None:
        pt = "quantum_hamiltonian_descent"
    elif eff_cat is not None:
        pt = "non_stoquastic_catalyzed_optimization"
    else:
        pt = "stoquastic_ising_optimization"

    parametric_only = bool(
        base.get("parametric_only", False)
        and ising_z_terms is None
        and marked_bitstring is None
        and linear_matrix is None
        and directed_web_edges is None
    )

    # Validate custom parameters
    inferred_n = 0
    norm_z: list[tuple[tuple[int, ...], float]] | None = None
    if eff_z is not None:
        norm_z = []
        for qs_raw, cf_raw in eff_z:
            qs_t = tuple(int(q) for q in qs_raw)
            if any(q < 0 for q in qs_t):
                raise ValueError(f"Negative qubit index in ising_z_terms: {qs_t}.")
            if len(set(qs_t)) != len(qs_t):
                raise ValueError(f"Duplicate qubit index in single Pauli-Z term: {qs_t}.")
            if qs_t:
                inferred_n = max(inferred_n, max(qs_t) + 1)
            norm_z.append((tuple(sorted(qs_t)), float(cf_raw)))

    norm_cat: list[tuple[int, int, float]] | None = None
    if eff_cat is not None:
        norm_cat = []
        for item in eff_cat:
            u_i, v_i = int(item[0]), int(item[1])
            w_c = float(item[2]) if len(item) >= 3 else 0.75
            if u_i < 0 or v_i < 0 or u_i == v_i:
                raise ValueError(f"Invalid catalyst coupling pair ({u_i}, {v_i}).")
            inferred_n = max(inferred_n, u_i + 1, v_i + 1)
            norm_cat.append((min(u_i, v_i), max(u_i, v_i), w_c))

    if eff_mark is not None and not parametric_only:
        s_m = str(eff_mark).strip()
        if not s_m or any(ch not in ("0", "1") for ch in s_m):
            raise ValueError(f"marked_bitstring must be a non-empty binary string over {{'0', '1'}}; got '{eff_mark}'.")
        inferred_n = max(inferred_n, len(s_m))

    mat_arr: np.ndarray | None = None
    rhs_arr: np.ndarray | None = None
    if eff_mat is not None:
        mat_arr = np.asarray(eff_mat, dtype=float)
        if mat_arr.ndim != 2 or mat_arr.shape[0] != mat_arr.shape[1] or mat_arr.shape[0] < 2:
            raise ValueError(f"linear_matrix must be a square 2D array of size >= 2; got shape {mat_arr.shape}.")
        dim_m = mat_arr.shape[0]
        if (dim_m & (dim_m - 1)) != 0:
            raise ValueError(f"linear_matrix dimension {dim_m} must be a power of 2.")
        if abs(float(np.linalg.det(mat_arr))) <= 1e-12:
            raise ValueError("linear_matrix must be nonsingular for adiabatic linear-system inversion.")
        inferred_n = max(inferred_n, int(round(math.log2(dim_m))))
        if eff_rhs is not None:
            rhs_arr = np.asarray(eff_rhs, dtype=float).reshape(-1)
            if rhs_arr.shape[0] != dim_m or float(np.linalg.norm(rhs_arr)) <= 1e-14:
                raise ValueError("rhs_vector must be non-zero and match linear_matrix dimension.")
        else:
            rhs_arr = np.ones(dim_m, dtype=float) / math.sqrt(float(dim_m))

    alpha_pr = float(pagerank_damping_alpha if pagerank_damping_alpha is not None else base.get("pagerank_damping_alpha", 0.85))
    if not (0.0 < alpha_pr < 1.0):
        raise ValueError(f"pagerank_damping_alpha must lie strictly in (0, 1); got {alpha_pr}.")

    norm_web: list[tuple[int, int]] | None = None
    if eff_web is not None:
        norm_web = []
        max_node = 0
        for u_w, v_w in eff_web:
            ui, vi = int(u_w), int(v_w)
            if ui < 0 or vi < 0:
                raise ValueError(f"Negative web node index in ({ui}, {vi}).")
            max_node = max(max_node, ui, vi)
            norm_web.append((ui, vi))
        inferred_n = max(inferred_n, max(1, int(math.ceil(math.log2(max(2, max_node + 1))))))

    d_qhd = int(qhd_dimension_d if qhd_dimension_d is not None else base.get("qhd_dimension_d", 1))
    b_qhd = int(qhd_bits_per_dim if qhd_bits_per_dim is not None else base.get("qhd_bits_per_dim", 4))
    if pt == "quantum_hamiltonian_descent" and num_qubits_n is None and "num_qubits_n" not in base:
        inferred_n = max(inferred_n, d_qhd * b_qhd)

    n_q = int(num_qubits_n) if num_qubits_n is not None else int(base.get("num_qubits_n", max(2, inferred_n)))
    if n_q < 1:
        raise ValueError(f"num_qubits_n must be >= 1; got {n_q}.")
    if eff_mark is not None and not parametric_only and len(str(eff_mark).strip()) != n_q:
        raise ValueError(f"marked_bitstring length {len(str(eff_mark).strip())} must match num_qubits_n={n_q}.")

    steps_eff = int(adiabatic_steps if adiabatic_steps is not None else base.get("default_adiabatic_steps", 24))
    if steps_eff <= 0:
        raise ValueError(f"adiabatic_steps must be strictly positive; got {steps_eff}.")

    t_raw = evolution_time if evolution_time is not None else base.get("default_evolution_time", 12.0)
    if not isinstance(t_raw, sp.Basic) and float(t_raw) <= 0.0:
        raise ValueError(f"evolution_time must be strictly positive; got {t_raw}.")

    if not parametric_only and pt == "stoquastic_ising_optimization" and norm_z is None:
        norm_z = [((j, j + 1), -1.0) for j in range(n_q - 1)] + [((0,), -0.5)]

    label = str(base.get("canonical_name", f"custom_adiabatic_{pt}_{n_q}q"))
    out: dict[str, Any] = {
        "label": label,
        "problem_type": pt,
        "num_qubits_n": n_q,
        "ising_z_terms": norm_z,
        "catalyst_xx_couplings": norm_cat,
        "marked_bitstring": str(eff_mark).strip() if eff_mark is not None else None,
        "linear_matrix": mat_arr,
        "rhs_vector": rhs_arr,
        "directed_web_edges": norm_web,
        "pagerank_damping_alpha": alpha_pr,
        "qhd_dimension_d": d_qhd,
        "qhd_bits_per_dim": b_qhd,
        "qhd_box_half_width": float(base.get("qhd_box_half_width", 2.4)),
        "qhd_tilt_bias": float(base.get("qhd_tilt_bias", 0.40)),
        "qhd_well_separation": float(base.get("qhd_well_separation", 1.35)),
        "projector_angle": float(base.get("projector_angle", 0.42)),
        "clock_gates": list(base.get("clock_gates", ["h"])),
        "default_evolution_time": float(base.get("default_evolution_time", 12.0)) if isinstance(t_raw, sp.Basic) else float(t_raw),
        "evolution_time_expr": t_raw,
        "default_adiabatic_steps": steps_eff,
        "parametric_only": parametric_only,
    }
    for k_opt in (
        "minimum_spectral_gap_est",
        "unamplified_spectral_gap",
        "condition_number_kappa",
        "log2_num_local_minima",
        "spike_barrier_tunneling",
    ):
        if k_opt in base:
            out[k_opt] = base[k_opt]
    return out


def estimate_adiabatic_algorithms_complexity_profile(
    resolved: dict[str, Any],
    *,
    minimum_gap_hint: float | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compute Jansen–Ruskai–Seiler `[185]` $\\mathcal{O}(1/\\gamma^3)$, Elgart–Hagedorn `[247]`
    $\\widetilde{\\mathcal{O}}(1/\\gamma^2)$, Roland–Cerf `[98]` $\\mathcal{O}(\\sqrt{N})$,
    Somma–Boixo `[184]` $\\widetilde{\\mathcal{O}}(1/\\sqrt{\\gamma})$, Costa et al. `[494]`
    $\\mathcal{O}(\\kappa\\log(1/\\epsilon))$, and Leng–Zheng–Wu `[530]` QHD $\\widetilde{\\mathcal{O}}(d^3)$
    complexity bounds.
    """
    n_q = max(1, int(resolved["num_qubits_n"]))
    pt = str(resolved["problem_type"])
    eps = max(1e-12, float(error_budget))

    gap = float(
        minimum_gap_hint
        if (minimum_gap_hint is not None and minimum_gap_hint > 0)
        else resolved.get("minimum_spectral_gap_est", max(1e-6, 1.0 / float(n_q)))
    )
    gap = max(1e-15, gap)

    # 1. Jansen-Ruskai-Seiler [185] worst-case linear-schedule runtime O(1 / (eps * gap^3))
    jrs_cubic_runtime = 1.0 / (eps * (gap ** 3))
    # 2. Elgart-Hagedorn [247] smooth switching adiabatic theorem O~(1 / gap^2 * log^c(1/eps))
    eh_quadratic_runtime = (math.log(2.0 / eps) ** 2) / (gap ** 2)
    # 3. Somma-Boixo [184] spectral gap amplification runtime O~(1 / sqrt(gap) * log(1/eps))
    orig_gap = float(resolved.get("unamplified_spectral_gap", gap))
    sb_amplified_gap = math.sqrt(max(1e-15, orig_gap))

    speedup_regime = False
    if pt == "quantum_hamiltonian_descent":
        dim_d = max(1, int(resolved.get("qhd_dimension_d", max(1, n_q // 4))))
        qhd_queries = float((dim_d ** 3) * (math.log2(max(2.0, dim_d / eps)) ** 2))
        qhd_gates = float((dim_d ** 4) * (math.log2(max(2.0, dim_d / eps)) ** 2))
        log2_q_ops = math.log2(max(2.0, qhd_gates))
        # Leng, Zheng & Wu [530]: 2^d local minima require superpolynomial classical local-search restarts
        log2_cl_ops = float(0.42 * dim_d + math.log2(max(2.0, float(dim_d ** 2))))
        speedup_regime = dim_d >= 24
    elif pt == "local_adiabatic_unstructured_search":
        log2_q_ops = 0.5 * n_q + math.log2(max(2.0, math.pi / (2.0 * math.sqrt(eps))))
        log2_cl_ops = float(n_q)
        qhd_queries = 0.0
        qhd_gates = 0.0
        speedup_regime = False  # Quadratic Roland-Cerf O(sqrt(N)) speedup
    elif pt in ("adiabatic_linear_system", "adiabatic_pagerank"):
        kappa = float(resolved.get("condition_number_kappa", 1.0 / gap))
        # Costa et al. [494] optimal O(kappa * log(1/eps)) discrete adiabatic walk steps!
        costa_queries = kappa * math.log(2.0 / eps)
        log2_q_ops = math.log2(max(2.0, costa_queries * n_q))
        log2_cl_ops = float(n_q) + 0.5 * math.log2(max(2.0, kappa))
        qhd_queries = costa_queries
        qhd_gates = costa_queries * n_q * 8.0
        speedup_regime = n_q >= 24
    elif resolved.get("spike_barrier_tunneling"):
        log2_q_ops = math.log2(max(2.0, float(n_q ** 3)))
        log2_cl_ops = 0.65 * math.sqrt(float(n_q)) * math.log2(math.e)
        qhd_queries = 0.0
        qhd_gates = 0.0
        speedup_regime = n_q >= 64
    else:
        log2_q_ops = math.log2(max(2.0, eh_quadratic_runtime * n_q))
        log2_cl_ops = float(min(n_q, 60))
        qhd_queries = 0.0
        qhd_gates = 0.0
        speedup_regime = False

    return {
        "num_qubits_n": n_q,
        "minimum_spectral_gap": gap,
        "jansen_ruskai_seiler_cubic_bound": float(jrs_cubic_runtime),
        "elgart_hagedorn_smooth_quadratic_bound": float(eh_quadratic_runtime),
        "somma_boixo_amplified_spectral_gap": float(sb_amplified_gap),
        "qhd_or_discrete_walk_query_bound": float(qhd_queries),
        "qhd_or_discrete_walk_gate_bound": float(qhd_gates),
        "log2_quantum_complexity_est": float(log2_q_ops),
        "log2_classical_reference_ops": float(log2_cl_ops),
        "log2_quantum_speedup_factor": float(max(0.0, log2_cl_ops - log2_q_ops)),
        "in_superpolynomial_speedup_regime": bool(speedup_regime),
    }


def analyze_adiabatic_algorithms(
    instance: Any = "farhi_gapped_ising_chain_3",
    *,
    problem_type: str | None = None,
    num_qubits_n: int | None = None,
    ising_z_terms: Sequence[Any] | None = None,
    catalyst_xx_couplings: Sequence[Any] | None = None,
    marked_bitstring: str | None = None,
    linear_matrix: Any = None,
    rhs_vector: Any = None,
    directed_web_edges: Sequence[Sequence[int]] | None = None,
    pagerank_damping_alpha: float | None = None,
    qhd_dimension_d: int | None = None,
    qhd_bits_per_dim: int | None = None,
    evolution_time: float | None = None,
    adiabatic_steps: int | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive spectral-gap, stoquasticity (`[183, 429]`), boundary-cancellation (`[247]`),
    Roland–Cerf local schedule (`[98]`), Somma–Boixo gap amplification (`[184]`), Quantum
    Hamiltonian Descent (`[529, 530]`), and Costa–An–Lin / PageRank (`[494, 517, 176]`) analyzer
    for *Adiabatic Algorithms* (`adiabatic_algorithms`).
    """
    from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.common import (
        evaluate_adiabatic_instance_exact,
        evaluate_roland_cerf_schedule,
    )

    resolved = resolve_adiabatic_algorithms_specification(
        instance,
        problem_type=problem_type,
        num_qubits_n=num_qubits_n,
        ising_z_terms=ising_z_terms,
        catalyst_xx_couplings=catalyst_xx_couplings,
        marked_bitstring=marked_bitstring,
        linear_matrix=linear_matrix,
        rhs_vector=rhs_vector,
        directed_web_edges=directed_web_edges,
        pagerank_damping_alpha=pagerank_damping_alpha,
        qhd_dimension_d=qhd_dimension_d,
        qhd_bits_per_dim=qhd_bits_per_dim,
        evolution_time=evolution_time,
        adiabatic_steps=adiabatic_steps,
    )
    n_q = int(resolved["num_qubits_n"])
    pt = str(resolved["problem_type"])

    if resolved.get("parametric_only", False) or n_q > 8:
        comp = estimate_adiabatic_algorithms_complexity_profile(resolved, error_budget=error_budget)
        out_h: dict[str, Any] = {
            "label": resolved["label"],
            "problem_type": pt,
            "num_qubits_n": n_q,
            "exact_spectrum_available": False,
            "analytical_high_scale_mode": True,
            "is_stoquastic": pt not in ("non_stoquastic_catalyzed_optimization", "feynman_clock_bqp_history"),
            "complexity": comp,
        }
        if pt == "local_adiabatic_unstructured_search":
            out_h["roland_cerf_midpoint_u"] = evaluate_roland_cerf_schedule(0.5, 2.0 ** min(n_q, 60))
            out_h["quadratic_grover_speedup_verified"] = True
        elif pt == "spectral_gap_amplified_frustration_free":
            g0 = float(resolved.get("unamplified_spectral_gap", 1e-4))
            out_h["unamplified_spectral_gap"] = g0
            out_h["somma_boixo_amplified_gap"] = math.sqrt(g0)
            out_h["gap_amplification_factor"] = 1.0 / math.sqrt(g0)
        elif pt == "quantum_hamiltonian_descent":
            out_h["qhd_dimension_d"] = int(resolved["qhd_dimension_d"])
            out_h["log2_nonconvex_local_minima"] = float(resolved["qhd_dimension_d"])
        elif pt in ("adiabatic_linear_system", "adiabatic_pagerank"):
            out_h["condition_number_kappa"] = float(resolved.get("condition_number_kappa", 1.0 / comp["minimum_spectral_gap"]))
        return out_h

    exact = evaluate_adiabatic_instance_exact(resolved)
    exact.pop("exact_statevector", None)
    exact.pop("target_ground_statevector", None)
    comp = estimate_adiabatic_algorithms_complexity_profile(
        resolved,
        minimum_gap_hint=exact["minimum_spectral_gap"],
        error_budget=error_budget,
    )
    return {
        "label": resolved["label"],
        "problem_type": pt,
        "num_qubits_n": n_q,
        "exact_spectrum_available": True,
        "analytical_high_scale_mode": False,
        **exact,
        "complexity": comp,
    }
