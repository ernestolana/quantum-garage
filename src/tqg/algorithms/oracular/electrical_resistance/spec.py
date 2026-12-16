"""Typed problem parameters, hyperparameters, resistive network builders, spectral/Cheeger
complexity profiles, and scalable graph-theoretic analyzer for *Electrical Resistance*
(`electrical_resistance`).

Synthesizes all oracular, quantum-walk, sparse-linear-system, and span-program paradigms in
the Quantum Algorithm Zoo entry *Electrical Resistance* and its foundational references:
1. **Wang's Quantum Walk & Augmented-Hyperedge Kernel Algorithms** for Electrical Network
   Analysis (`ENA-ER`, `ENA-P`, `ENA-V`, `ENA-C`) running in
   $\\mathrm{poly}(\\log n, d, c, 1/\\phi, 1/\\epsilon)$ time — an **exponential speedup** over
   $\\mathrm{poly}(n)$ classical solvers — together with the matching $\\Omega(1/\\sqrt{\\lambda_2})$
   quantum query lower bound on bounded-degree bottleneck networks
   [Wang, *Quantum Inf. Comput.* 17, 987–1026 (2017), `arXiv:1311.1851` [Zoo #210]].
2. **Quantum Linear System / Laplacian Pseudoinverse Solvers** $L_G \\mathbf{v} = \\mathbf{i}_{\\mathrm{ext}}$
   for node voltages, edge currents, dissipated Joule power, and effective resistance $R_{s,t}(G)$,
   spanning HHL phase-estimation inversion and $\\mathcal{O}(\\kappa \\log(1/\\epsilon))$ Chebyshev-QSVT
   Laplacian resolvents [Harrow, Hassidim & Lloyd, *PRL* 103, 150502 (2009) [Zoo #104];
   Childs, Kothari & Somma (2017) [Zoo #263]; Gilyén, Su, Low & Wiebe (2019) [Zoo #433]].
3. **Ito & Jeffery Approximate Span Programs in the Adjacency Query Model**, achieving
   $\\widetilde{\\mathcal{O}}(n \\sqrt{R_{s,t}} / \\epsilon^{3/2})$ and
   $\\widetilde{\\mathcal{O}}(n \\sqrt{R_{s,t} / \\lambda_2} / \\epsilon)$ time in $\\mathcal{O}(\\log n)$ space
   via scaled span-program witness-size estimation $w_+(G, \\mathcal{P}) = \\frac{1}{2} R_{s,t}(G)$
   [Ito & Jeffery, *Algorithmica* 81, 2158–2195 (2019), `arXiv:1507.00432` [Zoo #280];
   Belovs & Reichardt (2012); Belovs (2013); Piddock (2019); Apers & Piddock (2022)].
4. **Exact Kirchhoff, Thomson, Dirichlet, Foster, Rayleigh, Commute-Time & Kron Schur-Complement
   Dualities**, plus zero-Toffoli Walsh–Hadamard Fourier diagonalization on $N = 2^q$ hypercubes
   and $\\mathbb{Z}_2^q$ Cayley networks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

ALGO_SLUG = "electrical_resistance"

ElectricalNetworkProblemType = Literal[
    "effective_resistance",
    "dissipated_power",
    "node_voltage",
    "edge_current",
    "foster_leverage_trace",
    "st_connectivity_witness",
]

ElectricalResistanceSynthesisMethod = Literal[
    "auto",
    "wang_quantum_walk_kernel",
    "ito_jeffery_span_program",
    "hhl_laplacian_pseudoinverse",
    "qsvt_laplacian_resolvent",
    "electrical_flow_state_tomography",
    "heat_kernel_integrated_propagator",
    "cayley_hypercube_fourier_circuit",
    "series_parallel_star_mesh_reducer",
    "dqc1_foster_kirchhoff_trace",
    "effective_resistance_qae",
]


def _hypercube_edges(dim_q: int, generator_resistances: Sequence[float] | None = None) -> list[tuple[int, int, float]]:
    n_v = 1 << dim_q
    gen_r = list(generator_resistances) if generator_resistances is not None else [1.0] * dim_q
    edges: list[tuple[int, int, float]] = []
    for u in range(n_v):
        for b in range(dim_q):
            v = u ^ (1 << b)
            if u < v:
                edges.append((u, v, float(gen_r[b])))
    return edges


_NAMED_ELECTRICAL_NETWORKS: dict[str, dict[str, Any]] = {
    "wheatstone_bridge_unbalanced": {
        "canonical_name": "wheatstone_bridge_unbalanced_4v_5e",
        "network_family": "general_sparse",
        "default_problem_type": "effective_resistance",
        "num_vertices": 4,
        # Exact R_{0,3} = 170 / 71 = 2.3943661971830985 Ohm; bridge current i_{1->2} = +2 / 71 A (i_{2->1} = -2 / 71 A)
        "edges": [
            (0, 1, 1.0),
            (0, 2, 2.0),
            (1, 2, 5.0),
            (1, 3, 3.0),
            (2, 3, 4.0),
        ],
        "source_vertex": 0,
        "target_vertex": 3,
        "probe_vertices": (1, 2),
        "probe_edge": (1, 2),
    },
    "wheatstone_bridge_balanced": {
        "canonical_name": "wheatstone_bridge_balanced_4v_5e",
        "network_family": "general_sparse",
        "default_problem_type": "effective_resistance",
        "num_vertices": 4,
        # Balanced ratio 2/4 == 2/4 -> zero bridge current i_{1->2} = 0.0 A, R_{0,3} = (2+4) || (2+4) = 3.0 Ohm
        "edges": [
            (0, 1, 2.0),
            (0, 2, 2.0),
            (1, 2, 7.0),
            (1, 3, 4.0),
            (2, 3, 4.0),
        ],
        "source_vertex": 0,
        "target_vertex": 3,
        "probe_vertices": (1, 2),
        "probe_edge": (1, 2),
    },
    "resistor_cube_q3_body": {
        "canonical_name": "resistor_cube_q3_body_diagonal_8v_12e",
        "network_family": "cayley_z2",
        "default_problem_type": "effective_resistance",
        "num_vertices": 8,
        "cayley_dimension_q": 3,
        "generator_resistances": [1.0, 1.0, 1.0],
        "edges": _hypercube_edges(3),
        "source_vertex": 0,
        "target_vertex": 7,  # Exact R_{0,7} = 5/6 Ohm!
    },
    "resistor_cube_q3_face": {
        "canonical_name": "resistor_cube_q3_face_diagonal_8v_12e",
        "network_family": "cayley_z2",
        "default_problem_type": "effective_resistance",
        "num_vertices": 8,
        "cayley_dimension_q": 3,
        "generator_resistances": [1.0, 1.0, 1.0],
        "edges": _hypercube_edges(3),
        "source_vertex": 0,
        "target_vertex": 3,  # Exact R_{0,3} = 3/4 Ohm!
    },
    "resistor_cube_q3_edge": {
        "canonical_name": "resistor_cube_q3_adjacent_edge_8v_12e",
        "network_family": "cayley_z2",
        "default_problem_type": "effective_resistance",
        "num_vertices": 8,
        "cayley_dimension_q": 3,
        "generator_resistances": [1.0, 1.0, 1.0],
        "edges": _hypercube_edges(3),
        "source_vertex": 0,
        "target_vertex": 1,  # Exact R_{0,1} = 7/12 Ohm!
    },
    "hypercube_q4_antipodal": {
        "canonical_name": "hypercube_q4_antipodal_16v_32e",
        "network_family": "cayley_z2",
        "default_problem_type": "effective_resistance",
        "num_vertices": 16,
        "cayley_dimension_q": 4,
        "generator_resistances": [1.0, 1.0, 1.0, 1.0],
        "edges": _hypercube_edges(4),
        "source_vertex": 0,
        "target_vertex": 15,  # Exact R_{0,15} = 2/3 Ohm!
    },
    "cayley_z2_anisotropic_3d": {
        "canonical_name": "cayley_z2_anisotropic_cube_8v_12e",
        "network_family": "cayley_z2",
        "default_problem_type": "effective_resistance",
        "num_vertices": 8,
        "cayley_dimension_q": 3,
        "generator_resistances": [1.0, 2.0, 4.0],
        "edges": _hypercube_edges(3, [1.0, 2.0, 4.0]),
        "source_vertex": 0,
        "target_vertex": 7,
    },
    "series_parallel_diamond_4": {
        "canonical_name": "series_parallel_diamond_4v_4e",
        "network_family": "series_parallel",
        "default_problem_type": "effective_resistance",
        "num_vertices": 4,
        # Upper branch (1 + 2 = 3 Ohm) || Lower branch (2 + 4 = 6 Ohm) -> Exact R_{0,3} = 2.0 Ohm!
        "edges": [
            (0, 1, 1.0),
            (1, 3, 2.0),
            (0, 2, 2.0),
            (2, 3, 4.0),
        ],
        "source_vertex": 0,
        "target_vertex": 3,
    },
    "ladder_network_6": {
        "canonical_name": "resistive_ladder_3rung_6v_7e",
        "network_family": "series_parallel",
        "default_problem_type": "effective_resistance",
        "num_vertices": 6,
        "edges": [
            (0, 1, 2.0),
            (0, 2, 1.0),
            (1, 3, 1.0),
            (2, 3, 2.0),
            (2, 4, 1.0),
            (3, 5, 1.0),
            (4, 5, 2.0),
        ],
        "source_vertex": 0,
        "target_vertex": 1,
    },
    "complete_k4_unit": {
        "canonical_name": "complete_expander_k4_unit_4v_6e",
        "network_family": "complete_expander",
        "default_problem_type": "effective_resistance",
        "num_vertices": 4,
        "edges": [(u, v, 1.0) for u in range(4) for v in range(u + 1, 4)],
        "source_vertex": 0,
        "target_vertex": 3,  # Exact R_{0,3} = 2/4 = 0.5 Ohm!
    },
    "cycle_c6_ring": {
        "canonical_name": "resistor_ring_c6_6v_6e",
        "network_family": "cycle_ring",
        "default_problem_type": "effective_resistance",
        "num_vertices": 6,
        "edges": [(i, (i + 1) % 6, 1.0) for i in range(6)],
        "source_vertex": 0,
        "target_vertex": 3,  # Opposite nodes on C_6: 3 || 3 = 1.5 Ohm!
    },
    "disconnected_two_components_4": {
        "canonical_name": "disconnected_two_edges_4v_2e",
        "network_family": "disconnected",
        "default_problem_type": "st_connectivity_witness",
        "num_vertices": 4,
        "edges": [(0, 1, 1.0), (2, 3, 2.0)],
        "source_vertex": 0,
        "target_vertex": 3,  # Disconnected: R_{0,3} = +inf, span-program witness p_span = 0.0!
    },
    "wang_barbell_bottleneck_6": {
        "canonical_name": "wang_barbell_bottleneck_6v_7e",
        "network_family": "bottleneck_barbell",
        "default_problem_type": "effective_resistance",
        "num_vertices": 6,
        # Two K_3 cliques connected by a narrow bridge (2, 3) of resistance 4.0 Ohm [Wang 2017, Sec. 5]
        "edges": [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (0, 2, 1.0),
            (2, 3, 4.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (3, 5, 1.0),
        ],
        "source_vertex": 0,
        "target_vertex": 5,  # Exact R_{0,5} = 2/3 + 4 + 2/3 = 16/3 = 5.333333333333 Ohm!
        "probe_edge": (2, 3),
    },
}


def _parse_parametric_network(name: str) -> dict[str, Any] | None:
    """Resolve scalable parametric families (`hypercube_q14`, `complete_k500`, `cycle_c1000`,
    `path_p1000`, `wang_barbell_200`) analytically without allocating exponential edge lists
    when $N$ is large!
    """
    s = name.strip().lower()

    m_hq = re.fullmatch(r"hypercube_q(\d+)(?:_d(\d+))?", s)
    if m_hq:
        q_dim = max(1, int(m_hq.group(1)))
        ham_d = int(m_hq.group(2)) if m_hq.group(2) is not None else q_dim
        ham_d = max(1, min(q_dim, ham_d))
        n_v = 1 << q_dim
        t_v = (1 << ham_d) - 1
        out: dict[str, Any] = {
            "canonical_name": f"parametric_hypercube_q{q_dim}_dist{ham_d}",
            "network_family": "cayley_z2",
            "default_problem_type": "effective_resistance",
            "num_vertices": n_v,
            "num_edges_exact": q_dim * (1 << (q_dim - 1)),
            "max_degree": q_dim,
            "cayley_dimension_q": q_dim,
            "generator_resistances": [1.0] * q_dim,
            "source_vertex": 0,
            "target_vertex": t_v,
            "resistance_ratio_c": 1.0,
            "min_conductance": 1.0,
            "max_conductance": 1.0,
            # Normalized Laplacian spectral gap of Q_q is 2 / q; Cheeger expansion is 1 / q (for antipodal half-cuts: 2^{q-1} / (q * 2^{q-1}) = 1/q)!
            "normalized_spectral_gap": 2.0 / q_dim,
            "cheeger_expansion": 1.0 / q_dim,
            "laplacian_spectral_gap": 2.0,
            "laplacian_max_eigenvalue": 2.0 * q_dim,
        }
        if q_dim <= 7:
            out["edges"] = _hypercube_edges(q_dim)
        return out

    m_kn = re.fullmatch(r"complete_k(\d+)", s)
    if m_kn:
        n_v = max(2, int(m_kn.group(1)))
        out = {
            "canonical_name": f"parametric_complete_k{n_v}",
            "network_family": "complete_expander",
            "default_problem_type": "effective_resistance",
            "num_vertices": n_v,
            "num_edges_exact": n_v * (n_v - 1) // 2,
            "max_degree": n_v - 1,
            "source_vertex": 0,
            "target_vertex": n_v - 1,
            "resistance_ratio_c": 1.0,
            "min_conductance": 1.0,
            "max_conductance": 1.0,
            "normalized_spectral_gap": float(n_v) / float(n_v - 1),
            "cheeger_expansion": float((n_v + 1) // 2) / float(n_v - 1),
            "laplacian_spectral_gap": float(n_v),
            "laplacian_max_eigenvalue": float(n_v),
            "closed_form_effective_resistance": 2.0 / float(n_v),
        }
        if n_v <= 32:
            out["edges"] = [(u, v, 1.0) for u in range(n_v) for v in range(u + 1, n_v)]
        return out

    m_cn = re.fullmatch(r"cycle_c(\d+)", s)
    if m_cn:
        n_v = max(3, int(m_cn.group(1)))
        t_v = n_v // 2
        r_closed = float(t_v * (n_v - t_v)) / float(n_v)
        lam_l = 2.0 * (1.0 - math.cos(2.0 * math.pi / n_v))
        out = {
            "canonical_name": f"parametric_cycle_c{n_v}",
            "network_family": "cycle_ring",
            "default_problem_type": "effective_resistance",
            "num_vertices": n_v,
            "num_edges_exact": n_v,
            "max_degree": 2,
            "source_vertex": 0,
            "target_vertex": t_v,
            "resistance_ratio_c": 1.0,
            "min_conductance": 1.0,
            "max_conductance": 1.0,
            "normalized_spectral_gap": 0.5 * lam_l,
            "cheeger_expansion": 2.0 / float(2 * (n_v // 2)),
            "laplacian_spectral_gap": lam_l,
            "laplacian_max_eigenvalue": 4.0 if n_v % 2 == 0 else 2.0 * (1.0 - math.cos(2.0 * math.pi * (n_v // 2) / n_v)),
            "closed_form_effective_resistance": r_closed,
        }
        if n_v <= 128:
            out["edges"] = [(i, (i + 1) % n_v, 1.0) for i in range(n_v)]
        return out

    m_pn = re.fullmatch(r"path_p(\d+)", s)
    if m_pn:
        n_v = max(2, int(m_pn.group(1)))
        lam_l = 2.0 * (1.0 - math.cos(math.pi / n_v))
        out = {
            "canonical_name": f"parametric_path_p{n_v}",
            "network_family": "series_parallel",
            "default_problem_type": "effective_resistance",
            "num_vertices": n_v,
            "num_edges_exact": n_v - 1,
            "max_degree": 2 if n_v > 2 else 1,
            "source_vertex": 0,
            "target_vertex": n_v - 1,
            "resistance_ratio_c": 1.0,
            "min_conductance": 1.0,
            "max_conductance": 1.0,
            "normalized_spectral_gap": 1.0 - math.cos(math.pi / (n_v - 1)) if n_v > 2 else 2.0,
            "cheeger_expansion": 1.0 / float(n_v - 1),
            "laplacian_spectral_gap": lam_l,
            "laplacian_max_eigenvalue": 2.0 * (1.0 + math.cos(math.pi / n_v)),
            "closed_form_effective_resistance": float(n_v - 1),
        }
        if n_v <= 128:
            out["edges"] = [(i, i + 1, 1.0) for i in range(n_v - 1)]
        return out

    m_bb = re.fullmatch(r"wang_barbell_(\d+)", s)
    if m_bb:
        # Two degree-3 cycles/expanders of size m_half connected by a single bridge edge [Wang 2017, Sec. 5]
        n_half = max(3, int(m_bb.group(1)) // 2)
        n_v = 2 * n_half
        # Volume of each half is ~3 * n_half, cut across bridge has weight 1 -> Cheeger phi = 1 / (3 * n_half),
        # normalized spectral gap lambda_2 = Theta(1 / n_v^2) when two paths/rings meet at a bridge!
        # Specifically for two C_{n_half} rings joined by a unit bridge between n_half-1 and n_half:
        # R_{0, n_v-1}: on each C_{n_half}, distance from 0 to n_half-1 is 1 vs n_half-1 -> R_ring = (n_half-1)/n_half!
        r_lobe = float(n_half - 1) / float(n_half)
        r_total = 2.0 * r_lobe + 1.0
        phi_est = 1.0 / float(2 * n_half + 1)
        lam_norm_est = max(1e-12, 2.0 / float(n_v * n_v))
        out = {
            "canonical_name": f"wang_bottleneck_barbell_{n_v}v",
            "network_family": "bottleneck_barbell",
            "default_problem_type": "effective_resistance",
            "num_vertices": n_v,
            "num_edges_exact": 2 * n_half + 1,
            "max_degree": 3,
            "source_vertex": 0,
            "target_vertex": n_v - 1,
            "resistance_ratio_c": 1.0,
            "min_conductance": 1.0,
            "max_conductance": 1.0,
            "normalized_spectral_gap": lam_norm_est,
            "cheeger_expansion": phi_est,
            "laplacian_spectral_gap": 2.0 * lam_norm_est,
            "laplacian_max_eigenvalue": 5.0,
            "closed_form_effective_resistance": r_total,
        }
        if n_v <= 128:
            ed_bb = [(i, (i + 1) % n_half, 1.0) for i in range(n_half)]
            ed_bb += [(n_half + i, n_half + ((i + 1) % n_half), 1.0) for i in range(n_half)]
            ed_bb.append((n_half - 1, n_half, 1.0))
            out["edges"] = ed_bb
        return out

    return None


@dataclass(frozen=True)
class ElectricalResistanceParams:
    """Problem specification for *Electrical Resistance* (`electrical_resistance`)."""

    network: Any = "wheatstone_bridge_unbalanced"
    problem_type: ElectricalNetworkProblemType | None = None
    num_vertices: int | None = None
    edges: list[tuple[int, int, float]] | None = None
    source_vertex: int | None = None
    target_vertex: int | None = None
    probe_vertices: tuple[int, int] | None = None
    probe_edge: tuple[int, int] | None = None
    external_current: list[float] | None = None
    cayley_dimension_q: int | None = None
    generator_resistances: list[float] | None = None
    evaluation_angle: float | sp.Basic | None = None
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "full_register"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ElectricalResistanceParams":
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

        raw_edges = data.get("edges")
        parsed_edges: list[tuple[int, int, float]] | None = None
        if raw_edges is not None:
            parsed_edges = [
                (int(e[0]), int(e[1]), float(e[2]) if len(e) >= 3 else 1.0)
                for e in raw_edges
            ]

        pv = data.get("probe_vertices")
        parsed_pv = (int(pv[0]), int(pv[1])) if pv is not None else None
        pe = data.get("probe_edge")
        parsed_pe = (int(pe[0]), int(pe[1])) if pe is not None else None
        ext_i = [float(x) for x in data["external_current"]] if data.get("external_current") is not None else None
        gen_r = [float(x) for x in data["generator_resistances"]] if data.get("generator_resistances") is not None else None

        has_custom = any(
            x is not None for x in (parsed_edges, data.get("cayley_dimension_q"), gen_r)
        )
        default_net = None if has_custom else "wheatstone_bridge_unbalanced"

        return cls(
            network=data.get("network", default_net),
            problem_type=data.get("problem_type"),
            num_vertices=int(data["num_vertices"]) if data.get("num_vertices") is not None else None,
            edges=parsed_edges,
            source_vertex=int(data["source_vertex"]) if data.get("source_vertex") is not None else None,
            target_vertex=int(data["target_vertex"]) if data.get("target_vertex") is not None else None,
            probe_vertices=parsed_pv,
            probe_edge=parsed_pe,
            external_current=ext_i,
            cayley_dimension_q=int(data["cayley_dimension_q"]) if data.get("cayley_dimension_q") is not None else None,
            generator_resistances=gen_r,
            evaluation_angle=parsed_ang,
            quadrature=str(data.get("quadrature", "real")),  # type: ignore[arg-type]
            register_mode=str(data.get("register_mode", "dqc1_probe")),  # type: ignore[arg-type]
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass(frozen=True)
class ElectricalResistanceHyperparams:
    """Compilation & algorithmic tuning hyperparameters for *Electrical Resistance*."""

    method: ElectricalResistanceSynthesisMethod = "auto"
    error_budget: float = 1e-4
    walk_reg_lambda: float | None = None
    walk_qpe_bits: int = 5
    span_program_beta: float = 1.25
    span_qpe_bits: int = 5
    hhl_clock_qubits: int = 5
    qsvt_degree: int | None = None
    heat_kernel_quadrature_nodes: int = 12
    qae_ancillas: int = 4
    tapered_qpe_window: bool = True
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ElectricalResistanceHyperparams":
        return cls(
            method=str(data.get("method", "auto")),  # type: ignore[arg-type]
            error_budget=float(data.get("error_budget", 1e-4)),
            walk_reg_lambda=float(data["walk_reg_lambda"]) if data.get("walk_reg_lambda") is not None else None,
            walk_qpe_bits=int(data.get("walk_qpe_bits", 5)),
            span_program_beta=float(data.get("span_program_beta", 1.25)),
            span_qpe_bits=int(data.get("span_qpe_bits", 5)),
            hhl_clock_qubits=int(data.get("hhl_clock_qubits", 5)),
            qsvt_degree=int(data["qsvt_degree"]) if data.get("qsvt_degree") is not None else None,
            heat_kernel_quadrature_nodes=int(data.get("heat_kernel_quadrature_nodes", 12)),
            qae_ancillas=int(data.get("qae_ancillas", 4)),
            tapered_qpe_window=bool(data.get("tapered_qpe_window", True)),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def resolve_electrical_resistance_specification(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    problem_type: str | None = None,
    num_vertices: int | None = None,
    edges: Sequence[Sequence[float | int]] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    probe_vertices: tuple[int, int] | None = None,
    probe_edge: tuple[int, int] | None = None,
    external_current: Sequence[float] | None = None,
    cayley_dimension_q: int | None = None,
    generator_resistances: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Resolve named, parametric, or custom weighted graphs into a normalized resistive network specification."""
    base: dict[str, Any] = {}
    if isinstance(network, dict):
        base = dict(network)
    elif isinstance(network, str) and network.strip():
        key = network.strip().lower()
        if key in _NAMED_ELECTRICAL_NETWORKS:
            base = dict(_NAMED_ELECTRICAL_NETWORKS[key])
        else:
            parsed_p = _parse_parametric_network(key)
            if parsed_p is not None:
                base = parsed_p
            else:
                raise ValueError(
                    f"Unknown Electrical Resistance network '{network}'. "
                    f"Available named presets: {sorted(_NAMED_ELECTRICAL_NETWORKS.keys())} "
                    f"(plus parametric 'hypercube_q<d>', 'complete_k<n>', 'cycle_c<n>', 'path_p<n>', 'wang_barbell_<n>')."
                )

    q_cayley = int(cayley_dimension_q) if cayley_dimension_q is not None else base.get("cayley_dimension_q")
    gen_res = (
        [float(x) for x in generator_resistances]
        if generator_resistances is not None
        else (list(base["generator_resistances"]) if base.get("generator_resistances") is not None else None)
    )
    if q_cayley is not None and edges is None and "edges" not in base:
        if gen_res is None:
            gen_res = [1.0] * q_cayley
        base["cayley_dimension_q"] = q_cayley
        base["generator_resistances"] = gen_res
        base["network_family"] = "cayley_z2"
        base["num_vertices"] = 1 << q_cayley
        base["num_edges_exact"] = q_cayley * (1 << (q_cayley - 1))
        base["max_degree"] = q_cayley
        if q_cayley <= 7:
            base["edges"] = _hypercube_edges(q_cayley, gen_res)

    raw_ed = edges if edges is not None else base.get("edges")
    norm_edges: list[tuple[int, int, float]] | None = None
    if raw_ed is not None:
        # Combine parallel edges between the same unordered pair {u, v} via parallel conductance addition w = sum(1/r)!
        cond_map: dict[tuple[int, int], float] = {}
        max_v_seen = -1
        for item in raw_ed:
            u_i, v_i = int(item[0]), int(item[1])
            r_val = float(item[2]) if len(item) >= 3 else 1.0
            if r_val <= 0.0:
                raise ValueError(f"Edge resistance must be strictly positive; got {r_val} on ({u_i}, {v_i}).")
            max_v_seen = max(max_v_seen, u_i, v_i)
            if u_i == v_i:
                continue
            pair = (min(u_i, v_i), max(u_i, v_i))
            cond_map[pair] = cond_map.get(pair, 0.0) + (1.0 / r_val)
        norm_edges = [(u_p, v_p, 1.0 / w_p) for (u_p, v_p), w_p in sorted(cond_map.items())]
        n_v = int(num_vertices) if num_vertices is not None else int(base.get("num_vertices", max(2, max_v_seen + 1)))
    else:
        n_v = int(num_vertices) if num_vertices is not None else int(base.get("num_vertices", 8))

    s_v = int(source_vertex) if source_vertex is not None else int(base.get("source_vertex", 0))
    t_v = int(target_vertex) if target_vertex is not None else int(base.get("target_vertex", n_v - 1))
    if not (0 <= s_v < n_v and 0 <= t_v < n_v):
        raise ValueError(f"source_vertex={s_v} and target_vertex={t_v} must lie in [0, {n_v - 1}].")

    pt = str(problem_type or base.get("default_problem_type", "effective_resistance"))
    fam = str(base.get("network_family", "general_sparse"))

    pv = probe_vertices if probe_vertices is not None else base.get("probe_vertices", (s_v, t_v))
    pv = (int(pv[0]), int(pv[1]))
    pe_raw = probe_edge if probe_edge is not None else base.get("probe_edge")
    if pe_raw is None and norm_edges:
        pe_raw = (norm_edges[0][0], norm_edges[0][1])
    pe = (int(pe_raw[0]), int(pe_raw[1])) if pe_raw is not None else (s_v, t_v)

    if external_current is not None:
        ext_vec = np.asarray(external_current, dtype=float)
        if ext_vec.shape != (n_v,):
            raise ValueError(f"external_current length {len(ext_vec)} must match num_vertices={n_v}.")
        if abs(float(np.sum(ext_vec))) > 1e-9:
            raise ValueError("external_current must satisfy Kirchhoff conservation sum_v i_ext(v) == 0 (i_ext perp 1).")
    elif n_v <= 4096:
        ext_vec = np.zeros(n_v, dtype=float)
        if s_v != t_v:
            ext_vec[s_v] = 1.0
            ext_vec[t_v] = -1.0
    else:
        ext_vec = None

    if norm_edges is not None:
        m_e = len(norm_edges)
        deg_counts = [0] * n_v
        conds = [1.0 / r_e for _, _, r_e in norm_edges]
        for u_i, v_i, _ in norm_edges:
            deg_counts[u_i] += 1
            deg_counts[v_i] += 1
        max_deg = max(deg_counts, default=0)
        w_min = min(conds) if conds else 1.0
        w_max = max(conds) if conds else 1.0
        c_ratio = w_max / max(w_min, 1e-30)
        r_sum_ub = float(sum(r_e for _, _, r_e in norm_edges)) if norm_edges else 1.0
    else:
        m_e = int(base.get("num_edges_exact", n_v))
        max_deg = int(base.get("max_degree", 3))
        if gen_res:
            conds_g = [1.0 / r_g for r_g in gen_res]
            w_min = min(conds_g)
            w_max = max(conds_g)
            c_ratio = w_max / max(w_min, 1e-30)
            r_sum_ub = float(sum(gen_res))
        else:
            w_min = float(base.get("min_conductance", 1.0))
            w_max = float(base.get("max_conductance", 1.0))
            c_ratio = float(base.get("resistance_ratio_c", 1.0))
            r_sum_ub = float(n_v)

    label = str(base.get("canonical_name", f"custom_electrical_network_{n_v}v_{m_e}e"))

    out_spec: dict[str, Any] = {
        "label": label,
        "network_family": fam,
        "problem_type": pt,
        "num_vertices": n_v,
        "num_edges": m_e,
        "edges": norm_edges,
        "max_degree": max_deg,
        "min_conductance": w_min,
        "max_conductance": w_max,
        "resistance_ratio_c": c_ratio,
        "resistance_upper_bound": max(1e-9, r_sum_ub),
        "source_vertex": s_v,
        "target_vertex": t_v,
        "probe_vertices": pv,
        "probe_edge": pe,
        "external_current": ext_vec,
    }
    if q_cayley is not None:
        out_spec["cayley_dimension_q"] = q_cayley
        out_spec["generator_resistances"] = gen_res if gen_res is not None else [1.0] * q_cayley
    for k_opt in (
        "normalized_spectral_gap",
        "cheeger_expansion",
        "laplacian_spectral_gap",
        "laplacian_max_eigenvalue",
        "closed_form_effective_resistance",
    ):
        if k_opt in base:
            out_spec[k_opt] = base[k_opt]
    return out_spec


def estimate_electrical_resistance_complexity_profile(
    resolved: dict[str, Any],
    *,
    normalized_spectral_gap: float | None = None,
    cheeger_expansion: float | None = None,
    effective_resistance_hint: float | None = None,
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Compute exact asymptotic & concrete query/time complexity bounds across Wang `[210]`,
    HHL/QSVT `[104, 263]`, and Ito–Jeffery `[280]` approximate span-program models.
    """
    n_v = max(2, int(resolved["num_vertices"]))
    m_e = max(1, int(resolved["num_edges"]))
    d_max = max(1, int(resolved["max_degree"]))
    c_rat = max(1.0, float(resolved["resistance_ratio_c"]))
    eps = max(1e-12, float(error_budget))

    lam_norm = float(
        normalized_spectral_gap
        if normalized_spectral_gap is not None
        else resolved.get("normalized_spectral_gap", max(1.0 / (n_v * n_v), 2.0 / n_v))
    )
    lam_norm = max(1e-12, lam_norm)
    phi = float(
        cheeger_expansion
        if cheeger_expansion is not None
        else resolved.get("cheeger_expansion", max(0.5 * lam_norm, min(1.0, math.sqrt(0.5 * lam_norm))))
    )
    phi = max(1e-12, phi)
    r_eff = float(
        effective_resistance_hint
        if effective_resistance_hint is not None and math.isfinite(effective_resistance_hint)
        else resolved.get("closed_form_effective_resistance", max(1.0 / d_max, 1.0))
    )
    r_eff = max(1e-9, r_eff)

    log_n = max(1.0, math.log2(n_v))
    kappa_lap = max(1.0, 2.0 * c_rat * d_max / lam_norm)

    # 1. Wang [Zoo #210] Quantum Walk ENA-ER / ENA-P complexity: O~(d * sqrt(c) / (lambda^{3/2} * eps) * polylog(N))
    wang_walk_queries = float(d_max * math.sqrt(c_rat) / ((lam_norm ** 1.5) * eps) * log_n)
    # 2. Wang [Zoo #210] QLSA (HHL [Zoo #104]) ENA-V / ENA-ER complexity: O~(c * d^3 / (lambda^3 * eps^2) * polylog(N))
    wang_qlsa_queries = float(c_rat * (d_max ** 3) / ((lam_norm ** 3) * (eps ** 2)) * log_n)
    # 3. Modern QSVT / CKS [Zoo #263, #433] + QAE [Zoo #18] Laplacian solver: O~(kappa * log(1/eps) / eps)
    qsvt_laplacian_queries = float(kappa_lap * math.log(2.0 / eps) / eps)
    # 4. Ito & Jeffery [Zoo #280] Adjacency-Model Approximate Span Program bounds:
    ij_effective_gap_time = float(n_v * math.sqrt(r_eff) / (eps ** 1.5) * log_n)
    ij_spectral_gap_time = float(n_v * math.sqrt(r_eff / max(1e-12, lam_norm * d_max)) / eps * log_n)
    # 5. Classical Spielman-Teng nearly-linear Laplacian solver: O~(m * log(1/eps)) = Omega(n)
    classical_spielman_teng_ops = float(max(n_v, m_e) * (log_n ** 2) * math.log(2.0 / eps))
    # 6. Wang [Zoo #210, Theorem 8] Quantum Query Lower Bound: Omega(1 / sqrt(lambda_2(L_norm)))
    wang_quantum_lower_bound = float(1.0 / math.sqrt(lam_norm))

    return {
        "num_vertices_n": n_v,
        "num_edges_m": m_e,
        "max_degree_d": d_max,
        "resistance_ratio_c": c_rat,
        "normalized_spectral_gap_lambda": lam_norm,
        "cheeger_expansion_phi": phi,
        "laplacian_condition_number_upper_bound": kappa_lap,
        "space_qubits_sparse_oracle": int(math.ceil(math.log2(max(2, n_v))) + math.ceil(math.log2(max(2, d_max + 1))) + 4),
        "wang_quantum_walk_query_estimate": wang_walk_queries,
        "wang_hhl_qlsa_query_estimate": wang_qlsa_queries,
        "qsvt_laplacian_query_estimate": qsvt_laplacian_queries,
        "ito_jeffery_adjacency_effective_gap_bound": ij_effective_gap_time,
        "ito_jeffery_adjacency_spectral_gap_bound": ij_spectral_gap_time,
        "wang_spectral_gap_lower_bound_queries": wang_quantum_lower_bound,
        "classical_spielman_teng_ops_estimate": classical_spielman_teng_ops,
        "in_exponential_speedup_expander_regime": bool(
            n_v >= 16 and d_max <= max(6, int(2 * log_n)) and lam_norm >= 1.0 / max(4.0, (log_n ** 2))
        ),
    }


def analyze_electrical_resistance(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    problem_type: str | None = None,
    num_vertices: int | None = None,
    edges: Sequence[Sequence[float | int]] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    probe_vertices: tuple[int, int] | None = None,
    probe_edge: tuple[int, int] | None = None,
    external_current: Sequence[float] | None = None,
    cayley_dimension_q: int | None = None,
    generator_resistances: Sequence[float] | None = None,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive graph-theoretic, Kirchhoff/Thomson/Dirichlet/Foster, and quantum-complexity
    analyzer for *Electrical Resistance* (`electrical_resistance`).

    - Computes exact effective resistance $R_{s,t}(G)$, effective conductance $C_{s,t}(G)$, node
      potentials $\\mathbf{v} = L_G^+ \\mathbf{i}_{\\mathrm{ext}}$, edge currents $\\mathbf{i}$, and dissipated Joule power $\\mathcal{E}(\\mathbf{i})$.
    - Certifies **Thomson's Principle**, **Dirichlet's Dual Principle**, **Foster's Theorem**
      ($\\sum_{e \\in E} w_e R_e(G) = n - c_{\\mathrm{comp}}(G)$), **Kirchhoff's All-Minors Matrix-Tree Ratio**
      ($R_{s,t}(G) = \\tau(G / \\{s,t\\}) / \\tau(G)$), **Cheeger's Conductance Inequality**
      ($\\phi(G)^2 / 2 \\le \\lambda_2(\\mathcal{L}_G) \\le 2\\phi(G)$), **Kron Schur-Complement Invariance**,
      **Metric Triangle Inequality**, and **Random-Walk Commute Time** $\\kappa(s,t) = 2 W_{\\mathrm{tot}} R_{s,t}(G)$.
    - Scales analytically to **$N = 2^{50} > 10^{15}$ vertices** on hypercubes / $\\mathbb{Z}_2^q$ Cayley
      networks (in $\\mathcal{O}(q^2)$ time) and $N = 10{,}000+$ vertices on parametric expander, ring,
      path, and Wang bottleneck-barbell families without dense $N \\times N$ matrices!
    """
    from tqg.algorithms.oracular.electrical_resistance.common import (
        evaluate_cayley_z2_resistance_exact,
        evaluate_electrical_network_exact,
    )

    resolved = resolve_electrical_resistance_specification(
        network,
        problem_type=problem_type,
        num_vertices=num_vertices,
        edges=edges,
        source_vertex=source_vertex,
        target_vertex=target_vertex,
        probe_vertices=probe_vertices,
        probe_edge=probe_edge,
        external_current=external_current,
        cayley_dimension_q=cayley_dimension_q,
        generator_resistances=generator_resistances,
    )
    n_v = int(resolved["num_vertices"])
    fam = str(resolved["network_family"])
    pt = str(resolved["problem_type"])

    # Fast exact O(q^2) / O(2^q) analytical path for large Hypercube / Z_2^q Cayley networks (q > 7 -> N >= 256 up to 2^50+!)
    if fam == "cayley_z2" and resolved.get("edges") is None and "cayley_dimension_q" in resolved:
        q_dim = int(resolved["cayley_dimension_q"])
        gen_r = resolved["generator_resistances"]
        cay_info = evaluate_cayley_z2_resistance_exact(
            q_dim,
            gen_r,
            resolved["source_vertex"],
            resolved["target_vertex"],
        )
        comp = estimate_electrical_resistance_complexity_profile(
            resolved,
            normalized_spectral_gap=cay_info["normalized_spectral_gap"],
            cheeger_expansion=cay_info["cheeger_expansion"],
            effective_resistance_hint=cay_info["effective_resistance"],
            error_budget=error_budget,
        )
        return {
            "label": resolved["label"],
            "network_family": fam,
            "problem_type": pt,
            "exact_available": True,
            "analytical_cayley_formula": True,
            **cay_info,
            "complexity": comp,
        }

    # Scalable analytical path for large non-Cayley parametric networks (n_v > 128)
    if resolved.get("edges") is None or n_v > 256:
        r_cf = resolved.get("closed_form_effective_resistance")
        comp = estimate_electrical_resistance_complexity_profile(
            resolved,
            effective_resistance_hint=r_cf,
            error_budget=error_budget,
        )
        lam_n = comp["normalized_spectral_gap_lambda"]
        phi_g = comp["cheeger_expansion_phi"]
        return {
            "label": resolved["label"],
            "network_family": fam,
            "problem_type": pt,
            "num_vertices": n_v,
            "num_edges": int(resolved["num_edges"]),
            "max_degree": int(resolved["max_degree"]),
            "source_vertex": int(resolved["source_vertex"]),
            "target_vertex": int(resolved["target_vertex"]),
            "exact_available": r_cf is not None,
            "effective_resistance": float(r_cf) if r_cf is not None else None,
            "effective_conductance": (1.0 / float(r_cf)) if (r_cf is not None and r_cf > 0) else None,
            "normalized_spectral_gap": lam_n,
            "cheeger_expansion": phi_g,
            "cheeger_inequality_verified": bool(0.5 * (phi_g ** 2) - 1e-9 <= lam_n <= 2.0 * phi_g + 1e-9),
            "foster_leverage_sum": float(n_v - 1),
            "complexity": comp,
        }

    exact = evaluate_electrical_network_exact(
        n_v,
        resolved["edges"],
        source_vertex=resolved["source_vertex"],
        target_vertex=resolved["target_vertex"],
        probe_vertices=resolved["probe_vertices"],
        probe_edge=resolved["probe_edge"],
        external_current=resolved["external_current"],
    )
    comp = estimate_electrical_resistance_complexity_profile(
        resolved,
        normalized_spectral_gap=exact["normalized_spectral_gap"] if exact["normalized_spectral_gap"] > 0 else 1e-9,
        cheeger_expansion=exact["cheeger_expansion"] if exact["cheeger_expansion"] > 0 else 1e-9,
        effective_resistance_hint=exact["effective_resistance"],
        error_budget=error_budget,
    )
    return {
        "label": resolved["label"],
        "network_family": fam,
        "problem_type": pt,
        "exact_available": True,
        **exact,
        "complexity": comp,
    }
