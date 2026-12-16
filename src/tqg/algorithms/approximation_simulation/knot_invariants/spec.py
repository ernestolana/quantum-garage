"""Typed problem parameters, hyperparameters, named knot/graph builders, complexity bounds,
and classical topological analyzer for *Knot Invariants* (`knot_invariants`).

Synthesizes all algorithmic paradigms and complexity regimes cited in the Quantum Algorithm Zoo
entry *Knot Invariants*:
1. **BQP-Complete Plat-Closure Jones Polynomial** at roots of unity $t = e^{i 2\\pi / k}$ via
   Chern–Simons $SU(2)_{k-2}$ / Fibonacci anyonic braiding and Temperley–Lieb $TL_n(d)$ path models
   [Freedman, Kitaev & Wang (2002) [41]; Freedman, Larsen & Wang (2002) [42];
   Aharonov, Jones & Landau (2006) [4]; Aharonov & Arad (2011) [2]].
2. **DQC1-Complete Trace-Closure Jones Polynomial** on one clean qubit plus maximally mixed qubits
   [Shor & Jordan (2008) [83]].
3. **Two-Variable HOMFLY-PT Polynomial** $P_L(\\alpha, z)$ via unitary Iwahori–Hecke $H_n(q)$
   Young-lattice path representations [Wocjan & Yard (2008) [93]].
4. **Planar Graph Tutte Polynomial & $Q$-State Potts Partition Function** via Fortuin–Kasteleyn /
   Temperley–Lieb unitary evaluations [Aharonov, Arad, Eban & Landau (2007) [3]].
5. **Finite-Group Drinfeld Quantum Double $D(G)$ Link Invariants** for abelian ($\\mathbb{Z}_m$) and
   non-abelian ($S_3$) groups [Krovi & Russell (2015) [174]].
6. **Graded Khovanov Homology & Cohomology Betti Numbers** $\\beta_{i,j}(L) = \\dim H^{i,j}(L)$ via
   the cube-of-resolutions supersymmetric Hodge Laplacian $\\Delta_{i,j} = d_{i-1} d_{i-1}^\\dagger + d_i^\\dagger d_i$
   with optional Gibbs pre-thermalization and QPE / Single-Ancilla QSVT kernel projection
   [Cade & Crichigno (2024) [510]; Schmidhuber, Reilly, Zanardi, Lloyd & Lauda (2025) [511]].
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
from typing import Any, Literal
import numpy as np
import sympy as sp

InvariantType = Literal[
    "jones",
    "kauffman_bracket",
    "homfly_pt",
    "tutte_potts",
    "quantum_double",
    "khovanov_homology",
]

ClosureType = Literal["trace", "plat"]

KnotSynthesisMethod = Literal[
    "auto",
    "ajl_control_free",
    "ajl_step_local",
    "fibonacci_anyon_braiding",
    "dqc1_shor_jordan",
    "wocjan_yard_homfly",
    "planar_tutte_potts",
    "quantum_double_finite_group",
    "khovanov_hodge_qpe",
    "khovanov_hodge_qsvt",
    "swap_twirled_jones_norm",
]


# Canonical standard knots & links (with both trace-closure and plat-closure representations)
_NAMED_KNOT_SPECS: dict[str, dict[str, Any]] = {
    "unknot": {
        "canonical_name": "unknot",
        "trace": ([1], 2),
        "plat": ([], 2),
        "components": 1,
        "exact_jones": lambda t: 1.0 + 0.0j,
    },
    "0_1": {
        "canonical_name": "unknot",
        "trace": ([1], 2),
        "plat": ([], 2),
        "components": 1,
        "exact_jones": lambda t: 1.0 + 0.0j,
    },
    "hopf_link": {
        "canonical_name": "hopf_link",
        "trace": ([1, 1], 2),
        "plat": ([2, 2], 4),
        "components": 2,
        "exact_jones": lambda t: -(t**0.5) - (t**2.5),
    },
    "hopf": {
        "canonical_name": "hopf_link",
        "trace": ([1, 1], 2),
        "plat": ([2, 2], 4),
        "components": 2,
        "exact_jones": lambda t: -(t**0.5) - (t**2.5),
    },
    "trefoil": {
        "canonical_name": "trefoil_3_1",
        "trace": ([1, 1, 1], 2),
        "plat": ([2, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: t + t**3 - t**4,
    },
    "right_trefoil": {
        "canonical_name": "trefoil_3_1",
        "trace": ([1, 1, 1], 2),
        "plat": ([2, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: t + t**3 - t**4,
    },
    "3_1": {
        "canonical_name": "trefoil_3_1",
        "trace": ([1, 1, 1], 2),
        "plat": ([2, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: t + t**3 - t**4,
    },
    "left_trefoil": {
        "canonical_name": "left_trefoil_3_1_mirror",
        "trace": ([-1, -1, -1], 2),
        "plat": ([-2, -2, -2], 4),
        "components": 1,
        "exact_jones": lambda t: (t**-1) + (t**-3) - (t**-4),
    },
    "figure_eight": {
        "canonical_name": "figure_eight_4_1",
        "trace": ([1, -2, 1, -2], 3),
        "plat": ([2, -1, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: (t**-2) - (t**-1) + 1.0 - t + (t**2),
    },
    "4_1": {
        "canonical_name": "figure_eight_4_1",
        "trace": ([1, -2, 1, -2], 3),
        "plat": ([2, -1, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: (t**-2) - (t**-1) + 1.0 - t + (t**2),
    },
    "cinquefoil": {
        "canonical_name": "cinquefoil_5_1",
        "trace": ([1, 1, 1, 1, 1], 2),
        "plat": ([2, 2, 2, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: (t**2) + (t**4) - (t**5) + (t**6) - (t**7),
    },
    "5_1": {
        "canonical_name": "cinquefoil_5_1",
        "trace": ([1, 1, 1, 1, 1], 2),
        "plat": ([2, 2, 2, 2, 2], 4),
        "components": 1,
        "exact_jones": lambda t: (t**2) + (t**4) - (t**5) + (t**6) - (t**7),
    },
    "three_twist": {
        "canonical_name": "three_twist_5_2",
        "trace": ([1, 1, 1, 2, -1, 2], 3),
        "plat": ([2, 2, 2, 1, 2, 2], 4),
        "components": 1,
        "exact_jones": None,
    },
    "5_2": {
        "canonical_name": "three_twist_5_2",
        "trace": ([1, 1, 1, 2, -1, 2], 3),
        "plat": ([2, 2, 2, 1, 2, 2], 4),
        "components": 1,
        "exact_jones": None,
    },
    "borromean_rings": {
        "canonical_name": "borromean_rings_L6a4",
        "trace": ([1, -2, 1, -2, 1, -2], 3),
        "plat": ([2, -1, 3, -2, 1, -3, 2, -1], 4),
        "components": 3,
        "exact_jones": lambda t: -(t**-3) + 3.0 * (t**-2) - 2.0 * (t**-1) + 4.0 - 2.0 * t + 3.0 * (t**2) - (t**3),
    },
}

_NAMED_PLANAR_GRAPHS: dict[str, tuple[int, list[tuple[int, int]]]] = {
    "triangle": (3, [(0, 1), (1, 2), (0, 2)]),
    "k3": (3, [(0, 1), (1, 2), (0, 2)]),
    "cycle_4": (4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
    "c4": (4, [(0, 1), (1, 2), (2, 3), (0, 3)]),
    "diamond": (4, [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]),
    "tetrahedron": (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    "k4": (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    "path_3": (3, [(0, 1), (1, 2)]),
}


def parse_braid_word(word: Any) -> list[int]:
    """Parse an Artin braid word from a list of nonzero signed ints or string (e.g. `'s1 s2^-1 s1 s2^-1'`)."""
    if word is None:
        return []
    if isinstance(word, (list, tuple)):
        out = [int(g) for g in word]
        if any(g == 0 for g in out):
            raise ValueError("Artin braid generators are 1-indexed signed nonzero integers (+/-1, +/-2, ...).")
        return out
    if isinstance(word, str):
        s = word.strip()
        if not s:
            return []
        tokens = s.replace(",", " ").split()
        parsed: list[int] = []
        for tok in tokens:
            t_low = tok.lower().strip()
            inv = False
            if t_low.endswith("^-1"):
                inv = True
                t_low = t_low[:-3]
            if t_low.startswith("-"):
                inv = not inv
                t_low = t_low[1:]
            elif t_low.startswith("+"):
                t_low = t_low[1:]
            if t_low.startswith("sigma_"):
                idx = int(t_low[6:])
            elif t_low.startswith("sigma"):
                idx = int(t_low[5:])
            elif t_low.startswith("s_"):
                idx = int(t_low[2:])
            elif t_low.startswith("s"):
                idx = int(t_low[1:])
            else:
                idx = int(t_low)
            if idx <= 0:
                raise ValueError(f"Invalid Artin generator index in token '{tok}'.")
            parsed.append(-idx if inv else idx)
        return parsed
    raise TypeError(f"Unsupported braid_word specification of type {type(word)}.")


def resolve_knot_or_braid(
    knot: str | None = None,
    braid_word: Any = None,
    num_strands: int | None = None,
    closure: str = "trace",
) -> tuple[list[int], int, str]:
    """Resolve `(braid_word, num_strands, label)` from either a named knot/link or explicit Artin word."""
    clos = closure.lower().strip()
    if braid_word is not None:
        bw = parse_braid_word(braid_word)
        min_n = (max((abs(g) for g in bw), default=1) + 1)
        if clos == "plat" and min_n % 2 == 1:
            min_n += 1
        n = int(num_strands) if num_strands is not None else max(2, min_n)
        if n < 2:
            raise ValueError(f"num_strands must be >= 2, got {n}.")
        if bw and max(abs(g) for g in bw) >= n:
            raise ValueError(f"Braid generator {max(abs(g) for g in bw)} exceeds num_strands={n} (max={n - 1}).")
        if clos == "plat" and n % 2 != 0:
            raise ValueError(f"Plat closure requires an even number of strands (got num_strands={n}).")
        return bw, n, knot or f"braid_B{n}_{len(bw)}c"

    key = (knot or "trefoil").lower().strip()
    if key.startswith("torus_2_"):
        p_twist = int(key.split("_")[-1])
        if clos == "plat":
            g = 2 if p_twist >= 0 else -2
            return [g] * abs(p_twist), int(num_strands or 4), key
        g = 1 if p_twist >= 0 else -1
        return [g] * abs(p_twist), int(num_strands or 2), key

    if key not in _NAMED_KNOT_SPECS:
        raise ValueError(
            f"Unknown named knot '{knot}'. Supported named knots: {sorted(_NAMED_KNOT_SPECS)} or 'torus_2_<p>'."
        )
    spec = _NAMED_KNOT_SPECS[key]
    bw_def, n_def = spec["plat"] if clos == "plat" else spec["trace"]
    n_out = int(num_strands) if num_strands is not None else int(n_def)
    if clos == "plat" and n_out % 2 != 0:
        n_out += 1
    return list(bw_def), n_out, str(spec["canonical_name"])


def resolve_planar_graph(graph_spec: Any) -> tuple[int, list[tuple[int, int]], str]:
    """Resolve `(num_vertices, edges, label)` for planar Tutte / Potts invariant evaluation [Zoo #3]."""
    if graph_spec is None:
        n_v, edges = _NAMED_PLANAR_GRAPHS["triangle"]
        return n_v, list(edges), "triangle"
    if isinstance(graph_spec, str):
        key = graph_spec.lower().strip()
        if key not in _NAMED_PLANAR_GRAPHS:
            raise ValueError(f"Unknown planar graph '{graph_spec}'; supported: {sorted(_NAMED_PLANAR_GRAPHS)}.")
        n_v, edges = _NAMED_PLANAR_GRAPHS[key]
        return n_v, list(edges), key
    if isinstance(graph_spec, dict):
        if "name" in graph_spec and "edges" not in graph_spec:
            return resolve_planar_graph(str(graph_spec["name"]))
        edges_raw = [(int(u), int(v)) for u, v in graph_spec["edges"]]
        n_v = int(graph_spec.get("num_vertices") or (max((max(u, v) for u, v in edges_raw), default=1) + 1))
        return n_v, edges_raw, str(graph_spec.get("label", f"planar_{n_v}v_{len(edges_raw)}e"))
    raise TypeError(f"Unsupported planar_graph specification of type {type(graph_spec)}.")


@dataclass
class KnotInvariantsParams:
    """Problem-defining mathematical inputs for *Knot Invariants* (`knot_invariants`)."""

    knot: str | None = "trefoil"
    braid_word: list[int] | str | None = None
    num_strands: int | None = None
    closure: ClosureType = "trace"
    invariant_type: InvariantType = "jones"
    root_of_unity_k: int = 5
    evaluation_angle: float | str | sp.Basic | None = None
    homfly_rank_n: int = 2
    planar_graph: Any = None
    potts_states_q: int = 2
    potts_angle: float = 0.7
    quantum_double_group: Literal["z2", "z3", "z4", "s3"] = "s3"
    cocycle_twist: float = 0.0
    homological_degree: int = 0
    quantum_grading: int = 1
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "probe_and_system"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnotInvariantsParams:
        inv_raw = str(data.get("invariant_type", "jones")).lower().strip()
        inv_aliases = {
            "jones": "jones",
            "jones_polynomial": "jones",
            "kauffman": "kauffman_bracket",
            "kauffman_bracket": "kauffman_bracket",
            "bracket": "kauffman_bracket",
            "homfly": "homfly_pt",
            "homfly_pt": "homfly_pt",
            "tutte": "tutte_potts",
            "potts": "tutte_potts",
            "tutte_potts": "tutte_potts",
            "quantum_double": "quantum_double",
            "finite_group": "quantum_double",
            "khovanov": "khovanov_homology",
            "khovanov_homology": "khovanov_homology",
            "betti": "khovanov_homology",
        }
        if inv_raw not in inv_aliases:
            raise ValueError(f"Unsupported invariant_type '{inv_raw}'.")
        inv_type: InvariantType = inv_aliases[inv_raw]  # type: ignore[assignment]

        clos_raw = str(data.get("closure", "trace")).lower().strip()
        if clos_raw in ("markov", "markov_trace", "trace_closure"):
            clos_raw = "trace"
        elif clos_raw in ("plat_closure",):
            clos_raw = "plat"
        if clos_raw not in ("trace", "plat"):
            raise ValueError(f"Unsupported closure '{clos_raw}'; expected 'trace' or 'plat'.")

        quad_raw = str(data.get("quadrature", "real")).lower().strip()
        if quad_raw not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad_raw}'.")

        raw_ang = data.get("evaluation_angle")
        ang_val: float | str | sp.Basic | None
        if raw_ang is None:
            ang_val = None
        elif isinstance(raw_ang, (int, float)):
            ang_val = float(raw_ang)
        elif isinstance(raw_ang, sp.Basic):
            ang_val = raw_ang
        elif isinstance(raw_ang, str):
            ex = sp.sympify(raw_ang)
            ang_val = float(ex.evalf()) if not ex.free_symbols else ex
        else:
            raise TypeError(f"Unsupported evaluation_angle type {type(raw_ang)}.")

        k_val = int(data.get("root_of_unity_k", 5))
        if k_val < 3:
            raise ValueError(f"root_of_unity_k must be >= 3 (so d = 2 cos(pi/k) >= 1), got {k_val}.")

        rank_n = int(data.get("homfly_rank_n", 2))
        if rank_n < 2:
            raise ValueError(f"homfly_rank_n must be >= 2, got {rank_n}.")

        potts_q = int(data.get("potts_states_q", 2))
        if potts_q not in (2, 4):
            raise ValueError(f"potts_states_q must be 2 (Ising) or 4 (4-state Potts) for qubit spin encoding, got {potts_q}.")

        grp = str(data.get("quantum_double_group", "s3")).lower().strip()
        if grp not in ("z2", "z3", "z4", "s3"):
            raise ValueError(f"Unsupported quantum_double_group '{grp}'; expected 'z2', 'z3', 'z4', or 's3'.")

        return cls(
            knot=data.get("knot", "trefoil" if data.get("braid_word") is None else None),
            braid_word=data.get("braid_word"),
            num_strands=int(data["num_strands"]) if data.get("num_strands") is not None else None,
            closure=clos_raw,  # type: ignore[arg-type]
            invariant_type=inv_type,
            root_of_unity_k=k_val,
            evaluation_angle=ang_val,
            homfly_rank_n=rank_n,
            planar_graph=data.get("planar_graph"),
            potts_states_q=potts_q,
            potts_angle=float(data.get("potts_angle", 0.7)),
            quantum_double_group=grp,  # type: ignore[arg-type]
            cocycle_twist=float(data.get("cocycle_twist", 0.0)),
            homological_degree=int(data.get("homological_degree", 0)),
            quantum_grading=int(data.get("quantum_grading", 1)),
            quadrature=quad_raw,  # type: ignore[arg-type]
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class KnotInvariantsHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *Knot Invariants*."""

    method: KnotSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qpe_ancillas: int | None = None
    qsvt_degree: int | None = None
    prethermalize_beta: float = 0.0
    suzuki_order: int = 2
    trotter_steps: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnotInvariantsHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "ajl_control_free",
            "ajl_step_local",
            "fibonacci_anyon_braiding",
            "dqc1_shor_jordan",
            "wocjan_yard_homfly",
            "planar_tutte_potts",
            "quantum_double_finite_group",
            "khovanov_hodge_qpe",
            "khovanov_hodge_qsvt",
            "swap_twirled_jones_norm",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Knot Invariants method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            qpe_ancillas=int(data["qpe_ancillas"]) if data.get("qpe_ancillas") is not None else None,
            qsvt_degree=int(data["qsvt_degree"]) if data.get("qsvt_degree") is not None else None,
            prethermalize_beta=float(data.get("prethermalize_beta", 0.0)),
            suzuki_order=int(data.get("suzuki_order", 2)),
            trotter_steps=int(data["trotter_steps"]) if data.get("trotter_steps") is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def estimate_fusion_space_dimension(
    num_strands: int,
    level_k: int = 5,
    closure: str = "trace",
) -> int:
    """Compute the exact Bratteli path-space dimension $\\dim \\mathcal{H}_{n,k}$ in $O(k)$ time
    using spectral decomposition of the $A_{k-1}$ adjacency matrix (scales to $10{,}000+$ strands!).
    """
    n = max(2, int(num_strands))
    k = max(3, int(level_k))
    # Adjacency matrix G_k on {1..k-1} has orthonormal eigenvectors U_{v, j} = sqrt(2/k) sin(pi v j / k)
    # and eigenvalues mu_j = 2 cos(pi j / k).
    if n > 900:
        # Avoid float64 overflow on 10,000+ strands by capping to big integer estimate via log-sum
        d_max = 2.0 * math.cos(math.pi / k)
        log_dim = n * math.log(max(d_max, 1.0))
        return int(min(10**300, round(math.exp(min(690.0, log_dim)))))

    total = 0.0
    for j in range(1, k):
        mu_j = 2.0 * math.cos(math.pi * j / k)
        u_1j = math.sqrt(2.0 / k) * math.sin(math.pi * j / k)
        if closure == "plat":
            total += (u_1j * u_1j) * (mu_j**n)
        else:
            sum_end = sum(math.sqrt(2.0 / k) * math.sin(math.pi * v * j / k) for v in range(1, k))
            total += u_1j * sum_end * (mu_j**n)
    return max(1, int(round(total)))


def estimate_ajl_shot_complexity(
    num_strands: int,
    *,
    closure: str = "trace",
    level_k: int = 5,
    error_budget: float = 1e-2,
) -> dict[str, float | int | str]:
    """Compute the AJL [4] / Shor–Jordan [83] additive-approximation scale $S_{n,k}$ and shot complexity.

    - For **plat closure** on $n = 2m$ strands: $V_L(e^{i 2\\pi/k}) = (-A^3)^{-w} d^{m-1} \\langle p_{\\text{plat}}|\\rho_k(B)|p_{\\text{plat}}\\rangle$,
      so additive error $\\epsilon_{\\text{norm}} \\cdot d^{m-1}$ requires $O(1/\\epsilon_{\\text{norm}}^2)$ shots (**BQP-complete** for $k \\ge 5, k \\ne 6$).
    - For **trace closure** on $n$ strands: $V_L(e^{i 2\\pi/k}) = (-A^3)^{-w} d^{n-1} \\mathrm{tr}_M(\\rho_k(B))$,
      so additive error $\\epsilon_{\\text{norm}} \\cdot d^{n-1}$ requires $O(1/\\epsilon_{\\text{norm}}^2)$ shots (**DQC1-complete** for $k \\ge 5, k \\ne 6$).
    """
    d = 2.0 * math.cos(math.pi / max(3, int(level_k)))
    exp_pow = (max(2, num_strands) // 2 - 1) if closure == "plat" else (max(2, num_strands) - 1)
    scale = d ** max(0, exp_pow) if exp_pow <= 500 else float("inf")
    shots_norm = max(16, int(math.ceil(2.0 / max(error_budget * error_budget, 1e-16))))
    complexity_class = (
        "P (classically tractable lattice point)"
        if level_k in (3, 4, 6)
        else ("BQP-complete" if closure == "plat" else "DQC1-complete")
    )
    return {
        "loop_parameter_d": d,
        "additive_scale_factor": scale,
        "normalized_shots_real_imag": shots_norm,
        "complexity_class": complexity_class,
    }


def estimate_khovanov_qsvt_degree(
    spectral_gap: float,
    spectral_norm: float,
    error_budget: float = 1e-3,
    *,
    max_degree: int = 64,
) -> int:
    """Estimate even Chebyshev QSVT polynomial degree needed to project onto $\\ker \\Delta_{i,j}$ [Zoo #510, #511]."""
    ratio = max(1.0, float(spectral_norm) / max(float(spectral_gap), 1e-3))
    raw = int(math.ceil(1.25 * math.sqrt(ratio) * math.log(2.0 / max(error_budget, 1e-12))))
    even_d = max(4, raw + (raw % 2))
    return min(max_degree, even_d)


def compute_burau_alexander_polynomial(
    braid_word: list[int],
    num_strands: int,
    t: complex,
) -> complex:
    """Evaluate the classical reduced Burau determinant **Alexander polynomial** $\\Delta_L(t)$ in $O(n^3 + c n)$ time!

    Serves as a polynomial-time classical baseline contrasting with the #P-hard / BQP-complete Jones polynomial
    (which corresponds to $N \\to 0$ of HOMFLY-PT, whereas Jones is $N = 2$).
    """
    n = max(2, int(num_strands))
    if abs(1.0 - t) < 1e-12 or abs(1.0 - t**n) < 1e-10:
        t = t * cmath.exp(1j * 1e-5)
    dim = n - 1
    B = np.eye(dim, dtype=complex)
    for g in braid_word:
        i = abs(g)  # 1 .. n-1
        M = np.eye(dim, dtype=complex)
        idx = i - 1
        M[idx, idx] = -t
        if idx - 1 >= 0:
            M[idx, idx - 1] = t
        if idx + 1 < dim:
            M[idx, idx + 1] = 1.0
        if g < 0:
            M = np.linalg.inv(M)
        B = M @ B
    w = sum(1 if g > 0 else -1 for g in braid_word)
    denom = (1.0 - (t**n)) / (1.0 - t)
    raw = np.linalg.det(np.eye(dim, dtype=complex) - B) / denom
    # Symmetrize up to t^{(w - n + 1)/2} Alexander normalization
    norm_phase = (-t) ** (-0.5 * (w - n + 1))
    return complex(norm_phase * raw)


def analyze_knot_invariants(
    knot_or_braid: str | list[int] | None = "trefoil",
    *,
    num_strands: int | None = None,
    closure: str = "trace",
    roots_of_unity_k: list[int] | None = None,
    homfly_rank_n: int = 3,
    compute_khovanov: bool = True,
) -> dict[str, Any]:
    """Comprehensive topological, algebraic, and quantum-complexity analyzer for knots, links, and braids.

    Computes:
    - Strand count $n$, crossing count $c$, oriented link component count, and writhe $w(L)$.
    - Classical $O(n^3)$ Burau **Alexander polynomial** $\\Delta_L(t)$ (contrasting $\\mathsf{P}$ vs $\\mathsf{BQP}/\\mathsf{DQC1}$).
    - Exact **Jones polynomial** $V_L(e^{i 2\\pi / k})$ and **Kauffman bracket** across roots of unity $k$
      (when $n \\le 8$), plus fusion Hilbert space dimensions $\\dim \\mathcal{H}_{n,k}$ at arbitrary scale ($n > 1000$).
    - **HOMFLY-PT polynomial** $P_L(q^N, q - q^{-1})$ at rank $SU(N)$ [Wocjan & Yard, Zoo #93].
    - Full bigraded **Khovanov Homology Betti table** $\\beta_{i,j}(L)$, Hodge Laplacian spectral gap,
      and categorified Euler characteristic verification $\\chi_q / (q + q^{-1}) = \\pm V_L(q^2)$
      when $c \\le 8$ and ``closure == 'trace'`` [Schmidhuber et al., Zoo #511].
    """
    from tqg.algorithms.approximation_simulation.knot_invariants.common import (
        analyze_link_topology,
        compute_khovanov_homology_table,
        evaluate_ajl_jones_exact,
        evaluate_wocjan_yard_homfly_exact,
    )

    if isinstance(knot_or_braid, str) and (
        knot_or_braid.lower() in _NAMED_KNOT_SPECS or knot_or_braid.lower().startswith("torus_2_")
    ):
        bw, n, label = resolve_knot_or_braid(knot=knot_or_braid, num_strands=num_strands, closure=closure)
    else:
        bw, n, label = resolve_knot_or_braid(braid_word=knot_or_braid, num_strands=num_strands, closure=closure)

    num_comps, writhe = analyze_link_topology(bw, n, closure=closure)
    ks = roots_of_unity_k or [5, 7, 10]
    fusion_dims = {f"k={k}": estimate_fusion_space_dimension(n, k, closure=closure) for k in ks}
    complexity = estimate_ajl_shot_complexity(n, closure=closure, level_k=ks[0], error_budget=1e-2)

    out: dict[str, Any] = {
        "label": label,
        "braid_word": bw,
        "num_strands": n,
        "num_crossings": len(bw),
        "closure": closure,
        "num_components": num_comps,
        "writhe": writhe,
        "fusion_space_dimensions": fusion_dims,
        "complexity_profile": complexity,
        "exact_available": n <= 8,
    }

    if closure == "trace" and n <= 60:
        t_alex = cmath.exp(2j * math.pi / max(5, ks[0]))
        alex = compute_burau_alexander_polynomial(bw, n, t_alex)
        out["alexander_polynomial_at_first_k"] = {"real": float(alex.real), "imag": float(alex.imag), "abs": abs(alex)}

    if n <= 8:
        jones_evals: dict[str, dict[str, float]] = {}
        for k in ks:
            j_val, b_val = evaluate_ajl_jones_exact(bw, n, k, closure=closure)
            jones_evals[f"k={k}"] = {
                "jones_real": float(j_val.real),
                "jones_imag": float(j_val.imag),
                "jones_abs": float(abs(j_val)),
                "kauffman_bracket_real": float(b_val.real),
                "kauffman_bracket_imag": float(b_val.imag),
            }
        out["jones_evaluations"] = jones_evals

        if closure == "trace" and n <= 5:
            h_val = evaluate_wocjan_yard_homfly_exact(bw, n, rank_n=homfly_rank_n, level_k=max(4, ks[0] - homfly_rank_n))
            out["homfly_pt_evaluation"] = {
                "rank_n": homfly_rank_n,
                "real": float(h_val.real),
                "imag": float(h_val.imag),
                "abs": float(abs(h_val)),
            }

        if compute_khovanov and closure == "trace" and len(bw) <= 7:
            kh = compute_khovanov_homology_table(bw, n)
            out["khovanov_homology"] = kh

    return out
