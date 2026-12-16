"""Typed problem parameters, hyperparameters, named lattice/spin/code builders,
cooling-schedule & complexity bounds, and thermodynamic analyzer for *Partition Functions*
(`partition_functions`).

Synthesizes all algorithmic paradigms and complexity regimes cited in the Quantum Algorithm Zoo
entry *Partition Functions* and its foundational references:
1. **BQP-Complete Complex-Parameter Ising & Spin-Model Partition Functions**
   $Z_{\\mathrm{Ising}}(G; \\beta, \\{J_{uv}\\}, \\{h_v\\}) = \\sum_{s \\in \\{\\pm 1\\}^n} e^{-\\beta E(s)}$ via diagonal IQP
   evolution and vertex-edge MBQC / eigenstate-anchored cluster circuits
   [Van den Nest, Dür, Raussendorf & Briegel (2009) [113]; Lidar (2004) [67]].
2. **Quantum Many-Body Gibbs Partition Functions & Free Energy** $Z(\\beta) = \\mathrm{Tr}(e^{-\\beta H})$
   and $F(\\beta) = -\\beta^{-1} \\ln Z(\\beta)$ via Single-Ancilla GQSP modified-Bessel block-encodings,
   Poulin–Wocjan thermalization telescoping ratios, and $\\mathsf{DQC1}$ real-time Fourier LCU traces
   [Poulin & Wocjan (2009) [121]; Chowdhury & Somma (2017) [307]; Gilyén et al. (2019) [433]].
3. **Chebyshev Cooling Schedules, Szegedy Quantum-Walk MCMC & Sublinear Quantum Amplitude Estimation**
   achieving quadratic speedups in both Markov mixing ($1/\\delta \\to 1/\\sqrt{\\delta}$) and precision
   ($1/\\epsilon^2 \\to 1/\\epsilon$) across $O(\\sqrt{\\ln |S|})$ cooling stages
   [Wocjan, Chiang, Abeyesinghe & Nagaj (2009) [122]; Montanaro (2015) [265];
   Cornelissen & Hamoudi (2023) [471]].
4. **$Q$-State Potts Model & Tutte Plane Partition Functions** $Z_{\\mathrm{Potts}}(G; Q, K) = \\sum_\\sigma e^{K \\sum_{(u,v)} \\delta_{\\sigma_u, \\sigma_v}}$
   [Aharonov, Arad, Eban & Landau (2007) [3]; Lidar (2004) [67]].
5. **BQP-Complete Isometric Tensor-Network Contraction** of lattice partition functions
   [Arad & Landau (2010) [112]].
6. **Cyclotomic $\\mathrm{ICCC}$ Potts Partition Functions via Quantum Gauss Sums** $\\mathcal{G}(Q, c)$
   with superpolynomial speedup in $Q$ [Geraci & Lidar (2008) [47]] and **Quadratically Signed Weight
   Enumerators (QWGTs)** $S(A, B, x, y)$ [Geraci (2008) [45]; Knill & Laflamme (2001) [65]].
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import numpy as np
import sympy as sp

from tqg.core.operators import PauliHamiltonian

PartitionModelType = Literal[
    "quantum_gibbs",
    "classical_ising",
    "potts_tutte",
    "iccc_gauss_potts",
    "qwgt_code",
]

CoolingScheduleType = Literal["chebyshev", "geometric", "linear"]

PartitionSynthesisMethod = Literal[
    "auto",
    "iqp_complex_ising",
    "vdn_cluster_spin",
    "qsvt_gibbs_trace",
    "poulin_wocjan_telescoping",
    "dqc1_fourier_trace",
    "quantum_walk_mcmc",
    "qae_chebyshev_mcmc",
    "tutte_potts_tl",
    "tensor_network_contraction",
    "gauss_sum_iccc_potts",
    "qwgt_ising_code",
]


_NAMED_PARTITION_MODELS: dict[str, dict[str, Any]] = {
    "ferro_dimer": {
        "canonical_name": "ferromagnetic_ising_dimer",
        "model_type": "classical_ising",
        "num_vertices": 2,
        "edges": [(0, 1, -1.0)],
        "fields": {},
        "constant": 0.0,
    },
    "triangle_ising": {
        "canonical_name": "ferromagnetic_triangle_k3",
        "model_type": "classical_ising",
        "num_vertices": 3,
        "edges": [(0, 1, -1.0), (1, 2, -1.0), (0, 2, -1.0)],
        "fields": {0: 0.25, 1: 0.25, 2: 0.25},
        "constant": 0.0,
    },
    "frustrated_triangle": {
        "canonical_name": "antiferromagnetic_frustrated_triangle",
        "model_type": "classical_ising",
        "num_vertices": 3,
        "edges": [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)],
        "fields": {},
        "constant": 0.0,
    },
    "cycle_4": {
        "canonical_name": "ising_cycle_c4",
        "model_type": "classical_ising",
        "num_vertices": 4,
        "edges": [(0, 1, -1.0), (1, 2, -1.0), (2, 3, -1.0), (0, 3, -1.0)],
        "fields": {},
        "constant": 0.0,
    },
    "square_2x2": {
        "canonical_name": "ising_2d_square_2x2",
        "model_type": "classical_ising",
        "num_vertices": 4,
        "edges": [(0, 1, -1.0), (2, 3, -1.0), (0, 2, -1.0), (1, 3, -1.0)],
        "fields": {0: 0.3, 1: -0.2, 2: 0.1, 3: 0.2},
        "constant": 0.0,
    },
    "diamond": {
        "canonical_name": "ising_diamond_graph",
        "model_type": "classical_ising",
        "num_vertices": 4,
        "edges": [(0, 1, -0.9), (1, 2, -0.9), (2, 3, -0.9), (0, 3, -0.9), (0, 2, 0.5)],
        "fields": {},
        "constant": 0.0,
    },
    "k4_spin_glass": {
        "canonical_name": "sherrington_kirkpatrick_k4",
        "model_type": "classical_ising",
        "num_vertices": 4,
        "edges": [
            (0, 1, 0.8),
            (0, 2, -0.6),
            (0, 3, 0.5),
            (1, 2, -0.7),
            (1, 3, 0.4),
            (2, 3, -0.9),
        ],
        "fields": {0: 0.2, 1: -0.15, 2: 0.1, 3: -0.05},
        "constant": 0.0,
    },
    "sherrington_kirkpatrick_4": {
        "canonical_name": "sherrington_kirkpatrick_k4",
        "model_type": "classical_ising",
        "num_vertices": 4,
        "edges": [
            (0, 1, 0.8),
            (0, 2, -0.6),
            (0, 3, 0.5),
            (1, 2, -0.7),
            (1, 3, 0.4),
            (2, 3, -0.9),
        ],
        "fields": {0: 0.2, 1: -0.15, 2: 0.1, 3: -0.05},
        "constant": 0.0,
    },
    "k5_spin_glass": {
        "canonical_name": "sherrington_kirkpatrick_k5",
        "model_type": "classical_ising",
        "num_vertices": 5,
        "edges": [
            (0, 1, 0.7),
            (0, 2, -0.5),
            (0, 3, 0.4),
            (0, 4, -0.6),
            (1, 2, 0.65),
            (1, 3, -0.45),
            (1, 4, 0.55),
            (2, 3, -0.8),
            (2, 4, 0.35),
            (3, 4, -0.5),
        ],
        "fields": {0: 0.15, 1: -0.1, 2: 0.2, 3: -0.05, 4: 0.1},
        "constant": 0.0,
    },
    "square_2x3": {
        "canonical_name": "ising_2d_square_2x3",
        "model_type": "classical_ising",
        "num_vertices": 6,
        "edges": [
            (0, 1, -1.0),
            (1, 2, -1.0),
            (3, 4, -1.0),
            (4, 5, -1.0),
            (0, 3, -1.0),
            (1, 4, -1.0),
            (2, 5, -1.0),
        ],
        "fields": {},
        "constant": 0.0,
    },
    "potts_triangle": {
        "canonical_name": "potts_triangle_k3",
        "model_type": "potts_tutte",
        "num_vertices": 3,
        "edges": [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)],
    },
    "potts_diamond": {
        "canonical_name": "potts_diamond_g4",
        "model_type": "potts_tutte",
        "num_vertices": 4,
        "edges": [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 1.0), (0, 2, 1.0)],
    },
    "potts_k4": {
        "canonical_name": "potts_tetrahedron_k4",
        "model_type": "potts_tutte",
        "num_vertices": 4,
        "edges": [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)],
    },
    "iccc_5": {
        "canonical_name": "iccc_cyclotomic_q5",
        "model_type": "iccc_gauss_potts",
        "prime_q": 5,
        "gauss_multiplier_a": 1,
        "gauss_shift_b": 1,
    },
    "iccc_7": {
        "canonical_name": "iccc_cyclotomic_q7",
        "model_type": "iccc_gauss_potts",
        "prime_q": 7,
        "gauss_multiplier_a": 1,
        "gauss_shift_b": 1,
    },
    "qwgt_knill_laflamme_4": {
        "canonical_name": "knill_laflamme_qwgt_4bit",
        "model_type": "qwgt_code",
        # Rank-2 parity check over F_2^4 (2-dimensional code of size 4) + lower-triangular quadratic sign
        "parity_matrix_a": [
            [1, 0, 1, 0],
            [0, 1, 1, 1],
        ],
        "quadratic_matrix_b": [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [1, 0, 1, 1],
        ],
    },
}


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    r = int(math.isqrt(n))
    for f in range(3, r + 1, 2):
        if n % f == 0:
            return False
    return True


def legendre_symbol(a: int, p: int) -> int:
    """Compute the Legendre symbol $\\left(\\frac{a}{p}\\right) \\in \\{-1, 0, +1\\}$ for odd prime $p$ via Euler's criterion."""
    if p < 3 or not _is_prime(p):
        raise ValueError(f"Legendre symbol requires an odd prime p >= 3, got {p}.")
    a_mod = int(a) % p
    if a_mod == 0:
        return 0
    val = pow(a_mod, (p - 1) // 2, p)
    return 1 if val == 1 else -1


def _sympify_safe(s: str) -> sp.Basic:
    """Sympify string while treating statistical-mechanics identifiers (`gamma`, `beta`, `theta`, ...) as Symbols
    rather than colliding with SymPy special function classes (`sp.gamma`, `sp.beta`, `sp.zeta`).
    """
    clean = s.strip()
    if clean.isidentifier():
        return sp.Symbol(clean, real=True)
    toks = set(re.findall(r"[A-Za-z_]\w*", clean))
    reserved = {"sin", "cos", "tan", "exp", "log", "sqrt", "pi", "E", "I"}
    loc = {t: sp.Symbol(t, real=True) for t in toks if t not in reserved}
    return sp.sympify(clean, locals=loc)


def parse_beta_or_symbolic(raw_beta: Any, imaginary_beta: Any = None) -> complex | float | sp.Basic:
    """Parse real, complex, or symbolic inverse temperature $\\beta = \\beta_R + i \\beta_I$."""
    if imaginary_beta is not None:
        if isinstance(imaginary_beta, str):
            ex_i = _sympify_safe(imaginary_beta)
            if ex_i.free_symbols:
                return ex_i
            im_v = float(ex_i.evalf())
        elif isinstance(imaginary_beta, sp.Basic):
            if imaginary_beta.free_symbols:
                return imaginary_beta
            im_v = float(imaginary_beta.evalf())
        else:
            im_v = float(imaginary_beta)
        re_v = float(raw_beta) if isinstance(raw_beta, (int, float)) else 0.0
        return complex(re_v, im_v) if abs(im_v) > 1e-15 else re_v

    if raw_beta is None:
        return 1.0
    if isinstance(raw_beta, complex):
        return raw_beta if abs(raw_beta.imag) > 1e-15 else float(raw_beta.real)
    if isinstance(raw_beta, (int, float)):
        return float(raw_beta)
    if isinstance(raw_beta, sp.Basic):
        return float(raw_beta.evalf()) if not raw_beta.free_symbols else raw_beta
    if isinstance(raw_beta, str):
        s = raw_beta.strip()
        # Handle Python complex string like '0.5+1.2j' or '1.2j'
        if "j" in s.lower() and not any(ch.isalpha() and ch.lower() != "j" for ch in s):
            c_val = complex(s)
            return c_val if abs(c_val.imag) > 1e-15 else float(c_val.real)
        ex = _sympify_safe(s)
        if ex.free_symbols:
            return ex
        c_eval = complex(ex.evalf())
        return c_eval if abs(c_eval.imag) > 1e-15 else float(c_eval.real)
    raise TypeError(f"Unsupported beta specification of type {type(raw_beta)}.")


def resolve_partition_specification(
    model: Any = "square_2x2",
    *,
    model_type: str | None = None,
    hamiltonian: Any = None,
    graph: Any = None,
    ising_couplings: Any = None,
    local_fields: Any = None,
    num_spins: int | None = None,
    potts_q: float = 3.0,
    prime_q: int = 5,
    gauss_multiplier_a: int = 1,
    gauss_shift_b: int = 1,
    parity_matrix_a: Any = None,
    quadratic_matrix_b: Any = None,
) -> dict[str, Any]:
    """Normalize any classical spin/Potts/code or quantum Hamiltonian input into a canonical partition descriptor."""
    # 1. Explicit quantum Hamiltonian object / dict or Hamiltonian passed as positional `model`
    ham_in = hamiltonian
    if ham_in is None and model is not None and not isinstance(model, str):
        # Could be PauliHamiltonian, FermionicHamiltonian, SparsePauliOp, PauliSum, ndarray, or Pauli/model dict
        if isinstance(model, dict) and ("edges" in model or "couplings" in model or "parity_matrix_a" in model):
            graph = model
        else:
            ham_in = model

    if ham_in is not None and (model_type in (None, "quantum_gibbs", "classical_ising")):
        ph = PauliHamiltonian.from_any(ham_in)
        is_diag = all(all(sym == "Z" for _, sym in t.paulis) for t in ph.terms)
        eff_type = model_type or ("quantum_gibbs" if not is_diag else "quantum_gibbs")
        if eff_type == "classical_ising" and is_diag:
            edges_l: list[tuple[int, int, float]] = []
            fields_d: dict[int, float] = {}
            const_v = 0.0
            for t in ph.terms:
                if len(t.paulis) == 0:
                    const_v += float(t.coeff)
                elif len(t.paulis) == 1:
                    fields_d[t.paulis[0][0]] = fields_d.get(t.paulis[0][0], 0.0) + float(t.coeff)
                elif len(t.paulis) == 2:
                    edges_l.append((t.paulis[0][0], t.paulis[1][0], float(t.coeff)))
                else:
                    # Higher-order diagonal Z-string: fall back to general quantum/diagonal Hamiltonian
                    return {
                        "label": ph.label or f"quantum_ham_{ph.num_qubits}q",
                        "model_type": "quantum_gibbs",
                        "hamiltonian": ph,
                        "num_qubits": ph.num_qubits,
                        "is_diagonal_pauli": True,
                    }
            return {
                "label": ph.label or f"ising_from_pauli_{ph.num_qubits}q",
                "model_type": "classical_ising",
                "num_vertices": ph.num_qubits,
                "edges": edges_l,
                "fields": fields_d,
                "constant": const_v,
                "hamiltonian": ph,
            }
        return {
            "label": ph.label or f"quantum_gibbs_{ph.num_qubits}q",
            "model_type": "quantum_gibbs",
            "hamiltonian": ph,
            "num_qubits": ph.num_qubits,
            "is_diagonal_pauli": is_diag,
        }

    # 2. Explicit QWGT binary code matrices
    if parity_matrix_a is not None or model_type == "qwgt_code" and model is None:
        a_mat = np.asarray(parity_matrix_a if parity_matrix_a is not None else [[1, 1, 1, 1]], dtype=int) % 2
        n_c = a_mat.shape[1]
        if quadratic_matrix_b is not None:
            b_mat = np.asarray(quadratic_matrix_b, dtype=int) % 2
        else:
            b_mat = np.tril(np.ones((n_c, n_c), dtype=int)) % 2
        return {
            "label": f"qwgt_code_{n_c}bit",
            "model_type": "qwgt_code",
            "num_vertices": n_c,
            "parity_matrix_a": a_mat,
            "quadratic_matrix_b": b_mat,
        }

    # 3. Explicit ICCC Gauss-sum Potts model
    if model_type == "iccc_gauss_potts" and (not isinstance(model, str) or not model.lower().startswith("iccc_")):
        q_p = int(prime_q)
        if q_p < 3 or not _is_prime(q_p):
            raise ValueError(f"iccc_gauss_potts requires an odd prime prime_q >= 3, got {q_p}.")
        return {
            "label": f"iccc_gauss_q{q_p}",
            "model_type": "iccc_gauss_potts",
            "prime_q": q_p,
            "gauss_multiplier_a": int(gauss_multiplier_a),
            "gauss_shift_b": int(gauss_shift_b),
        }

    # 4. Explicit custom graph / Ising couplings
    if ising_couplings is not None or graph is not None:
        edges_parsed: list[tuple[int, int, float]] = []
        fields_parsed: dict[int, float] = {}
        const_val = 0.0
        max_v = (int(num_spins) - 1) if num_spins is not None else 0

        raw_src = graph if graph is not None else ising_couplings
        if isinstance(raw_src, dict) and ("edges" in raw_src or "couplings" in raw_src):
            e_list = raw_src.get("edges", raw_src.get("couplings", []))
            for item in e_list:
                u, v = int(item[0]), int(item[1])
                j_w = float(item[2]) if len(item) >= 3 else -1.0
                edges_parsed.append((u, v, j_w))
                max_v = max(max_v, u, v)
            if "fields" in raw_src and raw_src["fields"]:
                for k_f, v_f in raw_src["fields"].items():
                    fields_parsed[int(k_f)] = float(v_f)
                    max_v = max(max_v, int(k_f))
            const_val = float(raw_src.get("constant", 0.0))
            if "num_vertices" in raw_src:
                max_v = max(max_v, int(raw_src["num_vertices"]) - 1)
        elif isinstance(raw_src, dict):
            for k_e, j_w in raw_src.items():
                if isinstance(k_e, (tuple, list)) and len(k_e) == 2:
                    u, v = int(k_e[0]), int(k_e[1])
                elif isinstance(k_e, str) and ("-" in k_e or "," in k_e):
                    sep = "-" if "-" in k_e else ","
                    p0, p1 = k_e.split(sep, 1)
                    u, v = int(p0.strip()), int(p1.strip())
                else:
                    raise ValueError(f"Cannot parse coupling edge key '{k_e}'.")
                edges_parsed.append((u, v, float(j_w)))
                max_v = max(max_v, u, v)
        elif isinstance(raw_src, (list, tuple)):
            for item in raw_src:
                u, v = int(item[0]), int(item[1])
                j_w = float(item[2]) if len(item) >= 3 else (-1.0 if model_type != "potts_tutte" else 1.0)
                edges_parsed.append((u, v, j_w))
                max_v = max(max_v, u, v)
        else:
            raise TypeError(f"Unsupported graph/ising_couplings specification {type(raw_src)}.")

        if local_fields is not None:
            if isinstance(local_fields, dict):
                for k_f, v_f in local_fields.items():
                    fields_parsed[int(k_f)] = float(v_f)
                    max_v = max(max_v, int(k_f))
            elif isinstance(local_fields, (list, tuple, np.ndarray)):
                for idx_f, v_f in enumerate(local_fields):
                    if abs(float(v_f)) > 1e-15:
                        fields_parsed[idx_f] = float(v_f)
                    max_v = max(max_v, idx_f)

        n_v = max(1, int(num_spins) if num_spins is not None else (max_v + 1))
        m_t = model_type or "classical_ising"
        if m_t == "potts_tutte":
            return {
                "label": f"potts_G{n_v}_{len(edges_parsed)}e",
                "model_type": "potts_tutte",
                "num_vertices": n_v,
                "edges": edges_parsed,
                "potts_q": float(potts_q),
            }
        ham_ising = _build_ising_pauli_hamiltonian(n_v, edges_parsed, fields_parsed, const_val)
        return {
            "label": f"ising_G{n_v}_{len(edges_parsed)}e",
            "model_type": "classical_ising",
            "num_vertices": n_v,
            "edges": edges_parsed,
            "fields": fields_parsed,
            "constant": const_val,
            "hamiltonian": ham_ising,
        }

    # 5. Named models & parametric graph patterns (`cycle_<n>`, `path_<n>`, `complete_<n>`, `grid_<r>x<c>`, `iccc_<q>`)
    key = str(model or "square_2x2").lower().strip()

    # Check quantum model shortcuts first (`tfim`, `heisenberg`, `h2`)
    if key in ("tfim", "heisenberg", "h2"):
        from tqg.core.operators import build_model_hamiltonian

        spec_d: dict[str, Any] = {"model": key}
        if key == "h2":
            spec_d["representation"] = "2qubit"
        else:
            spec_d["num_qubits"] = int(num_spins or 3)
        ph = build_model_hamiltonian(spec_d)
        return {
            "label": ph.label or key,
            "model_type": "quantum_gibbs",
            "hamiltonian": ph,
            "num_qubits": ph.num_qubits,
            "is_diagonal_pauli": False,
        }

    m_iccc = re.match(r"^iccc_(\d+)$", key)
    if m_iccc:
        q_p = int(m_iccc.group(1))
        if q_p < 3 or not _is_prime(q_p):
            raise ValueError(f"ICCC cyclotomic model '{key}' requires an odd prime >= 3.")
        return {
            "label": f"iccc_cyclotomic_q{q_p}",
            "model_type": "iccc_gauss_potts",
            "prime_q": q_p,
            "gauss_multiplier_a": int(gauss_multiplier_a),
            "gauss_shift_b": int(gauss_shift_b),
        }

    m_cyc = re.match(r"^cycle_(\d+)$", key)
    if m_cyc and key not in _NAMED_PARTITION_MODELS:
        n_v = max(3, int(m_cyc.group(1)))
        j_def = 1.0 if model_type == "potts_tutte" else -1.0
        ed = [(i, (i + 1) % n_v, j_def) for i in range(n_v)]
        eff_t = model_type or "classical_ising"
        if eff_t == "potts_tutte":
            return {"label": key, "model_type": "potts_tutte", "num_vertices": n_v, "edges": ed, "potts_q": float(potts_q)}
        return {
            "label": key,
            "model_type": "classical_ising",
            "num_vertices": n_v,
            "edges": ed,
            "fields": {},
            "constant": 0.0,
            "hamiltonian": _build_ising_pauli_hamiltonian(n_v, ed, {}, 0.0),
        }

    m_path = re.match(r"^path_(\d+)$", key)
    if m_path:
        n_v = max(2, int(m_path.group(1)))
        j_def = 1.0 if model_type == "potts_tutte" else -1.0
        ed = [(i, i + 1, j_def) for i in range(n_v - 1)]
        eff_t = model_type or "classical_ising"
        if eff_t == "potts_tutte":
            return {"label": key, "model_type": "potts_tutte", "num_vertices": n_v, "edges": ed, "potts_q": float(potts_q)}
        return {
            "label": key,
            "model_type": "classical_ising",
            "num_vertices": n_v,
            "edges": ed,
            "fields": {},
            "constant": 0.0,
            "hamiltonian": _build_ising_pauli_hamiltonian(n_v, ed, {}, 0.0),
        }

    m_comp = re.match(r"^(?:complete|k)_(\d+)$", key)
    if m_comp:
        n_v = max(2, int(m_comp.group(1)))
        j_def = 1.0 if model_type == "potts_tutte" else -1.0 / math.sqrt(n_v)
        ed = [(u, v, j_def) for u in range(n_v) for v in range(u + 1, n_v)]
        eff_t = model_type or "classical_ising"
        if eff_t == "potts_tutte":
            return {"label": key, "model_type": "potts_tutte", "num_vertices": n_v, "edges": ed, "potts_q": float(potts_q)}
        return {
            "label": key,
            "model_type": "classical_ising",
            "num_vertices": n_v,
            "edges": ed,
            "fields": {},
            "constant": 0.0,
            "hamiltonian": _build_ising_pauli_hamiltonian(n_v, ed, {}, 0.0),
        }

    m_grid = re.match(r"^(?:grid|square)_(\d+)x(\d+)$", key)
    if m_grid and key not in _NAMED_PARTITION_MODELS:
        from tqg.domains.physics_and_opt import square_lattice_edges

        r_g, c_g = int(m_grid.group(1)), int(m_grid.group(2))
        n_v, raw_e = square_lattice_edges(r_g, c_g)
        j_def = 1.0 if model_type == "potts_tutte" else -1.0
        ed = [(u, v, j_def) for u, v in raw_e]
        eff_t = model_type or "classical_ising"
        if eff_t == "potts_tutte":
            return {"label": key, "model_type": "potts_tutte", "num_vertices": n_v, "edges": ed, "potts_q": float(potts_q)}
        return {
            "label": key,
            "model_type": "classical_ising",
            "num_vertices": n_v,
            "edges": ed,
            "fields": {},
            "constant": 0.0,
            "hamiltonian": _build_ising_pauli_hamiltonian(n_v, ed, {}, 0.0),
        }

    if key not in _NAMED_PARTITION_MODELS:
        raise ValueError(
            f"Unknown named Partition Functions model '{model}'. Supported: {sorted(_NAMED_PARTITION_MODELS)}, "
            f"'tfim', 'heisenberg', 'h2', 'cycle_<n>', 'path_<n>', 'complete_<n>', 'grid_<r>x<c>', or 'iccc_<prime>'."
        )

    base = _NAMED_PARTITION_MODELS[key]
    eff_type = model_type or base["model_type"]
    if eff_type == "iccc_gauss_potts":
        return {
            "label": base["canonical_name"],
            "model_type": "iccc_gauss_potts",
            "prime_q": int(base["prime_q"]),
            "gauss_multiplier_a": int(gauss_multiplier_a if gauss_multiplier_a != 1 else base["gauss_multiplier_a"]),
            "gauss_shift_b": int(gauss_shift_b if gauss_shift_b != 1 else base["gauss_shift_b"]),
        }
    if eff_type == "qwgt_code":
        return {
            "label": base["canonical_name"],
            "model_type": "qwgt_code",
            "num_vertices": len(base["parity_matrix_a"][0]),
            "parity_matrix_a": np.asarray(base["parity_matrix_a"], dtype=int),
            "quadratic_matrix_b": np.asarray(base["quadratic_matrix_b"], dtype=int),
        }
    if eff_type == "potts_tutte":
        raw_edges = base["edges"]
        ed_potts = [(int(u), int(v), 1.0) for u, v, *_ in raw_edges]
        return {
            "label": base["canonical_name"],
            "model_type": "potts_tutte",
            "num_vertices": int(base["num_vertices"]),
            "edges": ed_potts,
            "potts_q": float(potts_q),
        }

    n_v = int(base["num_vertices"])
    ed_ising = [(int(u), int(v), float(w)) for u, v, w in base["edges"]]
    fl_ising = dict(base.get("fields", {}))
    c_ising = float(base.get("constant", 0.0))
    ham_i = _build_ising_pauli_hamiltonian(n_v, ed_ising, fl_ising, c_ising)
    if eff_type == "quantum_gibbs":
        return {
            "label": base["canonical_name"],
            "model_type": "quantum_gibbs",
            "hamiltonian": ham_i,
            "num_qubits": n_v,
            "is_diagonal_pauli": True,
        }
    return {
        "label": base["canonical_name"],
        "model_type": "classical_ising",
        "num_vertices": n_v,
        "edges": ed_ising,
        "fields": fl_ising,
        "constant": c_ising,
        "hamiltonian": ham_i,
    }


def _build_ising_pauli_hamiltonian(
    num_vertices: int,
    edges: list[tuple[int, int, float]],
    fields: dict[int, float],
    constant: float = 0.0,
) -> PauliHamiltonian:
    sparse: list[tuple[str, list[int], float]] = []
    if abs(constant) > 1e-15:
        sparse.append(("", [], float(constant)))
    for u, v, j_w in edges:
        if abs(j_w) > 1e-15:
            sparse.append(("ZZ", [int(u), int(v)], float(j_w)))
    for v, h_w in sorted(fields.items()):
        if abs(h_w) > 1e-15:
            sparse.append(("Z", [int(v)], float(h_w)))
    if not sparse:
        sparse.append(("", [], 0.0))
    return PauliHamiltonian.from_sparse_terms(max(1, num_vertices), sparse, label=f"Ising_{num_vertices}s")


@dataclass
class PartitionFunctionParams:
    """Mathematical problem-defining inputs for *Partition Functions* (`partition_functions`)."""

    model: Any = "square_2x2"
    model_type: PartitionModelType | None = None
    hamiltonian: Any = None
    graph: Any = None
    ising_couplings: Any = None
    local_fields: Any = None
    num_spins: int | None = None
    beta: float | complex | sp.Basic = 1.0
    imaginary_beta: float | sp.Basic | None = None
    potts_q: float = 3.0
    potts_coupling: float | complex | None = None
    tutte_x: float | complex | None = None
    tutte_y: float | complex | None = None
    prime_q: int = 5
    gauss_multiplier_a: int = 1
    gauss_shift_b: int = 1
    parity_matrix_a: Any = None
    quadratic_matrix_b: Any = None
    qwgt_x: float | complex = 1.0
    qwgt_y: float | complex = 2.0
    symbolic_is_imaginary: bool = False
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "probe_and_system"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartitionFunctionParams:
        mt_raw = data.get("model_type")
        mt_val: PartitionModelType | None = None
        if mt_raw is not None:
            m_s = str(mt_raw).lower().strip()
            mt_aliases: dict[str, PartitionModelType] = {
                "quantum": "quantum_gibbs",
                "quantum_gibbs": "quantum_gibbs",
                "gibbs": "quantum_gibbs",
                "thermal": "quantum_gibbs",
                "ising": "classical_ising",
                "classical_ising": "classical_ising",
                "spin_glass": "classical_ising",
                "potts": "potts_tutte",
                "potts_tutte": "potts_tutte",
                "tutte": "potts_tutte",
                "iccc": "iccc_gauss_potts",
                "iccc_gauss_potts": "iccc_gauss_potts",
                "gauss_sum": "iccc_gauss_potts",
                "qwgt": "qwgt_code",
                "qwgt_code": "qwgt_code",
                "weight_enumerator": "qwgt_code",
            }
            if m_s not in mt_aliases:
                raise ValueError(f"Unsupported model_type '{mt_raw}'. Valid: {sorted(mt_aliases)}")
            mt_val = mt_aliases[m_s]

        if "beta" in data and data["beta"] is not None:
            raw_b = data["beta"]
        elif "temperature" in data and data["temperature"] is not None:
            t_val = float(data["temperature"])
            if t_val <= 0.0:
                raise ValueError(f"temperature must be > 0, got {t_val}.")
            raw_b = 1.0 / t_val
        else:
            raw_b = 0.0 if data.get("imaginary_beta") is not None else 1.0

        beta_parsed = parse_beta_or_symbolic(raw_b, data.get("imaginary_beta"))
        sym_is_imag = bool(
            data.get("imaginary_beta") is not None
            and isinstance(beta_parsed, sp.Basic)
            and len(beta_parsed.free_symbols) > 0
        )

        quad_raw = str(data.get("quadrature", "real")).lower().strip()
        if quad_raw not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad_raw}'.")

        has_custom = any(
            data.get(k) is not None
            for k in ("hamiltonian", "graph", "ising_couplings", "parity_matrix_a")
        )
        m_default = None if has_custom else "square_2x2"

        def _parse_num_or_complex(v: Any) -> float | complex | None:
            if v is None:
                return None
            if isinstance(v, complex):
                return v
            if isinstance(v, (int, float)):
                return float(v)
            c_v = complex(str(v).strip())
            return c_v if abs(c_v.imag) > 1e-15 else float(c_v.real)

        return cls(
            model=data.get("model", m_default),
            model_type=mt_val,
            hamiltonian=data.get("hamiltonian"),
            graph=data.get("graph"),
            ising_couplings=data.get("ising_couplings"),
            local_fields=data.get("local_fields"),
            num_spins=int(data["num_spins"]) if data.get("num_spins") is not None else None,
            beta=beta_parsed,
            imaginary_beta=None,
            potts_q=float(data.get("potts_q", 3.0)),
            potts_coupling=_parse_num_or_complex(data.get("potts_coupling")),
            tutte_x=_parse_num_or_complex(data.get("tutte_x")),
            tutte_y=_parse_num_or_complex(data.get("tutte_y")),
            prime_q=int(data.get("prime_q", 5)),
            gauss_multiplier_a=int(data.get("gauss_multiplier_a", 1)),
            gauss_shift_b=int(data.get("gauss_shift_b", 1)),
            parity_matrix_a=data.get("parity_matrix_a"),
            quadratic_matrix_b=data.get("quadratic_matrix_b"),
            qwgt_x=_parse_num_or_complex(data.get("qwgt_x", 1.0)) or 1.0,
            qwgt_y=_parse_num_or_complex(data.get("qwgt_y", 2.0)) or 2.0,
            symbolic_is_imaginary=sym_is_imag,
            quadrature=quad_raw,  # type: ignore[arg-type]
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class PartitionFunctionHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *Partition Functions*."""

    method: PartitionSynthesisMethod = "auto"
    error_budget: float = 1e-4
    cooling_schedule: CoolingScheduleType = "chebyshev"
    num_cooling_stages: int | None = None
    polynomial_degree: int | None = None
    fourier_modes: int | None = None
    qae_ancillas: int | None = None
    suzuki_order: int = 2
    trotter_steps: int | None = None
    qite_steps: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartitionFunctionHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "iqp_complex_ising",
            "vdn_cluster_spin",
            "qsvt_gibbs_trace",
            "poulin_wocjan_telescoping",
            "dqc1_fourier_trace",
            "quantum_walk_mcmc",
            "qae_chebyshev_mcmc",
            "tutte_potts_tl",
            "tensor_network_contraction",
            "gauss_sum_iccc_potts",
            "qwgt_ising_code",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Partition Functions method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        sched = str(data.get("cooling_schedule", "chebyshev")).lower().strip()
        if sched not in ("chebyshev", "geometric", "linear"):
            raise ValueError(f"cooling_schedule must be 'chebyshev', 'geometric', or 'linear', got '{sched}'.")
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            cooling_schedule=sched,  # type: ignore[arg-type]
            num_cooling_stages=int(data["num_cooling_stages"]) if data.get("num_cooling_stages") is not None else None,
            polynomial_degree=int(data["polynomial_degree"]) if data.get("polynomial_degree") is not None else None,
            fourier_modes=int(data["fourier_modes"]) if data.get("fourier_modes") is not None else None,
            qae_ancillas=int(data["qae_ancillas"]) if data.get("qae_ancillas") is not None else None,
            suzuki_order=int(data.get("suzuki_order", 2)),
            trotter_steps=int(data["trotter_steps"]) if data.get("trotter_steps") is not None else None,
            qite_steps=int(data["qite_steps"]) if data.get("qite_steps") is not None else None,
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def compute_chebyshev_cooling_schedule(
    beta: float,
    *,
    num_qubits: int = 4,
    energy_norm: float = 4.0,
    schedule_type: str = "chebyshev",
    num_stages: int | None = None,
    energies_exact: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a variance-bounded cooling schedule $0 = \\beta_0 < \\beta_1 < \\dots < \\beta_\\ell = \\beta$
    following Wocjan, Chiang, Abeyesinghe & Nagaj [122], Montanaro [265], and Cornelissen & Hamoudi [471].

    Whereas a naive non-adaptive linear schedule requires $\\ell_{\\mathrm{naive}} = O(\\beta \\|H\\|) = O(n)$ stages,
    a **Chebyshev cooling schedule** satisfies $\\frac{Z(\\beta_i) Z(2\\beta_{i+1} - \\beta_i)}{Z(\\beta_{i+1})^2} \\le B$
    across $\\ell_{\\mathrm{Cheb}} = O(\\sqrt{\\ln |S|}) = O(\\sqrt{n \\ln 2})$ stages!
    """
    b_target = max(0.0, float(beta))
    n = max(1, int(num_qubits))
    q_log = n * math.log(2.0)
    naive_stages = max(1, int(math.ceil(max(1.0, b_target * max(energy_norm, 1.0)))))

    if b_target <= 1e-12:
        return {
            "schedule_type": schedule_type,
            "betas": [0.0],
            "num_stages": 0,
            "naive_linear_stages": 1,
            "chebyshev_asymptotic_stages": 1,
        }

    # Asymptotic Chebyshev bound: ceil(sqrt(2 * ln(|S|)) * ln(2 + beta * ||H|| / sqrt(n)))
    cheb_asymptotic = max(
        1,
        int(math.ceil(math.sqrt(2.0 * q_log) * max(1.0, 0.5 * math.log1p(b_target * max(energy_norm, 1.0) / math.sqrt(n))))),
    )

    if schedule_type == "chebyshev" and energies_exact is not None and num_stages is None:
        # Exact adaptive Štefankovič-Vempala-Vigoda / Montanaro [265] binary-search schedule enforcing B <= e^2
        e_shift = np.asarray(energies_exact, dtype=float) - float(np.min(energies_exact))
        betas = [0.0]
        curr = 0.0
        b_bound = math.exp(1.5)  # Relative second-moment bound B = e^{1.5} ~ 4.48
        while curr < b_target - 1e-12 and len(betas) < 64:
            # Check if jumping directly to b_target satisfies second-moment bound
            def _second_moment_ratio(b0: float, b1: float) -> float:
                log_z0 = float(np.logaddexp.reduce(-b0 * e_shift))
                log_z1 = float(np.logaddexp.reduce(-b1 * e_shift))
                log_z2 = float(np.logaddexp.reduce(-(2.0 * b1 - b0) * e_shift))
                return math.exp(min(50.0, log_z0 + log_z2 - 2.0 * log_z1))

            if _second_moment_ratio(curr, b_target) <= b_bound:
                betas.append(b_target)
                break
            lo, hi = curr, b_target
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                if _second_moment_ratio(curr, mid) <= b_bound:
                    lo = mid
                else:
                    hi = mid
            nxt = max(curr + 1e-4 * b_target, lo)
            betas.append(min(b_target, nxt))
            curr = betas[-1]
        if betas[-1] < b_target:
            betas[-1] = b_target
    else:
        m = int(num_stages) if num_stages is not None else (cheb_asymptotic if schedule_type == "chebyshev" else min(8, naive_stages))
        m = max(1, m)
        if schedule_type == "linear" or m == 1:
            betas = [b_target * k / m for k in range(m + 1)]
        else:
            # Geometric / Chebyshev-spaced grid clustering smoothly at high/intermediate temperatures
            b_min = b_target / ((1.0 + math.sqrt(q_log)) ** (m - 1)) if m > 1 else b_target
            b_min = min(b_target * 0.5, max(1e-3 * b_target, b_min))
            ratio = (b_target / b_min) ** (1.0 / max(1, m - 1))
            betas = [0.0] + [b_min * (ratio**j) for j in range(m - 1)] + [b_target]

    return {
        "schedule_type": schedule_type,
        "betas": [float(x) for x in betas],
        "num_stages": len(betas) - 1,
        "naive_linear_stages": naive_stages,
        "chebyshev_asymptotic_stages": cheb_asymptotic,
    }


def estimate_partition_complexity_profile(
    resolved: dict[str, Any],
    beta: complex | float,
    error_budget: float = 1e-2,
    markov_gap: float = 0.1,
) -> dict[str, Any]:
    """Compare classical vs. quantum query/shot/gate complexities across Zoo [3, 47, 112, 113, 121, 122, 265, 471]."""
    eps = max(1e-9, float(error_budget))
    delta = max(1e-6, float(markov_gap))
    m_type = resolved["model_type"]

    if m_type == "iccc_gauss_potts":
        q_p = int(resolved["prime_q"])
        return {
            "complexity_regime": "Superpolynomial speedup in Q (Exact Cyclotomic Gauss Sum [Zoo #47])",
            "classical_state_sum_ops": q_p,
            "quantum_gauss_qubits": max(1, int(math.ceil(math.log2(q_p)))) + 1,
            "quantum_polylog_gates_est": int(max(4, math.ceil(math.log2(q_p)) ** 2)),
        }

    n = int(resolved.get("num_qubits", resolved.get("num_vertices", 4)))
    is_complex = isinstance(beta, complex) and abs(beta.imag) > 1e-12
    if is_complex:
        return {
            "complexity_regime": "BQP-Complete Additive Approximation (Sign-Problem Regime [Zoo #113, #112, #45])",
            "additive_scale": float(2**min(n, 500)),
            "log2_additive_scale": float(n),
            "interferometer_shots_95pct": int(math.ceil(2.0 / (eps * eps))),
            "qae_coherent_queries": int(math.ceil(math.pi / eps)),
        }

    # Real beta >= 0 MCMC / Gibbs regime [121, 122, 265, 471]
    q_log = n * math.log(2.0)
    classical_mcmc = int(math.ceil((q_log / delta) * (1.0 / (eps * eps))))
    ch23_quantum = int(math.ceil(math.sqrt(q_log / delta) * (1.0 / eps)))
    return {
        "complexity_regime": "Quantum Walk + Chebyshev QAE Speedup [Zoo #121, #122, #265, #471]",
        "classical_mcmc_queries_est": classical_mcmc,
        "cornelissen_hamoudi_quantum_queries_est": ch23_quantum,
        "quadratic_speedup_factor": float(classical_mcmc / max(1, ch23_quantum)),
    }


def analyze_partition_function(
    model: Any = "square_2x2",
    *,
    model_type: str | None = None,
    hamiltonian: Any = None,
    graph: Any = None,
    ising_couplings: Any = None,
    local_fields: Any = None,
    num_spins: int | None = None,
    beta: float | complex | str = 1.0,
    imaginary_beta: float | None = None,
    potts_q: float = 3.0,
    potts_coupling: float | complex | None = None,
    prime_q: int = 5,
    gauss_multiplier_a: int = 1,
    gauss_shift_b: int = 1,
    parity_matrix_a: Any = None,
    quadratic_matrix_b: Any = None,
    qwgt_x: float | complex = 1.0,
    qwgt_y: float | complex = 2.0,
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Comprehensive thermodynamic, algebraic, and complexity analyzer for *Partition Functions*.

    - Exact partition function $Z(\\beta)$, $\\ln Z(\\beta)$, Helmholtz free energy $F = -\\beta^{-1}\\ln Z$,
      internal energy $U$, entropy $S$, and heat capacity $C_V$ for systems up to $14$ qubits/spins.
    - Analytical high-temperature cumulant expansion & Chebyshev cooling schedules scaling to
      **10,000+ qubits/spins** in milliseconds without constructing $2^n$ state spaces!
    - Verifies cross-model theorems:
      - **Ising–Potts $Q=2$ Duality** ($Z_{\\mathrm{Ising}}(G; \\beta, J, h=0) == e^{\\beta J |E|} Z_{\\mathrm{Potts}}(G; 2, -2\\beta J)$) [Zoo #3, #67]
      - **Kramers–Wannier / van der Waerden High-Temperature Eulerian Loop Expansion** [Zoo #45, #67]
      - **Metropolis–Hastings Reversible Markov Spectral Gap** $\\delta_\\beta$ vs. Szegedy $\\sqrt{\\delta_\\beta}$ [Zoo #122, #265, #471]
      - **Cyclotomic Gauss Sum & Legendre Character** $\\mathcal{G}(Q, ab) = \\left(\\frac{ab}{Q}\\right)\\varepsilon_Q$ [Zoo #47].
    """
    from tqg.algorithms.approximation_simulation.partition_functions.common import (
        build_metropolis_szegedy_walk_model,
        evaluate_classical_ising_partition_exact,
        evaluate_iccc_gauss_potts_exact,
        evaluate_ising_high_temp_eulerian_expansion,
        evaluate_potts_tutte_partition_exact,
        evaluate_quantum_gibbs_partition_exact,
        evaluate_qwgt_exact,
    )

    b_parsed = parse_beta_or_symbolic(beta, imaginary_beta)
    if isinstance(b_parsed, sp.Basic):
        raise ValueError("Pass numeric beta (real or complex) to analyze_partition_function.")
    b_c = complex(b_parsed)
    b_val: float | complex = b_c if abs(b_c.imag) > 1e-15 else float(b_c.real)

    resolved = resolve_partition_specification(
        model,
        model_type=model_type,
        hamiltonian=hamiltonian,
        graph=graph,
        ising_couplings=ising_couplings,
        local_fields=local_fields,
        num_spins=num_spins,
        potts_q=potts_q,
        prime_q=prime_q,
        gauss_multiplier_a=gauss_multiplier_a,
        gauss_shift_b=gauss_shift_b,
        parity_matrix_a=parity_matrix_a,
        quadratic_matrix_b=quadratic_matrix_b,
    )
    m_type = resolved["model_type"]

    if m_type == "iccc_gauss_potts":
        k_potts = potts_coupling if potts_coupling is not None else (-b_c)
        iccc_res = evaluate_iccc_gauss_potts_exact(
            resolved["prime_q"],
            resolved["gauss_multiplier_a"],
            resolved["gauss_shift_b"],
            potts_coupling=k_potts,
        )
        return {
            "label": resolved["label"],
            "model_type": m_type,
            "exact_available": True,
            **iccc_res,
            "complexity": estimate_partition_complexity_profile(resolved, b_val, error_budget),
        }

    if m_type == "qwgt_code":
        qwgt_res = evaluate_qwgt_exact(
            resolved["parity_matrix_a"],
            resolved["quadratic_matrix_b"],
            qwgt_x,
            qwgt_y,
        )
        return {
            "label": resolved["label"],
            "model_type": m_type,
            "exact_available": True,
            **qwgt_res,
            "complexity": estimate_partition_complexity_profile(resolved, 1j, error_budget),
        }

    if m_type == "potts_tutte":
        n_v = int(resolved["num_vertices"])
        ed = resolved["edges"]
        k_potts = potts_coupling if potts_coupling is not None else b_c
        exact_ok = (len(ed) <= 18) and (n_v <= 12)
        out_p: dict[str, Any] = {
            "label": resolved["label"],
            "model_type": m_type,
            "num_vertices": n_v,
            "num_edges": len(ed),
            "potts_q": float(potts_q),
            "exact_available": exact_ok,
        }
        if exact_ok:
            z_p = evaluate_potts_tutte_partition_exact(n_v, ed, potts_q=potts_q, potts_coupling=k_potts)
            out_p["partition_function_real"] = float(z_p.real)
            out_p["partition_function_imag"] = float(z_p.imag)
            out_p["partition_function_abs"] = float(abs(z_p))
            if abs(z_p.imag) < 1e-12 and z_p.real > 0:
                out_p["log_partition_function"] = float(math.log(z_p.real))
        out_p["complexity"] = estimate_partition_complexity_profile(resolved, k_potts, error_budget)
        return out_p

    # Classical Ising or Quantum Gibbs
    ph: PauliHamiltonian = resolved["hamiltonian"]
    n_q = ph.num_qubits
    exact_ok = n_q <= 12

    if not exact_ok:
        # Scalable O(L) high-temperature cumulant & Chebyshev schedule analysis up to 10,000+ qubits!
        c0 = sum(float(t.coeff) for t in ph.terms if len(t.paulis) == 0)
        tr_h2_over_d = sum(float(t.coeff) ** 2 for t in ph.terms if len(t.paulis) > 0)
        b_r = float(b_c.real)
        # 2nd-order cumulant approximation: ln Z(beta) ~ n ln 2 - beta * c_0 + (beta^2 / 2) * Tr(H_tl^2)/2^n
        ln_z_cumulant = n_q * math.log(2.0) - b_r * c0 + 0.5 * (b_r * b_r) * tr_h2_over_d
        sched = compute_chebyshev_cooling_schedule(abs(b_r), num_qubits=n_q, energy_norm=ph.one_norm)
        return {
            "label": resolved["label"],
            "model_type": m_type,
            "num_qubits": n_q,
            "one_norm": ph.one_norm,
            "exact_available": False,
            "high_temp_cumulant_log_z": float(ln_z_cumulant),
            "high_temp_cumulant_free_energy": float(-ln_z_cumulant / b_r) if abs(b_r) > 1e-12 else None,
            "cooling_schedule": sched,
            "complexity": estimate_partition_complexity_profile(resolved, b_val, error_budget),
        }

    if m_type == "classical_ising":
        n_v = int(resolved["num_vertices"])
        ed = resolved["edges"]
        fl = resolved["fields"]
        c0 = float(resolved["constant"])
        ising_info = evaluate_classical_ising_partition_exact(n_v, ed, fl, c0, beta=b_c)
        z_c = complex(ising_info["partition_function_real"], ising_info["partition_function_imag"])

        duality_checks: dict[str, Any] = {}
        if not fl and abs(c0) < 1e-12 and len(ed) <= 14:
            z_eul = evaluate_ising_high_temp_eulerian_expansion(n_v, ed, beta=b_c)
            duality_checks["eulerian_high_temp_verified"] = bool(abs(z_c - z_eul) <= 1e-9 * max(1.0, abs(z_c)))
            # Verify Ising == Q=2 Potts when all edges share uniform coupling J0
            j_vals = [w for _, _, w in ed]
            if j_vals and all(abs(w - j_vals[0]) < 1e-12 for w in j_vals):
                j0 = j_vals[0]
                z_potts2 = evaluate_potts_tutte_partition_exact(
                    n_v, [(u, v, 1.0) for u, v, _ in ed], potts_q=2.0, potts_coupling=-2.0 * b_c * j0
                )
                z_from_potts = cmath.exp(b_c * j0 * len(ed)) * z_potts2
                duality_checks["ising_potts_q2_duality_verified"] = bool(
                    abs(z_c - z_from_potts) <= 1e-9 * max(1.0, abs(z_c))
                )

        mcmc_info: dict[str, Any] = {}
        markov_gap = 0.1
        if abs(b_c.imag) < 1e-12 and n_v <= 6:
            mw = build_metropolis_szegedy_walk_model(n_v, ising_info["energies"], max(0.0, float(b_c.real)))
            markov_gap = float(mw["spectral_gap"])
            mcmc_info = {
                "metropolis_spectral_gap": markov_gap,
                "classical_mixing_steps_est": int(mw["classical_mixing_steps"]),
                "quantum_szegedy_steps_est": int(mw["quantum_walk_steps"]),
            }

        sched = compute_chebyshev_cooling_schedule(
            abs(float(b_c.real)),
            num_qubits=n_v,
            energy_norm=ph.one_norm,
            energies_exact=ising_info["energies"] if abs(b_c.imag) < 1e-12 else None,
        )
        clean_ising = {k: v for k, v in ising_info.items() if k != "energies"}
        return {
            "label": resolved["label"],
            "model_type": m_type,
            "num_qubits": n_v,
            "num_edges": len(ed),
            "exact_available": True,
            **clean_ising,
            "duality_verifications": duality_checks,
            "markov_chain": mcmc_info,
            "cooling_schedule": sched,
            "complexity": estimate_partition_complexity_profile(resolved, b_val, error_budget, markov_gap=markov_gap),
        }

    # Quantum Gibbs
    q_info = evaluate_quantum_gibbs_partition_exact(ph, beta=b_c)
    sched = compute_chebyshev_cooling_schedule(
        abs(float(b_c.real)),
        num_qubits=n_q,
        energy_norm=ph.one_norm,
        energies_exact=q_info["eigenvalues"] if abs(b_c.imag) < 1e-12 else None,
    )
    clean_q = {k: v for k, v in q_info.items() if k != "eigenvalues"}
    return {
        "label": resolved["label"],
        "model_type": m_type,
        "num_qubits": n_q,
        "one_norm": ph.one_norm,
        "is_diagonal_pauli": bool(resolved.get("is_diagonal_pauli", False)),
        "exact_available": True,
        **clean_q,
        "cooling_schedule": sched,
        "complexity": estimate_partition_complexity_profile(resolved, b_val, error_budget),
    }
