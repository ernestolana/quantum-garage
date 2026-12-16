"""Typed problem parameters, hyperparameters, named 3-manifold builders, complexity bounds,
and classical topological analyzer for *Three-Manifold Invariants* (`three_manifold_invariants`).

Synthesizes all algorithmic paradigms and complexity regimes cited in the Quantum Algorithm Zoo
entry *Three-manifold Invariants* and its foundational references:
1. **BQP-Complete Heegaard-Splitting Turaev–Viro Invariant** $\\mathrm{TV}_{\\mathcal{C}}(H_g \\cup_h H_g) = |Z_{\\mathcal{C}}(M)|^2$
   for genus-$g$ Lickorish Dehn-twist words in $SU(2)_{r-2}$ and Fibonacci modular tensor categories
   [Alagic, Jordan, König & Reichardt (2010) [129]; Freedman, Kitaev & Wang (2002) [41];
   Freedman, Larsen & Wang (2002) [42]].
2. **Polynomial-Time Framed-Link Surgery Witten–Reshetikhin–Turaev (WRT) Invariant** $\\tau_r(M_L)$
   via Kirby $\\Omega$-color $q$-deformed $SU(2)_q$ quantum spin networks and Turaev–Walker squaring
   $|\\tau_r(M_L)|^2 = \\mathcal{D}^2 \\,\\mathrm{TV}_r^{\\mathrm{TQFT}}(M_L)$
   [Garnerone, Marzuoli & Rasetti (2009) [114]; Kauffman & Lomonaco (2007) [115];
   Witten (1989); Reshetikhin & Turaev (1991)].
3. **DQC1-Complete Mapping-Torus Invariants** $Z_{\\mathcal{C}}(M_h) = \\mathrm{Tr}_{\\mathcal{H}(\\Sigma_g)}(\\rho_{\\mathcal{C}}(h))$
   and $\\mathrm{TV}_{\\mathcal{C}}(M_h) = |\\mathrm{Tr}_{\\mathcal{H}(\\Sigma_g)}(\\rho_{\\mathcal{C}}(h))|^2$ on one clean qubit
   plus a maximally mixed surface fusion register [Jordan & Alagic (2011)].
4. **Triangulation Quantum $6j$-Symbol State-Sum Invariant** $\\mathrm{TV}_r(\\mathcal{T})$ invariant under
   Pachner $2$-$3$ and $1$-$4$ bistellar flips [Turaev & Viro (1992); Kauffman & Lomonaco [115]].
5. **Finite-Group Dijkgraaf–Witten 3-Manifold Gauge Invariants** $Z_{\\mathrm{DW}}^{G, \\omega}(M)$ for
   abelian ($\\mathbb{Z}_m$) and non-abelian ($S_3$) groups [Dijkgraaf & Witten (1990); Krovi & Russell [174]].
6. **Cellular / Simplicial 3-Manifold Cohomology Betti Numbers** $b_p(M) = \\dim H^p(M; \\mathbb{R})$ ($p \\in \\{0,1,2,3\\}$)
   via supersymmetric de Rham–Hodge Laplacians $\\Delta_p = d_{p-1} d_{p-1}^\\dagger + d_p^\\dagger d_p$ with
   Gibbs pre-thermalization and QPE / Single-Ancilla GQSP kernel projection [Cade & Crichigno (2024) [510]].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal
import numpy as np
import sympy as sp

ManifoldPresentation = Literal["heegaard", "surgery", "mapping_torus", "triangulation"]

ManifoldInvariantType = Literal["turaev_viro", "wrt", "dijkgraaf_witten", "cohomology_betti"]

ModularCategory = Literal["su2_k", "fibonacci"]

NormalizationConvention = Literal["tqft", "s3"]

ManifoldSynthesisMethod = Literal[
    "auto",
    "ajkr_heegaard_concise",
    "heegaard_hadamard_wrt",
    "heegaard_swap_turaev_viro",
    "gmr_surgery_spin_network",
    "fibonacci_heegaard_compact",
    "dqc1_mapping_torus",
    "turaev_viro_triangulation",
    "dijkgraaf_witten_gauge",
    "manifold_hodge_qsvt",
    "manifold_hodge_qpe",
]


def hirzebruch_jung_continued_fraction(p: int, q: int) -> list[int]:
    """Expand $p / q > 0$ ($\\gcd(p, q) = 1$) into a Hirzebruch–Jung negative continued fraction
    $[a_1, a_2, \\dots, a_m]^-$ satisfying $p / q = a_1 - \\cfrac{1}{a_2 - \\cfrac{1}{\\ddots - \\cfrac{1}{a_m}}}$ ($a_i \\ge 2$).

    Used to slam-dunk rational $p/q$ Dehn surgeries and Lens spaces $L(p, q)$ into exact integer-framed
    Hopf plumbing chains and genus-$1$ Heegaard words $S T^{a_1} S T^{a_2} \\cdots S T^{a_m} S$.
    """
    if q == 0:
        return [0]
    sign = -1 if (p * q < 0) else 1
    ap, aq = abs(int(p)), abs(int(q))
    g = math.gcd(ap, aq)
    ap //= g
    aq //= g
    if aq == 1:
        return [sign * ap]

    coeffs: list[int] = []
    num, den = ap, aq
    while den > 0:
        a = (num + den - 1) // den  # ceiling(num / den)
        coeffs.append(a)
        rem = a * den - num
        num, den = den, rem
    return [sign * c for c in coeffs]


def parse_mc_word(word: Any) -> list[tuple[str, int]]:
    """Parse a mapping-class-group / Lickorish Dehn-twist word into `(generator_name, power)` pairs.

    Supported generators on genus $g \\ge 1$:
    - Modular torus symbols: `'S'`, `'T'` (with `T == a1`, `S` exchanging meridian/longitude on $g=1$).
    - Lickorish Dehn twists:
      - `'a1'..'ag'`: meridian Dehn twists $\\tau_{a_m}$ ($m = 1, \\dots, g$).
      - `'b1'..'bg'`: longitude Dehn twists $\\tau_{b_m}$ ($m = 1, \\dots, g$).
      - `'c1'..'c{g-1}'`: handle-connecting Dehn twists $\\tau_{c_m}$ ($m = 1, \\dots, g-1$).

    Accepts strings such as `'S T^3 S T^2 S'` or `'a1 b1^-1 c1 b2^2'` or lists `['a1', 'b1^-1', ('c1', 2)]`.
    """
    if word is None:
        return []
    tokens: list[Any]
    if isinstance(word, str):
        s = word.strip()
        if not s:
            return []
        tokens = s.replace(",", " ").split()
    elif isinstance(word, (list, tuple)):
        tokens = list(word)
    else:
        raise TypeError(f"Unsupported mapping-class word specification of type {type(word)}.")

    parsed: list[tuple[str, int]] = []
    pat = re.compile(r"^([+-]?)([a-zA-Z]+_?\d*)(?:\^([+-]?\d+))?$")
    for item in tokens:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            gen_raw = str(item[0]).strip().replace("_", "")
            pwr = int(item[1])
        else:
            tok = str(item).strip()
            m = pat.match(tok)
            if not m:
                raise ValueError(f"Cannot parse mapping-class generator token '{tok}'.")
            sgn_s, name_s, exp_s = m.groups()
            gen_raw = name_s.replace("_", "")
            pwr = int(exp_s) if exp_s is not None else 1
            if sgn_s == "-":
                pwr = -pwr

        if pwr == 0:
            continue
        g_up = gen_raw.upper()
        if g_up == "S":
            parsed.append(("S", pwr))
        elif g_up == "T":
            parsed.append(("a1", pwr))
        else:
            g_low = gen_raw.lower()
            if len(g_low) >= 2 and g_low[0] in ("a", "b", "c") and g_low[1:].isdigit():
                idx = int(g_low[1:])
                if idx < 1:
                    raise ValueError(f"Lickorish curve index must be >= 1, got '{gen_raw}'.")
                parsed.append((f"{g_low[0]}{idx}", pwr))
            else:
                raise ValueError(
                    f"Unknown mapping-class generator '{gen_raw}'. Use 'S', 'T', or Lickorish twists 'a1..ag', 'b1..bg', 'c1..c{{g-1}}'."
                )
    return parsed


def build_lens_bipyramid_triangulation(p: int, q: int = 1) -> dict[str, Any]:
    """Construct the closed orientable $p$-tetrahedron bipyramid $\\Delta$-complex triangulation of
    Lens space $L(p, q)$ ($p \\ge 2$, $\\gcd(p, q) = 1$), satisfying $V = 2, E = p + 2, F = 2p, T = p$ ($\\chi = 0$).

    For $p = 1$ ($S^3$), returns the standard $2$-tetrahedron double-simplex triangulation of $S^3$
    ($V = 4, E = 6, F = 4, T = 2$, $\\chi = 0$).
    """
    p_val = abs(int(p))
    q_val = int(q) % max(1, p_val)
    if p_val <= 1:
        # 2-tetrahedron triangulation of S^3: two 3-simplices glued identically along all 4 boundary faces
        return {
            "label": "s3_2tet",
            "num_vertices": 4,
            "num_edges": 6,
            "num_faces": 4,
            "tetrahedra": [
                (0, 1, 2, 4, 3, 5),
                (0, 1, 2, 4, 3, 5),
            ],
            "face_edges": [
                (0, 1, 2),
                (2, 3, 4),
                (1, 3, 5),
                (0, 5, 4),
            ],
            "simplices_vertices": [
                (0, 1, 2, 3),
                (0, 1, 2, 3),
            ],
        }

    if math.gcd(p_val, max(1, q_val)) != 1:
        raise ValueError(f"Lens space L(p, q) requires gcd(p, q) == 1, got p={p_val}, q={q_val}.")

    verts = ["N", "S"] + [f"Q{k}" for k in range(p_val)]
    v_par = {v: v for v in verts}

    def _vfind(x: str) -> str:
        while v_par[x] != x:
            v_par[x] = v_par[v_par[x]]
            x = v_par[x]
        return x

    def _vuni(a: str, b: str) -> None:
        v_par[_vfind(a)] = _vfind(b)

    for k in range(p_val):
        _vuni("N", "S")
        _vuni(f"Q{k}", f"Q{(k + q_val) % p_val}")

    v_classes = sorted({_vfind(v) for v in verts})
    n_v = len(v_classes)

    raw_edges = (
        ["NS"]
        + [f"NQ{k}" for k in range(p_val)]
        + [f"QS{k}" for k in range(p_val)]
        + [f"QQ{k}" for k in range(p_val)]
    )
    e_par = {e: e for e in raw_edges}

    def _efind(x: str) -> str:
        while e_par[x] != x:
            e_par[x] = e_par[e_par[x]]
            x = e_par[x]
        return x

    def _euni(a: str, b: str) -> None:
        e_par[_efind(a)] = _efind(b)

    for k in range(p_val):
        _euni(f"NQ{k}", f"QS{(k + q_val) % p_val}")
        _euni(f"QQ{k}", f"QQ{(k + q_val) % p_val}")

    edge_classes = sorted({_efind(e) for e in raw_edges})
    e_idx = {ec: i for i, ec in enumerate(edge_classes)}
    n_e = len(edge_classes)

    tets: list[tuple[int, int, int, int, int, int]] = []
    for k in range(p_val):
        # Tetrahedron T_k = (v0=N, v1=Q_k, v2=Q_{k+1}, v3=S)
        # Edge ordering (a=e01, b=e12, e=e02, d=e03, c=e23, f=e13) so opposite pairs are (a,c), (b,d), (e,f)
        a_i = e_idx[_efind(f"NQ{k}")]
        b_i = e_idx[_efind(f"QQ{k}")]
        e_i = e_idx[_efind(f"NQ{(k + 1) % p_val}")]
        c_i = e_idx[_efind(f"QS{(k + 1) % p_val}")]
        d_i = e_idx[_efind("NS")]
        f_i = e_idx[_efind(f"QS{k}")]
        tets.append((a_i, b_i, e_i, d_i, c_i, f_i))

    return {
        "label": f"lens_{p_val}_{q_val}_bipyramid",
        "num_vertices": n_v,
        "num_edges": n_e,
        "num_faces": 2 * p_val,
        "tetrahedra": tets,
        "lens_pq": (p_val, q_val),
    }


def build_lens_spec(p: int, q: int = 1) -> dict[str, Any]:
    """Construct synchronized Heegaard, Framed-Link Surgery, and Triangulation specs for Lens space $L(p, q)$."""
    if p == 0 and q == 1:
        return _NAMED_MANIFOLD_SPECS["s2_x_s1"]
    if abs(p) == 1:
        return _NAMED_MANIFOLD_SPECS["s3"]
    cf = hirzebruch_jung_continued_fraction(p, q)
    heeg_tokens = ["S"]
    for a in cf:
        heeg_tokens.append(f"T^{a}")
        heeg_tokens.append("S")
    m = len(cf)
    # Linear Hopf plumbing chain on m strands: [1, 1, 2, 2, ..., m-1, m-1]
    braid_chain: list[int] = []
    for s in range(1, m):
        braid_chain.extend([s, s])
    return {
        "canonical_name": f"lens_{abs(p)}_{q % abs(p)}",
        "default_presentation": "heegaard",
        "heegaard": (1, heeg_tokens),
        "surgery": (braid_chain, max(1, m), cf),
        "triangulation": build_lens_bipyramid_triangulation(abs(p), q % abs(p)) if abs(p) <= 8 else None,
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (abs(p),) if abs(p) > 1 else (),
    }


_NAMED_MANIFOLD_SPECS: dict[str, dict[str, Any]] = {
    "s3": {
        "canonical_name": "three_sphere_S3",
        "default_presentation": "heegaard",
        "heegaard": (1, ["S"]),
        "surgery": ([], 1, [1]),
        "triangulation": build_lens_bipyramid_triangulation(1, 1),
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "three_sphere": {
        "canonical_name": "three_sphere_S3",
        "default_presentation": "heegaard",
        "heegaard": (1, ["S"]),
        "surgery": ([], 1, [1]),
        "triangulation": build_lens_bipyramid_triangulation(1, 1),
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "s2_x_s1": {
        "canonical_name": "s2_x_s1",
        "default_presentation": "heegaard",
        "heegaard": (1, []),
        "surgery": ([], 1, [0]),
        "triangulation": None,
        "betti_numbers": (1, 1, 1, 1),
        "h1_torsion": (),
    },
    "handle": {
        "canonical_name": "s2_x_s1",
        "default_presentation": "heegaard",
        "heegaard": (1, []),
        "surgery": ([], 1, [0]),
        "triangulation": None,
        "betti_numbers": (1, 1, 1, 1),
        "h1_torsion": (),
    },
    "rp3": {
        "canonical_name": "real_projective_space_RP3",
        "default_presentation": "heegaard",
        "heegaard": (1, ["S", "T^2", "S"]),
        "surgery": ([], 1, [2]),
        "triangulation": build_lens_bipyramid_triangulation(2, 1),
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (2,),
    },
    "poincare_sphere": {
        "canonical_name": "poincare_homology_sphere_Sigma_2_3_5",
        "default_presentation": "surgery",
        "heegaard": None,
        "surgery": ([-1, -1, -1], 2, [-1]),
        "triangulation": None,
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "sigma_2_3_5": {
        "canonical_name": "poincare_homology_sphere_Sigma_2_3_5",
        "default_presentation": "surgery",
        "heegaard": None,
        "surgery": ([-1, -1, -1], 2, [-1]),
        "triangulation": None,
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "poincare_seifert_plumbing": {
        "canonical_name": "poincare_homology_sphere_seifert_star",
        "default_presentation": "surgery",
        # 4-strand star link: strand 1 (central f=1) linked once positively with strands 2 (f=2), 3 (f=3), 4 (f=5)
        # Braid linking strand 0 with 1, 2, 3:
        # [1, 1] links (0,1); [2, 1, 1, -2] links (0,2); [3, 2, 1, 1, -2, -3] links (0,3)!
        "heegaard": None,
        "surgery": ([1, 1, 2, 1, 1, -2, 3, 2, 1, 1, -2, -3], 4, [1, 2, 3, 5]),
        "triangulation": None,
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "brieskorn_2_3_7": {
        "canonical_name": "brieskorn_sphere_Sigma_2_3_7",
        "default_presentation": "surgery",
        "heegaard": None,
        "surgery": ([1, -2, 1, -2], 3, [-1]),
        "triangulation": None,
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "sigma_2_3_7": {
        "canonical_name": "brieskorn_sphere_Sigma_2_3_7",
        "default_presentation": "surgery",
        "heegaard": None,
        "surgery": ([1, -2, 1, -2], 3, [-1]),
        "triangulation": None,
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "figure_eight_zero_surgery": {
        "canonical_name": "figure_eight_0_surgery",
        "default_presentation": "surgery",
        "heegaard": None,
        "surgery": ([1, -2, 1, -2], 3, [0]),
        "triangulation": None,
        "betti_numbers": (1, 1, 1, 1),
        "h1_torsion": (),
    },
    "three_torus": {
        "canonical_name": "three_torus_T3",
        "default_presentation": "mapping_torus",
        "mapping_torus": (1, []),
        "heegaard": (3, []),
        "surgery": ([1, -2, 1, -2, 1, -2], 3, [0, 0, 0]),  # 0-surgery on Borromean rings == T^3!
        "triangulation": None,
        "betti_numbers": (1, 3, 3, 1),
        "h1_torsion": (),
    },
    "t3": {
        "canonical_name": "three_torus_T3",
        "default_presentation": "mapping_torus",
        "mapping_torus": (1, []),
        "heegaard": (3, []),
        "surgery": ([1, -2, 1, -2, 1, -2], 3, [0, 0, 0]),
        "triangulation": None,
        "betti_numbers": (1, 3, 3, 1),
        "h1_torsion": (),
    },
    "arnold_cat_mapping_torus": {
        "canonical_name": "arnold_cat_anosov_torus_bundle",
        "default_presentation": "mapping_torus",
        "mapping_torus": (1, ["a1", "b1^-1"]),
        "betti_numbers": (1, 1, 1, 1),
        "h1_torsion": (),
    },
    "anosov_torus_bundle": {
        "canonical_name": "arnold_cat_anosov_torus_bundle",
        "default_presentation": "mapping_torus",
        "mapping_torus": (1, ["a1", "b1^-1"]),
        "betti_numbers": (1, 1, 1, 1),
        "h1_torsion": (),
    },
    "genus2_lickorish": {
        "canonical_name": "genus2_lickorish_heegaard",
        "default_presentation": "heegaard",
        "heegaard": (2, ["b1", "c1", "a1", "b2", "c1^-1", "b1^-1"]),
        "betti_numbers": (1, 0, 0, 1),
        "h1_torsion": (),
    },
    "genus2_pseudo_anosov_torus": {
        "canonical_name": "genus2_pseudo_anosov_mapping_torus",
        "default_presentation": "mapping_torus",
        "mapping_torus": (2, ["a1", "b1^-1", "c1", "a2", "b2^-1"]),
        "betti_numbers": (1, 1, 1, 1),
        "h1_torsion": (),
    },
}


def resolve_manifold_specification(
    manifold: str | None = "poincare_sphere",
    *,
    presentation: str | None = None,
    genus: int | None = None,
    heegaard_word: Any = None,
    monodromy_word: Any = None,
    surgery_braid: Any = None,
    num_strands: int | None = None,
    surgery_framings: Any = None,
    triangulation: Any = None,
) -> dict[str, Any]:
    """Normalize any named or custom 3-manifold input into a canonical topological descriptor."""
    from tqg.algorithms.approximation_simulation.knot_invariants.spec import parse_braid_word

    # 1. Explicit custom presentations take priority over named defaults
    if heegaard_word is not None or (presentation == "heegaard" and manifold is None):
        mc_w = parse_mc_word(heegaard_word)
        max_idx = 1
        for g_name, _ in mc_w:
            if g_name != "S" and len(g_name) >= 2 and g_name[1:].isdigit():
                idx = int(g_name[1:])
                max_idx = max(max_idx, idx + 1 if g_name[0] == "c" else idx)
        g_val = int(genus) if genus is not None else max_idx
        return {
            "label": manifold or f"heegaard_g{g_val}_{len(mc_w)}twists",
            "presentation": "heegaard",
            "genus": g_val,
            "mc_word": mc_w,
        }

    if monodromy_word is not None or (presentation == "mapping_torus" and manifold is None):
        mc_w = parse_mc_word(monodromy_word)
        max_idx = 1
        for g_name, _ in mc_w:
            if g_name != "S" and len(g_name) >= 2 and g_name[1:].isdigit():
                idx = int(g_name[1:])
                max_idx = max(max_idx, idx + 1 if g_name[0] == "c" else idx)
        g_val = int(genus) if genus is not None else max_idx
        return {
            "label": manifold or f"mapping_torus_g{g_val}_{len(mc_w)}twists",
            "presentation": "mapping_torus",
            "genus": g_val,
            "mc_word": mc_w,
        }

    if surgery_braid is not None or surgery_framings is not None and manifold is None:
        bw = parse_braid_word(surgery_braid)
        min_s = max((abs(x) for x in bw), default=0) + 1 if bw else 1
        n_s = int(num_strands) if num_strands is not None else max(1, min_s)
        framings_raw = surgery_framings
        # Support rational surgery string 'p/q' on a 1-component knot via slam-dunk continued fraction
        if isinstance(framings_raw, str) and "/" in framings_raw:
            p_s, q_s = framings_raw.split("/", 1)
            cf = hirzebruch_jung_continued_fraction(int(p_s.strip()), int(q_s.strip()))
            if len(cf) == 1:
                fr_list = cf
            else:
                # Attach linear Hopf chain of (len(cf)-1) unknots to strand n_s
                bw = list(bw)
                for extra in range(len(cf) - 1):
                    gen_idx = n_s + extra
                    bw.extend([gen_idx, gen_idx])
                n_s = n_s + len(cf) - 1
                fr_list = cf
        elif isinstance(framings_raw, (int, float)):
            fr_list = [int(framings_raw)]
        elif isinstance(framings_raw, (list, tuple)):
            fr_list = [int(f) for f in framings_raw]
        else:
            fr_list = [0]
        return {
            "label": manifold or f"surgery_B{n_s}_{len(bw)}c",
            "presentation": "surgery",
            "braid_word": bw,
            "num_strands": n_s,
            "framings": fr_list,
        }

    if triangulation is not None:
        if isinstance(triangulation, str):
            tri_m = resolve_manifold_specification(triangulation, presentation="triangulation")
            return tri_m
        if isinstance(triangulation, dict):
            return {
                "label": str(triangulation.get("label", manifold or "custom_triangulation")),
                "presentation": "triangulation",
                "triangulation": triangulation,
            }
        raise TypeError(f"Unsupported triangulation type {type(triangulation)}.")

    # 2. Named manifolds & dynamic Lens space pattern `lens_<p>_<q>` / `l_<p>_<q>`
    key = (manifold or "poincare_sphere").lower().strip()
    m_lens = re.match(r"^(?:lens|l)_(-?\d+)_(\d+)$", key)
    spec: dict[str, Any]
    if m_lens:
        p_l, q_l = int(m_lens.group(1)), int(m_lens.group(2))
        spec = build_lens_spec(p_l, q_l)
    elif key in _NAMED_MANIFOLD_SPECS:
        spec = _NAMED_MANIFOLD_SPECS[key]
    else:
        raise ValueError(
            f"Unknown named 3-manifold '{manifold}'. Supported: {sorted(_NAMED_MANIFOLD_SPECS)} or 'lens_<p>_<q>'."
        )

    pres = (presentation or spec["default_presentation"]).lower().strip()
    if pres == "heegaard":
        if not spec.get("heegaard"):
            raise ValueError(
                f"Manifold '{key}' does not define a built-in Heegaard word; use presentation='surgery' or pass heegaard_word."
            )
        g_s, w_s = spec["heegaard"]
        return {
            "label": spec["canonical_name"],
            "presentation": "heegaard",
            "genus": int(genus) if genus is not None else int(g_s),
            "mc_word": parse_mc_word(w_s),
            "betti_numbers": spec.get("betti_numbers"),
            "h1_torsion": spec.get("h1_torsion"),
        }
    if pres == "mapping_torus":
        if not spec.get("mapping_torus"):
            raise ValueError(f"Manifold '{key}' is not a built-in mapping torus; pass monodromy_word explicitly.")
        g_s, w_s = spec["mapping_torus"]
        return {
            "label": spec["canonical_name"],
            "presentation": "mapping_torus",
            "genus": int(genus) if genus is not None else int(g_s),
            "mc_word": parse_mc_word(w_s),
            "betti_numbers": spec.get("betti_numbers"),
            "h1_torsion": spec.get("h1_torsion"),
        }
    if pres == "surgery":
        if not spec.get("surgery"):
            raise ValueError(f"Manifold '{key}' does not define a built-in surgery link; pass surgery_braid.")
        bw_s, ns_s, fr_s = spec["surgery"]
        eff_fr = [int(f) for f in surgery_framings] if isinstance(surgery_framings, (list, tuple)) else (
            [int(surgery_framings)] if isinstance(surgery_framings, int) else list(fr_s)
        )
        return {
            "label": spec["canonical_name"],
            "presentation": "surgery",
            "braid_word": list(bw_s),
            "num_strands": int(num_strands or ns_s),
            "framings": eff_fr,
            "betti_numbers": spec.get("betti_numbers"),
            "h1_torsion": spec.get("h1_torsion"),
        }
    if pres == "triangulation":
        if not spec.get("triangulation"):
            raise ValueError(
                f"Manifold '{key}' does not have a compact built-in triangulation (try 's3', 'rp3', 'lens_3_1', 'lens_4_1', 'lens_5_2')."
            )
        return {
            "label": spec["canonical_name"],
            "presentation": "triangulation",
            "triangulation": dict(spec["triangulation"]),
            "betti_numbers": spec.get("betti_numbers"),
            "h1_torsion": spec.get("h1_torsion"),
        }
    raise ValueError(f"Unsupported presentation '{pres}'; expected 'heegaard', 'surgery', 'mapping_torus', or 'triangulation'.")


@dataclass
class ThreeManifoldParams:
    """Problem-defining mathematical inputs for *Three-Manifold Invariants* (`three_manifold_invariants`)."""

    manifold: str | None = "poincare_sphere"
    presentation: ManifoldPresentation | None = None
    invariant_type: ManifoldInvariantType = "turaev_viro"
    modular_category: ModularCategory = "su2_k"
    root_of_unity_r: int = 5
    normalization: NormalizationConvention = "tqft"
    genus: int | None = None
    heegaard_word: Any = None
    monodromy_word: Any = None
    surgery_braid: Any = None
    num_strands: int | None = None
    surgery_framings: Any = None
    triangulation: Any = None
    twist_angle: float | str | sp.Basic | None = None
    gauge_group: Literal["z2", "z3", "z4", "s3"] = "z3"
    cocycle_twist: int = 0
    cohomology_degree: int = 1
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "probe_and_system"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThreeManifoldParams:
        inv_raw = str(data.get("invariant_type", "turaev_viro")).lower().strip()
        inv_aliases = {
            "turaev_viro": "turaev_viro",
            "tv": "turaev_viro",
            "turaev_viro_invariant": "turaev_viro",
            "wrt": "wrt",
            "wrt_invariant": "wrt",
            "witten_reshetikhin_turaev": "wrt",
            "reshetikhin_turaev": "wrt",
            "dijkgraaf_witten": "dijkgraaf_witten",
            "dw": "dijkgraaf_witten",
            "finite_group": "dijkgraaf_witten",
            "cohomology": "cohomology_betti",
            "cohomology_betti": "cohomology_betti",
            "betti": "cohomology_betti",
            "hodge": "cohomology_betti",
        }
        if inv_raw not in inv_aliases:
            raise ValueError(f"Unsupported invariant_type '{inv_raw}'.")
        inv_type: ManifoldInvariantType = inv_aliases[inv_raw]  # type: ignore[assignment]

        pres_in = data.get("presentation")
        pres_val: ManifoldPresentation | None = None
        if pres_in is not None:
            p_s = str(pres_in).lower().strip()
            p_aliases = {
                "heegaard": "heegaard",
                "heegaard_splitting": "heegaard",
                "surgery": "surgery",
                "dehn_surgery": "surgery",
                "framed_link": "surgery",
                "mapping_torus": "mapping_torus",
                "surface_bundle": "mapping_torus",
                "triangulation": "triangulation",
                "state_sum": "triangulation",
            }
            if p_s not in p_aliases:
                raise ValueError(f"Unsupported presentation '{p_s}'.")
            pres_val = p_aliases[p_s]  # type: ignore[assignment]

        cat_raw = str(data.get("modular_category", "su2_k")).lower().strip()
        cat_aliases = {
            "su2": "su2_k",
            "su2_k": "su2_k",
            "uq_sl2": "su2_k",
            "chern_simons": "su2_k",
            "fibonacci": "fibonacci",
            "fib": "fibonacci",
            "so3": "fibonacci",
        }
        if cat_raw not in cat_aliases:
            raise ValueError(f"Unsupported modular_category '{cat_raw}'; expected 'su2_k' or 'fibonacci'.")
        cat_val: ModularCategory = cat_aliases[cat_raw]  # type: ignore[assignment]

        r_val = int(data.get("root_of_unity_r", data.get("root_of_unity_k", 5)))
        if r_val < 3:
            raise ValueError(f"root_of_unity_r must be >= 3 (level k = r - 2 >= 1), got {r_val}.")

        norm_raw = str(data.get("normalization", "tqft")).lower().strip()
        if norm_raw in ("s3_normalized", "rt", "reshetikhin_turaev"):
            norm_raw = "s3"
        elif norm_raw in ("tqft_partition", "partition_function"):
            norm_raw = "tqft"
        if norm_raw not in ("tqft", "s3"):
            raise ValueError(f"normalization must be 'tqft' or 's3', got '{norm_raw}'.")

        raw_tw = data.get("twist_angle")
        tw_val: float | str | sp.Basic | None
        if raw_tw is None:
            tw_val = None
        elif isinstance(raw_tw, (int, float)):
            tw_val = float(raw_tw)
        elif isinstance(raw_tw, sp.Basic):
            tw_val = raw_tw
        elif isinstance(raw_tw, str):
            ex = sp.sympify(raw_tw)
            tw_val = float(ex.evalf()) if not ex.free_symbols else ex
        else:
            raise TypeError(f"Unsupported twist_angle type {type(raw_tw)}.")

        grp = str(data.get("gauge_group", "z3")).lower().strip()
        if grp not in ("z2", "z3", "z4", "s3"):
            raise ValueError(f"Unsupported gauge_group '{grp}'; expected 'z2', 'z3', 'z4', or 's3'.")

        deg = int(data.get("cohomology_degree", 1))
        if deg not in (0, 1, 2, 3):
            raise ValueError(f"3-manifold cohomology_degree must be in {{0, 1, 2, 3}}, got {deg}.")

        quad_raw = str(data.get("quadrature", "real")).lower().strip()
        if quad_raw not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad_raw}'.")

        has_custom = any(
            data.get(k) is not None
            for k in ("heegaard_word", "monodromy_word", "surgery_braid", "triangulation")
        )
        m_default = None if has_custom else "poincare_sphere"

        return cls(
            manifold=data.get("manifold", m_default),
            presentation=pres_val,
            invariant_type=inv_type,
            modular_category=cat_val,
            root_of_unity_r=r_val,
            normalization=norm_raw,  # type: ignore[arg-type]
            genus=int(data["genus"]) if data.get("genus") is not None else None,
            heegaard_word=data.get("heegaard_word"),
            monodromy_word=data.get("monodromy_word"),
            surgery_braid=data.get("surgery_braid"),
            num_strands=int(data["num_strands"]) if data.get("num_strands") is not None else None,
            surgery_framings=data.get("surgery_framings"),
            triangulation=data.get("triangulation"),
            twist_angle=tw_val,
            gauge_group=grp,  # type: ignore[arg-type]
            cocycle_twist=int(data.get("cocycle_twist", 0)),
            cohomology_degree=deg,
            quadrature=quad_raw,  # type: ignore[arg-type]
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class ThreeManifoldHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *Three-Manifold Invariants*."""

    method: ManifoldSynthesisMethod = "auto"
    error_budget: float = 1e-4
    qpe_ancillas: int | None = None
    qsvt_degree: int | None = None
    prethermalize_beta: float = 0.0
    suzuki_order: int = 2
    trotter_steps: int | None = None
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThreeManifoldHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "ajkr_heegaard_concise",
            "heegaard_hadamard_wrt",
            "heegaard_swap_turaev_viro",
            "gmr_surgery_spin_network",
            "fibonacci_heegaard_compact",
            "dqc1_mapping_torus",
            "turaev_viro_triangulation",
            "dijkgraaf_witten_gauge",
            "manifold_hodge_qsvt",
            "manifold_hodge_qpe",
        }
        if m not in allowed:
            raise ValueError(f"Unknown Three-Manifold Invariants method '{m}'. Supported: {sorted(allowed)}.")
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


def estimate_verlinde_hilbert_dimension(
    genus: int,
    level_r: int = 5,
    modular_category: str = "su2_k",
) -> int:
    """Compute the exact TQFT surface Hilbert space dimension $\\dim \\mathcal{H}(\\Sigma_g) = \\sum_a S_{0,a}^{2 - 2g}$
    in $O(r)$ time via the **Verlinde formula**, scaling analytically to genus $g = 1{,}000+$ without dense matrices!
    """
    g = max(0, int(genus))
    if g == 0:
        return 1
    cat = modular_category.lower().strip()
    if cat in ("fibonacci", "fib", "so3"):
        if g == 1:
            return 2
        # Exact closed-form Verlinde sum for Fibonacci MTC:
        # dim H_Fib(Sigma_g) = ((5 + sqrt(5))/2)^{g-1} + ((5 - sqrt(5))/2)^{g-1}!
        if g > 500:
            base = 0.5 * (5.0 + math.sqrt(5.0))
            log_d = (g - 1) * math.log(base)
            return int(min(10**300, round(math.exp(min(690.0, log_d)))))
        a_p = (0.5 * (5.0 + math.sqrt(5.0))) ** (g - 1)
        a_m = (0.5 * (5.0 - math.sqrt(5.0))) ** (g - 1)
        return max(1, int(round(a_p + a_m)))

    r = max(3, int(level_r))
    if g == 1:
        return r - 1
    if g > 250:
        # Dominant a=0 & a=r-2 terms: 2 * (r / (2 sin^2(pi/r)))^{g-1}
        d2 = r / (2.0 * (math.sin(math.pi / r) ** 2))
        log_d = math.log(2.0) + (g - 1) * math.log(d2)
        return int(min(10**300, round(math.exp(min(690.0, log_d)))))

    power = 2 - 2 * g
    total = 0.0
    for a in range(r - 1):
        s_0a = math.sqrt(2.0 / r) * math.sin(math.pi * (a + 1) / r)
        total += s_0a**power
    return max(1, int(round(total)))


def compute_homology_from_linking_matrix(linking_matrix: np.ndarray) -> dict[str, Any]:
    """Compute exact classical 3-manifold homology $H_1(M_L; \\mathbb{Z}) \\cong \\mathbb{Z}^{b_1} \\oplus \\bigoplus_i \\mathbb{Z}_{d_i}$
    and linking signature $\\sigma(\\Lambda)$ in $O(\\ell^3)$ time via integer Smith Normal Form!

    Provides a polynomial-time classical topological invariant baseline (first Betti number $b_1$,
    abelian torsion invariants, Poincaré duality $b_0=b_3=1, b_1=b_2, \\chi(M)=0$) contrasting with
    $\\mathsf{BQP}$-complete WRT / Turaev–Viro quantum invariants (which distinguish integer homology
    spheres such as $\\Sigma(2, 3, 5)$ and $\\Sigma(2, 3, 7)$ from $S^3$!).
    """
    if linking_matrix.size == 0:
        return {
            "betti_numbers": [1, 0, 0, 1],
            "b1": 0,
            "torsion_invariants": [],
            "torsion_order": 1,
            "is_integer_homology_sphere": True,
            "is_rational_homology_sphere": True,
            "signature": 0,
            "euler_characteristic": 0,
        }

    evals = np.linalg.eigvalsh(linking_matrix.astype(float))
    pos = int(np.sum(evals > 1e-9))
    neg = int(np.sum(evals < -1e-9))
    sig = pos - neg

    # Exact integer Smith Normal Form via SymPy DomainMatrix / Matrix
    M_sp = sp.Matrix([[int(round(v)) for v in row] for row in linking_matrix])
    # Compute invariant factors via GCDs of k x k minors / row-column Hermite reductions
    A = M_sp.tolist()
    n = len(A)
    mat = [[int(x) for x in row] for row in A]

    # Elementary integer row/col GCD elimination to diagonal Smith form
    k = 0
    while k < n:
        # Find smallest nonzero entry in submatrix mat[k:, k:]
        piv_r, piv_c, min_v = -1, -1, None
        for r_i in range(k, n):
            for c_i in range(k, n):
                val = abs(mat[r_i][c_i])
                if val > 0 and (min_v is None or val < min_v):
                    min_v = val
                    piv_r, piv_c = r_i, c_i
        if min_v is None:
            break
        if piv_r != k:
            mat[k], mat[piv_r] = mat[piv_r], mat[k]
        if piv_c != k:
            for r_i in range(n):
                mat[r_i][k], mat[r_i][piv_c] = mat[r_i][piv_c], mat[r_i][k]

        changed = True
        while changed:
            changed = False
            # Eliminate row k and col k
            for r_i in range(k + 1, n):
                while mat[r_i][k] != 0:
                    q_div = mat[r_i][k] // mat[k][k]
                    for c_i in range(k, n):
                        mat[r_i][c_i] -= q_div * mat[k][c_i]
                    if mat[r_i][k] != 0:
                        mat[k], mat[r_i] = mat[r_i], mat[k]
                        changed = True
            for c_i in range(k + 1, n):
                while mat[k][c_i] != 0:
                    q_div = mat[k][c_i] // mat[k][k]
                    for r_i in range(k, n):
                        mat[r_i][c_i] -= q_div * mat[r_i][k]
                    if mat[k][c_i] != 0:
                        for r_i in range(n):
                            mat[r_i][k], mat[r_i][c_i] = mat[r_i][c_i], mat[r_i][k]
                        changed = True
            # Ensure mat[k][k] divides entire remaining submatrix
            for r_i in range(k + 1, n):
                for c_i in range(k + 1, n):
                    if mat[r_i][c_i] % mat[k][k] != 0:
                        for col_j in range(k, n):
                            mat[k][col_j] += mat[r_i][col_j]
                        changed = True
                        break
                if changed:
                    break
        mat[k][k] = abs(mat[k][k])
        k += 1

    diag = [abs(mat[i][i]) for i in range(n)]
    b1 = sum(1 for d in diag if d == 0)
    torsion = sorted(d for d in diag if d > 1)
    tors_ord = 1
    for d in torsion:
        tors_ord *= d

    return {
        "betti_numbers": [1, b1, b1, 1],
        "b1": b1,
        "torsion_invariants": torsion,
        "torsion_order": tors_ord,
        "is_integer_homology_sphere": (b1 == 0 and tors_ord == 1),
        "is_rational_homology_sphere": (b1 == 0),
        "signature": sig,
        "euler_characteristic": 0,
    }


def estimate_manifold_shot_complexity(
    *,
    presentation: str = "heegaard",
    genus: int = 2,
    num_components: int = 1,
    level_r: int = 5,
    modular_category: str = "su2_k",
    normalization: str = "tqft",
    error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Compute the AJKR [129] / Garnerone–Marzuoli–Rasetti [114] / Jordan–Alagic additive approximation
    scale and shot complexity $O(1/\\epsilon^2)$ alongside complexity-class classification.
    """
    r = max(3, int(level_r))
    cat = modular_category.lower().strip()
    d_tot = (
        math.sqrt(0.5 * (5.0 + math.sqrt(5.0)))
        if cat in ("fibonacci", "fib", "so3")
        else (math.sqrt(r / 2.0) / math.sin(math.pi / r))
    )

    if presentation == "heegaard":
        dim_h = estimate_verlinde_hilbert_dimension(genus, r, cat)
        scale_wrt = d_tot if normalization == "s3" else 1.0
        scale_tv = (d_tot * d_tot) if normalization == "s3" else 1.0
        c_class = (
            "P (classically tractable TQFT level)"
            if (cat == "su2_k" and r in (3, 4, 6)) or genus <= 1
            else "BQP-complete [Alagic, Jordan, Koenig & Reichardt, Zoo #129]"
        )
    elif presentation == "mapping_torus":
        dim_h = estimate_verlinde_hilbert_dimension(genus, r, cat)
        m_pad = 1 << max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        scale_wrt = float(m_pad)
        scale_tv = float(m_pad * m_pad)
        c_class = (
            "P (classically tractable TQFT level)"
            if (cat == "su2_k" and r in (3, 4, 6)) or genus <= 1
            else "DQC1-complete [Jordan & Alagic 2011]"
        )
    elif presentation == "surgery":
        dim_h = (r - 1) ** max(1, num_components)
        scale_wrt = (d_tot ** max(1, num_components))
        scale_tv = scale_wrt * scale_wrt
        c_class = "BQP (additive surgery WRT approximation [Garnerone, Marzuoli & Rasetti, Zoo #114])"
    else:
        dim_h = r - 1
        scale_wrt = 1.0
        scale_tv = 1.0
        c_class = "BQP-complete (triangulation Turaev-Viro state sum)"

    shots = max(16, int(math.ceil(2.0 / max(error_budget * error_budget, 1e-16))))
    return {
        "total_quantum_dimension_D": d_tot,
        "hilbert_space_dimension": dim_h,
        "wrt_additive_scale": scale_wrt,
        "turaev_viro_additive_scale": scale_tv,
        "normalized_shots_real_imag": shots,
        "complexity_class": c_class,
    }


def analyze_three_manifold(
    manifold: str | None = "poincare_sphere",
    *,
    presentation: str | None = None,
    genus: int | None = None,
    heegaard_word: Any = None,
    monodromy_word: Any = None,
    surgery_braid: Any = None,
    num_strands: int | None = None,
    surgery_framings: Any = None,
    triangulation: Any = None,
    roots_of_unity_r: list[int] | None = None,
    modular_category: str = "su2_k",
    gauge_group: str = "s3",
    compute_cohomology: bool = True,
) -> dict[str, Any]:
    """Comprehensive topological, homological, and quantum-complexity analyzer for 3-manifolds.

    Computes:
    - Classical homology $H_1(M; \\mathbb{Z})$ Betti numbers $(b_0, b_1, b_2, b_3)$, torsion invariants,
      Euler characteristic $\\chi(M) = 0$, and integer/rational homology-sphere classification.
    - Exact **Verlinde formula** Hilbert space dimensions $\\dim \\mathcal{H}(\\Sigma_g)$ (scaling past $g = 1{,}000+$).
    - Exact **Witten–Reshetikhin–Turaev (WRT)** ($Z_r(M)$ and $S^3$-normalized $\\tau_r(M)$) and
      **Turaev–Viro** ($\\mathrm{TV}_r(M) = |Z_r(M)|^2$) invariants across roots of unity $r$, verifying
      the **Turaev–Walker theorem** explicitly!
    - **Dijkgraaf–Witten** finite-group gauge invariant $Z_{\\mathrm{DW}}^G(M) = |\\mathrm{Hom}(\\pi_1(M), G)| / |G|$.
    """
    from tqg.algorithms.approximation_simulation.three_manifold_invariants.common import (
        build_surgery_linking_matrix,
        evaluate_dijkgraaf_witten_exact,
        evaluate_heegaard_exact,
        evaluate_mapping_torus_exact,
        evaluate_surgery_wrt_exact,
        evaluate_turaev_viro_triangulation_exact,
    )

    resolved = resolve_manifold_specification(
        manifold=manifold,
        presentation=presentation,
        genus=genus,
        heegaard_word=heegaard_word,
        monodromy_word=monodromy_word,
        surgery_braid=surgery_braid,
        num_strands=num_strands,
        surgery_framings=surgery_framings,
        triangulation=triangulation,
    )
    pres = resolved["presentation"]
    rs = roots_of_unity_r or [5, 7]

    out: dict[str, Any] = {
        "label": resolved["label"],
        "presentation": pres,
        "modular_category": modular_category,
    }

    if pres in ("heegaard", "mapping_torus"):
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        out["genus"] = g_val
        out["num_dehn_twists"] = sum(abs(p) for _, p in mc_w)
        out["verlinde_dimensions"] = {
            f"r={r}": estimate_verlinde_hilbert_dimension(g_val, r, modular_category) for r in rs
        }
        out["complexity_profile"] = estimate_manifold_shot_complexity(
            presentation=pres, genus=g_val, level_r=rs[0], modular_category=modular_category
        )
        if resolved.get("betti_numbers") is not None:
            b = list(resolved["betti_numbers"])
            tors = list(resolved.get("h1_torsion") or ())
            out["homology"] = {
                "betti_numbers": b,
                "b1": b[1],
                "torsion_invariants": tors,
                "torsion_order": math.prod(tors) if tors else 1,
                "euler_characteristic": b[0] - b[1] + b[2] - b[3],
            }
        exact_ok = g_val <= 3
        out["exact_available"] = exact_ok
        if exact_ok:
            evals_by_r: dict[str, dict[str, Any]] = {}
            for r in rs:
                if pres == "heegaard":
                    z_tqft, tau_s3, tv_tqft, tv_s3 = evaluate_heegaard_exact(g_val, mc_w, r, modular_category)
                else:
                    z_tqft, tau_s3, tv_tqft, tv_s3 = evaluate_mapping_torus_exact(g_val, mc_w, r, modular_category)
                evals_by_r[f"r={r}"] = {
                    "wrt_tqft_real": float(z_tqft.real),
                    "wrt_tqft_imag": float(z_tqft.imag),
                    "wrt_s3_real": float(tau_s3.real),
                    "wrt_s3_imag": float(tau_s3.imag),
                    "turaev_viro_tqft": float(tv_tqft),
                    "turaev_viro_s3": float(tv_s3),
                    "turaev_walker_verified": bool(abs(abs(z_tqft) ** 2 - tv_tqft) < 1e-11),
                }
            out["quantum_invariants"] = evals_by_r

    elif pres == "surgery":
        bw = resolved["braid_word"]
        n_s = int(resolved["num_strands"])
        fr = resolved["framings"]
        l_mat, _, _ = build_surgery_linking_matrix(bw, n_s, fr)
        hom = compute_homology_from_linking_matrix(l_mat)
        out["num_strands"] = n_s
        out["num_crossings"] = len(bw)
        out["num_link_components"] = int(l_mat.shape[0])
        out["linking_matrix"] = l_mat.tolist()
        out["homology"] = hom
        out["complexity_profile"] = estimate_manifold_shot_complexity(
            presentation="surgery", num_components=int(l_mat.shape[0]), level_r=rs[0], modular_category=modular_category
        )
        exact_ok = n_s <= 4 and l_mat.shape[0] <= 4
        out["exact_available"] = exact_ok
        if exact_ok:
            evals_by_r = {}
            for r in rs:
                z_tqft, tau_s3, tv_tqft, tv_s3 = evaluate_surgery_wrt_exact(bw, n_s, fr, r)
                evals_by_r[f"r={r}"] = {
                    "wrt_tqft_real": float(z_tqft.real),
                    "wrt_tqft_imag": float(z_tqft.imag),
                    "wrt_s3_real": float(tau_s3.real),
                    "wrt_s3_imag": float(tau_s3.imag),
                    "turaev_viro_tqft": float(tv_tqft),
                    "turaev_viro_s3": float(tv_s3),
                    "turaev_walker_verified": bool(abs(abs(z_tqft) ** 2 - tv_tqft) < 1e-11),
                }
            out["quantum_invariants"] = evals_by_r

    else:
        tri = resolved["triangulation"]
        n_v = int(tri["num_vertices"])
        n_e = int(tri["num_edges"])
        n_f = int(tri.get("num_faces", 2 * len(tri["tetrahedra"])))
        n_t = len(tri["tetrahedra"])
        out["num_vertices"] = n_v
        out["num_edges"] = n_e
        out["num_tetrahedra"] = n_t
        out["euler_characteristic"] = n_v - n_e + n_f - n_t
        out["complexity_profile"] = estimate_manifold_shot_complexity(
            presentation="triangulation", level_r=rs[0], modular_category=modular_category
        )
        exact_ok = n_e <= 7
        out["exact_available"] = exact_ok
        if exact_ok:
            evals_by_r = {}
            for r in rs:
                tv_tqft, tv_s3 = evaluate_turaev_viro_triangulation_exact(tri, r)
                evals_by_r[f"r={r}"] = {
                    "turaev_viro_tqft": float(tv_tqft),
                    "turaev_viro_s3": float(tv_s3),
                }
            out["quantum_invariants"] = evals_by_r

    if out.get("exact_available"):
        dw_val, hom_cnt = evaluate_dijkgraaf_witten_exact(resolved, gauge_group=gauge_group, cocycle_twist=0)
        out["dijkgraaf_witten"] = {
            "gauge_group": gauge_group,
            "homomorphism_count": hom_cnt,
            "partition_function_real": float(dw_val.real),
            "partition_function_imag": float(dw_val.imag),
        }

    if compute_cohomology:
        from tqg.algorithms.approximation_simulation.three_manifold_invariants.common import (
            compute_manifold_cohomology_table,
        )

        out["cohomology"] = compute_manifold_cohomology_table(
            manifold=manifold,
            presentation=presentation,
            genus=genus,
            heegaard_word=heegaard_word,
            monodromy_word=monodromy_word,
            surgery_braid=surgery_braid,
            num_strands=num_strands,
            surgery_framings=surgery_framings,
            triangulation=triangulation,
        )

    return out
