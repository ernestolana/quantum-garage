"""Typed problem parameters, hyperparameters, Thue / Semi-Thue & Context-Free Grammar
builders, Parikh monoid invariants, CYK inside-chart parser, complexity profiles, and
high-scale formal-language analyzer for *String Rewriting* (`string_rewriting`).

Synthesizes the mathematical foundations of the Quantum Algorithm Zoo entry *String Rewriting*
(`Approximation and Simulation Algorithms`, Speedup: `Superpolynomial`) and its cited and modern
quantum complexity / formal-grammar literature:
1. **Janzing–Wocjan $\\mathsf{PromiseBQP}$-Complete String Rewriting Problem ($\\Delta(m)$)**
   Given strings $s, t, t' \\in \\Sigma^L$ ($t \\ne t'$), integer step count $m = \\mathrm{poly}(L)$
   (polylogarithmic in $|\\Sigma|^L$), and symmetric constant-locality substring replacement rules
   $u \\leftrightarrow v$, approximate the derivation-path count difference
   $$\\Delta(m) = N_m(s \\to t) - N_m(s \\to t') = \\langle t | H_{\\mathcal{R}}^m | s \\rangle - \\langle t' | H_{\\mathcal{R}}^m | s \\rangle$$
   and determine $\\mathrm{sign}(\\Delta(m)) \\in \\{+1, -1\\}$ under growth ($|\\Delta(n)| \\le c^n$)
   and gap ($|\\Delta(m)| \\ge \\varepsilon c^m$) promises [Janzing & Wocjan (2010), Zoo #59, `arXiv:0705.1180`].
2. **$\\mathsf{BQP}$-Complete Path-Count & Random-Walk Mixing Discrepancies**
   Approximating discrete-time transition probability differences $(P_{\\mathcal{R}}^m)_{t, s} - (P_{\\mathcal{R}}^m)_{t', s}$
   and continuous-time random-walk decay differences $\\langle t | e^{-\\mathcal{L}_{\\mathcal{R}} T} | s \\rangle - \\langle t' | e^{-\\mathcal{L}_{\\mathcal{R}} T} | s \\rangle$
   on exponentially large sparse configuration graphs [Janzing & Wocjan (2006), Zoo #58, `arXiv:quant-ph/0610235`].
3. **Quadratically Accelerated Chebyshev / QSVT Rewriting Walks**
   Evaluating $(H_{\\mathcal{R}} / \\alpha)^m$ via binomial-Chebyshev GQSP polynomials of degree
   $d = \\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)}) \\ll m$ on a Szegedy quantum walk with a zero-Toffoli
   three-string endpoint interferometer [Childs, Kothari & Somma [263]; Gilyén et al. [433]; Motlagh & Wiebe (2024)].
4. **Directed Semi-Thue Grammars, Thue Monoid Word Problems & $\\mathsf{DQC1}$ Closed-Loop Traces**
   Supporting non-reversible Semi-Thue rules $u \\to v$ via Jordan–Wielandt chiral Hermitian dilations,
   Parikh letter-count & modular monoid invariants, and character-purified $\\mathsf{DQC1}$ closed-derivation
   traces $|\\Sigma|^{-L} \\mathrm{Tr}_{\\Sigma^L}(H_{\\mathcal{R}}^m)$.
5. **Context-Free Grammars (CFGs) in Chomsky Normal Form & Pushdown Automata (PDA)**
   Exact polynomial-time Cocke–Younger–Kasami (CYK) derivation-tree counting alongside quantum
   derivation-amplitude / bounded-stack PDA configuration walks [Zoo Description].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal, Sequence
import numpy as np
import sympy as sp

from tqg.core.operators import PauliHamiltonian, PauliTerm

StringRewritingProblemType = Literal[
    "path_difference",
    "derivation_count",
    "return_count",
    "random_walk_mixing_diff",
    "continuous_time_walk_diff",
    "unitary_transition_diff",
    "directed_derivation",
    "directed_path_difference",
    "closed_loop_trace",
    "cfg_derivation_diff",
]

StringRewritingSynthesisMethod = Literal[
    "auto",
    "chebyshev_qsvt_rewriting",
    "janzing_wocjan_qpe",
    "cfree_pauli_rewriting_lcu",
    "local_rule_brickwork_trotter",
    "sequential_rule_block_encoding",
    "random_walk_mixing_rewriting",
    "jordan_wielandt_semi_thue",
    "cfg_pda_configuration_walk",
    "dqc1_closed_derivation_trace",
    "qae_rewriting_amplitude",
]


_NAMED_STRING_REWRITING_SYSTEMS: dict[str, dict[str, Any]] = {
    # 1. Janzing & Wocjan (2010) [Zoo #59, arXiv:0705.1180] PromiseBQP-Complete Path-Difference Presets
    "janzing_wocjan_bqp_4": {
        "canonical_name": "janzing_wocjan_promise_bqp_4bit",
        "grammar_family": "symmetric_thue",
        "default_problem": "path_difference",
        "alphabet": ("0", "1"),
        "rules": [("01", "10", 1.0), ("01", "11", 1.0), ("00", "01", 1.0)],
        "symmetric": True,
        "boundary": "open",
        "source_string": "0100",
        "target_string": "0101",
        "compare_string": "1111",
        "default_steps": 3,  # N_3(0100->0101)=17, N_3(0100->1111)=3 => Delta(3) = +14 (positive sign!)
    },
    "janzing_wocjan_negative_4": {
        "canonical_name": "janzing_wocjan_promise_bqp_negative_4bit",
        "grammar_family": "symmetric_thue",
        "default_problem": "path_difference",
        "alphabet": ("0", "1"),
        "rules": [("01", "10", 1.0), ("01", "11", 1.0), ("00", "01", 1.0)],
        "symmetric": True,
        "boundary": "open",
        "source_string": "0100",
        "target_string": "1111",
        "compare_string": "0101",
        "default_steps": 3,  # N_3(0100->1111)=3, N_3(0100->0101)=17 => Delta(3) = -14 (negative sign!)
    },
    "janzing_wocjan_signed_interference_3": {
        "canonical_name": "janzing_wocjan_signed_hadamard_3bit",
        "grammar_family": "symmetric_thue",
        "default_problem": "path_difference",
        "alphabet": ("0", "1"),
        # Signed symmetric rules (+/-1) mimicking Hadamard quantum interference in string rewriting!
        "rules": [("00", "01", 1.0), ("00", "10", 1.0), ("01", "11", 1.0), ("10", "11", -1.0)],
        "symmetric": True,
        "boundary": "open",
        "source_string": "000",
        "target_string": "011",
        "compare_string": "110",
        "default_steps": 2,
    },
    "janzing_wocjan_cursor_ternary_3": {
        "canonical_name": "janzing_wocjan_active_cursor_ternary_L3",
        "grammar_family": "cursor_thue",
        "default_problem": "path_difference",
        # 3-symbol alphabet |Sigma|=3 < 4 (tests non-power-of-two encoding + O(1) active-head out-degree!)
        "alphabet": ("0", "1", "H"),
        "rules": [("H0", "0H", 1.0), ("H1", "1H", 1.0), ("0H", "1H", 1.0)],
        "symmetric": True,
        "boundary": "open",
        "source_string": "H00",
        "target_string": "01H",
        "compare_string": "11H",
        "default_steps": 3,
    },
    # 2. Thue Monoid Word Problems & Symmetry-Conserving Rewriting Systems
    "thue_abelian_swap_4": {
        "canonical_name": "thue_abelian_commutation_4bit",
        "grammar_family": "symmetric_thue",
        "default_problem": "path_difference",
        "alphabet": ("a", "b"),
        "rules": [("ab", "ba", 1.0)],  # Preserves Parikh vector (#a, #b)!
        "symmetric": True,
        "boundary": "open",
        "source_string": "abba",
        "target_string": "baab",
        "compare_string": "aabb",
        "default_steps": 2,
    },
    "coxeter_yang_baxter_4": {
        "canonical_name": "coxeter_braid_yang_baxter_L4",
        "grammar_family": "symmetric_thue",
        "default_problem": "derivation_count",
        "alphabet": ("1", "2"),
        # Artin braid relation 121 <-> 212 (3-local rule!) + involution 11 <-> 22
        "rules": [("121", "212", 1.0), ("11", "22", 1.0)],
        "symmetric": True,
        "boundary": "open",
        "source_string": "1211",
        "target_string": "2121",
        "compare_string": "1122",
        "default_steps": 2,
    },
    # 3. Janzing & Wocjan (2006) [Zoo #58, quant-ph/0610235] Random-Walk Mixing on Sparse Rewriting Graphs
    "random_walk_rewriting_4": {
        "canonical_name": "janzing_wocjan_random_walk_mixing_4bit",
        "grammar_family": "random_walk_srs",
        "default_problem": "random_walk_mixing_diff",
        "alphabet": ("0", "1"),
        "rules": [("01", "10", 1.0), ("00", "11", 1.0)],
        "symmetric": True,
        "boundary": "periodic",
        "source_string": "0100",
        "target_string": "0100",
        "compare_string": "0001",
        "default_steps": 2,
    },
    # 4. Directed Semi-Thue (Non-Hermitian / Normalizing) Rewriting System
    "semi_thue_directed_4": {
        "canonical_name": "semi_thue_bubble_normalizer_4bit",
        "grammar_family": "directed_semi_thue",
        "default_problem": "directed_derivation",
        "alphabet": ("0", "1"),
        "rules": [("10", "01", 1.0), ("11", "10", 1.0)],
        "symmetric": False,
        "boundary": "open",
        "source_string": "1100",
        "target_string": "0101",
        "compare_string": "0011",
        "default_steps": 3,
    },
    # 5. Context-Free Grammars (CFGs) in Chomsky Normal Form & Pushdown Automata [Zoo Description]
    "cfg_catalan_ambiguous": {
        "canonical_name": "cfg_chomsky_catalan_binary_trees",
        "grammar_family": "context_free_grammar",
        "default_problem": "cfg_derivation_diff",
        "alphabet": ("a", "b"),
        "start_symbol": "S",
        "cfg_binary_rules": [("S", "S", "S")],
        "cfg_terminal_rules": [("S", "a")],
        "source_string": "S",
        "target_string": "aaaa",   # Catalan C_3 = 5 parse trees!
        "compare_string": "aaab",  # 0 parse trees => Delta_CFG = +5!
        "default_steps": 3,
    },
    "cfg_dyck_parentheses": {
        "canonical_name": "cfg_chomsky_dyck_balanced_4",
        "grammar_family": "context_free_grammar",
        "default_problem": "cfg_derivation_diff",
        "alphabet": ("(", ")"),
        "start_symbol": "S",
        # Ambiguous concatenation + nesting: S -> A B | S S, A -> '(', B -> ')' | S C, C -> ')'
        "cfg_binary_rules": [("S", "A", "B"), ("S", "S", "S"), ("B", "S", "C")],
        "cfg_terminal_rules": [("A", "("), ("B", ")"), ("C", ")")],
        "source_string": "S",
        "target_string": "()()",
        "compare_string": "(())",
        "default_steps": 3,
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


def _normalize_rules_list(raw_rules: Sequence[Any]) -> list[tuple[str, str, complex]]:
    """Normalize replacement rules into canonical ``(lhs_u, rhs_v, weight)`` tuples."""
    parsed: list[tuple[str, str, complex]] = []
    for item in raw_rules:
        if isinstance(item, dict):
            u = str(item.get("lhs", item.get("from", item.get("u", ""))))
            v = str(item.get("rhs", item.get("to", item.get("v", ""))))
            w = complex(item.get("weight", 1.0))
        elif isinstance(item, str):
            if "<->" in item:
                u, v = [p.strip() for p in item.split("<->", 1)]
            elif "->" in item:
                u, v = [p.strip() for p in item.split("->", 1)]
            else:
                raise ValueError(f"Rule string '{item}' must contain '->' or '<->'.")
            w = 1.0 + 0.0j
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            u = str(item[0])
            v = str(item[1])
            w = complex(item[2]) if len(item) >= 3 else (1.0 + 0.0j)
        else:
            raise ValueError(f"Unsupported string rewriting rule format: {item!r}.")
        if len(u) == 0 or len(u) != len(v):
            raise ValueError(
                f"Length-preserving SRS requires non-empty equal-length substrings, got '{u}' -> '{v}'."
            )
        parsed.append((u, v, w))
    if not parsed:
        raise ValueError("At least one string rewriting rule is required.")
    return parsed


def compute_parikh_invariants(
    source_string: str,
    target_string: str,
    compare_string: str | None,
    rules: Sequence[tuple[str, str, complex]],
    alphabet: Sequence[str],
) -> dict[str, Any]:
    """Compute exact $O(L)$ Parikh letter-count vectors and check whether all rules preserve
    symbol counts (certifying unreachability $N_m(s \\to t) = 0$ for all $m$ when violated!).
    """
    alpha = list(alphabet)
    idx_map = {ch: i for i, ch in enumerate(alpha)}

    def _vec(s: str) -> list[int]:
        out = [0] * len(alpha)
        for ch in s:
            if ch in idx_map:
                out[idx_map[ch]] += 1
        return out

    rules_conserve_parikh = all(_vec(u) == _vec(v) for u, v, _ in rules)
    p_s = _vec(source_string)
    p_t = _vec(target_string)
    p_tp = _vec(compare_string) if compare_string is not None else None

    reachable_t_possible = (p_s == p_t) if rules_conserve_parikh else True
    reachable_tp_possible = ((p_s == p_tp) if p_tp is not None else True) if rules_conserve_parikh else True

    return {
        "rules_conserve_letter_counts": bool(rules_conserve_parikh),
        "parikh_source": p_s,
        "parikh_target": p_t,
        "parikh_compare": p_tp,
        "target_permitted_by_parikh": bool(reachable_t_possible),
        "compare_permitted_by_parikh": bool(reachable_tp_possible),
    }


def evaluate_cyk_cfg_derivations(
    cfg_binary_rules: Sequence[tuple[str, str, str]],
    cfg_terminal_rules: Sequence[tuple[str, str]],
    target_string: str,
    compare_string: str | None = None,
    start_symbol: str = "S",
) -> dict[str, Any]:
    """Exact $O(L^3 |P|)$ Cocke–Younger–Kasami (CYK) inside-chart dynamic programming counter
    for Chomsky Normal Form Context-Free Grammars $G = (V, \\Sigma, P, S)$ [Zoo Description].
    """
    bin_r = [(str(a), str(b), str(c)) for a, b, c in cfg_binary_rules]
    term_r = [(str(a), str(ch)) for a, ch in cfg_terminal_rules]

    def _count_trees(w: str) -> int:
        n_l = len(w)
        if n_l == 0:
            return 0
        chart: dict[tuple[int, int, str], int] = {}
        for pos, ch in enumerate(w):
            for lhs, rhs_ch in term_r:
                if rhs_ch == ch:
                    chart[(pos, pos, lhs)] = chart.get((pos, pos, lhs), 0) + 1
        for span in range(2, n_l + 1):
            for i in range(n_l - span + 1):
                j = i + span - 1
                for lhs, b_nt, c_nt in bin_r:
                    tot = 0
                    for split_k in range(i, j):
                        c_left = chart.get((i, split_k, b_nt), 0)
                        if c_left:
                            c_right = chart.get((split_k + 1, j, c_nt), 0)
                            if c_right:
                                tot += c_left * c_right
                    if tot:
                        chart[(i, j, lhs)] = chart.get((i, j, lhs), 0) + tot
        return int(chart.get((0, n_l - 1, start_symbol), 0))

    cnt_t = _count_trees(target_string)
    cnt_tp = _count_trees(compare_string) if compare_string is not None else 0
    diff = cnt_t - cnt_tp
    return {
        "start_symbol": start_symbol,
        "target_string": target_string,
        "compare_string": compare_string,
        "target_parse_trees": cnt_t,
        "compare_parse_trees": cnt_tp,
        "derivation_difference": diff,
        "target_in_language": bool(cnt_t > 0),
        "compare_in_language": bool(cnt_tp > 0) if compare_string is not None else False,
    }


def _decompose_small_matrix_to_paulis(mat: np.ndarray, tol: float = 1e-14) -> list[tuple[tuple[tuple[int, str], ...], complex]]:
    """Exact $O(k \\cdot 4^k)$ Walsh–Hadamard Pauli decomposition of a small $2^m \\times 2^m$ local rule operator."""
    dim = int(mat.shape[0])
    m_q = int(round(math.log2(max(1, dim))))
    if m_q == 0:
        c0 = complex(mat[0, 0])
        return [((), c0)] if abs(c0) > tol else []

    # Tensor-product projection onto {I, X, Y, Z}^{\otimes m_q}
    p_mats = (
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
        np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
    )
    p_syms = ("I", "X", "Y", "Z")
    scale = 1.0 / float(dim)

    out: list[tuple[tuple[tuple[int, str], ...], complex]] = []
    # For local rule windows (typically m_q <= 6 qubits), direct Kronecker or reshaped contraction is tiny!
    tensor = mat.reshape([2] * (2 * m_q))
    # Reorder axes to (r_0, c_0, r_1, c_1, ..., r_{m-1}, c_{m-1}) -> shape (4, 4, ..., 4)
    perm: list[int] = []
    for q in range(m_q):
        perm.extend([q, m_q + q])
    local_blocks = tensor.transpose(perm).reshape([4] * m_q)

    # 4x4 transform matrix T[pauli_idx, flat_rc]: Tr(P_a^\dagger E_{rc}) = conj(P_a[r, c]) == P_a[c, r] since Pauli is Hermitian!
    t_trans = np.array(
        [[p_mats[a][1, 0] if rc == 2 else (p_mats[a][0, 1] if rc == 1 else (p_mats[a][0, 0] if rc == 0 else p_mats[a][1, 1])) for rc in range(4)] for a in range(4)],
        dtype=complex,
    )
    # Wait: Tr(P_a @ M) = sum_{r, c} P_a[c, r] * M[r, c]!
    t_tr = np.array(
        [[p_mats[a][c_b, r_b] for r_b in range(2) for c_b in range(2)] for a in range(4)],
        dtype=complex,
    )
    coeffs = local_blocks
    for ax in range(m_q):
        coeffs = np.tensordot(t_tr, coeffs, axes=([1], [ax]))
        coeffs = np.moveaxis(coeffs, 0, ax)
    coeffs = coeffs * scale

    it = np.nditer(coeffs, flags=["multi_index"])
    for val in it:
        c_val = complex(val)
        if abs(c_val) > tol:
            paulis = tuple((q_i, p_syms[p_i]) for q_i, p_i in enumerate(it.multi_index) if p_i != 0)
            out.append((paulis, c_val))
    return out


def build_srs_pauli_operators(
    resolved: dict[str, Any],
) -> tuple[PauliHamiltonian | None, list[tuple[tuple[tuple[int, str], ...], complex]]]:
    """Construct the exact $n$-qubit Pauli operator representation of the translationally invariant
    $k$-local String Rewriting operator $H_{\\mathcal{R}}$ (Hermitian `PauliHamiltonian` when symmetric,
    plus general complex Pauli term list for both symmetric Thue and directed Semi-Thue systems)
    in **$\\mathcal{O}(L \\cdot |R| \\cdot 4^{k q_{\\mathrm{sym}}})$** time without $2^n \\times 2^n$ dense matrices!
    """
    L = int(resolved["string_length_l"])
    q_sym = int(resolved["qubits_per_symbol"])
    n_tot = int(resolved["num_system_qubits"])
    alphabet: tuple[str, ...] = tuple(resolved["alphabet"])
    char_to_int = {ch: idx for idx, ch in enumerate(alphabet)}
    symmetric = bool(resolved.get("symmetric", True))
    boundary = str(resolved.get("boundary", "open"))
    rules: list[tuple[str, str, complex]] = list(resolved["rules"])

    def _substr_to_int(sub: str) -> int:
        acc = 0
        for ch in sub:
            acc = (acc << q_sym) | char_to_int[ch]
        return acc

    # Group rules by substring length k so we do one local Pauli decomposition per k!
    by_k: dict[int, np.ndarray] = {}
    for u, v, w in rules:
        k = len(u)
        if k > L:
            continue
        m_loc = k * q_sym
        dim_loc = 1 << m_loc
        if k not in by_k:
            by_k[k] = np.zeros((dim_loc, dim_loc), dtype=complex)
        iu, iv = _substr_to_int(u), _substr_to_int(v)
        by_k[k][iv, iu] += complex(w)
        if symmetric and iu != iv:
            by_k[k][iu, iv] += complex(w).conjugate()

    global_map: dict[tuple[tuple[int, str], ...], complex] = {}
    for k, loc_mat in by_k.items():
        loc_terms = _decompose_small_matrix_to_paulis(loc_mat)
        max_pos = L if (boundary == "periodic" and L > k) else (L - k + 1)
        for p in range(max_pos):
            for loc_paulis, c_val in loc_terms:
                mapped: list[tuple[int, str]] = []
                for loc_q, sym in loc_paulis:
                    char_offset = loc_q // q_sym
                    bit_offset = loc_q % q_sym
                    glob_char = (p + char_offset) % L
                    mapped.append((glob_char * q_sym + bit_offset, sym))
                mapped.sort(key=lambda x: x[0])
                key = tuple(mapped)
                global_map[key] = global_map.get(key, 0.0j) + c_val

    general_terms = [(k_p, c_v) for k_p, c_v in global_map.items() if abs(c_v) > 1e-14]
    if not general_terms:
        general_terms = [((), 0.0 + 0.0j)]

    if symmetric:
        p_terms = [
            PauliTerm(num_qubits=n_tot, paulis=k_p, coeff=float(c_v.real))
            for k_p, c_v in general_terms
            if abs(c_v.real) > 1e-14
        ]
        if not p_terms:
            p_terms = [PauliTerm(num_qubits=n_tot, paulis=(), coeff=0.0)]
        return PauliHamiltonian(num_qubits=n_tot, terms=p_terms), general_terms

    return None, general_terms


def resolve_string_rewriting_specification(
    system: Any = "janzing_wocjan_bqp_4",
    *,
    problem_type: str | None = None,
    rules: Sequence[Any] | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    compare_string: str | None = None,
    alphabet: Sequence[str] | str | None = None,
    symmetric: bool | None = None,
    boundary: str | None = None,
    cfg_binary_rules: Sequence[Any] | None = None,
    cfg_terminal_rules: Sequence[Any] | None = None,
    start_symbol: str = "S",
) -> dict[str, Any]:
    """Normalize any named preset, parametric large-$L$ SRS (`binary_swap_L500`, `cursor_tape_L500`),
    custom Thue / Semi-Thue rule list, or Chomsky Normal Form Context-Free Grammar into a canonical descriptor.
    """
    # 1. Explicit Context-Free Grammar rules
    if cfg_binary_rules is not None or cfg_terminal_rules is not None or (
        isinstance(system, dict) and ("cfg_binary_rules" in system or "cfg_terminal_rules" in system)
    ):
        src_d = system if isinstance(system, dict) else {}
        bin_r = [(str(r[0]), str(r[1]), str(r[2])) for r in (cfg_binary_rules or src_d.get("cfg_binary_rules", []))]
        term_r = [(str(r[0]), str(r[1])) for r in (cfg_terminal_rules or src_d.get("cfg_terminal_rules", []))]
        st_sym = str(src_d.get("start_symbol", start_symbol))
        t_str = str(target_string if target_string is not None else src_d.get("target_string", "aaaa"))
        tp_str = compare_string if compare_string is not None else src_d.get("compare_string")
        if tp_str is not None:
            tp_str = str(tp_str)
        raw_alpha = alphabet or src_d.get("alphabet")
        if raw_alpha is None:
            chars_seen = sorted(set(ch for _, ch in term_r) | set(t_str) | (set(tp_str) if tp_str else set()))
            alpha_t = tuple(chars_seen) if len(chars_seen) >= 2 else ("a", "b")
        else:
            alpha_t = tuple(str(c) for c in raw_alpha)
        q_sym = max(1, int(math.ceil(math.log2(max(2, len(alpha_t))))))
        L = max(len(t_str), len(tp_str) if tp_str else 0, 1)
        return {
            "label": str(src_d.get("label", f"cfg_chomsky_L{L}")),
            "grammar_family": "context_free_grammar",
            "problem_type": problem_type or "cfg_derivation_diff",
            "alphabet": alpha_t,
            "alphabet_size": len(alpha_t),
            "qubits_per_symbol": q_sym,
            "string_length_l": L,
            "num_system_qubits": L * q_sym,
            "start_symbol": st_sym,
            "cfg_binary_rules": bin_r,
            "cfg_terminal_rules": term_r,
            "source_string": str(source_string or src_d.get("source_string", st_sym)),
            "target_string": t_str,
            "compare_string": tp_str,
            "symmetric": False,
            "boundary": "open",
            "default_steps": max(1, L - 1),
        }

    # 2. Explicit custom rules list or dict passed directly
    if rules is not None or isinstance(system, (list, tuple, dict)):
        if isinstance(system, dict):
            raw_r = rules if rules is not None else system.get("rules", [])
            sym_flag = bool(symmetric if symmetric is not None else system.get("symmetric", True))
            bnd = str(boundary or system.get("boundary", "open"))
            s_in = str(source_string if source_string is not None else system.get("source_string", ""))
            t_in = str(target_string if target_string is not None else system.get("target_string", s_in))
            tp_in = compare_string if compare_string is not None else system.get("compare_string")
            raw_alpha = alphabet or system.get("alphabet")
            lbl = str(system.get("label", "custom_srs"))
            def_steps = int(system.get("steps", system.get("default_steps", 3)))
        else:
            raw_r = rules if rules is not None else system
            sym_flag = True if symmetric is None else bool(symmetric)
            bnd = str(boundary or "open")
            s_in = str(source_string or "")
            t_in = str(target_string if target_string is not None else s_in)
            tp_in = str(compare_string) if compare_string is not None else None
            raw_alpha = alphabet
            lbl = "custom_srs"
            def_steps = 3

        norm_rules = _normalize_rules_list(raw_r)
        if not s_in:
            k0 = len(norm_rules[0][0])
            s_in = norm_rules[0][0] * max(1, math.ceil(4 / k0))
            s_in = s_in[: max(k0, 4)]
        if not t_in:
            t_in = s_in
        L = len(s_in)
        if len(t_in) != L or (tp_in is not None and len(str(tp_in)) != L):
            raise ValueError(
                f"Source, target, and compare strings must share equal length L={L}; "
                f"got '{s_in}', '{t_in}', '{tp_in}'."
            )
        if raw_alpha is None:
            chars: list[str] = []
            for piece in [s_in, t_in, str(tp_in or "")] + [u + v for u, v, _ in norm_rules]:
                for ch in piece:
                    if ch not in chars:
                        chars.append(ch)
            if len(chars) < 2:
                chars.extend(c for c in ("0", "1") if c not in chars)
            alpha_t = tuple(sorted(chars))
        else:
            alpha_t = tuple(str(c) for c in raw_alpha)

        q_sym = max(1, int(math.ceil(math.log2(max(2, len(alpha_t))))))
        max_k = max(len(u) for u, _, _ in norm_rules)
        eff_pt = problem_type or (
            ("path_difference" if tp_in is not None else "derivation_count")
            if sym_flag
            else ("directed_path_difference" if tp_in is not None else "directed_derivation")
        )
        return {
            "label": f"{lbl}_L{L}",
            "grammar_family": "symmetric_thue" if sym_flag else "directed_semi_thue",
            "problem_type": eff_pt,
            "alphabet": alpha_t,
            "alphabet_size": len(alpha_t),
            "qubits_per_symbol": q_sym,
            "string_length_l": L,
            "num_system_qubits": L * q_sym,
            "max_rule_locality_k": max_k,
            "rules": norm_rules,
            "symmetric": sym_flag,
            "boundary": bnd,
            "source_string": s_in,
            "target_string": t_in,
            "compare_string": str(tp_in) if tp_in is not None else None,
            "default_steps": def_steps,
        }

    # 3. Parametric high-scale SRS builders (`binary_swap_L<L>`, `cursor_tape_L<L>`)
    key = str(system or "janzing_wocjan_bqp_4").strip()
    key_l = key.lower()

    m_bin = re.match(r"^binary_swap_l(\d+)$", key_l)
    if m_bin:
        L = max(2, int(m_bin.group(1)))
        s_def = source_string or ("01" * (L // 2) + ("0" if L % 2 else ""))
        t_def = target_string or ("10" * (L // 2) + ("0" if L % 2 else ""))
        tp_def = compare_string if compare_string is not None else ("1" * (L // 2) + "0" * (L - L // 2))
        return {
            "label": f"binary_swap_L{L}",
            "grammar_family": "symmetric_thue",
            "problem_type": problem_type or "path_difference",
            "alphabet": ("0", "1"),
            "alphabet_size": 2,
            "qubits_per_symbol": 1,
            "string_length_l": L,
            "num_system_qubits": L,
            "max_rule_locality_k": 2,
            "rules": [("01", "10", 1.0 + 0.0j), ("00", "11", 1.0 + 0.0j)],
            "symmetric": True if symmetric is None else bool(symmetric),
            "boundary": str(boundary or "open"),
            "source_string": s_def,
            "target_string": t_def,
            "compare_string": tp_def,
            "default_steps": min(25, max(3, int(round(math.log2(L + 2))) * 2)),
        }

    m_cur = re.match(r"^cursor_tape_l(\d+)$", key_l)
    if m_cur:
        L = max(3, int(m_cur.group(1)))
        s_def = source_string or ("H" + "0" * (L - 1))
        t_def = target_string or ("0" * (L - 1) + "H")
        tp_def = compare_string if compare_string is not None else ("1" + "0" * (L - 2) + "H")
        return {
            "label": f"cursor_tape_L{L}",
            "grammar_family": "cursor_thue",
            "problem_type": problem_type or "path_difference",
            "alphabet": ("0", "1", "H"),
            "alphabet_size": 3,
            "qubits_per_symbol": 2,
            "string_length_l": L,
            "num_system_qubits": 2 * L,
            "max_rule_locality_k": 2,
            "rules": [("H0", "0H", 1.0 + 0.0j), ("H1", "1H", 1.0 + 0.0j), ("0H", "1H", 1.0 + 0.0j)],
            "symmetric": True if symmetric is None else bool(symmetric),
            "boundary": str(boundary or "open"),
            "source_string": s_def,
            "target_string": t_def,
            "compare_string": tp_def,
            "default_steps": L,
        }

    if key_l not in _NAMED_STRING_REWRITING_SYSTEMS:
        raise ValueError(
            f"Unknown String Rewriting system '{system}'. Supported presets: "
            f"{sorted(_NAMED_STRING_REWRITING_SYSTEMS)}, 'binary_swap_L<L>', 'cursor_tape_L<L>', "
            f"or explicit `rules=[...]` / `cfg_binary_rules=[...]`."
        )

    base = _NAMED_STRING_REWRITING_SYSTEMS[key_l]
    fam = base["grammar_family"]
    if fam == "context_free_grammar":
        return resolve_string_rewriting_specification(
            {
                "label": base["canonical_name"],
                "start_symbol": base["start_symbol"],
                "cfg_binary_rules": base["cfg_binary_rules"],
                "cfg_terminal_rules": base["cfg_terminal_rules"],
                "alphabet": alphabet or base["alphabet"],
                "source_string": source_string or base["source_string"],
                "target_string": target_string or base["target_string"],
                "compare_string": compare_string if compare_string is not None else base["compare_string"],
            },
            problem_type=problem_type or base["default_problem"],
        )

    alpha_b = tuple(str(c) for c in (alphabet or base["alphabet"]))
    q_sym = max(1, int(math.ceil(math.log2(max(2, len(alpha_b))))))
    s_b = str(source_string or base["source_string"])
    t_b = str(target_string or base["target_string"])
    tp_b = compare_string if compare_string is not None else base.get("compare_string")
    if tp_b is not None:
        tp_b = str(tp_b)
    L = len(s_b)
    if len(t_b) != L or (tp_b is not None and len(tp_b) != L):
        raise ValueError(
            f"Override strings must match length L={L} of '{key_l}' ('{s_b}', '{t_b}', '{tp_b}')."
        )
    norm_r = _normalize_rules_list(base["rules"])
    sym_b = bool(symmetric if symmetric is not None else base["symmetric"])
    return {
        "label": base["canonical_name"],
        "grammar_family": fam,
        "problem_type": problem_type or base["default_problem"],
        "alphabet": alpha_b,
        "alphabet_size": len(alpha_b),
        "qubits_per_symbol": q_sym,
        "string_length_l": L,
        "num_system_qubits": L * q_sym,
        "max_rule_locality_k": max(len(u) for u, _, _ in norm_r),
        "rules": norm_r,
        "symmetric": sym_b,
        "boundary": str(boundary or base["boundary"]),
        "source_string": s_b,
        "target_string": t_b,
        "compare_string": tp_b,
        "default_steps": int(base["default_steps"]),
    }


@dataclass
class StringRewritingParams:
    """Mathematical problem-defining inputs for *String Rewriting* (`string_rewriting`)."""

    system: Any = "janzing_wocjan_bqp_4"
    steps: int | None = None
    problem_type: StringRewritingProblemType | None = None
    rules: list[Any] | None = None
    source_string: str | None = None
    target_string: str | None = None
    compare_string: str | None = None
    alphabet: list[str] | tuple[str, ...] | None = None
    symmetric: bool | None = None
    boundary: Literal["open", "periodic"] | None = None
    growth_base_c: float | None = None
    promise_gap_eps: float = 0.05
    walk_time: float = 1.0
    evaluation_angle: float | sp.Basic | None = None
    cfg_binary_rules: list[Any] | None = None
    cfg_terminal_rules: list[Any] | None = None
    start_symbol: str = "S"
    quadrature: Literal["real", "imag"] = "real"
    register_mode: Literal["dqc1_probe", "probe_and_system"] = "dqc1_probe"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StringRewritingParams:
        pt_raw = data.get("problem_type")
        pt_val: StringRewritingProblemType | None = None
        if pt_raw is not None:
            s_pt = str(pt_raw).lower().strip()
            aliases: dict[str, StringRewritingProblemType] = {
                "path_difference": "path_difference",
                "janzing_wocjan": "path_difference",
                "promise_bqp": "path_difference",
                "delta": "path_difference",
                "derivation_count": "derivation_count",
                "path_count": "derivation_count",
                "reachability_count": "derivation_count",
                "return_count": "return_count",
                "diagonal_return": "return_count",
                "random_walk_mixing_diff": "random_walk_mixing_diff",
                "random_walk": "random_walk_mixing_diff",
                "markov_mixing_diff": "random_walk_mixing_diff",
                "continuous_time_walk_diff": "continuous_time_walk_diff",
                "continuous_walk": "continuous_time_walk_diff",
                "unitary_transition_diff": "unitary_transition_diff",
                "unitary_rewriting": "unitary_transition_diff",
                "directed_derivation": "directed_derivation",
                "semi_thue": "directed_derivation",
                "directed_path_difference": "directed_path_difference",
                "semi_thue_diff": "directed_path_difference",
                "closed_loop_trace": "closed_loop_trace",
                "dqc1_trace": "closed_loop_trace",
                "trace": "closed_loop_trace",
                "cfg_derivation_diff": "cfg_derivation_diff",
                "cfg": "cfg_derivation_diff",
                "context_free_grammar": "cfg_derivation_diff",
            }
            if s_pt not in aliases:
                raise ValueError(f"Unsupported String Rewriting problem_type '{pt_raw}'. Valid: {sorted(aliases)}")
            pt_val = aliases[s_pt]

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

        raw_steps = data.get("steps", data.get("num_steps", data.get("power")))
        steps_val = int(raw_steps) if raw_steps is not None else None
        if steps_val is not None and steps_val < 0:
            raise ValueError(f"steps must be >= 0, got {steps_val}.")

        has_custom = any(data.get(k) is not None for k in ("rules", "cfg_binary_rules", "cfg_terminal_rules"))
        sys_def = None if has_custom else "janzing_wocjan_bqp_4"

        return cls(
            system=data.get("system", sys_def),
            steps=steps_val,
            problem_type=pt_val,
            rules=data.get("rules"),
            source_string=data.get("source_string", data.get("s")),
            target_string=data.get("target_string", data.get("t")),
            compare_string=data.get("compare_string", data.get("t_prime")),
            alphabet=data.get("alphabet"),
            symmetric=data.get("symmetric"),
            boundary=data.get("boundary"),
            growth_base_c=float(data["growth_base_c"]) if data.get("growth_base_c") is not None else None,
            promise_gap_eps=float(data.get("promise_gap_eps", 0.05)),
            walk_time=float(data.get("walk_time", 1.0)),
            evaluation_angle=ang_parsed,
            cfg_binary_rules=data.get("cfg_binary_rules"),
            cfg_terminal_rules=data.get("cfg_terminal_rules"),
            start_symbol=str(data.get("start_symbol", "S")),
            quadrature=quad_raw,  # type: ignore[arg-type]
            register_mode=data.get("register_mode", "dqc1_probe"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
        )


@dataclass
class StringRewritingHyperparams:
    """Algorithmic synthesis and precision hyperparameters for *String Rewriting*."""

    method: StringRewritingSynthesisMethod = "auto"
    error_budget: float = 1e-4
    chebyshev_degree: int | None = None
    qpe_ancillas: int | None = None
    qae_ancillas: int | None = None
    trotter_steps: int = 2
    suzuki_order: int = 2
    gqsp_eta: float = 1e-4
    prep_strategy: Literal["mottonen", "householder"] = "mottonen"
    select_strategy: Literal["multiplexed", "unary_iteration"] = "multiplexed"
    symbolic_parameters: bool = False
    compute_exact_reference: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StringRewritingHyperparams:
        m = str(data.get("method", "auto")).lower().strip()
        allowed = {
            "auto",
            "chebyshev_qsvt_rewriting",
            "janzing_wocjan_qpe",
            "cfree_pauli_rewriting_lcu",
            "local_rule_brickwork_trotter",
            "sequential_rule_block_encoding",
            "random_walk_mixing_rewriting",
            "jordan_wielandt_semi_thue",
            "cfg_pda_configuration_walk",
            "dqc1_closed_derivation_trace",
            "qae_rewriting_amplitude",
        }
        if m not in allowed:
            raise ValueError(f"Unknown String Rewriting method '{m}'. Supported: {sorted(allowed)}.")
        eps = float(data.get("error_budget", 1e-4))
        if eps <= 0.0:
            raise ValueError(f"error_budget must be > 0, got {eps}.")
        return cls(
            method=m,  # type: ignore[arg-type]
            error_budget=eps,
            chebyshev_degree=int(data["chebyshev_degree"]) if data.get("chebyshev_degree") is not None else None,
            qpe_ancillas=int(data["qpe_ancillas"]) if data.get("qpe_ancillas") is not None else None,
            qae_ancillas=int(data["qae_ancillas"]) if data.get("qae_ancillas") is not None else None,
            trotter_steps=max(1, int(data.get("trotter_steps", 2))),
            suzuki_order=max(1, int(data.get("suzuki_order", 2))),
            gqsp_eta=float(data.get("gqsp_eta", 1e-4)),
            prep_strategy=data.get("prep_strategy", "mottonen"),
            select_strategy=data.get("select_strategy", "multiplexed"),
            symbolic_parameters=bool(data.get("symbolic_parameters", False)),
            compute_exact_reference=bool(data.get("compute_exact_reference", True)),
        )


def estimate_chebyshev_rewriting_degree(steps: int, error_budget: float = 1e-4) -> int:
    """Compute binomial-Chebyshev truncation degree $d = \\min(m, \\lceil\\sqrt{2 m \\ln(2/\\epsilon)}\\rceil)$
    with matching parity $d \\equiv m \\pmod 2$ for $(H_{\\mathcal{R}} / \\alpha)^m$.
    """
    m = max(0, int(steps))
    if m <= 2:
        return m
    eps = max(1e-15, min(0.5, float(error_budget)))
    d_raw = int(math.ceil(math.sqrt(2.0 * m * math.log(2.0 / eps))))
    if (d_raw % 2) != (m % 2):
        d_raw += 1
    return min(m, max(1 if (m % 2) else 0, d_raw))


def estimate_string_rewriting_complexity_profile(
    resolved: dict[str, Any],
    steps: int,
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Compare classical $|\\Sigma|^L$ path-enumeration / transfer-matrix scaling against
    $\\mathsf{PromiseBQP}$ Chebyshev-QSVT, Janzing–Wocjan QPE, and classical CYK grammar parsing.
    """
    fam = resolved["grammar_family"]
    L = int(resolved["string_length_l"])
    sigma = int(resolved["alphabet_size"])
    n_q = int(resolved["num_system_qubits"])
    m = max(1, int(steps))
    eps = max(1e-9, float(error_budget))

    if fam == "context_free_grammar":
        n_rules = len(resolved.get("cfg_binary_rules", [])) + len(resolved.get("cfg_terminal_rules", []))
        return {
            "complexity_regime": "Context-Free Grammar / Pushdown Automaton Derivation Counting [Zoo String Rewriting]",
            "classical_cyk_dp_ops": int((L**3) * max(1, n_rules)),
            "naive_derivation_tree_bound": float(4 ** min(L, 120)),
            "pda_stack_qubits": n_q,
        }

    num_rules = len(resolved.get("rules", []))
    max_branching = max(2, L * num_rules) if fam != "cursor_thue" else max(2, 2 * num_rules)
    d_cheb = estimate_chebyshev_rewriting_degree(m, eps)
    return {
        "complexity_regime": (
            "PromiseBQP-Complete String Rewriting & Sparse Walk Path Differences [Janzing & Wocjan, Zoo #59, #58]"
        ),
        "log2_hilbert_space_dim": float(L * math.log2(max(2, sigma))),
        "hilbert_space_states_capped": float(sigma ** min(L, 150)),
        "classical_path_tree_ops_capped": float(max_branching ** min(m, 80)),
        "quantum_system_qubits": n_q,
        "chebyshev_qsvt_walk_queries": d_cheb,
        "naive_step_queries": m,
        "quadratic_step_saving_ratio": float(m / max(1, d_cheb)),
        "shots_for_eps": int(math.ceil(2.0 / (eps * eps))),
        "qae_coherent_queries_for_eps": int(math.ceil(math.pi / eps)),
    }


def analyze_string_rewriting(
    system: Any = "janzing_wocjan_bqp_4",
    *,
    steps: int | None = None,
    problem_type: str | None = None,
    rules: Sequence[Any] | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    compare_string: str | None = None,
    alphabet: Sequence[str] | None = None,
    symmetric: bool | None = None,
    boundary: str | None = None,
    growth_base_c: float | None = None,
    promise_gap_eps: float = 0.05,
    walk_time: float = 1.0,
    cfg_binary_rules: Sequence[Any] | None = None,
    cfg_terminal_rules: Sequence[Any] | None = None,
    start_symbol: str = "S",
    error_budget: float = 1e-3,
) -> dict[str, Any]:
    """Comprehensive formal-language, monoid-invariant, spectral, and complexity analyzer
    for *String Rewriting* (`string_rewriting`).

    - Evaluates exact $m$-step derivation counts $N_m(s \\to t)$, $N_m(s \\to t')$, and
      **Janzing–Wocjan path differences** $\\Delta(m) = N_m(s \\to t) - N_m(s \\to t')$ [Zoo #59],
      verifying both the **Growth Promise** ($|\\Delta(n)| \\le c^n$ for $1 \\le n \\le m$) and
      **Gap Promise** ($|\\Delta(m)| \\ge \\varepsilon c^m$).
    - Evaluates **Random-Walk Mixing Discrepancies** $(P_{\\mathcal{R}}^m)_{t, s} - (P_{\\mathcal{R}}^m)_{t', s}$
      and continuous-time decay $e^{-\\mathcal{L}_{\\mathcal{R}} T}$ [Janzing & Wocjan, Zoo #58].
    - Computes Thue monoid congruence reachability & shortest geodesic rewrite distances, plus
      $O(L)$ **Parikh letter-count invariants** certifying unreachability even for $L = 10{,}000+$.
    - Runs exact $O(L^3 |P|)$ **CYK Context-Free Grammar** parse-tree counting [Zoo Description].
    - Scales analytically to **$L = 500$–$10{,}000+$ character strings** without allocating $|\\Sigma|^L$ states!
    """
    from tqg.algorithms.approximation_simulation.string_rewriting.common import (
        compute_thue_congruence_component,
        evaluate_string_rewriting_exact,
    )

    resolved = resolve_string_rewriting_specification(
        system,
        problem_type=problem_type,
        rules=rules,
        source_string=source_string,
        target_string=target_string,
        compare_string=compare_string,
        alphabet=alphabet,
        symmetric=symmetric,
        boundary=boundary,
        cfg_binary_rules=cfg_binary_rules,
        cfg_terminal_rules=cfg_terminal_rules,
        start_symbol=start_symbol,
    )
    eff_steps = int(steps if steps is not None else resolved["default_steps"])
    fam = resolved["grammar_family"]
    comp = estimate_string_rewriting_complexity_profile(resolved, eff_steps, error_budget=error_budget)

    if fam == "context_free_grammar":
        cyk = evaluate_cyk_cfg_derivations(
            resolved["cfg_binary_rules"],
            resolved["cfg_terminal_rules"],
            resolved["target_string"],
            resolved["compare_string"],
            start_symbol=resolved["start_symbol"],
        )
        return {
            "label": resolved["label"],
            "grammar_family": fam,
            "problem_type": resolved["problem_type"],
            "string_length_l": resolved["string_length_l"],
            "alphabet": list(resolved["alphabet"]),
            "num_system_qubits": resolved["num_system_qubits"],
            "exact_available": True,
            **cyk,
            "complexity": comp,
        }

    L = int(resolved["string_length_l"])
    sigma = int(resolved["alphabet_size"])
    n_sys = int(resolved["num_system_qubits"])
    parikh = compute_parikh_invariants(
        resolved["source_string"],
        resolved["target_string"],
        resolved["compare_string"],
        resolved["rules"],
        resolved["alphabet"],
    )

    # Analytical fast-path for large strings (|Sigma|^L > 1024 or L > 10)
    if (sigma ** min(L, 20)) > 1024 or n_sys > 10:
        num_r = len(resolved["rules"])
        k_max = int(resolved["max_rule_locality_k"])
        n_windows = L if resolved["boundary"] == "periodic" else max(1, L - k_max + 1)
        weight_sum = sum(abs(w) for _, _, w in resolved["rules"])
        is_sym = bool(resolved["symmetric"])
        op_norm_ub = float(n_windows * weight_sum * (2.0 if is_sym else 1.0))
        eff_c = float(growth_base_c) if growth_base_c is not None else (
            float(2.0 * weight_sum) if fam == "cursor_thue" else op_norm_ub
        )
        return {
            "label": resolved["label"],
            "grammar_family": fam,
            "problem_type": resolved["problem_type"],
            "string_length_l": L,
            "alphabet": list(resolved["alphabet"]),
            "alphabet_size": sigma,
            "qubits_per_symbol": resolved["qubits_per_symbol"],
            "num_system_qubits": n_sys,
            "num_rules": num_r,
            "max_rule_locality_k": k_max,
            "steps": eff_steps,
            "symmetric": is_sym,
            "boundary": resolved["boundary"],
            "exact_available": False,
            "operator_norm_upper_bound": op_norm_ub,
            "growth_base_c": eff_c,
            "chebyshev_degree": estimate_chebyshev_rewriting_degree(eff_steps, error_budget),
            "parikh_invariants": parikh,
            "certified_target_unreachable": not parikh["target_permitted_by_parikh"],
            "complexity": comp,
        }

    ex = evaluate_string_rewriting_exact(
        resolved,
        eff_steps,
        growth_base_c=growth_base_c,
        promise_gap_eps=promise_gap_eps,
        walk_time=walk_time,
    )
    cong = compute_thue_congruence_component(resolved["source_string"], resolved)
    pham, gen_terms = build_srs_pauli_operators(resolved)
    pauli_l1 = float(pham.one_norm) if pham is not None else float(sum(abs(c) for _, c in gen_terms))

    return {
        "label": resolved["label"],
        "grammar_family": fam,
        "problem_type": resolved["problem_type"],
        "string_length_l": L,
        "alphabet": list(resolved["alphabet"]),
        "alphabet_size": sigma,
        "qubits_per_symbol": int(resolved["qubits_per_symbol"]),
        "num_system_qubits": n_sys,
        "num_rules": len(resolved["rules"]),
        "max_rule_locality_k": int(resolved["max_rule_locality_k"]),
        "num_pauli_terms": len(gen_terms),
        "pauli_one_norm_alpha": pauli_l1,
        "symmetric": bool(resolved["symmetric"]),
        "boundary": resolved["boundary"],
        "exact_available": True,
        "chebyshev_degree": estimate_chebyshev_rewriting_degree(eff_steps, error_budget),
        "parikh_invariants": parikh,
        "thue_congruence": cong,
        **ex,
        "complexity": comp,
    }
