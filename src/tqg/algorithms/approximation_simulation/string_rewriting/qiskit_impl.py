"""Native Qiskit synthesis engine for *String Rewriting* (`string_rewriting`).

Implements 10 composable quantum string-rewriting, formal-grammar, spectral, and walk
synthesis strategies grounded in the Quantum Algorithm Zoo entry *String Rewriting*
and its cited and modern quantum complexity literature:
1. ``chebyshev_qsvt_rewriting``: Quadratically Accelerated Single-Ancilla GQSP / QSVT
   Binomial-Chebyshev Rewriting Walk $P_d(W) \\approx (H_{\\mathcal{R}} / \\alpha)^m$ of degree
   $d = \\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$ with a Zero-Toffoli Three-String Endpoint
   Interferometer for $\\Delta(m) = N_m(s \\to t) - N_m(s \\to t')$ [Janzing & Wocjan, Zoo #59;
   Gilyén et al., Zoo #433; Motlagh & Wiebe 2024].
2. ``janzing_wocjan_qpe``: Canonical Janzing–Wocjan Uncontrolled Quantum Phase Estimation on
   $U_0 = e^{i \\pi H_{\\mathcal{R}} / b_{\\mathrm{eff}}}$, simultaneously reconstructing the full
   trajectory $\\{\\Delta(n)\\}_{n=0}^m$ from a single circuit [Janzing & Wocjan (2010), Zoo #59, `arXiv:0705.1180`].
3. ``cfree_pauli_rewriting_lcu``: Vacuum-Anchored Control-Free ``PREP`` / ``PREP^\\dagger`` Pauli-Algebra
   LCU for symmetric Thue & directed Semi-Thue rewriting powers $(H_{\\mathcal{R}})^m$ [Berry et al., Zoo #244].
4. ``local_rule_brickwork_trotter``: Translationally Invariant $k$-Local Rule Brickwork Evolution &
   Central-Difference Cauchy Moment Interferometer with symbolic ``SymPy`` Parameter-Shift support [Zoo #59, #263].
5. ``sequential_rule_block_encoding``: Coherent $m$-Step Rule-Position LCU Block-Encoding $(U_{\\mathcal{R}})^m$
   with control-free step-ancilla ``PREP`` conjugation for Thue & Semi-Thue grammars [Low & Chuang, Zoo #382].
6. ``random_walk_mixing_rewriting``: Sparse Configuration-Graph Random-Walk Mixing $(P_{\\mathcal{R}}^m)_{t,s} - (P_{\\mathcal{R}}^m)_{t',s}$
   & Continuous-Time Laplacian Decay $e^{-\\mathcal{L}_{\\mathcal{R}} T}$ [Janzing & Wocjan (2006), Zoo #58, `arXiv:quant-ph/0610235`].
7. ``jordan_wielandt_semi_thue``: Ballistic Feynman-Clock Hermitian Dilation $H_{\\mathrm{clock}}$ converting
   irreversible directed Semi-Thue grammars $u \\to v$ into exact backtrack-free Hermitian Chebyshev walks!
8. ``cfg_pda_configuration_walk``: Chomsky Normal Form Context-Free Grammar / Pushdown Automaton
   Derivation Superposition Interferometer paired with exact CYK inside-chart parsing [Zoo Description].
9. ``dqc1_closed_derivation_trace``: Character-Purified One-Clean-Qubit ($\\mathsf{DQC1}$) Closed-Loop
   Derivation Trace $|\\Sigma|^{-L} \\mathrm{Tr}_{\\Sigma^L}(H_{\\mathcal{R}}^m)$ eliminating spectator-symbol leakage!
10. ``qae_rewriting_amplitude``: Sign-Preserving Coherent Brassard–Høyer–Mosca–Tapp Quantum Amplitude
    Estimation over the rewriting overlap oracle with $\\mathcal{O}(1/\\epsilon)$ Heisenberg scaling [Zoo #18].
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate, ZGate

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
    _build_hermitian_block_encoding_and_walk,
    _pauli_poly_multiply,
)
from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    compute_chebyshev_monomial_coefficients,
)
from tqg.algorithms.approximation_simulation.string_rewriting.common import (
    compute_central_difference_weights,
    compute_exact_string_rewriting_reference,
    encode_string_to_basis_index,
)
from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
    StringRewritingHyperparams,
    StringRewritingParams,
    _decompose_small_matrix_to_paulis,
    build_srs_pauli_operators,
    estimate_chebyshev_rewriting_degree,
    estimate_string_rewriting_complexity_profile,
    evaluate_cyk_cfg_derivations,
    resolve_string_rewriting_specification,
)
from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.gqsp import compute_gqsp_su2_gates
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm
from tqg.core.subroutine import CompiledSubroutine

ALGO_SLUG = "string_rewriting"


def _emit_mc_pauli_string_qiskit(
    qc: QuantumCircuit,
    ctrl_list: list[int],
    sys_wires: Sequence[int],
    paulis: Sequence[tuple[int, str]],
) -> None:
    """Apply multi-controlled Pauli string $P = \\bigotimes_{(q, \\sigma)} \\sigma_q$ with zero global phase."""
    for q, sym in paulis:
        tw = sys_wires[q]
        if sym == "X":
            qc.mcx(ctrl_list, tw)
        elif sym == "Z":
            qc.h(tw)
            qc.mcx(ctrl_list, tw)
            qc.h(tw)
        elif sym == "Y":
            qc.sdg(tw)
            qc.mcx(ctrl_list, tw)
            qc.s(tw)


def _sympy_to_qiskit_param(expr: Any, sym_cache: dict[str, Parameter]) -> Any:
    if isinstance(expr, (int, float)):
        return float(expr)
    if not isinstance(expr, sp.Basic) or not expr.free_symbols:
        return float(expr)
    subs_map: dict[sp.Symbol, Parameter] = {}
    for s in sorted(expr.free_symbols, key=lambda x: x.name):
        if s.name not in sym_cache:
            sym_cache[s.name] = Parameter(s.name)
        subs_map[s] = sym_cache[s.name]

    def _conv(e: sp.Basic) -> Any:
        if e.is_Number:
            return float(e.evalf())
        if isinstance(e, sp.Symbol):
            return subs_map[e]
        if isinstance(e, sp.Add):
            acc = _conv(e.args[0])
            for a in e.args[1:]:
                acc = acc + _conv(a)
            return acc
        if isinstance(e, sp.Mul):
            acc = _conv(e.args[0])
            for a in e.args[1:]:
                acc = acc * _conv(a)
            return acc
        raise ValueError(f"Unsupported SymPy expression '{expr}' for Qiskit ParameterExpression.")

    return _conv(sp.expand(expr))


def resolve_auto_string_rewriting_method(
    params: StringRewritingParams,
    hp: StringRewritingHyperparams,
    resolved: dict[str, Any],
) -> str:
    """Select the canonical synthesis strategy when ``method='auto'``."""
    if hp.method != "auto":
        return hp.method
    fam = resolved["grammar_family"]
    pt = str(params.problem_type or resolved.get("problem_type", "path_difference")).lower().strip()
    is_sym_angle = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters

    if fam == "context_free_grammar" or pt == "cfg_derivation_diff":
        return "cfg_pda_configuration_walk"
    if is_sym_angle or pt == "unitary_transition_diff":
        return "local_rule_brickwork_trotter"
    if pt == "closed_loop_trace":
        return "dqc1_closed_derivation_trace"
    if pt in ("random_walk_mixing_diff", "continuous_time_walk_diff"):
        return "random_walk_mixing_rewriting"
    if not resolved.get("symmetric", True) or pt in ("directed_derivation", "directed_path_difference"):
        return "jordan_wielandt_semi_thue"
    return "chebyshev_qsvt_rewriting"


def resolve_rewriting_endpoints(
    params: StringRewritingParams,
    resolved: dict[str, Any],
) -> dict[str, Any]:
    """Encode source string $s$, target string $t$, and optional comparison string $t'$
    into big-endian $n$-qubit computational basis indices and determine the endpoint normalization.
    """
    pt = str(params.problem_type or resolved["problem_type"])
    if resolved["grammar_family"] == "context_free_grammar" or pt == "cfg_derivation_diff":
        alpha = resolved["alphabet"]
        q_sym = int(resolved["qubits_per_symbol"])
        idx_t = encode_string_to_basis_index(resolved["target_string"], alpha, q_sym)
        tp_s = resolved.get("compare_string")
        idx_tp = encode_string_to_basis_index(tp_s, alpha, q_sym) if tp_s is not None else None
        has_diff = idx_tp is not None and idx_tp != idx_t
        return {
            "problem_type": pt,
            "idx_s": 0,
            "idx_t": idx_t,
            "idx_tp": idx_tp if has_diff else None,
            "is_difference": has_diff,
            "is_zero_diff": idx_tp is not None and idx_tp == idx_t,
            "endpoint_scale": math.sqrt(2.0) if has_diff else 1.0,
        }

    alpha = resolved["alphabet"]
    q_sym = int(resolved["qubits_per_symbol"])
    idx_s = encode_string_to_basis_index(resolved["source_string"], alpha, q_sym)
    if pt == "return_count":
        idx_t = idx_s
        idx_tp = None
    else:
        idx_t = encode_string_to_basis_index(resolved["target_string"], alpha, q_sym)
        use_diff = pt in (
            "path_difference",
            "directed_path_difference",
            "random_walk_mixing_diff",
            "continuous_time_walk_diff",
            "unitary_transition_diff",
        )
        tp_s = resolved.get("compare_string") if use_diff else None
        idx_tp = encode_string_to_basis_index(tp_s, alpha, q_sym) if tp_s is not None else None

    is_zero_diff = idx_tp is not None and idx_tp == idx_t
    has_diff = idx_tp is not None and idx_tp != idx_t
    return {
        "problem_type": pt,
        "idx_s": idx_s,
        "idx_t": idx_t,
        "idx_tp": idx_tp if has_diff else None,
        "is_difference": has_diff,
        "is_zero_diff": is_zero_diff,
        "endpoint_scale": 0.0 if is_zero_diff else (math.sqrt(2.0) if has_diff else 1.0),
    }


def append_zero_toffoli_three_string_prep_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    idx_s: int,
    idx_t: int,
    idx_tp: int | None,
) -> None:
    """Assuming ``probe_w`` and ``sys_wires`` start in $|0\\rangle$, prepare
    $$\\frac{1}{\\sqrt{2}}\\big(|0\\rangle_{\\mathrm{probe}} |\\psi_{\\mathrm{target}}\\rangle + |1\\rangle_{\\mathrm{probe}} |s\\rangle\\big)$$
    where $|\\psi_{\\mathrm{target}}\\rangle = \\frac{1}{\\sqrt{2}}(|t\\rangle - |t'\\rangle)$ (if ``idx_tp`` is given
    with $t \\ne t'$) or $|t\\rangle$ (single-target mode), using **ONLY 1Q/2Q Clifford gates (`H`, `X`, `CX`, `CH`, `CZ`)
    and ZERO 3-qubit Toffolis**!
    """
    n = len(sys_wires)
    qc.h(probe_w)
    if idx_tp is None or idx_tp == idx_t:
        for q in range(n):
            bs = (idx_s >> (n - 1 - q)) & 1
            bt = (idx_t >> (n - 1 - q)) & 1
            if bs == 1 and bt == 1:
                qc.x(sys_wires[q])
            elif bs == 0 and bt == 1:
                qc.cx(probe_w, sys_wires[q])
            elif bs == 1 and bt == 0:
                qc.x(sys_wires[q])
                qc.cx(probe_w, sys_wires[q])
    else:
        t_xor = idx_t ^ idx_s
        tp_xor = idx_tp ^ idx_s
        diff_qs = [q for q in range(n) if ((t_xor >> (n - 1 - q)) & 1) != ((tp_xor >> (n - 1 - q)) & 1)]
        q0 = diff_qs[0]
        b_t0 = (t_xor >> (n - 1 - q0)) & 1
        if b_t0 == 0:
            qc.cx(probe_w, sys_wires[q0])
            qc.ch(probe_w, sys_wires[q0])
        else:
            qc.ch(probe_w, sys_wires[q0])
            qc.cz(probe_w, sys_wires[q0])
            qc.cx(probe_w, sys_wires[q0])
        for q in diff_qs[1:]:
            b_tq = (t_xor >> (n - 1 - q)) & 1
            qc.cx(sys_wires[q0], sys_wires[q])
            if b_tq != b_t0:
                qc.cx(probe_w, sys_wires[q])
        diff_set = set(diff_qs)
        for q in range(n):
            if q not in diff_set and ((t_xor >> (n - 1 - q)) & 1) == 1:
                qc.cx(probe_w, sys_wires[q])
        for q in range(n):
            if (idx_s >> (n - 1 - q)) & 1:
                qc.x(sys_wires[q])
    # Flip probe so |0>_probe carries |psi_target> and |1>_probe carries |s>!
    qc.x(probe_w)


def _append_character_purified_dqc1_bath_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    bath_wires: Sequence[int],
    string_length_l: int,
    alphabet_size: int,
    qubits_per_symbol: int,
) -> None:
    """Prepare $L$ independent copies of $\\frac{1}{\\sqrt{|\\Sigma|}}\\sum_{a=0}^{|\\Sigma|-1} |a\\rangle_{\\mathrm{sys}} |a\\rangle_{\\mathrm{bath}}$
    so tracing out ``bath_wires`` yields the **exact** uniform mixture $I_{\\Sigma^L} / |\\Sigma|^L$
    with zero leakage into invalid character codes when $|\\Sigma| < 2^{q_{\\mathrm{sym}}}$!
    """
    if alphabet_size == (1 << qubits_per_symbol):
        for sw, bw in zip(sys_wires, bath_wires):
            qc.h(sw)
            qc.cx(sw, bw)
        return

    amps_char = np.zeros(1 << qubits_per_symbol, dtype=float)
    amps_char[:alphabet_size] = 1.0 / math.sqrt(alphabet_size)
    prep_char = build_mottonen_prep_circuit(amps_char, name=f"CharUnif_{alphabet_size}")
    elem_char = ir_to_qiskit(qiskit_to_ir(prep_char))
    for pos in range(string_length_l):
        s_slot = list(sys_wires[pos * qubits_per_symbol : (pos + 1) * qubits_per_symbol])
        b_slot = list(bath_wires[pos * qubits_per_symbol : (pos + 1) * qubits_per_symbol])
        qc.compose(elem_char, qubits=list(reversed(s_slot)), inplace=True)
        for sw_i, bw_i in zip(s_slot, b_slot):
            qc.cx(sw_i, bw_i)


def _build_gqsp_rewriting_operator_qiskit(
    pham: PauliHamiltonian,
    steps: int,
    degree: int,
    hp: StringRewritingHyperparams,
) -> tuple[QuantumCircuit, float, dict[str, Any]]:
    """Build Single-Ancilla GQSP operator $U_{\\mathrm{GQSP}}$ approximating $(H / \\alpha)^m$."""
    n_q = pham.num_qubits
    if steps == 0:
        return QuantumCircuit(n_q, name="IdentityStep0"), 1.0, {
            "chebyshev_degree": 0,
            "gqsp_scale": 1.0,
            "alpha": 1.0,
            "tail_error_bound": 0.0,
        }

    eff_sel = (
        "unary_iteration"
        if hp.select_strategy in ("multiplexed", "unary", "unary_iteration") and len(pham.terms) >= 8
        else hp.select_strategy
    )
    _, raw_walk_qc, alpha, m_block, work_wires = _build_hermitian_block_encoding_and_walk(
        pham,
        prep_strategy=hp.prep_strategy,
        select_strategy=eff_sel,
    )
    walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
    d = max(1 if (steps % 2 == 1) else 0, min(steps, int(degree)))
    if d == 0:
        laurent_0, _, tail_0 = compute_chebyshev_monomial_coefficients(steps, max_degree=0)
        c0 = float(laurent_0[0])
        return QuantumCircuit(n_q, name="ChebDeg0"), (alpha**steps) / max(c0, 1e-15), {
            "chebyshev_degree": 0,
            "gqsp_scale": c0,
            "alpha": float(alpha),
            "tail_error_bound": float(tail_0),
        }

    laurent_raw, _, tail_err = compute_chebyshev_monomial_coefficients(steps, max_degree=d)
    grid = np.fft.fft(laurent_raw, n=4096)
    peak = max(1.0, float(np.max(np.abs(grid))))
    gqsp_scale = (1.0 - hp.gqsp_eta) / peak
    r_gates = compute_gqsp_su2_gates(gqsp_scale * laurent_raw)

    n_walk = walk_qc.num_qubits
    gqsp_wire = n_walk
    qc = QuantumCircuit(n_walk + 1, name="gqsp_string_rewriting")
    walk_wires = list(range(n_walk))
    walk_gate = walk_qc.to_gate(label="W_SRS")
    walk_inv = walk_qc.inverse().to_gate(label="W_SRS_dg")
    c1_walk = walk_gate.control(1)

    for _ in range(d):
        qc.append(walk_inv, walk_wires)
    qc.append(UnitaryGate(r_gates[0], label="R_0"), [gqsp_wire])
    for idx_r, r_m in enumerate(r_gates[1:], start=1):
        qc.x(gqsp_wire)
        qc.append(c1_walk, [gqsp_wire] + walk_wires)
        qc.x(gqsp_wire)
        qc.append(UnitaryGate(r_m, label=f"R_{idx_r}"), [gqsp_wire])

    elem_qc = ir_to_qiskit(qiskit_to_ir(qc))
    eff_subnorm = (alpha**steps) / gqsp_scale
    return elem_qc, float(eff_subnorm), {
        "chebyshev_degree": d,
        "gqsp_scale": float(gqsp_scale),
        "alpha": float(alpha),
        "block_ancilla_qubits": m_block,
        "unary_work_qubits": len(work_wires),
        "gqsp_ancilla_qubits": 1,
        "tail_error_bound": float(tail_err),
    }


def _build_markov_and_laplacian_pauli_hamiltonians(
    resolved: dict[str, Any],
) -> tuple[PauliHamiltonian, PauliHamiltonian, float]:
    """Construct exact $n$-qubit `PauliHamiltonian` operators for the lazy-regularized Markov walk
    $P_{\\mathcal{R}} = I - \\frac{1}{d_{\\max}} \\mathcal{L}_{\\mathcal{R}}$ and Laplacian $\\mathcal{L}_{\\mathcal{R}}$
    locally in $O(L |R| 4^{k q_{\\mathrm{sym}}})$ time!
    """
    L = int(resolved["string_length_l"])
    q_sym = int(resolved["qubits_per_symbol"])
    n_tot = int(resolved["num_system_qubits"])
    alpha = tuple(resolved["alphabet"])
    char_map = {ch: i for i, ch in enumerate(alpha)}
    symmetric = bool(resolved["symmetric"])
    boundary = str(resolved["boundary"])
    rules: list[tuple[str, str, complex]] = list(resolved["rules"])

    def _sub_int(sub: str) -> int:
        acc = 0
        for ch in sub:
            acc = (acc << q_sym) | char_map[ch]
        return acc

    # Local Laplacian L_{r, p} = D_{r, p} - A_{r, p} on each k-character window!
    by_k_lap: dict[int, np.ndarray] = {}
    d_max_bound = 0.0
    for u, v, w in rules:
        k = len(u)
        if k > L:
            continue
        m_loc = k * q_sym
        dim_loc = 1 << m_loc
        if k not in by_k_lap:
            by_k_lap[k] = np.zeros((dim_loc, dim_loc), dtype=complex)
        iu, iv = _sub_int(u), _sub_int(v)
        wr = float(complex(w).real)
        by_k_lap[k][iv, iu] -= wr
        by_k_lap[k][iu, iu] += abs(wr)
        if symmetric and iu != iv:
            by_k_lap[k][iu, iv] -= wr
            by_k_lap[k][iv, iv] += abs(wr)

    # Exact d_max if small L, else rigorous local window bound!
    if (len(alpha) ** min(L, 16)) <= 1024 and n_tot <= 10:
        from tqg.algorithms.approximation_simulation.string_rewriting.common import (
            build_lazy_markov_and_laplacian_matrices,
            enumerate_combinatorial_rewriting_matrix,
        )

        adj_m, _, _ = enumerate_combinatorial_rewriting_matrix(resolved)
        _, _, d_max_bound = build_lazy_markov_and_laplacian_matrices(adj_m)
    else:
        n_win = L if boundary == "periodic" else max(1, L - int(resolved["max_rule_locality_k"]) + 1)
        d_max_bound = max(1.0, float(n_win * sum(abs(w) for _, _, w in rules) * (2.0 if symmetric else 1.0)))

    lap_map: dict[tuple[tuple[int, str], ...], float] = {}
    for k, loc_lap in by_k_lap.items():
        loc_terms = _decompose_small_matrix_to_paulis(loc_lap)
        max_p = L if (boundary == "periodic" and L > k) else (L - k + 1)
        for p in range(max_p):
            for loc_paulis, c_v in loc_terms:
                mapped = sorted(
                    (((p + (lq // q_sym)) % L) * q_sym + (lq % q_sym), sym)
                    for lq, sym in loc_paulis
                )
                key = tuple(mapped)
                lap_map[key] = lap_map.get(key, 0.0) + float(c_v.real)

    lap_terms = [PauliTerm(num_qubits=n_tot, paulis=kp, coeff=cv) for kp, cv in lap_map.items() if abs(cv) > 1e-14]
    if not lap_terms:
        lap_terms = [PauliTerm(num_qubits=n_tot, paulis=(), coeff=0.0)]

    p_map: dict[tuple[tuple[int, str], ...], float] = {(): 1.0}
    for kp, cv in lap_map.items():
        p_map[kp] = p_map.get(kp, 0.0) - (cv / d_max_bound)
    p_terms = [PauliTerm(num_qubits=n_tot, paulis=kp, coeff=cv) for kp, cv in p_map.items() if abs(cv) > 1e-14]
    if not p_terms:
        p_terms = [PauliTerm(num_qubits=n_tot, paulis=(), coeff=1.0)]

    return (
        PauliHamiltonian(num_qubits=n_tot, terms=p_terms),
        PauliHamiltonian(num_qubits=n_tot, terms=lap_terms),
        float(d_max_bound),
    )


def _build_feynman_clock_semi_thue_hamiltonian(
    gen_terms: list[tuple[tuple[tuple[int, str], ...], complex]],
    num_sys_qubits: int,
    steps: int,
) -> tuple[PauliHamiltonian, int]:
    """Construct the Hermitian ballistic Feynman-clock operator on $q_{\\mathrm{clk}} + n$ qubits:
    $$H_{\\mathrm{clock}} = \\sum_{\\tau=0}^{m-1} \\Big(|\\tau+1\\rangle\\langle \\tau| \\otimes T_{\\mathcal{R}} + |\\tau\\rangle\\langle \\tau+1| \\otimes T_{\\mathcal{R}}^\\dagger\\Big),$$
    satisfying $\\langle m_{\\mathrm{clk}}, \\psi | H_{\\mathrm{clock}}^m | 0_{\\mathrm{clk}}, s \\rangle \\equiv \\langle \\psi | T_{\\mathcal{R}}^m | s \\rangle$
    with **zero backward-step contamination**!
    """
    m = max(1, int(steps))
    q_clk = max(1, int(math.ceil(math.log2(m + 1))))
    dim_clk = 1 << q_clk

    # Clock step matrices E_+ = sum_{tau=0}^{m-1} |tau+1><tau| and E_- = E_+^T
    e_plus = np.zeros((dim_clk, dim_clk), dtype=complex)
    for tau in range(m):
        e_plus[tau + 1, tau] = 1.0
    clk_plus_paulis = _decompose_small_matrix_to_paulis(e_plus)

    acc_real: dict[tuple[tuple[int, str], ...], float] = {}
    for c_paulis, c_clk in clk_plus_paulis:
        for s_paulis, c_sys in gen_terms:
            # (c_clk * P_clk) \otimes (c_sys * P_sys) + h.c. = 2 * Re(c_clk * c_sys) * (P_clk \otimes P_sys)
            # because Pauli strings P_clk and P_sys are Hermitian!
            coeff_re = 2.0 * float((c_clk * c_sys).real)
            if abs(coeff_re) > 1e-14:
                combined = tuple(c_paulis) + tuple((q_clk + sq, sym) for sq, sym in s_paulis)
                acc_real[combined] = acc_real.get(combined, 0.0) + coeff_re

    n_clk_tot = q_clk + num_sys_qubits
    terms = [PauliTerm(num_qubits=n_clk_tot, paulis=kp, coeff=cv) for kp, cv in acc_real.items() if abs(cv) > 1e-14]
    if not terms:
        terms = [PauliTerm(num_qubits=n_clk_tot, paulis=(), coeff=0.0)]
    return PauliHamiltonian(num_qubits=n_clk_tot, terms=terms), q_clk


def _append_brickwork_pauli_evolution_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    pham: PauliHamiltonian,
    tau_expr: Any,
    suzuki_order: int,
    trotter_steps: int,
    sym_cache: dict[str, Parameter],
) -> None:
    """Append probe-controlled $e^{-i H_{\\mathcal{R}} \\tau}$ grouped by commuting brickwork cliques
    and decomposed into pure 1Q/2Q Clifford + ``rz``/``p`` gates for exact Parameter-Shift gradients!
    """
    steps = max(1, int(trotter_steps))
    dt = tau_expr / float(steps)

    def _emit_term(paulis: tuple[tuple[int, str], ...], coeff: float, weight: float) -> None:
        ang_half = _sympy_to_qiskit_param(coeff * weight * dt, sym_cache)
        if not paulis:
            qc.p(_sympy_to_qiskit_param(-coeff * weight * dt, sym_cache), probe_w)
            return
        active = [(sys_wires[q], sym) for q, sym in paulis]
        for qw, sym in active:
            if sym == "X":
                qc.h(qw)
            elif sym == "Y":
                qc.sdg(qw)
                qc.h(qw)
        tq = active[-1][0]
        for qw, _ in active[:-1]:
            qc.cx(qw, tq)
        qc.rz(ang_half, tq)
        qc.cx(probe_w, tq)
        qc.rz(-ang_half, tq)
        qc.cx(probe_w, tq)
        for qw, _ in reversed(active[:-1]):
            qc.cx(qw, tq)
        for qw, sym in active:
            if sym == "X":
                qc.h(qw)
            elif sym == "Y":
                qc.h(qw)
                qc.s(qw)

    cliques = pham.commuting_groups()
    flat_terms = [t for grp in cliques for t in grp.terms if abs(t.coeff.real) > 1e-14]
    for _ in range(steps):
        if suzuki_order >= 2 and len(flat_terms) > 1:
            for t in flat_terms:
                _emit_term(t.paulis, float(t.coeff.real), 0.5)
            for t in reversed(flat_terms):
                _emit_term(t.paulis, float(t.coeff.real), 0.5)
        else:
            for t in flat_terms:
                _emit_term(t.paulis, float(t.coeff.real), 1.0)


def compile_qiskit_string_rewriting(config: TQGConfig) -> CompiledSubroutine:
    """Compile a *String Rewriting* subroutine natively in Qiskit across all 10 synthesis paradigms."""
    import tqg

    params = StringRewritingParams.from_dict(config.parameters)
    hp = StringRewritingHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_string_rewriting_specification(
        params.system,
        problem_type=params.problem_type,
        rules=params.rules,
        source_string=params.source_string,
        target_string=params.target_string,
        compare_string=params.compare_string,
        alphabet=params.alphabet,
        symmetric=params.symmetric,
        boundary=params.boundary,
        cfg_binary_rules=params.cfg_binary_rules,
        cfg_terminal_rules=params.cfg_terminal_rules,
        start_symbol=params.start_symbol,
    )
    steps = int(params.steps if params.steps is not None else resolved["default_steps"])
    method = resolve_auto_string_rewriting_method(params, hp, resolved)
    endpoints = resolve_rewriting_endpoints(params, resolved)
    pt = endpoints["problem_type"]
    n_sys = int(resolved["num_system_qubits"])

    # Analytical resource_only fast path scaling to L = 50 - 10,000+ character strings!
    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_string_rewriting_resources

        qre = estimate_string_rewriting_resources(
            params.system if params.system is not None else n_sys,
            steps=steps,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        tot_log = qre.total_logical_qubits
        n_d = int(hp.qpe_ancillas or 5) + 1 if method == "janzing_wocjan_qpe" else 1
        ir_ro = QuantumIRCircuit(
            num_qubits=tot_log,
            instructions=[],
            data_qubits=tuple(range(min(n_d, tot_log))),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(min(n_d, tot_log), tot_log)),
            ),
            name=config.name,
            metadata={"method": method, "compilation_mode": "resource_only", "qre": qre.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qiskit",
            ir=ir_ro,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={
                "selected_method": method,
                "problem_type": pt,
                "steps": steps,
                "compilation_mode": "resource_only",
                "resource_estimate": qre.to_dict(),
            },
        )

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "system_label": resolved["label"],
        "grammar_family": resolved["grammar_family"],
        "problem_type": pt,
        "steps": steps,
        "string_length_l": int(resolved["string_length_l"]),
        "alphabet_size": int(resolved["alphabet_size"]),
        "qubits_per_symbol": int(resolved["qubits_per_symbol"]),
        "num_system_qubits": n_sys,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_string_rewriting_complexity_profile(resolved, steps, hp.error_budget),
    }

    # ------------------------------------------------------------------
    # Strategy 8: `cfg_pda_configuration_walk` (Chomsky Normal Form CFG / PDA)
    # ------------------------------------------------------------------
    if method == "cfg_pda_configuration_walk":
        if resolved["grammar_family"] != "context_free_grammar":
            raise ValueError("Method 'cfg_pda_configuration_walk' requires a Context-Free Grammar specification.")
        cyk = evaluate_cyk_cfg_derivations(
            resolved["cfg_binary_rules"],
            resolved["cfg_terminal_rules"],
            resolved["target_string"],
            resolved["compare_string"],
            start_symbol=resolved["start_symbol"],
        )
        L_cfg = int(resolved["string_length_l"])
        alpha_cfg = resolved["alphabet"]
        q_sym_cfg = int(resolved["qubits_per_symbol"])
        dim_sys = 1 << n_sys

        # Build normalized derivation-tree amplitude state |Psi_CFG> = sum_w Trees_G(w) |w> / Z_G
        vec_cfg = np.zeros(dim_sys, dtype=float)
        if (len(alpha_cfg) ** L_cfg) <= 256:
            for tup in itertools.product(alpha_cfg, repeat=L_cfg):
                w_cand = "".join(tup)
                c_w = evaluate_cyk_cfg_derivations(
                    resolved["cfg_binary_rules"],
                    resolved["cfg_terminal_rules"],
                    w_cand,
                    None,
                    start_symbol=resolved["start_symbol"],
                )["target_parse_trees"]
                if c_w > 0:
                    vec_cfg[encode_string_to_basis_index(w_cand, alpha_cfg, q_sym_cfg)] = float(c_w)
        else:
            vec_cfg[endpoints["idx_t"]] = float(cyk["target_parse_trees"])
            if endpoints["idx_tp"] is not None:
                vec_cfg[endpoints["idx_tp"]] = float(cyk["compare_parse_trees"])

        z_norm = float(np.linalg.norm(vec_cfg))
        tot_q = 1 + n_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_sys))

        if z_norm < 1e-15 or endpoints["is_zero_diff"]:
            # Zero derivations -> <Z_0> == 0 via H(0) - Z(0) - H(0) == X(0)? Wait: H Z H = X gives |1> -> <Z_0> = -1!
            # Instead, single H(0) gives |+> -> <Z_0> == 0.0!
            qc.h(probe_w)
            rescaling_factor = 0.0
        else:
            # Prepare |0>_p |psi_target> + |1>_p |0^n>, then controlled-PrepCFG on probe == 1!
            append_zero_toffoli_three_string_prep_qiskit(
                qc, probe_w, sys_w, 0, endpoints["idx_t"], endpoints["idx_tp"]
            )
            prep_cfg = ir_to_qiskit(
                qiskit_to_ir(build_mottonen_prep_circuit(vec_cfg / z_norm, name="PrepCFG"))
            )
            qc.append(prep_cfg.to_gate(label="U_PDA").control(1), [probe_w] + list(reversed(sys_w)))
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = float(z_norm * endpoints["endpoint_scale"])

        output_encoding = "hadamard_overlap"
        diagnostics.update(cyk)
        diagnostics["cfg_partition_norm"] = z_norm
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    else:
        pham_srs, gen_terms = build_srs_pauli_operators(resolved)

        # ------------------------------------------------------------------
        # Symbolic Mode or Strategy 4: `local_rule_brickwork_trotter`
        # ------------------------------------------------------------------
        if is_symbolic or (method == "local_rule_brickwork_trotter" and pt == "unitary_transition_diff") or (
            method == "local_rule_brickwork_trotter" and params.evaluation_angle is not None
        ):
            if pham_srs is None:
                raise ValueError(
                    "Method 'local_rule_brickwork_trotter' requires a symmetric SRS (Hermitian H_R)."
                )
            tau_val: Any = (
                sym_theta
                if is_symbolic
                else (
                    float(params.evaluation_angle)
                    if params.evaluation_angle is not None
                    else float(params.walk_time)
                )
            )
            tot_q = 1 + n_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + n_sys))
            append_zero_toffoli_three_string_prep_qiskit(
                qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
            )
            sym_cache: dict[str, Parameter] = {}
            _append_brickwork_pauli_evolution_qiskit(
                qc,
                probe_w,
                sys_w,
                pham_srs,
                tau_val,
                hp.suzuki_order,
                hp.trotter_steps,
                sym_cache,
            )
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = float(endpoints["endpoint_scale"])
            output_encoding = "hadamard_overlap"
            diagnostics["zero_toffoli_endpoint_prep"] = True
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )
            if is_symbolic:
                ir_sym = qiskit_to_ir(
                    qc,
                    name=config.name,
                    data_qubits=data_qs,
                    ancilla_contract=ancilla_contract,
                    metadata={"method": method, "engine": "qiskit_native", "symbolic_characteristic": True},
                )
                diagnostics["rescaling_factor"] = rescaling_factor
                diagnostics["output_encoding"] = output_encoding
                return CompiledSubroutine(
                    name=config.name,
                    algorithm_slug=ALGO_SLUG,
                    source_language="qiskit",
                    ir=ir_sym,
                    native_artifact=qc,
                    language_config=config.language,
                    compilation_config=config.compilation,
                    diagnostics=diagnostics,
                )

        # ------------------------------------------------------------------
        # Strategy 4 (Numeric Moment Mode): `local_rule_brickwork_trotter` via Central-Difference Cauchy LCU
        # ------------------------------------------------------------------
        elif method == "local_rule_brickwork_trotter":
            if pham_srs is None:
                raise ValueError("Method 'local_rule_brickwork_trotter' requires a symmetric SRS.")
            norm_est = (
                float(np.linalg.norm(pham_srs.to_matrix("big"), ord=2))
                if n_sys <= 6
                else max(1.0, float(pham_srs.one_norm))
            )
            step_dt = min(0.12, 0.45 / max(1.0, norm_est))
            stencil = compute_central_difference_weights(steps, step_dt)
            m_pts = len(stencil)
            m_lcu = max(1, int(math.ceil(math.log2(max(2, m_pts)))))
            dim_lcu = 1 << m_lcu

            mags = np.zeros(dim_lcu, dtype=float)
            phs = np.ones(dim_lcu, dtype=complex)
            for idx_j, (_, w_j) in enumerate(stencil):
                mags[idx_j] = abs(w_j)
                if abs(w_j) > 1e-15:
                    phs[idx_j] = w_j / abs(w_j)
            subnorm_f = float(np.sum(mags))
            amps_f = np.sqrt(mags / max(subnorm_f, 1e-15))
            prep_f = build_mottonen_prep_circuit(amps_f, name="PREP_Cauchy")

            tot_q = 1 + n_sys + m_lcu
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + n_sys))
            lcu_w = list(range(1 + n_sys, tot_q))

            append_zero_toffoli_three_string_prep_qiskit(
                qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
            )
            # Control-free PREP / PREP^\dagger on lcu_w!
            qc.compose(prep_f, qubits=lcu_w, inplace=True)

            if n_sys <= 5:
                # Diagonalize H_R = V diag(ev_h) V^\dagger once (<=5Q UnitaryGate) and apply one single
                # phase DiagonalGate on (reversed(sys_w) + lcu_w + [probe_w]): V @ I @ V^\dagger == I on probe=0!
                dim_sys_b = 1 << n_sys
                ev_h, evec_h = np.linalg.eigh(np.real(pham_srs.to_matrix("big")))
                t_map = {idx_j: float(t_j) for idx_j, (t_j, _) in enumerate(stencil)}
                diag_all: list[complex] = [1.0 + 0.0j] * (dim_sys_b * dim_lcu)
                for idx_j in range(dim_lcu):
                    t_j = t_map.get(idx_j, 0.0)
                    ph_j = complex(phs[idx_j])
                    if abs(t_j) < 1e-15:
                        diag_all.extend([ph_j] * dim_sys_b)
                    else:
                        for lam_k in ev_h:
                            diag_all.append(ph_j * complex(np.exp(-1.0j * float(lam_k) * t_j)))
                vh_gate = UnitaryGate(evec_h, label="V_Brick")
                qc.append(vh_gate.inverse(), list(reversed(sys_w)))
                qc.append(DiagonalGate(diag_all), list(reversed(sys_w)) + lcu_w + [probe_w])
                qc.append(vh_gate, list(reversed(sys_w)))
            else:
                if np.any(np.abs(phs - 1.0) > 1e-14):
                    qc.append(DiagonalGate([1.0 + 0.0j] * dim_lcu + phs.tolist()), lcu_w + [probe_w])
                for idx_j, (t_j, _) in enumerate(stencil):
                    if abs(t_j) < 1e-15:
                        continue
                    sub_e = tqg.build_hamiltonian_subroutine(
                        pham_srs,
                        time=float(t_j),
                        method="commuting_trotter",
                        suzuki_order=hp.suzuki_order,
                        error_budget=min(1e-7, 0.01 * hp.error_budget),
                    )
                    u_e = ir_to_qiskit(sub_e.ir)
                    zero_l = [lcu_w[b] for b in range(m_lcu) if ((idx_j >> b) & 1) == 0]
                    if zero_l:
                        qc.x(zero_l)
                    qc.append(u_e.to_gate().control(1 + m_lcu), [probe_w] + lcu_w + sys_w)
                    if zero_l:
                        qc.x(zero_l)

            qc.compose(prep_f.inverse(), qubits=lcu_w, inplace=True)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = float(subnorm_f * endpoints["endpoint_scale"])
            output_encoding = "hadamard_overlap"
            diagnostics.update(
                {
                    "cauchy_stencil_points": m_pts,
                    "cauchy_step_dt": float(step_dt),
                    "zero_toffoli_endpoint_prep": True,
                }
            )
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )

        # ------------------------------------------------------------------
        # Strategy 1 & 6: `chebyshev_qsvt_rewriting` / `random_walk_mixing_rewriting`
        # ------------------------------------------------------------------
        elif method in ("chebyshev_qsvt_rewriting", "random_walk_mixing_rewriting"):
            if not resolved.get("symmetric", True):
                raise ValueError(
                    f"Method '{method}' requires a symmetric Thue SRS; use 'jordan_wielandt_semi_thue', "
                    f"'cfree_pauli_rewriting_lcu', or 'sequential_rule_block_encoding' for directed Semi-Thue systems."
                )

            if pt == "continuous_time_walk_diff":
                _, lap_ham, d_max_rw = _build_markov_and_laplacian_pauli_hamiltonians(resolved)
                import scipy.linalg as _sla
                from qiskit.circuit.library import UCRYGate

                lap_dense = np.real(lap_ham.to_matrix("big"))
                ev_l, evec_l = np.linalg.eigh(lap_dense)
                lam_ct = np.clip(np.exp(-float(params.walk_time) * np.maximum(0.0, ev_l)), 0.0, 1.0)
                angles_ct = [0.0] * (1 << n_sys) + [2.0 * math.acos(float(lv)) for lv in lam_ct]

                tot_q = 1 + n_sys + 1  # probe=0, sys=1..n_sys, rot_anc=1+n_sys
                qc = QuantumCircuit(tot_q, name=config.name)
                probe_w = 0
                sys_w = list(range(1, 1 + n_sys))
                rot_w = 1 + n_sys
                append_zero_toffoli_three_string_prep_qiskit(
                    qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                )
                # Uncontrolled eigenbasis change V^\dagger on sys_w, probe-controlled UCRY dilation, uncontrolled V:
                # on probe == 0, V @ I @ V^\dagger == I leaves |psi_target> untouched with ZERO >4Q UnitaryGates!
                v_gate = UnitaryGate(evec_l, label="V_Lap")
                qc.append(v_gate.inverse(), list(reversed(sys_w)))
                qc.append(UCRYGate(angles_ct), [rot_w] + list(reversed([probe_w] + sys_w)))
                qc.append(v_gate, list(reversed(sys_w)))
                if params.quadrature == "imag":
                    qc.sdg(probe_w)
                qc.h(probe_w)
                rescaling_factor = float(endpoints["endpoint_scale"])
                output_encoding = "hadamard_overlap"
                diagnostics["max_rewrite_degree"] = d_max_rw
                diagnostics["continuous_time_walk_T"] = float(params.walk_time)
                data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
                ancilla_contract = AncillaContract(
                    discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
                )
            else:
                if method == "random_walk_mixing_rewriting" or pt == "random_walk_mixing_diff":
                    active_ham, _, d_max_rw = _build_markov_and_laplacian_pauli_hamiltonians(resolved)
                    diagnostics["max_rewrite_degree"] = d_max_rw
                else:
                    assert pham_srs is not None
                    active_ham = pham_srs

                eff_deg = (
                    hp.chebyshev_degree
                    if hp.chebyshev_degree is not None
                    else (steps if steps <= 6 else estimate_chebyshev_rewriting_degree(steps, 0.5 * hp.error_budget))
                )
                eff_sel = (
                    "unary_iteration"
                    if hp.select_strategy in ("multiplexed", "unary", "unary_iteration") and len(active_ham.terms) >= 8
                    else hp.select_strategy
                )
                d_gqsp = 0 if steps == 0 else max(1 if (steps % 2 == 1) else 0, min(steps, int(eff_deg)))

                if steps == 0 or d_gqsp == 0:
                    op_qc, subnorm_op, meta_g = _build_gqsp_rewriting_operator_qiskit(
                        active_ham, steps, eff_deg, hp
                    )
                    diagnostics.update(meta_g)
                    n_op = op_qc.num_qubits
                    if pt == "closed_loop_trace":
                        tot_q = 1 + n_op + n_sys
                        qc = QuantumCircuit(tot_q, name=config.name)
                        probe_w = 0
                        sys_w = list(range(1, 1 + n_sys))
                        bath_w = list(range(1 + n_op, tot_q))
                        qc.h(probe_w)
                        _append_character_purified_dqc1_bath_qiskit(
                            qc,
                            sys_w,
                            bath_w,
                            int(resolved["string_length_l"]),
                            int(resolved["alphabet_size"]),
                            int(resolved["qubits_per_symbol"]),
                        )
                        if params.quadrature == "imag":
                            qc.sdg(probe_w)
                        qc.h(probe_w)
                        rescaling_factor = float(subnorm_op)
                    else:
                        tot_q = 1 + n_op
                        qc = QuantumCircuit(tot_q, name=config.name)
                        probe_w = 0
                        sys_w = list(range(1, 1 + n_sys))
                        append_zero_toffoli_three_string_prep_qiskit(
                            qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                        )
                        if params.quadrature == "imag":
                            qc.sdg(probe_w)
                        qc.h(probe_w)
                        rescaling_factor = float(subnorm_op * endpoints["endpoint_scale"])
                        diagnostics["zero_toffoli_endpoint_prep"] = True
                else:
                    # Toffoli-uncomputed 1-controlled GQSP Hadamard test: avoids doubly controlling W_SRS!
                    _, raw_walk_qc, alpha_g, m_block_g, work_wires_g = _build_hermitian_block_encoding_and_walk(
                        active_ham,
                        prep_strategy=hp.prep_strategy,
                        select_strategy=eff_sel,
                    )
                    walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
                    n_walk = walk_qc.num_qubits
                    c1_tmp = QuantumCircuit(n_walk + 1)
                    c1_tmp.append(walk_qc.to_gate(label="W_SRS").control(1), range(n_walk + 1))
                    c1_walk_qc = ir_to_qiskit(qiskit_to_ir(c1_tmp))
                    c1_walk_inv_qc = c1_walk_qc.inverse()

                    laurent_raw, _, tail_err = compute_chebyshev_monomial_coefficients(steps, max_degree=d_gqsp)
                    grid_g = np.fft.fft(laurent_raw, n=4096)
                    peak_g = max(1.0, float(np.max(np.abs(grid_g))))
                    gqsp_scale = (1.0 - hp.gqsp_eta) / peak_g
                    r_gates = compute_gqsp_su2_gates(gqsp_scale * laurent_raw)
                    subnorm_op = float((alpha_g**steps) / gqsp_scale)
                    diagnostics.update(
                        {
                            "chebyshev_degree": d_gqsp,
                            "gqsp_scale": float(gqsp_scale),
                            "alpha": float(alpha_g),
                            "block_ancilla_qubits": m_block_g,
                            "unary_work_qubits": len(work_wires_g),
                            "gqsp_ancilla_qubits": 2,
                            "tail_error_bound": float(tail_err),
                        }
                    )

                    n_op = n_walk + 2  # walk_wires + gqsp_w + clean Toffoli-AND helper wire
                    probe_w = 0
                    sys_w = list(range(1, 1 + n_sys))
                    walk_w = list(range(1, 1 + n_walk))
                    gqsp_w = 1 + n_walk
                    and_w = 2 + n_walk

                    if pt == "closed_loop_trace":
                        tot_q = 1 + n_op + n_sys
                        qc = QuantumCircuit(tot_q, name=config.name)
                        bath_w = list(range(1 + n_op, tot_q))
                        qc.h(probe_w)
                        _append_character_purified_dqc1_bath_qiskit(
                            qc,
                            sys_w,
                            bath_w,
                            int(resolved["string_length_l"]),
                            int(resolved["alphabet_size"]),
                            int(resolved["qubits_per_symbol"]),
                        )
                        rescaling_factor = float(subnorm_op)
                    else:
                        tot_q = 1 + n_op
                        qc = QuantumCircuit(tot_q, name=config.name)
                        append_zero_toffoli_three_string_prep_qiskit(
                            qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                        )
                        rescaling_factor = float(subnorm_op * endpoints["endpoint_scale"])
                        diagnostics["zero_toffoli_endpoint_prep"] = True

                    for _ in range(d_gqsp):
                        qc.compose(c1_walk_inv_qc, qubits=[probe_w] + walk_w, inplace=True)
                    qc.append(UnitaryGate(r_gates[0], label="R_0").control(1), [probe_w, gqsp_w])
                    for idx_r, r_m in enumerate(r_gates[1:], start=1):
                        qc.x(gqsp_w)
                        qc.ccx(probe_w, gqsp_w, and_w)
                        qc.compose(c1_walk_qc, qubits=[and_w] + walk_w, inplace=True)
                        qc.ccx(probe_w, gqsp_w, and_w)
                        qc.x(gqsp_w)
                        qc.append(UnitaryGate(r_m, label=f"R_{idx_r}").control(1), [probe_w, gqsp_w])
                    if params.quadrature == "imag":
                        qc.sdg(probe_w)
                    qc.h(probe_w)

                output_encoding = "hadamard_overlap"
                data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
                ancilla_contract = AncillaContract(
                    discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
                )

        # ------------------------------------------------------------------
        # Strategy 2: `janzing_wocjan_qpe` (Janzing & Wocjan 2010 [Zoo #59])
        # ------------------------------------------------------------------
        elif method == "janzing_wocjan_qpe":
            if pham_srs is None:
                raise ValueError("Method 'janzing_wocjan_qpe' requires a symmetric SRS (Hermitian H_R).")
            r_bits = int(
                hp.qpe_ancillas
                if hp.qpe_ancillas is not None
                else min(6, max(4, int(math.ceil(math.log2(max(16.0, 2.0 * math.pi * max(1, steps) / max(hp.error_budget, 1e-2)))))))
            )
            b_bound = float(pham_srs.one_norm)
            if n_sys <= 6:
                b_bound = float(np.linalg.norm(pham_srs.to_matrix("big"), ord=2))
            qpe_scale = 1.125 * max(b_bound, 1e-6)
            t0 = -math.pi / qpe_scale  # exp(-i H t0) = exp(+i pi H / qpe_scale)

            is_trace = pt == "closed_loop_trace"
            is_same_single = (not is_trace) and (endpoints["idx_tp"] is None) and (endpoints["idx_s"] == endpoints["idx_t"])
            has_probe = not is_trace and not is_same_single
            off_p = 1 if has_probe else 0
            bath_cnt = n_sys if is_trace else 0
            tot_q = off_p + r_bits + n_sys + bath_cnt
            qc = QuantumCircuit(tot_q, name=config.name)

            phase_w = list(range(off_p, off_p + r_bits))
            sys_w = list(range(off_p + r_bits, off_p + r_bits + n_sys))

            if is_trace:
                bath_w = list(range(off_p + r_bits + n_sys, tot_q))
                _append_character_purified_dqc1_bath_qiskit(
                    qc,
                    sys_w,
                    bath_w,
                    int(resolved["string_length_l"]),
                    int(resolved["alphabet_size"]),
                    int(resolved["qubits_per_symbol"]),
                )
            elif has_probe:
                append_zero_toffoli_three_string_prep_qiskit(
                    qc, 0, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                )
            else:
                for q in range(n_sys):
                    if (endpoints["idx_s"] >> (n_sys - 1 - q)) & 1:
                        qc.x(sys_w[q])

            for pw in phase_w:
                qc.h(pw)

            use_exact_qpe = n_sys <= 5
            for bit_b in range(r_bits):
                ctrl_pw = phase_w[r_bits - 1 - bit_b]
                t_pow = (1 << bit_b) * t0
                sub_ev = tqg.build_hamiltonian_subroutine(
                    pham_srs,
                    time=t_pow,
                    method="exact_matrix" if use_exact_qpe else "commuting_trotter",
                    suzuki_order=hp.suzuki_order,
                    error_budget=min(1e-5, 0.1 * hp.error_budget),
                )
                u_elem = ir_to_qiskit(sub_ev.ir)
                qc.append(u_elem.to_gate().control(1), [ctrl_pw] + sys_w)

            qc.append(QFTGate(r_bits).inverse(), list(reversed(phase_w)))
            if has_probe:
                if params.quadrature == "imag":
                    qc.sdg(0)
                qc.h(0)

            ep_s = 1.0 if is_trace else float(endpoints["endpoint_scale"])
            rescaling_factor = float(ep_s)
            output_encoding = "janzing_wocjan_qpe_spectrum"
            diagnostics.update(
                {
                    "qpe_ancillas": r_bits,
                    "qpe_scale_bound": float(qpe_scale),
                    "qpe_has_probe": bool(has_probe),
                    "qpe_endpoint_scale": float(ep_s),
                }
            )
            ro_cnt = off_p + r_bits
            data_qs = tuple(range(ro_cnt))
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(ro_cnt, tot_q)))

        # ------------------------------------------------------------------
        # Strategy 3 & 9: `cfree_pauli_rewriting_lcu` & `dqc1_closed_derivation_trace`
        # ------------------------------------------------------------------
        elif method in ("cfree_pauli_rewriting_lcu", "dqc1_closed_derivation_trace"):
            if pt == "random_walk_mixing_diff":
                p_ham_rw, _, _ = _build_markov_and_laplacian_pauli_hamiltonians(resolved)
                base_poly: dict[tuple[tuple[int, str], ...], complex] = {
                    t.paulis: complex(t.coeff) for t in p_ham_rw.terms
                }
            else:
                base_poly = {kp: complex(cv) for kp, cv in gen_terms}

            acc_poly: dict[tuple[tuple[int, str], ...], complex] = {(): 1.0 + 0.0j}
            for _ in range(steps):
                acc_poly = _pauli_poly_multiply(acc_poly, base_poly)
            is_trace = (method == "dqc1_closed_derivation_trace") or (pt == "closed_loop_trace")
            if is_trace:
                # Since rho_{Sigma^L} is diagonal in the computational basis, Tr(rho_{Sigma^L} P) == 0
                # identically whenever P contains X or Y; keeping {I, Z}^{\otimes n} is 100% exact!
                pow_terms = [
                    (kp, cv)
                    for kp, cv in acc_poly.items()
                    if abs(cv) > 1e-14 and all(sym == "Z" for _, sym in kp)
                ]
            else:
                pow_terms = [(kp, cv) for kp, cv in acc_poly.items() if abs(cv) > 1e-14]
            if not pow_terms:
                pow_terms = [((), 0.0 + 0.0j)]

            subnorm_lcu = float(sum(abs(cv) for _, cv in pow_terms))

            if subnorm_lcu < 1e-15:
                tot_q = 1 + n_sys
                qc = QuantumCircuit(tot_q, name=config.name)
                qc.h(0)  # <Z_0> == 0.0!
                rescaling_factor = 0.0
                output_encoding = "hadamard_overlap"
                diagnostics["character_purified_dqc1_bath"] = bool(is_trace)
                data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
                ancilla_contract = AncillaContract(
                    discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
                )
            else:
                num_l = len(pow_terms)
                m_lcu = int(math.ceil(math.log2(max(2, num_l)))) if num_l > 1 else 0
                bath_cnt = (n_sys if n_sys <= 4 else 0) if is_trace else 0
                tot_q = 1 + n_sys + m_lcu + bath_cnt
                qc = QuantumCircuit(tot_q, name=config.name)
                probe_w = 0
                sys_w = list(range(1, 1 + n_sys))
                lcu_w = list(range(1 + n_sys, 1 + n_sys + m_lcu))
                bath_w = list(range(1 + n_sys + m_lcu, tot_q))

                if is_trace:
                    qc.h(probe_w)
                    if bath_cnt > 0:
                        _append_character_purified_dqc1_bath_qiskit(
                            qc,
                            sys_w,
                            bath_w,
                            int(resolved["string_length_l"]),
                            int(resolved["alphabet_size"]),
                            int(resolved["qubits_per_symbol"]),
                        )
                    else:
                        # Diagonal pure-Z operator D_Z has identical expectation on product |psi_Sigma>^{\otimes L}!
                        L_tr = int(resolved["string_length_l"])
                        sig_tr = int(resolved["alphabet_size"])
                        q_sym_tr = int(resolved["qubits_per_symbol"])
                        if sig_tr == (1 << q_sym_tr):
                            for sw in sys_w:
                                qc.h(sw)
                        else:
                            amps_c = np.zeros(1 << q_sym_tr, dtype=float)
                            amps_c[:sig_tr] = 1.0 / math.sqrt(sig_tr)
                            prep_c = build_mottonen_prep_circuit(amps_c, name=f"CharUnif_{sig_tr}")
                            for pos_i in range(L_tr):
                                slot_w = list(sys_w[pos_i * q_sym_tr : (pos_i + 1) * q_sym_tr])
                                qc.compose(prep_c, qubits=list(reversed(slot_w)), inplace=True)
                else:
                    append_zero_toffoli_three_string_prep_qiskit(
                        qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                    )

                if num_l == 1:
                    paulis_0, c0 = pow_terms[0]
                    ph0 = math.atan2(c0.imag, c0.real)
                    if abs(ph0) > 1e-14:
                        qc.p(ph0, probe_w)
                    _emit_mc_pauli_string_qiskit(qc, [probe_w], sys_w, paulis_0)
                else:
                    dim_lcu = 1 << m_lcu
                    mags = np.zeros(dim_lcu, dtype=float)
                    phs = np.ones(dim_lcu, dtype=complex)
                    for idx_t_i, (_, cv) in enumerate(pow_terms):
                        mags[idx_t_i] = abs(cv)
                        phs[idx_t_i] = cv / abs(cv)
                    amps = np.sqrt(mags / subnorm_lcu)
                    prep_qc = ir_to_qiskit(qiskit_to_ir(build_mottonen_prep_circuit(amps, name="PREP_SRS")))

                    # Control-free PREP & PREP^\dagger!
                    qc.compose(prep_qc, qubits=lcu_w, inplace=True)
                    if np.any(np.abs(phs - 1.0) > 1e-14):
                        qc.append(DiagonalGate([1.0 + 0.0j] * dim_lcu + phs.tolist()), lcu_w + [probe_w])
                    for idx_t_i, (paulis_i, _) in enumerate(pow_terms):
                        if not paulis_i:
                            continue
                        zero_l = [lcu_w[b] for b in range(m_lcu) if ((idx_t_i >> b) & 1) == 0]
                        if zero_l:
                            qc.x(zero_l)
                        _emit_mc_pauli_string_qiskit(qc, [probe_w] + lcu_w, sys_w, paulis_i)
                        if zero_l:
                            qc.x(zero_l)
                    qc.compose(prep_qc.inverse(), qubits=lcu_w, inplace=True)

                if params.quadrature == "imag":
                    qc.sdg(probe_w)
                qc.h(probe_w)

                ep_scale = 1.0 if is_trace else float(endpoints["endpoint_scale"])
                rescaling_factor = float(subnorm_lcu * ep_scale)
                output_encoding = "hadamard_overlap"
                diagnostics.update(
                    {
                        "pauli_power_terms": num_l,
                        "pauli_l1_subnorm": subnorm_lcu,
                        "control_free_prep": True,
                        "character_purified_dqc1_bath": bool(is_trace),
                    }
                )
                data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
                ancilla_contract = AncillaContract(
                    discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
                )

        # ------------------------------------------------------------------
        # Strategy 5: `sequential_rule_block_encoding` (m-Step Rule LCU)
        # ------------------------------------------------------------------
        elif method == "sequential_rule_block_encoding":
            step_terms = [(kp, complex(cv)) for kp, cv in gen_terms if abs(cv) > 1e-14]
            if not step_terms:
                step_terms = [((), 0.0 + 0.0j)]

            if n_sys <= 4 and len(step_terms) > 4 and steps > 0:
                # Exact SVD step block-encoding M_1/alpha_1 = U diag(sig) V^\dagger using ONLY 4-qubit
                # UnitaryGates (U, V^\dagger) + UCRYGate (zero >=6-qubit QSD blowup, 1 ancilla per step!)
                from qiskit.circuit.library import UCRYGate

                dim_s = 1 << n_sys
                m1_big = np.zeros((dim_s, dim_s), dtype=complex)
                p_single = {
                    "I": np.eye(2, dtype=complex),
                    "X": np.array([[0, 1], [1, 0]], dtype=complex),
                    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
                    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
                }
                for paulis_i, cv in step_terms:
                    p_dict = dict(paulis_i)
                    op_i = np.array([[1.0 + 0.0j]])
                    for q_idx in range(n_sys):
                        op_i = np.kron(op_i, p_single[p_dict.get(q_idx, "I")])
                    m1_big += cv * op_i

                u_svd, s_vals, vh_svd = np.linalg.svd(m1_big)
                alpha_1 = max(1e-12, 1.02 * float(s_vals[0]))
                sig = np.clip(s_vals / alpha_1, 0.0, 1.0)
                angles_s1 = [0.0] * dim_s + [2.0 * math.acos(float(sv)) for sv in sig]

                m_l1 = 1
                tot_q = 1 + n_sys + steps
                qc = QuantumCircuit(tot_q, name=config.name)
                probe_w = 0
                sys_w = list(range(1, 1 + n_sys))
                append_zero_toffoli_three_string_prep_qiskit(
                    qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                )
                c_vh = UnitaryGate(vh_svd, label="Vh_1Step").control(1)
                c_u = UnitaryGate(u_svd, label="U_1Step").control(1)
                for st_idx in range(steps):
                    anc_st = 1 + n_sys + st_idx
                    qc.append(c_vh, [probe_w] + list(reversed(sys_w)))
                    qc.append(UCRYGate(angles_s1), [anc_st] + list(reversed([probe_w] + sys_w)))
                    qc.append(c_u, [probe_w] + list(reversed(sys_w)))
            else:
                alpha_1 = float(sum(abs(cv) for _, cv in step_terms))
                num_l1 = len(step_terms)
                m_l1 = int(math.ceil(math.log2(max(2, num_l1)))) if (num_l1 > 1 and steps > 0) else 0

                tot_q = 1 + n_sys + steps * m_l1
                qc = QuantumCircuit(tot_q, name=config.name)
                probe_w = 0
                sys_w = list(range(1, 1 + n_sys))
                append_zero_toffoli_three_string_prep_qiskit(
                    qc, probe_w, sys_w, endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                )

                if steps > 0 and alpha_1 > 1e-15:
                    if num_l1 == 1:
                        paulis_0, c0 = step_terms[0]
                        ph0 = math.atan2(c0.imag, c0.real)
                        for _ in range(steps):
                            if abs(ph0) > 1e-14:
                                qc.p(ph0, probe_w)
                            _emit_mc_pauli_string_qiskit(qc, [probe_w], sys_w, paulis_0)
                    else:
                        dim_l1 = 1 << m_l1
                        mags_1 = np.zeros(dim_l1, dtype=float)
                        phs_1 = np.ones(dim_l1, dtype=complex)
                        for idx_i, (_, cv) in enumerate(step_terms):
                            mags_1[idx_i] = abs(cv)
                            phs_1[idx_i] = cv / abs(cv)
                        prep_1 = ir_to_qiskit(
                            qiskit_to_ir(build_mottonen_prep_circuit(np.sqrt(mags_1 / alpha_1), name="PREP_1Step"))
                        )
                        prep_1_inv = prep_1.inverse()
                        has_phs = bool(np.any(np.abs(phs_1 - 1.0) > 1e-14))

                        for st_idx in range(steps):
                            step_w = list(range(1 + n_sys + st_idx * m_l1, 1 + n_sys + (st_idx + 1) * m_l1))
                            qc.compose(prep_1, qubits=step_w, inplace=True)
                            if has_phs:
                                qc.append(DiagonalGate([1.0 + 0.0j] * dim_l1 + phs_1.tolist()), step_w + [probe_w])
                            for idx_i, (paulis_i, _) in enumerate(step_terms):
                                if not paulis_i:
                                    continue
                                zero_l = [step_w[b] for b in range(m_l1) if ((idx_i >> b) & 1) == 0]
                                if zero_l:
                                    qc.x(zero_l)
                                _emit_mc_pauli_string_qiskit(qc, [probe_w] + step_w, sys_w, paulis_i)
                                if zero_l:
                                    qc.x(zero_l)
                            qc.compose(prep_1_inv, qubits=step_w, inplace=True)

            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = float((alpha_1**steps) * endpoints["endpoint_scale"])
            output_encoding = "hadamard_overlap"
            diagnostics.update(
                {
                    "single_step_l1_norm": alpha_1,
                    "ancillas_per_step": m_l1,
                    "zero_toffoli_endpoint_prep": True,
                }
            )
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )

        # ------------------------------------------------------------------
        # Strategy 7: `jordan_wielandt_semi_thue` (Ballistic Feynman-Clock Hermitian Dilation)
        # ------------------------------------------------------------------
        elif method == "jordan_wielandt_semi_thue":
            if steps == 0:
                tot_q = 1 + n_sys
                qc = QuantumCircuit(tot_q, name=config.name)
                append_zero_toffoli_three_string_prep_qiskit(
                    qc, 0, list(range(1, 1 + n_sys)), endpoints["idx_s"], endpoints["idx_t"], endpoints["idx_tp"]
                )
                if params.quadrature == "imag":
                    qc.sdg(0)
                qc.h(0)
                rescaling_factor = float(endpoints["endpoint_scale"])
            else:
                clk_ham, q_clk = _build_feynman_clock_semi_thue_hamiltonian(gen_terms, n_sys, steps)
                eff_deg = hp.chebyshev_degree if hp.chebyshev_degree is not None else steps
                n_clk_tot = q_clk + n_sys
                diagnostics["feynman_clock_qubits"] = q_clk

                idx_s_clk = endpoints["idx_s"]
                idx_t_clk = (steps << n_sys) | endpoints["idx_t"]
                idx_tp_clk = ((steps << n_sys) | endpoints["idx_tp"]) if endpoints["idx_tp"] is not None else None

                if n_sys <= 4:
                    # Ballistic Feynman-clock shift |tau_clk> -> |tau_clk + 1> paired with 4-qubit SVD
                    # block-encoding T_R / alpha_1 = U diag(sig) V^\dagger (0.03s, zero >4Q UnitaryGates!)
                    from qiskit.circuit.library import UCRYGate

                    dim_s = 1 << n_sys
                    t_big = np.zeros((dim_s, dim_s), dtype=complex)
                    p_single = {
                        "I": np.eye(2, dtype=complex),
                        "X": np.array([[0, 1], [1, 0]], dtype=complex),
                        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
                        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
                    }
                    for paulis_i, cv in gen_terms:
                        p_dict = dict(paulis_i)
                        op_i = np.array([[1.0 + 0.0j]])
                        for q_idx in range(n_sys):
                            op_i = np.kron(op_i, p_single[p_dict.get(q_idx, "I")])
                        t_big += cv * op_i

                    u_svd, s_vals, vh_svd = np.linalg.svd(t_big)
                    alpha_1 = max(1e-12, 1.02 * float(s_vals[0]))
                    sig = np.clip(s_vals / alpha_1, 0.0, 1.0)
                    angles_s1 = [0.0] * dim_s + [2.0 * math.acos(float(sv)) for sv in sig]

                    dim_clk = 1 << q_clk
                    shift_clk = np.zeros((dim_clk, dim_clk), dtype=complex)
                    for tau_i in range(dim_clk):
                        shift_clk[(tau_i + 1) % dim_clk, tau_i] = 1.0
                    c_shift = UnitaryGate(shift_clk, label="ClockTick").control(1)
                    c_vh = UnitaryGate(vh_svd, label="Vh_SemiThue").control(1)
                    c_u = UnitaryGate(u_svd, label="U_SemiThue").control(1)

                    tot_q = 1 + n_clk_tot + steps
                    qc = QuantumCircuit(tot_q, name=config.name)
                    probe_w = 0
                    clk_w = list(range(1, 1 + q_clk))
                    sys_w = list(range(1 + q_clk, 1 + n_clk_tot))
                    clk_sys_w = clk_w + sys_w
                    append_zero_toffoli_three_string_prep_qiskit(
                        qc, probe_w, clk_sys_w, idx_s_clk, idx_t_clk, idx_tp_clk
                    )
                    for st_idx in range(steps):
                        anc_st = 1 + n_clk_tot + st_idx
                        qc.append(c_shift, [probe_w] + list(reversed(clk_w)))
                        qc.append(c_vh, [probe_w] + list(reversed(sys_w)))
                        qc.append(UCRYGate(angles_s1), [anc_st] + list(reversed([probe_w] + sys_w)))
                        qc.append(c_u, [probe_w] + list(reversed(sys_w)))
                    if params.quadrature == "imag":
                        qc.sdg(probe_w)
                    qc.h(probe_w)
                    rescaling_factor = float((alpha_1**steps) * endpoints["endpoint_scale"])
                    diagnostics.update(
                        {
                            "chebyshev_degree": int(eff_deg),
                            "single_step_svd_norm": float(alpha_1),
                        }
                    )
                else:
                    op_qc, subnorm_op, meta_clk = _build_gqsp_rewriting_operator_qiskit(
                        clk_ham, steps, eff_deg, hp
                    )
                    diagnostics.update(meta_clk)
                    n_op = op_qc.num_qubits
                    tot_q = 1 + n_op
                    qc = QuantumCircuit(tot_q, name=config.name)
                    probe_w = 0
                    clk_sys_w = list(range(1, 1 + n_clk_tot))
                    op_w = list(range(1, 1 + n_op))
                    append_zero_toffoli_three_string_prep_qiskit(
                        qc, probe_w, clk_sys_w, idx_s_clk, idx_t_clk, idx_tp_clk
                    )
                    if len(op_qc.data) > 0:
                        qc.append(op_qc.to_gate().control(1), [probe_w] + op_w)
                    if params.quadrature == "imag":
                        qc.sdg(probe_w)
                    qc.h(probe_w)
                    rescaling_factor = float(subnorm_op * endpoints["endpoint_scale"])

            output_encoding = "hadamard_overlap"
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )

        # ------------------------------------------------------------------
        # Strategy 10: `qae_rewriting_amplitude` (Coherent Grover-QAE [Zoo #18])
        # ------------------------------------------------------------------
        elif method == "qae_rewriting_amplitude":
            r_qae = int(hp.qae_ancillas if hp.qae_ancillas is not None else 5)
            inner_sub = compile_qiskit_string_rewriting(
                TQGConfig(
                    algorithm=ALGO_SLUG,
                    name=f"{config.name}_oracle",
                    parameters={
                        **config.parameters,
                        "register_mode": "probe_and_system",
                        "num_ctrl_qubits": 0,
                    },
                    hyperparameters={
                        **config.hyperparameters,
                        "method": "cfree_pauli_rewriting_lcu",
                        "compute_exact_reference": False,
                    },
                )
            )
            a_qc = ir_to_qiskit(inner_sub.ir)
            a_inv = a_qc.inverse()
            n_inner = a_qc.num_qubits
            inner_scale = float(inner_sub.diagnostics["rescaling_factor"])

            q_it = QuantumCircuit(n_inner, name="Q_StringRewriting")
            q_it.z(0)
            q_it.compose(a_inv, inplace=True)
            all_in = list(range(n_inner))
            q_it.x(all_in)
            if n_inner == 1:
                q_it.z(0)
            else:
                q_it.append(ZGate().control(n_inner - 1, annotated=False), all_in)
            q_it.x(all_in)
            q_it.compose(a_qc, inplace=True)

            tot_q = r_qae + n_inner
            qc = QuantumCircuit(tot_q, name=config.name)
            qae_w = list(range(r_qae))
            inner_w = list(range(r_qae, tot_q))

            qc.compose(a_qc, qubits=inner_w, inplace=True)
            for qw in qae_w:
                qc.h(qw)
            c1_q = q_it.to_gate(label="Q_SRS").control(1)
            for bit_b in range(r_qae):
                ctrl_qw = qae_w[r_qae - 1 - bit_b]
                for _ in range(1 << bit_b):
                    qc.append(c1_q, [ctrl_qw] + inner_w)
            qc.append(QFTGate(r_qae).inverse(), list(reversed(qae_w)))

            rescaling_factor = inner_scale
            output_encoding = "qae_phase_bits"
            diagnostics.update(
                {
                    "qae_ancillas": r_qae,
                    "qae_grover_queries": (1 << r_qae) - 1,
                    "inner_oracle_qubits": n_inner,
                }
            )
            data_qs = tuple(range(r_qae))
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(r_qae, tot_q)))

        else:
            raise ValueError(f"Unsupported String Rewriting synthesis method '{method}'.")

    if hp.compute_exact_reference and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_string_rewriting_reference(
                params,
                hp,
                resolved=resolved,
                steps=steps,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding

    from tqg.languages.base import LanguageRegistry

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
