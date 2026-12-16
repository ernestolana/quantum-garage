"""Native Qiskit synthesis engine for *Matrix Powers* (`matrix_powers`).

Implements 10 composable quantum linear-algebra, spectral, and walk synthesis strategies
grounded in the Quantum Algorithm Zoo entry *Matrix Powers* and its cited and modern literature:
1. ``chebyshev_qsvt_walk``: Quadratically Accelerated Single-Ancilla GQSP / QSVT Binomial-Chebyshev
   Polynomial $P_d(W) \\approx (A/\\alpha)^m$ of degree $d = \\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$
   on the Szegedy walk $W = (R_0 \\otimes I) U_A$ [Gilyén et al. [433]; Chakraborty, Gilyén & Jeffery 2019;
   Motlagh & Wiebe 2024].
2. ``janzing_wocjan_qpe``: Unwrapped Quantum Phase Estimation Moment Estimator on $U_0 = e^{i \\pi A / b_{\\text{eff}}}$
   reconstructing $(A^m)_{ii}$, $(A^m)_{ij}$, and the full moment table $\\{(A^p)_{ij}\\}_{p=0}^m$ via
   uncontrolled QPE [Janzing & Wocjan (2007), Zoo #60].
3. ``cfree_prep_pauli_lcu``: Control-Free ``PREP`` / ``PREP^\\dagger``-Conjugated Pauli-Algebra LCU
   Interferometer for Hermitian & non-Hermitian $(A^m)_{ij}$, running state-preparation trees uncontrolled
   [Berry et al., Zoo #244; Childs, Kothari & Somma, Zoo #263].
4. ``exact_chebyshev_walk_lcu``: Positive-Binomial Chebyshev Walk Linear Combination of Unitaries with
   unit Chebyshev $L_1$ subnormalization [Childs, Kothari & Somma (2017), Zoo #263].
5. ``block_encoding_power_interferometer``: Direct Sequential $m$-Fold Block-Encoding Power $(U_A)^m$
   for general Hermitian or non-Hermitian matrices [Low & Chuang, Zoo #382; QSVT, Zoo #433].
6. ``fourier_cauchy_lcu``: Real-Time Central-Difference / Cauchy Derivative LCU over pure Hamiltonian
   evolutions $\\sum_\\ell w_\\ell e^{-i A t_\\ell}$ (plus symbolic ``SymPy`` characteristic-function
   moment differentiation) [Childs, Kothari & Somma, Zoo #263; Ge, Tura & Cirac, Zoo #373].
7. ``dqc1_schatten_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) Normalized Trace $\\frac{1}{N}\\mathrm{Tr}(A^m)$
   & Schatten-$m$ Spectral Moment Estimator on a maximally mixed Bell bath [Cade & Montanaro 2018; Zoo #527].
8. ``jordan_wielandt_svd_power``: Jordan–Wielandt Chiral Hermitian Dilation $\\tilde{H}_A = \\begin{pmatrix} 0 & A \\\\ A^\\dagger & 0 \\end{pmatrix}$
   for non-Hermitian singular-value powers $((A^\\dagger A)^k)_{ij}$ & $(A(A^\\dagger A)^k)_{ij}$ [HHL, Zoo #104; QSVT, Zoo #433].
9. ``szegedy_random_walk_power``: Reversible Markov / Graph Walk Power $P^m$ & Janzing–Wocjan $\\mathsf{BQP}$-Complete
   Random-Walk Mixing Discrepancy $(P^m)_{i,j} - (P^m)_{i',j}$ [Janzing & Wocjan (2006), Zoo #58].
10. ``qae_matrix_power``: Coherent Brassard–Høyer–Mosca–Tapp Quantum Amplitude Estimation over the
    matrix-power overlap oracle with Heisenberg $\\mathcal{O}(1/\\epsilon)$ precision scaling [Zoo #18].
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate, ZGate

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
    _append_controlled_pauli_string,
    _build_hermitian_block_encoding_and_walk,
    _householder_prep_gate,
    _pauli_poly_multiply,
)
from tqg.algorithms.approximation_simulation.matrix_powers.common import (
    build_jordan_wielandt_hermitian_dilation,
    compute_central_difference_derivative_weights,
    compute_exact_matrix_powers_reference,
    resolve_problem_endpoints,
)
from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    MatrixPowersHyperparams,
    MatrixPowersParams,
    compute_chebyshev_monomial_coefficients,
    estimate_chebyshev_monomial_degree,
    estimate_matrix_powers_complexity_profile,
    resolve_matrix_powers_specification,
)
from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit, build_unary_iteration_select_circuit
from tqg.core.gqsp import compute_gqsp_su2_gates
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "matrix_powers"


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


def resolve_auto_matrix_powers_method(
    params: MatrixPowersParams,
    hp: MatrixPowersHyperparams,
    resolved: dict[str, Any],
) -> str:
    """Select the canonical synthesis strategy when ``method='auto'``."""
    if hp.method != "auto":
        return hp.method
    pt = str(params.problem_type or resolved.get("problem_type", "diagonal_element")).lower().strip()
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    if is_sym:
        return "fourier_cauchy_lcu"
    if pt == "normalized_trace":
        return "dqc1_schatten_trace"
    if pt == "singular_value_power":
        return "jordan_wielandt_svd_power"
    if pt == "markov_mixing_diff":
        return "szegedy_random_walk_power"
    if not resolved.get("is_hermitian", True):
        return "cfree_prep_pauli_lcu"
    return "chebyshev_qsvt_walk"


def _build_big_endian_prep_elementary_qiskit(
    vec_big: np.ndarray,
    num_qubits: int,
    name: str = "PrepState",
) -> QuantumCircuit:
    """Build an elementary 1Q/2Q gate Qiskit circuit preparing ``vec_big`` on ``0..n-1``
    (where wire ``0`` is MSB in big-endian TQG convention).
    """
    qc = QuantumCircuit(num_qubits, name=name)
    v = np.asarray(vec_big, dtype=complex)
    v = v / max(float(np.linalg.norm(v)), 1e-30)
    mags = np.abs(v)
    mot = build_mottonen_prep_circuit(mags, name=f"{name}_mag")
    rev_wires = list(reversed(range(num_qubits)))
    qc.compose(mot, qubits=rev_wires, inplace=True)
    if np.any(np.abs(np.imag(v)) > 1e-14) or np.any(np.real(v) < -1e-14):
        phases = [v[i] / mags[i] if mags[i] > 1e-15 else (1.0 + 0.0j) for i in range(len(v))]
        qc.append(DiagonalGate(phases), rev_wires)
    return ir_to_qiskit(qiskit_to_ir(qc))


def _append_probe_endpoint_superposition_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    endpoints: dict[str, Any],
) -> None:
    """Assuming ``probe_w`` is in $|+\\rangle = \\frac{1}{\\sqrt{2}}(|0\\rangle + |1\\rangle)$ and
    ``sys_wires`` are in $|0\\rangle^{\\otimes n}$, prepare
    $\\frac{1}{\\sqrt{2}}(|0\\rangle_{\\text{probe}} |u\\rangle + |1\\rangle_{\\text{probe}} |v\\rangle)$.
    """
    n_q = len(sys_wires)
    if endpoints["is_basis_pair"]:
        i_idx = int(endpoints["row_i"])
        j_idx = int(endpoints["col_j"])
        for q in range(n_q):
            bi = (i_idx >> (n_q - 1 - q)) & 1
            bj = (j_idx >> (n_q - 1 - q)) & 1
            if bi == 1 and bj == 1:
                qc.x(sys_wires[q])
            elif bi == 0 and bj == 1:
                qc.cx(probe_w, sys_wires[q])
            elif bi == 1 and bj == 0:
                qc.x(sys_wires[q])
                qc.cx(probe_w, sys_wires[q])
        return

    u_vec = endpoints["u_vec"]
    v_vec = endpoints["v_vec"]
    if endpoints["is_same_state"]:
        prep_u = _build_big_endian_prep_elementary_qiskit(u_vec, n_q, name="PrepU")
        qc.compose(prep_u, qubits=list(sys_wires), inplace=True)
        return

    prep_u = _build_big_endian_prep_elementary_qiskit(u_vec, n_q, name="PrepU")
    prep_v = _build_big_endian_prep_elementary_qiskit(v_vec, n_q, name="PrepV")
    qc.x(probe_w)
    qc.append(prep_u.to_gate().control(1), [probe_w] + list(sys_wires))
    qc.x(probe_w)
    qc.append(prep_v.to_gate().control(1), [probe_w] + list(sys_wires))


def _build_gqsp_monomial_operator_qiskit(
    pham: PauliHamiltonian,
    power: int,
    degree: int,
    hp: MatrixPowersHyperparams,
) -> tuple[QuantumCircuit, float, dict[str, Any]]:
    """Build Single-Ancilla GQSP operator $U_{\\text{GQSP}}$ on ``(sys_wires, block_wires, [work], gqsp_wire)``
    whose $|0\\dots 0\\rangle_{\\text{aux}}$ block equals $\\text{gqsp\\_scale} \\cdot P_d(A / \\alpha)$.
    Returns ``(elem_qc, effective_subnorm_alpha_pow_m_over_scale, meta_dict)``.
    """
    n_q = pham.num_qubits
    if power == 0:
        qc0 = QuantumCircuit(n_q, name="IdentityPower0")
        return qc0, 1.0, {"chebyshev_degree": 0, "gqsp_scale": 1.0, "alpha": 1.0, "tail_error_bound": 0.0}

    _, raw_walk_qc, alpha, m_block, work_wires = _build_hermitian_block_encoding_and_walk(
        pham,
        prep_strategy=hp.prep_strategy,
        select_strategy=hp.select_strategy,
    )
    walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
    d = max(1 if (power % 2 == 1) else 0, min(power, int(degree)))
    if d == 0:
        # Even power truncated at degree 0: P_0(x) = 2^{-m} C(m, m/2) * I
        laurent_0, _, tail_0 = compute_chebyshev_monomial_coefficients(power, max_degree=0)
        c0 = float(laurent_0[0])
        qc_d0 = QuantumCircuit(n_q, name="ChebDeg0")
        return qc_d0, (alpha**power) / max(c0, 1e-15), {
            "chebyshev_degree": 0,
            "gqsp_scale": c0,
            "alpha": alpha,
            "tail_error_bound": tail_0,
        }

    laurent_raw, _, tail_err = compute_chebyshev_monomial_coefficients(power, max_degree=d)
    grid = np.fft.fft(laurent_raw, n=4096)
    peak = max(1.0, float(np.max(np.abs(grid))))
    gqsp_scale = (1.0 - hp.gqsp_eta) / peak
    laurent_scaled = gqsp_scale * laurent_raw
    r_gates = compute_gqsp_su2_gates(laurent_scaled)

    n_walk = walk_qc.num_qubits
    gqsp_wire = n_walk
    tot_w = n_walk + 1
    qc = QuantumCircuit(tot_w, name="gqsp_matrix_power")
    walk_wires = list(range(n_walk))

    walk_gate = walk_qc.to_gate(label="W")
    walk_inv_gate = walk_qc.inverse().to_gate(label="W_dg")
    c1_walk = walk_gate.control(1)

    for _ in range(d):
        qc.append(walk_inv_gate, walk_wires)

    qc.append(UnitaryGate(r_gates[0], label="R_0"), [gqsp_wire])
    for idx, r_m in enumerate(r_gates[1:], start=1):
        qc.x(gqsp_wire)
        qc.append(c1_walk, [gqsp_wire] + walk_wires)
        qc.x(gqsp_wire)
        qc.append(UnitaryGate(r_m, label=f"R_{idx}"), [gqsp_wire])

    elem_qc = ir_to_qiskit(qiskit_to_ir(qc))
    eff_subnorm = (alpha**power) / gqsp_scale
    meta = {
        "chebyshev_degree": d,
        "gqsp_scale": float(gqsp_scale),
        "alpha": float(alpha),
        "block_ancilla_qubits": m_block,
        "unary_work_qubits": len(work_wires),
        "gqsp_ancilla_qubits": 1,
        "tail_error_bound": float(tail_err),
    }
    return elem_qc, float(eff_subnorm), meta


def _compute_pauli_expansion_of_power(
    resolved: dict[str, Any],
    power: int,
) -> list[tuple[tuple[tuple[int, str], ...], complex]]:
    """Compute the exact $n$-qubit Pauli polynomial expansion of $A^m$ for Hermitian or non-Hermitian $A$."""
    from tqg.algorithms.approximation_simulation.matrix_powers.spec import _fast_general_pauli_decomposition

    if power == 0:
        return [((), 1.0 + 0.0j)]
    if "dense_matrix" in resolved:
        mat_pow = np.linalg.matrix_power(np.asarray(resolved["dense_matrix"], dtype=complex), power)
        items = _fast_general_pauli_decomposition(mat_pow, tol=1e-14)
        return items if items else [((), 0.0 + 0.0j)]

    pham: PauliHamiltonian = resolved["pauli_hamiltonian"]
    base_map: dict[tuple[tuple[int, str], ...], complex] = {t.paulis: complex(t.coeff) for t in pham.terms}
    acc: dict[tuple[tuple[int, str], ...], complex] = {(): 1.0 + 0.0j}
    for _ in range(power):
        acc = _pauli_poly_multiply(acc, base_map)
    items = list(acc.items())
    return items if items else [((), 0.0 + 0.0j)]


def _append_symbolic_characteristic_evolution_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    pham: PauliHamiltonian,
    tau_expr: Any,
    suzuki_order: int,
    trotter_steps: int,
    sym_cache: dict[str, Parameter],
) -> None:
    """Append probe-controlled $e^{-i A \\tau}$ decomposed into pure 1Q/2Q Clifford + ``rz``/``p``
    gates with exact 2-eigenvalue Parameter-Shift compatibility.
    """
    steps = max(1, int(trotter_steps))
    dt = tau_expr / float(steps)

    def _emit_term(paulis: tuple[tuple[int, str], ...], coeff: float, weight: float) -> None:
        ang_half = _sympy_to_qiskit_param(coeff * weight * dt, sym_cache)
        if not paulis:
            # Identity term exp(-i c dt I) on probe == 1 -> PhaseGate(-c * dt) on probe_w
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
        # Controlled exp(-i * (coeff*weight*dt) * Z) when probe_w == 1 (I when probe_w == 0)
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
    flat_terms = [t for grp in cliques for t in grp.terms]
    for _ in range(steps):
        if suzuki_order >= 2 and len(flat_terms) > 1:
            for t in flat_terms:
                _emit_term(t.paulis, float(t.coeff.real), 0.5)
            for t in reversed(flat_terms):
                _emit_term(t.paulis, float(t.coeff.real), 0.5)
        else:
            for t in flat_terms:
                _emit_term(t.paulis, float(t.coeff.real), 1.0)


def compile_qiskit_matrix_powers(config: TQGConfig) -> CompiledSubroutine:
    """Compile a *Matrix Powers* subroutine natively in Qiskit across all 10 synthesis paradigms."""
    import tqg

    params = MatrixPowersParams.from_dict(config.parameters)
    hp = MatrixPowersHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_matrix_powers_specification(
        params.matrix,
        problem_type=params.problem_type,
        norm_bound=params.norm_bound,
    )
    method = resolve_auto_matrix_powers_method(params, hp, resolved)
    endpoints = resolve_problem_endpoints(params, resolved)
    pt = endpoints["problem_type"]
    n_q = int(resolved["num_qubits"])
    m = int(params.power)

    # Analytical resource_only fast path scaling to 50 - 10,000+ logical qubits (N = 2^10000)!
    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_matrix_powers_resources

        qre = estimate_matrix_powers_resources(
            params.matrix,
            power=m,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        tot_log = qre.total_logical_qubits
        n_d = n_q if pt == "state_action" else (int(hp.qpe_ancillas or 5) if method == "janzing_wocjan_qpe" else 1)
        ir_ro = QuantumIRCircuit(
            num_qubits=tot_log,
            instructions=[],
            data_qubits=tuple(range(min(n_d, tot_log))),
            ancilla_contract=AncillaContract(
                ancilla_qubits=tuple(range(min(n_d, tot_log), tot_log)) if pt == "state_action" else (),
                post_select_state=("0" * max(0, tot_log - n_d)) if pt == "state_action" else None,
                discard_qubits=() if pt == "state_action" else tuple(range(min(n_d, tot_log), tot_log)),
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
                "power": m,
                "compilation_mode": "resource_only",
                "fault_tolerant_qre": qre.to_dict(),
            },
        )

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_tau: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("tau", real=True) if hp.symbolic_parameters else None)
    )

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "matrix_label": resolved["label"],
        "matrix_family": resolved["matrix_family"],
        "problem_type": pt,
        "power": m,
        "num_system_qubits": n_q,
        "original_dimension": int(resolved.get("original_dimension", 1 << n_q)),
        "is_hermitian": bool(resolved["is_hermitian"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_matrix_powers_complexity_profile(resolved, m, hp.error_budget),
    }
    extra_phase = 1.0 + 0.0j

    # ------------------------------------------------------------------
    # Symbolic Characteristic-Function Moment-Generating Mode
    # ------------------------------------------------------------------
    if is_symbolic:
        if "pauli_hamiltonian" not in resolved:
            raise ValueError("Symbolic evaluation_angle requires a Hermitian matrix / PauliHamiltonian.")
        pham_s: PauliHamiltonian = resolved["pauli_hamiltonian"]
        tot_q = 1 + n_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_wires = list(range(1, 1 + n_q))
        qc.h(probe_w)
        _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)
        sym_cache: dict[str, Parameter] = {}
        _append_symbolic_characteristic_evolution_qiskit(
            qc,
            probe_w,
            sys_wires,
            pham_s,
            sym_tau,
            hp.suzuki_order,
            hp.trotter_steps or 2,
            sym_cache,
        )
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        rescaling_factor = float(endpoints["endpoint_scale"])
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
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
    # Strategy 1 & 9: `chebyshev_qsvt_walk` / `szegedy_random_walk_power`
    # ------------------------------------------------------------------
    if method in ("chebyshev_qsvt_walk", "szegedy_random_walk_power"):
        if not resolved.get("is_hermitian", True):
            raise ValueError(
                f"Method '{method}' requires a symmetric/Hermitian matrix; use 'cfree_prep_pauli_lcu' or 'jordan_wielandt_svd_power' for non-Hermitian matrices."
            )
        pham = resolved["pauli_hamiltonian"]
        eff_deg = (
            hp.chebyshev_degree
            if hp.chebyshev_degree is not None
            else (m if m <= 6 else estimate_chebyshev_monomial_degree(m, 0.5 * hp.error_budget))
        )
        op_qc, subnorm_op, meta_g = _build_gqsp_monomial_operator_qiskit(pham, m, eff_deg, hp)
        diagnostics.update(meta_g)

        if pt == "state_action":
            tot_q = op_qc.num_qubits
            qc = QuantumCircuit(tot_q, name=config.name)
            prep_v = _build_big_endian_prep_elementary_qiskit(endpoints["v_vec"], n_q, name="InitV")
            qc.compose(prep_v, qubits=list(range(n_q)), inplace=True)
            qc.compose(op_qc, qubits=list(range(tot_q)), inplace=True)
            anc_qs = tuple(range(n_q, tot_q))
            # Exact post-selection amplitude norm || (1/subnorm_op) * A^m |v> ||_2 for BHMT state-prep AA
            if "dense_matrix" in resolved:
                a_m_v = np.linalg.matrix_power(resolved["dense_matrix"], m) @ endpoints["v_vec"]
                amp_norm = float(np.linalg.norm(a_m_v)) / max(subnorm_op, 1e-15)
                eff_s_aa = 1.0 / max(min(1.0, amp_norm), 1e-12)
            else:
                eff_s_aa = max(1.0, float(subnorm_op))
            rescaling_factor = float(subnorm_op)
            output_encoding = "state_action_postselect"
            data_qs = tuple(range(n_q))
            ancilla_contract = AncillaContract(
                ancilla_qubits=anc_qs,
                post_select_state=("0" * len(anc_qs)) if anc_qs else None,
                subnormalization=eff_s_aa,
            )
        else:
            n_op = op_qc.num_qubits
            tot_q = 1 + n_op
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_wires = list(range(1, 1 + n_q))
            op_wires = list(range(1, 1 + n_op))
            qc.h(probe_w)
            if pt == "normalized_trace":
                # DQC1 Bell purification bath on tot_q .. tot_q + n_q - 1
                qc_tr = QuantumCircuit(tot_q + n_q, name=config.name)
                qc_tr.h(probe_w)
                bath_wires = list(range(tot_q, tot_q + n_q))
                for sw, bw in zip(sys_wires, bath_wires):
                    qc_tr.h(sw)
                    qc_tr.cx(sw, bw)
                if n_op > 0 and len(op_qc.data) > 0:
                    qc_tr.append(op_qc.to_gate().control(1), [probe_w] + op_wires)
                if params.quadrature == "imag":
                    qc_tr.sdg(probe_w)
                qc_tr.h(probe_w)
                qc = qc_tr
                tot_q = qc.num_qubits
                n_orig = int(resolved.get("original_dimension", 1 << n_q))
                pad_ratio = float(1 << n_q) / float(n_orig if n_orig > 0 else (1 << n_q))
                rescaling_factor = float(subnorm_op * (1.0 if m == 0 else pad_ratio))
            else:
                _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)
                if len(op_qc.data) > 0:
                    qc.append(op_qc.to_gate().control(1), [probe_w] + op_wires)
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
    # Strategy 2: `janzing_wocjan_qpe` (Janzing & Wocjan 2007 [Zoo #60])
    # ------------------------------------------------------------------
    elif method == "janzing_wocjan_qpe":
        if not resolved.get("is_hermitian", True):
            raise ValueError("Method 'janzing_wocjan_qpe' requires a symmetric/Hermitian matrix A.")
        pham = resolved["pauli_hamiltonian"]
        r_bits = int(
            hp.qpe_ancillas
            if hp.qpe_ancillas is not None
            else min(7, max(4, int(math.ceil(math.log2(max(16.0, 2.0 * math.pi * max(1, m) / max(hp.error_budget, 1e-3)))))))
        )
        # Guard factor 1.125 prevents +-b eigenvalues from wrapping across the +-1/2 phase branch cut!
        b_bound = float(resolved["spectral_norm_bound"])
        qpe_scale = 1.125 * max(b_bound, 1e-6)
        t0 = -math.pi / qpe_scale  # U_0 = exp(-i A t0) = exp(+2*pi*i * A / (2 * qpe_scale))

        has_probe = not endpoints["is_same_state"] and pt != "normalized_trace"
        is_trace = pt == "normalized_trace"
        offset_p = 1 if has_probe else 0
        bath_cnt = n_q if is_trace else 0
        tot_q = offset_p + r_bits + n_q + bath_cnt
        qc = QuantumCircuit(tot_q, name=config.name)

        phase_wires = list(range(offset_p, offset_p + r_bits))
        sys_wires = list(range(offset_p + r_bits, offset_p + r_bits + n_q))

        if is_trace:
            bath_wires = list(range(offset_p + r_bits + n_q, tot_q))
            for sw, bw in zip(sys_wires, bath_wires):
                qc.h(sw)
                qc.cx(sw, bw)
        elif has_probe:
            probe_w = 0
            qc.h(probe_w)
            _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)
        else:
            prep_u = _build_big_endian_prep_elementary_qiskit(endpoints["u_vec"], n_q, name="PrepJW")
            qc.compose(prep_u, qubits=sys_wires, inplace=True)

        # Uncontrolled QPE on (phase_wires, sys_wires)!
        for pw in phase_wires:
            qc.h(pw)

        use_exact_u = ("dense_matrix" in resolved and n_q <= 4 and hp.trotter_steps is None)
        for bit_b in range(r_bits):
            ctrl_pw = phase_wires[r_bits - 1 - bit_b]
            t_pow = (1 << bit_b) * t0
            sub_evol = tqg.build_hamiltonian_subroutine(
                pham,
                time=t_pow,
                method="exact_matrix" if use_exact_u else "commuting_trotter",
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=min(1e-5, 0.1 * hp.error_budget),
            )
            u_elem = ir_to_qiskit(sub_evol.ir)
            qc.append(u_elem.to_gate().control(1), [ctrl_pw] + sys_wires)

        qc.append(QFTGate(r_bits).inverse(), list(reversed(phase_wires)))

        if has_probe:
            if params.quadrature == "imag":
                qc.sdg(0)
            qc.h(0)

        n_orig = int(resolved.get("original_dimension", 1 << n_q))
        pad_ratio = float(1 << n_q) / float(n_orig if n_orig > 0 else (1 << n_q))
        ep_s = (1.0 if m == 0 else pad_ratio) if is_trace else float(endpoints["endpoint_scale"])
        rescaling_factor = float(ep_s)
        output_encoding = "janzing_wocjan_qpe_spectrum"
        diagnostics.update(
            {
                "qpe_ancillas": r_bits,
                "qpe_scale_bound": float(qpe_scale),
                "qpe_has_probe": bool(has_probe),
                "qpe_endpoint_scale": float(ep_s),
                "qpe_is_padded_zero_adjust": bool(is_trace and resolved.get("is_padded", False)),
            }
        )
        readout_cnt = offset_p + r_bits
        data_qs = tuple(range(readout_cnt))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(readout_cnt, tot_q)))

    # ------------------------------------------------------------------
    # Strategy 3 & 7: `cfree_prep_pauli_lcu` & `dqc1_schatten_trace`
    # ------------------------------------------------------------------
    elif method in ("cfree_prep_pauli_lcu", "dqc1_schatten_trace"):
        items = _compute_pauli_expansion_of_power(resolved, m)
        M_terms = len(items)
        m_anc = max(1, int(math.ceil(math.log2(max(2, M_terms)))))
        dim_anc = 1 << m_anc

        gammas = np.zeros(dim_anc, dtype=float)
        phases = np.ones(dim_anc, dtype=complex)
        for idx, (_, coeff) in enumerate(items):
            mag = abs(coeff)
            gammas[idx] = mag
            phases[idx] = (coeff / mag) if mag > 1e-15 else (1.0 + 0.0j)

        l1_norm = float(np.sum(gammas))
        if l1_norm < 1e-15:
            l1_norm = 1.0
            gammas[0] = 1.0
        amps = np.sqrt(gammas / l1_norm)

        if pt == "state_action":
            w_elbow = max(0, m_anc - 1) if hp.select_strategy == "unary_iteration" else 0
            tot_q = n_q + m_anc + w_elbow
            qc = QuantumCircuit(tot_q, name=config.name)
            sys_wires = list(range(n_q))
            anc_wires = list(range(n_q, n_q + m_anc))
            prep_v = _build_big_endian_prep_elementary_qiskit(endpoints["v_vec"], n_q, name="InitV")
            qc.compose(prep_v, qubits=sys_wires, inplace=True)
            if hp.prep_strategy == "mottonen":
                p_qc = build_mottonen_prep_circuit(amps, name="PREP_Mottonen")
                qc.compose(p_qc, qubits=anc_wires, inplace=True)
            else:
                p_gate = _householder_prep_gate(amps, label="PREP_LCU")
                qc.append(p_gate, anc_wires)
            qc.append(DiagonalGate(phases.tolist()), anc_wires)
            if hp.select_strategy == "unary_iteration":
                sel_qc, _ = build_unary_iteration_select_circuit(n_q, m_anc, [pt_i for pt_i, _ in items])
                qc.compose(sel_qc, qubits=list(range(tot_q)), inplace=True)
            else:
                for idx, (pt_i, _) in enumerate(items):
                    _append_controlled_pauli_string(qc, anc_wires, idx, pt_i, sys_wires)
            if hp.prep_strategy == "mottonen":
                qc.compose(p_qc.inverse(), qubits=anc_wires, inplace=True)
            else:
                qc.append(p_gate.inverse(), anc_wires)

            if "dense_matrix" in resolved:
                a_m_v = np.linalg.matrix_power(resolved["dense_matrix"], m) @ endpoints["v_vec"]
                amp_norm = float(np.linalg.norm(a_m_v)) / max(l1_norm, 1e-15)
                eff_s_aa = 1.0 / max(min(1.0, amp_norm), 1e-12)
            else:
                eff_s_aa = max(1.0, l1_norm)
            rescaling_factor = l1_norm
            output_encoding = "state_action_postselect"
            data_qs = tuple(range(n_q))
            ancilla_contract = AncillaContract(
                ancilla_qubits=tuple(range(n_q, tot_q)),
                post_select_state="0" * (tot_q - n_q),
                subnormalization=eff_s_aa,
            )
        else:
            is_trace = (pt == "normalized_trace") or (method == "dqc1_schatten_trace" and pt == "normalized_trace")
            bath_cnt = n_q if is_trace else 0
            tot_q = 1 + n_q + m_anc + bath_cnt
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_wires = list(range(1, 1 + n_q))
            anc_wires = list(range(1 + n_q, 1 + n_q + m_anc))

            qc.h(probe_w)
            if is_trace:
                bath_wires = list(range(1 + n_q + m_anc, tot_q))
                for sw, bw in zip(sys_wires, bath_wires):
                    qc.h(sw)
                    qc.cx(sw, bw)
            else:
                _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)

            # Control-free PREP & PREP^\dagger: cancel identically to I on probe == 0!
            p_qc = build_mottonen_prep_circuit(amps, name="PREP_CFree")
            qc.compose(p_qc, qubits=anc_wires, inplace=True)

            # Build probe-controlled PHASES * SELECT (identity when probe == 0)
            if np.any(np.abs(phases - 1.0) > 1e-14):
                full_diag = [1.0 + 0.0j] * dim_anc + phases.tolist()
                # probe_w is MSB above anc_wires: pass anc_wires + [probe_w] so probe_w == 1 selects second half!
                qc.append(DiagonalGate(full_diag), anc_wires + [probe_w])

            for idx, (pt_i, _) in enumerate(items):
                if not pt_i:
                    continue
                zero_anc = [anc_wires[b] for b in range(m_anc) if ((idx >> b) & 1) == 0]
                if zero_anc:
                    qc.x(zero_anc)
                ctrl_list = [probe_w] + anc_wires
                for q, sym in pt_i:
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
                if zero_anc:
                    qc.x(zero_anc)

            qc.compose(p_qc.inverse(), qubits=anc_wires, inplace=True)

            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            n_orig = int(resolved.get("original_dimension", 1 << n_q))
            pad_ratio = float(1 << n_q) / float(n_orig if n_orig > 0 else (1 << n_q))
            rescaling_factor = float(
                l1_norm * ((1.0 if m == 0 else pad_ratio) if is_trace else endpoints["endpoint_scale"])
            )
            output_encoding = "hadamard_overlap"
            diagnostics.update(
                {
                    "pauli_power_terms": M_terms,
                    "lcu_ancilla_qubits": m_anc,
                    "uncontrolled_prep_conjugation": True,
                }
            )
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )

    # ------------------------------------------------------------------
    # Strategy 4: `exact_chebyshev_walk_lcu` (Childs-Kothari-Somma [Zoo #263])
    # ------------------------------------------------------------------
    elif method == "exact_chebyshev_walk_lcu":
        if not resolved.get("is_hermitian", True):
            raise ValueError("Method 'exact_chebyshev_walk_lcu' requires a symmetric/Hermitian matrix A.")
        pham = resolved["pauli_hamiltonian"]
        eff_deg = (
            hp.chebyshev_degree
            if hp.chebyshev_degree is not None
            else (m if m <= 6 else estimate_chebyshev_monomial_degree(m, 0.5 * hp.error_budget))
        )
        _, one_sided, tail_err = compute_chebyshev_monomial_coefficients(m, max_degree=eff_deg)

        _, raw_walk_qc, alpha, m_block, _ = _build_hermitian_block_encoding_and_walk(
            pham,
            prep_strategy=hp.prep_strategy,
            select_strategy=hp.select_strategy,
        )
        n_walk = raw_walk_qc.num_qubits
        m_lcu = max(1, int(math.ceil(math.log2(max(2, eff_deg + 1)))))
        dim_lcu = 1 << m_lcu
        w_arr = np.zeros(dim_lcu, dtype=float)
        for k_pow in range(min(len(one_sided), dim_lcu)):
            w_arr[k_pow] = float(one_sided[k_pow])
        l1_cheb = float(np.sum(w_arr))
        if l1_cheb < 1e-15:
            l1_cheb = 1.0
            w_arr[0] = 1.0
        amps_c = np.sqrt(w_arr / l1_cheb)
        prep_c = build_mottonen_prep_circuit(amps_c, name="PREP_BinomCheb")

        # Binary-exponentiated W^{2^b} gated by 1 clean Toffoli elbow flag wire (probe_w & lcu_wires[b])!
        tot_q = 1 + n_walk + m_lcu + 1
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_wires = list(range(1, 1 + n_q))
        walk_wires = list(range(1, 1 + n_walk))
        lcu_wires = list(range(1 + n_walk, 1 + n_walk + m_lcu))
        flag_w = tot_q - 1

        qc.h(probe_w)
        _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)
        # Uncontrolled binomial PREP: cancels identically on probe == 0!
        qc.compose(prep_c, qubits=lcu_wires, inplace=True)

        walk_pow_qc = raw_walk_qc
        for b in range(m_lcu):
            if (1 << b) <= eff_deg:
                c1_wb = walk_pow_qc.to_gate(label=f"W^{1 << b}").control(1)
                qc.ccx(probe_w, lcu_wires[b], flag_w)
                qc.append(c1_wb, [flag_w] + walk_wires)
                qc.ccx(probe_w, lcu_wires[b], flag_w)
            if b + 1 < m_lcu and (1 << (b + 1)) <= eff_deg:
                doubled = QuantumCircuit(n_walk, name=f"W_{1 << (b + 1)}")
                doubled.compose(walk_pow_qc, inplace=True)
                doubled.compose(walk_pow_qc, inplace=True)
                walk_pow_qc = doubled

        qc.compose(prep_c.inverse(), qubits=lcu_wires, inplace=True)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float((alpha**m) * l1_cheb * endpoints["endpoint_scale"])
        output_encoding = "hadamard_overlap"
        diagnostics.update(
            {
                "chebyshev_degree": eff_deg,
                "chebyshev_l1_norm": l1_cheb,
                "tail_error_bound": float(tail_err),
                "block_ancilla_qubits": m_block,
                "lcu_ancilla_qubits": m_lcu,
            }
        )
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    # ------------------------------------------------------------------
    # Strategy 5: `block_encoding_power_interferometer` ((U_A)^m)
    # ------------------------------------------------------------------
    elif method == "block_encoding_power_interferometer":
        base_items = _compute_pauli_expansion_of_power(resolved, 1)
        L_terms = len(base_items)
        m_b = max(1, int(math.ceil(math.log2(max(2, L_terms)))))
        dim_b = 1 << m_b
        ws = np.zeros(dim_b, dtype=float)
        phs = np.ones(dim_b, dtype=complex)
        for idx_l, (_, c_l) in enumerate(base_items):
            ws[idx_l] = abs(c_l)
            phs[idx_l] = (c_l / abs(c_l)) if abs(c_l) > 1e-15 else (1.0 + 0.0j)
        alpha_1 = float(np.sum(ws))
        if alpha_1 < 1e-15:
            alpha_1 = 1.0
            ws[0] = 1.0
        amps_1 = np.sqrt(ws / alpha_1)

        u1_qc = QuantumCircuit(n_q + m_b, name="U_A")
        p1_qc = build_mottonen_prep_circuit(amps_1, name="PREP_A")
        b_local = list(range(n_q, n_q + m_b))
        u1_qc.compose(p1_qc, qubits=b_local, inplace=True)
        if np.any(np.abs(phs - 1.0) > 1e-14):
            u1_qc.append(DiagonalGate(phs.tolist()), b_local)
        for idx_l, (pt_l, _) in enumerate(base_items):
            _append_controlled_pauli_string(u1_qc, b_local, idx_l, pt_l, list(range(n_q)))
        u1_qc.compose(p1_qc.inverse(), qubits=b_local, inplace=True)
        u1_elem = ir_to_qiskit(qiskit_to_ir(u1_qc))

        if pt == "state_action":
            tot_q = n_q + m * m_b
            qc = QuantumCircuit(tot_q, name=config.name)
            prep_v = _build_big_endian_prep_elementary_qiskit(endpoints["v_vec"], n_q, name="InitV")
            qc.compose(prep_v, qubits=list(range(n_q)), inplace=True)
            for step_r in range(m):
                anc_r = list(range(n_q + step_r * m_b, n_q + (step_r + 1) * m_b))
                qc.compose(u1_elem, qubits=list(range(n_q)) + anc_r, inplace=True)
            rescaling_factor = float(alpha_1**m)
            output_encoding = "state_action_postselect"
            data_qs = tuple(range(n_q))
            ancilla_contract = AncillaContract(
                ancilla_qubits=tuple(range(n_q, tot_q)),
                post_select_state=("0" * (m * m_b)) if m > 0 else None,
                subnormalization=max(1.0, float(alpha_1**m)),
            )
        else:
            tot_q = 1 + n_q + m * m_b
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_wires = list(range(1, 1 + n_q))
            qc.h(probe_w)
            _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)
            c_u1 = u1_elem.to_gate().control(1)
            for step_r in range(m):
                anc_r = list(range(1 + n_q + step_r * m_b, 1 + n_q + (step_r + 1) * m_b))
                qc.append(c_u1, [probe_w] + sys_wires + anc_r)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = float((alpha_1**m) * endpoints["endpoint_scale"])
            output_encoding = "hadamard_overlap"
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )

    # ------------------------------------------------------------------
    # Strategy 6: `fourier_cauchy_lcu` (Real-Time Evolution Derivative LCU)
    # ------------------------------------------------------------------
    elif method == "fourier_cauchy_lcu":
        if not resolved.get("is_hermitian", True):
            raise ValueError("Method 'fourier_cauchy_lcu' requires a symmetric/Hermitian matrix A.")
        pham = resolved["pauli_hamiltonian"]
        b_norm = max(float(resolved["spectral_norm_bound"]), 1.0)
        step_dt = hp.fourier_step_size if hp.fourier_step_size is not None else min(0.05, 0.20 / b_norm)
        times, weights = compute_central_difference_derivative_weights(
            m, half_width=hp.fourier_stencil_half_width, step_dt=step_dt
        )
        M_pts = len(times)
        m_lcu = max(1, int(math.ceil(math.log2(max(2, M_pts)))))
        dim_lcu = 1 << m_lcu
        mags = np.zeros(dim_lcu, dtype=float)
        phs_f = np.ones(dim_lcu, dtype=complex)
        for idx_f, wf in enumerate(weights):
            mags[idx_f] = abs(wf)
            phs_f[idx_f] = wf / abs(wf) if abs(wf) > 1e-15 else (1.0 + 0.0j)
        subnorm_f = float(np.sum(mags))
        amps_f = np.sqrt(mags / max(subnorm_f, 1e-15))
        prep_f = build_mottonen_prep_circuit(amps_f, name="PREP_FourierStencil")

        tot_q = 1 + n_q + m_lcu
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_wires = list(range(1, 1 + n_q))
        lcu_wires = list(range(1 + n_q, tot_q))

        qc.h(probe_w)
        _append_probe_endpoint_superposition_qiskit(qc, probe_w, sys_wires, endpoints)
        qc.compose(prep_f, qubits=lcu_wires, inplace=True)

        if np.any(np.abs(phs_f - 1.0) > 1e-14):
            qc.append(DiagonalGate([1.0 + 0.0j] * dim_lcu + phs_f.tolist()), lcu_wires + [probe_w])

        use_exact_f = ("dense_matrix" in resolved and n_q <= 4 and hp.trotter_steps is None)
        for idx_f, t_val in enumerate(times):
            if abs(float(t_val)) < 1e-15:
                continue
            sub_e = tqg.build_hamiltonian_subroutine(
                pham,
                time=float(t_val),
                method="exact_matrix" if use_exact_f else "commuting_trotter",
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=min(1e-7, 0.01 * hp.error_budget),
            )
            u_e = ir_to_qiskit(sub_e.ir)
            zero_l = [lcu_wires[b] for b in range(m_lcu) if ((idx_f >> b) & 1) == 0]
            if zero_l:
                qc.x(zero_l)
            qc.append(u_e.to_gate().control(1 + m_lcu), [probe_w] + lcu_wires + sys_wires)
            if zero_l:
                qc.x(zero_l)

        qc.compose(prep_f.inverse(), qubits=lcu_wires, inplace=True)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(subnorm_f * endpoints["endpoint_scale"])
        output_encoding = "hadamard_overlap"
        diagnostics.update(
            {
                "fourier_stencil_points": M_pts,
                "fourier_step_dt": float(step_dt),
                "fourier_l1_subnorm": subnorm_f,
            }
        )
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    # ------------------------------------------------------------------
    # Strategy 8: `jordan_wielandt_svd_power` (Non-Hermitian Singular-Value Powers)
    # ------------------------------------------------------------------
    elif method == "jordan_wielandt_svd_power":
        if "dense_matrix" not in resolved:
            raise ValueError("Method 'jordan_wielandt_svd_power' requires an explicit matrix representation.")
        dil_ham, _ = build_jordan_wielandt_hermitian_dilation(resolved["dense_matrix"])
        n_dil = dil_ham.num_qubits  # n_q + 1
        eff_deg = hp.chebyshev_degree if hp.chebyshev_degree is not None else m
        op_qc, subnorm_op, meta_jw = _build_gqsp_monomial_operator_qiskit(dil_ham, m, eff_deg, hp)
        diagnostics.update(meta_jw)
        diagnostics["jordan_wielandt_qubits"] = n_dil

        # Map endpoints onto chiral block:
        # m = 2k -> <1, i | H_dil^{2k} | 1, j> = ((A^\dagger A)^k)_{i, j}
        # m = 2k+1 -> <0, i | H_dil^{2k+1} | 1, j> = (A (A^\dagger A)^k)_{i, j}
        dim_s = 1 << n_q
        i_dil = (dim_s + endpoints["row_i"]) if (m % 2 == 0) else endpoints["row_i"]
        j_dil = dim_s + endpoints["col_j"]
        ep_dil = {
            "is_basis_pair": True,
            "row_i": i_dil,
            "col_j": j_dil,
            "is_same_state": (i_dil == j_dil),
        }

        n_op = op_qc.num_qubits
        tot_q = 1 + n_op
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        dil_sys_wires = list(range(1, 1 + n_dil))
        op_wires = list(range(1, 1 + n_op))
        qc.h(probe_w)
        _append_probe_endpoint_superposition_qiskit(qc, probe_w, dil_sys_wires, ep_dil)
        if len(op_qc.data) > 0:
            qc.append(op_qc.to_gate().control(1), [probe_w] + op_wires)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(subnorm_op)
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )

    # ------------------------------------------------------------------
    # Strategy 10: `qae_matrix_power` (Coherent Amplitude Estimation [Zoo #18])
    # ------------------------------------------------------------------
    elif method == "qae_matrix_power":
        r_qae = int(hp.qae_ancillas if hp.qae_ancillas is not None else 5)
        # Build inner overlap oracle A_oracle via cfree_prep_pauli_lcu on probe wire 0
        inner_sub = compile_qiskit_matrix_powers(
            TQGConfig(
                algorithm=ALGO_SLUG,
                name=f"{config.name}_oracle",
                parameters={
                    **config.parameters,
                    "register_mode": "full_register",
                    "num_ctrl_qubits": 0,
                    "inverse": False,
                },
                hyperparameters={
                    **config.hyperparameters,
                    "method": "cfree_prep_pauli_lcu",
                    "compute_exact_reference": False,
                },
            )
        )
        a_qc = ir_to_qiskit(inner_sub.ir)
        a_inv = a_qc.inverse()
        n_inner = a_qc.num_qubits
        inner_scale = float(inner_sub.diagnostics["rescaling_factor"])

        # Grover-QAE iterate Q = (I - 2 |Psi><Psi|) Z_{probe_0} = A (X MCZ X) A^\dagger Z_{probe_0}
        # Zero global phase -> exact controlled-Q^{2^b} eigenphases +-2*theta_a where sin^2(theta_a) = p_0!
        q_it = QuantumCircuit(n_inner, name="Q_MatrixPower")
        q_it.z(0)
        q_it.compose(a_inv, inplace=True)
        all_inner = list(range(n_inner))
        q_it.x(all_inner)
        if n_inner == 1:
            q_it.z(0)
        else:
            q_it.append(ZGate().control(n_inner - 1, annotated=False), all_inner)
        q_it.x(all_inner)
        q_it.compose(a_qc, inplace=True)
        q_elem = ir_to_qiskit(qiskit_to_ir(q_it))
        c1_q = q_elem.to_gate(label="Q").control(1)

        tot_q = r_qae + n_inner
        qc = QuantumCircuit(tot_q, name=config.name)
        qae_wires = list(range(r_qae))
        inner_wires = list(range(r_qae, tot_q))

        qc.compose(a_qc, qubits=inner_wires, inplace=True)
        for qw in qae_wires:
            qc.h(qw)
        for bit_b in range(r_qae):
            ctrl_qw = qae_wires[r_qae - 1 - bit_b]
            reps = 1 << bit_b
            for _ in range(reps):
                qc.append(c1_q, [ctrl_qw] + inner_wires)
        qc.append(QFTGate(r_qae).inverse(), list(reversed(qae_wires)))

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
        raise ValueError(
            f"Unknown Matrix Powers synthesis method '{method}'. Supported methods: "
            "['chebyshev_qsvt_walk', 'janzing_wocjan_qpe', 'cfree_prep_pauli_lcu', "
            "'exact_chebyshev_walk_lcu', 'block_encoding_power_interferometer', 'fourier_cauchy_lcu', "
            "'dqc1_schatten_trace', 'jordan_wielandt_svd_power', 'szegedy_random_walk_power', 'qae_matrix_power']."
        )

    eff_params_ref = params
    if method == "jordan_wielandt_svd_power" and pt != "singular_value_power":
        eff_params_ref = MatrixPowersParams(
            matrix=params.matrix,
            power=params.power,
            problem_type="singular_value_power",
            row_index=params.row_index,
            col_index=params.col_index,
            norm_bound=params.norm_bound,
            quadrature=params.quadrature,
        )

    if hp.compute_exact_reference and params.num_ctrl_qubits == 0 and not params.inverse:
        diagnostics.update(
            compute_exact_matrix_powers_reference(
                eff_params_ref,
                hp,
                resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_phase=extra_phase,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "power": m,
            "output_encoding": output_encoding,
            "state_preparation": (pt == "state_action"),
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.inverse:
        sub = sub.inverse()
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
