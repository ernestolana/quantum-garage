"""Qiskit subroutine engine for Simulating Quantum Hamiltonian Dynamics.

Implements nine unified, composable synthesis strategies in Qiskit:
1. ``lie_trotter``: First-order Lie-Trotter product formula $S_1(t/r)^r$.
2. ``suzuki_trotter``: Arbitrary even-order ($2k$) recursive symmetric Suzuki-Trotter $S_{2k}(t/r)^r$.
3. ``commuting_trotter``: Graph-coloring Pauli clique partitioning + arbitrary-order Suzuki recursion.
4. ``qdrift``: Randomized stochastic drift compiler (Campbell 2019), single-circuit or multi-trajectory channel.
5. ``lcu_taylor``: Truncated Taylor series block-encoded via Linear Combination of Unitaries (Berry et al. 2015).
6. ``qubitization_qsp``: Hermitian LCU block-encoding $U_H$ + Szegedy walk $W = (\\Pi_0 \\otimes I) U_H$
   + Jacobi-Anger Bessel expansion (Low & Chuang 2017/2019; Classiq GQSP/Qubitization).
7. ``interaction_picture``: Rotating-frame splitting $H = H_0 + V$ (Low & Wiebe 2018).
8. ``time_dependent``: Ordered time-slicing (midpoint / Riemann / 2-point Gauss-Legendre) for $H(t)$.
9. ``exact_matrix``: Exact dense matrix exponential synthesis via ``UnitaryGate``.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.linalg
import scipy.special
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, PauliEvolutionGate, PauliGate, StatePreparation, UnitaryGate
from qiskit.synthesis import LieTrotter, SuzukiTrotter

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.spec import (
    HamiltonianSimulationHyperparams,
    HamiltonianSimulationParams,
    estimate_jacobi_anger_degree,
    estimate_qdrift_samples,
    estimate_taylor_order,
    estimate_trotter_steps,
)
from tqg.bridges.cross_language import _ir_param_to_qiskit, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract
from tqg.core.operators import (
    PauliHamiltonian,
    PauliTerm,
    TimeDependentHamiltonian,
    _PAULI_MULT,
    permute_endianness,
)
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _split_identity(ham: PauliHamiltonian) -> tuple[float, PauliHamiltonian]:
    """Separate scalar identity offset $c_0 I$ from traceless Pauli terms."""
    id_coeff = 0.0
    non_id: list[PauliTerm] = []
    for t in ham.terms:
        if len(t.paulis) == 0:
            id_coeff += float(t.coeff.real)
        else:
            non_id.append(t)
    return id_coeff, PauliHamiltonian(num_qubits=ham.num_qubits, terms=non_id, label=ham.label)


def _apply_commuting_suzuki_recursive(
    qc: QuantumCircuit,
    cliques: list[PauliHamiltonian],
    dt: Any,
    order: int,
    cx_structure: str,
) -> None:
    """Recursively append $p$-th order symmetric Suzuki product over mutually commuting cliques."""
    if not cliques or (isinstance(dt, (int, float)) and abs(dt) < 1e-16):
        return
    if order == 1:
        for grp in cliques:
            qc.append(
                PauliEvolutionGate(grp.to_qiskit(), time=dt, synthesis=LieTrotter(reps=1, cx_structure=cx_structure)),
                list(range(qc.num_qubits)),
            )
        return
    if order == 2:
        half = 0.5 * dt
        for grp in cliques:
            qc.append(
                PauliEvolutionGate(grp.to_qiskit(), time=half, synthesis=LieTrotter(reps=1, cx_structure=cx_structure)),
                list(range(qc.num_qubits)),
            )
        for grp in reversed(cliques):
            qc.append(
                PauliEvolutionGate(grp.to_qiskit(), time=half, synthesis=LieTrotter(reps=1, cx_structure=cx_structure)),
                list(range(qc.num_qubits)),
            )
        return

    # Recursive fractal weight u_p = 1 / (4 - 4^{1/(p - 1)}) for even p >= 4
    u_p = 1.0 / (4.0 - 4.0 ** (1.0 / (order - 1)))
    sub = order - 2
    _apply_commuting_suzuki_recursive(qc, cliques, u_p * dt, sub, cx_structure)
    _apply_commuting_suzuki_recursive(qc, cliques, u_p * dt, sub, cx_structure)
    _apply_commuting_suzuki_recursive(qc, cliques, (1.0 - 4.0 * u_p) * dt, sub, cx_structure)
    _apply_commuting_suzuki_recursive(qc, cliques, u_p * dt, sub, cx_structure)
    _apply_commuting_suzuki_recursive(qc, cliques, u_p * dt, sub, cx_structure)


def _pauli_poly_multiply(
    lhs: dict[tuple[tuple[int, str], ...], complex],
    rhs: dict[tuple[tuple[int, str], ...], complex],
) -> dict[tuple[tuple[int, str], ...], complex]:
    """Exact multiplication of two sparse Pauli polynomials in the $n$-qubit Pauli group."""
    out: dict[tuple[tuple[int, str], ...], complex] = {}
    for k1, c1 in lhs.items():
        d1 = dict(k1)
        for k2, c2 in rhs.items():
            d2 = dict(k2)
            phase = 1.0 + 0.0j
            merged: dict[int, str] = {}
            for q in sorted(set(d1.keys()) | set(d2.keys())):
                ph, sym = _PAULI_MULT[(d1.get(q, "I"), d2.get(q, "I"))]
                phase *= ph
                if sym != "I":
                    merged[q] = sym
            key = tuple(sorted(merged.items()))
            out[key] = out.get(key, 0.0j) + phase * c1 * c2
    return {k: v for k, v in out.items() if abs(v) > 1e-15}


def _householder_prep_gate(amps: np.ndarray, label: str = "PREP") -> UnitaryGate:
    """Construct an exact, self-adjoint unitary $P \\in O(2^m)$ ($P^\\dagger = P$, $P^2 = I$)
    mapping $|0\\dots 0\\rangle \\mapsto \\sum_j \\text{amps}_j |j\\rangle$.

    Unlike Qiskit's ``StatePreparation`` (which transpiles assuming $|0\\rangle$ input only and
    need not preserve orthogonal columns under basis transpilation), ``UnitaryGate(P)`` preserves
    all $2^m$ columns to machine precision across Qiskit transpilation and QuantumIR bridges.
    """
    a = np.asarray(amps, dtype=float)
    a = a / np.linalg.norm(a)
    dim = a.shape[0]
    e0 = np.zeros(dim, dtype=float)
    e0[0] = 1.0
    v = e0 - a
    norm_sq = float(np.dot(v, v))
    if norm_sq < 1e-24:
        mat = np.eye(dim, dtype=complex)
    else:
        mat = np.eye(dim, dtype=complex) - (2.0 / norm_sq) * np.outer(v, v)
    return UnitaryGate(mat, label=label)


def _append_controlled_pauli_string(
    qc: QuantumCircuit,
    anc_wires: list[int],
    ctrl_index: int,
    paulis_tuple: tuple[tuple[int, str], ...],
    data_wires: list[int],
) -> None:
    """Apply multi-controlled Pauli string $|\\text{ctrl\\_index}\\rangle\\langle\\text{ctrl\\_index}| \\otimes P$
    using exact ``mcx`` + Clifford basis conjugations ($H X H = Z$, $S X S^\\dagger = Y$).
    """
    if not paulis_tuple:
        return
    zero_ctrl_wires = [anc_wires[b] for b in range(len(anc_wires)) if ((ctrl_index >> b) & 1) == 0]
    if zero_ctrl_wires:
        qc.x(zero_ctrl_wires)

    for q, sym in paulis_tuple:
        target = data_wires[q]
        if sym == "X":
            qc.mcx(anc_wires, target)
        elif sym == "Z":
            qc.h(target)
            qc.mcx(anc_wires, target)
            qc.h(target)
        elif sym == "Y":
            qc.sdg(target)
            qc.mcx(anc_wires, target)
            qc.s(target)

    if zero_ctrl_wires:
        qc.x(zero_ctrl_wires)


def _build_lcu_taylor_circuit(
    ham: PauliHamiltonian,
    t_eff: float,
    order: int,
    *,
    prep_strategy: str = "householder",
    select_strategy: str = "multiplexed",
) -> tuple[QuantumCircuit, AncillaContract, dict[str, Any]]:
    """Construct exact PREP -> SELECT -> PREP^dagger block-encoding of $\\sum_{k=0}^K (-i H t)^k / k!$."""
    from tqg.core.block_encoding import build_mottonen_prep_circuit, build_unary_iteration_select_circuit

    n = ham.num_qubits
    h_map: dict[tuple[tuple[int, str], ...], complex] = {t.paulis: complex(t.coeff) for t in ham.terms}

    taylor_poly: dict[tuple[tuple[int, str], ...], complex] = {(): 1.0 + 0.0j}
    h_power: dict[tuple[tuple[int, str], ...], complex] = {(): 1.0 + 0.0j}
    for k in range(1, order + 1):
        h_power = _pauli_poly_multiply(h_power, h_map)
        factor = ((-1.0j * t_eff) ** k) / math.factorial(k)
        for p_key, c_val in h_power.items():
            taylor_poly[p_key] = taylor_poly.get(p_key, 0.0j) + factor * c_val

    items = [(k, v) for k, v in taylor_poly.items() if abs(v) > 1e-14]
    if not items:
        items = [((), 1.0 + 0.0j)]

    M = len(items)
    m_anc = max(1, math.ceil(math.log2(max(2, M))))
    dim_anc = 1 << m_anc

    gammas = np.zeros(dim_anc, dtype=float)
    phases = np.ones(dim_anc, dtype=complex)
    for idx, (_, coeff) in enumerate(items):
        gammas[idx] = abs(coeff)
        phases[idx] = coeff / abs(coeff)

    subnorm = float(np.sum(gammas))
    amps = np.sqrt(gammas / subnorm)

    w_elbow = max(0, m_anc - 1) if select_strategy == "unary_iteration" else 0
    qc = QuantumCircuit(n + m_anc + w_elbow, name="lcu_taylor")
    data_wires = list(range(n))
    anc_wires = list(range(n, n + m_anc))
    all_anc_wires = list(range(n, n + m_anc + w_elbow))

    if prep_strategy == "mottonen":
        prep_qc = build_mottonen_prep_circuit(amps, name="PREP_Mottonen")
        qc.compose(prep_qc, qubits=anc_wires, inplace=True)
    else:
        prep = _householder_prep_gate(amps, label="PREP_LCU")
        qc.append(prep, anc_wires)

    qc.append(DiagonalGate(phases.tolist()), anc_wires)

    if select_strategy == "unary_iteration":
        sel_qc, _ = build_unary_iteration_select_circuit(n, m_anc, [pt for pt, _ in items])
        qc.compose(sel_qc, qubits=list(range(n + m_anc + w_elbow)), inplace=True)
    else:
        for idx, (paulis_tuple, _) in enumerate(items):
            _append_controlled_pauli_string(qc, anc_wires, idx, paulis_tuple, data_wires)

    if prep_strategy == "mottonen":
        qc.compose(prep_qc.inverse(), qubits=anc_wires, inplace=True)
    else:
        qc.append(prep.inverse(), anc_wires)

    contract = AncillaContract(
        ancilla_qubits=tuple(all_anc_wires),
        post_select_state="0" * len(all_anc_wires),
        subnormalization=subnorm,
    )
    info = {
        "taylor_order": order,
        "lcu_terms": M,
        "ancilla_qubits": len(all_anc_wires),
        "prep_strategy": prep_strategy,
        "select_strategy": select_strategy,
        "subnormalization": subnorm,
    }
    return qc, contract, info


def _build_hermitian_block_encoding_and_walk(
    ham: PauliHamiltonian,
    *,
    prep_strategy: str = "householder",
    select_strategy: str = "multiplexed",
) -> tuple[QuantumCircuit, QuantumCircuit, float, int, tuple[int, ...]]:
    """Build Hermitian involution $U_H$ ($U_H^2 = I$, $(\\langle 0| \\otimes I) U_H (|0\\rangle \\otimes I) = H/\\alpha$)
    and Szegedy walk operator $W = (\\Pi_0 \\otimes I) U_H$.
    """
    from qiskit.circuit.library import ZGate
    from tqg.core.block_encoding import build_mottonen_prep_circuit, build_unary_iteration_select_circuit

    n = ham.num_qubits
    terms = ham.terms if ham.terms else [PauliTerm(num_qubits=n, paulis=(), coeff=0.0)]
    L = len(terms)
    m_block = max(1, math.ceil(math.log2(max(2, L))))
    dim_block = 1 << m_block

    weights = np.zeros(dim_block, dtype=float)
    signs = np.ones(dim_block, dtype=complex)
    for j, t in enumerate(terms):
        c = float(t.coeff.real)
        weights[j] = abs(c)
        signs[j] = -1.0 if c < 0.0 else 1.0

    alpha = float(np.sum(weights))
    if alpha < 1e-15:
        alpha = 1.0
        weights[0] = 1.0

    amps = np.sqrt(weights / alpha)
    w_elbow = max(0, m_block - 1) if select_strategy == "unary_iteration" else 0
    total_w = n + m_block + w_elbow
    data_wires = list(range(n))
    block_wires = list(range(n, n + m_block))
    work_wires = tuple(range(n + m_block, total_w))

    u_h = QuantumCircuit(total_w, name="U_H")
    if prep_strategy == "mottonen":
        prep_qc = build_mottonen_prep_circuit(amps, name="PREP_H_Mottonen")
        u_h.compose(prep_qc, qubits=block_wires, inplace=True)
    else:
        prep = _householder_prep_gate(amps, label="PREP_H")
        u_h.append(prep, block_wires)

    if np.any(signs.real < 0):
        u_h.append(DiagonalGate(signs.tolist()), block_wires)

    if select_strategy == "unary_iteration":
        sel_qc, _ = build_unary_iteration_select_circuit(n, m_block, [t.paulis for t in terms])
        u_h.compose(sel_qc, qubits=list(range(total_w)), inplace=True)
    else:
        for j, t in enumerate(terms):
            _append_controlled_pauli_string(u_h, block_wires, j, t.paulis, data_wires)

    if prep_strategy == "mottonen":
        u_h.compose(prep_qc.inverse(), qubits=block_wires, inplace=True)
    else:
        u_h.append(prep.inverse(), block_wires)

    walk = QuantumCircuit(total_w, name="SzegedyWalk")
    walk.compose(u_h, inplace=True)
    if m_block == 1:
        walk.z(block_wires[0])
    else:
        walk.x(block_wires)
        walk.append(ZGate().control(m_block - 1, annotated=False), block_wires)
        walk.x(block_wires)
        # Apply exact -I via gate instructions (ZXZX = -I) rather than .global_phase so controlled-W
        # preserves the -1 reflection sign through Qiskit's transpiler!
        walk.z(block_wires[0])
        walk.x(block_wires[0])
        walk.z(block_wires[0])
        walk.x(block_wires[0])

    return u_h, walk, alpha, m_block, work_wires


def _build_qubitization_qsp_circuit(
    ham: PauliHamiltonian,
    t_eff: float,
    degree: int,
    *,
    prep_strategy: str = "householder",
    select_strategy: str = "multiplexed",
) -> tuple[QuantumCircuit, AncillaContract, dict[str, Any]]:
    """Build Qubitization + Jacobi-Anger Bessel Chebyshev synthesis approximating $\\exp(-i H t_{\\text{eff}})$."""
    n = ham.num_qubits
    _, walk_qc, alpha, m_block, work_wires = _build_hermitian_block_encoding_and_walk(
        ham,
        prep_strategy=prep_strategy,
        select_strategy=select_strategy,
    )
    tau = alpha * t_eff
    n_walk = walk_qc.num_qubits

    m_ja = max(1, math.ceil(math.log2(max(2, degree + 1))))
    dim_ja = 1 << m_ja

    ja_coeffs = np.zeros(dim_ja, dtype=complex)
    ja_coeffs[0] = float(scipy.special.jv(0, tau))
    for k in range(1, min(degree + 1, dim_ja)):
        ja_coeffs[k] = 2.0 * ((-1.0j) ** k) * float(scipy.special.jv(k, tau))

    betas = np.abs(ja_coeffs)
    b_norm = float(np.sum(betas))
    if b_norm < 1e-15:
        b_norm = 1.0
        betas[0] = 1.0
    phases = np.where(betas > 1e-15, ja_coeffs / np.maximum(betas, 1e-30), 1.0 + 0.0j)
    amps_ja = np.sqrt(betas / b_norm)

    total_qubits = n_walk + m_ja
    qc = QuantumCircuit(total_qubits, name="qubitization_qsp")
    data_block_wires = list(range(n_walk))
    ja_wires = list(range(n_walk, total_qubits))

    prep_ja = _householder_prep_gate(amps_ja, label="PREP_JA")
    qc.append(prep_ja, ja_wires)
    qc.append(DiagonalGate(phases.tolist()), ja_wires)

    walk_power_qc = walk_qc
    for b in range(m_ja):
        c_walk = walk_power_qc.to_gate(label=f"W^{1 << b}").control(1)
        qc.append(c_walk, [ja_wires[b]] + data_block_wires)
        if b + 1 < m_ja:
            doubled = QuantumCircuit(n_walk, name=f"W_{1 << (b + 1)}")
            doubled.compose(walk_power_qc, inplace=True)
            doubled.compose(walk_power_qc, inplace=True)
            walk_power_qc = doubled

    qc.append(prep_ja.inverse(), ja_wires)

    anc_all = tuple(range(n, total_qubits))
    contract = AncillaContract(
        ancilla_qubits=anc_all,
        post_select_state="0" * len(anc_all),
        subnormalization=b_norm,
    )
    info = {
        "block_encoding_alpha": alpha,
        "jacobi_anger_degree": degree,
        "block_ancilla_qubits": m_block,
        "unary_work_qubits": len(work_wires),
        "qsp_ancilla_qubits": m_ja,
        "subnormalization": b_norm,
    }
    return qc, contract, info


def compile_qiskit_hamiltonian_simulation(config: TQGConfig) -> CompiledSubroutine:
    """Compile a highly tunable Qiskit Hamiltonian Simulation subroutine from ``config``."""
    params = HamiltonianSimulationParams.from_dict(config.parameters)
    hp = HamiltonianSimulationHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    # Logical Resource-Estimation-Only Mode (Item 10): scales to 100-10,000+ qubits without gate materialization
    if config.compilation.compilation_mode == "resource_only":
        from tqg.core.ir import QuantumIRCircuit
        from tqg.resource_estimation import estimate_fault_tolerant_resources

        ham_re = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
        report = estimate_fault_tolerant_resources(
            ham_re,
            float(params.evolution_time),
            method="gqsp" if hp.method == "auto" else hp.method,
            suzuki_order=hp.suzuki_order,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=report.total_logical_qubits,
            data_qubits=tuple(range(report.logical_data_qubits)),
            ancilla_contract=AncillaContract(
                ancilla_qubits=tuple(range(report.logical_data_qubits, report.total_logical_qubits))
            ),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": report.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug="simulating_quantum_hamiltonian_dynamics",
            source_language="qiskit",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": report.to_dict()},
        )

    is_time_dep = isinstance(params.hamiltonian, TimeDependentHamiltonian)
    method = hp.method
    if method == "auto":
        if is_time_dep:
            method = "time_dependent"
        else:
            probe_ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
            if hp.error_budget <= 1e-6 and hp.allow_ancillas and probe_ham.num_qubits <= 4:
                method = "qubitization_qsp"
            elif len(probe_ham.terms) > 30:
                method = "qdrift"
            else:
                method = "commuting_trotter"

    is_symbolic_time = isinstance(params.evolution_time, sp.Basic) and len(params.evolution_time.free_symbols) > 0
    t_sign = -1.0 if params.inverse else 1.0
    param_table: dict[str, Any] = {}
    if is_symbolic_time:
        t_eff_expr = t_sign * params.evolution_time
        t_eff: Any = _ir_param_to_qiskit(t_eff_expr, param_table)
        t_num_est = 1.0
    else:
        t_eff = t_sign * float(params.evolution_time)
        t_num_est = t_eff

    ancilla_contract = AncillaContract()
    ensemble_irs = None
    diagnostics: dict[str, Any] = {"selected_method": method}

    # --- Time-Dependent Hamiltonian Simulation ---
    if method == "time_dependent" or is_time_dep:
        td_ham = (
            params.hamiltonian
            if isinstance(params.hamiltonian, TimeDependentHamiltonian)
            else TimeDependentHamiltonian(
                num_qubits=PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness).num_qubits,
                components=[(lambda _t: 1.0, PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness))],
            )
        )
        n = td_ham.num_qubits
        steps = hp.trotter_steps or max(4, int(math.ceil(abs(params.evolution_time) / math.sqrt(hp.error_budget))))
        dt = float(params.evolution_time) / steps
        qc = QuantumCircuit(n, name=config.name)
        for s_idx in range(steps):
            t_a = params.t_initial + s_idx * dt
            if hp.time_dependent_quadrature == "left_riemann":
                h_inst = td_ham.evaluate(t_a)
                id_c, h_traceless = _split_identity(h_inst)
                qc.global_phase += -id_c * dt
                if h_traceless.terms:
                    qc.append(
                        PauliEvolutionGate(
                            h_traceless.to_qiskit(),
                            time=dt,
                            synthesis=SuzukiTrotter(order=2, reps=1, cx_structure=hp.cx_structure),
                        ),
                        list(range(n)),
                    )
            elif hp.time_dependent_quadrature == "gauss_legendre_2":
                # 2-point Gauss-Legendre nodes on [t_a, t_a + dt]
                shift1 = (0.5 - 1.0 / (2.0 * math.sqrt(3.0))) * dt
                shift2 = (0.5 + 1.0 / (2.0 * math.sqrt(3.0))) * dt
                for node_t in (t_a + shift1, t_a + shift2):
                    h_inst = td_ham.evaluate(node_t)
                    id_c, h_traceless = _split_identity(h_inst)
                    qc.global_phase += -id_c * (0.5 * dt)
                    if h_traceless.terms:
                        qc.append(
                            PauliEvolutionGate(
                                h_traceless.to_qiskit(),
                                time=0.5 * dt,
                                synthesis=SuzukiTrotter(order=2, reps=1, cx_structure=hp.cx_structure),
                            ),
                            list(range(n)),
                        )
            else:
                t_mid = t_a + 0.5 * dt
                h_inst = td_ham.evaluate(t_mid)
                id_c, h_traceless = _split_identity(h_inst)
                qc.global_phase += -id_c * dt
                if h_traceless.terms:
                    qc.append(
                        PauliEvolutionGate(
                            h_traceless.to_qiskit(),
                            time=dt,
                            synthesis=SuzukiTrotter(order=2, reps=1, cx_structure=hp.cx_structure),
                        ),
                        list(range(n)),
                    )
        if params.inverse:
            qc = qc.inverse()
        diagnostics["time_slices"] = steps
        diagnostics["quadrature"] = hp.time_dependent_quadrature
        if hp.compute_exact_reference and n <= 8:
            u_ref = td_ham.exact_unitary(
                params.t_initial + params.evolution_time,
                t_initial=params.t_initial,
                endianness=endianness,
            )
            if params.inverse:
                u_ref = u_ref.conj().T
            diagnostics["exact_reference_unitary"] = u_ref

    else:
        # Time-independent Hamiltonian methods
        ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
        ham = ham.order_terms(strategy=hp.term_ordering, seed=hp.random_seed)
        n = ham.num_qubits
        id_coeff, h_traceless = _split_identity(ham)

        diagnostics["num_pauli_terms"] = len(ham.terms)
        diagnostics["one_norm"] = ham.one_norm
        diagnostics["commutator_alpha"] = ham.commutator_bound_alpha()

        if method == "lie_trotter":
            steps = hp.trotter_steps or estimate_trotter_steps(h_traceless, t_num_est, 1, hp.error_budget)
            qc = QuantumCircuit(n, name=config.name)
            qc.global_phase = qc.global_phase + (-id_coeff * t_eff)
            if h_traceless.terms and (is_symbolic_time or abs(t_eff) > 1e-16):
                qc.append(
                    PauliEvolutionGate(
                        h_traceless.to_qiskit(),
                        time=t_eff,
                        synthesis=LieTrotter(reps=steps, cx_structure=hp.cx_structure),
                    ),
                    list(range(n)),
                )
            diagnostics["trotter_steps"] = steps

        elif method == "suzuki_trotter":
            order = hp.suzuki_order
            steps = hp.trotter_steps or estimate_trotter_steps(h_traceless, t_num_est, order, hp.error_budget)
            qc = QuantumCircuit(n, name=config.name)
            qc.global_phase = qc.global_phase + (-id_coeff * t_eff)
            if h_traceless.terms and (is_symbolic_time or abs(t_eff) > 1e-16):
                synth = (
                    LieTrotter(reps=steps, cx_structure=hp.cx_structure)
                    if order == 1
                    else SuzukiTrotter(order=order, reps=steps, cx_structure=hp.cx_structure)
                )
                qc.append(
                    PauliEvolutionGate(h_traceless.to_qiskit(), time=t_eff, synthesis=synth),
                    list(range(n)),
                )
            diagnostics["trotter_steps"] = steps
            diagnostics["suzuki_order"] = order

        elif method == "commuting_trotter":
            cliques = h_traceless.commuting_groups()
            order = hp.suzuki_order if len(cliques) > 1 else 1
            steps = (
                1
                if len(cliques) <= 1
                else (hp.trotter_steps or estimate_trotter_steps(h_traceless, t_num_est, order, hp.error_budget))
            )
            qc = QuantumCircuit(n, name=config.name)
            qc.global_phase = qc.global_phase + (-id_coeff * t_eff)
            dt = t_eff * (1.0 / steps)
            for _ in range(steps):
                _apply_commuting_suzuki_recursive(qc, cliques, dt, order, hp.cx_structure)
            diagnostics["num_commuting_cliques"] = len(cliques)
            diagnostics["trotter_steps"] = steps
            diagnostics["suzuki_order"] = order

        elif method == "qdrift":
            samples = hp.qdrift_samples or estimate_qdrift_samples(h_traceless, t_eff, hp.error_budget)
            lam = h_traceless.one_norm
            rng = np.random.default_rng(hp.random_seed)
            trajectories: list[QuantumCircuit] = []
            for m_idx in range(hp.qdrift_ensemble_size):
                t_qc = QuantumCircuit(n, name=f"{config.name}_qdrift_{m_idx}")
                t_qc.global_phase += -id_coeff * t_eff
                if h_traceless.terms and lam > 1e-15 and abs(t_eff) > 1e-16:
                    probs = np.array([abs(t.coeff.real) / lam for t in h_traceless.terms], dtype=float)
                    tau = lam * t_eff / samples
                    chosen = rng.choice(len(h_traceless.terms), size=samples, p=probs)
                    for idx_c in chosen:
                        term = h_traceless.terms[int(idx_c)]
                        sgn = 1.0 if term.coeff.real >= 0 else -1.0
                        single_h = PauliHamiltonian(
                            num_qubits=n,
                            terms=[PauliTerm(num_qubits=n, paulis=term.paulis, coeff=1.0)],
                        )
                        t_qc.append(
                            PauliEvolutionGate(
                                single_h.to_qiskit(),
                                time=sgn * tau,
                                synthesis=LieTrotter(reps=1, cx_structure=hp.cx_structure),
                            ),
                            list(range(n)),
                        )
                trajectories.append(t_qc)
            qc = trajectories[0]
            if len(trajectories) > 1:
                ensemble_irs = [qiskit_to_ir(tqc, name=tqc.name, data_qubits=tuple(range(n))) for tqc in trajectories]
            diagnostics["qdrift_samples"] = samples
            diagnostics["qdrift_ensemble_size"] = hp.qdrift_ensemble_size

        elif method == "lcu_taylor":
            norm_time = ham.one_norm * abs(float(t_eff))
            k_ord = hp.taylor_order or estimate_taylor_order(norm_time, hp.error_budget)
            qc, ancilla_contract, lcu_info = _build_lcu_taylor_circuit(
                ham,
                float(t_eff),
                k_ord,
                prep_strategy=hp.prep_strategy,
                select_strategy=hp.select_strategy,
            )
            diagnostics.update(lcu_info)

        elif method == "qubitization_qsp":
            tau_abs = max(ham.one_norm, 1e-12) * abs(float(t_eff))
            deg = hp.jacobi_anger_degree or estimate_jacobi_anger_degree(tau_abs, hp.error_budget)
            qc, ancilla_contract, qsp_info = _build_qubitization_qsp_circuit(
                ham,
                float(t_eff),
                deg,
                prep_strategy=hp.prep_strategy,
                select_strategy=hp.select_strategy,
            )
            diagnostics.update(qsp_info)

        elif method == "gqsp":
            from tqg.core.gqsp import build_single_ancilla_gqsp_circuit

            tau_abs = max(ham.one_norm, 1e-12) * abs(float(t_eff))
            deg = hp.jacobi_anger_degree or estimate_jacobi_anger_degree(tau_abs, hp.error_budget)
            qc, ancilla_contract, gqsp_info = build_single_ancilla_gqsp_circuit(
                ham,
                float(t_eff),
                deg,
                eta=min(1e-4, 0.25 * hp.error_budget),
                prep_strategy=hp.prep_strategy,
                select_strategy=hp.select_strategy,
            )
            diagnostics.update(gqsp_info)

        elif method == "interaction_picture":
            if params.interaction_hamiltonian is not None:
                h0 = ham
                v_ham = PauliHamiltonian.from_any(params.interaction_hamiltonian, endianness=endianness)
            else:
                # Partition strongest commuting clique as fast frame H_0 and remainder as V
                cliques = h_traceless.commuting_groups()
                if cliques:
                    h0 = PauliHamiltonian(
                        num_qubits=n,
                        terms=cliques[0].terms + ([PauliTerm(n, (), id_coeff)] if abs(id_coeff) > 1e-15 else []),
                    )
                    rem_terms = [t for grp in cliques[1:] for t in grp.terms]
                    v_ham = PauliHamiltonian(num_qubits=n, terms=rem_terms)
                else:
                    h0 = ham
                    v_ham = PauliHamiltonian(num_qubits=n, terms=[])

            steps = hp.interaction_frame_steps or hp.trotter_steps or estimate_trotter_steps(
                PauliHamiltonian(num_qubits=n, terms=h0.terms + v_ham.terms).simplify(),
                t_eff,
                2,
                hp.error_budget,
            )
            dt = t_eff / steps
            qc = QuantumCircuit(n, name=config.name)
            id0, h0_tl = _split_identity(h0)
            idv, v_tl = _split_identity(v_ham)
            u_h0_half = scipy.linalg.expm(-1.0j * h0_tl.to_matrix(endianness="little") * (0.5 * dt))
            h0_gate = UnitaryGate(u_h0_half, label="exp(-i H0 dt/2)")
            qc.global_phase += -(id0 + idv) * t_eff
            for _ in range(steps):
                qc.append(h0_gate, list(range(n)))
                if v_tl.terms:
                    qc.append(
                        PauliEvolutionGate(
                            v_tl.to_qiskit(),
                            time=dt,
                            synthesis=SuzukiTrotter(order=2, reps=1, cx_structure=hp.cx_structure),
                        ),
                        list(range(n)),
                    )
                qc.append(h0_gate, list(range(n)))
            diagnostics["interaction_steps"] = steps

        elif method == "exact_matrix":
            u_exact_little = ham.exact_unitary(params.evolution_time, endianness="little", inverse=params.inverse)
            qc = QuantumCircuit(n, name=config.name)
            qc.append(UnitaryGate(u_exact_little, label="exp(-iHt)"), list(range(n)))

        else:
            raise ValueError(f"Unsupported simulation method '{method}'.")

        if hp.compute_exact_reference and not is_symbolic_time and n <= 10:
            u_ref_big = ham.exact_unitary(float(params.evolution_time), endianness="big", inverse=params.inverse)
            u_ref = u_ref_big if endianness == "big" else permute_endianness(u_ref_big, n)
            diagnostics["exact_reference_unitary"] = u_ref

    # Compute exact reference output statevector when initial_state is configured
    n_sys = n - len(ancilla_contract.ancilla_qubits) if False else n  # n is always system qubit count above
    if "exact_reference_unitary" in diagnostics:
        u_ref = diagnostics["exact_reference_unitary"]
        init_spec = params.initial_state
        if init_spec is None:
            psi0 = np.zeros(1 << n_sys, dtype=complex)
            psi0[0] = 1.0
        elif isinstance(init_spec, str):
            idx = int(init_spec, 2)
            psi0 = np.zeros(1 << n_sys, dtype=complex)
            psi0[idx] = 1.0
        else:
            psi0 = np.asarray(init_spec, dtype=complex)
            psi0 = psi0 / np.linalg.norm(psi0)
        psi_exact = u_ref @ psi0
        if params.num_ctrl_qubits == 0:
            diagnostics["exact_reference_statevector"] = psi_exact
            diagnostics["exact_reference_density_matrix"] = np.outer(psi_exact, psi_exact.conj())

    # Optional state initialization baked into circuit only when explicitly requested
    if params.embed_initial_state and params.initial_state is not None:
        prep_qc = QuantumCircuit(qc.num_qubits, name=qc.name)
        if isinstance(params.initial_state, str):
            for q_i, bit in enumerate(params.initial_state):
                if bit == "1":
                    prep_qc.x(q_i)
        else:
            vec = np.asarray(params.initial_state, dtype=complex)
            vec = vec / np.linalg.norm(vec)
            vec_little = permute_endianness(vec, n_sys) if endianness == "big" else vec
            prep_qc.append(StatePreparation(vec_little), list(range(n_sys)))
        prep_qc.compose(qc, inplace=True)
        qc = prep_qc

    # Apply multi-qubit controls if requested directly in AlgorithmParams
    data_qs = tuple(range(n_sys))
    if params.num_ctrl_qubits > 0:
        c_gate = qc.to_gate(label=config.name).control(
            num_ctrl_qubits=params.num_ctrl_qubits,
            ctrl_state=params.ctrl_state,
        )
        c_qc = QuantumCircuit(params.num_ctrl_qubits + qc.num_qubits, name=f"c_{config.name}")
        c_qc.append(c_gate, list(range(c_qc.num_qubits)))
        qc = c_qc
        data_qs = tuple(range(params.num_ctrl_qubits + n_sys))
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(q + params.num_ctrl_qubits for q in ancilla_contract.ancilla_qubits),
            post_select_state=ancilla_contract.post_select_state,
            subnormalization=ancilla_contract.subnormalization,
        )

    # Apply compiler optimization pass configured in CompilationConfig
    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    if config.compilation.wrap_as_gate:
        wrapped = QuantumCircuit(optimized_qc.num_qubits, name=config.name)
        wrapped.append(optimized_qc.to_gate(label=config.name), list(range(optimized_qc.num_qubits)))
        optimized_qc = wrapped

    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        optimization_level=0,
        metadata={"method": method, "evolution_time": str(params.evolution_time) if is_symbolic_time else float(params.evolution_time)},
    )

    return CompiledSubroutine(
        name=config.name,
        algorithm_slug="simulating_quantum_hamiltonian_dynamics",
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        ensemble_circuits=ensemble_irs,
        diagnostics=diagnostics,
    )
