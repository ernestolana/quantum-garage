"""Qiskit subroutine engine for Quantum Chaos and Dynamical Correlations.

Implements 9 distinct, composable quantum chaos & dynamical correlation strategies grounded in
the Quantum Algorithm Zoo entry (*Quantum Chaos and Dynamical Correlations*) and refs [606–611]:
1. ``swingle_interferometric``: Control-free Hamiltonian evolution OTOC interferometer requiring
   controlled gates *only* on the local perturbation operator $V$ [Swingle et al., Zoo #607].
2. ``dqc1_hadamard_trace``: Canonical One-Clean-Qubit (DQC1) controlled-trace Hadamard test for
   infinite-temperature OTOCs ($\\mathrm{OTOC}^{(k)}$, $k \\ge 1$) & Haar-averaged Loschmidt echoes
   [Knill & Laflamme 1998; Poulin et al., Zoo #606; Roy Moulik & Strelchuk, Zoo #608].
3. ``direct_echo``: Zero-ancilla forward-backward time-reversal Loschmidt echo unitary
   $M(t) = U_0^\\dagger(t)\\,U_{\\text{pert}}(t)$ on $n$ system qubits [Poulin et al., Zoo #606].
4. ``tfd_purified_otoc``: Parallel system-bath transpose-channel Thermofield-Double regulated OTOC
   $\\mathrm{Tr}(\\rho_\\beta^{1/2} W^\\dagger(t) V^\\dagger \\rho_\\beta^{1/2} W(t) V)$ composing TQG's
   ``PreparingEigenstatesAndThermalStates`` + ``HamiltonianSimulation`` [Maldacena–Shenker–Stanford 2016; #607].
5. ``pedernales_multitime``: Ancilla-assisted $m$-time dynamical correlation function interferometer
   $\\mathrm{Tr}(\\rho\\, O_{m-1}(t_{m-1})\\cdots O_0(t_0))$ [Pedernales et al., Zoo #609; Somma et al. 2002].
6. ``ldos_qpe``: Coherent Quantum Phase Estimation sampling coarse-grained Local Density of States (LDOS)
   spectral window overlaps between unperturbed and perturbed Hamiltonians [Emerson et al., Zoo #610].
7. ``swap_twirled_otoc``: Two-copy ``CSWAP`` / doubled-channel $|\\mathrm{Tr}(\\rho\\,\\mathcal{M})|^2$
   phase-insensitive fidelity-decay & scrambling purity test [Poulin et al., Zoo #606; Hosur et al. 2016].
8. ``gqsp_interferometric``: Optimal Single-Ancilla Generalized Quantum Signal Processing (``gqsp``)
   backed chaos interferometer achieving $\\mathcal{O}(\\alpha t + \\log(1/\\epsilon))$ scaling.
9. ``haar_brickwork``: 1D Haar-random $U(4)$ brickwork OTOC subroutine paired with the polynomial-time
   classical window-propagation estimator [Lewis, Mele, de Wolf, McClean & Abbas, Zoo #611].
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UnitaryGate

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    build_trial_state_gates,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.qiskit_impl import (
    _append_canonical_gate_list_qiskit,
    _compute_post_select_subnorm_qiskit,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    estimate_qpe_ancillas,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.common import (
    compute_exact_chaos_reference,
    estimate_1d_brickwork_otoc_classical,
    resolve_local_unitary_observable,
    resolve_perturbed_hamiltonian,
    sample_1d_haar_brickwork_layers,
    transpose_pauli_hamiltonian,
    transpose_pauli_term,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.spec import (
    QuantumChaosHyperparams,
    QuantumChaosParams,
    estimate_dqc1_shot_complexity,
    estimate_otoc_evolution_steps,
)
from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit, invert_instruction
from tqg.core.operators import PauliHamiltonian, PauliTerm, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "quantum_chaos_and_dynamical_correlations"


def _append_local_unitary_qiskit(
    qc: QuantumCircuit,
    target_wires: Sequence[int],
    pt: PauliTerm | None,
    u_mat_big: np.ndarray | None,
    *,
    ctrl_wire: int | None = None,
    ctrl_val: int = 1,
    dagger: bool = False,
) -> None:
    """Append unitary observable $O$ (or $O^\\dagger$), optionally controlled on ``ctrl_wire == ctrl_val``."""
    if pt is not None:
        phase = np.conj(pt.coeff) if dagger else pt.coeff
        ang = float(np.angle(phase))
        if ctrl_wire is None:
            for q_loc, sym in pt.paulis:
                w = target_wires[q_loc]
                if sym == "X":
                    qc.x(w)
                elif sym == "Y":
                    qc.y(w)
                elif sym == "Z":
                    qc.z(w)
            if abs(ang) > 1e-13:
                qc.global_phase = qc.global_phase + ang
        else:
            if ctrl_val == 0:
                qc.x(ctrl_wire)
            for q_loc, sym in pt.paulis:
                w = target_wires[q_loc]
                if sym == "X":
                    qc.cx(ctrl_wire, w)
                elif sym == "Z":
                    qc.cz(ctrl_wire, w)
                elif sym == "Y":
                    # Controlled-Y via elementary canonical gates: S^\dagger(w) CX(c, w) S(w)
                    qc.sdg(w)
                    qc.cx(ctrl_wire, w)
                    qc.s(w)
            if abs(ang) > 1e-13:
                qc.p(ang, ctrl_wire)
            if ctrl_val == 0:
                qc.x(ctrl_wire)
        return

    assert u_mat_big is not None
    mat = u_mat_big.conj().T if dagger else u_mat_big
    u_little = permute_endianness(mat, len(target_wires))
    ug = UnitaryGate(u_little, label="Obs_dg" if dagger else "Obs")
    if ctrl_wire is None:
        qc.append(ug, list(target_wires))
    else:
        qc.append(ug.control(1, ctrl_state=ctrl_val), [ctrl_wire] + list(target_wires))


def _prepare_ensemble_state_qiskit(
    qc: QuantumCircuit,
    ham: PauliHamiltonian | None,
    params: QuantumChaosParams,
    hp: QuantumChaosHyperparams,
    sys_wires: Sequence[int],
    bath_wires: Sequence[int],
    extra_anc_wires: Sequence[int] = (),
) -> tuple[str, float]:
    """Prepare initial pure state, DQC1 maximally mixed state $I/2^n$, or purified Gibbs TFD state."""
    import tqg

    n = len(sys_wires)
    if params.ensemble == "pure_state":
        if ham is not None:
            gates, _ = build_trial_state_gates(ham, params.system_state)
            remapped = [(nm, tuple(sys_wires[q] for q in qs), ps) for nm, qs, ps in gates]
            _append_canonical_gate_list_qiskit(qc, remapped)
        else:
            if params.system_state == "plus":
                for w in sys_wires:
                    qc.h(w)
            elif isinstance(params.system_state, str) and len(params.system_state) == n and set(params.system_state).issubset({"0", "1"}):
                for idx, ch in enumerate(params.system_state):
                    if ch == "1":
                        qc.x(sys_wires[idx])
        return "", 1.0

    if params.ensemble == "infinite_temperature":
        # Exact Knill-Laflamme DQC1 maximally mixed state I/2^n via Bell pairs with purifying bath
        for s_w, b_w in zip(sys_wires, bath_wires):
            qc.h(s_w)
            qc.cx(s_w, b_w)
        return "", 1.0

    # Thermal Gibbs or Thermally Regulated: compose TQG's PreparingEigenstatesAndThermalStates TFD subroutine
    assert ham is not None
    th_sub = tqg.build_thermal_state_subroutine(
        ham,
        beta=params.beta,
        thermal_representation="purified",
        method=hp.thermal_prep_method,
        error_budget=max(1e-6, 0.25 * hp.error_budget),
    )
    th_qc = th_sub.to_qiskit_circuit()
    target_all = list(sys_wires) + list(bath_wires) + list(extra_anc_wires)
    qc.compose(th_qc, qubits=target_all, inplace=True)
    p_bits = th_sub.ancilla_contract.post_select_state or ""
    return p_bits, float(th_sub.ancilla_contract.subnormalization)


def _build_fwd_and_bwd_qiskit(
    ham: PauliHamiltonian,
    time_val: Any,
    hp: QuantumChaosHyperparams,
    *,
    sim_method: str | None = None,
    leg_divisor: int = 2,
) -> tuple[QuantumCircuit, QuantumCircuit, CompiledSubroutine]:
    """Build forward $U(t)$ and exact gate-by-gate adjoint $U(t)^\\dagger$ Qiskit circuits."""
    import tqg

    m_sim = sim_method or hp.hamiltonian_sim_method
    sub_fwd = tqg.build_hamiltonian_subroutine(
        ham,
        time=time_val,
        method=m_sim,
        suzuki_order=hp.suzuki_order,
        trotter_steps=hp.trotter_steps,
        error_budget=max(1e-8, float(hp.error_budget) / max(1, leg_divisor)),
    )
    qc_fwd = sub_fwd.to_qiskit_circuit()
    if sub_fwd.ir.is_parameterized:
        inv_insts = [invert_instruction(i) for i in reversed(sub_fwd.ir.instructions)]
        inv_ir = QuantumIRCircuit(
            num_qubits=sub_fwd.num_qubits,
            instructions=inv_insts,
            global_phase=-sub_fwd.ir.global_phase,
            data_qubits=sub_fwd.ir.data_qubits,
            ancilla_contract=sub_fwd.ir.ancilla_contract,
            name=f"{sub_fwd.name}_dg",
        )
        qc_bwd = ir_to_qiskit(inv_ir)
    else:
        qc_bwd = qc_fwd.inverse()
    return qc_fwd, qc_bwd, sub_fwd


def compile_qiskit_quantum_chaos(config: TQGConfig) -> CompiledSubroutine:
    """Compile a Qiskit subroutine for Quantum Chaos and Dynamical Correlations."""
    import tqg

    params = QuantumChaosParams.from_dict(config.parameters)
    hp = QuantumChaosHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_quantum_chaos_resources

        ham_re = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
        t_re = float(params.evolution_time) if isinstance(params.evolution_time, (int, float)) else 1.0
        report = estimate_quantum_chaos_resources(
            ham_re,
            evolution_time=t_re,
            correlation_type=params.correlation_type,
            ensemble=params.ensemble,
            otoc_order=params.otoc_order,
            method="swingle_interferometric" if hp.method == "auto" else hp.method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=report.total_logical_qubits,
            data_qubits=(0,) if params.correlation_type != "ldos" else tuple(range(max(1, report.logical_ancilla_qubits))),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(1, report.total_logical_qubits)),
            ),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": report.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qiskit",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": report.to_dict()},
        )

    # Select canonical synthesis method when method == 'auto'
    method = hp.method
    if method == "auto":
        if params.hamiltonian is None:
            method = "haar_brickwork"
        elif params.correlation_type == "ldos":
            method = "ldos_qpe"
        elif params.correlation_type == "multi_time_correlator":
            method = "pedernales_multitime"
        elif params.correlation_type == "loschmidt_echo":
            if params.ensemble == "pure_state" and not hp.allow_ancillas:
                method = "direct_echo"
            else:
                method = "dqc1_hadamard_trace"
        else:  # correlation_type == "otoc"
            if params.ensemble == "thermally_regulated":
                method = "tfd_purified_otoc"
            elif params.otoc_order > 1:
                method = "dqc1_hadamard_trace"
            else:
                method = "swingle_interferometric"

    ham: PauliHamiltonian | None = None
    if params.hamiltonian is not None:
        ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
        n = ham.num_qubits
    else:
        assert params.num_qubits is not None
        n = int(params.num_qubits)

    time_expr: Any = sp.Symbol("t", real=True) if (hp.symbolic_parameters and isinstance(params.evolution_time, (int, float))) else params.evolution_time
    is_symbolic = isinstance(time_expr, sp.Basic) and len(time_expr.free_symbols) > 0

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "correlation_type": params.correlation_type,
        "ensemble": params.ensemble,
        "quadrature": params.quadrature,
        "num_system_qubits": n,
        "dqc1_shot_complexity_est": estimate_dqc1_shot_complexity(hp.error_budget),
    }
    if ham is not None:
        diagnostics["one_norm"] = ham.one_norm

    bw_layers_used: list[list[tuple[int, int, np.ndarray]]] | None = None
    qpe_m_used = 4

    # -----------------------------------------------------------------------
    # Method 1: Zero-Ancilla Direct Forward-Backward Loschmidt Echo M(t)
    # -----------------------------------------------------------------------
    if method == "direct_echo":
        if ham is None:
            raise ValueError("'direct_echo' requires 'hamiltonian'.")
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        qc = QuantumCircuit(n, name=config.name)
        sys_wires = list(range(n))
        if params.system_state not in (None, "zero", "0" * n):
            gates, _ = build_trial_state_gates(ham, params.system_state)
            _append_canonical_gate_list_qiskit(qc, gates)
        qc_pert, _, _ = _build_fwd_and_bwd_qiskit(h_pert, time_expr, hp, leg_divisor=2)
        _, qc_unpert_bwd, _ = _build_fwd_and_bwd_qiskit(ham, time_expr, hp, leg_divisor=2)
        qc.compose(qc_pert, qubits=sys_wires, inplace=True)
        qc.compose(qc_unpert_bwd, qubits=sys_wires, inplace=True)
        data_qs: tuple[int, ...] = tuple(sys_wires)
        ancilla_contract = AncillaContract()

    # -----------------------------------------------------------------------
    # Method 2: Emerson-Lloyd-Poulin-Cory [610] QPE Local Density of States
    # -----------------------------------------------------------------------
    elif method == "ldos_qpe":
        if ham is None:
            raise ValueError("'ldos_qpe' requires 'hamiltonian'.")
        h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
        if n <= 10:
            evals_p = np.linalg.eigvalsh(h_pert.to_matrix("big"))
            e_min, e_max = float(evals_p[0]), float(evals_p[-1])
        else:
            e_min, e_max = -h_pert.one_norm, h_pert.one_norm
        span = max(1.35 * (e_max - e_min), 1.0)
        e_low = e_min - 0.15 * span
        t0 = -2.0 * math.pi / span
        m_pe = hp.qpe_ancillas or estimate_qpe_ancillas(span, max(0.15 * span, 0.25), hp.error_budget, max_ancillas=6)
        qpe_m_used = m_pe

        shifted_terms = list(h_pert.terms) + [PauliTerm(num_qubits=n, paulis=(), coeff=-e_low)]
        h_shifted = PauliHamiltonian(num_qubits=n, terms=shifted_terms, label=f"{h_pert.label}_ldos").simplify()

        pe_wires = list(range(m_pe))
        sys_wires = list(range(m_pe, m_pe + n))
        qc = QuantumCircuit(m_pe + n, name=config.name)
        gates, _ = build_trial_state_gates(ham, params.system_state)
        remapped = [(nm, tuple(sys_wires[q] for q in qs), ps) for nm, qs, ps in gates]
        _append_canonical_gate_list_qiskit(qc, remapped)

        for w in pe_wires:
            qc.h(w)
        for bit_idx in range(m_pe):
            power = 1 << (m_pe - 1 - bit_idx)
            c_sub = tqg.build_hamiltonian_subroutine(
                h_shifted,
                time=power * t0,
                method=hp.hamiltonian_sim_method,
                suzuki_order=hp.suzuki_order,
                error_budget=min(1e-5, 0.25 * hp.error_budget),
                num_ctrl_qubits=1,
            )
            qc.compose(c_sub.to_qiskit_circuit(), qubits=[pe_wires[bit_idx]] + sys_wires, inplace=True)

        qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_wires)))
        data_qs = tuple(pe_wires)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_wires))
        diagnostics.update({"qpe_ancillas": m_pe, "ldos_energy_span": span, "ldos_e_low": e_low})

    # -----------------------------------------------------------------------
    # Method 3: Swingle et al. [607] Control-Free Evolution OTOC Interferometer
    # -----------------------------------------------------------------------
    elif method == "swingle_interferometric":
        if ham is None:
            raise ValueError("'swingle_interferometric' requires 'hamiltonian'.")
        if params.correlation_type != "otoc" or params.otoc_order != 1:
            raise ValueError(
                "'swingle_interferometric' targets 4-point OTOCs (correlation_type='otoc', otoc_order=1); "
                "use 'dqc1_hadamard_trace' for Loschmidt echoes or higher-order OTOC^(k)."
            )
        w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)

        needs_bath = params.ensemble != "pure_state"
        th_extra = 0
        if params.is_thermal:
            th_probe = tqg.build_thermal_state_subroutine(ham, beta=params.beta, thermal_representation="purified", method=hp.thermal_prep_method)
            th_extra = th_probe.ir.num_ancilla_qubits

        probe_w = 0
        sys_wires = list(range(1, 1 + n))
        bath_wires = list(range(1 + n, 1 + 2 * n)) if needs_bath else []
        th_anc_wires = list(range(1 + (2 * n if needs_bath else n), 1 + (2 * n if needs_bath else n) + th_extra))
        total_q = 1 + (2 * n if needs_bath else n) + th_extra

        qc = QuantumCircuit(total_q, name=config.name)
        th_bits, th_subnorm = _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires, th_anc_wires)

        qc_fwd, qc_bwd, sub_fwd = _build_fwd_and_bwd_qiskit(ham, time_expr, hp, leg_divisor=2)
        if sub_fwd.ir.num_ancilla_qubits > 0:
            raise ValueError("Use method='gqsp_interferometric' when combining interferometric OTOCs with ancilla block-encodings.")

        qc.h(probe_w)
        # 1. Controlled on |1>: apply V
        _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=1)
        # 2. Uncontrolled forward U(t), local W, uncontrolled backward U^\dagger(t)
        qc.compose(qc_fwd, qubits=sys_wires, inplace=True)
        _append_local_unitary_qiskit(qc, sys_wires, w_pt, w_mat)
        qc.compose(qc_bwd, qubits=sys_wires, inplace=True)
        # 3. Controlled on |0>: apply V -> <Branch 0 | Branch 1> = <Psi | W^\dagger(t) V^\dagger W(t) V | Psi>
        _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=0)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_wires)
        disc_qs = tuple((sys_wires if params.register_mode == "dqc1_probe" else []) + bath_wires)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(th_anc_wires),
            post_select_state=th_bits if th_anc_wires else None,
            subnormalization=th_subnorm,
            discard_qubits=disc_qs,
        )

    # -----------------------------------------------------------------------
    # Method 4: Thermofield-Double Transpose-Channel Regulated OTOC [MSS / #607]
    # -----------------------------------------------------------------------
    elif method == "tfd_purified_otoc":
        if ham is None:
            raise ValueError("'tfd_purified_otoc' requires 'hamiltonian'.")
        w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
        wt_pt = transpose_pauli_term(w_pt) if w_pt is not None else None
        wt_mat = w_mat.T if w_mat is not None else None
        vt_pt = transpose_pauli_term(v_pt) if v_pt is not None else None
        vt_mat = v_mat.T if v_mat is not None else None

        ham_t = transpose_pauli_hamiltonian(ham)
        probe_w = 0
        sys_wires = list(range(1, 1 + n))
        bath_wires = list(range(1 + n, 1 + 2 * n))

        th_extra = 0
        if params.ensemble != "infinite_temperature" and params.beta > 1e-12:
            th_probe = tqg.build_thermal_state_subroutine(ham, beta=params.beta, thermal_representation="purified", method=hp.thermal_prep_method)
            th_extra = th_probe.ir.num_ancilla_qubits
        th_anc_wires = list(range(1 + 2 * n, 1 + 2 * n + th_extra))
        qc = QuantumCircuit(1 + 2 * n + th_extra, name=config.name)

        if params.ensemble == "infinite_temperature" or params.beta <= 1e-12:
            for s_w, b_w in zip(sys_wires, bath_wires):
                qc.h(s_w)
                qc.cx(s_w, b_w)
            th_bits, th_subnorm = "", 1.0
        else:
            ens_override = QuantumChaosParams(**{**params.__dict__, "ensemble": "thermally_regulated"})
            th_bits, th_subnorm = _prepare_ensemble_state_qiskit(qc, ham, ens_override, hp, sys_wires, bath_wires, th_anc_wires)

        qc_a_fwd, qc_a_bwd, _ = _build_fwd_and_bwd_qiskit(ham, time_expr, hp, leg_divisor=4)
        # Note: (W(t))^T = exp(-i H^T t) W^T exp(+i H^T t) = U_{H^T}(-t)^\dagger W^T U_{H^T}(-t)
        qc_b_fwd, qc_b_bwd, _ = _build_fwd_and_bwd_qiskit(ham_t, -time_expr, hp, leg_divisor=4)

        qc.h(probe_w)
        # Parallel uncontrolled forward evolutions on A and B!
        qc.compose(qc_a_fwd, qubits=sys_wires, inplace=True)
        qc.compose(qc_b_fwd, qubits=bath_wires, inplace=True)
        # Branch 0 applies W on A; Branch 1 applies W^T on B
        _append_local_unitary_qiskit(qc, sys_wires, w_pt, w_mat, ctrl_wire=probe_w, ctrl_val=0)
        _append_local_unitary_qiskit(qc, bath_wires, wt_pt, wt_mat, ctrl_wire=probe_w, ctrl_val=1)
        # Parallel uncontrolled backward evolutions on A and B (cancelling idle side to I!)
        qc.compose(qc_a_bwd, qubits=sys_wires, inplace=True)
        qc.compose(qc_b_bwd, qubits=bath_wires, inplace=True)
        # Branch 0 applies V on A; Branch 1 applies V^T on B
        _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=0)
        _append_local_unitary_qiskit(qc, bath_wires, vt_pt, vt_mat, ctrl_wire=probe_w, ctrl_val=1)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_wires)
        disc_qs = tuple((sys_wires if params.register_mode == "dqc1_probe" else []) + bath_wires)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(th_anc_wires),
            post_select_state=th_bits if th_anc_wires else None,
            subnormalization=th_subnorm,
            discard_qubits=disc_qs,
        )

    # -----------------------------------------------------------------------
    # Method 5: Pedernales et al. [609] m-Time Dynamical Correlation Functions
    # -----------------------------------------------------------------------
    elif method == "pedernales_multitime":
        if ham is None:
            raise ValueError("'pedernales_multitime' requires 'hamiltonian'.")
        t_num_default = 1.0 if is_symbolic else float(params.evolution_time)
        ops_raw = params.correlator_operators or [params.operator_v or "Z0", params.operator_w or "Z0"]
        times_raw: list[Any] = (
            list(params.correlator_times)
            if params.correlator_times is not None
            else [0.0, time_expr if is_symbolic else t_num_default]
        )
        if len(ops_raw) != len(times_raw) or len(ops_raw) < 1:
            raise ValueError("correlator_operators and correlator_times must have matching non-zero length.")

        needs_bath = params.ensemble != "pure_state"
        th_extra = 0
        if params.is_thermal:
            th_probe = tqg.build_thermal_state_subroutine(ham, beta=params.beta, thermal_representation="purified", method=hp.thermal_prep_method)
            th_extra = th_probe.ir.num_ancilla_qubits

        probe_w = 0
        sys_wires = list(range(1, 1 + n))
        bath_wires = list(range(1 + n, 1 + 2 * n)) if needs_bath else []
        th_anc_wires = list(range(1 + (2 * n if needs_bath else n), 1 + (2 * n if needs_bath else n) + th_extra))
        qc = QuantumCircuit(1 + (2 * n if needs_bath else n) + th_extra, name=config.name)
        th_bits, th_subnorm = _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires, th_anc_wires)

        qc.h(probe_w)
        if len(ops_raw) == 2:
            # Somma (2002) / Pedernales [609] 2-time control-free evolution shortcut!
            # C_2 = Tr(rho U^\dagger(t_1) O_1 U(t_1) U^\dagger(t_0) O_0 U(t_0)) = <Psi | U^\dagger(t_1) O_1 U(t_1 - t_0) O_0 U(t_0) | Psi>
            # Branch 0: U(t_1 - t_0) U(t_0) |Psi> = U(t_1) |Psi> (Wait: exact step cancellation uses O_1^\dagger on Branch 0!)
            # Specifically: Branch 0 = O_1^\dagger U(t_1 - t_0) U(t_0) |Psi>, Branch 1 = U(t_1 - t_0) O_0 U(t_0) |Psi>
            # => <Branch 0 | Branch 1> = <Psi | U^\dagger(t_0) U^\dagger(t_1 - t_0) O_1 U(t_1 - t_0) O_0 U(t_0) | Psi> = Tr(rho O_1(t_1) O_0(t_0))!
            op0_pt, op0_mat = resolve_local_unitary_observable(ops_raw[0], n, default_wire=0, default_pauli="Z", endianness=endianness)
            op1_pt, op1_mat = resolve_local_unitary_observable(ops_raw[1], n, default_wire=0, default_pauli="Z", endianness=endianness)
            t0_v, t1_v = times_raw[0], times_raw[1]
            if not isinstance(t0_v, sp.Basic) and abs(float(t0_v)) > 1e-15:
                qc_u0, _, _ = _build_fwd_and_bwd_qiskit(ham, t0_v, hp, leg_divisor=3)
                qc.compose(qc_u0, qubits=sys_wires, inplace=True)
            elif isinstance(t0_v, sp.Basic):
                qc_u0, _, _ = _build_fwd_and_bwd_qiskit(ham, t0_v, hp, leg_divisor=3)
                qc.compose(qc_u0, qubits=sys_wires, inplace=True)

            _append_local_unitary_qiskit(qc, sys_wires, op0_pt, op0_mat, ctrl_wire=probe_w, ctrl_val=1)
            dt_10 = t1_v - t0_v
            qc_u10, _, _ = _build_fwd_and_bwd_qiskit(ham, dt_10, hp, leg_divisor=3)
            qc.compose(qc_u10, qubits=sys_wires, inplace=True)
            _append_local_unitary_qiskit(qc, sys_wires, op1_pt, op1_mat, ctrl_wire=probe_w, ctrl_val=0, dagger=True)
        else:
            # General m-point sequence M = O_{m-1}(t_{m-1}) ... O_0(t_0) applied controlled on |1>
            seq_qc = QuantumCircuit(n, name="multitime_seq")
            local_sys = list(range(n))
            for op_spec, tj in zip(ops_raw, times_raw):
                op_pt, op_mat = resolve_local_unitary_observable(op_spec, n, default_wire=0, default_pauli="Z", endianness=endianness)
                if isinstance(tj, sp.Basic) or abs(float(tj)) > 1e-15:
                    u_j, u_j_bwd, _ = _build_fwd_and_bwd_qiskit(ham, tj, hp, leg_divisor=2 * len(ops_raw))
                    seq_qc.compose(u_j, qubits=local_sys, inplace=True)
                    _append_local_unitary_qiskit(seq_qc, local_sys, op_pt, op_mat)
                    seq_qc.compose(u_j_bwd, qubits=local_sys, inplace=True)
                else:
                    _append_local_unitary_qiskit(seq_qc, local_sys, op_pt, op_mat)
            c_seq = seq_qc.to_gate(label="MultiTime").control(1)
            qc.append(c_seq, [probe_w] + sys_wires)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_wires)
        disc_qs = tuple((sys_wires if params.register_mode == "dqc1_probe" else []) + bath_wires)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(th_anc_wires),
            post_select_state=th_bits if th_anc_wires else None,
            subnormalization=th_subnorm,
            discard_qubits=disc_qs,
        )
        diagnostics["num_time_points"] = len(ops_raw)

    # -----------------------------------------------------------------------
    # Method 6: GQSP Optimal Block-Encoded Chaos Interferometer
    # -----------------------------------------------------------------------
    elif method == "gqsp_interferometric":
        if ham is None:
            raise ValueError("'gqsp_interferometric' requires 'hamiltonian'.")
        if is_symbolic:
            raise ValueError("'gqsp_interferometric' requires concrete numeric evolution_time.")
        t_num = float(params.evolution_time)
        needs_bath = params.ensemble != "pure_state"
        probe_w = 0
        sys_wires = list(range(1, 1 + n))
        bath_wires = list(range(1 + n, 1 + 2 * n)) if needs_bath else []

        if params.correlation_type == "loschmidt_echo":
            h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
            sub_u1 = tqg.build_hamiltonian_subroutine(h_pert, time=t_num, method="gqsp", error_budget=0.25 * hp.error_budget)
            sub_u0_inv = tqg.build_hamiltonian_subroutine(ham, time=t_num, method="gqsp", inverse=True, error_budget=0.25 * hp.error_budget)
            m1 = sub_u1.ir.num_ancilla_qubits
            m2 = sub_u0_inv.ir.num_ancilla_qubits
            base_idx = 1 + (2 * n if needs_bath else n)
            anc1 = list(range(base_idx, base_idx + m1))
            anc2 = list(range(base_idx + m1, base_idx + m1 + m2))
            qc = QuantumCircuit(base_idx + m1 + m2, name=config.name)
            th_bits, _ = _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires)
            _ = th_bits

            qc.h(probe_w)
            c_u1 = sub_u1.to_qiskit_circuit().to_gate(label="GQSP_pert").control(1)
            c_u0_inv = sub_u0_inv.to_qiskit_circuit().to_gate(label="GQSP_dg").control(1)
            qc.append(c_u1, [probe_w] + sys_wires + anc1)
            qc.append(c_u0_inv, [probe_w] + sys_wires + anc2)
            # Wait: on Branch |0>, GQSP didn't run so ancillas stay |0>, giving amplitude 1 instead of 1/(s1*s2)!
            # Instead, run uncontrolled U_pert on Branch |1> AND uncontrolled U_0 on Branch |0>!
            # Both branches run exactly ONE GQSP circuit of matching subnormalization, using ONLY ONE ancilla register!
            qc = QuantumCircuit(base_idx + max(m1, m2), name=config.name)
            anc_shared = list(range(base_idx, base_idx + max(m1, m2)))
            _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires)
            sub_u0_fwd = tqg.build_hamiltonian_subroutine(ham, time=t_num, method="gqsp", error_budget=0.25 * hp.error_budget)
            qc.h(probe_w)
            # Branch 0: U_0(t) |Psi>; Branch 1: U_pert(t) |Psi> -> <Branch 0 | Branch 1> = <Psi | U_0^\dagger(t) U_pert(t) | Psi>!
            qc.append(sub_u0_fwd.to_qiskit_circuit().to_gate(label="GQSP_0").control(1, ctrl_state=0), [probe_w] + sys_wires + anc_shared[: sub_u0_fwd.ir.num_ancilla_qubits])
            qc.append(sub_u1.to_qiskit_circuit().to_gate(label="GQSP_p").control(1, ctrl_state=1), [probe_w] + sys_wires + anc_shared[:m1])
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            anc_all = tuple(anc_shared)
            post_bits = "0" * len(anc_all)
        else:
            w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
            v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
            sub_fwd = tqg.build_hamiltonian_subroutine(ham, time=t_num, method="gqsp", error_budget=0.25 * hp.error_budget)
            qc_fwd = sub_fwd.to_qiskit_circuit()
            qc_bwd = qc_fwd.inverse()
            m_g = sub_fwd.ir.num_ancilla_qubits
            base_idx = 1 + (2 * n if needs_bath else n)
            anc1 = list(range(base_idx, base_idx + m_g))
            anc2 = list(range(base_idx + m_g, base_idx + 2 * m_g))
            qc = QuantumCircuit(base_idx + 2 * m_g, name=config.name)
            _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires)
            qc.h(probe_w)
            _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=1)
            qc.compose(qc_fwd, qubits=sys_wires + anc1, inplace=True)
            _append_local_unitary_qiskit(qc, sys_wires, w_pt, w_mat)
            qc.compose(qc_bwd, qubits=sys_wires + anc2, inplace=True)
            _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=0)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            anc_all = tuple(anc1 + anc2)
            post_bits = "0" * len(anc_all)

        subnorm, p_succ = _compute_post_select_subnorm_qiskit(qc, anc_all, post_bits, 1.0)
        data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_wires)
        disc_qs = tuple((sys_wires if params.register_mode == "dqc1_probe" else []) + bath_wires)
        ancilla_contract = AncillaContract(
            ancilla_qubits=anc_all,
            post_select_state=post_bits,
            subnormalization=subnorm,
            discard_qubits=disc_qs,
        )
        diagnostics["gqsp_post_selection_probability"] = p_succ

    # -----------------------------------------------------------------------
    # Method 7: 1D Haar-Random Brickwork OTOC [Lewis et al., Zoo #611]
    # -----------------------------------------------------------------------
    elif method == "haar_brickwork":
        bw_layers = sample_1d_haar_brickwork_layers(n, params.brickwork_depth, seed=hp.random_seed)
        bw_layers_used = bw_layers
        w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
        v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)

        u_bw = QuantumCircuit(n, name="brickwork_fwd")
        for layer in bw_layers:
            for q0, q1, u4_big in layer:
                u4_little = permute_endianness(u4_big, 2)
                u_bw.append(UnitaryGate(u4_little, label="Haar2Q"), [q0, q1])
        u_bw_bwd = u_bw.inverse()

        needs_bath = params.ensemble != "pure_state"
        probe_w = 0
        sys_wires = list(range(1, 1 + n))
        bath_wires = list(range(1 + n, 1 + 2 * n)) if needs_bath else []
        qc = QuantumCircuit(1 + (2 * n if needs_bath else n), name=config.name)
        _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires)

        qc.h(probe_w)
        _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=1)
        qc.compose(u_bw, qubits=sys_wires, inplace=True)
        _append_local_unitary_qiskit(qc, sys_wires, w_pt, w_mat)
        qc.compose(u_bw_bwd, qubits=sys_wires, inplace=True)
        _append_local_unitary_qiskit(qc, sys_wires, v_pt, v_mat, ctrl_wire=probe_w, ctrl_val=0)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        classical_win = estimate_1d_brickwork_otoc_classical(
            n,
            params.brickwork_depth,
            operator_w=params.operator_w or "Z0",
            operator_v=params.operator_v or f"X{max(0, n - 1)}",
            window_radius=hp.brickwork_window_radius,
            seed=hp.random_seed,
            layers=bw_layers,
        )
        diagnostics["classical_window_propagation"] = classical_win
        data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_wires)
        disc_qs = tuple((sys_wires if params.register_mode == "dqc1_probe" else []) + bath_wires)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # -----------------------------------------------------------------------
    # Method 8 & 9: DQC1 Controlled-Trace Hadamard Test [606, 608] & Swap-Twirled |C|^2
    # -----------------------------------------------------------------------
    elif method in ("dqc1_hadamard_trace", "swap_twirled_otoc"):
        if ham is None:
            raise ValueError(f"'{method}' requires 'hamiltonian'.")
        # Build single-copy target unitary M on n system qubits
        m_qc = QuantumCircuit(n, name="chaos_kernel_M")
        loc_sys = list(range(n))
        if params.correlation_type == "loschmidt_echo":
            h_pert = resolve_perturbed_hamiltonian(ham, params, endianness=endianness)
            qc_pert, _, _ = _build_fwd_and_bwd_qiskit(h_pert, time_expr, hp, leg_divisor=2)
            _, qc_u0_bwd, _ = _build_fwd_and_bwd_qiskit(ham, time_expr, hp, leg_divisor=2)
            m_qc.compose(qc_pert, qubits=loc_sys, inplace=True)
            m_qc.compose(qc_u0_bwd, qubits=loc_sys, inplace=True)
        else:
            w_pt, w_mat = resolve_local_unitary_observable(params.operator_w, n, default_wire=0, default_pauli="Z", endianness=endianness)
            v_pt, v_mat = resolve_local_unitary_observable(params.operator_v, n, default_wire=max(0, n - 1), default_pauli="X", endianness=endianness)
            qc_fwd, qc_bwd, _ = _build_fwd_and_bwd_qiskit(ham, time_expr, hp, leg_divisor=4 * params.otoc_order)
            for _ in range(params.otoc_order):
                _append_local_unitary_qiskit(m_qc, loc_sys, v_pt, v_mat)
                m_qc.compose(qc_fwd, qubits=loc_sys, inplace=True)
                _append_local_unitary_qiskit(m_qc, loc_sys, w_pt, w_mat)
                m_qc.compose(qc_bwd, qubits=loc_sys, inplace=True)
                _append_local_unitary_qiskit(m_qc, loc_sys, v_pt, v_mat, dagger=True)
                m_qc.compose(qc_fwd, qubits=loc_sys, inplace=True)
                _append_local_unitary_qiskit(m_qc, loc_sys, w_pt, w_mat, dagger=True)
                m_qc.compose(qc_bwd, qubits=loc_sys, inplace=True)

        if method == "dqc1_hadamard_trace":
            needs_bath = params.ensemble != "pure_state"
            th_extra = 0
            if params.is_thermal:
                th_probe = tqg.build_thermal_state_subroutine(ham, beta=params.beta, thermal_representation="purified", method=hp.thermal_prep_method)
                th_extra = th_probe.ir.num_ancilla_qubits
            probe_w = 0
            sys_wires = list(range(1, 1 + n))
            bath_wires = list(range(1 + n, 1 + 2 * n)) if needs_bath else []
            th_anc_wires = list(range(1 + (2 * n if needs_bath else n), 1 + (2 * n if needs_bath else n) + th_extra))
            qc = QuantumCircuit(1 + (2 * n if needs_bath else n) + th_extra, name=config.name)
            th_bits, th_subnorm = _prepare_ensemble_state_qiskit(qc, ham, params, hp, sys_wires, bath_wires, th_anc_wires)

            qc.h(probe_w)
            c_m = m_qc.to_gate(label="M_chaos").control(1)
            qc.append(c_m, [probe_w] + sys_wires)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_wires)
            disc_qs = tuple((sys_wires if params.register_mode == "dqc1_probe" else []) + bath_wires)
            ancilla_contract = AncillaContract(
                ancilla_qubits=tuple(th_anc_wires),
                post_select_state=th_bits if th_anc_wires else None,
                subnormalization=th_subnorm,
                discard_qubits=disc_qs,
            )
        else:
            # swap_twirled_otoc: measures |Tr(rho M)|^2 directly without phase ambiguity!
            probe_w = 0
            if params.ensemble == "pure_state":
                # Pure-state CSWAP overlap test between |psi_0>_{S1} and M|psi_0>_{S2} (zero controlled evolutions!)
                s1 = list(range(1, 1 + n))
                s2 = list(range(1 + n, 1 + 2 * n))
                qc = QuantumCircuit(1 + 2 * n, name=config.name)
                _prepare_ensemble_state_qiskit(qc, ham, params, hp, s1, [])
                _prepare_ensemble_state_qiskit(qc, ham, params, hp, s2, [])
                qc.compose(m_qc, qubits=s2, inplace=True)
                qc.h(probe_w)
                for w1, w2 in zip(s1, s2):
                    qc.cswap(probe_w, w1, w2)
                qc.h(probe_w)
                data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + s1)
                disc_qs = tuple((s1 if params.register_mode == "dqc1_probe" else []) + s2)
                ancilla_contract = AncillaContract(discard_qubits=disc_qs)
            else:
                # Doubled DQC1/thermal Hadamard test for M_{S1} \otimes M^\dagger_{S2}: Tr((rho \otimes rho)(M \otimes M^\dagger)) = |Tr(rho M)|^2
                s1 = list(range(1, 1 + n))
                b1 = list(range(1 + n, 1 + 2 * n))
                s2 = list(range(1 + 2 * n, 1 + 3 * n))
                b2 = list(range(1 + 3 * n, 1 + 4 * n))
                qc = QuantumCircuit(1 + 4 * n, name=config.name)
                _prepare_ensemble_state_qiskit(qc, ham, params, hp, s1, b1)
                _prepare_ensemble_state_qiskit(qc, ham, params, hp, s2, b2)
                qc.h(probe_w)
                qc.append(m_qc.to_gate(label="M").control(1), [probe_w] + s1)
                qc.append(m_qc.inverse().to_gate(label="M_dg").control(1), [probe_w] + s2)
                qc.h(probe_w)
                data_qs = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + s1)
                disc_qs = tuple((s1 if params.register_mode == "dqc1_probe" else []) + b1 + s2 + b2)
                ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:
        raise ValueError(f"Unsupported quantum chaos method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and n <= 8 and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_chaos_reference(
                params,
                hp,
                method=method,
                endianness=endianness,
                qpe_ancillas_used=qpe_m_used,
                brickwork_layers=bw_layers_used,
            )
        )

    if params.num_ctrl_qubits > 0:
        c_gate = qc.to_gate(label=config.name).control(
            num_ctrl_qubits=params.num_ctrl_qubits,
            ctrl_state=params.ctrl_state,
        )
        c_qc = QuantumCircuit(params.num_ctrl_qubits + qc.num_qubits, name=f"c_{config.name}")
        c_qc.append(c_gate, list(range(c_qc.num_qubits)))
        qc = c_qc
        data_qs = tuple(range(params.num_ctrl_qubits)) + tuple(q + params.num_ctrl_qubits for q in data_qs)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(q + params.num_ctrl_qubits for q in ancilla_contract.ancilla_qubits),
            post_select_state=ancilla_contract.post_select_state,
            subnormalization=ancilla_contract.subnormalization,
            discard_qubits=tuple(q + params.num_ctrl_qubits for q in ancilla_contract.discard_qubits),
        )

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
        metadata={
            "method": method,
            "correlation_type": params.correlation_type,
            "ensemble": params.ensemble,
        },
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
