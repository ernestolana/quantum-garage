"""Qiskit subroutine engine for Preparing Eigenstates and Thermal States.

Implements 10 unified, composable synthesis strategies grounded in the Quantum Algorithm Zoo:
1. ``qsvt_chebyshev``: Single-Ancilla QSVT / GQSP Chebyshev spectral bandpass & modified-Bessel Gibbs
   filtering on the Szegedy walk $W = (\\Pi_0 \\otimes I) U_H$ [Zoo #121, #307, #373, #380, #433, #491].
2. ``qite``: Zero-ancilla McLachlan Unitary Quantum Imaginary Time Evolution for eigenstates & purified/mixed
   Thermofield-Double Gibbs states [Motta et al., Nat. Phys. 2020, Zoo #533].
3. ``adiabatic``: Smooth-schedule ($s(u)$ linear, cubic, quintic, sinusoidal) Adiabatic State Preparation
   for ground states [Zoo #102, #231-#235] and Ge–Molnár–Cirac TFD parent Hamiltonians [Zoo #325].
4. ``qpe_projection``: Coherent Quantum Phase Estimation composing controlled ``HamiltonianSimulation``
   subroutines with exact bin alignment & post-selection / amplitude amplification [Aspuru-Guzik 2005, Zoo #102].
5. ``lcu_time_filter``: Ge–Tura–Cirac real-time Gaussian Fourier LCU eigenstate filter [Zoo #373] and
   imaginary-time Pauli-group LCU Gibbs block-encoding [Zoo #307].
6. ``oft_gibbs_sampler``: KMS-shifted Operator Fourier Transform Lindbladian Gibbs sampler & open-system
   master equation steady-state solver via minimal Stinespring dilation [Zoo #132, #282, #430, #457, #500, #619].
7. ``thermal_gradient_descent``: Zero-temperature strictly energy-decreasing local bath perturbation descent
   for local/global energy minima [Chen, Huang, Preskill & Zhou, Nat. Phys. 2025, Zoo #594].
8. ``mps_sequential``: Schön et al. right-canonical Matrix Product State $(1 + \\lceil\\log_2\\chi\\rceil)$-qubit
   sequential isometric staircase compiler with zero ancillas [Zoo #323-#328].
9. ``variational_free_energy``: Commuting-clique HVA Rayleigh/folded-spectrum VQE & Martyn–Swingle
   Product-Spectrum Helmholtz Free-Energy VQE (concrete BFGS or symbolic ``SymPy`` parameters).
10. ``exact_state``: Exact spectral / Thermofield-Double / steady-state Householder synthesis (plus
    ``compilation_mode="resource_only"`` scaling analytically to 10,000+ logical qubits).
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, PauliEvolutionGate, QFTGate, UnitaryGate
from qiskit.quantum_info import Statevector
from qiskit.synthesis import LieTrotter, SuzukiTrotter

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    _householder_state_unitary_big,
    adiabatic_schedule_value,
    build_ge_molnar_cirac_tfd_parent_hamiltonians,
    build_trial_state_gates,
    compute_exact_eigen_thermal_reference,
    compute_mps_staircase_unitaries,
    compute_qite_steps,
    compute_qsvt_chebyshev_laurent,
    optimize_variational_eigen_thermal,
    synthesize_stinespring_purification_from_lindblad,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    EigenThermalHyperparams,
    EigenThermalParams,
    estimate_adiabatic_steps,
    estimate_qpe_ancillas,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
    _append_controlled_pauli_string,
    _build_hermitian_block_encoding_and_walk,
    _householder_prep_gate,
    _pauli_poly_multiply,
    _split_identity,
)
from tqg.bridges.cross_language import _ir_param_to_qiskit, ir_to_qiskit, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit, build_unary_iteration_select_circuit
from tqg.core.gqsp import compute_gqsp_su2_gates
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, PauliTerm, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "preparing_eigenstates_and_thermal_states"


def _append_canonical_gate_list_qiskit(
    qc: QuantumCircuit,
    gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]],
) -> None:
    for name, qs, ps in gates:
        if name == "h":
            qc.h(qs[0])
        elif name == "x":
            qc.x(qs[0])
        elif name == "ry":
            qc.ry(float(ps[0]), qs[0])
        elif name == "rz":
            qc.rz(float(ps[0]), qs[0])
        elif name == "cx":
            qc.cx(qs[0], qs[1])
        else:
            raise ValueError(f"Unsupported canonical trial gate '{name}'.")


def _append_pauli_rot_qiskit(
    qc: QuantumCircuit,
    paulis: tuple[tuple[int, str], ...],
    theta: Any,
) -> None:
    """Append $\\exp(-i \\theta P)$ using elementary Clifford basis conjugations + CNOT ladder + ``rz(2*theta)``."""
    if not paulis:
        qc.global_phase = qc.global_phase - theta
        return
    for q, sym in paulis:
        if sym == "X":
            qc.h(q)
        elif sym == "Y":
            qc.sdg(q)
            qc.h(q)
    for idx in range(len(paulis) - 1):
        qc.cx(paulis[idx][0], paulis[idx + 1][0])
    qc.rz(2.0 * theta, paulis[-1][0])
    for idx in reversed(range(len(paulis) - 1)):
        qc.cx(paulis[idx][0], paulis[idx + 1][0])
    for q, sym in reversed(paulis):
        if sym == "X":
            qc.h(q)
        elif sym == "Y":
            qc.h(q)
            qc.s(q)


def _compute_post_select_subnorm_qiskit(
    qc: QuantumCircuit,
    anc_wires: tuple[int, ...],
    post_bits: str,
    fallback_subnorm: float,
) -> tuple[float, float]:
    """Evaluate exact post-selection probability on $|0\\rangle^{\\otimes N}$ for $N \\le 12$ so
    ``subnormalization = 1 / sqrt(p_succ)`` normalizes the projected state and powers exact BHMT ``.amplify()``.
    """
    n_tot = qc.num_qubits
    if not anc_wires or n_tot > 12:
        p_fb = 1.0 / max(fallback_subnorm * fallback_subnorm, 1e-30)
        return fallback_subnorm, p_fb

    sv_little = Statevector.from_int(0, 1 << n_tot).evolve(qc).data
    sv_big = permute_endianness(sv_little, n_tot)
    tensor = sv_big.reshape([2] * n_tot)
    other = [q for q in range(n_tot) if q not in set(anc_wires)]
    reordered = np.transpose(tensor, list(anc_wires) + other)
    idx = tuple(int(c) for c in post_bits) + (slice(None),) * len(other)
    proj = reordered[idx]
    p_succ = float(np.sum(np.abs(proj) ** 2))
    subnorm = 1.0 / math.sqrt(max(p_succ, 1e-30))
    return subnorm, p_succ


def _build_qsvt_eigen_thermal_qiskit(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
) -> tuple[QuantumCircuit, tuple[int, ...], AncillaContract, dict[str, Any]]:
    n = ham.num_qubits
    id_coeff, h_tl = _split_identity(ham)
    _, raw_walk_qc, alpha, m_block, work_wires = _build_hermitian_block_encoding_and_walk(
        h_tl,
        prep_strategy=hp.prep_strategy,
        select_strategy=hp.select_strategy,
    )
    walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
    m_walk_anc = walk_qc.num_qubits - n

    laurent, scale, deg, qsvt_info = compute_qsvt_chebyshev_laurent(h_tl, id_coeff, alpha, params, hp)
    r_gates = compute_gqsp_su2_gates(laurent)

    walk_gate = walk_qc.to_gate(label="W")
    walk_inv_gate = walk_qc.inverse().to_gate(label="W_dg")
    c1_walk = walk_gate.control(1)

    if params.is_thermal:
        # Wires: 0..n-1 (sys A), n..2n-1 (bath B), 2n..2n+m_walk_anc-1 (walk anc), last (GQSP anc)
        gqsp_wire = 2 * n + m_walk_anc
        total_qubits = gqsp_wire + 1
        qc = QuantumCircuit(total_qubits, name="qsvt_gibbs")
        for q in range(n):
            qc.h(q)
            qc.cx(q, q + n)
        walk_wires = list(range(n)) + list(range(2 * n, 2 * n + m_walk_anc))
        anc_all = tuple(range(2 * n, total_qubits))
        data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
        discard_qs = tuple(range(n, 2 * n)) if params.thermal_representation == "mixed" else ()
    else:
        gqsp_wire = n + m_walk_anc
        total_qubits = gqsp_wire + 1
        qc = QuantumCircuit(total_qubits, name="qsvt_eigenstate")
        trial_gates, _ = build_trial_state_gates(
            ham,
            params.trial_state,
            eigenstate_index=params.eigenstate_index,
            target_energy=params.target_energy,
        )
        _append_canonical_gate_list_qiskit(qc, trial_gates)
        walk_wires = list(range(n + m_walk_anc))
        anc_all = tuple(range(n, total_qubits))
        data_qs = tuple(range(n))
        discard_qs = ()

    for _ in range(deg):
        qc.append(walk_inv_gate, walk_wires)
    qc.append(UnitaryGate(r_gates[0], label="R_0"), [gqsp_wire])
    for idx, r_m in enumerate(r_gates[1:], start=1):
        qc.x(gqsp_wire)
        qc.append(c1_walk, [gqsp_wire] + walk_wires)
        qc.x(gqsp_wire)
        qc.append(UnitaryGate(r_m, label=f"R_{idx}"), [gqsp_wire])

    post_bits = "0" * len(anc_all)
    subnorm, p_succ = _compute_post_select_subnorm_qiskit(qc, anc_all, post_bits, 1.0 / max(scale, 1e-12))
    contract = AncillaContract(
        ancilla_qubits=anc_all,
        post_select_state=post_bits,
        subnormalization=subnorm,
        discard_qubits=discard_qs,
    )
    qsvt_info.update(
        {
            "block_encoding_alpha": alpha,
            "block_ancilla_qubits": m_block,
            "unary_work_qubits": len(work_wires),
            "qsvt_ancilla_qubits": 1,
            "expected_success_probability": p_succ,
        }
    )
    return qc, data_qs, contract, qsvt_info


def _build_qpe_projection_qiskit(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
) -> tuple[QuantumCircuit, tuple[int, ...], AncillaContract, dict[str, Any]]:
    import tqg

    if params.is_thermal or params.is_steady_state:
        raise ValueError("qpe_projection prepares pure Hamiltonian eigenstates; use 'qsvt_chebyshev', 'qite', or 'oft_gibbs_sampler' for thermal/steady states.")

    n = ham.num_qubits
    if n <= 10:
        evals = np.linalg.eigvalsh(ham.to_matrix("big"))
        e_min, e_max = float(evals[0]), float(evals[-1])
        k_idx = (
            int(np.argmin(np.abs(evals - float(params.target_energy))))
            if params.target_energy is not None
            else min(params.eigenstate_index, len(evals) - 1)
        )
        e_star = float(evals[k_idx])
        other = [abs(float(ev) - e_star) for ev in evals if abs(float(ev) - e_star) > 1e-8]
        gap = min(other) if other else 0.5
    else:
        e_min, e_max = -ham.one_norm, ham.one_norm
        e_star = float(params.target_energy) if params.target_energy is not None else e_min
        gap = float(params.spectral_gap) if params.spectral_gap is not None else 0.5

    span = max(1.35 * (e_max - e_min), 1.0)
    m_pe = hp.qpe_ancillas or estimate_qpe_ancillas(span, gap, hp.error_budget)
    n_bins = 1 << m_pe
    delta_e = span / n_bins
    target_bin = max(1, min(n_bins - 2, int(round((e_star - e_min) / max(delta_e, 1e-12))) + 1))
    e_low = e_star - target_bin * delta_e
    t0 = -2.0 * math.pi / (n_bins * delta_e)

    # Shift H -> H - E_low I so eigenvalue E_* produces phase exp(-i (E_* - E_low) t0) = exp(+2pi i * target_bin / 2^m)
    shifted_terms = list(ham.terms) + [PauliTerm(num_qubits=n, paulis=(), coeff=-e_low)]
    ham_shifted = PauliHamiltonian(num_qubits=n, terms=shifted_terms, label=f"{ham.label}_qpe").simplify()

    # Allocate system wires 0..n-1, phase wires n..n+m_pe-1 (wire n = MSB in big-endian!)
    pe_wires = list(range(n, n + m_pe))
    sys_wires = list(range(n))

    trial_gates, _ = build_trial_state_gates(
        ham,
        params.trial_state,
        eigenstate_index=params.eigenstate_index,
        target_energy=params.target_energy,
    )
    qc = QuantumCircuit(n + m_pe, name="qpe_eigenstate_proj")
    _append_canonical_gate_list_qiskit(qc, trial_gates)
    for w in pe_wires:
        qc.h(w)

    for bit_idx in range(m_pe):
        power = 1 << (m_pe - 1 - bit_idx)
        ctrl_wire = pe_wires[bit_idx]
        c_sub = tqg.build_hamiltonian_subroutine(
            ham_shifted,
            time=power * t0,
            method=hp.hamiltonian_sim_method,
            suzuki_order=hp.suzuki_order,
            error_budget=min(1e-5, 0.25 * hp.error_budget),
            num_ctrl_qubits=1,
        )
        c_qc = c_sub.to_qiskit_circuit()
        qc.compose(c_qc, qubits=[ctrl_wire] + sys_wires, inplace=True)

    # Big-endian inverse QFT: reverse wire list so pe_wires[0] acts as Qiskit's MSB
    qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_wires)))

    target_bits = format(target_bin, f"0{m_pe}b")
    anc_tuple = tuple(pe_wires)
    subnorm, p_succ = _compute_post_select_subnorm_qiskit(qc, anc_tuple, target_bits, 2.0)
    contract = AncillaContract(
        ancilla_qubits=anc_tuple,
        post_select_state=target_bits,
        subnormalization=subnorm,
    )
    info = {
        "qpe_ancillas": m_pe,
        "target_phase_bin": target_bin,
        "target_phase_bits": target_bits,
        "unit_time_t0": t0,
        "expected_success_probability": p_succ,
    }
    return qc, tuple(sys_wires), contract, info


def _build_lcu_filter_qiskit(
    ham: PauliHamiltonian,
    params: EigenThermalParams,
    hp: EigenThermalHyperparams,
) -> tuple[QuantumCircuit, tuple[int, ...], AncillaContract, dict[str, Any]]:
    import tqg

    n = ham.num_qubits
    if params.is_thermal:
        # Imaginary-Time Boltzmann Taylor Pauli-Group LCU on |Phi+>^{\otimes n}_{AB} [Chowdhury & Somma #307]
        _, h_tl = _split_identity(ham)
        tau = 0.5 * float(params.beta)
        x_norm = h_tl.one_norm * abs(tau)
        k_order = hp.polynomial_degree or max(
            2,
            next(
                (k for k in range(2, 14) if ((x_norm ** (k + 1)) / math.factorial(k + 1)) * math.exp(x_norm) <= hp.error_budget),
                12,
            ),
        )
        h_map: dict[tuple[tuple[int, str], ...], complex] = {t.paulis: complex(t.coeff) for t in h_tl.terms}
        poly: dict[tuple[tuple[int, str], ...], complex] = {(): 1.0 + 0.0j}
        h_pow: dict[tuple[tuple[int, str], ...], complex] = {(): 1.0 + 0.0j}
        for k in range(1, k_order + 1):
            h_pow = _pauli_poly_multiply(h_pow, h_map)
            fac = ((-tau) ** k) / math.factorial(k)
            for pk, cv in h_pow.items():
                poly[pk] = poly.get(pk, 0.0j) + fac * cv

        items = [(k, v) for k, v in poly.items() if abs(v) > 1e-14] or [((), 1.0 + 0.0j)]
        m_anc = max(1, math.ceil(math.log2(max(2, len(items)))))
        dim_anc = 1 << m_anc
        gammas = np.zeros(dim_anc, dtype=float)
        phases = np.ones(dim_anc, dtype=complex)
        for idx, (_, c_val) in enumerate(items):
            gammas[idx] = abs(c_val)
            phases[idx] = c_val / abs(c_val)
        lcu_norm = float(np.sum(gammas))
        amps = np.sqrt(gammas / max(lcu_norm, 1e-30))

        w_elbow = max(0, m_anc - 1) if hp.select_strategy == "unary_iteration" else 0
        total_q = 2 * n + m_anc + w_elbow
        qc = QuantumCircuit(total_q, name="lcu_gibbs")
        for q in range(n):
            qc.h(q)
            qc.cx(q, q + n)

        anc_wires = list(range(2 * n, 2 * n + m_anc))
        all_anc = tuple(range(2 * n, total_q))
        if hp.prep_strategy == "mottonen":
            prep_qc = build_mottonen_prep_circuit(amps, name="PREP_Gibbs")
            qc.compose(prep_qc, qubits=anc_wires, inplace=True)
        else:
            prep_g = _householder_prep_gate(amps, label="PREP_Gibbs")
            qc.append(prep_g, anc_wires)

        qc.append(DiagonalGate(phases.tolist()), anc_wires)
        if hp.select_strategy == "unary_iteration":
            sel_qc, _ = build_unary_iteration_select_circuit(n, m_anc, [pt for pt, _ in items])
            qc.compose(sel_qc, qubits=list(range(n)) + list(all_anc), inplace=True)
        else:
            for idx, (pt, _) in enumerate(items):
                _append_controlled_pauli_string(qc, anc_wires, idx, pt, list(range(n)))

        if hp.prep_strategy == "mottonen":
            qc.compose(prep_qc.inverse(), qubits=anc_wires, inplace=True)
        else:
            qc.append(prep_g.inverse(), anc_wires)

        post_bits = "0" * len(all_anc)
        subnorm, p_succ = _compute_post_select_subnorm_qiskit(qc, all_anc, post_bits, lcu_norm)
        data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
        discard_qs = tuple(range(n, 2 * n)) if params.thermal_representation == "mixed" else ()
        contract = AncillaContract(
            ancilla_qubits=all_anc,
            post_select_state=post_bits,
            subnormalization=subnorm,
            discard_qubits=discard_qs,
        )
        return qc, data_qs, contract, {"lcu_mode": "imaginary_time_gibbs", "taylor_order": k_order, "lcu_terms": len(items), "expected_success_probability": p_succ}

    # Ge, Tura & Cirac [373] Real-Time Gaussian Fourier LCU Filter: sum_{j=-M}^M w_j e^{+i E_* t_j} e^{-i H t_j}
    if n <= 10:
        evals = np.linalg.eigvalsh(ham.to_matrix("big"))
        k_idx = (
            int(np.argmin(np.abs(evals - float(params.target_energy))))
            if params.target_energy is not None
            else min(params.eigenstate_index, len(evals) - 1)
        )
        e_star = float(evals[k_idx])
        other = [abs(float(ev) - e_star) for ev in evals if abs(float(ev) - e_star) > 1e-8]
        gap = min(other) if other else 0.5
        span = max(float(evals[-1] - evals[0]), 1.0)
    else:
        e_star = float(params.target_energy) if params.target_energy is not None else -ham.one_norm
        gap = float(params.spectral_gap) if params.spectral_gap is not None else 0.5
        span = max(2.0 * ham.one_norm, 1.0)

    half_pts = (hp.lcu_grid_points // 2) if hp.lcu_grid_points else 7
    half_pts = max(3, int(half_pts))
    num_pts = 2 * half_pts + 1
    m_anc = max(1, math.ceil(math.log2(num_pts)))
    dim_anc = 1 << m_anc

    sigma_e = max(0.05, gap / math.sqrt(2.0 * math.log(max(4.0, 2.0 / hp.error_budget))))
    dt = min(math.pi / max(span, 1.0), 0.85 / max(sigma_e * math.sqrt(half_pts), 0.25))
    t_vals = [j * dt for j in range(-half_pts, half_pts + 1)]
    weights = np.zeros(dim_anc, dtype=float)
    phases = np.ones(dim_anc, dtype=complex)
    for idx, tj in enumerate(t_vals):
        w_j = math.exp(-0.5 * (sigma_e * tj) ** 2)
        weights[idx] = w_j
        phases[idx] = np.exp(1.0j * e_star * tj)

    w_sum = float(np.sum(weights))
    amps = np.sqrt(weights / max(w_sum, 1e-30))

    qc = QuantumCircuit(n + m_anc, name="lcu_time_filter")
    sys_wires = list(range(n))
    anc_wires = list(range(n, n + m_anc))

    trial_gates, _ = build_trial_state_gates(
        ham,
        params.trial_state,
        eigenstate_index=params.eigenstate_index,
        target_energy=params.target_energy,
    )
    _append_canonical_gate_list_qiskit(qc, trial_gates)

    if hp.prep_strategy == "mottonen":
        prep_qc = build_mottonen_prep_circuit(amps, name="PREP_TimeLCU")
        qc.compose(prep_qc, qubits=anc_wires, inplace=True)
    else:
        prep_g = _householder_prep_gate(amps, label="PREP_TimeLCU")
        qc.append(prep_g, anc_wires)

    qc.append(DiagonalGate(phases.tolist()), anc_wires)

    # Binary time factorization of t_idx = (-half_pts + idx) * dt = -half_pts * dt + sum_b 2^b * bit_b(idx) * dt:
    # Replaces (2*half_pts + 1) multi-controlled circuits with 1 uncontrolled + m_anc SINGLY-controlled circuits!
    base_shift_sub = tqg.build_hamiltonian_subroutine(
        ham,
        time=-half_pts * dt,
        method=hp.hamiltonian_sim_method,
        suzuki_order=hp.suzuki_order,
        error_budget=min(1e-5, 0.25 * hp.error_budget),
    )
    qc.compose(base_shift_sub.to_qiskit_circuit(), qubits=sys_wires, inplace=True)

    for b in range(m_anc):
        c_sub = tqg.build_hamiltonian_subroutine(
            ham,
            time=(1 << b) * dt,
            method=hp.hamiltonian_sim_method,
            suzuki_order=hp.suzuki_order,
            error_budget=min(1e-5, 0.25 * hp.error_budget),
            num_ctrl_qubits=1,
        )
        qc.compose(c_sub.to_qiskit_circuit(), qubits=[anc_wires[b]] + sys_wires, inplace=True)

    if hp.prep_strategy == "mottonen":
        qc.compose(prep_qc.inverse(), qubits=anc_wires, inplace=True)
    else:
        qc.append(prep_g.inverse(), anc_wires)

    anc_tuple = tuple(anc_wires)
    post_bits = "0" * m_anc
    subnorm, p_succ = _compute_post_select_subnorm_qiskit(qc, anc_tuple, post_bits, w_sum)
    contract = AncillaContract(
        ancilla_qubits=anc_tuple,
        post_select_state=post_bits,
        subnormalization=subnorm,
    )
    return qc, tuple(sys_wires), contract, {"lcu_mode": "ge_tura_cirac_fourier_gaussian", "time_grid_points": num_pts, "dt": dt, "expected_success_probability": p_succ}


def compile_qiskit_eigenstates_and_thermal(config: TQGConfig) -> CompiledSubroutine:
    """Compile a Qiskit subroutine for Preparing Eigenstates and Thermal States."""
    params = EigenThermalParams.from_dict(config.parameters)
    hp = EigenThermalHyperparams.from_dict(config.hyperparameters)
    endianness = config.language.endianness

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_eigenstate_thermal_resources

        ham_re = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
        report = estimate_eigenstate_thermal_resources(
            ham_re,
            state_type=params.state_type,
            beta=float(params.beta) if isinstance(params.beta, (int, float)) else 1.0,
            spectral_gap=params.spectral_gap or 0.5,
            method="qsvt_chebyshev" if hp.method == "auto" else hp.method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=report.total_logical_qubits,
            data_qubits=tuple(range(report.logical_data_qubits)),
            ancilla_contract=AncillaContract(
                ancilla_qubits=tuple(range(report.logical_data_qubits, total := report.total_logical_qubits))
            ),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": report.to_dict()},
        )
        _ = total
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qiskit",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": report.to_dict()},
        )

    ham = PauliHamiltonian.from_any(params.hamiltonian, endianness=endianness)
    n = ham.num_qubits
    method = hp.method
    if method == "auto":
        if params.is_steady_state:
            method = "oft_gibbs_sampler"
        elif hp.symbolic_parameters:
            method = "variational_free_energy"
        elif hp.allow_ancillas and n <= 3 and hp.error_budget <= 1e-4:
            method = "qsvt_chebyshev"
        else:
            method = "qite"

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "state_type": params.state_type,
        "num_system_qubits": n,
        "one_norm": ham.one_norm,
    }
    ancilla_contract = AncillaContract()
    data_qs: tuple[int, ...] = tuple(range(n))

    if method == "qsvt_chebyshev":
        qc, data_qs, ancilla_contract, info = _build_qsvt_eigen_thermal_qiskit(ham, params, hp)
        diagnostics.update(info)

    elif method == "qite":
        tot_q, init_gates, step_rots, qite_diag = compute_qite_steps(ham, params, hp)
        qc = QuantumCircuit(tot_q, name=config.name)
        _append_canonical_gate_list_qiskit(qc, init_gates)
        for rots in step_rots:
            for p_tup, theta in rots:
                _append_pauli_rot_qiskit(qc, p_tup, theta)
        if params.is_thermal:
            if params.thermal_representation == "mixed":
                data_qs = tuple(range(n))
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
            else:
                data_qs = tuple(range(2 * n))
        diagnostics.update(qite_diag)

    elif method == "adiabatic":
        if params.is_thermal:
            h0, h1 = build_ge_molnar_cirac_tfd_parent_hamiltonians(ham, float(params.beta))
            n_tot = 2 * n
            qc = QuantumCircuit(n_tot, name=config.name)
            for q in range(n):
                qc.h(q)
                qc.cx(q, q + n)
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            n_tot = n
            if params.initial_hamiltonian is not None:
                h0 = PauliHamiltonian.from_any(params.initial_hamiltonian, endianness=endianness)
                evals0, evecs0 = np.linalg.eigh(h0.to_matrix("big"))
                _ = evals0
                u0_big = _householder_state_unitary_big(evecs0[:, 0])
                qc = QuantumCircuit(n_tot, name=config.name)
                qc.append(UnitaryGate(permute_endianness(u0_big, n_tot), label="Prep_H0"), list(range(n_tot)))
            else:
                # Standard transverse mixer H_0 = -sum_q X_q with ground state |+>^{\otimes n}
                h0 = PauliHamiltonian.from_sparse_terms(n, [("X", [q], -1.0) for q in range(n)], label="Mixer_X")
                qc = QuantumCircuit(n_tot, name=config.name)
                for q in range(n_tot):
                    qc.h(q)
            h1 = ham

        gap_hint = params.spectral_gap or 0.5
        est_t, est_steps = estimate_adiabatic_steps(h1, gap_hint, hp.error_budget, schedule=hp.adiabatic_schedule)
        t_adiab = float(hp.adiabatic_time) if hp.adiabatic_time is not None else est_t
        steps = int(hp.adiabatic_steps) if hp.adiabatic_steps is not None else est_steps
        dt = t_adiab / max(1, steps)

        for s_idx in range(steps):
            u_mid = (s_idx + 0.5) / steps
            s_val = adiabatic_schedule_value(u_mid, hp.adiabatic_schedule)
            h_inst = ((1.0 - s_val) * h0 + s_val * h1).simplify()
            id_c, h_tl = _split_identity(h_inst)
            qc.global_phase += -id_c * dt
            if h_tl.terms:
                synth = LieTrotter(reps=1) if hp.suzuki_order == 1 else SuzukiTrotter(order=hp.suzuki_order, reps=1)
                qc.append(PauliEvolutionGate(h_tl.to_qiskit(), time=dt, synthesis=synth), list(range(n_tot)))

        diagnostics.update(
            {
                "adiabatic_time": t_adiab,
                "adiabatic_steps": steps,
                "adiabatic_schedule": hp.adiabatic_schedule,
            }
        )

    elif method == "qpe_projection":
        qc, data_qs, ancilla_contract, qpe_info = _build_qpe_projection_qiskit(ham, params, hp)
        diagnostics.update(qpe_info)

    elif method == "lcu_time_filter":
        qc, data_qs, ancilla_contract, lcu_info = _build_lcu_filter_qiskit(ham, params, hp)
        diagnostics.update(lcu_info)

    elif method in ("oft_gibbs_sampler", "thermal_gradient_descent"):
        is_tgd = method == "thermal_gradient_descent"
        u_big, m_env, oft_info = synthesize_stinespring_purification_from_lindblad(
            ham,
            params,
            hp,
            thermal_gradient_descent=is_tgd,
        )
        n_tot = n + m_env
        u_little = permute_endianness(u_big, n_tot)
        qc = QuantumCircuit(n_tot, name=config.name)
        qc.append(UnitaryGate(u_little, label="Stinespring_OFT"), list(range(n_tot)))
        data_qs = tuple(range(n))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, n_tot)))
        diagnostics.update(oft_info)

    elif method == "mps_sequential":
        ref_tmp = compute_exact_eigen_thermal_reference(ham, params, endianness="big")
        if params.is_thermal:
            # Build purified TFD on 2n qubits and compile via Schön et al. [323] staircase
            evals, evecs = np.linalg.eigh(ham.to_matrix("big"))
            boltz = np.exp(-float(params.beta) * (evals - evals[0]))
            sqrt_p = np.sqrt(boltz / np.sum(boltz))
            sqrt_rho = (evecs * sqrt_p[None, :]) @ evecs.conj().T
            target_psi_big = sqrt_rho.reshape(1 << (2 * n))
            n_tot = 2 * n
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            target_psi_big = np.asarray(ref_tmp["exact_reference_statevector"], dtype=complex)
            n_tot = n
            data_qs = tuple(range(n))

        staircase, max_bond = compute_mps_staircase_unitaries(
            target_psi_big,
            num_qubits=n_tot,
            max_bond_dim=hp.mps_bond_dim,
        )
        qc = QuantumCircuit(n_tot, name=config.name)
        for step_i, (wires, u_step_big) in enumerate(staircase):
            u_step_little = permute_endianness(u_step_big, len(wires))
            qc.append(UnitaryGate(u_step_little, label=f"MPS_{step_i}"), list(wires))
        diagnostics.update({"mps_max_bond_dim_used": max_bond, "mps_staircase_gates": len(staircase)})

    elif method == "variational_free_energy":
        num_layers, phis_opt, thetas_opt, init_gates, var_info = optimize_variational_eigen_thermal(ham, params, hp)
        param_table: dict[str, Any] = {}
        if params.is_thermal:
            n_tot = 2 * n
            qc = QuantumCircuit(n_tot, name=config.name)
            ph0 = _ir_param_to_qiskit(sp.Symbol("phi_0", real=True), param_table) if hp.symbolic_parameters else float(phis_opt[0])  # type: ignore[index]
            qc.ry(ph0, 0)
            for q in range(1, n):
                ph_a = _ir_param_to_qiskit(sp.Symbol(f"phi_{2*q - 1}", real=True), param_table) if hp.symbolic_parameters else float(phis_opt[2 * q - 1])  # type: ignore[index]
                ph_c = _ir_param_to_qiskit(sp.Symbol(f"phi_{2*q}", real=True), param_table) if hp.symbolic_parameters else float(phis_opt[2 * q])  # type: ignore[index]
                qc.ry(ph_a, q)
                qc.cry(ph_c, q - 1, q)
            for q in range(n):
                qc.cx(q, q + n)
            data_qs = tuple(range(n)) if params.thermal_representation == "mixed" else tuple(range(2 * n))
            if params.thermal_representation == "mixed":
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            n_tot = n
            qc = QuantumCircuit(n_tot, name=config.name)
            _append_canonical_gate_list_qiskit(qc, init_gates)
            data_qs = tuple(range(n))

        idx = 0
        for q in range(n):
            th_y: Any = _ir_param_to_qiskit(sp.Symbol(f"theta_{idx}", real=True), param_table) if hp.symbolic_parameters else float(thetas_opt[idx])
            th_z: Any = _ir_param_to_qiskit(sp.Symbol(f"theta_{idx+1}", real=True), param_table) if hp.symbolic_parameters else float(thetas_opt[idx + 1])
            qc.ry(th_y, q)
            qc.rz(th_z, q)
            idx += 2
        for _ in range(num_layers):
            for q in range(n - 1):
                qc.cx(q, q + 1)
            for q in range(n):
                th_y = _ir_param_to_qiskit(sp.Symbol(f"theta_{idx}", real=True), param_table) if hp.symbolic_parameters else float(thetas_opt[idx])
                th_z = _ir_param_to_qiskit(sp.Symbol(f"theta_{idx+1}", real=True), param_table) if hp.symbolic_parameters else float(thetas_opt[idx + 1])
                qc.ry(th_y, q)
                qc.rz(th_z, q)
                idx += 2
        diagnostics.update(var_info)

    elif method == "exact_state":
        ref_ex = compute_exact_eigen_thermal_reference(ham, params, endianness="big")
        if params.is_thermal or params.is_steady_state:
            if params.is_thermal and params.thermal_representation == "purified":
                psi_tfd = np.asarray(ref_ex["exact_reference_statevector"], dtype=complex)
                u_big = _householder_state_unitary_big(psi_tfd)
                qc = QuantumCircuit(2 * n, name=config.name)
                qc.append(UnitaryGate(permute_endianness(u_big, 2 * n), label="Exact_TFD"), list(range(2 * n)))
                data_qs = tuple(range(2 * n))
            else:
                rho_big = np.asarray(ref_ex["exact_reference_density_matrix"], dtype=complex)
                evals_r, evecs_r = np.linalg.eigh(0.5 * (rho_big + rho_big.conj().T))
                probs_r = np.maximum(0.0, evals_r)
                probs_r = probs_r / max(float(np.sum(probs_r)), 1e-30)
                sqrt_rho = (evecs_r * np.sqrt(probs_r)[None, :]) @ evecs_r.conj().T
                psi_pur = sqrt_rho.reshape(1 << (2 * n))
                u_big = _householder_state_unitary_big(psi_pur)
                qc = QuantumCircuit(2 * n, name=config.name)
                qc.append(UnitaryGate(permute_endianness(u_big, 2 * n), label="Exact_Purified"), list(range(2 * n)))
                data_qs = tuple(range(n))
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, 2 * n)))
        else:
            psi_eig = np.asarray(ref_ex["exact_reference_statevector"], dtype=complex)
            u_big = _householder_state_unitary_big(psi_eig)
            qc = QuantumCircuit(n, name=config.name)
            qc.append(UnitaryGate(permute_endianness(u_big, n), label="Exact_Eigenstate"), list(range(n)))
            data_qs = tuple(range(n))
    else:
        raise ValueError(f"Unsupported eigenstate/thermal method '{method}'.")

    if hp.compute_exact_reference and not hp.symbolic_parameters and n <= 10 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_eigen_thermal_reference(ham, params, endianness=endianness))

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
            "state_type": params.state_type,
            "state_preparation": (params.trial_state not in (None, False, "none")),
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
