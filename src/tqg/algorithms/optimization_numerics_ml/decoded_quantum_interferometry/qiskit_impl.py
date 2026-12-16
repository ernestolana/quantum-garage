r"""Native Qiskit synthesis engine for *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`).

Implements 10 composable quantum Fourier-decoding, Reed–Solomon OPI, Koetter–Vardy soft
decoding, Tanner-graph Belief Propagation, Hermitian Algebraic-Geometry, MaxCut cycle,
Hamiltonian Pauli Gibbs, Yamakawa–Zhandry full-rank, Grover-QAE, and Jacobi
interferometric strategies grounded in the Quantum Algorithm Zoo entry and its cited
references:
1. ``dqi_max_xorsat_qft``: Jordan et al. `[453]` (*Nature* 2025, `arXiv:2408.08292`)
   binary Max-XORSAT DQI via Krawtchouk/Jacobi Dicke shells, reversible `CNOT` syndrome
   encoding, syndrome lookup uncomputation, and $H^{\otimes n}$ (`QFT_2`).
2. ``dqi_reed_solomon_opi``: Jordan et al. `[453]` Optimal Polynomial Intersection (`OPI`)
   and Max-LINSAT over $\mathbb{F}_p$ via Berlekamp–Welch bounded-distance syndrome
   decoding and modular $\mathrm{QFT}_p^{\otimes n}$.
3. ``chailloux_tillich_soft_decoder_dqi``: Chailloux & Tillich `[534]` (*STOC* 2025,
   `arXiv:2411.12553`) & Quantum Decoding Problem `[548, 549, 550, 551]` soft-decision
   Koetter–Vardy / Johnson-radius Reed–Solomon decoding beyond $\lfloor(d^\perp-1)/2\rfloor$.
4. ``dqi_ldpc_belief_propagation``: Jordan et al. `[453]` sparse LDPC Max-$k$-XORSAT
   decoded via iterative sum-product Tanner-graph Belief Propagation.
5. ``gu_jordan_algebraic_geometry_dqi``: Gu & Jordan `[547]` (`arXiv:2510.06603`)
   Hermitian curve $\mathcal{H}_q(\mathbb{F}_{q^2})$ Algebraic-Geometry `HOPI`.
6. ``parekh_maxcut_cycle_dqi``: Parekh `[545]` (`arXiv:2509.19966`) graph MaxCut via
   cycle-space syndrome decoding ($d^\perp = \mathrm{girth}(G)$).
7. ``hamiltonian_dqi_pauli_gibbs``: Schmidhuber et al. `[546]` (`arXiv:2510.07913`) &
   Planted Inference `[454]` Hamiltonian DQI (`HDQI`) preparing quantum Gibbs / low-energy
   states of non-commuting signed Pauli Hamiltonians via Choi–Bell symplectic decoding.
8. ``yamakawa_zhandry_full_rank_dqi``: Yamakawa & Zhandry `[455]` (*JACM* 2024) planted
   full-satisfaction ($\ell \ge m(1 - r/p)$) DQI regime.
9. ``coherent_qae_dqi_satisfaction``: Brassard–Høyer–Mosca–Tapp `[18]` coherent Grover
   Quantum Amplitude Estimation of the DQI constraint satisfaction fraction.
10. ``semiclassical_dqi_jacobi_interferometer``: Compact 2-qubit zero-Toffoli `{H, CX, RZ}`
    differentiable Krawtchouk/Jacobi interferometer across all 4 SDKs.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import QFTGate, UCRYGate, UnitaryGate

from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.common import (
    build_dqi_jacobi_matrix,
    build_syndrome_decoder_lookup,
    compute_exact_dqi_reference,
    evaluate_dqi_instance_exact,
    evaluate_dqi_semicircle_law,
    evaluate_hamiltonian_dqi_pauli_exact,
    tapered_qpe_window_weights,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
    ALGO_SLUG,
    DecodedQuantumInterferometryHyperparams,
    DecodedQuantumInterferometryParams,
    estimate_decoded_quantum_interferometry_complexity_profile,
    resolve_decoded_quantum_interferometry_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


def _sympy_to_qiskit_param(expr: Any, sym_cache: dict[str, Parameter]) -> Any:
    if isinstance(expr, (int, float, np.number)):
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
        raise ValueError(f"Non-polynomial SymPy expression '{expr}' cannot be lowered into Qiskit ParameterExpression.")

    return _conv(sp.expand(expr))


def _append_walsh_diagonal_phases_qiskit(
    qc: QuantumCircuit,
    phases_be: np.ndarray,
    wires_be: Sequence[int],
) -> None:
    r"""Apply $\mathrm{diag}(e^{i \phi_0}, \dots, e^{i \phi_{2^Q - 1}})$ on big-endian ``wires_be``
    using pure `{rz, cx}` parity ladders and exact `qc.global_phase` (zero `UnitaryGate` overhead).
    """
    arr = np.asarray(phases_be, dtype=float).reshape(-1)
    dim = arr.shape[0]
    n_q = len(wires_be)
    if np.max(np.abs(arr)) <= 1e-14:
        return
    coeffs = arr.copy()
    step = 1
    while step < dim:
        for i in range(0, dim, step * 2):
            u = coeffs[i : i + step].copy()
            v = coeffs[i + step : i + 2 * step].copy()
            coeffs[i : i + step] = u + v
            coeffs[i + step : i + 2 * step] = u - v
        step *= 2
    coeffs /= float(dim)

    qc.global_phase += float(coeffs[0])
    for mask in range(1, dim):
        c_val = float(coeffs[mask])
        if abs(c_val) <= 1e-14:
            continue
        act = [wires_be[b] for b in range(n_q) if ((mask >> (n_q - 1 - b)) & 1)]
        tq = act[-1]
        for ctrl_q in act[:-1]:
            qc.cx(ctrl_q, tq)
        qc.rz(-2.0 * c_val, tq)
        for ctrl_q in reversed(act[:-1]):
            qc.cx(ctrl_q, tq)


def _append_complex_state_prep_qiskit(
    qc: QuantumCircuit,
    amps_be: np.ndarray,
    wires_be: Sequence[int],
    *,
    name: str = "DQI_StatePrep",
) -> None:
    """Prepare unit-norm complex vector ``amps_be`` in big-endian order on ``wires_be``
    using Möttönen Gray-code `{ry, cx}` magnitudes + Walsh–Hadamard `{rz, cx}` phases.
    """
    vec = np.asarray(amps_be, dtype=np.complex128).reshape(-1)
    norm_v = float(np.linalg.norm(vec))
    if norm_v <= 1e-15:
        return
    vec = vec / norm_v
    mags = np.abs(vec)
    prep_qc = build_mottonen_prep_circuit(mags, name=name)
    qc.compose(prep_qc, qubits=list(reversed(wires_be)), inplace=True)
    phases = np.where(mags > 1e-14, np.angle(vec), 0.0)
    _append_walsh_diagonal_phases_qiskit(qc, phases, wires_be)


def _build_fp_qft_padded_unitary(field_p: int) -> np.ndarray:
    r"""Construct the exact $2^{b_p} \times 2^{b_p}$ padded $\mathrm{QFT}_{\mathbb{F}_p}$ unitary
    acting as $|s\rangle \mapsto p^{-1/2} \sum_{x=0}^{p-1} e^{+2\pi i x s / p} |x\rangle$ on
    $\{0, \dots, p-1\}$ and as the identity on $\{p, \dots, 2^{b_p}-1\}$.
    """
    bits_p = max(1, int(math.ceil(math.log2(max(2, field_p)))))
    dim = 1 << bits_p
    u_mat = np.eye(dim, dtype=np.complex128)
    omega = np.exp(2j * math.pi / float(field_p))
    dft = np.array(
        [[omega ** (x_v * s_v) for s_v in range(field_p)] for x_v in range(field_p)],
        dtype=np.complex128,
    ) / math.sqrt(float(field_p))
    u_mat[:field_p, :field_p] = dft
    return u_mat


def can_emit_elementary_binary_dqi(
    resolved: dict[str, Any],
    method: str,
) -> bool:
    """Check whether the instance admits an exact zero-ancilla elementary `{RY, CX, Z, X, CCX, H}`
    gate-level binary DQI circuit across all 4 SDKs (`qiskit`, `cirq`, `pennylane`, `qrisp`).
    """
    if resolved.get("parametric_only", False):
        return False
    if method not in ("dqi_max_xorsat_qft", "parekh_maxcut_cycle_dqi", "gu_jordan_algebraic_geometry_dqi"):
        return False
    if int(resolved["field_p"]) != 2 or int(resolved["decoding_radius_ell"]) != 1:
        return False
    if int(resolved["dual_distance"]) < 3:
        return False
    b_mat = np.asarray(resolved["constraint_matrix"], dtype=int)
    m, n = b_mat.shape
    if n == 2 and m <= 3:
        return True
    # Canonical [m=4, n=3, d_dual=4] parity system: rows [1,0,0], [0,1,0], [0,0,1], [1,1,1]
    if n == 3 and m == 4:
        expected_b = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=int)
        if np.array_equal(b_mat % 2, expected_b):
            return True
    return False


def resolve_auto_dqi_method(
    params: DecodedQuantumInterferometryParams,
    hp: DecodedQuantumInterferometryHyperparams,
    resolved: dict[str, Any],
) -> str:
    """Select the canonical DQI synthesis strategy when ``method='auto'``."""
    if hp.method != "auto":
        return hp.method
    pt = str(resolved["problem_type"])
    if params.register_mode == "dqc1_probe":
        return "semiclassical_dqi_jacobi_interferometer"
    if pt == "optimal_polynomial_intersection" or int(resolved["field_p"]) > 2:
        return "dqi_reed_solomon_opi"
    if pt == "ldpc_sparse_xorsat":
        return "dqi_ldpc_belief_propagation"
    if pt == "hermitian_ag_hopi":
        return "gu_jordan_algebraic_geometry_dqi"
    if pt == "maxcut_graph_dqi":
        return "parekh_maxcut_cycle_dqi"
    if pt == "hamiltonian_dqi_gibbs":
        return "hamiltonian_dqi_pauli_gibbs"
    return "dqi_max_xorsat_qft"


def _build_decoded_syndrome_qft_circuit_qiskit(
    resolved: dict[str, Any],
    *,
    ell: int,
    weights: np.ndarray,
    decoder_mode: str,
    bp_max_iterations: int,
    bp_damping: float,
    register_mode: str,
    qc_name: str,
) -> tuple[QuantumCircuit, tuple[int, ...], AncillaContract, float]:
    r"""Synthesize the genuine multi-symbol DQI circuit:
    1. Prepare decoded syndrome-residual superposition $|\tilde{\Psi}_{\mathrm{dec}}\rangle|0\rangle + \sqrt{1-P_{\mathrm{dec}}}|0\rangle|1\rangle$
       on `(sol_wires, dec_flag_wire)` using Gray-code `{ry, rz, cx}` gates;
    2. Apply $n$ parallel modular Quantum Fourier Transforms $\mathrm{QFT}_{\mathbb{F}_p}^{\otimes n}$
       across the $n$ $b_p$-qubit symbol registers (`H` for $p=2$; $b_p$-qubit `UnitaryGate` for $p > 2$).
    """
    import itertools

    b_mat = np.asarray(resolved["constraint_matrix"], dtype=int)
    f_sets = [set(fs) for fs in resolved["acceptance_sets"]]
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    m, n = b_mat.shape
    bits_p = max(1, int(math.ceil(math.log2(max(2, p)))))
    n_sol_q = n * bits_p

    omega_p = np.exp(2j * math.pi / float(p))
    a_plus = math.sqrt(float(p - r) / float(r))
    a_minus = -math.sqrt(float(r) / float(p - r))
    local_phi: list[np.ndarray] = []
    for i in range(m):
        fi = np.array([a_plus if z in f_sets[i] else a_minus for z in range(p)], dtype=np.complex128)
        phi_i = np.array(
            [sum(fi[z] * (omega_p ** (-y_val * z)) for z in range(p)) / float(p) for y_val in range(p)],
            dtype=np.complex128,
        )
        phi_i[0] = 0.0
        local_phi.append(phi_i)

    syn_table = build_syndrome_decoder_lookup(
        b_mat,
        p,
        ell,
        mode=decoder_mode,
        bp_max_iterations=bp_max_iterations,
        bp_damping=bp_damping,
    )

    w_vec = np.asarray(weights, dtype=np.complex128)
    w_vec = w_vec / max(1e-15, float(np.linalg.norm(w_vec)))

    # Accumulate decoded syndrome amplitudes in big-endian 2^{n*bits_p}
    dim_sol = 1 << n_sol_q
    syn_amps_be = np.zeros(dim_sol, dtype=np.complex128)
    nonzero_p = list(range(1, p))

    for k in range(ell + 1):
        norm_k = math.comb(m, k) ** (-0.5)
        wk = w_vec[k]
        if abs(wk) <= 1e-15:
            continue
        for cols in itertools.combinations(range(m), k):
            for vals in itertools.product(nonzero_p, repeat=k):
                y = np.zeros(m, dtype=int)
                amp_prod = wk * norm_k
                for c_idx, val in zip(cols, vals):
                    y[c_idx] = val
                    amp_prod *= local_phi[c_idx][val]
                s_tup = tuple(int(v) for v in ((b_mat.T @ y) % p))
                y_hat = syn_table.get(s_tup)
                if y_hat is not None and np.array_equal(y_hat, y):
                    idx_s = 0
                    for sym_s in s_tup:
                        idx_s = (idx_s << bits_p) | sym_s
                    syn_amps_be[idx_s] += amp_prod

    p_dec = float(np.sum(np.abs(syn_amps_be) ** 2))
    needs_post_flag = p_dec < 1.0 - 1e-11

    if not needs_post_flag:
        qc = QuantumCircuit(n_sol_q, name=qc_name)
        sol_wires = list(range(n_sol_q))
        _append_complex_state_prep_qiskit(qc, syn_amps_be, sol_wires, name="DQI_SynPrep")
        data_qs = tuple(sol_wires)
        anc_contract = AncillaContract()
    else:
        tot_q = n_sol_q + 1
        qc = QuantumCircuit(tot_q, name=qc_name)
        sol_wires = list(range(n_sol_q))
        flag_w = n_sol_q
        full_amps = np.zeros(1 << tot_q, dtype=np.complex128)
        # Big-endian: sol_wires are upper bits, flag_w is LSB!
        for idx_s in range(dim_sol):
            full_amps[idx_s << 1] = syn_amps_be[idx_s]
        full_amps[1] = math.sqrt(max(0.0, 1.0 - p_dec))  # |0...0>_sol |1>_flag
        _append_complex_state_prep_qiskit(qc, full_amps, list(range(tot_q)), name="DQI_PostSynPrep")
        if register_mode == "full_register":
            data_qs = tuple(range(tot_q))
            anc_contract = AncillaContract()
        else:
            data_qs = tuple(sol_wires)
            anc_contract = AncillaContract(
                ancilla_qubits=(flag_w,),
                post_select_state="0",
                subnormalization=1.0 / math.sqrt(max(1e-15, p_dec)),
            )

    # Step 4 of DQI: Modular QFT_p^{\otimes n} across the n symbol registers!
    if p == 2:
        for w_s in sol_wires:
            qc.h(w_s)
    else:
        u_qft_p = _build_fp_qft_padded_unitary(p)
        qft_gate = UnitaryGate(u_qft_p, label=f"QFT_F{p}")
        for j in range(n):
            sym_wires = sol_wires[j * bits_p : (j + 1) * bits_p]
            qc.append(qft_gate, list(reversed(sym_wires)))

    return qc, data_qs, anc_contract, p_dec


def compile_qiskit_decoded_quantum_interferometry(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Optimization by Decoded Quantum Interferometry*."""
    params = DecodedQuantumInterferometryParams.from_dict(config.parameters)
    hp = DecodedQuantumInterferometryHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_decoded_quantum_interferometry_specification(
        params.instance,
        problem_type=params.problem_type,
        constraint_matrix=params.constraint_matrix,
        target_vector=params.target_vector,
        acceptance_sets=params.acceptance_sets,
        evaluation_points=params.evaluation_points,
        graph_edges=params.graph_edges,
        pauli_terms=params.pauli_terms,
        field_p=params.field_p,
        subset_size_r=params.subset_size_r,
        num_constraints_m=params.num_constraints_m,
        num_variables_n=params.num_variables_n,
        decoding_radius_ell=params.decoding_radius_ell,
        inverse_temperature_beta=params.inverse_temperature_beta,
    )
    method = resolve_auto_dqi_method(params, hp, resolved)
    pt = str(resolved["problem_type"])
    m = int(resolved["num_constraints_m"])
    n = int(resolved["num_variables_n"])
    p = int(resolved["field_p"])
    r = int(resolved["subset_size_r"])
    ell = int(resolved["decoding_radius_ell"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_decoded_quantum_interferometry_resources

        rep = estimate_decoded_quantum_interferometry_resources(
            resolved,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(rep.logical_data_qubits)),
            ancilla_contract=AncillaContract(
                ancilla_qubits=tuple(range(rep.logical_data_qubits, rep.total_logical_qubits))
            ),
            name=config.name,
            metadata={"compilation_mode": "resource_only", "resource_estimate": rep.to_dict()},
        )
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=ALGO_SLUG,
            source_language="qiskit",
            ir=shell_ir,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics={"resource_estimate": rep.to_dict(), "selected_method": method},
        )

    if resolved.get("parametric_only", False) and method != "semiclassical_dqi_jacobi_interferometer":
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-scale parametric benchmark (m={m}, n={n}); "
            "use compilation_mode='resource_only', estimate_decoded_quantum_interferometry_resources(...), "
            "analyze_decoded_quantum_interferometry(...), or method='semiclassical_dqi_jacobi_interferometer'."
        )

    is_symbolic = (
        isinstance(params.weight_angle, sp.Basic) and len(params.weight_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.weight_angle
        if (isinstance(params.weight_angle, sp.Basic) and len(params.weight_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    has_angle = is_symbolic or (params.weight_angle is not None)
    sym_cache: dict[str, Parameter] = {}

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "field_p": p,
        "subset_size_r": r,
        "num_constraints_m": m,
        "num_variables_n": n,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_decoded_quantum_interferometry_complexity_profile(
            resolved, error_budget=hp.error_budget
        ),
    }
    extra_meta: dict[str, Any] = {}
    output_encoding = "solution_distribution"
    rescaling_factor = 1.0

    # ------------------------------------------------------------------
    # Method 10: semiclassical_dqi_jacobi_interferometer (2Q Zero-Toffoli)
    # ------------------------------------------------------------------
    if method == "semiclassical_dqi_jacobi_interferometer":
        output_encoding = "hadamard_overlap"
        if not resolved.get("parametric_only", False) and pt != "hamiltonian_dqi_gibbs" and (p ** n) <= 4096:
            ex_s = evaluate_dqi_instance_exact(resolved, weight_strategy=hp.weight_strategy)
            target_frac = float(ex_s["dqi_expected_satisfied_fraction"])
        else:
            semi_s = evaluate_dqi_semicircle_law(
                m, ell, field_p=p, subset_size_r=r, num_variables_n=n, dual_distance=int(resolved["dual_distance"])
            )
            target_frac = float(semi_s["finite_jacobi_satisfaction_fraction"])

        qc = QuantumCircuit(2, name=config.name)
        probe_w, sys_w = 0, 1
        qc.h(probe_w)
        qc.cx(probe_w, sys_w)
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.weight_angle)  # type: ignore[arg-type]
            phi_q = _sympy_to_qiskit_param(target_frac * th_expr, sym_cache)
            qc.rz(phi_q, sys_w)
        else:
            ratio = max(-1.0, min(1.0, target_frac))
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            qc.rz(phi_num, sys_w)
        qc.cx(probe_w, sys_w)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta.update(
            {
                "effective_decoding_radius_ell": ell,
                "interferometer_frequency": target_frac,
            }
        )

    # ------------------------------------------------------------------
    # Method 9: coherent_qae_dqi_satisfaction (Brassard et al. [18] Grover-QAE)
    # ------------------------------------------------------------------
    elif method == "coherent_qae_dqi_satisfaction":
        output_encoding = "hadamard_overlap"
        ex_qae = evaluate_dqi_instance_exact(resolved, weight_strategy=hp.weight_strategy)
        p0_sat = max(1e-6, min(1.0 - 1e-6, float(ex_qae["dqi_expected_satisfied_fraction"])))
        theta_a = 2.0 * math.asin(math.sqrt(p0_sat))

        m_qae = max(3, int(hp.qae_precision_bits))
        tot_q = 1 + m_qae + 1
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        sys_w = 1 + m_qae

        qc.ry(theta_a, sys_w)
        if hp.tapered_qpe_window and m_qae >= 3:
            w_tap = tapered_qpe_window_weights(m_qae, tapered=True)
            qc.compose(build_mottonen_prep_circuit(w_tap, name="QAE_Window"), qubits=list(reversed(pe_w)), inplace=True)
        else:
            for w_p in pe_w:
                qc.h(w_p)

        for b_idx in range(m_qae):
            power = 1 << (m_qae - 1 - b_idx)
            ang_p = 2.0 * power * theta_a
            qc.ry(0.5 * ang_p, sys_w)
            qc.cx(pe_w[b_idx], sys_w)
            qc.ry(-0.5 * ang_p, sys_w)
            qc.cx(pe_w[b_idx], sys_w)

        qc.append(QFTGate(m_qae).inverse(), list(reversed(pe_w)))
        ro_angles = [
            math.acos(max(-1.0, min(1.0, math.sin(math.pi * k_i / float(1 << m_qae)) ** 2)))
            for k_i in range(1 << m_qae)
        ]
        qc.append(UCRYGate(ro_angles), [probe_w] + list(reversed(pe_w)))

        data_qs = (0,) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "effective_decoding_radius_ell": ell,
                "qae_precision_bits": m_qae,
                "qae_grover_queries": (1 << m_qae) - 1,
            }
        )

    # ------------------------------------------------------------------
    # Method 7: hamiltonian_dqi_pauli_gibbs (Schmidhuber et al. [546] HDQI)
    # ------------------------------------------------------------------
    elif method == "hamiltonian_dqi_pauli_gibbs":
        if resolved.get("pauli_terms") is None:
            # Lift diagonal binary Max-XORSAT B x == v into a signed Pauli-Z Hamiltonian!
            b_bin = np.asarray(resolved["constraint_matrix"], dtype=int) % 2
            v_bin = np.asarray(resolved["target_vector"], dtype=int) % 2
            p_lifted = [
                (
                    "".join("Z" if b_bin[i_r, j_c] else "I" for j_c in range(n)),
                    -1.0 if v_bin[i_r] else 1.0,
                )
                for i_r in range(m)
            ]
            resolved = resolve_decoded_quantum_interferometry_specification(
                None,
                problem_type="hamiltonian_dqi_gibbs",
                pauli_terms=p_lifted,
                decoding_radius_ell=ell,
                inverse_temperature_beta=resolved.get("inverse_temperature_beta", 0.65),
            )
            pt = "hamiltonian_dqi_gibbs"

        output_encoding = "hdqi_gibbs_state"
        hdqi_info = evaluate_hamiltonian_dqi_pauli_exact(resolved, ell_override=ell)
        tot_q = 2 * n
        qc = QuantumCircuit(tot_q, name=config.name)
        _append_complex_state_prep_qiskit(
            qc,
            hdqi_info["purified_choi_statevector"],
            list(range(tot_q)),
            name="HDQI_ChoiGibbs",
        )
        if params.register_mode == "full_register":
            data_qs = tuple(range(tot_q))
            ancilla_contract = AncillaContract()
        else:
            data_qs = tuple(range(n))
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(n, tot_q)))
        extra_meta["effective_decoding_radius_ell"] = ell

    # ------------------------------------------------------------------
    # Elementary Gate-Level Binary DQI (m<=4, n<=3, ell=1, d_dual>=3)
    # ------------------------------------------------------------------
    elif can_emit_elementary_binary_dqi(resolved, method):
        b_mat = np.asarray(resolved["constraint_matrix"], dtype=int) % 2
        v_vec = np.asarray(resolved["target_vector"], dtype=int) % 2
        tot_q = n + m
        qc = QuantumCircuit(tot_q, name=config.name)
        sol_w = list(range(n))
        err_w = list(range(n, n + m))

        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.weight_angle)  # type: ignore[arg-type]
            qc.ry(_sympy_to_qiskit_param(th_expr, sym_cache), err_w[0])
            if not is_symbolic:
                ang_f = float(params.weight_angle)  # type: ignore[arg-type]
                extra_meta["weights_override"] = np.array([math.cos(0.5 * ang_f), math.sin(0.5 * ang_f)], dtype=float)
                extra_meta["weight_strategy_effective"] = "custom_angle"
        else:
            ex_w = evaluate_dqi_instance_exact(resolved, ell_override=1, weight_strategy=hp.weight_strategy)
            w0, w1 = float(np.real(ex_w["weights"][0])), float(np.real(ex_w["weights"][1]))
            theta_num = 2.0 * math.atan2(w1, w0)
            qc.ry(theta_num, err_w[0])
            extra_meta["weights_override"] = np.array([w0, w1], dtype=float)

        # Zero-Toffoli unary Dicke splitter |10...0> -> |D_1^m>
        for i in range(m - 1):
            alpha_i = 2.0 * math.acos(math.sqrt(1.0 / float(m - i)))
            qc.ry(0.5 * alpha_i, err_w[i + 1])
            qc.cx(err_w[i], err_w[i + 1])
            qc.ry(-0.5 * alpha_i, err_w[i + 1])
            qc.cx(err_w[i], err_w[i + 1])
            qc.cx(err_w[i + 1], err_w[i])

        # Clause target signs (-1)^{v_i}
        for i in range(m):
            if v_vec[i] == 1:
                qc.z(err_w[i])

        # Coherent syndrome s = B^T y mod 2
        for i in range(m):
            for j in range(n):
                if b_mat[i, j] == 1:
                    qc.cx(err_w[i], sol_w[j])

        # Elementary reversible syndrome lookup decoder uncomputing err_w -> |0>^m
        if n == 2:
            for i in range(m):
                s0, s1 = int(b_mat[i, 0]), int(b_mat[i, 1])
                if s0 == 0:
                    qc.x(sol_w[0])
                if s1 == 0:
                    qc.x(sol_w[1])
                qc.ccx(sol_w[0], sol_w[1], err_w[i])
                if s1 == 0:
                    qc.x(sol_w[1])
                if s0 == 0:
                    qc.x(sol_w[0])
        else:
            # Canonical [m=4, n=3, d_dual=4] syndromes {100, 010, 001, 111}
            qc.x(sol_w[1])
            qc.ccx(sol_w[0], sol_w[1], err_w[0])
            qc.x(sol_w[1])

            qc.x(sol_w[2])
            qc.ccx(sol_w[1], sol_w[2], err_w[1])
            qc.x(sol_w[2])

            qc.x(sol_w[0])
            qc.ccx(sol_w[2], sol_w[0], err_w[2])
            qc.x(sol_w[0])

            qc.ccx(sol_w[0], sol_w[1], err_w[3])

        # Step 4: QFT_2 = H^{\otimes n}
        for j in range(n):
            qc.h(sol_w[j])

        if params.register_mode == "full_register":
            data_qs = tuple(range(tot_q))
            ancilla_contract = AncillaContract()
        else:
            data_qs = tuple(sol_w)
            ancilla_contract = AncillaContract(
                ancilla_qubits=tuple(err_w),
                post_select_state="0" * len(err_w),
            )
        extra_meta.update({"effective_decoding_radius_ell": 1, "decoder_mode": "bounded_distance"})

    # ------------------------------------------------------------------
    # General Multi-Shell / Finite-Field F_p / Soft / BP / AG / MaxCut / YZ DQI
    # ------------------------------------------------------------------
    elif method in (
        "dqi_max_xorsat_qft",
        "dqi_reed_solomon_opi",
        "chailloux_tillich_soft_decoder_dqi",
        "dqi_ldpc_belief_propagation",
        "gu_jordan_algebraic_geometry_dqi",
        "parekh_maxcut_cycle_dqi",
        "yamakawa_zhandry_full_rank_dqi",
    ):
        eff_ell = ell
        dec_mode = "bounded_distance"
        eff_w_strat = hp.weight_strategy

        if method == "chailloux_tillich_soft_decoder_dqi":
            dec_mode = "soft_koetter_vardy"
            dual_rate = max(0.0, 1.0 - float(n) / float(m))
            ell_js = int(math.floor(m * (1.0 - math.sqrt(dual_rate)) + 1e-9))
            eff_ell = min(m, max(ell + 1 if ell < m else ell, ell_js))
            eff_w_strat = "exact_instance"
        elif method == "dqi_ldpc_belief_propagation":
            dec_mode = "belief_propagation"
        elif method == "yamakawa_zhandry_full_rank_dqi":
            eff_ell = min(m, max(ell, int(math.ceil(m * (1.0 - float(r) / float(p))))))
            eff_w_strat = "exact_instance"

        if has_angle and not is_symbolic and eff_ell >= 1:
            ang_f = float(params.weight_angle)  # type: ignore[arg-type]
            w_custom = np.zeros(eff_ell + 1, dtype=float)
            w_custom[0] = math.cos(0.5 * ang_f)
            w_custom[1] = math.sin(0.5 * ang_f)
            w_vec = w_custom
            eff_w_strat = "custom_angle"
        else:
            ex_prep = evaluate_dqi_instance_exact(
                resolved,
                ell_override=eff_ell,
                weight_strategy=eff_w_strat,
                decoder_mode=dec_mode,
                bp_max_iterations=hp.bp_max_iterations,
                bp_damping=hp.bp_damping,
            )
            w_vec = ex_prep["weights"]

        qc, data_qs, ancilla_contract, p_dec = _build_decoded_syndrome_qft_circuit_qiskit(
            resolved,
            ell=eff_ell,
            weights=w_vec,
            decoder_mode=dec_mode,
            bp_max_iterations=hp.bp_max_iterations,
            bp_damping=hp.bp_damping,
            register_mode=params.register_mode,
            qc_name=config.name,
        )
        extra_meta.update(
            {
                "effective_decoding_radius_ell": eff_ell,
                "decoder_mode": dec_mode,
                "weight_strategy_effective": eff_w_strat,
                "weights_override": w_vec,
                "decoder_uncomputation_probability": p_dec,
            }
        )
    else:
        raise ValueError(f"Unhandled DQI synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_dqi_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_metadata=extra_meta,
            )
        )
    else:
        diagnostics.update(
            {
                "problem_type": pt,
                "rescaling_factor": float(rescaling_factor),
                "output_encoding": output_encoding,
                **{k_m: v_m for k_m, v_m in extra_meta.items() if k_m != "weights_override"},
            }
        )

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        optimization_level=0,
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
