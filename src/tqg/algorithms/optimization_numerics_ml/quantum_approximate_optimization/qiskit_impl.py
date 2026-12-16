r"""Native Qiskit synthesis engine for *Quantum Approximate Optimization*
(`quantum_approximate_optimization`).

Implements 11 composable variational, fixed-angle, parity-gadget, tree-lightcone, spin-boson,
pre-annealed, warm-start, Hamming-constrained, and Grover-amplified synthesis strategies grounded
in the Quantum Algorithm Zoo entry and its cited references:
1. ``farhi_standard_qaoa``: Standard $p$-layer Farhi–Goldstone–Gutmann alternating phase-separator
   & transverse-field mixer ansatz $\prod_{l=1}^p e^{-i \beta_l B} e^{-i \gamma_l C} |+\rangle^{\otimes n}$
   [Farhi, Goldstone & Gutmann, `arXiv:1411.4028` (2014) [Zoo #242]].
2. ``max_e3lin2_bounded_degree_qaoa``: 4-CNOT 3-body parity-ladder QAOA for bounded-occurrence
   `Max-E3LIN2` ($x_a \oplus x_b \oplus x_c = b_m$) [FGG `arXiv:1412.6062` [Zoo #243]; Barak et al.
   [Zoo #260]; Lin & Zhu `arXiv:1601.01744` [Zoo #300]].
3. ``labs_quartic_sidelobe_qaoa``: Shaydulin et al. quartic 2-body + 6-CNOT 4-body parity-gadget
   QAOA minimizing Low Autocorrelation Binary Sequence sidelobe energy $E_{\mathrm{LABS}}(s)$
   [*Science Advances* 10(22):eadm6761 (2024) [Zoo #451]].
4. ``boulebnane_ksat_clause_qaoa``: Boulebnane & Montanaro collected diagonal Walsh–Pauli clause
   projector QAOA for Boolean $k$-SAT [*PRX Quantum* 5, 030348 (2024) [Zoo #476]].
5. ``high_girth_tree_fixed_angle_qaoa``: Basso et al. & Farhi–Gutmann–Ranard–Villalonga universal
   tree-lightcone fixed-angle QAOA for high-girth regular MaxCut & Maximum Independent Set
   [*TQC 2022* [Zoo #452]; `arXiv:2503.12789` (2025) [Zoo #531]].
6. ``sk_spin_boson_swap_network_qaoa``: Boulebnane et al. all-to-all Sherrington–Kirkpatrick
   $1/\sqrt{n}$-rescaled QAOA scheduled via linear-depth $\mathcal{O}(n)$ round-robin 1-factorization
   parallel matchings [*Phys. Rev. Lett.* 136, 240601 (2026) [Zoo #532]].
7. ``wecker_preannealed_multi_angle_qaoa``: Wecker, Hastings & Troyer smooth pre-annealed linear
   adiabatic ramp schedule avoiding variational local traps [*Phys. Rev. A* 94, 022309 (2016) [Zoo #301]].
8. ``warm_start_sdp_qaoa``: Spectral / Goemans–Williamson continuous cut-relaxation initial state
   $|\phi_0\rangle = \bigotimes_j R_Y(\theta_j)|0\rangle$ with aligned $R_Y(\theta_j) R_Z(-2\beta_l) R_Y(-\theta_j)$
   bang-bang control mixers [Yang et al., *Phys. Rev. X* 7, 021027 (2017) [Zoo #314]].
9. ``xy_hamming_constrained_qaoa``: Dicke initial state $|D^n_k\rangle$ evolved under particle-number
   conserving ring $XY$ mixers $\prod_j e^{-i(\beta_l/2)(X_j X_{j+1} + Y_j Y_{j+1})}$ strictly
   preserving Hamming weight $\sum_j z_j = k$.
10. ``grover_minimum_finding_qaoa``: Coherent Grover-amplified QAOA reflections
    $G = U_{\mathrm{QAOA}}(2|0^n\rangle\langle 0^n| - I)U_{\mathrm{QAOA}}^\dagger S_{\mathrm{opt}}$
    realizing $\mathcal{O}(1.21^N)$ LABS & $\mathcal{O}(2^{0.2890 n})$ $8$-SAT quadratic amplification
    [Shaydulin et al. [Zoo #451]; Boulebnane & Montanaro [Zoo #476]; Brassard et al. [Zoo #18]].
11. ``semiclassical_qaoa_expectation_interferometer``: Compact 2-qubit zero-Toffoli Hadamard
    interferometer encoding normalized QAOA objective expectations for pulse-level lowering and ZNE.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.common import (
    build_qaoa_cost_pauli_decomposition,
    compute_exact_qaoa_reference,
    compute_optimal_or_fixed_qaoa_schedule,
    compute_warm_start_sdp_angles,
    evaluate_cost_diagonal_big_endian,
    evaluate_high_girth_3regular_bound,
    evaluate_qaoa_instance_exact,
    evaluate_spin_boson_sk_limit,
    prepare_dicke_statevector_big_endian,
    resolve_auto_qaoa_method,
    round_robin_1factorization_edges,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import (
    ALGO_SLUG,
    PARISI_SK_CONSTANT,
    QuantumApproximateOptimizationHyperparams,
    QuantumApproximateOptimizationParams,
    estimate_quantum_approximate_optimization_complexity_profile,
    resolve_quantum_approximate_optimization_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry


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
        raise ValueError(f"Non-polynomial SymPy expression '{expr}' cannot be lowered into Qiskit ParameterExpression.")

    return _conv(sp.expand(expr))


def _walsh_diagonal_phase_ops(
    phases_be: np.ndarray,
    wires_be: Sequence[int],
) -> tuple[list[tuple[str, tuple[int, ...], tuple[Any, ...]]], float]:
    """Synthesize $\\mathrm{diag}(e^{i \\phi_0}, \\dots, e^{i \\phi_{2^n - 1}})$ on big-endian
    ``wires_be`` using pure ``{cx, rz}`` parity ladders and exact global phase.
    """
    arr = np.asarray(phases_be, dtype=float).reshape(-1)
    dim = arr.shape[0]
    n_q = len(wires_be)
    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    if np.max(np.abs(arr)) <= 1e-14:
        return ops, 0.0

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

    gp = float(coeffs[0])
    for mask in range(1, dim):
        c_val = float(coeffs[mask])
        if abs(c_val) <= 1e-14:
            continue
        act = [int(wires_be[b]) for b in range(n_q) if ((mask >> (n_q - 1 - b)) & 1)]
        tq = act[-1]
        for ctrl_q in act[:-1]:
            ops.append(("cx", (ctrl_q, tq), ()))
        ops.append(("rz", (tq,), (-2.0 * c_val,)))
        for ctrl_q in reversed(act[:-1]):
            ops.append(("cx", (ctrl_q, tq), ()))
    return ops, gp


def _dicke_prep_elementary_ops(n_v: int, hw_k: int) -> tuple[list[tuple[str, tuple[int, ...], tuple[Any, ...]]], float]:
    """Build elementary ``{ry, rz, cx}`` operations preparing $|D^n_k\\rangle$ in big-endian order."""
    amps = np.real(prepare_dicke_statevector_big_endian(n_v, hw_k))
    prep_qc = build_mottonen_prep_circuit(np.abs(amps), name=f"Dicke_{n_v}_{hw_k}")
    host_qc = QuantumCircuit(n_v)
    host_qc.compose(prep_qc, qubits=list(reversed(range(n_v))), inplace=True)
    ir_prep = qiskit_to_ir(host_qc, optimization_level=0)
    ops = [(inst.name, tuple(int(q) for q in inst.qubits), tuple(float(p) for p in inst.params)) for inst in ir_prep.instructions]
    return ops, float(ir_prep.global_phase)


def _invert_elementary_ops(
    ops: Sequence[tuple[str, tuple[int, ...], tuple[Any, ...]]],
) -> list[tuple[str, tuple[int, ...], tuple[Any, ...]]]:
    inv: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    for name, qs, ps in reversed(ops):
        if name in ("h", "x", "cx"):
            inv.append((name, qs, ps))
        elif name == "s":
            inv.append(("sdg", qs, ()))
        elif name == "sdg":
            inv.append(("s", qs, ()))
        elif name in ("rx", "ry", "rz"):
            inv.append((name, qs, (-ps[0],)))
        else:
            raise ValueError(f"Unsupported elementary gate '{name}' in QAOA tape inversion.")
    return inv


def build_qaoa_elementary_tape(
    params: QuantumApproximateOptimizationParams,
    hp: QuantumApproximateOptimizationHyperparams,
    resolved: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    """Construct the canonical SDK-independent elementary ``{h, x, s, sdg, rx, ry, rz, cx}``
    gate sequence, symbolic/numeric schedule, ancilla contract, and exact diagnostics for all
    11 *Quantum Approximate Optimization* synthesis strategies.
    """
    n_v = int(resolved["num_variables_n"])
    m_c = int(resolved["num_clauses_m"])
    pt = str(resolved["problem_type"])
    p_default = int(params.depth_p if params.depth_p is not None else (hp.depth_p if hp.depth_p is not None else resolved["default_depth_p"]))

    has_sym_g = params.gammas is not None and any(isinstance(x, sp.Basic) and len(x.free_symbols) > 0 for x in params.gammas)
    has_sym_b = params.betas is not None and any(isinstance(x, sp.Basic) and len(x.free_symbols) > 0 for x in params.betas)
    is_symbolic = bool(has_sym_g or has_sym_b or hp.symbolic_parameters)

    if params.gammas is not None and params.betas is not None:
        if len(params.gammas) != len(params.betas):
            raise ValueError(f"gammas length ({len(params.gammas)}) must equal betas length ({len(params.betas)}).")
        p_eff = len(params.gammas)
        gammas_seq: tuple[Any, ...] = tuple(params.gammas)
        betas_seq: tuple[Any, ...] = tuple(params.betas)
    elif is_symbolic:
        p_eff = max(1, p_default)
        gammas_seq = tuple(params.gammas) if params.gammas is not None else tuple(sp.Symbol(f"gamma_{l}", real=True) for l in range(p_eff))
        betas_seq = tuple(params.betas) if params.betas is not None else tuple(sp.Symbol(f"beta_{l}", real=True) for l in range(len(gammas_seq)))
        p_eff = len(gammas_seq)
    else:
        p_eff = max(1, p_default)
        ws_th_pre = (
            params.warm_start_thetas
            if params.warm_start_thetas is not None
            else (compute_warm_start_sdp_angles(resolved, eps_reg=hp.warm_start_eps) if method == "warm_start_sdp_qaoa" else None)
        )
        gammas_seq, betas_seq = compute_optimal_or_fixed_qaoa_schedule(
            resolved,
            method=method,
            depth_p=p_eff,
            warm_start_thetas=ws_th_pre,
        )

    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    gp = 0.0
    extra_meta: dict[str, Any] = {"depth_p": p_eff}

    # ------------------------------------------------------------------
    # Strategy 11: semiclassical_qaoa_expectation_interferometer (2Q Zero-Toffoli)
    # ------------------------------------------------------------------
    if method == "semiclassical_qaoa_expectation_interferometer":
        if not resolved.get("parametric_only", False) and n_v <= 12:
            ex_s = evaluate_qaoa_instance_exact(resolved, depth_p=p_eff)
            target_val = float(ex_s["qaoa_expected_objective"])
            opt_val = float(ex_s["optimal_objective_value"])
        elif pt == "high_girth_3regular_maxcut":
            hg = evaluate_high_girth_3regular_bound(p_eff, girth_g=int(resolved.get("graph_girth") or 16))
            target_val = float(hg["qaoa_cut_fraction_lower_bound"] * m_c)
            opt_val = float(m_c)
        elif pt == "sherrington_kirkpatrick":
            sk = evaluate_spin_boson_sk_limit(p_eff)
            target_val = float(sk["sk_energy_constant_nu_p"] * n_v)
            opt_val = float(PARISI_SK_CONSTANT * n_v)
        else:
            target_val = 0.75 * float(m_c)
            opt_val = float(m_c)

        r_scale = max(1.0, 1.25 * abs(target_val), abs(opt_val))
        ratio = max(-1.0, min(1.0, target_val / r_scale))

        ops.append(("h", (0,), ()))
        ops.append(("cx", (0, 1), ()))
        if is_symbolic:
            g0_sym = gammas_seq[0]
            ops.append(("rz", (1,), (ratio * g0_sym,)))
        else:
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            ops.append(("rz", (1,), (phi_num,)))
        ops.append(("cx", (0, 1), ()))
        if params.quadrature == "imag":
            ops.append(("sdg", (0,), ()))
        ops.append(("h", (0,), ()))

        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["interferometer_target_objective"] = target_val
        return {
            "num_qubits": 2,
            "ops": ops,
            "global_phase": gp,
            "data_qubits": data_qs,
            "ancilla_contract": anc_contract,
            "output_encoding": "hadamard_overlap",
            "rescaling_factor": r_scale,
            "is_symbolic": is_symbolic,
            "gammas": gammas_seq,
            "betas": betas_seq,
            "warm_start_thetas": None,
            "extra_meta": extra_meta,
        }

    if resolved.get("parametric_only", False):
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-scale parametric benchmark (n={n_v}, m={m_c}); "
            "use compilation_mode='resource_only', estimate_quantum_approximate_optimization_resources(...), "
            "analyze_quantum_approximate_optimization(...), or method='semiclassical_qaoa_expectation_interferometer'."
        )

    decomp = build_qaoa_cost_pauli_decomposition(resolved)
    phase_id = float(decomp["phase_identity_offset"])
    phase_z_terms: list[tuple[tuple[int, ...], float]] = list(decomp["phase_z_terms"])

    # For Sherrington-Kirkpatrick [532], reorder 2-body couplings into round-robin 1-factorization parallel matchings!
    if method == "sk_spin_boson_swap_network_qaoa" and all(len(qs) == 2 for qs, _ in phase_z_terms):
        raw_pairs = [(qs[0], qs[1], cf) for qs, cf in phase_z_terms]
        rounds = round_robin_1factorization_edges(n_v, raw_pairs)
        phase_z_terms = [((u, v), cf) for matching in rounds for (u, v, cf) in matching]
        extra_meta["parallel_1factor_matching_rounds"] = len(rounds)

    ws_thetas: tuple[float, ...] | None = None
    is_xy = method == "xy_hamming_constrained_qaoa" or pt == "hamming_constrained_bisection"
    hw_k = int(resolved["hamming_weight_k"]) if resolved.get("hamming_weight_k") is not None else (n_v // 2)

    base_ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    base_gp = 0.0

    # 1. Initial State Preparation
    if method == "warm_start_sdp_qaoa":
        ws_thetas = (
            tuple(float(t) for t in params.warm_start_thetas)
            if params.warm_start_thetas is not None
            else compute_warm_start_sdp_angles(resolved, eps_reg=hp.warm_start_eps)
        )
        for j in range(n_v):
            base_ops.append(("ry", (j,), (ws_thetas[j],)))
    elif is_xy:
        dicke_ops, dicke_gp = _dicke_prep_elementary_ops(n_v, hw_k)
        base_ops.extend(dicke_ops)
        base_gp += dicke_gp
        extra_meta["conserved_hamming_weight_k"] = hw_k
    else:
        for j in range(n_v):
            base_ops.append(("h", (j,), ()))

    # 2. p Alternating Phase-Separator & Mixer Layers
    for l_idx in range(p_eff):
        g_l = gammas_seq[l_idx]
        b_l = betas_seq[l_idx]

        # Phase separator exp(-i * g_l * (phase_id * I + sum_S h_S Z_S))
        if not is_symbolic and abs(phase_id) > 1e-15:
            base_gp += -phase_id * float(g_l)

        for qs, h_s in phase_z_terms:
            if abs(h_s) <= 1e-15:
                continue
            ang_rz = (2.0 * h_s) * g_l
            if len(qs) == 1:
                base_ops.append(("rz", (qs[0],), (ang_rz,)))
            else:
                for k_c in range(len(qs) - 1):
                    base_ops.append(("cx", (qs[k_c], qs[k_c + 1]), ()))
                base_ops.append(("rz", (qs[-1],), (ang_rz,)))
                for k_c in range(len(qs) - 2, -1, -1):
                    base_ops.append(("cx", (qs[k_c], qs[k_c + 1]), ()))

        # Mixer U_B(b_l)
        if method == "warm_start_sdp_qaoa" and ws_thetas is not None:
            for j in range(n_v):
                th_j = ws_thetas[j]
                base_ops.append(("ry", (j,), (-th_j,)))
                base_ops.append(("rz", (j,), (-2.0 * b_l,)))
                base_ops.append(("ry", (j,), (th_j,)))
        elif is_xy:
            pairs = [(j, (j + 1) % n_v) for j in range(n_v if n_v > 2 else 1)]
            for u, v in pairs:
                # RXX(b_l) = exp(-i * (b_l / 2) * X_u X_v)
                base_ops.append(("h", (u,), ()))
                base_ops.append(("h", (v,), ()))
                base_ops.append(("cx", (u, v), ()))
                base_ops.append(("rz", (v,), (b_l,)))
                base_ops.append(("cx", (u, v), ()))
                base_ops.append(("h", (u,), ()))
                base_ops.append(("h", (v,), ()))
                # RYY(b_l) = exp(-i * (b_l / 2) * Y_u Y_v)
                base_ops.append(("sdg", (u,), ()))
                base_ops.append(("sdg", (v,), ()))
                base_ops.append(("h", (u,), ()))
                base_ops.append(("h", (v,), ()))
                base_ops.append(("cx", (u, v), ()))
                base_ops.append(("rz", (v,), (b_l,)))
                base_ops.append(("cx", (u, v), ()))
                base_ops.append(("h", (u,), ()))
                base_ops.append(("h", (v,), ()))
                base_ops.append(("s", (u,), ()))
                base_ops.append(("s", (v,), ()))
        else:
            for j in range(n_v):
                base_ops.append(("rx", (j,), (2.0 * b_l,)))

    ops.extend(base_ops)
    gp += base_gp

    # 3. Coherent Grover-QAOA Minimum/Maximum Finding [451, 476, 18]
    if method == "grover_minimum_finding_qaoa":
        if is_symbolic:
            raise ValueError("grover_minimum_finding_qaoa requires concrete numeric QAOA angles (gammas, betas).")
        obs_diag, _ = evaluate_cost_diagonal_big_endian(decomp)
        opt_val_g = float(np.min(obs_diag)) if pt == "labs_merit_factor" else float(np.max(obs_diag))
        opt_mask = np.abs(obs_diag - opt_val_g) <= 1e-9

        # Evaluate base success probability to pick optimal Grover reflection count when omitted
        ex_base = evaluate_qaoa_instance_exact(
            resolved,
            gammas=[float(g) for g in gammas_seq],
            betas=[float(b) for b in betas_seq],
            depth_p=p_eff,
            method="farhi_standard_qaoa",
        )
        p_opt_0 = float(ex_base["optimal_solution_probability"])
        if hp.grover_iterations is not None:
            k_g = max(1, int(hp.grover_iterations))
        elif 1e-9 < p_opt_0 < 0.5:
            k_g = max(1, int(round(0.25 * math.pi / math.asin(math.sqrt(p_opt_0)) - 0.5)))
        else:
            k_g = 1

        oracle_phases = np.where(opt_mask, math.pi, 0.0)
        oracle_ops, oracle_gp = _walsh_diagonal_phase_ops(oracle_phases, list(range(n_v)))
        zero_phases = np.full(1 << n_v, math.pi, dtype=float)
        zero_phases[0] = 0.0  # diag(+1, -1, ..., -1) = 2|0^n><0^n| - I!
        zero_ops, zero_gp = _walsh_diagonal_phase_ops(zero_phases, list(range(n_v)))
        inv_base_ops = _invert_elementary_ops(base_ops)

        for _ in range(k_g):
            ops.extend(oracle_ops)
            gp += oracle_gp
            ops.extend(inv_base_ops)
            gp -= base_gp
            ops.extend(zero_ops)
            gp += zero_gp
            ops.extend(base_ops)
            gp += base_gp
        extra_meta["grover_iterations"] = k_g

    return {
        "num_qubits": n_v,
        "ops": ops,
        "global_phase": gp,
        "data_qubits": tuple(range(n_v)),
        "ancilla_contract": AncillaContract(),
        "output_encoding": "qaoa_solution_distribution",
        "rescaling_factor": 1.0,
        "is_symbolic": is_symbolic,
        "gammas": gammas_seq,
        "betas": betas_seq,
        "warm_start_thetas": ws_thetas,
        "extra_meta": extra_meta,
    }


def compile_qiskit_quantum_approximate_optimization(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Quantum Approximate Optimization* (`quantum_approximate_optimization`) natively in Qiskit."""
    params = QuantumApproximateOptimizationParams.from_dict(config.parameters)
    hp = QuantumApproximateOptimizationHyperparams.from_dict(config.hyperparameters)
    eff_p = params.depth_p if params.depth_p is not None else hp.depth_p
    resolved = resolve_quantum_approximate_optimization_specification(
        params.instance,
        problem_type=params.problem_type,
        num_variables_n=params.num_variables_n,
        graph_edges=params.graph_edges,
        lin2_clauses=params.lin2_clauses,
        ksat_clauses=params.ksat_clauses,
        sk_couplings=params.sk_couplings,
        vertex_weights=params.vertex_weights,
        hamming_weight_k=params.hamming_weight_k,
        mis_penalty=params.mis_penalty,
        depth_p=eff_p,
    )
    method = resolve_auto_qaoa_method(params, hp, resolved)
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_quantum_approximate_optimization_resources

        rep = estimate_quantum_approximate_optimization_resources(
            resolved,
            depth_p=eff_p,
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
            diagnostics={"resource_estimate": rep.to_dict(), "selected_method": method, "engine": "qiskit_native"},
        )

    tape = build_qaoa_elementary_tape(params, hp, resolved, method)
    qc = QuantumCircuit(tape["num_qubits"], name=config.name)
    sym_cache: dict[str, Parameter] = {}

    for g_name, qs, ps in tape["ops"]:
        if g_name == "h":
            qc.h(qs[0])
        elif g_name == "x":
            qc.x(qs[0])
        elif g_name == "s":
            qc.s(qs[0])
        elif g_name == "sdg":
            qc.sdg(qs[0])
        elif g_name == "cx":
            qc.cx(qs[0], qs[1])
        elif g_name == "rx":
            qc.rx(_sympy_to_qiskit_param(ps[0], sym_cache), qs[0])
        elif g_name == "ry":
            qc.ry(_sympy_to_qiskit_param(ps[0], sym_cache), qs[0])
        elif g_name == "rz":
            qc.rz(_sympy_to_qiskit_param(ps[0], sym_cache), qs[0])
        else:
            raise ValueError(f"Unexpected QAOA tape instruction '{g_name}'.")

    if not tape["is_symbolic"]:
        qc.global_phase += float(tape["global_phase"])

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "num_variables_n": int(resolved["num_variables_n"]),
        "num_clauses_m": int(resolved["num_clauses_m"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_quantum_approximate_optimization_complexity_profile(
            resolved,
            depth_p=len(tape["gammas"]),
            error_budget=hp.error_budget,
        ),
    }

    if hp.compute_exact_reference and not tape["is_symbolic"] and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_qaoa_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                gammas=[float(g) for g in tape["gammas"]],
                betas=[float(b) for b in tape["betas"]],
                rescaling_factor=tape["rescaling_factor"],
                output_encoding=tape["output_encoding"],
                warm_start_thetas=tape["warm_start_thetas"],
                extra_metadata=tape["extra_meta"],
            )
        )
    else:
        diagnostics.update(
            {
                "rescaling_factor": float(tape["rescaling_factor"]),
                "output_encoding": tape["output_encoding"],
                "phase_factor_real": 1.0,
                "phase_factor_imag": 0.0,
                **tape["extra_meta"],
            }
        )

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=tape["data_qubits"],
        ancilla_contract=tape["ancilla_contract"],
        optimization_level=0,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "output_encoding": tape["output_encoding"],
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
