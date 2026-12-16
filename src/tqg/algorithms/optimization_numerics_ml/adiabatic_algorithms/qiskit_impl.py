r"""Native Qiskit synthesis engine for *Adiabatic Algorithms* (`adiabatic_algorithms`).

Implements 11 composable stoquastic, boundary-cancelled, local-adiabatic, non-stoquastic,
Quantum Hamiltonian Descent (`QHD`), gap-amplified, Feynman-clock, and discrete-adiabatic
linear/PageRank synthesis strategies grounded in the Quantum Algorithm Zoo entry and its
34 cited references:
1. ``farhi_linear_stoquastic_aqa``: Symmetric Strang-Trotterized stoquastic adiabatic evolution
   along $u(s) = s$ [Farhi et al. [Zoo #96, #186]; Kadowaki & Nishimori [Zoo #509]; Jansen,
   Ruskai & Seiler [Zoo #185]; Finnila et al. [Zoo #199]; Morita & Nishimori [Zoo #198]].
2. ``elgart_hagedorn_smooth_boundary_aqa``: Boundary-cancelled $C^2$-vanishing switching schedule
   $u(s) = 6s^5 - 15s^4 + 10s^3$ ($u'(0)=u''(0)=u'(1)=u''(1)=0$) achieving $\widetilde{\mathcal{O}}(1/\gamma_{\min}^2)$
   boundary diabatic suppression [Elgart & Hagedorn, *JMP* 53, 102202 (2012) [Zoo #247]].
3. ``roland_cerf_local_adiabatic_search``: Exact local adiabatic schedule $\dot{u} = \varepsilon\gamma(u)^2$
   preparing marked search targets in $\mathcal{O}(\sqrt{N})$ time [Roland & Cerf [Zoo #98];
   van Dam, Mosca & Vazirani [Zoo #190]].
4. ``non_stoquastic_catalyst_aqa``: Non-stoquastic $+J_{\mathrm{cat}} X_u X_v$ intermediate path-change
   catalyst opening small barrier gaps [Aharonov et al. [Zoo #97]; Farhi et al. [Zoo #182, #189];
   Bravyi et al. [Zoo #183]; Hastings [Zoo #429]].
5. ``quantum_hamiltonian_descent_qhd``: Split-operator $\mathrm{QFT}^\dagger e^{-i\alpha_k T_{\mathrm{kin}}}\mathrm{QFT}\,e^{-i\beta_k f(\mathbf{x})}$
   Quantum Hamiltonian Descent tunneling across nonconvex multi-well potentials [Leng, Hickman, Li & Wu
   `arXiv:2303.01471` [Zoo #529]; Leng, Zheng & Wu `arXiv:2311.00811` [Zoo #530]].
6. ``costa_optimal_discrete_adiabatic_qlsa``: QPE-free nullspace adiabatic linear-system solver
   preparing $|x\rangle \propto A^{-1}|b\rangle$ [Costa et al., *PRX Quantum* 3, 040303 (2022)
   [Zoo #494]; An & Lin, *ACM TQC* (2022) [Zoo #517]].
7. ``somma_boixo_gap_amplified_aqa``: Spectral-gap-amplified frustration-free evolution realizing
   $\tilde{\gamma} = \sqrt{\gamma}$ [Somma & Boixo, *SIAM J. Comput.* 42, 593–610 (2013) [Zoo #184];
   Szegedy [Zoo #85]].
8. ``aharonov_kitaev_feynman_clock_aqa``: $\mathsf{BQP}$-complete circuit-to-Hamiltonian Feynman-clock
   history-state preparation $|\eta\rangle = \frac{1}{\sqrt{L+1}}\sum_{t=0}^L U_t\cdots U_1|\psi_0\rangle|t\rangle$
   [Aharonov, van Dam, Kempe, Landau, Lloyd & Regev [Zoo #97]].
9. ``yan_sinitsyn_nonadiabatic_quench``: Integrable linear-ramp nonadiabatic Ising quench certifying
   Landau–Zener excitation probabilities [Yan & Sinitsyn, *Nature Comm.* 13, 2212 (2022) [Zoo #508]].
10. ``garnerone_pagerank_adiabatic``: Adiabatic Google PageRank ground-state preparation for directed
    web graphs [Garnerone, Zanardi & Lidar, *PRL* 108, 230506 (2012) [Zoo #176]].
11. ``semiclassical_adiabatic_gap_interferometer``: Compact 2-qubit zero-Toffoli Hadamard interferometer
    encoding adiabatic ground-state expectations for pulse lowering and ZNE.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.common import (
    _schedule_weights_for_method,
    build_adiabatic_hamiltonian_endpoint_matrices,
    compute_exact_adiabatic_reference,
    evaluate_adiabatic_instance_exact,
    resolve_auto_adiabatic_method,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import (
    ALGO_SLUG,
    AdiabaticAlgorithmsHyperparams,
    AdiabaticAlgorithmsParams,
    estimate_adiabatic_algorithms_complexity_profile,
    resolve_adiabatic_algorithms_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian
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
    unit_phases_be: np.ndarray,
    wires_be: Sequence[int],
    scale_expr: Any = 1.0,
) -> tuple[list[tuple[str, tuple[int, ...], tuple[Any, ...]]], Any]:
    """Synthesize $\\mathrm{diag}(e^{i \\cdot \\text{scale} \\cdot \\phi_0}, \\dots)$ on big-endian
    ``wires_be`` using pure ``{cx, rz}`` parity ladders.
    """
    arr = np.asarray(unit_phases_be, dtype=float).reshape(-1)
    dim = arr.shape[0]
    n_q = len(wires_be)
    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    if np.max(np.abs(arr)) <= 1e-14:
        return ops, 0.0
    if isinstance(scale_expr, (int, float)) and abs(float(scale_expr)) <= 1e-15:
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

    gp = float(coeffs[0]) * scale_expr
    for mask in range(1, dim):
        c_val = float(coeffs[mask])
        if abs(c_val) <= 1e-14:
            continue
        act = [int(wires_be[b]) for b in range(n_q) if ((mask >> (n_q - 1 - b)) & 1)]
        tq = act[-1]
        for ctrl_q in act[:-1]:
            ops.append(("cx", (ctrl_q, tq), ()))
        ops.append(("rz", (tq,), ((-2.0 * c_val) * scale_expr,)))
        for ctrl_q in reversed(act[:-1]):
            ops.append(("cx", (ctrl_q, tq), ()))
    return ops, gp


def _append_cphase_elementary_ops(
    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]],
    ctrl_w: int,
    targ_w: int,
    phi: float,
) -> float:
    """Append exact $\\mathrm{diag}(1, 1, 1, e^{i \\phi})$ via ``{rz, cx}`` and return global phase $+\\phi/4$."""
    hp = 0.5 * float(phi)
    ops.append(("rz", (ctrl_w,), (hp,)))
    ops.append(("rz", (targ_w,), (hp,)))
    ops.append(("cx", (ctrl_w, targ_w), ()))
    ops.append(("rz", (targ_w,), (-hp,)))
    ops.append(("cx", (ctrl_w, targ_w), ()))
    return 0.25 * float(phi)


def _qft_big_endian_elementary_ops(
    wires_be: Sequence[int],
    *,
    inverse: bool = False,
) -> tuple[list[tuple[str, tuple[int, ...], tuple[Any, ...]]], float]:
    """Build exact big-endian $\\mathrm{QFT}_{2^q}$ (or $\\mathrm{QFT}_{2^q}^\\dagger$) using pure ``{h, rz, cx}``."""
    q = len(wires_be)
    fwd_ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    gp = 0.0
    for a in range(q):
        fwd_ops.append(("h", (int(wires_be[a]),), ()))
        for b in range(a + 1, q):
            phi = 2.0 * math.pi / float(1 << (b - a + 1))
            gp += _append_cphase_elementary_ops(fwd_ops, int(wires_be[b]), int(wires_be[a]), phi)
    for a in range(q // 2):
        u_w, v_w = int(wires_be[a]), int(wires_be[q - 1 - a])
        fwd_ops.append(("cx", (u_w, v_w), ()))
        fwd_ops.append(("cx", (v_w, u_w), ()))
        fwd_ops.append(("cx", (u_w, v_w), ()))

    if not inverse:
        return fwd_ops, gp

    inv_ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    for g_name, qs, ps in reversed(fwd_ops):
        if g_name in ("h", "cx"):
            inv_ops.append((g_name, qs, ps))
        elif g_name == "rz":
            inv_ops.append(("rz", qs, (-float(ps[0]),)))
        else:
            raise ValueError(f"Unexpected QFT instruction '{g_name}'.")
    return inv_ops, -gp


def _append_pauli_string_exp_ops(
    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]],
    pauli_str: str,
    coeff: float,
    dt_expr: Any,
) -> Any:
    """Append $\\exp(-i \\cdot \\text{dt\\_expr} \\cdot \\text{coeff} \\cdot P)$ for big-endian Pauli string $P$."""
    if abs(coeff) <= 1e-14:
        return 0.0
    active = [(idx, ch) for idx, ch in enumerate(pauli_str) if ch != "I"]
    if not active:
        return -float(coeff) * dt_expr

    for idx, ch in active:
        if ch == "X":
            ops.append(("h", (idx,), ()))
        elif ch == "Y":
            ops.append(("sdg", (idx,), ()))
            ops.append(("h", (idx,), ()))

    act_wires = [idx for idx, _ in active]
    for k_i in range(len(act_wires) - 1):
        ops.append(("cx", (act_wires[k_i], act_wires[k_i + 1]), ()))
    ops.append(("rz", (act_wires[-1],), ((2.0 * float(coeff)) * dt_expr,)))
    for k_i in range(len(act_wires) - 2, -1, -1):
        ops.append(("cx", (act_wires[k_i], act_wires[k_i + 1]), ()))

    for idx, ch in active:
        if ch == "X":
            ops.append(("h", (idx,), ()))
        elif ch == "Y":
            ops.append(("h", (idx,), ()))
            ops.append(("s", (idx,), ()))
    return 0.0


def _real_state_prep_elementary_ops(amps_be: np.ndarray, n_q: int) -> tuple[list[tuple[str, tuple[int, ...], tuple[Any, ...]]], float]:
    vec = np.real(np.asarray(amps_be)).reshape(-1)
    vec = vec / max(1e-30, float(np.linalg.norm(vec)))
    if np.allclose(vec, np.ones(1 << n_q) / math.sqrt(float(1 << n_q)), atol=1e-13):
        return [("h", (j,), ()) for j in range(n_q)], 0.0
    e0 = np.zeros(1 << n_q, dtype=float)
    e0[0] = 1.0
    if np.allclose(vec, e0, atol=1e-13):
        return [], 0.0

    prep_qc = build_mottonen_prep_circuit(np.abs(vec), name="AdiabaticInit")
    host_qc = QuantumCircuit(n_q)
    host_qc.compose(prep_qc, qubits=list(reversed(range(n_q))), inplace=True)
    ir_p = qiskit_to_ir(host_qc, optimization_level=0)
    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = [
        (inst.name, tuple(int(q) for q in inst.qubits), tuple(float(p) for p in inst.params))
        for inst in ir_p.instructions
    ]
    gp = float(ir_p.global_phase)
    if np.any(vec < -1e-13):
        sgn_phases = np.where(vec < -1e-13, math.pi, 0.0)
        s_ops, s_gp = _walsh_diagonal_phase_ops(sgn_phases, list(range(n_q)))
        ops.extend(s_ops)
        gp += float(s_gp)
    return ops, gp


def build_adiabatic_elementary_tape(
    params: AdiabaticAlgorithmsParams,
    hp: AdiabaticAlgorithmsHyperparams,
    resolved: dict[str, Any],
    method: str,
) -> dict[str, Any]:
    """Construct the canonical SDK-independent elementary ``{h, x, s, sdg, rx, ry, rz, cx}``
    gate sequence, symbolic/numeric schedule, ancilla contract, and metadata for all 11
    *Adiabatic Algorithms* synthesis strategies.
    """
    n_q = int(resolved["num_qubits_n"])
    pt = str(resolved["problem_type"])
    m_steps = int(
        params.adiabatic_steps
        if params.adiabatic_steps is not None
        else (hp.adiabatic_steps if hp.adiabatic_steps is not None else resolved["default_adiabatic_steps"])
    )

    t_in = params.evolution_time if params.evolution_time is not None else resolved["evolution_time_expr"]
    has_sym_t = isinstance(t_in, sp.Basic) and len(t_in.free_symbols) > 0
    is_symbolic = bool(has_sym_t or hp.symbolic_parameters)
    t_expr: Any = (
        t_in
        if has_sym_t
        else (sp.Symbol("evolution_time", real=True) if hp.symbolic_parameters else float(t_in))
    )
    t_num_ref = float(resolved["default_evolution_time"]) if is_symbolic else float(t_expr)

    ops: list[tuple[str, tuple[int, ...], tuple[Any, ...]]] = []
    gp: Any = 0.0
    extra_meta: dict[str, Any] = {
        "adiabatic_steps": m_steps,
        "evolution_time": t_num_ref,
    }

    # ------------------------------------------------------------------
    # Strategy 11: semiclassical_adiabatic_gap_interferometer (2Q Zero-Toffoli)
    # ------------------------------------------------------------------
    if method == "semiclassical_adiabatic_gap_interferometer":
        if not resolved.get("parametric_only", False) and n_q <= 8:
            ex_s = evaluate_adiabatic_instance_exact(resolved, evolution_time=t_num_ref, adiabatic_steps=m_steps)
            target_e = float(ex_s["adiabatic_expected_energy"])
            e0_ref = float(ex_s["exact_ground_energy"])
        else:
            target_e = -1.0
            e0_ref = -1.0

        r_scale = max(1.0, 1.25 * abs(target_e), abs(e0_ref))
        ratio = max(-1.0, min(1.0, target_e / r_scale))

        ops.append(("h", (0,), ()))
        ops.append(("cx", (0, 1), ()))
        if is_symbolic:
            ops.append(("rz", (1,), ((ratio / max(1.0, t_num_ref)) * t_expr,)))
        else:
            phi_num = math.asin(ratio) if params.quadrature == "imag" else math.acos(ratio)
            ops.append(("rz", (1,), (phi_num,)))
        ops.append(("cx", (0, 1), ()))
        if params.quadrature == "imag":
            ops.append(("sdg", (0,), ()))
        ops.append(("h", (0,), ()))

        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        return {
            "num_qubits": 2,
            "ops": ops,
            "global_phase": 0.0,
            "data_qubits": data_qs,
            "ancilla_contract": anc_contract,
            "output_encoding": "hadamard_overlap",
            "rescaling_factor": r_scale,
            "is_symbolic": is_symbolic,
            "evolution_time_numeric": t_num_ref,
            "adiabatic_steps": m_steps,
            "extra_meta": extra_meta,
        }

    if resolved.get("parametric_only", False):
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-scale parametric benchmark (n={n_q}); "
            "use compilation_mode='resource_only', estimate_adiabatic_algorithms_resources(...), "
            "analyze_adiabatic_algorithms(...), or method='semiclassical_adiabatic_gap_interferometer'."
        )

    built = build_adiabatic_hamiltonian_endpoint_matrices(resolved, catalyst_strength=hp.catalyst_strength)
    tot_q = int(built["total_qubits"])
    kappa = float(built.get("condition_number_kappa", 4.0))
    dt_expr = t_expr / float(m_steps)

    # Initial state preparation
    init_ops, init_gp = _real_state_prep_elementary_ops(built["psi_init"], tot_q)
    ops.extend(init_ops)
    gp = gp + init_gp

    # 1. Stoquastic / Smooth / Non-Stoquastic Catalyst / Yan-Sinitsyn Ising & Combinatorial Family
    if pt in ("stoquastic_ising_optimization", "non_stoquastic_catalyzed_optimization", "graph_combinatorial_embedding"):
        z_terms = resolved.get("ising_z_terms") or []
        cat_couplings = (
            resolved.get("catalyst_xx_couplings") or [(j, j + 1, hp.catalyst_strength) for j in range(tot_q - 1)]
            if (method == "non_stoquastic_catalyst_aqa" or pt == "non_stoquastic_catalyzed_optimization")
            else []
        )

        for k_step in range(m_steps):
            s_mid = (k_step + 0.5) / float(m_steps)
            w0, wp, wc = _schedule_weights_for_method(method, s_mid, num_qubits=tot_q, kappa=kappa)
            if pt == "non_stoquastic_catalyzed_optimization" and method != "non_stoquastic_catalyst_aqa":
                wc = s_mid * (1.0 - s_mid)

            # Half-step H_0 = sum_j 0.5*(I - X_j): exp(-i * (0.5*dt*w0) * 0.5*(I - X_j)) = e^{-i*0.25*dt*w0} RX(-0.5*dt*w0)
            a0 = 0.5 * w0 * dt_expr
            for j in range(tot_q):
                ops.append(("rx", (j,), (-a0,)))
                gp = gp - 0.5 * a0

            if wc > 1e-15 and cat_couplings:
                ac = 0.5 * wc * dt_expr
                for u_i, v_i, j_c in cat_couplings:
                    ui, vi = int(u_i), int(v_i)
                    ops.append(("h", (ui,), ()))
                    ops.append(("h", (vi,), ()))
                    ops.append(("cx", (ui, vi), ()))
                    ops.append(("rz", (vi,), ((2.0 * abs(float(j_c))) * ac,)))
                    ops.append(("cx", (ui, vi), ()))
                    ops.append(("h", (ui,), ()))
                    ops.append(("h", (vi,), ()))

            # Full-step diagonal H_P = sum_S c_S Z_S
            ap = wp * dt_expr
            for qs, cf in z_terms:
                if abs(cf) <= 1e-15:
                    continue
                if len(qs) == 0:
                    gp = gp - float(cf) * ap
                elif len(qs) == 1:
                    ops.append(("rz", (qs[0],), ((2.0 * float(cf)) * ap,)))
                else:
                    for c_i in range(len(qs) - 1):
                        ops.append(("cx", (qs[c_i], qs[c_i + 1]), ()))
                    ops.append(("rz", (qs[-1],), ((2.0 * float(cf)) * ap,)))
                    for c_i in range(len(qs) - 2, -1, -1):
                        ops.append(("cx", (qs[c_i], qs[c_i + 1]), ()))

            if wc > 1e-15 and cat_couplings:
                ac = 0.5 * wc * dt_expr
                for u_i, v_i, j_c in cat_couplings:
                    ui, vi = int(u_i), int(v_i)
                    ops.append(("h", (ui,), ()))
                    ops.append(("h", (vi,), ()))
                    ops.append(("cx", (ui, vi), ()))
                    ops.append(("rz", (vi,), ((2.0 * abs(float(j_c))) * ac,)))
                    ops.append(("cx", (ui, vi), ()))
                    ops.append(("h", (ui,), ()))
                    ops.append(("h", (vi,), ()))

            # Second half-step H_0
            for j in range(tot_q):
                ops.append(("rx", (j,), (-a0,)))
                gp = gp - 0.5 * a0

    # 2. Roland & Cerf Local Adiabatic Search [98, 190]
    elif pt == "local_adiabatic_unstructured_search":
        dim = 1 << tot_q
        w_idx = int(built["marked_index"])
        zero_proj_diag = np.ones(dim, dtype=float)
        zero_proj_diag[0] = 0.0  # (I - |0^n><0^n|)
        target_proj_diag = np.ones(dim, dtype=float)
        target_proj_diag[w_idx] = 0.0  # (I - |w><w|)
        wires_all = list(range(tot_q))

        for k_step in range(m_steps):
            s_mid = (k_step + 0.5) / float(m_steps)
            w0, wp, _ = _schedule_weights_for_method(method, s_mid, num_qubits=tot_q, kappa=kappa)

            # Half-step H_0 = H^{\otimes n} (I - |0^n><0^n|) H^{\otimes n}
            for j in wires_all:
                ops.append(("h", (j,), ()))
            d0_ops, d0_gp = _walsh_diagonal_phase_ops(-zero_proj_diag, wires_all, scale_expr=0.5 * w0 * dt_expr)
            ops.extend(d0_ops)
            gp = gp + d0_gp
            for j in wires_all:
                ops.append(("h", (j,), ()))

            # Full-step H_P = I - |w><w|
            dp_ops, dp_gp = _walsh_diagonal_phase_ops(-target_proj_diag, wires_all, scale_expr=wp * dt_expr)
            ops.extend(dp_ops)
            gp = gp + dp_gp

            # Second half-step H_0
            for j in wires_all:
                ops.append(("h", (j,), ()))
            ops.extend(d0_ops)
            gp = gp + d0_gp
            for j in wires_all:
                ops.append(("h", (j,), ()))

    # 3. Quantum Hamiltonian Descent (QHD) Split-Operator QFT Tunneling [529, 530]
    elif pt == "quantum_hamiltonian_descent":
        d_qhd = int(built["qhd_dimension_d"])
        b_qhd = int(built["qhd_bits_per_dim"])
        fx_full = built["diagonal_hp"]
        half_l = float(resolved["qhd_box_half_width"])
        ng_1d = 1 << b_qhd
        xs_1d = np.linspace(-half_l, half_l, ng_1d, endpoint=False)
        freqs_1d = np.fft.fftfreq(ng_1d, d=float(xs_1d[1] - xs_1d[0])) * (2.0 * math.pi)
        kin_1d = 0.5 * (freqs_1d ** 2)
        wires_all = list(range(tot_q))

        for k_step in range(m_steps):
            s_mid = (k_step + 0.5) / float(m_steps)
            w_kin, w_pot, _ = _schedule_weights_for_method(method, s_mid, num_qubits=tot_q, kappa=kappa)

            # Half-step kinetic operator across each coordinate via QFT_1d -> Walsh kinetic phases -> QFT_1d^\dagger
            for coord in range(d_qhd):
                c_wires = list(range(coord * b_qhd, (coord + 1) * b_qhd))
                qft_ops, qft_gp = _qft_big_endian_elementary_ops(c_wires, inverse=False)
                iqft_ops, iqft_gp = _qft_big_endian_elementary_ops(c_wires, inverse=True)
                k_ops, k_gp = _walsh_diagonal_phase_ops(-kin_1d, c_wires, scale_expr=0.5 * w_kin * dt_expr)
                ops.extend(qft_ops)
                ops.extend(k_ops)
                ops.extend(iqft_ops)
                gp = gp + qft_gp + k_gp + iqft_gp

            # Full-step nonconvex potential exp(-i * dt * w_pot * f(x))
            p_ops, p_gp = _walsh_diagonal_phase_ops(-fx_full, wires_all, scale_expr=w_pot * dt_expr)
            ops.extend(p_ops)
            gp = gp + p_gp

            # Second half-step kinetic operator
            for coord in range(d_qhd):
                c_wires = list(range(coord * b_qhd, (coord + 1) * b_qhd))
                qft_ops, qft_gp = _qft_big_endian_elementary_ops(c_wires, inverse=False)
                iqft_ops, iqft_gp = _qft_big_endian_elementary_ops(c_wires, inverse=True)
                k_ops, k_gp = _walsh_diagonal_phase_ops(-kin_1d, c_wires, scale_expr=0.5 * w_kin * dt_expr)
                ops.extend(qft_ops)
                ops.extend(k_ops)
                ops.extend(iqft_ops)
                gp = gp + qft_gp + k_gp + iqft_gp

    # 4. General Hermitian Pauli-Trotterized Systems (Costa-An-Lin ALS [494, 517], PageRank [176],
    #    Somma-Boixo Gap Amplification [184], and Aharonov et al. Feynman Clock [97])
    else:
        h0 = built["H0"]
        hp_mat = built["HP"]
        h_cat_mat = built["H_cat"]
        for k_step in range(m_steps):
            s_mid = (k_step + 0.5) / float(m_steps)
            w0, wp, wc = _schedule_weights_for_method(method, s_mid, num_qubits=tot_q, kappa=kappa)
            h_step = PauliHamiltonian.from_matrix(w0 * h0 + wp * hp_mat + wc * h_cat_mat)
            for term in h_step.terms:
                gp = gp + _append_pauli_string_exp_ops(ops, term.pauli, float(np.real(term.coeff)), dt_expr)

    gp_num = 0.0 if is_symbolic else float(gp)
    return {
        "num_qubits": tot_q,
        "ops": ops,
        "global_phase": gp_num,
        "data_qubits": tuple(range(tot_q)),
        "ancilla_contract": AncillaContract(),
        "output_encoding": "adiabatic_ground_state",
        "rescaling_factor": 1.0,
        "is_symbolic": is_symbolic,
        "evolution_time_numeric": t_num_ref,
        "adiabatic_steps": m_steps,
        "extra_meta": extra_meta,
    }


def compile_qiskit_adiabatic_algorithms(config: TQGConfig) -> CompiledSubroutine:
    """Compile *Adiabatic Algorithms* (`adiabatic_algorithms`) natively in Qiskit."""
    params = AdiabaticAlgorithmsParams.from_dict(config.parameters)
    hp = AdiabaticAlgorithmsHyperparams.from_dict(config.hyperparameters)
    eff_steps = params.adiabatic_steps if params.adiabatic_steps is not None else hp.adiabatic_steps
    resolved = resolve_adiabatic_algorithms_specification(
        params.instance,
        problem_type=params.problem_type,
        num_qubits_n=params.num_qubits_n,
        ising_z_terms=params.ising_z_terms,
        catalyst_xx_couplings=params.catalyst_xx_couplings,
        marked_bitstring=params.marked_bitstring,
        linear_matrix=params.linear_matrix,
        rhs_vector=params.rhs_vector,
        directed_web_edges=params.directed_web_edges,
        pagerank_damping_alpha=params.pagerank_damping_alpha,
        qhd_dimension_d=params.qhd_dimension_d,
        qhd_bits_per_dim=params.qhd_bits_per_dim,
        evolution_time=params.evolution_time,
        adiabatic_steps=eff_steps,
    )
    method = resolve_auto_adiabatic_method(params, hp, resolved)
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_adiabatic_algorithms_resources

        rep = estimate_adiabatic_algorithms_resources(
            resolved,
            adiabatic_steps=eff_steps,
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

    tape = build_adiabatic_elementary_tape(params, hp, resolved, method)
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
            raise ValueError(f"Unexpected Adiabatic Algorithms tape instruction '{g_name}'.")

    if not tape["is_symbolic"]:
        qc.global_phase += float(tape["global_phase"])

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "problem_type": pt,
        "num_qubits_n": int(resolved["num_qubits_n"]),
        "quadrature": params.quadrature,
        "complexity_profile": estimate_adiabatic_algorithms_complexity_profile(
            resolved,
            error_budget=hp.error_budget,
        ),
    }

    if hp.compute_exact_reference and not tape["is_symbolic"] and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_adiabatic_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                evolution_time=tape["evolution_time_numeric"],
                adiabatic_steps=tape["adiabatic_steps"],
                rescaling_factor=tape["rescaling_factor"],
                output_encoding=tape["output_encoding"],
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
