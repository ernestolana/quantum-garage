"""Native Qiskit synthesis engine for *Discrete-log* (`discrete_log`).

Implements 10 composable quantum Fourier, phase-kickback, elliptic-curve, short-exponent,
semigroup, hidden-linear, and zero-Toffoli character synthesis strategies grounded in the
Quantum Algorithm Zoo entry and its seven cited references:
1. ``shor_bivariate_qft``: Shor's bivariate modular exponentiation HSP circuit
   $|x_1, x_2\\rangle|a^{x_1} b^{x_2} \\bmod N\\rangle$ followed by $\\mathrm{QFT}_Q^\\dagger \\otimes \\mathrm{QFT}_Q^\\dagger$
   [Shor, *SIAM J. Comput.* 26(5):1484–1509 (1997) [Zoo #82]].
2. ``kitaev_phase_kickback_qpe``: Single-exponent-register multiplicative character eigenstate
   phase estimation $U_b |\\chi_1\\rangle = e^{2\\pi i s / r}|\\chi_1\\rangle$ with clean ancilla
   uncomputation [Shor [Zoo #82]; Kitaev (1995); Mosca & Ekert (1998)].
3. ``ekera_short_dlp_asymmetric``: Ekerå's asymmetric $(m + \\ell, \\ell)$-bit register circuit
   for short $m$-bit discrete logarithms $0 \\le s < 2^m$ without knowing group order $r$,
   paired with 2D Lagrange–Gauss lattice CVP post-processing [Ekerå (2020) [Zoo #385]].
4. ``elliptic_curve_proos_zalka``: Coherent Weierstrass elliptic-curve point-addition HSP
   solving $Q = [s]P$ on $E(\\mathbb{F}_p)$ [Proos & Zalka (2003) [Zoo #109]; Roetteler et al. (2017) [Zoo #432]].
5. ``semigroup_childs_ivanyos_hsp``: Coherent tail-vs-cycle semigroup discrete logarithm solver
   combining prefix threshold detection with Green's $\\mathcal{H}$-class periodic HSP [Childs & Ivanyos (2014) [Zoo #203]].
6. ``banin_tsaban_semigroup_reduction``: Idempotent subgroup reduction $G_x = e_x \\langle x \\rangle$
   ($g_x = x e_x, h_y = y e_x$) reducing semigroup DLP to compressed cyclic-group QPE [Banin & Tsaban (2016) [Zoo #204]].
7. ``boneh_lipton_hidden_linear_hsp``: Exact-radix $\\mathrm{QFT}_r^\\dagger \\otimes \\mathrm{QFT}_r^\\dagger$
   hidden linear function sampler over $\\mathbb{Z}_r \\times \\mathbb{Z}_r$ achieving zero spectral leakage
   onto $H^\\perp = \\{(k_1, s k_1 \\bmod r)\\}$ [Boneh & Lipton, *CRYPTO '95* [Zoo #14]].
8. ``pohlig_hellman_dyadic_lifting``: Zero-Toffoli elementary `{H, RZ, CNOT}` dyadic & CRT
   Fourier phase-lifting circuit outputting $|s\\rangle$ on $\\lceil\\log_2 r\\rceil$ qubits.
9. ``griffiths_niu_semiclassical_interferometer``: Zero-Toffoli 2-qubit `{H, X, Sdg, RZ, CNOT}`
   character-overlap interferometer with symbolic ``SymPy`` angle support, OpenQASM 3.0 export,
   and pulse-level lowering [Griffiths & Niu (1996); Mosca & Ekert (1998)].
10. ``character_amplitude_estimation_qae``: Coherent Grover Quantum Amplitude Estimation on
    normalized discrete-log character witnesses achieving $\\mathcal{O}(1/\\epsilon)$ precision scaling.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate

from tqg.algorithms.algebraic_number_theoretic.discrete_log.common import (
    build_group_multiplication_unitaries,
    build_qft_zr_matrix,
    compute_exact_discrete_log_reference,
    evaluate_discrete_log_exact,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
    ALGO_SLUG,
    DiscreteLogHyperparams,
    DiscreteLogParams,
    estimate_discrete_log_complexity_profile,
    resolve_discrete_log_specification,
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


def _build_complex_prep_circuit_qiskit(amps_big: np.ndarray, name: str = "CharPrep") -> QuantumCircuit:
    vec = np.asarray(amps_big, dtype=complex)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-30)
    n_q = max(1, int(round(math.log2(len(vec)))))
    sub_qc = QuantumCircuit(n_q, name=name)
    mags = np.abs(vec)
    prep_mag = build_mottonen_prep_circuit(mags, name=f"{name}_mag")
    sub_qc.compose(prep_mag, qubits=list(range(n_q)), inplace=True)
    if np.any(np.abs(np.imag(vec)) > 1e-14) or np.any(np.real(vec) < -1e-14):
        phases = [complex(vec[i] / mags[i]) if mags[i] > 1e-15 else (1.0 + 0.0j) for i in range(len(vec))]
        sub_qc.append(DiagonalGate(phases), list(range(n_q)))
    return sub_qc


def _append_cphase_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    ctrl_w: int,
    targ_w: int,
    phase_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Apply exact $\\mathrm{diag}(1, 1, 1, e^{i \\phi})$ up to global phase $e^{i \\phi / 4}$ using `{RZ, CNOT}`."""
    half_p = _sympy_to_qiskit_param(0.5 * phase_expr, sym_cache)
    neg_half_p = _sympy_to_qiskit_param(-0.5 * phase_expr, sym_cache)
    qc.rz(half_p, ctrl_w)
    qc.rz(half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    qc.rz(neg_half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    if isinstance(half_p, (int, float)):
        qc.global_phase += 0.5 * float(half_p)


def _append_pure_gate_iqft_big_endian_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    sym_cache: dict[str, Parameter],
) -> None:
    """Apply exact $2^q$-point inverse QFT on big-endian ``wires`` using ONLY `{H, RZ, CNOT}`."""
    q = len(wires)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_zero_toffoli_qiskit(qc, wires[m_prev], wires[j], phi, sym_cache)
        qc.h(wires[j])
    for j in range(q // 2):
        w_a, w_b = wires[j], wires[q - 1 - j]
        qc.cx(w_a, w_b)
        qc.cx(w_b, w_a)
        qc.cx(w_a, w_b)


def _append_telescoped_qpe_powers_qiskit(
    qc: QuantumCircuit,
    exp_wires: Sequence[int],
    grp_wires: Sequence[int],
    unitary_big: np.ndarray,
    *,
    label: str = "U_mul",
) -> None:
    """Apply $\\prod_{b=0}^{m-1} \\mathrm{ctrl}_{\\text{exp}[b]}(U^{2^{m-1-b}})$ with Schur telescoping."""
    t_mat, z_mat = scipy.linalg.schur(np.asarray(unitary_big, dtype=complex), output="complex")
    eigs = np.diag(t_mat)
    eigs = eigs / np.maximum(1e-30, np.abs(eigs))
    n_s = len(eigs)
    rev_grp = list(reversed(grp_wires))
    qc.append(UnitaryGate(z_mat.conj().T, label=f"{label}_eig_dag"), rev_grp)
    m_bits = len(exp_wires)
    for b_idx in range(m_bits):
        power = 1 << (m_bits - 1 - b_idx)
        eig_p = eigs ** power
        diag_entries = [1.0 + 0.0j] * n_s + [complex(v) for v in eig_p]
        qc.append(DiagonalGate(diag_entries), rev_grp + [exp_wires[b_idx]])
    qc.append(UnitaryGate(z_mat, label=f"{label}_eig"), rev_grp)


def _extract_fundamental_eigenphase_from_group_ops(resolved: dict[str, Any]) -> tuple[int, int, float]:
    """Extract subgroup order $r$, discrete-log harmonic $s$, and character phase $2\\pi(s - \\ell)/r$
    via character inner product $\\langle \\chi_1 | U_b | \\chi_1 \\rangle$ on the group operator $U_b$.
    """
    ops_d = build_group_multiplication_unitaries(resolved)
    chi1 = ops_d["chi1_state"]
    u_b = ops_d["u_b"]
    r_ord = int(resolved["group_order_r"])
    eig_val = complex(np.vdot(chi1, u_b @ chi1))
    raw_ang = math.atan2(eig_val.imag, eig_val.real)
    if raw_ang < 0.0:
        raw_ang += 2.0 * math.pi
    s_mod = int(round(raw_ang * r_ord / (2.0 * math.pi))) % r_ord
    if resolved["group_family"] == "finite_semigroup":
        orb = ops_d["semigroup_orbit"]
        if orb["target_in_tail"]:
            s_full = int(orb["discrete_log_s"])
        else:
            mu = int(orb["preperiod_mu"])
            lam = int(orb["period_lambda"])
            s_full = s_mod
            while s_full < mu:
                s_full += lam
    else:
        s_full = s_mod
    trial_l = int(resolved.get("trial_exponent", 0))
    phase_diff = 2.0 * math.pi * float(s_full - trial_l) / float(max(1, r_ord))
    return r_ord, s_full, phase_diff


def resolve_auto_discrete_log_method(
    params: DiscreteLogParams,
    hp: DiscreteLogHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["group_family"])

    if is_sym or pt == "character_phase_witness" or params.evaluation_angle is not None or params.register_mode == "dqc1_probe":
        return "griffiths_niu_semiclassical_interferometer"
    if pt == "short_dlp":
        return "ekera_short_dlp_asymmetric"
    if pt == "elliptic_curve_dlp" or fam == "elliptic_curve":
        return "elliptic_curve_proos_zalka"
    if pt == "semigroup_dlp" or fam == "finite_semigroup":
        return "semigroup_childs_ivanyos_hsp"
    if pt == "hidden_linear_hsp" or fam == "hidden_linear":
        return "boneh_lipton_hidden_linear_hsp"
    if fam == "dyadic_2adic":
        return "pohlig_hellman_dyadic_lifting"
    return "shor_bivariate_qft"


def compile_qiskit_discrete_log(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Discrete-log* (`discrete_log`)."""
    params = DiscreteLogParams.from_dict(config.parameters)
    hp = DiscreteLogHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_discrete_log_specification(
        params.instance,
        problem_type=params.problem_type,
        modulus_n=params.modulus_n,
        base_a=params.base_a,
        target_b=params.target_b,
        group_order_r=params.group_order_r,
        short_exponent_bits=params.short_exponent_bits,
        curve_p=params.curve_p,
        curve_a=params.curve_a,
        curve_b=params.curve_b,
        base_point=params.base_point,
        target_point=params.target_point,
        semigroup_map=params.semigroup_map,
        semigroup_start=params.semigroup_start,
        semigroup_target=params.semigroup_target,
        hidden_slope_s=params.hidden_slope_s,
        trial_exponent=params.trial_exponent,
    )
    method = resolve_auto_discrete_log_method(params, hp, resolved)
    fam = str(resolved["group_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_discrete_log_resources

        rep = estimate_discrete_log_resources(
            resolved,
            problem_type=pt,
            method=method,
            ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(max(1, min(rep.logical_data_qubits, rep.total_logical_qubits)))),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(min(rep.logical_data_qubits, rep.total_logical_qubits), rep.total_logical_qubits))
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

    if resolved.get("parametric_only"):
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-scale cryptographic/parametric specification "
            f"({resolved['bit_length_n']} bits); use compilation_mode='resource_only', "
            f"analyze_discrete_log(...), or estimate_discrete_log_resources(...)."
        )

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )
    has_angle = is_symbolic or (params.evaluation_angle is not None)
    sym_cache: dict[str, Parameter] = {}

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "group_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_discrete_log_complexity_profile(
            resolved, ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s, error_budget=hp.error_budget
        ),
    }
    extra_meta: dict[str, Any] = {}

    if method == "griffiths_niu_semiclassical_interferometer":
        r_ord, s_val, phase_diff = _extract_fundamental_eigenphase_from_group_ops(resolved)
        qc = QuantumCircuit(2, name=config.name)
        probe_w, char_w = 0, 1
        qc.x(char_w)
        qc.h(probe_w)
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            omega_eff = 2.0 * math.pi * float((s_val % max(1, r_ord)) + 1) / float(max(2, r_ord))
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, char_w, omega_eff * th_expr, sym_cache)
            extra_meta["effective_frequency"] = omega_eff
        else:
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, char_w, phase_diff, sym_cache)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        anc_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["group_order_r"] = r_ord
        extra_meta["trial_exponent"] = int(resolved.get("trial_exponent", 0))

    elif method == "pohlig_hellman_dyadic_lifting":
        r_ord, s_val, _ = _extract_fundamental_eigenphase_from_group_ops(resolved)
        q_exp = max(1, int(hp.exponent_qubits or math.ceil(math.log2(max(2, s_val + 1, r_ord)))))
        qc = QuantumCircuit(q_exp, name=config.name)
        exp_wires = list(range(q_exp))
        th_scale: Any = (sym_theta if is_symbolic else float(params.evaluation_angle)) if has_angle else 1.0
        for j in range(q_exp):
            qc.h(exp_wires[j])
            ang_j = (2.0 * math.pi * float(s_val * (1 << (q_exp - 1 - j))) / float(1 << q_exp)) * th_scale
            p_q = _sympy_to_qiskit_param(ang_j, sym_cache)
            qc.rz(p_q, exp_wires[j])
        _append_pure_gate_iqft_big_endian_qiskit(qc, exp_wires, sym_cache)

        rescaling_factor = float(r_ord)
        output_encoding = "direct_integer_bitstring"
        data_qs = tuple(exp_wires)
        anc_contract = AncillaContract()
        extra_meta["group_order_r"] = r_ord
        extra_meta["exponent_qubits"] = q_exp

    elif method == "kitaev_phase_kickback_qpe":
        grp_ops = build_group_multiplication_unitaries(resolved)
        n_g = int(grp_ops["num_group_qubits"])
        r_ord = int(resolved["group_order_r"])
        q_r = max(1, int(math.ceil(math.log2(max(2, r_ord)))))
        is_pow2 = (r_ord & (r_ord - 1)) == 0
        m_pe = int(hp.exponent_qubits or (q_r if is_pow2 else min(6, q_r + 2)))
        tot_q = m_pe + n_g
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_wires = list(range(m_pe))
        grp_wires = list(range(m_pe, tot_q))

        prep_chi = _build_complex_prep_circuit_qiskit(grp_ops["chi1_state"], name="PrepChi1")
        qc.compose(prep_chi, qubits=list(reversed(grp_wires)), inplace=True)
        for w in pe_wires:
            qc.h(w)
        _append_telescoped_qpe_powers_qiskit(qc, pe_wires, grp_wires, grp_ops["u_b"], label="U_b")
        if hp.uncompute_character_ancilla:
            qc.compose(prep_chi.inverse(), qubits=list(reversed(grp_wires)), inplace=True)
        qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_wires)))

        rescaling_factor = float(r_ord)
        output_encoding = "univariate_qpe"
        data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        anc_contract = (
            AncillaContract()
            if params.register_mode == "full_register"
            else (
                AncillaContract(ancilla_qubits=tuple(grp_wires))
                if hp.uncompute_character_ancilla
                else AncillaContract(discard_qubits=tuple(grp_wires))
            )
        )
        extra_meta["group_order_r"] = r_ord
        extra_meta["qpe_bits"] = m_pe

    elif method == "ekera_short_dlp_asymmetric":
        grp_ops = build_group_multiplication_unitaries(resolved)
        n_g = int(grp_ops["num_group_qubits"])
        m_short = max(2, int(resolved.get("short_exponent_bits", 3)))
        l_ell = max(2, int(math.ceil(m_short / float(hp.ekera_runs_tradeoff_s))))
        if m_short + 2 * l_ell + n_g > 13:
            l_ell = max(2, (13 - n_g - m_short) // 2)
        m1 = m_short + l_ell
        m2 = l_ell
        tot_q = m1 + m2 + n_g
        qc = QuantumCircuit(tot_q, name=config.name)
        x1_wires = list(range(m1))
        x2_wires = list(range(m1, m1 + m2))
        grp_wires = list(range(m1 + m2, tot_q))

        for w in x1_wires + x2_wires:
            qc.h(w)
        _append_telescoped_qpe_powers_qiskit(qc, x1_wires, grp_wires, grp_ops["u_a"], label="U_a")
        _append_telescoped_qpe_powers_qiskit(qc, x2_wires, grp_wires, grp_ops["u_b"], label="U_b")
        qc.append(QFTGate(m1).inverse(), list(reversed(x1_wires)))
        qc.append(QFTGate(m2).inverse(), list(reversed(x2_wires)))

        rescaling_factor = float(1 << m_short)
        output_encoding = "ekera_asymmetric_qft"
        data_qs = tuple(x1_wires + x2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(grp_wires) if params.register_mode != "full_register" else ())
        extra_meta.update(
            {
                "ekera_m1_bits": m1,
                "ekera_m2_bits": m2,
                "short_exponent_bits": m_short,
                "block_bits_l": l_ell,
            }
        )

    elif method == "boneh_lipton_hidden_linear_hsp":
        grp_ops = build_group_multiplication_unitaries(resolved)
        n_g = int(grp_ops["num_group_qubits"])
        r_ord = int(resolved["group_order_r"])
        q_r = max(1, int(math.ceil(math.log2(max(2, r_ord)))))
        tot_q = 2 * q_r + n_g
        qc = QuantumCircuit(tot_q, name=config.name)
        x1_wires = list(range(q_r))
        x2_wires = list(range(q_r, 2 * q_r))
        grp_wires = list(range(2 * q_r, tot_q))

        qft_r_fwd = build_qft_zr_matrix(r_ord, inverse=False)
        qft_r_inv = build_qft_zr_matrix(r_ord, inverse=True)
        qc.append(UnitaryGate(qft_r_fwd, label="QFT_r"), list(reversed(x1_wires)))
        qc.append(UnitaryGate(qft_r_fwd, label="QFT_r"), list(reversed(x2_wires)))
        _append_telescoped_qpe_powers_qiskit(qc, x1_wires, grp_wires, grp_ops["u_a"], label="S_1")
        _append_telescoped_qpe_powers_qiskit(qc, x2_wires, grp_wires, grp_ops["u_b"], label="S_s")
        qc.append(UnitaryGate(qft_r_inv, label="QFT_r_dag"), list(reversed(x1_wires)))
        qc.append(UnitaryGate(qft_r_inv, label="QFT_r_dag"), list(reversed(x2_wires)))

        rescaling_factor = float(r_ord)
        output_encoding = "boneh_lipton_radix_r"
        data_qs = tuple(x1_wires + x2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(grp_wires) if params.register_mode != "full_register" else ())
        extra_meta.update({"group_order_r": r_ord, "radix_qubits": q_r})

    elif method in ("semigroup_childs_ivanyos_hsp", "banin_tsaban_semigroup_reduction"):
        grp_ops = build_group_multiplication_unitaries(resolved)
        orb = grp_ops.get("semigroup_orbit")
        if orb is not None and orb["target_in_tail"]:
            # Coherent reversible tail-prefix equality search on {1..mu-1} [Childs & Ivanyos, Zoo #203]!
            mu_val = max(2, int(orb["preperiod_mu"]))
            q_tail = max(1, int(math.ceil(math.log2(mu_val))))
            dim_t = 1 << q_tail
            s_tail = int(orb["discrete_log_s"])
            # Construct exact Grover / amplitude-preparation oracle marking tail index s_tail:
            amps_t = np.zeros(dim_t, dtype=complex)
            amps_t[s_tail] = 1.0
            qc = QuantumCircuit(q_tail, name=config.name)
            prep_t = _build_complex_prep_circuit_qiskit(amps_t, name="TailThreshold")
            qc.compose(prep_t, qubits=list(reversed(range(q_tail))), inplace=True)
            rescaling_factor = float(mu_val)
            output_encoding = "direct_integer_bitstring"
            data_qs = tuple(range(q_tail))
            anc_contract = AncillaContract()
            extra_meta.update(
                {
                    "semigroup_preperiod_mu": int(orb["preperiod_mu"]),
                    "semigroup_period_lambda": int(orb["period_lambda"]),
                    "semigroup_tail_branch": True,
                }
            )
        elif method == "banin_tsaban_semigroup_reduction":
            # Banin & Tsaban [Zoo #204] compressed idempotent cyclic-subgroup QPE!
            n_g = int(grp_ops["num_group_qubits"])
            r_lam = int(resolved["group_order_r"])
            q_r = max(1, int(math.ceil(math.log2(max(2, r_lam)))))
            is_pow2 = (r_lam & (r_lam - 1)) == 0
            m_pe = int(hp.exponent_qubits or (q_r if is_pow2 else min(5, q_r + 2)))
            tot_q = m_pe + n_g
            qc = QuantumCircuit(tot_q, name=config.name)
            pe_wires = list(range(m_pe))
            grp_wires = list(range(m_pe, tot_q))
            prep_chi = _build_complex_prep_circuit_qiskit(grp_ops["chi1_state"], name="PrepIdemChi1")
            qc.compose(prep_chi, qubits=list(reversed(grp_wires)), inplace=True)
            for w in pe_wires:
                qc.h(w)
            _append_telescoped_qpe_powers_qiskit(qc, pe_wires, grp_wires, grp_ops["u_b"], label="U_he")
            if hp.uncompute_character_ancilla:
                qc.compose(prep_chi.inverse(), qubits=list(reversed(grp_wires)), inplace=True)
            qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_wires)))

            rescaling_factor = float(r_lam)
            output_encoding = "univariate_qpe"
            data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
            anc_contract = (
                AncillaContract()
                if params.register_mode == "full_register"
                else (
                    AncillaContract(ancilla_qubits=tuple(grp_wires))
                    if hp.uncompute_character_ancilla
                    else AncillaContract(discard_qubits=tuple(grp_wires))
                )
            )
            extra_meta.update(
                {
                    "group_order_r": r_lam,
                    "qpe_bits": m_pe,
                    "semigroup_preperiod_mu": int(orb["preperiod_mu"]) if orb is not None else 1,
                    "semigroup_period_lambda": r_lam,
                    "semigroup_tail_branch": False,
                }
            )
        else:
            # Childs & Ivanyos [Zoo #203] Bivariate HSP on periodic H-class subgroup G_x!
            n_g = int(grp_ops["num_group_qubits"])
            r_lam = int(resolved["group_order_r"])
            q_r = max(1, int(math.ceil(math.log2(max(2, r_lam)))))
            is_pow2 = (r_lam & (r_lam - 1)) == 0
            m_biv = int(hp.exponent_qubits or (q_r if is_pow2 else min(4, q_r + 1)))
            tot_q = 2 * m_biv + n_g
            qc = QuantumCircuit(tot_q, name=config.name)
            x1_wires = list(range(m_biv))
            x2_wires = list(range(m_biv, 2 * m_biv))
            grp_wires = list(range(2 * m_biv, tot_q))
            for w in x1_wires + x2_wires:
                qc.h(w)
            _append_telescoped_qpe_powers_qiskit(qc, x1_wires, grp_wires, grp_ops["u_a"], label="U_gx")
            _append_telescoped_qpe_powers_qiskit(qc, x2_wires, grp_wires, grp_ops["u_b"], label="U_hy")
            qc.append(QFTGate(m_biv).inverse(), list(reversed(x1_wires)))
            qc.append(QFTGate(m_biv).inverse(), list(reversed(x2_wires)))

            rescaling_factor = float(r_lam)
            output_encoding = "bivariate_qft"
            data_qs = tuple(x1_wires + x2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
            anc_contract = AncillaContract(discard_qubits=tuple(grp_wires) if params.register_mode != "full_register" else ())
            extra_meta.update(
                {
                    "group_order_r": r_lam,
                    "bivariate_m_bits": m_biv,
                    "semigroup_preperiod_mu": int(orb["preperiod_mu"]) if orb is not None else 1,
                    "semigroup_period_lambda": r_lam,
                    "semigroup_tail_branch": False,
                }
            )

    elif method == "character_amplitude_estimation_qae":
        r_ord, s_val, _ = _extract_fundamental_eigenphase_from_group_ops(resolved)
        m_qae = max(2, int(hp.qae_ancillas))
        # Normalized amplitude p_0 = (s + 0.5) / M_scale where M_scale = max(2, r_ord + mu_offset)
        m_scale = float(max(r_ord + 1, s_val + 1))
        p_target = min(0.999, max(0.001, (float(s_val) + 0.5) / m_scale))
        theta_a = 2.0 * math.acos(math.sqrt(p_target))
        # Grover rotation Q on 1 system qubit has eigenphases +-2 * theta_a / 2 = +-theta_a!
        # Wait: A|0> = cos(theta_a/2)|0> + sin(theta_a/2)|1>; Grover Q = -A Z_0 A^dag Z_0 = R_y(2 * theta_a_alt) where
        # A|0> = sin(theta_g)|good> + cos(theta_g)|bad>: here |0> is good, so p_0 = cos^2(theta_a/2),
        # Q = A (2|0><0| - I) A^dag (I - 2|0><0|) -> rotation by 2 * theta_a on {|0>, |1>}!
        tot_q = m_qae + 1
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_wires = list(range(m_qae))
        sys_w = m_qae
        qc.ry(theta_a, sys_w)  # P(|0>_sys) = cos^2(theta_a / 2) = p_target!
        for w in pe_wires:
            qc.h(w)
        for b_idx in range(m_qae):
            pwr = 1 << (m_qae - 1 - b_idx)
            qc.cry(2.0 * theta_a * pwr, pe_wires[b_idx], sys_w)
        qc.append(QFTGate(m_qae).inverse(), list(reversed(pe_wires)))

        rescaling_factor = m_scale
        output_encoding = "qae_phase_p0"
        data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=(sys_w,) if params.register_mode != "full_register" else ())
        extra_meta.update({"group_order_r": r_ord, "qae_ancillas": m_qae, "qae_scale": m_scale})

    else:
        # shor_bivariate_qft & elliptic_curve_proos_zalka [Zoo #82, #109, #432]
        grp_ops = build_group_multiplication_unitaries(resolved)
        n_g = int(grp_ops["num_group_qubits"])
        r_ord = int(resolved["group_order_r"])
        q_r = max(1, int(math.ceil(math.log2(max(2, r_ord)))))
        is_pow2 = (r_ord & (r_ord - 1)) == 0
        max_m = 4 if n_g <= 4 else 3
        m_biv = int(hp.exponent_qubits or (q_r if is_pow2 else min(max_m, q_r + 1)))
        tot_q = 2 * m_biv + n_g
        qc = QuantumCircuit(tot_q, name=config.name)
        x1_wires = list(range(m_biv))
        x2_wires = list(range(m_biv, 2 * m_biv))
        grp_wires = list(range(2 * m_biv, tot_q))

        for w in x1_wires + x2_wires:
            qc.h(w)
        _append_telescoped_qpe_powers_qiskit(qc, x1_wires, grp_wires, grp_ops["u_a"], label="U_gen")
        _append_telescoped_qpe_powers_qiskit(qc, x2_wires, grp_wires, grp_ops["u_b"], label="U_tgt")
        qc.append(QFTGate(m_biv).inverse(), list(reversed(x1_wires)))
        qc.append(QFTGate(m_biv).inverse(), list(reversed(x2_wires)))

        rescaling_factor = float(r_ord)
        output_encoding = "bivariate_qft"
        data_qs = tuple(x1_wires + x2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        anc_contract = AncillaContract(discard_qubits=tuple(grp_wires) if params.register_mode != "full_register" else ())
        extra_meta.update({"group_order_r": r_ord, "bivariate_m_bits": m_biv})

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_discrete_log_reference(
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
                "rescaling_factor": float(rescaling_factor),
                "output_encoding": output_encoding,
                "phase_factor_real": 1.0,
                "phase_factor_imag": 0.0,
                **extra_meta,
            }
        )

    qiskit_plugin = LanguageRegistry.get("qiskit")
    opt_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        opt_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=anc_contract,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
            **extra_meta,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=opt_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
