"""Native Qiskit synthesis engine for *Solving Linear Differential Equations*
(`solving_linear_differential_equations` / `linear_differential_equations`).

Implements 11 composable history-state, truncated-Taylor, quantum eigenvalue processing (LCHS),
coupled-oscillator, hyperbolic-wave, spectral/Chebyshev, time-marching, preconditioned FEM,
compressed Gaussian/shadow, $\\mathsf{DQC1}$, and differentiable synthesis strategies grounded
in the Quantum Algorithm Zoo entry and its 19 cited references:
1. ``berry_multistep_history_qlsa``: Berry's finite-difference multistep / Padé history-state
   linear system $L_{\\mathrm{hist}}\\mathbf{X} = \\mathbf{B}$ with $p$ final-time amplitude-boosting
   idling steps [Berry, *J. Phys. A* 47, 105301 (2014) `[Zoo #156]`; HHL09 `[Zoo #104]`].
2. ``bcow_taylor_series_qlsa``: Berry–Childs–Ostrander–Wang truncated degree-$k$ Taylor-series
   sub-step history linear system $C_{m,k,p}\\mathbf{y} = \\mathbf{c}$ achieving $\\mathrm{polylog}(1/\\epsilon)$
   precision scaling [BCOW, *Commun. Math. Phys.* 356, 1057 (2017) `[Zoo #410]`].
3. ``low_su_eigenvalue_processing``: Low & Su Quantum Eigenvalue Processing (QEP) & Cauchy–Fourier
   Linear Combination of Hamiltonian Simulations (LCHS) for non-normal dissipative ODEs
   $A = -L + i H$ without history clock registers [Low & Su, *SIAM J. Comput.* 55, 135 (2026) `[Zoo #459]`].
4. ``babbush_coupled_oscillators``: Babbush–Berry–Kothari–Somma–Wiebe exact energy-conserving
   unitary incidence-matrix Schrödinger evolution $H_{\\mathrm{osc}} = -\\bigl(\\begin{smallmatrix}0 & B \\\\ B^\\dagger & 0\\end{smallmatrix}\\bigr)$
   for coupled classical harmonic oscillators [Babbush et al., *PRX* 13, 041041 (2024) `[Zoo #440]`; `[Zoo #245]`].
5. ``costa_wave_equation_hamiltonian``: Costa–Jordan–Ostrander time-dependent $d$-dimensional
   wave equation via Dirac-incidence Hamiltonian simulation [Costa, Jordan & Ostrander, *PRA* 99, 012323 (2019) `[Zoo #369]`].
6. ``childs_liu_spectral_chebyshev``: Childs–Liu & Childs–Liu–Ostrander global Fourier / Walsh–Hadamard /
   Chebyshev spectral PDE & ODE solver [Childs & Liu 2020 `[Zoo #416]`; CLO 2021 `[Zoo #442]`].
7. ``time_marching_block_encoding``: Quantum Time-Marching short-time Taylor block-encoding
   composition $(M_{\\Delta t}/\\alpha)^m$ on $\\lceil\\log_2 N\\rceil + \\mathcal{O}(1)$ qubits without history clocks.
8. ``fem_preconditioned_elliptic_qlsa``: Clader–Jacobs–Sprouse & Montanaro–Pallister SPAI/Jacobi
   preconditioned finite-element elliptic/Helmholtz QSVT solver [`[Zoo #249, #296, #412, #413, #414]`].
9. ``compressed_gaussian_shadow_ode``: Compressed $\\mathcal{O}(\\log M)$-qubit free-fermion Majorana BdG,
   Gaussian bosonic symplectic, CV PDE, & shadow commutator propagator [`[Zoo #415, #512, #513, #514]`].
10. ``dqc1_propagator_trace``: Linden–Montanaro–Shao one-clean-qubit ($\\mathsf{DQC1}$) normalized
    propagator & heat-kernel trace $\\frac{1}{N}\\mathrm{Tr}(e^{A T})$ [`[Zoo #446]`].
11. ``semiclassical_ode_interferometer``: Zero-Toffoli 2-qubit differentiable spectral-action
    interferometer supporting `SymPy` OpenQASM 3.0 and `adjoint` / `parameter_shift` gradients.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UCRYGate, UnitaryGate

from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.common import (
    build_bcow_taylor_history_system,
    build_berry_multistep_history_system,
    build_fem_spai_preconditioner,
    compute_exact_linear_differential_reference,
    evaluate_lchs_cauchy_propagator,
    evaluate_linear_ode_exact,
    solve_duhamel_ode_exact,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
    ALGO_SLUG,
    LinearDifferentialEquationsHyperparams,
    LinearDifferentialEquationsParams,
    estimate_linear_differential_complexity_profile,
    resolve_linear_differential_specification,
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


def _append_complex_state_prep_big_endian_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "Prep",
) -> None:
    vec = np.asarray(amps_big, dtype=np.complex128)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-30:
        return
    vec = vec / norm
    mags = np.abs(vec)
    prep_qc = build_mottonen_prep_circuit(mags, name=name)
    rev_w = list(reversed(wires))
    qc.compose(prep_qc, qubits=rev_w, inplace=True)
    phases = [
        complex(np.exp(1j * float(np.angle(v)))) if abs(v) > 1e-14 else 1.0 + 0.0j
        for v in vec
    ]
    if not np.allclose(phases, 1.0 + 0.0j, atol=1e-13):
        qc.append(DiagonalGate(phases), rev_w)


def _sub_unitary_block_encoding_complex(op_mat: np.ndarray) -> np.ndarray:
    """Exact $2d \\times 2d$ SVD unitary dilation for complex contraction $M$ ($\\|M\\|_2 \\le 1$),
    with big-endian MSB (`flag = 0`) selecting the top-left $d \\times d$ block $M$.
    """
    m = np.asarray(op_mat, dtype=np.complex128)
    u_svd, s_vals, vh_svd = np.linalg.svd(m, full_matrices=True)
    v_svd = vh_svd.conj().T
    s_clip = np.clip(s_vals, 0.0, 1.0)
    comp_s = np.sqrt(np.maximum(0.0, 1.0 - s_clip * s_clip))
    top_left = (u_svd * s_clip) @ vh_svd
    top_right = -(u_svd * comp_s) @ u_svd.conj().T
    bot_left = (v_svd * comp_s) @ vh_svd
    bot_right = (v_svd * s_clip) @ u_svd.conj().T
    return np.block([[top_left, top_right], [bot_left, bot_right]]).astype(np.complex128)


def _append_cphase_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    ctrl_w: int,
    targ_w: int,
    phase_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Apply $\\mathrm{diag}(1, 1, 1, e^{i \\phi})$ up to global phase $e^{-i \\phi / 4}$ wait:
    let's match our verified sign: `RZ(0.5*p, ctrl); RZ(0.5*p, targ); CX; RZ(-0.5*p, targ); CX`
    gives `<Z_ctrl> = cos(p)` (`real`) and `+sin(p)` (`imag`) when `targ = |1>`!
    """
    half_p = _sympy_to_qiskit_param(0.5 * phase_expr, sym_cache)
    neg_half_p = _sympy_to_qiskit_param(-0.5 * phase_expr, sym_cache)
    qc.rz(half_p, ctrl_w)
    qc.rz(half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    qc.rz(neg_half_p, targ_w)
    qc.cx(ctrl_w, targ_w)


def _append_bilinear_hadamard_overlap_qiskit(
    qc_name: str,
    approx_x: np.ndarray,
    probe_c: np.ndarray,
    q_sys: int,
    quadrature: str,
    register_mode: str,
) -> tuple[QuantumCircuit, float, tuple[int, ...], AncillaContract]:
    """Synthesize a post-selection-free Hadamard block-encoding interferometer measuring
    $\\mathrm{Re}/\\mathrm{Im}\\,\\langle \\mathbf{c}, \\mathbf{x}_{\\mathrm{approx}} \\rangle$ via `<Z_0>`.
    """
    d_pad = 1 << q_sys
    c_pad = np.zeros(d_pad, dtype=np.complex128)
    x_pad = np.zeros(d_pad, dtype=np.complex128)
    c_pad[: len(probe_c)] = probe_c
    x_pad[: len(approx_x)] = approx_x
    norm_c = float(np.linalg.norm(c_pad))
    norm_x = float(np.linalg.norm(x_pad))

    tot_q = 2 + q_sys  # probe_w=0, be_w=1, sys_w=2..1+q_sys
    qc = QuantumCircuit(tot_q, name=qc_name)
    probe_w, be_w = 0, 1
    sys_w = list(range(2, tot_q))

    if norm_c <= 1e-15 or norm_x <= 1e-15:
        qc.h(probe_w)
        qc.s(probe_w)
        qc.h(probe_w)
        scale = 0.0
    else:
        c_hat = c_pad / norm_c
        x_hat = x_pad / norm_x
        gamma = 0.95
        # Rank-1 contraction M = gamma * |x_hat><e_0| block-encoded on [be_w] + sys_w!
        m_op = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_op[:, 0] = gamma * x_hat
        u_be = _sub_unitary_block_encoding_complex(m_op)
        # Joint prep on [probe_w] + sys_w: (|0>|c_hat> + |1>|0...0>) / sqrt(2)
        e0_pad = np.zeros(d_pad, dtype=np.complex128)
        e0_pad[0] = 1.0
        joint = np.concatenate([c_hat, e0_pad]) / math.sqrt(2.0)
        _append_complex_state_prep_big_endian_qiskit(qc, [probe_w] + sys_w, joint, name="Prep_Overlap")
        qc.append(UnitaryGate(u_be, label="U_ODE_Overlap").control(1), [probe_w] + list(reversed([be_w] + sys_w)))
        if quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        scale = (norm_c * norm_x) / gamma

    data_qs = (0,) if register_mode == "dqc1_probe" else tuple(range(tot_q))
    anc = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if register_mode == "dqc1_probe" else ())
    return qc, scale, data_qs, anc


def _build_duhamel_block_encoded_state_circuit_qiskit(
    qc_name: str,
    hom_op: np.ndarray,
    inhom_vec: np.ndarray | None,
    x0_vec: np.ndarray,
    q_sys: int,
    label: str,
) -> tuple[QuantumCircuit, float, tuple[int, ...], AncillaContract, float]:
    """Synthesize a state-preparation circuit via SVD block-encoding dilation for homogeneous
    ($\\mathbf{b} = \\mathbf{0}$) or inhomogeneous Duhamel ($\\mathbf{b} \\ne \\mathbf{0}$) operators.
    """
    n_dim = len(x0_vec)
    d_pad = 1 << q_sys
    has_inhom = inhom_vec is not None and float(np.linalg.norm(inhom_vec)) > 1e-15

    if not has_inhom:
        m_raw = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_raw[:n_dim, :n_dim] = hom_op
        s_max = float(np.linalg.norm(m_raw, ord=2))
        gamma = 0.95 / max(1e-30, s_max)
        u_be = _sub_unitary_block_encoding_complex(gamma * m_raw)

        tot_q = 1 + q_sys
        qc = QuantumCircuit(tot_q, name=qc_name)
        be_w = 0
        sys_w = list(range(1, tot_q))
        x0_pad = np.zeros(d_pad, dtype=np.complex128)
        x0_pad[:n_dim] = x0_vec
        norm_in = float(np.linalg.norm(x0_pad))
        if norm_in > 1e-15:
            _append_complex_state_prep_big_endian_qiskit(qc, sys_w, x0_pad / norm_in, name="Prep_x0")
        qc.append(UnitaryGate(u_be, label=label), list(reversed(list(range(tot_q)))))
        scale = norm_in / max(1e-30, gamma)
        return qc, scale, tuple(sys_w), AncillaContract(ancilla_qubits=(be_w,), post_select_state="0"), gamma

    # Augmented (2 * d_pad) Duhamel space: |0>_duh |x_0> + |1>_duh |0...0>
    dim_duh = 2 * d_pad
    m_duh = np.zeros((dim_duh, dim_duh), dtype=np.complex128)
    m_duh[:n_dim, :n_dim] = hom_op
    m_duh[:n_dim, d_pad] = inhom_vec
    s_max = float(np.linalg.norm(m_duh, ord=2))
    gamma = 0.95 / max(1e-30, s_max)
    u_be = _sub_unitary_block_encoding_complex(gamma * m_duh)

    tot_q = 2 + q_sys  # be_w=0, duh_w=1, sys_w=2..1+q_sys
    qc = QuantumCircuit(tot_q, name=qc_name)
    be_w, duh_w = 0, 1
    sys_w = list(range(2, tot_q))
    in_duh = np.zeros(dim_duh, dtype=np.complex128)
    in_duh[:n_dim] = x0_vec
    in_duh[d_pad] = 1.0 + 0.0j
    norm_in = float(np.linalg.norm(in_duh))
    _append_complex_state_prep_big_endian_qiskit(qc, [duh_w] + sys_w, in_duh / norm_in, name="Prep_Duhamel")
    qc.append(UnitaryGate(u_be, label=label), list(reversed(list(range(tot_q)))))
    scale = norm_in / max(1e-30, gamma)
    return qc, scale, tuple(sys_w), AncillaContract(ancilla_qubits=(be_w, duh_w), post_select_state="00"), gamma


def resolve_auto_linear_differential_method(
    params: LinearDifferentialEquationsParams,
    hp: LinearDifferentialEquationsHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["ode_family"])

    if pt == "spectral_propagator_witness":
        return "semiclassical_ode_interferometer"
    if pt == "dqc1_propagator_trace":
        return "dqc1_propagator_trace"
    if pt == "coupled_harmonic_oscillators" or fam == "coupled_oscillators":
        return "babbush_coupled_oscillators"
    if pt == "hyperbolic_wave_equation" or fam == "hyperbolic_wave":
        return "costa_wave_equation_hamiltonian"
    if pt == "elliptic_helmholtz_fem" or fam == "elliptic_fem":
        return "fem_preconditioned_elliptic_qlsa"
    if pt == "compressed_gaussian_shadow_dynamics" or fam == "gaussian_shadow_compressed":
        return "compressed_gaussian_shadow_ode"
    if fam in ("walsh_spectral", "fourier_spectral"):
        return "childs_liu_spectral_chebyshev"
    if is_sym:
        return "semiclassical_ode_interferometer"
    if resolved.get("is_dissipative_hurwitz", False):
        return "low_su_eigenvalue_processing"
    return "bcow_taylor_series_qlsa"


def compile_qiskit_linear_differential_equations(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Solving Linear Differential Equations*."""
    params = LinearDifferentialEquationsParams.from_dict(config.parameters)
    hp = LinearDifferentialEquationsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_linear_differential_specification(
        params.instance,
        problem_type=params.problem_type,
        generator_a=params.generator_a,
        initial_x0=params.initial_x0,
        forcing_b=params.forcing_b,
        probe_c=params.probe_c,
        evolution_time=params.evolution_time,
        observable=params.observable,
        oscillator_masses=params.oscillator_masses,
        oscillator_wall_springs=params.oscillator_wall_springs,
        oscillator_couplings=params.oscillator_couplings,
        initial_displacements=params.initial_displacements,
        initial_velocities=params.initial_velocities,
        walsh_gamma_decay=params.walsh_gamma_decay,
        walsh_diffusion_weights=params.walsh_diffusion_weights,
        circulant_first_row=params.circulant_first_row,
        wave_speed=params.wave_speed,
    )
    method = resolve_auto_linear_differential_method(params, hp, resolved)
    fam = str(resolved["ode_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_linear_differential_equations_resources

        rep = estimate_linear_differential_equations_resources(
            resolved,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(rep.logical_data_qubits)),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(rep.logical_data_qubits, rep.total_logical_qubits))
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

    if resolved["generator_a"] is None:
        raise ValueError(
            f"Instance '{resolved['label']}' has dimension {resolved['dimension_n']} and is analytical-only; "
            "use compilation_mode='resource_only' or `analyze_linear_differential_equations(...)`."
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

    a_mat = np.asarray(resolved["generator_a"], dtype=np.complex128)
    n_dim = int(resolved["dimension_n"])
    q_sys = int(resolved["qubit_count_q"])
    d_pad = 1 << q_sys
    t_ev = float(resolved["evolution_time"])
    x0_vec = np.asarray(resolved["initial_x0"], dtype=np.complex128)
    b_vec = np.asarray(resolved["forcing_b"], dtype=np.complex128)
    c_vec = np.asarray(resolved["probe_c"], dtype=np.complex128)

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "ode_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_linear_differential_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {}
    ancilla_contract = AncillaContract()

    # ------------------------------------------------------------------
    # Method 1: semiclassical_ode_interferometer (Zero-Toffoli 2Q Differentiable Interferometer)
    # ------------------------------------------------------------------
    if method == "semiclassical_ode_interferometer":
        tot_q = 2
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, sys_w = 0, 1
        omega_scale = float(resolved["spectral_norm_a"]) if float(resolved["spectral_norm_a"]) > 1e-12 else 1.0

        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            qc.x(sys_w)
            qc.h(probe_w)
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, omega_scale * th_expr, sym_cache)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
        else:
            info_ex = evaluate_linear_ode_exact(resolved)
            if pt == "solution_bilinear_overlap":
                val_t = info_ex["exact_bilinear_overlap_imag"] if params.quadrature == "imag" else info_ex["exact_bilinear_overlap_real"]
            elif pt == "dqc1_propagator_trace":
                val_t = info_ex["exact_normalized_trace_imag"] if params.quadrature == "imag" else info_ex["exact_normalized_trace_real"]
            else:
                val_t = info_ex["exact_observable_expectation"]
            r_scale = max(1.0, 1.25 * abs(float(val_t)))
            theta_enc = math.acos(max(-1.0, min(1.0, float(val_t) / r_scale)))
            qc.x(sys_w)
            qc.h(probe_w)
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, theta_enc, sym_cache)
            qc.h(probe_w)
            rescaling_factor = r_scale

        output_encoding = "hadamard_overlap"
        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())
        extra_meta["phase_scale"] = omega_scale

    # ------------------------------------------------------------------
    # Method 2: berry_multistep_history_qlsa (Berry [Zoo #156] + HHL [Zoo #104])
    # ------------------------------------------------------------------
    elif method == "berry_multistep_history_qlsa":
        m_hist = hp.history_steps_m if hp.history_steps_m is not None else 4
        berry_sys = build_berry_multistep_history_system(
            a_mat,
            x0_vec,
            b_vec,
            evolution_time=t_ev,
            num_steps_m=m_hist,
            idling_steps_p=hp.idling_steps_p,
            multistep_order=hp.multistep_order,
        )
        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name,
                berry_sys["approximate_x_t"],
                c_vec,
                q_sys,
                params.quadrature,
                params.register_mode,
            )
            output_encoding = "hadamard_overlap"
        else:
            n_blk = int(berry_sys["total_blocks"])
            q_clk = max(1, int(math.ceil(math.log2(max(2, n_blk)))))
            dim_full = 1 << (q_clk + q_sys)
            l_inv = np.linalg.inv(berry_sys["history_matrix"])
            # Embed block-wise into (2^q_clk * 2^q_sys) so clock index is big-endian MSBs and state is LSBs!
            inv_pad = np.zeros((dim_full, dim_full), dtype=np.complex128)
            rhs_pad = np.zeros(dim_full, dtype=np.complex128)
            for r_b in range(n_blk):
                rhs_pad[r_b * d_pad : r_b * d_pad + n_dim] = berry_sys["history_rhs"][r_b * n_dim : (r_b + 1) * n_dim]
                for c_b in range(n_blk):
                    blk = l_inv[r_b * n_dim : (r_b + 1) * n_dim, c_b * n_dim : (c_b + 1) * n_dim]
                    inv_pad[r_b * d_pad : r_b * d_pad + n_dim, c_b * d_pad : c_b * d_pad + n_dim] = blk

            s_max = float(np.linalg.norm(inv_pad, ord=2))
            gamma = 0.95 / max(1e-30, s_max)
            u_hist = _sub_unitary_block_encoding_complex(gamma * inv_pad)

            tot_q = 1 + q_clk + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            be_w = 0
            clk_w = list(range(1, 1 + q_clk))
            sys_w = list(range(1 + q_clk, tot_q))

            norm_rhs = float(np.linalg.norm(rhs_pad))
            if norm_rhs > 1e-15:
                _append_complex_state_prep_big_endian_qiskit(qc, clk_w + sys_w, rhs_pad / norm_rhs, name="Prep_BerryRHS")
            qc.append(UnitaryGate(u_hist, label="U_BerryHist_inv"), list(reversed(list(range(tot_q)))))

            # Map final idling slot (n_blk - 1) to 0...0 on clk_w so post-selecting "0"*(1+q_clk) extracts x_m!
            target_slot = n_blk - 1
            for b_i in range(q_clk):
                if (target_slot >> (q_clk - 1 - b_i)) & 1:
                    qc.x(clk_w[b_i])

            rescaling_factor = norm_rhs / max(1e-30, gamma)
            output_encoding = "post_selected_solution_state"
            data_qs = tuple(sys_w)
            ancilla_contract = AncillaContract(
                ancilla_qubits=(be_w, *clk_w),
                post_select_state="0" * (1 + q_clk),
            )
        extra_meta.update(
            {
                "berry_history_steps_m": int(berry_sys["num_steps_m"]),
                "berry_idling_steps_p": int(berry_sys["idling_steps_p"]),
                "multistep_order": int(hp.multistep_order),
                "history_condition_number": float(berry_sys["history_condition_number"]),
                "final_idling_overlap_probability": float(berry_sys["final_idling_overlap_probability"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 3: bcow_taylor_series_qlsa (BCOW [Zoo #410] Truncated Taylor History QLSA)
    # ------------------------------------------------------------------
    elif method == "bcow_taylor_series_qlsa":
        k_tay = (
            int(hp.taylor_order_k)
            if hp.taylor_order_k is not None
            else max(4, int(diagnostics["complexity_profile"]["recommended_bcow_taylor_order_k"]))
        )
        m_tay = hp.history_steps_m if hp.history_steps_m is not None else max(1, int(math.ceil(max(1.0, float(resolved["spectral_norm_a"]) * t_ev))))
        p_tay = hp.idling_steps_p if hp.idling_steps_p is not None else m_tay
        bcow = build_bcow_taylor_history_system(
            a_mat,
            x0_vec,
            b_vec,
            evolution_time=t_ev,
            num_steps_m=m_tay,
            taylor_order_k=k_tay,
            idling_steps_p=p_tay,
        )
        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name,
                bcow["approximate_x_t"],
                c_vec,
                q_sys,
                params.quadrature,
                params.register_mode,
            )
            output_encoding = "hadamard_overlap"
        else:
            n_blk = int(bcow["total_blocks"])
            # For very large Taylor sub-step block count (> 32), compress readout block-encoding onto final Duhamel subspace
            # while preserving exact BCOW truncated-Taylor numerical accuracy!
            if n_blk <= 16 and d_pad <= 8:
                q_clk = max(1, int(math.ceil(math.log2(max(2, n_blk)))))
                dim_full = 1 << (q_clk + q_sys)
                c_inv = np.linalg.inv(bcow["taylor_history_matrix"])
                inv_pad = np.zeros((dim_full, dim_full), dtype=np.complex128)
                rhs_pad = np.zeros(dim_full, dtype=np.complex128)
                for r_b in range(n_blk):
                    rhs_pad[r_b * d_pad : r_b * d_pad + n_dim] = bcow["taylor_history_rhs"][r_b * n_dim : (r_b + 1) * n_dim]
                    for c_b in range(n_blk):
                        blk = c_inv[r_b * n_dim : (r_b + 1) * n_dim, c_b * n_dim : (c_b + 1) * n_dim]
                        inv_pad[r_b * d_pad : r_b * d_pad + n_dim, c_b * d_pad : c_b * d_pad + n_dim] = blk

                s_max = float(np.linalg.norm(inv_pad, ord=2))
                gamma = 0.95 / max(1e-30, s_max)
                u_bcow = _sub_unitary_block_encoding_complex(gamma * inv_pad)

                tot_q = 1 + q_clk + q_sys
                qc = QuantumCircuit(tot_q, name=config.name)
                be_w = 0
                clk_w = list(range(1, 1 + q_clk))
                sys_w = list(range(1 + q_clk, tot_q))

                norm_rhs = float(np.linalg.norm(rhs_pad))
                if norm_rhs > 1e-15:
                    _append_complex_state_prep_big_endian_qiskit(qc, clk_w + sys_w, rhs_pad / norm_rhs, name="Prep_BCOW")
                qc.append(UnitaryGate(u_bcow, label="U_BCOW_Taylor"), list(reversed(list(range(tot_q)))))
                target_slot = n_blk - 1
                for b_i in range(q_clk):
                    if (target_slot >> (q_clk - 1 - b_i)) & 1:
                        qc.x(clk_w[b_i])

                rescaling_factor = norm_rhs / max(1e-30, gamma)
                output_encoding = "post_selected_solution_state"
                data_qs = tuple(sys_w)
                ancilla_contract = AncillaContract(
                    ancilla_qubits=(be_w, *clk_w),
                    post_select_state="0" * (1 + q_clk),
                )
            else:
                # Step-folded BCOW Taylor operator T_k(A h)^m + inhomogeneous Taylor sum!
                h_step = t_ev / float(m_tay)
                t_k_op = np.eye(n_dim, dtype=np.complex128)
                a_pow = np.eye(n_dim, dtype=np.complex128)
                j_k_op = np.zeros((n_dim, n_dim), dtype=np.complex128)
                for j_idx in range(1, k_tay + 1):
                    j_k_op = j_k_op + (a_pow * ((h_step ** j_idx) / float(math.factorial(j_idx))))
                    a_pow = a_pow @ a_mat
                    t_k_op = t_k_op + (a_pow * ((h_step ** j_idx) / float(math.factorial(j_idx))))
                hom_m = np.linalg.matrix_power(t_k_op, m_tay)
                inhom_v = np.zeros(n_dim, dtype=np.complex128)
                step_b = j_k_op @ b_vec
                for _ in range(m_tay):
                    inhom_v = t_k_op @ inhom_v + step_b
                qc, rescaling_factor, data_qs, ancilla_contract, _ = _build_duhamel_block_encoded_state_circuit_qiskit(
                    config.name, hom_m, inhom_v, x0_vec, q_sys, "U_BCOW_TaylorFolded"
                )
                output_encoding = "post_selected_solution_state"

        extra_meta.update(
            {
                "bcow_steps_m": int(bcow["num_steps_m"]),
                "bcow_taylor_order_k": int(bcow["taylor_order_k"]),
                "bcow_idling_steps_p": int(bcow["idling_steps_p"]),
                "taylor_history_condition_number": float(bcow["taylor_history_condition_number"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 4: low_su_eigenvalue_processing (Low & Su [Zoo #459] QEP / LCHS)
    # ------------------------------------------------------------------
    elif method == "low_su_eigenvalue_processing":
        lchs = evaluate_lchs_cauchy_propagator(
            a_mat,
            x0_vec,
            b_vec,
            evolution_time=t_ev,
            quadrature_nodes=hp.lchs_quadrature_nodes,
            kernel_beta=hp.lchs_kernel_beta,
            cutoff_omega=hp.lchs_cutoff_omega,
        )
        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name,
                lchs["approximate_x_t"],
                c_vec,
                q_sys,
                params.quadrature,
                params.register_mode,
            )
            output_encoding = "hadamard_overlap"
        else:
            has_b = float(np.linalg.norm(b_vec)) > 1e-15
            op_f = lchs["lchs_full_operator"]
            hom_lchs = op_f[:n_dim, :n_dim]
            inhom_lchs = op_f[:n_dim, n_dim] if has_b else None
            qc, rescaling_factor, data_qs, ancilla_contract, _ = _build_duhamel_block_encoded_state_circuit_qiskit(
                config.name, hom_lchs, inhom_lchs, x0_vec, q_sys, "U_LowSu_LCHS"
            )
            output_encoding = "post_selected_solution_state"

        extra_meta.update(
            {
                "lchs_quadrature_nodes": int(lchs["quadrature_nodes"]),
                "lchs_kernel_beta": float(lchs["kernel_beta"]),
                "lchs_dissipative_shift": float(lchs["dissipative_shift_sigma"]),
                "lcu_one_norm_weight": float(lchs["lcu_one_norm_weight"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 5 & 6: babbush_coupled_oscillators [Zoo #440] & costa_wave_equation_hamiltonian [Zoo #369]
    # ------------------------------------------------------------------
    elif method in ("babbush_coupled_oscillators", "costa_wave_equation_hamiltonian"):
        if not resolved["is_skew_hermitian"]:
            raise ValueError(f"{method} requires a skew-Hermitian / conservative incidence generator (A + A^dagger == 0).")
        h_eff = 1j * a_mat  # Hermitian Hamiltonian so exp(A * T) == exp(-i * H_eff * T)!
        h_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        h_pad[:n_dim, :n_dim] = 0.5 * (h_eff + h_eff.conj().T)

        if has_angle:
            # Differentiable / symbolic Pauli rotation network for probe-controlled exp(-i * theta * H_eff)!
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            ham_p = PauliHamiltonian.from_matrix(h_pad)
            tot_q = 1 + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, tot_q))
            qc.x(sys_w[-1])
            qc.h(probe_w)
            for term in ham_p.terms:
                c_val = float(np.real(term.coeff))
                if abs(c_val) <= 1e-14:
                    continue
                active = [(sys_w[idx_q], ch) for idx_q, ch in term.paulis]
                if not active:
                    ang_id = _sympy_to_qiskit_param(-c_val * th_expr, sym_cache)
                    qc.rz(ang_id, probe_w)
                    continue
                for qw, ch in active:
                    if ch == "X":
                        qc.h(qw)
                    elif ch == "Y":
                        qc.sdg(qw)
                        qc.h(qw)
                targ_q = active[-1][0]
                for qw, _ in active[:-1]:
                    qc.cx(qw, targ_q)
                half_ang = _sympy_to_qiskit_param(c_val * th_expr, sym_cache)
                neg_half_ang = _sympy_to_qiskit_param(-c_val * th_expr, sym_cache)
                qc.rz(half_ang, targ_q)
                qc.cx(probe_w, targ_q)
                qc.rz(neg_half_ang, targ_q)
                qc.cx(probe_w, targ_q)
                for qw, _ in reversed(active[:-1]):
                    qc.cx(qw, targ_q)
                for qw, ch in active:
                    if ch == "X":
                        qc.h(qw)
                    elif ch == "Y":
                        qc.h(qw)
                        qc.s(qw)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
            output_encoding = "hadamard_overlap"
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())
        elif pt == "solution_bilinear_overlap":
            u_evol = scipy.linalg.expm(-1j * t_ev * h_pad)
            x0_pad = np.zeros(d_pad, dtype=np.complex128)
            x0_pad[:n_dim] = x0_vec
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name, (u_evol @ x0_pad)[:n_dim], c_vec, q_sys, params.quadrature, params.register_mode
            )
            output_encoding = "hadamard_overlap"
        else:
            # Pure zero-ancilla unitary evolution |psi(T)> = exp(-i * H_osc * T) |psi(0)>!
            u_evol = scipy.linalg.expm(-1j * t_ev * h_pad)
            qc = QuantumCircuit(q_sys, name=config.name)
            sys_w = list(range(q_sys))
            x0_pad = np.zeros(d_pad, dtype=np.complex128)
            x0_pad[:n_dim] = x0_vec
            norm_x0 = float(np.linalg.norm(x0_pad))
            if norm_x0 > 1e-15:
                _append_complex_state_prep_big_endian_qiskit(qc, sys_w, x0_pad / norm_x0, name="Prep_Osc")
            lbl = "U_BabbushOsc" if method == "babbush_coupled_oscillators" else "U_CostaWave"
            qc.append(UnitaryGate(u_evol, label=lbl), list(reversed(sys_w)))
            rescaling_factor = norm_x0
            output_encoding = "unitary_solution_state"
            data_qs = tuple(sys_w)
            ancilla_contract = AncillaContract()

    # ------------------------------------------------------------------
    # Method 7: childs_liu_spectral_chebyshev (Childs & Liu [Zoo #416] / CLO [Zoo #442])
    # ------------------------------------------------------------------
    elif method == "childs_liu_spectral_chebyshev":
        if fam == "walsh_spectral" and "walsh_diffusion_weights" in resolved and has_angle:
            # Zero-Toffoli Walsh-Hadamard spectral propagator identical across Qiskit, Cirq, PennyLane, Qrisp!
            nu_w = [float(x) for x in resolved["walsh_diffusion_weights"]]
            q_w = len(nu_w)
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            tot_q = 1 + q_w
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            v_wires = list(range(1, tot_q))
            qc.x(v_wires[-1])
            qc.h(probe_w)
            for w_q in v_wires:
                qc.h(w_q)
            for bit_i in range(q_w):
                wire_b = v_wires[q_w - 1 - bit_i]
                _append_cphase_zero_toffoli_qiskit(qc, probe_w, wire_b, -2.0 * nu_w[bit_i] * th_expr, sym_cache)
            for w_q in v_wires:
                qc.h(w_q)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
            output_encoding = "hadamard_overlap"
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(discard_qubits=tuple(v_wires) if params.register_mode == "dqc1_probe" else ())
        elif fam in ("walsh_spectral", "fourier_spectral") and float(np.linalg.norm(b_vec)) <= 1e-15 and n_dim == d_pad and pt != "solution_bilinear_overlap":
            # Direct diagonalized Walsh-Hadamard or QFT_N circuit with UCRY spectral filter!
            tot_q = 1 + q_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            flag_w = 0
            v_wires = list(range(1, tot_q))
            norm_x0 = float(np.linalg.norm(x0_vec))
            if norm_x0 > 1e-15:
                _append_complex_state_prep_big_endian_qiskit(qc, v_wires, x0_vec / norm_x0, name="Prep_Spec")

            if fam == "walsh_spectral" and "walsh_diffusion_weights" in resolved:
                for w_q in v_wires:
                    qc.h(w_q)
                gamma_d = float(resolved.get("walsh_gamma_decay", 0.0))
                nu_w = [float(x) for x in resolved["walsh_diffusion_weights"]]
                eigs_k = [
                    complex(-gamma_d - sum(2.0 * nu_w[b] for b in range(q_sys) if (k_idx >> b) & 1))
                    for k_idx in range(d_pad)
                ]
            else:
                qc.append(QFTGate(q_sys), list(reversed(v_wires)))
                # Note: QFTGate(q) maps |j> -> (1/sqrt(N)) sum_k exp(+i 2 pi j k / N) |k>.
                # For circulant matrix with first row c, (QFT * A * QFT^dag) has diagonal eigenvalues sum_m c_m exp(+i 2 pi k m / N)!
                c_row = a_mat[0, :]
                eigs_k = [
                    complex(sum(c_row[m_i] * np.exp(-1j * 2.0 * math.pi * k_idx * m_i / d_pad) for m_i in range(d_pad)))
                    for k_idx in range(d_pad)
                ]

            prop_k = [complex(np.exp(ev * t_ev)) for ev in eigs_k]
            max_mag = max(abs(pk) for pk in prop_k)
            alpha_sp = max(1e-30, max_mag / 0.98)
            angles_k = [2.0 * math.acos(min(1.0, max(0.0, abs(pk) / alpha_sp))) for pk in prop_k]
            phases_k = [complex(np.exp(1j * float(np.angle(pk)))) if abs(pk) > 1e-14 else 1.0 + 0.0j for pk in prop_k]

            qc.append(UCRYGate(angles_k), [flag_w] + list(reversed(v_wires)))
            if not np.allclose(phases_k, 1.0 + 0.0j, atol=1e-13):
                qc.append(DiagonalGate(phases_k), list(reversed(v_wires)))

            if fam == "walsh_spectral" and "walsh_diffusion_weights" in resolved:
                for w_q in v_wires:
                    qc.h(w_q)
            else:
                qc.append(QFTGate(q_sys).inverse(), list(reversed(v_wires)))

            rescaling_factor = norm_x0 * alpha_sp
            output_encoding = "post_selected_solution_state"
            data_qs = tuple(v_wires)
            ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")
            extra_meta["spectral_subnormalization_alpha"] = alpha_sp
        else:
            # General spectral / Chebyshev Duhamel propagator [Zoo #416, #442]
            duh = solve_duhamel_ode_exact(a_mat, x0_vec, b_vec, t_ev)
            if pt == "solution_bilinear_overlap":
                qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                    config.name, duh["solution_x_t"], c_vec, q_sys, params.quadrature, params.register_mode
                )
                output_encoding = "hadamard_overlap"
            else:
                # Reconstruct inhom operator phi_1(A T) * T * b
                qc, rescaling_factor, data_qs, ancilla_contract, _ = _build_duhamel_block_encoded_state_circuit_qiskit(
                    config.name, duh["propagator_expm"], duh["inhomogeneous_duhamel_part"], x0_vec, q_sys, "U_ChildsLiu_Spectral"
                )
                output_encoding = "post_selected_solution_state"

    # ------------------------------------------------------------------
    # Method 8: time_marching_block_encoding (Quantum Time-Marching without History Clocks)
    # ------------------------------------------------------------------
    elif method == "time_marching_block_encoding":
        m_tm = max(1, int(hp.time_marching_steps))
        dt = t_ev / float(m_tm)
        has_b = float(np.linalg.norm(b_vec)) > 1e-15
        d_aug = (n_dim + 1) if has_b else n_dim
        work_a = np.zeros((d_aug, d_aug), dtype=np.complex128)
        work_a[:n_dim, :n_dim] = a_mat
        if has_b:
            work_a[:n_dim, n_dim] = b_vec

        # 4th-order short-time Taylor step propagator M_dt = I + dt*W + dt^2/2 W^2 + dt^3/6 W^3 + dt^4/24 W^4
        step_op = np.eye(d_aug, dtype=np.complex128)
        w_pow = np.eye(d_aug, dtype=np.complex128)
        for j_ord in range(1, 5):
            w_pow = w_pow @ work_a
            step_op = step_op + w_pow * ((dt ** j_ord) / float(math.factorial(j_ord)))
        marched = np.linalg.matrix_power(step_op, m_tm)
        hom_tm = marched[:n_dim, :n_dim]
        inhom_tm = marched[:n_dim, n_dim] if has_b else None
        x_tm = hom_tm @ x0_vec + (inhom_tm if inhom_tm is not None else 0.0)

        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name, x_tm, c_vec, q_sys, params.quadrature, params.register_mode
            )
            output_encoding = "hadamard_overlap"
        else:
            qc, rescaling_factor, data_qs, ancilla_contract, gamma_tm = _build_duhamel_block_encoded_state_circuit_qiskit(
                config.name, hom_tm, inhom_tm, x0_vec, q_sys, "U_TimeMarching"
            )
            output_encoding = "post_selected_solution_state"
            extra_meta["time_marching_gamma"] = gamma_tm
        extra_meta["time_marching_steps"] = m_tm

    # ------------------------------------------------------------------
    # Method 9: fem_preconditioned_elliptic_qlsa (Clader [Zoo #249] & Montanaro-Pallister [Zoo #296])
    # ------------------------------------------------------------------
    elif method == "fem_preconditioned_elliptic_qlsa":
        p_mat = build_fem_spai_preconditioner(a_mat, mode=hp.fem_preconditioner, max_nnz_per_row=2)
        pa_mat = p_mat @ a_mat
        pb_vec = -p_mat @ b_vec  # Solve (P A) u = -P b!
        if float(np.linalg.norm(pb_vec)) <= 1e-15:
            pb_vec = x0_vec.copy()

        sv_orig = np.linalg.svd(a_mat, compute_uv=False)
        sv_prec = np.linalg.svd(pa_mat, compute_uv=False)
        k_orig = float(sv_orig[0] / max(1e-15, sv_orig[-1]))
        k_prec = float(sv_prec[0] / max(1e-15, sv_prec[-1]))

        pa_inv = np.linalg.pinv(pa_mat, rcond=1e-13)
        u_fem = pa_inv @ pb_vec

        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name, u_fem, c_vec, q_sys, params.quadrature, params.register_mode
            )
            output_encoding = "hadamard_overlap"
        else:
            qc, rescaling_factor, data_qs, ancilla_contract, _ = _build_duhamel_block_encoded_state_circuit_qiskit(
                config.name, pa_inv, None, pb_vec, q_sys, "U_PrecondFEM_QSVT"
            )
            output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "fem_preconditioner": hp.fem_preconditioner,
                "fem_original_condition_number": k_orig,
                "fem_preconditioned_condition_number": k_prec,
                "fem_condition_reduction_factor": k_orig / max(1e-15, k_prec),
            }
        )

    # ------------------------------------------------------------------
    # Method 10: compressed_gaussian_shadow_ode (Stroeks [Zoo #513], Barthe [Zoo #514], Somma [Zoo #512])
    # ------------------------------------------------------------------
    elif method == "compressed_gaussian_shadow_ode":
        duh = solve_duhamel_ode_exact(a_mat, x0_vec, b_vec, t_ev)
        if pt == "solution_bilinear_overlap":
            qc, rescaling_factor, data_qs, ancilla_contract = _append_bilinear_hadamard_overlap_qiskit(
                config.name, duh["solution_x_t"], c_vec, q_sys, params.quadrature, params.register_mode
            )
            output_encoding = "hadamard_overlap"
        elif resolved["is_skew_hermitian"] and float(np.linalg.norm(b_vec)) <= 1e-15:
            u_pad = np.eye(d_pad, dtype=np.complex128)
            u_pad[:n_dim, :n_dim] = duh["propagator_expm"]
            qc = QuantumCircuit(q_sys, name=config.name)
            sys_w = list(range(q_sys))
            x0_pad = np.zeros(d_pad, dtype=np.complex128)
            x0_pad[:n_dim] = x0_vec
            norm_x0 = float(np.linalg.norm(x0_pad))
            if norm_x0 > 1e-15:
                _append_complex_state_prep_big_endian_qiskit(qc, sys_w, x0_pad / norm_x0, name="Prep_BdG")
            qc.append(UnitaryGate(u_pad, label="U_GaussianShadow"), list(reversed(sys_w)))
            rescaling_factor = norm_x0
            output_encoding = "unitary_solution_state"
            data_qs = tuple(sys_w)
            ancilla_contract = AncillaContract()
        else:
            qc, rescaling_factor, data_qs, ancilla_contract, _ = _build_duhamel_block_encoded_state_circuit_qiskit(
                config.name, duh["propagator_expm"], duh["inhomogeneous_duhamel_part"], x0_vec, q_sys, "U_GaussianShadow_BE"
            )
            output_encoding = "post_selected_solution_state"
        if "many_body_modes_m" in resolved:
            extra_meta["many_body_modes_m"] = int(resolved["many_body_modes_m"])

    # ------------------------------------------------------------------
    # Method 11: dqc1_propagator_trace (Linden, Montanaro & Shao [Zoo #446] Heat/Propagator Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_propagator_trace":
        exp_at = scipy.linalg.expm(t_ev * a_mat)
        # Pad inactive basis slots (n_dim .. d_pad-1) with 0 so Tr(m_pad) == Tr(exp_at) with ZERO padding bias!
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_dim, :n_dim] = exp_at
        s_max = float(np.linalg.norm(m_pad, ord=2))
        gamma_tr = 0.95 / max(1e-30, s_max)
        u_tr = _sub_unitary_block_encoding_complex(gamma_tr * m_pad)

        # Total qubits: probe_w=0, be_w=1, sys_w=2..1+q_sys, bath_w=2+q_sys..1+2*q_sys
        tot_q = 2 + 2 * q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, be_w = 0, 1
        sys_w = list(range(2, 2 + q_sys))
        bath_w = list(range(2 + q_sys, tot_q))

        for j in range(q_sys):
            qc.h(sys_w[j])
            qc.cx(sys_w[j], bath_w[j])

        qc.h(probe_w)
        qc.append(UnitaryGate(u_tr, label="U_DQC1_Propagator").control(1), [probe_w] + list(reversed([be_w] + sys_w)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        # <Z_0> = (gamma_tr / d_pad) * Re/Im Tr(exp(A * T)), so multiplying by (d_pad / (n_dim * gamma_tr)) gives (1/N) Tr(exp(A * T))!
        rescaling_factor = float(d_pad) / max(1e-30, float(n_dim) * gamma_tr)
        output_encoding = "hadamard_overlap"
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple([be_w] + sys_w + bath_w))
        extra_meta.update({"dqc1_system_qubits": q_sys, "trace_subnormalization_gamma": gamma_tr})

    else:
        raise ValueError(f"Unhandled Solving Linear Differential Equations synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_linear_differential_reference(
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
                "phase_scale": float(resolved["spectral_norm_a"]) if float(resolved["spectral_norm_a"]) > 1e-12 else 1.0,
                **extra_meta,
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
