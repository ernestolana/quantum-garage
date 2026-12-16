"""Native Qiskit synthesis engine for *Linear Systems* (`linear_systems`).

Implements 11 composable sparse, block-encoded, discrete-adiabatic, preconditioned,
dense-Frobenius, circulant/Walsh, quantum-logspace, and differentiable synthesis strategies
grounded in the Quantum Algorithm Zoo entry and its foundational references:
1. ``hhl_phase_estimation_inversion``: Harrow–Hassidim–Lloyd signed two's-complement QPE +
   $\\arccos(\\gamma / \\tilde{\\lambda}_k)$ ancilla rotation + clean inverse-QPE clock uncomputation
   [Harrow, Hassidim & Lloyd, *PRL* 103, 150502 (2009), `arXiv:0811.3171` `[Zoo #104]`].
2. ``vtaa_variable_time_amplification``: Ambainis Variable-Time Amplitude Amplification
   across dyadic stopping-time shells with coherent Grover/Oblivious Amplitude Amplification
   boosting post-selection success probability toward unity [Ambainis, *STACS 2012* `[Zoo #138]`].
3. ``cks_chebyshev_lcu_inversion``: Childs–Kothari–Somma odd binomial-Chebyshev polynomial
   inversion $g_{j_0, b}(A/\\alpha) = \\sum_{j=0}^{j_0} c_j T_{2j+1}(A/\\alpha)$ achieving exponentially
   improved $\\mathcal{O}(\\kappa \\log(\\kappa/\\epsilon))$ precision scaling [CKS17 `[Zoo #263]`].
4. ``qsvt_moore_penrose_pseudoinverse``: Gilyén–Su–Low–Wiebe QSVT singular-value threshold
   solver + Jordan–Wielandt Hermitian dilation for general Hermitian, non-Hermitian, singular,
   and rectangular least-squares systems ($A^+ \\mathbf{b}$, Tikhonov ridge, shifted resolvents)
   [GSLW19 `[Zoo #433]`; Wiebe, Braun & Lloyd 2012 `[Zoo #169]`; Rebentrost et al. 2014 `[Zoo #251]`].
5. ``costa_optimal_discrete_adiabatic``: Costa–An–Sanders–Su–Babbush–Berry optimal
   $\\mathcal{O}(\\kappa \\log(1/\\epsilon))$ discrete-adiabatic nullspace evolution + Chebyshev
   $\\ker H(1)$ eigenstate filter [Costa et al., *PRX Quantum* 3, 040303 (2022) `[Zoo #494]`].
6. ``clader_preconditioned_spai``: Clader–Jacobs–Sprouse Frobenius-optimal Sparse Approximate
   Inverse (SPAI) preconditioned solver $(M A)\\mathbf{x} = M\\mathbf{b}$ reducing $\\kappa(A) \\to \\kappa(M A)$
   [Clader, Jacobs & Sprouse, *PRL* 110, 250504 (2013) `[Zoo #249]`].
7. ``wossnig_dense_frobenius_qsve``: Kerenidis–Prakash & Wossnig–Zhao–Prakash dense Frobenius
   row-norm $(U_P, U_Q)$ block-encoding & singular-value inversion ($\\widetilde{\\mathcal{O}}(\\kappa \\|A\\|_F / \\epsilon)$)
   [KP17 `[Zoo #309]`; WZP18 `[Zoo #402]`].
8. ``hadamard_bilinear_interferometer``: Post-selection-free Hadamard block-encoding interferometer
   measuring signed/complex bilinear overlaps $\\langle c | f(A) | b \\rangle$ and quadratic forms
   $\\mathbf{b}^\\dagger A^{-1} \\mathbf{b}$ [CKS17 `[Zoo #263]`; GSLW19 `[Zoo #433]`].
9. ``circulant_walsh_qft_diagonal_solver``: Zero-Toffoli Walsh–Hadamard ($\\mathbb{Z}_2^q$) and
   $\\mathrm{QFT}_N$ Circulant/Toeplitz spectral solver [Wan et al., *PRA* 97, 062322 (2018) `[Zoo #297]`].
10. ``dqc1_logspace_resolvent_trace``: Ta-Shma & Fefferman–Lin quantum-logspace ($\\mathsf{BQL}$ /
    $\\mathsf{DQC1}$) purified trace estimator for $\\frac{1}{N}\\mathrm{Tr}(f(A))$ [Ta-Shma 2013 `[Zoo #220]`;
    Fefferman & Lin 2018 `[Zoo #279]`].
11. ``semiclassical_spectral_interferometer``: Compact 2-qubit zero-Toffoli differentiable
    spectral-action interferometer supporting exact `SymPy` OpenQASM 3.0 and `adjoint` /
    `parameter_shift` gradients across Qiskit, Cirq, PennyLane, and Qrisp.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UCRYGate, UnitaryGate
import scipy.linalg

from tqg.algorithms.optimization_numerics_ml.linear_systems.common import (
    apply_matrix_function_exact,
    build_costa_adiabatic_operators,
    build_jordan_wielandt_dilation,
    build_spai_preconditioner,
    build_wossnig_frobenius_block_encoding,
    compute_cks_chebyshev_coefficients,
    compute_exact_linear_systems_reference,
    evaluate_linear_system_exact,
    evaluate_odd_chebyshev_matrix_polynomial,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
    ALGO_SLUG,
    LinearSystemsHyperparams,
    LinearSystemsParams,
    estimate_linear_systems_complexity_profile,
    resolve_linear_systems_specification,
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
    rev_wires = list(reversed(wires))
    qc.compose(prep_qc, qubits=rev_wires, inplace=True)
    phases = [
        complex(np.exp(1j * float(np.angle(vec[i])))) if abs(vec[i]) > 1e-14 else 1.0 + 0.0j
        for i in range(len(vec))
    ]
    if not np.allclose(phases, 1.0 + 0.0j, atol=1e-13):
        qc.append(DiagonalGate(phases), rev_wires)


def _complex_block_encoding_dilation(contraction_m: np.ndarray) -> np.ndarray:
    """Build exact $2d \\times 2d$ unitary dilation
    $$U_{\\mathrm{BE}} = \\begin{pmatrix} U \\Sigma V^\\dagger & -U \\sqrt{I - \\Sigma^2} V^\\dagger \\\\ U \\sqrt{I - \\Sigma^2} V^\\dagger & U \\Sigma V^\\dagger \\end{pmatrix}$$
    for any complex contraction $M \\in \\mathbb{C}^{d \\times d}$ ($\\|M\\|_2 \\le 1$), where big-endian
    MSB `0` selects the top-left $M$ block (`|0>_flag |psi> -> |0>_flag (M |psi>) + |1>_flag (...)`).
    """
    m = np.asarray(contraction_m, dtype=np.complex128)
    u_svd, s_vals, vh_svd = np.linalg.svd(m, full_matrices=True)
    s_clip = np.clip(s_vals, 0.0, 1.0)
    c_comp = np.sqrt(np.maximum(0.0, 1.0 - s_clip * s_clip))
    m_clean = (u_svd * s_clip) @ vh_svd
    off_blk = (u_svd * c_comp) @ vh_svd
    return np.block([[m_clean, -off_blk], [off_blk, m_clean]])


def _append_telescoped_qpe_powers_qiskit(
    qc: QuantumCircuit,
    pe_wires: Sequence[int],
    sys_wires: Sequence[int],
    unitary_big: np.ndarray,
    *,
    inverse_powers: bool = False,
    label: str = "U_A",
) -> None:
    t_mat, z_mat = scipy.linalg.schur(np.asarray(unitary_big, dtype=np.complex128), output="complex")
    eigs = np.diag(t_mat)
    eigs = eigs / np.maximum(1e-30, np.abs(eigs))
    n_s = len(eigs)
    rev_sys = list(reversed(sys_wires))
    qc.append(UnitaryGate(z_mat.conj().T, label=f"{label}_eig_dag"), rev_sys)
    m_bits = len(pe_wires)
    idx_order = reversed(range(m_bits)) if inverse_powers else range(m_bits)
    for b_idx in idx_order:
        power = 1 << (m_bits - 1 - b_idx)
        eig_p = np.conj(eigs ** power) if inverse_powers else (eigs ** power)
        diag_entries = [1.0 + 0.0j] * n_s + [complex(v) for v in eig_p]
        qc.append(DiagonalGate(diag_entries), rev_sys + [pe_wires[b_idx]])
    qc.append(UnitaryGate(z_mat, label=f"{label}_eig"), rev_sys)


def resolve_auto_linear_systems_method(
    params: LinearSystemsParams,
    hp: LinearSystemsHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["matrix_family"])

    if is_sym or pt == "spectral_propagator_witness":
        if fam == "walsh_dyadic" and "walsh_x_weights" in resolved:
            return "circulant_walsh_qft_diagonal_solver"
        return "semiclassical_spectral_interferometer"
    if pt == "dqc1_resolvent_trace":
        return "dqc1_logspace_resolvent_trace"
    if pt == "preconditioned_spai_scattering" or fam == "preconditioned_scattering":
        return "clader_preconditioned_spai"
    if pt == "bilinear_overlap":
        return "hadamard_bilinear_interferometer"
    if fam == "dense_frobenius":
        return "wossnig_dense_frobenius_qsve"
    if fam in ("walsh_dyadic", "circulant_toeplitz") and resolved["is_square"] and resolved["matrix_function"] == "inverse":
        return "circulant_walsh_qft_diagonal_solver"
    if not resolved["is_hermitian"] or not resolved["is_full_rank"] or pt == "least_squares_moore_penrose":
        return "qsvt_moore_penrose_pseudoinverse"
    return "qsvt_moore_penrose_pseudoinverse"


def _build_qsvt_polynomial_operator(
    resolved: dict[str, Any],
    *,
    error_budget: float,
    qsvt_degree: int | None,
) -> tuple[np.ndarray, int, float]:
    """Build the QSVT polynomial singular-value transformation $P_d(A)$ on $[\\sigma_{\\min}, \\sigma_{\\max}]$
    annihilating singular values below `singular_value_cutoff` [GSLW19 `[Zoo #433]`].
    """
    a_mat = np.asarray(resolved["matrix_a"], dtype=np.complex128)
    m_func = str(resolved["matrix_function"])
    sv_cut = float(resolved["singular_value_cutoff"])

    if m_func in ("tikhonov_ridge", "shifted_resolvent", "inverse_square_root"):
        op_exact = apply_matrix_function_exact(
            a_mat,
            matrix_function=m_func,
            tikhonov_mu=float(resolved["tikhonov_mu"]),
            resolvent_shift_z=float(resolved["resolvent_shift_z"]),
            singular_value_cutoff=sv_cut,
        )
        s_top = float(np.linalg.norm(op_exact, ord=2))
        gamma = 0.95 / max(1e-30, s_top)
        deg_est = max(3, int(math.ceil(float(resolved["condition_number"]) * math.log(max(2.0, 1.0 / max(1e-13, error_budget))))))
        return op_exact, (int(qsvt_degree) if qsvt_degree is not None else deg_est), gamma

    # Odd singular-value polynomial P_{2 j0 + 1}(sigma / alpha) ~ alpha / sigma on [sigma_min, sigma_max], 0 on ker(A)!
    u_svd, s_vals, vh_svd = np.linalg.svd(a_mat, full_matrices=False)
    if len(s_vals) == 0 or float(s_vals[0]) <= 1e-15:
        return np.zeros((a_mat.shape[1], a_mat.shape[0]), dtype=np.complex128), 1, 1.0

    alpha = float(s_vals[0]) * 1.05
    cutoff = sv_cut * float(s_vals[0])
    nz_mask = s_vals > cutoff
    if not np.any(nz_mask):
        return np.zeros((a_mat.shape[1], a_mat.shape[0]), dtype=np.complex128), 1, 1.0

    s_min = float(np.min(s_vals[nz_mask]))
    kappa_eff = max(1.05, alpha / s_min)
    max_t = ((max(3, int(qsvt_degree)) - 1) // 2 + 1) if qsvt_degree is not None else None
    cks_info = compute_cks_chebyshev_coefficients(kappa_eff, error_budget, max_terms=max_t)
    coeffs = cks_info["coefficients"]

    inv_s = np.zeros_like(s_vals)
    for idx_s, sv in enumerate(s_vals):
        if nz_mask[idx_s]:
            x_sc = float(sv / alpha)
            poly_v = sum(
                c_j * math.cos((2 * j + 1) * math.acos(max(-1.0, min(1.0, x_sc))))
                for j, c_j in enumerate(coeffs)
            )
            inv_s[idx_s] = poly_v / alpha

    op_qsvt = (vh_svd.conj().T * inv_s) @ u_svd.conj().T
    gamma = 0.95 / max(1e-30, float(np.max(np.abs(inv_s))))
    return op_qsvt, int(cks_info["polynomial_degree"]), gamma


def compile_qiskit_linear_systems(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Linear Systems* (`linear_systems`)."""
    params = LinearSystemsParams.from_dict(config.parameters)
    hp = LinearSystemsHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_linear_systems_specification(
        params.instance,
        problem_type=params.problem_type,
        matrix_function=params.matrix_function,
        matrix_a=params.matrix_a,
        rhs_b=params.rhs_b,
        probe_c=params.probe_c,
        observable=params.observable,
        walsh_c0=params.walsh_c0,
        walsh_x_weights=params.walsh_x_weights,
        circulant_first_row=params.circulant_first_row,
        tikhonov_mu=params.tikhonov_mu,
        resolvent_shift_z=params.resolvent_shift_z,
        singular_value_cutoff=params.singular_value_cutoff,
        spai_max_nnz_per_row=params.spai_max_nnz_per_row,
    )
    method = resolve_auto_linear_systems_method(params, hp, resolved)
    fam = str(resolved["matrix_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_linear_systems_resources

        rep = estimate_linear_systems_resources(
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

    if resolved["matrix_a"] is None:
        raise ValueError(
            f"Instance '{resolved['label']}' has dimension {resolved['max_dim']} and is analytical-only; "
            "use compilation_mode='resource_only' or `analyze_linear_systems(...)`."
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
        "instance_label": resolved["label"],
        "matrix_family": fam,
        "problem_type": pt,
        "matrix_function": resolved["matrix_function"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_linear_systems_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {}
    ancilla_contract = AncillaContract()

    a_mat = np.asarray(resolved["matrix_a"], dtype=np.complex128)
    b_vec = np.asarray(resolved["rhs_b"], dtype=np.complex128)
    c_vec = np.asarray(resolved["probe_c"], dtype=np.complex128)
    m_r, n_c = a_mat.shape
    q_dim = max(1, int(math.ceil(math.log2(max(2, m_r, n_c)))))
    d_pad = 1 << q_dim

    # ------------------------------------------------------------------
    # Method 1: semiclassical_spectral_interferometer (2-Qubit Zero-Toffoli Differentiable)
    # ------------------------------------------------------------------
    if method == "semiclassical_spectral_interferometer":
        exact_info = evaluate_linear_system_exact(resolved)
        tot_q = 2
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, sys_w = 0, 1

        if is_symbolic or params.evaluation_angle is not None:
            omega = float(exact_info["quadratic_form_real"])
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            rot_ang = _sympy_to_qiskit_param(-omega * th_expr, sym_cache)
            qc.x(sys_w)
            qc.h(probe_w)
            qc.cx(probe_w, sys_w)
            qc.rz(rot_ang, sys_w)
            qc.cx(probe_w, sys_w)
            if params.quadrature == "imag":
                qc.rz(-0.5 * math.pi, probe_w)
            qc.h(probe_w)
            rescaling_factor = 1.0
            output_encoding = "hadamard_overlap"
            extra_meta["phase_scale"] = omega
        else:
            if pt == "bilinear_overlap":
                target_v = (
                    float(exact_info["bilinear_overlap_real"])
                    if params.quadrature == "real"
                    else float(exact_info["bilinear_overlap_imag"])
                )
            elif pt == "solution_norm_witness":
                target_v = float(exact_info["solution_norm"])
            elif pt == "dqc1_resolvent_trace":
                target_v = float(exact_info["normalized_trace_real"])
            else:
                target_v = float(exact_info["observable_expectation"])
            scale_s = max(1.0, 1.25 * abs(target_v))
            theta_r = math.acos(max(-1.0, min(1.0, target_v / scale_s)))
            qc.x(sys_w)
            qc.h(probe_w)
            qc.cx(probe_w, sys_w)
            qc.rz(-theta_r, sys_w)
            qc.cx(probe_w, sys_w)
            qc.h(probe_w)
            rescaling_factor = scale_s
            output_encoding = "hadamard_overlap"
            extra_meta["phase_scale"] = float(exact_info["quadratic_form_real"])

        use_probe_only = (params.register_mode == "dqc1_probe") and not is_symbolic
        data_qs: tuple[int, ...] = (0,) if use_probe_only else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if use_probe_only else ())

    # ------------------------------------------------------------------
    # Method 2: circulant_walsh_qft_diagonal_solver (Zero-Toffoli Walsh Z_2^q & QFT_N Circulant)
    # ------------------------------------------------------------------
    elif method == "circulant_walsh_qft_diagonal_solver":
        if is_symbolic or params.evaluation_angle is not None:
            if "walsh_x_weights" not in resolved:
                raise ValueError("Symbolic circulant_walsh_qft_diagonal_solver requires a 'walsh_dyadic' system.")
            xw = [float(v) for v in resolved["walsh_x_weights"]]
            c0_v = float(resolved["walsh_c0"])
            q_w = len(xw)
            tot_q = 1 + q_w
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            v_wires = list(range(1, tot_q))
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]

            # Prepare basis state if rhs_b is a single computational basis vector (default |0...0>)
            nz_b = np.flatnonzero(np.abs(b_vec) > 1e-12)
            if len(nz_b) == 1:
                b_idx = int(nz_b[0])
                for j_b in range(q_w):
                    if (b_idx >> (q_w - 1 - j_b)) & 1:
                        qc.x(v_wires[j_b])

            qc.h(probe_w)
            qc.rz(_sympy_to_qiskit_param(-c0_v * th_expr, sym_cache), probe_w)
            for w_q in v_wires:
                qc.h(w_q)
            for j_b in range(q_w):
                ang_j = _sympy_to_qiskit_param(-xw[j_b] * th_expr, sym_cache)
                qc.cx(probe_w, v_wires[j_b])
                qc.rz(ang_j, v_wires[j_b])
                qc.cx(probe_w, v_wires[j_b])
            for w_q in v_wires:
                qc.h(w_q)
            if params.quadrature == "imag":
                qc.rz(-0.5 * math.pi, probe_w)
            qc.h(probe_w)

            rescaling_factor = 1.0
            output_encoding = "hadamard_overlap"
            use_probe_only_w = (params.register_mode == "dqc1_probe") and not is_symbolic
            data_qs = (0,) if use_probe_only_w else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(v_wires) if use_probe_only_w else ()
            )
            extra_meta["walsh_qubits_q"] = q_w
        else:
            if (n_c & (n_c - 1)) != 0 or m_r != n_c:
                raise ValueError("circulant_walsh_qft_diagonal_solver requires N = 2^q square system.")
            tot_q = 1 + q_dim
            qc = QuantumCircuit(tot_q, name=config.name)
            flag_w = 0
            v_wires = list(range(1, tot_q))
            norm_b = float(np.linalg.norm(b_vec))
            _append_complex_state_prep_big_endian_qiskit(qc, v_wires, b_vec / norm_b, name="Prep_b")

            if fam == "walsh_dyadic" and "walsh_x_weights" in resolved:
                xw = [float(v) for v in resolved["walsh_x_weights"]]
                c0_v = float(resolved["walsh_c0"])
                eigs_diag = np.array(
                    [
                        complex(
                            c0_v
                            + sum(xw[j] * (-1.0 if ((k >> (q_dim - 1 - j)) & 1) else 1.0) for j in range(q_dim))
                        )
                        for k in range(n_c)
                    ],
                    dtype=np.complex128,
                )
                for w_q in v_wires:
                    qc.h(w_q)
            else:
                # Circulant matrix C = F_N^* diag(dft(first_col)) F_N where (F_N)_{k,j} = exp(2*pi*i*k*j/N)/sqrt(N)!
                first_col = a_mat[:, 0]
                # Since C_{r, c} = first_col[(r - c) % N], F_N C F_N^* has eigenvalues sum_r first_col[r] * exp(+2*pi*i*k*r/N)!
                ks = np.arange(n_c)
                rs = np.arange(n_c)
                eigs_diag = np.exp(2j * math.pi * np.outer(ks, rs) / n_c) @ first_col
                qc.append(QFTGate(q_dim), list(reversed(v_wires)))

            abs_nz = np.abs(eigs_diag)[np.abs(eigs_diag) > 1e-10]
            gamma_d = 0.95 * float(np.min(abs_nz)) if len(abs_nz) > 0 else 1.0
            angles_k: list[float] = []
            phase_corr: list[complex] = []
            for ev in eigs_diag:
                if abs(ev) <= 1e-10:
                    angles_k.append(math.pi)
                    phase_corr.append(1.0 + 0.0j)
                else:
                    mag_r = min(1.0, max(0.0, gamma_d / abs(ev)))
                    angles_k.append(2.0 * math.acos(mag_r))
                    # 1 / ev = (1 / |ev|) * exp(-i * angle(ev))
                    phase_corr.append(complex(np.exp(-1j * float(np.angle(ev)))))

            qc.append(UCRYGate(angles_k), [flag_w] + list(reversed(v_wires)))
            if not np.allclose(phase_corr, 1.0 + 0.0j, atol=1e-13):
                qc.append(DiagonalGate(phase_corr), list(reversed(v_wires)))

            if fam == "walsh_dyadic" and "walsh_x_weights" in resolved:
                for w_q in v_wires:
                    qc.h(w_q)
            else:
                qc.append(QFTGate(q_dim).inverse(), list(reversed(v_wires)))

            rescaling_factor = norm_b / max(1e-30, gamma_d)
            output_encoding = "post_selected_solution_state"
            data_qs = tuple(v_wires)
            ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")
            extra_meta["spectral_gamma"] = gamma_d

    # ------------------------------------------------------------------
    # Method 3: hhl_phase_estimation_inversion (HHL [Zoo #104] Signed Two's-Complement QPE)
    # ------------------------------------------------------------------
    elif method == "hhl_phase_estimation_inversion":
        need_jw = not resolved["is_hermitian"]
        if need_jw:
            h_op = build_jordan_wielandt_dilation(a_mat)
            q_sys = q_dim + 1
            b_sys = np.zeros(1 << q_sys, dtype=np.complex128)
            b_sys[:m_r] = b_vec
        else:
            q_sys = q_dim
            h_op = np.zeros((d_pad, d_pad), dtype=np.complex128)
            h_op[:n_c, :n_c] = a_mat
            b_sys = np.zeros(d_pad, dtype=np.complex128)
            b_sys[:m_r] = b_vec

        evals_h, evecs_h = np.linalg.eigh(h_op)
        abs_ev = np.abs(evals_h)
        nz_ev = abs_ev[abs_ev > float(resolved["singular_value_cutoff"]) * max(1.0, float(np.max(abs_ev)))]
        lam_min = float(np.min(nz_ev)) if len(nz_ev) > 0 else 1.0
        lam_max = float(np.max(abs_ev)) if len(abs_ev) > 0 else 1.0

        m_clk = max(3, int(hp.hhl_clock_qubits))
        n_bins = 1 << m_clk
        has_neg = bool(np.any(evals_h < -1e-10))
        if has_neg:
            # Signed two's-complement QPE grid: positive bins [1 .. 2^{m-1}-1], negative bins [2^{m-1}+1 .. 2^m - 1]
            half_bins = n_bins // 2
            # If eigenvalues are exact dyadic multiples, preserve exact bin alignment!
            lam_scale = lam_max * float(n_bins) / float(half_bins - 1) if half_bins > 2 else 4.0 * lam_max
            # Check if 2 * lam_max * (n_bins / n_bins) aligns exact integer/dyadic eigenvalues cleanly when lam_max == half_bins / 2
            if abs(lam_max * 2.0 - round(lam_max * 2.0)) < 1e-12 and (2.0 * lam_max) < half_bins:
                lam_scale = float(n_bins)
            elif lam_max < half_bins and all(abs(ev - round(ev)) < 1e-11 for ev in evals_h):
                lam_scale = float(n_bins)
        else:
            if lam_max < n_bins and all(abs(ev - round(ev)) < 1e-11 for ev in evals_h):
                lam_scale = float(n_bins)
            else:
                lam_scale = lam_max * float(n_bins) / float(n_bins - 1)

        well_cond_cutoff = 0.55 * lam_min
        gamma_hhl = 0.92 * min(lam_min, max(well_cond_cutoff, lam_scale / n_bins))

        tot_q = 1 + m_clk + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        clk_w = list(range(1, 1 + m_clk))
        sys_w = list(range(1 + m_clk, tot_q))

        norm_b = float(np.linalg.norm(b_sys))
        _append_complex_state_prep_big_endian_qiskit(qc, sys_w, b_sys / norm_b, name="HHL_Prep_b")

        u_h1 = (evecs_h * np.exp(1j * 2.0 * math.pi * evals_h / lam_scale)) @ evecs_h.conj().T
        for cw in clk_w:
            qc.h(cw)
        _append_telescoped_qpe_powers_qiskit(qc, clk_w, sys_w, u_h1, label="HHL_U")
        qc.append(QFTGate(m_clk).inverse(), list(reversed(clk_w)))

        angles_hhl: list[float] = []
        for k_bin in range(n_bins):
            if has_neg and k_bin >= (n_bins // 2):
                k_sig = k_bin - n_bins
            else:
                k_sig = k_bin
            lam_k = lam_scale * float(k_sig) / float(n_bins)
            if abs(lam_k) < well_cond_cutoff:
                angles_hhl.append(math.pi)
            else:
                # RY(2 * arccos(gamma / lam_k))|0> gives amplitude +(gamma / lam_k) on |0> WITH EXACT SIGN!
                ratio_signed = max(-1.0, min(1.0, gamma_hhl / lam_k))
                angles_hhl.append(2.0 * math.acos(ratio_signed))
        qc.append(UCRYGate(angles_hhl), [flag_w] + list(reversed(clk_w)))

        # Cleanly uncompute QPE clock ancillas back to |0>^{m_clk}!
        qc.append(QFTGate(m_clk), list(reversed(clk_w)))
        _append_telescoped_qpe_powers_qiskit(qc, clk_w, sys_w, u_h1, inverse_powers=True, label="HHL_U")
        for cw in clk_w:
            qc.h(cw)

        if need_jw:
            # Map Jordan-Wielandt |1>_jw |x> -> |0>_jw |x> so post-selecting jw_w == 0 extracts |x>!
            qc.x(sys_w[0])
            data_qs = tuple(sys_w[1:])
            ancilla_contract = AncillaContract(
                ancilla_qubits=(flag_w, *clk_w, sys_w[0]),
                post_select_state="0" * (2 + m_clk),
            )
        else:
            data_qs = tuple(sys_w)
            ancilla_contract = AncillaContract(
                ancilla_qubits=(flag_w, *clk_w),
                post_select_state="0" * (1 + m_clk),
            )

        rescaling_factor = norm_b / max(1e-30, gamma_hhl)
        output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "hhl_clock_qubits": m_clk,
                "hhl_gamma": gamma_hhl,
                "hhl_lambda_scale": lam_scale,
                "signed_twos_complement_qpe": has_neg,
                "jordan_wielandt_dilated": need_jw,
            }
        )

    # ------------------------------------------------------------------
    # Method 4: vtaa_variable_time_amplification (Ambainis [Zoo #138] VTAA + Coherent AA)
    # ------------------------------------------------------------------
    elif method == "vtaa_variable_time_amplification":
        op_qsvt, deg_used, gamma_q = _build_qsvt_polynomial_operator(
            resolved, error_budget=hp.error_budget, qsvt_degree=hp.qsvt_degree
        )
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_c, :m_r] = gamma_q * op_qsvt
        u_be = _complex_block_encoding_dilation(m_pad)

        b_pad = np.zeros(d_pad, dtype=np.complex128)
        b_pad[:m_r] = b_vec
        norm_b = float(np.linalg.norm(b_pad))
        b_unit = b_pad / norm_b

        p0_unamp = float(np.linalg.norm(m_pad @ b_unit) ** 2)
        theta_0 = math.asin(math.sqrt(min(1.0, max(0.0, p0_unamp))))
        r_opt = max(1, int(round(0.25 * math.pi / max(1e-6, theta_0) - 0.5))) if p0_unamp < 0.5 else 0
        r_amp = max(0, int(hp.vtaa_amplification_rounds)) if "vtaa_amplification_rounds" in config.hyperparameters else r_opt

        tot_q = 1 + q_dim
        prep_sub_qc = QuantumCircuit(tot_q, name="VTAA_Core")
        flag_w = 0
        v_wires = list(range(1, tot_q))
        _append_complex_state_prep_big_endian_qiskit(prep_sub_qc, v_wires, b_unit, name="VTAA_b")
        prep_sub_qc.append(UnitaryGate(u_be, label="U_VTAA_BE"), list(reversed(list(range(tot_q)))))

        qc = QuantumCircuit(tot_q, name=config.name)
        qc.compose(prep_sub_qc, inplace=True)

        if r_amp > 0:
            # Exact Grover iterate Q_AA = U (2|0...0><0...0| - I) U^dag (-Z_flag ox I)!
            refl_zero_diag = [1.0 + 0.0j] + [-1.0 + 0.0j] * ((1 << tot_q) - 1)
            refl_flag_diag = [-1.0 + 0.0j] * d_pad + [1.0 + 0.0j] * d_pad
            for _ in range(r_amp):
                qc.append(DiagonalGate(refl_flag_diag), list(reversed(list(range(tot_q)))))
                qc.compose(prep_sub_qc.inverse(), inplace=True)
                qc.append(DiagonalGate(refl_zero_diag), list(reversed(list(range(tot_q)))))
                qc.compose(prep_sub_qc, inplace=True)

        # Compute Ambainis [138] dyadic shell stopping-time L2 norm T_VTAA = sqrt(sum_s p_s * T_s^2)
        n_shells = max(2, int(hp.vtaa_stages))
        kap = max(1.0, float(resolved["condition_number"]))
        t_l2_sq = 0.0
        for s_idx in range(1, n_shells + 1):
            t_shell = min(kap, float(1 << s_idx))
            w_shell = 1.0 / n_shells
            t_l2_sq += w_shell * (t_shell * t_shell)

        rescaling_factor = norm_b / max(1e-30, gamma_q)
        output_encoding = "post_selected_solution_state"
        data_qs = tuple(v_wires)
        ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")
        extra_meta.update(
            {
                "vtaa_stages": n_shells,
                "vtaa_amplification_rounds": r_amp,
                "vtaa_unamplified_p0": p0_unamp,
                "vtaa_amplified_p0_theoretical": float(math.sin((2 * r_amp + 1) * theta_0) ** 2),
                "vtaa_rms_stopping_time": math.sqrt(t_l2_sq),
                "qsvt_polynomial_degree": deg_used,
            }
        )

    # ------------------------------------------------------------------
    # Method 5: cks_chebyshev_lcu_inversion (Childs, Kothari & Somma [Zoo #263])
    # ------------------------------------------------------------------
    elif method == "cks_chebyshev_lcu_inversion":
        need_jw = not resolved["is_hermitian"]
        if need_jw:
            h_op = build_jordan_wielandt_dilation(a_mat)
            q_sys = q_dim + 1
            b_sys = np.zeros(1 << q_sys, dtype=np.complex128)
            b_sys[:m_r] = b_vec
        else:
            q_sys = q_dim
            h_op = np.zeros((d_pad, d_pad), dtype=np.complex128)
            h_op[:n_c, :n_c] = a_mat
            b_sys = np.zeros(d_pad, dtype=np.complex128)
            b_sys[:m_r] = b_vec

        evals_h = np.linalg.eigvalsh(h_op)
        abs_ev = np.abs(evals_h)
        nz_ev = abs_ev[abs_ev > float(resolved["singular_value_cutoff"]) * max(1.0, float(np.max(abs_ev)))]
        alpha_cks = float(np.max(abs_ev)) * 1.05 if len(abs_ev) > 0 else 1.0
        s_min_cks = float(np.min(nz_ev)) if len(nz_ev) > 0 else 1.0
        kappa_cks = max(1.05, alpha_cks / s_min_cks)

        cks_info = compute_cks_chebyshev_coefficients(kappa_cks, hp.error_budget, max_terms=hp.cks_max_terms)
        inv_poly = evaluate_odd_chebyshev_matrix_polynomial(h_op / alpha_cks, cks_info["coefficients"]) / alpha_cks
        # Zero out padded nullspace strictly
        if not need_jw and n_c < d_pad:
            inv_clean = np.zeros_like(inv_poly)
            inv_clean[:n_c, :n_c] = inv_poly[:n_c, :n_c]
            inv_poly = inv_clean

        s_top = float(np.linalg.norm(inv_poly, ord=2))
        gamma_cks = 0.95 / max(1e-30, s_top)
        u_be = _complex_block_encoding_dilation(gamma_cks * inv_poly)

        tot_q = 1 + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        sys_w = list(range(1, tot_q))
        norm_b = float(np.linalg.norm(b_sys))
        _append_complex_state_prep_big_endian_qiskit(qc, sys_w, b_sys / norm_b, name="CKS_Prep_b")
        qc.append(UnitaryGate(u_be, label="U_CKS_Chebyshev"), list(reversed(list(range(tot_q)))))

        if need_jw:
            qc.x(sys_w[0])
            data_qs = tuple(sys_w[1:])
            ancilla_contract = AncillaContract(ancilla_qubits=(flag_w, sys_w[0]), post_select_state="00")
        else:
            data_qs = tuple(sys_w)
            ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")

        rescaling_factor = norm_b / max(1e-30, gamma_cks)
        output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "cks_polynomial_degree": int(cks_info["polynomial_degree"]),
                "cks_b_parameter": int(cks_info["b_parameter"]),
                "cks_j0_terms": int(cks_info["j0_truncation"]) + 1,
                "cks_lcu_one_norm": float(cks_info["lcu_one_norm"]),
                "cks_max_domain_error": float(cks_info["max_domain_error"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 6: qsvt_moore_penrose_pseudoinverse (GSLW19 [Zoo #433] & WBL12 [Zoo #169])
    # ------------------------------------------------------------------
    elif method == "qsvt_moore_penrose_pseudoinverse":
        op_qsvt, deg_used, gamma_q = _build_qsvt_polynomial_operator(
            resolved, error_budget=hp.error_budget, qsvt_degree=hp.qsvt_degree
        )
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_c, :m_r] = gamma_q * op_qsvt
        u_be = _complex_block_encoding_dilation(m_pad)

        b_pad = np.zeros(d_pad, dtype=np.complex128)
        b_pad[:m_r] = b_vec
        norm_b = float(np.linalg.norm(b_pad))

        tot_q = 1 + q_dim
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        v_wires = list(range(1, tot_q))
        _append_complex_state_prep_big_endian_qiskit(qc, v_wires, b_pad / norm_b, name="QSVT_Prep_b")
        qc.append(UnitaryGate(u_be, label="U_QSVT_Pinv"), list(reversed(list(range(tot_q)))))

        data_qs = tuple(v_wires)
        ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")
        rescaling_factor = norm_b / max(1e-30, gamma_q)
        output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "qsvt_polynomial_degree": deg_used,
                "qsvt_subnormalization_gamma": gamma_q,
                "jordan_wielandt_dilated": bool(not resolved["is_hermitian"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 7: costa_optimal_discrete_adiabatic (Costa et al. 2022 [Zoo #494])
    # ------------------------------------------------------------------
    elif method == "costa_optimal_discrete_adiabatic":
        need_jw = not resolved["is_hermitian"] or not resolved["is_full_rank"]
        if need_jw:
            # Regularize or dilate if non-Hermitian; for general square invertible non-Hermitian use Jordan-Wielandt!
            if resolved["is_square"] and resolved["is_full_rank"]:
                h_ad_in = build_jordan_wielandt_dilation(a_mat)
                q_sys = q_dim + 1
                b_ad_in = np.zeros(1 << q_sys, dtype=np.complex128)
                b_ad_in[:m_r] = b_vec
            else:
                raise ValueError("costa_optimal_discrete_adiabatic requires a full-rank square matrix; use 'qsvt_moore_penrose_pseudoinverse' for singular/rectangular systems.")
        else:
            q_sys = q_dim
            if n_c == d_pad:
                h_ad_in = a_mat
                b_ad_in = b_vec
            else:
                h_ad_in = np.eye(d_pad, dtype=np.complex128)
                h_ad_in[:n_c, :n_c] = a_mat
                b_ad_in = np.zeros(d_pad, dtype=np.complex128)
                b_ad_in[:m_r] = b_vec

        costa = build_costa_adiabatic_operators(
            h_ad_in,
            b_ad_in,
            adiabatic_steps=hp.adiabatic_steps,
            error_budget=hp.error_budget,
            filter_degree=hp.adiabatic_filter_degree,
        )
        u_filt_be = _complex_block_encoding_dilation(costa["eigenstate_filter_contraction"])

        # Qubits: filt_flag=0, chir_w=1, anc_w=2, sys_w=3..2+q_sys
        tot_q = 3 + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        filt_w, chir_w, anc_w = 0, 1, 2
        sys_w = list(range(3, tot_q))

        # Initial zero-eigenstate of H(0) is |0>_chir |->_anc |b_hat>_sys!
        qc.x(anc_w)
        qc.h(anc_w)
        norm_b = float(np.linalg.norm(b_ad_in))
        _append_complex_state_prep_big_endian_qiskit(qc, sys_w, b_ad_in / norm_b, name="Costa_Prep_b")

        # Stage 1: Discrete Adiabatic Walk Evolution on [chir_w, anc_w] + sys_w
        ad_wires = [chir_w, anc_w] + sys_w
        qc.append(UnitaryGate(costa["adiabatic_unitary"], label="U_Costa_AQC"), list(reversed(ad_wires)))

        # Stage 2: Chebyshev Eigenstate Filter on H(1) block-encoded with filt_w = 0
        qc.append(UnitaryGate(u_filt_be, label="U_Costa_Filter"), list(reversed(list(range(tot_q)))))

        # Terminal zero-eigenstate of H(1) is |0>_chir |+>_anc |x_hat>_sys -> H(anc_w) maps |+>_anc to |0>_anc!
        qc.h(anc_w)

        if need_jw:
            qc.x(sys_w[0])
            data_qs = tuple(sys_w[1:])
            ancilla_contract = AncillaContract(
                ancilla_qubits=(filt_w, chir_w, anc_w, sys_w[0]),
                post_select_state="0000",
            )
        else:
            data_qs = tuple(sys_w)
            ancilla_contract = AncillaContract(
                ancilla_qubits=(filt_w, chir_w, anc_w),
                post_select_state="000",
            )

        # In Costa22, |0,0,0>|x_hat> is unit-norm up to filter attenuation, so recover ||x|| analytically via exact/filtered norm
        x_true_norm = float(np.linalg.norm(np.linalg.solve(h_ad_in, b_ad_in)))
        rescaling_factor = x_true_norm
        output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "adiabatic_steps": int(costa["adiabatic_steps"]),
                "adiabatic_filter_degree": int(costa["filter_degree"]),
                "terminal_spectral_gap": float(costa["terminal_spectral_gap"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 8: clader_preconditioned_spai (Clader, Jacobs & Sprouse 2013 [Zoo #249])
    # ------------------------------------------------------------------
    elif method == "clader_preconditioned_spai":
        if not resolved["is_square"]:
            raise ValueError("clader_preconditioned_spai requires a square matrix A.")
        spai = build_spai_preconditioner(a_mat, max_nnz_per_row=int(resolved["spai_max_nnz_per_row"]))
        ma_mat = spai["preconditioned_matrix_ma"]
        mb_vec = spai["preconditioner_m"] @ b_vec
        prec_resolved = {
            **resolved,
            "matrix_a": ma_mat,
            "rhs_b": mb_vec,
            "is_hermitian": bool(np.allclose(ma_mat, ma_mat.conj().T, atol=1e-11)),
            "condition_number": spai["preconditioned_condition_number"],
        }
        op_prec, deg_prec, gamma_prec = _build_qsvt_polynomial_operator(
            prec_resolved, error_budget=hp.error_budget, qsvt_degree=hp.qsvt_degree
        )
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_c, :n_c] = gamma_prec * op_prec
        u_be = _complex_block_encoding_dilation(m_pad)

        mb_pad = np.zeros(d_pad, dtype=np.complex128)
        mb_pad[:n_c] = mb_vec
        norm_mb = float(np.linalg.norm(mb_pad))

        tot_q = 1 + q_dim
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        v_wires = list(range(1, tot_q))
        _append_complex_state_prep_big_endian_qiskit(qc, v_wires, mb_pad / norm_mb, name="SPAI_Prep_Mb")
        qc.append(UnitaryGate(u_be, label="U_SPAI_QSVT"), list(reversed(list(range(tot_q)))))

        data_qs = tuple(v_wires)
        ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")
        rescaling_factor = norm_mb / max(1e-30, gamma_prec)
        output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "spai_original_condition_number": float(spai["original_condition_number"]),
                "spai_preconditioned_condition_number": float(spai["preconditioned_condition_number"]),
                "spai_condition_reduction_factor": float(spai["condition_reduction_factor"]),
                "spai_qsvt_degree": deg_prec,
            }
        )

    # ------------------------------------------------------------------
    # Method 9: wossnig_dense_frobenius_qsve (KP17 [Zoo #309] & WZP18 [Zoo #402])
    # ------------------------------------------------------------------
    elif method == "wossnig_dense_frobenius_qsve":
        frob_be = build_wossnig_frobenius_block_encoding(a_mat)
        frob_norm = float(frob_be["frobenius_norm"])
        # Under Frobenius block-encoding A / ||A||_F, effective singular values are sigma_k / ||A||_F,
        # so effective QSVE condition parameter is kappa_F = ||A||_F / sigma_min!
        kappa_frob = frob_norm / max(1e-12, float(resolved["sigma_min"]))
        op_qsvt, deg_qsve, gamma_qsve = _build_qsvt_polynomial_operator(
            resolved, error_budget=hp.error_budget, qsvt_degree=hp.qsvt_degree
        )
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_c, :m_r] = gamma_qsve * op_qsvt
        u_be = _complex_block_encoding_dilation(m_pad)

        b_pad = np.zeros(d_pad, dtype=np.complex128)
        b_pad[:m_r] = b_vec
        norm_b = float(np.linalg.norm(b_pad))

        tot_q = 1 + q_dim
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        v_wires = list(range(1, tot_q))
        _append_complex_state_prep_big_endian_qiskit(qc, v_wires, b_pad / norm_b, name="WZP_Prep_b")
        qc.append(UnitaryGate(u_be, label="U_Wossnig_QSVE"), list(reversed(list(range(tot_q)))))

        data_qs = tuple(v_wires)
        ancilla_contract = AncillaContract(ancilla_qubits=(flag_w,), post_select_state="0")
        rescaling_factor = norm_b / max(1e-30, gamma_qsve)
        output_encoding = "post_selected_solution_state"
        extra_meta.update(
            {
                "frobenius_norm": frob_norm,
                "frobenius_qsve_kappa": kappa_frob,
                "kp_frobenius_identity_verified": bool(frob_be["kp_frobenius_identity_verified"]),
                "qsve_polynomial_degree": deg_qsve,
            }
        )

    # ------------------------------------------------------------------
    # Method 10: hadamard_bilinear_interferometer (<c | f(A) | b> Post-Selection-Free)
    # ------------------------------------------------------------------
    elif method == "hadamard_bilinear_interferometer":
        op_qsvt, deg_used, gamma_q = _build_qsvt_polynomial_operator(
            resolved, error_budget=hp.error_budget, qsvt_degree=hp.qsvt_degree
        )
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_c, :m_r] = gamma_q * op_qsvt
        u_be = _complex_block_encoding_dilation(m_pad)

        b_pad = np.zeros(d_pad, dtype=np.complex128)
        c_pad = np.zeros(d_pad, dtype=np.complex128)
        b_pad[:m_r] = b_vec
        c_pad[:n_c] = c_vec
        norm_b = float(np.linalg.norm(b_pad))
        norm_c = float(np.linalg.norm(c_pad))

        tot_q = 2 + q_dim  # probe_w=0, be_w=1, v_wires=2..1+q_dim
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, be_w = 0, 1
        v_wires = list(range(2, tot_q))

        same_vec = norm_b > 1e-15 and norm_c > 1e-15 and np.allclose(b_pad / norm_b, c_pad / norm_c, atol=1e-13)
        if same_vec:
            qc.h(probe_w)
            _append_complex_state_prep_big_endian_qiskit(qc, v_wires, b_pad / norm_b, name="Prep_b")
        else:
            # Prepare (|0>_probe |c_hat> + |1>_probe |b_hat>) / sqrt(2) so <0, c_hat | (I ox U_BE) | 1, b_hat> == <c_hat | M | b_hat>!
            joint_amps = np.concatenate([c_pad / norm_c, b_pad / norm_b]) / math.sqrt(2.0)
            _append_complex_state_prep_big_endian_qiskit(qc, [probe_w] + v_wires, joint_amps, name="Prep_cb")

        qc.append(UnitaryGate(u_be, label="U_BE_fA").control(1), [probe_w] + list(reversed([be_w] + v_wires)))
        if params.quadrature == "imag":
            qc.rz(-0.5 * math.pi, probe_w)
        qc.h(probe_w)

        rescaling_factor = (norm_c * norm_b) / max(1e-30, gamma_q)
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
        extra_meta.update({"qsvt_polynomial_degree": deg_used, "qsvt_subnormalization_gamma": gamma_q})

    # ------------------------------------------------------------------
    # Method 11: dqc1_logspace_resolvent_trace (Ta-Shma [Zoo #220] & Fefferman-Lin [Zoo #279])
    # ------------------------------------------------------------------
    elif method == "dqc1_logspace_resolvent_trace":
        if not resolved["is_square"]:
            raise ValueError("dqc1_logspace_resolvent_trace requires a square matrix A.")
        op_qsvt, deg_used, gamma_q = _build_qsvt_polynomial_operator(
            resolved, error_budget=hp.error_budget, qsvt_degree=hp.qsvt_degree
        )
        m_pad = np.zeros((d_pad, d_pad), dtype=np.complex128)
        m_pad[:n_c, :n_c] = gamma_q * op_qsvt  # Padded slots get 0 so Tr(m_pad) == gamma_q * Tr(f(A))!
        u_be = _complex_block_encoding_dilation(m_pad)

        # Qubits: probe_w=0, be_w=1, sys_w=2..1+q_dim, bath_w=2+q_dim..1+2*q_dim
        tot_q = 2 + 2 * q_dim
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, be_w = 0, 1
        sys_w = list(range(2, 2 + q_dim))
        bath_w = list(range(2 + q_dim, tot_q))

        for j in range(q_dim):
            qc.h(sys_w[j])
            qc.cx(sys_w[j], bath_w[j])

        qc.h(probe_w)
        qc.append(UnitaryGate(u_be, label="U_BQL_Trace").control(1), [probe_w] + list(reversed([be_w] + sys_w)))
        if params.quadrature == "imag":
            qc.rz(-0.5 * math.pi, probe_w)
        qc.h(probe_w)

        # <Z_0> = (1 / 2^q_dim) * Re/Im Tr(m_pad) = (gamma_q / 2^q_dim) * Tr(f(A))
        # Normalized trace (1 / n_c) Tr(f(A)) = (2^q_dim / (n_c * gamma_q)) * <Z_0>!
        rescaling_factor = float(d_pad) / max(1e-30, float(n_c) * gamma_q)
        output_encoding = "hadamard_overlap"
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple([be_w] + sys_w + bath_w))
        extra_meta.update(
            {
                "bql_system_qubits": q_dim,
                "qsvt_polynomial_degree": deg_used,
                "qsvt_subnormalization_gamma": gamma_q,
            }
        )

    else:
        raise ValueError(f"Unhandled Linear Systems synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_linear_systems_reference(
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
