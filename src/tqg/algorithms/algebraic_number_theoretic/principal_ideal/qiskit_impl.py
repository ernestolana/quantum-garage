"""Native Qiskit synthesis engine for *Principal Ideal* (`principal_ideal`).

Implements 10 composable bivariate irrational-period HSP, low-qubit reduced-form HSP,
clean-ancilla shift-eigenstate QPE, arbitrary-degree $S$-unit lattice HSP, cyclotomic
short-generator CVP, $\\mathrm{Factoring} \\le_P \\mathrm{Pell} \\le_P \\mathrm{PIP}$ reduction,
imaginary-quadratic class-group HSP, zero-Toffoli dyadic Fourier, $\\mathsf{DQC1}$ trace,
and semiclassical interferometer strategies grounded in the Quantum Algorithm Zoo entry
and its cited references:
1. ``hallgren_bivariate_pip_hsp``: Hallgren's $\\mathrm{poly}(n)$-time Bivariate
   $(\\mathrm{QFT}_{Q_1}^\\dagger \\otimes \\mathrm{QFT}_{Q_2}^\\dagger)$ Principal Ideal HSP over
   Shanks' infrastructure of $\\mathbb{Z}[\\sqrt{d}]$ [Hallgren, *STOC '02* & *J. ACM* 54(1):4 (2007) [Zoo #49];
   Jozsa, `arXiv:quant-ph/0302134` (2003)].
2. ``schmidt_reduced_form_pip``: Schmidt's Many-to-One Low-Qubit Coarse Reduced-Form
   Principal Ideal HSP omitting fine micro-offset bins [Schmidt, `arXiv:0912.4807` (2009) [Zoo #131]].
3. ``kitaev_shift_eigenstate_pip_qpe``: Clean-Ancilla Telescoped Infrastructure-Shift
   Eigenstate QPE with exact Fourier ground-mode uncomputation $|\\chi_0\\rangle \\mapsto |0\\rangle^{\\otimes n_s}$
   [Kitaev 1995; Hallgren [Zoo #49]].
4. ``biasse_song_s_unit_pip``: Biasse & Song's Arbitrary-Degree Number-Field $S$-Unit
   Lattice HSP + Hermite Normal Form (`HNF`) Solver scaling polynomially in field degree
   $[K : \\mathbb{Q}]$ [Biasse & Song, *SODA '16*, pp. 893–902 [Zoo #329]; EHKS14 [Zoo #213]; Hallgren [Zoo #50]].
5. ``cyclotomic_short_generator_pip``: Cyclotomic Log-Unit Lattice QFT + Babai CVP Short
   Principal Ideal (`SPIP`) Solver for algebraically structured ideal lattices
   [Cramer, Ducas, Peikert & Regev, *EUROCRYPT '16* (`arXiv:1511.04845`); Biasse & Song [Zoo #329]].
6. ``pell_and_factoring_via_pip``: Full Quantum Hardness Reduction Chain
   $\\mathrm{Factoring}(N) \\le_P \\mathrm{Pell}(N) \\le_P \\mathrm{PIP}(\\mathbb{Z}[\\sqrt{N}], J)$ [Hallgren [Zoo #49]].
7. ``imaginary_quadratic_class_hsp``: Finite Abelian Class-Group HSP & Cornacchia Norm
   Generator Solver for Imaginary Quadratic Orders $\\mathbb{Z}[\\sqrt{d}]$ ($d < 0$) [Gauss 1801; Biasse & Song [Zoo #329]].
8. ``compiled_dyadic_generator_circuit``: Zero-Toffoli ``{X, H, RZ, CNOT}`` Principality-Flagged
   Dyadic Log-Generator Fourier Circuit.
9. ``dqc1_ideal_norm_trace_witness``: One-Clean-Qubit ($\\mathsf{DQC1}$) Purified Ideal-Norm
   & Archimedean Generator Trace Estimator [Knill & Laflamme 1998].
10. ``semiclassical_pip_phase_interferometer``: 2-Qubit Toffoli-Free Archimedean Log-Generator
    Phase Interferometer supporting symbolic ``SymPy`` ``evaluation_angle`` differentiation,
    OpenQASM 3.0, and pulse lowering [Griffiths & Niu 1996].
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, UnitaryGate
import scipy.linalg

from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import (
    build_bivariate_pip_oracle_table,
    build_cyclotomic_unit_basis,
    compute_exact_principal_ideal_reference,
    evaluate_principal_ideal_exact,
    solve_pell_and_factoring_via_pip_exact,
    tapered_qpe_window_amplitudes,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
    ALGO_SLUG,
    PrincipalIdealHyperparams,
    PrincipalIdealParams,
    estimate_principal_ideal_complexity_profile,
    resolve_principal_ideal_specification,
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


def _append_cphase_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    ctrl_w: int,
    targ_w: int,
    phase_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Apply controlled-phase $\\mathrm{diag}(1, 1, 1, e^{i \\phi})$ up to global phase using only ``{RZ, CNOT}``."""
    half_p = _sympy_to_qiskit_param(0.5 * phase_expr, sym_cache)
    neg_half_p = _sympy_to_qiskit_param(-0.5 * phase_expr, sym_cache)
    qc.rz(half_p, ctrl_w)
    qc.rz(half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    qc.rz(neg_half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    if isinstance(half_p, (int, float)):
        qc.global_phase += 0.5 * float(half_p)


def _append_pure_gate_iqft_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    sym_cache: dict[str, Parameter],
) -> None:
    """Zero-Toffoli ``{H, RZ, CNOT}`` inverse QFT on big-endian ``wires``."""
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


def _append_xor_oracle_table_qiskit(
    qc: QuantumCircuit,
    idx_wires: Sequence[int],
    lbl_wires: Sequence[int],
    int_labels: Sequence[int],
    *,
    gate_label: str = "U_pip_oracle",
) -> None:
    """Synthesize reversible XOR table $|x\\rangle|y\\rangle \\mapsto |x\\rangle|y \\oplus f(x)\\rangle$ on big-endian wires."""
    q_idx = len(idx_wires)
    q_lbl = len(lbl_wires)
    dim_idx = 1 << q_idx
    dim_lbl = 1 << q_lbl
    tot_dim = dim_idx * dim_lbl
    perm = np.zeros((tot_dim, tot_dim), dtype=complex)
    for x_val in range(dim_idx):
        fx = int(int_labels[x_val]) & (dim_lbl - 1)
        base_x = x_val << q_lbl
        for y_val in range(dim_lbl):
            col = base_x | y_val
            row = base_x | (y_val ^ fx)
            perm[row, col] = 1.0 + 0.0j
    all_wires = list(idx_wires) + list(lbl_wires)
    qc.append(UnitaryGate(perm, label=gate_label), list(reversed(all_wires)))


def _append_telescoped_qpe_powers_qiskit(
    qc: QuantumCircuit,
    pe_wires: Sequence[int],
    sys_wires: Sequence[int],
    unitary_big: np.ndarray,
    *,
    label: str = "U_pip_shift",
) -> None:
    """Apply $\\prod_{b=0}^{m-1} \\mathrm{ctrl}_{\\text{pe}[b]}(U^{2^{m-1-b}})$ via exact Schur eigenbasis telescoping."""
    t_mat, z_mat = scipy.linalg.schur(np.asarray(unitary_big, dtype=complex), output="complex")
    eigs = np.diag(t_mat)
    eigs = eigs / np.maximum(1e-30, np.abs(eigs))
    n_s = len(eigs)
    rev_sys = list(reversed(sys_wires))
    qc.append(UnitaryGate(z_mat.conj().T, label=f"{label}_eig_dag"), rev_sys)
    m_bits = len(pe_wires)
    for b_idx in range(m_bits):
        power = 1 << (m_bits - 1 - b_idx)
        eig_p = eigs ** power
        diag_entries = [1.0 + 0.0j] * n_s + [complex(v) for v in eig_p]
        qc.append(DiagonalGate(diag_entries), rev_sys + [pe_wires[b_idx]])
    qc.append(UnitaryGate(z_mat, label=f"{label}_eig"), rev_sys)


def compute_dyadic_log_scale(log_val: float | None) -> float:
    """Return power-of-two upper scale $\\Lambda_{\\mathrm{scale}} = 2^k \\ge \\max(4.0, 1.45 (|\\ln \\alpha| + 1.0))$."""
    v = abs(float(log_val)) if (log_val is not None and math.isfinite(log_val)) else 1.0
    k = max(2, int(math.ceil(math.log2(max(4.0, 1.45 * (v + 1.0))))))
    return float(1 << k)


def resolve_auto_principal_ideal_method(
    params: PrincipalIdealParams,
    hp: PrincipalIdealHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    if is_sym or params.evaluation_angle is not None:
        return "semiclassical_pip_phase_interferometer"

    pt = str(resolved["problem_type"])
    fam = str(resolved["field_family"])
    if pt == "generator_phase_witness":
        return "semiclassical_pip_phase_interferometer"
    if pt == "arbitrary_degree_pip":
        return "biasse_song_s_unit_pip"
    if pt == "cyclotomic_short_pip":
        return "cyclotomic_short_generator_pip"
    if pt == "imaginary_quadratic_pip":
        return "imaginary_quadratic_class_hsp"
    if pt == "factoring_via_pip":
        return "pell_and_factoring_via_pip"
    if fam == "richaud_degert_pip" and resolved.get("rd_m") is not None:
        return "compiled_dyadic_generator_circuit"
    return "hallgren_bivariate_pip_hsp"


def compile_qiskit_principal_ideal(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Principal Ideal* (`principal_ideal`)."""
    params = PrincipalIdealParams.from_dict(config.parameters)
    hp = PrincipalIdealHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_principal_ideal_specification(
        params.instance,
        problem_type=params.problem_type,
        discriminant_d=params.discriminant_d,
        bit_length_n=params.bit_length_n,
        ideal_p=params.ideal_p,
        ideal_q=params.ideal_q,
        generator_u=params.generator_u,
        generator_v=params.generator_v,
        target_ideal_step=params.target_ideal_step,
        field_degree=params.field_degree,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        target_valuation_vector=params.target_valuation_vector,
        short_generator_coeffs=params.short_generator_coeffs,
        unit_exponents=params.unit_exponents,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_principal_ideal_method(params, hp, resolved)
    fam = str(resolved["field_family"])
    pt = str(resolved["problem_type"])

    can_circuit_exact = (
        (resolved.get("discriminant_d") is not None and abs(int(resolved["discriminant_d"])) <= 10**11)
        or ("s_unit_relation_matrix" in resolved)
        or ("short_generator_coeffs" in resolved)
    )

    if config.compilation.compilation_mode == "resource_only" or not can_circuit_exact:
        from tqg.resource_estimation import estimate_principal_ideal_resources

        rep = estimate_principal_ideal_resources(
            resolved,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        n_d = max(1, min(rep.logical_data_qubits, rep.total_logical_qubits))
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(n_d)),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(n_d, rep.total_logical_qubits))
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

    exact_info = evaluate_principal_ideal_exact(resolved)
    is_princ = bool(exact_info["is_principal"])
    log_alpha = float(exact_info["canonical_log_alpha"]) if (is_princ and exact_info.get("canonical_log_alpha") is not None) else 0.0
    reg_hint = exact_info.get("regulator_r") or exact_info.get("unit_regulator")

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
        "field_family": fam,
        "problem_type": pt,
        "field_degree": resolved["field_degree"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_principal_ideal_complexity_profile(
            resolved,
            regulator_hint=float(reg_hint) if reg_hint is not None else None,
            error_budget=hp.error_budget,
        ),
    }
    if resolved.get("discriminant_d") is not None:
        diagnostics["discriminant_d"] = int(resolved["discriminant_d"])

    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {}
    ancilla_contract = AncillaContract()
    rescaling_factor = 1.0

    # ------------------------------------------------------------------
    # Methods 1, 2, 6: Hallgren Bivariate PIP HSP [49], Schmidt Reduced-Form PIP [131], & Factoring-via-PIP
    # ------------------------------------------------------------------
    if method in ("hallgren_bivariate_pip_hsp", "schmidt_reduced_form_pip", "pell_and_factoring_via_pip"):
        d_val = int(resolved["discriminant_d"])
        if d_val < 2:
            raise ValueError(f"Method '{method}' requires a real-quadratic nonsquare integer d >= 2; got d={d_val}.")

        if method == "pell_and_factoring_via_pip":
            red_info = solve_pell_and_factoring_via_pip_exact(d_val)
            p_use, q_use = int(red_info["probe_ideal_p"]), int(red_info["probe_ideal_q"])
            extra_meta["unwrapped_giant_step_distance"] = float(red_info["unwrapped_giant_step_distance"])
            extra_meta["probe_ideal_p"] = p_use
            extra_meta["probe_ideal_q"] = q_use
        else:
            p_use = int(exact_info["ideal_p"])
            q_use = int(exact_info["ideal_q"])

        q1_b = max(4, min(5, int(hp.q1_qft_qubits)))
        q2_b = max(2, min(2, int(hp.q2_pip_qubits)))
        if method == "schmidt_reduced_form_pip":
            micro_b = 1
            c_merge = max(2, int(hp.schmidt_coarse_merge))
            max_lbl_q = 1
        else:
            micro_b = max(2, int(hp.micro_offset_bins))
            c_merge = 1
            max_lbl_q = 2

        ora = build_bivariate_pip_oracle_table(
            d_val,
            ideal_p=p_use,
            ideal_q=q_use,
            q1_bits=q1_b,
            q2_bits=q2_b,
            step_delta=hp.infrastructure_step_delta,
            micro_bins=micro_b,
            coarse_merge=c_merge,
        )
        if q1_b + q2_b + min(int(ora["label_qubits"]), max_lbl_q) > 9:
            q1_b = 4
            ora = build_bivariate_pip_oracle_table(
                d_val,
                ideal_p=p_use,
                ideal_q=q_use,
                q1_bits=q1_b,
                q2_bits=q2_b,
                step_delta=hp.infrastructure_step_delta,
                micro_bins=micro_b,
                coarse_merge=c_merge,
            )
        q_lbl = min(int(ora["label_qubits"]), max_lbl_q)
        bucket_mod = 1 << q_lbl
        hashed_labels = [int(v) % bucket_mod for v in ora["int_labels"]]

        tot_q = q1_b + q2_b + q_lbl
        qc = QuantumCircuit(tot_q)
        q1_wires = list(range(q1_b))
        q2_wires = list(range(q1_b, q1_b + q2_b))
        lbl_wires = list(range(q1_b + q2_b, tot_q))

        if hp.tapered_qpe_window:
            w_amps = tapered_qpe_window_amplitudes(q1_b, tapered=True)
            prep_qc = build_mottonen_prep_circuit(w_amps, name="Win_q1")
            qc.compose(prep_qc, qubits=list(reversed(q1_wires)), inplace=True)
        else:
            for w in q1_wires:
                qc.h(w)
        for w in q2_wires:
            qc.h(w)

        _append_xor_oracle_table_qiskit(
            qc,
            q1_wires + q2_wires,
            lbl_wires,
            hashed_labels,
            gate_label="U_schmidt_pip" if method == "schmidt_reduced_form_pip" else "U_hallgren_pip",
        )
        _append_pure_gate_iqft_qiskit(qc, q1_wires, sym_cache)
        _append_pure_gate_iqft_qiskit(qc, q2_wires, sym_cache)

        output_encoding = "pell_factoring_via_pip_qft" if method == "pell_and_factoring_via_pip" else "bivariate_pip_qft"
        rescaling_factor = 1.0
        data_qs: tuple[int, ...] = tuple(q1_wires + q2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(lbl_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "pip_q1_bits": q1_b,
                "pip_q2_bits": q2_b,
                "label_qubits": q_lbl,
                "step_delta": float(ora["step_delta"]),
                "oracle_ideal_p": p_use,
                "oracle_ideal_q": q_use,
            }
        )

    # ------------------------------------------------------------------
    # Method 3: Kitaev Clean-Ancilla Shift-Eigenstate PIP QPE
    # ------------------------------------------------------------------
    elif method == "kitaev_shift_eigenstate_pip_qpe":
        m_pe = max(4, min(7, int(hp.qpe_bits)))
        n_sys = 2
        dim_s = 1 << n_sys
        tot_q = 1 + m_pe + n_sys
        qc = QuantumCircuit(tot_q)
        flag_w = 0
        pe_wires = list(range(1, 1 + m_pe))
        sys_wires = list(range(1 + m_pe, tot_q))

        lam_scale = compute_dyadic_log_scale(log_alpha)
        theta_frac = (log_alpha / lam_scale) if is_princ else 0.0

        if not is_princ:
            qc.x(flag_w)

        # Prepare uniform cycle eigenstate |chi_0> = H^{x n_sys}|0> on sys_wires
        for w in sys_wires:
            qc.h(w)
        if hp.tapered_qpe_window:
            w_pe = tapered_qpe_window_amplitudes(m_pe, tapered=True)
            prep_pe = build_mottonen_prep_circuit(w_pe, name="Win_pe")
            qc.compose(prep_pe, qubits=list(reversed(pe_wires)), inplace=True)
        else:
            for w in pe_wires:
                qc.h(w)

        # Cyclic translation U_shift |s> = exp(2pi i theta_frac) |(s + 1) mod dim_s>
        # Exact eigenvalue on |chi_0> is exp(2pi i theta_frac) -> |chi_0> uncomputes cleanly to |0>^{x n_sys}!
        u_shift = np.zeros((dim_s, dim_s), dtype=complex)
        ph = np.exp(2j * math.pi * theta_frac)
        for s_idx in range(dim_s):
            u_shift[(s_idx + 1) % dim_s, s_idx] = ph
        _append_telescoped_qpe_powers_qiskit(qc, pe_wires, sys_wires, u_shift, label="U_pip_shift")
        _append_pure_gate_iqft_qiskit(qc, pe_wires, sym_cache)

        # Uncompute |chi_0> -> |0>^{x n_sys}
        for w in sys_wires:
            qc.h(w)

        output_encoding = "kitaev_pip_shift_qpe"
        rescaling_factor = lam_scale
        data_qs = tuple([flag_w] + pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = (
            AncillaContract(ancilla_qubits=tuple(sys_wires))
            if params.register_mode != "full_register"
            else AncillaContract()
        )
        extra_meta.update({"qpe_bits": m_pe, "log_scale_upper": lam_scale})

    # ------------------------------------------------------------------
    # Method 4: Biasse & Song [329] Arbitrary-Degree S-Unit Lattice HSP
    # ------------------------------------------------------------------
    elif method == "biasse_song_s_unit_pip":
        q1_b = 3
        q2_b = 3
        q1_dim = 1 << q1_b
        q2_dim = 1 << q2_b
        ord_cl = int(exact_info.get("class_group_ideal_order", 1 if is_princ else 2))
        lam_scale = compute_dyadic_log_scale(log_alpha)
        s_step = int(round((log_alpha / lam_scale) * float(q1_dim))) % q1_dim if is_princ else 0

        vocab_s: dict[tuple[int, int], int] = {}
        labels_s: list[int] = []
        for x1 in range(q1_dim):
            for x2 in range(q2_dim):
                coset_r = x2 % max(1, ord_cl)
                arch_bin = ((x1 + s_step * (x2 // max(1, ord_cl))) % 2) if ord_cl == 1 else 0
                key_s = (coset_r, arch_bin)
                if key_s not in vocab_s:
                    vocab_s[key_s] = len(vocab_s)
                labels_s.append(vocab_s[key_s])

        q_lbl = min(2, max(1, int(math.ceil(math.log2(max(2, len(vocab_s)))))))
        tot_q = q1_b + q2_b + q_lbl
        qc = QuantumCircuit(tot_q)
        q1_wires = list(range(q1_b))
        q2_wires = list(range(q1_b, q1_b + q2_b))
        lbl_wires = list(range(q1_b + q2_b, tot_q))

        for w in q1_wires + q2_wires:
            qc.h(w)
        _append_xor_oracle_table_qiskit(qc, q1_wires + q2_wires, lbl_wires, labels_s, gate_label="U_s_unit_hsp")
        _append_pure_gate_iqft_qiskit(qc, q1_wires, sym_cache)
        _append_pure_gate_iqft_qiskit(qc, q2_wires, sym_cache)

        output_encoding = "biasse_song_s_unit_qft"
        rescaling_factor = lam_scale
        data_qs = tuple(q1_wires + q2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(lbl_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "s_unit_q1_bits": q1_b,
                "s_unit_q2_bits": q2_b,
                "log_scale_upper": lam_scale,
                "encoded_shift_bin": s_step,
            }
        )

    # ------------------------------------------------------------------
    # Method 5: Cyclotomic Short Generator PIP [CDPR16 + Biasse & Song #329]
    # ------------------------------------------------------------------
    elif method == "cyclotomic_short_generator_pip":
        m_cond = int(resolved.get("cyclotomic_conductor_m", 8))
        phi_m = int(resolved.get("field_degree", 4))
        b_mat, _ = build_cyclotomic_unit_basis(m_cond, phi_m)
        rank = b_mat.shape[1]
        g_coeffs = [int(x) for x in resolved.get("short_generator_coeffs", [2] + [1] + [0] * (phi_m - 2))]
        u_exps = [int(x) for x in resolved.get("unit_exponents", [3] + [0] * max(0, rank - 1))]
        u_vec = np.asarray((u_exps + [0] * rank)[:rank], dtype=float)

        from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import _cyclotomic_log_embedding

        log_g = _cyclotomic_log_embedding(m_cond, g_coeffs)
        log_obf = log_g + b_mat @ u_vec
        n_emb = len(log_obf)
        # Allocate 3 dyadic phase qubits per Archimedean complex place (up to 3 places = 9 qubits, zero Toffolis!)
        q_per_place = 3 if n_emb >= 3 else 4
        tot_q = n_emb * q_per_place
        qc = QuantumCircuit(tot_q)

        max_abs = max(2.0, float(np.max(np.abs(log_obf))) + 1.5)
        box_half = float(1 << max(2, int(math.ceil(math.log2(max_abs)))))
        # Map [-box_half, +box_half) -> [0, 1) via (x + box_half) / (2 * box_half)
        for j_pl in range(n_emb):
            pl_wires = list(range(j_pl * q_per_place, (j_pl + 1) * q_per_place))
            frac_j = (float(log_obf[j_pl]) + box_half) / (2.0 * box_half)
            for b_i, w_b in enumerate(pl_wires):
                qc.h(w_b)
                pwr = 1 << (q_per_place - 1 - b_i)
                qc.rz(2.0 * math.pi * float(pwr) * frac_j, w_b)
            _append_pure_gate_iqft_qiskit(qc, pl_wires, sym_cache)

        output_encoding = "cyclotomic_short_pip_qft"
        rescaling_factor = 2.0 * box_half
        data_qs = tuple(range(tot_q))
        ancilla_contract = AncillaContract()
        extra_meta.update(
            {
                "num_archimedean_places": n_emb,
                "qubits_per_place": q_per_place,
                "cyclotomic_box_half": box_half,
                "exact_obfuscated_log_embedding": [float(x) for x in log_obf],
            }
        )

    # ------------------------------------------------------------------
    # Method 7: Imaginary Quadratic Class-Group HSP (d < 0)
    # ------------------------------------------------------------------
    elif method == "imaginary_quadratic_class_hsp":
        ord_cl = int(exact_info.get("class_group_ideal_order", 1 if is_princ else 2))
        q1_b, q2_b = 3, 3
        q1_dim, q2_dim = 1 << q1_b, 1 << q2_b
        labels_iq = [(x2 % max(1, ord_cl)) for _x1 in range(q1_dim) for x2 in range(q2_dim)]
        q_lbl = max(1, int(math.ceil(math.log2(max(2, ord_cl)))))
        tot_q = q1_b + q2_b + q_lbl
        qc = QuantumCircuit(tot_q)
        q1_wires = list(range(q1_b))
        q2_wires = list(range(q1_b, q1_b + q2_b))
        lbl_wires = list(range(q1_b + q2_b, tot_q))

        for w in q1_wires + q2_wires:
            qc.h(w)
        _append_xor_oracle_table_qiskit(qc, q1_wires + q2_wires, lbl_wires, labels_iq, gate_label="U_imag_class_hsp")
        _append_pure_gate_iqft_qiskit(qc, q1_wires, sym_cache)
        _append_pure_gate_iqft_qiskit(qc, q2_wires, sym_cache)

        output_encoding = "imaginary_quadratic_class_qft"
        rescaling_factor = 1.0
        data_qs = tuple(q1_wires + q2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(lbl_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update({"iq_q1_bits": q1_b, "iq_q2_bits": q2_b})

    # ------------------------------------------------------------------
    # Method 8: Zero-Toffoli Principality-Flagged Dyadic Log-Generator Circuit
    # ------------------------------------------------------------------
    elif method == "compiled_dyadic_generator_circuit":
        q_dy = max(4, min(7, int(hp.dyadic_phase_qubits)))
        tot_q = 1 + q_dy
        qc = QuantumCircuit(tot_q)
        flag_w = 0
        dy_wires = list(range(1, tot_q))
        lam_scale = compute_dyadic_log_scale(log_alpha)
        theta_frac = (log_alpha / lam_scale) if is_princ else 0.0

        if not is_princ:
            qc.x(flag_w)
        for b_idx, w_b in enumerate(dy_wires):
            qc.h(w_b)
            power = 1 << (q_dy - 1 - b_idx)
            qc.rz(2.0 * math.pi * float(power) * theta_frac, w_b)
        _append_pure_gate_iqft_qiskit(qc, dy_wires, sym_cache)

        output_encoding = "compiled_dyadic_pip_phase"
        rescaling_factor = lam_scale
        data_qs = tuple(range(tot_q))
        ancilla_contract = AncillaContract()
        extra_meta.update({"dyadic_phase_qubits": q_dy, "log_scale_upper": lam_scale})

    # ------------------------------------------------------------------
    # Method 9: One-Clean-Qubit (DQC1) Ideal-Norm / Generator Trace Witness
    # ------------------------------------------------------------------
    elif method == "dqc1_ideal_norm_trace_witness":
        m_mix = max(1, min(4, int(hp.dqc1_mixed_qubits)))
        tot_q = 1 + 2 * m_mix
        qc = QuantumCircuit(tot_q)
        probe_w = 0
        sys_wires = list(range(1, 1 + m_mix))
        env_wires = list(range(1 + m_mix, tot_q))

        for ws, we in zip(sys_wires, env_wires):
            qc.h(ws)
            qc.cx(ws, we)

        lam_scale = compute_dyadic_log_scale(log_alpha)
        # Encode principal vs non-principal via sign of trace:
        # principal -> cos(phi_0) in [0.1, 1.0], non-principal -> cos(pi) = -1.0 < 0!
        if is_princ:
            ratio_clamped = 0.1 + 0.85 * min(1.0, max(0.0, log_alpha / lam_scale))
            phi_tr = math.acos(ratio_clamped)
        else:
            phi_tr = math.pi

        qc.h(probe_w)
        # Controlled exp(-i phi_tr Z_sys[0])? Wait: Tr(Z) = 0 on maximally mixed state!
        # Use identity-component controlled global/scalar rotation on probe_w + spectral damping on sys_wires[0]:
        # Specifically: apply controlled U_dqc1 = diag(e^{i phi_tr}, e^{i phi_tr}, ..., e^{i phi_tr}) on sys_wires[0]
        # via zero-Toffoli CPhase + X-conjugated CPhase so Tr(U_dqc1)/2 = e^{i phi_tr}!
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_wires[0], phi_tr, sym_cache)
        qc.x(sys_wires[0])
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_wires[0], phi_tr, sym_cache)
        qc.x(sys_wires[0])
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "dqc1_pip_trace"
        rescaling_factor = lam_scale
        data_qs = (0,) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode != "full_register" else ()
        )
        extra_meta.update({"dqc1_log_scale": lam_scale, "dqc1_mixed_qubits": m_mix})

    # ------------------------------------------------------------------
    # Method 10: Semiclassical 2-Qubit Archimedean Log-Generator Phase Interferometer
    # ------------------------------------------------------------------
    elif method == "semiclassical_pip_phase_interferometer":
        tot_q = 2
        qc = QuantumCircuit(tot_q)
        probe_w, sys_w = 0, 1
        th_expr = (
            sym_theta
            if is_symbolic
            else (
                float(params.evaluation_angle)
                if params.evaluation_angle is not None
                else float(resolved.get("trial_wavevector", 1.0))
            )
        )
        enc_log = log_alpha if is_princ else 0.0

        qc.x(sys_w)
        qc.h(probe_w)
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, enc_log * th_expr, sym_cache)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "hadamard_overlap"
        rescaling_factor = 1.0
        data_qs = (0,) if params.register_mode != "full_register" else (0, 1)
        ancilla_contract = AncillaContract(
            discard_qubits=(1,) if params.register_mode != "full_register" else ()
        )
        extra_meta["log_alpha_encoded"] = enc_log
        extra_meta["principal_flag_encoded"] = bool(is_princ)

    else:
        raise ValueError(f"Unhandled Principal Ideal synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_principal_ideal_reference(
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
        return sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
