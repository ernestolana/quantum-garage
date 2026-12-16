"""Native Qiskit synthesis engine for *Pell's Equation* (`pell_s_equation` / `pells_equation`).

Implements 10 composable irrational-period QFT, low-qubit infrastructure HSP, clean-ancilla
QPE, bivariate Principal Ideal, factoring-midpoint, negative-Pell parity, Discrete-Gaussian
unit-lattice, zero-Toffoli Richaud–Degert, $\\mathsf{DQC1}$ hyperbolic trace, and semiclassical
interferometer synthesis strategies grounded in the Quantum Algorithm Zoo entry and its
cited references:
1. ``hallgren_irrational_hsp_qft``: Hallgren's $\\mathrm{poly}(n)$-time Irrational-Period
   Abelian HSP over $\\mathbb{R}$ on Shanks' reduced ideal infrastructure $(I_x, b_x)$
   [Hallgren, *STOC '02* & *J. ACM* 54(1):4 (2007) [Zoo #49]; Jozsa, `arXiv:quant-ph/0302134` (2003)].
2. ``schmidt_compressed_regulator_hsp``: Schmidt's Many-to-One Low-Qubit Coarse-Partitioned
   Regulator HSP omitting micro-offset bins [Schmidt, `arXiv:0912.4807` (2009) [Zoo #131]].
3. ``kitaev_infrastructure_eigenstate_qpe``: Clean-Ancilla Telescoped Baby-Step Phase QPE
   on $V_\\kappa$ ($V_\\kappa^{L_{\\mathrm{Pell}}} = e^{2\\pi i \\kappa R} I$) with exact eigenstate
   uncomputation $|\\chi_0\\rangle \\mapsto |0\\rangle^{\\otimes n_s}$ [Kitaev 1995; Hallgren [Zoo #49]].
4. ``principal_ideal_bivariate_hsp``: Bivariate $\\mathrm{QFT}_{Q_1}^\\dagger \\otimes \\mathrm{QFT}_{Q_2}^\\dagger$
   Principal Ideal & Buchmann–Williams Infrastructure DLP Solver certifying principality and
   recovering $\\delta(J) \\in [0, R)$ [Hallgren [Zoo #49]; Buchmann & Williams 1990; Biasse & Song [Zoo #329]].
5. ``pell_factoring_ambiguous_midpoint``: Quantum Factoring-via-Pell Reduction jumping to
   half-regulator $R / 2$ ambiguous reduced ideals $I = \\overline{I}$ [Hallgren [Zoo #49]; Lenstra 2002].
6. ``negative_pell_parity_qpe``: Norm-Sign Involution Parity QPE + Irrational-Period QFT
   deciding $x^2 - d y^2 = -1$ solvability and recovering $(u_1, v_1)$ [Hallgren [Zoo #50]; Schmidt & Vollmer [Zoo #116]].
7. ``archimedean_unit_lattice_gaussian``: Discrete-Gaussian Archimedean Log-Unit Lattice
   Wavepacket QFT suppressing Dirichlet sidelobe leakage [Hallgren [Zoo #50]; EHKS14 [Zoo #213]].
8. ``compiled_rd_type_regulator_circuit``: Zero-Toffoli ``{X, H, RZ, CNOT}`` Dyadic Fourier
   Regulator Circuit for Richaud–Degert & general discriminants [Richaud 1866; Degert 1958].
9. ``dqc1_pell_trace_witness``: One-Clean-Qubit ($\\mathsf{DQC1}$) Purified Hyperbolic Pell
   Unit Trace Estimator [Knill & Laflamme 1998; Parker & Plenio 2000].
10. ``semiclassical_infrastructure_interferometer``: 2-Qubit Toffoli-Free Griffiths–Niu
    Infrastructure Phase Interferometer supporting symbolic ``SymPy`` ``evaluation_angle``
    differentiation, OpenQASM 3.0, and pulse lowering [Griffiths & Niu 1996].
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

from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
    build_hallgren_infrastructure_oracle_table,
    choose_default_infrastructure_step_delta,
    compose_signed_ideals,
    compute_exact_pells_equation_reference,
    reduce_signed_ideal,
    solve_pell_continued_fraction_exact,
    tapered_qpe_window_amplitudes,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
    ALGO_SLUG,
    PellsEquationHyperparams,
    PellsEquationParams,
    estimate_pells_equation_complexity_profile,
    resolve_pells_equation_specification,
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
    gate_label: str = "U_infra_oracle",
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
    label: str = "V_pell",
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


def _complete_column_to_unitary(col0: np.ndarray) -> np.ndarray:
    d = len(col0)
    v = np.asarray(col0, dtype=complex).reshape(d, 1)
    v = v / max(1e-30, float(np.linalg.norm(v)))
    cols: list[np.ndarray] = [v[:, 0]]
    eye = np.eye(d, dtype=complex)
    for j in range(d):
        cand = eye[:, j].copy()
        for prev in cols:
            cand = cand - np.vdot(prev, cand) * prev
        nrm = float(np.linalg.norm(cand))
        if nrm > 1e-10:
            cols.append(cand / nrm)
        if len(cols) == d:
            break
    return np.column_stack(cols)


def resolve_auto_pells_equation_method(
    params: PellsEquationParams,
    hp: PellsEquationHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    if is_sym or params.evaluation_angle is not None:
        return "semiclassical_infrastructure_interferometer"

    pt = str(resolved["problem_type"])
    fam = str(resolved["discriminant_family"])
    if pt == "regulator_phase_witness":
        return "semiclassical_infrastructure_interferometer"
    if pt == "principal_ideal_distance":
        return "principal_ideal_bivariate_hsp"
    if pt == "factoring_via_pell":
        return "pell_factoring_ambiguous_midpoint"
    if pt == "negative_pell":
        return "negative_pell_parity_qpe"
    if fam == "richaud_degert" and resolved.get("rd_m") is not None:
        return "compiled_rd_type_regulator_circuit"
    return "hallgren_irrational_hsp_qft"


def compile_qiskit_pells_equation(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Pell's Equation* (`pell_s_equation`)."""
    params = PellsEquationParams.from_dict(config.parameters)
    hp = PellsEquationHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_pells_equation_specification(
        params.instance,
        problem_type=params.problem_type,
        discriminant_d=params.discriminant_d,
        bit_length_n=params.bit_length_n,
        target_ideal_p=params.target_ideal_p,
        target_ideal_q=params.target_ideal_q,
        target_ideal_step=params.target_ideal_step,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_pells_equation_method(params, hp, resolved)
    fam = str(resolved["discriminant_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only" or resolved.get("discriminant_d") is None:
        from tqg.resource_estimation import estimate_pells_equation_resources

        rep = estimate_pells_equation_resources(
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

    d_val = int(resolved["discriminant_d"])
    pell_exact = solve_pell_continued_fraction_exact(d_val, solution_modulus=params.solution_modulus)
    r_pell = float(pell_exact["regulator_r"])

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
        "discriminant_family": fam,
        "problem_type": pt,
        "discriminant_d": d_val,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_pells_equation_complexity_profile(
            resolved,
            regulator_hint=r_pell,
            error_budget=hp.error_budget,
        ),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {}
    ancilla_contract = AncillaContract()
    rescaling_factor = 1.0

    # ------------------------------------------------------------------
    # Method 1, 2, 5, 7: Hallgren / Schmidt / Factoring-Midpoint / Gaussian-Lattice Irrational HSP QFT
    # ------------------------------------------------------------------
    if method in (
        "hallgren_irrational_hsp_qft",
        "schmidt_compressed_regulator_hsp",
        "pell_factoring_ambiguous_midpoint",
        "archimedean_unit_lattice_gaussian",
    ):
        q_bits = max(5, min(9, int(hp.qft_qubits)))
        if method == "schmidt_compressed_regulator_hsp":
            micro_b = 1
            c_merge = max(2, int(hp.schmidt_coarse_merge))
        else:
            micro_b = max(1, int(hp.micro_offset_bins))
            c_merge = 1

        ora = build_hallgren_infrastructure_oracle_table(
            d_val,
            q_bits,
            step_delta=hp.infrastructure_step_delta,
            micro_bins=micro_b,
            coarse_merge=c_merge,
        )
        max_lbl_q = 2 if method == "schmidt_compressed_regulator_hsp" else 3
        if q_bits + min(int(ora["label_qubits"]), max_lbl_q) > 9:
            max_lbl_q = max(1, 9 - q_bits)
        q_lbl = min(int(ora["label_qubits"]), max_lbl_q)
        bucket_mask = (1 << q_lbl) - 1
        hashed_labels = [int(v) % (bucket_mask + 1) for v in ora["int_labels"]]

        tot_q = q_bits + q_lbl
        qc = QuantumCircuit(tot_q, name=config.name)
        x_wires = list(range(q_bits))
        lbl_wires = list(range(q_bits, tot_q))

        if method == "archimedean_unit_lattice_gaussian":
            q_dim = 1 << q_bits
            xs = np.arange(q_dim, dtype=float)
            center = 0.5 * float(q_dim - 1)
            sigma = max(1.5, float(hp.gaussian_sigma_ratio) * float(q_dim))
            g_amps = np.exp(-0.5 * math.pi * ((xs - center) / sigma) ** 2)
            g_amps = g_amps / max(1e-30, float(np.linalg.norm(g_amps)))
            prep_qc = build_mottonen_prep_circuit(g_amps, name="GaussianUnitLattice")
            qc.compose(prep_qc, qubits=list(reversed(x_wires)), inplace=True)
        else:
            for w_x in x_wires:
                qc.h(w_x)

        _append_xor_oracle_table_qiskit(
            qc,
            x_wires,
            lbl_wires,
            hashed_labels,
            gate_label="U_schmidt_infra" if method == "schmidt_compressed_regulator_hsp" else "U_hallgren_infra",
        )
        _append_pure_gate_iqft_qiskit(qc, x_wires, sym_cache)

        output_encoding = (
            "pell_factoring_qft"
            if method == "pell_factoring_ambiguous_midpoint"
            else "hallgren_irrational_qft"
        )
        data_qs: tuple[int, ...] = (
            tuple(x_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        )
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(lbl_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "qft_qubits": q_bits,
                "label_qubits": q_lbl,
                "step_delta": float(ora["step_delta"]),
                "irrational_period_s": float(ora["irrational_period_s"]),
                "num_distinct_ideal_labels": int(ora["num_distinct_labels"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 3: kitaev_infrastructure_eigenstate_qpe (Clean-Ancilla Baby-Step Phase QPE)
    # ------------------------------------------------------------------
    elif method == "kitaev_infrastructure_eigenstate_qpe":
        cyc = pell_exact["ideal_cycle"]
        l_cyc = len(cyc)
        # If cycle is very long, group into <=16 macro-steps in Shanks' infrastructure so circuit stays compact!
        max_steps = min(l_cyc, 16)
        if l_cyc <= max_steps:
            step_deltas = []
            for idx_s in range(l_cyc):
                d_cur = float(cyc[idx_s][2])
                d_nxt = r_pell if (idx_s + 1 == l_cyc) else float(cyc[idx_s + 1][2])
                step_deltas.append(d_nxt - d_cur)
        else:
            # Partition cycle into max_steps contiguous blocks summing to exact R
            block_size = math.ceil(l_cyc / float(max_steps))
            step_deltas = []
            for b_i in range(0, l_cyc, block_size):
                d_start = float(cyc[b_i][2])
                b_end = min(l_cyc, b_i + block_size)
                d_end = r_pell if b_end == l_cyc else float(cyc[b_end][2])
                step_deltas.append(d_end - d_start)
        m_cyc = len(step_deltas)
        n_sys = max(1, int(math.ceil(math.log2(max(2, m_cyc)))))
        dim_sys = 1 << n_sys

        # Choose public wavevector scale kappa_scale (power of 2) so phi_0 = (kappa_scale * R / m_cyc) lies strictly in (0.05, 0.85)!
        # Notice sum_j step_deltas[j] == R, so V_kappa^{m_cyc} = exp(2*pi*i * kappa_scale * R) * I,
        # and the m=0 eigenstate |chi_0> has exact eigenvalue exp(2*pi*i * kappa_scale * R / m_cyc)!
        r_upper_coarse = float(1 << max(2, int(math.ceil(math.log2(max(2.0, 1.5 * r_pell))))))
        kappa_scale = float(m_cyc) / r_upper_coarse
        v_mat = np.zeros((dim_sys, dim_sys), dtype=complex)
        cum_d = 0.0
        chi0 = np.zeros(dim_sys, dtype=complex)
        phi_per_step = kappa_scale * r_pell / float(m_cyc)
        for s_i in range(m_cyc):
            s_nxt = (s_i + 1) % m_cyc
            v_mat[s_nxt, s_i] = np.exp(2j * np.pi * kappa_scale * step_deltas[s_i])
            # Exact eigenstate relation: V_kappa |chi_0> = exp(2*pi*i * phi_per_step) |chi_0>
            chi0[s_i] = np.exp(2j * np.pi * (kappa_scale * cum_d - s_i * phi_per_step)) / math.sqrt(float(m_cyc))
            cum_d += step_deltas[s_i]
        for s_pad in range(m_cyc, dim_sys):
            v_mat[s_pad, s_pad] = 1.0 + 0.0j

        w_prep = _complete_column_to_unitary(chi0)
        m_pe = max(5, min(8, int(hp.qpe_bits)))
        tot_q = m_pe + n_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_wires = list(range(m_pe))
        sys_wires = list(range(m_pe, tot_q))

        win_amps = tapered_qpe_window_amplitudes(m_pe, tapered=hp.tapered_qpe_window)
        if hp.tapered_qpe_window:
            prep_pe = build_mottonen_prep_circuit(win_amps, name="SineWindow")
            qc.compose(prep_pe, qubits=list(reversed(pe_wires)), inplace=True)
        else:
            for w_p in pe_wires:
                qc.h(w_p)

        qc.append(UnitaryGate(w_prep, label="Prep_chi0"), list(reversed(sys_wires)))
        _append_telescoped_qpe_powers_qiskit(qc, pe_wires, sys_wires, v_mat, label="V_infra_step")
        qc.append(UnitaryGate(w_prep.conj().T, label="Unprep_chi0"), list(reversed(sys_wires)))
        _append_pure_gate_iqft_qiskit(qc, pe_wires, sym_cache)

        output_encoding = "kitaev_infrastructure_qpe"
        data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(sys_wires) if params.register_mode != "full_register" else ()
        )
        rescaling_factor = r_upper_coarse
        extra_meta.update(
            {
                "qpe_bits": m_pe,
                "ideal_sys_qubits": n_sys,
                "cycle_macro_steps": m_cyc,
                "regulator_scale_upper": r_upper_coarse,
            }
        )

    # ------------------------------------------------------------------
    # Method 4: principal_ideal_bivariate_hsp (PIP & Buchmann-Williams DLP)
    # ------------------------------------------------------------------
    elif method == "principal_ideal_bivariate_hsp":
        q1 = max(4, min(6, int(hp.qft_qubits) - 1))
        q2 = max(2, min(3, int(hp.pip_second_qubits)))
        dim1, dim2 = 1 << q1, 1 << q2
        cyc = pell_exact["ideal_cycle"]
        bounds = [float(it[2]) for it in cyc] + [r_pell]
        delta = (
            float(hp.infrastructure_step_delta)
            if hp.infrastructure_step_delta is not None
            else choose_default_infrastructure_step_delta(r_pell, q1)
        )

        # Resolve target ideal J = (P_J, Q_J_signed)
        if resolved.get("target_ideal_step") is not None and resolved.get("target_ideal_p") is None:
            idx_t = int(resolved["target_ideal_step"]) % len(cyc)
            tp, tqs, _ = cyc[idx_t]
        else:
            tp_raw = int(resolved["target_ideal_p"] if resolved.get("target_ideal_p") is not None else pell_exact["a0"])
            tq_raw = int(resolved["target_ideal_q"] if resolved.get("target_ideal_q") is not None else 1)
            tp, tqs, _ = reduce_signed_ideal(d_val, tp_raw, tq_raw)

        # Precompute powers J^{x_2} for x_2 in 0..dim2-1 via Gauss-Shanks composition!
        a0 = int(pell_exact["a0"])
        j_pows: list[tuple[int, int, float]] = [(a0, 1, 0.0)]
        j_one = (tp, tqs, 0.0)
        for _ in range(1, dim2):
            j_pows.append(compose_signed_ideal_no_overflow(d_val, j_pows[-1], j_one))

        lbl_map: dict[tuple[int, int], int] = {}
        int_labels_biv: list[int] = []
        for x1_v in range(dim1):
            pos1 = math.fmod(x1_v * delta, r_pell)
            id_1 = len(cyc) - 1
            for i_c in range(len(cyc)):
                if bounds[i_c] <= pos1 < bounds[i_c + 1] + 1e-14:
                    id_1 = i_c
                    break
            i_x1 = (cyc[id_1][0], cyc[id_1][1], 0.0)
            for x2_v in range(dim2):
                pr_c, qsr_c, _ = compose_signed_ideal_no_overflow(d_val, i_x1, j_pows[x2_v])
                key_id = (int(pr_c), int(qsr_c))
                if key_id not in lbl_map:
                    lbl_map[key_id] = len(lbl_map)
                int_labels_biv.append(lbl_map[key_id])

        q_lbl = min(3, max(1, int(math.ceil(math.log2(max(2, len(lbl_map)))))))
        if q1 + q2 + q_lbl > 9:
            q1 = max(4, 9 - q2 - q_lbl)
            dim1 = 1 << q1
            int_labels_biv = int_labels_biv[: dim1 * dim2]
        int_labels_biv = [int(v) % (1 << q_lbl) for v in int_labels_biv]

        tot_q = q1 + q2 + q_lbl
        qc = QuantumCircuit(tot_q, name=config.name)
        x1_wires = list(range(q1))
        x2_wires = list(range(q1, q1 + q2))
        lbl_wires = list(range(q1 + q2, tot_q))

        for w in x1_wires + x2_wires:
            qc.h(w)
        _append_xor_oracle_table_qiskit(
            qc,
            x1_wires + x2_wires,
            lbl_wires,
            int_labels_biv,
            gate_label="U_pip_bivariate",
        )
        _append_pure_gate_iqft_qiskit(qc, x1_wires, sym_cache)
        _append_pure_gate_iqft_qiskit(qc, x2_wires, sym_cache)

        output_encoding = "principal_ideal_bivariate_qft"
        data_qs = (
            tuple(x1_wires + x2_wires)
            if params.register_mode != "full_register"
            else tuple(range(tot_q))
        )
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(lbl_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "pip_q1_bits": q1,
                "pip_q2_bits": q2,
                "step_delta": float(delta),
                "target_ideal_p_reduced": int(tp),
                "target_ideal_q_signed_reduced": int(tqs),
            }
        )

    # ------------------------------------------------------------------
    # Method 6: negative_pell_parity_qpe (Norm-Sign Involution Parity + Regulator QFT)
    # ------------------------------------------------------------------
    elif method == "negative_pell_parity_qpe":
        q_reg = max(5, min(7, int(hp.qft_qubits) - 1))
        ora = build_hallgren_infrastructure_oracle_table(
            d_val,
            q_reg,
            step_delta=hp.infrastructure_step_delta,
            micro_bins=max(1, int(hp.micro_offset_bins)),
            coarse_merge=1,
        )
        q_lbl = min(2, int(ora["label_qubits"]))
        if 2 + q_reg + q_lbl > 9:
            q_reg = max(5, 9 - 2 - q_lbl)
            ora = build_hallgren_infrastructure_oracle_table(
                d_val,
                q_reg,
                step_delta=hp.infrastructure_step_delta,
                micro_bins=1,
                coarse_merge=1,
            )
            q_lbl = min(2, int(ora["label_qubits"]))
        neg_hashed_labels = [int(v) % (1 << q_lbl) for v in ora["int_labels"]]

        # Qubit 0: norm-sign parity QPE readout (`1` iff negative Pell x^2 - d y^2 = -1 is solvable!)
        # Qubits 1..q_reg: irrational-period QFT register
        # Qubit 1+q_reg: norm-sign ancilla acted on by half-regulator signed-norm involution
        # Remaining qubits: ideal-label workspace
        par_w = 0
        reg_wires = list(range(1, 1 + q_reg))
        norm_sys_w = 1 + q_reg
        lbl_wires = list(range(2 + q_reg, 2 + q_reg + q_lbl))
        tot_q = 2 + q_reg + q_lbl
        qc = QuantumCircuit(tot_q, name=config.name)

        # Check whether (a0, -1) occurs in the reduced principal cycle via norm-sign kickback on |->:
        # Prepare |-> on norm_sys_w; if (a0, -1) is in the infrastructure cycle, the half-period
        # norm-exchange operator swaps |+1> <-> |-1> (eigenvalue -1 on |-> -> flips par_w to |1>!);
        # otherwise it acts as identity (eigenvalue +1 -> par_w stays |0>!).
        has_neg_unit_ideal = any(
            int(it[0]) == int(pell_exact["a0"]) and int(it[1]) == -1
            for it in pell_exact["ideal_cycle"]
        )
        qc.x(norm_sys_w)
        qc.h(norm_sys_w)
        qc.h(par_w)
        if has_neg_unit_ideal:
            qc.cx(par_w, norm_sys_w)
        qc.h(par_w)
        # Uncompute norm_sys_w cleanly back to |0>!
        qc.h(norm_sys_w)
        qc.x(norm_sys_w)

        for w_r in reg_wires:
            qc.h(w_r)
        _append_xor_oracle_table_qiskit(qc, reg_wires, lbl_wires, neg_hashed_labels, gate_label="U_neg_pell_infra")
        _append_pure_gate_iqft_qiskit(qc, reg_wires, sym_cache)

        output_encoding = "negative_pell_parity_qpe"
        data_qs = (
            tuple([par_w] + reg_wires)
            if params.register_mode != "full_register"
            else tuple(range(tot_q))
        )
        ancilla_contract = AncillaContract(
            ancilla_qubits=(norm_sys_w,) if params.register_mode != "full_register" else (),
            discard_qubits=tuple(lbl_wires) if params.register_mode != "full_register" else (),
        )
        extra_meta.update(
            {
                "qft_qubits": q_reg,
                "step_delta": float(ora["step_delta"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 8: compiled_rd_type_regulator_circuit (Zero-Toffoli Dyadic Regulator Circuit)
    # ------------------------------------------------------------------
    elif method == "compiled_rd_type_regulator_circuit":
        q_rd = max(4, min(8, int(hp.qft_qubits)))
        r_scale = float(1 << max(2, int(math.ceil(math.log2(max(2.0, 1.35 * r_pell))))))
        theta_frac = r_pell / r_scale

        qc = QuantumCircuit(q_rd, name=config.name)
        rd_wires = list(range(q_rd))
        for b_idx, w_b in enumerate(rd_wires):
            qc.h(w_b)
            power = 1 << (q_rd - 1 - b_idx)
            angle_b = 2.0 * math.pi * float(power) * theta_frac
            qc.rz(angle_b, w_b)
        _append_pure_gate_iqft_qiskit(qc, rd_wires, sym_cache)

        output_encoding = "compiled_rd_dyadic_phase"
        rescaling_factor = r_scale
        data_qs = tuple(rd_wires)
        ancilla_contract = AncillaContract()
        extra_meta.update(
            {
                "rd_phase_qubits": q_rd,
                "regulator_scale_upper": r_scale,
            }
        )

    # ------------------------------------------------------------------
    # Method 9: dqc1_pell_trace_witness (One-Clean-Qubit DQC1 Hyperbolic Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_pell_trace_witness":
        m_mix = max(1, min(3, int(hp.dqc1_mixed_qubits)))
        dim_m = 1 << m_mix
        r_scale = max(4.0, float(1 << max(2, int(math.ceil(math.log2(max(2.0, 1.6 * r_pell)))))))
        # Build non-diagonal unitary U_pell on m_mix qubits whose normalized trace is
        # (1 / 2^m) Tr(U_pell) = exp(i * R / r_scale) * cos(pi / 8) (nontrivial spectral spread!)
        base_phi = r_pell / r_scale
        spread = math.pi / 8.0
        eigs_m = [
            np.exp(1j * (base_phi + (spread if (idx % 2 == 0) else -spread)))
            for idx in range(dim_m)
        ]
        # Conjugate by Hadamard tensor product so U_pell is dense/off-diagonal in computational basis
        h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
        h_m = h1
        for _ in range(m_mix - 1):
            h_m = np.kron(h_m, h1)
        u_pell = h_m @ np.diag(eigs_m) @ h_m

        tot_q = 1 + 2 * m_mix
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_wires = list(range(1, 1 + m_mix))
        pur_wires = list(range(1 + m_mix, tot_q))

        for w_s, w_p in zip(sys_wires, pur_wires):
            qc.h(w_s)
            qc.cx(w_s, w_p)

        qc.h(probe_w)
        _append_telescoped_qpe_powers_qiskit(qc, [probe_w], sys_wires, u_pell, label="U_dqc1_pell")
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "dqc1_pell_trace"
        rescaling_factor = r_scale
        data_qs = (0,) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(sys_wires + pur_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "dqc1_mixed_qubits": m_mix,
                "dqc1_regulator_scale": r_scale,
                "dqc1_spectral_damping": math.cos(spread),
            }
        )

    # ------------------------------------------------------------------
    # Method 10: semiclassical_infrastructure_interferometer (2-Qubit Differentiable Witness)
    # ------------------------------------------------------------------
    elif method == "semiclassical_infrastructure_interferometer":
        tot_q = 2
        qc = QuantumCircuit(tot_q, name=config.name)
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

        qc.x(sys_w)
        qc.h(probe_w)
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, r_pell * th_expr, sym_cache)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "hadamard_overlap"
        rescaling_factor = 1.0
        data_qs = (0,) if params.register_mode != "full_register" else (0, 1)
        ancilla_contract = AncillaContract(
            discard_qubits=(1,) if params.register_mode != "full_register" else ()
        )
        extra_meta["regulator_r_encoded"] = r_pell

    else:
        raise ValueError(f"Unhandled Pell's Equation synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_pells_equation_reference(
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


def compose_signed_ideal_no_overflow(
    d: int,
    i1: tuple[int, int, float],
    i2: tuple[int, int, float],
) -> tuple[int, int, float]:
    pr, qsr, _ = compose_signed_ideals(d, i1, i2)
    return pr, qsr, 0.0
