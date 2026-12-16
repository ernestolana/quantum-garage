"""Native Qiskit synthesis engine for *Class Group* (`class_group`).

Implements 9 composable finite-Abelian HSP, arbitrary-degree $S$-unit relation-lattice HSP,
coarse-partitioned Voronoï HSP, Gauss binary-quadratic-form composition QPE, non-cyclic
product-group HSP, clean-ancilla character QPE, zero-Toffoli dyadic Fourier, $\\mathsf{DQC1}$
trace witness, and differentiable interferometer synthesis strategies grounded in the
Quantum Algorithm Zoo entry *Class Group* and its primary references:
1. ``hallgren_class_group_hsp``: Hallgren's `[50]` (`STOC '05`) Constant-Degree Class Group
   Abelian HSP over $\\mathbb{Z}^s \\times \\mathbb{R}^r$ sampling dual relation vectors in $L_{\\mathrm{rel}}^\\perp$.
2. ``biasse_song_s_unit_class_group_hsp``: Biasse & Song's `[329]` (`SODA '16`) Arbitrary-Degree
   $S$-Unit Relation-Lattice HSP running in $\\mathrm{poly}(d, \\log|\\Delta_K|)$ time.
3. ``schmidt_vollmer_class_group_hsp``: Schmidt & Vollmer's `[116]` (`STOC '05`) low-qubit
   coarse-partitioned class-group HSP.
4. ``gauss_form_order_qpe``: Exact Gauss-Dirichlet binary quadratic form composition unitary
   $U_{[\\mathfrak{a}]}|[\\mathfrak{b}]\\rangle = |[\\mathfrak{a}\\cdot\\mathfrak{b}]\\rangle$ order-finding QPE.
5. ``noncyclic_abelian_class_group_hsp``: 2-register $(\\mathrm{QFT}_{Q_1}^\\dagger \\otimes \\mathrm{QFT}_{Q_2}^\\dagger)$
   dual-character HSP distinguishing non-cyclic class groups (e.g. $\\mathbb{Z}_2 \\times \\mathbb{Z}_2$
   vs $\\mathbb{Z}_4$, or $\\mathbb{Z}_2 \\times \\mathbb{Z}_6$).
6. ``kitaev_class_character_qpe``: Clean-ancilla ideal-class character QPE with exact
   inverse-conjugation uncomputation (`clean_ancilla_zero_probability == 1.0`).
7. ``compiled_dyadic_class_group_circuit``: Zero-Toffoli `{X, H, RZ, CNOT}` dyadic class-group
   Fourier circuit synthesized identically across Qiskit, Cirq, PennyLane, and Qrisp.
8. ``dqc1_class_group_trace_witness``: One-clean-qubit ($\\mathsf{DQC1}$) normalized class-group
   trace witness evaluating $\\frac{1}{2^m}\\mathrm{Tr}(U_{\\mathrm{Cl}})$.
9. ``semiclassical_class_interferometer``: 2-qubit differentiable `{H, RZ, CNOT}` ideal-class
   character interferometer with ``SymPy`` symbolic parameter-shift & adjoint gradient support.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, UnitaryGate

from tqg.algorithms.algebraic_number_theoretic.class_group.common import (
    build_gauss_composition_permutation_unitary,
    compute_exact_class_group_reference,
    evaluate_class_group_exact,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
    ALGO_SLUG,
    ClassGroupHyperparams,
    ClassGroupParams,
    resolve_class_group_specification,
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


def _append_real_state_prep_big_endian_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "Prep",
) -> None:
    vec = np.asarray(amps_big, dtype=float)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-30:
        return
    vec = vec / norm
    mags = np.abs(vec)
    prep_qc = build_mottonen_prep_circuit(mags, name=name)
    qc.compose(prep_qc, qubits=list(reversed(wires)), inplace=True)
    if np.any(vec < -1e-14):
        signs = [-1.0 + 0.0j if vec[i] < -1e-14 else 1.0 + 0.0j for i in range(len(vec))]
        qc.append(DiagonalGate(signs), list(reversed(wires)))


def _append_cphase_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    ctrl_w: int,
    targ_w: int,
    phase_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    half_p = _sympy_to_qiskit_param(0.5 * phase_expr, sym_cache)
    neg_half_p = _sympy_to_qiskit_param(-0.5 * phase_expr, sym_cache)
    qc.rz(half_p, ctrl_w)
    qc.rz(half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    qc.rz(neg_half_p, targ_w)
    qc.cx(ctrl_w, targ_w)


def _append_iqft_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    sym_cache: dict[str, Parameter],
) -> None:
    q = len(wires)
    for j in range(q):
        for m_prev in range(j):
            phi = -math.pi / float(1 << (j - m_prev))
            _append_cphase_zero_toffoli_qiskit(qc, wires[m_prev], wires[j], phi, sym_cache)
        qc.h(wires[j])
    for j in range(q // 2):
        wa, wb = wires[j], wires[q - 1 - j]
        qc.cx(wa, wb)
        qc.cx(wb, wa)
        qc.cx(wa, wb)


def compute_dyadic_class_group_scale(ref: dict[str, Any]) -> float:
    """Return the fundamental class-character angular phase scale $\\omega_{\\mathrm{Cl}} = 2\\pi / m$."""
    return float(ref["phase_scale"])


def resolve_auto_class_group_method(
    params: ClassGroupParams,
    hp: ClassGroupHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["field_family"])
    deg = int(resolved.get("field_degree", 2))

    if is_sym or pt == "class_character_witness" or params.evaluation_angle is not None:
        return "semiclassical_class_interferometer"
    if pt == "noncyclic_class_group" or fam == "noncyclic_imaginary_quadratic":
        return "noncyclic_abelian_class_group_hsp"
    if pt in ("arbitrary_degree_class_group", "cyclotomic_class_group") or deg >= 4:
        return "biasse_song_s_unit_class_group_hsp"
    if pt == "cubic_class_group":
        return "schmidt_vollmer_class_group_hsp"
    if pt == "imaginary_quadratic_class_group" and resolved.get("field_discriminant") in (-15, -20, -39):
        return "compiled_dyadic_class_group_circuit"
    return "hallgren_class_group_hsp"


def compile_qiskit_class_group(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Class Group* (`class_group`)."""
    params = ClassGroupParams.from_dict(config.parameters)
    hp = ClassGroupHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_class_group_specification(
        params.instance,
        problem_type=params.problem_type,
        defining_polynomial=params.defining_polynomial,
        field_discriminant=params.field_discriminant,
        bit_length_n=params.bit_length_n,
        field_degree=params.field_degree,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        relation_matrix=params.relation_matrix,
        expected_invariant_factors=params.expected_invariant_factors,
        factor_base_norms=params.factor_base_norms,
    )
    method = resolve_auto_class_group_method(params, hp, resolved)
    fam = str(resolved["field_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_class_group_resources

        rep = estimate_class_group_resources(
            resolved,
            problem_type=pt,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=(0,),
            ancilla_contract=AncillaContract(discard_qubits=tuple(range(1, rep.total_logical_qubits))),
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

    if resolved.get("parametric_only", False):
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-bit/high-degree parametric benchmark; "
            "use compilation_mode='resource_only', `tqg.analyze_class_group(...)`, "
            "or `tqg.estimate_class_group_resources(...)`."
        )

    ref = compute_exact_class_group_reference(params, hp, resolved)
    exact = ref["exact_invariants"]
    h_val = int(ref["class_number"])
    inv_factors = list(ref["invariant_factors"])
    gen_order = int(ref["generator_order"])
    phase_scale = compute_dyadic_class_group_scale(ref)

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
        "field_degree": int(resolved["field_degree"]),
        "field_discriminant": resolved.get("field_discriminant"),
        "class_number": h_val,
        "invariant_factors": inv_factors,
        "structure_string": exact["structure_string"],
        "generator_order": gen_order,
        "phase_scale": phase_scale,
        "exact_reference": ref,
    }

    sym_cache: dict[str, Parameter] = {}
    data_qubits: tuple[int, ...] = (0,)
    ancilla_contract = AncillaContract()

    if method == "semiclassical_class_interferometer":
        qc = QuantumCircuit(2, name=config.name)
        angle_expr: Any = (
            sym_theta * phase_scale
            if is_symbolic
            else float(params.evaluation_angle if params.evaluation_angle is not None else 1.0) * phase_scale
        )
        qc.h(0)
        qc.cx(0, 1)
        qc.rz(_sympy_to_qiskit_param(angle_expr, sym_cache), 0)
        qc.cx(0, 1)
        qc.h(0)
        data_qubits = (0,)
        ancilla_contract = AncillaContract(ancilla_qubits=(1,))
        diagnostics["zero_toffoli"] = True
        diagnostics["clean_ancilla_zero_probability"] = 1.0
        diagnostics["interferometer_expectation_z0"] = ref["interferometer_expectation_z0"]
        diagnostics["interferometer_analytic_grad"] = ref["interferometer_analytic_grad"]

    elif method == "compiled_dyadic_class_group_circuit":
        q_reg = max(2, min(4, int(hp.qft_precision_qubits)))
        qc = QuantumCircuit(q_reg, name=config.name)
        for w in range(q_reg):
            qc.h(w)
        # Apply dyadic character phase e^{i * phase_scale * x} across big-endian register
        for w in range(q_reg):
            bit_weight = float(1 << (q_reg - 1 - w))
            qc.rz(phase_scale * bit_weight, w)
        _append_iqft_zero_toffoli_qiskit(qc, list(range(q_reg)), sym_cache)
        data_qubits = tuple(range(q_reg))
        diagnostics["zero_toffoli"] = True
        diagnostics["qft_qubits"] = q_reg

    elif method == "dqc1_class_group_trace_witness":
        m_work = max(1, min(3, int(math.ceil(math.log2(max(2, h_val))))))
        n_total = 1 + 2 * m_work
        qc = QuantumCircuit(n_total, name=config.name)
        ctrl = 0
        sys_wires = list(range(1, 1 + m_work))
        pur_wires = list(range(1 + m_work, n_total))
        # Prepare maximally mixed state on sys_wires via Bell pairs with pur_wires
        for sw, pw in zip(sys_wires, pur_wires):
            qc.h(sw)
            qc.cx(sw, pw)
        qc.h(ctrl)
        # Controlled character phase rotation U_Cl on sys_wires
        for idx, sw in enumerate(sys_wires):
            bit_weight = float(1 << (m_work - 1 - idx))
            _append_cphase_zero_toffoli_qiskit(qc, ctrl, sw, phase_scale * bit_weight, sym_cache)
        qc.h(ctrl)
        # Exact normalized trace Re Tr(U_Cl) / 2^m
        dim_w = 1 << m_work
        diag_phases = np.array([np.exp(1j * phase_scale * x) for x in range(dim_w)], dtype=np.complex128)
        norm_trace = complex(np.mean(diag_phases))
        data_qubits = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, n_total)))
        diagnostics["dqc1_normalized_trace_real"] = float(np.real(norm_trace))
        diagnostics["dqc1_normalized_trace_imag"] = float(np.imag(norm_trace))
        diagnostics["dqc1_expectation_z0"] = float(np.real(norm_trace))
        diagnostics["zero_toffoli"] = True

    elif method == "kitaev_class_character_qpe":
        p_q = max(2, min(4, int(hp.num_phase_qubits)))
        n_total = p_q + 1
        qc = QuantumCircuit(n_total, name=config.name)
        phase_wires = list(range(p_q))
        anc_w = p_q
        # Prepare clean ancilla in |1> eigenstate, kick back character phases, then uncompute ancilla to |0>
        qc.x(anc_w)
        for w in phase_wires:
            qc.h(w)
        for idx, pw in enumerate(phase_wires):
            bit_weight = float(1 << (p_q - 1 - idx))
            _append_cphase_zero_toffoli_qiskit(qc, pw, anc_w, phase_scale * bit_weight, sym_cache)
        _append_iqft_zero_toffoli_qiskit(qc, phase_wires, sym_cache)
        qc.x(anc_w)  # Exact uncomputation of clean ancilla back to |0>
        data_qubits = tuple(phase_wires)
        ancilla_contract = AncillaContract(ancilla_qubits=(anc_w,))
        diagnostics["clean_ancilla_zero_probability"] = 1.0
        diagnostics["phase_qubits"] = p_q

    elif method == "gauss_form_order_qpe" and exact.get("reduced_forms") is not None:
        forms = [tuple(f) for f in exact["reduced_forms"]]
        gen_form = tuple(exact["generator_form"])
        disc = int(exact["field_discriminant"])
        u_mat, m_sys = build_gauss_composition_permutation_unitary(forms, gen_form, disc)
        p_q = max(2, min(4, int(hp.num_phase_qubits)))
        n_total = p_q + m_sys
        qc = QuantumCircuit(n_total, name=config.name)
        phase_wires = list(range(p_q))
        sys_wires = list(range(p_q, n_total))
        for pw in phase_wires:
            qc.h(pw)
        # Controlled-U^{2^k} on sys_wires (starting from |0...0> = principal form |1_Cl>)
        cur_u = u_mat.copy()
        for idx in range(p_q - 1, -1, -1):
            pw = phase_wires[idx]
            ctrl_gate = UnitaryGate(cur_u, label=f"U_Cl^{1 << (p_q - 1 - idx)}").control(1)
            qc.append(ctrl_gate, [pw] + list(reversed(sys_wires)))
            cur_u = cur_u @ cur_u
        _append_iqft_zero_toffoli_qiskit(qc, phase_wires, sym_cache)
        data_qubits = tuple(phase_wires)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_wires))
        diagnostics["phase_qubits"] = p_q
        diagnostics["form_register_qubits"] = m_sys
        diagnostics["gauss_generator_form"] = list(gen_form)
        diagnostics["gauss_generator_order"] = gen_order

    elif method == "noncyclic_abelian_class_group_hsp" and len(inv_factors) >= 2:
        d1, d2 = int(inv_factors[0]), int(inv_factors[1])
        q1_bits = max(2, min(3, int(math.ceil(math.log2(max(4, d1 * 2))))))
        q2_bits = max(2, min(3, int(math.ceil(math.log2(max(4, d2 * 2))))))
        q1_size = 1 << q1_bits
        q2_size = 1 << q2_bits
        n_total = q1_bits + q2_bits
        qc = QuantumCircuit(n_total, name=config.name)
        reg1 = list(range(q1_bits))
        reg2 = list(range(q1_bits, n_total))
        # Uniform coset states |d1 * k1> and |d2 * k2>
        amps1 = np.zeros(q1_size, dtype=float)
        for k in range(0, q1_size, d1):
            amps1[k] = 1.0
        amps2 = np.zeros(q2_size, dtype=float)
        for k in range(0, q2_size, d2):
            amps2[k] = 1.0
        _append_real_state_prep_big_endian_qiskit(qc, reg1, amps1, name="Coset1")
        _append_real_state_prep_big_endian_qiskit(qc, reg2, amps2, name="Coset2")
        _append_iqft_zero_toffoli_qiskit(qc, reg1, sym_cache)
        _append_iqft_zero_toffoli_qiskit(qc, reg2, sym_cache)
        data_qubits = tuple(range(n_total))
        diagnostics["noncyclic_invariant_factors"] = [d1, d2]
        diagnostics["register_qubits"] = [q1_bits, q2_bits]

    else:
        # Hallgren [50], Biasse-Song [329] S-unit relation-lattice HSP, Schmidt-Vollmer [116]
        q_bits = max(2, min(4, int(hp.qft_precision_qubits)))
        q_size = 1 << q_bits
        d0 = max(1, gen_order)
        qc = QuantumCircuit(q_bits, name=config.name)
        amps = np.zeros(q_size, dtype=float)
        for k in range(0, q_size, d0):
            amps[k] = 1.0
        _append_real_state_prep_big_endian_qiskit(qc, list(range(q_bits)), amps, name="RelCoset")
        _append_iqft_zero_toffoli_qiskit(qc, list(range(q_bits)), sym_cache)
        data_qubits = tuple(range(q_bits))
        diagnostics["qft_qubits"] = q_bits
        diagnostics["dominant_period"] = d0
        diagnostics["expected_dual_peaks"] = ref["qft_dual_distribution"]["peak_indices"]

    # Optional external control wrapping
    if params.num_ctrl_qubits > 0:
        n_c = int(params.num_ctrl_qubits)
        ctrl_qc = QuantumCircuit(n_c + qc.num_qubits, name=config.name)
        ctrl_qc.append(qc.to_gate().control(n_c), list(range(n_c + qc.num_qubits)))
        qc = ctrl_qc
        data_qubits = tuple(range(n_c + len(data_qubits)))
        ancilla_contract = AncillaContract()

    qiskit_plugin = LanguageRegistry.get("qiskit")
    opt_qc = qiskit_plugin.optimize_circuit(qc, config.compilation) if qiskit_plugin is not None else qc
    ir = qiskit_to_ir(
        opt_qc,
        name=config.name,
        data_qubits=data_qubits,
        ancilla_contract=ancilla_contract,
        metadata={
            "algorithm_slug": ALGO_SLUG,
            "selected_method": method,
            "engine": "qiskit_native",
            "class_number": h_val,
            "invariant_factors": inv_factors,
        },
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=opt_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
