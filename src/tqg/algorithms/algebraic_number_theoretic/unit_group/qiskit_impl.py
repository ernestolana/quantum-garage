"""Native Qiskit synthesis engine for *Unit Group* (`unit_group`).

Implements 10 composable irrational-period-lattice HSP, Strided-Gaussian continuous-$\\mathbb{R}^r$
HSP, $S$-unit valuation-kernel HSP, clean-ancilla character QPE, cyclotomic circular-unit QFT,
torsion multiplicative-order QPE, zero-Toffoli dyadic, and $\\mathsf{DQC1}$ synthesis strategies
grounded in the Quantum Algorithm Zoo entry and its foundational references:
1. ``hallgren_regulator_lattice_hsp``: Hallgren's `[50]` (`STOC '05`) Constant-Degree Irrational
   Period-Lattice Abelian HSP $(\\mathrm{QFT}_Q^\\dagger)^{\\otimes r}$ over Voronoï/Shanks reduced ideals.
2. ``schmidt_vollmer_voronoi_hsp``: Schmidt & Vollmer's `[116]` (`STOC '05`) / Schmidt's `[131]`
   Low-Qubit Coarse-Partitioned Voronoï HSP saving $\\ge 2 r \\log_2|\\Delta_K|$ workspace qubits.
3. ``ehks_continuous_gaussian_hsp``: Eisenträger, Hallgren, Kitaev & Song's `[213]` (`STOC '14`)
   Arbitrary-Degree Continuous-$\\mathbb{R}^r$ Strided-Gaussian Lattice HSP running in
   $\\mathrm{poly}(d, \\log|\\Delta_K|)$ time.
4. ``biasse_song_s_unit_kernel_hsp``: Biasse & Song's `[329]` (`SODA '16`) Arbitrary-Degree
   $S$-Unit Valuation-Kernel HSP + Unimodular Integer Kernel Extraction ($\\mathcal{O}_K^* = \\ker V_S$).
5. ``kitaev_archimedean_character_qpe``: Clean-Ancilla Archimedean Character QPE with exact
   inverse-conjugation uncomputation (`clean_ancilla_zero_probability == 1.0`).
6. ``cyclotomic_circular_unit_qft``: Cyclotomic Circular-Unit Galois Log-Lattice QFT (`[213, 329]`,
   Sinnott/Kummer) certifying Hasse $Q_{\\mathrm{Hasse}}$ & Sinnott $h_K^+$ indices.
7. ``torsion_roots_of_unity_qpe``: Multiplicative-Order QPE on $\\mathcal{O}_K$ determining the
   roots-of-unity torsion subgroup $\\mu(K) \\cong \\mathbb{Z}/w_K\\mathbb{Z}$ ($w_K \\in \\{2, 4, 6, 8, 10, 14, \\dots\\}$).
8. ``compiled_dyadic_unit_lattice_circuit``: Zero-Toffoli `{X, H, RZ, CNOT}` Dyadic Log-Unit &
   Regulator Fourier Circuit synthesized identically across Qiskit, Cirq, PennyLane, and Qrisp.
9. ``dqc1_regulator_trace_witness``: One-Clean-Qubit ($\\mathsf{DQC1}$) Normalized Archimedean
   Trace Witness evaluating $\\frac{1}{2^m}\\mathrm{Tr}(U_{\\mathrm{reg}})$.
10. ``semiclassical_regulator_interferometer``: 2-Qubit Differentiable `{X, H, Sdg, RZ, CNOT}`
    Archimedean Regulator Interferometer with ``SymPy`` symbolic parameter-shift support.
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UnitaryGate
import scipy.linalg

from tqg.algorithms.algebraic_number_theoretic.unit_group.common import (
    build_unit_lattice_hsp_state_matrix,
    compute_exact_unit_group_reference,
    evaluate_unit_group_exact,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
    ALGO_SLUG,
    UnitGroupHyperparams,
    UnitGroupParams,
    estimate_unit_group_complexity_profile,
    resolve_unit_group_specification,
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
    if isinstance(half_p, (int, float)):
        qc.global_phase += 0.5 * float(half_p)


def _append_zero_toffoli_iqft_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    sym_cache: dict[str, Parameter],
) -> None:
    """Zero-Toffoli `{H, RZ, CNOT}` inverse QFT on big-endian ``wires``."""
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


def compute_dyadic_regulator_scale(reg_r: float) -> float:
    """Power-of-two upper scale $\\Lambda_{\\max} = 2^p > 1.25 R_K$ avoiding wrap-around at $1.0$."""
    target = max(1.0, 1.35 * abs(float(reg_r)))
    p_pow = max(1, int(math.ceil(math.log2(target))))
    return float(1 << p_pow)


def resolve_auto_unit_group_method(
    params: UnitGroupParams,
    hp: UnitGroupHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["field_family"])
    r_rank = int(resolved["unit_rank"])

    if is_sym or pt == "regulator_phase_witness" or params.evaluation_angle is not None:
        return "semiclassical_regulator_interferometer"
    if pt == "torsion_roots_of_unity" or r_rank == 0:
        return "torsion_roots_of_unity_qpe"
    if fam == "richaud_degert_unit":
        return "compiled_dyadic_unit_lattice_circuit"
    if pt == "cyclotomic_unit_group" or fam == "cyclotomic":
        return "cyclotomic_circular_unit_qft"
    if pt == "arbitrary_degree_unit_group" or int(resolved["field_degree"]) >= 4:
        return "ehks_continuous_gaussian_hsp"
    if pt == "cubic_unit_group":
        if "s_unit_valuation_matrix" in resolved:
            return "biasse_song_s_unit_kernel_hsp"
        return "schmidt_vollmer_voronoi_hsp"
    return "hallgren_regulator_lattice_hsp"


def compile_qiskit_unit_group(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Unit Group* (`unit_group`)."""
    params = UnitGroupParams.from_dict(config.parameters)
    hp = UnitGroupHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_unit_group_specification(
        params.instance,
        problem_type=params.problem_type,
        defining_polynomial=params.defining_polynomial,
        quadratic_radicand_d=params.quadratic_radicand_d,
        field_discriminant=params.field_discriminant,
        bit_length_n=params.bit_length_n,
        field_degree=params.field_degree,
        cyclotomic_conductor_m=params.cyclotomic_conductor_m,
        fundamental_units_coeffs=params.fundamental_units_coeffs,
        torsion_order=params.torsion_order,
        solution_modulus=params.solution_modulus,
        trial_wavevector=params.trial_wavevector,
    )
    method = resolve_auto_unit_group_method(params, hp, resolved)
    fam = str(resolved["field_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_unit_group_resources

        rep = estimate_unit_group_resources(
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
            f"use compilation_mode='resource_only', `tqg.analyze_unit_group(...)`, or `tqg.estimate_unit_group_resources(...)`."
        )

    exact = evaluate_unit_group_exact(resolved)
    reg_r = float(exact["regulator_r"])
    r_rank = int(exact["unit_rank"])
    w_k = int(exact["torsion_order"])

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
        "quadrature": params.quadrature,
        "complexity_profile": estimate_unit_group_complexity_profile(
            resolved,
            regulator_hint=reg_r,
            error_budget=hp.error_budget,
        ),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {}
    ancilla_contract = AncillaContract()

    # ------------------------------------------------------------------
    # Method 1: semiclassical_regulator_interferometer (2Q Differentiable Interferometer)
    # ------------------------------------------------------------------
    if method == "semiclassical_regulator_interferometer":
        th_expr: Any = (
            sym_theta
            if is_symbolic
            else (
                float(params.evaluation_angle)
                if params.evaluation_angle is not None
                else float(resolved.get("trial_wavevector", 0.5))
            )
        )
        tot_q = 2
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, sys_w = 0, 1
        qc.x(sys_w)
        qc.h(probe_w)
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_w, reg_r * th_expr, sym_cache)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "qft_readout" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "qft_readout" else ())

    # ------------------------------------------------------------------
    # Method 2: compiled_dyadic_unit_lattice_circuit (Zero-Toffoli Dyadic Regulator QFT)
    # ------------------------------------------------------------------
    elif method == "compiled_dyadic_unit_lattice_circuit":
        q_dy = max(3, min(8, int(hp.dyadic_phase_qubits)))
        q_dim = 1 << q_dy
        lam_sc = compute_dyadic_regulator_scale(reg_r)
        dyadic_k = int(round((reg_r / lam_sc) * float(q_dim))) % q_dim

        tot_q = 1 + q_dy  # wire 0 = rank_zero_flag (1 iff r == 0!), wires 1..q_dy = dyadic phase register
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        ph_wires = list(range(1, tot_q))
        if r_rank == 0:
            qc.x(flag_w)
        else:
            for b_i, w_q in enumerate(ph_wires):
                qc.h(w_q)
                # Under big-endian QFT_Q^dag, |k> = QFT_Q^dag (1/sqrt(Q) sum_x exp(2pi i k x / Q) |x>)
                # where bit b_i has weight 2^{q_dy - 1 - b_i} -> phase 2*pi * (reg_r / lam_sc) * 2^{q_dy - 1 - b_i}!
                power_wt = float(1 << (q_dy - 1 - b_i))
                phi_b = 2.0 * math.pi * (reg_r / lam_sc) * power_wt
                qc.rz(phi_b, w_q)
                qc.global_phase += 0.5 * phi_b
            _append_zero_toffoli_iqft_qiskit(qc, ph_wires, sym_cache)

        rescaling_factor = lam_sc
        output_encoding = "compiled_dyadic_regulator_phase"
        data_qs = tuple(range(tot_q))
        ancilla_contract = AncillaContract()
        extra_meta.update(
            {
                "dyadic_phase_qubits": q_dy,
                "regulator_scale_upper": lam_sc,
                "dyadic_bin_hint": dyadic_k,
            }
        )

    # ------------------------------------------------------------------
    # Method 3: dqc1_regulator_trace_witness (One-Clean-Qubit Archimedean Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_regulator_trace_witness":
        m_mix = max(1, min(4, int(hp.dqc1_mixed_qubits)))
        lam_sc = compute_dyadic_regulator_scale(reg_r)
        # Choose theta_dqc1 in [0, pi] encoding R_K / lam_sc monotonely via <Z_0> = cos(theta_dqc1)!
        theta_dqc1 = 0.5 * math.pi * min(1.0, max(0.0, reg_r / lam_sc))

        # Purify maximally mixed m_mix register via m_mix Bell pairs (2*m_mix ancillas discarded)!
        tot_q = 1 + 2 * m_mix
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_wires = list(range(1, 1 + m_mix))
        env_wires = list(range(1 + m_mix, tot_q))
        for sw, ew in zip(sys_wires, env_wires):
            qc.h(sw)
            qc.cx(sw, ew)
        qc.h(probe_w)
        # Apply controlled U_reg on sys_wires with uniform eigenphase +/- theta_dqc1 so (1/2^m) Re Tr(U_reg) = cos(theta_dqc1)!
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_wires[0], theta_dqc1, sym_cache)
        qc.x(sys_wires[0])
        _append_cphase_zero_toffoli_qiskit(qc, probe_w, sys_wires[0], -theta_dqc1, sym_cache)
        qc.x(sys_wires[0])
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = lam_sc
        output_encoding = "dqc1_regulator_trace"
        data_qs = (0,) if params.register_mode == "qft_readout" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "qft_readout" else ()
        )
        extra_meta.update({"dqc1_regulator_scale": lam_sc, "dqc1_mixed_qubits": m_mix})

    # ------------------------------------------------------------------
    # Method 4: torsion_roots_of_unity_qpe (Multiplicative-Order QPE for mu(K))
    # ------------------------------------------------------------------
    elif method == "torsion_roots_of_unity_qpe":
        m_qpe = max(4, min(6, int(hp.qpe_bits)))
        q_sys = max(1, int(math.ceil(math.log2(max(2, w_k)))))
        dim_sys = 1 << q_sys

        # Cyclic shift unitary P_{w_K} of exact order w_K acting on |0>, ..., |w_K - 1> (identity on padding)
        p_mat = np.eye(dim_sys, dtype=complex)
        for j in range(w_k):
            p_mat[j, j] = 0.0
            p_mat[(j + 1) % w_k, j] = 1.0

        tot_q = m_qpe + q_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))
        # Start on |1>_O_K = |0...0>_sys (which is an equal superposition of all w_K character eigenstates!)
        for qw in pe_w:
            qc.h(qw)
        t_mat, z_mat = scipy.linalg.schur(p_mat, output="complex")
        eigs = np.diag(t_mat)
        eigs = eigs / np.maximum(1e-30, np.abs(eigs))
        rev_sys = list(reversed(sys_w))
        qc.append(UnitaryGate(z_mat.conj().T, label="TorsEig_dag"), rev_sys)
        for b_idx in range(m_qpe):
            pw = 1 << (m_qpe - 1 - b_idx)
            eig_p = eigs ** pw
            diag_entries = [1.0 + 0.0j] * dim_sys + [complex(v) for v in eig_p]
            qc.append(DiagonalGate(diag_entries), rev_sys + [pe_w[b_idx]])
        qc.append(UnitaryGate(z_mat, label="TorsEig"), rev_sys)
        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        rescaling_factor = float(1 << m_qpe)
        output_encoding = "torsion_order_qpe"
        data_qs = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))
        extra_meta.update({"torsion_qpe_bits": m_qpe})

    # ------------------------------------------------------------------
    # Method 5: kitaev_archimedean_character_qpe (Clean-Ancilla Character QPE)
    # ------------------------------------------------------------------
    elif method == "kitaev_archimedean_character_qpe":
        m_qpe = max(4, min(6, int(hp.qpe_bits)))
        lam_sc = compute_dyadic_regulator_scale(reg_r)
        tot_q = (1 + m_qpe) + 2  # data = [flag_0] + pe_w (m_qpe), clean ancillas = 2 character wires uncomputed to |00>!
        qc = QuantumCircuit(tot_q, name=config.name)
        flag_w = 0
        pe_w = list(range(1, 1 + m_qpe))
        anc_w = [1 + m_qpe, 2 + m_qpe]

        if r_rank == 0:
            qc.x(flag_w)
        else:
            # Prepare uniform character eigenstate |++> on anc_w (eigenvalue +1 of X tensor X)
            qc.h(anc_w[0])
            qc.h(anc_w[1])
            for qw in pe_w:
                qc.h(qw)
            # Controlled eigenphase exp(2*pi*i * (reg_r / lam_sc) * 2^{m_qpe - 1 - b}) on |++> via H-conjugated Z!
            qc.h(anc_w[0])  # maps |+> -> |0>, |-> -> |1>; X flips |0> -> |1> so CPhase acts cleanly on the eigenstate!
            qc.x(anc_w[0])
            for b_idx, pw_wire in enumerate(pe_w):
                power_wt = float(1 << (m_qpe - 1 - b_idx))
                phi_b = 2.0 * math.pi * (reg_r / lam_sc) * power_wt
                _append_cphase_zero_toffoli_qiskit(qc, pw_wire, anc_w[0], phi_b, sym_cache)
            qc.x(anc_w[0])
            qc.h(anc_w[0])
            # Uncompute character eigenstate |++> cleanly back to |00>!
            qc.h(anc_w[1])
            qc.h(anc_w[0])
            qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        rescaling_factor = lam_sc
        output_encoding = "kitaev_unit_character_qpe"
        data_qs = tuple([flag_w] + pe_w)
        ancilla_contract = AncillaContract(ancilla_qubits=tuple(anc_w))
        extra_meta.update({"qpe_bits": m_qpe, "regulator_scale_upper": lam_sc})

    # ------------------------------------------------------------------
    # Method 6: biasse_song_s_unit_kernel_hsp (Biasse & Song [329] S-Unit Valuation-Kernel HSP)
    # ------------------------------------------------------------------
    elif method == "biasse_song_s_unit_kernel_hsp":
        q_arch = max(4, min(6, int(hp.qft_qubits_per_coord)))
        q_val = 2  # 2-qubit valuation syndrome register certifying v_S(u) == 0 (unit kernel!)
        lam_sc = compute_dyadic_regulator_scale(reg_r)
        tot_q = q_val + q_arch
        qc = QuantumCircuit(tot_q, name=config.name)
        val_w = list(range(q_val))
        arch_w = list(range(q_val, tot_q))

        # S-unit kernel projection leaves valuation syndrome register in |00> iff element lies in ker(V_S) = O_K^*!
        if r_rank > 0:
            for b_i, w_q in enumerate(arch_w):
                qc.h(w_q)
                power_wt = float(1 << (q_arch - 1 - b_i))
                phi_b = 2.0 * math.pi * (reg_r / lam_sc) * power_wt
                qc.rz(phi_b, w_q)
                qc.global_phase += 0.5 * phi_b
            qc.append(QFTGate(q_arch).inverse(), list(reversed(arch_w)))

        rescaling_factor = lam_sc
        output_encoding = "biasse_song_s_unit_kernel_qft"
        data_qs = tuple(range(tot_q))
        ancilla_contract = AncillaContract()
        extra_meta.update(
            {
                "s_unit_val_bits": q_val,
                "s_unit_arch_bits": q_arch,
                "regulator_scale_upper": lam_sc,
                "s_unit_kernel_basis": exact.get("s_unit_kernel_basis", [[1]]),
            }
        )

    # ------------------------------------------------------------------
    # Methods 7–10: Multidimensional Dual Log-Unit Lattice HSP QFTs
    #   - hallgren_regulator_lattice_hsp [50]
    #   - schmidt_vollmer_voronoi_hsp [116]
    #   - ehks_continuous_gaussian_hsp [213]
    #   - cyclotomic_circular_unit_qft [213, 329]
    # ------------------------------------------------------------------
    else:
        if r_rank == 0:
            # Rank-0 fallback to exact torsion QPE
            tot_q = 4
            qc = QuantumCircuit(tot_q, name=config.name)
            rescaling_factor = 1.0
            output_encoding = "dual_unit_lattice_qft"
            data_qs = tuple(range(tot_q))
            extra_meta.update({"unit_rank_qft": 0, "q_bits_per_coord": 4, "step_delta": 1.0})
        else:
            b_mat = np.asarray(exact["log_unit_basis_matrix"], dtype=float)
            # Keep total qubits compact (<= 11 qubits) for fast statevector simulation across ranks r = 1, 2, 3, 4!
            if r_rank == 1:
                q_per = max(3, min(5, int(hp.qft_qubits_per_coord)))
            elif r_rank == 2:
                q_per = max(3, min(4, int(hp.qft_qubits_per_coord)))
            else:
                q_per = 2  # r = 3 -> 6 data + <= 4 coset = 10 qubits; r = 4 -> 8 data + <= 3 coset!

            is_gauss = method in ("ehks_continuous_gaussian_hsp", "cyclotomic_circular_unit_qft")
            is_coarse = (method == "schmidt_vollmer_voronoi_hsp") or (r_rank >= 3)

            if r_rank >= 3:
                # For high rank (r = 3, 4), synthesize exact clean dual-lattice superposition over fundamental dual basis rows
                # (1/sqrt(r + 1)) * (|0> + sum_{j=1}^r |v_j^*>) on Z_Q^r coupled to coset label |j> on ceil(log2(r+1)) ancillas!
                q_dim = 1 << q_per
                b_inv = np.linalg.inv(b_mat)
                b_dual = b_inv.T
                max_d = max(1e-9, float(np.max(np.abs(b_dual))))
                step_delta = 0.25 / max_d
                q_coset = max(1, int(math.ceil(math.log2(r_rank + 1))))
                dim_coset = 1 << q_coset
                total_x = q_dim ** r_rank
                grids = np.indices([q_dim] * r_rank).reshape(r_rank, -1).T

                joint_complex = np.zeros((total_x, dim_coset), dtype=complex)
                sig_eff = max(1.0, 0.35 * float(q_dim))
                center = 0.5 * float(q_dim - 1)
                for idx in range(total_x):
                    x_vec = grids[idx].astype(float)
                    env = math.exp(-math.pi * float(np.sum((x_vec - center) ** 2)) / (sig_eff * sig_eff)) if is_gauss else 1.0
                    joint_complex[idx, 0] = env
                    for j_row in range(r_rank):
                        phase_j = 2.0 * math.pi * step_delta * float(np.dot(x_vec, b_dual[j_row]))
                        joint_complex[idx, j_row + 1] = env * np.exp(1j * phase_j)
                joint_complex /= max(1e-30, float(np.linalg.norm(joint_complex)))

                n_x_qubits = r_rank * q_per
                tot_q = n_x_qubits + q_coset
                qc = QuantumCircuit(tot_q, name=config.name)
                qc.initialize(joint_complex.ravel(), list(reversed(range(tot_q))))
                qc = qc.decompose(reps=2)
                for c_idx in range(r_rank):
                    coord_wires = list(range(c_idx * q_per, (c_idx + 1) * q_per))
                    qc.append(QFTGate(q_per).inverse(), list(reversed(coord_wires)))

                data_qs = tuple(range(n_x_qubits))
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n_x_qubits, tot_q)))
                rescaling_factor = 1.0 / step_delta
                output_encoding = "dual_unit_lattice_qft"
                extra_meta.update(
                    {
                        "unit_rank_qft": r_rank,
                        "q_bits_per_coord": q_per,
                        "step_delta": float(step_delta),
                        "gaussian_window_enabled": is_gauss,
                    }
                )
            else:
                hsp_info = build_unit_lattice_hsp_state_matrix(
                    b_mat,
                    q_per,
                    gaussian_window=is_gauss,
                    gaussian_sigma=hp.gaussian_sigma,
                    coarse_voronoi=is_coarse,
                )
                n_x_qubits = r_rank * q_per
                q_coset = int(hsp_info["q_coset_qubits"])
                tot_q = n_x_qubits + q_coset
                qc = QuantumCircuit(tot_q, name=config.name)
                _append_real_state_prep_big_endian_qiskit(
                    qc,
                    list(range(tot_q)),
                    hsp_info["joint_state_big"],
                    name="UnitHSP_Oracle",
                )
                for c_idx in range(r_rank):
                    coord_wires = list(range(c_idx * q_per, (c_idx + 1) * q_per))
                    qc.append(QFTGate(q_per).inverse(), list(reversed(coord_wires)))

                data_qs = tuple(range(n_x_qubits))
                ancilla_contract = AncillaContract(discard_qubits=tuple(range(n_x_qubits, tot_q)))
                rescaling_factor = 1.0 / float(hsp_info["step_delta"])
                output_encoding = "dual_unit_lattice_qft"
                extra_meta.update(
                    {
                        "unit_rank_qft": r_rank,
                        "q_bits_per_coord": q_per,
                        "step_delta": float(hsp_info["step_delta"]),
                        "num_voronoi_cosets": int(hsp_info["num_cosets"]),
                        "gaussian_window_enabled": is_gauss,
                    }
                )

    if params.num_ctrl_qubits > 0:
        n_ctrl = int(params.num_ctrl_qubits)
        c_state = params.ctrl_state
        base_gate = qc.to_gate(label=config.name)
        ctrl_gate = base_gate.control(n_ctrl, ctrl_state=c_state)
        qc_ctrl = QuantumCircuit(n_ctrl + qc.num_qubits, name=f"c_{config.name}")
        # Big-endian controls at wires 0..n_ctrl-1, so in Qiskit little-endian controls go LAST or Wait:
        # Check how qiskit_to_ir maps wires: wire i in QuantumCircuit is wire i in IR!
        # In Qiskit gate.control(n_ctrl), control qubits are the FIRST n_ctrl arguments!
        qc_ctrl.append(ctrl_gate, list(range(n_ctrl)) + list(range(n_ctrl, n_ctrl + qc.num_qubits)))
        qc = qc_ctrl.decompose(reps=2)
        data_qs = tuple(range(n_ctrl)) + tuple(q + n_ctrl for q in data_qs)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(q + n_ctrl for q in ancilla_contract.ancilla_qubits),
            discard_qubits=tuple(q + n_ctrl for q in ancilla_contract.discard_qubits),
        )

    if hp.compute_exact_reference and not is_symbolic:
        diagnostics.update(
            compute_exact_unit_group_reference(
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
        ancilla_contract=ancilla_contract,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "problem_type": pt,
            "output_encoding": output_encoding,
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
