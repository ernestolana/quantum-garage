"""Native Qiskit synthesis engine for *Zeta Functions* (`zeta_functions`).

Implements 10 composable number-theoretic, algebro-geometric, cohomological, spectral,
and combinatorial synthesis strategies grounded in the Quantum Algorithm Zoo entry
*Zeta Functions* and its foundational references:
1. ``kedlaya_jacobian_hsp``: Kitaev–Shor–Kedlaya Abelian Hidden Subgroup / QFT Period-Finding
   on $\\mathrm{Jac}(C)(\\mathbb{F}_{q^r}) \\cong \\bigoplus_\\ell \\mathbb{Z}/d_\\ell\\mathbb{Z}$ paired with
   effective Fried cyclic resultant reconstruction of $Q_C(T)$ [Kedlaya (2006), Zoo #64].
2. ``frobenius_unitary_interferometer``: Zero-Toffoli Walsh–Pauli Unitary Frobenius Cohomology
   Interferometer $U_{\\mathrm{Frob}}^r$ on $2 + \\lceil\\log_2 g\\rceil$ qubits with symbolic ``SymPy``
   angle differentiation [van Dam (2004), Zoo #87; Weil (1948)].
3. ``dqc1_frobenius_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) Purified Frobenius Trace
   $\\frac{1}{2g}\\mathrm{Tr}(U_{\\mathrm{Frob}}^r) = \\frac{q^r + 1 - N_r}{2g\\,q^{r/2}}$ with zero
   spectator leakage [van Dam (2004), Zoo #87].
4. ``frobenius_eigenphase_qpe``: Coherent Uncontrolled Frobenius Eigenphase QPE Spectrum
   Analyzer sampling $\\{\\pm \\theta_1, \\dots, \\pm \\theta_g\\} / (2\\pi)$ simultaneously [Zoo #87].
5. ``fermat_gauss_jacobi_sum``: Finite-Field Quantum Gauss & Jacobi Sum Evaluator for Fermat /
   Diagonal Curves $c_0 X_0^d + c_1 X_1^d + c_2 X_2^d = 0$ over $\\mathbb{F}_q$ via additive QFT
   character kickback [van Dam (2004), Zoo #87; van Dam & Seroussi (2002), Zoo #109; Weil (1949)].
6. ``additive_character_point_count``: Orthogonal Additive-Character Sum Interferometer
   $\\frac{1}{q}\\sum_{z,x,y \\in \\mathbb{F}_q} \\omega_p^{\\mathrm{Tr}(z f(x,y))} = N_{\\mathrm{aff}}(f; \\mathbb{F}_q)$
   with symbolic phase angle support.
7. ``point_counting_qae``: Coherent Tapered Brassard–Høyer–Mosca–Tapp Quantum Amplitude
   Estimation Point Counter over projective coordinates [Zoo #18].
8. ``zeta_resolvent_lcu``: Hasse–Weil L-Polynomial $Q_C(T) = \\sum_{k=0}^{2g} a_k T^k$ &
   Critical-Line Zeta Block-Encoding via Linear Combination of Unitaries.
9. ``riemann_dirichlet_eta_lcu``: Borwein-Accelerated Alternating Dirichlet $\\eta(s)$ & Riemann
   $\\zeta(s)$ Primon Evolution $e^{-i t \\ln n}$ on the critical line $\\mathrm{Re}(s) = \\frac{1}{2}$
   with symbolic ``SymPy`` $t$-differentiation [van Dam, Zoo #87; Borwein (2000)].
10. ``ihara_graph_zeta_walk``: Ihara–Bass Non-Backtracking Hashimoto Edge-Walk Interferometer
    evaluating $\\mathrm{Tr}(B_G^r)$ and certifying the Ramanujan Graph Riemann Hypothesis.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UCRYGate, UnitaryGate, ZGate

from tqg.algorithms.approximation_simulation.zeta_functions.common import (
    borwein_dirichlet_eta_weights,
    compute_exact_zeta_reference,
    evaluate_fermat_jacobi_zeta_exact,
    evaluate_ihara_zeta_exact,
    frobenius_walsh_pauli_terms,
    walsh_hadamard_1d,
)
from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
    FiniteFieldGF,
    ZetaFunctionHyperparams,
    ZetaFunctionParams,
    estimate_zeta_complexity_profile,
    resolve_zeta_function_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "zeta_functions"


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


def _append_big_endian_real_prep_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "ZetaPrep",
) -> None:
    if not sys_wires:
        return
    vec = np.asarray(amps_big, dtype=float)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-30)
    if len(sys_wires) == 1:
        ang = 2.0 * math.atan2(float(vec[1]), float(vec[0]))
        if abs(ang) > 1e-15:
            qc.ry(ang, sys_wires[0])
        return
    # Fast exact elementary gate prep for uniform-3 (genus 3) without UnitaryGate
    if len(sys_wires) == 2 and np.allclose(vec, np.array([1.0, 1.0, 1.0, 0.0]) / math.sqrt(3.0), atol=1e-12):
        q0, q1 = sys_wires[0], sys_wires[1]
        qc.ry(2.0 * math.acos(math.sqrt(2.0 / 3.0)), q0)
        qc.x(q0)
        qc.ry(0.25 * math.pi, q1)
        qc.cx(q0, q1)
        qc.ry(-0.25 * math.pi, q1)
        qc.x(q0)
        return
    prep_qc = build_mottonen_prep_circuit(np.abs(vec), name=name)
    qc.compose(prep_qc, qubits=list(reversed(sys_wires)), inplace=True)


def _append_controlled_diagonal_big_endian_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    diag_big: Sequence[complex] | np.ndarray,
) -> None:
    ctrl_big = [probe_w] + list(sys_wires)
    full_big = [1.0 + 0.0j] * len(diag_big) + [complex(v) for v in diag_big]
    qc.append(DiagonalGate(full_big), list(reversed(ctrl_big)))


def _append_probe_controlled_pauli_z_phase_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    active_wires: Sequence[int],
    gamma_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Apply $|1\\rangle\\langle 1|_{\\mathrm{probe}} \\otimes \\exp(+i \\gamma Z^{S})$ using only CNOT + RZ!
    Recall ``RZ(-gamma) -> CNOT(probe, tq) -> RZ(+gamma) -> CNOT(probe, tq)`` applies $\\exp(+i \\gamma Z_{tq})$
    when ``probe == 1`` and $I$ when ``probe == 0``.
    """
    if not active_wires:
        return
    tq = active_wires[-1]
    for w in active_wires[:-1]:
        qc.cx(w, tq)
    p_pos = _sympy_to_qiskit_param(gamma_expr, sym_cache)
    p_neg = _sympy_to_qiskit_param(-gamma_expr, sym_cache)
    qc.rz(p_neg, tq)
    qc.cx(probe_w, tq)
    qc.rz(p_pos, tq)
    qc.cx(probe_w, tq)
    for w in reversed(active_wires[:-1]):
        qc.cx(w, tq)


def resolve_auto_zeta_method(
    params: ZetaFunctionParams,
    hp: ZetaFunctionHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    zt = resolved["zeta_type"]
    if zt == "riemann_dirichlet":
        return "riemann_dirichlet_eta_lcu"
    if zt == "ihara_graph":
        return "ihara_graph_zeta_walk"
    is_sym = (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0) or hp.symbolic_parameters
    if is_sym:
        return "frobenius_unitary_interferometer"
    if zt == "jacobian_class_group":
        return "kedlaya_jacobian_hsp"
    if zt == "fermat_hypersurface" and not resolved.get("analytical_large_scale"):
        q_i = int(resolved.get("field_q", 5))
        d_i = int(resolved.get("degree_d", 3))
        if (q_i - 1) % d_i == 0 and q_i <= 64:
            return "fermat_gauss_jacobi_sum"
    if params.zeta_variable_t is not None:
        return "zeta_resolvent_lcu"
    return "frobenius_unitary_interferometer"


def compile_qiskit_zeta_functions(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Zeta Functions* (`zeta_functions`)."""
    params = ZetaFunctionParams.from_dict(config.parameters)
    hp = ZetaFunctionHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_zeta_function_specification(
        params.curve,
        zeta_type=params.zeta_type,
        field_p=params.field_p,
        field_power_a=params.field_power_a,
        extension_r=params.extension_r,
        genus=params.genus,
        degree_d=params.degree_d,
        weierstrass_coeffs=params.weierstrass_coeffs,
        fermat_coeffs=params.fermat_coeffs,
        plane_monomials=params.plane_monomials,
        weil_coefficients=params.weil_coefficients,
        graph_edges=params.graph_edges,
        num_vertices=params.num_vertices,
        zeta_variable_t=params.zeta_variable_t,
        s_param=params.s_param,
        truncation_qubits=params.truncation_qubits,
    )
    method = resolve_auto_zeta_method(params, hp, resolved)
    zt = resolved["zeta_type"]

    if config.compilation.compilation_mode == "resource_only" or resolved.get("analytical_large_scale"):
        from tqg.resource_estimation import estimate_zeta_function_resources

        rep = estimate_zeta_function_resources(
            field_p=int(resolved.get("field_p", 65537)),
            extension_r=int(resolved.get("extension_r", 1)),
            genus=int(resolved.get("genus", 50)),
            degree_d=resolved.get("degree_d"),
            truncation_qubits=int(resolved.get("truncation_qubits", 20)),
            zeta_type=zt,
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
            diagnostics={"resource_estimate": rep.to_dict(), "selected_method": method, "zeta_type": zt},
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
        "zeta_label": resolved["label"],
        "zeta_type": zt,
        "curve_family": resolved["curve_family"],
        "quadrature": params.quadrature,
        "complexity_profile": estimate_zeta_complexity_profile(resolved, hp.error_budget),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_offset = 0.0

    # ------------------------------------------------------------------
    # Method 1: kedlaya_jacobian_hsp (Abelian HSP on Jac(C)(F_{q^r}) [Kedlaya, Zoo #64])
    # ------------------------------------------------------------------
    if method == "kedlaya_jacobian_hsp":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("kedlaya_jacobian_hsp requires an algebraic curve specification over GF(q).")
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        g_i = int(resolved["genus"])
        inv_factors = [int(d_v) for d_v in resolved["jacobian_invariant_factors"]]
        num_f = len(inv_factors)
        max_d = max(inv_factors)

        if hp.hsp_precision_bits is not None:
            m_hsp = max(2, int(hp.hsp_precision_bits))
        elif max_d <= 1:
            m_hsp = 2
        elif (max_d & (max_d - 1)) == 0:
            # Exact dyadic group order -> log2(max_d) + 1 bits gives delta-function peaks!
            m_hsp = max(3, int(round(math.log2(max_d))) + 1)
        else:
            ideal_m = int(math.ceil(2.0 * math.log2(max_d))) + 1
            # Bound total simulation width cleanly while keeping continued-fraction resolution exact
            m_hsp = min(ideal_m, max(4, 12 // max(1, num_f)))

        jac_widths = [max(1, int(math.ceil(math.log2(max(2, d_v))))) for d_v in inv_factors]
        phase_tot = num_f * m_hsp
        tot_q = phase_tot + sum(jac_widths)
        qc = QuantumCircuit(tot_q, name=config.name)

        cur_jac = phase_tot
        for f_idx, (d_v, w_j) in enumerate(zip(inv_factors, jac_widths)):
            p_wires = list(range(f_idx * m_hsp, (f_idx + 1) * m_hsp))
            j_wires = list(range(cur_jac, cur_jac + w_j))
            cur_jac += w_j

            if d_v > 1:
                amps_j = np.zeros(1 << w_j, dtype=float)
                amps_j[:d_v] = 1.0 / math.sqrt(float(d_v))
                _append_big_endian_real_prep_qiskit(qc, j_wires, amps_j, name=f"JacFactor_{d_v}")

            for pw in p_wires:
                qc.h(pw)

            if d_v > 1:
                for b_idx in range(m_hsp):
                    power = 1 << (m_hsp - 1 - b_idx)
                    diag_c = [
                        cmath.exp(2j * math.pi * float((power * c_idx) % d_v) / float(d_v))
                        if c_idx < d_v
                        else (1.0 + 0.0j)
                        for c_idx in range(1 << w_j)
                    ]
                    _append_controlled_diagonal_big_endian_qiskit(qc, p_wires[b_idx], j_wires, diag_c)

            qc.append(QFTGate(m_hsp).inverse(), list(reversed(p_wires)))

        rescaling_factor = 1.0
        output_encoding = "jacobian_hsp_qpe"
        diagnostics["hsp_bits_per_factor"] = m_hsp
        diagnostics["num_jacobian_factors"] = num_f
        diagnostics["jacobian_invariant_factors"] = inv_factors
        data_qs: tuple[int, ...] = tuple(range(phase_tot))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(phase_tot, tot_q)))

    # ------------------------------------------------------------------
    # Method 2: frobenius_unitary_interferometer (Walsh-Pauli Frobenius [van Dam, Zoo #87])
    # ------------------------------------------------------------------
    elif method == "frobenius_unitary_interferometer":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("frobenius_unitary_interferometer requires an algebraic curve over GF(q).")
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        g_i = int(resolved["genus"])
        frob_angles = list(resolved["frobenius_angles"])

        n_coh, walsh_terms = frobenius_walsh_pauli_terms(frob_angles, extension_r=r_i)
        tot_q = 1 + n_coh
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        coh_w = list(range(1, tot_q))
        idx_w = coh_w[:-1]
        conj_w = coh_w[-1]

        qc.h(probe_w)
        if g_i >= 1:
            if len(idx_w) > 0:
                if (g_i & (g_i - 1)) == 0:
                    for iw in idx_w:
                        qc.h(iw)
                else:
                    amps_g = np.zeros(1 << len(idx_w), dtype=float)
                    amps_g[:g_i] = 1.0 / math.sqrt(float(g_i))
                    _append_big_endian_real_prep_qiskit(qc, idx_w, amps_g, name="CohIdxPrep")
            qc.h(conj_w)
            scale_expr: Any = (
                sym_theta
                if is_symbolic
                else (float(params.evaluation_angle) if params.evaluation_angle is not None else 1.0)
            )
            for rel_wires, coeff in walsh_terms:
                phys_wires = [coh_w[rw] for rw in rel_wires]
                _append_probe_controlled_pauli_z_phase_qiskit(
                    qc, probe_w, phys_wires, coeff * scale_expr, sym_cache
                )
        else:
            # Genus g = 0 rational curve: s_r == 0 identically -> controlled-Z on |+> gives <Z_probe> = 0!
            qc.h(conj_w)
            qc.cz(probe_w, conj_w)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        extra_offset = float(q_i**r_i + 1)
        rescaling_factor = float(2.0 * max(1, g_i) * (float(q_i) ** (0.5 * float(r_i)))) if g_i > 0 else 1.0
        output_encoding = "frobenius_trace_overlap"
        diagnostics["zero_toffoli_walsh_pauli"] = True
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 3: dqc1_frobenius_trace (One-Clean-Qubit DQC1 Trace [van Dam, Zoo #87])
    # ------------------------------------------------------------------
    elif method == "dqc1_frobenius_trace":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("dqc1_frobenius_trace requires an algebraic curve over GF(q).")
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        g_i = int(resolved["genus"])
        frob_angles = list(resolved["frobenius_angles"])

        if g_i == 0:
            qc = QuantumCircuit(2, name=config.name)
            qc.h(0)
            qc.h(1)
            qc.cz(0, 1)
            qc.h(0)
            tot_q = 2
        else:
            dim_coh = 2 * g_i
            m_coh = max(1, int(math.ceil(math.log2(dim_coh))))
            # Purify maximally mixed I_{2g} / (2g) on m_coh system + m_coh bath qubits with ZERO spectator leakage!
            tot_q = 1 + 2 * m_coh
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + m_coh))
            bath_w = list(range(1 + m_coh, tot_q))

            qc.h(probe_w)
            if dim_coh == (1 << m_coh):
                for j_b in range(m_coh):
                    qc.h(sys_w[j_b])
                    qc.cx(sys_w[j_b], bath_w[j_b])
            else:
                amps_sys = np.zeros(1 << m_coh, dtype=float)
                amps_sys[:dim_coh] = 1.0 / math.sqrt(float(dim_coh))
                _append_big_endian_real_prep_qiskit(qc, sys_w, amps_sys, name="DQC1CohPurify")
                for j_b in range(m_coh):
                    qc.cx(sys_w[j_b], bath_w[j_b])

            diag_frob: list[complex] = []
            for j_idx in range(1 << m_coh):
                if j_idx < 2 * g_i:
                    pair_i = j_idx // 2
                    sgn = 1.0 if (j_idx % 2 == 0) else -1.0
                    diag_frob.append(cmath.exp(1j * sgn * float(r_i) * float(frob_angles[pair_i])))
                else:
                    diag_frob.append(1.0 + 0.0j)
            _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, diag_frob)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

        extra_offset = float(q_i**r_i + 1)
        rescaling_factor = float(2.0 * max(1, g_i) * (float(q_i) ** (0.5 * float(r_i)))) if g_i > 0 else 1.0
        output_encoding = "frobenius_trace_overlap"
        diagnostics["dqc1_purified_cohomology"] = True
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 4: frobenius_eigenphase_qpe (Uncontrolled Frobenius QPE Spectrum [Zoo #87])
    # ------------------------------------------------------------------
    elif method == "frobenius_eigenphase_qpe":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("frobenius_eigenphase_qpe requires an algebraic curve over GF(q).")
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        g_i = int(resolved["genus"])
        frob_angles = list(resolved["frobenius_angles"])
        m_qpe = int(hp.qpe_ancillas) if hp.qpe_ancillas is not None else 6

        dim_coh = max(2, 2 * g_i)
        m_coh = max(1, int(math.ceil(math.log2(dim_coh))))
        tot_q = m_qpe + m_coh
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sys_w = list(range(m_qpe, tot_q))

        if g_i >= 1:
            amps_c = np.zeros(1 << m_coh, dtype=float)
            amps_c[: 2 * g_i] = 1.0 / math.sqrt(float(2 * g_i))
            _append_big_endian_real_prep_qiskit(qc, sys_w, amps_c, name="FrobQPEInit")
        for pw in pe_w:
            qc.h(pw)

        if g_i >= 1:
            for b_idx in range(m_qpe):
                power = 1 << (m_qpe - 1 - b_idx)
                diag_p: list[complex] = []
                for j_idx in range(1 << m_coh):
                    if j_idx < 2 * g_i:
                        pair_i = j_idx // 2
                        sgn = 1.0 if (j_idx % 2 == 0) else -1.0
                        diag_p.append(cmath.exp(1j * float(power) * sgn * float(r_i) * float(frob_angles[pair_i])))
                    else:
                        diag_p.append(1.0 + 0.0j)
                _append_controlled_diagonal_big_endian_qiskit(qc, pe_w[b_idx], sys_w, diag_p)
        else:
            # Genus 0: flip phase ±pi/2 so cos(angle) == 0 -> s_r = 0!
            qc.h(sys_w[0])
            for b_idx in range(m_qpe):
                power = 1 << (m_qpe - 1 - b_idx)
                ang_0 = 0.5 * math.pi * float(power)
                diag_0 = [cmath.exp(1j * ang_0), cmath.exp(-1j * ang_0)]
                _append_controlled_diagonal_big_endian_qiskit(qc, pe_w[b_idx], sys_w[:1], diag_0)

        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))
        extra_offset = float(q_i**r_i + 1)
        rescaling_factor = float(2.0 * max(1, g_i) * (float(q_i) ** (0.5 * float(r_i)))) if g_i > 0 else 1.0
        output_encoding = "frobenius_qpe_spectrum"
        diagnostics["qpe_ancillas"] = m_qpe
        data_qs = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w))

    # ------------------------------------------------------------------
    # Method 5: fermat_gauss_jacobi_sum (van Dam [Zoo #87] & van Dam-Seroussi [Zoo #109])
    # ------------------------------------------------------------------
    elif method == "fermat_gauss_jacobi_sum":
        p_i = int(resolved["field_p"])
        a_i = int(resolved["field_power_a"])
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        d_i = int(resolved["degree_d"])
        g_i = int(resolved["genus"])
        f_cfs = resolved.get("fermat_coeffs") or [1, 1, 1]
        if (q_i - 1) % d_i != 0:
            raise ValueError(
                f"fermat_gauss_jacobi_sum requires d={d_i} | (q-1)={q_i - 1}; use 'frobenius_unitary_interferometer' or 'kedlaya_jacobian_hsp'."
            )

        fj = evaluate_fermat_jacobi_zeta_exact(p_i, a_i, d_i, f_cfs)
        roots_c = [
            complex(re_v, im_v)
            for re_v, im_v in zip(fj["jacobi_frobenius_roots_real"], fj["jacobi_frobenius_roots_imag"])
        ]
        # Build genuine finite-field Gauss-sum / Jacobi-sum character-pair register |(a, b)> of size 2g = (d-1)(d-2)
        num_pairs = len(roots_c)  # == 2g
        m_pair = max(1, int(math.ceil(math.log2(max(2, num_pairs)))))
        tot_q = 1 + m_pair
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pair_w = list(range(1, tot_q))

        qc.h(probe_w)
        amps_p = np.zeros(1 << m_pair, dtype=float)
        amps_p[:num_pairs] = 1.0 / math.sqrt(float(num_pairs))
        _append_big_endian_real_prep_qiskit(qc, pair_w, amps_p, name="JacobiCharPairs")

        # Each character pair (a, b) accumulates exact van Dam-Seroussi Gauss-sum phase (alpha_{a,b} / sqrt(q))^r!
        sqrt_qr = float(q_i) ** (0.5 * float(r_i))
        diag_jac = [
            (roots_c[idx] ** r_i) / sqrt_qr if idx < num_pairs else (1.0 + 0.0j)
            for idx in range(1 << m_pair)
        ]
        _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, pair_w, diag_jac)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        extra_offset = float(q_i**r_i + 1)
        rescaling_factor = float(num_pairs * sqrt_qr)
        output_encoding = "frobenius_trace_overlap"
        diagnostics["gauss_sum_phases_rad"] = {str(k): v for k, v in fj["gauss_sum_phases_rad"].items()}
        diagnostics["num_jacobi_character_pairs"] = num_pairs
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 6: additive_character_point_count (Orthogonal Character Sum over GF(q))
    # ------------------------------------------------------------------
    elif method == "additive_character_point_count":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("additive_character_point_count requires an algebraic curve over GF(q).")
        p_i = int(resolved["field_p"])
        a_i = int(resolved["field_power_a"])
        r_i = int(resolved["extension_r"])
        gf = FiniteFieldGF.get(p_i, a_i * r_i)
        qr = gf.q
        if qr > 16:
            raise ValueError(
                f"Full 3-variable additive character table over GF({qr})^3 has {qr**3} entries; "
                f"use 'frobenius_unitary_interferometer' or 'kedlaya_jacobian_hsp' for q^r > 16."
            )

        # Evaluate affine f(x, y) over GF(q^r)^2 and points at infinity N_inf!
        fam = resolved["curve_family"]
        f_vals = [[0] * qr for _ in range(qr)]
        if fam == "hyperelliptic":
            hc = [gf.embed_int(c) for c in resolved["weierstrass_coeffs"]]
            for x_el in range(qr):
                rhs = 0
                xp = gf.one
                for c_idx in hc:
                    rhs = gf.add_tbl[rhs][gf.mul_tbl[c_idx][xp]]
                    xp = gf.mul_tbl[xp][x_el]
                for y_el in range(qr):
                    y2 = gf.mul_tbl[y_el][y_el]
                    f_vals[x_el][y_el] = gf.sub(y2, rhs)
        elif fam == "artin_schreier":
            m_as = int(resolved["artin_schreier_m"])
            c_as = gf.embed_int(int(resolved["artin_schreier_coeff"]))
            for x_el in range(qr):
                rhs = gf.mul_tbl[c_as][gf.pow(x_el, m_as)]
                for y_el in range(qr):
                    lhs = gf.sub(gf.pow(y_el, p_i), y_el)
                    f_vals[x_el][y_el] = gf.sub(lhs, rhs)
        else:
            terms = [(ix, iy, iz, gf.embed_int(c)) for (ix, iy, iz, c) in (resolved["plane_monomials"] or [])]
            for x_el in range(qr):
                for y_el in range(qr):
                    acc = 0
                    for ix, iy, _, c_el in terms:
                        t = gf.mul_tbl[c_el][gf.pow(x_el, ix)]
                        t = gf.mul_tbl[t][gf.pow(y_el, iy)]
                        acc = gf.add_tbl[acc][t]
                    f_vals[x_el][y_el] = acc

        aff_exact = sum(1 for x_el in range(qr) for y_el in range(qr) if f_vals[x_el][y_el] == 0)
        n_proj_exact = int(resolved["point_counts"][r_i - 1])
        pts_inf = n_proj_exact - aff_exact

        total_triples = qr**3
        m_trip = max(1, int(math.ceil(math.log2(max(2, total_triples)))))
        tot_q = 1 + m_trip
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        qc.h(probe_w)
        if total_triples == (1 << m_trip):
            for sw in sys_w:
                qc.h(sw)
        else:
            amps_t = np.zeros(1 << m_trip, dtype=float)
            amps_t[:total_triples] = 1.0 / math.sqrt(float(total_triples))
            _append_big_endian_real_prep_qiskit(qc, sys_w, amps_t, name="GF_Triples")

        diag_char: list[complex] = [1.0 + 0.0j] * (1 << m_trip)
        omega_p = cmath.exp(2j * math.pi / float(p_i))
        idx_t = 0
        for z_el in range(qr):
            for x_el in range(qr):
                for y_el in range(qr):
                    prod_zf = gf.mul_tbl[z_el][f_vals[x_el][y_el]]
                    tr_val = gf.trace_fp[prod_zf]
                    diag_char[idx_t] = omega_p**tr_val
                    idx_t += 1
        _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, diag_char)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        extra_offset = float(pts_inf)
        rescaling_factor = float(qr * qr)
        output_encoding = "affine_character_overlap"
        diagnostics["points_at_infinity"] = pts_inf
        diagnostics["affine_points_exact"] = aff_exact
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 7: point_counting_qae (Coherent Grover-QAE Point Counter [Zoo #18])
    # ------------------------------------------------------------------
    elif method == "point_counting_qae":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("point_counting_qae requires an algebraic curve over GF(q).")
        q_i = int(resolved["field_q"])
        r_i = int(resolved["extension_r"])
        qr = q_i**r_i
        n_r = int(resolved["point_counts"][r_i - 1])
        # Projective candidate space size M = q^{2r} + q^r + 1 (or max(n_r + 1, q^{2r} + q^r + 1))
        cand_size = max(n_r + 1, qr * qr + qr + 1)
        if cand_size > 256:
            raise ValueError(
                f"Explicit point_counting_qae domain size {cand_size} > 256; use 'kedlaya_jacobian_hsp' or 'frobenius_unitary_interferometer'."
            )
        n_cand = max(2, int(math.ceil(math.log2(cand_size))))
        m_qae = int(hp.qae_ancillas) if hp.qae_ancillas is not None else 4

        # Build state prep A on n_cand + 1 qubits (last qubit good_w == |0> marks the N_r projective solutions!)
        a_qc = QuantumCircuit(n_cand + 1, name="A_ZetaPts")
        amps_d = np.zeros(1 << n_cand, dtype=float)
        amps_d[:cand_size] = 1.0 / math.sqrt(float(cand_size))
        a_qc.compose(build_mottonen_prep_circuit(amps_d, name="ProjDomain"), qubits=list(range(n_cand)), inplace=True)
        a_qc.x(n_cand)
        angles_good = [math.pi if z < n_r else 0.0 for z in range(1 << n_cand)]
        a_qc.append(UCRYGate(angles_good), [n_cand] + list(range(n_cand)))

        q_iter = QuantumCircuit(n_cand + 1, name="Q_Zeta")
        q_iter.x(n_cand)
        q_iter.z(n_cand)
        q_iter.x(n_cand)
        q_iter.compose(a_qc.inverse(), inplace=True)
        all_a = list(range(n_cand + 1))
        q_iter.x(all_a)
        q_iter.append(ZGate().control(n_cand, annotated=False), all_a)
        q_iter.x(all_a)
        q_iter.global_phase += math.pi
        q_iter.compose(a_qc, inplace=True)

        tot_q = 1 + m_qae + (n_cand + 1)
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        a_wires = list(range(1 + m_qae, tot_q))

        qc.compose(a_qc, qubits=a_wires, inplace=True)
        if m_qae >= 3:
            ts_w = np.arange(1 << m_qae, dtype=float)
            w_taper = np.sin(math.pi * (ts_w + 0.5) / (1 << m_qae))
            w_taper = w_taper / np.linalg.norm(w_taper)
            qc.compose(build_mottonen_prep_circuit(w_taper, name="QAE_Sine"), qubits=pe_w, inplace=True)
        else:
            for w in pe_w:
                qc.h(w)

        if n_cand + 1 <= 6:
            from qiskit.quantum_info import Operator

            u_q_mat = Operator(q_iter).data
            for b_idx in range(m_qae):
                power = 1 << b_idx
                u_pow = np.linalg.matrix_power(u_q_mat, power)
                qc.append(UnitaryGate(u_pow, label=f"Q^{power}").control(1), [pe_w[b_idx]] + a_wires)
        else:
            c1_q = q_iter.to_gate(label="Q_Zeta").control(1)
            for b_idx in range(m_qae):
                for _ in range(1 << b_idx):
                    qc.append(c1_q, [pe_w[b_idx]] + a_wires)
        qc.append(QFTGate(m_qae).inverse(), pe_w)

        qc.x(probe_w)
        ro_angles = [
            2.0 * math.asin(min(1.0, abs(math.sin(math.pi * k_i / (1 << m_qae)))))
            for k_i in range(1 << m_qae)
        ]
        qc.append(UCRYGate(ro_angles), [probe_w] + pe_w)

        rescaling_factor = float(cand_size)
        output_encoding = "probability_p0"
        diagnostics["qae_phase_ancillas"] = m_qae
        diagnostics["candidate_domain_size"] = cand_size
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    # ------------------------------------------------------------------
    # Method 8: zeta_resolvent_lcu (Hasse-Weil L-Polynomial Q_C(T) Block-Encoding)
    # ------------------------------------------------------------------
    elif method == "zeta_resolvent_lcu":
        if zt in ("riemann_dirichlet", "ihara_graph"):
            raise ValueError("zeta_resolvent_lcu requires an algebraic curve over GF(q).")
        q_i = int(resolved["field_q"])
        weil_poly = list(resolved["weil_polynomial"])
        t_c = complex(resolved["zeta_variable_t"])

        terms_c = [complex(weil_poly[k]) * (t_c**k) for k in range(len(weil_poly))]
        mags = np.array([abs(v) for v in terms_c], dtype=float)
        l1_norm = float(np.sum(mags))
        n_lcu = max(1, int(math.ceil(math.log2(max(2, len(terms_c))))))
        tot_q = 1 + n_lcu
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        lcu_w = list(range(1, tot_q))

        qc.h(probe_w)
        amps_lcu = np.zeros(1 << n_lcu, dtype=float)
        amps_lcu[: len(mags)] = np.sqrt(mags / max(l1_norm, 1e-30))
        _append_big_endian_real_prep_qiskit(qc, lcu_w, amps_lcu, name="LPolyPREP")

        phases_lcu = [
            (terms_c[k] / mags[k]) if (k < len(terms_c) and mags[k] > 1e-15) else (1.0 + 0.0j)
            for k in range(1 << n_lcu)
        ]
        _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, lcu_w, phases_lcu)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = l1_norm
        output_encoding = "l_polynomial_lcu_overlap"
        diagnostics["lcu_one_norm"] = l1_norm
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 9: riemann_dirichlet_eta_lcu (Borwein Primon Riemann Zeta [van Dam, Zoo #87])
    # ------------------------------------------------------------------
    elif method == "riemann_dirichlet_eta_lcu":
        if zt != "riemann_dirichlet":
            raise ValueError("riemann_dirichlet_eta_lcu requires zeta_type='riemann_dirichlet'.")
        s_c = complex(resolved["s_param"])
        sigma = float(s_c.real)
        t_imag_default = float(s_c.imag)
        m_q = int(resolved["truncation_qubits"])
        n_terms = 1 << m_q

        weights = borwein_dirichlet_eta_weights(n_terms) if hp.use_borwein_acceleration else [1.0] * n_terms
        p_weights = np.array([weights[k] * ((k + 1) ** (-sigma)) for k in range(n_terms)], dtype=float)
        w_norm = float(np.sum(p_weights))
        amps_sigma = np.sqrt(p_weights / max(w_norm, 1e-30))

        tot_q = 1 + m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, tot_q))

        qc.h(probe_w)
        _append_big_endian_real_prep_qiskit(qc, sys_w, amps_sigma, name="BorweinSigmaPrep")

        # Alternating sign (-1)^k == Z on LSB qubit sys_w[-1]!
        qc.cz(probe_w, sys_w[-1])

        # Primon logarithmic Hamiltonian H_primon = diag(ln 1, ln 2, ..., ln 2^m)
        t_expr: Any = (
            sym_theta
            if is_symbolic
            else (float(params.evaluation_angle) if params.evaluation_angle is not None else t_imag_default)
        )
        if is_symbolic or abs(float(t_expr)) > 1e-15:
            if is_symbolic or m_q <= 5:
                # Exact Walsh-Hadamard Pauli-Z expansion of phi(k) = -ln(k + 1) for full symbolic / OpenQASM3 differentiability!
                neg_logs = [-math.log(float(k + 1)) for k in range(n_terms)]
                hat_phi = walsh_hadamard_1d(neg_logs)
                if abs(hat_phi[0]) > 1e-15:
                    # Relative phase exp(+i t * hat_phi[0]) on |1>_probe via P gate (or RZ + global phase if symbolic)
                    p0_expr = _sympy_to_qiskit_param(hat_phi[0] * t_expr, sym_cache)
                    qc.p(p0_expr, probe_w)
                for mask in range(1, n_terms):
                    coeff = hat_phi[mask]
                    if abs(coeff) < 1e-15:
                        continue
                    act_w = [sys_w[bit_k] for bit_k in range(m_q) if (mask >> (m_q - 1 - bit_k)) & 1]
                    _append_probe_controlled_pauli_z_phase_qiskit(qc, probe_w, act_w, coeff * t_expr, sym_cache)
            else:
                t_num = float(t_expr)
                diag_primon = [cmath.exp(-1j * t_num * math.log(float(k + 1))) for k in range(n_terms)]
                _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, diag_primon)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = w_norm
        output_encoding = "dirichlet_eta_overlap"
        diagnostics["borwein_accelerated"] = hp.use_borwein_acceleration
        diagnostics["truncation_terms"] = n_terms
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 10: ihara_graph_zeta_walk (Hashimoto Non-Backtracking Walk Interferometer)
    # ------------------------------------------------------------------
    elif method == "ihara_graph_zeta_walk":
        if zt != "ihara_graph":
            raise ValueError("ihara_graph_zeta_walk requires zeta_type='ihara_graph'.")
        r_i = int(resolved["extension_r"])
        ihara = evaluate_ihara_zeta_exact(
            int(resolved["num_vertices"]),
            resolved["graph_edges"],
            resolved["zeta_variable_t"],
            max_r=max(6, r_i),
        )
        b_mat = np.asarray(ihara["hashimoto_matrix"], dtype=float)
        b_pow = np.linalg.matrix_power(b_mat, r_i)
        dim_b = b_mat.shape[0]
        m_edge = max(1, int(math.ceil(math.log2(max(2, dim_b)))))

        # Polar / SVD sub-unitary block-encoding of B_G^r / ||B_G^r||_2 inside purified trace!
        s_vals = np.linalg.svd(b_pow, compute_uv=False)
        norm_b = max(1.0, float(np.max(s_vals)))
        # Diagonalize or embed B_G^r / norm_b via 1 dilation qubit: U_dil = [[M, sqrt(I - M M^T)], [sqrt(I - M^T M), -M^T]]
        pad_dim = 1 << m_edge
        m_pad = np.zeros((pad_dim, pad_dim), dtype=complex)
        m_pad[:dim_b, :dim_b] = b_pow / norm_b
        u_svd, sig_svd, vh_svd = np.linalg.svd(m_pad)
        sig_clip = np.clip(sig_svd, 0.0, 1.0)
        sin_diag = np.sqrt(np.maximum(0.0, 1.0 - sig_clip**2))
        top_right = u_svd @ np.diag(sin_diag) @ u_svd.conj().T
        bot_left = vh_svd.conj().T @ np.diag(sin_diag) @ vh_svd
        u_dil_big = np.block([[m_pad, top_right], [bot_left, -m_pad.conj().T]])

        # Layout: probe (0), dil_w (1), edge_sys (2..1+m_edge), edge_bath (2+m_edge..1+2*m_edge)
        tot_q = 2 + 2 * m_edge
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        dil_w = 1
        edge_sys = list(range(2, 2 + m_edge))
        edge_bath = list(range(2 + m_edge, tot_q))

        qc.h(probe_w)
        amps_e = np.zeros(pad_dim, dtype=float)
        amps_e[:dim_b] = 1.0 / math.sqrt(float(dim_b))
        _append_big_endian_real_prep_qiskit(qc, edge_sys, amps_e, name="DirEdgePurify")
        for j_b in range(m_edge):
            qc.cx(edge_sys[j_b], edge_bath[j_b])

        sub_wires_big = [dil_w] + edge_sys
        qc.append(UnitaryGate(u_dil_big, label="U_Hashimoto").control(1), [probe_w] + list(reversed(sub_wires_big)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(dim_b * norm_b)
        output_encoding = "ihara_trace_overlap"
        diagnostics["satisfies_graph_riemann_hypothesis"] = ihara["satisfies_graph_riemann_hypothesis"]
        diagnostics["directed_edges_2m"] = dim_b
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ())

    else:
        raise ValueError(f"Unhandled Zeta Functions synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_zeta_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_offset=extra_offset,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["constant_offset"] = float(extra_offset)
        diagnostics["output_encoding"] = output_encoding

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
            "zeta_type": zt,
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
