"""Native Qiskit synthesis engine for *Factoring* (`factoring`).

Implements 10 composable order-finding, short-DLP, safe-semiprime, multidimensional
Gaussian lattice, Grover-ECM, sublinear smooth-sieve, zero-Toffoli involution, and
$\\mathsf{DQC1}$ trace synthesis strategies grounded in the Quantum Algorithm Zoo entry and
primary literature:
1. ``shor_order_finding_qft``: Shor's $\\widetilde{\\mathcal{O}}(n^3)$ coherent modular exponentiation
   $|x\\rangle|a^x \\bmod N\\rangle$ + $\\mathrm{QFT}_{2^m}^\\dagger$ + continued-fraction order recovery
   [Shor, *FOCS* 1994 [Zoo #125]; *SIAM J. Comput.* 26, 1484 (1997) [Zoo #82]].
2. ``kitaev_eigenstate_order_qpe``: Kitaev single-harmonic multiplicative character QPE
   $U_a|\\chi_1\\rangle = e^{2\\pi i / r}|\\chi_1\\rangle$ with exact clean-ancilla uncomputation
   $|\\chi_1\\rangle \\mapsto |0\\rangle^{\\otimes n_w}$ [Shor [Zoo #82]; Kitaev (`quant-ph/9511026`)].
3. ``ekera_hastad_short_dlp_factoring``: Ekerå–Håstad & Gidney–Ekerå asymmetric $(m+\\ell, \\ell)$-bit
   short-DLP reduction $y \\equiv g^{(N+1)/2 - s_{\\mathrm{base}}} \\equiv g^d \\pmod N$ + 2D lattice CVP
   [Ekerå & Håstad [Zoo #384]; Gidney & Ekerå, *Quantum* 5:433 (2021) [Zoo #431]].
4. ``grosshans_safe_semiprime_single_query``: Grosshans–Lawson–Morain–Smith single-query compressed-QPE
   safe-semiprime factoring recovering $p + q = N + 1 - 4 r$ even for odd $r = p' q'$ [GLMS15 [Zoo #271]].
5. ``regev_multidimensional_gaussian_lattice``: Regev's $\\mathcal{O}(n^{3/2})$-gate $d$-dimensional
   Discrete-Gaussian $|\\mathbf{z}\\rangle|\\prod_{i=1}^d b_i^{z_i} \\bmod N\\rangle$ + $(\\mathrm{QFT}_D^\\dagger)^{\\otimes d}$
   + LLL dual-lattice relation recovery [Regev, `arXiv:2308.06572` (2024)].
6. ``grover_elliptic_curve_ecm``: Bernstein–Heninger–Lou–Valenta Grover-accelerated Elliptic Curve
   Factorization Method (`GEECM`) amplifying $B_1$-smooth Weierstrass curve seeds [BHLV17 [Zoo #366]].
7. ``bernstein_biasse_mosca_low_resource``: Bernstein–Biasse–Mosca sublinear-qubit Grover smooth-relation
   sieve + $\\mathbb{F}_2$ congruence-of-squares $X^2 \\equiv Y^2 \\pmod N$ [BBM17 [Zoo #386]].
8. ``compiled_modular_involution_qpe``: Zero-Toffoli elementary ``{X, H, RZ, CNOT}`` CNOT modular
   involution / dyadic Fourier order circuit [Vandersypen et al. (2001); Beauregard (2003)].
9. ``parker_plenio_dqc1_order_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) modular fixed-point trace
   evaluating $\\mathrm{Tr}(U_{a^\\ell \\bmod N}) - (2^{n_w} - N) = \\gcd(a^\\ell - 1, N)$ [Parker & Plenio (2000)].
10. ``griffiths_niu_semiclassical_residue_witness``: 2-qubit zero-Toffoli ``{H, X, Sdg, RZ, CNOT}``
    semiclassical modular residue phase interferometer with symbolic ``SymPy`` differentiation.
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

from tqg.algorithms.algebraic_number_theoretic.factoring.common import (
    bbm_smooth_relation_check,
    build_public_modular_multiplication_unitary,
    compute_exact_factoring_reference,
    ecm_smoothness_step_mod_n,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
    ALGO_SLUG,
    FactoringHyperparams,
    FactoringParams,
    estimate_factoring_complexity_profile,
    resolve_factoring_specification,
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


def _append_real_positive_prep_big_endian_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "GaussianPrep",
) -> None:
    vec = np.asarray(amps_big, dtype=float)
    vec = vec / max(1e-30, float(np.linalg.norm(vec)))
    prep_qc = build_mottonen_prep_circuit(np.abs(vec), name=name)
    qc.compose(prep_qc, qubits=list(reversed(wires)), inplace=True)


def _append_telescoped_qpe_powers_qiskit(
    qc: QuantumCircuit,
    pe_wires: Sequence[int],
    sys_wires: Sequence[int],
    unitary_big: np.ndarray,
    *,
    label: str = "U_mod",
) -> None:
    """Apply $\\prod_{b=0}^{m-1} \\mathrm{ctrl}_{\\text{pe}[b]}(U^{2^{m-1-b}})$ via exact Schur
    eigenbasis telescoping on big-endian ``sys_wires``!
    """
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
    """Complete normalized statevector ``col0`` into a unitary matrix $W$ with $W |0\\rangle = |\\text{col0}\\rangle$."""
    d = len(col0)
    v = np.asarray(col0, dtype=complex).reshape(d, 1)
    v = v / max(1e-30, float(np.linalg.norm(v)))
    # Build [v | I_d] and orthonormalize via modified Gram-Schmidt so column 0 is EXACTLY v!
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


def resolve_auto_factoring_method(
    params: FactoringParams,
    hp: FactoringHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    if is_sym:
        return "griffiths_niu_semiclassical_residue_witness"

    pt = str(resolved["problem_type"])
    if pt == "dqc1_gcd_trace_witness":
        if params.evaluation_angle is not None or "residue_witness" in str(resolved.get("label", "")):
            return "griffiths_niu_semiclassical_residue_witness"
        return "parker_plenio_dqc1_order_trace"
    if pt == "rsa_semiprime":
        return "ekera_hastad_short_dlp_factoring"
    if pt == "safe_semiprime":
        return "grosshans_safe_semiprime_single_query"
    if pt == "small_factor_ecm":
        return "grover_elliptic_curve_ecm"
    if pt == "multidimensional_lattice":
        return "regev_multidimensional_gaussian_lattice"

    if not resolved.get("parametric_only", False):
        n_v = int(resolved["integer_n"])
        a_v = int(resolved["base_a"])
        if math.gcd(a_v, n_v) == 1 and a_v != 1 and pow(a_v, 2, n_v) == 1:
            return "compiled_modular_involution_qpe"
    return "shor_order_finding_qft"


def compile_qiskit_factoring(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Factoring* (`factoring`)."""
    params = FactoringParams.from_dict(config.parameters)
    hp = FactoringHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_factoring_specification(
        params.instance,
        problem_type=params.problem_type,
        integer_n=params.integer_n,
        base_a=params.base_a,
        short_exponent_bits=params.short_exponent_bits,
        regev_roots=params.regev_roots,
        ecm_smooth_bound=params.ecm_smooth_bound,
        trial_exponent=params.trial_exponent,
    )
    method = resolve_auto_factoring_method(params, hp, resolved)
    fam = str(resolved["number_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only" or resolved.get("parametric_only", False):
        from tqg.resource_estimation import estimate_factoring_resources

        rep = estimate_factoring_resources(
            resolved,
            problem_type=pt,
            method=method,
            ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(min(rep.logical_data_qubits, rep.total_logical_qubits))),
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

    n_val = int(resolved["integer_n"])
    a_val = int(resolved["base_a"])
    if n_val > 256 and method not in ("griffiths_niu_semiclassical_residue_witness",):
        raise ValueError(
            f"Circuit-mode synthesis for N={n_val} exceeds dense modular simulation threshold (N <= 256); "
            f"use compilation_mode='resource_only' or analyze_factoring(...) for large moduli."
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

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "number_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "classical_prereduction_type": resolved["classical_prereduction_type"],
        "classical_trivial_factor": resolved["classical_trivial_factor"],
        "complexity_profile": estimate_factoring_complexity_profile(
            resolved, ekera_runs_tradeoff_s=hp.ekera_runs_tradeoff_s, error_budget=hp.error_budget
        ),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {"base_a": a_val}
    ancilla_contract = AncillaContract()

    # ------------------------------------------------------------------
    # Method 1: griffiths_niu_semiclassical_residue_witness (2-Qubit Zero-Toffoli)
    # ------------------------------------------------------------------
    if method == "griffiths_niu_semiclassical_residue_witness":
        trial_l = int(resolved.get("trial_exponent", 2))
        tot_q = 2
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, targ_w = 0, 1
        qc.x(targ_w)
        qc.h(probe_w)

        res_c = pow(a_val, max(1, trial_l), n_val)
        if has_angle:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            omega_eff = 2.0 * math.pi * float(max(1, res_c)) / float(n_val)
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, targ_w, omega_eff * th_expr, sym_cache)
            extra_meta["effective_frequency"] = omega_eff
        else:
            phi_res = 2.0 * math.pi * float((res_c - 1) % n_val) / float(n_val)
            _append_cphase_zero_toffoli_qiskit(qc, probe_w, targ_w, phi_res, sym_cache)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = 1.0
        output_encoding = "hadamard_overlap"
        data_qs: tuple[int, ...] = (0,) if params.register_mode != "full_register" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode != "full_register" else ())
        extra_meta["trial_exponent"] = trial_l

    # ------------------------------------------------------------------
    # Method 2: compiled_modular_involution_qpe (Zero-Toffoli {X, H, RZ, CNOT})
    # ------------------------------------------------------------------
    elif method == "compiled_modular_involution_qpe":
        if math.gcd(a_val, n_val) != 1:
            raise ValueError(f"compiled_modular_involution_qpe requires gcd(base_a={a_val}, N={n_val}) == 1.")
        is_involution = (a_val != 1 and pow(a_val, 2, n_val) == 1)
        if is_involution and not has_angle:
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else 3
            n_w = max(2, int(math.ceil(math.log2(max(2, n_val)))))
            tot_q = m_exp + n_w
            qc = QuantumCircuit(tot_q, name=config.name)
            pe_wires = list(range(m_exp))
            w_wires = list(range(m_exp, tot_q))
            # Initialize work register to |0...01> (big-endian LSB = w_wires[-1])
            qc.x(w_wires[-1])
            for w_p in pe_wires:
                qc.h(w_p)
            # Controlled involution |1> <-> |a_val> on LSB exponent wire pe_wires[-1] via pure CNOT fanout!
            diff_mask = 1 ^ a_val
            for b_i in range(n_w):
                if (diff_mask >> (n_w - 1 - b_i)) & 1:
                    qc.cx(pe_wires[-1], w_wires[b_i])
            _append_pure_gate_iqft_qiskit(qc, pe_wires, sym_cache)
            data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(w_wires) if params.register_mode != "full_register" else ()
            )
            extra_meta["involution_cnot_compiled"] = True
        else:
            op_info = build_public_modular_multiplication_unitary(n_val, a_val)
            r_pub = int(op_info["orbit_length"])
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else max(4, int(math.ceil(math.log2(max(4, 2 * r_pub * r_pub)))))
            m_exp = min(m_exp, 8)
            qc = QuantumCircuit(m_exp, name=config.name)
            pe_wires = list(range(m_exp))
            th_scale: Any = (sym_theta if is_symbolic else float(params.evaluation_angle)) if has_angle else 1.0
            for j_idx in range(m_exp):
                qc.h(pe_wires[j_idx])
                power = 1 << (m_exp - 1 - j_idx)
                ang_j = _sympy_to_qiskit_param((2.0 * math.pi * float(power % r_pub) / float(r_pub)) * th_scale, sym_cache)
                qc.rz(ang_j, pe_wires[j_idx])
            _append_pure_gate_iqft_qiskit(qc, pe_wires, sym_cache)
            data_qs = tuple(pe_wires)
            ancilla_contract = AncillaContract()
            extra_meta["involution_cnot_compiled"] = False

        rescaling_factor = float(n_val)
        output_encoding = "shor_qpe_convergents"
        extra_meta["qpe_bits"] = m_exp

    # ------------------------------------------------------------------
    # Method 3: shor_order_finding_qft (Shor [82, 125] Canonical Coherent Modular QFT)
    # ------------------------------------------------------------------
    elif method == "shor_order_finding_qft":
        if math.gcd(a_val, n_val) != 1:
            # Lucky gcd(a, N) > 1 pre-check: encode trivial factor bitstring directly on n_b qubits!
            g_lucky = math.gcd(a_val, n_val)
            q_f = max(2, int(n_val.bit_length()))
            qc = QuantumCircuit(q_f, name=config.name)
            for b_i in range(q_f):
                if (g_lucky >> (q_f - 1 - b_i)) & 1:
                    qc.x(b_i)
            rescaling_factor = 1.0
            output_encoding = "direct_factor_bitstring"
            data_qs = tuple(range(q_f))
            ancilla_contract = AncillaContract()
        else:
            op_info = build_public_modular_multiplication_unitary(n_val, a_val)
            n_w = int(op_info["num_work_qubits"])
            def_m = 6 if n_val <= 16 else 7
            m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else def_m
            tot_q = m_exp + n_w
            qc = QuantumCircuit(tot_q, name=config.name)
            pe_wires = list(range(m_exp))
            w_wires = list(range(m_exp, tot_q))

            qc.x(w_wires[-1])  # |1> in big-endian work register
            for w_p in pe_wires:
                qc.h(w_p)
            _append_telescoped_qpe_powers_qiskit(qc, pe_wires, w_wires, op_info["u_c"], label=f"U_a{a_val}")
            qc.append(QFTGate(m_exp).inverse(), list(reversed(pe_wires)))

            rescaling_factor = float(n_val)
            output_encoding = "shor_qpe_convergents"
            data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(w_wires) if params.register_mode != "full_register" else ()
            )
            extra_meta["qpe_bits"] = m_exp
            extra_meta["work_qubits"] = n_w

    # ------------------------------------------------------------------
    # Method 4: kitaev_eigenstate_order_qpe (Kitaev Clean-Ancilla Character QPE)
    # ------------------------------------------------------------------
    elif method == "kitaev_eigenstate_order_qpe":
        op_info = build_public_modular_multiplication_unitary(n_val, a_val)
        n_w = int(op_info["num_work_qubits"])
        dim_w = int(op_info["dim_work"])
        orbit = op_info["orbit_from_one"]
        r_orb = len(orbit)
        m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else (6 if n_val <= 21 else 7)
        tot_q = m_exp + n_w
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_wires = list(range(m_exp))
        w_wires = list(range(m_exp, tot_q))

        # Build fundamental character |chi_1> = (1/sqrt(r)) sum_{t=0}^{r-1} exp(-2pi i t / r) |a^t mod N>
        # from the PUBLIC orbit of |1> under U_a, so U_a |chi_1> = exp(+2pi i / r) |chi_1>!
        chi_vec = np.zeros(dim_w, dtype=complex)
        for t_idx, y_orb in enumerate(orbit):
            chi_vec[int(y_orb)] = np.exp(-2j * math.pi * float(t_idx) / float(r_orb)) / math.sqrt(float(r_orb))
        w_prep = _complete_column_to_unitary(chi_vec)
        rev_work = list(reversed(w_wires))

        for w_p in pe_wires:
            qc.h(w_p)
        qc.append(UnitaryGate(w_prep, label="KitaevCharPrep"), rev_work)
        _append_telescoped_qpe_powers_qiskit(qc, pe_wires, w_wires, op_info["u_c"], label=f"U_a{a_val}")
        qc.append(UnitaryGate(w_prep.conj().T, label="KitaevCharUncomp"), rev_work)
        qc.append(QFTGate(m_exp).inverse(), list(reversed(pe_wires)))

        rescaling_factor = float(n_val)
        output_encoding = "shor_qpe_convergents"
        data_qs = tuple(pe_wires)
        ancilla_contract = AncillaContract(ancilla_qubits=tuple(w_wires))
        extra_meta["qpe_bits"] = m_exp
        extra_meta["work_qubits"] = n_w

    # ------------------------------------------------------------------
    # Method 5: ekera_hastad_short_dlp_factoring (Ekera-Hastad [384] & Gidney-Ekera [431])
    # ------------------------------------------------------------------
    elif method == "ekera_hastad_short_dlp_factoring":
        if resolved.get("ekera_target_y") is None:
            raise ValueError("ekera_hastad_short_dlp_factoring requires an odd composite N with coprime base_a.")
        y_targ = int(resolved["ekera_target_y"])
        s_base = int(resolved["ekera_s_base"])
        m_sh = int(resolved["short_exponent_bits"])
        l_bl = max(2, int(math.ceil(m_sh / float(max(1, hp.ekera_runs_tradeoff_s)))))
        m1 = m_sh + l_bl
        m2 = l_bl
        op_g = build_public_modular_multiplication_unitary(n_val, a_val)
        op_y = build_public_modular_multiplication_unitary(n_val, y_targ, num_work_qubits=op_g["num_work_qubits"])
        n_w = int(op_g["num_work_qubits"])

        tot_q = m1 + m2 + n_w
        qc = QuantumCircuit(tot_q, name=config.name)
        e1_wires = list(range(m1))
        e2_wires = list(range(m1, m1 + m2))
        w_wires = list(range(m1 + m2, tot_q))

        qc.x(w_wires[-1])
        for w_p in e1_wires + e2_wires:
            qc.h(w_p)
        _append_telescoped_qpe_powers_qiskit(qc, e1_wires, w_wires, op_g["u_c"], label="U_g")
        _append_telescoped_qpe_powers_qiskit(qc, e2_wires, w_wires, op_y["u_c"], label="U_y")
        qc.append(QFTGate(m1).inverse(), list(reversed(e1_wires)))
        qc.append(QFTGate(m2).inverse(), list(reversed(e2_wires)))

        rescaling_factor = float(n_val)
        output_encoding = "ekera_hastad_asymmetric_qft"
        data_qs = tuple(e1_wires + e2_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(w_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "ekera_m1_bits": m1,
                "ekera_m2_bits": m2,
                "short_exponent_bits": m_sh,
                "ekera_s_base": s_base,
                "ekera_target_y": y_targ,
            }
        )

    # ------------------------------------------------------------------
    # Method 6: grosshans_safe_semiprime_single_query (Grosshans et al. [271])
    # ------------------------------------------------------------------
    elif method == "grosshans_safe_semiprime_single_query":
        op_info = build_public_modular_multiplication_unitary(n_val, a_val)
        n_w = int(op_info["num_work_qubits"])
        n_bits = int(resolved["bit_length_n"])
        # Compressed single-query exponent width (~n/2 + 2 bits vs Shor's 2n bits!)
        m_exp = int(hp.exponent_qubits) if hp.exponent_qubits is not None else max(5, (n_bits // 2) + 3)
        tot_q = m_exp + n_w
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_wires = list(range(m_exp))
        w_wires = list(range(m_exp, tot_q))

        qc.x(w_wires[-1])
        for w_p in pe_wires:
            qc.h(w_p)
        _append_telescoped_qpe_powers_qiskit(qc, pe_wires, w_wires, op_info["u_c"], label=f"U_safe_{a_val}")
        qc.append(QFTGate(m_exp).inverse(), list(reversed(pe_wires)))

        rescaling_factor = float(n_val)
        output_encoding = "grosshans_safe_semiprime_qpe"
        data_qs = tuple(pe_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(w_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta["qpe_bits"] = m_exp
        extra_meta["work_qubits"] = n_w

    # ------------------------------------------------------------------
    # Method 7: regev_multidimensional_gaussian_lattice (Regev arXiv:2308.06572)
    # ------------------------------------------------------------------
    elif method == "regev_multidimensional_gaussian_lattice":
        regev_a = list(resolved["regev_roots"])
        regev_b = list(resolved["regev_bases"])
        if len(regev_a) < 2:
            raise ValueError("regev_multidimensional_gaussian_lattice requires at least 2 coprime bases.")
        d_dim = min(len(regev_a), 3)
        regev_a = regev_a[:d_dim]
        regev_b = regev_b[:d_dim]
        q_grid = int(hp.regev_grid_qubits)
        D_size = 1 << q_grid
        R_width = float(hp.regev_gaussian_width) if hp.regev_gaussian_width is not None else (0.38 * float(D_size))

        n_w = max(2, int(math.ceil(math.log2(max(2, n_val)))))
        tot_q = d_dim * q_grid + n_w
        qc = QuantumCircuit(tot_q, name=config.name)
        coord_regs = [list(range(i * q_grid, (i + 1) * q_grid)) for i in range(d_dim)]
        w_wires = list(range(d_dim * q_grid, tot_q))

        # 1D Discrete Gaussian envelope centered at (D - 1) / 2 on each coordinate register
        z_grid = np.arange(D_size, dtype=float) - 0.5 * float(D_size - 1)
        gauss_1d = np.exp(-math.pi * (z_grid ** 2) / max(1e-6, R_width ** 2))
        gauss_1d = gauss_1d / np.linalg.norm(gauss_1d)

        qc.x(w_wires[-1])
        for i_c in range(d_dim):
            _append_real_positive_prep_big_endian_qiskit(qc, coord_regs[i_c], gauss_1d, name=f"RegevGauss_{i_c}")
            op_bi = build_public_modular_multiplication_unitary(n_val, regev_b[i_c], num_work_qubits=n_w)
            _append_telescoped_qpe_powers_qiskit(qc, coord_regs[i_c], w_wires, op_bi["u_c"], label=f"U_b{i_c}")
            qc.append(QFTGate(q_grid).inverse(), list(reversed(coord_regs[i_c])))

        all_coord_wires = [w for reg in coord_regs for w in reg]
        rescaling_factor = float(n_val)
        output_encoding = "regev_multidimensional_qft"
        data_qs = tuple(all_coord_wires) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(w_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "regev_dimension_d": d_dim,
                "regev_grid_qubits": q_grid,
                "regev_roots": regev_a,
                "regev_bases": regev_b,
            }
        )

    # ------------------------------------------------------------------
    # Method 8: grover_elliptic_curve_ecm (Bernstein et al. [366] GEECM)
    # ------------------------------------------------------------------
    elif method == "grover_elliptic_curve_ecm":
        q_c = int(hp.ecm_curve_qubits)
        num_curves = 1 << q_c
        b1_bound = int(resolved["ecm_smooth_bound"])
        # Public smoothness indicator across curve seeds k in {0, ..., 2^{q_c} - 1}:
        good_seeds = [
            k_seed
            for k_seed in range(num_curves)
            if ecm_smoothness_step_mod_n(n_val, k_seed, smooth_bound_b1=b1_bound) is not None
        ]
        qc = QuantumCircuit(q_c, name=config.name)
        seed_wires = list(range(q_c))
        for w_s in seed_wires:
            qc.h(w_s)

        if 0 < len(good_seeds) < num_curves:
            n_grover = max(1, int(round((math.pi / 4.0) * math.sqrt(float(num_curves) / float(len(good_seeds))) - 0.5)))
            oracle_diag = [-1.0 + 0.0j if k_s in good_seeds else 1.0 + 0.0j for k_s in range(num_curves)]
            diff_diag = [1.0 + 0.0j] + [-1.0 + 0.0j] * (num_curves - 1)
            rev_seeds = list(reversed(seed_wires))
            for _ in range(n_grover):
                qc.append(DiagonalGate(oracle_diag), rev_seeds)
                for w_s in seed_wires:
                    qc.h(w_s)
                qc.append(DiagonalGate(diff_diag), rev_seeds)
                for w_s in seed_wires:
                    qc.h(w_s)
        else:
            n_grover = 0

        rescaling_factor = float(n_val)
        output_encoding = "grover_ecm_seed"
        data_qs = tuple(seed_wires)
        ancilla_contract = AncillaContract()
        extra_meta.update(
            {
                "ecm_curve_qubits": q_c,
                "ecm_smooth_bound": b1_bound,
                "ecm_grover_iterations": n_grover,
                "ecm_smooth_seed_count": len(good_seeds),
            }
        )

    # ------------------------------------------------------------------
    # Method 9: bernstein_biasse_mosca_low_resource (BBM [386] Sublinear-Qubit Smooth Sieve)
    # ------------------------------------------------------------------
    elif method == "bernstein_biasse_mosca_low_resource":
        q_s = int(hp.sieve_qubits)
        num_cands = 1 << q_s
        u_start = math.isqrt(n_val) + 1
        factor_base = (2, 3, 5, 7)
        smooth_indices: list[int] = []
        for idx_u in range(num_cands):
            u_val = u_start + idx_u
            if math.gcd(u_val, n_val) == 1 and (u_val * u_val) % n_val > 1:
                ok_s, _ = bbm_smooth_relation_check(n_val, u_val, factor_base)
                if ok_s:
                    smooth_indices.append(idx_u)

        qc = QuantumCircuit(q_s, name=config.name)
        s_wires = list(range(q_s))
        for w_s in s_wires:
            qc.h(w_s)

        if 0 < len(smooth_indices) < num_cands:
            n_grover = max(1, int(round((math.pi / 4.0) * math.sqrt(float(num_cands) / float(len(smooth_indices))) - 0.5)))
            oracle_diag = [-1.0 + 0.0j if idx_u in smooth_indices else 1.0 + 0.0j for idx_u in range(num_cands)]
            diff_diag = [1.0 + 0.0j] + [-1.0 + 0.0j] * (num_cands - 1)
            rev_s = list(reversed(s_wires))
            for _ in range(n_grover):
                qc.append(DiagonalGate(oracle_diag), rev_s)
                for w_s in s_wires:
                    qc.h(w_s)
                qc.append(DiagonalGate(diff_diag), rev_s)
                for w_s in s_wires:
                    qc.h(w_s)
        else:
            n_grover = 0

        rescaling_factor = float(n_val)
        output_encoding = "bbm_smooth_sieve"
        data_qs = tuple(s_wires)
        ancilla_contract = AncillaContract()
        extra_meta.update(
            {
                "sieve_qubits": q_s,
                "sieve_u_start": u_start,
                "sieve_factor_base": list(factor_base),
                "sieve_grover_iterations": n_grover,
            }
        )

    # ------------------------------------------------------------------
    # Method 10: parker_plenio_dqc1_order_trace (One-Clean-Qubit DQC1 GCD Trace)
    # ------------------------------------------------------------------
    elif method == "parker_plenio_dqc1_order_trace":
        trial_l = int(resolved.get("trial_exponent", 2))
        c_mult = pow(a_val, max(1, trial_l), n_val)
        op_c = build_public_modular_multiplication_unitary(n_val, c_mult)
        n_w = int(op_c["num_work_qubits"])
        dim_w = int(op_c["dim_work"])

        tot_q = 1 + 2 * n_w
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_wires = list(range(1, 1 + n_w))
        pur_wires = list(range(1 + n_w, tot_q))

        # Prepare maximally mixed I / 2^{n_w} on sys_wires via Bell purification with pur_wires
        for w_s, w_p in zip(sys_wires, pur_wires):
            qc.h(w_s)
            qc.cx(w_s, w_p)

        qc.h(probe_w)
        _append_telescoped_qpe_powers_qiskit(qc, [probe_w], sys_wires, op_c["u_c"], label=f"U_c{c_mult}")
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(dim_w)
        output_encoding = "dqc1_gcd_trace"
        data_qs = (0,) if params.register_mode != "full_register" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(sys_wires + pur_wires) if params.register_mode != "full_register" else ()
        )
        extra_meta.update(
            {
                "trial_exponent": trial_l,
                "work_qubits": n_w,
                "dqc1_pad_offset": float(dim_w - n_val),
            }
        )

    else:
        raise ValueError(f"Unhandled Factoring synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_factoring_reference(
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
