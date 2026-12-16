"""Native Qiskit synthesis engine for *Weight Enumerators* (`weight_enumerators`).

Implements 11 composable coding-theoretic, statistical-mechanical, number-theoretic, and
quantum error-correction synthesis strategies grounded in the Quantum Algorithm Zoo entry
and all cited and modern references:
1. ``knill_laflamme_pauli_network``: Canonical $\\mathsf{BQP}$-Complete Pauli-Rotation Network
   $G_m = \\exp(\\mp i \\frac{\\theta}{2} P_m)$ ($\\mathrm{diag}(A) = I_n, B = \\mathrm{lwtr}(A)$) with exact
   $(x^2 + y^2)^{n/2}$ promise scale & symbolic ``SymPy`` angle support [Knill & Laflamme (2001), Zoo #65].
2. ``qwgt_control_free_clifford``: Vacuum-Anchored Control-Free Clifford-Bias QWGT Interferometer
   running all code CNOTs, quadratic CZ/Z gates, and complex phases uncontrolled [Zoo #65, #45].
3. ``qwgt_clifford_interferometer``: Controlled $W_{\\mathrm{QWGT}} = V_{\\mathrm{bias}}^\\dagger U_B V_{\\mathrm{code}}$
   Interferometer for arbitrary rectangular $A \\in \\mathbb{F}_2^{m \\times n}$, $B \\in \\mathbb{F}_2^{n \\times n}$,
   and complex $(x, y) \\in \\mathbb{C}^2$ [Geraci (2008), Zoo #45; Knill & Laflamme (2001), Zoo #65].
4. ``dqc1_knill_laflamme_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) $\\mathbb{F}_2$ Rank-Factored
   ($A = X Y^T$) Bi-Kernel QWGT Trace $S([A; A^T], \\mathrm{lwtr}(A), x, y)$ on $r = \\mathrm{rank}(A)$ qubits [Zoo #65].
5. ``macwilliams_dual_interferometer``: MacWilliams Dual-Code Quantum Fourier Evaluator preparing
   $|\\mathcal{C}^\\perp\\rangle$ on $n - k$ generators with dual bias $(y - x, y + x)/\\sqrt{2}$ [Zoo #46].
6. ``geraci_van_bussel_cyclic_gauss``: Cyclotomic-Coset & van Dam–Seroussi Finite-Field Quantum
   Gauss-Sum Cyclic Code Evaluator in $\\mathrm{poly}(k \\log q)$ gates [Geraci & Van Bussel (2007), Zoo #46;
   Geraci & Lidar (2008), Zoo #47; van Dam & Seroussi (2002), Zoo #109].
7. ``graph_cycle_ising_enumerator``: Graph Cycle-Space / Cut-Space Vertex-Spin Interferometer
   compressing $|E|$ edge bits to $|V|$ vertex spins [Geraci (2008), Zoo #45; Lidar (2004), Zoo #67].
8. ``qae_weight_enumerator``: Coherent Tapered Quantum Amplitude Estimation (QAE) for Weight
   Enumerators & Fixed-Weight Codeword Counting $A_{w_0}$ [Brassard et al., Zoo #18; CH23, Zoo #471].
9. ``fourier_weight_spectrum_qpe``: Coherent Hamming-Weight Quantum Phase Estimation Spectrum
   Analyzer simultaneously sampling the full weight distribution $\\{A_0, \\dots, A_n\\}$.
10. ``parallel_swap_shor_laflamme``: $n$-Qubit Parallelized SWAP Test for Shor–Laflamme $A_w, B_w$
    & Rains Shadow $S_w$ Quantum Weight Enumerators [Shor & Laflamme (1997); Rains (1999); Shi et al. (2025)].
11. ``transversal_bell_shadow``: Ancilla-Free $2n$-Qubit Pure-Clifford Transversal Bell Test for
    Shor–Laflamme, Shadow & Quantum Distance Certification [Shi, Guo, Zhang & Zhao (2025)].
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

from tqg.algorithms.approximation_simulation.weight_enumerators.common import (
    build_code_projector_matrix_big,
    compute_exact_weight_enumerator_reference,
    evaluate_irreducible_cyclic_gauss_sums_exact,
    gf2_rank_factorization,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
    WeightEnumeratorHyperparams,
    WeightEnumeratorParams,
    estimate_weight_enumerator_complexity_profile,
    resolve_weight_enumerator_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry
from tqg.qec import QECStabilizerCode, _gf2_rref

ALGO_SLUG = "weight_enumerators"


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


def _append_big_endian_complex_prep_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    amps_big: np.ndarray,
    name: str = "Prep",
) -> None:
    vec = np.asarray(amps_big, dtype=complex)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-30)
    mags = np.abs(vec)
    prep_qc = build_mottonen_prep_circuit(mags, name=name)
    qc.compose(prep_qc, qubits=list(reversed(sys_wires)), inplace=True)
    if np.any(np.abs(np.imag(vec)) > 1e-14) or np.any(np.real(vec) < -1e-14):
        phases = [vec[i] / mags[i] if mags[i] > 1e-15 else (1.0 + 0.0j) for i in range(len(vec))]
        qc.append(DiagonalGate(phases), list(reversed(sys_wires)))


def _append_controlled_diagonal_big_endian_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    diag_big: Sequence[complex] | np.ndarray,
) -> None:
    ctrl_big = [probe_w] + list(sys_wires)
    full_big = [1.0 + 0.0j] * len(diag_big) + [complex(v) for v in diag_big]
    qc.append(DiagonalGate(full_big), list(reversed(ctrl_big)))


def _append_controlled_sub_unitary_diagonal_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    rot_wire: int,
    entries_big: Sequence[complex],
) -> None:
    ctrl_big = [probe_w] + list(sys_wires)
    n_s = len(entries_big)
    phases: list[complex] = [1.0 + 0.0j] * n_s
    angles: list[float] = [0.0] * n_s
    for c_val in entries_big:
        mag = min(1.0, abs(c_val))
        phases.append(c_val / mag if mag > 1e-15 else (1.0 + 0.0j))
        angles.append(2.0 * math.acos(max(0.0, mag)))
    qc.append(DiagonalGate(phases), list(reversed(ctrl_big)))
    qc.append(UCRYGate(angles), [rot_wire] + list(reversed(ctrl_big)))


def _append_controlled_pauli_rotation_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    u_col: np.ndarray,
    v_col: np.ndarray,
    theta_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Append probe-controlled Knill–Laflamme gate $G_m = \\exp(\\mp i \\frac{\\theta}{2} P_{u, v})$
    where $n_Y = \\sum_i u_i v_i$ is odd ($+\\theta$ when $n_Y \\equiv 1 \\pmod 4$, $-\\theta$ when $n_Y \\equiv 3 \\pmod 4$).
    """
    active: list[tuple[int, str]] = []
    n_y = 0
    for idx_q, (ui, vi) in enumerate(zip(u_col, v_col)):
        u_b, v_b = int(ui) & 1, int(vi) & 1
        if u_b == 0 and v_b == 1:
            active.append((sys_wires[idx_q], "X"))
        elif u_b == 1 and v_b == 0:
            active.append((sys_wires[idx_q], "Z"))
        elif u_b == 1 and v_b == 1:
            active.append((sys_wires[idx_q], "Y"))
            n_y += 1

    if not active:
        return

    sign_y = 1.0 if (n_y % 4 == 1) else -1.0
    half_ang = _sympy_to_qiskit_param(0.5 * sign_y * theta_expr, sym_cache)

    for qw, sym in active:
        if sym == "X":
            qc.h(qw)
        elif sym == "Y":
            qc.sdg(qw)
            qc.h(qw)

    target_q = active[-1][0]
    for qw, _ in active[:-1]:
        qc.cx(qw, target_q)

    # Exact phase-free controlled-RZ(sign_y * theta) = exp(-i * half_ang * Z) when probe_w == 1!
    qc.rz(half_ang, target_q)
    qc.cx(probe_w, target_q)
    qc.rz(-half_ang, target_q)
    qc.cx(probe_w, target_q)

    for qw, _ in reversed(active[:-1]):
        qc.cx(qw, target_q)

    for qw, sym in active:
        if sym == "X":
            qc.h(qw)
        elif sym == "Y":
            qc.h(qw)
            qc.s(qw)


def _append_stabilizer_copy_prep_qiskit(
    qc: QuantumCircuit,
    resolved: dict[str, Any],
    copy_wires: Sequence[int],
    ref_wires: Sequence[int],
) -> None:
    """Prepare one purified copy $|\\Psi_{\\mathcal{Q}}\\rangle$ on ``(copy_wires, ref_wires)`` such that
    $\\mathrm{Tr}_{\\text{ref}}(|\\Psi_{\\mathcal{Q}}\\rangle\\langle\\Psi_{\\mathcal{Q}}|) = P_{\\mathcal{Q}} / 2^k$.
    """
    if "qec_code" in resolved:
        qec_c: QECStabilizerCode = resolved["qec_code"]
        rref_hx, pivs = _gf2_rref(qec_c.hx)
        rx = len(pivs)
        rref_hx = rref_hx[:rx]
        lx = qec_c.lx
        if rx > 0 and lx.shape[0] > 0:
            lx_clean = (lx ^ ((lx[:, pivs] @ rref_hx) & 1)) & 1
        else:
            lx_clean = lx.copy()

        # 1. Entangle k reference qubits via L_X_clean (zero on pivot columns of H_X!)
        for r_i, rw in enumerate(ref_wires):
            qc.h(rw)
            for col in range(qec_c.num_physical_qubits):
                if lx_clean[r_i, col]:
                    qc.cx(rw, copy_wires[col])

        # 2. Prepare uniform superposition over rowspace(H_X) via RREF pivot Hadamards + CNOTs
        for idx_r, pc in enumerate(pivs):
            qc.h(copy_wires[pc])
            for col in range(qec_c.num_physical_qubits):
                if col != pc and rref_hx[idx_r, col]:
                    qc.cx(copy_wires[pc], copy_wires[col])
        return

    if "graph_edges" in resolved:
        for qw in copy_wires:
            qc.h(qw)
        for u, v in resolved["graph_edges"]:
            qc.cz(copy_wires[int(u)], copy_wires[int(v)])
        return

    # General Pauli stabilizer code (e.g., [[5, 1, 3]] Laflamme perfect code or [[3, 0, 2]] GHZ)
    proj, n_q, k_dim = build_code_projector_matrix_big(resolved)
    evals, evecs = np.linalg.eigh(proj)
    basis_cols = [evecs[:, idx] for idx in range(len(evals)) if evals[idx] > 0.5]
    k_log = len(ref_wires)
    if k_log == 0:
        psi_big = basis_cols[0]
        _append_big_endian_complex_prep_qiskit(qc, copy_wires, psi_big, name="StabPurePrep")
    else:
        dim_tot = 1 << (n_q + k_log)
        psi_pur = np.zeros(dim_tot, dtype=complex)
        for u_idx, col_vec in enumerate(basis_cols[:k_dim]):
            ref_vec = np.zeros(1 << k_log, dtype=complex)
            ref_vec[u_idx] = 1.0 / math.sqrt(k_dim)
            psi_pur += np.kron(col_vec, ref_vec)
        _append_big_endian_complex_prep_qiskit(
            qc, list(copy_wires) + list(ref_wires), psi_pur, name="StabMixedPurifiedPrep"
        )


def resolve_auto_weight_enumerator_method(
    params: WeightEnumeratorParams,
    hp: WeightEnumeratorHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]
    if fam == "irreducible_cyclic" or et == "cyclic_coset":
        return "geraci_van_bussel_cyclic_gauss"
    if fam.startswith("quantum") or et in ("shor_laflamme", "rains_shadow"):
        return "transversal_bell_shadow"
    if et == "knill_laflamme_dqc1":
        return "dqc1_knill_laflamme_trace"
    is_sym = (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0) or hp.symbolic_parameters
    xc, yc = complex(params.x_var), complex(params.y_var)
    both_real = abs(xc.imag) < 1e-12 and abs(yc.imag) < 1e-12
    if et == "knill_laflamme_bqp" and resolved.get("has_unit_diagonal") and (both_real or is_sym):
        return "knill_laflamme_pauli_network"
    if params.target_weight is not None:
        return "qae_weight_enumerator"
    if et == "dual_macwilliams":
        return "macwilliams_dual_interferometer"
    if fam == "graph_ising" and resolved.get("quadratic_matrix_b") is None:
        return "graph_cycle_ising_enumerator"
    if resolved.get("quadratic_matrix_b") is None and int(resolved.get("code_dimension_k", 0)) > (
        int(resolved.get("code_length_n", 1)) // 2 + 1
    ) and not is_sym:
        return "macwilliams_dual_interferometer"
    return "qwgt_control_free_clifford"


def compile_qiskit_weight_enumerators(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Weight Enumerators* (`weight_enumerators`)."""
    params = WeightEnumeratorParams.from_dict(config.parameters)
    hp = WeightEnumeratorHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_weight_enumerator_specification(
        params.code,
        enumerator_type=params.enumerator_type,
        parity_matrix_a=params.parity_matrix_a,
        generator_matrix_g=params.generator_matrix_g,
        quadratic_matrix_b=params.quadratic_matrix_b,
        graph=params.graph,
        stabilizers=params.stabilizers,
        field_q=params.field_q,
        extension_k=params.extension_k,
        index_n=params.index_n,
    )
    method = resolve_auto_weight_enumerator_method(params, hp, resolved)
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_weight_enumerator_resources

        n_ro = int(resolved.get("num_qubits", resolved.get("code_length_n", 100)))
        k_ro = int(resolved.get("num_logical_qubits", resolved.get("code_dimension_k", n_ro // 2)))
        rep = estimate_weight_enumerator_resources(
            code_length_n=n_ro,
            code_dimension_k=k_ro,
            field_q=int(resolved.get("field_q", params.field_q)),
            extension_k=int(resolved.get("extension_k", params.extension_k)),
            enumerator_type=et,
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

    is_symbolic = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    sym_theta: Any = (
        params.evaluation_angle
        if (isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else None)
    )

    xc, yc = complex(params.x_var), complex(params.y_var)
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "code_label": resolved["label"],
        "code_family": fam,
        "enumerator_type": et,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_weight_enumerator_complexity_profile(resolved, xc, yc, hp.error_budget),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_phase = 1.0 + 0.0j

    # ------------------------------------------------------------------
    # Method 1: knill_laflamme_pauli_network (BQP-Complete Pauli Network [Zoo #65])
    # ------------------------------------------------------------------
    if method == "knill_laflamme_pauli_network":
        a_mat = np.asarray(resolved["parity_matrix_a"], dtype=int) % 2
        n_c = int(a_mat.shape[1])
        if a_mat.shape[0] != n_c or not np.array_equal(np.diag(a_mat) % 2, np.ones(n_c, dtype=int)):
            raise ValueError(
                "knill_laflamme_pauli_network requires square parity_matrix_a with diag(A) == I [Knill & Laflamme, Zoo #65]; "
                "use 'qwgt_control_free_clifford' or 'qwgt_clifford_interferometer' for general parity matrices."
            )
        if not is_symbolic and (abs(xc.imag) > 1e-12 or abs(yc.imag) > 1e-12):
            raise ValueError(
                "knill_laflamme_pauli_network requires real (x_var, y_var) or symbolic evaluation_angle; "
                "use 'qwgt_control_free_clifford' for complex weights."
            )

        if is_symbolic:
            theta_val: Any = sym_theta
            norm_xy = 1.0
        else:
            xr, yr = float(xc.real), float(yc.real)
            norm_xy = math.hypot(xr, yr)
            if norm_xy < 1e-30:
                raise ValueError("(x_var, y_var) cannot both be zero.")
            if yr < 0.0:
                xr, yr = -xr, -yr
                if n_c % 2 == 1:
                    extra_phase = -1.0 + 0.0j
            theta_val = 2.0 * math.atan2(xr, yr)

        h0 = np.eye(n_c, dtype=int)
        h1 = a_mat
        tot_q = 1 + n_c
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_c))

        qc.h(probe_w)
        for m_step in range(n_c):
            _append_controlled_pauli_rotation_qiskit(
                qc, probe_w, sys_w, h0[:, m_step], h1[:, m_step], theta_val, sym_cache
            )
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(norm_xy**n_c)
        output_encoding = "hadamard_overlap"
        diagnostics["code_length_n"] = n_c
        diagnostics["code_dimension_k"] = int(resolved["code_dimension_k"])
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 2: dqc1_knill_laflamme_trace (One-Clean-Qubit DQC1 Trace [Zoo #65, Problem 4])
    # ------------------------------------------------------------------
    elif method == "dqc1_knill_laflamme_trace":
        if is_symbolic:
            raise ValueError("dqc1_knill_laflamme_trace requires numeric (x_var, y_var).")
        a_mat = np.asarray(resolved["parity_matrix_a"], dtype=int) % 2
        n_c = int(a_mat.shape[1])
        if a_mat.shape[0] != n_c or not np.array_equal(np.diag(a_mat) % 2, np.ones(n_c, dtype=int)):
            raise ValueError("dqc1_knill_laflamme_trace requires square parity_matrix_a with diag(A) == I.")
        xr, yr = float(xc.real), float(yc.real)
        norm_xy = math.hypot(xr, yr)
        if yr < 0.0:
            xr, yr = -xr, -yr
            if n_c % 2 == 1:
                extra_phase = -1.0 + 0.0j
        theta_f = 2.0 * math.atan2(xr, yr)

        x_fac, y_fac = gf2_rank_factorization(a_mat)
        r_rank = max(1, int(x_fac.shape[1]))
        h0_r = x_fac.T
        h1_r = y_fac.T

        tot_q = 1 + 2 * r_rank
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + r_rank))
        bath_w = list(range(1 + r_rank, 1 + 2 * r_rank))

        # Purify maximally mixed DQC1 register I_{2^r} / 2^r via r Bell pairs!
        for qs_i, qb_i in zip(sys_w, bath_w):
            qc.h(qs_i)
            qc.cx(qs_i, qb_i)

        qc.h(probe_w)
        for m_step in range(n_c):
            _append_controlled_pauli_rotation_qiskit(
                qc, probe_w, sys_w, h0_r[:, m_step], h1_r[:, m_step], theta_f, sym_cache
            )
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(norm_xy**n_c)
        output_encoding = "hadamard_overlap"
        diagnostics["code_length_n"] = n_c
        diagnostics["dqc1_compressed_rank_qubits"] = r_rank
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 3: qwgt_control_free_clifford (Vacuum-Anchored Control-Free Clifford QWGT)
    # ------------------------------------------------------------------
    elif method == "qwgt_control_free_clifford":
        g_mat = np.asarray(resolved["generator_matrix_g"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_g, piv_cols = _gf2_rref(g_mat)
        k_dim = len(piv_cols)
        rref_g = rref_g[:k_dim]
        b_mat = resolved.get("quadratic_matrix_b")

        tot_q = 1 + n_c
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_c))

        qc.h(probe_w)
        # 1. Controlled-H ONLY on the k pivot columns (|0^n> anchor stays |0^n> when probe == 0!)
        for pc in piv_cols:
            qc.ch(probe_w, sys_w[pc])

        # 2. Uncontrolled CNOT codeword fanout!
        for r_idx, pc in enumerate(piv_cols):
            for col in range(n_c):
                if col != pc and rref_g[r_idx, col]:
                    qc.cx(sys_w[pc], sys_w[col])

        # 3. Uncontrolled quadratic phase (-1)^{c^T B c} via Z and CZ!
        if b_mat is not None:
            b_arr = np.asarray(b_mat, dtype=int) % 2
            for i in range(n_c):
                if b_arr[i, i] % 2 == 1:
                    qc.z(sys_w[i])
                for j in range(i + 1, n_c):
                    if (b_arr[i, j] + b_arr[j, i]) % 2 == 1:
                        qc.cz(sys_w[i], sys_w[j])

        # 4. Bias projection M(x, y) on sys_w
        if is_symbolic:
            half_th = _sympy_to_qiskit_param(0.5 * sym_theta, sym_cache)
            for qw in sys_w:
                qc.ry(-half_th, qw)
                qc.cx(probe_w, qw)
                qc.ry(half_th, qw)
                qc.cx(probe_w, qw)
            norm_xy = 1.0
        else:
            norm_xy = math.sqrt(max(1e-30, abs(xc) ** 2 + abs(yc) ** 2))
            phi_y = cmath.phase(yc) if abs(yc) > 1e-15 else 0.0
            phi_x = cmath.phase(xc) if abs(xc) > 1e-15 else 0.0
            theta_b = 2.0 * math.atan2(abs(xc), abs(yc))
            if abs(n_c * phi_y) > 1e-15:
                qc.p(n_c * phi_y, probe_w)
            if abs(phi_x - phi_y) > 1e-15:
                for qw in sys_w:
                    qc.p(phi_x - phi_y, qw)  # Uncontrolled: P|0> = |0> on probe == 0!
            if abs(theta_b) > 1e-15:
                for qw in sys_w:
                    qc.cry(-theta_b, probe_w, qw)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float((2.0 ** (0.5 * k_dim)) * (norm_xy**n_c))
        output_encoding = "hadamard_overlap"
        diagnostics["control_free_code_and_quadratic"] = True
        diagnostics["code_length_n"] = n_c
        diagnostics["code_dimension_k"] = k_dim
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 4: qwgt_clifford_interferometer (Controlled W_QWGT Block [Zoo #45, #65])
    # ------------------------------------------------------------------
    elif method == "qwgt_clifford_interferometer":
        if is_symbolic:
            raise ValueError("qwgt_clifford_interferometer requires numeric weights; use 'qwgt_control_free_clifford' for symbolic IR.")
        g_mat = np.asarray(resolved["generator_matrix_g"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_g, piv_cols = _gf2_rref(g_mat)
        k_dim = len(piv_cols)
        rref_g = rref_g[:k_dim]
        b_mat = resolved.get("quadratic_matrix_b")

        norm_xy = math.sqrt(max(1e-30, abs(xc) ** 2 + abs(yc) ** 2))
        ty = yc / norm_xy
        tx = xc / norm_xy
        m_bias = np.array([[ty, tx], [-tx.conjugate(), ty.conjugate()]], dtype=complex)
        m_gate = UnitaryGate(m_bias, label="Bias1Q")

        # Build W_QWGT on n_c qubits (Qiskit little-endian wire n_c - 1 - col corresponds to big-endian bit col)
        w_qc = QuantumCircuit(n_c, name="W_QWGT")
        for pc in piv_cols:
            w_qc.h(n_c - 1 - pc)
        for r_idx, pc in enumerate(piv_cols):
            for col in range(n_c):
                if col != pc and rref_g[r_idx, col]:
                    w_qc.cx(n_c - 1 - pc, n_c - 1 - col)
        if b_mat is not None:
            b_arr = np.asarray(b_mat, dtype=int) % 2
            for i in range(n_c):
                if b_arr[i, i] % 2 == 1:
                    w_qc.z(n_c - 1 - i)
                for j in range(i + 1, n_c):
                    if (b_arr[i, j] + b_arr[j, i]) % 2 == 1:
                        w_qc.cz(n_c - 1 - i, n_c - 1 - j)
        for q_i in range(n_c):
            w_qc.append(m_gate, [q_i])

        tot_q = 1 + n_c
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_c))
        qc.h(probe_w)
        qc.append(w_qc.to_gate(label="W_QWGT").control(1), [probe_w] + list(reversed(sys_w)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float((2.0 ** (0.5 * k_dim)) * (norm_xy**n_c))
        output_encoding = "hadamard_overlap"
        diagnostics["code_length_n"] = n_c
        diagnostics["code_dimension_k"] = k_dim
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 5: macwilliams_dual_interferometer (MacWilliams Dual Fourier [Zoo #46])
    # ------------------------------------------------------------------
    elif method == "macwilliams_dual_interferometer":
        if is_symbolic:
            raise ValueError("macwilliams_dual_interferometer requires numeric weights.")
        if resolved.get("quadratic_matrix_b") is not None and et != "dual_macwilliams":
            raise ValueError("macwilliams_dual_interferometer applies to linear codes (B=0) or dual_macwilliams.")
        a_eff = np.asarray(resolved["effective_parity_matrix"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_a, piv_dual = _gf2_rref(a_eff)
        k_dual = len(piv_dual)
        rref_a = rref_a[:k_dual]
        k_primal = n_c - k_dual

        # If enumerator_type == 'dual_macwilliams', evaluate S_{C^\perp}(x, y) directly on C^\perp!
        # Otherwise, evaluate primal S_C(x, y) = 2^{k - n} S_{C^\perp}(y - x, y + x) via dual state |C^\perp>!
        if et == "dual_macwilliams":
            u_x, u_y = xc, yc
            mac_prefactor = 1.0
        else:
            u_x, u_y = yc - xc, yc + xc
            mac_prefactor = 2.0 ** (k_primal - n_c)

        norm_uv = math.sqrt(max(1e-30, abs(u_x) ** 2 + abs(u_y) ** 2))
        phi_vy = cmath.phase(u_y) if abs(u_y) > 1e-15 else 0.0
        phi_ux = cmath.phase(u_x) if abs(u_x) > 1e-15 else 0.0
        theta_uv = 2.0 * math.atan2(abs(u_x), abs(u_y))

        tot_q = 1 + n_c
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_c))

        qc.h(probe_w)
        for pc in piv_dual:
            qc.ch(probe_w, sys_w[pc])
        for r_idx, pc in enumerate(piv_dual):
            for col in range(n_c):
                if col != pc and rref_a[r_idx, col]:
                    qc.cx(sys_w[pc], sys_w[col])

        if abs(n_c * phi_vy) > 1e-15:
            qc.p(n_c * phi_vy, probe_w)
        if abs(phi_ux - phi_vy) > 1e-15:
            for qw in sys_w:
                qc.p(phi_ux - phi_vy, qw)
        if abs(theta_uv) > 1e-15:
            for qw in sys_w:
                qc.cry(-theta_uv, probe_w, qw)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(mac_prefactor * (2.0 ** (0.5 * k_dual)) * (norm_uv**n_c))
        output_encoding = "hadamard_overlap"
        diagnostics["dual_generators_used"] = k_dual
        diagnostics["primal_dimension_k"] = k_primal
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 6: geraci_van_bussel_cyclic_gauss (Cyclotomic Cosets + Gauss Sums [Zoo #46, #47, #109])
    # ------------------------------------------------------------------
    elif method == "geraci_van_bussel_cyclic_gauss":
        if fam != "irreducible_cyclic":
            raise ValueError("geraci_van_bussel_cyclic_gauss requires an irreducible_cyclic code specification.")
        q_v = int(resolved["field_q"])
        k_v = int(resolved["extension_k"])
        idx_n = int(resolved["index_n"])
        cyc_meta = evaluate_irreducible_cyclic_gauss_sums_exact(q_v, k_v, idx_n, x_var=xc, y_var=yc)
        d_ord = int(cyc_meta["character_order_d"])
        traces = cyc_meta["psi_traces_table"]
        p_char = next(f for f in range(2, q_v + 1) if q_v % f == 0)
        mult_ord = (q_v**k_v) - 1
        m_exp = max(1, int(math.ceil(math.log2(max(2, mult_ord)))))

        a_pow = int(params.gauss_character_power) % max(1, d_ord)
        if d_ord > 1 and a_pow == 0:
            a_pow = 1

        amps_f = np.zeros(1 << m_exp, dtype=float)
        amps_f[:mult_ord] = 1.0 / math.sqrt(mult_ord)
        phases_f: list[complex] = []
        for t_exp in range(1 << m_exp):
            if t_exp < mult_ord and d_ord > 1:
                ang_f = 2.0 * math.pi * ((a_pow * t_exp) / d_ord + traces[t_exp] / p_char)
                phases_f.append(cmath.exp(1j * ang_f))
            else:
                phases_f.append(1.0 + 0.0j)

        tot_q = 1 + m_exp
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_exp))
        _append_big_endian_complex_prep_qiskit(qc, sys_w, amps_f, name=f"GF_{q_v}_{k_v}_Unif")
        qc.h(probe_w)
        if d_ord > 1:
            _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, phases_f)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(mult_ord)
        output_encoding = "cyclic_gauss_coset"
        diagnostics["character_order_d"] = d_ord
        diagnostics["gauss_character_power"] = a_pow
        diagnostics["cyclotomic_cosets_count"] = int(cyc_meta["cyclotomic_cosets"]["num_cosets"])
        diagnostics["code_length_n"] = int(cyc_meta["code_length_n"])
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 7: graph_cycle_ising_enumerator (Vertex-Spin Cycle/Cut Duality [Zoo #45, #67])
    # ------------------------------------------------------------------
    elif method == "graph_cycle_ising_enumerator":
        if "edges" not in resolved:
            raise ValueError("graph_cycle_ising_enumerator requires a graph cycle-code specification ('edges').")
        n_v = int(resolved["num_vertices"])
        edges_g = resolved["edges"]
        m_edges = len(edges_g)
        w_same = yc + xc  # s_u * s_v == +1
        w_diff = yc - xc  # s_u * s_v == -1
        m_max = max(abs(w_same), abs(w_diff), 1e-30)
        unit_mod_edges = abs(abs(w_same) - abs(w_diff)) < 1e-12

        if unit_mod_edges and m_edges > 0:
            # Purely unitary edge phases (e.g., imaginary-temperature BQP Ising regime!):
            # Control-free vertex-spin cluster interferometer on ONLY 1 + |V| qubits!
            phi_same = cmath.phase(w_same)
            phi_diff = cmath.phase(w_diff)
            mean_phi = 0.5 * (phi_same + phi_diff)
            half_diff = 0.5 * (phi_same - phi_diff)  # w(s_u s_v) = m_max * exp(i * mean_phi) * exp(i * half_diff * s_u s_v)

            tot_q = 1 + n_v
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + n_v))

            qc.h(probe_w)
            for qw in sys_w:
                qc.ch(probe_w, qw)

            # Anchor correction: on |0^n_v>, every edge has s_u s_v = +1, so uncontrolled ZZ imparts exp(+i * m_edges * half_diff)!
            qc.p(m_edges * (mean_phi + half_diff), probe_w)
            for u_e, v_e in edges_g:
                qu, qv = sys_w[int(u_e)], sys_w[int(v_e)]
                qc.cx(qu, qv)
                qc.rz(-2.0 * half_diff, qv)  # RZ(-2*alpha) = exp(+i * alpha * Z)!
                qc.cx(qu, qv)

            for qw in sys_w:
                qc.ch(probe_w, qw)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            disc_list = list(sys_w)
        else:
            # General complex (x, y) via sub-unitary diagonal dilation on |V| vertex qubits + 1 rotation wire!
            dim_v = 1 << n_v
            entries_v: list[complex] = []
            for z in range(dim_v):
                prod_e = 1.0 + 0.0j
                for u_e, v_e in edges_g:
                    bu = (z >> (n_v - 1 - int(u_e))) & 1
                    bv = (z >> (n_v - 1 - int(v_e))) & 1
                    prod_e *= (w_same if bu == bv else w_diff) / m_max
                entries_v.append(prod_e)

            tot_q = 1 + n_v + 1
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + n_v))
            rot_w = 1 + n_v
            for qw in sys_w:
                qc.h(qw)
            qc.h(probe_w)
            _append_controlled_sub_unitary_diagonal_qiskit(qc, probe_w, sys_w, rot_w, entries_v)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            disc_list = list(sys_w) + [rot_w]

        rescaling_factor = float(m_max**m_edges)
        output_encoding = "hadamard_overlap"
        diagnostics["graph_vertices"] = n_v
        diagnostics["graph_edges_code_length"] = m_edges
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(disc_list if params.register_mode == "dqc1_probe" else disc_list[n_v:]))

    # ------------------------------------------------------------------
    # Method 8: qae_weight_enumerator (Coherent Tapered QAE [Zoo #18, #265, #471])
    # ------------------------------------------------------------------
    elif method == "qae_weight_enumerator":
        if abs(xc.imag) > 1e-12 or abs(yc.imag) > 1e-12 or float(xc.real) < 0.0 or float(yc.real) < 0.0:
            raise ValueError("qae_weight_enumerator requires real non-negative (x_var, y_var).")
        if resolved.get("quadratic_matrix_b") is not None:
            raise ValueError("qae_weight_enumerator targets non-negative weight enumerators (B=0) or target_weight counting.")

        g_mat = np.asarray(resolved["generator_matrix_g"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_g, piv_cols = _gf2_rref(g_mat)
        k_dim = len(piv_cols)
        rref_g = rref_g[:k_dim]
        m_qae = int(hp.qae_ancillas or 5)

        # Build A_WE on (code_wires: 0..n_c-1, good_w: n_c) where good_w == 0 marks success!
        a_qc = QuantumCircuit(n_c + 1, name="A_WeightEnum")
        for pc in piv_cols:
            a_qc.h(n_c - 1 - pc)
        for r_idx, pc in enumerate(piv_cols):
            for col in range(n_c):
                if col != pc and rref_g[r_idx, col]:
                    a_qc.cx(n_c - 1 - pc, n_c - 1 - col)

        a_qc.x(n_c)  # Initialize good_w to |1>; rotate by 2 * arcsin(sqrt(w(c))) toward |0>
        xr, yr = float(xc.real), float(yc.real)
        m_xy = max(xr, yr, 1e-30)
        angles_a: list[float] = []
        for z in range(1 << n_c):
            wt_z = z.bit_count()
            if params.target_weight is not None:
                prob_z = 1.0 if wt_z == int(params.target_weight) else 0.0
            else:
                prob_z = ((xr / m_xy) ** wt_z) * ((yr / m_xy) ** (n_c - wt_z))
            angles_a.append(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, prob_z)))))
        a_qc.append(UCRYGate(angles_a), [n_c] + list(range(n_c)))

        # Grover iterate Q = A S_0 A^\dagger S_\chi
        q_iter = QuantumCircuit(n_c + 1, name="Q_WE")
        q_iter.x(n_c)
        q_iter.z(n_c)
        q_iter.x(n_c)
        q_iter.compose(a_qc.inverse(), inplace=True)
        all_a = list(range(n_c + 1))
        q_iter.x(all_a)
        q_iter.append(ZGate().control(n_c, annotated=False), all_a)
        q_iter.x(all_a)
        q_iter.global_phase += math.pi
        q_iter.compose(a_qc, inplace=True)
        q_gate = q_iter.to_gate(label="Q_WE")

        tot_q = 1 + m_qae + (n_c + 1)
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        a_wires = list(range(1 + m_qae, tot_q))

        qc.compose(a_qc, qubits=a_wires, inplace=True)
        if m_qae >= 3:
            ts_w = np.arange(1 << m_qae, dtype=float)
            w_taper = np.sin(math.pi * (ts_w + 0.5) / (1 << m_qae))
            w_taper = w_taper / np.linalg.norm(w_taper)
            qc.compose(build_mottonen_prep_circuit(w_taper, name="QAE_SineWindow"), qubits=pe_w, inplace=True)
        else:
            for w in pe_w:
                qc.h(w)

        if n_c + 1 <= 5:
            from qiskit.quantum_info import Operator

            u_q_mat = Operator(q_iter).data
            for b_idx in range(m_qae):
                power = 1 << b_idx
                u_pow = np.linalg.matrix_power(u_q_mat, power)
                qc.append(UnitaryGate(u_pow, label=f"Q^{power}").control(1), [pe_w[b_idx]] + a_wires)
        else:
            c1_q = q_gate.control(1)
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

        rescaling_factor = float(1 << k_dim) if params.target_weight is not None else float((1 << k_dim) * (m_xy**n_c))
        output_encoding = "probability_p0"
        diagnostics["qae_phase_ancillas"] = m_qae
        diagnostics["qae_grover_queries"] = (1 << m_qae) - 1
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    # ------------------------------------------------------------------
    # Method 9: fourier_weight_spectrum_qpe (Coherent Hamming-Weight QPE Spectrum)
    # ------------------------------------------------------------------
    elif method == "fourier_weight_spectrum_qpe":
        g_mat = np.asarray(resolved["generator_matrix_g"], dtype=int) % 2
        n_c = int(resolved["code_length_n"])
        rref_g, piv_cols = _gf2_rref(g_mat)
        k_dim = len(piv_cols)
        rref_g = rref_g[:k_dim]

        m_wt = max(1, int(math.ceil(math.log2(n_c + 1))))
        tot_q = m_wt + n_c
        qc = QuantumCircuit(tot_q, name=config.name)
        wt_w = list(range(m_wt))  # Big-endian weight register: wt_w[0] = MSB, wt_w[-1] = LSB!
        code_w = list(range(m_wt, m_wt + n_c))

        for pc in piv_cols:
            qc.h(code_w[pc])
        for r_idx, pc in enumerate(piv_cols):
            for col in range(n_c):
                if col != pc and rref_g[r_idx, col]:
                    qc.cx(code_w[pc], code_w[col])

        for qw in wt_w:
            qc.h(qw)
        for b_idx in range(m_wt):
            power = 1 << (m_wt - 1 - b_idx)
            phi_b = 2.0 * math.pi * power / (1 << m_wt)
            for cq in code_w:
                qc.cp(phi_b, wt_w[b_idx], cq)

        qc.append(QFTGate(m_wt).inverse(), list(reversed(wt_w)))

        rescaling_factor = float(1 << k_dim)
        output_encoding = "weight_spectrum_qpe"
        diagnostics["weight_qpe_bits"] = m_wt
        diagnostics["code_length_n"] = n_c
        diagnostics["code_dimension_k"] = k_dim
        data_qs = tuple(wt_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(code_w))

    # ------------------------------------------------------------------
    # Method 10: parallel_swap_shor_laflamme (n-Qubit Parallelized SWAP Test [Shi et al. 2025])
    # ------------------------------------------------------------------
    elif method == "parallel_swap_shor_laflamme":
        if not fam.startswith("quantum"):
            raise ValueError("parallel_swap_shor_laflamme requires a quantum stabilizer/CSS code specification.")
        n_q = int(resolved["num_qubits"])
        k_log = int(resolved["num_logical_qubits"])

        # Layout: swap_w (0..n_q-1), copy_a (n_q..2n_q-1), ref_a, copy_b, ref_b
        swap_w = list(range(n_q))
        cur = n_q
        copy_a = list(range(cur, cur + n_q))
        cur += n_q
        ref_a = list(range(cur, cur + k_log))
        cur += k_log
        copy_b = list(range(cur, cur + n_q))
        cur += n_q
        ref_b = list(range(cur, cur + k_log))
        tot_q = cur + k_log

        qc = QuantumCircuit(tot_q, name=config.name)
        _append_stabilizer_copy_prep_qiskit(qc, resolved, copy_a, ref_a)
        _append_stabilizer_copy_prep_qiskit(qc, resolved, copy_b, ref_b)

        for j in range(n_q):
            qc.h(swap_w[j])
            qc.cswap(swap_w[j], copy_a[j], copy_b[j])
            qc.h(swap_w[j])

        rescaling_factor = float((1 << n_q) * (1 << k_log))
        output_encoding = "parallel_swap_shadow"
        diagnostics["num_code_qubits"] = n_q
        diagnostics["code_subspace_dim"] = 1 << k_log
        data_qs = tuple(swap_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(copy_a + ref_a + copy_b + ref_b))

    # ------------------------------------------------------------------
    # Method 11: transversal_bell_shadow (Ancilla-Free Pure-Clifford Bell Test [Shi et al. 2025])
    # ------------------------------------------------------------------
    elif method == "transversal_bell_shadow":
        if not fam.startswith("quantum"):
            raise ValueError("transversal_bell_shadow requires a quantum stabilizer/CSS code specification.")
        n_q = int(resolved["num_qubits"])
        k_log = int(resolved["num_logical_qubits"])

        # Layout: copy_a (0..n_q-1), copy_b (n_q..2n_q-1), ref_a, ref_b
        copy_a = list(range(n_q))
        copy_b = list(range(n_q, 2 * n_q))
        cur = 2 * n_q
        ref_a = list(range(cur, cur + k_log))
        cur += k_log
        ref_b = list(range(cur, cur + k_log))
        tot_q = cur + k_log

        qc = QuantumCircuit(tot_q, name=config.name)
        _append_stabilizer_copy_prep_qiskit(qc, resolved, copy_a, ref_a)
        _append_stabilizer_copy_prep_qiskit(qc, resolved, copy_b, ref_b)

        # Transversal Bell measurement basis: CNOT(A_j, B_j) + H(A_j) -> '11' == singlet |Psi^->!
        for j in range(n_q):
            qc.cx(copy_a[j], copy_b[j])
            qc.h(copy_a[j])

        rescaling_factor = float((1 << n_q) * (1 << k_log))
        output_encoding = "transversal_bell_shadow"
        diagnostics["num_code_qubits"] = n_q
        diagnostics["code_subspace_dim"] = 1 << k_log
        diagnostics["swap_ancilla_free"] = True
        data_qs = tuple(copy_a + copy_b)
        ancilla_contract = AncillaContract(discard_qubits=tuple(ref_a + ref_b))

    else:
        raise ValueError(f"Unhandled Weight Enumerators synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_weight_enumerator_reference(
                params,
                hp,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
                extra_phase=extra_phase,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding
        diagnostics["phase_factor_real"] = float(extra_phase.real)
        diagnostics["phase_factor_imag"] = float(extra_phase.imag)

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
            "enumerator_type": et,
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
