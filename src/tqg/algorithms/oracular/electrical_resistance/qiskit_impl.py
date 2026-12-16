"""Native Qiskit synthesis engine for *Electrical Resistance* (`electrical_resistance`).

Implements 10 composable quantum-walk, sparse-linear-system, QSVT, span-program,
Fourier-Cayley, Kron-reduction, and DQC1 synthesis strategies grounded in the Quantum
Algorithm Zoo entry and its foundational references:
1. ``wang_quantum_walk_kernel``: Wang's Augmented-Hyperedge Szegedy Quantum Walk
   $U_{\\mathrm{Wang}} = (I - 2 A A^\\dagger)(2 B B^\\dagger - I)$ with sine-tapered QPE kernel
   overlap estimation [Wang, *QIC* 17, 987–1026 (2017), `arXiv:1311.1851` [Zoo #210]].
2. ``ito_jeffery_span_program``: Ito & Jeffery's Weighted Adjacency-Oracle Approximate Span
   Program $U(\\mathcal{P}^\\beta, G) = R_{\\ker \\tilde{A}_{\\beta, K_n}} R_{H(G)}$ certifying both
   $st$-connectivity and witness size $w_+(G) = \\frac{1}{2}R_{s,t}(G)$ [Ito & Jeffery (2019) [Zoo #280]; Belovs (2013)].
3. ``hhl_laplacian_pseudoinverse``: Wang–HHL Sparse Graph-Laplacian Pseudoinverse Solver
   $L_G \\mathbf{v} = \\mathbf{i}_{\\mathrm{ext}}$ with clean uncomputed clock ancillas [Wang [Zoo #210]; HHL09 [Zoo #104]].
4. ``qsvt_laplacian_resolvent``: Exponentially Convergent $\\mathcal{O}(\\kappa \\log(1/\\epsilon))$
   Polynomial Laplacian Pseudoinverse Block-Encoding Interferometer for `effective_resistance`,
   `dissipated_power`, signed `node_voltage`, and signed `edge_current` [CKS17 [Zoo #263]; GSLW19 [Zoo #433]].
5. ``electrical_flow_state_tomography``: Coherent Minimum-Energy Thomson Electrical Flow State
   $|\\theta\\rangle \\propto \\sum_{e \\in E} \\sqrt{r_e}\\, i_e |e\\rangle$ sampling Joule power & leverage scores [Wang [Zoo #210]; Apers & Piddock (2022)].
6. ``heat_kernel_integrated_propagator``: Schwinger Integrated Heat-Kernel Resolvent & Symbolic
   ``SymPy`` Differentiable Pauli Laplacian Propagator $\\langle \\psi | e^{-i \\theta L_G} | \\psi \\rangle$.
7. ``cayley_hypercube_fourier_circuit``: Zero-Toffoli Walsh–Hadamard $H^{\\otimes q}$ Quantum
   Fourier Diagonalizer for $N = 2^q$ Hypercubes $Q_q$ and $\\mathbb{Z}_2^q$ Cayley Resistor Networks.
8. ``series_parallel_star_mesh_reducer``: Kron Schur-Complement 2-Terminal Compressed Toffoli-Free
   Interferometer preserving exact terminal resistances & voltages.
9. ``dqc1_foster_kirchhoff_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) Purified Edge-Projector Trace
   evaluating Foster's topological invariant $\\sum_{e \\in E} w_e R_e(G) = n - c_{\\mathrm{comp}}(G)$.
10. ``effective_resistance_qae``: Coherent Sine-Tapered Grover Quantum Amplitude Estimation (QAE)
    achieving $\\mathcal{O}(1/\\epsilon)$ precision scaling [Brassard, Høyer, Mosca & Tapp [Zoo #18]].
"""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UCRYGate, UnitaryGate, ZGate
import scipy.linalg

from tqg.algorithms.oracular.electrical_resistance.common import (
    build_ito_jeffery_span_program_operators,
    build_wang_quantum_walk_operators,
    compute_exact_electrical_resistance_reference,
    evaluate_electrical_network_exact,
    kron_schur_complement_reduction,
    tapered_qpe_window_weights,
)
from tqg.algorithms.oracular.electrical_resistance.spec import (
    ALGO_SLUG,
    ElectricalResistanceHyperparams,
    ElectricalResistanceParams,
    estimate_electrical_resistance_complexity_profile,
    resolve_electrical_resistance_specification,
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
        from qiskit.circuit.library import DiagonalGate

        signs = [-1.0 + 0.0j if vec[i] < -1e-14 else 1.0 + 0.0j for i in range(len(vec))]
        qc.append(DiagonalGate(signs), list(reversed(wires)))


def _append_zero_toffoli_dipole_state_qiskit(
    qc: QuantumCircuit,
    v_wires: Sequence[int],
    s_v: int,
    t_v: int,
) -> None:
    """Prepare $(|s\\rangle - |t\\rangle) / \\sqrt{2}$ on big-endian ``v_wires`` using zero Toffolis."""
    q = len(v_wires)
    diff = int(s_v) ^ int(t_v)
    diff_bits = [b for b in range(q) if (diff >> (q - 1 - b)) & 1]
    if not diff_bits:
        return
    b0 = diff_bits[0]
    qc.x(v_wires[b0])
    qc.h(v_wires[b0])
    for b in diff_bits[1:]:
        qc.cx(v_wires[b0], v_wires[b])
    for b in range(q):
        if (int(s_v) >> (q - 1 - b)) & 1:
            qc.x(v_wires[b])


def _append_cphase_zero_toffoli_qiskit(
    qc: QuantumCircuit,
    ctrl_w: int,
    targ_w: int,
    phase_expr: Any,
    sym_cache: dict[str, Parameter],
) -> None:
    """Apply exact $\\mathrm{diag}(1, 1, 1, e^{i \\phi})$ up to pure global phase $e^{i \\phi / 4}$
    using only ``{RZ, CNOT}`` (zero relative phase on ``ctrl_w`` and full Parameter-Shift support!).
    """
    half_p = _sympy_to_qiskit_param(0.5 * phase_expr, sym_cache)
    neg_half_p = _sympy_to_qiskit_param(-0.5 * phase_expr, sym_cache)
    qc.rz(half_p, ctrl_w)
    qc.rz(half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    qc.rz(neg_half_p, targ_w)
    qc.cx(ctrl_w, targ_w)
    if isinstance(half_p, (int, float)):
        qc.global_phase += 0.5 * float(half_p)


def _append_telescoped_qpe_powers_qiskit(
    qc: QuantumCircuit,
    pe_wires: Sequence[int],
    sys_wires: Sequence[int],
    unitary_big: np.ndarray,
    *,
    inverse_powers: bool = False,
    label: str = "U",
) -> None:
    """Apply $\\prod_{b=0}^{m-1} \\mathrm{ctrl}_{\\text{pe}[b]}(U^{\\pm 2^{m-1-b}})$ with exact unitary
    Schur telescoping $(I \\otimes Z) \\big(\\prod_b \\mathrm{ctrl}_b(D^{\\pm 2^{m-1-b}})\\big) (I \\otimes Z^\\dagger)$,
    eliminating uncontrolled basis-change overhead across binary powers!
    """
    t_mat, z_mat = scipy.linalg.schur(np.asarray(unitary_big, dtype=complex), output="complex")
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
        # Controlled diagonal on [pe_wires[b_idx]] + sys_wires (big-endian: pe_wires[b_idx] is MSB!)
        diag_entries = [1.0 + 0.0j] * n_s + [complex(v) for v in eig_p]
        qc.append(DiagonalGate(diag_entries), rev_sys + [pe_wires[b_idx]])
    qc.append(UnitaryGate(z_mat, label=f"{label}_eig"), rev_sys)


def _sub_unitary_block_encoding_matrix(op_mat: np.ndarray) -> np.ndarray:
    """Build exact $2d \\times 2d$ orthogonal/unitary dilation $\\begin{pmatrix} M & -\\sqrt{I - M M^T} \\\\ \\sqrt{I - M^T M} & M^T \\end{pmatrix}$
    for real contraction $M$ ($\\|M\\|_2 \\le 1$), where big-endian MSB is the 1-qubit block-encoding flag (`0` = top-left $M$).
    """
    m = np.asarray(op_mat, dtype=float)
    u_svd, s_vals, vt_svd = np.linalg.svd(m, full_matrices=True)
    s_clipped = np.clip(s_vals, 0.0, 1.0)
    comp_s = np.sqrt(np.maximum(0.0, 1.0 - s_clipped * s_clipped))
    d = m.shape[0]
    m_clean = u_svd @ np.diag(s_clipped) @ vt_svd
    top_right = -u_svd @ np.diag(comp_s) @ u_svd.T
    bot_left = vt_svd.T @ np.diag(comp_s) @ vt_svd
    bot_right = m_clean.T
    return np.block([[m_clean, top_right], [bot_left, bot_right]]).astype(complex)


def _build_laplacian_matrix_and_vectors(resolved: dict[str, Any]) -> dict[str, Any]:
    n_v = int(resolved["num_vertices"])
    edges = resolved.get("edges")
    if edges is None:
        raise ValueError("Explicit edge list required for dense/sparse circuit synthesis; use compilation_mode='resource_only' or 'cayley_hypercube_fourier_circuit' for large parametric graphs.")
    m_e = len(edges)
    b_mat = np.zeros((n_v, m_e), dtype=float)
    w_vec = np.zeros(m_e, dtype=float)
    edge_lookup: dict[tuple[int, int], tuple[int, float]] = {}
    for idx, (u_r, v_r, r_r) in enumerate(edges):
        u, v = int(u_r), int(v_r)
        w_e = 1.0 / float(r_r)
        b_mat[u, idx] = 1.0
        b_mat[v, idx] = -1.0
        w_vec[idx] = w_e
        edge_lookup[(u, v)] = (idx, +1.0)
        edge_lookup[(v, u)] = (idx, -1.0)
    l_mat = b_mat @ np.diag(w_vec) @ b_mat.T if m_e > 0 else np.zeros((n_v, n_v), dtype=float)
    q_v = max(1, int(math.ceil(math.log2(max(2, n_v)))))
    dim_v = 1 << q_v

    s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])
    i_ext = resolved.get("external_current")
    if i_ext is None:
        i_ext = np.zeros(n_v, dtype=float)
        if s_v != t_v:
            i_ext[s_v] = 1.0
            i_ext[t_v] = -1.0
    else:
        i_ext = np.asarray(i_ext, dtype=float)

    pt = str(resolved["problem_type"])
    if pt == "node_voltage":
        pu, pw = resolved["probe_vertices"]
        q_vec = np.zeros(n_v, dtype=float)
        if int(pu) != int(pw):
            q_vec[int(pu)] = 1.0
            q_vec[int(pw)] = -1.0
    elif pt == "edge_current":
        eu, ev = resolved["probe_edge"]
        q_vec = np.zeros(n_v, dtype=float)
        if (int(eu), int(ev)) in edge_lookup:
            e_idx, e_sgn = edge_lookup[(int(eu), int(ev))]
            q_vec[int(eu)] = e_sgn * w_vec[e_idx] if e_sgn > 0 else w_vec[e_idx]
            # Wait: i_{eu -> ev} = w_e * (v_{eu} - v_{ev}) = (w_e * (e_{eu} - e_{ev}))^T L_G^+ i_ext ALWAYS!
            q_vec = np.zeros(n_v, dtype=float)
            q_vec[int(eu)] = w_vec[e_idx]
            q_vec[int(ev)] = -w_vec[e_idx]
    else:
        q_vec = i_ext.copy()

    return {
        "n_v": n_v,
        "m_e": m_e,
        "q_v": q_v,
        "dim_v": dim_v,
        "b_mat": b_mat,
        "w_vec": w_vec,
        "l_mat": l_mat,
        "i_ext": i_ext,
        "q_vec": q_vec,
    }


def resolve_auto_electrical_resistance_method(
    params: ElectricalResistanceParams,
    hp: ElectricalResistanceHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    is_sym = (
        isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    ) or hp.symbolic_parameters
    pt = str(resolved["problem_type"])
    fam = str(resolved["network_family"])

    if pt == "foster_leverage_trace":
        return "dqc1_foster_kirchhoff_trace"
    if pt == "st_connectivity_witness" or fam == "disconnected":
        return "ito_jeffery_span_program"
    if fam == "cayley_z2" and pt in ("effective_resistance", "dissipated_power"):
        return "cayley_hypercube_fourier_circuit"
    if is_sym:
        if fam == "series_parallel" and pt in ("effective_resistance", "dissipated_power"):
            return "series_parallel_star_mesh_reducer"
        return "heat_kernel_integrated_propagator"
    if fam == "series_parallel" and pt in ("effective_resistance", "dissipated_power"):
        return "series_parallel_star_mesh_reducer"
    if pt in ("node_voltage", "edge_current"):
        return "qsvt_laplacian_resolvent"
    return "qsvt_laplacian_resolvent"


def compile_qiskit_electrical_resistance(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Electrical Resistance* (`electrical_resistance`)."""
    params = ElectricalResistanceParams.from_dict(config.parameters)
    hp = ElectricalResistanceHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_electrical_resistance_specification(
        params.network,
        problem_type=params.problem_type,
        num_vertices=params.num_vertices,
        edges=params.edges,
        source_vertex=params.source_vertex,
        target_vertex=params.target_vertex,
        probe_vertices=params.probe_vertices,
        probe_edge=params.probe_edge,
        external_current=params.external_current,
        cayley_dimension_q=params.cayley_dimension_q,
        generator_resistances=params.generator_resistances,
    )
    method = resolve_auto_electrical_resistance_method(params, hp, resolved)
    fam = str(resolved["network_family"])
    pt = str(resolved["problem_type"])

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_electrical_resistance_resources

        rep = estimate_electrical_resistance_resources(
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
        "network_label": resolved["label"],
        "network_family": fam,
        "problem_type": pt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_electrical_resistance_complexity_profile(resolved, error_budget=hp.error_budget),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_meta: dict[str, Any] = {}
    ancilla_contract = AncillaContract()

    # ------------------------------------------------------------------
    # Method 1: cayley_hypercube_fourier_circuit (Zero-Toffoli Walsh-Hadamard Q_q / Z_2^q)
    # ------------------------------------------------------------------
    if method == "cayley_hypercube_fourier_circuit":
        if "cayley_dimension_q" not in resolved:
            raise ValueError("cayley_hypercube_fourier_circuit requires a 'cayley_z2' / hypercube network.")
        q_dim = int(resolved["cayley_dimension_q"])
        gen_r = list(resolved["generator_resistances"])
        gen_w = [1.0 / r for r in gen_r]
        s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])

        tot_q = 1 + q_dim
        qc = QuantumCircuit(tot_q, name=config.name)
        rot_w = 0
        v_wires = list(range(1, 1 + q_dim))

        if is_symbolic or params.evaluation_angle is not None:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            qc.h(rot_w)
            _append_zero_toffoli_dipole_state_qiskit(qc, v_wires, s_v, t_v)
            for w_q in v_wires:
                qc.h(w_q)
            for bit_i in range(q_dim):
                wire_b = v_wires[q_dim - 1 - bit_i]
                _append_cphase_zero_toffoli_qiskit(
                    qc, rot_w, wire_b, -2.0 * gen_w[bit_i] * th_expr, sym_cache
                )
            for w_q in v_wires:
                qc.h(w_q)
            if params.quadrature == "imag":
                qc.sdg(rot_w)
            qc.h(rot_w)
            rescaling_factor = 2.0
            output_encoding = "hadamard_overlap"
        else:
            if q_dim > 10:
                raise ValueError(f"Circuit-mode UCRY synthesis for hypercube requires q <= 10 (got q={q_dim}); use compilation_mode='resource_only' for larger q.")
            _append_zero_toffoli_dipole_state_qiskit(qc, v_wires, s_v, t_v)
            for w_q in v_wires:
                qc.h(w_q)
            lam_min = 2.0 * min(gen_w)
            angles_k: list[float] = [math.pi]  # k = 0 -> rotate |0> to |1> so Pr(0 | k=0) == 0!
            for k_idx in range(1, 1 << q_dim):
                lam_k = sum(2.0 * gen_w[b] for b in range(q_dim) if (k_idx >> b) & 1)
                ratio = min(1.0, max(0.0, lam_min / lam_k))
                angles_k.append(2.0 * math.acos(math.sqrt(ratio)))
            if s_v == t_v:
                qc.x(rot_w)
                rescaling_factor = 0.0
            else:
                qc.append(UCRYGate(angles_k), [rot_w] + list(reversed(v_wires)))
                rescaling_factor = 2.0 / lam_min
            output_encoding = "probability_p0"

        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(v_wires) if params.register_mode == "dqc1_probe" else ()
        )
        extra_meta["cayley_dimension_q"] = q_dim

    # ------------------------------------------------------------------
    # Method 2: series_parallel_star_mesh_reducer (Kron Schur-Complement 2-Qubit Reducer)
    # ------------------------------------------------------------------
    elif method == "series_parallel_star_mesh_reducer":
        net = _build_laplacian_matrix_and_vectors(resolved)
        s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])
        tot_q = 2
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, sys_w = 0, 1

        if s_v == t_v:
            c_eff = float("inf")
        else:
            l_red = kron_schur_complement_reduction(net["l_mat"], [s_v, t_v])
            c_eff = max(0.0, float(l_red[0, 0]))

        if is_symbolic or params.evaluation_angle is not None:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            # Prepare |-> on sys_w; under H(sys_w), L_red = c_eff * (I - X) -> c_eff * (I - Z) acting on |1>!
            qc.x(sys_w)
            qc.h(sys_w)
            qc.h(probe_w)
            qc.h(sys_w)
            _append_cphase_zero_toffoli_qiskit(
                qc, probe_w, sys_w, -2.0 * (c_eff if math.isfinite(c_eff) else 0.0) * th_expr, sym_cache
            )
            qc.h(sys_w)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = 2.0
            output_encoding = "hadamard_overlap"
        else:
            r_ub = float(resolved["resistance_upper_bound"])
            if s_v == t_v:
                theta_r = math.pi
                rescaling_factor = r_ub
            elif c_eff <= 1e-13:
                theta_r = 2.0 * math.pi  # disconnected -> cos(pi) = -1
                rescaling_factor = r_ub
            else:
                r_kron = 1.0 / c_eff
                r_scale = max(r_ub, 1.25 * r_kron)
                ratio = min(1.0, max(0.0, r_kron / r_scale))
                theta_r = 2.0 * math.acos(ratio)
                rescaling_factor = r_scale

            # Kron terminal state |-> mapped by H(sys_w) + X(sys_w) to |0>, followed by Toffoli-free CRY(theta_r)
            qc.x(sys_w)
            qc.h(sys_w)
            qc.h(sys_w)
            qc.x(sys_w)
            qc.h(probe_w)
            qc.ry(0.5 * theta_r, sys_w)
            qc.cx(probe_w, sys_w)
            qc.ry(-0.5 * theta_r, sys_w)
            qc.cx(probe_w, sys_w)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            output_encoding = "hadamard_overlap"

        data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
        ancilla_contract = AncillaContract(discard_qubits=(1,) if params.register_mode == "dqc1_probe" else ())
        extra_meta["kron_effective_conductance"] = float(c_eff) if math.isfinite(c_eff) else 0.0

    # ------------------------------------------------------------------
    # Method 3: wang_quantum_walk_kernel (Wang [Zoo #210] Augmented-Hyperedge Szegedy Walk)
    # ------------------------------------------------------------------
    elif method == "wang_quantum_walk_kernel":
        net = _build_laplacian_matrix_and_vectors(resolved)
        evals_l = np.linalg.eigvalsh(net["l_mat"])
        nz_ev = evals_l[evals_l > 1e-10]
        default_lam = max(0.2, float(nz_ev[0]) / max(1.0, 2.0 * float(resolved["max_degree"]))) if len(nz_ev) > 0 else 0.5
        lam_reg = float(hp.walk_reg_lambda) if hp.walk_reg_lambda is not None else default_lam

        qw = build_wang_quantum_walk_operators(
            net["n_v"],
            resolved["edges"],
            net["i_ext"],
            walk_reg_lambda=lam_reg,
        )
        m_qpe = max(2, int(hp.walk_qpe_bits))
        n_walk = int(qw["num_walk_qubits"])
        tot_q = m_qpe + n_walk
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        walk_w = list(range(m_qpe, tot_q))

        _append_real_state_prep_big_endian_qiskit(qc, walk_w, qw["initial_state_big"], name="Wang_Init_Be0")
        w_tap, c_tap = tapered_qpe_window_weights(m_qpe, tapered=hp.tapered_qpe_window)
        if hp.tapered_qpe_window and m_qpe >= 2:
            _append_real_state_prep_big_endian_qiskit(qc, pe_w, w_tap, name="QPE_Taper")
        else:
            for qw_p in pe_w:
                qc.h(qw_p)

        u_walk = qw["walk_unitary"].astype(complex)
        _append_telescoped_qpe_powers_qiskit(qc, pe_w, walk_w, u_walk, label="WangQW")

        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        rescaling_factor = float(qw["external_current_norm_sq"]) / (2.0 * lam_reg)
        output_encoding = "wang_walk_qpe"
        data_qs = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(walk_w))
        extra_meta.update(
            {
                "walk_reg_lambda": lam_reg,
                "walk_qpe_bits": m_qpe,
                "qpe_taper_normalization": c_tap,
                "external_current_norm_sq": float(qw["external_current_norm_sq"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 4: ito_jeffery_span_program (Ito & Jeffery [Zoo #280] Adjacency Span Program)
    # ------------------------------------------------------------------
    elif method == "ito_jeffery_span_program":
        sp_ops = build_ito_jeffery_span_program_operators(
            int(resolved["num_vertices"]),
            resolved["edges"] or [],
            int(resolved["source_vertex"]),
            int(resolved["target_vertex"]),
            beta=hp.span_program_beta,
        )
        m_qpe = max(2, int(hp.span_qpe_bits))
        q_sp = int(sp_ops["q_span"])
        tot_q = m_qpe + q_sp
        qc = QuantumCircuit(tot_q, name=config.name)
        pe_w = list(range(m_qpe))
        sp_w = list(range(m_qpe, tot_q))

        w_tap, c_tap = tapered_qpe_window_weights(m_qpe, tapered=hp.tapered_qpe_window)
        if hp.tapered_qpe_window and m_qpe >= 2:
            _append_real_state_prep_big_endian_qiskit(qc, pe_w, w_tap, name="Span_QPE_Taper")
        else:
            for qw_p in pe_w:
                qc.h(qw_p)

        u_sp = sp_ops["span_program_unitary"].astype(complex)
        _append_telescoped_qpe_powers_qiskit(qc, pe_w, sp_w, u_sp, label="SpanQW")

        qc.append(QFTGate(m_qpe).inverse(), list(reversed(pe_w)))

        rescaling_factor = float(sp_ops["beta"] ** 2)
        output_encoding = "span_program_qpe"
        data_qs = tuple(pe_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sp_w))
        extra_meta.update(
            {
                "span_program_beta": float(sp_ops["beta"]),
                "span_qpe_bits": m_qpe,
                "qpe_taper_normalization": c_tap,
                "is_diagonal_adjacency_oracle": bool(sp_ops["is_diagonal_adjacency_oracle"]),
            }
        )

    # ------------------------------------------------------------------
    # Method 5: hhl_laplacian_pseudoinverse (Wang [Zoo #210] & HHL [Zoo #104] Laplacian Solver)
    # ------------------------------------------------------------------
    elif method == "hhl_laplacian_pseudoinverse":
        net = _build_laplacian_matrix_and_vectors(resolved)
        n_v, q_v, dim_v = net["n_v"], net["q_v"], net["dim_v"]
        l_pad = np.zeros((dim_v, dim_v), dtype=float)
        l_pad[:n_v, :n_v] = net["l_mat"]
        evals_l = np.linalg.eigvalsh(net["l_mat"])
        nz_ev = evals_l[evals_l > 1e-10]
        lam_min = float(nz_ev[0]) if len(nz_ev) > 0 else 1.0
        lam_max = float(evals_l[-1]) if len(evals_l) > 0 else 1.0

        m_clk = max(3, int(hp.hhl_clock_qubits))
        n_bins = 1 << m_clk
        # Scale L_G so lam_max lands cleanly on integer bin (n_bins - 1) without wrapping into bin 0!
        lam_scale = lam_max * float(n_bins) / float(n_bins - 1)
        well_cond_cutoff = 0.6 * lam_min
        gamma_hhl = 0.85 * min(lam_min, max(well_cond_cutoff, lam_scale / n_bins))

        tot_q = 1 + m_clk + q_v
        qc = QuantumCircuit(tot_q, name=config.name)
        rot_w = 0
        clk_w = list(range(1, 1 + m_clk))
        v_wires = list(range(1 + m_clk, tot_q))

        i_pad = np.zeros(dim_v, dtype=float)
        i_pad[:n_v] = net["i_ext"]
        norm_i = float(np.linalg.norm(i_pad))
        if norm_i > 1e-15:
            _append_real_state_prep_big_endian_qiskit(qc, v_wires, i_pad / norm_i, name="HHL_b")

        # Forward QPE on U_L = exp(i * 2*pi * L_pad / lam_scale)
        evals_p, evecs_p = np.linalg.eigh(l_pad)
        u_l1 = (evecs_p * np.exp(1j * 2.0 * math.pi * evals_p / lam_scale)) @ evecs_p.T
        for cw in clk_w:
            qc.h(cw)
        _append_telescoped_qpe_powers_qiskit(qc, clk_w, v_wires, u_l1, label="HHL_L")
        qc.append(QFTGate(m_clk).inverse(), list(reversed(clk_w)))

        # HHL well-conditioned subspace filter [HHL09 Sec. 2]: bins below 0.6 * lam_min (including k=0 kernel) map to |1>!
        angles_hhl = []
        for k_bin in range(n_bins):
            lam_k = lam_scale * k_bin / n_bins
            if lam_k < well_cond_cutoff:
                angles_hhl.append(math.pi)
            else:
                ratio = min(1.0, max(0.0, gamma_hhl / lam_k))
                angles_hhl.append(2.0 * math.acos(math.sqrt(ratio)))
        qc.append(UCRYGate(angles_hhl), [rot_w] + list(reversed(clk_w)))

        # Inverse QPE uncomputes clock ancillas cleanly back to |0>^m_clk!
        qc.append(QFTGate(m_clk), list(reversed(clk_w)))
        _append_telescoped_qpe_powers_qiskit(qc, clk_w, v_wires, u_l1, inverse_powers=True, label="HHL_L")
        for cw in clk_w:
            qc.h(cw)

        rescaling_factor = (norm_i * norm_i) / max(1e-30, gamma_hhl)
        output_encoding = "probability_p0"
        data_qs = (0,)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(clk_w),
            discard_qubits=tuple(v_wires),
        )
        extra_meta.update({"hhl_clock_qubits": m_clk, "hhl_gamma": gamma_hhl, "hhl_lambda_scale": lam_scale})

    # ------------------------------------------------------------------
    # Method 6: qsvt_laplacian_resolvent (O(kappa log(1/eps)) Polynomial Block-Encoding)
    # ------------------------------------------------------------------
    elif method == "qsvt_laplacian_resolvent":
        net = _build_laplacian_matrix_and_vectors(resolved)
        n_v, q_v, dim_v = net["n_v"], net["q_v"], net["dim_v"]
        l_mat = net["l_mat"]
        evals_l, evecs_l = np.linalg.eigh(l_mat)
        nz_mask = evals_l > 1e-10 * max(1.0, float(evals_l[-1]))

        if not np.any(nz_mask):
            poly_pinv = np.zeros_like(l_mat)
            deg_used = 1
            gamma_qsvt = 1.0
        else:
            lam_min = float(np.min(evals_l[nz_mask]))
            lam_max = float(np.max(evals_l[nz_mask]))
            kappa = max(1.0, lam_max / lam_min)
            rho = (kappa - 1.0) / (kappa + 1.0)
            if hp.qsvt_degree is not None:
                deg_used = max(1, int(hp.qsvt_degree))
            elif rho < 1e-12:
                deg_used = 1
            else:
                deg_used = max(
                    2,
                    min(
                        200,
                        int(math.ceil(math.log(max(2.0, 1.0 / max(1e-14, hp.error_budget))) / max(1e-9, -math.log(rho)))),
                    ),
                )
            # Neumann-Chebyshev spectral polynomial S_d(mu) = (1/mu)*(1 - ((lambda_max+lambda_min - 2*mu)/(lambda_max+lambda_min))^(d+1)) on range(L_G), 0 on ker(L_G)!
            alpha_mid = 0.5 * (lam_max + lam_min)
            s_eigs = np.zeros_like(evals_l)
            for idx_e, mu in enumerate(evals_l):
                if nz_mask[idx_e]:
                    m_x = 1.0 - mu / alpha_mid
                    s_eigs[idx_e] = (1.0 - (m_x ** (deg_used + 1))) / mu
            poly_pinv = (evecs_l * s_eigs) @ evecs_l.T
            gamma_qsvt = 0.95 / max(1e-30, float(np.max(np.abs(s_eigs))))

        m_pad = np.zeros((dim_v, dim_v), dtype=float)
        m_pad[:n_v, :n_v] = gamma_qsvt * poly_pinv
        u_be = _sub_unitary_block_encoding_matrix(m_pad)

        i_pad = np.zeros(dim_v, dtype=float)
        q_pad = np.zeros(dim_v, dtype=float)
        i_pad[:n_v] = net["i_ext"]
        q_pad[:n_v] = net["q_vec"]
        norm_i = float(np.linalg.norm(i_pad))
        norm_q = float(np.linalg.norm(q_pad))

        tot_q = 2 + q_v  # probe_w=0, be_flag=1, v_wires=2..1+q_v
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w, be_w = 0, 1
        v_wires = list(range(2, tot_q))

        same_vec = norm_i > 1e-15 and norm_q > 1e-15 and np.allclose(i_pad / norm_i, q_pad / norm_q, atol=1e-13)
        qc.h(probe_w)
        if norm_i <= 1e-15 or norm_q <= 1e-15:
            # Zero external current or zero probe (e.g., identical probe vertices) -> expectation value must be 0.0!
            qc.z(be_w)  # no-op on |0>, wait: we want <Z_probe> = 0 -> apply S(probe_w) before final H so <Z_probe> = 0!
            qc.s(probe_w)
            rescaling_factor = 0.0
        else:
            if same_vec:
                _append_real_state_prep_big_endian_qiskit(qc, v_wires, i_pad / norm_i, name="Prep_st")
            else:
                # Prepare |0>_probe |q_hat> + |1>_probe |i_hat> on [probe_w] + v_wires!
                joint_amps = np.concatenate([(q_pad / norm_q), (i_pad / norm_i)]) / math.sqrt(2.0)
                qc = QuantumCircuit(tot_q, name=config.name)
                _append_real_state_prep_big_endian_qiskit(qc, [probe_w] + v_wires, joint_amps, name="Prep_Probe_Src")
            qc.append(UnitaryGate(u_be, label="U_QSVT_Lpinv").control(1), [probe_w] + list(reversed([be_w] + v_wires)))
            rescaling_factor = (norm_q * norm_i) / max(1e-30, gamma_qsvt)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
        ancilla_contract = AncillaContract(
            discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
        )
        extra_meta.update({"qsvt_polynomial_degree": deg_used, "qsvt_subnormalization_gamma": gamma_qsvt})

    # ------------------------------------------------------------------
    # Method 7: electrical_flow_state_tomography (Thomson Flow State |theta>)
    # ------------------------------------------------------------------
    elif method == "electrical_flow_state_tomography":
        net = _build_laplacian_matrix_and_vectors(resolved)
        n_v, m_e = net["n_v"], net["m_e"]
        if m_e == 0:
            raise ValueError("electrical_flow_state_tomography requires at least 1 edge.")
        q_v = net["q_v"]
        q_e = max(1, int(math.ceil(math.log2(max(2, m_e)))))
        q_reg = max(q_v, q_e)
        dim_reg = 1 << q_reg

        # Linear operator M_flow = W^{1/2} B^T L^+ mapping R^{n_v} -> R^{m_e}; ||M_flow||_2 = 1 / sqrt(lambda_min(L_G))!
        l_pinv = np.linalg.pinv(net["l_mat"], rcond=1e-13)
        m_flow_raw = np.diag(np.sqrt(net["w_vec"])) @ net["b_mat"].T @ l_pinv  # m_e x n_v
        s_max_flow = float(np.linalg.norm(m_flow_raw, ord=2)) if m_flow_raw.size > 0 else 1.0
        alpha_flow = max(1e-12, 1.05 * s_max_flow)

        m_sq = np.zeros((dim_reg, dim_reg), dtype=float)
        m_sq[:m_e, :n_v] = m_flow_raw / alpha_flow
        u_flow_be = _sub_unitary_block_encoding_matrix(m_sq)

        tot_q = 1 + q_reg  # flag_w = 0 (0 == valid electrical flow!), reg_w = 1..q_reg
        qc = QuantumCircuit(tot_q, name=config.name)
        reg_w = list(range(1, tot_q))

        i_pad = np.zeros(dim_reg, dtype=float)
        i_pad[:n_v] = net["i_ext"]
        norm_i = float(np.linalg.norm(i_pad))
        if norm_i > 1e-15:
            _append_real_state_prep_big_endian_qiskit(qc, reg_w, i_pad / norm_i, name="Prep_ExtCurrent")
        qc.append(UnitaryGate(u_flow_be, label="U_ThomsonFlow"), list(reversed(list(range(tot_q)))))

        rescaling_factor = (norm_i * norm_i) * (alpha_flow * alpha_flow)
        output_encoding = "flow_state_distribution"
        data_qs = tuple(range(tot_q))
        ancilla_contract = AncillaContract()
        extra_meta.update({"num_edges_m": m_e, "flow_alpha_scale": alpha_flow, "flow_register_qubits": q_reg})

    # ------------------------------------------------------------------
    # Method 8: heat_kernel_integrated_propagator (Schwinger Heat Kernel & Symbolic SymPy Propagator)
    # ------------------------------------------------------------------
    elif method == "heat_kernel_integrated_propagator":
        net = _build_laplacian_matrix_and_vectors(resolved)
        n_v, q_v, dim_v = net["n_v"], net["q_v"], net["dim_v"]
        l_pad = np.zeros((dim_v, dim_v), dtype=complex)
        l_pad[:n_v, :n_v] = net["l_mat"]

        if is_symbolic or params.evaluation_angle is not None:
            th_expr = sym_theta if is_symbolic else float(params.evaluation_angle)  # type: ignore[arg-type]
            ham_l = PauliHamiltonian.from_matrix(l_pad)
            tot_q = 1 + q_v
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            v_wires = list(range(1, tot_q))
            s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])
            _append_zero_toffoli_dipole_state_qiskit(qc, v_wires, s_v, t_v)
            qc.h(probe_w)

            # Symmetric 1st/2nd-order Pauli rotation network for probe-controlled exp(-i * theta * L_G)
            for term in ham_l.terms:
                c_val = float(np.real(term.coeff))
                if abs(c_val) <= 1e-14:
                    continue
                active = [(v_wires[idx_q], ch) for idx_q, ch in enumerate(term.pauli) if ch != "I"]
                if not active:
                    # Global identity shift c_val * I on probe == 1 -> RZ(2 * c_val * theta) up to global phase
                    p_id = _sympy_to_qiskit_param(-2.0 * c_val * th_expr, sym_cache)
                    # Wait: exp(-i * c * th) on probe==1 is diag(1, exp(-i*c*th)) = exp(-i*c*th/2) * RZ(-c*th)!
                    # Wait: in Qiskit RZ(lam) = diag(exp(-i*lam/2), exp(+i*lam/2))!
                    # So diag(1, exp(-i*alpha)) = exp(-i*alpha/2) * diag(exp(+i*alpha/2), exp(-i*alpha/2)) = exp(-i*alpha/2) * RZ(-alpha)!
                    ang_id = _sympy_to_qiskit_param(-c_val * th_expr, sym_cache)
                    qc.rz(ang_id, probe_w)
                    if isinstance(ang_id, (int, float)):
                        qc.global_phase += 0.5 * float(ang_id)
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
                # Controlled exp(-i * c_val * theta * Z_targ) when probe_w == 1:
                # On probe=0: RZ(a)*RZ(-a) = I; on probe=1: RZ(a)*X*RZ(-a)*X = RZ(2a) = diag(exp(-i*a), exp(+i*a)) = exp(-i*a*Z)!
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
            rescaling_factor = 2.0
            output_encoding = "hadamard_overlap"
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(v_wires) if params.register_mode == "dqc1_probe" else ()
            )
        else:
            # Schwinger Laplace Heat-Kernel Quadrature: L_G^+ Pi_{1^perp} = (1 / lam_min) int_0^infty e^{-u} e^{-(u/lam_min - u)*...}
            # Direct Gauss-Laguerre quadrature of int_0^infty e^{-tau L_G} Pi_{1^perp} d tau = sum_k (w_k / lam_min) e^{-(x_k / lam_min) (L_G - lam_min I)}!
            evals_l, evecs_l = np.linalg.eigh(net["l_mat"])
            nz_mask = evals_l > 1e-10 * max(1.0, float(evals_l[-1]))
            n_quad = max(4, int(hp.heat_kernel_quadrature_nodes))
            xs_lag, ws_lag = np.polynomial.laguerre.laggauss(n_quad)
            hk_op = np.zeros_like(net["l_mat"])
            if np.any(nz_mask):
                lam_min = float(np.min(evals_l[nz_mask]))
                hk_eigs = np.zeros_like(evals_l)
                for idx_e, mu in enumerate(evals_l):
                    if nz_mask[idx_e]:
                        # int_0^infty e^{-t mu} dt via scaled Gauss-Laguerre t = x / lam_min:
                        # sum_k (w_k / lam_min) * exp(x_k) * exp(-x_k * mu / lam_min) = sum_k (w_k / lam_min) * exp(-x_k * (mu / lam_min - 1))!
                        hk_eigs[idx_e] = float(np.sum((ws_lag / lam_min) * np.exp(-xs_lag * (mu / lam_min - 1.0))))
                hk_op = (evecs_l * hk_eigs) @ evecs_l.T
                gamma_hk = 0.95 / max(1e-30, float(np.max(hk_eigs)))
            else:
                gamma_hk = 1.0

            m_pad = np.zeros((dim_v, dim_v), dtype=float)
            m_pad[:n_v, :n_v] = gamma_hk * hk_op
            u_hk = _sub_unitary_block_encoding_matrix(m_pad)

            i_pad = np.zeros(dim_v, dtype=float)
            i_pad[:n_v] = net["i_ext"]
            norm_i = float(np.linalg.norm(i_pad))

            tot_q = 2 + q_v
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w, be_w = 0, 1
            v_wires = list(range(2, tot_q))
            if norm_i > 1e-15:
                _append_real_state_prep_big_endian_qiskit(qc, v_wires, i_pad / norm_i, name="Prep_HK")
            qc.h(probe_w)
            qc.append(UnitaryGate(u_hk, label="U_HeatKernel").control(1), [probe_w] + list(reversed([be_w] + v_wires)))
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = (norm_i * norm_i) / max(1e-30, gamma_hk)
            output_encoding = "hadamard_overlap"
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple(range(tot_q))
            ancilla_contract = AncillaContract(
                discard_qubits=tuple(range(1, tot_q)) if params.register_mode == "dqc1_probe" else ()
            )
            extra_meta["heat_kernel_quadrature_nodes"] = n_quad

    # ------------------------------------------------------------------
    # Method 9: dqc1_foster_kirchhoff_trace (One-Clean-Qubit Foster Leverage Trace)
    # ------------------------------------------------------------------
    elif method == "dqc1_foster_kirchhoff_trace":
        net = _build_laplacian_matrix_and_vectors(resolved)
        m_e = net["m_e"]
        q_e = max(1, int(math.ceil(math.log2(max(2, m_e)))))
        dim_e = 1 << q_e

        # Orthogonal cut-space projector Pi_cut = C_G^T L_G^+ C_G has Tr(Pi_cut) == sum_e w_e R_e(G) == n - c_comp(G)!
        c_g = net["b_mat"] @ np.diag(np.sqrt(net["w_vec"])) if m_e > 0 else np.zeros((net["n_v"], 0))
        l_pinv = np.linalg.pinv(net["l_mat"], rcond=1e-13)
        pi_cut = (c_g.T @ l_pinv @ c_g) if m_e > 0 else np.zeros((0, 0))
        ref_cut = -np.eye(dim_e, dtype=complex)  # Padded slots get -1 so (ref_cut + I)/2 == Pi_cut with 0 padding leakage!
        if m_e > 0:
            ref_cut[:m_e, :m_e] = 2.0 * pi_cut - np.eye(m_e)

        tot_q = 1 + 2 * q_e
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        e_sys = list(range(1, 1 + q_e))
        e_bath = list(range(1 + q_e, tot_q))

        for j in range(q_e):
            qc.h(e_sys[j])
            qc.cx(e_sys[j], e_bath[j])

        qc.h(probe_w)
        qc.append(UnitaryGate(ref_cut, label="R_FosterCut").control(1), [probe_w] + list(reversed(e_sys)))
        qc.h(probe_w)

        rescaling_factor = float(dim_e)
        output_encoding = "foster_dqc1_trace"
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(e_sys + e_bath))
        extra_meta.update({"dqc1_edge_qubits": q_e, "padded_edge_dim": dim_e})

    # ------------------------------------------------------------------
    # Method 10: effective_resistance_qae (Brassard et al. [Zoo #18] Coherent Grover-QAE)
    # ------------------------------------------------------------------
    elif method == "effective_resistance_qae":
        net = _build_laplacian_matrix_and_vectors(resolved)
        s_v, t_v = int(resolved["source_vertex"]), int(resolved["target_vertex"])
        lam_reg = float(hp.walk_reg_lambda) if hp.walk_reg_lambda is not None else 0.5
        if s_v == t_v:
            p0_target = 1.0
        else:
            l_red = kron_schur_complement_reduction(net["l_mat"], [s_v, t_v])
            c_eff = max(0.0, float(l_red[0, 0]))
            p0_target = 0.0 if c_eff <= 1e-13 else (1.0 / (1.0 + lam_reg / c_eff))

        # 1-qubit state-prep oracle A|0> = sqrt(1 - p0)|0> + sqrt(p0)|1>
        theta_a = 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, p0_target))))
        a_qc = QuantumCircuit(1, name="A_ER")
        a_qc.ry(theta_a, 0)

        # Grover iterate Q = A S_0 A^\dagger S_\chi = R_Y(2 * theta_a) * (-I) -> wait:
        # On 1 qubit: S_\chi = -Z (marks |1> with -1; |0> with +1? Wait: Z|0>=+|0>, Z|1>=-|1>, so S_\chi = Z!),
        # S_0 = 2|0><0| - I = Z!
        # Let's check Q = -A S_0 A^\dagger S_\chi = -R_Y(th) Z R_Y(-th) Z:
        # R_Y(-th) Z R_Y(th) = [[cos th, sin th], [sin th, -cos th]]; times Z = [[cos th, -sin th], [sin th, cos th]] = R_Y(2*th)!
        # Wait: R_Y(th) Z R_Y(-th) Z = [[cos(2*th), -sin(2*th)], [sin(2*th), cos(2*th)]] = R_Y(2*th), whose eigenvalues are exp(+-i * theta_a)!!
        q_iter = QuantumCircuit(1, name="Q_ER")
        q_iter.z(0)
        q_iter.compose(a_qc.inverse(), inplace=True)
        q_iter.z(0)
        q_iter.compose(a_qc, inplace=True)
        # Verify: circuit order Z -> RY(-th) -> Z -> RY(th) applies matrix RY(th) @ Z @ RY(-th) @ Z == RY(2 * theta_a)!

        m_qae = max(2, int(hp.qae_ancillas))
        tot_q = 1 + m_qae + 1  # probe_w=0, pe_w=1..m_qae, sys_w=1+m_qae
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        sys_w = 1 + m_qae

        qc.compose(a_qc, qubits=[sys_w], inplace=True)
        w_tap, _ = tapered_qpe_window_weights(m_qae, tapered=(m_qae >= 3 and hp.tapered_qpe_window))
        if m_qae >= 3 and hp.tapered_qpe_window:
            _append_real_state_prep_big_endian_qiskit(qc, pe_w, w_tap, name="QAE_SineWindow")
        else:
            for w_p in pe_w:
                qc.h(w_p)

        for b_idx in range(m_qae):
            power = 1 << (m_qae - 1 - b_idx)
            # Controlled Q^power = Controlled-RY(2 * power * theta_a)!
            ang_p = 2.0 * power * theta_a
            qc.ry(0.5 * ang_p, sys_w)
            qc.cx(pe_w[b_idx], sys_w)
            qc.ry(-0.5 * ang_p, sys_w)
            qc.cx(pe_w[b_idx], sys_w)

        qc.append(QFTGate(m_qae).inverse(), list(reversed(pe_w)))

        # Coherent readout onto probe_w = 0 such that Pr(probe_w == 0 | k) = sin^2(pi * k / 2^m_qae) == p0!
        ro_angles = [
            2.0 * math.acos(min(1.0, abs(math.sin(math.pi * k_i / (1 << m_qae)))))
            for k_i in range(1 << m_qae)
        ]
        qc.append(UCRYGate(ro_angles), [probe_w] + list(reversed(pe_w)))

        rescaling_factor = 1.0 / lam_reg
        output_encoding = "qae_resistance_p0"
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(pe_w + [sys_w]))
        extra_meta.update(
            {
                "qae_phase_ancillas": m_qae,
                "qae_grover_queries": (1 << m_qae) - 1,
                "walk_reg_lambda": lam_reg,
            }
        )

    else:
        raise ValueError(f"Unhandled Electrical Resistance synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_electrical_resistance_reference(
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
