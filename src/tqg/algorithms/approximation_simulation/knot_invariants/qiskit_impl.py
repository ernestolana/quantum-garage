"""Native Qiskit synthesis engine for *Knot Invariants* (`knot_invariants`).

Implements 10 composable topological & homological synthesis strategies grounded in the
Quantum Algorithm Zoo entry and its 10 cited references [2, 3, 4, 41, 42, 83, 93, 174, 510, 511]:
1. ``ajl_control_free``: Vacuum-sector reference control-free Temperley–Lieb interferometer
   eliminating probe controls from all $c$ braid crossings [Kitaev 1997; AJL, Zoo #4].
2. ``ajl_step_local``: Controlled Temperley–Lieb $TL_n(d)$ step-qubit Hadamard test supporting
   exact symbolic ``SymPy`` evaluation angles $\\theta$ on 2- and 3-strand braids [AJL, Zoo #4; #2].
3. ``fibonacci_anyon_braiding``: Compact anyonic fusion-tree basis encoding ($\\lceil\\log_2 \\dim\\mathcal{H}_{n,k}\\rceil$
   qubits) for Fibonacci ($k=5$) and $SU(2)_{k-2}$ Chern–Simons braiding [Freedman et al., Zoo #41, #42].
4. ``dqc1_shor_jordan``: One-Clean-Qubit (DQC1) trace-closure Jones evaluator on a maximally
   mixed register with unitary $R_y(2\\arccos \\tilde{w}_p)$ trace-weight embedding [Shor & Jordan, Zoo #83].
5. ``wocjan_yard_homfly``: Unitary Iwahori–Hecke $H_n(q)$ Young-lattice path algorithm for the
   two-variable **HOMFLY-PT polynomial** $P_L(q^N, q-q^{-1})$ [Wocjan & Yard, Zoo #93].
6. ``planar_tutte_potts``: Unitary Fortuin–Kasteleyn / Potts spin-interaction evaluator for the
   planar graph **Tutte polynomial** & $Q$-state Potts partition function [Aharonov et al., Zoo #3].
7. ``quantum_double_finite_group``: Drinfeld **Quantum Double $D(G)$** finite-group link invariant
   on $\\mathbb{Z}_m$ and non-abelian $S_3$ (Fox 3-colorings & twisted cocycles) [Krovi & Russell, Zoo #174].
8. ``khovanov_hodge_qpe``: Graded **Khovanov Homology** Betti number $\\beta_{i,j}(L)$ estimation via
   optional Gibbs pre-thermalization + QPE kernel projection of $\\Delta_{i,j}$ [Cade & Crichigno #510; Schmidhuber et al. #511].
9. ``khovanov_hodge_qsvt``: Single-Ancilla GQSP/QSVT binomial-Chebyshev spectral kernel filter on
   $e^{-i\\tau_0 \\Delta_{i,j}}$ with optional Gibbs pre-thermalization [Schmidhuber et al., Zoo #511].
10. ``swap_twirled_jones_norm``: Phase-insensitive $|V_L(e^{i 2\\pi/k})|^2$ overlap / Turaev–Viro norm test.
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.circuit import Parameter, ParameterExpression

from tqg.algorithms.approximation_simulation.knot_invariants.common import (
    ajl_root_constants,
    build_compact_ajl_generators,
    build_khovanov_hodge_hamiltonian,
    build_quantum_double_r_matrix,
    build_step_local_generator_matrix,
    build_wocjan_yard_hecke_model,
    compute_exact_knot_reference,
    enumerate_ajl_paths,
    is_valid_ajl_path,
    step_bits_to_path,
)
from tqg.algorithms.approximation_simulation.knot_invariants.spec import (
    KnotInvariantsHyperparams,
    KnotInvariantsParams,
    estimate_ajl_shot_complexity,
    estimate_khovanov_qsvt_degree,
    resolve_knot_or_braid,
    resolve_planar_graph,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.gqsp import compute_gqsp_su2_gates
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "knot_invariants"


def _sympy_to_qiskit_param(expr: Any, sym_cache: dict[str, Parameter]) -> Any:
    if isinstance(expr, (int, float)):
        return float(expr)
    if not isinstance(expr, sp.Basic) or not expr.free_symbols:
        return float(expr)
    # Build linear/arithmetic Qiskit ParameterExpression from SymPy expression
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
        raise ValueError(
            f"Non-polynomial SymPy expression '{expr}' cannot be lowered directly into Qiskit ParameterExpression; "
            "use source_language='pennylane' or bind numeric evaluation_angle."
        )

    return _conv(sp.expand(expr))


def _append_big_endian_unitary_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    mat_big: np.ndarray,
    *,
    ctrl_wire: int | None = None,
    ctrl_val: int = 1,
    label: str = "U_top",
) -> None:
    u_little = permute_endianness(mat_big, len(wires))
    ug = UnitaryGate(u_little, label=label)
    if ctrl_wire is None:
        qc.append(ug, list(wires))
    else:
        qc.append(ug.control(1, ctrl_state=ctrl_val), [ctrl_wire] + list(wires))


def _prepare_purified_weights_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    bath_wires: Sequence[int],
    weights: np.ndarray,
) -> QuantumCircuit:
    """Synthesize $|0\\rangle_{SB} \\mapsto \\sum_z \\sqrt{w_z / W} |z\\rangle_S |z\\rangle_B$ via gate-level Möttönen `ry`+`cx`."""
    amps = np.sqrt(np.maximum(0.0, weights))
    prep_sys = build_mottonen_prep_circuit(amps, name="MarkovPrep")
    sub_qc = QuantumCircuit(len(sys_wires) + len(bath_wires), name="PurifiedMarkov")
    # Reverse sys wires so Möttönen LSB aligns with TQG big-endian LSB!
    sub_qc.compose(prep_sys, qubits=list(reversed(range(len(sys_wires)))), inplace=True)
    for idx in range(len(sys_wires)):
        sub_qc.cx(idx, len(sys_wires) + idx)
    qc.compose(sub_qc, qubits=list(sys_wires) + list(bath_wires), inplace=True)
    return sub_qc


def resolve_auto_knot_method(params: KnotInvariantsParams, hp: KnotInvariantsHyperparams) -> str:
    if hp.method != "auto":
        return hp.method
    if params.invariant_type == "tutte_potts":
        return "planar_tutte_potts"
    if params.invariant_type == "quantum_double":
        return "quantum_double_finite_group"
    if params.invariant_type == "homfly_pt":
        return "wocjan_yard_homfly"
    if params.invariant_type == "khovanov_homology":
        return "khovanov_hodge_qsvt"
    # Jones / Kauffman bracket
    is_sym = isinstance(params.evaluation_angle, sp.Basic) and len(params.evaluation_angle.free_symbols) > 0
    if is_sym or hp.symbolic_parameters:
        return "ajl_step_local"
    return "ajl_control_free"


def compile_qiskit_knot_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Knot Invariants* (`knot_invariants`)."""
    import tqg

    params = KnotInvariantsParams.from_dict(config.parameters)
    hp = KnotInvariantsHyperparams.from_dict(config.hyperparameters)
    method = resolve_auto_knot_method(params, hp)

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_knot_invariant_resources

        bw_ro, n_ro, _ = resolve_knot_or_braid(
            knot=params.knot,
            braid_word=params.braid_word,
            num_strands=params.num_strands,
            closure=params.closure,
        )
        rep = estimate_knot_invariant_resources(
            num_strands=n_ro,
            num_crossings=max(1, len(bw_ro)),
            level_k=params.root_of_unity_k,
            closure=params.closure,
            invariant_type=params.invariant_type,
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=(0,),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(1, rep.total_logical_qubits)),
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

    bw, n, knot_lbl = resolve_knot_or_braid(
        knot=params.knot,
        braid_word=params.braid_word,
        num_strands=params.num_strands,
        closure=params.closure,
    )

    theta_expr: Any
    if params.evaluation_angle is not None:
        theta_expr = params.evaluation_angle
    elif hp.symbolic_parameters:
        theta_expr = sp.Symbol("theta", real=True)
    else:
        theta_expr = 2.0 * math.pi / params.root_of_unity_k

    is_symbolic = isinstance(theta_expr, sp.Basic) and len(theta_expr.free_symbols) > 0
    theta_float = None if is_symbolic else float(theta_expr)

    shot_info = estimate_ajl_shot_complexity(n, closure=params.closure, level_k=params.root_of_unity_k, error_budget=hp.error_budget)
    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "invariant_type": params.invariant_type,
        "closure": params.closure,
        "quadrature": params.quadrature,
        "knot_label": knot_lbl,
        "num_strands": n,
        "num_crossings": len(bw),
        "shot_complexity_profile": shot_info,
    }
    sym_cache: dict[str, Parameter] = {}

    # ------------------------------------------------------------------
    # Method 1: ajl_step_local (Controlled Local Step-Qubit Hadamard Test)
    # ------------------------------------------------------------------
    if method == "ajl_step_local":
        m_sys = max(1, n - 1)
        needs_bath = params.closure == "trace"
        tot_q = 1 + (2 * m_sys if needs_bath else m_sys)
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_sys))
        bath_w = list(range(1 + m_sys, 1 + 2 * m_sys)) if needs_bath else []

        if params.closure == "plat":
            # Plat path (1, 2, 1, 2, ..., 1) -> step bits (1, 0, 1, 0, ...)
            for idx in range(0, m_sys, 2):
                qc.x(sys_w[idx])
        else:
            _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
            w_arr = np.zeros(1 << m_sys, dtype=float)
            for z in range(1 << m_sys):
                bits = tuple((z >> (m_sys - 1 - b)) & 1 for b in range(m_sys))
                p = step_bits_to_path(bits)
                if is_valid_ajl_path(p, params.root_of_unity_k):
                    w_arr[z] = lam[p[-1]] / lam[1]
            _prepare_purified_weights_qiskit(qc, sys_w, bath_w, w_arr)

        qc.h(probe_w)
        for g in bw:
            i_gen = abs(g)
            eps_s = 1 if g > 0 else -1
            if i_gen == 1:
                # Exact symbolic/numeric 1-qubit gate: diag(A, -A^-3) = exp(i eps theta/4) RZ(eps * (theta - pi))
                rz_ang = _sympy_to_qiskit_param(eps_s * (theta_expr - math.pi), sym_cache)
                ph_ang = _sympy_to_qiskit_param(0.25 * eps_s * theta_expr, sym_cache)
                # Controlled-RZ(rz_ang) + Phase(ph_ang) on probe_w:
                qc.p(ph_ang, probe_w)
                qc.rz(0.5 * rz_ang, sys_w[0])
                qc.cx(probe_w, sys_w[0])
                qc.rz(-0.5 * rz_ang, sys_w[0])
                qc.cx(probe_w, sys_w[0])
            else:
                if is_symbolic:
                    raise ValueError(
                        "Symbolic evaluation_angle in Qiskit supports 2-strand braids (generator sigma_1); "
                        "bind numeric angle for >=3-strand multi-qubit step gates."
                    )
                loc_qs, r_loc = build_step_local_generator_matrix(
                    i_gen, n, params.root_of_unity_k, theta_override=theta_float
                )
                if eps_s < 0:
                    r_loc = r_loc.conj().T
                _append_big_endian_unitary_qiskit(
                    qc, [sys_w[q] for q in loc_qs], r_loc, ctrl_wire=probe_w, ctrl_val=1, label=f"R{g}"
                )

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        data_qs: tuple[int, ...] = (probe_w,) if params.register_mode == "dqc1_probe" else tuple([probe_w] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 2: ajl_control_free (Vacuum-Reference Control-Free Interferometer)
    # ------------------------------------------------------------------
    elif method == "ajl_control_free":
        if is_symbolic:
            raise ValueError("ajl_control_free requires concrete evaluation_angle; use method='ajl_step_local' for symbolic IR.")
        # Ensure m_sys >= 2 when closure == 'trace' so |11...1> is strictly outside valid paths!
        eff_n = max(3, n) if params.closure == "trace" else n
        m_sys = max(1, eff_n - 1)
        _, A, _, lam = ajl_root_constants(params.root_of_unity_k, theta_override=theta_float)

        if params.closure == "plat" and eff_n == 2:
            # On B_2 plat (m_sys=1): |0> is path (1,2,3) with eig A^eps (for k>=4), |1> is plat path (1,2,1)!
            qc = QuantumCircuit(2, name=config.name)
            probe_w, s0 = 0, 1
            qc.h(probe_w)
            qc.cx(probe_w, s0)  # |0>_P |0>_S + |1>_P |1>_S
            vac_phase = 0.0
            for g in bw:
                eps_s = 1 if g > 0 else -1
                _, r_loc = build_step_local_generator_matrix(1, 2, params.root_of_unity_k, theta_override=theta_float)
                if eps_s < 0:
                    r_loc = r_loc.conj().T
                _append_big_endian_unitary_qiskit(qc, [s0], r_loc, label=f"R{g}")
                vac_phase += float(cmath.phase(A**eps_s))
            if abs(vac_phase) > 1e-14:
                qc.p(vac_phase, probe_w)
            qc.cx(probe_w, s0)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            data_qs = (0,) if params.register_mode == "dqc1_probe" else (0, 1)
            disc_qs = (1,) if params.register_mode == "dqc1_probe" else ()
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)

        elif params.closure == "plat":
            # General 2m-strand plat: |vac> = |11...1>_S, |plat> = |1010...1>_S
            tot_q = 1 + m_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + m_sys))
            for w in sys_w:
                qc.x(w)  # initialize |11...1>_S
            qc.h(probe_w)
            for odd_idx in range(1, m_sys, 2):
                qc.cx(probe_w, sys_w[odd_idx])

            vac_phase = 0.0
            eig_r1 = float(cmath.phase(-1.0 / (A**3)))
            eig_ra = float(cmath.phase(A))
            for g in bw:
                i_gen = abs(g)
                eps_s = 1 if g > 0 else -1
                loc_qs, r_loc = build_step_local_generator_matrix(i_gen, eff_n, params.root_of_unity_k, theta_override=theta_float)
                if eps_s < 0:
                    r_loc = r_loc.conj().T
                _append_big_endian_unitary_qiskit(qc, [sys_w[q] for q in loc_qs], r_loc, label=f"R{g}")
                vac_phase += eps_s * (eig_r1 if i_gen == 1 else eig_ra)

            if abs(vac_phase) > 1e-14:
                qc.p(vac_phase, probe_w)
            for odd_idx in range(1, m_sys, 2):
                qc.cx(probe_w, sys_w[odd_idx])
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
            disc_qs = tuple(sys_w) if params.register_mode == "dqc1_probe" else ()
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)

        else:
            # Trace closure: |vac> = |11...1>_S |11...1>_B, T = V_markov * X^{\otimes 2 m_sys}
            # Note: if n == 2 (padded to eff_n=3, m_sys=2), restrict to q_1 = 0 so paths have length 2!
            tot_q = 1 + 2 * m_sys
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + m_sys))
            bath_w = list(range(1 + m_sys, 1 + 2 * m_sys))

            w_arr = np.zeros(1 << m_sys, dtype=float)
            for z in range(1 << m_sys):
                bits = tuple((z >> (m_sys - 1 - b)) & 1 for b in range(m_sys))
                if n == 2 and bits[1] != 0:
                    continue
                p_full = step_bits_to_path(bits)
                p_check = p_full[: n + 1]
                if is_valid_ajl_path(p_check, params.root_of_unity_k):
                    w_arr[z] = lam[p_check[-1]] / lam[1]

            # Build T: maps |11...1>_{SB} -> |Psi_Markov>_{SB}
            prep_sys = build_mottonen_prep_circuit(np.sqrt(w_arr), name="MarkovPrep")
            t_qc = QuantumCircuit(2 * m_sys, name="VacToMarkov")
            for w in range(2 * m_sys):
                t_qc.x(w)
            t_qc.compose(prep_sys, qubits=list(reversed(range(m_sys))), inplace=True)
            for idx in range(m_sys):
                t_qc.cx(idx, m_sys + idx)
            c_t = t_qc.to_gate(label="T_prep").control(1)
            c_t_dg = t_qc.inverse().to_gate(label="T_prep_dg").control(1)

            for w in sys_w + bath_w:
                qc.x(w)
            qc.h(probe_w)
            qc.append(c_t, [probe_w] + sys_w + bath_w)

            vac_phase = 0.0
            eig_r1 = float(cmath.phase(-1.0 / (A**3)))
            eig_ra = float(cmath.phase(A))
            for g in bw:
                i_gen = abs(g)
                eps_s = 1 if g > 0 else -1
                loc_qs, r_loc = build_step_local_generator_matrix(i_gen, eff_n, params.root_of_unity_k, theta_override=theta_float)
                if eps_s < 0:
                    r_loc = r_loc.conj().T
                _append_big_endian_unitary_qiskit(qc, [sys_w[q] for q in loc_qs], r_loc, label=f"R{g}")
                vac_phase += eps_s * (eig_r1 if i_gen == 1 else eig_ra)

            if abs(vac_phase) > 1e-14:
                qc.p(vac_phase, probe_w)
            qc.append(c_t_dg, [probe_w] + sys_w + bath_w)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
            disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 3: fibonacci_anyon_braiding (Compact Fusion-Tree Basis [41, 42])
    # ------------------------------------------------------------------
    elif method == "fibonacci_anyon_braiding":
        paths = enumerate_ajl_paths(n, params.root_of_unity_k, closure=params.closure)
        gens = build_compact_ajl_generators(paths, n, params.root_of_unity_k)
        _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
        m_q = max(1, int(math.ceil(math.log2(max(2, len(paths))))))
        needs_bath = params.closure == "trace"
        tot_q = 1 + (2 * m_q if needs_bath else m_q)
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        bath_w = list(range(1 + m_q, 1 + 2 * m_q)) if needs_bath else []

        if params.closure == "plat":
            plat_path = tuple(1 if s % 2 == 0 else 2 for s in range(n + 1))
            p_idx = paths.index(plat_path)
            for b in range(m_q):
                if (p_idx >> (m_q - 1 - b)) & 1:
                    qc.x(sys_w[b])
        else:
            w_arr = np.zeros(1 << m_q, dtype=float)
            for idx, p in enumerate(paths):
                w_arr[idx] = lam[p[-1]] / lam[1]
            _prepare_purified_weights_qiskit(qc, sys_w, bath_w, w_arr)

        qc.h(probe_w)
        for g in bw:
            r_mat = gens[abs(g)] if g > 0 else gens[abs(g)].conj().T
            _append_big_endian_unitary_qiskit(qc, sys_w, r_mat, ctrl_wire=probe_w, ctrl_val=1, label=f"AnyonR{g}")
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        diagnostics["fusion_basis_dimension"] = len(paths)
        diagnostics["compact_system_qubits"] = m_q
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 4: dqc1_shor_jordan (One-Clean-Qubit DQC1 Trace Closure [83])
    # ------------------------------------------------------------------
    elif method == "dqc1_shor_jordan":
        if params.closure != "trace":
            raise ValueError("dqc1_shor_jordan implements the DQC1-complete trace closure [Shor & Jordan, Zoo #83].")
        paths = enumerate_ajl_paths(n, params.root_of_unity_k, closure="trace")
        gens = build_compact_ajl_generators(paths, n, params.root_of_unity_k)
        _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
        m_q = max(1, int(math.ceil(math.log2(max(2, len(paths))))))
        # Add 1 maximally mixed weight-trace wire q_w -> total mixed wires = m_q + 1
        m_mix = m_q + 1
        tot_q = 1 + 2 * m_mix
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        wt_w = 1 + m_q
        mix_w = sys_w + [wt_w]
        bath_w = list(range(1 + m_mix, 1 + 2 * m_mix))

        # Pure DQC1 state: 1 clean qubit |0> + maximally mixed I / 2^{m_mix} via Bell pairs!
        for sw, bw_wire in zip(mix_w, bath_w):
            qc.h(sw)
            qc.cx(sw, bw_wire)

        w_raw = [lam[p[-1]] / lam[1] for p in paths]
        w_max = max(w_raw, default=1.0)
        thetas = np.full(1 << m_q, math.pi, dtype=float)  # trace(Ry(pi)) = 0 on padded invalid indices!
        for idx, wv in enumerate(w_raw):
            thetas[idx] = 2.0 * math.acos(min(1.0, max(0.0, wv / w_max)))

        # Build diagonal multiplexed Ry(thetas[z]) on wt_w controlled on sys_w
        wt_unitary = np.zeros((1 << m_mix, 1 << m_mix), dtype=complex)
        for z in range(1 << m_q):
            c_t = math.cos(0.5 * thetas[z])
            s_t = math.sin(0.5 * thetas[z])
            wt_unitary[2 * z, 2 * z] = c_t
            wt_unitary[2 * z, 2 * z + 1] = -s_t
            wt_unitary[2 * z + 1, 2 * z] = s_t
            wt_unitary[2 * z + 1, 2 * z + 1] = c_t

        qc.h(probe_w)
        _append_big_endian_unitary_qiskit(qc, mix_w, wt_unitary, ctrl_wire=probe_w, ctrl_val=1, label="DQC1_Weight")
        for g in bw:
            r_mat = gens[abs(g)] if g > 0 else gens[abs(g)].conj().T
            _append_big_endian_unitary_qiskit(qc, sys_w, r_mat, ctrl_wire=probe_w, ctrl_val=1, label=f"DQC1_R{g}")
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + [wt_w] + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 5: wocjan_yard_homfly (Iwahori–Hecke SU(N)_k HOMFLY-PT [93])
    # ------------------------------------------------------------------
    elif method == "wocjan_yard_homfly":
        k_wzw = max(2, params.root_of_unity_k - params.homfly_rank_n)
        paths_h, gens_h, weights_h, _, _ = build_wocjan_yard_hecke_model(
            n, rank_n=params.homfly_rank_n, level_k=k_wzw
        )
        m_q = max(1, int(math.ceil(math.log2(max(2, len(paths_h))))))
        tot_q = 1 + 2 * m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        bath_w = list(range(1 + m_q, 1 + 2 * m_q))

        w_pad = np.zeros(1 << m_q, dtype=float)
        w_pad[: len(weights_h)] = weights_h
        _prepare_purified_weights_qiskit(qc, sys_w, bath_w, w_pad)

        qc.h(probe_w)
        for g in bw:
            g_mat = gens_h[abs(g)] if g > 0 else gens_h[abs(g)].conj().T
            _append_big_endian_unitary_qiskit(qc, sys_w, g_mat, ctrl_wire=probe_w, ctrl_val=1, label=f"HeckeG{g}")
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        diagnostics["hecke_path_dimension"] = len(paths_h)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 6: planar_tutte_potts (Planar Tutte / Q-State Potts [3])
    # ------------------------------------------------------------------
    elif method == "planar_tutte_potts":
        n_v, edges, g_lbl = resolve_planar_graph(params.planar_graph)
        b_per_v = 1 if params.potts_states_q == 2 else 2
        m_sys = n_v * b_per_v
        tot_q = 1 + m_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_sys))
        phi = float(params.potts_angle)

        for w in sys_w:
            qc.h(w)
        qc.h(probe_w)

        for u_v, v_v in edges:
            if b_per_v == 1:
                # Controlled exp(i phi delta_{s_u, s_v}) = C-Phase(phi/2) * C-RZZ(-phi)
                qu, qv = sys_w[u_v], sys_w[v_v]
                qc.p(0.5 * phi, probe_w)
                qc.cx(qu, qv)
                qc.crz(-phi, probe_w, qv)
                qc.cx(qu, qv)
            else:
                # Q = 4 Potts: controlled phase exp(i phi) iff 2-bit spin(u) == 2-bit spin(v)
                u0, u1 = sys_w[2 * u_v], sys_w[2 * u_v + 1]
                v0, v1 = sys_w[2 * v_v], sys_w[2 * v_v + 1]
                mat16 = np.eye(16, dtype=complex)
                for s_val in range(4):
                    idx_eq = (s_val << 2) | s_val
                    mat16[idx_eq, idx_eq] = cmath.exp(1j * phi)
                _append_big_endian_unitary_qiskit(
                    qc, [u0, u1, v0, v1], mat16, ctrl_wire=probe_w, ctrl_val=1, label="Potts4Edge"
                )

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        diagnostics["planar_graph_label"] = g_lbl
        diagnostics["num_graph_vertices"] = n_v
        diagnostics["num_graph_edges"] = len(edges)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple(sys_w) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 7: quantum_double_finite_group (Drinfeld D(G) Braiding [174])
    # ------------------------------------------------------------------
    elif method == "quantum_double_finite_group":
        g_ord, b_q, r2 = build_quantum_double_r_matrix(params.quantum_double_group, cocycle_twist=params.cocycle_twist)
        m_sys = n * b_q
        tot_q = 1 + 2 * m_sys
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_sys))
        bath_w = list(range(1 + m_sys, 1 + 2 * m_sys))

        if g_ord < (1 << b_q):
            # Control-free vacuum-anchor on |11...1>_S |11...1>_B (eigenvalue +1 under R_{D(G)}!):
            # Only 4-qubit controlled per-strand prep + uncontrolled 6-qubit R-matrices!
            w_strand = np.zeros(1 << b_q, dtype=float)
            w_strand[:g_ord] = 1.0
            prep_1s = build_mottonen_prep_circuit(np.sqrt(w_strand), name="DGPrep")
            ps_qc = QuantumCircuit(b_q, name="VacToG")
            for q_i in range(b_q):
                ps_qc.x(q_i)
            ps_qc.compose(prep_1s, qubits=list(reversed(range(b_q))), inplace=True)
            c_ps = ps_qc.to_gate(label="VacToG").control(1)
            c_ps_dg = ps_qc.inverse().to_gate(label="VacToG_dg").control(1)

            for sw in sys_w:
                qc.x(sw)
            qc.h(probe_w)
            for s_idx in range(n):
                s_slice = sys_w[s_idx * b_q : (s_idx + 1) * b_q]
                b_slice = bath_w[s_idx * b_q : (s_idx + 1) * b_q]
                qc.append(c_ps, [probe_w] + s_slice)
                for sw, bw_wire in zip(s_slice, b_slice):
                    qc.cx(sw, bw_wire)

            for g in bw:
                i_s = abs(g) - 1
                r_use = r2 if g > 0 else r2.conj().T
                pair_wires = sys_w[i_s * b_q : (i_s + 2) * b_q]
                _append_big_endian_unitary_qiskit(qc, pair_wires, r_use, label=f"DG_R{g}")

            for s_idx in range(n):
                s_slice = sys_w[s_idx * b_q : (s_idx + 1) * b_q]
                b_slice = bath_w[s_idx * b_q : (s_idx + 1) * b_q]
                for sw, bw_wire in zip(s_slice, b_slice):
                    qc.cx(sw, bw_wire)
                qc.append(c_ps_dg, [probe_w] + s_slice)
        else:
            for sw, bw_wire in zip(sys_w, bath_w):
                qc.h(sw)
                qc.cx(sw, bw_wire)
            qc.h(probe_w)
            for g in bw:
                i_s = abs(g) - 1
                r_use = r2 if g > 0 else r2.conj().T
                pair_wires = sys_w[i_s * b_q : (i_s + 2) * b_q]
                _append_big_endian_unitary_qiskit(qc, pair_wires, r_use, ctrl_wire=probe_w, ctrl_val=1, label=f"DG_R{g}")

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 8 & 9: Khovanov Homology Hodge Laplacian QPE & QSVT [510, 511]
    # ------------------------------------------------------------------
    elif method in ("khovanov_hodge_qpe", "khovanov_hodge_qsvt"):
        ham_hodge, h_meta = build_khovanov_hodge_hamiltonian(
            bw, n, homological_degree=params.homological_degree, quantum_grading=params.quantum_grading
        )
        m_h = int(h_meta["num_hodge_qubits"])
        gap = float(h_meta["hodge_spectral_gap"])
        lam_max = max(float(h_meta["pad_penalty"]), ham_hodge.one_norm, 1.0)

        if method == "khovanov_hodge_qpe":
            m_pe = int(hp.qpe_ancillas or max(3, int(math.ceil(math.log2(max(4.0, 2.5 * lam_max / max(gap, 0.25)))))))
            tot_q = 1 + m_pe + 2 * m_h
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            pe_w = list(range(1, 1 + m_pe))
            sys_w = list(range(1 + m_pe, 1 + m_pe + m_h))
            bath_w = list(range(1 + m_pe + m_h, 1 + m_pe + 2 * m_h))

            if hp.prethermalize_beta > 1e-12:
                th_sub = tqg.build_thermal_state_subroutine(
                    ham_hodge,
                    beta=hp.prethermalize_beta,
                    thermal_representation="purified",
                    method="mps_sequential" if m_h <= 4 else "qite",
                    error_budget=max(1e-5, 0.25 * hp.error_budget),
                )
                qc.compose(th_sub.to_qiskit_circuit(), qubits=sys_w + bath_w, inplace=True)
            else:
                for sw, bw_wire in zip(sys_w, bath_w):
                    qc.h(sw)
                    qc.cx(sw, bw_wire)

            t0 = 1.5 * math.pi / lam_max
            h_sim_method = "exact_matrix" if (hp.trotter_steps is None and m_h <= 4) else "commuting_trotter"
            for w in pe_w:
                qc.h(w)
            for b_idx in range(m_pe):
                power = 1 << (m_pe - 1 - b_idx)
                u_sub = tqg.build_hamiltonian_subroutine(
                    ham_hodge,
                    time=power * t0,
                    method=h_sim_method,
                    suzuki_order=hp.suzuki_order,
                    trotter_steps=hp.trotter_steps,
                    error_budget=max(1e-5, hp.error_budget / max(2, 1 << m_pe)),
                    num_ctrl_qubits=1,
                )
                qc.compose(u_sub.to_qiskit_circuit(), qubits=[pe_w[b_idx]] + sys_w, inplace=True)

            qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_w)))
            # Flip probe_w from |1> to |0> iff pe_w == 00...0 (zero-mode harmonic kernel!)
            qc.x(probe_w)
            for w in pe_w:
                qc.x(w)
            qc.mcx(pe_w, probe_w)
            for w in pe_w:
                qc.x(w)

            diagnostics["qpe_ancillas_used"] = m_pe
            data_qs = (0,)
            disc_qs = tuple(pe_w + sys_w + bath_w)
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)

        else:
            # Single-Ancilla GQSP Binomial-Chebyshev Kernel Filter on z = exp(-i tau_0 H_Hodge)!
            d_qsvt = int(hp.qsvt_degree or estimate_khovanov_qsvt_degree(gap, lam_max, hp.error_budget))
            eta = 1e-4
            coeffs = np.array(
                [(1.0 - eta) * math.comb(2 * d_qsvt, d_qsvt + r) / (4.0**d_qsvt) for r in range(-d_qsvt, d_qsvt + 1)],
                dtype=complex,
            )
            r_gates = compute_gqsp_su2_gates(coeffs)

            tot_q = 1 + 2 * m_h
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + m_h))
            bath_w = list(range(1 + m_h, 1 + 2 * m_h))

            if hp.prethermalize_beta > 1e-12:
                th_sub = tqg.build_thermal_state_subroutine(
                    ham_hodge,
                    beta=hp.prethermalize_beta,
                    thermal_representation="purified",
                    method="mps_sequential" if m_h <= 4 else "qite",
                    error_budget=max(1e-5, 0.25 * hp.error_budget),
                )
                qc.compose(th_sub.to_qiskit_circuit(), qubits=sys_w + bath_w, inplace=True)
            else:
                for sw, bw_wire in zip(sys_w, bath_w):
                    qc.h(sw)
                    qc.cx(sw, bw_wire)

            tau0 = math.pi / lam_max
            h_sim_method = "exact_matrix" if (hp.trotter_steps is None and m_h <= 4) else "commuting_trotter"
            u_step = tqg.build_hamiltonian_subroutine(
                ham_hodge,
                time=tau0,
                method=h_sim_method,
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=max(1e-5, hp.error_budget / max(1, 2 * d_qsvt)),
            )
            c_step_0 = u_step.controlled(num_ctrl_qubits=1, ctrl_state=0).to_qiskit_circuit()
            u_init_bwd = tqg.build_hamiltonian_subroutine(
                ham_hodge,
                time=-d_qsvt * tau0,
                method=h_sim_method,
                suzuki_order=hp.suzuki_order,
                trotter_steps=(hp.trotter_steps * max(1, d_qsvt)) if hp.trotter_steps is not None else None,
                error_budget=max(1e-5, 0.25 * hp.error_budget),
            ).to_qiskit_circuit()

            qc.compose(u_init_bwd, qubits=sys_w, inplace=True)
            qc.append(UnitaryGate(r_gates[0], label="GQSP_R0"), [probe_w])
            for idx in range(1, len(r_gates)):
                qc.compose(c_step_0, qubits=[probe_w] + sys_w, inplace=True)
                qc.append(UnitaryGate(r_gates[idx], label=f"GQSP_R{idx}"), [probe_w])

            diagnostics["qsvt_degree_used"] = d_qsvt
            data_qs = (0,)
            disc_qs = tuple(sys_w + bath_w)
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 10: swap_twirled_jones_norm (|V_L|^2 / Turaev–Viro Norm Test)
    # ------------------------------------------------------------------
    elif method == "swap_twirled_jones_norm":
        paths = enumerate_ajl_paths(n, params.root_of_unity_k, closure=params.closure)
        gens = build_compact_ajl_generators(paths, n, params.root_of_unity_k)
        _, _, _, lam = ajl_root_constants(params.root_of_unity_k)
        m_q = max(1, int(math.ceil(math.log2(max(2, len(paths))))))

        if params.closure == "plat":
            # Two-copy SWAP test on U|plat> vs |plat> -> <Z_probe> = |<plat|U|plat>|^2!
            tot_q = 1 + 2 * m_q
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            s1 = list(range(1, 1 + m_q))
            s2 = list(range(1 + m_q, 1 + 2 * m_q))
            plat_path = tuple(1 if s % 2 == 0 else 2 for s in range(n + 1))
            p_idx = paths.index(plat_path)
            for b in range(m_q):
                if (p_idx >> (m_q - 1 - b)) & 1:
                    qc.x(s1[b])
                    qc.x(s2[b])
            for g in bw:
                r_mat = gens[abs(g)] if g > 0 else gens[abs(g)].conj().T
                _append_big_endian_unitary_qiskit(qc, s1, r_mat, label=f"R{g}")
            qc.h(probe_w)
            for q1, q2 in zip(s1, s2):
                qc.cswap(probe_w, q1, q2)
            qc.h(probe_w)
            data_qs = (0,)
            disc_qs = tuple(s1 + s2)
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)
        else:
            # Doubled controlled trace on two independent Markov copies: Re(tr_M(U) * tr_M(U^\dagger)) = |tr_M(U)|^2!
            tot_q = 1 + 4 * m_q
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            s1 = list(range(1, 1 + m_q))
            b1 = list(range(1 + m_q, 1 + 2 * m_q))
            s2 = list(range(1 + 2 * m_q, 1 + 3 * m_q))
            b2 = list(range(1 + 3 * m_q, 1 + 4 * m_q))
            w_arr = np.zeros(1 << m_q, dtype=float)
            for idx, p in enumerate(paths):
                w_arr[idx] = lam[p[-1]] / lam[1]
            _prepare_purified_weights_qiskit(qc, s1, b1, w_arr)
            _prepare_purified_weights_qiskit(qc, s2, b2, w_arr)
            qc.h(probe_w)
            for g in bw:
                r_mat = gens[abs(g)] if g > 0 else gens[abs(g)].conj().T
                _append_big_endian_unitary_qiskit(qc, s1, r_mat, ctrl_wire=probe_w, ctrl_val=1, label=f"R{g}")
            for g in reversed(bw):
                r_dg = gens[abs(g)].conj().T if g > 0 else gens[abs(g)]
                _append_big_endian_unitary_qiskit(qc, s2, r_dg, ctrl_wire=probe_w, ctrl_val=1, label=f"Rdg{g}")
            qc.h(probe_w)
            data_qs = (0,)
            disc_qs = tuple(s1 + b1 + s2 + b2)
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    else:
        raise ValueError(f"Unsupported Knot Invariants synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and n <= 8 and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_knot_reference(params, hp, method=method))

    if params.num_ctrl_qubits > 0:
        c_gate = qc.to_gate(label=config.name).control(
            num_ctrl_qubits=params.num_ctrl_qubits,
            ctrl_state=params.ctrl_state,
        )
        c_qc = QuantumCircuit(params.num_ctrl_qubits + qc.num_qubits, name=f"c_{config.name}")
        c_qc.append(c_gate, list(range(c_qc.num_qubits)))
        qc = c_qc
        data_qs = tuple(range(params.num_ctrl_qubits)) + tuple(q + params.num_ctrl_qubits for q in data_qs)
        ancilla_contract = AncillaContract(
            ancilla_qubits=tuple(q + params.num_ctrl_qubits for q in ancilla_contract.ancilla_qubits),
            post_select_state=ancilla_contract.post_select_state,
            subnormalization=ancilla_contract.subnormalization,
            discard_qubits=tuple(q + params.num_ctrl_qubits for q in ancilla_contract.discard_qubits),
        )

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized_qc = qiskit_plugin.optimize_circuit(qc, config.compilation)
    if config.compilation.wrap_as_gate:
        wrapped = QuantumCircuit(optimized_qc.num_qubits, name=config.name)
        wrapped.append(optimized_qc.to_gate(label=config.name), list(range(optimized_qc.num_qubits)))
        optimized_qc = wrapped

    ir = qiskit_to_ir(
        optimized_qc,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=ancilla_contract,
        optimization_level=0,
        metadata={
            "method": method,
            "invariant_type": params.invariant_type,
            "closure": params.closure,
        },
    )
    return CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
