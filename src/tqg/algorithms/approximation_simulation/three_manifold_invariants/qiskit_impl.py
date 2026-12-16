"""Native Qiskit synthesis engine for *Three-Manifold Invariants* (`three_manifold_invariants`).

Implements 10 composable topological, spin-network, gauge-theoretic, and cohomological synthesis
strategies grounded in the Quantum Algorithm Zoo entry and its cited literature:
1. ``ajkr_heegaard_concise``: Control-free vacuum-anchor Heegaard interferometer eliminating probe
   controls across Lickorish Dehn twists whenever $\\dim \\mathcal{H}(\\Sigma_g) < 2^m$ [Alagic, Jordan,
   König & Reichardt (2010), Zoo #129].
2. ``heegaard_hadamard_wrt``: Controlled Lickorish Dehn-twist Hadamard interferometer for WRT and
   Turaev–Viro invariants with exact symbolic ``SymPy`` ``twist_angle`` support [Zoo #129, #41, #42].
3. ``heegaard_swap_turaev_viro``: Phase-insensitive two-copy SWAP overlap circuit directly estimating
   $\\mathrm{TV}_{\\mathcal{C}}(H_g \\cup_h H_g) = |\\langle \\Omega_g | U(h) | \\Omega_g \\rangle|^2$ in a single quadrature [Zoo #129].
4. ``gmr_surgery_spin_network``: Coherent Kirby $\\Omega$-color $q$-deformed $SU(2)_q$ quantum spin-network
   evaluator for framed-link Dehn surgery WRT invariants $\\tau_r(M_L)$ [Garnerone, Marzuoli & Rasetti
   (2009), Zoo #114; Kauffman & Lomonaco (2007), Zoo #115].
5. ``fibonacci_heegaard_compact``: Compact Fibonacci Modular Tensor Category ($\\mathrm{Fib}$) spine
   encoding ($\\lceil \\log_2 \\dim \\mathcal{H}_{\\mathrm{Fib}}(\\Sigma_g) \\rceil$ qubits) [Zoo #129, #41, #42].
6. ``dqc1_mapping_torus``: One-Clean-Qubit ($\\mathsf{DQC1}$-complete) Mapping Torus trace evaluator
   for $Z_{\\mathcal{C}}(M_h) = \\mathrm{Tr}_{\\mathcal{H}(\\Sigma_g)}(\\rho_{\\mathcal{C}}(h))$ [Jordan & Alagic (2011)].
7. ``turaev_viro_triangulation``: Coherent edge-coloring quantum $6j$-symbol state-sum interferometer
   for triangulated 3-manifolds [Turaev & Viro (1992); Zoo #115].
8. ``dijkgraaf_witten_gauge``: Finite-group flat-$G$-bundle holonomy & 3-cocycle circuit for
   Dijkgraaf–Witten gauge invariants $Z_{\\mathrm{DW}}^{G, \\omega}(M)$ ($G \\in \\{\\mathbb{Z}_m, S_3\\}$) [Dijkgraaf & Witten 1990].
9. ``manifold_hodge_qsvt``: Single-Ancilla GQSP/QSVT binomial-Chebyshev kernel filter on the 3-manifold
   de Rham–Hodge Laplacian $\\Delta_p$ with optional Gibbs pre-thermalization [Cade & Crichigno, Zoo #510].
10. ``manifold_hodge_qpe``: Coherent QPE harmonic zero-mode projector on $\\Delta_p$ estimating 3-manifold
    cohomology Betti numbers $b_p(M) = \\dim H^p(M; \\mathbb{R})$ ($p \\in \\{0, 1, 2, 3\\}$) [Zoo #510].
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, QFTGate, UCRYGate, UnitaryGate

from tqg.algorithms.approximation_simulation.knot_invariants.spec import estimate_khovanov_qsvt_degree
from tqg.algorithms.approximation_simulation.three_manifold_invariants.common import (
    build_dijkgraaf_witten_holonomy_model,
    build_kirby_surgery_spin_network_model,
    build_lickorish_generator_unitary,
    build_manifold_hodge_hamiltonian,
    build_mc_word_unitary,
    build_triangulation_state_sum_amplitudes,
    compute_exact_three_manifold_reference,
    enumerate_surface_fusion_basis,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.spec import (
    ThreeManifoldHyperparams,
    ThreeManifoldParams,
    estimate_manifold_shot_complexity,
    resolve_manifold_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.gqsp import compute_gqsp_su2_gates
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "three_manifold_invariants"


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


def _append_controlled_diagonal_big_endian_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    diag_big: np.ndarray,
) -> None:
    """Synthesize controlled-$\\mathrm{diag}(d_0, \\dots, d_{2^m-1})$ in $O(2^m)$ gates via `DiagonalGate`."""
    ctrl_big = [probe_w] + list(sys_wires)
    full_big = [complex(1.0)] * len(diag_big) + [complex(v) for v in diag_big]
    qc.append(DiagonalGate(full_big), list(reversed(ctrl_big)))


def _append_controlled_sub_unitary_diagonal_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_wires: Sequence[int],
    rot_wire: int,
    entries_big: Sequence[complex],
) -> None:
    """Synthesize exact unitary dilation of controlled-$\\mathrm{diag}(c_0, \\dots, c_{2^m-1})$ ($|c_z| \\le 1$)
    in $O(2^m)$ gates using `DiagonalGate` + `UCRYGate` on auxiliary wire `rot_wire` initialized in $|0\\rangle$.
    """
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


def _append_big_endian_unitary_qiskit(
    qc: QuantumCircuit,
    wires: Sequence[int],
    mat_big: np.ndarray,
    *,
    ctrl_wire: int | None = None,
    ctrl_val: int = 1,
    label: str = "U_3m",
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
) -> None:
    amps = np.sqrt(np.maximum(0.0, weights))
    prep_sys = build_mottonen_prep_circuit(amps, name="KirbyPrep")
    sub_qc = QuantumCircuit(len(sys_wires) + len(bath_wires), name="PurifiedKirby")
    sub_qc.compose(prep_sys, qubits=list(reversed(range(len(sys_wires)))), inplace=True)
    for idx in range(len(bath_wires)):
        sub_qc.cx(idx, len(sys_wires) + idx)
    qc.compose(sub_qc, qubits=list(sys_wires) + list(bath_wires), inplace=True)


def _append_controlled_symbolic_torus_twist_qiskit(
    qc: QuantumCircuit,
    probe_w: int,
    sys_w: Sequence[int],
    power: int,
    theta_expr: Any,
    modular_category: str,
    level_r: int,
    sym_cache: dict[str, Parameter],
) -> None:
    """Synthesize controlled-$T(\\theta)^{\\text{power}}$ using elementary symbolic `{p, rz, cx}` gates!"""
    if modular_category.lower().strip() in ("fibonacci", "fib", "so3") or len(sys_w) == 1:
        # 1-qubit Fibonacci T(theta)^p = diag(1, exp(i * p * theta))
        alpha = _sympy_to_qiskit_param(0.5 * power * theta_expr, sym_cache)
        qc.p(alpha, probe_w)
        qc.rz(alpha, sys_w[0])
        qc.cx(probe_w, sys_w[0])
        qc.rz(-alpha, sys_w[0])
        qc.cx(probe_w, sys_w[0])
        return

    if len(sys_w) == 2:
        # 2-qubit SU(2)_k (r = 4 or r = 5) diagonal twist exp(i * power * theta * a(a+2)/3) for a < r-1, 0 for padded
        phis = [
            (power * theta_expr * (a * (a + 2) / 3.0)) if a < (level_r - 1) else 0.0
            for a in range(4)
        ]
        # Exact 2-qubit Pauli-Z Walsh expansion: phi(z0, z1) = c00 + c10 (-1)^z0 + c01 (-1)^z1 + c11 (-1)^{z0^z1}
        c00 = 0.25 * (phis[0] + phis[1] + phis[2] + phis[3])
        c10 = 0.25 * (phis[0] + phis[1] - phis[2] - phis[3])
        c01 = 0.25 * (phis[0] - phis[1] + phis[2] - phis[3])
        c11 = 0.25 * (phis[0] - phis[1] - phis[2] + phis[3])

        # Controlled exp(i c00 I) = Phase(c00) on probe_w
        if c00 != 0:
            qc.p(_sympy_to_qiskit_param(c00, sym_cache), probe_w)
        # Note RZ(lam) = exp(-i lam/2 Z), so controlled exp(+i c Z) = controlled RZ(-2 c):
        for coeff, target_q in [(c10, sys_w[0]), (c01, sys_w[1])]:
            if coeff != 0:
                ang = _sympy_to_qiskit_param(-coeff, sym_cache)
                qc.rz(ang, target_q)
                qc.cx(probe_w, target_q)
                qc.rz(-ang, target_q)
                qc.cx(probe_w, target_q)
        if c11 != 0:
            ang11 = _sympy_to_qiskit_param(-c11, sym_cache)
            qc.cx(sys_w[0], sys_w[1])
            qc.rz(ang11, sys_w[1])
            qc.cx(probe_w, sys_w[1])
            qc.rz(-ang11, sys_w[1])
            qc.cx(probe_w, sys_w[1])
            qc.cx(sys_w[0], sys_w[1])
        return

    raise ValueError(
        "Symbolic twist_angle in Qiskit supports genus-1 Fibonacci (1-qubit) and SU(2)_{2,3} (r <= 5, 2-qubit) twists; "
        "bind numeric twist_angle for higher-level or higher-genus representations."
    )


def resolve_auto_manifold_method(
    params: ThreeManifoldParams,
    hp: ThreeManifoldHyperparams,
    resolved_spec: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    if params.invariant_type == "cohomology_betti":
        return "manifold_hodge_qsvt"
    if params.invariant_type == "dijkgraaf_witten":
        return "dijkgraaf_witten_gauge"
    pres = resolved_spec["presentation"]
    if pres == "triangulation":
        return "turaev_viro_triangulation"
    if pres == "surgery":
        return "gmr_surgery_spin_network"
    if pres == "mapping_torus":
        return "dqc1_mapping_torus"
    is_sym = (isinstance(params.twist_angle, sp.Basic) and len(params.twist_angle.free_symbols) > 0) or hp.symbolic_parameters
    if is_sym:
        return "heegaard_hadamard_wrt"
    if params.modular_category == "fibonacci":
        return "fibonacci_heegaard_compact"
    return "ajkr_heegaard_concise"


def compile_qiskit_three_manifold_invariants(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Three-Manifold Invariants* (`three_manifold_invariants`)."""
    import tqg

    params = ThreeManifoldParams.from_dict(config.parameters)
    hp = ThreeManifoldHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_manifold_specification(
        manifold=params.manifold,
        presentation=params.presentation,
        genus=params.genus,
        heegaard_word=params.heegaard_word,
        monodromy_word=params.monodromy_word,
        surgery_braid=params.surgery_braid,
        num_strands=params.num_strands,
        surgery_framings=params.surgery_framings,
        triangulation=params.triangulation,
    )
    method = resolve_auto_manifold_method(params, hp, resolved)
    pres = resolved["presentation"]

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_three_manifold_resources

        g_ro = int(resolved.get("genus", 2))
        n_tw = (
            sum(abs(p) for _, p in resolved.get("mc_word", []))
            if pres in ("heegaard", "mapping_torus")
            else len(resolved.get("braid_word", [1, 2, 3]))
        )
        rep = estimate_three_manifold_resources(
            genus=g_ro,
            num_twists_or_crossings=max(1, n_tw),
            level_r=params.root_of_unity_r,
            presentation=pres,
            invariant_type=params.invariant_type,
            modular_category="fibonacci" if method == "fibonacci_heegaard_compact" else params.modular_category,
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

    twist_expr: Any
    if params.twist_angle is not None:
        twist_expr = params.twist_angle
    elif hp.symbolic_parameters:
        twist_expr = sp.Symbol("theta", real=True)
    else:
        twist_expr = None

    is_symbolic = isinstance(twist_expr, sp.Basic) and len(twist_expr.free_symbols) > 0
    twist_float = float(twist_expr) if isinstance(twist_expr, (int, float)) else None

    eff_cat = "fibonacci" if method == "fibonacci_heegaard_compact" else params.modular_category
    shot_info = estimate_manifold_shot_complexity(
        presentation=pres,
        genus=int(resolved.get("genus", 1)),
        num_components=len(resolved.get("framings", [1])),
        level_r=params.root_of_unity_r,
        modular_category=eff_cat,
        normalization=params.normalization,
        error_budget=hp.error_budget,
    )

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "manifold_label": resolved["label"],
        "presentation": pres,
        "invariant_type": params.invariant_type,
        "modular_category": eff_cat,
        "root_of_unity_r": params.root_of_unity_r,
        "normalization": params.normalization,
        "quadrature": params.quadrature,
        "shot_complexity_profile": shot_info,
    }
    sym_cache: dict[str, Parameter] = {}

    # ------------------------------------------------------------------
    # Method 1 & 5: ajkr_heegaard_concise / fibonacci_heegaard_compact
    # ------------------------------------------------------------------
    if method in ("ajkr_heegaard_concise", "fibonacci_heegaard_compact"):
        if pres != "heegaard":
            raise ValueError(f"Method '{method}' requires presentation='heegaard' (got '{pres}').")
        if is_symbolic:
            raise ValueError(f"Method '{method}' requires numeric twist_angle; use 'heegaard_hadamard_wrt' for symbolic IR.")

        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states, _, factors = build_mc_word_unitary(
            g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
        )
        dim_h = len(states)
        m_q = max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        tot_q = 1 + m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))

        if dim_h < (1 << m_q):
            # Control-free vacuum anchor on |11...1>_S (strictly outside H(Sigma_g), where every U_t acts as +1!)
            for w in sys_w:
                qc.x(w)
            qc.h(probe_w)
            for w in sys_w:
                qc.cx(probe_w, w)
            # Apply factors in reverse matrix-multiplication order? Wait:
            # Recall U_tot = factor_0 @ factor_1 @ ... @ factor_{L-1}, so on |0>, factor_{L-1} acts FIRST!
            for g_name, pwr, step_u in reversed(factors):
                _append_big_endian_unitary_qiskit(qc, sys_w, step_u, label=f"{g_name}^{pwr}")
            for w in sys_w:
                qc.cx(probe_w, w)
            diagnostics["control_free_vacuum_anchor"] = True
        else:
            # dim_h == 2^{m_q}: standard controlled Lickorish gates on m_q qubits
            qc.h(probe_w)
            for g_name, pwr, step_u in reversed(factors):
                _append_big_endian_unitary_qiskit(
                    qc, sys_w, step_u, ctrl_wire=probe_w, ctrl_val=1, label=f"{g_name}^{pwr}"
                )
            diagnostics["control_free_vacuum_anchor"] = False

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        diagnostics["verlinde_dimension"] = dim_h
        diagnostics["surface_qubits"] = m_q
        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple(sys_w) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 2: heegaard_hadamard_wrt (Controlled Lickorish + Symbolic IR)
    # ------------------------------------------------------------------
    elif method == "heegaard_hadamard_wrt":
        if pres != "heegaard":
            raise ValueError(f"heegaard_hadamard_wrt requires presentation='heegaard' (got '{pres}').")
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states = enumerate_surface_fusion_basis(g_val, params.root_of_unity_r, eff_cat)
        dim_h = len(states)
        m_q = max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        tot_q = 1 + m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))

        qc.h(probe_w)
        if is_symbolic:
            if g_val != 1:
                raise ValueError("Symbolic twist_angle in Qiskit requires genus == 1 Heegaard words.")
            _, s_mat = build_lickorish_generator_unitary("S", 1, params.root_of_unity_r, eff_cat)
            for g_name, pwr in reversed(mc_w):
                if g_name == "S":
                    s_pow = np.linalg.matrix_power(s_mat if pwr > 0 else s_mat.conj().T, abs(pwr))
                    _append_big_endian_unitary_qiskit(qc, sys_w, s_pow, ctrl_wire=probe_w, ctrl_val=1, label=f"S^{pwr}")
                elif g_name == "a1":
                    _append_controlled_symbolic_torus_twist_qiskit(
                        qc, probe_w, sys_w, pwr, twist_expr, eff_cat, params.root_of_unity_r, sym_cache
                    )
                elif g_name == "b1":
                    # b1 = S^\dagger T S (S is self-adjoint real symmetric => S T S!)
                    _append_big_endian_unitary_qiskit(qc, sys_w, s_mat, label="S")
                    _append_controlled_symbolic_torus_twist_qiskit(
                        qc, probe_w, sys_w, pwr, twist_expr, eff_cat, params.root_of_unity_r, sym_cache
                    )
                    _append_big_endian_unitary_qiskit(qc, sys_w, s_mat.conj().T, label="S_dg")
        else:
            _, _, factors = build_mc_word_unitary(
                g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
            )
            for g_name, pwr, step_u in reversed(factors):
                _append_big_endian_unitary_qiskit(
                    qc, sys_w, step_u, ctrl_wire=probe_w, ctrl_val=1, label=f"{g_name}^{pwr}"
                )

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)
        diagnostics["verlinde_dimension"] = dim_h
        diagnostics["surface_qubits"] = m_q
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple(sys_w) if params.register_mode == "dqc1_probe" else ()
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 3: heegaard_swap_turaev_viro (Single-Circuit SWAP Test [129])
    # ------------------------------------------------------------------
    elif method == "heegaard_swap_turaev_viro":
        if pres != "heegaard":
            raise ValueError(f"heegaard_swap_turaev_viro requires presentation='heegaard' (got '{pres}').")
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states, _, factors = build_mc_word_unitary(
            g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
        )
        dim_h = len(states)
        m_q = max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        tot_q = 1 + 2 * m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        s1 = list(range(1, 1 + m_q))
        s2 = list(range(1 + m_q, 1 + 2 * m_q))

        for g_name, pwr, step_u in reversed(factors):
            _append_big_endian_unitary_qiskit(qc, s1, step_u, label=f"{g_name}^{pwr}")

        qc.h(probe_w)
        for q1, q2 in zip(s1, s2):
            qc.cswap(probe_w, q1, q2)
        qc.h(probe_w)

        diagnostics["verlinde_dimension"] = dim_h
        diagnostics["surface_qubits"] = m_q
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + s1)
        disc_qs = tuple((s1 if params.register_mode == "dqc1_probe" else []) + s2)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 4: gmr_surgery_spin_network (Kirby-Color WRT Surgery [114, 115])
    # ------------------------------------------------------------------
    elif method == "gmr_surgery_spin_network":
        if pres != "surgery":
            raise ValueError(f"gmr_surgery_spin_network requires presentation='surgery' (got '{pres}').")
        bw = resolved["braid_word"]
        n_s = int(resolved["num_strands"])
        fr = resolved["framings"]
        s_model = build_kirby_surgery_spin_network_model(bw, n_s, fr, level_r=params.root_of_unity_r)
        m_q = int(s_model["num_system_qubits"])
        u_kirby = s_model["unitary"]
        diag_entries = np.diag(u_kirby)
        is_diag = float(np.linalg.norm(u_kirby - np.diag(diag_entries))) < 1e-12
        use_dilation = (not is_diag) and (m_q >= 4)
        needs_bath = not (is_diag or use_dilation)

        tot_q = 1 + m_q + (m_q if needs_bath else 0) + (1 if use_dilation else 0)
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        bath_w = list(range(1 + m_q, 1 + 2 * m_q)) if needs_bath else []
        rot_extra = [1 + m_q + len(bath_w)] if use_dilation else []

        _prepare_purified_weights_qiskit(qc, sys_w, bath_w, s_model["weights"])
        qc.h(probe_w)
        if is_diag:
            _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, diag_entries)
        elif use_dilation:
            _append_controlled_sub_unitary_diagonal_qiskit(qc, probe_w, sys_w, rot_extra[0], list(diag_entries))
        else:
            _append_big_endian_unitary_qiskit(
                qc, sys_w, u_kirby, ctrl_wire=probe_w, ctrl_val=1, label="U_KirbySurgery"
            )
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        diagnostics["num_link_components"] = int(s_model["num_components"])
        diagnostics["linking_signature"] = int(s_model["signature"])
        diagnostics["spin_network_dimension"] = len(s_model["basis_states"])
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w + rot_extra)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 6: dqc1_mapping_torus (One-Clean-Qubit Mapping Torus [JA11])
    # ------------------------------------------------------------------
    elif method == "dqc1_mapping_torus":
        if pres != "mapping_torus":
            raise ValueError(f"dqc1_mapping_torus requires presentation='mapping_torus' (got '{pres}').")
        g_val = int(resolved["genus"])
        mc_w = resolved["mc_word"]
        states, U_tot, _ = build_mc_word_unitary(
            g_val, mc_w, params.root_of_unity_r, eff_cat, twist_override=twist_float
        )
        dim_h = len(states)
        m_q = max(1, int(math.ceil(math.log2(max(2, dim_h)))))
        k_pad = (1 << m_q) - dim_h

        if k_pad == 1:
            # Add 1 mixed flag qubit so padded 1D sector becomes 2D traceless X block!
            m_mix = m_q + 1
            U_dqc1 = np.zeros((1 << m_mix, 1 << m_mix), dtype=complex)
            # On z < dim_h: U_tot \otimes I_2
            for r_i in range(dim_h):
                for c_i in range(dim_h):
                    U_dqc1[2 * r_i, 2 * c_i] = U_tot[r_i, c_i]
                    U_dqc1[2 * r_i + 1, 2 * c_i + 1] = U_tot[r_i, c_i]
            # On z == dim_h: I \otimes X (traceless!)
            U_dqc1[2 * dim_h, 2 * dim_h + 1] = 1.0
            U_dqc1[2 * dim_h + 1, 2 * dim_h] = 1.0
        else:
            m_mix = m_q
            U_dqc1 = U_tot.copy()
            if k_pad >= 2:
                # Replace padded identity block with cyclic shift permutation (zero diagonal -> trace == 0!)
                for z in range(dim_h, 1 << m_q):
                    U_dqc1[z, z] = 0.0
                for off in range(k_pad):
                    src = dim_h + off
                    dst = dim_h + ((off + 1) % k_pad)
                    U_dqc1[dst, src] = 1.0

        tot_q = 1 + 2 * m_mix
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        mix_w = list(range(1, 1 + m_mix))
        bath_w = list(range(1 + m_mix, 1 + 2 * m_mix))

        for sw, bw_wire in zip(mix_w, bath_w):
            qc.h(sw)
            qc.cx(sw, bw_wire)

        qc.h(probe_w)
        _append_big_endian_unitary_qiskit(qc, mix_w, U_dqc1, ctrl_wire=probe_w, ctrl_val=1, label="DQC1_Monodromy")
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        diagnostics["verlinde_dimension"] = dim_h
        diagnostics["dqc1_mixed_qubits"] = m_mix
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + mix_w[:m_q])
        disc_qs = tuple((mix_w if params.register_mode == "dqc1_probe" else mix_w[m_q:]) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 7: turaev_viro_triangulation (6j Edge State-Sum [TV92])
    # ------------------------------------------------------------------
    elif method == "turaev_viro_triangulation":
        if pres != "triangulation":
            raise ValueError(f"turaev_viro_triangulation requires presentation='triangulation' (got '{pres}').")
        tri = resolved["triangulation"]
        t_data = build_triangulation_state_sum_amplitudes(tri, level_r=params.root_of_unity_r)
        m_q = int(t_data["num_system_qubits"])
        tot_q = 1 + m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        bath_w = []

        if t_data["l1_sum"] > 1e-15:
            _prepare_purified_weights_qiskit(qc, sys_w, bath_w, t_data["abs_weights"])
            diag_vec = t_data["phase_diagonal"]
        else:
            # Vanishing state sum -> traceless Z flip on equal superposition so <Z_probe> == 0 identically
            qc.h(sys_w[0])
            diag_vec = np.array([1.0 if z % 2 == 0 else -1.0 for z in range(1 << m_q)], dtype=complex)

        qc.h(probe_w)
        _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, diag_vec)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        diagnostics["num_tetrahedra"] = len(tri["tetrahedra"])
        diagnostics["num_triangulation_edges"] = int(tri["num_edges"])
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 8: dijkgraaf_witten_gauge (Finite-Group Flat Bundles [DW90])
    # ------------------------------------------------------------------
    elif method == "dijkgraaf_witten_gauge":
        dw_m = build_dijkgraaf_witten_holonomy_model(
            resolved, gauge_group=params.gauge_group, cocycle_twist=params.cocycle_twist
        )
        m_cfg = int(dw_m["num_config_qubits"])
        # System has m_cfg configuration qubits + 1 holonomy flatness flag qubit `flag_w` initialized in |0>
        tot_q = 1 + m_cfg + 1
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_cfg))
        flag_w = 1 + m_cfg
        bath_w = []

        _prepare_purified_weights_qiskit(qc, sys_w, bath_w, dw_m["weights"])

        hom_cnt = int(dw_m["hom_count"])
        flat_ph = dw_m["flat_phases"]
        dw_entries = [
            complex(flat_ph[z]) if z < hom_cnt else 0.0j
            for z in range(1 << m_cfg)
        ]

        qc.h(probe_w)
        _append_controlled_sub_unitary_diagonal_qiskit(qc, probe_w, sys_w, flag_w, dw_entries)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        diagnostics["gauge_group"] = params.gauge_group
        diagnostics["homomorphism_count"] = hom_cnt
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        disc_qs = tuple((sys_w if params.register_mode == "dqc1_probe" else []) + [flag_w] + bath_w)
        ancilla_contract = AncillaContract(discard_qubits=disc_qs)

    # ------------------------------------------------------------------
    # Method 9 & 10: manifold_hodge_qsvt & manifold_hodge_qpe [Zoo #510]
    # ------------------------------------------------------------------
    elif method in ("manifold_hodge_qsvt", "manifold_hodge_qpe"):
        ham_hodge, h_meta = build_manifold_hodge_hamiltonian(resolved, cohomology_degree=params.cohomology_degree)
        m_h = int(h_meta["num_hodge_qubits"])
        gap = float(h_meta["hodge_spectral_gap"])
        lam_max = max(float(h_meta["pad_penalty"]), ham_hodge.one_norm, 1.0)

        if method == "manifold_hodge_qpe":
            m_pe = int(
                hp.qpe_ancillas
                or max(
                    4,
                    min(
                        7,
                        int(
                            math.ceil(
                                math.log2(
                                    max(8.0, 0.5 * (1 << m_h) * lam_max / max(gap * math.sqrt(hp.error_budget), 1e-3))
                                )
                            )
                        ),
                    ),
                )
            )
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
                    method="qite",
                    error_budget=max(1e-5, 0.25 * hp.error_budget),
                )
                qc.compose(th_sub.to_qiskit_circuit(), qubits=sys_w + bath_w, inplace=True)
            else:
                for sw, bw_wire in zip(sys_w, bath_w):
                    qc.h(sw)
                    qc.cx(sw, bw_wire)

            t0 = 1.5 * math.pi / lam_max
            for w in pe_w:
                qc.h(w)
            for b_idx in range(m_pe):
                power = 1 << (m_pe - 1 - b_idx)
                u_sub = tqg.build_hamiltonian_subroutine(
                    ham_hodge,
                    time=power * t0,
                    method="commuting_trotter",
                    suzuki_order=hp.suzuki_order,
                    trotter_steps=hp.trotter_steps,
                    error_budget=max(1e-6, hp.error_budget / (1 << m_pe)),
                    num_ctrl_qubits=1,
                )
                qc.compose(u_sub.to_qiskit_circuit(), qubits=[pe_w[b_idx]] + sys_w, inplace=True)

            qc.append(QFTGate(m_pe).inverse(), list(reversed(pe_w)))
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
            d_qsvt = int(hp.qsvt_degree or estimate_khovanov_qsvt_degree(gap, lam_max, hp.error_budget))
            eta = 1e-4
            coeffs = np.array(
                [(1.0 - eta) * math.comb(2 * d_qsvt, d_qsvt + r_i) / (4.0**d_qsvt) for r_i in range(-d_qsvt, d_qsvt + 1)],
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
                    method="qite",
                    error_budget=max(1e-5, 0.25 * hp.error_budget),
                )
                qc.compose(th_sub.to_qiskit_circuit(), qubits=sys_w + bath_w, inplace=True)
            else:
                for sw, bw_wire in zip(sys_w, bath_w):
                    qc.h(sw)
                    qc.cx(sw, bw_wire)

            tau0 = math.pi / lam_max
            u_step = tqg.build_hamiltonian_subroutine(
                ham_hodge,
                time=tau0,
                method="commuting_trotter",
                suzuki_order=hp.suzuki_order,
                trotter_steps=hp.trotter_steps,
                error_budget=max(1e-7, hp.error_budget / max(1, 2 * d_qsvt)),
            )
            c_step_0 = u_step.controlled(num_ctrl_qubits=1, ctrl_state=0).to_qiskit_circuit()
            u_init_bwd = tqg.build_hamiltonian_subroutine(
                ham_hodge,
                time=-d_qsvt * tau0,
                method="commuting_trotter",
                suzuki_order=hp.suzuki_order,
                trotter_steps=(hp.trotter_steps * max(1, d_qsvt)) if hp.trotter_steps is not None else None,
                error_budget=max(1e-7, 0.25 * hp.error_budget),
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

    else:
        raise ValueError(f"Unhandled Three-Manifold synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(compute_exact_three_manifold_reference(params, hp, method=method))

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
            "presentation": pres,
            "invariant_type": params.invariant_type,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=opt_qc,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
