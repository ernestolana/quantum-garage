"""Native Qiskit synthesis engine for *Probabilistic Sampling* (`probabilistic_sampling`).

Implements 11 composable superpolynomial and polynomial quantum sampling synthesis strategies
grounded in the Quantum Algorithm Zoo entry and its foundational references:
1. ``iqp_x_program``: Shepherd–Bremner Commuting Pauli-$Z^p$ / X-Program IQP Sampler
   $H^{\\otimes n} \\prod_r \\exp(i \\theta_r Z^{p^{(r)}}) H^{\\otimes n} |0^n\\rangle$ with symbolic ``SymPy``
   angle support & $\\cos^2(\\pi/8)$ matroid bias certification [Shepherd & Bremner (2009), Zoo #474].
2. ``iqp_degree2_ising``: Sparse / Degree-2 Ising-Graph Commuting IQP Sampler
   $H^{\\otimes n} \\exp(i \\sum_{j<k} \\gamma_{jk} x_j x_k + i \\sum_j \\alpha_j x_j) H^{\\otimes n} |0^n\\rangle$
   with minimal 2Q depth & symbolic ``SymPy`` angle support [Bremner, Montanaro & Shepherd (2016, 2017)].
3. ``iqp_amplitude_interferometer``: Zero-Toffoli 1-Probe Hadamard-Overlap PostIQP Partition /
   Transition-Amplitude Interferometer [Bremner, Jozsa & Shepherd (2010)].
4. ``boson_sampling_fock``: Aaronson–Arkhipov First-Quantized Symmetric-Subspace BosonSampling
   $U^{\\otimes N} |\\Psi_{\\mathrm{sym}}(T)\\rangle$ on $N \\lceil \\log_2 m \\rceil$ qubits with 100% single-shot
   Fock-sector validity (zero post-selection) [Aaronson & Arkhipov (2011), Zoo #473; Moylett et al. (2017)].
5. ``permanent_interferometer``: Coherent Symmetric-Subspace Matrix Permanent $\\mathrm{Perm}(U_{S,T})$
   Hadamard Interferometer resolving complex permanent magnitude & phase [Zoo #473].
6. ``random_circuit_sampling``: Boixo–Arute–Bouland Brickwork Universal Random Circuit Sampler
   alternating $\\{\\sqrt{X}, \\sqrt{Y}, T\\}$ and staggered `CZ` entanglers [Boixo et al. (2018)].
7. ``forrelation_fourier_sampling``: Aaronson–Ambainis Zero-Ancilla 3-Hadamard Fourier / Bent-Function
   Forrelation Sampler ($P(0^n) = |\\Phi(f, g)|^2$) [Aaronson (2010); Aaronson & Ambainis (2015)].
8. ``forrelation_driving_interferometer``: Aaronson–Ambainis Signed 1-Probe Forrelation Interferometer
   measuring $\\langle Z_0 \\rangle = \\Phi(f, g) \\in [-1, +1]$ in 2 oracle calls [Aaronson & Ambainis (2015)].
9. ``log_concave_grover_rudolph``: Coherent Conditional-Marginal Grover–Rudolph Log-Concave qsample
   Preparation $|\\pi_f\\rangle = Z_f^{-1/2} \\sum_u e^{-f(x_u)/2} |u\\rangle$ (factoring separable dimensions
   into zero-crosstalk coordinate registers) [Childs et al. (2022), Zoo #475; Grover & Rudolph (2002)].
10. ``quantum_mala_walk``: Childs–Li–Liu–Wang–Zhang Geometric-Cooling Quantum Walk / Simulated
    Annealing Sampler via phase-matched Wocjan–Abeyesinghe reflections along $0 < \\beta_1 < \\dots < \\beta_M = 1$
    [Childs, Li, Liu, Wang & Zhang (2022), Zoo #475, Theorem 1.2; Wocjan & Abeyesinghe (2008), Zoo #122].
11. ``log_concave_partition_qae``: Coherent Sub-Unitary Boltzmann Block-Encoded Normalizing Constant
    $Z_f = \\sum_u e^{-f(x_u)}$ Estimator [Childs, Li, Liu, Wang & Zhang (2022), Zoo #475].
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, UCRYGate, UnitaryGate

from tqg.algorithms.approximation_simulation.probabilistic_sampling.common import (
    build_symmetric_boson_statevector_big,
    compute_exact_probabilistic_sampling_reference,
    evaluate_log_concave_exact,
    evaluate_log_concave_potential_grid,
    generate_boixo_rcs_layer_schedule,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
    ProbabilisticSamplingHyperparams,
    ProbabilisticSamplingParams,
    compute_log_concave_annealing_schedule,
    estimate_probabilistic_sampling_complexity_profile,
    resolve_probabilistic_sampling_specification,
)
from tqg.bridges.cross_language import qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "probabilistic_sampling"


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


def _append_phase_matched_reflection_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    state_amps_big: np.ndarray,
    phase_angle: float,
) -> None:
    """Append $R_{|\\chi\\rangle}(\\phi) = I - (1 - e^{i \\phi}) |\\chi\\rangle\\langle\\chi|
    = V_\\chi \\mathrm{diag}(e^{i \\phi}, 1, \\dots, 1) V_\\chi^\\dagger$ on ``sys_wires`` (real non-negative $|\\chi\\rangle$).
    """
    mags = np.maximum(0.0, np.real(np.asarray(state_amps_big, dtype=complex)))
    mags = mags / max(float(np.linalg.norm(mags)), 1e-30)
    prep_qc = build_mottonen_prep_circuit(mags, name="GibbsStagePrep")
    rev_wires = list(reversed(sys_wires))
    qc.compose(prep_qc.inverse(), qubits=rev_wires, inplace=True)
    diag_entries = [cmath.exp(1j * float(phase_angle))] + [1.0 + 0.0j] * ((1 << len(sys_wires)) - 1)
    qc.append(DiagonalGate(diag_entries), rev_wires)
    qc.compose(prep_qc, qubits=rev_wires, inplace=True)


def _append_forrelation_oracle_qiskit(
    qc: QuantumCircuit,
    sys_wires: Sequence[int],
    oracle_kind: str,
    phases_vec: np.ndarray,
    which: str,
) -> None:
    """Append boolean phase oracle $U_f$ or $U_g$ cleanly via depth-1 `CZ` bent layers when structured,
    or exact `DiagonalGate` for arbitrary truth tables.
    """
    n_q = len(sys_wires)
    if oracle_kind in ("bent_correlated", "bent_anticorrelated") and n_q % 2 == 0:
        for p in range(n_q // 2):
            qc.cz(sys_wires[2 * p], sys_wires[2 * p + 1])
        if oracle_kind == "bent_anticorrelated" and which == "g":
            # Global -1 phase via Z-X-Z-X on sys_wires[0]: wait, X Z X Z = -I!
            qc.z(sys_wires[0])
            qc.x(sys_wires[0])
            qc.z(sys_wires[0])
            qc.x(sys_wires[0])
        return
    if oracle_kind == "unforrelated":
        if which == "f":
            qc.cz(sys_wires[0], sys_wires[1])
        else:
            qc.x(sys_wires[0])
            qc.x(sys_wires[1])
            qc.cz(sys_wires[0], sys_wires[1])
            qc.x(sys_wires[0])
            qc.x(sys_wires[1])
        return
    qc.append(DiagonalGate([complex(v) for v in phases_vec]), list(reversed(sys_wires)))


def resolve_auto_probabilistic_sampling_method(
    params: ProbabilisticSamplingParams,
    hp: ProbabilisticSamplingHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    dt = resolved["distribution_type"]
    if dt == "iqp_x_program":
        return "iqp_x_program"
    if dt == "iqp_ising":
        return "iqp_degree2_ising"
    if dt == "boson_sampling":
        return "boson_sampling_fock"
    if dt == "forrelation":
        return "forrelation_fourier_sampling"
    if dt == "log_concave":
        if params.estimate_normalizing_constant:
            return "log_concave_partition_qae"
        return "log_concave_grover_rudolph"
    return "random_circuit_sampling"


def compile_qiskit_probabilistic_sampling(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Probabilistic Sampling* (`probabilistic_sampling`)."""
    params = ProbabilisticSamplingParams.from_dict(config.parameters)
    hp = ProbabilisticSamplingHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_probabilistic_sampling_specification(
        params.instance,
        distribution_type=params.distribution_type,
        num_qubits=params.num_qubits,
        x_program_matrix=params.x_program_matrix,
        theta=params.theta,
        ising_edges=params.ising_edges,
        local_phases=params.local_phases,
        secret_vector=params.secret_vector,
        num_modes=params.num_modes,
        num_bosons=params.num_bosons,
        interferometer_unitary=params.interferometer_unitary,
        input_fock_state=params.input_fock_state,
        target_fock_state=params.target_fock_state,
        circuit_depth=params.circuit_depth,
        seed=params.seed,
        oracle_f_phases=params.oracle_f_phases,
        oracle_g_phases=params.oracle_g_phases,
        dimension_d=params.dimension_d,
        bits_per_dim=params.bits_per_dim,
        box_radius=params.box_radius,
        strong_convexity_alpha=params.strong_convexity_alpha,
        smoothness_l=params.smoothness_l,
        precision_matrix=params.precision_matrix,
        mean_vector=params.mean_vector,
        target_bitstring=params.target_bitstring,
    )
    method = resolve_auto_probabilistic_sampling_method(params, hp, resolved)
    dt = resolved["distribution_type"]

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_probabilistic_sampling_resources

        rep = estimate_probabilistic_sampling_resources(
            params.instance if params.instance is not None else int(resolved["num_qubits"]),
            distribution_type=dt,
            num_modes=resolved.get("num_modes"),
            num_bosons=resolved.get("num_bosons"),
            circuit_depth=resolved.get("circuit_depth"),
            dimension_d=resolved.get("dimension_d"),
            bits_per_dim=resolved.get("bits_per_dim"),
            condition_number_kappa=resolved.get("condition_number_kappa"),
            method=method,
            error_budget=hp.error_budget,
        )
        shell_ir = QuantumIRCircuit(
            num_qubits=rep.total_logical_qubits,
            data_qubits=tuple(range(max(1, rep.logical_data_qubits))),
            ancilla_contract=AncillaContract(
                discard_qubits=tuple(range(max(1, rep.logical_data_qubits), rep.total_logical_qubits))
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

    raw_theta = resolved.get("theta", math.pi / 8.0)
    is_symbolic = (isinstance(raw_theta, sp.Basic) and len(raw_theta.free_symbols) > 0) or hp.symbolic_parameters
    sym_theta: Any = (
        raw_theta
        if (isinstance(raw_theta, sp.Basic) and len(raw_theta.free_symbols) > 0)
        else (sp.Symbol("theta", real=True) if hp.symbolic_parameters else float(raw_theta))
    )
    sym_cache: dict[str, Parameter] = {}

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "instance_label": resolved["label"],
        "distribution_type": dt,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_probabilistic_sampling_complexity_profile(resolved, hp.error_budget),
    }
    rescaling_factor = 1.0
    output_encoding = "bitstring_sampling"

    if method == "iqp_x_program":
        p_mat = np.asarray(resolved["x_program_matrix"], dtype=int) % 2
        n_q = int(resolved["num_qubits"])
        qc = QuantumCircuit(n_q, name=config.name)
        for q in range(n_q):
            qc.h(q)
        rows_sorted = sorted(
            [row for row in p_mat.tolist() if any(row)],
            key=lambda r: tuple(r),
        )
        rz_ang = _sympy_to_qiskit_param(-2.0 * sym_theta, sym_cache)
        for row in rows_sorted:
            act = [j for j, bit in enumerate(row) if bit == 1]
            tgt_q = act[-1]
            for qw in act[:-1]:
                qc.cx(qw, tgt_q)
            qc.rz(rz_ang, tgt_q)
            for qw in reversed(act[:-1]):
                qc.cx(qw, tgt_q)
        for q in range(n_q):
            qc.h(q)
        data_qs: tuple[int, ...] = tuple(range(n_q))
        anc_contract = AncillaContract()
        diagnostics["num_commuting_x_gates"] = len(rows_sorted)

    elif method == "iqp_degree2_ising":
        n_q = int(resolved["num_qubits"])
        qc = QuantumCircuit(n_q, name=config.name)
        for q in range(n_q):
            qc.h(q)
        th_mult: Any = sym_theta if (is_symbolic or resolved.get("has_explicit_theta_override")) else 1.0
        loc_ph = list(resolved["local_phases"])
        edges = list(resolved["ising_edges"])
        z_angles: list[Any] = [th_mult * float(loc_ph[j]) for j in range(n_q)]
        gp_acc = 0.0 if is_symbolic else sum(0.5 * float(th_mult) * float(loc_ph[j]) for j in range(n_q))

        for u_i, v_i, gamma in edges:
            g_eff = th_mult * float(gamma)
            z_angles[u_i] = z_angles[u_i] + 0.5 * g_eff
            z_angles[v_i] = z_angles[v_i] + 0.5 * g_eff
            if not is_symbolic:
                gp_acc += 0.25 * float(g_eff)
            qc.cx(u_i, v_i)
            qc.rz(_sympy_to_qiskit_param(-0.5 * g_eff, sym_cache), v_i)
            qc.cx(u_i, v_i)

        for j in range(n_q):
            ang_j = z_angles[j]
            if is_symbolic or abs(float(ang_j)) > 1e-15:
                qc.rz(_sympy_to_qiskit_param(ang_j, sym_cache), j)

        for q in range(n_q):
            qc.h(q)
        if not is_symbolic and abs(gp_acc) > 1e-15:
            qc.global_phase += gp_acc
        data_qs = tuple(range(n_q))
        anc_contract = AncillaContract()
        diagnostics["num_ising_edges"] = len(edges)

    elif method == "iqp_amplitude_interferometer":
        n_q = int(resolved["num_qubits"])
        tot_q = 1 + n_q
        probe_w = 0
        sys_w = list(range(1, tot_q))
        qc = QuantumCircuit(tot_q, name=config.name)
        qc.h(probe_w)
        for qw in sys_w:
            qc.h(qw)

        # Controlled-D_IQP on probe == 1 with zero Toffolis!
        if dt == "iqp_x_program":
            p_mat = np.asarray(resolved["x_program_matrix"], dtype=int) % 2
            th_num = float(sym_theta)
            for row in p_mat.tolist():
                act = [sys_w[j] for j, bit in enumerate(row) if bit == 1]
                if not act:
                    continue
                tq = act[-1]
                for qw in act[:-1]:
                    qc.cx(qw, tq)
                # Controlled exp(+i * th_num * Z) = Controlled RZ(-2 * th_num)
                qc.rz(-th_num, tq)
                qc.cx(probe_w, tq)
                qc.rz(th_num, tq)
                qc.cx(probe_w, tq)
                for qw in reversed(act[:-1]):
                    qc.cx(qw, tq)
        else:
            th_m = float(sym_theta) if resolved.get("has_explicit_theta_override") else 1.0
            loc_ph = resolved["local_phases"]
            edges = resolved["ising_edges"]
            z_ang_f = [th_m * float(loc_ph[j]) for j in range(n_q)]
            gp_1 = sum(0.5 * th_m * float(loc_ph[j]) for j in range(n_q))
            for u_i, v_i, gamma in edges:
                ge = th_m * float(gamma)
                z_ang_f[u_i] += 0.5 * ge
                z_ang_f[v_i] += 0.5 * ge
                gp_1 += 0.25 * ge
                qc.cx(sys_w[u_i], sys_w[v_i])
                qc.rz(-0.25 * ge, sys_w[v_i])
                qc.cx(probe_w, sys_w[v_i])
                qc.rz(0.25 * ge, sys_w[v_i])
                qc.cx(probe_w, sys_w[v_i])
                qc.cx(sys_w[u_i], sys_w[v_i])
            for j in range(n_q):
                aj = z_ang_f[j]
                if abs(aj) > 1e-15:
                    qc.rz(0.5 * aj, sys_w[j])
                    qc.cx(probe_w, sys_w[j])
                    qc.rz(-0.5 * aj, sys_w[j])
                    qc.cx(probe_w, sys_w[j])
            if abs(gp_1) > 1e-15:
                qc.p(gp_1, probe_w)

        for qw in sys_w:
            qc.h(qw)

        tgt_bits = str(resolved.get("target_bitstring", "0" * n_q))
        ones_pos = [sys_w[j] for j, ch in enumerate(tgt_bits[:n_q]) if ch == "1"]
        if ones_pos:
            qc.x(probe_w)
            for qw in ones_pos:
                qc.cx(probe_w, qw)
            qc.x(probe_w)

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "iqp_amplitude_overlap"
        rescaling_factor = 1.0
        data_qs = (0,)
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    elif method == "boson_sampling_fock":
        u_mat = np.asarray(resolved["interferometer_unitary"], dtype=complex)
        m_val = int(resolved["num_modes"])
        n_bos = int(resolved["num_bosons"])
        q_per = int(resolved["qubits_per_boson"])
        tot_q = n_bos * q_per
        qc = QuantumCircuit(tot_q, name=config.name)

        psi_sym = build_symmetric_boson_statevector_big(resolved["input_fock_state"], q_per)
        prep_sym = build_mottonen_prep_circuit(np.real(psi_sym), name="BosonSymPrep")
        qc.compose(prep_sym, qubits=list(reversed(range(tot_q))), inplace=True)

        rad = 1 << q_per
        u_pad = np.eye(rad, dtype=complex)
        u_pad[:m_val, :m_val] = u_mat
        u_gate = UnitaryGate(u_pad, label="U_opt")
        for b_idx in range(n_bos):
            reg_b = list(range(b_idx * q_per, (b_idx + 1) * q_per))
            qc.append(u_gate, list(reversed(reg_b)))

        output_encoding = "boson_fock_sampling"
        data_qs = tuple(range(tot_q))
        anc_contract = AncillaContract()
        diagnostics["zero_post_selection"] = True

    elif method == "permanent_interferometer":
        u_mat = np.asarray(resolved["interferometer_unitary"], dtype=complex)
        m_val = int(resolved["num_modes"])
        n_bos = int(resolved["num_bosons"])
        q_per = int(resolved["qubits_per_boson"])
        sys_n = n_bos * q_per
        tot_q = 1 + sys_n
        probe_w = 0
        sys_w = list(range(1, tot_q))
        rev_sys = list(reversed(sys_w))

        qc = QuantumCircuit(tot_q, name=config.name)
        qc.h(probe_w)

        psi_s = build_symmetric_boson_statevector_big(resolved["target_fock_state"], q_per)
        psi_t = build_symmetric_boson_statevector_big(resolved["input_fock_state"], q_per)
        prep_s = build_mottonen_prep_circuit(np.real(psi_s), name="SymTargetS")
        prep_t = build_mottonen_prep_circuit(np.real(psi_t), name="SymInputT")

        # Branch probe == 0: prepare |Psi_sym(S)>
        qc.x(probe_w)
        qc.append(prep_s.to_gate().control(1), [probe_w] + rev_sys)
        qc.x(probe_w)

        # Branch probe == 1: prepare U^{\otimes N} |Psi_sym(T)>
        qc.append(prep_t.to_gate().control(1), [probe_w] + rev_sys)
        rad = 1 << q_per
        u_pad = np.eye(rad, dtype=complex)
        u_pad[:m_val, :m_val] = u_mat
        cu_gate = UnitaryGate(u_pad, label="U_opt").control(1)
        for b_idx in range(n_bos):
            reg_b = sys_w[b_idx * q_per : (b_idx + 1) * q_per]
            qc.append(cu_gate, [probe_w] + list(reversed(reg_b)))

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        fact_prod = math.prod(math.factorial(c) for c in resolved["target_fock_state"]) * math.prod(
            math.factorial(c) for c in resolved["input_fock_state"]
        )
        rescaling_factor = math.sqrt(float(fact_prod))
        output_encoding = "permanent_hadamard_overlap"
        data_qs = (0,)
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    elif method == "random_circuit_sampling":
        n_q = int(resolved["num_qubits"])
        d_c = int(resolved["circuit_depth"])
        sd = int(resolved["seed"])
        layers = generate_boixo_rcs_layer_schedule(n_q, d_c, sd)
        qc = QuantumCircuit(n_q, name=config.name)
        for lyr in layers:
            for qw, gname in lyr["one_qubit"]:
                if gname == "h":
                    qc.h(qw)
                elif gname == "sx":
                    qc.rx(0.5 * math.pi, qw)
                elif gname == "sy":
                    qc.ry(0.5 * math.pi, qw)
                elif gname == "t":
                    qc.t(qw)
            for q0, q1 in lyr["cz_pairs"]:
                qc.cz(q0, q1)
        data_qs = tuple(range(n_q))
        anc_contract = AncillaContract()
        diagnostics["rcs_depth"] = d_c
        diagnostics["rcs_seed"] = sd

    elif method == "forrelation_fourier_sampling":
        n_q = int(resolved["num_qubits"])
        qc = QuantumCircuit(n_q, name=config.name)
        kind_o = str(resolved["oracle_pair_kind"])
        f_vec = np.asarray(resolved["oracle_f_phases"], dtype=complex)
        g_vec = np.asarray(resolved["oracle_g_phases"], dtype=complex)
        for q in range(n_q):
            qc.h(q)
        _append_forrelation_oracle_qiskit(qc, range(n_q), kind_o, f_vec, "f")
        for q in range(n_q):
            qc.h(q)
        _append_forrelation_oracle_qiskit(qc, range(n_q), kind_o, g_vec, "g")
        for q in range(n_q):
            qc.h(q)
        output_encoding = "forrelation_sampling"
        data_qs = tuple(range(n_q))
        anc_contract = AncillaContract()

    elif method == "forrelation_driving_interferometer":
        n_q = int(resolved["num_qubits"])
        tot_q = 1 + n_q
        probe_w = 0
        sys_w = list(range(1, tot_q))
        f_vec = np.asarray(resolved["oracle_f_phases"], dtype=complex)
        g_vec = np.asarray(resolved["oracle_g_phases"], dtype=complex)

        qc = QuantumCircuit(tot_q, name=config.name)
        qc.h(probe_w)
        for qw in sys_w:
            qc.h(qw)

        # Branch probe == 0: apply U_f then H^{\otimes n}
        qc.x(probe_w)
        full_f = [1.0 + 0.0j] * (1 << n_q) + [complex(v) for v in f_vec]
        qc.append(DiagonalGate(full_f), list(reversed([probe_w] + sys_w)))
        for qw in sys_w:
            qc.ch(probe_w, qw)
        qc.x(probe_w)

        # Branch probe == 1: apply U_g
        full_g = [1.0 + 0.0j] * (1 << n_q) + [complex(v) for v in g_vec]
        qc.append(DiagonalGate(full_g), list(reversed([probe_w] + sys_w)))

        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        output_encoding = "forrelation_hadamard_overlap"
        rescaling_factor = 1.0
        data_qs = (0,)
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    elif method == "log_concave_grover_rudolph":
        d_val = int(resolved["dimension_d"])
        b_val = int(resolved["bits_per_dim"])
        n_q = int(resolved["num_qubits"])
        qc = QuantumCircuit(n_q, name=config.name)

        if resolved.get("is_separable") and d_val > 1:
            # Factor into d independent b-qubit marginal conditional-RY trees -> zero cross-register 2Q gates!
            _, _, axes = evaluate_log_concave_potential_grid(resolved)
            mu = np.asarray(resolved["mean_vector"], dtype=float)
            if resolved.get("precision_matrix") is not None:
                diag_q = np.diag(np.asarray(resolved["precision_matrix"], dtype=float))
            else:
                diag_q = np.linspace(float(resolved["strong_convexity_alpha"]), float(resolved["smoothness_l"]), d_val)
            for coord_i in range(d_val):
                ax = axes[coord_i]
                f_1d = 0.5 * float(diag_q[coord_i]) * ((ax - float(mu[coord_i])) ** 2)
                f_1d -= float(np.min(f_1d))
                amps_1d = np.exp(-0.5 * f_1d)
                amps_1d /= np.linalg.norm(amps_1d)
                sub_prep = build_mottonen_prep_circuit(amps_1d, name=f"GR_dim{coord_i}")
                reg_w = list(range(coord_i * b_val, (coord_i + 1) * b_val))
                qc.compose(sub_prep, qubits=list(reversed(reg_w)), inplace=True)
            diagnostics["separable_factorized_registers"] = d_val
        else:
            lc = evaluate_log_concave_exact(resolved)
            prep_lc = build_mottonen_prep_circuit(np.real(lc["qsample_statevector"]), name="GroverRudolphLogConcave")
            qc.compose(prep_lc, qubits=list(reversed(range(n_q))), inplace=True)
            diagnostics["separable_factorized_registers"] = 1

        output_encoding = "log_concave_qsample"
        data_qs = tuple(range(n_q))
        anc_contract = AncillaContract()

    elif method == "quantum_mala_walk":
        d_val = int(resolved["dimension_d"])
        n_q = int(resolved["num_qubits"])
        f_vals, _, _ = evaluate_log_concave_potential_grid(resolved)
        f_shifted = f_vals - float(np.min(f_vals))
        sched = compute_log_concave_annealing_schedule(
            d_val,
            float(resolved["strong_convexity_alpha"]),
            float(resolved["smoothness_l"]),
            float(resolved["box_radius"]),
        )
        betas = list(sched["inverse_temperatures"])
        if hp.annealing_stages is not None and hp.annealing_stages >= 1:
            betas = np.geomspace(betas[0], 1.0, int(hp.annealing_stages)).tolist()

        qc = QuantumCircuit(n_q, name=config.name)
        sys_w = list(range(n_q))

        # Stage 0: prepare warm inverse-temperature state |pi_{beta_0}> (or uniform |+^n> -> |pi_{beta_0}>)
        psi_prev = np.ones(1 << n_q, dtype=float) / math.sqrt(float(1 << n_q))
        for q in sys_w:
            qc.h(q)

        for b_k in betas:
            amps_k = np.exp(-0.5 * float(b_k) * f_shifted)
            amps_k /= float(np.linalg.norm(amps_k))
            c_ov = float(np.dot(amps_k, psi_prev))
            if c_ov >= 0.999999999999:
                psi_prev = amps_k
                continue
            if c_ov >= 0.5:
                beta_ang = math.acos(max(-1.0, min(1.0, 1.0 - 1.0 / (2.0 * c_ov * c_ov))))
                alpha_ang = 2.0 * math.atan2(1.0, 2.0 * c_ov * c_ov * math.sin(beta_ang))
                _append_phase_matched_reflection_qiskit(qc, sys_w, amps_k, beta_ang)
                _append_phase_matched_reflection_qiskit(qc, sys_w, psi_prev, alpha_ang)
            else:
                # Sub-stage bridge if user requested extreme jump with overlap < 0.5
                mid_amps = psi_prev + amps_k
                mid_amps /= float(np.linalg.norm(mid_amps))
                for target_st in (mid_amps, amps_k):
                    c_sub = float(np.dot(target_st, psi_prev))
                    b_sub = math.acos(max(-1.0, min(1.0, 1.0 - 1.0 / (2.0 * c_sub * c_sub))))
                    a_sub = 2.0 * math.atan2(1.0, 2.0 * c_sub * c_sub * math.sin(b_sub))
                    _append_phase_matched_reflection_qiskit(qc, sys_w, target_st, b_sub)
                    _append_phase_matched_reflection_qiskit(qc, sys_w, psi_prev, a_sub)
                    psi_prev = target_st
            psi_prev = amps_k

        output_encoding = "log_concave_qsample"
        data_qs = tuple(range(n_q))
        anc_contract = AncillaContract()
        diagnostics["annealing_stages_executed"] = len(betas)

    else:
        # `log_concave_partition_qae`: Coherent normalizing constant Z_f = sum_u exp(-f(x_u)) [Zoo #475]
        n_q = int(resolved["num_qubits"])
        lc = evaluate_log_concave_exact(resolved)
        f_vals = lc["potential_values"]
        f_min = float(lc["f_min"])

        tot_q = 1 + n_q + 1
        probe_w = 0
        sys_w = list(range(1, 1 + n_q))
        rot_w = 1 + n_q

        qc = QuantumCircuit(tot_q, name=config.name)
        qc.h(probe_w)
        for qw in sys_w:
            qc.h(qw)

        # Controlled sub-unitary Boltzmann weights exp(-(f(x_u) - f_min)) in (0, 1]
        angles_ucry = [0.0] * (1 << n_q) + [
            2.0 * math.acos(max(0.0, min(1.0, math.exp(-(float(fv) - f_min)))))
            for fv in f_vals
        ]
        ctrl_big = [probe_w] + sys_w
        qc.append(UCRYGate(angles_ucry), [rot_w] + list(reversed(ctrl_big)))
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float((1 << n_q) * math.exp(-f_min))
        output_encoding = "partition_hadamard_overlap"
        data_qs = (0,)
        anc_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_probabilistic_sampling_reference(
                params,
                hp,
                resolved=resolved,
                method=method,
                rescaling_factor=rescaling_factor,
                output_encoding=output_encoding,
            )
        )
    else:
        diagnostics["rescaling_factor"] = float(rescaling_factor)
        diagnostics["output_encoding"] = output_encoding

    qiskit_plugin = LanguageRegistry.get("qiskit")
    optimized = qiskit_plugin.optimize_circuit(qc, config.compilation)
    ir = qiskit_to_ir(
        optimized,
        name=config.name,
        data_qubits=data_qs,
        ancilla_contract=anc_contract,
        metadata={
            "method": method,
            "engine": "qiskit_native",
            "distribution_type": dt,
            "output_encoding": output_encoding,
        },
    )
    sub = CompiledSubroutine(
        name=config.name,
        algorithm_slug=ALGO_SLUG,
        source_language="qiskit",
        ir=ir,
        native_artifact=optimized,
        language_config=config.language,
        compilation_config=config.compilation,
        diagnostics=diagnostics,
    )
    if params.num_ctrl_qubits > 0:
        sub = sub.controlled(num_ctrl_qubits=params.num_ctrl_qubits, ctrl_state=params.ctrl_state)
    return sub
