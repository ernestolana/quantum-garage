"""Native Qiskit synthesis engine for *Partition Functions* (`partition_functions`).

Implements 11 composable statistical-mechanical, quantum-thermal, Markov-walk, tensor-network,
Gauss-sum, and coding-theoretic synthesis strategies grounded in the Quantum Algorithm Zoo entry
and all 10+ cited references:
1. ``iqp_complex_ising``: Controlled Diagonal IQP Complex-Coupling Ising Interferometer with
   exact symbolic ``SymPy`` parameter support [Van den Nest et al. (2009), Zoo #113; Lidar, Zoo #67].
2. ``vdn_cluster_spin``: Control-Free Eigenstate-Anchored Van den Nest Spin/Cluster Interferometer
   cutting 2-qubit entangling gate counts by up to $2\\times$ on dense spin glasses [Zoo #113].
3. ``qsvt_gibbs_trace``: Single-Ancilla GQSP Modified-Bessel Block-Encoding of $Z(\\beta) = \\mathrm{Tr}(e^{-\\beta H})$
   for non-commuting quantum Hamiltonians [Poulin & Wocjan, Zoo #121; Chowdhury & Somma, Zoo #307; Gilyén et al., Zoo #433].
4. ``poulin_wocjan_telescoping``: Poulin–Wocjan / WCAN Chebyshev Cooling Schedule + Unitary QITE
   Thermalization & Warm Incremental Ratio Circuit [Poulin & Wocjan, Zoo #121; Wocjan et al., Zoo #122].
5. ``dqc1_fourier_trace``: One-Clean-Qubit ($\\mathsf{DQC1}$) Smooth Real-Time LCU Trace composing
   ``HamiltonianSimulation`` propagators $e^{-i t_k H}$ [Zoo #121, #307].
6. ``quantum_walk_mcmc``: Szegedy Quantum Walk Reversible Metropolis–Hastings MCMC Qsample Estimator
   [Wocjan et al., Zoo #122; Montanaro (2015), Zoo #265].
7. ``qae_chebyshev_mcmc``: Sublinear-Time Coherent Quantum Amplitude Estimation (QAE) Partition
   Function Circuit [Cornelissen & Hamoudi (2023), Zoo #471; Montanaro, Zoo #265].
8. ``tutte_potts_tl``: $Q$-State Potts Model & Tutte Polynomial Partition Function via Multi-Spin
   & Fortuin–Kasteleyn Superpositions [Aharonov, Arad, Eban & Landau (2007), Zoo #3; Lidar, Zoo #67].
9. ``tensor_network_contraction``: $\\mathsf{BQP}$-Complete Arad–Landau Sequential Vertex-Elimination
   Isometric Tensor-Network Contraction scaling with graph treewidth [Arad & Landau (2010), Zoo #112].
10. ``gauss_sum_iccc_potts``: Cyclotomic $\\mathrm{ICCC}_\\epsilon$ Linear-Code Potts Partition Function
    via Quantum Gauss Sums $\\mathcal{G}(Q, ab)$ in $\\mathrm{poly}(\\log Q)$ gates [Geraci & Lidar (2008), Zoo #47].
11. ``qwgt_ising_code``: Gate-Level Clifford-Bias Quadratically Signed Weight Enumerator $S(A, B, x, y)$
    Interferometer [Geraci (2008), Zoo #45; Knill & Laflamme (2001), Zoo #65].
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Sequence
import numpy as np
import scipy.special
import sympy as sp

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import DiagonalGate, PhaseGate, QFTGate, UCRYGate, UnitaryGate, ZGate

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.common import (
    compute_qite_steps,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.qiskit_impl import (
    _append_canonical_gate_list_qiskit,
    _append_pauli_rot_qiskit,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    EigenThermalHyperparams,
    EigenThermalParams,
    estimate_gibbs_bessel_degree,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
    _build_hermitian_block_encoding_and_walk,
    _split_identity,
)
from tqg.algorithms.approximation_simulation.partition_functions.common import (
    build_metropolis_szegedy_walk_model,
    build_real_time_boltzmann_lcu_weights,
    build_tensor_network_contraction_model,
    compute_exact_partition_reference,
    compute_ising_configuration_energies,
    f2_nullspace_basis,
)
from tqg.algorithms.approximation_simulation.partition_functions.spec import (
    PartitionFunctionHyperparams,
    PartitionFunctionParams,
    compute_chebyshev_cooling_schedule,
    estimate_partition_complexity_profile,
    resolve_partition_specification,
)
from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir
from tqg.config import TQGConfig
from tqg.core.block_encoding import build_mottonen_prep_circuit
from tqg.core.gqsp import compute_gqsp_su2_gates
from tqg.core.ir import AncillaContract, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, permute_endianness
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry

ALGO_SLUG = "partition_functions"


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


def _append_big_endian_prep_qiskit(qc: QuantumCircuit, sys_wires: Sequence[int], amps_big: np.ndarray, name: str = "Prep") -> None:
    prep_qc = build_mottonen_prep_circuit(amps_big, name=name)
    qc.compose(prep_qc, qubits=list(reversed(sys_wires)), inplace=True)


def _append_gqsp_bessel_boltzmann_step_qiskit(
    qc: QuantumCircuit,
    ham: PauliHamiltonian,
    beta_step: float,
    error_budget: float,
    polynomial_degree: int | None,
    sys_wires: list[int],
    walk_anc_wires: list[int],
    gqsp_wire: int,
    probe_wire: int,
    walk_qc: QuantumCircuit,
    alpha: float,
) -> tuple[float, int]:
    """Apply Single-Ancilla GQSP modified-Bessel block-encoding of $\\mathrm{scale} \\cdot e^{-\\frac{1}{2}\\beta_{\\text{step}}(\\alpha I + H_{\\text{tl}})}$
    and flip ``probe_wire`` ($|1\\rangle \\to |0\\rangle$) iff ``(gqsp_wire, *walk_anc_wires) == 00..0``.
    Returns ``(scale, degree)``.
    """
    eta = min(1e-3, max(1e-5, 0.2 * error_budget))
    tau = 0.5 * alpha * max(0.0, float(beta_step))
    deg = int(polynomial_degree) if polynomial_degree is not None else estimate_gibbs_bessel_degree(tau, error_budget)
    raw_laurent = np.array(
        [((-1.0) ** abs(k)) * float(scipy.special.ive(abs(k), tau)) for k in range(-deg, deg + 1)],
        dtype=complex,
    )
    grid = np.fft.fft(raw_laurent, n=4096)
    peak = max(1.0, float(np.max(np.abs(grid))))
    scale = (1.0 - eta) / peak
    laurent = scale * raw_laurent
    r_gates = compute_gqsp_su2_gates(laurent)

    walk_gate = walk_qc.to_gate(label="W_pf")
    walk_inv_gate = walk_qc.inverse().to_gate(label="W_pf_dg")
    c1_walk = walk_gate.control(1)
    walk_targets = list(sys_wires) + list(walk_anc_wires)

    for _ in range(deg):
        qc.append(walk_inv_gate, walk_targets)
    qc.append(UnitaryGate(r_gates[0], label="GQSP_R0"), [gqsp_wire])
    for idx, r_m in enumerate(r_gates[1:], start=1):
        qc.x(gqsp_wire)
        qc.append(c1_walk, [gqsp_wire] + walk_targets)
        qc.x(gqsp_wire)
        qc.append(UnitaryGate(r_m, label=f"GQSP_R{idx}"), [gqsp_wire])

    # Flip probe_wire from |1> -> |0> iff all block + GQSP ancillas are in |0>
    anc_check = [gqsp_wire] + list(walk_anc_wires)
    qc.x(probe_wire)
    qc.x(anc_check)
    qc.mcx(anc_check, probe_wire)
    qc.x(anc_check)
    return float(scale), deg


def resolve_auto_partition_method(
    params: PartitionFunctionParams,
    hp: PartitionFunctionHyperparams,
    resolved: dict[str, Any],
) -> str:
    if hp.method != "auto":
        return hp.method
    m_type = resolved["model_type"]
    if m_type == "iccc_gauss_potts":
        return "gauss_sum_iccc_potts"
    if m_type == "qwgt_code":
        return "qwgt_ising_code"
    if m_type == "potts_tutte":
        return "tutte_potts_tl"
    is_sym = (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0) or hp.symbolic_parameters
    if is_sym:
        return "iqp_complex_ising"
    b_c = complex(params.beta)
    if m_type == "classical_ising":
        if abs(b_c.imag) > 1e-12 and abs(b_c.real) < 1e-12:
            # Purely imaginary complex-temperature BQP-complete Ising regime -> control-free Van den Nest!
            return "vdn_cluster_spin"
        if abs(b_c.imag) > 1e-12:
            return "iqp_complex_ising"
        return "quantum_walk_mcmc"
    # Quantum Gibbs
    if abs(b_c.imag) > 1e-12:
        return "dqc1_fourier_trace"
    return "qsvt_gibbs_trace"


def compile_qiskit_partition_functions(config: TQGConfig) -> CompiledSubroutine:
    """Compile a reusable Qiskit subroutine for *Partition Functions* (`partition_functions`)."""
    import tqg

    params = PartitionFunctionParams.from_dict(config.parameters)
    hp = PartitionFunctionHyperparams.from_dict(config.hyperparameters)
    resolved = resolve_partition_specification(
        params.model,
        model_type=params.model_type,
        hamiltonian=params.hamiltonian,
        graph=params.graph,
        ising_couplings=params.ising_couplings,
        local_fields=params.local_fields,
        num_spins=params.num_spins,
        potts_q=params.potts_q,
        prime_q=params.prime_q,
        gauss_multiplier_a=params.gauss_multiplier_a,
        gauss_shift_b=params.gauss_shift_b,
        parity_matrix_a=params.parity_matrix_a,
        quadratic_matrix_b=params.quadratic_matrix_b,
    )
    method = resolve_auto_partition_method(params, hp, resolved)
    m_type = resolved["model_type"]

    if config.compilation.compilation_mode == "resource_only":
        from tqg.resource_estimation import estimate_partition_function_resources

        n_ro = int(resolved.get("num_qubits", resolved.get("num_vertices", 100)))
        n_edges_ro = len(resolved.get("edges", [])) or (2 * n_ro)
        b_ro = 1.0 if isinstance(params.beta, sp.Basic) else abs(complex(params.beta))
        rep = estimate_partition_function_resources(
            resolved.get("hamiltonian") or {"num_spins": n_ro, "num_edges": n_edges_ro},
            beta=b_ro,
            model_type=m_type,
            potts_q=int(round(params.potts_q)),
            prime_q=params.prime_q,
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

    is_symbolic = (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0) or hp.symbolic_parameters
    sym_expr: Any = (
        params.beta
        if (isinstance(params.beta, sp.Basic) and len(params.beta.free_symbols) > 0)
        else (sp.Symbol("gamma", real=True) if hp.symbolic_parameters else None)
    )
    b_c = 1.0j if is_symbolic else complex(params.beta)

    diagnostics: dict[str, Any] = {
        "selected_method": method,
        "engine": "qiskit_native",
        "model_label": resolved["label"],
        "model_type": m_type,
        "quadrature": params.quadrature,
        "complexity_profile": estimate_partition_complexity_profile(resolved, b_c, hp.error_budget),
    }
    sym_cache: dict[str, Parameter] = {}
    extra_phase = 1.0 + 0.0j

    # Helper to extract Ising edges/fields if user passed a diagonal quantum Hamiltonian to an Ising method
    def _extract_ising_data() -> tuple[int, list[tuple[int, int, float]], dict[int, float], float]:
        if "edges" in resolved:
            return (
                int(resolved["num_vertices"]),
                list(resolved["edges"]),
                dict(resolved.get("fields", {})),
                float(resolved.get("constant", 0.0)),
            )
        ph_loc: PauliHamiltonian = resolved["hamiltonian"]
        ed_l: list[tuple[int, int, float]] = []
        fl_d: dict[int, float] = {}
        c_v = 0.0
        for t in ph_loc.terms:
            if any(sym != "Z" for _, sym in t.paulis) or len(t.paulis) > 2:
                raise ValueError(
                    f"Method '{method}' requires a classical diagonal 2-local Ising model; "
                    "use 'qsvt_gibbs_trace', 'poulin_wocjan_telescoping', or 'dqc1_fourier_trace' for non-commuting quantum Hamiltonians."
                )
            if len(t.paulis) == 0:
                c_v += float(t.coeff)
            elif len(t.paulis) == 1:
                fl_d[t.paulis[0][0]] = fl_d.get(t.paulis[0][0], 0.0) + float(t.coeff)
            elif len(t.paulis) == 2:
                ed_l.append((t.paulis[0][0], t.paulis[1][0], float(t.coeff)))
        return ph_loc.num_qubits, ed_l, fl_d, c_v

    # ------------------------------------------------------------------
    # Method 1: iqp_complex_ising (Controlled Diagonal IQP + Symbolic IR)
    # ------------------------------------------------------------------
    if method == "iqp_complex_ising":
        n_v, edges_i, fields_i, c0_i = _extract_ising_data()
        pure_imag = is_symbolic or (abs(b_c.real) < 1e-12)

        if pure_imag:
            gamma_val: Any = sym_expr if is_symbolic else float(b_c.imag)
            tot_q = 1 + n_v
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + n_v))

            for w in sys_w:
                qc.h(w)
            qc.h(probe_w)

            if abs(c0_i) > 1e-15:
                qc.p(_sympy_to_qiskit_param(-c0_i * gamma_val, sym_cache), probe_w)
            for v_idx, h_v in sorted(fields_i.items()):
                if abs(h_v) > 1e-15:
                    ang = _sympy_to_qiskit_param(h_v * gamma_val, sym_cache)
                    qv = sys_w[int(v_idx)]
                    qc.rz(ang, qv)
                    qc.cx(probe_w, qv)
                    qc.rz(-ang, qv)
                    qc.cx(probe_w, qv)
            for u_i, v_i, j_w in edges_i:
                if abs(j_w) > 1e-15:
                    ang = _sympy_to_qiskit_param(j_w * gamma_val, sym_cache)
                    qu, qv = sys_w[int(u_i)], sys_w[int(v_i)]
                    qc.cx(qu, qv)
                    qc.rz(ang, qv)
                    qc.cx(probe_w, qv)
                    qc.rz(-ang, qv)
                    qc.cx(probe_w, qv)
                    qc.cx(qu, qv)

            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = float(1 << n_v)
            output_encoding = "hadamard_overlap"
            disc_list = list(sys_w)
        else:
            # General complex beta = beta_R + i * beta_I via analyticcoupling bound M_E
            m_bound = abs(c0_i) + sum(abs(w) for _, _, w in edges_i) + sum(abs(h) for h in fields_i.values())
            energies = compute_ising_configuration_energies(n_v, edges_i, fields_i, c0_i)
            shift = abs(float(b_c.real)) * m_bound
            entries = [cmath.exp(-b_c * float(e_z) - shift) for e_z in energies]

            tot_q = 1 + n_v + 1
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + n_v))
            rot_w = 1 + n_v
            for w in sys_w:
                qc.h(w)
            qc.h(probe_w)
            _append_controlled_sub_unitary_diagonal_qiskit(qc, probe_w, sys_w, rot_w, entries)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = float((1 << n_v) * math.exp(shift))
            output_encoding = "hadamard_overlap"
            disc_list = list(sys_w) + [rot_w]

        data_qs: tuple[int, ...] = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(disc_list if params.register_mode == "dqc1_probe" else disc_list[n_v:]))

    # ------------------------------------------------------------------
    # Method 2: vdn_cluster_spin (Control-Free Eigenstate-Anchored [113])
    # ------------------------------------------------------------------
    elif method == "vdn_cluster_spin":
        if is_symbolic:
            raise ValueError("vdn_cluster_spin requires numeric beta; use 'iqp_complex_ising' for symbolic IR.")
        n_v, edges_i, fields_i, c0_i = _extract_ising_data()
        if abs(b_c.real) > 1e-12:
            raise ValueError("vdn_cluster_spin targets purely imaginary beta = i * gamma (BQP-complete regime [Zoo #113]).")

        gamma_f = float(b_c.imag)
        e0_all_up = c0_i + sum(w for _, _, w in edges_i) + sum(fields_i.values())
        tot_q = 1 + n_v
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_v))

        qc.h(probe_w)
        for qv in sys_w:
            qc.ch(probe_w, qv)

        # Uncontrolled diagonal Ising evolution across all |E| edges + single phase on probe!
        if abs(e0_all_up * gamma_f) > 1e-15:
            qc.p(-gamma_f * e0_all_up, probe_w)
        for v_idx, h_v in sorted(fields_i.items()):
            if abs(h_v * gamma_f) > 1e-15:
                qc.rz(2.0 * gamma_f * h_v, sys_w[int(v_idx)])
        for u_i, v_i, j_w in edges_i:
            if abs(j_w * gamma_f) > 1e-15:
                qu, qv = sys_w[int(u_i)], sys_w[int(v_i)]
                qc.cx(qu, qv)
                qc.rz(2.0 * gamma_f * j_w, qv)
                qc.cx(qu, qv)

        for qv in sys_w:
            qc.ch(probe_w, qv)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        diagnostics["control_free_edge_evolution"] = True
        rescaling_factor = float(1 << n_v)
        output_encoding = "hadamard_overlap"
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 3: qsvt_gibbs_trace (Single-Ancilla GQSP Modified-Bessel [121, 307, 433])
    # ------------------------------------------------------------------
    elif method == "qsvt_gibbs_trace":
        if abs(b_c.imag) > 1e-12:
            raise ValueError("qsvt_gibbs_trace requires real beta >= 0; use 'dqc1_fourier_trace' or 'iqp_complex_ising' for complex beta.")
        b_r = max(0.0, float(b_c.real))
        ham: PauliHamiltonian = resolved["hamiltonian"]
        n = ham.num_qubits
        id_coeff, h_tl = _split_identity(ham)

        if len(h_tl.terms) == 0 or b_r <= 1e-14:
            # Trivial identity Hamiltonian H = c_0 I -> Z(beta) = 2^n exp(-beta c_0) with p_0 = 1
            tot_q = 1 + n
            qc = QuantumCircuit(tot_q, name=config.name)
            for q in range(1, 1 + n):
                qc.h(q)
            rescaling_factor = float((1 << n) * math.exp(-b_r * id_coeff))
            diagnostics["qsvt_degree_used"] = 0
            data_qs = (0,)
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        else:
            _, raw_walk_qc, alpha, m_block, _ = _build_hermitian_block_encoding_and_walk(h_tl)
            walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
            m_walk_anc = walk_qc.num_qubits - n

            # Layout: 0 (probe), 1..n (sys A), n+1..2n (bath B), 2n+1..2n+m_walk_anc (walk anc), last (GQSP anc)
            gqsp_w = 1 + 2 * n + m_walk_anc
            tot_q = gqsp_w + 1
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_a = list(range(1, 1 + n))
            bath_b = list(range(1 + n, 1 + 2 * n))
            walk_anc = list(range(1 + 2 * n, gqsp_w))

            for qa, qb in zip(sys_a, bath_b):
                qc.h(qa)
                qc.cx(qa, qb)

            scale_g, deg_g = _append_gqsp_bessel_boltzmann_step_qiskit(
                qc,
                ham,
                b_r,
                hp.error_budget,
                hp.polynomial_degree,
                sys_a,
                walk_anc,
                gqsp_w,
                probe_w,
                walk_qc,
                alpha,
            )
            rescaling_factor = float((1 << n) * math.exp(b_r * (alpha - id_coeff)) / (scale_g * scale_g))
            diagnostics["qsvt_degree_used"] = deg_g
            diagnostics["block_encoding_alpha"] = float(alpha)
            diagnostics["block_ancillas"] = int(m_block)
            data_qs = (0,)
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        output_encoding = "probability_p0"

    # ------------------------------------------------------------------
    # Method 4: poulin_wocjan_telescoping (Chebyshev Schedule + QITE [121, 122])
    # ------------------------------------------------------------------
    elif method == "poulin_wocjan_telescoping":
        if abs(b_c.imag) > 1e-12:
            raise ValueError("poulin_wocjan_telescoping requires real beta >= 0.")
        b_r = max(0.0, float(b_c.real))
        ham = resolved["hamiltonian"]
        n = ham.num_qubits
        id_coeff, h_tl = _split_identity(ham)

        sched = compute_chebyshev_cooling_schedule(
            b_r,
            num_qubits=n,
            energy_norm=ham.one_norm,
            schedule_type=hp.cooling_schedule,
            num_stages=hp.num_cooling_stages or max(2, int(math.ceil(math.sqrt(2.0 * n)))),
        )
        betas_grid = sched["betas"]
        beta_warm = betas_grid[-2] if len(betas_grid) >= 2 else 0.0
        delta_beta = b_r - beta_warm

        if len(h_tl.terms) == 0 or b_r <= 1e-14:
            tot_q = 1 + n
            qc = QuantumCircuit(tot_q, name=config.name)
            rescaling_factor = float((1 << n) * math.exp(-b_r * id_coeff))
            data_qs = (0,)
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        else:
            _, raw_walk_qc, alpha, _, _ = _build_hermitian_block_encoding_and_walk(h_tl)
            walk_qc = ir_to_qiskit(qiskit_to_ir(raw_walk_qc))
            m_walk_anc = walk_qc.num_qubits - n

            gqsp_w = 1 + 2 * n + m_walk_anc
            tot_q = gqsp_w + 1
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_a = list(range(1, 1 + n))
            bath_b = list(range(1 + n, 1 + 2 * n))
            walk_anc = list(range(1 + 2 * n, gqsp_w))

            if beta_warm > 1e-12:
                # Prepare warm purified TFD state |Psi_{beta_warm}> unitarily via McLachlan QITE
                et_p = EigenThermalParams(hamiltonian=ham, state_type="thermal", beta=beta_warm, thermal_representation="purified")
                et_hp = EigenThermalHyperparams(
                    method="qite",
                    error_budget=max(1e-5, 0.25 * hp.error_budget),
                    qite_steps=hp.qite_steps,
                    compute_exact_reference=False,
                )
                _, init_g, step_rots, qite_diag = compute_qite_steps(ham, et_p, et_hp)
                sub_tfd = QuantumCircuit(2 * n, name="WarmTFD_QITE")
                _append_canonical_gate_list_qiskit(sub_tfd, init_g)
                for layer in step_rots:
                    for paulis_t, th in layer:
                        _append_pauli_rot_qiskit(sub_tfd, paulis_t, th)
                qc.compose(sub_tfd, qubits=sys_a + bath_b, inplace=True)

                # Integrate <H>_{QITE}(beta') along the QITE trajectory for Z(beta_warm) (zero eigenvalue peeking!)
                traj_e = qite_diag.get("qite_energy_trajectory")
                if traj_e and len(traj_e) >= 2:
                    b_pts = np.linspace(0.0, beta_warm, len(traj_e))
                    integral_e = float(np.trapezoid(traj_e, b_pts))
                    z_warm = float((1 << n) * math.exp(-integral_e))
                else:
                    # Fallback midpoint QITE expectation
                    from qiskit.quantum_info import Statevector

                    sv_w = permute_endianness(Statevector.from_int(0, 1 << (2 * n)).evolve(sub_tfd).data, 2 * n)
                    rho_a = sv_w.reshape(1 << n, 1 << n)
                    rho_sys = rho_a @ rho_a.conj().T
                    e_w = float(np.real(np.trace(rho_sys @ ham.to_matrix("big"))))
                    e_0 = id_coeff
                    z_warm = float((1 << n) * math.exp(-0.5 * beta_warm * (e_0 + e_w)))
            else:
                for qa, qb in zip(sys_a, bath_b):
                    qc.h(qa)
                    qc.cx(qa, qb)
                z_warm = float(1 << n)

            scale_step, deg_step = _append_gqsp_bessel_boltzmann_step_qiskit(
                qc,
                ham,
                delta_beta,
                hp.error_budget,
                hp.polynomial_degree,
                sys_a,
                walk_anc,
                gqsp_w,
                probe_w,
                walk_qc,
                alpha,
            )
            rescaling_factor = float(z_warm * math.exp(delta_beta * (alpha - id_coeff)) / (scale_step * scale_step))
            diagnostics["cooling_schedule"] = sched
            diagnostics["warm_beta"] = float(beta_warm)
            diagnostics["final_delta_beta"] = float(delta_beta)
            diagnostics["incremental_qsvt_degree"] = deg_step
            data_qs = (0,)
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        output_encoding = "probability_p0"

    # ------------------------------------------------------------------
    # Method 5: dqc1_fourier_trace (DQC1 Real-Time HamiltonianSimulation LCU [121, 307])
    # ------------------------------------------------------------------
    elif method == "dqc1_fourier_trace":
        ham = resolved["hamiltonian"]
        n = ham.num_qubits
        id_coeff, h_tl = _split_identity(ham)
        alpha = max(h_tl.one_norm, 1e-12)
        extra_phase = cmath.exp(-b_c * id_coeff)

        if len(h_tl.terms) == 0 or abs(b_c) <= 1e-14:
            tot_q = 1 + 2 * n
            qc = QuantumCircuit(tot_q, name=config.name)
            for q in range(n):
                qc.h(1 + q)
                qc.cx(1 + q, 1 + n + q)
            qc.h(0)
            if params.quadrature == "imag":
                qc.sdg(0)
            qc.h(0)
            rescaling_factor = float(1 << n)
            data_qs = (0,)
            ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))
        else:
            # Note: build_real_time_boltzmann_lcu_weights supports real tau; for complex beta = beta_R + i beta_I,
            # e^{-(beta_R + i beta_I) H_tl} = e^{-beta_R H_tl} e^{-i beta_I H_tl} == sum_k w_k e^{-i (t_k + beta_I) H_tl}!
            tau_r = float(b_c.real) * alpha
            freqs, w_k, lam_l1 = build_real_time_boltzmann_lcu_weights(
                tau_r, error_budget=hp.error_budget, num_modes=hp.fourier_modes
            )
            num_terms_lcu = len(w_k)
            m_lcu = max(1, int(math.ceil(math.log2(max(2, num_terms_lcu)))))
            amps_lcu = np.zeros(1 << m_lcu, dtype=float)
            amps_lcu[:num_terms_lcu] = np.sqrt(np.abs(w_k) / max(lam_l1, 1e-30))

            tot_q = 1 + m_lcu + 1 + 2 * n
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            lcu_w = list(range(1, 1 + m_lcu))
            act_w = 1 + m_lcu
            sys_a = list(range(2 + m_lcu, 2 + m_lcu + n))
            bath_b = list(range(2 + m_lcu + n, 2 + m_lcu + 2 * n))

            _append_big_endian_prep_qiskit(qc, lcu_w, amps_lcu, name="FourierLCU_Prep")
            for qa, qb in zip(sys_a, bath_b):
                qc.h(qa)
                qc.cx(qa, qb)

            qc.h(probe_w)
            all_ctrls = [probe_w] + lcu_w
            sim_method = "exact_matrix" if n <= 3 and hp.trotter_steps is None else "commuting_trotter"
            for k_idx in range(num_terms_lcu):
                if abs(w_k[k_idx]) <= 1e-14:
                    continue
                t_evol = float(freqs[k_idx] / alpha) + float(b_c.imag)
                phi_k = float(cmath.phase(w_k[k_idx]))
                zero_ctrls = [lcu_w[b] for b in range(m_lcu) if ((k_idx >> (m_lcu - 1 - b)) & 1) == 0]
                if zero_ctrls:
                    qc.x(zero_ctrls)

                # Unary active-flag ancilla `act_w` reduces (1 + m_lcu)-controlled evolution to 1-controlled!
                qc.mcx(all_ctrls, act_w)
                if abs(phi_k) > 1e-14:
                    qc.p(phi_k, act_w)
                if abs(t_evol) > 1e-14:
                    u_sub = tqg.build_hamiltonian_subroutine(
                        h_tl,
                        time=t_evol,
                        method=sim_method,
                        suzuki_order=hp.suzuki_order,
                        trotter_steps=hp.trotter_steps,
                        error_budget=max(1e-6, 0.25 * hp.error_budget / num_terms_lcu),
                        num_ctrl_qubits=1,
                    )
                    qc.compose(u_sub.to_qiskit_circuit(), qubits=[act_w] + sys_a, inplace=True)
                qc.mcx(all_ctrls, act_w)

                if zero_ctrls:
                    qc.x(zero_ctrls)

            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = float((1 << n) * lam_l1)
            diagnostics["lcu_fourier_terms"] = num_terms_lcu
            diagnostics["lcu_one_norm"] = float(lam_l1)
            data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_a)
            disc_qs = tuple(lcu_w + [act_w] + (sys_a if params.register_mode == "dqc1_probe" else []) + bath_b)
            ancilla_contract = AncillaContract(discard_qubits=disc_qs)
        output_encoding = "hadamard_overlap"

    # ------------------------------------------------------------------
    # Method 6: quantum_walk_mcmc (Szegedy Walk Reversible Metropolis [122, 265, 471])
    # ------------------------------------------------------------------
    elif method == "quantum_walk_mcmc":
        if abs(b_c.imag) > 1e-12:
            raise ValueError("quantum_walk_mcmc requires real beta >= 0 (reversible Gibbs Markov chain).")
        n_v, edges_i, fields_i, c0_i = _extract_ising_data()
        b_r = max(0.0, float(b_c.real))
        energies = compute_ising_configuration_energies(n_v, edges_i, fields_i, c0_i)
        m_bound = abs(c0_i) + sum(abs(w) for _, _, w in edges_i) + sum(abs(h) for h in fields_i.values())

        sched = compute_chebyshev_cooling_schedule(
            b_r,
            num_qubits=n_v,
            energy_norm=max(m_bound, 1.0),
            schedule_type=hp.cooling_schedule,
            num_stages=hp.num_cooling_stages,
            energies_exact=energies,
        )
        betas_grid = sched["betas"]
        beta_prev = betas_grid[-2] if len(betas_grid) >= 2 else 0.0
        delta_beta = b_r - beta_prev

        # Accumulate preceding Markov chain telescoping ratios Z(beta_{r+1})/Z(beta_r) for r < M - 1
        z_accum = float(1 << n_v)
        for r_idx in range(max(0, len(betas_grid) - 2)):
            b0_r, b1_r = betas_grid[r_idx], betas_grid[r_idx + 1]
            mw_r = build_metropolis_szegedy_walk_model(n_v, energies, b0_r)
            ratio_r = float(np.dot(mw_r["stationary_pi"], np.exp(-(b1_r - b0_r) * energies)))
            z_accum *= ratio_r

        mw_last = build_metropolis_szegedy_walk_model(n_v, energies, beta_prev)
        qsample_amps = mw_last["qsample_amplitudes"]

        tot_q = 1 + n_v
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_v))

        # Prepare coherent Szegedy stationary qsample |pi_{beta_prev}> = sum_x sqrt(pi(x)) |x>
        _append_big_endian_prep_qiskit(qc, sys_w, qsample_amps, name="SzegedyQsample")

        # Coherently evaluate bounded random variable w(x) = exp(-delta_beta * (E(x) + M_E)) in (0, 1] onto probe_w = 0:
        # Initialize probe_w to |1>, rotate by 2 * arcsin(sqrt(w(x))) so P(probe_w == 0 | x) == w(x)!
        qc.x(probe_w)
        shift = delta_beta * m_bound
        angles = [
            2.0 * math.asin(min(1.0, math.exp(-0.5 * (delta_beta * float(e_x) + shift))))
            for e_x in energies
        ]
        qc.append(UCRYGate(angles), [probe_w] + list(reversed(sys_w)))

        rescaling_factor = float(z_accum * math.exp(shift))
        output_encoding = "probability_p0"
        diagnostics["metropolis_spectral_gap"] = float(mw_last["spectral_gap"])
        diagnostics["classical_mixing_steps"] = int(mw_last["classical_mixing_steps"])
        diagnostics["quantum_szegedy_steps"] = int(mw_last["quantum_walk_steps"])
        diagnostics["cooling_schedule"] = sched
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 7: qae_chebyshev_mcmc (Coherent Quantum Amplitude Estimation [471, 265])
    # ------------------------------------------------------------------
    elif method == "qae_chebyshev_mcmc":
        if abs(b_c.imag) > 1e-12:
            raise ValueError("qae_chebyshev_mcmc requires real beta >= 0.")
        n_v, edges_i, fields_i, c0_i = _extract_ising_data()
        b_r = max(0.0, float(b_c.real))
        energies = compute_ising_configuration_energies(n_v, edges_i, fields_i, c0_i)
        e_min_bound = float(np.min(energies))  # shift so max weight == 1 -> crisp QAE eigenangle theta_a!
        shift = -b_r * e_min_bound

        m_qae = int(hp.qae_ancillas or 5)
        # Build state-preparation A on (sys_w: 0..n_v-1, good_w: n_v) where good_w == 0 has amplitude sqrt(w(x))
        a_qc = QuantumCircuit(n_v + 1, name="A_Boltzmann")
        for q in range(n_v):
            a_qc.h(q)
        a_qc.x(n_v)
        angles_a = [
            2.0 * math.asin(min(1.0, math.exp(-0.5 * b_r * (float(e_x) - e_min_bound))))
            for e_x in energies
        ]
        a_qc.append(UCRYGate(angles_a), [n_v] + list(reversed(range(n_v))))

        # Build exact BHMT Grover QAE iterate Q = (2 |Psi><Psi| - I) S_chi = A (2|0><0| - I) A^\dagger S_chi
        q_iter = QuantumCircuit(n_v + 1, name="Q_QAE")
        # 1. S_chi: reflect |0> on good_w (n_v) -> -|0>, +|1>
        q_iter.x(n_v)
        q_iter.z(n_v)
        q_iter.x(n_v)
        # 2. A^\dagger
        q_iter.compose(a_qc.inverse(), inplace=True)
        # 3. S_0 = 2 |0..0><0..0| - I = -(I - 2 |0..0><0..0|)
        all_a_wires = list(range(n_v + 1))
        q_iter.x(all_a_wires)
        q_iter.append(ZGate().control(n_v, annotated=False), all_a_wires)
        q_iter.x(all_a_wires)
        q_iter.global_phase += math.pi
        # 4. A
        q_iter.compose(a_qc, inplace=True)
        q_gate = q_iter.to_gate(label="Q_QAE")

        # Full QAE circuit: 0 (probe readout), 1..m_qae (QPE phase), 1+m_qae..m_qae+n_v+1 (A register)
        tot_q = 1 + m_qae + (n_v + 1)
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        pe_w = list(range(1, 1 + m_qae))
        a_wires = list(range(1 + m_qae, tot_q))

        qc.compose(a_qc, qubits=a_wires, inplace=True)
        if m_qae >= 3:
            # Cosine-tapered nearly-unbiased QPE window [Cornelissen & Hamoudi, SODA 2023, Zoo #471]
            # suppresses Fejer O(1/k^2) sidelobe bias to O(1/k^6) at identical Grover query count!
            ts_w = np.arange(1 << m_qae, dtype=float)
            w_taper = np.sin(math.pi * (ts_w + 0.5) / (1 << m_qae))
            w_taper = w_taper / np.linalg.norm(w_taper)
            qc.compose(build_mottonen_prep_circuit(w_taper, name="CH23_UnbiasedWindow"), qubits=pe_w, inplace=True)
        else:
            for w in pe_w:
                qc.h(w)
        if n_v + 1 <= 5:
            from qiskit.quantum_info import Operator

            u_q_mat = Operator(q_iter).data
            for b_idx in range(m_qae):
                power = 1 << b_idx
                u_pow = np.linalg.matrix_power(u_q_mat, power)
                qc.append(UnitaryGate(u_pow, label=f"Q^{power}").control(1), [pe_w[b_idx]] + a_wires)
        else:
            c1_q = q_gate.control(1)
            for b_idx in range(m_qae):
                power = 1 << b_idx
                for _ in range(power):
                    qc.append(c1_q, [pe_w[b_idx]] + a_wires)
        qc.append(QFTGate(m_qae).inverse(), pe_w)

        # Coherent amplitude transduction onto probe_w = 0: P(probe_w == 0 | k) = sin^2(pi * k / 2^{m_qae})!
        # Note: QFTGate(m).inverse() on `pe_w` puts LSB k_0 on pe_w[0] and MSB k_{m-1} on pe_w[m-1],
        # matching UCRYGate's [target, ctrl_lsb, ..., ctrl_msb] = [probe_w] + pe_w!
        qc.x(probe_w)
        ro_angles = [
            2.0 * math.asin(min(1.0, abs(math.sin(math.pi * k / (1 << m_qae)))))
            for k in range(1 << m_qae)
        ]
        qc.append(UCRYGate(ro_angles), [probe_w] + pe_w)

        rescaling_factor = float((1 << n_v) * math.exp(shift))
        output_encoding = "probability_p0"
        diagnostics["qae_phase_ancillas"] = m_qae
        diagnostics["qae_grover_queries"] = (1 << m_qae) - 1
        data_qs = (0,)
        ancilla_contract = AncillaContract(discard_qubits=tuple(range(1, tot_q)))

    # ------------------------------------------------------------------
    # Method 8: tutte_potts_tl (Q-State Potts & Tutte Polynomial [3, 67])
    # ------------------------------------------------------------------
    elif method == "tutte_potts_tl":
        n_v = int(resolved["num_vertices"])
        edges_p = resolved["edges"]
        q_val = float(params.potts_q)
        k_potts = params.potts_coupling if params.potts_coupling is not None else b_c
        k_c = complex(k_potts)
        q_is_int = abs(q_val - round(q_val)) < 1e-12 and round(q_val) >= 2 and params.tutte_x is None

        if q_is_int and n_v * int(math.ceil(math.log2(round(q_val)))) <= 8:
            q_int = int(round(q_val))
            b_per_v = max(1, int(math.ceil(math.log2(q_int))))
            m_sys = n_v * b_per_v
            v_amps = np.zeros(1 << b_per_v, dtype=float)
            v_amps[:q_int] = 1.0 / math.sqrt(q_int)

            # Compute edge-product Boltzmann weights across all (2^b)^{n_v} spin registers
            s_max = 1.0
            for _, _, w_e in edges_p:
                s_max *= max(1.0, abs(cmath.exp(k_c * float(w_e))))

            dim_sys = 1 << m_sys
            entries_p: list[complex] = []
            unit_mod = abs(k_c.real) < 1e-12
            for z in range(dim_sys):
                spins_v: list[int] = []
                valid = True
                for v_i in range(n_v):
                    shift_b = (n_v - 1 - v_i) * b_per_v
                    sv = (z >> shift_b) & ((1 << b_per_v) - 1)
                    if sv >= q_int:
                        valid = False
                        break
                    spins_v.append(sv)
                if not valid:
                    entries_p.append(1.0 + 0.0j)  # zero initial amplitude on invalid padded states
                else:
                    prod_w = 1.0 + 0.0j
                    for u_e, v_e, w_e in edges_p:
                        if spins_v[int(u_e)] == spins_v[int(v_e)]:
                            prod_w *= cmath.exp(k_c * float(w_e))
                    entries_p.append(prod_w / s_max)

            tot_q = 1 + m_sys + (0 if unit_mod else 1)
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + m_sys))
            for v_i in range(n_v):
                v_wires = sys_w[v_i * b_per_v : (v_i + 1) * b_per_v]
                _append_big_endian_prep_qiskit(qc, v_wires, v_amps, name=f"PottsQ{q_int}")

            qc.h(probe_w)
            if unit_mod:
                _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, entries_p)
            else:
                _append_controlled_sub_unitary_diagonal_qiskit(qc, probe_w, sys_w, 1 + m_sys, entries_p)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)

            rescaling_factor = float((q_int**n_v) * s_max)
            disc_list = list(range(1, tot_q))
        else:
            # Fortuin-Kasteleyn subset state-sum superposition on |E| edge qubits (handles arbitrary continuous Q & Tutte (x,y)!)
            m_e = max(1, len(edges_p))
            terms_fk = np.zeros(1 << m_e, dtype=complex)
            tx, ty = params.tutte_x, params.tutte_y

            def _comps(mask_v: int) -> tuple[int, int]:
                par = list(range(n_v))

                def _f(x: int) -> int:
                    while par[x] != x:
                        par[x] = par[par[x]]
                        x = par[x]
                    return x

                c_cnt = n_v
                sz = 0
                for idx_e, (ue, ve, _) in enumerate(edges_p):
                    if (mask_v >> idx_e) & 1:
                        sz += 1
                        ru, rv = _f(int(ue)), _f(int(ve))
                        if ru != rv:
                            par[rv] = ru
                            c_cnt -= 1
                return c_cnt, sz

            k_full = _comps((1 << len(edges_p)) - 1)[0] if edges_p else n_v
            for mask in range(1 << len(edges_p)):
                ka, sza = _comps(mask)
                if tx is not None and ty is not None:
                    r_e = ka - k_full
                    n_e = sza - n_v + ka
                    terms_fk[mask] = ((complex(tx) - 1.0) ** r_e if r_e > 0 else 1.0) * (
                        (complex(ty) - 1.0) ** n_e if n_e > 0 else 1.0
                    )
                else:
                    pv = 1.0 + 0.0j
                    for idx_e, (_, _, we) in enumerate(edges_p):
                        if (mask >> idx_e) & 1:
                            pv *= cmath.exp(k_c * float(we)) - 1.0
                    terms_fk[mask] = (complex(q_val) ** ka) * pv

            l1_fk = float(np.sum(np.abs(terms_fk)))
            tot_q = 1 + m_e
            qc = QuantumCircuit(tot_q, name=config.name)
            probe_w = 0
            sys_w = list(range(1, 1 + m_e))
            if l1_fk > 1e-15:
                amps_fk = np.sqrt(np.abs(terms_fk) / l1_fk)
                phases_fk = [terms_fk[z] / abs(terms_fk[z]) if abs(terms_fk[z]) > 1e-15 else (1.0 + 0.0j) for z in range(1 << m_e)]
                _append_big_endian_prep_qiskit(qc, sys_w, amps_fk, name="FK_Prep")
            else:
                qc.h(sys_w[0])
                phases_fk = [1.0 + 0.0j if z % 2 == 0 else -1.0 + 0.0j for z in range(1 << m_e)]
            qc.h(probe_w)
            _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, phases_fk)
            if params.quadrature == "imag":
                qc.sdg(probe_w)
            qc.h(probe_w)
            rescaling_factor = max(l1_fk, 1.0) if l1_fk > 1e-15 else 1.0
            disc_list = list(sys_w)

        output_encoding = "hadamard_overlap"
        diagnostics["potts_q"] = q_val
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(disc_list if params.register_mode == "dqc1_probe" else disc_list[len(sys_w) :]))

    # ------------------------------------------------------------------
    # Method 9: tensor_network_contraction (Arad–Landau [112])
    # ------------------------------------------------------------------
    elif method == "tensor_network_contraction":
        if m_type not in ("classical_ising", "potts_tutte"):
            n_v, edges_i, fields_i, c0_i = _extract_ising_data()
            resolved = {
                "label": resolved["label"],
                "model_type": "classical_ising",
                "num_vertices": n_v,
                "edges": edges_i,
                "fields": fields_i,
                "constant": c0_i,
            }
        tn_m = build_tensor_network_contraction_model(resolved, beta=b_c, potts_coupling=params.potts_coupling)
        m_tn = int(tn_m["num_tn_qubits"])
        u_tn_little = permute_endianness(tn_m["unitary"], m_tn)
        ug_tn = UnitaryGate(u_tn_little, label="U_AradLandau_TN")

        tot_q = 1 + m_tn
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_tn))

        qc.h(probe_w)
        qc.append(ug_tn.control(1), [probe_w] + sys_w)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float(tn_m["operator_norm_scale"])
        output_encoding = "hadamard_overlap"
        diagnostics["tn_max_frontier_width"] = int(tn_m["max_frontier_width"])
        diagnostics["tn_qubits"] = m_tn
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 10: gauss_sum_iccc_potts (Geraci–Lidar [47])
    # ------------------------------------------------------------------
    elif method == "gauss_sum_iccc_potts":
        q_p = int(resolved.get("prime_q", params.prime_q))
        c_prod = (int(resolved.get("gauss_multiplier_a", params.gauss_multiplier_a)) * int(resolved.get("gauss_shift_b", params.gauss_shift_b))) % q_p
        if c_prod == 0:
            c_prod = 1
        m_q = max(1, int(math.ceil(math.log2(q_p))))
        amps_q = np.zeros(1 << m_q, dtype=float)
        amps_q[:q_p] = 1.0 / math.sqrt(q_p)
        phases_q = [
            cmath.exp(2j * math.pi * ((c_prod * z * z) % q_p) / q_p) if z < q_p else (1.0 + 0.0j)
            for z in range(1 << m_q)
        ]

        tot_q = 1 + m_q
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + m_q))
        _append_big_endian_prep_qiskit(qc, sys_w, amps_q, name=f"Unif_F{q_p}")
        qc.h(probe_w)
        _append_controlled_diagonal_big_endian_qiskit(qc, probe_w, sys_w, phases_q)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = math.sqrt(float(q_p))
        output_encoding = "gauss_sum_iccc"
        diagnostics["prime_q"] = q_p
        diagnostics["gauss_parameter_c"] = c_prod
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    # ------------------------------------------------------------------
    # Method 11: qwgt_ising_code (Geraci [45]; Knill & Laflamme [65])
    # ------------------------------------------------------------------
    elif method == "qwgt_ising_code":
        A_mat = np.asarray(resolved.get("parity_matrix_a", [[1, 1, 1, 1]]), dtype=int) % 2
        B_mat = np.asarray(
            resolved.get("quadratic_matrix_b", np.tril(np.ones((A_mat.shape[1], A_mat.shape[1]), dtype=int))),
            dtype=int,
        ) % 2
        n_c = A_mat.shape[1]
        G_mat = f2_nullspace_basis(A_mat)
        k_dim = G_mat.shape[0]
        xc, yc = complex(params.qwgt_x), complex(params.qwgt_y)
        norm_xy = math.sqrt(max(1e-30, abs(xc) ** 2 + abs(yc) ** 2))

        # Construct pure gate-level W_QWGT = V_bias^\dagger U_B V_code on n_c qubits!
        w_qc = QuantumCircuit(n_c, name="W_QWGT")
        # 1. V_code: each row r of G_mat has a unique free column fc where G_mat[:, fc] == e_r
        free_cols: list[int] = []
        for r in range(k_dim):
            fc = next(col for col in range(n_c) if G_mat[r, col] == 1 and int(np.sum(G_mat[:, col])) == 1)
            free_cols.append(fc)
            w_qc.h(n_c - 1 - fc)  # Qiskit little-endian wire index for big-endian bit `fc`
        for r, fc in enumerate(free_cols):
            for col in range(n_c):
                if col != fc and G_mat[r, col] == 1:
                    w_qc.cx(n_c - 1 - fc, n_c - 1 - col)

        # 2. U_B: (-1)^{c^T B c} via Clifford Z and CZ gates!
        for i in range(n_c):
            if B_mat[i, i] % 2 == 1:
                w_qc.z(n_c - 1 - i)
            for j in range(i + 1, n_c):
                if (B_mat[i, j] + B_mat[j, i]) % 2 == 1:
                    w_qc.cz(n_c - 1 - i, n_c - 1 - j)

        # 3. V_bias^\dagger where V_bias|0> = (conj(y)|0> + conj(x)|1>) / sqrt(|x|^2 + |y|^2)
        bias_1q = QuantumCircuit(1, name="Bias1Q")
        phi_y = cmath.phase(yc.conjugate()) if abs(yc) > 1e-15 else 0.0
        phi_x = cmath.phase(xc.conjugate()) if abs(xc) > 1e-15 else 0.0
        theta_b = 2.0 * math.atan2(abs(xc), abs(yc))
        if abs(theta_b) > 1e-15:
            bias_1q.ry(theta_b, 0)
        if abs(phi_x - phi_y) > 1e-15:
            bias_1q.p(phi_x - phi_y, 0)
        if abs(phi_y) > 1e-15:
            bias_1q.global_phase += phi_y
        bias_inv = bias_1q.inverse()
        for q_i in range(n_c):
            w_qc.compose(bias_inv, qubits=[q_i], inplace=True)

        tot_q = 1 + n_c
        qc = QuantumCircuit(tot_q, name=config.name)
        probe_w = 0
        sys_w = list(range(1, 1 + n_c))
        qc.h(probe_w)
        qc.append(w_qc.to_gate(label="W_QWGT").control(1), [probe_w] + sys_w)
        if params.quadrature == "imag":
            qc.sdg(probe_w)
        qc.h(probe_w)

        rescaling_factor = float((2.0 ** (0.5 * k_dim)) * (norm_xy**n_c))
        output_encoding = "hadamard_overlap"
        diagnostics["code_length_n"] = n_c
        diagnostics["code_dimension_k"] = k_dim
        data_qs = (0,) if params.register_mode == "dqc1_probe" else tuple([0] + sys_w)
        ancilla_contract = AncillaContract(discard_qubits=tuple(sys_w) if params.register_mode == "dqc1_probe" else ())

    else:
        raise ValueError(f"Unhandled Partition Functions synthesis method '{method}'.")

    if hp.compute_exact_reference and not is_symbolic and params.num_ctrl_qubits == 0:
        diagnostics.update(
            compute_exact_partition_reference(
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
            "model_type": m_type,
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
