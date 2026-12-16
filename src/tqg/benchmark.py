"""Pareto Frontier Benchmark Suite & Visual SVG/HTML Resource Cards (Item 19b)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import html
import math
import time
from typing import Any

import tqg
from tqg.core.operators import PauliHamiltonian
from tqg.core.subroutine import CompiledSubroutine


@dataclass
class BenchmarkPoint:
    """Metrics for one candidate Hamiltonian simulation configuration."""

    label: str
    method: str
    suzuki_order: int
    error_budget: float
    num_qubits: int
    num_ancillas: int
    two_qubit_gates: int
    depth: int
    l2_error: float
    fidelity: float
    compile_ms: float
    pareto_optimal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_pareto_benchmark(
    hamiltonian: Any,
    evolution_time: float = 0.8,
    *,
    candidates: list[dict[str, Any]] | None = None,
    initial_state: str | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate synthesis candidates and compute the 2Q-gate vs. L2-error Pareto-optimal frontier."""
    ham = PauliHamiltonian.from_any(hamiltonian)
    n = ham.num_qubits
    init_s = initial_state or ("1" + "0" * (n - 1) if n >= 2 else "0")

    if candidates is None:
        candidates = [
            {"label": "Lie-Trotter (eps=1e-2)", "method": "lie_trotter", "suzuki_order": 1, "error_budget": 1e-2},
            {"label": "Suzuki-2 (eps=1e-3)", "method": "suzuki_trotter", "suzuki_order": 2, "error_budget": 1e-3},
            {"label": "Commuting-Suzuki-2 (eps=1e-4)", "method": "commuting_trotter", "suzuki_order": 2, "error_budget": 1e-4},
            {"label": "Commuting-Suzuki-4 (eps=1e-5)", "method": "commuting_trotter", "suzuki_order": 4, "error_budget": 1e-5},
            {"label": "LCU-Taylor (eps=1e-6)", "method": "lcu_taylor", "suzuki_order": 2, "error_budget": 1e-6},
            {"label": "Exact-Matrix", "method": "exact_matrix", "suzuki_order": 2, "error_budget": 1e-12},
        ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        sub = tqg.build_hamiltonian_subroutine(
            ham,
            time=evolution_time,
            method=cand["method"],
            suzuki_order=int(cand.get("suzuki_order", 2)),
            error_budget=float(cand.get("error_budget", 1e-4)),
            trotter_steps=cand.get("trotter_steps"),
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        res = tqg.ExecutionEngine().execute(
            sub,
            tqg.TQGConfig(parameters={"hamiltonian": ham, "evolution_time": evolution_time, "initial_state": init_s}),
        )
        rs = res.resources
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=int(cand.get("suzuki_order", 2)),
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=float(res.l2_error_vs_exact or 0.0),
                fidelity=float(res.fidelity_vs_exact or 1.0),
                compile_ms=comp_ms,
            )
        )

    # Mark Pareto-optimal points: not strictly dominated on BOTH (two_qubit_gates, l2_error)
    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-15)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-14)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def format_benchmark_markdown(points: list[BenchmarkPoint]) -> str:
    lines = [
        "| Candidate | Method | Qubits (Anc) | 2Q Gates | Depth | L2 Error | Fidelity | Pareto |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in points:
        flag = "YES" if p.pareto_optimal else ""
        lines.append(
            f"| {p.label} | `{p.method}` | {p.num_qubits} ({p.num_ancillas}) | "
            f"{p.two_qubit_gates} | {p.depth} | {p.l2_error:.2e} | {p.fidelity:.8f} | **{flag}** |"
        )
    return "\n".join(lines)


def render_subroutine_svg_card(subroutine: CompiledSubroutine) -> str:
    """Render a compact, self-contained SVG visual resource card for UI / MCP / Notebook inspection."""
    rs = subroutine.resource_summary()
    title = html.escape(rs["name"])
    algo = html.escape(rs["algorithm"])
    lang = html.escape(rs["source_language"])
    q_tot = rs["num_qubits"]
    q_anc = rs["num_ancilla_qubits"]
    q_disc = rs.get("num_discard_qubits", 0)
    g_2q = rs["two_qubit_gates"]
    depth = rs["depth"]
    tot_i = rs["total_instructions"]
    aux_lbl = f"anc: {q_anc}, bath: {q_disc}" if q_disc else f"ancillas: {q_anc}"

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="520" height="170" viewBox="0 0 520 170">'
        f'<rect width="520" height="170" rx="12" fill="#0f172a" stroke="#38bdf8" stroke-width="2"/>'
        f'<text x="20" y="34" fill="#f8fafc" font-family="monospace" font-size="16" font-weight="bold">TQG Subroutine: {title}</text>'
        f'<text x="20" y="56" fill="#94a3b8" font-family="monospace" font-size="12">{algo} | engine: {lang}</text>'
        f'<line x1="20" y1="68" x2="500" y2="68" stroke="#334155" stroke-width="1"/>'
        f'<text x="20" y="96" fill="#38bdf8" font-family="monospace" font-size="13">Qubits: {q_tot} ({aux_lbl})</text>'
        f'<text x="270" y="96" fill="#a78bfa" font-family="monospace" font-size="13">2Q Entangling Gates: {g_2q}</text>'
        f'<text x="20" y="124" fill="#34d399" font-family="monospace" font-size="13">Circuit Depth: {depth}</text>'
        f'<text x="270" y="124" fill="#fbbf24" font-family="monospace" font-size="13">Total Instructions: {tot_i}</text>'
        f'<text x="20" y="150" fill="#64748b" font-family="monospace" font-size="11">Subnormalization: {rs["subnormalization"]:.4f} | Params: {rs["free_parameters"]}</text>'
        f"</svg>"
    )


def run_eigen_thermal_benchmark(
    hamiltonian: Any,
    *,
    state_type: str = "ground_state",
    beta: float = 1.5,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate eigenstate or thermal Gibbs state synthesis candidates and compute the 2Q-gate vs error Pareto frontier."""
    ham = PauliHamiltonian.from_any(hamiltonian)
    is_thermal = state_type.lower() in ("thermal", "gibbs")

    if candidates is None:
        if is_thermal:
            candidates = [
                {"label": "Variational-FreeEnergy", "method": "variational_free_energy", "error_budget": 1e-3},
                {"label": "Unitary-QITE-TFD", "method": "qite", "error_budget": 1e-3},
                {"label": "MPS-Sequential-TFD", "method": "mps_sequential", "error_budget": 1e-8},
                {"label": "QSVT-Bessel-Gibbs", "method": "qsvt_chebyshev", "error_budget": 1e-6},
                {"label": "OFT-KMS-Gibbs-Sampler", "method": "oft_gibbs_sampler", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Variational-HVA", "method": "variational_free_energy", "error_budget": 1e-3},
                {"label": "Adiabatic-Cubic", "method": "adiabatic", "error_budget": 1e-3},
                {"label": "Unitary-QITE", "method": "qite", "error_budget": 1e-4},
                {"label": "MPS-Sequential", "method": "mps_sequential", "error_budget": 1e-8},
                {"label": "QSVT-Chebyshev", "method": "qsvt_chebyshev", "error_budget": 1e-6},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        cfg = tqg.TQGConfig(
            algorithm="preparing_eigenstates_and_thermal_states",
            parameters={"hamiltonian": ham, "state_type": state_type, "beta": beta},
            hyperparameters={
                "method": cand["method"],
                "error_budget": float(cand.get("error_budget", 1e-4)),
            },
        )
        sub = tqg.compile_subroutine(cfg)
        comp_ms = (time.perf_counter() - t0) * 1000.0
        res = tqg.ExecutionEngine().execute(sub, cfg)
        rs = res.resources
        err_metric = float(
            res.raw_backend_data.get("trace_distance_vs_exact")
            if "trace_distance_vs_exact" in res.raw_backend_data
            else (res.l2_error_vs_exact if res.l2_error_vs_exact is not None else max(0.0, 1.0 - (res.fidelity_vs_exact or 1.0)))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_metric,
                fidelity=float(res.fidelity_vs_exact or 1.0),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-15)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-14)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_quantum_chaos_benchmark(
    hamiltonian: Any,
    *,
    evolution_time: float = 0.8,
    correlation_type: str = "otoc",
    ensemble: str = "infinite_temperature",
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate quantum chaos / OTOC / Loschmidt echo synthesis candidates and compute the
    2Q-gate vs. correlator error Pareto-optimal frontier.
    """
    ham = PauliHamiltonian.from_any(hamiltonian)
    is_echo = correlation_type.lower() in ("loschmidt_echo", "echo", "fidelity_decay")

    if candidates is None:
        if is_echo:
            candidates = [
                {"label": "DQC1-Trotter2 (eps=1e-2)", "method": "dqc1_hadamard_trace", "suzuki_order": 2, "error_budget": 1e-2},
                {"label": "DQC1-Trotter2 (eps=1e-4)", "method": "dqc1_hadamard_trace", "suzuki_order": 2, "error_budget": 1e-4},
                {"label": "DQC1-Trotter4 (eps=1e-5)", "method": "dqc1_hadamard_trace", "suzuki_order": 4, "error_budget": 1e-5},
                {"label": "GQSP-Echo (eps=1e-6)", "method": "gqsp_interferometric", "suzuki_order": 2, "error_budget": 1e-6},
            ]
        else:
            candidates = [
                {"label": "Swingle-Trotter2 (eps=1e-2)", "method": "swingle_interferometric", "suzuki_order": 2, "error_budget": 1e-2},
                {"label": "Swingle-Trotter2 (eps=1e-4)", "method": "swingle_interferometric", "suzuki_order": 2, "error_budget": 1e-4},
                {"label": "Swingle-Trotter4 (eps=1e-5)", "method": "swingle_interferometric", "suzuki_order": 4, "error_budget": 1e-5},
                {"label": "TFD-Parallel-OTOC (eps=1e-4)", "method": "tfd_purified_otoc", "suzuki_order": 2, "error_budget": 1e-4},
                {"label": "DQC1-Controlled-OTOC (eps=1e-4)", "method": "dqc1_hadamard_trace", "suzuki_order": 2, "error_budget": 1e-4},
                {"label": "GQSP-Interferometric (eps=1e-6)", "method": "gqsp_interferometric", "suzuki_order": 2, "error_budget": 1e-6},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        cfg = tqg.TQGConfig(
            algorithm="quantum_chaos_and_dynamical_correlations",
            parameters={
                "hamiltonian": ham,
                "evolution_time": evolution_time,
                "correlation_type": "loschmidt_echo" if is_echo else "otoc",
                "ensemble": ensemble,
                "observables": [{"Z": 1.0}],
            },
            hyperparameters={
                "method": cand["method"],
                "suzuki_order": int(cand.get("suzuki_order", 2)),
                "error_budget": float(cand.get("error_budget", 1e-4)),
            },
        )
        sub = tqg.compile_subroutine(cfg)
        comp_ms = (time.perf_counter() - t0) * 1000.0
        res = tqg.ExecutionEngine().execute(sub, cfg)
        rs = res.resources
        exact_q = float(sub.diagnostics.get("exact_measured_quadrature", 0.0))
        sim_q = float(res.expectation_values[0]) if res.expectation_values else 0.0
        err_val = abs(sim_q - exact_q)
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=int(cand.get("suzuki_order", 2)),
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact or max(0.0, 1.0 - err_val)),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-15)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-14)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_knot_invariants_benchmark(
    knot: str | list[int] = "figure_eight",
    *,
    num_strands: int | None = None,
    closure: str = "trace",
    invariant_type: str = "jones",
    root_of_unity_k: int = 5,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Knot Invariants* synthesis candidates across topological & homological families
    and compute the 2Q-gate vs. invariant approximation error Pareto-optimal frontier.
    """
    is_kh = invariant_type.lower() in ("khovanov", "khovanov_homology", "betti")
    if candidates is None:
        if is_kh:
            candidates = [
                {"label": "Khovanov-GQSP-d2", "method": "khovanov_hodge_qsvt", "qsvt_degree": 2, "trotter_steps": 1, "error_budget": 5e-2},
                {"label": "Khovanov-GQSP-d6", "method": "khovanov_hodge_qsvt", "qsvt_degree": 6, "trotter_steps": 2, "error_budget": 1e-3},
                {"label": "Khovanov-GQSP-d12", "method": "khovanov_hodge_qsvt", "qsvt_degree": 12, "trotter_steps": 3, "error_budget": 1e-5},
                {"label": "Khovanov-QPE-3bit", "method": "khovanov_hodge_qpe", "qpe_ancillas": 3, "trotter_steps": 2, "error_budget": 1e-3},
            ]
        elif closure == "plat":
            candidates = [
                {"label": "AJL-ControlFree-Plat", "method": "ajl_control_free", "error_budget": 1e-4},
                {"label": "Fibonacci-Compact-Plat", "method": "fibonacci_anyon_braiding", "error_budget": 1e-4},
                {"label": "AJL-Controlled-StepLocal", "method": "ajl_step_local", "error_budget": 1e-4},
                {"label": "SWAP-Twirled-Norm", "method": "swap_twirled_jones_norm", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "AJL-ControlFree-Trace", "method": "ajl_control_free", "error_budget": 1e-4},
                {"label": "Fibonacci-Compact-Trace", "method": "fibonacci_anyon_braiding", "error_budget": 1e-4},
                {"label": "AJL-Controlled-StepLocal", "method": "ajl_step_local", "error_budget": 1e-4},
                {"label": "Shor-Jordan-DQC1", "method": "dqc1_shor_jordan", "error_budget": 1e-4},
            ]

    params_base: dict[str, Any] = {
        "closure": "trace" if is_kh else closure,
        "invariant_type": "khovanov_homology" if is_kh else invariant_type,
        "root_of_unity_k": root_of_unity_k,
        "homological_degree": 0,
        "quantum_grading": 1,
        "observables": [{"Z": 1.0}],
    }
    if isinstance(knot, str):
        params_base["knot"] = knot
    else:
        params_base["braid_word"] = knot
    if num_strands is not None:
        params_base["num_strands"] = num_strands

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        hp_d: dict[str, Any] = {
            "method": cand["method"],
            "error_budget": float(cand.get("error_budget", 1e-4)),
        }
        for opt_k in ("qsvt_degree", "qpe_ancillas", "trotter_steps"):
            if cand.get(opt_k) is not None:
                hp_d[opt_k] = int(cand[opt_k])
        cfg = tqg.TQGConfig(
            algorithm="knot_invariants",
            parameters=params_base,
            hyperparameters=hp_d,
        )
        sub = tqg.compile_subroutine(cfg)
        comp_ms = (time.perf_counter() - t0) * 1000.0
        res = tqg.ExecutionEngine().execute(sub, cfg)
        rs = res.resources
        exact_q = float(sub.diagnostics.get("exact_measured_quadrature", 0.0))
        sim_q = float(res.expectation_values[0]) if res.expectation_values else 0.0
        scale = float(sub.diagnostics.get("rescaling_factor", 1.0))
        err_val = abs(sim_q - exact_q) * (0.5 * scale if is_kh else scale)
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, err_val))),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-12)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-11)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_three_manifold_benchmark(
    manifold: str = "genus2_lickorish",
    *,
    presentation: str | None = None,
    invariant_type: str = "turaev_viro",
    root_of_unity_r: int = 5,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Three-Manifold Invariants* synthesis candidates across Heegaard, Surgery, Mapping-Torus,
    and Cohomology Hodge families and compute the 2Q-gate vs. invariant error Pareto-optimal frontier.
    """
    is_hodge = invariant_type.lower() in ("cohomology", "cohomology_betti", "betti", "hodge")
    eff_pres = presentation or ("heegaard" if manifold in ("genus2_lickorish", "lens_3_1", "s3", "rp3") else "surgery")

    if candidates is None:
        if is_hodge:
            candidates = [
                {"label": "Manifold-Hodge-GQSP-d2", "method": "manifold_hodge_qsvt", "qsvt_degree": 2, "trotter_steps": 1, "error_budget": 5e-2},
                {"label": "Manifold-Hodge-GQSP-d6", "method": "manifold_hodge_qsvt", "qsvt_degree": 6, "trotter_steps": 2, "error_budget": 1e-3},
                {"label": "Manifold-Hodge-GQSP-d12", "method": "manifold_hodge_qsvt", "qsvt_degree": 12, "trotter_steps": 3, "error_budget": 1e-5},
                {"label": "Manifold-Hodge-QPE-3bit", "method": "manifold_hodge_qpe", "qpe_ancillas": 3, "trotter_steps": 2, "error_budget": 1e-3},
            ]
        elif eff_pres == "heegaard":
            candidates = [
                {"label": "AJKR-Concise-SU2", "method": "ajkr_heegaard_concise", "error_budget": 1e-4},
                {"label": "Fibonacci-Compact-Spine", "method": "fibonacci_heegaard_compact", "error_budget": 1e-4},
                {"label": "Heegaard-Controlled-WRT", "method": "heegaard_hadamard_wrt", "error_budget": 1e-4},
                {"label": "Heegaard-SWAP-Direct-TV", "method": "heegaard_swap_turaev_viro", "error_budget": 1e-4},
            ]
        else:
            # Cross-presentation Lens space / Surgery vs Triangulation vs DW comparison on lens_3_1
            manifold = "lens_3_1" if manifold == "genus2_lickorish" else manifold
            candidates = [
                {"label": "Heegaard-Concise", "method": "ajkr_heegaard_concise", "presentation": "heegaard", "error_budget": 1e-4},
                {"label": "Heegaard-SWAP-TV", "method": "heegaard_swap_turaev_viro", "presentation": "heegaard", "error_budget": 1e-4},
                {"label": "GMR-Kirby-Surgery", "method": "gmr_surgery_spin_network", "presentation": "surgery", "error_budget": 1e-4},
                {"label": "TV-6j-Triangulation", "method": "turaev_viro_triangulation", "presentation": "triangulation", "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        c_pres = cand.get("presentation", None if is_hodge else eff_pres)
        params_d: dict[str, Any] = {
            "manifold": manifold,
            "presentation": c_pres,
            "invariant_type": "cohomology_betti" if is_hodge else invariant_type,
            "root_of_unity_r": root_of_unity_r,
            "cohomology_degree": 1,
            "observables": [{"Z": 1.0}],
        }
        hp_d: dict[str, Any] = {
            "method": cand["method"],
            "error_budget": float(cand.get("error_budget", 1e-4)),
        }
        for opt_k in ("qsvt_degree", "qpe_ancillas", "trotter_steps"):
            if cand.get(opt_k) is not None:
                hp_d[opt_k] = int(cand[opt_k])
        cfg = tqg.TQGConfig(
            algorithm="three_manifold_invariants",
            parameters=params_d,
            hyperparameters=hp_d,
        )
        sub = tqg.compile_subroutine(cfg)
        comp_ms = (time.perf_counter() - t0) * 1000.0
        res = tqg.ExecutionEngine().execute(sub, cfg)
        rs = res.resources
        exact_q = float(sub.diagnostics.get("exact_measured_quadrature", 0.0))
        sim_q = float(res.expectation_values[0]) if res.expectation_values else 0.0
        scale = float(sub.diagnostics.get("rescaling_factor", 1.0))
        err_val = abs(sim_q - exact_q) * (0.5 * scale if is_hodge else scale)
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, err_val))),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-12)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-11)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_partition_functions_benchmark(
    model: Any = "k4_spin_glass",
    *,
    model_type: str | None = None,
    beta: float | complex | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Partition Functions* synthesis candidates across complex-temperature Ising [113, 112]
    or quantum Gibbs [121, 307, 471] regimes and compute the 2Q-gate vs. $|\\hat{Z} - Z|$ Pareto frontier.
    """
    is_quantum = (
        model_type == "quantum_gibbs"
        or not isinstance(model, str)
        or str(model).lower() in ("tfim", "heisenberg", "h2")
    )
    eff_beta: float | complex = beta if beta is not None else (0.8 if is_quantum else 0.65j)

    if candidates is None:
        if is_quantum:
            candidates = [
                {"label": "GQSP-Bessel-d2", "method": "qsvt_gibbs_trace", "polynomial_degree": 2, "error_budget": 1e-2},
                {"label": "GQSP-Bessel-d6", "method": "qsvt_gibbs_trace", "polynomial_degree": 6, "error_budget": 1e-5},
                {"label": "Poulin-Wocjan-Telescoping", "method": "poulin_wocjan_telescoping", "polynomial_degree": 2, "error_budget": 1e-4},
                {"label": "DQC1-Fourier-LCU", "method": "dqc1_fourier_trace", "fourier_modes": 4, "error_budget": 1e-4},
            ]
        elif isinstance(eff_beta, complex) and abs(eff_beta.imag) > 1e-12:
            candidates = [
                {"label": "VdN-ControlFree-Cluster", "method": "vdn_cluster_spin", "error_budget": 1e-4},
                {"label": "IQP-Controlled-Ising", "method": "iqp_complex_ising", "error_budget": 1e-4},
                {"label": "Arad-Landau-TensorNet", "method": "tensor_network_contraction", "error_budget": 1e-4},
                {"label": "DQC1-Fourier-Trace", "method": "dqc1_fourier_trace", "fourier_modes": 3, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Szegedy-Walk-MCMC", "method": "quantum_walk_mcmc", "error_budget": 1e-4},
                {"label": "Arad-Landau-TensorNet", "method": "tensor_network_contraction", "error_budget": 1e-4},
                {"label": "IQP-Dilation-Ising", "method": "iqp_complex_ising", "error_budget": 1e-4},
                {"label": "QAE-Chebyshev-5bit", "method": "qae_chebyshev_mcmc", "qae_ancillas": 5, "error_budget": 1e-3},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        params_d: dict[str, Any] = {
            "beta": eff_beta,
            "observables": [{"Z": 1.0}],
        }
        if is_quantum and not isinstance(model, str):
            params_d["hamiltonian"] = model
            params_d["model_type"] = "quantum_gibbs"
        else:
            params_d["model"] = model
            if model_type is not None:
                params_d["model_type"] = model_type

        hp_d: dict[str, Any] = {
            "method": cand["method"],
            "error_budget": float(cand.get("error_budget", 1e-4)),
        }
        for opt_k in ("polynomial_degree", "fourier_modes", "qae_ancillas", "trotter_steps"):
            if cand.get(opt_k) is not None:
                hp_d[opt_k] = int(cand[opt_k])

        cfg = tqg.TQGConfig(
            algorithm="partition_functions",
            parameters=params_d,
            hyperparameters=hp_d,
        )
        sub = tqg.compile_subroutine(cfg)
        comp_ms = (time.perf_counter() - t0) * 1000.0
        res = tqg.ExecutionEngine().execute(sub, cfg)
        rs = res.resources
        exact_q = float(sub.diagnostics.get("exact_measured_quadrature", 0.0))
        sim_q = float(res.expectation_values[0]) if res.expectation_values else 0.0
        scale = float(sub.diagnostics.get("rescaling_factor", 1.0))
        out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))
        err_val = abs(sim_q - exact_q) * (0.5 * scale if out_enc == "probability_p0" else scale)
        rel_err = err_val / max(1.0, abs(float(sub.diagnostics.get("exact_partition_abs", scale))))

        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-11)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-10)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_weight_enumerators_benchmark(
    code: Any = "knill_laflamme_bqp_4",
    *,
    enumerator_type: str | None = None,
    x_var: float | complex | None = None,
    y_var: float | complex | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Weight Enumerators* synthesis candidates across QWGT / classical linear codes
    [Knill & Laflamme, Zoo #65; Geraci, Zoo #45; Geraci & Van Bussel, Zoo #46] or quantum
    Shor–Laflamme / Rains shadow codes [Shi et al. 2025] and compute the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
        resolve_weight_enumerator_specification,
    )

    resolved = resolve_weight_enumerator_specification(code, enumerator_type=enumerator_type)
    fam = resolved["code_family"]
    et = resolved["enumerator_type"]
    is_quantum = fam.startswith("quantum") or et in ("shor_laflamme", "rains_shadow")
    is_kl = et in ("knill_laflamme_bqp", "knill_laflamme_dqc1") and resolved.get("has_unit_diagonal")

    eff_x: float | complex = x_var if x_var is not None else (4.0 if is_kl else 1.0)
    eff_y: float | complex = y_var if y_var is not None else (3.0 if is_kl else 2.0)

    if candidates is None:
        if is_quantum:
            candidates = [
                {"label": "Transversal-Bell-Shadow (0 SWAP anc)", "method": "transversal_bell_shadow", "error_budget": 1e-4},
                {"label": "Parallel-SWAP-ShorLaflamme", "method": "parallel_swap_shor_laflamme", "error_budget": 1e-4},
            ]
        elif is_kl:
            candidates = [
                {"label": "ControlFree-Vacuum-Clifford", "method": "qwgt_control_free_clifford", "error_budget": 1e-4},
                {"label": "Knill-Laflamme-PauliNet", "method": "knill_laflamme_pauli_network", "error_budget": 1e-4},
                {"label": "Controlled-Clifford-QWGT", "method": "qwgt_clifford_interferometer", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "MacWilliams-Dual-Fourier", "method": "macwilliams_dual_interferometer", "error_budget": 1e-4},
                {"label": "ControlFree-Primal-Clifford", "method": "qwgt_control_free_clifford", "error_budget": 1e-4},
                {"label": "WeightSpectrum-QPE", "method": "fourier_weight_spectrum_qpe", "error_budget": 1e-4},
                {"label": "Controlled-Clifford-WE", "method": "qwgt_clifford_interferometer", "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        res = tqg.estimate_weight_enumerator(
            code,
            enumerator_type=enumerator_type,
            x_var=eff_x,
            y_var=eff_y,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            qae_ancillas=cand.get("qae_ancillas"),
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_enumerator_real", 0.0))
        ex_im = float(res.diagnostics.get("exact_enumerator_imag", 0.0))
        est_re = float(res.diagnostics.get("estimated_enumerator_real", ex_re))
        est_im = float(res.diagnostics.get("estimated_enumerator_imag", ex_im))
        err_val = math.hypot(est_re - ex_re, est_im - ex_im)
        rel_err = err_val / max(1.0, math.hypot(ex_re, ex_im))

        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points









def run_matrix_powers_benchmark(
    matrix: Any = "janzing_wocjan_ternary_4",
    *,
    power: int = 3,
    problem_type: str | None = None,
    row_index: int | str = 0,
    col_index: int | str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Matrix Powers* synthesis candidates across Janzing–Wocjan QPE [60],
    Chebyshev-GQSP/QSVT [433], control-free `PREP` Pauli LCU [244, 263], sequential
    block-encoding powers, and DQC1 Schatten traces [CM18], computing the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
        resolve_matrix_powers_specification,
    )

    resolved = resolve_matrix_powers_specification(matrix, problem_type=problem_type)
    pt = str(problem_type or resolved.get("problem_type", "diagonal_element")).lower()
    is_herm = bool(resolved.get("is_hermitian", True))

    if candidates is None:
        if pt == "normalized_trace":
            candidates = [
                {"label": "DQC1-CFree-PauliTrace", "method": "dqc1_schatten_trace", "error_budget": 1e-4},
                {"label": "Chebyshev-GQSP-Trace", "method": "chebyshev_qsvt_walk", "error_budget": 1e-4},
                {"label": "Janzing-Wocjan-QPE-Trace", "method": "janzing_wocjan_qpe", "qpe_ancillas": 5, "error_budget": 1e-3},
            ]
        elif not is_herm:
            candidates = [
                {"label": "CFree-PREP-PauliLCU", "method": "cfree_prep_pauli_lcu", "error_budget": 1e-4},
                {"label": "BlockEnc-Power-Seq", "method": "block_encoding_power_interferometer", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "CFree-PREP-PauliLCU", "method": "cfree_prep_pauli_lcu", "error_budget": 1e-4},
                {"label": "Chebyshev-GQSP-Walk", "method": "chebyshev_qsvt_walk", "error_budget": 1e-4},
                {"label": "Fourier-Cauchy-LCU", "method": "fourier_cauchy_lcu", "error_budget": 1e-4},
                {"label": "BlockEnc-Power-Seq", "method": "block_encoding_power_interferometer", "error_budget": 1e-4},
                {"label": "Janzing-Wocjan-QPE-5bit", "method": "janzing_wocjan_qpe", "qpe_ancillas": 5, "error_budget": 1e-3},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        res = tqg.estimate_matrix_power(
            matrix,
            power=power,
            problem_type=pt,
            row_index=row_index,
            col_index=col_index,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            chebyshev_degree=cand.get("chebyshev_degree"),
            qpe_ancillas=cand.get("qpe_ancillas"),
            qae_ancillas=cand.get("qae_ancillas"),
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_target_real", 0.0))
        ex_im = float(res.diagnostics.get("exact_target_imag", 0.0))
        est_re = float(res.diagnostics.get("estimated_power_real", ex_re))
        est_im = float(res.diagnostics.get("estimated_power_imag", ex_im))
        err_val = math.hypot(est_re - ex_re, est_im - ex_im)
        rel_err = err_val / max(1.0, math.hypot(ex_re, ex_im))

        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points









def run_string_rewriting_benchmark(
    system: Any = "janzing_wocjan_bqp_4",
    *,
    steps: int | None = None,
    problem_type: str | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    compare_string: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *String Rewriting* synthesis candidates across Janzing–Wocjan QPE [59],
    Chebyshev-GQSP/QSVT [433], control-free `PREP` Pauli LCU [244], translationally invariant
    brickwork Cauchy LCU, sequential rule block-encoding, ballistic Feynman-clock Semi-Thue
    dilation, and CFG/PDA walks, computing the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
        resolve_string_rewriting_specification,
    )

    resolved = resolve_string_rewriting_specification(
        system,
        problem_type=problem_type,
        source_string=source_string,
        target_string=target_string,
        compare_string=compare_string,
    )
    eff_steps = int(steps if steps is not None else resolved["default_steps"])
    pt = str(problem_type or resolved.get("problem_type", "path_difference")).lower()
    fam = resolved["grammar_family"]
    is_sym = bool(resolved.get("symmetric", True))

    if candidates is None:
        if fam == "context_free_grammar" or pt == "cfg_derivation_diff":
            candidates = [
                {"label": "CFG-PDA-Derivation-Walk", "method": "cfg_pda_configuration_walk", "error_budget": 1e-4},
            ]
        elif pt == "closed_loop_trace":
            candidates = [
                {"label": "DQC1-CharPurified-PauliLCU", "method": "dqc1_closed_derivation_trace", "error_budget": 1e-4},
                {"label": "Chebyshev-GQSP-Trace", "method": "chebyshev_qsvt_rewriting", "error_budget": 1e-4},
                {"label": "Janzing-Wocjan-QPE-Trace", "method": "janzing_wocjan_qpe", "qpe_ancillas": 5, "error_budget": 1e-3},
            ]
        elif not is_sym or pt in ("directed_derivation", "directed_path_difference"):
            candidates = [
                {"label": "CFree-Pauli-SemiThue-LCU", "method": "cfree_pauli_rewriting_lcu", "error_budget": 1e-4},
                {"label": "Sequential-Rule-BlockEnc", "method": "sequential_rule_block_encoding", "error_budget": 1e-4},
                {"label": "FeynmanClock-SemiThue-GQSP", "method": "jordan_wielandt_semi_thue", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "CFree-Pauli-Rewriting-LCU", "method": "cfree_pauli_rewriting_lcu", "error_budget": 1e-4},
                {"label": "Chebyshev-GQSP-Rewriting", "method": "chebyshev_qsvt_rewriting", "error_budget": 1e-4},
                {"label": "Brickwork-Cauchy-LCU", "method": "local_rule_brickwork_trotter", "error_budget": 1e-4},
                {"label": "Sequential-Rule-BlockEnc", "method": "sequential_rule_block_encoding", "error_budget": 1e-4},
                {"label": "Janzing-Wocjan-QPE-5bit", "method": "janzing_wocjan_qpe", "qpe_ancillas": 5, "error_budget": 1e-3},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        res = tqg.estimate_string_rewriting(
            system,
            steps=eff_steps,
            problem_type=pt,
            source_string=source_string,
            target_string=target_string,
            compare_string=compare_string,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            chebyshev_degree=cand.get("chebyshev_degree"),
            qpe_ancillas=cand.get("qpe_ancillas"),
            qae_ancillas=cand.get("qae_ancillas"),
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_target_real", 0.0))
        ex_im = float(res.diagnostics.get("exact_target_imag", 0.0))
        est_re = float(res.diagnostics.get("estimated_rewriting_real", ex_re))
        est_im = float(res.diagnostics.get("estimated_rewriting_imag", ex_im))
        err_val = math.hypot(est_re - ex_re, est_im - ex_im)
        rel_err = err_val / max(1.0, math.hypot(ex_re, ex_im))

        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))),
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points









def run_probabilistic_sampling_benchmark(
    instance: Any = "shepherd_bremner_qr_5",
    *,
    distribution_type: str | None = None,
    theta: float | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Probabilistic Sampling* synthesis candidates across IQP / X-programs [474],
    Aaronson–Arkhipov BosonSampling & permanent interferometry [473], Aaronson–Ambainis
    Forrelation, Random Circuit Sampling, and Childs et al. Log-Concave Grover–Rudolph /
    Quantum MALA walks [475], computing the 2Q-gate vs. TVD/estimation-error Pareto frontier.
    """
    from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
        resolve_probabilistic_sampling_specification,
    )

    resolved = resolve_probabilistic_sampling_specification(
        instance,
        distribution_type=distribution_type,
        theta=theta,
    )
    dt = resolved["distribution_type"]

    if candidates is None:
        if dt == "boson_sampling":
            candidates = [
                {"label": "Symmetric-Subspace-BosonSampling", "method": "boson_sampling_fock", "error_budget": 1e-4},
                {"label": "Permanent-Hadamard-Interferometer", "method": "permanent_interferometer", "error_budget": 1e-4},
            ]
        elif dt == "log_concave":
            candidates = [
                {"label": "Conditional-Grover-Rudolph-qsample", "method": "log_concave_grover_rudolph", "error_budget": 1e-4},
                {"label": "Quantum-MALA-Simulated-Annealing", "method": "quantum_mala_walk", "error_budget": 1e-4},
                {"label": "LogConcave-NormalizingConstant-QAE", "method": "log_concave_partition_qae", "error_budget": 1e-4},
            ]
        elif dt == "forrelation":
            candidates = [
                {"label": "ZeroAncilla-3Hadamard-Forrelation", "method": "forrelation_fourier_sampling", "error_budget": 1e-4},
                {"label": "Signed-1Probe-Driving-Interferometer", "method": "forrelation_driving_interferometer", "error_budget": 1e-4},
            ]
        elif dt in ("iqp_x_program", "iqp_ising"):
            primary_m = "iqp_x_program" if dt == "iqp_x_program" else "iqp_degree2_ising"
            candidates = [
                {"label": f"Native-Commuting-{primary_m}", "method": primary_m, "error_budget": 1e-4},
                {"label": "PostIQP-Amplitude-Interferometer", "method": "iqp_amplitude_interferometer", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Boixo-Brickwork-RCS", "method": "random_circuit_sampling", "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        res = tqg.estimate_probabilistic_sampling(
            instance,
            distribution_type=distribution_type,
            theta=theta,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            annealing_stages=cand.get("annealing_stages"),
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        err_val = float(res.diagnostics.get("primary_estimation_error", res.diagnostics.get("total_variation_distance", 0.0)))
        fid_val = float(
            res.fidelity_vs_exact
            if res.fidelity_vs_exact is not None
            else res.diagnostics.get("classical_bhattacharyya_fidelity", max(0.0, 1.0 - min(1.0, err_val)))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points









def run_zeta_functions_benchmark(
    curve: Any = "elliptic_f5_weierstrass",
    *,
    zeta_type: str | None = None,
    extension_r: int = 1,
    s_param: float | complex | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Zeta Functions* synthesis candidates across Kedlaya Jacobian HSP [Zoo #64],
    zero-Toffoli Walsh–Pauli Frobenius cohomology interferometry, DQC1 trace & QPE [Zoo #87],
    Fermat Gauss/Jacobi sums [Zoo #87, #109], Borwein Riemann/Dirichlet Primon LCU, and
    Ihara–Bass Ramanujan graph walks, computing the 2Q-gate vs. estimation-error Pareto frontier.
    """
    from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
        resolve_zeta_function_specification,
    )

    resolved = resolve_zeta_function_specification(
        curve,
        zeta_type=zeta_type,
        extension_r=extension_r,
        s_param=s_param,
    )
    zt = resolved["zeta_type"]

    if candidates is None:
        if zt == "riemann_dirichlet":
            candidates = [
                {"label": "Borwein-Primon-LCU (4q)", "method": "riemann_dirichlet_eta_lcu", "truncation_qubits": 4, "use_borwein_acceleration": True},
                {"label": "Borwein-Primon-LCU (5q)", "method": "riemann_dirichlet_eta_lcu", "truncation_qubits": 5, "use_borwein_acceleration": True},
                {"label": "Unaccelerated-Dirichlet (4q)", "method": "riemann_dirichlet_eta_lcu", "truncation_qubits": 4, "use_borwein_acceleration": False},
            ]
        elif zt == "ihara_graph":
            candidates = [
                {"label": "Hashimoto-EdgeWalk-Interferometer", "method": "ihara_graph_zeta_walk", "error_budget": 1e-4},
            ]
        elif zt == "fermat_hypersurface" and (int(resolved["field_q"]) - 1) % int(resolved["degree_d"]) == 0:
            candidates = [
                {"label": "WalshPauli-Frobenius (0-Toffoli)", "method": "frobenius_unitary_interferometer", "error_budget": 1e-4},
                {"label": "vanDam-Fermat-GaussJacobi", "method": "fermat_gauss_jacobi_sum", "error_budget": 1e-4},
                {"label": "DQC1-Purified-Frobenius-Trace", "method": "dqc1_frobenius_trace", "error_budget": 1e-4},
                {"label": "Kedlaya-Jacobian-HSP", "method": "kedlaya_jacobian_hsp", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "WalshPauli-Frobenius (0-Toffoli)", "method": "frobenius_unitary_interferometer", "error_budget": 1e-4},
                {"label": "DQC1-Purified-Frobenius-Trace", "method": "dqc1_frobenius_trace", "error_budget": 1e-4},
                {"label": "Frobenius-Eigenphase-QPE", "method": "frobenius_eigenphase_qpe", "error_budget": 1e-4},
                {"label": "Kedlaya-Jacobian-HSP", "method": "kedlaya_jacobian_hsp", "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_kw: dict[str, Any] = {}
        if "use_borwein_acceleration" in cand:
            extra_kw["use_borwein_acceleration"] = bool(cand["use_borwein_acceleration"])
        res = tqg.estimate_zeta_function(
            curve,
            zeta_type=zeta_type,
            extension_r=extension_r,
            s_param=s_param,
            truncation_qubits=cand.get("truncation_qubits"),
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_kw,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        err_val = float(res.diagnostics.get("primary_estimation_error", 0.0))
        fid_val = float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, err_val)))
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_group_representations_benchmark(
    instance: Any = "s3_standard_2_1",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Matrix Elements and Multiplicity Coefficients of Group Representations*
    synthesis candidates across Young–Yamanouchi vs. Beals $S_n$ QFT [Zoo #106, #196],
    Gelfand–Tsetlin vs. Bacon–Chuang–Harrow Schur transform [Zoo #106, #197], or
    Jucys–Murphy GPE vs. Subgroup Restriction GPE vs. Grover-QAE [Zoo #460, #516] and
    compute the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import (
        resolve_group_representation_specification,
    )

    resolved = resolve_group_representation_specification(instance, problem_type=problem_type)
    pt = resolved["problem_type"]

    if candidates is None:
        if pt == "symmetric_irrep_element":
            candidates = [
                {"label": "Jordan-YoungYamanouchi-Direct", "method": "young_yamanouchi_direct", "error_budget": 1e-4},
            ]
            if int(resolved["degree_n"]) <= 4:
                candidates.append(
                    {"label": "Beals-Symmetric-QFT-Regular", "method": "beals_symmetric_qft", "error_budget": 1e-4}
                )
        elif pt == "unitary_lie_irrep_element":
            candidates = [
                {"label": "Jordan-GelfandTsetlin-Direct", "method": "gelfand_tsetlin_lie_direct", "error_budget": 1e-4},
                {"label": "BaconChuangHarrow-SchurWeyl", "method": "schur_weyl_transform", "error_budget": 1e-4},
            ]
        elif pt == "alternating_irrep_element":
            candidates = [
                {"label": "Jordan-Alternating-CliffordSplit", "method": "alternating_clifford_split", "error_budget": 1e-4},
            ]
        elif pt == "orthogonal_spinor_element":
            candidates = [
                {"label": "Jordan-MajoranaGivens (0-Toffoli)", "method": "spinor_majorana_pauli_network", "error_budget": 1e-4},
            ]
        elif pt == "exterior_fermionic_element":
            candidates = [
                {"label": "Clements-Fermionic-Matchgates", "method": "fermionic_givens_exterior", "error_budget": 1e-4},
            ]
        elif pt == "kronecker_coefficient":
            candidates = [
                {"label": "BCGHZ-JucysMurphy-Isotypic-GPE", "method": "kronecker_jucys_murphy_gpe", "error_budget": 1e-4},
                {"label": "LaroccaHavlicek-Subgroup-GPE", "method": "subgroup_multiplicity_gpe", "error_budget": 1e-4},
                {"label": "Tapered-Grover-QAE (m=4)", "method": "multiplicity_qae", "qae_ancillas": 4, "error_budget": 1e-3},
            ]
        else:
            candidates = [
                {"label": "LaroccaHavlicek-Subgroup-GPE", "method": "subgroup_multiplicity_gpe", "error_budget": 1e-4},
                {"label": "Tapered-Grover-QAE (m=4)", "method": "multiplicity_qae", "qae_ancillas": 4, "error_budget": 1e-3},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        if "qae_ancillas" in cand:
            extra_hp["qae_ancillas"] = int(cand["qae_ancillas"])
        res = tqg.estimate_group_representation(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        ex_im = float(res.diagnostics.get("exact_value_imag", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        est_im = float(res.diagnostics.get("estimated_value_imag", ex_im))
        err_val = math.hypot(est_re - ex_re, est_im - ex_im)
        rel_err = err_val / max(1.0, math.hypot(ex_re, ex_im))
        fid_val = float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err)))
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_lattice_filtering_benchmark(
    instance: Any = "clz_slwe_uniform_q5_b1",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Lattice Problems by Filtering* synthesis candidates across CLZ22 $\\mathsf{S|LWE\\rangle}$
    Gram–Schmidt / Fourier-diagonal / QAE filters [Zoo #498], $\\mathrm{SIS}^\\infty$ primal-dual QFT vs.
    coherent secret uncomputation, and Regev / Aharonov–Ta-Shma BDD coset-overlap interferometers
    [Zoo #78, #5], identifying the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import (
        resolve_lattice_filtering_specification,
    )

    resolved = resolve_lattice_filtering_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt in ("sis_infty_duality", "clwe_uncomputation"):
            candidates = [
                {"label": "CLZ22-PrimalDual-QFT-SIS", "method": "primal_dual_qft_sis", "error_budget": 1e-4},
                {"label": "CLZ22-CoherentSecretUncompute", "method": "coherent_secret_uncompute", "error_budget": 1e-4},
            ]
        elif pt == "edcp_coset_filtering":
            candidates = [
                {"label": "CLZ22-EDCP-DualQFT-GSOFilter", "method": "edcp_qft_filter", "error_budget": 1e-4},
            ]
        elif pt == "bdd_coset_overlap":
            candidates = [
                {"label": "Regev-DualPhase-Interferometer", "method": "regev_dual_phase_interferometer", "error_budget": 1e-4},
                {"label": "AharonovTaShma-PrimalCosetShift", "method": "aharonov_tashma_coset_swap", "error_budget": 1e-4},
            ]
            if resolved.get("is_dyadic_modulus"):
                candidates.insert(
                    0,
                    {"label": "Dyadic-ZeroToffoli-DualPhase", "method": "dyadic_qubit_clifford_filter", "error_budget": 1e-4},
                )
        else:
            candidates = [
                {"label": "CLZ22-GramSchmidt-NGSO-Filter", "method": "gram_schmidt_slwe_filter", "error_budget": 1e-4},
                {"label": "CLZ22-FourierDiagonal-Filter", "method": "fourier_diagonal_filter", "error_budget": 1e-4},
                {"label": "CLZ22-Householder-1Shot", "method": "householder_single_shot_filter", "error_budget": 1e-4},
                {"label": "Filtered-Outcome-QAE (m=4)", "method": "filtered_outcome_qae", "qae_ancillas": 4, "error_budget": 1e-3},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        if "qae_ancillas" in cand:
            extra_hp["qae_ancillas"] = int(cand["qae_ancillas"])
        res = tqg.estimate_lattice_filtering(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        ex_im = float(res.diagnostics.get("exact_value_imag", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        est_im = float(res.diagnostics.get("estimated_value_imag", ex_im))
        err_val = math.hypot(est_re - ex_re, est_im - ex_im)
        rel_err = err_val / max(1.0, math.hypot(ex_re, ex_im))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_electrical_resistance_benchmark(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Electrical Resistance* synthesis candidates across Wang's `[210]` quantum walk
    kernel estimator, Ito & Jeffery's `[280]` adjacency span program, HHL `[104]` & Chebyshev-QSVT
    `[263, 433]` sparse Laplacian solvers, Thomson flow tomography, Walsh–Hadamard hypercube
    diagonalizers, Kron Schur-complement reducers, and Grover-QAE `[18]`, identifying the
    2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.oracular.electrical_resistance.spec import (
        resolve_electrical_resistance_specification,
    )

    resolved = resolve_electrical_resistance_specification(network, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["network_family"])

    if candidates is None:
        if pt == "foster_leverage_trace":
            candidates = [
                {"label": "DQC1-Foster-CutTrace", "method": "dqc1_foster_kirchhoff_trace", "error_budget": 1e-4},
            ]
        elif pt == "st_connectivity_witness" or fam == "disconnected":
            candidates = [
                {"label": "ItoJeffery-SpanProgram (4b)", "method": "ito_jeffery_span_program", "span_qpe_bits": 4, "error_budget": 1e-3},
                {"label": "ItoJeffery-SpanProgram (5b)", "method": "ito_jeffery_span_program", "span_qpe_bits": 5, "error_budget": 1e-4},
            ]
        elif pt in ("node_voltage", "edge_current"):
            candidates = [
                {"label": "QSVT-LaplacianResolvent (d=4)", "method": "qsvt_laplacian_resolvent", "qsvt_degree": 4, "error_budget": 1e-2},
                {"label": "QSVT-LaplacianResolvent (auto)", "method": "qsvt_laplacian_resolvent", "error_budget": 1e-5},
            ]
        else:
            candidates = [
                {"label": "Kron-StarMesh-2Q-Reducer", "method": "series_parallel_star_mesh_reducer", "error_budget": 1e-6},
                {"label": "QSVT-LaplacianResolvent", "method": "qsvt_laplacian_resolvent", "error_budget": 1e-5},
                {"label": "Thomson-FlowState-Tomography", "method": "electrical_flow_state_tomography", "error_budget": 1e-5},
                {"label": "Wang-QuantumWalk-QPE (4b)", "method": "wang_quantum_walk_kernel", "walk_qpe_bits": 4, "error_budget": 1e-3},
                {"label": "ItoJeffery-SpanProgram (4b)", "method": "ito_jeffery_span_program", "span_qpe_bits": 4, "error_budget": 1e-3},
                {"label": "EffectiveResistance-QAE (m=4)", "method": "effective_resistance_qae", "qae_ancillas": 4, "error_budget": 1e-3},
            ]
            if fam == "cayley_z2":
                candidates.insert(
                    0,
                    {"label": "WalshHadamard-Cayley-Fourier", "method": "cayley_hypercube_fourier_circuit", "error_budget": 1e-6},
                )

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("walk_qpe_bits", "span_qpe_bits", "hhl_clock_qubits", "qsvt_degree", "qae_ancillas"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_electrical_resistance(
            network,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_discrete_log_benchmark(
    instance: Any = "shor_mod7_primitive",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Discrete-log* synthesis candidates across Shor's `[82]` bivariate QFT,
    Kitaev's `[82]` character QPE, Ekerå's `[385]` short-exponent asymmetric QFT,
    Proos–Zalka / Roetteler et al. `[109, 432]` ECDLP, Childs–Ivanyos / Banin–Tsaban
    `[203, 204]` semigroup DLP, Boneh–Lipton `[14]` exact-radix HSP, Pohlig–Hellman
    zero-Toffoli dyadic lifting, and Griffiths–Niu semiclassical interferometry,
    identifying the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
        resolve_discrete_log_specification,
    )

    resolved = resolve_discrete_log_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["group_family"])

    if candidates is None:
        if pt == "character_phase_witness":
            candidates = [
                {"label": "GriffithsNiu-2Q-Interferometer", "method": "griffiths_niu_semiclassical_interferometer", "error_budget": 1e-6},
            ]
        elif fam == "finite_semigroup" or pt == "semigroup_dlp":
            candidates = [
                {"label": "PohligHellman-Dyadic-ZeroToffoli", "method": "pohlig_hellman_dyadic_lifting", "error_budget": 1e-6},
                {"label": "BaninTsaban-Idempotent-QPE", "method": "banin_tsaban_semigroup_reduction", "error_budget": 1e-4},
                {"label": "ChildsIvanyos-Semigroup-HSP", "method": "semigroup_childs_ivanyos_hsp", "error_budget": 1e-4},
            ]
        elif fam == "elliptic_curve" or pt == "elliptic_curve_dlp":
            candidates = [
                {"label": "PohligHellman-Dyadic-ZeroToffoli", "method": "pohlig_hellman_dyadic_lifting", "error_budget": 1e-6},
                {"label": "Kitaev-EC-CharacterQPE", "method": "kitaev_phase_kickback_qpe", "error_budget": 1e-4},
                {"label": "ProosZalka-RNSL17-ECDLP", "method": "elliptic_curve_proos_zalka", "error_budget": 1e-4},
                {"label": "BonehLipton-RadixR-ECDLP", "method": "boneh_lipton_hidden_linear_hsp", "error_budget": 1e-5},
            ]
        elif pt == "short_dlp":
            candidates = [
                {"label": "PohligHellman-Dyadic-ZeroToffoli", "method": "pohlig_hellman_dyadic_lifting", "error_budget": 1e-6},
                {"label": "Ekera-ShortDLP (s=2)", "method": "ekera_short_dlp_asymmetric", "ekera_runs_tradeoff_s": 2, "error_budget": 1e-4},
                {"label": "Ekera-ShortDLP (s=1)", "method": "ekera_short_dlp_asymmetric", "ekera_runs_tradeoff_s": 1, "error_budget": 1e-4},
                {"label": "Kitaev-CharacterQPE", "method": "kitaev_phase_kickback_qpe", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "PohligHellman-Dyadic-ZeroToffoli", "method": "pohlig_hellman_dyadic_lifting", "error_budget": 1e-6},
                {"label": "Kitaev-CharacterQPE (uncomp)", "method": "kitaev_phase_kickback_qpe", "error_budget": 1e-4},
                {"label": "Shor-BivariateQFT", "method": "shor_bivariate_qft", "error_budget": 1e-4},
                {"label": "BonehLipton-ExactRadix-HSP", "method": "boneh_lipton_hidden_linear_hsp", "error_budget": 1e-5},
                {"label": "Character-QAE (m=4)", "method": "character_amplitude_estimation_qae", "qae_ancillas": 4, "error_budget": 1e-3},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("exponent_qubits", "ekera_runs_tradeoff_s", "qae_ancillas"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_discrete_log(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_factoring_benchmark(
    instance: Any = "shor_15_canonical",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Factoring* synthesis candidates across Shor's `[82, 125]` order-finding QFT,
    Kitaev's `[82]` clean-ancilla character QPE, Ekerå–Håstad / Gidney–Ekerå `[384, 431]`
    short-DLP lattice factoring, Grosshans et al. `[271]` single-query safe-semiprime QPE,
    Regev's (`arXiv:2308.06572`) multidimensional Gaussian LLL lattice factoring, Bernstein
    et al. `[366]` Grover-ECM, Bernstein–Biasse–Mosca `[386]` smooth sieve, and zero-Toffoli
    CNOT involution / dyadic order synthesis, identifying the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
        resolve_factoring_specification,
    )

    resolved = resolve_factoring_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "dqc1_gcd_trace_witness":
            candidates = [
                {"label": "GriffithsNiu-2Q-ResidueWitness", "method": "griffiths_niu_semiclassical_residue_witness", "error_budget": 1e-6},
                {"label": "ParkerPlenio-DQC1-GCDTrace", "method": "parker_plenio_dqc1_order_trace", "error_budget": 1e-5},
            ]
        elif pt == "rsa_semiprime":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Order", "method": "compiled_modular_involution_qpe", "error_budget": 1e-6},
                {"label": "EkeraHastad-ShortDLP (s=2)", "method": "ekera_hastad_short_dlp_factoring", "ekera_runs_tradeoff_s": 2, "error_budget": 1e-4},
                {"label": "EkeraHastad-ShortDLP (s=1)", "method": "ekera_hastad_short_dlp_factoring", "ekera_runs_tradeoff_s": 1, "error_budget": 1e-4},
                {"label": "Shor-OrderFinding-QFT", "method": "shor_order_finding_qft", "error_budget": 1e-4},
            ]
        elif pt == "safe_semiprime":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Order", "method": "compiled_modular_involution_qpe", "error_budget": 1e-6},
                {"label": "Grosshans-SafeSemiprime-1Query", "method": "grosshans_safe_semiprime_single_query", "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-OrderQPE", "method": "kitaev_eigenstate_order_qpe", "error_budget": 1e-4},
            ]
        elif pt == "small_factor_ecm":
            candidates = [
                {"label": "Grover-ECM-CurveSearch", "method": "grover_elliptic_curve_ecm", "ecm_curve_qubits": 3, "error_budget": 1e-4},
                {"label": "Grover-ECM-WideSearch", "method": "grover_elliptic_curve_ecm", "ecm_curve_qubits": 4, "error_budget": 1e-4},
            ]
        elif pt == "multidimensional_lattice":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Order", "method": "compiled_modular_involution_qpe", "error_budget": 1e-6},
                {"label": "Regev-2D-Gaussian-LLL", "method": "regev_multidimensional_gaussian_lattice", "regev_grid_qubits": 3, "error_budget": 1e-4},
                {"label": "Shor-OrderFinding-QFT", "method": "shor_order_finding_qft", "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Compiled-ZeroToffoli-Order", "method": "compiled_modular_involution_qpe", "error_budget": 1e-6},
                {"label": "Kitaev-CleanAncilla-OrderQPE", "method": "kitaev_eigenstate_order_qpe", "error_budget": 1e-4},
                {"label": "Shor-OrderFinding-QFT", "method": "shor_order_finding_qft", "error_budget": 1e-4},
                {"label": "EkeraHastad-ShortDLP-RSA", "method": "ekera_hastad_short_dlp_factoring", "error_budget": 1e-4},
                {"label": "Regev-Multidim-Gaussian-LLL", "method": "regev_multidimensional_gaussian_lattice", "regev_grid_qubits": 3, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("exponent_qubits", "ekera_runs_tradeoff_s", "regev_grid_qubits", "ecm_curve_qubits", "sieve_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_factoring(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points







def run_pells_equation_benchmark(
    instance: Any = "pell_d2_silver_ratio",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Pell's Equation* synthesis candidates across Hallgren's `[49]` irrational-period
    Abelian HSP QFT, Schmidt's `[131]` low-qubit many-to-one regulator HSP, Kitaev's clean-ancilla
    infrastructure QPE, bivariate Principal Ideal HSP `[49, 329]`, factoring-to-Pell ambiguous
    midpoint QFT, negative-Pell norm-sign QPE `[50, 116]`, Discrete-Gaussian log-unit lattice QFT,
    zero-Toffoli Richaud–Degert dyadic circuits, and $\\mathsf{DQC1}$ hyperbolic traces,
    identifying the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
        resolve_pells_equation_specification,
    )

    resolved = resolve_pells_equation_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "regulator_phase_witness":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_infrastructure_interferometer", "error_budget": 1e-6},
                {"label": "DQC1-Hyperbolic-PellTrace", "method": "dqc1_pell_trace_witness", "error_budget": 1e-5},
            ]
        elif pt == "principal_ideal_distance":
            candidates = [
                {"label": "Schmidt-Compressed-HSP", "method": "schmidt_compressed_regulator_hsp", "qft_qubits": 6, "error_budget": 1e-4},
                {"label": "Hallgren-Bivariate-PIP (q1=5,q2=2)", "method": "principal_ideal_bivariate_hsp", "qft_qubits": 6, "pip_second_qubits": 2, "error_budget": 1e-4},
                {"label": "Hallgren-Bivariate-PIP (q1=6,q2=3)", "method": "principal_ideal_bivariate_hsp", "qft_qubits": 7, "pip_second_qubits": 3, "error_budget": 1e-4},
            ]
        elif pt == "negative_pell":
            candidates = [
                {"label": "Compiled-ZeroToffoli-RD", "method": "compiled_rd_type_regulator_circuit", "qft_qubits": 5, "error_budget": 1e-5},
                {"label": "NegativePell-Parity-QPE", "method": "negative_pell_parity_qpe", "qft_qubits": 6, "error_budget": 1e-4},
                {"label": "Hallgren-Irrational-HSP", "method": "hallgren_irrational_hsp_qft", "qft_qubits": 6, "error_budget": 1e-4},
            ]
        elif pt == "factoring_via_pell":
            candidates = [
                {"label": "Compiled-ZeroToffoli-RD", "method": "compiled_rd_type_regulator_circuit", "qft_qubits": 5, "error_budget": 1e-5},
                {"label": "Pell-AmbiguousMidpoint-Factor", "method": "pell_factoring_ambiguous_midpoint", "qft_qubits": 6, "error_budget": 1e-4},
                {"label": "Schmidt-Compressed-Regulator", "method": "schmidt_compressed_regulator_hsp", "qft_qubits": 6, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_rd_type_regulator_circuit", "qft_qubits": 5, "error_budget": 1e-5},
                {"label": "DQC1-Hyperbolic-PellTrace", "method": "dqc1_pell_trace_witness", "dqc1_mixed_qubits": 2, "error_budget": 1e-4},
                {"label": "Schmidt-LowQubit-HSP [131]", "method": "schmidt_compressed_regulator_hsp", "qft_qubits": 6, "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-InfraQPE", "method": "kitaev_infrastructure_eigenstate_qpe", "qpe_bits": 6, "error_budget": 1e-4},
                {"label": "Hallgren-Irrational-HSP [49]", "method": "hallgren_irrational_hsp_qft", "qft_qubits": 6, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("qft_qubits", "pip_second_qubits", "qpe_bits", "dqc1_mixed_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_pells_equation(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points








def run_principal_ideal_benchmark(
    instance: Any = "pip_d13_principal_gen",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Principal Ideal* (`principal_ideal`) synthesis candidates across Hallgren's
    `[49]` bivariate irrational-period Abelian HSP, Schmidt's `[131]` low-qubit reduced-form
    PIP, Kitaev's clean-ancilla shift-eigenstate QPE, Biasse & Song's `[329]` arbitrary-degree
    $S$-unit lattice HSP, Cramer–Ducas–Peikert–Regev cyclotomic short-generator PIP,
    $\\mathrm{Factoring} \\le_P \\mathrm{Pell} \\le_P \\mathrm{PIP}$ reductions, imaginary-quadratic
    class HSP, zero-Toffoli dyadic circuits, and $\\mathsf{DQC1}$ traces, identifying the
    2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
        resolve_principal_ideal_specification,
    )

    resolved = resolve_principal_ideal_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "generator_phase_witness":
            candidates = [
                {"label": "Semiclassical-2Q-PIP-Interferometer", "method": "semiclassical_pip_phase_interferometer", "error_budget": 1e-6},
                {"label": "DQC1-IdealNorm-Trace", "method": "dqc1_ideal_norm_trace_witness", "error_budget": 1e-5},
            ]
        elif pt == "arbitrary_degree_pip":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_generator_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "Kitaev-CleanAncilla-ShiftQPE", "method": "kitaev_shift_eigenstate_pip_qpe", "qpe_bits": 5, "error_budget": 1e-4},
                {"label": "Biasse-Song-SUnit-HSP [329]", "method": "biasse_song_s_unit_pip", "error_budget": 1e-4},
            ]
        elif pt == "cyclotomic_short_pip":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_generator_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "CDPR16-Cyclotomic-ShortPIP", "method": "cyclotomic_short_generator_pip", "error_budget": 1e-4},
            ]
        elif pt == "imaginary_quadratic_pip":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_generator_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "ImagQuadratic-ClassGroup-HSP", "method": "imaginary_quadratic_class_hsp", "error_budget": 1e-4},
            ]
        elif pt == "factoring_via_pip":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_generator_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "Factoring-via-Pell-PIP [49]", "method": "pell_and_factoring_via_pip", "q1_qft_qubits": 5, "q2_pip_qubits": 2, "error_budget": 1e-4},
                {"label": "Schmidt-ReducedForm-PIP [131]", "method": "schmidt_reduced_form_pip", "q1_qft_qubits": 5, "q2_pip_qubits": 2, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_generator_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "DQC1-IdealNorm-Trace", "method": "dqc1_ideal_norm_trace_witness", "dqc1_mixed_qubits": 2, "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-ShiftQPE", "method": "kitaev_shift_eigenstate_pip_qpe", "qpe_bits": 5, "error_budget": 1e-4},
                {"label": "Schmidt-LowQubit-PIP [131]", "method": "schmidt_reduced_form_pip", "q1_qft_qubits": 5, "q2_pip_qubits": 2, "error_budget": 1e-4},
                {"label": "Hallgren-Bivariate-PIP [49]", "method": "hallgren_bivariate_pip_hsp", "q1_qft_qubits": 5, "q2_pip_qubits": 2, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("q1_qft_qubits", "q2_pip_qubits", "qpe_bits", "dyadic_phase_qubits", "dqc1_mixed_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_principal_ideal(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points






def run_unit_group_benchmark(
    instance: Any = "unit_q_sqrt13_maximal_order",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Unit Group* (`unit_group`) synthesis candidates across Hallgren's `[50]`
    constant-degree irrational period-lattice HSP, Schmidt & Vollmer's `[116]` low-qubit
    Voronoï HSP, Eisenträger–Hallgren–Kitaev–Song's `[213]` arbitrary-degree Strided-Gaussian
    HSP, Biasse & Song's `[329]` $S$-unit valuation-kernel HSP, cyclotomic circular-unit QFTs,
    Kitaev clean-ancilla character QPE, torsion $\\mu(K)$ QPE, zero-Toffoli dyadic circuits,
    and $\\mathsf{DQC1}$ regulator traces, identifying the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
        resolve_unit_group_specification,
    )

    resolved = resolve_unit_group_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "regulator_phase_witness":
            candidates = [
                {"label": "Semiclassical-2Q-Regulator-Interferometer", "method": "semiclassical_regulator_interferometer", "error_budget": 1e-6},
                {"label": "DQC1-Regulator-Trace", "method": "dqc1_regulator_trace_witness", "error_budget": 1e-5},
            ]
        elif pt == "torsion_roots_of_unity":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_unit_lattice_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "Torsion-RootsOfUnity-QPE", "method": "torsion_roots_of_unity_qpe", "qpe_bits": 5, "error_budget": 1e-4},
            ]
        elif pt == "arbitrary_degree_unit_group":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_unit_lattice_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "Kitaev-CleanAncilla-CharQPE", "method": "kitaev_archimedean_character_qpe", "qpe_bits": 5, "error_budget": 1e-4},
                {"label": "EHKS14-StridedGaussian-HSP [213]", "method": "ehks_continuous_gaussian_hsp", "qft_qubits_per_coord": 3, "error_budget": 1e-4},
            ]
        elif pt == "cyclotomic_unit_group":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_unit_lattice_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "Cyclotomic-CircularUnit-QFT [213,329]", "method": "cyclotomic_circular_unit_qft", "qft_qubits_per_coord": 3, "error_budget": 1e-4},
            ]
        elif pt == "cubic_unit_group":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_unit_lattice_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "Biasse-Song-SUnit-Kernel [329]", "method": "biasse_song_s_unit_kernel_hsp", "qft_qubits_per_coord": 4, "error_budget": 1e-4},
                {"label": "Schmidt-Vollmer-Voronoi [116]", "method": "schmidt_vollmer_voronoi_hsp", "qft_qubits_per_coord": 3, "error_budget": 1e-4},
                {"label": "EHKS14-StridedGaussian [213]", "method": "ehks_continuous_gaussian_hsp", "qft_qubits_per_coord": 3, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_unit_lattice_circuit", "dyadic_phase_qubits": 5, "error_budget": 1e-5},
                {"label": "DQC1-Regulator-Trace", "method": "dqc1_regulator_trace_witness", "dqc1_mixed_qubits": 2, "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-CharQPE", "method": "kitaev_archimedean_character_qpe", "qpe_bits": 5, "error_budget": 1e-4},
                {"label": "Schmidt-Vollmer-Voronoi [116]", "method": "schmidt_vollmer_voronoi_hsp", "qft_qubits_per_coord": 4, "error_budget": 1e-4},
                {"label": "Hallgren-Regulator-Lattice [50]", "method": "hallgren_regulator_lattice_hsp", "qft_qubits_per_coord": 4, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("qft_qubits_per_coord", "qpe_bits", "dyadic_phase_qubits", "dqc1_mixed_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_unit_group(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points






def run_class_group_benchmark(
    instance: Any = "iq_disc_neg23_h3",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Class Group* (`class_group`) synthesis candidates across Hallgren's `[50]`
    constant-degree Abelian HSP, Biasse & Song's `[329]` arbitrary-degree $S$-unit relation-lattice
    HSP, Schmidt & Vollmer's `[116]` low-qubit Voronoï HSP, Gauss binary quadratic form composition
    order-finding QPE, non-cyclic product-group HSP, Kitaev clean-ancilla character QPE, zero-Toffoli
    dyadic circuits, $\\mathsf{DQC1}$ trace witnesses, and semiclassical interferometers.
    """
    from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
        resolve_class_group_specification,
    )

    resolved = resolve_class_group_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "noncyclic_class_group":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_class_group_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "NonCyclic-2Reg-HSP", "method": "noncyclic_abelian_class_group_hsp", "qft_precision_qubits": 3, "error_budget": 1e-4},
                {"label": "Gauss-Form-Order-QPE", "method": "gauss_form_order_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        elif pt in ("arbitrary_degree_class_group", "cyclotomic_class_group"):
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_class_group_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "Kitaev-CleanAncilla-CharQPE", "method": "kitaev_class_character_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
                {"label": "Biasse-Song-SUnit-HSP [329]", "method": "biasse_song_s_unit_class_group_hsp", "qft_precision_qubits": 3, "error_budget": 1e-4},
            ]
        elif pt == "cubic_class_group":
            candidates = [
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_class_group_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "Schmidt-Vollmer-HSP [116]", "method": "schmidt_vollmer_class_group_hsp", "qft_precision_qubits": 3, "error_budget": 1e-4},
                {"label": "Biasse-Song-SUnit-HSP [329]", "method": "biasse_song_s_unit_class_group_hsp", "qft_precision_qubits": 3, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_class_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_class_group_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "DQC1-Class-Trace", "method": "dqc1_class_group_trace_witness", "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-CharQPE", "method": "kitaev_class_character_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
                {"label": "Hallgren-ClassGroup-HSP [50]", "method": "hallgren_class_group_hsp", "qft_precision_qubits": 3, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("qft_precision_qubits", "num_phase_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_class_group(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_h = float(res.diagnostics.get("class_number", 1.0))
        peak_prob = float(res.diagnostics.get("dominant_peak_probability", 1.0))
        err_val = max(0.0, 1.0 - min(1.0, peak_prob))
        fid_val = float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - err_val))
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val / max(1.0, math.log2(max(2.0, ex_h))),
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points






def run_gauss_sums_benchmark(
    instance: Any = "f5_quartic_primitive",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Gauss Sums* (`gauss_sums`) synthesis candidates across van Dam & Seroussi's
    `[90]` finite-field, binary extension $\\mathbb{F}_{2^r}$, and finite-ring unit QPE/interferometers,
    $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$ phase-ratio QPE, Geraci & Lidar's `[47]` $\\mathrm{ICCC}_\\varepsilon$
    Potts/McEliece circuits, Tal's `[620]` cyclotomic Jacobi-sum modular factorial QPE,
    clean-ancilla character QPE, zero-Toffoli dyadic circuits, $\\mathsf{DQC1}$ trace witnesses,
    and differentiable semiclassical interferometers.
    """
    from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
        resolve_gauss_sums_specification,
    )

    resolved = resolve_gauss_sums_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["domain_family"])

    if candidates is None:
        if pt == "modular_factorial_jacobi_sum":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_gauss_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_gauss_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "vanDam-Seroussi-Hadamard [90]", "method": "vandam_seroussi_hadamard_test", "error_budget": 1e-4},
                {"label": "Tal-Jacobi-Factorial-QPE [620]", "method": "tal_jacobi_factorial_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        elif pt == "discrete_log_via_gauss_sum":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_gauss_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_gauss_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "vanDam-Seroussi-Hadamard [90]", "method": "vandam_seroussi_hadamard_test", "error_budget": 1e-4},
                {"label": "DLP-via-Gauss-PhaseShift [90]", "method": "dlp_via_gauss_phase_shift", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        elif fam == "finite_ring":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_gauss_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_gauss_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "DQC1-Gauss-Trace", "method": "dqc1_gauss_trace_witness", "error_budget": 1e-4},
                {"label": "FiniteRing-UnitChar [90]", "method": "finite_ring_unit_character_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        elif fam == "extension_field" and resolved.get("field_p") == 2:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_gauss_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_gauss_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "GF(2^r)-TraceDual-H^r [90]", "method": "binary_extension_trace_fourier", "error_budget": 1e-5},
                {"label": "vanDam-Seroussi-QPE [90]", "method": "vandam_seroussi_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_gauss_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_gauss_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "DQC1-Gauss-Trace", "method": "dqc1_gauss_trace_witness", "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-GaussQPE", "method": "kitaev_clean_ancilla_gauss_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
                {"label": "vanDam-Seroussi-QPE [90]", "method": "vandam_seroussi_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("qft_precision_qubits", "num_phase_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_gauss_sums(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        q_c = float(res.diagnostics.get("cardinality", 5.0))
        est_err = float(res.diagnostics.get("phase_estimation_error", 0.0))
        peak_prob = float(res.diagnostics.get("dominant_peak_probability", 1.0))
        err_val = est_err if est_err > 0.0 else max(0.0, 1.0 - min(1.0, peak_prob))
        fid_val = float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, err_val)))
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val / max(1.0, math.log2(max(2.0, q_c))),
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points





def run_structured_lattices_benchmark(
    instance: Any = "cyc_m8_short_generator",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Algebraically Structured Lattice Problems* (`structured_lattices`) synthesis
    candidates across CDPR16 `[596]` + Biasse–Song `[329]` cyclotomic log-unit HSP, CDW21 `[597]`
    + DPW19 `[599]` Stickelberger class-relation HSP, PHS19 `[598]` & Bernard–Roux-Langlois `[600]`
    Twisted-PHS QPE, rank-$k$ module-filtration QPE, clean-ancilla log-unit QPE, zero-Toffoli
    dyadic circuits, $\\mathsf{DQC1}$ trace witnesses, and differentiable interferometers.
    """
    from tqg.algorithms.algebraic_number_theoretic.structured_lattices.spec import (
        resolve_structured_lattices_specification,
    )

    resolved = resolve_structured_lattices_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    k_mod = int(resolved["module_rank_k"])

    if candidates is None:
        if pt == "module_lattice_svp" or k_mod > 1:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_log_unit_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_log_unit_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "DQC1-Ideal-Theta-Trace", "method": "dqc1_ideal_theta_trace_witness", "error_budget": 1e-4},
                {"label": "Module-Steinitz-Filtration-QPE", "method": "module_to_ideal_filtration_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        elif pt == "number_field_phs_ideal_svp":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_log_unit_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_log_unit_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "PHS-Preprocessed-QPE [598]", "method": "phs_preprocessed_ideal_svp_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
                {"label": "Twisted-PHS-Ostrowski [600]", "method": "twisted_phs_product_formula_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
            ]
        elif pt in ("cyclotomic_ideal_svp", "stickelberger_class_relation"):
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_log_unit_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_log_unit_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "Biasse-Song-SUnit-HSP [329]", "method": "biasse_song_s_unit_lattice_hsp", "hsp_grid_qubits": 2, "error_budget": 1e-4},
                {"label": "CDW-Stickelberger-HSP [597]", "method": "cdw_stickelberger_ideal_svp_hsp", "hsp_grid_qubits": 2, "error_budget": 1e-4},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_log_unit_interferometer", "error_budget": 1e-6},
                {"label": "Compiled-ZeroToffoli-Dyadic", "method": "compiled_dyadic_log_unit_circuit", "qft_precision_qubits": 3, "error_budget": 1e-5},
                {"label": "DQC1-Ideal-Theta-Trace", "method": "dqc1_ideal_theta_trace_witness", "error_budget": 1e-4},
                {"label": "Kitaev-CleanAncilla-LogUnit", "method": "kitaev_clean_ancilla_log_unit_qpe", "num_phase_qubits": 3, "error_budget": 1e-4},
                {"label": "CDPR-ShortGen-HSP [596]", "method": "cdpr_cyclotomic_short_generator_hsp", "hsp_grid_qubits": 2, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("qft_precision_qubits", "num_phase_qubits", "hsp_grid_qubits"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_structured_lattices(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        dim_l = float(res.diagnostics.get("lattice_dimension", 4.0))
        est_err = float(res.diagnostics.get("phase_estimation_error", 0.0))
        peak_prob = float(res.diagnostics.get("dominant_peak_probability", 1.0))
        err_val = est_err if est_err > 0.0 else max(0.0, 1.0 - min(1.0, peak_prob))
        fid_val = float(res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, err_val)))
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=err_val / max(1.0, math.log2(max(2.0, dim_l))),
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points





def run_linear_systems_benchmark(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Evaluate *Linear Systems* synthesis candidates across HHL `[104]`, Ambainis VTAA `[138]`,
    CKS Chebyshev LCU `[263]`, GSLW QSVT Moore–Penrose `[433]`, Costa et al. Optimal Discrete
    Adiabatic `[494]`, Clader SPAI `[249]`, Wossnig Dense QSVE `[402]`, Circulant/Walsh `[297]`,
    and Ta-Shma BQL `[220]`, identifying the 2Q-gate vs. error Pareto frontier.
    """
    from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
        resolve_linear_systems_specification,
    )

    resolved = resolve_linear_systems_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["matrix_family"])

    if candidates is None:
        if pt == "dqc1_resolvent_trace":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_spectral_interferometer", "error_budget": 1e-6},
                {"label": "TaShma-BQL-DQC1-Trace [220]", "method": "dqc1_logspace_resolvent_trace", "error_budget": 1e-5},
            ]
        elif pt == "least_squares_moore_penrose" or not resolved["is_square"] or not resolved["is_full_rank"]:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_spectral_interferometer", "error_budget": 1e-6},
                {"label": "QSVT-MoorePenrose-SVD [433]", "method": "qsvt_moore_penrose_pseudoinverse", "error_budget": 1e-6},
                {"label": "Hadamard-Bilinear-Overlap [263]", "method": "hadamard_bilinear_interferometer", "error_budget": 1e-5},
                {"label": "Wossnig-Dense-Frobenius-QSVE [402]", "method": "wossnig_dense_frobenius_qsve", "error_budget": 1e-5},
            ]
        elif pt == "preconditioned_spai_scattering" or fam == "preconditioned_scattering":
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_spectral_interferometer", "error_budget": 1e-6},
                {"label": "Clader-SPAI-Preconditioned [249]", "method": "clader_preconditioned_spai", "error_budget": 1e-5},
                {"label": "QSVT-Unpreconditioned [433]", "method": "qsvt_moore_penrose_pseudoinverse", "qsvt_degree": 7, "error_budget": 1e-2},
                {"label": "Costa-Optimal-Adiabatic [494]", "method": "costa_optimal_discrete_adiabatic", "adiabatic_steps": 20, "error_budget": 1e-5},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Interferometer", "method": "semiclassical_spectral_interferometer", "error_budget": 1e-6},
                {"label": "QSVT-MoorePenrose [433]", "method": "qsvt_moore_penrose_pseudoinverse", "error_budget": 1e-6},
                {"label": "CKS-Chebyshev-LCU [263]", "method": "cks_chebyshev_lcu_inversion", "error_budget": 1e-6},
                {"label": "Costa-Optimal-Adiabatic [494]", "method": "costa_optimal_discrete_adiabatic", "adiabatic_steps": 20, "error_budget": 1e-6},
                {"label": "Ambainis-VTAA-Amplified [138]", "method": "vtaa_variable_time_amplification", "vtaa_amplification_rounds": 1, "error_budget": 1e-5},
                {"label": "HHL-SignedQPE-4b [104]", "method": "hhl_phase_estimation_inversion", "hhl_clock_qubits": 4, "error_budget": 1e-4},
            ]
            if fam in ("walsh_dyadic", "circulant_toeplitz") and resolved["is_square"]:
                candidates.insert(
                    1,
                    {"label": "Walsh-Circulant-Diagonal [297]", "method": "circulant_walsh_qft_diagonal_solver", "error_budget": 1e-6},
                )

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("hhl_clock_qubits", "vtaa_stages", "vtaa_amplification_rounds", "cks_max_terms", "qsvt_degree", "adiabatic_steps"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        res = tqg.estimate_linear_systems(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-5)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-5)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points




def run_linear_differential_equations_benchmark(
    instance: Any = "inhomogeneous_damped_spiral_4",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Benchmark gate complexity vs. numerical solution accuracy across synthesis strategies
    for *Solving Linear Differential Equations* (`solving_linear_differential_equations` /
    `linear_differential_equations`), flagging Pareto-optimal points.
    """
    from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
        resolve_linear_differential_specification,
    )

    resolved = resolve_linear_differential_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["ode_family"])

    if candidates is None:
        if pt == "dqc1_propagator_trace":
            candidates = [
                {"label": "Semiclassical-2Q-ODE", "method": "semiclassical_ode_interferometer", "error_budget": 1e-6},
                {"label": "Linden-DQC1-HeatTrace [446]", "method": "dqc1_propagator_trace", "error_budget": 1e-6},
            ]
        elif pt == "coupled_harmonic_oscillators" or fam == "coupled_oscillators":
            candidates = [
                {"label": "Semiclassical-2Q-ODE", "method": "semiclassical_ode_interferometer", "error_budget": 1e-6},
                {"label": "Babbush-Incidence-Unitary [440]", "method": "babbush_coupled_oscillators", "error_budget": 1e-6},
                {"label": "BCOW-Taylor-k5 [410]", "method": "bcow_taylor_series_qlsa", "taylor_order_k": 5, "error_budget": 1e-5},
                {"label": "TimeMarching-4Step", "method": "time_marching_block_encoding", "time_marching_steps": 4, "error_budget": 1e-5},
            ]
        elif pt == "hyperbolic_wave_equation" or fam == "hyperbolic_wave":
            candidates = [
                {"label": "Semiclassical-2Q-ODE", "method": "semiclassical_ode_interferometer", "error_budget": 1e-6},
                {"label": "Costa-Wave-Hamiltonian [369]", "method": "costa_wave_equation_hamiltonian", "error_budget": 1e-6},
                {"label": "BCOW-Taylor-k5 [410]", "method": "bcow_taylor_series_qlsa", "taylor_order_k": 5, "error_budget": 1e-5},
            ]
        elif pt == "elliptic_helmholtz_fem" or fam == "elliptic_fem":
            candidates = [
                {"label": "Semiclassical-2Q-ODE", "method": "semiclassical_ode_interferometer", "error_budget": 1e-6},
                {"label": "Clader-FEM-SPAI [249]", "method": "fem_preconditioned_elliptic_qlsa", "fem_preconditioner": "spai", "error_budget": 1e-6},
                {"label": "Montanaro-FEM-Jacobi [296]", "method": "fem_preconditioned_elliptic_qlsa", "fem_preconditioner": "jacobi", "error_budget": 1e-6},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-ODE", "method": "semiclassical_ode_interferometer", "error_budget": 1e-6},
                {"label": "LowSu-QEP-LCHS [459]", "method": "low_su_eigenvalue_processing", "lchs_quadrature_nodes": 120, "error_budget": 1e-5},
                {"label": "BCOW-Taylor-k5 [410]", "method": "bcow_taylor_series_qlsa", "taylor_order_k": 5, "error_budget": 1e-6},
                {"label": "TimeMarching-4Step", "method": "time_marching_block_encoding", "time_marching_steps": 4, "error_budget": 1e-5},
                {"label": "Berry-Multistep-CN4 [156]", "method": "berry_multistep_history_qlsa", "history_steps_m": 4, "multistep_order": 2, "error_budget": 1e-4},
                {"label": "ChildsLiu-Spectral [416]", "method": "childs_liu_spectral_chebyshev", "error_budget": 1e-6},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in ("history_steps_m", "idling_steps_p", "multistep_order", "taylor_order_k", "lchs_quadrature_nodes", "time_marching_steps"):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])
        if "fem_preconditioner" in cand:
            extra_hp["fem_preconditioner"] = str(cand["fem_preconditioner"])

        res = tqg.estimate_linear_differential_equations(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-5)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-5)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points



def run_nonlinear_differential_equations_benchmark(
    instance: Any = "carleman_dissipative_quadratic_2",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Benchmark gate complexity vs. numerical solution accuracy across synthesis strategies
    for *Solving Nonlinear Differential Equations* (`solving_nonlinear_differential_equations` /
    `nonlinear_differential_equations`), flagging Pareto-optimal points.
    """
    from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
        resolve_nonlinear_differential_specification,
    )

    resolved = resolve_nonlinear_differential_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["nonlinear_family"])

    if candidates is None:
        if pt == "dqc1_carleman_propagator_trace":
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "DQC1-Carleman-Trace", "method": "dqc1_carleman_propagator_trace", "carleman_order": 2, "error_budget": 1e-6},
            ]
        elif pt == "nonlinear_schrodinger_mean_field" or fam == "nonlinear_schrodinger":
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "Lloyd-BBGKY-m2 [427]", "method": "lloyd_nonlinear_schrodinger_mean_field", "mean_field_copies": 2, "error_budget": 1e-5},
                {"label": "Lloyd-BBGKY-m3 [427]", "method": "lloyd_nonlinear_schrodinger_mean_field", "mean_field_copies": 3, "error_budget": 1e-5},
                {"label": "Lloyd-BBGKY-m4 [427]", "method": "lloyd_nonlinear_schrodinger_mean_field", "mean_field_copies": 4, "error_budget": 1e-6},
            ]
        elif pt == "vlasov_poisson_plasma_pde" or fam == "vlasov_plasma":
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "Engel-Vlasov-Hermite [417]", "method": "engel_vlasov_hermite_hamiltonian", "error_budget": 1e-6},
            ]
        elif pt == "stochastic_sde_mlmc_payoff" or fam == "stochastic_sde_mlmc":
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "An-SDE-MLMC-QAE [443]", "method": "sde_multilevel_monte_carlo_qae", "qae_precision_bits": 4, "error_budget": 1e-6},
            ]
        elif pt == "turbulent_reacting_flow_pdf" or fam == "turbulent_reacting_pdf":
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "Xu-Turbulent-PDF-QAE [444]", "method": "turbulent_mixing_pdf_qae", "qae_precision_bits": 4, "error_budget": 1e-6},
            ]
        elif pt == "black_scholes_option_ite" or fam == "black_scholes_ite":
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "GonzalezConde-Garman-ITE [449]", "method": "gonzalez_conde_black_scholes_ite", "error_budget": 1e-6},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-NL", "method": "semiclassical_nonlinear_interferometer", "error_budget": 1e-6},
                {"label": "Liu-Carleman-LCHS [434]", "method": "reaction_diffusion_carleman_lchs", "carleman_order": 3, "error_budget": 1e-6},
                {"label": "Krovi-Carleman-Taylor-nc3 [441]", "method": "krovi_carleman_taylor_qlsa", "carleman_order": 3, "taylor_order_k": 4, "error_budget": 1e-6},
                {"label": "Liu-Carleman-Euler-nc2 [426]", "method": "carleman_euler_history_qlsa", "carleman_order": 2, "history_steps_m": 4, "error_budget": 1e-4},
                {"label": "LeytonOsborne-EulerTree [411]", "method": "leyton_osborne_euler_tree", "euler_tree_steps": 5, "error_budget": 1e-4},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in (
            "carleman_order",
            "history_steps_m",
            "idling_steps_p",
            "taylor_order_k",
            "lchs_quadrature_nodes",
            "mean_field_copies",
            "euler_tree_steps",
            "qae_precision_bits",
        ):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])

        res = tqg.estimate_nonlinear_differential_equations(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-5)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-5)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points


def run_spectral_sums_benchmark(
    instance: Any = "glm_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Benchmark gate complexity vs. spectral-sum accuracy across synthesis strategies for
    *Estimating Determinants and Other Spectral Sums* (`estimating_determinants_and_other_spectral_sums` /
    `spectral_sums`), flagging Pareto-optimal points.
    """
    from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
        resolve_spectral_sums_specification,
    )

    resolved = resolve_spectral_sums_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    fam = str(resolved["matrix_family"])

    if candidates is None:
        if pt in ("spanning_tree_log_count", "triangle_count_trace") or fam in ("graph_laplacian", "graph_adjacency"):
            candidates = [
                {"label": "Semiclassical-2Q-Spec", "method": "semiclassical_spectral_sum_interferometer", "error_budget": 1e-6},
                {"label": "LuongoShao-Kirchhoff [527]", "method": "kirchhoff_laplacian_minor_logdet", "error_budget": 1e-6},
                {"label": "LuongoShao-QSVT [527]", "method": "luongo_shao_qsvt_chebyshev_trace", "chebyshev_degree": 18, "error_budget": 1e-5},
                {"label": "DQC1-Purified-Trace", "method": "dqc1_purified_spectral_trace", "error_budget": 1e-6},
            ]
        elif pt == "von_neumann_entropy" or fam == "psd_density":
            candidates = [
                {"label": "Semiclassical-2Q-Spec", "method": "semiclassical_spectral_sum_interferometer", "error_budget": 1e-6},
                {"label": "LuongoShao-VonNeumann-QSVT [527]", "method": "von_neumann_entropy_chebyshev_qsvt", "chebyshev_degree": 20, "error_budget": 1e-6},
                {"label": "GLM-SpectralSampling-QPE [528]", "method": "glm_quantum_spectral_sampling_qpe", "qpe_precision_bits": 4, "error_budget": 1e-4},
            ]
        elif not resolved["is_square"] or not resolved["is_hermitian"] or pt == "schatten_p_norm":
            candidates = [
                {"label": "Semiclassical-2Q-Spec", "method": "semiclassical_spectral_sum_interferometer", "error_budget": 1e-6},
                {"label": "JordanWielandt-SingularQSVT [527]", "method": "jordan_wielandt_schatten_singular_qsvt", "error_budget": 1e-6},
                {"label": "Coherent-QAE-Spec [18]", "method": "coherent_qae_spectral_sum", "qae_precision_bits": 4, "error_budget": 1e-5},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Spec", "method": "semiclassical_spectral_sum_interferometer", "error_budget": 1e-6},
                {"label": "Walsh-Fourier-Diag [297]", "method": "walsh_circulant_fourier_logdet", "error_budget": 1e-6},
                {"label": "DQC1-Purified-Trace", "method": "dqc1_purified_spectral_trace", "error_budget": 1e-6},
                {"label": "LuongoShao-QSVT-d16 [527]", "method": "luongo_shao_qsvt_chebyshev_trace", "chebyshev_degree": 16, "error_budget": 1e-6},
                {"label": "Mercator-LCU-k10 [527]", "method": "mercator_taylor_logdet_lcu", "mercator_order_k": 10, "error_budget": 1e-5},
                {"label": "GLM-QPE-4bit [528]", "method": "glm_quantum_spectral_sampling_qpe", "qpe_precision_bits": 4, "error_budget": 1e-5},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        for k_hp in (
            "qpe_precision_bits",
            "chebyshev_degree",
            "mercator_order_k",
            "frullani_quadrature_nodes",
            "qae_precision_bits",
        ):
            if k_hp in cand:
                extra_hp[k_hp] = int(cand[k_hp])

        res = tqg.estimate_spectral_sums(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-5)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        ex_re = float(res.diagnostics.get("exact_value_real", 0.0))
        est_re = float(res.diagnostics.get("estimated_value_real", ex_re))
        err_val = abs(est_re - ex_re)
        rel_err = err_val / max(1.0, abs(ex_re))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, rel_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-5)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=rel_err,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points


def run_decoded_quantum_interferometry_benchmark(
    instance: Any = "max_xorsat_parity_4x3",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Benchmark two-qubit gate complexity vs. constraint-satisfaction accuracy across
    synthesis strategies for *Optimization by Decoded Quantum Interferometry*
    (`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`),
    flagging Pareto-optimal points.
    """
    import tqg
    from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
        resolve_decoded_quantum_interferometry_specification,
    )

    resolved = resolve_decoded_quantum_interferometry_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])
    p_field = int(resolved["field_p"])

    if candidates is None:
        if pt == "hamiltonian_dqi_gibbs":
            candidates = [
                {"label": "Semiclassical-2Q-Jacobi", "method": "semiclassical_dqi_jacobi_interferometer", "error_budget": 1e-6},
                {"label": "Schmidhuber-HDQI-ChoiGibbs [546]", "method": "hamiltonian_dqi_pauli_gibbs", "error_budget": 1e-6},
            ]
        elif pt == "optimal_polynomial_intersection" or p_field > 2:
            candidates = [
                {"label": "Semiclassical-2Q-Jacobi", "method": "semiclassical_dqi_jacobi_interferometer", "error_budget": 1e-6},
                {"label": "JSW-ReedSolomon-OPI [453]", "method": "dqi_reed_solomon_opi", "error_budget": 1e-6},
                {"label": "ChaillouxTillich-SoftKV [534]", "method": "chailloux_tillich_soft_decoder_dqi", "error_budget": 1e-6},
                {"label": "Coherent-QAE-DQI [18]", "method": "coherent_qae_dqi_satisfaction", "qae_precision_bits": 4, "error_budget": 1e-5},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Jacobi", "method": "semiclassical_dqi_jacobi_interferometer", "error_budget": 1e-6},
                {"label": "JSW-MaxXORSAT-QFT [453]", "method": "dqi_max_xorsat_qft", "error_budget": 1e-6},
                {"label": "JSW-LDPC-BeliefProp [453]", "method": "dqi_ldpc_belief_propagation", "error_budget": 1e-6},
                {"label": "ChaillouxTillich-Soft [534]", "method": "chailloux_tillich_soft_decoder_dqi", "error_budget": 1e-6},
                {"label": "Coherent-QAE-DQI [18]", "method": "coherent_qae_dqi_satisfaction", "qae_precision_bits": 4, "error_budget": 1e-5},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        if "qae_precision_bits" in cand:
            extra_hp["qae_precision_bits"] = int(cand["qae_precision_bits"])

        res = tqg.estimate_decoded_quantum_interferometry(
            instance,
            problem_type=problem_type,
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-5)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        max_frac = float(res.diagnostics.get("max_satisfiable_fraction", 1.0))
        est_frac = float(res.diagnostics.get("estimated_satisfied_fraction", max_frac))
        opt_gap = max(0.0, max_frac - est_frac)
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, 1.0 - min(1.0, opt_gap))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-5)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=opt_gap,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points


def run_quantum_approximate_optimization_benchmark(
    instance: Any = "ring_of_disagreements_c4",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Benchmark two-qubit gate complexity vs. optimality gap $(1 - \\alpha_p)$ across synthesis
    strategies and depths for *Quantum Approximate Optimization*
    (`quantum_approximate_optimization` / `qaoa`), flagging Pareto-optimal points.
    """
    import tqg
    from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import (
        resolve_quantum_approximate_optimization_specification,
    )

    resolved = resolve_quantum_approximate_optimization_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "labs_merit_factor":
            candidates = [
                {"label": "Semiclassical-2Q-QAOA", "method": "semiclassical_qaoa_expectation_interferometer"},
                {"label": "Shaydulin-LABS-p1 [451]", "method": "labs_quartic_sidelobe_qaoa", "depth_p": 1},
                {"label": "Shaydulin-LABS-p2 [451]", "method": "labs_quartic_sidelobe_qaoa", "depth_p": 2},
                {"label": "Grover-MinFind-LABS [451,18]", "method": "grover_minimum_finding_qaoa", "depth_p": 1, "grover_iterations": 1},
            ]
        elif pt == "max_e3lin2":
            candidates = [
                {"label": "Semiclassical-2Q-QAOA", "method": "semiclassical_qaoa_expectation_interferometer"},
                {"label": "Wecker-Ramp-p1 [301]", "method": "wecker_preannealed_multi_angle_qaoa", "depth_p": 1},
                {"label": "FGG-MaxE3LIN2-p1 [243,300]", "method": "max_e3lin2_bounded_degree_qaoa", "depth_p": 1},
                {"label": "FGG-MaxE3LIN2-p2 [243,300]", "method": "max_e3lin2_bounded_degree_qaoa", "depth_p": 2},
                {"label": "Grover-QAOA-E3LIN2 [18]", "method": "grover_minimum_finding_qaoa", "depth_p": 1, "grover_iterations": 1},
            ]
        elif pt == "boolean_ksat":
            candidates = [
                {"label": "Semiclassical-2Q-QAOA", "method": "semiclassical_qaoa_expectation_interferometer"},
                {"label": "Boulebnane-kSAT-p1 [476]", "method": "boulebnane_ksat_clause_qaoa", "depth_p": 1},
                {"label": "Boulebnane-kSAT-p2 [476]", "method": "boulebnane_ksat_clause_qaoa", "depth_p": 2},
                {"label": "Grover-QAOA-kSAT [476,18]", "method": "grover_minimum_finding_qaoa", "depth_p": 1, "grover_iterations": 1},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-QAOA", "method": "semiclassical_qaoa_expectation_interferometer"},
                {"label": "Wecker-Ramp-p1 [301]", "method": "wecker_preannealed_multi_angle_qaoa", "depth_p": 1},
                {"label": "Farhi-QAOA-p1 [242]", "method": "farhi_standard_qaoa", "depth_p": 1},
                {"label": "WarmStart-SDP-p1 [314]", "method": "warm_start_sdp_qaoa", "depth_p": 1},
                {"label": "Farhi-QAOA-p2 [242]", "method": "farhi_standard_qaoa", "depth_p": 2},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        extra_hp: dict[str, Any] = {}
        if "grover_iterations" in cand:
            extra_hp["grover_iterations"] = int(cand["grover_iterations"])

        res = tqg.estimate_quantum_approximate_optimization(
            instance,
            problem_type=problem_type,
            depth_p=cand.get("depth_p"),
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
            **extra_hp,
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        approx_ratio = float(res.diagnostics.get("approximation_ratio", 0.75))
        opt_gap = max(0.0, 1.0 - min(1.0, approx_ratio))
        fid_val = float(
            res.fidelity_vs_exact if res.fidelity_vs_exact is not None else max(0.0, min(1.0, approx_ratio))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=opt_gap,
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points


def run_adiabatic_algorithms_benchmark(
    instance: Any = "elgart_hagedorn_gapped_2q",
    *,
    problem_type: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> list[BenchmarkPoint]:
    """Benchmark two-qubit gate complexity vs. diabatic infidelity $(1 - |\\langle\\phi_0(1)|\\psi(T)\\rangle|^2)$
    across adiabatic switching schedules and discretization depths for *Adiabatic Algorithms*
    (`adiabatic_algorithms`), flagging Pareto-optimal points.
    """
    import tqg
    from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import (
        resolve_adiabatic_algorithms_specification,
    )

    resolved = resolve_adiabatic_algorithms_specification(instance, problem_type=problem_type)
    pt = str(resolved["problem_type"])

    if candidates is None:
        if pt == "local_adiabatic_unstructured_search":
            candidates = [
                {"label": "Semiclassical-2Q-Adiabatic", "method": "semiclassical_adiabatic_gap_interferometer"},
                {"label": "VanDam-Linear-Search [190]", "method": "farhi_linear_stoquastic_aqa", "adiabatic_steps": 24},
                {"label": "Roland-Cerf-Local-24 [98]", "method": "roland_cerf_local_adiabatic_search", "adiabatic_steps": 24},
                {"label": "Roland-Cerf-Local-44 [98]", "method": "roland_cerf_local_adiabatic_search", "adiabatic_steps": 44},
            ]
        elif pt == "quantum_hamiltonian_descent":
            candidates = [
                {"label": "Semiclassical-2Q-Adiabatic", "method": "semiclassical_adiabatic_gap_interferometer"},
                {"label": "Leng-Wu-QHD-12steps [529,530]", "method": "quantum_hamiltonian_descent_qhd", "adiabatic_steps": 12},
                {"label": "Leng-Wu-QHD-20steps [529,530]", "method": "quantum_hamiltonian_descent_qhd", "adiabatic_steps": 20},
                {"label": "Leng-Wu-QHD-28steps [529,530]", "method": "quantum_hamiltonian_descent_qhd", "adiabatic_steps": 28},
            ]
        elif pt == "adiabatic_pagerank":
            candidates = [
                {"label": "Semiclassical-2Q-Adiabatic", "method": "semiclassical_adiabatic_gap_interferometer"},
                {"label": "Garnerone-PageRank-16 [176]", "method": "garnerone_pagerank_adiabatic", "adiabatic_steps": 16},
                {"label": "Garnerone-PageRank-32 [176]", "method": "garnerone_pagerank_adiabatic", "adiabatic_steps": 32},
            ]
        elif pt == "adiabatic_linear_system":
            candidates = [
                {"label": "Semiclassical-2Q-Adiabatic", "method": "semiclassical_adiabatic_gap_interferometer"},
                {"label": "Costa-AnLin-ALS-16 [494,517]", "method": "costa_optimal_discrete_adiabatic_qlsa", "adiabatic_steps": 16},
                {"label": "Costa-AnLin-ALS-28 [494,517]", "method": "costa_optimal_discrete_adiabatic_qlsa", "adiabatic_steps": 28},
            ]
        else:
            candidates = [
                {"label": "Semiclassical-2Q-Adiabatic", "method": "semiclassical_adiabatic_gap_interferometer"},
                {"label": "Yan-Sinitsyn-Quench-12 [508]", "method": "yan_sinitsyn_nonadiabatic_quench", "adiabatic_steps": 12},
                {"label": "Farhi-Linear-24 [96,185]", "method": "farhi_linear_stoquastic_aqa", "adiabatic_steps": 24},
                {"label": "Elgart-Hagedorn-24 [247]", "method": "elgart_hagedorn_smooth_boundary_aqa", "adiabatic_steps": 24},
                {"label": "Elgart-Hagedorn-48 [247]", "method": "elgart_hagedorn_smooth_boundary_aqa", "adiabatic_steps": 48},
            ]

    points: list[BenchmarkPoint] = []
    for cand in candidates:
        t0 = time.perf_counter()
        res = tqg.estimate_adiabatic_algorithms(
            instance,
            problem_type=problem_type,
            adiabatic_steps=cand.get("adiabatic_steps"),
            evolution_time=cand.get("evolution_time"),
            method=cand["method"],
            error_budget=float(cand.get("error_budget", 1e-4)),
        )
        comp_ms = (time.perf_counter() - t0) * 1000.0
        rs = res.resources
        diab_err = float(
            res.diagnostics.get(
                "diabatic_infidelity",
                res.diagnostics.get("energy_optimality_gap", 0.02),
            )
        )
        fid_val = float(
            res.fidelity_vs_exact
            if res.fidelity_vs_exact is not None
            else max(0.0, 1.0 - min(1.0, diab_err))
        )
        points.append(
            BenchmarkPoint(
                label=str(cand.get("label", cand["method"])),
                method=str(cand["method"]),
                suzuki_order=2,
                error_budget=float(cand.get("error_budget", 1e-4)),
                num_qubits=int(rs["num_qubits"]),
                num_ancillas=int(rs["num_ancilla_qubits"]) + int(rs.get("num_discard_qubits", 0)),
                two_qubit_gates=int(rs["two_qubit_gates"]),
                depth=int(rs["depth"]),
                l2_error=max(0.0, diab_err),
                fidelity=fid_val,
                compile_ms=comp_ms,
            )
        )

    for i, p_i in enumerate(points):
        dominated = False
        for j, p_j in enumerate(points):
            if i == j:
                continue
            no_worse = (p_j.two_qubit_gates <= p_i.two_qubit_gates) and (p_j.l2_error <= p_i.l2_error + 1e-9)
            strictly_better = (p_j.two_qubit_gates < p_i.two_qubit_gates) or (p_j.l2_error < p_i.l2_error - 1e-8)
            if no_worse and strictly_better:
                dominated = True
                break
        p_i.pareto_optimal = not dominated

    return points
