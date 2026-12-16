"""Unified execution engine, Zero-Noise Extrapolation (ZNE), and result container for TQG."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguageRegistry
import tqg.languages.qiskit_plugin  # noqa: F401
import tqg.languages.cirq_plugin  # noqa: F401
import tqg.languages.pennylane_plugin  # noqa: F401
import tqg.languages.qrisp_plugin  # noqa: F401
import tqg.languages.braket_tket_plugins  # noqa: F401
import tqg.simulators  # noqa: F401


def compute_uhlmann_fidelity(rho_ref: np.ndarray, rho_sim: np.ndarray) -> float:
    """Compute exact Uhlmann quantum state fidelity $F(\\rho_{\\text{ref}}, \\rho_{\\text{sim}}) \\in [0, 1]$:

    $$F(\\rho_1, \\rho_2) = \\left(\\mathrm{Tr}\\sqrt{\\sqrt{\\rho_1}\\,\\rho_2\\,\\sqrt{\\rho_1}}\\right)^2$$

    Reduces identically to $\\mathrm{Tr}(\\rho_{\\text{ref}} \\rho_{\\text{sim}})$ when $\\rho_{\\text{ref}}$ is pure, and
    returns $1.0$ when $\\rho_{\\text{ref}}$ and $\\rho_{\\text{sim}}$ are identical mixed states (e.g. Gibbs $\\rho_\\beta$).
    """
    r1 = 0.5 * (rho_ref + rho_ref.conj().T)
    r2 = 0.5 * (rho_sim + rho_sim.conj().T)
    tr1 = float(np.real(np.trace(r1)))
    tr2 = float(np.real(np.trace(r2)))
    if tr1 <= 1e-30 or tr2 <= 1e-30:
        return 0.0
    r1 = r1 / tr1
    r2 = r2 / tr2
    purity1 = float(np.real(np.trace(r1 @ r1)))
    if purity1 > 1.0 - 1e-11:
        return float(np.clip(np.real(np.trace(r1 @ r2)), 0.0, 1.0))

    evals1, evecs1 = np.linalg.eigh(r1)
    sqrt_evals1 = np.sqrt(np.maximum(0.0, evals1))
    sqrt_r1 = (evecs1 * sqrt_evals1[None, :]) @ evecs1.conj().T
    mid = sqrt_r1 @ r2 @ sqrt_r1
    mid = 0.5 * (mid + mid.conj().T)
    evals_mid = np.linalg.eigvalsh(mid)
    tr_sqrt = float(np.sum(np.sqrt(np.maximum(0.0, evals_mid))))
    return float(np.clip(tr_sqrt * tr_sqrt, 0.0, 1.0))


def compute_trace_distance(rho_ref: np.ndarray, rho_sim: np.ndarray) -> float:
    """Compute exact trace distance $D_{\\text{tr}}(\\rho_1, \\rho_2) = \\frac{1}{2}\\|\\rho_1 - \\rho_2\\|_1$."""
    diff = rho_sim - rho_ref
    diff_h = 0.5 * (diff + diff.conj().T)
    evals = np.linalg.eigvalsh(diff_h)
    return float(0.5 * np.sum(np.abs(evals)))


def _extrapolate_zero_noise(
    scale_factors: list[float],
    values_per_scale: list[list[float]],
    method: str = "richardson",
) -> list[float]:
    """Extrapolate observable expectation values at noise scale factors $s_j$ to $s \\to 0$."""
    xs = np.asarray(scale_factors, dtype=float)
    ys = np.asarray(values_per_scale, dtype=float)  # shape: (num_scales, num_obs)
    if len(xs) == 1:
        return [float(v) for v in ys[0]]
    if method == "exponential":
        from tqg.mitigation import extrapolate_zne_exponential

        return [extrapolate_zne_exponential(list(xs), list(ys[:, col])) for col in range(ys.shape[1])]
    if method == "linear":
        out: list[float] = []
        for col in range(ys.shape[1]):
            slope, intercept = np.polyfit(xs, ys[:, col], deg=1)
            _ = slope
            out.append(float(intercept))
        return out
    # Exact Lagrange / Richardson polynomial weights at x = 0: w_j = prod_{k != j} (-x_k) / (x_j - x_k)
    weights = np.ones(len(xs), dtype=float)
    for j in range(len(xs)):
        for k in range(len(xs)):
            if k != j:
                weights[j] *= (-xs[k]) / (xs[j] - xs[k])
    mitigated = weights @ ys
    return [float(v) for v in mitigated]


@dataclass
class ExecutionResult:
    """Standardized execution output across all languages, simulators, and hardware platforms."""

    subroutine_name: str
    algorithm: str
    executed_language: str
    mode: str
    statevector: np.ndarray | None = None
    raw_statevector: np.ndarray | None = None
    density_matrix: np.ndarray | None = None
    unitary: np.ndarray | None = None
    counts: dict[str, int] | None = None
    probabilities: dict[str, float] | None = None
    expectation_values: list[float] | None = None
    unmitigated_expectation_values: list[float] | None = None
    fidelity_vs_exact: float | None = None
    l2_error_vs_exact: float | None = None
    post_selection_probability: float = 1.0
    resources: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    raw_backend_data: dict[str, Any] = field(default_factory=dict)


class ExecutionEngine:
    """Routes a ``CompiledSubroutine`` to the target simulation or hardware execution plugin."""

    def execute(self, subroutine: CompiledSubroutine, config: TQGConfig) -> ExecutionResult:
        config.validate()
        if subroutine.ir.is_parameterized:
            raise ValueError(
                f"Cannot execute unbound parameterized subroutine (free={subroutine.free_parameters}); "
                "call subroutine.bind_parameters(...) first."
            )

        provider = config.platform.provider.lower()
        target_lang = config.language.target_language.lower()

        if provider in ("mps", "mps_simulator"):
            exec_lang = "mps"
        elif provider in ("stabilizer", "stabilizer_simulator", "stim"):
            exec_lang = "stabilizer"
        elif provider in ("pauli_propagation", "pauli_prop"):
            exec_lang = "pauli_propagation"
        elif provider == "cirq_simulator" or target_lang in ("cirq", "cirq_gate"):
            exec_lang = "cirq"
        elif provider == "pennylane" or target_lang == "pennylane":
            exec_lang = "pennylane"
        elif provider == "qrisp" or target_lang == "qrisp":
            exec_lang = "qrisp"
        elif provider == "braket" or target_lang == "braket":
            exec_lang = "braket"
        elif provider == "tket" or target_lang == "tket":
            exec_lang = "tket"
        else:
            exec_lang = "qiskit"

        mit = config.platform.mitigation
        active_ir = subroutine.ir
        if mit.pauli_twirling:
            from tqg.mitigation import pauli_twirl_ir

            active_ir = pauli_twirl_ir(active_ir, seed=config.platform.seed_simulator)
        if mit.dynamical_decoupling_sequence:
            from tqg.mitigation import insert_dynamical_decoupling

            active_ir = insert_dynamical_decoupling(active_ir, sequence=mit.dynamical_decoupling_sequence)
        if active_ir is not subroutine.ir:
            subroutine = CompiledSubroutine(
                name=subroutine.name,
                algorithm_slug=subroutine.algorithm_slug,
                source_language=subroutine.source_language,
                ir=active_ir,
                language_config=subroutine.language_config,
                compilation_config=subroutine.compilation_config,
                ensemble_circuits=subroutine.ensemble_circuits,
                diagnostics=subroutine.diagnostics,
            )

        plugin = LanguageRegistry.get(exec_lang)
        initial_state = config.parameters.get("initial_state")
        observables = config.parameters.get("observables")

        raw = plugin.execute(
            subroutine,
            config.platform,
            initial_state=initial_state,
            observables=observables,
            endianness=config.language.endianness,
        )

        unmitigated_exps: list[float] | None = None
        expectation_values: list[float] | None = raw.get("expectation_values")

        # SDK-agnostic IR-level Zero-Noise Extrapolation (ZNE)
        if mit.zne_enabled and observables and expectation_values is not None:
            from tqg.mitigation import fold_local_probabilistic

            unmitigated_exps = list(expectation_values)
            scale_factors = [float(sf) for sf in mit.scale_factors]
            per_scale: list[list[float]] = []
            for sf in scale_factors:
                if abs(sf - 1.0) < 1e-12:
                    per_scale.append(unmitigated_exps)
                else:
                    folded_ir = (
                        subroutine.ir.fold_global(int(sf))
                        if mit.folding_mode == "global"
                        else fold_local_probabilistic(subroutine.ir, sf, seed=config.platform.seed_simulator)
                    )
                    folded_sub = CompiledSubroutine(
                        name=f"{subroutine.name}_fold{sf}",
                        algorithm_slug=subroutine.algorithm_slug,
                        source_language=subroutine.source_language,
                        ir=folded_ir,
                        language_config=subroutine.language_config,
                        compilation_config=subroutine.compilation_config,
                    )
                    folded_raw = plugin.execute(
                        folded_sub,
                        config.platform,
                        initial_state=initial_state,
                        observables=observables,
                        endianness=config.language.endianness,
                    )
                    per_scale.append(list(folded_raw["expectation_values"]))
            expectation_values = _extrapolate_zero_noise(
                scale_factors, per_scale, method=mit.extrapolation
            )
            raw["zne_scale_factors"] = scale_factors
            raw["zne_expectations_per_scale"] = per_scale

        if mit.readout_mitigation and raw.get("counts") and config.platform.noise.readout_error > 0:
            from tqg.mitigation import mitigate_readout_counts

            raw["mitigated_probabilities"] = mitigate_readout_counts(
                raw["counts"], config.platform.noise.readout_error
            )

        fidelity: float | None = None
        l2_err: float | None = None
        exact_u = subroutine.diagnostics.get("exact_reference_unitary")
        exact_sv = subroutine.diagnostics.get("exact_reference_statevector")
        exact_dm = subroutine.diagnostics.get("exact_reference_density_matrix")
        exact_proj = subroutine.diagnostics.get("exact_target_eigenspace_projector")

        # Dynamically evaluate exact output state for the runtime initial_state when exact_unitary is cached
        if exact_u is not None and subroutine.ir.num_data_qubits == int(np.log2(exact_u.shape[0])):
            n_d = subroutine.ir.num_data_qubits
            if initial_state is None:
                psi0 = np.zeros(1 << n_d, dtype=complex)
                psi0[0] = 1.0
            elif isinstance(initial_state, str):
                idx = int(initial_state, 2) if config.language.endianness == "big" else int(initial_state[::-1], 2)
                psi0 = np.zeros(1 << n_d, dtype=complex)
                psi0[idx] = 1.0
            else:
                psi0 = np.asarray(initial_state, dtype=complex)
                psi0 = psi0 / np.linalg.norm(psi0)
            exact_sv = exact_u @ psi0
            exact_dm = np.outer(exact_sv, exact_sv.conj())
        if exact_proj is not None and raw.get("statevector") is not None:
            sim_sv = np.asarray(raw["statevector"], dtype=complex)
            proj_mat = np.asarray(exact_proj, dtype=complex)
            if proj_mat.shape == (sim_sv.shape[0], sim_sv.shape[0]):
                norm_sim = float(np.linalg.norm(sim_sv))
                psi_n = sim_sv / norm_sim if norm_sim > 1e-15 else sim_sv
                projected = proj_mat @ psi_n
                fidelity = float(np.clip(np.real(np.vdot(psi_n, projected)), 0.0, 1.0))
                p_norm = float(np.linalg.norm(projected))
                closest = projected / p_norm if p_norm > 1e-15 else projected
                l2_err = float(np.linalg.norm(psi_n - closest))
                raw["phase_aligned_l2_error"] = l2_err
        elif exact_proj is not None and raw.get("density_matrix") is not None:
            sim_dm = np.asarray(raw["density_matrix"], dtype=complex)
            proj_mat = np.asarray(exact_proj, dtype=complex)
            if sim_dm.shape == proj_mat.shape:
                tr_sim = max(float(np.real(np.trace(sim_dm))), 1e-30)
                fidelity = float(np.clip(np.real(np.trace(proj_mat @ (sim_dm / tr_sim))), 0.0, 1.0))
                l2_err = float(np.sqrt(max(0.0, 1.0 - fidelity)))
        elif exact_sv is not None and raw.get("statevector") is not None:
            sim_sv = np.asarray(raw["statevector"], dtype=complex)
            ref_sv = np.asarray(exact_sv, dtype=complex)
            if sim_sv.shape == ref_sv.shape:
                norm_sim = np.linalg.norm(sim_sv)
                norm_ref = np.linalg.norm(ref_sv)
                if norm_sim > 1e-15 and norm_ref > 1e-15:
                    overlap = abs(np.vdot(ref_sv / norm_ref, sim_sv / norm_sim)) ** 2
                    fidelity = float(overlap)
                phase = np.vdot(ref_sv, sim_sv)
                aligned = sim_sv * np.exp(-1j * np.angle(phase)) if abs(phase) > 1e-15 else sim_sv
                l2_err = float(np.linalg.norm(sim_sv - ref_sv))
                raw["phase_aligned_l2_error"] = float(np.linalg.norm(aligned - ref_sv))
        elif exact_dm is not None and raw.get("density_matrix") is not None:
            sim_dm = np.asarray(raw["density_matrix"], dtype=complex)
            ref_dm = np.asarray(exact_dm, dtype=complex)
            if sim_dm.shape == ref_dm.shape:
                fidelity = compute_uhlmann_fidelity(ref_dm, sim_dm)
                l2_err = float(np.linalg.norm(sim_dm - ref_dm, ord="fro"))
                raw["trace_distance_vs_exact"] = compute_trace_distance(ref_dm, sim_dm)
        elif exact_dm is not None and raw.get("statevector") is not None:
            sim_sv = np.asarray(raw["statevector"], dtype=complex)
            norm_sim = np.linalg.norm(sim_sv)
            psi_norm = sim_sv / norm_sim if norm_sim > 1e-15 else sim_sv
            sim_dm = np.outer(psi_norm, psi_norm.conj())
            ref_dm = np.asarray(exact_dm, dtype=complex)
            if sim_dm.shape == ref_dm.shape:
                fidelity = compute_uhlmann_fidelity(ref_dm, sim_dm)
                l2_err = float(np.linalg.norm(sim_dm - ref_dm, ord="fro"))
                raw["trace_distance_vs_exact"] = compute_trace_distance(ref_dm, sim_dm)

        return ExecutionResult(
            subroutine_name=subroutine.name,
            algorithm=subroutine.algorithm_slug,
            executed_language=exec_lang,
            mode=config.platform.mode,
            statevector=raw.get("statevector"),
            raw_statevector=raw.get("raw_statevector"),
            density_matrix=raw.get("density_matrix"),
            unitary=raw.get("unitary"),
            counts=raw.get("counts"),
            probabilities=raw.get("probabilities"),
            expectation_values=expectation_values,
            unmitigated_expectation_values=unmitigated_exps,
            fidelity_vs_exact=fidelity,
            l2_error_vs_exact=l2_err,
            post_selection_probability=float(raw.get("post_selection_probability", 1.0)),
            resources=subroutine.resource_summary(),
            diagnostics=dict(subroutine.diagnostics),
            raw_backend_data=raw,
        )
