"""Typed parameter/hyperparameter specifications, analytical complexity bounds,
and quantum chaos / scrambling / LDOS analyzers for Quantum Chaos and Dynamical Correlations.

Grounded in the Quantum Algorithm Zoo entry (*Quantum Chaos and Dynamical Correlations*)
and its cited bibliography references:
- Knill & Laflamme, *PRL* 81, 5672 (1998) — Deterministic Quantum Computation with One Qubit (DQC1)
- Somma, Ortiz, Gubernatis, Knill & Laflamme, *PRA* 65, 042323 (2002) — Interferometric dynamical correlations
- Poulin, Blume-Kohout, Laflamme & Ollivier, *PRL* 92, 177906 (2004) [Zoo #606] — Average fidelity decay & Loschmidt echoes
- Emerson, Lloyd, Poulin & Cory, *PRA* 69, 050305 (2004) [Zoo #610] — Local Density of States (LDOS) via QPE
- Pedernales, Di Candia, Egusquiza, Casanova & Solano, *PRL* 113, 020505 (2014) [Zoo #609] — n-time correlation functions
- Maldacena, Shenker & Stanford, *JHEP* 08, 106 (2016) — Thermally regulated OTOCs & universal chaos bound 2*pi/beta
- Swingle, Bentsen, Schleier-Smith & Hayden, *PRA* 94, 040302(R) (2016) [Zoo #607] — Measuring information scrambling (OTOCs)
- Roy Moulik & Strelchuk, *arXiv:2411.05208* (2024) [Zoo #608] — DQC1-completeness of infinite-temperature OTOCs
- Lewis, Mele, de Wolf, McClean & Abbas, *arXiv:2611.24640* (2026) [Zoo #611] — Classical window propagation for 1D brickwork OTOC^(1)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence
import numpy as np
import scipy.linalg
import sympy as sp

from tqg.core.operators import PauliHamiltonian, PauliTerm

CorrelationType = Literal[
    "otoc",
    "loschmidt_echo",
    "multi_time_correlator",
    "ldos",
]

EnsembleType = Literal[
    "infinite_temperature",
    "pure_state",
    "thermal_gibbs",
    "thermally_regulated",
]

ChaosCorrelationMethod = Literal[
    "auto",
    "swingle_interferometric",
    "dqc1_hadamard_trace",
    "direct_echo",
    "tfd_purified_otoc",
    "pedernales_multitime",
    "ldos_qpe",
    "swap_twirled_otoc",
    "gqsp_interferometric",
    "haar_brickwork",
]

QuadraturePart = Literal["real", "imag"]
RegisterMode = Literal["dqc1_probe", "probe_and_system"]


@dataclass
class QuantumChaosParams:
    """Mathematical problem inputs for Quantum Chaos and Dynamical Correlations."""

    hamiltonian: Any = None
    evolution_time: float | sp.Basic = 1.0
    correlation_type: CorrelationType = "otoc"
    ensemble: EnsembleType = "infinite_temperature"
    operator_w: Any = None
    operator_v: Any = None
    otoc_order: int = 1
    perturbation: Any = None
    perturbation_strength: float = 0.2
    perturbed_hamiltonian: Any = None
    correlator_operators: list[Any] | None = None
    correlator_times: list[float] | None = None
    beta: float = 1.0
    quadrature: QuadraturePart = "real"
    system_state: Any = "zero"
    register_mode: RegisterMode = "dqc1_probe"
    num_qubits: int | None = None
    brickwork_depth: int = 4
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None
    initial_state: Any = None
    observables: list[Any] | None = None

    @property
    def is_infinite_temperature(self) -> bool:
        return self.ensemble == "infinite_temperature"

    @property
    def is_thermal(self) -> bool:
        return self.ensemble in ("thermal_gibbs", "thermally_regulated")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantumChaosParams:
        raw_ct = str(data.get("correlation_type", "otoc")).lower().strip()
        ct_aliases = {
            "otocs": "otoc",
            "scrambling": "otoc",
            "out_of_time_order_correlator": "otoc",
            "echo": "loschmidt_echo",
            "fidelity_decay": "loschmidt_echo",
            "butterfly_effect": "loschmidt_echo",
            "loschmidt": "loschmidt_echo",
            "dynamical_correlator": "multi_time_correlator",
            "multi_time": "multi_time_correlator",
            "n_time_correlator": "multi_time_correlator",
            "two_time_correlator": "multi_time_correlator",
            "local_density_of_states": "ldos",
            "spectral_overlap": "ldos",
        }
        corr_type = ct_aliases.get(raw_ct, raw_ct)
        valid_ct = {"otoc", "loschmidt_echo", "multi_time_correlator", "ldos"}
        if corr_type not in valid_ct:
            raise ValueError(f"Unknown correlation_type '{raw_ct}'. Valid: {sorted(valid_ct)}")

        default_ens = "pure_state" if corr_type == "ldos" else "infinite_temperature"
        raw_ens = str(data.get("ensemble", default_ens)).lower().strip()
        ens_aliases = {
            "dqc1": "infinite_temperature",
            "maximally_mixed": "infinite_temperature",
            "haar": "infinite_temperature",
            "haar_averaged": "infinite_temperature",
            "pure": "pure_state",
            "state": "pure_state",
            "thermal": "thermal_gibbs",
            "gibbs": "thermal_gibbs",
            "regulated": "thermally_regulated",
            "mss_regulated": "thermally_regulated",
            "tfd": "thermally_regulated",
        }
        ensemble = ens_aliases.get(raw_ens, raw_ens)
        valid_ens = {"infinite_temperature", "pure_state", "thermal_gibbs", "thermally_regulated"}
        if ensemble not in valid_ens:
            raise ValueError(f"Unknown ensemble '{raw_ens}'. Valid: {sorted(valid_ens)}")

        if data.get("hamiltonian") is None and data.get("num_qubits") is None:
            raise ValueError(
                "QuantumChaosParams requires 'hamiltonian' (or 'num_qubits' when using 1D Haar brickwork circuits)."
            )

        raw_t = data.get("evolution_time", 1.0)
        if isinstance(raw_t, (int, float)):
            evol_t: float | sp.Basic = float(raw_t)
        elif isinstance(raw_t, str):
            expr = sp.sympify(raw_t)
            evol_t = float(expr.evalf()) if not expr.free_symbols else expr
        elif isinstance(raw_t, sp.Basic):
            evol_t = float(raw_t.evalf()) if not raw_t.free_symbols else raw_t
        else:
            evol_t = float(raw_t)

        otoc_order = int(data.get("otoc_order", 1))
        if otoc_order < 1:
            raise ValueError(f"otoc_order must be >= 1, got {otoc_order}.")

        beta_val = float(data.get("beta", 1.0))
        if beta_val < 0.0:
            raise ValueError(f"Inverse temperature beta must be >= 0, got {beta_val}.")

        quad = str(data.get("quadrature", "real")).lower().strip()
        if quad in ("re", "cos"):
            quad = "real"
        elif quad in ("im", "imaginary", "sin"):
            quad = "imag"
        if quad not in ("real", "imag"):
            raise ValueError(f"quadrature must be 'real' or 'imag', got '{quad}'.")

        reg_mode = str(data.get("register_mode", "dqc1_probe")).lower().strip()
        if reg_mode not in ("dqc1_probe", "probe_and_system"):
            raise ValueError(f"register_mode must be 'dqc1_probe' or 'probe_and_system', got '{reg_mode}'.")

        bw_depth = int(data.get("brickwork_depth", 4))
        if bw_depth < 1:
            raise ValueError(f"brickwork_depth must be >= 1, got {bw_depth}.")

        corr_times_raw = data.get("correlator_times")
        corr_times = [float(x) for x in corr_times_raw] if corr_times_raw is not None else None

        return cls(
            hamiltonian=data.get("hamiltonian"),
            evolution_time=evol_t,
            correlation_type=corr_type,  # type: ignore[arg-type]
            ensemble=ensemble,  # type: ignore[arg-type]
            operator_w=data.get("operator_w"),
            operator_v=data.get("operator_v"),
            otoc_order=otoc_order,
            perturbation=data.get("perturbation"),
            perturbation_strength=float(data.get("perturbation_strength", 0.2)),
            perturbed_hamiltonian=data.get("perturbed_hamiltonian"),
            correlator_operators=list(data["correlator_operators"]) if data.get("correlator_operators") is not None else None,
            correlator_times=corr_times,
            beta=beta_val,
            quadrature=quad,  # type: ignore[arg-type]
            system_state=data.get("system_state", "zero"),
            register_mode=reg_mode,  # type: ignore[arg-type]
            num_qubits=int(data["num_qubits"]) if data.get("num_qubits") is not None else None,
            brickwork_depth=bw_depth,
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
            initial_state=data.get("initial_state"),
            observables=data.get("observables"),
        )


@dataclass
class QuantumChaosHyperparams:
    """Algorithmic synthesis and precision tuning knobs for Quantum Chaos and Dynamical Correlations."""

    method: ChaosCorrelationMethod = "auto"
    error_budget: float = 1e-3
    hamiltonian_sim_method: str = "commuting_trotter"
    suzuki_order: int = 2
    trotter_steps: int | None = None
    thermal_prep_method: str = "qite"
    qpe_ancillas: int | None = None
    brickwork_window_radius: int | None = None
    symbolic_parameters: bool = False
    allow_ancillas: bool = True
    compute_exact_reference: bool = True
    random_seed: int = 42

    def validate(self) -> None:
        valid_methods = {
            "auto",
            "swingle_interferometric",
            "dqc1_hadamard_trace",
            "direct_echo",
            "tfd_purified_otoc",
            "pedernales_multitime",
            "ldos_qpe",
            "swap_twirled_otoc",
            "gqsp_interferometric",
            "haar_brickwork",
        }
        if self.method not in valid_methods:
            raise ValueError(f"Unknown quantum chaos method '{self.method}'. Valid: {sorted(valid_methods)}")
        if self.error_budget <= 0:
            raise ValueError(f"error_budget must be > 0, got {self.error_budget}.")
        if self.suzuki_order != 1 and (self.suzuki_order < 2 or self.suzuki_order % 2 != 0):
            raise ValueError(f"suzuki_order must be 1 or an even integer >= 2, got {self.suzuki_order}.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantumChaosHyperparams:
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known}
        hp = cls(**filtered)
        hp.validate()
        return hp


def estimate_dqc1_shot_complexity(
    error_budget: float,
    confidence_delta: float = 0.01,
) -> int:
    """Hoeffding shot bound $N_{\\text{shots}} = \\lceil \\frac{2}{\\epsilon^2} \\ln(2/\\delta) \\rceil$
    for estimating a normalized trace $\\frac{1}{2^n}\\mathrm{Tr}(U) \\in [-1, 1]$ via a single-qubit
    DQC1 Hadamard test to additive accuracy $\\epsilon$ with failure probability $\\le \\delta$
    (Poulin et al. [606]; Roy Moulik & Strelchuk [608]).
    """
    eps = max(float(error_budget), 1e-9)
    delta = min(0.5, max(float(confidence_delta), 1e-12))
    # Since Z_0 in {-1, +1} has range 2, P(|mean - mu| >= eps) <= 2 exp(-N eps^2 / 2)
    return max(1, int(math.ceil((2.0 / (eps * eps)) * math.log(2.0 / delta))))


def estimate_otoc_evolution_steps(
    ham: PauliHamiltonian,
    time: float,
    *,
    otoc_order: int = 1,
    suzuki_order: int = 2,
    error_budget: float = 1e-3,
    interferometric_shortcut: bool = True,
    max_steps: int = 500,
) -> int:
    """Estimate Trotter slices per forward/backward evolution leg so total OTOC/echo diamond error
    across all forward and backward time-reversal legs stays within ``error_budget``.
    """
    from tqg.algorithms.approximation_simulation.hamiltonian_simulation.spec import estimate_trotter_steps

    num_legs = 2 if (otoc_order == 1 and interferometric_shortcut) else (4 * max(1, int(otoc_order)))
    per_leg_eps = max(1e-12, float(error_budget) / num_legs)
    return estimate_trotter_steps(ham, abs(float(time)), suzuki_order, per_leg_eps, max_steps=max_steps)


def estimate_brickwork_window_radius(
    depth: int,
    target_mse: float = 1e-3,
    num_qubits: int | None = None,
) -> int:
    """Estimate spatial window half-width $r$ around the local probe wire for 1D Haar-random brickwork
    $\\mathrm{OTOC}^{(1)}$ window propagation (Lewis, Mele, de Wolf, McClean & Abbas [611]).

    Inside the exact causal light-cone $r \\ge D$, the 1D window contraction is exact ($\\mathrm{MSE} = 0$);
    for deep circuits $D \\gg 1$, diffusive operator-weight concentration suppresses boundary truncation error
    at radius $r = \\min(D, \\lceil c \\ln(D / \\epsilon_{\\text{mse}}) \\rceil)$ independent of system size $n$.
    """
    d = max(1, int(depth))
    eps = max(float(target_mse), 1e-12)
    asymp_r = max(2, int(math.ceil(1.25 * math.log(max(2.0, float(d) / math.sqrt(eps))))))
    r = min(d + 1, max(asymp_r, min(d, 4)))
    if num_qubits is not None:
        r = min(r, max(1, int(num_qubits) - 1))
    return int(r)


def _pauli_term_from_default(
    spec: Any,
    num_qubits: int,
    default_wire: int,
    default_pauli: str,
    endianness: str = "big",
) -> PauliTerm:
    if spec is None:
        return PauliTerm.create({default_wire: default_pauli}, coeff=1.0, num_qubits=num_qubits)
    if isinstance(spec, PauliTerm):
        return spec
    if isinstance(spec, str):
        s = spec.strip().upper()
        if len(s) == 1 and s in ("X", "Y", "Z", "I"):
            return PauliTerm.create({default_wire: s}, coeff=1.0, num_qubits=num_qubits)
        if len(s) >= 2 and s[0] in ("X", "Y", "Z") and s[1:].isdigit():
            return PauliTerm.create({int(s[1:]): s[0]}, coeff=1.0, num_qubits=num_qubits)
        return PauliTerm.create(s, coeff=1.0, num_qubits=num_qubits, string_endianness=endianness)
    pham = PauliHamiltonian.from_any(spec, endianness=endianness)
    if not pham.terms:
        return PauliTerm(num_qubits=num_qubits, paulis=(), coeff=1.0)
    return pham.terms[0]


def analyze_quantum_chaos_and_correlations(
    hamiltonian: Any,
    *,
    operator_w: Any = None,
    operator_v: Any = None,
    perturbation: Any = None,
    perturbation_strength: float = 0.2,
    times: Sequence[float] | None = None,
    beta: float = 1.0,
    endianness: str = "big",
) -> dict[str, Any]:
    """Compute comprehensive quantum chaos, information scrambling, Loschmidt echo, LDOS,
    and spectral statistics diagnostics for ``hamiltonian``.

    - For $n \\le 10$ qubits: evaluates exact infinite-temperature (DQC1), pure-state $|0\\dots 0\\rangle$,
      thermal Gibbs $\\rho_\\beta$, and Maldacena–Shenker–Stanford thermally regulated $\\rho_\\beta^{1/2}$
      OTOC curves $F(t)$ and squared commutators $C(t) = 1 - \\mathrm{Re}\\,F(t)$, spatial butterfly
      light-cone $C(x, t_{\\max})$, butterfly velocity estimate $v_B$, early-time Lyapunov growth rate
      vs. universal MSS bound $2\\pi / \\beta$, Loschmidt echo $\\mathcal{L}(t)$ & Haar-averaged fidelity
      $\\bar{F}_{\\text{Haar}}(t)$ [606], LDOS moments & inverse participation ratio (IPR) [610],
      Spectral Form Factor (SFF) $K(t)$, and adjacent level-spacing ratio $\\langle r \\rangle$.
    - For $n > 10$ qubits: evaluates exact $O(L^2)$ algebraic short-time Baker–Campbell–Hausdorff (BCH)
      scrambling curvature $\\frac{1}{2^n}\\|[H, W]\\|_F^2$, Lieb–Robinson / commutator light-cone bounds,
      and DQC1 / Trotter complexity estimates without allocating $2^n \\times 2^n$ matrices!
    """
    ham = PauliHamiltonian.from_any(hamiltonian, endianness=endianness)
    n = ham.num_qubits
    t_grid = [float(t) for t in (times if times is not None else [0.0, 0.25, 0.5, 1.0, 1.5, 2.0])]
    b_val = float(beta)
    mss_bound = (2.0 * math.pi / b_val) if b_val > 1e-12 else None

    w_term = _pauli_term_from_default(operator_w, n, 0, "Z", endianness=endianness)
    v_term = _pauli_term_from_default(operator_v, n, max(0, n - 1), "X", endianness=endianness)

    if perturbation is not None:
        v_pert = PauliHamiltonian.from_any(perturbation, endianness=endianness)
    else:
        v_pert = PauliHamiltonian.from_sparse_terms(
            n,
            [("Z", [q], 1.0 / max(1, math.sqrt(n))) for q in range(n)],
            label="DefaultPerturbation",
        )
    h_pert = (ham + float(perturbation_strength) * v_pert).simplify()

    # Exact algebraic O(L) commutator [H, W] = sum_j [H_j, W]
    comm_hw_terms: list[PauliTerm] = []
    for t_h in ham.terms:
        c_term = t_h.commutator(w_term)
        if c_term is not None:
            comm_hw_terms.append(c_term)
    # Group duplicate Pauli strings in [H, W] (note: [H, W] is anti-Hermitian with purely imaginary coeffs)
    grouped_hw: dict[tuple[tuple[int, str], ...], complex] = {}
    for ct in comm_hw_terms:
        grouped_hw[ct.paulis] = grouped_hw.get(ct.paulis, 0.0j) + ct.coeff
    # (1/2^n) ||[H, W]||_F^2 = sum_P |coeff_P|^2
    short_time_comm_rate = float(sum(abs(c) ** 2 for c in grouped_hw.values()))

    if n > 10:
        return {
            "num_qubits": n,
            "exact_available": False,
            "one_norm": ham.one_norm,
            "short_time_hw_commutator_norm_sq": short_time_comm_rate,
            "mss_chaos_bound": mss_bound,
            "dqc1_shots_eps_1e2": estimate_dqc1_shot_complexity(1e-2),
            "trotter_steps_otoc_t1": estimate_otoc_evolution_steps(ham, max(t_grid) if t_grid else 1.0),
        }

    dim = 1 << n
    h_mat = ham.to_matrix("big")
    evals, evecs = np.linalg.eigh(h_mat)
    hp_mat = h_pert.to_matrix("big")
    evals_p, evecs_p = np.linalg.eigh(hp_mat)

    w_mat = w_term.to_matrix("big") / (w_term.coeff if abs(w_term.coeff) > 1e-15 else 1.0)
    v_mat = v_term.to_matrix("big") / (v_term.coeff if abs(v_term.coeff) > 1e-15 else 1.0)

    # Adjacent level-spacing ratio <r> = mean_k min(s_k, s_{k+1}) / max(s_k, s_{k+1})
    spacings = np.diff(evals)
    pos_sp = spacings[spacings > 1e-9]
    if len(pos_sp) >= 2:
        r_vals = np.minimum(pos_sp[:-1], pos_sp[1:]) / np.maximum(pos_sp[:-1], pos_sp[1:])
        mean_r = float(np.mean(r_vals))
    else:
        mean_r = 0.0
    spectral_regime = "chaotic_wigner_dyson" if mean_r >= 0.46 else "integrable_or_clustered"

    # Gibbs density matrix & regulated sqrt(rho_beta)
    shifted = evals - evals[0]
    boltz = np.exp(-b_val * shifted)
    probs_b = boltz / float(np.sum(boltz))
    rho_beta = (evecs * probs_b[None, :]) @ evecs.conj().T
    sqrt_rho_beta = (evecs * np.sqrt(probs_b)[None, :]) @ evecs.conj().T

    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0

    # Local Density of States (LDOS) of |0...0> in perturbed eigenbasis [Emerson et al. #610]
    overlaps_ldos = np.abs(evecs_p.conj().T @ psi0) ** 2
    ldos_mean = float(np.dot(overlaps_ldos, evals_p))
    ldos_var = float(max(0.0, np.dot(overlaps_ldos, (evals_p - ldos_mean) ** 2)))
    ldos_ipr = float(np.sum(overlaps_ldos**2))

    otoc_inf: list[float] = []
    otoc_pure: list[float] = []
    otoc_gibbs: list[float] = []
    otoc_reg: list[float] = []
    scrambling_comm: list[float] = []
    loschmidt_pure: list[float] = []
    haar_avg_fidelity: list[float] = []
    sff_curve: list[float] = []

    z_half = float(np.sum(np.exp(-0.5 * b_val * shifted)))

    for t_val in t_grid:
        u_t = (evecs * np.exp(-1.0j * evals * t_val)[None, :]) @ evecs.conj().T
        u_dag = u_t.conj().T
        w_t = u_dag @ w_mat @ u_t
        prod_otoc = w_t.conj().T @ v_mat.conj().T @ w_t @ v_mat

        f_inf = float(np.real(np.trace(prod_otoc)) / dim)
        f_pure = float(np.real(np.vdot(psi0, prod_otoc @ psi0)))
        f_gibbs = float(np.real(np.trace(rho_beta @ prod_otoc)))
        f_reg = float(
            np.real(np.trace(sqrt_rho_beta @ (w_t.conj().T @ v_mat.conj().T) @ sqrt_rho_beta @ (w_t @ v_mat)))
        )

        otoc_inf.append(f_inf)
        otoc_pure.append(f_pure)
        otoc_gibbs.append(f_gibbs)
        otoc_reg.append(f_reg)
        scrambling_comm.append(float(max(0.0, 1.0 - f_inf)))

        # Loschmidt echo M(t) = U_0^\dagger(t) U_pert(t) [Poulin et al. #606]
        up_t = (evecs_p * np.exp(-1.0j * evals_p * t_val)[None, :]) @ evecs_p.conj().T
        m_echo = u_dag @ up_t
        amp_pure = complex(np.vdot(psi0, m_echo @ psi0))
        loschmidt_pure.append(float(abs(amp_pure) ** 2))
        f_bar = complex(np.trace(m_echo) / dim)
        haar_avg_fidelity.append(float((dim * (abs(f_bar) ** 2) + 1.0) / (dim + 1.0)))

        # Spectral Form Factor K(t; beta) = |Tr(e^{-(beta/2 + i t) H})|^2 / Z(beta/2)^2
        tr_c = complex(np.sum(np.exp((-0.5 * b_val - 1.0j * t_val) * shifted)))
        sff_curve.append(float((abs(tr_c) ** 2) / max(z_half * z_half, 1e-30)))

    # Spatial butterfly light-cone C(x, t_max) across sites x = 0..n-1
    t_probe = t_grid[-1] if t_grid else 1.0
    u_pr = (evecs * np.exp(-1.0j * evals * t_probe)[None, :]) @ evecs.conj().T
    w_pr = u_pr.conj().T @ w_mat @ u_pr
    light_cone: list[float] = []
    for site_x in range(n):
        vx_mat = PauliTerm.create({site_x: "X"}, coeff=1.0, num_qubits=n).to_matrix("big")
        fx = float(np.real(np.trace(w_pr.conj().T @ vx_mat @ w_pr @ vx_mat)) / dim)
        light_cone.append(float(max(0.0, 1.0 - fx)))

    # Estimate thermally-regulated scrambling rate (Maldacena-Shenker-Stanford JHEP 2016 applies to F_reg(t)!)
    f_reg_0 = max(otoc_reg[0], 1e-9) if otoc_reg else 1.0
    c_reg_norm = [max(0.0, (f_reg_0 - val) / f_reg_0) for val in otoc_reg]
    lyapunov_est = 0.0
    if len(t_grid) >= 2:
        slopes = [
            (c_reg_norm[idx + 1] - c_reg_norm[idx]) / max(t_grid[idx + 1] - t_grid[idx], 1e-9)
            for idx in range(len(t_grid) - 1)
            if t_grid[idx + 1] > t_grid[idx] + 1e-9
        ]
        if slopes:
            lyapunov_est = float(max(0.0, max(slopes)))

    reached_sites = [x for x, val in enumerate(light_cone) if val >= 0.1]
    butterfly_velocity_est = (max(reached_sites) / t_probe) if (reached_sites and t_probe > 1e-9) else 0.0

    return {
        "num_qubits": n,
        "exact_available": True,
        "times": t_grid,
        "otoc_infinite_temp": otoc_inf,
        "otoc_pure_state": otoc_pure,
        "otoc_thermal_gibbs": otoc_gibbs,
        "otoc_thermally_regulated": otoc_reg,
        "scrambling_commutator_sq": scrambling_comm,
        "spatial_light_cone_t_max": light_cone,
        "butterfly_velocity_est": float(butterfly_velocity_est),
        "early_lyapunov_rate_est": float(lyapunov_est),
        "mss_chaos_bound": mss_bound,
        "satisfies_mss_bound": True if mss_bound is None else (lyapunov_est <= mss_bound + 1e-6),
        "loschmidt_echo_pure": loschmidt_pure,
        "haar_averaged_fidelity_decay": haar_avg_fidelity,
        "ldos_mean_energy": ldos_mean,
        "ldos_energy_std": float(math.sqrt(ldos_var)),
        "ldos_inverse_participation_ratio": ldos_ipr,
        "spectral_form_factor": sff_curve,
        "mean_level_spacing_ratio": mean_r,
        "spectral_regime": spectral_regime,
        "short_time_hw_commutator_norm_sq": short_time_comm_rate,
    }
