"""Typed parameter/hyperparameter specifications, analytical complexity bounds,
and thermodynamic/spectral analyzers for Preparing Eigenstates and Thermal States.

Grounded in the Quantum Algorithm Zoo entry (*Preparing Eigenstates and Thermal States*)
and its 33 cited references, including:
- Aspuru-Guzik, Dutoi, Love & Head-Gordon, *Science* 309, 1704 (2005) [Zoo #102]
- Poulin & Wocjan, *PRL* 103, 220502 (2009) [Zoo #121]
- Temme, Osborne, Vollbrecht, Poulin & Verstraete, *Nature* 471, 87 (2011) [Zoo #132]
- Schön, Solano, Verstraete, Cirac & Wolf, *PRL* 95, 110503 (2005) [Zoo #323]
- Ge, Molnár & Cirac, *PRL* 116, 080503 (2016) [Zoo #325]
- Chowdhury & Somma, *QIC* 17, 41 (2017) [Zoo #307]
- Ge, Tura & Cirac, *JMP* 60, 022202 (2019) [Zoo #373]
- Berry et al., *npj Quantum Information* 4, 22 (2018) [Zoo #380]
- Poulin, Kitaev, Steiger, Hastings & Troyer, *PRL* 121, 010501 (2018) [Zoo #381]
- Ramusat & Savona, *Quantum* 5, 399 (2021) [Zoo #430]
- Gilyén, Su, Low & Wiebe, *STOC* 2019 (QSVT) [Zoo #433]
- Chen, Kastoryano, Brandão & Gilyén (2023, *Nature* 2025) [Zoo #457, #500, #619]
- Chen, Dalzell, Berta, Brandão & Tropp, *PRX* 14, 011014 (2024) [Zoo #463]
- Holmes, Muraleedharan, Somma, Subaşı & Şahinoğlu, *Quantum* 6, 825 (2022) [Zoo #491]
- Jiang & Irani (2024/2026) [Zoo #502]
- Motta et al., *Nature Physics* 16, 205 (2020) (QITE) [Zoo #533]
- Chen, Huang, Preskill & Zhou, *Nature Physics* 21, 654 (2025) (Thermal Gradient Descent) [Zoo #594]
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal
import numpy as np
import scipy.special
import sympy as sp

from tqg.core.operators import PauliHamiltonian

StateType = Literal[
    "ground_state",
    "eigenstate",
    "excited_state",
    "low_energy",
    "thermal",
    "gibbs",
    "steady_state",
]

EigenThermalMethod = Literal[
    "auto",
    "qsvt_chebyshev",
    "qite",
    "adiabatic",
    "qpe_projection",
    "lcu_time_filter",
    "oft_gibbs_sampler",
    "thermal_gradient_descent",
    "mps_sequential",
    "variational_free_energy",
    "exact_state",
]

ThermalRepresentation = Literal["mixed", "purified"]
AdiabaticSchedule = Literal["linear", "cubic", "quintic", "sinusoidal"]


@dataclass
class EigenThermalParams:
    """Mathematical problem inputs for Preparing Eigenstates and Thermal States."""

    hamiltonian: Any
    state_type: StateType = "ground_state"
    beta: float | sp.Basic = 1.0
    eigenstate_index: int = 0
    target_energy: float | None = None
    spectral_gap: float | None = None
    initial_hamiltonian: Any = None
    jump_operators: list[Any] | None = None
    thermal_representation: ThermalRepresentation = "mixed"
    trial_state: Any = "auto"
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None
    initial_state: Any = None
    observables: list[Any] | None = None

    @property
    def is_thermal(self) -> bool:
        return self.state_type in ("thermal", "gibbs")

    @property
    def is_steady_state(self) -> bool:
        return self.state_type == "steady_state"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EigenThermalParams:
        if "hamiltonian" not in data:
            raise ValueError("EigenThermalParams requires 'hamiltonian' in parameters.")

        raw_st = str(data.get("state_type", "ground_state")).lower().strip()
        st_aliases = {
            "ground": "ground_state",
            "gs": "ground_state",
            "excited": "excited_state",
            "gibbs_state": "thermal",
            "thermal_state": "thermal",
            "equilibrium": "steady_state",
        }
        state_type = st_aliases.get(raw_st, raw_st)
        valid_st = {
            "ground_state",
            "eigenstate",
            "excited_state",
            "low_energy",
            "thermal",
            "gibbs",
            "steady_state",
        }
        if state_type not in valid_st:
            raise ValueError(f"Unknown state_type '{raw_st}'. Valid: {sorted(valid_st)}")

        if "beta" in data and data["beta"] is not None:
            raw_b = data["beta"]
        elif "temperature" in data and data["temperature"] is not None:
            temp = float(data["temperature"])
            if temp < 0:
                raise ValueError(f"temperature must be >= 0, got {temp}.")
            raw_b = 1e6 if temp == 0.0 else (1.0 / temp)
        else:
            raw_b = 1.0

        if isinstance(raw_b, (int, float)):
            beta_val: float | sp.Basic = float(raw_b)
        elif isinstance(raw_b, str):
            expr = sp.sympify(raw_b)
            beta_val = float(expr.evalf()) if not expr.free_symbols else expr
        elif isinstance(raw_b, sp.Basic):
            beta_val = float(raw_b.evalf()) if not raw_b.free_symbols else raw_b
        else:
            beta_val = float(raw_b)

        if isinstance(beta_val, float) and beta_val < 0.0:
            raise ValueError(f"Inverse temperature beta must be >= 0, got {beta_val}.")

        eig_idx = int(data.get("eigenstate_index", 1 if state_type == "excited_state" else 0))
        if eig_idx < 0:
            raise ValueError(f"eigenstate_index must be >= 0, got {eig_idx}.")

        therm_rep = str(data.get("thermal_representation", "mixed")).lower().strip()
        if therm_rep not in ("mixed", "purified"):
            raise ValueError(f"thermal_representation must be 'mixed' or 'purified', got '{therm_rep}'.")

        return cls(
            hamiltonian=data["hamiltonian"],
            state_type=state_type,  # type: ignore[arg-type]
            beta=beta_val,
            eigenstate_index=eig_idx,
            target_energy=float(data["target_energy"]) if data.get("target_energy") is not None else None,
            spectral_gap=float(data["spectral_gap"]) if data.get("spectral_gap") is not None else None,
            initial_hamiltonian=data.get("initial_hamiltonian"),
            jump_operators=data.get("jump_operators"),
            thermal_representation=therm_rep,  # type: ignore[arg-type]
            trial_state=data.get("trial_state", "auto"),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
            initial_state=data.get("initial_state"),
            observables=data.get("observables"),
        )


@dataclass
class EigenThermalHyperparams:
    """Algorithmic synthesis and tuning hyperparameters for Preparing Eigenstates and Thermal States."""

    method: EigenThermalMethod = "auto"
    error_budget: float = 1e-3
    polynomial_degree: int | None = None
    qite_steps: int | None = None
    qite_total_tau: float | None = None
    qite_domain_size: int | None = None
    qite_regularization: float = 1e-4
    adiabatic_steps: int | None = None
    adiabatic_time: float | None = None
    adiabatic_schedule: AdiabaticSchedule = "cubic"
    suzuki_order: int = 2
    qpe_ancillas: int | None = None
    hamiltonian_sim_method: str = "commuting_trotter"
    lcu_grid_points: int | None = None
    oft_steps: int | None = None
    oft_step_size: float = 0.35
    oft_freq_points: int = 17
    mps_bond_dim: int | None = None
    variational_layers: int = 3
    variational_maxiter: int = 160
    symbolic_parameters: bool = False
    prep_strategy: Literal["householder", "mottonen"] = "householder"
    select_strategy: Literal["multiplexed", "unary_iteration"] = "multiplexed"
    allow_ancillas: bool = True
    compute_exact_reference: bool = True
    random_seed: int = 42

    def validate(self) -> None:
        valid_methods = {
            "auto",
            "qsvt_chebyshev",
            "qite",
            "adiabatic",
            "qpe_projection",
            "lcu_time_filter",
            "oft_gibbs_sampler",
            "thermal_gradient_descent",
            "mps_sequential",
            "variational_free_energy",
            "exact_state",
        }
        if self.method not in valid_methods:
            raise ValueError(f"Unknown method '{self.method}'. Valid: {sorted(valid_methods)}")
        if self.error_budget <= 0:
            raise ValueError(f"error_budget must be > 0, got {self.error_budget}.")
        if self.adiabatic_schedule not in ("linear", "cubic", "quintic", "sinusoidal"):
            raise ValueError(f"Invalid adiabatic_schedule '{self.adiabatic_schedule}'.")
        if self.variational_layers < 1:
            raise ValueError("variational_layers must be >= 1.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EigenThermalHyperparams:
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known}
        hp = cls(**filtered)
        hp.validate()
        return hp


def estimate_gibbs_bessel_degree(
    tau: float,
    error_budget: float,
    max_degree: int = 40,
) -> int:
    """Smallest Chebyshev-Bessel truncation degree $d$ such that
    $2 \\sum_{k=d+1}^\\infty e^{-\\tau} I_k(\\tau) \\le \\epsilon$ (Chowdhury & Somma [307]; Gilyén et al. [433]).
    """
    x = abs(float(tau))
    if x < 1e-14:
        return 1
    for d in range(1, max_degree + 1):
        tail = 2.0 * sum(float(scipy.special.ive(k, x)) for k in range(d + 1, d + 50))
        if tail <= error_budget:
            return d
    return max_degree


def estimate_qsvt_filter_degree(
    alpha: float,
    spectral_gap: float,
    error_budget: float,
    max_degree: int = 36,
) -> int:
    """Analytical Chebyshev spectral filter degree $d = \\lceil \\frac{\\alpha}{\\Delta} \\ln(2/\\epsilon) \\rceil$
    per Gilyén, Su, Low & Wiebe [433] and Lin & Tong (2020).
    """
    gap = max(float(spectral_gap), 1e-3)
    norm_a = max(float(alpha), 1e-9)
    raw = math.ceil((norm_a / gap) * math.log(max(2.0, 2.0 / error_budget)))
    return max(2, min(int(raw), max_degree))


def estimate_adiabatic_steps(
    ham: PauliHamiltonian,
    spectral_gap: float = 0.5,
    error_budget: float = 1e-3,
    schedule: str = "cubic",
    max_steps: int = 200,
) -> tuple[float, int]:
    """Estimate total adiabatic evolution time $T$ and Strang midpoint discretization slices $N$."""
    lam = max(ham.non_identity_one_norm, 0.5)
    gap = max(float(spectral_gap), 0.15)
    if schedule in ("cubic", "quintic", "sinusoidal"):
        # Boundary-smooth schedules suppress endpoint diabatic error exponentially (Ge-Molnár-Cirac [325])
        t_total = max(2.5, (1.8 * lam / (gap * gap)) * math.log(max(2.0, 1.0 / math.sqrt(error_budget))))
    else:
        t_total = max(3.5, (2.5 * lam / (gap * gap)) / max(0.05, math.sqrt(error_budget)))
    t_total = min(t_total, 40.0)
    steps = max(6, min(max_steps, int(math.ceil(t_total * lam / math.sqrt(max(error_budget, 1e-4))))))
    return float(t_total), int(steps)


def estimate_qpe_ancillas(
    spectral_span: float,
    spectral_gap: float,
    error_budget: float,
    max_ancillas: int = 8,
) -> int:
    """Estimate QPE phase register width $m_{\\text{pe}}$ needed to resolve ``spectral_gap`` cleanly."""
    span = max(float(spectral_span), 1e-6)
    res = max(min(float(spectral_gap) * 0.45, span * 0.25), span * max(error_budget, 1e-3))
    m = int(math.ceil(math.log2(max(2.0, span / max(res, 1e-6))))) + 1
    return max(3, min(m, max_ancillas))


def estimate_oft_gibbs_steps(
    ham: PauliHamiltonian,
    beta: float,
    error_budget: float,
    step_size: float = 0.35,
    max_steps: int = 80,
) -> int:
    """Estimate KMS Lindbladian / Thermal Gradient Descent mixing steps (Chen et al. [457, 500, 594])."""
    n = ham.num_qubits
    relax_time = max(2.0, float(n) * (1.0 + 0.6 * min(float(beta), 8.0)) * math.log(max(2.0, 1.0 / error_budget)))
    steps = int(math.ceil(relax_time / max(step_size, 0.05)))
    return max(6, min(steps, max_steps))


def analyze_spectrum_and_thermodynamics(
    hamiltonian: Any,
    *,
    beta: float = 1.0,
    endianness: str = "big",
) -> dict[str, Any]:
    """Compute spectral and canonical Gibbs thermodynamic properties of ``hamiltonian``.

    For $n \\le 10$ qubits, evaluates exact eigenvalues, spectral gap $\\Delta$, partition function
    $Z(\\beta)$, Helmholtz free energy $F(\\beta)$, internal energy $U(\\beta) = \\langle H \\rangle_\\beta$,
    von Neumann entropy $S(\\beta)$, heat capacity $C_V(\\beta)$, and thermal purity $\\mathrm{Tr}(\\rho_\\beta^2)$.
    For $n > 10$ qubits, returns analytical 1-norm and high-temperature expansion bounds without allocating
    $2^n \\times 2^n$ matrices.
    """
    ham = PauliHamiltonian.from_any(hamiltonian, endianness=endianness)
    n = ham.num_qubits
    b = float(beta)
    if n > 10:
        tr_h2_over_d = sum(abs(t.coeff) ** 2 for t in ham.terms)
        id_c = sum(float(t.coeff.real) for t in ham.terms if not t.paulis)
        var_h = max(0.0, tr_h2_over_d - id_c * id_c)
        return {
            "num_qubits": n,
            "exact_available": False,
            "one_norm": ham.one_norm,
            "beta": b,
            "high_temp_internal_energy_approx": float(id_c - b * var_h),
            "high_temp_free_energy_approx": float(id_c - math.log(2.0) * n / max(b, 1e-12) - 0.5 * b * var_h),
        }

    h_mat = ham.to_matrix(endianness=endianness)
    evals = np.linalg.eigvalsh(h_mat)
    e0 = float(evals[0])
    # Distinct gap above ground-state eigenspace
    above = [float(ev) for ev in evals if ev > e0 + 1e-9]
    gap = (above[0] - e0) if above else 0.0
    degeneracy = int(np.sum(np.abs(evals - e0) <= 1e-9))

    shifted = evals - e0
    boltz = np.exp(-b * shifted)
    z_shifted = float(np.sum(boltz))
    probs = boltz / z_shifted
    log_z = -b * e0 + math.log(z_shifted)
    z_val = float(math.exp(min(log_z, 700.0)))

    u_beta = float(np.dot(probs, evals))
    u2_beta = float(np.dot(probs, evals * evals))
    nz = probs > 1e-300
    entropy = float(-np.sum(probs[nz] * np.log(probs[nz])))
    free_energy = float(-log_z / b) if b > 1e-15 else float(np.mean(evals))
    heat_capacity = float((b * b) * max(0.0, u2_beta - u_beta * u_beta))
    purity = float(np.sum(probs * probs))

    return {
        "num_qubits": n,
        "exact_available": True,
        "ground_energy": e0,
        "ground_state_degeneracy": degeneracy,
        "first_excited_energy": above[0] if above else e0,
        "max_energy": float(evals[-1]),
        "spectral_gap": float(gap),
        "eigenvalues": [float(v) for v in evals[: min(16, len(evals))]],
        "beta": b,
        "partition_function": z_val,
        "log_partition_function": float(log_z),
        "helmholtz_free_energy": free_energy,
        "internal_energy": u_beta,
        "von_neumann_entropy": entropy,
        "heat_capacity": heat_capacity,
        "thermal_purity": purity,
    }
