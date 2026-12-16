"""Typed parameter/hyperparameter specifications and analytical complexity bounds
for Simulating Quantum Hamiltonian Dynamics.

Synthesizes error-bound formulas from:
- Lloyd (1996), Somma (2016) [293], Childs & Su (2019) [479], Childs et al. (2021):
  Commutator-aware product formula step sizing.
- Campbell (2019): qDRIFT randomized compiler sample count $N = \\lceil 2 \\lambda^2 t^2 / \\epsilon \\rceil$.
- Berry, Childs, Cleve, Kothari & Somma (2015) [244]: Truncated Taylor LCU degree $K$.
- Low & Chuang (2017, 2019) [294, 382] & Motlagh & Wiebe (2024) GQSP: Jacobi-Anger Bessel degree $d$.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal
import scipy.special
import sympy as sp

from tqg.core.operators import PauliHamiltonian

SimulationMethod = Literal[
    "auto",
    "lie_trotter",
    "suzuki_trotter",
    "commuting_trotter",
    "qdrift",
    "lcu_taylor",
    "qubitization_qsp",
    "gqsp",
    "interaction_picture",
    "time_dependent",
    "exact_matrix",
]


@dataclass
class HamiltonianSimulationParams:
    """Mathematical problem inputs for Simulating Quantum Hamiltonian Dynamics."""

    hamiltonian: Any
    evolution_time: float | sp.Basic = 1.0
    t_initial: float = 0.0
    interaction_hamiltonian: Any = None
    inverse: bool = False
    num_ctrl_qubits: int = 0
    ctrl_state: str | int | None = None
    initial_state: Any = None
    embed_initial_state: bool = False
    observables: list[Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HamiltonianSimulationParams:
        if "hamiltonian" not in data:
            raise ValueError("HamiltonianSimulationParams requires 'hamiltonian' in parameters.")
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
        return cls(
            hamiltonian=data["hamiltonian"],
            evolution_time=evol_t,
            t_initial=float(data.get("t_initial", 0.0)),
            interaction_hamiltonian=data.get("interaction_hamiltonian"),
            inverse=bool(data.get("inverse", False)),
            num_ctrl_qubits=int(data.get("num_ctrl_qubits", 0)),
            ctrl_state=data.get("ctrl_state"),
            initial_state=data.get("initial_state"),
            embed_initial_state=bool(data.get("embed_initial_state", False)),
            observables=data.get("observables"),
        )


@dataclass
class HamiltonianSimulationHyperparams:
    """Algorithmic method, precision, and synthesis tuning knobs."""

    method: SimulationMethod = "suzuki_trotter"
    trotter_steps: int | None = None
    suzuki_order: int = 2
    error_budget: float = 1e-3
    term_ordering: str = "commuting_groups"
    cx_structure: Literal["chain", "fountain"] = "chain"
    qdrift_samples: int | None = None
    qdrift_ensemble_size: int = 1
    taylor_order: int | None = None
    taylor_segments: int = 1
    jacobi_anger_degree: int | None = None
    prep_strategy: Literal["householder", "mottonen"] = "householder"
    select_strategy: Literal["multiplexed", "unary_iteration"] = "multiplexed"
    interaction_frame_steps: int | None = None
    time_dependent_quadrature: Literal["midpoint", "left_riemann", "gauss_legendre_2"] = "midpoint"
    allow_ancillas: bool = True
    compute_exact_reference: bool = True
    random_seed: int = 42

    def validate(self) -> None:
        valid_methods = {
            "auto",
            "lie_trotter",
            "suzuki_trotter",
            "commuting_trotter",
            "qdrift",
            "lcu_taylor",
            "qubitization_qsp",
            "gqsp",
            "interaction_picture",
            "time_dependent",
            "exact_matrix",
        }
        if self.method not in valid_methods:
            raise ValueError(f"Unknown simulation method '{self.method}'. Valid: {sorted(valid_methods)}")
        if self.method in ("suzuki_trotter", "commuting_trotter"):
            if self.suzuki_order != 1 and (self.suzuki_order < 2 or self.suzuki_order % 2 != 0):
                raise ValueError(
                    f"suzuki_order must be 1 or a positive even integer (2, 4, 6, ...), got {self.suzuki_order}."
                )
        if self.error_budget <= 0:
            raise ValueError(f"error_budget must be > 0, got {self.error_budget}.")
        if self.cx_structure not in ("chain", "fountain"):
            raise ValueError(f"cx_structure must be 'chain' or 'fountain', got '{self.cx_structure}'.")
        if self.qdrift_ensemble_size < 1:
            raise ValueError("qdrift_ensemble_size must be >= 1.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HamiltonianSimulationHyperparams:
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known}
        hp = cls(**filtered)
        hp.validate()
        return hp


def estimate_trotter_steps(
    ham: PauliHamiltonian,
    time: float,
    order: int,
    error_budget: float,
    max_steps: int = 500,
) -> int:
    """Estimate number of Trotter slices $r$ from commutator/1-norm analytical bounds."""
    t_abs = abs(time)
    if t_abs < 1e-14 or len(ham.terms) <= 1:
        return 1
    alpha_comm = ham.commutator_bound_alpha()
    if alpha_comm < 1e-14:
        # All terms pairwise commute -> 1 step is already exact!
        return 1
    if order == 1:
        # ||e^{-iHt} - S_1(t/r)^r|| <= alpha_comm * t^2 / r
        r = math.ceil((alpha_comm * (t_abs**2)) / error_budget)
    else:
        # Commutator-aware p-th order Suzuki-Trotter bound (Childs et al., PRX 11, 011020):
        # scales linearly with alpha_comm * (lambda * |t|)^{p-1} * t^2 / ((p + 1) * r^p),
        # vanishing automatically when all terms commute and avoiding loose 1-norm over-slicing.
        p = int(order)
        lam = max(ham.non_identity_one_norm, 1e-12)
        stage_factor = 5.0 ** max(0, p // 2 - 1)
        num = stage_factor * alpha_comm * ((lam * t_abs) ** (p - 1)) * (t_abs**2) / (p + 1.0)
        r = math.ceil((num / error_budget) ** (1.0 / p))
    return max(1, min(int(r), max_steps))


def estimate_qdrift_samples(
    ham: PauliHamiltonian,
    time: float,
    error_budget: float,
    max_samples: int = 2000,
) -> int:
    """Campbell (2019) diamond-norm bound: $N = \\lceil 2 \\lambda^2 t^2 / \\epsilon \\rceil$."""
    lam = ham.non_identity_one_norm
    t_abs = abs(time)
    if lam * t_abs < 1e-14:
        return 1
    n = math.ceil(2.0 * (lam**2) * (t_abs**2) / error_budget)
    return max(1, min(int(n), max_samples))


def estimate_taylor_order(norm_time: float, error_budget: float, max_order: int = 12) -> int:
    """Smallest truncation order $K$ such that $\\sum_{k=K+1}^\\infty \\frac{(\\alpha |t|)^k}{k!} \\le \\epsilon$."""
    x = abs(norm_time)
    if x < 1e-14:
        return 1
    for k in range(1, max_order + 1):
        # Remainder bound: (x^{k+1} / (k+1)!) * exp(x)
        rem = (x ** (k + 1)) / math.factorial(k + 1) * math.exp(x)
        if rem <= error_budget:
            return k
    return max_order


def estimate_jacobi_anger_degree(tau: float, error_budget: float, max_degree: int = 31) -> int:
    """Smallest Chebyshev degree $d$ such that $2 \\sum_{k=d+1}^\\infty |J_k(\\tau)| \\le \\epsilon$."""
    x = abs(tau)
    if x < 1e-14:
        return 1
    for d in range(1, max_degree + 1):
        tail = 2.0 * sum(abs(float(scipy.special.jv(k, x))) for k in range(d + 1, d + 40))
        if tail <= error_budget:
            return d
    return max_degree
