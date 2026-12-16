"""Language-dispatching QuantumSubroutine node for *Solving Nonlinear Differential Equations*
(`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.cirq_impl import (
    compile_cirq_nonlinear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.pennylane_impl import (
    compile_pennylane_nonlinear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.qiskit_impl import (
    compile_qiskit_nonlinear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.qrisp_impl import (
    compile_qrisp_nonlinear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
    ALGO_SLUG,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class NonlinearDifferentialEquations(QuantumSubroutine):
    """Reusable subroutine implementing *Solving Nonlinear Differential Equations* from the
    Quantum Algorithm Zoo (`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`).

    Supports quantum state preparation $|u(T)\\rangle \\propto \\mathbf{u}(T)$, observables
    $\\langle u(T)|M|u(T)\\rangle$, bilinear overlaps $\\langle \\mathbf{c}, \\mathbf{u}(T)\\rangle$,
    Gross–Pitaevskii / NLSE mean-field partial traces, Vlasov–Poisson plasma dynamics, SDE MLMC &
    turbulent PDF Quantum Amplitude Estimation, Black–Scholes Garman ITE, and $\\mathsf{DQC1}$ traces:
    - **Liu et al. Carleman Linearization + Euler QLSA** (`[Zoo #426, #104]`) and **Krovi Log-Norm
      Carleman Truncated-Taylor QLSA** (`[Zoo #441, #410]`).
    - **Liu–An–Fang–Wang–Low–Jordan Reaction–Diffusion Carleman LCHS** (`[Zoo #434]`) and
      **Leyton & Osborne Forward-Euler Polynomial Amplitude Tree** (`[Zoo #411]`).
    - **Lloyd et al. Gross–Pitaevskii / NLSE BBGKY Mean-Field Solver** (`[Zoo #427]`) and
      **Engel–Smith–Parker Similarity-Hermitianized Vlasov–Poisson Plasma Algorithm** (`[Zoo #417]`).
    - **An et al. / Rebentrost / Kaneko / Bouland SDE MLMC QAE** (`[Zoo #443, #447, #448, #450]`),
      **Xu–Daley–Givi–Somma Turbulent Mixing PDF QAE** (`[Zoo #444, #445]`), and
      **Gonzalez-Conde et al. Black–Scholes Garman Imaginary-Time Schrödinger Evolution** (`[Zoo #449]`).
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_nonlinear_differential_equations,
        "cirq": compile_cirq_nonlinear_differential_equations,
        "pennylane": compile_pennylane_nonlinear_differential_equations,
        "qrisp": compile_qrisp_nonlinear_differential_equations,
    }

    @classmethod
    def register_engine(
        cls,
        language: str,
        compiler_fn: Callable[[TQGConfig], CompiledSubroutine],
    ) -> None:
        """Register a native implementation engine for an additional quantum SDK."""
        cls._engines[language.lower().strip()] = compiler_fn

    @classmethod
    def available_engines(cls) -> list[str]:
        return sorted(cls._engines.keys())

    def compile(self, config: TQGConfig | None = None) -> CompiledSubroutine:
        cfg = config or self.config
        cfg.validate()
        src = cfg.language.source_language.lower().strip()
        if src == "auto":
            target = cfg.language.target_language.lower().strip()
            if (
                cfg.compilation.compilation_mode != "resource_only"
                and target in ("cirq", "cirq_gate")
                and importlib.util.find_spec("cirq")
            ):
                src = "cirq"
            elif cfg.compilation.compilation_mode != "resource_only" and target == "pennylane":
                src = "pennylane"
            elif cfg.compilation.compilation_mode != "resource_only" and target == "qrisp":
                src = "qrisp"
            else:
                src = "qiskit"
        if src not in self._engines:
            raise NotImplementedError(
                f"Native source_language='{src}' engine is not registered for '{self.algorithm_slug}'. "
                f"Available native engines: {self.available_engines()}."
            )
        return self._engines[src](cfg)


SolvingNonlinearDifferentialEquations = NonlinearDifferentialEquations

ZooRegistry.register_subroutine(
    NonlinearDifferentialEquations.algorithm_slug,
    NonlinearDifferentialEquations,
)
