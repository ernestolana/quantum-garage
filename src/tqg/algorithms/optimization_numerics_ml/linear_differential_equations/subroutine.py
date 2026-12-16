"""Language-dispatching QuantumSubroutine node for *Solving Linear Differential Equations*
(`solving_linear_differential_equations` / `linear_differential_equations`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.cirq_impl import (
    compile_cirq_linear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.pennylane_impl import (
    compile_pennylane_linear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.qiskit_impl import (
    compile_qiskit_linear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.qrisp_impl import (
    compile_qrisp_linear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
    ALGO_SLUG,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class LinearDifferentialEquations(QuantumSubroutine):
    """Reusable subroutine implementing *Solving Linear Differential Equations* from the
    Quantum Algorithm Zoo (`solving_linear_differential_equations` / `linear_differential_equations`).

    Supports quantum state preparation $|x(T)\\rangle \\propto \\mathbf{x}(T)$, expectation values
    $\\langle x(T)|M|x(T)\\rangle$, bilinear overlaps $\\langle c, \\mathbf{x}(T)\\rangle$, coupled
    classical oscillator dynamics, wave/elliptic/heat PDEs, and $\\mathsf{DQC1}$ propagator traces:
    - **Berry Multi-Step Finite-Difference History-State QLSA** (`[Zoo #156, #104]`) and
      **Berry–Childs–Ostrander–Wang Truncated Taylor-Series QLSA** (`[Zoo #410]`).
    - **Low & Su Quantum Eigenvalue Processing (QEP) & Cauchy–Fourier LCHS** (`[Zoo #459]`) and
      **Quantum Time-Marching Block-Encodings** without history clock ancillas.
    - **Babbush et al. Coupled Classical Harmonic Oscillators** (`[Zoo #440]`) &
      **Costa–Jordan–Ostrander Hyperbolic Wave Equation** (`[Zoo #369, #245]`).
    - **Childs–Liu–Ostrander Spectral/Chebyshev PDEs** (`[Zoo #416, #442]`), **Clader &
      Montanaro–Pallister Preconditioned FEM** (`[Zoo #249, #296, #412, #413, #414]`),
      **Compressed Free-Fermion / Bosonic / Shadow ODEs** (`[Zoo #415, #512, #513, #514]`),
      and **Linden–Montanaro–Shao $\\mathsf{DQC1}$ Propagator Traces** (`[Zoo #446]`).
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_linear_differential_equations,
        "cirq": compile_cirq_linear_differential_equations,
        "pennylane": compile_pennylane_linear_differential_equations,
        "qrisp": compile_qrisp_linear_differential_equations,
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


SolvingLinearDifferentialEquations = LinearDifferentialEquations

ZooRegistry.register_subroutine(
    LinearDifferentialEquations.algorithm_slug,
    LinearDifferentialEquations,
)
