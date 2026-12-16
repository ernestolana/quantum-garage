r"""Language-dispatching QuantumSubroutine node for *Adiabatic Algorithms*
(`adiabatic_algorithms`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.cirq_impl import (
    compile_cirq_adiabatic_algorithms,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.pennylane_impl import (
    compile_pennylane_adiabatic_algorithms,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.qiskit_impl import (
    compile_qiskit_adiabatic_algorithms,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.qrisp_impl import (
    compile_qrisp_adiabatic_algorithms,
)
from tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class AdiabaticAlgorithms(QuantumSubroutine):
    r"""Reusable subroutine implementing *Adiabatic Algorithms* from the Quantum Algorithm Zoo
    (`adiabatic_algorithms` / `quantum_annealing` / `quantum_hamiltonian_descent`).

    Spans all 11 synthesis strategies across the Zoo entry and its 34 cited references:
    - **Farhi–Goldstone–Gutmann–Sipser Stoquastic AQC** `[Zoo #96, #185, #186, #198, #199, #509]`
      & **Elgart–Hagedorn $\widetilde{\mathcal{O}}(1/\gamma_{\min}^2)$ Smooth Switching** `[Zoo #247]`.
    - **Roland & Cerf $\mathcal{O}(\sqrt{N})$ Local Adiabatic Search** `[Zoo #98, #190]` &
      **Somma–Boixo $\sqrt{\gamma}$ Spectral Gap Amplification** `[Zoo #184, #85]`.
    - **Leng–Hickman–Li–Wu / Leng–Zheng–Wu Split-Operator Quantum Hamiltonian Descent (`QHD`)**
      `[Zoo #529, #530]` for continuous nonconvex optimization.
    - **Non-Stoquastic $+XX$ Path-Change Catalysts** `[Zoo #182, #189, #183, #429]`,
      **Aharonov et al. $\mathsf{BQP}$-Complete Feynman-Clock History AQC** `[Zoo #97]`, &
      **Yan–Sinitsyn Nonadiabatic Quenches** `[Zoo #508]`.
    - **Costa et al. & An–Lin Optimal Discrete-Adiabatic Linear Solvers** `[Zoo #494, #517]`,
      **Garnerone–Zanardi–Lidar Adiabatic PageRank** `[Zoo #176]`, **`QBoost` Machine Learning**
      `[Zoo #192, #195]`, **Ramsey / Graph Isomorphism** `[Zoo #193, #194]`, and **Hadamard Matrices**
      `[Zoo #406]`.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_adiabatic_algorithms,
        "cirq": compile_cirq_adiabatic_algorithms,
        "pennylane": compile_pennylane_adiabatic_algorithms,
        "qrisp": compile_qrisp_adiabatic_algorithms,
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


ZooRegistry.register_subroutine(
    AdiabaticAlgorithms.algorithm_slug,
    AdiabaticAlgorithms,
)
