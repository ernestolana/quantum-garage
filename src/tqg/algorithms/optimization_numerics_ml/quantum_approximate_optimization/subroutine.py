r"""Language-dispatching QuantumSubroutine node for *Quantum Approximate Optimization*
(`quantum_approximate_optimization`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.cirq_impl import (
    compile_cirq_quantum_approximate_optimization,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.pennylane_impl import (
    compile_pennylane_quantum_approximate_optimization,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.qiskit_impl import (
    compile_qiskit_quantum_approximate_optimization,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.qrisp_impl import (
    compile_qrisp_quantum_approximate_optimization,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class QuantumApproximateOptimization(QuantumSubroutine):
    r"""Reusable subroutine implementing *Quantum Approximate Optimization* from the Quantum
    Algorithm Zoo (`quantum_approximate_optimization` / `qaoa`).

    Spans all 11 synthesis strategies across the Zoo entry and QAOA literature:
    - **Farhi–Goldstone–Gutmann Standard QAOA** `[Zoo #242]` & **Bounded-Occurrence `Max-E3LIN2`**
      parity-gadget QAOA `[Zoo #243, #260, #300]`.
    - **Shaydulin et al. `LABS` Quartic Sidelobe QAOA** `[Zoo #451]` & **Boulebnane–Montanaro
      Boolean $k$-SAT QAOA** `[Zoo #476]` + **Coherent Grover Minimum/Maximum Finding** `[Zoo #18]`.
    - **Basso et al. & Farhi–Gutmann–Ranard–Villalonga Universal High-Girth Tree Fixed-Angle QAOA**
      `[Zoo #452, #531]` & **Boulebnane et al. Spin-Boson Sherrington–Kirkpatrick 1-Factorization QAOA**
      `[Zoo #532]`.
    - **Wecker–Hastings–Troyer Pre-Annealed Ramp QAOA** `[Zoo #301]`, **Pontryagin Bang-Bang
      Warm-Start Relaxation QAOA** `[Zoo #314]`, **Hamming-Conserving Dicke-$XY$ QAOA**, and
      **2-Qubit Zero-Toffoli Expectation Interferometers**.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_quantum_approximate_optimization,
        "cirq": compile_cirq_quantum_approximate_optimization,
        "pennylane": compile_pennylane_quantum_approximate_optimization,
        "qrisp": compile_qrisp_quantum_approximate_optimization,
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
    QuantumApproximateOptimization.algorithm_slug,
    QuantumApproximateOptimization,
)
