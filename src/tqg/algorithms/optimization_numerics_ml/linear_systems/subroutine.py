"""Language-dispatching QuantumSubroutine node for *Linear Systems* (`linear_systems`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.linear_systems.cirq_impl import (
    compile_cirq_linear_systems,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.pennylane_impl import (
    compile_pennylane_linear_systems,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.qiskit_impl import (
    compile_qiskit_linear_systems,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.qrisp_impl import (
    compile_qrisp_linear_systems,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class LinearSystems(QuantumSubroutine):
    """Reusable subroutine implementing *Linear Systems* from the Quantum Algorithm Zoo
    (`linear_systems`).

    Supports quantum state preparation, expectation-value estimation, Moore–Penrose
    pseudoinversion, and exact mathematical verification across all paradigms in the
    Zoo entry:
    - **Harrow–Hassidim–Lloyd (HHL) Sparse Matrix Inversion** preparing
      $|x\\rangle = f(A)|b\\rangle / \\|f(A)|b\\rangle\\|_2$ with signed two's-complement QPE and
      clean inverse-QPE clock uncomputation [HHL09 `[Zoo #104]`].
    - **Variable-Time Amplitude Amplification (VTAA)** reducing condition-number scaling
      to $\\mathcal{O}(\\kappa \\log^3 \\kappa \\log N)$ [Ambainis 2012 `[Zoo #138]`].
    - **Exponentially Improved Precision via Chebyshev LCU & Quantum Singular Value
      Transformation (QSVT)** achieving $\\mathcal{O}(s \\kappa \\log(\\kappa/\\epsilon))$ and
      Moore–Penrose pseudoinverses $A^+ \\mathbf{b}$ on singular & rectangular systems
      [CKS17 `[Zoo #263]`; GSLW19 `[Zoo #433]`; WBL12 `[Zoo #169]`].
    - **Optimal $\\mathcal{O}(\\kappa \\log(1/\\epsilon))$ Discrete-Adiabatic Solver**
      evolving along the anticommuting projected nullspace Hamiltonian $H(s)$
      [Costa, An, Sanders, Su, Babbush & Berry 2022 `[Zoo #494]`].
    - **Clader–Jacobs–Sprouse SPAI Preconditioning `[Zoo #249]`, Wossnig–Zhao–Prakash
      Dense Frobenius QSVE `[Zoo #309, #402]`, Circulant/Toeplitz QFT & Zero-Toffoli
      Walsh–Hadamard Solvers `[Zoo #297]`, and Ta-Shma / Fefferman–Lin Quantum Logspace
      ($\\mathsf{BQL}$) Traces `[Zoo #220, #279]`**.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_linear_systems,
        "cirq": compile_cirq_linear_systems,
        "pennylane": compile_pennylane_linear_systems,
        "qrisp": compile_qrisp_linear_systems,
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


QuantumLinearSystems = LinearSystems

ZooRegistry.register_subroutine(
    LinearSystems.algorithm_slug,
    LinearSystems,
)
