"""Language-dispatching QuantumSubroutine node for *Estimating Determinants and Other Spectral Sums*
(`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.spectral_sums.cirq_impl import (
    compile_cirq_spectral_sums,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.pennylane_impl import (
    compile_pennylane_spectral_sums,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.qiskit_impl import (
    compile_qiskit_spectral_sums,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.qrisp_impl import (
    compile_qrisp_spectral_sums,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class SpectralSums(QuantumSubroutine):
    """Reusable subroutine implementing *Estimating Determinants and Other Spectral Sums*
    from the Quantum Algorithm Zoo (`estimating_determinants_and_other_spectral_sums` /
    `spectral_sums`).

    Supports quantum spectral-sum estimation $\\mathrm{Tr}(f(A)) = \\sum_{j=1}^N f(\\lambda_j)$
    across log-determinants $\\ln \\det(A)$, inverse traces $\\mathrm{Tr}(A^{-1})$, Von Neumann
    entropies $H_{\\mathrm{vN}}(\\rho)$, Schatten $p$-norms $\\|A\\|_p$, thermal partition traces
    $\\mathrm{Tr}(e^{-\\beta A})$, Kirchhoff graph spanning-tree counts $\\tau(G)$, and triangle
    counts $\\Delta(G) = \\frac{1}{6}\\mathrm{Tr}(A_G^3)$:
    - **Giovannetti, Lloyd & Maccone Quantum Spectral Sampling QPE** (`[Zoo #528]`, `arXiv:2504.11049`).
    - **Luongo & Shao QSVT Chebyshev Block-Encoding & Purified QAE** (`[Zoo #527, #433, #18]`,
      *AAAI* 2026 / `arXiv:2011.06475`).
    - **Mercator Power-Series LCU, Schwinger–Frullani Heat-Kernel Integrators, Jordan–Wielandt
      Singular-Value Dilations, $\\mathsf{DQC1}$ Purified Traces, and Walsh–Hadamard / Circulant
      $\\mathrm{QFT}_N$ Diagonalizers** (`[104, 244, 263, 297, 307, 382, 566]`).
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_spectral_sums,
        "cirq": compile_cirq_spectral_sums,
        "pennylane": compile_pennylane_spectral_sums,
        "qrisp": compile_qrisp_spectral_sums,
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


EstimatingDeterminantsAndOtherSpectralSums = SpectralSums

ZooRegistry.register_subroutine(
    SpectralSums.algorithm_slug,
    SpectralSums,
)
