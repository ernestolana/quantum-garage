"""Language-dispatching QuantumSubroutine node for *String Rewriting* (`string_rewriting`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.string_rewriting.cirq_impl import (
    compile_cirq_string_rewriting,
)
from tqg.algorithms.approximation_simulation.string_rewriting.pennylane_impl import (
    compile_pennylane_string_rewriting,
)
from tqg.algorithms.approximation_simulation.string_rewriting.qiskit_impl import (
    compile_qiskit_string_rewriting,
)
from tqg.algorithms.approximation_simulation.string_rewriting.qrisp_impl import (
    compile_qrisp_string_rewriting,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class StringRewriting(QuantumSubroutine):
    """Reusable subroutine implementing *String Rewriting* from the Quantum Algorithm Zoo
    (`string_rewriting`).

    Supports quantum approximations across all paradigms in the Zoo entry and formal-language /
    quantum-complexity literature:
    - **Janzing–Wocjan $\\mathsf{PromiseBQP}$-Complete Derivation-Path Differences**
      $\\Delta(m) = N_m(s \\to t) - N_m(s \\to t')$ and $\\mathrm{sign}(\\Delta(m))$ via
      $\\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$ Chebyshev-GQSP/QSVT walks with zero-Toffoli
      three-string endpoint preparation and uncontrolled QPE [Janzing & Wocjan (2010), Zoo #59].
    - **$\\mathsf{BQP}$-Complete Sparse Path & Random-Walk Mixing Discrepancies**
      $(P_{\\mathcal{R}}^m)_{t, s} - (P_{\\mathcal{R}}^m)_{t', s}$ and continuous-time walk decay
      $e^{-\\mathcal{L}_{\\mathcal{R}} T}$ [Janzing & Wocjan (2006), Zoo #58].
    - **Directed Semi-Thue Grammars** via ballistic Feynman-clock Hermitian dilations & control-free
      Pauli / sequential rule LCUs.
    - **Context-Free Grammars (CFGs) & Pushdown Automata (PDA)** derivation interferometers paired
      with exact polynomial-time CYK inside-chart parsing.
    - **$\\mathsf{DQC1}$ Closed-Loop Derivation Traces** $|\\Sigma|^{-L} \\mathrm{Tr}_{\\Sigma^L}(H_{\\mathcal{R}}^m)$
      via character-purified maximally mixed string baths & coherent QAE.
    """

    algorithm_slug = "string_rewriting"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_string_rewriting,
        "cirq": compile_cirq_string_rewriting,
        "pennylane": compile_pennylane_string_rewriting,
        "qrisp": compile_qrisp_string_rewriting,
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
    StringRewriting.algorithm_slug,
    StringRewriting,
)
