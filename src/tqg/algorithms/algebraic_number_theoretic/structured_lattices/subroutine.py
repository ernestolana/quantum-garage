"""Language-dispatching QuantumSubroutine node for *Algebraically Structured Lattice Problems*
(`algebraically_structured_lattice_problems` / `structured_lattices`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.structured_lattices.cirq_impl import (
    compile_cirq_structured_lattices,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.pennylane_impl import (
    compile_pennylane_structured_lattices,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.qiskit_impl import (
    compile_qiskit_structured_lattices,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.qrisp_impl import (
    compile_qrisp_structured_lattices,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class StructuredLattices(QuantumSubroutine):
    """Reusable subroutine implementing *Algebraically Structured Lattice Problems* from the
    Quantum Algorithm Zoo (`algebraically_structured_lattice_problems` / `#structured_lattices`).

    Supports quantum polynomial-time algorithms and exact algebraic-number-theoretic certifications
    across all paradigms in the Zoo entry and its foundational references:
    - **Cramer–Ducas–Peikert–Regev (`[596]`) & Biasse–Song (`[329]`)** continuous-discrete Abelian HSP
      + cyclotomic log-unit Babai CVP decoding for Short Generator Recovery (`SPIP`) and
      $\\exp(\\widetilde{\\mathcal{O}}(\\sqrt{n}))$-Approx-SVP in prime-power cyclotomic rings.
    - **Cramer–Ducas–Wesolowski (`[597]`) & Ducas–Plançon–Wesolowski (`[599]`)** quantum class-group
      Stickelberger relation HSP extending $\\exp(\\widetilde{\\mathcal{O}}(\\sqrt{n}))$-Approx-SVP to
      arbitrary ideals and composite cyclotomic conductors.
    - **Pellet-Mary–Hanrot–Stehlé (`[598]`) & Bernard–Roux-Langlois (`[600]`) Twisted-PHS**
      log-$S$-unit preprocessing and Ostrowski product-formula QPE for arbitrary number fields.
    - **Rank-$k$ $\\mathcal{O}_K$-Module Lattice Steinitz Filtration**, Clean-Ancilla Log-Unit QPE,
      Zero-Toffoli Dyadic Fourier Circuits, $\\mathsf{DQC1}$ Gram-Phase Traces, and Symbolic ``SymPy``
      Differentiable Log-Unit Interferometers.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_structured_lattices,
        "cirq": compile_cirq_structured_lattices,
        "pennylane": compile_pennylane_structured_lattices,
        "qrisp": compile_qrisp_structured_lattices,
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
        src = cfg.language.source_language.lower().strip()
        if src == "auto":
            target = cfg.language.target_language.lower().strip()
            if target in ("cirq", "cirq_gate") and importlib.util.find_spec("cirq") is not None:
                src = "cirq"
            elif target == "pennylane":
                src = "pennylane"
            elif target == "qrisp":
                src = "qrisp"
            else:
                src = "qiskit"

        if src not in self._engines:
            raise ValueError(
                f"No StructuredLattices synthesis engine registered for '{src}'. "
                f"Available: {self.available_engines()}."
            )
        return self._engines[src](cfg)


AlgebraicallyStructuredLatticeProblems = StructuredLattices
ZooRegistry.register_subroutine(ALGO_SLUG, StructuredLattices)
