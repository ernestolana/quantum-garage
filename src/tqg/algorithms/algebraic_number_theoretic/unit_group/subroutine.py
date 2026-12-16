"""Language-dispatching QuantumSubroutine node for *Unit Group* (`unit_group`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.unit_group.cirq_impl import (
    compile_cirq_unit_group,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.pennylane_impl import (
    compile_pennylane_unit_group,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.qiskit_impl import (
    compile_qiskit_unit_group,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.qrisp_impl import (
    compile_qrisp_unit_group,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class UnitGroup(QuantumSubroutine):
    """Reusable subroutine implementing *Unit Group* from the Quantum Algorithm Zoo
    (`unit_group`).

    Supports superpolynomial-speedup quantum algorithms and exact Dirichlet log-unit
    lattice certifications across all paradigms in the Zoo entry and computational
    algebraic-number-theoretic literature:
    - **Hallgren's Constant-Degree Irrational Period-Lattice Abelian HSP** (`[50]`, *STOC '05*)
      and **Schmidt & Vollmer's Low-Qubit Coarse Voronoï HSP** (`[116]`, *STOC '05*; `[131]`).
    - **Eisenträger, Hallgren, Kitaev & Song's Arbitrary-Degree Continuous-$\\mathbb{R}^r$
      Strided-Gaussian Lattice HSP** (`[213]`, *STOC '14*) running in $\\mathrm{poly}(d, \\log|\\Delta_K|)$ time.
    - **Biasse & Song's Arbitrary-Degree $S$-Unit Valuation-Kernel HSP** (`[329]`, *SODA '16*)
      extracting $\\mathcal{O}_K^* = \\ker V_S$.
    - **Cyclotomic Circular-Unit Galois Log-Lattice QFTs, Torsion $\\mu(K)$ Multiplicative-Order QPE,
      Clean-Ancilla Archimedean Character QPE, Zero-Toffoli Dyadic Circuits, $\\mathsf{DQC1}$
      Regulator Traces, and Differentiable Semiclassical Interferometers**.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_unit_group,
        "cirq": compile_cirq_unit_group,
        "pennylane": compile_pennylane_unit_group,
        "qrisp": compile_qrisp_unit_group,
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


NumberFieldUnitGroup = UnitGroup

ZooRegistry.register_subroutine(
    UnitGroup.algorithm_slug,
    UnitGroup,
)
