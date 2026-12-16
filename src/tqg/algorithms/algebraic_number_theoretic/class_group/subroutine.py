"""Language-dispatching QuantumSubroutine node for *Class Group* (`class_group`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.class_group.cirq_impl import (
    compile_cirq_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.pennylane_impl import (
    compile_pennylane_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.qiskit_impl import (
    compile_qiskit_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.qrisp_impl import (
    compile_qrisp_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class ClassGroup(QuantumSubroutine):
    """Reusable subroutine implementing *Class Group* from the Quantum Algorithm Zoo
    (`class_group`).

    Supports superpolynomial-speedup quantum algorithms and exact ideal class group
    certifications across all paradigms in the Zoo entry and computational algebraic
    number theory literature:
    - **Hallgren's Constant-Degree Class Group Abelian HSP** (`[50]`, *STOC '05*) running in
      $\\mathrm{poly}(\\log|\\Delta_K|)$ quantum time for fixed-degree number fields.
    - **Biasse & Song's Arbitrary-Degree $S$-Unit Relation-Lattice HSP** (`[329]`, *SODA '16*)
      running in $\\mathrm{poly}(d, \\log|\\Delta_K|)$ quantum time in both degree $d$ and
      discriminant bit-length $\\log|\\Delta_K|$.
    - **Schmidt & Vollmer's Coarse-Partitioned Class Group HSP** (`[116]`, *STOC '05*).
    - **Gauss Binary Quadratic Form Composition Order-Finding QPE, Non-Cyclic Product-Group
      Dual-Character HSP, Clean-Ancilla Character QPE, Zero-Toffoli Dyadic Circuits,
      $\\mathsf{DQC1}$ Trace Witnesses, and Differentiable Semiclassical Interferometers**.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_class_group,
        "cirq": compile_cirq_class_group,
        "pennylane": compile_pennylane_class_group,
        "qrisp": compile_qrisp_class_group,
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


IdealClassGroup = ClassGroup

ZooRegistry.register_subroutine(
    ClassGroup.algorithm_slug,
    ClassGroup,
)
