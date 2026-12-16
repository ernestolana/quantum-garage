"""Language-dispatching QuantumSubroutine node for *Matrix Elements and Multiplicity
Coefficients of Group Representations*
(`matrix_elements_and_multiplicity_coefficients_of_group_representations`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.group_representations.cirq_impl import (
    compile_cirq_group_representations,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.pennylane_impl import (
    compile_pennylane_group_representations,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.qiskit_impl import (
    compile_qiskit_group_representations,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.qrisp_impl import (
    compile_qrisp_group_representations,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class GroupRepresentations(QuantumSubroutine):
    """Reusable subroutine implementing *Matrix Elements and Multiplicity Coefficients of
    Group Representations* from the Quantum Algorithm Zoo
    (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).

    Supports quantum approximations and exact evaluations across all six Zoo references:
    - **Symmetric Group $S_n$ & Alternating Group $A_n$ Irreducible Matrix Elements** via
      Beals' $\\mathrm{QFT}_{S_n}$ [Beals 1997, Zoo #196], Jordan's direct Young–Yamanouchi
      orthogonal Coxeter circuits, and self-conjugate Clifford-theory splittings [Jordan 2008, Zoo #106].
    - **Compact Lie Group Irreducible Representations ($U(d), SU(d), SO(2m), \\Lambda^k U$)** via
      Bacon–Chuang–Harrow Quantum Schur Transforms [Zoo #197], direct Gelfand–Tsetlin bases,
      zero-Toffoli nearest-neighbor Majorana Givens spinor networks, and particle-conserving
      Clements matchgate Slater determinants [Jordan 2008, Zoo #106].
    - **Kronecker, Littlewood–Richardson, Kostka, Plethysm & Character-Row-Sum Multiplicities**
      via commuting Jucys–Murphy Generalized Phase Estimation (GPE), Young / wreath-product
      subgroup restriction projectors, Burnside conjugation projectors, and coherent Grover-QAE
      [Bravyi et al. 2024, Zoo #460; Larocca & Havlíček 2025, Zoo #516; Panova 2026, Zoo #515].
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_group_representations,
        "cirq": compile_cirq_group_representations,
        "pennylane": compile_pennylane_group_representations,
        "qrisp": compile_qrisp_group_representations,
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


MatrixElementsAndMultiplicityCoefficientsOfGroupRepresentations = GroupRepresentations

ZooRegistry.register_subroutine(
    GroupRepresentations.algorithm_slug,
    GroupRepresentations,
)
