"""Language-dispatching QuantumSubroutine node for *Principal Ideal* (`principal_ideal`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.principal_ideal.cirq_impl import (
    compile_cirq_principal_ideal,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.pennylane_impl import (
    compile_pennylane_principal_ideal,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.qiskit_impl import (
    compile_qiskit_principal_ideal,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.qrisp_impl import (
    compile_qrisp_principal_ideal,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class PrincipalIdeal(QuantumSubroutine):
    """Reusable subroutine implementing *Principal Ideal* from the Quantum Algorithm Zoo
    (`principal_ideal`).

    Supports quantum synthesis and exact algebraic-number-theoretic certifications across
    all paradigms in the Zoo entry and number-field HSP / ideal-lattice literature:
    - **Hallgren's $\\mathrm{poly}(n)$-Time Bivariate Continuous-Discrete Abelian HSP**
      $(\\mathrm{QFT}_{Q_1}^\\dagger \\otimes \\mathrm{QFT}_{Q_2}^\\dagger)$ deciding whether an invertible
      ideal $I \\subseteq \\mathbb{Z}[\\sqrt{d}]$ is principal ($I = \\alpha \\mathbb{Z}[\\sqrt{d}]$) and
      computing the unique rounded log-generator $\\lfloor \\ln \\alpha \\rceil$
      [Hallgren, *STOC '02* & *J. ACM* 54(1):4 (2007) [Zoo #49]].
    - **Schmidt's Low-Qubit Many-to-One Reduced-Form Principal Ideal HSP** omitting fine
      micro-offset bins to save at least $2 \\log_2 \\Delta$ qubits [Schmidt, `arXiv:0912.4807` (2009) [Zoo #131]].
    - **Biasse & Song's Arbitrary-Degree Number-Field $S$-Unit Lattice PIP** scaling polynomially
      in $[K : \\mathbb{Q}]$ via continuous-discrete $S$-unit HSP + Hermite Normal Form (`HNF`)
      membership, and **Cramer–Ducas–Peikert–Regev** cyclotomic log-unit Babai CVP short-generator
      recovery (`SPIP`) [Biasse & Song, *SODA '16* [Zoo #329]; EHKS14 [Zoo #213]; CDPR16 (`arXiv:1511.04845`)].
    - **Full Reduction Chain $\\mathrm{Factoring} \\le_P \\mathrm{Pell} \\le_P \\mathrm{PIP}$**,
      Clean-Ancilla Shift-Eigenstate QPE, Imaginary-Quadratic Class-Group HSP, Zero-Toffoli
      Dyadic Log-Generator Circuits, $\\mathsf{DQC1}$ Traces, and Semiclassical Interferometers.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_principal_ideal,
        "cirq": compile_cirq_principal_ideal,
        "pennylane": compile_pennylane_principal_ideal,
        "qrisp": compile_qrisp_principal_ideal,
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


PrincipalIdealProblem = PrincipalIdeal

ZooRegistry.register_subroutine(
    PrincipalIdeal.algorithm_slug,
    PrincipalIdeal,
)
