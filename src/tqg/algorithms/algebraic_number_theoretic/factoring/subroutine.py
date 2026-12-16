"""Language-dispatching QuantumSubroutine node for *Factoring* (`factoring`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.factoring.cirq_impl import (
    compile_cirq_factoring,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.pennylane_impl import (
    compile_pennylane_factoring,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.qiskit_impl import (
    compile_qiskit_factoring,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.qrisp_impl import (
    compile_qrisp_factoring,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class Factoring(QuantumSubroutine):
    """Reusable subroutine implementing *Factoring* from the Quantum Algorithm Zoo
    (`factoring`).

    Supports superpolynomial integer factorization and exact number-theoretic certifications
    across all paradigms in the Zoo entry and primary literature:
    - **Shor's $\\widetilde{\\mathcal{O}}(n^3)$ Order-Finding QFT & Kitaev Clean-Ancilla Character QPE**
      $|x\\rangle|a^x \\bmod N\\rangle$ + continued fractions + $\\gcd(a^{r/2} \\mp 1, N)$ [Shor [Zoo #82, #125]].
    - **Ekerå–Håstad Short-DLP Reduction & Gidney–Ekerå Windowed RSA Factoring**
      $y \\equiv g^{(N+1)/2 - s_{\\mathrm{base}}} \\equiv g^d \\pmod N$ + 2D Lagrange–Gauss lattice CVP
      without knowing $\\mathrm{ord}_N(g)$ [Ekerå & Håstad [Zoo #384]; Gidney & Ekerå [Zoo #431]].
    - **Grosshans–Lawson–Morain–Smith Single-Query Safe-Semiprime Factoring** recovering
      $p + q = N + 1 - 4 r$ even when $r = p' q'$ is odd [GLMS15 [Zoo #271]].
    - **Regev's Multidimensional Discrete-Gaussian Lattice Factoring** ($\\mathcal{O}(n^{3/2})$ gates/run +
      LLL dual-lattice relation recovery) [`arXiv:2308.06572`], **Grover-ECM (`GEECM`)** [Zoo #366],
      **Bernstein–Biasse–Mosca Sublinear-Qubit Smooth Sieves** [Zoo #386], **Zero-Toffoli CNOT Modular
      Involutions**, **Parker–Plenio $\\mathsf{DQC1}$ GCD Traces**, and **Griffiths–Niu Residue Witnesses**.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_factoring,
        "cirq": compile_cirq_factoring,
        "pennylane": compile_pennylane_factoring,
        "qrisp": compile_qrisp_factoring,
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


IntegerFactoring = Factoring

ZooRegistry.register_subroutine(
    Factoring.algorithm_slug,
    Factoring,
)
