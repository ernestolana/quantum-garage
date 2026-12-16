"""Language-dispatching QuantumSubroutine node for *Pell's Equation* (`pell_s_equation` / `pells_equation`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.pells_equation.cirq_impl import (
    compile_cirq_pells_equation,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.pennylane_impl import (
    compile_pennylane_pells_equation,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.qiskit_impl import (
    compile_qiskit_pells_equation,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.qrisp_impl import (
    compile_qrisp_pells_equation,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class PellsEquation(QuantumSubroutine):
    """Reusable subroutine implementing *Pell's Equation* from the Quantum Algorithm Zoo
    (`pell_s_equation` / `pells_equation`).

    Supports quantum synthesis and exact mathematical certifications across all paradigms in
    the Zoo entry and real-quadratic number-field / irrational-period HSP literature:
    - **Hallgren's $\\mathrm{poly}(n)$-Time Irrational-Period Abelian HSP** finding $\\lfloor R \\rceil$
      and $R = \\ln(x_1 + y_1\\sqrt{d})$ on Shanks' infrastructure of $\\mathbb{Z}[\\sqrt{d}]$, breaking
      the **Buchmann–Williams** cryptosystem [Hallgren, *STOC '02* / *J. ACM* 54(1):4 (2007) [Zoo #49];
      Jozsa, `arXiv:quant-ph/0302134` (2003)].
    - **Schmidt's Low-Qubit Many-to-One Regulator HSP** [Schmidt, `arXiv:0912.4807` (2009) [Zoo #131]].
    - **Kitaev Clean-Ancilla Baby-Step Phase QPE** ($V_\\kappa^{L_{\\mathrm{Pell}}} = e^{2\\pi i \\kappa R} I$)
      with exact eigenstate uncomputation $|\\chi_0\\rangle \\mapsto |0\\rangle^{\\otimes n_s}$.
    - **Bivariate Principal Ideal Problem (`PIP`) & Infrastructure DLP**, **Factoring-to-Pell
      Half-Regulator Ambiguous Ideal Reduction**, **Negative Pell ($x^2 - d y^2 = -1$) Norm-Sign QPE**,
      **Discrete-Gaussian Log-Unit Lattice QFT**, **Zero-Toffoli Richaud–Degert Dyadic Circuits**,
      **$\\mathsf{DQC1}$ Hyperbolic Pell Traces**, and **Semiclassical Infrastructure Interferometers**
      [Hallgren [Zoo #50]; Schmidt & Vollmer [Zoo #116]; Biasse & Song [Zoo #329]; EHKS14 [Zoo #213]; Lenstra 2002].
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_pells_equation,
        "cirq": compile_cirq_pells_equation,
        "pennylane": compile_pennylane_pells_equation,
        "qrisp": compile_qrisp_pells_equation,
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


PellEquation = PellsEquation

ZooRegistry.register_subroutine(
    PellsEquation.algorithm_slug,
    PellsEquation,
)
