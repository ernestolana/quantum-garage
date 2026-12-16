"""Language-dispatching QuantumSubroutine node for *Gauss Sums* (`gauss_sums`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.gauss_sums.cirq_impl import (
    compile_cirq_gauss_sums,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.pennylane_impl import (
    compile_pennylane_gauss_sums,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.qiskit_impl import (
    compile_qiskit_gauss_sums,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.qrisp_impl import (
    compile_qrisp_gauss_sums,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class GaussSums(QuantumSubroutine):
    """Reusable subroutine implementing *Gauss Sums* from the Quantum Algorithm Zoo
    (`gauss_sums`).

    Supports superpolynomial-speedup quantum algorithms and exact number-theoretic
    certifications across all paradigms in the Zoo entry and Gauss/Jacobi sum literature:
    - **van Dam & Seroussi's Finite-Field & Extension-Field Gauss Sum Estimation** (`[90]`,
      `arXiv:quant-ph/0207131`) estimating $G(\\chi^+_a, \\chi^\\times_k) = \\sum_{x \\neq 0 \\in \\mathbb{F}_q} \\chi^+_a(x)\\chi^\\times_k(x)$
      to polynomial precision in $\\mathrm{poly}(\\log q, 1/\\epsilon)$ time via $W_a = U_{\\mathrm{inv}} \\circ \\mathrm{QFT}_{\\mathbb{F}_q^+} \\circ M_a$.
    - **Finite-Ring Unit Gauss Sums over $R^\\times = (\\mathbb{Z}/N\\mathbb{Z})^\\times$** (`[90]`, Sec. 5)
      spanning primitive, imprimitive, non-cyclic CRT, and Ramanujan sums $c_N(a)$.
    - **Discrete Logarithm Reduction $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$** (`[90]`, Thm. 2)
      via phase-ratio estimation $W_b^\\dagger W_1 |\\chi_1\\rangle = e^{+2\\pi i s / (q-1)} |\\chi_1\\rangle$.
    - **Geraci–Lidar $\\mathrm{ICCC}_\\varepsilon$ Potts Partition Functions & Cyclic Code Weights** (`[47, 46]`).
    - **Tal's Cyclotomic Jacobi-Sum Reconstruction for Modular Factorials $n! \\bmod p, p^2$** (`[620, 621]`, 2026).
    - **Clean-Ancilla Eigenstate Uncomputation, Zero-Toffoli Dyadic Circuits, $\\mathsf{DQC1}$ Traces,
      and Differentiable Semiclassical Interferometers**.
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_gauss_sums,
        "cirq": compile_cirq_gauss_sums,
        "pennylane": compile_pennylane_gauss_sums,
        "qrisp": compile_qrisp_gauss_sums,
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


FiniteFieldGaussSums = GaussSums

ZooRegistry.register_subroutine(
    GaussSums.algorithm_slug,
    GaussSums,
)
