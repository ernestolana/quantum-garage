"""Language-dispatching QuantumSubroutine node for *Discrete-log* (`discrete_log`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.algebraic_number_theoretic.discrete_log.cirq_impl import (
    compile_cirq_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.pennylane_impl import (
    compile_pennylane_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.qiskit_impl import (
    compile_qiskit_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.qrisp_impl import (
    compile_qrisp_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class DiscreteLog(QuantumSubroutine):
    """Reusable subroutine implementing *Discrete-log* from the Quantum Algorithm Zoo
    (`discrete_log`).

    Supports quantum synthesis and exact algebraic verification across all seven cited
    Quantum Algorithm Zoo references:
    - **Shor's Modular Discrete Logarithm & Kitaev Character Phase Kickback** solving
      $b \\equiv a^s \\pmod N$ in $\\mathrm{poly}(n)$ quantum time [Shor, *SIAM J. Comput.*
      26(5):1484–1509 (1997) [Zoo #82]; Kitaev (1995); Mosca & Ekert (1998)].
    - **Elliptic Curve Discrete Logarithm Problem (`ECDLP`)** solving $Q = [s]P$ on
      $E(\\mathbb{F}_p): y^2 \\equiv x^3 + A x + B \\pmod p$ with exact Roetteler et al.
      $9n + 2\\lceil\\log_2 n\\rceil + 10$-qubit resource bounds [Proos & Zalka (2003) [Zoo #109];
      Roetteler, Naehrig, Svore & Lauter, *ASIACRYPT 2017* [Zoo #432]].
    - **Ekerå's Short Discrete Logarithm Algorithm & 2D Lattice Post-Processing** solving
      $0 \\le s < 2^m$ without knowing group order $r$ [Ekerå, *Des. Codes Cryptogr.* 88,
      2313–2335 (2020) [Zoo #385]].
    - **Semigroup Discrete Logarithms & Idempotent Reductions** solving $x^s = y$ across
      non-invertible tails and periodic Green's $\\mathcal{H}$-classes [Childs & Ivanyos (2014)
      [Zoo #203]; Banin & Tsaban (2016) [Zoo #204]].
    - **Boneh & Lipton Hidden Linear Functions, Zero-Toffoli Pohlig–Hellman Dyadic Lifting,
      Griffiths–Niu Semiclassical Interferometers, and Coherent Grover-QAE** [Boneh & Lipton,
      *CRYPTO '95* [Zoo #14]].
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Algebraic and Number Theoretic Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_discrete_log,
        "cirq": compile_cirq_discrete_log,
        "pennylane": compile_pennylane_discrete_log,
        "qrisp": compile_qrisp_discrete_log,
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


DiscreteLogarithm = DiscreteLog

ZooRegistry.register_subroutine(
    DiscreteLog.algorithm_slug,
    DiscreteLog,
)
