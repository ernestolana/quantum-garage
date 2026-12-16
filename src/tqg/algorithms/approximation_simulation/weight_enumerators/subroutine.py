"""Language-dispatching QuantumSubroutine node for *Weight Enumerators* (`weight_enumerators`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.weight_enumerators.cirq_impl import (
    compile_cirq_weight_enumerators,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.pennylane_impl import (
    compile_pennylane_weight_enumerators,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.qiskit_impl import (
    compile_qiskit_weight_enumerators,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.qrisp_impl import (
    compile_qrisp_weight_enumerators,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class WeightEnumerators(QuantumSubroutine):
    """Reusable subroutine implementing *Weight Enumerators* from the Quantum Algorithm Zoo
    (`weight_enumerators`).

    Supports quantum approximations and exact evaluations across all paradigms in the Zoo entry
    and coding-theory / QEC literature:
    - **$\\mathsf{BQP}$-Complete & $\\mathsf{DQC1}$ Quadratically Signed Weight Enumerators (QWGTs)**
      $S(A, B, x, y)$ and $S(A, \\mathrm{lwtr}(A), k, l)$ via Pauli-rotation networks, vacuum-anchored
      control-free Clifford interferometers, and rank-factored $\\mathsf{DQC1}$ traces [Knill & Laflamme, Zoo #65].
    - **Classical Linear Code Weight Enumerators & MacWilliams Dual Fourier Transforms**
      $S_{\\mathcal{C}}(x, y)$ and $S_{\\mathcal{C}^\\perp}(x, y)$ [MacWilliams 1963; Geraci & Van Bussel, Zoo #46].
    - **Graph Cycle-Space (Eulerian) & Cut-Space Ising Weight Enumerators** [Geraci, Zoo #45; Lidar, Zoo #67].
    - **Irreducible Cyclic Code Weight Enumerators via Cyclotomic Cosets & Quantum Gauss Sums**
      in $\\mathrm{poly}(k \\log q)$ gates [Geraci & Van Bussel, Zoo #46; Geraci & Lidar, Zoo #47; van Dam & Seroussi, Zoo #109].
    - **Coherent Quantum Amplitude Estimation (QAE) & Hamming-Weight QPE Spectrum Analyzers** [Zoo #18, #471].
    - **Shor–Laflamme & Rains Shadow Quantum Weight Enumerators** $A_w(\\mathcal{Q}), B_w(\\mathcal{Q}), S_w(\\mathcal{Q})$
      via $n$-qubit parallelized SWAP and ancilla-free pure-Clifford transversal Bell tests [Shor & Laflamme 1997;
      Rains 1999; Shi, Guo, Zhang & Zhao 2025].
    """

    algorithm_slug = "weight_enumerators"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_weight_enumerators,
        "cirq": compile_cirq_weight_enumerators,
        "pennylane": compile_pennylane_weight_enumerators,
        "qrisp": compile_qrisp_weight_enumerators,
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
    WeightEnumerators.algorithm_slug,
    WeightEnumerators,
)
