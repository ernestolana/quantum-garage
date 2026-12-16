"""Language-dispatching QuantumSubroutine node for *Partition Functions* (`partition_functions`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.partition_functions.cirq_impl import (
    compile_cirq_partition_functions,
)
from tqg.algorithms.approximation_simulation.partition_functions.pennylane_impl import (
    compile_pennylane_partition_functions,
)
from tqg.algorithms.approximation_simulation.partition_functions.qiskit_impl import (
    compile_qiskit_partition_functions,
)
from tqg.algorithms.approximation_simulation.partition_functions.qrisp_impl import (
    compile_qrisp_partition_functions,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class PartitionFunctions(QuantumSubroutine):
    """Reusable subroutine implementing *Partition Functions* from the Quantum Algorithm Zoo
    (`partition_functions`).

    Supports quantum approximations across all paradigms cited in the Zoo entry:
    - **$\\mathsf{BQP}$-Complete Complex-Parameter Ising & Spin-Glass Partition Functions**
      via diagonal IQP and control-free Van den Nest cluster circuits [Van den Nest et al., Zoo #113; Lidar, Zoo #67].
    - **Quantum Many-Body Gibbs Partition Functions & Free Energy** $Z(\\beta) = \\mathrm{Tr}(e^{-\\beta H})$
      via Single-Ancilla GQSP modified-Bessel block-encodings, Poulin–Wocjan Chebyshev cooling + QITE,
      and $\\mathsf{DQC1}$ real-time Fourier LCU traces [Poulin & Wocjan, Zoo #121; Chowdhury & Somma, Zoo #307].
    - **Szegedy Quantum-Walk MCMC & Sublinear Quantum Amplitude Estimation (QAE)**
      [Wocjan et al., Zoo #122; Montanaro, Zoo #265; Cornelissen & Hamoudi, Zoo #471].
    - **$Q$-State Potts & Tutte Plane Partition Functions** [Aharonov et al., Zoo #3].
    - **$\\mathsf{BQP}$-Complete Arad–Landau Tensor-Network Contractions** [Arad & Landau, Zoo #112].
    - **Cyclotomic $\\mathrm{ICCC}$ Potts via Quantum Gauss Sums** [Geraci & Lidar, Zoo #47] and
      **Quadratically Signed Weight Enumerators (QWGTs)** [Geraci, Zoo #45; Knill & Laflamme, Zoo #65].
    """

    algorithm_slug = "partition_functions"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_partition_functions,
        "cirq": compile_cirq_partition_functions,
        "pennylane": compile_pennylane_partition_functions,
        "qrisp": compile_qrisp_partition_functions,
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
    PartitionFunctions.algorithm_slug,
    PartitionFunctions,
)
