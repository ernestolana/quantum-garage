"""Language-dispatching QuantumSubroutine node for *Probabilistic Sampling* (`probabilistic_sampling`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.probabilistic_sampling.cirq_impl import (
    compile_cirq_probabilistic_sampling,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.pennylane_impl import (
    compile_pennylane_probabilistic_sampling,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.qiskit_impl import (
    compile_qiskit_probabilistic_sampling,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.qrisp_impl import (
    compile_qrisp_probabilistic_sampling,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class ProbabilisticSampling(QuantumSubroutine):
    """Reusable subroutine implementing *Probabilistic Sampling* from the Quantum Algorithm Zoo
    (`probabilistic_sampling`).

    Supports quantum distribution sampling, amplitude/permanent interferometry, and normalizing-constant
    estimation across all paradigms in the Zoo entry and its foundational literature:
    - **Instantaneous Quantum Polynomial-Time (IQP) & Shepherd–Bremner X-Programs** (`iqp_x_program`,
      `iqp_degree2_ising`, `iqp_amplitude_interferometer`) certifying binary-matroid $\\cos^2(\\pi/8)$
      secret biases and $\\mathsf{PH}$-collapse hardness [Shepherd & Bremner, Zoo #474; BJS10; BMS16].
    - **Aaronson–Arkhipov Linear-Optical BosonSampling & Matrix Permanents** (`boson_sampling_fock`,
      `permanent_interferometer`) via zero-post-selection symmetric-subspace $U^{\\otimes N}$ interferometers
      and Clements beam-splitter decompositions [Aaronson & Arkhipov, Zoo #473; Clements et al. 2016].
    - **Random Circuit Sampling (RCS) & Linear Cross-Entropy Benchmarking (XEB)** (`random_circuit_sampling`)
      with Porter–Thomas statistics and anticoncentration diagnostics [Boixo et al. 2018; Bouland et al. 2019].
    - **Aaronson–Ambainis Forrelation & Bent-Function Fourier Sampling** (`forrelation_fourier_sampling`,
      `forrelation_driving_interferometer`) separating quantum sampling from $\\mathsf{PH}$ [Aaronson 2010; AA15].
    - **Quantum Log-Concave Sampling & Normalizing Constant Estimation** (`log_concave_grover_rudolph`,
      `quantum_mala_walk`, `log_concave_partition_qae`) preparing coherent qsample states $|\\pi_f\\rangle$
      and estimating $Z_f = \\sum_x e^{-f(x)}$ [Childs, Li, Liu, Wang & Zhang, Zoo #475].
    """

    algorithm_slug = "probabilistic_sampling"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_probabilistic_sampling,
        "cirq": compile_cirq_probabilistic_sampling,
        "pennylane": compile_pennylane_probabilistic_sampling,
        "qrisp": compile_qrisp_probabilistic_sampling,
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
    ProbabilisticSampling.algorithm_slug,
    ProbabilisticSampling,
)
