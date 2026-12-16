"""Language-dispatching QuantumSubroutine node for *Optimization by Decoded Quantum Interferometry*
(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.cirq_impl import (
    compile_cirq_decoded_quantum_interferometry,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.pennylane_impl import (
    compile_pennylane_decoded_quantum_interferometry,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.qiskit_impl import (
    compile_qiskit_decoded_quantum_interferometry,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.qrisp_impl import (
    compile_qrisp_decoded_quantum_interferometry,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class DecodedQuantumInterferometry(QuantumSubroutine):
    """Reusable subroutine implementing *Optimization by Decoded Quantum Interferometry*
    from the Quantum Algorithm Zoo (`optimization_by_decoded_quantum_interferometry` /
    `decoded_quantum_interferometry`).

    Supports quantum Fourier-decoding reductions across combinatorial and algebraic
    optimization problems:
    - **Jordan et al. Max-LINSAT, Max-XORSAT & Optimal Polynomial Intersection (`OPI`)**
      via Reed–Solomon Berlekamp–Welch & LDPC Belief Propagation syndrome decoding
      (`[Zoo #453]`, *Nature* 646:831–836, 2025; `arXiv:2408.08292`).
    - **Chailloux & Tillich Soft-Decision Koetter–Vardy Decoders & Quantum Decoding Problem**
      (`[Zoo #534, #548, #549, #550, #551]`, *STOC* 2025, `arXiv:2411.12553`).
    - **Gu & Jordan Algebraic Geometry Codes (`HOPI`), Parekh MaxCut Cycle-Space Analysis,
      and Schmidhuber et al. Hamiltonian DQI (`HDQI`)** (`[Zoo #547, #545, #546, #454, #455]`).
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_decoded_quantum_interferometry,
        "cirq": compile_cirq_decoded_quantum_interferometry,
        "pennylane": compile_pennylane_decoded_quantum_interferometry,
        "qrisp": compile_qrisp_decoded_quantum_interferometry,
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


OptimizationByDecodedQuantumInterferometry = DecodedQuantumInterferometry

ZooRegistry.register_subroutine(
    DecodedQuantumInterferometry.algorithm_slug,
    DecodedQuantumInterferometry,
)
