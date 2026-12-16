"""Language-dispatching QuantumSubroutine node for Quantum Chaos and Dynamical Correlations."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.cirq_impl import (
    compile_cirq_quantum_chaos,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.pennylane_impl import (
    compile_pennylane_quantum_chaos,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.qiskit_impl import (
    compile_qiskit_quantum_chaos,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.qrisp_impl import (
    compile_qrisp_quantum_chaos,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class QuantumChaosAndDynamicalCorrelations(QuantumSubroutine):
    """Reusable subroutine implementing *Quantum Chaos and Dynamical Correlations*
    from the Quantum Algorithm Zoo (`quantum_chaos_and_dynamical_correlations`).

    Supports out-of-time-order correlators (OTOCs, $\\mathrm{OTOC}^{(k)}$), Haar-averaged and
    pure-state Loschmidt echoes (fidelity decay), $m$-time dynamical correlation functions,
    QPE coarse-grained Local Density of States (LDOS) spectral overlaps, Thermofield-Double
    regulated thermal OTOCs, GQSP block-encoded chaos circuits, and 1D Haar-random brickwork
    circuits across 4 native SDK engines (``qiskit``, ``cirq``, ``pennylane``, ``qrisp``).
    """

    algorithm_slug = "quantum_chaos_and_dynamical_correlations"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_quantum_chaos,
        "cirq": compile_cirq_quantum_chaos,
        "pennylane": compile_pennylane_quantum_chaos,
        "qrisp": compile_qrisp_quantum_chaos,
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
            method = str(cfg.hyperparameters.get("method", "auto"))
            corr_t = str(cfg.parameters.get("correlation_type", "otoc")).lower()
            cirq_native = {
                "auto",
                "swingle_interferometric",
                "dqc1_hadamard_trace",
                "direct_echo",
                "tfd_purified_otoc",
                "pedernales_multitime",
                "haar_brickwork",
            }
            if (
                cfg.compilation.compilation_mode != "resource_only"
                and target in ("cirq", "cirq_gate")
                and method in cirq_native
                and corr_t != "ldos"
                and importlib.util.find_spec("cirq")
            ):
                src = "cirq"
            else:
                src = "qiskit"
        if src not in self._engines:
            raise NotImplementedError(
                f"Native source_language='{src}' engine is not registered for '{self.algorithm_slug}'. "
                f"Available native engines: {self.available_engines()}. "
                f"Tip: set language.source_language='qiskit' and language.target_language='{src}'."
            )
        return self._engines[src](cfg)


ZooRegistry.register_subroutine(
    QuantumChaosAndDynamicalCorrelations.algorithm_slug,
    QuantumChaosAndDynamicalCorrelations,
)
