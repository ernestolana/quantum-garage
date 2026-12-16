"""Language-dispatching QuantumSubroutine node for Preparing Eigenstates and Thermal States."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.cirq_impl import (
    compile_cirq_eigenstates_and_thermal,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.pennylane_impl import (
    compile_pennylane_eigenstates_and_thermal,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.qiskit_impl import (
    compile_qiskit_eigenstates_and_thermal,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.qrisp_impl import (
    compile_qrisp_eigenstates_and_thermal,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class PreparingEigenstatesAndThermalStates(QuantumSubroutine):
    """Reusable subroutine implementing *Preparing Eigenstates and Thermal States*
    from the Quantum Algorithm Zoo.

    Supports both pure eigenstate preparation (ground state, $k$-th excited state, or interior
    target-energy bandpass) and canonical thermal Gibbs / open-system steady-state preparation
    (either as a mixed reduced density matrix $\\rho_\\beta = e^{-\\beta H}/Z(\\beta)$ on $n$ qubits
    or a coherent $2n$-qubit Purified Thermofield-Double state $|\\Psi_\\beta\\rangle_{AB}$) across
    10 synthesis methods and 4 native SDK engines (``qiskit``, ``cirq``, ``pennylane``, ``qrisp``).
    """

    algorithm_slug = "preparing_eigenstates_and_thermal_states"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_eigenstates_and_thermal,
        "cirq": compile_cirq_eigenstates_and_thermal,
        "pennylane": compile_pennylane_eigenstates_and_thermal,
        "qrisp": compile_qrisp_eigenstates_and_thermal,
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
            cirq_native = {"auto", "qite", "adiabatic", "mps_sequential", "variational_free_energy", "exact_state"}
            if (
                cfg.compilation.compilation_mode != "resource_only"
                and target in ("cirq", "cirq_gate")
                and method in cirq_native
                and str(cfg.parameters.get("state_type", "ground_state")).lower() != "steady_state"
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
    PreparingEigenstatesAndThermalStates.algorithm_slug,
    PreparingEigenstatesAndThermalStates,
)
