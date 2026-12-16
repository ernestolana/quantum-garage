"""Language-dispatching QuantumSubroutine node for Simulating Quantum Hamiltonian Dynamics."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.cirq_impl import (
    compile_cirq_hamiltonian_simulation,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.pennylane_impl import (
    compile_pennylane_hamiltonian_simulation,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qiskit_impl import (
    compile_qiskit_hamiltonian_simulation,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.qrisp_impl import (
    compile_qrisp_hamiltonian_simulation,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class HamiltonianSimulation(QuantumSubroutine):
    """Reusable subroutine implementing *Simulating Quantum Hamiltonian Dynamics*
    from the Quantum Algorithm Zoo.

    Ships two native synthesis engines out of the box:
    - ``source_language="qiskit"``: 9 synthesis methods (Lie-Trotter, $2k$-order Suzuki-Trotter,
      Commuting-Clique Trotter, qDRIFT, LCU Truncated Taylor, Qubitization + Jacobi-Anger QSP,
      Interaction Picture, Time-Dependent Quadrature, Exact Matrix Synthesis).
    - ``source_language="cirq"``: Native Cirq synthesis (Lie-Trotter, $2k$-order Suzuki-Trotter,
      Commuting-Clique Trotter, qDRIFT, Exact Matrix Synthesis, plus symbolic ``sympy`` times).
    - Bidirectional ``QuantumIR`` bridge exports any compiled subroutine across Qiskit, Cirq,
      OpenQASM 2.0/3.0, and dense unitaries.
    """

    algorithm_slug = "simulating_quantum_hamiltonian_dynamics"
    zoo_category = "Approximation and Simulation Algorithms"

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_hamiltonian_simulation,
        "cirq": compile_cirq_hamiltonian_simulation,
        "pennylane": compile_pennylane_hamiltonian_simulation,
        "qrisp": compile_qrisp_hamiltonian_simulation,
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
            method = str(cfg.hyperparameters.get("method", "suzuki_trotter"))
            cirq_native_methods = {"lie_trotter", "suzuki_trotter", "commuting_trotter", "qdrift", "exact_matrix"}
            if target in ("cirq", "cirq_gate") and method in cirq_native_methods and importlib.util.find_spec("cirq"):
                src = "cirq"
            else:
                src = "qiskit"
        if src not in self._engines:
            raise NotImplementedError(
                f"Native source_language='{src}' engine is not yet registered for '{self.algorithm_slug}'. "
                f"Available native engines: {self.available_engines()}. "
                f"Tip: set language.source_language='qiskit' and language.target_language='{src}' "
                f"to consume the Qiskit subroutine in '{src}' via TQG's cross-language bridge."
            )
        return self._engines[src](cfg)


ZooRegistry.register_subroutine(HamiltonianSimulation.algorithm_slug, HamiltonianSimulation)
