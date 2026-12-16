"""Language-dispatching QuantumSubroutine node for *Knot Invariants* (`knot_invariants`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.knot_invariants.cirq_impl import (
    compile_cirq_knot_invariants,
)
from tqg.algorithms.approximation_simulation.knot_invariants.pennylane_impl import (
    compile_pennylane_knot_invariants,
)
from tqg.algorithms.approximation_simulation.knot_invariants.qiskit_impl import (
    compile_qiskit_knot_invariants,
)
from tqg.algorithms.approximation_simulation.knot_invariants.qrisp_impl import (
    compile_qrisp_knot_invariants,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class KnotInvariants(QuantumSubroutine):
    """Reusable subroutine implementing *Knot Invariants* from the Quantum Algorithm Zoo (`knot_invariants`).

    Supports additive quantum approximations of:
    - **Jones polynomial** $V_L(e^{i 2\\pi/k})$ & **Kauffman bracket** for both **plat closures**
      ($\\mathsf{BQP}$-complete [Freedman et al., Zoo #41, #42; AJL, Zoo #4; Aharonov & Arad, Zoo #2])
      and **Markov trace closures** ($\\mathsf{DQC1}$-complete [Shor & Jordan, Zoo #83]).
    - **HOMFLY-PT polynomial** $P_L(q^N, q-q^{-1})$ via unitary Iwahori–Hecke $SU(N)_k$ path models
      [Wocjan & Yard, Zoo #93].
    - **Planar Graph Tutte Polynomial & $Q$-State Potts Partition Function** [Aharonov et al., Zoo #3].
    - **Drinfeld Quantum Double $D(G)$ Link Invariants** for finite groups [Krovi & Russell, Zoo #174].
    - **Graded Khovanov Homology Betti Numbers** $\\beta_{i,j}(L) = \\dim H^{i,j}(L)$ via pre-thermalized
      Hodge Laplacians + QPE / Single-Ancilla QSVT kernel projection [Cade & Crichigno, Zoo #510;
      Schmidhuber, Reilly, Zanardi, Lloyd & Lauda, Zoo #511].
    """

    algorithm_slug = "knot_invariants"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_knot_invariants,
        "cirq": compile_cirq_knot_invariants,
        "pennylane": compile_pennylane_knot_invariants,
        "qrisp": compile_qrisp_knot_invariants,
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
                f"Available native engines: {self.available_engines()}. "
                f"Tip: set language.source_language='qiskit' and language.target_language='{src}'."
            )
        return self._engines[src](cfg)


ZooRegistry.register_subroutine(
    KnotInvariants.algorithm_slug,
    KnotInvariants,
)
