"""Language-dispatching QuantumSubroutine node for *Three-Manifold Invariants* (`three_manifold_invariants`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.three_manifold_invariants.cirq_impl import (
    compile_cirq_three_manifold_invariants,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.pennylane_impl import (
    compile_pennylane_three_manifold_invariants,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.qiskit_impl import (
    compile_qiskit_three_manifold_invariants,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.qrisp_impl import (
    compile_qrisp_three_manifold_invariants,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class ThreeManifoldInvariants(QuantumSubroutine):
    """Reusable subroutine implementing *Three-manifold Invariants* from the Quantum Algorithm Zoo
    (`three_manifold_invariants`).

    Supports additive quantum approximations of:
    - **Turaev–Viro Invariant** $\\mathrm{TV}_{\\mathcal{C}}(M) = |Z_{\\mathcal{C}}(M)|^2$ on **Heegaard splittings**
      $M = H_g \\cup_h H_g$ ($\\mathsf{BQP}$-complete [Alagic, Jordan, König & Reichardt, Zoo #129]) and
      tetrahedral **triangulations** [Turaev & Viro (1992); Kauffman & Lomonaco, Zoo #115].
    - **Witten–Reshetikhin–Turaev (WRT) Invariant** $\\tau_r(M_L)$ on **Dehn surgery presentations**
      via Kirby $\\Omega$-color $q$-deformed $SU(2)_q$ quantum spin networks [Garnerone, Marzuoli & Rasetti, Zoo #114].
    - **Mapping Torus Invariants** $Z_{\\mathcal{C}}(M_h) = \\mathrm{Tr}_{\\mathcal{H}(\\Sigma_g)}(\\rho_{\\mathcal{C}}(h))$
      ($\\mathsf{DQC1}$-complete on one clean qubit [Jordan & Alagic (2011)]).
    - **Dijkgraaf–Witten Finite-Group Gauge Invariants** $Z_{\\mathrm{DW}}^{G, \\omega}(M)$ [Dijkgraaf & Witten (1990)].
    - **3-Manifold Cohomology Betti Numbers** $b_p(M) = \\dim H^p(M; \\mathbb{R})$ via supersymmetric
      de Rham–Hodge Laplacians + QPE / Single-Ancilla GQSP [Cade & Crichigno, Zoo #510].
    """

    algorithm_slug = "three_manifold_invariants"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_three_manifold_invariants,
        "cirq": compile_cirq_three_manifold_invariants,
        "pennylane": compile_pennylane_three_manifold_invariants,
        "qrisp": compile_qrisp_three_manifold_invariants,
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
    ThreeManifoldInvariants.algorithm_slug,
    ThreeManifoldInvariants,
)
