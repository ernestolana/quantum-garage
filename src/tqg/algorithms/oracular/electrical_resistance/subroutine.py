"""Language-dispatching QuantumSubroutine node for *Electrical Resistance* (`electrical_resistance`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.oracular.electrical_resistance.cirq_impl import (
    compile_cirq_electrical_resistance,
)
from tqg.algorithms.oracular.electrical_resistance.pennylane_impl import (
    compile_pennylane_electrical_resistance,
)
from tqg.algorithms.oracular.electrical_resistance.qiskit_impl import (
    compile_qiskit_electrical_resistance,
)
from tqg.algorithms.oracular.electrical_resistance.qrisp_impl import (
    compile_qrisp_electrical_resistance,
)
from tqg.algorithms.oracular.electrical_resistance.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class ElectricalResistance(QuantumSubroutine):
    """Reusable subroutine implementing *Electrical Resistance* from the Quantum Algorithm Zoo
    (`electrical_resistance`).

    Supports quantum approximations and exact mathematical certifications across all paradigms
    in the Zoo entry and electrical-network / quantum-walk / QSVT literature:
    - **Wang's Augmented-Hyperedge Szegedy Quantum Walk** $U_{\\mathrm{Wang}} = (I - 2 A A^\\dagger)(2 B B^\\dagger - I)$
      running in $\\mathrm{poly}(\\log n, d, c, 1/\\phi, 1/\\epsilon)$ time [Wang, *QIC* 17, 987–1026 (2017) [Zoo #210]].
    - **Ito & Jeffery's Approximate Span Program in the Adjacency Query Model**
      $U(\\mathcal{P}^\\beta, G) = R_{\\ker \\tilde{A}_{\\beta, K_n}} R_{H(G)}$ certifying $st$-connectivity and
      witness size $w_+(G) = \\frac{1}{2} R_{s,t}(G)$ [Ito & Jeffery, *Algorithmica* 81, 2158–2195 (2019) [Zoo #280]].
    - **Wang–HHL & $\\mathcal{O}(\\kappa \\log(1/\\epsilon))$ Chebyshev-QSVT Sparse Graph-Laplacian Solvers**
      $L_G \\mathbf{v} = \\mathbf{i}_{\\mathrm{ext}}$ for effective resistance, Joule power, signed node voltages,
      and signed edge currents [HHL09 [Zoo #104]; CKS17 [Zoo #263]; GSLW19 [Zoo #433]].
    - **Thomson Electrical Flow State Tomography, Zero-Toffoli Walsh–Hadamard $Q_q$ / $\\mathbb{Z}_2^q$ Cayley
      Diagonalizers, Kron Schur-Complement 2-Terminal Reducers, Schwinger Heat-Kernel Propagators,
      $\\mathsf{DQC1}$ Foster Leverage Traces, and Coherent Grover-QAE** [Zoo #18].
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Oracular Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_electrical_resistance,
        "cirq": compile_cirq_electrical_resistance,
        "pennylane": compile_pennylane_electrical_resistance,
        "qrisp": compile_qrisp_electrical_resistance,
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
    ElectricalResistance.algorithm_slug,
    ElectricalResistance,
)
