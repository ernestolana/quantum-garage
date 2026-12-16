"""Language-dispatching QuantumSubroutine node for *Lattice Problems by Filtering*
(`lattice_problems_by_filtering` / `lattice_filtering`).
"""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.optimization_numerics_ml.lattice_filtering.cirq_impl import (
    compile_cirq_lattice_filtering,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.pennylane_impl import (
    compile_pennylane_lattice_filtering,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.qiskit_impl import (
    compile_qiskit_lattice_filtering,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.qrisp_impl import (
    compile_qrisp_lattice_filtering,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import ALGO_SLUG
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class LatticeProblemsByFiltering(QuantumSubroutine):
    """Reusable subroutine implementing *Lattice Problems by Filtering* from the
    Quantum Algorithm Zoo (`lattice_problems_by_filtering` / `lattice_filtering`).

    Supports quantum synthesis and exact mathematical verification across all cited
    Zoo references:
    - **Gram–Schmidt Quantum Filtering for $\\mathsf{S|LWE\\rangle}$ & $\\mathsf{C|LWE\\rangle}$**
      $U_y = \\sum_{j=0}^{q-1} |j\\rangle\\langle \\alpha_{y,j}|$ for full-rank bounded-uniform &
      discrete Laplace profiles ($\\eta = \\min_z |\\widehat{f}(z)| > 0$) and rank-deficient
      ($r = 2B+1 = q - c$) Arora–Ge polynomial filtering [Chen, Liu & Zhandry, EUROCRYPT 2022 [498]].
    - **Short Integer Solution ($\\mathrm{SIS}^\\infty_{n, m, q, \\beta}$ & Binary $\\mathbb{F}_3$-$\\mathrm{SIS}$)**
      via dual $\\mathsf{C|LWE\\rangle}$ superpositions, coherent secret uncomputation
      ($\\sum_{\\mathbf{u}} |\\phi_{\\mathbf{u}}\\rangle|\\mathbf{u}\\rangle \\mapsto |\\Psi_{\\mathrm{C|LWE\\rangle}}\\rangle|\\mathbf{0}\\rangle$),
      $1 - \\frac{1}{2\\beta+1}$ Householder rejection, and inverse $\\mathrm{QFT}_q^{\\otimes m}$ [CLZ22 [498]; Regev [78]].
    - **Extrapolated Dihedral Coset Problem ($\\mathrm{EDCP}_{n, m, q, D} \\to \\mathsf{S|LWE\\rangle}$)**
      via $\\mathrm{QFT}_q \\otimes \\mathrm{QFT}_q^{\\otimes n}$ dualization and NGSO filtering [CLZ22 [498]].
    - **Primal–Dual Lattice QFT & Bounded Distance Decoding / $\\mathrm{coGAPSVP}$ Coset Overlaps**
      via Aharonov–Ta-Shma coset-shift interferometry and Regev's zero-Toffoli dual-lattice
      phase-kickback witness [Regev, FOCS 2002 [78]; Aharonov & Ta-Shma, STOC 2003 [5]].
    """

    algorithm_slug = ALGO_SLUG
    zoo_category = "Optimization, Numerics, and Machine Learning"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_lattice_filtering,
        "cirq": compile_cirq_lattice_filtering,
        "pennylane": compile_pennylane_lattice_filtering,
        "qrisp": compile_qrisp_lattice_filtering,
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


LatticeFiltering = LatticeProblemsByFiltering

ZooRegistry.register_subroutine(
    LatticeProblemsByFiltering.algorithm_slug,
    LatticeProblemsByFiltering,
)
