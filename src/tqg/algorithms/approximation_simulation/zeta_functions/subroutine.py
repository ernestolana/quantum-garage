"""Language-dispatching QuantumSubroutine node for *Zeta Functions* (`zeta_functions`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.zeta_functions.cirq_impl import (
    compile_cirq_zeta_functions,
)
from tqg.algorithms.approximation_simulation.zeta_functions.pennylane_impl import (
    compile_pennylane_zeta_functions,
)
from tqg.algorithms.approximation_simulation.zeta_functions.qiskit_impl import (
    compile_qiskit_zeta_functions,
)
from tqg.algorithms.approximation_simulation.zeta_functions.qrisp_impl import (
    compile_qrisp_zeta_functions,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class ZetaFunctions(QuantumSubroutine):
    """Reusable subroutine implementing *Zeta Functions* from the Quantum Algorithm Zoo
    (`zeta_functions`).

    Supports quantum evaluations and approximations across all paradigms in the Zoo entry
    and arithmetic-geometry / spectral-zeta literature:
    - **Kedlaya's $\\mathrm{poly}(\\log p, r, g)$ Curve Zeta Algorithm** via Abelian Hidden Subgroup /
      QFT period-finding on $\\mathrm{Jac}(C)(\\mathbb{F}_{q^r})$ and effective Fried cyclic resultant
      reconstruction of $Q_C(T)$ [Kedlaya (2006), Zoo #64].
    - **Unitary Frobenius Cohomology Interferometers, $\\mathsf{DQC1}$ Traces & Eigenphase QPE**
      encoding Weil reciprocal eigenvalues $\\alpha_j / \\sqrt{q} = e^{\\pm i \\theta_j}$ on $2 + \\lceil\\log_2 g\\rceil$
      qubits with zero Toffolis and symbolic ``SymPy`` differentiation [van Dam (2004), Zoo #87; Weil (1948)].
    - **Fermat & Diagonal Curve Zeta Functions via Quantum Gauss & Jacobi Sums** in $\\mathrm{poly}(\\log q)$
      gates [van Dam (2004), Zoo #87; van Dam & Seroussi (2002), Zoo #109; Weil (1949)].
    - **Orthogonal Additive-Character & Coherent Grover-QAE Point Counting** over $\\mathbb{F}_{q^r}$
      and LCU block-encodings of $Q_C(T)$ [Brassard et al., Zoo #18].
    - **Borwein-Accelerated Primon Riemann $\\zeta(s)$ & Dirichlet $\\eta(s)$ Evaluators** on the
      critical line $\\mathrm{Re}(s) = \\frac{1}{2}$, plus **Ihara–Bass Non-Backtracking Graph Zeta Walks**
      certifying the Ramanujan Graph Riemann Hypothesis [van Dam, Zoo #87; Borwein (2000); Bass (1992)].
    """

    algorithm_slug = "zeta_functions"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_zeta_functions,
        "cirq": compile_cirq_zeta_functions,
        "pennylane": compile_pennylane_zeta_functions,
        "qrisp": compile_qrisp_zeta_functions,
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
    ZetaFunctions.algorithm_slug,
    ZetaFunctions,
)
