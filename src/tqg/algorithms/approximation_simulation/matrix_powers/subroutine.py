"""Language-dispatching QuantumSubroutine node for *Matrix Powers* (`matrix_powers`)."""

from __future__ import annotations

import importlib.util
from typing import Callable

from tqg.algorithms.approximation_simulation.matrix_powers.cirq_impl import (
    compile_cirq_matrix_powers,
)
from tqg.algorithms.approximation_simulation.matrix_powers.pennylane_impl import (
    compile_pennylane_matrix_powers,
)
from tqg.algorithms.approximation_simulation.matrix_powers.qiskit_impl import (
    compile_qiskit_matrix_powers,
)
from tqg.algorithms.approximation_simulation.matrix_powers.qrisp_impl import (
    compile_qrisp_matrix_powers,
)
from tqg.config import TQGConfig
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.zoo.catalog import ZooRegistry


class MatrixPowers(QuantumSubroutine):
    """Reusable subroutine implementing *Matrix Powers* from the Quantum Algorithm Zoo
    (`matrix_powers`).

    Supports quantum approximations and state actions across all paradigms in the Zoo entry
    and quantum linear-algebra literature:
    - **Janzing–Wocjan $\\mathsf{PromiseBQP}$-Complete Diagonal & Off-Diagonal Matrix Powers**
      $(A^m)_{ii}$ and $(A^m)_{ij}$ via unwrapped Quantum Phase Estimation (`janzing_wocjan_qpe`)
      [Janzing & Wocjan (2007), Zoo #60].
    - **Quadratically Accelerated Truncated Chebyshev Single-Ancilla GQSP / QSVT**
      $P_d(W) \\approx (A/\\alpha)^m$ in $d = \\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$ walk steps
      (`chebyshev_qsvt_walk`, `exact_chebyshev_walk_lcu`, `block_encoding_power_interferometer`)
      [Childs, Kothari & Somma, Zoo #263; Gilyén et al., Zoo #433; Chakraborty, Gilyén & Jeffery 2019;
      Motlagh & Wiebe 2024].
    - **Control-Free ``PREP`` / ``PREP^\\dagger``-Conjugated Pauli-Algebra & Cauchy-Fourier LCUs**
      (`cfree_prep_pauli_lcu`, `fourier_cauchy_lcu`) supporting both Hermitian and non-Hermitian
      matrices and differentiable `SymPy` characteristic functions [Berry et al., Zoo #244].
    - **One-Clean-Qubit ($\\mathsf{DQC1}$) Normalized Matrix-Power & Schatten-$m$ Traces**
      $\\frac{1}{N}\\mathrm{Tr}(A^m)$ (`dqc1_schatten_trace`) [Cade & Montanaro 2018; Zoo #527].
    - **Jordan–Wielandt Chiral Hermitian Dilation for Non-Hermitian Singular-Value Powers**
      $((A^\\dagger A)^k)_{ij}$ & $(A(A^\\dagger A)^k)_{ij}$ (`jordan_wielandt_svd_power`) [HHL, Zoo #104; QSVT, Zoo #433].
    - **Szegedy Random-Walk Mixing Discrepancies & Coherent QAE**
      $(P^m)_{i,j} - (P^m)_{i',j}$ (`szegedy_random_walk_power` [Zoo #58]) and Heisenberg-limited
      `qae_matrix_power` [Zoo #18].
    """

    algorithm_slug = "matrix_powers"
    zoo_category = "Approximation and Simulation Algorithms"
    supported_source_languages = ("qiskit", "cirq", "pennylane", "qrisp")

    _engines: dict[str, Callable[[TQGConfig], CompiledSubroutine]] = {
        "qiskit": compile_qiskit_matrix_powers,
        "cirq": compile_cirq_matrix_powers,
        "pennylane": compile_pennylane_matrix_powers,
        "qrisp": compile_qrisp_matrix_powers,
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
    MatrixPowers.algorithm_slug,
    MatrixPowers,
)
