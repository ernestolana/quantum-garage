"""Quantum Algorithm Zoo subroutine implementations."""

from tqg.algorithms.algebraic_number_theoretic import (
    GroupRepresentations,
    MatrixElementsAndMultiplicityCoefficientsOfGroupRepresentations,
    PellsEquation,
    PrincipalIdeal,
)
from tqg.algorithms.approximation_simulation import (
    HamiltonianSimulation,
    KnotInvariants,
    PreparingEigenstatesAndThermalStates,
    QuantumChaosAndDynamicalCorrelations,
    ThreeManifoldInvariants,
)
from tqg.algorithms.optimization_numerics_ml import (
    LatticeFiltering,
    LatticeProblemsByFiltering,
)

__all__ = [
    "GroupRepresentations",
    "MatrixElementsAndMultiplicityCoefficientsOfGroupRepresentations",
    "PellsEquation",
    "PrincipalIdeal",
    "HamiltonianSimulation",
    "KnotInvariants",
    "PreparingEigenstatesAndThermalStates",
    "QuantumChaosAndDynamicalCorrelations",
    "ThreeManifoldInvariants",
    "LatticeFiltering",
    "LatticeProblemsByFiltering",
]
