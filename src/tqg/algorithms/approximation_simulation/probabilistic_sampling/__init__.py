"""Probabilistic Sampling subroutine package (`tqg.algorithms.approximation_simulation.probabilistic_sampling`)."""

from tqg.algorithms.approximation_simulation.probabilistic_sampling.common import (
    aggregate_qubit_probs_to_fock_distribution,
    build_symmetric_boson_statevector_big,
    compute_distribution_diagnostics,
    compute_linear_xeb,
    compute_total_variation_distance,
    decompose_unitary_clements_beamsplitters,
    evaluate_boson_sampling_exact,
    evaluate_forrelation_exact,
    evaluate_iqp_distribution_exact,
    evaluate_log_concave_exact,
    evaluate_rcs_distribution_exact,
    ryser_permanent,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
    ProbabilisticSamplingHyperparams,
    ProbabilisticSamplingParams,
    analyze_probabilistic_sampling,
    compute_log_concave_annealing_schedule,
    estimate_probabilistic_sampling_complexity_profile,
    evaluate_shepherd_bremner_matroid_bias,
    resolve_probabilistic_sampling_specification,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.subroutine import (
    ProbabilisticSampling,
)

__all__ = [
    "ProbabilisticSampling",
    "ProbabilisticSamplingParams",
    "ProbabilisticSamplingHyperparams",
    "analyze_probabilistic_sampling",
    "compute_log_concave_annealing_schedule",
    "estimate_probabilistic_sampling_complexity_profile",
    "evaluate_shepherd_bremner_matroid_bias",
    "resolve_probabilistic_sampling_specification",
    "ryser_permanent",
    "decompose_unitary_clements_beamsplitters",
    "build_symmetric_boson_statevector_big",
    "aggregate_qubit_probs_to_fock_distribution",
    "compute_linear_xeb",
    "compute_total_variation_distance",
    "compute_distribution_diagnostics",
    "evaluate_iqp_distribution_exact",
    "evaluate_boson_sampling_exact",
    "evaluate_rcs_distribution_exact",
    "evaluate_forrelation_exact",
    "evaluate_log_concave_exact",
]
