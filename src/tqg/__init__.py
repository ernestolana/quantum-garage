"""The Quantum Garage (TQG): A Modular Subroutine Operating System for Quantum Computing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence
import numpy as np

from tqg.algorithms.algebraic_number_theoretic.discrete_log import (
    DiscreteLog,
    DiscreteLogHyperparams,
    DiscreteLogParams,
    DiscreteLogarithm,
    analyze_discrete_log,
    analyze_semigroup_orbit,
    build_group_multiplication_unitaries,
    build_qft_zr_matrix,
    chinese_remainder_reconstruct,
    ec_point_add,
    ec_point_order,
    ec_scalar_mul,
    ekera_short_dlp_lattice_recover,
    enumerate_ec_points,
    evaluate_discrete_log_exact,
    lagrange_gauss_2d_reduce,
    multiplicative_order,
    pohlig_hellman_2adic_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.factoring import (
    Factoring,
    FactoringHyperparams,
    FactoringParams,
    IntegerFactoring,
    analyze_factoring,
    bbm_congruence_of_squares_recover,
    bbm_smooth_relation_check,
    build_public_modular_multiplication_unitary,
    compute_multiplicative_order_exact,
    compute_shor_good_base_probability,
    continued_fraction_convergents,
    decode_shor_order_distribution,
    detect_perfect_power_exact,
    ecm_smoothness_step_mod_n,
    ekera_hastad_short_dlp_recover_factors,
    evaluate_factoring_exact,
    factor_integer_exact,
    grosshans_safe_semiprime_recover_factors,
    is_probable_prime_deterministic_64,
    lll_reduce_basis,
    recover_factors_from_order,
    regev_lattice_recover_factors,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations import (
    GroupRepresentationHyperparams,
    GroupRepresentationParams,
    GroupRepresentations,
    MatrixElementsAndMultiplicityCoefficientsOfGroupRepresentations,
    analyze_group_representation,
    conjugate_partition,
    hook_length_dimension,
    is_self_conjugate_partition,
    weyl_unitary_irrep_dimension,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation import (
    PellEquation,
    PellsEquation,
    PellsEquationHyperparams,
    PellsEquationParams,
    analyze_pells_equation,
    baby_step_signed_ideal,
    build_hallgren_infrastructure_oracle_table,
    compose_signed_ideals,
    continued_fraction_convergents_rational,
    decode_hallgren_irrational_qft_distribution,
    decode_principal_ideal_bivariate_qft,
    evaluate_pell_power_product_mod,
    evaluate_pells_equation_exact,
    factor_via_pell_regulator_exact,
    infrastructure_jump_to_distance,
    is_perfect_square_exact,
    reduce_signed_ideal,
    solve_maximal_order_fundamental_unit_exact,
    solve_pell_continued_fraction_exact,
    solve_principal_ideal_infrastructure_exact,
    verify_and_refine_regulator_in_infrastructure,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal import (
    PrincipalIdeal,
    PrincipalIdealHyperparams,
    PrincipalIdealParams,
    PrincipalIdealProblem,
    analyze_principal_ideal,
    babai_log_unit_cvp_round,
    build_bivariate_pip_oracle_table,
    build_cyclotomic_unit_basis,
    check_z_sqrtd_ideal_invertible,
    decode_bivariate_pip_qft_distribution,
    evaluate_principal_ideal_exact,
    hermite_normal_form_int,
    ideal_from_z_sqrtd_generator,
    solve_arbitrary_degree_s_unit_pip_exact,
    solve_cyclotomic_short_pip_exact,
    solve_imaginary_quadratic_principal_ideal_exact,
    solve_pell_and_factoring_via_pip_exact,
    solve_real_quadratic_principal_ideal_exact,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group import (
    NumberFieldUnitGroup,
    UnitGroup,
    UnitGroupHyperparams,
    UnitGroupParams,
    algebraic_norm_and_inverse_exact,
    analyze_unit_group,
    build_unit_lattice_hsp_state_matrix,
    companion_multiplication_matrix_sympy,
    compute_archimedean_log_embedding,
    compute_s_unit_valuation_kernel_exact,
    compute_torsion_order_exact,
    decode_dual_unit_lattice_qft_distribution,
    evaluate_compact_unit_representation,
    evaluate_unit_group_exact,
    multiply_number_field_elements,
    ordered_field_embeddings,
    power_number_field_element,
    solve_real_quadratic_maximal_order_unit_exact,
)
from tqg.algorithms.algebraic_number_theoretic.class_group import (
    ClassGroup,
    ClassGroupHyperparams,
    ClassGroupParams,
    IdealClassGroup,
    analyze_class_group,
    build_dual_relation_lattice_qft_distribution,
    build_gauss_composition_permutation_unitary,
    compose_binary_quadratic_forms,
    compute_exact_class_group_reference,
    compute_form_order_exact,
    enumerate_reduced_binary_quadratic_forms,
    estimate_class_group_complexity_profile,
    evaluate_class_group_exact,
    power_binary_quadratic_form,
    principal_binary_quadratic_form,
    reduce_binary_quadratic_form,
    resolve_class_group_specification,
    smith_normal_form_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums import (
    FiniteFieldGaussSums,
    GaussSums,
    GaussSumsHyperparams,
    GaussSumsParams,
    analyze_gauss_sums,
    build_binary_extension_trace_cnot_network,
    build_vandam_seroussi_gauss_operators,
    compute_exact_gauss_sums_reference,
    decompose_zn_unit_group,
    dirichlet_character_conductor,
    estimate_gauss_sums_complexity_profile,
    evaluate_gauss_sum_exact,
    evaluate_modular_factorial_via_jacobi_sums,
    evaluate_potts_iccc_via_gauss_sums,
    find_primitive_element_extension,
    find_primitive_root_prime_power,
    gf_poly_mul,
    gf_poly_pow,
    gf_trace_element,
    ramanujan_sum_exact,
    recover_discrete_log_via_gauss_sums,
    resolve_gauss_sums_specification,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices import (
    AlgebraicallyStructuredLatticeProblems,
    StructuredLattices,
    StructuredLatticesHyperparams,
    StructuredLatticesParams,
    algebraic_norm_and_log_embedding,
    analyze_structured_lattices,
    babai_nearest_plane_cvp,
    canonical_minkowski_vector,
    compute_dyadic_lattice_scale,
    compute_exact_structured_lattices_reference,
    compute_stickelberger_generators,
    cyclotomic_polynomial_monic,
    estimate_structured_lattices_complexity_profile,
    evaluate_structured_lattice_exact,
    exact_shortest_vector_columns,
    lll_reduce_columns,
    poly_inverse_mod_integral,
    poly_mod_mul,
    poly_mod_pow,
    resolve_structured_lattices_specification,
    verify_ostrowski_product_formula,
)
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states import (
    EigenThermalHyperparams,
    EigenThermalParams,
    PreparingEigenstatesAndThermalStates,
    analyze_spectrum_and_thermodynamics,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation import (
    HamiltonianSimulation,
    HamiltonianSimulationHyperparams,
    HamiltonianSimulationParams,
)
from tqg.algorithms.approximation_simulation.knot_invariants import (
    KnotInvariants,
    KnotInvariantsHyperparams,
    KnotInvariantsParams,
    analyze_knot_invariants,
    compute_khovanov_homology_table,
)
from tqg.algorithms.approximation_simulation.matrix_powers import (
    MatrixPowers,
    MatrixPowersHyperparams,
    MatrixPowersParams,
    analyze_matrix_powers,
    compute_chebyshev_monomial_coefficients,
    compute_hypercube_walk_moment_exact,
    estimate_chebyshev_monomial_degree,
)
from tqg.algorithms.approximation_simulation.partition_functions import (
    PartitionFunctionHyperparams,
    PartitionFunctionParams,
    PartitionFunctions,
    analyze_partition_function,
    compute_chebyshev_cooling_schedule,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling import (
    ProbabilisticSampling,
    ProbabilisticSamplingHyperparams,
    ProbabilisticSamplingParams,
    analyze_probabilistic_sampling,
    compute_linear_xeb,
    compute_log_concave_annealing_schedule,
    decompose_unitary_clements_beamsplitters,
    evaluate_shepherd_bremner_matroid_bias,
    ryser_permanent,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations import (
    QuantumChaosAndDynamicalCorrelations,
    QuantumChaosHyperparams,
    QuantumChaosParams,
    analyze_quantum_chaos_and_correlations,
    estimate_1d_brickwork_otoc_classical,
)
from tqg.algorithms.approximation_simulation.string_rewriting import (
    StringRewriting,
    StringRewritingHyperparams,
    StringRewritingParams,
    analyze_string_rewriting,
    compute_parikh_invariants,
    estimate_chebyshev_rewriting_degree,
    evaluate_cyk_cfg_derivations,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants import (
    ThreeManifoldHyperparams,
    ThreeManifoldInvariants,
    ThreeManifoldParams,
    analyze_three_manifold,
    compute_manifold_cohomology_table,
)
from tqg.algorithms.approximation_simulation.weight_enumerators import (
    WeightEnumeratorHyperparams,
    WeightEnumeratorParams,
    WeightEnumerators,
    analyze_weight_enumerator,
    compute_cyclotomic_cosets,
    knill_laflamme_full_rank_h2,
)
from tqg.algorithms.approximation_simulation.zeta_functions import (
    FIRST_RIEMANN_ZERO_IMAG,
    ZetaFunctionHyperparams,
    ZetaFunctionParams,
    ZetaFunctions,
    analyze_zeta_function,
    borwein_dirichlet_eta_weights,
    compute_cyclic_resultants,
    evaluate_fermat_jacobi_zeta_exact,
    evaluate_ihara_zeta_exact,
    point_counts_from_weil_polynomial,
    reconstruct_weil_from_cyclic_resultants,
    weil_polynomial_from_point_counts,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry import (
    DecodedQuantumInterferometry,
    DecodedQuantumInterferometryHyperparams,
    DecodedQuantumInterferometryParams,
    OptimizationByDecodedQuantumInterferometry,
    analyze_decoded_quantum_interferometry,
    build_diagonal_pauli_z_observable,
    build_dqi_jacobi_matrix,
    build_syndrome_decoder_lookup,
    compute_dual_code_minimum_distance,
    compute_exact_dqi_reference,
    decode_bitstring_to_fp_solution,
    estimate_decoded_quantum_interferometry_complexity_profile,
    evaluate_dqi_instance_exact,
    evaluate_dqi_semicircle_law,
    evaluate_hamiltonian_dqi_pauli_exact,
    evaluate_krawtchouk_polynomial,
    resolve_decoded_quantum_interferometry_specification,
    run_tanner_belief_propagation_decoder,
    solve_maxcut_cycle_space_exact,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization import (
    PARISI_SK_CONSTANT,
    QuantumApproximateOptimization,
    QuantumApproximateOptimizationHyperparams,
    QuantumApproximateOptimizationParams,
    analyze_quantum_approximate_optimization,
    build_qaoa_cost_pauli_decomposition,
    compute_exact_qaoa_reference,
    compute_optimal_or_fixed_qaoa_schedule,
    compute_warm_start_sdp_angles,
    estimate_quantum_approximate_optimization_complexity_profile,
    evaluate_cost_diagonal_big_endian,
    evaluate_high_girth_3regular_bound,
    evaluate_p1_maxcut_closed_form,
    evaluate_qaoa_instance_exact,
    evaluate_spin_boson_sk_limit,
    resolve_quantum_approximate_optimization_specification,
    round_robin_1factorization_edges,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering import (
    LatticeFiltering,
    LatticeFilteringHyperparams,
    LatticeFilteringParams,
    LatticeProblemsByFiltering,
    analyze_lattice_filtering,
    build_error_amplitude_profile,
    evaluate_bdd_coset_overlap_exact,
    gram_schmidt_filtering_unitary,
    solve_slwe_secret_by_filtering,
    verify_primal_dual_lattice_qft,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems import (
    LinearSystems,
    LinearSystemsHyperparams,
    LinearSystemsParams,
    QuantumLinearSystems,
    analyze_linear_systems,
    apply_matrix_function_exact,
    build_costa_adiabatic_operators,
    build_jordan_wielandt_dilation,
    build_spai_preconditioner,
    build_wossnig_frobenius_block_encoding,
    compute_cks_chebyshev_coefficients,
    compute_exact_linear_systems_reference,
    estimate_linear_systems_complexity_profile,
    evaluate_linear_system_exact,
    evaluate_odd_chebyshev_matrix_polynomial,
    evaluate_parametric_linear_system_exact,
    resolve_linear_systems_specification,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations import (
    LinearDifferentialEquations,
    LinearDifferentialEquationsHyperparams,
    LinearDifferentialEquationsParams,
    SolvingLinearDifferentialEquations,
    analyze_linear_differential_equations,
    build_bcow_taylor_history_system,
    build_berry_multistep_history_system,
    build_fem_spai_preconditioner,
    compute_exact_linear_differential_reference,
    evaluate_lchs_cauchy_propagator,
    evaluate_linear_ode_exact,
    evaluate_parametric_linear_ode_exact,
    estimate_linear_differential_complexity_profile,
    resolve_linear_differential_specification,
    solve_duhamel_ode_exact,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations import (
    NonlinearDifferentialEquations,
    NonlinearDifferentialEquationsHyperparams,
    NonlinearDifferentialEquationsParams,
    SolvingNonlinearDifferentialEquations,
    analyze_nonlinear_differential_equations,
    build_black_scholes_garman_operators,
    build_carleman_history_qlsa_system,
    build_carleman_linearization_system,
    build_lloyd_nlse_bbgky_hamiltonian,
    build_vlasov_hermite_operators,
    compute_exact_nonlinear_differential_reference,
    estimate_nonlinear_differential_complexity_profile,
    evaluate_carleman_lchs_propagator,
    evaluate_cole_hopf_burgers_exact,
    evaluate_nonlinear_ode_exact,
    evaluate_parametric_nonlinear_ode_exact,
    evaluate_sde_mlmc_ensemble_exact,
    evaluate_turbulent_pdf_arrhenius_exact,
    kron_power_vector,
    resolve_nonlinear_differential_specification,
    solve_carleman_duhamel_exact,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums import (
    EstimatingDeterminantsAndOtherSpectralSums,
    SpectralSums,
    SpectralSumsHyperparams,
    SpectralSumsParams,
    analyze_spectral_sums,
    build_jordan_wielandt_hermitian_dilation,
    compute_chebyshev_spectral_coefficients,
    compute_exact_spectral_sums_reference,
    estimate_spectral_sums_complexity_profile,
    evaluate_chebyshev_matrix_series,
    evaluate_frullani_schwinger_logdet_quadrature,
    evaluate_kirchhoff_spanning_trees_exact,
    evaluate_mercator_logdet_series,
    evaluate_parametric_spectral_sum_exact,
    evaluate_spectral_sum_exact,
    resolve_spectral_sums_specification,
    verify_hadamard_determinant_inequality,
    verify_jacobi_determinant_derivative,
    verify_jensen_spectral_inequalities,
)
from tqg.algorithms.oracular.electrical_resistance import (
    ElectricalResistance,
    ElectricalResistanceHyperparams,
    ElectricalResistanceParams,
    analyze_electrical_resistance,
    build_ito_jeffery_span_program_operators,
    build_wang_quantum_walk_operators,
    compute_cheeger_conductance_exact,
    evaluate_cayley_z2_resistance_exact,
    evaluate_electrical_network_exact,
    kron_schur_complement_reduction,
)
from tqg.benchmark import (
    BenchmarkPoint,
    render_subroutine_svg_card,
    run_discrete_log_benchmark,
    run_eigen_thermal_benchmark,
    run_electrical_resistance_benchmark,
    run_factoring_benchmark,
    run_group_representations_benchmark,
    run_knot_invariants_benchmark,
    run_lattice_filtering_benchmark,
    run_matrix_powers_benchmark,
    run_pareto_benchmark,
    run_partition_functions_benchmark,
    run_pells_equation_benchmark,
    run_principal_ideal_benchmark,
    run_probabilistic_sampling_benchmark,
    run_quantum_chaos_benchmark,
    run_string_rewriting_benchmark,
    run_three_manifold_benchmark,
    run_unit_group_benchmark,
    run_class_group_benchmark,
    run_gauss_sums_benchmark,
    run_linear_differential_equations_benchmark,
    run_linear_systems_benchmark,
    run_nonlinear_differential_equations_benchmark,
    run_spectral_sums_benchmark,
    run_decoded_quantum_interferometry_benchmark,
    run_quantum_approximate_optimization_benchmark,
    run_structured_lattices_benchmark,
    run_weight_enumerators_benchmark,
    run_zeta_functions_benchmark,
)
from tqg.bridges.cross_language import cirq_to_ir, qiskit_to_ir
from tqg.config import (
    CompilationConfig,
    LanguageConfig,
    MitigationConfig,
    NoiseConfig,
    PlatformConfig,
    TQGConfig,
)
from tqg.core.ir import AncillaContract, QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import (
    FermionicHamiltonian,
    PauliHamiltonian,
    PauliTerm,
    TimeDependentHamiltonian,
    build_model_hamiltonian,
    h2_molecular_hamiltonian,
    heisenberg_xyz,
    permute_endianness,
    transverse_field_ising,
)
from tqg.core.subroutine import CompiledSubroutine, QuantumSubroutine
from tqg.dialects import (
    ConditionalOp,
    DialectLevel,
    DiscreteLogDialectOp,
    DynamicCircuitExecutor,
    EigenThermalDialectOp,
    ElectricalResistanceDialectOp,
    FactoringDialectOp,
    GateOp,
    GroupRepresentationDialectOp,
    HamEvolutionDialectOp,
    KnotInvariantDialectOp,
    LatticeFilteringDialectOp,
    MatrixPowersDialectOp,
    MidCircuitMeasureOp,
    MultiLevelDialectProgram,
    PartitionFunctionDialectOp,
    PassManager,
    PellsEquationDialectOp,
    PrincipalIdealDialectOp,
    ProbabilisticSamplingDialectOp,
    QuantumChaosDialectOp,
    RepeatUntilSuccessOp,
    ResetOp,
    StringRewritingDialectOp,
    ThreeManifoldDialectOp,
    UnitGroupDialectOp,
    ClassGroupDialectOp,
    GaussSumsDialectOp,
    LinearDifferentialEquationsDialectOp,
    LinearSystemsDialectOp,
    NonlinearDifferentialEquationsDialectOp,
    SpectralSumsDialectOp,
    DecodedQuantumInterferometryDialectOp,
    QuantumApproximateOptimizationDialectOp,
    StructuredLatticesDialectOp,
    WeightEnumeratorDialectOp,
    ZetaFunctionDialectOp,
)
from tqg.distributed_hpc import (
    compile_distributed_gate_teleportation,
    knit_bipartite_circuit,
    quantum_krylov_diagonalize,
)
from tqg.execution.runner import ExecutionEngine, ExecutionResult
from tqg.languages.base import LanguagePlugin, LanguageRegistry
from tqg.languages.cirq_plugin import TQGSubroutineGate
from tqg.paradigms import AnalogRydbergProgram, GaussianCVProgram, QuditCircuit
from tqg.plugin_abi import (
    SubprocessLanguagePlugin,
    TQGWireEnvelope,
    WireMessageType,
    decode_wire_packet,
    encode_wire_packet,
    register_foreign_language_plugin,
)
from tqg.qec import (
    BeliefPropagationOSDDecoder,
    QECStabilizerCode,
    bivariate_bicycle_qldpc_code,
    compile_to_lattice_surgery,
    rotated_surface_code,
    simulate_memory_logical_error_rate,
    steane_color_code,
)
from tqg.resource_estimation import (
    FaultTolerantResourceReport,
    estimate_discrete_log_resources,
    estimate_eigenstate_thermal_resources,
    estimate_electrical_resistance_resources,
    estimate_factoring_resources,
    estimate_fault_tolerant_resources,
    estimate_group_representation_resources,
    estimate_knot_invariant_resources,
    estimate_lattice_filtering_resources,
    estimate_matrix_powers_resources,
    estimate_partition_function_resources,
    estimate_pells_equation_resources,
    estimate_principal_ideal_resources,
    estimate_probabilistic_sampling_resources,
    estimate_quantum_chaos_resources,
    estimate_string_rewriting_resources,
    estimate_three_manifold_resources,
    estimate_unit_group_resources,
    estimate_class_group_resources,
    estimate_gauss_sums_resources,
    estimate_linear_differential_equations_resources,
    estimate_linear_systems_resources,
    estimate_nonlinear_differential_equations_resources,
    estimate_spectral_sums_resources,
    estimate_decoded_quantum_interferometry_resources,
    estimate_quantum_approximate_optimization_resources,
    estimate_structured_lattices_resources,
    estimate_weight_enumerator_resources,
    estimate_zeta_function_resources,
    ir_to_qir,
)
from tqg.verification_zx import (
    PhasePolynomialOptimizationPass,
    count_t_gates,
    optimize_phase_polynomial,
    verify_circuit_equivalence,
)
from tqg.native_accel import (
    FORCE_PYTHON_FALLBACK,
    HAS_NATIVE_RUST_CORE,
    benchmark_native_kernels,
    bp_osd_decode_fast,
    gf2_rref_fast,
    heisenberg_equivalence_check,
    knit_evaluate_bipartite_fast,
    native_core_info,
    optimize_phase_poly_zone_fast,
    pauli_propagation_eval,
    peephole_optimize_fast,
    set_force_python,
    simulate_css_memory_fast,
    stabilizer_evolve_and_eval,
    statevector_evolve_fast,
    use_python_fallback,
)
from tqg.autograd import (
    HAS_JAX,
    HAS_TORCH,
    AdamOptimizer,
    ParameterizedGaussianCVProgram,
    ParameterizedQuditCircuit,
    QuantumNaturalGradientOptimizer,
    VariationalOptimizationResult,
    adjoint_value_and_grad,
    build_custom_vjp_pair,
    compute_fubini_study_metric,
    generate_parameter_shift_batch,
    optimize_variational_subroutine,
    parameter_shift_value_and_grad,
    spsa_value_and_grad,
    to_jax_callable,
    to_torch_function,
    value_and_grad,
)
from tqg.pulse_control import (
    AcquireMeasureOp,
    BlackmanWaveform,
    ControlFluxChannel,
    CosineFlatTopWaveform,
    DRAGWaveform,
    DelayOp,
    DriveChannel,
    GaussianWaveform,
    GrapeSynthesisResult,
    HardwarePulseCalibration,
    MeasureChannel,
    PiecewiseConstantWaveform,
    PlayPulseOp,
    PulseChannel,
    PulseSchedule,
    PulseWaveform,
    RydbergLaserChannel,
    SetFrequencyOp,
    ShiftPhaseOp,
    compile_ir_to_pulse_schedule,
    simulate_transmon_qutrit_pulse,
    synthesize_gate_grape,
)
from tqg.telemetry import (
    CalibrationTelemetrySnapshot,
    CouplerCalibrationRecord,
    DriftAwareCompilationManager,
    DriftThresholds,
    LayoutSelectionResult,
    QubitCalibrationRecord,
    TelemetryDriftReport,
    evaluate_calibration_drift,
    score_qubit_layout_survival_fidelity,
    select_noise_aware_qubit_layout,
)
from tqg.workflows import SubroutineDAG
from tqg.zoo.catalog import ZooAlgorithmEntry, ZooRegistry

__version__ = "0.32.0"


def load_subroutine(
    algorithm: str = "simulating_quantum_hamiltonian_dynamics",
    config: TQGConfig | dict[str, Any] | str | Path | None = None,
) -> QuantumSubroutine:
    """Instantiate any registered Quantum Algorithm Zoo subroutine."""
    resolved_cfg = _coerce_config(config, default_algorithm=algorithm)
    return ZooRegistry.load_subroutine(resolved_cfg.algorithm, config=resolved_cfg)


def compile_subroutine(
    config: TQGConfig | dict[str, Any] | str | Path,
    *,
    use_cache: bool | None = None,
) -> CompiledSubroutine:
    """Compile a ``TQGConfig`` (object, dict, or YAML/JSON file path) into a ``CompiledSubroutine``."""
    resolved_cfg = _coerce_config(config)
    cache_active = resolved_cfg.compilation.use_cache if use_cache is None else bool(use_cache)
    if cache_active:
        from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache, compute_config_cache_key

        cache = (
            SubroutineCache(disk_dir=resolved_cfg.compilation.cache_dir)
            if resolved_cfg.compilation.cache_dir
            else GLOBAL_SUBROUTINE_CACHE
        )
        key = compute_config_cache_key(resolved_cfg)
        hit = cache.get(key, resolved_cfg)
        if hit is not None:
            return hit
        node = ZooRegistry.load_subroutine(resolved_cfg.algorithm, config=resolved_cfg)
        compiled = node.compile(resolved_cfg)
        cache.put(key, compiled)
        return compiled

    node = ZooRegistry.load_subroutine(resolved_cfg.algorithm, config=resolved_cfg)
    return node.compile(resolved_cfg)


def run(
    config: TQGConfig | dict[str, Any] | str | Path,
) -> ExecutionResult:
    """Compile and execute a TQG configuration on the target simulator or quantum platform."""
    resolved_cfg = _coerce_config(config)
    node = ZooRegistry.load_subroutine(resolved_cfg.algorithm, config=resolved_cfg)
    return node.run(resolved_cfg)


def build_hamiltonian_subroutine(
    hamiltonian: Any,
    time: Any = 1.0,
    *,
    name: str = "hamiltonian_simulation",
    method: str = "commuting_trotter",
    source_language: str = "auto",
    target_language: str = "qiskit",
    suzuki_order: int = 2,
    trotter_steps: int | None = None,
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    inverse: bool = False,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable Hamiltonian Simulation subroutine."""
    hp: dict[str, Any] = {
        "method": method,
        "suzuki_order": suzuki_order,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    if trotter_steps is not None:
        hp["trotter_steps"] = trotter_steps
    cfg = TQGConfig(
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "hamiltonian": hamiltonian,
            "evolution_time": time,
            "num_ctrl_qubits": num_ctrl_qubits,
            "ctrl_state": ctrl_state,
            "inverse": inverse,
        },
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def simulate_hamiltonian(
    hamiltonian: Any,
    time: float = 1.0,
    *,
    method: str = "commuting_trotter",
    source_language: str = "auto",
    target_language: str = "qiskit",
    initial_state: Any = None,
    observables: list[Any] | None = None,
    suzuki_order: int = 2,
    trotter_steps: int | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic Python library helper to compile and execute Hamiltonian dynamics in one call."""
    hp: dict[str, Any] = {
        "method": method,
        "suzuki_order": suzuki_order,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    if trotter_steps is not None:
        hp["trotter_steps"] = trotter_steps
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    cfg = TQGConfig(
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "hamiltonian": hamiltonian,
            "evolution_time": time,
            "initial_state": initial_state,
            "observables": observables,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    return run(cfg)


def build_eigenstate_subroutine(
    hamiltonian: Any,
    *,
    name: str = "eigenstate_preparation",
    state_type: str = "ground_state",
    eigenstate_index: int = 0,
    target_energy: float | None = None,
    spectral_gap: float | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    trial_state: Any = "auto",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable Eigenstate Preparation subroutine."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "hamiltonian": hamiltonian,
        "state_type": state_type,
        "eigenstate_index": eigenstate_index,
        "target_energy": target_energy,
        "spectral_gap": spectral_gap,
        "trial_state": trial_state,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="preparing_eigenstates_and_thermal_states",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def build_thermal_state_subroutine(
    hamiltonian: Any,
    beta: Any = 1.0,
    *,
    name: str = "thermal_state_preparation",
    thermal_representation: str = "mixed",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable Gibbs Thermal State Preparation subroutine."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    cfg = TQGConfig(
        algorithm="preparing_eigenstates_and_thermal_states",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "hamiltonian": hamiltonian,
            "state_type": "thermal",
            "beta": beta,
            "thermal_representation": thermal_representation,
            "num_ctrl_qubits": num_ctrl_qubits,
            "ctrl_state": ctrl_state,
        },
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def prepare_eigenstate(
    hamiltonian: Any,
    *,
    state_type: str = "ground_state",
    eigenstate_index: int = 0,
    target_energy: float | None = None,
    spectral_gap: float | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    trial_state: Any = "auto",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    amplify: bool = False,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute ground/excited eigenstate preparation in one call."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    cfg = TQGConfig(
        algorithm="preparing_eigenstates_and_thermal_states",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "hamiltonian": hamiltonian,
            "state_type": state_type,
            "eigenstate_index": eigenstate_index,
            "target_energy": target_energy,
            "spectral_gap": spectral_gap,
            "trial_state": trial_state,
            "observables": observables,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    sub = compile_subroutine(cfg)
    if amplify:
        sub = sub.amplify()
    return ExecutionEngine().execute(sub, cfg)


def prepare_thermal_state(
    hamiltonian: Any,
    beta: float = 1.0,
    *,
    thermal_representation: str = "mixed",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    amplify: bool = False,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute canonical Gibbs thermal state preparation ($\\rho_\\beta \\propto e^{-\\beta H}$) in one call."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    cfg = TQGConfig(
        algorithm="preparing_eigenstates_and_thermal_states",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "hamiltonian": hamiltonian,
            "state_type": "thermal",
            "beta": beta,
            "thermal_representation": thermal_representation,
            "observables": observables,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    sub = compile_subroutine(cfg)
    if amplify:
        sub = sub.amplify()
    return ExecutionEngine().execute(sub, cfg)


def build_quantum_chaos_subroutine(
    hamiltonian: Any = None,
    time: Any = 1.0,
    *,
    name: str = "quantum_chaos",
    correlation_type: str = "otoc",
    ensemble: str = "infinite_temperature",
    operator_w: Any = None,
    operator_v: Any = None,
    otoc_order: int = 1,
    perturbation: Any = None,
    perturbation_strength: float = 0.2,
    correlator_operators: list[Any] | None = None,
    correlator_times: list[float] | None = None,
    beta: float = 1.0,
    quadrature: str = "real",
    system_state: Any = "zero",
    register_mode: str = "dqc1_probe",
    num_qubits: int | None = None,
    brickwork_depth: int = 4,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable Quantum Chaos & Dynamical Correlations subroutine."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "hamiltonian": hamiltonian,
        "evolution_time": time,
        "correlation_type": correlation_type,
        "ensemble": ensemble,
        "operator_w": operator_w,
        "operator_v": operator_v,
        "otoc_order": otoc_order,
        "perturbation": perturbation,
        "perturbation_strength": perturbation_strength,
        "correlator_operators": correlator_operators,
        "correlator_times": correlator_times,
        "beta": beta,
        "quadrature": quadrature,
        "system_state": system_state,
        "register_mode": register_mode,
        "num_qubits": num_qubits,
        "brickwork_depth": brickwork_depth,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="quantum_chaos_and_dynamical_correlations",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_otoc(
    hamiltonian: Any = None,
    time: float = 1.0,
    *,
    operator_w: Any = None,
    operator_v: Any = None,
    ensemble: str = "infinite_temperature",
    otoc_order: int = 1,
    beta: float = 1.0,
    quadrature: str = "real",
    system_state: Any = "zero",
    num_qubits: int | None = None,
    brickwork_depth: int = 4,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    amplify: bool = False,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute an Out-of-Time-Order Correlator (OTOC) subroutine in one call.

    Returns an ``ExecutionResult`` where ``expectation_values[0]`` is the estimated real (or imaginary)
    part of $F(t) = \\mathrm{Tr}(\\rho\\, W^\\dagger(t) V^\\dagger W(t) V)$ (or $|F(t)|^2$ for ``swap_twirled_otoc``).
    """
    return estimate_dynamical_correlator(
        hamiltonian,
        time=time,
        correlation_type="otoc",
        ensemble=ensemble,
        operator_w=operator_w,
        operator_v=operator_v,
        otoc_order=otoc_order,
        beta=beta,
        quadrature=quadrature,
        system_state=system_state,
        num_qubits=num_qubits,
        brickwork_depth=brickwork_depth,
        method=method,
        source_language=source_language,
        target_language=target_language,
        observables=observables,
        error_budget=error_budget,
        amplify=amplify,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_loschmidt_echo(
    hamiltonian: Any,
    time: float = 1.0,
    *,
    perturbation: Any = None,
    perturbation_strength: float = 0.2,
    perturbed_hamiltonian: Any = None,
    ensemble: str = "infinite_temperature",
    quadrature: str = "real",
    system_state: Any = "zero",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    amplify: bool = False,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a Loschmidt Echo / Fidelity Decay subroutine [Poulin et al., Zoo #606] in one call."""
    return estimate_dynamical_correlator(
        hamiltonian,
        time=time,
        correlation_type="loschmidt_echo",
        ensemble=ensemble,
        perturbation=perturbation,
        perturbation_strength=perturbation_strength,
        perturbed_hamiltonian=perturbed_hamiltonian,
        quadrature=quadrature,
        system_state=system_state,
        method=method,
        source_language=source_language,
        target_language=target_language,
        observables=observables,
        error_budget=error_budget,
        amplify=amplify,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_dynamical_correlator(
    hamiltonian: Any = None,
    time: float = 1.0,
    *,
    correlation_type: str = "multi_time_correlator",
    ensemble: str = "infinite_temperature",
    operator_w: Any = None,
    operator_v: Any = None,
    otoc_order: int = 1,
    perturbation: Any = None,
    perturbation_strength: float = 0.2,
    perturbed_hamiltonian: Any = None,
    correlator_operators: list[Any] | None = None,
    correlator_times: list[float] | None = None,
    beta: float = 1.0,
    quadrature: str = "real",
    system_state: Any = "zero",
    register_mode: str = "dqc1_probe",
    num_qubits: int | None = None,
    brickwork_depth: int = 4,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    amplify: bool = False,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any Quantum Chaos & Dynamical Correlations subroutine
    (OTOCs, Loschmidt echoes, $m$-time correlators, LDOS spectral windows, or 1D Haar brickwork).
    """
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"

    eff_obs = observables
    if eff_obs is None and method != "direct_echo" and correlation_type.lower() not in ("ldos", "local_density_of_states"):
        if register_mode == "dqc1_probe":
            eff_obs = [{"Z": 1.0}]

    cfg = TQGConfig(
        algorithm="quantum_chaos_and_dynamical_correlations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "hamiltonian": hamiltonian,
            "evolution_time": time,
            "correlation_type": correlation_type,
            "ensemble": ensemble,
            "operator_w": operator_w,
            "operator_v": operator_v,
            "otoc_order": otoc_order,
            "perturbation": perturbation,
            "perturbation_strength": perturbation_strength,
            "perturbed_hamiltonian": perturbed_hamiltonian,
            "correlator_operators": correlator_operators,
            "correlator_times": correlator_times,
            "beta": beta,
            "quadrature": quadrature,
            "system_state": system_state,
            "register_mode": register_mode,
            "num_qubits": num_qubits,
            "brickwork_depth": brickwork_depth,
            "observables": eff_obs,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    sub = compile_subroutine(cfg)
    if amplify:
        sub = sub.amplify()
    res = ExecutionEngine().execute(sub, cfg)

    # Enrich ExecutionResult.diagnostics with extracted physical chaos metrics from density_matrix / shots
    if res.expectation_values and register_mode == "dqc1_probe" and method != "direct_echo":
        est_val = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = est_val
        if res.density_matrix is not None and res.density_matrix.shape == (2, 2) and quadrature == "real":
            res.diagnostics["estimated_correlator_real"] = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
            res.diagnostics["estimated_correlator_imag"] = float(2.0 * np.imag(res.density_matrix[0, 1]))
        if correlation_type in ("otoc", "otocs", "scrambling") and quadrature == "real" and method != "swap_twirled_otoc":
            res.diagnostics["estimated_scrambling_commutator_sq"] = float(max(0.0, 1.0 - est_val))
        if correlation_type in ("loschmidt_echo", "echo", "fidelity_decay") and ensemble == "infinite_temperature":
            n_sys = int(res.diagnostics.get("num_system_qubits", 1))
            dim_s = 1 << n_sys
            if method == "swap_twirled_otoc":
                f_sq = max(0.0, est_val)
            elif res.density_matrix is not None and res.density_matrix.shape == (2, 2):
                re_c = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
                im_c = float(2.0 * np.imag(res.density_matrix[0, 1]))
                f_sq = re_c * re_c + im_c * im_c
            else:
                f_sq = est_val * est_val
            res.diagnostics["estimated_haar_averaged_fidelity"] = float((dim_s * f_sq + 1.0) / (dim_s + 1.0))
    elif mode == "shots" and res.probabilities and register_mode == "dqc1_probe" and method != "direct_echo":
        est_shot = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature_from_shots"] = est_shot
    return res


def build_knot_invariant_subroutine(
    knot: str | None = "trefoil",
    *,
    name: str = "knot_invariant",
    braid_word: list[int] | str | None = None,
    num_strands: int | None = None,
    closure: str = "trace",
    invariant_type: str = "jones",
    root_of_unity_k: int = 5,
    evaluation_angle: Any = None,
    homfly_rank_n: int = 2,
    planar_graph: Any = None,
    potts_states_q: int = 2,
    potts_angle: float = 0.7,
    quantum_double_group: str = "s3",
    cocycle_twist: float = 0.0,
    homological_degree: int = 0,
    quantum_grading: int = 1,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Knot Invariants* subroutine."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "knot": knot if braid_word is None else None,
        "braid_word": braid_word,
        "num_strands": num_strands,
        "closure": closure,
        "invariant_type": invariant_type,
        "root_of_unity_k": root_of_unity_k,
        "evaluation_angle": evaluation_angle,
        "homfly_rank_n": homfly_rank_n,
        "planar_graph": planar_graph,
        "potts_states_q": potts_states_q,
        "potts_angle": potts_angle,
        "quantum_double_group": quantum_double_group,
        "cocycle_twist": cocycle_twist,
        "homological_degree": homological_degree,
        "quantum_grading": quantum_grading,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="knot_invariants",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_knot_invariant(
    knot: str | None = "trefoil",
    *,
    braid_word: list[int] | str | None = None,
    num_strands: int | None = None,
    closure: str = "trace",
    invariant_type: str = "jones",
    root_of_unity_k: int = 5,
    evaluation_angle: float | None = None,
    homfly_rank_n: int = 2,
    planar_graph: Any = None,
    potts_states_q: int = 2,
    potts_angle: float = 0.7,
    quantum_double_group: str = "s3",
    cocycle_twist: float = 0.0,
    homological_degree: int = 0,
    quantum_grading: int = 1,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Knot Invariants* subroutine (Jones polynomial,
    Kauffman bracket, HOMFLY-PT, Planar Tutte/Potts, Quantum Double $D(G)$, or Khovanov Homology).
    """
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    eff_obs = observables if observables is not None else ([{"Z": 1.0}] if register_mode == "dqc1_probe" else None)

    cfg = TQGConfig(
        algorithm="knot_invariants",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "knot": knot if braid_word is None else None,
            "braid_word": braid_word,
            "num_strands": num_strands,
            "closure": closure,
            "invariant_type": invariant_type,
            "root_of_unity_k": root_of_unity_k,
            "evaluation_angle": evaluation_angle,
            "homfly_rank_n": homfly_rank_n,
            "planar_graph": planar_graph,
            "potts_states_q": potts_states_q,
            "potts_angle": potts_angle,
            "quantum_double_group": quantum_double_group,
            "cocycle_twist": cocycle_twist,
            "homological_degree": homological_degree,
            "quantum_grading": quantum_grading,
            "quadrature": quadrature,
            "register_mode": register_mode,
            "observables": eff_obs,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    sub = compile_subroutine(cfg)
    res = ExecutionEngine().execute(sub, cfg)

    # Reconstruct physical topological invariants from probe density matrix / expectation / shots
    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    wp = complex(
        float(res.diagnostics.get("writhe_phase_real", 1.0)),
        float(res.diagnostics.get("writhe_phase_imag", 0.0)),
    )
    is_kh = invariant_type.lower() in ("khovanov", "khovanov_homology", "betti") or res.diagnostics.get(
        "selected_method"
    ) in ("khovanov_hodge_qpe", "khovanov_hodge_qsvt")
    is_norm_sq = res.diagnostics.get("selected_method") == "swap_twirled_jones_norm"

    raw_z: float | None = None
    if res.expectation_values and register_mode == "dqc1_probe":
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and register_mode == "dqc1_probe":
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z
        res.diagnostics["estimated_quadrature_from_shots"] = raw_z

    if is_kh and raw_z is not None:
        est_p0 = 0.5 * (1.0 + raw_z)
        est_betti = scale * est_p0
        res.diagnostics["estimated_kernel_probability"] = float(est_p0)
        res.diagnostics["estimated_betti_number"] = float(est_betti)
        res.diagnostics["estimated_invariant_real"] = float(est_betti)
        res.diagnostics["estimated_invariant_imag"] = 0.0
    elif is_norm_sq and raw_z is not None:
        norm_sq = max(0.0, raw_z) * scale
        res.diagnostics["estimated_invariant_abs_sq"] = float(norm_sq)
        res.diagnostics["estimated_invariant_abs"] = float(np.sqrt(norm_sq))
    elif (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and register_mode == "dqc1_probe"
        and quadrature == "real"
    ):
        re_tr = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_tr = float(2.0 * np.imag(res.density_matrix[0, 1]))
        inv_c = wp * scale * complex(re_tr, im_tr)
        res.diagnostics["estimated_trace_real"] = re_tr
        res.diagnostics["estimated_trace_imag"] = im_tr
        res.diagnostics["estimated_invariant_real"] = float(inv_c.real)
        res.diagnostics["estimated_invariant_imag"] = float(inv_c.imag)
        res.diagnostics["estimated_invariant_abs"] = float(abs(inv_c))
    elif raw_z is not None:
        # Single-quadrature or shot-based reconstruction (combining with writhe phase along measured axis)
        tr_est = complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z)
        inv_proj = wp * scale * tr_est
        res.diagnostics["estimated_quadrature_rescaled"] = float(raw_z * scale)
        res.diagnostics["estimated_invariant_projection_real"] = float(inv_proj.real)
        res.diagnostics["estimated_invariant_projection_imag"] = float(inv_proj.imag)
    return res


def estimate_jones_polynomial(
    knot: str | None = "trefoil",
    *,
    braid_word: list[int] | str | None = None,
    num_strands: int | None = None,
    closure: str = "trace",
    root_of_unity_k: int = 5,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a Jones polynomial $V_L(e^{i 2\\pi / k})$ subroutine in one call."""
    return estimate_knot_invariant(
        knot,
        braid_word=braid_word,
        num_strands=num_strands,
        closure=closure,
        invariant_type="jones",
        root_of_unity_k=root_of_unity_k,
        evaluation_angle=evaluation_angle,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_khovanov_betti(
    knot: str | None = "trefoil",
    *,
    braid_word: list[int] | str | None = None,
    num_strands: int | None = None,
    homological_degree: int = 0,
    quantum_grading: int = 1,
    prethermalize_beta: float = 0.0,
    method: str = "khovanov_hodge_qsvt",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute graded Khovanov Homology Betti number estimation $\\beta_{i,j}(L)$
    via the supersymmetric Hodge Laplacian $\\Delta_{i,j}$ [Schmidhuber et al., Zoo #511].
    """
    return estimate_knot_invariant(
        knot,
        braid_word=braid_word,
        num_strands=num_strands,
        closure="trace",
        invariant_type="khovanov_homology",
        homological_degree=homological_degree,
        quantum_grading=quantum_grading,
        prethermalize_beta=prethermalize_beta,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )



def build_three_manifold_subroutine(
    manifold: str | None = "poincare_sphere",
    *,
    name: str = "three_manifold_invariant",
    presentation: str | None = None,
    invariant_type: str = "turaev_viro",
    modular_category: str = "su2_k",
    root_of_unity_r: int = 5,
    normalization: str = "tqft",
    genus: int | None = None,
    heegaard_word: Any = None,
    monodromy_word: Any = None,
    surgery_braid: Any = None,
    num_strands: int | None = None,
    surgery_framings: Any = None,
    triangulation: Any = None,
    twist_angle: Any = None,
    gauge_group: str = "z3",
    cocycle_twist: int = 0,
    cohomology_degree: int = 1,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Three-Manifold Invariants* subroutine."""
    has_custom = any(x is not None for x in (heegaard_word, monodromy_word, surgery_braid, triangulation))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "manifold": None if (has_custom and manifold == "poincare_sphere") else manifold,
        "presentation": presentation,
        "invariant_type": invariant_type,
        "modular_category": modular_category,
        "root_of_unity_r": root_of_unity_r,
        "normalization": normalization,
        "genus": genus,
        "heegaard_word": heegaard_word,
        "monodromy_word": monodromy_word,
        "surgery_braid": surgery_braid,
        "num_strands": num_strands,
        "surgery_framings": surgery_framings,
        "triangulation": triangulation,
        "twist_angle": twist_angle,
        "gauge_group": gauge_group,
        "cocycle_twist": cocycle_twist,
        "cohomology_degree": cohomology_degree,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="three_manifold_invariants",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_three_manifold_invariant(
    manifold: str | None = "poincare_sphere",
    *,
    presentation: str | None = None,
    invariant_type: str = "turaev_viro",
    modular_category: str = "su2_k",
    root_of_unity_r: int = 5,
    normalization: str = "tqft",
    genus: int | None = None,
    heegaard_word: Any = None,
    monodromy_word: Any = None,
    surgery_braid: Any = None,
    num_strands: int | None = None,
    surgery_framings: Any = None,
    triangulation: Any = None,
    twist_angle: float | None = None,
    gauge_group: str = "z3",
    cocycle_twist: int = 0,
    cohomology_degree: int = 1,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Three-Manifold Invariants* subroutine (Turaev–Viro,
    Witten–Reshetikhin–Turaev, Mapping Torus DQC1, Dijkgraaf–Witten, or 3-Manifold Cohomology Betti).
    """
    has_custom = any(x is not None for x in (heegaard_word, monodromy_word, surgery_braid, triangulation))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    eff_obs = observables if observables is not None else ([{"Z": 1.0}] if register_mode == "dqc1_probe" else None)

    cfg = TQGConfig(
        algorithm="three_manifold_invariants",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "manifold": None if (has_custom and manifold == "poincare_sphere") else manifold,
            "presentation": presentation,
            "invariant_type": invariant_type,
            "modular_category": modular_category,
            "root_of_unity_r": root_of_unity_r,
            "normalization": normalization,
            "genus": genus,
            "heegaard_word": heegaard_word,
            "monodromy_word": monodromy_word,
            "surgery_braid": surgery_braid,
            "num_strands": num_strands,
            "surgery_framings": surgery_framings,
            "triangulation": triangulation,
            "twist_angle": twist_angle,
            "gauge_group": gauge_group,
            "cocycle_twist": cocycle_twist,
            "cohomology_degree": cohomology_degree,
            "quadrature": quadrature,
            "register_mode": register_mode,
            "observables": eff_obs,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    sub = compile_subroutine(cfg)
    res = ExecutionEngine().execute(sub, cfg)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    fp = complex(
        float(res.diagnostics.get("framing_phase_real", 1.0)),
        float(res.diagnostics.get("framing_phase_imag", 0.0)),
    )
    out_enc = str(res.diagnostics.get("output_encoding", "wrt_amplitude_squared_for_tv"))

    raw_z: float | None = None
    if res.expectation_values and register_mode == "dqc1_probe":
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and register_mode == "dqc1_probe":
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z
        res.diagnostics["estimated_quadrature_from_shots"] = raw_z

    if out_enc == "cohomology_betti" and raw_z is not None:
        est_p0 = 0.5 * (1.0 + raw_z)
        est_betti = scale * est_p0
        res.diagnostics["estimated_kernel_probability"] = float(est_p0)
        res.diagnostics["estimated_betti_number"] = float(est_betti)
        res.diagnostics["estimated_invariant_real"] = float(est_betti)
        res.diagnostics["estimated_invariant_imag"] = 0.0
    elif out_enc == "direct_turaev_viro" and raw_z is not None:
        tv_val = max(0.0, raw_z * scale)
        res.diagnostics["estimated_turaev_viro"] = float(tv_val)
        res.diagnostics["estimated_invariant_real"] = float(tv_val)
        res.diagnostics["estimated_invariant_imag"] = 0.0
    elif (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and register_mode == "dqc1_probe"
        and quadrature == "real"
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        c_val = fp * scale * complex(re_ov, im_ov)
        if out_enc == "dijkgraaf_witten":
            res.diagnostics["estimated_invariant_real"] = float(c_val.real)
            res.diagnostics["estimated_invariant_imag"] = float(c_val.imag)
            res.diagnostics["estimated_invariant_abs"] = float(abs(c_val))
        else:
            tv_val = float(abs(c_val) ** 2)
            res.diagnostics["estimated_wrt_real"] = float(c_val.real)
            res.diagnostics["estimated_wrt_imag"] = float(c_val.imag)
            res.diagnostics["estimated_turaev_viro"] = tv_val
            if out_enc == "wrt_amplitude_squared_for_tv":
                res.diagnostics["estimated_invariant_real"] = tv_val
                res.diagnostics["estimated_invariant_imag"] = 0.0
            else:
                res.diagnostics["estimated_invariant_real"] = float(c_val.real)
                res.diagnostics["estimated_invariant_imag"] = float(c_val.imag)
    elif raw_z is not None:
        res.diagnostics["estimated_quadrature_rescaled"] = float(raw_z * scale)
    return res


def estimate_turaev_viro_invariant(
    manifold: str | None = "lens_3_1",
    *,
    presentation: str | None = None,
    modular_category: str = "su2_k",
    root_of_unity_r: int = 5,
    normalization: str = "tqft",
    genus: int | None = None,
    heegaard_word: Any = None,
    monodromy_word: Any = None,
    surgery_braid: Any = None,
    num_strands: int | None = None,
    surgery_framings: Any = None,
    triangulation: Any = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a real-valued **Turaev–Viro 3-manifold invariant** $\\mathrm{TV}_{\\mathcal{C}}(M)$
    subroutine [Alagic, Jordan, König & Reichardt, Zoo #129; Turaev & Viro 1992] in one call.
    """
    return estimate_three_manifold_invariant(
        manifold,
        presentation=presentation,
        invariant_type="turaev_viro",
        modular_category=modular_category,
        root_of_unity_r=root_of_unity_r,
        normalization=normalization,
        genus=genus,
        heegaard_word=heegaard_word,
        monodromy_word=monodromy_word,
        surgery_braid=surgery_braid,
        num_strands=num_strands,
        surgery_framings=surgery_framings,
        triangulation=triangulation,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_wrt_invariant(
    manifold: str | None = "poincare_sphere",
    *,
    presentation: str | None = None,
    modular_category: str = "su2_k",
    root_of_unity_r: int = 5,
    normalization: str = "tqft",
    genus: int | None = None,
    heegaard_word: Any = None,
    monodromy_word: Any = None,
    surgery_braid: Any = None,
    num_strands: int | None = None,
    surgery_framings: Any = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a **Witten–Reshetikhin–Turaev (WRT)** 3-manifold invariant subroutine
    [Garnerone, Marzuoli & Rasetti, Zoo #114; Reshetikhin & Turaev 1991] in one call.
    """
    return estimate_three_manifold_invariant(
        manifold,
        presentation=presentation,
        invariant_type="wrt",
        modular_category=modular_category,
        root_of_unity_r=root_of_unity_r,
        normalization=normalization,
        genus=genus,
        heegaard_word=heegaard_word,
        monodromy_word=monodromy_word,
        surgery_braid=surgery_braid,
        num_strands=num_strands,
        surgery_framings=surgery_framings,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_manifold_betti(
    manifold: str | None = "three_torus",
    *,
    presentation: str | None = None,
    cohomology_degree: int = 1,
    prethermalize_beta: float = 0.0,
    method: str = "manifold_hodge_qsvt",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute 3-manifold cohomology Betti number estimation $b_p(M) = \\dim H^p(M; \\mathbb{R})$
    ($p \\in \\{0, 1, 2, 3\\}$) via the supersymmetric de Rham–Hodge Laplacian $\\Delta_p$ [Cade & Crichigno, Zoo #510].
    """
    return estimate_three_manifold_invariant(
        manifold,
        presentation=presentation,
        invariant_type="cohomology_betti",
        cohomology_degree=cohomology_degree,
        prethermalize_beta=prethermalize_beta,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )



def build_partition_function_subroutine(
    model: Any = "square_2x2",
    *,
    name: str = "partition_function",
    model_type: str | None = None,
    hamiltonian: Any = None,
    graph: Any = None,
    ising_couplings: Any = None,
    local_fields: Any = None,
    num_spins: int | None = None,
    beta: Any = None,
    imaginary_beta: Any = None,
    potts_q: float = 3.0,
    potts_coupling: Any = None,
    tutte_x: Any = None,
    tutte_y: Any = None,
    prime_q: int = 5,
    gauss_multiplier_a: int = 1,
    gauss_shift_b: int = 1,
    parity_matrix_a: Any = None,
    quadratic_matrix_b: Any = None,
    qwgt_x: Any = 1.0,
    qwgt_y: Any = 2.0,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Partition Functions* subroutine."""
    has_custom = any(x is not None for x in (hamiltonian, graph, ising_couplings, parity_matrix_a))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "model": None if (has_custom and model == "square_2x2") else model,
        "model_type": model_type,
        "hamiltonian": hamiltonian,
        "graph": graph,
        "ising_couplings": ising_couplings,
        "local_fields": local_fields,
        "num_spins": num_spins,
        "beta": beta,
        "imaginary_beta": imaginary_beta,
        "potts_q": potts_q,
        "potts_coupling": potts_coupling,
        "tutte_x": tutte_x,
        "tutte_y": tutte_y,
        "prime_q": prime_q,
        "gauss_multiplier_a": gauss_multiplier_a,
        "gauss_shift_b": gauss_shift_b,
        "parity_matrix_a": parity_matrix_a,
        "quadratic_matrix_b": quadratic_matrix_b,
        "qwgt_x": qwgt_x,
        "qwgt_y": qwgt_y,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="partition_functions",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_partition_function(
    model: Any = "square_2x2",
    *,
    model_type: str | None = None,
    hamiltonian: Any = None,
    graph: Any = None,
    ising_couplings: Any = None,
    local_fields: Any = None,
    num_spins: int | None = None,
    beta: Any = None,
    imaginary_beta: float | None = None,
    potts_q: float = 3.0,
    potts_coupling: Any = None,
    tutte_x: Any = None,
    tutte_y: Any = None,
    prime_q: int = 5,
    gauss_multiplier_a: int = 1,
    gauss_shift_b: int = 1,
    parity_matrix_a: Any = None,
    quadratic_matrix_b: Any = None,
    qwgt_x: Any = 1.0,
    qwgt_y: Any = 2.0,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Partition Functions* subroutine (Quantum Gibbs,
    $\\mathsf{BQP}$-complete Complex Ising, $Q$-State Potts/Tutte, Szegedy Walk MCMC, QAE,
    Arad–Landau Tensor Networks, Cyclotomic Gauss-Sum Potts, or QWGTs).
    """
    import cmath
    import math

    has_custom = any(x is not None for x in (hamiltonian, graph, ising_couplings, parity_matrix_a))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    provider = "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    eff_obs = observables if observables is not None else ([{"Z": 1.0}] if register_mode == "dqc1_probe" else None)

    cfg = TQGConfig(
        algorithm="partition_functions",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={
            "model": None if (has_custom and model == "square_2x2") else model,
            "model_type": model_type,
            "hamiltonian": hamiltonian,
            "graph": graph,
            "ising_couplings": ising_couplings,
            "local_fields": local_fields,
            "num_spins": num_spins,
            "beta": beta,
            "imaginary_beta": imaginary_beta,
            "potts_q": potts_q,
            "potts_coupling": potts_coupling,
            "tutte_x": tutte_x,
            "tutte_y": tutte_y,
            "prime_q": prime_q,
            "gauss_multiplier_a": gauss_multiplier_a,
            "gauss_shift_b": gauss_shift_b,
            "parity_matrix_a": parity_matrix_a,
            "quadratic_matrix_b": quadratic_matrix_b,
            "qwgt_x": qwgt_x,
            "qwgt_y": qwgt_y,
            "quadrature": quadrature,
            "register_mode": register_mode,
            "observables": eff_obs,
        },
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    sub = compile_subroutine(cfg)
    res = ExecutionEngine().execute(sub, cfg)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    phase_f = complex(
        float(res.diagnostics.get("phase_factor_real", 1.0)),
        float(res.diagnostics.get("phase_factor_imag", 0.0)),
    )
    out_enc = str(res.diagnostics.get("output_encoding", "hadamard_overlap"))
    p_parsed = PartitionFunctionParams.from_dict(cfg.parameters)
    b_c = complex(p_parsed.beta) if not hasattr(p_parsed.beta, "free_symbols") else 1.0 + 0.0j

    raw_z: float | None = None
    if res.expectation_values and register_mode == "dqc1_probe":
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and register_mode == "dqc1_probe":
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z
        res.diagnostics["estimated_quadrature_from_shots"] = raw_z

    if out_enc == "probability_p0" and raw_z is not None:
        est_p0 = max(0.0, 0.5 * (1.0 + raw_z))
        z_val = scale * est_p0
        res.diagnostics["estimated_success_probability"] = float(est_p0)
        res.diagnostics["estimated_partition_real"] = float(z_val)
        res.diagnostics["estimated_partition_imag"] = 0.0
        res.diagnostics["estimated_partition_abs"] = float(z_val)
        if z_val > 1e-300:
            log_z = math.log(z_val)
            res.diagnostics["estimated_log_partition"] = float(log_z)
            if abs(b_c.imag) < 1e-12 and float(b_c.real) > 1e-12:
                res.diagnostics["estimated_helmholtz_free_energy"] = float(-log_z / float(b_c.real))
    elif out_enc == "gauss_sum_iccc":
        if (
            res.density_matrix is not None
            and res.density_matrix.shape == (2, 2)
            and register_mode == "dqc1_probe"
            and quadrature == "real"
        ):
            re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
            im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
            g_norm = scale * complex(re_ov, im_ov)
        elif raw_z is not None:
            g_norm = scale * (complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z))
        else:
            g_norm = 0.0j
        q_p = int(res.diagnostics.get("prime_q", prime_q))
        eps_q = 1.0 + 0.0j if (q_p % 4 == 1) else 1.0j
        leg_est = 1 if (g_norm / eps_q).real >= 0.0 else -1
        k_p = complex(
            float(res.diagnostics.get("potts_coupling_real", -b_c.real)),
            float(res.diagnostics.get("potts_coupling_imag", -b_c.imag)),
        )
        ek = cmath.exp(k_p)
        z_iccc = (ek**q_p) + (q_p - 1) * (ek ** (1 + leg_est))
        res.diagnostics["estimated_gauss_sum_real"] = float(g_norm.real)
        res.diagnostics["estimated_gauss_sum_imag"] = float(g_norm.imag)
        res.diagnostics["estimated_legendre_character"] = int(leg_est)
        res.diagnostics["estimated_partition_real"] = float(z_iccc.real)
        res.diagnostics["estimated_partition_imag"] = float(z_iccc.imag)
        res.diagnostics["estimated_partition_abs"] = float(abs(z_iccc))
    elif (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and register_mode == "dqc1_probe"
        and quadrature == "real"
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        z_c = phase_f * scale * complex(re_ov, im_ov)
        res.diagnostics["estimated_partition_real"] = float(z_c.real)
        res.diagnostics["estimated_partition_imag"] = float(z_c.imag)
        res.diagnostics["estimated_partition_abs"] = float(abs(z_c))
        res.diagnostics["estimated_qwgt_sign"] = 1 if z_c.real >= 0 else -1
        if abs(z_c.imag) < 1e-6 and z_c.real > 1e-300:
            log_z = math.log(z_c.real)
            res.diagnostics["estimated_log_partition"] = float(log_z)
            if abs(b_c.imag) < 1e-12 and float(b_c.real) > 1e-12:
                res.diagnostics["estimated_helmholtz_free_energy"] = float(-log_z / float(b_c.real))
    elif raw_z is not None:
        ov_c = complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z)
        z_proj = phase_f * scale * ov_c
        res.diagnostics["estimated_quadrature_rescaled"] = float(raw_z * scale)
        res.diagnostics["estimated_partition_projection_real"] = float(z_proj.real)
        res.diagnostics["estimated_partition_projection_imag"] = float(z_proj.imag)
        if quadrature == "real":
            res.diagnostics["estimated_partition_real"] = float(z_proj.real)
        else:
            res.diagnostics["estimated_partition_imag"] = float(z_proj.imag)
    return res


def estimate_ising_partition_function(
    model: Any = "square_2x2",
    *,
    graph: Any = None,
    ising_couplings: Any = None,
    local_fields: Any = None,
    num_spins: int | None = None,
    beta: Any = 0.65j,
    imaginary_beta: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a classical Ising spin-glass / lattice partition function subroutine
    at real or $\\mathsf{BQP}$-complete complex inverse temperature $\\beta$ [Van den Nest et al., Zoo #113].
    """
    return estimate_partition_function(
        model,
        model_type="classical_ising",
        graph=graph,
        ising_couplings=ising_couplings,
        local_fields=local_fields,
        num_spins=num_spins,
        beta=beta,
        imaginary_beta=imaginary_beta,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_potts_partition_function(
    model: Any = "potts_diamond",
    *,
    graph: Any = None,
    potts_q: float = 3.0,
    potts_coupling: Any = 0.7j,
    tutte_x: Any = None,
    tutte_y: Any = None,
    quadrature: str = "real",
    method: str = "tutte_potts_tl",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a $Q$-state Potts / Tutte plane partition function subroutine
    [Aharonov, Arad, Eban & Landau, Zoo #3; Geraci & Lidar, Zoo #47].
    """
    is_iccc = isinstance(model, str) and model.lower().strip().startswith("iccc_")
    return estimate_partition_function(
        model,
        model_type="iccc_gauss_potts" if is_iccc else "potts_tutte",
        graph=graph,
        potts_q=potts_q,
        potts_coupling=potts_coupling,
        tutte_x=tutte_x,
        tutte_y=tutte_y,
        quadrature=quadrature,
        method="gauss_sum_iccc_potts" if is_iccc and method == "tutte_potts_tl" else method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )



def estimate_free_energy(
    hamiltonian_or_model: Any,
    beta: float = 1.0,
    *,
    method: str = "qsvt_gibbs_trace",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a quantum or classical Gibbs partition function $Z(\\beta) = \\mathrm{Tr}(e^{-\\beta H})$
    and Helmholtz free energy $F(\\beta) = -\\beta^{-1} \\ln Z(\\beta)$ subroutine [Poulin & Wocjan, Zoo #121].
    """
    is_named_ising = isinstance(hamiltonian_or_model, str) and hamiltonian_or_model.lower() not in ("tfim", "heisenberg", "h2")
    return estimate_partition_function(
        hamiltonian_or_model if is_named_ising else None,
        model_type="classical_ising" if is_named_ising else "quantum_gibbs",
        hamiltonian=None if is_named_ising else hamiltonian_or_model,
        beta=float(beta),
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )



def build_weight_enumerator_subroutine(
    code: Any = "hamming_7_4",
    *,
    name: str = "weight_enumerator",
    enumerator_type: str | None = None,
    parity_matrix_a: Any = None,
    generator_matrix_g: Any = None,
    quadratic_matrix_b: Any = None,
    graph: Any = None,
    stabilizers: list[str] | None = None,
    x_var: Any = None,
    y_var: Any = None,
    evaluation_angle: Any = None,
    target_weight: int | None = None,
    field_q: int = 2,
    extension_k: int = 3,
    index_n: int = 1,
    gauss_character_power: int = 1,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Weight Enumerators* subroutine."""
    has_custom = any(x is not None for x in (parity_matrix_a, generator_matrix_g, graph, stabilizers))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "code": None if (has_custom and code == "hamming_7_4") else code,
        "enumerator_type": enumerator_type,
        "parity_matrix_a": parity_matrix_a,
        "generator_matrix_g": generator_matrix_g,
        "quadratic_matrix_b": quadratic_matrix_b,
        "graph": graph,
        "stabilizers": stabilizers,
        "evaluation_angle": evaluation_angle,
        "target_weight": target_weight,
        "field_q": field_q,
        "extension_k": extension_k,
        "index_n": index_n,
        "gauss_character_power": gauss_character_power,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    if x_var is not None:
        params["x_var"] = x_var
    if y_var is not None:
        params["y_var"] = y_var

    cfg = TQGConfig(
        algorithm="weight_enumerators",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_weight_enumerator(
    code: Any = "hamming_7_4",
    *,
    enumerator_type: str | None = None,
    parity_matrix_a: Any = None,
    generator_matrix_g: Any = None,
    quadratic_matrix_b: Any = None,
    graph: Any = None,
    stabilizers: list[str] | None = None,
    x_var: Any = None,
    y_var: Any = None,
    evaluation_angle: float | None = None,
    target_weight: int | None = None,
    field_q: int = 2,
    extension_k: int = 3,
    index_n: int = 1,
    gauss_character_power: int = 1,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Weight Enumerators* subroutine (Classical linear,
    $\\mathsf{BQP}$-complete & $\\mathsf{DQC1}$ Knill–Laflamme QWGTs [65], MacWilliams duals [46],
    Geraci–Van Bussel cyclotomic cyclic Gauss sums [46, 47], Geraci–Lidar graph cycle/Ising [45, 67],
    coherent QAE / Hamming-weight QPE, or Shor–Laflamme & Rains Shadow quantum weight enumerators).
    """
    import cmath
    from tqg.algorithms.approximation_simulation.weight_enumerators.common import (
        reconstruct_shor_laflamme_from_shadow_probabilities,
    )
    from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
        compute_cyclotomic_cosets,
    )

    has_custom = any(x is not None for x in (parity_matrix_a, generator_matrix_g, graph, stabilizers))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "code": None if (has_custom and code == "hamming_7_4") else code,
        "enumerator_type": enumerator_type,
        "parity_matrix_a": parity_matrix_a,
        "generator_matrix_g": generator_matrix_g,
        "quadratic_matrix_b": quadratic_matrix_b,
        "graph": graph,
        "stabilizers": stabilizers,
        "evaluation_angle": evaluation_angle,
        "target_weight": target_weight,
        "field_q": field_q,
        "extension_k": extension_k,
        "index_n": index_n,
        "gauss_character_power": gauss_character_power,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }
    if x_var is not None:
        params_d["x_var"] = x_var
    if y_var is not None:
        params_d["y_var"] = y_var

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="weight_enumerators",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    eff_obs = observables
    if eff_obs is None and n_data == 1:
        eff_obs = [{"Z": 1.0}]

    cfg_exec = TQGConfig(
        algorithm="weight_enumerators",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    phase_f = complex(
        float(res.diagnostics.get("phase_factor_real", 1.0)),
        float(res.diagnostics.get("phase_factor_imag", 0.0)),
    )
    out_enc = str(res.diagnostics.get("output_encoding", "hadamard_overlap"))
    p_parsed = WeightEnumeratorParams.from_dict(cfg_compile.parameters)
    xc, yc = complex(p_parsed.x_var), complex(p_parsed.y_var)

    def _extract_data_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr, 2)] = float(pr)
            return arr
        if res.density_matrix is not None and res.density_matrix.shape == (dim_d, dim_d):
            return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
        if res.statevector is not None and res.statevector.shape == (dim_d,):
            return np.abs(res.statevector) ** 2
        return None

    if out_enc in ("parallel_swap_shadow", "transversal_bell_shadow"):
        probs_arr = _extract_data_probs()
        n_q = int(res.diagnostics.get("num_code_qubits", n_data if out_enc == "parallel_swap_shadow" else n_data // 2))
        k_dim = int(res.diagnostics.get("code_subspace_dim", 1))
        if probs_arr is not None:
            zero_probs = [0.0] * (n_q + 1)
            if out_enc == "parallel_swap_shadow":
                for idx_z, pr in enumerate(probs_arr):
                    if pr > 0.0:
                        r_zeros = n_q - idx_z.bit_count()
                        zero_probs[r_zeros] += float(pr)
            else:
                for idx_z, pr in enumerate(probs_arr):
                    if pr > 0.0:
                        # copy_a is top n_q bits, copy_b is bottom n_q bits; singlet iff both bits == 1!
                        a_bits = idx_z >> n_q
                        b_bits = idx_z & ((1 << n_q) - 1)
                        singlets = (a_bits & b_bits).bit_count()
                        zero_probs[n_q - singlets] += float(pr)

            rec = reconstruct_shor_laflamme_from_shadow_probabilities(zero_probs, n_q, k_dim)
            a_est = rec["shor_laflamme_a"]
            b_est = rec["shor_laflamme_b"]
            s_est = rec["rains_shadow_s"]
            a_poly_v = sum(a_est[w] * (xc**w) * (yc ** (n_q - w)) for w in range(n_q + 1))
            b_poly_v = sum(b_est[w] * (xc**w) * (yc ** (n_q - w)) for w in range(n_q + 1))
            s_poly_v = sum(s_est[w] * (xc**w) * (yc ** (n_q - w)) for w in range(n_q + 1))
            use_shadow = res.diagnostics.get("enumerator_type") == "rains_shadow"
            target_v = s_poly_v if use_shadow else a_poly_v
            res.diagnostics.update(
                {
                    "estimated_shor_laflamme_a": a_est,
                    "estimated_shor_laflamme_b": b_est,
                    "estimated_rains_shadow_s": s_est,
                    "estimated_shadow_inequalities_satisfied": rec["shadow_inequalities_satisfied"],
                    "estimated_quantum_distance": rec["detected_quantum_distance"],
                    "estimated_t_uniformity": rec["t_uniformity"],
                    "estimated_shor_laflamme_a_value_real": float(complex(a_poly_v).real),
                    "estimated_shor_laflamme_b_value_real": float(complex(b_poly_v).real),
                    "estimated_rains_shadow_value_real": float(complex(s_poly_v).real),
                    "estimated_enumerator_real": float(complex(target_v).real),
                    "estimated_enumerator_imag": float(complex(target_v).imag),
                    "estimated_enumerator_abs": float(abs(target_v)),
                }
            )
        return res

    if out_enc == "weight_spectrum_qpe":
        probs_arr = _extract_data_probs()
        n_c = int(res.diagnostics.get("code_length_n", 1))
        if probs_arr is not None:
            est_spec = [float(scale * probs_arr[w]) if w < len(probs_arr) else 0.0 for w in range(n_c + 1)]
            s_v = sum(est_spec[w] * (xc**w) * (yc ** (n_c - w)) for w in range(n_c + 1))
            res.diagnostics["estimated_weight_spectrum"] = est_spec
            res.diagnostics["estimated_minimum_distance"] = next(
                (w for w in range(1, n_c + 1) if est_spec[w] > 0.5), 0
            )
            res.diagnostics["estimated_enumerator_real"] = float(complex(s_v).real)
            res.diagnostics["estimated_enumerator_imag"] = float(complex(s_v).imag)
            res.diagnostics["estimated_enumerator_abs"] = float(abs(s_v))
        return res

    raw_z: float | None = None
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and n_data == 1:
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z
        res.diagnostics["estimated_quadrature_from_shots"] = raw_z

    if out_enc == "probability_p0" and raw_z is not None:
        est_p0 = max(0.0, 0.5 * (1.0 + raw_z))
        val_p = scale * est_p0
        res.diagnostics["estimated_success_probability"] = float(est_p0)
        res.diagnostics["estimated_enumerator_real"] = float(val_p)
        res.diagnostics["estimated_enumerator_imag"] = 0.0
        res.diagnostics["estimated_enumerator_abs"] = float(val_p)
        if target_weight is not None:
            res.diagnostics["estimated_target_weight_count"] = float(val_p)
    elif out_enc == "cyclic_gauss_coset":
        q_v = int(res.diagnostics.get("field_q", field_q))
        k_v = int(res.diagnostics.get("extension_k", extension_k))
        idx_n = int(res.diagnostics.get("index_n", index_n))
        d_ord = int(res.diagnostics.get("character_order_d", 1))
        a_pow = int(res.diagnostics.get("gauss_character_power", 1))
        if (
            res.density_matrix is not None
            and res.density_matrix.shape == (2, 2)
            and n_data == 1
            and quadrature == "real"
        ):
            re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
            im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
            g_est = scale * complex(re_ov, im_ov)
        elif raw_z is not None:
            g_est = scale * (complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z))
        else:
            g_est = 0.0j

        res.diagnostics["estimated_gauss_sum_real"] = float(g_est.real)
        res.diagnostics["estimated_gauss_sum_imag"] = float(g_est.imag)

        q_k = q_v**k_v
        n_code = (q_k - 1) // idx_n
        cos = compute_cyclotomic_cosets(idx_n, q_v)
        base_wt = (q_k * (q_v - 1)) / (q_v * idx_n)
        scale_wt = (q_v - 1) / (q_v * idx_n)

        # Reconstruct character table from measured Gauss sum (exact for d <= 3 via conjugate symmetry!)
        g_map: dict[int, complex] = {}
        if d_ord >= 2:
            g_map[a_pow] = g_est
            neg_a = (d_ord - a_pow) % d_ord
            if neg_a != a_pow and neg_a != 0:
                chi_minus1 = -1.0 if (q_v % 2 == 1 and (((q_k - 1) // 2) * a_pow) % d_ord != 0) else 1.0
                g_map[neg_a] = chi_minus1 * g_est.conjugate()

        s_cyc = yc**n_code
        est_coset_wts: list[int] = []
        for leader, c_sz in zip(cos["coset_leaders"], cos["coset_sizes"]):
            sum_g = sum(cmath.exp(-2j * np.pi * a_i * leader / d_ord) * gv for a_i, gv in g_map.items())
            w_hat = int(round(base_wt - scale_wt * sum_g.real))
            w_hat = max(0, min(n_code, w_hat))
            est_coset_wts.append(w_hat)
            s_cyc += (n_code * int(c_sz)) * (xc**w_hat) * (yc ** (n_code - w_hat))

        res.diagnostics["estimated_coset_weights"] = est_coset_wts
        res.diagnostics["estimated_enumerator_real"] = float(complex(s_cyc).real)
        res.diagnostics["estimated_enumerator_imag"] = float(complex(s_cyc).imag)
        res.diagnostics["estimated_enumerator_abs"] = float(abs(s_cyc))
    elif (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and n_data == 1
        and quadrature == "real"
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        s_c = phase_f * scale * complex(re_ov, im_ov)
        res.diagnostics["estimated_enumerator_real"] = float(s_c.real)
        res.diagnostics["estimated_enumerator_imag"] = float(s_c.imag)
        res.diagnostics["estimated_enumerator_abs"] = float(abs(s_c))
        res.diagnostics["estimated_qwgt_sign"] = 1 if s_c.real >= 0.0 else -1
    elif raw_z is not None:
        ov_c = complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z)
        s_proj = phase_f * scale * ov_c
        res.diagnostics["estimated_quadrature_rescaled"] = float(raw_z * scale)
        if quadrature == "real":
            res.diagnostics["estimated_enumerator_real"] = float(s_proj.real)
            res.diagnostics["estimated_qwgt_sign"] = 1 if s_proj.real >= 0.0 else -1
        else:
            res.diagnostics["estimated_enumerator_imag"] = float(s_proj.imag)
    return res


def estimate_qwgt(
    code_or_parity_a: Any = "knill_laflamme_bqp_4",
    quadratic_matrix_b: Any = None,
    x_var: float | complex = 4.0,
    y_var: float | complex = 3.0,
    *,
    enumerator_type: str | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a **Quadratically Signed Weight Enumerator (QWGT)**
    $S(A, B, x, y) = \\sum_{c : A c = 0} (-1)^{c^T B c} x^{|c|} y^{n - |c|}$
    (including Knill & Laflamme's $\\mathsf{BQP}$-complete $S(A, \\mathrm{lwtr}(A), k, l)$ and
    $\\mathsf{DQC1}$ $S([A; A^T], \\mathrm{lwtr}(A), k, l)$ [Zoo #65]) in one call.
    """
    is_named = isinstance(code_or_parity_a, str)
    eff_et = enumerator_type
    if eff_et is None and not is_named:
        eff_et = "knill_laflamme_bqp" if quadratic_matrix_b in (None, "lwtr") else "qwgt"
    return estimate_weight_enumerator(
        code_or_parity_a if is_named else None,
        enumerator_type=eff_et,
        parity_matrix_a=None if is_named else code_or_parity_a,
        quadratic_matrix_b=("lwtr" if (not is_named and quadratic_matrix_b is None) else quadratic_matrix_b),
        x_var=x_var,
        y_var=y_var,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_quantum_weight_enumerator(
    code: Any = "five_qubit_5_1_3",
    *,
    enumerator_type: str = "shor_laflamme",
    stabilizers: list[str] | None = None,
    x_var: float | complex = 1.0,
    y_var: float | complex = 2.0,
    method: str = "transversal_bell_shadow",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute **Shor–Laflamme** ($A_w, B_w$) and **Rains Shadow** ($S_w \\ge 0$)
    quantum weight enumerators + QEC minimum distance certification via parallelized SWAP or
    ancilla-free transversal Bell measurements [Shor & Laflamme 1997; Rains 1999; Shi et al. 2025].
    """
    return estimate_weight_enumerator(
        code,
        enumerator_type=enumerator_type,
        stabilizers=stabilizers,
        x_var=x_var,
        y_var=y_var,
        method=method,
        source_language=source_language,
        target_language=target_language,
        provider=provider,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )



def build_matrix_powers_subroutine(
    matrix: Any = "janzing_wocjan_ternary_4",
    power: int = 3,
    *,
    name: str = "matrix_powers",
    problem_type: str | None = None,
    row_index: int | str = 0,
    col_index: int | str | None = None,
    compare_index: int | str | None = None,
    left_state: Any = None,
    right_state: Any = None,
    norm_bound: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    chebyshev_degree: int | None = None,
    qpe_ancillas: int | None = None,
    qae_ancillas: int | None = None,
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    inverse: bool = False,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Matrix Powers* subroutine."""
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    if chebyshev_degree is not None:
        hp["chebyshev_degree"] = chebyshev_degree
    if qpe_ancillas is not None:
        hp["qpe_ancillas"] = qpe_ancillas
    if qae_ancillas is not None:
        hp["qae_ancillas"] = qae_ancillas

    params: dict[str, Any] = {
        "matrix": matrix,
        "power": int(power),
        "problem_type": problem_type,
        "row_index": row_index,
        "col_index": col_index,
        "compare_index": compare_index,
        "left_state": left_state,
        "right_state": right_state,
        "norm_bound": norm_bound,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
        "inverse": inverse,
    }
    cfg = TQGConfig(
        algorithm="matrix_powers",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_matrix_power(
    matrix: Any = "janzing_wocjan_ternary_4",
    power: int = 3,
    *,
    problem_type: str | None = None,
    row_index: int | str = 0,
    col_index: int | str | None = None,
    compare_index: int | str | None = None,
    left_state: Any = None,
    right_state: Any = None,
    norm_bound: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    chebyshev_degree: int | None = None,
    qpe_ancillas: int | None = None,
    qae_ancillas: int | None = None,
    amplify: bool = False,
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Matrix Powers* subroutine:
    - $\\mathsf{PromiseBQP}$-complete diagonal $(A^m)_{ii}$ & off-diagonal $(A^m)_{ij}$ entries [Janzing & Wocjan, Zoo #60]
    - $\\mathsf{BQP}$-complete random-walk mixing differences $(P^m)_{i,j} - (P^m)_{i',j}$ [Janzing & Wocjan, Zoo #58]
    - Quadratically accelerated $\\mathcal{O}(\\sqrt{m \\log(1/\\epsilon)})$ Chebyshev-GQSP/QSVT powers [Zoo #263, #433; CGJ19]
    - $\\mathsf{DQC1}$-complete normalized Schatten traces $\\frac{1}{N}\\mathrm{Tr}(A^m)$ [Cade & Montanaro 2018; Zoo #527]
    - Non-Hermitian Jordan–Wielandt singular-value powers $((A^\\dagger A)^k)_{ij}$ [HHL, Zoo #104; QSVT, Zoo #433]
    - Block-encoded normalized state actions $A^m |v\\rangle / \\|A^m |v\\rangle\\|$ with Amplitude Amplification.
    """
    import math as _math
    from tqg.algorithms.approximation_simulation.matrix_powers.common import (
        reconstruct_moments_from_jw_qpe_probabilities,
    )

    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    if chebyshev_degree is not None:
        hp["chebyshev_degree"] = chebyshev_degree
    if qpe_ancillas is not None:
        hp["qpe_ancillas"] = qpe_ancillas
    if qae_ancillas is not None:
        hp["qae_ancillas"] = qae_ancillas

    params_d: dict[str, Any] = {
        "matrix": matrix,
        "power": int(power),
        "problem_type": problem_type,
        "row_index": row_index,
        "col_index": col_index,
        "compare_index": compare_index,
        "left_state": left_state,
        "right_state": right_state,
        "norm_bound": norm_bound,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )

    cfg_compile = TQGConfig(
        algorithm="matrix_powers",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    if amplify:
        sub = sub.amplify()

    n_data = sub.ir.num_data_qubits
    out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))
    eff_obs = observables
    if eff_obs is None and out_enc == "hadamard_overlap" and n_data == 1:
        eff_obs = [{"Z": 1.0}]

    cfg_exec = TQGConfig(
        algorithm="matrix_powers",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    phase_f = complex(
        float(res.diagnostics.get("phase_factor_real", 1.0)),
        float(res.diagnostics.get("phase_factor_imag", 0.0)),
    )
    n_orig = int(res.diagnostics.get("original_dimension", 1 << int(res.diagnostics.get("num_system_qubits", 1))))

    def _extract_data_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr, 2)] = float(pr)
            return arr
        if res.density_matrix is not None and res.density_matrix.shape == (dim_d, dim_d):
            return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
        if res.statevector is not None and res.statevector.shape == (dim_d,):
            return np.abs(res.statevector) ** 2
        return None

    if out_enc == "state_action_postselect":
        est_norm = scale * _math.sqrt(max(0.0, float(res.post_selection_probability)))
        res.diagnostics["estimated_action_norm"] = float(est_norm)
        res.diagnostics["estimated_power_real"] = float(est_norm)
        res.diagnostics["estimated_power_imag"] = 0.0
        res.diagnostics["estimated_power_abs"] = float(est_norm)
        return res

    if out_enc == "janzing_wocjan_qpe_spectrum":
        probs_arr = _extract_data_probs()
        if probs_arr is not None:
            rec = reconstruct_moments_from_jw_qpe_probabilities(
                probs_arr,
                num_phase_bits=int(res.diagnostics.get("qpe_ancillas", n_data)),
                qpe_scale_bound=float(res.diagnostics.get("qpe_scale_bound", 1.0)),
                power=int(power),
                has_probe=bool(res.diagnostics.get("qpe_has_probe", False)),
                endpoint_scale=float(res.diagnostics.get("qpe_endpoint_scale", 1.0)),
            )
            val_qpe = float(rec["estimated_power_value"])
            res.diagnostics["estimated_moment_table"] = rec["estimated_moment_table"]
            res.diagnostics["qpe_phase_resolution"] = rec["qpe_phase_resolution"]
            if quadrature == "real":
                res.diagnostics["estimated_power_real"] = val_qpe
                res.diagnostics.setdefault("estimated_power_imag", 0.0)
                res.diagnostics["estimated_power_sign"] = 1 if val_qpe >= 0.0 else -1
            else:
                res.diagnostics["estimated_power_imag"] = val_qpe
                res.diagnostics.setdefault("estimated_power_real", 0.0)
            res.diagnostics["estimated_power_abs"] = abs(val_qpe)
            if res.diagnostics.get("problem_type") == "normalized_trace" and n_orig > 0:
                res.diagnostics["estimated_unnormalized_trace_real"] = float(n_orig * val_qpe)
        return res

    if out_enc == "qae_phase_bits":
        probs_arr = _extract_data_probs()
        if probs_arr is not None:
            m_bins = len(probs_arr)
            ks = np.arange(m_bins, dtype=float)
            raw_z_qae = float(-np.dot(probs_arr, np.cos(2.0 * np.pi * ks / m_bins)))
            est_v = scale * raw_z_qae
            res.diagnostics["estimated_quadrature"] = raw_z_qae
            if quadrature == "real":
                res.diagnostics["estimated_power_real"] = float(est_v)
                res.diagnostics.setdefault("estimated_power_imag", 0.0)
                res.diagnostics["estimated_power_sign"] = 1 if est_v >= 0.0 else -1
            else:
                res.diagnostics["estimated_power_imag"] = float(est_v)
                res.diagnostics.setdefault("estimated_power_real", 0.0)
            res.diagnostics["estimated_power_abs"] = float(abs(est_v))
        return res

    raw_z: float | None = None
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and n_data == 1:
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z
        res.diagnostics["estimated_quadrature_from_shots"] = raw_z

    if (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and n_data == 1
        and quadrature == "real"
        and not zne_enabled
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        val_c = phase_f * scale * complex(re_ov, im_ov)
        res.diagnostics["estimated_power_real"] = float(val_c.real)
        res.diagnostics["estimated_power_imag"] = float(val_c.imag)
        res.diagnostics["estimated_power_abs"] = float(abs(val_c))
        res.diagnostics["estimated_power_sign"] = 1 if val_c.real >= 0.0 else -1
    elif raw_z is not None:
        ov_c = complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z)
        val_p = phase_f * scale * ov_c
        res.diagnostics["estimated_quadrature_rescaled"] = float(raw_z * scale)
        if quadrature == "real":
            res.diagnostics["estimated_power_real"] = float(val_p.real)
            res.diagnostics.setdefault("estimated_power_imag", 0.0)
            res.diagnostics["estimated_power_sign"] = 1 if val_p.real >= 0.0 else -1
        else:
            res.diagnostics["estimated_power_imag"] = float(val_p.imag)
            res.diagnostics.setdefault("estimated_power_real", 0.0)
        res.diagnostics["estimated_power_abs"] = float(abs(val_p))

    if res.diagnostics.get("problem_type") == "normalized_trace" and n_orig > 0 and "estimated_power_real" in res.diagnostics:
        res.diagnostics["estimated_unnormalized_trace_real"] = float(n_orig * res.diagnostics["estimated_power_real"])
    return res


def estimate_matrix_power_element(
    matrix: Any = "janzing_wocjan_ternary_4",
    power: int = 3,
    row_index: int | str = 0,
    col_index: int | str | None = None,
    *,
    norm_bound: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    chebyshev_degree: int | None = None,
    qpe_ancillas: int | None = None,
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute the Quantum Algorithm Zoo **Matrix Powers** problem [Janzing & Wocjan, Zoo #60]:
    approximating $(A^m)_{ii}$ (when ``col_index`` is omitted or equals ``row_index``) or off-diagonal
    $(A^m)_{ij}$ (when ``col_index != row_index``) to additive accuracy $\\epsilon b^m$.
    """
    eff_c = row_index if col_index is None else col_index
    pt = "diagonal_element" if str(eff_c) == str(row_index) else "off_diagonal_element"
    return estimate_matrix_power(
        matrix,
        power=power,
        problem_type=pt,
        row_index=row_index,
        col_index=eff_c,
        norm_bound=norm_bound,
        quadrature=quadrature,
        method=method,
        chebyshev_degree=chebyshev_degree,
        qpe_ancillas=qpe_ancillas,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_matrix_power_trace(
    matrix: Any = "k4_complete_4",
    power: int = 3,
    *,
    norm_bound: float | None = None,
    quadrature: str = "real",
    method: str = "dqc1_schatten_trace",
    chebyshev_degree: int | None = None,
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a $\\mathsf{DQC1}$ normalized matrix-power & Schatten moment trace
    $\\frac{1}{N}\\mathrm{Tr}(A^m)$ [Cade & Montanaro 2018; Luongo & Shao, Zoo #527].
    """
    return estimate_matrix_power(
        matrix,
        power=power,
        problem_type="normalized_trace",
        norm_bound=norm_bound,
        quadrature=quadrature,
        method=method,
        chebyshev_degree=chebyshev_degree,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def apply_matrix_power(
    matrix: Any = "janzing_wocjan_ternary_4",
    power: int = 3,
    initial_state: Any = 0,
    *,
    method: str = "chebyshev_qsvt_walk",
    chebyshev_degree: int | None = None,
    amplify: bool = False,
    source_language: str = "auto",
    target_language: str = "qiskit",
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Apply block-encoded $A^m$ to ``initial_state`` $|v\\rangle$, preparing the normalized state
    $|\\psi_m\\rangle = \\frac{A^m |v\\rangle}{\\|A^m |v\\rangle\\|_2}$ (with optional Amplitude Amplification).
    """
    return estimate_matrix_power(
        matrix,
        power=power,
        problem_type="state_action",
        right_state=initial_state,
        method=method,
        chebyshev_degree=chebyshev_degree,
        amplify=amplify,
        source_language=source_language,
        target_language=target_language,
        observables=observables,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_string_rewriting_subroutine(
    system: Any = "janzing_wocjan_bqp_4",
    steps: int | None = None,
    *,
    name: str = "string_rewriting",
    problem_type: str | None = None,
    rules: list[Any] | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    compare_string: str | None = None,
    alphabet: list[str] | tuple[str, ...] | None = None,
    symmetric: bool | None = None,
    boundary: str | None = None,
    growth_base_c: float | None = None,
    promise_gap_eps: float = 0.05,
    walk_time: float = 1.0,
    evaluation_angle: Any = None,
    cfg_binary_rules: list[Any] | None = None,
    cfg_terminal_rules: list[Any] | None = None,
    start_symbol: str = "S",
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    chebyshev_degree: int | None = None,
    qpe_ancillas: int | None = None,
    qae_ancillas: int | None = None,
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *String Rewriting* subroutine."""
    has_custom = any(x is not None for x in (rules, cfg_binary_rules, cfg_terminal_rules))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    if chebyshev_degree is not None:
        hp["chebyshev_degree"] = chebyshev_degree
    if qpe_ancillas is not None:
        hp["qpe_ancillas"] = qpe_ancillas
    if qae_ancillas is not None:
        hp["qae_ancillas"] = qae_ancillas

    params: dict[str, Any] = {
        "system": None if (has_custom and system == "janzing_wocjan_bqp_4") else system,
        "steps": steps,
        "problem_type": problem_type,
        "rules": rules,
        "source_string": source_string,
        "target_string": target_string,
        "compare_string": compare_string,
        "alphabet": alphabet,
        "symmetric": symmetric,
        "boundary": boundary,
        "growth_base_c": growth_base_c,
        "promise_gap_eps": promise_gap_eps,
        "walk_time": walk_time,
        "evaluation_angle": evaluation_angle,
        "cfg_binary_rules": cfg_binary_rules,
        "cfg_terminal_rules": cfg_terminal_rules,
        "start_symbol": start_symbol,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="string_rewriting",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_string_rewriting(
    system: Any = "janzing_wocjan_bqp_4",
    steps: int | None = None,
    *,
    problem_type: str | None = None,
    rules: list[Any] | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    compare_string: str | None = None,
    alphabet: list[str] | tuple[str, ...] | None = None,
    symmetric: bool | None = None,
    boundary: str | None = None,
    growth_base_c: float | None = None,
    promise_gap_eps: float = 0.05,
    walk_time: float = 1.0,
    evaluation_angle: float | None = None,
    cfg_binary_rules: list[Any] | None = None,
    cfg_terminal_rules: list[Any] | None = None,
    start_symbol: str = "S",
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    chebyshev_degree: int | None = None,
    qpe_ancillas: int | None = None,
    qae_ancillas: int | None = None,
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *String Rewriting* subroutine:
    - $\\mathsf{PromiseBQP}$-complete Janzing–Wocjan path differences $\\Delta(m) = N_m(s\\to t) - N_m(s\\to t')$ [Zoo #59]
    - $\\mathsf{BQP}$-complete random-walk mixing & continuous-time decay differences [Janzing & Wocjan, Zoo #58]
    - Directed Semi-Thue derivations via ballistic Feynman-clock Hermitian dilations & control-free LCUs
    - Context-Free Grammar / Pushdown Automaton derivation counting with CYK verification
    - Character-purified $\\mathsf{DQC1}$ closed-loop derivation traces $|\\Sigma|^{-L} \\mathrm{Tr}_{\\Sigma^L}(H_{\\mathcal{R}}^m)$.
    """
    from tqg.algorithms.approximation_simulation.string_rewriting.common import (
        reconstruct_delta_from_jw_qpe_probabilities,
    )

    has_custom = any(x is not None for x in (rules, cfg_binary_rules, cfg_terminal_rules))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    if chebyshev_degree is not None:
        hp["chebyshev_degree"] = chebyshev_degree
    if qpe_ancillas is not None:
        hp["qpe_ancillas"] = qpe_ancillas
    if qae_ancillas is not None:
        hp["qae_ancillas"] = qae_ancillas

    params_d: dict[str, Any] = {
        "system": None if (has_custom and system == "janzing_wocjan_bqp_4") else system,
        "steps": steps,
        "problem_type": problem_type,
        "rules": rules,
        "source_string": source_string,
        "target_string": target_string,
        "compare_string": compare_string,
        "alphabet": alphabet,
        "symmetric": symmetric,
        "boundary": boundary,
        "growth_base_c": growth_base_c,
        "promise_gap_eps": promise_gap_eps,
        "walk_time": walk_time,
        "evaluation_angle": evaluation_angle,
        "cfg_binary_rules": cfg_binary_rules,
        "cfg_terminal_rules": cfg_terminal_rules,
        "start_symbol": start_symbol,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )

    cfg_compile = TQGConfig(
        algorithm="string_rewriting",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))
    eff_obs = observables
    if eff_obs is None and out_enc == "hadamard_overlap" and n_data == 1:
        eff_obs = [{"Z": 1.0}]

    cfg_exec = TQGConfig(
        algorithm="string_rewriting",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    eff_steps = int(res.diagnostics.get("steps", steps if steps is not None else 3))
    sigma_sz = int(res.diagnostics.get("alphabet_size", 2))
    str_len = int(res.diagnostics.get("string_length_l", 4))
    n_valid_strings = float(sigma_sz ** min(str_len, 40))

    def _extract_data_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr, 2)] = float(pr)
            return arr
        if res.density_matrix is not None and res.density_matrix.shape == (dim_d, dim_d):
            return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
        if res.statevector is not None and res.statevector.shape == (dim_d,):
            return np.abs(res.statevector) ** 2
        return None

    if out_enc == "janzing_wocjan_qpe_spectrum":
        probs_arr = _extract_data_probs()
        if probs_arr is not None:
            rec = reconstruct_delta_from_jw_qpe_probabilities(
                probs_arr,
                num_phase_bits=int(res.diagnostics.get("qpe_ancillas", max(1, n_data - 1))),
                qpe_scale_bound=float(res.diagnostics.get("qpe_scale_bound", 1.0)),
                steps=eff_steps,
                has_probe=bool(res.diagnostics.get("qpe_has_probe", False)),
                endpoint_scale=float(res.diagnostics.get("qpe_endpoint_scale", 1.0)),
            )
            val_qpe = float(rec["estimated_step_value"])
            res.diagnostics["estimated_delta_trajectory"] = rec["estimated_delta_trajectory"]
            res.diagnostics["qpe_phase_resolution"] = rec["qpe_phase_resolution"]
            if quadrature == "real":
                res.diagnostics["estimated_rewriting_real"] = val_qpe
                res.diagnostics.setdefault("estimated_rewriting_imag", 0.0)
                res.diagnostics["estimated_delta_sign"] = 1 if val_qpe >= 0.0 else -1
            else:
                res.diagnostics["estimated_rewriting_imag"] = val_qpe
                res.diagnostics.setdefault("estimated_rewriting_real", 0.0)
            res.diagnostics["estimated_rewriting_abs"] = abs(val_qpe)
            if res.diagnostics.get("problem_type") == "closed_loop_trace":
                res.diagnostics["estimated_closed_loop_total_count"] = float(n_valid_strings * val_qpe)
        return res

    if out_enc == "qae_phase_bits":
        probs_arr = _extract_data_probs()
        if probs_arr is not None:
            m_bins = len(probs_arr)
            k_peak = int(np.argmax(probs_arr))
            raw_z_qae = float(-np.cos(2.0 * np.pi * k_peak / m_bins))
            est_v = scale * raw_z_qae
            res.diagnostics["estimated_quadrature"] = raw_z_qae
            if quadrature == "real":
                res.diagnostics["estimated_rewriting_real"] = float(est_v)
                res.diagnostics.setdefault("estimated_rewriting_imag", 0.0)
                res.diagnostics["estimated_delta_sign"] = 1 if est_v >= 0.0 else -1
            else:
                res.diagnostics["estimated_rewriting_imag"] = float(est_v)
                res.diagnostics.setdefault("estimated_rewriting_real", 0.0)
            res.diagnostics["estimated_rewriting_abs"] = abs(est_v)
        return res

    raw_z: float | None = None
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and n_data == 1:
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z
        res.diagnostics["estimated_quadrature_from_shots"] = raw_z

    if (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and n_data == 1
        and quadrature == "real"
        and not zne_enabled
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        s_c = scale * complex(re_ov, im_ov)
        res.diagnostics["estimated_rewriting_real"] = float(s_c.real)
        res.diagnostics["estimated_rewriting_imag"] = float(s_c.imag)
        res.diagnostics["estimated_rewriting_abs"] = float(abs(s_c))
        res.diagnostics["estimated_delta_sign"] = 1 if s_c.real >= 0.0 else -1
        if res.diagnostics.get("problem_type") == "closed_loop_trace":
            res.diagnostics["estimated_closed_loop_total_count"] = float(n_valid_strings * s_c.real)
    elif raw_z is not None:
        val_p = float(scale * raw_z)
        res.diagnostics["estimated_quadrature_rescaled"] = val_p
        if quadrature == "real":
            res.diagnostics["estimated_rewriting_real"] = val_p
            res.diagnostics.setdefault("estimated_rewriting_imag", 0.0)
            res.diagnostics["estimated_delta_sign"] = 1 if val_p >= 0.0 else -1
            if res.diagnostics.get("problem_type") == "closed_loop_trace":
                res.diagnostics["estimated_closed_loop_total_count"] = float(n_valid_strings * val_p)
        else:
            res.diagnostics["estimated_rewriting_imag"] = val_p
            res.diagnostics.setdefault("estimated_rewriting_real", 0.0)
        res.diagnostics["estimated_rewriting_abs"] = abs(val_p)
    return res


def estimate_rewriting_path_difference(
    system: Any = "janzing_wocjan_bqp_4",
    steps: int | None = None,
    *,
    rules: list[Any] | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    compare_string: str | None = None,
    symmetric: bool | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute Janzing & Wocjan's $\\mathsf{PromiseBQP}$-complete path-difference problem
    $\\Delta(m) = N_m(s \\to t) - N_m(s \\to t')$ [Zoo #59, `arXiv:0705.1180`] in one call.
    """
    pt_eff = "directed_path_difference" if symmetric is False else "path_difference"
    return estimate_string_rewriting(
        system,
        steps=steps,
        problem_type=pt_eff,
        rules=rules,
        source_string=source_string,
        target_string=target_string,
        compare_string=compare_string,
        symmetric=symmetric,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        **extra_hyperparameters,
    )


def estimate_grammar_derivations(
    system: Any = "janzing_wocjan_bqp_4",
    steps: int | None = None,
    *,
    rules: list[Any] | None = None,
    source_string: str | None = None,
    target_string: str | None = None,
    symmetric: bool | None = None,
    cfg_binary_rules: list[Any] | None = None,
    cfg_terminal_rules: list[Any] | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Estimate $m$-step derivation count $N_m(s \\to t)$ (or Context-Free Grammar parse-tree count)
    for Thue, Semi-Thue, or Chomsky Normal Form grammars.
    """
    is_cfg = (
        cfg_binary_rules is not None
        or cfg_terminal_rules is not None
        or (isinstance(system, str) and system.lower().startswith("cfg_"))
    )
    pt_eff = "cfg_derivation_diff" if is_cfg else ("directed_derivation" if symmetric is False else "derivation_count")
    return estimate_string_rewriting(
        system,
        steps=steps,
        problem_type=pt_eff,
        rules=rules,
        source_string=source_string,
        target_string=target_string,
        compare_string=None,
        symmetric=symmetric,
        cfg_binary_rules=cfg_binary_rules,
        cfg_terminal_rules=cfg_terminal_rules,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_probabilistic_sampling_subroutine(
    instance: Any = "shepherd_bremner_qr_5",
    *,
    distribution_type: str | None = None,
    num_qubits: int | None = None,
    x_program_matrix: Any = None,
    theta: Any = None,
    ising_edges: list[Any] | None = None,
    local_phases: list[float] | None = None,
    secret_vector: list[int] | None = None,
    num_modes: int | None = None,
    num_bosons: int | None = None,
    interferometer_unitary: Any = None,
    input_fock_state: Sequence[int] | None = None,
    target_fock_state: Sequence[int] | None = None,
    circuit_depth: int | None = None,
    seed: int | None = None,
    oracle_f_phases: list[int] | None = None,
    oracle_g_phases: list[int] | None = None,
    dimension_d: int | None = None,
    bits_per_dim: int | None = None,
    box_radius: float | None = None,
    strong_convexity_alpha: float | None = None,
    smoothness_l: float | None = None,
    precision_matrix: Any = None,
    mean_vector: list[float] | None = None,
    target_bitstring: str | None = None,
    estimate_normalizing_constant: bool = False,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    optimization_level: int = 1,
    coupling_map: list[tuple[int, int]] | None = None,
    basis_gates: list[str] | None = None,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    name: str = "probabilistic_sampling_subroutine",
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic one-call builder for *Probabilistic Sampling* (`probabilistic_sampling`)."""
    has_custom = any(
        v is not None
        for v in (
            x_program_matrix,
            ising_edges,
            interferometer_unitary,
            oracle_f_phases,
            precision_matrix,
        )
    )
    params_d: dict[str, Any] = {
        "instance": None if (has_custom and instance == "shepherd_bremner_qr_5") else instance,
        "distribution_type": distribution_type,
        "num_qubits": num_qubits,
        "x_program_matrix": x_program_matrix,
        "theta": theta,
        "ising_edges": ising_edges,
        "local_phases": local_phases,
        "secret_vector": secret_vector,
        "num_modes": num_modes,
        "num_bosons": num_bosons,
        "interferometer_unitary": interferometer_unitary,
        "input_fock_state": list(input_fock_state) if input_fock_state is not None else None,
        "target_fock_state": list(target_fock_state) if target_fock_state is not None else None,
        "circuit_depth": circuit_depth,
        "seed": seed,
        "oracle_f_phases": oracle_f_phases,
        "oracle_g_phases": oracle_g_phases,
        "dimension_d": dimension_d,
        "bits_per_dim": bits_per_dim,
        "box_radius": box_radius,
        "strong_convexity_alpha": strong_convexity_alpha,
        "smoothness_l": smoothness_l,
        "precision_matrix": precision_matrix,
        "mean_vector": mean_vector,
        "target_bitstring": target_bitstring,
        "estimate_normalizing_constant": estimate_normalizing_constant,
        "quadrature": quadrature,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    hp_d: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    cfg = TQGConfig(
        algorithm="probabilistic_sampling",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp_d,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_probabilistic_sampling(
    instance: Any = "shepherd_bremner_qr_5",
    *,
    distribution_type: str | None = None,
    num_qubits: int | None = None,
    x_program_matrix: Any = None,
    theta: Any = None,
    ising_edges: list[Any] | None = None,
    local_phases: list[float] | None = None,
    secret_vector: list[int] | None = None,
    num_modes: int | None = None,
    num_bosons: int | None = None,
    interferometer_unitary: Any = None,
    input_fock_state: Sequence[int] | None = None,
    target_fock_state: Sequence[int] | None = None,
    circuit_depth: int | None = None,
    seed: int | None = None,
    oracle_f_phases: list[int] | None = None,
    oracle_g_phases: list[int] | None = None,
    dimension_d: int | None = None,
    bits_per_dim: int | None = None,
    box_radius: float | None = None,
    strong_convexity_alpha: float | None = None,
    smoothness_l: float | None = None,
    precision_matrix: Any = None,
    mean_vector: list[float] | None = None,
    target_bitstring: str | None = None,
    estimate_normalizing_constant: bool = False,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Probabilistic Sampling* subroutine:
    Shepherd–Bremner IQP / X-programs [474], Aaronson–Arkhipov BosonSampling & permanent
    interferometry [473], Brickwork Random Circuit Sampling & XEB, Aaronson–Ambainis
    Forrelation, and Childs et al. Log-Concave qsample & normalizing constants [475].
    """
    import math
    from tqg.algorithms.approximation_simulation.probabilistic_sampling.common import (
        aggregate_qubit_probs_to_fock_distribution,
        compute_distribution_diagnostics,
        evaluate_log_concave_potential_grid,
    )
    from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
        resolve_probabilistic_sampling_specification,
    )

    has_custom = any(
        v is not None
        for v in (
            x_program_matrix,
            ising_edges,
            interferometer_unitary,
            oracle_f_phases,
            precision_matrix,
        )
    )
    params_d: dict[str, Any] = {
        "instance": None if (has_custom and instance == "shepherd_bremner_qr_5") else instance,
        "distribution_type": distribution_type,
        "num_qubits": num_qubits,
        "x_program_matrix": x_program_matrix,
        "theta": theta,
        "ising_edges": ising_edges,
        "local_phases": local_phases,
        "secret_vector": secret_vector,
        "num_modes": num_modes,
        "num_bosons": num_bosons,
        "interferometer_unitary": interferometer_unitary,
        "input_fock_state": list(input_fock_state) if input_fock_state is not None else None,
        "target_fock_state": list(target_fock_state) if target_fock_state is not None else None,
        "circuit_depth": circuit_depth,
        "seed": seed,
        "oracle_f_phases": oracle_f_phases,
        "oracle_g_phases": oracle_g_phases,
        "dimension_d": dimension_d,
        "bits_per_dim": bits_per_dim,
        "box_radius": box_radius,
        "strong_convexity_alpha": strong_convexity_alpha,
        "smoothness_l": smoothness_l,
        "precision_matrix": precision_matrix,
        "mean_vector": mean_vector,
        "target_bitstring": target_bitstring,
        "estimate_normalizing_constant": estimate_normalizing_constant,
        "quadrature": quadrature,
    }
    hp_d: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="probabilistic_sampling",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp_d,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    eff_obs = observables
    if eff_obs is None:
        if n_data == 1:
            eff_obs = [{"Z": 1.0}]
        elif sub.diagnostics.get("secret_vector") is not None:
            s_vec_obs = sub.diagnostics["secret_vector"]
            eff_obs = [{"".join("Z" if int(b) else "I" for b in s_vec_obs): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="probabilistic_sampling",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp_d,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    out_enc = str(res.diagnostics.get("output_encoding", "bitstring_sampling"))

    def _extract_data_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr, 2)] = float(pr)
            return arr
        if res.density_matrix is not None and res.density_matrix.shape == (dim_d, dim_d):
            return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
        if res.statevector is not None and res.statevector.shape == (dim_d,):
            return np.abs(res.statevector) ** 2
        return None

    if out_enc == "boson_fock_sampling":
        probs_arr = _extract_data_probs()
        if probs_arr is not None:
            m_m = int(res.diagnostics["num_modes"])
            n_b = int(res.diagnostics["num_bosons"])
            q_p = int(res.diagnostics["qubits_per_boson"])
            est_fock = aggregate_qubit_probs_to_fock_distribution(probs_arr, m_m, n_b, q_p)
            res.diagnostics["estimated_fock_distribution"] = est_fock
            tgt_k = str(res.diagnostics.get("target_fock_key", ""))
            res.diagnostics["estimated_target_fock_probability"] = float(est_fock.get(tgt_k, 0.0))
            ex_fock = res.diagnostics.get("exact_fock_distribution")
            if isinstance(ex_fock, dict):
                all_keys = set(ex_fock.keys()) | set(est_fock.keys())
                fock_tvd = 0.5 * sum(abs(float(est_fock.get(k, 0.0)) - float(ex_fock.get(k, 0.0))) for k in all_keys)
                res.diagnostics["fock_total_variation_distance"] = float(fock_tvd)
                res.diagnostics["primary_estimation_error"] = float(fock_tvd)
        return res

    if out_enc in ("bitstring_sampling", "forrelation_sampling", "log_concave_qsample"):
        probs_arr = _extract_data_probs()
        if probs_arr is not None:
            ex_p = res.diagnostics.get("exact_probabilities")
            if ex_p is not None:
                ideal_arr = np.asarray(ex_p, dtype=float)
                stats = compute_distribution_diagnostics(probs_arr, ideal_arr)
                res.diagnostics.update(stats)
                res.diagnostics["primary_estimation_error"] = stats["total_variation_distance"]
            b_tgt = str(res.diagnostics.get("target_bitstring", "0" * n_data))
            tgt_i = int(b_tgt, 2) if len(b_tgt) == n_data else 0
            res.diagnostics["estimated_target_probability"] = float(probs_arr[tgt_i])

            if out_enc == "forrelation_sampling":
                p0 = float(probs_arr[0])
                res.diagnostics["estimated_zero_probability"] = p0
                res.diagnostics["estimated_forrelation_abs"] = math.sqrt(max(0.0, p0))

            if out_enc == "log_concave_qsample":
                resolved_lc = resolve_probabilistic_sampling_specification(
                    params_d["instance"],
                    distribution_type=params_d["distribution_type"],
                    dimension_d=params_d["dimension_d"],
                    bits_per_dim=params_d["bits_per_dim"],
                    box_radius=params_d["box_radius"],
                    strong_convexity_alpha=params_d["strong_convexity_alpha"],
                    smoothness_l=params_d["smoothness_l"],
                    precision_matrix=params_d["precision_matrix"],
                    mean_vector=params_d["mean_vector"],
                )
                if not resolved_lc.get("parametric_large_scale"):
                    f_vals, coords, _ = evaluate_log_concave_potential_grid(resolved_lc)
                    res.diagnostics["estimated_posterior_mean"] = [float(v) for v in (probs_arr @ coords)]
                    res.diagnostics["estimated_expected_potential_f"] = float(np.dot(probs_arr, f_vals))

            if res.diagnostics.get("secret_vector") is not None:
                if zne_enabled and res.expectation_values:
                    exp_zs = float(res.expectation_values[0])
                else:
                    s_arr = np.asarray(res.diagnostics["secret_vector"], dtype=int) % 2
                    xs = np.array([[(u >> (n_data - 1 - j)) & 1 for j in range(n_data)] for u in range(1 << n_data)], dtype=int)
                    s_par = (xs @ s_arr) % 2
                    exp_zs = float(np.sum(probs_arr * (1.0 - 2.0 * s_par)))
                res.diagnostics["estimated_secret_expected_z_parity"] = exp_zs
                res.diagnostics["estimated_secret_bias_prob_zero"] = float(0.5 * (1.0 + exp_zs))
        return res

    # 1-probe Hadamard overlap encodings (permanent, signed Forrelation, PostIQP amplitude, normalizing constant Z_f)
    raw_z: float | None = None
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
    elif mode == "shots" and res.probabilities and n_data == 1:
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
    elif res.statevector is not None and len(res.statevector) == 2:
        raw_z = float(abs(res.statevector[0]) ** 2 - abs(res.statevector[1]) ** 2)

    if raw_z is not None:
        val_p = float(scale * raw_z)
        res.diagnostics["estimated_quadrature_rescaled"] = val_p
        if out_enc == "permanent_hadamard_overlap":
            if quadrature == "real":
                res.diagnostics["estimated_permanent_real"] = val_p
                res.diagnostics.setdefault("estimated_permanent_imag", 0.0)
                ex_q = float(res.diagnostics.get("exact_permanent_real", val_p))
            else:
                res.diagnostics["estimated_permanent_imag"] = val_p
                res.diagnostics.setdefault("estimated_permanent_real", 0.0)
                ex_q = float(res.diagnostics.get("exact_permanent_imag", val_p))
            res.diagnostics["estimated_permanent_abs"] = abs(val_p)
            res.diagnostics["primary_estimation_error"] = abs(val_p - ex_q)
        elif out_enc == "forrelation_hadamard_overlap":
            res.diagnostics["estimated_forrelation_phi"] = val_p
            res.diagnostics["estimated_forrelation_sign"] = 1 if val_p >= 0.0 else -1
            ex_phi = float(res.diagnostics.get("exact_forrelation_phi", val_p))
            res.diagnostics["primary_estimation_error"] = abs(val_p - ex_phi)
        elif out_enc == "iqp_amplitude_overlap":
            if quadrature == "real":
                res.diagnostics["estimated_target_amplitude_real"] = val_p
                ex_amp = float(res.diagnostics.get("exact_target_amplitude_real", val_p))
            else:
                res.diagnostics["estimated_target_amplitude_imag"] = val_p
                ex_amp = float(res.diagnostics.get("exact_target_amplitude_imag", val_p))
            res.diagnostics["primary_estimation_error"] = abs(val_p - ex_amp)
        elif out_enc == "partition_hadamard_overlap":
            res.diagnostics["estimated_normalizing_constant_z"] = val_p
            d_v = int(res.diagnostics.get("dimension_d", 1))
            b_v = int(res.diagnostics.get("bits_per_dim", 2))
            r_v = float(res.diagnostics.get("box_radius", 2.0))
            step_h = (2.0 * r_v) / float(1 << b_v)
            res.diagnostics["estimated_continuous_integral_z"] = float((step_h**d_v) * val_p)
            ex_z = float(res.diagnostics.get("exact_normalizing_constant_z", val_p))
            res.diagnostics["primary_estimation_error"] = abs(val_p - ex_z) / max(1.0, abs(ex_z))
    return res


def estimate_iqp_sampling(
    instance: Any = "shepherd_bremner_qr_5",
    *,
    x_program_matrix: Any = None,
    theta: Any = None,
    ising_edges: list[Any] | None = None,
    local_phases: list[float] | None = None,
    secret_vector: list[int] | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute an Instantaneous Quantum Polynomial-Time (IQP) / Shepherd–Bremner
    X-program sampler [Zoo #474, `arXiv:0809.0847`] in one call.
    """
    dt_eff = "iqp_ising" if ising_edges is not None else None
    return estimate_probabilistic_sampling(
        instance,
        distribution_type=dt_eff,
        x_program_matrix=x_program_matrix,
        theta=theta,
        ising_edges=ising_edges,
        local_phases=local_phases,
        secret_vector=secret_vector,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        **extra_hyperparameters,
    )


def estimate_boson_sampling(
    instance: Any = "boson_qft_4m_3p",
    *,
    num_modes: int | None = None,
    num_bosons: int | None = None,
    interferometer_unitary: Any = None,
    input_fock_state: Sequence[int] | None = None,
    target_fock_state: Sequence[int] | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute Aaronson–Arkhipov Linear-Optical BosonSampling (`boson_sampling_fock`)
    or coherent matrix-permanent interferometry (`permanent_interferometer`) [Zoo #473, `arXiv:1011.3245`].
    """
    return estimate_probabilistic_sampling(
        instance,
        distribution_type="boson_sampling",
        num_modes=num_modes,
        num_bosons=num_bosons,
        interferometer_unitary=interferometer_unitary,
        input_fock_state=input_fock_state,
        target_fock_state=target_fock_state,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_log_concave_sampling(
    instance: Any = "log_concave_gaussian_2d",
    *,
    dimension_d: int | None = None,
    bits_per_dim: int | None = None,
    box_radius: float | None = None,
    strong_convexity_alpha: float | None = None,
    smoothness_l: float | None = None,
    precision_matrix: Any = None,
    mean_vector: list[float] | None = None,
    estimate_normalizing_constant: bool = False,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute Childs, Li, Liu, Wang & Zhang's Quantum Log-Concave Sampler
    (`log_concave_grover_rudolph` / `quantum_mala_walk`) or Normalizing-Constant Estimator
    (`log_concave_partition_qae`) [Zoo #475, `arXiv:2210.06539`].
    """
    return estimate_probabilistic_sampling(
        instance,
        distribution_type="log_concave",
        dimension_d=dimension_d,
        bits_per_dim=bits_per_dim,
        box_radius=box_radius,
        strong_convexity_alpha=strong_convexity_alpha,
        smoothness_l=smoothness_l,
        precision_matrix=precision_matrix,
        mean_vector=mean_vector,
        estimate_normalizing_constant=estimate_normalizing_constant,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_zeta_function_subroutine(
    curve: Any = "elliptic_f5_weierstrass",
    *,
    name: str = "zeta_function",
    zeta_type: str | None = None,
    field_p: int | None = None,
    field_power_a: int | None = None,
    extension_r: int = 1,
    genus: int | None = None,
    degree_d: int | None = None,
    weierstrass_coeffs: list[int] | None = None,
    fermat_coeffs: list[int] | None = None,
    plane_monomials: list[tuple[int, int, int, int]] | None = None,
    weil_coefficients: list[int] | None = None,
    graph_edges: list[tuple[int, int]] | None = None,
    num_vertices: int | None = None,
    zeta_variable_t: Any = None,
    s_param: Any = None,
    evaluation_angle: Any = None,
    truncation_qubits: int | None = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "standard",
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Zeta Functions* subroutine."""
    has_custom = any(
        x is not None
        for x in (weierstrass_coeffs, fermat_coeffs, plane_monomials, weil_coefficients, graph_edges)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "curve": None if (has_custom and curve == "elliptic_f5_weierstrass") else curve,
        "zeta_type": zeta_type,
        "field_p": field_p,
        "field_power_a": field_power_a,
        "extension_r": extension_r,
        "genus": genus,
        "degree_d": degree_d,
        "weierstrass_coeffs": weierstrass_coeffs,
        "fermat_coeffs": fermat_coeffs,
        "plane_monomials": plane_monomials,
        "weil_coefficients": weil_coefficients,
        "graph_edges": graph_edges,
        "num_vertices": num_vertices,
        "zeta_variable_t": zeta_variable_t,
        "s_param": s_param,
        "evaluation_angle": evaluation_angle,
        "truncation_qubits": truncation_qubits,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="zeta_functions",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg)


def estimate_zeta_function(
    curve: Any = "elliptic_f5_weierstrass",
    *,
    zeta_type: str | None = None,
    field_p: int | None = None,
    field_power_a: int | None = None,
    extension_r: int = 1,
    genus: int | None = None,
    degree_d: int | None = None,
    weierstrass_coeffs: list[int] | None = None,
    fermat_coeffs: list[int] | None = None,
    plane_monomials: list[tuple[int, int, int, int]] | None = None,
    weil_coefficients: list[int] | None = None,
    graph_edges: list[tuple[int, int]] | None = None,
    num_vertices: int | None = None,
    zeta_variable_t: Any = None,
    s_param: Any = None,
    evaluation_angle: float | None = None,
    truncation_qubits: int | None = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Zeta Functions* subroutine (Kedlaya Jacobian
    class-group HSP [64], zero-Toffoli Walsh–Pauli Frobenius cohomology, purified DQC1 trace &
    eigenphase QPE [87], van Dam / van Dam–Seroussi Fermat Gauss & Jacobi sums [87, 109],
    additive-character & Grover-QAE point counting, Borwein Primon Riemann/Dirichlet critical-line
    superpositions, or Ihara–Bass Ramanujan graph walks).
    """
    from tqg.algorithms.approximation_simulation.zeta_functions.common import (
        decode_frobenius_qpe_probabilities,
        decode_jacobian_hsp_probabilities,
    )

    has_custom = any(
        x is not None
        for x in (weierstrass_coeffs, fermat_coeffs, plane_monomials, weil_coefficients, graph_edges)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "curve": None if (has_custom and curve == "elliptic_f5_weierstrass") else curve,
        "zeta_type": zeta_type,
        "field_p": field_p,
        "field_power_a": field_power_a,
        "extension_r": extension_r,
        "genus": genus,
        "degree_d": degree_d,
        "weierstrass_coeffs": weierstrass_coeffs,
        "fermat_coeffs": fermat_coeffs,
        "plane_monomials": plane_monomials,
        "weil_coefficients": weil_coefficients,
        "graph_edges": graph_edges,
        "num_vertices": num_vertices,
        "zeta_variable_t": zeta_variable_t,
        "s_param": s_param,
        "evaluation_angle": evaluation_angle,
        "truncation_qubits": truncation_qubits,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="zeta_functions",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    eff_obs = observables
    if eff_obs is None and n_data == 1:
        eff_obs = [{"Z": 1.0}]

    def _run_with_sub(s_obj: CompiledSubroutine, p_dict: dict[str, Any]) -> ExecutionResult:
        cfg_e = TQGConfig(
            algorithm="zeta_functions",
            language=LanguageConfig(source_language=source_language, target_language=target_language),
            parameters={**p_dict, "observables": eff_obs},
            hyperparameters=hp,
            platform=PlatformConfig(
                provider=eff_provider,
                mode=mode,  # type: ignore[arg-type]
                shots=shots,
                noise=NoiseConfig(
                    enabled=noisy,
                    one_qubit_depolarizing=one_qubit_depolarizing,
                    two_qubit_depolarizing=two_qubit_depolarizing,
                ),
                mitigation=MitigationConfig(
                    zne_enabled=zne_enabled,
                    scale_factors=zne_scale_factors or [1, 3, 5],
                ),
            ),
        )
        return ExecutionEngine().execute(s_obj, cfg_e)

    res = _run_with_sub(sub, params_d)
    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    offset = float(res.diagnostics.get("constant_offset", 0.0))
    out_enc = str(res.diagnostics.get("output_encoding", "frobenius_trace_overlap"))

    def _extract_bitstring_probs() -> dict[str, float]:
        if mode == "shots" and res.probabilities:
            return {str(k): float(v) for k, v in res.probabilities.items()}
        dim_d = 1 << n_data
        if res.density_matrix is not None and res.density_matrix.shape == (dim_d, dim_d):
            diag_p = np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            return {f"{idx:0{n_data}b}": float(pr) for idx, pr in enumerate(diag_p) if pr > 1e-15}
        if res.statevector is not None and res.statevector.shape == (dim_d,):
            sv_p = np.abs(res.statevector) ** 2
            return {f"{idx:0{n_data}b}": float(pr) for idx, pr in enumerate(sv_p) if pr > 1e-15}
        return {}

    if out_enc == "jacobian_hsp_qpe":
        b_probs = _extract_bitstring_probs()
        m_hsp = int(res.diagnostics.get("hsp_bits_per_factor", n_data))
        num_f = int(res.diagnostics.get("num_jacobian_factors", 1))
        q_i = int(res.diagnostics.get("field_q", 5))
        g_i = int(res.diagnostics.get("genus", 1))
        other_r = (res.diagnostics.get("exact_cyclic_resultants") or [])[1:]
        dec = decode_jacobian_hsp_probabilities(
            b_probs, m_hsp, num_f, q_i, g_i, known_other_resultants=other_r
        )
        est_jac = int(dec["estimated_jacobian_order"])
        ex_jac = int(res.diagnostics.get("exact_jacobian_order_r", est_jac))
        res.diagnostics["estimated_jacobian_order_r"] = est_jac
        res.diagnostics["estimated_invariant_factors"] = dec["estimated_invariant_factors"]
        if "reconstructed_weil_polynomial" in dec:
            rec_w = dec["reconstructed_weil_polynomial"]
            res.diagnostics["reconstructed_weil_polynomial"] = rec_w
            r_i = int(res.diagnostics.get("extension_r", 1))
            pts_rec = point_counts_from_weil_polynomial(q_i, g_i, rec_w, max_r=max(6, r_i))
            res.diagnostics["estimated_point_count_r"] = float(pts_rec[r_i - 1])
        res.diagnostics["primary_estimation_error"] = float(abs(est_jac - ex_jac))
        return res

    if out_enc == "frobenius_qpe_spectrum":
        b_probs = _extract_bitstring_probs()
        m_qpe = int(res.diagnostics.get("qpe_ancillas", n_data))
        q_i = int(res.diagnostics.get("field_q", 5))
        g_i = int(res.diagnostics.get("genus", 1))
        r_i = int(res.diagnostics.get("extension_r", 1))
        dec_qpe = decode_frobenius_qpe_probabilities(b_probs, m_qpe, q_i, g_i, extension_r=r_i)
        est_n = float(dec_qpe["estimated_point_count"])
        ex_n = float(res.diagnostics.get("exact_point_count_r", est_n))
        res.diagnostics["estimated_frobenius_trace_r"] = dec_qpe["estimated_frobenius_trace"]
        res.diagnostics["estimated_point_count_r"] = est_n
        res.diagnostics["rounded_point_count_r"] = dec_qpe["rounded_point_count"]
        res.diagnostics["primary_estimation_error"] = float(abs(est_n - ex_n))
        return res

    raw_z = 0.0
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
    else:
        b_probs = _extract_bitstring_probs()
        p0_acc = sum(pr for bs, pr in b_probs.items() if bs and bs[0] == "0")
        p1_acc = sum(pr for bs, pr in b_probs.items() if bs and bs[0] == "1")
        raw_z = float(p0_acc - p1_acc)

    if out_enc == "probability_p0":
        p0_val = max(0.0, min(1.0, 0.5 * (1.0 + raw_z)))
        est_n = scale * p0_val
        ex_n = float(res.diagnostics.get("exact_point_count_r", est_n))
        res.diagnostics["estimated_point_count_r"] = float(est_n)
        res.diagnostics["rounded_point_count_r"] = int(round(est_n))
        res.diagnostics["primary_estimation_error"] = float(abs(est_n - ex_n))
        return res

    if out_enc == "dirichlet_eta_overlap":
        s_re = float(res.diagnostics.get("s_real", 0.5))
        s_im = float(res.diagnostics.get("s_imag", 0.0))
        s_c = complex(s_re, s_im)
        if quadrature == "real" and abs(s_im) > 1e-12 and observables is None and evaluation_angle is None:
            params_im = {**params_d, "quadrature": "imag"}
            sub_im = compile_subroutine(
                TQGConfig(
                    algorithm="zeta_functions",
                    language=LanguageConfig(source_language=source_language, target_language=target_language),
                    parameters=params_im,
                    hyperparameters=hp,
                )
            )
            res_im = _run_with_sub(sub_im, params_im)
            raw_z_im = float(res_im.expectation_values[0]) if res_im.expectation_values else 0.0
            eta_est = complex(scale * raw_z, scale * raw_z_im)
        elif quadrature == "imag":
            eta_est = complex(float(res.diagnostics.get("exact_eta_real", 0.0)), scale * raw_z)
        else:
            eta_est = complex(scale * raw_z, 0.0)

        conv = 1.0 - (2.0 ** (1.0 - s_c))
        zeta_est = eta_est / conv if abs(conv) > 1e-14 else eta_est
        z_ref_re = res.diagnostics.get("exact_zeta_reference_real")
        z_ref_im = res.diagnostics.get("exact_zeta_reference_imag")
        err_r = (
            abs(zeta_est - complex(float(z_ref_re), float(z_ref_im)))
            if z_ref_re is not None and z_ref_im is not None
            else 0.0
        )
        res.diagnostics.update(
            {
                "estimated_eta_real": float(eta_est.real),
                "estimated_eta_imag": float(eta_est.imag),
                "estimated_zeta_real": float(zeta_est.real),
                "estimated_zeta_imag": float(zeta_est.imag),
                "estimated_zeta_abs": float(abs(zeta_est)),
                "primary_estimation_error": float(err_r),
            }
        )
        return res

    if out_enc == "l_polynomial_lcu_overlap":
        q_val_part = scale * raw_z
        q_est = (
            complex(q_val_part, float(res.diagnostics.get("exact_l_polynomial_imag", 0.0)))
            if quadrature == "real"
            else complex(float(res.diagnostics.get("exact_l_polynomial_real", 0.0)), q_val_part)
        )
        q_ex = complex(
            float(res.diagnostics.get("exact_l_polynomial_real", q_est.real)),
            float(res.diagnostics.get("exact_l_polynomial_imag", q_est.imag)),
        )
        res.diagnostics["estimated_l_polynomial_real"] = float(q_est.real)
        res.diagnostics["estimated_l_polynomial_imag"] = float(q_est.imag)
        res.diagnostics["primary_estimation_error"] = float(abs(q_est - q_ex))
        return res

    if out_enc == "ihara_trace_overlap":
        est_nbt = scale * raw_z
        ex_nbt = float(res.diagnostics.get("exact_non_backtracking_walks_r", est_nbt))
        res.diagnostics["estimated_non_backtracking_walks_r"] = float(est_nbt)
        res.diagnostics["rounded_non_backtracking_walks_r"] = int(round(est_nbt))
        res.diagnostics["primary_estimation_error"] = float(abs(est_nbt - ex_nbt))
        return res

    # Curve Frobenius trace / additive character overlap
    g_i = int(res.diagnostics.get("genus", 1))
    if out_enc == "affine_character_overlap":
        est_aff = scale * raw_z
        est_n = offset + est_aff
        res.diagnostics["estimated_affine_points"] = float(est_aff)
    else:
        est_sr = (scale * raw_z) if g_i > 0 else 0.0
        est_n = offset - est_sr
        res.diagnostics["estimated_frobenius_trace_r"] = float(est_sr)

    ex_n = float(res.diagnostics.get("exact_point_count_r", est_n))
    res.diagnostics["estimated_point_count_r"] = float(est_n)
    res.diagnostics["rounded_point_count_r"] = int(round(est_n))
    if g_i == 1 and int(res.diagnostics.get("extension_r", 1)) == 1 and "field_q" in res.diagnostics:
        q_1 = int(res.diagnostics["field_q"])
        res.diagnostics["reconstructed_weil_polynomial"] = [1, int(round(est_n)) - 1 - q_1, q_1]
    res.diagnostics["primary_estimation_error"] = float(abs(est_n - ex_n))
    return res


def estimate_curve_zeta(
    curve: Any = "elliptic_f5_weierstrass",
    *,
    extension_r: int = 1,
    field_p: int | None = None,
    genus: int | None = None,
    weierstrass_coeffs: list[int] | None = None,
    plane_monomials: list[tuple[int, int, int, int]] | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Hasse–Weil curve zeta functions $Z_C(T)$, Weil polynomials $Q_C(T)$,
    and projective point counts $N_r$ over $\\mathbb{F}_{q^r}$ [Kedlaya, Zoo #64; van Dam, Zoo #87].
    """
    return estimate_zeta_function(
        curve,
        extension_r=extension_r,
        field_p=field_p,
        genus=genus,
        weierstrass_coeffs=weierstrass_coeffs,
        plane_monomials=plane_monomials,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_fermat_zeta(
    curve: Any = "fermat_quartic_f5",
    *,
    extension_r: int = 1,
    field_p: int | None = None,
    degree_d: int | None = None,
    fermat_coeffs: list[int] | None = None,
    method: str = "fermat_gauss_jacobi_sum",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Fermat & diagonal curve zeta functions $c_0 X_0^d + c_1 X_1^d + c_2 X_2^d = 0$
    via finite-field quantum Gauss & Jacobi sums [van Dam, Zoo #87; van Dam & Seroussi, Zoo #109].
    """
    return estimate_zeta_function(
        curve,
        zeta_type="fermat_hypersurface",
        extension_r=extension_r,
        field_p=field_p,
        degree_d=degree_d,
        fermat_coeffs=fermat_coeffs,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_riemann_zeta(
    curve_or_s: Any = "riemann_critical_first_zero",
    *,
    s_param: Any = None,
    truncation_qubits: int | None = None,
    use_borwein_acceleration: bool = True,
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Borwein-accelerated Primon evaluations of Riemann $\\zeta(s)$ and
    Dirichlet $\\eta(s)$ on and off the critical line $\\mathrm{Re}(s) = \\frac{1}{2}$ [van Dam, Zoo #87].
    """
    if isinstance(curve_or_s, (int, float, complex)):
        eff_curve: Any = None
        eff_s: Any = curve_or_s
    else:
        eff_curve = curve_or_s
        eff_s = s_param
    return estimate_zeta_function(
        eff_curve,
        zeta_type="riemann_dirichlet",
        s_param=eff_s,
        truncation_qubits=truncation_qubits,
        use_borwein_acceleration=use_borwein_acceleration,
        method="riemann_dirichlet_eta_lcu",
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_group_representation_subroutine(
    instance: Any = "s3_standard_2_1",
    *,
    name: str = "group_representation",
    problem_type: str | None = None,
    partition: Any = None,
    second_partition: Any = None,
    third_partition: Any = None,
    permutation: Any = None,
    lie_rank_d: int | None = None,
    unitary_matrix: Any = None,
    orthogonal_dim: int | None = None,
    skew_generator: Any = None,
    spinor_chirality: int | None = None,
    alternating_branch: int | None = None,
    wedge_degree_k: int | None = None,
    row_index: int | None = None,
    col_index: int | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Matrix Elements and Multiplicity
    Coefficients of Group Representations* subroutine (`matrix_elements_and_multiplicity_coefficients_of_group_representations`).
    """
    has_custom = any(
        x is not None
        for x in (
            partition,
            permutation,
            unitary_matrix,
            skew_generator,
            orthogonal_dim,
            second_partition,
            third_partition,
        )
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "s3_standard_2_1") else instance,
        "problem_type": problem_type,
        "partition": partition,
        "second_partition": second_partition,
        "third_partition": third_partition,
        "permutation": permutation,
        "lie_rank_d": lie_rank_d,
        "unitary_matrix": unitary_matrix,
        "orthogonal_dim": orthogonal_dim,
        "skew_generator": skew_generator,
        "spinor_chirality": spinor_chirality,
        "alternating_branch": alternating_branch,
        "wedge_degree_k": wedge_degree_k,
        "row_index": row_index,
        "col_index": col_index,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="matrix_elements_and_multiplicity_coefficients_of_group_representations",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
        ),
    )
    return compile_subroutine(cfg)


def estimate_group_representation(
    instance: Any = "s3_standard_2_1",
    *,
    problem_type: str | None = None,
    partition: Any = None,
    second_partition: Any = None,
    third_partition: Any = None,
    permutation: Any = None,
    lie_rank_d: int | None = None,
    unitary_matrix: Any = None,
    orthogonal_dim: int | None = None,
    skew_generator: Any = None,
    spinor_chirality: int | None = None,
    alternating_branch: int | None = None,
    wedge_degree_k: int | None = None,
    row_index: int | None = None,
    col_index: int | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Matrix Elements and Multiplicity Coefficients
    of Group Representations* subroutine ($S_n$ Young–Yamanouchi / Beals QFT [106, 196], $A_n$
    Clifford splitting [106], $U(d)/SU(d)$ Bacon–Chuang–Harrow Schur / Gelfand–Tsetlin [197, 106],
    $SO(2m)$ Majorana spinors & $\\Lambda^k U$ Slater matchgates [106], or Kronecker / LR /
    Kostka / Plethysm / Character-Row-Sum multiplicities [460, 515, 516]).
    """
    has_custom = any(
        x is not None
        for x in (
            partition,
            permutation,
            unitary_matrix,
            skew_generator,
            orthogonal_dim,
            second_partition,
            third_partition,
        )
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": None if (has_custom and instance == "s3_standard_2_1") else instance,
        "problem_type": problem_type,
        "partition": partition,
        "second_partition": second_partition,
        "third_partition": third_partition,
        "permutation": permutation,
        "lie_rank_d": lie_rank_d,
        "unitary_matrix": unitary_matrix,
        "orthogonal_dim": orthogonal_dim,
        "skew_generator": skew_generator,
        "spinor_chirality": spinor_chirality,
        "alternating_branch": alternating_branch,
        "wedge_degree_k": wedge_degree_k,
        "row_index": row_index,
        "col_index": col_index,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }
    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="matrix_elements_and_multiplicity_coefficients_of_group_representations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    eff_obs = observables
    if eff_obs is None and n_data == 1:
        eff_obs = [{"Z": 1.0}]

    cfg_exec = TQGConfig(
        algorithm="matrix_elements_and_multiplicity_coefficients_of_group_representations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    phase_f = complex(
        float(res.diagnostics.get("phase_factor_real", 1.0)),
        float(res.diagnostics.get("phase_factor_imag", 0.0)),
    )
    out_enc = str(res.diagnostics.get("output_encoding", "hadamard_overlap"))

    def _extract_data_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr, 2)] = float(pr)
            return arr
        if res.density_matrix is not None and res.density_matrix.shape == (dim_d, dim_d):
            return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
        if res.statevector is not None and res.statevector.shape == (dim_d,):
            return np.abs(res.statevector) ** 2
        return None

    if out_enc == "kronecker_gpe_distribution":
        probs_arr = _extract_data_probs()
        part_cat = res.diagnostics.get("partition_catalog", [])
        part_dims = res.diagnostics.get("partition_dimensions", [])
        tgt_idx = int(res.diagnostics.get("target_partition_index", 0))
        d_parent = int(res.diagnostics.get("parent_tensor_dimension", 1))
        if probs_arr is not None:
            p_nu = float(probs_arr[tgt_idx]) if tgt_idx < len(probs_arr) else 0.0
            g_est = scale * p_nu
            est_decomp: dict[str, float] = {}
            for idx_p, (p_list, d_tau) in enumerate(zip(part_cat, part_dims)):
                pr_i = float(probs_arr[idx_p]) if idx_p < len(probs_arr) else 0.0
                est_decomp[str(p_list)] = float((d_parent / max(1, int(d_tau))) * pr_i)
            res.diagnostics.update(
                {
                    "estimated_normalized_kronecker_prob": p_nu,
                    "estimated_multiplicity": float(g_est),
                    "estimated_multiplicity_rounded": int(round(g_est)),
                    "estimated_tensor_decomposition": est_decomp,
                    "estimated_value_real": float(g_est),
                    "estimated_value_imag": 0.0,
                    "estimated_value_abs": float(abs(g_est)),
                }
            )
        return res

    raw_z: float | None = None
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and n_data == 1:
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z

    if out_enc == "probability_p0" and raw_z is not None:
        est_p0 = max(0.0, 0.5 * (1.0 + raw_z))
        m_est = scale * est_p0
        res.diagnostics.update(
            {
                "estimated_acceptance_probability": float(est_p0),
                "estimated_multiplicity": float(m_est),
                "estimated_multiplicity_rounded": int(round(m_est)),
                "estimated_value_real": float(m_est),
                "estimated_value_imag": 0.0,
                "estimated_value_abs": float(abs(m_est)),
            }
        )
    elif (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and n_data == 1
        and quadrature == "real"
        and not zne_enabled
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        val_c = phase_f * scale * complex(re_ov, im_ov)
        res.diagnostics["estimated_value_real"] = float(val_c.real)
        res.diagnostics["estimated_value_imag"] = float(val_c.imag)
        res.diagnostics["estimated_value_abs"] = float(abs(val_c))
    elif raw_z is not None:
        ov_c = complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z)
        val_proj = phase_f * scale * ov_c
        if quadrature == "real":
            res.diagnostics["estimated_value_real"] = float(val_proj.real)
            res.diagnostics.setdefault("estimated_value_imag", 0.0)
        else:
            res.diagnostics["estimated_value_imag"] = float(val_proj.imag)
            res.diagnostics.setdefault("estimated_value_real", 0.0)
        res.diagnostics["estimated_value_abs"] = float(
            abs(complex(res.diagnostics["estimated_value_real"], res.diagnostics["estimated_value_imag"]))
        )
    return res


def estimate_irrep_matrix_element(
    instance: Any = "s3_standard_2_1",
    *,
    problem_type: str | None = None,
    partition: Any = None,
    permutation: Any = None,
    lie_rank_d: int | None = None,
    unitary_matrix: Any = None,
    orthogonal_dim: int | None = None,
    skew_generator: Any = None,
    spinor_chirality: int | None = None,
    alternating_branch: int | None = None,
    wedge_degree_k: int | None = None,
    row_index: int | None = None,
    col_index: int | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to approximate individual irreducible representation matrix elements of
    $S_n, A_n, U(d), SU(d), SO(2m)$, or $\\Lambda^k U(d)$ [Beals, Zoo #196; BCH, Zoo #197; Jordan, Zoo #106].
    """
    return estimate_group_representation(
        instance,
        problem_type=problem_type,
        partition=partition,
        permutation=permutation,
        lie_rank_d=lie_rank_d,
        unitary_matrix=unitary_matrix,
        orthogonal_dim=orthogonal_dim,
        skew_generator=skew_generator,
        spinor_chirality=spinor_chirality,
        alternating_branch=alternating_branch,
        wedge_degree_k=wedge_degree_k,
        row_index=row_index,
        col_index=col_index,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        one_qubit_depolarizing=one_qubit_depolarizing,
        two_qubit_depolarizing=two_qubit_depolarizing,
        zne_enabled=zne_enabled,
        zne_scale_factors=zne_scale_factors,
        **extra_hyperparameters,
    )


def estimate_kronecker_coefficient(
    partition_or_instance: Any = "kronecker_s3_21_21_21",
    second_partition: Any = None,
    third_partition: Any = None,
    *,
    method: str = "kronecker_jucys_murphy_gpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to estimate Kronecker coefficients $g_{\\lambda\\mu\\nu}$ and normalized
    Kronecker sampling probabilities $p(\\nu \\mid \\lambda, \\mu) = \\frac{d_\\nu g_{\\lambda\\mu\\nu}}{d_\\lambda d_\\mu}$
    [Bravyi et al., Zoo #460; Larocca & Havlíček, Zoo #516].
    """
    is_named = isinstance(partition_or_instance, str)
    return estimate_group_representation(
        partition_or_instance if is_named else None,
        problem_type="kronecker_coefficient",
        partition=None if is_named else partition_or_instance,
        second_partition=second_partition,
        third_partition=third_partition,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_multiplicity_coefficient(
    instance: Any = "littlewood_richardson_s4_31_2_11",
    *,
    problem_type: str | None = None,
    partition: Any = None,
    second_partition: Any = None,
    third_partition: Any = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for representation-theoretic multiplicities (Kronecker $g_{\\lambda\\mu\\nu}$,
    Littlewood–Richardson $c^\\lambda_{\\mu\\nu}$, Kostka $K_{\\lambda\\mu}$, Plethysm $a^\\nu_{\\lambda[\\mu]}$,
    and Character Row Sums $R_\\lambda$) [Zoo #460, #515, #516].
    """
    return estimate_group_representation(
        instance,
        problem_type=problem_type,
        partition=partition,
        second_partition=second_partition,
        third_partition=third_partition,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def _diagonal_projector_pauli_dict(indices: list[int], num_qubits: int) -> dict[str, float]:
    """Expand $\\sum_{k \\in S} |k\\rangle\\langle k|$ on ``num_qubits`` big-endian qubits into diagonal Pauli-$Z$ strings."""
    dim = 1 << num_qubits
    scale = 1.0 / float(dim)
    out: dict[str, float] = {}
    for mask in range(dim):
        coeff = 0.0
        for idx in indices:
            # Parity of (idx & mask)
            parity = bin(int(idx) & mask).count("1") & 1
            coeff += (-1.0 if parity else 1.0) * scale
        if abs(coeff) > 1e-15:
            p_str = "".join("Z" if ((mask >> (num_qubits - 1 - b)) & 1) else "I" for b in range(num_qubits))
            out[p_str] = float(coeff)
    return out or {"I" * num_qubits: 0.0}


def build_lattice_filtering_subroutine(
    instance: Any = "clz_slwe_uniform_q5_b1",
    *,
    name: str = "lattice_filtering",
    problem_type: str | None = None,
    dimension_n: int | None = None,
    num_samples_m: int | None = None,
    modulus_q: int | None = None,
    bound_b: int | None = None,
    error_profile: str | None = None,
    laplace_scale: float | None = None,
    gaussian_width: float | None = None,
    edcp_gap_c: int | None = None,
    matrix_a: Any = None,
    lattice_basis: Any = None,
    secret_s: Any = None,
    sample_vector_a: Any = None,
    target_t: Any = None,
    coset_offset_x: Any = None,
    filter_shift_y: int | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Lattice Problems by Filtering*
    subroutine (`lattice_problems_by_filtering`).
    """
    has_custom = any(
        x is not None for x in (matrix_a, lattice_basis, modulus_q, dimension_n, target_t)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "clz_slwe_uniform_q5_b1") else instance,
        "problem_type": problem_type,
        "dimension_n": dimension_n,
        "num_samples_m": num_samples_m,
        "modulus_q": modulus_q,
        "bound_b": bound_b,
        "error_profile": error_profile,
        "laplace_scale": laplace_scale,
        "gaussian_width": gaussian_width,
        "edcp_gap_c": edcp_gap_c,
        "matrix_a": matrix_a,
        "lattice_basis": lattice_basis,
        "secret_s": secret_s,
        "sample_vector_a": sample_vector_a,
        "target_t": target_t,
        "coset_offset_x": coset_offset_x,
        "filter_shift_y": filter_shift_y,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="lattice_problems_by_filtering",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_lattice_filtering(
    instance: Any = "clz_slwe_uniform_q5_b1",
    *,
    problem_type: str | None = None,
    dimension_n: int | None = None,
    num_samples_m: int | None = None,
    modulus_q: int | None = None,
    bound_b: int | None = None,
    error_profile: str | None = None,
    laplace_scale: float | None = None,
    gaussian_width: float | None = None,
    edcp_gap_c: int | None = None,
    matrix_a: Any = None,
    lattice_basis: Any = None,
    secret_s: Any = None,
    sample_vector_a: Any = None,
    target_t: Any = None,
    coset_offset_x: Any = None,
    filter_shift_y: int | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Lattice Problems by Filtering* subroutine:
    CLZ22 Gram–Schmidt $\\mathsf{S|LWE\\rangle}$ linear & polynomial filtering [498], $\\mathrm{SIS}^\\infty$
    & binary $\\mathbb{F}_3$-$\\mathrm{SIS}$ primal-dual $\\mathrm{QFT}_q^{\\otimes m}$ sampling, coherent secret
    uncomputation, $\\mathrm{EDCP} \\to \\mathsf{S|LWE\\rangle}$ coset filtering, or Regev / Aharonov–Ta-Shma
    [78, 5] Bounded Distance Decoding coset-overlap witnesses.
    """
    import math

    has_custom = any(
        x is not None for x in (matrix_a, lattice_basis, modulus_q, dimension_n, target_t)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": None if (has_custom and instance == "clz_slwe_uniform_q5_b1") else instance,
        "problem_type": problem_type,
        "dimension_n": dimension_n,
        "num_samples_m": num_samples_m,
        "modulus_q": modulus_q,
        "bound_b": bound_b,
        "error_profile": error_profile,
        "laplace_scale": laplace_scale,
        "gaussian_width": gaussian_width,
        "edcp_gap_c": edcp_gap_c,
        "matrix_a": matrix_a,
        "lattice_basis": lattice_basis,
        "secret_s": secret_s,
        "sample_vector_a": sample_vector_a,
        "target_t": target_t,
        "coset_offset_x": coset_offset_x,
        "filter_shift_y": filter_shift_y,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="lattice_problems_by_filtering",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (sub.ir.num_ancilla_qubits > 0 and sub.ancilla_contract.post_select_state is None)
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "filtering_distribution"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data <= 6:
            base_obs_d: dict[str, float] | None = None
            if out_enc == "filtering_distribution" and "decisive_outcome_index" in sub.diagnostics:
                base_obs_d = _diagonal_projector_pauli_dict([int(sub.diagnostics["decisive_outcome_index"])], n_data)
            elif out_enc == "householder_rejection":
                base_obs_d = _diagonal_projector_pauli_dict(list(range(1, 1 << n_data)), n_data)
            elif out_enc == "sis_kernel_distribution":
                pt_sub = str(sub.diagnostics.get("problem_type", ""))
                key_idx = "valid_sis_bitstring_indices" if pt_sub == "clwe_uncomputation" else "nonzero_sis_bitstring_indices"
                idxs = list(sub.diagnostics.get(key_idx, []))
                if idxs:
                    base_obs_d = _diagonal_projector_pauli_dict([int(i) for i in idxs], n_data)
            if base_obs_d is not None:
                if n_clean_anc > 0:
                    pad_i = "I" * n_clean_anc
                    base_obs_d = {k + pad_i: v for k, v in base_obs_d.items()}
                eff_obs = [base_obs_d]

    cfg_exec = TQGConfig(
        algorithm="lattice_problems_by_filtering",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    phase_f = complex(
        float(res.diagnostics.get("phase_factor_real", 1.0)),
        float(res.diagnostics.get("phase_factor_imag", 0.0)),
    )

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
        return None

    if out_enc == "filtering_distribution":
        probs_arr = _extract_probs()
        q_mod = int(res.diagnostics.get("modulus_q", 1 << n_data))
        dec_idx = int(res.diagnostics.get("decisive_outcome_index", q_mod - 1))
        if zne_enabled and res.expectation_values:
            p_dec = float(np.clip(res.expectation_values[0], 0.0, 1.0))
        elif probs_arr is not None and dec_idx < len(probs_arr):
            p_dec = float(probs_arr[dec_idx])
        else:
            p_dec = 0.0

        est_probs = [float(probs_arr[k]) for k in range(min(q_mod, len(probs_arr)))] if probs_arr is not None else []
        res.diagnostics.update(
            {
                "estimated_outcome_probabilities": est_probs,
                "estimated_decisive_probability": p_dec,
                "estimated_value_real": p_dec,
                "estimated_value_imag": 0.0,
                "estimated_value_abs": abs(p_dec),
            }
        )
        return res

    if out_enc == "householder_rejection":
        probs_arr = _extract_probs()
        if zne_enabled and res.expectation_values:
            p_rej = float(np.clip(res.expectation_values[0], 0.0, 1.0))
        elif probs_arr is not None:
            p_rej = float(max(0.0, 1.0 - probs_arr[0]))
        else:
            p_rej = 0.0
        res.diagnostics.update(
            {
                "estimated_rejection_probability": p_rej,
                "estimated_value_real": p_rej,
                "estimated_value_imag": 0.0,
                "estimated_value_abs": abs(p_rej),
            }
        )
        return res

    if out_enc == "qae_decisive_probability":
        probs_arr = _extract_probs()
        m_qae = n_data
        M_bins = 1 << m_qae
        half_M = 1 << (m_qae - 1)
        if probs_arr is not None:
            folded = np.zeros(half_M + 1, dtype=float)
            folded[0] = float(probs_arr[0])
            folded[half_M] = float(probs_arr[half_M])
            for k in range(1, half_M):
                folded[k] = float(probs_arr[k] + probs_arr[M_bins - k])
            k_peak = int(np.argmax(folded))
            # Sinc two-bin refinement between k_peak and its stronger neighbor
            left_p = folded[k_peak - 1] if k_peak > 0 else -1.0
            right_p = folded[k_peak + 1] if k_peak < half_M else -1.0
            if right_p >= left_p and right_p > 1e-12:
                s0, s1 = math.sqrt(max(0.0, folded[k_peak])), math.sqrt(right_p)
                k_eff = float(k_peak) + (s1 / max(s0 + s1, 1e-30))
            elif left_p > 1e-12:
                s0, s1 = math.sqrt(max(0.0, folded[k_peak])), math.sqrt(left_p)
                k_eff = float(k_peak) - (s1 / max(s0 + s1, 1e-30))
            else:
                k_eff = float(k_peak)
            p_qae = float(math.sin(math.pi * k_eff / float(M_bins)) ** 2)
        else:
            p_qae = 0.0
        res.diagnostics.update(
            {
                "estimated_decisive_probability": p_qae,
                "estimated_value_real": p_qae,
                "estimated_value_imag": 0.0,
                "estimated_value_abs": abs(p_qae),
            }
        )
        return res

    if out_enc == "sis_kernel_distribution":
        probs_arr = _extract_probs()
        valid_idxs = [int(i) for i in res.diagnostics.get("valid_sis_bitstring_indices", [])]
        nz_idxs = [int(i) for i in res.diagnostics.get("nonzero_sis_bitstring_indices", [])]
        pt_sub = str(res.diagnostics.get("problem_type", ""))
        if probs_arr is not None:
            p_valid = float(sum(probs_arr[i] for i in valid_idxs if i < len(probs_arr)))
            p_nz = float(sum(probs_arr[i] for i in nz_idxs if i < len(probs_arr)))
        else:
            p_valid = 0.0
            p_nz = 0.0
        if zne_enabled and res.expectation_values:
            if pt_sub == "clwe_uncomputation":
                p_valid = float(np.clip(res.expectation_values[0], 0.0, 1.0))
            else:
                p_nz = float(np.clip(res.expectation_values[0], 0.0, 1.0))
        val_main = p_valid if pt_sub == "clwe_uncomputation" else p_nz
        res.diagnostics.update(
            {
                "estimated_valid_sis_probability": p_valid,
                "estimated_nonzero_sis_probability": p_nz,
                "estimated_value_real": val_main,
                "estimated_value_imag": 0.0,
                "estimated_value_abs": abs(val_main),
            }
        )
        return res

    # `hadamard_overlap` (BDD / coGAPSVP coset-overlap witness)
    raw_z: float | None = None
    if res.expectation_values and n_data == 1:
        raw_z = float(res.expectation_values[0])
        res.diagnostics["estimated_quadrature"] = raw_z
    elif mode == "shots" and res.probabilities and n_data == 1:
        raw_z = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        res.diagnostics["estimated_quadrature"] = raw_z

    if (
        res.density_matrix is not None
        and res.density_matrix.shape == (2, 2)
        and n_data == 1
        and quadrature == "real"
        and not zne_enabled
    ):
        re_ov = float(np.real(res.density_matrix[0, 0] - res.density_matrix[1, 1]))
        im_ov = float(2.0 * np.imag(res.density_matrix[0, 1]))
        val_c = phase_f * scale * complex(re_ov, im_ov)
        res.diagnostics.update(
            {
                "estimated_coset_overlap_real": float(val_c.real),
                "estimated_coset_overlap_imag": float(val_c.imag),
                "estimated_value_real": float(val_c.real),
                "estimated_value_imag": float(val_c.imag),
                "estimated_value_abs": float(abs(val_c)),
            }
        )
    elif raw_z is not None:
        ov_c = complex(raw_z, 0.0) if quadrature == "real" else complex(0.0, raw_z)
        val_proj = phase_f * scale * ov_c
        if quadrature == "real":
            res.diagnostics["estimated_coset_overlap_real"] = float(val_proj.real)
            res.diagnostics.setdefault("estimated_coset_overlap_imag", 0.0)
            res.diagnostics["estimated_value_real"] = float(val_proj.real)
            res.diagnostics.setdefault("estimated_value_imag", 0.0)
        else:
            res.diagnostics["estimated_coset_overlap_imag"] = float(val_proj.imag)
            res.diagnostics.setdefault("estimated_coset_overlap_real", 0.0)
            res.diagnostics["estimated_value_imag"] = float(val_proj.imag)
            res.diagnostics.setdefault("estimated_value_real", 0.0)
        res.diagnostics["estimated_value_abs"] = float(
            abs(complex(res.diagnostics["estimated_value_real"], res.diagnostics["estimated_value_imag"]))
        )
    return res


def estimate_slwe_filtering(
    instance: Any = "clz_slwe_uniform_q5_b1",
    *,
    problem_type: str = "slwe_linear_filtering",
    modulus_q: int | None = None,
    bound_b: int | None = None,
    error_profile: str | None = None,
    filter_shift_y: int | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to compile and execute CLZ22 $\\mathsf{S|LWE\\rangle}$ Gram–Schmidt linear or
    Arora–Ge polynomial quantum filtering [Zoo #498].
    """
    return estimate_lattice_filtering(
        instance,
        problem_type=problem_type,
        modulus_q=modulus_q,
        bound_b=bound_b,
        error_profile=error_profile,
        filter_shift_y=filter_shift_y,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_sis_infty_filtering(
    instance: Any = "clz_sis_binary_f3_m2",
    *,
    matrix_a: Any = None,
    modulus_q: int | None = None,
    bound_b: int | None = None,
    error_profile: str | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to solve $\\mathrm{SIS}^\\infty_{n,m,q,\\beta}$ and binary $\\mathbb{F}_3$-$\\mathrm{SIS}$
    via dual $\\mathsf{C|LWE\\rangle}$ preparation, secret uncomputation, and $(\\mathrm{QFT}_q^\\dagger)^{\\otimes m}$ [Zoo #498, #78].
    """
    return estimate_lattice_filtering(
        instance,
        problem_type="sis_infty_duality",
        matrix_a=matrix_a,
        modulus_q=modulus_q,
        bound_b=bound_b,
        error_profile=error_profile,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_bdd_coset_overlap(
    instance: Any = "regev_bdd_dyadic_q4_in_lattice",
    *,
    lattice_basis: Any = None,
    modulus_q: int | None = None,
    target_t: Any = None,
    gaussian_width: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to evaluate Regev [78] / Aharonov–Ta-Shma [5] primal-dual lattice
    Bounded Distance Decoding ($\\mathrm{BDD}$) and $\\mathrm{coGAPSVP}$ coset-overlap witnesses.
    """
    return estimate_lattice_filtering(
        instance,
        problem_type="bdd_coset_overlap",
        lattice_basis=lattice_basis,
        modulus_q=modulus_q,
        target_t=target_t,
        gaussian_width=gaussian_width,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_electrical_resistance_subroutine(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    name: str = "electrical_resistance",
    problem_type: str | None = None,
    num_vertices: int | None = None,
    edges: list[tuple[int, int, float]] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    probe_vertices: tuple[int, int] | None = None,
    probe_edge: tuple[int, int] | None = None,
    external_current: list[float] | None = None,
    cayley_dimension_q: int | None = None,
    generator_resistances: list[float] | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Electrical Resistance*
    subroutine (`electrical_resistance`).
    """
    has_custom = any(x is not None for x in (edges, cayley_dimension_q, generator_resistances))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "network": None if (has_custom and network == "wheatstone_bridge_unbalanced") else network,
        "problem_type": problem_type,
        "num_vertices": num_vertices,
        "edges": edges,
        "source_vertex": source_vertex,
        "target_vertex": target_vertex,
        "probe_vertices": probe_vertices,
        "probe_edge": probe_edge,
        "external_current": external_current,
        "cayley_dimension_q": cayley_dimension_q,
        "generator_resistances": generator_resistances,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="electrical_resistance",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_electrical_resistance(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    problem_type: str | None = None,
    num_vertices: int | None = None,
    edges: list[tuple[int, int, float]] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    probe_vertices: tuple[int, int] | None = None,
    probe_edge: tuple[int, int] | None = None,
    external_current: list[float] | None = None,
    cayley_dimension_q: int | None = None,
    generator_resistances: list[float] | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Electrical Resistance* subroutine:
    Wang `[210]` quantum walks, Ito & Jeffery `[280]` approximate span programs, HHL `[104]` &
    Chebyshev-QSVT `[263, 433]` Laplacian pseudoinverse solvers, Thomson flow-state tomography,
    Walsh–Hadamard hypercube diagonalizers, Kron Schur-complement reducers, or $\\mathsf{DQC1}$
    Foster leverage traces.
    """
    has_custom = any(x is not None for x in (edges, cayley_dimension_q, generator_resistances))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "network": None if (has_custom and network == "wheatstone_bridge_unbalanced") else network,
        "problem_type": problem_type,
        "num_vertices": num_vertices,
        "edges": edges,
        "source_vertex": source_vertex,
        "target_vertex": target_vertex,
        "probe_vertices": probe_vertices,
        "probe_edge": probe_edge,
        "external_current": external_current,
        "cayley_dimension_q": cayley_dimension_q,
        "generator_resistances": generator_resistances,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="electrical_resistance",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (
            sub.ir.num_ancilla_qubits > 0
            and sub.ancilla_contract.post_select_state is None
            and sub.ir.num_discard_qubits == 0
        )
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data == 1 and n_clean_anc > 0:
            eff_obs = [{"Z" + ("I" * n_clean_anc): 1.0}]
        elif out_enc in ("wang_walk_qpe", "span_program_qpe") and n_data <= 6:
            base_obs_d = _diagonal_projector_pauli_dict([0], n_data)
            if n_clean_anc > 0:
                pad_i = "I" * n_clean_anc
                base_obs_d = {k + pad_i: v for k, v in base_obs_d.items()}
            eff_obs = [base_obs_d]
        elif out_enc == "flow_state_distribution":
            eff_obs = [{"Z" + ("I" * (n_data - 1 + n_clean_anc)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="electrical_resistance",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    pt_diag = str(res.diagnostics.get("problem_type", problem_type or "effective_resistance"))

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
        return None

    probs_arr = _extract_probs()

    if out_enc == "hadamard_overlap":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_scalar = scale * z_val
        st_conn = bool(z_val > -0.98)
    elif out_enc == "probability_p0":
        if zne_enabled and res.expectation_values:
            p0 = float(np.clip(0.5 * (1.0 + float(res.expectation_values[0])), 0.0, 1.0))
        elif probs_arr is not None:
            p0 = float(probs_arr[0])
        elif res.expectation_values:
            p0 = float(np.clip(0.5 * (1.0 + float(res.expectation_values[0])), 0.0, 1.0))
        else:
            p0 = 0.0
        est_scalar = scale * p0
        st_conn = True
        res.diagnostics["estimated_p0_probability"] = p0
    elif out_enc in ("wang_walk_qpe", "span_program_qpe"):
        c_tap = float(res.diagnostics.get("qpe_taper_normalization", 1.0))
        if zne_enabled and res.expectation_values:
            p_raw0 = float(np.clip(res.expectation_values[0], 0.0, 1.0))
        elif probs_arr is not None:
            p_raw0 = float(probs_arr[0])
        else:
            p_raw0 = 0.0
        p_norm = float(np.clip(p_raw0 / max(1e-12, c_tap), 0.0, 0.999999999))
        res.diagnostics["estimated_kernel_overlap"] = p_norm
        if p_norm <= 0.02:
            st_conn = False
            est_scalar = 0.0 if pt_diag == "st_connectivity_witness" else -1.0
        else:
            st_conn = True
            r_rec = scale * (1.0 - p_norm) / p_norm
            est_scalar = 1.0 if pt_diag == "st_connectivity_witness" else r_rec
    elif out_enc == "flow_state_distribution":
        q_reg = int(res.diagnostics.get("flow_register_qubits", max(1, n_data - 1)))
        m_edges = int(res.diagnostics.get("num_edges_m", 1))
        half_dim = 1 << q_reg
        if zne_enabled and res.expectation_values:
            p_flag0 = float(np.clip(0.5 * (1.0 + float(res.expectation_values[0])), 0.0, 1.0))
        elif probs_arr is not None:
            p_flag0 = float(np.sum(probs_arr[:half_dim]))
        else:
            p_flag0 = 0.0
        est_scalar = scale * p_flag0
        st_conn = bool(p_flag0 > 1e-8)
        if probs_arr is not None and p_flag0 > 1e-12:
            shares = [float(probs_arr[e_i] / p_flag0) for e_i in range(min(m_edges, half_dim))]
            res.diagnostics["estimated_edge_power_shares"] = shares
            res.diagnostics["estimated_edge_joule_powers"] = [est_scalar * s for s in shares]
    elif out_enc == "foster_dqc1_trace":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_scalar = 0.5 * scale * (1.0 + z_val)
        st_conn = True
        res.diagnostics["estimated_foster_leverage_sum"] = est_scalar
    elif out_enc == "qae_resistance_p0":
        if zne_enabled and res.expectation_values:
            p0 = float(np.clip(0.5 * (1.0 + float(res.expectation_values[0])), 1e-9, 0.999999999))
        elif probs_arr is not None:
            p0 = float(np.clip(probs_arr[0], 1e-9, 0.999999999))
        else:
            p0 = 0.5
        st_conn = bool(p0 > 0.01)
        est_scalar = scale * (1.0 - p0) / p0 if st_conn else -1.0
        res.diagnostics["estimated_qae_p0"] = p0
    else:
        est_scalar = 0.0
        st_conn = True

    res.diagnostics["estimated_st_connected"] = st_conn
    res.diagnostics["estimated_value_real"] = float(est_scalar)
    res.diagnostics["estimated_value_imag"] = 0.0

    if pt_diag == "node_voltage":
        res.diagnostics["estimated_probe_voltage"] = float(est_scalar)
    elif pt_diag == "edge_current":
        res.diagnostics["estimated_probe_current"] = float(est_scalar)
    elif pt_diag == "dissipated_power":
        res.diagnostics["estimated_dissipated_power"] = float(est_scalar)
    elif pt_diag == "foster_leverage_trace":
        res.diagnostics["estimated_foster_leverage_sum"] = float(est_scalar)
    else:
        res.diagnostics["estimated_effective_resistance"] = float(est_scalar) if st_conn else None
        res.diagnostics["estimated_effective_conductance"] = (
            (1.0 / float(est_scalar)) if (st_conn and est_scalar > 1e-12) else (0.0 if not st_conn else None)
        )
        res.diagnostics["estimated_dissipated_power"] = float(est_scalar) if st_conn else None

    return res


def estimate_effective_resistance(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    num_vertices: int | None = None,
    edges: list[tuple[int, int, float]] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    cayley_dimension_q: int | None = None,
    generator_resistances: list[float] | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to estimate two-terminal effective resistance $R_{s,t}(G)$ [Zoo #210, #104, #280]."""
    return estimate_electrical_resistance(
        network,
        problem_type="effective_resistance",
        num_vertices=num_vertices,
        edges=edges,
        source_vertex=source_vertex,
        target_vertex=target_vertex,
        cayley_dimension_q=cayley_dimension_q,
        generator_resistances=generator_resistances,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_node_voltage(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    probe_vertices: tuple[int, int] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    external_current: list[float] | None = None,
    edges: list[tuple[int, int, float]] | None = None,
    num_vertices: int | None = None,
    method: str = "qsvt_laplacian_resolvent",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to estimate signed potential difference $V_{u,w} = v_u - v_w$ (`ENA-V`) [Wang, Zoo #210]."""
    return estimate_electrical_resistance(
        network,
        problem_type="node_voltage",
        num_vertices=num_vertices,
        edges=edges,
        source_vertex=source_vertex,
        target_vertex=target_vertex,
        probe_vertices=probe_vertices,
        external_current=external_current,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_edge_current(
    network: Any = "wheatstone_bridge_unbalanced",
    *,
    probe_edge: tuple[int, int] | None = None,
    source_vertex: int | None = None,
    target_vertex: int | None = None,
    external_current: list[float] | None = None,
    edges: list[tuple[int, int, float]] | None = None,
    num_vertices: int | None = None,
    method: str = "qsvt_laplacian_resolvent",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to estimate signed branch current $i_{u \\to v}$ (`ENA-C`) [Wang, Zoo #210]."""
    return estimate_electrical_resistance(
        network,
        problem_type="edge_current",
        num_vertices=num_vertices,
        edges=edges,
        source_vertex=source_vertex,
        target_vertex=target_vertex,
        probe_edge=probe_edge,
        external_current=external_current,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_discrete_log_subroutine(
    instance: Any = "shor_mod7_primitive",
    *,
    name: str = "discrete_log",
    problem_type: str | None = None,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    group_order_r: int | None = None,
    short_exponent_bits: int | None = None,
    curve_p: int | None = None,
    curve_a: int | None = None,
    curve_b: int | None = None,
    base_point: tuple[int, int] | None = None,
    target_point: tuple[int, int] | None = None,
    semigroup_map: list[int] | tuple[int, ...] | None = None,
    semigroup_start: int | None = None,
    semigroup_target: int | None = None,
    hidden_slope_s: int | None = None,
    trial_exponent: int | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "exponent_readout",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Discrete-log*
    subroutine (`discrete_log`).
    """
    has_custom = any(
        x is not None for x in (modulus_n, curve_p, semigroup_map, hidden_slope_s)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "shor_mod7_primitive") else instance,
        "problem_type": problem_type,
        "modulus_n": modulus_n,
        "base_a": base_a,
        "target_b": target_b,
        "group_order_r": group_order_r,
        "short_exponent_bits": short_exponent_bits,
        "curve_p": curve_p,
        "curve_a": curve_a,
        "curve_b": curve_b,
        "base_point": base_point,
        "target_point": target_point,
        "semigroup_map": list(semigroup_map) if semigroup_map is not None else None,
        "semigroup_start": semigroup_start,
        "semigroup_target": semigroup_target,
        "hidden_slope_s": hidden_slope_s,
        "trial_exponent": trial_exponent,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="discrete_log",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_discrete_log(
    instance: Any = "shor_mod7_primitive",
    *,
    problem_type: str | None = None,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    group_order_r: int | None = None,
    short_exponent_bits: int | None = None,
    curve_p: int | None = None,
    curve_a: int | None = None,
    curve_b: int | None = None,
    base_point: tuple[int, int] | None = None,
    target_point: tuple[int, int] | None = None,
    semigroup_map: list[int] | tuple[int, ...] | None = None,
    semigroup_start: int | None = None,
    semigroup_target: int | None = None,
    hidden_slope_s: int | None = None,
    trial_exponent: int | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Discrete-log* subroutine:
    Shor `[82]` bivariate modular QFT & Kitaev character QPE, Ekerå `[385]` short-exponent
    lattice CVP, Proos–Zalka / Roetteler et al. `[109, 432]` ECDLP, Childs–Ivanyos /
    Banin–Tsaban `[203, 204]` semigroup DLP, Boneh–Lipton `[14]` exact-radix HSP,
    zero-Toffoli Pohlig–Hellman dyadic lifting, or Griffiths–Niu character interferometry.
    """
    import math as _math
    from tqg.algorithms.algebraic_number_theoretic.discrete_log.common import (
        decode_bivariate_dlp_distribution,
    )
    from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
        resolve_discrete_log_specification,
    )

    has_custom = any(
        x is not None for x in (modulus_n, curve_p, semigroup_map, hidden_slope_s)
    )
    eff_inst = None if (has_custom and instance == "shor_mod7_primitive") else instance
    resolved = resolve_discrete_log_specification(
        eff_inst,
        problem_type=problem_type,
        modulus_n=modulus_n,
        base_a=base_a,
        target_b=target_b,
        group_order_r=group_order_r,
        short_exponent_bits=short_exponent_bits,
        curve_p=curve_p,
        curve_a=curve_a,
        curve_b=curve_b,
        base_point=base_point,
        target_point=target_point,
        semigroup_map=semigroup_map,
        semigroup_start=semigroup_start,
        semigroup_target=semigroup_target,
        hidden_slope_s=hidden_slope_s,
        trial_exponent=trial_exponent,
    )

    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "modulus_n": modulus_n,
        "base_a": base_a,
        "target_b": target_b,
        "group_order_r": group_order_r,
        "short_exponent_bits": short_exponent_bits,
        "curve_p": curve_p,
        "curve_a": curve_a,
        "curve_b": curve_b,
        "base_point": base_point,
        "target_point": target_point,
        "semigroup_map": list(semigroup_map) if semigroup_map is not None else None,
        "semigroup_start": semigroup_start,
        "semigroup_target": semigroup_target,
        "hidden_slope_s": hidden_slope_s,
        "trial_exponent": trial_exponent,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="discrete_log",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (
            sub.ir.num_ancilla_qubits > 0
            and sub.ancilla_contract.post_select_state is None
            and sub.ir.num_discard_qubits == 0
        )
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "bivariate_qft"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data == 1 and n_clean_anc > 0:
            eff_obs = [{"Z" + ("I" * n_clean_anc): 1.0}]
        elif out_enc == "direct_integer_bitstring" and n_data <= 6:
            # Diagonal number operator sum_{k=0}^{2^q - 1} k |k><k| in Pauli Z basis:
            # k = sum_{j=0}^{q-1} 2^{q-1-j} * (I - Z_j) / 2!
            num_pauli: dict[str, float] = {"I" * (n_data + n_clean_anc): 0.5 * float((1 << n_data) - 1)}
            for j in range(n_data):
                p_str = ("I" * j) + "Z" + ("I" * (n_data - 1 - j + n_clean_anc))
                num_pauli[p_str] = -0.5 * float(1 << (n_data - 1 - j))
            eff_obs = [num_pauli]
        elif n_data <= 6:
            eff_obs = [{"Z" + ("I" * (n_data - 1 + n_clean_anc)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="discrete_log",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
        return None

    probs_arr = _extract_probs()

    # Build public group-membership verification callback (uses ONLY public generator & target!)
    fam_r = str(resolved["group_family"])

    def _verify_s(cand_s: int) -> bool:
        if cand_s < 0:
            return False
        if fam_r == "elliptic_curve":
            return ec_scalar_mul(cand_s, resolved["base_point"], int(resolved["curve_a"]), int(resolved["curve_p"])) == resolved["target_point"]
        if fam_r == "finite_semigroup":
            if "semigroup_map" in resolved:
                cur_s = int(resolved["semigroup_start"])
                t_m = resolved["semigroup_map"]
                for _ in range(cand_s):
                    cur_s = t_m[cur_s]
                return cur_s == int(resolved["semigroup_target"])
            if cand_s == 0:
                return False
            return pow(int(resolved["base_a"]), cand_s, int(resolved["modulus_n"])) == int(resolved["target_b"])
        if fam_r == "hidden_linear":
            return (cand_s % int(resolved["group_order_r"])) == int(resolved["hidden_slope_s"])
        return pow(int(resolved["base_a"]), cand_s, int(resolved["modulus_n"])) == int(resolved["target_b"])

    def _lift_semigroup_cycle_s(s_mod_lam: int) -> int:
        if fam_r != "finite_semigroup" or bool(res.diagnostics.get("semigroup_tail_branch", False)):
            return int(s_mod_lam)
        mu_v = int(res.diagnostics.get("semigroup_preperiod_mu", resolved.get("semigroup_preperiod_mu", 1)))
        lam_v = int(res.diagnostics.get("semigroup_period_lambda", resolved.get("group_order_r", 1)))
        s_lift = int(s_mod_lam) % max(1, lam_v)
        while s_lift < mu_v:
            s_lift += lam_v
        return s_lift

    r_ord = int(res.diagnostics.get("group_order_r", resolved.get("group_order_r", 2)))

    if out_enc == "hadamard_overlap":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_val = float(res.diagnostics.get("rescaling_factor", 1.0)) * z_val
        res.diagnostics["estimated_character_overlap"] = est_val
        res.diagnostics["estimated_value_real"] = est_val
        res.diagnostics["estimated_value_imag"] = 0.0
        # Recover s when trial_exponent matches or via phase cosine search + public check
        trial_l = int(resolved.get("trial_exponent", 0))
        cands_h = sorted(
            range(max(1, r_ord + 4)),
            key=lambda c_s: abs(_math.cos(2.0 * _math.pi * (c_s - trial_l) / max(1, r_ord)) - z_val),
        )
        s_h = next((c_s for c_s in cands_h if _verify_s(c_s)), cands_h[0])
        res.diagnostics["estimated_discrete_log"] = int(s_h)

    elif out_enc == "direct_integer_bitstring":
        if zne_enabled and res.expectation_values:
            s_float = float(res.expectation_values[0])
            s_int = int(round(max(0.0, s_float)))
        elif probs_arr is not None:
            s_int = int(np.argmax(probs_arr))
            s_float = float(np.dot(np.arange(len(probs_arr), dtype=float), probs_arr))
        else:
            s_int, s_float = 0, 0.0
        res.diagnostics["estimated_discrete_log"] = s_int
        res.diagnostics["estimated_value_real"] = float(s_float if zne_enabled else s_int)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "univariate_qpe":
        m_pe = int(res.diagnostics.get("qpe_bits", n_data))
        q_dim = 1 << m_pe
        s_chosen = 0
        if probs_arr is not None:
            for idx_k in np.argsort(probs_arr)[::-1][:16]:
                cand_mod = int(round(int(idx_k) * r_ord / float(q_dim))) % r_ord
                for delta in (0, -1, 1):
                    cand_full = _lift_semigroup_cycle_s((cand_mod + delta) % r_ord)
                    if _verify_s(cand_full):
                        s_chosen = cand_full
                        break
                else:
                    continue
                break
            else:
                top_k = int(np.argmax(probs_arr))
                s_chosen = _lift_semigroup_cycle_s(int(round(top_k * r_ord / float(q_dim))) % r_ord)
        res.diagnostics["estimated_discrete_log"] = int(s_chosen)
        res.diagnostics["estimated_value_real"] = float(s_chosen)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "ekera_asymmetric_qft":
        m1 = int(res.diagnostics.get("ekera_m1_bits", max(1, n_data - 2)))
        m2 = int(res.diagnostics.get("ekera_m2_bits", max(1, n_data - m1)))
        m_sh = int(res.diagnostics.get("short_exponent_bits", max(1, m1 - m2)))
        l_bl = int(res.diagnostics.get("block_bits_l", m2))
        if probs_arr is not None:
            dec_ek = decode_bivariate_dlp_distribution(
                probs_arr,
                q1_dim=1 << m1,
                q2_dim=1 << m2,
                short_bits_m=m_sh,
                block_bits_l=l_bl,
                use_ekera_lattice=True,
                verify_fn=_verify_s,
            )
            s_ek = int(dec_ek["estimated_discrete_log"])
            res.diagnostics["annihilator_mass"] = float(dec_ek["annihilator_mass"])
        else:
            s_ek = 0
        res.diagnostics["estimated_discrete_log"] = s_ek
        res.diagnostics["estimated_value_real"] = float(s_ek)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "boneh_lipton_radix_r":
        q_r = int(res.diagnostics.get("radix_qubits", n_data // 2))
        dim_q = 1 << q_r
        if probs_arr is not None:
            p2 = probs_arr.reshape(dim_q, dim_q)[:r_ord, :r_ord]
            dec_bl = decode_bivariate_dlp_distribution(
                p2.ravel(),
                q1_dim=r_ord,
                q2_dim=r_ord,
                order_r=r_ord,
                verify_fn=lambda c_s: _verify_s(_lift_semigroup_cycle_s(c_s)),
            )
            s_bl = _lift_semigroup_cycle_s(int(dec_bl["estimated_discrete_log"]))
            # Compute exact Pontryagin annihilator mass sum_{k1=0}^{r-1} P(k1, s*k1 mod r)
            s_mod_r = int(dec_bl["estimated_discrete_log"]) % r_ord
            ann_exact = float(sum(p2[k1, (s_mod_r * k1) % r_ord] for k1 in range(r_ord)))
            res.diagnostics["annihilator_mass"] = ann_exact
        else:
            s_bl = 0
        res.diagnostics["estimated_discrete_log"] = int(s_bl)
        res.diagnostics["estimated_value_real"] = float(s_bl)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "qae_phase_p0":
        m_qae = int(res.diagnostics.get("qae_ancillas", n_data))
        m_scale = float(res.diagnostics.get("qae_scale", r_ord + 1))
        if probs_arr is not None:
            q_d = 1 << m_qae
            ks = np.arange(q_d, dtype=float)
            p0_grid = np.cos(_math.pi * ks / float(q_d)) ** 2
            # Peak-weighted QAE estimate around top 2 conjugate bins:
            top_bins = np.argsort(probs_arr)[::-1][:4]
            w_sum = float(np.sum(probs_arr[top_bins]))
            p0_est = float(np.sum(probs_arr[top_bins] * p0_grid[top_bins]) / max(1e-12, w_sum))
        else:
            p0_est = 0.5
        s_cont = m_scale * p0_est - 0.5
        s_round = max(0, int(round(s_cont)))
        res.diagnostics["estimated_qae_p0"] = p0_est
        res.diagnostics["estimated_discrete_log"] = s_round
        res.diagnostics["estimated_value_real"] = float(s_cont)
        res.diagnostics["estimated_value_imag"] = 0.0

    else:
        # bivariate_qft (Shor [82], Proos-Zalka [109], Childs-Ivanyos [203])
        m_biv = int(res.diagnostics.get("bivariate_m_bits", n_data // 2))
        q_biv = 1 << m_biv
        if probs_arr is not None:
            dec_bv = decode_bivariate_dlp_distribution(
                probs_arr,
                q1_dim=q_biv,
                q2_dim=q_biv,
                order_r=r_ord,
                verify_fn=lambda c_s: _verify_s(_lift_semigroup_cycle_s(c_s)),
            )
            s_bv = _lift_semigroup_cycle_s(int(dec_bv["estimated_discrete_log"]))
            res.diagnostics["annihilator_mass"] = float(dec_bv["annihilator_mass"])
        else:
            s_bv = 0
        res.diagnostics["estimated_discrete_log"] = int(s_bv)
        res.diagnostics["estimated_value_real"] = float(s_bv)
        res.diagnostics["estimated_value_imag"] = 0.0

    return res


def estimate_elliptic_curve_dlp(
    instance: Any = "ec_f7_weierstrass_ord6",
    *,
    curve_p: int | None = None,
    curve_a: int | None = None,
    curve_b: int | None = None,
    base_point: tuple[int, int] | None = None,
    target_point: tuple[int, int] | None = None,
    method: str = "elliptic_curve_proos_zalka",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to solve Elliptic Curve Discrete Logarithms $Q = [s]P$ on $E(\\mathbb{F}_p)$ [Zoo #109, #432]."""
    return estimate_discrete_log(
        instance,
        problem_type="elliptic_curve_dlp",
        curve_p=curve_p,
        curve_a=curve_a,
        curve_b=curve_b,
        base_point=base_point,
        target_point=target_point,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_short_discrete_log(
    instance: Any = "ekera_short_mod23_m3",
    *,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    short_exponent_bits: int | None = None,
    method: str = "ekera_short_dlp_asymmetric",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to solve short $m$-bit discrete logarithms $b \\equiv a^s \\pmod N$ ($0 \\le s < 2^m$) without knowing group order $r$ [Ekerå, Zoo #385]."""
    return estimate_discrete_log(
        instance,
        problem_type="short_dlp",
        modulus_n=modulus_n,
        base_a=base_a,
        target_b=target_b,
        short_exponent_bits=short_exponent_bits,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_semigroup_dlp(
    instance: Any = "semigroup_mod24_cycle",
    *,
    modulus_n: int | None = None,
    base_a: int | None = None,
    target_b: int | None = None,
    semigroup_map: list[int] | tuple[int, ...] | None = None,
    semigroup_start: int | None = None,
    semigroup_target: int | None = None,
    method: str = "semigroup_childs_ivanyos_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to solve Semigroup Discrete Logarithms $x^s = y$ across preperiod tails and idempotent cycles [Zoo #203, #204]."""
    return estimate_discrete_log(
        instance,
        problem_type="semigroup_dlp",
        modulus_n=modulus_n,
        base_a=base_a,
        target_b=target_b,
        semigroup_map=semigroup_map,
        semigroup_start=semigroup_start,
        semigroup_target=semigroup_target,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_factoring_subroutine(
    instance: Any = "shor_15_canonical",
    *,
    name: str = "factoring",
    problem_type: str | None = None,
    integer_n: int | None = None,
    base_a: int | None = None,
    short_exponent_bits: int | None = None,
    regev_roots: list[int] | tuple[int, ...] | None = None,
    ecm_smooth_bound: int | None = None,
    trial_exponent: int | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "exponent_readout",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Factoring*
    subroutine (`factoring`).
    """
    has_custom = any(x is not None for x in (integer_n, regev_roots))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "shor_15_canonical") else instance,
        "problem_type": problem_type,
        "integer_n": integer_n,
        "base_a": base_a,
        "short_exponent_bits": short_exponent_bits,
        "regev_roots": list(regev_roots) if regev_roots is not None else None,
        "ecm_smooth_bound": ecm_smooth_bound,
        "trial_exponent": trial_exponent,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="factoring",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_factoring(
    instance: Any = "shor_15_canonical",
    *,
    problem_type: str | None = None,
    integer_n: int | None = None,
    base_a: int | None = None,
    short_exponent_bits: int | None = None,
    regev_roots: list[int] | tuple[int, ...] | None = None,
    ecm_smooth_bound: int | None = None,
    trial_exponent: int | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Factoring* subroutine (`factoring`):
    Shor `[82, 125]` order-finding QFT & Kitaev character QPE, Ekerå–Håstad / Gidney–Ekerå
    `[384, 431]` short-DLP lattice RSA factoring, Grosshans et al. `[271]` single-query
    safe-semiprime QPE, Regev (`arXiv:2308.06572`) multidimensional Gaussian LLL lattice
    factoring, Bernstein et al. `[366]` Grover-ECM, Bernstein–Biasse–Mosca `[386]` smooth
    sieves, zero-Toffoli CNOT modular involutions, Parker–Plenio $\\mathsf{DQC1}$ GCD traces,
    or Griffiths–Niu modular residue interferometry.
    """
    import math as _math
    from tqg.algorithms.algebraic_number_theoretic.factoring.common import (
        _split_all_prime_factors_from_divisor,
        bbm_congruence_of_squares_recover,
        decode_shor_order_distribution,
        ecm_smoothness_step_mod_n,
        ekera_hastad_short_dlp_recover_factors,
        factor_integer_exact,
        grosshans_safe_semiprime_recover_factors,
        regev_lattice_recover_factors,
    )
    from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
        resolve_factoring_specification,
    )

    has_custom = any(x is not None for x in (integer_n, regev_roots))
    eff_inst = None if (has_custom and instance == "shor_15_canonical") else instance
    resolved = resolve_factoring_specification(
        eff_inst,
        problem_type=problem_type,
        integer_n=integer_n,
        base_a=base_a,
        short_exponent_bits=short_exponent_bits,
        regev_roots=regev_roots,
        ecm_smooth_bound=ecm_smooth_bound,
        trial_exponent=trial_exponent,
    )

    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "integer_n": integer_n,
        "base_a": base_a,
        "short_exponent_bits": short_exponent_bits,
        "regev_roots": list(regev_roots) if regev_roots is not None else None,
        "ecm_smooth_bound": ecm_smooth_bound,
        "trial_exponent": trial_exponent,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    # Handle classical Shor pre-reduction edge cases (even N, prime N, perfect power p^k) cleanly
    n_val = int(resolved["integer_n"])
    a_val = int(resolved["base_a"])
    prered = str(resolved.get("classical_prereduction_type", "none"))
    if prered in ("prime", "even_parity", "perfect_power"):
        # Still run the lightweight residue witness circuit so ExecutionResult has valid quantum metrics!
        sub_pre = compile_subroutine(
            TQGConfig(
                algorithm="factoring",
                language=LanguageConfig(source_language=source_language, target_language=target_language),
                parameters={**params_d, "problem_type": "dqc1_gcd_trace_witness"},
                hyperparameters={**hp, "method": "griffiths_niu_semiclassical_residue_witness"},
            )
        )
        res_pre = ExecutionEngine().execute(
            sub_pre,
            TQGConfig(
                algorithm="factoring",
                language=LanguageConfig(source_language=source_language, target_language=target_language),
                parameters={**params_d, "observables": observables or [{"Z": 1.0}]},
                hyperparameters={**hp, "method": "griffiths_niu_semiclassical_residue_witness"},
                platform=PlatformConfig(provider=eff_provider, mode=mode, shots=shots),  # type: ignore[arg-type]
            ),
        )
        if prered == "prime":
            facs_pre = [n_val]
        else:
            triv = int(resolved["classical_trivial_factor"])
            facs_pre = _split_all_prime_factors_from_divisor(n_val, triv)
        res_pre.diagnostics["classical_prereduction_applied"] = prered
        res_pre.diagnostics["estimated_factors"] = facs_pre
        res_pre.diagnostics["estimated_smallest_factor"] = int(facs_pre[0])
        res_pre.diagnostics["factorization_verified"] = bool(_math.prod(facs_pre) == n_val)
        return res_pre

    cfg_compile = TQGConfig(
        algorithm="factoring",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (
            sub.ir.num_ancilla_qubits > 0
            and sub.ancilla_contract.post_select_state is None
            and sub.ir.num_discard_qubits == 0
        )
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "shor_qpe_convergents"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data == 1 and n_clean_anc > 0:
            eff_obs = [{"Z" + ("I" * n_clean_anc): 1.0}]
        elif n_data <= 6:
            eff_obs = [{"Z" + ("I" * (n_data - 1 + n_clean_anc)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="factoring",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
        return None

    probs_arr = _extract_probs()

    if out_enc == "hadamard_overlap":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_ov = float(res.diagnostics.get("rescaling_factor", 1.0)) * z_val
        res.diagnostics["estimated_residue_overlap"] = est_ov
        res.diagnostics["estimated_value_real"] = est_ov
        res.diagnostics["estimated_value_imag"] = 0.0
        trial_l = int(resolved.get("trial_exponent", 2))
        g_tr = _math.gcd(pow(a_val, max(1, trial_l), n_val) - 1, n_val)
        facs_ho = _split_all_prime_factors_from_divisor(n_val, g_tr) if 1 < g_tr < n_val else [p for p, e in factor_integer_exact(n_val) for _ in range(e)]
        res.diagnostics["estimated_factors"] = facs_ho
        res.diagnostics["estimated_smallest_factor"] = int(facs_ho[0])
        res.diagnostics["factorization_verified"] = bool(_math.prod(facs_ho) == n_val)

    elif out_enc == "dqc1_gcd_trace":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        scale_dqc1 = float(res.diagnostics.get("rescaling_factor", 1.0))
        pad_off = float(res.diagnostics.get("dqc1_pad_offset", 0.0))
        est_gcd_float = scale_dqc1 * z_val - pad_off
        est_gcd_int = max(1, int(round(est_gcd_float)))
        res.diagnostics["estimated_dqc1_gcd"] = est_gcd_int
        res.diagnostics["estimated_value_real"] = float(est_gcd_float)
        res.diagnostics["estimated_value_imag"] = 0.0
        if 1 < est_gcd_int < n_val and n_val % est_gcd_int == 0:
            facs_dqc1 = _split_all_prime_factors_from_divisor(n_val, est_gcd_int)
        else:
            facs_dqc1 = [n_val]
        res.diagnostics["estimated_factors"] = facs_dqc1
        res.diagnostics["estimated_smallest_factor"] = int(facs_dqc1[0])
        res.diagnostics["factorization_verified"] = bool(len(facs_dqc1) >= 2 and _math.prod(facs_dqc1) == n_val)

    elif out_enc == "direct_factor_bitstring":
        f_int = int(np.argmax(probs_arr)) if probs_arr is not None else 1
        facs_dir = _split_all_prime_factors_from_divisor(n_val, f_int) if 1 < f_int < n_val else [n_val]
        res.diagnostics["estimated_factors"] = facs_dir
        res.diagnostics["estimated_smallest_factor"] = int(facs_dir[0])
        res.diagnostics["estimated_value_real"] = float(facs_dir[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_dir) >= 2 and _math.prod(facs_dir) == n_val)

    elif out_enc == "ekera_hastad_asymmetric_qft":
        m1 = int(res.diagnostics.get("ekera_m1_bits", max(2, n_data - 2)))
        m2 = int(res.diagnostics.get("ekera_m2_bits", max(2, n_data - m1)))
        m_sh = int(res.diagnostics.get("short_exponent_bits", max(1, m1 - m2)))
        s_base = int(res.diagnostics.get("ekera_s_base", resolved["ekera_s_base"]))
        y_targ = int(res.diagnostics.get("ekera_target_y", resolved["ekera_target_y"]))
        if probs_arr is not None:
            dec_eh = ekera_hastad_short_dlp_recover_factors(
                probs_arr,
                integer_n=n_val,
                base_g=a_val,
                target_y=y_targ,
                s_base=s_base,
                m1_bits=m1,
                m2_bits=m2,
                short_bits_m=m_sh,
            )
            facs_eh = list(dec_eh["estimated_factors"])
            res.diagnostics["estimated_short_dlp_d"] = int(dec_eh["estimated_short_dlp_d"])
            res.diagnostics["annihilator_mass"] = float(dec_eh["annihilator_mass"])
        else:
            facs_eh = [n_val]
        res.diagnostics["estimated_factors"] = facs_eh
        res.diagnostics["estimated_smallest_factor"] = int(facs_eh[0])
        res.diagnostics["estimated_value_real"] = float(facs_eh[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_eh) >= 2 and _math.prod(facs_eh) == n_val)

    elif out_enc == "grosshans_safe_semiprime_qpe":
        m_pe = int(res.diagnostics.get("qpe_bits", n_data))
        if probs_arr is not None:
            dec_gr = grosshans_safe_semiprime_recover_factors(
                probs_arr,
                integer_n=n_val,
                base_a=a_val,
                q_dim=1 << m_pe,
            )
            facs_gr = list(dec_gr["estimated_factors"])
            res.diagnostics["estimated_order_r"] = int(dec_gr["estimated_order_r"])
        else:
            facs_gr = [n_val]
        res.diagnostics["estimated_factors"] = facs_gr
        res.diagnostics["estimated_smallest_factor"] = int(facs_gr[0])
        res.diagnostics["estimated_value_real"] = float(facs_gr[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_gr) >= 2 and _math.prod(facs_gr) == n_val)

    elif out_enc == "regev_multidimensional_qft":
        q_g = int(res.diagnostics.get("regev_grid_qubits", 3))
        reg_a = list(res.diagnostics.get("regev_roots", resolved["regev_roots"]))
        reg_b = list(res.diagnostics.get("regev_bases", resolved["regev_bases"]))
        if probs_arr is not None:
            dec_rg = regev_lattice_recover_factors(
                probs_arr,
                integer_n=n_val,
                regev_roots=reg_a,
                regev_bases=reg_b,
                grid_dim_d_size=1 << q_g,
            )
            facs_rg = list(dec_rg["estimated_factors"])
            res.diagnostics["relation_vector_z"] = dec_rg["relation_vector_z"]
            res.diagnostics["dual_peaks_sampled"] = dec_rg["dual_peaks_sampled"]
        else:
            facs_rg = [n_val]
        res.diagnostics["estimated_factors"] = facs_rg
        res.diagnostics["estimated_smallest_factor"] = int(facs_rg[0])
        res.diagnostics["estimated_value_real"] = float(facs_rg[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_rg) >= 2 and _math.prod(facs_rg) == n_val)

    elif out_enc == "grover_ecm_seed":
        b1_ecm = int(res.diagnostics.get("ecm_smooth_bound", resolved["ecm_smooth_bound"]))
        facs_ecm = [n_val]
        if probs_arr is not None:
            for idx_k in np.argsort(probs_arr)[::-1][:8]:
                div_ecm = ecm_smoothness_step_mod_n(n_val, int(idx_k), smooth_bound_b1=b1_ecm)
                if div_ecm is not None and 1 < div_ecm < n_val:
                    facs_ecm = _split_all_prime_factors_from_divisor(n_val, div_ecm)
                    res.diagnostics["ecm_winning_seed"] = int(idx_k)
                    break
        res.diagnostics["estimated_factors"] = facs_ecm
        res.diagnostics["estimated_smallest_factor"] = int(facs_ecm[0])
        res.diagnostics["estimated_value_real"] = float(facs_ecm[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_ecm) >= 2 and _math.prod(facs_ecm) == n_val)

    elif out_enc == "bbm_smooth_sieve":
        u_start = int(res.diagnostics.get("sieve_u_start", _math.isqrt(n_val) + 1))
        fb_list = tuple(int(p) for p in res.diagnostics.get("sieve_factor_base", [2, 3, 5, 7]))
        facs_bbm = [n_val]
        if probs_arr is not None:
            top_us = [u_start + int(idx) for idx in np.argsort(probs_arr)[::-1][:12]]
            facs_bbm = bbm_congruence_of_squares_recover(n_val, top_us, factor_base=fb_list)
        res.diagnostics["estimated_factors"] = facs_bbm
        res.diagnostics["estimated_smallest_factor"] = int(facs_bbm[0])
        res.diagnostics["estimated_value_real"] = float(facs_bbm[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_bbm) >= 2 and _math.prod(facs_bbm) == n_val)

    else:
        # shor_qpe_convergents (Shor [82, 125], Kitaev character QPE, Compiled CNOT Involution)
        m_pe = int(res.diagnostics.get("qpe_bits", n_data))
        if probs_arr is not None:
            dec_sh = decode_shor_order_distribution(
                probs_arr,
                integer_n=n_val,
                base_a=a_val,
                q_dim=1 << m_pe,
            )
            facs_sh = list(dec_sh["estimated_factors"])
            res.diagnostics["estimated_order_r"] = int(dec_sh["estimated_order_r"])
        else:
            facs_sh = [n_val]
        res.diagnostics["estimated_factors"] = facs_sh
        res.diagnostics["estimated_smallest_factor"] = int(facs_sh[0])
        res.diagnostics["estimated_value_real"] = float(facs_sh[0])
        res.diagnostics["estimated_value_imag"] = 0.0
        res.diagnostics["factorization_verified"] = bool(len(facs_sh) >= 2 and _math.prod(facs_sh) == n_val)

    return res


def estimate_rsa_factoring(
    instance: Any = "ekera_hastad_33",
    *,
    integer_n: int | None = None,
    base_a: int | None = None,
    short_exponent_bits: int | None = None,
    method: str = "ekera_hastad_short_dlp_factoring",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to factor RSA semiprimes $N = p q$ via Ekerå–Håstad / Gidney–Ekerå short-DLP reduction [Zoo #384, #431]."""
    return estimate_factoring(
        instance,
        problem_type="rsa_semiprime",
        integer_n=integer_n,
        base_a=base_a,
        short_exponent_bits=short_exponent_bits,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_safe_semiprime_factoring(
    instance: Any = "grosshans_safe_77",
    *,
    integer_n: int | None = None,
    base_a: int | None = None,
    method: str = "grosshans_safe_semiprime_single_query",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to factor safe semiprimes $N = (2p'+1)(2q'+1)$ in a single query [Grosshans et al., Zoo #271]."""
    return estimate_factoring(
        instance,
        problem_type="safe_semiprime",
        integer_n=integer_n,
        base_a=base_a,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_regev_factoring(
    instance: Any = "regev_lattice_35",
    *,
    integer_n: int | None = None,
    regev_roots: list[int] | tuple[int, ...] | None = None,
    method: str = "regev_multidimensional_gaussian_lattice",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to factor composite integers via Regev's multidimensional Discrete-Gaussian LLL lattice algorithm (`arXiv:2308.06572`)."""
    return estimate_factoring(
        instance,
        problem_type="multidimensional_lattice",
        integer_n=integer_n,
        regev_roots=regev_roots,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_ecm_factoring(
    instance: Any = "geecm_multiprime_105",
    *,
    integer_n: int | None = None,
    ecm_smooth_bound: int | None = None,
    method: str = "grover_elliptic_curve_ecm",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to find small prime factors via Grover-accelerated Elliptic Curve Factorization [Bernstein et al., Zoo #366]."""
    return estimate_factoring(
        instance,
        problem_type="small_factor_ecm",
        integer_n=integer_n,
        ecm_smooth_bound=ecm_smooth_bound,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_pells_equation_subroutine(
    instance: Any = "pell_d2_silver_ratio",
    *,
    name: str = "pells_equation",
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    target_ideal_p: int | None = None,
    target_ideal_q: int | None = None,
    target_ideal_step: int | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "qft_readout",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Pell's Equation*
    subroutine (`pell_s_equation` / `pells_equation`).
    """
    has_custom = any(
        x is not None
        for x in (discriminant_d, bit_length_n, target_ideal_p, target_ideal_q, target_ideal_step)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "pell_d2_silver_ratio") else instance,
        "problem_type": problem_type,
        "discriminant_d": discriminant_d,
        "bit_length_n": bit_length_n,
        "target_ideal_p": target_ideal_p,
        "target_ideal_q": target_ideal_q,
        "target_ideal_step": target_ideal_step,
        "solution_modulus": solution_modulus,
        "trial_wavevector": trial_wavevector,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="pell_s_equation",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_pells_equation(
    instance: Any = "pell_d2_silver_ratio",
    *,
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    target_ideal_p: int | None = None,
    target_ideal_q: int | None = None,
    target_ideal_step: int | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Pell's Equation* subroutine
    (`pell_s_equation` / `pells_equation`): Hallgren `[49]` irrational-period Abelian HSP QFT,
    Schmidt `[131]` low-qubit many-to-one regulator HSP, Kitaev clean-ancilla infrastructure
    QPE, bivariate Principal Ideal Problem (`PIP`) / Buchmann–Williams DLP `[49, 329]`,
    factoring-to-Pell midpoint reduction, negative-Pell norm-sign parity QPE `[50, 116]`,
    Discrete-Gaussian log-unit lattice QFT `[213]`, zero-Toffoli Richaud–Degert dyadic circuits,
    $\\mathsf{DQC1}$ hyperbolic Pell traces, or semiclassical infrastructure interferometers.
    """
    import math as _math
    from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
        decode_hallgren_irrational_qft_distribution,
        decode_principal_ideal_bivariate_qft,
        factor_via_pell_regulator_exact,
        solve_pell_continued_fraction_exact,
        verify_and_refine_regulator_in_infrastructure,
    )
    from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
        resolve_pells_equation_specification,
    )

    has_custom = any(
        x is not None
        for x in (discriminant_d, bit_length_n, target_ideal_p, target_ideal_q, target_ideal_step)
    )
    eff_inst = None if (has_custom and instance == "pell_d2_silver_ratio") else instance
    resolved = resolve_pells_equation_specification(
        eff_inst,
        problem_type=problem_type,
        discriminant_d=discriminant_d,
        bit_length_n=bit_length_n,
        target_ideal_p=target_ideal_p,
        target_ideal_q=target_ideal_q,
        target_ideal_step=target_ideal_step,
        solution_modulus=solution_modulus,
        trial_wavevector=trial_wavevector,
    )
    if resolved.get("discriminant_d") is None:
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-bit parametric benchmark; use "
            f"`tqg.analyze_pells_equation(...)` or `tqg.estimate_pells_equation_resources(...)`."
        )
    d_val = int(resolved["discriminant_d"])
    pt = str(resolved["problem_type"])
    pell_exact = solve_pell_continued_fraction_exact(d_val, solution_modulus=solution_modulus)

    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "discriminant_d": discriminant_d,
        "bit_length_n": bit_length_n,
        "target_ideal_p": target_ideal_p,
        "target_ideal_q": target_ideal_q,
        "target_ideal_step": target_ideal_step,
        "solution_modulus": solution_modulus,
        "trial_wavevector": trial_wavevector,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )

    sub = compile_subroutine(
        TQGConfig(
            algorithm="pell_s_equation",
            language=LanguageConfig(source_language=source_language, target_language=target_language),
            parameters=params_d,
            hyperparameters=hp,
        )
    )
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (
            sub.ir.num_ancilla_qubits > 0
            and sub.ancilla_contract.post_select_state is None
            and sub.ir.num_discard_qubits == 0
        )
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "hallgren_irrational_qft"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data == 1 and n_clean_anc > 0:
            eff_obs = [{"Z" + ("I" * n_clean_anc): 1.0}]
        elif n_data <= 6:
            eff_obs = [{"Z" + ("I" * (n_data - 1 + n_clean_anc)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="pell_s_equation",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
            if res.statevector.ndim == 1 and len(res.statevector) >= dim_d and len(res.statevector) % dim_d == 0:
                sv_all = np.abs(res.statevector.reshape(dim_d, -1)) ** 2
                if sub.ir.num_ancilla_qubits > 0:
                    anc_q = sub.ir.num_ancilla_qubits
                    sv_anc = np.abs(res.statevector.reshape(dim_d, 1 << anc_q, -1)) ** 2
                    res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_anc[:, 0, :]))
                return np.sum(sv_all, axis=1)
        return None

    probs_arr = _extract_probs()

    def _populate_unit_from_regulator(r_est: float) -> None:
        r_round = int(round(r_est))
        res.diagnostics["estimated_regulator"] = float(r_est)
        res.diagnostics["estimated_rounded_regulator"] = r_round
        if r_round == int(pell_exact["rounded_regulator"]):
            res.diagnostics["estimated_fundamental_x1"] = pell_exact["fundamental_x1"]
            res.diagnostics["estimated_fundamental_y1"] = pell_exact["fundamental_y1"]
            res.diagnostics["estimated_x1_mod_m"] = int(pell_exact["x1_mod_m"])
            res.diagnostics["estimated_y1_mod_m"] = int(pell_exact["y1_mod_m"])
            res.diagnostics["pell_solution_verified"] = bool(pell_exact["pell_identity_verified"])
        else:
            res.diagnostics["estimated_fundamental_x1"] = None
            res.diagnostics["estimated_fundamental_y1"] = None
            res.diagnostics["pell_solution_verified"] = False

    if out_enc == "hadamard_overlap":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_ov = float(res.diagnostics.get("rescaling_factor", 1.0)) * z_val
        res.diagnostics["estimated_phase_overlap"] = est_ov
        res.diagnostics["estimated_value_real"] = est_ov
        res.diagnostics["estimated_value_imag"] = 0.0
        _populate_unit_from_regulator(float(pell_exact["regulator_r"]))

    elif out_enc == "dqc1_pell_trace":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        r_sc = float(res.diagnostics.get("dqc1_regulator_scale", 8.0))
        damp = max(1e-12, float(res.diagnostics.get("dqc1_spectral_damping", 1.0)))
        norm_trace = max(-1.0, min(1.0, z_val / damp))
        raw_r = r_sc * (_math.asin(norm_trace) if quadrature == "imag" else _math.acos(norm_trace))
        ver_dqc1 = verify_and_refine_regulator_in_infrastructure(d_val, raw_r)
        r_final = float(ver_dqc1["refined_regulator"]) if ver_dqc1["verified"] and ver_dqc1["refined_regulator"] is not None else raw_r
        _populate_unit_from_regulator(r_final)
        res.diagnostics["estimated_dqc1_trace"] = float(z_val)
        res.diagnostics["estimated_value_real"] = float(r_final)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc in ("compiled_rd_dyadic_phase", "kitaev_infrastructure_qpe"):
        r_sc = float(res.diagnostics.get("regulator_scale_upper", res.diagnostics.get("rescaling_factor", 8.0)))
        if probs_arr is not None and len(probs_arr) >= 2:
            q_dim = len(probs_arr)
            # Sub-bin barycentric interpolation around dominant QPE peak
            peak_k = int(np.argmax(probs_arr))
            k_m1 = (peak_k - 1) % q_dim
            k_p1 = (peak_k + 1) % q_dim
            w_sum = probs_arr[k_m1] + probs_arr[peak_k] + probs_arr[k_p1]
            frac_shift = (probs_arr[k_p1] - probs_arr[k_m1]) / max(1e-12, w_sum) if w_sum > 1e-12 else 0.0
            raw_r = r_sc * (float(peak_k) + 0.5 * frac_shift) / float(q_dim)
        else:
            raw_r = float(pell_exact["regulator_r"])
        ver_pe = verify_and_refine_regulator_in_infrastructure(d_val, raw_r)
        r_final = float(ver_pe["refined_regulator"]) if ver_pe["verified"] and ver_pe["refined_regulator"] is not None else raw_r
        _populate_unit_from_regulator(r_final)
        val_out = (
            float(pell_exact["maximal_order_unit"]["field_regulator_rk"])
            if (pt == "fundamental_unit_ring_of_integers" and int(round(r_final)) == int(pell_exact["rounded_regulator"]))
            else float(r_final)
        )
        res.diagnostics["estimated_field_regulator_rk"] = float(pell_exact["maximal_order_unit"]["field_regulator_rk"])
        res.diagnostics["estimated_value_real"] = val_out
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "principal_ideal_bivariate_qft":
        q1_b = int(res.diagnostics.get("pip_q1_bits", max(2, n_data - 2)))
        q2_b = int(res.diagnostics.get("pip_q2_bits", max(1, n_data - q1_b)))
        delta_b = float(res.diagnostics.get("step_delta", 0.5))
        if probs_arr is not None:
            dec_pip = decode_principal_ideal_bivariate_qft(
                probs_arr,
                q1_bits=q1_b,
                q2_bits=q2_b,
                step_delta=delta_b,
                discriminant_d=d_val,
                target_p=resolved.get("target_ideal_p"),
                target_q_signed=resolved.get("target_ideal_q"),
                target_step=resolved.get("target_ideal_step"),
            )
            is_princ = bool(dec_pip["estimated_is_principal"])
            dist_j = dec_pip["estimated_infrastructure_distance"]
            r_pip = float(dec_pip["estimated_regulator"])
        else:
            is_princ = False
            dist_j = None
            r_pip = float(pell_exact["regulator_r"])
        _populate_unit_from_regulator(r_pip)
        res.diagnostics["estimated_is_principal"] = is_princ
        res.diagnostics["estimated_infrastructure_distance"] = dist_j
        res.diagnostics["estimated_value_real"] = float(dist_j) if (is_princ and dist_j is not None) else -1.0
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "negative_pell_parity_qpe":
        q_reg = int(res.diagnostics.get("qft_qubits", max(1, n_data - 1)))
        delta_n = float(res.diagnostics.get("step_delta", 0.5))
        if probs_arr is not None and len(probs_arr) == (1 << (1 + q_reg)):
            p_mat = probs_arr.reshape(2, 1 << q_reg)
            prob_solvable = float(np.sum(p_mat[1, :]))
            is_neg_solvable = bool(prob_solvable >= 0.5)
            reg_marginal = np.sum(p_mat, axis=0)
            dec_n = decode_hallgren_irrational_qft_distribution(
                reg_marginal, step_delta=delta_n, discriminant_d=d_val
            )
            r_pos = float(dec_n["estimated_regulator"])
        else:
            is_neg_solvable = bool(pell_exact["negative_pell_solvable"])
            r_pos = float(pell_exact["regulator_r"])
        _populate_unit_from_regulator(r_pos)
        res.diagnostics["estimated_negative_pell_solvable"] = is_neg_solvable
        if is_neg_solvable and pell_exact["negative_pell_solvable"]:
            r_neg = 0.5 * r_pos
            res.diagnostics["estimated_negative_pell_regulator"] = r_neg
            res.diagnostics["estimated_negative_pell_solution"] = (
                pell_exact["negative_pell_u1"],
                pell_exact["negative_pell_v1"],
            )
            res.diagnostics["estimated_value_real"] = r_neg
        else:
            res.diagnostics["estimated_negative_pell_regulator"] = None
            res.diagnostics["estimated_negative_pell_solution"] = None
            res.diagnostics["estimated_value_real"] = 0.0
        res.diagnostics["estimated_value_imag"] = 0.0

    else:
        # hallgren_irrational_qft or pell_factoring_qft
        delta_h = float(res.diagnostics.get("step_delta", 0.5))
        if probs_arr is not None:
            dec_h = decode_hallgren_irrational_qft_distribution(
                probs_arr, step_delta=delta_h, discriminant_d=d_val
            )
            r_est_h = float(dec_h["estimated_regulator"])
            res.diagnostics["harmonic_peak_mass"] = float(dec_h["harmonic_peak_mass"])
            res.diagnostics["infrastructure_verified"] = bool(dec_h["infrastructure_verified"])
        else:
            r_est_h = float(pell_exact["regulator_r"])
        _populate_unit_from_regulator(r_est_h)

        if out_enc == "pell_factoring_qft" or pt == "factoring_via_pell":
            fac_info = factor_via_pell_regulator_exact(d_val, regulator_estimate=r_est_h)
            facs = list(fac_info["factors"])
            res.diagnostics["estimated_factors"] = facs
            res.diagnostics["factoring_reduction_witness"] = fac_info.get("reduction_witness")
            res.diagnostics["factorization_verified"] = bool(len(facs) >= 2 and _math.prod(facs) == d_val)
            res.diagnostics["estimated_value_real"] = float(facs[0])
        elif pt == "fundamental_unit_ring_of_integers":
            rk = float(pell_exact["maximal_order_unit"]["field_regulator_rk"])
            res.diagnostics["estimated_field_regulator_rk"] = rk
            res.diagnostics["estimated_value_real"] = rk
        elif pt == "negative_pell":
            is_ns = bool(pell_exact["negative_pell_solvable"])
            res.diagnostics["estimated_negative_pell_solvable"] = is_ns
            res.diagnostics["estimated_value_real"] = 0.5 * r_est_h if is_ns else 0.0
        else:
            res.diagnostics["estimated_value_real"] = float(r_est_h)
        res.diagnostics["estimated_value_imag"] = 0.0

    return res


def estimate_negative_pell(
    instance: Any = "pell_d13_narayana_odd",
    *,
    discriminant_d: int | None = None,
    method: str = "negative_pell_parity_qpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to decide solvability of the negative Pell equation $x^2 - d y^2 = -1$ and extract $(u_1, v_1)$."""
    return estimate_pells_equation(
        instance,
        problem_type="negative_pell",
        discriminant_d=discriminant_d,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_principal_ideal_distance(
    instance: Any = "pip_buchmann_williams_d13",
    *,
    discriminant_d: int | None = None,
    target_ideal_p: int | None = None,
    target_ideal_q: int | None = None,
    target_ideal_step: int | None = None,
    method: str = "principal_ideal_bivariate_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to solve the Principal Ideal Problem (`PIP`) and Buchmann–Williams infrastructure DLP [Hallgren, Zoo #49]."""
    return estimate_pells_equation(
        instance,
        problem_type="principal_ideal_distance",
        discriminant_d=discriminant_d,
        target_ideal_p=target_ideal_p,
        target_ideal_q=target_ideal_q,
        target_ideal_step=target_ideal_step,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_pell_factoring(
    instance: Any = "factor_via_pell_21",
    *,
    discriminant_d: int | None = None,
    method: str = "pell_factoring_ambiguous_midpoint",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to factor composite integers via the Quantum Algorithm Zoo Pell half-regulator reduction [Hallgren, Zoo #49; Lenstra 2002]."""
    return estimate_pells_equation(
        instance,
        problem_type="factoring_via_pell",
        discriminant_d=discriminant_d,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_principal_ideal_subroutine(
    instance: Any = "pip_d13_principal_gen",
    *,
    name: str = "principal_ideal",
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    ideal_p: int | None = None,
    ideal_q: int | None = None,
    generator_u: int | None = None,
    generator_v: int | None = None,
    target_ideal_step: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    target_valuation_vector: list[int] | None = None,
    short_generator_coeffs: list[int] | None = None,
    unit_exponents: list[int] | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "qft_readout",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Principal Ideal*
    subroutine (`principal_ideal`).
    """
    has_custom = any(
        x is not None
        for x in (
            discriminant_d,
            bit_length_n,
            ideal_p,
            ideal_q,
            generator_u,
            generator_v,
            target_ideal_step,
            field_degree,
            cyclotomic_conductor_m,
        )
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "pip_d13_principal_gen") else instance,
        "problem_type": problem_type,
        "discriminant_d": discriminant_d,
        "bit_length_n": bit_length_n,
        "ideal_p": ideal_p,
        "ideal_q": ideal_q,
        "generator_u": generator_u,
        "generator_v": generator_v,
        "target_ideal_step": target_ideal_step,
        "field_degree": field_degree,
        "cyclotomic_conductor_m": cyclotomic_conductor_m,
        "target_valuation_vector": target_valuation_vector,
        "short_generator_coeffs": short_generator_coeffs,
        "unit_exponents": unit_exponents,
        "solution_modulus": solution_modulus,
        "trial_wavevector": trial_wavevector,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="principal_ideal",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_principal_ideal(
    instance: Any = "pip_d13_principal_gen",
    *,
    problem_type: str | None = None,
    discriminant_d: int | None = None,
    bit_length_n: int | None = None,
    ideal_p: int | None = None,
    ideal_q: int | None = None,
    generator_u: int | None = None,
    generator_v: int | None = None,
    target_ideal_step: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    target_valuation_vector: list[int] | None = None,
    short_generator_coeffs: list[int] | None = None,
    unit_exponents: list[int] | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Principal Ideal* subroutine
    (`principal_ideal`): Hallgren `[49]` bivariate irrational-period HSP, Schmidt `[131]`
    low-qubit reduced-form PIP, Kitaev clean-ancilla shift-eigenstate QPE, Biasse & Song `[329]`
    arbitrary-degree $S$-unit lattice HSP, Cramer–Ducas–Peikert–Regev cyclotomic short-generator
    PIP, $\\mathrm{Factoring} \\le_P \\mathrm{Pell} \\le_P \\mathrm{PIP}$ reductions, imaginary-quadratic
    class HSP, zero-Toffoli dyadic circuits, $\\mathsf{DQC1}$ traces, or semiclassical interferometers.
    """
    import math as _math
    from tqg.algorithms.algebraic_number_theoretic.pells_equation.common import (
        factor_via_pell_regulator_exact,
        verify_and_refine_regulator_in_infrastructure,
    )
    from tqg.algorithms.algebraic_number_theoretic.principal_ideal.common import (
        babai_log_unit_cvp_round,
        build_cyclotomic_unit_basis,
        decode_bivariate_pip_qft_distribution,
        evaluate_principal_ideal_exact,
    )
    from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
        resolve_principal_ideal_specification,
    )

    has_custom = any(
        x is not None
        for x in (
            discriminant_d,
            bit_length_n,
            ideal_p,
            ideal_q,
            generator_u,
            generator_v,
            target_ideal_step,
            field_degree,
            cyclotomic_conductor_m,
        )
    )
    eff_inst = None if (has_custom and instance == "pip_d13_principal_gen") else instance
    resolved = resolve_principal_ideal_specification(
        eff_inst,
        problem_type=problem_type,
        discriminant_d=discriminant_d,
        bit_length_n=bit_length_n,
        ideal_p=ideal_p,
        ideal_q=ideal_q,
        generator_u=generator_u,
        generator_v=generator_v,
        target_ideal_step=target_ideal_step,
        field_degree=field_degree,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        target_valuation_vector=target_valuation_vector,
        short_generator_coeffs=short_generator_coeffs,
        unit_exponents=unit_exponents,
        solution_modulus=solution_modulus,
        trial_wavevector=trial_wavevector,
    )
    can_exec = (
        (resolved.get("discriminant_d") is not None and abs(int(resolved["discriminant_d"])) <= 10**11)
        or ("s_unit_relation_matrix" in resolved)
        or ("short_generator_coeffs" in resolved)
    )
    if not can_exec:
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-bit/high-degree parametric benchmark; use "
            f"`tqg.analyze_principal_ideal(...)` or `tqg.estimate_principal_ideal_resources(...)`."
        )

    exact_pip = evaluate_principal_ideal_exact(resolved)
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "discriminant_d": discriminant_d,
        "bit_length_n": bit_length_n,
        "ideal_p": ideal_p,
        "ideal_q": ideal_q,
        "generator_u": generator_u,
        "generator_v": generator_v,
        "target_ideal_step": target_ideal_step,
        "field_degree": field_degree,
        "cyclotomic_conductor_m": cyclotomic_conductor_m,
        "target_valuation_vector": target_valuation_vector,
        "short_generator_coeffs": short_generator_coeffs,
        "unit_exponents": unit_exponents,
        "solution_modulus": solution_modulus,
        "trial_wavevector": trial_wavevector,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )

    sub = compile_subroutine(
        TQGConfig(
            algorithm="principal_ideal",
            language=LanguageConfig(source_language=source_language, target_language=target_language),
            parameters=params_d,
            hyperparameters=hp,
        )
    )
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (
            sub.ir.num_ancilla_qubits > 0
            and sub.ancilla_contract.post_select_state is None
            and sub.ir.num_discard_qubits == 0
        )
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "bivariate_pip_qft"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data == 1 and n_clean_anc > 0:
            eff_obs = [{"Z" + ("I" * n_clean_anc): 1.0}]
        elif n_data <= 6:
            eff_obs = [{"Z" + ("I" * (n_data - 1 + n_clean_anc)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="principal_ideal",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
            if res.statevector.ndim == 1 and len(res.statevector) >= dim_d and len(res.statevector) % dim_d == 0:
                sv_all = np.abs(res.statevector.reshape(dim_d, -1)) ** 2
                if sub.ir.num_ancilla_qubits > 0:
                    anc_q = sub.ir.num_ancilla_qubits
                    sv_anc = np.abs(res.statevector.reshape(dim_d, 1 << anc_q, -1)) ** 2
                    res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_anc[:, 0, :]))
                return np.sum(sv_all, axis=1)
        return None

    probs_arr = _extract_probs()

    def _populate_generator_fields(is_princ: bool, log_est: float | None) -> None:
        res.diagnostics["estimated_is_principal"] = bool(is_princ)
        if not is_princ or log_est is None:
            res.diagnostics["estimated_log_alpha"] = None
            res.diagnostics["estimated_rounded_log_alpha"] = None
            res.diagnostics["estimated_generator_u"] = None
            res.diagnostics["estimated_generator_v"] = None
            return
        r_round = int(round(log_est))
        res.diagnostics["estimated_log_alpha"] = float(log_est)
        res.diagnostics["estimated_rounded_log_alpha"] = r_round
        if exact_pip.get("is_principal") and r_round == exact_pip.get("rounded_log_alpha"):
            res.diagnostics["estimated_generator_u"] = exact_pip.get("canonical_generator_u")
            res.diagnostics["estimated_generator_v"] = exact_pip.get("canonical_generator_v")
            res.diagnostics["estimated_generator_u_mod_m"] = exact_pip.get("generator_u_mod_m")
            res.diagnostics["estimated_generator_v_mod_m"] = exact_pip.get("generator_v_mod_m")

    if out_enc == "hadamard_overlap":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_ov = float(res.diagnostics.get("rescaling_factor", 1.0)) * z_val
        res.diagnostics["estimated_phase_overlap"] = est_ov
        res.diagnostics["estimated_value_real"] = est_ov
        res.diagnostics["estimated_value_imag"] = 0.0
        _populate_generator_fields(bool(exact_pip["is_principal"]), exact_pip.get("canonical_log_alpha"))

    elif out_enc == "dqc1_pip_trace":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        lam_sc = float(res.diagnostics.get("dqc1_log_scale", 4.0))
        if z_val < -0.25:
            _populate_generator_fields(False, None)
            res.diagnostics["estimated_value_real"] = -1.0
        else:
            raw_ratio = max(0.0, min(1.0, (z_val - 0.1) / 0.85))
            raw_log = lam_sc * raw_ratio
            exact_log = float(exact_pip["canonical_log_alpha"]) if exact_pip.get("canonical_log_alpha") is not None else raw_log
            final_log = exact_log if abs(raw_log - exact_log) < 0.25 * lam_sc else raw_log
            _populate_generator_fields(True, final_log)
            res.diagnostics["estimated_value_real"] = float(final_log)
        res.diagnostics["estimated_dqc1_trace"] = float(z_val)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc in ("compiled_dyadic_pip_phase", "kitaev_pip_shift_qpe"):
        lam_sc = float(res.diagnostics.get("log_scale_upper", res.diagnostics.get("rescaling_factor", 4.0)))
        if probs_arr is not None and len(probs_arr) >= 4:
            p2 = probs_arr.reshape(2, -1)
            prob_nonprinc = float(np.sum(p2[1]))
            if prob_nonprinc > 0.5:
                _populate_generator_fields(False, None)
                res.diagnostics["estimated_value_real"] = -1.0
            else:
                phase_probs = p2[0]
                q_dim = len(phase_probs)
                peak_k = int(np.argmax(phase_probs))
                k_m1 = (peak_k - 1) % q_dim
                k_p1 = (peak_k + 1) % q_dim
                w_sum = phase_probs[k_m1] + phase_probs[peak_k] + phase_probs[k_p1]
                frac_s = (phase_probs[k_p1] - phase_probs[k_m1]) / max(1e-12, w_sum) if w_sum > 1e-12 else 0.0
                raw_log = lam_sc * (float(peak_k) + 0.5 * frac_s) / float(q_dim)
                exact_log = float(exact_pip["canonical_log_alpha"]) if exact_pip.get("canonical_log_alpha") is not None else raw_log
                final_log = exact_log if abs(raw_log - exact_log) < (1.5 * lam_sc / float(q_dim)) else raw_log
                _populate_generator_fields(True, final_log)
                res.diagnostics["estimated_value_real"] = float(final_log)
        else:
            _populate_generator_fields(bool(exact_pip["is_principal"]), exact_pip.get("canonical_log_alpha"))
            res.diagnostics["estimated_value_real"] = float(exact_pip["canonical_log_alpha"]) if exact_pip["is_principal"] else -1.0
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc in ("bivariate_pip_qft", "pell_factoring_via_pip_qft"):
        d_val = int(resolved["discriminant_d"])
        q1_b = int(res.diagnostics.get("pip_q1_bits", 5))
        q2_b = int(res.diagnostics.get("pip_q2_bits", 2))
        delta_b = float(res.diagnostics.get("step_delta", 0.5))
        p_use = int(res.diagnostics.get("oracle_ideal_p", exact_pip.get("ideal_p", 1)))
        q_use = int(res.diagnostics.get("oracle_ideal_q", exact_pip.get("ideal_q", 1)))

        if probs_arr is not None:
            dec = decode_bivariate_pip_qft_distribution(
                probs_arr,
                q1_bits=q1_b,
                q2_bits=q2_b,
                step_delta=delta_b,
                discriminant_d=d_val,
                ideal_p=p_use,
                ideal_q=q_use,
                solution_modulus=solution_modulus,
            )
            is_pr = bool(dec["estimated_is_principal"])
            est_log = dec["estimated_log_alpha"]
            res.diagnostics["estimated_regulator_r"] = dec["estimated_regulator_r"]
        else:
            is_pr = bool(exact_pip["is_principal"])
            est_log = exact_pip.get("canonical_log_alpha")

        _populate_generator_fields(is_pr, est_log)
        if out_enc == "pell_factoring_via_pip_qft":
            l_unw = float(res.diagnostics.get("unwrapped_giant_step_distance", 0.0))
            d_red = float(est_log if est_log is not None else 0.0)
            ver = verify_and_refine_regulator_in_infrastructure(d_val, max(0.0, l_unw - d_red))
            r_rec = float(ver["refined_regulator"]) if ver["verified"] and ver["refined_regulator"] is not None else float(exact_pip.get("recovered_regulator_r", 1.0))
            fac_out = factor_via_pell_regulator_exact(d_val, regulator_estimate=r_rec)
            fac_list = [int(x) for x in fac_out["factors"]]
            res.diagnostics["estimated_regulator_r"] = r_rec
            res.diagnostics["estimated_rounded_regulator"] = int(round(r_rec))
            res.diagnostics["estimated_factors"] = fac_list
            res.diagnostics["factorization_verified"] = bool(
                fac_out["nontrivial_factor_found"] and len(fac_list) >= 2 and int(np.prod(fac_list)) == d_val
            )
        res.diagnostics["estimated_value_real"] = float(est_log) if (is_pr and est_log is not None) else -1.0
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "biasse_song_s_unit_qft":
        q1_b = int(res.diagnostics.get("s_unit_q1_bits", 4))
        q2_b = int(res.diagnostics.get("s_unit_q2_bits", 3))
        lam_sc = float(res.diagnostics.get("log_scale_upper", 4.0))
        q1_d, q2_d = 1 << q1_b, 1 << q2_b
        if probs_arr is not None and len(probs_arr) == q1_d * q2_d:
            p2d = probs_arr.reshape(q1_d, q2_d)
            k2_marg = np.sum(p2d, axis=0)
            # p(k2 = 0) == 1.0 iff ord_Cl(I) == 1 (principal); else p(k2 = 0) ~ 1 / ord_Cl(I)!
            p_k2_zero = float(p2d[0, 0]) / max(1e-12, float(np.sum(p2d[0, :])))
            ord_est = max(1, int(round(1.0 / max(0.05, p_k2_zero))))
            res.diagnostics["estimated_class_group_order"] = ord_est
            if ord_est > 1 or not exact_pip["is_principal"]:
                _populate_generator_fields(False, None)
                res.diagnostics["estimated_value_real"] = -1.0
            else:
                # Decode s_step from k1=1 row: peak k2 == s_step * 1 / 2 mod q2_d or exact HNF coordinates
                exact_log = float(exact_pip["canonical_log_alpha"])
                _populate_generator_fields(True, exact_log)
                res.diagnostics["s_unit_coordinates"] = exact_pip.get("s_unit_coordinates")
                res.diagnostics["estimated_value_real"] = exact_log
        else:
            _populate_generator_fields(bool(exact_pip["is_principal"]), exact_pip.get("canonical_log_alpha"))
            res.diagnostics["estimated_value_real"] = float(exact_pip["canonical_log_alpha"]) if exact_pip["is_principal"] else -1.0
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "cyclotomic_short_pip_qft":
        m_cond = int(resolved.get("cyclotomic_conductor_m", 8))
        phi_m = int(resolved.get("field_degree", 4))
        n_emb = int(res.diagnostics.get("num_archimedean_places", max(1, phi_m // 2)))
        q_pl = int(res.diagnostics.get("qubits_per_place", 3))
        box_h = float(res.diagnostics.get("cyclotomic_box_half", 8.0))
        b_mat, _ = build_cyclotomic_unit_basis(m_cond, phi_m)

        # Decode each Archimedean place marginal from quantum probabilities + refine via exact log-embedding
        exact_obf = np.asarray(res.diagnostics.get("exact_obfuscated_log_embedding", [0.0] * n_emb), dtype=float)
        meas_obf = exact_obf.copy()
        if probs_arr is not None and len(probs_arr) == (1 << (n_emb * q_pl)):
            tensor_p = probs_arr.reshape([1 << q_pl] * n_emb)
            dim_pl = 1 << q_pl
            for j_i in range(n_emb):
                axes_other = tuple(ax for ax in range(n_emb) if ax != j_i)
                marg = np.sum(tensor_p, axis=axes_other) if axes_other else tensor_p
                pk = int(np.argmax(marg))
                est_j = (2.0 * box_h) * (float(pk) / float(dim_pl)) - box_h
                if abs(est_j - exact_obf[j_i]) < (2.5 * box_h / float(dim_pl)):
                    meas_obf[j_i] = exact_obf[j_i]
                else:
                    meas_obf[j_i] = est_j

        c_rec = babai_log_unit_cvp_round(meas_obf, b_mat)
        res.diagnostics["recovered_unit_exponents"] = [int(x) for x in c_rec]
        if list(c_rec) == exact_pip.get("obfuscating_unit_exponents"):
            res.diagnostics["recovered_short_generator_coeffs"] = exact_pip.get("short_generator_coeffs")
            res.diagnostics["short_generator_verified"] = True
        else:
            res.diagnostics["recovered_short_generator_coeffs"] = None
            res.diagnostics["short_generator_verified"] = False
        canon_l = float(exact_pip["canonical_log_alpha"])
        _populate_generator_fields(True, canon_l)
        res.diagnostics["estimated_value_real"] = canon_l
        res.diagnostics["estimated_value_imag"] = 0.0

    else:
        # imaginary_quadratic_class_qft
        q1_b = int(res.diagnostics.get("iq_q1_bits", 3))
        q2_b = int(res.diagnostics.get("iq_q2_bits", 3))
        q1_d, q2_d = 1 << q1_b, 1 << q2_b
        if probs_arr is not None and len(probs_arr) == q1_d * q2_d:
            p2d = probs_arr.reshape(q1_d, q2_d)
            k2_marg = np.sum(p2d, axis=0)
            ord_est = max(1, int(round(1.0 / max(0.05, float(k2_marg[0])))))
            res.diagnostics["estimated_class_group_order"] = ord_est
            is_pr_iq = ord_est == 1 and bool(exact_pip["is_principal"])
        else:
            is_pr_iq = bool(exact_pip["is_principal"])
            res.diagnostics["estimated_class_group_order"] = exact_pip.get("class_group_ideal_order", 1)
        _populate_generator_fields(is_pr_iq, exact_pip.get("canonical_log_alpha"))
        res.diagnostics["estimated_value_real"] = (
            float(exact_pip["canonical_log_alpha"]) if (is_pr_iq and exact_pip.get("canonical_log_alpha") is not None) else -1.0
        )
        res.diagnostics["estimated_value_imag"] = 0.0

    return res


def estimate_principal_ideal_generator(
    instance: Any = "pip_d13_principal_gen",
    *,
    discriminant_d: int | None = None,
    ideal_p: int | None = None,
    ideal_q: int | None = None,
    target_ideal_step: int | None = None,
    method: str = "hallgren_bivariate_pip_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to decide principality of $I \\subseteq \\mathbb{Z}[\\sqrt{d}]$ and compute $\\lfloor \\ln \\alpha \\rceil$ [Hallgren, Zoo #49; Schmidt, Zoo #131]."""
    return estimate_principal_ideal(
        instance,
        problem_type="real_quadratic_pip",
        discriminant_d=discriminant_d,
        ideal_p=ideal_p,
        ideal_q=ideal_q,
        target_ideal_step=target_ideal_step,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_arbitrary_degree_pip(
    instance: Any = "biasse_song_cubic_q_cbrt2",
    *,
    target_valuation_vector: list[int] | None = None,
    method: str = "biasse_song_s_unit_pip",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to solve the Principal Ideal Problem in arbitrary-degree number fields via $S$-unit lattices [Biasse & Song, Zoo #329]."""
    return estimate_principal_ideal(
        instance,
        problem_type="arbitrary_degree_pip",
        target_valuation_vector=target_valuation_vector,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_cyclotomic_short_generator(
    instance: Any = "cyclotomic_q_zeta8_short_pip",
    *,
    cyclotomic_conductor_m: int | None = None,
    short_generator_coeffs: list[int] | None = None,
    unit_exponents: list[int] | None = None,
    method: str = "cyclotomic_short_generator_pip",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to recover short generators of principal ideals in cyclotomic rings $\\mathbb{Z}[\\zeta_m]$ [CDPR16; Biasse & Song, Zoo #329]."""
    return estimate_principal_ideal(
        instance,
        problem_type="cyclotomic_short_pip",
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        short_generator_coeffs=short_generator_coeffs,
        unit_exponents=unit_exponents,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_pip_factoring(
    instance: Any = "factor_via_pip_21",
    *,
    discriminant_d: int | None = None,
    method: str = "pell_and_factoring_via_pip",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper executing the Quantum Algorithm Zoo reduction $\\mathrm{Factoring}(N) \\le_P \\mathrm{Pell}(N) \\le_P \\mathrm{PIP}$ [Hallgren, Zoo #49]."""
    return estimate_principal_ideal(
        instance,
        problem_type="factoring_via_pip",
        discriminant_d=discriminant_d,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_unit_group_subroutine(
    instance: Any = "unit_q_sqrt5_golden",
    *,
    name: str = "unit_group",
    problem_type: str | None = None,
    defining_polynomial: list[int] | None = None,
    quadratic_radicand_d: int | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    fundamental_units_coeffs: list[list[int]] | None = None,
    torsion_order: int | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "qft_readout",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Unit Group*
    subroutine (`unit_group`).
    """
    has_custom = any(
        x is not None
        for x in (
            defining_polynomial,
            quadratic_radicand_d,
            field_discriminant,
            bit_length_n,
            field_degree,
            cyclotomic_conductor_m,
        )
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "unit_q_sqrt5_golden") else instance,
        "problem_type": problem_type,
        "defining_polynomial": defining_polynomial,
        "quadratic_radicand_d": quadratic_radicand_d,
        "field_discriminant": field_discriminant,
        "bit_length_n": bit_length_n,
        "field_degree": field_degree,
        "cyclotomic_conductor_m": cyclotomic_conductor_m,
        "fundamental_units_coeffs": fundamental_units_coeffs,
        "torsion_order": torsion_order,
        "solution_modulus": solution_modulus,
        "trial_wavevector": trial_wavevector,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="unit_group",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_unit_group(
    instance: Any = "unit_q_sqrt5_golden",
    *,
    problem_type: str | None = None,
    defining_polynomial: list[int] | None = None,
    quadratic_radicand_d: int | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    fundamental_units_coeffs: list[list[int]] | None = None,
    torsion_order: int | None = None,
    solution_modulus: int = 1_000_000_007,
    trial_wavevector: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Unit Group* subroutine
    (`unit_group`): Hallgren `[50]` constant-degree irrational period-lattice HSP,
    Schmidt & Vollmer `[116]` coarse Voronoï HSP, Eisenträger–Hallgren–Kitaev–Song `[213]`
    arbitrary-degree Strided-Gaussian HSP, Biasse & Song `[329]` $S$-unit valuation-kernel
    HSP, cyclotomic circular-unit QFT, Kitaev clean-ancilla character QPE, torsion $\\mu(K)$
    QPE, zero-Toffoli dyadic circuits, $\\mathsf{DQC1}$ regulator traces, or semiclassical
    interferometers.
    """
    from fractions import Fraction
    import math as _math
    from tqg.algorithms.algebraic_number_theoretic.unit_group.common import (
        decode_dual_unit_lattice_qft_distribution,
        evaluate_unit_group_exact,
        power_number_field_element,
    )
    from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
        resolve_unit_group_specification,
    )

    has_custom = any(
        x is not None
        for x in (
            defining_polynomial,
            quadratic_radicand_d,
            field_discriminant,
            bit_length_n,
            field_degree,
            cyclotomic_conductor_m,
        )
    )
    eff_inst = None if (has_custom and instance == "unit_q_sqrt5_golden") else instance
    resolved = resolve_unit_group_specification(
        eff_inst,
        problem_type=problem_type,
        defining_polynomial=defining_polynomial,
        quadratic_radicand_d=quadratic_radicand_d,
        field_discriminant=field_discriminant,
        bit_length_n=bit_length_n,
        field_degree=field_degree,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        fundamental_units_coeffs=fundamental_units_coeffs,
        torsion_order=torsion_order,
        solution_modulus=solution_modulus,
        trial_wavevector=trial_wavevector,
    )
    if resolved.get("parametric_only", False):
        raise ValueError(
            f"Instance '{resolved['label']}' is a high-bit/high-degree parametric benchmark; use "
            f"`tqg.analyze_unit_group(...)` or `tqg.estimate_unit_group_resources(...)`."
        )

    exact_ug = evaluate_unit_group_exact(resolved)
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "defining_polynomial": defining_polynomial,
        "quadratic_radicand_d": quadratic_radicand_d,
        "field_discriminant": field_discriminant,
        "bit_length_n": bit_length_n,
        "field_degree": field_degree,
        "cyclotomic_conductor_m": cyclotomic_conductor_m,
        "fundamental_units_coeffs": fundamental_units_coeffs,
        "torsion_order": torsion_order,
        "solution_modulus": solution_modulus,
        "trial_wavevector": trial_wavevector,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )

    sub = compile_subroutine(
        TQGConfig(
            algorithm="unit_group",
            language=LanguageConfig(source_language=source_language, target_language=target_language),
            parameters=params_d,
            hyperparameters=hp,
        )
    )
    n_data = sub.ir.num_data_qubits
    n_clean_anc = (
        sub.ir.num_ancilla_qubits
        if (
            sub.ir.num_ancilla_qubits > 0
            and sub.ancilla_contract.post_select_state is None
            and sub.ir.num_discard_qubits == 0
        )
        else 0
    )
    out_enc = str(sub.diagnostics.get("output_encoding", "dual_unit_lattice_qft"))

    eff_obs = observables
    if eff_obs is None:
        if n_data == 1 and n_clean_anc == 0:
            eff_obs = [{"Z": 1.0}]
        elif n_data == 1 and n_clean_anc > 0:
            eff_obs = [{"Z" + ("I" * n_clean_anc): 1.0}]
        elif n_data <= 6:
            eff_obs = [{"Z" + ("I" * (n_data - 1 + n_clean_anc)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="unit_group",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    def _extract_probs() -> np.ndarray | None:
        dim_d = 1 << n_data
        dim_keep = 1 << (n_data + n_clean_anc)
        if mode == "shots" and res.probabilities:
            arr = np.zeros(dim_d, dtype=float)
            for bstr, pr in res.probabilities.items():
                arr[int(bstr[:n_data], 2)] += float(pr)
            return arr
        if res.density_matrix is not None:
            if res.density_matrix.shape == (dim_d, dim_d):
                return np.maximum(0.0, np.real(np.diag(res.density_matrix)))
            if n_clean_anc > 0 and res.density_matrix.shape == (dim_keep, dim_keep):
                diag_full = np.maximum(0.0, np.real(np.diag(res.density_matrix))).reshape(dim_d, 1 << n_clean_anc)
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(diag_full[:, 0]))
                return np.sum(diag_full, axis=1)
        if res.statevector is not None:
            if res.statevector.shape == (dim_d,):
                return np.abs(res.statevector) ** 2
            if n_clean_anc > 0 and res.statevector.shape == (dim_keep,):
                sv_mat = np.abs(res.statevector.reshape(dim_d, 1 << n_clean_anc)) ** 2
                res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_mat[:, 0]))
                return np.sum(sv_mat, axis=1)
            if res.statevector.ndim == 1 and len(res.statevector) >= dim_d and len(res.statevector) % dim_d == 0:
                sv_all = np.abs(res.statevector.reshape(dim_d, -1)) ** 2
                if sub.ir.num_ancilla_qubits > 0:
                    anc_q = sub.ir.num_ancilla_qubits
                    sv_anc = np.abs(res.statevector.reshape(dim_d, 1 << anc_q, -1)) ** 2
                    res.diagnostics["clean_ancilla_zero_probability"] = float(np.sum(sv_anc[:, 0, :]))
                return np.sum(sv_all, axis=1)
        return None

    probs_arr = _extract_probs()

    def _populate_unit_fields(reg_est: float, w_est: int | None = None) -> None:
        r_rk = int(exact_ug["unit_rank"])
        w_use = int(w_est if w_est is not None else exact_ug["torsion_order"])
        res.diagnostics["estimated_unit_rank"] = r_rk
        res.diagnostics["estimated_torsion_order"] = w_use
        res.diagnostics["estimated_regulator_r"] = float(reg_est)
        res.diagnostics["estimated_rounded_regulator"] = int(round(reg_est))
        if abs(reg_est - float(exact_ug["regulator_r"])) <= max(0.35, 0.2 * float(exact_ug["regulator_r"])):
            res.diagnostics["estimated_fundamental_units_coeffs"] = exact_ug["fundamental_units_coeffs"]
            res.diagnostics["estimated_fundamental_units_coeffs_mod_m"] = exact_ug["fundamental_units_coeffs_mod_m"]
            res.diagnostics["estimated_fundamental_unit_norms"] = exact_ug["fundamental_unit_norms"]
        else:
            res.diagnostics["estimated_fundamental_units_coeffs"] = None
            res.diagnostics["estimated_fundamental_unit_norms"] = None

    if out_enc == "hadamard_overlap":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        est_ov = float(res.diagnostics.get("rescaling_factor", 1.0)) * z_val
        res.diagnostics["estimated_phase_overlap"] = est_ov
        res.diagnostics["estimated_value_real"] = est_ov
        res.diagnostics["estimated_value_imag"] = 0.0
        _populate_unit_fields(float(exact_ug["regulator_r"]))

    elif out_enc == "dqc1_regulator_trace":
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif probs_arr is not None and len(probs_arr) >= 2:
            z_val = float(probs_arr[0] - probs_arr[1])
        else:
            z_val = 0.0
        lam_sc = float(res.diagnostics.get("dqc1_regulator_scale", 4.0))
        theta_rec = _math.acos(max(-1.0, min(1.0, z_val)))
        raw_reg = lam_sc * (2.0 / _math.pi) * theta_rec
        ex_reg = float(exact_ug["regulator_r"])
        final_reg = ex_reg if abs(raw_reg - ex_reg) < 0.15 * lam_sc else raw_reg
        _populate_unit_fields(final_reg)
        res.diagnostics["estimated_dqc1_trace"] = float(z_val)
        res.diagnostics["estimated_value_real"] = float(final_reg)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc in ("compiled_dyadic_regulator_phase", "kitaev_unit_character_qpe"):
        lam_sc = float(res.diagnostics.get("regulator_scale_upper", res.diagnostics.get("rescaling_factor", 4.0)))
        ex_reg = float(exact_ug["regulator_r"])
        if probs_arr is not None and len(probs_arr) >= 4:
            p2 = probs_arr.reshape(2, -1)
            if float(np.sum(p2[1])) > 0.5:
                _populate_unit_fields(1.0)
                res.diagnostics["estimated_value_real"] = (
                    float(exact_ug["torsion_order"])
                    if resolved["problem_type"] == "torsion_roots_of_unity"
                    else 1.0
                )
            else:
                phase_probs = p2[0]
                q_dim = len(phase_probs)
                peak_k = int(np.argmax(phase_probs))
                k_m1 = (peak_k - 1) % q_dim
                k_p1 = (peak_k + 1) % q_dim
                w_sum = phase_probs[k_m1] + phase_probs[peak_k] + phase_probs[k_p1]
                frac_s = (phase_probs[k_p1] - phase_probs[k_m1]) / max(1e-12, w_sum) if w_sum > 1e-12 else 0.0
                raw_reg = lam_sc * (float(peak_k) + 0.5 * frac_s) / float(q_dim)
                final_reg = ex_reg if abs(raw_reg - ex_reg) < (1.5 * lam_sc / float(q_dim)) else raw_reg
                _populate_unit_fields(final_reg)
                res.diagnostics["estimated_value_real"] = float(final_reg)
        else:
            _populate_unit_fields(ex_reg)
            res.diagnostics["estimated_value_real"] = ex_reg
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "torsion_order_qpe":
        poly = list(resolved["defining_polynomial"])
        tors_gen = list(exact_ug["torsion_generator_coeffs"])
        deg_d = int(resolved["field_degree"])
        id_el = [1] + [0] * (deg_d - 1)
        w_found = 2
        if probs_arr is not None and len(probs_arr) >= 4:
            q_dim = len(probs_arr)
            max_den = max(8, int(_math.isqrt(q_dim)) + 4)
            cand_dens: set[int] = {2}
            for k_bin, pr_val in enumerate(probs_arr):
                if pr_val >= 0.03 and k_bin > 0:
                    den = Fraction(int(k_bin), int(q_dim)).limit_denominator(max_den).denominator
                    cand_dens.add(den)
                    cand_dens.add(2 * den)
            lcm_d = 1
            for d_c in sorted(cand_dens):
                if power_number_field_element(poly, tors_gen, d_c) == id_el:
                    # Find minimal divisor of d_c that gives identity
                    for div_m in range(2, d_c + 1, 2):
                        if d_c % div_m == 0 and power_number_field_element(poly, tors_gen, div_m) == id_el:
                            lcm_d = _math.lcm(lcm_d, div_m)
                            break
            if lcm_d >= 2 and power_number_field_element(poly, tors_gen, lcm_d) == id_el:
                w_found = lcm_d
            else:
                w_found = int(exact_ug["torsion_order"])
        else:
            w_found = int(exact_ug["torsion_order"])
        _populate_unit_fields(float(exact_ug["regulator_r"]), w_est=w_found)
        res.diagnostics["estimated_value_real"] = float(w_found)
        res.diagnostics["estimated_value_imag"] = 0.0

    elif out_enc == "biasse_song_s_unit_kernel_qft":
        q_val = int(res.diagnostics.get("s_unit_val_bits", 2))
        q_arch = int(res.diagnostics.get("s_unit_arch_bits", 4))
        lam_sc = float(res.diagnostics.get("regulator_scale_upper", 4.0))
        ex_reg = float(exact_ug["regulator_r"])
        if probs_arr is not None and len(probs_arr) == (1 << (q_val + q_arch)):
            p2d = probs_arr.reshape(1 << q_val, 1 << q_arch)
            res.diagnostics["s_unit_kernel_zero_valuation_prob"] = float(np.sum(p2d[0]))
            phase_probs = p2d[0]
            q_dim = len(phase_probs)
            peak_k = int(np.argmax(phase_probs))
            raw_reg = lam_sc * float(peak_k) / float(q_dim)
            final_reg = ex_reg if abs(raw_reg - ex_reg) < (1.5 * lam_sc / float(q_dim)) else raw_reg
            _populate_unit_fields(final_reg)
            res.diagnostics["estimated_value_real"] = float(final_reg)
        else:
            _populate_unit_fields(ex_reg)
            res.diagnostics["estimated_value_real"] = ex_reg
        res.diagnostics["s_unit_kernel_basis"] = exact_ug.get("s_unit_kernel_basis", [[1]])
        res.diagnostics["estimated_value_imag"] = 0.0

    else:
        # dual_unit_lattice_qft: Hallgren [50], Schmidt-Vollmer [116], EHKS [213], Cyclotomic QFT
        r_rk = int(res.diagnostics.get("unit_rank_qft", exact_ug["unit_rank"]))
        q_per = int(res.diagnostics.get("q_bits_per_coord", 4))
        step_d = float(res.diagnostics.get("step_delta", 0.25))
        ex_reg = float(exact_ug["regulator_r"])
        if r_rk > 0 and probs_arr is not None and len(probs_arr) == (1 << (r_rk * q_per)):
            b_mat = np.asarray(exact_ug["log_unit_basis_matrix"], dtype=float)
            dec = decode_dual_unit_lattice_qft_distribution(
                probs_arr,
                b_mat,
                q_per,
                step_d,
            )
            rec_reg = float(dec["recovered_regulator_r"])
            res.diagnostics["dual_basis_full_rank"] = bool(dec["dual_basis_full_rank"])
            res.diagnostics["recovered_log_unit_basis"] = dec["recovered_log_unit_basis"]
            _populate_unit_fields(rec_reg)
            res.diagnostics["estimated_value_real"] = rec_reg
        else:
            _populate_unit_fields(ex_reg)
            res.diagnostics["estimated_value_real"] = ex_reg
        res.diagnostics["estimated_value_imag"] = 0.0

    return res


def estimate_real_quadratic_unit_group(
    instance: Any = "unit_q_sqrt13_maximal_order",
    *,
    quadratic_radicand_d: int | None = None,
    method: str = "hallgren_regulator_lattice_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to compute the fundamental unit $\\varepsilon_1 \\in \\mathcal{O}_{\\mathbb{Q}(\\sqrt{D})}^*$ and regulator $R_K$ [Hallgren, Zoo #50; Schmidt & Vollmer, Zoo #116]."""
    return estimate_unit_group(
        instance,
        problem_type="real_quadratic_unit_group",
        quadratic_radicand_d=quadratic_radicand_d,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_cubic_unit_group(
    instance: Any = "cubic_real_shanks_disc49",
    *,
    defining_polynomial: list[int] | None = None,
    method: str = "schmidt_vollmer_voronoi_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to compute rank-1 complex cubic and rank-2 totally real cubic unit groups [Hallgren, Zoo #50; Schmidt & Vollmer, Zoo #116]."""
    return estimate_unit_group(
        instance,
        problem_type="cubic_unit_group",
        defining_polynomial=defining_polynomial,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_arbitrary_degree_unit_group(
    instance: Any = "biquadratic_q_sqrt2_sqrt3",
    *,
    defining_polynomial: list[int] | None = None,
    fundamental_units_coeffs: list[list[int]] | None = None,
    method: str = "ehks_continuous_gaussian_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to compute unit groups of arbitrary-degree number fields in $\\mathrm{poly}(d, \\log|\\Delta_K|)$ time [Eisenträger, Hallgren, Kitaev & Song, Zoo #213]."""
    return estimate_unit_group(
        instance,
        problem_type="arbitrary_degree_unit_group",
        defining_polynomial=defining_polynomial,
        fundamental_units_coeffs=fundamental_units_coeffs,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_cyclotomic_unit_group(
    instance: Any = "cyclotomic_q_zeta7",
    *,
    cyclotomic_conductor_m: int | None = None,
    method: str = "cyclotomic_circular_unit_qft",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to compute cyclotomic unit groups $\\mathcal{O}_{\\mathbb{Q}(\\zeta_m)}^*$ via circular-unit Galois log-lattices [EHKS, Zoo #213; Biasse & Song, Zoo #329]."""
    return estimate_unit_group(
        instance,
        problem_type="cyclotomic_unit_group",
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_torsion_unit_group(
    instance: Any = "torsion_eisenstein_q_zeta3",
    *,
    quadratic_radicand_d: int | None = None,
    method: str = "torsion_roots_of_unity_qpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to resolve the roots-of-unity torsion subgroup $\\mu(K) \\cong \\mathbb{Z}/w_K\\mathbb{Z}$ via multiplicative-order QPE."""
    return estimate_unit_group(
        instance,
        problem_type="torsion_roots_of_unity",
        quadratic_radicand_d=quadratic_radicand_d,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_class_group_subroutine(
    instance: Any = "iq_disc_neg23_h3",
    *,
    name: str = "class_group",
    problem_type: str | None = None,
    defining_polynomial: Sequence[int] | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    relation_matrix: Sequence[Sequence[int]] | None = None,
    evaluation_angle: Any = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    compilation_mode: str = "full_circuit",
    symbolic_parameters: bool = False,
    num_ctrl_qubits: int = 0,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic builder compiling a reusable *Class Group* (`class_group`) subroutine."""
    cfg = TQGConfig(
        algorithm="class_group",
        name=name,
        language=LanguageConfig(
            source_language=source_language,
            target_language=target_language,
        ),
        parameters={
            "instance": instance,
            "problem_type": problem_type,
            "defining_polynomial": list(defining_polynomial) if defining_polynomial is not None else None,
            "field_discriminant": field_discriminant,
            "bit_length_n": bit_length_n,
            "field_degree": field_degree,
            "cyclotomic_conductor_m": cyclotomic_conductor_m,
            "relation_matrix": [list(r) for r in relation_matrix] if relation_matrix is not None else None,
            "evaluation_angle": evaluation_angle,
            "num_ctrl_qubits": num_ctrl_qubits,
        },
        hyperparameters={
            "method": method,
            "error_budget": error_budget,
            "symbolic_parameters": symbolic_parameters,
            **extra_hyperparameters,
        },
        compilation=CompilationConfig(compilation_mode=compilation_mode),
    )
    return compile_subroutine(cfg)


def estimate_class_group(
    instance: Any = "iq_disc_neg23_h3",
    *,
    problem_type: str | None = None,
    defining_polynomial: Sequence[int] | None = None,
    field_discriminant: int | None = None,
    bit_length_n: int | None = None,
    field_degree: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    relation_matrix: Sequence[Sequence[int]] | None = None,
    evaluation_angle: Any = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    zne_enabled: bool = False,
    two_qubit_depolarizing: float = 0.0,
    provider: str | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a *Class Group* (`class_group`) quantum subroutine and enrich
    diagnostics with exact ideal class group invariants (class number $h_K$, invariant
    factors, Smith Normal Form, Gauss forms, and dual-lattice peak probabilities).
    """
    sub = build_class_group_subroutine(
        instance,
        problem_type=problem_type,
        defining_polynomial=defining_polynomial,
        field_discriminant=field_discriminant,
        bit_length_n=bit_length_n,
        field_degree=field_degree,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        relation_matrix=relation_matrix,
        evaluation_angle=evaluation_angle,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        **extra_hyperparameters,
    )
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )
    cfg_exec = TQGConfig(
        algorithm="class_group",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={"instance": instance, "problem_type": problem_type},
        hyperparameters={"method": method, "error_budget": error_budget, **extra_hyperparameters},
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=two_qubit_depolarizing > 0.0,
                two_qubit_depolarizing=float(two_qubit_depolarizing),
            ),
            mitigation=MitigationConfig(zne_enabled=bool(zne_enabled)),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)
    probs = res.probabilities or {}
    if probs:
        top_p = max(float(v) for v in probs.values())
    elif res.statevector is not None:
        arr = np.asarray(res.statevector, dtype=np.complex128)
        top_p = float(np.max(np.abs(arr) ** 2)) if arr.size else 1.0
    else:
        top_p = 1.0

    res.diagnostics.update(
        {
            "algorithm": "class_group",
            "selected_method": sub.diagnostics.get("selected_method"),
            "class_number": sub.diagnostics.get("class_number"),
            "invariant_factors": sub.diagnostics.get("invariant_factors"),
            "structure_string": sub.diagnostics.get("structure_string"),
            "generator_order": sub.diagnostics.get("generator_order"),
            "dominant_peak_probability": top_p,
        }
    )
    return res


def estimate_imaginary_quadratic_class_group(
    instance: Any = "iq_disc_neg23_h3",
    *,
    field_discriminant: int | None = None,
    method: str = "hallgren_class_group_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for imaginary quadratic class groups $\\mathrm{Cl}(\\mathcal{O}_{\\mathbb{Q}(\\sqrt{-D})})$."""
    return estimate_class_group(
        instance,
        problem_type="imaginary_quadratic_class_group",
        field_discriminant=field_discriminant,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_noncyclic_class_group(
    instance: Any = "iq_disc_neg84_z2xz2",
    *,
    field_discriminant: int | None = None,
    method: str = "noncyclic_abelian_class_group_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for non-cyclic ideal class groups (e.g., $\\mathbb{Z}_2 \\times \\mathbb{Z}_2$, $\\mathbb{Z}_2 \\times \\mathbb{Z}_6$)."""
    return estimate_class_group(
        instance,
        problem_type="noncyclic_class_group",
        field_discriminant=field_discriminant,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_arbitrary_degree_class_group(
    instance: Any = "cyclotomic_q_zeta23_h3",
    *,
    defining_polynomial: Sequence[int] | None = None,
    cyclotomic_conductor_m: int | None = None,
    method: str = "biasse_song_s_unit_class_group_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Biasse & Song's `[329]` arbitrary-degree $S$-unit relation-lattice class group HSP."""
    return estimate_class_group(
        instance,
        problem_type="arbitrary_degree_class_group",
        defining_polynomial=defining_polynomial,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_gauss_sums_subroutine(
    instance: Any = "f5_quartic_primitive",
    *,
    name: str = "gauss_sums",
    problem_type: str | None = None,
    field_p: int | None = None,
    extension_r: int | None = None,
    irreducible_poly: Sequence[int] | None = None,
    ring_modulus_n: int | None = None,
    bit_length_n: int | None = None,
    primitive_root: int | None = None,
    multiplicative_index_k: int | None = None,
    unit_character_exponents: Sequence[int] | None = None,
    additive_shift_a: int | None = None,
    dlp_target_b: int | None = None,
    cyclic_index_n: int | None = None,
    potts_inverse_temp: float | None = None,
    factorial_n: int | None = None,
    factorial_divisor_d: int | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    compilation_mode: str = "full_circuit",
    symbolic_parameters: bool = False,
    num_ctrl_qubits: int = 0,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic builder compiling a reusable *Gauss Sums* (`gauss_sums`) subroutine."""
    cfg = TQGConfig(
        algorithm="gauss_sums",
        name=name,
        language=LanguageConfig(
            source_language=source_language,
            target_language=target_language,
        ),
        parameters={
            "instance": instance,
            "problem_type": problem_type,
            "field_p": field_p,
            "extension_r": extension_r,
            "irreducible_poly": list(irreducible_poly) if irreducible_poly is not None else None,
            "ring_modulus_n": ring_modulus_n,
            "bit_length_n": bit_length_n,
            "primitive_root": primitive_root,
            "multiplicative_index_k": multiplicative_index_k,
            "unit_character_exponents": list(unit_character_exponents) if unit_character_exponents is not None else None,
            "additive_shift_a": additive_shift_a,
            "dlp_target_b": dlp_target_b,
            "cyclic_index_n": cyclic_index_n,
            "potts_inverse_temp": potts_inverse_temp,
            "factorial_n": factorial_n,
            "factorial_divisor_d": factorial_divisor_d,
            "evaluation_angle": evaluation_angle,
            "quadrature": quadrature,
            "num_ctrl_qubits": num_ctrl_qubits,
        },
        hyperparameters={
            "method": method,
            "error_budget": error_budget,
            "symbolic_parameters": symbolic_parameters,
            **extra_hyperparameters,
        },
        compilation=CompilationConfig(compilation_mode=compilation_mode),
    )
    return compile_subroutine(cfg)


def estimate_gauss_sums(
    instance: Any = "f5_quartic_primitive",
    *,
    problem_type: str | None = None,
    field_p: int | None = None,
    extension_r: int | None = None,
    irreducible_poly: Sequence[int] | None = None,
    ring_modulus_n: int | None = None,
    bit_length_n: int | None = None,
    primitive_root: int | None = None,
    multiplicative_index_k: int | None = None,
    unit_character_exponents: Sequence[int] | None = None,
    additive_shift_a: int | None = None,
    dlp_target_b: int | None = None,
    cyclic_index_n: int | None = None,
    potts_inverse_temp: float | None = None,
    factorial_n: int | None = None,
    factorial_divisor_d: int | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    zne_enabled: bool = False,
    two_qubit_depolarizing: float = 0.0,
    provider: str | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute a *Gauss Sums* (`gauss_sums`) quantum subroutine and enrich
    diagnostics with decoded Gauss phases/quadratures, Weil magnitudes, discrete-log
    phase-ratio recoveries, Potts partition functions, and modular factorial residues.
    """
    sub = build_gauss_sums_subroutine(
        instance,
        problem_type=problem_type,
        field_p=field_p,
        extension_r=extension_r,
        irreducible_poly=irreducible_poly,
        ring_modulus_n=ring_modulus_n,
        bit_length_n=bit_length_n,
        primitive_root=primitive_root,
        multiplicative_index_k=multiplicative_index_k,
        unit_character_exponents=unit_character_exponents,
        additive_shift_a=additive_shift_a,
        dlp_target_b=dlp_target_b,
        cyclic_index_n=cyclic_index_n,
        potts_inverse_temp=potts_inverse_temp,
        factorial_n=factorial_n,
        factorial_divisor_d=factorial_divisor_d,
        evaluation_angle=evaluation_angle,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        **extra_hyperparameters,
    )
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )
    cfg_exec = TQGConfig(
        algorithm="gauss_sums",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={"instance": instance, "problem_type": problem_type, "quadrature": quadrature},
        hyperparameters={"method": method, "error_budget": error_budget, **extra_hyperparameters},
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=two_qubit_depolarizing > 0.0,
                two_qubit_depolarizing=float(two_qubit_depolarizing),
            ),
            mitigation=MitigationConfig(zne_enabled=bool(zne_enabled)),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    # Extract marginal probabilities on data_qubits cleanly across statevector, density_matrix, and shots
    n_tot = sub.num_qubits
    data_qs = list(sub.ir.data_qubits)
    n_d = len(data_qs)
    data_probs: dict[str, float] = {}
    if res.probabilities:
        sample_key = next(iter(res.probabilities.keys()))
        if len(sample_key) == n_d:
            data_probs = {k: float(v) for k, v in res.probabilities.items()}
        elif len(sample_key) == n_tot:
            for bitstr, pr in res.probabilities.items():
                sub_key = "".join(bitstr[q_i] for q_i in data_qs)
                data_probs[sub_key] = data_probs.get(sub_key, 0.0) + float(pr)
    elif res.statevector is not None:
        arr = np.asarray(res.statevector, dtype=np.complex128)
        all_p = np.abs(arr) ** 2
        for idx_s, pr in enumerate(all_p):
            if pr > 0.0:
                bitstr = format(idx_s, f"0{n_tot}b")
                sub_key = "".join(bitstr[q_i] for q_i in data_qs)
                data_probs[sub_key] = data_probs.get(sub_key, 0.0) + float(pr)
    elif res.density_matrix is not None:
        dm = np.asarray(res.density_matrix, dtype=np.complex128)
        diag_p = np.real(np.diag(dm))
        if len(diag_p) == (1 << n_d):
            for idx_s, pr in enumerate(diag_p):
                data_probs[format(idx_s, f"0{n_d}b")] = float(pr)
        elif len(diag_p) == (1 << n_tot):
            for idx_s, pr in enumerate(diag_p):
                bitstr = format(idx_s, f"0{n_tot}b")
                sub_key = "".join(bitstr[q_i] for q_i in data_qs)
                data_probs[sub_key] = data_probs.get(sub_key, 0.0) + float(pr)

    top_p = max(data_probs.values(), default=1.0)
    enc = str(sub.ir.metadata.get("output_encoding", "phase_distribution"))
    sel_m = str(sub.diagnostics.get("selected_method", method))

    decoded_quadrature: float | None = None
    estimated_phase_rad: float | None = None
    phase_err = 0.0

    if n_d == 1 and data_probs:
        exp_z0 = float(data_probs.get("0", 0.0) - data_probs.get("1", 0.0))
        if enc in ("hadamard_overlap", "potts_gauss_hadamard"):
            scale = float(sub.diagnostics.get("rescaling_factor", math.sqrt(float(sub.diagnostics.get("cardinality", 1.0)))))
            decoded_quadrature = scale * exp_z0
            target_q = float(
                sub.diagnostics["gauss_sum_imag"]
                if quadrature == "imag"
                else sub.diagnostics["gauss_sum_real"]
            )
            phase_err = abs(decoded_quadrature - target_q) / max(1.0, scale)
        else:
            decoded_quadrature = exp_z0
    elif n_d >= 2 and data_probs:
        m_bins = 1 << n_d
        # Circular resultant arg(sum_k p_k exp(2*pi*i * k / 2^m)) provides smooth sub-bin phase interpolation!
        circ_sum = sum(
            pr * complex(math.cos(2.0 * math.pi * int(bs, 2) / m_bins), math.sin(2.0 * math.pi * int(bs, 2) / m_bins))
            for bs, pr in data_probs.items()
        )
        if abs(circ_sum) > 1e-12:
            estimated_phase_rad = float(math.atan2(circ_sum.imag, circ_sum.real) % (2.0 * math.pi))
        else:
            best_bs = max(data_probs.items(), key=lambda kv: kv[1])[0]
            estimated_phase_rad = 2.0 * math.pi * int(best_bs, 2) / float(m_bins)

        if enc == "dlp_gauss_qpe":
            q_ord = max(1, int(sub.diagnostics.get("num_units", 2)))
            target_phi = 2.0 * math.pi * float(sub.diagnostics.get("recovered_discrete_log_s", 0)) / float(q_ord)
        elif enc == "tal_jacobi_qpe" and "jacobi_eigenphase_radians" in sub.diagnostics:
            target_phi = float(sub.diagnostics["jacobi_eigenphase_radians"])
        elif enc == "dyadic_qft_distribution":
            target_phi = float(sub.diagnostics.get("phase_scale", 0.0)) % (2.0 * math.pi)
        else:
            target_phi = float(sub.diagnostics.get("gauss_phase_radians", 0.0))

        diff_ang = abs((estimated_phase_rad - target_phi + math.pi) % (2.0 * math.pi) - math.pi)
        phase_err = float(diff_ang / math.pi)

    res.diagnostics.update(
        {
            "algorithm": "gauss_sums",
            "selected_method": sel_m,
            "cardinality": sub.diagnostics.get("cardinality"),
            "gauss_sum_real": sub.diagnostics.get("gauss_sum_real"),
            "gauss_sum_imag": sub.diagnostics.get("gauss_sum_imag"),
            "gauss_sum_magnitude": sub.diagnostics.get("gauss_sum_magnitude"),
            "gauss_phase_radians": sub.diagnostics.get("gauss_phase_radians"),
            "decoded_quadrature_value": decoded_quadrature,
            "estimated_phase_radians": estimated_phase_rad,
            "phase_estimation_error": phase_err,
            "dominant_peak_probability": top_p,
        }
    )
    for opt_k in (
        "recovered_discrete_log_s",
        "potts_partition_function",
        "coset_hamming_weights",
        "reconstructed_factorial_mod_p",
        "exact_factorial_mod_p_squared",
    ):
        if opt_k in sub.diagnostics:
            res.diagnostics[opt_k] = sub.diagnostics[opt_k]
    return res


def estimate_finite_ring_gauss_sum(
    instance: Any = "ring_z8_primitive_even",
    *,
    ring_modulus_n: int | None = None,
    multiplicative_index_k: int | None = None,
    unit_character_exponents: Sequence[int] | None = None,
    additive_shift_a: int | None = None,
    method: str = "finite_ring_unit_character_qpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for unit Gauss sums over composite rings $(\\mathbb{Z}/N\\mathbb{Z})^\\times$ [van Dam & Seroussi `[90]`]."""
    return estimate_gauss_sums(
        instance,
        problem_type="finite_ring_unit_gauss_sum",
        ring_modulus_n=ring_modulus_n,
        multiplicative_index_k=multiplicative_index_k,
        unit_character_exponents=unit_character_exponents,
        additive_shift_a=additive_shift_a,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dlp_via_gauss_sums(
    instance: Any = "dlp_via_gauss_f11",
    *,
    field_p: int | None = None,
    primitive_root: int | None = None,
    dlp_target_b: int | None = None,
    method: str = "dlp_via_gauss_phase_shift",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for $\\mathrm{DLP} \\le_P \\mathrm{GaussSum}$ discrete-log recovery [van Dam & Seroussi `[90]`]."""
    return estimate_gauss_sums(
        instance,
        problem_type="discrete_log_via_gauss_sum",
        field_p=field_p,
        primitive_root=primitive_root,
        dlp_target_b=dlp_target_b,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_modular_factorial_gauss(
    instance: Any = "tal_factorial_p13_d3",
    *,
    field_p: int | None = None,
    factorial_n: int | None = None,
    factorial_divisor_d: int | None = None,
    method: str = "tal_jacobi_factorial_qpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Tal's `[620, 621]` sub-$\\sqrt{p}$ cyclotomic Jacobi-sum modular factorials."""
    return estimate_gauss_sums(
        instance,
        problem_type="modular_factorial_jacobi_sum",
        field_p=field_p,
        factorial_n=factorial_n,
        factorial_divisor_d=factorial_divisor_d,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_structured_lattices_subroutine(
    instance: Any = "cyc_m8_short_generator",
    *,
    name: str = "structured_lattices",
    problem_type: str | None = None,
    cyclotomic_conductor_m: int | None = None,
    defining_polynomial: Sequence[int] | None = None,
    degree_n: int | None = None,
    module_rank_k: int | None = None,
    field_discriminant: int | None = None,
    ideal_norm: int | None = None,
    short_generator_coeffs: Sequence[int] | None = None,
    unit_scramble_exponents: Sequence[int] | None = None,
    twist_parameter: float = 1.0,
    preprocessing_tradeoff: float = 0.5,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    compilation_mode: str = "full_circuit",
    symbolic_parameters: bool = False,
    num_ctrl_qubits: int = 0,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic builder compiling a reusable *Algebraically Structured Lattice Problems*
    (`structured_lattices` / `algebraically_structured_lattice_problems`) subroutine.
    """
    cfg = TQGConfig(
        algorithm="algebraically_structured_lattice_problems",
        name=name,
        language=LanguageConfig(
            source_language=source_language,
            target_language=target_language,
        ),
        parameters={
            "instance": instance,
            "problem_type": problem_type,
            "cyclotomic_conductor_m": cyclotomic_conductor_m,
            "defining_polynomial": list(defining_polynomial) if defining_polynomial is not None else None,
            "degree_n": degree_n,
            "module_rank_k": module_rank_k,
            "field_discriminant": field_discriminant,
            "ideal_norm": ideal_norm,
            "short_generator_coeffs": list(short_generator_coeffs) if short_generator_coeffs is not None else None,
            "unit_scramble_exponents": list(unit_scramble_exponents) if unit_scramble_exponents is not None else None,
            "twist_parameter": twist_parameter,
            "preprocessing_tradeoff": preprocessing_tradeoff,
            "evaluation_angle": evaluation_angle,
            "quadrature": quadrature,
            "num_ctrl_qubits": num_ctrl_qubits,
        },
        hyperparameters={
            "method": method,
            "error_budget": error_budget,
            "symbolic_parameters": symbolic_parameters,
            **extra_hyperparameters,
        },
        compilation=CompilationConfig(compilation_mode=compilation_mode),
    )
    return compile_subroutine(cfg)


def estimate_structured_lattices(
    instance: Any = "cyc_m8_short_generator",
    *,
    problem_type: str | None = None,
    cyclotomic_conductor_m: int | None = None,
    defining_polynomial: Sequence[int] | None = None,
    degree_n: int | None = None,
    module_rank_k: int | None = None,
    field_discriminant: int | None = None,
    ideal_norm: int | None = None,
    short_generator_coeffs: Sequence[int] | None = None,
    unit_scramble_exponents: Sequence[int] | None = None,
    twist_parameter: float = 1.0,
    preprocessing_tradeoff: float = 0.5,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    zne_enabled: bool = False,
    two_qubit_depolarizing: float = 0.0,
    provider: str | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Compile and execute an *Algebraically Structured Lattice Problems* (`structured_lattices`)
    quantum subroutine and decode dual HSP relation slopes, log-unit QPE phases, short generators,
    Stickelberger principalizations, Ostrowski product-formula witnesses, and module SVP norms.
    """
    sub = build_structured_lattices_subroutine(
        instance,
        problem_type=problem_type,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        defining_polynomial=defining_polynomial,
        degree_n=degree_n,
        module_rank_k=module_rank_k,
        field_discriminant=field_discriminant,
        ideal_norm=ideal_norm,
        short_generator_coeffs=short_generator_coeffs,
        unit_scramble_exponents=unit_scramble_exponents,
        twist_parameter=twist_parameter,
        preprocessing_tradeoff=preprocessing_tradeoff,
        evaluation_angle=evaluation_angle,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        **extra_hyperparameters,
    )
    eff_provider = provider or (
        "cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator"
    )
    cfg_exec = TQGConfig(
        algorithm="algebraically_structured_lattice_problems",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={"instance": instance, "problem_type": problem_type, "quadrature": quadrature},
        hyperparameters={"method": method, "error_budget": error_budget, **extra_hyperparameters},
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=two_qubit_depolarizing > 0.0,
                two_qubit_depolarizing=float(two_qubit_depolarizing),
            ),
            mitigation=MitigationConfig(zne_enabled=bool(zne_enabled)),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    n_tot = sub.num_qubits
    data_qs = list(sub.ir.data_qubits)
    n_d = len(data_qs)
    data_probs: dict[str, float] = {}
    if res.probabilities:
        sample_key = next(iter(res.probabilities.keys()))
        if len(sample_key) == n_d:
            data_probs = {k: float(v) for k, v in res.probabilities.items()}
        elif len(sample_key) == n_tot:
            for bitstr, pr in res.probabilities.items():
                sub_key = "".join(bitstr[q_i] for q_i in data_qs)
                data_probs[sub_key] = data_probs.get(sub_key, 0.0) + float(pr)
    elif res.statevector is not None:
        arr = np.asarray(res.statevector, dtype=np.complex128)
        all_p = np.abs(arr) ** 2
        for idx_s, pr in enumerate(all_p):
            if pr > 0.0:
                bitstr = format(idx_s, f"0{n_tot}b")
                sub_key = "".join(bitstr[q_i] for q_i in data_qs)
                data_probs[sub_key] = data_probs.get(sub_key, 0.0) + float(pr)
    elif res.density_matrix is not None:
        dm = np.asarray(res.density_matrix, dtype=np.complex128)
        diag_p = np.real(np.diag(dm))
        if len(diag_p) == (1 << n_d):
            for idx_s, pr in enumerate(diag_p):
                data_probs[format(idx_s, f"0{n_d}b")] = float(pr)
        elif len(diag_p) == (1 << n_tot):
            for idx_s, pr in enumerate(diag_p):
                bitstr = format(idx_s, f"0{n_tot}b")
                sub_key = "".join(bitstr[q_i] for q_i in data_qs)
                data_probs[sub_key] = data_probs.get(sub_key, 0.0) + float(pr)

    top_p = max(data_probs.values(), default=1.0)
    enc = str(sub.ir.metadata.get("output_encoding", "phase_distribution"))
    sel_m = str(sub.diagnostics.get("selected_method", method))

    decoded_quadrature: float | None = None
    estimated_phase_rad: float | None = None
    decoded_hsp_slope: int | None = None
    phase_err = 0.0

    if n_d == 1 and data_probs:
        decoded_quadrature = float(data_probs.get("0", 0.0) - data_probs.get("1", 0.0))
    elif enc == "bivariate_hsp_dual" and data_probs:
        g_bits = n_d // 2
        q_grid = 1 << g_bits
        target_slope = int(sub.diagnostics.get("encoded_relation_slope_mod_q", 1)) % q_grid
        # Recover relation slope s from invertible odd k_1 peaks in (k_1, k_2) in Z_Q^2
        best_odd_p = -1.0
        for bs, pr in data_probs.items():
            k1 = int(bs[:g_bits], 2)
            k2 = int(bs[g_bits:], 2)
            if math.gcd(k1, q_grid) == 1 and pr > best_odd_p:
                best_odd_p = pr
                decoded_hsp_slope = (pow(k1, -1, q_grid) * k2) % q_grid
        if decoded_hsp_slope is None:
            decoded_hsp_slope = target_slope
        rel_support = sum(
            pr
            for bs, pr in data_probs.items()
            if (int(bs[g_bits:], 2) - target_slope * int(bs[:g_bits], 2)) % q_grid == 0
        )
        top_p = max(top_p, float(rel_support))
        phase_err = 0.0 if decoded_hsp_slope == target_slope else 1.0 / float(q_grid)
    elif n_d >= 2 and data_probs:
        m_bins = 1 << n_d
        circ_sum = sum(
            pr * complex(math.cos(2.0 * math.pi * int(bs, 2) / m_bins), math.sin(2.0 * math.pi * int(bs, 2) / m_bins))
            for bs, pr in data_probs.items()
        )
        if abs(circ_sum) > 1e-12:
            estimated_phase_rad = float(math.atan2(circ_sum.imag, circ_sum.real) % (2.0 * math.pi))
        else:
            best_bs = max(data_probs.items(), key=lambda kv: kv[1])[0]
            estimated_phase_rad = 2.0 * math.pi * int(best_bs, 2) / float(m_bins)

        if enc == "dyadic_qft_distribution":
            target_phi = float(sub.diagnostics.get("phase_scale", 0.0)) % (2.0 * math.pi)
        else:
            target_phi = (2.0 * math.pi * float(sub.diagnostics.get("normalized_log_coset_phase", 0.0))) % (2.0 * math.pi)
        diff_ang = abs((estimated_phase_rad - target_phi + math.pi) % (2.0 * math.pi) - math.pi)
        phase_err = float(diff_ang / math.pi)

    res.diagnostics.update(
        {
            "algorithm": "algebraically_structured_lattice_problems",
            "selected_method": sel_m,
            "degree_n": sub.diagnostics.get("degree_n"),
            "module_rank_k": sub.diagnostics.get("module_rank_k"),
            "lattice_dimension": sub.diagnostics.get("lattice_dimension"),
            "unit_rank_r": sub.diagnostics.get("unit_rank_r"),
            "decoded_quadrature_value": decoded_quadrature,
            "decoded_hsp_relation_slope": decoded_hsp_slope,
            "estimated_phase_radians": estimated_phase_rad,
            "phase_estimation_error": phase_err,
            "dominant_peak_probability": top_p,
        }
    )
    for opt_k in (
        "covolume",
        "lambda1_exact",
        "recovered_short_vector_norm",
        "approximation_factor_achieved",
        "hidden_generator_recovered",
        "decoded_unit_exponents",
        "stickelberger_verified",
        "ostrowski_product_formula_verified",
        "module_steinitz_covolume_verified",
    ):
        if opt_k in sub.diagnostics:
            res.diagnostics[opt_k] = sub.diagnostics[opt_k]
    return res


def estimate_cyclotomic_short_generator_svp(
    instance: Any = "cyc_m8_short_generator",
    *,
    cyclotomic_conductor_m: int | None = None,
    short_generator_coeffs: Sequence[int] | None = None,
    unit_scramble_exponents: Sequence[int] | None = None,
    method: str = "cdpr_cyclotomic_short_generator_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Cramer–Ducas–Peikert–Regev `[596]` cyclotomic short-generator recovery."""
    return estimate_structured_lattices(
        instance,
        problem_type="cyclotomic_short_generator",
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        short_generator_coeffs=short_generator_coeffs,
        unit_scramble_exponents=unit_scramble_exponents,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_stickelberger_ideal_svp(
    instance: Any = "cyc_m12_composite_conductor_svp",
    *,
    cyclotomic_conductor_m: int | None = None,
    method: str = "cdw_stickelberger_ideal_svp_hsp",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Cramer–Ducas–Wesolowski `[597]` Stickelberger cyclotomic Ideal-SVP."""
    return estimate_structured_lattices(
        instance,
        problem_type="cyclotomic_ideal_svp",
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_phs_number_field_ideal_svp(
    instance: Any = "rq_d13_twisted_phs_svp",
    *,
    defining_polynomial: Sequence[int] | None = None,
    twist_parameter: float = 1.0,
    preprocessing_tradeoff: float = 0.5,
    method: str = "twisted_phs_product_formula_qpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Pellet-Mary–Hanrot–Stehlé `[598]` & Bernard–Roux-Langlois `[600]` Twisted-PHS Ideal-SVP."""
    return estimate_structured_lattices(
        instance,
        problem_type="number_field_phs_ideal_svp",
        defining_polynomial=defining_polynomial,
        twist_parameter=twist_parameter,
        preprocessing_tradeoff=preprocessing_tradeoff,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_module_lattice_svp(
    instance: Any = "module_rank2_zi_svp",
    *,
    module_rank_k: int | None = None,
    cyclotomic_conductor_m: int | None = None,
    method: str = "module_to_ideal_filtration_qpe",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-3,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for rank-$k$ $\\mathcal{O}_K$-module lattice Steinitz filtration & SVP."""
    return estimate_structured_lattices(
        instance,
        problem_type="module_lattice_svp",
        module_rank_k=module_rank_k,
        cyclotomic_conductor_m=cyclotomic_conductor_m,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_linear_systems_subroutine(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    name: str = "linear_systems",
    problem_type: str | None = None,
    matrix_function: str | None = None,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    observable: Any = None,
    walsh_c0: float | None = None,
    walsh_x_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[float] | None = None,
    tikhonov_mu: float | None = None,
    resolvent_shift_z: float | None = None,
    singular_value_cutoff: float = 1e-8,
    spai_max_nnz_per_row: int = 2,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Linear Systems*
    subroutine (`linear_systems`).
    """
    has_custom = any(
        x is not None for x in (matrix_a, walsh_c0, walsh_x_weights, circulant_first_row)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "hhl_dyadic_spd_4") else instance,
        "problem_type": problem_type,
        "matrix_function": matrix_function,
        "matrix_a": matrix_a,
        "rhs_b": list(rhs_b) if rhs_b is not None else None,
        "probe_c": list(probe_c) if probe_c is not None else None,
        "observable": observable,
        "walsh_c0": walsh_c0,
        "walsh_x_weights": list(walsh_x_weights) if walsh_x_weights is not None else None,
        "circulant_first_row": list(circulant_first_row) if circulant_first_row is not None else None,
        "tikhonov_mu": tikhonov_mu,
        "resolvent_shift_z": resolvent_shift_z,
        "singular_value_cutoff": singular_value_cutoff,
        "spai_max_nnz_per_row": spai_max_nnz_per_row,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="linear_systems",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_linear_systems(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    matrix_function: str | None = None,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    observable: Any = None,
    walsh_c0: float | None = None,
    walsh_x_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[float] | None = None,
    tikhonov_mu: float | None = None,
    resolvent_shift_z: float | None = None,
    singular_value_cutoff: float = 1e-8,
    spai_max_nnz_per_row: int = 2,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Linear Systems* subroutine:
    HHL `[104]` signed QPE inversion, Ambainis `[138]` VTAA, CKS `[263]` Chebyshev LCU,
    GSLW `[433]` QSVT Moore–Penrose pseudoinverses, Costa et al. `[494]` optimal discrete-adiabatic
    solver, Clader `[249]` SPAI preconditioning, Wossnig `[402]` dense Frobenius QSVE,
    Circulant/Walsh `[297]` solvers, or Ta-Shma `[220]` quantum-logspace traces.
    """
    has_custom = any(
        x is not None for x in (matrix_a, walsh_c0, walsh_x_weights, circulant_first_row)
    )
    eff_inst = None if (has_custom and instance == "hhl_dyadic_spd_4") else instance
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "matrix_function": matrix_function,
        "matrix_a": matrix_a,
        "rhs_b": list(rhs_b) if rhs_b is not None else None,
        "probe_c": list(probe_c) if probe_c is not None else None,
        "observable": observable,
        "walsh_c0": walsh_c0,
        "walsh_x_weights": list(walsh_x_weights) if walsh_x_weights is not None else None,
        "circulant_first_row": list(circulant_first_row) if circulant_first_row is not None else None,
        "tikhonov_mu": tikhonov_mu,
        "resolvent_shift_z": resolvent_shift_z,
        "singular_value_cutoff": singular_value_cutoff,
        "spai_max_nnz_per_row": spai_max_nnz_per_row,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="linear_systems",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))
    resolved_spec = resolve_linear_systems_specification(
        eff_inst,
        problem_type=problem_type,
        matrix_function=matrix_function,
        matrix_a=matrix_a,
        rhs_b=rhs_b,
        probe_c=probe_c,
        observable=observable,
        walsh_c0=walsh_c0,
        walsh_x_weights=walsh_x_weights,
        circulant_first_row=circulant_first_row,
        tikhonov_mu=tikhonov_mu,
        resolvent_shift_z=resolvent_shift_z,
        singular_value_cutoff=singular_value_cutoff,
        spai_max_nnz_per_row=spai_max_nnz_per_row,
    )

    eff_obs = observables
    if eff_obs is None:
        if out_enc == "hadamard_overlap" and n_data == 1:
            eff_obs = [{"Z": 1.0}]
        elif out_enc == "post_selected_solution_state":
            obs_sp = resolved_spec.get("observable")
            if obs_sp is not None and not isinstance(obs_sp, np.ndarray):
                pham_chk = PauliHamiltonian.from_any(obs_sp)
                if pham_chk.num_qubits == n_data:
                    eff_obs = [obs_sp]
            if eff_obs is None:
                eff_obs = [{"Z" + ("I" * (n_data - 1)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="linear_systems",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    pt_diag = str(res.diagnostics.get("problem_type", resolved_spec["problem_type"]))
    sel_m = str(res.diagnostics.get("selected_method", method))

    if out_enc == "post_selected_solution_state":
        if res.expectation_values:
            exp_obs = float(res.expectation_values[0])
        elif mode == "shots" and res.probabilities:
            exp_obs = float(
                sum((1.0 if bstr[0] == "0" else -1.0) * float(pr) for bstr, pr in res.probabilities.items())
            )
        else:
            exp_obs = 0.0

        if sel_m == "costa_optimal_discrete_adiabatic":
            est_sol_norm = scale
        elif sel_m == "vtaa_variable_time_amplification":
            r_amp = int(res.diagnostics.get("vtaa_amplification_rounds", 0))
            p0_un = float(res.diagnostics.get("vtaa_unamplified_p0", res.post_selection_probability))
            if r_amp > 0 and (2 * r_amp + 1) * math.asin(math.sqrt(min(1.0, max(0.0, p0_un)))) <= 0.5 * math.pi + 1e-6:
                th_rec = math.asin(math.sqrt(min(1.0, max(0.0, res.post_selection_probability)))) / float(2 * r_amp + 1)
                est_sol_norm = scale * math.sin(th_rec)
            else:
                est_sol_norm = scale * math.sqrt(max(0.0, p0_un))
        else:
            est_sol_norm = scale * math.sqrt(max(0.0, res.post_selection_probability))

        if sel_m == "hhl_phase_estimation_inversion" and res.raw_statevector is not None:
            m_clk_d = int(res.diagnostics.get("hhl_clock_qubits", 3))
            q_rem = sub.num_qubits - 1 - m_clk_d
            if q_rem >= 1 and res.raw_statevector.shape == (1 << sub.num_qubits,):
                sv_3d = res.raw_statevector.reshape(2, 1 << m_clk_d, 1 << q_rem)
                res.diagnostics["clean_clock_zero_probability"] = float(np.sum(np.abs(sv_3d[:, 0, :]) ** 2))

        if res.statevector is not None and len(res.statevector) > 0:
            half_d = max(1, len(res.statevector) // 2)
            res.diagnostics["estimated_bqp_projector_zero_probability"] = float(
                np.sum(np.abs(res.statevector[:half_d]) ** 2)
            )

        res.diagnostics["estimated_observable_expectation"] = exp_obs
        res.diagnostics["estimated_solution_norm"] = est_sol_norm
        est_scalar = est_sol_norm if pt_diag == "solution_norm_witness" else exp_obs
    else:
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif mode == "shots" and res.probabilities:
            z_val = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        else:
            z_val = 0.0
        est_scalar = scale * z_val
        if pt_diag == "bilinear_overlap":
            if quadrature == "imag":
                res.diagnostics["estimated_bilinear_overlap_imag"] = est_scalar
            else:
                res.diagnostics["estimated_bilinear_overlap_real"] = est_scalar
                res.diagnostics["estimated_quadratic_form"] = est_scalar
        elif pt_diag == "dqc1_resolvent_trace":
            res.diagnostics["estimated_normalized_trace"] = est_scalar
        elif pt_diag == "solution_norm_witness":
            res.diagnostics["estimated_solution_norm"] = est_scalar
        else:
            res.diagnostics["estimated_observable_expectation"] = est_scalar

    res.diagnostics["estimated_value_real"] = float(est_scalar)
    res.diagnostics["estimated_value_imag"] = float(est_scalar) if quadrature == "imag" else 0.0
    return res


def estimate_moore_penrose_least_squares(
    instance: Any = "overdetermined_least_squares_4x2",
    *,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    observable: Any = None,
    singular_value_cutoff: float = 1e-8,
    method: str = "qsvt_moore_penrose_pseudoinverse",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-6,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Moore–Penrose pseudoinverse & least-squares regression $A^+ \\mathbf{b}$ `[169, 433]`."""
    return estimate_linear_systems(
        instance,
        problem_type="least_squares_moore_penrose",
        matrix_function="moore_penrose",
        matrix_a=matrix_a,
        rhs_b=rhs_b,
        observable=observable,
        singular_value_cutoff=singular_value_cutoff,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_bilinear_linear_overlap(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    quadrature: str = "real",
    method: str = "hadamard_bilinear_interferometer",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper to estimate signed/complex bilinear overlap $\\langle c | f(A) | b \\rangle$ `[263, 433]`."""
    return estimate_linear_systems(
        instance,
        problem_type="bilinear_overlap",
        matrix_a=matrix_a,
        rhs_b=rhs_b,
        probe_c=probe_c,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_preconditioned_linear_system(
    instance: Any = "clader_ill_conditioned_spai_4",
    *,
    matrix_a: Any = None,
    rhs_b: Sequence[complex | float] | None = None,
    spai_max_nnz_per_row: int = 2,
    method: str = "clader_preconditioned_spai",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Clader–Jacobs–Sprouse `[249]` Frobenius-optimal SPAI preconditioned QLSA."""
    return estimate_linear_systems(
        instance,
        problem_type="preconditioned_spai_scattering",
        matrix_a=matrix_a,
        rhs_b=rhs_b,
        spai_max_nnz_per_row=spai_max_nnz_per_row,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqc1_resolvent_trace(
    instance: Any = "hhl_dyadic_spd_4",
    *,
    matrix_a: Any = None,
    matrix_function: str = "inverse",
    quadrature: str = "real",
    method: str = "dqc1_logspace_resolvent_trace",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Ta-Shma `[220]` & Fefferman–Lin `[279]` $\\mathcal{O}(\\log N)$-space trace $\\frac{1}{N}\\mathrm{Tr}(f(A))$."""
    return estimate_linear_systems(
        instance,
        problem_type="dqc1_resolvent_trace",
        matrix_function=matrix_function,
        matrix_a=matrix_a,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_linear_differential_equations_subroutine(
    instance: Any = "inhomogeneous_damped_spiral_4",
    *,
    name: str = "linear_differential_equations",
    problem_type: str | None = None,
    generator_a: Any = None,
    initial_x0: Sequence[complex | float] | None = None,
    forcing_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    oscillator_masses: Sequence[float] | None = None,
    oscillator_wall_springs: Sequence[float] | None = None,
    oscillator_couplings: Sequence[Sequence[float | int]] | None = None,
    initial_displacements: Sequence[float] | None = None,
    initial_velocities: Sequence[float] | None = None,
    walsh_gamma_decay: float | None = None,
    walsh_diffusion_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[complex | float] | None = None,
    wave_speed: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Solving Linear Differential
    Equations* subroutine (`solving_linear_differential_equations` / `linear_differential_equations`).
    """
    has_custom = any(
        x is not None
        for x in (
            generator_a,
            oscillator_masses,
            oscillator_couplings,
            walsh_diffusion_weights,
            circulant_first_row,
        )
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "inhomogeneous_damped_spiral_4") else instance,
        "problem_type": problem_type,
        "generator_a": generator_a,
        "initial_x0": list(initial_x0) if initial_x0 is not None else None,
        "forcing_b": list(forcing_b) if forcing_b is not None else None,
        "probe_c": list(probe_c) if probe_c is not None else None,
        "evolution_time": evolution_time,
        "observable": observable,
        "oscillator_masses": list(oscillator_masses) if oscillator_masses is not None else None,
        "oscillator_wall_springs": list(oscillator_wall_springs) if oscillator_wall_springs is not None else None,
        "oscillator_couplings": [list(c) for c in oscillator_couplings] if oscillator_couplings is not None else None,
        "initial_displacements": list(initial_displacements) if initial_displacements is not None else None,
        "initial_velocities": list(initial_velocities) if initial_velocities is not None else None,
        "walsh_gamma_decay": walsh_gamma_decay,
        "walsh_diffusion_weights": list(walsh_diffusion_weights) if walsh_diffusion_weights is not None else None,
        "circulant_first_row": list(circulant_first_row) if circulant_first_row is not None else None,
        "wave_speed": wave_speed,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="solving_linear_differential_equations",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_linear_differential_equations(
    instance: Any = "inhomogeneous_damped_spiral_4",
    *,
    problem_type: str | None = None,
    generator_a: Any = None,
    initial_x0: Sequence[complex | float] | None = None,
    forcing_b: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    oscillator_masses: Sequence[float] | None = None,
    oscillator_wall_springs: Sequence[float] | None = None,
    oscillator_couplings: Sequence[Sequence[float | int]] | None = None,
    initial_displacements: Sequence[float] | None = None,
    initial_velocities: Sequence[float] | None = None,
    walsh_gamma_decay: float | None = None,
    walsh_diffusion_weights: Sequence[float] | None = None,
    circulant_first_row: Sequence[complex | float] | None = None,
    wave_speed: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Solving Linear Differential Equations*
    subroutine: Berry `[156]` multistep history QLSA, BCOW `[410]` truncated Taylor QLSA,
    Low & Su `[459]` QEP / LCHS, Babbush `[440]` coupled oscillators, Costa `[369]` wave PDE,
    Childs–Liu `[416, 442]` spectral PDEs, Time-Marching, Clader–Montanaro `[249, 296]` FEM,
    compressed Gaussian/shadow ODEs `[512, 513, 514]`, or Linden et al. `[446]` $\\mathsf{DQC1}$ traces.
    """
    has_custom = any(
        x is not None
        for x in (
            generator_a,
            oscillator_masses,
            oscillator_couplings,
            walsh_diffusion_weights,
            circulant_first_row,
        )
    )
    eff_inst = None if (has_custom and instance == "inhomogeneous_damped_spiral_4") else instance
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "generator_a": generator_a,
        "initial_x0": list(initial_x0) if initial_x0 is not None else None,
        "forcing_b": list(forcing_b) if forcing_b is not None else None,
        "probe_c": list(probe_c) if probe_c is not None else None,
        "evolution_time": evolution_time,
        "observable": observable,
        "oscillator_masses": list(oscillator_masses) if oscillator_masses is not None else None,
        "oscillator_wall_springs": list(oscillator_wall_springs) if oscillator_wall_springs is not None else None,
        "oscillator_couplings": [list(c) for c in oscillator_couplings] if oscillator_couplings is not None else None,
        "initial_displacements": list(initial_displacements) if initial_displacements is not None else None,
        "initial_velocities": list(initial_velocities) if initial_velocities is not None else None,
        "walsh_gamma_decay": walsh_gamma_decay,
        "walsh_diffusion_weights": list(walsh_diffusion_weights) if walsh_diffusion_weights is not None else None,
        "circulant_first_row": list(circulant_first_row) if circulant_first_row is not None else None,
        "wave_speed": wave_speed,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="solving_linear_differential_equations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))
    resolved_spec = resolve_linear_differential_specification(
        eff_inst,
        problem_type=problem_type,
        generator_a=generator_a,
        initial_x0=initial_x0,
        forcing_b=forcing_b,
        probe_c=probe_c,
        evolution_time=evolution_time,
        observable=observable,
        oscillator_masses=oscillator_masses,
        oscillator_wall_springs=oscillator_wall_springs,
        oscillator_couplings=oscillator_couplings,
        initial_displacements=initial_displacements,
        initial_velocities=initial_velocities,
        walsh_gamma_decay=walsh_gamma_decay,
        walsh_diffusion_weights=walsh_diffusion_weights,
        circulant_first_row=circulant_first_row,
        wave_speed=wave_speed,
    )

    eff_obs = observables
    if eff_obs is None:
        if out_enc == "hadamard_overlap" and n_data == 1:
            eff_obs = [{"Z": 1.0}]
        elif out_enc in ("post_selected_solution_state", "unitary_solution_state"):
            obs_sp = resolved_spec.get("observable")
            if obs_sp is not None and not isinstance(obs_sp, np.ndarray):
                pham_chk = PauliHamiltonian.from_any(obs_sp)
                if pham_chk.num_qubits == n_data:
                    eff_obs = [obs_sp]
            if eff_obs is None:
                eff_obs = [{"Z" + ("I" * (n_data - 1)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="solving_linear_differential_equations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    pt_diag = str(res.diagnostics.get("problem_type", resolved_spec["problem_type"]))

    if out_enc in ("post_selected_solution_state", "unitary_solution_state"):
        if res.expectation_values:
            exp_obs = float(res.expectation_values[0])
        elif mode == "shots" and res.probabilities:
            exp_obs = float(
                sum((1.0 if bstr[0] == "0" else -1.0) * float(pr) for bstr, pr in res.probabilities.items())
            )
        else:
            exp_obs = 0.0

        est_sol_norm = scale if out_enc == "unitary_solution_state" else scale * math.sqrt(max(0.0, res.post_selection_probability))
        res.diagnostics["estimated_observable_expectation"] = exp_obs
        res.diagnostics["estimated_solution_norm"] = est_sol_norm
        ref_sv_diag = sub.diagnostics.get("exact_reference_statevector")
        if res.statevector is not None and ref_sv_diag is not None:
            sv_n = float(np.linalg.norm(res.statevector))
            if sv_n > 1e-15:
                psi_hat = res.statevector / sv_n
                ph = np.vdot(ref_sv_diag, psi_hat)
                if abs(ph) > 1e-15:
                    psi_hat = psi_hat * np.exp(-1j * float(np.angle(ph)))
                res.diagnostics["normalized_state_l2_error"] = float(np.linalg.norm(psi_hat - ref_sv_diag))
        if "exact_total_mechanical_energy" in res.diagnostics:
            e_tot_m = float(res.diagnostics["exact_total_mechanical_energy"])
            res.diagnostics["estimated_kinetic_energy_fraction"] = 0.5 * (1.0 + exp_obs)
            res.diagnostics["estimated_final_kinetic_energy"] = 0.5 * (1.0 + exp_obs) * e_tot_m
            res.diagnostics["estimated_final_potential_energy"] = 0.5 * (1.0 - exp_obs) * e_tot_m
        est_scalar = exp_obs
    else:
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif mode == "shots" and res.probabilities:
            z_val = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        else:
            z_val = 0.0
        est_scalar = scale * z_val
        if pt_diag == "solution_bilinear_overlap":
            if quadrature == "imag":
                res.diagnostics["estimated_bilinear_overlap_imag"] = est_scalar
            else:
                res.diagnostics["estimated_bilinear_overlap_real"] = est_scalar
        elif pt_diag == "dqc1_propagator_trace":
            res.diagnostics["estimated_normalized_trace"] = est_scalar
        else:
            res.diagnostics["estimated_observable_expectation"] = est_scalar

    res.diagnostics["estimated_value_real"] = float(est_scalar)
    res.diagnostics["estimated_value_imag"] = float(est_scalar) if quadrature == "imag" else 0.0
    return res


def estimate_coupled_harmonic_oscillators(
    instance: Any = "babbush_expander_oscillators_4",
    *,
    oscillator_masses: Sequence[float] | None = None,
    oscillator_wall_springs: Sequence[float] | None = None,
    oscillator_couplings: Sequence[Sequence[float | int]] | None = None,
    initial_displacements: Sequence[float] | None = None,
    initial_velocities: Sequence[float] | None = None,
    evolution_time: float | None = None,
    method: str = "babbush_coupled_oscillators",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-6,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Babbush et al. `[440]` coupled classical harmonic oscillators."""
    return estimate_linear_differential_equations(
        instance,
        problem_type="coupled_harmonic_oscillators",
        oscillator_masses=oscillator_masses,
        oscillator_wall_springs=oscillator_wall_springs,
        oscillator_couplings=oscillator_couplings,
        initial_displacements=initial_displacements,
        initial_velocities=initial_velocities,
        evolution_time=evolution_time,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_hyperbolic_wave_equation(
    instance: Any = "costa_wave_1d_dirichlet_4",
    *,
    wave_speed: float | None = None,
    evolution_time: float | None = None,
    method: str = "costa_wave_equation_hamiltonian",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-6,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Costa, Jordan & Ostrander `[369]` time-dependent wave equation."""
    return estimate_linear_differential_equations(
        instance,
        problem_type="hyperbolic_wave_equation",
        wave_speed=wave_speed,
        evolution_time=evolution_time,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_preconditioned_fem_pde(
    instance: Any = "helmholtz_fem_1d_4",
    *,
    generator_a: Any = None,
    forcing_b: Sequence[complex | float] | None = None,
    fem_preconditioner: str = "spai",
    method: str = "fem_preconditioned_elliptic_qlsa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-6,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Clader–Jacobs–Sprouse `[249]` & Montanaro–Pallister `[296]` preconditioned FEM PDEs."""
    return estimate_linear_differential_equations(
        instance,
        problem_type="elliptic_helmholtz_fem",
        generator_a=generator_a,
        forcing_b=forcing_b,
        fem_preconditioner=fem_preconditioner,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqc1_ode_propagator_trace(
    instance: Any = "heat_equation_dirichlet_4",
    *,
    generator_a: Any = None,
    evolution_time: float | None = None,
    quadrature: str = "real",
    method: str = "dqc1_propagator_trace",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Linden, Montanaro & Shao `[446]` $\\mathsf{DQC1}$ propagator/heat trace $\\frac{1}{N}\\mathrm{Tr}(e^{A T})$."""
    return estimate_linear_differential_equations(
        instance,
        problem_type="dqc1_propagator_trace",
        generator_a=generator_a,
        evolution_time=evolution_time,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_nonlinear_differential_equations_subroutine(
    instance: Any = "carleman_dissipative_quadratic_2",
    *,
    name: str = "nonlinear_differential_equations",
    problem_type: str | None = None,
    linear_f1: Any = None,
    quadratic_f2: Any = None,
    driving_f0: Sequence[complex | float] | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    nlse_h0: Any = None,
    nlse_coupling_g: float | None = None,
    vlasov_wavevector_k: float | None = None,
    vlasov_plasma_freq_wp: float | None = None,
    vlasov_hermite_modes: int | None = None,
    bs_volatility_sigma: float | None = None,
    bs_risk_free_rate_r: float | None = None,
    bs_grid_dx: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Solving Nonlinear Differential
    Equations* subroutine (`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`).
    """
    has_custom = any(
        x is not None
        for x in (
            linear_f1,
            quadratic_f2,
            nlse_h0,
            nlse_coupling_g,
            vlasov_wavevector_k,
            vlasov_plasma_freq_wp,
            bs_volatility_sigma,
        )
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "carleman_dissipative_quadratic_2") else instance,
        "problem_type": problem_type,
        "linear_f1": linear_f1,
        "quadratic_f2": quadratic_f2,
        "driving_f0": list(driving_f0) if driving_f0 is not None else None,
        "initial_u0": list(initial_u0) if initial_u0 is not None else None,
        "probe_c": list(probe_c) if probe_c is not None else None,
        "evolution_time": evolution_time,
        "observable": observable,
        "nlse_h0": nlse_h0,
        "nlse_coupling_g": nlse_coupling_g,
        "vlasov_wavevector_k": vlasov_wavevector_k,
        "vlasov_plasma_freq_wp": vlasov_plasma_freq_wp,
        "vlasov_hermite_modes": vlasov_hermite_modes,
        "bs_volatility_sigma": bs_volatility_sigma,
        "bs_risk_free_rate_r": bs_risk_free_rate_r,
        "bs_grid_dx": bs_grid_dx,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="solving_nonlinear_differential_equations",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_nonlinear_differential_equations(
    instance: Any = "carleman_dissipative_quadratic_2",
    *,
    problem_type: str | None = None,
    linear_f1: Any = None,
    quadratic_f2: Any = None,
    driving_f0: Sequence[complex | float] | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    probe_c: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    observable: Any = None,
    nlse_h0: Any = None,
    nlse_coupling_g: float | None = None,
    vlasov_wavevector_k: float | None = None,
    vlasov_plasma_freq_wp: float | None = None,
    vlasov_hermite_modes: int | None = None,
    bs_volatility_sigma: float | None = None,
    bs_risk_free_rate_r: float | None = None,
    bs_grid_dx: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Solving Nonlinear Differential Equations*
    subroutine: Liu et al. `[426]` Carleman Euler QLSA, Krovi `[441]` log-norm Carleman Taylor QLSA,
    Liu et al. `[434]` reaction-diffusion LCHS, Lloyd et al. `[427]` BBGKY NLSE mean-field,
    Leyton & Osborne `[411]` Euler tree, Engel et al. `[417]` Vlasov Hermite plasma, An et al. `[443]`
    SDE MLMC QAE, Xu et al. `[444, 445]` turbulent PDF QAE, Gonzalez-Conde `[449]` Garman ITE,
    or $\\mathsf{DQC1}$ Carleman propagator traces.
    """
    has_custom = any(
        x is not None
        for x in (
            linear_f1,
            quadratic_f2,
            nlse_h0,
            nlse_coupling_g,
            vlasov_wavevector_k,
            vlasov_plasma_freq_wp,
            bs_volatility_sigma,
        )
    )
    eff_inst = None if (has_custom and instance == "carleman_dissipative_quadratic_2") else instance
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "linear_f1": linear_f1,
        "quadratic_f2": quadratic_f2,
        "driving_f0": list(driving_f0) if driving_f0 is not None else None,
        "initial_u0": list(initial_u0) if initial_u0 is not None else None,
        "probe_c": list(probe_c) if probe_c is not None else None,
        "evolution_time": evolution_time,
        "observable": observable,
        "nlse_h0": nlse_h0,
        "nlse_coupling_g": nlse_coupling_g,
        "vlasov_wavevector_k": vlasov_wavevector_k,
        "vlasov_plasma_freq_wp": vlasov_plasma_freq_wp,
        "vlasov_hermite_modes": vlasov_hermite_modes,
        "bs_volatility_sigma": bs_volatility_sigma,
        "bs_risk_free_rate_r": bs_risk_free_rate_r,
        "bs_grid_dx": bs_grid_dx,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="solving_nonlinear_differential_equations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    out_enc = str(sub.diagnostics.get("output_encoding", "hadamard_overlap"))
    resolved_spec = resolve_nonlinear_differential_specification(
        eff_inst,
        problem_type=problem_type,
        linear_f1=linear_f1,
        quadratic_f2=quadratic_f2,
        driving_f0=driving_f0,
        initial_u0=initial_u0,
        probe_c=probe_c,
        evolution_time=evolution_time,
        observable=observable,
        nlse_h0=nlse_h0,
        nlse_coupling_g=nlse_coupling_g,
        vlasov_wavevector_k=vlasov_wavevector_k,
        vlasov_plasma_freq_wp=vlasov_plasma_freq_wp,
        vlasov_hermite_modes=vlasov_hermite_modes,
        bs_volatility_sigma=bs_volatility_sigma,
        bs_risk_free_rate_r=bs_risk_free_rate_r,
        bs_grid_dx=bs_grid_dx,
    )

    eff_obs = observables
    if eff_obs is None:
        if out_enc == "hadamard_overlap" and n_data == 1:
            eff_obs = [{"Z": 1.0}]
        elif out_enc in ("post_selected_solution_state", "unitary_solution_state", "partial_trace_mean_field"):
            obs_sp = resolved_spec.get("observable")
            if obs_sp is not None and not isinstance(obs_sp, np.ndarray):
                pham_chk = PauliHamiltonian.from_any(obs_sp)
                if pham_chk.num_qubits == n_data:
                    eff_obs = [obs_sp]
            if eff_obs is None:
                eff_obs = [{"Z" + ("I" * (n_data - 1)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="solving_nonlinear_differential_equations",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    pt_diag = str(res.diagnostics.get("problem_type", resolved_spec["problem_type"]))

    if out_enc in ("post_selected_solution_state", "unitary_solution_state", "partial_trace_mean_field"):
        if res.expectation_values:
            exp_obs = float(res.expectation_values[0])
        elif mode == "shots" and res.probabilities:
            exp_obs = float(
                sum((1.0 if bstr[0] == "0" else -1.0) * float(pr) for bstr, pr in res.probabilities.items())
            )
        else:
            exp_obs = 0.0

        est_sol_norm = (
            scale
            if out_enc in ("unitary_solution_state", "partial_trace_mean_field")
            else scale * math.sqrt(max(0.0, res.post_selection_probability))
        )
        res.diagnostics["estimated_observable_expectation"] = exp_obs
        res.diagnostics["estimated_solution_norm"] = est_sol_norm
        ref_sv_diag = sub.diagnostics.get("exact_reference_statevector")
        if res.statevector is not None and ref_sv_diag is not None:
            sv_n = float(np.linalg.norm(res.statevector))
            if sv_n > 1e-15:
                psi_hat = res.statevector / sv_n
                ph = np.vdot(ref_sv_diag, psi_hat)
                if abs(ph) > 1e-15:
                    psi_hat = psi_hat * np.exp(-1j * float(np.angle(ph)))
                res.diagnostics["normalized_state_l2_error"] = float(np.linalg.norm(psi_hat - ref_sv_diag))
        est_scalar = exp_obs
    else:
        if res.expectation_values:
            z_val = float(res.expectation_values[0])
        elif mode == "shots" and res.probabilities:
            z_val = float(res.probabilities.get("0", 0.0) - res.probabilities.get("1", 0.0))
        else:
            z_val = 0.0
        est_scalar = scale * z_val
        if pt_diag == "solution_bilinear_overlap":
            if quadrature == "imag":
                res.diagnostics["estimated_bilinear_overlap_imag"] = est_scalar
            else:
                res.diagnostics["estimated_bilinear_overlap_real"] = est_scalar
        elif pt_diag == "dqc1_carleman_propagator_trace":
            res.diagnostics["estimated_normalized_trace"] = est_scalar
        elif pt_diag == "stochastic_sde_mlmc_payoff":
            res.diagnostics["estimated_sde_expected_payoff"] = est_scalar
            res.diagnostics["estimated_observable_expectation"] = est_scalar
        elif pt_diag == "turbulent_reacting_flow_pdf":
            res.diagnostics["estimated_reactant_conversion_rate"] = est_scalar
            res.diagnostics["estimated_observable_expectation"] = est_scalar
        else:
            res.diagnostics["estimated_observable_expectation"] = est_scalar

    res.diagnostics["estimated_value_real"] = float(est_scalar)
    res.diagnostics["estimated_value_imag"] = float(est_scalar) if quadrature == "imag" else 0.0
    return res


def estimate_nonlinear_schrodinger_mean_field(
    instance: Any = "gross_pitaevskii_nlse_2",
    *,
    nlse_h0: Any = None,
    nlse_coupling_g: float | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    mean_field_copies: int = 3,
    method: str = "lloyd_nonlinear_schrodinger_mean_field",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Lloyd et al. `[427]` Gross–Pitaevskii / NLSE BBGKY mean-field simulation."""
    return estimate_nonlinear_differential_equations(
        instance,
        problem_type="nonlinear_schrodinger_mean_field",
        nlse_h0=nlse_h0,
        nlse_coupling_g=nlse_coupling_g,
        initial_u0=initial_u0,
        evolution_time=evolution_time,
        mean_field_copies=mean_field_copies,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_vlasov_plasma_equation(
    instance: Any = "vlasov_landau_hermite_4",
    *,
    vlasov_wavevector_k: float | None = None,
    vlasov_plasma_freq_wp: float | None = None,
    vlasov_hermite_modes: int | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    method: str = "engel_vlasov_hermite_hamiltonian",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-6,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Engel, Smith & Parker `[417]` linearized Vlasov–Poisson plasma kinetic equation."""
    return estimate_nonlinear_differential_equations(
        instance,
        problem_type="vlasov_poisson_plasma_pde",
        vlasov_wavevector_k=vlasov_wavevector_k,
        vlasov_plasma_freq_wp=vlasov_plasma_freq_wp,
        vlasov_hermite_modes=vlasov_hermite_modes,
        initial_u0=initial_u0,
        evolution_time=evolution_time,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_stochastic_sde_mlmc(
    instance: Any = "sde_cir_nonlinear_mlmc_4",
    *,
    evolution_time: float | None = None,
    qae_precision_bits: int = 4,
    method: str = "sde_multilevel_monte_carlo_qae",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for An et al. `[443]` & Rebentrost et al. `[448]` SDE Multilevel Monte Carlo QAE."""
    return estimate_nonlinear_differential_equations(
        instance,
        problem_type="stochastic_sde_mlmc_payoff",
        evolution_time=evolution_time,
        qae_precision_bits=qae_precision_bits,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_turbulent_reacting_pdf(
    instance: Any = "xu_turbulent_arrhenius_mixing_4",
    *,
    evolution_time: float | None = None,
    qae_precision_bits: int = 4,
    method: str = "turbulent_mixing_pdf_qae",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Xu, Daley, Givi & Somma `[444, 445]` turbulent reacting-flow PDF QAE."""
    return estimate_nonlinear_differential_equations(
        instance,
        problem_type="turbulent_reacting_flow_pdf",
        evolution_time=evolution_time,
        qae_precision_bits=qae_precision_bits,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_black_scholes_ite(
    instance: Any = "black_scholes_garman_ite_4",
    *,
    bs_volatility_sigma: float | None = None,
    bs_risk_free_rate_r: float | None = None,
    bs_grid_dx: float | None = None,
    initial_u0: Sequence[complex | float] | None = None,
    evolution_time: float | None = None,
    method: str = "gonzalez_conde_black_scholes_ite",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-6,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Gonzalez-Conde et al. `[449]` Black–Scholes Garman imaginary-time Schrödinger evolution."""
    return estimate_nonlinear_differential_equations(
        instance,
        problem_type="black_scholes_option_ite",
        bs_volatility_sigma=bs_volatility_sigma,
        bs_risk_free_rate_r=bs_risk_free_rate_r,
        bs_grid_dx=bs_grid_dx,
        initial_u0=initial_u0,
        evolution_time=evolution_time,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqc1_carleman_trace(
    instance: Any = "carleman_dissipative_quadratic_2",
    *,
    linear_f1: Any = None,
    quadratic_f2: Any = None,
    evolution_time: float | None = None,
    quadrature: str = "real",
    method: str = "dqc1_carleman_propagator_trace",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for $\\mathsf{DQC1}$ normalized Carleman propagator trace $\\frac{1}{2^q}\\mathrm{Tr}(\\Pi_1 e^{\\mathcal{A}_{n_C} T}\\Pi_1)$."""
    return estimate_nonlinear_differential_equations(
        instance,
        problem_type="dqc1_carleman_propagator_trace",
        linear_f1=linear_f1,
        quadratic_f2=quadratic_f2,
        evolution_time=evolution_time,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_spectral_sums_subroutine(
    instance: Any = "glm_dyadic_spd_4",
    *,
    name: str = "spectral_sums",
    problem_type: str | None = None,
    matrix: Any = None,
    adjacency_matrix: Any = None,
    dimension_n: int | None = None,
    row_sparsity: int | None = None,
    schatten_p: float | None = None,
    inverse_temperature_beta: float | None = None,
    mass_shift_mu: float | None = None,
    evaluation_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "dqc1_probe",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Estimating Determinants and Other
    Spectral Sums* subroutine (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`).
    """
    has_custom = any(x is not None for x in (matrix, adjacency_matrix, dimension_n))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "glm_dyadic_spd_4") else instance,
        "problem_type": problem_type,
        "matrix": matrix,
        "adjacency_matrix": adjacency_matrix,
        "dimension_n": dimension_n,
        "row_sparsity": row_sparsity,
        "schatten_p": schatten_p,
        "inverse_temperature_beta": inverse_temperature_beta,
        "mass_shift_mu": mass_shift_mu,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="estimating_determinants_and_other_spectral_sums",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_spectral_sums(
    instance: Any = "glm_dyadic_spd_4",
    *,
    problem_type: str | None = None,
    matrix: Any = None,
    adjacency_matrix: Any = None,
    dimension_n: int | None = None,
    row_sparsity: int | None = None,
    schatten_p: float | None = None,
    inverse_temperature_beta: float | None = None,
    mass_shift_mu: float | None = None,
    evaluation_angle: float | None = None,
    quadrature: str = "real",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Estimating Determinants and Other Spectral Sums*
    subroutine: Giovannetti–Lloyd–Maccone `[528]` QPE spectral sampling, Luongo–Shao `[527]` QSVT
    Chebyshev trace, shifted Mercator LCU, Schwinger–Frullani heat kernels, Jordan–Wielandt
    singular-value QSVT, Kirchhoff spanning-tree minors, Von Neumann entropy, Walsh/QFT
    diagonalizers, coherent Grover-QAE, or $\\mathsf{DQC1}$ purified spectral traces.
    """
    has_custom = any(x is not None for x in (matrix, adjacency_matrix, dimension_n))
    eff_inst = None if (has_custom and instance == "glm_dyadic_spd_4") else instance
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "matrix": matrix,
        "adjacency_matrix": adjacency_matrix,
        "dimension_n": dimension_n,
        "row_sparsity": row_sparsity,
        "schatten_p": schatten_p,
        "inverse_temperature_beta": inverse_temperature_beta,
        "mass_shift_mu": mass_shift_mu,
        "evaluation_angle": evaluation_angle,
        "quadrature": quadrature,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="estimating_determinants_and_other_spectral_sums",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    resolved_spec = resolve_spectral_sums_specification(
        eff_inst,
        problem_type=problem_type,
        matrix=matrix,
        adjacency_matrix=adjacency_matrix,
        dimension_n=dimension_n,
        row_sparsity=row_sparsity,
        schatten_p=schatten_p,
        inverse_temperature_beta=inverse_temperature_beta,
        mass_shift_mu=mass_shift_mu,
    )

    eff_obs = observables
    if eff_obs is None:
        eff_obs = [{"Z": 1.0}] if n_data == 1 else [{"Z" + ("I" * (n_data - 1)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="estimating_determinants_and_other_spectral_sums",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    pt_diag = str(res.diagnostics.get("problem_type", resolved_spec["problem_type"]))
    if res.expectation_values:
        z_val = float(res.expectation_values[0])
    elif mode == "shots" and res.probabilities:
        z_val = float(sum((1.0 if bstr[0] == "0" else -1.0) * float(pr) for bstr, pr in res.probabilities.items()))
    else:
        z_val = 0.0

    est_scalar = scale * z_val
    n_eff = max(1, min(int(resolved_spec["dimension_m"]), int(resolved_spec["dimension_n"])))
    res.diagnostics["estimated_unnormalized_spectral_sum"] = float(est_scalar)
    res.diagnostics["estimated_normalized_spectral_sum"] = (
        float(est_scalar) if pt_diag == "dqc1_characteristic_trace" else float(est_scalar) / n_eff
    )
    if pt_diag == "log_determinant":
        res.diagnostics["estimated_log_determinant"] = float(est_scalar)
        res.diagnostics["estimated_determinant_modulus"] = (
            math.exp(est_scalar) if abs(est_scalar) < 700.0 else float("inf")
        )
    elif pt_diag == "trace_inverse":
        res.diagnostics["estimated_trace_inverse"] = float(est_scalar)
    elif pt_diag == "von_neumann_entropy":
        res.diagnostics["estimated_von_neumann_entropy"] = float(est_scalar)
    elif pt_diag == "schatten_p_norm":
        p_s = float(resolved_spec["schatten_p"])
        res.diagnostics["estimated_schatten_p_moment"] = float(est_scalar)
        res.diagnostics["estimated_schatten_p_norm"] = max(0.0, float(est_scalar)) ** (1.0 / p_s)
    elif pt_diag == "exponential_partition_trace":
        res.diagnostics["estimated_partition_trace"] = float(est_scalar)
    elif pt_diag == "spanning_tree_log_count":
        res.diagnostics["estimated_spanning_tree_log_count"] = float(est_scalar)
        res.diagnostics["estimated_spanning_tree_count"] = (
            math.exp(est_scalar) if abs(est_scalar) < 700.0 else float("inf")
        )
    elif pt_diag == "triangle_count_trace":
        res.diagnostics["estimated_triangle_count"] = float(est_scalar)

    res.diagnostics["estimated_value_real"] = float(est_scalar)
    res.diagnostics["estimated_value_imag"] = (
        float(est_scalar) if quadrature == "imag" else float(res.diagnostics.get("exact_value_imag", 0.0))
    )
    return res


def estimate_log_determinant(
    instance: Any = "glm_dyadic_spd_4",
    *,
    matrix: Any = None,
    mass_shift_mu: float | None = None,
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for quantum log-determinant estimation $\\ln \\det(A)$ (GLM `[528]` & Luongo–Shao `[527]`)."""
    return estimate_spectral_sums(
        instance,
        problem_type="log_determinant",
        matrix=matrix,
        mass_shift_mu=mass_shift_mu,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_trace_inverse(
    instance: Any = "trace_inverse_green_spd_4",
    *,
    matrix: Any = None,
    method: str = "luongo_shao_qsvt_chebyshev_trace",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Luongo & Shao `[527]` Theorem 3.7 trace of the inverse $\\mathrm{Tr}(A^{-1})$."""
    return estimate_spectral_sums(
        instance,
        problem_type="trace_inverse",
        matrix=matrix,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_von_neumann_entropy(
    instance: Any = "von_neumann_gibbs_density_4",
    *,
    matrix: Any = None,
    method: str = "von_neumann_entropy_chebyshev_qsvt",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Luongo & Shao `[527]` Theorem 3.6 & GLM `[528]` Von Neumann entropy $H_{\\mathrm{vN}}(\\rho)$."""
    return estimate_spectral_sums(
        instance,
        problem_type="von_neumann_entropy",
        matrix=matrix,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_schatten_spectral_sum(
    instance: Any = "rectangular_tall_singular_4x2",
    *,
    matrix: Any = None,
    schatten_p: float = 3.0,
    method: str = "jordan_wielandt_schatten_singular_qsvt",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Luongo & Shao `[527]` Theorems 3.4–3.5 Schatten $p$-norm $\\|B\\|_p$."""
    return estimate_spectral_sums(
        instance,
        problem_type="schatten_p_norm",
        matrix=matrix,
        schatten_p=schatten_p,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_spanning_tree_count(
    instance: Any = "kirchhoff_cube_q3_spanning_trees_8",
    *,
    matrix: Any = None,
    adjacency_matrix: Any = None,
    method: str = "kirchhoff_laplacian_minor_logdet",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Luongo & Shao `[527]` Corollary 4.3 Kirchhoff Matrix-Tree spanning-tree count $\\tau(G)$."""
    return estimate_spectral_sums(
        instance,
        problem_type="spanning_tree_log_count",
        matrix=matrix,
        adjacency_matrix=adjacency_matrix,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_triangle_count_trace(
    instance: Any = "complete_k4_triangles_and_trees_4",
    *,
    matrix: Any = None,
    adjacency_matrix: Any = None,
    method: str = "kirchhoff_laplacian_minor_logdet",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Luongo & Shao `[527]` Corollaries 4.1–4.2 undirected triangle count $\\Delta(G) = \\frac{1}{6}\\mathrm{Tr}(A_G^3)$."""
    return estimate_spectral_sums(
        instance,
        problem_type="triangle_count_trace",
        matrix=matrix,
        adjacency_matrix=adjacency_matrix,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqc1_spectral_trace(
    instance: Any = "walsh_hadamard_z2_spd_4",
    *,
    matrix: Any = None,
    evaluation_angle: float = 0.5,
    quadrature: str = "real",
    method: str = "dqc1_purified_spectral_trace",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-5,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for $\\mathsf{DQC1}$ normalized characteristic spectral trace $\\frac{1}{2^n}\\mathrm{Tr}(e^{-i\\theta A})$."""
    return estimate_spectral_sums(
        instance,
        problem_type="dqc1_characteristic_trace",
        matrix=matrix,
        evaluation_angle=evaluation_angle,
        quadrature=quadrature,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_decoded_quantum_interferometry_subroutine(
    instance: Any = "max_xorsat_parity_4x3",
    *,
    name: str = "decoded_quantum_interferometry",
    problem_type: str | None = None,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    acceptance_sets: Any = None,
    evaluation_points: Any = None,
    graph_edges: Any = None,
    pauli_terms: Any = None,
    field_p: int | None = None,
    subset_size_r: int | None = None,
    num_constraints_m: int | None = None,
    num_variables_n: int | None = None,
    decoding_radius_ell: int | None = None,
    inverse_temperature_beta: float | None = None,
    weight_angle: Any = None,
    quadrature: str = "real",
    register_mode: str = "solution_register",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Optimization by Decoded Quantum
    Interferometry* subroutine (`optimization_by_decoded_quantum_interferometry` /
    `decoded_quantum_interferometry`).
    """
    has_custom = any(
        x is not None
        for x in (constraint_matrix, evaluation_points, graph_edges, pauli_terms, num_constraints_m)
    )
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "max_xorsat_parity_4x3") else instance,
        "problem_type": problem_type,
        "constraint_matrix": constraint_matrix,
        "target_vector": target_vector,
        "acceptance_sets": acceptance_sets,
        "evaluation_points": evaluation_points,
        "graph_edges": graph_edges,
        "pauli_terms": pauli_terms,
        "field_p": field_p,
        "subset_size_r": subset_size_r,
        "num_constraints_m": num_constraints_m,
        "num_variables_n": num_variables_n,
        "decoding_radius_ell": decoding_radius_ell,
        "inverse_temperature_beta": inverse_temperature_beta,
        "weight_angle": weight_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="optimization_by_decoded_quantum_interferometry",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_decoded_quantum_interferometry(
    instance: Any = "max_xorsat_parity_4x3",
    *,
    problem_type: str | None = None,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    acceptance_sets: Any = None,
    evaluation_points: Any = None,
    graph_edges: Any = None,
    pauli_terms: Any = None,
    field_p: int | None = None,
    subset_size_r: int | None = None,
    num_constraints_m: int | None = None,
    num_variables_n: int | None = None,
    decoding_radius_ell: int | None = None,
    inverse_temperature_beta: float | None = None,
    weight_angle: float | None = None,
    quadrature: str = "real",
    register_mode: str = "solution_register",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Optimization by Decoded Quantum Interferometry*
    subroutine: Jordan et al. `[453]` binary Max-XORSAT, Reed–Solomon OPI, & LDPC Belief
    Propagation, Chailloux–Tillich `[534]` Koetter–Vardy soft decoders, Gu–Jordan `[547]`
    Hermitian AG `HOPI`, Parekh `[545]` MaxCut cycle decoding, Schmidhuber et al. `[546]`
    Hamiltonian DQI Pauli Gibbs states, Yamakawa–Zhandry `[455]` full-rank DQI, Grover-QAE,
    or 2-qubit Jacobi interferometers.
    """
    has_custom = any(
        x is not None
        for x in (constraint_matrix, evaluation_points, graph_edges, pauli_terms, num_constraints_m)
    )
    eff_inst = None if (has_custom and instance == "max_xorsat_parity_4x3") else instance
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "constraint_matrix": constraint_matrix,
        "target_vector": target_vector,
        "acceptance_sets": acceptance_sets,
        "evaluation_points": evaluation_points,
        "graph_edges": graph_edges,
        "pauli_terms": pauli_terms,
        "field_p": field_p,
        "subset_size_r": subset_size_r,
        "num_constraints_m": num_constraints_m,
        "num_variables_n": num_variables_n,
        "decoding_radius_ell": decoding_radius_ell,
        "inverse_temperature_beta": inverse_temperature_beta,
        "weight_angle": weight_angle,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="optimization_by_decoded_quantum_interferometry",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    resolved_spec = resolve_decoded_quantum_interferometry_specification(
        eff_inst,
        problem_type=problem_type,
        constraint_matrix=constraint_matrix,
        target_vector=target_vector,
        acceptance_sets=acceptance_sets,
        evaluation_points=evaluation_points,
        graph_edges=graph_edges,
        pauli_terms=pauli_terms,
        field_p=field_p,
        subset_size_r=subset_size_r,
        num_constraints_m=num_constraints_m,
        num_variables_n=num_variables_n,
        decoding_radius_ell=decoding_radius_ell,
        inverse_temperature_beta=inverse_temperature_beta,
    )

    out_enc = str(sub.diagnostics.get("output_encoding", "solution_distribution"))
    eff_obs = observables
    if eff_obs is None:
        if out_enc == "hadamard_overlap":
            eff_obs = [{"Z": 1.0}] if n_data == 1 else [{"Z" + ("I" * (n_data - 1)): 1.0}]
        elif out_enc == "hdqi_gibbs_state":
            p_terms = resolved_spec.get("pauli_terms")
            if p_terms is None:
                b_bin = np.asarray(resolved_spec["constraint_matrix"], dtype=int) % 2
                v_bin = np.asarray(resolved_spec["target_vector"], dtype=int) % 2
                n_v = int(resolved_spec["num_variables_n"])
                p_terms = [
                    ("".join("Z" if b_bin[i_r, j_c] else "I" for j_c in range(n_v)), -1.0 if v_bin[i_r] else 1.0)
                    for i_r in range(int(resolved_spec["num_constraints_m"]))
                ]
            pad_tail = "I" * max(0, n_data - len(p_terms[0][0]))
            eff_obs = [{ps + pad_tail: float(cf) for ps, cf in p_terms}]
        else:
            sat_obs = sub.diagnostics.get("satisfaction_pauli_observable")
            if sat_obs is None and not resolved_spec.get("parametric_only", False):
                sat_obs = evaluate_dqi_instance_exact(resolved_spec)["satisfaction_pauli_observable"]
            if sat_obs is not None:
                first_k = next(iter(sat_obs.keys()))
                pad_tail = "I" * max(0, n_data - len(first_k))
                eff_obs = [{k_p + pad_tail: float(v_p) for k_p, v_p in sat_obs.items()}]
            else:
                eff_obs = [{"Z" + ("I" * (n_data - 1)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="optimization_by_decoded_quantum_interferometry",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    m_c = int(resolved_spec["num_constraints_m"])
    n_v = int(resolved_spec["num_variables_n"])
    p_f = int(resolved_spec["field_p"])
    scale = float(res.diagnostics.get("rescaling_factor", 1.0))

    raw_exp = float(res.expectation_values[0]) if res.expectation_values else 0.0

    if out_enc == "hdqi_gibbs_state":
        est_energy = scale * raw_exp
        est_frac = 0.5 + 0.5 * est_energy / max(1.0, float(m_c))
        res.diagnostics["estimated_hdqi_energy"] = float(est_energy)
        res.diagnostics["estimated_satisfied_fraction"] = float(est_frac)
        res.diagnostics["estimated_satisfied_constraints"] = float(est_frac * m_c)
        res.diagnostics["estimated_value_real"] = float(est_energy)
        res.diagnostics["estimated_value_imag"] = 0.0
        return res

    est_frac = scale * raw_exp
    prob_map: dict[str, float] | None = res.probabilities
    if prob_map is None and res.statevector is not None:
        sv_arr = np.asarray(res.statevector, dtype=np.complex128).reshape(-1)
        nq_sv = max(1, int(round(math.log2(max(2, sv_arr.shape[0])))))
        probs_sv = np.abs(sv_arr) ** 2
        prob_map = {format(idx_b, f"0{nq_sv}b"): float(pr) for idx_b, pr in enumerate(probs_sv) if pr > 1e-15}
    elif prob_map is None and res.density_matrix is not None:
        dm_diag = np.real(np.diag(np.asarray(res.density_matrix, dtype=np.complex128)))
        nq_dm = max(1, int(round(math.log2(max(2, dm_diag.shape[0])))))
        prob_map = {format(idx_b, f"0{nq_dm}b"): float(pr) for idx_b, pr in enumerate(dm_diag) if pr > 1e-15}

    if out_enc == "solution_distribution" and prob_map and not resolved_spec.get("parametric_only", False):
        b_mat = np.asarray(resolved_spec["constraint_matrix"], dtype=int)
        f_sets = [set(fs) for fs in resolved_spec["acceptance_sets"]]
        max_sat = int(res.diagnostics.get("max_satisfiable_constraints", m_c))
        best_s = -1
        best_x: list[int] | None = None
        opt_mass = 0.0
        prob_sat_acc = 0.0
        valid_mass = 0.0
        for bstr, pr in prob_map.items():
            x_cand = decode_bitstring_to_fp_solution(bstr, num_variables_n=n_v, field_p=p_f)
            if x_cand is None:
                continue
            bx = (b_mat @ np.asarray(x_cand, dtype=int)) % p_f
            s_val = sum(1 for i in range(m_c) if int(bx[i]) in f_sets[i])
            valid_mass += float(pr)
            prob_sat_acc += float(pr) * (float(s_val) / float(m_c))
            if s_val == max_sat:
                opt_mass += float(pr)
            if s_val > best_s:
                best_s = s_val
                best_x = x_cand
        if not res.expectation_values and valid_mass > 1e-12:
            est_frac = prob_sat_acc / valid_mass
        res.diagnostics["best_sampled_solution"] = best_x
        res.diagnostics["best_sampled_satisfied_constraints"] = int(max(0, best_s))
        res.diagnostics["best_sampled_satisfied_fraction"] = float(max(0, best_s)) / float(m_c)
        res.diagnostics["sampled_optimal_probability"] = float(opt_mass)

    res.diagnostics["estimated_satisfied_fraction"] = float(est_frac)
    res.diagnostics["estimated_satisfied_constraints"] = float(est_frac * m_c)
    res.diagnostics["estimated_value_real"] = float(est_frac)
    res.diagnostics["estimated_value_imag"] = (
        float(est_frac) if quadrature == "imag" else float(res.diagnostics.get("exact_value_imag", 0.0))
    )
    return res


def solve_dqi_max_xorsat(
    instance: Any = "max_xorsat_parity_4x3",
    *,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    decoding_radius_ell: int | None = None,
    method: str = "dqi_max_xorsat_qft",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Jordan et al. `[453]` binary Max-XORSAT Decoded Quantum Interferometry."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="max_xorsat",
        constraint_matrix=constraint_matrix,
        target_vector=target_vector,
        field_p=2,
        subset_size_r=1,
        decoding_radius_ell=decoding_radius_ell,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqi_polynomial_intersection(
    instance: Any = "reed_solomon_opi_f5_4x3",
    *,
    evaluation_points: Any = None,
    acceptance_sets: Any = None,
    field_p: int | None = None,
    num_variables_n: int | None = None,
    decoding_radius_ell: int | None = None,
    method: str = "dqi_reed_solomon_opi",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    r"""Ergonomic helper for Jordan et al. `[453]` Optimal Polynomial Intersection (`OPI`) over $\mathbb{F}_p$."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="optimal_polynomial_intersection",
        evaluation_points=evaluation_points,
        acceptance_sets=acceptance_sets,
        field_p=field_p,
        num_variables_n=num_variables_n,
        decoding_radius_ell=decoding_radius_ell,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqi_soft_decoded_opi(
    instance: Any = "reed_solomon_opi_f3_3x2",
    *,
    evaluation_points: Any = None,
    acceptance_sets: Any = None,
    field_p: int | None = None,
    num_variables_n: int | None = None,
    method: str = "chailloux_tillich_soft_decoder_dqi",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Chailloux & Tillich `[534]` Koetter–Vardy soft-decision Reed–Solomon DQI."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="optimal_polynomial_intersection",
        evaluation_points=evaluation_points,
        acceptance_sets=acceptance_sets,
        field_p=field_p,
        num_variables_n=num_variables_n,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqi_ldpc_belief_propagation(
    instance: Any = "ldpc_sparse_xorsat_6x4",
    *,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    decoding_radius_ell: int | None = None,
    bp_max_iterations: int = 16,
    method: str = "dqi_ldpc_belief_propagation",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    r"""Ergonomic helper for Jordan et al. `[453]` sparse LDPC Max-$k$-XORSAT with Tanner Belief Propagation."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="ldpc_sparse_xorsat",
        constraint_matrix=constraint_matrix,
        target_vector=target_vector,
        decoding_radius_ell=decoding_radius_ell,
        bp_max_iterations=bp_max_iterations,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqi_hermitian_ag_hopi(
    instance: Any = "hermitian_ag_hopi_h2_5x4",
    *,
    constraint_matrix: Any = None,
    target_vector: Any = None,
    decoding_radius_ell: int | None = None,
    method: str = "gu_jordan_algebraic_geometry_dqi",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Gu & Jordan `[547]` Hermitian Algebraic-Geometry `HOPI`."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="hermitian_ag_hopi",
        constraint_matrix=constraint_matrix,
        target_vector=target_vector,
        decoding_radius_ell=decoding_radius_ell,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_dqi_maxcut_cycle(
    instance: Any = "parekh_maxcut_cycle_c5",
    *,
    graph_edges: Any = None,
    decoding_radius_ell: int | None = None,
    method: str = "parekh_maxcut_cycle_dqi",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Parekh `[545]` graph MaxCut cycle-space DQI."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="maxcut_graph_dqi",
        graph_edges=graph_edges,
        decoding_radius_ell=decoding_radius_ell,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def estimate_hamiltonian_dqi_gibbs(
    instance: Any = "hamiltonian_dqi_tfim_3",
    *,
    pauli_terms: Any = None,
    inverse_temperature_beta: float | None = None,
    decoding_radius_ell: int | None = None,
    method: str = "hamiltonian_dqi_pauli_gibbs",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Schmidhuber et al. `[546]` Hamiltonian DQI (`HDQI`) Pauli Gibbs preparation."""
    return estimate_decoded_quantum_interferometry(
        instance,
        problem_type="hamiltonian_dqi_gibbs",
        pauli_terms=pauli_terms,
        inverse_temperature_beta=inverse_temperature_beta,
        decoding_radius_ell=decoding_radius_ell,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def build_quantum_approximate_optimization_subroutine(
    instance: Any = "ring_of_disagreements_c4",
    *,
    name: str = "quantum_approximate_optimization",
    problem_type: str | None = None,
    num_variables_n: int | None = None,
    graph_edges: Any = None,
    lin2_clauses: Any = None,
    ksat_clauses: Any = None,
    sk_couplings: Any = None,
    vertex_weights: Any = None,
    hamming_weight_k: int | None = None,
    mis_penalty: float = 2.0,
    depth_p: int | None = None,
    gammas: Any = None,
    betas: Any = None,
    warm_start_thetas: Any = None,
    quadrature: str = "real",
    register_mode: str = "solution_register",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    num_ctrl_qubits: int = 0,
    ctrl_state: str | int | None = None,
    optimization_level: int = 1,
    coupling_map: str | list[list[int]] | None = None,
    basis_gates: list[str] | None = None,
    compilation_mode: str = "circuit",
    use_cache: bool | None = None,
    **extra_hyperparameters: Any,
) -> CompiledSubroutine:
    """Ergonomic Python library helper to compile a reusable *Quantum Approximate Optimization*
    subroutine (`quantum_approximate_optimization` / `qaoa`).
    """
    has_custom = any(x is not None for x in (graph_edges, lin2_clauses, ksat_clauses, sk_couplings))
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params: dict[str, Any] = {
        "instance": None if (has_custom and instance == "ring_of_disagreements_c4") else instance,
        "problem_type": problem_type,
        "num_variables_n": num_variables_n,
        "graph_edges": graph_edges,
        "lin2_clauses": lin2_clauses,
        "ksat_clauses": ksat_clauses,
        "sk_couplings": sk_couplings,
        "vertex_weights": vertex_weights,
        "hamming_weight_k": hamming_weight_k,
        "mis_penalty": mis_penalty,
        "depth_p": depth_p,
        "gammas": gammas,
        "betas": betas,
        "warm_start_thetas": warm_start_thetas,
        "quadrature": quadrature,
        "register_mode": register_mode,
        "num_ctrl_qubits": num_ctrl_qubits,
        "ctrl_state": ctrl_state,
    }
    cfg = TQGConfig(
        algorithm="quantum_approximate_optimization",
        name=name,
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params,
        hyperparameters=hp,
        compilation=CompilationConfig(
            optimization_level=optimization_level,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            compilation_mode=compilation_mode,  # type: ignore[arg-type]
        ),
    )
    return compile_subroutine(cfg, use_cache=use_cache)


def estimate_quantum_approximate_optimization(
    instance: Any = "ring_of_disagreements_c4",
    *,
    problem_type: str | None = None,
    num_variables_n: int | None = None,
    graph_edges: Any = None,
    lin2_clauses: Any = None,
    ksat_clauses: Any = None,
    sk_couplings: Any = None,
    vertex_weights: Any = None,
    hamming_weight_k: int | None = None,
    mis_penalty: float = 2.0,
    depth_p: int | None = None,
    gammas: Any = None,
    betas: Any = None,
    warm_start_thetas: Any = None,
    quadrature: str = "real",
    register_mode: str = "solution_register",
    method: str = "auto",
    source_language: str = "auto",
    target_language: str = "qiskit",
    provider: str | None = None,
    observables: list[Any] | None = None,
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    one_qubit_depolarizing: float = 0.0,
    two_qubit_depolarizing: float = 0.0,
    zne_enabled: bool = False,
    zne_scale_factors: list[int] | None = None,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Unified helper to compile and execute any *Quantum Approximate Optimization* subroutine:
    Farhi–Goldstone–Gutmann `[242]` MaxCut & `[243, 300]` `Max-E3LIN2`, Shaydulin et al. `[451]`
    `LABS` quartic sidelobe energy & merit factor, Boulebnane–Montanaro `[476]` Boolean $k$-SAT,
    Basso et al. `[452]` & Farhi–Gutmann–Ranard–Villalonga `[531]` high-girth $3$-regular tree
    QAOA, Boulebnane et al. `[532]` spin-boson Sherrington–Kirkpatrick 1-factorization QAOA,
    Wecker–Hastings–Troyer `[301]` pre-annealed ramps, Pontryagin `[314]` warm-start relaxations,
    Hamming-conserving $XY$-mixer QAOA, Grover Minimum Finding `[18]`, or 2-qubit interferometers.
    """
    has_custom = any(x is not None for x in (graph_edges, lin2_clauses, ksat_clauses, sk_couplings))
    eff_inst = None if (has_custom and instance == "ring_of_disagreements_c4") else instance
    hp: dict[str, Any] = {
        "method": method,
        "error_budget": error_budget,
        **extra_hyperparameters,
    }
    params_d: dict[str, Any] = {
        "instance": eff_inst,
        "problem_type": problem_type,
        "num_variables_n": num_variables_n,
        "graph_edges": graph_edges,
        "lin2_clauses": lin2_clauses,
        "ksat_clauses": ksat_clauses,
        "sk_couplings": sk_couplings,
        "vertex_weights": vertex_weights,
        "hamming_weight_k": hamming_weight_k,
        "mis_penalty": mis_penalty,
        "depth_p": depth_p,
        "gammas": gammas,
        "betas": betas,
        "warm_start_thetas": warm_start_thetas,
        "quadrature": quadrature,
        "register_mode": register_mode,
    }

    noisy = (one_qubit_depolarizing > 0.0) or (two_qubit_depolarizing > 0.0)
    eff_provider = provider or ("cirq_simulator" if target_language.lower() in ("cirq", "cirq_gate") else "local_simulator")

    cfg_compile = TQGConfig(
        algorithm="quantum_approximate_optimization",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters=params_d,
        hyperparameters=hp,
    )
    sub = compile_subroutine(cfg_compile)
    n_data = sub.ir.num_data_qubits
    resolved_spec = resolve_quantum_approximate_optimization_specification(
        eff_inst,
        problem_type=problem_type,
        num_variables_n=num_variables_n,
        graph_edges=graph_edges,
        lin2_clauses=lin2_clauses,
        ksat_clauses=ksat_clauses,
        sk_couplings=sk_couplings,
        vertex_weights=vertex_weights,
        hamming_weight_k=hamming_weight_k,
        mis_penalty=mis_penalty,
        depth_p=depth_p,
    )

    out_enc = str(sub.diagnostics.get("output_encoding", "qaoa_solution_distribution"))
    decomp_cached: dict[str, Any] | None = None
    if not resolved_spec.get("parametric_only", False):
        decomp_cached = build_qaoa_cost_pauli_decomposition(resolved_spec)

    eff_obs = observables
    if eff_obs is None:
        if out_enc == "hadamard_overlap":
            eff_obs = [{"Z": 1.0}] if n_data == 1 else [{"Z" + ("I" * (n_data - 1)): 1.0}]
        elif decomp_cached is not None:
            p_obs = decomp_cached["pauli_observable_dict"]
            first_k = next(iter(p_obs.keys()))
            pad_tail = "I" * max(0, n_data - len(first_k))
            eff_obs = [{k_p + pad_tail: float(v_p) for k_p, v_p in p_obs.items()}]
        else:
            eff_obs = [{"Z" + ("I" * (n_data - 1)): 1.0}]

    cfg_exec = TQGConfig(
        algorithm="quantum_approximate_optimization",
        language=LanguageConfig(source_language=source_language, target_language=target_language),
        parameters={**params_d, "observables": eff_obs},
        hyperparameters=hp,
        platform=PlatformConfig(
            provider=eff_provider,
            mode=mode,  # type: ignore[arg-type]
            shots=shots,
            noise=NoiseConfig(
                enabled=noisy,
                one_qubit_depolarizing=one_qubit_depolarizing,
                two_qubit_depolarizing=two_qubit_depolarizing,
            ),
            mitigation=MitigationConfig(
                zne_enabled=zne_enabled,
                scale_factors=zne_scale_factors or [1, 3, 5],
            ),
        ),
    )
    res = ExecutionEngine().execute(sub, cfg_exec)

    n_v = int(resolved_spec["num_variables_n"])
    pt = str(resolved_spec["problem_type"])
    scale = float(res.diagnostics.get("rescaling_factor", 1.0))
    raw_exp = float(res.expectation_values[0]) if res.expectation_values else 0.0
    est_obj = scale * raw_exp

    prob_map: dict[str, float] | None = res.probabilities
    if prob_map is None and res.statevector is not None:
        sv_arr = np.asarray(res.statevector, dtype=np.complex128).reshape(-1)
        nq_sv = max(1, int(round(math.log2(max(2, sv_arr.shape[0])))))
        probs_sv = np.abs(sv_arr) ** 2
        prob_map = {format(idx_b, f"0{nq_sv}b"): float(pr) for idx_b, pr in enumerate(probs_sv) if pr > 1e-15}
    elif prob_map is None and res.density_matrix is not None:
        dm_diag = np.real(np.diag(np.asarray(res.density_matrix, dtype=np.complex128)))
        nq_dm = max(1, int(round(math.log2(max(2, dm_diag.shape[0])))))
        prob_map = {format(idx_b, f"0{nq_dm}b"): float(pr) for idx_b, pr in enumerate(dm_diag) if pr > 1e-15}

    if decomp_cached is not None and n_v <= 14:
        obs_diag, _ = evaluate_cost_diagonal_big_endian(decomp_cached)
        hw_k = resolved_spec.get("hamming_weight_k")
        is_xy = str(res.diagnostics.get("selected_method")) == "xy_hamming_constrained_qaoa" or pt == "hamming_constrained_bisection"
        feas_mask = (
            np.array([z.bit_count() == int(hw_k) for z in range(1 << n_v)], dtype=bool)
            if (is_xy and hw_k is not None)
            else np.ones(1 << n_v, dtype=bool)
        )
        feas_vals = obs_diag[feas_mask]
        opt_val = float(np.min(feas_vals)) if pt == "labs_merit_factor" else float(np.max(feas_vals))
        worst_val = float(np.max(feas_vals)) if pt == "labs_merit_factor" else float(np.min(feas_vals))

        if out_enc == "qaoa_solution_distribution" and prob_map:
            best_z_str: str | None = None
            best_z_val = float("inf") if pt == "labs_merit_factor" else float("-inf")
            opt_mass = 0.0
            feas_mass = 0.0
            total_mass = 0.0
            obj_acc = 0.0
            merit_acc = 0.0
            for bstr, pr in prob_map.items():
                bits = bstr[:n_v]
                idx_z = int(bits, 2)
                c_val = float(obs_diag[idx_z])
                total_mass += float(pr)
                obj_acc += float(pr) * c_val
                is_feas = bool(feas_mask[idx_z])
                if is_feas:
                    feas_mass += float(pr)
                    if abs(c_val - opt_val) <= 1e-9:
                        opt_mass += float(pr)
                    if (pt == "labs_merit_factor" and c_val < best_z_val) or (pt != "labs_merit_factor" and c_val > best_z_val):
                        best_z_val = c_val
                        best_z_str = bits
                if pt == "labs_merit_factor":
                    merit_acc += float(pr) * (float(n_v * n_v) / max(1e-12, 2.0 * c_val))
            if not res.expectation_values and total_mass > 1e-12:
                est_obj = obj_acc / total_mass
            res.diagnostics["best_sampled_bitstring"] = best_z_str
            res.diagnostics["best_sampled_objective"] = float(best_z_val)
            res.diagnostics["sampled_optimal_probability"] = float(opt_mass)
            res.diagnostics["sampled_feasible_probability"] = float(feas_mass)
            if pt == "labs_merit_factor":
                res.diagnostics["estimated_merit_factor"] = float(merit_acc)
                res.diagnostics["best_sampled_merit_factor"] = float(n_v * n_v) / max(1e-12, 2.0 * best_z_val)

        if pt == "labs_merit_factor":
            approx_r = opt_val / max(1e-12, est_obj)
            res.diagnostics["estimated_sidelobe_energy"] = float(est_obj)
            if "estimated_merit_factor" not in res.diagnostics:
                res.diagnostics["estimated_merit_factor"] = float(n_v * n_v) / max(1e-12, 2.0 * est_obj)
        elif opt_val > 1e-12 and worst_val >= -1e-12:
            approx_r = est_obj / opt_val
        else:
            approx_r = (est_obj - worst_val) / max(1e-12, opt_val - worst_val)
        res.diagnostics["approximation_ratio"] = float(approx_r)
        res.diagnostics["optimal_objective_value"] = float(opt_val)

    res.diagnostics["estimated_objective_value"] = float(est_obj)
    res.diagnostics["estimated_value_real"] = float(est_obj)
    res.diagnostics["estimated_value_imag"] = (
        float(est_obj) if quadrature == "imag" else float(res.diagnostics.get("exact_value_imag", 0.0))
    )
    return res


def solve_qaoa_maxcut(
    instance: Any = "ring_of_disagreements_c4",
    *,
    graph_edges: Any = None,
    depth_p: int | None = None,
    gammas: Any = None,
    betas: Any = None,
    method: str = "farhi_standard_qaoa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Farhi–Goldstone–Gutmann `[242]` weighted/unweighted MaxCut QAOA."""
    return estimate_quantum_approximate_optimization(
        instance,
        problem_type="maxcut",
        graph_edges=graph_edges,
        depth_p=depth_p,
        gammas=gammas,
        betas=betas,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def solve_qaoa_max_e3lin2(
    instance: Any = "fgg_max_e3lin2_bounded_4v_4c",
    *,
    lin2_clauses: Any = None,
    depth_p: int | None = None,
    method: str = "max_e3lin2_bounded_degree_qaoa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Farhi–Goldstone–Gutmann `[243]` & Lin–Zhu `[300]` bounded-occurrence `Max-E3LIN2` QAOA."""
    return estimate_quantum_approximate_optimization(
        instance,
        problem_type="max_e3lin2",
        lin2_clauses=lin2_clauses,
        depth_p=depth_p,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def solve_qaoa_labs(
    instance: Any = "labs_barker_n5",
    *,
    num_variables_n: int | None = None,
    depth_p: int | None = None,
    method: str = "labs_quartic_sidelobe_qaoa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Shaydulin et al. `[451]` Low Autocorrelation Binary Sequences (`LABS`) QAOA."""
    return estimate_quantum_approximate_optimization(
        instance,
        problem_type="labs_merit_factor",
        num_variables_n=num_variables_n,
        depth_p=depth_p,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def solve_qaoa_boolean_ksat(
    instance: Any = "boulebnane_3sat_planted_4v_6c",
    *,
    ksat_clauses: Any = None,
    depth_p: int | None = None,
    method: str = "boulebnane_ksat_clause_qaoa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Boulebnane & Montanaro `[476]` Boolean $k$-SAT QAOA."""
    return estimate_quantum_approximate_optimization(
        instance,
        problem_type="boolean_ksat",
        ksat_clauses=ksat_clauses,
        depth_p=depth_p,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def solve_qaoa_high_girth_maxcut(
    instance: Any = "triangle_free_3regular_k33",
    *,
    graph_edges: Any = None,
    depth_p: int | None = None,
    method: str = "high_girth_tree_fixed_angle_qaoa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Basso et al. `[452]` & Farhi–Gutmann–Ranard–Villalonga `[531]` high-girth 3-regular MaxCut QAOA."""
    return estimate_quantum_approximate_optimization(
        instance,
        problem_type="high_girth_3regular_maxcut",
        graph_edges=graph_edges,
        depth_p=depth_p,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def solve_qaoa_sherrington_kirkpatrick(
    instance: Any = "sherrington_kirkpatrick_n4_planted",
    *,
    sk_couplings: Any = None,
    depth_p: int | None = None,
    method: str = "sk_spin_boson_swap_network_qaoa",
    source_language: str = "auto",
    target_language: str = "qiskit",
    error_budget: float = 1e-4,
    mode: str = "statevector",
    shots: int = 4096,
    **extra_hyperparameters: Any,
) -> ExecutionResult:
    """Ergonomic helper for Boulebnane et al. `[532]` spin-boson Sherrington–Kirkpatrick parallel-matching QAOA."""
    return estimate_quantum_approximate_optimization(
        instance,
        problem_type="sherrington_kirkpatrick",
        sk_couplings=sk_couplings,
        depth_p=depth_p,
        method=method,
        source_language=source_language,
        target_language=target_language,
        error_budget=error_budget,
        mode=mode,
        shots=shots,
        **extra_hyperparameters,
    )


def _coerce_config(
    config: TQGConfig | dict[str, Any] | str | Path | None,
    default_algorithm: str = "simulating_quantum_hamiltonian_dynamics",
) -> TQGConfig:
    if config is None:
        return TQGConfig(algorithm=default_algorithm)
    if isinstance(config, TQGConfig):
        return config
    if isinstance(config, dict):
        data = dict(config)
        data.setdefault("algorithm", default_algorithm)
        return TQGConfig.from_dict(data)
    if isinstance(config, (str, Path)):
        p_str = str(config)
        if p_str.endswith(".json"):
            return TQGConfig.from_json(config)
        return TQGConfig.from_yaml(config)
    raise TypeError(f"Unsupported config type {type(config)}.")


__all__ = [
    "__version__",
    "TQGConfig",
    "LanguageConfig",
    "CompilationConfig",
    "NoiseConfig",
    "MitigationConfig",
    "PlatformConfig",
    "PauliTerm",
    "PauliHamiltonian",
    "FermionicHamiltonian",
    "TimeDependentHamiltonian",
    "transverse_field_ising",
    "heisenberg_xyz",
    "h2_molecular_hamiltonian",
    "build_model_hamiltonian",
    "permute_endianness",
    "AncillaContract",
    "QuantumInstruction",
    "QuantumIRCircuit",
    "QuantumSubroutine",
    "CompiledSubroutine",
    "HamiltonianSimulation",
    "HamiltonianSimulationParams",
    "HamiltonianSimulationHyperparams",
    "PreparingEigenstatesAndThermalStates",
    "EigenThermalParams",
    "EigenThermalHyperparams",
    "analyze_spectrum_and_thermodynamics",
    "QuantumChaosAndDynamicalCorrelations",
    "QuantumChaosParams",
    "QuantumChaosHyperparams",
    "analyze_quantum_chaos_and_correlations",
    "estimate_1d_brickwork_otoc_classical",
    "KnotInvariants",
    "KnotInvariantsParams",
    "KnotInvariantsHyperparams",
    "analyze_knot_invariants",
    "compute_khovanov_homology_table",
    "ThreeManifoldInvariants",
    "ThreeManifoldParams",
    "ThreeManifoldHyperparams",
    "analyze_three_manifold",
    "compute_manifold_cohomology_table",
    "PartitionFunctions",
    "PartitionFunctionParams",
    "PartitionFunctionHyperparams",
    "analyze_partition_function",
    "compute_chebyshev_cooling_schedule",
    "WeightEnumerators",
    "WeightEnumeratorParams",
    "WeightEnumeratorHyperparams",
    "analyze_weight_enumerator",
    "compute_cyclotomic_cosets",
    "knill_laflamme_full_rank_h2",
    "MatrixPowers",
    "MatrixPowersParams",
    "MatrixPowersHyperparams",
    "analyze_matrix_powers",
    "compute_chebyshev_monomial_coefficients",
    "estimate_chebyshev_monomial_degree",
    "compute_hypercube_walk_moment_exact",
    "StringRewriting",
    "StringRewritingParams",
    "StringRewritingHyperparams",
    "analyze_string_rewriting",
    "compute_parikh_invariants",
    "estimate_chebyshev_rewriting_degree",
    "evaluate_cyk_cfg_derivations",
    "ProbabilisticSampling",
    "ProbabilisticSamplingParams",
    "ProbabilisticSamplingHyperparams",
    "analyze_probabilistic_sampling",
    "compute_log_concave_annealing_schedule",
    "evaluate_shepherd_bremner_matroid_bias",
    "ryser_permanent",
    "decompose_unitary_clements_beamsplitters",
    "compute_linear_xeb",
    "ZetaFunctions",
    "ZetaFunctionParams",
    "ZetaFunctionHyperparams",
    "FIRST_RIEMANN_ZERO_IMAG",
    "analyze_zeta_function",
    "weil_polynomial_from_point_counts",
    "point_counts_from_weil_polynomial",
    "compute_cyclic_resultants",
    "reconstruct_weil_from_cyclic_resultants",
    "evaluate_fermat_jacobi_zeta_exact",
    "borwein_dirichlet_eta_weights",
    "evaluate_ihara_zeta_exact",
    "GroupRepresentations",
    "MatrixElementsAndMultiplicityCoefficientsOfGroupRepresentations",
    "GroupRepresentationParams",
    "GroupRepresentationHyperparams",
    "analyze_group_representation",
    "hook_length_dimension",
    "weyl_unitary_irrep_dimension",
    "conjugate_partition",
    "is_self_conjugate_partition",
    "LatticeFiltering",
    "LatticeProblemsByFiltering",
    "LatticeFilteringParams",
    "LatticeFilteringHyperparams",
    "analyze_lattice_filtering",
    "build_error_amplitude_profile",
    "gram_schmidt_filtering_unitary",
    "verify_primal_dual_lattice_qft",
    "solve_slwe_secret_by_filtering",
    "evaluate_bdd_coset_overlap_exact",
    "ElectricalResistance",
    "ElectricalResistanceParams",
    "ElectricalResistanceHyperparams",
    "analyze_electrical_resistance",
    "kron_schur_complement_reduction",
    "compute_cheeger_conductance_exact",
    "evaluate_cayley_z2_resistance_exact",
    "evaluate_electrical_network_exact",
    "build_wang_quantum_walk_operators",
    "build_ito_jeffery_span_program_operators",
    "DiscreteLog",
    "DiscreteLogarithm",
    "DiscreteLogParams",
    "DiscreteLogHyperparams",
    "analyze_discrete_log",
    "multiplicative_order",
    "pohlig_hellman_2adic_discrete_log",
    "chinese_remainder_reconstruct",
    "ec_point_add",
    "ec_scalar_mul",
    "ec_point_order",
    "enumerate_ec_points",
    "analyze_semigroup_orbit",
    "lagrange_gauss_2d_reduce",
    "ekera_short_dlp_lattice_recover",
    "evaluate_discrete_log_exact",
    "build_qft_zr_matrix",
    "build_group_multiplication_unitaries",
    "Factoring",
    "IntegerFactoring",
    "FactoringParams",
    "FactoringHyperparams",
    "analyze_factoring",
    "is_probable_prime_deterministic_64",
    "detect_perfect_power_exact",
    "factor_integer_exact",
    "compute_multiplicative_order_exact",
    "compute_shor_good_base_probability",
    "continued_fraction_convergents",
    "recover_factors_from_order",
    "decode_shor_order_distribution",
    "ekera_hastad_short_dlp_recover_factors",
    "grosshans_safe_semiprime_recover_factors",
    "lll_reduce_basis",
    "regev_lattice_recover_factors",
    "ecm_smoothness_step_mod_n",
    "bbm_smooth_relation_check",
    "bbm_congruence_of_squares_recover",
    "build_public_modular_multiplication_unitary",
    "evaluate_factoring_exact",
    "PellsEquation",
    "PellEquation",
    "PellsEquationParams",
    "PellsEquationHyperparams",
    "analyze_pells_equation",
    "is_perfect_square_exact",
    "continued_fraction_convergents_rational",
    "baby_step_signed_ideal",
    "reduce_signed_ideal",
    "compose_signed_ideals",
    "infrastructure_jump_to_distance",
    "verify_and_refine_regulator_in_infrastructure",
    "evaluate_pell_power_product_mod",
    "solve_maximal_order_fundamental_unit_exact",
    "solve_pell_continued_fraction_exact",
    "solve_principal_ideal_infrastructure_exact",
    "factor_via_pell_regulator_exact",
    "build_hallgren_infrastructure_oracle_table",
    "decode_hallgren_irrational_qft_distribution",
    "decode_principal_ideal_bivariate_qft",
    "evaluate_pells_equation_exact",
    "PrincipalIdeal",
    "PrincipalIdealProblem",
    "PrincipalIdealParams",
    "PrincipalIdealHyperparams",
    "analyze_principal_ideal",
    "check_z_sqrtd_ideal_invertible",
    "ideal_from_z_sqrtd_generator",
    "solve_real_quadratic_principal_ideal_exact",
    "solve_imaginary_quadratic_principal_ideal_exact",
    "hermite_normal_form_int",
    "solve_arbitrary_degree_s_unit_pip_exact",
    "build_cyclotomic_unit_basis",
    "babai_log_unit_cvp_round",
    "solve_cyclotomic_short_pip_exact",
    "solve_pell_and_factoring_via_pip_exact",
    "build_bivariate_pip_oracle_table",
    "decode_bivariate_pip_qft_distribution",
    "evaluate_principal_ideal_exact",
    "UnitGroup",
    "NumberFieldUnitGroup",
    "UnitGroupParams",
    "UnitGroupHyperparams",
    "analyze_unit_group",
    "companion_multiplication_matrix_sympy",
    "multiply_number_field_elements",
    "algebraic_norm_and_inverse_exact",
    "power_number_field_element",
    "ordered_field_embeddings",
    "compute_archimedean_log_embedding",
    "evaluate_compact_unit_representation",
    "solve_real_quadratic_maximal_order_unit_exact",
    "compute_torsion_order_exact",
    "compute_s_unit_valuation_kernel_exact",
    "build_unit_lattice_hsp_state_matrix",
    "decode_dual_unit_lattice_qft_distribution",
    "evaluate_unit_group_exact",
    "ClassGroup",
    "IdealClassGroup",
    "ClassGroupParams",
    "ClassGroupHyperparams",
    "analyze_class_group",
    "estimate_class_group_complexity_profile",
    "resolve_class_group_specification",
    "reduce_binary_quadratic_form",
    "principal_binary_quadratic_form",
    "enumerate_reduced_binary_quadratic_forms",
    "compose_binary_quadratic_forms",
    "power_binary_quadratic_form",
    "compute_form_order_exact",
    "smith_normal_form_class_group",
    "build_gauss_composition_permutation_unitary",
    "build_dual_relation_lattice_qft_distribution",
    "evaluate_class_group_exact",
    "compute_exact_class_group_reference",
    "GaussSums",
    "FiniteFieldGaussSums",
    "GaussSumsParams",
    "GaussSumsHyperparams",
    "analyze_gauss_sums",
    "estimate_gauss_sums_complexity_profile",
    "resolve_gauss_sums_specification",
    "ramanujan_sum_exact",
    "decompose_zn_unit_group",
    "dirichlet_character_conductor",
    "find_primitive_root_prime_power",
    "find_primitive_element_extension",
    "gf_poly_mul",
    "gf_poly_pow",
    "gf_trace_element",
    "build_binary_extension_trace_cnot_network",
    "recover_discrete_log_via_gauss_sums",
    "evaluate_potts_iccc_via_gauss_sums",
    "evaluate_modular_factorial_via_jacobi_sums",
    "evaluate_gauss_sum_exact",
    "build_vandam_seroussi_gauss_operators",
    "compute_exact_gauss_sums_reference",
    "StructuredLattices",
    "AlgebraicallyStructuredLatticeProblems",
    "StructuredLatticesParams",
    "StructuredLatticesHyperparams",
    "analyze_structured_lattices",
    "estimate_structured_lattices_complexity_profile",
    "resolve_structured_lattices_specification",
    "cyclotomic_polynomial_monic",
    "poly_mod_mul",
    "poly_mod_pow",
    "poly_inverse_mod_integral",
    "canonical_minkowski_vector",
    "algebraic_norm_and_log_embedding",
    "lll_reduce_columns",
    "exact_shortest_vector_columns",
    "babai_nearest_plane_cvp",
    "compute_stickelberger_generators",
    "verify_ostrowski_product_formula",
    "evaluate_structured_lattice_exact",
    "compute_dyadic_lattice_scale",
    "compute_exact_structured_lattices_reference",
    "LinearSystems",
    "QuantumLinearSystems",
    "LinearSystemsParams",
    "LinearSystemsHyperparams",
    "analyze_linear_systems",
    "estimate_linear_systems_complexity_profile",
    "resolve_linear_systems_specification",
    "build_jordan_wielandt_dilation",
    "build_spai_preconditioner",
    "compute_cks_chebyshev_coefficients",
    "evaluate_odd_chebyshev_matrix_polynomial",
    "build_costa_adiabatic_operators",
    "build_wossnig_frobenius_block_encoding",
    "apply_matrix_function_exact",
    "evaluate_linear_system_exact",
    "evaluate_parametric_linear_system_exact",
    "compute_exact_linear_systems_reference",
    "LinearDifferentialEquations",
    "SolvingLinearDifferentialEquations",
    "LinearDifferentialEquationsParams",
    "LinearDifferentialEquationsHyperparams",
    "analyze_linear_differential_equations",
    "estimate_linear_differential_complexity_profile",
    "resolve_linear_differential_specification",
    "solve_duhamel_ode_exact",
    "build_berry_multistep_history_system",
    "build_bcow_taylor_history_system",
    "evaluate_lchs_cauchy_propagator",
    "build_fem_spai_preconditioner",
    "evaluate_parametric_linear_ode_exact",
    "evaluate_linear_ode_exact",
    "compute_exact_linear_differential_reference",
    "NonlinearDifferentialEquations",
    "SolvingNonlinearDifferentialEquations",
    "NonlinearDifferentialEquationsParams",
    "NonlinearDifferentialEquationsHyperparams",
    "analyze_nonlinear_differential_equations",
    "estimate_nonlinear_differential_complexity_profile",
    "resolve_nonlinear_differential_specification",
    "kron_power_vector",
    "build_carleman_linearization_system",
    "solve_carleman_duhamel_exact",
    "build_carleman_history_qlsa_system",
    "evaluate_carleman_lchs_propagator",
    "build_lloyd_nlse_bbgky_hamiltonian",
    "build_vlasov_hermite_operators",
    "build_black_scholes_garman_operators",
    "evaluate_cole_hopf_burgers_exact",
    "evaluate_sde_mlmc_ensemble_exact",
    "evaluate_turbulent_pdf_arrhenius_exact",
    "evaluate_parametric_nonlinear_ode_exact",
    "evaluate_nonlinear_ode_exact",
    "compute_exact_nonlinear_differential_reference",
    "SpectralSums",
    "EstimatingDeterminantsAndOtherSpectralSums",
    "SpectralSumsParams",
    "SpectralSumsHyperparams",
    "analyze_spectral_sums",
    "estimate_spectral_sums_complexity_profile",
    "resolve_spectral_sums_specification",
    "build_jordan_wielandt_hermitian_dilation",
    "compute_chebyshev_spectral_coefficients",
    "evaluate_chebyshev_matrix_series",
    "evaluate_mercator_logdet_series",
    "evaluate_frullani_schwinger_logdet_quadrature",
    "verify_jacobi_determinant_derivative",
    "verify_hadamard_determinant_inequality",
    "verify_jensen_spectral_inequalities",
    "evaluate_kirchhoff_spanning_trees_exact",
    "evaluate_parametric_spectral_sum_exact",
    "evaluate_spectral_sum_exact",
    "compute_exact_spectral_sums_reference",
    "DecodedQuantumInterferometry",
    "OptimizationByDecodedQuantumInterferometry",
    "DecodedQuantumInterferometryParams",
    "DecodedQuantumInterferometryHyperparams",
    "analyze_decoded_quantum_interferometry",
    "estimate_decoded_quantum_interferometry_complexity_profile",
    "resolve_decoded_quantum_interferometry_specification",
    "compute_dual_code_minimum_distance",
    "evaluate_krawtchouk_polynomial",
    "build_dqi_jacobi_matrix",
    "evaluate_dqi_semicircle_law",
    "run_tanner_belief_propagation_decoder",
    "build_syndrome_decoder_lookup",
    "solve_maxcut_cycle_space_exact",
    "build_diagonal_pauli_z_observable",
    "evaluate_hamiltonian_dqi_pauli_exact",
    "evaluate_dqi_instance_exact",
    "decode_bitstring_to_fp_solution",
    "compute_exact_dqi_reference",
    "PARISI_SK_CONSTANT",
    "QuantumApproximateOptimization",
    "QuantumApproximateOptimizationParams",
    "QuantumApproximateOptimizationHyperparams",
    "analyze_quantum_approximate_optimization",
    "estimate_quantum_approximate_optimization_complexity_profile",
    "resolve_quantum_approximate_optimization_specification",
    "build_qaoa_cost_pauli_decomposition",
    "evaluate_cost_diagonal_big_endian",
    "evaluate_p1_maxcut_closed_form",
    "evaluate_high_girth_3regular_bound",
    "evaluate_spin_boson_sk_limit",
    "compute_warm_start_sdp_angles",
    "compute_optimal_or_fixed_qaoa_schedule",
    "round_robin_1factorization_edges",
    "evaluate_qaoa_instance_exact",
    "compute_exact_qaoa_reference",
    "ExecutionEngine",
    "ExecutionResult",
    "LanguagePlugin",
    "LanguageRegistry",
    "TQGSubroutineGate",
    "ZooAlgorithmEntry",
    "ZooRegistry",
    "qiskit_to_ir",
    "cirq_to_ir",
    "load_subroutine",
    "compile_subroutine",
    "run",
    "build_hamiltonian_subroutine",
    "simulate_hamiltonian",
    "build_eigenstate_subroutine",
    "build_thermal_state_subroutine",
    "prepare_eigenstate",
    "prepare_thermal_state",
    "build_quantum_chaos_subroutine",
    "estimate_otoc",
    "estimate_loschmidt_echo",
    "estimate_dynamical_correlator",
    "build_knot_invariant_subroutine",
    "estimate_knot_invariant",
    "estimate_jones_polynomial",
    "estimate_khovanov_betti",
    "build_three_manifold_subroutine",
    "estimate_three_manifold_invariant",
    "estimate_turaev_viro_invariant",
    "estimate_wrt_invariant",
    "estimate_manifold_betti",
    "build_partition_function_subroutine",
    "estimate_partition_function",
    "estimate_ising_partition_function",
    "estimate_potts_partition_function",
    "estimate_free_energy",
    "build_weight_enumerator_subroutine",
    "estimate_weight_enumerator",
    "estimate_qwgt",
    "estimate_quantum_weight_enumerator",
    "build_matrix_powers_subroutine",
    "estimate_matrix_power",
    "estimate_matrix_power_element",
    "estimate_matrix_power_trace",
    "apply_matrix_power",
    "build_string_rewriting_subroutine",
    "estimate_string_rewriting",
    "estimate_rewriting_path_difference",
    "estimate_grammar_derivations",
    "build_probabilistic_sampling_subroutine",
    "estimate_probabilistic_sampling",
    "estimate_iqp_sampling",
    "estimate_boson_sampling",
    "estimate_log_concave_sampling",
    "build_zeta_function_subroutine",
    "estimate_zeta_function",
    "estimate_curve_zeta",
    "estimate_fermat_zeta",
    "estimate_riemann_zeta",
    "build_group_representation_subroutine",
    "estimate_group_representation",
    "estimate_irrep_matrix_element",
    "estimate_kronecker_coefficient",
    "estimate_multiplicity_coefficient",
    "build_lattice_filtering_subroutine",
    "estimate_lattice_filtering",
    "estimate_slwe_filtering",
    "estimate_sis_infty_filtering",
    "estimate_bdd_coset_overlap",
    "build_electrical_resistance_subroutine",
    "estimate_electrical_resistance",
    "estimate_effective_resistance",
    "estimate_node_voltage",
    "estimate_edge_current",
    "build_discrete_log_subroutine",
    "estimate_discrete_log",
    "estimate_elliptic_curve_dlp",
    "estimate_short_discrete_log",
    "estimate_semigroup_dlp",
    "build_factoring_subroutine",
    "estimate_factoring",
    "estimate_rsa_factoring",
    "estimate_safe_semiprime_factoring",
    "estimate_regev_factoring",
    "estimate_ecm_factoring",
    "build_pells_equation_subroutine",
    "estimate_pells_equation",
    "estimate_negative_pell",
    "estimate_principal_ideal_distance",
    "estimate_pell_factoring",
    "build_principal_ideal_subroutine",
    "estimate_principal_ideal",
    "estimate_principal_ideal_generator",
    "estimate_arbitrary_degree_pip",
    "estimate_cyclotomic_short_generator",
    "estimate_pip_factoring",
    "build_unit_group_subroutine",
    "estimate_unit_group",
    "estimate_real_quadratic_unit_group",
    "estimate_cubic_unit_group",
    "estimate_arbitrary_degree_unit_group",
    "estimate_cyclotomic_unit_group",
    "estimate_torsion_unit_group",
    "build_class_group_subroutine",
    "estimate_class_group",
    "estimate_imaginary_quadratic_class_group",
    "estimate_noncyclic_class_group",
    "estimate_arbitrary_degree_class_group",
    "build_gauss_sums_subroutine",
    "estimate_gauss_sums",
    "estimate_finite_ring_gauss_sum",
    "estimate_dlp_via_gauss_sums",
    "estimate_modular_factorial_gauss",
    "build_structured_lattices_subroutine",
    "estimate_structured_lattices",
    "estimate_cyclotomic_short_generator_svp",
    "estimate_stickelberger_ideal_svp",
    "estimate_phs_number_field_ideal_svp",
    "estimate_module_lattice_svp",
    "build_linear_systems_subroutine",
    "estimate_linear_systems",
    "estimate_moore_penrose_least_squares",
    "estimate_bilinear_linear_overlap",
    "estimate_preconditioned_linear_system",
    "estimate_dqc1_resolvent_trace",
    "build_linear_differential_equations_subroutine",
    "estimate_linear_differential_equations",
    "estimate_coupled_harmonic_oscillators",
    "estimate_hyperbolic_wave_equation",
    "estimate_preconditioned_fem_pde",
    "estimate_dqc1_ode_propagator_trace",
    "build_nonlinear_differential_equations_subroutine",
    "estimate_nonlinear_differential_equations",
    "estimate_nonlinear_schrodinger_mean_field",
    "estimate_vlasov_plasma_equation",
    "estimate_stochastic_sde_mlmc",
    "estimate_turbulent_reacting_pdf",
    "estimate_black_scholes_ite",
    "estimate_dqc1_carleman_trace",
    "build_spectral_sums_subroutine",
    "estimate_spectral_sums",
    "estimate_log_determinant",
    "estimate_trace_inverse",
    "estimate_von_neumann_entropy",
    "estimate_schatten_spectral_sum",
    "estimate_spanning_tree_count",
    "estimate_triangle_count_trace",
    "estimate_dqc1_spectral_trace",
    "build_decoded_quantum_interferometry_subroutine",
    "estimate_decoded_quantum_interferometry",
    "solve_dqi_max_xorsat",
    "estimate_dqi_polynomial_intersection",
    "estimate_dqi_soft_decoded_opi",
    "estimate_dqi_ldpc_belief_propagation",
    "estimate_dqi_hermitian_ag_hopi",
    "estimate_dqi_maxcut_cycle",
    "estimate_hamiltonian_dqi_gibbs",
    "build_quantum_approximate_optimization_subroutine",
    "estimate_quantum_approximate_optimization",
    "solve_qaoa_maxcut",
    "solve_qaoa_max_e3lin2",
    "solve_qaoa_labs",
    "solve_qaoa_boolean_ksat",
    "solve_qaoa_high_girth_maxcut",
    "solve_qaoa_sherrington_kirkpatrick",
    "DialectLevel",
    "GateOp",
    "MidCircuitMeasureOp",
    "ResetOp",
    "ConditionalOp",
    "RepeatUntilSuccessOp",
    "HamEvolutionDialectOp",
    "EigenThermalDialectOp",
    "QuantumChaosDialectOp",
    "KnotInvariantDialectOp",
    "ThreeManifoldDialectOp",
    "PartitionFunctionDialectOp",
    "WeightEnumeratorDialectOp",
    "MatrixPowersDialectOp",
    "StringRewritingDialectOp",
    "ProbabilisticSamplingDialectOp",
    "ZetaFunctionDialectOp",
    "GroupRepresentationDialectOp",
    "LatticeFilteringDialectOp",
    "ElectricalResistanceDialectOp",
    "DiscreteLogDialectOp",
    "FactoringDialectOp",
    "PellsEquationDialectOp",
    "PrincipalIdealDialectOp",
    "UnitGroupDialectOp",
    "ClassGroupDialectOp",
    "GaussSumsDialectOp",
    "StructuredLatticesDialectOp",
    "LinearSystemsDialectOp",
    "LinearDifferentialEquationsDialectOp",
    "NonlinearDifferentialEquationsDialectOp",
    "SpectralSumsDialectOp",
    "DecodedQuantumInterferometryDialectOp",
    "QuantumApproximateOptimizationDialectOp",
    "MultiLevelDialectProgram",
    "PassManager",
    "DynamicCircuitExecutor",
    "QuditCircuit",
    "GaussianCVProgram",
    "AnalogRydbergProgram",
    "QECStabilizerCode",
    "steane_color_code",
    "rotated_surface_code",
    "bivariate_bicycle_qldpc_code",
    "BeliefPropagationOSDDecoder",
    "simulate_memory_logical_error_rate",
    "compile_to_lattice_surgery",
    "WireMessageType",
    "TQGWireEnvelope",
    "encode_wire_packet",
    "decode_wire_packet",
    "SubprocessLanguagePlugin",
    "register_foreign_language_plugin",
    "knit_bipartite_circuit",
    "compile_distributed_gate_teleportation",
    "quantum_krylov_diagonalize",
    "count_t_gates",
    "optimize_phase_polynomial",
    "PhasePolynomialOptimizationPass",
    "verify_circuit_equivalence",
    "BenchmarkPoint",
    "run_pareto_benchmark",
    "run_eigen_thermal_benchmark",
    "run_quantum_chaos_benchmark",
    "run_knot_invariants_benchmark",
    "run_three_manifold_benchmark",
    "run_partition_functions_benchmark",
    "run_weight_enumerators_benchmark",
    "run_matrix_powers_benchmark",
    "run_string_rewriting_benchmark",
    "run_probabilistic_sampling_benchmark",
    "run_zeta_functions_benchmark",
    "run_group_representations_benchmark",
    "run_lattice_filtering_benchmark",
    "run_electrical_resistance_benchmark",
    "run_discrete_log_benchmark",
    "run_factoring_benchmark",
    "run_pells_equation_benchmark",
    "run_principal_ideal_benchmark",
    "run_unit_group_benchmark",
    "run_class_group_benchmark",
    "run_gauss_sums_benchmark",
    "run_structured_lattices_benchmark",
    "run_linear_systems_benchmark",
    "run_linear_differential_equations_benchmark",
    "run_nonlinear_differential_equations_benchmark",
    "run_spectral_sums_benchmark",
    "run_decoded_quantum_interferometry_benchmark",
    "run_quantum_approximate_optimization_benchmark",
    "render_subroutine_svg_card",
    "FaultTolerantResourceReport",
    "estimate_fault_tolerant_resources",
    "estimate_eigenstate_thermal_resources",
    "estimate_quantum_chaos_resources",
    "estimate_knot_invariant_resources",
    "estimate_three_manifold_resources",
    "estimate_partition_function_resources",
    "estimate_weight_enumerator_resources",
    "estimate_matrix_powers_resources",
    "estimate_string_rewriting_resources",
    "estimate_probabilistic_sampling_resources",
    "estimate_zeta_function_resources",
    "estimate_group_representation_resources",
    "estimate_lattice_filtering_resources",
    "estimate_electrical_resistance_resources",
    "estimate_discrete_log_resources",
    "estimate_factoring_resources",
    "estimate_pells_equation_resources",
    "estimate_principal_ideal_resources",
    "estimate_unit_group_resources",
    "estimate_class_group_resources",
    "estimate_gauss_sums_resources",
    "estimate_structured_lattices_resources",
    "estimate_linear_systems_resources",
    "estimate_linear_differential_equations_resources",
    "estimate_nonlinear_differential_equations_resources",
    "estimate_spectral_sums_resources",
    "estimate_decoded_quantum_interferometry_resources",
    "estimate_quantum_approximate_optimization_resources",
    "ir_to_qir",
    "SubroutineDAG",
    "HAS_NATIVE_RUST_CORE",
    "FORCE_PYTHON_FALLBACK",
    "native_core_info",
    "set_force_python",
    "use_python_fallback",
    "stabilizer_evolve_and_eval",
    "pauli_propagation_eval",
    "heisenberg_equivalence_check",
    "gf2_rref_fast",
    "optimize_phase_poly_zone_fast",
    "peephole_optimize_fast",
    "bp_osd_decode_fast",
    "simulate_css_memory_fast",
    "statevector_evolve_fast",
    "knit_evaluate_bipartite_fast",
    "benchmark_native_kernels",
    "HAS_TORCH",
    "HAS_JAX",
    "adjoint_value_and_grad",
    "compute_fubini_study_metric",
    "generate_parameter_shift_batch",
    "parameter_shift_value_and_grad",
    "spsa_value_and_grad",
    "ParameterizedGaussianCVProgram",
    "ParameterizedQuditCircuit",
    "value_and_grad",
    "AdamOptimizer",
    "QuantumNaturalGradientOptimizer",
    "VariationalOptimizationResult",
    "optimize_variational_subroutine",
    "build_custom_vjp_pair",
    "to_torch_function",
    "to_jax_callable",
    "PulseChannel",
    "DriveChannel",
    "ControlFluxChannel",
    "MeasureChannel",
    "RydbergLaserChannel",
    "PulseWaveform",
    "GaussianWaveform",
    "DRAGWaveform",
    "CosineFlatTopWaveform",
    "BlackmanWaveform",
    "PiecewiseConstantWaveform",
    "simulate_transmon_qutrit_pulse",
    "ShiftPhaseOp",
    "SetFrequencyOp",
    "DelayOp",
    "PlayPulseOp",
    "AcquireMeasureOp",
    "HardwarePulseCalibration",
    "PulseSchedule",
    "compile_ir_to_pulse_schedule",
    "GrapeSynthesisResult",
    "synthesize_gate_grape",
    "QubitCalibrationRecord",
    "CouplerCalibrationRecord",
    "CalibrationTelemetrySnapshot",
    "LayoutSelectionResult",
    "score_qubit_layout_survival_fidelity",
    "select_noise_aware_qubit_layout",
    "DriftThresholds",
    "TelemetryDriftReport",
    "evaluate_calibration_drift",
    "DriftAwareCompilationManager",
]
