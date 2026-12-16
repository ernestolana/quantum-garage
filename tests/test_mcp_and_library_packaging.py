"""Verification tests for Python library packaging (v0.16.0) and the upgraded MCP Server:
- Top-level PEP 561 typed exports (`tqg.*`) and wheel/package metadata
- Full 44-tool, 16-resource, 14-prompt MCP JSON-RPC 2.0 server (`stdio` + Streamable `http`)
- Dynamics, Eigenstate/Thermal, Quantum Chaos, Knot Invariants, Three-Manifold Invariants, Partition
  Functions, Weight Enumerators, Matrix Powers, String Rewriting, Probabilistic Sampling, Zeta Functions, Group Representations, & Lattice Problems by Filtering MCP compilation (OpenQASM 2/3, LLVM QIR), simulation, QRE, Pareto benchmarking, SVG cards, JSON-RPC batching, and CORS headers.
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import urllib.request
import numpy as np

import tqg
from tqg.mcp_server import TQGToolServer, create_http_server


def test_python_library_public_api_and_version_sync() -> None:
    import importlib.metadata

    assert tqg.__version__ == "0.32.0"
    assert importlib.metadata.version("the-quantum-garage") == "0.32.0"
    py_typed = Path(tqg.__file__).resolve().parent / "py.typed"
    assert py_typed.exists()

    # Verify top-level ergonomic exports for all 8 Zoo algorithms & OS utilities
    for sym in (
        "HamiltonianSimulation",
        "PreparingEigenstatesAndThermalStates",
        "QuantumChaosAndDynamicalCorrelations",
        "KnotInvariants",
        "ThreeManifoldInvariants",
        "PartitionFunctions",
        "PartitionFunctionParams",
        "PartitionFunctionHyperparams",
        "PartitionFunctionDialectOp",
        "WeightEnumerators",
        "WeightEnumeratorParams",
        "WeightEnumeratorHyperparams",
        "WeightEnumeratorDialectOp",
        "MatrixPowers",
        "MatrixPowersParams",
        "MatrixPowersHyperparams",
        "MatrixPowersDialectOp",
        "StringRewriting",
        "StringRewritingParams",
        "StringRewritingHyperparams",
        "StringRewritingDialectOp",
        "ProbabilisticSampling",
        "ProbabilisticSamplingParams",
        "ProbabilisticSamplingHyperparams",
        "ProbabilisticSamplingDialectOp",
        "ZetaFunctions",
        "ZetaFunctionParams",
        "ZetaFunctionHyperparams",
        "ZetaFunctionDialectOp",
        "GroupRepresentations",
        "GroupRepresentationParams",
        "GroupRepresentationHyperparams",
        "GroupRepresentationDialectOp",
        "LatticeFiltering",
        "LatticeProblemsByFiltering",
        "LatticeFilteringParams",
        "LatticeFilteringHyperparams",
        "LatticeFilteringDialectOp",
        "ElectricalResistance",
        "ElectricalResistanceParams",
        "ElectricalResistanceHyperparams",
        "ElectricalResistanceDialectOp",
        "DiscreteLog",
        "DiscreteLogarithm",
        "DiscreteLogParams",
        "DiscreteLogHyperparams",
        "DiscreteLogDialectOp",
        "Factoring",
        "IntegerFactoring",
        "FactoringParams",
        "FactoringHyperparams",
        "FactoringDialectOp",
        "PellsEquation",
        "PellEquation",
        "PellsEquationParams",
        "PellsEquationHyperparams",
        "PellsEquationDialectOp",
        "PrincipalIdeal",
        "PrincipalIdealProblem",
        "PrincipalIdealParams",
        "PrincipalIdealHyperparams",
        "PrincipalIdealDialectOp",
        "GaussSums",
        "FiniteFieldGaussSums",
        "GaussSumsParams",
        "GaussSumsHyperparams",
        "GaussSumsDialectOp",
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
        "build_gauss_sums_subroutine",
        "estimate_gauss_sums",
        "estimate_finite_ring_gauss_sum",
        "estimate_dlp_via_gauss_sums",
        "estimate_modular_factorial_gauss",
        "analyze_gauss_sums",
        "recover_discrete_log_via_gauss_sums",
        "evaluate_modular_factorial_via_jacobi_sums",
        "estimate_gauss_sums_resources",
        "run_gauss_sums_benchmark",
        "build_structured_lattices_subroutine",
        "estimate_structured_lattices",
        "estimate_cyclotomic_short_generator_svp",
        "estimate_stickelberger_ideal_svp",
        "estimate_phs_number_field_ideal_svp",
        "estimate_module_lattice_svp",
        "analyze_structured_lattices",
        "babai_nearest_plane_cvp",
        "compute_stickelberger_generators",
        "verify_ostrowski_product_formula",
        "estimate_structured_lattices_resources",
        "run_structured_lattices_benchmark",
        "LinearSystems",
        "QuantumLinearSystems",
        "LinearSystemsParams",
        "LinearSystemsHyperparams",
        "LinearSystemsDialectOp",
        "build_linear_systems_subroutine",
        "estimate_linear_systems",
        "estimate_moore_penrose_least_squares",
        "estimate_bilinear_linear_overlap",
        "estimate_preconditioned_linear_system",
        "estimate_dqc1_resolvent_trace",
        "analyze_linear_systems",
        "build_spai_preconditioner",
        "compute_cks_chebyshev_coefficients",
        "build_costa_adiabatic_operators",
        "estimate_linear_systems_resources",
        "run_linear_systems_benchmark",
        "LinearDifferentialEquations",
        "SolvingLinearDifferentialEquations",
        "LinearDifferentialEquationsParams",
        "LinearDifferentialEquationsHyperparams",
        "LinearDifferentialEquationsDialectOp",
        "build_linear_differential_equations_subroutine",
        "estimate_linear_differential_equations",
        "estimate_coupled_harmonic_oscillators",
        "estimate_hyperbolic_wave_equation",
        "estimate_preconditioned_fem_pde",
        "estimate_dqc1_ode_propagator_trace",
        "analyze_linear_differential_equations",
        "solve_duhamel_ode_exact",
        "build_berry_multistep_history_system",
        "build_bcow_taylor_history_system",
        "evaluate_lchs_cauchy_propagator",
        "estimate_linear_differential_equations_resources",
        "run_linear_differential_equations_benchmark",
        "NonlinearDifferentialEquations",
        "SolvingNonlinearDifferentialEquations",
        "NonlinearDifferentialEquationsParams",
        "NonlinearDifferentialEquationsHyperparams",
        "NonlinearDifferentialEquationsDialectOp",
        "build_nonlinear_differential_equations_subroutine",
        "estimate_nonlinear_differential_equations",
        "estimate_nonlinear_schrodinger_mean_field",
        "estimate_vlasov_plasma_equation",
        "estimate_stochastic_sde_mlmc",
        "estimate_turbulent_reacting_pdf",
        "estimate_black_scholes_ite",
        "estimate_dqc1_carleman_trace",
        "analyze_nonlinear_differential_equations",
        "build_carleman_linearization_system",
        "build_carleman_history_qlsa_system",
        "evaluate_carleman_lchs_propagator",
        "build_lloyd_nlse_bbgky_hamiltonian",
        "build_vlasov_hermite_operators",
        "build_black_scholes_garman_operators",
        "evaluate_cole_hopf_burgers_exact",
        "estimate_nonlinear_differential_equations_resources",
        "run_nonlinear_differential_equations_benchmark",
        "SpectralSums",
        "EstimatingDeterminantsAndOtherSpectralSums",
        "SpectralSumsParams",
        "SpectralSumsHyperparams",
        "SpectralSumsDialectOp",
        "build_spectral_sums_subroutine",
        "estimate_spectral_sums",
        "estimate_log_determinant",
        "estimate_trace_inverse",
        "estimate_von_neumann_entropy",
        "estimate_schatten_spectral_sum",
        "estimate_spanning_tree_count",
        "estimate_triangle_count_trace",
        "estimate_dqc1_spectral_trace",
        "analyze_spectral_sums",
        "build_jordan_wielandt_hermitian_dilation",
        "compute_chebyshev_spectral_coefficients",
        "evaluate_chebyshev_matrix_series",
        "evaluate_mercator_logdet_series",
        "evaluate_frullani_schwinger_logdet_quadrature",
        "evaluate_kirchhoff_spanning_trees_exact",
        "estimate_spectral_sums_resources",
        "run_spectral_sums_benchmark",
        "DecodedQuantumInterferometry",
        "OptimizationByDecodedQuantumInterferometry",
        "DecodedQuantumInterferometryParams",
        "DecodedQuantumInterferometryHyperparams",
        "DecodedQuantumInterferometryDialectOp",
        "build_decoded_quantum_interferometry_subroutine",
        "estimate_decoded_quantum_interferometry",
        "solve_dqi_max_xorsat",
        "estimate_dqi_polynomial_intersection",
        "estimate_dqi_soft_decoded_opi",
        "estimate_dqi_ldpc_belief_propagation",
        "estimate_dqi_hermitian_ag_hopi",
        "estimate_dqi_maxcut_cycle",
        "estimate_hamiltonian_dqi_gibbs",
        "analyze_decoded_quantum_interferometry",
        "build_dqi_jacobi_matrix",
        "evaluate_dqi_semicircle_law",
        "evaluate_krawtchouk_polynomial",
        "run_tanner_belief_propagation_decoder",
        "estimate_decoded_quantum_interferometry_resources",
        "run_decoded_quantum_interferometry_benchmark",
        "QuantumApproximateOptimization",
        "QuantumApproximateOptimizationParams",
        "QuantumApproximateOptimizationHyperparams",
        "QuantumApproximateOptimizationDialectOp",
        "build_quantum_approximate_optimization_subroutine",
        "estimate_quantum_approximate_optimization",
        "solve_qaoa_maxcut",
        "solve_qaoa_max_e3lin2",
        "solve_qaoa_labs",
        "solve_qaoa_boolean_ksat",
        "solve_qaoa_high_girth_maxcut",
        "solve_qaoa_sherrington_kirkpatrick",
        "analyze_quantum_approximate_optimization",
        "evaluate_p1_maxcut_closed_form",
        "evaluate_high_girth_3regular_bound",
        "evaluate_spin_boson_sk_limit",
        "estimate_quantum_approximate_optimization_resources",
        "run_quantum_approximate_optimization_benchmark",
        "analyze_spectrum_and_thermodynamics",
        "analyze_quantum_chaos_and_correlations",
        "estimate_1d_brickwork_otoc_classical",
        "analyze_knot_invariants",
        "compute_khovanov_homology_table",
        "analyze_three_manifold",
        "compute_manifold_cohomology_table",
        "analyze_partition_function",
        "compute_chebyshev_cooling_schedule",
        "analyze_weight_enumerator",
        "compute_cyclotomic_cosets",
        "knill_laflamme_full_rank_h2",
        "analyze_matrix_powers",
        "compute_chebyshev_monomial_coefficients",
        "estimate_chebyshev_monomial_degree",
        "compute_hypercube_walk_moment_exact",
        "analyze_string_rewriting",
        "compute_parikh_invariants",
        "estimate_chebyshev_rewriting_degree",
        "evaluate_cyk_cfg_derivations",
        "analyze_probabilistic_sampling",
        "compute_log_concave_annealing_schedule",
        "evaluate_shepherd_bremner_matroid_bias",
        "ryser_permanent",
        "decompose_unitary_clements_beamsplitters",
        "compute_linear_xeb",
        "analyze_zeta_function",
        "weil_polynomial_from_point_counts",
        "point_counts_from_weil_polynomial",
        "compute_cyclic_resultants",
        "reconstruct_weil_from_cyclic_resultants",
        "evaluate_fermat_jacobi_zeta_exact",
        "borwein_dirichlet_eta_weights",
        "evaluate_ihara_zeta_exact",
        "analyze_group_representation",
        "hook_length_dimension",
        "weyl_unitary_irrep_dimension",
        "analyze_lattice_filtering",
        "gram_schmidt_filtering_unitary",
        "verify_primal_dual_lattice_qft",
        "solve_slwe_secret_by_filtering",
        "evaluate_bdd_coset_overlap_exact",
        "analyze_electrical_resistance",
        "kron_schur_complement_reduction",
        "compute_cheeger_conductance_exact",
        "evaluate_cayley_z2_resistance_exact",
        "evaluate_electrical_network_exact",
        "build_wang_quantum_walk_operators",
        "build_ito_jeffery_span_program_operators",
        "analyze_discrete_log",
        "pohlig_hellman_2adic_discrete_log",
        "ekera_short_dlp_lattice_recover",
        "analyze_semigroup_orbit",
        "build_group_multiplication_unitaries",
        "analyze_factoring",
        "factor_integer_exact",
        "compute_shor_good_base_probability",
        "continued_fraction_convergents",
        "lll_reduce_basis",
        "build_public_modular_multiplication_unitary",
        "analyze_pells_equation",
        "solve_pell_continued_fraction_exact",
        "compose_signed_ideals",
        "infrastructure_jump_to_distance",
        "factor_via_pell_regulator_exact",
        "analyze_principal_ideal",
        "check_z_sqrtd_ideal_invertible",
        "solve_real_quadratic_principal_ideal_exact",
        "solve_arbitrary_degree_s_unit_pip_exact",
        "solve_cyclotomic_short_pip_exact",
        "solve_pell_and_factoring_via_pip_exact",
        "analyze_unit_group",
        "algebraic_norm_and_inverse_exact",
        "solve_real_quadratic_maximal_order_unit_exact",
        "compute_torsion_order_exact",
        "compute_s_unit_valuation_kernel_exact",
        "evaluate_compact_unit_representation",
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
        "render_subroutine_svg_card",
        "SubroutineDAG",
        "HAS_NATIVE_RUST_CORE",
        "benchmark_native_kernels",
        "value_and_grad",
        "optimize_variational_subroutine",
        "compile_ir_to_pulse_schedule",
        "synthesize_gate_grape",
        "CalibrationTelemetrySnapshot",
        "select_noise_aware_qubit_layout",
        "DriftAwareCompilationManager",
    ):
        assert hasattr(tqg, sym), f"Missing top-level export tqg.{sym}"

    # Verify PauliHamiltonian linear space arithmetic ((1-s)*H0 + s*H1)
    h0 = tqg.PauliHamiltonian.from_pauli_strings({"XI": -1.0, "IX": -1.0})
    h1 = tqg.PauliHamiltonian.from_pauli_strings({"ZZ": -1.0})
    combo = 0.25 * h0 + 0.75 * h1
    assert np.isclose(combo.one_norm, 1.25)


def test_mcp_server_eigen_thermal_chaos_and_knot_tools_resources_and_prompts() -> None:
    srv = TQGToolServer()
    tools = {t["name"] for t in srv.list_tools()}
    assert {
        "list_zoo_algorithms",
        "get_algorithm_info",
        "list_languages",
        "analyze_hamiltonian",
        "compile_hamiltonian_subroutine",
        "simulate_hamiltonian",
        "compile_eigenstate_or_thermal_subroutine",
        "prepare_eigenstate_or_thermal_state",
        "analyze_quantum_chaos",
        "compile_quantum_chaos_subroutine",
        "estimate_quantum_chaos_or_correlator",
        "analyze_knot_invariants",
        "compile_knot_invariant_subroutine",
        "estimate_knot_invariant",
        "analyze_three_manifold",
        "compile_three_manifold_subroutine",
        "estimate_three_manifold_invariant",
        "analyze_partition_function",
        "compile_partition_function_subroutine",
        "estimate_partition_function",
        "analyze_weight_enumerator",
        "compile_weight_enumerator_subroutine",
        "estimate_weight_enumerator",
        "analyze_matrix_powers",
        "compile_matrix_powers_subroutine",
        "estimate_matrix_power",
        "analyze_string_rewriting",
        "compile_string_rewriting_subroutine",
        "estimate_string_rewriting",
        "analyze_probabilistic_sampling",
        "compile_probabilistic_sampling_subroutine",
        "estimate_probabilistic_sampling",
        "analyze_zeta_function",
        "compile_zeta_function_subroutine",
        "estimate_zeta_function",
        "analyze_group_representation",
        "compile_group_representation_subroutine",
        "estimate_group_representation",
        "analyze_lattice_filtering",
        "compile_lattice_filtering_subroutine",
        "estimate_lattice_filtering",
        "analyze_electrical_resistance",
        "compile_electrical_resistance_subroutine",
        "estimate_electrical_resistance",
        "analyze_discrete_log",
        "compile_discrete_log_subroutine",
        "estimate_discrete_log",
        "analyze_factoring",
        "compile_factoring_subroutine",
        "estimate_factoring",
        "analyze_pells_equation",
        "compile_pells_equation_subroutine",
        "estimate_pells_equation",
        "analyze_principal_ideal",
        "compile_principal_ideal_subroutine",
        "estimate_principal_ideal",
        "analyze_unit_group",
        "compile_unit_group_subroutine",
        "estimate_unit_group",
        "analyze_class_group",
        "compile_class_group_subroutine",
        "estimate_class_group",
        "analyze_gauss_sums",
        "compile_gauss_sums_subroutine",
        "estimate_gauss_sums",
        "analyze_structured_lattices",
        "compile_structured_lattices_subroutine",
        "estimate_structured_lattices",
        "analyze_linear_systems",
        "compile_linear_systems_subroutine",
        "estimate_linear_systems",
        "analyze_linear_differential_equations",
        "compile_linear_differential_equations_subroutine",
        "estimate_linear_differential_equations",
        "analyze_nonlinear_differential_equations",
        "compile_nonlinear_differential_equations_subroutine",
        "estimate_nonlinear_differential_equations",
        "analyze_spectral_sums",
        "compile_spectral_sums_subroutine",
        "estimate_spectral_sums",
        "analyze_decoded_quantum_interferometry",
        "compile_decoded_quantum_interferometry_subroutine",
        "estimate_decoded_quantum_interferometry",
        "analyze_quantum_approximate_optimization",
        "compile_quantum_approximate_optimization_subroutine",
        "estimate_quantum_approximate_optimization",
        "estimate_logical_resources",
        "run_pareto_benchmark",
        "render_subroutine_card",
        "optimize_and_verify_circuit",
        "compile_qec_and_decode",
        "knit_or_teleport_multi_qpu",
        "run_quantum_krylov",
        "differentiate_and_optimize_subroutine",
        "compile_and_synthesize_pulses",
        "monitor_telemetry_and_recompile",
        "benchmark_native_kernel",
        "simulate_non_qubit_paradigm",
    }.issubset(tools)
    assert len(tools) == 98

    # 1. Implemented Zoo list shows all 28 active algorithms
    impl = srv.call_tool("list_zoo_algorithms", {"implemented_only": True})
    assert impl["count"] >= 28
    slugs = {a["slug"] for a in impl["algorithms"]}
    assert {
        "simulating_quantum_hamiltonian_dynamics",
        "preparing_eigenstates_and_thermal_states",
        "quantum_chaos_and_dynamical_correlations",
        "knot_invariants",
        "three_manifold_invariants",
        "partition_functions",
        "weight_enumerators",
        "matrix_powers",
        "string_rewriting",
        "probabilistic_sampling",
        "zeta_functions",
        "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "lattice_problems_by_filtering",
        "electrical_resistance",
        "discrete_log",
        "factoring",
        "pell_s_equation",
        "principal_ideal",
        "unit_group",
        "class_group",
        "gauss_sums",
        "algebraically_structured_lattice_problems",
        "linear_systems",
        "solving_linear_differential_equations",
        "solving_nonlinear_differential_equations",
        "estimating_determinants_and_other_spectral_sums",
        "optimization_by_decoded_quantum_interferometry",
        "quantum_approximate_optimization",
    }.issubset(slugs)

    langs = srv.call_tool("list_languages", {})
    assert set(langs["knot_invariants_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["three_manifold_invariants_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["partition_functions_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["weight_enumerators_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["matrix_powers_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["string_rewriting_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["probabilistic_sampling_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["zeta_functions_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["group_representations_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["lattice_filtering_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["electrical_resistance_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["discrete_log_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["factoring_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["pells_equation_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["principal_ideal_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["unit_group_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["class_group_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["gauss_sums_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["structured_lattices_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["linear_systems_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["linear_differential_equations_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["nonlinear_differential_equations_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["spectral_sums_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["decoded_quantum_interferometry_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}
    assert set(langs["quantum_approximate_optimization_native_engines"]) == {"cirq", "pennylane", "qiskit", "qrisp"}

    # 2. Enhanced analyze_hamiltonian returns spectral gap + Gibbs thermodynamics
    ana = srv.call_tool(
        "analyze_hamiltonian",
        {"hamiltonian": {"model": "h2", "representation": "2qubit"}, "beta": 2.0},
    )
    assert "thermodynamics_and_spectrum" in ana
    assert "helmholtz_free_energy" in ana["thermodynamics_and_spectrum"]
    assert "qsvt_gibbs_bessel_degree" in ana["estimated_resources"]

    # 3. Compile eigenstate subroutine -> LLVM QIR export
    comp_qir = srv.call_tool(
        "compile_eigenstate_or_thermal_subroutine",
        {
            "hamiltonian": {"ZZ": -1.0, "XI": -0.5, "IX": -0.5},
            "state_type": "ground_state",
            "method": "qite",
            "export_format": "qir",
        },
    )
    assert comp_qir["export_format"] == "qir"
    assert "__quantum__qis__" in comp_qir["qasm"]

    # 4. Execute thermal Gibbs state via MCP tool on Cirq
    prep_th = srv.call_tool(
        "prepare_eigenstate_or_thermal_state",
        {
            "hamiltonian": {"ZZ": -1.0, "XI": -0.6, "IX": -0.6},
            "state_type": "thermal",
            "beta": 1.2,
            "method": "qite",
            "target_language": "cirq",
            "observables": [{"ZZ": 1.0}],
        },
    )
    assert prep_th["executed_language"] == "cirq"
    assert prep_th["fidelity_vs_exact"] > 0.995

    # 5. Analytical Fault-Tolerant QRE tool on 100-qubit TFIM & 200-strand Knot Invariants
    qre = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "preparing_eigenstates_and_thermal_states",
            "hamiltonian": {"model": "tfim", "num_qubits": 100},
            "state_type": "ground_state",
            "spectral_gap": 0.4,
            "method": "qsvt_chebyshev",
        },
    )
    assert qre["logical_data_qubits"] == 100
    assert qre["physical_qubits_est"] > 1000

    qre_knot = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "knot_invariants",
            "num_strands": 200,
            "num_crossings": 600,
            "root_of_unity_k": 5,
            "closure": "plat",
        },
    )
    assert qre_knot["logical_data_qubits"] == 199
    assert qre_knot["physical_qubits_est"] > 1000

    qre_3m = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "three_manifold_invariants",
            "genus": 50,
            "num_twists_or_crossings": 200,
            "root_of_unity_r": 5,
            "presentation": "heegaard",
        },
    )
    assert qre_3m["logical_data_qubits"] > 50
    assert qre_3m["physical_qubits_est"] > 1000

    qre_pf = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "partition_functions",
            "num_spins": 400,
            "num_edges": 800,
            "model_type": "classical_ising",
            "method": "vdn_cluster_spin",
        },
    )
    assert qre_pf["logical_data_qubits"] == 400
    assert qre_pf["physical_qubits_est"] > 1000

    qre_we = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "weight_enumerators",
            "code": "hamming_r9",
            "method": "macwilliams_dual_interferometer",
        },
    )
    assert qre_we["logical_data_qubits"] == 511
    assert qre_we["physical_qubits_est"] > 1000

    qre_mp = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "matrix_powers",
            "matrix": "hypercube_walk_500d",
            "power": 200,
            "method": "chebyshev_qsvt_walk",
        },
    )
    assert qre_mp["logical_data_qubits"] == 500
    assert qre_mp["physical_qubits_est"] > 1000

    qre_sr = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "string_rewriting",
            "system": "binary_swap_L500",
            "steps": 100,
            "method": "chebyshev_qsvt_rewriting",
        },
    )
    assert qre_sr["logical_data_qubits"] == 500
    assert qre_sr["physical_qubits_est"] > 1000

    qre_ps = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "probabilistic_sampling",
            "instance": "boson_qft_m400_n20",
            "method": "boson_sampling_fock",
        },
    )
    assert qre_ps["logical_data_qubits"] == 180
    assert qre_ps["physical_qubits_est"] > 1000

    qre_zf = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "zeta_functions",
            "curve": "kedlaya_curve_g50_p65537",
            "method": "kedlaya_jacobian_hsp",
        },
    )
    assert qre_zf["total_logical_qubits"] > 500
    assert qre_zf["physical_qubits_est"] > 100_000

    qre_gr = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "group_representations",
            "instance": "jordan_sn_staircase_n190",
            "method": "young_yamanouchi_direct",
        },
    )
    assert qre_gr["total_logical_qubits"] > 500
    assert qre_gr["physical_qubits_est"] > 100_000

    qre_lf = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "lattice_filtering",
            "dimension_n": 256,
            "num_samples_m": 1024,
            "modulus_q": 521,
            "method": "primal_dual_qft_sis",
        },
    )
    assert qre_lf["total_logical_qubits"] > 10_000
    assert qre_lf["physical_qubits_est"] > 1_000_000

    qre_er = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "electrical_resistance",
            "network": "hypercube_q20",
            "method": "wang_quantum_walk_kernel",
        },
    )
    assert qre_er["total_logical_qubits"] > 40
    assert qre_er["physical_qubits_est"] > 10_000

    qre_dl = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "discrete_log",
            "instance": "nist_p256",
            "method": "elliptic_curve_proos_zalka",
        },
    )
    assert qre_dl["total_logical_qubits"] == 2330
    assert qre_dl["physical_qubits_est"] > 100_000

    qre_fac = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "factoring",
            "instance": "rsa_2048",
            "method": "ekera_hastad_short_dlp_factoring",
        },
    )
    assert qre_fac["total_logical_qubits"] > 6000
    assert qre_fac["physical_qubits_est"] > 5_000_000

    qre_pell = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "pells_equation",
            "instance": "buchmann_williams_2048",
            "method": "schmidt_compressed_regulator_hsp",
        },
    )
    assert qre_pell["total_logical_qubits"] > 6000
    assert qre_pell["physical_qubits_est"] > 1_000_000

    qre_pip = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "principal_ideal",
            "instance": "schmidt_pip_2048",
            "method": "schmidt_reduced_form_pip",
        },
    )
    assert qre_pip["total_logical_qubits"] > 8000
    assert qre_pip["physical_qubits_est"] > 1_000_000

    qre_ug = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "unit_group",
            "instance": "ehks_deg64_unit",
            "method": "ehks_continuous_gaussian_hsp",
        },
    )
    assert qre_ug["total_logical_qubits"] > 50_000
    assert qre_ug["physical_qubits_est"] > 5_000_000

    qre_cg = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "class_group",
            "instance": "iq_vdf_2048bit",
            "method": "hallgren_class_group_hsp",
        },
    )
    assert qre_cg["total_logical_qubits"] > 2000
    assert qre_cg["physical_qubits_est"] > 1_000_000

    qre_gs = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "gauss_sums",
            "instance": "fp_gauss_2048bit",
            "method": "vandam_seroussi_qpe",
        },
    )
    assert qre_gs["total_logical_qubits"] > 4000
    assert qre_gs["physical_qubits_est"] > 1_000_000

    qre_sl = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "structured_lattices",
            "instance": "cyc_m2048_crypto_1024d",
            "method": "cdw_stickelberger_ideal_svp_hsp",
        },
    )
    assert qre_sl["total_logical_qubits"] > 5000
    assert qre_sl["physical_qubits_est"] > 1_000_000

    qre_ls = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "linear_systems",
            "instance": "fem_well_conditioned_q40",
            "method": "costa_optimal_discrete_adiabatic",
        },
    )
    assert qre_ls["total_logical_qubits"] > 40
    assert qre_ls["physical_qubits_est"] > 10_000

    qre_ode = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "linear_differential_equations",
            "instance": "expander_oscillators_q40",
            "method": "babbush_coupled_oscillators",
        },
    )
    assert qre_ode["total_logical_qubits"] > 40
    assert qre_ode["physical_qubits_est"] > 10_000

    qre_nl_ode = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "nonlinear_differential_equations",
            "instance": "bernoulli_logistic_q40",
            "method": "krovi_carleman_taylor_qlsa",
        },
    )
    assert qre_nl_ode["total_logical_qubits"] > 40
    assert qre_nl_ode["physical_qubits_est"] > 10_000

    qre_spec_sums = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "spectral_sums",
            "instance": "hypercube_spd_q40",
            "method": "luongo_shao_qsvt_chebyshev_trace",
        },
    )
    assert qre_spec_sums["total_logical_qubits"] > 80
    assert qre_spec_sums["physical_qubits_est"] > 10_000

    qre_dqi = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "decoded_quantum_interferometry",
            "instance": "opi_reed_solomon_f65537_m65536",
            "method": "dqi_reed_solomon_opi",
        },
    )
    assert qre_dqi["total_logical_qubits"] > 1_000_000
    assert qre_dqi["physical_qubits_est"] > 100_000_000

    qre_qaoa = srv.call_tool(
        "estimate_logical_resources",
        {
            "algorithm": "quantum_approximate_optimization",
            "instance": "labs_sidelobe_n64",
            "method": "labs_quartic_sidelobe_qaoa",
        },
    )
    assert qre_qaoa["total_logical_qubits"] == 64
    assert qre_qaoa["physical_qubits_est"] > 10_000

    # 6. Resources & Prompts via JSON-RPC handler
    init_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert "prompts" in init_resp["result"]["capabilities"]

    res_list = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})["result"]["resources"]
    uris = {r["uri"] for r in res_list}
    assert len(res_list) == 33
    assert "tqg://manuals/eigenstates_and_thermal_states" in uris
    assert "tqg://manuals/quantum_chaos_and_dynamical_correlations" in uris
    assert "tqg://manuals/knot_invariants" in uris
    assert "tqg://manuals/three_manifold_invariants" in uris
    assert "tqg://manuals/partition_functions" in uris
    assert "tqg://manuals/weight_enumerators" in uris
    assert "tqg://manuals/matrix_powers" in uris
    assert "tqg://manuals/string_rewriting" in uris
    assert "tqg://manuals/probabilistic_sampling" in uris
    assert "tqg://manuals/zeta_functions" in uris
    assert "tqg://manuals/group_representations" in uris
    assert "tqg://manuals/lattice_filtering" in uris
    assert "tqg://manuals/electrical_resistance" in uris
    assert "tqg://manuals/discrete_log" in uris
    assert "tqg://manuals/factoring" in uris
    assert "tqg://manuals/pells_equation" in uris
    assert "tqg://manuals/principal_ideal" in uris
    assert "tqg://manuals/unit_group" in uris
    assert "tqg://manuals/class_group" in uris
    assert "tqg://manuals/gauss_sums" in uris
    assert "tqg://manuals/structured_lattices" in uris
    assert "tqg://manuals/linear_systems" in uris
    assert "tqg://manuals/linear_differential_equations" in uris
    assert "tqg://manuals/nonlinear_differential_equations" in uris
    assert "tqg://manuals/spectral_sums" in uris
    assert "tqg://manuals/decoded_quantum_interferometry" in uris
    assert "tqg://manuals/quantum_approximate_optimization" in uris
    knot_manual = srv.read_resource("tqg://manuals/knot_invariants")["text"]
    assert "Knot Invariants" in knot_manual and "Khovanov Homology" in knot_manual
    mfld_manual = srv.read_resource("tqg://manuals/three_manifold_invariants")["text"]
    assert "Three-Manifold Invariants" in mfld_manual and "Turaev" in mfld_manual
    pf_manual = srv.read_resource("tqg://manuals/partition_functions")["text"]
    assert "Partition Functions" in pf_manual and "Chebyshev" in pf_manual
    we_manual = srv.read_resource("tqg://manuals/weight_enumerators")["text"]
    assert "Weight Enumerators" in we_manual and "MacWilliams" in we_manual
    mp_manual = srv.read_resource("tqg://manuals/matrix_powers")["text"]
    assert "Matrix Powers" in mp_manual and "Chebyshev" in mp_manual
    sr_manual = srv.read_resource("tqg://manuals/string_rewriting")["text"]
    assert "String Rewriting" in sr_manual and "Janzing" in sr_manual
    ps_manual = srv.read_resource("tqg://manuals/probabilistic_sampling")["text"]
    assert "Probabilistic Sampling" in ps_manual and "BosonSampling" in ps_manual
    zf_manual = srv.read_resource("tqg://manuals/zeta_functions")["text"]
    assert "Zeta Functions" in zf_manual and "Kedlaya" in zf_manual
    gr_manual = srv.read_resource("tqg://manuals/group_representations")["text"]
    assert "Group Representations" in gr_manual and "Kronecker" in gr_manual
    lf_manual = srv.read_resource("tqg://manuals/lattice_filtering")["text"]
    assert "Lattice Problems by Filtering" in lf_manual and "Gram" in lf_manual
    er_manual = srv.read_resource("tqg://manuals/electrical_resistance")["text"]
    assert "Electrical Resistance" in er_manual and "Wang" in er_manual
    dl_manual = srv.read_resource("tqg://manuals/discrete_log")["text"]
    assert "Discrete-log" in dl_manual and "Shor" in dl_manual
    fac_manual = srv.read_resource("tqg://manuals/factoring")["text"]
    assert "Factoring" in fac_manual and "Gidney" in fac_manual
    pell_manual = srv.read_resource("tqg://manuals/pells_equation")["text"]
    assert "Pell's Equation" in pell_manual and "Hallgren" in pell_manual
    pip_manual = srv.read_resource("tqg://manuals/principal_ideal")["text"]
    assert "Principal Ideal" in pip_manual and "Biasse" in pip_manual
    ug_manual = srv.read_resource("tqg://manuals/unit_group")["text"]
    assert "Unit Group" in ug_manual and "Dirichlet" in ug_manual
    cg_manual = srv.read_resource("tqg://manuals/class_group")["text"]
    assert "Class Group" in cg_manual and "Hallgren" in cg_manual
    gs_manual = srv.read_resource("tqg://manuals/gauss_sums")["text"]
    assert "Gauss Sums" in gs_manual and "van Dam" in gs_manual
    sl_manual = srv.read_resource("tqg://manuals/structured_lattices")["text"]
    assert "Algebraically Structured Lattice Problems" in sl_manual and "Stickelberger" in sl_manual
    ls_manual = srv.read_resource("tqg://manuals/linear_systems")["text"]
    assert "Linear Systems" in ls_manual and "Moore" in ls_manual
    ode_manual = srv.read_resource("tqg://manuals/linear_differential_equations")["text"]
    assert "Solving Linear Differential Equations" in ode_manual and "Duhamel" in ode_manual
    nl_ode_manual = srv.read_resource("tqg://manuals/nonlinear_differential_equations")["text"]
    assert "Solving Nonlinear Differential Equations" in nl_ode_manual and "Carleman" in nl_ode_manual
    ss_manual = srv.read_resource("tqg://manuals/spectral_sums")["text"]
    assert "Estimating Determinants and Other Spectral Sums" in ss_manual and "Luongo" in ss_manual
    dqi_manual = srv.read_resource("tqg://manuals/decoded_quantum_interferometry")["text"]
    assert "Optimization by Decoded Quantum Interferometry" in dqi_manual and "Krawtchouk" in dqi_manual
    qaoa_manual = srv.read_resource("tqg://manuals/quantum_approximate_optimization")["text"]
    assert "Quantum Approximate Optimization" in qaoa_manual and "Parisi" in qaoa_manual

    prompts = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "prompts/list"})["result"]["prompts"]
    assert len(prompts) == 31
    p_knot = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "prompts/get",
            "params": {"name": "evaluate_knot_invariant_workflow", "arguments": {"knot_description": "figure_eight", "closure": "plat"}},
        }
    )["result"]
    assert "figure_eight" in p_knot["messages"][0]["content"]["text"]

    p_3m = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "prompts/get",
            "params": {"name": "evaluate_three_manifold_workflow", "arguments": {"manifold_description": "poincare_sphere", "presentation": "surgery"}},
        }
    )["result"]
    assert "poincare_sphere" in p_3m["messages"][0]["content"]["text"]

    p_pf = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "prompts/get",
            "params": {"name": "evaluate_partition_function_workflow", "arguments": {"model_description": "k4_spin_glass", "beta": "0.65j"}},
        }
    )["result"]
    assert "k4_spin_glass" in p_pf["messages"][0]["content"]["text"]

    p_we = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "prompts/get",
            "params": {"name": "evaluate_weight_enumerator_workflow", "arguments": {"code_description": "knill_laflamme_bqp_4", "enumerator_type": "knill_laflamme_bqp"}},
        }
    )["result"]
    assert "knill_laflamme_bqp_4" in p_we["messages"][0]["content"]["text"]

    p_mp = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "prompts/get",
            "params": {"name": "evaluate_matrix_powers_workflow", "arguments": {"matrix_description": "janzing_wocjan_ternary_4", "power": 3}},
        }
    )["result"]
    assert "janzing_wocjan_ternary_4" in p_mp["messages"][0]["content"]["text"]

    p_sr = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "prompts/get",
            "params": {"name": "evaluate_string_rewriting_workflow", "arguments": {"system_description": "janzing_wocjan_bqp_4", "steps": 3}},
        }
    )["result"]
    assert "janzing_wocjan_bqp_4" in p_sr["messages"][0]["content"]["text"]

    p_ps = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_probabilistic_sampling_workflow",
                "arguments": {"instance_description": "shepherd_bremner_qr_5", "distribution_type": "iqp_x_program"},
            },
        }
    )["result"]
    assert "shepherd_bremner_qr_5" in p_ps["messages"][0]["content"]["text"]

    p_zf = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_zeta_function_workflow",
                "arguments": {"curve_description": "hyperelliptic_g2_f3", "zeta_type": "jacobian_class_group"},
            },
        }
    )["result"]
    assert "hyperelliptic_g2_f3" in p_zf["messages"][0]["content"]["text"]

    p_gr = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_group_representation_workflow",
                "arguments": {"instance_description": "kronecker_s5_mult2_32_311_311", "problem_type": "kronecker_coefficient"},
            },
        }
    )["result"]
    assert "kronecker_s5_mult2_32_311_311" in p_gr["messages"][0]["content"]["text"]

    p_lf = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_lattice_filtering_workflow",
                "arguments": {"instance_description": "clz_slwe_uniform_q5_b1", "problem_type": "slwe_linear_filtering"},
            },
        }
    )["result"]
    assert "clz_slwe_uniform_q5_b1" in p_lf["messages"][0]["content"]["text"]

    p_er = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 16,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_electrical_resistance_workflow",
                "arguments": {"network_description": "resistor_cube_q3_body", "problem_type": "effective_resistance"},
            },
        }
    )["result"]
    assert "resistor_cube_q3_body" in p_er["messages"][0]["content"]["text"]

    p_dl = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 17,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_discrete_log_workflow",
                "arguments": {"instance_description": "ec_f11_prime_ord13", "problem_type": "elliptic_curve_dlp"},
            },
        }
    )["result"]
    assert "ec_f11_prime_ord13" in p_dl["messages"][0]["content"]["text"]

    p_fac = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 18,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_factoring_workflow",
                "arguments": {"instance_description": "grosshans_safe_77", "problem_type": "safe_semiprime"},
            },
        }
    )["result"]
    assert "grosshans_safe_77" in p_fac["messages"][0]["content"]["text"]

    p_pell = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 19,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_pells_equation_workflow",
                "arguments": {"instance_description": "pell_d61_bhaskara_fermat", "problem_type": "pell_regulator"},
            },
        }
    )["result"]
    assert "pell_d61_bhaskara_fermat" in p_pell["messages"][0]["content"]["text"]

    p_pip = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_principal_ideal_workflow",
                "arguments": {"instance_description": "biasse_song_cubic_q_cbrt2", "problem_type": "arbitrary_degree_pip"},
            },
        }
    )["result"]
    assert "biasse_song_cubic_q_cbrt2" in p_pip["messages"][0]["content"]["text"]

    p_ug = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_unit_group_workflow",
                "arguments": {"instance_description": "biquadratic_q_sqrt2_sqrt3", "problem_type": "arbitrary_degree_unit_group"},
            },
        }
    )["result"]
    assert "biquadratic_q_sqrt2_sqrt3" in p_ug["messages"][0]["content"]["text"]

    p_cg = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_class_group_workflow",
                "arguments": {"instance_description": "iq_disc_neg84_z2xz2", "problem_type": "noncyclic_class_group"},
            },
        }
    )["result"]
    assert "iq_disc_neg84_z2xz2" in p_cg["messages"][0]["content"]["text"]

    p_gs = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 23,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_gauss_sums_workflow",
                "arguments": {"instance_description": "tal_factorial_p13_d3", "problem_type": "modular_factorial_jacobi_sum"},
            },
        }
    )["result"]
    assert "tal_factorial_p13_d3" in p_gs["messages"][0]["content"]["text"]

    p_sl = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 24,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_structured_lattices_workflow",
                "arguments": {"instance_description": "cyc_m23_stickelberger_nonprincipal", "problem_type": "stickelberger_class_relation"},
            },
        }
    )["result"]
    assert "cyc_m23_stickelberger_nonprincipal" in p_sl["messages"][0]["content"]["text"]

    p_ls = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 25,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_linear_systems_workflow",
                "arguments": {"instance_description": "clader_ill_conditioned_spai_4", "problem_type": "preconditioned_spai_scattering"},
            },
        }
    )["result"]
    assert "clader_ill_conditioned_spai_4" in p_ls["messages"][0]["content"]["text"]

    p_ode = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 26,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_linear_differential_equations_workflow",
                "arguments": {"instance_description": "babbush_expander_oscillators_4", "problem_type": "coupled_harmonic_oscillators"},
            },
        }
    )["result"]
    assert "babbush_expander_oscillators_4" in p_ode["messages"][0]["content"]["text"]

    p_nl_ode = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 27,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_nonlinear_differential_equations_workflow",
                "arguments": {"instance_description": "carleman_dissipative_quadratic_2", "problem_type": "dissipative_quadratic_ode_state"},
            },
        }
    )["result"]
    assert "carleman_dissipative_quadratic_2" in p_nl_ode["messages"][0]["content"]["text"]

    p_spec_sums = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 28,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_spectral_sums_workflow",
                "arguments": {"instance_description": "glm_dyadic_spd_4", "problem_type": "log_determinant"},
            },
        }
    )["result"]
    assert "glm_dyadic_spd_4" in p_spec_sums["messages"][0]["content"]["text"]

    p_dqi = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 29,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_decoded_quantum_interferometry_workflow",
                "arguments": {"instance_description": "reed_solomon_opi_f5_4x3", "problem_type": "optimal_polynomial_intersection"},
            },
        }
    )["result"]
    assert "reed_solomon_opi_f5_4x3" in p_dqi["messages"][0]["content"]["text"]

    p_qaoa = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 30,
            "method": "prompts/get",
            "params": {
                "name": "evaluate_quantum_approximate_optimization_workflow",
                "arguments": {"instance_description": "labs_barker_n5", "problem_type": "labs_merit_factor"},
            },
        }
    )["result"]
    assert "labs_barker_n5" in p_qaoa["messages"][0]["content"]["text"]

    # 7. Quantum Chaos MCP tools
    ana_bw = srv.call_tool(
        "analyze_quantum_chaos",
        {"brickwork_only": True, "num_qubits": 50, "brickwork_depth": 4, "operator_w": "Z20", "operator_v": "X22"},
    )
    assert ana_bw["num_qubits"] == 50 and "otoc_estimate" in ana_bw

    est_chaos = srv.call_tool(
        "estimate_quantum_chaos_or_correlator",
        {
            "hamiltonian": {"ZZ": -1.0, "XI": -0.8, "IX": -0.8},
            "evolution_time": 0.6,
            "correlation_type": "otoc",
            "ensemble": "infinite_temperature",
            "target_language": "cirq",
        },
    )
    assert est_chaos["executed_language"] == "cirq"
    assert abs(est_chaos["expectation_values"][0] - est_chaos["diagnostics"]["exact_correlator_real"]) < 5e-3

    # 8. Knot Invariants MCP tools: analyze, QIR compile, Cirq execution, Pareto benchmark & SVG card
    ana_k = srv.call_tool("analyze_knot_invariants", {"knot": "trefoil", "closure": "trace"})
    assert ana_k["writhe"] == 3 and ana_k["khovanov_homology"]["categorifies_jones_verified"] is True

    comp_k = srv.call_tool(
        "compile_knot_invariant_subroutine",
        {"knot": "figure_eight", "closure": "plat", "root_of_unity_k": 5, "export_format": "qir"},
    )
    assert comp_k["export_format"] == "qir" and "__quantum__qis__" in comp_k["qasm"]

    est_k = srv.call_tool(
        "estimate_knot_invariant",
        {
            "knot": "trefoil",
            "closure": "plat",
            "root_of_unity_k": 5,
            "target_language": "cirq",
        },
    )
    t5 = cmath.exp(2j * math.pi / 5)
    exact_tref = t5 + t5**3 - t5**4
    assert est_k["executed_language"] == "cirq"
    assert np.isclose(est_k["diagnostics"]["estimated_invariant_real"], exact_tref.real, atol=1e-9)

    bench_k = srv.call_tool("run_pareto_benchmark", {"algorithm": "knot_invariants", "knot": "figure_eight", "closure": "plat"})
    assert len(bench_k["points"]) >= 4

    card_k = srv.call_tool("render_subroutine_card", {"algorithm": "knot_invariants", "knot": "figure_eight", "closure": "plat"})
    assert "<svg" in card_k["svg"]

    # 9. Three-Manifold Invariants MCP tools: analyze, QIR compile, Cirq execution, Pareto benchmark & SVG card
    ana_3m = srv.call_tool("analyze_three_manifold", {"manifold": "poincare_sphere", "roots_of_unity_r": [5]})
    assert ana_3m["homology"]["is_integer_homology_sphere"] is True
    assert ana_3m["quantum_invariants"]["r=5"]["turaev_walker_verified"] is True
    assert ana_3m["cohomology"]["poincare_duality_verified"] is True

    comp_3m = srv.call_tool(
        "compile_three_manifold_subroutine",
        {"manifold": "lens_3_1", "presentation": "heegaard", "root_of_unity_r": 5, "export_format": "qir"},
    )
    assert comp_3m["export_format"] == "qir" and "__quantum__qis__" in comp_3m["qasm"]

    est_3m = srv.call_tool(
        "estimate_three_manifold_invariant",
        {
            "manifold": "lens_3_1",
            "presentation": "heegaard",
            "invariant_type": "turaev_viro",
            "root_of_unity_r": 5,
            "normalization": "s3",
            "target_language": "cirq",
        },
    )
    assert est_3m["executed_language"] == "cirq"
    assert np.isclose(
        est_3m["diagnostics"]["estimated_turaev_viro"],
        est_3m["diagnostics"]["exact_turaev_viro_s3"],
        atol=1e-9,
    )

    bench_3m = srv.call_tool("run_pareto_benchmark", {"algorithm": "three_manifold_invariants", "manifold": "genus2_lickorish"})
    assert len(bench_3m["points"]) >= 4

    card_3m = srv.call_tool("render_subroutine_card", {"algorithm": "three_manifold_invariants", "manifold": "genus2_lickorish"})
    assert "<svg" in card_3m["svg"]

    # 10. Partition Functions MCP tools: analyze, QIR compile, Cirq execution, Pareto benchmark & SVG card
    ana_pf = srv.call_tool("analyze_partition_function", {"model": "cycle_4", "beta": 0.45})
    assert ana_pf["duality_verifications"]["ising_potts_q2_duality_verified"] is True
    assert ana_pf["duality_verifications"]["eulerian_high_temp_verified"] is True

    comp_pf = srv.call_tool(
        "compile_partition_function_subroutine",
        {
            "model": "k4_spin_glass",
            "imaginary_beta": 0.65,
            "method": "vdn_cluster_spin",
            "export_format": "qir",
        },
    )
    assert comp_pf["export_format"] == "qir" and "__quantum__qis__" in comp_pf["qasm"]

    est_pf = srv.call_tool(
        "estimate_partition_function",
        {
            "model": "k4_spin_glass",
            "imaginary_beta": 0.65,
            "method": "vdn_cluster_spin",
            "target_language": "cirq",
        },
    )
    assert est_pf["executed_language"] == "cirq"
    assert np.isclose(
        est_pf["diagnostics"]["estimated_partition_real"],
        est_pf["diagnostics"]["exact_partition_real"],
        atol=1e-9,
    )
    assert np.isclose(
        est_pf["diagnostics"]["estimated_partition_imag"],
        est_pf["diagnostics"]["exact_partition_imag"],
        atol=1e-9,
    )

    bench_pf = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "partition_functions", "model": "k4_spin_glass", "imaginary_beta": 0.65},
    )
    assert len(bench_pf["points"]) >= 4

    card_pf = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "partition_functions", "model": "k4_spin_glass", "imaginary_beta": 0.65},
    )
    assert "<svg" in card_pf["svg"]

    # 11. Weight Enumerators MCP tools: analyze, QIR compile, Cirq execution, QEC Bell, Pareto benchmark & SVG card
    ana_we = srv.call_tool("analyze_weight_enumerator", {"code": "extended_hamming_8_4", "x_var": 1.2, "y_var": 2.3})
    assert ana_we["is_self_dual"] is True and ana_we["macwilliams_identity_verified"] is True

    comp_we = srv.call_tool(
        "compile_weight_enumerator_subroutine",
        {
            "code": "knill_laflamme_bqp_4",
            "x_var": 4.0,
            "y_var": 3.0,
            "method": "qwgt_control_free_clifford",
            "export_format": "qir",
        },
    )
    assert comp_we["export_format"] == "qir" and "__quantum__qis__" in comp_we["qasm"]

    est_we = srv.call_tool(
        "estimate_weight_enumerator",
        {
            "code": "knill_laflamme_bqp_4",
            "x_var": 4.0,
            "y_var": 3.0,
            "method": "knill_laflamme_pauli_network",
            "target_language": "cirq",
        },
    )
    assert est_we["executed_language"] == "cirq"
    assert np.isclose(est_we["diagnostics"]["estimated_enumerator_real"], 321.0, atol=1e-9)
    assert est_we["diagnostics"]["estimated_qwgt_sign"] == 1

    est_qec = srv.call_tool(
        "estimate_weight_enumerator",
        {
            "code": "five_qubit_5_1_3",
            "method": "transversal_bell_shadow",
        },
    )
    assert est_qec["diagnostics"]["estimated_quantum_distance"] == 3

    bench_we = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "weight_enumerators", "code": "knill_laflamme_bqp_4", "x_var": 4.0, "y_var": 3.0},
    )
    assert len(bench_we["points"]) >= 3

    card_we = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "weight_enumerators", "code": "knill_laflamme_bqp_4", "x_var": 4.0, "y_var": 3.0},
    )
    assert "<svg" in card_we["svg"]

    # 12. Matrix Powers MCP tools: analyze, QIR compile, Cirq execution, DQC1 trace, Pareto benchmark & SVG card
    ana_mp = srv.call_tool("analyze_matrix_powers", {"matrix": "janzing_wocjan_ternary_4", "power": 3})
    assert ana_mp["is_ternary_bqp"] is True and np.isclose(ana_mp["diagonal_element_ii"]["real"], 6.0)

    comp_mp = srv.call_tool(
        "compile_matrix_powers_subroutine",
        {
            "matrix": "janzing_wocjan_ternary_4",
            "power": 3,
            "row_index": 0,
            "method": "cfree_prep_pauli_lcu",
            "export_format": "qir",
        },
    )
    assert comp_mp["export_format"] == "qir" and "__quantum__qis__" in comp_mp["qasm"]

    est_mp = srv.call_tool(
        "estimate_matrix_power",
        {
            "matrix": "janzing_wocjan_ternary_4",
            "power": 3,
            "row_index": 0,
            "method": "cfree_prep_pauli_lcu",
            "target_language": "cirq",
        },
    )
    assert est_mp["executed_language"] == "cirq"
    assert np.isclose(est_mp["diagnostics"]["estimated_power_real"], 6.0, atol=1e-8)

    est_mp_tr = srv.call_tool(
        "estimate_matrix_power",
        {
            "matrix": "triangle_prism_6",
            "power": 3,
            "problem_type": "normalized_trace",
            "method": "dqc1_schatten_trace",
        },
    )
    assert np.isclose(est_mp_tr["diagnostics"]["estimated_unnormalized_trace_real"], 12.0, atol=1e-8)

    bench_mp = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "matrix_powers", "matrix": "janzing_wocjan_ternary_4", "power": 3},
    )
    assert len(bench_mp["points"]) >= 4

    card_mp = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "matrix_powers", "matrix": "janzing_wocjan_ternary_4", "power": 3},
    )
    assert "<svg" in card_mp["svg"]

    # 13. String Rewriting MCP tools: analyze, QIR compile, Cirq execution, Semi-Thue clock, Pareto benchmark & SVG card
    ana_sr = srv.call_tool("analyze_string_rewriting", {"system": "janzing_wocjan_bqp_4", "steps": 3})
    assert np.isclose(ana_sr["path_difference_delta_real"], 14.0) and ana_sr["path_difference_sign"] == 1

    comp_sr = srv.call_tool(
        "compile_string_rewriting_subroutine",
        {
            "system": "janzing_wocjan_bqp_4",
            "steps": 2,
            "method": "cfree_pauli_rewriting_lcu",
            "export_format": "qir",
        },
    )
    assert comp_sr["export_format"] == "qir" and "__quantum__qis__" in comp_sr["qasm"]

    est_sr = srv.call_tool(
        "estimate_string_rewriting",
        {
            "system": "janzing_wocjan_bqp_4",
            "steps": 3,
            "method": "cfree_pauli_rewriting_lcu",
            "target_language": "cirq",
        },
    )
    assert est_sr["executed_language"] == "cirq"
    assert np.isclose(est_sr["diagnostics"]["estimated_rewriting_real"], 14.0, atol=1e-8)

    est_sr_cfg = srv.call_tool(
        "estimate_string_rewriting",
        {
            "system": "cfg_catalan_ambiguous",
            "method": "cfg_pda_configuration_walk",
        },
    )
    assert np.isclose(est_sr_cfg["diagnostics"]["estimated_rewriting_real"], 5.0, atol=1e-8)

    bench_sr = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "string_rewriting", "system": "janzing_wocjan_bqp_4", "steps": 2},
    )
    assert len(bench_sr["points"]) >= 4

    card_sr = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "string_rewriting", "system": "janzing_wocjan_bqp_4", "steps": 2},
    )
    assert "<svg" in card_sr["svg"]

    # 14. Probabilistic Sampling MCP tools: analyze, QIR compile, Cirq IQP, BosonSampling, Pareto benchmark & SVG card
    ana_ps = srv.call_tool("analyze_probabilistic_sampling", {"instance": "shepherd_bremner_qr_5"})
    assert ana_ps["shepherd_bremner_matroid"]["matches_cos_sq_pi_8"] is True

    comp_ps = srv.call_tool(
        "compile_probabilistic_sampling_subroutine",
        {
            "instance": "shepherd_bremner_qr_5",
            "method": "iqp_x_program",
            "export_format": "qir",
        },
    )
    assert comp_ps["export_format"] == "qir" and "__quantum__qis__" in comp_ps["qasm"]

    est_ps = srv.call_tool(
        "estimate_probabilistic_sampling",
        {
            "instance": "shepherd_bremner_qr_5",
            "target_language": "cirq",
        },
    )
    assert est_ps["executed_language"] == "cirq"
    assert np.isclose(est_ps["diagnostics"]["estimated_secret_bias_prob_zero"], math.cos(math.pi / 8.0) ** 2, atol=1e-10)

    est_ps_bs = srv.call_tool(
        "estimate_probabilistic_sampling",
        {
            "instance": "boson_qft_4m_3p",
        },
    )
    assert est_ps_bs["diagnostics"]["fock_total_variation_distance"] < 1e-11

    bench_ps = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "probabilistic_sampling", "instance": "log_concave_separable_2d"},
    )
    assert len(bench_ps["points"]) >= 3

    card_ps = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "probabilistic_sampling", "instance": "shepherd_bremner_qr_5"},
    )
    assert "<svg" in card_ps["svg"]

    # 15. Zeta Functions MCP tools: analyze, QIR compile, Cirq Frobenius, Riemann critical zero, Pareto benchmark & SVG card
    ana_zf = srv.call_tool("analyze_zeta_function", {"curve": "hyperelliptic_g2_f3"})
    assert ana_zf["kedlaya_fried_exact_match"] is True
    assert ana_zf["weil_l_polynomial"] == [1, 3, 7, 9, 9]

    comp_zf = srv.call_tool(
        "compile_zeta_function_subroutine",
        {
            "curve": "elliptic_f5_weierstrass",
            "method": "frobenius_unitary_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_zf["export_format"] == "qir" and "__quantum__qis__" in comp_zf["qasm"]

    est_zf = srv.call_tool(
        "estimate_zeta_function",
        {
            "curve": "twisted_fermat_quartic_f5",
            "extension_r": 2,
            "method": "frobenius_unitary_interferometer",
            "target_language": "cirq",
        },
    )
    assert est_zf["executed_language"] == "cirq"
    assert np.isclose(est_zf["diagnostics"]["estimated_point_count_r"], 20.0, atol=1e-10)

    est_zf_riem = srv.call_tool(
        "estimate_zeta_function",
        {
            "curve": "riemann_critical_first_zero",
        },
    )
    assert est_zf_riem["diagnostics"]["estimated_zeta_abs"] < 1e-13

    bench_zf = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "zeta_functions", "curve": "elliptic_f7_fermat_cubic"},
    )
    assert len(bench_zf["points"]) >= 4

    card_zf = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "zeta_functions", "curve": "elliptic_f5_weierstrass"},
    )
    assert "<svg" in card_zf["svg"]

    # 16. Group Representations MCP tools: analyze, QIR compile, Cirq spinor, S_5 Kronecker g=2, Pareto benchmark & SVG card
    ana_gr = srv.call_tool("analyze_group_representation", {"instance": "kronecker_s5_mult2_32_311_311"})
    assert ana_gr["kronecker_coefficient"] == 2
    assert ana_gr["dimension_sum_identity_verified"] is True

    comp_gr = srv.call_tool(
        "compile_group_representation_subroutine",
        {
            "instance": "s3_standard_2_1",
            "method": "young_yamanouchi_direct",
            "export_format": "qir",
        },
    )
    assert comp_gr["export_format"] == "qir" and "__quantum__qis__" in comp_gr["qasm"]

    est_gr = srv.call_tool(
        "estimate_group_representation",
        {
            "instance": "so4_chiral_spinor_plus",
            "method": "spinor_majorana_pauli_network",
            "target_language": "cirq",
        },
    )
    assert est_gr["executed_language"] == "cirq"
    assert np.isclose(
        est_gr["diagnostics"]["estimated_value_real"],
        est_gr["diagnostics"]["exact_value_real"],
        atol=1e-10,
    )

    est_gr_kron = srv.call_tool(
        "estimate_group_representation",
        {
            "instance": "kronecker_s5_mult2_32_311_311",
        },
    )
    assert np.isclose(est_gr_kron["diagnostics"]["estimated_multiplicity"], 2.0, atol=1e-10)

    bench_gr = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "group_representations", "instance": "s3_standard_2_1"},
    )
    assert len(bench_gr["points"]) >= 2

    card_gr = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "group_representations", "instance": "s3_standard_2_1"},
    )
    assert "<svg" in card_gr["svg"]

    # 17. Lattice Problems by Filtering MCP tools: analyze, QIR compile, Cirq BDD, F_3-SIS, Pareto benchmark & SVG card
    ana_lf = srv.call_tool("analyze_lattice_filtering", {"instance": "clz_slwe_uniform_q5_b1"})
    assert ana_lf["dft_rank"] == 5 and ana_lf["zero_false_positive_verified"] is True

    comp_lf = srv.call_tool(
        "compile_lattice_filtering_subroutine",
        {
            "instance": "regev_bdd_dyadic_q4_in_lattice",
            "method": "dyadic_qubit_clifford_filter",
            "export_format": "qir",
        },
    )
    assert comp_lf["export_format"] == "qir" and "__quantum__qis__" in comp_lf["qasm"]

    est_lf_bdd = srv.call_tool(
        "estimate_lattice_filtering",
        {
            "instance": "regev_bdd_dyadic_q4_in_lattice",
            "method": "dyadic_qubit_clifford_filter",
            "target_language": "cirq",
        },
    )
    assert est_lf_bdd["executed_language"] == "cirq"
    assert np.isclose(est_lf_bdd["diagnostics"]["estimated_coset_overlap_real"], 1.0, atol=1e-10)

    est_lf_sis = srv.call_tool(
        "estimate_lattice_filtering",
        {"instance": "clz_sis_binary_f3_m3"},
    )
    assert np.isclose(est_lf_sis["diagnostics"]["estimated_valid_sis_probability"], 1.0, atol=1e-10)

    bench_lf = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "lattice_filtering", "instance": "clz_slwe_uniform_q5_b1"},
    )
    assert len(bench_lf["points"]) >= 3

    card_lf = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "lattice_filtering", "instance": "clz_slwe_uniform_q5_b1"},
    )
    assert "<svg" in card_lf["svg"]

    # 18. Electrical Resistance MCP tools: analyze, QIR compile, Cirq Kron, QSVT current, Pareto benchmark & SVG card
    ana_er = srv.call_tool("analyze_electrical_resistance", {"network": "wheatstone_bridge_unbalanced"})
    assert np.isclose(ana_er["effective_resistance"], 170.0 / 71.0, atol=1e-12)
    assert ana_er["foster_theorem_verified"] is True

    comp_er = srv.call_tool(
        "compile_electrical_resistance_subroutine",
        {
            "network": "series_parallel_diamond_4",
            "method": "series_parallel_star_mesh_reducer",
            "export_format": "qir",
        },
    )
    assert comp_er["export_format"] == "qir" and "__quantum__qis__" in comp_er["qasm"]

    est_er_cirq = srv.call_tool(
        "estimate_electrical_resistance",
        {
            "network": "series_parallel_diamond_4",
            "method": "series_parallel_star_mesh_reducer",
            "target_language": "cirq",
        },
    )
    assert est_er_cirq["executed_language"] == "cirq"
    assert np.isclose(est_er_cirq["diagnostics"]["estimated_effective_resistance"], 2.0, atol=1e-10)

    est_er_curr = srv.call_tool(
        "estimate_electrical_resistance",
        {
            "network": "wheatstone_bridge_unbalanced",
            "problem_type": "edge_current",
            "probe_edge": [2, 1],
            "method": "qsvt_laplacian_resolvent",
        },
    )
    assert np.isclose(est_er_curr["diagnostics"]["estimated_probe_current"], -2.0 / 71.0, atol=1e-4)

    bench_er = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "electrical_resistance", "network": "series_parallel_diamond_4"},
    )
    assert len(bench_er["points"]) >= 4

    card_er = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "electrical_resistance", "network": "resistor_cube_q3_body"},
    )
    assert "<svg" in card_er["svg"]

    # 19. Discrete-log MCP tools: analyze, QIR compile, Cirq dyadic, Ekera short-DLP, Pareto benchmark & SVG card
    ana_dl = srv.call_tool("analyze_discrete_log", {"instance": "ec_f11_prime_ord13"})
    assert ana_dl["discrete_log_s"] == 7 and ana_dl["hasse_bound_verified"] is True

    comp_dl = srv.call_tool(
        "compile_discrete_log_subroutine",
        {
            "instance": "shor_mod5_dyadic",
            "method": "pohlig_hellman_dyadic_lifting",
            "export_format": "qir",
        },
    )
    assert comp_dl["export_format"] == "qir" and "__quantum__qis__" in comp_dl["qasm"]

    est_dl_cirq = srv.call_tool(
        "estimate_discrete_log",
        {
            "instance": "shor_mod5_dyadic",
            "method": "pohlig_hellman_dyadic_lifting",
            "target_language": "cirq",
        },
    )
    assert est_dl_cirq["executed_language"] == "cirq"
    assert est_dl_cirq["diagnostics"]["estimated_discrete_log"] == 3

    est_dl_ek = srv.call_tool(
        "estimate_discrete_log",
        {
            "instance": "ekera_short_mod23_m3",
            "method": "ekera_short_dlp_asymmetric",
        },
    )
    assert est_dl_ek["diagnostics"]["estimated_discrete_log"] == 5

    bench_dl = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "discrete_log", "instance": "shor_mod7_primitive"},
    )
    assert len(bench_dl["points"]) >= 4

    card_dl = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "discrete_log", "instance": "shor_mod5_dyadic"},
    )
    assert "<svg" in card_dl["svg"]

    # 20. Factoring MCP tools: analyze, QIR compile, Cirq CNOT involution, Ekera-Hastad RSA, Pareto benchmark & SVG card
    ana_fac = srv.call_tool("analyze_factoring", {"instance": "cunningham_2p64_minus1"})
    assert ana_fac["prime_factors"] == [3, 5, 17, 257, 641, 65537, 6700417]

    comp_fac = srv.call_tool(
        "compile_factoring_subroutine",
        {
            "instance": "shor_15_involution_a4",
            "method": "compiled_modular_involution_qpe",
            "export_format": "qir",
        },
    )
    assert comp_fac["export_format"] == "qir" and "__quantum__qis__" in comp_fac["qasm"]

    est_fac_cirq = srv.call_tool(
        "estimate_factoring",
        {
            "instance": "shor_15_involution_a4",
            "method": "compiled_modular_involution_qpe",
            "target_language": "cirq",
        },
    )
    assert est_fac_cirq["executed_language"] == "cirq"
    assert est_fac_cirq["diagnostics"]["estimated_factors"] == [3, 5]

    est_fac_eh = srv.call_tool(
        "estimate_factoring",
        {
            "instance": "ekera_hastad_33",
            "method": "ekera_hastad_short_dlp_factoring",
        },
    )
    assert est_fac_eh["diagnostics"]["estimated_factors"] == [3, 11]

    bench_fac = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "factoring", "instance": "shor_15_canonical"},
    )
    assert len(bench_fac["points"]) >= 4

    card_fac = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "factoring", "instance": "shor_15_involution_a4"},
    )
    assert "<svg" in card_fac["svg"]

    # 21. Pell's Equation MCP tools: analyze, QIR compile, Cirq dyadic, Hallgren d=61, Pareto benchmark & SVG card
    ana_pell = srv.call_tool("analyze_pells_equation", {"instance": "pell_d61_bhaskara_fermat"})
    assert ana_pell["fundamental_x1"] == 1_766_319_049 and ana_pell["rounded_regulator"] == 22

    comp_pell = srv.call_tool(
        "compile_pells_equation_subroutine",
        {
            "instance": "rd_fermat_d17",
            "method": "compiled_rd_type_regulator_circuit",
            "export_format": "qir",
        },
    )
    assert comp_pell["export_format"] == "qir" and "__quantum__qis__" in comp_pell["qasm"]

    est_pell_cirq = srv.call_tool(
        "estimate_pells_equation",
        {
            "instance": "rd_fermat_d17",
            "method": "compiled_rd_type_regulator_circuit",
            "target_language": "cirq",
        },
    )
    assert est_pell_cirq["executed_language"] == "cirq"
    assert est_pell_cirq["diagnostics"]["estimated_rounded_regulator"] == 4
    assert est_pell_cirq["diagnostics"]["estimated_fundamental_x1"] == 33

    est_pell_h = srv.call_tool(
        "estimate_pells_equation",
        {
            "instance": "pell_d61_bhaskara_fermat",
            "method": "schmidt_compressed_regulator_hsp",
        },
    )
    assert est_pell_h["diagnostics"]["estimated_rounded_regulator"] == 22
    assert est_pell_h["diagnostics"]["estimated_fundamental_x1"] == 1_766_319_049

    bench_pell = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "pells_equation", "instance": "pell_d2_silver_ratio"},
    )
    assert len(bench_pell["points"]) >= 4

    card_pell = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "pells_equation", "instance": "rd_fermat_d17"},
    )
    assert "<svg" in card_pell["svg"]

    # 22. Principal Ideal MCP tools: analyze, QIR compile, Cirq dyadic, Biasse-Song cubic, Pareto benchmark & SVG card
    ana_pip = srv.call_tool("analyze_principal_ideal", {"instance": "pip_d13_principal_gen"})
    assert ana_pip["is_principal"] is True and ana_pip["rounded_log_alpha"] == 3

    comp_pip = srv.call_tool(
        "compile_principal_ideal_subroutine",
        {
            "instance": "pip_d17_dyadic_principal",
            "method": "compiled_dyadic_generator_circuit",
            "export_format": "qir",
        },
    )
    assert comp_pip["export_format"] == "qir" and "__quantum__qis__" in comp_pip["qasm"]

    est_pip_cirq = srv.call_tool(
        "estimate_principal_ideal",
        {
            "instance": "pip_d17_dyadic_principal",
            "method": "compiled_dyadic_generator_circuit",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_pip_cirq["executed_language"] == "cirq"
    assert est_pip_cirq["diagnostics"]["estimated_is_principal"] is True
    assert est_pip_cirq["diagnostics"]["estimated_rounded_log_alpha"] == 2

    est_pip_bs = srv.call_tool(
        "estimate_principal_ideal",
        {
            "instance": "biasse_song_cubic_q_cbrt7_nonprincipal",
            "method": "biasse_song_s_unit_pip",
        },
    )
    assert est_pip_bs["diagnostics"]["estimated_is_principal"] is False
    assert est_pip_bs["diagnostics"]["estimated_class_group_order"] == 3

    bench_pip = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "principal_ideal", "instance": "pip_d13_principal_gen"},
    )
    assert len(bench_pip["points"]) >= 4

    card_pip = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "principal_ideal", "instance": "pip_d17_dyadic_principal"},
    )
    assert "<svg" in card_pip["svg"]

    # 23. Unit Group MCP tools: analyze, QIR compile, Cirq dyadic, EHKS biquadratic, Pareto benchmark & SVG card
    ana_ug = srv.call_tool("analyze_unit_group", {"instance": "biquadratic_q_sqrt2_sqrt3"})
    assert ana_ug["unit_rank"] == 3 and ana_ug["kuroda_regulator_formula_verified"] is True

    comp_ug = srv.call_tool(
        "compile_unit_group_subroutine",
        {
            "instance": "unit_q_sqrt17_dyadic",
            "method": "compiled_dyadic_unit_lattice_circuit",
            "export_format": "qir",
        },
    )
    assert comp_ug["export_format"] == "qir" and "__quantum__qis__" in comp_ug["qasm"]

    est_ug_cirq = srv.call_tool(
        "estimate_unit_group",
        {
            "instance": "unit_q_sqrt17_dyadic",
            "method": "compiled_dyadic_unit_lattice_circuit",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_ug_cirq["executed_language"] == "cirq"
    assert est_ug_cirq["diagnostics"]["estimated_rounded_regulator"] == 2

    est_ug_tors = srv.call_tool(
        "estimate_unit_group",
        {
            "instance": "torsion_eisenstein_q_zeta3",
            "method": "torsion_roots_of_unity_qpe",
        },
    )
    assert est_ug_tors["diagnostics"]["estimated_torsion_order"] == 6

    bench_ug = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "unit_group", "instance": "unit_q_sqrt13_maximal_order"},
    )
    assert len(bench_ug["points"]) >= 4

    card_ug = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "unit_group", "instance": "unit_q_sqrt17_dyadic"},
    )
    assert "<svg" in card_ug["svg"]

    # 24. Class Group MCP tools: analyze, compile, estimate, Pareto benchmark & SVG card
    ana_cg = srv.call_tool("analyze_class_group", {"instance": "iq_disc_neg255_z2xz6"})
    assert ana_cg["exact_invariants"]["class_number"] == 12
    assert ana_cg["exact_invariants"]["invariant_factors"] == [2, 6]

    comp_cg = srv.call_tool(
        "compile_class_group_subroutine",
        {
            "instance": "iq_disc_neg39_h4_cyclic",
            "method": "compiled_dyadic_class_group_circuit",
            "export_format": "openqasm2",
        },
    )
    assert comp_cg["export_format"] == "openqasm2" and "OPENQASM 2.0" in comp_cg["qasm"]

    est_cg_cirq = srv.call_tool(
        "estimate_class_group",
        {
            "instance": "iq_disc_neg39_h4_cyclic",
            "method": "compiled_dyadic_class_group_circuit",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_cg_cirq["executed_language"] == "cirq"
    assert est_cg_cirq["diagnostics"]["class_number"] == 4

    bench_cg = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "class_group", "instance": "iq_disc_neg23_h3"},
    )
    assert len(bench_cg["points"]) >= 4

    card_cg = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "class_group", "instance": "iq_disc_neg39_h4_cyclic"},
    )
    assert "<svg" in card_cg["svg"]

    # 25. Gauss Sums MCP tools: analyze, compile, estimate, Pareto benchmark & SVG card
    ana_gs = srv.call_tool("analyze_gauss_sums", {"instance": "tal_factorial_p13_d3"})
    assert ana_gs["exact_invariants"]["tal_modular_factorial"]["reconstructed_factorial_mod_p"] == 6

    comp_gs = srv.call_tool(
        "compile_gauss_sums_subroutine",
        {
            "instance": "gf8_extension_septic",
            "method": "compiled_dyadic_gauss_circuit",
            "export_format": "openqasm2",
        },
    )
    assert comp_gs["export_format"] == "openqasm2" and "OPENQASM 2.0" in comp_gs["qasm"]

    est_gs_cirq = srv.call_tool(
        "estimate_gauss_sums",
        {
            "instance": "gf8_extension_septic",
            "method": "compiled_dyadic_gauss_circuit",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_gs_cirq["executed_language"] == "cirq"
    assert est_gs_cirq["diagnostics"]["cardinality"] == 8

    bench_gs = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "gauss_sums", "instance": "f5_quartic_primitive"},
    )
    assert len(bench_gs["points"]) >= 4

    card_gs = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "gauss_sums", "instance": "gf8_extension_septic"},
    )
    assert "<svg" in card_gs["svg"]

    # 26. Structured Lattices MCP tools: analyze, QIR/QASM compile, Cirq execution, Pareto benchmark & SVG card
    ana_sl = srv.call_tool("analyze_structured_lattices", {"instance": "cyc_m8_short_generator"})
    assert ana_sl["exact_invariants"]["hidden_generator_recovered"] is True

    comp_sl = srv.call_tool(
        "compile_structured_lattices_subroutine",
        {
            "instance": "cyc_m12_composite_conductor_svp",
            "method": "compiled_dyadic_log_unit_circuit",
            "export_format": "qir",
        },
    )
    assert comp_sl["export_format"] == "qir" and "__quantum__qis__" in comp_sl["qasm"]

    est_sl_cirq = srv.call_tool(
        "estimate_structured_lattices",
        {
            "instance": "cyc_m8_short_generator",
            "method": "compiled_dyadic_log_unit_circuit",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_sl_cirq["executed_language"] == "cirq"
    assert est_sl_cirq["diagnostics"]["hidden_generator_recovered"] is True

    bench_sl = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "structured_lattices", "instance": "cyc_m8_short_generator"},
    )
    assert len(bench_sl["points"]) >= 4

    card_sl = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "structured_lattices", "instance": "cyc_m12_composite_conductor_svp"},
    )
    assert "<svg" in card_sl["svg"]

    # 27. Linear Systems MCP tools: analyze, QIR compile, Cirq execution, Moore-Penrose, Pareto benchmark & SVG card
    ana_ls = srv.call_tool("analyze_linear_systems", {"instance": "clader_ill_conditioned_spai_4"})
    assert ana_ls["spai_condition_reduction_verified"] is True
    assert ana_ls["moore_penrose_axioms_verified"] is True

    comp_ls = srv.call_tool(
        "compile_linear_systems_subroutine",
        {
            "instance": "hhl_dyadic_spd_4",
            "method": "semiclassical_spectral_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_ls["export_format"] == "qir" and "__quantum__qis__" in comp_ls["qasm"]

    est_ls_cirq = srv.call_tool(
        "estimate_linear_systems",
        {
            "instance": "walsh_z2_hypercube_8",
            "problem_type": "bilinear_overlap",
            "method": "semiclassical_spectral_interferometer",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_ls_cirq["executed_language"] == "cirq"
    assert np.isclose(
        est_ls_cirq["diagnostics"]["estimated_bilinear_overlap_real"],
        est_ls_cirq["diagnostics"]["exact_bilinear_overlap_real"],
        atol=1e-10,
    )

    est_ls_mp = srv.call_tool(
        "estimate_linear_systems",
        {
            "instance": "overdetermined_least_squares_4x2",
            "method": "qsvt_moore_penrose_pseudoinverse",
        },
    )
    assert np.isclose(est_ls_mp["fidelity_vs_exact"], 1.0, atol=1e-6)

    bench_ls = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "linear_systems", "instance": "hhl_dyadic_spd_4"},
    )
    assert len(bench_ls["points"]) >= 5

    card_ls = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "linear_systems", "instance": "hhl_dyadic_spd_4"},
    )
    assert "<svg" in card_ls["svg"]

    # 28. Solving Linear Differential Equations MCP tools: analyze, QIR compile, Cirq execution, Babbush oscillators, Pareto benchmark & SVG card
    ana_ode = srv.call_tool("analyze_linear_differential_equations", {"instance": "inhomogeneous_damped_spiral_4"})
    assert ana_ode["duhamel_variation_of_constants_verified"] is True
    assert ana_ode["liouville_jacobi_wronskian_verified"] is True

    comp_ode = srv.call_tool(
        "compile_linear_differential_equations_subroutine",
        {
            "instance": "inhomogeneous_damped_spiral_4",
            "method": "semiclassical_ode_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_ode["export_format"] == "qir" and "__quantum__qis__" in comp_ode["qasm"]

    est_ode_cirq = srv.call_tool(
        "estimate_linear_differential_equations",
        {
            "instance": "inhomogeneous_damped_spiral_4",
            "problem_type": "solution_bilinear_overlap",
            "method": "semiclassical_ode_interferometer",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_ode_cirq["executed_language"] == "cirq"
    assert np.isclose(
        est_ode_cirq["diagnostics"]["estimated_bilinear_overlap_real"],
        est_ode_cirq["diagnostics"]["exact_bilinear_overlap_real"],
        atol=1e-10,
    )

    est_ode_osc = srv.call_tool(
        "estimate_linear_differential_equations",
        {
            "instance": "babbush_expander_oscillators_4",
            "method": "babbush_coupled_oscillators",
        },
    )
    assert np.isclose(est_ode_osc["fidelity_vs_exact"], 1.0, atol=1e-9)

    bench_ode = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "linear_differential_equations", "instance": "inhomogeneous_damped_spiral_4"},
    )
    assert len(bench_ode["points"]) >= 5

    card_ode = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "linear_differential_equations", "instance": "babbush_expander_oscillators_4"},
    )
    assert "<svg" in card_ode["svg"]

    # 29. Solving Nonlinear Differential Equations MCP tools: analyze, QIR compile, Cirq execution, Vlasov plasma, Pareto benchmark & SVG card
    ana_nl = srv.call_tool("analyze_nonlinear_differential_equations", {"instance": "carleman_dissipative_quadratic_2"})
    assert ana_nl["carleman_leibniz_verified"] is True
    assert ana_nl["krovi_log_norm_identity_verified"] is True

    comp_nl = srv.call_tool(
        "compile_nonlinear_differential_equations_subroutine",
        {
            "instance": "carleman_dissipative_quadratic_2",
            "method": "semiclassical_nonlinear_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_nl["export_format"] == "qir" and "__quantum__qis__" in comp_nl["qasm"]

    est_nl_cirq = srv.call_tool(
        "estimate_nonlinear_differential_equations",
        {
            "instance": "carleman_dissipative_quadratic_2",
            "problem_type": "solution_bilinear_overlap",
            "method": "semiclassical_nonlinear_interferometer",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_nl_cirq["executed_language"] == "cirq"
    assert np.isclose(
        est_nl_cirq["diagnostics"]["estimated_bilinear_overlap_real"],
        est_nl_cirq["diagnostics"]["exact_bilinear_overlap_real"],
        atol=1e-10,
    )

    est_nl_vl = srv.call_tool(
        "estimate_nonlinear_differential_equations",
        {
            "instance": "vlasov_landau_hermite_4",
            "method": "engel_vlasov_hermite_hamiltonian",
        },
    )
    assert np.isclose(est_nl_vl["fidelity_vs_exact"], 1.0, atol=1e-9)

    bench_nl = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "nonlinear_differential_equations", "instance": "carleman_dissipative_quadratic_2"},
    )
    assert len(bench_nl["points"]) >= 5

    card_nl = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "nonlinear_differential_equations", "instance": "vlasov_landau_hermite_4"},
    )
    assert "<svg" in card_nl["svg"]

    # 30. Estimating Determinants and Other Spectral Sums MCP tools: analyze, QIR compile, Cirq execution, Kirchhoff trees, Pareto benchmark & SVG card
    ana_ss = srv.call_tool("analyze_spectral_sums", {"instance": "luongo_shao_tridiagonal_spd_4"})
    assert ana_ss["hadamard_inequality_verified"] is True
    assert ana_ss["jacobi_formula_verified"] is True

    comp_ss = srv.call_tool(
        "compile_spectral_sums_subroutine",
        {
            "instance": "glm_dyadic_spd_4",
            "method": "semiclassical_spectral_sum_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_ss["export_format"] == "qir" and "__quantum__qis__" in comp_ss["qasm"]

    est_ss_cirq = srv.call_tool(
        "estimate_spectral_sums",
        {
            "instance": "glm_dyadic_spd_4",
            "problem_type": "log_determinant",
            "method": "semiclassical_spectral_sum_interferometer",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_ss_cirq["executed_language"] == "cirq"
    assert np.isclose(
        est_ss_cirq["diagnostics"]["estimated_log_determinant"],
        math.log(3.0 / 32.0),
        atol=1e-10,
    )

    est_ss_trees = srv.call_tool(
        "estimate_spectral_sums",
        {
            "instance": "kirchhoff_cube_q3_spanning_trees_8",
            "method": "kirchhoff_laplacian_minor_logdet",
        },
    )
    assert np.isclose(est_ss_trees["diagnostics"]["estimated_spanning_tree_count"], 384.0, atol=1e-6)

    bench_ss = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "spectral_sums", "instance": "glm_dyadic_spd_4"},
    )
    assert len(bench_ss["points"]) >= 5

    card_ss = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "spectral_sums", "instance": "glm_dyadic_spd_4"},
    )
    assert "<svg" in card_ss["svg"]

    # 31. Optimization by Decoded Quantum Interferometry MCP tools: analyze, QIR compile, Cirq execution, OPI, Pareto benchmark & SVG card
    ana_dqi = srv.call_tool("analyze_decoded_quantum_interferometry", {"instance": "max_xorsat_parity_6x5"})
    assert ana_dqi["jacobi_theorem_verified"] is True
    assert np.isclose(ana_dqi["optimal_solution_probability"], 1.0, atol=1e-10)

    comp_dqi = srv.call_tool(
        "compile_decoded_quantum_interferometry_subroutine",
        {
            "instance": "max_xorsat_parity_4x3",
            "method": "semiclassical_dqi_jacobi_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_dqi["export_format"] == "qir" and "__quantum__qis__" in comp_dqi["qasm"]

    est_dqi_cirq = srv.call_tool(
        "estimate_decoded_quantum_interferometry",
        {
            "instance": "max_xorsat_parity_4x3",
            "method": "dqi_max_xorsat_qft",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_dqi_cirq["executed_language"] == "cirq"
    assert np.isclose(est_dqi_cirq["diagnostics"]["estimated_satisfied_fraction"], 0.75, atol=1e-10)

    est_dqi_opi = srv.call_tool(
        "estimate_decoded_quantum_interferometry",
        {
            "instance": "reed_solomon_opi_f5_4x3",
            "method": "dqi_reed_solomon_opi",
        },
    )
    assert est_dqi_opi["diagnostics"]["estimated_satisfied_fraction"] > 0.65

    bench_dqi = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "decoded_quantum_interferometry", "instance": "max_xorsat_parity_4x3"},
    )
    assert len(bench_dqi["points"]) >= 4

    card_dqi = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "decoded_quantum_interferometry", "instance": "max_xorsat_parity_4x3"},
    )
    assert "<svg" in card_dqi["svg"]

    ana_qaoa = srv.call_tool("analyze_quantum_approximate_optimization", {"instance": "triangle_free_3regular_k33", "depth_p": 1})
    assert ana_qaoa["p1_closed_form_theorem_verified"] is True

    comp_qaoa = srv.call_tool(
        "compile_quantum_approximate_optimization_subroutine",
        {
            "instance": "ring_of_disagreements_c4",
            "method": "semiclassical_qaoa_expectation_interferometer",
            "export_format": "qir",
        },
    )
    assert comp_qaoa["export_format"] == "qir" and "__quantum__qis__" in comp_qaoa["qasm"]

    est_qaoa_cirq = srv.call_tool(
        "estimate_quantum_approximate_optimization",
        {
            "instance": "ring_of_disagreements_c4",
            "depth_p": 1,
            "method": "farhi_standard_qaoa",
            "source_language": "cirq",
            "target_language": "cirq",
        },
    )
    assert est_qaoa_cirq["executed_language"] == "cirq"
    assert np.isclose(est_qaoa_cirq["diagnostics"]["estimated_objective_value"], 3.0, atol=1e-10)

    est_qaoa_labs = srv.call_tool(
        "estimate_quantum_approximate_optimization",
        {
            "instance": "labs_barker_n5",
            "depth_p": 2,
            "method": "labs_quartic_sidelobe_qaoa",
        },
    )
    assert est_qaoa_labs["diagnostics"]["estimated_sidelobe_energy"] < 5.0

    bench_qaoa = srv.call_tool(
        "run_pareto_benchmark",
        {"algorithm": "quantum_approximate_optimization", "instance": "ring_of_disagreements_c4"},
    )
    assert len(bench_qaoa["points"]) >= 4

    card_qaoa = srv.call_tool(
        "render_subroutine_card",
        {"algorithm": "quantum_approximate_optimization", "instance": "ring_of_disagreements_c4"},
    )
    assert "<svg" in card_qaoa["svg"]


def test_http_mcp_batch_cors_and_cli_entrypoint() -> None:
    httpd = create_http_server(host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        # CORS OPTIONS preflight
        opt_req = urllib.request.Request(f"http://127.0.0.1:{port}/mcp", method="OPTIONS")
        with urllib.request.urlopen(opt_req, timeout=5) as oresp:
            assert oresp.status == 204
            assert oresp.headers.get("Access-Control-Allow-Origin") == "*"

        # JSON-RPC 2.0 Batch request rendering SVG card for Knot Invariants + ping
        batch_payload = json.dumps(
            [
                {"jsonrpc": "2.0", "id": 10, "method": "ping"},
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "render_subroutine_card",
                        "arguments": {
                            "algorithm": "knot_invariants",
                            "knot": "figure_eight",
                            "closure": "plat",
                            "root_of_unity_k": 5,
                        },
                    },
                },
            ]
        ).encode("utf-8")
        post_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=batch_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(post_req, timeout=10) as presp:
            batch_out = json.loads(presp.read().decode("utf-8"))
            assert isinstance(batch_out, list) and len(batch_out) == 2
            svg = batch_out[1]["result"]["structuredContent"]["svg"]
            assert "<svg" in svg and "bath:" in svg
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Verify CLI `tqg-mcp --help` module invocation works cleanly
    proc = subprocess.run(
        [sys.executable, "-m", "tqg.mcp_server", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "--transport" in proc.stdout
