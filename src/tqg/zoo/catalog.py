"""Complete Quantum Algorithm Zoo catalog and subroutine registry for The Quantum Garage.

Mirrors all 85 algorithms across the four canonical categories of Stephen Jordan's
Quantum Algorithm Zoo (https://quantumalgorithmzoo.org), enabling TQG to act as a
unified discovery, configuration, and execution operating system for all quantum algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING, Any

from tqg.config import TQGConfig

if TYPE_CHECKING:
    from tqg.core.subroutine import QuantumSubroutine


def slugify_algorithm(title: str) -> str:
    s = title.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


@dataclass(frozen=True)
class ZooAlgorithmEntry:
    """Descriptor for a Quantum Algorithm Zoo algorithm."""

    slug: str
    title: str
    category: str
    speedup: str
    module_namespace: str
    implemented_languages: tuple[str, ...] = ()
    summary: str = ""
    key_references: tuple[str, ...] = ()


# Complete 85-algorithm Quantum Algorithm Zoo catalog
_RAW_ZOO_ENTRIES: list[tuple[str, str, str]] = [
    # 1. Algebraic and Number Theoretic Algorithms (15)
    ("Factoring", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Discrete-log", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Pell's Equation", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Principal Ideal", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Unit Group", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Class Group", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Algebraically Structured Lattice Problems", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Gauss Sums", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Primality Proving", "Algebraic and Number Theoretic Algorithms", "Polynomial"),
    ("Solving Exponential Congruences", "Algebraic and Number Theoretic Algorithms", "Polynomial"),
    ("Matrix Elements and Multiplicity Coefficients of Group Representations", "Algebraic and Number Theoretic Algorithms", "Superpolynomial"),
    ("Verifying Matrix Products", "Algebraic and Number Theoretic Algorithms", "Polynomial"),
    ("Subset-sum", "Algebraic and Number Theoretic Algorithms", "Polynomial"),
    ("Decoding", "Algebraic and Number Theoretic Algorithms", "Polynomial"),
    ("Quantum Cryptanalysis", "Algebraic and Number Theoretic Algorithms", "Various"),
    # 2. Oracular Algorithms (40)
    ("Searching", "Oracular Algorithms", "Polynomial"),
    ("Spatial Search and Quantum Walks", "Oracular Algorithms", "Polynomial"),
    ("Abelian Hidden Subgroup", "Oracular Algorithms", "Superpolynomial"),
    ("Non-Abelian Hidden Subgroup", "Oracular Algorithms", "Various"),
    ("Bernstein-Vazirani", "Oracular Algorithms", "Polynomial"),
    ("Total Functions", "Oracular Algorithms", "Polynomial"),
    ("Deutsch-Jozsa", "Oracular Algorithms", "Exponential (promise)"),
    ("Formula Evaluation", "Oracular Algorithms", "Polynomial"),
    ("Divide-and-Conquer Algorithms", "Oracular Algorithms", "Polynomial"),
    ("Hidden Shift", "Oracular Algorithms", "Superpolynomial"),
    ("Polynomial interpolation", "Oracular Algorithms", "Polynomial"),
    ("Pattern matching", "Oracular Algorithms", "Polynomial"),
    ("Substring and String Rotation Problems", "Oracular Algorithms", "Polynomial"),
    ("String Compression and Edit Distance", "Oracular Algorithms", "Polynomial"),
    ("Star-Free Language Recognition", "Oracular Algorithms", "Polynomial"),
    ("Ordered Search", "Oracular Algorithms", "Constant factor"),
    ("Graph Properties in the Adjacency Matrix Model", "Oracular Algorithms", "Polynomial"),
    ("Graph Properties in the Adjacency List Model", "Oracular Algorithms", "Polynomial"),
    ("Graph Sparsification", "Oracular Algorithms", "Polynomial"),
    ("Graph Properties in the Cut-Query Model", "Oracular Algorithms", "Superpolynomial"),
    ("Graph Reconstruction with OR and Parity Queries", "Oracular Algorithms", "Polynomial"),
    ("Welded Tree", "Oracular Algorithms", "Superpolynomial"),
    ("Collision Finding and Element Distinctness", "Oracular Algorithms", "Polynomial"),
    ("Graph Collision", "Oracular Algorithms", "Polynomial"),
    ("Matrix Commutativity", "Oracular Algorithms", "Polynomial"),
    ("Group Commutativity", "Oracular Algorithms", "Polynomial"),
    ("Hidden Nonlinear Structures", "Oracular Algorithms", "Superpolynomial"),
    ("Center of Radial Function", "Oracular Algorithms", "Superpolynomial"),
    ("Group Order and Membership", "Oracular Algorithms", "Superpolynomial"),
    ("Group Isomorphism", "Oracular Algorithms", "Various"),
    ("Properties of Probability Distributions", "Oracular Algorithms", "Polynomial"),
    ("Finite Rings and Ideals", "Oracular Algorithms", "Superpolynomial"),
    ("Counterfeit Coins", "Oracular Algorithms", "Polynomial"),
    ("Matrix Rank", "Oracular Algorithms", "Polynomial"),
    ("Matrix Multiplication over Semirings", "Oracular Algorithms", "Polynomial"),
    ("Subset finding", "Oracular Algorithms", "Polynomial"),
    ("Search with Wildcards", "Oracular Algorithms", "Polynomial"),
    ("Network flows", "Oracular Algorithms", "Polynomial"),
    ("Electrical Resistance", "Oracular Algorithms", "Exponential"),
    ("Junta Testing and Group Testing", "Oracular Algorithms", "Polynomial"),
    # 3. Approximation and Simulation Algorithms (12)
    ("Simulating Quantum Hamiltonian Dynamics", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Quantum Chaos and Dynamical Correlations", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Preparing Eigenstates and Thermal States", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Knot Invariants", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Three-manifold Invariants", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Partition Functions", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Zeta Functions", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Weight Enumerators", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Simulated Annealing", "Approximation and Simulation Algorithms", "Polynomial"),
    ("String Rewriting", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Matrix Powers", "Approximation and Simulation Algorithms", "Superpolynomial"),
    ("Probabilistic Sampling", "Approximation and Simulation Algorithms", "Superpolynomial"),
    # 4. Optimization, Numerics, and Machine Learning (18)
    ("Polynomial Quantum Speedups for Constraint Satisfaction Problems", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Adiabatic Algorithms", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Quantum Approximate Optimization", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Gradient Estimation and Learning Polynomials", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Semidefinite Programming", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Convex Optimization", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Optimization by Decoded Quantum Interferometry", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Linear Systems", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Estimating Determinants and Other Spectral Sums", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Machine Learning", "Optimization, Numerics, and Machine Learning", "Various"),
    ("Tensor Principal Component Analysis and Planted Inference", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Solving Linear Differential Equations", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Solving Nonlinear Differential Equations", "Optimization, Numerics, and Machine Learning", "Superpolynomial"),
    ("Quantum Dynamic Programming for path-in-the-hypercube", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Computing the Principal Eigenvector", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Approximating Nash Equilibria", "Optimization, Numerics, and Machine Learning", "Polynomial"),
    ("Lattice Problems by Filtering", "Optimization, Numerics, and Machine Learning", "Exponential"),
    ("Double-bracket quantum algorithms", "Optimization, Numerics, and Machine Learning", "Various"),
]

_CATEGORY_TO_NAMESPACE = {
    "Algebraic and Number Theoretic Algorithms": "tqg.algorithms.algebraic_number_theoretic",
    "Oracular Algorithms": "tqg.algorithms.oracular",
    "Approximation and Simulation Algorithms": "tqg.algorithms.approximation_simulation",
    "Optimization, Numerics, and Machine Learning": "tqg.algorithms.optimization_numerics_ml",
}


class ZooRegistry:
    """Central registry of all 85 Quantum Algorithm Zoo entries and active subroutine classes."""

    _entries: dict[str, ZooAlgorithmEntry] = {}
    _subroutine_classes: dict[str, type[QuantumSubroutine]] = {}
    _aliases: dict[str, str] = {
        "hamiltonian_simulation": "simulating_quantum_hamiltonian_dynamics",
        "ham_sim": "simulating_quantum_hamiltonian_dynamics",
        "quantum_simulation": "simulating_quantum_hamiltonian_dynamics",
        "eigenstate_preparation": "preparing_eigenstates_and_thermal_states",
        "ground_state_preparation": "preparing_eigenstates_and_thermal_states",
        "thermal_state_preparation": "preparing_eigenstates_and_thermal_states",
        "gibbs_state_preparation": "preparing_eigenstates_and_thermal_states",
        "eigenstates_and_thermal_states": "preparing_eigenstates_and_thermal_states",
        "quantum_chaos": "quantum_chaos_and_dynamical_correlations",
        "otoc": "quantum_chaos_and_dynamical_correlations",
        "otocs": "quantum_chaos_and_dynamical_correlations",
        "loschmidt_echo": "quantum_chaos_and_dynamical_correlations",
        "dynamical_correlations": "quantum_chaos_and_dynamical_correlations",
        "scrambling": "quantum_chaos_and_dynamical_correlations",
        "local_density_of_states": "quantum_chaos_and_dynamical_correlations",
        "jones_polynomial": "knot_invariants",
        "kauffman_bracket": "knot_invariants",
        "aharonov_jones_landau": "knot_invariants",
        "ajl": "knot_invariants",
        "homfly_pt": "knot_invariants",
        "homfly": "knot_invariants",
        "tutte_polynomial": "knot_invariants",
        "khovanov_homology": "knot_invariants",
        "anyonic_braiding": "knot_invariants",
        "turaev_viro": "three_manifold_invariants",
        "turaev_viro_invariant": "three_manifold_invariants",
        "wrt": "three_manifold_invariants",
        "wrt_invariant": "three_manifold_invariants",
        "witten_reshetikhin_turaev": "three_manifold_invariants",
        "reshetikhin_turaev": "three_manifold_invariants",
        "heegaard_splitting": "three_manifold_invariants",
        "dehn_surgery": "three_manifold_invariants",
        "mapping_torus": "three_manifold_invariants",
        "dijkgraaf_witten": "three_manifold_invariants",
        "3_manifold_invariants": "three_manifold_invariants",
        "partition_function": "partition_functions",
        "ising_partition_function": "partition_functions",
        "potts_partition_function": "partition_functions",
        "gibbs_partition_function": "partition_functions",
        "quantum_partition_function": "partition_functions",
        "free_energy": "partition_functions",
        "qwgt_partition_function": "partition_functions",
        "gauss_sum_potts": "partition_functions",
        "weight_enumerator": "weight_enumerators",
        "qwgt": "weight_enumerators",
        "quadratically_signed_weight_enumerator": "weight_enumerators",
        "quadratically_signed_weight_enumerators": "weight_enumerators",
        "macwilliams_duality": "weight_enumerators",
        "macwilliams_enumerator": "weight_enumerators",
        "shor_laflamme_enumerator": "weight_enumerators",
        "shadow_enumerator": "weight_enumerators",
        "rains_shadow_enumerator": "weight_enumerators",
        "quantum_weight_enumerator": "weight_enumerators",
        "cyclic_weight_enumerator": "weight_enumerators",
        "cyclic_code_weight_enumerator": "weight_enumerators",
        "matrix_power": "matrix_powers",
        "janzing_wocjan": "matrix_powers",
        "janzing_wocjan_matrix_powers": "matrix_powers",
        "sparse_matrix_powers": "matrix_powers",
        "matrix_power_element": "matrix_powers",
        "matrix_power_trace": "matrix_powers",
        "schatten_moment": "matrix_powers",
        "chebyshev_matrix_power": "matrix_powers",
        "random_walk_mixing": "matrix_powers",
        "string_rewriting_system": "string_rewriting",
        "thue_system": "string_rewriting",
        "semi_thue": "string_rewriting",
        "janzing_wocjan_string_rewriting": "string_rewriting",
        "rewriting_path_difference": "string_rewriting",
        "grammar_derivation": "string_rewriting",
        "context_free_grammar": "string_rewriting",
        "word_problem": "string_rewriting",
        "iqp_sampling": "probabilistic_sampling",
        "iqp_x_program": "probabilistic_sampling",
        "x_program_sampling": "probabilistic_sampling",
        "boson_sampling": "probabilistic_sampling",
        "random_circuit_sampling": "probabilistic_sampling",
        "quantum_supremacy_sampling": "probabilistic_sampling",
        "forrelation": "probabilistic_sampling",
        "log_concave_sampling": "probabilistic_sampling",
        "zeta_function": "zeta_functions",
        "hasse_weil_zeta": "zeta_functions",
        "curve_zeta_function": "zeta_functions",
        "kedlaya_zeta": "zeta_functions",
        "kedlaya_curve_zeta": "zeta_functions",
        "weil_polynomial": "zeta_functions",
        "fermat_zeta": "zeta_functions",
        "van_dam_zeta": "zeta_functions",
        "riemann_zeta": "zeta_functions",
        "ihara_zeta": "zeta_functions",
        "group_representations": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "group_representation": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "irreducible_representations": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "irrep_matrix_elements": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "kronecker_coefficients": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "kronecker_coefficient": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "multiplicity_coefficients": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "schur_transform": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "symmetric_group_qft": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "young_yamanouchi": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "gelfand_tsetlin": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "littlewood_richardson": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "plethysm_coefficients": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "kostka_numbers": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "alternating_group_irrep": "matrix_elements_and_multiplicity_coefficients_of_group_representations",
        "lattice_filtering": "lattice_problems_by_filtering",
        "sis_infty_filtering": "lattice_problems_by_filtering",
        "sis_filtering": "lattice_problems_by_filtering",
        "slwe_filtering": "lattice_problems_by_filtering",
        "clwe_filtering": "lattice_problems_by_filtering",
        "quantum_lwe_filtering": "lattice_problems_by_filtering",
        "edcp_filtering": "lattice_problems_by_filtering",
        "extrapolated_dihedral_coset": "lattice_problems_by_filtering",
        "regev_lattice_duality": "lattice_problems_by_filtering",
        "aharonov_tashma_lattice": "lattice_problems_by_filtering",
        "effective_resistance": "electrical_resistance",
        "electrical_network": "electrical_resistance",
        "electrical_networks": "electrical_resistance",
        "resistive_network": "electrical_resistance",
        "wang_electrical_resistance": "electrical_resistance",
        "span_program_resistance": "electrical_resistance",
        "kirchhoff_effective_resistance": "electrical_resistance",
        "laplacian_effective_resistance": "electrical_resistance",
        "electrical_flow": "electrical_resistance",
        "discrete_logarithm": "discrete_log",
        "discrete_logarithms": "discrete_log",
        "shor_discrete_log": "discrete_log",
        "elliptic_curve_dlp": "discrete_log",
        "ecdlp": "discrete_log",
        "short_discrete_log": "discrete_log",
        "ekera_short_dlp": "discrete_log",
        "semigroup_dlp": "discrete_log",
        "semigroup_discrete_log": "discrete_log",
        "boneh_lipton": "discrete_log",
        "integer_factorization": "factoring",
        "prime_factorization": "factoring",
        "shor_factoring": "factoring",
        "order_finding": "factoring",
        "ekera_hastad_factoring": "factoring",
        "gidney_ekera_factoring": "factoring",
        "safe_semiprime_factoring": "factoring",
        "grover_ecm_factoring": "factoring",
        "regev_factoring": "factoring",
        "pells_equation": "pell_s_equation",
        "pell_equation": "pell_s_equation",
        "hallgren_pell": "pell_s_equation",
        "pell_regulator": "pell_s_equation",
        "quadratic_regulator": "pell_s_equation",
        "negative_pell": "pell_s_equation",
        "principal_ideal_pell": "pell_s_equation",
        "buchmann_williams": "pell_s_equation",
        "pell_factoring": "pell_s_equation",
        "pip": "principal_ideal",
        "principal_ideal_problem": "principal_ideal",
        "hallgren_principal_ideal": "principal_ideal",
        "schmidt_principal_ideal": "principal_ideal",
        "biasse_song_pip": "principal_ideal",
        "s_unit_principal_ideal": "principal_ideal",
        "short_principal_ideal": "principal_ideal",
        "cyclotomic_pip": "principal_ideal",
        "unit_group_of_a_number_field": "unit_group",
        "number_field_unit_group": "unit_group",
        "fundamental_units": "unit_group",
        "dirichlet_unit_group": "unit_group",
        "hallgren_unit_group": "unit_group",
        "schmidt_vollmer_unit_group": "unit_group",
        "ehks_unit_group": "unit_group",
        "arbitrary_degree_unit_group": "unit_group",
        "cyclotomic_unit_group": "unit_group",
        "ideal_class_group": "class_group",
        "class_group_of_a_number_field": "class_group",
        "number_field_class_group": "class_group",
        "hallgren_class_group": "class_group",
        "biasse_song_class_group": "class_group",
        "schmidt_vollmer_class_group": "class_group",
        "imaginary_quadratic_class_group": "class_group",
        "real_quadratic_class_group": "class_group",
        "noncyclic_class_group": "class_group",
        "cyclotomic_class_group": "class_group",
        "arbitrary_degree_class_group": "class_group",
        "gauss_sum": "gauss_sums",
        "finite_field_gauss_sum": "gauss_sums",
        "finite_field_gauss_sums": "gauss_sums",
        "finite_ring_gauss_sum": "gauss_sums",
        "finite_ring_gauss_sums": "gauss_sums",
        "vandam_seroussi_gauss_sum": "gauss_sums",
        "dirichlet_gauss_sum": "gauss_sums",
        "jacobi_sum": "gauss_sums",
        "modular_factorial_gauss_sum": "gauss_sums",
        "structured_lattices": "algebraically_structured_lattice_problems",
        "structured_lattice": "algebraically_structured_lattice_problems",
        "algebraically_structured_lattices": "algebraically_structured_lattice_problems",
        "ideal_lattices": "algebraically_structured_lattice_problems",
        "ideal_lattice": "algebraically_structured_lattice_problems",
        "ideal_svp": "algebraically_structured_lattice_problems",
        "ideal_lattice_svp": "algebraically_structured_lattice_problems",
        "module_lattices": "algebraically_structured_lattice_problems",
        "module_svp": "algebraically_structured_lattice_problems",
        "module_lattice_svp": "algebraically_structured_lattice_problems",
        "cyclotomic_ideal_svp": "algebraically_structured_lattice_problems",
        "cyclotomic_short_generator": "algebraically_structured_lattice_problems",
        "stickelberger_ideal_svp": "algebraically_structured_lattice_problems",
        "twisted_phs": "algebraically_structured_lattice_problems",
        "linear_system": "linear_systems",
        "hhl": "linear_systems",
        "qlsa": "linear_systems",
        "quantum_linear_systems": "linear_systems",
        "matrix_inversion": "linear_systems",
        "moore_penrose_pseudoinverse": "linear_systems",
        "vtaa_linear_systems": "linear_systems",
        "cks_linear_systems": "linear_systems",
        "adiabatic_linear_systems": "linear_systems",
        "preconditioned_linear_systems": "linear_systems",
        "linear_differential_equations": "solving_linear_differential_equations",
        "linear_differential_equation": "solving_linear_differential_equations",
        "linear_ode": "solving_linear_differential_equations",
        "linear_odes": "solving_linear_differential_equations",
        "quantum_ode": "solving_linear_differential_equations",
        "quantum_odes": "solving_linear_differential_equations",
        "linear_pde": "solving_linear_differential_equations",
        "berry_ode": "solving_linear_differential_equations",
        "bcow_taylor_ode": "solving_linear_differential_equations",
        "lchs": "solving_linear_differential_equations",
        "coupled_harmonic_oscillators": "solving_linear_differential_equations",
        "time_marching_ode": "solving_linear_differential_equations",
        "nonlinear_differential_equations": "solving_nonlinear_differential_equations",
        "nonlinear_differential_equation": "solving_nonlinear_differential_equations",
        "nonlinear_ode": "solving_nonlinear_differential_equations",
        "nonlinear_odes": "solving_nonlinear_differential_equations",
        "nonlinear_pde": "solving_nonlinear_differential_equations",
        "carleman_linearization": "solving_nonlinear_differential_equations",
        "carleman_ode": "solving_nonlinear_differential_equations",
        "krovi_carleman_ode": "solving_nonlinear_differential_equations",
        "nonlinear_schrodinger_ode": "solving_nonlinear_differential_equations",
        "vlasov_equation": "solving_nonlinear_differential_equations",
        "quantum_sde": "solving_nonlinear_differential_equations",
        "black_scholes_pde": "solving_nonlinear_differential_equations",
        "spectral_sums": "estimating_determinants_and_other_spectral_sums",
        "spectral_sum": "estimating_determinants_and_other_spectral_sums",
        "determinant_estimation": "estimating_determinants_and_other_spectral_sums",
        "estimating_determinants": "estimating_determinants_and_other_spectral_sums",
        "log_determinant": "estimating_determinants_and_other_spectral_sums",
        "logdet": "estimating_determinants_and_other_spectral_sums",
        "luongo_shao_spectral_sums": "estimating_determinants_and_other_spectral_sums",
        "giovannetti_lloyd_maccone_determinant": "estimating_determinants_and_other_spectral_sums",
        "quantum_spectral_sampling": "estimating_determinants_and_other_spectral_sums",
        "von_neumann_entropy": "estimating_determinants_and_other_spectral_sums",
        "schatten_spectral_sum": "estimating_determinants_and_other_spectral_sums",
        "kirchhoff_spanning_trees": "estimating_determinants_and_other_spectral_sums",
        "decoded_quantum_interferometry": "optimization_by_decoded_quantum_interferometry",
        "dqi": "optimization_by_decoded_quantum_interferometry",
        "optimal_polynomial_intersection": "optimization_by_decoded_quantum_interferometry",
        "opi": "optimization_by_decoded_quantum_interferometry",
        "max_linsat": "optimization_by_decoded_quantum_interferometry",
        "max_xorsat": "optimization_by_decoded_quantum_interferometry",
        "chailloux_tillich_soft_dqi": "optimization_by_decoded_quantum_interferometry",
        "hermitian_hopi": "optimization_by_decoded_quantum_interferometry",
        "algebraic_geometry_dqi": "optimization_by_decoded_quantum_interferometry",
        "parekh_maxcut_dqi": "optimization_by_decoded_quantum_interferometry",
        "hamiltonian_dqi": "optimization_by_decoded_quantum_interferometry",
        "hdqi": "optimization_by_decoded_quantum_interferometry",
        "quantum_decoding_problem": "optimization_by_decoded_quantum_interferometry",
        "qaoa": "quantum_approximate_optimization",
        "quantum_approximate_optimization_algorithm": "quantum_approximate_optimization",
        "maxcut_qaoa": "quantum_approximate_optimization",
        "max_e3lin2": "quantum_approximate_optimization",
        "max_e3lin2_qaoa": "quantum_approximate_optimization",
        "labs_qaoa": "quantum_approximate_optimization",
        "labs_merit_factor": "quantum_approximate_optimization",
        "low_autocorrelation_binary_sequences": "quantum_approximate_optimization",
        "ksat_qaoa": "quantum_approximate_optimization",
        "boolean_ksat_qaoa": "quantum_approximate_optimization",
        "sherrington_kirkpatrick_qaoa": "quantum_approximate_optimization",
        "spin_boson_qaoa": "quantum_approximate_optimization",
        "high_girth_maxcut_qaoa": "quantum_approximate_optimization",
        "warm_start_qaoa": "quantum_approximate_optimization",
        "xy_mixer_qaoa": "quantum_approximate_optimization",
        "adiabatic_algorithm": "adiabatic_algorithms",
        "adiabatic_quantum_computation": "adiabatic_algorithms",
        "aqc": "adiabatic_algorithms",
        "quantum_annealing": "adiabatic_algorithms",
        "stoquastic_adiabatic": "adiabatic_algorithms",
        "non_stoquastic_adiabatic": "adiabatic_algorithms",
        "roland_cerf_search": "adiabatic_algorithms",
        "local_adiabatic_search": "adiabatic_algorithms",
        "quantum_hamiltonian_descent": "adiabatic_algorithms",
        "qhd": "adiabatic_algorithms",
        "somma_boixo_gap_amplification": "adiabatic_algorithms",
        "adiabatic_pagerank": "adiabatic_algorithms",
        "adiabatic_linear_solver": "adiabatic_algorithms",
    }

    @classmethod
    def _bootstrap_catalog(cls) -> None:
        if cls._entries:
            return
        for title, cat, speedup in _RAW_ZOO_ENTRIES:
            slug = slugify_algorithm(title)
            if slug == "simulating_quantum_hamiltonian_dynamics":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Approximates the unitary time-evolution operator exp(-i H t) for local, sparse, "
                        "LCU, fermionic, or time-dependent Hamiltonians using product formulas (Lie-Trotter, "
                        "2k-order Suzuki-Trotter, commuting cliques), randomized qDRIFT, LCU/Taylor block "
                        "encodings, Qubitization + Jacobi-Anger QSP/GQSP, interaction picture, or exact synthesis."
                    ),
                    key_references=(
                        "Feynman (1982) [40]",
                        "Lloyd (1996)",
                        "Berry, Ahokas, Cleve & Sanders (2007) [12]",
                        "Childs & Wiebe (2012) [170]",
                        "Berry, Childs, Cleve, Kothari & Somma (2015) [244]",
                        "Low & Chuang (2017, 2019) [294, 382]",
                        "Haah, Hastings, Kothari & Low (2018) [478]",
                        "Campbell (2019) qDRIFT",
                        "Childs & Su (2019) [479]",
                        "Motlagh & Wiebe (2024) GQSP",
                    ),
                )
            elif slug == "quantum_chaos_and_dynamical_correlations":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Estimates average fidelity decay (Loschmidt echoes), DQC1-complete infinite-temperature "
                        "and thermally regulated out-of-time-order correlators (OTOCs) probing operator spreading "
                        "and information scrambling, ancilla-assisted multi-time dynamical correlation functions, "
                        "QPE spectral-window overlaps for Local Density of States (LDOS), and 1D Haar-random "
                        "brickwork OTOCs with polynomial-time classical window propagation."
                    ),
                    key_references=(
                        "Knill & Laflamme (1998) DQC1",
                        "Somma, Ortiz, Gubernatis, Knill & Laflamme (2002)",
                        "Poulin, Blume-Kohout, Laflamme & Ollivier (2004) [606]",
                        "Emerson, Lloyd, Poulin & Cory (2004) LDOS [610]",
                        "Pedernales, Di Candia, Egusquiza, Casanova & Solano (2014) [609]",
                        "Maldacena, Shenker & Stanford (2016) Chaos Bound",
                        "Swingle, Bentsen, Schleier-Smith & Hayden (2016) [607]",
                        "Roy Moulik & Strelchuk (2024) DQC1-Hardness of OTOCs [608]",
                        "Lewis, Mele, de Wolf, McClean & Abbas (2026) 1D Brickwork OTOC^(1) [611]",
                    ),
                )
            elif slug == "preparing_eigenstates_and_thermal_states":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Approximates ground states, excited/low-energy eigenstates, canonical Gibbs thermal "
                        "states (purified Thermofield-Double or mixed density matrix), tensor-network MPS states, "
                        "and open-system Lindblad equilibrium states via Single-Ancilla QSVT/GQSP Chebyshev & "
                        "modified-Bessel filters, local unitary QITE, smooth adiabatic schedules, coherent QPE "
                        "projection, Ge-Tura-Cirac real-time LCU filters, KMS Operator Fourier Transform Gibbs "
                        "samplers, Thermal Gradient Descent, sequential MPS staircases, and Free-Energy VQE."
                    ),
                    key_references=(
                        "Aspuru-Guzik, Dutoi, Love & Head-Gordon (2005) [102]",
                        "Poulin & Wocjan (2009) [121]",
                        "Temme, Osborne, Vollbrecht, Poulin & Verstraete (2011) [132]",
                        "Schön, Solano, Verstraete, Cirac & Wolf (2005) [323]",
                        "Ge, Molnár & Cirac (2016) [325]",
                        "Kastoryano & Brandão (2016) [282]",
                        "Chowdhury & Somma (2017) [307]",
                        "Berry et al. (2018) [380]",
                        "Poulin, Kitaev, Steiger, Hastings & Troyer (2018) [381]",
                        "Ge, Tura & Cirac (2019) [373]",
                        "Gilyén, Su, Low & Wiebe (2019) QSVT [433]",
                        "Motta et al. (2020) QITE [533]",
                        "Ramusat & Savona (2021) [430]",
                        "Holmes, Muraleedharan, Somma, Subaşı & Şahinoğlu (2022) [491]",
                        "Chen, Dalzell, Berta, Brandão & Tropp (2024) [463]",
                        "Chen, Kastoryano, Brandão & Gilyén (2023, 2025) [457, 500, 619]",
                        "Jiang & Irani (2024/2026) [502]",
                        "Chen, Huang, Preskill & Zhou (2025) Thermal Gradient Descent [594]",
                    ),
                )
            elif slug == "knot_invariants":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Computes additive quantum approximations to topological knot, link, and planar-graph "
                        "invariants: BQP-complete plat-closure and DQC1-complete trace-closure Jones polynomials "
                        "at roots of unity exp(i 2 pi / k) via Chern-Simons anyonic braiding and Temperley-Lieb "
                        "path models, two-variable HOMFLY-PT polynomials via unitary Iwahori-Hecke representations, "
                        "planar Tutte / Potts partition functions, Drinfeld quantum-double finite-group link "
                        "invariants, and graded Khovanov homology Betti numbers via pre-thermalized Hodge Laplacians."
                    ),
                    key_references=(
                        "Freedman, Kitaev & Wang (2002) TQFT Simulation [41]",
                        "Freedman, Larsen & Wang (2002) Universal Modular Functor [42]",
                        "Aharonov, Jones & Landau (2006) AJL Jones Algorithm [4]",
                        "Aharonov & Arad (2011) BQP-Hardness of Jones [2]",
                        "Aharonov, Arad, Eban & Landau (2007) Planar Tutte & Potts [3]",
                        "Shor & Jordan (2008) DQC1-Completeness of Trace Closure [83]",
                        "Wocjan & Yard (2008) HOMFLY-PT Hecke Algorithm [93]",
                        "Krovi & Russell (2015) Quantum Doubles of Finite Groups [174]",
                        "Cade & Crichigno (2024) Supersymmetric Cohomology & Betti Numbers [510]",
                        "Schmidhuber, Reilly, Zanardi, Lloyd & Lauda (2025) Khovanov Homology [511]",
                    ),
                )
            elif slug == "three_manifold_invariants":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Computes additive quantum approximations to 3-manifold topological invariants: "
                        "BQP-complete Turaev-Viro invariants of genus-g Heegaard splittings via Lickorish "
                        "Dehn twists in SU(2)_{r-2} and Fibonacci modular tensor categories, framed-link "
                        "Dehn surgery Witten-Reshetikhin-Turaev (WRT) invariants via Kirby-color q-deformed "
                        "spin networks (with |WRT|^2 = Turaev-Viro), DQC1-complete mapping-torus traces, "
                        "Pachner-invariant 6j triangulation state sums, Dijkgraaf-Witten finite-group gauge "
                        "invariants, and 3-manifold cohomology Betti numbers via Hodge Laplacians."
                    ),
                    key_references=(
                        "Witten (1989) Chern-Simons 3-Manifold TQFT",
                        "Reshetikhin & Turaev (1991) WRT Surgery Invariant",
                        "Turaev & Viro (1992) Quantum 6j State-Sum Invariant",
                        "Dijkgraaf & Witten (1990) Finite-Group 3-Manifold Gauge Theory",
                        "Freedman, Kitaev & Wang (2002) TQFT Simulation [41]",
                        "Freedman, Larsen & Wang (2002) Universal Modular Functor [42]",
                        "Kauffman & Lomonaco (2007) q-Deformed Spin Networks [115]",
                        "Garnerone, Marzuoli & Rasetti (2009) Surgery WRT Algorithm [114]",
                        "Alagic, Jordan, Koenig & Reichardt (2010) BQP-Completeness of Heegaard Turaev-Viro [129]",
                        "Jordan & Alagic (2011) DQC1-Completeness of Mapping Tori Turaev-Viro",
                        "Cade & Crichigno (2024) Supersymmetric Cohomology & Betti Numbers [510]",
                    ),
                )
            elif slug == "partition_functions":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Approximates classical and quantum partition functions Z(beta) and free energies: "
                        "BQP-complete complex-coupling Ising spin-glass partition functions via diagonal IQP "
                        "and control-free Van den Nest cluster circuits, quantum Gibbs partition functions "
                        "Tr(exp(-beta H)) via Single-Ancilla GQSP modified-Bessel block-encodings, Poulin-Wocjan "
                        "Chebyshev cooling schedules + QITE, and DQC1 real-time Fourier LCU traces, Szegedy "
                        "quantum-walk MCMC and sublinear QAE, Q-state Potts/Tutte polynomials, Arad-Landau "
                        "isometric tensor-network contractions, cyclotomic Gauss-sum Potts codes, and QWGTs."
                    ),
                    key_references=(
                        "Lidar (2004) Ising Spin Glass & Knot Complexity [67]",
                        "Aharonov, Arad, Eban & Landau (2007) Potts & Tutte Plane [3]",
                        "Geraci (2008) Quantum Circuits, Graphs & QWGT Ising [45]",
                        "Geraci & Lidar (2008) Exact Cyclotomic Gauss-Sum Potts [47]",
                        "Knill & Laflamme (2001) Quadratically Signed Weight Enumerators [65]",
                        "Arad & Landau (2010) Tensor Network Contraction [112]",
                        "Van den Nest, Dur, Raussendorf & Briegel (2009) BQP-Complete Spin Models [113]",
                        "Poulin & Wocjan (2009) Thermal Gibbs Sampling & Partition Functions [121]",
                        "Wocjan, Chiang, Abeyesinghe & Nagaj (2009) Partition Function Speedup [122]",
                        "Montanaro (2015) Quantum Speedup of Monte Carlo Methods [265]",
                        "Chowdhury & Somma (2017) Quantum Gibbs & Bessel Series [307]",
                        "Gilyen, Su, Low & Wiebe (2019) QSVT [433]",
                        "Cornelissen & Hamoudi (2023) Sublinear-Time Partition Functions [471]",
                    ),
                )
            elif slug == "weight_enumerators":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Evaluates and approximates classical, quadratically signed, cyclotomic cyclic, "
                        "graph-Ising, and quantum Shor-Laflamme / Rains shadow weight enumerators: "
                        "BQP-complete S(A, lwtr(A), k, l) and DQC1 bi-kernel S([A; A^T], lwtr(A), k, l) "
                        "quadratically signed weight enumerators (QWGTs) via Pauli-rotation networks and "
                        "vacuum-anchored Clifford interferometers, MacWilliams dual Fourier transforms, "
                        "exact irreducible cyclic code weight spectra via cyclotomic cosets & quantum Gauss "
                        "sums, graph cycle/cut Ising dualities, coherent QAE & Hamming-weight QPE, and "
                        "parallelized SWAP / transversal Bell tests for QEC minimum distance & entanglement."
                    ),
                    key_references=(
                        "MacWilliams (1963) Dual Code Weight Identity",
                        "Shor & Laflamme (1997) Quantum MacWilliams Weight Enumerators",
                        "Rains (1998, 1999) Quantum Shadow & Unitary Enumerators",
                        "Knill & Laflamme (2001) Quadratically Signed Weight Enumerators [65]",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                        "van Dam & Seroussi (2002) Quantum Finite-Field Gauss Sums [109]",
                        "Lidar (2004) Ising Spin Glass, Knot & Weight Complexity [67]",
                        "Aharonov, Arad, Eban & Landau (2007) Tutte & Potts Plane [3]",
                        "Geraci & Van Bussel (2007) Cyclic Code Weight Enumerators & Cyclotomic Cosets [46]",
                        "Geraci (2008) Quantum Circuits, Graphs & Ising QWGTs [45]",
                        "Geraci & Lidar (2008) Exact Cyclotomic Gauss-Sum Potts & Codes [47]",
                        "Shi, Guo, Zhang & Zhao (2025) Parallelized SWAP Quantum Weight Enumerators",
                    ),
                )
            elif slug == "matrix_powers":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Approximates diagonal entries (A^m)_{ii}, off-diagonal entries (A^m)_{ij}, "
                        "random-walk mixing discrepancies (P^m)_{ij} - (P^m)_{i'j}, DQC1 normalized "
                        "Schatten traces Tr(A^m)/N, non-Hermitian singular-value powers ((A^dagger A)^k)_{ij}, "
                        "and block-encoded state actions A^m|v>/||A^m|v>|| for exponentially large row-sparse "
                        "matrices via Janzing-Wocjan QPE, O(sqrt(m log(1/eps))) Chebyshev-GQSP/QSVT Szegedy "
                        "walks, control-free PREP Pauli/Fourier LCUs, Jordan-Wielandt dilations, and coherent QAE."
                    ),
                    key_references=(
                        "Janzing & Wocjan (2007) PromiseBQP-Complete Matrix Powers [60]",
                        "Janzing & Wocjan (2006) Random-Walk Mixing Properties [58]",
                        "Janzing & Wocjan (2010) PromiseBQP-Complete String Rewriting [59]",
                        "Berry, Ahokas, Cleve & Sanders (2007) Sparse Hamiltonian Simulation [12]",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                        "Harrow, Hassidim & Lloyd (2009) Linear Systems & Hermitian Dilation [104]",
                        "Berry, Childs, Cleve, Kothari & Somma (2015) LCU Simulation [244]",
                        "Childs, Kothari & Somma (2017) Chebyshev & Fourier Matrix Functions [263]",
                        "Low & Chuang (2019) Qubitization & Block-Encoding [382]",
                        "Gilyen, Su, Low & Wiebe (2019) Quantum Singular Value Transformation [433]",
                        "Cade & Montanaro (2018) DQC1 Schatten p-Norms & Matrix Power Traces",
                        "Chakraborty, Gilyen & Jeffery (2019) Power of Block-Encoded Matrix Powers",
                        "Luongo & Shao (2020) Spectral Sums on Maximally Mixed States [527]",
                        "Motlagh & Wiebe (2024) Single-Ancilla GQSP",
                    ),
                )
            elif slug == "string_rewriting":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Approximates PromiseBQP-complete derivation-path differences Delta(m) = N_m(s -> t) - N_m(s -> t') "
                        "and sign(Delta(m)) for symmetric Thue string rewriting systems, BQP-complete random-walk mixing "
                        "& continuous-time decay discrepancies on sparse rewriting graphs, directed Semi-Thue derivations "
                        "via ballistic Feynman-clock Hermitian dilations, Context-Free Grammar / Pushdown Automaton "
                        "derivations with exact CYK inside-chart verification, and character-purified DQC1 closed-loop "
                        "derivation traces via O(sqrt(m log(1/eps))) Chebyshev-GQSP/QSVT walks, uncontrolled Janzing-Wocjan "
                        "QPE, zero-Toffoli three-string interferometers, local brickwork Trotter, and coherent QAE."
                    ),
                    key_references=(
                        "Janzing & Wocjan (2010) PromiseBQP-Complete String Rewriting [59]",
                        "Janzing & Wocjan (2006) Random-Walk Mixing & Path Differences on Sparse Graphs [58]",
                        "Janzing & Wocjan (2007) PromiseBQP-Complete Matrix Powers [60]",
                        "Chomsky (1959) Normal Form & Context-Free Grammars",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                        "Berry, Childs, Cleve, Kothari & Somma (2015) LCU Simulation [244]",
                        "Childs, Kothari & Somma (2017) Chebyshev & Fourier Matrix Functions [263]",
                        "Low & Chuang (2019) Qubitization & Block-Encoding [382]",
                        "Gilyen, Su, Low & Wiebe (2019) Quantum Singular Value Transformation [433]",
                        "Motlagh & Wiebe (2024) Single-Ancilla GQSP",
                    ),
                )
            elif slug == "probabilistic_sampling":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Samples classically intractable bitstring, linear-optical Fock, Fourier-forrelated, "
                        "and strongly log-concave distributions with superpolynomial (modulo PH collapse to "
                        "level 3) and polynomial quantum speedups: Shepherd-Bremner X-program & sparse Ising "
                        "IQP circuits certifying binary-matroid cos^2(pi/8) secret biases, Aaronson-Arkhipov "
                        "first-quantized symmetric-subspace BosonSampling & coherent matrix permanent "
                        "interferometers, Boixo-Arute brickwork Random Circuit Sampling with Porter-Thomas "
                        "& Linear XEB diagnostics, Aaronson-Ambainis bent-function Forrelation, and "
                        "Childs-Li-Liu-Wang-Zhang conditional Grover-Rudolph / geometric-cooling Quantum MALA "
                        "log-concave samplers & normalizing-constant estimators."
                    ),
                    key_references=(
                        "Shepherd & Bremner (2009) Temporally Unstructured Quantum Computation / IQP [474]",
                        "Aaronson & Arkhipov (2011) Computational Complexity of Linear Optics / BosonSampling [473]",
                        "Childs, Li, Liu, Wang & Zhang (2022) Quantum Log-Concave Sampling & Normalizing Constants [475]",
                        "Reck, Zeilinger, Bernstein & Bertani (1994) Discrete Optical Unitary Synthesis",
                        "Grover & Rudolph (2002) Integrable Density Superposition Preparation",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Amplification & Estimation [18]",
                        "Wocjan & Abeyesinghe (2008) Quantum Walk Simulated Annealing [122]",
                        "Bremner, Jozsa & Shepherd (2010) Classical IQP Simulation Collapses PH to Level 3",
                        "Aaronson & Ambainis (2015) Forrelation Optimal Quantum-vs-PH Query Separation",
                        "Bremner, Montanaro & Shepherd (2016) Average-Case IQP Hardness",
                        "Moylett, Linden & Turner (2017) First-Quantized Symmetric-Subspace BosonSampling",
                        "Boixo et al. (2018) & Bouland, Fefferman, Nirkhe & Vazirani (2019) Random Circuit Sampling & XEB",
                    ),
                )
            elif slug == "zeta_functions":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Determines and approximates Hasse-Weil zeta functions Z_f(T) = Q_f(T) / ((1 - qT)(1 - T)), "
                        "degree-2g Weil L-polynomials, and extension-field projective point counts N_r of genus-g "
                        "algebraic curves over F_{p^r} in poly(log p, r, g) time: Kedlaya's Abelian HSP / QFT "
                        "divisor-class order finding on Jac(C)(F_{q^r}) with effective Fried cyclic resultant "
                        "reconstruction, zero-Toffoli Walsh-Pauli unitary Frobenius cohomology interferometers, "
                        "purified DQC1 traces & eigenphase QPE, van Dam / van Dam-Seroussi finite-field Gauss & "
                        "Jacobi sum evaluators for Fermat hypersurfaces, additive-character & Grover-QAE point "
                        "counters, Borwein-accelerated Primon Riemann/Dirichlet critical-line superpositions, "
                        "and Ihara-Bass non-backtracking Ramanujan graph zeta walks."
                    ),
                    key_references=(
                        "Kedlaya (2006) Quantum Computation of Zeta Functions of Curves [64]",
                        "van Dam (2004) Quantum Computing and Zeros of Zeta Functions [87]",
                        "van Dam & Seroussi (2002) Efficient Quantum Algorithms for Estimating Gauss Sums [109]",
                        "Weil (1948, 1949) Curves over Finite Fields, Riemann Hypothesis & Jacobi Sums",
                        "Kitaev (1995) Quantum Measurements and the Abelian Stabilizer Problem [62]",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                        "Schmidt & Vollmer (2005) Polynomial-Time Quantum Class Group Algorithms",
                        "Borwein (2000) Efficient Algorithm for the Riemann Zeta Function",
                        "Ihara (1966) & Bass (1992) Graph Zeta Functions & Ramanujan Determinants",
                    ),
                )
            elif slug == "matrix_elements_and_multiplicity_coefficients_of_group_representations":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Approximates unitary matrix elements of arbitrary irreducible representations of S_n "
                        "and A_n (including self-conjugate Clifford splittings), polynomial-weight irreducible "
                        "representations of compact Lie groups U(d), SU(d), SO(2m)/Spin(2m), and exterior "
                        "Slater-determinant representations Lambda^k U(d) via Beals' symmetric-group QFT, "
                        "Jordan's direct Young-Yamanouchi orthogonal & Gelfand-Tsetlin circuits, Bacon-Chuang-Harrow "
                        "quantum Schur transforms, and zero-Toffoli nearest-neighbor Majorana Givens spinor networks; "
                        "and estimates Kronecker g_{lambda,mu,nu}, Littlewood-Richardson c^lambda_{mu,nu}, Kostka "
                        "K_{lambda,mu}, Plethysm a^nu_{lambda[mu]}, and character-table row-sum R_lambda "
                        "multiplicities via commuting Jucys-Murphy GPE, Young/wreath-product subgroup projectors, "
                        "and coherent Grover-QAE."
                    ),
                    key_references=(
                        "Beals (1997) Quantum Computation of Fourier Transforms over Symmetric Groups [196]",
                        "Bacon, Chuang & Harrow (2007) The Quantum Schur Transform: Efficient Qudit Circuits [197]",
                        "Jordan (2008) Fast Quantum Algorithms for Approximating Irreducible Representations of Groups [106]",
                        "Bravyi, Chowdhury, Gosset, Havlicek & Zhu (2024) Quantum Complexity of Kronecker Coefficients [460]",
                        "Larocca & Havlicek (2025) Quantum Algorithms for Representation-Theoretic Multiplicities [516]",
                        "Panova (2026) Polynomial-Time Classical vs Quantum Representation Multiplicities [515]",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                        "Moore, Russell & Schulman (2007) Symmetric Group Hidden Subgroup & Weak Fourier Sampling",
                    ),
                )
            elif slug == "lattice_problems_by_filtering":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Solves average-case and promise lattice variants with exponential quantum speedups "
                        "over known classical algorithms: S|LWE> and C|LWE> with non-vanishing DFT (bounded-uniform "
                        "and discrete Laplace errors) via Normalized Gram-Schmidt Orthogonalization (NGSO) filtering "
                        "unitaries U_y; wide-matrix infinity-norm Short Integer Solution (SIS^infty_{n,m,q,(q-c)/2} "
                        "and binary F_3-SIS) via rank-deficient degree-(c+1) Arora-Ge polynomial filtering, "
                        "1 - 1/(2beta+1) Householder rejection, coherent secret uncomputation, and inverse QFT_q^m "
                        "primal-dual reduction; Extrapolated Dihedral Coset Problem (EDCP -> S|LWE>); and Regev / "
                        "Aharonov-Ta-Shma primal-dual lattice QFT & Bounded Distance Decoding coset-overlap witnesses."
                    ),
                    key_references=(
                        "Chen, Liu & Zhandry (2022) Quantum Algorithms for Variants of Average-Case Lattice Problems via Filtering [498]",
                        "Regev (2002) Quantum Computation and Lattice Problems [78]",
                        "Aharonov & Ta-Shma (2003) Adiabatic Quantum State Generation and Statistical Zero Knowledge [5]",
                        "Arora & Ge (2011) New Algorithms for Learning in Presence of Errors (Algebraic LWE Linearization)",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                    ),
                )
            elif slug == "electrical_resistance":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Computes effective resistance R_{s,t}(G), dissipated Joule power, node voltages, "
                        "and edge currents in weighted sparse resistive graphs with exponential quantum "
                        "speedups in poly(log n, d, c, 1/phi, 1/epsilon) over classical poly(n) solvers: "
                        "Wang's augmented-hyperedge Szegedy quantum walk kernel estimator and HHL/QSVT "
                        "sparse Laplacian pseudoinverse solvers (with matching Omega(1/sqrt(lambda_2)) "
                        "lower bounds); Ito & Jeffery's approximate span-program witness-size estimator "
                        "in the adjacency query model; coherent Thomson minimum-energy flow tomography; "
                        "zero-Toffoli Walsh-Hadamard Fourier diagonalizers on N=2^q hypercubes & Cayley "
                        "networks; Kron Schur-complement reducers; and DQC1 Foster leverage traces."
                    ),
                    key_references=(
                        "Wang (2017) Efficient Quantum Algorithms for Analyzing Large Sparse Electrical Networks [210]",
                        "Harrow, Hassidim & Lloyd (2009) Quantum Algorithm for Solving Linear Systems of Equations [104]",
                        "Ito & Jeffery (2019) Approximate Span Programs [280]",
                        "Belovs & Reichardt (2012) Span Programs and Quantum Algorithms for st-Connectivity and Claw Detection",
                        "Childs, Kothari & Somma (2017) Quantum Algorithm for Systems of Linear Equations [263]",
                        "Gilyen, Su, Low & Wiebe (2019) Quantum Singular Value Transformation [433]",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Estimation [18]",
                    ),
                )
            elif slug == "discrete_log":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Computes discrete logarithms s in poly(n) quantum time with superpolynomial "
                        "speedups over classical Number Field Sieve and Pollard-rho algorithms: Shor's "
                        "bivariate modular exponentiation HSP and Kitaev single-register character phase "
                        "kickback for b = a^s mod N; Proos-Zalka and Roetteler-Naehrig-Svore-Lauter "
                        "elliptic-curve discrete logarithms Q = [s]P on E(F_p); Ekera's asymmetric-register "
                        "short discrete logarithm algorithm with 2D lattice CVP post-processing without "
                        "knowing group order r; Childs-Ivanyos and Banin-Tsaban finite semigroup discrete "
                        "logarithms across preperiod tails and idempotent cyclic subgroups; Boneh-Lipton "
                        "exact-radix hidden linear functions; and zero-Toffoli Pohlig-Hellman dyadic lifting "
                        "and Griffiths-Niu semiclassical character interferometers."
                    ),
                    key_references=(
                        "Shor (1997) Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer [82]",
                        "Proos & Zalka (2003) Shor's Discrete Logarithm Quantum Algorithm for Elliptic Curves [109]",
                        "Boneh & Lipton (1995) Quantum Cryptanalysis of Hidden Linear Functions [14]",
                        "Ekera (2020) On Post-Processing in the Quantum Algorithm for Computing Short Discrete Logarithms [385]",
                        "Roetteler, Naehrig, Svore & Lauter (2017) Quantum Resource Estimates for Computing Elliptic Curve Discrete Logarithms [432]",
                        "Childs & Ivanyos (2014) Quantum Computation of Discrete Logarithms in Semigroups [203]",
                        "Banin & Tsaban (2016) A Reduction of Semigroup DLP to Classic DLP [204]",
                    ),
                )
            elif slug == "factoring":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Computes the prime factorization of n-bit integers N in O~(n^3) quantum time "
                        "with superpolynomial speedups over classical General Number Field Sieve "
                        "2^{O~(n^{1/3})} and Harvey-Hittmeir O(2^{n/5+o(1)}) bounds: Shor's modular "
                        "order-finding QFT and Kitaev clean-ancilla character QPE; Ekera-Hastad "
                        "short-DLP reduction and Gidney-Ekera windowed RSA factoring (~20M physical "
                        "qubits for RSA-2048); Grosshans-Lawson-Morain-Smith single-query safe-semiprime "
                        "factoring; Regev's multidimensional Discrete-Gaussian LLL lattice factoring "
                        "(O(n^{3/2}) gates/run); Bernstein et al. Grover-accelerated ECM (GEECM); "
                        "Bernstein-Biasse-Mosca sublinear-qubit smooth sieves; zero-Toffoli CNOT modular "
                        "involutions; Parker-Plenio DQC1 GCD traces; and Griffiths-Niu residue witnesses."
                    ),
                    key_references=(
                        "Shor (1997) Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer [82]",
                        "Shor (1994) Algorithms for Quantum Computation: Discrete Logarithms and Factoring [125]",
                        "Gidney & Ekera (2021) How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits [431]",
                        "Ekera & Hastad (2017) Quantum Algorithms for Computing Short Discrete Logarithms and Factoring RSA Integers [384]",
                        "Grosshans, Lawson, Morain & Smith (2015) Factoring safe semiprimes with a single quantum query [271]",
                        "Bernstein, Heninger, Lou & Valenta (2017) Post-quantum RSA (Grover-ECM) [366]",
                        "Bernstein, Biasse & Mosca (2017) A low-resource quantum factoring algorithm [386]",
                        "Harvey & Hittmeir (2022) A log-log speedup for exponent one-fifth deterministic integer factorisation [542]",
                        "Pollard (1974) Theorems on factorization and primality testing [252]",
                        "Strassen (1976) Einige Resultate uber Berechnungskomplexitat [362]",
                        "Bernstein, Buchmann & Dahmen (2009) Post-Quantum Cryptography [248]",
                        "Babai, Beals & Seress (2009) Polynomial-time theory of matrix groups [124]",
                        "Ross & Selinger (2016) Optimal ancilla-free Clifford+T approximation of z-rotations [254]",
                        "Regev (2024) An Efficient Quantum Factoring Algorithm (arXiv:2308.06572)",
                    ),
                )
            elif slug == "pell_s_equation":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Solves Pell's equation x^2 - d y^2 = 1 for n-bit positive nonsquare integers d "
                        "in poly(n) quantum time by computing the rounded regulator floor(R + 1/2) and "
                        "R = ln(x_1 + y_1 sqrt(d)) to poly(n) precision (uniquely identifying the "
                        "exponentially large fundamental solution (x_1, y_1)), achieving superpolynomial "
                        "speedups over classical O~(d^{1/4}) Shanks infrastructure and L_d[1/2, sqrt(2)] "
                        "subexponential sieves and breaking the Buchmann-Williams cryptosystem: Hallgren's "
                        "irrational-period Abelian HSP over R; Schmidt's many-to-one low-qubit regulator "
                        "HSP; Kitaev clean-ancilla baby-step phase QPE; bivariate Principal Ideal Problem "
                        "(PIP) & infrastructure DLP; factoring-to-Pell half-regulator ambiguous ideal "
                        "reductions; negative Pell (x^2 - d y^2 = -1) norm-sign parity QPE; Discrete-Gaussian "
                        "log-unit lattice QFT; zero-Toffoli Richaud-Degert dyadic circuits; DQC1 hyperbolic "
                        "Pell traces; and semiclassical infrastructure interferometers."
                    ),
                    key_references=(
                        "Hallgren (2002/2007) Polynomial-time quantum algorithms for Pell's equation and the principal ideal problem [49]",
                        "Schmidt (2009) Quantum Algorithms for many-to-one Functions to Solve the Regulator and the Principal Ideal Problem [131] (arXiv:0912.4807)",
                        "Jozsa (2003) Notes on Hallgren's efficient quantum algorithm for solving Pell's equation (arXiv:quant-ph/0302134)",
                        "Hallgren (2005) Fast quantum algorithms for computing the unit group and class group of a number field [50]",
                        "Schmidt & Vollmer (2005) Polynomial time quantum algorithm for the computation of the unit group of a number field [116]",
                        "Biasse & Song (2016) Efficient quantum algorithms for computing class groups and solving the principal ideal problem in arbitrary degree number fields [329]",
                        "Eisentrager, Hallgren, Kitaev & Song (2014) A quantum algorithm for computing the unit group of an arbitrary degree number field [213]",
                        "Buchmann & Williams (1990) A key-exchange system based on real quadratic fields (CRYPTO '89)",
                        "Lenstra (2002) Solving the Pell equation (Notices AMS 49(2):182-192)",
                    ),
                )
            elif slug == "principal_ideal":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given an n-bit nonsquare integer d and an invertible ideal I of Z[sqrt(d)] "
                        "(or a number-field ideal in K/Q of arbitrary degree), decides in poly(n) "
                        "quantum time whether I = alpha Z[sqrt(d)] is principal and computes the "
                        "unique rounded log-generator floor(ln(alpha) + 1/2) (even when alpha is "
                        "exponentially large in log d), achieving superpolynomial speedups over "
                        "classical Shanks infrastructure and subexponential class-group sieves: "
                        "Hallgren's bivariate irrational-period Abelian HSP over Shanks' infrastructure; "
                        "Schmidt's many-to-one low-qubit reduced-form PIP; Kitaev clean-ancilla "
                        "shift-eigenstate QPE; Biasse & Song's arbitrary-degree S-unit lattice HSP + HNF "
                        "solver; Cramer-Ducas-Peikert-Regev cyclotomic log-unit Babai CVP short-generator "
                        "recovery; Factoring <= Pell <= PIP reductions; imaginary-quadratic class HSP; "
                        "zero-Toffoli dyadic circuits; DQC1 traces; and semiclassical interferometers."
                    ),
                    key_references=(
                        "Hallgren (2002/2007) Polynomial-time quantum algorithms for Pell's equation and the principal ideal problem [49]",
                        "Schmidt (2009) Quantum Algorithms for many-to-one Functions to Solve the Regulator and the Principal Ideal Problem [131] (arXiv:0912.4807)",
                        "Biasse & Song (2016) Efficient quantum algorithms for computing class groups and solving the principal ideal problem in arbitrary degree number fields [329]",
                        "Hallgren (2005) Fast quantum algorithms for computing the unit group and class group of a number field [50]",
                        "Schmidt & Vollmer (2005) Polynomial time quantum algorithm for the computation of the unit group of a number field [116]",
                        "Eisentrager, Hallgren, Kitaev & Song (2014) A quantum algorithm for computing the unit group of an arbitrary degree number field [213]",
                        "Jozsa (2003) Notes on Hallgren's efficient quantum algorithm for solving Pell's equation (arXiv:quant-ph/0302134)",
                        "Cramer, Ducas, Peikert & Regev (2016) Recovering short generators of principal ideals in cyclotomic rings (EUROCRYPT '16, arXiv:1511.04845)",
                        "Buchmann & Williams (1990) A key-exchange system based on real quadratic fields (CRYPTO '89)",
                    ),
                )
            elif slug == "unit_group":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given a number field K = Q(theta) of degree d = r_1 + 2 r_2 and discriminant "
                        "Delta_K, computes in poly(d, log|Delta_K|) quantum time a system of fundamental "
                        "generators in compact representation for the unit group O_K^* ~= mu(K) x Z^r "
                        "(r = r_1 + r_2 - 1), the torsion subgroup mu(K) of roots of unity, and the "
                        "Dirichlet regulator R_K = |det B_K|, achieving superpolynomial speedups over "
                        "classical O~(|Delta_K|^{1/2}) Voronoi-Buchmann infrastructure walks and "
                        "subexponential L_{|Delta_K|}[1/2, c] index-calculus sieves: Hallgren's constant-degree "
                        "irrational period-lattice Abelian HSP; Schmidt & Vollmer's low-qubit coarse Voronoi "
                        "HSP; Eisentrager-Hallgren-Kitaev-Song's arbitrary-degree continuous-R^r Strided-Gaussian "
                        "HSP; Biasse & Song's S-unit valuation-kernel HSP + integer kernel reduction; "
                        "cyclotomic circular-unit Galois QFTs; torsion multiplicative-order QPE; clean-ancilla "
                        "character QPE; zero-Toffoli dyadic circuits; DQC1 traces; and semiclassical interferometers."
                    ),
                    key_references=(
                        "Hallgren (2005) Fast quantum algorithms for computing the unit group and class group of a number field [50]",
                        "Schmidt & Vollmer (2005) Polynomial time quantum algorithm for the computation of the unit group of a number field [116]",
                        "Eisentrager, Hallgren, Kitaev & Song (2014) A quantum algorithm for computing the unit group of an arbitrary degree number field [213] (STOC '14, arXiv:1107.2189)",
                        "Biasse & Song (2016) Efficient quantum algorithms for computing class groups and solving the principal ideal problem in arbitrary degree number fields [329]",
                        "Hallgren (2002/2007) Polynomial-time quantum algorithms for Pell's equation and the principal ideal problem [49]",
                        "Schmidt (2009) Quantum Algorithms for many-to-one Functions to Solve the Regulator and the Principal Ideal Problem [131] (arXiv:0912.4807)",
                        "Dirichlet (1846) Zur Theorie der complexen Einheiten (Dirichlet's Unit Theorem O_K^* ~= mu(K) x Z^{r_1 + r_2 - 1})",
                        "Zimmert (1981) Ideale kleiner Norm in totalreellen Korpern (Universal regulator lower bound, Invent. Math. 62)",
                        "Kuroda (1950) Uber die Klassenzahlen algebraischer Zahlkorper & Cramer, Ducas, Peikert & Regev (2016) (arXiv:1511.04845)",
                    ),
                )
            elif slug == "class_group":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given a number field K = Q(theta) of degree d = r_1 + 2 r_2 with ring of "
                        "integers O_K (a Dedekind domain) and discriminant Delta_K, computes a "
                        "generating set and exact finite Abelian invariant-factor decomposition "
                        "Cl(O_K) = I_K / P_K ~= Z/d_1 Z x ... x Z/d_k Z (with class number h_K = prod d_j) "
                        "in poly(log|Delta_K|) quantum time for fixed degree (Hallgren [50]) and in "
                        "poly(d, log|Delta_K|) quantum time for arbitrary degree (Biasse & Song [329]), "
                        "achieving a superpolynomial speedup over classical O~(|Delta_K|^{1/4}) BSGS "
                        "and L_{|Delta_K|}[1/2, c] subexponential index-calculus algorithms: Hallgren's "
                        "constant-degree Abelian HSP; Biasse & Song's arbitrary-degree S-unit valuation-matrix "
                        "SNF HSP; Schmidt & Vollmer's low-qubit coarse Voronoi HSP; Gauss binary quadratic form "
                        "composition order-finding QPE; 2-register non-cyclic dual-character HSP; clean-ancilla "
                        "character QPE; zero-Toffoli dyadic circuits; DQC1 traces; and semiclassical interferometers."
                    ),
                    key_references=(
                        "Hallgren (2005) Fast quantum algorithms for computing the unit group and class group of a number field [50] (STOC '05, doi:10.1145/1060590.1060660)",
                        "Biasse & Song (2016) Efficient quantum algorithms for computing class groups and solving the principal ideal problem in arbitrary degree number fields [329] (SODA '16, doi:10.1137/1.9781611974331.ch64)",
                        "Schmidt & Vollmer (2005) Polynomial time quantum algorithm for the computation of the unit group of a number field [116] (STOC '05)",
                        "Eisentrager, Hallgren, Kitaev & Song (2014) A quantum algorithm for computing the unit group of an arbitrary degree number field [213] (STOC '14, arXiv:1107.2189)",
                        "Hallgren (2002/2007) Polynomial-time quantum algorithms for Pell's equation and the principal ideal problem [49] (J. ACM 54(1):4)",
                        "Hafner & McCurley (1989) A rigorous subexponential algorithm for computation of class groups (J. AMS 2(4):837-850)",
                        "Gauss (1801) Disquisitiones Arithmeticae (Binary quadratic form composition, reduction, and genus theory)",
                    ),
                )
            elif slug == "gauss_sums":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given a finite field F_q (q = p^r, with cyclic multiplicative group F_q^* and "
                        "Abelian but not necessarily cyclic additive group F_q^+ ~= (Z/pZ)^r) or the unit "
                        "group R^* = (Z/NZ)^* of a finite ring, estimates the Gauss sum "
                        "G(chi^+, chi^*) = sum_{x in R^*} chi^+(x) chi^*(x) to polynomial precision in "
                        "poly(log|R|, 1/epsilon) quantum time (van Dam & Seroussi [90]), achieving a "
                        "superpolynomial speedup over known classical algorithms (since Discrete-log "
                        "reduces to Gauss sum estimation [90]): van Dam & Seroussi eigenstate QPE and "
                        "Hadamard interferometers on W_a = U_inv o QFT_{R^+} o M_a; binary extension "
                        "F_{2^r} trace-dual H^{otimes r} + GL_r(F_2) CNOT networks; composite finite-ring "
                        "unit, CRT, and Ramanujan sum estimators; DLP <=_P GaussSum phase-ratio QPE; "
                        "Geraci & Lidar [47] ICCC Potts partition functions & McEliece cyclic code weights; "
                        "Tal [620, 621] cyclotomic Jacobi-sum reconstruction for sub-sqrt(p) modular "
                        "factorials n! mod p and n! mod p^2; clean-ancilla character uncomputation; "
                        "zero-Toffoli dyadic circuits; DQC1 traces; and differentiable interferometers."
                    ),
                    key_references=(
                        "van Dam & Seroussi (2002) Efficient quantum algorithms for estimating Gauss sums [90] (arXiv:quant-ph/0207131)",
                        "Geraci & Lidar (2008) On the exact evaluation of certain instances of the Potts partition function by quantum computers [47] (Comm. Math. Phys. 279:735, arXiv:quant-ph/0703023)",
                        "Tal (2026) Quantum Algorithms for Modular Factorials [620] (arXiv:2607.29453)",
                        "Tal (2026) Computing Modular Factorials Below the Square-Root Barrier [621] (ECCC Report TR26-211)",
                        "Geraci & Van Bussel (2007) A Note on the Efficient Approximation of Weight Enumerators for Linear Codes by Quantum Computers [46] (arXiv:quant-ph/0702084)",
                        "van Dam, Hallgren & Ip (2006) Quantum algorithms for some hidden shift problems [89] (SIAM J. Comput. 36(3):763-778, arXiv:quant-ph/0211140)",
                        "Gauss (1811) Summatio quarumdam serierum singularium & Davenport-Hasse (1934) Die Nullstellen der Kongruenzzetafunktionen in gewissen zyklischen Fallen",
                    ),
                )
            elif slug == "algebraically_structured_lattice_problems":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Solves Approx-SVP and short-generator recovery in ideal lattices (the rank-one case "
                        "of O_K-module lattices) embedded canonically into R^n with superpolynomial quantum "
                        "speedups: Cramer, Ducas, Peikert & Regev [596] + Biasse & Song [329] continuous-discrete "
                        "Abelian HSP and cyclotomic log-unit Babai CVP decoding achieving exp(tilde{O}(sqrt(n))) "
                        "Approx-SVP and exact short-generator recovery in prime-power cyclotomic rings; Cramer, "
                        "Ducas & Wesolowski [597] short Stickelberger class relations + Ducas, Plancon & Wesolowski "
                        "[599] concrete shortness bounds for arbitrary cyclotomic conductors and non-principal ideals; "
                        "Pellet-Mary, Hanrot & Stehle [598] log-S-unit preprocessing and Bernard & Roux-Langlois [600] "
                        "Twisted-PHS Ostrowski product-formula QPE for arbitrary number fields; rank-k module-lattice "
                        "Steinitz filtration; clean-ancilla log-unit QPE; zero-Toffoli dyadic circuits; DQC1 traces; "
                        "and differentiable log-unit interferometers."
                    ),
                    key_references=(
                        "Cramer, Ducas, Peikert & Regev (2016) Recovering Short Generators of Principal Ideals in Cyclotomic Rings [596] (EUROCRYPT 2016, arXiv:1507.02262)",
                        "Cramer, Ducas & Wesolowski (2021) Mildly Short Vectors in Cyclotomic Ideal Lattices in Quantum Polynomial Time [597] (J. ACM 68(2):8, arXiv:1711.06109 / EUROCRYPT 2017)",
                        "Biasse & Song (2016) Efficient quantum algorithms for computing class groups and solving the principal ideal problem in arbitrary degree number fields [329] (SODA '16)",
                        "Pellet-Mary, Hanrot & Stehle (2019) Approx-SVP in Ideal Lattices with Pre-processing [598] (EUROCRYPT 2019, IACR ePrint 2019/215)",
                        "Ducas, Plancon & Wesolowski (2019) On the Shortness of Vectors to Be Found by the Ideal-SVP Quantum Algorithm [599] (CRYPTO 2019, IACR ePrint 2019/234)",
                        "Bernard & Roux-Langlois (2020) Twisted-PHS: Using the Product Formula to Solve Approx-SVP in Ideal Lattices [600] (ASIACRYPT 2020, IACR ePrint 2020/1081)",
                        "Hallgren (2005) [50], Schmidt & Vollmer (2005) [116], and Eisentrager, Hallgren, Kitaev & Song (2014) [213] (Number-field unit & class group Abelian HSP)",
                    ),
                )
            elif slug == "linear_systems":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given oracle or block-encoding access to an N x N (or rectangular M x N) matrix A "
                        "with row sparsity s and condition number kappa and a state-preparation procedure for b, "
                        "prepares |x> proportional to f(A)b and estimates expectation values <x|M|x>, bilinear "
                        "overlaps <c|f(A)|b>, Moore-Penrose pseudoinverses A^+ b, and normalized traces with "
                        "superpolynomial quantum speedups over classical poly(N) solvers on high-rank sparse "
                        "systems (while diagnosing low-rank classical dequantization regimes [421, 644, 677, 678]): "
                        "Harrow-Hassidim-Lloyd [104] signed two's-complement QPE inversion & BQP-completeness; "
                        "Ambainis [138] O(kappa log^3 kappa log N) Variable-Time Amplitude Amplification (VTAA); "
                        "Childs-Kothari-Somma [263] odd binomial-Chebyshev LCU & Gilyen-Su-Low-Wiebe [433] QSVT "
                        "achieving O(s kappa log(kappa/epsilon)) and Moore-Penrose least squares [169, 251, 338]; "
                        "Costa-An-Sanders-Su-Babbush-Berry [494] optimal O(kappa log(1/epsilon)) discrete-adiabatic "
                        "nullspace solver; Clader-Jacobs-Sprouse [249] Frobenius-optimal SPAI preconditioning; "
                        "Kerenidis-Prakash [309] & Wossnig-Zhao-Prakash [402] dense Frobenius QSVE; Wan et al. [297] "
                        "QFT circulant & zero-Toffoli Walsh-Hadamard solvers; Fukuzawa-Goodrich-Irani [559] Tutte "
                        "planar embeddings; and Ta-Shma [220] & Fefferman-Lin [279] O(log N)-qubit BQL traces."
                    ),
                    key_references=(
                        "Harrow, Hassidim & Lloyd (2009) Quantum Algorithm for Solving Linear Systems of Equations [104] (PRL 103:150502, arXiv:0811.3171)",
                        "Ambainis (2012) Variable Time Amplitude Amplification and Quantum Algorithms for Linear Algebra Problems [138] (STACS 2012, arXiv:1010.4458)",
                        "Childs, Kothari & Somma (2017) Quantum Algorithm for Systems of Linear Equations with Exponentially Improved Dependence on Precision [263] (SIAM J. Comput. 46(6):1920-1950, arXiv:1511.02306)",
                        "Costa, An, Sanders, Su, Babbush & Berry (2022) Optimal Scaling Quantum Linear-Systems Solver via Discrete Adiabatic Theorem [494] (PRX Quantum 3:040303, arXiv:2111.08152)",
                        "Gilyen, Su, Low & Wiebe (2019) Quantum Singular Value Transformation and Beyond [433] (STOC 2019, arXiv:1806.01838)",
                        "Clader, Jacobs & Sprouse (2013) Preconditioned Quantum Linear System Algorithm [249] (PRL 110:250504, arXiv:1301.2340)",
                        "Kerenidis & Prakash (2017) [309] and Wossnig, Zhao & Prakash (2018) A Quantum Linear System Algorithm for Dense Matrices [402] (PRL 120:050502, arXiv:1704.06174)",
                        "Ta-Shma (2013) Inverting Well Conditioned Matrices in Quantum Logspace [220] (STOC 2013) & Fefferman & Lin (2018) Unitary Quantum Space [279] (arXiv:1604.01384)",
                        "Wiebe, Braun & Lloyd (2012) [169], Berry (2014) [156], Montanaro & Pallister (2016) [296], Wan et al. (2018) [297], Rebentrost et al. (2014) [251], Fukuzawa et al. (2023) [559], Shetty et al. (2026) [560], & Apers & de Wolf (2022) [566]",
                        "Aaronson (2015) [246], Chia, Gilyen, Lin, Lloyd, Tang & Wang (2020/2022) [421] [678], Gilyen, Song & Tang (2022) [644], & Bakshi & Tang (2024) [677]",
                    ),
                )
            elif slug == "solving_linear_differential_equations":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given an N-dimensional first-order linear differential equation dx/dt = A(t)x(t) + b(t) "
                        "with initial condition x(0) (or higher-order / discretized PDE reductions), prepares "
                        "|x(T)> proportional to x(T) on O(log N) qubits and estimates observables <x(T)|M|x(T)>, "
                        "bilinear overlaps <c, x(T)>, mechanical oscillator energies, and DQC1 propagator traces "
                        "with superpolynomial (and BQP-complete exponential) quantum speedups over classical "
                        "O(T poly(N)) solvers: Berry [156] + HHL [104] finite-difference multistep history-state "
                        "QLSA with amplitude-boosting idling steps; Berry, Childs, Ostrander & Wang [410] "
                        "truncated Taylor-series history QLSA achieving polylog(1/epsilon) precision; Low & Su "
                        "[459] Quantum Eigenvalue Processing (QEP) & Cauchy-Fourier LCHS for dissipative "
                        "non-normal ODEs without history clocks; Babbush, Berry, Kothari, Somma & Wiebe [440] "
                        "exponentially faster coupled classical harmonic oscillators via incidence-matrix "
                        "Hamiltonian simulation [245]; Costa, Jordan & Ostrander [369] time-dependent wave "
                        "equation (exponential speedup in spatial dimension d); Childs & Liu [416] and Childs, "
                        "Liu & Ostrander [442] quantum spectral/Chebyshev PDE methods; Clader, Jacobs & Sprouse "
                        "[249] and Montanaro & Pallister [296] preconditioned finite-element elliptic/Helmholtz "
                        "solvers [412, 413, 414]; Arrazola et al. [415] CV PDEs; compressed free-fermion [513], "
                        "Gaussian bosonic [514], and shadow [512] dynamical systems; Quantum Time-Marching; and "
                        "Linden, Montanaro & Shao [446] heat-equation trace & quadratic-speedup bounds."
                    ),
                    key_references=(
                        "Berry (2014) Quantum algorithms for solving linear differential equations [156] (J. Phys. A 47:105301, arXiv:1010.2745) & Harrow, Hassidim & Lloyd (2009) [104] (PRL 103:150502)",
                        "Berry, Childs, Ostrander & Wang (2017) Quantum algorithm for linear differential equations with exponentially improved dependence on precision [410] (Commun. Math. Phys. 356(3):1057-1081, arXiv:1701.03684)",
                        "Low & Su (2026) Quantum eigenvalue processing [459] (SIAM J. Comput. 55(1):135-215, arXiv:2401.06240)",
                        "Babbush, Berry, Kothari, Somma & Wiebe (2024) Exponential quantum speedup in simulating coupled classical oscillators [440] (PRX 13:041041, arXiv:2303.13012)",
                        "Costa, Jordan & Ostrander (2019) Quantum Algorithm for Simulating the Wave Equation [369] (PRA 99(1):012323, arXiv:1711.05394) & Berry, Childs & Kothari (2015) [245] (FOCS 2015)",
                        "Childs & Liu (2020) Quantum spectral methods for differential equations [416] (Commun. Math. Phys. 375:1427-1457, arXiv:1901.00961) & Childs, Liu & Ostrander (2021) High-precision quantum algorithms for PDEs [442] (Quantum 5:574, arXiv:2002.07868)",
                        "Clader, Jacobs & Sprouse (2013) Preconditioned QLSA [249] (PRL 110:250504) & Montanaro & Pallister (2016) Quantum algorithms and the finite element method [296] (PRA 93:032324, arXiv:1512.05903)",
                        "Cao, Papageorgiou, Petras, Traub & Kais (2013) [412], Wang et al. (2020) [413], Scherer et al. (2017) [414], & Arrazola, Kalajdzievski, Weedbrook & Lloyd (2019) [415] (PRA 100:032306)",
                        "Linden, Montanaro & Shao (2022) Quantum vs. classical algorithms for solving the heat equation [446] (Commun. Math. Phys. 395:601, arXiv:2004.06516)",
                        "Somma, King, Kothari, O'Brien & Babbush (2025) Shadow Hamiltonian Simulation [512], Stroeks, Lenterman, Terhal & Herasymenko (2025) Free Fermion Problems [513], & Barthe, Cerezo, Sornborger, Larocca & Garcia-Martin (2025) Gaussian Bosonic Circuits [514]",
                    ),
                )
            elif slug == "solving_nonlinear_differential_equations":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given an N-dimensional polynomial/quadratic nonlinear differential equation "
                        "du/dt = F_0(t) + F_1 u + F_2(u x u) with initial state u(0), nonlinear PDE, "
                        "plasma kinetic Vlasov equation, or stochastic differential equation (SDE), "
                        "prepares |u(T)> proportional to u(T) on O(log N) qubits and estimates observables "
                        "<u(T)|M|u(T)>, bilinear overlaps <c, u(T)>, SDE/fluid Monte Carlo expectations, "
                        "and DQC1 Carleman traces with superpolynomial (and quadratic QAE) speedups: "
                        "Leyton & Osborne [411] forward-Euler multi-copy polynomial amplitude transformations "
                        "(exponential in T); Liu, Kolden, Krovi, Loureiro, Trivisa & Childs [426] + HHL [104] "
                        "Carleman linearization + Euler QLSA scaling as O(T^2) under dissipativity and "
                        "effective nonlinearity ratio R < 1 (with corrected PNAS theorem and norm-decay/blowup "
                        "unitarity diagnostics); Krovi [441] + BCOW [410] log-norm Carleman truncated-Taylor "
                        "QLSA achieving polylog(1/epsilon) precision on non-diagonalizable ODEs; Liu, An, "
                        "Fang, Wang, Low & Jordan [434] Carleman reaction-diffusion PDEs & energy estimation; "
                        "Lloyd et al. [427] O(T^2) Gross-Pitaevskii / nonlinear Schrodinger BBGKY mean-field "
                        "partial-trace solver; Engel, Smith & Parker [417] similarity-Hermitianized Vlasov-Poisson "
                        "plasma kinetic simulation; An et al. [443], Kaneko et al. [447], Rebentrost et al. [448], "
                        "and Bouland et al. [450] O(epsilon^{-1}) QAE [18] Multilevel Monte Carlo SDE solvers "
                        "in finance; Xu, Daley, Givi & Somma [444, 445] O(epsilon^{-1}) turbulent mixing & "
                        "reacting-flow PDF solvers; and Gonzalez-Conde, Rodriguez-Rozas, Solano & Sanz [449] "
                        "Black-Scholes PDE Garman imaginary-time Schrodinger evolution."
                    ),
                    key_references=(
                        "Leyton & Osborne (2008) Quantum algorithm to solve nonlinear differential equations [411] (arXiv:0812.4423)",
                        "Liu, Kolden, Krovi, Loureiro, Trivisa & Childs (2021) Efficient quantum algorithm for dissipative nonlinear differential equations [426] (PNAS 118(35):e2026805118, arXiv:2011.03185; Correction doi:10.1073/pnas.2615307123) & HHL (2009) [104]",
                        "Krovi (2023) Improved quantum algorithms for linear and nonlinear differential equations [441] (Quantum 7:913, arXiv:2202.01054) & Berry, Childs, Ostrander & Wang (2017) [410]",
                        "Liu, An, Fang, Wang, Low & Jordan (2023) Efficient quantum algorithm for nonlinear reaction-diffusion equations and energy estimation [434] (Commun. Math. Phys. 404(2):963-1020, arXiv:2205.01141)",
                        "Lloyd, De Palma, Gokler, Kiani, Liu, Marvian, Tennie & Palmer (2020) Quantum algorithm for nonlinear differential equations [427] (arXiv:2011.06571)",
                        "Engel, Smith & Parker (2019) Quantum Algorithm for the Vlasov Equation [417] (PRA 100(6):062315, arXiv:1907.09418)",
                        "An, Linden, Liu, Montanaro, Shao & Wang (2021) Quantum-accelerated multilevel Monte Carlo methods for SDEs in mathematical finance [443] (Quantum 5:481, arXiv:2012.06283) & Brassard, Hoyer, Mosca & Tapp (2002) [18]",
                        "Kaneko, Miyamoto, Takeda & Yoshino (2021) [447] (QIP 20:185, arXiv:2011.02165), Rebentrost, Gupt & Bromley (2018) [448] (PRA 98(2):022321, arXiv:1805.00109), & Bouland, van Dam, Joorati, Kerenidis & Prakash (2020) [450] (arXiv:2011.06492)",
                        "Xu, Daley, Givi & Somma (2018) Turbulent mixing simulation via a quantum algorithm [444] (AIAA J. 56(2):687-699) & Xu, Daley, Givi & Somma (2019) Reactant conversion rate in homogeneous turbulence [445] (Combust. Theory Model. 23(6):1090-1104)",
                        "Gonzalez-Conde, Rodriguez-Rozas, Solano & Sanz (2024) Efficient Hamiltonian simulation for solving option price dynamics [449] (Phys. Rev. Research 5:043220, arXiv:2101.04023)",
                    ),
                )
            elif slug == "estimating_determinants_and_other_spectral_sums":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Given sparse-oracle or block-encoding access to a 2^n x 2^n Hermitian (or rectangular / "
                        "nonsingular) matrix A with poly(n) nonzero entries per row, estimates spectral sums "
                        "Tr(f(A)) = sum_j f(lambda_j) — including log-determinants ln det(A) = Tr(ln A), "
                        "inverse traces Tr(A^{-1}), Von Neumann entropies -Tr(rho ln rho), Schatten p-norms "
                        "||A||_p, thermal partition traces Tr(exp(-beta A)), Kirchhoff spanning-tree counts "
                        "tau(G) = det(L_G(i|i)), and triangle counts Tr(A_G^3)/6 — with superpolynomial "
                        "quantum speedups over classical Omega(2^n) stochastic trace estimators: Giovannetti, "
                        "Lloyd & Maccone [528] maximally mixed QPE quantum spectral sampling running in "
                        "O(kappa s^2 Delta^2 / (|mu|^3 epsilon^3) log N); Luongo & Shao [527] QSVT [433] + "
                        "purified trace Quantum Amplitude Estimation [18] achieving O~(alpha kappa / epsilon) "
                        "for log-determinants, Schatten p-norms, Von Neumann entropy, and Kirchhoff graph "
                        "invariants; shifted Mercator power-series LCU [244]; Schwinger-Frullani proper-time "
                        "heat-kernel integrators [307, 459]; Jordan-Wielandt singular-value dilations [104]; "
                        "DQC1 purified spectral traces; and zero-Toffoli Walsh-Hadamard / QFT_N diagonalizers [297]."
                    ),
                    key_references=(
                        "Luongo & Shao (2026) Quantum algorithms for spectral sums [527] (Proc. AAAI 40(29):24178-24188, arXiv:2011.06475)",
                        "Giovannetti, Lloyd & Maccone (2025) A quantum algorithm for estimating the determinant [528] (arXiv:2504.11049)",
                        "Berry, Ahokas, Cleve & Sanders (2007) [12], Berry, Childs & Kothari (2015) [245], & Low & Chuang (2017/2019) [294, 382]",
                        "Gilyen, Su, Low & Wiebe (2019) Quantum Singular Value Transformation and Beyond [433] (STOC 2019, arXiv:1806.01838)",
                        "Brassard, Hoyer, Mosca & Tapp (2002) Quantum Amplitude Amplification and Estimation [18] (Contemp. Math. 305:53-74)",
                        "Childs, Kothari & Somma (2017) Chebyshev & Fourier Matrix Functions [263] & Berry, Childs, Cleve, Kothari & Somma (2015) [244]",
                        "Harrow, Hassidim & Lloyd (2009) Hermitian Jordan-Wielandt Dilation [104], Wan et al. (2018) [297], & Apers & de Wolf (2022) [566]",
                        "Chowdhury & Somma (2017) [307], Low & Su (2026) [459], Knill & Laflamme (1998) DQC1, & Cade & Montanaro (2018) Schatten Norms",
                    ),
                )
            elif slug == "optimization_by_decoded_quantum_interferometry":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Reduces combinatorial and algebraic optimization problems (Max-LINSAT, Max-XORSAT, and "
                        "Optimal Polynomial Intersection over finite fields F_p) to classical bounded-distance, "
                        "soft-decision, or Belief Propagation syndrome decoding of the dual code C^perp = ker(B^T) "
                        "via Quantum Fourier Transforms: Jordan, Shutty, Wootters, Zalcman, Schmidhuber, King, "
                        "Isakov, Khattar & Babbush [453] tridiagonal Krawtchouk/Jacobi semicircle law achieving "
                        "apparent exponential speedups on Reed-Solomon OPI and LDPC Belief Propagation advantage on "
                        "sparse Max-k-XORSAT; Chailloux & Tillich [534, 548, 549, 550, 551] soft-decision "
                        "Koetter-Vardy Reed-Solomon decoders & Quantum Decoding Problem reductions built on Regev "
                        "[78, 5]; Gu & Jordan [547] Hermitian curve Algebraic-Geometry codes (HOPI) reducing qubit "
                        "overhead; Parekh [545] MaxCut cycle-space classical solvability characterization; "
                        "Schmidhuber, Lu, Shutty, Jordan, Poremba & Quek [546] Hamiltonian DQI (HDQI) for Pauli "
                        "Gibbs/low-energy states; and Schmidhuber et al. [454] & Yamakawa-Zhandry [455] connections."
                    ),
                    key_references=(
                        "Jordan, Shutty, Wootters, Zalcman, Schmidhuber, King, Isakov & Babbush (2025) Optimization by Decoded Quantum Interferometry [453] (Nature 646:831-836, arXiv:2408.08292)",
                        "Chailloux & Tillich (2025) Quantum advantage from soft decoders [534] (STOC 2025:738-749, arXiv:2411.12553)",
                        "Gu & Jordan (2025) Algebraic Geometry Codes and Decoded Quantum Interferometry [547] (arXiv:2510.06603)",
                        "Parekh (2025) No Quantum Advantage in Decoded Quantum Interferometry for MaxCut [545] (arXiv:2509.19966)",
                        "Schmidhuber, Lu, Shutty, Jordan, Poremba & Quek (2025) Hamiltonian Decoded Quantum Interferometry [546] (arXiv:2510.07913)",
                        "Schmidhuber, O'Donnell, Kothari & Babbush (2025) Quartic quantum speedups for planted inference [454] (Phys. Rev. X 15:021077, arXiv:2406.19378) & Yamakawa & Zhandry (2024) [455] (JACM 71(3):1-50, arXiv:2204.02063)",
                        "Regev (2002) Quantum computation and lattice problems [78] (FOCS 2002, arXiv:cs/0304005) & Aharonov & Ta-Shma (2003) [5] (STOC 2003, arXiv:quant-ph/0301023)",
                        "Chailloux & Tillich (2024) [548] (TQC 2024, arXiv:2310.20651), Blanvillain, Chailloux & Tillich (2026) [549] (IEEE Trans. Inf. Theory 72(7):4980-4999, arXiv:2509.24796), Chailloux & Hermouet (2026) [550] (CRYPTO 2026, arXiv:2510.06097), & Buzet & Chailloux (2025) [551] (arXiv:2510.07298)",
                    ),
                )
            elif slug == "quantum_approximate_optimization":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Alternates cost phase-separator unitaries exp(-i gamma_l C) and non-commuting mixer "
                        "drivers exp(-i beta_l B) over p layers to approximate NP-hard combinatorial optimization "
                        "problems: Farhi, Goldstone & Gutmann [242] MaxCut & Jordan-Wigner ring-of-disagreements "
                        "(2p+1)/(2p+2) theorems; Farhi, Goldstone & Gutmann [243], Barak et al. [260] & Lin-Zhu "
                        "[300] bounded-occurrence Max-E3LIN2 parity-gadget QAOA; Wecker, Hastings & Troyer [301] "
                        "pre-annealed adiabatic parameter transfer; Farhi & Harrow [302] p=1 IQP sampling "
                        "intractability under PH non-collapse; Yang, Rahmani, Shabani, Neven & Chamon [314] "
                        "Pontryagin minimum-principle bang-bang optimality; Shaydulin et al. [451] quartic LABS "
                        "sidelobe QAOA + Grover Minimum Finding O(1.21^N) vs classical O(1.34^N) scaling advantage; "
                        "Boulebnane & Montanaro [476] random k-SAT Grover-QAOA O(2^{0.2890 n}) beating WalkSAT; "
                        "Basso et al. [452] & Farhi, Gutmann, Ranard & Villalonga [531] high-girth 3-regular MaxCut "
                        "& MIS tree-lightcone lower bounds; and Boulebnane et al. [532] infinite-size spin-boson "
                        "mapping of Sherrington-Kirkpatrick QAOA converging to the Parisi constant at p = O(1/eps^{1.13})."
                    ),
                    key_references=(
                        "Farhi, Goldstone & Gutmann (2014) A quantum approximate optimization algorithm [242] (arXiv:1411.4028)",
                        "Farhi, Goldstone & Gutmann (2014) A quantum approximate optimization algorithm applied to a bounded occurrence constraint problem [243] (arXiv:1412.6062)",
                        "Barak, Moitra, O'Donnell, Raghavendra, Regev, Steurer, Trevisan, Vijayaraghavan, Witmer & Wright (2015) Beating the random assignment on CSPs of bounded degree [260] (APPROX/RANDOM 2015, LIPIcs 40:110-123, arXiv:1505.03424)",
                        "Lin & Zhu (2016) Performance of QAOA on typical instances of CSPs with bounded degree [300] (arXiv:1601.01744) & Wecker, Hastings & Troyer (2016) Training a Quantum Optimizer [301] (Phys. Rev. A 94:022309, arXiv:1605.05370)",
                        "Farhi & Harrow (2016) Quantum supremacy through the quantum approximate optimization algorithm [302] (arXiv:1602.07674) & Yang, Rahmani, Shabani, Neven & Chamon (2017) Pontryagin's Minimum Principle [314] (Phys. Rev. X 7:021027, arXiv:1607.06473)",
                        "Shaydulin et al. (2024) Evidence of scaling advantage for QAOA on a classically intractable problem (LABS) [451] (Science Advances 10(22):eadm6761) & Brassard, Hoyer, Mosca & Tapp (2002) [18]",
                        "Basso, Farhi, Marwaha, Villalonga & Zhou (2022) QAOA at high depth for MaxCut on large-girth regular graphs and the SK model [452] (TQC 2022, 7:1-7:21, arXiv:2110.14206) & Boulebnane & Montanaro (2024) Solving boolean satisfiability problems with QAOA [476] (PRX Quantum 5(3):030348, arXiv:2208.06909)",
                        "Farhi, Gutmann, Ranard & Villalonga (2025) Lower bounding the MaxCut of high girth 3-regular graphs using the QAOA [531] (arXiv:2503.12789) & Boulebnane, Khan, Liu, Larson, Herman, Shaydulin & Pistoia (2026) Spin-Boson Mapping of the QAOA [532] (Phys. Rev. Lett. 136:240601, arXiv:2505.07929)",
                    ),
                )
            elif slug == "adiabatic_algorithms":
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    implemented_languages=("qiskit", "cirq", "pennylane", "qrisp"),
                    summary=(
                        "Prepares ground states of problem Hamiltonians H_P via continuous or discretized adiabatic "
                        "evolution H(s) = (1-u(s)) H_0 + u(s) H_P: Farhi, Goldstone, Gutmann & Sipser [96, 186], "
                        "Finnila et al. [199], Kadowaki & Nishimori [509] & Morita-Nishimori [198] stoquastic AQC & "
                        "quantum annealing; Jansen, Ruskai & Seiler [185] O(1/gamma^3) adiabatic theorem & Elgart-"
                        "Hagedorn [247] O~(1/gamma^2) smooth boundary-vanishing switching; Aharonov et al. [97] "
                        "BQP-complete Feynman-clock circuit-to-Hamiltonian equivalence; Bravyi, DiVincenzo, Oliveira & "
                        "Terhal [183] & Hastings [429] stoquastic complexity vs superpolynomial stoquastic power; "
                        "Altshuler, Krovi & Roland [179], Reichardt [180], Farhi et al. [181, 182, 187, 188, 189, 191], "
                        "van Dam, Mosca & Vazirani [190], Ioannou-Mosca [225] & Yan-Sinitsyn [508] spike tunneling, "
                        "Anderson localization, non-stoquastic +XX catalysts & quench excitations; Roland & Cerf [98] "
                        "O(sqrt(N)) local adiabatic search; Somma & Boixo [184] & Szegedy [85] sqrt(gamma) spectral gap "
                        "amplification; Leng, Hickman, Li & Wu [529] & Leng, Zheng & Wu [530] split-operator Quantum "
                        "Hamiltonian Descent (QHD) solving 2^d-well nonconvex optimization in O~(d^3) queries; Costa et "
                        "al. [494] & An-Lin [517] O(kappa log(1/eps)) discrete-adiabatic linear solvers; Garnerone, "
                        "Zanardi & Lidar [176] adiabatic PageRank; Pudenz-Lidar [192] & Neven et al. [195] QBoost ML; "
                        "Gaitan-Clark [193, 194] Ramsey/Graph Isomorphism; and Suksmono-Minato [406] Hadamard search."
                    ),
                    key_references=(
                        "Farhi, Goldstone, Gutmann & Sipser (2000) Quantum Computation by Adiabatic Evolution [96] (arXiv:quant-ph/0001106) & Farhi, Goldstone, Gutmann, Lapan, Lundgren & Preda (2001) [186] (Science 292:472-475, arXiv:quant-ph/0104129)",
                        "Finnila, Gomez, Sebenik, Stenson & Doll (1994) Quantum annealing [199] (Chem. Phys. Lett. 219:343-348), Kadowaki & Nishimori (1998) [509] (Phys. Rev. E 58:5355, arXiv:cond-mat/9804280) & Morita & Nishimori (2008) [198] (J. Math. Phys. 49:125210)",
                        "Jansen, Ruskai & Seiler (2007) Bounds for the adiabatic approximation [185] (J. Math. Phys. 48:102111, arXiv:quant-ph/0603175) & Elgart & Hagedorn (2012) A note on the switching adiabatic theorem [247] (J. Math. Phys. 53:102202, arXiv:1204.2318)",
                        "Aharonov, van Dam, Kempe, Landau, Lloyd & Regev (2007) Adiabatic Quantum Computation is Equivalent to Standard Quantum Computation [97] (SIAM J. Comput. 37:166-194, arXiv:quant-ph/0405098)",
                        "Bravyi, DiVincenzo, Oliveira & Terhal (2008) The Complexity of Stoquastic Local Hamiltonian Problems [183] (QIC 8:361-385, arXiv:quant-ph/0606140) & Hastings (2021) The Power of Adiabatic Quantum Computation with No Sign Problem [429] (Quantum 5:597, arXiv:2005.03791)",
                        "Roland & Cerf (2002) Quantum search by local adiabatic evolution [98] (Phys. Rev. A 65:042308, arXiv:quant-ph/0107015) & van Dam, Mosca & Vazirani (2001) How Powerful is Adiabatic Quantum Computation? [190] (FOCS 2001:279-287, arXiv:quant-ph/0206003)",
                        "Somma & Boixo (2013) Spectral Gap Amplification [184] (SIAM J. Comput. 42:593-610, arXiv:1110.2494) & Szegedy (2004) Quantum speed-up of Markov chain based algorithms [85] (FOCS 2004:32)",
                        "Leng, Hickman, Li & Wu (2023) Quantum Hamiltonian Descent [529] (arXiv:2303.01471) & Leng, Zheng & Wu (2023) A quantum-classical performance separation in nonconvex optimization [530] (arXiv:2311.00811)",
                        "Costa, An, Sanders, Su, Babbush & Berry (2022) Optimal Scaling Quantum Linear-Systems Solver via Discrete Adiabatic Theorem [494] (PRX Quantum 3:040303, arXiv:2111.08152), An & Lin (2022) [517] (ACM TQC 3(2):1-28, arXiv:1909.05500) & Garnerone, Zanardi & Lidar (2012) Adiabatic Quantum Algorithm for Search Engine Ranking [176] (Phys. Rev. Lett. 108:230506)",
                        "Altshuler, Krovi & Roland (2010) [179] (PNAS 107:12446, arXiv:0912.0746), Reichardt (2004) [180] (STOC 2004:502-510), Farhi et al. [181] (arXiv:quant-ph/0201031), [182] (arXiv:0909.4766), [187] (arXiv:quant-ph/0512159), [188] (arXiv:1010.0009), [189] (arXiv:quant-ph/0208135), [191] (Phys. Rev. A 86:052334, arXiv:1208.3757), Ioannou & Mosca (2008) [225] (arXiv:quant-ph/0702241) & Yan & Sinitsyn (2022) [508] (Nat. Commun. 13:2212)",
                        "Pudenz & Lidar (2013) Quantum adiabatic machine learning [192] (QIP 12:2027, arXiv:1109.0325), Neven, Denchev, Rose & Macready (2008) QBoost [195] (arXiv:0811.0416), Gaitan & Clark (2012, 2014) [193, 194] (Phys. Rev. Lett. 108:010501; Phys. Rev. A 89:022342) & Suksmono & Minato (2019) [406] (Sci. Rep. 9:14380, arXiv:1902.07890)",
                    ),
                )
            else:
                cls._entries[slug] = ZooAlgorithmEntry(
                    slug=slug,
                    title=title,
                    category=cat,
                    speedup=speedup,
                    module_namespace=_CATEGORY_TO_NAMESPACE[cat],
                    summary=f"Quantum Algorithm Zoo entry under '{cat}'. Ready for subroutine implementation.",
                )

    @classmethod
    def resolve_slug(cls, name_or_slug: str) -> str:
        cls._bootstrap_catalog()
        s = slugify_algorithm(name_or_slug)
        return cls._aliases.get(s, s)

    @classmethod
    def register_subroutine(cls, slug: str, subroutine_cls: type[QuantumSubroutine]) -> None:
        cls._bootstrap_catalog()
        canonical = cls.resolve_slug(slug)
        cls._subroutine_classes[canonical] = subroutine_cls

    @classmethod
    def get_entry(cls, name_or_slug: str) -> ZooAlgorithmEntry:
        cls._bootstrap_catalog()
        canonical = cls.resolve_slug(name_or_slug)
        if canonical not in cls._entries:
            raise KeyError(
                f"Unknown Quantum Algorithm Zoo entry '{name_or_slug}' (resolved: '{canonical}')."
            )
        return cls._entries[canonical]

    @classmethod
    def list_entries(
        cls,
        *,
        category: str | None = None,
        implemented_only: bool = False,
    ) -> list[ZooAlgorithmEntry]:
        cls._bootstrap_catalog()
        items = list(cls._entries.values())
        if category:
            cat_l = category.lower()
            items = [e for e in items if cat_l in e.category.lower()]
        if implemented_only:
            import tqg.algorithms.algebraic_number_theoretic.class_group  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.discrete_log  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.factoring  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.gauss_sums  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.group_representations  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.pells_equation  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.principal_ideal  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.structured_lattices  # noqa: F401
            import tqg.algorithms.algebraic_number_theoretic.unit_group  # noqa: F401
            import tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states  # noqa: F401
            import tqg.algorithms.approximation_simulation.hamiltonian_simulation  # noqa: F401
            import tqg.algorithms.approximation_simulation.knot_invariants  # noqa: F401
            import tqg.algorithms.approximation_simulation.matrix_powers  # noqa: F401
            import tqg.algorithms.approximation_simulation.partition_functions  # noqa: F401
            import tqg.algorithms.approximation_simulation.probabilistic_sampling  # noqa: F401
            import tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations  # noqa: F401
            import tqg.algorithms.approximation_simulation.string_rewriting  # noqa: F401
            import tqg.algorithms.approximation_simulation.three_manifold_invariants  # noqa: F401
            import tqg.algorithms.approximation_simulation.weight_enumerators  # noqa: F401
            import tqg.algorithms.approximation_simulation.zeta_functions  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.lattice_filtering  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.linear_differential_equations  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.linear_systems  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization  # noqa: F401
            import tqg.algorithms.optimization_numerics_ml.spectral_sums  # noqa: F401
            import tqg.algorithms.oracular.electrical_resistance  # noqa: F401

            items = [e for e in items if e.slug in cls._subroutine_classes]
        return items

    @classmethod
    def load_subroutine(
        cls,
        name_or_slug: str | None = None,
        config: TQGConfig | None = None,
    ) -> QuantumSubroutine:
        # Ensure built-in algorithms are imported and registered
        import tqg.algorithms.algebraic_number_theoretic.class_group  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.discrete_log  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.factoring  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.gauss_sums  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.group_representations  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.pells_equation  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.principal_ideal  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.structured_lattices  # noqa: F401
        import tqg.algorithms.algebraic_number_theoretic.unit_group  # noqa: F401
        import tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states  # noqa: F401
        import tqg.algorithms.approximation_simulation.hamiltonian_simulation  # noqa: F401
        import tqg.algorithms.approximation_simulation.knot_invariants  # noqa: F401
        import tqg.algorithms.approximation_simulation.matrix_powers  # noqa: F401
        import tqg.algorithms.approximation_simulation.partition_functions  # noqa: F401
        import tqg.algorithms.approximation_simulation.probabilistic_sampling  # noqa: F401
        import tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations  # noqa: F401
        import tqg.algorithms.approximation_simulation.string_rewriting  # noqa: F401
        import tqg.algorithms.approximation_simulation.three_manifold_invariants  # noqa: F401
        import tqg.algorithms.approximation_simulation.weight_enumerators  # noqa: F401
        import tqg.algorithms.approximation_simulation.zeta_functions  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.lattice_filtering  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.linear_differential_equations  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.linear_systems  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.adiabatic_algorithms  # noqa: F401
        import tqg.algorithms.optimization_numerics_ml.spectral_sums  # noqa: F401
        import tqg.algorithms.oracular.electrical_resistance  # noqa: F401

        cls._bootstrap_catalog()
        target = name_or_slug or (config.algorithm if config else "simulating_quantum_hamiltonian_dynamics")
        canonical = cls.resolve_slug(target)
        if canonical not in cls._subroutine_classes:
            entry = cls._entries.get(canonical)
            if entry is not None:
                raise NotImplementedError(
                    f"Algorithm '{entry.title}' ({canonical}) is registered in TQG's Quantum Algorithm Zoo "
                    f"catalog ({entry.category}), with implementation planned in {entry.module_namespace}."
                )
            raise KeyError(f"Unknown algorithm '{target}'.")
        sub_cls = cls._subroutine_classes[canonical]
        return sub_cls(config=config)
