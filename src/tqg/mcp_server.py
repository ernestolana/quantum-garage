"""Model Context Protocol (MCP) Server for The Quantum Garage (`tqg-mcp`).

Exposes TQG's 85-algorithm Quantum Algorithm Zoo catalog, spectral & thermodynamic
Hamiltonian analysis, cross-language subroutine compilation (OpenQASM 2/3 & LLVM QIR),
Simulating Quantum Hamiltonian Dynamics, Preparing Eigenstates and Thermal States,
Quantum Chaos and Dynamical Correlations (OTOCs, Loschmidt echoes, multi-time correlators,
LDOS, and 1D Haar brickwork window propagation), Knot Invariants (Jones, Kauffman bracket,
HOMFLY-PT, planar Tutte/Potts, Quantum Doubles, and Khovanov Homology), Three-Manifold
Invariants (Turaev-Viro, Witten-Reshetikhin-Turaev, Heegaard splittings, Kirby surgery,
DQC1 mapping tori, Dijkgraaf-Witten gauge theory, and 3-manifold Hodge cohomology), Partition
Functions (Quantum Gibbs, BQP-complete complex Ising/IQP & cluster spin models, Q-state
Potts/Tutte, Szegedy quantum-walk MCMC, Chebyshev QAE, Arad-Landau tensor-network contraction,
cyclotomic Gauss-sum Potts, and QWGTs), Weight Enumerators (BQP-complete & DQC1 Knill-Laflamme
QWGTs, MacWilliams dual Fourier transforms, cyclotomic cyclic Gauss sums, graph cycle-Ising
dualities, QAE / Hamming-weight QPE, and Shor-Laflamme & Rains Shadow quantum weight enumerators),
Matrix Powers (PromiseBQP-complete Janzing-Wocjan sparse matrix elements, O(sqrt(m)) Chebyshev-GQSP
walks, random-walk mixing differences, DQC1 Schatten traces, and Jordan-Wielandt SVD powers),
fault-tolerant logical/physical resource estimation,
Pareto benchmarking, and SVG cards over standard MCP JSON-RPC 2.0 (`stdio` and Streamable
`http`), plus an optional `FastMCP` adapter when `mcp` is installed.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, BinaryIO

import tqg
from tqg.algorithms.approximation_simulation.eigenstates_and_thermal_states.spec import (
    analyze_spectrum_and_thermodynamics,
    estimate_adiabatic_steps,
    estimate_gibbs_bessel_degree,
    estimate_oft_gibbs_steps,
    estimate_qpe_ancillas,
    estimate_qsvt_filter_degree,
)
from tqg.algorithms.approximation_simulation.hamiltonian_simulation.spec import (
    estimate_jacobi_anger_degree,
    estimate_qdrift_samples,
    estimate_taylor_order,
    estimate_trotter_steps,
)
from tqg.algorithms.approximation_simulation.knot_invariants.spec import (
    analyze_knot_invariants,
)
from tqg.algorithms.approximation_simulation.three_manifold_invariants.spec import (
    analyze_three_manifold,
)
from tqg.algorithms.approximation_simulation.partition_functions.spec import (
    analyze_partition_function,
)
from tqg.algorithms.approximation_simulation.weight_enumerators.spec import (
    analyze_weight_enumerator,
)
from tqg.algorithms.approximation_simulation.matrix_powers.spec import (
    analyze_matrix_powers,
)
from tqg.algorithms.approximation_simulation.string_rewriting.spec import (
    analyze_string_rewriting,
)
from tqg.algorithms.approximation_simulation.probabilistic_sampling.spec import (
    analyze_probabilistic_sampling,
)
from tqg.algorithms.approximation_simulation.zeta_functions.spec import (
    analyze_zeta_function,
)
from tqg.algorithms.algebraic_number_theoretic.group_representations.spec import (
    analyze_group_representation,
)
from tqg.algorithms.optimization_numerics_ml.lattice_filtering.spec import (
    analyze_lattice_filtering,
)
from tqg.algorithms.oracular.electrical_resistance.spec import (
    analyze_electrical_resistance,
)
from tqg.algorithms.algebraic_number_theoretic.discrete_log.spec import (
    analyze_discrete_log,
)
from tqg.algorithms.algebraic_number_theoretic.factoring.spec import (
    analyze_factoring,
)
from tqg.algorithms.algebraic_number_theoretic.pells_equation.spec import (
    analyze_pells_equation,
)
from tqg.algorithms.algebraic_number_theoretic.principal_ideal.spec import (
    analyze_principal_ideal,
)
from tqg.algorithms.algebraic_number_theoretic.unit_group.spec import (
    analyze_unit_group,
)
from tqg.algorithms.algebraic_number_theoretic.class_group.spec import (
    analyze_class_group,
)
from tqg.algorithms.algebraic_number_theoretic.gauss_sums.spec import (
    analyze_gauss_sums,
)
from tqg.algorithms.algebraic_number_theoretic.structured_lattices.spec import (
    analyze_structured_lattices,
)
from tqg.algorithms.optimization_numerics_ml.linear_systems.spec import (
    analyze_linear_systems,
)
from tqg.algorithms.optimization_numerics_ml.linear_differential_equations.spec import (
    analyze_linear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.nonlinear_differential_equations.spec import (
    analyze_nonlinear_differential_equations,
)
from tqg.algorithms.optimization_numerics_ml.decoded_quantum_interferometry.spec import (
    analyze_decoded_quantum_interferometry,
)
from tqg.algorithms.optimization_numerics_ml.quantum_approximate_optimization.spec import (
    analyze_quantum_approximate_optimization,
)
from tqg.algorithms.optimization_numerics_ml.spectral_sums.spec import (
    analyze_spectral_sums,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.common import (
    estimate_1d_brickwork_otoc_classical,
)
from tqg.algorithms.approximation_simulation.quantum_chaos_and_dynamical_correlations.spec import (
    analyze_quantum_chaos_and_correlations,
    estimate_dqc1_shot_complexity,
    estimate_otoc_evolution_steps,
)
from tqg.core.operators import PauliHamiltonian
from tqg.languages.base import LanguageRegistry
from tqg.zoo.catalog import ZooRegistry

MCP_PROTOCOL_VERSION = "2024-11-05"

_FALLBACK_MANUALS: dict[str, str] = {
    "tqg://manuals/cirq": "# TQG Cirq Manual\nUse `sub.to_cirq_circuit()` or `sub.to_cirq_gate()` on `CompiledSubroutine`.",
    "tqg://manuals/qiskit": "# TQG Qiskit Manual\nUse `sub.to_qiskit_circuit()` or `sub.compose_into(qc)` on `CompiledSubroutine`.",
    "tqg://manuals/eigenstates_and_thermal_states": (
        "# Preparing Eigenstates and Thermal States Manual\n"
        "Use `tqg.prepare_eigenstate(...)`, `tqg.prepare_thermal_state(...)`, "
        "`tqg.build_eigenstate_subroutine(...)`, and `tqg.build_thermal_state_subroutine(...)`."
    ),
    "tqg://manuals/quantum_chaos_and_dynamical_correlations": (
        "# Quantum Chaos and Dynamical Correlations Manual\n"
        "Use `tqg.estimate_otoc(...)`, `tqg.estimate_loschmidt_echo(...)`, "
        "`tqg.estimate_dynamical_correlator(...)`, `tqg.build_quantum_chaos_subroutine(...)`, "
        "and `tqg.analyze_quantum_chaos_and_correlations(...)`."
    ),
    "tqg://manuals/knot_invariants": (
        "# Knot Invariants & Khovanov Homology Manual\n"
        "Use `tqg.estimate_jones_polynomial(...)`, `tqg.estimate_knot_invariant(...)`, "
        "`tqg.estimate_khovanov_betti(...)`, `tqg.build_knot_invariant_subroutine(...)`, "
        "and `tqg.analyze_knot_invariants(...)`."
    ),
    "tqg://manuals/three_manifold_invariants": (
        "# Three-Manifold Invariants Manual\n"
        "Use `tqg.estimate_turaev_viro_invariant(...)`, `tqg.estimate_wrt_invariant(...)`, "
        "`tqg.estimate_three_manifold_invariant(...)`, `tqg.estimate_manifold_betti(...)`, "
        "`tqg.build_three_manifold_subroutine(...)`, and `tqg.analyze_three_manifold(...)`."
    ),
    "tqg://manuals/partition_functions": (
        "# Partition Functions Manual\n"
        "Use `tqg.estimate_partition_function(...)`, `tqg.estimate_ising_partition_function(...)`, "
        "`tqg.estimate_potts_partition_function(...)`, `tqg.estimate_free_energy(...)`, "
        "`tqg.build_partition_function_subroutine(...)`, and `tqg.analyze_partition_function(...)`."
    ),
    "tqg://manuals/weight_enumerators": (
        "# Weight Enumerators Manual\n"
        "Use `tqg.estimate_weight_enumerator(...)`, `tqg.estimate_qwgt(...)`, "
        "`tqg.estimate_quantum_weight_enumerator(...)`, `tqg.build_weight_enumerator_subroutine(...)`, "
        "and `tqg.analyze_weight_enumerator(...)`."
    ),
    "tqg://manuals/matrix_powers": (
        "# Matrix Powers Manual\n"
        "Use `tqg.estimate_matrix_power(...)`, `tqg.estimate_matrix_power_element(...)`, "
        "`tqg.estimate_matrix_power_trace(...)`, `tqg.apply_matrix_power(...)`, "
        "`tqg.build_matrix_powers_subroutine(...)`, and `tqg.analyze_matrix_powers(...)`."
    ),
    "tqg://manuals/string_rewriting": (
        "# String Rewriting Manual\n"
        "Use `tqg.estimate_string_rewriting(...)`, `tqg.estimate_rewriting_path_difference(...)`, "
        "`tqg.estimate_grammar_derivations(...)`, `tqg.build_string_rewriting_subroutine(...)`, "
        "and `tqg.analyze_string_rewriting(...)`."
    ),
    "tqg://manuals/probabilistic_sampling": (
        "# Probabilistic Sampling Manual\n"
        "Use `tqg.estimate_probabilistic_sampling(...)`, `tqg.estimate_iqp_sampling(...)`, "
        "`tqg.estimate_boson_sampling(...)`, `tqg.estimate_log_concave_sampling(...)`, "
        "`tqg.build_probabilistic_sampling_subroutine(...)`, and `tqg.analyze_probabilistic_sampling(...)`."
    ),
    "tqg://manuals/zeta_functions": (
        "# Zeta Functions Manual\n"
        "Use `tqg.estimate_zeta_function(...)`, `tqg.estimate_curve_zeta(...)`, "
        "`tqg.estimate_fermat_zeta(...)`, `tqg.estimate_riemann_zeta(...)`, "
        "`tqg.build_zeta_function_subroutine(...)`, and `tqg.analyze_zeta_function(...)`."
    ),
    "tqg://manuals/group_representations": (
        "# Matrix Elements and Multiplicity Coefficients of Group Representations Manual\n"
        "Use `tqg.estimate_group_representation(...)`, `tqg.estimate_irrep_matrix_element(...)`, "
        "`tqg.estimate_kronecker_coefficient(...)`, `tqg.estimate_multiplicity_coefficient(...)`, "
        "`tqg.build_group_representation_subroutine(...)`, and `tqg.analyze_group_representation(...)`."
    ),
    "tqg://manuals/lattice_filtering": (
        "# Lattice Problems by Filtering Manual\n"
        "Use `tqg.estimate_lattice_filtering(...)`, `tqg.estimate_slwe_filtering(...)`, "
        "`tqg.estimate_sis_infty_filtering(...)`, `tqg.estimate_bdd_coset_overlap(...)`, "
        "`tqg.build_lattice_filtering_subroutine(...)`, and `tqg.analyze_lattice_filtering(...)`."
    ),
    "tqg://manuals/electrical_resistance": (
        "# Electrical Resistance Manual\n"
        "Use `tqg.estimate_electrical_resistance(...)`, `tqg.estimate_effective_resistance(...)`, "
        "`tqg.estimate_node_voltage(...)`, `tqg.estimate_edge_current(...)`, "
        "`tqg.build_electrical_resistance_subroutine(...)`, and `tqg.analyze_electrical_resistance(...)`."
    ),
    "tqg://manuals/discrete_log": (
        "# Discrete-log Manual\n"
        "Use `tqg.estimate_discrete_log(...)`, `tqg.estimate_elliptic_curve_dlp(...)`, "
        "`tqg.estimate_short_discrete_log(...)`, `tqg.estimate_semigroup_dlp(...)`, "
        "`tqg.build_discrete_log_subroutine(...)`, and `tqg.analyze_discrete_log(...)`."
    ),
    "tqg://manuals/factoring": (
        "# Factoring Manual\n"
        "Use `tqg.estimate_factoring(...)`, `tqg.estimate_rsa_factoring(...)`, "
        "`tqg.estimate_safe_semiprime_factoring(...)`, `tqg.estimate_regev_factoring(...)`, "
        "`tqg.estimate_ecm_factoring(...)`, `tqg.build_factoring_subroutine(...)`, and `tqg.analyze_factoring(...)`."
    ),
    "tqg://manuals/pells_equation": (
        "# Pell's Equation Manual\n"
        "Use `tqg.estimate_pells_equation(...)`, `tqg.estimate_negative_pell(...)`, "
        "`tqg.estimate_principal_ideal_distance(...)`, `tqg.estimate_pell_factoring(...)`, "
        "`tqg.build_pells_equation_subroutine(...)`, and `tqg.analyze_pells_equation(...)`."
    ),
    "tqg://manuals/principal_ideal": (
        "# Principal Ideal Manual\n"
        "Use `tqg.estimate_principal_ideal(...)`, `tqg.estimate_principal_ideal_generator(...)`, "
        "`tqg.estimate_arbitrary_degree_pip(...)`, `tqg.estimate_cyclotomic_short_generator(...)`, "
        "`tqg.estimate_pip_factoring(...)`, `tqg.build_principal_ideal_subroutine(...)`, "
        "and `tqg.analyze_principal_ideal(...)`."
    ),
    "tqg://manuals/unit_group": (
        "# Unit Group Manual\n"
        "Use `tqg.estimate_unit_group(...)`, `tqg.estimate_real_quadratic_unit_group(...)`, "
        "`tqg.estimate_cubic_unit_group(...)`, `tqg.estimate_arbitrary_degree_unit_group(...)`, "
        "`tqg.estimate_cyclotomic_unit_group(...)`, `tqg.estimate_torsion_unit_group(...)`, "
        "`tqg.build_unit_group_subroutine(...)`, and `tqg.analyze_unit_group(...)`."
    ),
    "tqg://manuals/class_group": (
        "# Class Group Manual\n"
        "Use `tqg.estimate_class_group(...)`, `tqg.estimate_imaginary_quadratic_class_group(...)`, "
        "`tqg.estimate_noncyclic_class_group(...)`, `tqg.estimate_arbitrary_degree_class_group(...)`, "
        "`tqg.build_class_group_subroutine(...)`, and `tqg.analyze_class_group(...)`."
    ),
    "tqg://manuals/gauss_sums": (
        "# Gauss Sums Manual\n"
        "Use `tqg.estimate_gauss_sums(...)`, `tqg.estimate_finite_ring_gauss_sum(...)`, "
        "`tqg.estimate_dlp_via_gauss_sums(...)`, `tqg.estimate_modular_factorial_gauss(...)`, "
        "`tqg.build_gauss_sums_subroutine(...)`, and `tqg.analyze_gauss_sums(...)`."
    ),
    "tqg://manuals/structured_lattices": (
        "# Algebraically Structured Lattice Problems Manual\n"
        "Use `tqg.estimate_structured_lattices(...)`, `tqg.estimate_cyclotomic_short_generator_svp(...)`, "
        "`tqg.estimate_stickelberger_ideal_svp(...)`, `tqg.estimate_phs_number_field_ideal_svp(...)`, "
        "`tqg.estimate_module_lattice_svp(...)`, `tqg.build_structured_lattices_subroutine(...)`, "
        "and `tqg.analyze_structured_lattices(...)`."
    ),
    "tqg://manuals/linear_systems": (
        "# Linear Systems Manual\n"
        "Use `tqg.estimate_linear_systems(...)`, `tqg.estimate_moore_penrose_least_squares(...)`, "
        "`tqg.estimate_bilinear_linear_overlap(...)`, `tqg.estimate_preconditioned_linear_system(...)`, "
        "`tqg.estimate_dqc1_resolvent_trace(...)`, `tqg.build_linear_systems_subroutine(...)`, "
        "and `tqg.analyze_linear_systems(...)`."
    ),
    "tqg://manuals/linear_differential_equations": (
        "# Solving Linear Differential Equations Manual\n"
        "Use `tqg.estimate_linear_differential_equations(...)`, `tqg.estimate_coupled_harmonic_oscillators(...)`, "
        "`tqg.estimate_hyperbolic_wave_equation(...)`, `tqg.estimate_preconditioned_fem_pde(...)`, "
        "`tqg.estimate_dqc1_ode_propagator_trace(...)`, `tqg.build_linear_differential_equations_subroutine(...)`, "
        "and `tqg.analyze_linear_differential_equations(...)`."
    ),
    "tqg://manuals/nonlinear_differential_equations": (
        "# Solving Nonlinear Differential Equations Manual\n"
        "Use `tqg.estimate_nonlinear_differential_equations(...)`, `tqg.estimate_nonlinear_schrodinger_mean_field(...)`, "
        "`tqg.estimate_vlasov_plasma_equation(...)`, `tqg.estimate_stochastic_sde_mlmc(...)`, "
        "`tqg.estimate_black_scholes_ite(...)`, `tqg.build_nonlinear_differential_equations_subroutine(...)`, "
        "and `tqg.analyze_nonlinear_differential_equations(...)`."
    ),
    "tqg://manuals/spectral_sums": (
        "# Estimating Determinants and Other Spectral Sums Manual\n"
        "Use `tqg.estimate_spectral_sums(...)`, `tqg.estimate_log_determinant(...)`, "
        "`tqg.estimate_trace_inverse(...)`, `tqg.estimate_von_neumann_entropy(...)`, "
        "`tqg.estimate_schatten_spectral_sum(...)`, `tqg.estimate_spanning_tree_count(...)`, "
        "`tqg.build_spectral_sums_subroutine(...)`, and `tqg.analyze_spectral_sums(...)`."
    ),
    "tqg://manuals/decoded_quantum_interferometry": (
        "# Optimization by Decoded Quantum Interferometry Manual\n"
        "Use `tqg.estimate_decoded_quantum_interferometry(...)`, `tqg.solve_dqi_max_xorsat(...)`, "
        "`tqg.estimate_dqi_polynomial_intersection(...)`, `tqg.estimate_dqi_soft_decoded_opi(...)`, "
        "`tqg.estimate_hamiltonian_dqi_gibbs(...)`, `tqg.build_decoded_quantum_interferometry_subroutine(...)`, "
        "and `tqg.analyze_decoded_quantum_interferometry(...)`."
    ),
    "tqg://manuals/quantum_approximate_optimization": (
        "# Quantum Approximate Optimization Manual\n"
        "Use `tqg.estimate_quantum_approximate_optimization(...)`, `tqg.solve_qaoa_maxcut(...)`, "
        "`tqg.solve_qaoa_max_e3lin2(...)`, `tqg.solve_qaoa_labs(...)`, `tqg.solve_qaoa_boolean_ksat(...)`, "
        "`tqg.solve_qaoa_high_girth_maxcut(...)`, `tqg.solve_qaoa_sherrington_kirkpatrick(...)`, "
        "`tqg.build_quantum_approximate_optimization_subroutine(...)`, and "
        "`tqg.analyze_quantum_approximate_optimization(...)`."
    ),
}


def _instructions_to_ir(
    inst_dicts: list[dict[str, Any]],
    num_qubits: int,
    *,
    name: str = "mcp_circuit",
) -> Any:
    from tqg.core.ir import QuantumInstruction, QuantumIRCircuit

    insts = [
        QuantumInstruction(
            name=str(d["name"]).lower(),
            qubits=tuple(int(q) for q in d["qubits"]),
            params=tuple(float(p) for p in d.get("params", ())),
            clbits=tuple(int(c) for c in d.get("clbits", ())),
        )
        for d in inst_dicts
    ]
    return QuantumIRCircuit(num_qubits=int(num_qubits), instructions=insts, name=name)


def _resolve_mcp_ir(
    args: dict[str, Any],
    *,
    default_qubits: int = 4,
    entangling_default: bool = False,
) -> Any:
    from tqg.bridges.cross_language import openqasm_to_ir
    from tqg.core.ir import QuantumInstruction, QuantumIRCircuit

    if args.get("qasm"):
        return openqasm_to_ir(str(args["qasm"]), name="mcp_qasm")
    if args.get("instructions"):
        return _instructions_to_ir(args["instructions"], int(args.get("num_qubits", default_qubits)))
    if args.get("config"):
        return tqg.compile_subroutine(args["config"]).ir

    n = max(1, int(args.get("num_qubits", default_qubits)))
    if entangling_default:
        insts = [QuantumInstruction("h", (0,))] + [QuantumInstruction("cx", (i, i + 1)) for i in range(n - 1)]
        if n >= 2:
            insts.append(QuantumInstruction("rz", (n - 1,), (0.35,)))
    else:
        # Default circuit with reducible T+T and self-inverse gates
        insts = [QuantumInstruction("h", (0,))]
        for i in range(n - 1):
            insts.append(QuantumInstruction("cx", (i, i + 1)))
        insts.extend([QuantumInstruction("t", (n - 1,)), QuantumInstruction("t", (n - 1,))])
    return QuantumIRCircuit(num_qubits=n, instructions=insts, name="mcp_default_circuit")


class TQGToolServer:
    """Self-contained MCP protocol handler & Python dispatcher for The Quantum Garage."""

    server_name = "the-quantum-garage"
    server_version = tqg.__version__

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "list_zoo_algorithms",
                "description": "List algorithms from the 85-entry Quantum Algorithm Zoo catalog in TQG.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "description": "Optional category filter substring (e.g., 'Simulation', 'Oracular').",
                        },
                        "implemented_only": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, return only algorithms with active subroutine engines.",
                        },
                    },
                },
            },
            {
                "name": "get_algorithm_info",
                "description": "Retrieve detailed metadata, speedup class, languages, and Zoo references for an algorithm.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "algorithm": {
                            "type": "string",
                            "description": (
                                "Algorithm title, slug, or alias (e.g., 'simulating_quantum_hamiltonian_dynamics', "
                                "'preparing_eigenstates_and_thermal_states', 'thermal_state_preparation')."
                            ),
                        }
                    },
                    "required": ["algorithm"],
                },
            },
            {
                "name": "list_languages",
                "description": "List registered quantum programming language plugins, SDK status, and native engines.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "analyze_hamiltonian",
                "description": (
                    "Analyze a Hamiltonian (Pauli dict or named model spec), returning qubit count, 1-norm, "
                    "commutator bound alpha_comm, commuting Pauli cliques, spectral gap & canonical Gibbs "
                    "thermodynamics (Z, F, U, S, C_V), and complexity estimates for dynamics & state preparation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {
                            "type": "object",
                            "description": (
                                "Pauli string mapping (e.g. {'ZZ': -1.0, 'XI': -0.5}) or model dict "
                                "(e.g. {'model': 'tfim', 'num_qubits': 4, 'j_coupling': 1.0, 'h_field': 0.5})."
                            ),
                        },
                        "evolution_time": {"type": "number", "default": 1.0},
                        "beta": {
                            "type": "number",
                            "default": 1.0,
                            "description": "Inverse temperature beta = 1/(k_B T) for Gibbs thermodynamic analysis.",
                        },
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "compile_hamiltonian_subroutine",
                "description": (
                    "Compile a reusable Quantum Hamiltonian Simulation subroutine (exp(-iHt)) across Qiskit, "
                    "Cirq, PennyLane, or Qrisp and export OpenQASM 2.0/3.0 or LLVM QIR along with resource counts."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "evolution_time": {
                            "description": "Numeric time t or symbolic parameter expression (e.g. 't').",
                            "default": 1.0,
                        },
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "lie_trotter",
                                "suzuki_trotter",
                                "commuting_trotter",
                                "qdrift",
                                "lcu_taylor",
                                "qubitization_qsp",
                                "gqsp",
                                "interaction_picture",
                                "time_dependent",
                                "exact_matrix",
                            ],
                            "default": "commuting_trotter",
                        },
                        "source_language": {"type": "string", "default": "auto"},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                        "suzuki_order": {"type": "integer", "default": 2},
                        "trotter_steps": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "num_ctrl_qubits": {"type": "integer", "default": 0},
                        "inverse": {"type": "boolean", "default": False},
                        "amplify": {
                            "type": "boolean",
                            "default": False,
                            "description": "Apply Oblivious Amplitude Amplification to block-encoded subroutines.",
                        },
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "simulate_hamiltonian",
                "description": (
                    "Compile and execute Quantum Hamiltonian Dynamics on Qiskit or Cirq simulators "
                    "(exact statevector, shots, noisy density matrix, with optional ZNE error mitigation)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "evolution_time": {"type": "number", "default": 1.0},
                        "method": {"type": "string", "default": "commuting_trotter"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "suzuki_order": {"type": "integer", "default": 2},
                        "trotter_steps": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "initial_state": {
                            "type": "string",
                            "description": "Optional computational-basis bitstring (e.g. '101').",
                        },
                        "observables": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Optional list of Pauli observable dicts (e.g. [{'ZI': 1.0}]).",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "estimator", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "compile_eigenstate_or_thermal_subroutine",
                "description": (
                    "Compile a reusable Preparing Eigenstates and Thermal States subroutine (ground state, "
                    "excited eigenstate, purified Thermofield-Double or mixed Gibbs state, or Lindbladian "
                    "steady state) and export OpenQASM 2.0/3.0 or LLVM QIR with gate/ancilla/bath counts."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "state_type": {
                            "type": "string",
                            "enum": [
                                "ground_state",
                                "excited_state",
                                "eigenstate",
                                "low_energy",
                                "thermal",
                                "gibbs",
                                "steady_state",
                            ],
                            "default": "ground_state",
                        },
                        "beta": {
                            "type": "number",
                            "default": 1.0,
                            "description": "Inverse temperature beta = 1/(k_B T) when state_type is 'thermal'/'gibbs'.",
                        },
                        "eigenstate_index": {
                            "type": "integer",
                            "default": 0,
                            "description": "Target eigenstate index k (0 = ground state, 1 = first excited state, ...).",
                        },
                        "target_energy": {
                            "type": "number",
                            "description": "Optional interior target energy E_* for spectral bandpass filtering.",
                        },
                        "thermal_representation": {
                            "type": "string",
                            "enum": ["mixed", "purified"],
                            "default": "mixed",
                        },
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "qsvt_chebyshev",
                                "qite",
                                "adiabatic",
                                "qpe_projection",
                                "lcu_time_filter",
                                "oft_gibbs_sampler",
                                "thermal_gradient_descent",
                                "mps_sequential",
                                "variational_free_energy",
                                "exact_state",
                            ],
                            "default": "auto",
                        },
                        "source_language": {"type": "string", "default": "auto"},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "amplify": {
                            "type": "boolean",
                            "default": False,
                            "description": "Apply coherent BHMT State-Preparation Amplitude Amplification.",
                        },
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "prepare_eigenstate_or_thermal_state",
                "description": (
                    "Compile and execute Preparing Eigenstates and Thermal States on Qiskit or Cirq simulators, "
                    "returning Uhlmann/state fidelity, expectation values, thermodynamic quantities, and resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "state_type": {
                            "type": "string",
                            "enum": [
                                "ground_state",
                                "excited_state",
                                "eigenstate",
                                "low_energy",
                                "thermal",
                                "gibbs",
                                "steady_state",
                            ],
                            "default": "ground_state",
                        },
                        "beta": {"type": "number", "default": 1.0},
                        "eigenstate_index": {"type": "integer", "default": 0},
                        "target_energy": {"type": "number"},
                        "thermal_representation": {
                            "type": "string",
                            "enum": ["mixed", "purified"],
                            "default": "mixed",
                        },
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "observables": {"type": "array", "items": {"type": "object"}},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "amplify": {"type": "boolean", "default": False},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "analyze_quantum_chaos",
                "description": (
                    "Analyze quantum chaos, operator spreading (OTOCs), butterfly light-cone velocity, "
                    "Maldacena-Shenker-Stanford chaos bound, Loschmidt echo & Haar-averaged fidelity decay [606], "
                    "Local Density of States (LDOS) [610], Spectral Form Factor, and optional 1D Haar brickwork "
                    "classical window propagation [611]."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {
                            "type": "object",
                            "description": "Pauli dict or model spec (optional when brickwork_only=True).",
                        },
                        "operator_w": {"type": "string", "default": "Z0"},
                        "operator_v": {"type": "string"},
                        "perturbation": {"type": "object"},
                        "perturbation_strength": {"type": "number", "default": 0.2},
                        "times": {"type": "array", "items": {"type": "number"}},
                        "beta": {"type": "number", "default": 1.0},
                        "brickwork_only": {"type": "boolean", "default": False},
                        "num_qubits": {"type": "integer", "default": 12},
                        "brickwork_depth": {"type": "integer", "default": 4},
                        "seed": {"type": "integer", "default": 42},
                    },
                },
            },
            {
                "name": "compile_quantum_chaos_subroutine",
                "description": (
                    "Compile a reusable Quantum Chaos and Dynamical Correlations subroutine (OTOC, Loschmidt echo, "
                    "multi-time correlator, QPE LDOS, or 1D Haar brickwork) across Qiskit, Cirq, PennyLane, or Qrisp "
                    "and export OpenQASM 2.0/3.0 or LLVM QIR with gate/ancilla/bath counts."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "evolution_time": {"default": 1.0},
                        "correlation_type": {
                            "type": "string",
                            "enum": ["otoc", "loschmidt_echo", "multi_time_correlator", "ldos"],
                            "default": "otoc",
                        },
                        "ensemble": {
                            "type": "string",
                            "enum": ["infinite_temperature", "pure_state", "thermal_gibbs", "thermally_regulated"],
                            "default": "infinite_temperature",
                        },
                        "operator_w": {"type": "string", "default": "Z0"},
                        "operator_v": {"type": "string"},
                        "otoc_order": {"type": "integer", "default": 1},
                        "perturbation": {"type": "object"},
                        "perturbation_strength": {"type": "number", "default": 0.2},
                        "correlator_operators": {"type": "array", "items": {"type": "string"}},
                        "correlator_times": {"type": "array", "items": {"type": "number"}},
                        "beta": {"type": "number", "default": 1.0},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "num_qubits": {"type": "integer"},
                        "brickwork_depth": {"type": "integer", "default": 4},
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "swingle_interferometric",
                                "dqc1_hadamard_trace",
                                "direct_echo",
                                "tfd_purified_otoc",
                                "pedernales_multitime",
                                "ldos_qpe",
                                "swap_twirled_otoc",
                                "gqsp_interferometric",
                                "haar_brickwork",
                            ],
                            "default": "auto",
                        },
                        "source_language": {"type": "string", "default": "auto"},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "estimate_quantum_chaos_or_correlator",
                "description": (
                    "Compile and execute Quantum Chaos and Dynamical Correlations (OTOCs, Loschmidt echoes, "
                    "m-time correlation functions, QPE LDOS, or 1D Haar brickwork) on Qiskit or Cirq simulators "
                    "with optional noise and ZNE error mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "evolution_time": {"type": "number", "default": 1.0},
                        "correlation_type": {
                            "type": "string",
                            "enum": ["otoc", "loschmidt_echo", "multi_time_correlator", "ldos"],
                            "default": "otoc",
                        },
                        "ensemble": {
                            "type": "string",
                            "enum": ["infinite_temperature", "pure_state", "thermal_gibbs", "thermally_regulated"],
                            "default": "infinite_temperature",
                        },
                        "operator_w": {"type": "string"},
                        "operator_v": {"type": "string"},
                        "otoc_order": {"type": "integer", "default": 1},
                        "perturbation": {"type": "object"},
                        "perturbation_strength": {"type": "number", "default": 0.2},
                        "correlator_operators": {"type": "array", "items": {"type": "string"}},
                        "correlator_times": {"type": "array", "items": {"type": "number"}},
                        "beta": {"type": "number", "default": 1.0},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "num_qubits": {"type": "integer"},
                        "brickwork_depth": {"type": "integer", "default": 4},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_knot_invariants",
                "description": (
                    "Analyze a knot, link, or Artin braid word: writhe, link components, classical Burau "
                    "Alexander polynomial, exact Jones & Kauffman bracket values at roots of unity exp(i 2 pi / k), "
                    "SU(N) HOMFLY-PT [93], fusion Hilbert space dimensions (up to 10,000+ strands), and graded "
                    "Khovanov Homology Betti tables [511]."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "knot": {
                            "type": "string",
                            "default": "trefoil",
                            "description": "Named knot/link (e.g. 'unknot', 'hopf_link', 'trefoil', 'figure_eight', 'cinquefoil', 'borromean_rings').",
                        },
                        "braid_word": {
                            "description": "Optional explicit Artin braid word (list of signed ints like [1, -2, 1, -2] or string).",
                        },
                        "num_strands": {"type": "integer"},
                        "closure": {"type": "string", "enum": ["trace", "plat"], "default": "trace"},
                        "roots_of_unity_k": {"type": "array", "items": {"type": "integer"}},
                        "homfly_rank_n": {"type": "integer", "default": 3},
                        "compute_khovanov": {"type": "boolean", "default": True},
                    },
                },
            },
            {
                "name": "compile_knot_invariant_subroutine",
                "description": (
                    "Compile a reusable Knot Invariants subroutine (plat/trace Jones polynomial [41, 42, 4, 83], "
                    "HOMFLY-PT [93], planar Tutte/Potts [3], finite-group Quantum Double [174], or Khovanov "
                    "Homology Hodge QPE/GQSP [510, 511]) across Qiskit, Cirq, PennyLane, or Qrisp and export "
                    "OpenQASM 2.0/3.0 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "knot": {"type": "string", "default": "trefoil"},
                        "braid_word": {"description": "Optional explicit Artin braid word."},
                        "num_strands": {"type": "integer"},
                        "closure": {"type": "string", "enum": ["trace", "plat"], "default": "trace"},
                        "invariant_type": {
                            "type": "string",
                            "enum": [
                                "jones",
                                "kauffman_bracket",
                                "homfly_pt",
                                "tutte_potts",
                                "quantum_double",
                                "khovanov_homology",
                            ],
                            "default": "jones",
                        },
                        "root_of_unity_k": {"type": "integer", "default": 5},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle theta (e.g. 'theta')."},
                        "homfly_rank_n": {"type": "integer", "default": 2},
                        "planar_graph": {"description": "Planar graph name or {'edges': [...]} when invariant_type='tutte_potts'."},
                        "potts_states_q": {"type": "integer", "default": 2},
                        "potts_angle": {"type": "number", "default": 0.7},
                        "quantum_double_group": {"type": "string", "enum": ["z2", "z3", "z4", "s3"], "default": "s3"},
                        "homological_degree": {"type": "integer", "default": 0},
                        "quantum_grading": {"type": "integer", "default": 1},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "ajl_control_free",
                                "ajl_step_local",
                                "fibonacci_anyon_braiding",
                                "dqc1_shor_jordan",
                                "wocjan_yard_homfly",
                                "planar_tutte_potts",
                                "quantum_double_finite_group",
                                "khovanov_hodge_qpe",
                                "khovanov_hodge_qsvt",
                                "swap_twirled_jones_norm",
                            ],
                            "default": "auto",
                        },
                        "source_language": {"type": "string", "default": "auto"},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "estimate_knot_invariant",
                "description": (
                    "Compile and execute Knot Invariants (Jones polynomial, Kauffman bracket, HOMFLY-PT, "
                    "planar Tutte/Potts, Quantum Double D(G), or pre-thermalized Khovanov Homology Betti numbers) "
                    "on Qiskit or Cirq simulators with optional noise and ZNE error mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "knot": {"type": "string", "default": "trefoil"},
                        "braid_word": {"description": "Optional explicit Artin braid word."},
                        "num_strands": {"type": "integer"},
                        "closure": {"type": "string", "enum": ["trace", "plat"], "default": "trace"},
                        "invariant_type": {
                            "type": "string",
                            "enum": [
                                "jones",
                                "kauffman_bracket",
                                "homfly_pt",
                                "tutte_potts",
                                "quantum_double",
                                "khovanov_homology",
                            ],
                            "default": "jones",
                        },
                        "root_of_unity_k": {"type": "integer", "default": 5},
                        "homfly_rank_n": {"type": "integer", "default": 2},
                        "planar_graph": {"description": "Planar graph name or {'edges': [...]}."},
                        "potts_states_q": {"type": "integer", "default": 2},
                        "potts_angle": {"type": "number", "default": 0.7},
                        "quantum_double_group": {"type": "string", "enum": ["z2", "z3", "z4", "s3"], "default": "s3"},
                        "homological_degree": {"type": "integer", "default": 0},
                        "quantum_grading": {"type": "integer", "default": 1},
                        "prethermalize_beta": {"type": "number", "default": 0.0},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_three_manifold",
                "description": (
                    "Analyze a closed orientable 3-manifold across Heegaard splittings [129], framed-link Dehn surgery [114], "
                    "DQC1 mapping tori [JA11], and 6j triangulations [TV92]: classical H_1 homology & torsion (Smith Normal Form), "
                    "Verlinde surface fusion dimensions (up to genus 1,000+), exact WRT & Turaev-Viro invariants with Turaev-Walker "
                    "|Z_r|^2 == TV_r verification, Dijkgraaf-Witten gauge invariants, and 3-manifold cohomology Betti numbers."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "manifold": {
                            "type": "string",
                            "default": "poincare_sphere",
                            "description": (
                                "Named 3-manifold (e.g. 's3', 's2_x_s1', 'rp3', 'lens_3_1', 'lens_5_2', "
                                "'poincare_sphere', 'poincare_seifert_plumbing', 'three_torus', 'arnold_cat_mapping_torus', "
                                "'genus2_lickorish', 'figure_eight_zero_surgery')."
                            ),
                        },
                        "presentation": {
                            "type": "string",
                            "enum": ["heegaard", "surgery", "mapping_torus", "triangulation"],
                        },
                        "genus": {"type": "integer"},
                        "heegaard_word": {"description": "Optional Lickorish Dehn-twist word (e.g. ['S', 'T^3', 'S'] or ['a1', 'c1', 'b2'])."},
                        "monodromy_word": {"description": "Optional mapping-torus monodromy word."},
                        "surgery_braid": {"description": "Optional Artin braid word for framed-link surgery."},
                        "num_strands": {"type": "integer"},
                        "surgery_framings": {"description": "Optional integer surgery framings or rational p/q string."},
                        "roots_of_unity_r": {"type": "array", "items": {"type": "integer"}},
                        "gauge_group": {"type": "string", "enum": ["z2", "z3", "z4", "s3"], "default": "z3"},
                        "compute_cohomology": {"type": "boolean", "default": True},
                    },
                },
            },
            {
                "name": "compile_three_manifold_subroutine",
                "description": (
                    "Compile a reusable Three-Manifold Invariants subroutine (control-free Heegaard Lickorish "
                    "interferometer [129], Kirby-color Dehn surgery spin network [114, 115], DQC1 mapping torus [JA11], "
                    "6j triangulation state sum [TV92], Dijkgraaf-Witten gauge bundle [DW90], or 3-manifold Hodge QSVT/QPE [510]) "
                    "across Qiskit, Cirq, PennyLane, or Qrisp and export OpenQASM 2.0/3.0 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "manifold": {"type": "string", "default": "poincare_sphere"},
                        "presentation": {
                            "type": "string",
                            "enum": ["heegaard", "surgery", "mapping_torus", "triangulation"],
                        },
                        "invariant_type": {
                            "type": "string",
                            "enum": ["turaev_viro", "wrt", "dijkgraaf_witten", "cohomology_betti"],
                            "default": "turaev_viro",
                        },
                        "modular_category": {
                            "type": "string",
                            "enum": ["su2_k", "fibonacci"],
                            "default": "su2_k",
                        },
                        "root_of_unity_r": {"type": "integer", "default": 5},
                        "normalization": {"type": "string", "enum": ["tqft", "s3"], "default": "tqft"},
                        "genus": {"type": "integer"},
                        "heegaard_word": {"description": "Optional Lickorish Dehn-twist word."},
                        "monodromy_word": {"description": "Optional mapping-torus monodromy word."},
                        "surgery_braid": {"description": "Optional Artin braid word."},
                        "num_strands": {"type": "integer"},
                        "surgery_framings": {"description": "Optional surgery framings."},
                        "gauge_group": {"type": "string", "enum": ["z2", "z3", "z4", "s3"], "default": "z3"},
                        "cocycle_twist": {"type": "integer", "default": 0},
                        "cohomology_degree": {"type": "integer", "default": 1},
                        "twist_angle": {"description": "Optional numeric or symbolic Dehn-twist angle theta."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "ajkr_heegaard_concise",
                                "heegaard_hadamard_wrt",
                                "heegaard_swap_turaev_viro",
                                "gmr_surgery_spin_network",
                                "fibonacci_heegaard_compact",
                                "dqc1_mapping_torus",
                                "turaev_viro_triangulation",
                                "dijkgraaf_witten_gauge",
                                "manifold_hodge_qsvt",
                                "manifold_hodge_qpe",
                            ],
                            "default": "auto",
                        },
                        "source_language": {"type": "string", "default": "auto"},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "estimate_three_manifold_invariant",
                "description": (
                    "Compile and execute Three-Manifold Invariants (Turaev-Viro TV_r(M), Witten-Reshetikhin-Turaev "
                    "WRT_r(M), Dijkgraaf-Witten Z_DW^G(M), or 3-manifold cohomology Betti numbers b_p(M)) on Qiskit "
                    "or Cirq simulators with optional noise and ZNE error mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "manifold": {"type": "string", "default": "poincare_sphere"},
                        "presentation": {
                            "type": "string",
                            "enum": ["heegaard", "surgery", "mapping_torus", "triangulation"],
                        },
                        "invariant_type": {
                            "type": "string",
                            "enum": ["turaev_viro", "wrt", "dijkgraaf_witten", "cohomology_betti"],
                            "default": "turaev_viro",
                        },
                        "modular_category": {
                            "type": "string",
                            "enum": ["su2_k", "fibonacci"],
                            "default": "su2_k",
                        },
                        "root_of_unity_r": {"type": "integer", "default": 5},
                        "normalization": {"type": "string", "enum": ["tqft", "s3"], "default": "tqft"},
                        "genus": {"type": "integer"},
                        "heegaard_word": {"description": "Optional Lickorish Dehn-twist word."},
                        "monodromy_word": {"description": "Optional mapping-torus monodromy word."},
                        "surgery_braid": {"description": "Optional Artin braid word."},
                        "num_strands": {"type": "integer"},
                        "surgery_framings": {"description": "Optional surgery framings."},
                        "gauge_group": {"type": "string", "enum": ["z2", "z3", "z4", "s3"], "default": "z3"},
                        "cocycle_twist": {"type": "integer", "default": 0},
                        "cohomology_degree": {"type": "integer", "default": 1},
                        "prethermalize_beta": {"type": "number", "default": 0.0},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_partition_function",
                "description": (
                    "Analyze classical & quantum Partition Functions across Ising spin glasses [45, 67, 113], "
                    "Q-state Potts/Tutte models [3], quantum Gibbs Hamiltonians [121, 307, 471], cyclotomic "
                    "Gauss-sum ICCC Potts graphs [47], and QWGTs [45, 65]: exact Z(beta), Helmholtz free energy F, "
                    "internal energy U, entropy S, heat capacity C_V, Ising-Potts Q=2 & Eulerian loop dualities, "
                    "Metropolis vs Szegedy Markov spectral gaps [122, 265], Chebyshev cooling schedules [471], "
                    "and scalable 10,000+ spin cumulant bounds."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "default": "square_2x2",
                            "description": (
                                "Named model (e.g. 'square_2x2', 'k4_spin_glass', 'triangular_frustrated', "
                                "'petersen', 'tfim', 'heisenberg', 'h2', 'iccc_7', 'qwgt_hamming7', "
                                "'cycle_8', 'grid_3x3')."
                            ),
                        },
                        "model_type": {
                            "type": "string",
                            "enum": [
                                "quantum_gibbs",
                                "classical_ising",
                                "potts_tutte",
                                "iccc_gauss_potts",
                                "qwgt_code",
                            ],
                        },
                        "hamiltonian": {"type": "object"},
                        "graph": {"description": "Optional graph dict {'num_vertices': n, 'edges': [...]} or edge list."},
                        "ising_couplings": {"description": "Optional list of [u, v, J_uv] couplings."},
                        "local_fields": {"description": "Optional local fields list or dict."},
                        "num_spins": {"type": "integer"},
                        "beta": {"description": "Real or complex inverse temperature beta (e.g. 1.0 or '0.5+0.6j')."},
                        "imaginary_beta": {"type": "number", "description": "Optional imaginary part gamma of beta -> beta + i*gamma."},
                        "potts_q": {"type": "number", "default": 3.0},
                        "potts_coupling": {"description": "Optional Potts coupling K."},
                        "prime_q": {"type": "integer", "default": 5},
                        "gauss_multiplier_a": {"type": "integer", "default": 1},
                        "gauss_shift_b": {"type": "integer", "default": 1},
                        "parity_matrix_a": {"type": "array"},
                        "quadratic_matrix_b": {"type": "array"},
                        "qwgt_x": {"default": 1.0},
                        "qwgt_y": {"default": 2.0},
                        "error_budget": {"type": "number", "default": 1e-2},
                    },
                },
            },
            {
                "name": "compile_partition_function_subroutine",
                "description": (
                    "Compile a reusable Partition Functions subroutine (IQP complex Ising [113], Van den Nest "
                    "control-free cluster spin [113], GQSP Bessel Gibbs trace [121, 433], Poulin-Wocjan "
                    "telescoping [121], DQC1 Fourier trace [307], Szegedy walk MCMC [122, 265], Chebyshev QAE [471], "
                    "Potts/Tutte Temperley-Lieb [3], Arad-Landau tensor-network contraction [112], cyclotomic "
                    "Gauss-sum Potts [47], or QWGT [45, 65]) across Qiskit, Cirq, PennyLane, or Qrisp and export "
                    "OpenQASM 2.0/3.0 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string", "default": "square_2x2"},
                        "model_type": {
                            "type": "string",
                            "enum": [
                                "quantum_gibbs",
                                "classical_ising",
                                "potts_tutte",
                                "iccc_gauss_potts",
                                "qwgt_code",
                            ],
                        },
                        "hamiltonian": {"type": "object"},
                        "graph": {"description": "Optional graph spec."},
                        "ising_couplings": {"description": "Optional Ising couplings."},
                        "local_fields": {"description": "Optional local fields."},
                        "num_spins": {"type": "integer"},
                        "beta": {"description": "Numeric, complex, or symbolic inverse temperature beta."},
                        "imaginary_beta": {"description": "Numeric or symbolic imaginary inverse temperature gamma."},
                        "potts_q": {"type": "number", "default": 3.0},
                        "potts_coupling": {"description": "Optional Potts coupling K."},
                        "tutte_x": {"description": "Optional Tutte plane variable x."},
                        "tutte_y": {"description": "Optional Tutte plane variable y."},
                        "prime_q": {"type": "integer", "default": 5},
                        "gauss_multiplier_a": {"type": "integer", "default": 1},
                        "gauss_shift_b": {"type": "integer", "default": 1},
                        "parity_matrix_a": {"type": "array"},
                        "quadratic_matrix_b": {"type": "array"},
                        "qwgt_x": {"default": 1.0},
                        "qwgt_y": {"default": 2.0},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "iqp_complex_ising",
                                "vdn_cluster_spin",
                                "qsvt_gibbs_trace",
                                "poulin_wocjan_telescoping",
                                "dqc1_fourier_trace",
                                "quantum_walk_mcmc",
                                "qae_chebyshev_mcmc",
                                "tutte_potts_tl",
                                "tensor_network_contraction",
                                "gauss_sum_iccc_potts",
                                "qwgt_ising_code",
                            ],
                            "default": "auto",
                        },
                        "polynomial_degree": {"type": "integer"},
                        "fourier_modes": {"type": "integer"},
                        "qae_precision_bits": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "estimate_partition_function",
                "description": (
                    "Compile and execute Partition Functions (Quantum Gibbs Z(beta), Helmholtz free energy F(beta), "
                    "BQP-complete complex Ising/IQP & cluster spin models, Q-state Potts/Tutte, Szegedy walk MCMC, "
                    "Chebyshev QAE, Arad-Landau tensor networks, cyclotomic Gauss-sum Potts, or QWGTs) on Qiskit "
                    "or Cirq simulators with optional noise and ZNE error mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string", "default": "square_2x2"},
                        "model_type": {
                            "type": "string",
                            "enum": [
                                "quantum_gibbs",
                                "classical_ising",
                                "potts_tutte",
                                "iccc_gauss_potts",
                                "qwgt_code",
                            ],
                        },
                        "hamiltonian": {"type": "object"},
                        "graph": {"description": "Optional graph spec."},
                        "ising_couplings": {"description": "Optional Ising couplings."},
                        "local_fields": {"description": "Optional local fields."},
                        "num_spins": {"type": "integer"},
                        "beta": {"description": "Real or complex inverse temperature beta."},
                        "imaginary_beta": {"type": "number"},
                        "potts_q": {"type": "number", "default": 3.0},
                        "potts_coupling": {"description": "Optional Potts coupling K."},
                        "tutte_x": {"description": "Optional Tutte plane variable x."},
                        "tutte_y": {"description": "Optional Tutte plane variable y."},
                        "prime_q": {"type": "integer", "default": 5},
                        "gauss_multiplier_a": {"type": "integer", "default": 1},
                        "gauss_shift_b": {"type": "integer", "default": 1},
                        "parity_matrix_a": {"type": "array"},
                        "quadratic_matrix_b": {"type": "array"},
                        "qwgt_x": {"default": 1.0},
                        "qwgt_y": {"default": 2.0},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "polynomial_degree": {"type": "integer"},
                        "fourier_modes": {"type": "integer"},
                        "qae_precision_bits": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_weight_enumerator",
                "description": (
                    "Analyze classical linear, BQP/DQC1 Knill-Laflamme QWGT, graph cycle-Ising, irreducible "
                    "cyclic Gauss-sum, and quantum Shor-Laflamme / Rains Shadow weight enumerators: exact "
                    "spectra, MacWilliams dual identities, minimum distances, cyclotomic cosets, and QEC bounds "
                    "(scaling analytically past 500+ code bits or qLDPC stabilizers)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "default": "hamming_7_4",
                            "description": (
                                "Named code ('hamming_7_4', 'extended_hamming_8_4', 'golay_24_12', "
                                "'knill_laflamme_bqp_4', 'knill_laflamme_dqc1_4', 'geraci_diamond', "
                                "'cyclic_21_6', 'five_qubit_5_1_3', 'steane_7_1_3', 'ame_5_2_ring', 'hamming_r9')."
                            ),
                        },
                        "enumerator_type": {
                            "type": "string",
                            "enum": [
                                "classical",
                                "qwgt",
                                "knill_laflamme_bqp",
                                "knill_laflamme_dqc1",
                                "dual_macwilliams",
                                "cyclic_coset",
                                "graph_ising",
                                "shor_laflamme",
                                "rains_shadow",
                            ],
                        },
                        "parity_matrix_a": {"type": "array"},
                        "generator_matrix_g": {"type": "array"},
                        "quadratic_matrix_b": {"description": "Optional binary quadratic sign matrix B or 'lwtr'."},
                        "graph": {"description": "Optional graph edge list for graph_ising cycle codes."},
                        "stabilizers": {"type": "array", "items": {"type": "string"}},
                        "x_var": {"default": 1.0, "description": "Homogeneous weight variable x (weights Hamming/Pauli weight w)."},
                        "y_var": {"default": 2.0, "description": "Homogeneous weight variable y (weights n - w)."},
                        "field_q": {"type": "integer", "default": 2},
                        "extension_k": {"type": "integer", "default": 3},
                        "index_n": {"type": "integer", "default": 1},
                        "error_budget": {"type": "number", "default": 1e-2},
                    },
                },
            },
            {
                "name": "compile_weight_enumerator_subroutine",
                "description": (
                    "Compile a Weight Enumerators subroutine (Knill-Laflamme Pauli network, DQC1 rank-factored "
                    "trace, control-free Clifford QWGT, MacWilliams dual Fourier, cyclotomic cyclic Gauss sum, "
                    "graph cycle-Ising, QAE / Hamming-weight QPE, or Parallelized SWAP / Transversal Bell QEC) "
                    "into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "default": "hamming_7_4"},
                        "enumerator_type": {"type": "string"},
                        "parity_matrix_a": {"type": "array"},
                        "generator_matrix_g": {"type": "array"},
                        "quadratic_matrix_b": {"description": "Optional quadratic matrix B or 'lwtr'."},
                        "graph": {"description": "Optional graph specification."},
                        "stabilizers": {"type": "array", "items": {"type": "string"}},
                        "x_var": {"description": "Weight variable x."},
                        "y_var": {"description": "Weight variable y."},
                        "evaluation_angle": {"description": "Optional numeric or symbolic rotation angle theta."},
                        "target_weight": {"type": "integer"},
                        "field_q": {"type": "integer", "default": 2},
                        "extension_k": {"type": "integer", "default": 3},
                        "index_n": {"type": "integer", "default": 1},
                        "gauss_character_power": {"type": "integer", "default": 1},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "qae_ancillas": {"type": "integer"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_weight_enumerator",
                "description": (
                    "Compile and execute Weight Enumerators (BQP-complete & DQC1 Knill-Laflamme QWGTs, "
                    "classical & MacWilliams dual codes, Geraci-Van Bussel cyclic Gauss sums, graph cycle-Ising, "
                    "QAE codeword counting, QPE weight spectra, or Shor-Laflamme & Rains Shadow QEC enumerators) "
                    "on Qiskit or Cirq simulators with optional noise and ZNE error mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "default": "hamming_7_4"},
                        "enumerator_type": {"type": "string"},
                        "parity_matrix_a": {"type": "array"},
                        "generator_matrix_g": {"type": "array"},
                        "quadratic_matrix_b": {"description": "Optional quadratic matrix B or 'lwtr'."},
                        "graph": {"description": "Optional graph specification."},
                        "stabilizers": {"type": "array", "items": {"type": "string"}},
                        "x_var": {"description": "Weight variable x."},
                        "y_var": {"description": "Weight variable y."},
                        "evaluation_angle": {"type": "number"},
                        "target_weight": {"type": "integer"},
                        "field_q": {"type": "integer", "default": 2},
                        "extension_k": {"type": "integer", "default": 3},
                        "index_n": {"type": "integer", "default": 1},
                        "gauss_character_power": {"type": "integer", "default": 1},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "qae_ancillas": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_matrix_powers",
                "description": (
                    "Analyze PromiseBQP-complete & DQC1 Matrix Powers across sparse symmetric, complex "
                    "Hermitian, Markov random-walk, and non-Hermitian matrices: exact (A^m)_{ii}, (A^m)_{ij}, "
                    "mixing differences, Tr(A^m)/N, Schatten norms, O(sqrt(m log(1/eps))) Chebyshev degree "
                    "bounds, and analytical Krawtchouk moments up to N = 2^500+."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "matrix": {
                            "description": (
                                "Named matrix ('janzing_wocjan_ternary_4', 'janzing_wocjan_bqp_8', "
                                "'feynman_clock_8', 'markov_barbell_8', 'hypercube_walk_3d', 'hypercube_walk_500d', "
                                "'k4_complete_4', 'triangle_prism_6', 'hermitian_chiral_flux_4', "
                                "'directed_non_hermitian_4'), 2D array, Pauli dict, or graph dict."
                            ),
                            "default": "janzing_wocjan_ternary_4",
                        },
                        "power": {"type": "integer", "default": 3},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "diagonal_element",
                                "off_diagonal_element",
                                "bilinear_expectation",
                                "state_action",
                                "normalized_trace",
                                "markov_mixing_diff",
                                "singular_value_power",
                            ],
                        },
                        "row_index": {"default": 0},
                        "col_index": {"description": "Optional column basis index j or bitstring."},
                        "compare_index": {"description": "Optional comparison row index i' for markov_mixing_diff."},
                        "norm_bound": {"type": "number"},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_matrix_powers_subroutine",
                "description": (
                    "Compile a reusable Matrix Powers subroutine (Single-Ancilla Chebyshev-GQSP walk [433], "
                    "Janzing-Wocjan unwrapped QPE [60], control-free PREP Pauli LCU [244, 263], Fourier-Cauchy "
                    "LCU, DQC1 Schatten trace, Jordan-Wielandt SVD dilation, Szegedy random-walk mixing [58], "
                    "or coherent QAE [18]) across Qiskit, Cirq, PennyLane, or Qrisp into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "matrix": {"default": "janzing_wocjan_ternary_4"},
                        "power": {"type": "integer", "default": 3},
                        "problem_type": {"type": "string"},
                        "row_index": {"default": 0},
                        "col_index": {"description": "Optional column index j."},
                        "compare_index": {"description": "Optional comparison index i'."},
                        "norm_bound": {"type": "number"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic characteristic angle tau."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {
                            "type": "string",
                            "enum": [
                                "auto",
                                "chebyshev_qsvt_walk",
                                "janzing_wocjan_qpe",
                                "cfree_prep_pauli_lcu",
                                "exact_chebyshev_walk_lcu",
                                "block_encoding_power_interferometer",
                                "fourier_cauchy_lcu",
                                "dqc1_schatten_trace",
                                "jordan_wielandt_svd_power",
                                "szegedy_random_walk_power",
                                "qae_matrix_power",
                            ],
                            "default": "auto",
                        },
                        "chebyshev_degree": {"type": "integer"},
                        "qpe_ancillas": {"type": "integer"},
                        "qae_ancillas": {"type": "integer"},
                        "amplify": {"type": "boolean", "default": False},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_matrix_power",
                "description": (
                    "Compile and execute Matrix Powers ((A^m)_{ii}, (A^m)_{ij}, Markov mixing differences, "
                    "DQC1 Schatten traces Tr(A^m)/N, Jordan-Wielandt SVD powers, or block-encoded state "
                    "actions A^m|v>/||A^m|v>||) on Qiskit or Cirq simulators with optional noise and ZNE."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "matrix": {"default": "janzing_wocjan_ternary_4"},
                        "power": {"type": "integer", "default": 3},
                        "problem_type": {"type": "string"},
                        "row_index": {"default": 0},
                        "col_index": {"description": "Optional column index j."},
                        "compare_index": {"description": "Optional comparison index i'."},
                        "norm_bound": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "chebyshev_degree": {"type": "integer"},
                        "qpe_ancillas": {"type": "integer"},
                        "qae_ancillas": {"type": "integer"},
                        "amplify": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_string_rewriting",
                "description": (
                    "Analyze symmetric Thue, directed Semi-Thue, sparse random-walk, and Chomsky Normal Form "
                    "Context-Free Grammar string rewriting systems: exact derivation counts, Janzing-Wocjan "
                    "PromiseBQP path differences Delta(m) = N_m(s->t) - N_m(s->t'), growth/gap promises, "
                    "Parikh monoid invariants, CYK parse-tree counts, and analytical scaling past L = 500+."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "system": {
                            "default": "janzing_wocjan_bqp_4",
                            "description": (
                                "Named preset ('janzing_wocjan_bqp_4', 'janzing_wocjan_negative_4', "
                                "'janzing_wocjan_cursor_ternary_3', 'semi_thue_directed_4', 'cfg_catalan_ambiguous', "
                                "'binary_swap_L500') or rule specification."
                            ),
                        },
                        "steps": {"type": "integer"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "path_difference",
                                "derivation_count",
                                "return_count",
                                "random_walk_mixing_diff",
                                "continuous_time_walk_diff",
                                "unitary_transition_diff",
                                "directed_derivation",
                                "directed_path_difference",
                                "closed_loop_trace",
                                "cfg_derivation_diff",
                            ],
                        },
                        "rules": {"type": "array"},
                        "source_string": {"type": "string"},
                        "target_string": {"type": "string"},
                        "compare_string": {"type": "string"},
                        "alphabet": {"type": "array", "items": {"type": "string"}},
                        "symmetric": {"type": "boolean"},
                        "boundary": {"type": "string", "enum": ["open", "periodic"]},
                        "growth_base_c": {"type": "number"},
                        "promise_gap_eps": {"type": "number", "default": 0.05},
                        "walk_time": {"type": "number", "default": 1.0},
                        "cfg_binary_rules": {"type": "array"},
                        "cfg_terminal_rules": {"type": "array"},
                        "error_budget": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_string_rewriting_subroutine",
                "description": (
                    "Compile a String Rewriting subroutine (Chebyshev-GQSP walk, Janzing-Wocjan QPE, "
                    "control-free Pauli LCU, local brickwork Trotter, sequential rule block-encoding, "
                    "random-walk mixing, ballistic Feynman-clock Semi-Thue, CFG/PDA walk, character-purified "
                    "DQC1 trace, or coherent QAE) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "system": {"default": "janzing_wocjan_bqp_4"},
                        "steps": {"type": "integer"},
                        "problem_type": {"type": "string"},
                        "rules": {"type": "array"},
                        "source_string": {"type": "string"},
                        "target_string": {"type": "string"},
                        "compare_string": {"type": "string"},
                        "alphabet": {"type": "array", "items": {"type": "string"}},
                        "symmetric": {"type": "boolean"},
                        "boundary": {"type": "string", "enum": ["open", "periodic"]},
                        "walk_time": {"type": "number", "default": 1.0},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle theta."},
                        "cfg_binary_rules": {"type": "array"},
                        "cfg_terminal_rules": {"type": "array"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "chebyshev_degree": {"type": "integer"},
                        "qpe_ancillas": {"type": "integer"},
                        "qae_ancillas": {"type": "integer"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_string_rewriting",
                "description": (
                    "Compile and execute String Rewriting (PromiseBQP path differences Delta(m), "
                    "random-walk mixing differences, directed Semi-Thue derivations, CFG parse-tree "
                    "differences, or character-purified DQC1 closed-loop traces) on Qiskit or Cirq "
                    "simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "system": {"default": "janzing_wocjan_bqp_4"},
                        "steps": {"type": "integer"},
                        "problem_type": {"type": "string"},
                        "rules": {"type": "array"},
                        "source_string": {"type": "string"},
                        "target_string": {"type": "string"},
                        "compare_string": {"type": "string"},
                        "alphabet": {"type": "array", "items": {"type": "string"}},
                        "symmetric": {"type": "boolean"},
                        "boundary": {"type": "string", "enum": ["open", "periodic"]},
                        "walk_time": {"type": "number", "default": 1.0},
                        "evaluation_angle": {"type": "number"},
                        "cfg_binary_rules": {"type": "array"},
                        "cfg_terminal_rules": {"type": "array"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "chebyshev_degree": {"type": "integer"},
                        "qpe_ancillas": {"type": "integer"},
                        "qae_ancillas": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_probabilistic_sampling",
                "description": (
                    "Analyze a Probabilistic Sampling instance (Shepherd-Bremner IQP / X-program matroid bias, "
                    "Aaronson-Arkhipov BosonSampling Ryser permanents & Clements beam splitters, Boixo-Arute "
                    "RCS Porter-Thomas & Linear XEB, Aaronson-Ambainis Forrelation, or Childs et al. log-concave "
                    "annealing schedules & normalizing constants Z_f)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shepherd_bremner_qr_5"},
                        "distribution_type": {
                            "type": "string",
                            "enum": [
                                "iqp_x_program",
                                "iqp_ising",
                                "boson_sampling",
                                "random_circuit",
                                "forrelation",
                                "log_concave",
                            ],
                        },
                        "num_qubits": {"type": "integer"},
                        "x_program_matrix": {"type": "array"},
                        "theta": {"type": "number"},
                        "ising_edges": {"type": "array"},
                        "secret_vector": {"type": "array", "items": {"type": "integer"}},
                        "num_modes": {"type": "integer"},
                        "num_bosons": {"type": "integer"},
                        "input_fock_state": {"type": "array", "items": {"type": "integer"}},
                        "target_fock_state": {"type": "array", "items": {"type": "integer"}},
                        "circuit_depth": {"type": "integer"},
                        "seed": {"type": "integer"},
                        "dimension_d": {"type": "integer"},
                        "bits_per_dim": {"type": "integer"},
                        "box_radius": {"type": "number"},
                        "strong_convexity_alpha": {"type": "number"},
                        "smoothness_l": {"type": "number"},
                        "error_budget": {"type": "number", "default": 1e-2},
                    },
                },
            },
            {
                "name": "compile_probabilistic_sampling_subroutine",
                "description": (
                    "Compile a Probabilistic Sampling subroutine (IQP X-program, degree-2 Ising IQP, "
                    "PostIQP amplitude interferometer, symmetric-subspace BosonSampling, permanent "
                    "interferometer, brickwork RCS, Forrelation, Grover-Rudolph log-concave qsample, "
                    "Quantum MALA walk, or normalizing-constant QAE) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shepherd_bremner_qr_5"},
                        "distribution_type": {"type": "string"},
                        "num_qubits": {"type": "integer"},
                        "x_program_matrix": {"type": "array"},
                        "theta": {"description": "Optional numeric or symbolic angle theta."},
                        "ising_edges": {"type": "array"},
                        "secret_vector": {"type": "array", "items": {"type": "integer"}},
                        "num_modes": {"type": "integer"},
                        "num_bosons": {"type": "integer"},
                        "input_fock_state": {"type": "array", "items": {"type": "integer"}},
                        "target_fock_state": {"type": "array", "items": {"type": "integer"}},
                        "circuit_depth": {"type": "integer"},
                        "seed": {"type": "integer"},
                        "dimension_d": {"type": "integer"},
                        "bits_per_dim": {"type": "integer"},
                        "box_radius": {"type": "number"},
                        "estimate_normalizing_constant": {"type": "boolean", "default": False},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "annealing_stages": {"type": "integer"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_probabilistic_sampling",
                "description": (
                    "Compile and execute Probabilistic Sampling (IQP / X-program secret bias, "
                    "Aaronson-Arkhipov BosonSampling & permanent interferometry, Random Circuit "
                    "Sampling & Linear XEB, Forrelation, or Childs et al. Log-Concave qsample & Z_f) "
                    "on Qiskit or Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shepherd_bremner_qr_5"},
                        "distribution_type": {"type": "string"},
                        "num_qubits": {"type": "integer"},
                        "x_program_matrix": {"type": "array"},
                        "theta": {"type": "number"},
                        "ising_edges": {"type": "array"},
                        "secret_vector": {"type": "array", "items": {"type": "integer"}},
                        "num_modes": {"type": "integer"},
                        "num_bosons": {"type": "integer"},
                        "input_fock_state": {"type": "array", "items": {"type": "integer"}},
                        "target_fock_state": {"type": "array", "items": {"type": "integer"}},
                        "circuit_depth": {"type": "integer"},
                        "seed": {"type": "integer"},
                        "dimension_d": {"type": "integer"},
                        "bits_per_dim": {"type": "integer"},
                        "box_radius": {"type": "number"},
                        "estimate_normalizing_constant": {"type": "boolean", "default": False},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "annealing_stages": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_zeta_function",
                "description": (
                    "Analyze a Zeta Functions instance (Hasse-Weil curve zeta Z_f(T), degree-2g Weil "
                    "L-polynomial Q_f(T), Kedlaya-Fried cyclic resultants |Jac(C)(F_{q^r})|, van Dam "
                    "Fermat Gauss/Jacobi sums, Borwein critical-line Riemann/Dirichlet zeta, or "
                    "Ihara-Bass Ramanujan graph zeta)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve": {"default": "elliptic_f5_weierstrass"},
                        "zeta_type": {
                            "type": "string",
                            "enum": [
                                "curve_hasse_weil",
                                "jacobian_class_group",
                                "fermat_hypersurface",
                                "riemann_dirichlet",
                                "ihara_graph",
                            ],
                        },
                        "field_p": {"type": "integer"},
                        "field_power_a": {"type": "integer"},
                        "extension_r": {"type": "integer", "default": 1},
                        "genus": {"type": "integer"},
                        "degree_d": {"type": "integer"},
                        "weierstrass_coeffs": {"type": "array", "items": {"type": "integer"}},
                        "fermat_coeffs": {"type": "array", "items": {"type": "integer"}},
                        "plane_monomials": {"type": "array"},
                        "weil_coefficients": {"type": "array", "items": {"type": "integer"}},
                        "graph_edges": {"type": "array"},
                        "num_vertices": {"type": "integer"},
                        "zeta_variable_t": {"description": "Optional evaluation point T for Z_C(T) or Z_G(u)."},
                        "s_param": {"description": "Optional complex exponent s = sigma + i t."},
                        "truncation_qubits": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_zeta_function_subroutine",
                "description": (
                    "Compile a Zeta Functions subroutine (Kedlaya Jacobian HSP, zero-Toffoli Walsh-Pauli "
                    "Frobenius cohomology interferometer, purified DQC1 trace, Frobenius QPE, Fermat "
                    "Gauss/Jacobi sum, additive-character or Grover-QAE point counter, Q_C(T) LCU, "
                    "Borwein Primon Riemann/Dirichlet LCU, or Ihara graph walk) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve": {"default": "elliptic_f5_weierstrass"},
                        "zeta_type": {"type": "string"},
                        "field_p": {"type": "integer"},
                        "field_power_a": {"type": "integer"},
                        "extension_r": {"type": "integer", "default": 1},
                        "genus": {"type": "integer"},
                        "degree_d": {"type": "integer"},
                        "weierstrass_coeffs": {"type": "array", "items": {"type": "integer"}},
                        "fermat_coeffs": {"type": "array", "items": {"type": "integer"}},
                        "zeta_variable_t": {"description": "Optional evaluation point T."},
                        "s_param": {"description": "Optional complex exponent s."},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "truncation_qubits": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_zeta_function",
                "description": (
                    "Compile and execute Zeta Functions (Kedlaya Jacobian order & Weil polynomial "
                    "reconstruction, Frobenius cohomology point counting N_r, Fermat Gauss/Jacobi sums, "
                    "critical-line Riemann/Dirichlet zeta, or Ihara Ramanujan walks) on Qiskit or Cirq "
                    "simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "curve": {"default": "elliptic_f5_weierstrass"},
                        "zeta_type": {"type": "string"},
                        "field_p": {"type": "integer"},
                        "field_power_a": {"type": "integer"},
                        "extension_r": {"type": "integer", "default": 1},
                        "genus": {"type": "integer"},
                        "degree_d": {"type": "integer"},
                        "weierstrass_coeffs": {"type": "array", "items": {"type": "integer"}},
                        "fermat_coeffs": {"type": "array", "items": {"type": "integer"}},
                        "zeta_variable_t": {"description": "Optional evaluation point T."},
                        "s_param": {"description": "Optional complex exponent s."},
                        "truncation_qubits": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_group_representation",
                "description": (
                    "Analyze a Group Representations instance (S_n Young-Yamanouchi, A_n Clifford splitting, "
                    "U(d)/SU(d) Schur-Weyl & Gelfand-Tsetlin, SO(2m) chiral spinors, exterior Slater determinants, "
                    "or Kronecker / Littlewood-Richardson / Kostka / Plethysm / Character-Row-Sum multiplicities)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "s3_standard_2_1"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "symmetric_irrep_element",
                                "alternating_irrep_element",
                                "unitary_lie_irrep_element",
                                "orthogonal_spinor_element",
                                "exterior_fermionic_element",
                                "kronecker_coefficient",
                                "littlewood_richardson",
                                "kostka_number",
                                "plethysm_coefficient",
                                "character_row_sum",
                            ],
                        },
                        "partition": {"type": "array", "items": {"type": "integer"}},
                        "second_partition": {"type": "array", "items": {"type": "integer"}},
                        "third_partition": {"type": "array", "items": {"type": "integer"}},
                        "permutation": {"type": "array", "items": {"type": "integer"}},
                        "lie_rank_d": {"type": "integer"},
                        "orthogonal_dim": {"type": "integer"},
                        "spinor_chirality": {"type": "integer"},
                        "alternating_branch": {"type": "integer"},
                        "wedge_degree_k": {"type": "integer"},
                        "row_index": {"type": "integer"},
                        "col_index": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_group_representation_subroutine",
                "description": (
                    "Compile a Group Representations subroutine (Young-Yamanouchi direct, Beals S_n QFT, "
                    "A_n Clifford splitting, Bacon-Chuang-Harrow Schur transform, Gelfand-Tsetlin Lie direct, "
                    "zero-Toffoli Spin(2m) Majorana Givens, Clements fermionic matchgates, Jucys-Murphy GPE, "
                    "subgroup multiplicity GPE, or Grover-QAE) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "s3_standard_2_1"},
                        "problem_type": {"type": "string"},
                        "partition": {"type": "array", "items": {"type": "integer"}},
                        "second_partition": {"type": "array", "items": {"type": "integer"}},
                        "third_partition": {"type": "array", "items": {"type": "integer"}},
                        "permutation": {"type": "array", "items": {"type": "integer"}},
                        "lie_rank_d": {"type": "integer"},
                        "orthogonal_dim": {"type": "integer"},
                        "spinor_chirality": {"type": "integer"},
                        "alternating_branch": {"type": "integer"},
                        "wedge_degree_k": {"type": "integer"},
                        "row_index": {"type": "integer"},
                        "col_index": {"type": "integer"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_group_representation",
                "description": (
                    "Compile and execute Matrix Elements and Multiplicity Coefficients of Group Representations "
                    "(S_n, A_n, U(d), SU(d), SO(2m), Lambda^k U(d) matrix elements or Kronecker, "
                    "Littlewood-Richardson, Kostka, Plethysm, and Character-Row-Sum multiplicities) on Qiskit "
                    "or Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "s3_standard_2_1"},
                        "problem_type": {"type": "string"},
                        "partition": {"type": "array", "items": {"type": "integer"}},
                        "second_partition": {"type": "array", "items": {"type": "integer"}},
                        "third_partition": {"type": "array", "items": {"type": "integer"}},
                        "permutation": {"type": "array", "items": {"type": "integer"}},
                        "lie_rank_d": {"type": "integer"},
                        "orthogonal_dim": {"type": "integer"},
                        "spinor_chirality": {"type": "integer"},
                        "alternating_branch": {"type": "integer"},
                        "wedge_degree_k": {"type": "integer"},
                        "row_index": {"type": "integer"},
                        "col_index": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_lattice_filtering",
                "description": (
                    "Analyze Lattice Problems by Filtering (Chen-Liu-Zhandry S|LWE> & C|LWE> Gram-Schmidt "
                    "filtering, rank-deficient Arora-Ge polynomial filtering, SIS^infty & binary F_3-SIS "
                    "primal-dual QFT_q^m reductions, EDCP -> S|LWE>, and Regev / Aharonov-Ta-Shma BDD coset overlaps)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "clz_slwe_uniform_q5_b1"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "slwe_linear_filtering",
                                "slwe_polynomial_filtering",
                                "sis_infty_duality",
                                "clwe_uncomputation",
                                "edcp_coset_filtering",
                                "bdd_coset_overlap",
                            ],
                        },
                        "dimension_n": {"type": "integer"},
                        "num_samples_m": {"type": "integer"},
                        "modulus_q": {"type": "integer"},
                        "bound_b": {"type": "integer"},
                        "error_profile": {"type": "string"},
                        "filter_shift_y": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_lattice_filtering_subroutine",
                "description": (
                    "Compile a Lattice Problems by Filtering subroutine (NGSO U_y filter, Fourier-diagonal "
                    "filter, 2D Householder filter, SIS^infty inverse-QFT_q^m, coherent secret uncomputation, "
                    "EDCP QFT filter, Aharonov-Ta-Shma coset swap, Regev dual-phase interferometer, dyadic "
                    "zero-Toffoli filter, or QAE) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "clz_slwe_uniform_q5_b1"},
                        "problem_type": {"type": "string"},
                        "dimension_n": {"type": "integer"},
                        "num_samples_m": {"type": "integer"},
                        "modulus_q": {"type": "integer"},
                        "bound_b": {"type": "integer"},
                        "error_profile": {"type": "string"},
                        "filter_shift_y": {"type": "integer"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_lattice_filtering",
                "description": (
                    "Compile and execute Lattice Problems by Filtering (S|LWE> Gram-Schmidt filtering, "
                    "SIS^infty & binary F_3-SIS primal-dual QFT_q^m sampling, C|LWE> secret uncomputation, "
                    "EDCP coset filtering, or Regev / Aharonov-Ta-Shma BDD coset-overlap witnesses) on Qiskit "
                    "or Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "clz_slwe_uniform_q5_b1"},
                        "problem_type": {"type": "string"},
                        "dimension_n": {"type": "integer"},
                        "num_samples_m": {"type": "integer"},
                        "modulus_q": {"type": "integer"},
                        "bound_b": {"type": "integer"},
                        "error_profile": {"type": "string"},
                        "filter_shift_y": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_electrical_resistance",
                "description": (
                    "Analyze Electrical Resistance networks (Kirchhoff voltages/currents, Joule power, "
                    "Thomson/Dirichlet/Foster/Matrix-Tree/Cheeger certifications, hypercubes up to 2^50+ "
                    "vertices, and Wang [210] / HHL [104] / Ito-Jeffery [280] quantum complexity bounds)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "network": {"default": "wheatstone_bridge_unbalanced"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "effective_resistance",
                                "dissipated_power",
                                "node_voltage",
                                "edge_current",
                                "foster_leverage_trace",
                                "st_connectivity_witness",
                            ],
                        },
                        "num_vertices": {"type": "integer"},
                        "edges": {"type": "array"},
                        "source_vertex": {"type": "integer"},
                        "target_vertex": {"type": "integer"},
                        "probe_vertices": {"type": "array", "items": {"type": "integer"}},
                        "probe_edge": {"type": "array", "items": {"type": "integer"}},
                        "cayley_dimension_q": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_electrical_resistance_subroutine",
                "description": (
                    "Compile an Electrical Resistance subroutine (Wang quantum walk, Ito-Jeffery span program, "
                    "HHL / Chebyshev-QSVT Laplacian solver, Thomson flow-state tomography, Walsh-Hadamard "
                    "hypercube Fourier circuit, Kron Schur-complement reducer, DQC1 Foster trace, or QAE) "
                    "into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "network": {"default": "wheatstone_bridge_unbalanced"},
                        "problem_type": {"type": "string"},
                        "num_vertices": {"type": "integer"},
                        "edges": {"type": "array"},
                        "source_vertex": {"type": "integer"},
                        "target_vertex": {"type": "integer"},
                        "probe_vertices": {"type": "array", "items": {"type": "integer"}},
                        "probe_edge": {"type": "array", "items": {"type": "integer"}},
                        "cayley_dimension_q": {"type": "integer"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_electrical_resistance",
                "description": (
                    "Compile and execute Electrical Resistance (effective resistance R_{s,t}, Joule power, "
                    "signed node voltages, signed edge currents, st-connectivity witness, or Foster trace) "
                    "on Qiskit or Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "network": {"default": "wheatstone_bridge_unbalanced"},
                        "problem_type": {"type": "string"},
                        "num_vertices": {"type": "integer"},
                        "edges": {"type": "array"},
                        "source_vertex": {"type": "integer"},
                        "target_vertex": {"type": "integer"},
                        "probe_vertices": {"type": "array", "items": {"type": "integer"}},
                        "probe_edge": {"type": "array", "items": {"type": "integer"}},
                        "cayley_dimension_q": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_discrete_log",
                "description": (
                    "Analyze Discrete-log instances (modular, elliptic-curve E(F_p), short-exponent Ekera [385], "
                    "semigroup preperiod/cycle/idempotent [203, 204], Hasse/Pohlig-Hellman/Pontryagin certifications, "
                    "2-adic lifting up to 2^42+, and Shor [82] / Roetteler et al. [432] quantum complexity bounds)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shor_mod7_primitive"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "modular_dlp",
                                "short_dlp",
                                "elliptic_curve_dlp",
                                "semigroup_dlp",
                                "hidden_linear_hsp",
                                "character_phase_witness",
                            ],
                        },
                        "modulus_n": {"type": "integer"},
                        "base_a": {"type": "integer"},
                        "target_b": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "curve_p": {"type": "integer"},
                        "curve_a": {"type": "integer"},
                        "curve_b": {"type": "integer"},
                        "base_point": {"type": "array", "items": {"type": "integer"}},
                        "target_point": {"type": "array", "items": {"type": "integer"}},
                        "semigroup_map": {"type": "array", "items": {"type": "integer"}},
                        "semigroup_start": {"type": "integer"},
                        "semigroup_target": {"type": "integer"},
                        "trial_exponent": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_discrete_log_subroutine",
                "description": (
                    "Compile a Discrete-log subroutine (Shor bivariate QFT, Kitaev character QPE, Ekera short-DLP, "
                    "Proos-Zalka / RNSL17 ECDLP, Childs-Ivanyos / Banin-Tsaban semigroup DLP, Boneh-Lipton radix-r HSP, "
                    "zero-Toffoli Pohlig-Hellman dyadic lifting, or Griffiths-Niu interferometer) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shor_mod7_primitive"},
                        "problem_type": {"type": "string"},
                        "modulus_n": {"type": "integer"},
                        "base_a": {"type": "integer"},
                        "target_b": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "curve_p": {"type": "integer"},
                        "curve_a": {"type": "integer"},
                        "curve_b": {"type": "integer"},
                        "base_point": {"type": "array", "items": {"type": "integer"}},
                        "target_point": {"type": "array", "items": {"type": "integer"}},
                        "semigroup_map": {"type": "array", "items": {"type": "integer"}},
                        "semigroup_start": {"type": "integer"},
                        "semigroup_target": {"type": "integer"},
                        "trial_exponent": {"type": "integer"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_discrete_log",
                "description": (
                    "Compile and execute Discrete-log (modular b = a^s mod N, elliptic-curve Q = [s]P, short-exponent "
                    "Ekera DLP, semigroup x^s = y, Boneh-Lipton hidden linear, or character witness) on Qiskit or Cirq "
                    "simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shor_mod7_primitive"},
                        "problem_type": {"type": "string"},
                        "modulus_n": {"type": "integer"},
                        "base_a": {"type": "integer"},
                        "target_b": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "curve_p": {"type": "integer"},
                        "curve_a": {"type": "integer"},
                        "curve_b": {"type": "integer"},
                        "base_point": {"type": "array", "items": {"type": "integer"}},
                        "target_point": {"type": "array", "items": {"type": "integer"}},
                        "semigroup_map": {"type": "array", "items": {"type": "integer"}},
                        "semigroup_start": {"type": "integer"},
                        "semigroup_target": {"type": "integer"},
                        "trial_exponent": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_factoring",
                "description": (
                    "Analyze Factoring instances (prime-power factorization up to 2^64+, Shor [82, 125] good-base "
                    "CRT probabilities, Ekera-Hastad [384] / Gidney-Ekera [431] RSA-2048 bounds, Grosshans [271] "
                    "safe-semiprime single-query identities, Regev O(n^{3/2}) lattice bounds, GEECM [366], and Harvey-Hittmeir [542])."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shor_15_canonical"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "prime_factorization",
                                "rsa_semiprime",
                                "safe_semiprime",
                                "small_factor_ecm",
                                "multidimensional_lattice",
                                "dqc1_gcd_trace_witness",
                            ],
                        },
                        "integer_n": {"type": "integer"},
                        "base_a": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "regev_roots": {"type": "array", "items": {"type": "integer"}},
                        "ecm_smooth_bound": {"type": "integer"},
                        "trial_exponent": {"type": "integer"},
                        "error_budget": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_factoring_subroutine",
                "description": (
                    "Compile a Factoring subroutine (Shor order-finding QFT, Kitaev character QPE, Ekera-Hastad "
                    "short-DLP, Grosshans safe-semiprime, Regev multidimensional Gaussian lattice, Grover-ECM, "
                    "BBM smooth sieve, zero-Toffoli CNOT involution, DQC1 GCD trace, or residue witness) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shor_15_canonical"},
                        "problem_type": {"type": "string"},
                        "integer_n": {"type": "integer"},
                        "base_a": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "regev_roots": {"type": "array", "items": {"type": "integer"}},
                        "ecm_smooth_bound": {"type": "integer"},
                        "trial_exponent": {"type": "integer"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_factoring",
                "description": (
                    "Compile and execute Factoring (Shor [82, 125], Kitaev, Ekera-Hastad [384], Grosshans [271], "
                    "Regev lattice, Grover-ECM [366], BBM [386], CNOT involution, or DQC1 GCD trace) on Qiskit or "
                    "Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "shor_15_canonical"},
                        "problem_type": {"type": "string"},
                        "integer_n": {"type": "integer"},
                        "base_a": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "regev_roots": {"type": "array", "items": {"type": "integer"}},
                        "ecm_smooth_bound": {"type": "integer"},
                        "trial_exponent": {"type": "integer"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_pells_equation",
                "description": (
                    "Analyze Pell's Equation x^2 - d y^2 = 1 instances (exact continued fractions, telescopic "
                    "regulator R = ln(x_1 + y_1 sqrt(d)), unique rounded identifier floor(R + 1/2), negative Pell "
                    "solvability, maximal-order units, Principal Ideal / Buchmann-Williams distances, factoring-via-Pell "
                    "midpoint reductions, and parametric 4096+ bit Richaud-Degert & Hallgren [49] / Schmidt [131] bounds)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "pell_d2_silver_ratio"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "pell_regulator",
                                "negative_pell",
                                "principal_ideal_distance",
                                "factoring_via_pell",
                                "fundamental_unit_ring_of_integers",
                                "regulator_phase_witness",
                            ],
                        },
                        "discriminant_d": {"type": "integer"},
                        "bit_length_n": {"type": "integer"},
                        "target_ideal_p": {"type": "integer"},
                        "target_ideal_q": {"type": "integer"},
                        "target_ideal_step": {"type": "integer"},
                        "solution_modulus": {"type": "integer", "default": 1000000007},
                        "error_budget": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_pells_equation_subroutine",
                "description": (
                    "Compile a Pell's Equation subroutine (Hallgren [49] irrational-period Abelian HSP QFT, "
                    "Schmidt [131] low-qubit HSP, Kitaev clean-ancilla infrastructure QPE, bivariate Principal Ideal "
                    "HSP [49, 329], factoring-via-Pell midpoint QFT, negative-Pell parity QPE, Discrete-Gaussian "
                    "log-unit lattice QFT, zero-Toffoli Richaud-Degert dyadic circuit, DQC1 trace, or semiclassical "
                    "interferometer) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "pell_d2_silver_ratio"},
                        "problem_type": {"type": "string"},
                        "discriminant_d": {"type": "integer"},
                        "target_ideal_p": {"type": "integer"},
                        "target_ideal_q": {"type": "integer"},
                        "target_ideal_step": {"type": "integer"},
                        "trial_wavevector": {"type": "number"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_pells_equation",
                "description": (
                    "Compile and execute Pell's Equation (Hallgren [49] irrational-period QFT, Schmidt [131] "
                    "compressed HSP, Kitaev infrastructure QPE, Principal Ideal / Buchmann-Williams DLP [49, 329], "
                    "factoring-via-Pell, negative Pell, Richaud-Degert dyadic, or DQC1 trace) on Qiskit or Cirq "
                    "simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "pell_d2_silver_ratio"},
                        "problem_type": {"type": "string"},
                        "discriminant_d": {"type": "integer"},
                        "target_ideal_p": {"type": "integer"},
                        "target_ideal_q": {"type": "integer"},
                        "target_ideal_step": {"type": "integer"},
                        "trial_wavevector": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_principal_ideal",
                "description": (
                    "Analyze Principal Ideal instances across Z[sqrt(d)] (invertibility, principality I = alpha Z[sqrt(d)], "
                    "canonical generator alpha = u + v sqrt(d), unique rounded log-generator floor(ln(alpha) + 1/2)), "
                    "Biasse-Song [329] arbitrary-degree number-field S-unit HNF lattices, CDPR16 cyclotomic short-generator "
                    "Babai CVP, imaginary-quadratic Cornacchia norms, Factoring <= Pell <= PIP reductions, and 4096+ bit bounds."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "pip_d13_principal_gen"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "real_quadratic_pip",
                                "arbitrary_degree_pip",
                                "cyclotomic_short_pip",
                                "imaginary_quadratic_pip",
                                "factoring_via_pip",
                                "generator_phase_witness",
                            ],
                        },
                        "discriminant_d": {"type": "integer"},
                        "bit_length_n": {"type": "integer"},
                        "ideal_p": {"type": "integer"},
                        "ideal_q": {"type": "integer"},
                        "generator_u": {"type": "integer"},
                        "generator_v": {"type": "integer"},
                        "target_ideal_step": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "solution_modulus": {"type": "integer", "default": 1000000007},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_principal_ideal_subroutine",
                "description": (
                    "Compile a Principal Ideal subroutine (Hallgren [49] bivariate PIP HSP, Schmidt [131] low-qubit "
                    "reduced-form PIP, Kitaev clean-ancilla shift-eigenstate QPE, Biasse-Song [329] arbitrary-degree "
                    "S-unit HSP, CDPR16 cyclotomic short-generator PIP, Factoring <= Pell <= PIP reduction, "
                    "imaginary-quadratic class HSP, zero-Toffoli dyadic circuit, DQC1 trace, or semiclassical "
                    "interferometer) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "pip_d13_principal_gen"},
                        "problem_type": {"type": "string"},
                        "discriminant_d": {"type": "integer"},
                        "ideal_p": {"type": "integer"},
                        "ideal_q": {"type": "integer"},
                        "target_ideal_step": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "trial_wavevector": {"type": "number"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_principal_ideal",
                "description": (
                    "Compile and execute Principal Ideal (Hallgren [49] bivariate PIP, Schmidt [131] reduced-form PIP, "
                    "Kitaev shift-eigenstate QPE, Biasse-Song [329] arbitrary-degree S-unit PIP, CDPR16 cyclotomic "
                    "short-generator PIP, Factoring <= Pell <= PIP, imaginary-quadratic class HSP, dyadic, or DQC1) "
                    "on Qiskit or Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "pip_d13_principal_gen"},
                        "problem_type": {"type": "string"},
                        "discriminant_d": {"type": "integer"},
                        "ideal_p": {"type": "integer"},
                        "ideal_q": {"type": "integer"},
                        "target_ideal_step": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "trial_wavevector": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_unit_group",
                "description": (
                    "Analyze Unit Group instances O_K^* ~= mu(K) x Z^r across real-quadratic maximal orders, "
                    "complex & totally-real cubics, EHKS [213] arbitrary-degree number fields, cyclotomic circular "
                    "units, torsion roots of unity, Dirichlet log-unit & dual lattices, Kuroda/Hasse/Zimmert theorems, "
                    "and 4096+ bit / degree-128+ complexity bounds."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "unit_q_sqrt5_golden"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "real_quadratic_unit_group",
                                "cubic_unit_group",
                                "arbitrary_degree_unit_group",
                                "cyclotomic_unit_group",
                                "torsion_roots_of_unity",
                                "regulator_phase_witness",
                            ],
                        },
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "quadratic_radicand_d": {"type": "integer"},
                        "field_discriminant": {"type": "integer"},
                        "bit_length_n": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "solution_modulus": {"type": "integer", "default": 1000000007},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_unit_group_subroutine",
                "description": (
                    "Compile a Unit Group subroutine (Hallgren [50] constant-degree irrational period-lattice HSP, "
                    "Schmidt & Vollmer [116] coarse Voronoi HSP, EHKS [213] arbitrary-degree Strided-Gaussian HSP, "
                    "Biasse & Song [329] S-unit valuation-kernel HSP, cyclotomic circular-unit QFT, Kitaev character "
                    "QPE, torsion roots-of-unity QPE, zero-Toffoli dyadic circuit, DQC1 trace, or semiclassical "
                    "interferometer) into OpenQASM 2/3 or LLVM QIR."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "unit_q_sqrt5_golden"},
                        "problem_type": {"type": "string"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "quadratic_radicand_d": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "trial_wavevector": {"type": "number"},
                        "evaluation_angle": {"description": "Optional numeric or symbolic angle."},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_unit_group",
                "description": (
                    "Compile and execute Unit Group (Hallgren [50], Schmidt-Vollmer [116], EHKS [213] Strided-Gaussian "
                    "HSP, Biasse-Song [329] S-unit kernel, cyclotomic circular-unit QFT, Kitaev character QPE, torsion "
                    "QPE, dyadic, or DQC1) on Qiskit or Cirq simulators with optional noise and ZNE mitigation."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "unit_q_sqrt5_golden"},
                        "problem_type": {"type": "string"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "quadratic_radicand_d": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "trial_wavevector": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_class_group",
                "description": (
                    "Scalable algebraic-number-theoretic analyzer for Class Group (`class_group`): "
                    "returns exact Gauss reduced binary quadratic forms, Smith Normal Form (SNF) "
                    "invariant factors, class number h_K, genus 2-rank, Minkowski/Bach GRH bounds, "
                    "and Hallgren [50] / Biasse-Song [329] / Schmidt-Vollmer [116] superpolynomial "
                    "complexity profiles up to cryptographic 2048-bit & arbitrary-degree fields."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "iq_disc_neg23_h3"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "imaginary_quadratic_class_group",
                                "real_quadratic_class_group",
                                "noncyclic_class_group",
                                "cubic_class_group",
                                "arbitrary_degree_class_group",
                                "cyclotomic_class_group",
                                "class_character_witness",
                            ],
                        },
                        "method": {"type": "string", "default": "auto"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "field_discriminant": {"type": "integer"},
                        "bit_length_n": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "target_error": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_class_group_subroutine",
                "description": (
                    "Compile a reusable Class Group (`class_group`) quantum subroutine across Qiskit, "
                    "Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0 or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "iq_disc_neg23_h3"},
                        "problem_type": {"type": "string"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "field_discriminant": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "evaluation_angle": {"type": "number"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-3},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_class_group",
                "description": (
                    "Compile and execute a Class Group (`class_group`) quantum subroutine (Hallgren [50], "
                    "Biasse & Song [329], Schmidt & Vollmer [116], Gauss form QPE, non-cyclic 2-register "
                    "HSP, clean-ancilla character QPE, zero-Toffoli dyadic, DQC1 trace, or interferometer)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "iq_disc_neg23_h3"},
                        "problem_type": {"type": "string"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "field_discriminant": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "evaluation_angle": {"type": "number"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-3},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                    },
                },
            },
            {
                "name": "analyze_gauss_sums",
                "description": (
                    "Scalable number-theoretic & quantum-complexity analyzer for Gauss Sums (`gauss_sums`): "
                    "evaluates exact finite-field F_{p^r} and finite-ring unit (Z/NZ)^* Gauss sums, Weil |G|=sqrt(q) "
                    "magnitudes, Gauss quadratic signs, Davenport-Hasse lifts, Ramanujan sums, DLP <=_P GaussSum [90], "
                    "Geraci-Lidar [47] Potts/McEliece weights, and Tal [620, 621] cyclotomic Jacobi modular factorials."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "f5_quartic_primitive"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "prime_field_gauss_sum",
                                "extension_field_gauss_sum",
                                "finite_ring_unit_gauss_sum",
                                "discrete_log_via_gauss_sum",
                                "potts_cyclic_gauss_partition",
                                "modular_factorial_jacobi_sum",
                                "gauss_phase_witness",
                            ],
                        },
                        "method": {"type": "string", "default": "auto"},
                        "field_p": {"type": "integer"},
                        "extension_r": {"type": "integer"},
                        "irreducible_poly": {"type": "array", "items": {"type": "integer"}},
                        "ring_modulus_n": {"type": "integer"},
                        "bit_length_n": {"type": "integer"},
                        "multiplicative_index_k": {"type": "integer"},
                        "additive_shift_a": {"type": "integer"},
                        "dlp_target_b": {"type": "integer"},
                        "factorial_n": {"type": "integer"},
                        "factorial_divisor_d": {"type": "integer"},
                        "target_error": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_gauss_sums_subroutine",
                "description": (
                    "Compile a reusable Gauss Sums (`gauss_sums`) quantum subroutine across Qiskit, "
                    "Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0 or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "f5_quartic_primitive"},
                        "problem_type": {"type": "string"},
                        "field_p": {"type": "integer"},
                        "extension_r": {"type": "integer"},
                        "ring_modulus_n": {"type": "integer"},
                        "multiplicative_index_k": {"type": "integer"},
                        "additive_shift_a": {"type": "integer"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-3},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_gauss_sums",
                "description": (
                    "Compile and execute a Gauss Sums (`gauss_sums`) quantum subroutine (van Dam & Seroussi [90], "
                    "GF(2^r) trace-dual H^r, finite-ring unit QPE, DLP <=_P GaussSum, Geraci & Lidar [47] Potts, "
                    "Tal [620] Jacobi modular factorials, clean-ancilla QPE, dyadic, DQC1, or interferometer)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "f5_quartic_primitive"},
                        "problem_type": {"type": "string"},
                        "field_p": {"type": "integer"},
                        "extension_r": {"type": "integer"},
                        "ring_modulus_n": {"type": "integer"},
                        "multiplicative_index_k": {"type": "integer"},
                        "additive_shift_a": {"type": "integer"},
                        "dlp_target_b": {"type": "integer"},
                        "factorial_n": {"type": "integer"},
                        "factorial_divisor_d": {"type": "integer"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-3},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                    },
                },
            },
            {
                "name": "analyze_structured_lattices",
                "description": (
                    "Scalable algebraic-number-theoretic & quantum-complexity analyzer for Algebraically Structured "
                    "Lattice Problems (`structured_lattices`): evaluates canonical Minkowski covolumes "
                    "det(psi(I)) = N(I)*sqrt(|Delta_K|), AM-GM & Minkowski bounds, CDPR16 [596] cyclotomic log-unit "
                    "Babai CVP short-generator recovery, CDW21 [597] Stickelberger class relations, BR20 [600] "
                    "Twisted-PHS Ostrowski product formula, and rank-k O_K-module Steinitz covolumes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "cyc_m8_short_generator"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "cyclotomic_short_generator",
                                "cyclotomic_ideal_svp",
                                "number_field_phs_ideal_svp",
                                "module_lattice_svp",
                                "stickelberger_class_relation",
                                "lattice_theta_phase_witness",
                            ],
                        },
                        "method": {"type": "string", "default": "auto"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "degree_n": {"type": "integer"},
                        "module_rank_k": {"type": "integer"},
                        "field_discriminant": {"type": "integer"},
                        "ideal_norm": {"type": "integer"},
                        "twist_parameter": {"type": "number", "default": 1.0},
                        "preprocessing_tradeoff": {"type": "number", "default": 0.5},
                        "target_error": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "compile_structured_lattices_subroutine",
                "description": (
                    "Compile a reusable Algebraically Structured Lattice Problems (`structured_lattices`) "
                    "quantum subroutine across Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "cyc_m8_short_generator"},
                        "problem_type": {"type": "string"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "module_rank_k": {"type": "integer"},
                        "twist_parameter": {"type": "number", "default": 1.0},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-3},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_structured_lattices",
                "description": (
                    "Compile and execute an Algebraically Structured Lattice Problems (`structured_lattices`) "
                    "quantum subroutine (CDPR16 [596] cyclotomic short-generator HSP, CDW21 [597] Stickelberger HSP, "
                    "Biasse & Song [329] S-unit HSP, PHS19 [598] & Twisted-PHS [600] QPE, rank-k module filtration, "
                    "clean-ancilla QPE, dyadic, DQC1, or interferometer)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "cyc_m8_short_generator"},
                        "problem_type": {"type": "string"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "defining_polynomial": {"type": "array", "items": {"type": "integer"}},
                        "module_rank_k": {"type": "integer"},
                        "twist_parameter": {"type": "number", "default": 1.0},
                        "preprocessing_tradeoff": {"type": "number", "default": 0.5},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-3},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                    },
                },
            },
            {
                "name": "analyze_linear_systems",
                "description": (
                    "Scalable spectral, Moore-Penrose, SPAI-preconditioning, and quantum-vs-dequantized "
                    "complexity analyzer for Linear Systems (`linear_systems`): evaluates exact f(A)b, "
                    "<x|M|x>, <c|f(A)|b>, (1/N)Tr(f(A)), Moore-Penrose & Kantorovich theorems, Clader [249] "
                    "SPAI condition reduction, and Aaronson [246] / CGL-GST-BT [421, 644, 677, 678] dequantization profiles."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "hhl_dyadic_spd_4"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "solution_state_expectation",
                                "bilinear_overlap",
                                "least_squares_moore_penrose",
                                "preconditioned_spai_scattering",
                                "solution_norm_witness",
                                "dqc1_resolvent_trace",
                                "spectral_propagator_witness",
                            ],
                        },
                        "matrix_function": {
                            "type": "string",
                            "enum": [
                                "inverse",
                                "moore_penrose",
                                "tikhonov_ridge",
                                "shifted_resolvent",
                                "inverse_square_root",
                            ],
                        },
                        "matrix_a": {"description": "Optional dense/sparse 2D matrix A."},
                        "rhs_b": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "walsh_c0": {"type": "number"},
                        "walsh_x_weights": {"type": "array", "items": {"type": "number"}},
                        "circulant_first_row": {"type": "array", "items": {"type": "number"}},
                        "tikhonov_mu": {"type": "number"},
                        "resolvent_shift_z": {"type": "number"},
                        "spai_max_nnz_per_row": {"type": "integer", "default": 2},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_linear_systems_subroutine",
                "description": (
                    "Compile a reusable Linear Systems (`linear_systems`) quantum subroutine across "
                    "Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "hhl_dyadic_spd_4"},
                        "problem_type": {"type": "string"},
                        "matrix_function": {"type": "string"},
                        "matrix_a": {"description": "Optional 2D matrix A."},
                        "rhs_b": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "walsh_c0": {"type": "number"},
                        "walsh_x_weights": {"type": "array", "items": {"type": "number"}},
                        "circulant_first_row": {"type": "array", "items": {"type": "number"}},
                        "tikhonov_mu": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-5},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_linear_systems",
                "description": (
                    "Compile and execute a Linear Systems (`linear_systems`) quantum subroutine "
                    "(HHL [104], Ambainis VTAA [138], CKS Chebyshev LCU [263], GSLW QSVT Moore-Penrose [433], "
                    "Costa Optimal Discrete Adiabatic [494], Clader SPAI [249], Wossnig Dense QSVE [402], "
                    "Circulant/Walsh [297], or Ta-Shma BQL Trace [220])."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "hhl_dyadic_spd_4"},
                        "problem_type": {"type": "string"},
                        "matrix_function": {"type": "string"},
                        "matrix_a": {"description": "Optional 2D matrix A."},
                        "rhs_b": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "walsh_c0": {"type": "number"},
                        "walsh_x_weights": {"type": "array", "items": {"type": "number"}},
                        "circulant_first_row": {"type": "array", "items": {"type": "number"}},
                        "tikhonov_mu": {"type": "number"},
                        "spai_max_nnz_per_row": {"type": "integer", "default": 2},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-5},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_linear_differential_equations",
                "description": (
                    "Scalable Duhamel/Liouville/Lumer-Phillips/LCHS/Oscillator/FEM stability and "
                    "complexity analyzer for Solving Linear Differential Equations (`solving_linear_differential_equations` / "
                    "`linear_differential_equations`): evaluates exact x(T) = exp(AT)x(0) + phi_1(AT)Tb, "
                    "<x(T)|M|x(T)>, <c, x(T)>, (1/N)Tr(exp(AT)), coupled-oscillator energy conservation [440], "
                    "and Berry [156] / BCOW [410] / Low-Su [459] / Linden et al. [446] complexity profiles."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "inhomogeneous_damped_spiral_4"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "inhomogeneous_ode_state_expectation",
                                "solution_bilinear_overlap",
                                "coupled_harmonic_oscillators",
                                "hyperbolic_wave_equation",
                                "elliptic_helmholtz_fem",
                                "compressed_gaussian_shadow_dynamics",
                                "dqc1_propagator_trace",
                                "spectral_propagator_witness",
                            ],
                        },
                        "generator_a": {"description": "Optional N x N ODE generator matrix A."},
                        "initial_x0": {"type": "array", "items": {"type": "number"}},
                        "forcing_b": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "evolution_time": {"type": "number"},
                        "oscillator_masses": {"type": "array", "items": {"type": "number"}},
                        "oscillator_wall_springs": {"type": "array", "items": {"type": "number"}},
                        "walsh_gamma_decay": {"type": "number"},
                        "walsh_diffusion_weights": {"type": "array", "items": {"type": "number"}},
                        "circulant_first_row": {"type": "array", "items": {"type": "number"}},
                        "wave_speed": {"type": "number"},
                        "error_budget": {"type": "number", "default": 1e-5},
                    },
                },
            },
            {
                "name": "compile_linear_differential_equations_subroutine",
                "description": (
                    "Compile a reusable Solving Linear Differential Equations (`linear_differential_equations`) "
                    "quantum subroutine across Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "inhomogeneous_damped_spiral_4"},
                        "problem_type": {"type": "string"},
                        "generator_a": {"description": "Optional N x N ODE generator matrix A."},
                        "initial_x0": {"type": "array", "items": {"type": "number"}},
                        "forcing_b": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "evolution_time": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-5},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_linear_differential_equations",
                "description": (
                    "Compile and execute a Solving Linear Differential Equations (`linear_differential_equations`) "
                    "quantum subroutine (Berry [156], BCOW Taylor [410], Low-Su QEP/LCHS [459], Babbush Coupled "
                    "Oscillators [440], Costa Wave [369], Childs-Liu Spectral [416, 442], Time-Marching, "
                    "Clader-Montanaro FEM [249, 296], Compressed Gaussian/Shadow [512, 513, 514], or DQC1 Trace [446])."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "inhomogeneous_damped_spiral_4"},
                        "problem_type": {"type": "string"},
                        "generator_a": {"description": "Optional N x N ODE generator matrix A."},
                        "initial_x0": {"type": "array", "items": {"type": "number"}},
                        "forcing_b": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "evolution_time": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-5},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_nonlinear_differential_equations",
                "description": (
                    "Scalable Carleman / Krovi log-norm / BBGKY NLSE / Vlasov Hermite / SDE-MLMC / "
                    "Turbulent-PDF / Garman Black-Scholes analyzer for Solving Nonlinear Differential Equations "
                    "(`solving_nonlinear_differential_equations` / `nonlinear_differential_equations`): "
                    "evaluates R < 1 Carleman convergence [426, 441, 434], non-diagonalizable log-norm contraction, "
                    "supercritical norm-growth barriers, Cole-Hopf Burgers, BBGKY trace distance [427], and QAE speedups [443-450]."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "carleman_dissipative_quadratic_2"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "dissipative_quadratic_ode_state",
                                "solution_bilinear_overlap",
                                "reaction_diffusion_nonlinear_pde",
                                "nonlinear_schrodinger_mean_field",
                                "vlasov_poisson_plasma_pde",
                                "stochastic_sde_mlmc_payoff",
                                "turbulent_reacting_flow_pdf",
                                "black_scholes_option_ite",
                                "dqc1_carleman_propagator_trace",
                            ],
                        },
                        "linear_f1": {"description": "Optional N x N linear ODE generator F_1."},
                        "quadratic_f2": {"description": "Optional N x N^2 quadratic coupling F_2."},
                        "driving_f0": {"type": "array", "items": {"type": "number"}},
                        "initial_u0": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "evolution_time": {"type": "number"},
                        "nlse_coupling_g": {"type": "number"},
                        "vlasov_wavevector_k": {"type": "number"},
                        "vlasov_plasma_freq_wp": {"type": "number"},
                        "bs_volatility_sigma": {"type": "number"},
                        "bs_risk_free_rate_r": {"type": "number"},
                        "error_budget": {"type": "number", "default": 1e-5},
                    },
                },
            },
            {
                "name": "compile_nonlinear_differential_equations_subroutine",
                "description": (
                    "Compile a reusable Solving Nonlinear Differential Equations (`nonlinear_differential_equations`) "
                    "quantum subroutine across Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "carleman_dissipative_quadratic_2"},
                        "problem_type": {"type": "string"},
                        "linear_f1": {"description": "Optional N x N linear ODE generator F_1."},
                        "quadratic_f2": {"description": "Optional N x N^2 quadratic coupling F_2."},
                        "driving_f0": {"type": "array", "items": {"type": "number"}},
                        "initial_u0": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "evolution_time": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "carleman_order": {"type": "integer", "default": 3},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-5},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_nonlinear_differential_equations",
                "description": (
                    "Compile and execute a Solving Nonlinear Differential Equations (`nonlinear_differential_equations`) "
                    "quantum subroutine (Liu et al. Carleman Euler [426], Krovi Carleman Taylor [441], Liu et al. "
                    "Reaction-Diffusion LCHS [434], Lloyd NLSE BBGKY [427], Leyton-Osborne [411], Engel Vlasov [417], "
                    "An SDE MLMC QAE [443], Xu Turbulent PDF QAE [444, 445], Gonzalez-Conde Black-Scholes ITE [449], or DQC1 Trace)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "carleman_dissipative_quadratic_2"},
                        "problem_type": {"type": "string"},
                        "linear_f1": {"description": "Optional N x N linear ODE generator F_1."},
                        "quadratic_f2": {"description": "Optional N x N^2 quadratic coupling F_2."},
                        "driving_f0": {"type": "array", "items": {"type": "number"}},
                        "initial_u0": {"type": "array", "items": {"type": "number"}},
                        "probe_c": {"type": "array", "items": {"type": "number"}},
                        "evolution_time": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "carleman_order": {"type": "integer", "default": 3},
                        "mean_field_copies": {"type": "integer", "default": 3},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-5},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_spectral_sums",
                "description": (
                    "Scalable spectral-sum, log-determinant, inverse-trace, Von Neumann entropy, Schatten p-norm, "
                    "and Kirchhoff spanning-tree / triangle analyzer for Estimating Determinants and Other Spectral "
                    "Sums (`estimating_determinants_and_other_spectral_sums` / `spectral_sums`): certifies Hadamard, "
                    "AM-GM/HM-AM Jensen, Jacobi derivative, and Kirchhoff rank-completion theorems up to N = 2^50+ "
                    "and compares GLM [528] QPE vs Luongo-Shao [527] QSVT+QAE vs classical SLQ complexity."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "glm_dyadic_spd_4"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "log_determinant",
                                "trace_inverse",
                                "von_neumann_entropy",
                                "schatten_p_norm",
                                "exponential_partition_trace",
                                "spanning_tree_log_count",
                                "triangle_count_trace",
                                "dqc1_characteristic_trace",
                            ],
                        },
                        "matrix": {"description": "Optional dense/sparse matrix or PauliHamiltonian dict."},
                        "adjacency_matrix": {"description": "Optional graph adjacency matrix."},
                        "dimension_n": {"type": "integer"},
                        "row_sparsity": {"type": "integer"},
                        "schatten_p": {"type": "number"},
                        "inverse_temperature_beta": {"type": "number"},
                        "mass_shift_mu": {"type": "number"},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_spectral_sums_subroutine",
                "description": (
                    "Compile a reusable Estimating Determinants and Other Spectral Sums (`spectral_sums`) "
                    "quantum subroutine across Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "glm_dyadic_spd_4"},
                        "problem_type": {"type": "string"},
                        "matrix": {"description": "Optional explicit matrix."},
                        "adjacency_matrix": {"description": "Optional graph adjacency matrix."},
                        "schatten_p": {"type": "number"},
                        "inverse_temperature_beta": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "qpe_precision_bits": {"type": "integer", "default": 4},
                        "chebyshev_degree": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_spectral_sums",
                "description": (
                    "Compile and execute an Estimating Determinants and Other Spectral Sums (`spectral_sums`) "
                    "quantum subroutine (Giovannetti-Lloyd-Maccone QPE spectral sampling [528], Luongo-Shao QSVT "
                    "Chebyshev trace [527], Mercator LCU [244], Schwinger-Frullani heat kernels [307], "
                    "Jordan-Wielandt singular-value QSVT [104, 433], Kirchhoff spanning-tree minors, Von Neumann "
                    "entropy, Walsh/QFT diagonalizers [297], coherent Grover-QAE [18], or DQC1 purified traces)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "glm_dyadic_spd_4"},
                        "problem_type": {"type": "string"},
                        "matrix": {"description": "Optional explicit matrix."},
                        "adjacency_matrix": {"description": "Optional graph adjacency matrix."},
                        "schatten_p": {"type": "number"},
                        "inverse_temperature_beta": {"type": "number"},
                        "evaluation_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "qpe_precision_bits": {"type": "integer", "default": 4},
                        "chebyshev_degree": {"type": "integer"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_decoded_quantum_interferometry",
                "description": (
                    "Scalable Krawtchouk/Jacobi semicircle, Reed-Solomon OPI, Koetter-Vardy soft-decoding, "
                    "Tanner-graph Belief Propagation, Hermitian AG HOPI, Parekh MaxCut cycle-space, and "
                    "Hamiltonian DQI analyzer for Optimization by Decoded Quantum Interferometry "
                    "(`optimization_by_decoded_quantum_interferometry` / `decoded_quantum_interferometry`)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "max_xorsat_parity_4x3"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "max_xorsat",
                                "optimal_polynomial_intersection",
                                "max_linsat",
                                "ldpc_sparse_xorsat",
                                "hermitian_ag_hopi",
                                "maxcut_graph_dqi",
                                "hamiltonian_dqi_gibbs",
                            ],
                        },
                        "constraint_matrix": {"description": "Optional F_p constraint matrix B."},
                        "target_vector": {"description": "Optional target vector v."},
                        "acceptance_sets": {"description": "Optional list of F_p acceptance sets F_i."},
                        "evaluation_points": {"description": "Optional Reed-Solomon evaluation points."},
                        "graph_edges": {"description": "Optional graph edge list for MaxCut."},
                        "pauli_terms": {"description": "Optional signed Pauli terms for Hamiltonian DQI."},
                        "field_p": {"type": "integer"},
                        "subset_size_r": {"type": "integer"},
                        "num_constraints_m": {"type": "integer"},
                        "num_variables_n": {"type": "integer"},
                        "decoding_radius_ell": {"type": "integer"},
                        "inverse_temperature_beta": {"type": "number"},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_decoded_quantum_interferometry_subroutine",
                "description": (
                    "Compile a reusable Optimization by Decoded Quantum Interferometry (`decoded_quantum_interferometry`) "
                    "quantum subroutine across Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "max_xorsat_parity_4x3"},
                        "problem_type": {"type": "string"},
                        "constraint_matrix": {"description": "Optional F_p constraint matrix B."},
                        "target_vector": {"description": "Optional target vector v."},
                        "acceptance_sets": {"description": "Optional list of F_p acceptance sets F_i."},
                        "evaluation_points": {"description": "Optional Reed-Solomon evaluation points."},
                        "graph_edges": {"description": "Optional graph edge list for MaxCut."},
                        "pauli_terms": {"description": "Optional signed Pauli terms for Hamiltonian DQI."},
                        "field_p": {"type": "integer"},
                        "subset_size_r": {"type": "integer"},
                        "decoding_radius_ell": {"type": "integer"},
                        "inverse_temperature_beta": {"type": "number"},
                        "weight_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_decoded_quantum_interferometry",
                "description": (
                    "Compile and execute an Optimization by Decoded Quantum Interferometry (`decoded_quantum_interferometry`) "
                    "quantum subroutine (Jordan et al. [453] Max-XORSAT, Reed-Solomon OPI & LDPC Belief Propagation, "
                    "Chailloux-Tillich [534] Koetter-Vardy soft decoders, Gu-Jordan [547] Hermitian AG HOPI, "
                    "Parekh [545] MaxCut cycle decoding, Schmidhuber et al. [546] Hamiltonian DQI Pauli Gibbs, "
                    "Yamakawa-Zhandry [455] full-rank DQI, Grover-QAE [18], or Jacobi interferometers)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "max_xorsat_parity_4x3"},
                        "problem_type": {"type": "string"},
                        "constraint_matrix": {"description": "Optional F_p constraint matrix B."},
                        "target_vector": {"description": "Optional target vector v."},
                        "acceptance_sets": {"description": "Optional list of F_p acceptance sets F_i."},
                        "evaluation_points": {"description": "Optional Reed-Solomon evaluation points."},
                        "graph_edges": {"description": "Optional graph edge list for MaxCut."},
                        "pauli_terms": {"description": "Optional signed Pauli terms for Hamiltonian DQI."},
                        "field_p": {"type": "integer"},
                        "subset_size_r": {"type": "integer"},
                        "decoding_radius_ell": {"type": "integer"},
                        "inverse_temperature_beta": {"type": "number"},
                        "weight_angle": {"type": "number"},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "analyze_quantum_approximate_optimization",
                "description": (
                    "Scalable Wang-Hadfield-FGG p=1 closed-form MaxCut, Jordan-Wigner ring-of-disagreements, "
                    "bounded-occurrence Max-E3LIN2, Shaydulin LABS sidelobe/merit-factor, Boulebnane k-SAT, "
                    "Farhi-Gutmann-Ranard-Villalonga high-girth 3-regular tree, Boulebnane spin-boson "
                    "Sherrington-Kirkpatrick, and Pontryagin bang-bang analyzer for Quantum Approximate "
                    "Optimization (`quantum_approximate_optimization` / `qaoa`)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "ring_of_disagreements_c4"},
                        "problem_type": {
                            "type": "string",
                            "enum": [
                                "maxcut",
                                "max_e3lin2",
                                "labs_merit_factor",
                                "boolean_ksat",
                                "high_girth_3regular_maxcut",
                                "maximum_independent_set",
                                "sherrington_kirkpatrick",
                                "hamming_constrained_bisection",
                            ],
                        },
                        "num_variables_n": {"type": "integer"},
                        "graph_edges": {"description": "Optional weighted graph edges [[u, v, w], ...]."},
                        "lin2_clauses": {"description": "Optional Max-E3LIN2 clauses [[[a,b,c], rhs, w], ...]."},
                        "ksat_clauses": {"description": "Optional Boolean k-SAT CNF clauses."},
                        "sk_couplings": {"description": "Optional Sherrington-Kirkpatrick couplings [[u, v, J], ...]."},
                        "hamming_weight_k": {"type": "integer"},
                        "depth_p": {"type": "integer"},
                        "gammas": {"type": "array", "items": {"type": "number"}},
                        "betas": {"type": "array", "items": {"type": "number"}},
                        "error_budget": {"type": "number", "default": 1e-4},
                    },
                },
            },
            {
                "name": "compile_quantum_approximate_optimization_subroutine",
                "description": (
                    "Compile a reusable Quantum Approximate Optimization (`quantum_approximate_optimization`) "
                    "quantum subroutine across Qiskit, Cirq, PennyLane, or Qrisp and export to OpenQASM 2.0/3.0, QIR, or resources."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "ring_of_disagreements_c4"},
                        "problem_type": {"type": "string"},
                        "num_variables_n": {"type": "integer"},
                        "graph_edges": {"description": "Optional weighted graph edges."},
                        "lin2_clauses": {"description": "Optional Max-E3LIN2 clauses."},
                        "ksat_clauses": {"description": "Optional Boolean k-SAT clauses."},
                        "sk_couplings": {"description": "Optional Sherrington-Kirkpatrick couplings."},
                        "hamming_weight_k": {"type": "integer"},
                        "depth_p": {"type": "integer"},
                        "gammas": {"type": "array", "items": {"type": "number"}},
                        "betas": {"type": "array", "items": {"type": "number"}},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "symbolic_parameters": {"type": "boolean", "default": False},
                        "export_format": {
                            "type": "string",
                            "enum": ["openqasm2", "openqasm3", "qir", "resources_only"],
                            "default": "openqasm2",
                        },
                    },
                },
            },
            {
                "name": "estimate_quantum_approximate_optimization",
                "description": (
                    "Compile and execute a Quantum Approximate Optimization (`quantum_approximate_optimization` / `qaoa`) "
                    "quantum subroutine (Farhi-Goldstone-Gutmann [242] MaxCut & [243, 300] Max-E3LIN2, Shaydulin et al. "
                    "[451] LABS quartic sidelobe QAOA, Boulebnane-Montanaro [476] Boolean k-SAT, Basso et al. [452] & "
                    "Farhi et al. [531] high-girth 3-regular tree QAOA, Boulebnane et al. [532] spin-boson SK, "
                    "Wecker et al. [301] pre-annealed ramps, Pontryagin [314] warm-start, XY Hamming-conserving, or Grover-QAOA)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instance": {"default": "ring_of_disagreements_c4"},
                        "problem_type": {"type": "string"},
                        "num_variables_n": {"type": "integer"},
                        "graph_edges": {"description": "Optional weighted graph edges."},
                        "lin2_clauses": {"description": "Optional Max-E3LIN2 clauses."},
                        "ksat_clauses": {"description": "Optional Boolean k-SAT clauses."},
                        "sk_couplings": {"description": "Optional Sherrington-Kirkpatrick couplings."},
                        "hamming_weight_k": {"type": "integer"},
                        "depth_p": {"type": "integer"},
                        "gammas": {"type": "array", "items": {"type": "number"}},
                        "betas": {"type": "array", "items": {"type": "number"}},
                        "quadrature": {"type": "string", "enum": ["real", "imag"], "default": "real"},
                        "method": {"type": "string", "default": "auto"},
                        "source_language": {"type": "string", "default": "auto"},
                        "target_language": {"type": "string", "default": "qiskit"},
                        "error_budget": {"type": "number", "default": 1e-4},
                        "mode": {
                            "type": "string",
                            "enum": ["statevector", "density_matrix", "shots", "hardware_dry_run"],
                            "default": "statevector",
                        },
                        "shots": {"type": "integer", "default": 4096},
                        "two_qubit_depolarizing": {"type": "number", "default": 0.0},
                        "zne_enabled": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "estimate_logical_resources",
                "description": (
                    "Compute analytical Fault-Tolerant Logical (Clifford+T, Toffoli, ancillas) and Surface-Code "
                    "Physical Qubit / Runtime estimates scaling to 10,000+ qubits/strands without dense matrices."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "algorithm": {
                            "type": "string",
                            "enum": [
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
                                "group_representations",
                                "lattice_problems_by_filtering",
                                "lattice_filtering",
                                "electrical_resistance",
                                "effective_resistance",
                                "discrete_log",
                                "discrete_logarithm",
                                "elliptic_curve_dlp",
                                "short_discrete_log",
                                "semigroup_dlp",
                                "factoring",
                                "integer_factorization",
                                "rsa_semiprime",
                                "safe_semiprime",
                                "pell_s_equation",
                                "pells_equation",
                                "negative_pell",
                                "principal_ideal_pell",
                                "principal_ideal",
                                "principal_ideal_problem",
                                "arbitrary_degree_pip",
                                "cyclotomic_short_pip",
                                "factoring_via_pip",
                                "unit_group",
                                "number_field_unit_group",
                                "cubic_unit_group",
                                "arbitrary_degree_unit_group",
                                "cyclotomic_unit_group",
                                "torsion_roots_of_unity",
                                "class_group",
                                "ideal_class_group",
                                "imaginary_quadratic_class_group",
                                "noncyclic_class_group",
                                "cubic_class_group",
                                "arbitrary_degree_class_group",
                                "cyclotomic_class_group",
                                "gauss_sums",
                                "gauss_sum",
                                "prime_field_gauss_sum",
                                "extension_field_gauss_sum",
                                "finite_ring_unit_gauss_sum",
                                "discrete_log_via_gauss_sum",
                                "modular_factorial_jacobi_sum",
                                "structured_lattices",
                                "algebraically_structured_lattice_problems",
                                "cyclotomic_short_generator",
                                "cyclotomic_ideal_svp",
                                "number_field_phs_ideal_svp",
                                "module_lattice_svp",
                                "linear_systems",
                                "hhl",
                                "moore_penrose_pseudoinverse",
                                "preconditioned_spai_scattering",
                                "linear_differential_equations",
                                "solving_linear_differential_equations",
                                "coupled_harmonic_oscillators",
                                "hyperbolic_wave_equation",
                                "nonlinear_differential_equations",
                                "solving_nonlinear_differential_equations",
                                "carleman_linearization",
                                "nonlinear_schrodinger_ode",
                                "vlasov_equation",
                                "quantum_sde",
                                "black_scholes_pde",
                                "spectral_sums",
                                "estimating_determinants_and_other_spectral_sums",
                                "log_determinant",
                                "von_neumann_entropy",
                                "schatten_p_norm",
                                "spanning_tree_log_count",
                                "decoded_quantum_interferometry",
                                "optimization_by_decoded_quantum_interferometry",
                                "optimal_polynomial_intersection",
                                "hermitian_ag_hopi",
                                "hamiltonian_dqi_gibbs",
                                "quantum_approximate_optimization",
                                "qaoa",
                                "labs_qaoa",
                                "max_e3lin2_qaoa",
                                "ksat_qaoa",
                                "sherrington_kirkpatrick_qaoa",
                            ],
                            "default": "preparing_eigenstates_and_thermal_states",
                        },
                        "condition_number": {"type": "number"},
                        "frobenius_over_spectral": {"type": "number"},
                        "module_rank_k": {"type": "integer"},
                        "field_degree": {"type": "integer"},
                        "cyclotomic_conductor_m": {"type": "integer"},
                        "discriminant_d": {"type": "integer"},
                        "bit_length_n": {"type": "integer"},
                        "short_exponent_bits": {"type": "integer"},
                        "network": {"description": "Optional electrical network name or spec."},
                        "num_vertices": {"type": "integer"},
                        "max_degree": {"type": "integer"},
                        "resistance_ratio_c": {"type": "number"},
                        "normalized_spectral_gap": {"type": "number"},
                        "modulus_q": {"type": "integer"},
                        "bound_b": {"type": "integer"},
                        "num_samples_m": {"type": "integer"},
                        "dimension_n": {"type": "integer"},
                        "partition": {"type": "array", "items": {"type": "integer"}},
                        "lie_rank_d": {"type": "integer"},
                        "orthogonal_dim": {"type": "integer"},
                        "curve": {"description": "Optional Zeta Functions curve/instance (e.g. 'kedlaya_curve_g50_p65537')."},
                        "zeta_type": {"type": "string"},
                        "field_p": {"type": "integer"},
                        "extension_r": {"type": "integer", "default": 1},
                        "degree_d": {"type": "integer"},
                        "truncation_qubits": {"type": "integer"},
                        "instance": {"description": "Optional Probabilistic Sampling instance (e.g. 'boson_qft_m400_n20', 'iqp_sparse_n500')."},
                        "distribution_type": {"type": "string"},
                        "num_modes": {"type": "integer"},
                        "num_bosons": {"type": "integer"},
                        "dimension_d": {"type": "integer"},
                        "bits_per_dim": {"type": "integer"},
                        "system": {"description": "Optional String Rewriting system name or length (e.g. 'binary_swap_L500')."},
                        "steps": {"type": "integer", "default": 50},
                        "alphabet_size": {"type": "integer"},
                        "num_rules": {"type": "integer"},
                        "code": {"type": "string"},
                        "matrix": {"description": "Optional Matrix Powers matrix name or spec (e.g. 'hypercube_walk_500d')."},
                        "power": {"type": "integer", "default": 50},
                        "max_sparsity": {"type": "integer"},
                        "norm_bound": {"type": "number"},
                        "problem_type": {"type": "string", "default": "diagonal_element"},
                        "code_length_n": {"type": "integer", "default": 100},
                        "code_dimension_k": {"type": "integer"},
                        "field_q": {"type": "integer", "default": 2},
                        "extension_k": {"type": "integer", "default": 64},
                        "enumerator_type": {"type": "string", "default": "qwgt"},
                        "quadratic_density": {"type": "number", "default": 0.25},
                        "hamiltonian": {"type": "object"},
                        "num_spins": {"type": "integer", "default": 100},
                        "num_edges": {"type": "integer"},
                        "treewidth": {"type": "integer"},
                        "markov_gap": {"type": "number", "default": 0.05},
                        "model_type": {"type": "string", "default": "quantum_gibbs"},
                        "potts_q": {"type": "integer", "default": 3},
                        "prime_q": {"type": "integer", "default": 65537},
                        "genus": {"type": "integer", "default": 50},
                        "num_twists_or_crossings": {"type": "integer"},
                        "presentation": {"type": "string", "default": "heegaard"},
                        "modular_category": {"type": "string", "default": "su2_k"},
                        "root_of_unity_r": {"type": "integer", "default": 5},
                        "num_strands": {"type": "integer", "default": 100},
                        "num_crossings": {"type": "integer", "default": 300},
                        "root_of_unity_k": {"type": "integer", "default": 5},
                        "closure": {"type": "string", "default": "plat"},
                        "invariant_type": {"type": "string", "default": "jones"},
                        "method": {"type": "string", "default": "auto"},
                        "evolution_time": {"type": "number", "default": 1.0},
                        "state_type": {"type": "string", "default": "ground_state"},
                        "beta": {"type": "number", "default": 1.0},
                        "spectral_gap": {"type": "number", "default": 0.5},
                        "error_budget": {"type": "number", "default": 1e-6},
                        "physical_error_rate": {"type": "number", "default": 1e-3},
                    },
                },
            },
            {
                "name": "run_pareto_benchmark",
                "description": (
                    "Benchmark synthesis methods and identify the 2Q-gate vs error Pareto frontier "
                    "for Hamiltonian dynamics, eigenstate/thermal preparation, OTOC/echo, knot, 3-manifold, partition functions, weight enumerators, or matrix powers."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "network": {"default": "wheatstone_bridge_unbalanced"},
                        "curve": {"default": "elliptic_f5_weierstrass"},
                        "zeta_type": {"type": "string"},
                        "extension_r": {"type": "integer", "default": 1},
                        "s_param": {"description": "Optional Riemann/Dirichlet complex exponent s."},
                        "instance": {"default": "shepherd_bremner_qr_5"},
                        "distribution_type": {"type": "string"},
                        "system": {"default": "janzing_wocjan_bqp_4"},
                        "steps": {"type": "integer", "default": 3},
                        "source_string": {"type": "string"},
                        "target_string": {"type": "string"},
                        "compare_string": {"type": "string"},
                        "matrix": {"default": "janzing_wocjan_ternary_4"},
                        "power": {"type": "integer", "default": 3},
                        "problem_type": {"type": "string"},
                        "row_index": {"default": 0},
                        "col_index": {"description": "Optional Matrix Powers column index j."},
                        "code": {"type": "string", "default": "knill_laflamme_bqp_4"},
                        "enumerator_type": {"type": "string"},
                        "x_var": {"description": "Optional Weight Enumerator x variable."},
                        "y_var": {"description": "Optional Weight Enumerator y variable."},
                        "model": {"type": "string", "default": "k4_spin_glass"},
                        "model_type": {"type": "string"},
                        "imaginary_beta": {"type": "number"},
                        "knot": {"type": "string", "default": "figure_eight"},
                        "closure": {"type": "string", "default": "plat"},
                        "root_of_unity_k": {"type": "integer", "default": 5},
                        "manifold": {"type": "string", "default": "genus2_lickorish"},
                        "presentation": {"type": "string"},
                        "root_of_unity_r": {"type": "integer", "default": 5},
                        "algorithm": {
                            "type": "string",
                            "enum": [
                                "hamiltonian_simulation",
                                "eigenstate_preparation",
                                "thermal_state_preparation",
                                "quantum_chaos",
                                "otoc",
                                "loschmidt_echo",
                                "knot_invariants",
                                "jones_polynomial",
                                "khovanov_homology",
                                "three_manifold_invariants",
                                "turaev_viro",
                                "wrt_invariant",
                                "partition_functions",
                                "ising_partition_function",
                                "quantum_partition_function",
                                "weight_enumerators",
                                "qwgt",
                                "shor_laflamme_enumerator",
                                "matrix_powers",
                                "matrix_power_element",
                                "matrix_power_trace",
                                "string_rewriting",
                                "thue_system",
                                "semi_thue",
                                "probabilistic_sampling",
                                "iqp_sampling",
                                "boson_sampling",
                                "log_concave_sampling",
                                "zeta_functions",
                                "hasse_weil_zeta",
                                "kedlaya_zeta",
                                "riemann_zeta",
                                "group_representations",
                                "kronecker_coefficients",
                                "schur_transform",
                                "lattice_problems_by_filtering",
                                "lattice_filtering",
                                "sis_infty_filtering",
                                "regev_lattice_duality",
                                "electrical_resistance",
                                "effective_resistance",
                                "span_program_resistance",
                                "discrete_log",
                                "elliptic_curve_dlp",
                                "short_discrete_log",
                                "semigroup_dlp",
                                "factoring",
                                "rsa_semiprime",
                                "safe_semiprime",
                                "pells_equation",
                                "pell_s_equation",
                                "negative_pell",
                                "principal_ideal_pell",
                                "principal_ideal",
                                "arbitrary_degree_pip",
                                "cyclotomic_short_pip",
                                "factoring_via_pip",
                                "unit_group",
                                "cubic_unit_group",
                                "arbitrary_degree_unit_group",
                                "cyclotomic_unit_group",
                                "class_group",
                                "noncyclic_class_group",
                                "cubic_class_group",
                                "cyclotomic_class_group",
                                "gauss_sums",
                                "finite_ring_gauss_sum",
                                "extension_field_gauss_sum",
                                "modular_factorial_jacobi_sum",
                                "structured_lattices",
                                "algebraically_structured_lattice_problems",
                                "cyclotomic_short_generator",
                                "cyclotomic_ideal_svp",
                                "number_field_phs_ideal_svp",
                                "module_lattice_svp",
                                "linear_systems",
                                "hhl",
                                "moore_penrose_pseudoinverse",
                                "preconditioned_spai_scattering",
                                "linear_differential_equations",
                                "solving_linear_differential_equations",
                                "coupled_harmonic_oscillators",
                                "hyperbolic_wave_equation",
                                "nonlinear_differential_equations",
                                "solving_nonlinear_differential_equations",
                                "carleman_linearization",
                                "nonlinear_schrodinger_ode",
                                "vlasov_equation",
                                "spectral_sums",
                                "estimating_determinants_and_other_spectral_sums",
                                "log_determinant",
                                "von_neumann_entropy",
                                "spanning_tree_log_count",
                                "decoded_quantum_interferometry",
                                "optimization_by_decoded_quantum_interferometry",
                                "optimal_polynomial_intersection",
                                "hamiltonian_dqi_gibbs",
                                "quantum_approximate_optimization",
                                "qaoa",
                                "labs_qaoa",
                                "max_e3lin2_qaoa",
                                "ksat_qaoa",
                            ],
                            "default": "hamiltonian_simulation",
                        },
                        "evolution_time": {"type": "number", "default": 0.8},
                        "beta": {"type": "number", "default": 1.5},
                    },
                },
            },
            {
                "name": "render_subroutine_card",
                "description": "Compile a dynamics, eigenstate/thermal, chaos, knot, 3-manifold, partition-function, weight-enumerator, or matrix-powers subroutine and return a visual SVG resource card.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "network": {"default": "wheatstone_bridge_unbalanced"},
                        "curve": {"default": "elliptic_f5_weierstrass"},
                        "zeta_type": {"type": "string"},
                        "extension_r": {"type": "integer", "default": 1},
                        "s_param": {"description": "Optional Riemann/Dirichlet complex exponent s."},
                        "instance": {"default": "shepherd_bremner_qr_5"},
                        "distribution_type": {"type": "string"},
                        "system": {"default": "janzing_wocjan_bqp_4"},
                        "steps": {"type": "integer", "default": 3},
                        "source_string": {"type": "string"},
                        "target_string": {"type": "string"},
                        "compare_string": {"type": "string"},
                        "matrix": {"default": "janzing_wocjan_ternary_4"},
                        "power": {"type": "integer", "default": 3},
                        "problem_type": {"type": "string"},
                        "row_index": {"default": 0},
                        "col_index": {"description": "Optional Matrix Powers column index j."},
                        "code": {"type": "string", "default": "knill_laflamme_bqp_4"},
                        "enumerator_type": {"type": "string"},
                        "x_var": {"description": "Optional Weight Enumerator x variable."},
                        "y_var": {"description": "Optional Weight Enumerator y variable."},
                        "model": {"type": "string", "default": "k4_spin_glass"},
                        "model_type": {"type": "string"},
                        "imaginary_beta": {"type": "number"},
                        "knot": {"type": "string", "default": "figure_eight"},
                        "closure": {"type": "string", "default": "plat"},
                        "invariant_type": {"type": "string", "default": "jones"},
                        "root_of_unity_k": {"type": "integer", "default": 5},
                        "manifold": {"type": "string", "default": "genus2_lickorish"},
                        "presentation": {"type": "string"},
                        "root_of_unity_r": {"type": "integer", "default": 5},
                        "algorithm": {
                            "type": "string",
                            "enum": [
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
                                "group_representations",
                                "lattice_problems_by_filtering",
                                "lattice_filtering",
                                "electrical_resistance",
                                "effective_resistance",
                                "discrete_log",
                                "discrete_logarithm",
                                "elliptic_curve_dlp",
                                "factoring",
                                "integer_factorization",
                                "pells_equation",
                                "pell_s_equation",
                                "principal_ideal",
                                "principal_ideal_problem",
                                "unit_group",
                                "number_field_unit_group",
                                "class_group",
                                "ideal_class_group",
                                "gauss_sums",
                                "gauss_sum",
                                "structured_lattices",
                                "algebraically_structured_lattice_problems",
                                "linear_systems",
                                "hhl",
                                "linear_differential_equations",
                                "solving_linear_differential_equations",
                                "coupled_harmonic_oscillators",
                                "nonlinear_differential_equations",
                                "solving_nonlinear_differential_equations",
                                "carleman_linearization",
                                "nonlinear_schrodinger_ode",
                                "vlasov_equation",
                                "spectral_sums",
                                "estimating_determinants_and_other_spectral_sums",
                                "log_determinant",
                                "von_neumann_entropy",
                                "spanning_tree_log_count",
                                "decoded_quantum_interferometry",
                                "optimization_by_decoded_quantum_interferometry",
                                "optimal_polynomial_intersection",
                                "hamiltonian_dqi_gibbs",
                                "quantum_approximate_optimization",
                                "qaoa",
                                "labs_qaoa",
                                "max_e3lin2_qaoa",
                                "ksat_qaoa",
                            ],
                            "default": "simulating_quantum_hamiltonian_dynamics",
                        },
                        "evolution_time": {"default": 1.0},
                        "state_type": {"type": "string", "default": "ground_state"},
                        "beta": {"type": "number", "default": 1.0},
                        "method": {"type": "string", "default": "auto"},
                    },
                },
            },
            {
                "name": "optimize_and_verify_circuit",
                "description": (
                    "Apply Rust-accelerated ZX phase-polynomial T-count reduction, PassManager peephole "
                    "optimization, and 100+ qubit Heisenberg Pauli-generator equivalence verification."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "qasm": {"type": "string", "description": "Optional OpenQASM 2.0/3.0 circuit text."},
                        "num_qubits": {"type": "integer", "default": 4},
                        "instructions": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Optional list of {'name', 'qubits', 'params'} gate dicts.",
                        },
                        "compare_qasm": {"type": "string", "description": "Optional second OpenQASM circuit to verify against."},
                        "compare_instructions": {"type": "array", "items": {"type": "object"}},
                        "apply_zx_phase_poly": {"type": "boolean", "default": True},
                        "apply_pass_manager": {"type": "boolean", "default": True},
                        "atol": {"type": "number", "default": 1e-9},
                    },
                },
            },
            {
                "name": "compile_qec_and_decode",
                "description": (
                    "Construct Steane [[7,1,3]], Rotated Surface [[d^2,1,d]], or [[72,12,6]] Bivariate Bicycle "
                    "qLDPC codes, run multithreaded Rust BP-OSD syndrome decoding or Monte-Carlo memory "
                    "experiments, and optionally compile a logical circuit to Surface-Code Lattice Surgery."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code_family": {
                            "type": "string",
                            "enum": ["steane_color", "rotated_surface", "bivariate_bicycle_qldpc"],
                            "default": "bivariate_bicycle_qldpc",
                        },
                        "distance": {"type": "integer", "default": 5},
                        "phys_error_rate": {"type": "number", "default": 0.01},
                        "shots": {"type": "integer", "default": 100},
                        "seed": {"type": "integer", "default": 42},
                        "syndrome": {"type": "array", "items": {"type": "integer"}},
                        "compile_lattice_surgery": {"type": "boolean", "default": True},
                        "qasm": {"type": "string"},
                        "instructions": {"type": "array", "items": {"type": "object"}},
                        "num_qubits": {"type": "integer", "default": 3},
                    },
                },
            },
            {
                "name": "knit_or_teleport_multi_qpu",
                "description": (
                    "Execute Rust-accelerated parallel 6^K quasi-probability cross-QPU gate knitting or "
                    "compile Bell-pair (ebit) distributed gate teleportation schedules across QPU partitions."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["knit", "teleport", "both"],
                            "default": "both",
                        },
                        "qasm": {"type": "string"},
                        "instructions": {"type": "array", "items": {"type": "object"}},
                        "num_qubits": {"type": "integer", "default": 4},
                        "partition_a_qubits": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "default": [0, 1],
                        },
                        "observable": {"type": "object"},
                        "seed": {"type": "integer", "default": 19},
                    },
                },
            },
            {
                "name": "run_quantum_krylov",
                "description": (
                    "Execute hybrid HPC-Quantum real-time Krylov subspace diagonalization (QKSD) on a "
                    "Pauli or model Hamiltonian using TQG time-evolution subroutines and regularized Löwdin eigensolving."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {
                            "type": "object",
                            "description": "Pauli dict or model spec (e.g. {'model': 'heisenberg', 'num_qubits': 3}).",
                        },
                        "krylov_dim": {"type": "integer", "default": 6},
                        "dt": {"type": "number", "default": 0.4},
                        "method": {"type": "string", "default": "suzuki_trotter"},
                        "suzuki_order": {"type": "integer", "default": 2},
                        "error_budget": {"type": "number", "default": 1e-6},
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "differentiate_and_optimize_subroutine",
                "description": (
                    "Compute exact O(G) adjoint, cross-SDK parameter-shift, or SPSA gradients, evaluate the "
                    "Fubini-Study Quantum Natural Gradient (QNG) metric tensor, and optionally run QNG/Adam "
                    "variational optimization."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hamiltonian": {"type": "object"},
                        "qasm": {"type": "string", "description": "Optional parameterized OpenQASM 3.0 circuit."},
                        "ansatz_type": {
                            "type": "string",
                            "enum": ["hardware_efficient", "hva"],
                            "default": "hardware_efficient",
                        },
                        "ansatz_layers": {"type": "integer", "default": 2},
                        "initial_state": {"type": "string"},
                        "params": {
                            "description": "Parameter list or name->value mapping.",
                        },
                        "diff_method": {
                            "type": "string",
                            "enum": ["adjoint", "parameter_shift", "spsa"],
                            "default": "adjoint",
                        },
                        "target_language": {"type": "string", "default": "qiskit"},
                        "compute_metric_tensor": {"type": "boolean", "default": True},
                        "optimize": {"type": "boolean", "default": False},
                        "optimizer": {
                            "type": "string",
                            "enum": ["qng", "adam", "gd"],
                            "default": "qng",
                        },
                        "max_iters": {"type": "integer", "default": 35},
                        "lr": {"type": "number", "default": 0.2},
                    },
                    "required": ["hamiltonian"],
                },
            },
            {
                "name": "compile_and_synthesize_pulses",
                "description": (
                    "Lower a circuit to DialectLevel.PULSE_SCHEDULE (DRAG sx, zero-duration virtual-Z, "
                    "ECR/flux-CZ/Mølmer-Sørensen/Rydberg), export OpenQASM 3 defcal grammar, and/or synthesize "
                    "custom native gates via exact-Fréchet GRAPE optimal control."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["compile_schedule", "synthesize_grape", "both"],
                            "default": "both",
                        },
                        "modality": {
                            "type": "string",
                            "enum": [
                                "superconducting_transmon",
                                "superconducting_tunable_coupler",
                                "trapped_ion",
                                "neutral_atom",
                            ],
                            "default": "superconducting_transmon",
                        },
                        "qasm": {"type": "string"},
                        "instructions": {"type": "array", "items": {"type": "object"}},
                        "num_qubits": {"type": "integer", "default": 2},
                        "export_defcal": {"type": "boolean", "default": True},
                        "grape_target_gate": {
                            "type": "string",
                            "enum": ["sqrt_iswap", "iswap", "cz", "sx", "h"],
                            "default": "sqrt_iswap",
                        },
                        "duration_ns": {"type": "number", "default": 40.0},
                        "num_time_slices": {"type": "integer", "default": 32},
                        "max_amplitude": {"type": "number", "default": 0.65},
                        "include_leakage_level": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "monitor_telemetry_and_recompile",
                "description": (
                    "Ingest live calibration telemetry, score noise-aware connected physical qubit subgraphs, "
                    "evaluate hardware drift against thresholds, and automatically invalidate cache + re-route + "
                    "recompile subroutines when drift exceeds tolerance."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "device_name": {"type": "string", "default": "ibm_eagle_patch"},
                        "num_device_qubits": {"type": "integer", "default": 8},
                        "telemetry_override": {"type": "object"},
                        "degraded_qubits": {"type": "object"},
                        "degraded_couplers": {"type": "object"},
                        "relative_jitter": {"type": "number", "default": 0.0},
                        "config": {"type": "object"},
                        "max_rel_t1_drift": {"type": "number", "default": 0.15},
                        "max_two_qubit_error_delta": {"type": "number", "default": 0.01},
                    },
                },
            },
            {
                "name": "benchmark_native_kernel",
                "description": (
                    "Benchmark TQG's compiled Rust core kernel (`tqg_core`) against pure-Python fallbacks "
                    "across 1,000+ qubit stabilizer evolution, 100+ qubit Heisenberg equivalence checking, "
                    "[[72,12,6]] qLDPC BP-OSD decoding, and parallel 6^K circuit knitting."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "stabilizer_qubits": {"type": "integer", "default": 1000},
                        "stabilizer_gates": {"type": "integer", "default": 2500},
                        "equivalence_qubits": {"type": "integer", "default": 100},
                        "qldpc_shots": {"type": "integer", "default": 80},
                        "knitting_cuts": {"type": "integer", "default": 3},
                    },
                },
            },
            {
                "name": "simulate_non_qubit_paradigm",
                "description": (
                    "Simulate and differentiate non-qubit quantum paradigms (`tqg.paradigms` & `tqg.plugin_abi`): "
                    "heterogeneous qudits (`QuditCircuit`), symplectic Gaussian photonics (`GaussianCVProgram`), "
                    "analog neutral-atom Rydberg blockade (`AnalogRydbergProgram`), and `TQGWireEnvelope` ABI inspection."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "paradigm": {
                            "type": "string",
                            "enum": ["qudit", "gaussian_cv", "analog_rydberg", "wire_abi"],
                            "default": "qudit",
                        },
                        "dims": {"type": "array", "items": {"type": "integer"}, "default": [3, 3]},
                        "num_modes": {"type": "integer", "default": 2},
                        "squeeze_r": {"type": "number", "default": 0.65},
                        "atom_distance_um": {"type": "number", "default": 3.0},
                        "duration_us": {"type": "number", "default": 0.6},
                        "omega_rad_us": {"type": "number", "default": 4.0},
                    },
                },
            },
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "tqg://zoo/catalog",
                "name": "Quantum Algorithm Zoo Catalog",
                "description": "All 85 Quantum Algorithm Zoo entries registered in TQG.",
                "mimeType": "application/json",
            },
            {
                "uri": "tqg://languages/status",
                "name": "Quantum Language Plugins",
                "description": "Installed and plugin-ready quantum SDKs in TQG.",
                "mimeType": "application/json",
            },
            {
                "uri": "tqg://manuals/cirq",
                "name": "Cirq Subroutine Manual",
                "description": "Manual for using TQG subroutines in Google Cirq.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/qiskit",
                "name": "Qiskit Subroutine Manual",
                "description": "Manual for tuning TQG subroutines in Qiskit.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/eigenstates_and_thermal_states",
                "name": "Eigenstates & Thermal States Manual",
                "description": "Reference manual for Preparing Eigenstates and Thermal States in TQG.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/quantum_chaos_and_dynamical_correlations",
                "name": "Quantum Chaos & Dynamical Correlations Manual",
                "description": "Reference manual for OTOCs, Loschmidt echoes, DQC1, multi-time correlators, LDOS, and 1D brickwork.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/knot_invariants",
                "name": "Knot Invariants & Khovanov Homology Manual",
                "description": "Reference manual for Jones, Kauffman, HOMFLY-PT, Tutte/Potts, Quantum Doubles, and Khovanov Homology.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/three_manifold_invariants",
                "name": "Three-Manifold Invariants Manual",
                "description": "Reference manual for Turaev-Viro, WRT, Heegaard splittings, Kirby surgery, DQC1 mapping tori, and 3-manifold cohomology.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/partition_functions",
                "name": "Partition Functions Manual",
                "description": "Reference manual for Quantum Gibbs, complex Ising/IQP, Potts/Tutte, Szegedy MCMC, Chebyshev QAE, tensor networks, and Gauss-sum Potts.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/weight_enumerators",
                "name": "Weight Enumerators Manual",
                "description": "Reference manual for BQP/DQC1 Knill-Laflamme QWGTs, MacWilliams duals, cyclotomic cyclic Gauss sums, graph-Ising dualities, and Shor-Laflamme / Rains Shadow QEC spectra.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/matrix_powers",
                "name": "Matrix Powers Manual",
                "description": "Reference manual for Janzing-Wocjan PromiseBQP sparse matrix powers, O(sqrt(m)) Chebyshev-GQSP/QSVT walks, random-walk mixing, DQC1 Schatten traces, and Jordan-Wielandt SVD powers.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/string_rewriting",
                "name": "String Rewriting Manual",
                "description": "Reference manual for Janzing-Wocjan PromiseBQP string rewriting path differences Delta(m), Semi-Thue Feynman clocks, sparse random-walk mixing, CFGs/PDAs with CYK, and character-purified DQC1 traces.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/probabilistic_sampling",
                "name": "Probabilistic Sampling Manual",
                "description": "Reference manual for Shepherd-Bremner IQP / X-programs, Aaronson-Arkhipov BosonSampling & permanents, Brickwork RCS & XEB, Forrelation, and Childs et al. Log-Concave qsample & normalizing constants.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/zeta_functions",
                "name": "Zeta Functions Manual",
                "description": "Reference manual for Kedlaya Jacobian HSP & Fried cyclic resultants, Frobenius cohomology interferometers, Fermat Gauss/Jacobi sums, Borwein Primon Riemann zeta, and Ihara Ramanujan walks.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/group_representations",
                "name": "Group Representations & Multiplicity Coefficients Manual",
                "description": "Reference manual for S_n Young-Yamanouchi & Beals QFT, A_n Clifford splitting, U(d)/SU(d) Schur & Gelfand-Tsetlin, SO(2m) Majorana spinors, and Kronecker / LR / Kostka / Plethysm multiplicities.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/lattice_filtering",
                "name": "Lattice Problems by Filtering Manual",
                "description": "Reference manual for Chen-Liu-Zhandry S|LWE> & C|LWE> Gram-Schmidt filtering, SIS^infty & binary F_3-SIS primal-dual QFT_q^m reductions, EDCP -> S|LWE>, and Regev / Aharonov-Ta-Shma BDD coset overlaps.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/electrical_resistance",
                "name": "Electrical Resistance Manual",
                "description": "Reference manual for Wang [210] quantum walks, Ito-Jeffery [280] approximate span programs, HHL/QSVT [104, 263] Laplacian solvers, Walsh-Hadamard hypercubes, Kron reducers, and DQC1 Foster traces.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/discrete_log",
                "name": "Discrete-log Manual",
                "description": "Reference manual for Shor [82] modular DLP & Kitaev character QPE, Proos-Zalka / Roetteler et al. [109, 432] ECDLP, Ekera [385] short-exponent lattice CVP, Childs-Ivanyos / Banin-Tsaban [203, 204] semigroup DLP, and Boneh-Lipton [14] hidden linear HSP.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/factoring",
                "name": "Factoring Manual",
                "description": "Reference manual for Shor [82, 125] order-finding QFT, Kitaev character QPE, Ekera-Hastad / Gidney-Ekera [384, 431] short-DLP RSA factoring, Grosshans et al. [271] safe semiprimes, Regev multidimensional Gaussian lattice factoring, GEECM [366], and BBM [386].",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/pells_equation",
                "name": "Pell's Equation Manual",
                "description": "Reference manual for Hallgren [49] irrational-period Abelian HSP QFT, Schmidt [131] low-qubit regulator HSP, Principal Ideal / Buchmann-Williams DLP [49, 329], factoring-to-Pell midpoint reductions, negative Pell QPE [50, 116], and Richaud-Degert dyadic circuits.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/principal_ideal",
                "name": "Principal Ideal Manual",
                "description": "Reference manual for Hallgren [49] bivariate Principal Ideal HSP, Schmidt [131] low-qubit reduced-form PIP, Biasse-Song [329] arbitrary-degree S-unit HNF solver, CDPR16 cyclotomic short-generator Babai CVP, Factoring <= Pell <= PIP reductions, and dyadic circuits.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/unit_group",
                "name": "Unit Group Manual",
                "description": "Reference manual for Hallgren [50] constant-degree unit HSP, Schmidt & Vollmer [116] coarse Voronoi HSP, EHKS [213] arbitrary-degree Strided-Gaussian HSP, Biasse & Song [329] S-unit valuation kernel, cyclotomic circular units, torsion QPE, and dyadic circuits.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/class_group",
                "name": "Class Group Manual",
                "description": "Reference manual for Hallgren [50] constant-degree class group Abelian HSP, Biasse & Song [329] arbitrary-degree S-unit valuation-matrix SNF HSP, Schmidt & Vollmer [116] coarse Voronoi HSP, Gauss binary quadratic form composition QPE, non-cyclic dual-character HSP, and dyadic circuits.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/gauss_sums",
                "name": "Gauss Sums Manual",
                "description": "Reference manual for van Dam & Seroussi [90] finite-field, non-cyclic F_{2^r}, and finite-ring unit Gauss-sum QPE/interferometers, DLP <=_P GaussSum, Geraci & Lidar [47] ICCC Potts partition functions, Tal [620, 621] cyclotomic Jacobi modular factorials, and dyadic circuits.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/structured_lattices",
                "name": "Algebraically Structured Lattice Problems Manual",
                "description": "Reference manual for CDPR16 [596] cyclotomic short-generator HSP & Babai CVP, CDW21 [597] + DPW19 [599] Stickelberger class-relation Ideal-SVP, Biasse-Song [329] S-unit HSP, PHS19 [598] & Twisted-PHS [600] product-formula QPE, and rank-k module lattices.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/linear_systems",
                "name": "Linear Systems Manual",
                "description": "Reference manual for HHL [104] signed QPE inversion, Ambainis [138] VTAA, CKS [263] Chebyshev LCU, GSLW [433] QSVT Moore-Penrose least squares, Costa et al. [494] optimal discrete-adiabatic solver, Clader [249] SPAI, Wossnig [402] dense QSVE, and Ta-Shma [220] BQL traces.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/linear_differential_equations",
                "name": "Solving Linear Differential Equations Manual",
                "description": "Reference manual for Berry [156] multistep history QLSA, BCOW [410] truncated Taylor QLSA, Low-Su [459] QEP/LCHS, Babbush [440] coupled oscillators, Costa [369] wave PDE, Childs-Liu [416, 442] spectral PDEs, Clader-Montanaro [249, 296] FEM, compressed Gaussian/shadow ODEs [512, 513, 514], and Linden et al. [446] DQC1 heat traces.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/nonlinear_differential_equations",
                "name": "Solving Nonlinear Differential Equations Manual",
                "description": "Reference manual for Liu et al. [426] Carleman Euler QLSA, Krovi [441] log-norm Carleman Taylor QLSA, Liu et al. [434] reaction-diffusion LCHS, Lloyd [427] NLSE BBGKY mean-field, Leyton-Osborne [411], Engel [417] Vlasov plasma, An [443] SDE MLMC QAE, Xu [444, 445] turbulent PDF QAE, and Gonzalez-Conde [449] Black-Scholes Garman ITE.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/spectral_sums",
                "name": "Estimating Determinants and Other Spectral Sums Manual",
                "description": "Reference manual for Giovannetti-Lloyd-Maccone [528] maximally mixed QPE spectral sampling, Luongo-Shao [527] QSVT Chebyshev & purified QAE spectral sums (log-determinant, Tr(A^{-1}), Von Neumann entropy, Schatten p-norms, Kirchhoff spanning trees & triangles), Mercator LCU, Schwinger-Frullani heat kernels, and Jordan-Wielandt singular-value QSVT.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/decoded_quantum_interferometry",
                "name": "Optimization by Decoded Quantum Interferometry Manual",
                "description": "Reference manual for Jordan et al. [453] Max-LINSAT / Max-XORSAT / Reed-Solomon OPI & LDPC Belief Propagation DQI, Chailloux-Tillich [534] Koetter-Vardy soft decoders, Gu-Jordan [547] Hermitian AG HOPI, Parekh [545] MaxCut cycle-space DQI, and Schmidhuber et al. [546] Hamiltonian Pauli Gibbs DQI.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://manuals/quantum_approximate_optimization",
                "name": "Quantum Approximate Optimization Manual",
                "description": "Reference manual for Farhi-Goldstone-Gutmann [242, 243] MaxCut & Max-E3LIN2 QAOA, Shaydulin et al. [451] LABS quartic sidelobe & Grover-QAOA, Boulebnane-Montanaro [476] random k-SAT, Basso et al. [452] & Farhi et al. [531] high-girth 3-regular tree QAOA, Boulebnane et al. [532] spin-boson SK, Wecker et al. [301], Farhi-Harrow [302], and Yang et al. [314] Pontryagin bang-bang control.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "tqg://runtime/native_core",
                "name": "Compiled Rust Core Kernel Status",
                "description": "Runtime ABI version, library path, and worker thread status of `tqg_core`.",
                "mimeType": "application/json",
            },
            {
                "uri": "tqg://hardware/telemetry_snapshots",
                "name": "Calibrated Hardware & Live Telemetry Catalog",
                "description": "Available calibrated QPU snapshots and pulse/telemetry modalities.",
                "mimeType": "application/json",
            },
        ]

    def list_prompts(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "design_hamiltonian_simulation",
                "description": "Guided workflow to analyze a Hamiltonian, benchmark synthesis strategies, and compile a propagator.",
                "arguments": [
                    {"name": "model_description", "description": "Physical or molecular Hamiltonian to simulate.", "required": True},
                    {"name": "target_sdk", "description": "Target SDK (qiskit or cirq).", "required": False},
                ],
            },
            {
                "name": "prepare_eigenstate_workflow",
                "description": "Guided workflow to select and execute ground- or excited-state preparation (QSVT, QITE, Adiabatic, QPE, MPS).",
                "arguments": [
                    {"name": "model_description", "description": "Target Hamiltonian specification.", "required": True},
                    {"name": "eigenstate_index", "description": "0 for ground state, k>=1 for excited state.", "required": False},
                ],
            },
            {
                "name": "prepare_thermal_gibbs_workflow",
                "description": "Guided workflow to prepare purified Thermofield-Double or mixed Gibbs states at inverse temperature beta.",
                "arguments": [
                    {"name": "model_description", "description": "Target Hamiltonian specification.", "required": True},
                    {"name": "beta", "description": "Inverse temperature beta = 1/(k_B T).", "required": False},
                ],
            },
            {
                "name": "probe_quantum_chaos_workflow",
                "description": "Guided workflow to diagnose quantum scrambling (OTOCs), Loschmidt fidelity decay, and LDOS.",
                "arguments": [
                    {"name": "model_description", "description": "Chaotic or integrable Hamiltonian specification.", "required": True},
                    {"name": "evolution_time", "description": "Target scrambling probe time t.", "required": False},
                ],
            },
            {
                "name": "evaluate_knot_invariant_workflow",
                "description": "Guided workflow to analyze a knot/braid, compare BQP plat vs DQC1 trace methods, and evaluate Jones & Khovanov invariants.",
                "arguments": [
                    {"name": "knot_description", "description": "Knot name (e.g. 'trefoil', 'figure_eight') or Artin braid word.", "required": True},
                    {"name": "closure", "description": "Braid closure topology ('plat' for BQP or 'trace' for DQC1).", "required": False},
                ],
            },
            {
                "name": "evaluate_three_manifold_workflow",
                "description": "Guided workflow to analyze a 3-manifold, compare Heegaard vs Surgery vs Triangulation presentations, and evaluate Turaev-Viro & WRT invariants.",
                "arguments": [
                    {"name": "manifold_description", "description": "3-manifold name (e.g. 'poincare_sphere', 'lens_3_1', 'genus2_lickorish') or presentation spec.", "required": True},
                    {"name": "presentation", "description": "Topological presentation ('heegaard', 'surgery', 'mapping_torus', or 'triangulation').", "required": False},
                ],
            },
            {
                "name": "evaluate_partition_function_workflow",
                "description": "Guided workflow to analyze a spin/Potts/Gibbs model, compare IQP/cluster/QSVT/MCMC/QAE strategies, and estimate Z(beta) & free energy F.",
                "arguments": [
                    {"name": "model_description", "description": "Spin/Potts/Gibbs model name (e.g. 'k4_spin_glass', 'square_2x2', 'tfim', 'iccc_7') or Hamiltonian.", "required": True},
                    {"name": "beta", "description": "Real or complex inverse temperature beta (e.g. '1.2' or '0.65j').", "required": False},
                ],
            },
            {
                "name": "evaluate_weight_enumerator_workflow",
                "description": "Guided workflow to analyze a classical, QWGT, cyclic, or QEC stabilizer code, compare primal/dual/Bell/Clifford strategies, and evaluate weight enumerators & minimum distances.",
                "arguments": [
                    {"name": "code_description", "description": "Code name (e.g. 'knill_laflamme_bqp_4', 'hamming_7_4', 'cyclic_21_6', 'five_qubit_5_1_3') or parity/stabilizer spec.", "required": True},
                    {"name": "enumerator_type", "description": "Target enumerator ('classical', 'knill_laflamme_bqp', 'dual_macwilliams', 'cyclic_coset', 'shor_laflamme', 'rains_shadow').", "required": False},
                ],
            },
            {
                "name": "evaluate_matrix_powers_workflow",
                "description": "Guided workflow to analyze a sparse/Hermitian/Markov/non-Hermitian matrix, compare Chebyshev-GQSP vs Janzing-Wocjan QPE vs Pauli/Fourier LCU on the Pareto frontier, and estimate (A^m)_{ij} or Tr(A^m)/N.",
                "arguments": [
                    {"name": "matrix_description", "description": "Matrix name (e.g. 'janzing_wocjan_ternary_4', 'feynman_clock_8', 'hypercube_walk_3d', 'triangle_prism_6') or matrix/graph spec.", "required": True},
                    {"name": "power", "description": "Integer matrix exponent m >= 0.", "required": False},
                ],
            },
            {
                "name": "evaluate_string_rewriting_workflow",
                "description": "Guided workflow to analyze a Thue, Semi-Thue, or Context-Free Grammar rewriting system, compare Chebyshev-GQSP vs Janzing-Wocjan QPE vs brickwork/Pauli LCUs on the Pareto frontier, and estimate Delta(m) or derivation counts.",
                "arguments": [
                    {"name": "system_description", "description": "System name (e.g. 'janzing_wocjan_bqp_4', 'semi_thue_directed_4', 'cfg_catalan_ambiguous') or rule spec.", "required": True},
                    {"name": "steps", "description": "Number of rewriting steps m >= 0.", "required": False},
                ],
            },
            {
                "name": "evaluate_probabilistic_sampling_workflow",
                "description": "Guided workflow to analyze an IQP / X-program, BosonSampling interferometer, Random Circuit, Forrelation pair, or Log-Concave potential, benchmark synthesis methods on the Pareto frontier, and verify TVD, Linear XEB, permanents, or normalizing constants.",
                "arguments": [
                    {"name": "instance_description", "description": "Sampling instance (e.g. 'shepherd_bremner_qr_5', 'boson_qft_4m_3p', 'rcs_boixo_4_d6', 'log_concave_logistic_1d').", "required": True},
                    {"name": "distribution_type", "description": "Target paradigm ('iqp_x_program', 'boson_sampling', 'random_circuit', 'forrelation', 'log_concave').", "required": False},
                ],
            },
            {
                "name": "evaluate_zeta_function_workflow",
                "description": "Guided workflow to analyze an algebraic curve over F_{p^r}, Fermat hypersurface, Riemann critical-line point, or Ramanujan graph, compare Kedlaya HSP vs Frobenius cohomology vs Gauss/Jacobi sums on the Pareto frontier, and determine Z_f(T), Q_f(T), and N_r.",
                "arguments": [
                    {"name": "curve_description", "description": "Curve or zeta instance (e.g. 'hyperelliptic_g2_f3', 'fermat_quartic_f5', 'riemann_critical_first_zero', 'ihara_ramanujan_k4').", "required": True},
                    {"name": "zeta_type", "description": "Target paradigm ('curve_hasse_weil', 'jacobian_class_group', 'fermat_hypersurface', 'riemann_dirichlet', 'ihara_graph').", "required": False},
                ],
            },
            {
                "name": "evaluate_group_representation_workflow",
                "description": "Guided workflow to analyze a group irrep (S_n, A_n, U(d), SU(d), SO(2m), Lambda^k U) or multiplicity problem (Kronecker, Littlewood-Richardson, Kostka, Plethysm, Character Row Sum), compare synthesis engines on the Pareto frontier, and estimate matrix elements or multiplicities.",
                "arguments": [
                    {"name": "instance_description", "description": "Group representation or multiplicity instance (e.g. 's3_standard_2_1', 'su3_adjoint_octet_2_1', 'so4_chiral_spinor_plus', 'kronecker_s5_mult2_32_311_311').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('symmetric_irrep_element', 'alternating_irrep_element', 'unitary_lie_irrep_element', 'orthogonal_spinor_element', 'kronecker_coefficient', 'littlewood_richardson', 'plethysm_coefficient').", "required": False},
                ],
            },
            {
                "name": "evaluate_lattice_filtering_workflow",
                "description": "Guided workflow to analyze an S|LWE>, SIS^infty, C|LWE>, EDCP, or BDD lattice instance, compare Gram-Schmidt / Fourier-diagonal / primal-dual QFT / Regev dual-phase strategies on the Pareto frontier, and execute filtering or short-vector sampling.",
                "arguments": [
                    {"name": "instance_description", "description": "Lattice filtering instance (e.g. 'clz_slwe_uniform_q5_b1', 'clz_sis_binary_f3_m3', 'clz_edcp_q5_c2', 'regev_bdd_dyadic_q4_in_lattice').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('slwe_linear_filtering', 'slwe_polynomial_filtering', 'sis_infty_duality', 'clwe_uncomputation', 'edcp_coset_filtering', 'bdd_coset_overlap').", "required": False},
                ],
            },
            {
                "name": "evaluate_electrical_resistance_workflow",
                "description": "Guided workflow to analyze a resistive network (Kirchhoff/Thomson/Foster/Cheeger invariants), compare Wang quantum walks vs Ito-Jeffery span programs vs QSVT/Kron/Fourier strategies on the Pareto frontier, and estimate R_{s,t}, voltages, or currents.",
                "arguments": [
                    {"name": "network_description", "description": "Electrical network name (e.g. 'wheatstone_bridge_unbalanced', 'resistor_cube_q3_body', 'hypercube_q20') or edge list.", "required": True},
                    {"name": "problem_type", "description": "Target problem ('effective_resistance', 'dissipated_power', 'node_voltage', 'edge_current', 'foster_leverage_trace', 'st_connectivity_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_discrete_log_workflow",
                "description": "Guided workflow to analyze a modular, elliptic-curve, short-exponent, or semigroup discrete-logarithm instance, compare Shor / Kitaev / Ekera / Proos-Zalka / Banin-Tsaban / dyadic strategies on the Pareto frontier, and recover s.",
                "arguments": [
                    {"name": "instance_description", "description": "Discrete-log instance (e.g. 'shor_mod7_primitive', 'ec_f11_prime_ord13', 'ekera_short_mod23_m3', 'semigroup_mod24_cycle', 'nist_p256').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('modular_dlp', 'short_dlp', 'elliptic_curve_dlp', 'semigroup_dlp', 'hidden_linear_hsp', 'character_phase_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_factoring_workflow",
                "description": "Guided workflow to analyze a composite integer or cryptographic RSA/safe-semiprime/multiprime modulus, compare Shor / Kitaev / Ekera-Hastad / Grosshans / Regev / GEECM strategies on the Pareto frontier, and recover prime factors.",
                "arguments": [
                    {"name": "instance_description", "description": "Factoring instance (e.g. 'shor_15_canonical', 'ekera_hastad_33', 'grosshans_safe_77', 'regev_lattice_35', 'rsa_2048').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('prime_factorization', 'rsa_semiprime', 'safe_semiprime', 'small_factor_ecm', 'multidimensional_lattice', 'dqc1_gcd_trace_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_pells_equation_workflow",
                "description": "Guided workflow to analyze a nonsquare discriminant d or real-quadratic ideal, compare Hallgren [49] / Schmidt [131] / Kitaev / PIP / Richaud-Degert strategies on the Pareto frontier, and compute floor(R + 1/2), R, (x_1, y_1), or infrastructure distances.",
                "arguments": [
                    {"name": "instance_description", "description": "Pell's Equation instance (e.g. 'pell_d13_narayana_odd', 'pell_d61_bhaskara_fermat', 'pip_buchmann_williams_d13', 'factor_via_pell_77', 'rd_plus1_b4096').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('pell_regulator', 'negative_pell', 'principal_ideal_distance', 'factoring_via_pell', 'fundamental_unit_ring_of_integers', 'regulator_phase_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_principal_ideal_workflow",
                "description": "Guided workflow to analyze a real-quadratic, imaginary-quadratic, cyclotomic, or arbitrary-degree number-field ideal, compare Hallgren [49] / Schmidt [131] / Biasse-Song [329] / CDPR16 strategies on the Pareto frontier, and decide principality & compute floor(ln(alpha) + 1/2).",
                "arguments": [
                    {"name": "instance_description", "description": "Principal Ideal instance (e.g. 'pip_d13_principal_gen', 'pip_d61_exponential_challenge', 'pip_d10_nonprincipal_ramified', 'biasse_song_cubic_q_cbrt2', 'cyclotomic_q_zeta7_rank2_pip').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('real_quadratic_pip', 'arbitrary_degree_pip', 'cyclotomic_short_pip', 'imaginary_quadratic_pip', 'factoring_via_pip', 'generator_phase_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_unit_group_workflow",
                "description": "Guided workflow to analyze Dirichlet unit groups O_K^* ~= mu(K) x Z^r of real-quadratic, cubic, cyclotomic, or arbitrary-degree number fields, compare Hallgren [50] / Schmidt-Vollmer [116] / EHKS [213] / Biasse-Song [329] strategies on the Pareto frontier, and compute fundamental units & regulators.",
                "arguments": [
                    {"name": "instance_description", "description": "Unit Group instance (e.g. 'unit_q_sqrt13_maximal_order', 'cubic_real_shanks_disc49', 'biquadratic_q_sqrt2_sqrt3', 'cyclotomic_q_zeta7', 'torsion_eisenstein_q_zeta3').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('real_quadratic_unit_group', 'cubic_unit_group', 'arbitrary_degree_unit_group', 'cyclotomic_unit_group', 'torsion_roots_of_unity', 'regulator_phase_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_class_group_workflow",
                "description": "Guided workflow to analyze ideal class groups Cl(O_K) ~= Z/d_1Z x ... x Z/d_kZ of imaginary/real quadratic, non-cyclic, cubic, cyclotomic, or arbitrary-degree number fields, compare Hallgren [50] / Biasse-Song [329] / Schmidt-Vollmer [116] / Gauss QPE strategies on the Pareto frontier, and certify class numbers & invariant factors.",
                "arguments": [
                    {"name": "instance_description", "description": "Class Group instance (e.g. 'iq_disc_neg23_h3', 'iq_disc_neg84_z2xz2', 'iq_disc_neg255_z2xz6', 'cubic_q_cbrt7_h3', 'cyclotomic_q_zeta23_h3').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('imaginary_quadratic_class_group', 'real_quadratic_class_group', 'noncyclic_class_group', 'cubic_class_group', 'arbitrary_degree_class_group', 'cyclotomic_class_group', 'class_character_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_gauss_sums_workflow",
                "description": "Guided workflow to analyze finite-field F_{p^r} or finite-ring unit (Z/NZ)^* Gauss sums, compare van Dam & Seroussi [90] / GF(2^r) trace-dual / Geraci-Lidar [47] Potts / Tal [620] Jacobi factorial strategies on the Pareto frontier, and estimate Gauss phases, discrete logs, or modular factorials.",
                "arguments": [
                    {"name": "instance_description", "description": "Gauss Sums instance (e.g. 'f5_quartic_primitive', 'gf8_extension_septic', 'ring_z8_primitive_even', 'dlp_via_gauss_f11', 'tal_factorial_p13_d3').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('prime_field_gauss_sum', 'extension_field_gauss_sum', 'finite_ring_unit_gauss_sum', 'discrete_log_via_gauss_sum', 'potts_cyclic_gauss_partition', 'modular_factorial_jacobi_sum', 'gauss_phase_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_structured_lattices_workflow",
                "description": "Guided workflow to analyze ideal and module lattices under canonical Minkowski embeddings, compare CDPR16 [596] / CDW21 [597] Stickelberger / PHS19 [598] / Twisted-PHS [600] / module-filtration strategies on the Pareto frontier, and recover short generators or Approx-SVP vectors.",
                "arguments": [
                    {"name": "instance_description", "description": "Structured Lattice instance (e.g. 'cyc_m8_short_generator', 'cyc_m12_composite_conductor_svp', 'cyc_m23_stickelberger_nonprincipal', 'rq_d13_twisted_phs_svp', 'module_rank2_zi_svp').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('cyclotomic_short_generator', 'cyclotomic_ideal_svp', 'number_field_phs_ideal_svp', 'module_lattice_svp', 'stickelberger_class_relation', 'lattice_theta_phase_witness').", "required": False},
                ],
            },
            {
                "name": "evaluate_linear_systems_workflow",
                "description": "Guided workflow to analyze a sparse, rectangular, ill-conditioned, or dense linear system f(A)b (including SPAI preconditioning & low-rank dequantization checks), compare HHL [104] / VTAA [138] / CKS [263] / QSVT [433] / Costa Adiabatic [494] strategies on the Pareto frontier, and estimate <x|M|x> or <c|f(A)|b>.",
                "arguments": [
                    {"name": "instance_description", "description": "Linear Systems instance (e.g. 'hhl_dyadic_spd_4', 'cks_indefinite_sparse_4', 'overdetermined_least_squares_4x2', 'clader_ill_conditioned_spai_4', 'fem_well_conditioned_q40').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('solution_state_expectation', 'bilinear_overlap', 'least_squares_moore_penrose', 'preconditioned_spai_scattering', 'dqc1_resolvent_trace').", "required": False},
                ],
            },
            {
                "name": "evaluate_linear_differential_equations_workflow",
                "description": "Guided workflow to analyze a linear ODE, coupled harmonic oscillator network, or discretized PDE (Duhamel/Liouville/Lumer-Phillips/LCHS/heat-speedup checks), compare Berry [156] / BCOW [410] / Low-Su [459] / Babbush [440] / Costa [369] / Childs-Liu [416, 442] strategies on the Pareto frontier, and estimate <x(T)|M|x(T)>, <c, x(T)>, or DQC1 propagator traces.",
                "arguments": [
                    {"name": "instance_description", "description": "Linear ODE/PDE instance (e.g. 'inhomogeneous_damped_spiral_4', 'babbush_expander_oscillators_4', 'costa_wave_1d_dirichlet_4', 'helmholtz_fem_1d_4', 'expander_oscillators_q40').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('inhomogeneous_ode_state_expectation', 'solution_bilinear_overlap', 'coupled_harmonic_oscillators', 'hyperbolic_wave_equation', 'elliptic_helmholtz_fem', 'dqc1_propagator_trace').", "required": False},
                ],
            },
            {
                "name": "evaluate_nonlinear_differential_equations_workflow",
                "description": "Guided workflow to analyze a nonlinear ODE, reaction-diffusion PDE, Gross-Pitaevskii NLSE, Vlasov plasma kinetic system, financial SDE, or turbulent PDF (Carleman R < 1 / Krovi log-norm / BBGKY / Cole-Hopf / Garman ITE checks), compare synthesis strategies on the Pareto frontier, and estimate <u(T)|M|u(T)>, <c, u(T)>, or QAE expectations.",
                "arguments": [
                    {"name": "instance_description", "description": "Nonlinear ODE/PDE/SDE instance (e.g. 'carleman_dissipative_quadratic_2', 'krovi_defective_dissipative_2', 'gross_pitaevskii_nlse_2', 'vlasov_landau_hermite_4', 'sde_cir_nonlinear_mlmc_4', 'bernoulli_logistic_q50').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('dissipative_quadratic_ode_state', 'solution_bilinear_overlap', 'reaction_diffusion_nonlinear_pde', 'nonlinear_schrodinger_mean_field', 'vlasov_poisson_plasma_pde', 'stochastic_sde_mlmc_payoff', 'turbulent_reacting_flow_pdf', 'black_scholes_option_ite').", "required": False},
                ],
            },
            {
                "name": "evaluate_spectral_sums_workflow",
                "description": "Guided workflow to analyze a sparse SPD, non-Hermitian, rectangular, PSD density, or graph Laplacian matrix (Hadamard / AM-GM / Jacobi / Kirchhoff checks), compare GLM [528] QPE spectral sampling vs Luongo-Shao [527] QSVT+QAE vs Mercator/Frullani/Walsh strategies on the Pareto frontier, and estimate ln det(A), Tr(A^{-1}), Von Neumann entropy, Schatten p-norms, or spanning-tree counts.",
                "arguments": [
                    {"name": "instance_description", "description": "Spectral Sums instance (e.g. 'glm_dyadic_spd_4', 'luongo_shao_tridiagonal_spd_4', 'von_neumann_gibbs_density_4', 'kirchhoff_cube_q3_spanning_trees_8', 'hypercube_spd_q50').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('log_determinant', 'trace_inverse', 'von_neumann_entropy', 'schatten_p_norm', 'exponential_partition_trace', 'spanning_tree_log_count', 'triangle_count_trace').", "required": False},
                ],
            },
            {
                "name": "evaluate_decoded_quantum_interferometry_workflow",
                "description": "Guided workflow to analyze a Max-XORSAT, Reed-Solomon OPI, sparse LDPC, Hermitian AG HOPI, MaxCut, or Pauli Hamiltonian DQI instance (Krawtchouk/Jacobi semicircle, soft KV radius, cycle-space girth), compare synthesis strategies on the Pareto frontier, and sample/estimate optimal solutions.",
                "arguments": [
                    {"name": "instance_description", "description": "DQI instance (e.g. 'max_xorsat_parity_4x3', 'reed_solomon_opi_f5_4x3', 'hermitian_ag_hopi_h2_5x4', 'parekh_maxcut_cycle_c5', 'opi_reed_solomon_f65537_m65536').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('max_xorsat', 'optimal_polynomial_intersection', 'ldpc_sparse_xorsat', 'hermitian_ag_hopi', 'maxcut_graph_dqi', 'hamiltonian_dqi_gibbs').", "required": False},
                ],
            },
            {
                "name": "evaluate_quantum_approximate_optimization_workflow",
                "description": "Guided workflow to analyze a MaxCut, Max-E3LIN2, LABS sidelobe/merit-factor, Boolean k-SAT, high-girth 3-regular, Sherrington-Kirkpatrick, or Hamming-constrained bisection instance, compare QAOA synthesis strategies on the Pareto frontier, and execute multi-SDK QAOA.",
                "arguments": [
                    {"name": "instance_description", "description": "QAOA instance (e.g. 'ring_of_disagreements_c4', 'triangle_free_3regular_k33', 'labs_barker_n5', 'fgg_max_e3lin2_bounded_4v_4c', 'high_girth_3regular_n1000_g16').", "required": True},
                    {"name": "problem_type", "description": "Target problem ('maxcut', 'max_e3lin2', 'labs_merit_factor', 'boolean_ksat', 'high_girth_3regular_maxcut', 'sherrington_kirkpatrick', 'hamming_constrained_bisection').", "required": False},
                ],
            },
            {
                "name": "optimize_variational_and_pulses_workflow",
                "description": "Guided workflow combining differentiable QNG/Adam subroutine optimization with pulse-schedule lowering, OpenQASM 3 defcal export, and GRAPE optimal control.",
                "arguments": [
                    {"name": "model_description", "description": "Target Hamiltonian or native gate specification.", "required": True},
                    {"name": "modality", "description": "Physical hardware modality ('superconducting_transmon', 'trapped_ion', 'neutral_atom').", "required": False},
                ],
            },
            {
                "name": "qec_and_drift_aware_compilation_workflow",
                "description": "Guided workflow for qLDPC/Surface-Code BP-OSD decoding, lattice surgery compilation, and live telemetry drift-aware recompilation.",
                "arguments": [
                    {"name": "device_name", "description": "Target calibrated device name (e.g. 'ibm_eagle_patch', 'ibm_heron_tunable').", "required": True},
                    {"name": "code_family", "description": "QEC code family ('bivariate_bicycle_qldpc', 'rotated_surface', 'steane_color').", "required": False},
                ],
            },
        ]

    def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        model_desc = args.get("model_description", "2-qubit H2 molecule")
        if name == "design_hamiltonian_simulation":
            sdk = args.get("target_sdk", "qiskit")
            text = (
                f"Analyze the Hamiltonian for '{model_desc}' using `analyze_hamiltonian`, compare "
                f"product-formula vs block-encoded methods with `run_pareto_benchmark`, then compile "
                f"and verify time evolution in `{sdk}` using `simulate_hamiltonian`."
            )
        elif name == "prepare_eigenstate_workflow":
            idx = args.get("eigenstate_index", 0)
            text = (
                f"Inspect the spectral gap of '{model_desc}' via `analyze_hamiltonian`, then prepare "
                f"eigenstate index k={idx} using `prepare_eigenstate_or_thermal_state` (comparing `qsvt_chebyshev`, "
                f"`qite`, and `qpe_projection`) and report fidelity and energy expectation value."
            )
        elif name == "prepare_thermal_gibbs_workflow":
            beta = args.get("beta", 1.5)
            text = (
                f"Compute exact/asymptotic canonical thermodynamics of '{model_desc}' at beta={beta} using "
                f"`analyze_hamiltonian`, then synthesize the Gibbs thermal state via `prepare_eigenstate_or_thermal_state` "
                f"(using `qsvt_chebyshev`, `qite`, or `oft_gibbs_sampler`) and verify Uhlmann fidelity and <H>_beta."
            )
        elif name == "probe_quantum_chaos_workflow":
            t_pr = args.get("evolution_time", 1.0)
            text = (
                f"Characterize scrambling, butterfly velocity, MSS chaos bound, and spectral spacing of '{model_desc}' "
                f"via `analyze_quantum_chaos`, compare `swingle_interferometric` vs `dqc1_hadamard_trace` with "
                f"`run_pareto_benchmark` (`algorithm='otoc'`), and execute both OTOC and Loschmidt echo circuits at "
                f"t={t_pr} using `estimate_quantum_chaos_or_correlator`."
            )
        elif name == "evaluate_knot_invariant_workflow":
            knot_desc = args.get("knot_description", "trefoil")
            clos = args.get("closure", "plat")
            text = (
                f"Inspect writhe, link components, fusion dimensions, and Khovanov Betti table of '{knot_desc}' "
                f"(closure='{clos}') using `analyze_knot_invariants`, benchmark topological synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='knot_invariants'`), and evaluate Jones/HOMFLY-PT/Khovanov "
                f"invariants using `estimate_knot_invariant`."
            )
        elif name == "evaluate_three_manifold_workflow":
            mfld_desc = args.get("manifold_description", "poincare_sphere")
            pres_desc = args.get("presentation", "heegaard")
            text = (
                f"Inspect classical H_1 homology, Verlinde surface dimensions, Turaev-Walker |Z_r|^2 == TV_r identity, "
                f"and cohomology Betti numbers of '{mfld_desc}' (presentation='{pres_desc}') using `analyze_three_manifold`, "
                f"benchmark synthesis strategies via `run_pareto_benchmark` (`algorithm='three_manifold_invariants'`), and "
                f"evaluate WRT and Turaev-Viro invariants using `estimate_three_manifold_invariant`."
            )
        elif name == "evaluate_partition_function_workflow":
            pf_model = args.get("model_description", "k4_spin_glass")
            pf_beta = args.get("beta", "0.65j")
            text = (
                f"Inspect exact/asymptotic thermodynamics, Ising-Potts & Eulerian dualities, Markov spectral gap, "
                f"and Chebyshev cooling schedule of '{pf_model}' at beta={pf_beta} using `analyze_partition_function`, "
                f"benchmark synthesis strategies via `run_pareto_benchmark` (`algorithm='partition_functions'`), and "
                f"estimate Z(beta) and Helmholtz free energy F using `estimate_partition_function`."
            )
        elif name == "evaluate_weight_enumerator_workflow":
            we_code = args.get("code_description", "knill_laflamme_bqp_4")
            we_type = args.get("enumerator_type", "auto")
            text = (
                f"Inspect exact/analytical weight spectra, MacWilliams dual identities, cyclotomic cosets, and QEC "
                f"shadow bounds of '{we_code}' (enumerator_type='{we_type}') using `analyze_weight_enumerator`, "
                f"benchmark synthesis strategies via `run_pareto_benchmark` (`algorithm='weight_enumerators'`), and "
                f"evaluate S(x, y) or certify minimum distance using `estimate_weight_enumerator`."
            )
        elif name == "evaluate_matrix_powers_workflow":
            mp_mat = args.get("matrix_description", "janzing_wocjan_ternary_4")
            mp_pow = args.get("power", 3)
            text = (
                f"Inspect spectral norm bounds, O(sqrt(m log(1/eps))) Chebyshev degree savings, and exact/analytical "
                f"moments of '{mp_mat}' at m={mp_pow} using `analyze_matrix_powers`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='matrix_powers'`), and evaluate (A^m)_{{ij}} or Tr(A^m)/N using "
                f"`estimate_matrix_power`."
            )
        elif name == "evaluate_string_rewriting_workflow":
            sr_sys = args.get("system_description", "janzing_wocjan_bqp_4")
            sr_steps = args.get("steps", 3)
            text = (
                f"Inspect Parikh monoid invariants, Janzing-Wocjan growth/gap promises, and exact/CYK derivation "
                f"counts of '{sr_sys}' at steps m={sr_steps} using `analyze_string_rewriting`, compare synthesis "
                f"strategies via `run_pareto_benchmark` (`algorithm='string_rewriting'`), and estimate Delta(m) or "
                f"N_m(s -> t) using `estimate_string_rewriting`."
            )
        elif name == "evaluate_probabilistic_sampling_workflow":
            ps_inst = args.get("instance_description", "shepherd_bremner_qr_5")
            ps_dt = args.get("distribution_type", "auto")
            text = (
                f"Inspect exact matroid cycle biases, Ryser permanents, Porter-Thomas Linear XEB, or log-concave "
                f"annealing schedules of '{ps_inst}' (distribution_type='{ps_dt}') using `analyze_probabilistic_sampling`, "
                f"compare synthesis strategies via `run_pareto_benchmark` (`algorithm='probabilistic_sampling'`), and "
                f"execute sampling or permanent/Z_f estimation using `estimate_probabilistic_sampling`."
            )
        elif name == "evaluate_zeta_function_workflow":
            zf_curve = args.get("curve_description", "hyperelliptic_g2_f3")
            zf_type = args.get("zeta_type", "auto")
            text = (
                f"Inspect exact Weil L-polynomials Q_f(T), Kedlaya-Fried cyclic resultants |Jac(C)(F_{{q^r}})|, "
                f"Frobenius eigenangles, Gauss/Jacobi sums, or critical-line precision of '{zf_curve}' "
                f"(zeta_type='{zf_type}') using `analyze_zeta_function`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='zeta_functions'`), and evaluate N_r, Q_f(T), or zeta(s) "
                f"using `estimate_zeta_function`."
            )
        elif name == "evaluate_group_representation_workflow":
            gr_inst = args.get("instance_description", "s3_standard_2_1")
            gr_pt = args.get("problem_type", "auto")
            text = (
                f"Inspect exact hook-length / Weyl dimensions, classical-vs-quantum Panova/Jordan scaling, "
                f"and reference values of '{gr_inst}' (problem_type='{gr_pt}') using `analyze_group_representation`, "
                f"compare Young-Yamanouchi / Schur / Majorana / Jucys-Murphy GPE strategies via `run_pareto_benchmark` "
                f"(`algorithm='group_representations'`), and evaluate matrix elements or multiplicities using "
                f"`estimate_group_representation`."
            )
        elif name == "evaluate_lattice_filtering_workflow":
            lf_inst = args.get("instance_description", "clz_slwe_uniform_q5_b1")
            lf_pt = args.get("problem_type", "auto")
            text = (
                f"Inspect DFT rank, Gram-Schmidt norm bounds, zero-false-positive guarantees, and CLZ22 sample "
                f"complexity of '{lf_inst}' (problem_type='{lf_pt}') using `analyze_lattice_filtering`, compare "
                f"synthesis strategies via `run_pareto_benchmark` (`algorithm='lattice_filtering'`), and execute "
                f"filtering, SIS^infty sampling, or BDD coset overlap using `estimate_lattice_filtering`."
            )
        elif name == "evaluate_electrical_resistance_workflow":
            er_net = args.get("network_description", "wheatstone_bridge_unbalanced")
            er_pt = args.get("problem_type", "effective_resistance")
            text = (
                f"Inspect Kirchhoff/Thomson/Foster/Cheeger invariants and Wang [210] / Ito-Jeffery [280] query "
                f"bounds of '{er_net}' (problem_type='{er_pt}') using `analyze_electrical_resistance`, compare "
                f"quantum walk, span-program, QSVT, Fourier-Cayley, and Kron strategies via `run_pareto_benchmark` "
                f"(`algorithm='electrical_resistance'`), and estimate R_{{s,t}}, node voltages, or edge currents "
                f"using `estimate_electrical_resistance`."
            )
        elif name == "evaluate_discrete_log_workflow":
            dl_inst = args.get("instance_description", "shor_mod7_primitive")
            dl_pt = args.get("problem_type", "modular_dlp")
            text = (
                f"Inspect subgroup order, Pohlig-Hellman CRT / Hasse / semigroup idempotent invariants, and "
                f"Shor [82] / Roetteler et al. [432] / Ekera [385] complexity bounds of '{dl_inst}' "
                f"(problem_type='{dl_pt}') using `analyze_discrete_log`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='discrete_log'`), and recover discrete logarithm s using "
                f"`estimate_discrete_log`."
            )
        elif name == "evaluate_factoring_workflow":
            fac_inst = args.get("instance_description", "shor_15_canonical")
            fac_pt = args.get("problem_type", "prime_factorization")
            text = (
                f"Inspect Shor [82, 125] good-base CRT probabilities, Carmichael/totient orders, and "
                f"Gidney-Ekera [431] / Regev / Harvey-Hittmeir [542] complexity bounds of '{fac_inst}' "
                f"(problem_type='{fac_pt}') using `analyze_factoring`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='factoring'`), and recover prime factors using "
                f"`estimate_factoring`."
            )
        elif name == "evaluate_pells_equation_workflow":
            pell_inst = args.get("instance_description", "pell_d13_narayana_odd")
            pell_pt = args.get("problem_type", "pell_regulator")
            text = (
                f"Inspect continued-fraction periods, telescopic regulator R = ln(x_1 + y_1 sqrt(d)), "
                f"unique rounded identifier floor(R + 1/2), and Hallgren [49] / Schmidt [131] complexity "
                f"bounds of '{pell_inst}' (problem_type='{pell_pt}') using `analyze_pells_equation`, compare "
                f"synthesis strategies via `run_pareto_benchmark` (`algorithm='pells_equation'`), and recover "
                f"regulators, units, or Principal Ideal distances using `estimate_pells_equation`."
            )
        elif name == "evaluate_principal_ideal_workflow":
            pip_inst = args.get("instance_description", "pip_d13_principal_gen")
            pip_pt = args.get("problem_type", "real_quadratic_pip")
            text = (
                f"Inspect Z[sqrt(d)] invertibility, S-unit Hermite Normal Form pivots, cyclotomic log-unit "
                f"bases, and Hallgren [49] / Schmidt [131] / Biasse-Song [329] complexity bounds of "
                f"'{pip_inst}' (problem_type='{pip_pt}') using `analyze_principal_ideal`, compare synthesis "
                f"strategies via `run_pareto_benchmark` (`algorithm='principal_ideal'`), and certify principality "
                f"and floor(ln(alpha) + 1/2) using `estimate_principal_ideal`."
            )
        elif name == "evaluate_unit_group_workflow":
            ug_inst = args.get("instance_description", "unit_q_sqrt13_maximal_order")
            ug_pt = args.get("problem_type", "real_quadratic_unit_group")
            text = (
                f"Inspect signature (r_1, r_2), Dirichlet unit rank r, torsion order w_K, regulator R_K, and "
                f"Hallgren [50] / Schmidt-Vollmer [116] / EHKS [213] complexity bounds of '{ug_inst}' "
                f"(problem_type='{ug_pt}') using `analyze_unit_group`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='unit_group'`), and compute fundamental units & regulators "
                f"using `estimate_unit_group`."
            )
        elif name == "evaluate_class_group_workflow":
            cg_inst = args.get("instance_description", "iq_disc_neg23_h3")
            cg_pt = args.get("problem_type", "imaginary_quadratic_class_group")
            text = (
                f"Inspect class number h_K, Smith Normal Form invariant factors, reduced binary quadratic forms, "
                f"Minkowski/Bach GRH bounds, and Hallgren [50] / Biasse-Song [329] complexity profiles of '{cg_inst}' "
                f"(problem_type='{cg_pt}') using `analyze_class_group`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='class_group'`), and execute class-group circuits using "
                f"`estimate_class_group`."
            )
        elif name == "evaluate_gauss_sums_workflow":
            gs_inst = args.get("instance_description", "f5_quartic_primitive")
            gs_pt = args.get("problem_type", "prime_field_gauss_sum")
            text = (
                f"Inspect Weil |G|=sqrt(q) magnitudes, Gauss quadratic signs, Davenport-Hasse lifts, Ramanujan "
                f"sums, and van Dam & Seroussi [90] / Tal [620, 621] complexity bounds of '{gs_inst}' "
                f"(problem_type='{gs_pt}') using `analyze_gauss_sums`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='gauss_sums'`), and execute Gauss-sum circuits using "
                f"`estimate_gauss_sums`."
            )
        elif name == "evaluate_structured_lattices_workflow":
            sl_inst = args.get("instance_description", "cyc_m8_short_generator")
            sl_pt = args.get("problem_type", "cyclotomic_short_generator")
            text = (
                f"Inspect canonical Minkowski covolumes det(psi(I)) = N(I)*sqrt(|Delta_K|), AM-GM & Minkowski "
                f"bounds, Stickelberger relations, and CDPR16 [596] / CDW21 [597] / Twisted-PHS [600] complexity "
                f"profiles of '{sl_inst}' (problem_type='{sl_pt}') using `analyze_structured_lattices`, compare "
                f"synthesis strategies via `run_pareto_benchmark` (`algorithm='structured_lattices'`), and recover "
                f"short generators or Approx-SVP vectors using `estimate_structured_lattices`."
            )
        elif name == "evaluate_linear_systems_workflow":
            ls_inst = args.get("instance_description", "hhl_dyadic_spd_4")
            ls_pt = args.get("problem_type", "solution_state_expectation")
            text = (
                f"Inspect spectral conditioning kappa(A), Moore-Penrose / Kantorovich invariants, SPAI "
                f"preconditioning [249], and HHL [104] / VTAA [138] / CKS [263] / QSVT [433] / Costa22 [494] "
                f"vs low-rank dequantization [644, 677] profiles of '{ls_inst}' (problem_type='{ls_pt}') using "
                f"`analyze_linear_systems`, compare synthesis strategies via `run_pareto_benchmark` "
                f"(`algorithm='linear_systems'`), and evaluate <x|M|x> or <c|f(A)|b> using `estimate_linear_systems`."
            )
        elif name == "evaluate_linear_differential_equations_workflow":
            ode_inst = args.get("instance_description", "inhomogeneous_damped_spiral_4")
            ode_pt = args.get("problem_type", "inhomogeneous_ode_state_expectation")
            text = (
                f"Inspect Duhamel variation-of-constants, Liouville-Jacobi Wronskian, Lumer-Phillips log-norm, "
                f"energy conservation [440], and Berry [156] / BCOW [410] / Low-Su [459] / Linden et al. [446] "
                f"complexity profiles of '{ode_inst}' (problem_type='{ode_pt}') using "
                f"`analyze_linear_differential_equations`, compare synthesis strategies via `run_pareto_benchmark` "
                f"(`algorithm='linear_differential_equations'`), and evaluate <x(T)|M|x(T)>, <c, x(T)>, or "
                f"DQC1 propagator traces using `estimate_linear_differential_equations`."
            )
        elif name == "evaluate_nonlinear_differential_equations_workflow":
            nl_inst = args.get("instance_description", "carleman_dissipative_quadratic_2")
            nl_pt = args.get("problem_type", "dissipative_quadratic_ode_state")
            text = (
                f"Inspect Carleman R < 1 convergence [426], Krovi log-norm contraction [441], BBGKY mean-field "
                f"trace distances [427], Vlasov Hermitianization [417], and QAE MLMC/PDF speedups [443-450] of "
                f"'{nl_inst}' (problem_type='{nl_pt}') using `analyze_nonlinear_differential_equations`, compare "
                f"synthesis strategies via `run_pareto_benchmark` (`algorithm='nonlinear_differential_equations'`), "
                f"and evaluate <u(T)|M|u(T)>, <c, u(T)>, or QAE expectations using `estimate_nonlinear_differential_equations`."
            )
        elif name == "evaluate_spectral_sums_workflow":
            ss_inst = args.get("instance_description", "glm_dyadic_spd_4")
            ss_pt = args.get("problem_type", "log_determinant")
            text = (
                f"Inspect spectral conditioning kappa(A), Hadamard/Jensen/Jacobi/Kirchhoff invariants, and "
                f"Giovannetti-Lloyd-Maccone [528] QPE vs Luongo-Shao [527] QSVT+QAE complexity bounds of "
                f"'{ss_inst}' (problem_type='{ss_pt}') using `analyze_spectral_sums`, compare synthesis "
                f"strategies via `run_pareto_benchmark` (`algorithm='spectral_sums'`), and evaluate "
                f"ln det(A), Tr(A^-1), Von Neumann entropy, Schatten p-norms, or Kirchhoff spanning trees "
                f"using `estimate_spectral_sums`."
            )
        elif name == "evaluate_decoded_quantum_interferometry_workflow":
            dqi_inst = args.get("instance_description", "max_xorsat_parity_4x3")
            dqi_pt = args.get("problem_type", "max_xorsat")
            text = (
                f"Inspect dual distance d(C^perp), tridiagonal Krawtchouk/Jacobi semicircle bounds [453], "
                f"Chailloux-Tillich soft-decoding radius [534], Gu-Jordan AG alphabet savings [547], and "
                f"Parekh MaxCut cycle rank [545] of '{dqi_inst}' (problem_type='{dqi_pt}') using "
                f"`analyze_decoded_quantum_interferometry`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='decoded_quantum_interferometry'`), and execute DQI "
                f"using `estimate_decoded_quantum_interferometry`."
            )
        elif name == "evaluate_quantum_approximate_optimization_workflow":
            qaoa_inst = args.get("instance_description", "ring_of_disagreements_c4")
            qaoa_pt = args.get("problem_type", "maxcut")
            text = (
                f"Inspect exact p=1 Wang-Hadfield-FGG expectations [242], high-girth tree-lightcone bounds "
                f"[452, 531], spin-boson Parisi scaling [532], LABS/k-SAT Grover speedups [451, 476], and "
                f"Pontryagin bang-bang switching functions [314] of '{qaoa_inst}' (problem_type='{qaoa_pt}') "
                f"using `analyze_quantum_approximate_optimization`, compare synthesis strategies via "
                f"`run_pareto_benchmark` (`algorithm='quantum_approximate_optimization'`), and execute QAOA "
                f"using `estimate_quantum_approximate_optimization`."
            )
        elif name == "optimize_variational_and_pulses_workflow":
            mod_p = args.get("modality", "superconducting_transmon")
            text = (
                f"Optimize a variational subroutine for '{model_desc}' using `differentiate_and_optimize_subroutine` "
                f"(`optimizer='qng'`), verify circuit optimizations with `optimize_and_verify_circuit`, and lower "
                f"the bound circuit onto `{mod_p}` pulses + OpenQASM 3 `defcal` using `compile_and_synthesize_pulses`."
            )
        elif name == "qec_and_drift_aware_compilation_workflow":
            dev_n = args.get("device_name", "ibm_eagle_patch")
            cf_n = args.get("code_family", "bivariate_bicycle_qldpc")
            text = (
                f"Monitor live hardware calibration drift and select noise-aware physical subgraphs on `{dev_n}` "
                f"using `monitor_telemetry_and_recompile`, then evaluate fault-tolerant `{cf_n}` BP-OSD decoding "
                f"and lattice surgery schedules via `compile_qec_and_decode`."
            )
        else:
            raise ValueError(f"Unknown MCP prompt '{name}'.")
        return {
            "description": f"TQG guided workflow: {name}",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    def read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "tqg://zoo/catalog":
            entries = [
                {
                    "slug": e.slug,
                    "title": e.title,
                    "category": e.category,
                    "speedup": e.speedup,
                    "implemented_languages": list(e.implemented_languages),
                }
                for e in ZooRegistry.list_entries()
            ]
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(entries, indent=2)}
        if uri == "tqg://languages/status":
            avail = set(LanguageRegistry.available_languages())
            status = {lang: (lang in avail) for lang in LanguageRegistry.registered_languages()}
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(status, indent=2)}
        if uri == "tqg://runtime/native_core":
            from tqg.native_accel import native_core_info

            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(native_core_info(), indent=2)}
        if uri == "tqg://hardware/telemetry_snapshots":
            from tqg.hardware.snapshots import CALIBRATED_SNAPSHOTS

            snaps = {
                k: {
                    "modality": v.modality,
                    "max_qubits": v.max_qubits,
                    "basis_gates": list(v.basis_gates),
                    "coupling_topology": v.coupling_topology,
                }
                for k, v in CALIBRATED_SNAPSHOTS.items()
            }
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(snaps, indent=2)}

        repo_root = Path(__file__).resolve().parents[2]
        manual_map = {
            "tqg://manuals/cirq": repo_root / "docs" / "manuals" / "hamiltonian_simulation_cirq.md",
            "tqg://manuals/qiskit": repo_root / "docs" / "manuals" / "hamiltonian_simulation_qiskit.md",
            "tqg://manuals/eigenstates_and_thermal_states": repo_root / "docs" / "manuals" / "eigenstates_and_thermal_states.md",
            "tqg://manuals/quantum_chaos_and_dynamical_correlations": repo_root / "docs" / "manuals" / "quantum_chaos_and_dynamical_correlations.md",
            "tqg://manuals/knot_invariants": repo_root / "docs" / "manuals" / "knot_invariants.md",
            "tqg://manuals/three_manifold_invariants": repo_root / "docs" / "manuals" / "three_manifold_invariants.md",
            "tqg://manuals/partition_functions": repo_root / "docs" / "manuals" / "partition_functions.md",
            "tqg://manuals/weight_enumerators": repo_root / "docs" / "manuals" / "weight_enumerators.md",
            "tqg://manuals/matrix_powers": repo_root / "docs" / "manuals" / "matrix_powers.md",
            "tqg://manuals/string_rewriting": repo_root / "docs" / "manuals" / "string_rewriting.md",
            "tqg://manuals/probabilistic_sampling": repo_root / "docs" / "manuals" / "probabilistic_sampling.md",
            "tqg://manuals/zeta_functions": repo_root / "docs" / "manuals" / "zeta_functions.md",
            "tqg://manuals/group_representations": repo_root / "docs" / "manuals" / "group_representations.md",
            "tqg://manuals/lattice_filtering": repo_root / "docs" / "manuals" / "lattice_filtering.md",
            "tqg://manuals/electrical_resistance": repo_root / "docs" / "manuals" / "electrical_resistance.md",
            "tqg://manuals/discrete_log": repo_root / "docs" / "manuals" / "discrete_log.md",
            "tqg://manuals/factoring": repo_root / "docs" / "manuals" / "factoring.md",
            "tqg://manuals/pells_equation": repo_root / "docs" / "manuals" / "pells_equation.md",
            "tqg://manuals/principal_ideal": repo_root / "docs" / "manuals" / "principal_ideal.md",
            "tqg://manuals/unit_group": repo_root / "docs" / "manuals" / "unit_group.md",
            "tqg://manuals/class_group": repo_root / "docs" / "manuals" / "class_group.md",
            "tqg://manuals/gauss_sums": repo_root / "docs" / "manuals" / "gauss_sums.md",
            "tqg://manuals/structured_lattices": repo_root / "docs" / "manuals" / "structured_lattices.md",
            "tqg://manuals/linear_systems": repo_root / "docs" / "manuals" / "linear_systems.md",
            "tqg://manuals/linear_differential_equations": repo_root / "docs" / "manuals" / "linear_differential_equations.md",
            "tqg://manuals/nonlinear_differential_equations": repo_root / "docs" / "manuals" / "nonlinear_differential_equations.md",
            "tqg://manuals/spectral_sums": repo_root / "docs" / "manuals" / "spectral_sums.md",
            "tqg://manuals/decoded_quantum_interferometry": repo_root / "docs" / "manuals" / "decoded_quantum_interferometry.md",
            "tqg://manuals/quantum_approximate_optimization": repo_root / "docs" / "manuals" / "quantum_approximate_optimization.md",
        }
        if uri in manual_map:
            p = manual_map[uri]
            txt = p.read_text(encoding="utf-8") if p.exists() else _FALLBACK_MANUALS[uri]
            return {"uri": uri, "mimeType": "text/markdown", "text": txt}
        raise ValueError(f"Unknown MCP resource URI '{uri}'.")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "list_zoo_algorithms":
            entries = ZooRegistry.list_entries(
                category=args.get("category"),
                implemented_only=bool(args.get("implemented_only", False)),
            )
            return {
                "count": len(entries),
                "algorithms": [
                    {
                        "slug": e.slug,
                        "title": e.title,
                        "category": e.category,
                        "speedup": e.speedup,
                        "implemented_languages": list(e.implemented_languages),
                    }
                    for e in entries
                ],
            }

        if name == "get_algorithm_info":
            e = ZooRegistry.get_entry(str(args["algorithm"]))
            return {
                "slug": e.slug,
                "title": e.title,
                "category": e.category,
                "speedup": e.speedup,
                "module_namespace": e.module_namespace,
                "implemented_languages": list(e.implemented_languages),
                "summary": e.summary,
                "key_references": list(e.key_references),
            }

        if name == "list_languages":
            avail = set(LanguageRegistry.available_languages())
            return {
                "registered": LanguageRegistry.registered_languages(),
                "installed": sorted(avail),
                "hamiltonian_simulation_native_engines": tqg.HamiltonianSimulation.available_engines(),
                "eigenstates_and_thermal_states_native_engines": tqg.PreparingEigenstatesAndThermalStates.available_engines(),
                "quantum_chaos_native_engines": tqg.QuantumChaosAndDynamicalCorrelations.available_engines(),
                "knot_invariants_native_engines": tqg.KnotInvariants.available_engines(),
                "three_manifold_invariants_native_engines": tqg.ThreeManifoldInvariants.available_engines(),
                "partition_functions_native_engines": tqg.PartitionFunctions.available_engines(),
                "weight_enumerators_native_engines": tqg.WeightEnumerators.available_engines(),
                "matrix_powers_native_engines": tqg.MatrixPowers.available_engines(),
                "string_rewriting_native_engines": tqg.StringRewriting.available_engines(),
                "probabilistic_sampling_native_engines": tqg.ProbabilisticSampling.available_engines(),
                "zeta_functions_native_engines": tqg.ZetaFunctions.available_engines(),
                "group_representations_native_engines": tqg.GroupRepresentations.available_engines(),
                "lattice_filtering_native_engines": tqg.LatticeProblemsByFiltering.available_engines(),
                "electrical_resistance_native_engines": tqg.ElectricalResistance.available_engines(),
                "discrete_log_native_engines": tqg.DiscreteLog.available_engines(),
                "factoring_native_engines": tqg.Factoring.available_engines(),
                "pells_equation_native_engines": tqg.PellsEquation.available_engines(),
                "principal_ideal_native_engines": tqg.PrincipalIdeal.available_engines(),
                "unit_group_native_engines": tqg.UnitGroup.available_engines(),
                "class_group_native_engines": tqg.ClassGroup.available_engines(),
                "gauss_sums_native_engines": tqg.GaussSums.available_engines(),
                "structured_lattices_native_engines": tqg.StructuredLattices.available_engines(),
                "linear_systems_native_engines": tqg.LinearSystems.available_engines(),
                "linear_differential_equations_native_engines": tqg.LinearDifferentialEquations.available_engines(),
                "nonlinear_differential_equations_native_engines": tqg.NonlinearDifferentialEquations.available_engines(),
                "spectral_sums_native_engines": tqg.SpectralSums.available_engines(),
                "decoded_quantum_interferometry_native_engines": tqg.DecodedQuantumInterferometry.available_engines(),
                "quantum_approximate_optimization_native_engines": tqg.QuantumApproximateOptimization.available_engines(),
            }

        if name == "analyze_hamiltonian":
            ham = PauliHamiltonian.from_any(args["hamiltonian"])
            t_val = float(args.get("evolution_time", 1.0))
            beta_val = float(args.get("beta", 1.0))
            eps = float(args.get("error_budget", 1e-4))
            cliques = ham.commuting_groups()
            thermo = analyze_spectrum_and_thermodynamics(ham, beta=beta_val)
            gap = float(thermo.get("spectral_gap") or 0.5)
            return {
                "num_qubits": ham.num_qubits,
                "num_terms": len(ham.terms),
                "one_norm": ham.one_norm,
                "commutator_bound_alpha": ham.commutator_bound_alpha(),
                "num_commuting_cliques": len(cliques),
                "thermodynamics_and_spectrum": thermo,
                "estimated_resources": {
                    "lie_trotter_steps": estimate_trotter_steps(ham, t_val, 1, eps),
                    "suzuki_order2_steps": estimate_trotter_steps(ham, t_val, 2, eps),
                    "suzuki_order4_steps": estimate_trotter_steps(ham, t_val, 4, eps),
                    "qdrift_samples": estimate_qdrift_samples(ham, t_val, eps),
                    "lcu_taylor_order": estimate_taylor_order(ham.one_norm * abs(t_val), eps),
                    "jacobi_anger_degree": estimate_jacobi_anger_degree(ham.one_norm * abs(t_val), eps),
                    "qsvt_eigenstate_degree": estimate_qsvt_filter_degree(ham.one_norm, max(gap, 0.1), eps),
                    "qsvt_gibbs_bessel_degree": estimate_gibbs_bessel_degree(0.5 * ham.one_norm * abs(beta_val), eps),
                    "qpe_ancillas": estimate_qpe_ancillas(2.0 * max(ham.one_norm, 0.5), max(gap, 0.1), eps),
                    "adiabatic_steps": estimate_adiabatic_steps(ham, max(gap, 0.1), eps)[1],
                    "oft_gibbs_steps": estimate_oft_gibbs_steps(ham, beta_val, eps),
                    "otoc_swingle_trotter_steps": estimate_otoc_evolution_steps(ham, t_val, error_budget=eps),
                    "dqc1_shots_eps_1e2": estimate_dqc1_shot_complexity(1e-2),
                },
            }

        if name == "compile_hamiltonian_subroutine":
            hp: dict[str, Any] = {
                "method": args.get("method", "commuting_trotter"),
                "suzuki_order": int(args.get("suzuki_order", 2)),
                "error_budget": float(args.get("error_budget", 1e-4)),
            }
            if args.get("trotter_steps") is not None:
                hp["trotter_steps"] = int(args["trotter_steps"])
            sub = tqg.build_hamiltonian_subroutine(
                args["hamiltonian"],
                time=args.get("evolution_time", 1.0),
                source_language=str(args.get("source_language", "auto")),
                num_ctrl_qubits=int(args.get("num_ctrl_qubits", 0)),
                inverse=bool(args.get("inverse", False)),
                **hp,
            )
            if args.get("amplify"):
                sub = sub.amplify()
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt == "openqasm2" and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            return {
                "resources": sub.resource_summary(),
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "simulate_hamiltonian":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            hp = {
                "method": args.get("method", "commuting_trotter"),
                "suzuki_order": int(args.get("suzuki_order", 2)),
                "error_budget": float(args.get("error_budget", 1e-4)),
            }
            if args.get("trotter_steps") is not None:
                hp["trotter_steps"] = int(args["trotter_steps"])
            res = tqg.simulate_hamiltonian(
                args["hamiltonian"],
                time=float(args.get("evolution_time", 1.0)),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                initial_state=args.get("initial_state"),
                observables=args.get("observables"),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **hp,
            )
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "l2_error_vs_exact": res.l2_error_vs_exact,
                "post_selection_probability": res.post_selection_probability,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "resources": res.resources,
            }

        if name == "compile_eigenstate_or_thermal_subroutine":
            st_type = str(args.get("state_type", "ground_state"))
            cfg = tqg.TQGConfig(
                algorithm="preparing_eigenstates_and_thermal_states",
                language=tqg.LanguageConfig(source_language=str(args.get("source_language", "auto"))),
                parameters={
                    "hamiltonian": args["hamiltonian"],
                    "state_type": st_type,
                    "beta": float(args.get("beta", 1.0)),
                    "eigenstate_index": int(args.get("eigenstate_index", 0)),
                    "target_energy": args.get("target_energy"),
                    "thermal_representation": str(args.get("thermal_representation", "mixed")),
                },
                hyperparameters={
                    "method": str(args.get("method", "auto")),
                    "error_budget": float(args.get("error_budget", 1e-4)),
                    "symbolic_parameters": bool(args.get("symbolic_parameters", False)),
                },
            )
            sub = tqg.compile_subroutine(cfg)
            if args.get("amplify"):
                sub = sub.amplify()
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "prepare_eigenstate_or_thermal_state":
            st_type = str(args.get("state_type", "ground_state"))
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            target_lang = str(args.get("target_language", "qiskit"))
            provider = "cirq_simulator" if target_lang.lower() in ("cirq", "cirq_gate") else "local_simulator"
            mode_val = str(args.get("mode", "density_matrix" if p2 > 0 else "statevector"))
            cfg = tqg.TQGConfig(
                algorithm="preparing_eigenstates_and_thermal_states",
                language=tqg.LanguageConfig(
                    source_language=str(args.get("source_language", "auto")),
                    target_language=target_lang,
                ),
                parameters={
                    "hamiltonian": args["hamiltonian"],
                    "state_type": st_type,
                    "beta": float(args.get("beta", 1.0)),
                    "eigenstate_index": int(args.get("eigenstate_index", 0)),
                    "target_energy": args.get("target_energy"),
                    "thermal_representation": str(args.get("thermal_representation", "mixed")),
                    "observables": args.get("observables"),
                },
                hyperparameters={
                    "method": str(args.get("method", "auto")),
                    "error_budget": float(args.get("error_budget", 1e-4)),
                },
                platform=tqg.PlatformConfig(
                    provider=provider,
                    mode=mode_val,  # type: ignore[arg-type]
                    shots=int(args.get("shots", 4096)),
                    noise=tqg.NoiseConfig(enabled=(p2 > 0.0), two_qubit_depolarizing=p2),
                    mitigation=tqg.MitigationConfig(zne_enabled=zne),
                ),
            )
            sub = tqg.compile_subroutine(cfg)
            if args.get("amplify"):
                sub = sub.amplify()
            res = tqg.ExecutionEngine().execute(sub, cfg)
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "state_type": st_type,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "l2_error_vs_exact": res.l2_error_vs_exact,
                "trace_distance_vs_exact": res.raw_backend_data.get("trace_distance_vs_exact"),
                "post_selection_probability": res.post_selection_probability,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_quantum_chaos":
            if bool(args.get("brickwork_only", False)) or args.get("hamiltonian") is None:
                return estimate_1d_brickwork_otoc_classical(
                    int(args.get("num_qubits", 12)),
                    depth=int(args.get("brickwork_depth", 4)),
                    operator_w=args.get("operator_w"),
                    operator_v=args.get("operator_v"),
                    seed=int(args.get("seed", 42)),
                )
            return analyze_quantum_chaos_and_correlations(
                args["hamiltonian"],
                operator_w=args.get("operator_w"),
                operator_v=args.get("operator_v"),
                perturbation=args.get("perturbation"),
                perturbation_strength=float(args.get("perturbation_strength", 0.2)),
                times=args.get("times"),
                beta=float(args.get("beta", 1.0)),
            )

        if name == "compile_quantum_chaos_subroutine":
            sub = tqg.build_quantum_chaos_subroutine(
                args.get("hamiltonian"),
                time=args.get("evolution_time", 1.0),
                correlation_type=str(args.get("correlation_type", "otoc")),
                ensemble=str(args.get("ensemble", "infinite_temperature")),
                operator_w=args.get("operator_w"),
                operator_v=args.get("operator_v"),
                otoc_order=int(args.get("otoc_order", 1)),
                perturbation=args.get("perturbation"),
                perturbation_strength=float(args.get("perturbation_strength", 0.2)),
                correlator_operators=args.get("correlator_operators"),
                correlator_times=args.get("correlator_times"),
                beta=float(args.get("beta", 1.0)),
                quadrature=str(args.get("quadrature", "real")),
                num_qubits=args.get("num_qubits"),
                brickwork_depth=int(args.get("brickwork_depth", 4)),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_quantum_chaos_or_correlator":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_dynamical_correlator(
                args.get("hamiltonian"),
                time=float(args.get("evolution_time", 1.0)),
                correlation_type=str(args.get("correlation_type", "otoc")),
                ensemble=str(args.get("ensemble", "infinite_temperature")),
                operator_w=args.get("operator_w"),
                operator_v=args.get("operator_v"),
                otoc_order=int(args.get("otoc_order", 1)),
                perturbation=args.get("perturbation"),
                perturbation_strength=float(args.get("perturbation_strength", 0.2)),
                correlator_operators=args.get("correlator_operators"),
                correlator_times=args.get("correlator_times"),
                beta=float(args.get("beta", 1.0)),
                quadrature=str(args.get("quadrature", "real")),
                num_qubits=args.get("num_qubits"),
                brickwork_depth=int(args.get("brickwork_depth", 4)),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_knot_invariants":
            target_kb = args.get("braid_word") if args.get("braid_word") is not None else args.get("knot", "trefoil")
            return analyze_knot_invariants(
                target_kb,
                num_strands=args.get("num_strands"),
                closure=str(args.get("closure", "trace")),
                roots_of_unity_k=args.get("roots_of_unity_k"),
                homfly_rank_n=int(args.get("homfly_rank_n", 3)),
                compute_khovanov=bool(args.get("compute_khovanov", True)),
            )

        if name == "compile_knot_invariant_subroutine":
            sub = tqg.build_knot_invariant_subroutine(
                args.get("knot", "trefoil"),
                braid_word=args.get("braid_word"),
                num_strands=args.get("num_strands"),
                closure=str(args.get("closure", "trace")),
                invariant_type=str(args.get("invariant_type", "jones")),
                root_of_unity_k=int(args.get("root_of_unity_k", 5)),
                evaluation_angle=args.get("evaluation_angle"),
                homfly_rank_n=int(args.get("homfly_rank_n", 2)),
                planar_graph=args.get("planar_graph"),
                potts_states_q=int(args.get("potts_states_q", 2)),
                potts_angle=float(args.get("potts_angle", 0.7)),
                quantum_double_group=str(args.get("quantum_double_group", "s3")),
                homological_degree=int(args.get("homological_degree", 0)),
                quantum_grading=int(args.get("quantum_grading", 1)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_knot_invariant":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_knot_invariant(
                args.get("knot", "trefoil"),
                braid_word=args.get("braid_word"),
                num_strands=args.get("num_strands"),
                closure=str(args.get("closure", "trace")),
                invariant_type=str(args.get("invariant_type", "jones")),
                root_of_unity_k=int(args.get("root_of_unity_k", 5)),
                homfly_rank_n=int(args.get("homfly_rank_n", 2)),
                planar_graph=args.get("planar_graph"),
                potts_states_q=int(args.get("potts_states_q", 2)),
                potts_angle=float(args.get("potts_angle", 0.7)),
                quantum_double_group=str(args.get("quantum_double_group", "s3")),
                homological_degree=int(args.get("homological_degree", 0)),
                quantum_grading=int(args.get("quantum_grading", 1)),
                prethermalize_beta=float(args.get("prethermalize_beta", 0.0)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_three_manifold":
            return analyze_three_manifold(
                args.get("manifold", "poincare_sphere"),
                presentation=args.get("presentation"),
                genus=args.get("genus"),
                heegaard_word=args.get("heegaard_word"),
                monodromy_word=args.get("monodromy_word"),
                surgery_braid=args.get("surgery_braid"),
                num_strands=args.get("num_strands"),
                surgery_framings=args.get("surgery_framings"),
                roots_of_unity_r=args.get("roots_of_unity_r"),
                gauge_group=str(args.get("gauge_group", "z3")),
                compute_cohomology=bool(args.get("compute_cohomology", True)),
            )

        if name == "compile_three_manifold_subroutine":
            sub = tqg.build_three_manifold_subroutine(
                args.get("manifold", "poincare_sphere"),
                presentation=args.get("presentation"),
                invariant_type=str(args.get("invariant_type", "turaev_viro")),
                modular_category=str(args.get("modular_category", "su2_k")),
                root_of_unity_r=int(args.get("root_of_unity_r", 5)),
                normalization=str(args.get("normalization", "tqft")),
                genus=args.get("genus"),
                heegaard_word=args.get("heegaard_word"),
                monodromy_word=args.get("monodromy_word"),
                surgery_braid=args.get("surgery_braid"),
                num_strands=args.get("num_strands"),
                surgery_framings=args.get("surgery_framings"),
                gauge_group=str(args.get("gauge_group", "z3")),
                cocycle_twist=int(args.get("cocycle_twist", 0)),
                cohomology_degree=int(args.get("cohomology_degree", 1)),
                twist_angle=args.get("twist_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_three_manifold_invariant":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_three_manifold_invariant(
                args.get("manifold", "poincare_sphere"),
                presentation=args.get("presentation"),
                invariant_type=str(args.get("invariant_type", "turaev_viro")),
                modular_category=str(args.get("modular_category", "su2_k")),
                root_of_unity_r=int(args.get("root_of_unity_r", 5)),
                normalization=str(args.get("normalization", "tqft")),
                genus=args.get("genus"),
                heegaard_word=args.get("heegaard_word"),
                monodromy_word=args.get("monodromy_word"),
                surgery_braid=args.get("surgery_braid"),
                num_strands=args.get("num_strands"),
                surgery_framings=args.get("surgery_framings"),
                gauge_group=str(args.get("gauge_group", "z3")),
                cocycle_twist=int(args.get("cocycle_twist", 0)),
                cohomology_degree=int(args.get("cohomology_degree", 1)),
                prethermalize_beta=float(args.get("prethermalize_beta", 0.0)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_partition_function":
            has_custom = any(
                args.get(k) is not None
                for k in ("hamiltonian", "graph", "ising_couplings", "parity_matrix_a")
            )
            eff_model = args.get("model", None if has_custom else "square_2x2")
            eff_beta = args["beta"] if "beta" in args and args["beta"] is not None else (
                0.0 if args.get("imaginary_beta") is not None else 1.0
            )
            return analyze_partition_function(
                eff_model,
                model_type=args.get("model_type"),
                hamiltonian=args.get("hamiltonian"),
                graph=args.get("graph"),
                ising_couplings=args.get("ising_couplings"),
                local_fields=args.get("local_fields"),
                num_spins=args.get("num_spins"),
                beta=eff_beta,
                imaginary_beta=args.get("imaginary_beta"),
                potts_q=float(args.get("potts_q", 3.0)),
                potts_coupling=args.get("potts_coupling"),
                prime_q=int(args.get("prime_q", 5)),
                gauss_multiplier_a=int(args.get("gauss_multiplier_a", 1)),
                gauss_shift_b=int(args.get("gauss_shift_b", 1)),
                parity_matrix_a=args.get("parity_matrix_a"),
                quadratic_matrix_b=args.get("quadratic_matrix_b"),
                qwgt_x=args.get("qwgt_x", 1.0),
                qwgt_y=args.get("qwgt_y", 2.0),
                error_budget=float(args.get("error_budget", 1e-2)),
            )

        if name == "compile_partition_function_subroutine":
            extra_hp: dict[str, Any] = {
                "symbolic_parameters": bool(args.get("symbolic_parameters", False)),
            }
            for opt_hp in ("polynomial_degree", "fourier_modes", "qae_precision_bits"):
                if args.get(opt_hp) is not None:
                    extra_hp[opt_hp] = int(args[opt_hp])
            sub = tqg.build_partition_function_subroutine(
                args.get("model", "square_2x2"),
                model_type=args.get("model_type"),
                hamiltonian=args.get("hamiltonian"),
                graph=args.get("graph"),
                ising_couplings=args.get("ising_couplings"),
                local_fields=args.get("local_fields"),
                num_spins=args.get("num_spins"),
                beta=args.get("beta"),
                imaginary_beta=args.get("imaginary_beta"),
                potts_q=float(args.get("potts_q", 3.0)),
                potts_coupling=args.get("potts_coupling"),
                tutte_x=args.get("tutte_x"),
                tutte_y=args.get("tutte_y"),
                prime_q=int(args.get("prime_q", 5)),
                gauss_multiplier_a=int(args.get("gauss_multiplier_a", 1)),
                gauss_shift_b=int(args.get("gauss_shift_b", 1)),
                parity_matrix_a=args.get("parity_matrix_a"),
                quadratic_matrix_b=args.get("quadratic_matrix_b"),
                qwgt_x=args.get("qwgt_x", 1.0),
                qwgt_y=args.get("qwgt_y", 2.0),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                **extra_hp,
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_partition_function":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            extra_hp_e: dict[str, Any] = {}
            for opt_hp in ("polynomial_degree", "fourier_modes", "qae_precision_bits"):
                if args.get(opt_hp) is not None:
                    extra_hp_e[opt_hp] = int(args[opt_hp])
            res = tqg.estimate_partition_function(
                args.get("model", "square_2x2"),
                model_type=args.get("model_type"),
                hamiltonian=args.get("hamiltonian"),
                graph=args.get("graph"),
                ising_couplings=args.get("ising_couplings"),
                local_fields=args.get("local_fields"),
                num_spins=args.get("num_spins"),
                beta=args.get("beta"),
                imaginary_beta=args.get("imaginary_beta"),
                potts_q=float(args.get("potts_q", 3.0)),
                potts_coupling=args.get("potts_coupling"),
                tutte_x=args.get("tutte_x"),
                tutte_y=args.get("tutte_y"),
                prime_q=int(args.get("prime_q", 5)),
                gauss_multiplier_a=int(args.get("gauss_multiplier_a", 1)),
                gauss_shift_b=int(args.get("gauss_shift_b", 1)),
                parity_matrix_a=args.get("parity_matrix_a"),
                quadratic_matrix_b=args.get("quadratic_matrix_b"),
                qwgt_x=args.get("qwgt_x", 1.0),
                qwgt_y=args.get("qwgt_y", 2.0),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **extra_hp_e,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_weight_enumerator":
            has_custom_we = any(
                args.get(k) is not None
                for k in ("parity_matrix_a", "generator_matrix_g", "graph", "stabilizers")
            )
            eff_code = args.get("code", None if has_custom_we else "hamming_7_4")
            return analyze_weight_enumerator(
                eff_code,
                enumerator_type=args.get("enumerator_type"),
                parity_matrix_a=args.get("parity_matrix_a"),
                generator_matrix_g=args.get("generator_matrix_g"),
                quadratic_matrix_b=args.get("quadratic_matrix_b"),
                graph=args.get("graph"),
                stabilizers=args.get("stabilizers"),
                x_var=args.get("x_var", 1.0),
                y_var=args.get("y_var", 2.0),
                field_q=int(args.get("field_q", 2)),
                extension_k=int(args.get("extension_k", 3)),
                index_n=int(args.get("index_n", 1)),
                error_budget=float(args.get("error_budget", 1e-2)),
            )

        if name == "compile_weight_enumerator_subroutine":
            extra_hp_we: dict[str, Any] = {
                "symbolic_parameters": bool(args.get("symbolic_parameters", False)),
            }
            if args.get("qae_ancillas") is not None:
                extra_hp_we["qae_ancillas"] = int(args["qae_ancillas"])
            sub = tqg.build_weight_enumerator_subroutine(
                args.get("code", "hamming_7_4"),
                enumerator_type=args.get("enumerator_type"),
                parity_matrix_a=args.get("parity_matrix_a"),
                generator_matrix_g=args.get("generator_matrix_g"),
                quadratic_matrix_b=args.get("quadratic_matrix_b"),
                graph=args.get("graph"),
                stabilizers=args.get("stabilizers"),
                x_var=args.get("x_var"),
                y_var=args.get("y_var"),
                evaluation_angle=args.get("evaluation_angle"),
                target_weight=args.get("target_weight"),
                field_q=int(args.get("field_q", 2)),
                extension_k=int(args.get("extension_k", 3)),
                index_n=int(args.get("index_n", 1)),
                gauss_character_power=int(args.get("gauss_character_power", 1)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                **extra_hp_we,
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_weight_enumerator":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            extra_hp_ewe: dict[str, Any] = {}
            if args.get("qae_ancillas") is not None:
                extra_hp_ewe["qae_ancillas"] = int(args["qae_ancillas"])
            res = tqg.estimate_weight_enumerator(
                args.get("code", "hamming_7_4"),
                enumerator_type=args.get("enumerator_type"),
                parity_matrix_a=args.get("parity_matrix_a"),
                generator_matrix_g=args.get("generator_matrix_g"),
                quadratic_matrix_b=args.get("quadratic_matrix_b"),
                graph=args.get("graph"),
                stabilizers=args.get("stabilizers"),
                x_var=args.get("x_var"),
                y_var=args.get("y_var"),
                evaluation_angle=args.get("evaluation_angle"),
                target_weight=args.get("target_weight"),
                field_q=int(args.get("field_q", 2)),
                extension_k=int(args.get("extension_k", 3)),
                index_n=int(args.get("index_n", 1)),
                gauss_character_power=int(args.get("gauss_character_power", 1)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **extra_hp_ewe,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_matrix_powers":
            return analyze_matrix_powers(
                args.get("matrix", "janzing_wocjan_ternary_4"),
                power=int(args.get("power", 3)),
                problem_type=args.get("problem_type"),
                row_index=args.get("row_index", 0),
                col_index=args.get("col_index"),
                compare_index=args.get("compare_index"),
                norm_bound=args.get("norm_bound"),
                error_budget=float(args.get("error_budget", 1e-4)),
            )

        if name == "compile_matrix_powers_subroutine":
            extra_hp_mp: dict[str, Any] = {
                "symbolic_parameters": bool(args.get("symbolic_parameters", False)),
            }
            for k_opt in ("chebyshev_degree", "qpe_ancillas", "qae_ancillas"):
                if args.get(k_opt) is not None:
                    extra_hp_mp[k_opt] = int(args[k_opt])
            sub = tqg.build_matrix_powers_subroutine(
                args.get("matrix", "janzing_wocjan_ternary_4"),
                power=int(args.get("power", 3)),
                problem_type=args.get("problem_type"),
                row_index=args.get("row_index", 0),
                col_index=args.get("col_index"),
                compare_index=args.get("compare_index"),
                norm_bound=args.get("norm_bound"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                **extra_hp_mp,
            )
            if args.get("amplify"):
                sub = sub.amplify()
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_matrix_power":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            extra_hp_emp: dict[str, Any] = {}
            for k_opt in ("chebyshev_degree", "qpe_ancillas", "qae_ancillas"):
                if args.get(k_opt) is not None:
                    extra_hp_emp[k_opt] = int(args[k_opt])
            res = tqg.estimate_matrix_power(
                args.get("matrix", "janzing_wocjan_ternary_4"),
                power=int(args.get("power", 3)),
                problem_type=args.get("problem_type"),
                row_index=args.get("row_index", 0),
                col_index=args.get("col_index"),
                compare_index=args.get("compare_index"),
                norm_bound=args.get("norm_bound"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                amplify=bool(args.get("amplify", False)),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **extra_hp_emp,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "post_selection_probability": res.post_selection_probability,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_probabilistic_sampling":
            has_custom_ps = any(
                args.get(k) is not None for k in ("x_program_matrix", "ising_edges", "num_modes")
            )
            eff_inst = args.get("instance", None if has_custom_ps else "shepherd_bremner_qr_5")
            return analyze_probabilistic_sampling(
                eff_inst,
                distribution_type=args.get("distribution_type"),
                num_qubits=args.get("num_qubits"),
                x_program_matrix=args.get("x_program_matrix"),
                theta=args.get("theta"),
                ising_edges=args.get("ising_edges"),
                secret_vector=args.get("secret_vector"),
                num_modes=args.get("num_modes"),
                num_bosons=args.get("num_bosons"),
                input_fock_state=args.get("input_fock_state"),
                target_fock_state=args.get("target_fock_state"),
                circuit_depth=args.get("circuit_depth"),
                seed=args.get("seed"),
                dimension_d=args.get("dimension_d"),
                bits_per_dim=args.get("bits_per_dim"),
                box_radius=args.get("box_radius"),
                strong_convexity_alpha=args.get("strong_convexity_alpha"),
                smoothness_l=args.get("smoothness_l"),
                error_budget=float(args.get("error_budget", 1e-2)),
            )

        if name == "compile_probabilistic_sampling_subroutine":
            extra_hp_ps: dict[str, Any] = {
                "symbolic_parameters": bool(args.get("symbolic_parameters", False)),
            }
            if args.get("annealing_stages") is not None:
                extra_hp_ps["annealing_stages"] = int(args["annealing_stages"])
            sub = tqg.build_probabilistic_sampling_subroutine(
                args.get("instance", "shepherd_bremner_qr_5"),
                distribution_type=args.get("distribution_type"),
                num_qubits=args.get("num_qubits"),
                x_program_matrix=args.get("x_program_matrix"),
                theta=args.get("theta"),
                ising_edges=args.get("ising_edges"),
                secret_vector=args.get("secret_vector"),
                num_modes=args.get("num_modes"),
                num_bosons=args.get("num_bosons"),
                input_fock_state=args.get("input_fock_state"),
                target_fock_state=args.get("target_fock_state"),
                circuit_depth=args.get("circuit_depth"),
                seed=args.get("seed"),
                dimension_d=args.get("dimension_d"),
                bits_per_dim=args.get("bits_per_dim"),
                box_radius=args.get("box_radius"),
                estimate_normalizing_constant=bool(args.get("estimate_normalizing_constant", False)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                **extra_hp_ps,
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_probabilistic_sampling":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            extra_hp_eps: dict[str, Any] = {}
            if args.get("annealing_stages") is not None:
                extra_hp_eps["annealing_stages"] = int(args["annealing_stages"])
            res = tqg.estimate_probabilistic_sampling(
                args.get("instance", "shepherd_bremner_qr_5"),
                distribution_type=args.get("distribution_type"),
                num_qubits=args.get("num_qubits"),
                x_program_matrix=args.get("x_program_matrix"),
                theta=args.get("theta"),
                ising_edges=args.get("ising_edges"),
                secret_vector=args.get("secret_vector"),
                num_modes=args.get("num_modes"),
                num_bosons=args.get("num_bosons"),
                input_fock_state=args.get("input_fock_state"),
                target_fock_state=args.get("target_fock_state"),
                circuit_depth=args.get("circuit_depth"),
                seed=args.get("seed"),
                dimension_d=args.get("dimension_d"),
                bits_per_dim=args.get("bits_per_dim"),
                box_radius=args.get("box_radius"),
                estimate_normalizing_constant=bool(args.get("estimate_normalizing_constant", False)),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **extra_hp_eps,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_zeta_function":
            has_custom_zf = any(
                args.get(k) is not None
                for k in ("weierstrass_coeffs", "fermat_coeffs", "plane_monomials", "weil_coefficients", "graph_edges")
            )
            eff_curve = args.get("curve", None if has_custom_zf else "elliptic_f5_weierstrass")
            return analyze_zeta_function(
                eff_curve,
                zeta_type=args.get("zeta_type"),
                field_p=args.get("field_p"),
                field_power_a=args.get("field_power_a"),
                extension_r=int(args.get("extension_r", 1)),
                genus=args.get("genus"),
                degree_d=args.get("degree_d"),
                weierstrass_coeffs=args.get("weierstrass_coeffs"),
                fermat_coeffs=args.get("fermat_coeffs"),
                plane_monomials=args.get("plane_monomials"),
                weil_coefficients=args.get("weil_coefficients"),
                graph_edges=args.get("graph_edges"),
                num_vertices=args.get("num_vertices"),
                zeta_variable_t=args.get("zeta_variable_t"),
                s_param=args.get("s_param"),
                truncation_qubits=args.get("truncation_qubits"),
                error_budget=float(args.get("error_budget", 1e-4)),
            )

        if name == "compile_zeta_function_subroutine":
            sub = tqg.build_zeta_function_subroutine(
                args.get("curve", "elliptic_f5_weierstrass"),
                zeta_type=args.get("zeta_type"),
                field_p=args.get("field_p"),
                field_power_a=args.get("field_power_a"),
                extension_r=int(args.get("extension_r", 1)),
                genus=args.get("genus"),
                degree_d=args.get("degree_d"),
                weierstrass_coeffs=args.get("weierstrass_coeffs"),
                fermat_coeffs=args.get("fermat_coeffs"),
                zeta_variable_t=args.get("zeta_variable_t"),
                s_param=args.get("s_param"),
                evaluation_angle=args.get("evaluation_angle"),
                truncation_qubits=args.get("truncation_qubits"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_zeta_function":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_zeta_function(
                args.get("curve", "elliptic_f5_weierstrass"),
                zeta_type=args.get("zeta_type"),
                field_p=args.get("field_p"),
                field_power_a=args.get("field_power_a"),
                extension_r=int(args.get("extension_r", 1)),
                genus=args.get("genus"),
                degree_d=args.get("degree_d"),
                weierstrass_coeffs=args.get("weierstrass_coeffs"),
                fermat_coeffs=args.get("fermat_coeffs"),
                zeta_variable_t=args.get("zeta_variable_t"),
                s_param=args.get("s_param"),
                truncation_qubits=args.get("truncation_qubits"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_lattice_filtering":
            has_custom_lf = any(
                args.get(k) is not None
                for k in ("matrix_a", "lattice_basis", "modulus_q", "dimension_n", "target_t")
            )
            eff_lf_inst = args.get("instance", None if has_custom_lf else "clz_slwe_uniform_q5_b1")
            return analyze_lattice_filtering(
                eff_lf_inst,
                problem_type=args.get("problem_type"),
                dimension_n=args.get("dimension_n"),
                num_samples_m=args.get("num_samples_m"),
                modulus_q=args.get("modulus_q"),
                bound_b=args.get("bound_b"),
                error_profile=args.get("error_profile"),
                matrix_a=args.get("matrix_a"),
                lattice_basis=args.get("lattice_basis"),
                secret_s=args.get("secret_s"),
                sample_vector_a=args.get("sample_vector_a"),
                target_t=args.get("target_t"),
                coset_offset_x=args.get("coset_offset_x"),
                filter_shift_y=args.get("filter_shift_y"),
                error_budget=float(args.get("error_budget", 1e-3)),
            )

        if name == "compile_lattice_filtering_subroutine":
            sub = tqg.build_lattice_filtering_subroutine(
                args.get("instance", "clz_slwe_uniform_q5_b1"),
                problem_type=args.get("problem_type"),
                dimension_n=args.get("dimension_n"),
                num_samples_m=args.get("num_samples_m"),
                modulus_q=args.get("modulus_q"),
                bound_b=args.get("bound_b"),
                error_profile=args.get("error_profile"),
                matrix_a=args.get("matrix_a"),
                lattice_basis=args.get("lattice_basis"),
                secret_s=args.get("secret_s"),
                sample_vector_a=args.get("sample_vector_a"),
                target_t=args.get("target_t"),
                coset_offset_x=args.get("coset_offset_x"),
                filter_shift_y=args.get("filter_shift_y"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_lattice_filtering":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_lattice_filtering(
                args.get("instance", "clz_slwe_uniform_q5_b1"),
                problem_type=args.get("problem_type"),
                dimension_n=args.get("dimension_n"),
                num_samples_m=args.get("num_samples_m"),
                modulus_q=args.get("modulus_q"),
                bound_b=args.get("bound_b"),
                error_profile=args.get("error_profile"),
                matrix_a=args.get("matrix_a"),
                lattice_basis=args.get("lattice_basis"),
                secret_s=args.get("secret_s"),
                sample_vector_a=args.get("sample_vector_a"),
                target_t=args.get("target_t"),
                coset_offset_x=args.get("coset_offset_x"),
                filter_shift_y=args.get("filter_shift_y"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_factoring":
            has_custom_fac = any(args.get(k) is not None for k in ("integer_n", "regev_roots"))
            eff_fac_inst = args.get("instance", None if has_custom_fac else "shor_15_canonical")
            return analyze_factoring(
                eff_fac_inst,
                problem_type=args.get("problem_type"),
                integer_n=args.get("integer_n"),
                base_a=args.get("base_a"),
                short_exponent_bits=args.get("short_exponent_bits"),
                regev_roots=args.get("regev_roots"),
                ecm_smooth_bound=args.get("ecm_smooth_bound"),
                trial_exponent=args.get("trial_exponent"),
                error_budget=float(args.get("error_budget", 1e-3)),
            )

        if name == "analyze_principal_ideal":
            has_custom_pip = any(
                args.get(k) is not None
                for k in (
                    "discriminant_d",
                    "bit_length_n",
                    "ideal_p",
                    "ideal_q",
                    "generator_u",
                    "generator_v",
                    "target_ideal_step",
                    "field_degree",
                    "cyclotomic_conductor_m",
                )
            )
            eff_pip_inst = args.get("instance", None if has_custom_pip else "pip_d13_principal_gen")
            return analyze_principal_ideal(
                eff_pip_inst,
                problem_type=args.get("problem_type"),
                discriminant_d=args.get("discriminant_d"),
                bit_length_n=args.get("bit_length_n"),
                ideal_p=args.get("ideal_p"),
                ideal_q=args.get("ideal_q"),
                generator_u=args.get("generator_u"),
                generator_v=args.get("generator_v"),
                target_ideal_step=args.get("target_ideal_step"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                solution_modulus=int(args.get("solution_modulus", 1_000_000_007)),
                error_budget=float(args.get("error_budget", 1e-4)),
            )

        if name == "compile_principal_ideal_subroutine":
            sub = tqg.build_principal_ideal_subroutine(
                args.get("instance", "pip_d13_principal_gen"),
                problem_type=args.get("problem_type"),
                discriminant_d=args.get("discriminant_d"),
                ideal_p=args.get("ideal_p"),
                ideal_q=args.get("ideal_q"),
                target_ideal_step=args.get("target_ideal_step"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                trial_wavevector=args.get("trial_wavevector"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_principal_ideal":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_principal_ideal(
                args.get("instance", "pip_d13_principal_gen"),
                problem_type=args.get("problem_type"),
                discriminant_d=args.get("discriminant_d"),
                ideal_p=args.get("ideal_p"),
                ideal_q=args.get("ideal_q"),
                target_ideal_step=args.get("target_ideal_step"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                trial_wavevector=args.get("trial_wavevector"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_unit_group":
            has_custom_ug = any(
                args.get(k) is not None
                for k in (
                    "defining_polynomial",
                    "quadratic_radicand_d",
                    "field_discriminant",
                    "bit_length_n",
                    "field_degree",
                    "cyclotomic_conductor_m",
                )
            )
            eff_ug_inst = args.get("instance", None if has_custom_ug else "unit_q_sqrt5_golden")
            return analyze_unit_group(
                eff_ug_inst,
                problem_type=args.get("problem_type"),
                defining_polynomial=args.get("defining_polynomial"),
                quadratic_radicand_d=args.get("quadratic_radicand_d"),
                field_discriminant=args.get("field_discriminant"),
                bit_length_n=args.get("bit_length_n"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                solution_modulus=int(args.get("solution_modulus", 1_000_000_007)),
                error_budget=float(args.get("error_budget", 1e-4)),
            )

        if name == "compile_unit_group_subroutine":
            sub = tqg.build_unit_group_subroutine(
                args.get("instance", "unit_q_sqrt5_golden"),
                problem_type=args.get("problem_type"),
                defining_polynomial=args.get("defining_polynomial"),
                quadratic_radicand_d=args.get("quadratic_radicand_d"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                trial_wavevector=args.get("trial_wavevector"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_unit_group":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_unit_group(
                args.get("instance", "unit_q_sqrt5_golden"),
                problem_type=args.get("problem_type"),
                defining_polynomial=args.get("defining_polynomial"),
                quadratic_radicand_d=args.get("quadratic_radicand_d"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                trial_wavevector=args.get("trial_wavevector"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_class_group":
            return analyze_class_group(
                args.get("instance", "iq_disc_neg23_h3"),
                problem_type=args.get("problem_type"),
                method=str(args.get("method", "auto")),
                defining_polynomial=args.get("defining_polynomial"),
                field_discriminant=args.get("field_discriminant"),
                bit_length_n=args.get("bit_length_n"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                target_error=float(args.get("target_error", 1e-3)),
            )

        if name == "compile_class_group_subroutine":
            sub = tqg.build_class_group_subroutine(
                args.get("instance", "iq_disc_neg23_h3"),
                problem_type=args.get("problem_type"),
                defining_polynomial=args.get("defining_polynomial"),
                field_discriminant=args.get("field_discriminant"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                evaluation_angle=args.get("evaluation_angle"),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-3)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_class_group":
            res = tqg.estimate_class_group(
                args.get("instance", "iq_disc_neg23_h3"),
                problem_type=args.get("problem_type"),
                defining_polynomial=args.get("defining_polynomial"),
                field_discriminant=args.get("field_discriminant"),
                field_degree=args.get("field_degree"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                evaluation_angle=args.get("evaluation_angle"),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-3)),
                mode=str(args.get("mode", "statevector")),
                shots=int(args.get("shots", 4096)),
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_gauss_sums":
            return analyze_gauss_sums(
                args.get("instance", "f5_quartic_primitive"),
                problem_type=args.get("problem_type"),
                method=str(args.get("method", "auto")),
                field_p=args.get("field_p"),
                extension_r=args.get("extension_r"),
                irreducible_poly=args.get("irreducible_poly"),
                ring_modulus_n=args.get("ring_modulus_n"),
                bit_length_n=args.get("bit_length_n"),
                multiplicative_index_k=args.get("multiplicative_index_k"),
                additive_shift_a=args.get("additive_shift_a"),
                dlp_target_b=args.get("dlp_target_b"),
                factorial_n=args.get("factorial_n"),
                factorial_divisor_d=args.get("factorial_divisor_d"),
                target_error=float(args.get("target_error", 1e-3)),
            )

        if name == "compile_gauss_sums_subroutine":
            sub = tqg.build_gauss_sums_subroutine(
                args.get("instance", "f5_quartic_primitive"),
                problem_type=args.get("problem_type"),
                field_p=args.get("field_p"),
                extension_r=args.get("extension_r"),
                ring_modulus_n=args.get("ring_modulus_n"),
                multiplicative_index_k=args.get("multiplicative_index_k"),
                additive_shift_a=args.get("additive_shift_a"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-3)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_gauss_sums":
            res = tqg.estimate_gauss_sums(
                args.get("instance", "f5_quartic_primitive"),
                problem_type=args.get("problem_type"),
                field_p=args.get("field_p"),
                extension_r=args.get("extension_r"),
                ring_modulus_n=args.get("ring_modulus_n"),
                multiplicative_index_k=args.get("multiplicative_index_k"),
                additive_shift_a=args.get("additive_shift_a"),
                dlp_target_b=args.get("dlp_target_b"),
                factorial_n=args.get("factorial_n"),
                factorial_divisor_d=args.get("factorial_divisor_d"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-3)),
                mode=str(args.get("mode", "statevector")),
                shots=int(args.get("shots", 4096)),
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_structured_lattices":
            return analyze_structured_lattices(
                args.get("instance", "cyc_m8_short_generator"),
                problem_type=args.get("problem_type"),
                method=str(args.get("method", "auto")),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                defining_polynomial=args.get("defining_polynomial"),
                degree_n=args.get("degree_n"),
                module_rank_k=args.get("module_rank_k"),
                field_discriminant=args.get("field_discriminant"),
                ideal_norm=args.get("ideal_norm"),
                twist_parameter=float(args.get("twist_parameter", 1.0)),
                preprocessing_tradeoff=float(args.get("preprocessing_tradeoff", 0.5)),
                target_error=float(args.get("target_error", 1e-3)),
            )

        if name == "compile_structured_lattices_subroutine":
            sub = tqg.build_structured_lattices_subroutine(
                args.get("instance", "cyc_m8_short_generator"),
                problem_type=args.get("problem_type"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                defining_polynomial=args.get("defining_polynomial"),
                module_rank_k=args.get("module_rank_k"),
                twist_parameter=float(args.get("twist_parameter", 1.0)),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-3)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_structured_lattices":
            res = tqg.estimate_structured_lattices(
                args.get("instance", "cyc_m8_short_generator"),
                problem_type=args.get("problem_type"),
                cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                defining_polynomial=args.get("defining_polynomial"),
                module_rank_k=args.get("module_rank_k"),
                twist_parameter=float(args.get("twist_parameter", 1.0)),
                preprocessing_tradeoff=float(args.get("preprocessing_tradeoff", 0.5)),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-3)),
                mode=str(args.get("mode", "statevector")),
                shots=int(args.get("shots", 4096)),
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_linear_systems":
            has_custom_ls = any(
                args.get(k) is not None
                for k in ("matrix_a", "walsh_c0", "walsh_x_weights", "circulant_first_row")
            )
            eff_ls_inst = args.get("instance", None if has_custom_ls else "hhl_dyadic_spd_4")
            return analyze_linear_systems(
                eff_ls_inst,
                problem_type=args.get("problem_type"),
                matrix_function=args.get("matrix_function"),
                matrix_a=args.get("matrix_a"),
                rhs_b=args.get("rhs_b"),
                probe_c=args.get("probe_c"),
                walsh_c0=args.get("walsh_c0"),
                walsh_x_weights=args.get("walsh_x_weights"),
                circulant_first_row=args.get("circulant_first_row"),
                tikhonov_mu=args.get("tikhonov_mu"),
                resolvent_shift_z=args.get("resolvent_shift_z"),
                spai_max_nnz_per_row=int(args.get("spai_max_nnz_per_row", 2)),
                error_budget=float(args.get("error_budget", 1e-4)),
            )

        if name == "compile_linear_systems_subroutine":
            sub = tqg.build_linear_systems_subroutine(
                args.get("instance", "hhl_dyadic_spd_4"),
                problem_type=args.get("problem_type"),
                matrix_function=args.get("matrix_function"),
                matrix_a=args.get("matrix_a"),
                rhs_b=args.get("rhs_b"),
                probe_c=args.get("probe_c"),
                walsh_c0=args.get("walsh_c0"),
                walsh_x_weights=args.get("walsh_x_weights"),
                circulant_first_row=args.get("circulant_first_row"),
                tikhonov_mu=args.get("tikhonov_mu"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-5)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_linear_systems":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_linear_systems(
                args.get("instance", "hhl_dyadic_spd_4"),
                problem_type=args.get("problem_type"),
                matrix_function=args.get("matrix_function"),
                matrix_a=args.get("matrix_a"),
                rhs_b=args.get("rhs_b"),
                probe_c=args.get("probe_c"),
                walsh_c0=args.get("walsh_c0"),
                walsh_x_weights=args.get("walsh_x_weights"),
                circulant_first_row=args.get("circulant_first_row"),
                tikhonov_mu=args.get("tikhonov_mu"),
                spai_max_nnz_per_row=int(args.get("spai_max_nnz_per_row", 2)),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-5)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_linear_differential_equations":
            has_custom_ode = any(
                args.get(k) is not None
                for k in (
                    "generator_a",
                    "oscillator_masses",
                    "walsh_diffusion_weights",
                    "circulant_first_row",
                )
            )
            eff_ode_inst = args.get("instance", None if has_custom_ode else "inhomogeneous_damped_spiral_4")
            raw_ana = analyze_linear_differential_equations(
                eff_ode_inst,
                problem_type=args.get("problem_type"),
                generator_a=args.get("generator_a"),
                initial_x0=args.get("initial_x0"),
                forcing_b=args.get("forcing_b"),
                probe_c=args.get("probe_c"),
                evolution_time=args.get("evolution_time"),
                oscillator_masses=args.get("oscillator_masses"),
                oscillator_wall_springs=args.get("oscillator_wall_springs"),
                walsh_gamma_decay=args.get("walsh_gamma_decay"),
                walsh_diffusion_weights=args.get("walsh_diffusion_weights"),
                circulant_first_row=args.get("circulant_first_row"),
                wave_speed=args.get("wave_speed"),
                error_budget=float(args.get("error_budget", 1e-5)),
            )
            return {
                k: v
                for k, v in raw_ana.items()
                if isinstance(v, (str, int, float, bool, dict))
                or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))
            }

        if name == "compile_linear_differential_equations_subroutine":
            sub = tqg.build_linear_differential_equations_subroutine(
                args.get("instance", "inhomogeneous_damped_spiral_4"),
                problem_type=args.get("problem_type"),
                generator_a=args.get("generator_a"),
                initial_x0=args.get("initial_x0"),
                forcing_b=args.get("forcing_b"),
                probe_c=args.get("probe_c"),
                evolution_time=args.get("evolution_time"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-5)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_linear_differential_equations":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_linear_differential_equations(
                args.get("instance", "inhomogeneous_damped_spiral_4"),
                problem_type=args.get("problem_type"),
                generator_a=args.get("generator_a"),
                initial_x0=args.get("initial_x0"),
                forcing_b=args.get("forcing_b"),
                probe_c=args.get("probe_c"),
                evolution_time=args.get("evolution_time"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-5)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_nonlinear_differential_equations":
            has_custom_nl = any(
                args.get(k) is not None
                for k in (
                    "linear_f1",
                    "quadratic_f2",
                    "nlse_coupling_g",
                    "vlasov_wavevector_k",
                    "vlasov_plasma_freq_wp",
                    "bs_volatility_sigma",
                )
            )
            eff_nl_inst = args.get("instance", None if has_custom_nl else "carleman_dissipative_quadratic_2")
            raw_ana_nl = analyze_nonlinear_differential_equations(
                eff_nl_inst,
                problem_type=args.get("problem_type"),
                linear_f1=args.get("linear_f1"),
                quadratic_f2=args.get("quadratic_f2"),
                driving_f0=args.get("driving_f0"),
                initial_u0=args.get("initial_u0"),
                probe_c=args.get("probe_c"),
                evolution_time=args.get("evolution_time"),
                nlse_coupling_g=args.get("nlse_coupling_g"),
                vlasov_wavevector_k=args.get("vlasov_wavevector_k"),
                vlasov_plasma_freq_wp=args.get("vlasov_plasma_freq_wp"),
                bs_volatility_sigma=args.get("bs_volatility_sigma"),
                bs_risk_free_rate_r=args.get("bs_risk_free_rate_r"),
                error_budget=float(args.get("error_budget", 1e-5)),
            )
            return {
                k: v
                for k, v in raw_ana_nl.items()
                if isinstance(v, (str, int, float, bool, dict))
                or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))
            }

        if name == "compile_nonlinear_differential_equations_subroutine":
            sub = tqg.build_nonlinear_differential_equations_subroutine(
                args.get("instance", "carleman_dissipative_quadratic_2"),
                problem_type=args.get("problem_type"),
                linear_f1=args.get("linear_f1"),
                quadratic_f2=args.get("quadratic_f2"),
                driving_f0=args.get("driving_f0"),
                initial_u0=args.get("initial_u0"),
                probe_c=args.get("probe_c"),
                evolution_time=args.get("evolution_time"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                carleman_order=int(args.get("carleman_order", 3)),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-5)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_nonlinear_differential_equations":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_nonlinear_differential_equations(
                args.get("instance", "carleman_dissipative_quadratic_2"),
                problem_type=args.get("problem_type"),
                linear_f1=args.get("linear_f1"),
                quadratic_f2=args.get("quadratic_f2"),
                driving_f0=args.get("driving_f0"),
                initial_u0=args.get("initial_u0"),
                probe_c=args.get("probe_c"),
                evolution_time=args.get("evolution_time"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                carleman_order=int(args.get("carleman_order", 3)),
                mean_field_copies=int(args.get("mean_field_copies", 3)),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-5)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_decoded_quantum_interferometry":
            has_custom_dqi = any(
                args.get(k) is not None
                for k in ("constraint_matrix", "evaluation_points", "graph_edges", "pauli_terms", "num_constraints_m")
            )
            eff_dqi_inst = args.get("instance", None if has_custom_dqi else "max_xorsat_parity_4x3")
            raw_ana_dqi = analyze_decoded_quantum_interferometry(
                eff_dqi_inst,
                problem_type=args.get("problem_type"),
                constraint_matrix=args.get("constraint_matrix"),
                target_vector=args.get("target_vector"),
                acceptance_sets=args.get("acceptance_sets"),
                evaluation_points=args.get("evaluation_points"),
                graph_edges=args.get("graph_edges"),
                pauli_terms=args.get("pauli_terms"),
                field_p=args.get("field_p"),
                subset_size_r=args.get("subset_size_r"),
                num_constraints_m=args.get("num_constraints_m"),
                num_variables_n=args.get("num_variables_n"),
                decoding_radius_ell=args.get("decoding_radius_ell"),
                inverse_temperature_beta=args.get("inverse_temperature_beta"),
                error_budget=float(args.get("error_budget", 1e-4)),
            )
            return {
                k: v
                for k, v in raw_ana_dqi.items()
                if isinstance(v, (str, int, float, bool, dict))
                or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))
            }

        if name == "analyze_quantum_approximate_optimization":
            has_custom_qaoa = any(
                args.get(k) is not None
                for k in ("graph_edges", "lin2_clauses", "ksat_clauses", "sk_couplings")
            )
            eff_qaoa_inst = args.get("instance", None if has_custom_qaoa else "ring_of_disagreements_c4")
            raw_ana_qaoa = analyze_quantum_approximate_optimization(
                eff_qaoa_inst,
                problem_type=args.get("problem_type"),
                num_variables_n=args.get("num_variables_n"),
                graph_edges=args.get("graph_edges"),
                lin2_clauses=args.get("lin2_clauses"),
                ksat_clauses=args.get("ksat_clauses"),
                sk_couplings=args.get("sk_couplings"),
                hamming_weight_k=args.get("hamming_weight_k"),
                depth_p=args.get("depth_p"),
                gammas=args.get("gammas"),
                betas=args.get("betas"),
                error_budget=float(args.get("error_budget", 1e-4)),
            )
            return {
                k: v
                for k, v in raw_ana_qaoa.items()
                if isinstance(v, (str, int, float, bool, dict))
                or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))
            }

        if name == "compile_quantum_approximate_optimization_subroutine":
            sub = tqg.build_quantum_approximate_optimization_subroutine(
                args.get("instance", "ring_of_disagreements_c4"),
                problem_type=args.get("problem_type"),
                num_variables_n=args.get("num_variables_n"),
                graph_edges=args.get("graph_edges"),
                lin2_clauses=args.get("lin2_clauses"),
                ksat_clauses=args.get("ksat_clauses"),
                sk_couplings=args.get("sk_couplings"),
                hamming_weight_k=args.get("hamming_weight_k"),
                depth_p=args.get("depth_p"),
                gammas=args.get("gammas"),
                betas=args.get("betas"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_quantum_approximate_optimization":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_quantum_approximate_optimization(
                args.get("instance", "ring_of_disagreements_c4"),
                problem_type=args.get("problem_type"),
                num_variables_n=args.get("num_variables_n"),
                graph_edges=args.get("graph_edges"),
                lin2_clauses=args.get("lin2_clauses"),
                ksat_clauses=args.get("ksat_clauses"),
                sk_couplings=args.get("sk_couplings"),
                hamming_weight_k=args.get("hamming_weight_k"),
                depth_p=args.get("depth_p"),
                gammas=args.get("gammas"),
                betas=args.get("betas"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "l2_error_vs_exact": res.l2_error_vs_exact,
                "post_selection_probability": res.post_selection_probability,
                "expectation_values": res.expectation_values,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "compile_decoded_quantum_interferometry_subroutine":
            sub = tqg.build_decoded_quantum_interferometry_subroutine(
                args.get("instance", "max_xorsat_parity_4x3"),
                problem_type=args.get("problem_type"),
                constraint_matrix=args.get("constraint_matrix"),
                target_vector=args.get("target_vector"),
                acceptance_sets=args.get("acceptance_sets"),
                evaluation_points=args.get("evaluation_points"),
                graph_edges=args.get("graph_edges"),
                pauli_terms=args.get("pauli_terms"),
                field_p=args.get("field_p"),
                subset_size_r=args.get("subset_size_r"),
                decoding_radius_ell=args.get("decoding_radius_ell"),
                inverse_temperature_beta=args.get("inverse_temperature_beta"),
                weight_angle=args.get("weight_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_decoded_quantum_interferometry":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_decoded_quantum_interferometry(
                args.get("instance", "max_xorsat_parity_4x3"),
                problem_type=args.get("problem_type"),
                constraint_matrix=args.get("constraint_matrix"),
                target_vector=args.get("target_vector"),
                acceptance_sets=args.get("acceptance_sets"),
                evaluation_points=args.get("evaluation_points"),
                graph_edges=args.get("graph_edges"),
                pauli_terms=args.get("pauli_terms"),
                field_p=args.get("field_p"),
                subset_size_r=args.get("subset_size_r"),
                decoding_radius_ell=args.get("decoding_radius_ell"),
                inverse_temperature_beta=args.get("inverse_temperature_beta"),
                weight_angle=args.get("weight_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_spectral_sums":
            has_custom_ss = any(args.get(k) is not None for k in ("matrix", "adjacency_matrix", "dimension_n"))
            eff_ss_inst = args.get("instance", None if has_custom_ss else "glm_dyadic_spd_4")
            raw_ana_ss = analyze_spectral_sums(
                eff_ss_inst,
                problem_type=args.get("problem_type"),
                matrix=args.get("matrix"),
                adjacency_matrix=args.get("adjacency_matrix"),
                dimension_n=args.get("dimension_n"),
                row_sparsity=args.get("row_sparsity"),
                schatten_p=args.get("schatten_p"),
                inverse_temperature_beta=args.get("inverse_temperature_beta"),
                mass_shift_mu=args.get("mass_shift_mu"),
                error_budget=float(args.get("error_budget", 1e-4)),
            )
            return {
                k: v
                for k, v in raw_ana_ss.items()
                if isinstance(v, (str, int, float, bool, dict))
                or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))
            }

        if name == "compile_spectral_sums_subroutine":
            extra_ss_hp: dict[str, Any] = {}
            if args.get("qpe_precision_bits") is not None:
                extra_ss_hp["qpe_precision_bits"] = int(args["qpe_precision_bits"])
            if args.get("chebyshev_degree") is not None:
                extra_ss_hp["chebyshev_degree"] = int(args["chebyshev_degree"])
            sub = tqg.build_spectral_sums_subroutine(
                args.get("instance", "glm_dyadic_spd_4"),
                problem_type=args.get("problem_type"),
                matrix=args.get("matrix"),
                adjacency_matrix=args.get("adjacency_matrix"),
                schatten_p=args.get("schatten_p"),
                inverse_temperature_beta=args.get("inverse_temperature_beta"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
                **extra_ss_hp,
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_spectral_sums":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            extra_ss_est: dict[str, Any] = {}
            if args.get("qpe_precision_bits") is not None:
                extra_ss_est["qpe_precision_bits"] = int(args["qpe_precision_bits"])
            if args.get("chebyshev_degree") is not None:
                extra_ss_est["chebyshev_degree"] = int(args["chebyshev_degree"])
            res = tqg.estimate_spectral_sums(
                args.get("instance", "glm_dyadic_spd_4"),
                problem_type=args.get("problem_type"),
                matrix=args.get("matrix"),
                adjacency_matrix=args.get("adjacency_matrix"),
                schatten_p=args.get("schatten_p"),
                inverse_temperature_beta=args.get("inverse_temperature_beta"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **extra_ss_est,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_pells_equation":
            has_custom_pell = any(
                args.get(k) is not None
                for k in ("discriminant_d", "bit_length_n", "target_ideal_p", "target_ideal_q", "target_ideal_step")
            )
            eff_pell_inst = args.get("instance", None if has_custom_pell else "pell_d2_silver_ratio")
            return analyze_pells_equation(
                eff_pell_inst,
                problem_type=args.get("problem_type"),
                discriminant_d=args.get("discriminant_d"),
                bit_length_n=args.get("bit_length_n"),
                target_ideal_p=args.get("target_ideal_p"),
                target_ideal_q=args.get("target_ideal_q"),
                target_ideal_step=args.get("target_ideal_step"),
                solution_modulus=int(args.get("solution_modulus", 1_000_000_007)),
                error_budget=float(args.get("error_budget", 1e-3)),
            )

        if name == "compile_pells_equation_subroutine":
            sub = tqg.build_pells_equation_subroutine(
                args.get("instance", "pell_d2_silver_ratio"),
                problem_type=args.get("problem_type"),
                discriminant_d=args.get("discriminant_d"),
                target_ideal_p=args.get("target_ideal_p"),
                target_ideal_q=args.get("target_ideal_q"),
                target_ideal_step=args.get("target_ideal_step"),
                trial_wavevector=args.get("trial_wavevector"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_pells_equation":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_pells_equation(
                args.get("instance", "pell_d2_silver_ratio"),
                problem_type=args.get("problem_type"),
                discriminant_d=args.get("discriminant_d"),
                target_ideal_p=args.get("target_ideal_p"),
                target_ideal_q=args.get("target_ideal_q"),
                target_ideal_step=args.get("target_ideal_step"),
                trial_wavevector=args.get("trial_wavevector"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "compile_factoring_subroutine":
            sub = tqg.build_factoring_subroutine(
                args.get("instance", "shor_15_canonical"),
                problem_type=args.get("problem_type"),
                integer_n=args.get("integer_n"),
                base_a=args.get("base_a"),
                short_exponent_bits=args.get("short_exponent_bits"),
                regev_roots=args.get("regev_roots"),
                ecm_smooth_bound=args.get("ecm_smooth_bound"),
                trial_exponent=args.get("trial_exponent"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_factoring":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_factoring(
                args.get("instance", "shor_15_canonical"),
                problem_type=args.get("problem_type"),
                integer_n=args.get("integer_n"),
                base_a=args.get("base_a"),
                short_exponent_bits=args.get("short_exponent_bits"),
                regev_roots=args.get("regev_roots"),
                ecm_smooth_bound=args.get("ecm_smooth_bound"),
                trial_exponent=args.get("trial_exponent"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_discrete_log":
            has_custom_dl = any(args.get(k) is not None for k in ("modulus_n", "curve_p", "semigroup_map", "hidden_slope_s"))
            eff_dl_inst = args.get("instance", None if has_custom_dl else "shor_mod7_primitive")
            bp_dl = tuple(args["base_point"]) if args.get("base_point") is not None else None
            tp_dl = tuple(args["target_point"]) if args.get("target_point") is not None else None
            return analyze_discrete_log(
                eff_dl_inst,
                problem_type=args.get("problem_type"),
                modulus_n=args.get("modulus_n"),
                base_a=args.get("base_a"),
                target_b=args.get("target_b"),
                short_exponent_bits=args.get("short_exponent_bits"),
                curve_p=args.get("curve_p"),
                curve_a=args.get("curve_a"),
                curve_b=args.get("curve_b"),
                base_point=bp_dl,  # type: ignore[arg-type]
                target_point=tp_dl,  # type: ignore[arg-type]
                semigroup_map=args.get("semigroup_map"),
                semigroup_start=args.get("semigroup_start"),
                semigroup_target=args.get("semigroup_target"),
                trial_exponent=args.get("trial_exponent"),
                error_budget=float(args.get("error_budget", 1e-3)),
            )

        if name == "compile_discrete_log_subroutine":
            bp_dl = tuple(args["base_point"]) if args.get("base_point") is not None else None
            tp_dl = tuple(args["target_point"]) if args.get("target_point") is not None else None
            sub = tqg.build_discrete_log_subroutine(
                args.get("instance", "shor_mod7_primitive"),
                problem_type=args.get("problem_type"),
                modulus_n=args.get("modulus_n"),
                base_a=args.get("base_a"),
                target_b=args.get("target_b"),
                short_exponent_bits=args.get("short_exponent_bits"),
                curve_p=args.get("curve_p"),
                curve_a=args.get("curve_a"),
                curve_b=args.get("curve_b"),
                base_point=bp_dl,  # type: ignore[arg-type]
                target_point=tp_dl,  # type: ignore[arg-type]
                semigroup_map=args.get("semigroup_map"),
                semigroup_start=args.get("semigroup_start"),
                semigroup_target=args.get("semigroup_target"),
                trial_exponent=args.get("trial_exponent"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_discrete_log":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            bp_dl = tuple(args["base_point"]) if args.get("base_point") is not None else None
            tp_dl = tuple(args["target_point"]) if args.get("target_point") is not None else None
            res = tqg.estimate_discrete_log(
                args.get("instance", "shor_mod7_primitive"),
                problem_type=args.get("problem_type"),
                modulus_n=args.get("modulus_n"),
                base_a=args.get("base_a"),
                target_b=args.get("target_b"),
                short_exponent_bits=args.get("short_exponent_bits"),
                curve_p=args.get("curve_p"),
                curve_a=args.get("curve_a"),
                curve_b=args.get("curve_b"),
                base_point=bp_dl,  # type: ignore[arg-type]
                target_point=tp_dl,  # type: ignore[arg-type]
                semigroup_map=args.get("semigroup_map"),
                semigroup_start=args.get("semigroup_start"),
                semigroup_target=args.get("semigroup_target"),
                trial_exponent=args.get("trial_exponent"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_electrical_resistance":
            has_custom_er = any(args.get(k) is not None for k in ("edges", "cayley_dimension_q", "generator_resistances"))
            eff_er_net = args.get("network", None if has_custom_er else "wheatstone_bridge_unbalanced")
            pv_er = tuple(args["probe_vertices"]) if args.get("probe_vertices") is not None else None
            pe_er = tuple(args["probe_edge"]) if args.get("probe_edge") is not None else None
            return analyze_electrical_resistance(
                eff_er_net,
                problem_type=args.get("problem_type"),
                num_vertices=args.get("num_vertices"),
                edges=args.get("edges"),
                source_vertex=args.get("source_vertex"),
                target_vertex=args.get("target_vertex"),
                probe_vertices=pv_er,  # type: ignore[arg-type]
                probe_edge=pe_er,  # type: ignore[arg-type]
                external_current=args.get("external_current"),
                cayley_dimension_q=args.get("cayley_dimension_q"),
                generator_resistances=args.get("generator_resistances"),
                error_budget=float(args.get("error_budget", 1e-3)),
            )

        if name == "compile_electrical_resistance_subroutine":
            pv_er = tuple(args["probe_vertices"]) if args.get("probe_vertices") is not None else None
            pe_er = tuple(args["probe_edge"]) if args.get("probe_edge") is not None else None
            sub = tqg.build_electrical_resistance_subroutine(
                args.get("network", "wheatstone_bridge_unbalanced"),
                problem_type=args.get("problem_type"),
                num_vertices=args.get("num_vertices"),
                edges=args.get("edges"),
                source_vertex=args.get("source_vertex"),
                target_vertex=args.get("target_vertex"),
                probe_vertices=pv_er,  # type: ignore[arg-type]
                probe_edge=pe_er,  # type: ignore[arg-type]
                external_current=args.get("external_current"),
                cayley_dimension_q=args.get("cayley_dimension_q"),
                generator_resistances=args.get("generator_resistances"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_electrical_resistance":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            pv_er = tuple(args["probe_vertices"]) if args.get("probe_vertices") is not None else None
            pe_er = tuple(args["probe_edge"]) if args.get("probe_edge") is not None else None
            res = tqg.estimate_electrical_resistance(
                args.get("network", "wheatstone_bridge_unbalanced"),
                problem_type=args.get("problem_type"),
                num_vertices=args.get("num_vertices"),
                edges=args.get("edges"),
                source_vertex=args.get("source_vertex"),
                target_vertex=args.get("target_vertex"),
                probe_vertices=pv_er,  # type: ignore[arg-type]
                probe_edge=pe_er,  # type: ignore[arg-type]
                external_current=args.get("external_current"),
                cayley_dimension_q=args.get("cayley_dimension_q"),
                generator_resistances=args.get("generator_resistances"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_group_representation":
            has_custom_gr = any(
                args.get(k) is not None
                for k in (
                    "partition",
                    "second_partition",
                    "third_partition",
                    "permutation",
                    "orthogonal_dim",
                )
            )
            eff_gr_inst = args.get("instance", None if has_custom_gr else "s3_standard_2_1")
            return analyze_group_representation(
                eff_gr_inst,
                problem_type=args.get("problem_type"),
                partition=args.get("partition"),
                second_partition=args.get("second_partition"),
                third_partition=args.get("third_partition"),
                permutation=args.get("permutation"),
                lie_rank_d=args.get("lie_rank_d"),
                orthogonal_dim=args.get("orthogonal_dim"),
                spinor_chirality=args.get("spinor_chirality"),
                alternating_branch=args.get("alternating_branch"),
                wedge_degree_k=args.get("wedge_degree_k"),
                row_index=args.get("row_index"),
                col_index=args.get("col_index"),
                error_budget=float(args.get("error_budget", 1e-4)),
            )

        if name == "compile_group_representation_subroutine":
            sub = tqg.build_group_representation_subroutine(
                args.get("instance", "s3_standard_2_1"),
                problem_type=args.get("problem_type"),
                partition=args.get("partition"),
                second_partition=args.get("second_partition"),
                third_partition=args.get("third_partition"),
                permutation=args.get("permutation"),
                lie_rank_d=args.get("lie_rank_d"),
                orthogonal_dim=args.get("orthogonal_dim"),
                spinor_chirality=args.get("spinor_chirality"),
                alternating_branch=args.get("alternating_branch"),
                wedge_degree_k=args.get("wedge_degree_k"),
                row_index=args.get("row_index"),
                col_index=args.get("col_index"),
                evaluation_angle=args.get("evaluation_angle"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                symbolic_parameters=bool(args.get("symbolic_parameters", False)),
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_group_representation":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            res = tqg.estimate_group_representation(
                args.get("instance", "s3_standard_2_1"),
                problem_type=args.get("problem_type"),
                partition=args.get("partition"),
                second_partition=args.get("second_partition"),
                third_partition=args.get("third_partition"),
                permutation=args.get("permutation"),
                lie_rank_d=args.get("lie_rank_d"),
                orthogonal_dim=args.get("orthogonal_dim"),
                spinor_chirality=args.get("spinor_chirality"),
                alternating_branch=args.get("alternating_branch"),
                wedge_degree_k=args.get("wedge_degree_k"),
                row_index=args.get("row_index"),
                col_index=args.get("col_index"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "analyze_string_rewriting":
            has_custom_sr = any(
                args.get(k) is not None for k in ("rules", "cfg_binary_rules", "cfg_terminal_rules")
            )
            eff_sys = args.get("system", None if has_custom_sr else "janzing_wocjan_bqp_4")
            return analyze_string_rewriting(
                eff_sys,
                steps=int(args["steps"]) if args.get("steps") is not None else None,
                problem_type=args.get("problem_type"),
                rules=args.get("rules"),
                source_string=args.get("source_string"),
                target_string=args.get("target_string"),
                compare_string=args.get("compare_string"),
                alphabet=args.get("alphabet"),
                symmetric=args.get("symmetric"),
                boundary=args.get("boundary"),
                growth_base_c=args.get("growth_base_c"),
                promise_gap_eps=float(args.get("promise_gap_eps", 0.05)),
                walk_time=float(args.get("walk_time", 1.0)),
                cfg_binary_rules=args.get("cfg_binary_rules"),
                cfg_terminal_rules=args.get("cfg_terminal_rules"),
                error_budget=float(args.get("error_budget", 1e-3)),
            )

        if name == "compile_string_rewriting_subroutine":
            extra_hp_sr: dict[str, Any] = {
                "symbolic_parameters": bool(args.get("symbolic_parameters", False)),
            }
            for k_opt in ("chebyshev_degree", "qpe_ancillas", "qae_ancillas"):
                if args.get(k_opt) is not None:
                    extra_hp_sr[k_opt] = int(args[k_opt])
            sub = tqg.build_string_rewriting_subroutine(
                args.get("system", "janzing_wocjan_bqp_4"),
                steps=int(args["steps"]) if args.get("steps") is not None else None,
                problem_type=args.get("problem_type"),
                rules=args.get("rules"),
                source_string=args.get("source_string"),
                target_string=args.get("target_string"),
                compare_string=args.get("compare_string"),
                alphabet=args.get("alphabet"),
                symmetric=args.get("symmetric"),
                boundary=args.get("boundary"),
                walk_time=float(args.get("walk_time", 1.0)),
                evaluation_angle=args.get("evaluation_angle"),
                cfg_binary_rules=args.get("cfg_binary_rules"),
                cfg_terminal_rules=args.get("cfg_terminal_rules"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                error_budget=float(args.get("error_budget", 1e-4)),
                **extra_hp_sr,
            )
            fmt = str(args.get("export_format", "openqasm2"))
            if fmt in ("openqasm2", "qir") and sub.ir.is_parameterized:
                fmt = "openqasm3"
            exported = None if fmt == "resources_only" else sub.to_language(fmt)
            scalar_diag = {k: v for k, v in sub.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "resources": sub.resource_summary(),
                "diagnostics": scalar_diag,
                "export_format": fmt,
                "qasm": exported,
            }

        if name == "estimate_string_rewriting":
            p2 = float(args.get("two_qubit_depolarizing", 0.0))
            zne = bool(args.get("zne_enabled", False))
            extra_hp_esr: dict[str, Any] = {}
            for k_opt in ("chebyshev_degree", "qpe_ancillas", "qae_ancillas"):
                if args.get(k_opt) is not None:
                    extra_hp_esr[k_opt] = int(args[k_opt])
            res = tqg.estimate_string_rewriting(
                args.get("system", "janzing_wocjan_bqp_4"),
                steps=int(args["steps"]) if args.get("steps") is not None else None,
                problem_type=args.get("problem_type"),
                rules=args.get("rules"),
                source_string=args.get("source_string"),
                target_string=args.get("target_string"),
                compare_string=args.get("compare_string"),
                alphabet=args.get("alphabet"),
                symmetric=args.get("symmetric"),
                boundary=args.get("boundary"),
                walk_time=float(args.get("walk_time", 1.0)),
                evaluation_angle=args.get("evaluation_angle"),
                cfg_binary_rules=args.get("cfg_binary_rules"),
                cfg_terminal_rules=args.get("cfg_terminal_rules"),
                quadrature=str(args.get("quadrature", "real")),
                method=str(args.get("method", "auto")),
                source_language=str(args.get("source_language", "auto")),
                target_language=str(args.get("target_language", "qiskit")),
                error_budget=float(args.get("error_budget", 1e-4)),
                mode=str(args.get("mode", "density_matrix" if p2 > 0 else "statevector")),
                shots=int(args.get("shots", 4096)),
                two_qubit_depolarizing=p2,
                zne_enabled=zne,
                **extra_hp_esr,
            )
            scalar_diag = {k: v for k, v in res.diagnostics.items() if isinstance(v, (str, int, float, bool, list, dict))}
            return {
                "executed_language": res.executed_language,
                "mode": res.mode,
                "fidelity_vs_exact": res.fidelity_vs_exact,
                "expectation_values": res.expectation_values,
                "unmitigated_expectation_values": res.unmitigated_expectation_values,
                "counts": res.counts,
                "probabilities": res.probabilities,
                "diagnostics": scalar_diag,
                "resources": res.resources,
            }

        if name == "estimate_logical_resources":
            from tqg.resource_estimation import (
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
            )

            raw_alg_qre = str(args.get("algorithm", "preparing_eigenstates_and_thermal_states"))
            alg = ZooRegistry.resolve_slug(raw_alg_qre)
            method_in = str(args.get("method", "auto"))
            eps = float(args.get("error_budget", 1e-6))
            p_err = float(args.get("physical_error_rate", 1e-3))
            if alg == "quantum_approximate_optimization" or raw_alg_qre in (
                "quantum_approximate_optimization",
                "qaoa",
                "labs_qaoa",
                "max_e3lin2_qaoa",
                "ksat_qaoa",
                "sherrington_kirkpatrick_qaoa",
            ):
                pt_qaoa_qre = (
                    "labs_merit_factor"
                    if raw_alg_qre == "labs_qaoa"
                    else (
                        "max_e3lin2"
                        if raw_alg_qre == "max_e3lin2_qaoa"
                        else (
                            "boolean_ksat"
                            if raw_alg_qre == "ksat_qaoa"
                            else (
                                "sherrington_kirkpatrick"
                                if raw_alg_qre == "sherrington_kirkpatrick_qaoa"
                                else args.get("problem_type")
                            )
                        )
                    )
                )
                def_qaoa_inst = (
                    "random_ksat_k8_n200"
                    if pt_qaoa_qre == "boolean_ksat"
                    else (
                        "sherrington_kirkpatrick_n500"
                        if pt_qaoa_qre == "sherrington_kirkpatrick"
                        else ("max_e3lin2_deg12_n600" if pt_qaoa_qre == "max_e3lin2" else "labs_sidelobe_n64")
                    )
                )
                rep = estimate_quantum_approximate_optimization_resources(
                    args.get("instance") if args.get("instance") is not None else def_qaoa_inst,
                    problem_type=pt_qaoa_qre,
                    method=method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "optimization_by_decoded_quantum_interferometry" or raw_alg_qre in (
                "decoded_quantum_interferometry",
                "optimization_by_decoded_quantum_interferometry",
                "optimal_polynomial_intersection",
                "hermitian_ag_hopi",
                "hamiltonian_dqi_gibbs",
            ):
                pt_dqi_qre = (
                    raw_alg_qre
                    if raw_alg_qre in ("optimal_polynomial_intersection", "hermitian_ag_hopi", "hamiltonian_dqi_gibbs")
                    else args.get("problem_type")
                )
                def_dqi_m = (
                    "gu_jordan_algebraic_geometry_dqi"
                    if pt_dqi_qre == "hermitian_ag_hopi"
                    else (
                        "hamiltonian_dqi_pauli_gibbs"
                        if pt_dqi_qre == "hamiltonian_dqi_gibbs"
                        else "dqi_reed_solomon_opi"
                    )
                )
                rep = estimate_decoded_quantum_interferometry_resources(
                    args.get("instance") if args.get("instance") is not None else "opi_reed_solomon_f65537_m65536",
                    problem_type=pt_dqi_qre,
                    field_p=args.get("field_p"),
                    method=def_dqi_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "estimating_determinants_and_other_spectral_sums" or raw_alg_qre in (
                "spectral_sums",
                "estimating_determinants_and_other_spectral_sums",
                "log_determinant",
                "von_neumann_entropy",
                "schatten_p_norm",
                "spanning_tree_log_count",
            ):
                pt_ss_qre = (
                    raw_alg_qre
                    if raw_alg_qre in ("log_determinant", "von_neumann_entropy", "schatten_p_norm", "spanning_tree_log_count")
                    else args.get("problem_type")
                )
                def_ss_m = (
                    "von_neumann_entropy_chebyshev_qsvt"
                    if pt_ss_qre == "von_neumann_entropy"
                    else (
                        "jordan_wielandt_schatten_singular_qsvt"
                        if pt_ss_qre == "schatten_p_norm"
                        else (
                            "kirchhoff_laplacian_minor_logdet"
                            if pt_ss_qre == "spanning_tree_log_count"
                            else "luongo_shao_qsvt_chebyshev_trace"
                        )
                    )
                )
                rep = estimate_spectral_sums_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("dimension_n", 65536)),
                    dimension_n=args.get("dimension_n"),
                    row_sparsity=args.get("max_sparsity"),
                    condition_number=args.get("condition_number"),
                    problem_type=pt_ss_qre,
                    method=def_ss_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "solving_nonlinear_differential_equations" or raw_alg_qre in (
                "nonlinear_differential_equations",
                "solving_nonlinear_differential_equations",
                "carleman_linearization",
                "nonlinear_schrodinger_ode",
                "vlasov_equation",
                "quantum_sde",
                "black_scholes_pde",
            ):
                pt_nl_qre = (
                    "nonlinear_schrodinger_mean_field"
                    if raw_alg_qre == "nonlinear_schrodinger_ode"
                    else (
                        "vlasov_poisson_plasma_pde"
                        if raw_alg_qre == "vlasov_equation"
                        else (
                            "stochastic_sde_mlmc_payoff"
                            if raw_alg_qre == "quantum_sde"
                            else (
                                "black_scholes_option_ite"
                                if raw_alg_qre == "black_scholes_pde"
                                else args.get("problem_type")
                            )
                        )
                    )
                )
                def_nl_m = (
                    "lloyd_nonlinear_schrodinger_mean_field"
                    if pt_nl_qre == "nonlinear_schrodinger_mean_field"
                    else (
                        "engel_vlasov_hermite_hamiltonian"
                        if pt_nl_qre == "vlasov_poisson_plasma_pde"
                        else (
                            "sde_multilevel_monte_carlo_qae"
                            if pt_nl_qre == "stochastic_sde_mlmc_payoff"
                            else (
                                "gonzalez_conde_black_scholes_ite"
                                if pt_nl_qre == "black_scholes_option_ite"
                                else "krovi_carleman_taylor_qlsa"
                            )
                        )
                    )
                )
                rep = estimate_nonlinear_differential_equations_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("dimension_n", 65536)),
                    dimension_n=args.get("dimension_n"),
                    max_sparsity=args.get("max_sparsity"),
                    evolution_time=args.get("evolution_time"),
                    problem_type=pt_nl_qre,
                    method=def_nl_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "solving_linear_differential_equations" or raw_alg_qre in (
                "linear_differential_equations",
                "solving_linear_differential_equations",
                "coupled_harmonic_oscillators",
                "hyperbolic_wave_equation",
            ):
                pt_ode_qre = (
                    "coupled_harmonic_oscillators"
                    if raw_alg_qre == "coupled_harmonic_oscillators"
                    else (
                        "hyperbolic_wave_equation"
                        if raw_alg_qre == "hyperbolic_wave_equation"
                        else args.get("problem_type")
                    )
                )
                def_ode_m = (
                    "babbush_coupled_oscillators"
                    if pt_ode_qre == "coupled_harmonic_oscillators"
                    else (
                        "costa_wave_equation_hamiltonian"
                        if pt_ode_qre == "hyperbolic_wave_equation"
                        else "bcow_taylor_series_qlsa"
                    )
                )
                rep = estimate_linear_differential_equations_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("dimension_n", 65536)),
                    dimension_n=args.get("dimension_n"),
                    max_sparsity=args.get("max_sparsity"),
                    evolution_time=args.get("evolution_time"),
                    problem_type=pt_ode_qre,
                    method=def_ode_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "linear_systems" or raw_alg_qre in (
                "linear_systems",
                "hhl",
                "moore_penrose_pseudoinverse",
                "preconditioned_spai_scattering",
            ):
                pt_ls_qre = (
                    "least_squares_moore_penrose"
                    if raw_alg_qre == "moore_penrose_pseudoinverse"
                    else (
                        "preconditioned_spai_scattering"
                        if raw_alg_qre == "preconditioned_spai_scattering"
                        else args.get("problem_type")
                    )
                )
                default_ls_m = (
                    "clader_preconditioned_spai"
                    if pt_ls_qre == "preconditioned_spai_scattering"
                    else (
                        "qsvt_moore_penrose_pseudoinverse"
                        if pt_ls_qre == "least_squares_moore_penrose"
                        else ("hhl_phase_estimation_inversion" if raw_alg_qre == "hhl" else "costa_optimal_discrete_adiabatic")
                    )
                )
                rep = estimate_linear_systems_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("dimension_n", 65536)),
                    dimension_n=args.get("dimension_n"),
                    max_sparsity=args.get("max_sparsity"),
                    condition_number=args.get("condition_number"),
                    frobenius_over_spectral=args.get("frobenius_over_spectral"),
                    problem_type=pt_ls_qre,
                    method=default_ls_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "algebraically_structured_lattice_problems" or raw_alg_qre in (
                "structured_lattices",
                "cyclotomic_short_generator",
                "cyclotomic_ideal_svp",
                "number_field_phs_ideal_svp",
                "module_lattice_svp",
            ):
                pt_sl_qre = (
                    raw_alg_qre
                    if raw_alg_qre
                    in (
                        "cyclotomic_short_generator",
                        "cyclotomic_ideal_svp",
                        "number_field_phs_ideal_svp",
                        "module_lattice_svp",
                    )
                    else args.get("problem_type")
                )
                default_sl_m = (
                    "module_to_ideal_filtration_qpe"
                    if pt_sl_qre == "module_lattice_svp"
                    else (
                        "twisted_phs_product_formula_qpe"
                        if pt_sl_qre == "number_field_phs_ideal_svp"
                        else (
                            "cdw_stickelberger_ideal_svp_hsp"
                            if pt_sl_qre == "cyclotomic_ideal_svp"
                            else "cdpr_cyclotomic_short_generator_hsp"
                        )
                    )
                )
                rep = estimate_structured_lattices_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("field_degree", 512)),
                    cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                    degree_n=args.get("field_degree"),
                    module_rank_k=args.get("module_rank_k"),
                    problem_type=pt_sl_qre,
                    method=default_sl_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "gauss_sums" or raw_alg_qre in (
                "gauss_sum",
                "prime_field_gauss_sum",
                "extension_field_gauss_sum",
                "finite_ring_unit_gauss_sum",
                "discrete_log_via_gauss_sum",
                "modular_factorial_jacobi_sum",
            ):
                pt_gs_qre = (
                    raw_alg_qre
                    if raw_alg_qre
                    in (
                        "prime_field_gauss_sum",
                        "extension_field_gauss_sum",
                        "finite_ring_unit_gauss_sum",
                        "discrete_log_via_gauss_sum",
                        "modular_factorial_jacobi_sum",
                    )
                    else args.get("problem_type")
                )
                default_gs_m = (
                    "tal_jacobi_factorial_qpe"
                    if pt_gs_qre == "modular_factorial_jacobi_sum"
                    else (
                        "finite_ring_unit_character_qpe"
                        if pt_gs_qre == "finite_ring_unit_gauss_sum"
                        else (
                            "dlp_via_gauss_phase_shift"
                            if pt_gs_qre == "discrete_log_via_gauss_sum"
                            else "vandam_seroussi_qpe"
                        )
                    )
                )
                rep = estimate_gauss_sums_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 2048)),
                    field_p=args.get("field_p"),
                    extension_r=args.get("extension_r") if "extension_r" in args and args.get("field_p") is not None else None,
                    bit_length_n=args.get("bit_length_n"),
                    problem_type=pt_gs_qre,
                    method=default_gs_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "class_group" or raw_alg_qre in (
                "ideal_class_group",
                "imaginary_quadratic_class_group",
                "noncyclic_class_group",
                "cubic_class_group",
                "arbitrary_degree_class_group",
                "cyclotomic_class_group",
            ):
                pt_cg_qre = (
                    raw_alg_qre
                    if raw_alg_qre
                    in (
                        "imaginary_quadratic_class_group",
                        "noncyclic_class_group",
                        "cubic_class_group",
                        "arbitrary_degree_class_group",
                        "cyclotomic_class_group",
                    )
                    else args.get("problem_type")
                )
                default_cg_m = (
                    "biasse_song_s_unit_class_group_hsp"
                    if pt_cg_qre in ("arbitrary_degree_class_group", "cyclotomic_class_group")
                    else "hallgren_class_group_hsp"
                )
                rep = estimate_class_group_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 2048)),
                    field_discriminant=args.get("discriminant_d"),
                    bit_length_n=args.get("bit_length_n"),
                    field_degree=args.get("field_degree"),
                    cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                    problem_type=pt_cg_qre,
                    method=default_cg_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "unit_group" or raw_alg_qre in (
                "cubic_unit_group",
                "arbitrary_degree_unit_group",
                "cyclotomic_unit_group",
                "torsion_roots_of_unity",
            ):
                pt_ug_qre = (
                    raw_alg_qre
                    if raw_alg_qre in ("cubic_unit_group", "arbitrary_degree_unit_group", "cyclotomic_unit_group", "torsion_roots_of_unity")
                    else args.get("problem_type")
                )
                default_ug_m = (
                    "ehks_continuous_gaussian_hsp"
                    if pt_ug_qre in ("arbitrary_degree_unit_group", "cyclotomic_unit_group")
                    else (
                        "torsion_roots_of_unity_qpe"
                        if pt_ug_qre == "torsion_roots_of_unity"
                        else "hallgren_regulator_lattice_hsp"
                    )
                )
                rep = estimate_unit_group_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 2048)),
                    quadratic_radicand_d=args.get("discriminant_d"),
                    bit_length_n=args.get("bit_length_n"),
                    field_degree=args.get("field_degree"),
                    cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                    problem_type=pt_ug_qre,
                    method=default_ug_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "principal_ideal" or raw_alg_qre in ("arbitrary_degree_pip", "cyclotomic_short_pip", "factoring_via_pip"):
                pt_pip_qre = (
                    raw_alg_qre
                    if raw_alg_qre in ("arbitrary_degree_pip", "cyclotomic_short_pip", "factoring_via_pip")
                    else args.get("problem_type")
                )
                default_pip_m = (
                    "biasse_song_s_unit_pip"
                    if pt_pip_qre in ("arbitrary_degree_pip", "cyclotomic_short_pip")
                    else "hallgren_bivariate_pip_hsp"
                )
                rep = estimate_principal_ideal_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 2048)),
                    discriminant_d=args.get("discriminant_d"),
                    bit_length_n=args.get("bit_length_n"),
                    field_degree=args.get("field_degree"),
                    cyclotomic_conductor_m=args.get("cyclotomic_conductor_m"),
                    problem_type=pt_pip_qre,
                    method=default_pip_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "pell_s_equation":
                pt_pell_qre = args.get("problem_type")
                default_pell_m = (
                    "principal_ideal_bivariate_hsp"
                    if pt_pell_qre == "principal_ideal_distance"
                    else (
                        "negative_pell_parity_qpe"
                        if pt_pell_qre == "negative_pell"
                        else "hallgren_irrational_hsp_qft"
                    )
                )
                rep = estimate_pells_equation_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 2048)),
                    discriminant_d=args.get("discriminant_d"),
                    bit_length_n=args.get("bit_length_n"),
                    problem_type=pt_pell_qre,
                    method=default_pell_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "factoring":
                pt_fac_qre = args.get("problem_type")
                default_fac_m = (
                    "grosshans_safe_semiprime_single_query"
                    if pt_fac_qre == "safe_semiprime"
                    else (
                        "regev_multidimensional_gaussian_lattice"
                        if pt_fac_qre == "multidimensional_lattice"
                        else (
                            "grover_elliptic_curve_ecm"
                            if pt_fac_qre == "small_factor_ecm"
                            else "ekera_hastad_short_dlp_factoring"
                        )
                    )
                )
                rep = estimate_factoring_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 2048)),
                    integer_n=args.get("integer_n"),
                    bit_length_n=args.get("bit_length_n"),
                    short_exponent_bits=args.get("short_exponent_bits"),
                    problem_type=pt_fac_qre,
                    method=default_fac_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "discrete_log":
                pt_dl_qre = args.get("problem_type")
                default_dl_m = (
                    "elliptic_curve_proos_zalka"
                    if pt_dl_qre == "elliptic_curve_dlp"
                    else (
                        "ekera_short_dlp_asymmetric"
                        if pt_dl_qre == "short_dlp"
                        else ("semigroup_childs_ivanyos_hsp" if pt_dl_qre == "semigroup_dlp" else "shor_bivariate_qft")
                    )
                )
                rep = estimate_discrete_log_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("bit_length_n", 256)),
                    bit_length_n=args.get("bit_length_n"),
                    short_exponent_bits=args.get("short_exponent_bits"),
                    problem_type=pt_dl_qre,
                    method=default_dl_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "electrical_resistance":
                pt_er_qre = args.get("problem_type")
                default_er_m = (
                    "dqc1_foster_kirchhoff_trace"
                    if pt_er_qre == "foster_leverage_trace"
                    else ("ito_jeffery_span_program" if pt_er_qre == "st_connectivity_witness" else "wang_quantum_walk_kernel")
                )
                rep = estimate_electrical_resistance_resources(
                    args.get("network") if args.get("network") is not None else int(args.get("num_vertices", 1024)),
                    num_vertices=args.get("num_vertices"),
                    max_degree=args.get("max_degree"),
                    resistance_ratio_c=args.get("resistance_ratio_c"),
                    normalized_spectral_gap=args.get("normalized_spectral_gap"),
                    problem_type=pt_er_qre,
                    method=default_er_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "lattice_problems_by_filtering":
                pt_lf_qre = args.get("problem_type")
                default_lf_m = (
                    "primal_dual_qft_sis"
                    if pt_lf_qre == "sis_infty_duality"
                    else (
                        "coherent_secret_uncompute"
                        if pt_lf_qre == "clwe_uncomputation"
                        else (
                            "regev_dual_phase_interferometer"
                            if pt_lf_qre == "bdd_coset_overlap"
                            else "gram_schmidt_slwe_filter"
                        )
                    )
                )
                rep = estimate_lattice_filtering_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("dimension_n", 128)),
                    dimension_n=args.get("dimension_n"),
                    num_samples_m=args.get("num_samples_m"),
                    modulus_q=args.get("modulus_q"),
                    bound_b=args.get("bound_b"),
                    problem_type=pt_lf_qre,
                    method=default_lf_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "matrix_elements_and_multiplicity_coefficients_of_group_representations":
                pt_gr_qre = args.get("problem_type")
                default_gr_m = (
                    "spinor_majorana_pauli_network"
                    if pt_gr_qre == "orthogonal_spinor_element"
                    else (
                        "schur_weyl_transform"
                        if pt_gr_qre == "unitary_lie_irrep_element"
                        else ("kronecker_jucys_murphy_gpe" if pt_gr_qre == "kronecker_coefficient" else "young_yamanouchi_direct")
                    )
                )
                rep = estimate_group_representation_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("num_qubits", 120)),
                    problem_type=pt_gr_qre,
                    partition=args.get("partition"),
                    lie_rank_d=args.get("lie_rank_d"),
                    orthogonal_dim=args.get("orthogonal_dim"),
                    method=default_gr_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "zeta_functions":
                zt_qre = args.get("zeta_type")
                default_zf_m = (
                    "riemann_dirichlet_eta_lcu"
                    if zt_qre == "riemann_dirichlet"
                    else ("fermat_gauss_jacobi_sum" if zt_qre == "fermat_hypersurface" else "kedlaya_jacobian_hsp")
                )
                rep = estimate_zeta_function_resources(
                    args.get("curve") if args.get("curve") is not None else int(args.get("field_p", 65537)),
                    field_p=args.get("field_p"),
                    extension_r=int(args.get("extension_r", 1)),
                    genus=args.get("genus"),
                    degree_d=args.get("degree_d"),
                    truncation_qubits=int(args.get("truncation_qubits", 20)),
                    zeta_type=zt_qre,
                    method=default_zf_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "probabilistic_sampling":
                dt_ps_qre = args.get("distribution_type")
                default_ps_m = (
                    "boson_sampling_fock"
                    if dt_ps_qre == "boson_sampling"
                    else ("quantum_mala_walk" if dt_ps_qre == "log_concave" else "iqp_degree2_ising")
                )
                rep = estimate_probabilistic_sampling_resources(
                    args.get("instance") if args.get("instance") is not None else int(args.get("num_qubits", 100)),
                    distribution_type=dt_ps_qre,
                    num_modes=args.get("num_modes"),
                    num_bosons=args.get("num_bosons"),
                    circuit_depth=args.get("circuit_depth"),
                    dimension_d=args.get("dimension_d"),
                    bits_per_dim=args.get("bits_per_dim"),
                    method=default_ps_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "string_rewriting":
                pt_sr_qre = str(args.get("problem_type", "path_difference"))
                default_sr_m = (
                    "dqc1_closed_derivation_trace"
                    if pt_sr_qre == "closed_loop_trace"
                    else "chebyshev_qsvt_rewriting"
                )
                rep = estimate_string_rewriting_resources(
                    args.get("system") if args.get("system") is not None else int(args.get("string_length_l", 100)),
                    steps=int(args.get("steps", 50)),
                    alphabet_size=args.get("alphabet_size"),
                    num_rules=args.get("num_rules"),
                    problem_type=pt_sr_qre,
                    method=default_sr_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "matrix_powers":
                pt_qre = str(args.get("problem_type", "diagonal_element"))
                default_mp_m = "dqc1_schatten_trace" if pt_qre == "normalized_trace" else "chebyshev_qsvt_walk"
                rep = estimate_matrix_powers_resources(
                    args.get("matrix") if args.get("matrix") is not None else int(args.get("num_qubits", 100)),
                    power=int(args.get("power", 50)),
                    max_sparsity=args.get("max_sparsity"),
                    norm_bound=args.get("norm_bound"),
                    problem_type=pt_qre,
                    method=default_mp_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "weight_enumerators":
                et_qre = str(args.get("enumerator_type", "qwgt"))
                default_we_m = (
                    "geraci_van_bussel_cyclic_gauss"
                    if et_qre == "cyclic_coset"
                    else ("transversal_bell_shadow" if et_qre in ("shor_laflamme", "rains_shadow") else "qwgt_control_free_clifford")
                )
                rep = estimate_weight_enumerator_resources(
                    args.get("code") if args.get("code") is not None else int(args.get("code_length_n", 100)),
                    code_dimension_k=args.get("code_dimension_k"),
                    quadratic_density=float(args.get("quadratic_density", 0.25)),
                    field_q=int(args.get("field_q", 2)),
                    extension_k=int(args.get("extension_k", 64)),
                    enumerator_type=et_qre,
                    method=default_we_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "partition_functions":
                m_type_qre = str(args.get("model_type", "quantum_gibbs"))
                default_pf_m = (
                    "gauss_sum_iccc_potts"
                    if m_type_qre == "iccc_gauss_potts"
                    else ("vdn_cluster_spin" if m_type_qre == "classical_ising" else "qsvt_gibbs_trace")
                )
                rep = estimate_partition_function_resources(
                    args.get("hamiltonian"),
                    num_spins=int(args.get("num_spins", 100)),
                    num_edges=args.get("num_edges"),
                    treewidth=args.get("treewidth"),
                    beta=float(args.get("beta", 1.0)),
                    markov_gap=float(args.get("markov_gap", 0.05)),
                    model_type=m_type_qre,
                    potts_q=int(args.get("potts_q", 3)),
                    prime_q=int(args.get("prime_q", 65537)),
                    method=default_pf_m if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "three_manifold_invariants":
                rep = estimate_three_manifold_resources(
                    int(args.get("genus", 50)),
                    num_twists_or_crossings=args.get("num_twists_or_crossings"),
                    level_r=int(args.get("root_of_unity_r", 5)),
                    presentation=str(args.get("presentation", "heegaard")),
                    invariant_type=str(args.get("invariant_type", "turaev_viro")),
                    modular_category=str(args.get("modular_category", "su2_k")),
                    method="ajkr_heegaard_concise" if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "knot_invariants":
                rep = estimate_knot_invariant_resources(
                    int(args.get("num_strands", 100)),
                    num_crossings=int(args.get("num_crossings", 300)),
                    level_k=int(args.get("root_of_unity_k", 5)),
                    closure=str(args.get("closure", "plat")),
                    invariant_type=str(args.get("invariant_type", "jones")),
                    method="ajl_control_free" if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "simulating_quantum_hamiltonian_dynamics":
                rep = estimate_fault_tolerant_resources(
                    args["hamiltonian"],
                    float(args.get("evolution_time", 1.0)),
                    method="gqsp" if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            elif alg == "quantum_chaos_and_dynamical_correlations":
                rep = estimate_quantum_chaos_resources(
                    args["hamiltonian"],
                    float(args.get("evolution_time", 1.0)),
                    method="swingle_interferometric" if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            else:
                rep = estimate_eigenstate_thermal_resources(
                    args["hamiltonian"],
                    state_type=str(args.get("state_type", "ground_state")),
                    beta=float(args.get("beta", 1.0)),
                    spectral_gap=float(args.get("spectral_gap", 0.5)),
                    method="qsvt_chebyshev" if method_in == "auto" else method_in,
                    error_budget=eps,
                    physical_error_rate=p_err,
                )
            return rep.to_dict()

        if name == "run_pareto_benchmark":
            from tqg.benchmark import (
                format_benchmark_markdown,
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

            alg_choice = str(args.get("algorithm", "hamiltonian_simulation"))
            if alg_choice in (
                "quantum_approximate_optimization",
                "qaoa",
                "labs_qaoa",
                "max_e3lin2_qaoa",
                "ksat_qaoa",
            ):
                def_qaoa_b = (
                    "labs_barker_n4"
                    if alg_choice == "labs_qaoa"
                    else (
                        "fgg_max_e3lin2_bounded_4v_4c"
                        if alg_choice == "max_e3lin2_qaoa"
                        else ("boulebnane_3sat_planted_4v_6c" if alg_choice == "ksat_qaoa" else "ring_of_disagreements_c4")
                    )
                )
                pts = run_quantum_approximate_optimization_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_qaoa_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "decoded_quantum_interferometry",
                "optimization_by_decoded_quantum_interferometry",
                "optimal_polynomial_intersection",
                "hamiltonian_dqi_gibbs",
            ):
                def_dqi_b = (
                    "reed_solomon_opi_f3_3x2"
                    if alg_choice == "optimal_polynomial_intersection"
                    else ("hamiltonian_dqi_tfim_3" if alg_choice == "hamiltonian_dqi_gibbs" else "max_xorsat_parity_4x3")
                )
                pts = run_decoded_quantum_interferometry_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_dqi_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "spectral_sums",
                "estimating_determinants_and_other_spectral_sums",
                "log_determinant",
                "von_neumann_entropy",
                "spanning_tree_log_count",
            ):
                def_ss_b = (
                    "von_neumann_gibbs_density_4"
                    if alg_choice == "von_neumann_entropy"
                    else (
                        "kirchhoff_cube_q3_spanning_trees_8"
                        if alg_choice == "spanning_tree_log_count"
                        else "glm_dyadic_spd_4"
                    )
                )
                pts = run_spectral_sums_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_ss_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "nonlinear_differential_equations",
                "solving_nonlinear_differential_equations",
                "carleman_linearization",
                "nonlinear_schrodinger_ode",
                "vlasov_equation",
            ):
                def_nl_b = (
                    "gross_pitaevskii_nlse_2"
                    if alg_choice == "nonlinear_schrodinger_ode"
                    else (
                        "vlasov_landau_hermite_4"
                        if alg_choice == "vlasov_equation"
                        else "carleman_dissipative_quadratic_2"
                    )
                )
                pts = run_nonlinear_differential_equations_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_nl_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "linear_differential_equations",
                "solving_linear_differential_equations",
                "coupled_harmonic_oscillators",
                "hyperbolic_wave_equation",
            ):
                def_ode_b = (
                    "babbush_expander_oscillators_4"
                    if alg_choice == "coupled_harmonic_oscillators"
                    else (
                        "costa_wave_1d_dirichlet_4"
                        if alg_choice == "hyperbolic_wave_equation"
                        else "inhomogeneous_damped_spiral_4"
                    )
                )
                pts = run_linear_differential_equations_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_ode_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "linear_systems",
                "hhl",
                "moore_penrose_pseudoinverse",
                "preconditioned_spai_scattering",
            ):
                def_ls_b = (
                    "overdetermined_least_squares_4x2"
                    if alg_choice == "moore_penrose_pseudoinverse"
                    else (
                        "clader_ill_conditioned_spai_4"
                        if alg_choice == "preconditioned_spai_scattering"
                        else "hhl_dyadic_spd_4"
                    )
                )
                pts = run_linear_systems_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_ls_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "structured_lattices",
                "algebraically_structured_lattice_problems",
                "cyclotomic_short_generator",
                "cyclotomic_ideal_svp",
                "number_field_phs_ideal_svp",
                "module_lattice_svp",
            ):
                def_sl_b = (
                    "module_rank2_zi_svp"
                    if alg_choice == "module_lattice_svp"
                    else (
                        "rq_d13_twisted_phs_svp"
                        if alg_choice == "number_field_phs_ideal_svp"
                        else (
                            "cyc_m12_composite_conductor_svp"
                            if alg_choice == "cyclotomic_ideal_svp"
                            else "cyc_m8_short_generator"
                        )
                    )
                )
                pts = run_structured_lattices_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_sl_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("gauss_sums", "finite_ring_gauss_sum", "extension_field_gauss_sum", "modular_factorial_jacobi_sum"):
                def_gs_b = (
                    "ring_z8_primitive_even"
                    if alg_choice == "finite_ring_gauss_sum"
                    else (
                        "gf8_extension_septic"
                        if alg_choice == "extension_field_gauss_sum"
                        else ("tal_factorial_p13_d3" if alg_choice == "modular_factorial_jacobi_sum" else "f5_quartic_primitive")
                    )
                )
                pts = run_gauss_sums_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_gs_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("class_group", "noncyclic_class_group", "cubic_class_group", "cyclotomic_class_group"):
                def_cg_b = (
                    "iq_disc_neg84_z2xz2"
                    if alg_choice == "noncyclic_class_group"
                    else (
                        "cubic_q_cbrt7_h3"
                        if alg_choice == "cubic_class_group"
                        else ("cyclotomic_q_zeta23_h3" if alg_choice == "cyclotomic_class_group" else "iq_disc_neg23_h3")
                    )
                )
                pts = run_class_group_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_cg_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("unit_group", "cubic_unit_group", "arbitrary_degree_unit_group", "cyclotomic_unit_group"):
                def_ug_b = (
                    "cubic_real_shanks_disc49"
                    if alg_choice == "cubic_unit_group"
                    else (
                        "biquadratic_q_sqrt2_sqrt3"
                        if alg_choice == "arbitrary_degree_unit_group"
                        else ("cyclotomic_q_zeta7" if alg_choice == "cyclotomic_unit_group" else "unit_q_sqrt13_maximal_order")
                    )
                )
                pts = run_unit_group_benchmark(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else def_ug_b,
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("principal_ideal", "arbitrary_degree_pip", "cyclotomic_short_pip", "factoring_via_pip"):
                def_pip_b = (
                    "biasse_song_cubic_q_cbrt2"
                    if alg_choice == "arbitrary_degree_pip"
                    else (
                        "cyclotomic_q_zeta8_short_pip"
                        if alg_choice == "cyclotomic_short_pip"
                        else ("factor_via_pip_21" if alg_choice == "factoring_via_pip" else "pip_d13_principal_gen")
                    )
                )
                pts = run_principal_ideal_benchmark(
                    args.get("instance", def_pip_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("pells_equation", "pell_s_equation", "negative_pell", "principal_ideal_pell"):
                def_pell_b = (
                    "pell_d13_narayana_odd"
                    if alg_choice == "negative_pell"
                    else (
                        "pip_buchmann_williams_d13"
                        if alg_choice == "principal_ideal_pell"
                        else "pell_d2_silver_ratio"
                    )
                )
                pts = run_pells_equation_benchmark(
                    args.get("instance", def_pell_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("factoring", "rsa_semiprime", "safe_semiprime"):
                def_fac_b = (
                    "ekera_hastad_33"
                    if alg_choice == "rsa_semiprime"
                    else ("grosshans_safe_77" if alg_choice == "safe_semiprime" else "shor_15_canonical")
                )
                pts = run_factoring_benchmark(
                    args.get("instance", def_fac_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "discrete_log",
                "elliptic_curve_dlp",
                "short_discrete_log",
                "semigroup_dlp",
            ):
                def_dl_b = (
                    "ec_f7_weierstrass_ord6"
                    if alg_choice == "elliptic_curve_dlp"
                    else (
                        "ekera_short_mod23_m3"
                        if alg_choice == "short_discrete_log"
                        else ("semigroup_mod24_cycle" if alg_choice == "semigroup_dlp" else "shor_mod7_primitive")
                    )
                )
                pts = run_discrete_log_benchmark(
                    args.get("instance", def_dl_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "electrical_resistance",
                "effective_resistance",
                "span_program_resistance",
            ):
                def_er_b = (
                    "resistor_cube_q3_body"
                    if alg_choice == "span_program_resistance"
                    else "wheatstone_bridge_unbalanced"
                )
                pts = run_electrical_resistance_benchmark(
                    args.get("network", def_er_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "lattice_problems_by_filtering",
                "lattice_filtering",
                "sis_infty_filtering",
                "regev_lattice_duality",
            ):
                def_lf_b = (
                    "clz_sis_binary_f3_m2"
                    if alg_choice == "sis_infty_filtering"
                    else ("aharonov_tashma_bdd_2d_q4" if alg_choice == "regev_lattice_duality" else "clz_slwe_uniform_q5_b1")
                )
                pts = run_lattice_filtering_benchmark(
                    args.get("instance", def_lf_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in (
                "matrix_elements_and_multiplicity_coefficients_of_group_representations",
                "group_representations",
                "kronecker_coefficients",
                "schur_transform",
            ):
                def_gr_b = (
                    "kronecker_s3_21_21_21"
                    if alg_choice == "kronecker_coefficients"
                    else ("su2_mixed_doublet_2_1" if alg_choice == "schur_transform" else "s3_standard_2_1")
                )
                pts = run_group_representations_benchmark(
                    args.get("instance", def_gr_b),
                    problem_type=args.get("problem_type"),
                )
            elif alg_choice in ("zeta_functions", "hasse_weil_zeta", "kedlaya_zeta", "riemann_zeta"):
                default_zf_c = (
                    "riemann_critical_first_zero"
                    if alg_choice == "riemann_zeta"
                    else ("hyperelliptic_g2_f3" if alg_choice == "kedlaya_zeta" else "elliptic_f7_fermat_cubic")
                )
                pts = run_zeta_functions_benchmark(
                    args.get("curve", default_zf_c),
                    zeta_type=args.get("zeta_type"),
                    extension_r=int(args.get("extension_r", 1)),
                    s_param=args.get("s_param"),
                )
            elif alg_choice in ("probabilistic_sampling", "iqp_sampling", "boson_sampling", "log_concave_sampling"):
                default_ps_inst = (
                    "boson_qft_4m_3p"
                    if alg_choice == "boson_sampling"
                    else ("log_concave_separable_2d" if alg_choice == "log_concave_sampling" else "shepherd_bremner_qr_5")
                )
                pts = run_probabilistic_sampling_benchmark(
                    args.get("instance", default_ps_inst),
                    distribution_type=args.get("distribution_type"),
                )
            elif alg_choice in ("string_rewriting", "thue_system", "semi_thue"):
                is_st = alg_choice == "semi_thue"
                sr_s = args.get("system", "semi_thue_directed_4" if is_st else "janzing_wocjan_bqp_4")
                pts = run_string_rewriting_benchmark(
                    sr_s,
                    steps=int(args.get("steps", 3)),
                    problem_type="directed_derivation" if is_st else args.get("problem_type"),
                    source_string=args.get("source_string"),
                    target_string=args.get("target_string"),
                    compare_string=args.get("compare_string"),
                )
            elif alg_choice in ("matrix_powers", "matrix_power_element", "matrix_power_trace"):
                is_mp_tr = alg_choice == "matrix_power_trace"
                mp_m = args.get("matrix", "k4_complete_4" if is_mp_tr else "janzing_wocjan_ternary_4")
                pts = run_matrix_powers_benchmark(
                    mp_m,
                    power=int(args.get("power", 3)),
                    problem_type="normalized_trace" if is_mp_tr else args.get("problem_type"),
                    row_index=args.get("row_index", 0),
                    col_index=args.get("col_index"),
                )
            elif alg_choice in ("weight_enumerators", "qwgt", "shor_laflamme_enumerator"):
                is_qec = alg_choice == "shor_laflamme_enumerator"
                we_code = args.get("code", "five_qubit_5_1_3" if is_qec else "knill_laflamme_bqp_4")
                pts = run_weight_enumerators_benchmark(
                    we_code,
                    enumerator_type="shor_laflamme" if is_qec else args.get("enumerator_type"),
                    x_var=args.get("x_var"),
                    y_var=args.get("y_var"),
                )
            elif alg_choice in ("partition_functions", "ising_partition_function", "quantum_partition_function"):
                is_qp = alg_choice == "quantum_partition_function"
                pf_m = args.get("hamiltonian") if args.get("hamiltonian") is not None else args.get(
                    "model", "tfim" if is_qp else "k4_spin_glass"
                )
                pf_beta: Any = None
                if args.get("imaginary_beta") is not None:
                    pf_beta = complex(float(args.get("beta", 0.0) if "beta" in args else 0.0), float(args["imaginary_beta"]))
                elif "beta" in args and args["beta"] is not None:
                    pf_beta = float(args["beta"])
                pts = run_partition_functions_benchmark(
                    pf_m,
                    model_type="quantum_gibbs" if is_qp else args.get("model_type"),
                    beta=pf_beta,
                )
            elif alg_choice in ("three_manifold_invariants", "turaev_viro", "wrt_invariant"):
                pts = run_three_manifold_benchmark(
                    str(args.get("manifold", "genus2_lickorish")),
                    presentation=args.get("presentation"),
                    invariant_type="wrt" if alg_choice == "wrt_invariant" else "turaev_viro",
                    root_of_unity_r=int(args.get("root_of_unity_r", 5)),
                )
            elif alg_choice in ("knot_invariants", "jones_polynomial"):
                pts = run_knot_invariants_benchmark(
                    str(args.get("knot", "figure_eight")),
                    closure=str(args.get("closure", "plat")),
                    root_of_unity_k=int(args.get("root_of_unity_k", 5)),
                )
            elif alg_choice == "khovanov_homology":
                pts = run_knot_invariants_benchmark(
                    str(args.get("knot", "trefoil")),
                    invariant_type="khovanov_homology",
                )
            elif alg_choice == "eigenstate_preparation":
                pts = run_eigen_thermal_benchmark(
                    args["hamiltonian"],
                    state_type="ground_state",
                    beta=float(args.get("beta", 1.5)),
                )
            elif alg_choice == "thermal_state_preparation":
                pts = run_eigen_thermal_benchmark(
                    args["hamiltonian"],
                    state_type="thermal",
                    beta=float(args.get("beta", 1.5)),
                )
            elif alg_choice in ("quantum_chaos", "otoc"):
                pts = run_quantum_chaos_benchmark(
                    args["hamiltonian"],
                    evolution_time=float(args.get("evolution_time", 0.8)),
                    correlation_type="otoc",
                )
            elif alg_choice == "loschmidt_echo":
                pts = run_quantum_chaos_benchmark(
                    args["hamiltonian"],
                    evolution_time=float(args.get("evolution_time", 0.8)),
                    correlation_type="loschmidt_echo",
                )
            else:
                pts = run_pareto_benchmark(
                    args["hamiltonian"],
                    evolution_time=float(args.get("evolution_time", 0.8)),
                )
            return {
                "markdown": format_benchmark_markdown(pts),
                "points": [p.to_dict() for p in pts],
            }

        if name == "render_subroutine_card":
            from tqg.benchmark import render_subroutine_svg_card

            alg = ZooRegistry.resolve_slug(str(args.get("algorithm", "simulating_quantum_hamiltonian_dynamics")))
            m_arg = str(args.get("method", "auto"))
            if alg == "quantum_approximate_optimization":
                sub = tqg.build_quantum_approximate_optimization_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "ring_of_disagreements_c4",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "optimization_by_decoded_quantum_interferometry":
                sub = tqg.build_decoded_quantum_interferometry_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "max_xorsat_parity_4x3",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "estimating_determinants_and_other_spectral_sums":
                sub = tqg.build_spectral_sums_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "glm_dyadic_spd_4",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "solving_nonlinear_differential_equations":
                sub = tqg.build_nonlinear_differential_equations_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "carleman_dissipative_quadratic_2",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "solving_linear_differential_equations":
                sub = tqg.build_linear_differential_equations_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "inhomogeneous_damped_spiral_4",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "linear_systems":
                sub = tqg.build_linear_systems_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "hhl_dyadic_spd_4",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "algebraically_structured_lattice_problems":
                sub = tqg.build_structured_lattices_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "cyc_m8_short_generator",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "gauss_sums":
                sub = tqg.build_gauss_sums_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "f5_quartic_primitive",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "class_group":
                sub = tqg.build_class_group_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "iq_disc_neg39_h4_cyclic",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "unit_group":
                sub = tqg.build_unit_group_subroutine(
                    args.get("instance") if args.get("instance") not in (None, "shepherd_bremner_qr_5") else "unit_q_sqrt17_dyadic",
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "principal_ideal":
                sub = tqg.build_principal_ideal_subroutine(
                    args.get("instance", "pip_d17_dyadic_principal"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "pell_s_equation":
                sub = tqg.build_pells_equation_subroutine(
                    args.get("instance", "rd_fermat_d17"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "factoring":
                sub = tqg.build_factoring_subroutine(
                    args.get("instance", "shor_15_involution_a4"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "discrete_log":
                sub = tqg.build_discrete_log_subroutine(
                    args.get("instance", "shor_mod7_primitive"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "electrical_resistance":
                sub = tqg.build_electrical_resistance_subroutine(
                    args.get("network", "wheatstone_bridge_unbalanced"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "lattice_problems_by_filtering":
                sub = tqg.build_lattice_filtering_subroutine(
                    args.get("instance", "clz_slwe_uniform_q5_b1"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "matrix_elements_and_multiplicity_coefficients_of_group_representations":
                sub = tqg.build_group_representation_subroutine(
                    args.get("instance", "s3_standard_2_1"),
                    problem_type=args.get("problem_type"),
                    method=m_arg,
                )
            elif alg == "zeta_functions":
                sub = tqg.build_zeta_function_subroutine(
                    args.get("curve", "elliptic_f5_weierstrass"),
                    zeta_type=args.get("zeta_type"),
                    extension_r=int(args.get("extension_r", 1)),
                    s_param=args.get("s_param"),
                    method=m_arg,
                )
            elif alg == "probabilistic_sampling":
                sub = tqg.build_probabilistic_sampling_subroutine(
                    args.get("instance", "shepherd_bremner_qr_5"),
                    distribution_type=args.get("distribution_type"),
                    method=m_arg,
                )
            elif alg == "string_rewriting":
                sub = tqg.build_string_rewriting_subroutine(
                    args.get("system", "janzing_wocjan_bqp_4"),
                    steps=int(args.get("steps", 3)),
                    problem_type=args.get("problem_type"),
                    source_string=args.get("source_string"),
                    target_string=args.get("target_string"),
                    compare_string=args.get("compare_string"),
                    method=m_arg,
                )
            elif alg == "matrix_powers":
                sub = tqg.build_matrix_powers_subroutine(
                    args.get("matrix", "janzing_wocjan_ternary_4"),
                    power=int(args.get("power", 3)),
                    problem_type=args.get("problem_type"),
                    row_index=args.get("row_index", 0),
                    col_index=args.get("col_index"),
                    method=m_arg,
                )
            elif alg == "weight_enumerators":
                sub = tqg.build_weight_enumerator_subroutine(
                    args.get("code", "knill_laflamme_bqp_4"),
                    enumerator_type=args.get("enumerator_type"),
                    x_var=args.get("x_var"),
                    y_var=args.get("y_var"),
                    method=m_arg,
                )
            elif alg == "partition_functions":
                sub = tqg.build_partition_function_subroutine(
                    args.get("model", "k4_spin_glass"),
                    model_type=args.get("model_type"),
                    hamiltonian=args.get("hamiltonian"),
                    beta=args.get("beta") if "beta" in args else (None if args.get("imaginary_beta") is not None else 0.65j),
                    imaginary_beta=args.get("imaginary_beta"),
                    method=m_arg,
                )
            elif alg == "three_manifold_invariants":
                inv_arg = str(args.get("invariant_type", "turaev_viro"))
                if inv_arg == "jones":
                    inv_arg = "turaev_viro"
                sub = tqg.build_three_manifold_subroutine(
                    args.get("manifold", "genus2_lickorish"),
                    presentation=args.get("presentation"),
                    invariant_type=inv_arg,
                    root_of_unity_r=int(args.get("root_of_unity_r", 5)),
                    method=m_arg,
                )
            elif alg == "knot_invariants":
                sub = tqg.build_knot_invariant_subroutine(
                    args.get("knot", "figure_eight"),
                    closure=str(args.get("closure", "plat")),
                    invariant_type=str(args.get("invariant_type", "jones")),
                    root_of_unity_k=int(args.get("root_of_unity_k", 5)),
                    method=m_arg,
                )
            elif alg == "preparing_eigenstates_and_thermal_states":
                st_type = str(args.get("state_type", "ground_state"))
                if st_type in ("thermal", "gibbs"):
                    sub = tqg.build_thermal_state_subroutine(
                        args["hamiltonian"],
                        beta=float(args.get("beta", 1.0)),
                        method=m_arg,
                    )
                else:
                    sub = tqg.build_eigenstate_subroutine(
                        args["hamiltonian"],
                        state_type=st_type,
                        method=m_arg,
                    )
            elif alg == "quantum_chaos_and_dynamical_correlations":
                sub = tqg.build_quantum_chaos_subroutine(
                    args["hamiltonian"],
                    time=args.get("evolution_time", 1.0),
                    method=m_arg,
                )
            else:
                sub = tqg.build_hamiltonian_subroutine(
                    args["hamiltonian"],
                    time=args.get("evolution_time", 1.0),
                    method="commuting_trotter" if m_arg == "auto" else m_arg,
                )
            return {
                "resources": sub.resource_summary(),
                "svg": render_subroutine_svg_card(sub),
            }

        if name == "optimize_and_verify_circuit":
            from tqg.bridges.cross_language import ir_to_openqasm3, openqasm_to_ir
            from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
            from tqg.dialects import PassManager
            from tqg.verification_zx import count_t_gates, optimize_phase_polynomial, verify_circuit_equivalence

            ir_in = _resolve_mcp_ir(args, default_qubits=int(args.get("num_qubits", 4)))
            orig_gates = len(ir_in.instructions)
            orig_t = count_t_gates(ir_in)

            ir_opt = ir_in
            if bool(args.get("apply_zx_phase_poly", True)):
                ir_opt = optimize_phase_polynomial(ir_opt)
            if bool(args.get("apply_pass_manager", True)):
                ir_opt = PassManager().run(ir_opt)

            if args.get("compare_qasm"):
                ir_cmp = openqasm_to_ir(str(args["compare_qasm"]), name="compare_qasm")
            elif args.get("compare_instructions"):
                ir_cmp = _instructions_to_ir(args["compare_instructions"], ir_in.num_qubits, name="compare_insts")
            else:
                ir_cmp = ir_opt

            eq = verify_circuit_equivalence(ir_in, ir_cmp, atol=float(args.get("atol", 1e-9)))
            out_payload: dict[str, Any] = {
                "num_qubits": ir_in.num_qubits,
                "original_gate_count": orig_gates,
                "optimized_gate_count": len(ir_opt.instructions),
                "original_t_count": int(orig_t),
                "optimized_t_count": int(count_t_gates(ir_opt)),
                "equivalent_up_to_global_phase": bool(eq.equivalent_up_to_global_phase),
                "exact_global_phase_match": bool(eq.exact_global_phase_match),
                "verification_method": str(eq.method_used),
                "max_discrepancy": float(eq.max_discrepancy),
            }
            if ir_opt.num_qubits <= 32:
                out_payload["optimized_openqasm3"] = ir_to_openqasm3(ir_opt)
            return out_payload

        if name == "compile_qec_and_decode":
            from tqg.qec import (
                BeliefPropagationOSDDecoder,
                bivariate_bicycle_qldpc_code,
                compile_to_lattice_surgery,
                rotated_surface_code,
                simulate_memory_logical_error_rate,
                steane_color_code,
            )

            fam = str(args.get("code_family", "bivariate_bicycle_qldpc"))
            dist = int(args.get("distance", 5))
            p_err = float(args.get("phys_error_rate", 0.01))
            if fam == "steane_color":
                code = steane_color_code()
            elif fam == "rotated_surface":
                d_odd = dist if dist >= 3 and dist % 2 == 1 else 3
                code = rotated_surface_code(d_odd)
            else:
                code = bivariate_bicycle_qldpc_code()

            qec_out: dict[str, Any] = {
                "code_name": code.name,
                "num_physical_qubits": code.num_physical_qubits,
                "num_logical_qubits": code.num_logical_qubits,
                "distance": code.distance,
                "encoding_rate": code.encoding_rate,
            }
            if args.get("syndrome") is not None:
                import numpy as np

                dec = BeliefPropagationOSDDecoder(code.hz, error_rate=p_err)
                syn = np.asarray(args["syndrome"], dtype=np.uint8)
                est_err = dec.decode(syn)
                qec_out["decoded_error_weight"] = int(est_err.sum())
                qec_out["decoded_error_indices"] = [int(i) for i in np.flatnonzero(est_err)]
                qec_out["syndrome_satisfied"] = bool(np.array_equal((code.hz @ est_err) & 1, syn & 1))
            else:
                qec_out["memory_experiment"] = simulate_memory_logical_error_rate(
                    code,
                    phys_error_rate=p_err,
                    shots=int(args.get("shots", 100)),
                    seed=int(args.get("seed", 42)),
                )

            if bool(args.get("compile_lattice_surgery", True)):
                ir_ls = _resolve_mcp_ir(args, default_qubits=int(args.get("num_qubits", 3)))
                ls_d = dist if dist >= 3 and dist % 2 == 1 else 7
                sched = compile_to_lattice_surgery(ir_ls, code_distance=ls_d)
                qec_out["lattice_surgery"] = {
                    "code_distance": sched.code_distance,
                    "total_qec_cycles": sched.total_qec_cycles,
                    "total_magic_states": sched.total_magic_states,
                    "physical_qubit_footprint": sched.physical_qubit_footprint,
                    "num_operations": len(sched.operations),
                }
            return qec_out

        if name == "knit_or_teleport_multi_qpu":
            from tqg.core.operators import transverse_field_ising
            from tqg.dialects import DynamicCircuitExecutor
            from tqg.distributed_hpc import compile_distributed_gate_teleportation, knit_bipartite_circuit

            n_def = int(args.get("num_qubits", 4))
            ir_mp = _resolve_mcp_ir(args, default_qubits=n_def, entangling_default=True)
            part_a = [int(q) for q in args.get("partition_a_qubits", list(range(max(1, ir_mp.num_qubits // 2))))]
            mode_mp = str(args.get("mode", "both"))
            obs_spec = args.get("observable")
            obs_ham = (
                PauliHamiltonian.from_any(obs_spec)
                if obs_spec is not None
                else transverse_field_ising(ir_mp.num_qubits, j_coupling=0.9, h_field=0.5)
            )

            mp_out: dict[str, Any] = {"num_qubits": ir_mp.num_qubits, "partition_a_qubits": part_a}
            if mode_mp in ("knit", "both"):
                kr = knit_bipartite_circuit(ir_mp, part_a, obs_ham)
                mp_out["knitting"] = {
                    "expectation_value": kr.expectation_value,
                    "num_cut_gates": kr.num_cut_gates,
                    "gamma_sampling_overhead": kr.gamma_sampling_overhead,
                    "shot_inflation_factor": kr.shot_inflation_factor,
                    "num_subcircuit_configurations": kr.num_subcircuit_configurations,
                    "partition_sizes": list(kr.partition_sizes),
                }
            if mode_mp in ("teleport", "both"):
                t_prog, t_meta = compile_distributed_gate_teleportation(ir_mp, part_a)
                tele_info: dict[str, Any] = {
                    **t_meta,
                    "dialect_level": t_prog.level.value,
                    "num_dynamic_ops": len(t_prog.ops),
                }
                if t_prog.num_qubits <= 12:
                    traj = DynamicCircuitExecutor().run_trajectory(t_prog, seed=int(args.get("seed", 19)))
                    tele_info["trajectory_clbits"] = traj["clbits"]
                mp_out["teleportation"] = tele_info
            return mp_out

        if name == "run_quantum_krylov":
            from tqg.distributed_hpc import quantum_krylov_diagonalize

            ham_k = PauliHamiltonian.from_any(args["hamiltonian"])
            k_res = quantum_krylov_diagonalize(
                ham_k,
                krylov_dim=int(args.get("krylov_dim", 6)),
                dt=float(args.get("dt", 0.4)),
                method=str(args.get("method", "suzuki_trotter")),
                suzuki_order=int(args.get("suzuki_order", 2)),
                error_budget=float(args.get("error_budget", 1e-6)),
            )
            return {
                "ground_energy": k_res.ground_energy,
                "exact_ground_energy": k_res.exact_ground_energy,
                "absolute_error": k_res.absolute_error,
                "eigenvalues": k_res.eigenvalues,
                "effective_subspace_rank": k_res.effective_subspace_rank,
                "krylov_dim": k_res.krylov_dim,
            }

        if name == "differentiate_and_optimize_subroutine":
            import numpy as np
            from tqg.algorithms.approximation_simulation.hamiltonian_simulation.variational import (
                build_hamiltonian_variational_ansatz,
            )
            from tqg.autograd import (
                compute_fubini_study_metric,
                optimize_variational_subroutine,
                resolve_parameter_bindings,
                value_and_grad,
            )
            from tqg.bridges.cross_language import openqasm_to_ir
            from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
            import sympy as sp

            ham_v = PauliHamiltonian.from_any(args["hamiltonian"])
            init_st = args.get("initial_state")
            if args.get("qasm"):
                q_ir = openqasm_to_ir(str(args["qasm"]), name="mcp_param_qasm")
                sub_v = tqg.CompiledSubroutine("mcp_param_qasm", "variational", "qiskit", q_ir)
            elif str(args.get("ansatz_type", "hardware_efficient")) == "hva":
                sub_v = build_hamiltonian_variational_ansatz(
                    ham_v, layers=int(args.get("ansatz_layers", 2))
                )
            else:
                n_q = ham_v.num_qubits
                n_lay = max(1, int(args.get("ansatz_layers", 2)))
                hea_insts: list[QuantumInstruction] = []
                p_idx = 0
                for _ in range(n_lay):
                    for q in range(n_q):
                        hea_insts.append(QuantumInstruction("ry", (q,), (sp.Symbol(f"theta_{p_idx:03d}", real=True),)))
                        p_idx += 1
                    for q in range(n_q - 1):
                        hea_insts.append(QuantumInstruction("cx", (q, q + 1)))
                for q in range(n_q):
                    hea_insts.append(QuantumInstruction("ry", (q,), (sp.Symbol(f"theta_{p_idx:03d}", real=True),)))
                    p_idx += 1
                sub_v = tqg.CompiledSubroutine(
                    "hardware_efficient_ansatz",
                    "quantum_approximate_optimization",
                    "qiskit",
                    QuantumIRCircuit(n_q, hea_insts, name="hardware_efficient_ansatz"),
                )

            p_names = sub_v.free_parameters
            raw_p = args.get("params")
            if raw_p is None:
                p_init: Any = [0.21 * ((i % 5) + 1) * (-1.0 if i % 2 else 1.0) for i in range(len(p_names))]
            else:
                p_init = raw_p
            _, theta_v, _ = resolve_parameter_bindings(sub_v.ir, p_init)

            d_method = str(args.get("diff_method", "adjoint"))
            t_lang = str(args.get("target_language", "qiskit"))
            val, grad = value_and_grad(
                sub_v,
                ham_v,
                theta_v,
                method=d_method,  # type: ignore[arg-type]
                target_language=t_lang,
                initial_state=init_st,
            )
            ag_out: dict[str, Any] = {
                "parameter_names": list(p_names),
                "expectation_value": val,
                "gradient": [float(g) for g in grad],
                "gradient_l2_norm": float(np.linalg.norm(grad)),
                "diff_method": d_method,
            }
            if bool(args.get("compute_metric_tensor", True)):
                g_fs = compute_fubini_study_metric(sub_v, theta_v, initial_state=init_st)
                ag_out["fubini_study_metric_tensor"] = g_fs.tolist()

            if bool(args.get("optimize", False)):
                opt_res = optimize_variational_subroutine(
                    sub_v,
                    ham_v,
                    theta_v,
                    optimizer=str(args.get("optimizer", "qng")),  # type: ignore[arg-type]
                    diff_method=d_method,  # type: ignore[arg-type]
                    max_iters=int(args.get("max_iters", 35)),
                    lr=float(args.get("lr", 0.2)),
                    target_language=t_lang,
                    initial_state=init_st,
                )
                ag_out["optimization"] = {
                    "initial_value": opt_res.initial_value,
                    "optimal_value": opt_res.optimal_value,
                    "optimal_bindings": opt_res.optimal_bindings,
                    "iterations": opt_res.iterations,
                    "optimizer_used": opt_res.optimizer_used,
                }
            return ag_out

        if name == "compile_and_synthesize_pulses":
            from tqg.pulse_control import compile_ir_to_pulse_schedule, synthesize_gate_grape

            act = str(args.get("action", "both"))
            modality = str(args.get("modality", "superconducting_transmon"))
            p_out: dict[str, Any] = {"action": act, "modality": modality}

            if act in ("compile_schedule", "both"):
                ir_p = _resolve_mcp_ir(args, default_qubits=int(args.get("num_qubits", 2)), entangling_default=True)
                sched = compile_ir_to_pulse_schedule(ir_p, modality)
                sched_dict: dict[str, Any] = {
                    "dialect_level": sched.level.value,
                    "num_qubits": sched.num_qubits,
                    "total_duration_ns": sched.total_duration_ns,
                    "physical_pulse_count": sched.physical_pulse_count,
                    "zero_duration_virtual_z_count": sched.zero_duration_virtual_z_count,
                }
                if bool(args.get("export_defcal", True)):
                    sched_dict["openqasm3_defcal"] = sched.to_openqasm3_defcal()
                p_out["pulse_schedule"] = sched_dict

            if act in ("synthesize_grape", "both"):
                g_res = synthesize_gate_grape(
                    str(args.get("grape_target_gate", "sqrt_iswap")),
                    duration_ns=float(args.get("duration_ns", 40.0)),
                    num_time_slices=int(args.get("num_time_slices", 32)),
                    max_amplitude=float(args.get("max_amplitude", 0.65)),
                    include_leakage_level=bool(args.get("include_leakage_level", False)),
                )
                p_out["grape_synthesis"] = {
                    "gate_name": g_res.gate_name,
                    "fidelity": g_res.fidelity,
                    "infidelity": g_res.infidelity,
                    "leakage_probability": g_res.leakage_probability,
                    "duration_ns": g_res.duration_ns,
                    "num_time_slices": g_res.num_time_slices,
                    "converged": g_res.converged,
                    "iterations": g_res.iterations,
                }
            return p_out

        if name == "monitor_telemetry_and_recompile":
            from tqg.cache import SubroutineCache
            from tqg.telemetry import (
                CalibrationTelemetrySnapshot,
                DriftAwareCompilationManager,
                DriftThresholds,
            )

            dev_name = str(args.get("device_name", "ibm_eagle_patch"))
            n_dev = int(args.get("num_device_qubits", 8))
            if args.get("telemetry_override"):
                base_snap = CalibrationTelemetrySnapshot.from_dict(args["telemetry_override"])
            else:
                base_snap = CalibrationTelemetrySnapshot.from_hardware_snapshot(
                    dev_name, epoch_id="baseline_epoch", num_qubits=n_dev
                )

            thresholds = DriftThresholds(
                max_rel_t1_drift=float(args.get("max_rel_t1_drift", 0.15)),
                max_two_qubit_error_delta=float(args.get("max_two_qubit_error_delta", 0.01)),
            )
            mgr = DriftAwareCompilationManager(cache=SubroutineCache(), thresholds=thresholds)
            cfg_in = args.get("config") or {
                "algorithm": "simulating_quantum_hamiltonian_dynamics",
                "name": "telemetry_monitored_sub",
                "parameters": {
                    "hamiltonian": {"model": "tfim", "num_qubits": min(3, n_dev), "j_coupling": 0.9, "h_field": 0.5},
                    "evolution_time": 0.3,
                },
                "hyperparameters": {"method": "lie_trotter", "trotter_steps": 2},
            }
            _, baseline_status = mgr.compile(cfg_in, telemetry=base_snap)

            raw_dq = args.get("degraded_qubits") or {}
            dq_parsed = {int(k): v for k, v in raw_dq.items()}
            raw_dc = args.get("degraded_couplers") or {}
            dc_parsed: dict[tuple[int, int], dict[str, Any]] = {}
            for k_str, v_dict in raw_dc.items():
                parts = [int(x) for x in str(k_str).split(",")]
                dc_parsed[(parts[0], parts[1])] = v_dict

            jit = float(args.get("relative_jitter", 0.0))
            if dq_parsed or dc_parsed or jit > 0.0:
                live_snap = base_snap.with_injected_drift(
                    new_epoch_id="live_epoch",
                    degraded_qubits=dq_parsed,
                    degraded_couplers=dc_parsed,
                    relative_jitter=jit,
                )
                sub_live, live_status = mgr.compile(cfg_in, telemetry=live_snap)
                return {
                    "baseline": baseline_status,
                    "live": live_status,
                    "resources": sub_live.resource_summary(),
                }

            return {
                "baseline": baseline_status,
                "telemetry_digest": base_snap.telemetry_digest,
            }

        if name == "benchmark_native_kernel":
            from tqg.native_accel import benchmark_native_kernels

            return benchmark_native_kernels(
                stabilizer_qubits=int(args.get("stabilizer_qubits", 1000)),
                stabilizer_gates=int(args.get("stabilizer_gates", 2500)),
                equivalence_qubits=int(args.get("equivalence_qubits", 100)),
                qldpc_shots=int(args.get("qldpc_shots", 80)),
                knitting_cuts=int(args.get("knitting_cuts", 3)),
            )

        if name == "simulate_non_qubit_paradigm":
            import math
            import numpy as np
            from tqg.autograd import ParameterizedGaussianCVProgram
            from tqg.paradigms import AnalogRydbergProgram, QuditCircuit, qudit_csum_gate, qudit_fourier_gate
            from tqg.plugin_abi import WireMessageType, decode_wire_packet, encode_wire_packet, ir_to_wire_dict

            par = str(args.get("paradigm", "qudit"))
            if par == "qudit":
                dims = tuple(int(d) for d in args.get("dims", [3, 3]))
                qc_d = QuditCircuit(dims=dims)
                qc_d.append(qudit_fourier_gate(dims[0]), [0])
                if len(dims) >= 2 and dims[0] == dims[1]:
                    qc_d.append(qudit_csum_gate(dims[0]), [0, 1])
                psi_d = qc_d.simulate()
                probs_d = np.abs(psi_d) ** 2
                return {
                    "paradigm": "qudit",
                    "dims": list(dims),
                    "hilbert_dim": qc_d.hilbert_dim,
                    "nonzero_basis_probabilities": {
                        int(i): float(probs_d[i]) for i in np.flatnonzero(probs_d > 1e-10)
                    },
                }
            if par == "gaussian_cv":
                n_m = int(args.get("num_modes", 2))
                r_sq = float(args.get("squeeze_r", 0.65))
                pcv = ParameterizedGaussianCVProgram(num_modes=n_m, num_parameters=2)
                pcv.squeeze(0, r_param=0)
                if n_m >= 2:
                    pcv.beamsplitter(0, 1, theta_param=1)
                val_cv, grad_cv = pcv.value_and_grad([r_sq, 0.25 * math.pi])
                prog_cv = pcv.build_program([r_sq, 0.25 * math.pi])
                return {
                    "paradigm": "gaussian_cv",
                    "num_modes": n_m,
                    "mean_photon_numbers": [prog_cv.mean_photon_number(m) for m in range(n_m)],
                    "purity": prog_cv.purity(),
                    "total_photon_expectation": val_cv,
                    "symplectic_gradient": [float(g) for g in grad_cv],
                }
            if par == "analog_rydberg":
                dist_u = float(args.get("atom_distance_um", 3.0))
                om = float(args.get("omega_rad_us", 4.0))
                dur_u = float(args.get("duration_us", 0.6))
                ryd = AnalogRydbergProgram(
                    positions_um=[(0.0, 0.0), (dist_u, 0.0)],
                    omega_fn=lambda _t: om,
                    delta_fn=lambda _t: 0.0,
                    duration_us=dur_u,
                )
                psi_r = ryd.simulate(steps=100)
                probs_r = np.abs(psi_r) ** 2
                return {
                    "paradigm": "analog_rydberg",
                    "atom_distance_um": dist_u,
                    "probabilities": {f"{i:02b}": float(probs_r[i]) for i in range(4)},
                    "p11_doubly_excited": float(probs_r[3]),
                }
            ir_w = _resolve_mcp_ir(args, default_qubits=2, entangling_default=True)
            pkt = encode_wire_packet(WireMessageType.COMPILE_RESPONSE, {"ir": ir_to_wire_dict(ir_w)})
            dec_env = decode_wire_packet(pkt)
            return {
                "paradigm": "wire_abi",
                "packet_bytes": len(pkt),
                "msg_type": dec_env.msg_type.name,
                "crc32_verified": True,
                "num_qubits": int(dec_env.payload["ir"]["num_qubits"]),
            }

        raise ValueError(f"Unknown MCP tool '{name}'.")

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single MCP JSON-RPC 2.0 request or notification."""
        method = request.get("method", "")
        req_id = request.get("id")
        params = request.get("params") or {}

        # Notifications (no id) require no response
        if req_id is None:
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": params.get("protocolVersion", MCP_PROTOCOL_VERSION),
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                try:
                    payload = self.call_tool(tool_name, tool_args)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    }
                except Exception as tool_exc:
                    result = {
                        "content": [{"type": "text", "text": f"Error: {tool_exc}"}],
                        "isError": True,
                    }
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                res_item = self.read_resource(str(params.get("uri", "")))
                result = {"contents": [res_item]}
            elif method == "prompts/list":
                result = {"prompts": self.list_prompts()}
            elif method == "prompts/get":
                result = self.get_prompt(str(params.get("name", "")), params.get("arguments"))
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }

    def handle_jsonrpc_payload(self, payload: dict[str, Any] | list[Any]) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Process either a single JSON-RPC 2.0 object or a JSON-RPC batch array."""
        if isinstance(payload, list):
            responses = [r for item in payload if isinstance(item, dict) and (r := self.handle_jsonrpc(item)) is not None]
            return responses if responses else None
        return self.handle_jsonrpc(payload)


def build_fastmcp_app() -> Any:
    """Construct an official ``mcp.server.fastmcp.FastMCP`` application wrapping ``TQGToolServer``
    when the optional ``mcp`` Python package is installed.
    """
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

    srv = TQGToolServer()
    app = FastMCP(srv.server_name)

    for tool_spec in srv.list_tools():
        t_name = tool_spec["name"]
        t_desc = tool_spec["description"]

        def _make_handler(bound_name: str) -> Any:
            def _handler(**kwargs: Any) -> dict[str, Any]:
                return srv.call_tool(bound_name, kwargs)

            _handler.__name__ = bound_name
            _handler.__doc__ = t_desc
            return _handler

        app.tool(name=t_name, description=t_desc)(_make_handler(t_name))

    return app


def _read_mcp_message(stream: BinaryIO) -> tuple[dict[str, Any] | list[Any] | None, str]:
    """Read either a newline-delimited JSON-RPC line or a Content-Length framed message."""
    while True:
        line = stream.readline()
        if not line:
            return None, "line"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "framed"
        return json.loads(stripped.decode("utf-8")), "line"


def _write_mcp_message(stream: BinaryIO, payload: Any, framing: str) -> None:
    encoded = json.dumps(payload).encode("utf-8")
    if framing == "framed":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
) -> int:
    """Run The Quantum Garage MCP server over standard input/output."""
    server = TQGToolServer()
    inp = in_stream or sys.stdin.buffer
    out = out_stream or sys.stdout.buffer

    while True:
        msg, framing = _read_mcp_message(inp)
        if msg is None:
            break
        resp = server.handle_jsonrpc_payload(msg)
        if resp is not None:
            _write_mcp_message(out, resp, framing)
    return 0


def create_http_server(host: str = "127.0.0.1", port: int = 8765) -> Any:
    """Create a Streamable HTTP JSON-RPC 2.0 MCP ``ThreadingHTTPServer`` instance."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    tool_server = TQGToolServer()

    class _MCPHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Mcp-Session-Id")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/mcp"):
                body = json.dumps(
                    {
                        "status": "ok",
                        "name": tool_server.server_name,
                        "version": tool_server.server_version,
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "tools": len(tool_server.list_tools()),
                        "resources": len(tool_server.list_resources()),
                        "prompts": len(tool_server.list_prompts()),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/mcp", "/"):
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            resp = tool_server.handle_jsonrpc_payload(req)
            if resp is None:
                self.send_response(202)
                self._send_cors_headers()
                self.end_headers()
                return
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ThreadingHTTPServer((host, port), _MCPHTTPHandler)


def serve_http(host: str = "127.0.0.1", port: int = 8765) -> int:
    """Run The Quantum Garage MCP server over Streamable HTTP."""
    httpd = create_http_server(host=host, port=port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `tqg-mcp`."""
    import argparse

    parser = argparse.ArgumentParser(prog="tqg-mcp", description="The Quantum Garage MCP Server.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.transport == "http":
        return serve_http(host=args.host, port=args.port)
    return serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
