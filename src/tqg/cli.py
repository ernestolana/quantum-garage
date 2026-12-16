"""Command-line interface (`tqg`) for The Quantum Garage."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

import tqg
from tqg.config import TQGConfig
from tqg.languages.base import LanguageRegistry
from tqg.zoo.catalog import ZooRegistry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tqg",
        description="The Quantum Garage (TQG) — Modular Quantum Algorithm Zoo Subroutine OS.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List Quantum Algorithm Zoo entries and language plugins.")
    p_list.add_argument("--category", type=str, default=None, help="Filter by Zoo category substring.")
    p_list.add_argument("--implemented", action="store_true", help="Show only implemented subroutines.")
    p_list.add_argument("--languages", action="store_true", help="List registered quantum SDK plugins.")

    p_info = sub.add_parser("info", help="Show detailed metadata for a Quantum Algorithm Zoo entry.")
    p_info.add_argument("algorithm", type=str, help="Algorithm name or slug.")

    p_launch = sub.add_parser("launch", help="Compile and execute a declarative YAML/JSON launch config.")
    p_launch.add_argument("config_path", type=str, help="Path to YAML or JSON launch configuration.")

    p_export = sub.add_parser("export", help="Export compiled subroutine to OpenQASM 2/3, QIR, or summary JSON.")
    p_export.add_argument("config_path", type=str, help="Path to YAML or JSON launch configuration.")
    p_export.add_argument(
        "--format",
        choices=["openqasm2", "openqasm3", "qir", "resources"],
        default="openqasm2",
        help="Target export format.",
    )

    p_bench = sub.add_parser("bench", help="Run Pareto frontier benchmark across Quantum Algorithm Zoo synthesis methods.")
    p_bench.add_argument(
        "--algorithm",
        choices=[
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
            "lattice_filtering",
            "sis_infty_filtering",
            "regev_lattice_duality",
            "electrical_resistance",
            "effective_resistance",
            "span_program_resistance",
            "discrete_log",
            "elliptic_curve_dlp",
            "short_discrete_log",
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
            "adiabatic_algorithms",
            "quantum_annealing",
            "quantum_hamiltonian_descent",
            "roland_cerf_search",
            "adiabatic_pagerank",
        ],
        default="hamiltonian_simulation",
    )
    p_bench.add_argument("--model", choices=["tfim", "heisenberg", "h2"], default="h2")
    p_bench.add_argument("--qubits", type=int, default=2)
    p_bench.add_argument("--time", type=float, default=0.8)
    p_bench.add_argument("--beta", type=float, default=1.5)
    p_bench.add_argument("--json", action="store_true", help="Emit raw JSON instead of Markdown table.")

    p_wf = sub.add_parser("workflow", help="Execute a declarative multi-subroutine YAML DAG workflow.")
    p_wf.add_argument("workflow_path", type=str, help="Path to workflow YAML file.")

    p_mcp = sub.add_parser("mcp", help="Start The Quantum Garage Model Context Protocol (MCP) server.")
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_mcp.add_argument("--host", type=str, default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8765)

    p_ver = sub.add_parser("verify", help="Optimize ZX phase polynomials / PassManager and verify circuit equivalence.")
    p_ver.add_argument("--qasm", type=str, default=None, help="OpenQASM 2.0/3.0 string or file path.")
    p_ver.add_argument("--qubits", type=int, default=12, help="Default circuit qubit count when --qasm is omitted.")
    p_ver.add_argument("--no-zx", action="store_true", help="Skip ZX phase-polynomial T-count optimization.")

    p_qec = sub.add_parser("qec", help="Construct CSS/qLDPC codes, run BP-OSD decoding, and schedule lattice surgery.")
    p_qec.add_argument("--code", choices=["steane_color", "rotated_surface", "bivariate_bicycle_qldpc"], default="bivariate_bicycle_qldpc")
    p_qec.add_argument("--distance", type=int, default=5)
    p_qec.add_argument("--error-rate", type=float, default=0.01)
    p_qec.add_argument("--shots", type=int, default=80)

    p_mq = sub.add_parser("multi-qpu", help="Run multi-QPU quasi-probability gate knitting or ebit gate teleportation.")
    p_mq.add_argument("--mode", choices=["knit", "teleport", "both"], default="both")
    p_mq.add_argument("--qubits", type=int, default=4)

    p_kr = sub.add_parser("krylov", help="Run hybrid HPC-Quantum Krylov subspace diagonalization.")
    p_kr.add_argument("--model", choices=["tfim", "heisenberg", "h2"], default="heisenberg")
    p_kr.add_argument("--qubits", type=int, default=3)
    p_kr.add_argument("--krylov-dim", type=int, default=6)
    p_kr.add_argument("--dt", type=float, default=0.4)

    p_ag = sub.add_parser("autograd", help="Differentiate and optimize variational subroutines via Adjoint/Param-Shift & QNG/Adam.")
    p_ag.add_argument("--model", choices=["h2", "tfim", "heisenberg"], default="h2")
    p_ag.add_argument("--qubits", type=int, default=2)
    p_ag.add_argument("--method", choices=["adjoint", "parameter_shift", "spsa"], default="adjoint")
    p_ag.add_argument("--optimize", action="store_true", help="Run variational optimization loop.")
    p_ag.add_argument("--optimizer", choices=["qng", "adam", "gd"], default="qng")
    p_ag.add_argument("--iters", type=int, default=25)

    p_pu = sub.add_parser("pulse", help="Compile circuits to physical pulse schedules (OpenQASM 3 defcal) or run GRAPE synthesis.")
    p_pu.add_argument("--action", choices=["compile_schedule", "synthesize_grape", "both"], default="both")
    p_pu.add_argument(
        "--modality",
        choices=["superconducting_transmon", "superconducting_tunable_coupler", "trapped_ion", "neutral_atom"],
        default="superconducting_transmon",
    )
    p_pu.add_argument("--gate", choices=["sqrt_iswap", "iswap", "cz", "sx", "h"], default="sqrt_iswap")

    p_tel = sub.add_parser("telemetry", help="Monitor hardware calibration drift, select noise-aware layouts, and recompile.")
    p_tel.add_argument("--device", type=str, default="ibm_eagle_patch")
    p_tel.add_argument("--qubits", type=int, default=8)
    p_tel.add_argument("--degrade-qubit", type=int, default=None)
    p_tel.add_argument("--t1-us", type=float, default=12.0)
    p_tel.add_argument("--jitter", type=float, default=0.0)

    p_ab = sub.add_parser("accel-bench", help="Benchmark compiled Rust core kernel (`tqg_core`) vs. pure Python.")
    p_ab.add_argument("--stabilizer-qubits", type=int, default=1000)
    p_ab.add_argument("--equivalence-qubits", type=int, default=100)
    p_ab.add_argument("--qldpc-shots", type=int, default=60)
    p_ab.add_argument("--knitting-cuts", type=int, default=3)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        if args.languages:
            avail = set(LanguageRegistry.available_languages())
            for lang in LanguageRegistry.registered_languages():
                status = "INSTALLED" if lang in avail else "plugin-ready (SDK not installed)"
                print(f"  - {lang:<12} [{status}]")
            return 0

        entries = ZooRegistry.list_entries(category=args.category, implemented_only=args.implemented)
        print(f"Quantum Algorithm Zoo Catalog ({len(entries)} entries):")
        for e in entries:
            status = f"ACTIVE: {', '.join(e.implemented_languages)}" if e.implemented_languages else "CATALOGED"
            print(f"  [{status:<30}] {e.slug:<48} | {e.category} ({e.speedup})")
        return 0

    if args.command == "info":
        entry = ZooRegistry.get_entry(args.algorithm)
        print(f"Title      : {entry.title}")
        print(f"Slug       : {entry.slug}")
        print(f"Category   : {entry.category}")
        print(f"Speedup    : {entry.speedup}")
        print(f"Namespace  : {entry.module_namespace}")
        print(f"Languages  : {', '.join(entry.implemented_languages) if entry.implemented_languages else 'Planned'}")
        print(f"Summary    : {entry.summary}")
        if entry.key_references:
            print("References :")
            for r in entry.key_references:
                print(f"  - {r}")
        return 0

    if args.command == "launch":
        cfg = TQGConfig.from_json(args.config_path) if args.config_path.endswith(".json") else TQGConfig.from_yaml(args.config_path)
        res = tqg.run(cfg)
        summary = {
            "subroutine": res.subroutine_name,
            "algorithm": res.algorithm,
            "executed_language": res.executed_language,
            "mode": res.mode,
            "fidelity_vs_exact": res.fidelity_vs_exact,
            "l2_error_vs_exact": res.l2_error_vs_exact,
            "post_selection_probability": res.post_selection_probability,
            "expectation_values": res.expectation_values,
            "counts": res.counts,
            "resources": res.resources,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "export":
        compiled = tqg.compile_subroutine(args.config_path)
        if args.format == "resources":
            print(json.dumps(compiled.resource_summary(), indent=2))
        else:
            print(compiled.to_language(args.format))
        return 0

    if args.command == "bench":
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
            run_adiabatic_algorithms_benchmark,
            run_structured_lattices_benchmark,
            run_weight_enumerators_benchmark,
            run_zeta_functions_benchmark,
        )

        spec: dict[str, object] = (
            {"model": "h2", "representation": "2qubit"}
            if args.model == "h2"
            else {"model": args.model, "num_qubits": args.qubits}
        )
        if args.algorithm == "eigenstate_preparation":
            pts = run_eigen_thermal_benchmark(spec, state_type="ground_state", beta=args.beta)
        elif args.algorithm == "thermal_state_preparation":
            pts = run_eigen_thermal_benchmark(spec, state_type="thermal", beta=args.beta)
        elif args.algorithm in ("quantum_chaos", "otoc"):
            pts = run_quantum_chaos_benchmark(spec, evolution_time=args.time, correlation_type="otoc")
        elif args.algorithm == "loschmidt_echo":
            pts = run_quantum_chaos_benchmark(spec, evolution_time=args.time, correlation_type="loschmidt_echo")
        elif args.algorithm in ("knot_invariants", "jones_polynomial"):
            pts = run_knot_invariants_benchmark("figure_eight", closure="plat")
        elif args.algorithm == "khovanov_homology":
            pts = run_knot_invariants_benchmark("trefoil", invariant_type="khovanov_homology")
        elif args.algorithm in ("three_manifold_invariants", "turaev_viro"):
            pts = run_three_manifold_benchmark("genus2_lickorish", presentation="heegaard", invariant_type="turaev_viro")
        elif args.algorithm == "wrt_invariant":
            pts = run_three_manifold_benchmark("lens_3_1", presentation="surgery", invariant_type="wrt")
        elif args.algorithm in ("partition_functions", "ising_partition_function"):
            pts = run_partition_functions_benchmark("k4_spin_glass", beta=0.65j)
        elif args.algorithm == "quantum_partition_function":
            pts = run_partition_functions_benchmark(spec, model_type="quantum_gibbs", beta=args.beta)
        elif args.algorithm in ("weight_enumerators", "qwgt"):
            pts = run_weight_enumerators_benchmark("knill_laflamme_bqp_4")
        elif args.algorithm == "shor_laflamme_enumerator":
            pts = run_weight_enumerators_benchmark("ghz_3", enumerator_type="shor_laflamme")
        elif args.algorithm in ("matrix_powers", "matrix_power_element"):
            pts = run_matrix_powers_benchmark("janzing_wocjan_ternary_4", power=3, problem_type="diagonal_element")
        elif args.algorithm == "matrix_power_trace":
            pts = run_matrix_powers_benchmark("k4_complete_4", power=3, problem_type="normalized_trace")
        elif args.algorithm in ("string_rewriting", "thue_system"):
            pts = run_string_rewriting_benchmark("janzing_wocjan_bqp_4", steps=3, problem_type="path_difference")
        elif args.algorithm == "semi_thue":
            pts = run_string_rewriting_benchmark("semi_thue_directed_4", steps=3, problem_type="directed_derivation")
        elif args.algorithm in ("probabilistic_sampling", "iqp_sampling"):
            pts = run_probabilistic_sampling_benchmark("shepherd_bremner_qr_5")
        elif args.algorithm == "boson_sampling":
            pts = run_probabilistic_sampling_benchmark("boson_qft_4m_3p")
        elif args.algorithm == "log_concave_sampling":
            pts = run_probabilistic_sampling_benchmark("log_concave_separable_2d")
        elif args.algorithm in ("zeta_functions", "hasse_weil_zeta"):
            pts = run_zeta_functions_benchmark("elliptic_f7_fermat_cubic")
        elif args.algorithm == "kedlaya_zeta":
            pts = run_zeta_functions_benchmark("hyperelliptic_g2_f3")
        elif args.algorithm == "riemann_zeta":
            pts = run_zeta_functions_benchmark("riemann_critical_first_zero")
        elif args.algorithm == "group_representations":
            pts = run_group_representations_benchmark("s3_standard_2_1")
        elif args.algorithm == "kronecker_coefficients":
            pts = run_group_representations_benchmark("kronecker_s3_21_21_21")
        elif args.algorithm == "schur_transform":
            pts = run_group_representations_benchmark("su2_mixed_doublet_2_1")
        elif args.algorithm == "lattice_filtering":
            pts = run_lattice_filtering_benchmark("clz_slwe_uniform_q5_b1")
        elif args.algorithm == "sis_infty_filtering":
            pts = run_lattice_filtering_benchmark("clz_sis_binary_f3_m2")
        elif args.algorithm == "regev_lattice_duality":
            pts = run_lattice_filtering_benchmark("aharonov_tashma_bdd_2d_q4")
        elif args.algorithm in ("electrical_resistance", "effective_resistance"):
            pts = run_electrical_resistance_benchmark("wheatstone_bridge_unbalanced")
        elif args.algorithm == "span_program_resistance":
            pts = run_electrical_resistance_benchmark("resistor_cube_q3_body")
        elif args.algorithm == "discrete_log":
            pts = run_discrete_log_benchmark("shor_mod7_primitive")
        elif args.algorithm == "elliptic_curve_dlp":
            pts = run_discrete_log_benchmark("ec_f7_weierstrass_ord6")
        elif args.algorithm == "short_discrete_log":
            pts = run_discrete_log_benchmark("ekera_short_mod23_m3")
        elif args.algorithm == "factoring":
            pts = run_factoring_benchmark("shor_15_canonical")
        elif args.algorithm == "rsa_semiprime":
            pts = run_factoring_benchmark("ekera_hastad_33")
        elif args.algorithm == "safe_semiprime":
            pts = run_factoring_benchmark("grosshans_safe_77")
        elif args.algorithm in ("pells_equation", "pell_s_equation"):
            pts = run_pells_equation_benchmark("pell_d2_silver_ratio")
        elif args.algorithm == "negative_pell":
            pts = run_pells_equation_benchmark("pell_d13_narayana_odd")
        elif args.algorithm == "principal_ideal_pell":
            pts = run_pells_equation_benchmark("pip_buchmann_williams_d13")
        elif args.algorithm == "principal_ideal":
            pts = run_principal_ideal_benchmark("pip_d13_principal_gen")
        elif args.algorithm == "arbitrary_degree_pip":
            pts = run_principal_ideal_benchmark("biasse_song_cubic_q_cbrt2")
        elif args.algorithm == "cyclotomic_short_pip":
            pts = run_principal_ideal_benchmark("cyclotomic_q_zeta8_short_pip")
        elif args.algorithm == "unit_group":
            pts = run_unit_group_benchmark("unit_q_sqrt13_maximal_order")
        elif args.algorithm == "cubic_unit_group":
            pts = run_unit_group_benchmark("cubic_real_shanks_disc49")
        elif args.algorithm == "arbitrary_degree_unit_group":
            pts = run_unit_group_benchmark("biquadratic_q_sqrt2_sqrt3")
        elif args.algorithm == "cyclotomic_unit_group":
            pts = run_unit_group_benchmark("cyclotomic_q_zeta7")
        elif args.algorithm == "class_group":
            pts = run_class_group_benchmark("iq_disc_neg23_h3")
        elif args.algorithm == "noncyclic_class_group":
            pts = run_class_group_benchmark("iq_disc_neg84_z2xz2")
        elif args.algorithm == "cubic_class_group":
            pts = run_class_group_benchmark("cubic_q_cbrt7_h3")
        elif args.algorithm == "cyclotomic_class_group":
            pts = run_class_group_benchmark("cyclotomic_q_zeta23_h3")
        elif args.algorithm == "gauss_sums":
            pts = run_gauss_sums_benchmark("f5_quartic_primitive")
        elif args.algorithm == "finite_ring_gauss_sum":
            pts = run_gauss_sums_benchmark("ring_z8_primitive_even")
        elif args.algorithm == "extension_field_gauss_sum":
            pts = run_gauss_sums_benchmark("gf8_extension_septic")
        elif args.algorithm == "modular_factorial_jacobi_sum":
            pts = run_gauss_sums_benchmark("tal_factorial_p13_d3")
        elif args.algorithm in ("structured_lattices", "cyclotomic_short_generator"):
            pts = run_structured_lattices_benchmark("cyc_m8_short_generator")
        elif args.algorithm == "cyclotomic_ideal_svp":
            pts = run_structured_lattices_benchmark("cyc_m12_composite_conductor_svp")
        elif args.algorithm == "number_field_phs_ideal_svp":
            pts = run_structured_lattices_benchmark("rq_d13_twisted_phs_svp")
        elif args.algorithm == "module_lattice_svp":
            pts = run_structured_lattices_benchmark("module_rank2_zi_svp")
        elif args.algorithm in ("linear_systems", "hhl"):
            pts = run_linear_systems_benchmark("hhl_dyadic_spd_4")
        elif args.algorithm == "moore_penrose_pseudoinverse":
            pts = run_linear_systems_benchmark("overdetermined_least_squares_4x2")
        elif args.algorithm == "preconditioned_spai_scattering":
            pts = run_linear_systems_benchmark("clader_ill_conditioned_spai_4")
        elif args.algorithm in ("linear_differential_equations", "solving_linear_differential_equations"):
            pts = run_linear_differential_equations_benchmark("inhomogeneous_damped_spiral_4")
        elif args.algorithm == "coupled_harmonic_oscillators":
            pts = run_linear_differential_equations_benchmark("babbush_expander_oscillators_4")
        elif args.algorithm == "hyperbolic_wave_equation":
            pts = run_linear_differential_equations_benchmark("costa_wave_1d_dirichlet_4")
        elif args.algorithm in ("nonlinear_differential_equations", "solving_nonlinear_differential_equations", "carleman_linearization"):
            pts = run_nonlinear_differential_equations_benchmark("carleman_dissipative_quadratic_2")
        elif args.algorithm == "nonlinear_schrodinger_ode":
            pts = run_nonlinear_differential_equations_benchmark("gross_pitaevskii_nlse_2")
        elif args.algorithm == "vlasov_equation":
            pts = run_nonlinear_differential_equations_benchmark("vlasov_landau_hermite_4")
        elif args.algorithm in ("spectral_sums", "estimating_determinants_and_other_spectral_sums", "log_determinant"):
            pts = run_spectral_sums_benchmark("glm_dyadic_spd_4")
        elif args.algorithm == "von_neumann_entropy":
            pts = run_spectral_sums_benchmark("von_neumann_gibbs_density_4")
        elif args.algorithm == "spanning_tree_log_count":
            pts = run_spectral_sums_benchmark("kirchhoff_cube_q3_spanning_trees_8")
        elif args.algorithm in ("decoded_quantum_interferometry", "optimization_by_decoded_quantum_interferometry"):
            pts = run_decoded_quantum_interferometry_benchmark("max_xorsat_parity_4x3")
        elif args.algorithm == "optimal_polynomial_intersection":
            pts = run_decoded_quantum_interferometry_benchmark("reed_solomon_opi_f3_3x2")
        elif args.algorithm == "hamiltonian_dqi_gibbs":
            pts = run_decoded_quantum_interferometry_benchmark("hamiltonian_dqi_tfim_3")
        elif args.algorithm in ("quantum_approximate_optimization", "qaoa"):
            pts = run_quantum_approximate_optimization_benchmark("ring_of_disagreements_c4")
        elif args.algorithm == "labs_qaoa":
            pts = run_quantum_approximate_optimization_benchmark("labs_barker_n4")
        elif args.algorithm == "max_e3lin2_qaoa":
            pts = run_quantum_approximate_optimization_benchmark("fgg_max_e3lin2_bounded_4v_4c")
        elif args.algorithm == "ksat_qaoa":
            pts = run_quantum_approximate_optimization_benchmark("boulebnane_3sat_planted_4v_6c")
        elif args.algorithm in ("adiabatic_algorithms", "quantum_annealing"):
            pts = run_adiabatic_algorithms_benchmark("elgart_hagedorn_gapped_2q")
        elif args.algorithm == "quantum_hamiltonian_descent":
            pts = run_adiabatic_algorithms_benchmark("leng_wu_qhd_nonconvex_double_well_4q")
        elif args.algorithm == "roland_cerf_search":
            pts = run_adiabatic_algorithms_benchmark("roland_cerf_search_4q_target1011")
        elif args.algorithm == "adiabatic_pagerank":
            pts = run_adiabatic_algorithms_benchmark("garnerone_pagerank_directed_4node")
        else:
            pts = run_pareto_benchmark(spec, evolution_time=args.time)
        if args.json:
            print(json.dumps([p.to_dict() for p in pts], indent=2))
        else:
            print(format_benchmark_markdown(pts))
        return 0

    if args.command == "workflow":
        from tqg.workflows import SubroutineDAG

        dag = SubroutineDAG.from_yaml(args.workflow_path)
        res = dag.run()
        print(
            json.dumps(
                {
                    "workflow": res.subroutine_name,
                    "executed_language": res.executed_language,
                    "resources": res.resources,
                    "expectation_values": res.expectation_values,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "mcp":
        from tqg.mcp_server import serve_http, serve_stdio

        if args.transport == "http":
            return serve_http(host=args.host, port=args.port)
        return serve_stdio()

    if args.command in ("verify", "qec", "multi-qpu", "krylov", "autograd", "pulse", "telemetry", "accel-bench"):
        from pathlib import Path
        from tqg.mcp_server import TQGToolServer

        srv = TQGToolServer()
        if args.command == "verify":
            qasm_txt = None
            if args.qasm:
                qp = Path(args.qasm)
                qasm_txt = qp.read_text(encoding="utf-8") if qp.exists() else args.qasm
            out = srv.call_tool(
                "optimize_and_verify_circuit",
                {"qasm": qasm_txt, "num_qubits": args.qubits, "apply_zx_phase_poly": not args.no_zx},
            )
        elif args.command == "qec":
            out = srv.call_tool(
                "compile_qec_and_decode",
                {
                    "code_family": args.code,
                    "distance": args.distance,
                    "phys_error_rate": args.error_rate,
                    "shots": args.shots,
                },
            )
        elif args.command == "multi-qpu":
            out = srv.call_tool(
                "knit_or_teleport_multi_qpu",
                {"mode": args.mode, "num_qubits": args.qubits},
            )
        elif args.command == "krylov":
            h_spec = {"model": "h2", "representation": "2qubit"} if args.model == "h2" else {"model": args.model, "num_qubits": args.qubits}
            out = srv.call_tool(
                "run_quantum_krylov",
                {"hamiltonian": h_spec, "krylov_dim": args.krylov_dim, "dt": args.dt},
            )
        elif args.command == "autograd":
            h_spec = {"model": "h2", "representation": "2qubit"} if args.model == "h2" else {"model": args.model, "num_qubits": args.qubits}
            out = srv.call_tool(
                "differentiate_and_optimize_subroutine",
                {
                    "hamiltonian": h_spec,
                    "diff_method": args.method,
                    "optimize": args.optimize,
                    "optimizer": args.optimizer,
                    "max_iters": args.iters,
                },
            )
        elif args.command == "pulse":
            out = srv.call_tool(
                "compile_and_synthesize_pulses",
                {"action": args.action, "modality": args.modality, "grape_target_gate": args.gate},
            )
        elif args.command == "telemetry":
            dq = {str(args.degrade_qubit): {"t1_us": args.t1_us, "t2_us": 0.75 * args.t1_us}} if args.degrade_qubit is not None else None
            out = srv.call_tool(
                "monitor_telemetry_and_recompile",
                {
                    "device_name": args.device,
                    "num_device_qubits": args.qubits,
                    "degraded_qubits": dq,
                    "relative_jitter": args.jitter,
                },
            )
        else:
            out = srv.call_tool(
                "benchmark_native_kernel",
                {
                    "stabilizer_qubits": args.stabilizer_qubits,
                    "equivalence_qubits": args.equivalence_qubits,
                    "qldpc_shots": args.qldpc_shots,
                    "knitting_cuts": args.knitting_cuts,
                },
            )
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
