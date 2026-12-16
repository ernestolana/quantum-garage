"""End-to-end showcase of *Electrical Resistance* (`electrical_resistance`) across
Qiskit, Cirq, PennyLane, and Qrisp:
1. Iconic 3D Unit Resistor Cube Q_3 (5/6, 3/4, 7/12 Ohm) via Zero-Toffoli Walsh–Hadamard Fourier Circuit
2. Unbalanced & Balanced Wheatstone Bridges: Wang [210] Quantum Walk, QSVT Signed Bridge Current & Foster's Theorem
3. Ito & Jeffery [280] Weighted Adjacency-Oracle Span Program & Disconnected st-Connectivity Certification
4. High-Scale Analytical Hypercube (N = 2^30 = 1.07B vertices) & Fault-Tolerant QRE (N = 1,048,576)
"""

from __future__ import annotations

import tqg


def main() -> None:
    print("=== 1. 3D Unit Resistor Cube Q_3 via Walsh-Hadamard Fourier Circuit ===")
    for net_name, label in (
        ("resistor_cube_q3_edge", "Adjacent edge (7/12)"),
        ("resistor_cube_q3_face", "Face diagonal (3/4)"),
        ("resistor_cube_q3_body", "Body diagonal (5/6)"),
    ):
        res = tqg.estimate_effective_resistance(net_name, method="cayley_hypercube_fourier_circuit")
        print(
            f"  {label:<22}: R_est = {res.diagnostics['estimated_effective_resistance']:.8f} Ohm "
            f"(exact = {res.diagnostics['exact_effective_resistance']:.8f} Ohm)"
        )

    print("\n=== 2. Wheatstone Bridge: Wang [210] Quantum Walk, Signed Bridge Current & Foster Trace ===")
    ana_wb = tqg.analyze_electrical_resistance("wheatstone_bridge_unbalanced")
    print(
        f"  Exact R_03 = {ana_wb['effective_resistance']:.8f} Ohm (170/71), "
        f"Foster sum = {ana_wb['foster_leverage_sum']:.4f}, "
        f"Thomson/Dirichlet/MatrixTree = "
        f"{ana_wb['thomson_principle_verified']}/{ana_wb['dirichlet_principle_verified']}/{ana_wb['matrix_tree_theorem_verified']}"
    )
    r_walk = tqg.estimate_effective_resistance(
        "wheatstone_bridge_unbalanced", method="wang_quantum_walk_kernel", walk_qpe_bits=5
    )
    r_curr = tqg.estimate_edge_current(
        "wheatstone_bridge_unbalanced", probe_edge=(1, 2), method="qsvt_laplacian_resolvent"
    )
    print(
        f"  Wang Quantum Walk R_03 = {r_walk.diagnostics['estimated_effective_resistance']:.6f} Ohm | "
        f"Signed bridge current i_(1->2) = {r_curr.diagnostics['estimated_probe_current']:.6f} A "
        f"(exact = {r_curr.diagnostics['exact_probe_current']:.6f} A)"
    )

    print("\n=== 3. Ito & Jeffery [280] Adjacency Span Program & Disconnected Certification ===")
    r_sp_conn = tqg.estimate_effective_resistance(
        "series_parallel_diamond_4", method="ito_jeffery_span_program", span_qpe_bits=5
    )
    r_sp_disc = tqg.estimate_electrical_resistance(
        "disconnected_two_components_4", method="ito_jeffery_span_program", span_qpe_bits=4
    )
    print(
        f"  Diamond R_03 = {r_sp_conn.diagnostics['estimated_effective_resistance']:.6f} Ohm "
        f"(st_connected={r_sp_conn.diagnostics['estimated_st_connected']}) | "
        f"Disconnected st_connected={r_sp_disc.diagnostics['estimated_st_connected']}"
    )

    print("\n=== 4. Hypercube Q_30 (N = 1,073,741,824 vertices) & Fault-Tolerant QRE ===")
    ana_q30 = tqg.analyze_electrical_resistance("hypercube_q30")
    qre_m1 = tqg.estimate_electrical_resistance_resources(
        "hypercube_q20", method="wang_quantum_walk_kernel", error_budget=1e-4
    )
    print(
        f"  Q_30 exact R_antipodal = {ana_q30['effective_resistance']:.10f} Ohm | "
        f"Q_20 Walk QRE: logical_qubits={qre_m1.total_logical_qubits}, "
        f"surface_code_d={qre_m1.surface_code_distance}, physical_qubits={qre_m1.physical_qubits_est:,}"
    )


if __name__ == "__main__":
    main()
