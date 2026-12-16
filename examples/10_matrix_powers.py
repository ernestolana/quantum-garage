"""Example 10: Matrix Powers across PromiseBQP Sparse Matrices, Chebyshev-QSVT, Random Walks & DQC1 Traces.

Demonstrates:
1. Janzing & Wocjan [Zoo #60] PromiseBQP-complete ternary {-1, 0, 1} diagonal & off-diagonal matrix powers
   via Single-Ancilla Chebyshev-GQSP/QSVT, Control-Free PREP Pauli LCU, and Unwrapped QPE.
2. Feynman-Kitaev circuit-clock reduction <11,1| A_clock^3 |00,0> = <1| H Z H |0> = 1.0.
3. Quadratic O(sqrt(m log(1/eps))) Chebyshev degree truncation on high matrix powers (m = 16 at d = 6).
4. Cade & Montanaro DQC1 normalized trace Tr(A^3)/N for graph triangle counting on non-power-of-2 N=6 prism.
5. High-scale Krawtchouk hypercube walk analysis at N = 2^500 vertices & Fault-Tolerant Surface-Code QRE.
"""

from __future__ import annotations

import numpy as np
import tqg


def main() -> None:
    # 1. Janzing & Wocjan [Zoo #60] ternary {-1, 0, 1} matrix power (A^3)_{0,0} = +6 and (A^3)_{2,2} = -4
    r_pos = tqg.estimate_matrix_power_element("janzing_wocjan_ternary_4", power=3, row_index=0)
    r_neg = tqg.estimate_matrix_power_element(
        "janzing_wocjan_ternary_4", power=3, row_index=2, target_language="cirq"
    )
    print(
        f"[Janzing-Wocjan BQP] (A^3)_00={r_pos.diagnostics['estimated_power_real']:.6f} "
        f"(exact={r_pos.diagnostics['exact_target_real']:.1f}), "
        f"(A^3)_22={r_neg.diagnostics['estimated_power_real']:.6f} "
        f"(sign={r_neg.diagnostics['estimated_power_sign']})"
    )

    # 2. Feynman-Kitaev 3-gate circuit-clock off-diagonal amplitude <11,1 | A_clock^3 | 00,0> = 1.0
    r_clk = tqg.estimate_matrix_power_element("feynman_clock_8", power=3, row_index="111", col_index="000")
    print(f"[Feynman-Kitaev Clock] <111|A^3|000>={r_clk.diagnostics['estimated_power_real']:.6f}")

    # 3. Quadratic O(sqrt(m)) Chebyshev-GQSP truncation: m = 16 approximated by degree d = 8 < 16!
    r_trunc = tqg.estimate_matrix_power_element(
        "hypercube_walk_3d", power=16, row_index=0, method="chebyshev_qsvt_walk", chebyshev_degree=8
    )
    err_trunc = abs(r_trunc.diagnostics["estimated_power_real"] - r_trunc.diagnostics["exact_target_real"])
    print(
        f"[Chebyshev O(sqrt(m))] m=16, deg=8 -> est={r_trunc.diagnostics['estimated_power_real']:.6f}, "
        f"abs_err={err_trunc:.2e}"
    )

    # 4. DQC1 triangle counting on N=6 triangular prism (padded cleanly to 8x8): Tr(A^3) = 6 * 2 = 12
    r_tri = tqg.estimate_matrix_power_trace("triangle_prism_6", power=3)
    triangles = int(round(r_tri.diagnostics["estimated_unnormalized_trace_real"] / 6.0))
    print(f"[DQC1 Schatten Trace] prism N=6 Tr(A^3)={r_tri.diagnostics['estimated_unnormalized_trace_real']:.4f}, triangles={triangles}")

    # 5. Analytical N = 2^500 hypercube walk & Fault-Tolerant QRE
    ana_500 = tqg.analyze_matrix_powers("hypercube_walk_500d", power=6)
    qre_500 = tqg.estimate_matrix_powers_resources("hypercube_walk_500d", power=100, error_budget=1e-6)
    assert np.isclose(r_pos.diagnostics["estimated_power_real"], 6.0, atol=1e-3)
    assert triangles == 2
    print(
        f"[Scale N=2^500] (P^6)_00={ana_500['diagonal_element_ii']['real']:.6e}, "
        f"logical_qubits={qre_500.total_logical_qubits}, physical_qubits={qre_500.physical_qubits_est}"
    )


if __name__ == "__main__":
    main()
