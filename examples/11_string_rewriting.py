"""Example 11: String Rewriting (PromiseBQP Path Differences, Semi-Thue Clocks, Random Walks & CFGs).

Demonstrates TQG's ninth Quantum Algorithm Zoo reference implementation (`string_rewriting`)
across:
1. Janzing & Wocjan's PromiseBQP-Complete Derivation-Path Difference Delta(m) = N_m(s -> t) - N_m(s -> t')
   via Single-Ancilla Chebyshev-GQSP/QSVT Walks & Zero-Toffoli Three-String Interferometers [Zoo #59]
2. Uncontrolled Janzing-Wocjan QPE simultaneously decoding the full trajectory {Delta(0), ..., Delta(m)}
   [Janzing & Wocjan (2010), Zoo #59, arXiv:0705.1180]
3. Directed Irreversible Semi-Thue Grammars via Ballistic Feynman-Clock Hermitian Dilations
4. Context-Free Grammar (CFG) / Pushdown Automaton Derivation Counting with Exact CYK Verification
   & Character-Purified DQC1 Closed-Loop Traces on Ternary Cursor Alphabets (|Sigma| = 3)
"""

from __future__ import annotations

import tqg


def main() -> None:
    # 1. PromiseBQP-Complete Janzing-Wocjan Path Difference Delta(3) = N_3(0100->0101) - N_3(0100->1111) = +14 [Zoo #59]
    jw_pos = tqg.estimate_rewriting_path_difference(
        "janzing_wocjan_bqp_4",
        steps=3,
        method="chebyshev_qsvt_rewriting",
    )
    print(
        f"1. PromiseBQP Path Difference Delta(3) [Chebyshev-GQSP]: "
        f"est={jw_pos.diagnostics['estimated_rewriting_real']:.4f} "
        f"(exact={jw_pos.diagnostics['exact_target_real']:.4f}, "
        f"sign={jw_pos.diagnostics['estimated_delta_sign']}, "
        f"gap_promise={jw_pos.diagnostics['satisfies_janzing_wocjan_gap_promise']})"
    )

    # 2. Janzing-Wocjan Uncontrolled QPE decoding full trajectory Delta(0..3) in one circuit [Zoo #59]
    jw_qpe = tqg.estimate_string_rewriting(
        "janzing_wocjan_bqp_4",
        steps=3,
        method="janzing_wocjan_qpe",
        qpe_ancillas=6,
    )
    traj = [round(v, 2) for v in jw_qpe.diagnostics["estimated_delta_trajectory"]]
    print(
        f"2. Janzing-Wocjan QPE Trajectory Delta(0..3): {traj} "
        f"(exact={jw_qpe.diagnostics['delta_trajectory_real']})"
    )

    # 3. Directed Semi-Thue Normalizing Grammar via Ballistic Feynman-Clock Hermitian Dilation
    semi_res = tqg.estimate_string_rewriting(
        "semi_thue_directed_4",
        steps=3,
        problem_type="directed_derivation",
        method="jordan_wielandt_semi_thue",
    )
    print(
        f"3. Directed Semi-Thue Ballistic Feynman Clock N_3(1100 -> 0101): "
        f"est={semi_res.diagnostics['estimated_rewriting_real']:.4f} "
        f"(exact={semi_res.diagnostics['exact_target_real']:.4f}, "
        f"clock_qubits={semi_res.diagnostics['feynman_clock_qubits']})"
    )

    # 4. Context-Free Grammar / Pushdown Automaton Catalan Derivation Difference + Ternary DQC1 Trace
    cfg_res = tqg.estimate_string_rewriting("cfg_catalan_ambiguous", method="cfg_pda_configuration_walk")
    dqc1_res = tqg.estimate_string_rewriting(
        "janzing_wocjan_cursor_ternary_3",
        steps=2,
        problem_type="closed_loop_trace",
        method="dqc1_closed_derivation_trace",
    )
    print(
        f"4. CFG Catalan Parse-Tree Diff: est={cfg_res.diagnostics['estimated_rewriting_real']:.4f} "
        f"(CYK_exact={cfg_res.diagnostics['derivation_difference']}); "
        f"Ternary |Sigma|=3 DQC1 Loop Trace: est={dqc1_res.diagnostics['estimated_closed_loop_total_count']:.4f} "
        f"(exact={dqc1_res.diagnostics['exact_closed_loop_total_count']:.4f})"
    )


if __name__ == "__main__":
    main()
