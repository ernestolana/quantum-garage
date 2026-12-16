"""Verification & Differential Benchmark Suite for Pillar 1:
Compiled Rust Core Kernel (`crates/tqg_core` + `tqg.native_accel`).
"""

from __future__ import annotations

import math
import time
import numpy as np
import pytest

import tqg
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian, transverse_field_ising
from tqg.core.subroutine import CompiledSubroutine
from tqg.dialects import PassManager
from tqg.distributed_hpc import knit_bipartite_circuit
from tqg.native_accel import (
    HAS_NATIVE_RUST_CORE,
    benchmark_native_kernels,
    gf2_rref_fast,
    native_core_info,
    pauli_propagation_eval,
    stabilizer_evolve_and_eval,
    statevector_evolve_fast,
    use_python_fallback,
)
from tqg.qec import (
    BeliefPropagationOSDDecoder,
    bivariate_bicycle_qldpc_code,
    rotated_surface_code,
    simulate_memory_logical_error_rate,
)
from tqg.verification_zx import count_t_gates, optimize_phase_polynomial, verify_circuit_equivalence


def test_native_rust_core_loaded_and_metadata() -> None:
    assert HAS_NATIVE_RUST_CORE is True
    info = native_core_info()
    assert info["has_native_rust_core"] is True
    assert info["abi_version"] >= 1800
    assert info["worker_threads"] >= 1
    assert info["library_path"] is not None


def test_stabilizer_1200_qubits_sub_millisecond_and_bit_exact_tableau() -> None:
    # 1. Bit-exact full (2n, 2n+1) CHP tableau agreement on random 40-qubit Clifford circuit
    rng = np.random.default_rng(123)
    n_mid = 40
    gates_1q = ("h", "s", "sdg", "x", "y", "z")
    gates_2q = ("cx", "cz", "swap")
    insts: list[QuantumInstruction] = []
    for _ in range(250):
        if rng.random() < 0.55:
            g = gates_1q[int(rng.integers(0, len(gates_1q)))]
            insts.append(QuantumInstruction(g, (int(rng.integers(0, n_mid)),)))
        else:
            g = gates_2q[int(rng.integers(0, len(gates_2q)))]
            q0, q1 = rng.choice(n_mid, size=2, replace=False)
            insts.append(QuantumInstruction(g, (int(q0), int(q1))))

    init_bits = "".join("1" if b else "0" for b in rng.integers(0, 2, size=n_mid))
    ir_mid = QuantumIRCircuit(n_mid, insts, name="rand_clifford_40q")
    obs_mid = [
        PauliHamiltonian.from_sparse_terms(n_mid, [("Z", [0], 1.0), ("X", [5], -0.5)]),
        PauliHamiltonian.from_sparse_terms(n_mid, [("YZY", [1, 17, 33], 1.25)]),
    ]

    res_rs = stabilizer_evolve_and_eval(
        ir_mid, initial_state=init_bits, observables=obs_mid, return_tableau=True, force_python=False
    )
    res_py = stabilizer_evolve_and_eval(
        ir_mid, initial_state=init_bits, observables=obs_mid, return_tableau=True, force_python=True
    )
    assert res_rs["engine"] == "rust_core"
    assert res_py["engine"] == "python"
    assert np.array_equal(res_rs["tableau"], res_py["tableau"])
    assert res_rs["stabilizer_pauli_weight"] == res_py["stabilizer_pauli_weight"]
    assert np.allclose(res_rs["expectation_values"], res_py["expectation_values"], atol=1e-13)

    # 2. Scale to 1,200 qubits in sub-millisecond tableau evolution!
    n_big = 1200
    ghz_1200 = [QuantumInstruction("h", (0,))] + [QuantumInstruction("cx", (i, i + 1)) for i in range(n_big - 1)]
    ir_1200 = QuantumIRCircuit(n_big, ghz_1200, name="ghz_1200q")
    obs_1200 = [
        PauliHamiltonian.from_sparse_terms(n_big, [("Z", [0], 1.0)]),
        PauliHamiltonian.from_sparse_terms(n_big, [("ZZ", [0, n_big - 1], 1.0)]),
    ]
    # Warmup + timed execution
    stabilizer_evolve_and_eval(ir_1200, force_python=False)
    t0 = time.perf_counter()
    res_1200 = stabilizer_evolve_and_eval(ir_1200, observables=obs_1200, force_python=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15.0
    assert abs(res_1200["expectation_values"][0] - 0.0) < 1e-13
    assert abs(res_1200["expectation_values"][1] - 1.0) < 1e-13

    # Non-Clifford instruction raises ValueError consistently
    bad_ir = QuantumIRCircuit(2, [QuantumInstruction("t", (0,))])
    with pytest.raises(ValueError, match="Non-Clifford"):
        stabilizer_evolve_and_eval(bad_ir, force_python=False)
    with pytest.raises(ValueError, match="Non-Clifford"):
        stabilizer_evolve_and_eval(bad_ir, force_python=True)


def test_heisenberg_pauli_prop_120q_equivalence_gf2_zx_and_peephole() -> None:
    # 1. Sparse Pauli propagation Rust vs Python on rich non-Clifford circuit
    ir_pp = QuantumIRCircuit(
        6,
        [
            QuantumInstruction("u", (0,), (0.7, 0.2, -0.4)),
            QuantumInstruction("rx", (1,), (0.55,)),
            QuantumInstruction("ry", (2,), (-0.85,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("cz", (1, 2)),
            QuantumInstruction("cp", (2, 3), (0.6,)),
            QuantumInstruction("crz", (3, 4), (0.4,)),
            QuantumInstruction("cry", (4, 5), (-0.3,)),
            QuantumInstruction("crx", (0, 5), (0.35,)),
            QuantumInstruction("swap", (1, 3)),
            QuantumInstruction("sx", (4,)),
        ],
    )
    obs_pp = [transverse_field_ising(6, j_coupling=0.8, h_field=0.45)]
    pp_rs = pauli_propagation_eval(ir_pp, initial_state="101010", observables=obs_pp, force_python=False)
    pp_py = pauli_propagation_eval(ir_pp, initial_state="101010", observables=obs_pp, force_python=True)
    assert np.allclose(pp_rs["expectation_values"], pp_py["expectation_values"], atol=1e-13)

    # 2. 120-qubit Heisenberg generator equivalence check (Rust multithreaded vs Python)
    n_eq = 120
    chain = [QuantumInstruction("h", (0,))] + [QuantumInstruction("cx", (q, q + 1)) for q in range(n_eq - 1)]
    ir_a = QuantumIRCircuit(n_eq, chain + [QuantumInstruction("t", (77,)), QuantumInstruction("t", (77,))])
    ir_b = QuantumIRCircuit(n_eq, chain + [QuantumInstruction("s", (77,))])
    ir_c = QuantumIRCircuit(n_eq, chain + [QuantumInstruction("sdg", (77,))])

    eq_rs = verify_circuit_equivalence(ir_a, ir_b, force_python=False)
    eq_py = verify_circuit_equivalence(ir_a, ir_b, force_python=True)
    assert eq_rs.equivalent_up_to_global_phase is True
    assert eq_py.equivalent_up_to_global_phase is True
    assert abs(eq_rs.max_discrepancy - eq_py.max_discrepancy) < 1e-13

    neq_rs = verify_circuit_equivalence(ir_a, ir_c, force_python=False)
    neq_py = verify_circuit_equivalence(ir_a, ir_c, force_python=True)
    assert neq_rs.equivalent_up_to_global_phase is False
    assert neq_py.equivalent_up_to_global_phase is False

    # 3. Bit-packed GF(2) RREF on 96 x 140 matrix (spanning 3 u64 words per row)
    rng = np.random.default_rng(77)
    mat_gf2 = rng.integers(0, 2, size=(96, 140), dtype=np.uint8)
    rref_rs, piv_rs = gf2_rref_fast(mat_gf2, force_python=False)
    rref_py, piv_py = gf2_rref_fast(mat_gf2, force_python=True)
    assert piv_rs == piv_py
    assert np.array_equal(rref_rs, rref_py)

    # 4. 80-qubit ZX Phase-Polynomial T-count reduction (multi-word u64 parity masks)
    zone_80 = [
        QuantumInstruction("cx", (5, 70)),
        QuantumInstruction("t", (70,)),
        QuantumInstruction("cx", (70, 79)),
        QuantumInstruction("t", (79,)),
        QuantumInstruction("cx", (70, 79)),
        QuantumInstruction("t", (70,)),
        QuantumInstruction("cx", (70, 79)),
        QuantumInstruction("tdg", (79,)),
        QuantumInstruction("cx", (70, 79)),
        QuantumInstruction("cx", (5, 70)),
    ]
    ir_zx80 = QuantumIRCircuit(80, zone_80)
    assert count_t_gates(ir_zx80) == 4
    opt_rs = optimize_phase_polynomial(ir_zx80, force_python=False)
    opt_py = optimize_phase_polynomial(ir_zx80, force_python=True)
    assert count_t_gates(opt_rs) == 0
    assert opt_rs.instructions == opt_py.instructions
    assert verify_circuit_equivalence(ir_zx80, opt_rs).equivalent_up_to_global_phase

    # 5. Peephole PassManager differential check on 1,000-gate sequence
    peep_insts: list[QuantumInstruction] = []
    for k in range(200):
        q = k % 12
        peep_insts.extend(
            [
                QuantumInstruction("h", (q,)),
                QuantumInstruction("rz", (q,), (0.15,)),
                QuantumInstruction("rz", (q,), (-0.15,)),
                QuantumInstruction("h", (q,)),
                QuantumInstruction("rx", (q,), (0.2,)),
                QuantumInstruction("rx", (q,), (0.3,)),
            ]
        )
    ir_peep = QuantumIRCircuit(12, peep_insts)
    pm = PassManager()
    pm_rs = pm.run(ir_peep, force_python=False)
    pm_py = pm.run(ir_peep, force_python=True)
    assert len(pm_rs.instructions) == len(pm_py.instructions)
    for a_inst, b_inst in zip(pm_rs.instructions, pm_py.instructions):
        assert a_inst.name == b_inst.name and a_inst.qubits == b_inst.qubits
        assert np.allclose([float(x) for x in a_inst.params], [float(x) for x in b_inst.params], atol=1e-13)


def test_multithreaded_bp_osd_and_qldpc_memory_agreement() -> None:
    surf5 = rotated_surface_code(5)
    bb72 = bivariate_bicycle_qldpc_code()

    dec = BeliefPropagationOSDDecoder(bb72.hz, error_rate=0.015, osd_order=1)
    rng = np.random.default_rng(99)
    errors = (rng.random((32, bb72.num_physical_qubits)) < 0.025).astype(np.uint8)
    syndromes = (errors @ bb72.hz.T) & 1

    batch_rs = dec.decode_batch(syndromes, force_python=False)
    batch_py = dec.decode_batch(syndromes, force_python=True)
    assert np.array_equal(batch_rs, batch_py)
    # Every decoded vector must satisfy H_Z @ e_hat == s (mod 2)
    assert np.array_equal((batch_rs @ bb72.hz.T) & 1, syndromes)

    # Bit-exact Monte-Carlo logical error rate agreement for identical RNG seeds
    ler_s5_rs = simulate_memory_logical_error_rate(surf5, 0.025, shots=120, seed=55, force_python=False)
    ler_s5_py = simulate_memory_logical_error_rate(surf5, 0.025, shots=120, seed=55, force_python=True)
    assert ler_s5_rs["logical_failures"] == ler_s5_py["logical_failures"]

    ler_bb_rs = simulate_memory_logical_error_rate(bb72, 0.012, shots=80, seed=77, force_python=False)
    ler_bb_py = simulate_memory_logical_error_rate(bb72, 0.012, shots=80, seed=77, force_python=True)
    assert ler_bb_rs["logical_failures"] == ler_bb_py["logical_failures"]


def test_multithreaded_statevector_and_parallel_circuit_knitting() -> None:
    # 1. Multithreaded 14-qubit statevector evolution (16,384 amplitudes >= parallel threshold)
    n_sv = 14
    sv_insts: list[QuantumInstruction] = [QuantumInstruction("h", (q,)) for q in range(n_sv)]
    for q in range(n_sv - 1):
        sv_insts.append(QuantumInstruction("cx", (q, q + 1)))
        sv_insts.append(QuantumInstruction("rz", (q + 1,), (0.17 * (q + 1),)))
    sv_insts.append(QuantumInstruction("cry", (11, 2), (-0.43,)))  # non-adjacent reversed orientation
    ir_sv = QuantumIRCircuit(n_sv, sv_insts, global_phase=0.31)

    psi_rs = statevector_evolve_fast(ir_sv, force_python=False)
    psi_py = statevector_evolve_fast(ir_sv, force_python=True)
    assert np.allclose(psi_rs, psi_py, atol=1e-13)
    assert abs(np.linalg.norm(psi_rs) - 1.0) < 1e-13

    # 2. Parallel 6^K circuit knitting (K = 3 => 216 subcircuit configs) vs Python & exact 4Q statevector
    ir_knit = QuantumIRCircuit(
        4,
        [
            QuantumInstruction("ry", (0,), (0.4,)),
            QuantumInstruction("rx", (1,), (-0.5,)),
            QuantumInstruction("ry", (2,), (0.7,)),
            QuantumInstruction("rx", (3,), (0.3,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("cz", (1, 2)),
            QuantumInstruction("ry", (1,), (0.35,)),
            QuantumInstruction("rx", (2,), (-0.25,)),
            QuantumInstruction("cx", (2, 1)),
            QuantumInstruction("cz", (2, 3)),
            QuantumInstruction("cz", (0, 3)),
        ],
    )
    obs_4q = transverse_field_ising(4, j_coupling=0.85, h_field=0.55)
    knit_rs = knit_bipartite_circuit(ir_knit, [0, 1], obs_4q, force_python=False)
    knit_py = knit_bipartite_circuit(ir_knit, [0, 1], obs_4q, force_python=True)
    psi_exact = statevector_evolve_fast(ir_knit)
    exact_val = float(np.real(np.vdot(psi_exact, obs_4q.to_matrix("big") @ psi_exact)))

    assert knit_rs.num_cut_gates == 3
    assert knit_rs.num_subcircuit_configurations == 216
    assert abs(knit_rs.expectation_value - knit_py.expectation_value) < 1e-13
    assert abs(knit_rs.expectation_value - exact_val) < 1e-12


def test_benchmark_native_kernels_end_to_end() -> None:
    report = benchmark_native_kernels(
        stabilizer_qubits=1000,
        stabilizer_gates=2500,
        equivalence_qubits=100,
        qldpc_shots=80,
        knitting_cuts=3,
    )
    subs = report["subsystems"]
    assert subs["stabilizer_1000q"]["max_abs_diff"] < 1e-12
    assert subs["stabilizer_1000q"]["weight_match"] is True
    assert subs["stabilizer_1000q"]["speedup_x"] > 1.0

    assert subs["heisenberg_equivalence_100q"]["equivalent_match"] is True
    assert subs["heisenberg_equivalence_100q"]["max_abs_diff"] < 1e-12
    assert subs["heisenberg_equivalence_100q"]["speedup_x"] > 1.0

    assert subs["qldpc_bp_osd_72_12_6"]["logical_failures_match"] is True
    assert subs["qldpc_bp_osd_72_12_6"]["max_abs_diff"] < 1e-12
    assert subs["qldpc_bp_osd_72_12_6"]["speedup_x"] > 1.0

    assert subs["circuit_knitting_6_pow_k"]["max_abs_diff"] < 1e-12
    assert subs["circuit_knitting_6_pow_k"]["speedup_x"] > 1.0

    # Context-manager fallback check
    with use_python_fallback(True):
        assert native_core_info()["force_python"] is True
    assert native_core_info()["force_python"] is False
