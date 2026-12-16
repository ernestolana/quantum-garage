"""Comprehensive verification suite for TQG v0.4.0 Architectural Frontiers 1–6:
1. Multi-Level Compiler Dialect Stack, PassManager & Dynamic Control-Flow Runtime (`tqg.dialects`).
2. Heterogeneous Qudits ($d \\ge 2$), Continuous-Variable Photonics & Analog Rydberg (`tqg.paradigms`).
3. Native QEC (Steane Color, Rotated Surface, $[[72,12,6]]$ Bivariate Bicycle qLDPC), BP-OSD & Lattice Surgery (`tqg.qec`).
4. Language-Neutral Foreign Plugin Binary/JSON Wire ABI (`TQGWireEnvelope` + live subprocess IPC) (`tqg.plugin_abi`).
5. Multi-QPU Quasi-Probability Gate Knitting, Distributed Gate Teleportation & Quantum Krylov (`tqg.distributed_hpc`).
6. ZX Phase-Polynomial T-Count Optimization & 100-Qubit Heisenberg Equivalence Checking (`tqg.verification_zx`).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import pytest

import tqg
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.dialects import (
    ConditionalOp,
    DialectLevel,
    DynamicCircuitExecutor,
    GateOp,
    HamEvolutionDialectOp,
    MidCircuitMeasureOp,
    MultiLevelDialectProgram,
    PassManager,
    RepeatUntilSuccessOp,
)
from tqg.distributed_hpc import (
    compile_distributed_gate_teleportation,
    knit_bipartite_circuit,
    quantum_krylov_diagonalize,
)
from tqg.paradigms import (
    AnalogRydbergProgram,
    GaussianCVProgram,
    QuditCircuit,
    qudit_clock_z,
    qudit_csum_gate,
    qudit_fourier_gate,
    qudit_givens_rotation,
    qudit_shift_x,
)
from tqg.plugin_abi import (
    WireMessageType,
    decode_wire_packet,
    encode_wire_packet,
    ir_to_wire_dict,
    register_foreign_language_plugin,
    wire_dict_to_ir,
)
from tqg.qec import (
    bivariate_bicycle_qldpc_code,
    compile_to_lattice_surgery,
    rotated_surface_code,
    simulate_memory_logical_error_rate,
    steane_color_code,
)
from tqg.verification_zx import (
    PhasePolynomialOptimizationPass,
    count_t_gates,
    optimize_phase_polynomial,
    verify_circuit_equivalence,
)


def test_frontier_1_multilevel_dialects_teleportation_and_rus() -> None:
    # 1. Algorithmic -> Control-Flow -> Logical Gate progressive lowering + PassManager
    ham = tqg.transverse_field_ising(2, j_coupling=0.8, h_field=0.4)
    alg_prog = MultiLevelDialectProgram(
        num_qubits=2,
        level=DialectLevel.ALGORITHMIC,
        ops=[
            GateOp(QuantumInstruction("h", (0,))),
            GateOp(QuantumInstruction("h", (0,))),  # self-inverse pair
            GateOp(QuantumInstruction("rz", (1,), (0.25,))),
            GateOp(QuantumInstruction("rz", (1,), (0.35,))),  # rotation merge
            HamEvolutionDialectOp(hamiltonian=ham, evolution_time=0.3, qubits=(0, 1)),
        ],
    )
    raw_ir = alg_prog.lower_to_logical_ir()
    opt_ir = PassManager().run(raw_ir)
    assert len(opt_ir.instructions) < len(raw_ir.instructions)
    eq = verify_circuit_equivalence(raw_ir, opt_ir)
    assert eq.equivalent_up_to_global_phase and eq.exact_global_phase_match

    # 2. Exact Quantum State Teleportation via MidCircuitMeasureOp + classical ConditionalOp feed-forward
    theta = 1.234
    phi = -0.678
    target_1q = np.array(
        [
            math.cos(0.5 * theta),
            np.exp(1.0j * phi) * math.sin(0.5 * theta),
        ],
        dtype=complex,
    )
    teleport_prog = MultiLevelDialectProgram(
        num_qubits=3,
        num_clbits=2,
        level=DialectLevel.CONTROL_FLOW,
        ops=[
            # Prepare |psi> on q0
            GateOp(QuantumInstruction("ry", (0,), (theta,))),
            GateOp(QuantumInstruction("p", (0,), (phi,))),
            # Bell pair on (q1, q2)
            GateOp(QuantumInstruction("h", (1,))),
            GateOp(QuantumInstruction("cx", (1, 2))),
            # Bell measurement on (q0, q1) with reset so q0, q1 end in |00>
            GateOp(QuantumInstruction("cx", (0, 1))),
            GateOp(QuantumInstruction("h", (0,))),
            MidCircuitMeasureOp(0, 0, reset_after=True),
            MidCircuitMeasureOp(1, 1, reset_after=True),
            ConditionalOp(1, 1, (GateOp(QuantumInstruction("x", (2,))),)),
            ConditionalOp(0, 1, (GateOp(QuantumInstruction("z", (2,))),)),
        ],
    )
    exec_engine = DynamicCircuitExecutor()
    for seed in (1, 2, 3, 4):
        out = exec_engine.run_trajectory(teleport_prog, seed=seed)
        # Since q0, q1 were reset to |00>, amplitudes live on indices 0 (|000>) and 1 (|001>)
        q2_state = out["statevector"][:2]
        assert abs(abs(np.vdot(target_1q, q2_state)) - 1.0) < 1e-12

    # 3. Repeat-Until-Success (RUS) loop preparing a target state via heralded ancilla measurement
    rus_prog = MultiLevelDialectProgram(
        num_qubits=2,
        num_clbits=1,
        level=DialectLevel.CONTROL_FLOW,
        ops=[
            RepeatUntilSuccessOp(
                body_ops=(
                    GateOp(QuantumInstruction("ry", (0,), (1.1,))),  # ancilla success prob cos^2(0.55) ~ 0.726
                    GateOp(QuantumInstruction("cx", (0, 1))),
                    GateOp(QuantumInstruction("h", (0,))),
                ),
                ancilla_qubit=0,
                cbit=0,
                success_value=0,
                recovery_ops=(GateOp(QuantumInstruction("x", (1,))),),
                max_attempts=20,
            )
        ],
    )
    rus_res = exec_engine.run_trajectory(rus_prog, seed=5)
    assert rus_res["clbits"][0] == 0
    assert 1 <= rus_res["rus_attempts"][0] <= 20
    assert abs(np.linalg.norm(rus_res["statevector"]) - 1.0) < 1e-12


def test_frontier_2_qudits_cv_photonics_and_analog_rydberg() -> None:
    # 1. Qutrit (d=3) Weyl-Heisenberg algebra + Qutrit GHZ + Hybrid Qubit-Boson (2 x 4) Jaynes-Cummings
    z3 = qudit_clock_z(3)
    x3 = qudit_shift_x(3)
    omega3 = np.exp(2.0j * math.pi / 3.0)
    # X_3 Z_3 = omega^{-1} Z_3 X_3
    assert np.allclose(x3 @ z3, np.conj(omega3) * (z3 @ x3))

    qutrit_ghz = QuditCircuit(dims=(3, 3))
    qutrit_ghz.append(qudit_fourier_gate(3), [0])
    qutrit_ghz.append(qudit_csum_gate(3), [0, 1])
    psi_ghz = qutrit_ghz.simulate([0, 0])
    # Expected (|00> + |11> + |22>) / sqrt(3) -> flat indices 0, 4, 8
    for idx in (0, 4, 8):
        assert abs(abs(psi_ghz[idx]) - 1.0 / math.sqrt(3.0)) < 1e-12

    hybrid_qb = QuditCircuit(dims=(2, 4))
    g_rot = qudit_givens_rotation(4, 0, 2, math.pi)
    hybrid_qb.append(g_rot, [1])
    psi_hyb = hybrid_qb.simulate([1, 0])  # -> |1, 2> (index 1*4 + 2 = 6)
    assert abs(abs(psi_hyb[6]) - 1.0) < 1e-12

    # 2. Continuous-Variable Gaussian Photonics: two-mode squeezed state via squeezed inputs + 50:50 BS
    cv = GaussianCVProgram(num_modes=2)
    r_sq = 0.75
    cv.squeeze(0, r_sq, phi=0.0)
    cv.squeeze(1, r_sq, phi=math.pi)
    cv.beamsplitter(0, 1, theta=0.25 * math.pi)
    expected_n = math.sinh(r_sq) ** 2
    assert abs(cv.mean_photon_number(0) - expected_n) < 1e-12
    assert abs(cv.mean_photon_number(1) - expected_n) < 1e-12
    assert abs(cv.purity() - 1.0) < 1e-12

    # 3. Analog Neutral-Atom Rydberg Blockade suppression of |11> at d = 2.5 um vs non-interacting d = 25 um
    near_atoms = AnalogRydbergProgram(
        positions_um=[(0.0, 0.0), (2.5, 0.0)],
        omega_fn=lambda _t: 4.0,
        delta_fn=lambda _t: 0.0,
        duration_us=0.75,
    ).simulate(steps=120)
    far_atoms = AnalogRydbergProgram(
        positions_um=[(0.0, 0.0), (25.0, 0.0)],
        omega_fn=lambda _t: 4.0,
        delta_fn=lambda _t: 0.0,
        duration_us=0.75,
    ).simulate(steps=120)
    p11_blockaded = float(abs(near_atoms[3]) ** 2)
    p11_independent = float(abs(far_atoms[3]) ** 2)
    assert p11_blockaded < 0.02
    assert p11_independent > 0.35


def test_frontier_3_qec_codes_bp_osd_and_lattice_surgery() -> None:
    steane = steane_color_code()
    surf3 = rotated_surface_code(3)
    surf5 = rotated_surface_code(5)
    bb72 = bivariate_bicycle_qldpc_code()

    assert (steane.num_physical_qubits, steane.num_logical_qubits) == (7, 1)
    assert (surf3.num_physical_qubits, surf3.num_logical_qubits) == (9, 1)
    assert (surf5.num_physical_qubits, surf5.num_logical_qubits) == (25, 1)
    assert (bb72.num_physical_qubits, bb72.num_logical_qubits) == (72, 12)
    assert bb72.encoding_rate > 4.0 * surf5.encoding_rate

    # Sub-threshold suppression: distance-5 surface code beats distance-3, and [[72,12,6]] suppresses p=0.008
    res_s3 = simulate_memory_logical_error_rate(surf3, phys_error_rate=0.02, shots=250, seed=10)
    res_s5 = simulate_memory_logical_error_rate(surf5, phys_error_rate=0.02, shots=250, seed=10)
    res_bb = simulate_memory_logical_error_rate(bb72, phys_error_rate=0.008, shots=80, seed=12)
    assert res_s5["logical_error_rate"] <= res_s3["logical_error_rate"]
    assert res_bb["logical_error_rate"] < 0.05

    # Surface-code Lattice Surgery compilation
    ir = QuantumIRCircuit(
        3,
        [
            QuantumInstruction("h", (0,)),
            QuantumInstruction("t", (0,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("rz", (2,), (0.3,)),
            QuantumInstruction("x", (1,)),
        ],
    )
    sched = compile_to_lattice_surgery(ir, code_distance=7)
    assert sched.total_magic_states >= 25
    assert sched.total_qec_cycles > 100
    assert sched.physical_qubit_footprint == 2 * 49 * (3 + 2 + 15)


def test_frontier_4_foreign_plugin_wire_abi_and_live_subprocess(tmp_path: Path) -> None:
    # 1. Packet CRC32 integrity verification
    ir = QuantumIRCircuit(2, [QuantumInstruction("h", (0,)), QuantumInstruction("cx", (0, 1))], global_phase=0.25)
    pkt = encode_wire_packet(WireMessageType.COMPILE_RESPONSE, {"ir": ir_to_wire_dict(ir)})
    decoded = decode_wire_packet(pkt)
    assert wire_dict_to_ir(decoded.payload["ir"]).num_qubits == 2

    corrupted = bytearray(pkt)
    corrupted[14] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        decode_wire_packet(bytes(corrupted))

    # 2. Spawn a live external worker process speaking binary TQGWireEnvelope over stdin/stdout
    worker_script = tmp_path / "mock_foreign_qsdk_worker.py"
    worker_script.write_text(
        """import sys
import numpy as np
from tqg.bridges.cross_language import ir_to_unitary
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.plugin_abi import (
    WireMessageType,
    encode_complex_array_b64,
    handle_wire_request_bytes,
    ir_to_wire_dict,
    wire_dict_to_ir,
)

def dispatch(env):
    if env.msg_type == WireMessageType.HANDSHAKE:
        return WireMessageType.HANDSHAKE, {"available": True, "sdk": "mock_foreign_cxx"}
    if env.msg_type == WireMessageType.COMPILE_REQUEST:
        # Synthesize a 2-qubit Bell + Rz subroutine in the external worker
        t_val = float(env.payload["config"]["parameters"].get("evolution_time", 0.5))
        ir = QuantumIRCircuit(2, [
            QuantumInstruction("h", (0,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("rz", (1,), (2.0 * t_val,)),
        ])
        return WireMessageType.COMPILE_RESPONSE, {"ir": ir_to_wire_dict(ir), "metadata": {"worker": "ipc_v1"}}
    if env.msg_type == WireMessageType.EXECUTE_REQUEST:
        ir = wire_dict_to_ir(env.payload["ir"])
        u = ir_to_unitary(ir, endianness=env.payload.get("endianness", "big"))
        psi = u[:, 0]
        return WireMessageType.EXECUTE_RESPONSE, {
            "statevector_b64": encode_complex_array_b64(psi),
            "metadata": {"backend": "foreign_cxx_sim"},
        }
    return WireMessageType.OPTIMIZE_RESPONSE, {"ir": env.payload["ir"]}

if __name__ == "__main__":
    raw = sys.stdin.buffer.read()
    sys.stdout.buffer.write(handle_wire_request_bytes(raw, dispatch))
""",
        encoding="utf-8",
    )

    plugin = register_foreign_language_plugin(
        "foreign_cxx_demo",
        [sys.executable, str(worker_script)],
    )
    assert plugin.is_available()
    assert "foreign_cxx_demo" in tqg.LanguageRegistry.available_languages()

    sub = tqg.build_hamiltonian_subroutine(
        {"ZZ": 1.0},
        time=0.4,
        source_language="foreign_cxx_demo",
        target_language="qiskit",
    )
    assert sub.source_language == "foreign_cxx_demo"
    exec_dict = plugin.execute(sub, tqg.PlatformConfig(mode="statevector"))
    assert abs(np.linalg.norm(exec_dict["statevector"]) - 1.0) < 1e-12


def test_frontier_5_circuit_knitting_distributed_teleportation_and_krylov() -> None:
    ham4 = tqg.transverse_field_ising(4, j_coupling=0.95, h_field=0.65)
    sub4 = tqg.build_hamiltonian_subroutine(ham4, time=0.3, method="lie_trotter", trotter_steps=1)

    # 1. Exact Multi-QPU Quasi-Probability Gate Knitting across (0, 1) | (2, 3)
    knit_res = knit_bipartite_circuit(sub4.ir, [0, 1], ham4)
    u4 = sub4.to_unitary("big")
    psi_exact = u4[:, 0]
    exp_exact = float(np.real(np.vdot(psi_exact, ham4.to_matrix("big") @ psi_exact)))
    assert knit_res.partition_sizes == (2, 2)
    assert knit_res.num_cut_gates >= 1
    assert abs(knit_res.expectation_value - exp_exact) < 1e-12

    # 2. Entanglement-Assisted Distributed Gate Teleportation
    tele_prog, meta = compile_distributed_gate_teleportation(sub4.ir, [0, 1])
    assert meta["ebits_consumed"] >= 1
    traj = DynamicCircuitExecutor().run_trajectory(tele_prog, seed=19)
    # Communication qubits (4, 5) are reset to |00> after each teleported CNOT
    psi_tele_data = traj["statevector"].reshape(16, 4)[:, 0]
    assert abs(abs(np.vdot(psi_exact, psi_tele_data)) - 1.0) < 1e-12

    # 3. Hybrid HPC Quantum Krylov Subspace Diagonalization
    heis3 = tqg.heisenberg_xyz(3, jx=1.0, jy=0.8, jz=1.2, hz=0.3)
    kry_res = quantum_krylov_diagonalize(heis3, krylov_dim=7, dt=0.4, error_budget=1e-6)
    assert kry_res.absolute_error < 1e-4


def test_frontier_6_zx_phase_polynomial_t_reduction_and_100q_equivalence() -> None:
    # 1. Non-local T-gate spider fusion across CNOT networks (6 T/Tdg gates -> 1 T gate!)
    ir_unopt = QuantumIRCircuit(
        3,
        [
            QuantumInstruction("h", (0,)),
            # Zone start: parity x0 ^ x1 gets T + T = S (0 T); parity x0 ^ x1 ^ x2 gets T + Tdg = I (0 T); x2 gets T (1 T)
            QuantumInstruction("t", (2,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("t", (1,)),
            QuantumInstruction("cx", (1, 2)),
            QuantumInstruction("t", (2,)),
            QuantumInstruction("cx", (1, 2)),
            QuantumInstruction("t", (1,)),
            QuantumInstruction("cx", (1, 2)),
            QuantumInstruction("tdg", (2,)),
            QuantumInstruction("cx", (1, 2)),
            QuantumInstruction("cx", (0, 1)),
            # Zone barrier: H on q2, followed by T + T = S on q2
            QuantumInstruction("h", (2,)),
            QuantumInstruction("t", (2,)),
            QuantumInstruction("t", (2,)),
        ],
    )
    assert count_t_gates(ir_unopt) == 7
    ir_opt = optimize_phase_polynomial(ir_unopt)
    assert count_t_gates(ir_opt) == 1

    # Also composable inside PassManager
    pm_opt = PassManager([PhasePolynomialOptimizationPass()]).run(ir_unopt)
    eq_small = verify_circuit_equivalence(ir_unopt, pm_opt)
    assert eq_small.method_used == "exact_unitary"
    assert eq_small.equivalent_up_to_global_phase
    assert eq_small.exact_global_phase_match

    # 2. Exact 100-qubit Heisenberg Pauli-generator equivalence check
    base_100 = [QuantumInstruction("h", (0,))] + [QuantumInstruction("cx", (q, q + 1)) for q in range(99)]
    ir_100a = QuantumIRCircuit(100, base_100 + [QuantumInstruction("s", (42,)), QuantumInstruction("s", (42,))])
    ir_100b = QuantumIRCircuit(100, base_100 + [QuantumInstruction("z", (42,))])
    ir_100_bug = QuantumIRCircuit(100, base_100 + [QuantumInstruction("z", (88,))])

    eq_100_ok = verify_circuit_equivalence(ir_100a, ir_100b)
    assert eq_100_ok.method_used == "heisenberg_pauli_generators"
    assert eq_100_ok.equivalent_up_to_global_phase

    eq_100_bug = verify_circuit_equivalence(ir_100a, ir_100_bug)
    assert eq_100_bug.method_used == "heisenberg_pauli_generators"
    assert not eq_100_bug.equivalent_up_to_global_phase
