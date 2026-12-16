"""Verification Suite for Pillar 3:
Pulse-Level Calibration Lowering, OpenQASM 3 `defcal` Export & GRAPE Optimal Control (`tqg.pulse_control`).
"""

from __future__ import annotations

import math
import numpy as np
import scipy.stats

import tqg
from tqg.bridges.cross_language import ir_to_unitary
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.dialects import DialectLevel, GateOp, HamEvolutionDialectOp, MultiLevelDialectProgram
from tqg.pulse_control import (
    BlackmanWaveform,
    ControlFluxChannel,
    CosineFlatTopWaveform,
    DRAGWaveform,
    DriveChannel,
    GaussianWaveform,
    HardwarePulseCalibration,
    MeasureChannel,
    RydbergLaserChannel,
    calibrated_pi_amplitude_gaussian,
    compile_ir_to_pulse_schedule,
    simulate_transmon_qutrit_pulse,
    synthesize_gate_grape,
)


def test_pulse_channels_envelopes_and_drag_transmon_leakage_suppression() -> None:
    assert DialectLevel.PULSE_SCHEDULE == "pulse_schedule"
    assert DriveChannel(2).name == "d2"
    assert ControlFluxChannel((0, 1)).name == "u_0_1"
    assert MeasureChannel(0).name == "m0"
    assert RydbergLaserChannel(qubits=(1, 2)).name == "ryd_1_2"

    # Compare fast 16 ns X-pi pulse on a 3-level anharmonic transmon (alpha = -320 MHz):
    # DRAG quadrature derivative compensation suppresses |2> leakage relative to Gaussian!
    dur_ns = 16.0
    sig_ns = 4.0
    amp_pi = calibrated_pi_amplitude_gaussian(dur_ns, sig_ns, math.pi, dt_ns=0.2)

    wf_gauss = GaussianWaveform(duration_ns=dur_ns, amp=amp_pi, sigma_ns=sig_ns)
    wf_drag = DRAGWaveform(
        duration_ns=dur_ns,
        amp=amp_pi,
        sigma_ns=sig_ns,
        beta_drag=0.5,
        anharmonicity_ghz=-0.32,
    )
    sim_gauss = simulate_transmon_qutrit_pulse(wf_gauss, anharmonicity_ghz=-0.32, dt_ns=0.2)
    sim_drag = simulate_transmon_qutrit_pulse(wf_drag, anharmonicity_ghz=-0.32, dt_ns=0.2)

    assert sim_drag["leakage_probability"] < 0.35 * sim_gauss["leakage_probability"]
    assert sim_drag["p0_to_1"] > 0.98

    ft = CosineFlatTopWaveform(duration_ns=80.0, amp=0.2, rise_fall_ns=12.0).sample(1.0)
    bm = BlackmanWaveform(duration_ns=100.0, amp=0.15).sample(1.0)
    assert ft.shape == (80,) and bm.shape == (100,)


def test_virtual_z_zero_duration_and_multimodality_pulse_schedule_unitary_equivalence() -> None:
    # 1. Pure Z/S/T/Rz/P circuit compiles to 0.0 ns duration via software Virtual-Z frame tracking!
    vz_ir = QuantumIRCircuit(
        2,
        [
            QuantumInstruction("rz", (0,), (0.73,)),
            QuantumInstruction("p", (1,), (-0.41,)),
            QuantumInstruction("z", (0,)),
            QuantumInstruction("s", (1,)),
            QuantumInstruction("t", (0,)),
            QuantumInstruction("tdg", (1,)),
        ],
    )
    vz_sched = compile_ir_to_pulse_schedule(vz_ir, "superconducting_transmon")
    assert vz_sched.level == DialectLevel.PULSE_SCHEDULE
    assert vz_sched.physical_pulse_count == 0
    assert vz_sched.zero_duration_virtual_z_count == 6
    assert vz_sched.total_duration_ns == 0.0
    assert np.allclose(vz_sched.simulate_unitary(), ir_to_unitary(vz_ir, "big"), atol=1e-12)

    # 2. Full universal circuit across all 4 hardware modalities matches exact 2^n x 2^n IR unitary!
    rich_ir = QuantumIRCircuit(
        3,
        [
            QuantumInstruction("h", (0,)),
            QuantumInstruction("u", (1,), (0.81, -0.34, 0.52)),
            QuantumInstruction("rx", (2,), (0.63,)),
            QuantumInstruction("ry", (0,), (-0.47,)),
            QuantumInstruction("sx", (1,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("cz", (1, 2)),
            QuantumInstruction("cp", (0, 2), (0.55,)),
            QuantumInstruction("crz", (2, 1), (-0.38,)),
            QuantumInstruction("t", (0,)),
            QuantumInstruction("swap", (0, 2)),
        ],
        global_phase=0.19,
        name="universal_3q",
    )
    u_ref = ir_to_unitary(rich_ir, "big")

    for modality in (
        "superconducting_transmon",
        "superconducting_tunable_coupler",
        "trapped_ion",
        "neutral_atom",
    ):
        sched = compile_ir_to_pulse_schedule(rich_ir, modality)
        assert sched.modality == modality
        assert sched.total_duration_ns > 0.0
        assert sched.physical_pulse_count > 0
        u_pulse = sched.simulate_unitary()
        assert np.allclose(u_pulse, u_ref, atol=1e-11), f"Unitary mismatch on modality={modality}"


def test_openqasm3_defcal_export_and_dialect_progressive_lowering() -> None:
    ham = tqg.transverse_field_ising(2, j_coupling=0.8, h_field=0.5)
    prog = MultiLevelDialectProgram(
        num_qubits=2,
        num_clbits=2,
        level=DialectLevel.ALGORITHMIC,
        ops=[
            HamEvolutionDialectOp(hamiltonian=ham, evolution_time=0.25, qubits=(0, 1)),
            GateOp(QuantumInstruction("measure", (0,), (), (0,))),
            GateOp(QuantumInstruction("measure", (1,), (), (1,))),
        ],
        name="tfim_pulse_demo",
    )
    cal = HardwarePulseCalibration.for_modality("superconducting_transmon", num_qubits=2)
    sched = prog.lower_to_pulse_schedule(cal)
    qasm3_cal = sched.to_openqasm3_defcal()

    assert 'OPENQASM 3.0;' in qasm3_cal
    assert 'defcalgrammar "openpulse";' in qasm3_cal
    assert "shift_phase(" in qasm3_cal
    assert "drag(" in qasm3_cal
    assert "cosine_flattop(" in qasm3_cal
    assert "capture_v2(" in qasm3_cal


def test_grape_optimal_control_sqrt_iswap_cz_haar_su2_and_leakage_qutrit() -> None:
    # 1. Synthesize native 2-qubit sqrt(iSWAP) and CZ to > 99.9% fidelity within amplitude bounds
    max_amp = 0.65
    res_siswap = synthesize_gate_grape(
        "sqrt_iswap",
        duration_ns=40.0,
        num_time_slices=32,
        max_amplitude=max_amp,
        seed=10,
    )
    assert res_siswap.fidelity > 0.999
    assert res_siswap.converged is True
    assert float(np.max(np.abs(res_siswap.control_amplitudes))) <= max_amp + 1e-9
    assert len(res_siswap.waveforms) >= 1

    res_cz = synthesize_gate_grape(
        "cz",
        duration_ns=45.0,
        num_time_slices=36,
        max_amplitude=max_amp,
        seed=12,
    )
    assert res_cz.fidelity > 0.999

    # 2. Arbitrary Haar-random SU(2) unitary synthesis
    u_haar = scipy.stats.unitary_group.rvs(2, random_state=42)
    res_1q = synthesize_gate_grape(u_haar, duration_ns=20.0, num_time_slices=20, max_amplitude=0.8)
    assert res_1q.fidelity > 0.9999

    # 3. Leakage-penalized 3-level anharmonic transmon SX gate synthesis
    res_qutrit_sx = synthesize_gate_grape(
        "sx",
        duration_ns=24.0,
        num_time_slices=28,
        max_amplitude=0.5,
        include_leakage_level=True,
        anharmonicity_ghz=-0.32,
        leakage_penalty=2.0,
        seed=5,
    )
    assert res_qutrit_sx.fidelity > 0.999
    assert res_qutrit_sx.leakage_probability < 1e-3
