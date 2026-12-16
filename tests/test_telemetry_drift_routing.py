"""Verification Suite for Pillar 4:
Live Hardware Telemetry, Noise-Aware Subgraph Routing & Drift-Triggered Recompilation (`tqg.telemetry`).
"""

from __future__ import annotations

from pathlib import Path
import cirq
import numpy as np
from qiskit.circuit.library import CXGate, Measure, RZGate, SXGate
from qiskit.transpiler import InstructionProperties, QubitProperties, Target

import tqg
from tqg.cache import SubroutineCache
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.hardware import build_telemetry_snapshot
from tqg.telemetry import (
    CalibrationTelemetrySnapshot,
    DriftAwareCompilationManager,
    DriftThresholds,
    score_qubit_layout_survival_fidelity,
    select_noise_aware_qubit_layout,
)


def test_qiskit_target_cirq_device_and_json_telemetry_ingestion() -> None:
    # 1. Build a realistic 5-qubit Qiskit V2 Target with per-qubit T1/T2 and per-coupler CX error/duration
    q_props = [
        QubitProperties(t1=220e-6, t2=160e-6, frequency=5.01e9),
        QubitProperties(t1=15e-6, t2=12e-6, frequency=5.08e9),  # TLS defect on q1!
        QubitProperties(t1=210e-6, t2=155e-6, frequency=5.14e9),
        QubitProperties(t1=205e-6, t2=150e-6, frequency=5.21e9),
        QubitProperties(t1=215e-6, t2=158e-6, frequency=5.27e9),
    ]
    target = Target(num_qubits=5, qubit_properties=q_props)
    target.add_instruction(SXGate(), {(q,): InstructionProperties(duration=32e-9, error=2e-4) for q in range(5)})
    target.add_instruction(RZGate(0.1), None)
    target.add_instruction(
        Measure(),
        {(q,): InstructionProperties(duration=600e-9, error=(0.08 if q == 1 else 0.009)) for q in range(5)},
    )
    cx_props = {
        (0, 1): InstructionProperties(duration=180e-9, error=0.045),
        (1, 2): InstructionProperties(duration=180e-9, error=0.040),
        (2, 3): InstructionProperties(duration=160e-9, error=0.003),
        (3, 4): InstructionProperties(duration=160e-9, error=0.0035),
    }
    target.add_instruction(CXGate(), cx_props)

    q_snap = CalibrationTelemetrySnapshot.from_qiskit_backend(
        target, device_name="mock_heron_5q", epoch_id="cal_2026_12_05"
    )
    assert q_snap.num_qubits == 5
    assert abs(q_snap.qubits[0].t1_us - 220.0) < 1e-6
    assert abs(q_snap.qubits[1].t1_us - 15.0) < 1e-6
    assert abs(q_snap.couplers[(2, 3)].two_qubit_error - 0.003) < 1e-9

    # JSON dictionary round-trip preserves digest & records
    rt = CalibrationTelemetrySnapshot.from_dict(q_snap.to_dict())
    assert rt.telemetry_digest == q_snap.telemetry_digest

    # 2. Cirq GridQubit topology ingestion
    grid_qs = cirq.GridQubit.rect(2, 3)
    c_snap = CalibrationTelemetrySnapshot.from_cirq_device(
        grid_qs,
        per_qubit_t1_us={grid_qs[0]: 120.0, grid_qs[4]: 18.0},
        device_name="sycamore_2x3",
    )
    assert c_snap.num_qubits == 6
    assert len(c_snap.couplers) == 7  # 2x3 grid has 7 Manhattan edges


def test_noise_aware_subgraph_layout_avoids_tls_outliers_and_bad_couplers() -> None:
    base_tel = build_telemetry_snapshot("ibm_eagle_patch", epoch_id="e0", num_qubits=8)
    # Degrade qubit 1 (severe T1/T2 drop + readout spike) and coupler (5, 6) (12% 2Q error)
    noisy_tel = base_tel.with_injected_drift(
        new_epoch_id="e1",
        degraded_qubits={1: {"t1_us": 6.0, "t2_us": 4.0, "readout_error": 0.14}},
        degraded_couplers={(5, 6): {"two_qubit_error": 0.12}},
    )

    ir_3q = QuantumIRCircuit(
        3,
        [
            QuantumInstruction("sx", (0,)),
            QuantumInstruction("cx", (0, 1)),
            QuantumInstruction("cx", (1, 2)),
            QuantumInstruction("sx", (2,)),
        ],
    )
    selected = select_noise_aware_qubit_layout(ir_3q, noisy_tel)
    naive_fid, _, _ = score_qubit_layout_survival_fidelity(ir_3q, (0, 1, 2), noisy_tel)

    assert 1 not in selected.physical_qubits
    # Ensure coupler (5, 6) is not used simultaneously in the chosen 3-qubit connected subgraph
    assert not ({5, 6}.issubset(set(selected.physical_qubits)))
    assert selected.expected_survival_fidelity > naive_fid * 1.10


def test_drift_aware_compilation_manager_jitter_hit_and_drift_recompilation(tmp_path: Path) -> None:
    disk_cache = SubroutineCache(disk_dir=tmp_path / "telemetry_cache")
    thresholds = DriftThresholds(
        max_rel_t1_drift=0.15,
        max_rel_t2_drift=0.15,
        max_two_qubit_error_delta=0.01,
        max_readout_error_delta=0.02,
    )
    mgr = DriftAwareCompilationManager(cache=disk_cache, thresholds=thresholds)

    # Make qubits (0, 1, 2) initially the healthiest island on an 8-qubit ring
    raw_tel = build_telemetry_snapshot("ibm_eagle_patch", epoch_id="epoch_0", num_qubits=8)
    epoch0 = raw_tel.with_injected_drift(
        new_epoch_id="epoch_0",
        degraded_qubits={
            0: {"t1_us": 260.0, "t2_us": 200.0, "readout_error": 0.004},
            1: {"t1_us": 260.0, "t2_us": 200.0, "readout_error": 0.004},
            2: {"t1_us": 260.0, "t2_us": 200.0, "readout_error": 0.004},
        },
        degraded_couplers={(0, 1): {"two_qubit_error": 0.002}, (1, 2): {"two_qubit_error": 0.002}},
    )

    cfg = {
        "algorithm": "simulating_quantum_hamiltonian_dynamics",
        "name": "drift_monitored_tfim",
        "parameters": {
            "hamiltonian": {"model": "tfim", "num_qubits": 3, "j_coupling": 0.9, "h_field": 0.5},
            "evolution_time": 0.35,
        },
        "hyperparameters": {"method": "lie_trotter", "trotter_steps": 2},
    }

    # 1. Cold compile on Epoch 0 selects (0, 1, 2)
    sub0, st0 = mgr.compile(cfg, telemetry=epoch0)
    assert st0["cache_hit"] is False
    assert st0["recompiled"] is True
    assert set(st0["physical_qubits"]) == {0, 1, 2}

    # 2. Epoch 1 has minor 2% calibration jitter -> MUST retain cache hit!
    epoch1_jitter = epoch0.with_injected_drift(new_epoch_id="epoch_1", relative_jitter=0.02, seed=9)
    sub1, st1 = mgr.compile(cfg, telemetry=epoch1_jitter)
    assert st1["cache_hit"] is True
    assert st1["cache_invalidated"] is False
    assert st1["recompiled"] is False
    assert disk_cache.hits == 1
    assert disk_cache.invalidations == 0
    assert st1["physical_qubits"] == st0["physical_qubits"]

    # 3. Epoch 2: TLS event collapses qubit 1's T1 (260 -> 14 us) & spikes coupler (0, 1) error to 7%!
    epoch2_drift = epoch0.with_injected_drift(
        new_epoch_id="epoch_2",
        degraded_qubits={1: {"t1_us": 14.0, "t2_us": 10.0}},
        degraded_couplers={(0, 1): {"two_qubit_error": 0.07}},
    )
    sub2, st2 = mgr.compile(cfg, telemetry=epoch2_drift)
    assert st2["cache_hit"] is False
    assert st2["cache_invalidated"] is True
    assert st2["recompiled"] is True
    assert disk_cache.invalidations == 1
    assert mgr.recompilations_triggered == 1
    assert 1 not in st2["physical_qubits"]
    assert st2["drift_report"]["exceeds_thresholds"] is True

    # Verify recompiled subroutine preserves exact logical quantum dynamics
    assert np.allclose(sub0.to_unitary("big"), sub2.to_unitary("big"), atol=1e-10)

    # 4. Epoch 3: Minor 1.5% jitter on the migrated layout -> cache hit again!
    epoch3_jitter = epoch2_drift.with_injected_drift(new_epoch_id="epoch_3", relative_jitter=0.015, seed=17)
    _, st3 = mgr.compile(cfg, telemetry=epoch3_jitter)
    assert st3["cache_hit"] is True
    assert st3["recompiled"] is False
    assert disk_cache.hits == 2
