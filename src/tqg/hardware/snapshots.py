"""Calibrated Quantum Hardware Device Snapshots for Offline CI & Emulation (Item 12)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tqg.config import CompilationConfig, NoiseConfig, PlatformConfig, TQGConfig


@dataclass(frozen=True)
class HardwareSnapshot:
    """Realistic calibrated QPU topology, native gate set, and noise specification."""

    name: str
    modality: str
    max_qubits: int
    basis_gates: tuple[str, ...]
    coupling_topology: str | list[list[int]]
    one_qubit_depolarizing: float
    two_qubit_depolarizing: float
    readout_error: float
    phase_damping: float


CALIBRATED_SNAPSHOTS: dict[str, HardwareSnapshot] = {
    "ibm_eagle_patch": HardwareSnapshot(
        name="ibm_eagle_patch",
        modality="superconducting_fixed_coupler",
        max_qubits=16,
        basis_gates=("cx", "rz", "sx", "x"),
        coupling_topology="ring",
        one_qubit_depolarizing=2.5e-4,
        two_qubit_depolarizing=7.5e-3,
        readout_error=1.2e-2,
        phase_damping=4.0e-4,
    ),
    "ibm_heron_tunable": HardwareSnapshot(
        name="ibm_heron_tunable",
        modality="superconducting_tunable_coupler",
        max_qubits=20,
        basis_gates=("cz", "rz", "sx", "x"),
        coupling_topology="linear",
        one_qubit_depolarizing=1.5e-4,
        two_qubit_depolarizing=2.8e-3,
        readout_error=8.0e-3,
        phase_damping=2.5e-4,
    ),
    "google_sycamore_grid": HardwareSnapshot(
        name="google_sycamore_grid",
        modality="superconducting_grid",
        max_qubits=16,
        basis_gates=("cz", "rx", "ry", "rz"),
        coupling_topology="grid",
        one_qubit_depolarizing=6.0e-4,
        two_qubit_depolarizing=5.5e-3,
        readout_error=1.5e-2,
        phase_damping=5.0e-4,
    ),
    "quantinuum_h1_ion": HardwareSnapshot(
        name="quantinuum_h1_ion",
        modality="trapped_ion",
        max_qubits=20,
        basis_gates=("cx", "rx", "ry", "rz"),
        coupling_topology="all_to_all",
        one_qubit_depolarizing=3.0e-5,
        two_qubit_depolarizing=1.2e-3,
        readout_error=3.0e-3,
        phase_damping=8.0e-5,
    ),
    "quera_aquila_atom": HardwareSnapshot(
        name="quera_aquila_atom",
        modality="neutral_atom",
        max_qubits=24,
        basis_gates=("cz", "rx", "ry", "rz"),
        coupling_topology="grid",
        one_qubit_depolarizing=1.0e-3,
        two_qubit_depolarizing=5.0e-3,
        readout_error=2.0e-2,
        phase_damping=8.0e-4,
    ),
}


def list_hardware_snapshots() -> list[str]:
    return sorted(CALIBRATED_SNAPSHOTS.keys())


def get_hardware_snapshot(name: str) -> HardwareSnapshot:
    key = name.lower().strip()
    if key not in CALIBRATED_SNAPSHOTS:
        raise KeyError(f"Unknown hardware snapshot '{name}'. Available: {list_hardware_snapshots()}")
    return CALIBRATED_SNAPSHOTS[key]


def apply_hardware_snapshot(
    config: TQGConfig | dict[str, Any],
    snapshot_name: str,
    *,
    mode: str = "density_matrix",
) -> TQGConfig:
    """Return a copy of ``config`` configured with the calibrated topology, basis gates, and noise of ``snapshot_name``."""
    cfg = TQGConfig.from_dict(config.to_dict() if isinstance(config, TQGConfig) else config)
    snap = get_hardware_snapshot(snapshot_name)
    cfg.compilation = CompilationConfig(
        optimization_level=max(1, cfg.compilation.optimization_level),
        basis_gates=list(snap.basis_gates),
        coupling_map=snap.coupling_topology,
        seed_transpiler=cfg.compilation.seed_transpiler,
    )
    cfg.platform = PlatformConfig(
        provider=cfg.platform.provider,
        backend_name=snap.name,
        mode=mode,  # type: ignore[arg-type]
        shots=cfg.platform.shots,
        seed_simulator=cfg.platform.seed_simulator,
        mitigation=cfg.platform.mitigation,
        noise=NoiseConfig(
            enabled=True,
            one_qubit_depolarizing=snap.one_qubit_depolarizing,
            two_qubit_depolarizing=snap.two_qubit_depolarizing,
            readout_error=snap.readout_error,
            phase_damping=snap.phase_damping,
        ),
    )
    return cfg


def build_telemetry_snapshot(
    snapshot_name: str = "ibm_eagle_patch",
    *,
    epoch_id: str = "epoch_0",
    num_qubits: int | None = None,
) -> Any:
    """Create a live per-qubit, per-coupler `CalibrationTelemetrySnapshot` from a calibrated snapshot."""
    from tqg.telemetry import CalibrationTelemetrySnapshot

    return CalibrationTelemetrySnapshot.from_hardware_snapshot(
        snapshot_name, epoch_id=epoch_id, num_qubits=num_qubits
    )
