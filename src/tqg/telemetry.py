"""Live Hardware Telemetry Ingestion, Noise-Aware Subgraph Layout Selection &
Continuous Drift-Aware Recompilation (`tqg.telemetry`).

Provides:
1. `CalibrationTelemetrySnapshot` (`QubitCalibrationRecord`, `CouplerCalibrationRecord`) with
   live JSON/dict telemetry parsing, static `HardwareSnapshot` promotion, and Qiskit `Target` /
   `BackendV2` & Cirq `Device` ingestion.
2. `select_noise_aware_qubit_layout`: Connected physical subgraph scorer maximizing expected
   circuit survival fidelity ($\\prod e^{-t_{\\text{depth}}/T_{1,2}} \\prod (1 - \\epsilon_{\\text{RO}}) \\prod (1 - \\epsilon_{2Q})$)
   to automatically route around TLS-degraded qubits and faulty couplers.
3. `DriftAwareCompilationManager`: Binds `SubroutineCache` entries to calibration telemetry epochs,
   retains cache hits under benign telemetry jitter, and automatically invalidates + re-routes +
   recompiles onto healthier physical qubits whenever drift exceeds `DriftThresholds`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import itertools
import json
import math
from typing import Any, Sequence
import numpy as np

import tqg
from tqg.cache import GLOBAL_SUBROUTINE_CACHE, SubroutineCache, compute_config_cache_key
from tqg.config import CompilationConfig, NoiseConfig, PlatformConfig, TQGConfig
from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.hardware.snapshots import HardwareSnapshot, get_hardware_snapshot


# ============================================================================
# 1. Live Calibration Telemetry Data Model & Multi-SDK Backend Ingestion
# ============================================================================


@dataclass(frozen=True)
class QubitCalibrationRecord:
    """Per-qubit live hardware coherence, readout, gate error, and frequency drift telemetry."""

    qubit: int
    t1_us: float = 180.0
    t2_us: float = 140.0
    readout_error: float = 0.01
    one_qubit_error: float = 2.5e-4
    one_qubit_duration_ns: float = 32.0
    frequency_ghz: float = 5.0
    frequency_drift_mhz: float = 0.0
    is_operational: bool = True


@dataclass(frozen=True)
class CouplerCalibrationRecord:
    """Per-coupler undirected/canonicalized two-qubit gate error, duration, and ZZ crosstalk."""

    edge: tuple[int, int]
    two_qubit_error: float = 5.0e-3
    two_qubit_duration_ns: float = 120.0
    zz_crosstalk_khz: float = 25.0
    is_operational: bool = True


def _canon_edge(u: int, v: int) -> tuple[int, int]:
    a, b = int(u), int(v)
    return (a, b) if a <= b else (b, a)


def _expand_topology_edges(spec: str | list[list[int]], num_qubits: int) -> list[tuple[int, int]]:
    if isinstance(spec, list):
        seen: set[tuple[int, int]] = set()
        out: list[tuple[int, int]] = []
        for pair in spec:
            e = _canon_edge(pair[0], pair[1])
            if e[0] != e[1] and e not in seen:
                seen.add(e)
                out.append(e)
        return out
    kind = spec.lower().strip()
    if kind == "linear":
        return [(i, i + 1) for i in range(num_qubits - 1)]
    if kind == "ring":
        edges = [(i, i + 1) for i in range(num_qubits - 1)]
        if num_qubits >= 3:
            edges.append((0, num_qubits - 1))
        return edges
    if kind == "grid":
        rows = max(1, int(math.floor(math.sqrt(num_qubits))))
        cols = int(math.ceil(num_qubits / rows))
        edges = []
        for r in range(rows):
            for c in range(cols):
                u = r * cols + c
                if u >= num_qubits:
                    continue
                if c + 1 < cols and (u + 1) < num_qubits:
                    edges.append((u, u + 1))
                if r + 1 < rows and (u + cols) < num_qubits:
                    edges.append((u, u + cols))
        return edges
    # all_to_all
    return [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits)]


@dataclass
class CalibrationTelemetrySnapshot:
    """Point-in-time live QPU calibration telemetry snapshot."""

    device_name: str
    modality: str
    epoch_id: str
    num_qubits: int
    basis_gates: tuple[str, ...]
    qubits: dict[int, QubitCalibrationRecord]
    couplers: dict[tuple[int, int], CouplerCalibrationRecord]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_c: dict[tuple[int, int], CouplerCalibrationRecord] = {}
        for k, rec in self.couplers.items():
            ce = _canon_edge(k[0], k[1])
            norm_c[ce] = CouplerCalibrationRecord(
                edge=ce,
                two_qubit_error=rec.two_qubit_error,
                two_qubit_duration_ns=rec.two_qubit_duration_ns,
                zz_crosstalk_khz=rec.zz_crosstalk_khz,
                is_operational=rec.is_operational,
            )
        self.couplers = norm_c

    @property
    def telemetry_digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def adjacency_map(self, *, operational_only: bool = True) -> dict[int, list[int]]:
        adj: dict[int, list[int]] = {
            q: []
            for q, qrec in self.qubits.items()
            if (not operational_only or qrec.is_operational)
        }
        for (u, v), crec in self.couplers.items():
            if operational_only and not crec.is_operational:
                continue
            if u in adj and v in adj:
                adj[u].append(v)
                adj[v].append(u)
        for q in adj:
            adj[q].sort()
        return adj

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_name": self.device_name,
            "modality": self.modality,
            "epoch_id": self.epoch_id,
            "num_qubits": self.num_qubits,
            "basis_gates": list(self.basis_gates),
            "qubits": {str(q): asdict(rec) for q, rec in sorted(self.qubits.items())},
            "couplers": {
                f"{u},{v}": {
                    "edge": [u, v],
                    "two_qubit_error": rec.two_qubit_error,
                    "two_qubit_duration_ns": rec.two_qubit_duration_ns,
                    "zz_crosstalk_khz": rec.zz_crosstalk_khz,
                    "is_operational": rec.is_operational,
                }
                for (u, v), rec in sorted(self.couplers.items())
            },
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationTelemetrySnapshot:
        qubits = {
            int(k): QubitCalibrationRecord(**v)
            for k, v in data["qubits"].items()
        }
        couplers: dict[tuple[int, int], CouplerCalibrationRecord] = {}
        for k, v in data["couplers"].items():
            edge_raw = v.get("edge") or [int(x) for x in str(k).split(",")]
            ce = _canon_edge(edge_raw[0], edge_raw[1])
            couplers[ce] = CouplerCalibrationRecord(
                edge=ce,
                two_qubit_error=float(v.get("two_qubit_error", 5e-3)),
                two_qubit_duration_ns=float(v.get("two_qubit_duration_ns", 120.0)),
                zz_crosstalk_khz=float(v.get("zz_crosstalk_khz", 25.0)),
                is_operational=bool(v.get("is_operational", True)),
            )
        return cls(
            device_name=str(data["device_name"]),
            modality=str(data.get("modality", "superconducting_transmon")),
            epoch_id=str(data.get("epoch_id", "epoch_0")),
            num_qubits=int(data["num_qubits"]),
            basis_gates=tuple(data.get("basis_gates", ("cx", "rz", "sx", "x"))),
            qubits=qubits,
            couplers=couplers,
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_hardware_snapshot(
        cls,
        snapshot: HardwareSnapshot | str,
        *,
        epoch_id: str = "epoch_0",
        num_qubits: int | None = None,
    ) -> CalibrationTelemetrySnapshot:
        """Promote a static `HardwareSnapshot` into a per-qubit, per-coupler `CalibrationTelemetrySnapshot`."""
        snap = get_hardware_snapshot(snapshot) if isinstance(snapshot, str) else snapshot
        n = int(num_qubits) if num_qubits is not None else snap.max_qubits

        is_ion = "ion" in snap.modality
        base_t1 = 10_000_000.0 if is_ion else (4000.0 if "atom" in snap.modality else 210.0)
        base_t2 = 2_000_000.0 if is_ion else (1500.0 if "atom" in snap.modality else 155.0)
        dur_1q = 1500.0 if is_ion else (240.0 if "atom" in snap.modality else 32.0)
        dur_2q = 18000.0 if is_ion else (420.0 if "atom" in snap.modality else 84.0)

        qubits: dict[int, QubitCalibrationRecord] = {}
        for q in range(n):
            # Mild deterministic spatial variation across physical chip sites
            mod_f = 1.0 - 0.04 * ((q * 7) % 5) / 4.0
            qubits[q] = QubitCalibrationRecord(
                qubit=q,
                t1_us=base_t1 * mod_f,
                t2_us=base_t2 * mod_f,
                readout_error=snap.readout_error * (1.0 + 0.05 * (q % 3)),
                one_qubit_error=snap.one_qubit_depolarizing * (1.0 + 0.04 * (q % 4)),
                one_qubit_duration_ns=dur_1q,
                frequency_ghz=4.95 + 0.055 * (q % 6),
                frequency_drift_mhz=0.0,
                is_operational=True,
            )

        edges = _expand_topology_edges(snap.coupling_topology, n)
        couplers: dict[tuple[int, int], CouplerCalibrationRecord] = {}
        for idx, (u, v) in enumerate(edges):
            ce = _canon_edge(u, v)
            couplers[ce] = CouplerCalibrationRecord(
                edge=ce,
                two_qubit_error=snap.two_qubit_depolarizing * (1.0 + 0.06 * (idx % 4)),
                two_qubit_duration_ns=dur_2q,
                zz_crosstalk_khz=0.5 if is_ion else 22.0 * (1.0 + 0.1 * (idx % 3)),
                is_operational=True,
            )

        return cls(
            device_name=snap.name,
            modality=snap.modality,
            epoch_id=epoch_id,
            num_qubits=n,
            basis_gates=snap.basis_gates,
            qubits=qubits,
            couplers=couplers,
        )

    @classmethod
    def from_qiskit_backend(
        cls,
        backend_or_target: Any,
        *,
        device_name: str | None = None,
        epoch_id: str = "qiskit_live",
    ) -> CalibrationTelemetrySnapshot:
        """Ingest live per-qubit $T_1, T_2$, readout, and 2Q coupler telemetry from a Qiskit V2
        `BackendV2` or `qiskit.transpiler.Target`.
        """
        target = getattr(backend_or_target, "target", backend_or_target)
        name = device_name or getattr(backend_or_target, "name", None)
        if callable(name):
            name = name()
        resolved_name = str(name or "qiskit_target_device")

        n = int(target.num_qubits)
        q_props = getattr(target, "qubit_properties", None) or []

        one_q_err: dict[int, float] = {}
        one_q_dur: dict[int, float] = {}
        ro_err: dict[int, float] = {}
        couplers: dict[tuple[int, int], CouplerCalibrationRecord] = {}
        basis: list[str] = []

        for op_name in target.operation_names:
            if op_name not in ("measure", "delay", "reset", "barrier"):
                basis.append(str(op_name))
            qargs_map = target[op_name]
            if not qargs_map:
                continue
            for qargs, inst_prop in qargs_map.items():
                if qargs is None:
                    continue
                err = getattr(inst_prop, "error", None)
                dur_s = getattr(inst_prop, "duration", None)
                dur_ns = float(dur_s * 1e9) if dur_s is not None else None
                if op_name == "measure" and len(qargs) == 1:
                    if err is not None:
                        ro_err[int(qargs[0])] = float(err)
                elif len(qargs) == 1:
                    q = int(qargs[0])
                    if err is not None:
                        one_q_err[q] = max(one_q_err.get(q, 0.0), float(err))
                    if dur_ns is not None:
                        one_q_dur[q] = dur_ns
                elif len(qargs) == 2:
                    ce = _canon_edge(qargs[0], qargs[1])
                    e_val = float(err) if err is not None else 5.0e-3
                    d_val = dur_ns if dur_ns is not None else 120.0
                    if ce not in couplers or e_val < couplers[ce].two_qubit_error:
                        couplers[ce] = CouplerCalibrationRecord(
                            edge=ce,
                            two_qubit_error=e_val,
                            two_qubit_duration_ns=d_val,
                        )

        qubits: dict[int, QubitCalibrationRecord] = {}
        for q in range(n):
            qp = q_props[q] if q < len(q_props) and q_props[q] is not None else None
            t1_s = getattr(qp, "t1", None) if qp is not None else None
            t2_s = getattr(qp, "t2", None) if qp is not None else None
            freq_hz = getattr(qp, "frequency", None) if qp is not None else None
            qubits[q] = QubitCalibrationRecord(
                qubit=q,
                t1_us=float(t1_s * 1e6) if t1_s is not None else 180.0,
                t2_us=float(t2_s * 1e6) if t2_s is not None else 140.0,
                readout_error=ro_err.get(q, 0.01),
                one_qubit_error=one_q_err.get(q, 2.5e-4),
                one_qubit_duration_ns=one_q_dur.get(q, 32.0),
                frequency_ghz=float(freq_hz * 1e-9) if freq_hz is not None else 5.0,
            )

        if not couplers and n >= 2:
            for i in range(n - 1):
                couplers[(i, i + 1)] = CouplerCalibrationRecord(edge=(i, i + 1))

        return cls(
            device_name=resolved_name,
            modality="superconducting_transmon",
            epoch_id=epoch_id,
            num_qubits=n,
            basis_gates=tuple(sorted(set(basis))) or ("cx", "rz", "sx", "x"),
            qubits=qubits,
            couplers=couplers,
        )

    @classmethod
    def from_cirq_device(
        cls,
        qubits_seq: Sequence[Any],
        *,
        coupled_pairs: Sequence[tuple[Any, Any]] | None = None,
        per_qubit_t1_us: dict[Any, float] | None = None,
        per_pair_error: dict[tuple[Any, Any], float] | None = None,
        device_name: str = "cirq_grid_device",
        epoch_id: str = "cirq_live",
    ) -> CalibrationTelemetrySnapshot:
        """Ingest a Cirq qubit topology (`GridQubit` / `LineQubit`) and calibration maps."""
        qs = list(qubits_seq)
        q_to_idx = {q: idx for idx, q in enumerate(qs)}
        n = len(qs)

        q_records: dict[int, QubitCalibrationRecord] = {}
        for q_obj, idx in q_to_idx.items():
            t1 = float((per_qubit_t1_us or {}).get(q_obj, 95.0))
            q_records[idx] = QubitCalibrationRecord(
                qubit=idx,
                t1_us=t1,
                t2_us=0.75 * t1,
                readout_error=0.012,
                one_qubit_error=4.0e-4,
                one_qubit_duration_ns=25.0,
            )

        couplers: dict[tuple[int, int], CouplerCalibrationRecord] = {}
        if coupled_pairs is not None:
            for qa, qb in coupled_pairs:
                ce = _canon_edge(q_to_idx[qa], q_to_idx[qb])
                err = float((per_pair_error or {}).get((qa, qb), (per_pair_error or {}).get((qb, qa), 5.5e-3)))
                couplers[ce] = CouplerCalibrationRecord(edge=ce, two_qubit_error=err, two_qubit_duration_ns=32.0)
        else:
            # Infer Manhattan adjacency for Cirq GridQubit / LineQubit objects
            for i, qa in enumerate(qs):
                for j in range(i + 1, n):
                    qb = qs[j]
                    if hasattr(qa, "is_adjacent") and qa.is_adjacent(qb):
                        ce = (i, j)
                        err = float((per_pair_error or {}).get((qa, qb), 5.5e-3))
                        couplers[ce] = CouplerCalibrationRecord(edge=ce, two_qubit_error=err, two_qubit_duration_ns=32.0)

        return cls(
            device_name=device_name,
            modality="superconducting_grid",
            epoch_id=epoch_id,
            num_qubits=n,
            basis_gates=("cz", "rx", "ry", "rz"),
            qubits=q_records,
            couplers=couplers,
        )

    def with_injected_drift(
        self,
        *,
        new_epoch_id: str,
        degraded_qubits: dict[int, dict[str, Any]] | None = None,
        degraded_couplers: dict[tuple[int, int], dict[str, Any]] | None = None,
        relative_jitter: float = 0.0,
        seed: int = 42,
    ) -> CalibrationTelemetrySnapshot:
        """Return a derived snapshot modeling realistic hardware calibration jitter or TLS/coupler drift."""
        rng = np.random.default_rng(seed)
        dq = degraded_qubits or {}
        dc = {_canon_edge(k[0], k[1]): v for k, v in (degraded_couplers or {}).items()}

        new_qubits: dict[int, QubitCalibrationRecord] = {}
        for q, rec in self.qubits.items():
            jit_t1 = 1.0 + (rng.uniform(-relative_jitter, relative_jitter) if relative_jitter > 0 else 0.0)
            jit_t2 = 1.0 + (rng.uniform(-relative_jitter, relative_jitter) if relative_jitter > 0 else 0.0)
            ov = dq.get(q, {})
            new_qubits[q] = QubitCalibrationRecord(
                qubit=q,
                t1_us=float(ov.get("t1_us", rec.t1_us * jit_t1)),
                t2_us=float(ov.get("t2_us", rec.t2_us * jit_t2)),
                readout_error=float(ov.get("readout_error", rec.readout_error)),
                one_qubit_error=float(ov.get("one_qubit_error", rec.one_qubit_error)),
                one_qubit_duration_ns=float(ov.get("one_qubit_duration_ns", rec.one_qubit_duration_ns)),
                frequency_ghz=float(ov.get("frequency_ghz", rec.frequency_ghz)),
                frequency_drift_mhz=float(ov.get("frequency_drift_mhz", rec.frequency_drift_mhz)),
                is_operational=bool(ov.get("is_operational", rec.is_operational)),
            )

        new_couplers: dict[tuple[int, int], CouplerCalibrationRecord] = {}
        for ce, crec in self.couplers.items():
            jit_e = 1.0 + (rng.uniform(-relative_jitter, relative_jitter) if relative_jitter > 0 else 0.0)
            ov_c = dc.get(ce, {})
            new_couplers[ce] = CouplerCalibrationRecord(
                edge=ce,
                two_qubit_error=float(np.clip(ov_c.get("two_qubit_error", crec.two_qubit_error * jit_e), 0.0, 0.99)),
                two_qubit_duration_ns=float(ov_c.get("two_qubit_duration_ns", crec.two_qubit_duration_ns)),
                zz_crosstalk_khz=float(ov_c.get("zz_crosstalk_khz", crec.zz_crosstalk_khz)),
                is_operational=bool(ov_c.get("is_operational", crec.is_operational)),
            )

        return CalibrationTelemetrySnapshot(
            device_name=self.device_name,
            modality=self.modality,
            epoch_id=new_epoch_id,
            num_qubits=self.num_qubits,
            basis_gates=self.basis_gates,
            qubits=new_qubits,
            couplers=new_couplers,
            metadata=dict(self.metadata),
        )


# ============================================================================
# 2. Noise- & Drift-Aware Subgraph Layout Selection
# ============================================================================


@dataclass(frozen=True)
class LayoutSelectionResult:
    """Optimal connected physical subgraph and logical-to-physical wire placement."""

    physical_qubits: tuple[int, ...]
    expected_survival_fidelity: float
    estimated_duration_ns: float
    estimated_swap_hops: int
    induced_coupling_map: list[list[int]]
    candidates_evaluated: int


def _enumerate_connected_subgraphs(
    adj: dict[int, list[int]],
    seed_order: list[int],
    k: int,
    max_candidates: int = 96,
) -> list[tuple[int, ...]]:
    """Enumerate up to `max_candidates` connected $k$-qubit subgraphs prioritized by `seed_order`."""
    if k == 1:
        return [(q,) for q in seed_order[:max_candidates]]

    seen: set[tuple[int, ...]] = set()
    results: list[tuple[int, ...]] = []
    rank_map = {q: r for r, q in enumerate(seed_order)}

    def _expand(current: set[int], frontier: list[int]) -> None:
        if len(results) >= max_candidates:
            return
        if len(current) == k:
            key = tuple(sorted(current))
            if key not in seen:
                seen.add(key)
                results.append(key)
            return
        ordered_front = sorted(frontier, key=lambda x: rank_map.get(x, 10**6))
        for nxt in ordered_front[:6]:
            if nxt in current:
                continue
            new_cur = set(current)
            new_cur.add(nxt)
            new_front_set = (set(frontier) - {nxt}) | (set(adj.get(nxt, ())) - new_cur)
            _expand(new_cur, list(new_front_set))
            if len(results) >= max_candidates:
                return

    for root in seed_order:
        if root not in adj:
            continue
        _expand({root}, list(adj[root]))
        if len(results) >= max_candidates:
            break

    # BFS fallback if recursive frontier cap missed large k
    if not results:
        for root in seed_order:
            if root not in adj:
                continue
            visited = [root]
            q_bfs = deque([root])
            vis_set = {root}
            while q_bfs and len(visited) < k:
                u = q_bfs.popleft()
                for v in sorted(adj[u], key=lambda x: rank_map.get(x, 10**6)):
                    if v not in vis_set:
                        vis_set.add(v)
                        visited.append(v)
                        q_bfs.append(v)
                        if len(visited) == k:
                            break
            if len(visited) == k:
                results.append(tuple(sorted(visited)))
                break

    return results


def _subgraph_shortest_paths(
    nodes: tuple[int, ...],
    telemetry: CalibrationTelemetrySnapshot,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute all-pairs `(hop_dist, neg_log_2q_fidelity, duration_ns)` inside `nodes`."""
    m = len(nodes)
    inf = 1e12
    hops = np.full((m, m), inf, dtype=np.float64)
    cost = np.full((m, m), inf, dtype=np.float64)
    dur = np.full((m, m), 0.0, dtype=np.float64)
    np.fill_diagonal(hops, 0.0)
    np.fill_diagonal(cost, 0.0)

    for i in range(m):
        for j in range(i + 1, m):
            ce = _canon_edge(nodes[i], nodes[j])
            crec = telemetry.couplers.get(ce)
            if crec is not None and crec.is_operational:
                eps = min(max(crec.two_qubit_error, 1e-9), 0.999)
                # Include static ZZ crosstalk penalty in effective edge infidelity
                zz_pen = 1e-4 * abs(crec.zz_crosstalk_khz)
                edge_neg_log = -math.log(max(1.0 - eps, 1e-9)) + zz_pen
                hops[i, j] = hops[j, i] = 1.0
                cost[i, j] = cost[j, i] = edge_neg_log
                dur[i, j] = dur[j, i] = crec.two_qubit_duration_ns

    # Floyd-Warshall on m x m subgraph
    for k in range(m):
        for i in range(m):
            for j in range(m):
                cand_c = cost[i, k] + cost[k, j]
                if cand_c < cost[i, j]:
                    cost[i, j] = cand_c
                    hops[i, j] = hops[i, k] + hops[k, j]
                    dur[i, j] = dur[i, k] + dur[k, j]
    return hops, cost, dur


def score_qubit_layout_survival_fidelity(
    ir: QuantumIRCircuit,
    physical_layout: Sequence[int],
    telemetry: CalibrationTelemetrySnapshot,
) -> tuple[float, float, int]:
    """Evaluate expected circuit survival fidelity:

    $$F_{\\text{surv}} = \\prod_{q} e^{-t_{\\text{depth}}/T_1(q) - t_{\\text{depth}}/T_2(q)} (1 - \\epsilon_{\\text{RO}}(q)) (1 - \\epsilon_{1Q}(q))^{c_{1Q}} \\prod_{e} (1 - \\epsilon_{2Q}(e))^{k_e}$$
    """
    m = ir.num_qubits
    layout_tup = tuple(int(p) for p in physical_layout)
    if len(layout_tup) != m or len(set(layout_tup)) != m:
        return 0.0, float("inf"), 10**6
    for pq in layout_tup:
        qrec = telemetry.qubits.get(pq)
        if qrec is None or not qrec.is_operational:
            return 0.0, float("inf"), 10**6

    hops, neg_log_2q, edge_dur = _subgraph_shortest_paths(layout_tup, telemetry)
    if np.any(hops >= 1e9):
        return 0.0, float("inf"), 10**6

    one_q_counts = [0] * m
    timeline_ns = [0.0] * m
    total_2q_log_fid = 0.0
    swap_hops = 0

    for inst in ir.instructions:
        if inst.name in ("barrier", "measure", "reset"):
            continue
        qs = inst.qubits
        if len(qs) == 1:
            lq = qs[0]
            pq = layout_tup[lq]
            one_q_counts[lq] += 1
            if inst.name not in ("rz", "p", "z", "s", "sdg", "t", "tdg"):
                timeline_ns[lq] += telemetry.qubits[pq].one_qubit_duration_ns
        elif len(qs) >= 2:
            u, v = qs[0], qs[1]
            h_uv = int(round(hops[u, v]))
            extra_swaps = max(0, h_uv - 1)
            swap_hops += extra_swaps
            # Direct edge = 1 native 2Q gate; each SWAP bridge adds 3 native 2Q gates along extra hops
            gate_mult = 1.0 if extra_swaps == 0 else (1.0 + 3.0 * extra_swaps / max(1, h_uv))
            total_2q_log_fid -= gate_mult * float(neg_log_2q[u, v])
            t_sync = max(timeline_ns[u], timeline_ns[v])
            step_dur = float(edge_dur[u, v]) * gate_mult
            timeline_ns[u] = t_sync + step_dur
            timeline_ns[v] = t_sync + step_dur

    est_depth_ns = max(timeline_ns) if timeline_ns else 64.0
    est_depth_us = max(est_depth_ns * 1e-3, 0.05)

    log_fid = total_2q_log_fid
    for lq in range(m):
        qrec = telemetry.qubits[layout_tup[lq]]
        # T1 & T2 decoherence decay exp(-t / T1 - t / T2)
        log_fid -= est_depth_us / max(qrec.t1_us, 1e-6)
        log_fid -= est_depth_us / max(qrec.t2_us, 1e-6)
        # Readout assignment fidelity & 1Q gate survival
        ro_surv = max(1.0 - qrec.readout_error, 1e-9)
        g1_surv = max(1.0 - qrec.one_qubit_error, 1e-9)
        log_fid += math.log(ro_surv) + one_q_counts[lq] * math.log(g1_surv)
        # Coherent detuning drift penalty: (2*pi * df * t_1Q)^2
        drift_rad = 2.0 * math.pi * abs(qrec.frequency_drift_mhz) * 1e-3 * qrec.one_qubit_duration_ns
        log_fid -= 0.5 * (drift_rad * drift_rad) * max(1, one_q_counts[lq])

    surv_fid = float(math.exp(max(log_fid, -700.0)))
    return surv_fid, float(est_depth_ns), swap_hops


def select_noise_aware_qubit_layout(
    circuit_or_qubits: QuantumIRCircuit | CompiledSubroutine | int,
    telemetry: CalibrationTelemetrySnapshot,
    *,
    max_subgraph_candidates: int = 96,
) -> LayoutSelectionResult:
    """Select the highest-survival-fidelity connected physical qubit layout on `telemetry`."""
    if isinstance(circuit_or_qubits, CompiledSubroutine):
        ir = circuit_or_qubits.ir
    elif isinstance(circuit_or_qubits, QuantumIRCircuit):
        ir = circuit_or_qubits
    else:
        m_q = int(circuit_or_qubits)
        chain = [QuantumInstruction("sx", (q,)) for q in range(m_q)] + [
            QuantumInstruction("cx", (q, q + 1)) for q in range(m_q - 1)
        ]
        ir = QuantumIRCircuit(m_q, chain, name="synthetic_probe")

    m = ir.num_qubits
    adj = telemetry.adjacency_map(operational_only=True)
    if len(adj) < m:
        raise ValueError(
            f"Device '{telemetry.device_name}' has only {len(adj)} operational qubits, fewer than required {m}."
        )

    # Rank physical qubits by single-qubit survival quality + best incident coupler fidelity
    def _qubit_seed_score(q: int) -> float:
        qr = telemetry.qubits[q]
        best_2q = min(
            (
                telemetry.couplers[_canon_edge(q, nb)].two_qubit_error
                for nb in adj.get(q, ())
                if _canon_edge(q, nb) in telemetry.couplers
            ),
            default=0.05,
        )
        return (
            (1.0 - qr.readout_error)
            * (1.0 - best_2q)
            * math.exp(-0.2 / max(qr.t1_us, 1e-3) - 0.2 / max(qr.t2_us, 1e-3))
            * math.exp(-abs(qr.frequency_drift_mhz))
        )

    seed_order = sorted(adj.keys(), key=_qubit_seed_score, reverse=True)
    subgraphs = _enumerate_connected_subgraphs(adj, seed_order, m, max_candidates=max_subgraph_candidates)
    if not subgraphs:
        raise ValueError(f"No connected {m}-qubit operational subgraph found on '{telemetry.device_name}'.")

    # Logical interaction degrees to guide wire assignment when m > 5
    logical_deg = [0] * m
    for inst in ir.instructions:
        if len(inst.qubits) >= 2:
            for q in inst.qubits[:2]:
                logical_deg[q] += 1
    logical_by_deg = sorted(range(m), key=lambda q: logical_deg[q], reverse=True)

    best_layout: tuple[int, ...] | None = None
    best_fid = -1.0
    best_dur = float("inf")
    best_swaps = 10**6
    total_evals = 0

    for sg in subgraphs:
        if m <= 5:
            perms: Sequence[tuple[int, ...]] = list(itertools.permutations(sg))
        else:
            # Degree-matched + reverse-ordered placements inside subgraph
            phys_by_deg = sorted(
                sg,
                key=lambda pq: sum(1 for nb in adj[pq] if nb in sg),
                reverse=True,
            )
            p1 = [0] * m
            for lq, pq in zip(logical_by_deg, phys_by_deg):
                p1[lq] = pq
            perms = [tuple(sg), tuple(reversed(sg)), tuple(p1)]

        for cand_perm in perms:
            total_evals += 1
            fid, dur, sw = score_qubit_layout_survival_fidelity(ir, cand_perm, telemetry)
            if fid > best_fid:
                best_fid = fid
                best_layout = cand_perm
                best_dur = dur
                best_swaps = sw

    assert best_layout is not None
    phys_to_log = {pq: lq for lq, pq in enumerate(best_layout)}
    induced_edges: list[list[int]] = []
    for (u, v), crec in sorted(telemetry.couplers.items()):
        if crec.is_operational and u in phys_to_log and v in phys_to_log:
            lu, lv = phys_to_log[u], phys_to_log[v]
            induced_edges.append([lu, lv])
            induced_edges.append([lv, lu])

    return LayoutSelectionResult(
        physical_qubits=best_layout,
        expected_survival_fidelity=best_fid,
        estimated_duration_ns=best_dur,
        estimated_swap_hops=best_swaps,
        induced_coupling_map=induced_edges,
        candidates_evaluated=total_evals,
    )


# ============================================================================
# 3. Telemetry Drift Metrics & Drift-Aware Cache / Recompilation Manager
# ============================================================================


@dataclass(frozen=True)
class DriftThresholds:
    """User-configurable drift tolerances governing automatic cache invalidation & re-routing."""

    max_rel_t1_drift: float = 0.15
    max_rel_t2_drift: float = 0.15
    max_two_qubit_error_delta: float = 0.01
    max_readout_error_delta: float = 0.02
    max_frequency_drift_mhz: float = 0.5


@dataclass(frozen=True)
class TelemetryDriftReport:
    """Quantitative drift comparison between baseline and live calibration snapshots."""

    baseline_epoch: str
    current_epoch: str
    max_rel_t1_drift: float
    max_rel_t2_drift: float
    max_two_qubit_error_delta: float
    max_readout_error_delta: float
    max_frequency_drift_mhz: float
    has_offline_component: bool
    exceeds_thresholds: bool
    triggered_reasons: tuple[str, ...]


def evaluate_calibration_drift(
    baseline: CalibrationTelemetrySnapshot,
    current: CalibrationTelemetrySnapshot,
    *,
    active_physical_qubits: Sequence[int] | None = None,
    thresholds: DriftThresholds | None = None,
) -> TelemetryDriftReport:
    """Evaluate per-qubit $\\Delta T_1/T_1, \\Delta T_2/T_2$ and per-coupler $\\Delta \\epsilon_{2Q}$ drift."""
    th = thresholds or DriftThresholds()
    scope_qs = set(int(q) for q in active_physical_qubits) if active_physical_qubits is not None else set(baseline.qubits.keys())

    max_dt1 = 0.0
    max_dt2 = 0.0
    max_dro = 0.0
    max_df = 0.0
    offline = False

    for q in scope_qs:
        qb = baseline.qubits.get(q)
        qc = current.qubits.get(q)
        if qb is None or qc is None:
            offline = True
            continue
        if not qc.is_operational:
            offline = True
        max_dt1 = max(max_dt1, abs(qc.t1_us - qb.t1_us) / max(qb.t1_us, 1e-9))
        max_dt2 = max(max_dt2, abs(qc.t2_us - qb.t2_us) / max(qb.t2_us, 1e-9))
        max_dro = max(max_dro, abs(qc.readout_error - qb.readout_error))
        max_df = max(max_df, abs(qc.frequency_drift_mhz - qb.frequency_drift_mhz))

    max_de2q = 0.0
    for (u, v), cb in baseline.couplers.items():
        if u in scope_qs and v in scope_qs:
            cc = current.couplers.get((u, v))
            if cc is None or not cc.is_operational:
                offline = True
                continue
            max_de2q = max(max_de2q, abs(cc.two_qubit_error - cb.two_qubit_error))

    reasons: list[str] = []
    if offline:
        reasons.append("active_qubit_or_coupler_offline")
    if max_dt1 > th.max_rel_t1_drift:
        reasons.append(f"rel_t1_drift={max_dt1:.3f}>{th.max_rel_t1_drift:.3f}")
    if max_dt2 > th.max_rel_t2_drift:
        reasons.append(f"rel_t2_drift={max_dt2:.3f}>{th.max_rel_t2_drift:.3f}")
    if max_de2q > th.max_two_qubit_error_delta:
        reasons.append(f"two_qubit_error_delta={max_de2q:.4f}>{th.max_two_qubit_error_delta:.4f}")
    if max_dro > th.max_readout_error_delta:
        reasons.append(f"readout_error_delta={max_dro:.4f}>{th.max_readout_error_delta:.4f}")
    if max_df > th.max_frequency_drift_mhz:
        reasons.append(f"frequency_drift_mhz={max_df:.3f}>{th.max_frequency_drift_mhz:.3f}")

    return TelemetryDriftReport(
        baseline_epoch=baseline.epoch_id,
        current_epoch=current.epoch_id,
        max_rel_t1_drift=max_dt1,
        max_rel_t2_drift=max_dt2,
        max_two_qubit_error_delta=max_de2q,
        max_readout_error_delta=max_dro,
        max_frequency_drift_mhz=max_df,
        has_offline_component=offline,
        exceeds_thresholds=len(reasons) > 0,
        triggered_reasons=tuple(reasons),
    )


class DriftAwareCompilationManager:
    """Continuous calibration-drift monitor coupled with `SubroutineCache`.

    - Binds compiled subroutines to the calibration epoch and physical subgraph active at compile time.
    - Serves zero-cost cache hits when subsequent telemetry snapshots exhibit only minor jitter.
    - Automatically invalidates stale cache entries, selects a healthier physical qubit subgraph,
      and recompiles whenever live drift crosses `DriftThresholds`.
    """

    def __init__(
        self,
        cache: SubroutineCache | None = None,
        thresholds: DriftThresholds | None = None,
    ) -> None:
        self.cache = cache if cache is not None else GLOBAL_SUBROUTINE_CACHE
        self.thresholds = thresholds or DriftThresholds()
        self._live_telemetry: dict[str, CalibrationTelemetrySnapshot] = {}
        self.recompilations_triggered = 0

    def update_telemetry(self, snapshot: CalibrationTelemetrySnapshot) -> None:
        """Ingest a fresh live calibration telemetry snapshot for `snapshot.device_name`."""
        self._live_telemetry[snapshot.device_name] = snapshot

    def get_telemetry(self, device_name: str) -> CalibrationTelemetrySnapshot:
        if device_name not in self._live_telemetry:
            snap = CalibrationTelemetrySnapshot.from_hardware_snapshot(device_name)
            self._live_telemetry[device_name] = snap
        return self._live_telemetry[device_name]

    def compile(
        self,
        config: TQGConfig | dict[str, Any],
        *,
        telemetry: CalibrationTelemetrySnapshot | None = None,
    ) -> tuple[CompiledSubroutine, dict[str, Any]]:
        """Compile or serve cached subroutine with live telemetry drift validation & auto-rerouting."""
        base_cfg = TQGConfig.from_dict(config.to_dict() if isinstance(config, TQGConfig) else config)
        if telemetry is not None:
            self.update_telemetry(telemetry)
            active_tel = telemetry
        else:
            dev_name = (
                base_cfg.platform.backend_name
                if base_cfg.platform.backend_name != "statevector"
                else "ibm_eagle_patch"
            )
            active_tel = self.get_telemetry(dev_name)

        # Compute logical cache key independent of transient physical routing so cache hits match across jitter
        logical_cfg = TQGConfig.from_dict(base_cfg.to_dict())
        logical_cfg.platform.backend_name = active_tel.device_name
        safe_dev = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in active_tel.device_name)
        cache_key = f"{compute_config_cache_key(logical_cfg)}__{safe_dev}"

        bound_meta = self.cache.get_telemetry_metadata(cache_key)
        drift_report: TelemetryDriftReport | None = None
        invalidated = False

        if bound_meta is not None:
            baseline_snap: CalibrationTelemetrySnapshot = bound_meta["baseline_snapshot"]
            prev_layout: tuple[int, ...] = tuple(bound_meta["physical_qubits"])
            drift_report = evaluate_calibration_drift(
                baseline_snap,
                active_tel,
                active_physical_qubits=prev_layout,
                thresholds=self.thresholds,
            )
            if not drift_report.exceeds_thresholds:
                hit = self.cache.get(cache_key, logical_cfg)
                if hit is not None:
                    status = {
                        "cache_hit": True,
                        "cache_invalidated": False,
                        "recompiled": False,
                        "device_name": active_tel.device_name,
                        "telemetry_epoch": active_tel.epoch_id,
                        "physical_qubits": list(prev_layout),
                        "expected_survival_fidelity": float(bound_meta["expected_survival_fidelity"]),
                        "drift_report": asdict(drift_report),
                    }
                    return hit, status
            else:
                invalidated = self.cache.invalidate(cache_key)
                self.recompilations_triggered += 1

        # Cold miss or drift-triggered recompilation:
        # 1. Synthesize unmapped logical IR first to inspect exact circuit interaction graph
        unmapped_sub = tqg.load_subroutine(base_cfg.algorithm, config=base_cfg).compile(base_cfg)
        layout_res = select_noise_aware_qubit_layout(unmapped_sub.ir, active_tel)

        # 2. Configure topology, basis gates, and subgraph-calibrated noise parameters and compile
        routed_cfg = TQGConfig.from_dict(base_cfg.to_dict())
        avg_1q = float(np.mean([active_tel.qubits[q].one_qubit_error for q in layout_res.physical_qubits]))
        avg_ro = float(np.mean([active_tel.qubits[q].readout_error for q in layout_res.physical_qubits]))
        sub_2q_errs = [
            crec.two_qubit_error
            for (u, v), crec in active_tel.couplers.items()
            if u in layout_res.physical_qubits and v in layout_res.physical_qubits and crec.is_operational
        ]
        avg_2q = float(np.mean(sub_2q_errs)) if sub_2q_errs else 5.0e-3

        routed_cfg.compilation = CompilationConfig(
            optimization_level=max(1, base_cfg.compilation.optimization_level),
            basis_gates=list(active_tel.basis_gates),
            coupling_map=layout_res.induced_coupling_map if len(layout_res.physical_qubits) >= 2 else "all_to_all",
            seed_transpiler=base_cfg.compilation.seed_transpiler,
        )
        routed_cfg.platform = PlatformConfig(
            provider=base_cfg.platform.provider,
            backend_name=active_tel.device_name,
            mode=base_cfg.platform.mode,
            shots=base_cfg.platform.shots,
            seed_simulator=base_cfg.platform.seed_simulator,
            mitigation=base_cfg.platform.mitigation,
            noise=NoiseConfig(
                enabled=base_cfg.platform.noise.enabled,
                one_qubit_depolarizing=avg_1q,
                two_qubit_depolarizing=avg_2q,
                readout_error=avg_ro,
                phase_damping=base_cfg.platform.noise.phase_damping,
            ),
        )

        compiled = tqg.load_subroutine(routed_cfg.algorithm, config=routed_cfg).compile(routed_cfg)
        compiled.diagnostics = {
            **compiled.diagnostics,
            "telemetry_device": active_tel.device_name,
            "telemetry_epoch": active_tel.epoch_id,
            "physical_qubit_layout": list(layout_res.physical_qubits),
            "expected_survival_fidelity": layout_res.expected_survival_fidelity,
            "estimated_swap_hops": layout_res.estimated_swap_hops,
        }

        self.cache.put(cache_key, compiled)
        self.cache.bind_telemetry_metadata(
            cache_key,
            {
                "baseline_snapshot": active_tel,
                "physical_qubits": layout_res.physical_qubits,
                "expected_survival_fidelity": layout_res.expected_survival_fidelity,
                "epoch_id": active_tel.epoch_id,
            },
        )

        status = {
            "cache_hit": False,
            "cache_invalidated": invalidated,
            "recompiled": True,
            "device_name": active_tel.device_name,
            "telemetry_epoch": active_tel.epoch_id,
            "physical_qubits": list(layout_res.physical_qubits),
            "expected_survival_fidelity": layout_res.expected_survival_fidelity,
            "estimated_duration_ns": layout_res.estimated_duration_ns,
            "estimated_swap_hops": layout_res.estimated_swap_hops,
            "drift_report": asdict(drift_report) if drift_report is not None else None,
        }
        return compiled, status


__all__ = [
    "QubitCalibrationRecord",
    "CouplerCalibrationRecord",
    "CalibrationTelemetrySnapshot",
    "LayoutSelectionResult",
    "score_qubit_layout_survival_fidelity",
    "select_noise_aware_qubit_layout",
    "DriftThresholds",
    "TelemetryDriftReport",
    "evaluate_calibration_drift",
    "DriftAwareCompilationManager",
]
