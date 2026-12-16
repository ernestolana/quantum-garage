"""Content-Addressed Compilation Cache for The Quantum Garage (Item 19a).

Hashes canonical ``(algorithm, language, parameters, hyperparameters, compilation)`` specs with
SHA-256 and caches ``QuantumIRCircuit`` artifacts in an in-memory LRU dictionary plus optional
on-disk JSON directory, avoiding redundant synthesis across repeated sweeps and pipelines.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from typing import Any
import sympy as sp

from tqg.config import TQGConfig
from tqg.core.ir import AncillaContract, ParamValue, QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine


def _canonicalize_obj(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, sp.Basic):
        return f"sympy:{obj}"
    if hasattr(obj, "to_spec_list") and hasattr(obj, "num_qubits"):
        return {"__pauli_ham__": True, "num_qubits": obj.num_qubits, "terms": obj.to_spec_list()}
    if hasattr(obj, "to_pauli_hamiltonian"):
        ph = obj.to_pauli_hamiltonian()
        return {"__ferm_ham__": True, "num_qubits": ph.num_qubits, "terms": ph.to_spec_list()}
    if isinstance(obj, dict):
        return {str(k): _canonicalize_obj(v) for k, v in sorted(obj.items(), key=lambda x: str(x[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_obj(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return repr(obj)


def compute_config_cache_key(config: TQGConfig) -> str:
    """Compute a deterministic SHA-256 hex digest for the compilation-relevant fields of ``config``."""
    params_clean = {
        k: v
        for k, v in config.parameters.items()
        if k not in ("initial_state", "observables") or config.parameters.get("embed_initial_state")
    }
    payload = {
        "algorithm": config.algorithm,
        "language": _canonicalize_obj(config.language.__dict__),
        "parameters": _canonicalize_obj(params_clean),
        "hyperparameters": _canonicalize_obj(config.hyperparameters),
        "compilation": _canonicalize_obj(config.compilation.__dict__),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _serialize_param(p: ParamValue) -> Any:
    return float(p) if isinstance(p, (int, float)) else {"__sym__": str(p)}


def _deserialize_param(val: Any) -> ParamValue:
    if isinstance(val, dict) and "__sym__" in val:
        ex = sp.sympify(val["__sym__"])
        return float(ex.evalf()) if not ex.free_symbols else ex
    return float(val)


def ir_to_json_dict(ir: QuantumIRCircuit) -> dict[str, Any]:
    return {
        "num_qubits": ir.num_qubits,
        "global_phase": _serialize_param(ir.global_phase),
        "num_clbits": ir.num_clbits,
        "data_qubits": list(ir.data_qubits),
        "ancilla_contract": {
            "ancilla_qubits": list(ir.ancilla_contract.ancilla_qubits),
            "post_select_state": ir.ancilla_contract.post_select_state,
            "subnormalization": ir.ancilla_contract.subnormalization,
            "discard_qubits": list(ir.ancilla_contract.discard_qubits),
        },
        "name": ir.name,
        "metadata": _canonicalize_obj(ir.metadata),
        "instructions": [
            {
                "name": i.name,
                "qubits": list(i.qubits),
                "params": [_serialize_param(p) for p in i.params],
                "clbits": list(i.clbits),
            }
            for i in ir.instructions
        ],
    }


def ir_from_json_dict(data: dict[str, Any]) -> QuantumIRCircuit:
    ac = data["ancilla_contract"]
    insts = [
        QuantumInstruction(
            name=d["name"],
            qubits=tuple(d["qubits"]),
            params=tuple(_deserialize_param(p) for p in d["params"]),
            clbits=tuple(d["clbits"]),
        )
        for d in data["instructions"]
    ]
    return QuantumIRCircuit(
        num_qubits=int(data["num_qubits"]),
        instructions=insts,
        global_phase=_deserialize_param(data["global_phase"]),
        num_clbits=int(data["num_clbits"]),
        data_qubits=tuple(data["data_qubits"]),
        ancilla_contract=AncillaContract(
            ancilla_qubits=tuple(ac["ancilla_qubits"]),
            post_select_state=ac["post_select_state"],
            subnormalization=float(ac["subnormalization"]),
            discard_qubits=tuple(ac.get("discard_qubits", ())),
        ),
        name=str(data["name"]),
        metadata=dict(data.get("metadata", {})),
    )


class SubroutineCache:
    """Two-tier in-memory LRU + optional disk directory cache for ``CompiledSubroutine``."""

    def __init__(self, max_memory_entries: int = 256, disk_dir: str | Path | None = None) -> None:
        self.max_memory_entries = max_memory_entries
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._mem: OrderedDict[str, CompiledSubroutine] = OrderedDict()
        self._telemetry_bindings: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def clear(self) -> None:
        self._mem.clear()
        self._telemetry_bindings.clear()
        self.hits = 0
        self.misses = 0
        self.invalidations = 0

    def invalidate(self, key: str) -> bool:
        """Evict `key` from both in-memory LRU and on-disk cache directory."""
        removed = False
        if key in self._mem:
            del self._mem[key]
            removed = True
        self._telemetry_bindings.pop(key, None)
        if self.disk_dir is not None:
            f = self.disk_dir / f"{key}.json"
            if f.exists():
                f.unlink()
                removed = True
        if removed:
            self.invalidations += 1
        return removed

    def bind_telemetry_metadata(self, key: str, metadata: dict[str, Any]) -> None:
        """Associate calibration epoch, baseline telemetry, and physical layout with cached `key`."""
        self._telemetry_bindings[key] = dict(metadata)

    def get_telemetry_metadata(self, key: str) -> dict[str, Any] | None:
        """Retrieve calibration telemetry metadata bound to `key`, if any."""
        return self._telemetry_bindings.get(key)

    def get(self, key: str, config: TQGConfig) -> CompiledSubroutine | None:
        if key in self._mem:
            self._mem.move_to_end(key)
            self.hits += 1
            cached = self._mem[key]
            return CompiledSubroutine(
                name=config.name,
                algorithm_slug=cached.algorithm_slug,
                source_language=cached.source_language,
                ir=cached.ir,
                native_artifact=cached.native_artifact,
                language_config=config.language,
                compilation_config=config.compilation,
                ensemble_circuits=cached.ensemble_circuits,
                diagnostics={**cached.diagnostics, "cache_hit": "memory"},
            )

        if self.disk_dir is not None:
            f = self.disk_dir / f"{key}.json"
            if f.exists():
                raw = json.loads(f.read_text(encoding="utf-8"))
                ir = ir_from_json_dict(raw["ir"])
                sub = CompiledSubroutine(
                    name=config.name,
                    algorithm_slug=raw["algorithm_slug"],
                    source_language=raw["source_language"],
                    ir=ir,
                    language_config=config.language,
                    compilation_config=config.compilation,
                    diagnostics={**raw.get("diagnostics", {}), "cache_hit": "disk"},
                )
                self._mem[key] = sub
                self.hits += 1
                return sub

        self.misses += 1
        return None

    def put(self, key: str, subroutine: CompiledSubroutine) -> None:
        self._mem[key] = subroutine
        self._mem.move_to_end(key)
        while len(self._mem) > self.max_memory_entries:
            self._mem.popitem(last=False)

        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            scalar_diag = {
                k: v for k, v in subroutine.diagnostics.items() if isinstance(v, (str, int, float, bool))
            }
            payload = {
                "algorithm_slug": subroutine.algorithm_slug,
                "source_language": subroutine.source_language,
                "ir": ir_to_json_dict(subroutine.ir),
                "diagnostics": scalar_diag,
            }
            (self.disk_dir / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")


GLOBAL_SUBROUTINE_CACHE = SubroutineCache()
