"""Asynchronous Cloud & Simulator Hardware Job Lifecycle Manager (Item 11).

Provides persistent, JSON-serializable ``HardwareJobHandle`` objects supporting non-blocking
submission, status polling, cancellation, disk checkpointing/recovery across process restarts,
and result retrieval.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any
import uuid

import tqg
from tqg.config import TQGConfig
from tqg.execution.runner import ExecutionResult

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tqg_hw_job")
_LIVE_FUTURES: dict[str, Future[ExecutionResult]] = {}


@dataclass
class HardwareJobHandle:
    """Asynchronous, checkpointable handle to a submitted quantum execution job."""

    job_id: str
    provider: str
    backend_name: str
    submitted_at: float
    config_dict: dict[str, Any]
    state: str = "QUEUED"
    result_summary: dict[str, Any] | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def status(self) -> str:
        """Poll live execution status (``QUEUED``, ``RUNNING``, ``COMPLETED``, ``CANCELLED``, ``FAILED``)."""
        fut = _LIVE_FUTURES.get(self.job_id)
        if fut is not None:
            if fut.cancelled():
                self.state = "CANCELLED"
            elif fut.done():
                exc = fut.exception()
                if exc is not None:
                    self.state = "FAILED"
                    self.error_message = str(exc)
                else:
                    self.state = "COMPLETED"
                    res = fut.result()
                    self.result_summary = _serialize_result(res)
            elif fut.running():
                self.state = "RUNNING"
        return self.state

    def cancel(self) -> bool:
        """Attempt to cancel a queued job before completion."""
        fut = _LIVE_FUTURES.get(self.job_id)
        if fut is not None and fut.cancel():
            self.state = "CANCELLED"
            return True
        return False

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        """Block until the job completes and return the serialized result dictionary."""
        fut = _LIVE_FUTURES.get(self.job_id)
        if fut is not None:
            res = fut.result(timeout=timeout)
            self.state = "COMPLETED"
            self.result_summary = _serialize_result(res)
            return self.result_summary
        if self.state == "COMPLETED" and self.result_summary is not None:
            return self.result_summary
        # Re-execute deterministically if loaded from a checkpoint before completion
        cfg = TQGConfig.from_dict(self.config_dict)
        res = tqg.run(cfg)
        self.state = "COMPLETED"
        self.result_summary = _serialize_result(res)
        return self.result_summary

    def save(self, path: str | Path) -> Path:
        """Persist job handle and any completed results to JSON on disk."""
        self.status()
        p = Path(path)
        payload = {
            "job_id": self.job_id,
            "provider": self.provider,
            "backend_name": self.backend_name,
            "submitted_at": self.submitted_at,
            "config_dict": self.config_dict,
            "state": self.state,
            "result_summary": self.result_summary,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> HardwareJobHandle:
        """Restore a persisted ``HardwareJobHandle`` from disk."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _serialize_result(res: ExecutionResult) -> dict[str, Any]:
    return {
        "subroutine_name": res.subroutine_name,
        "algorithm": res.algorithm,
        "executed_language": res.executed_language,
        "mode": res.mode,
        "fidelity_vs_exact": res.fidelity_vs_exact,
        "l2_error_vs_exact": res.l2_error_vs_exact,
        "post_selection_probability": res.post_selection_probability,
        "expectation_values": res.expectation_values,
        "unmitigated_expectation_values": res.unmitigated_expectation_values,
        "counts": res.counts,
        "resources": res.resources,
    }


def submit_async(config: TQGConfig | dict[str, Any]) -> HardwareJobHandle:
    """Submit a quantum execution job asynchronously and return a ``HardwareJobHandle``."""
    cfg = config if isinstance(config, TQGConfig) else TQGConfig.from_dict(config)
    cfg.validate()
    job_id = f"tqg-job-{uuid.uuid4().hex[:12]}"

    # Ensure Hamiltonian inside config_dict is JSON-serializable
    cfg_dict = cfg.to_dict()
    ham_obj = cfg.parameters.get("hamiltonian")
    if hasattr(ham_obj, "to_spec_list") and hasattr(ham_obj, "num_qubits"):
        cfg_dict["parameters"]["hamiltonian"] = {
            "num_qubits": ham_obj.num_qubits,
            "terms": ham_obj.to_spec_list(),
        }

    fut = _EXECUTOR.submit(tqg.run, cfg)
    _LIVE_FUTURES[job_id] = fut
    return HardwareJobHandle(
        job_id=job_id,
        provider=cfg.platform.provider,
        backend_name=cfg.platform.backend_name,
        submitted_at=time.time(),
        config_dict=cfg_dict,
    )
