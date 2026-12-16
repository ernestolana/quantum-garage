"""Language-Neutral Foreign Plugin Binary/JSON Wire ABI & Subprocess Adapter (Frontier 4).

Defines a deterministic, checksummed wire envelope (``TQGWireEnvelope``) so external binaries,
C++/CUDA-Q executables, Rust/Julia runtimes, Q# compilers, or WASI modules can plug directly into
``LanguageRegistry`` and ``HamiltonianSimulation.register_engine`` over ``stdin``/``stdout`` IPC
without coupling to Python internal object layouts.

Binary Frame Format (Big-Endian):
- Bytes ``0..3``:  Magic ``b"TQGW"``
- Byte  ``4``:     Protocol version ``1``
- Byte  ``5``:     ``WireMessageType`` uint8 enum
- Bytes ``6..7``:  Reserved uint16 flags (``0``)
- Bytes ``8..11``: Payload byte length ``L`` (uint32)
- Bytes ``12..12+L-1``: Canonical UTF-8 JSON payload
- Bytes ``12+L..15+L``: IEEE CRC32 checksum (uint32) over bytes ``0..12+L-1``
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import IntEnum
import json
import struct
import subprocess
from typing import Any, Callable, Sequence
import zlib
import numpy as np

from tqg.algorithms.approximation_simulation.hamiltonian_simulation.subroutine import (
    HamiltonianSimulation,
)
from tqg.config import CompilationConfig, PlatformConfig, TQGConfig
from tqg.core.ir import AncillaContract, QuantumInstruction, QuantumIRCircuit
from tqg.core.subroutine import CompiledSubroutine
from tqg.languages.base import LanguagePlugin, LanguageRegistry

WIRE_MAGIC = b"TQGW"
WIRE_VERSION = 1
_HEADER_STRUCT = struct.Struct(">4sBBHI")
_CRC_STRUCT = struct.Struct(">I")


class WireMessageType(IntEnum):
    HANDSHAKE = 1
    COMPILE_REQUEST = 2
    COMPILE_RESPONSE = 3
    OPTIMIZE_REQUEST = 4
    OPTIMIZE_RESPONSE = 5
    EXECUTE_REQUEST = 6
    EXECUTE_RESPONSE = 7
    ERROR = 255


@dataclass(frozen=True)
class TQGWireEnvelope:
    """Decoded wire frame exchanged across the TQG Foreign Plugin ABI."""

    msg_type: WireMessageType
    payload: dict[str, Any]
    version: int = WIRE_VERSION
    flags: int = 0


# ===========================================================================
# 1. Canonical IR & Array Wire Serializers
# ===========================================================================


def ir_to_wire_dict(ir: QuantumIRCircuit) -> dict[str, Any]:
    """Serialize a ``QuantumIRCircuit`` into a language-neutral JSON-compatible dictionary."""
    return {
        "name": ir.name,
        "num_qubits": ir.num_qubits,
        "num_clbits": ir.num_clbits,
        "global_phase": float(ir.global_phase) if isinstance(ir.global_phase, (int, float)) else str(ir.global_phase),
        "data_qubits": list(ir.data_qubits) if ir.data_qubits is not None else None,
        "ancilla_contract": {
            "ancilla_qubits": list(ir.ancilla_contract.ancilla_qubits),
            "post_select_state": ir.ancilla_contract.post_select_state,
            "subnormalization": float(ir.ancilla_contract.subnormalization),
        },
        "instructions": [
            {
                "name": inst.name,
                "qubits": list(inst.qubits),
                "params": [float(p) if isinstance(p, (int, float)) else str(p) for p in inst.params],
                "clbits": list(inst.clbits),
            }
            for inst in ir.instructions
        ],
    }


def wire_dict_to_ir(data: dict[str, Any]) -> QuantumIRCircuit:
    """Deserialize a ``QuantumIRCircuit`` from its Foreign Plugin ABI dictionary."""
    import sympy

    def _parse_param(val: Any) -> Any:
        if isinstance(val, (int, float)):
            return float(val)
        return sympy.sympify(str(val))

    ac_raw = data.get("ancilla_contract") or {}
    ac = AncillaContract(
        ancilla_qubits=tuple(int(q) for q in ac_raw.get("ancilla_qubits", ())),
        post_select_state=ac_raw.get("post_select_state"),
        subnormalization=float(ac_raw.get("subnormalization", 1.0)),
    )
    insts = [
        QuantumInstruction(
            name=str(item["name"]),
            qubits=tuple(int(q) for q in item["qubits"]),
            params=tuple(_parse_param(p) for p in item.get("params", ())),
            clbits=tuple(int(c) for c in item.get("clbits", ())),
        )
        for item in data.get("instructions", ())
    ]
    dq = data.get("data_qubits")
    gp_raw = data.get("global_phase", 0.0)
    gp = float(gp_raw) if isinstance(gp_raw, (int, float)) else sympy.sympify(str(gp_raw))
    return QuantumIRCircuit(
        num_qubits=int(data["num_qubits"]),
        instructions=insts,
        global_phase=gp,
        num_clbits=int(data.get("num_clbits", 0)),
        data_qubits=tuple(int(q) for q in dq) if dq is not None else None,
        ancilla_contract=ac,
        name=str(data.get("name", "foreign_subroutine")),
    )


def encode_complex_array_b64(arr: np.ndarray) -> dict[str, Any]:
    """Encode a ``complex128`` NumPy array deterministically as little-endian float64 base64."""
    c_arr = np.ascontiguousarray(arr, dtype=np.complex128)
    raw = c_arr.view(np.float64).astype("<f8").tobytes()
    return {
        "dtype": "complex128",
        "shape": list(c_arr.shape),
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }


def decode_complex_array_b64(obj: dict[str, Any]) -> np.ndarray:
    """Decode a ``complex128`` NumPy array from its wire representation."""
    raw = base64.b64decode(obj["data_b64"])
    floats = np.frombuffer(raw, dtype="<f8").copy()
    return floats.view(np.complex128).reshape(tuple(int(x) for x in obj["shape"]))


# ===========================================================================
# 2. Binary Frame Encoder / Decoder with IEEE CRC32 Validation
# ===========================================================================


def encode_wire_packet(msg_type: WireMessageType, payload: dict[str, Any], flags: int = 0) -> bytes:
    """Pack a ``TQGWireEnvelope`` into a binary CRC32-protected wire frame."""
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header = _HEADER_STRUCT.pack(WIRE_MAGIC, WIRE_VERSION, int(msg_type), int(flags), len(body))
    frame_no_crc = header + body
    crc = zlib.crc32(frame_no_crc) & 0xFFFFFFFF
    return frame_no_crc + _CRC_STRUCT.pack(crc)


def decode_wire_packet(packet: bytes) -> TQGWireEnvelope:
    """Unpack and verify a binary ``TQGWireEnvelope`` frame."""
    min_len = _HEADER_STRUCT.size + _CRC_STRUCT.size
    if len(packet) < min_len:
        raise ValueError(f"Truncated TQG wire packet ({len(packet)} bytes < {min_len}).")
    magic, version, raw_type, flags, body_len = _HEADER_STRUCT.unpack_from(packet, 0)
    if magic != WIRE_MAGIC:
        raise ValueError(f"Invalid TQG wire magic {magic!r}; expected {WIRE_MAGIC!r}.")
    if version != WIRE_VERSION:
        raise ValueError(f"Unsupported TQG wire version {version}; expected {WIRE_VERSION}.")
    expected_total = _HEADER_STRUCT.size + body_len + _CRC_STRUCT.size
    if len(packet) != expected_total:
        raise ValueError(f"Wire packet length mismatch: got {len(packet)}, header declared {expected_total}.")

    frame_no_crc = packet[:-4]
    (declared_crc,) = _CRC_STRUCT.unpack_from(packet, len(packet) - 4)
    actual_crc = zlib.crc32(frame_no_crc) & 0xFFFFFFFF
    if actual_crc != declared_crc:
        raise ValueError(f"TQG wire CRC32 mismatch: got 0x{actual_crc:08x}, expected 0x{declared_crc:08x}.")

    body_bytes = packet[_HEADER_STRUCT.size : _HEADER_STRUCT.size + body_len]
    payload = json.loads(body_bytes.decode("utf-8"))
    return TQGWireEnvelope(
        msg_type=WireMessageType(raw_type),
        payload=payload,
        version=version,
        flags=flags,
    )


# ===========================================================================
# 3. Subprocess Foreign Language Plugin & Engine Adapter
# ===========================================================================


class SubprocessLanguagePlugin(LanguagePlugin):
    """Language-neutral adapter communicating with an external foreign binary or script
    via ``TQGWireEnvelope`` frames over ``stdin``/``stdout``.
    """

    def __init__(self, name: str, command: Sequence[str], timeout_s: float = 30.0) -> None:
        self.name = name.lower().strip()
        self.command = [str(c) for c in command]
        self.timeout_s = float(timeout_s)

    def _rpc(self, msg_type: WireMessageType, payload: dict[str, Any]) -> TQGWireEnvelope:
        req_bytes = encode_wire_packet(msg_type, payload)
        proc = subprocess.run(
            self.command,
            input=req_bytes,
            capture_output=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Foreign plugin '{self.name}' exited with code {proc.returncode}: {err_txt}")
        env = decode_wire_packet(proc.stdout)
        if env.msg_type == WireMessageType.ERROR:
            raise RuntimeError(f"Foreign plugin '{self.name}' returned error: {env.payload.get('message')}")
        return env

    def is_available(self) -> bool:
        try:
            env = self._rpc(WireMessageType.HANDSHAKE, {"protocol": "tqg-wire-v1"})
            return bool(env.payload.get("available", True))
        except Exception:
            return False

    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        if isinstance(circuit, QuantumIRCircuit):
            env = self._rpc(
                WireMessageType.OPTIMIZE_REQUEST,
                {
                    "ir": ir_to_wire_dict(circuit),
                    "compilation": {
                        "optimization_level": compilation.optimization_level,
                        "basis_gates": compilation.basis_gates,
                    },
                },
            )
            return wire_dict_to_ir(env.payload["ir"])
        return circuit

    def compile_config(self, config: TQGConfig) -> CompiledSubroutine:
        env = self._rpc(WireMessageType.COMPILE_REQUEST, {"config": config.to_dict()})
        ir = wire_dict_to_ir(env.payload["ir"])
        native = env.payload.get("native_artifact", ir)
        return CompiledSubroutine(
            name=config.name,
            algorithm_slug=config.algorithm,
            source_language=self.name,
            ir=ir,
            native_artifact=native,
            language_config=config.language,
            compilation_config=config.compilation,
            diagnostics=dict(env.payload.get("metadata", {})),
        )

    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "ir": ir_to_wire_dict(subroutine.ir),
            "mode": platform.mode,
            "shots": platform.shots,
            "seed": platform.seed_simulator,
            "endianness": endianness,
        }
        if isinstance(initial_state, np.ndarray):
            req["initial_state_b64"] = encode_complex_array_b64(initial_state)
        elif isinstance(initial_state, str):
            req["initial_state_bitstring"] = initial_state
        _ = observables

        env = self._rpc(WireMessageType.EXECUTE_REQUEST, req)
        out: dict[str, Any] = {
            "counts": env.payload.get("counts"),
            "expectation_values": env.payload.get("expectation_values"),
            "metadata": env.payload.get("metadata", {"backend": f"foreign:{self.name}"}),
        }
        if "statevector_b64" in env.payload and env.payload["statevector_b64"] is not None:
            out["statevector"] = decode_complex_array_b64(env.payload["statevector_b64"])
        return out


def register_foreign_language_plugin(
    name: str,
    command: Sequence[str],
    *,
    register_hamiltonian_engine: bool = True,
    timeout_s: float = 30.0,
) -> SubprocessLanguagePlugin:
    """Register an external foreign binary/process into ``LanguageRegistry`` (and optionally
    ``HamiltonianSimulation.register_engine``).
    """
    plugin = SubprocessLanguagePlugin(name=name, command=command, timeout_s=timeout_s)
    LanguageRegistry.register(plugin)
    if register_hamiltonian_engine:
        HamiltonianSimulation.register_engine(plugin.name, plugin.compile_config)
    return plugin


def handle_wire_request_bytes(
    raw_input: bytes,
    handler_fn: Callable[[TQGWireEnvelope], tuple[WireMessageType, dict[str, Any]]],
) -> bytes:
    """Helper for foreign worker executables to decode ``stdin`` bytes, dispatch ``handler_fn``,
    and return a CRC32-framed binary response packet.
    """
    try:
        req = decode_wire_packet(raw_input)
        resp_type, resp_payload = handler_fn(req)
        return encode_wire_packet(resp_type, resp_payload)
    except Exception as exc:
        return encode_wire_packet(WireMessageType.ERROR, {"message": str(exc)})
