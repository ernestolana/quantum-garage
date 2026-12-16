"""Zero-Copy Native Rust Core Bridge & Transparent Python Fallback (`tqg.native_accel`).

Binds the compiled zero-dependency multithreaded Rust library `crates/tqg_core` (`cdylib`)
via `ctypes` over contiguous NumPy buffers, while preserving a 100% functional pure-Python
execution path (`HAS_NATIVE_RUST_CORE` + `force_python` differential-testing toggle).

Accelerated quantum compilation & simulation hot paths:
1. SIMD / `u64` Bit-Packed Stabilizer Tableau & Clifford Pauli Engine (1,000+ qubits sub-ms).
2. Multithreaded Heisenberg Pauli-Generator Backpropagation, `u64` GF(2) RREF / Phase-Polynomial
   Synthesis, and Gate Peephole Optimization (100+ qubit equivalence & ZX T-count reduction).
3. Multithreaded CSR Tanner-Graph `BP-OSD` Syndrome Decoder & CSS Memory Monte-Carlo Runner.
4. Multithreaded `complex128` Statevector Evolution & Parallel $6^K$ Circuit-Knitting Evaluator.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence
import numpy as np

from tqg.core.ir import QuantumInstruction, QuantumIRCircuit
from tqg.core.operators import PauliHamiltonian

# ============================================================================
# Shared Library Discovery & ABI Signatures
# ============================================================================


def _platform_lib_names() -> tuple[str, ...]:
    if sys.platform.startswith("win"):
        return ("tqg_core.dll", "libtqg_core.dll")
    if sys.platform == "darwin":
        return ("libtqg_core.dylib", "tqg_core.dylib")
    return ("libtqg_core.so", "tqg_core.so")


def _candidate_lib_paths() -> list[Path]:
    candidates: list[Path] = []
    env_override = os.environ.get("TQG_RUST_CORE_LIB")
    if env_override:
        candidates.append(Path(env_override))

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parents[1]
    for name in _platform_lib_names():
        candidates.append(pkg_dir / "_native" / name)
        candidates.append(repo_root / "crates" / "tqg_core" / "target" / "release" / name)
        candidates.append(repo_root / "crates" / "tqg_core" / "target" / "debug" / name)
    return candidates


_RUST_LIB: ctypes.CDLL | None = None
_RUST_LIB_PATH: str | None = None

_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_c_u32_p = ctypes.POINTER(ctypes.c_uint32)
_c_i32_p = ctypes.POINTER(ctypes.c_int32)
_c_u64_p = ctypes.POINTER(ctypes.c_uint64)
_c_usize_p = ctypes.POINTER(ctypes.c_size_t)
_c_f64_p = ctypes.POINTER(ctypes.c_double)


def _bind_abi(lib: ctypes.CDLL) -> None:
    lib.tqg_rust_core_version.argtypes = []
    lib.tqg_rust_core_version.restype = ctypes.c_uint32

    lib.tqg_rust_num_threads.argtypes = []
    lib.tqg_rust_num_threads.restype = ctypes.c_uint32

    lib.tqg_stabilizer_evolve_and_eval.argtypes = [
        ctypes.c_size_t,  # num_qubits
        _c_u8_p,          # init_bits
        _c_u8_p,          # opcodes
        _c_u32_p,         # q0
        _c_u32_p,         # q1
        ctypes.c_size_t,  # num_ops
        ctypes.c_size_t,  # num_observables
        _c_usize_p,       # obs_term_offsets
        _c_f64_p,         # term_coeffs
        _c_usize_p,       # term_pauli_offsets
        _c_u32_p,         # term_qubits
        _c_u8_p,          # term_kinds
        _c_f64_p,         # expvals_out
        _c_u64_p,         # stabilizer_weight_out
        _c_u8_p,          # tableau_out
    ]
    lib.tqg_stabilizer_evolve_and_eval.restype = ctypes.c_int32

    lib.tqg_verify_heisenberg_equivalence.argtypes = [
        ctypes.c_size_t,  # num_qubits
        _c_u8_p, _c_u32_p, _c_u32_p, _c_f64_p, ctypes.c_size_t,
        _c_u8_p, _c_u32_p, _c_u32_p, _c_f64_p, ctypes.c_size_t,
        ctypes.c_size_t,  # max_terms
        ctypes.c_double,  # atol
        _c_f64_p,         # max_diff_out
    ]
    lib.tqg_verify_heisenberg_equivalence.restype = ctypes.c_int32

    lib.tqg_pauli_propagation_eval.argtypes = [
        ctypes.c_size_t,  # num_qubits
        _c_u8_p,          # init_bits
        _c_u8_p, _c_u32_p, _c_u32_p, _c_f64_p, ctypes.c_size_t,
        ctypes.c_size_t,  # max_weight
        ctypes.c_double,  # min_coeff
        ctypes.c_size_t,  # num_observables
        _c_usize_p, _c_f64_p, _c_usize_p, _c_u32_p, _c_u8_p,
        _c_f64_p,         # expvals_out
    ]
    lib.tqg_pauli_propagation_eval.restype = ctypes.c_int32

    lib.tqg_gf2_rref.argtypes = [
        _c_u8_p, ctypes.c_size_t, ctypes.c_size_t,
        _c_u8_p, _c_i32_p, _c_usize_p,
    ]
    lib.tqg_gf2_rref.restype = ctypes.c_int32

    lib.tqg_optimize_phase_poly_zone.argtypes = [
        ctypes.c_size_t,
        _c_u8_p, _c_u32_p, _c_u32_p, _c_f64_p, _c_f64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _c_u8_p, _c_u32_p, _c_u32_p, _c_f64_p,
        _c_usize_p, _c_f64_p,
    ]
    lib.tqg_optimize_phase_poly_zone.restype = ctypes.c_int32

    lib.tqg_peephole_optimize.argtypes = [
        _c_u8_p, _c_u64_p, _c_u64_p, _c_f64_p,
        ctypes.c_size_t, ctypes.c_size_t,
        _c_usize_p, _c_f64_p, _c_usize_p,
    ]
    lib.tqg_peephole_optimize.restype = ctypes.c_int32

    lib.tqg_bp_osd_decode.argtypes = [
        _c_u8_p, ctypes.c_size_t, ctypes.c_size_t,
        _c_u8_p, ctypes.c_size_t,
        ctypes.c_double, ctypes.c_size_t, ctypes.c_double, ctypes.c_size_t,
        _c_u8_p,
    ]
    lib.tqg_bp_osd_decode.restype = ctypes.c_int32

    lib.tqg_css_memory_decode_batch.argtypes = [
        _c_u8_p, ctypes.c_size_t,
        _c_u8_p, ctypes.c_size_t,
        _c_u8_p, _c_u8_p, ctypes.c_size_t, ctypes.c_size_t,
        _c_u8_p, _c_u8_p, ctypes.c_size_t,
        ctypes.c_double, ctypes.c_size_t, ctypes.c_double, ctypes.c_size_t,
        _c_usize_p,
    ]
    lib.tqg_css_memory_decode_batch.restype = ctypes.c_int32

    lib.tqg_statevector_evolve.argtypes = [
        _c_f64_p, ctypes.c_size_t,
        _c_u8_p, _c_u32_p, _c_u32_p, _c_f64_p, ctypes.c_size_t,
    ]
    lib.tqg_statevector_evolve.restype = ctypes.c_int32

    lib.tqg_knit_evaluate_bipartite.argtypes = [
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        _c_f64_p, _c_f64_p,
        _c_u8_p, _c_u8_p, _c_u32_p, _c_u32_p, _c_u32_p, _c_f64_p, ctypes.c_size_t,
        ctypes.c_size_t, _c_f64_p,
        _c_usize_p, _c_u32_p, _c_u8_p,
        _c_usize_p, _c_u32_p, _c_u8_p,
        _c_f64_p,
    ]
    lib.tqg_knit_evaluate_bipartite.restype = ctypes.c_int32


def reload_native_core() -> bool:
    """Attempt to load (or reload) the compiled `tqg_core` shared library."""
    global _RUST_LIB, _RUST_LIB_PATH, HAS_NATIVE_RUST_CORE
    for cand in _candidate_lib_paths():
        if cand.exists() and cand.is_file():
            try:
                loaded = ctypes.CDLL(str(cand))
                _bind_abi(loaded)
                if loaded.tqg_rust_core_version() >= 1800:
                    _RUST_LIB = loaded
                    _RUST_LIB_PATH = str(cand)
                    HAS_NATIVE_RUST_CORE = True
                    return True
            except OSError:
                continue
    _RUST_LIB = None
    _RUST_LIB_PATH = None
    HAS_NATIVE_RUST_CORE = False
    return False


HAS_NATIVE_RUST_CORE: bool = False
FORCE_PYTHON_FALLBACK: bool = False
reload_native_core()


def set_force_python(enabled: bool) -> None:
    """Globally toggle pure-Python fallback mode for differential testing."""
    global FORCE_PYTHON_FALLBACK
    FORCE_PYTHON_FALLBACK = bool(enabled)


@contextmanager
def use_python_fallback(enabled: bool = True) -> Iterator[None]:
    """Context manager temporarily forcing pure-Python execution for differential validation."""
    global FORCE_PYTHON_FALLBACK
    prev = FORCE_PYTHON_FALLBACK
    FORCE_PYTHON_FALLBACK = bool(enabled)
    try:
        yield
    finally:
        FORCE_PYTHON_FALLBACK = prev


def _use_rust(force_python: bool) -> bool:
    return HAS_NATIVE_RUST_CORE and (_RUST_LIB is not None) and not (force_python or FORCE_PYTHON_FALLBACK)


def native_core_info() -> dict[str, Any]:
    """Return runtime status and thread-pool metadata for the compiled Rust core."""
    return {
        "has_native_rust_core": HAS_NATIVE_RUST_CORE,
        "force_python": FORCE_PYTHON_FALLBACK,
        "library_path": _RUST_LIB_PATH,
        "abi_version": int(_RUST_LIB.tqg_rust_core_version()) if _RUST_LIB is not None else None,
        "worker_threads": int(_RUST_LIB.tqg_rust_num_threads()) if _RUST_LIB is not None else 1,
    }


def _ptr_u8(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_u8_p) if arr.size > 0 else ctypes.cast(0, _c_u8_p)


def _ptr_u32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_u32_p) if arr.size > 0 else ctypes.cast(0, _c_u32_p)


def _ptr_i32(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_i32_p) if arr.size > 0 else ctypes.cast(0, _c_i32_p)


def _ptr_u64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_u64_p) if arr.size > 0 else ctypes.cast(0, _c_u64_p)


def _ptr_usize(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_usize_p) if arr.size > 0 else ctypes.cast(0, _c_usize_p)


def _ptr_f64(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_c_f64_p) if arr.size > 0 else ctypes.cast(0, _c_f64_p)


# ============================================================================
# Shared Sparse Observable Packing Helper
# ============================================================================

_PAULI_KIND_CODE = {"X": 1, "Y": 2, "Z": 3}


def _pack_observables(
    observables: Sequence[Any],
    endianness: str = "big",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_offsets = [0]
    coeffs: list[float] = []
    pauli_offsets = [0]
    p_qubits: list[int] = []
    p_kinds: list[int] = []

    for obs in observables:
        pham = PauliHamiltonian.from_any(obs, endianness=endianness)
        for t in pham.terms:
            coeffs.append(float(t.coeff.real))
            for q, sym in t.paulis:
                if sym in _PAULI_KIND_CODE:
                    p_qubits.append(int(q))
                    p_kinds.append(_PAULI_KIND_CODE[sym])
            pauli_offsets.append(len(p_qubits))
        obs_offsets.append(len(coeffs))

    return (
        np.ascontiguousarray(obs_offsets, dtype=np.uintp),
        np.ascontiguousarray(coeffs, dtype=np.float64),
        np.ascontiguousarray(pauli_offsets, dtype=np.uintp),
        np.ascontiguousarray(p_qubits, dtype=np.uint32),
        np.ascontiguousarray(p_kinds, dtype=np.uint8),
    )


# ============================================================================
# 1. Stabilizer Tableau & Clifford Pauli Engine
# ============================================================================

_CLIFFORD_OPCODES: dict[str, int] = {
    "h": 0,
    "s": 1,
    "sdg": 2,
    "x": 3,
    "y": 4,
    "z": 5,
    "cx": 6,
    "cz": 7,
    "swap": 8,
}


def _stabilizer_python(
    ir: QuantumIRCircuit,
    *,
    initial_state: Any = None,
    observables: Sequence[Any] | None = None,
    endianness: str = "big",
    return_tableau: bool = False,
) -> dict[str, Any]:
    n = ir.num_qubits
    tab = np.zeros((2 * n, 2 * n + 1), dtype=np.uint8)
    for i in range(n):
        tab[i, i] = 1
        tab[n + i, n + i] = 1

    if isinstance(initial_state, str):
        for i, ch in enumerate(initial_state[:n]):
            if ch == "1":
                tab[:, 2 * n] ^= tab[:, n + i]

    def _apply(op_name: str, qs: tuple[int, ...]) -> None:
        if op_name == "h":
            a = qs[0]
            tab[:, 2 * n] ^= tab[:, a] & tab[:, n + a]
            tmp = tab[:, a].copy()
            tab[:, a] = tab[:, n + a]
            tab[:, n + a] = tmp
        elif op_name == "s":
            a = qs[0]
            tab[:, 2 * n] ^= tab[:, a] & tab[:, n + a]
            tab[:, n + a] ^= tab[:, a]
        elif op_name == "sdg":
            a = qs[0]
            tab[:, 2 * n] ^= tab[:, a] & (tab[:, n + a] ^ 1)
            tab[:, n + a] ^= tab[:, a]
        elif op_name == "x":
            tab[:, 2 * n] ^= tab[:, n + qs[0]]
        elif op_name == "z":
            tab[:, 2 * n] ^= tab[:, qs[0]]
        elif op_name == "y":
            a = qs[0]
            tab[:, 2 * n] ^= tab[:, a] ^ tab[:, n + a]
        elif op_name == "cx":
            a, b = qs
            tab[:, 2 * n] ^= tab[:, a] & tab[:, n + b] & (tab[:, b] ^ tab[:, n + a] ^ 1)
            tab[:, b] ^= tab[:, a]
            tab[:, n + a] ^= tab[:, n + b]
        elif op_name == "cz":
            a, b = qs
            _apply("h", (b,))
            _apply("cx", (a, b))
            _apply("h", (b,))
        elif op_name == "swap":
            a, b = qs
            _apply("cx", (a, b))
            _apply("cx", (b, a))
            _apply("cx", (a, b))
        else:
            raise ValueError(f"Non-Clifford instruction '{op_name}' encountered in StabilizerSimulator.")

    for inst in ir.instructions:
        if inst.name in ("measure", "reset", "barrier"):
            continue
        _apply(inst.name, inst.qubits)

    stab_rows = tab[n:, : 2 * n]
    stab_weight = int(np.sum((stab_rows[:, :n] | stab_rows[:, n:]) != 0))
    out: dict[str, Any] = {
        "backend": "stabilizer",
        "engine": "python",
        "num_qubits": n,
        "stabilizer_pauli_weight": stab_weight,
    }
    if return_tableau:
        out["tableau"] = tab
    if observables:
        pp_res = pauli_propagation_eval(
            ir,
            initial_state=initial_state,
            observables=observables,
            endianness=endianness,
            force_python=True,
        )
        out["expectation_values"] = pp_res["expectation_values"]
    return out


def stabilizer_evolve_and_eval(
    ir: QuantumIRCircuit,
    *,
    initial_state: Any = None,
    observables: Sequence[Any] | None = None,
    endianness: str = "big",
    return_tableau: bool = False,
    force_python: bool = False,
) -> dict[str, Any]:
    """Evolve an $n$-qubit Clifford circuit (1,000+ qubits) via `u64` bit-packed CHP tableau."""
    # Validate Clifford gate set identically before dispatch
    opcodes_list: list[int] = []
    q0_list: list[int] = []
    q1_list: list[int] = []
    for inst in ir.instructions:
        if inst.name in ("measure", "reset", "barrier"):
            continue
        code = _CLIFFORD_OPCODES.get(inst.name)
        if code is None:
            raise ValueError(f"Non-Clifford instruction '{inst.name}' encountered in StabilizerSimulator.")
        opcodes_list.append(code)
        q0_list.append(int(inst.qubits[0]))
        q1_list.append(int(inst.qubits[1]) if len(inst.qubits) > 1 else 0)

    if not _use_rust(force_python):
        return _stabilizer_python(
            ir,
            initial_state=initial_state,
            observables=observables,
            endianness=endianness,
            return_tableau=return_tableau,
        )

    assert _RUST_LIB is not None
    n = ir.num_qubits
    init_arr = np.zeros(n, dtype=np.uint8)
    if isinstance(initial_state, str):
        for i, ch in enumerate(initial_state[:n]):
            if ch == "1":
                init_arr[i] = 1

    opcodes_arr = np.ascontiguousarray(opcodes_list, dtype=np.uint8)
    q0_arr = np.ascontiguousarray(q0_list, dtype=np.uint32)
    q1_arr = np.ascontiguousarray(q1_list, dtype=np.uint32)

    num_obs = len(observables) if observables else 0
    if num_obs > 0 and observables is not None:
        obs_off, t_coeffs, p_off, p_qs, p_ks = _pack_observables(observables, endianness=endianness)
        exp_out = np.zeros(num_obs, dtype=np.float64)
    else:
        obs_off = np.zeros(1, dtype=np.uintp)
        t_coeffs = np.zeros(0, dtype=np.float64)
        p_off = np.zeros(1, dtype=np.uintp)
        p_qs = np.zeros(0, dtype=np.uint32)
        p_ks = np.zeros(0, dtype=np.uint8)
        exp_out = np.zeros(0, dtype=np.float64)

    weight_val = ctypes.c_uint64(0)
    tab_buf = np.zeros((2 * n, 2 * n + 1), dtype=np.uint8) if return_tableau else None
    tab_ptr = _ptr_u8(tab_buf) if tab_buf is not None else ctypes.cast(0, _c_u8_p)

    rc = _RUST_LIB.tqg_stabilizer_evolve_and_eval(
        n,
        _ptr_u8(init_arr),
        _ptr_u8(opcodes_arr),
        _ptr_u32(q0_arr),
        _ptr_u32(q1_arr),
        len(opcodes_list),
        num_obs,
        _ptr_usize(obs_off),
        _ptr_f64(t_coeffs),
        _ptr_usize(p_off),
        _ptr_u32(p_qs),
        _ptr_u8(p_ks),
        _ptr_f64(exp_out) if num_obs > 0 else ctypes.cast(0, _c_f64_p),
        ctypes.byref(weight_val),
        tab_ptr,
    )
    if rc != 0:
        return _stabilizer_python(
            ir,
            initial_state=initial_state,
            observables=observables,
            endianness=endianness,
            return_tableau=return_tableau,
        )

    out: dict[str, Any] = {
        "backend": "stabilizer",
        "engine": "rust_core",
        "num_qubits": n,
        "stabilizer_pauli_weight": int(weight_val.value),
    }
    if tab_buf is not None:
        out["tableau"] = tab_buf
    if observables:
        out["expectation_values"] = [float(x) for x in exp_out]
    return out


# ============================================================================
# 2. Heisenberg Pauli Backpropagation, GF(2) RREF & ZX / Peephole Passes
# ============================================================================

_STEP_KIND_CODE = {"X": 0, "Y": 1, "Z": 2, "CX": 3}


def _pack_heisenberg_steps(
    steps: Sequence[tuple[str, tuple[int, ...], float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_s = len(steps)
    kinds = np.empty(n_s, dtype=np.uint8)
    q0 = np.empty(n_s, dtype=np.uint32)
    q1 = np.zeros(n_s, dtype=np.uint32)
    angles = np.empty(n_s, dtype=np.float64)
    for i, (k, qs, ang) in enumerate(steps):
        kinds[i] = _STEP_KIND_CODE[k]
        q0[i] = int(qs[0])
        if len(qs) > 1:
            q1[i] = int(qs[1])
        angles[i] = float(ang)
    return kinds, q0, q1, angles


def compile_heisenberg_steps(ir: QuantumIRCircuit) -> list[tuple[str, tuple[int, ...], float]] | None:
    """Lower numeric elementary gates of `ir` into `('X'|'Y'|'Z'|'CX', qubits, angle)` steps."""
    steps: list[tuple[str, tuple[int, ...], float]] = []
    for inst in ir.instructions:
        nm = inst.name
        q = inst.qubits
        if any(not isinstance(v, (int, float)) for v in inst.params):
            return None
        p = [float(v) for v in inst.params]
        if nm in ("rx", "ry", "rz"):
            steps.append((nm[1].upper(), q, p[0]))
        elif nm == "p":
            steps.append(("Z", q, p[0]))
        elif nm == "u":
            steps.extend([("Z", q, p[2]), ("Y", q, p[0]), ("Z", q, p[1])])
        elif nm == "h":
            steps.extend([("Z", q, math.pi), ("Y", q, 0.5 * math.pi)])
        elif nm in ("x", "y", "z"):
            steps.append((nm.upper(), q, math.pi))
        elif nm == "s":
            steps.append(("Z", q, 0.5 * math.pi))
        elif nm == "sdg":
            steps.append(("Z", q, -0.5 * math.pi))
        elif nm == "t":
            steps.append(("Z", q, 0.25 * math.pi))
        elif nm == "tdg":
            steps.append(("Z", q, -0.25 * math.pi))
        elif nm == "sx":
            steps.append(("X", q, 0.5 * math.pi))
        elif nm == "cx":
            steps.append(("CX", q, 0.0))
        elif nm == "cz":
            steps.extend(
                [
                    ("Z", (q[1],), math.pi),
                    ("Y", (q[1],), 0.5 * math.pi),
                    ("CX", q, 0.0),
                    ("Z", (q[1],), math.pi),
                    ("Y", (q[1],), 0.5 * math.pi),
                ]
            )
        elif nm == "swap":
            steps.extend([("CX", (q[0], q[1]), 0.0), ("CX", (q[1], q[0]), 0.0), ("CX", (q[0], q[1]), 0.0)])
        elif nm == "cp":
            steps.extend(
                [
                    ("Z", (q[0],), 0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                    ("Z", (q[1],), -0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                    ("Z", (q[1],), 0.5 * p[0]),
                ]
            )
        elif nm == "crz":
            steps.extend(
                [
                    ("Z", (q[1],), 0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                    ("Z", (q[1],), -0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                ]
            )
        elif nm == "cry":
            steps.extend(
                [
                    ("Y", (q[1],), 0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                    ("Y", (q[1],), -0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                ]
            )
        elif nm == "crx":
            steps.extend(
                [
                    ("Z", (q[1],), math.pi),
                    ("Y", (q[1],), 0.5 * math.pi),
                    ("Z", (q[1],), 0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                    ("Z", (q[1],), -0.5 * p[0]),
                    ("CX", (q[0], q[1]), 0.0),
                    ("Z", (q[1],), math.pi),
                    ("Y", (q[1],), 0.5 * math.pi),
                ]
            )
        elif nm in ("barrier", "measure", "reset"):
            continue
        else:
            return None
    return steps


def pauli_propagation_eval(
    ir: QuantumIRCircuit,
    *,
    initial_state: Any = None,
    observables: Sequence[Any] | None = None,
    endianness: str = "big",
    max_weight: int | None = None,
    min_coeff: float = 1e-14,
    force_python: bool = False,
) -> dict[str, Any]:
    """Sparse Heisenberg Pauli backpropagation $O \\mapsto U^\\dagger O U$ accelerated in Rust."""
    n = ir.num_qubits
    mw = int(max_weight) if max_weight is not None else n
    obs_list = list(observables) if observables else []
    if not obs_list:
        return {"backend": "pauli_propagation", "num_qubits": n, "expectation_values": []}

    steps = compile_heisenberg_steps(ir)
    if _use_rust(force_python) and steps is not None:
        assert _RUST_LIB is not None
        init_arr = np.zeros(n, dtype=np.uint8)
        if isinstance(initial_state, str):
            for i, ch in enumerate(initial_state[:n]):
                if ch == "1":
                    init_arr[i] = 1
        kinds, q0, q1, angles = _pack_heisenberg_steps(steps)
        obs_off, t_coeffs, p_off, p_qs, p_ks = _pack_observables(obs_list, endianness=endianness)
        exp_out = np.zeros(len(obs_list), dtype=np.float64)
        rc = _RUST_LIB.tqg_pauli_propagation_eval(
            n,
            _ptr_u8(init_arr),
            _ptr_u8(kinds),
            _ptr_u32(q0),
            _ptr_u32(q1),
            _ptr_f64(angles),
            len(steps),
            mw,
            float(min_coeff),
            len(obs_list),
            _ptr_usize(obs_off),
            _ptr_f64(t_coeffs),
            _ptr_usize(p_off),
            _ptr_u32(p_qs),
            _ptr_u8(p_ks),
            _ptr_f64(exp_out),
        )
        if rc == 0:
            return {
                "backend": "pauli_propagation",
                "engine": "rust_core",
                "num_qubits": n,
                "expectation_values": [float(v) for v in exp_out],
            }

    # Pure-Python fallback
    from tqg.simulators import PauliPropagationSimulator

    bits = initial_state if isinstance(initial_state, str) else ("0" * n)
    py_steps = steps or []
    exps: list[float] = []
    for obs in obs_list:
        pham = PauliHamiltonian.from_any(obs, endianness=endianness)
        pauli_sum: dict[tuple[tuple[int, str], ...], float] = {
            t.paulis: float(t.coeff.real) for t in pham.terms
        }
        for kind, qs, ang in reversed(py_steps):
            if kind == "CX":
                pauli_sum = PauliPropagationSimulator._conjugate_cx(pauli_sum, qs[0], qs[1], mw)
            else:
                pauli_sum = PauliPropagationSimulator._conjugate_pauli_rotation(
                    pauli_sum, kind, qs[0], ang, mw, min_coeff
                )
        val = 0.0
        for p_tup, coeff in pauli_sum.items():
            if all(sym == "Z" for _, sym in p_tup):
                sgn = 1.0
                for q_i, _ in p_tup:
                    if q_i < len(bits) and bits[q_i] == "1":
                        sgn *= -1.0
                val += sgn * coeff
        exps.append(float(val))
    return {"backend": "pauli_propagation", "engine": "python", "num_qubits": n, "expectation_values": exps}


def heisenberg_equivalence_check(
    steps_a: Sequence[tuple[str, tuple[int, ...], float]],
    steps_b: Sequence[tuple[str, tuple[int, ...], float]],
    num_qubits: int,
    *,
    max_terms: int = 2048,
    atol: float = 1e-9,
    force_python: bool = False,
) -> tuple[bool, float] | None:
    """Multithreaded 100+ qubit Heisenberg Pauli-generator equivalence check.

    Returns `(equivalent_up_to_global_phase, max_discrepancy)` or `None` if `max_terms` is exceeded.
    """
    if _use_rust(force_python):
        assert _RUST_LIB is not None
        ka, q0a, q1a, ang_a = _pack_heisenberg_steps(steps_a)
        kb, q0b, q1b, ang_b = _pack_heisenberg_steps(steps_b)
        max_diff = ctypes.c_double(0.0)
        rc = _RUST_LIB.tqg_verify_heisenberg_equivalence(
            num_qubits,
            _ptr_u8(ka), _ptr_u32(q0a), _ptr_u32(q1a), _ptr_f64(ang_a), len(steps_a),
            _ptr_u8(kb), _ptr_u32(q0b), _ptr_u32(q1b), _ptr_f64(ang_b), len(steps_b),
            int(max_terms),
            float(atol),
            ctypes.byref(max_diff),
        )
        if rc == 1:
            return None
        if rc == 0:
            d = float(max_diff.value)
            return (d <= atol, d)

    # Pure-Python fallback
    from tqg.simulators import PauliPropagationSimulator

    def _conj_gen(
        steps: Sequence[tuple[str, tuple[int, ...], float]], p_ch: str, wire: int
    ) -> dict[tuple[tuple[int, str], ...], float] | None:
        psum: dict[tuple[tuple[int, str], ...], float] = {((wire, p_ch),): 1.0}
        for kind, qs, ang in reversed(steps):
            if kind == "CX":
                psum = PauliPropagationSimulator._conjugate_cx(psum, qs[0], qs[1], num_qubits)
            else:
                psum = PauliPropagationSimulator._conjugate_pauli_rotation(
                    psum, kind, qs[0], ang, num_qubits, 1e-15
                )
            if len(psum) > max_terms:
                return None
        return {k: v for k, v in psum.items() if abs(v) > 1e-14}

    max_gen_diff = 0.0
    for q in range(num_qubits):
        for p_ch in ("X", "Z"):
            map_a = _conj_gen(steps_a, p_ch, q)
            if map_a is None:
                return None
            map_b = _conj_gen(steps_b, p_ch, q)
            if map_b is None:
                return None
            all_keys = set(map_a.keys()) | set(map_b.keys())
            diff_sq = sum(abs(map_a.get(k, 0.0) - map_b.get(k, 0.0)) ** 2 for k in all_keys)
            max_gen_diff = max(max_gen_diff, math.sqrt(diff_sq))
            if max_gen_diff > atol:
                return (False, max_gen_diff)
    return (True, max_gen_diff)


def gf2_rref_fast(
    mat: np.ndarray,
    *,
    force_python: bool = False,
) -> tuple[np.ndarray, list[int]]:
    """Compute Reduced Row Echelon Form over $\\mathbb{F}_2$ using `u64` bit-packed row operations."""
    a = np.ascontiguousarray(np.asarray(mat, dtype=np.uint8) & 1, dtype=np.uint8)
    rows, cols = a.shape
    if rows == 0 or cols == 0:
        return a.copy(), []

    if _use_rust(force_python):
        assert _RUST_LIB is not None
        rref_out = np.empty_like(a)
        pivs_out = np.empty(min(rows, cols), dtype=np.int32)
        num_pivs = ctypes.c_size_t(0)
        rc = _RUST_LIB.tqg_gf2_rref(
            _ptr_u8(a),
            rows,
            cols,
            _ptr_u8(rref_out),
            _ptr_i32(pivs_out),
            ctypes.byref(num_pivs),
        )
        if rc == 0:
            k = int(num_pivs.value)
            return rref_out, [int(x) for x in pivs_out[:k]]

    # Pure-Python fallback
    work = a.copy()
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = -1
        for i in range(r, rows):
            if work[i, c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            work[[r, piv]] = work[[piv, r]]
        for i in range(rows):
            if i != r and work[i, c]:
                work[i] ^= work[r]
        pivots.append(c)
        r += 1
    return work, pivots


_ZONE_DECODE_NAMES = {
    0: "cx",
    1: "z",
    2: "s",
    3: "sdg",
    4: "t",
    5: "tdg",
    6: "p",
}


def optimize_phase_poly_zone_fast(
    zone: list[QuantumInstruction],
    num_qubits: int,
    *,
    force_python: bool = False,
) -> tuple[list[QuantumInstruction], float] | None:
    """Optimize a contiguous `{cx, z, s, sdg, t, tdg, p, rz}` zone via `u64`-packed GF(2) synthesis.

    Returns `(optimized_instructions, delta_global_phase)` or `None` to signal Python fallback.
    """
    if not _use_rust(force_python) or not zone:
        return None

    is_cx_list: list[int] = []
    q0_list: list[int] = []
    q1_list: list[int] = []
    lam_list: list[float] = []
    gp_list: list[float] = []

    for inst in zone:
        g = inst.name
        if g == "cx":
            is_cx_list.append(1)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(int(inst.qubits[1]))
            lam_list.append(0.0)
            gp_list.append(0.0)
        elif g == "z":
            is_cx_list.append(0)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(0)
            lam_list.append(math.pi)
            gp_list.append(0.0)
        elif g == "s":
            is_cx_list.append(0)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(0)
            lam_list.append(0.5 * math.pi)
            gp_list.append(0.0)
        elif g == "sdg":
            is_cx_list.append(0)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(0)
            lam_list.append(-0.5 * math.pi)
            gp_list.append(0.0)
        elif g == "t":
            is_cx_list.append(0)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(0)
            lam_list.append(0.25 * math.pi)
            gp_list.append(0.0)
        elif g == "tdg":
            is_cx_list.append(0)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(0)
            lam_list.append(-0.25 * math.pi)
            gp_list.append(0.0)
        elif g in ("p", "rz"):
            if not isinstance(inst.params[0], (int, float)):
                return zone, 0.0
            ang = float(inst.params[0])
            is_cx_list.append(0)
            q0_list.append(int(inst.qubits[0]))
            q1_list.append(0)
            lam_list.append(ang)
            gp_list.append(0.0 if g == "p" else -0.5 * ang)
        else:
            return None

    assert _RUST_LIB is not None
    z_len = len(zone)
    is_cx_arr = np.ascontiguousarray(is_cx_list, dtype=np.uint8)
    q0_arr = np.ascontiguousarray(q0_list, dtype=np.uint32)
    q1_arr = np.ascontiguousarray(q1_list, dtype=np.uint32)
    lam_arr = np.ascontiguousarray(lam_list, dtype=np.float64)
    gp_arr = np.ascontiguousarray(gp_list, dtype=np.float64)

    cap = max(z_len * 2 + num_qubits * num_qubits + 16, 64)
    out_op = np.empty(cap, dtype=np.uint8)
    out_q0 = np.empty(cap, dtype=np.uint32)
    out_q1 = np.empty(cap, dtype=np.uint32)
    out_ang = np.empty(cap, dtype=np.float64)
    out_len = ctypes.c_size_t(0)
    delta_gp = ctypes.c_double(0.0)

    rc = _RUST_LIB.tqg_optimize_phase_poly_zone(
        num_qubits,
        _ptr_u8(is_cx_arr), _ptr_u32(q0_arr), _ptr_u32(q1_arr), _ptr_f64(lam_arr), _ptr_f64(gp_arr),
        z_len,
        cap,
        _ptr_u8(out_op), _ptr_u32(out_q0), _ptr_u32(out_q1), _ptr_f64(out_ang),
        ctypes.byref(out_len), ctypes.byref(delta_gp),
    )
    if rc == 2:
        cap = int(out_len.value) + 8
        out_op = np.empty(cap, dtype=np.uint8)
        out_q0 = np.empty(cap, dtype=np.uint32)
        out_q1 = np.empty(cap, dtype=np.uint32)
        out_ang = np.empty(cap, dtype=np.float64)
        rc = _RUST_LIB.tqg_optimize_phase_poly_zone(
            num_qubits,
            _ptr_u8(is_cx_arr), _ptr_u32(q0_arr), _ptr_u32(q1_arr), _ptr_f64(lam_arr), _ptr_f64(gp_arr),
            z_len,
            cap,
            _ptr_u8(out_op), _ptr_u32(out_q0), _ptr_u32(out_q1), _ptr_f64(out_ang),
            ctypes.byref(out_len), ctypes.byref(delta_gp),
        )
    if rc != 0:
        return None

    k_len = int(out_len.value)
    out_insts: list[QuantumInstruction] = []
    for i in range(k_len):
        op_c = int(out_op[i])
        gname = _ZONE_DECODE_NAMES[op_c]
        if op_c == 0:
            out_insts.append(QuantumInstruction("cx", (int(out_q0[i]), int(out_q1[i]))))
        elif op_c == 6:
            out_insts.append(QuantumInstruction("p", (int(out_q0[i]),), (float(out_ang[i]),)))
        else:
            out_insts.append(QuantumInstruction(gname, (int(out_q0[i]),)))

    t_gates = {"t", "tdg"}
    orig_t = sum(1 for x in zone if x.name in t_gates)
    new_t = sum(1 for x in out_insts if x.name in t_gates)
    if new_t < orig_t or (new_t == orig_t and len(out_insts) <= len(zone)):
        return out_insts, float(delta_gp.value)
    return zone, 0.0


_PEEPHOLE_KINDS: dict[str, int] = {
    "h": 1,
    "x": 2,
    "y": 3,
    "z": 4,
    "cx": 5,
    "cz": 6,
    "swap": 7,
    "ccx": 8,
    "cswap": 9,
    "s": 10,
    "sdg": 11,
    "t": 12,
    "tdg": 13,
    "rx": 20,
    "ry": 21,
    "rz": 22,
    "p": 23,
}


def peephole_optimize_fast(
    ir: QuantumIRCircuit,
    *,
    max_iterations: int = 5,
    force_python: bool = False,
) -> QuantumIRCircuit | None:
    """Run iterative self-inverse cancellation & 1Q rotation merging in Rust."""
    if not _use_rust(force_python):
        return None
    insts = ir.instructions
    m_len = len(insts)
    if m_len == 0:
        return ir

    kinds = np.empty(m_len, dtype=np.uint8)
    q_sigs = np.empty(m_len, dtype=np.uint64)
    c_sigs = np.empty(m_len, dtype=np.uint64)
    angles = np.zeros(m_len, dtype=np.float64)

    q_intern: dict[tuple[int, ...], int] = {}
    c_intern: dict[tuple[int, ...], int] = {(): 0}

    for i, inst in enumerate(insts):
        k = _PEEPHOLE_KINDS.get(inst.name, 0)
        if k >= 20:
            if not inst.params or not isinstance(inst.params[0], (int, float)):
                k = 0
            else:
                angles[i] = float(inst.params[0])
        kinds[i] = k

        qs = inst.qubits
        q_id = q_intern.get(qs)
        if q_id is None:
            q_id = len(q_intern) + 1
            q_intern[qs] = q_id
        q_sigs[i] = q_id

        cs = inst.clbits
        c_id = c_intern.get(cs)
        if c_id is None:
            c_id = len(c_intern)
            c_intern[cs] = c_id
        c_sigs[i] = c_id

    assert _RUST_LIB is not None
    surv_idx = np.empty(m_len, dtype=np.uintp)
    merged_ang = np.empty(m_len, dtype=np.float64)
    out_len = ctypes.c_size_t(0)

    rc = _RUST_LIB.tqg_peephole_optimize(
        _ptr_u8(kinds),
        _ptr_u64(q_sigs),
        _ptr_u64(c_sigs),
        _ptr_f64(angles),
        m_len,
        int(max_iterations),
        _ptr_usize(surv_idx),
        _ptr_f64(merged_ang),
        ctypes.byref(out_len),
    )
    if rc != 0:
        return None

    k_out = int(out_len.value)
    new_insts: list[QuantumInstruction] = []
    for pos in range(k_out):
        orig_i = int(surv_idx[pos])
        orig = insts[orig_i]
        if kinds[orig_i] >= 20:
            new_insts.append(QuantumInstruction(orig.name, orig.qubits, (float(merged_ang[pos]),), orig.clbits))
        else:
            new_insts.append(orig)

    return QuantumIRCircuit(
        num_qubits=ir.num_qubits,
        instructions=new_insts,
        global_phase=ir.global_phase,
        num_clbits=ir.num_clbits,
        data_qubits=ir.data_qubits,
        ancilla_contract=ir.ancilla_contract,
        name=ir.name,
        metadata=dict(ir.metadata),
    )


# ============================================================================
# 3. Multithreaded CSR Tanner-Graph BP-OSD & CSS Memory Monte Carlo
# ============================================================================


def bp_osd_decode_fast(
    h_mat: np.ndarray,
    syndromes: np.ndarray,
    *,
    error_rate: float = 0.01,
    max_bp_iters: int = 25,
    damping: float = 0.5,
    osd_order: int = 1,
    force_python: bool = False,
) -> np.ndarray | None:
    """Decode one `(m,)` syndrome or a `(B, m)` batch of syndromes via multithreaded Rust BP-OSD."""
    if not _use_rust(force_python):
        return None
    assert _RUST_LIB is not None

    h_c = np.ascontiguousarray(np.asarray(h_mat, dtype=np.uint8) & 1, dtype=np.uint8)
    m, n = h_c.shape
    s_raw = np.asarray(syndromes, dtype=np.uint8) & 1
    single = s_raw.ndim == 1
    s_2d = np.ascontiguousarray(s_raw.reshape(1, m) if single else s_raw.reshape(-1, m), dtype=np.uint8)
    batch = s_2d.shape[0]
    err_out = np.zeros((batch, n), dtype=np.uint8)

    rc = _RUST_LIB.tqg_bp_osd_decode(
        _ptr_u8(h_c),
        m,
        n,
        _ptr_u8(s_2d),
        batch,
        float(error_rate),
        int(max_bp_iters),
        float(damping),
        int(osd_order),
        _ptr_u8(err_out),
    )
    if rc != 0:
        return None
    return err_out[0] if single else err_out


def simulate_css_memory_fast(
    hx: np.ndarray,
    hz: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
    ex_batch: np.ndarray,
    ez_batch: np.ndarray,
    *,
    error_rate: float = 0.01,
    max_bp_iters: int = 25,
    damping: float = 0.5,
    osd_order: int = 1,
    force_python: bool = False,
) -> int | None:
    """Decode `shots` CSS memory trials across CPU threads in Rust, returning `logical_failures`."""
    if not _use_rust(force_python):
        return None
    assert _RUST_LIB is not None

    hx_c = np.ascontiguousarray(hx & 1, dtype=np.uint8)
    hz_c = np.ascontiguousarray(hz & 1, dtype=np.uint8)
    lx_c = np.ascontiguousarray(lx & 1, dtype=np.uint8)
    lz_c = np.ascontiguousarray(lz & 1, dtype=np.uint8)
    ex_c = np.ascontiguousarray(ex_batch & 1, dtype=np.uint8)
    ez_c = np.ascontiguousarray(ez_batch & 1, dtype=np.uint8)

    mx, n = hx_c.shape
    mz = hz_c.shape[0]
    k_log = lx_c.shape[0]
    shots = ex_c.shape[0]
    fails = ctypes.c_size_t(0)

    rc = _RUST_LIB.tqg_css_memory_decode_batch(
        _ptr_u8(hx_c), mx,
        _ptr_u8(hz_c), mz,
        _ptr_u8(lx_c), _ptr_u8(lz_c), k_log, n,
        _ptr_u8(ex_c), _ptr_u8(ez_c), shots,
        float(error_rate), int(max_bp_iters), float(damping), int(osd_order),
        ctypes.byref(fails),
    )
    if rc != 0:
        return None
    return int(fails.value)


# ============================================================================
# 4. Multithreaded Statevector Evolution & Parallel 6^K Circuit Knitting
# ============================================================================


def statevector_evolve_fast(
    ir: QuantumIRCircuit,
    *,
    initial_state: np.ndarray | str | None = None,
    force_python: bool = False,
) -> np.ndarray:
    """Evolve an $n$-qubit `np.complex128` statevector zero-copy in Rust (with Python fallback)."""
    from tqg.simulators import _gate_matrix_1q, _gate_matrix_2q

    n = ir.num_qubits
    dim = 1 << n
    if initial_state is None:
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0
    elif isinstance(initial_state, str):
        psi = np.zeros(dim, dtype=np.complex128)
        psi[int(initial_state, 2)] = 1.0
    else:
        psi = np.ascontiguousarray(initial_state, dtype=np.complex128).copy()
        psi /= max(float(np.linalg.norm(psi)), 1e-30)

    unitary_insts = [inst for inst in ir.instructions if inst.name not in ("measure", "reset", "barrier")]
    num_ops = len(unitary_insts)

    if _use_rust(force_python) and num_ops > 0 and all(len(inst.qubits) in (1, 2) for inst in unitary_insts):
        assert _RUST_LIB is not None
        arities = np.empty(num_ops, dtype=np.uint8)
        q0_arr = np.empty(num_ops, dtype=np.uint32)
        q1_arr = np.zeros(num_ops, dtype=np.uint32)
        mats = np.zeros((num_ops, 16), dtype=np.complex128)

        for idx, inst in enumerate(unitary_insts):
            ps = [float(p) for p in inst.params]
            if len(inst.qubits) == 1:
                arities[idx] = 1
                q0_arr[idx] = int(inst.qubits[0])
                mats[idx, :4] = _gate_matrix_1q(inst.name, ps).ravel()
            else:
                arities[idx] = 2
                q0_arr[idx] = int(inst.qubits[0])
                q1_arr[idx] = int(inst.qubits[1])
                mats[idx, :] = _gate_matrix_2q(inst.name, ps).ravel()

        rc = _RUST_LIB.tqg_statevector_evolve(
            psi.view(np.float64).ctypes.data_as(_c_f64_p),
            n,
            _ptr_u8(arities),
            _ptr_u32(q0_arr),
            _ptr_u32(q1_arr),
            mats.view(np.float64).ctypes.data_as(_c_f64_p),
            num_ops,
        )
        if rc == 0:
            gp = float(ir.global_phase) if isinstance(ir.global_phase, (int, float)) else 0.0
            if abs(gp) > 1e-15:
                psi *= np.exp(1.0j * gp)
            return psi

    # Pure-Python fallback
    for inst in unitary_insts:
        ps = [float(p) for p in inst.params]
        if len(inst.qubits) == 1:
            g1 = _gate_matrix_1q(inst.name, ps)
            t = psi.reshape([2] * n)
            psi = np.moveaxis(np.tensordot(g1, t, axes=([1], [inst.qubits[0]])), 0, inst.qubits[0]).reshape(dim)
        elif len(inst.qubits) == 2:
            w0, w1 = inst.qubits
            g2 = _gate_matrix_2q(inst.name, ps).reshape(2, 2, 2, 2)
            t = psi.reshape([2] * n)
            u = np.tensordot(g2, t, axes=([2, 3], [w0, w1]))
            curr = [w0, w1] + [ax for ax in range(n) if ax not in (w0, w1)]
            psi = np.transpose(u, np.argsort(curr)).reshape(dim)
        else:
            raise ValueError(f"Decompose >=3Q instruction '{inst.name}' before statevector evolution.")

    gp = float(ir.global_phase) if isinstance(ir.global_phase, (int, float)) else 0.0
    if abs(gp) > 1e-15:
        psi *= np.exp(1.0j * gp)
    return psi


def knit_evaluate_bipartite_fast(
    norm_insts: Sequence[QuantumInstruction],
    part_a_set: set[int],
    map_a: dict[int, int],
    map_b: dict[int, int],
    n_a: int,
    n_b: int,
    psi_a0: np.ndarray,
    psi_b0: np.ndarray,
    split_terms: Sequence[tuple[complex, dict[int, str], dict[int, str]]],
    *,
    force_python: bool = False,
) -> tuple[float, int] | None:
    """Evaluate all $6^K$ bipartite circuit-knitting subcircuit configurations in parallel in Rust."""
    if not _use_rust(force_python):
        return None
    assert _RUST_LIB is not None
    from tqg.simulators import _gate_matrix_1q, _gate_matrix_2q

    num_insts = len(norm_insts)
    inst_kind = np.empty(num_insts, dtype=np.uint8)
    inst_arity = np.zeros(num_insts, dtype=np.uint8)
    inst_q0 = np.zeros(num_insts, dtype=np.uint32)
    inst_q1 = np.zeros(num_insts, dtype=np.uint32)
    inst_cut_idx = np.zeros(num_insts, dtype=np.uint32)
    local_mats = np.zeros((num_insts, 16), dtype=np.complex128)

    num_cuts = 0
    for idx, inst in enumerate(norm_insts):
        qs = inst.qubits
        if len(qs) == 2 and ((qs[0] in part_a_set) != (qs[1] in part_a_set)):
            q0, q1 = qs
            if q0 in part_a_set:
                inst_kind[idx] = 2
                inst_q0[idx] = map_a[q0]
                inst_q1[idx] = map_b[q1]
            else:
                inst_kind[idx] = 3
                inst_q0[idx] = map_b[q0]
                inst_q1[idx] = map_a[q1]
            inst_cut_idx[idx] = num_cuts
            num_cuts += 1
        else:
            ps = [float(p) for p in inst.params]
            in_a = qs[0] in part_a_set
            inst_kind[idx] = 0 if in_a else 1
            loc_map = map_a if in_a else map_b
            if len(qs) == 1:
                inst_arity[idx] = 1
                inst_q0[idx] = loc_map[qs[0]]
                local_mats[idx, :4] = _gate_matrix_1q(inst.name, ps).ravel()
            elif len(qs) == 2:
                inst_arity[idx] = 2
                inst_q0[idx] = loc_map[qs[0]]
                inst_q1[idx] = loc_map[qs[1]]
                local_mats[idx, :] = _gate_matrix_2q(inst.name, ps).ravel()
            else:
                return None

    num_terms = len(split_terms)
    t_coeffs = np.empty(num_terms, dtype=np.float64)
    pa_off = [0]
    pa_qs: list[int] = []
    pa_ks: list[int] = []
    pb_off = [0]
    pb_qs: list[int] = []
    pb_ks: list[int] = []

    for i, (coeff, pa, pb) in enumerate(split_terms):
        t_coeffs[i] = float(np.real(coeff))
        for q, ch in sorted(pa.items()):
            pa_qs.append(int(q))
            pa_ks.append(_PAULI_KIND_CODE[ch])
        pa_off.append(len(pa_qs))
        for q, ch in sorted(pb.items()):
            pb_qs.append(int(q))
            pb_ks.append(_PAULI_KIND_CODE[ch])
        pb_off.append(len(pb_qs))

    psi_a_c = np.ascontiguousarray(psi_a0, dtype=np.complex128)
    psi_b_c = np.ascontiguousarray(psi_b0, dtype=np.complex128)
    pa_off_arr = np.ascontiguousarray(pa_off, dtype=np.uintp)
    pa_qs_arr = np.ascontiguousarray(pa_qs, dtype=np.uint32)
    pa_ks_arr = np.ascontiguousarray(pa_ks, dtype=np.uint8)
    pb_off_arr = np.ascontiguousarray(pb_off, dtype=np.uintp)
    pb_qs_arr = np.ascontiguousarray(pb_qs, dtype=np.uint32)
    pb_ks_arr = np.ascontiguousarray(pb_ks, dtype=np.uint8)

    exp_out = ctypes.c_double(0.0)
    rc = _RUST_LIB.tqg_knit_evaluate_bipartite(
        n_a,
        n_b,
        num_cuts,
        psi_a_c.view(np.float64).ctypes.data_as(_c_f64_p),
        psi_b_c.view(np.float64).ctypes.data_as(_c_f64_p),
        _ptr_u8(inst_kind),
        _ptr_u8(inst_arity),
        _ptr_u32(inst_q0),
        _ptr_u32(inst_q1),
        _ptr_u32(inst_cut_idx),
        local_mats.view(np.float64).ctypes.data_as(_c_f64_p),
        num_insts,
        num_terms,
        _ptr_f64(t_coeffs),
        _ptr_usize(pa_off_arr),
        _ptr_u32(pa_qs_arr),
        _ptr_u8(pa_ks_arr),
        _ptr_usize(pb_off_arr),
        _ptr_u32(pb_qs_arr),
        _ptr_u8(pb_ks_arr),
        ctypes.byref(exp_out),
    )
    if rc != 0:
        return None
    return float(exp_out.value), num_cuts


# ============================================================================
# Head-to-Head Benchmark Suite (Rust Core vs. Pure Python)
# ============================================================================


def benchmark_native_kernels(
    *,
    stabilizer_qubits: int = 1000,
    stabilizer_gates: int = 2500,
    equivalence_qubits: int = 100,
    qldpc_shots: int = 120,
    knitting_cuts: int = 4,
) -> dict[str, Any]:
    """Benchmark Rust `tqg_core` vs. pure-Python across all four accelerated TQG subsystems."""
    from tqg.core.operators import transverse_field_ising
    from tqg.distributed_hpc import knit_bipartite_circuit
    from tqg.qec import bivariate_bicycle_qldpc_code, simulate_memory_logical_error_rate
    from tqg.verification_zx import verify_circuit_equivalence

    results: dict[str, Any] = {"core_info": native_core_info(), "subsystems": {}}

    # 1. 1,000+ Qubit Stabilizer Tableau + Observable Evaluation
    n_stab = int(stabilizer_qubits)
    stab_insts: list[QuantumInstruction] = [QuantumInstruction("h", (0,))]
    for i in range(n_stab - 1):
        stab_insts.append(QuantumInstruction("cx", (i, i + 1)))
    extra = max(0, int(stabilizer_gates) - len(stab_insts))
    for k in range(extra):
        q = k % n_stab
        stab_insts.append(QuantumInstruction("s" if (k & 1) == 0 else "h", (q,)))
    stab_ir = QuantumIRCircuit(n_stab, stab_insts, name="bench_stab_1000q")
    obs_stab = [
        PauliHamiltonian.from_sparse_terms(n_stab, [("Z", [0], 1.0)]),
        PauliHamiltonian.from_sparse_terms(n_stab, [("ZZ", [0, n_stab - 1], 1.0)]),
    ]

    # Warmup
    stabilizer_evolve_and_eval(stab_ir, observables=obs_stab, force_python=False)
    t0 = time.perf_counter()
    res_stab_rs = stabilizer_evolve_and_eval(stab_ir, observables=obs_stab, force_python=False)
    dt_stab_rs = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_stab_py = stabilizer_evolve_and_eval(stab_ir, observables=obs_stab, force_python=True)
    dt_stab_py = (time.perf_counter() - t0) * 1000.0

    stab_diff = float(
        np.max(np.abs(np.asarray(res_stab_rs["expectation_values"]) - np.asarray(res_stab_py["expectation_values"])))
    )
    results["subsystems"]["stabilizer_1000q"] = {
        "qubits": n_stab,
        "gates": len(stab_insts),
        "rust_ms": round(dt_stab_rs, 4),
        "python_ms": round(dt_stab_py, 4),
        "speedup_x": round(dt_stab_py / max(dt_stab_rs, 1e-6), 2),
        "max_abs_diff": stab_diff,
        "weight_match": res_stab_rs["stabilizer_pauli_weight"] == res_stab_py["stabilizer_pauli_weight"],
    }

    # 2. 100+ Qubit Heisenberg Pauli-Generator Equivalence Checking
    n_eq = int(equivalence_qubits)
    base_eq = [QuantumInstruction("h", (0,))] + [QuantumInstruction("cx", (i, i + 1)) for i in range(n_eq - 1)]
    for q in range(0, n_eq, 5):
        base_eq.append(QuantumInstruction("rz", (q,), (0.37,)))
    ir_eq_a = QuantumIRCircuit(n_eq, base_eq + [QuantumInstruction("t", (n_eq // 2,)), QuantumInstruction("t", (n_eq // 2,))])
    ir_eq_b = QuantumIRCircuit(n_eq, base_eq + [QuantumInstruction("s", (n_eq // 2,))])

    t0 = time.perf_counter()
    eq_rs = verify_circuit_equivalence(ir_eq_a, ir_eq_b)
    dt_eq_rs = (time.perf_counter() - t0) * 1000.0

    with use_python_fallback(True):
        t0 = time.perf_counter()
        eq_py = verify_circuit_equivalence(ir_eq_a, ir_eq_b)
        dt_eq_py = (time.perf_counter() - t0) * 1000.0

    results["subsystems"]["heisenberg_equivalence_100q"] = {
        "qubits": n_eq,
        "rust_ms": round(dt_eq_rs, 4),
        "python_ms": round(dt_eq_py, 4),
        "speedup_x": round(dt_eq_py / max(dt_eq_rs, 1e-6), 2),
        "equivalent_match": eq_rs.equivalent_up_to_global_phase == eq_py.equivalent_up_to_global_phase,
        "max_abs_diff": abs(eq_rs.max_discrepancy - eq_py.max_discrepancy),
    }

    # 3. [[72, 12, 6]] Bivariate Bicycle qLDPC BP-OSD Monte-Carlo Memory Decoding
    bb72 = bivariate_bicycle_qldpc_code()
    t0 = time.perf_counter()
    ler_rs = simulate_memory_logical_error_rate(bb72, phys_error_rate=0.015, shots=int(qldpc_shots), seed=21)
    dt_qec_rs = (time.perf_counter() - t0) * 1000.0

    with use_python_fallback(True):
        t0 = time.perf_counter()
        ler_py = simulate_memory_logical_error_rate(bb72, phys_error_rate=0.015, shots=int(qldpc_shots), seed=21)
        dt_qec_py = (time.perf_counter() - t0) * 1000.0

    results["subsystems"]["qldpc_bp_osd_72_12_6"] = {
        "shots": int(qldpc_shots),
        "rust_ms": round(dt_qec_rs, 4),
        "python_ms": round(dt_qec_py, 4),
        "speedup_x": round(dt_qec_py / max(dt_qec_rs, 1e-6), 2),
        "logical_failures_match": ler_rs["logical_failures"] == ler_py["logical_failures"],
        "max_abs_diff": abs(ler_rs["logical_error_rate"] - ler_py["logical_error_rate"]),
    }

    # 4. Parallel 6^K Multi-QPU Circuit Knitting Batch Evaluator
    k_cuts = max(1, min(int(knitting_cuts), 5))
    knit_insts: list[QuantumInstruction] = [QuantumInstruction("ry", (q,), (0.3 + 0.1 * q,)) for q in range(4)]
    for c_i in range(k_cuts):
        knit_insts.append(QuantumInstruction("cz", (1, 2)))
        knit_insts.append(QuantumInstruction("rx", (1,), (0.25 * (c_i + 1),)))
        knit_insts.append(QuantumInstruction("ry", (2,), (0.19 * (c_i + 1),)))
        knit_insts.append(QuantumInstruction("cx", (0, 1)))
        knit_insts.append(QuantumInstruction("cx", (2, 3)))
    knit_ir = QuantumIRCircuit(4, knit_insts, name="bench_knit")
    obs_knit = transverse_field_ising(4, j_coupling=0.9, h_field=0.5)

    t0 = time.perf_counter()
    kn_rs = knit_bipartite_circuit(knit_ir, [0, 1], obs_knit)
    dt_kn_rs = (time.perf_counter() - t0) * 1000.0

    with use_python_fallback(True):
        t0 = time.perf_counter()
        kn_py = knit_bipartite_circuit(knit_ir, [0, 1], obs_knit)
        dt_kn_py = (time.perf_counter() - t0) * 1000.0

    results["subsystems"]["circuit_knitting_6_pow_k"] = {
        "num_cuts": kn_rs.num_cut_gates,
        "subcircuit_configs": kn_rs.num_subcircuit_configurations,
        "rust_ms": round(dt_kn_rs, 4),
        "python_ms": round(dt_kn_py, 4),
        "speedup_x": round(dt_kn_py / max(dt_kn_rs, 1e-6), 2),
        "max_abs_diff": abs(kn_rs.expectation_value - kn_py.expectation_value),
    }

    return results


__all__ = [
    "HAS_NATIVE_RUST_CORE",
    "FORCE_PYTHON_FALLBACK",
    "reload_native_core",
    "set_force_python",
    "use_python_fallback",
    "native_core_info",
    "stabilizer_evolve_and_eval",
    "compile_heisenberg_steps",
    "pauli_propagation_eval",
    "heisenberg_equivalence_check",
    "gf2_rref_fast",
    "optimize_phase_poly_zone_fast",
    "peephole_optimize_fast",
    "bp_osd_decode_fast",
    "simulate_css_memory_fast",
    "statevector_evolve_fast",
    "knit_evaluate_bipartite_fast",
    "benchmark_native_kernels",
]
