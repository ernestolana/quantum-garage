"""Native Fault-Tolerant Quantum Error Correction (QEC), High-Rate qLDPC Codes,
BP-OSD Syndrome Decoding, and Surface-Code Lattice Surgery Compilation (Frontier 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence
import numpy as np

from tqg.core.ir import QuantumIRCircuit


# ===========================================================================
# GF(2) Linear Algebra Utilities
# ===========================================================================


def _gf2_rref(mat: np.ndarray, *, force_python: bool = False) -> tuple[np.ndarray, list[int]]:
    """Compute Reduced Row Echelon Form over $\\mathbb{F}_2$ and return ``(rref, pivot_cols)``."""
    from tqg.native_accel import gf2_rref_fast

    return gf2_rref_fast(mat, force_python=force_python)


def _gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return basis rows of $\\ker_{\\mathbb{F}_2}(M) = \\{v \\in \\mathbb{F}_2^n : M v^T \\equiv 0 \\pmod 2\\}$."""
    rref, pivots = _gf2_rref(mat)
    _, n = rref.shape
    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis: list[np.ndarray] = []
    for fc in free_cols:
        vec = np.zeros(n, dtype=np.uint8)
        vec[fc] = 1
        for r_idx, pc in enumerate(pivots):
            if rref[r_idx, fc]:
                vec[pc] = 1
        basis.append(vec)
    if not basis:
        return np.zeros((0, n), dtype=np.uint8)
    return np.vstack(basis)


def _extract_css_logical_operators(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute dual symplectic CSS logical bases $(L_X, L_Z)$ satisfying
    $L_X H_Z^T = 0$, $L_Z H_X^T = 0$, and $L_X L_Z^T = I_k \\pmod 2$.
    """
    n = hx.shape[1]
    ker_hz = _gf2_nullspace(hz)  # X-type operators commuting with Z-stabilizers
    ker_hx = _gf2_nullspace(hx)  # Z-type operators commuting with X-stabilizers

    rref_hx, piv_hx = _gf2_rref(hx)
    rank_hx = len(piv_hx)
    rref_hz, piv_hz = _gf2_rref(hz)
    rank_hz = len(piv_hz)

    # Quotient ker(H_Z) by rowspace(H_X)
    cand_lx: list[np.ndarray] = []
    aug_x = rref_hx[:rank_hx].copy()
    for row in ker_hz:
        test = np.vstack([aug_x, row]) if aug_x.size else row[None, :]
        _, pivs = _gf2_rref(test)
        if len(pivs) > aug_x.shape[0]:
            cand_lx.append(row.copy())
            aug_x = test

    # Quotient ker(H_X) by rowspace(H_Z)
    cand_lz: list[np.ndarray] = []
    aug_z = rref_hz[:rank_hz].copy()
    for row in ker_hx:
        test = np.vstack([aug_z, row]) if aug_z.size else row[None, :]
        _, pivs = _gf2_rref(test)
        if len(pivs) > aug_z.shape[0]:
            cand_lz.append(row.copy())
            aug_z = test

    k = len(cand_lx)
    if k == 0:
        return np.zeros((0, n), dtype=np.uint8), np.zeros((0, n), dtype=np.uint8)

    lx_mat = np.vstack(cand_lx).astype(np.uint8)
    lz_mat = np.vstack(cand_lz).astype(np.uint8)

    # Orthogonalize L_Z so that L_X @ L_Z_dual^T == I_k (mod 2):
    # Let G = L_X @ L_Z^T; we need M @ L_Z with M = (G^T)^{-1}, i.e. row-reduce [G^T | L_Z].
    gram_t = (lz_mat @ lx_mat.T) & 1  # G^T = L_Z @ L_X^T (k x k invertible over GF(2))
    ab = np.hstack([gram_t, lz_mat]).copy()
    for col in range(k):
        piv = -1
        for r in range(col, k):
            if ab[r, col]:
                piv = r
                break
        if piv == -1:
            raise RuntimeError("Singular CSS logical Gram matrix.")
        if piv != col:
            ab[[col, piv]] = ab[[piv, col]]
        for r in range(k):
            if r != col and ab[r, col]:
                ab[r] ^= ab[col]
    lz_dual = ab[:, k:] & 1
    return lx_mat, lz_dual


# ===========================================================================
# 1. CSS Stabilizer Codes (Surface, Color, and Bivariate Bicycle qLDPC)
# ===========================================================================


@dataclass
class QECStabilizerCode:
    """Calderbank–Shor–Steane (CSS) $[[n, k, d]]$ stabilizer code specification."""

    name: str
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    distance: int

    def __post_init__(self) -> None:
        self.hx = (np.asarray(self.hx, dtype=np.uint8) & 1)
        self.hz = (np.asarray(self.hz, dtype=np.uint8) & 1)
        self.lx = (np.asarray(self.lx, dtype=np.uint8) & 1)
        self.lz = (np.asarray(self.lz, dtype=np.uint8) & 1)
        self.validate()

    @property
    def num_physical_qubits(self) -> int:
        return int(self.hx.shape[1])

    @property
    def num_logical_qubits(self) -> int:
        return int(self.lx.shape[0])

    @property
    def encoding_rate(self) -> float:
        return float(self.num_logical_qubits / max(1, self.num_physical_qubits))

    def validate(self) -> None:
        if np.any((self.hx @ self.hz.T) & 1):
            raise ValueError(f"CSS orthogonality H_X H_Z^T == 0 (mod 2) violated in '{self.name}'.")
        if np.any((self.lx @ self.hz.T) & 1):
            raise ValueError(f"L_X does not commute with H_Z in '{self.name}'.")
        if np.any((self.lz @ self.hx.T) & 1):
            raise ValueError(f"L_Z does not commute with H_X in '{self.name}'.")
        k = self.lx.shape[0]
        gram = (self.lx @ self.lz.T) & 1
        if not np.array_equal(gram, np.eye(k, dtype=np.uint8)):
            raise ValueError(f"Logical symplectic pairing L_X L_Z^T == I_k violated in '{self.name}'.")


def steane_color_code() -> QECStabilizerCode:
    """Construct the $[[7, 1, 3]]$ 2D triangular Steane color code."""
    h = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    l_op = np.ones((1, 7), dtype=np.uint8)
    return QECStabilizerCode(
        name="steane_7_1_3_color",
        hx=h,
        hz=h.copy(),
        lx=l_op,
        lz=l_op.copy(),
        distance=3,
    )


def rotated_surface_code(distance: int = 3) -> QECStabilizerCode:
    """Construct the planar Rotated Surface Code $[[d^2, 1, d]]$ for odd distance $d \\ge 3$."""
    d = int(distance)
    if d < 3 or d % 2 == 0:
        raise ValueError(f"Rotated surface code requires odd distance >= 3, got {d}.")
    n = d * d

    def q(r: int, c: int) -> int:
        return r * d + c

    hx_rows: list[np.ndarray] = []
    hz_rows: list[np.ndarray] = []

    # Weight-4 bulk plaquettes
    for r in range(d - 1):
        for c in range(d - 1):
            row = np.zeros(n, dtype=np.uint8)
            row[[q(r, c), q(r, c + 1), q(r + 1, c), q(r + 1, c + 1)]] = 1
            if (r + c) % 2 == 0:
                hx_rows.append(row)
            else:
                hz_rows.append(row)

    # Top & bottom weight-2 X-stabilizers
    for c in range(1, d - 1, 2):
        row = np.zeros(n, dtype=np.uint8)
        row[[q(0, c), q(0, c + 1)]] = 1
        hx_rows.append(row)
    for c in range(0, d - 1, 2):
        row = np.zeros(n, dtype=np.uint8)
        row[[q(d - 1, c), q(d - 1, c + 1)]] = 1
        hx_rows.append(row)

    # Left & right weight-2 Z-stabilizers
    for r in range(0, d - 1, 2):
        row = np.zeros(n, dtype=np.uint8)
        row[[q(r, 0), q(r + 1, 0)]] = 1
        hz_rows.append(row)
    for r in range(1, d - 1, 2):
        row = np.zeros(n, dtype=np.uint8)
        row[[q(r, d - 1), q(r + 1, d - 1)]] = 1
        hz_rows.append(row)

    lx = np.zeros((1, n), dtype=np.uint8)
    for r in range(d):
        lx[0, q(r, 0)] = 1

    lz = np.zeros((1, n), dtype=np.uint8)
    for c in range(d):
        lz[0, q(0, c)] = 1

    return QECStabilizerCode(
        name=f"rotated_surface_{n}_1_{d}",
        hx=np.vstack(hx_rows),
        hz=np.vstack(hz_rows),
        lx=lx,
        lz=lz,
        distance=d,
    )


def bivariate_bicycle_qldpc_code(
    ell: int = 6,
    m: int = 6,
    a_powers: Sequence[tuple[int, int]] = ((3, 0), (0, 1), (0, 2)),
    b_powers: Sequence[tuple[int, int]] = ((0, 3), (1, 0), (2, 0)),
    estimated_distance: int = 6,
) -> QECStabilizerCode:
    """Construct a high-rate Bivariate Bicycle qLDPC code (Bravyi et al., Nature 2024)
    over $\\mathbb{F}_2[x, y] / (x^\\ell - 1, y^m - 1)$.

    With default parameters ``(ell=6, m=6, A=x^3+y+y^2, B=y^3+x+x^2)``, builds the celebrated
    **[[72, 12, 6]]** weight-6 Bivariate Bicycle code ($10\\times$ higher encoding density than a
    distance-6 surface code).
    """
    c_ell = np.roll(np.eye(ell, dtype=np.uint8), shift=1, axis=1)
    c_m = np.roll(np.eye(m, dtype=np.uint8), shift=1, axis=1)
    sx = np.kron(c_ell, np.eye(m, dtype=np.uint8))
    sy = np.kron(np.eye(ell, dtype=np.uint8), c_m)
    dim = ell * m

    def _poly_mat(powers: Sequence[tuple[int, int]]) -> np.ndarray:
        acc = np.zeros((dim, dim), dtype=np.uint8)
        for px, py in powers:
            term = np.linalg.matrix_power(sx, int(px) % ell) @ np.linalg.matrix_power(sy, int(py) % m)
            acc ^= (term.astype(np.uint8) & 1)
        return acc

    a_mat = _poly_mat(a_powers)
    b_mat = _poly_mat(b_powers)
    hx = np.hstack([a_mat, b_mat]) & 1
    hz = np.hstack([b_mat.T, a_mat.T]) & 1
    lx, lz = _extract_css_logical_operators(hx, hz)
    n = 2 * dim
    k = lx.shape[0]
    return QECStabilizerCode(
        name=f"bivariate_bicycle_{n}_{k}_{estimated_distance}",
        hx=hx,
        hz=hz,
        lx=lx,
        lz=lz,
        distance=estimated_distance,
    )


# ===========================================================================
# 2. Belief Propagation + Ordered Statistics Decoder (BP-OSD)
# ===========================================================================


class BeliefPropagationOSDDecoder:
    """Damped Log-LLR Belief Propagation + Ordered Statistics Decoding (``BP-OSD``)
    for arbitrary CSS/qLDPC parity-check matrices $H \\in \\mathbb{F}_2^{m \\times n}$.
    """

    def __init__(
        self,
        parity_check_matrix: np.ndarray,
        *,
        error_rate: float = 0.01,
        max_bp_iters: int = 25,
        damping: float = 0.5,
        osd_order: int = 1,
    ) -> None:
        self.h = (np.asarray(parity_check_matrix, dtype=np.uint8) & 1)
        self.m, self.n = self.h.shape
        p = min(max(float(error_rate), 1e-7), 0.49)
        self.error_rate = p
        self.prior_llr = math.log((1.0 - p) / p)
        self.max_bp_iters = int(max_bp_iters)
        self.damping = float(damping)
        self.osd_order = int(osd_order)

        # Precompute Tanner graph adjacency lists
        self.check_neighbors = [np.flatnonzero(self.h[i]) for i in range(self.m)]
        self.var_neighbors = [np.flatnonzero(self.h[:, j]) for j in range(self.n)]

    def decode(self, syndrome: np.ndarray, *, force_python: bool = False) -> np.ndarray:
        """Decode binary syndrome $s \\in \\{0, 1\\}^m$ into estimated error $\\hat{e} \\in \\{0, 1\\}^n$."""
        from tqg.native_accel import bp_osd_decode_fast

        s = (np.asarray(syndrome, dtype=np.uint8) & 1).reshape(self.m)
        if not np.any(s):
            return np.zeros(self.n, dtype=np.uint8)

        fast_e = bp_osd_decode_fast(
            self.h,
            s,
            error_rate=self.error_rate,
            max_bp_iters=self.max_bp_iters,
            damping=self.damping,
            osd_order=self.osd_order,
            force_python=force_python,
        )
        if fast_e is not None:
            return fast_e

        # Message matrices on edges (m x n sparse via dense array for medium-scale codes)
        msg_v2c = np.zeros((self.m, self.n), dtype=float)
        for j in range(self.n):
            msg_v2c[self.var_neighbors[j], j] = self.prior_llr
        msg_c2v = np.zeros((self.m, self.n), dtype=float)
        posterior_llr = np.full(self.n, self.prior_llr, dtype=float)

        for _ in range(self.max_bp_iters):
            # Check-to-variable tanh rule
            for i in range(self.m):
                nbrs = self.check_neighbors[i]
                if nbrs.size == 0:
                    continue
                t_vals = np.tanh(0.5 * np.clip(msg_v2c[i, nbrs], -30.0, 30.0))
                sign_s = -1.0 if s[i] else 1.0
                for idx_k, j in enumerate(nbrs):
                    # Product excluding idx_k
                    prod = sign_s
                    for idx_other, val in enumerate(t_vals):
                        if idx_other != idx_k:
                            prod *= val
                    prod = min(max(prod, -1.0 + 1e-15), 1.0 - 1e-15)
                    new_msg = 2.0 * math.atanh(prod)
                    msg_c2v[i, j] = (1.0 - self.damping) * new_msg + self.damping * msg_c2v[i, j]

            # Variable-to-check & posterior LLR
            for j in range(self.n):
                checks = self.var_neighbors[j]
                total = self.prior_llr + float(np.sum(msg_c2v[checks, j]))
                posterior_llr[j] = total
                if checks.size > 0:
                    msg_v2c[checks, j] = total - msg_c2v[checks, j]

            e_hat = (posterior_llr < 0.0).astype(np.uint8)
            if np.array_equal((self.h @ e_hat) & 1, s):
                return e_hat

        # Fallback: Ordered Statistics Decoding (OSD-0 + combination sweep OSD-1)
        return self._osd_postprocess(s, posterior_llr)

    def _osd_postprocess(self, s: np.ndarray, posterior_llr: np.ndarray) -> np.ndarray:
        # Order variables from LEAST reliable (most likely in error: lowest signed LLR) to MOST reliable
        col_order = np.argsort(posterior_llr)
        h_perm = self.h[:, col_order].copy()
        aug = np.hstack([h_perm, s[:, None]]).astype(np.uint8)

        rows, _ = h_perm.shape
        piv_cols: list[int] = []
        r = 0
        for c in range(self.n):
            if r >= rows:
                break
            piv = -1
            for i in range(r, rows):
                if aug[i, c]:
                    piv = i
                    break
            if piv == -1:
                continue
            if piv != r:
                aug[[r, piv]] = aug[[piv, r]]
            for i in range(rows):
                if i != r and aug[i, c]:
                    aug[i] ^= aug[r]
            piv_cols.append(c)
            r += 1

        rank = len(piv_cols)
        piv_set = set(piv_cols)
        free_cols = [c for c in range(self.n) if c not in piv_set]
        rhs = aug[:rank, self.n]

        # OSD-0 solution: set all free_cols = 0, pivot bits = rhs
        e_perm_best = np.zeros(self.n, dtype=np.uint8)
        for idx_r, pc in enumerate(piv_cols):
            e_perm_best[pc] = rhs[idx_r]
        best_weight = int(np.sum(e_perm_best))

        # OSD-1 search over top least-reliable non-pivot columns
        if self.osd_order >= 1 and free_cols:
            search_width = min(len(free_cols), 24)
            for fc in free_cols[:search_width]:
                cand = np.zeros(self.n, dtype=np.uint8)
                cand[fc] = 1
                for idx_r, pc in enumerate(piv_cols):
                    cand[pc] = rhs[idx_r] ^ aug[idx_r, fc]
                w = int(np.sum(cand))
                if w < best_weight:
                    best_weight = w
                    e_perm_best = cand

        e_out = np.zeros(self.n, dtype=np.uint8)
        e_out[col_order] = e_perm_best
        return e_out

    def decode_batch(self, syndromes: np.ndarray, *, force_python: bool = False) -> np.ndarray:
        """Decode a `(B, m)` batch of binary syndromes in parallel."""
        from tqg.native_accel import bp_osd_decode_fast

        s_mat = (np.asarray(syndromes, dtype=np.uint8) & 1).reshape(-1, self.m)
        fast_b = bp_osd_decode_fast(
            self.h,
            s_mat,
            error_rate=self.error_rate,
            max_bp_iters=self.max_bp_iters,
            damping=self.damping,
            osd_order=self.osd_order,
            force_python=force_python,
        )
        if fast_b is not None:
            return fast_b
        return np.vstack([self.decode(row, force_python=True) for row in s_mat])


def simulate_memory_logical_error_rate(
    code: QECStabilizerCode,
    phys_error_rate: float,
    *,
    shots: int = 300,
    seed: int = 42,
    force_python: bool = False,
) -> dict[str, Any]:
    """Run a Monte-Carlo code-capacity CSS quantum memory experiment decoded by ``BP-OSD``."""
    from tqg.native_accel import simulate_css_memory_fast

    rng = np.random.default_rng(seed)
    n = code.num_physical_qubits
    ex_batch = np.empty((shots, n), dtype=np.uint8)
    ez_batch = np.empty((shots, n), dtype=np.uint8)
    for idx in range(shots):
        ex_batch[idx] = (rng.random(n) < phys_error_rate).astype(np.uint8)
        ez_batch[idx] = (rng.random(n) < phys_error_rate).astype(np.uint8)

    fast_fails = simulate_css_memory_fast(
        code.hx,
        code.hz,
        code.lx,
        code.lz,
        ex_batch,
        ez_batch,
        error_rate=phys_error_rate,
        force_python=force_python,
    )
    if fast_fails is not None:
        logical_failures = fast_fails
    else:
        dec_z = BeliefPropagationOSDDecoder(code.hz, error_rate=phys_error_rate)
        dec_x = BeliefPropagationOSDDecoder(code.hx, error_rate=phys_error_rate)
        logical_failures = 0
        for idx in range(shots):
            ex = ex_batch[idx]
            sz = (code.hz @ ex) & 1
            ex_hat = dec_z.decode(sz, force_python=True)
            res_x = ex ^ ex_hat

            ez = ez_batch[idx]
            sx = (code.hx @ ez) & 1
            ez_hat = dec_x.decode(sx, force_python=True)
            res_z = ez ^ ez_hat

            fail_x = bool(np.any((code.lz @ res_x) & 1))
            fail_z = bool(np.any((code.lx @ res_z) & 1))
            if fail_x or fail_z:
                logical_failures += 1

    return {
        "code_name": code.name,
        "num_physical_qubits": n,
        "num_logical_qubits": code.num_logical_qubits,
        "distance": code.distance,
        "phys_error_rate": phys_error_rate,
        "shots": shots,
        "logical_failures": logical_failures,
        "logical_error_rate": float(logical_failures / max(1, shots)),
    }


# ===========================================================================
# 3. Surface-Code Lattice Surgery Compiler
# ===========================================================================


@dataclass(frozen=True)
class LatticeSurgeryOp:
    """Elementary surface-code Lattice Surgery instruction."""

    opcode: str
    patches: tuple[int, ...]
    qec_cycles: int
    magic_states_consumed: int = 0
    note: str = ""


@dataclass
class LatticeSurgerySchedule:
    """Fault-tolerant Lattice Surgery lowered program (``DialectLevel.HARDWARE_LOWERED``)."""

    code_distance: int
    num_logical_data_patches: int
    num_routing_ancilla_patches: int
    num_magic_factory_patches: int
    operations: list[LatticeSurgeryOp] = field(default_factory=list)

    @property
    def total_qec_cycles(self) -> int:
        return sum(op.qec_cycles for op in self.operations)

    @property
    def total_magic_states(self) -> int:
        return sum(op.magic_states_consumed for op in self.operations)

    @property
    def physical_qubit_footprint(self) -> int:
        """Estimate physical qubits ($2 d^2$ data+syndrome qubits per surface-code patch)."""
        total_patches = (
            self.num_logical_data_patches
            + self.num_routing_ancilla_patches
            + self.num_magic_factory_patches
        )
        return int(2 * (self.code_distance**2) * total_patches)


def compile_to_lattice_surgery(
    ir: QuantumIRCircuit,
    *,
    code_distance: int = 7,
    rotation_synthesis_eps: float = 1e-8,
) -> LatticeSurgerySchedule:
    """Compile a logical ``QuantumIRCircuit`` into an explicit Surface-Code Lattice Surgery schedule."""
    d = int(code_distance)
    n_log = ir.num_qubits
    routing_patches = max(2, math.ceil(0.5 * n_log))
    magic_patches = 15  # One 15-to-1 T-state distillation factory footprint
    ops: list[LatticeSurgeryOp] = []
    anc_patch = n_log  # First routing bus patch index

    t_per_rot = max(4, int(math.ceil(3.02 * math.log2(1.0 / max(rotation_synthesis_eps, 1e-15)))))

    for inst in ir.instructions:
        g = inst.name
        qs = inst.qubits
        if g in ("x", "y", "z"):
            ops.append(LatticeSurgeryOp("PAULI_FRAME_UPDATE", qs, 0, 0, f"Software {g.upper()} frame track"))
        elif g == "h":
            ops.append(LatticeSurgeryOp("PATCH_HADAMARD_ROTATE", qs, 3 * d, 0, "Transversal H + boundary rotation"))
        elif g in ("s", "sdg"):
            ops.append(LatticeSurgeryOp("TWIST_Y_BRAID_S", qs, 2 * d, 0, f"Catalytic {g.upper()} twist measurement"))
        elif g in ("t", "tdg"):
            ops.append(
                LatticeSurgeryOp(
                    "MAGIC_STATE_INJECT_T",
                    (qs[0], anc_patch),
                    2 * d,
                    1,
                    "ZZ merge with |T> magic patch + conditional S fixup",
                )
            )
        elif g == "cx":
            c, t = qs
            ops.append(LatticeSurgeryOp("MERGE_SPLIT_ZZ", (c, anc_patch), d, 0, "Control-ancilla ZZ lattice merge"))
            ops.append(LatticeSurgeryOp("MERGE_SPLIT_XX", (anc_patch, t), d, 0, "Ancilla-target XX lattice merge"))
        elif g == "cz":
            q0, q1 = qs
            ops.append(LatticeSurgeryOp("PATCH_HADAMARD_ROTATE", (q1,), 3 * d, 0))
            ops.append(LatticeSurgeryOp("MERGE_SPLIT_ZZ", (q0, anc_patch), d, 0))
            ops.append(LatticeSurgeryOp("MERGE_SPLIT_XX", (anc_patch, q1), d, 0))
            ops.append(LatticeSurgeryOp("PATCH_HADAMARD_ROTATE", (q1,), 3 * d, 0))
        elif g == "swap":
            ops.append(LatticeSurgeryOp("PATCH_RELABEL_SWAP", qs, 0, 0, "Logical patch pointer swap"))
        elif g in ("rx", "ry", "rz", "p", "u"):
            ops.append(
                LatticeSurgeryOp(
                    "ROSS_SELINGER_T_SYNTHESIS",
                    (qs[0], anc_patch),
                    2 * d * t_per_rot,
                    t_per_rot,
                    f"Synthesize {g} into {t_per_rot} T injections",
                )
            )
        elif g in ("cp", "crx", "cry", "crz"):
            ops.append(
                LatticeSurgeryOp(
                    "CONTROLLED_ROTATION_SYNTHESIS",
                    (qs[0], qs[1], anc_patch),
                    2 * d * (2 * t_per_rot + 2),
                    2 * t_per_rot,
                    f"Controlled-{g} decomposition via 2 CX + 2 single-qubit synthesis blocks",
                )
            )
        elif g in ("measure", "reset", "barrier"):
            cyc = d if g in ("measure", "reset") else 0
            ops.append(LatticeSurgeryOp(f"PATCH_{g.upper()}", qs, cyc, 0))
        else:
            ops.append(LatticeSurgeryOp("GENERIC_MULTI_PATCH_SYNTHESIS", qs, 6 * d, 7, f"Fallback for {g}"))

    return LatticeSurgerySchedule(
        code_distance=d,
        num_logical_data_patches=n_log,
        num_routing_ancilla_patches=routing_patches,
        num_magic_factory_patches=magic_patches,
        operations=ops,
    )
