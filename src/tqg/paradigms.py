"""Beyond Gate-Based Qubits: Heterogeneous Qudits ($d \\ge 2$), Continuous-Variable (CV)
Gaussian Photonics, and Analog Rydberg / Quantum Annealing Schedules (Frontier 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Sequence
import numpy as np
import scipy.linalg


# ===========================================================================
# 1. Heterogeneous Qudit / Hybrid Qubit-Boson Circuit & Hamiltonian Engine
# ===========================================================================


def qudit_clock_z(d: int) -> np.ndarray:
    """Generalized Weyl–Heisenberg clock operator $Z_d = \\sum_{k=0}^{d-1} e^{2\\pi i k / d} |k\\rangle\\langle k|$."""
    omega = np.exp(2.0j * math.pi / d)
    return np.diag([omega**k for k in range(d)])


def qudit_shift_x(d: int) -> np.ndarray:
    """Generalized cyclic shift operator $X_d |k\\rangle = |(k + 1) \\bmod d\\rangle$."""
    mat = np.zeros((d, d), dtype=complex)
    for k in range(d):
        mat[(k + 1) % d, k] = 1.0
    return mat


def qudit_fourier_gate(d: int) -> np.ndarray:
    """$d$-dimensional Quantum Fourier Transform $F_d |j\\rangle = \\frac{1}{\\sqrt{d}} \\sum_{k=0}^{d-1} e^{2\\pi i j k / d} |k\\rangle$."""
    omega = np.exp(2.0j * math.pi / d)
    idx = np.arange(d)
    return (omega ** np.outer(idx, idx)) / math.sqrt(d)


def qudit_givens_rotation(d: int, level_a: int, level_b: int, theta: float, phi: float = 0.0) -> np.ndarray:
    """Two-level $SU(2)$ subspace rotation on $|\\text{level\\_a}\\rangle \\leftrightarrow |\\text{level\\_b}\\rangle$ inside $\\mathbb{C}^d$."""
    mat = np.eye(d, dtype=complex)
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    mat[level_a, level_a] = c
    mat[level_a, level_b] = -np.exp(-1.0j * phi) * s
    mat[level_b, level_a] = np.exp(1.0j * phi) * s
    mat[level_b, level_b] = c
    return mat


def qudit_csum_gate(d: int) -> np.ndarray:
    """Two-qudit Controlled-SUM gate $\\text{CSUM}|a, b\\rangle = |a, (a + b) \\bmod d\\rangle$ on $\\mathbb{C}^d \\otimes \\mathbb{C}^d$."""
    dim = d * d
    mat = np.zeros((dim, dim), dtype=complex)
    for a in range(d):
        for b in range(d):
            col = a * d + b
            row = a * d + ((a + b) % d)
            mat[row, col] = 1.0
    return mat


@dataclass
class QuditCircuit:
    """Quantum circuit over heterogeneous local dimensions ``dims = (d_0, d_1, ..., d_{n-1})``
    (supporting qutrits $d=3$, ququarts $d=4$, and hybrid qubit-oscillator registers $(2, N_{\\text{fock}})$).
    """

    dims: tuple[int, ...]
    operations: list[tuple[tuple[int, ...], np.ndarray]] = field(default_factory=list)

    @property
    def hilbert_dim(self) -> int:
        prod = 1
        for d in self.dims:
            prod *= int(d)
        return prod

    def append(self, unitary: np.ndarray, wires: Sequence[int]) -> None:
        ws = tuple(int(w) for w in wires)
        sub_dim = 1
        for w in ws:
            sub_dim *= self.dims[w]
        u = np.asarray(unitary, dtype=complex)
        if u.shape != (sub_dim, sub_dim):
            raise ValueError(f"Expected ({sub_dim}, {sub_dim}) unitary on wires {ws}, got {u.shape}.")
        self.operations.append((ws, u))

    def append_hamiltonian_evolution(self, h_matrix: np.ndarray, time: float, wires: Sequence[int]) -> None:
        """Append exact qudit/hybrid time evolution $\\exp(-i H t)$ on ``wires``."""
        u = scipy.linalg.expm(-1.0j * np.asarray(h_matrix, dtype=complex) * float(time))
        self.append(u, wires)

    def simulate(self, initial_levels: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        """Simulate the heterogeneous qudit tensor statevector in $\\bigotimes_k \\mathbb{C}^{d_k}$."""
        n = len(self.dims)
        if initial_levels is None:
            psi = np.zeros(self.hilbert_dim, dtype=complex)
            psi[0] = 1.0
        elif isinstance(initial_levels, np.ndarray) and initial_levels.ndim == 1 and initial_levels.shape[0] == self.hilbert_dim:
            psi = initial_levels.astype(complex) / np.linalg.norm(initial_levels)
        else:
            lvls = tuple(int(x) for x in initial_levels)
            tensor0 = np.zeros(self.dims, dtype=complex)
            tensor0[lvls] = 1.0
            psi = tensor0.reshape(self.hilbert_dim)

        tensor = psi.reshape(self.dims)
        for ws, u in self.operations:
            k = len(ws)
            sub_dims = [self.dims[w] for w in ws]
            op_tensor = u.reshape(sub_dims + sub_dims)
            contracted = np.tensordot(op_tensor, tensor, axes=(list(range(k, 2 * k)), list(ws)))
            curr_axes = list(ws) + [ax for ax in range(n) if ax not in ws]
            tensor = np.transpose(contracted, np.argsort(curr_axes))

        return tensor.reshape(self.hilbert_dim)


# ===========================================================================
# 2. Continuous-Variable (CV) Gaussian Photonic Simulator
# ===========================================================================


class GaussianCVProgram:
    """Exact $2M \\times 2M$ symplectic phase-space simulator for $M$-mode Gaussian photonic circuits.

    Uses convention $[\\hat{q}_j, \\hat{p}_k] = 2 i \\delta_{jk}$ ($\\hbar = 2$), where the vacuum state
    $|0\\rangle^{\\otimes M}$ has mean $\\bar{r} = 0$ and covariance $V = I_{2M}$.
    """

    def __init__(self, num_modes: int) -> None:
        self.num_modes = int(num_modes)
        self.mean = np.zeros(2 * self.num_modes, dtype=float)
        self.cov = np.eye(2 * self.num_modes, dtype=float)

    def _apply_symplectic(self, s_mat: np.ndarray) -> None:
        self.mean = s_mat @ self.mean
        self.cov = s_mat @ self.cov @ s_mat.T

    def displace(self, mode: int, alpha: complex) -> None:
        """Apply displacement operator $D(\\alpha)$ shifting $(\\Delta q, \\Delta p) = (2 \\operatorname{Re}\\alpha, 2 \\operatorname{Im}\\alpha)$."""
        self.mean[2 * mode] += 2.0 * float(np.real(alpha))
        self.mean[2 * mode + 1] += 2.0 * float(np.imag(alpha))

    def phase_shift(self, mode: int, theta: float) -> None:
        """Apply single-mode optical phase shifter $R(\\theta) = \\exp(-i \\theta \\hat{n})$."""
        s = np.eye(2 * self.num_modes, dtype=float)
        c_t, s_t = math.cos(theta), math.sin(theta)
        s[2 * mode : 2 * mode + 2, 2 * mode : 2 * mode + 2] = np.array([[c_t, s_t], [-s_t, c_t]])
        self._apply_symplectic(s)

    def squeeze(self, mode: int, r: float, phi: float = 0.0) -> None:
        """Apply single-mode squeezing gate $S(r, \\phi)$."""
        s = np.eye(2 * self.num_modes, dtype=float)
        ch, sh = math.cosh(r), math.sinh(r)
        cp, sp_v = math.cos(phi), math.sin(phi)
        block = np.array(
            [
                [ch - sh * cp, -sh * sp_v],
                [-sh * sp_v, ch + sh * cp],
            ],
            dtype=float,
        )
        s[2 * mode : 2 * mode + 2, 2 * mode : 2 * mode + 2] = block
        self._apply_symplectic(s)

    def beamsplitter(self, mode_a: int, mode_b: int, theta: float = 0.25 * math.pi, phi: float = 0.0) -> None:
        """Apply two-mode beamsplitter $BS(\\theta, \\phi)$ ($\\theta = \\pi/4$ is 50:50)."""
        s = np.eye(2 * self.num_modes, dtype=float)
        ct, st = math.cos(theta), math.sin(theta)
        cp, sp_v = math.cos(phi), math.sin(phi)
        ia, ib = 2 * mode_a, 2 * mode_b
        s[ia : ia + 2, ia : ia + 2] = ct * np.eye(2)
        s[ib : ib + 2, ib : ib + 2] = ct * np.eye(2)
        rot_p = np.array([[cp, sp_v], [-sp_v, cp]], dtype=float)
        s[ia : ia + 2, ib : ib + 2] = -st * rot_p.T
        s[ib : ib + 2, ia : ia + 2] = st * rot_p
        self._apply_symplectic(s)

    def mean_photon_number(self, mode: int) -> float:
        """Return exact expected photon number $\\langle \\hat{n}_{\\text{mode}} \\rangle$."""
        v_qq = self.cov[2 * mode, 2 * mode]
        v_pp = self.cov[2 * mode + 1, 2 * mode + 1]
        q_m = self.mean[2 * mode]
        p_m = self.mean[2 * mode + 1]
        return float(0.25 * (v_qq + v_pp + q_m * q_m + p_m * p_m) - 0.5)

    def purity(self) -> float:
        """Return state purity $\\operatorname{Tr}(\\rho^2) = 1 / \\sqrt{\\det V}$."""
        return float(1.0 / math.sqrt(max(float(np.linalg.det(self.cov)), 1e-30)))


# ===========================================================================
# 3. Analog Neutral-Atom Rydberg & Adiabatic Annealing Schedule Simulator
# ===========================================================================


@dataclass
class AnalogRydbergProgram:
    """Continuous-time Neutral-Atom Rydberg Hamiltonian schedule:

    $$H(t) = \\frac{\\Omega(t)}{2} \\sum_i X_i - \\Delta(t) \\sum_i n_i + \\sum_{i < j} \\frac{C_6}{\\|\\mathbf{r}_i - \\mathbf{r}_j\\|^6} n_i n_j$$

    where $n_i = (I - Z_i)/2 = |1\\rangle\\langle 1|_i$ is the Rydberg excitation projector.
    """

    positions_um: list[tuple[float, float]]
    omega_fn: Callable[[float], float]
    delta_fn: Callable[[float], float]
    duration_us: float
    # Default C6 in rad/us * um^6 for 87Rb 70S_1/2: 2*pi * 862.690 MHz*um^6 = 5420.44 rad*um^6/us
    c6_coeff: float = 5420.44

    def simulate(self, steps: int = 200) -> np.ndarray:
        """Evolve $|0\\rangle^{\\otimes N}$ under $H(t)$ via midpoint exponential time-stepping."""
        n = len(self.positions_um)
        dim = 1 << n

        # Precompute diagonal Rydberg blockade + number vectors in big-endian basis |q_0 ... q_{n-1}>
        indices = np.arange(dim, dtype=np.int64)
        occ = np.column_stack([((indices >> (n - 1 - i)) & 1).astype(float) for i in range(n)])  # (dim, n)
        num_total = np.sum(occ, axis=1)  # sum_i n_i

        v_int = np.zeros(dim, dtype=float)
        for i in range(n):
            xi, yi = self.positions_um[i]
            for j in range(i + 1, n):
                xj, yj = self.positions_um[j]
                dist = math.hypot(xi - xj, yi - yj)
                v_ij = self.c6_coeff / (max(dist, 0.1) ** 6)
                v_int += v_ij * occ[:, i] * occ[:, j]

        # Build sum_i X_i dense matrix
        sum_x = np.zeros((dim, dim), dtype=complex)
        for i in range(n):
            bit_mask = 1 << (n - 1 - i)
            sum_x[indices, indices ^ bit_mask] += 1.0

        psi = np.zeros(dim, dtype=complex)
        psi[0] = 1.0
        dt = float(self.duration_us) / steps
        for s in range(steps):
            t_mid = (s + 0.5) * dt
            om = float(self.omega_fn(t_mid))
            dl = float(self.delta_fn(t_mid))
            # Symmetric Strang splitting: exp(-i H_diag dt/2) exp(-i (om/2 sum X) dt) exp(-i H_diag dt/2)
            diag_e = v_int - dl * num_total
            phase_half = np.exp(-0.5j * dt * diag_e)
            psi = phase_half * psi
            # Since X_i commute pairwise, exp(-i (om*dt/2) sum_i X_i) = bigotimes_i Rx(om * dt)!
            theta = om * dt
            rx_1q = np.array([[math.cos(0.5 * theta), -1.0j * math.sin(0.5 * theta)], [-1.0j * math.sin(0.5 * theta), math.cos(0.5 * theta)]], dtype=complex)
            tensor = psi.reshape([2] * n)
            for i in range(n):
                tensor = np.tensordot(rx_1q, tensor, axes=([1], [i]))
                tensor = np.moveaxis(tensor, 0, i)
            psi = phase_half * tensor.reshape(dim)

        return psi
