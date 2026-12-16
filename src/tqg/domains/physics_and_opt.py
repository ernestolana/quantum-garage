"""Condensed-Matter 2D Lattices, Bosonic Encodings & QUBO / Sparse Matrix Importers (Item 17)."""

from __future__ import annotations

import math
from typing import Any, Literal
import numpy as np

from tqg.core.operators import FermionicHamiltonian, PauliHamiltonian


def square_lattice_edges(rows: int, cols: int, periodic: bool = False) -> tuple[int, list[tuple[int, int]]]:
    """Generate ``(num_sites, edges)`` for a 2D ``rows x cols`` square lattice."""
    edges: set[tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols or (periodic and cols > 2):
                v = r * cols + ((c + 1) % cols)
                edges.add((min(u, v), max(u, v)))
            if r + 1 < rows or (periodic and rows > 2):
                v = ((r + 1) % rows) * cols + c
                edges.add((min(u, v), max(u, v)))
    return rows * cols, sorted(edges)


def honeycomb_lattice_edges(rows: int, cols: int) -> tuple[int, list[tuple[int, int]]]:
    """Generate ``(num_sites, edges)`` for a 2D brick-wall honeycomb lattice ($2 \\cdot \\text{rows} \\cdot \\text{cols}$ sites)."""
    n_sites = 2 * rows * cols
    edges: set[tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            a = 2 * (r * cols + c)
            b = a + 1
            edges.add((a, b))
            if c + 1 < cols:
                next_a = 2 * (r * cols + (c + 1))
                edges.add((b, next_a))
            if r + 1 < rows:
                below_a = 2 * ((r + 1) * cols + c)
                edges.add((b, below_a))
    return n_sites, sorted(edges)


def kagome_lattice_edges(cells_x: int, cells_y: int) -> tuple[int, list[tuple[int, int]]]:
    """Generate ``(num_sites, edges)`` for a 2D Kagome corner-sharing triangle lattice ($3 \\cdot c_x \\cdot c_y$ sites)."""
    n_sites = 3 * cells_x * cells_y
    edges: set[tuple[int, int]] = set()
    for y in range(cells_y):
        for x in range(cells_x):
            base = 3 * (y * cells_x + x)
            s0, s1, s2 = base, base + 1, base + 2
            edges.update([(s0, s1), (s1, s2), (s0, s2)])
            if x + 1 < cells_x:
                right_s0 = 3 * (y * cells_x + (x + 1))
                edges.add((s1, right_s0))
            if y + 1 < cells_y:
                up_s0 = 3 * ((y + 1) * cells_x + x)
                edges.add((s2, up_s0))
    return n_sites, sorted(edges)


def lattice_heisenberg_2d(
    lattice: Literal["square", "honeycomb", "kagome"],
    dim_x: int,
    dim_y: int,
    *,
    jx: float = 1.0,
    jy: float = 1.0,
    jz: float = 1.0,
    hz: float = 0.0,
) -> PauliHamiltonian:
    """Build a 2D Heisenberg XYZ spin Hamiltonian on a Square, Honeycomb, or Kagome lattice."""
    if lattice == "square":
        n, edges = square_lattice_edges(dim_x, dim_y)
    elif lattice == "honeycomb":
        n, edges = honeycomb_lattice_edges(dim_x, dim_y)
    elif lattice == "kagome":
        n, edges = kagome_lattice_edges(dim_x, dim_y)
    else:
        raise ValueError(f"Unknown 2D lattice '{lattice}'.")

    sparse: list[tuple[str, list[int], float]] = []
    for u, v in edges:
        if abs(jx) > 1e-15:
            sparse.append(("XX", [u, v], float(jx)))
        if abs(jy) > 1e-15:
            sparse.append(("YY", [u, v], float(jy)))
        if abs(jz) > 1e-15:
            sparse.append(("ZZ", [u, v], float(jz)))
    if abs(hz) > 1e-15:
        for i in range(n):
            sparse.append(("Z", [i], float(hz)))
    return PauliHamiltonian.from_sparse_terms(n, sparse, label=f"Heisenberg2D_{lattice}_{n}q")


def fermi_hubbard_2d(
    rows: int,
    cols: int,
    *,
    t_hop: float = 1.0,
    u_onsite: float = 4.0,
    chemical_potential: float = 0.0,
    mapping: str = "jordan_wigner",
) -> PauliHamiltonian:
    """Build a 2D spinful Fermi–Hubbard Hamiltonian ($2 \\cdot \\text{rows} \\cdot \\text{cols}$ qubits)."""
    n_sites, edges = square_lattice_edges(rows, cols)
    n_modes = 2 * n_sites
    h1: dict[tuple[int, int], complex] = {}
    h2: dict[tuple[int, int, int, int], complex] = {}

    for u, v in edges:
        for spin in (0, 1):
            p, q = 2 * u + spin, 2 * v + spin
            h1[(p, q)] = -float(t_hop)
            h1[(q, p)] = -float(t_hop)
    for site in range(n_sites):
        up, dn = 2 * site, 2 * site + 1
        if abs(chemical_potential) > 1e-15:
            h1[(up, up)] = -float(chemical_potential)
            h1[(dn, dn)] = -float(chemical_potential)
        # U n_up n_dn = U a_up^\dagger a_dn^\dagger a_dn a_up  =>  1/2 * (2 U) in two_body
        if abs(u_onsite) > 1e-15:
            h2[(up, dn, dn, up)] = float(u_onsite)
            h2[(dn, up, up, dn)] = float(u_onsite)

    ferm = FermionicHamiltonian(num_modes=n_modes, one_body=h1, two_body=h2, label=f"Hubbard2D_{rows}x{cols}")
    return ferm.to_pauli_hamiltonian(mapping=mapping)


def bose_hubbard_1d(
    num_sites: int,
    qubits_per_site: int = 2,
    *,
    t_hop: float = 1.0,
    u_onsite: float = 2.0,
    encoding: Literal["binary", "gray"] = "binary",
) -> PauliHamiltonian:
    """Build a truncated Fock-space Bose–Hubbard Hamiltonian ($n_{\\max} = 2^b - 1$ bosons/site)
    supporting both standard **binary** and **Gray-code** bosonic qubit encodings!
    """
    d_loc = 1 << qubits_per_site

    def _fock_basis_idx(n_occ: int) -> int:
        return (n_occ ^ (n_occ >> 1)) if encoding == "gray" else n_occ

    # Build local creation b^\dagger and number n_op in the chosen d_loc x d_loc qubit basis
    b_dag = np.zeros((d_loc, d_loc), dtype=complex)
    n_op = np.zeros((d_loc, d_loc), dtype=complex)
    for n_occ in range(d_loc):
        idx_n = _fock_basis_idx(n_occ)
        n_op[idx_n, idx_n] = float(n_occ)
        if n_occ + 1 < d_loc:
            idx_np1 = _fock_basis_idx(n_occ + 1)
            b_dag[idx_np1, idx_n] = math.sqrt(float(n_occ + 1))
    b_ann = b_dag.conj().T
    onsite_mat = 0.5 * float(u_onsite) * (n_op @ (n_op - np.eye(d_loc)))

    total_dim = d_loc**num_sites
    if total_dim > (1 << 10):
        raise ValueError("Use num_sites * qubits_per_site <= 10 for dense local bosonic tensor assembly.")

    full_h = np.zeros((total_dim, total_dim), dtype=complex)
    eyes = [np.eye(d_loc, dtype=complex) for _ in range(num_sites)]

    def _kron_list(mats: list[np.ndarray]) -> np.ndarray:
        acc = mats[0]
        for m in mats[1:]:
            acc = np.kron(acc, m)
        return acc

    for s in range(num_sites):
        ops = list(eyes)
        ops[s] = onsite_mat
        full_h += _kron_list(ops)

    for s in range(num_sites - 1):
        ops1 = list(eyes)
        ops1[s], ops1[s + 1] = b_dag, b_ann
        ops2 = list(eyes)
        ops2[s], ops2[s + 1] = b_ann, b_dag
        full_h += -float(t_hop) * (_kron_list(ops1) + _kron_list(ops2))

    return PauliHamiltonian.from_matrix(full_h, endianness="big", label=f"BoseHubbard_{encoding}")


def qubo_to_ising_hamiltonian(
    qubo_matrix: np.ndarray,
    constant: float = 0.0,
) -> PauliHamiltonian:
    """Map QUBO objective $E(x) = x^T Q x + c_0$ ($x \\in \\{0, 1\\}^n$) into an exact Ising
    ``PauliHamiltonian`` via $x_i = (I - Z_i) / 2$.
    """
    q_mat = np.asarray(qubo_matrix, dtype=float)
    if q_mat.ndim != 2 or q_mat.shape[0] != q_mat.shape[1]:
        raise ValueError("QUBO matrix Q must be square 2D.")
    n = q_mat.shape[0]
    # Symmetrize off-diagonals since x_i x_j == x_j x_i and x_i^2 == x_i
    q_sym = 0.5 * (q_mat + q_mat.T)

    offset = float(constant)
    h_z = np.zeros(n, dtype=float)
    sparse: list[tuple[str, list[int], float]] = []

    for i in range(n):
        # q_ii * (1 - Z_i)/2
        offset += 0.5 * q_sym[i, i]
        h_z[i] += -0.5 * q_sym[i, i]
        for j in range(i + 1, n):
            # 2 * q_sym[i, j] * (1 - Z_i)/2 * (1 - Z_j)/2 = 0.5 q_ij (1 - Z_i - Z_j + Z_i Z_j)
            w = q_sym[i, j]
            offset += 0.5 * w
            h_z[i] += -0.5 * w
            h_z[j] += -0.5 * w
            if abs(0.5 * w) > 1e-15:
                sparse.append(("ZZ", [i, j], 0.5 * w))

    for i in range(n):
        if abs(h_z[i]) > 1e-15:
            sparse.append(("Z", [i], float(h_z[i])))
    if abs(offset) > 1e-15:
        sparse.append(("", [], offset))

    return PauliHamiltonian.from_sparse_terms(n, sparse, label=f"QUBO_{n}q")
