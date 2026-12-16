"""Quantum Chemistry Importers, Parity & Bravyi–Kitaev Transforms, and $Z_2$ Tapering (Item 16).

Implements:
1. Exact binary-basis $\\mathbb{F}_2$ isomorphism mapping Jordan–Wigner ``PauliHamiltonian`` to
   **Parity** and **Bravyi–Kitaev** (Fenwick tree) representations for arbitrary mode counts $N \\ge 1$,
   preserving exact many-body eigenspectra.
2. Standard **FCIDUMP** electronic integral parser (``fermionic_from_fcidump``) plus OpenFermion /
   PySCF integral tensor adapters (``fermionic_from_integrals``).
3. Automatic **$Z_2$ Symmetry Discovery & Qubit Tapering** (``taper_z2_symmetries``) removing
   stationary $Z$-only qubits across spin/particle-number sectors.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any
import numpy as np

from tqg.core.operators import FermionicHamiltonian, PauliHamiltonian, PauliTerm, _PAULI_MULT


def _gf2_inverse_lower_triangular(mat: np.ndarray) -> np.ndarray:
    """Invert an $N \\times N$ unit lower-triangular binary matrix over $\\mathbb{F}_2$."""
    n = mat.shape[0]
    inv = np.eye(n, dtype=np.uint8)
    for i in range(n):
        for j in range(i):
            if mat[i, j]:
                inv[i, :] ^= inv[j, :]
    return inv


def build_parity_matrix(num_modes: int) -> np.ndarray:
    """Lower-triangular all-ones parity transform matrix $B_{\\text{parity}}[i, j] = 1 \\iff j \\le i$."""
    return np.tril(np.ones((num_modes, num_modes), dtype=np.uint8))


def build_bravyi_kitaev_matrix(num_modes: int) -> np.ndarray:
    """Exact Fenwick-tree Bravyi–Kitaev binary matrix $B_{\\text{BK}}$ for any $N \\ge 1$."""
    mat = np.zeros((num_modes, num_modes), dtype=np.uint8)
    for i in range(num_modes):
        lowbit = (i + 1) & -(i + 1)
        start = i - lowbit + 1
        mat[i, start : i + 1] = 1
    return mat


def transform_jw_pauli_hamiltonian(jw_ham: PauliHamiltonian, basis_matrix: np.ndarray) -> PauliHamiltonian:
    """Push a Jordan–Wigner ``PauliHamiltonian`` through the exact unitary $\\mathbb{F}_2$ basis transform
    $|f\\rangle \\mapsto |B f \\bmod 2\\rangle$:
      - $X_k \\mapsto \\prod_{i: B_{i,k}=1} X_i$
      - $Z_k \\mapsto \\prod_{j: (B^{-1})_{k,j}=1} Z_j$
      - $Y_k = i X_k Z_k \\mapsto i (\\prod_{i: B_{i,k}=1} X_i)(\\prod_{j: (B^{-1})_{k,j}=1} Z_j)$
    """
    n = jw_ham.num_qubits
    b_mat = np.asarray(basis_matrix, dtype=np.uint8)
    b_inv = _gf2_inverse_lower_triangular(b_mat)

    def _mult_maps(
        m1: dict[int, str],
        p1: complex,
        m2: dict[int, str],
        p2: complex,
    ) -> tuple[dict[int, str], complex]:
        phase = p1 * p2
        out = dict(m1)
        for q, s2 in m2.items():
            s1 = out.get(q, "I")
            ph, s_out = _PAULI_MULT[(s1, s2)]
            phase *= ph
            if s_out == "I":
                out.pop(q, None)
            else:
                out[q] = s_out
        return out, phase

    x_img = [{i: "X" for i in range(n) if b_mat[i, k]} for k in range(n)]
    z_img = [{j: "Z" for j in range(n) if b_inv[k, j]} for k in range(n)]

    new_terms: list[PauliTerm] = []
    for term in jw_ham.terms:
        cur_map: dict[int, str] = {}
        cur_phase: complex = complex(term.coeff)
        for q, sym in term.paulis:
            if sym == "X":
                cur_map, cur_phase = _mult_maps(cur_map, cur_phase, x_img[q], 1.0)
            elif sym == "Z":
                cur_map, cur_phase = _mult_maps(cur_map, cur_phase, z_img[q], 1.0)
            elif sym == "Y":
                # Y_q = i X_q Z_q
                yx_map, yx_ph = _mult_maps(x_img[q], 1.0j, z_img[q], 1.0)
                cur_map, cur_phase = _mult_maps(cur_map, cur_phase, yx_map, yx_ph)
        new_terms.append(PauliTerm(num_qubits=n, paulis=tuple(sorted(cur_map.items())), coeff=cur_phase))

    return PauliHamiltonian(num_qubits=n, terms=new_terms, label=jw_ham.label).simplify()


def fermionic_from_integrals(
    one_body_spatial: np.ndarray,
    two_body_chemist_spatial: np.ndarray,
    constant: float = 0.0,
    *,
    tol: float = 1e-12,
    label: str = "MolecularHamiltonian",
) -> FermionicHamiltonian:
    """Construct spin-orbital ``FermionicHamiltonian`` from spatial 1-electron $h_{pq}$ and Chemist
    Mulliken 2-electron integrals $(pq|rs)$ (interleaved spin orbitals $2p = \\alpha, 2p+1 = \\beta$).
    """
    n_orb = one_body_spatial.shape[0]
    n_modes = 2 * n_orb
    h1: dict[tuple[int, int], complex] = {}
    h2: dict[tuple[int, int, int, int], complex] = {}

    for p in range(n_orb):
        for q in range(n_orb):
            val = float(np.real(one_body_spatial[p, q]))
            if abs(val) > tol:
                h1[(2 * p, 2 * q)] = val
                h1[(2 * p + 1, 2 * q + 1)] = val

    # H_2e = 1/2 sum_{p,q,r,s} sum_{sigma, tau} (pq|rs) a_{p,sigma}^\dagger a_{r,tau}^\dagger a_{s,tau} a_{q,sigma}
    for p, q, r, s in itertools.product(range(n_orb), repeat=4):
        val = float(np.real(two_body_chemist_spatial[p, q, r, s]))
        if abs(val) <= tol:
            continue
        for sig in (0, 1):
            for tau in (0, 1):
                ps, qs = 2 * p + sig, 2 * q + sig
                rt, st = 2 * r + tau, 2 * s + tau
                if ps == rt or st == qs:
                    continue
                key = (ps, rt, st, qs)
                h2[key] = h2.get(key, 0.0j) + val

    return FermionicHamiltonian(
        num_modes=n_modes,
        one_body=h1,
        two_body=h2,
        constant=float(constant),
        label=label,
    )


def fermionic_from_fcidump(path_or_text: str | Path, *, label: str = "FCIDUMP_Mol") -> FermionicHamiltonian:
    """Parse standard Molpro / PySCF ``FCIDUMP`` file or string into a ``FermionicHamiltonian``."""
    import re

    p = Path(str(path_or_text))
    text = p.read_text(encoding="utf-8") if (p.exists() and p.is_file()) else str(path_or_text)

    m_norb = re.search(r"NORB\s*=\s*(\d+)", text, flags=re.I)
    if not m_norb:
        raise ValueError("FCIDUMP header missing 'NORB=<int>'.")
    n_orb = int(m_norb.group(1))

    # Split after &END or /
    m_end = re.search(r"(?:&END|&FCI_END|\n\s*/\s*\n)", text, flags=re.I)
    body = text[m_end.end() :] if m_end else text.splitlines()[-1]

    h1 = np.zeros((n_orb, n_orb), dtype=float)
    eri = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=float)
    e_core = 0.0

    for line in body.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        val = float(parts[0].replace("D", "E").replace("d", "e"))
        i, j, k, l = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
        if i == 0 and j == 0 and k == 0 and l == 0:
            e_core = val
        elif k == 0 and l == 0:
            ii, jj = i - 1, j - 1
            h1[ii, jj] = val
            h1[jj, ii] = val
        else:
            ii, jj, kk, ll = i - 1, j - 1, k - 1, l - 1
            # Apply 8-fold real Chemist Mulliken symmetry (ij|kl)
            for a, b in ((ii, jj), (jj, ii)):
                for c, d in ((kk, ll), (ll, kk)):
                    eri[a, b, c, d] = val
                    eri[c, d, a, b] = val

    return fermionic_from_integrals(h1, eri, constant=e_core, label=label)


def find_stationary_z_qubits(ham: PauliHamiltonian) -> list[int]:
    """Identify qubits on which every term of ``ham`` acts solely as ``I`` or ``Z``
    (hence single-qubit $Z_q$ commutes identically with $H$: $[Z_q, H] = 0$).
    """
    stationary: list[int] = []
    for q in range(ham.num_qubits):
        if all(t.pauli_dict.get(q, "I") in ("I", "Z") for t in ham.terms):
            stationary.append(q)
    return stationary


def taper_z2_symmetries(
    ham: PauliHamiltonian,
    sector: dict[int, int] | None = None,
) -> tuple[PauliHamiltonian, dict[int, int]]:
    """Taper stationary $Z_2$ symmetry qubits out of ``ham``.

    If ``sector`` (mapping ``{qubit: +1 or -1}``) is ``None`` and ``ham.num_qubits <= 10``,
    automatically selects the symmetry eigenvalue sector containing the global ground state!
    """
    sym_qs = sorted(sector.keys()) if sector is not None else find_stationary_z_qubits(ham)
    if not sym_qs:
        return ham, {}
    # Keep at least 1 active qubit
    if len(sym_qs) >= ham.num_qubits:
        sym_qs = sym_qs[:-1]
    if not sym_qs:
        return ham, {}

    def _project(sec_map: dict[int, int]) -> PauliHamiltonian:
        keep_qs = [q for q in range(ham.num_qubits) if q not in sec_map]
        remap = {old_q: new_q for new_q, old_q in enumerate(keep_qs)}
        projected_terms: list[PauliTerm] = []
        for t in ham.terms:
            d = t.pauli_dict
            sign = 1.0
            for sq, eig in sec_map.items():
                p = d.get(sq, "I")
                if p == "Z":
                    sign *= float(eig)
                elif p != "I":
                    raise ValueError(f"Qubit {sq} has non-Z operator '{p}' and is not a Z2 Z-symmetry.")
            new_paulis = tuple(sorted((remap[q], sym) for q, sym in t.paulis if q not in sec_map))
            projected_terms.append(PauliTerm(num_qubits=len(keep_qs), paulis=new_paulis, coeff=sign * t.coeff))
        return PauliHamiltonian(num_qubits=len(keep_qs), terms=projected_terms, label=f"{ham.label}_tapered").simplify()

    if sector is not None:
        return _project(sector), dict(sector)

    best_e0 = float("inf")
    best_ham: PauliHamiltonian | None = None
    best_sec: dict[int, int] = {}
    for signs in itertools.product([1, -1], repeat=len(sym_qs)):
        cand_sec = dict(zip(sym_qs, signs))
        cand_h = _project(cand_sec)
        if cand_h.num_qubits <= 10:
            e0 = float(np.min(np.linalg.eigvalsh(cand_h.to_matrix("big"))))
            if e0 < best_e0:
                best_e0 = e0
                best_ham = cand_h
                best_sec = cand_sec
        else:
            return cand_h, cand_sec
    assert best_ham is not None
    return best_ham, best_sec
