"""Language-agnostic quantum operators and Hamiltonians for The Quantum Garage.

Inspired by Qrisp's ``FermionicOperator`` / ``QubitOperator``, PennyLane's LCU/Hamiltonian
abstractions, Classiq's Pauli sum block-encodings, and the Quantum Algorithm Zoo's taxonomy
of Hamiltonian classes (local spin lattices, sparse matrices, LCUs, fermionic chemistry, and
time-dependent generators), this module provides canonical representations independent of any
specific quantum SDK, plus lossless converters to/from Qiskit and Cirq.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Any, Callable, Iterable, Sequence
import numpy as np
import scipy.linalg

_PAULI_MATRICES: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}

# Pauli multiplication table: P1 * P2 -> (phase, P3)
_PAULI_MULT: dict[tuple[str, str], tuple[complex, str]] = {
    ("I", "I"): (1.0, "I"),
    ("I", "X"): (1.0, "X"),
    ("I", "Y"): (1.0, "Y"),
    ("I", "Z"): (1.0, "Z"),
    ("X", "I"): (1.0, "X"),
    ("Y", "I"): (1.0, "Y"),
    ("Z", "I"): (1.0, "Z"),
    ("X", "X"): (1.0, "I"),
    ("Y", "Y"): (1.0, "I"),
    ("Z", "Z"): (1.0, "I"),
    ("X", "Y"): (1.0j, "Z"),
    ("Y", "X"): (-1.0j, "Z"),
    ("Y", "Z"): (1.0j, "X"),
    ("Z", "Y"): (-1.0j, "X"),
    ("Z", "X"): (1.0j, "Y"),
    ("X", "Z"): (-1.0j, "Y"),
}


def permute_endianness(arr: np.ndarray, num_qubits: int) -> np.ndarray:
    """Reverse qubit tensor axis ordering between big-endian and little-endian conventions.

    Works on 1D statevectors of shape ``(2**n,)`` and 2D operators of shape ``(2**n, 2**n)``.
    """
    if num_qubits <= 1:
        return arr.copy()
    dim = 1 << num_qubits
    if arr.ndim == 1:
        if arr.shape[0] != dim:
            raise ValueError(f"Expected vector of length {dim}, got {arr.shape}.")
        reshaped = arr.reshape([2] * num_qubits)
        transposed = np.transpose(reshaped, list(reversed(range(num_qubits))))
        return transposed.reshape(dim)
    if arr.ndim == 2:
        if arr.shape != (dim, dim):
            raise ValueError(f"Expected matrix of shape {(dim, dim)}, got {arr.shape}.")
        reshaped = arr.reshape([2] * (2 * num_qubits))
        out_axes = list(reversed(range(num_qubits)))
        in_axes = [num_qubits + ax for ax in reversed(range(num_qubits))]
        transposed = np.transpose(reshaped, out_axes + in_axes)
        return transposed.reshape((dim, dim))
    raise ValueError(f"Unsupported array ndim={arr.ndim}.")


@dataclass(frozen=True)
class PauliTerm:
    """Single weighted Pauli string $c \\bigotimes_{q=0}^{n-1} P_q$ on ``num_qubits`` qubits.

    Qubit index ``0`` always refers to wire ``0`` (``q[0]``). In big-endian string form,
    character ``q`` acts on wire ``q``; in Qiskit little-endian string form, character
    ``num_qubits - 1 - q`` acts on wire ``q``.
    """

    num_qubits: int
    paulis: tuple[tuple[int, str], ...]
    coeff: complex = 1.0

    @classmethod
    def create(
        cls,
        paulis: dict[int, str] | Sequence[tuple[int, str]] | str,
        coeff: complex | float = 1.0,
        num_qubits: int | None = None,
        string_endianness: str = "big",
    ) -> PauliTerm:
        """Create a canonical ``PauliTerm`` from an index dict, pair list, or Pauli string."""
        if isinstance(paulis, str):
            s = paulis.strip().upper()
            n = num_qubits if num_qubits is not None else len(s)
            if len(s) != n:
                raise ValueError(f"Pauli string '{s}' length {len(s)} != num_qubits {n}.")
            mapping: dict[int, str] = {}
            for idx, ch in enumerate(s):
                if ch not in _PAULI_MATRICES:
                    raise ValueError(f"Invalid Pauli symbol '{ch}' in '{s}'.")
                q = idx if string_endianness == "big" else (n - 1 - idx)
                if ch != "I":
                    mapping[q] = ch
            return cls(num_qubits=n, paulis=tuple(sorted(mapping.items())), coeff=complex(coeff))

        items = paulis.items() if isinstance(paulis, dict) else paulis
        mapping = {}
        max_q = -1
        for q, ch in items:
            ch_u = ch.upper()
            if ch_u not in _PAULI_MATRICES:
                raise ValueError(f"Invalid Pauli symbol '{ch}' on qubit {q}.")
            if q < 0:
                raise ValueError(f"Qubit index must be >= 0, got {q}.")
            max_q = max(max_q, q)
            if ch_u != "I":
                if q in mapping and mapping[q] != ch_u:
                    raise ValueError(f"Conflicting Pauli assignment on qubit {q}.")
                mapping[q] = ch_u
        n = num_qubits if num_qubits is not None else max(1, max_q + 1)
        if max_q >= n:
            raise ValueError(f"Qubit index {max_q} out of range for num_qubits={n}.")
        return cls(num_qubits=n, paulis=tuple(sorted(mapping.items())), coeff=complex(coeff))

    @property
    def pauli_dict(self) -> dict[int, str]:
        return dict(self.paulis)

    @property
    def support(self) -> tuple[int, ...]:
        return tuple(q for q, _ in self.paulis)

    @property
    def locality(self) -> int:
        """Pauli weight (number of non-identity tensor factors)."""
        return len(self.paulis)

    def to_string(self, endianness: str = "big") -> str:
        """Format full-width Pauli string in ``'big'`` ($P_0 P_1 \\dots$) or ``'little'`` ($\\dots P_1 P_0$) order."""
        d = self.pauli_dict
        if endianness == "big":
            return "".join(d.get(q, "I") for q in range(self.num_qubits))
        if endianness == "little":
            return "".join(d.get(self.num_qubits - 1 - q, "I") for q in range(self.num_qubits))
        raise ValueError(f"Unknown endianness '{endianness}'.")

    def commutes_with(self, other: PauliTerm) -> bool:
        """Return ``True`` iff this Pauli string commutes with ``other``."""
        d1 = self.pauli_dict
        d2 = other.pauli_dict
        anticomm = 0
        for q in set(d1.keys()) & set(d2.keys()):
            if d1[q] != d2[q]:
                anticomm += 1
        return (anticomm % 2) == 0

    def commutator(self, other: PauliTerm) -> PauliTerm | None:
        """Compute $[A, B] = A B - B A$; returns ``None`` if $[A, B] = 0$."""
        if self.num_qubits != other.num_qubits:
            raise ValueError("Cannot take commutator of terms with different num_qubits.")
        if self.commutes_with(other):
            return None
        d1 = self.pauli_dict
        d2 = other.pauli_dict
        phase = 1.0 + 0.0j
        out: dict[int, str] = {}
        for q in sorted(set(d1.keys()) | set(d2.keys())):
            p1 = d1.get(q, "I")
            p2 = d2.get(q, "I")
            ph, p3 = _PAULI_MULT[(p1, p2)]
            phase *= ph
            if p3 != "I":
                out[q] = p3
        # Since A and B anticommute, AB - BA = 2 AB
        return PauliTerm(
            num_qubits=self.num_qubits,
            paulis=tuple(sorted(out.items())),
            coeff=2.0 * phase * self.coeff * other.coeff,
        )

    def to_matrix(self, endianness: str = "big") -> np.ndarray:
        """Construct dense $2^n \\times 2^n$ matrix in the requested basis endianness."""
        s = self.to_string(endianness=endianness)
        mat = np.array([[1.0 + 0.0j]])
        for ch in s:
            mat = np.kron(mat, _PAULI_MATRICES[ch])
        return self.coeff * mat


@dataclass
class PauliHamiltonian:
    """Hermitian Hamiltonian expressed as a Linear Combination of Pauli Unitaries $H = \\sum_j c_j P_j$.

    Serves as the primary language-agnostic Hamiltonian message type across TQG subroutines.
    """

    num_qubits: int
    terms: list[PauliTerm] = field(default_factory=list)
    label: str = "Hamiltonian"

    def simplify(self, tol: float = 1e-12) -> PauliHamiltonian:
        """Combine duplicate Pauli strings, enforce real Hermitian coefficients, and drop zeros."""
        grouped: dict[tuple[tuple[int, str], ...], complex] = {}
        for t in self.terms:
            if t.num_qubits != self.num_qubits:
                raise ValueError("Inconsistent num_qubits across PauliTerms.")
            grouped[t.paulis] = grouped.get(t.paulis, 0.0j) + t.coeff

        cleaned: list[PauliTerm] = []
        for key, c in grouped.items():
            if abs(c.imag) > 1e-8:
                raise ValueError(
                    f"Non-Hermitian Pauli coefficient {c} detected on {key}; Hamiltonians must be Hermitian."
                )
            real_c = float(c.real)
            if abs(real_c) > tol:
                cleaned.append(PauliTerm(num_qubits=self.num_qubits, paulis=key, coeff=real_c))
        return PauliHamiltonian(num_qubits=self.num_qubits, terms=cleaned, label=self.label)

    def __mul__(self, scalar: float | int) -> PauliHamiltonian:
        s = float(scalar)
        return PauliHamiltonian(
            num_qubits=self.num_qubits,
            terms=[PauliTerm(num_qubits=self.num_qubits, paulis=t.paulis, coeff=s * t.coeff) for t in self.terms],
            label=self.label,
        )

    def __rmul__(self, scalar: float | int) -> PauliHamiltonian:
        return self.__mul__(scalar)

    def __add__(self, other: PauliHamiltonian) -> PauliHamiltonian:
        if not isinstance(other, PauliHamiltonian):
            return NotImplemented
        if self.num_qubits != other.num_qubits:
            raise ValueError(f"Cannot add PauliHamiltonians on {self.num_qubits} and {other.num_qubits} qubits.")
        return PauliHamiltonian(
            num_qubits=self.num_qubits,
            terms=list(self.terms) + list(other.terms),
            label=self.label,
        ).simplify()

    def __sub__(self, other: PauliHamiltonian) -> PauliHamiltonian:
        if not isinstance(other, PauliHamiltonian):
            return NotImplemented
        return self.__add__(other * (-1.0))

    @property
    def one_norm(self) -> float:
        """LCU 1-norm $\\lambda = \\sum_j |c_j|$ governing qDRIFT, LCU, and QSP/Qubitization scaling."""
        return float(sum(abs(t.coeff) for t in self.terms))

    @property
    def non_identity_one_norm(self) -> float:
        """Sum of $|c_j|$ excluding the global-phase identity term."""
        return float(sum(abs(t.coeff) for t in self.terms if len(t.paulis) > 0))

    def commutator_bound_alpha(self) -> float:
        """Compute first-order Trotter commutator bound $\\alpha_{\\text{comm}} = \\frac{1}{2} \\sum_{j < k} \\|[H_j, H_k]\\|$.

        Following Childs, Su, Tran, Wiebe & Zhu (2021) and Childs & Su [479], first-order Lie-Trotter
        error satisfies $\\|e^{-iHt} - S_1(t/r)^r\\| \\le \\frac{\\alpha_{\\text{comm}} t^2}{r}$.
        Because each $[H_j, H_k]$ of anticommuting Pauli terms is $2 i c_j c_k P_{jk}$ with spectral norm
        $2 |c_j c_k|$, this bound can be evaluated in $O(L^2)$ time without building $2^n \\times 2^n$ matrices!
        """
        total = 0.0
        L = len(self.terms)
        for j in range(L):
            tj = self.terms[j]
            for k in range(j + 1, L):
                tk = self.terms[k]
                if not tj.commutes_with(tk):
                    # ||[c_j P_j, c_k P_k]|| = 2 |c_j c_k|, and sum_{j != k} ||[H_j, H_k]|| / 2 = sum_{j < k} 2 |c_j c_k|
                    total += 2.0 * abs(tj.coeff * tk.coeff)
        return float(total)

    def commuting_groups(self) -> list[PauliHamiltonian]:
        """Partition Pauli terms into mutually commuting cliques using greedy largest-first coloring.

        Within each clique, all Pauli terms commute pairwise, so $e^{-i (\\sum_{m \\in G} H_m) \\Delta t}
        = \\prod_{m \\in G} e^{-i H_m \\Delta t}$ holds *exact* with zero intra-group Trotter error.
        """
        simplified = self.simplify()
        sorted_terms = sorted(simplified.terms, key=lambda t: abs(t.coeff), reverse=True)
        groups: list[list[PauliTerm]] = []
        for term in sorted_terms:
            placed = False
            for grp in groups:
                if all(term.commutes_with(existing) for existing in grp):
                    grp.append(term)
                    placed = True
                    break
            if not placed:
                groups.append([term])
        return [
            PauliHamiltonian(num_qubits=self.num_qubits, terms=g, label=f"{self.label}_clique_{i}")
            for i, g in enumerate(groups)
        ]

    def order_terms(self, strategy: str = "commuting_groups", seed: int | None = 42) -> PauliHamiltonian:
        """Reorder Pauli terms according to a compilation hyperparameter strategy."""
        simplified = self.simplify()
        if strategy == "original":
            return simplified
        if strategy == "lexicographic":
            ordered = sorted(simplified.terms, key=lambda t: t.to_string("big"))
        elif strategy == "magnitude_desc":
            ordered = sorted(simplified.terms, key=lambda t: abs(t.coeff), reverse=True)
        elif strategy == "commuting_groups":
            ordered = [t for grp in simplified.commuting_groups() for t in grp.terms]
        elif strategy == "random":
            rng = np.random.default_rng(seed)
            ordered = list(simplified.terms)
            rng.shuffle(ordered)
        else:
            raise ValueError(
                f"Unknown term_ordering '{strategy}'. Expected one of "
                "{{'original', 'lexicographic', 'magnitude_desc', 'commuting_groups', 'random'}}."
            )
        return PauliHamiltonian(num_qubits=self.num_qubits, terms=ordered, label=self.label)

    def to_matrix(self, endianness: str = "big") -> np.ndarray:
        """Assemble dense $2^n \\times 2^n$ Hermitian matrix."""
        dim = 1 << self.num_qubits
        mat = np.zeros((dim, dim), dtype=complex)
        for t in self.terms:
            mat += t.to_matrix(endianness=endianness)
        return mat

    def exact_unitary(self, time: float, endianness: str = "big", inverse: bool = False) -> np.ndarray:
        """Compute exact reference time-evolution unitary $\\exp(\\mp i H t)$ via Padé scaling-and-squaring."""
        sign = 1.0j if inverse else -1.0j
        return scipy.linalg.expm(sign * self.to_matrix(endianness=endianness) * float(time))

    def to_qiskit(self) -> Any:
        """Convert to Qiskit ``SparsePauliOp`` (mapping wire ``q`` to little-endian string char ``n - 1 - q``)."""
        from qiskit.quantum_info import SparsePauliOp

        if not self.terms:
            return SparsePauliOp.from_list([("I" * self.num_qubits, 0.0)])
        pairs = [(t.to_string(endianness="little"), float(t.coeff.real)) for t in self.terms]
        return SparsePauliOp.from_list(pairs)

    def to_cirq(self, qubits: Sequence[Any] | None = None) -> Any:
        """Convert to Cirq ``PauliSum`` on ``LineQubit.range(num_qubits)`` (or user-supplied ``qubits``)."""
        import cirq

        qs = list(qubits) if qubits is not None else list(cirq.LineQubit.range(self.num_qubits))
        if len(qs) < self.num_qubits:
            raise ValueError(f"Expected at least {self.num_qubits} Cirq qubits, got {len(qs)}.")
        gate_map = {"X": cirq.X, "Y": cirq.Y, "Z": cirq.Z}
        psum = cirq.PauliSum()
        for t in self.terms:
            if not t.paulis:
                psum += float(t.coeff.real) * cirq.PauliString()
            else:
                pstr = cirq.PauliString({qs[q]: gate_map[ch] for q, ch in t.paulis})
                psum += float(t.coeff.real) * pstr
        return psum

    def to_spec_list(self) -> list[dict[str, Any]]:
        """Serialize into YAML/JSON-friendly term dicts."""
        return [
            {"pauli": t.to_string("big"), "coeff": float(t.coeff.real)}
            for t in self.terms
        ]

    @classmethod
    def from_pauli_strings(
        cls,
        terms: MappingOrPairs,
        num_qubits: int | None = None,
        endianness: str = "big",
        label: str = "Hamiltonian",
    ) -> PauliHamiltonian:
        """Construct from ``{"ZZ": 1.0, "XI": 0.5}`` or ``[("ZZ", 1.0), ("XI", 0.5)]``."""
        pairs = list(terms.items()) if isinstance(terms, dict) else list(terms)
        if not pairs:
            n = num_qubits or 1
            return cls(num_qubits=n, terms=[], label=label)
        n = num_qubits or len(pairs[0][0])
        parsed = [
            PauliTerm.create(pstr, coeff=c, num_qubits=n, string_endianness=endianness)
            for pstr, c in pairs
        ]
        return cls(num_qubits=n, terms=parsed, label=label).simplify()

    @classmethod
    def from_sparse_terms(
        cls,
        num_qubits: int,
        sparse_terms: Iterable[tuple[str, Sequence[int], float]],
        label: str = "Hamiltonian",
    ) -> PauliHamiltonian:
        """Construct from sparse tuples ``(local_paulis, qubit_indices, coeff)`` like ``("ZZ", [0, 1], -1.0)``."""
        parsed: list[PauliTerm] = []
        for pstr, q_idxs, coeff in sparse_terms:
            if len(pstr) != len(q_idxs):
                raise ValueError(f"Mismatch between '{pstr}' and qubit indices {q_idxs}.")
            parsed.append(
                PauliTerm.create(list(zip(q_idxs, pstr)), coeff=coeff, num_qubits=num_qubits)
            )
        return cls(num_qubits=num_qubits, terms=parsed, label=label).simplify()

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        endianness: str = "big",
        tol: float = 1e-12,
        label: str = "MatrixHamiltonian",
    ) -> PauliHamiltonian:
        """Exact Hilbert-Schmidt Pauli decomposition $H = \\frac{1}{2^n} \\sum_P \\text{Tr}(H P) P$."""
        mat = np.asarray(matrix, dtype=complex)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Expected square 2D Hermitian matrix, got shape {mat.shape}.")
        dim = mat.shape[0]
        if dim == 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"Matrix dimension {dim} must be a power of 2.")
        if not np.allclose(mat, mat.conj().T, atol=1e-9):
            raise ValueError("Input matrix is not Hermitian (H != H^dagger).")
        n = int(np.log2(dim))
        if endianness == "little":
            mat = permute_endianness(mat, n)

        terms: list[PauliTerm] = []
        for symbols in itertools.product("IXYZ", repeat=n):
            p_str = "".join(symbols)
            p_mat = np.array([[1.0 + 0.0j]])
            for ch in symbols:
                p_mat = np.kron(p_mat, _PAULI_MATRICES[ch])
            coeff = np.trace(mat @ p_mat) / dim
            if abs(coeff.real) > tol:
                terms.append(PauliTerm.create(p_str, coeff=float(coeff.real), num_qubits=n))
        return cls(num_qubits=n, terms=terms, label=label).simplify(tol=tol)

    @classmethod
    def from_any(cls, obj: Any, endianness: str = "big") -> PauliHamiltonian:
        """Auto-lift a ``PauliHamiltonian``, ``FermionicHamiltonian``, dict/list spec, NumPy matrix,
        Qiskit ``SparsePauliOp``, or Cirq ``PauliSum`` into a canonical ``PauliHamiltonian``.
        """
        if isinstance(obj, PauliHamiltonian):
            return obj.simplify()
        if isinstance(obj, FermionicHamiltonian):
            return obj.to_pauli_hamiltonian()
        if isinstance(obj, np.ndarray):
            return cls.from_matrix(obj, endianness=endianness)
        if isinstance(obj, dict):
            if "terms" in obj:
                t_list = obj["terms"]
                n = obj.get("num_qubits")
                lbl = obj.get("label", "Hamiltonian")
                if t_list and isinstance(t_list[0], dict):
                    if "qubits" in t_list[0]:
                        if n is None:
                            raise ValueError("Sparse dict Hamiltonian spec requires 'num_qubits'.")
                        return cls.from_sparse_terms(
                            num_qubits=int(n),
                            sparse_terms=[(d["pauli"], d["qubits"], float(d["coeff"])) for d in t_list],
                            label=lbl,
                        )
                    return cls.from_pauli_strings(
                        [(d["pauli"], float(d["coeff"])) for d in t_list],
                        num_qubits=n,
                        endianness=obj.get("endianness", endianness),
                        label=lbl,
                    )
            if "model" in obj:
                return build_model_hamiltonian(obj)
            return cls.from_pauli_strings(obj, endianness=endianness)
        if isinstance(obj, (list, tuple)):
            if obj and len(obj[0]) == 3:
                max_q = max(max(qs) for _, qs, _ in obj if qs)
                return cls.from_sparse_terms(max_q + 1, obj)  # type: ignore[arg-type]
            return cls.from_pauli_strings(obj, endianness=endianness)  # type: ignore[arg-type]

        # Duck-type Qiskit SparsePauliOp
        cls_name = type(obj).__name__
        if cls_name == "SparsePauliOp" or hasattr(obj, "to_list") and hasattr(obj, "num_qubits"):
            return cls.from_pauli_strings(
                [(p, float(np.real(c))) for p, c in obj.to_list()],
                num_qubits=int(obj.num_qubits),
                endianness="little",
                label="QiskitSparsePauliOp",
            )

        # Duck-type Cirq PauliSum
        if cls_name == "PauliSum" or hasattr(obj, "__iter__") and cls_name.startswith("Pauli"):
            import cirq

            qubits = sorted(obj.qubits)
            q_to_idx = {q: i for i, q in enumerate(qubits)}
            n = max(1, len(qubits))
            parsed: list[PauliTerm] = []
            for pstr in obj:
                mapping = {}
                for q, gate in pstr.items():
                    if gate == cirq.X:
                        mapping[q_to_idx[q]] = "X"
                    elif gate == cirq.Y:
                        mapping[q_to_idx[q]] = "Y"
                    elif gate == cirq.Z:
                        mapping[q_to_idx[q]] = "Z"
                parsed.append(PauliTerm.create(mapping, coeff=float(np.real(pstr.coefficient)), num_qubits=n))
            return cls(num_qubits=n, terms=parsed, label="CirqPauliSum").simplify()

        raise TypeError(f"Cannot convert object of type {type(obj)} to PauliHamiltonian.")


MappingOrPairs = dict[str, float] | Sequence[tuple[str, float]]


@dataclass
class FermionicHamiltonian:
    """Second-quantized fermionic Hamiltonian with built-in Jordan-Wigner transformation.

    Represents $H = E_0 I + \\sum_{p,q} h_{pq} a_p^\\dagger a_q
    + \\frac{1}{2} \\sum_{p,q,r,s} h_{pqrs} a_p^\\dagger a_q^\\dagger a_r a_s$
    (physicist/chemist spin-orbital ladder convention), directly supporting molecular chemistry
    workflows such as the $H_2$ dynamics tutorial in Qrisp and Zoo refs [1, 63, 145, 227, 375].
    """

    num_modes: int
    one_body: dict[tuple[int, int], complex] = field(default_factory=dict)
    two_body: dict[tuple[int, int, int, int], complex] = field(default_factory=dict)
    constant: float = 0.0
    label: str = "FermionicHamiltonian"

    @staticmethod
    def _jw_ladder_op(mode: int, num_modes: int, creation: bool) -> list[PauliTerm]:
        """Jordan-Wigner mapping: $a_p^\\dagger = \\frac{1}{2}(X_p - i Y_p) \\otimes_{j < p} Z_j$,
        $a_p = \\frac{1}{2}(X_p + i Y_p) \\otimes_{j < p} Z_j$.
        """
        z_prefix = {j: "Z" for j in range(mode)}
        x_map = {**z_prefix, mode: "X"}
        y_map = {**z_prefix, mode: "Y"}
        y_coeff = -0.5j if creation else 0.5j
        return [
            PauliTerm.create(x_map, coeff=0.5, num_qubits=num_modes),
            PauliTerm.create(y_map, coeff=y_coeff, num_qubits=num_modes),
        ]

    @staticmethod
    def _multiply_pauli_lists(lhs: list[PauliTerm], rhs: list[PauliTerm], n: int) -> list[PauliTerm]:
        out: list[PauliTerm] = []
        for a in lhs:
            da = a.pauli_dict
            for b in rhs:
                db = b.pauli_dict
                phase = 1.0 + 0.0j
                merged: dict[int, str] = {}
                for q in sorted(set(da.keys()) | set(db.keys())):
                    ph, sym = _PAULI_MULT[(da.get(q, "I"), db.get(q, "I"))]
                    phase *= ph
                    if sym != "I":
                        merged[q] = sym
                out.append(PauliTerm(num_qubits=n, paulis=tuple(sorted(merged.items())), coeff=phase * a.coeff * b.coeff))
        return out

    def to_pauli_hamiltonian(self, mapping: str = "jordan_wigner") -> PauliHamiltonian:
        """Transform second-quantized fermionic Hamiltonian into a ``PauliHamiltonian``
        via ``'jordan_wigner'``, ``'parity'``, or ``'bravyi_kitaev'`` mapping.
        """
        map_l = mapping.lower().strip()
        if map_l not in ("jordan_wigner", "parity", "bravyi_kitaev"):
            raise ValueError(
                f"Unsupported fermionic mapping '{mapping}'; expected 'jordan_wigner', 'parity', or 'bravyi_kitaev'."
            )
        n = self.num_modes
        accum: dict[tuple[tuple[int, str], ...], complex] = {}
        if abs(self.constant) > 1e-15:
            accum[()] = complex(self.constant)

        for (p, q), val in self.one_body.items():
            if abs(val) < 1e-15:
                continue
            op_p = self._jw_ladder_op(p, n, creation=True)
            op_q = self._jw_ladder_op(q, n, creation=False)
            for term in self._multiply_pauli_lists(op_p, op_q, n):
                accum[term.paulis] = accum.get(term.paulis, 0.0j) + val * term.coeff

        for (p, q, r, s), val in self.two_body.items():
            if abs(val) < 1e-15:
                continue
            if p == q or r == s:
                continue
            ops = [
                self._jw_ladder_op(p, n, creation=True),
                self._jw_ladder_op(q, n, creation=True),
                self._jw_ladder_op(r, n, creation=False),
                self._jw_ladder_op(s, n, creation=False),
            ]
            prod = ops[0]
            for nxt in ops[1:]:
                prod = self._multiply_pauli_lists(prod, nxt, n)
            for term in prod:
                accum[term.paulis] = accum.get(term.paulis, 0.0j) + 0.5 * val * term.coeff

        raw_terms = [PauliTerm(num_qubits=n, paulis=k, coeff=v) for k, v in accum.items() if abs(v) > 1e-12]
        jw_ham = PauliHamiltonian(num_qubits=n, terms=raw_terms, label=self.label).simplify()
        if map_l == "jordan_wigner":
            return jw_ham

        from tqg.domains.chemistry import (
            build_bravyi_kitaev_matrix,
            build_parity_matrix,
            transform_jw_pauli_hamiltonian,
        )

        b_mat = build_parity_matrix(n) if map_l == "parity" else build_bravyi_kitaev_matrix(n)
        return transform_jw_pauli_hamiltonian(jw_ham, b_mat)


@dataclass
class TimeDependentHamiltonian:
    """Time-dependent Hamiltonian $H(t) = \\sum_m f_m(t) H_m$ (Zoo refs [466, 467, 468, 469])."""

    num_qubits: int
    components: list[tuple[Callable[[float], float], PauliHamiltonian]]
    label: str = "TimeDependentHamiltonian"

    def evaluate(self, t: float) -> PauliHamiltonian:
        """Evaluate the instantaneous ``PauliHamiltonian`` $H(t)$ at scalar time $t$."""
        terms: list[PauliTerm] = []
        for fn, ham in self.components:
            weight = float(fn(float(t)))
            if abs(weight) > 1e-15:
                for term in ham.terms:
                    terms.append(
                        PauliTerm(
                            num_qubits=self.num_qubits,
                            paulis=term.paulis,
                            coeff=weight * term.coeff,
                        )
                    )
        return PauliHamiltonian(num_qubits=self.num_qubits, terms=terms, label=f"{self.label}(t={t:.4g})").simplify()

    def exact_unitary(self, t_final: float, t_initial: float = 0.0, steps: int = 400, endianness: str = "big") -> np.ndarray:
        """High-resolution midpoint reference propagator $\\mathcal{T}\\exp(-i \\int_{t_0}^{t_f} H(\\tau) d\\tau)$."""
        dt = (t_final - t_initial) / steps
        dim = 1 << self.num_qubits
        u = np.eye(dim, dtype=complex)
        for k in range(steps):
            t_mid = t_initial + (k + 0.5) * dt
            h_mid = self.evaluate(t_mid).to_matrix(endianness=endianness)
            u = scipy.linalg.expm(-1.0j * h_mid * dt) @ u
        return u


# ---------------------------------------------------------------------------
# Built-in Standard Benchmark & Physics Model Hamiltonians
# ---------------------------------------------------------------------------


def transverse_field_ising(
    num_qubits: int,
    j_coupling: float = 1.0,
    h_field: float = 0.5,
    periodic: bool = False,
) -> PauliHamiltonian:
    """1D Transverse-Field Ising Model $H = -J \\sum_{\\langle i,i+1\\rangle} Z_i Z_{i+1} - h \\sum_i X_i$."""
    sparse: list[tuple[str, Sequence[int], float]] = []
    limit = num_qubits if periodic and num_qubits > 2 else num_qubits - 1
    for i in range(limit):
        sparse.append(("ZZ", [i, (i + 1) % num_qubits], -float(j_coupling)))
    for i in range(num_qubits):
        sparse.append(("X", [i], -float(h_field)))
    return PauliHamiltonian.from_sparse_terms(num_qubits, sparse, label=f"TFIM_{num_qubits}q")


def heisenberg_xyz(
    num_qubits: int,
    jx: float = 1.0,
    jy: float = 1.0,
    jz: float = 1.0,
    hz: float = 0.0,
    periodic: bool = False,
) -> PauliHamiltonian:
    """1D Anisotropic Heisenberg XYZ Chain $H = \\sum_{\\langle i,j\\rangle} (J_x X_i X_j + J_y Y_i Y_j + J_z Z_i Z_j) + h_z \\sum_i Z_i$."""
    sparse: list[tuple[str, Sequence[int], float]] = []
    limit = num_qubits if periodic and num_qubits > 2 else num_qubits - 1
    for i in range(limit):
        nxt = (i + 1) % num_qubits
        if abs(jx) > 1e-15:
            sparse.append(("XX", [i, nxt], float(jx)))
        if abs(jy) > 1e-15:
            sparse.append(("YY", [i, nxt], float(jy)))
        if abs(jz) > 1e-15:
            sparse.append(("ZZ", [i, nxt], float(jz)))
    if abs(hz) > 1e-15:
        for i in range(num_qubits):
            sparse.append(("Z", [i], float(hz)))
    return PauliHamiltonian.from_sparse_terms(num_qubits, sparse, label=f"Heisenberg_{num_qubits}q")


def h2_molecular_hamiltonian(representation: str = "2qubit") -> PauliHamiltonian:
    """Dihydrogen ($H_2$) STO-3G molecular electronic Hamiltonian at equilibrium bond length $R = 0.735\\,\\text{\\AA}$.

    Supports:
    - ``"2qubit"``: Parity/tapered 2-qubit active-space $H_2$ Hamiltonian (standard benchmark in
      Classiq, PennyLane, and Bravyi-Kitaev / parity tapering literature; ground energy $\\approx -1.1373\\,\\text{Ha}$).
    - ``"4qubit_jw"``: Full 4-spin-orbital Jordan-Wigner $H_2$ STO-3G Hamiltonian built via
      ``FermionicHamiltonian`` (matching the Qrisp $H_2$ tutorial & O'Malley et al., PRX 6, 031007).
    """
    if representation == "2qubit":
        # Standard STO-3G H2 at R = 0.735 A (including nuclear repulsion +0.71996899 Ha)
        return PauliHamiltonian.from_pauli_strings(
            {
                "II": -0.33229000,
                "IZ": 0.39793742,
                "ZI": -0.39793742,
                "ZZ": -0.01128010,
                "XX": 0.18093120,
            },
            label="H2_STO3G_2q",
        )
    if representation == "4qubit_jw":
        # Standard 4-qubit Jordan-Wigner H2 STO-3G at R = 0.735 A (Szabo & Ostlund / OpenFermion)
        return PauliHamiltonian.from_pauli_strings(
            {
                "IIII": -0.090579,
                "ZIII": 0.17218393,
                "IZII": 0.17218393,
                "IIZI": -0.22575349,
                "IIIZ": -0.22575349,
                "ZZII": 0.16892754,
                "ZIZI": 0.12091263,
                "ZIIZ": 0.16614543,
                "IZZI": 0.16614543,
                "IZIZ": 0.12091263,
                "IIZZ": 0.17464343,
                "XXYY": -0.04523280,
                "XYYX": 0.04523280,
                "YXXY": 0.04523280,
                "YYXX": -0.04523280,
            },
            label="H2_STO3G_4q_JW",
        )
    raise ValueError(f"Unknown H2 representation '{representation}'; expected '2qubit' or '4qubit_jw'.")


def build_model_hamiltonian(spec: dict[str, Any]) -> PauliHamiltonian:
    """Build a named physics/chemistry model Hamiltonian from a declarative YAML/dict spec."""
    model = str(spec["model"]).lower()
    if model in ("tfim", "transverse_field_ising", "ising"):
        return transverse_field_ising(
            num_qubits=int(spec.get("num_qubits", 4)),
            j_coupling=float(spec.get("j_coupling", 1.0)),
            h_field=float(spec.get("h_field", 0.5)),
            periodic=bool(spec.get("periodic", False)),
        )
    if model in ("heisenberg", "heisenberg_xyz", "xxz"):
        return heisenberg_xyz(
            num_qubits=int(spec.get("num_qubits", 4)),
            jx=float(spec.get("jx", 1.0)),
            jy=float(spec.get("jy", 1.0)),
            jz=float(spec.get("jz", 1.0)),
            hz=float(spec.get("hz", 0.0)),
            periodic=bool(spec.get("periodic", False)),
        )
    if model in ("h2", "h2_molecular"):
        return h2_molecular_hamiltonian(representation=str(spec.get("representation", "2qubit")))
    raise ValueError(f"Unknown model Hamiltonian '{model}'.")
