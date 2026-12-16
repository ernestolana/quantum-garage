"""Quantum programming language plugins."""

from tqg.languages.base import LanguagePlugin, LanguageRegistry
from tqg.languages.braket_tket_plugins import (
    BraketLanguagePlugin,
    TKETLanguagePlugin,
    braket_to_ir,
    ir_to_braket_qasm3,
    ir_to_tket_dict,
    tket_dict_to_ir,
)
from tqg.languages.cirq_plugin import CirqLanguagePlugin, TQGSubroutineGate
from tqg.languages.pennylane_plugin import (
    PennyLaneLanguagePlugin,
    PennyLaneOpSpec,
    compute_observable_gradients,
    ir_to_pennylane_specs,
    pennylane_to_ir,
)
from tqg.languages.qiskit_plugin import QiskitLanguagePlugin
from tqg.languages.qrisp_plugin import (
    QrispLanguagePlugin,
    QrispSessionBuilder,
    QuantumVariableSlice,
)

__all__ = [
    "LanguagePlugin",
    "LanguageRegistry",
    "CirqLanguagePlugin",
    "TQGSubroutineGate",
    "QiskitLanguagePlugin",
    "PennyLaneLanguagePlugin",
    "PennyLaneOpSpec",
    "compute_observable_gradients",
    "ir_to_pennylane_specs",
    "pennylane_to_ir",
    "QrispLanguagePlugin",
    "QrispSessionBuilder",
    "QuantumVariableSlice",
    "BraketLanguagePlugin",
    "TKETLanguagePlugin",
    "ir_to_braket_qasm3",
    "braket_to_ir",
    "ir_to_tket_dict",
    "tket_dict_to_ir",
]
