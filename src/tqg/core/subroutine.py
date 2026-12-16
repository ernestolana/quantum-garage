"""Core modular QuantumSubroutine and CompiledSubroutine abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence
import numpy as np

from tqg.config import CompilationConfig, LanguageConfig, TQGConfig
from tqg.core.ir import AncillaContract, QuantumIRCircuit


@dataclass
class CompiledSubroutine:
    """Language-portable, composable quantum subroutine artifact produced by a ``QuantumSubroutine``.

    Designed as a modular, hardware- and SDK-independent quantum building block:
    - Export to any target quantum SDK via :meth:`to_language` (``"qiskit"``, ``"cirq"``,
      ``"openqasm2"``, ``"openqasm3"``, ``"unitary"``).
    - Bind symbolic parameters without recompilation via :meth:`bind_parameters`.
    - Boost block-encoding success probabilities coherently via :meth:`amplify`
      (Oblivious Amplitude Amplification).
    - Transform algebraically via :meth:`inverse`, :meth:`power`, and :meth:`controlled`.
    - Embed on any subset of wires in an existing Qiskit or Cirq parent circuit via :meth:`compose_into`.
    """

    name: str
    algorithm_slug: str
    source_language: str
    ir: QuantumIRCircuit
    native_artifact: Any = None
    language_config: LanguageConfig = field(default_factory=LanguageConfig)
    compilation_config: CompilationConfig = field(default_factory=CompilationConfig)
    ensemble_circuits: list[QuantumIRCircuit] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def num_qubits(self) -> int:
        return self.ir.num_qubits

    @property
    def data_qubits(self) -> tuple[int, ...]:
        return self.ir.data_qubits

    @property
    def ancilla_contract(self) -> AncillaContract:
        return self.ir.ancilla_contract

    @property
    def free_parameters(self) -> tuple[str, ...]:
        return self.ir.free_parameters

    def bind_parameters(self, bindings: dict[str, float]) -> CompiledSubroutine:
        """Substitute concrete float values for symbolic parameters without re-running synthesis."""
        bound_ir = self.ir.bind_parameters(bindings)
        return CompiledSubroutine(
            name=self.name,
            algorithm_slug=self.algorithm_slug,
            source_language=self.source_language,
            ir=bound_ir,
            native_artifact=None,
            language_config=self.language_config,
            compilation_config=self.compilation_config,
            ensemble_circuits=(
                [c.bind_parameters(bindings) for c in self.ensemble_circuits]
                if self.ensemble_circuits
                else None
            ),
            diagnostics={**self.diagnostics, "bound_parameters": dict(bindings)},
        )

    def amplify(
        self,
        rounds: int | Literal["auto"] = "auto",
        *,
        mode: Literal["auto", "oblivious", "state_preparation"] = "auto",
    ) -> CompiledSubroutine:
        """Apply coherent Amplitude Amplification to an ancilla-post-selected subroutine.

        - ``mode="oblivious"`` (default for unitary propagators like ``HamiltonianSimulation``):
          applies Oblivious Amplitude Amplification $G = -U R_{\\text{anc}} U^\\dagger R_{\\text{anc}}$.
        - ``mode="state_preparation"`` (auto-selected when ``ir.metadata['state_preparation']`` is True,
          e.g. Poulin–Wocjan [121] Gibbs states & QSVT/QPE eigenstate preparation):
          applies exact Brassard–Høyer–Mosca–Tapp Amplitude Amplification
          $G = -U R_{|0\\dots 0\\rangle} U^\\dagger R_{\\text{anc}}$, preserving non-unitary Boltzmann and spectral weights!
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import ZGate
        from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

        anc_qs = list(self.ancilla_contract.ancilla_qubits)
        target_bits = self.ancilla_contract.post_select_state
        s = float(self.ancilla_contract.subnormalization)
        if not anc_qs or target_bits is None or s <= 1.0 + 1e-12:
            return self

        resolved_mode = (
            ("state_preparation" if self.ir.metadata.get("state_preparation") else "oblivious")
            if mode == "auto"
            else mode
        )

        theta = math.asin(min(1.0, 1.0 / s))
        if rounds == "auto":
            k = max(1, int(round(0.5 * (0.5 * math.pi / theta - 1.0))))
        else:
            k = int(rounds)
        if k < 1:
            return self

        u_qc = ir_to_qiskit(self.ir)
        u_inv_qc = u_qc.inverse()

        # Target reflection R_good = 2 |target_bits><target_bits|_anc - I_anc
        r_good = QuantumCircuit(self.num_qubits, name="R_anc")
        zero_wires = [anc_qs[b] for b, ch in enumerate(target_bits) if ch == "0"]
        if len(anc_qs) == 1:
            if zero_wires:
                r_good.z(anc_qs[0])
            else:
                r_good.z(anc_qs[0])
                r_good.global_phase += math.pi
        else:
            if zero_wires:
                r_good.x(zero_wires)
            r_good.append(ZGate().control(len(anc_qs) - 1, annotated=False), anc_qs)
            if zero_wires:
                r_good.x(zero_wires)
            r_good.global_phase += math.pi

        if resolved_mode == "state_preparation":
            all_wires = list(range(self.num_qubits))
            r_init = QuantumCircuit(self.num_qubits, name="R_zero_all")
            if self.num_qubits == 1:
                r_init.z(0)
            else:
                r_init.x(all_wires)
                r_init.append(ZGate().control(self.num_qubits - 1, annotated=False), all_wires)
                r_init.x(all_wires)
                r_init.global_phase += math.pi
        else:
            r_init = r_good

        oaa_qc = QuantumCircuit(self.num_qubits, name=f"{self.name}_aa{k}")
        oaa_qc.compose(u_qc, inplace=True)
        for _ in range(k):
            # Apply G = - U R_init U^\dagger R_good
            oaa_qc.compose(r_good, inplace=True)
            oaa_qc.compose(u_inv_qc, inplace=True)
            oaa_qc.compose(r_init, inplace=True)
            oaa_qc.compose(u_qc, inplace=True)
            oaa_qc.global_phase += math.pi

        amp_sin = math.sin((2 * k + 1) * theta)
        if amp_sin < 0:
            oaa_qc.global_phase += math.pi
        new_subnorm = 1.0 / max(abs(amp_sin), 1e-15)

        new_contract = AncillaContract(
            ancilla_qubits=self.ancilla_contract.ancilla_qubits,
            post_select_state=target_bits,
            subnormalization=new_subnorm,
            discard_qubits=self.ancilla_contract.discard_qubits,
        )
        oaa_ir = qiskit_to_ir(
            oaa_qc,
            name=oaa_qc.name,
            data_qubits=self.ir.data_qubits,
            ancilla_contract=new_contract,
            metadata={**self.ir.metadata, "oaa_rounds": k},
        )
        return CompiledSubroutine(
            name=oaa_qc.name,
            algorithm_slug=self.algorithm_slug,
            source_language=self.source_language,
            ir=oaa_ir,
            native_artifact=oaa_qc if self.source_language == "qiskit" else None,
            language_config=self.language_config,
            compilation_config=self.compilation_config,
            diagnostics={
                **self.diagnostics,
                "oaa_rounds": k,
                "initial_success_prob": 1.0 / (s * s),
                "amplified_success_prob": float(amp_sin * amp_sin),
            },
        )

    def amplify_fixed_point(
        self,
        *,
        target_delta: float = 0.05,
        min_overlap: float | None = None,
        rounds: int | None = None,
    ) -> CompiledSubroutine:
        """Apply Yoder–Low–Chuang (2014) Fixed-Point Oblivious Amplitude Amplification (Item 8).

        Monotonically boosts success probability to $\\ge 1 - \\delta^2$ across the entire singular-value
        passband $w \\in [w_{\\min}, 1]$ without suffering Grover/OAA over-rotation ("soufflé problem").
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import PhaseGate
        from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

        anc_qs = list(self.ancilla_contract.ancilla_qubits)
        target_bits = self.ancilla_contract.post_select_state
        s = float(self.ancilla_contract.subnormalization)
        if not anc_qs or target_bits is None or s <= 1.0 + 1e-12:
            return self

        w_actual = min(1.0, 1.0 / s)
        w_min = float(min_overlap) if min_overlap is not None else max(0.05, 0.85 * w_actual)
        delta = float(target_delta)

        if rounds is None:
            num = math.acosh(1.0 / delta)
            den = max(1e-6, math.acosh(1.0 / math.sqrt(max(1e-9, 1.0 - w_min * w_min))))
            L = max(1, int(math.ceil(0.5 * (num / den - 1.0))))
        else:
            L = max(1, int(rounds))

        gamma_inv = math.cosh(math.acosh(1.0 / delta) / (2 * L + 1))
        gamma = 1.0 / gamma_inv
        sq = math.sqrt(max(0.0, 1.0 - gamma * gamma))

        alphas: list[float] = []
        for j in range(1, L + 1):
            tan_v = math.tan(2.0 * math.pi * j / (2 * L + 1))
            # acot(x) = atan2(1, x)
            alphas.append(2.0 * math.atan2(1.0, tan_v * sq))
        betas = [-alphas[L - j] for j in range(1, L + 1)]

        def _phase_reflection(angle: float) -> QuantumCircuit:
            """Generalized reflection $S_0(\\phi) = I - (1 - e^{i\\phi}) |\\text{target}\\rangle\\langle\\text{target}|_a$."""
            rc = QuantumCircuit(self.num_qubits)
            zero_wires = [anc_qs[b] for b, ch in enumerate(target_bits) if ch == "0"]
            if zero_wires:
                rc.x(zero_wires)
            if len(anc_qs) == 1:
                rc.p(angle, anc_qs[0])
            else:
                rc.append(PhaseGate(angle).control(len(anc_qs) - 1), anc_qs)
            if zero_wires:
                rc.x(zero_wires)
            return rc

        # Exact 2x2 invariant-subspace verification & phase alignment at w_actual
        # In basis {|G>, |B>} where U|0>|psi> = [w, sqrt(1 - w^2)]^T and U^\dagger|G> = [w, -sqrt(1-w^2)]^T:
        # U_2d = [[w, sqrt(1 - w^2)], [sqrt(1 - w^2), -w]] (Hermitian reflection!)
        w = w_actual
        rt = math.sqrt(max(0.0, 1.0 - w * w))
        u2 = np.array([[w, rt], [rt, -w]], dtype=complex)
        vec2 = np.array([w, rt], dtype=complex)
        for a_j, b_j in zip(alphas, betas):
            s_target = np.array([[np.exp(1.0j * b_j), 0.0], [0.0, 1.0]], dtype=complex)
            s_source = np.array([[np.exp(-1.0j * a_j), 0.0], [0.0, 1.0]], dtype=complex)
            vec2 = -(u2 @ (s_source @ (u2.conj().T @ (s_target @ vec2))))
        c_out = complex(vec2[0])

        u_qc = ir_to_qiskit(self.ir)
        u_inv_qc = u_qc.inverse()
        fp_qc = QuantumCircuit(self.num_qubits, name=f"{self.name}_fpaa{L}")
        fp_qc.compose(u_qc, inplace=True)
        for a_j, b_j in zip(alphas, betas):
            fp_qc.compose(_phase_reflection(b_j), inplace=True)
            fp_qc.compose(u_inv_qc, inplace=True)
            fp_qc.compose(_phase_reflection(-a_j), inplace=True)
            fp_qc.compose(u_qc, inplace=True)
            fp_qc.global_phase += math.pi

        if abs(c_out) > 1e-15:
            fp_qc.global_phase -= float(np.angle(c_out))
        new_subnorm = 1.0 / max(abs(c_out), 1e-15)

        new_contract = AncillaContract(
            ancilla_qubits=self.ancilla_contract.ancilla_qubits,
            post_select_state=target_bits,
            subnormalization=new_subnorm,
            discard_qubits=self.ancilla_contract.discard_qubits,
        )
        fp_ir = qiskit_to_ir(
            fp_qc,
            name=fp_qc.name,
            data_qubits=self.ir.data_qubits,
            ancilla_contract=new_contract,
            metadata={**self.ir.metadata, "fpaa_rounds": L},
        )
        return CompiledSubroutine(
            name=fp_qc.name,
            algorithm_slug=self.algorithm_slug,
            source_language=self.source_language,
            ir=fp_ir,
            native_artifact=fp_qc if self.source_language == "qiskit" else None,
            language_config=self.language_config,
            compilation_config=self.compilation_config,
            diagnostics={
                **self.diagnostics,
                "fpaa_rounds": L,
                "target_delta": delta,
                "amplified_success_prob": float(abs(c_out) ** 2),
            },
        )

    def to_language(
        self,
        target_language: str | None = None,
        *,
        bridge_mode: str | None = None,
        qubits: Sequence[Any] | None = None,
    ) -> Any:
        """Convert this subroutine into the requested quantum programming language or format."""
        from tqg.bridges.cross_language import convert_subroutine

        target = (target_language or self.language_config.target_language).lower()
        mode = bridge_mode or self.language_config.bridge_mode
        return convert_subroutine(
            self,
            target_language=target,
            bridge_mode=mode,
            qubits=qubits,
            endianness=self.language_config.endianness,
        )

    def to_qiskit_circuit(self) -> Any:
        """Return this subroutine as a ``qiskit.QuantumCircuit``."""
        return self.to_language("qiskit")

    def to_qiskit_gate(self, label: str | None = None) -> Any:
        """Package this subroutine as a reusable ``qiskit.circuit.Gate``."""
        qc = self.to_qiskit_circuit()
        return qc.to_gate(label=label or self.name)

    def to_cirq_circuit(self, qubits: Sequence[Any] | None = None) -> Any:
        """Return this subroutine as a ``cirq.Circuit`` on ``qubits`` (or ``LineQubit.range(n)``)."""
        return self.to_language("cirq", qubits=qubits)

    def to_cirq_gate(self, label: str | None = None) -> Any:
        """Package this subroutine as a reusable ``cirq.Gate`` (``TQGSubroutineGate``)."""
        from tqg.languages.cirq_plugin import get_tqg_cirq_gate_class

        gate_cls = get_tqg_cirq_gate_class()
        return gate_cls(subroutine=self, label=label or self.name)

    def to_unitary(self, endianness: str | None = None) -> np.ndarray:
        """Compute exact $2^n \\times 2^n$ unitary matrix of the compiled subroutine."""
        from tqg.bridges.cross_language import ir_to_unitary

        end = endianness or self.language_config.endianness
        return ir_to_unitary(self.ir, endianness=end)

    def inverse(self) -> CompiledSubroutine:
        """Return the exact adjoint $U^\\dagger$ as a new ``CompiledSubroutine``."""
        from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

        qc = ir_to_qiskit(self.ir)
        inv_qc = qc.inverse()
        inv_ir = qiskit_to_ir(
            inv_qc,
            name=f"{self.name}_dg",
            data_qubits=self.ir.data_qubits,
            ancilla_contract=self.ir.ancilla_contract,
            metadata=dict(self.ir.metadata),
        )
        return CompiledSubroutine(
            name=f"{self.name}_dg",
            algorithm_slug=self.algorithm_slug,
            source_language=self.source_language,
            ir=inv_ir,
            native_artifact=inv_qc if self.source_language == "qiskit" else None,
            language_config=self.language_config,
            compilation_config=self.compilation_config,
            diagnostics={**self.diagnostics, "inverted": True},
        )

    def power(self, repetitions: int) -> CompiledSubroutine:
        """Repeat this subroutine ``repetitions`` times ($U^r$; negative values invert first)."""
        from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

        if repetitions < 0:
            return self.inverse().power(-repetitions)
        qc = ir_to_qiskit(self.ir)
        powered = qc.repeat(int(repetitions))
        if int(repetitions) > 0:
            powered = powered.decompose()
        pow_ir = qiskit_to_ir(
            powered,
            name=f"{self.name}_pow{repetitions}",
            data_qubits=self.ir.data_qubits,
            ancilla_contract=self.ir.ancilla_contract,
            metadata=dict(self.ir.metadata),
        )
        return CompiledSubroutine(
            name=f"{self.name}_pow{repetitions}",
            algorithm_slug=self.algorithm_slug,
            source_language=self.source_language,
            ir=pow_ir,
            native_artifact=powered if self.source_language == "qiskit" else None,
            language_config=self.language_config,
            compilation_config=self.compilation_config,
            diagnostics={**self.diagnostics, "power": repetitions},
        )

    def controlled(
        self,
        num_ctrl_qubits: int = 1,
        ctrl_state: str | int | None = None,
    ) -> CompiledSubroutine:
        """Return multi-controlled subroutine $C^k(U)$ with control wires ``0..k-1`` and target wires ``k..k+n-1``."""
        from qiskit import QuantumCircuit
        from tqg.bridges.cross_language import ir_to_qiskit, qiskit_to_ir

        if num_ctrl_qubits < 1:
            return self
        base_qc = ir_to_qiskit(self.ir)
        gate = base_qc.to_gate(label=self.name)
        c_gate = gate.control(num_ctrl_qubits=num_ctrl_qubits, ctrl_state=ctrl_state)

        total_qubits = num_ctrl_qubits + self.num_qubits
        wrapper = QuantumCircuit(total_qubits, name=f"c{num_ctrl_qubits}_{self.name}")
        wrapper.append(c_gate, list(range(total_qubits)))

        shifted_data = tuple(q + num_ctrl_qubits for q in self.ir.data_qubits)
        shifted_anc = AncillaContract(
            ancilla_qubits=tuple(q + num_ctrl_qubits for q in self.ir.ancilla_contract.ancilla_qubits),
            post_select_state=self.ir.ancilla_contract.post_select_state,
            subnormalization=self.ir.ancilla_contract.subnormalization,
            discard_qubits=tuple(q + num_ctrl_qubits for q in self.ir.ancilla_contract.discard_qubits),
        )
        ctrl_ir = qiskit_to_ir(
            wrapper,
            name=wrapper.name,
            data_qubits=tuple(range(num_ctrl_qubits)) + shifted_data,
            ancilla_contract=shifted_anc,
            metadata={**self.ir.metadata, "num_ctrl_qubits": num_ctrl_qubits, "ctrl_state": ctrl_state},
        )
        return CompiledSubroutine(
            name=wrapper.name,
            algorithm_slug=self.algorithm_slug,
            source_language=self.source_language,
            ir=ctrl_ir,
            native_artifact=wrapper if self.source_language == "qiskit" else None,
            language_config=self.language_config,
            compilation_config=self.compilation_config,
            diagnostics={**self.diagnostics, "num_ctrl_qubits": num_ctrl_qubits, "ctrl_state": ctrl_state},
        )

    def compose_into(
        self,
        parent_circuit: Any,
        qubits: Sequence[Any] | None = None,
        *,
        as_gate: bool = False,
    ) -> Any:
        """Embed this subroutine into an existing Qiskit ``QuantumCircuit`` or Cirq ``Circuit``."""
        cls_mod = type(parent_circuit).__module__
        if "qiskit" in cls_mod:
            target_qs = list(qubits) if qubits is not None else list(range(self.num_qubits))
            if as_gate:
                parent_circuit.append(self.to_qiskit_gate(), target_qs)
            else:
                parent_circuit.compose(self.to_qiskit_circuit(), qubits=target_qs, inplace=True)
            return parent_circuit
        if "cirq" in cls_mod:
            import cirq

            target_qs = (
                list(qubits)
                if qubits is not None
                else list(cirq.LineQubit.range(self.num_qubits))
            )
            if as_gate:
                parent_circuit.append(self.to_cirq_gate().on(*target_qs))
            else:
                parent_circuit.append(self.to_cirq_circuit(qubits=target_qs).all_operations())
            return parent_circuit
        raise TypeError(
            f"Unsupported parent_circuit type {type(parent_circuit)}; expected qiskit.QuantumCircuit or cirq.Circuit."
        )

    def resource_summary(self) -> dict[str, Any]:
        """Return hardware-agnostic resource metrics (qubits, ancillas, gate counts, 2Q gate count)."""
        qc = self.to_qiskit_circuit()
        return {
            "name": self.name,
            "algorithm": self.algorithm_slug,
            "source_language": self.source_language,
            "num_qubits": self.num_qubits,
            "num_data_qubits": self.ir.num_data_qubits,
            "num_ancilla_qubits": self.ir.num_ancilla_qubits,
            "num_discard_qubits": self.ir.num_discard_qubits,
            "free_parameters": list(self.ir.free_parameters),
            "depth": qc.depth(),
            "total_instructions": len(self.ir.instructions),
            "two_qubit_gates": self.ir.two_qubit_gate_count(),
            "gate_counts": self.ir.gate_counts(),
            "subnormalization": self.ir.ancilla_contract.subnormalization,
            "post_select_state": self.ir.ancilla_contract.post_select_state,
        }


class QuantumSubroutine(ABC):
    """Abstract base class for every Quantum Algorithm Zoo subroutine in The Quantum Garage."""

    algorithm_slug: str = "abstract_subroutine"
    zoo_category: str = "Uncategorized"
    supported_source_languages: tuple[str, ...] = ("qiskit", "cirq")

    def __init__(self, config: TQGConfig | None = None) -> None:
        self.config = config or TQGConfig(algorithm=self.algorithm_slug)

    @abstractmethod
    def compile(self, config: TQGConfig | None = None) -> CompiledSubroutine:
        """Synthesize and compile the subroutine according to ``config`` (or ``self.config``)."""

    def run(self, config: TQGConfig | None = None) -> Any:
        """Compile and execute the subroutine on the configured simulation or hardware platform."""
        from tqg.execution.runner import ExecutionEngine

        cfg = config or self.config
        compiled = self.compile(cfg)
        return ExecutionEngine().execute(compiled, cfg)
