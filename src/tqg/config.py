"""Hierarchical declarative configuration system for The Quantum Garage (TQG).

``TQGConfig`` decouples five orthogonal configuration planes:
1. ``LanguageConfig``: Source implementation language, target output language, and bridge mode.
2. ``CompilationConfig``: Transpilation optimization level, basis gates, hardware topology, routing.
3. ``NoiseConfig``: Configurable noise channels (depolarizing, readout, thermal) for realistic simulation.
4. ``PlatformConfig``: Execution target (statevector, shots, unitary, estimator, Qiskit Aer, Cirq, IBM hardware).
5. ``TQGConfig``: Top-level launch specification combining algorithm ID, algorithm parameters,
   algorithm hyperparameters, compilation settings, and platform execution settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal
import yaml


Endianness = Literal["big", "little"]
BridgeMode = Literal["ir_direct", "openqasm2", "openqasm3", "unitary"]
ExecutionMode = Literal[
    "statevector",
    "density_matrix",
    "shots",
    "unitary",
    "estimator",
    "hardware_dry_run",
    "ibm_runtime",
]


@dataclass
class LanguageConfig:
    """Language selection and cross-language interoperability configuration.

    Attributes:
        source_language: Quantum SDK implementing the subroutine engine
            (e.g., ``"qiskit"``, ``"auto"``, or future ``"cirq"``, ``"pennylane"``, ``"qrisp"``).
        target_language: Desired output circuit/gate SDK
            (``"qiskit"``, ``"cirq"``, ``"openqasm2"``, ``"openqasm3"``, ``"unitary"``).
        bridge_mode: Cross-language translation strategy when ``source_language != target_language``.
            ``"ir_direct"`` translates elementary gates losslessly through TQG's canonical Quantum IR
            while preserving exact floating-point rotation angles, global phase, and ancilla metadata.
        endianness: Basis convention for dense matrices and statevectors (``"big"`` = |q_0 q_1 ... q_{n-1}>,
            ``"little"`` = |q_{n-1} ... q_1 q_0>). Defaults to ``"big"`` (textbook tensor order).
    """

    source_language: str = "qiskit"
    target_language: str = "qiskit"
    bridge_mode: BridgeMode = "ir_direct"
    endianness: Endianness = "big"


@dataclass
class CompilationConfig:
    """Quantum circuit compilation, synthesis, and hardware-mapping configuration.

    Attributes:
        optimization_level: Compiler optimization aggressiveness (0 to 3).
        basis_gates: Optional list of native hardware gate names (e.g., ``["cx", "rz", "sx", "x"]``).
        coupling_map: Optional qubit connectivity topology: ``"all_to_all"``, ``"linear"``,
            ``"ring"``, ``"grid"``, or an explicit list of directed/undirected ``[u, v]`` edges.
        layout_method: Qubit placement pass name (e.g., ``"trivial"``, ``"dense"``, ``"sabre"``).
        routing_method: SWAP routing pass name (e.g., ``"basic"``, ``"sabre"``, ``"none"``).
        approximation_degree: Allowed unitary synthesis approximation factor in ``[0.0, 1.0]``.
        wrap_as_gate: Whether to encapsulate the compiled subroutine as a single opaque composite gate.
        preserve_high_level_gates: Keep high-level evolution gates un-decomposed until target export.
        seed_transpiler: Deterministic seed for stochastic compiler passes (such as SABRE).
    """

    optimization_level: int = 1
    basis_gates: list[str] | None = None
    coupling_map: str | list[list[int]] | None = None
    layout_method: str | None = None
    routing_method: str | None = None
    approximation_degree: float = 1.0
    wrap_as_gate: bool = False
    preserve_high_level_gates: bool = False
    seed_transpiler: int | None = 42
    compilation_mode: Literal["circuit", "resource_only"] = "circuit"
    use_cache: bool = False
    cache_dir: str | None = None


@dataclass
class NoiseConfig:
    """Configurable hardware noise model parameters for noisy simulation.

    Attributes:
        enabled: Activate noise simulation during execution.
        one_qubit_depolarizing: Depolarizing error probability per 1-qubit gate in ``[0, 1]``.
        two_qubit_depolarizing: Depolarizing error probability per 2-qubit gate in ``[0, 1]``.
        readout_error: Symmetric bit-flip measurement error probability per qubit in ``[0, 1]``.
        phase_damping: Optional dephasing probability per gate step in ``[0, 1]``.
    """

    enabled: bool = False
    one_qubit_depolarizing: float = 0.0
    two_qubit_depolarizing: float = 0.0
    readout_error: float = 0.0
    phase_damping: float = 0.0


@dataclass
class MitigationConfig:
    """SDK-agnostic quantum error mitigation and suppression configuration.

    Attributes:
        zne_enabled: Enable unitary-folding Zero-Noise Extrapolation on expectation values.
        scale_factors: Noise amplification factors (odd integers for global, any float >= 1.0 for local).
        folding_mode: ``"global"`` ($U(U^\\dagger U)^k$) or ``"local"`` probabilistic per-gate folding.
        extrapolation: Fit model (``"richardson"``, ``"linear"``, or ``"exponential"``).
        pauli_twirling: Apply exact random 2Q Pauli twirling around ``cx`` and ``cz`` gates.
        dynamical_decoupling_sequence: Optional idle-wire echo sequence (``"CPMG"`` or ``"XY4"``).
        readout_mitigation: Invert per-qubit readout bit-flip confusion matrix on shot counts.
    """

    zne_enabled: bool = False
    scale_factors: list[float] = field(default_factory=lambda: [1, 3, 5])
    folding_mode: Literal["global", "local"] = "global"
    extrapolation: Literal["richardson", "linear", "exponential"] = "richardson"
    pauli_twirling: bool = False
    dynamical_decoupling_sequence: str | None = None
    readout_mitigation: bool = False


@dataclass
class PlatformConfig:
    """Target execution platform (local simulator, noisy emulator, or real QPU hardware).

    Attributes:
        provider: Execution backend provider (``"local_simulator"``, ``"qiskit_aer"``,
            ``"cirq_simulator"``, ``"ibm_quantum"``, ``"custom"``).
        backend_name: Specific device or simulator name (e.g., ``"statevector"``, ``"ibm_brisbane"``).
        mode: Execution modality (``"statevector"``, ``"density_matrix"``, ``"shots"``,
            ``"unitary"``, ``"estimator"``, ``"hardware_dry_run"``, ``"ibm_runtime"``).
        shots: Number of measurement shots for sampling or shot-based expectation estimation.
        seed_simulator: Random seed for reproducible shot sampling and noisy trajectories.
        credentials_env_var: Environment variable holding cloud API token (never hardcoded).
        resilience_level: Error mitigation level for hardware runtime (0 = none, 1 = TREX, 2 = ZNE).
        dynamical_decoupling: Request dynamical decoupling sequences on supported hardware backends.
        noise: Noise model specification for local noisy emulation.
        mitigation: SDK-agnostic IR-level error mitigation configuration (e.g., ZNE).
        extra_options: Provider-specific backend options.
    """

    provider: str = "local_simulator"
    backend_name: str = "statevector"
    mode: ExecutionMode = "statevector"
    shots: int = 4096
    seed_simulator: int | None = 42
    credentials_env_var: str = "IBM_QUANTUM_TOKEN"
    resilience_level: int = 1
    dynamical_decoupling: bool = False
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    mitigation: MitigationConfig = field(default_factory=MitigationConfig)
    extra_options: dict[str, Any] = field(default_factory=dict)


@dataclass
class TQGConfig:
    """Complete declarative Launch Configuration for any Quantum Algorithm Zoo subroutine.

    Attributes:
        algorithm: Canonical Quantum Algorithm Zoo slug
            (e.g., ``"simulating_quantum_hamiltonian_dynamics"``).
        name: Human-readable subroutine instance label.
        language: Source/target quantum language and interoperability configuration.
        parameters: Problem-defining mathematical inputs (e.g., Hamiltonian, time, controls).
        hyperparameters: Algorithmic approximation and tuning knobs (e.g., Suzuki order, error budget).
        compilation: Circuit synthesis, transpilation, and topology mapping settings.
        platform: Execution backend, shot count, noise model, and hardware runtime settings.
        metadata: Arbitrary user annotations or provenance tags.
    """

    algorithm: str = "simulating_quantum_hamiltonian_dynamics"
    name: str = "tqg_subroutine"
    language: LanguageConfig = field(default_factory=LanguageConfig)
    parameters: dict[str, Any] = field(default_factory=dict)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    compilation: CompilationConfig = field(default_factory=CompilationConfig)
    platform: PlatformConfig = field(default_factory=PlatformConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate configuration invariants and raise ``ValueError`` on invalid settings."""
        if not self.algorithm or not isinstance(self.algorithm, str):
            raise ValueError("TQGConfig.algorithm must be a non-empty string slug.")
        if self.compilation.optimization_level not in (0, 1, 2, 3):
            raise ValueError(
                f"optimization_level must be in {{0, 1, 2, 3}}, got {self.compilation.optimization_level}."
            )
        if not (0.0 <= self.compilation.approximation_degree <= 1.0):
            raise ValueError("approximation_degree must lie in [0.0, 1.0].")
        if self.platform.shots < 1:
            raise ValueError(f"shots must be >= 1, got {self.platform.shots}.")
        for attr in (
            "one_qubit_depolarizing",
            "two_qubit_depolarizing",
            "readout_error",
            "phase_damping",
        ):
            val = getattr(self.platform.noise, attr)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"Noise parameter '{attr}' must lie in [0.0, 1.0], got {val}.")

        if self.platform.mitigation.zne_enabled:
            sfs = self.platform.mitigation.scale_factors
            if not sfs or any(s < 1.0 for s in sfs):
                raise ValueError(f"ZNE scale_factors must be >= 1.0, got {sfs}.")
            if self.platform.mitigation.folding_mode == "global":
                if any(int(s) != s or int(s) % 2 == 0 for s in sfs):
                    raise ValueError(f"Global ZNE scale_factors must be odd positive integers, got {sfs}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Serialize configuration to YAML string and optionally write to ``path``."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        """Serialize configuration to JSON string and optionally write to ``path``."""
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TQGConfig:
        """Construct and validate a ``TQGConfig`` from a nested dictionary."""
        lang_data = dict(data.get("language", {}))
        comp_data = dict(data.get("compilation", {}))
        plat_data = dict(data.get("platform", {}))
        noise_data = dict(plat_data.pop("noise", {}))
        mit_data = dict(plat_data.pop("mitigation", {}))

        cfg = cls(
            algorithm=data.get("algorithm", "simulating_quantum_hamiltonian_dynamics"),
            name=data.get("name", "tqg_subroutine"),
            language=LanguageConfig(**lang_data),
            parameters=dict(data.get("parameters", {})),
            hyperparameters=dict(data.get("hyperparameters", {})),
            compilation=CompilationConfig(**comp_data),
            platform=PlatformConfig(
                noise=NoiseConfig(**noise_data),
                mitigation=MitigationConfig(**mit_data),
                **plat_data,
            ),
            metadata=dict(data.get("metadata", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path_or_str: str | Path) -> TQGConfig:
        """Load a ``TQGConfig`` from a YAML file path or raw YAML string."""
        p = Path(str(path_or_str))
        if p.exists() and p.is_file():
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            raw = yaml.safe_load(str(path_or_str))
        if not isinstance(raw, dict):
            raise ValueError("YAML configuration must deserialize to a mapping.")
        return cls.from_dict(raw)

    @classmethod
    def from_json(cls, path_or_str: str | Path) -> TQGConfig:
        """Load a ``TQGConfig`` from a JSON file path or raw JSON string."""
        p = Path(str(path_or_str))
        if p.exists() and p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
        else:
            raw = json.loads(str(path_or_str))
        return cls.from_dict(raw)
