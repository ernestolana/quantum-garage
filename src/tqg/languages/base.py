"""Plugin registry and base protocol for quantum programming languages in TQG."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from tqg.config import CompilationConfig, PlatformConfig
from tqg.core.subroutine import CompiledSubroutine


class LanguagePlugin(ABC):
    """Contract implemented by each quantum SDK adapter (Qiskit, Cirq, PennyLane, Qrisp, ...)."""

    name: str = "abstract"

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the underlying quantum SDK is installed in the current environment."""

    @abstractmethod
    def optimize_circuit(self, circuit: Any, compilation: CompilationConfig) -> Any:
        """Apply SDK-native transpilation, basis synthesis, and hardware topology mapping."""

    @abstractmethod
    def execute(
        self,
        subroutine: CompiledSubroutine,
        platform: PlatformConfig,
        *,
        initial_state: Any = None,
        observables: list[Any] | None = None,
        endianness: str = "big",
    ) -> dict[str, Any]:
        """Execute a ``CompiledSubroutine`` using this language's simulator or hardware runtime."""


class LanguageRegistry:
    """Global registry mapping language identifiers to ``LanguagePlugin`` instances."""

    _plugins: dict[str, LanguagePlugin] = {}

    @classmethod
    def register(cls, plugin: LanguagePlugin) -> None:
        cls._plugins[plugin.name.lower()] = plugin

    @classmethod
    def get(cls, name: str) -> LanguagePlugin:
        key = name.lower().strip()
        if key not in cls._plugins:
            raise KeyError(
                f"Language plugin '{name}' is not registered. Registered: {sorted(cls._plugins.keys())}"
            )
        return cls._plugins[key]

    @classmethod
    def available_languages(cls) -> list[str]:
        return sorted(k for k, p in cls._plugins.items() if p.is_available())

    @classmethod
    def registered_languages(cls) -> list[str]:
        return sorted(cls._plugins.keys())
