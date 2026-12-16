"""Backwards-compatible re-exports for PennyLane and Qrisp language plugins."""

from tqg.languages.pennylane_plugin import PennyLaneLanguagePlugin
from tqg.languages.qrisp_plugin import QrispLanguagePlugin

__all__ = ["PennyLaneLanguagePlugin", "QrispLanguagePlugin"]
