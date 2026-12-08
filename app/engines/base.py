"""Abstract engine interface shared by TextEngine and ImageEngine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEngine(ABC):
    """Lifecycle and telemetry contract for gateway inference backends."""

    @abstractmethod
    async def start(self) -> None:
        """Initialize or launch the inference backend."""

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully shut down the backend and free resources."""

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Return minimal readiness dictionary `{ready: bool, detail: str}`."""

    @abstractmethod
    async def stats(self) -> dict[str, Any]:
        """Return runtime performance metrics (throughput, active mode stats)."""
