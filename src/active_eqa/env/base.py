"""Abstract embodied environment interface shared by Habitat IPC and SyntheticRoomEnv."""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

from active_eqa.schemas import StepObservation


class EmbodiedEnv(abc.ABC):
    """Stateful single-episode environment supporting discrete actions and graceful early stop."""

    @abc.abstractmethod
    def reset(self) -> StepObservation:
        """Reset to the registered start pose and return step-0 observation."""

    @abc.abstractmethod
    def step(self, action: str) -> StepObservation:
        """Execute one whitelisted discrete action and return the next StepObservation."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Terminate the episode gracefully (supports early stopping before budget)."""

    def topdown_map_info(self) -> dict[str, Any] | None:
        """Optional simulator top-down floorplan metadata for replay visualization."""
        return None

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "EmbodiedEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def sha256_file(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
