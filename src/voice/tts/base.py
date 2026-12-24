from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class SynthesizedAudio:
    samples: np.ndarray  # float32 mono [-1.0, 1.0]
    sample_rate: int


class BaseTts(ABC):
    """Common interface for local offline Text-to-Speech engines."""

    engine_name: str = "base"

    @abstractmethod
    def synthesize(self, text: str) -> SynthesizedAudio:
        """Convert text into float32 mono audio."""

    def unload(self) -> None:  # noqa: B027
        """Release TTS model resources."""
