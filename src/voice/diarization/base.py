from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class SpeakerSpan:
    """Continuous interval where a specific speaker is active."""

    speaker_key: str  # e.g. "Room_1", "Remote_1", "spk_0"
    start_sec: float
    end_sec: float
    channel: str = "room"  # "room" | "remote"


class BaseDiarizer(ABC):
    """Streaming/chunked speaker diarization interface."""

    engine_name: str = "base"

    @abstractmethod
    def diarize_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        time_offset_sec: float = 0.0,
        channel: str = "room",
    ) -> list[SpeakerSpan]:
        """Return speaker activity spans with absolute timestamps for an audio chunk."""

    def reset(self) -> None:  # noqa: B027
        """Reset speaker cache between meetings."""

    def unload(self) -> None:  # noqa: B027
        """Release model weights from memory."""


class SingleSpeakerDiarizer(BaseDiarizer):
    """Zero-overhead fallback diarizer labeling each channel as a single speaker."""

    engine_name = "none"

    def diarize_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        time_offset_sec: float = 0.0,
        channel: str = "room",
    ) -> list[SpeakerSpan]:
        duration = len(audio) / float(sample_rate) if sample_rate > 0 else 0.0
        if duration <= 0.0:
            return []
        prefix = "Remote" if channel == "remote" else "Room"
        return [
            SpeakerSpan(
                speaker_key=f"{prefix}_1",
                start_sec=time_offset_sec,
                end_sec=time_offset_sec + duration,
                channel=channel,
            )
        ]
