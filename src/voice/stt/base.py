from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from config import SttModelConfig


@dataclass(slots=True)
class WordTimestamp:
    word: str
    start_sec: float
    end_sec: float
    probability: float | None = None


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    words: list[WordTimestamp] = field(default_factory=list)
    language: str | None = None
    duration_sec: float = 0.0
    elapsed_sec: float = 0.0
    engine: str = ""

    @property
    def rtf(self) -> float:
        """Real-Time Factor: processing time / audio duration (lower is faster)."""
        if self.duration_sec <= 0:
            return 0.0
        return self.elapsed_sec / self.duration_sec


def resample_mono_16k(
    data: np.ndarray,
    sample_rate: int,
    target_sr: int = 16000,
) -> np.ndarray:
    """Convert waveform to contiguous 1D float32 mono and resample to target_sr if needed."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if sample_rate != target_sr and len(arr) > 0:
        duration = len(arr) / float(sample_rate)
        new_len = max(1, int(round(duration * target_sr)))
        old_idx = np.linspace(0.0, len(arr) - 1, num=len(arr), dtype=np.float64)
        new_idx = np.linspace(0.0, len(arr) - 1, num=new_len, dtype=np.float64)
        arr = np.interp(new_idx, old_idx, arr).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_audio_mono_16k(audio_path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Read an audio file as float32 mono array and resample to 16 kHz if needed."""
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    return resample_mono_16k(data, sr, target_sr=target_sr), target_sr


class BaseTranscriber(ABC):
    """Common interface for local STT engines (TinyASR / faster-whisper)."""

    engine_name: str = "base"

    @abstractmethod
    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe a 1D float32 mono waveform."""

    def transcribe_file(
        self,
        audio_path: str | Path,
        language: str | None = None,
    ) -> TranscriptionResult:
        audio, sr = load_audio_mono_16k(audio_path)
        return self.transcribe_array(audio, sample_rate=sr, language=language)

    def set_context(  # noqa: B027
        self,
        *,
        title: str = "",
        terms: Sequence[str] = (),
        score: float = 1.5,
    ) -> None:
        """Optional decoder context biasing hook (no-op when unsupported by engine)."""

    def unload(self) -> None:  # noqa: B027
        """Release model weights from memory (optional override)."""


def create_transcriber(cfg: SttModelConfig) -> BaseTranscriber:
    """Instantiate STT engine from config.yaml in one place."""
    if cfg.engine == "tinyasr":
        from voice.stt.tinyasr import TinyAsrTranscriber

        return TinyAsrTranscriber(
            model_dir=cfg.tinyasr_dir,
            model_file=cfg.tinyasr_model,
            language=cfg.language,
            threads=cfg.tinyasr_threads,
            beam=cfg.tinyasr_beam,
        )
    if cfg.engine == "faster_whisper":
        from voice.stt.whisper import FasterWhisperTranscriber

        return FasterWhisperTranscriber(
            model_name=cfg.whisper_model,
            language=cfg.language,
            device=cfg.device,
        )
    raise ValueError(f"Unsupported STT engine: {cfg.engine}")
