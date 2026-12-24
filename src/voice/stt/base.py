from __future__ import annotations

from abc import ABC, abstractmethod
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


def load_audio_mono_16k(audio_path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Read an audio file as float32 mono array and resample to 16 kHz if needed."""
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)
    if sr != target_sr and len(data) > 0:
        duration = len(data) / float(sr)
        new_len = max(1, int(round(duration * target_sr)))
        old_idx = np.linspace(0.0, len(data) - 1, num=len(data), dtype=np.float64)
        new_idx = np.linspace(0.0, len(data) - 1, num=new_len, dtype=np.float64)
        data = np.interp(new_idx, old_idx, data).astype(np.float32)
        sr = target_sr
    return np.ascontiguousarray(data, dtype=np.float32), sr


class BaseTranscriber(ABC):
    """Common interface for local STT engines (Parakeet ONNX / faster-whisper)."""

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

    def unload(self) -> None:  # noqa: B027
        """Release model weights from memory (optional override)."""


def create_transcriber(cfg: SttModelConfig) -> BaseTranscriber:
    """Instantiate STT engine from config.yaml in one place."""
    if cfg.engine == "parakeet_tdt_v3":
        from voice.stt.parakeet import ParakeetTranscriber

        local_dir = cfg.parakeet_model_dir if cfg.parakeet_model_dir.exists() else None
        return ParakeetTranscriber(
            model_dir=local_dir,
            language=cfg.language,
            device=cfg.device,
        )
    if cfg.engine == "faster_whisper":
        from voice.stt.whisper import FasterWhisperTranscriber

        return FasterWhisperTranscriber(
            model_name=cfg.whisper_model,
            language=cfg.language,
            device=cfg.device,
        )
    raise ValueError(f"Unsupported STT engine: {cfg.engine}")
