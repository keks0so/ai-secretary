from __future__ import annotations

import gc
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from config import TtsModelConfig
from voice.tts.base import BaseTts, SynthesizedAudio


class PiperTts(BaseTts):
    """Local offline Piper TTS via ONNX Runtime CPU (~80 MB RAM)."""

    engine_name = "piper"

    def __init__(self, voice_path: str | Path) -> None:
        self.voice_path = Path(voice_path)
        self._voice: Any = None

    def load(self) -> None:
        if self._voice is not None:
            return
        if not self.voice_path.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at {self.voice_path}. "
                "Download e.g. ru_RU-dmitri-medium.onnx and .onnx.json into ./models/piper/."
            )
        from piper_tts.voice import PiperVoice

        self._voice = PiperVoice.load(str(self.voice_path))

    def synthesize(self, text: str) -> SynthesizedAudio:
        cleaned = text.strip()
        if not cleaned:
            return SynthesizedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=22050)

        self.load()
        chunks: list[np.ndarray] = []
        sample_rate = 22050
        for chunk in self._voice.synthesize(cleaned):
            sample_rate = int(chunk.sample_rate)
            chunks.append(np.asarray(chunk.audio_float_array, dtype=np.float32))

        if not chunks:
            return SynthesizedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=sample_rate)
        return SynthesizedAudio(
            samples=np.concatenate(chunks).astype(np.float32, copy=False),
            sample_rate=sample_rate,
        )

    def unload(self) -> None:
        self._voice = None
        gc.collect()


class MacOsSayTts(BaseTts):
    """Offline macOS `say` fallback when Piper voice weights are not downloaded yet."""

    engine_name = "macos_say"

    def __init__(self, voice: str = "Milena") -> None:
        self.voice = voice

    def synthesize(self, text: str) -> SynthesizedAudio:
        cleaned = text.strip()
        if not cleaned:
            return SynthesizedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=22050)
        if shutil.which("say") is None:
            raise RuntimeError("macOS `say` command is not available on this platform.")

        with tempfile.TemporaryDirectory() as tmpdir:
            aiff_path = Path(tmpdir) / "speech.aiff"
            subprocess.run(
                ["say", "-v", self.voice, "-o", str(aiff_path), cleaned],
                check=True,
                capture_output=True,
            )
            samples, sr = sf.read(str(aiff_path), dtype="float32", always_2d=False)
            if samples.ndim > 1:
                samples = np.mean(samples, axis=1, dtype=np.float32)
            return SynthesizedAudio(samples=np.ascontiguousarray(samples), sample_rate=int(sr))


def create_tts(cfg: TtsModelConfig, *, allow_macos_fallback: bool = True) -> BaseTts:
    """Create configured TTS engine; fall back to offline macOS `say` if voice file is missing."""
    if cfg.engine == "piper":
        if cfg.voice_path.exists() or not allow_macos_fallback or shutil.which("say") is None:
            return PiperTts(cfg.voice_path)
        return MacOsSayTts()
    raise ValueError(f"Unsupported TTS engine in Sprint 1: {cfg.engine}")
