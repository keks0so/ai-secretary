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
from voice.tts.normalizer import normalize_russian_for_tts


class PiperTts(BaseTts):
    """Local offline Piper TTS via ONNX Runtime CPU (~80 MB RAM)."""

    engine_name = "piper"

    def __init__(self, voice_path: str | Path, *, speech_rate: float = 1.0) -> None:
        self.voice_path = Path(voice_path)
        self.speech_rate = float(speech_rate)
        self._voice: Any = None

    def load(self) -> None:
        if self._voice is not None:
            return
        if not self.voice_path.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at {self.voice_path}. "
                "Download e.g. ru_RU-irina-medium.onnx and .onnx.json into ./models/piper/."
            )
        from piper_tts.voice import PiperVoice

        self._voice = PiperVoice.load(str(self.voice_path))

    def synthesize(self, text: str) -> SynthesizedAudio:
        cleaned = normalize_russian_for_tts(text)
        if not cleaned:
            return SynthesizedAudio(samples=np.zeros(0, dtype=np.float32), sample_rate=22050)

        self.load()
        from piper_tts.config import SynthesisConfig

        syn_cfg = SynthesisConfig(
            length_scale=1.0 / max(0.5, min(2.0, self.speech_rate)),
            noise_scale=0.55,
            noise_w_scale=0.7,
            sentence_silence=0.18,
        )
        chunks: list[np.ndarray] = []
        sample_rate = 22050
        for chunk in self._voice.synthesize(cleaned, syn_config=syn_cfg):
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
    """Offline macOS `say` fallback when ONNX voice weights are not downloaded yet."""

    engine_name = "macos_say"

    def __init__(self, voice: str = "Milena") -> None:
        self.voice = voice

    def synthesize(self, text: str) -> SynthesizedAudio:
        cleaned = normalize_russian_for_tts(text)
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
    """Create configured TTS engine (vosk neural Russian ONNX / piper / macOS fallback)."""
    if cfg.engine == "vosk":
        from voice.tts.vosk import VoskTts

        return VoskTts(
            model_name=cfg.vosk_model,
            speaker_id=cfg.vosk_speaker_id,
            speech_rate=cfg.speech_rate,
            ruaccent_enabled=cfg.ruaccent_enabled,
            ruaccent_model=cfg.ruaccent_model,
            ruaccent_workdir=cfg.ruaccent_workdir,
        )
    if cfg.engine == "piper":
        if cfg.voice_path.exists() or not allow_macos_fallback or shutil.which("say") is None:
            return PiperTts(cfg.voice_path, speech_rate=cfg.speech_rate)
        return MacOsSayTts()
    raise ValueError(f"Unsupported TTS engine: {cfg.engine}")
