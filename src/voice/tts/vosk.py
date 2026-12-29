from __future__ import annotations

import gc
import logging
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from voice.tts.accentizer import RussianAccentizer
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.tts.normalizer import normalize_russian_for_tts

logger = logging.getLogger(__name__)

# Characters accepted by vosk-model-tts-ru-0.7-multi phoneme_id_map + '+' stress marker
_VOSK_ALLOWED_RE = re.compile(r"[^а-яА-ЯёЁ\s.,!?;:\-()+]")
_VOSK_STRICT_RE = re.compile(r"[^а-яА-ЯёЁ\s.,!?]")
# Keep '+' ONLY immediately before a Russian vowel (native vosk_tts.g2p stress notation)
_STRAY_PLUS_RE = re.compile(r"\+(?![аеёиоуыэюяАЕЁИОУЫЭЮЯ])")

# Friendly Russian labels for vosk-model-tts-ru-0.7-multi speakers (0..4)
VOSK_RU_SPEAKERS: dict[int, str] = {
    0: "Ирина (женский, спокойный)",
    1: "Наташа (женский, мягкий)",
    2: "Алиса-стиль F03 (женский, чёткий)",
    3: "Мужской M01 (нейтральный)",
    4: "Мужской M02 (глубокий)",
}


def sanitize_for_vosk_tts(text: str) -> str:
    """Ensure text only contains Cyrillic letters, valid '+' vowel stresses, and safe Vosk punct."""
    cleaned = _VOSK_ALLOWED_RE.sub(" ", text)
    cleaned = _STRAY_PLUS_RE.sub("", cleaned)
    # Remove standalone hyphens not attached to Cyrillic words
    cleaned = re.sub(r"(?<!\w)-+|-(?!\w)", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class VoskTts(BaseTts):
    """Local offline AlphaCephei Vosk Russian ONNX TTS + contextual RUAccent stresses."""

    engine_name = "vosk"

    def __init__(
        self,
        model_name: str = "vosk-model-tts-ru-0.7-multi",
        *,
        speaker_id: int = 1,
        speech_rate: float = 1.0,
        ruaccent_enabled: bool = True,
        ruaccent_model: str = "small",
        ruaccent_workdir: str | Path = Path("./models/ruaccent"),
        accentizer: RussianAccentizer | None = None,
    ) -> None:
        self.model_name = model_name
        self.speaker_id = int(speaker_id)
        self.speech_rate = float(speech_rate)
        self.accentizer = accentizer or RussianAccentizer(
            enabled=ruaccent_enabled,
            model_size=ruaccent_model,
            workdir=ruaccent_workdir,
        )
        self._model: Any = None
        self._synth: Any = None
        self._sample_rate = 22050

    def load(self) -> None:
        if self._synth is not None:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            from vosk_tts import Model, Synth

        self._model = Model(model_name=self.model_name)
        cfg = getattr(self._model, "config", None) or {}
        self._sample_rate = int((cfg.get("audio") or {}).get("sample_rate", 22050))
        self._synth = Synth(self._model)
        self.accentizer.load()

    def set_speaker(self, speaker_id: int) -> None:
        self.speaker_id = max(0, min(4, int(speaker_id)))

    def prepare_text(self, text: str) -> str:
        """Normalize numbers/dates/units, apply contextual Russian stresses, and sanitize."""
        normalized = normalize_russian_for_tts(text)
        if not normalized:
            return ""
        accented = self.accentizer.accentize(normalized)
        return sanitize_for_vosk_tts(accented)

    def synthesize(self, text: str) -> SynthesizedAudio:
        self.load()
        cleaned = self.prepare_text(text)
        if not cleaned:
            return SynthesizedAudio(
                samples=np.zeros(0, dtype=np.float32), sample_rate=self._sample_rate
            )

        try:
            raw = self._synth.synth_audio(
                cleaned,
                speaker_id=self.speaker_id,
                speech_rate=self.speech_rate,
            )
        except KeyError as exc:
            logger.warning(
                "VoskTts KeyError (%s) on text=%r; retrying with strict Cyrillic", exc, cleaned
            )
            strict = re.sub(r"\s+", " ", _VOSK_STRICT_RE.sub(" ", cleaned)).strip()
            if not strict:
                return SynthesizedAudio(
                    samples=np.zeros(0, dtype=np.float32), sample_rate=self._sample_rate
                )
            raw = self._synth.synth_audio(
                strict,
                speaker_id=self.speaker_id,
                speech_rate=self.speech_rate,
            )

        arr = np.asarray(raw)
        if arr.dtype == np.int16:
            samples = arr.astype(np.float32) / 32768.0
        else:
            samples = arr.astype(np.float32)
            peak = float(np.max(np.abs(samples))) if len(samples) > 0 else 0.0
            if peak > 1.0:
                samples = samples / peak

        # Gentle normalization to target peak 0.85 for consistent loudness
        peak = float(np.max(np.abs(samples))) if len(samples) > 0 else 0.0
        if peak > 1e-4:
            samples = samples * (0.85 / peak)

        return SynthesizedAudio(
            samples=np.ascontiguousarray(samples, dtype=np.float32),
            sample_rate=self._sample_rate,
        )

    def unload(self) -> None:
        self._synth = None
        self._model = None
        self.accentizer.unload()
        gc.collect()
