from __future__ import annotations

import gc
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class WakeWordHit:
    keyword: str
    score: float


@dataclass(slots=True)
class WakeNameMatch:
    """Result of Russian wake-name detection (e.g. 'Виктор, какая сейчас погода?')."""

    matched_alias: str
    command: str
    is_bare_call: bool = False


_GREETING_PREFIX = (
    r"(?:(?:привет|здравствуй|здравствуйте|эй|слушай|послушай|окей|ок|ало|алло|"
    r"извини|прости|скажи|подскажи|пожалуйста|ну)[\s,!.:—-]*){0,2}"
)


def _expand_aliases(assistant_name: str, aliases: Sequence[str] | None = None) -> list[str]:
    raw = [assistant_name, *(aliases or ())]
    seen: set[str] = set()
    expanded: list[str] = []
    for item in raw:
        norm = item.strip().lower().replace("ё", "е")
        if norm and norm not in seen:
            seen.add(norm)
            expanded.append(norm)
    # Tolerate common minor STT phonetic variants for "виктор"
    if "виктор" in seen:
        for variant in ("виктар", "виктер", "виктр"):
            if variant not in seen:
                expanded.append(variant)
    expanded.sort(key=len, reverse=True)
    return expanded


def extract_wake_name_command(
    text: str,
    *,
    assistant_name: str = "Виктор",
    aliases: Sequence[str] | None = None,
) -> WakeNameMatch | None:
    """Detect direct vocative address to the assistant ('Виктор, ...' or '..., Виктор?').

    Returns WakeNameMatch with the stripped command, or None when the speech is NOT
    directly addressed to the assistant (e.g. talking to another person or mentioning
    'с Виктором' / 'Виктору' in an oblique case).
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    alias_list = _expand_aliases(assistant_name, aliases)
    if not alias_list:
        return None

    alias_alt = "|".join(re.escape(a) for a in alias_list)
    normalized = cleaned.replace("ё", "е").replace("Ё", "Е")

    # 1. Leading vocative: "Виктор, ...", "Привет, Виктор! ...", or bare "Виктор"
    leading_re = re.compile(
        rf"^\s*{_GREETING_PREFIX}(?<!\w)(?P<name>{alias_alt})(?!\w)"
        rf"(?:[\s,!.:—?-]+(?P<cmd>.+)|[\s,!.:—?-]*)$",
        flags=re.IGNORECASE | re.UNICODE,
    )
    m_lead = leading_re.match(normalized)
    if m_lead:
        matched = m_lead.group("name").lower()
        cmd_start = m_lead.start("cmd")
        cmd_raw = cleaned[cmd_start:].strip(" ,!.:—-") if cmd_start != -1 else ""
        # Check if user said only greeting + name + filler like "тут?" / "ты тут?"
        return WakeNameMatch(
            matched_alias=matched,
            command=cmd_raw,
            is_bare_call=not bool(cmd_raw),
        )

    # 2. Trailing vocative after comma/pause: "Какая сейчас погода, Виктор?"
    trailing_re = re.compile(
        rf"^(?P<cmd>.+?)[,\-—!]\s*(?<!\w)(?P<name>{alias_alt})(?!\w)[\s!?.]*$",
        flags=re.IGNORECASE | re.UNICODE,
    )
    m_trail = trailing_re.match(normalized)
    if m_trail:
        matched = m_trail.group("name").lower()
        cmd_end = m_trail.end("cmd")
        cmd_raw = cleaned[:cmd_end].strip(" ,!.:—-")
        # Guard against Russian prepositions right before the name ("привет от, Виктор")
        last_word = cmd_raw.lower().split()[-1] if cmd_raw.split() else ""
        if last_word not in {"с", "со", "у", "к", "ко", "от", "для", "про", "о", "об", "на", "в"}:
            return WakeNameMatch(
                matched_alias=matched,
                command=cmd_raw,
                is_bare_call=not bool(cmd_raw),
            )

    return None


class BaseWakeWordDetector(ABC):
    """Streaming wake-word detector consuming 16 kHz mono float32 frames."""

    @abstractmethod
    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        """Process an audio frame and return a WakeWordHit if triggered."""

    def reset(self) -> None:  # noqa: B027
        """Reset internal sliding buffers."""

    def unload(self) -> None:  # noqa: B027
        """Release model resources."""


class OpenWakeWordDetector(BaseWakeWordDetector):
    """ONNX openWakeWord detector (16 kHz, 80 ms / 1280-sample int16 chunks)."""

    CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz

    def __init__(
        self,
        model_path: str | Path | None = None,
        threshold: float = 0.55,
        cooldown_sec: float = 1.5,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.threshold = threshold
        self.cooldown_sec = cooldown_sec
        self._model: Any = None
        self._disabled = False
        self._buffer = np.zeros(0, dtype=np.float32)
        self._last_trigger_ts = 0.0

    def load(self) -> None:
        if self._model is not None or self._disabled:
            return
        import logging

        from openwakeword.model import Model

        kwargs: dict[str, Any] = {"inference_framework": "onnx"}
        if self.model_path is not None and self.model_path.exists():
            kwargs["wakeword_models"] = [str(self.model_path)]
        try:
            self._model = Model(**kwargs)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "openWakeWord model unavailable (%s); continuing in Push-to-Talk mode.", exc
            )
            self._disabled = True

    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        self.load()
        if self._model is None:
            return None
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return None

        self._buffer = np.concatenate([self._buffer, arr])
        hit: WakeWordHit | None = None

        while len(self._buffer) >= self.CHUNK_SAMPLES:
            chunk_f32 = self._buffer[: self.CHUNK_SAMPLES]
            self._buffer = self._buffer[self.CHUNK_SAMPLES :]
            pcm16 = np.clip(chunk_f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)

            predictions: dict[str, float] = self._model.predict(pcm16)
            if not predictions:
                continue

            best_kw, best_score = max(predictions.items(), key=lambda kv: float(kv[1]))
            now = time.monotonic()
            if (
                float(best_score) >= self.threshold
                and (now - self._last_trigger_ts) >= self.cooldown_sec
            ):
                self._last_trigger_ts = now
                hit = WakeWordHit(keyword=str(best_kw), score=float(best_score))

        return hit

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()

    def unload(self) -> None:
        self._model = None
        self._buffer = np.zeros(0, dtype=np.float32)
        gc.collect()
