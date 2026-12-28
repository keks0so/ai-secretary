from __future__ import annotations

import gc
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class WakeWordHit:
    keyword: str
    score: float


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
