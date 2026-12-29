from __future__ import annotations

import gc
from typing import Any

import psutil

from config import AppConfig
from voice.stt.base import BaseTranscriber, create_transcriber


class ModelManager:
    """Centralized lazy model registry with memory release hooks for 8 GB RAM budget."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._stt: BaseTranscriber | None = None
        self._diarizer: Any | None = None
        self._vad: Any | None = None
        self._wakeword: Any | None = None
        self._tts: Any | None = None
        self._embedder: Any | None = None
        self._reranker: Any | None = None

    @staticmethod
    def get_rss_mb() -> float:
        return psutil.Process().memory_info().rss / (1024 * 1024)

    def get_stt(self) -> BaseTranscriber:
        if self._stt is None:
            self._stt = create_transcriber(self.config.models.stt)
        return self._stt

    def set_stt(self, transcriber: BaseTranscriber) -> None:
        self._stt = transcriber

    def set_diarizer(self, diarizer: Any) -> None:
        self._diarizer = diarizer

    def get_diarizer(self) -> Any | None:
        return self._diarizer

    def set_vad(self, vad: Any) -> None:
        self._vad = vad

    def get_vad(self) -> Any | None:
        return self._vad

    def set_wakeword(self, wakeword: Any) -> None:
        self._wakeword = wakeword

    def get_wakeword(self) -> Any | None:
        return self._wakeword

    def set_tts(self, tts: Any) -> None:
        self._tts = tts

    def get_tts(self) -> Any | None:
        return self._tts

    def set_embedder(self, embedder: Any) -> None:
        self._embedder = embedder

    def get_embedder(self) -> Any | None:
        return self._embedder

    def set_reranker(self, reranker: Any) -> None:
        self._reranker = reranker

    def get_reranker(self) -> Any | None:
        return self._reranker

    def release_meeting_models(self) -> float:
        """Unload meeting-only models (e.g. Sortformer) after meeting ends and run GC."""
        if self._diarizer is not None:
            if hasattr(self._diarizer, "unload"):
                self._diarizer.unload()
            self._diarizer = None
        gc.collect()
        return self.get_rss_mb()

    def unload_all(self) -> float:
        for attr in ("_stt", "_diarizer", "_vad", "_wakeword", "_tts", "_embedder", "_reranker"):
            model = getattr(self, attr)
            if model is not None and hasattr(model, "unload"):
                model.unload()
            setattr(self, attr, None)
        gc.collect()
        return self.get_rss_mb()

    def status_summary(self) -> dict[str, Any]:
        return {
            "rss_mb": round(self.get_rss_mb(), 1),
            "budget_mb": self.config.app.ram_budget_mb,
            "loaded": {
                "stt": self._stt is not None,
                "diarizer": self._diarizer is not None,
                "vad": self._vad is not None,
                "wakeword": self._wakeword is not None,
                "tts": self._tts is not None,
                "embedder": self._embedder is not None,
                "reranker": self._reranker is not None,
            },
        }
