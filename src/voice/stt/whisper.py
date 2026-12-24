from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np

from voice.stt.base import BaseTranscriber, TranscriptionResult, WordTimestamp


def _resolve_whisper_device(device: str) -> str:
    # ctranslate2 supports "cpu" and "cuda" (not CoreML/MPS)
    if device == "cuda":
        return "cuda"
    if device == "auto":
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda"
        except Exception:
            pass
        return "cpu"
    return "cpu"


class FasterWhisperTranscriber(BaseTranscriber):
    """Fallback / comparison STT engine using faster-whisper (CTranslate2 INT8)."""

    engine_name = "faster_whisper"

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        language: str = "ru",
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 1,
    ) -> None:
        self.model_name = model_name
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        resolved_device = _resolve_whisper_device(self.device)
        self._model = WhisperModel(
            self.model_name,
            device=resolved_device,
            compute_type=self.compute_type,
        )

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        self.load()
        lang = language or self.language
        waveform = np.asarray(audio, dtype=np.float32)
        duration_sec = len(waveform) / float(sample_rate) if sample_rate > 0 else 0.0

        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            waveform,
            language=lang,
            beam_size=self.beam_size,
            word_timestamps=True,
            vad_filter=False,
        )
        texts: list[str] = []
        words: list[WordTimestamp] = []
        for seg in segments:
            seg_text = seg.text.strip()
            if seg_text:
                texts.append(seg_text)
            if seg.words:
                for w in seg.words:
                    words.append(
                        WordTimestamp(
                            word=w.word.strip(),
                            start_sec=float(w.start),
                            end_sec=float(w.end),
                            probability=float(w.probability) if w.probability is not None else None,
                        )
                    )
        elapsed_sec = time.perf_counter() - t0

        return TranscriptionResult(
            text=" ".join(texts).strip(),
            words=words,
            language=getattr(info, "language", lang),
            duration_sec=duration_sec,
            elapsed_sec=elapsed_sec,
            engine=f"{self.engine_name}:{self.model_name}",
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
