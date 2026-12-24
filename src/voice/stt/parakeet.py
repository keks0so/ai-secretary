from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

from voice.stt.base import BaseTranscriber, TranscriptionResult, WordTimestamp


def _resolve_ort_providers(device: str) -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if device == "cuda" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "coreml" and "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    if device == "auto":
        # INT8 ONNX models run fastest & most reliably on CUDA when present,
        # and on CPU on Apple Silicon (CoreML often falls back on dynamic INT8 ops).
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _tokens_to_words(
    tokens: list[str] | None,
    timestamps: list[float] | None,
    end_timestamps: list[float] | None,
) -> list[WordTimestamp]:
    """Merge SentencePiece subword tokens into word-level timestamps."""
    if not tokens or not timestamps:
        return []

    words: list[WordTimestamp] = []
    cur_pieces: list[str] = []
    cur_start: float | None = None
    cur_end: float = 0.0

    for idx, tok in enumerate(tokens):
        t_start = float(timestamps[idx])
        if end_timestamps and idx < len(end_timestamps):
            t_end = float(end_timestamps[idx])
        elif idx + 1 < len(timestamps):
            t_end = float(timestamps[idx + 1])
        else:
            t_end = t_start

        is_word_start = tok.startswith((" ", "\u2581"))
        clean_piece = tok.lstrip(" \u2581")

        if is_word_start and cur_pieces and cur_start is not None:
            word_text = "".join(cur_pieces).strip()
            if word_text:
                words.append(WordTimestamp(word=word_text, start_sec=cur_start, end_sec=cur_end))
            cur_pieces = []
            cur_start = None

        if clean_piece:
            if cur_start is None:
                cur_start = t_start
            cur_pieces.append(clean_piece)
            cur_end = max(cur_end, t_end)

    if cur_pieces and cur_start is not None:
        word_text = "".join(cur_pieces).strip()
        if word_text:
            words.append(WordTimestamp(word=word_text, start_sec=cur_start, end_sec=cur_end))

    return words


class ParakeetTranscriber(BaseTranscriber):
    """NVIDIA Parakeet-TDT-0.6b-v3 INT8 ONNX transcriber via onnx-asr."""

    engine_name = "parakeet_tdt_v3"
    MODEL_ID = "nemo-parakeet-tdt-0.6b-v3"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        language: str = "ru",
        quantization: str | None = "int8",
        device: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.language = language
        self.quantization = quantization
        self.device = device
        self._model: Any = None
        self._ts_model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import onnx_asr

        providers = _resolve_ort_providers(self.device)
        kwargs: dict[str, Any] = {
            "quantization": self.quantization,
            "providers": providers,
        }
        if self.model_dir is not None:
            kwargs["path"] = self.model_dir

        self._model = onnx_asr.load_model(self.MODEL_ID, **kwargs)
        self._ts_model = self._model.with_timestamps()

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
        result = self._ts_model.recognize(waveform, sample_rate=sample_rate, language=lang)
        elapsed_sec = time.perf_counter() - t0

        words = _tokens_to_words(
            getattr(result, "tokens", None),
            getattr(result, "timestamps", None),
            getattr(result, "end_timestamps", None),
        )
        text = str(getattr(result, "text", "") or "").strip()

        return TranscriptionResult(
            text=text,
            words=words,
            language=lang,
            duration_sec=duration_sec,
            elapsed_sec=elapsed_sec,
            engine=self.engine_name,
        )

    def unload(self) -> None:
        self._ts_model = None
        self._model = None
        gc.collect()
