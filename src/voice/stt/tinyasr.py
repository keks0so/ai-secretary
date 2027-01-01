from __future__ import annotations

import ctypes
import gc
import json
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from voice.stt.base import BaseTranscriber, TranscriptionResult, WordTimestamp, resample_mono_16k


def _default_lib_name() -> str:
    if sys.platform == "darwin":
        return "libtinyasr.dylib"
    if sys.platform.startswith("win"):
        return "tinyasr.dll"
    return "libtinyasr.so"


def _parse_tinyasr_words(raw_words: list[dict[str, Any]]) -> tuple[str, list[WordTimestamp]]:
    """Convert tinyasr JSON word tokens into punctuated text and merged WordTimestamps."""
    words: list[WordTimestamp] = []
    for item in raw_words:
        token = str(item.get("text") or "")
        if not token:
            continue
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        if item.get("join") and words:
            words[-1].word += token
            words[-1].end_sec = max(words[-1].end_sec, end)
        else:
            cleaned = token.strip()
            if cleaned:
                words.append(WordTimestamp(word=cleaned, start_sec=start, end_sec=end))

    text = " ".join(w.word for w in words).replace(" \n", "\n").strip()
    return text, words


class TinyAsrTranscriber(BaseTranscriber):
    """Telegram TinyASR (INT4 Zipformer) transcriber via native C API (`libtinyasr`).

    ~36 MB on disk, ~88 MB RAM loaded, native word timestamps, punctuation,
    Silero VAD, and beam-decoder glossary context biasing (`set_context`).
    """

    engine_name = "tinyasr"

    def __init__(
        self,
        model_dir: str | Path = Path("./models/tinyasr"),
        *,
        model_file: str = "en-ru-uk.tzf",
        vad_file: str = "silero_vad.onnx",
        lib_path: str | Path | None = None,
        language: str = "ru",
        threads: int = 4,
        beam: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / model_file
        self.vad_path = self.model_dir / vad_file
        self.lib_path = (
            Path(lib_path) if lib_path is not None else self.model_dir / _default_lib_name()
        )
        self.language = language
        self.threads = max(1, int(threads))
        self.beam = max(1, int(beam))

        self._lib: ctypes.CDLL | None = None
        self._models: ctypes.c_void_p | None = None
        self._lock = threading.Lock()
        self._ctx_title: str = ""
        self._ctx_desc: str = ""
        self._ctx_score: float = 1.5

    def set_context(
        self,
        *,
        title: str = "",
        terms: Sequence[str] = (),
        score: float = 1.5,
    ) -> None:
        """Configure native beam-decoder biasing for wake-name and domain glossary terms."""
        unique_terms: list[str] = []
        seen: set[str] = set()
        for raw in terms:
            cleaned = str(raw).strip()
            low = cleaned.lower()
            if cleaned and low not in seen:
                seen.add(low)
                unique_terms.append(cleaned)
        with self._lock:
            self._ctx_title = title.strip()
            self._ctx_desc = ", ".join(unique_terms)
            self._ctx_score = float(score) if score > 0 else 1.5

    def _bind_c_api(self, lib: ctypes.CDLL) -> None:
        lib.tinyasr_load_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None

        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_float,
        ]
        lib.tinyasr_file_set_context.restype = None
        lib.tinyasr_file_push.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None

    def load(self) -> None:
        with self._lock:
            if self._models is not None:
                return
            for req, hint in (
                (self.lib_path, "Run `./scripts/build_tinyasr.sh` to build libtinyasr."),
                (self.model_path, "Run `./scripts/build_tinyasr.sh` to download en-ru-uk.tzf."),
                (self.vad_path, "Run `./scripts/build_tinyasr.sh` to download silero_vad.onnx."),
            ):
                if not req.exists():
                    raise FileNotFoundError(f"TinyASR asset missing: {req}. {hint}")

            lib = ctypes.CDLL(str(self.lib_path))
            self._bind_c_api(lib)

            err = ctypes.create_string_buffer(512)
            models = lib.tinyasr_load_file(
                str(self.model_path).encode("utf-8"),
                str(self.vad_path).encode("utf-8"),
                err,
                len(err),
            )
            if not models:
                msg = err.value.decode("utf-8", "replace")
                raise RuntimeError(f"tinyasr_load_file failed: {msg}")
            lib.tinyasr_set_threads(models, self.threads)
            self._lib = lib
            self._models = models

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        self.load()
        lang = (language or self.language or "ru").strip()
        waveform = resample_mono_16k(audio, sample_rate, target_sr=16000)
        duration_sec = len(waveform) / 16000.0
        if len(waveform) == 0:
            return TranscriptionResult(
                text="",
                words=[],
                language=lang,
                duration_sec=0.0,
                elapsed_sec=0.0,
                engine=self.engine_name,
            )

        t0 = time.perf_counter()
        raw_words: list[dict[str, Any]] = []

        with self._lock:
            assert self._lib is not None and self._models is not None
            lib = self._lib
            err = ctypes.create_string_buffer(512)
            fobj = lib.tinyasr_file_new(
                self._models, lang.encode("utf-8"), self.beam, err, len(err)
            )
            if not fobj:
                msg = err.value.decode("utf-8", "replace")
                raise RuntimeError(f"tinyasr_file_new({lang!r}) failed: {msg}")

            try:
                if self._ctx_title or self._ctx_desc:
                    lib.tinyasr_file_set_context(
                        fobj,
                        self._ctx_title.encode("utf-8") if self._ctx_title else None,
                        self._ctx_desc.encode("utf-8") if self._ctx_desc else None,
                        None,
                        self._ctx_score,
                    )

                chunk_samples = 16000 * 5
                for off in range(0, len(waveform), chunk_samples):
                    sub = waveform[off : off + chunk_samples]
                    ptr = sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    lib.tinyasr_file_push(fobj, ptr, len(sub))
                    self._drain_pieces(lib, fobj, raw_words)

                lib.tinyasr_file_finish(fobj)
                self._drain_pieces(lib, fobj, raw_words)
            finally:
                lib.tinyasr_file_free(fobj)

        elapsed_sec = time.perf_counter() - t0
        text, words = _parse_tinyasr_words(raw_words)
        return TranscriptionResult(
            text=text,
            words=words,
            language=lang,
            duration_sec=duration_sec,
            elapsed_sec=elapsed_sec,
            engine=self.engine_name,
        )

    @staticmethod
    def _drain_pieces(lib: ctypes.CDLL, fobj: ctypes.c_void_p, out: list[dict[str, Any]]) -> None:
        while True:
            raw_json = lib.tinyasr_file_next(fobj)
            if not raw_json:
                break
            piece = json.loads(raw_json.decode("utf-8"))
            if isinstance(piece, list):
                out.extend(piece)

    def unload(self) -> None:
        with self._lock:
            if self._lib is not None and self._models is not None:
                self._lib.tinyasr_free(self._models)
            self._models = None
            self._lib = None
        gc.collect()
