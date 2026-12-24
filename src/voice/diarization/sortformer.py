from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import numpy as np

from config import DiarizationModelConfig
from voice.diarization.base import BaseDiarizer, SingleSpeakerDiarizer, SpeakerSpan

logger = logging.getLogger(__name__)


class SortformerDiarizer(BaseDiarizer):
    """Streaming Sortformer 4-speaker ONNX diarizer with Arrival-Order Speaker Cache.

    If the exported ONNX model file is not present locally yet, degrades cleanly to
    channel-prefixed single-speaker spans so development on macOS works out of the box.
    """

    engine_name = "sortformer"

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_speakers: int = 4,
        threshold: float = 0.5,
        frame_shift_sec: float = 0.08,
        min_span_sec: float = 0.25,
        dual_channel: bool = False,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_speakers = max_speakers
        self.threshold = threshold
        self.frame_shift_sec = frame_shift_sec
        self.min_span_sec = min_span_sec
        self.dual_channel = dual_channel
        self.providers = providers or ["CPUExecutionProvider"]
        self._session: Any = None
        self._fallback = SingleSpeakerDiarizer()
        # Arrival-Order Speaker Cache per channel: raw slot -> stable ordinal (1..max_speakers)
        self._arrival_order: dict[str, dict[int, int]] = {}

    def _format_speaker_key(self, channel: str, raw_speaker_idx: int) -> str:
        ch_map = self._arrival_order.setdefault(channel, {})
        if raw_speaker_idx not in ch_map:
            ch_map[raw_speaker_idx] = len(ch_map) + 1
        ordinal = ch_map[raw_speaker_idx]
        if self.dual_channel or channel == "remote":
            prefix = "Remote" if channel == "remote" else "Room"
            return f"{prefix}_{ordinal}"
        return f"spk_{ordinal - 1}"

    def load(self) -> bool:
        if self._session is not None:
            return True
        if not self.model_path.exists():
            logger.info(
                "Sortformer ONNX model not found at %s; using channel fallback diarizer.",
                self.model_path,
            )
            return False
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        return True

    def diarize_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        time_offset_sec: float = 0.0,
        channel: str = "room",
    ) -> list[SpeakerSpan]:
        waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(waveform) == 0:
            return []

        if not self.load():
            return self._fallback.diarize_chunk(
                waveform,
                sample_rate=sample_rate,
                time_offset_sec=time_offset_sec,
                channel=channel,
            )

        probs = self._run_onnx_probs(waveform)
        return self.decode_probabilities(
            probs,
            time_offset_sec=time_offset_sec,
            channel=channel,
        )

    def _run_onnx_probs(self, waveform: np.ndarray) -> np.ndarray:
        """Run ONNX inference and return speaker probabilities of shape (T, num_speakers)."""
        inputs = self._session.get_inputs()
        ort_inputs: dict[str, np.ndarray] = {inputs[0].name: waveform[None, :]}
        if len(inputs) > 1:
            ort_inputs[inputs[1].name] = np.array([len(waveform)], dtype=np.int64)
        outputs = self._session.run(None, ort_inputs)
        probs = np.asarray(outputs[0], dtype=np.float32)
        if probs.ndim == 3:
            probs = probs[0]
        return probs

    def decode_probabilities(
        self,
        probs: np.ndarray,
        *,
        time_offset_sec: float = 0.0,
        channel: str = "room",
    ) -> list[SpeakerSpan]:
        """Convert (T, num_speakers) activation matrix into Arrival-Order SpeakerSpans."""
        arr = np.asarray(probs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return []

        num_frames, num_spk = arr.shape
        num_spk = min(num_spk, self.max_speakers)
        active = arr[:, :num_spk] >= self.threshold

        # Register speakers in exact arrival order (first frame where each slot activates)
        first_seen: list[tuple[int, int]] = []
        for spk_idx in range(num_spk):
            active_frames = np.flatnonzero(active[:, spk_idx])
            if len(active_frames) > 0:
                first_seen.append((int(active_frames[0]), spk_idx))
        for _, spk_idx in sorted(first_seen):
            self._format_speaker_key(channel, spk_idx)

        spans: list[SpeakerSpan] = []
        for spk_idx in range(num_spk):
            mask = active[:, spk_idx]
            if not np.any(mask):
                continue
            speaker_key = self._format_speaker_key(channel, spk_idx)
            in_span = False
            start_idx = 0
            for t in range(num_frames):
                if mask[t] and not in_span:
                    in_span = True
                    start_idx = t
                elif not mask[t] and in_span:
                    in_span = False
                    self._append_if_long_enough(
                        spans, speaker_key, channel, start_idx, t, time_offset_sec
                    )
            if in_span:
                self._append_if_long_enough(
                    spans, speaker_key, channel, start_idx, num_frames, time_offset_sec
                )

        spans.sort(key=lambda s: (s.start_sec, s.end_sec, s.speaker_key))
        return spans

    def _append_if_long_enough(
        self,
        spans: list[SpeakerSpan],
        speaker_key: str,
        channel: str,
        start_idx: int,
        end_idx: int,
        time_offset_sec: float,
    ) -> None:
        start_sec = time_offset_sec + start_idx * self.frame_shift_sec
        end_sec = time_offset_sec + end_idx * self.frame_shift_sec
        if (end_sec - start_sec) >= self.min_span_sec:
            spans.append(
                SpeakerSpan(
                    speaker_key=speaker_key,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    channel=channel,
                )
            )

    def reset(self) -> None:
        self._arrival_order.clear()

    def unload(self) -> None:
        self._session = None
        self._arrival_order.clear()
        gc.collect()


def create_diarizer(cfg: DiarizationModelConfig, *, dual_channel: bool = False) -> BaseDiarizer:
    if cfg.engine == "none":
        return SingleSpeakerDiarizer()
    if cfg.engine in {"sortformer", "wespeaker"}:
        return SortformerDiarizer(
            model_path=cfg.model_path,
            max_speakers=cfg.max_speakers,
            dual_channel=dual_channel,
        )
    raise ValueError(f"Unsupported diarization engine: {cfg.engine}")
