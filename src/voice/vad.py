from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from collections import deque
from enum import StrEnum
from typing import Any

import numpy as np


class EndpointStatus(StrEnum):
    WAITING_FOR_SPEECH = "waiting_for_speech"
    IN_SPEECH = "in_speech"
    SPEECH_ENDED = "speech_ended"
    NO_SPEECH_TIMEOUT = "no_speech_timeout"


class BaseVad(ABC):
    """Voice Activity Detector returning per-frame speech probability in [0.0, 1.0]."""

    @abstractmethod
    def speech_probability(self, frame: np.ndarray, sample_rate: int = 16000) -> float:
        """Estimate probability of speech in a single audio frame."""

    def reset(self) -> None:  # noqa: B027
        """Reset recurrent VAD state between utterances."""

    def unload(self) -> None:  # noqa: B027
        """Release VAD model resources."""


class EnergyVad(BaseVad):
    """Lightweight RMS-energy VAD (zero model overhead; useful for tests and fallback)."""

    def __init__(self, rms_threshold: float = 0.02) -> None:
        self.rms_threshold = rms_threshold

    def speech_probability(self, frame: np.ndarray, sample_rate: int = 16000) -> float:
        arr = np.asarray(frame, dtype=np.float32)
        if len(arr) == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(arr * arr)))
        if self.rms_threshold <= 0:
            return 1.0 if rms > 0 else 0.0
        return float(min(1.0, rms / (2.0 * self.rms_threshold)))


class SileroVad(BaseVad):
    """Stateful streaming Silero VAD v5 via onnx-asr (ONNX Runtime CPU, ~20 MB RAM)."""

    def __init__(self, providers: list[str] | None = None) -> None:
        self.providers = providers or ["CPUExecutionProvider"]
        self._vad_adapter: Any = None
        self._ort_session: Any = None
        self._state: np.ndarray | None = None
        self._context: np.ndarray | None = None

    def load(self) -> None:
        if self._ort_session is not None:
            return
        import onnx_asr

        self._vad_adapter = onnx_asr.load_vad("silero", providers=self.providers)
        self._ort_session = self._vad_adapter.vad._model

    def speech_probability(self, frame: np.ndarray, sample_rate: int = 16000) -> float:
        self.load()
        hop_size = sample_rate * 32 // 1000
        context_size = hop_size // 8
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return 0.0

        if len(arr) < hop_size:
            padded = np.zeros(hop_size, dtype=np.float32)
            padded[: len(arr)] = arr
            arr = padded
        elif len(arr) > hop_size:
            arr = arr[:hop_size]

        if self._state is None:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        if self._context is None or self._context.shape != (1, context_size):
            self._context = np.zeros((1, context_size), dtype=np.float32)

        frame_2d = arr.reshape(1, hop_size)
        ort_input = np.concatenate((self._context, frame_2d), axis=1)
        output, new_state = self._ort_session.run(
            ["output", "stateN"],
            {
                "input": ort_input,
                "state": self._state,
                "sr": np.array([sample_rate], dtype=np.int64),
            },
        )
        self._state = np.asarray(new_state, dtype=np.float32)
        self._context = frame_2d[:, -context_size:].copy()
        return float(np.asarray(output, dtype=np.float32).reshape(-1)[0])

    def reset(self) -> None:
        self._state = None
        self._context = None

    def unload(self) -> None:
        self._vad_adapter = None
        self._ort_session = None
        self.reset()
        gc.collect()


class SpeechEndpointDetector:
    """Streaming endpoint detector built on top of BaseVad.

    Captures an utterance from LISTENING state:
    - Keeps a pre-roll buffer so initial phonemes are not clipped.
    - Detects end-of-speech when trailing silence reaches `silence_ms` (default 650 ms).
    - Emits NO_SPEECH_TIMEOUT when no speech starts within `no_speech_timeout_ms` (5 s).
    - Emits SPEECH_ENDED on hard cap `max_utterance_ms` (15 s).
    """

    def __init__(
        self,
        vad: BaseVad,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 32,
        speech_threshold: float = 0.5,
        silence_ms: int = 650,
        no_speech_timeout_ms: int = 5000,
        max_utterance_ms: int = 15000,
        pre_roll_ms: int = 320,
    ) -> None:
        self.vad = vad
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.speech_threshold = speech_threshold
        self.silence_ms = silence_ms
        self.no_speech_timeout_ms = no_speech_timeout_ms
        self.max_utterance_ms = max_utterance_ms

        pre_roll_frames = max(1, int(round(pre_roll_ms / frame_ms)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        self._speech_frames: list[np.ndarray] = []
        self._speech_started = False
        self._elapsed_waiting_ms = 0.0
        self._trailing_silence_ms = 0.0
        self._speech_duration_ms = 0.0

    def reset(self) -> None:
        self._pre_roll.clear()
        self._speech_frames.clear()
        self._speech_started = False
        self._elapsed_waiting_ms = 0.0
        self._trailing_silence_ms = 0.0
        self._speech_duration_ms = 0.0
        self.vad.reset()

    def process_frame(self, frame: np.ndarray) -> tuple[EndpointStatus, np.ndarray | None]:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        dur_ms = (
            (len(arr) / float(self.sample_rate) * 1000.0)
            if len(arr) > 0
            else float(self.frame_ms)
        )
        prob = self.vad.speech_probability(arr, sample_rate=self.sample_rate)
        is_speech = prob >= self.speech_threshold

        if not self._speech_started:
            self._pre_roll.append(arr)
            if is_speech:
                self._speech_started = True
                self._speech_frames = list(self._pre_roll)
                self._speech_duration_ms = dur_ms
                self._trailing_silence_ms = 0.0
                return EndpointStatus.IN_SPEECH, None

            self._elapsed_waiting_ms += dur_ms
            if self._elapsed_waiting_ms >= self.no_speech_timeout_ms:
                self.reset()
                return EndpointStatus.NO_SPEECH_TIMEOUT, None
            return EndpointStatus.WAITING_FOR_SPEECH, None

        self._speech_frames.append(arr)
        self._speech_duration_ms += dur_ms
        if is_speech:
            self._trailing_silence_ms = 0.0
        else:
            self._trailing_silence_ms += dur_ms

        if (
            self._trailing_silence_ms >= self.silence_ms
            or self._speech_duration_ms >= self.max_utterance_ms
        ):
            utterance = np.concatenate(self._speech_frames).astype(np.float32, copy=False)
            self.reset()
            return EndpointStatus.SPEECH_ENDED, utterance

        return EndpointStatus.IN_SPEECH, None
