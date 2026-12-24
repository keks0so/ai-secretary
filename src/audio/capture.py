from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import AudioSection

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AudioFrame:
    """A single 16 kHz mono float32 audio frame (typically 32 ms = 512 samples)."""

    samples: np.ndarray  # float32 mono [-1.0, 1.0]
    sample_rate: int
    channel: str = "room"  # "room" | "remote"
    timestamp: float = 0.0


class AudioCapture:
    """Non-blocking 1-ch / 2-ch audio capture with bounded ring buffer and async queues.

    Uses sounddevice callbacks so audio capture never drops frames due to DB or LLM latency.
    """

    def __init__(
        self,
        config: AudioSection,
        *,
        ring_buffer_seconds: float = 5.0,
        queue_maxsize: int = 256,
    ) -> None:
        self.config = config
        self.sample_rate = config.sample_rate
        self.frame_samples = int(round(config.sample_rate * config.frame_ms / 1000.0))
        max_frames = max(1, int(round(ring_buffer_seconds * 1000.0 / config.frame_ms)))
        self._ring: deque[AudioFrame] = deque(maxlen=max_frames)
        self._subscribers: list[asyncio.Queue[AudioFrame]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._streams: list[Any] = []
        self._running = False
        self._queue_maxsize = queue_maxsize
        self._dropped_frames = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def subscribe(self) -> asyncio.Queue[AudioFrame]:
        q: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=self._queue_maxsize)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, queue: asyncio.Queue[AudioFrame]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def get_recent_audio(self, seconds: float = 1.0, channel: str = "room") -> np.ndarray:
        """Return concatenated recent audio from the ring buffer."""
        frames = [f.samples for f in self._ring if f.channel == channel]
        if not frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(frames)
        max_samples = int(round(seconds * self.sample_rate))
        return audio[-max_samples:] if len(audio) > max_samples else audio

    def push_frame(self, frame: AudioFrame) -> None:
        """Push a frame into the ring buffer and all subscriber queues (thread-safe)."""
        self._ring.append(frame)
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._fanout_frame, frame)
        else:
            self._fanout_frame(frame)

    def _fanout_frame(self, frame: AudioFrame) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                    self._dropped_frames += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(frame)
            except asyncio.QueueFull:
                self._dropped_frames += 1

    def _make_callback(self, channel: str) -> Any:
        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if status:
                logger.debug("AudioCapture(%s) status: %s", channel, status)
            mono = (
                indata[:, 0].copy()
                if indata.ndim > 1
                else np.asarray(indata, dtype=np.float32).copy()
            )
            self.push_frame(
                AudioFrame(
                    samples=mono.astype(np.float32, copy=False),
                    sample_rate=self.sample_rate,
                    channel=channel,
                    timestamp=time.monotonic(),
                )
            )

        return _callback

    def _resolve_device(self, device: str | int | None) -> str | int | None:
        if device in (None, "", "default"):
            return None
        return device

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Open sounddevice InputStream(s) for mic (and optional loopback channel)."""
        if self._running:
            return
        import sounddevice as sd

        self._loop = loop or asyncio.get_running_loop()
        mic_stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_samples,
            device=self._resolve_device(self.config.mic_device),
            channels=1,
            dtype="float32",
            callback=self._make_callback("room"),
        )
        mic_stream.start()
        self._streams.append(mic_stream)

        if self.config.loopback_device:
            loopback_stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.frame_samples,
                device=self._resolve_device(self.config.loopback_device),
                channels=1,
                dtype="float32",
                callback=self._make_callback("remote"),
            )
            loopback_stream.start()
            self._streams.append(loopback_stream)

        self._running = True

    def stop(self) -> None:
        for stream in self._streams:
            try:
                stream.stop()
                stream.close()
            except Exception:
                logger.exception("Error closing audio input stream")
        self._streams.clear()
        self._running = False
