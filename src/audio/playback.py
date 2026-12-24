from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import numpy as np

from config import AudioSection

logger = logging.getLogger(__name__)

PlaybackSink = Callable[[np.ndarray, int], Awaitable[None] | None]


class AudioPlayback:
    """Async TTS audio playback manager with audio ducking and barge-in stop."""

    def __init__(
        self,
        config: AudioSection,
        *,
        sink: PlaybackSink | None = None,
        ducking_callback: Callable[[float], Awaitable[None] | None] | None = None,
    ) -> None:
        self.config = config
        self._sink = sink
        self._ducking_callback = ducking_callback
        self._ducked = False
        self._volume = 1.0
        self._playing = False
        self._stop_event = asyncio.Event()

    @property
    def is_ducked(self) -> bool:
        return self._ducked

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def volume(self) -> float:
        return self._volume

    def set_volume(self, volume: float) -> float:
        self._volume = max(0.0, min(1.0, float(volume)))
        return self._volume

    async def set_ducked(self, ducked: bool) -> None:
        """Lower background media volume to config.ducking_volume during listening."""
        if self._ducked == ducked:
            return
        self._ducked = ducked
        target_level = self.config.ducking_volume if ducked else 1.0
        if self._ducking_callback is not None:
            res = self._ducking_callback(target_level)
            if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                await res

    def stop(self) -> None:
        """Interrupt active TTS playback immediately (barge-in)."""
        self._stop_event.set()
        if self._sink is None:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                logger.debug("sounddevice.stop() skipped", exc_info=True)

    async def play(self, samples: np.ndarray, sample_rate: int) -> None:
        """Play float32 mono samples asynchronously."""
        if len(samples) == 0:
            return
        self._stop_event.clear()
        self._playing = True
        scaled = np.clip(np.asarray(samples, dtype=np.float32) * self._volume, -1.0, 1.0)
        try:
            if self._sink is not None:
                res = self._sink(scaled, sample_rate)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    await res
            else:
                await asyncio.to_thread(self._play_sounddevice, scaled, sample_rate)
        finally:
            self._playing = False

    def _play_sounddevice(self, samples: np.ndarray, sample_rate: int) -> None:
        import sounddevice as sd

        device = (
            None
            if self.config.output_device in (None, "", "default")
            else self.config.output_device
        )
        sd.play(samples, samplerate=sample_rate, device=device, blocking=False)
        duration = len(samples) / float(sample_rate)
        # Poll stop event in short intervals for snappy barge-in cancellation
        import time

        end_time = time.monotonic() + duration
        while time.monotonic() < end_time:
            if self._stop_event.is_set():
                sd.stop()
                return
            time.sleep(0.02)
        sd.wait()
