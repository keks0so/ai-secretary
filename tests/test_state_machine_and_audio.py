from __future__ import annotations

import numpy as np
import pytest

from audio.capture import AudioCapture, AudioFrame
from audio.playback import AudioPlayback
from config import AudioSection
from core.events import EventBus, StateChangedEvent
from core.state_machine import DeviceState, InvalidStateTransitionError, StateMachine
from voice.vad import EndpointStatus, EnergyVad, SpeechEndpointDetector


@pytest.mark.asyncio
async def test_state_machine_transitions_and_meeting_rules() -> None:
    bus = EventBus()
    events: list[StateChangedEvent] = []
    bus.subscribe(StateChangedEvent, lambda e: events.append(e))
    sm = StateMachine(event_bus=bus)

    assert sm.state == DeviceState.IDLE
    assert sm.allows_auto_wakeword() is True

    await sm.transition(DeviceState.LISTENING, reason="wakeword")
    await sm.transition(DeviceState.THINKING, reason="vad")
    await sm.transition(DeviceState.SPEAKING, reason="tts")
    # Barge-in SPEAKING -> LISTENING is allowed
    assert sm.allows_auto_wakeword() is True
    await sm.transition(DeviceState.LISTENING, reason="barge_in")
    await sm.transition(DeviceState.IDLE, reason="cancel")

    # During MEETING_RECORDING, auto wake word must be disabled
    await sm.transition(DeviceState.MEETING_RECORDING, reason="record_btn")
    assert sm.allows_auto_wakeword() is False
    with pytest.raises(InvalidStateTransitionError):
        await sm.transition(DeviceState.LISTENING)

    await sm.transition(DeviceState.MEETING_PROCESSING, reason="stop_btn")
    await sm.transition(DeviceState.IDLE, reason="queued")
    assert len(events) == 8


@pytest.mark.asyncio
async def test_audio_capture_ring_buffer_and_playback_ducking() -> None:
    cfg = AudioSection(sample_rate=16000, frame_ms=32, ducking_volume=0.15)
    cap = AudioCapture(cfg, ring_buffer_seconds=1.0, queue_maxsize=2)
    q = cap.subscribe()

    for i in range(4):
        cap.push_frame(
            AudioFrame(samples=np.full(512, float(i), dtype=np.float32), sample_rate=16000)
        )

    assert cap.dropped_frames == 2
    assert q.qsize() == 2
    recent = cap.get_recent_audio(seconds=0.5)
    assert len(recent) == 4 * 512

    duck_levels: list[float] = []
    played_chunks: list[np.ndarray] = []
    playback = AudioPlayback(
        cfg,
        sink=lambda samples, _sr: played_chunks.append(samples),
        ducking_callback=lambda lvl: duck_levels.append(lvl),
    )
    await playback.set_ducked(True)
    playback.set_volume(0.5)
    await playback.play(np.ones(100, dtype=np.float32), 16000)
    await playback.set_ducked(False)

    assert duck_levels == [0.15, 1.0]
    assert len(played_chunks) == 1
    assert np.allclose(played_chunks[0], 0.5)


def test_speech_endpoint_detector_capture_and_timeout() -> None:
    vad = EnergyVad(rms_threshold=0.05)
    detector = SpeechEndpointDetector(
        vad,
        sample_rate=16000,
        frame_ms=32,
        speech_threshold=0.5,
        silence_ms=128,  # 4 frames of silence
        no_speech_timeout_ms=160,  # 5 frames waiting
        pre_roll_ms=64,
    )

    silence = np.zeros(512, dtype=np.float32)
    speech = np.full(512, 0.2, dtype=np.float32)

    # 1. Timeout when no speech arrives
    statuses = [detector.process_frame(silence)[0] for _ in range(5)]
    assert statuses[-1] == EndpointStatus.NO_SPEECH_TIMEOUT

    # 2. Pre-roll + speech + trailing silence triggers SPEECH_ENDED
    assert detector.process_frame(silence)[0] == EndpointStatus.WAITING_FOR_SPEECH
    assert detector.process_frame(speech)[0] == EndpointStatus.IN_SPEECH
    assert detector.process_frame(speech)[0] == EndpointStatus.IN_SPEECH

    utterance = None
    for _ in range(4):
        st, utt = detector.process_frame(silence)
        if st == EndpointStatus.SPEECH_ENDED:
            utterance = utt
    assert utterance is not None
    # 1 pre-roll + 2 speech + 4 silence = 7 frames
    assert len(utterance) == 7 * 512
