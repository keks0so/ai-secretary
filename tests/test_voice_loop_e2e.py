from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from audio.capture import AudioFrame
from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from config import AppConfig, AppSection, AudioSection, LlmModelConfig, ModelsSection
from core.state_machine import DeviceState
from main import VoiceAssistantOrchestrator
from storage.db import Database
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad, SileroVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit


class ScriptedWakeWord(BaseWakeWordDetector):
    def __init__(self, trigger_on_call: int = 1) -> None:
        self.calls = 0
        self.trigger_on_call = trigger_on_call

    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        self.calls += 1
        if self.calls == self.trigger_on_call:
            return WakeWordHit(keyword="hey_jarvis", score=0.92)
        return None


class ScriptedTranscriber(BaseTranscriber):
    engine_name = "scripted_stt"

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        text = self._texts.pop(0) if self._texts else ""
        return TranscriptionResult(
            text=text,
            duration_sec=len(audio) / float(sample_rate),
            elapsed_sec=0.02,
            engine=self.engine_name,
        )


class RecordingTts(BaseTts):
    engine_name = "recording_tts"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize(self, text: str) -> SynthesizedAudio:
        self.spoken.append(text)
        return SynthesizedAudio(samples=np.full(160, 0.1, dtype=np.float32), sample_rate=16000)


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32, vad_silence_ms=96),
        models=ModelsSection(
            llm=LlmModelConfig(
                base_url="http://127.0.0.1:8081/v1",
                model_name="Qwen3-4B-Q4_K_M",
                interactive_thinking=False,
                routing_mode="native_tools",
                use_template_replies=False,
            )
        ),
    )


@pytest.mark.asyncio
async def test_voice_loop_fast_router_timer_under_500ms(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    llm_called = False

    def _fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal llm_called
        llm_called = True
        return httpx.Response(500)

    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_fail_if_called))
    tts = RecordingTts()
    played: list[np.ndarray] = []
    duck_history: list[float] = []
    playback = AudioPlayback(
        cfg.audio,
        sink=lambda s, _sr: played.append(s),
        ducking_callback=lambda lvl: duck_history.append(lvl),
    )
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=Database(tmp_path / "assistant.db"),
        hardware=MockHardware(),
        playback=playback,
        wakeword=ScriptedWakeWord(trigger_on_call=1),
        vad=EnergyVad(rms_threshold=0.05),
        stt=ScriptedTranscriber(["поставь таймер на 10 секунд"]),
        tts=tts,
        llm_client=llm,
    )

    silence = AudioFrame(samples=np.zeros(512, dtype=np.float32), sample_rate=16000)
    speech = AudioFrame(samples=np.full(512, 0.25, dtype=np.float32), sample_rate=16000)

    # Frame 1: wake word triggers IDLE -> LISTENING + audio ducking
    assert await orch.process_audio_frame(silence) is None
    assert orch.state_machine.state == DeviceState.LISTENING
    assert duck_history == [0.15]

    # Frames 2..3: speech; Frames 4..6: trailing silence (>= 96 ms) -> FastRouter executes
    t0 = time.perf_counter()
    await orch.process_audio_frame(speech)
    await orch.process_audio_frame(speech)
    reply = None
    for _ in range(3):
        reply = await orch.process_audio_frame(silence)
    elapsed = time.perf_counter() - t0

    await llm.aclose()

    assert reply is not None
    assert reply.handled_by == "fast_router"
    assert reply.intent == "timer_set"
    assert elapsed < 0.5  # Sprint 1 DoD: FastRouter < 0.5s
    assert llm_called is False
    assert len(orch.timer_manager.list_active()) == 1
    assert tts.spoken == ["Поставил таймер на 10 секунд."]
    assert len(played) == 1
    assert orch.state_machine.state == DeviceState.IDLE
    assert duck_history == [0.15, 1.0]


@pytest.mark.asyncio
async def test_voice_loop_llm_tool_calling_and_enable_thinking_false(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    captured_payloads: list[dict] = []

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "manage_timer",
                                            "arguments": json.dumps(
                                                {
                                                    "action": "set",
                                                    "duration_seconds": 300,
                                                    "label": "Пицца",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "<think>скрытое рассуждение</think>"
                                "Готово, напомню про пиццу через пять минут."
                            ),
                        },
                    }
                ]
            },
        )

    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_mock_llama))
    tts = RecordingTts()
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=Database(tmp_path / "llm.db"),
        hardware=MockHardware(offline=True),
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=ScriptedWakeWord(trigger_on_call=1),
        vad=EnergyVad(rms_threshold=0.05),
        stt=ScriptedTranscriber(["Напомни вытащить пиццу из духовки через пять минут"]),
        tts=tts,
        llm_client=llm,
    )

    await orch.trigger_listening(source="push_to_talk")
    reply = await orch.process_utterance_audio(np.zeros(16000, dtype=np.float32))
    await llm.aclose()

    assert reply.handled_by == "llm"
    assert reply.text == "Готово, напомню про пиццу через пять минут."
    assert "<think>" not in reply.text
    assert len(captured_payloads) == 2
    assert captured_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "OFFLINE" in captured_payloads[0]["messages"][0]["content"]
    assert len(orch.timer_manager.list_active()) == 1
    assert orch.timer_manager.list_active()[0].label == "Пицца"
    assert tts.spoken == ["Готово, напомню про пиццу через пять минут."]
    assert orch.state_machine.state == DeviceState.IDLE


@pytest.mark.asyncio
async def test_muted_hardware_ignores_audio_and_llm_error_degrades_gracefully(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)

    def _conn_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_conn_error))
    hw = MockHardware(muted=True)
    tts = RecordingTts()
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=Database(tmp_path / "err.db"),
        hardware=hw,
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=ScriptedWakeWord(trigger_on_call=1),
        vad=EnergyVad(rms_threshold=0.05),
        stt=ScriptedTranscriber(["Расскажи о планах"]),
        tts=tts,
        llm_client=llm,
    )

    frame = AudioFrame(samples=np.zeros(512, dtype=np.float32), sample_rate=16000)
    await orch.process_audio_frame(frame)
    assert orch.state_machine.state == DeviceState.IDLE  # muted -> ignored

    await hw.set_muted(False)
    await orch.trigger_listening(source="push_to_talk")
    reply = await orch.process_utterance_audio(np.zeros(16000, dtype=np.float32))
    await llm.aclose()

    assert reply.handled_by == "error"
    assert "llama-server" in reply.text
    assert orch.state_machine.state == DeviceState.IDLE


def test_silero_vad_onnx_real_inference_smoke() -> None:
    """Verify real Silero VAD v5 ONNX runs on macOS CPU and distinguishes silence vs speech."""
    fixture = Path(__file__).resolve().parent / "fixtures" / "ru_clean.wav"
    if not fixture.exists():
        pytest.skip("ru_clean.wav fixture not generated yet")

    from voice.stt.base import load_audio_mono_16k

    vad = SileroVad()
    silence_prob = vad.speech_probability(np.zeros(512, dtype=np.float32), sample_rate=16000)

    audio, sr = load_audio_mono_16k(fixture)
    vad.reset()
    probs = [
        vad.speech_probability(audio[i : i + 512], sample_rate=sr)
        for i in range(0, min(len(audio), 16000 * 3) - 512, 512)
    ]
    vad.unload()

    assert 0.0 <= silence_prob < 0.2
    assert max(probs) > 0.7
