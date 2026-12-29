from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from audio.capture import AudioFrame
from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from config import (
    AppConfig,
    AppSection,
    AudioSection,
    EmbeddingsModelConfig,
    ModelsSection,
    WakeWordModelConfig,
)
from core.events import TimerFiredEvent
from core.state_machine import DeviceState
from main import VoiceAssistantOrchestrator
from storage.db import Database
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.accentizer import RussianAccentizer, ensure_yo_stressed
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.tts.vosk import sanitize_for_vosk_tts
from voice.vad import EnergyVad
from voice.wakeword import extract_wake_name_command
from web.api import create_app


class _SeqStt(BaseTranscriber):
    engine_name = "seq_stt"

    def __init__(self, phrases: list[str]) -> None:
        self._phrases = list(phrases)

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        text = self._phrases.pop(0) if self._phrases else ""
        return TranscriptionResult(
            text=text,
            duration_sec=len(audio) / float(sample_rate),
            elapsed_sec=0.01,
            engine=self.engine_name,
        )


class _RecordingTts(BaseTts):
    engine_name = "rec_tts"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize(self, text: str) -> SynthesizedAudio:
        self.spoken.append(text)
        return SynthesizedAudio(samples=np.full(160, 0.1, dtype=np.float32), sample_rate=16000)


def test_extract_wake_name_command_vocative_vs_ambient_speech() -> None:
    aliases = ["виктор", "витя", "викторыч"]

    # Direct vocative commands -> MATCH & strip prefix
    m1 = extract_wake_name_command("Виктор, какая сейчас погода?", aliases=aliases)
    assert m1 is not None and not m1.is_bare_call and m1.command == "какая сейчас погода?"

    m2 = extract_wake_name_command("Привет, Виктор! Поставь таймер на 5 минут", aliases=aliases)
    assert m2 is not None and m2.command == "Поставь таймер на 5 минут"

    m3 = extract_wake_name_command("Слушай, Витя, сколько времени?", aliases=aliases)
    assert m3 is not None and m3.command == "сколько времени?"

    # Trailing vocative after comma
    m4 = extract_wake_name_command("Сколько сейчас времени, Виктор?", aliases=aliases)
    assert m4 is not None and m4.command == "Сколько сейчас времени"

    # Bare call -> arms listening window
    m5 = extract_wake_name_command("Привет, Виктор!", aliases=aliases)
    assert m5 is not None and m5.is_bare_call and m5.command == ""

    # Conversations with other people / oblique cases -> MUST RETURN None!
    assert extract_wake_name_command("Привет, как дела на работе?", aliases=aliases) is None
    assert (
        extract_wake_name_command("Мы вчера с Виктором обсуждали бюджет", aliases=aliases) is None
    )
    assert extract_wake_name_command("Передай привет Виктору пожалуйста", aliases=aliases) is None
    assert extract_wake_name_command("У Виктора завтра день рождения", aliases=aliases) is None
    assert extract_wake_name_command("Поставь чайник, сейчас придём", aliases=aliases) is None


@pytest.mark.asyncio
async def test_name_gate_ignores_ambient_chat_and_triggers_on_viktor(tmp_path: Path) -> None:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32, vad_silence_ms=64),
        models=ModelsSection(
            wakeword=WakeWordModelConfig(
                engine="name_gate",
                assistant_name="Виктор",
                aliases=["виктор", "витя"],
                armed_window_sec=8.0,
                post_tts_cooldown_sec=0.0,
            ),
            embeddings=EmbeddingsModelConfig(model_path=tmp_path / "no_onnx"),
        ),
    )
    stt = _SeqStt(
        [
            "Слушай, мы вчера с Виктором ходили на обед и говорили про бюджет.",
            "Виктор, поставь таймер на 15 секунд",
            "Виктор",
            "Сколько времени?",
        ]
    )
    tts = _RecordingTts()
    llm = LlamaServerClient(
        cfg.models.llm,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=Database(tmp_path / "name_gate.db"),
        hardware=MockHardware(),
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        vad=EnergyVad(rms_threshold=0.05),
        stt=stt,
        tts=tts,
        llm_client=llm,
    )

    speech_frame = AudioFrame(samples=np.full(512, 0.25, dtype=np.float32), sample_rate=16000)
    silence_frame = AudioFrame(samples=np.zeros(512, dtype=np.float32), sample_rate=16000)

    async def _feed_utterance() -> object:
        # 10 speech frames (~320 ms > 250 ms min duration) + 3 silence frames (> 64 ms endpoint)
        for _ in range(10):
            await orch.process_audio_frame(speech_frame)
        res = None
        for _ in range(3):
            out = await orch.process_audio_frame(silence_frame)
            if out is not None:
                res = out
        return res

    # 1. Human-to-human speech mentioning "с Виктором" -> COMPLETELY IGNORED
    r_ambient = await _feed_utterance()
    assert r_ambient is None
    assert tts.spoken == []
    assert orch.state_machine.state == DeviceState.IDLE

    # 2. Direct one-shot command "Виктор, поставь таймер на 15 секунд" -> EXECUTES!
    r_cmd = await _feed_utterance()
    assert r_cmd is not None
    assert r_cmd.handled_by == "fast_router"
    assert len(orch.timer_manager.list_active()) == 1
    assert "15 секунд" in tts.spoken[-1]

    # 3. Bare call "Виктор" -> silently enters LISTENING without talking over continuation!
    spoken_before = len(tts.spoken)
    r_arm = await _feed_utterance()
    assert r_arm is not None and r_arm.intent == "wake_arm" and r_arm.silent is True
    assert orch.state_machine.state == DeviceState.LISTENING
    assert len(tts.spoken) == spoken_before  # Did NOT interrupt user!

    # 4. Immediate continuation after brief pause -> captured seamlessly in LISTENING!
    r_follow = await _feed_utterance()
    assert r_follow is not None and r_follow.intent == "current_time"
    assert "Сейчас" in tts.spoken[-1]
    assert orch.state_machine.state == DeviceState.IDLE

    # 4b. If user says bare "Виктор" and stays silent > 1.3s -> politely acknowledges "Да, слушаю?"
    stt._phrases.append("Виктор")
    r_arm2 = await _feed_utterance()
    assert r_arm2 is not None and r_arm2.intent == "wake_arm"
    assert orch.state_machine.state == DeviceState.LISTENING
    orch._listening_entered_ts -= 2.0  # Simulate > 1.3s silence waiting for acknowledgement
    r_ack = await orch.process_audio_frame(silence_frame)
    assert r_ack is not None and r_ack.intent == "wake_ack"
    assert tts.spoken[-1] == "Да, слушаю?"
    assert orch.state_machine.state == DeviceState.IDLE

    # 5. Timer fired in IDLE -> IDLE -> SPEAKING transition MUST SUCCEED (no crash!)
    await orch._on_timer_fired(TimerFiredEvent(timer_id="t1", label="Чай"))
    assert "Время вышло! Чай." in tts.spoken[-1]
    assert orch.state_machine.state == DeviceState.IDLE

    # 6. Web API settings endpoint updates wake name & mode live
    client = TestClient(create_app(orch))
    resp = client.post(
        "/api/settings/wakeword",
        json={"engine": "push_to_talk", "assistant_name": "Максим"},
    )
    assert resp.status_code == 200
    assert resp.json()["engine"] == "push_to_talk"
    assert resp.json()["assistant_name"] == "Максим"
    await orch.stop_background_workers()


def test_russian_accentizer_custom_dict_and_vosk_stress_sanitization(tmp_path: Path) -> None:
    # Offline fallback uses curated stress dict + guaranteed '+' before 'ё'
    acc = RussianAccentizer(workdir=tmp_path / "missing_ruaccent", auto_download=False)
    out = acc.accentize("Виктор создал заметку про спотифай, деплой бэкенда и ещё кубернетис.")
    assert "в+иктор" in out
    assert "созд+ал" in out
    assert "зам+етку" in out
    assert "спотиф+ай" in out
    assert "депл+ой" in out
    assert "бэк+энда" in out
    assert "куберн+етис" in out
    assert "ещ+ё" in out

    # sanitize_for_vosk_tts preserves '+' before vowels, strips stray '+' and unsafe chars
    safe = sanitize_for_vosk_tts("встр+еча + 5 +б зам+ок / test")
    assert "встр+еча" in safe
    assert "зам+ок" in safe
    assert " + " not in safe
    assert "+б" not in safe
    assert "/" not in safe
    assert ensure_yo_stressed("ещё всё идёт") == "ещ+ё вс+ё ид+ёт"


def test_barge_in_echo_subtraction_and_semantic_stop_detection() -> None:
    from brain.rag import LocalFallbackEmbedder
    from voice.barge_in import SemanticBargeInDetector, subtract_echo_words

    spoken = (
        "На крайней встрече обсуждали оптимизацию затрат, реструктуризацию "
        "и внедрение искусственного интеллекта в закупках."
    )
    # Pure speaker echo -> completely subtracted
    assert subtract_echo_words("обсуждали оптимизацию затрат и внедрение", spoken) == ""
    # Echo + user interruption -> preserves ONLY user's words
    assert (
        subtract_echo_words("оптимизацию затрат хватит пожалуйста", spoken) == "хватит пожалуйста"
    )

    detector = SemanticBargeInDetector(LocalFallbackEmbedder())

    # 1. Pure echo (normalized numbers, clipped prefixes/suffixes, English noise) -> NO stop
    d_echo = detector.check_utterance("оптимизацию затрат и внедрение", spoken_text=spoken)
    assert d_echo.should_stop is False
    d_clipped = detector.check_utterance("обсуждались оптимизация за", spoken_text=spoken)
    assert d_clipped.should_stop is False and d_clipped.residual_text == ""
    d_lead_clip = detector.check_utterance("трат реструктуризацию и внедрение", spoken_text=spoken)
    assert d_lead_clip.should_stop is False and d_lead_clip.residual_text == ""
    d_trail_clip = detector.check_utterance("оптимизацию затрат реструк", spoken_text=spoken)
    assert d_trail_clip.should_stop is False and d_trail_clip.residual_text == ""
    d_eng_halluc = detector.check_utterance("Positive", spoken_text=spoken)
    assert d_eng_halluc.should_stop is False
    d_norm_num = detector.check_utterance(
        "двадцать восемь декабря семнадцать часов сорок пять минут",
        spoken_text="Последняя встреча была 28 декабря 2026 года в 17:45.",
    )
    assert d_norm_num.should_stop is False and d_norm_num.residual_text == ""
    # Negated user verb is NOT stripped by stem match against spoken noun ('продолжению')
    assert (
        subtract_echo_words(
            "можешь не продолжать",
            "Были приняты решения по продолжению работы с ИИ.",
        )
        == "можешь не продолжать"
    )

    # 2. Backchannel / continuation -> must NOT interrupt
    d_cont = detector.check_utterance("продолжай рассказывать подробнее", spoken_text=spoken)
    assert d_cont.should_stop is False

    # 3. Direct stop words & natural Russian phrases -> STOP!
    for phrase in ("стоп", "хватит", "замолчи", "достаточно не продолжай", "всё понял хватит"):
        d_stop = detector.check_utterance(
            f"оптимизацию затрат {phrase}",
            spoken_text=spoken,
        )
        assert d_stop.should_stop is True
        assert d_stop.reason == "stop_intent"

    # 4. Calling "Виктор" mid-speech -> STOP + arm listening
    d_wake = detector.check_utterance("Виктор", spoken_text=spoken, aliases=["виктор", "витя"])
    assert d_wake.should_stop is True
    assert d_wake.reason == "wake_name"
    assert d_wake.arm_listening is True

    # 5. Calling "Виктор, сколько времени?" mid-speech -> STOP + followup command
    d_cmd = detector.check_utterance(
        "Виктор, сколько времени?", spoken_text=spoken, aliases=["виктор", "витя"]
    )
    assert d_cmd.should_stop is True
    assert d_cmd.followup_command == "сколько времени"


@pytest.mark.asyncio
async def test_concurrent_barge_in_aborts_active_tts_playback(tmp_path: Path) -> None:
    import asyncio

    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32),
        models=ModelsSection(
            wakeword=WakeWordModelConfig(
                engine="name_gate",
                assistant_name="Виктор",
                aliases=["виктор"],
                post_tts_cooldown_sec=0.1,
            ),
            embeddings=EmbeddingsModelConfig(model_path=tmp_path / "no_onnx"),
        ),
    )
    playback_aborted = False

    async def _slow_sink(_samples: np.ndarray, _sr: int) -> None:
        nonlocal playback_aborted
        # Simulate a 3-second spoken reply that stops as soon as playback._stop_event is set
        for _ in range(60):
            if orch.playback._stop_event.is_set():
                playback_aborted = True
                return
            await asyncio.sleep(0.05)

    stt = _SeqStt(["оптимизацию затрат хватит"])
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=Database(tmp_path / "barge_live.db"),
        hardware=MockHardware(),
        playback=AudioPlayback(cfg.audio, sink=_slow_sink),
        vad=EnergyVad(rms_threshold=0.05),
        stt=stt,
        tts=_RecordingTts(),
    )
    # Mark capture as running and feed live mic frames while Viktor is speaking
    orch.capture._running = True

    async def _feed_mic_during_speech() -> None:
        loud = AudioFrame(samples=np.full(512, 0.25, dtype=np.float32), sample_rate=16000)
        for _ in range(40):
            orch.capture.push_frame(loud)
            await asyncio.sleep(0.03)

    feeder = asyncio.create_task(_feed_mic_during_speech())
    await orch._speak("На встрече обсуждали оптимизацию затрат и длинный протокол.")
    await feeder

    assert playback_aborted is True
    assert orch.state_machine.state == DeviceState.IDLE

    # Verify UI stop_speaking endpoint works cleanly
    client = TestClient(create_app(orch))
    assert client.post("/api/hardware/stop_speaking").status_code == 200
    await orch.stop_background_workers()

