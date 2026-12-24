from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

from audio.capture import AudioFrame
from audio.hardware import GpioHardware, MockHardware, create_hardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from config import (
    AppConfig,
    AppSection,
    AudioSection,
    IntegrationsSection,
    LlmModelConfig,
    ModelsSection,
    MusicAssistantIntegrationConfig,
)
from core.privacy_gate import PrivacyGate
from core.state_machine import DeviceState
from main import VoiceAssistantOrchestrator
from storage.db import Database
from storage.repositories import StorageRepository
from tools.media import MediaControlTool
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_models  # noqa: E402
import soak_test  # noqa: E402


class TriggerOnceWakeWord(BaseWakeWordDetector):
    def __init__(self) -> None:
        self.triggered = False

    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        if not self.triggered:
            self.triggered = True
            return WakeWordHit(keyword="hey_jarvis", score=0.95)
        return None


class ScriptedStt(BaseTranscriber):
    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(text=self.text, duration_sec=0.5, elapsed_sec=0.01, engine="stt")


class SilentTts(BaseTts):
    def synthesize(self, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(160, dtype=np.float32), sample_rate=16000)


@pytest.mark.asyncio
async def test_music_assistant_play_pause_volume_and_privacy_gate(tmp_path: Path) -> None:
    db = Database(tmp_path / "media.db")
    db.init_schema()
    repo = StorageRepository(db)
    hw = MockHardware(offline=True)  # Local Music Assistant must work even in OFFLINE_MODE!

    commands: list[tuple[str, dict]] = []

    def _mock_ma(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cmd = body["command"]
        args = body["args"]
        commands.append((cmd, args))
        if cmd == "music/search":
            return httpx.Response(
                200,
                json={"result": {"tracks": [{"uri": "spotify://track/jazz123", "name": "Jazz"}]}},
            )
        return httpx.Response(200, json={"result": "ok"})

    gate = PrivacyGate(hardware=hw, repository=repo, transport=httpx.MockTransport(_mock_ma))
    tool = MediaControlTool(
        MusicAssistantIntegrationConfig(
            enabled=True,
            base_url="http://127.0.0.1:8095",
            default_player_id="desk_speaker",
        ),
        privacy_gate=gate,
    )

    play_res = await tool.execute({"action": "play", "query": "джаз", "provider": "spotify"})
    assert play_res["ok"] is True
    assert play_res["media_uri"] == "spotify://track/jazz123"

    pause_res = await tool.execute({"action": "pause"})
    assert pause_res["ok"] is True

    vol_res = await tool.execute({"action": "set_volume", "volume_percent": 40})
    assert vol_res["ok"] is True and vol_res["volume_percent"] == 40

    assert [c[0] for c in commands] == [
        "music/search",
        "player_queues/play_media",
        "players/cmd/pause",
        "players/cmd/volume_set",
    ]
    assert commands[0][1]["providers"] == ["spotify"]
    assert commands[3][1] == {"player_id": "desk_speaker", "volume_level": 40}

    # Audit log recorded every Music Assistant call
    audit = repo.list_privacy_audit()
    assert len(audit) == 4
    assert all(a.module == "music_assistant" and a.decision == "allowed" for a in audit)

    # Remote (non-local) Music Assistant URL MUST be blocked in OFFLINE_MODE
    remote_tool = MediaControlTool(
        MusicAssistantIntegrationConfig(
            enabled=True,
            base_url="https://music.remote-example.org",
            default_player_id="desk_speaker",
        ),
        privacy_gate=gate,
    )
    blocked = await remote_tool.execute({"action": "pause"})
    assert blocked["ok"] is False and blocked["blocked_offline"] is True
    await gate.aclose()


@pytest.mark.asyncio
async def test_audio_ducking_on_wake_word_and_fast_router_media(tmp_path: Path) -> None:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32, ducking_volume=0.15, vad_silence_ms=96),
        models=ModelsSection(llm=LlmModelConfig(base_url="http://127.0.0.1:8081/v1")),
        integrations=IntegrationsSection(
            music_assistant=MusicAssistantIntegrationConfig(
                enabled=True,
                base_url="http://127.0.0.1:8095",
                default_player_id="desk_speaker",
            )
        ),
    )

    ma_calls: list[tuple[str, dict]] = []

    def _mock_ma(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ma_calls.append((body["command"], body["args"]))
        if body["command"] == "players/get":
            return httpx.Response(200, json={"result": {"volume_level": 80}})
        return httpx.Response(200, json={"result": "ok"})

    db = Database(tmp_path / "duck.db")
    db.init_schema()
    hw = MockHardware(offline=False)
    repo = StorageRepository(db)
    gate = PrivacyGate(hardware=hw, repository=repo, transport=httpx.MockTransport(_mock_ma))
    llm = LlamaServerClient(
        cfg.models.llm,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )

    orch = VoiceAssistantOrchestrator(
        cfg,
        db=db,
        hardware=hw,
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=TriggerOnceWakeWord(),
        vad=EnergyVad(rms_threshold=0.05),
        stt=ScriptedStt("поставь на паузу"),
        diarizer=SingleSpeakerDiarizer(),
        tts=SilentTts(),
        llm_client=llm,
        privacy_gate=gate,
    )

    silence = AudioFrame(samples=np.zeros(512, dtype=np.float32), sample_rate=16000)
    speech = AudioFrame(samples=np.full(512, 0.25, dtype=np.float32), sample_rate=16000)

    # Wake word -> IDLE -> LISTENING -> ducks volume 80 * 0.15 = 12
    await orch.process_audio_frame(silence)
    assert orch.state_machine.state == DeviceState.LISTENING

    # Speech + silence -> FastRouter "поставь на паузу" -> pauses MA & restores volume to 80!
    await orch.process_audio_frame(speech)
    await orch.process_audio_frame(speech)
    reply = None
    for _ in range(3):
        reply = await orch.process_audio_frame(silence)

    await orch.stop_background_workers()

    assert reply is not None
    assert reply.handled_by == "fast_router"
    assert reply.intent == "media_pause"
    assert orch.state_machine.state == DeviceState.IDLE

    assert ma_calls == [
        ("players/get", {"player_id": "desk_speaker"}),
        ("players/cmd/volume_set", {"player_id": "desk_speaker", "volume_level": 12}),
        ("players/cmd/pause", {"player_id": "desk_speaker"}),
        ("players/cmd/volume_set", {"player_id": "desk_speaker", "volume_level": 80}),
    ]


def test_gpio_hardware_fallback_download_models_and_soak(tmp_path: Path) -> None:
    gpio_hw = GpioHardware()
    # On macOS/CI without Jetson.GPIO / RPi.GPIO, setup degrades gracefully
    assert gpio_hw.setup() is False
    gpio_hw.set_led_state("MEETING_RECORDING")
    assert gpio_hw.led_state == "MEETING_RECORDING"
    gpio_hw.cleanup()

    auto_hw = create_hardware("auto")
    assert isinstance(auto_hw, MockHardware)

    # Verify download_models CLI --list and --dry-run
    assert download_models.main(["--list"]) == 0
    assert download_models.main(["--dry-run", "--models-dir", str(tmp_path / "models")]) == 0

    # Verify systemd deploy units exist and reference key limits
    deploy_dir = Path(__file__).resolve().parents[1] / "deploy"
    app_unit = (deploy_dir / "private-desk-ai.service").read_text(encoding="utf-8")
    llama_unit = (deploy_dir / "llama-server.service").read_text(encoding="utf-8")
    assert "--with-web" in app_unit
    assert "Qwen3-4B-Q4_K_M.gguf" in llama_unit

    # Verify soak test passes cleanly with no memory leak across 10 cycles
    assert soak_test.main(["--cycles", "10", "--budget-mb", "5200"]) == 0
