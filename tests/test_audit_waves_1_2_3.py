from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.fast_router import FastRouter
from brain.llm_client import LlamaServerClient
from brain.rag import HybridRagStore, LocalFallbackEmbedder
from config import (
    AppConfig,
    AppSection,
    AudioSection,
    CalDavIntegrationConfig,
    EmbeddingsModelConfig,
    IntegrationsSection,
    LlmModelConfig,
    ModelsSection,
    MusicAssistantIntegrationConfig,
)
from core.privacy_gate import PrivacyGate
from main import VoiceAssistantOrchestrator
from storage.db import Database
from storage.repositories import StorageRepository
from tools.action_items import ActionItemsTool
from tools.calendar_caldav import normalize_ics_dt_to_local_iso
from tools.media import MediaControlTool
from tools.memory import MemorySearchTool
from tools.timers import TimerManager
from tools.weather import WeatherTool
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.tts.normalizer import normalize_russian_for_tts
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit
from web.api import create_app


class _DummyWakeWord(BaseWakeWordDetector):
    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        return None


class _DummyStt(BaseTranscriber):
    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(text="", duration_sec=0.5, elapsed_sec=0.01, engine="dummy")


class _DummyTts(BaseTts):
    def synthesize(self, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(160, dtype=np.float32), sample_rate=16000)


# --- Wave 1 (P0) Tests ---


def test_fast_router_guards_and_hardware_reflexes() -> None:
    router = FastRouter()

    # Must NOT hijack semantic/open-ended queries (calendar, search, weather) -> go to LLM!
    assert router.route("Поставь встречу на 30 минут завтра") is None
    assert router.route("Включи запись про проект Альфа") is None
    assert router.route("Какая погода будет в Питере в субботу?") is None
    assert router.route("Какая сейчас погода в Нижнем Новгороде?") is None
    assert router.route("Что на улицу надеть, чтобы комфортно было?") is None

    # Spoken Russian word volume & relative volume & dictaphone reflexes
    m_word = router.route("громкость на тридцать процентов")
    assert m_word is not None and m_word.intent == "set_volume"
    assert m_word.params["volume_percent"] == 30
    m_down = router.route("Сделай потише")
    assert m_down is not None and m_down.intent == "adjust_volume" and m_down.params["delta"] < 0
    m_up = router.route("Сделай громче")
    assert m_up is not None and m_up.intent == "adjust_volume" and m_up.params["delta"] > 0
    m_rec = router.route("Запиши наш разговор")
    assert m_rec is not None and m_rec.intent == "meeting_start"


def test_action_items_complete_by_title_and_memory_latest_notes(tmp_path: Path) -> None:
    db = Database(tmp_path / "wave1_tools.db")
    db.init_schema()
    repo = StorageRepository(db)
    rag = HybridRagStore(db, embedder=LocalFallbackEmbedder())

    ai = ActionItemsTool(repo, rag_store=rag)
    ai.execute({"action": "create", "title": "Проверить USB-спикерфон перед пилотом"})
    ai.execute({"action": "create", "title": "Подготовить отчёт по продажам"})

    # Complete by natural voice keywords (no UUID required!)
    done = ai.execute({"action": "complete", "title": "спикерфон"})
    assert done["ok"] is True
    assert done["status"] == "done"
    assert "USB-спикерфон" in done["title"]
    assert len(repo.list_action_items(status="open")) == 1

    # MemorySearchTool lists latest notes chronologically via data-driven sort_by='newest'
    repo.create_note("Старая заметка", "Текст 1")
    repo.create_note("Купить микрофон Shure", "Для переговорной комнаты")
    mem = MemorySearchTool(rag, repository=repo, timezone="Europe/Moscow")
    res = mem.execute({"source_filter": "notes", "sort_by": "newest"})
    assert res["ok"] is True
    assert "latest_notes" in res
    assert len(res["latest_notes"]) == 2
    assert any(n["title"] == "Купить микрофон Shure" for n in res["latest_notes"])


@pytest.mark.asyncio
async def test_weather_7day_forecast_and_media_volume_status(tmp_path: Path) -> None:
    db = Database(tmp_path / "wave1_wm.db")
    db.init_schema()
    repo = StorageRepository(db)
    hw = MockHardware(offline=False)

    def _mock_net(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocoding-api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Санкт-Петербург",
                            "country": "Россия",
                            "latitude": 59.93,
                            "longitude": 30.31,
                        }
                    ]
                },
            )
        if "api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "current": {
                        "temperature_2m": -2.0,
                        "apparent_temperature": -5.0,
                        "weather_code": 3,
                        "wind_speed_10m": 4.0,
                    },
                    "daily": {
                        "time": ["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"],
                        "weather_code": [3, 71, 0, 73],
                        "temperature_2m_max": [-1.0, -2.0, -4.0, -3.0],
                        "temperature_2m_min": [-4.0, -6.0, -9.0, -8.0],
                        "precipitation_probability_max": [30, 60, 10, 80],
                    },
                },
            )
        # Music Assistant mock
        body = json.loads(request.content.decode("utf-8"))
        cmd = body["command"]
        if cmd == "players/get":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "volume_level": 50,
                        "state": "playing",
                        "current_media": {"title": "Miles Davis — So What"},
                    }
                },
            )
        return httpx.Response(200, json={"result": {"ok": True}})

    gate = PrivacyGate(hardware=hw, repository=repo, transport=httpx.MockTransport(_mock_net))
    wt = WeatherTool(AppSection(data_dir=tmp_path), repository=repo, privacy_gate=gate)
    res_d3 = await wt.execute({"city": "Питере", "days_ahead": 3})
    assert res_d3["ok"] is True
    assert "2026-12-31" in res_d3["spoken_summary"]
    assert "снег" in res_d3["spoken_summary"]

    media = MediaControlTool(
        MusicAssistantIntegrationConfig(
            enabled=True, base_url="http://127.0.0.1:8095", default_player_id="desk"
        ),
        privacy_gate=gate,
    )
    down = await media.execute({"action": "volume_down"})
    assert down["ok"] is True and down["volume_percent"] == 35
    status = await media.execute({"action": "status"})
    assert status["ok"] is True and "Miles Davis" in status["spoken_summary"]
    await gate.aclose()


@pytest.mark.asyncio
async def test_agent_stable_kv_system_prompt_and_needs_reasoning_pass(tmp_path: Path) -> None:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        models=ModelsSection(
            llm=LlmModelConfig(routing_mode="structured_output", use_template_replies=True),
            embeddings=EmbeddingsModelConfig(model_path=tmp_path / "no_onnx"),
        ),
    )

    seen_systems: list[str] = []
    call_idx = 0

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_systems.append(body["messages"][0]["content"])
        if call_idx == 1:
            # Turn 1: direct weather lookup -> needs_reasoning=False (1 LLM call!)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "tool_call",
                                        "tool_name": "get_weather",
                                        "arguments": {"day": "now"},
                                        "needs_reasoning": False,
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ]
                },
            )
        if call_idx == 2:
            # Turn 2 pass 1: clothing advice -> needs_reasoning=True (triggers 2nd LLM pass!)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "action": "tool_call",
                                        "tool_name": "get_weather",
                                        "arguments": {"day": "now"},
                                        "needs_reasoning": True,
                                    },
                                    ensure_ascii=False,
                                ),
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
                            "content": "Наденьте тёплую куртку и шапку, на улице минус пять.",
                        },
                    }
                ]
            },
        )

    def _mock_net(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocoding" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Казань",
                            "country": "Россия",
                            "latitude": 55.79,
                            "longitude": 49.12,
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": -5.0,
                    "apparent_temperature": -8.0,
                    "weather_code": 0,
                    "wind_speed_10m": 3.0,
                },
                "daily": {
                    "time": ["2026-12-28", "2026-12-29"],
                    "weather_code": [0, 71],
                    "temperature_2m_max": [-4.0, -3.0],
                    "temperature_2m_min": [-9.0, -7.0],
                    "precipitation_probability_max": [5, 70],
                },
            },
        )

    db = Database(tmp_path / "kv_reasoning.db")
    db.init_schema()
    hw = MockHardware(offline=False)
    repo = StorageRepository(db)
    gate = PrivacyGate(hardware=hw, repository=repo, transport=httpx.MockTransport(_mock_net))
    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_mock_llama))
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=db,
        hardware=hw,
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=_DummyWakeWord(),
        vad=EnergyVad(),
        stt=_DummyStt(),
        diarizer=SingleSpeakerDiarizer(),
        tts=_DummyTts(),
        llm_client=llm,
        privacy_gate=gate,
    )
    await orch.tool_registry.weather_tool.set_location_by_city("Казань")

    r1 = await orch.agent.handle_utterance("Какая сейчас погода?")
    r2 = await orch.agent.handle_utterance("Что надеть на улицу?")
    await orch.stop_background_workers()

    assert r1.llm_calls == 1 and r1.used_template_reply is True
    assert r2.llm_calls == 2 and r2.used_template_reply is False
    assert "куртку" in r2.text.lower()
    # System prompt MUST be byte-identical across ALL calls for llama-server KV-cache reuse!
    assert len(seen_systems) == 3
    assert seen_systems[0] == seen_systems[1] == seen_systems[2]


# --- Wave 2 (P1) & Wave 3 (P2) Tests ---


def test_tts_normalizer_handles_iso_dates_without_minus_words() -> None:
    out = normalize_russian_for_tts("Крайняя встреча от 2026-12-28 в 17:45.")
    assert "минус" not in out
    assert "двадцать восемь декабря" in out
    assert "семнадцать часов сорок пять минут" in out


def test_naive_timer_and_caldav_utc_conversion_use_local_timezone(tmp_path: Path) -> None:
    db = Database(tmp_path / "tz.db")
    db.init_schema()
    tm = TimerManager(db, timezone="Europe/Moscow")

    # Naive 19:00 Moscow time MUST convert to 16:00 UTC (NOT 19:00 UTC!)
    rec = tm.set_timer(trigger_at_iso="2026-12-28T19:00:00", label="Звонок")
    assert datetime.fromisoformat(rec.trigger_at).hour == 16

    # RFC 5545 UTC DTSTART -> Moscow +03:00 ISO-8601
    local_iso = normalize_ics_dt_to_local_iso("20261229T120000Z", "Europe/Moscow")
    assert local_iso == "2026-12-29T15:00:00+03:00"
    assert datetime.fromisoformat(local_iso).tzinfo == ZoneInfo("Europe/Moscow").utcoffset(
        datetime(2026, 12, 29)
    ) or local_iso.endswith("+03:00")


@pytest.mark.asyncio
async def test_wave2_rag_sync_delete_calendar_speaker_rename_and_offline_restore(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path, timezone="Europe/Moscow"),
        audio=AudioSection(sample_rate=16000, frame_ms=32),
        models=ModelsSection(embeddings=EmbeddingsModelConfig(model_path=tmp_path / "no_onnx")),
        integrations=IntegrationsSection(
            caldav=CalDavIntegrationConfig(
                enabled=True,
                url="https://caldav.example.org/calendars/denis/work/",
                username="denis",
            )
        ),
    )
    db_path = tmp_path / "sync.db"
    db = Database(db_path)
    db.init_schema()
    repo = StorageRepository(db)
    # Persist offline_mode=True in SQLite BEFORE orchestrator startup
    repo.set_setting("offline_mode", True)

    # Seed an interrupted 'summarizing' meeting with segments for Wave 3 startup recovery
    interrupted = repo.create_meeting(
        title="Прерванная встреча",
        started_at="2026-12-28T16:00:00+03:00",
        audio_path=str(tmp_path / "m.wav"),
        status="summarizing",
    )
    repo.add_segment(
        interrupted.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=0,
        end_ms=5000,
        raw_text="Привет, обсудим план поставок.",
    )

    # Pass hardware=None so orchestrator restores persisted offline_mode from SQLite!
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=db,
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=_DummyWakeWord(),
        vad=EnergyVad(),
        stt=_DummyStt(),
        diarizer=SingleSpeakerDiarizer(),
        tts=_DummyTts(),
    )

    # Wave 2: offline_mode restored & Wave 3: embedder registered in ModelManager
    assert orch.hardware.is_offline_mode() is True
    assert orch.privacy_gate.is_offline_active() is True
    assert orch.model_manager.status_summary()["loaded"]["embedder"] is True

    # Wave 2: CalDAV list_events in OFFLINE_MODE serves local cached SQLite events!
    orch.repo.create_calendar_event(
        summary="Локальная встреча с Иваном",
        start_iso="2026-12-29T15:00:00+03:00",
        end_iso="2026-12-29T16:00:00+03:00",
        source="local",
    )
    cal_offline = await orch.tool_registry.calendar_tool.list_events(
        {"start_date": "2026-12-29", "end_date": "2026-12-29"}
    )
    assert cal_offline["ok"] is True
    assert cal_offline.get("offline_cache") is True
    assert cal_offline["count"] == 1

    # Wave 2: Web API RAG sync (delete calendar, patch action item, rename speaker)
    app = create_app(orch)
    client = TestClient(app)
    assert client.get("/api/status").json()["offline"] is True

    ev_resp = client.post(
        "/api/calendar",
        json={"summary": "Синк по релизу", "start_iso": "2026-12-30T14:00:00"},
    )
    assert ev_resp.status_code == 200
    ev_id = ev_resp.json()["id"]
    assert ev_resp.json()["start_iso"].endswith("+03:00")
    assert any(h.source_id == ev_id for h in orch.rag_store.search("Синк по релизу", top_k=5))

    del_resp = client.delete(f"/api/calendar/{ev_id}")
    assert del_resp.status_code == 200
    assert all(h.source_id != ev_id for h in orch.rag_store.search("Синк по релизу", top_k=5))

    # Speaker rename updates RAG segments immediately
    ren = client.patch(
        f"/api/meetings/{interrupted.id}/speakers/Room_1",
        json={"display_name": "Алексей Смирнов"},
    )
    assert ren.status_code == 200
    speaker_hits = orch.rag_store.search("Алексей Смирнов план поставок", top_k=5)
    assert any("Алексей Смирнов" in h.content for h in speaker_hits)

    # Action item status PATCH updates RAG metadata
    ai_resp = client.post("/api/action-items", json={"title": "Проверить кэш"})
    ai_id = ai_resp.json()["id"]
    client.patch(f"/api/action-items/{ai_id}", json={"status": "done"})
    ai_hits = orch.rag_store.search("Проверить кэш", source_filter="action_items", top_k=5)
    assert ai_hits and ai_hits[0].metadata["status"] == "done"

    # Wave 1: delete_calendar_event via voice tool
    del_tool_res = await orch.tool_registry.calendar_tool.delete_event({"summary": "Иваном"})
    assert del_tool_res["ok"] is True
    assert len(orch.repo.list_calendar_events()) == 0

    # Wave 3: interactive_turn pauses _interactive_idle and releases it on exit
    assert orch._interactive_idle.is_set() is True
    async with orch.interactive_turn():
        assert orch._interactive_idle.is_set() is False
    assert orch._interactive_idle.is_set() is True

    # Wave 3: startup recovery re-enqueues interrupted 'summarizing' meeting
    orch.start_background_workers()
    assert interrupted.id in orch._enqueued_recovery_ids
    await asyncio.sleep(0.05)
    await orch.stop_background_workers()
