from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from audio.hardware import MockHardware
from brain.fast_router import FastRouter
from brain.rag import HybridRagStore, LocalFallbackEmbedder
from brain.semantic_router import SemanticToolFilter
from config import AppSection, CalDavIntegrationConfig
from core.privacy_gate import PrivacyGate
from storage.db import Database
from storage.repositories import StorageRepository
from tools.calendar_caldav import CalDavCalendarTool
from tools.memory import MemorySearchTool, is_latest_meeting_query
from tools.weather import WeatherTool
from voice.tts.normalizer import normalize_russian_for_tts


def test_russian_tts_normalizer_times_temps_and_abbreviations() -> None:
    out = normalize_russian_for_tts(
        "Завтра в 15:00 встреча по P&L и Kubernetes. "
        "Температура -4°C, от 10–15°C, влажность 70%, ветер 3 м/с, скорость 60 км/ч. "
        'Файл test_ru_159 (REST/gRPC) — "цитата"… + $50'
    )
    assert "пятнадцать часов" in out
    assert "пи эн эль" in out
    assert "кубернетис" in out
    assert "минус четыре градуса" in out
    assert "от десять до пятнадцать градусов" in out
    assert "от от" not in out
    assert "семьдесят процентов" in out
    assert "три метра в секунду" in out
    assert "шестьдесят километров в час" in out
    assert "/" not in out
    assert "°" not in out
    assert '"' not in out
    assert "…" not in out
    assert "$" not in out
    assert "+" not in out


@pytest.mark.asyncio
async def test_weather_tool_location_set_forecast_cache_and_offline(tmp_path: Path) -> None:
    db = Database(tmp_path / "weather.db")
    db.init_schema()
    repo = StorageRepository(db)
    hw = MockHardware(offline=False)

    calls: list[str] = []

    def _mock_net(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "geocoding-api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Санкт-Петербург",
                            "country": "Россия",
                            "latitude": 59.9386,
                            "longitude": 30.3141,
                        }
                    ]
                },
            )
        if "api.open-meteo.com" in url:
            return httpx.Response(
                200,
                json={
                    "current": {
                        "temperature_2m": -3.2,
                        "apparent_temperature": -7.4,
                        "weather_code": 71,
                        "wind_speed_10m": 4.8,
                    },
                    "daily": {
                        "weather_code": [71, 3],
                        "temperature_2m_max": [-2.0, -1.0],
                        "temperature_2m_min": [-5.0, -4.0],
                        "precipitation_probability_max": [60, 20],
                    },
                },
            )
        return httpx.Response(404)

    gate = PrivacyGate(hardware=hw, repository=repo, transport=httpx.MockTransport(_mock_net))
    tool = WeatherTool(AppSection(data_dir=tmp_path), repository=repo, privacy_gate=gate)

    # 1. Set city manually (overrides VPN IP!)
    set_res = await tool.set_location_by_city("Санкт-Петербург")
    assert set_res["ok"] is True
    assert set_res["location"]["city"] == "Санкт-Петербург"

    # 2. Query current weather -> uses saved Saint Petersburg, real Open-Meteo data
    w_res = await tool.execute({"day": "now"})
    assert w_res["ok"] is True
    assert w_res["city"] == "Санкт-Петербург"
    assert "Санкт-Петербург" in w_res["spoken_summary"]
    assert "-3°C" in w_res["spoken_summary"]
    assert "небольшой снег" in w_res["spoken_summary"]

    # 3. Second call within 15 min uses cache (no new HTTP call!)
    calls_before = len(calls)
    w_cached = await tool.execute({"day": "tomorrow"})
    assert w_cached["ok"] is True
    assert "завтра" in w_cached["spoken_summary"]
    assert len(calls) == calls_before

    # 4. Explicit new city in OFFLINE_MODE is blocked by PrivacyGate
    await hw.set_offline_mode(True)
    w_off = await tool.execute({"city": "Казань"})
    assert w_off["ok"] is False and w_off["blocked_offline"] is True
    await gate.aclose()


def test_fast_router_weather_and_set_location() -> None:
    router = FastRouter()
    m1 = router.route("Какая сейчас погода?")
    assert m1 is not None and m1.intent == "weather_query" and m1.params["city"] is None

    m2 = router.route("Какая погода завтра в Казани?")
    assert m2 is not None and m2.intent == "weather_query"
    assert m2.params["day"] == "tomorrow"
    assert m2.params["city"] == "Казани"

    m3 = router.route("Мой город Санкт-Петербург")
    assert m3 is not None and m3.intent == "set_location"
    assert m3.params["city"] == "Санкт-Петербург"


@pytest.mark.asyncio
async def test_search_memory_cross_checks_scheduled_calendar_events(tmp_path: Path) -> None:
    """Fix for screenshot #1: asking when we agreed to meet Ivan finds scheduled calendar event!"""
    db = Database(tmp_path / "mem_cal.db")
    db.init_schema()
    repo = StorageRepository(db)
    rag = HybridRagStore(db, embedder=LocalFallbackEmbedder())
    gate = PrivacyGate(
        hardware=MockHardware(),
        repository=repo,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
    )
    cal = CalDavCalendarTool(
        CalDavIntegrationConfig(enabled=False),
        privacy_gate=gate,
        repository=repo,
        rag_store=rag,
    )
    await cal.create_event(
        {
            "summary": "Встреча с Иваном",
            "start_iso": "2026-12-29T15:00:00+03:00",
            "duration_minutes": 60,
        }
    )
    rag.index_chunk(
        source_type="note",
        source_id="n-old",
        title="Договорённости с Иваном по контракту",
        content="Договорились подписать контракт до пятницы.",
        metadata={"date": "2026-12-22"},
    )

    mem_tool = MemorySearchTool(rag, repository=repo)
    res = mem_tool.execute({"query": "когда мы договорились встретиться с Иваном"})
    await gate.aclose()

    assert res["ok"] is True
    assert "scheduled_calendar_events" in res
    assert res["scheduled_calendar_events"][0]["summary"] == "Встреча с Иваном"
    assert res["scheduled_calendar_events"][0]["start_iso"] == "2026-12-29T15:00:00+03:00"

    # Also verify list_events accepts full ISO-8601 datetimes from Qwen3-4B without crashing
    cal_res = await cal.list_events(
        {
            "start_date": "2026-12-28T17:53:13+03:00",
            "end_date": "2027-01-04T23:59:59+03:00",
        }
    )
    assert cal_res["ok"] is True
    assert cal_res["count"] == 1
    assert cal_res["events"][0]["summary"] == "Встреча с Иваном"


def test_latest_meeting_query_understands_krainyaya_and_handles_failed_fallback(
    tmp_path: Path,
) -> None:
    """Fix for screenshot #3: 'крайняя встреча' resolves to the newest recorded meeting."""
    assert is_latest_meeting_query("Можешь вкратце напомнить, о чем была крайняя встреча?")
    assert is_latest_meeting_query("О чём была последняя встреча?")
    assert is_latest_meeting_query("Итоги недавнего созвона")
    assert not is_latest_meeting_query("Что решили по проекту Альфа?")

    db = Database(tmp_path / "latest_meeting.db")
    db.init_schema()
    repo = StorageRepository(db)
    rag = HybridRagStore(db, embedder=LocalFallbackEmbedder())

    # 1. Seed older demo meeting (2026-12-24 +03:00) indexed in RAG
    older = repo.create_meeting(
        title="Синхронизация по проекту Альфа",
        started_at="2026-12-24T11:30:00+03:00",
        audio_path=str(tmp_path / "alpha.wav"),
        status="ready",
        meeting_id="demo-alpha",
    )
    repo.update_meeting(
        older.id,
        duration_sec=14,
        summary_md="Обсуждали готовность бэкенда, нагрузочные тесты и проверку RAG.",
    )
    rag.index_chunk(
        source_type="meeting_summary",
        source_id=older.id,
        title=older.title,
        content="Обсуждали готовность бэкенда, нагрузочные тесты и проверку RAG.",
        metadata={"date": "2026-12-24"},
    )

    # 2. Seed newer meeting (2026-12-28 UTC) whose summary failed, only raw segments exist
    newer = repo.create_meeting(
        title="Запись: test_ru_159",
        started_at="2026-12-28T14:45:16+00:00",
        audio_path=str(tmp_path / "test_ru_159.wav"),
        status="failed",
        meeting_id="newest-rec",
    )
    repo.update_meeting(newer.id, duration_sec=4238, error_message="timeout")
    repo.add_segment(
        newer.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=17000,
        end_ms=35000,
        raw_text=(
            "Здравствуйте, Алексей! Нужно проанализировать маржинальность по цементному заводу."
        ),
    )

    mem_tool = MemorySearchTool(rag, repository=repo, timezone="Europe/Moscow")

    # Even if LLM strips "крайняя" in `query`, `_user_utterance` catches it!
    res = mem_tool.execute(
        {
            "query": "встреча",
            "_user_utterance": "Можешь вкратце напомнить, о чем была крайняя встреча?",
        }
    )
    assert res["ok"] is True
    assert "latest_meeting_hint" in res
    assert "test_ru_159" in res["latest_meeting_hint"]
    assert res["latest_recorded_meetings"][0]["meeting_id"] == "newest-rec"
    assert res["latest_recorded_meetings"][0]["is_latest_recorded"] is True
    assert "маржинальность" in res["latest_recorded_meetings"][0]["transcript_excerpt"]
    # Older demo meeting chunks must be filtered out of `results` so 4B LLM stays focused
    assert all(r["source_id"] != "demo-alpha" for r in res["results"])

    # 3. Verify same-day mixed timezone offsets (+00:00 vs +03:00) sort by real UTC time
    even_newer = repo.create_meeting(
        title="Вечерний созвон по бюджету",
        started_at="2026-12-28T18:30:00+03:00",  # 15:30 UTC > 14:45 UTC
        audio_path=str(tmp_path / "evening.wav"),
        status="ready",
        meeting_id="evening-rec",
    )
    repo.update_meeting(
        even_newer.id,
        duration_sec=600,
        summary_json={
            "title": "Вечерний созвон по бюджету",
            "executive_summary": "Согласовали бюджет Q1 и график поставок.",
            "topics": [{"topic": "Бюджет", "summary": "Утвердили лимиты на Q1."}],
            "decisions": ["Подписать бюджет до 30 декабря"],
            "open_questions": [],
        },
    )
    res2 = mem_tool.execute({"query": "о чём была крайняя встреча"})
    assert res2["latest_recorded_meetings"][0]["meeting_id"] == "evening-rec"
    assert "бюджет" in res2["latest_recorded_meetings"][0]["executive_summary"].lower()

    # 4. SemanticToolFilter ranks `search_memory` #1 (above manage_timer despite "напомнить")
    router = SemanticToolFilter(LocalFallbackEmbedder(), top_k=3, threshold=0.10)
    picks = router.select_tools("Можешь вкратце напомнить, о чем была крайняя встреча?")
    assert picks and picks[0].name == "search_memory"

