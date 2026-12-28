from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from config import (
    AppConfig,
    AppSection,
    AudioSection,
    CalDavIntegrationConfig,
    IntegrationsSection,
    LlmModelConfig,
    ModelsSection,
    WebSearchIntegrationConfig,
)
from core.privacy_gate import PrivacyGate
from main import VoiceAssistantOrchestrator
from storage.db import Database
from storage.repositories import StorageRepository
from tools.calendar_caldav import CalDavCalendarTool
from tools.web_search import WebSearchTool
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit
from web.api import create_app


class DummyWakeWord(BaseWakeWordDetector):
    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        return None


class DummyStt(BaseTranscriber):
    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(text="", duration_sec=0.5, elapsed_sec=0.01, engine="dummy")


class DummyTts(BaseTts):
    def synthesize(self, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(160, dtype=np.float32), sample_rate=16000)


def _make_orchestrator(
    tmp_path: Path,
    *,
    llm_handler,
    net_handler=None,
    offline: bool = False,
    caldav_enabled: bool = False,
    web_provider: str = "duckduckgo",
    searxng_url: str = "",
) -> VoiceAssistantOrchestrator:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path, obsidian_export_dir=tmp_path / "obsidian"),
        audio=AudioSection(sample_rate=16000, frame_ms=32),
        models=ModelsSection(
            llm=LlmModelConfig(
                base_url="http://127.0.0.1:8081/v1",
                routing_mode="native_tools",
                use_template_replies=False,
            )
        ),
        integrations=IntegrationsSection(
            caldav=CalDavIntegrationConfig(
                enabled=caldav_enabled,
                url="https://caldav.example.org/calendars/denis/work/",
                username="denis",
            ),
            web_search=WebSearchIntegrationConfig(
                enabled=True,
                provider=web_provider,  # type: ignore[arg-type]
                searxng_url=searxng_url,
            ),
        ),
    )
    db = Database(tmp_path / "assistant.db")
    db.init_schema()
    hw = MockHardware(offline=offline)
    repo = StorageRepository(db)
    gate = PrivacyGate(
        hardware=hw,
        repository=repo,
        transport=httpx.MockTransport(net_handler or (lambda _r: httpx.Response(200, text="ok"))),
    )
    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(llm_handler))
    return VoiceAssistantOrchestrator(
        cfg,
        db=db,
        hardware=hw,
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=DummyWakeWord(),
        vad=EnergyVad(),
        stt=DummyStt(),
        diarizer=SingleSpeakerDiarizer(),
        tts=DummyTts(),
        llm_client=llm,
        privacy_gate=gate,
    )


@pytest.mark.asyncio
async def test_sprint3_dod_search_memory_about_ivan_meeting(tmp_path: Path) -> None:
    """DoD #1: Voice question about past meeting with Ivan retrieves SQLite RAG & answers."""
    turn = 0
    tool_result_seen: dict = {}

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        nonlocal turn, tool_result_seen
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        if turn == 1:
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
                                        "id": "call_mem_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_memory",
                                            "arguments": json.dumps(
                                                {
                                                    "query": "договорённости с Иваном",
                                                    "source_filter": "meetings",
                                                    "top_k": 3,
                                                },
                                                ensure_ascii=False,
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        # Inspect tool result passed back to Qwen3
        tool_msg = next(m for m in body["messages"] if m["role"] == "tool")
        tool_result_seen = json.loads(tool_msg["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "На прошлой встрече с Иваном вы договорились подписать "
                                "контракт до пятницы и отправить обновлённую смету."
                            ),
                        },
                    }
                ]
            },
        )

    orch = _make_orchestrator(tmp_path, llm_handler=_mock_llama)
    # Index past meeting summary into HybridRagStore
    orch.rag_store.index_chunk(
        source_type="meeting_summary",
        source_id="meeting-ivan-1",
        title="Встреча с Иваном Петровым",
        content="Договорились с Иваном подписать контракт до пятницы и отправить смету.",
        metadata={"date": "2026-12-20", "speakers": ["Иван Петров"]},
    )

    reply = await orch.agent.handle_utterance(
        "О чём мы договорились с Иваном на прошлой встрече?"
    )
    await orch.stop_background_workers()

    assert reply.handled_by == "llm"
    assert tool_result_seen["ok"] is True
    assert tool_result_seen["count"] >= 1
    assert "контракт" in tool_result_seen["results"][0]["content"]
    assert "пятницы" in reply.text


@pytest.mark.asyncio
async def test_sprint3_dod_offline_mode_blocks_web_search_and_logs_audit(tmp_path: Path) -> None:
    """DoD #2: OFFLINE_MODE blocks web_search, logs blocked_offline, and surfaces in Web UI."""
    turn = 0
    tool_result_seen: dict = {}

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        nonlocal turn, tool_result_seen
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        if turn == 1:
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
                                        "id": "call_ws_1",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": json.dumps(
                                                {"query": "погода в Москве сегодня"},
                                                ensure_ascii=False,
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        tool_msg = next(m for m in body["messages"] if m["role"] == "tool")
        tool_result_seen = json.loads(tool_msg["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Сейчас включён офлайн-режим, поэтому веб-поиск недоступен.",
                        },
                    }
                ]
            },
        )

    orch = _make_orchestrator(tmp_path, llm_handler=_mock_llama, offline=True)
    reply = await orch.agent.handle_utterance("Какая погода в Москве сегодня?")

    assert tool_result_seen["ok"] is False
    assert tool_result_seen["blocked_offline"] is True
    assert "офлайн" in reply.text.lower()

    # Audit log must contain blocked_offline and render on /privacy + /api/privacy/audit
    app = create_app(orch)
    client = TestClient(app)
    audit_json = client.get("/api/privacy/audit?decision=blocked_offline").json()["items"]
    assert len(audit_json) == 1
    assert audit_json[0]["module"] == "web_search"
    assert audit_json[0]["decision"] == "blocked_offline"
    assert audit_json[0]["payload_preview"] == "погода в Москве сегодня"

    privacy_html = client.get("/privacy?decision=blocked_offline")
    assert privacy_html.status_code == 200
    assert "blocked_offline" in privacy_html.text
    assert "погода в Москве сегодня" in privacy_html.text

    await orch.stop_background_workers()


@pytest.mark.asyncio
async def test_notes_action_items_caldav_and_web_search_tools(tmp_path: Path) -> None:
    db = Database(tmp_path / "tools.db")
    db.init_schema()
    repo = StorageRepository(db)
    hw = MockHardware(offline=False)

    # 1. CalDAV create + list through PrivacyGate
    caldav_requests: list[tuple[str, str]] = []

    def _mock_caldav(request: httpx.Request) -> httpx.Response:
        caldav_requests.append((request.method, str(request.url)))
        if request.method == "PUT":
            assert "BEGIN:VEVENT" in request.content.decode("utf-8")
            assert "SUMMARY:Созвон по бюджету" in request.content.decode("utf-8")
            return httpx.Response(201)
        if request.method == "REPORT":
            xml_resp = """<?xml version="1.0" encoding="utf-8"?>
            <D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
              <D:response>
                <D:propstat>
                  <D:prop>
                    <C:calendar-data>BEGIN:VCALENDAR
BEGIN:VEVENT
UID:ev-1@test
DTSTART:20261225T120000Z
DTEND:20261225T130000Z
SUMMARY:Созвон по бюджету
END:VEVENT
END:VCALENDAR</C:calendar-data>
                  </D:prop>
                </D:propstat>
              </D:response>
            </D:multistatus>"""
            return httpx.Response(207, text=xml_resp)
        return httpx.Response(404)

    gate_cal = PrivacyGate(
        hardware=hw,
        repository=repo,
        transport=httpx.MockTransport(_mock_caldav),
    )
    cal_tool = CalDavCalendarTool(
        CalDavIntegrationConfig(
            enabled=True,
            url="https://caldav.example.org/calendars/denis/work/",
            username="denis",
        ),
        privacy_gate=gate_cal,
    )
    created_ev = await cal_tool.create_event(
        {
            "summary": "Созвон по бюджету",
            "start_iso": "2026-12-25T15:00:00+03:00",
            "duration_minutes": 45,
            "attendees": ["ivan@example.org"],
        }
    )
    assert created_ev["ok"] is True
    listed_ev = await cal_tool.list_events({"start_date": "2026-12-25", "end_date": "2026-12-26"})
    assert listed_ev["ok"] is True
    assert listed_ev["count"] == 1
    assert listed_ev["events"][0]["summary"] == "Созвон по бюджету"
    await gate_cal.aclose()

    # 2. WebSearch DuckDuckGo HTML + SearXNG JSON through PrivacyGate
    ddg_html = """
    <div class="result">
      <a class="result__a" href="https://example.org/weather">Погода в Москве</a>
      <a class="result__snippet">Облачно, минус 4 градуса.</a>
    </div>
    """
    gate_ddg = PrivacyGate(
        hardware=hw,
        repository=repo,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=ddg_html)),
    )
    ddg_tool = WebSearchTool(
        WebSearchIntegrationConfig(enabled=True, provider="duckduckgo"),
        privacy_gate=gate_ddg,
    )
    ddg_res = await ddg_tool.execute({"query": "погода Москва", "max_results": 3})
    assert ddg_res["ok"] is True
    assert ddg_res["results"][0]["title"] == "Погода в Москве"
    assert "минус 4" in ddg_res["results"][0]["snippet"]
    await gate_ddg.aclose()

    gate_sx = PrivacyGate(
        hardware=hw,
        repository=repo,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={"results": [{"title": "Курс USD", "content": "92 руб.", "url": "http://x"}]},
            )
        ),
    )
    sx_tool = WebSearchTool(
        WebSearchIntegrationConfig(
            enabled=True,
            provider="searxng",
            searxng_url="http://127.0.0.1:8888",
        ),
        privacy_gate=gate_sx,
    )
    sx_res = await sx_tool.execute({"query": "курс доллара"})
    assert sx_res["ok"] is True
    assert sx_res["provider"] == "searxng"
    assert sx_res["results"][0]["title"] == "Курс USD"
    await gate_sx.aclose()

    # 3. NotesTool + ActionItemsTool + /api/memory/search HTMX endpoint
    orch = _make_orchestrator(
        tmp_path / "orch",
        llm_handler=lambda _r: httpx.Response(200, json={"choices": []}),
    )
    note_res = orch.tool_registry.notes_tool.execute(
        {
            "title": "Идея по архитектуре",
            "content": "Использовать sqlite-vec и FTS5 для гибридного поиска.",
            "tags": ["RAG", "SQLite"],
        }
    )
    assert note_res["ok"] is True
    assert len(list((tmp_path / "orch" / "obsidian").glob("*.md"))) == 1

    ai_create = orch.tool_registry.action_items_tool.execute(
        {"action": "create", "title": "Подготовить демо", "assignee": "Денис"}
    )
    assert ai_create["ok"] is True
    ai_list = orch.tool_registry.action_items_tool.execute({"action": "list_open"})
    assert ai_list["count"] == 1
    ai_done = orch.tool_registry.action_items_tool.execute(
        {"action": "complete", "task_id": ai_create["task_id"]}
    )
    assert ai_done["status"] == "done"

    app = create_app(orch)
    client = TestClient(app)
    rag_resp = client.get(
        "/api/memory/search?q=sqlite-vec&source_filter=notes",
        headers={"HX-Request": "true"},
    )
    assert rag_resp.status_code == 200
    assert "Идея по архитектуре" in rag_resp.text
    await orch.stop_background_workers()
