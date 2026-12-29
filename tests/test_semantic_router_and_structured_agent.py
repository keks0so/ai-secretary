from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pytest

from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from brain.rag import BaseEmbedder
from brain.reply_templates import render_template_reply
from brain.semantic_router import SemanticToolFilter, build_structured_routing_schema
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
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit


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


class PrefixTrackingEmbedder(BaseEmbedder):
    """Records exact E5 prefixes while scoring topic keywords orthogonally."""

    def __init__(self) -> None:
        self.seen: list[str] = []
        self._axes = {
            "заметк": 0,
            "мысл": 0,
            "договор": 1,
            "памят": 1,
            "протокол": 1,
            "задач": 2,
            "поручен": 2,
            "календар": 3,
            "расписан": 3,
            "погод": 4,
            "интернет": 4,
            "курс": 4,
            "музык": 5,
            "джаз": 5,
            "spotify": 5,
            "таймер": 6,
            "напомн": 6,
        }

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.seen.extend(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for idx, raw in enumerate(texts):
            lower = raw.lower()
            for kw, axis in self._axes.items():
                if kw in lower:
                    out[idx, axis] += 1.0
        return out


def test_semantic_tool_filter_narrows_candidates_with_e5_prefixes() -> None:
    embedder = PrefixTrackingEmbedder()
    router = SemanticToolFilter(embedder, top_k=3, threshold=0.25)

    hits_mem = router.select_tools("О чём мы договорились с Иваном, найди в памяти")
    assert len(hits_mem) <= 3
    assert hits_mem[0].name == "search_memory"
    # Verify E5 passage & query prefixes were respected
    assert any(s.startswith("passage: ") for s in embedder.seen)
    assert embedder.seen[-1] == "query: О чём мы договорились с Иваном, найди в памяти"

    hits_music = router.select_tools("Включи джаз на Spotify")
    assert hits_music[0].name == "control_media"

    # Unrelated chit-chat returns empty list -> 0 tool schemas sent to LLM
    hits_chat = router.select_tools("Расскажи про квантовую физику")
    assert hits_chat == []


def test_build_structured_routing_schema_constrains_only_selected_tools() -> None:
    schema = build_structured_routing_schema(["create_note", "search_memory"])
    assert schema["name"] == "assistant_route"
    assert schema["strict"] is True
    branches = schema["schema"]["oneOf"]
    assert len(branches) == 3  # direct_reply + 2 tools
    assert branches[0]["properties"]["action"]["const"] == "direct_reply"
    tool_consts = [b["properties"]["tool_name"]["const"] for b in branches[1:]]
    assert tool_consts == ["create_note", "search_memory"]
    assert all(b["additionalProperties"] is False for b in branches)
    for b in branches[1:]:
        assert "needs_reasoning" in b["properties"]
        assert "needs_reasoning" in b["required"]


def test_reply_templates_for_deterministic_and_synthesis_tools() -> None:
    note_tmpl = render_template_reply(
        "create_note", {"title": "Идея"}, {"ok": True, "title": "Идея"}
    )
    assert note_tmpl == ("Записал заметку «Идея».", False)
    assert render_template_reply(
        "create_calendar_event",
        {"summary": "Синк", "start_iso": "2026-12-29T15:00:00+03:00"},
        {"ok": True, "summary": "Синк", "start_iso": "2026-12-29T15:00:00+03:00"},
    ) == ("Создал встречу «Синк» на 29.12 в 15:00.", False)
    assert render_template_reply(
        "control_media", {"action": "play", "query": "джаз"}, {"ok": True}
    ) == ("Включаю джаз.", False)
    assert render_template_reply("control_media", {"action": "pause"}, {"ok": True}) == ("", True)
    # search_memory & online web_search must return None so LLM synthesizes a spoken answer
    assert (
        render_template_reply("search_memory", {"query": "Иван"}, {"ok": True, "results": []})
        is None
    )
    assert (
        render_template_reply("web_search", {"query": "погода"}, {"ok": True, "results": []})
        is None
    )
    # Offline blocked tool gets instant template reply without 2nd LLM pass
    offline_tmpl = render_template_reply(
        "web_search", {"query": "погода"}, {"ok": False, "blocked_offline": True}
    )
    assert offline_tmpl == ("Включён офлайн-режим, выход в интернет заблокирован.", False)


def _make_structured_orch(
    tmp_path: Path,
    *,
    llm_handler,
    net_handler=None,
    offline: bool = False,
) -> VoiceAssistantOrchestrator:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32),
        models=ModelsSection(
            llm=LlmModelConfig(
                base_url="http://127.0.0.1:8081/v1",
                routing_mode="structured_output",
                semantic_filter_min_tools=1,
                semantic_tool_top_k=3,
                semantic_tool_threshold=0.22,
                use_template_replies=True,
            ),
            embeddings=EmbeddingsModelConfig(model_path=tmp_path / "no_onnx_model"),
        ),
        integrations=IntegrationsSection(
            caldav=CalDavIntegrationConfig(
                enabled=True,
                url="https://caldav.example.org/calendars/denis/",
                username="denis",
            ),
            music_assistant=MusicAssistantIntegrationConfig(
                enabled=True,
                base_url="http://127.0.0.1:8095",
                default_player_id="desk_speaker",
            ),
        ),
    )
    db = Database(tmp_path / "structured.db")
    db.init_schema()
    hw = MockHardware(offline=offline)
    repo = StorageRepository(db)
    gate = PrivacyGate(
        hardware=hw,
        repository=repo,
        transport=httpx.MockTransport(net_handler or (lambda _r: httpx.Response(201, text="ok"))),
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
async def test_structured_output_create_note_uses_single_llm_call_and_filtered_schema(
    tmp_path: Path,
) -> None:
    captured_requests: list[dict] = []

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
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
                                    "tool_name": "create_note",
                                    "arguments": {
                                        "title": "Идея по архитектуре",
                                        "content": "Использовать SemanticToolFilter на e5-small",
                                        "tags": ["архитектура"],
                                    },
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            },
        )

    orch = _make_structured_orch(tmp_path, llm_handler=_mock_llama)
    reply = await orch.agent.handle_utterance("Запиши заметку про идею по архитектуре на e5-small")
    await orch.stop_background_workers()

    # Strictly 1 LLM call (no 2nd LLM synthesis pass!)
    assert reply.llm_calls == 1
    assert reply.used_template_reply is True
    assert reply.text == "Записал заметку «Идея по архитектуре»."
    assert len(captured_requests) == 1

    # Verify strict GBNF json_schema was passed with <= 3 filtered tools (not all 9!)
    req = captured_requests[0]
    assert "tools" not in req
    assert req["response_format"]["type"] == "json_schema"
    branches = req["response_format"]["json_schema"]["schema"]["oneOf"]
    assert 2 <= len(branches) <= 4  # direct_reply + 1..3 tools
    assert "create_note" in reply.selected_tools
    assert len(orch.repo.list_notes()) == 1


@pytest.mark.asyncio
async def test_structured_output_rag_search_runs_two_passes_and_chitchat_runs_one(
    tmp_path: Path,
) -> None:
    captured_requests: list[dict] = []

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        if "response_format" in body:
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
                                        "tool_name": "search_memory",
                                        "arguments": {
                                            "query": "договорённости с Иваном",
                                            "top_k": 3,
                                        },
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ]
                },
            )
        # Either synthesis pass after search_memory OR pure chitchat direct answer
        if len(captured_requests) == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "С Иваном договорились подписать контракт до пятницы.",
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
                            "content": "Квантовая запутанность связывает состояния частиц.",
                        },
                    }
                ]
            },
        )

    orch = _make_structured_orch(tmp_path, llm_handler=_mock_llama)
    orch.rag_store.index_chunk(
        source_type="meeting_summary",
        source_id="m-ivan",
        title="Встреча с Иваном",
        content="Договорились подписать контракт до пятницы.",
    )

    # 1. RAG search -> 1st pass structured route + 2nd pass spoken synthesis
    rag_reply = await orch.agent.handle_utterance(
        "О чём мы договорились с Иваном на прошлой встрече?"
    )
    assert rag_reply.llm_calls == 2
    assert rag_reply.used_template_reply is False
    assert "пятницы" in rag_reply.text

    # 2. Pure chit-chat (no tool matches threshold) -> 1 LLM pass with NO json_schema overhead
    chat_reply = await orch.agent.handle_utterance(
        "Объясни квантовую запутанность простыми словами"
    )
    await orch.stop_background_workers()

    assert chat_reply.llm_calls == 1
    assert chat_reply.selected_tools == []
    assert "response_format" not in captured_requests[-1]
    assert "запутанность" in chat_reply.text


@pytest.mark.asyncio
async def test_structured_output_offline_web_search_single_pass_and_audit(tmp_path: Path) -> None:
    def _mock_llama(request: httpx.Request) -> httpx.Response:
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
                                    "tool_name": "web_search",
                                    "arguments": {"query": "курс доллара сегодня"},
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            },
        )

    orch = _make_structured_orch(tmp_path, llm_handler=_mock_llama, offline=True)
    reply = await orch.agent.handle_utterance("Какой сегодня курс доллара?")
    audit = orch.repo.list_privacy_audit(decision="blocked_offline")
    await orch.stop_background_workers()

    assert reply.llm_calls == 1
    assert reply.used_template_reply is True
    assert "офлайн" in reply.text.lower()
    assert len(audit) == 1
    assert audit[0].module == "web_search"


@pytest.mark.asyncio
async def test_local_calendar_fallback_works_without_caldav_server(tmp_path: Path) -> None:
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32),
        models=ModelsSection(
            llm=LlmModelConfig(
                base_url="http://127.0.0.1:8081/v1",
                routing_mode="structured_output",
                use_template_replies=True,
            )
        ),
    )

    def _mock_llama(request: httpx.Request) -> httpx.Response:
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
                                    "tool_name": "create_calendar_event",
                                    "arguments": {
                                        "summary": "Встреча с Иваном",
                                        "start_iso": "2026-12-29T15:00:00+03:00",
                                        "duration_minutes": 60,
                                    },
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            },
        )

    db = Database(tmp_path / "local_cal.db")
    db.init_schema()
    hw = MockHardware(offline=True)
    repo = StorageRepository(db)
    gate = PrivacyGate(
        hardware=hw,
        repository=repo,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )
    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_mock_llama))
    orch = VoiceAssistantOrchestrator(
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

    reply = await orch.agent.handle_utterance(
        "Поставь встречу с Иваном в календаре на завтра 15:00"
    )
    events = orch.repo.list_calendar_events()
    listed = await orch.tool_registry.calendar_tool.list_events(
        {"start_date": "2026-12-29", "end_date": "2026-12-29"}
    )
    await orch.stop_background_workers()

    assert reply.llm_calls == 1
    assert reply.used_template_reply is True
    assert "Встреча с Иваном" in reply.text
    assert len(events) == 1
    assert events[0].source == "local"
    assert listed["ok"] is True and listed["count"] == 1
