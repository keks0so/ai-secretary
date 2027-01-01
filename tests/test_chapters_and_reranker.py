from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from brain.chaptering import segment_meeting_into_chapters
from brain.llm_client import LlamaServerClient
from brain.meeting_processor import MeetingPostProcessor
from brain.rag import HybridRagStore, LocalFallbackEmbedder
from brain.reranker import BaseReranker, LexicalOverlapReranker, create_reranker
from config import AppConfig, AppSection, LlmModelConfig, ModelsSection, RerankerModelConfig
from storage.db import Database
from storage.repositories import MeetingSegmentRecord, StorageRepository


class _ReverseScoreReranker(BaseReranker):
    """Test double that boosts passages containing a target keyword."""

    def __init__(self, target: str) -> None:
        self.target = target.lower()

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        return [0.99 if self.target in p.lower() else 0.05 for p in passages]


def test_semantic_chaptering_detects_topic_boundary() -> None:
    embedder = LocalFallbackEmbedder()
    segments: list[MeetingSegmentRecord] = []
    # First 6 segments about accounting system Profit & 1C, next 6 about procurement & 168 decree
    for i in range(1, 7):
        segments.append(
            MeetingSegmentRecord(
                id=i,
                meeting_id="m1",
                seq_num=i,
                speaker_key="Room_1",
                display_name="Спикер 1",
                channel="room",
                start_ms=(i - 1) * 10000,
                end_ms=i * 10000,
                raw_text=(
                    "Обсуждаем учётную систему Профит и отсутствие 1С для распределения затрат "
                    "по цехам и себестоимости продукции. "
                )
                * 2,
                clean_text=None,
                confidence=0.95,
            )
        )
    for i in range(7, 13):
        segments.append(
            MeetingSegmentRecord(
                id=i,
                meeting_id="m1",
                seq_num=i,
                speaker_key="Room_1",
                display_name="Спикер 1",
                channel="room",
                start_ms=(i - 1) * 10000 + 3000,  # 3s pause at boundary i=7
                end_ms=i * 10000 + 3000,
                raw_text=(
                    "Обсуждаем 168 постановление по закупкам, лимит 1000 базовых величин и "
                    "формат обучения у одного источника без тендера с сертификатами. "
                )
                * 2,
                clean_text=None,
                confidence=0.95,
            )
        )

    chapters = segment_meeting_into_chapters(
        segments,
        embedder=embedder,
        target_chapter_tokens=600,
        min_chapter_tokens=300,
        max_chapter_tokens=900,
        window_size=3,
    )
    assert len(chapters) == 2
    assert chapters[0].chapter_index == 1
    assert chapters[1].chapter_index == 2
    # Must split right around the genuine topic shift (segment 6 -> 7)
    assert chapters[0].segments[-1].id in {6, 7}
    assert chapters[1].start_ms >= chapters[0].end_ms


def test_reranker_refines_hybrid_and_scoped_rag_order(tmp_path: Path) -> None:
    db = Database(tmp_path / "rerank.db")
    db.init_schema()
    emb = LocalFallbackEmbedder()
    reranker = _ReverseScoreReranker(target="профит")
    rag = HybridRagStore(db, embedder=emb, reranker=reranker, rerank_candidates_k=10)

    rag.index_chunk(
        source_type="meeting_segment",
        source_id="m1",
        title="Встреча",
        content="Общая вода про оптимизацию затрат и учётную систему компании.",
        metadata={"date": "2026-12-28", "start_ms": 0},
    )
    rag.index_chunk(
        source_type="meeting_chapter",
        source_id="m1",
        title="Встреча — Глава 1",
        content="Суть: клиент использует учётную систему Профит вместо 1С.",
        metadata={"date": "2026-12-28", "start_ms": 10000},
    )
    rag.index_chunk(
        source_type="meeting_segment",
        source_id="m1",
        title="Встреча",
        content="Ещё немного про оптимизацию затрат и управление проектом.",
        metadata={"date": "2026-12-28", "start_ms": 20000},
    )

    hits = rag.search("учётная система", top_k=2, source_filter="meetings")
    assert len(hits) == 2
    assert hits[0].source_type == "meeting_chapter"
    assert "Профит" in hits[0].content

    scoped = rag.search_within_source(
        "m1",
        "учётная система",
        source_types=("meeting_chapter", "meeting_segment"),
        top_k=2,
        use_reranker=True,
    )
    assert len(scoped) == 2
    assert "Профит" in scoped[0].content

    # Missing model dir gracefully returns None without raising
    assert create_reranker(RerankerModelConfig(model_path=tmp_path / "missing")) is None
    lex = LexicalOverlapReranker()
    scores = lex.score_pairs("система Профит", ["учётная система Профит", "погода в Минске"])
    assert scores[0] > scores[1]


@pytest.mark.asyncio
async def test_denoised_chapter_cards_and_contextual_rag_headers(tmp_path: Path) -> None:
    db = Database(tmp_path / "chapters.db")
    db.init_schema()
    emb = LocalFallbackEmbedder()
    rag = HybridRagStore(db, embedder=emb, reranker=LexicalOverlapReranker())
    repo = StorageRepository(db)
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        models=ModelsSection(llm=LlmModelConfig(summary_chunk_tokens=3000, summary_thinking=False)),
    )

    m = repo.create_meeting(
        title="Тест глав",
        started_at="2026-12-28T17:45:00+03:00",
        audio_path=str(tmp_path / "m.wav"),
        status="summarizing",
    )
    repo.add_segment(
        m.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=0,
        end_ms=15000,
        raw_text="Работаем на учётной системе Профит, это не 1С.",
    )
    repo.add_segment(
        m.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=15000,
        end_ms=30000,
        raw_text="За выходные подготовим программу обучения, старт в январе.",
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        name = body["response_format"]["json_schema"]["name"]
        if name == "meeting_map_block":
            content = {
                "chapter_title": "Учётная система Профит и программа обучения",
                "chapter_summary": (
                    "Клиент использует систему Профит вместо 1С; "
                    "программу обучения подготовят за выходные."
                ),
                "entities": ["Профит", "1С", "программа обучения"],
                "key_facts": [
                    {
                        "category": "constraint",
                        "fact": "Учётная система клиента — Профит (не 1С)",
                        "status": "confirmed",
                        "quote": "Работаем на учётной системе Профит, это не 1С",
                    }
                ],
                "decisions": ["Подготовить программу обучения за выходные"],
                "action_items": [],
                "open_questions": [],
            }
        elif name == "meeting_key_facts":
            content = {
                "key_facts": [
                    {
                        "category": "constraint",
                        "fact": "Учётная система клиента — Профит (не 1С)",
                        "status": "confirmed",
                        "quote": "Работаем на учётной системе Профит, это не 1С",
                    },
                    {
                        "category": "deadline",
                        "fact": "Программу обучения подготовят за выходные, старт в январе",
                        "status": "confirmed",
                        "quote": "За выходные подготовим программу обучения, старт в январе",
                    },
                ]
            }
        else:
            content = {
                "title": "Учётная система Профит и запуск обучения",
                "executive_summary": (
                    "Обсудили учётную систему Профит (не 1С) и подготовку программы обучения "
                    "за выходные со стартом в январе."
                ),
                "key_facts": [],
                "topics": [
                    {"topic": "Учётная система", "summary": "Система Профит вместо 1С."},
                ],
                "decisions": ["Подготовить программу обучения за выходные"],
                "action_items": [],
                "open_questions": [],
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(content, ensure_ascii=False),
                        },
                    }
                ]
            },
        )

    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_handler))
    proc = MeetingPostProcessor(cfg, repository=repo, llm_client=llm, rag_store=rag)
    ready = await proc.process_meeting(m.id)
    await llm.aclose()

    assert ready.status == "ready"
    assert ready.summary_json is not None
    assert len(ready.summary_json.get("chapters") or []) == 1
    assert "Профит" in ready.summary_json["chapters"][0]["entities"]
    assert ready.summary_md and "## Главы встречи" in ready.summary_md

    # Verify BOTH meeting_chapter AND contextualized meeting_segment chunks exist in SQLite!
    with db.connection() as conn:
        rows = conn.execute(
            "SELECT source_type, content FROM rag_chunks WHERE source_id = ?",
            (m.id,),
        ).fetchall()
    by_type = {r["source_type"]: r["content"] for r in rows}
    assert "meeting_chapter" in by_type
    assert "Сущности: Профит" in by_type["meeting_chapter"]
    assert "meeting_segment" in by_type
    # Contextual Retrieval header MUST wrap the raw segment!
    assert by_type["meeting_segment"].startswith(
        "[Глава 1: Учётная система Профит и программа обучения"
    )

    # Verify deterministic entity grounding strips phantom glossary terms (Kubernetes/Obsidian)
    from brain.meeting_processor import filter_grounded_entities, strip_ungrounded_years

    grounded = filter_grounded_entities(
        ["Kubernetes", "Obsidian", "Профит", "1С", "168-е постановление"],
        "Работаем на учётной системе Профит (не 1С) по 168-му постановлению.",
    )
    assert grounded == ["Профит", "1С", "168-е постановление"]

    # Verify ungrounded ISO date doesn't leave orphan '-04-15'
    assert "-04-15" not in strip_ungrounded_years(
        "К 2027-04-15 сделаем модель, старт в январе 2024 года.",
        "старт в январе",
    )


@pytest.mark.asyncio
async def test_dual_scale_lora_toggles_between_routing_and_meeting_synthesis(
    tmp_path: Path,
) -> None:
    from audio.hardware import MockHardware
    from brain.agent import VoiceAgentLoop
    from tools.timers import TimerManager

    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        models=ModelsSection(
            llm=LlmModelConfig(
                lora_path=tmp_path / "adapter.gguf",
                lora_routing_scale=0.0,
                lora_synthesis_scale=0.75,
                use_structured_router=True,
                use_template_replies=False,
            )
        ),
    )

    recorded_scales: list[float] = []
    chat_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        if request.url.path == "/lora-adapters":
            body = json.loads(request.content.decode("utf-8"))
            recorded_scales.append(float(body[0]["scale"]))
            return httpx.Response(200, json={"ok": True})
        chat_calls += 1
        if chat_calls == 1:
            content = json.dumps(
                {
                    "action": "tool_call",
                    "tool_name": "search_memory",
                    "arguments": {"query": "учётная система", "source_filter": "meetings"},
                    "needs_reasoning": True,
                },
                ensure_ascii=False,
            )
        else:
            content = "Клиент работает на системе Профит, а не на 1С."
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ]
            },
        )

    db = Database(tmp_path / "lora.db")
    db.init_schema()
    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_handler))
    agent = VoiceAgentLoop(
        cfg,
        llm_client=llm,
        timer_manager=TimerManager(db),
        hardware=MockHardware(),
        tool_executors={
            "search_memory": lambda args: {
                "ok": True,
                "query": args.get("query", ""),
                "count": 1,
                "results": [
                    {
                        "source_type": "meeting_segment",
                        "content": "Работаем на системе Профит, не 1С.",
                    }
                ],
            }
        },
    )
    res = await agent.handle_utterance("На какой системе работает клиент?")
    await llm.aclose()

    assert "Профит" in res.text
    # Pass 1 (routing) MUST force Base 0.0; Pass 2 (search_memory synthesis) MUST switch to 0.75!
    assert recorded_scales == [0.0, 0.75]


def test_memory_context_compaction_prunes_tail_noise_and_dedups_facts(tmp_path: Path) -> None:
    from brain.agent import VoiceAgentLoop
    from tools.memory import MemorySearchTool, _deduplicate_facts

    # Near-duplicate facts should collapse so unique NDA/KP facts survive compact slicing
    deduped = _deduplicate_facts(
        [
            {"fact": "С января начнется работа по обучению", "status": "confirmed"},
            {"fact": "Работа по обучению начнется в январе", "status": "confirmed"},
            {"fact": "Подписать договор о неразглашении и направить КП", "status": "confirmed"},
        ]
    )
    assert len(deduped) == 2
    assert "неразглашении" in deduped[1]["fact"]

    db = Database(tmp_path / "compact.db")
    db.init_schema()
    emb = LocalFallbackEmbedder()
    reranker = _ReverseScoreReranker(target="профит")
    rag = HybridRagStore(db, embedder=emb, reranker=reranker, rerank_candidates_k=10)
    rag.index_chunk(
        source_type="meeting_segment",
        source_id="m1",
        title="Встреча",
        content="Спикер 1: Работаем на системе Профит, не 1С.",
        metadata={"date": "2026-12-28"},
    )
    rag.index_chunk(
        source_type="meeting_segment",
        source_id="m1",
        title="Встреча",
        content="Спикер 2: Система Профит локальная, без 1С тяжело сводить цеха.",
        metadata={"date": "2026-12-28"},
    )
    rag.index_chunk(
        source_type="meeting_chapter",
        source_id="m1",
        title="Встреча — Глава 2",
        content="Глава 2: Общий пересказ с шумом про 1С без точного названия.",
        metadata={"date": "2026-12-28"},
    )
    rag.index_chunk(
        source_type="meeting_segment",
        source_id="m1",
        title="Встреча",
        content="Совершенно посторонняя реплика про кофе и парковку.",
        metadata={"date": "2026-12-28"},
    )

    mem = MemorySearchTool(rag, repository=StorageRepository(db))
    out = mem.execute(
        {"query": "учётная система", "source_filter": "meetings", "sort_by": "relevance"}
    )
    assert len(out["results"]) == 2
    assert all(r["source_type"] == "meeting_segment" for r in out["results"])
    assert not out.get("low_confidence")

    # Plain-text synthesis formatting strips UUIDs and raw JSON keys
    rendered = VoiceAgentLoop._format_tool_output_for_synthesis("search_memory", out)
    assert "(прямая реплика, 2026-12-28)" in rendered
    assert "source_id" not in rendered
    assert "Профит" in rendered

    # Narrow source_filter='notes' with only low-score noise gracefully falls back to 'all'
    rag.index_chunk(
        source_type="note",
        source_id="n1",
        title="Список покупок",
        content="Купить молоко и хлеб вечером.",
        metadata={"date": "2026-12-28"},
    )
    out_fb = mem.execute(
        {"query": "Профит", "source_filter": "notes", "sort_by": "relevance"}
    )
    assert len(out_fb["results"]) >= 1
    assert "Профит" in out_fb["results"][0]["content"]

    # Generic recap meta-words under sort_by='newest' normalize to full recap (no bogus search)
    from tools.memory import _is_generic_recap_query

    assert _is_generic_recap_query("обсуждали") is True
    assert _is_generic_recap_query("прошлой встрече") is True
    assert _is_generic_recap_query("168 постановление") is False

