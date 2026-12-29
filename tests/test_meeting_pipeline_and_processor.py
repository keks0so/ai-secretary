from __future__ import annotations

import json
import wave
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pytest

from audio.capture import AudioFrame
from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from brain.meeting_processor import (
    MeetingPostProcessor,
    apply_glossary_replacements,
    split_segments_into_blocks,
)
from brain.rag import BaseEmbedder, HybridRagStore
from config import AppConfig, AppSection, AudioSection, LlmModelConfig, ModelsSection
from core.events import MeetingSegmentEvent
from core.state_machine import DeviceState
from main import VoiceAssistantOrchestrator
from storage.db import Database
from storage.repositories import GlossaryTermRecord
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult, WordTimestamp
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit


class NeverWakeWord(BaseWakeWordDetector):
    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        return None


class DummyTts(BaseTts):
    def synthesize(self, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(160, dtype=np.float32), sample_rate=16000)


class ChannelAwareStt(BaseTranscriber):
    engine_name = "channel_stt"

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        # Distinguish room (positive mean) vs remote (negative mean)
        mean_val = float(np.mean(audio))
        if mean_val >= 0:
            text = "Обновим диплой в кьюберниц до пятницы"
            words = [
                WordTimestamp("Обновим", 0.0, 0.2),
                WordTimestamp("диплой", 0.2, 0.4),
                WordTimestamp("в", 0.4, 0.5),
                WordTimestamp("кьюберниц", 0.5, 0.8),
                WordTimestamp("до", 0.8, 0.9),
                WordTimestamp("пятницы", 0.9, 1.2),
            ]
        else:
            text = "Отлично отправлю протокол в обсидиан"
            words = [
                WordTimestamp("Отлично", 0.0, 0.3),
                WordTimestamp("отправлю", 0.3, 0.6),
                WordTimestamp("протокол", 0.6, 0.9),
                WordTimestamp("в", 0.9, 1.0),
                WordTimestamp("обсидиан", 1.0, 1.3),
            ]
        return TranscriptionResult(
            text=text,
            words=words,
            language="ru",
            duration_sec=len(audio) / float(sample_rate),
            elapsed_sec=0.01,
            engine=self.engine_name,
        )


class SimpleEmbedder(BaseEmbedder):
    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            out[i, abs(hash(txt.lower()[:16])) % self.dim] = 1.0
        return out


@pytest.mark.asyncio
async def test_dual_channel_meeting_recording_and_map_reduce_post_processing(
    tmp_path: Path,
) -> None:
    obsidian_dir = tmp_path / "obsidian"
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path, obsidian_export_dir=obsidian_dir),
        audio=AudioSection(
            sample_rate=16000,
            frame_ms=32,
            loopback_device="BlackHole 2ch",
            meeting_chunk_target_sec=1,
            meeting_chunk_max_sec=2,
        ),
        models=ModelsSection(
            llm=LlmModelConfig(
                base_url="http://127.0.0.1:8081/v1",
                summary_chunk_tokens=30,  # Force multiple Map blocks + Reduce
                summary_thinking=False,
            )
        ),
    )

    llm_requests: list[dict] = []

    def _mock_llama(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_requests.append(body)
        schema_name = body["response_format"]["json_schema"]["name"]
        if schema_name == "meeting_map_block":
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
                                        "corrections": [],
                                        "topics": [
                                            {
                                                "topic": "Деплой Kubernetes",
                                                "summary": "Обсудили обновление деплоя до пятницы.",
                                            }
                                        ],
                                        "decisions": ["Обновить деплой в Kubernetes до пятницы"],
                                        "action_items": [
                                            {
                                                "title": "Обновить деплой в Kubernetes",
                                                "assignee": "Иван Петров",
                                                "due_date": "2026-12-25",
                                                "priority": "high",
                                                "source_quote": (
                                                    "Обновим деплой в Kubernetes до пятницы"
                                                ),
                                            }
                                        ],
                                        "open_questions": [],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ]
                },
            )
        # Reduce step (meeting_protocol)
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
                                    "title": "Синхронизация по деплою Kubernetes",
                                    "executive_summary": (
                                        "Команда согласовала обновление деплоя в Kubernetes "
                                        "до пятницы и экспорт протокола в Obsidian."
                                    ),
                                    "topics": [
                                        {
                                            "topic": "Инфраструктура",
                                            "summary": "Обновление кластера Kubernetes до пятницы.",
                                        }
                                    ],
                                    "decisions": ["Выкатить обновление Kubernetes до пятницы"],
                                    "action_items": [
                                        {
                                            "title": "Обновить деплой в Kubernetes",
                                            "assignee": "Иван Петров",
                                            "due_date": "2026-12-25",
                                            "priority": "high",
                                            "source_quote": (
                                                "Обновим деплой в Kubernetes до пятницы"
                                            ),
                                        }
                                    ],
                                    "open_questions": ["Нужно ли окно простоя?"],
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            },
        )

    db = Database(tmp_path / "meeting.db")
    db.init_schema()
    rag = HybridRagStore(db, embedder=SimpleEmbedder())
    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_mock_llama))

    orch = VoiceAssistantOrchestrator(
        cfg,
        db=db,
        hardware=MockHardware(),
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=NeverWakeWord(),
        vad=EnergyVad(),
        stt=ChannelAwareStt(),
        diarizer=SingleSpeakerDiarizer(),
        tts=DummyTts(),
        llm_client=llm,
        rag_store=rag,
    )

    # Seed glossary terms to verify STT distortion correction
    orch.repo.upsert_glossary_term("Kubernetes", aliases=["кьюберниц"], category="term")
    orch.repo.upsert_glossary_term("деплой", aliases=["диплой"], category="term")
    orch.repo.upsert_glossary_term("Obsidian", aliases=["обсидиан"], category="product")

    live_events: list[MeetingSegmentEvent] = []
    orch.event_bus.subscribe(MeetingSegmentEvent, lambda e: live_events.append(e))

    # 1. Start dual-channel meeting
    meeting = await orch.start_meeting(title="Тестовый созвон")
    assert orch.state_machine.state == DeviceState.MEETING_RECORDING
    assert meeting.audio_mode == "dual_channel"

    # Feed 0.4s of room & remote audio frames
    room_frame = AudioFrame(
        samples=np.full(1600, 0.2, dtype=np.float32), sample_rate=16000, channel="room"
    )
    remote_frame = AudioFrame(
        samples=np.full(1600, -0.2, dtype=np.float32), sample_rate=16000, channel="remote"
    )
    for _ in range(4):
        await orch.process_audio_frame(room_frame)
        await orch.process_audio_frame(remote_frame)

    # 2. Stop meeting -> flushes chunks, saves stereo WAV, returns to IDLE
    stopped = await orch.stop_meeting()
    assert stopped is not None
    assert orch.state_machine.state == DeviceState.IDLE
    assert Path(stopped.audio_path).exists()
    with wave.open(stopped.audio_path, "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 0

    assert len(live_events) == 2
    assert {e.speaker_key for e in live_events} == {"Room_1", "Remote_1"}

    # 3. Post-process queued meeting (glossary + Map-Reduce)
    queued_id = await orch.post_process_queue.get()
    assert queued_id == meeting.id
    processor = MeetingPostProcessor(
        cfg,
        repository=orch.repo,
        llm_client=llm,
        rag_store=rag,
        event_bus=orch.event_bus,
    )
    ready = await processor.process_meeting(queued_id)
    await llm.aclose()

    assert ready.status == "ready"
    assert ready.title == "Синхронизация по деплою Kubernetes"
    assert ready.summary_json is not None
    assert ready.summary_md is not None and "Инфраструктура" in ready.summary_md
    assert ready.exported_path is not None and Path(ready.exported_path).exists()

    # Verify glossary replacements applied to clean_text
    segs = orch.repo.list_segments(meeting.id)
    joined_clean = " ".join(s.text for s in segs)
    assert "Kubernetes" in joined_clean
    assert "деплой" in joined_clean
    assert "Obsidian" in joined_clean

    # Verify action item stored in SQLite
    items = orch.repo.list_action_items(meeting_id=meeting.id)
    assert len(items) == 1
    assert items[0].assignee == "Иван Петров"
    assert items[0].due_date == "2026-12-25"

    # Verify RAG indexed meeting summary & segments
    rag_hits = rag.search("Kubernetes", top_k=5)
    assert len(rag_hits) >= 1

    # Verify Map + Reduce + FactExtractor LLM calls used constrained json_schema and no-think
    schema_names = [r["response_format"]["json_schema"]["name"] for r in llm_requests]
    assert "meeting_map_block" in schema_names
    assert "meeting_protocol" in schema_names
    assert all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in llm_requests)


def test_glossary_and_block_splitter_helpers() -> None:
    terms = [
        GlossaryTermRecord(1, "Kubernetes", ["кубернетис", "кьюберниц"], "term", None),
        GlossaryTermRecord(2, "P&L", ["пи эн эль", "пл"], "term", None),
    ]
    fixed = apply_glossary_replacements("Надо сверить ПЛ и выкатить в кьюберниц.", terms)
    assert fixed == "Надо сверить P&L и выкатить в Kubernetes."

    # Verify overlap of 2 segments across blocks
    from storage.repositories import MeetingSegmentRecord

    fake_segs = [
        MeetingSegmentRecord(
            i,
            "m1",
            i,
            "Room_1",
            "Спикер 1",
            "room",
            i * 1000,
            (i + 1) * 1000,
            f"Реплика номер {i} " * 8,
            None,
            0.9,
        )
        for i in range(1, 9)
    ]
    blocks = split_segments_into_blocks(fake_segs, max_tokens=260, overlap_segments=2)
    assert len(blocks) >= 2
    assert len(blocks[0]) >= 3
    # Last 2 segments of block 0 must overlap with first 2 segments of block 1
    assert [s.id for s in blocks[0][-2:]] == [s.id for s in blocks[1][:2]]


@pytest.mark.asyncio
async def test_meeting_processor_indexes_segments_even_on_llm_timeout_and_hierarchical_reduce(
    tmp_path: Path,
) -> None:
    """Segments index in RAG before Map-Reduce, and long meetings reduce hierarchically."""
    db = Database(tmp_path / "long_meeting.db")
    db.init_schema()
    rag = HybridRagStore(db, embedder=SimpleEmbedder())
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        models=ModelsSection(llm=LlmModelConfig(summary_chunk_tokens=40, summary_thinking=False)),
    )

    from storage.repositories import StorageRepository

    repo = StorageRepository(db)
    m = repo.create_meeting(
        title="Длинное совещание по заводу",
        started_at="2026-12-28T15:00:00+03:00",
        audio_path=str(tmp_path / "long.wav"),
        status="summarizing",
    )
    for i in range(6):
        repo.add_segment(
            m.id,
            speaker_key="Room_1",
            channel="room",
            start_ms=i * 10000,
            end_ms=(i + 1) * 10000,
            raw_text=f"Обсуждаем маржинальность цементного завода и учёт затрат на этапе {i + 1}.",
        )

    # 1. Simulate ReadTimeout with empty message -> error_message must name ReadTimeout & RAG works!
    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    llm_fail = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_timeout_handler))
    proc_fail = MeetingPostProcessor(cfg, repository=repo, llm_client=llm_fail, rag_store=rag)
    failed = await proc_fail.process_meeting(m.id)
    await llm_fail.aclose()

    assert failed.status == "failed"
    assert failed.error_message and "ReadTimeout" in failed.error_message
    # Raw segments MUST already be searchable in RAG despite LLM failure!
    hits = rag.search("маржинальность цементного завода", top_k=3)
    assert len(hits) >= 1
    assert hits[0].source_id == m.id

    # 2. Now succeed with verbose Map outputs triggering hierarchical intermediate reduce
    seen_schemas: list[str] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        name = body["response_format"]["json_schema"]["name"]
        seen_schemas.append(name)
        if name == "meeting_map_block":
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
                                        "corrections": [],
                                        "topics": [
                                            {
                                                "topic": "Анализ маржинальности цементного завода",
                                                "summary": "Подробное обсуждение затрат " * 40,
                                            }
                                        ],
                                        "decisions": ["Внедрить учёт маржинальности по продуктам"],
                                        "action_items": [],
                                        "open_questions": [],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ]
                },
            )
        if name == "meeting_reduce_batch":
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
                                        "topics": [
                                            {
                                                "topic": "Маржинальность и затраты",
                                                "summary": "Сводка по учёту затрат на заводе.",
                                            }
                                        ],
                                        "decisions": ["Внедрить учёт маржинальности"],
                                        "action_items": [],
                                        "open_questions": [],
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
                            "content": json.dumps(
                                {
                                    "title": "Аудит учёта затрат на цементном заводе",
                                    "executive_summary": (
                                        "Обсудили учёт затрат и анализ маржинальности "
                                        "продукции цементного завода."
                                    ),
                                    "topics": [
                                        {
                                            "topic": "Маржинальность",
                                            "summary": "Автоматизация расчёта маржинальности.",
                                        }
                                    ],
                                    "decisions": ["Внедрить учёт маржинальности"],
                                    "action_items": [],
                                    "open_questions": [],
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            },
        )

    llm_ok = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_ok_handler))
    proc_ok = MeetingPostProcessor(cfg, repository=repo, llm_client=llm_ok, rag_store=rag)
    ready = await proc_ok.process_meeting(m.id)
    await llm_ok.aclose()

    assert ready.status == "ready"
    assert "meeting_reduce_batch" in seen_schemas
    assert "meeting_protocol" in seen_schemas


@pytest.mark.asyncio
async def test_key_facts_pipeline_rag_indexing_and_fact_aware_search_memory(
    tmp_path: Path,
) -> None:
    """Verify key_facts survive Map-Reduce, index as meeting_facts, and boost search_memory."""
    from storage.repositories import StorageRepository
    from tools.memory import MemorySearchTool

    db = Database(tmp_path / "facts.db")
    db.init_schema()
    rag = HybridRagStore(db, embedder=SimpleEmbedder())
    repo = StorageRepository(db)
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        models=ModelsSection(llm=LlmModelConfig(summary_chunk_tokens=400, summary_thinking=False)),
    )

    # Older meeting with legacy summary (no key_facts) to test fallback fact_highlights
    old_m = repo.create_meeting(
        title="Старая встреча без key_facts",
        started_at="2026-12-20T10:00:00+03:00",
        audio_path=str(tmp_path / "old.wav"),
        status="ready",
    )
    repo.update_meeting(
        old_m.id,
        summary_json={
            "title": old_m.title,
            "executive_summary": "Обсуждали общие вопросы по проекту.",
            "topics": [],
            "decisions": [],
            "action_items": [],
            "open_questions": [],
        },
        summary_md="## Резюме\n\nОбсуждали общие вопросы по проекту.",
    )
    rag.index_chunk(
        source_type="meeting_segment",
        source_id=old_m.id,
        title=old_m.title,
        content="Привет, как дела, давайте начинать разговор.",
        metadata={"date": "2026-12-20", "start_ms": 0},
    )
    rag.index_chunk(
        source_type="meeting_segment",
        source_id=old_m.id,
        title=old_m.title,
        content=(
            "Договорились подписать NDA до пятницы, бюджет ограничен лимитом 150 тысяч рублей, "
            "старт в январе."
        ),
        metadata={"date": "2026-12-20", "start_ms": 60000},
    )

    mem_tool = MemorySearchTool(rag, repository=repo, timezone="Europe/Moscow")

    # 1. Legacy meeting without key_facts -> search_memory automatically attaches fact_highlights!
    res_legacy = mem_tool.execute({"source_filter": "meetings", "sort_by": "newest", "query": ""})
    assert res_legacy["ok"] is True
    brief_old = res_legacy["latest_recorded_meetings"][0]
    assert brief_old["meeting_id"] == old_m.id
    assert brief_old.get("fact_highlights")
    assert any("150 тысяч" in h["excerpt"] for h in brief_old["fact_highlights"])

    # 2. Newer meeting processed with full key_facts Map-Reduce
    new_m = repo.create_meeting(
        title="Обсуждение договора",
        started_at="2026-12-28T17:45:00+03:00",
        audio_path=str(tmp_path / "new.wav"),
        status="summarizing",
    )
    repo.add_segment(
        new_m.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=0,
        end_ms=10000,
        raw_text="Подпишем NDA, затем за выходные подготовим программу, старт в январе.",
    )
    repo.add_segment(
        new_m.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=10000,
        end_ms=20000,
        raw_text="В рамках 1000 можно без тендера. Учётная система Профит, не 1С.",
    )

    def _facts_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        name = body["response_format"]["json_schema"]["name"]
        if name == "meeting_map_block":
            content = {
                "key_facts": [
                    {
                        "category": "commitment",
                        "fact": "Подписать NDA перед передачей данных и подготовкой КП",
                        "status": "confirmed",
                    },
                    {
                        "category": "deadline",
                        "fact": "Подготовить программу за выходные, старт в январе",
                        "status": "confirmed",
                    },
                ],
                "topics": [{"topic": "Договор и сроки", "summary": "NDA, КП и старт в январе."}],
                "decisions": ["Стартуем в январе после подписания NDA"],
                "action_items": [
                    {
                        "title": "Подготовить программу обучения",
                        "assignee": "Команда",
                        "due_date": "2027-01-05",
                        "priority": "high",
                        "source_quote": "за выходные подготовим программу",
                    }
                ],
                "open_questions": ["Точный состав группы"],
            }
        elif name == "meeting_key_facts":
            content = {
                "key_facts": [
                    {
                        "category": "metric",
                        "fact": "Ориентир по длительности программы — около 24 часов",
                        "status": "tentative",
                        "quote": "ориентир около 24 часов",
                    },
                    {
                        "category": "deadline",
                        "fact": (
                            "Программу подготовить за выходные, "
                            "старт проекта в январе 2024 года"
                        ),
                        "status": "confirmed",
                        "quote": "за выходные подготовим программу, старт в январе",
                    },
                    {
                        "category": "constraint",
                        "fact": (
                            "Порог закупки без тендера — 1000; "
                            "учётная система «Профит» (не 1С)"
                        ),
                        "status": "confirmed",
                        "quote": "В рамках 1000 можно без тендера. Учётная система Профит, не 1С.",
                    },
                ]
            }
        else:
            content = {
                "title": "Запуск проекта: NDA, сроки и условия",
                "executive_summary": (
                    "Договорились подписать NDA до передачи первичных данных, подготовить "
                    "программу за выходные и стартовать в январе. Закупки до 1000 возможны без "
                    "тендера, учёт ведётся в системе Профит."
                ),
                "key_facts": [],
                "topics": [
                    {"topic": "Запуск и условия", "summary": "NDA, Профит, старт в январе."}
                ],
                "decisions": ["Подписать NDA и направить КП с открытой калькуляцией"],
                "action_items": [
                    {
                        "title": "Подготовить программу обучения",
                        "assignee": "Команда",
                        "due_date": "2027-01-05",
                        "priority": "high",
                        "source_quote": "за выходные подготовим программу",
                    },
                    {
                        "title": "Проверить учётную систему",
                        "assignee": "Спикер 1",
                        "due_date": "31:15",  # Malformed timestamp must be sanitized to None!
                        "priority": "medium",
                        "source_quote": "учётная система Профит",
                    },
                ],
                "open_questions": ["Точный состав группы"],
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

    llm = LlamaServerClient(cfg.models.llm, transport=httpx.MockTransport(_facts_handler))
    proc = MeetingPostProcessor(cfg, repository=repo, llm_client=llm, rag_store=rag)
    ready_new = await proc.process_meeting(new_m.id)
    await llm.aclose()

    assert ready_new.status == "ready"
    assert ready_new.summary_md and "Ключевые факты, сроки и ограничения" in ready_new.summary_md
    assert "*(ориентир)*" in ready_new.summary_md
    # Ungrounded hallucinated year '2024 года' MUST be stripped while keeping 'в январе'
    assert "2024" not in ready_new.summary_md
    assert "в январе" in ready_new.summary_md
    # Malformed due_date '31:15' MUST be sanitized to None in SQLite
    saved_items = {a.title: a for a in repo.list_action_items(meeting_id=new_m.id)}
    assert saved_items["Подготовить программу обучения"].due_date == "2027-01-05"
    assert saved_items["Проверить учётную систему"].due_date is None

    # Verify dedicated meeting_facts chunk is searchable under source_filter='meetings'
    facts_hits = rag.search("тендера Профит", top_k=3, source_filter="meetings")
    assert any(h.source_type == "meeting_facts" and h.source_id == new_m.id for h in facts_hits)

    # 3. General query (empty query) -> returns confirmed key_facts FIRST + action_items
    res_general = mem_tool.execute({"source_filter": "meetings", "sort_by": "newest", "query": ""})
    brief_gen = res_general["latest_recorded_meetings"][0]
    assert brief_gen["meeting_id"] == new_m.id
    assert len(brief_gen["key_facts"]) == 3
    assert brief_gen["key_facts"][0]["status"] == "confirmed"
    assert brief_gen["key_facts"][-1]["status"] == "tentative"
    assert brief_gen["action_items"][0]["due_date"] == "2027-01-05"
    assert "fact_highlights" not in brief_gen

    # 4. Specific query on newest meeting -> places pinpoint `results` BEFORE meeting brief
    res_scoped = mem_tool.execute(
        {"source_filter": "meetings", "sort_by": "newest", "query": "учётная система Профит"}
    )
    keys_order = list(res_scoped.keys())
    assert keys_order.index("results") < keys_order.index("latest_recorded_meetings")
    assert all(r["source_id"] == new_m.id for r in res_scoped["results"])
    assert any("Профит" in r["content"] for r in res_scoped["results"])


