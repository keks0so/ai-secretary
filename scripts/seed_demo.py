#!/usr/bin/env python3
"""Seed realistic demo data into ./data/assistant.db for testing the Local Web UI.

Populates:
- 1 completed meeting with real playable WAV audio (tests/fixtures/meeting_3spk.wav),
  3 speakers, timestamped segments, structured protocol, and action items.
- 2 notes indexed into HybridRagStore (FTS5 + sqlite-vec).
- 3 glossary terms (Kubernetes, Obsidian, RAG).
- 2 Privacy Audit Log entries (1 allowed, 1 blocked_offline).

Safe to re-run: checks for an existing demo meeting ID before inserting duplicates.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from brain.rag import HybridRagStore, create_embedder
from config import load_config
from storage.db import Database
from storage.repositories import StorageRepository
from voice.meeting_pipeline import render_protocol_markdown

DEMO_MEETING_ID = "demo-meeting-alpha-0001"
REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_WAV = REPO_ROOT / "tests" / "fixtures" / "meeting_3spk.wav"


def seed_demo_data(config_path: Path | None = None) -> str:
    cfg = load_config(config_path)
    db = Database(cfg.db_path)
    db.init_schema()
    repo = StorageRepository(db)

    embedder = create_embedder(
        cfg.models.embeddings.model_path,
        dim=cfg.models.embeddings.dim,
        query_prefix=cfg.models.embeddings.query_prefix,
        passage_prefix=cfg.models.embeddings.passage_prefix,
    )
    rag = HybridRagStore(db, embedder=embedder, embedding_dim=cfg.models.embeddings.dim)

    if not repo.list_calendar_events(limit=1):
        repo.create_calendar_event(
            summary="Демо-встреча: обсуждение релиза Альфа",
            start_iso="2026-12-29T15:00:00+03:00",
            end_iso="2026-12-29T16:00:00+03:00",
            duration_minutes=60,
            description="Проверка локального календаря и голосового создания событий.",
            attendees=["Иван Петров", "Мария Козлова"],
            source="local",
        )

    existing = repo.get_meeting(DEMO_MEETING_ID)
    if existing is not None:
        print(f"Demo meeting already exists: /meetings/{existing.id}")
        return existing.id

    # 1. Copy playable WAV audio into data/audio/
    audio_dest = cfg.app.data_dir / "audio" / "demo_meeting_alpha.wav"
    audio_dest.parent.mkdir(parents=True, exist_ok=True)
    if FIXTURE_WAV.exists():
        shutil.copy2(FIXTURE_WAV, audio_dest)

    # 2. Create demo meeting with structured protocol
    meeting = repo.create_meeting(
        title="Синхронизация по проекту Альфа",
        started_at="2026-12-24T11:30:00+03:00",
        audio_path=str(audio_dest),
        audio_mode="dual_channel",
        status="ready",
        meeting_id=DEMO_MEETING_ID,
    )

    protocol = {
        "title": "Синхронизация по проекту Альфа",
        "executive_summary": (
            "Команда провела статус-встречу по релизу проекта Альфа. Бэкенд готов к "
            "нагрузочному тестированию, подтверждена проверка гибридного RAG и "
            "автоматический экспорт протоколов встреч в Obsidian."
        ),
        "topics": [
            {
                "topic": "Готовность бэкенда и нагрузочный тест",
                "summary": "Основной функционал завершён, требуется прогнать нагрузочный тест.",
            },
            {
                "topic": "Проверка гибридного RAG и экспорт протокола",
                "summary": "Проверить качество поиска FTS5 + sqlite-vec и выгрузку в Obsidian.",
            },
        ],
        "decisions": [
            "Провести нагрузочное тестирование бэкенда до пятницы",
            "Отправлять итоговые протоколы встреч в Obsidian в формате Markdown",
        ],
        "action_items": [
            {
                "title": "Прогнать нагрузочный тест бэкенда и проверить RAG",
                "assignee": "Алексей Смирнов",
                "due_date": "2026-12-25",
                "priority": "high",
                "source_quote": "остаётся прогнать нагрузочный тест и проверить RAG",
            },
            {
                "title": "Зафиксировать задачи и отправить протокол в Obsidian",
                "assignee": "Мария Козлова",
                "due_date": "2026-12-25",
                "priority": "medium",
                "source_quote": "я зафиксирую задачи и отправлю протокол в Obsidian",
            },
        ],
        "open_questions": [
            "Нужно ли расширять словарь глоссария перед пилотным созвоном с клиентом?",
        ],
    }
    summary_md = render_protocol_markdown(protocol)

    # 3. Add timestamped segments aligned with tests/fixtures/meeting_3spk.wav (~14.3s)
    repo.add_segment(
        meeting.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=0,
        end_ms=4200,
        raw_text="Первый спикер: начинаем синхронизацию по проекту Альфа.",
        clean_text="Начинаем синхронизацию по проекту Альфа.",
        confidence=0.96,
    )
    repo.add_segment(
        meeting.id,
        speaker_key="Room_2",
        channel="room",
        start_ms=4300,
        end_ms=9800,
        raw_text="Второй спикер: бэкинг готов, остаётся прогнать нагрузочный тест и проверить рэк.",
        clean_text="Бэкенд готов, остаётся прогнать нагрузочный тест и проверить RAG.",
        confidence=0.91,
    )
    repo.add_segment(
        meeting.id,
        speaker_key="Remote_1",
        channel="remote",
        start_ms=9900,
        end_ms=14300,
        raw_text="Третий спикер: отлично, я зафиксирую задачи и отправлю протокол в обсидиan.",
        clean_text="Отлично, я зафиксирую задачи и отправлю протокол в Obsidian.",
        confidence=0.93,
    )

    # Give one speaker a real name and leave Room_1 as default so user can test renaming!
    repo.rename_speaker(meeting.id, "Room_2", "Алексей Смирнов")
    repo.rename_speaker(meeting.id, "Remote_1", "Мария Козлова")

    repo.update_meeting(
        meeting.id,
        ended_at="2026-12-24T11:30:15+03:00",
        duration_sec=14,
        summary_md=summary_md,
        summary_json=protocol,
        participants=["Спикер 1", "Алексей Смирнов", "Мария Козлова"],
        status="ready",
    )

    # 4. Action items
    for ai in protocol["action_items"]:
        item = repo.create_action_item(
            title=ai["title"],
            assignee=ai["assignee"],
            due_date=ai["due_date"],
            priority=ai["priority"],
            meeting_id=meeting.id,
            source_quote=ai["source_quote"],
        )
        rag.index_chunk(
            source_type="action_item",
            source_id=item.id,
            title=item.title,
            content=f"{item.title}. Ответственный: {item.assignee}. Срок: {item.due_date}.",
            metadata={"date": "2026-12-25", "assignee": item.assignee},
        )

    # Index meeting summary into RAG
    rag.index_chunk(
        source_type="meeting_summary",
        source_id=meeting.id,
        title=meeting.title,
        content=summary_md,
        metadata={
            "date": "2026-12-24",
            "speakers": ["Спикер 1", "Алексей Смирнов", "Мария Козлова"],
        },
    )

    # 5. Demo notes + RAG
    note1 = repo.create_note(
        title="Договорённости с Иваном по контракту",
        content=(
            "На прошлой встрече с Иваном Петровым договорились подписать контракт "
            "до пятницы и согласовать обновлённую смету по P&L."
        ),
        tags=["контракт", "иван", "финансы"],
        source="voice",
    )
    rag.index_chunk(
        source_type="note",
        source_id=note1.id,
        title=note1.title,
        content=note1.content,
        metadata={"date": "2026-12-22", "tags": note1.tags},
    )

    note2 = repo.create_note(
        title="Чек-лист релиза Kubernetes",
        content="Проверить KPI кластера, обновить манифесты деплоя и лимит RAM <= 5.2 ГБ.",
        tags=["kubernetes", "релиз"],
        source="web",
    )
    rag.index_chunk(
        source_type="note",
        source_id=note2.id,
        title=note2.title,
        content=note2.content,
        metadata={"date": "2026-12-23", "tags": note2.tags},
    )

    # 6. Glossary terms
    repo.upsert_glossary_term(
        "Kubernetes",
        aliases=["кубернетис", "кьюберниц", "кубер"],
        category="term",
        description="Оркестратор контейнеров",
    )
    repo.upsert_glossary_term(
        "Obsidian",
        aliases=["обсидиан", "обсидиan"],
        category="product",
        description="Локальная база знаний в Markdown",
    )
    repo.upsert_glossary_term(
        "RAG",
        aliases=["рэк", "раг"],
        category="term",
        description="Retrieval-Augmented Generation",
    )

    # 7. Demo calendar event (if calendar is empty)
    if not repo.list_calendar_events(limit=1):
        repo.create_calendar_event(
            summary="Демо-встреча: обсуждение релиза Альфа",
            start_iso="2026-12-29T15:00:00+03:00",
            end_iso="2026-12-29T16:00:00+03:00",
            duration_minutes=60,
            description="Проверка локального календаря и голосового создания событий.",
            attendees=["Иван Петров", "Мария Козлова"],
            source="local",
        )

    # 8. Privacy Audit Log examples
    repo.record_privacy_audit(
        module="web_search",
        action="search_query",
        target_host="html.duckduckgo.com",
        decision="allowed",
        payload_preview="погода в Москве сегодня",
        bytes_sent=0,
    )
    repo.record_privacy_audit(
        module="web_search",
        action="search_query",
        target_host="html.duckduckgo.com",
        decision="blocked_offline",
        payload_preview="курс доллара на сегодня",
        bytes_sent=0,
    )

    print(f"Seeded demo data into {cfg.db_path}")
    print(f"  Meeting : http://127.0.0.1:{cfg.web.port}/meetings/{meeting.id}")
    print(f"  Notes   : http://127.0.0.1:{cfg.web.port}/notes")
    print(f"  Glossary: http://127.0.0.1:{cfg.web.port}/glossary")
    print(f"  Privacy : http://127.0.0.1:{cfg.web.port}/privacy")
    return meeting.id


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed demo data for PrivateDeskAI Web UI.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml.")
    args = parser.parse_args()
    seed_demo_data(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
