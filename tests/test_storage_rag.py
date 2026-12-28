from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from brain.rag import (
    E5_DEFAULT_DIM,
    E5_PASSAGE_PREFIX,
    E5_QUERY_PREFIX,
    RRF_K,
    BaseEmbedder,
    HybridRagStore,
    l2_normalize,
    sanitize_fts5_query,
)
from storage.db import Database
from storage.repositories import StorageRepository


class RecordingE5Embedder(BaseEmbedder):
    """Deterministic 384-dim embedder that records exact prefixed inputs for assertions."""

    def __init__(self, topic_vectors: dict[str, int] | None = None) -> None:
        self.dim = E5_DEFAULT_DIM
        self.query_prefix = E5_QUERY_PREFIX
        self.passage_prefix = E5_PASSAGE_PREFIX
        self.seen_inputs: list[str] = []
        # Map keyword -> orthogonal basis coordinate for predictable cosine similarity
        self.topic_vectors = topic_vectors or {
            "иван": 0,
            "контракт": 1,
            "договор": 1,
            "kubernetes": 2,
            "деплой": 2,
            "бюджет": 3,
            "отпуск": 4,
            "музык": 5,
        }

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.seen_inputs.extend(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, raw in enumerate(texts):
            lower = raw.lower()
            matched = False
            for keyword, axis in self.topic_vectors.items():
                if keyword in lower:
                    out[row_idx, axis] += 1.0
                    matched = True
            if not matched:
                # Deterministic fallback direction far from topic axes
                out[row_idx, 100 + (abs(hash(lower)) % 200)] = 1.0
        return out


def test_migration_001_init_file_db_and_idempotency(tmp_path: Path) -> None:
    db = Database(tmp_path / "assistant.db")
    applied_first = db.init_schema()
    applied_second = db.init_schema()

    assert applied_first == ["001_init.sql", "002_local_calendar.sql"]
    assert applied_second == []
    assert db.get_vec_version().startswith("v")

    with db.connection() as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }

    assert str(journal_mode).lower() == "wal"
    assert foreign_keys == 1
    expected_tables = {
        "meetings",
        "meeting_speakers",
        "meeting_segments",
        "notes",
        "action_items",
        "glossary_terms",
        "timers",
        "rag_chunks",
        "rag_chunks_fts",
        "rag_chunks_vec",
        "privacy_audit_log",
        "settings",
    }
    assert expected_tables.issubset(tables)


def test_repository_notes_meetings_settings(tmp_path: Path) -> None:
    db = Database(tmp_path / "repo.db")
    db.init_schema()
    repo = StorageRepository(db)

    meeting = repo.create_meeting(
        title="Синхронизация по Альфе",
        started_at="2026-12-24T10:00:00Z",
        audio_path="data/audio/m1.wav",
        audio_mode="dual_channel",
    )
    note = repo.create_note(
        title="Идея по релизу",
        content="Вынести ONNX инференс в отдельный worker",
        tags=["релиз", "onnx"],
        meeting_id=meeting.id,
    )
    loaded = repo.get_note(note.id)
    assert loaded is not None
    assert loaded.tags == ["релиз", "onnx"]
    assert loaded.meeting_id == meeting.id

    repo.set_setting("offline_mode", True)
    assert repo.get_setting("offline_mode") is True
    assert repo.get_setting("missing_key", "fallback") == "fallback"


def test_e5_prefixes_and_l2_normalization() -> None:
    embedder = RecordingE5Embedder()
    p_vec = embedder.embed_passage("Договорились с Иваном по контракту")
    q_vec = embedder.embed_query("О чём договорились с Иваном?")

    assert embedder.seen_inputs == [
        "passage: Договорились с Иваном по контракту",
        "query: О чём договорились с Иваном?",
    ]
    assert p_vec.shape == (384,)
    assert q_vec.shape == (384,)
    assert p_vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(p_vec), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)
    assert np.allclose(l2_normalize(np.zeros(384, dtype=np.float32)), 0.0)


@pytest.mark.parametrize(
    ("raw_query", "expected"),
    [
        ('Что по P&L (Q4) — "KPI"?', '"Что" OR "по" OR "P" OR "L" OR "Q4" OR "KPI"'),
        ("test* : (foo-bar)^2", '"test" OR "foo" OR "bar" OR "2"'),
        ("?!@#$%^&*()", ""),
        ("Иван иван ИВАН", '"Иван"'),
    ],
)
def test_sanitize_fts5_query(raw_query: str, expected: str) -> None:
    assert sanitize_fts5_query(raw_query) == expected


def test_hybrid_rag_rrf_fts5_and_sqlite_vec(tmp_path: Path) -> None:
    db = Database(tmp_path / "rag.db")
    db.init_schema()
    embedder = RecordingE5Embedder()
    rag = HybridRagStore(db=db, embedder=embedder, embedding_dim=384)

    # Chunk 1: matches BOTH semantic topic ("иван"+"контракт") AND FTS keywords ("Иван", "контракт")
    c_both = rag.index_chunk(
        source_type="meeting_summary",
        source_id="m-1",
        title="Встреча с Иваном Петровым",
        content="Договорились подписать контракт до пятницы и отправить смету.",
        metadata={"date": "2026-12-20", "speakers": ["Иван Петров"]},
    )
    # Chunk 2: matches semantically ("договор" maps to same axis 1 as "контракт") but lacks "Иван"
    c_semantic = rag.index_chunk(
        source_type="note",
        source_id="n-1",
        title="Юридическая заметка",
        content="Подготовить договор поставки и согласовать условия.",
        metadata={"date": "2026-12-22"},
    )
    # Chunk 3: unrelated topic (Kubernetes)
    c_other = rag.index_chunk(
        source_type="meeting_segment",
        source_id="m-2",
        title="Деплой кластера",
        content="Обновили Kubernetes и настроили мониторинг.",
        metadata={"date": "2026-12-10"},
    )

    # Verify E5 passage prefix was applied on all indexed chunks
    assert all(inp.startswith("passage: ") for inp in embedder.seen_inputs)
    embedder.seen_inputs.clear()

    # Query containing punctuation & FTS5 special chars that would break unsanitized MATCH
    results = rag.search('О чём мы договорились с Иваном (контракт)?', top_k=3)

    assert embedder.seen_inputs == ['query: О чём мы договорились с Иваном (контракт)?']
    assert len(results) == 3
    # Chunk matching both FTS5 and sqlite-vec must rank #1 with combined RRF score
    assert results[0].chunk_id == c_both
    assert results[0].vec_rank == 1
    assert results[0].fts_rank == 1
    assert pytest.approx(results[0].rrf_score, rel=1e-5) == (1.0 / (RRF_K + 1)) * 2
    assert results[1].chunk_id == c_semantic
    assert results[2].chunk_id == c_other

    # Source filter test: only notes
    notes_only = rag.search("договор", source_filter="notes", top_k=5)
    assert [r.chunk_id for r in notes_only] == [c_semantic]

    # Date filter test: exclude m-2 (2026-12-10)
    recent = rag.search("Kubernetes деплой", date_from="2026-12-15", top_k=5)
    assert all(r.chunk_id != c_other for r in recent)

    # Delete source chunks removes both FTS5 and vec0 entries
    deleted = rag.delete_source_chunks("meeting_summary", "m-1")
    assert deleted == 1
    after_delete = rag.search("Иваном контракт", top_k=5)
    assert all(r.chunk_id != c_both for r in after_delete)


def test_hybrid_rag_handles_punctuation_only_query(tmp_path: Path) -> None:
    db = Database(tmp_path / "rag_punct.db")
    db.init_schema()
    rag = HybridRagStore(db=db, embedder=RecordingE5Embedder())
    rag.index_chunk("note", "n-1", "Тест", "Содержимое заметки")

    # No word tokens -> FTS5 branch skipped cleanly, vec-only results returned without error
    results = rag.search("??? --- ***", top_k=3)
    assert len(results) == 1
    assert results[0].fts_rank is None
    assert results[0].vec_rank == 1
