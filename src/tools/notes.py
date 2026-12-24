from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from brain.rag import HybridRagStore
from storage.repositories import NoteRecord, StorageRepository


def _safe_note_filename(title: str, note_id: str) -> str:
    slug = re.sub(r"[^\w\s-]+", "", title, flags=re.UNICODE).strip()
    slug = re.sub(r"\s+", "_", slug)[:60]
    return f"note_{slug or 'untitled'}_{note_id[:8]}.md"


class NotesTool:
    """Create and index personal voice/web notes in SQLite + HybridRagStore."""

    def __init__(
        self,
        repository: StorageRepository,
        *,
        rag_store: HybridRagStore | None = None,
        obsidian_export_dir: Path | None = None,
    ) -> None:
        self.repo = repository
        self.rag_store = rag_store
        self.obsidian_export_dir = obsidian_export_dir

    def create_and_index(
        self,
        *,
        title: str,
        content: str,
        tags: list[str] | None = None,
        source: str = "voice",
        meeting_id: str | None = None,
    ) -> NoteRecord:
        note = self.repo.create_note(
            title=title.strip(),
            content=content.strip(),
            tags=[t.strip().lower() for t in (tags or []) if t.strip()],
            source=source,
            meeting_id=meeting_id,
        )
        if self.rag_store is not None:
            self.rag_store.index_chunk(
                source_type="note",
                source_id=note.id,
                title=note.title,
                content=note.content,
                metadata={"date": note.created_at[:10], "tags": note.tags, "source": note.source},
            )
        if self.obsidian_export_dir is not None:
            out_dir = Path(self.obsidian_export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / _safe_note_filename(note.title, note.id)
            tag_line = " ".join(f"#{t}" for t in note.tags)
            md = f"# {note.title}\n\n{note.content}\n"
            if tag_line:
                md += f"\n{tag_line}\n"
            out_file.write_text(md, encoding="utf-8")
        return note

    def delete_and_unindex(self, note_id: str) -> bool:
        deleted = self.repo.delete_note(note_id)
        if deleted and self.rag_store is not None:
            self.rag_store.delete_source_chunks("note", note_id)
        return deleted

    def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        title = str(args.get("title") or "").strip()
        content = str(args.get("content") or "").strip()
        if not title or not content:
            return {"ok": False, "error": "Нужны непустые title и content для создания заметки."}
        raw_tags = args.get("tags") or []
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        note = self.create_and_index(title=title, content=content, tags=tags, source="voice")
        return {
            "ok": True,
            "note_id": note.id,
            "title": note.title,
            "tags": note.tags,
            "created_at": note.created_at,
        }
