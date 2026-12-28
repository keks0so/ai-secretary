from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any

from storage.db import Database


@dataclass(slots=True)
class NoteRecord:
    id: str
    title: str
    content: str
    tags: list[str]
    source: str
    meeting_id: str | None
    created_at: str
    updated_at: str


@dataclass(slots=True)
class MeetingRecord:
    id: str
    title: str
    started_at: str
    ended_at: str | None
    duration_sec: int
    audio_mode: str
    audio_path: str
    status: str
    summary_md: str | None = None
    summary_json: dict[str, Any] | None = None
    participants: list[str] | None = None
    exported_path: str | None = None
    error_message: str | None = None


@dataclass(slots=True)
class SpeakerRecord:
    id: int
    meeting_id: str
    speaker_key: str
    display_name: str
    channel: str


@dataclass(slots=True)
class MeetingSegmentRecord:
    id: int
    meeting_id: str
    seq_num: int
    speaker_key: str
    display_name: str
    channel: str
    start_ms: int
    end_ms: int
    raw_text: str
    clean_text: str | None
    confidence: float | None

    @property
    def text(self) -> str:
        return self.clean_text if self.clean_text else self.raw_text


@dataclass(slots=True)
class ActionItemRecord:
    id: str
    title: str
    assignee: str | None
    due_date: str | None
    status: str
    priority: str
    meeting_id: str | None
    note_id: str | None
    source_quote: str | None
    created_at: str


@dataclass(slots=True)
class GlossaryTermRecord:
    id: int
    canonical: str
    aliases: list[str]
    category: str
    description: str | None


@dataclass(slots=True)
class PrivacyAuditRecord:
    id: int
    timestamp: str
    module: str
    action: str
    target_host: str
    decision: str
    payload_preview: str | None
    bytes_sent: int


@dataclass(slots=True)
class CalendarEventRecord:
    id: str
    summary: str
    start_iso: str
    end_iso: str
    duration_minutes: int
    description: str
    attendees: list[str]
    source: str
    created_at: str


class StorageRepository:
    """Typed CRUD data-access layer over the SQLite schema."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # --- Notes ---

    def create_note(
        self,
        title: str,
        content: str,
        tags: list[str] | None = None,
        source: str = "voice",
        meeting_id: str | None = None,
    ) -> NoteRecord:
        note_id = str(uuid.uuid4())
        tags_list = tags or []
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO notes (id, title, content, tags, source, meeting_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    note_id,
                    title,
                    content,
                    json.dumps(tags_list, ensure_ascii=False),
                    source,
                    meeting_id,
                ),
            )
            row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        return self._row_to_note(row)

    def get_note(self, note_id: str) -> NoteRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        return self._row_to_note(row) if row is not None else None

    def list_notes(self, limit: int = 50, offset: int = 0) -> list[NoteRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM notes ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_note(r) for r in rows]

    def delete_note(self, note_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            return cur.rowcount > 0

    # --- Meetings ---

    def create_meeting(
        self,
        title: str,
        started_at: str,
        audio_path: str,
        audio_mode: str = "single",
        status: str = "recording",
        meeting_id: str | None = None,
    ) -> MeetingRecord:
        mid = meeting_id or str(uuid.uuid4())
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO meetings (id, title, started_at, audio_mode, audio_path, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (mid, title, started_at, audio_mode, audio_path, status),
            )
            row = conn.execute("SELECT * FROM meetings WHERE id = ?", (mid,)).fetchone()
        return self._row_to_meeting(row)

    def get_meeting(self, meeting_id: str) -> MeetingRecord | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
        return self._row_to_meeting(row) if row is not None else None

    def list_meetings(self, limit: int = 50, offset: int = 0) -> list[MeetingRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM meetings ORDER BY started_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_meeting(r) for r in rows]

    def update_meeting(
        self,
        meeting_id: str,
        *,
        title: str | None = None,
        ended_at: str | None = None,
        duration_sec: int | None = None,
        status: str | None = None,
        summary_md: str | None = None,
        summary_json: dict[str, Any] | None = None,
        participants: list[str] | None = None,
        exported_path: str | None = None,
        error_message: str | None = None,
    ) -> MeetingRecord | None:
        updates: list[str] = ["updated_at = datetime('now')"]
        params: list[Any] = []
        if title is not None:
            updates.append("title = ?")
            params.append(title)
        if ended_at is not None:
            updates.append("ended_at = ?")
            params.append(ended_at)
        if duration_sec is not None:
            updates.append("duration_sec = ?")
            params.append(int(duration_sec))
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if summary_md is not None:
            updates.append("summary_md = ?")
            params.append(summary_md)
        if summary_json is not None:
            updates.append("summary_json = ?")
            params.append(json.dumps(summary_json, ensure_ascii=False))
        if participants is not None:
            updates.append("participants = ?")
            params.append(json.dumps(participants, ensure_ascii=False))
        if exported_path is not None:
            updates.append("exported_path = ?")
            params.append(exported_path)
        if error_message is not None:
            updates.append("error_message = ?")
            params.append(error_message)

        params.append(meeting_id)
        with self.db.connection() as conn:
            conn.execute(
                f"UPDATE meetings SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            row = conn.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
        return self._row_to_meeting(row) if row is not None else None

    # --- Meeting Speakers ---

    def ensure_speaker(
        self,
        meeting_id: str,
        speaker_key: str,
        *,
        channel: str = "room",
        display_name: str | None = None,
    ) -> SpeakerRecord:
        with self.db.connection() as conn:
            existing = conn.execute(
                """
                SELECT * FROM meeting_speakers
                WHERE meeting_id = ? AND speaker_key = ?
                """,
                (meeting_id, speaker_key),
            ).fetchone()
            if existing is not None:
                return self._row_to_speaker(existing)

            count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM meeting_speakers WHERE meeting_id = ?",
                (meeting_id,),
            ).fetchone()["cnt"]
            default_name = display_name or f"Спикер {int(count) + 1}"
            conn.execute(
                """
                INSERT INTO meeting_speakers (meeting_id, speaker_key, display_name, channel)
                VALUES (?, ?, ?, ?)
                """,
                (meeting_id, speaker_key, default_name, channel),
            )
            row = conn.execute(
                """
                SELECT * FROM meeting_speakers
                WHERE meeting_id = ? AND speaker_key = ?
                """,
                (meeting_id, speaker_key),
            ).fetchone()
        return self._row_to_speaker(row)

    def list_speakers(self, meeting_id: str) -> list[SpeakerRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM meeting_speakers WHERE meeting_id = ? ORDER BY id ASC",
                (meeting_id,),
            ).fetchall()
        return [self._row_to_speaker(r) for r in rows]

    def rename_speaker(
        self,
        meeting_id: str,
        speaker_key: str,
        display_name: str,
    ) -> SpeakerRecord | None:
        clean_name = display_name.strip()
        if not clean_name:
            raise ValueError("display_name must not be empty")
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                UPDATE meeting_speakers
                SET display_name = ?
                WHERE meeting_id = ? AND speaker_key = ?
                """,
                (clean_name, meeting_id, speaker_key),
            )
            if cur.rowcount == 0:
                return None
            # Sync participants array on meetings row
            names = [
                r["display_name"]
                for r in conn.execute(
                    "SELECT display_name FROM meeting_speakers "
                    "WHERE meeting_id = ? ORDER BY id ASC",
                    (meeting_id,),
                ).fetchall()
            ]
            conn.execute(
                """
                UPDATE meetings
                SET participants = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (json.dumps(names, ensure_ascii=False), meeting_id),
            )
            row = conn.execute(
                """
                SELECT * FROM meeting_speakers
                WHERE meeting_id = ? AND speaker_key = ?
                """,
                (meeting_id, speaker_key),
            ).fetchone()
        return self._row_to_speaker(row) if row is not None else None

    # --- Meeting Segments ---

    def add_segment(
        self,
        meeting_id: str,
        *,
        speaker_key: str,
        channel: str,
        start_ms: int,
        end_ms: int,
        raw_text: str,
        clean_text: str | None = None,
        confidence: float | None = None,
    ) -> MeetingSegmentRecord:
        speaker = self.ensure_speaker(meeting_id, speaker_key, channel=channel)
        with self.db.connection() as conn:
            max_seq = conn.execute(
                "SELECT COALESCE(MAX(seq_num), 0) AS m FROM meeting_segments WHERE meeting_id = ?",
                (meeting_id,),
            ).fetchone()["m"]
            seq_num = int(max_seq) + 1
            cur = conn.execute(
                """
                INSERT INTO meeting_segments (
                    meeting_id, seq_num, speaker_key, channel,
                    start_ms, end_ms, raw_text, clean_text, confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meeting_id,
                    seq_num,
                    speaker_key,
                    channel,
                    int(start_ms),
                    int(end_ms),
                    raw_text,
                    clean_text,
                    confidence,
                ),
            )
            seg_id = int(cur.lastrowid)
        return MeetingSegmentRecord(
            id=seg_id,
            meeting_id=meeting_id,
            seq_num=seq_num,
            speaker_key=speaker_key,
            display_name=speaker.display_name,
            channel=channel,
            start_ms=int(start_ms),
            end_ms=int(end_ms),
            raw_text=raw_text,
            clean_text=clean_text,
            confidence=confidence,
        )

    def list_segments(self, meeting_id: str) -> list[MeetingSegmentRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id, s.meeting_id, s.seq_num, s.speaker_key, s.channel,
                    s.start_ms, s.end_ms, s.raw_text, s.clean_text, s.confidence,
                    COALESCE(sp.display_name, s.speaker_key) AS display_name
                FROM meeting_segments s
                LEFT JOIN meeting_speakers sp
                    ON sp.meeting_id = s.meeting_id AND sp.speaker_key = s.speaker_key
                WHERE s.meeting_id = ?
                ORDER BY s.start_ms ASC, s.seq_num ASC
                """,
                (meeting_id,),
            ).fetchall()
        return [
            MeetingSegmentRecord(
                id=int(r["id"]),
                meeting_id=r["meeting_id"],
                seq_num=int(r["seq_num"]),
                speaker_key=r["speaker_key"],
                display_name=r["display_name"],
                channel=r["channel"],
                start_ms=int(r["start_ms"]),
                end_ms=int(r["end_ms"]),
                raw_text=r["raw_text"],
                clean_text=r["clean_text"],
                confidence=float(r["confidence"]) if r["confidence"] is not None else None,
            )
            for r in rows
        ]

    def update_segment_clean_text(self, segment_id: int, clean_text: str) -> None:
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE meeting_segments SET clean_text = ? WHERE id = ?",
                (clean_text, int(segment_id)),
            )

    # --- Action Items ---

    def create_action_item(
        self,
        title: str,
        *,
        assignee: str | None = None,
        due_date: str | None = None,
        priority: str = "medium",
        status: str = "open",
        meeting_id: str | None = None,
        note_id: str | None = None,
        source_quote: str | None = None,
    ) -> ActionItemRecord:
        item_id = str(uuid.uuid4())
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO action_items (
                    id, title, assignee, due_date, status, priority,
                    meeting_id, note_id, source_quote
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    title,
                    assignee,
                    due_date,
                    status,
                    priority,
                    meeting_id,
                    note_id,
                    source_quote,
                ),
            )
            row = conn.execute("SELECT * FROM action_items WHERE id = ?", (item_id,)).fetchone()
        return self._row_to_action_item(row)

    def list_action_items(
        self,
        *,
        status: str | None = None,
        meeting_id: str | None = None,
        limit: int = 100,
    ) -> list[ActionItemRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if meeting_id:
            clauses.append("meeting_id = ?")
            params.append(meeting_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM action_items
                {where_sql}
                ORDER BY
                    CASE status WHEN 'open' THEN 0 ELSE 1 END,
                    COALESCE(due_date, '9999-12-31') ASC,
                    created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._row_to_action_item(r) for r in rows]

    def update_action_item_status(self, item_id: str, status: str) -> ActionItemRecord | None:
        if status not in {"open", "done", "cancelled"}:
            raise ValueError(f"Invalid action item status: {status}")
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                UPDATE action_items
                SET status = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (status, item_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM action_items WHERE id = ?", (item_id,)).fetchone()
        return self._row_to_action_item(row) if row is not None else None

    # --- Glossary ---

    def upsert_glossary_term(
        self,
        canonical: str,
        *,
        aliases: list[str] | None = None,
        category: str = "term",
        description: str | None = None,
    ) -> GlossaryTermRecord:
        clean_canonical = canonical.strip()
        if not clean_canonical:
            raise ValueError("canonical term must not be empty")
        alias_list = [a.strip() for a in (aliases or []) if a.strip()]
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO glossary_terms (canonical, aliases, category, description)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(canonical) DO UPDATE SET
                    aliases = excluded.aliases,
                    category = excluded.category,
                    description = excluded.description
                """,
                (
                    clean_canonical,
                    json.dumps(alias_list, ensure_ascii=False),
                    category,
                    description,
                ),
            )
            row = conn.execute(
                "SELECT * FROM glossary_terms WHERE canonical = ?",
                (clean_canonical,),
            ).fetchone()
        return self._row_to_glossary_term(row)

    def list_glossary_terms(self) -> list[GlossaryTermRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM glossary_terms ORDER BY canonical COLLATE NOCASE ASC"
            ).fetchall()
        return [self._row_to_glossary_term(r) for r in rows]

    def delete_glossary_term(self, term_id: int) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM glossary_terms WHERE id = ?", (int(term_id),))
            return cur.rowcount > 0

    # --- Privacy Audit Log ---

    def record_privacy_audit(
        self,
        *,
        module: str,
        action: str,
        target_host: str,
        decision: str,
        payload_preview: str | None = None,
        bytes_sent: int = 0,
    ) -> PrivacyAuditRecord:
        preview = payload_preview[:500] if payload_preview is not None else None
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO privacy_audit_log (
                    module, action, target_host, decision, payload_preview, bytes_sent
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (module, action, target_host, decision, preview, int(bytes_sent)),
            )
            row = conn.execute(
                "SELECT * FROM privacy_audit_log WHERE id = ?",
                (int(cur.lastrowid),),
            ).fetchone()
        return PrivacyAuditRecord(
            id=int(row["id"]),
            timestamp=row["timestamp"],
            module=row["module"],
            action=row["action"],
            target_host=row["target_host"],
            decision=row["decision"],
            payload_preview=row["payload_preview"],
            bytes_sent=int(row["bytes_sent"] or 0),
        )

    def list_privacy_audit(
        self,
        *,
        decision: str | None = None,
        limit: int = 100,
    ) -> list[PrivacyAuditRecord]:
        with self.db.connection() as conn:
            if decision:
                rows = conn.execute(
                    """
                    SELECT * FROM privacy_audit_log
                    WHERE decision = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (decision, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM privacy_audit_log ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            PrivacyAuditRecord(
                id=int(r["id"]),
                timestamp=r["timestamp"],
                module=r["module"],
                action=r["action"],
                target_host=r["target_host"],
                decision=r["decision"],
                payload_preview=r["payload_preview"],
                bytes_sent=int(r["bytes_sent"] or 0),
            )
            for r in rows
        ]

    # --- Calendar Events (local / mirror) ---

    def create_calendar_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        duration_minutes: int = 60,
        description: str = "",
        attendees: list[str] | None = None,
        source: str = "local",
        event_id: str | None = None,
    ) -> CalendarEventRecord:
        eid = event_id or str(uuid.uuid4())
        att_list = [a.strip() for a in (attendees or []) if a.strip()]
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO calendar_events (
                    id, summary, start_iso, end_iso, duration_minutes,
                    description, attendees, source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    summary.strip(),
                    start_iso,
                    end_iso,
                    int(duration_minutes),
                    description.strip(),
                    json.dumps(att_list, ensure_ascii=False),
                    source,
                ),
            )
            row = conn.execute("SELECT * FROM calendar_events WHERE id = ?", (eid,)).fetchone()
        return self._row_to_calendar_event(row)

    def list_calendar_events(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 100,
    ) -> list[CalendarEventRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if start_date:
            clauses.append("substr(start_iso, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(start_iso, 1, 10) <= ?")
            params.append(end_date)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM calendar_events {where_sql} ORDER BY start_iso ASC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_calendar_event(r) for r in rows]

    def delete_calendar_event(self, event_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM calendar_events WHERE id = ?", (event_id,))
            return cur.rowcount > 0

    def list_timers(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            if status:
                rows = conn.execute(
                    """
                    SELECT id, label, trigger_at, kind, status, created_at
                    FROM timers WHERE status = ?
                    ORDER BY trigger_at ASC LIMIT ?
                    """,
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, label, trigger_at, kind, status, created_at
                    FROM timers
                    ORDER BY
                        CASE status WHEN 'active' THEN 0 WHEN 'fired' THEN 1 ELSE 2 END,
                        trigger_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def cancel_timer_by_id(self, timer_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute(
                "UPDATE timers SET status = 'cancelled' WHERE id = ? AND status = 'active'",
                (timer_id,),
            )
            return cur.rowcount > 0

    # --- Settings ---

    def set_setting(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = datetime('now')
                """,
                (key, payload),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.db.connection() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        return json.loads(row["value_json"])

    # --- Row mappers ---

    @staticmethod
    def _row_to_note(row: sqlite3.Row) -> NoteRecord:
        return NoteRecord(
            id=row["id"],
            title=row["title"],
            content=row["content"],
            tags=json.loads(row["tags"]),
            source=row["source"],
            meeting_id=row["meeting_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_meeting(row: sqlite3.Row) -> MeetingRecord:
        raw_summary_json = row["summary_json"]
        raw_participants = row["participants"]
        return MeetingRecord(
            id=row["id"],
            title=row["title"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            duration_sec=int(row["duration_sec"] or 0),
            audio_mode=row["audio_mode"],
            audio_path=row["audio_path"],
            status=row["status"],
            summary_md=row["summary_md"],
            summary_json=json.loads(raw_summary_json) if raw_summary_json else None,
            participants=json.loads(raw_participants) if raw_participants else [],
            exported_path=row["exported_path"],
            error_message=row["error_message"],
        )

    @staticmethod
    def _row_to_speaker(row: sqlite3.Row) -> SpeakerRecord:
        return SpeakerRecord(
            id=int(row["id"]),
            meeting_id=row["meeting_id"],
            speaker_key=row["speaker_key"],
            display_name=row["display_name"],
            channel=row["channel"],
        )

    @staticmethod
    def _row_to_action_item(row: sqlite3.Row) -> ActionItemRecord:
        return ActionItemRecord(
            id=row["id"],
            title=row["title"],
            assignee=row["assignee"],
            due_date=row["due_date"],
            status=row["status"],
            priority=row["priority"],
            meeting_id=row["meeting_id"],
            note_id=row["note_id"],
            source_quote=row["source_quote"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_glossary_term(row: sqlite3.Row) -> GlossaryTermRecord:
        return GlossaryTermRecord(
            id=int(row["id"]),
            canonical=row["canonical"],
            aliases=json.loads(row["aliases"]),
            category=row["category"],
            description=row["description"],
        )

    @staticmethod
    def _row_to_calendar_event(row: sqlite3.Row) -> CalendarEventRecord:
        return CalendarEventRecord(
            id=row["id"],
            summary=row["summary"],
            start_iso=row["start_iso"],
            end_iso=row["end_iso"],
            duration_minutes=int(row["duration_minutes"]),
            description=row["description"] or "",
            attendees=json.loads(row["attendees"]),
            source=row["source"],
            created_at=row["created_at"],
        )
