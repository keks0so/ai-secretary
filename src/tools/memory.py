from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from brain.rag import HybridRagStore
from storage.repositories import MeetingRecord, StorageRepository

_WORD_RE = re.compile(r"[^\W_]{3,}", flags=re.UNICODE)

_RECENCY_RE = re.compile(
    r"\b("
    r"крайн\w*|последн\w*|недавн\w*|предыдущ\w*|прошл\w*|свеж\w*|"
    r"сегодняшн\w*|вчерашн\w*|только\s+что|latest|last|recent"
    r")\b",
    flags=re.IGNORECASE | re.UNICODE,
)

_MEETING_NOUN_RE = re.compile(
    r"\b("
    r"встреч\w*|созвон\w*|переговор\w*|совещан\w*|запис\w*|"
    r"протокол\w*|митинг\w*|интервью|бесед\w*|разговор\w*|meeting\w*"
    r")\b",
    flags=re.IGNORECASE | re.UNICODE,
)

_CALENDAR_INTENT_RE = re.compile(
    r"\b(календар\w*|запланир\w*|расписан\w*|когда\s+встрет\w*|предстоящ\w*|ближайш\w*)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

_NOTES_NOUN_RE = re.compile(
    r"\b(заметк\w*|запис[ией]\w*|notes?)\b", flags=re.IGNORECASE | re.UNICODE
)
_NOTES_LIST_VERB_RE = re.compile(
    r"\b(какие|покажи|прочитай|список|все|последн\w*|крайн\w*|недавн\w*|свеж\w*|мои)\b",
    flags=re.IGNORECASE | re.UNICODE,
)


def is_latest_notes_query(text: str, *, source_filter: str = "all") -> bool:
    """Detect queries asking to list or read recent personal notes."""
    normalized = text.lower().replace("ё", "е")
    if source_filter == "notes":
        return bool(_NOTES_LIST_VERB_RE.search(normalized)) or len(normalized.split()) <= 3
    return bool(_NOTES_NOUN_RE.search(normalized) and _NOTES_LIST_VERB_RE.search(normalized))


def is_latest_meeting_query(text: str, *, source_filter: str = "all") -> bool:
    """Detect Russian/English queries asking about the latest ('крайняя' / 'последняя') meeting."""
    normalized = text.lower().replace("ё", "е")
    if not _RECENCY_RE.search(normalized):
        return False
    if source_filter == "meetings":
        return True
    return bool(_MEETING_NOUN_RE.search(normalized))


def _parse_iso_utc(raw: str) -> datetime:
    text = (raw or "").strip()
    if not text:
        return datetime.min.replace(tzinfo=UTC)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _format_local_dt(raw: str, tz_name: str) -> str:
    dt = _parse_iso_utc(raw)
    if dt.year == 1:
        return raw
    try:
        local_dt = dt.astimezone(ZoneInfo(tz_name))
    except Exception:
        local_dt = dt
    return local_dt.strftime("%Y-%m-%d %H:%M")


def _build_segments_excerpt(
    repo: StorageRepository,
    meeting_id: str,
    *,
    max_chars: int = 1800,
) -> str:
    """Build a balanced beginning + middle + ending excerpt when summary_md is not ready."""
    segments = repo.list_segments(meeting_id)
    if not segments:
        return ""

    if len(segments) <= 12:
        selected = segments
    else:
        mid = len(segments) // 2
        selected = [
            *segments[:5],
            *segments[max(5, mid - 2) : min(len(segments) - 4, mid + 3)],
            *segments[-4:],
        ]

    parts: list[str] = []
    used = 0
    last_idx = -1
    seg_index = {s.id: idx for idx, s in enumerate(segments)}
    for seg in selected:
        cur_idx = seg_index.get(seg.id, -1)
        if last_idx >= 0 and cur_idx > last_idx + 1:
            parts.append("...")
        last_idx = cur_idx
        mins = seg.start_ms // 60000
        secs = (seg.start_ms // 1000) % 60
        line = f"[{mins:02d}:{secs:02d}] {seg.display_name}: {seg.text.strip()}"
        if used + len(line) > max_chars:
            remaining = max_chars - used
            if remaining > 60:
                parts.append(line[: remaining - 1].rstrip() + "…")
            break
        parts.append(line)
        used += len(line) + 1
    return "\n".join(parts)


class MemorySearchTool:
    """Implements `search_memory` over HybridRagStore, recorded meetings, and calendar events."""

    def __init__(
        self,
        rag_store: HybridRagStore,
        *,
        repository: StorageRepository | None = None,
        timezone: str = "Europe/Moscow",
    ) -> None:
        self.rag_store = rag_store
        self.repo = repository
        self.timezone = timezone

    def _build_latest_meetings_payload(self, *, limit: int = 3) -> list[dict[str, Any]]:
        if self.repo is None:
            return []
        raw_meetings = self.repo.list_meetings(limit=50)
        ordered = sorted(
            raw_meetings,
            key=lambda m: _parse_iso_utc(m.started_at),
            reverse=True,
        )[:limit]

        items: list[dict[str, Any]] = []
        for rank, meeting in enumerate(ordered, start=1):
            items.append(self._serialize_meeting_brief(meeting, rank=rank))
        return items

    def _serialize_meeting_brief(self, meeting: MeetingRecord, *, rank: int) -> dict[str, Any]:
        assert self.repo is not None
        duration_min = max(1, round(meeting.duration_sec / 60)) if meeting.duration_sec > 0 else 0
        entry: dict[str, Any] = {
            "rank": rank,
            "is_latest_recorded": rank == 1,
            "meeting_id": meeting.id,
            "title": meeting.title,
            "started_at": _format_local_dt(meeting.started_at, self.timezone),
            "started_at_iso": meeting.started_at,
            "duration_minutes": duration_min,
            "status": meeting.status,
            "participants": meeting.participants or [],
        }

        if meeting.summary_json:
            sj = meeting.summary_json
            entry["executive_summary"] = str(sj.get("executive_summary") or "").strip()
            topics = sj.get("topics") or []
            if topics:
                entry["topics"] = [
                    {
                        "topic": str(t.get("topic") or ""),
                        "summary": str(t.get("summary") or ""),
                    }
                    for t in topics[:6]
                ]
            decisions = sj.get("decisions") or []
            if decisions:
                entry["decisions"] = [str(d) for d in decisions[:6]]
            open_q = sj.get("open_questions") or []
            if open_q:
                entry["open_questions"] = [str(q) for q in open_q[:4]]
        elif meeting.summary_md:
            entry["summary_md"] = meeting.summary_md[:1800]
        else:
            excerpt = _build_segments_excerpt(self.repo, meeting.id, max_chars=1800)
            if excerpt:
                entry["transcript_excerpt"] = excerpt
            if meeting.status in {"recording", "transcribing", "summarizing"}:
                entry["status_note"] = (
                    "Итоговый протокол ещё формируется, ниже фрагменты расшифровки."
                )
            elif meeting.status == "failed":
                entry["status_note"] = (
                    "Автоматический протокол завершился с ошибкой, ниже фрагменты сырой "
                    "расшифровки этой записи — опирайся на них."
                )
            else:
                entry["status_note"] = "Краткое резюме отсутствует."

        return entry

    def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        user_utterance = str(args.get("_user_utterance") or "").strip()
        if not query and not user_utterance:
            return {"ok": False, "error": "Поисковый запрос пуст."}
        effective_query = query or user_utterance

        source_filter = str(args.get("source_filter") or "all")
        date_from = str(args.get("date_from") or "").strip() or None
        top_k = int(args.get("top_k") or 5)
        top_k = max(1, min(10, top_k))

        latest_meeting_asked = is_latest_meeting_query(
            effective_query, source_filter=source_filter
        ) or (
            bool(user_utterance)
            and is_latest_meeting_query(user_utterance, source_filter=source_filter)
        )
        latest_notes_asked = is_latest_notes_query(
            effective_query, source_filter=source_filter
        ) or (
            bool(user_utterance)
            and is_latest_notes_query(user_utterance, source_filter=source_filter)
        )

        try:
            hits = self.rag_store.search(
                query=effective_query,
                top_k=top_k,
                source_filter=source_filter,
                date_from=date_from,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        results = [
            {
                "source_type": h.source_type,
                "source_id": h.source_id,
                "title": h.title,
                "content": h.content,
                "metadata": h.metadata,
                "score": round(h.rrf_score, 5),
            }
            for h in hits
        ]

        latest_recorded_meetings: list[dict[str, Any]] = []
        latest_meeting_hint: str | None = None
        if self.repo is not None and source_filter in {"all", "meetings"}:
            if latest_meeting_asked or source_filter == "meetings":
                latest_recorded_meetings = self._build_latest_meetings_payload(
                    limit=2 if latest_meeting_asked else 3
                )
            if latest_meeting_asked and latest_recorded_meetings:
                newest = latest_recorded_meetings[0]
                newest_id = newest["meeting_id"]
                latest_meeting_hint = (
                    f"Крайняя (самая последняя по дате и времени) из записанных встреч — "
                    f"«{newest['title']}» от {newest['started_at']} "
                    f"({newest['duration_minutes']} мин., статус: {newest['status']}). "
                    f"Отвечай именно по ней, а не по более старым встречам."
                )
                # Prevent older meetings' RAG chunks from distracting the 4B LLM
                results = [
                    r
                    for r in results
                    if r["source_type"] not in {"meeting_summary", "meeting_segment"}
                    or r["source_id"] == newest_id
                ]

        latest_notes: list[dict[str, Any]] = []
        latest_notes_hint: str | None = None
        if self.repo is not None and source_filter in {"all", "notes"} and latest_notes_asked:
            notes = self.repo.list_notes(limit=5)
            latest_notes = [
                {
                    "rank": idx,
                    "is_latest_note": idx == 1,
                    "note_id": n.id,
                    "title": n.title,
                    "content": n.content[:400],
                    "tags": n.tags,
                    "created_at": n.created_at,
                }
                for idx, n in enumerate(notes, start=1)
            ]
            if latest_notes:
                newest_note = latest_notes[0]
                latest_notes_hint = (
                    f"Всего последних заметок показано: {len(latest_notes)}. "
                    f"Самая свежая заметка — «{newest_note['title']}»."
                )

        # Cross-check scheduled calendar events unless user specifically asks about a past recording
        combined_text = f"{effective_query} {user_utterance}".lower().replace("ё", "е")
        include_calendar = (not latest_meeting_asked and not latest_notes_asked) or bool(
            _CALENDAR_INTENT_RE.search(combined_text)
        )
        scheduled_matches: list[dict[str, Any]] = []
        if self.repo is not None and source_filter in {"all", "meetings"} and include_calendar:
            q_tokens = [w.lower()[:5] for w in _WORD_RE.findall(effective_query)]
            for ev in self.repo.list_calendar_events(start_date=date_from, limit=25):
                haystack = f"{ev.summary} {ev.description} {' '.join(ev.attendees)}".lower()
                if not q_tokens or any(tok in haystack for tok in q_tokens):
                    scheduled_matches.append(
                        {
                            "source_type": "calendar_event",
                            "summary": ev.summary,
                            "start_iso": ev.start_iso,
                            "duration_minutes": ev.duration_minutes,
                            "attendees": ev.attendees,
                        }
                    )

        payload: dict[str, Any] = {
            "ok": True,
            "query": effective_query,
            "count": len(results),
        }
        if latest_meeting_hint:
            payload["latest_meeting_hint"] = latest_meeting_hint
        if latest_recorded_meetings:
            payload["latest_recorded_meetings"] = latest_recorded_meetings
        if latest_notes_hint:
            payload["latest_notes_hint"] = latest_notes_hint
        if latest_notes:
            payload["latest_notes"] = latest_notes
        payload["results"] = results
        if scheduled_matches:
            payload["scheduled_calendar_events"] = scheduled_matches[:5]
        return payload
