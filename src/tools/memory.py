from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from brain.rag import HybridRagStore
from storage.repositories import MeetingRecord, StorageRepository

_WORD_RE = re.compile(r"[^\W_]{3,}", flags=re.UNICODE)
_GENERIC_RECAP_STEMS = frozenset(
    {
        "встреч",
        "прошл",
        "крайн",
        "после",
        "недав",
        "обсуж",
        "обсуд",
        "догов",
        "итог",
        "резюм",
        "прото",
        "запис",
        "расск",
        "напом",
        "корот",
        "кратк",
        "говор",
        "замет",
        "задач",
        "списо",
        "свеж",
        "что",
        "там",
        "был",
        "были",
        "было",
        "этой",
        "этом",
        "него",
        "ними",
    }
)
_FACT_ANCHOR_QUERY = (
    "конкретные договорённости, сроки, дедлайны, обязательства сторон, "
    "ограничения, лимиты, бюджет, суммы, условия и следующие шаги"
)


def _is_generic_recap_query(query: str) -> bool:
    """Return True when `query` only contains meta-words like 'обсуждали / прошлой встрече'."""
    words = _WORD_RE.findall((query or "").lower().replace("ё", "е"))
    if not words:
        return True
    return all(any(w.startswith(stem) for stem in _GENERIC_RECAP_STEMS) for w in words)


def _deduplicate_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop near-duplicate key_facts (>65% stem overlap) while preserving priority order."""
    kept: list[dict[str, Any]] = []
    seen_stems: list[set[str]] = []
    for item in facts:
        text = str(item.get("fact") or "").strip()
        if not text:
            continue
        stems = {
            w[:5] if len(w) >= 6 else w
            for w in _WORD_RE.findall(text.lower().replace("ё", "е"))
        }
        if stems and any(
            len(stems & prev) / max(1, min(len(stems), len(prev))) >= 0.65
            for prev in seen_stems
        ):
            continue
        kept.append(item)
        if stems:
            seen_stems.append(stems)
    return kept


def _trim_chunk_text(text: str, max_chars: int = 780) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0]
    return (cut or cleaned[:max_chars]).rstrip(" ,;:") + "…"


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
    """Implements `search_memory` with data-driven `sort_by='relevance' | 'newest'`."""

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

    def _build_latest_meetings_payload(
        self,
        *,
        limit: int = 2,
        compact: bool = False,
    ) -> list[dict[str, Any]]:
        if self.repo is None:
            return []
        raw_meetings = self.repo.list_meetings(limit=50)
        ordered = sorted(
            raw_meetings,
            key=lambda m: _parse_iso_utc(m.started_at),
            reverse=True,
        )[:limit]
        return [
            self._serialize_meeting_brief(meeting, rank=rank, compact=compact or rank > 1)
            for rank, meeting in enumerate(ordered, start=1)
        ]

    def _serialize_meeting_brief(
        self,
        meeting: MeetingRecord,
        *,
        rank: int,
        compact: bool = False,
    ) -> dict[str, Any]:
        assert self.repo is not None
        duration_min = max(1, round(meeting.duration_sec / 60)) if meeting.duration_sec > 0 else 0
        entry: dict[str, Any] = {
            "rank": rank,
            "is_latest_recorded": rank == 1,
            "meeting_id": meeting.id,
            "title": meeting.title,
            "started_at": _format_local_dt(meeting.started_at, self.timezone),
            "duration_minutes": duration_min,
            "status": meeting.status,
            "participants": meeting.participants or [],
        }

        if meeting.summary_json:
            sj = meeting.summary_json
            if rank > 1:
                # Keep secondary (older) meetings ultra-compact so they don't bloat context
                summary_short = str(sj.get("executive_summary") or "").strip()
                if summary_short:
                    entry["executive_summary"] = _trim_chunk_text(summary_short, 220)
                return entry

            raw_facts = sj.get("key_facts") or []
            if raw_facts:
                # Prioritize confirmed facts over tentative estimates and drop near-duplicates
                sorted_facts = sorted(
                    (f for f in raw_facts if isinstance(f, dict) and f.get("fact")),
                    key=lambda f: 0 if f.get("status", "confirmed") == "confirmed" else 1,
                )
                deduped = _deduplicate_facts(sorted_facts)
                entry["key_facts"] = [
                    {
                        "category": str(f.get("category") or "fact"),
                        "fact": str(f.get("fact") or "").strip(),
                        "status": str(f.get("status") or "confirmed"),
                    }
                    for f in deduped[: (6 if compact else 8)]
                ]

            entry["executive_summary"] = str(sj.get("executive_summary") or "").strip()

            if not compact:
                # Omit verbose topics/chapters_outline when key_facts already cover the specifics
                if not entry.get("key_facts"):
                    topics = sj.get("topics") or []
                    if topics:
                        entry["topics"] = [
                            {
                                "topic": str(t.get("topic") or ""),
                                "summary": str(t.get("summary") or ""),
                            }
                            for t in topics[:4]
                        ]
                decisions = sj.get("decisions") or []
                if decisions:
                    entry["decisions"] = [str(d) for d in decisions[:4]]
                open_questions = sj.get("open_questions") or []
                if open_questions:
                    entry["open_questions"] = [str(q) for q in open_questions[:2]]

            # Include action items (live SQLite rows preferred, fallback to summary_json)
            db_items = self.repo.list_action_items(meeting_id=meeting.id, limit=10)
            if db_items:
                entry["action_items"] = [
                    {
                        "title": item.title,
                        "assignee": item.assignee,
                        "due_date": item.due_date,
                        "status": item.status,
                    }
                    for item in db_items[: (2 if compact else 4)]
                ]
            elif sj.get("action_items"):
                entry["action_items"] = [
                    {
                        "title": str(ai.get("title") or ""),
                        "assignee": ai.get("assignee"),
                        "due_date": ai.get("due_date"),
                    }
                    for ai in (sj.get("action_items") or [])[: (2 if compact else 4)]
                    if isinstance(ai, dict) and ai.get("title")
                ]
        elif meeting.summary_md:
            entry["summary_md"] = meeting.summary_md[: (450 if compact else 1200)]
        else:
            excerpt = _build_segments_excerpt(
                self.repo, meeting.id, max_chars=(450 if compact else 1400)
            )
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

    def _filter_rag_hits(self, hits: list[Any], *, max_results: int = 5) -> tuple[list[Any], bool]:
        """Prune low-score tail noise and redundant chapter summaries after reranking."""
        if not hits:
            return [], False
        has_reranker = self.rag_store.reranker is not None
        top_score = float(hits[0].rrf_score)
        low_confidence = bool(has_reranker and top_score < 0.12)

        filtered: list[Any] = []
        segment_count = 0
        chapter_count = 0
        cutoff = max(0.12, 0.20 * top_score) if (has_reranker and top_score >= 0.35) else -1.0

        for h in hits:
            score = float(h.rrf_score)
            if cutoff > 0 and len(filtered) >= 2 and score < cutoff:
                continue
            if h.source_type == "meeting_chapter":
                # Drop noisy chapter summaries once 2+ higher-scoring direct segments are present,
                # and never include more than 1 chapter card in the same answer context.
                if segment_count >= 2 or chapter_count >= 1:
                    continue
                chapter_count += 1
            elif h.source_type == "meeting_segment":
                segment_count += 1
            filtered.append(h)
            if len(filtered) >= max_results:
                break

        return filtered or hits[:2], low_confidence

    @staticmethod
    def _serialize_hit(h: Any, *, max_chars: int = 780) -> dict[str, Any]:
        return {
            "source_type": h.source_type,
            "source_id": h.source_id,
            "title": h.title,
            "content": _trim_chunk_text(h.content, max_chars=max_chars),
            "metadata": h.metadata,
            "score": round(h.rrf_score, 5),
        }

    def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        source_filter = str(args.get("source_filter") or "all")
        sort_by = str(args.get("sort_by") or ("newest" if not query else "relevance")).lower()
        if sort_by not in {"relevance", "newest"}:
            sort_by = "relevance"
        if sort_by == "newest" and query and _is_generic_recap_query(query):
            query = ""
        date_from = str(args.get("date_from") or "").strip() or None
        top_k = max(1, min(10, int(args.get("top_k") or 5)))

        if not query and sort_by != "newest":
            return {"ok": False, "error": "Поисковый запрос пуст."}

        # Chronological newest-first retrieval (data-driven via sort_by="newest")
        if sort_by == "newest":
            payload: dict[str, Any] = {
                "ok": True,
                "query": query,
                "sort_by": "newest",
                "source_filter": source_filter,
            }
            if self.repo is not None and source_filter in {"all", "meetings"}:
                # When a specific topic query is passed with sort_by='newest', keep brief compact
                # so pinpoint segment `results` are not buried under verbose topics.
                compact_brief = source_filter == "all" or bool(query)
                latest_meetings = self._build_latest_meetings_payload(
                    limit=1 if (source_filter == "meetings" and query) else min(2, top_k),
                    compact=compact_brief,
                )
                if latest_meetings:
                    payload["latest_recorded_meetings"] = latest_meetings
                    if source_filter == "meetings":
                        newest = latest_meetings[0]
                        payload["latest_meeting_hint"] = (
                            f"Самая последняя по дате и времени записанная встреча — "
                            f"«{newest['title']}» от {newest['started_at']} "
                            f"({newest['duration_minutes']} мин., статус: {newest['status']})."
                        )
            if self.repo is not None and source_filter in {"all", "notes"}:
                notes = self.repo.list_notes(limit=top_k)
                if notes:
                    payload["latest_notes"] = [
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
            if self.repo is not None and source_filter in {"all", "action_items"}:
                items = self.repo.list_action_items(status="open", limit=top_k)
                if items:
                    payload["latest_action_items"] = [
                        {
                            "task_id": i.id,
                            "title": i.title,
                            "assignee": i.assignee,
                            "due_date": i.due_date,
                            "priority": i.priority,
                        }
                        for i in items
                    ]

            # For the newest meeting: attach concrete fact_highlights fallback when key_facts are
            # absent (older/un-summarized recordings), and scope query retrieval strictly to it.
            rag_results: list[dict[str, Any]] = []
            newest_meeting = (
                payload["latest_recorded_meetings"][0]
                if payload.get("latest_recorded_meetings")
                else None
            )
            newest_mid = newest_meeting["meeting_id"] if newest_meeting else None

            if newest_meeting is not None and not query and not newest_meeting.get("key_facts"):
                fact_hits = self.rag_store.search_within_source(
                    newest_mid,
                    _FACT_ANCHOR_QUERY,
                    source_types=("meeting_segment",),
                    top_k=3,
                    fact_boost=0.06,
                    use_reranker=False,
                )
                if fact_hits:
                    newest_meeting["fact_highlights"] = [
                        {
                            "excerpt": h.content[:420].rstrip(),
                            "start_ms": h.metadata.get("start_ms"),
                        }
                        for h in fact_hits
                    ]

            if query:
                if newest_mid and source_filter == "meetings":
                    scoped_hits = self.rag_store.search_within_source(
                        newest_mid,
                        query,
                        source_types=(
                            "meeting_chapter",
                            "meeting_segment",
                            "meeting_facts",
                            "meeting_summary",
                        ),
                        top_k=max(4, min(6, top_k)),
                        fact_boost=0.02,
                        use_reranker=True,
                    )
                    pruned_hits, low_conf = self._filter_rag_hits(
                        scoped_hits, max_results=min(4, max(2, top_k))
                    )
                    rag_results = [self._serialize_hit(h) for h in pruned_hits]
                    # Place pinpoint transcript results BEFORE general meeting brief so the LLM
                    # answers the specific question directly from the matched segments.
                    ordered_payload: dict[str, Any] = {
                        "ok": True,
                        "query": query,
                        "sort_by": "newest",
                        "source_filter": source_filter,
                        "count": len(rag_results),
                        "results": rag_results,
                    }
                    if low_conf:
                        ordered_payload["low_confidence"] = True
                    if payload.get("latest_meeting_hint"):
                        ordered_payload["latest_meeting_hint"] = payload["latest_meeting_hint"]
                    if newest_meeting is not None:
                        ordered_payload["latest_recorded_meetings"] = [
                            {
                                k: newest_meeting[k]
                                for k in (
                                    "rank",
                                    "is_latest_recorded",
                                    "meeting_id",
                                    "title",
                                    "started_at",
                                    "key_facts",
                                )
                                if k in newest_meeting
                            }
                        ]
                    return ordered_payload
                else:
                    try:
                        hits = self.rag_store.search(
                            query=query,
                            top_k=top_k,
                            source_filter=source_filter,
                            date_from=date_from,
                        )
                    except ValueError as exc:
                        return {"ok": False, "error": str(exc)}
                    scoped_only = [
                        h
                        for h in hits
                        if not (
                            newest_mid
                            and h.source_type
                            in {
                                "meeting_summary",
                                "meeting_facts",
                                "meeting_chapter",
                                "meeting_segment",
                            }
                            and h.source_id != newest_mid
                        )
                    ]
                    pruned_hits, low_conf = self._filter_rag_hits(
                        scoped_only, max_results=min(4, top_k)
                    )
                    rag_results = [self._serialize_hit(h) for h in pruned_hits]
                    if low_conf:
                        payload["low_confidence"] = True
            payload["count"] = len(rag_results)
            payload["results"] = rag_results
            return payload

        # Relevance-ranked hybrid RAG search
        try:
            hits = self.rag_store.search(
                query=query,
                top_k=top_k,
                source_filter=source_filter,
                date_from=date_from,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        # Automatic broad fallback when a narrow source_filter (e.g. 'notes') finds nothing
        # or only low-confidence noise while another source has a strong match.
        narrow_top = float(hits[0].rrf_score) if hits else 0.0
        needs_broad = not hits or (
            self.rag_store.reranker is not None and narrow_top < 0.15
        )
        if source_filter != "all" and needs_broad:
            broad_hits = self.rag_store.search(
                query=query,
                top_k=top_k,
                source_filter="all",
                date_from=date_from,
            )
            broad_top = float(broad_hits[0].rrf_score) if broad_hits else 0.0
            if broad_hits and (not hits or broad_top > narrow_top + 0.15):
                hits = broad_hits
                source_filter = "all"

        pruned_hits, low_conf = self._filter_rag_hits(hits, max_results=top_k)
        results = [self._serialize_hit(h) for h in pruned_hits]

        scheduled_matches: list[dict[str, Any]] = []
        if self.repo is not None and source_filter in {"all", "meetings"}:
            q_tokens = [w.lower()[:5] for w in _WORD_RE.findall(query)]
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

        payload = {
            "ok": True,
            "query": query,
            "sort_by": "relevance",
            "count": len(results),
            "results": results,
        }
        if low_conf:
            payload["low_confidence"] = True
        if scheduled_matches:
            payload["scheduled_calendar_events"] = scheduled_matches[:5]
        return payload
