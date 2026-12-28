from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from brain.llm_client import LlamaServerClient, LlamaServerError
from brain.rag import HybridRagStore
from brain.tool_schemas import MEETING_PROTOCOL_SCHEMA
from config import AppConfig
from core.events import EventBus, MeetingReadyEvent
from storage.repositories import (
    GlossaryTermRecord,
    MeetingRecord,
    MeetingSegmentRecord,
    StorageRepository,
)
from voice.meeting_pipeline import (
    build_meeting_markdown,
    format_timestamp_ms,
    render_protocol_markdown,
)

logger = logging.getLogger(__name__)

SUMMARY_LLM_TIMEOUT_SEC = 180.0
_REDUCE_BATCH_MAX_TOKENS = 2800
_REDUCE_BATCH_SIZE = 4

INTERMEDIATE_REDUCE_SCHEMA: dict[str, Any] = {
    "name": "meeting_reduce_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "topics": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "summary": {"type": "string"},
                    },
                    "required": ["topic", "summary"],
                    "additionalProperties": False,
                },
            },
            "decisions": {"type": "array", "items": {"type": "string"}},
            "action_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "assignee": {"type": ["string", "null"]},
                        "due_date": {"type": ["string", "null"]},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "source_quote": {"type": "string"},
                    },
                    "required": ["title", "assignee", "due_date", "priority", "source_quote"],
                    "additionalProperties": False,
                },
            },
            "open_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["topics", "decisions", "action_items", "open_questions"],
        "additionalProperties": False,
    },
}


class ProtocolTopic(BaseModel):
    topic: str
    summary: str


class ProtocolActionItem(BaseModel):
    title: str
    assignee: str | None = None
    due_date: str | None = None
    priority: Literal["low", "medium", "high"] = "medium"
    source_quote: str = ""


class MeetingProtocol(BaseModel):
    title: str
    executive_summary: str
    topics: list[ProtocolTopic] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ProtocolActionItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


MAP_BLOCK_SCHEMA: dict[str, Any] = {
    "name": "meeting_map_block",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "topics": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "summary": {"type": "string"},
                    },
                    "required": ["topic", "summary"],
                    "additionalProperties": False,
                },
            },
            "decisions": {"type": "array", "items": {"type": "string"}},
            "action_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "assignee": {"type": ["string", "null"]},
                        "due_date": {"type": ["string", "null"]},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "source_quote": {"type": "string"},
                    },
                    "required": ["title", "assignee", "due_date", "priority", "source_quote"],
                    "additionalProperties": False,
                },
            },
            "open_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["topics", "decisions", "action_items", "open_questions"],
        "additionalProperties": False,
    },
}


def estimate_tokens(text: str) -> int:
    """Conservative token count estimator for Russian/English mixed text (~2.2 chars/token)."""
    if not text:
        return 0
    return max(1, int(len(text) / 2.2) + 1)


def apply_glossary_replacements(text: str, glossary: list[GlossaryTermRecord]) -> str:
    """Deterministic case-insensitive replacement of known STT distortion aliases."""
    result = text
    # Sort aliases longest-first to avoid partial replacement shadowing longer phrases
    pairs: list[tuple[str, str]] = []
    for term in glossary:
        for alias in term.aliases:
            if alias.strip():
                pairs.append((alias.strip(), term.canonical))
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

    for alias, canonical in pairs:
        pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", flags=re.IGNORECASE)
        result = pattern.sub(canonical, result)
    return result


def split_segments_into_blocks(
    segments: list[MeetingSegmentRecord],
    *,
    max_tokens: int = 2000,
    overlap_segments: int = 2,
) -> list[list[MeetingSegmentRecord]]:
    """Split transcript segments into ~2000-token blocks with 2-segment overlap (SPEC 5.3)."""
    if not segments:
        return []

    blocks: list[list[MeetingSegmentRecord]] = []
    idx = 0
    total = len(segments)
    while idx < total:
        block: list[MeetingSegmentRecord] = []
        used_tokens = 0
        start_idx = idx
        while idx < total:
            seg = segments[idx]
            seg_tokens = estimate_tokens(f"[{seg.id}] {seg.display_name}: {seg.text}") + 8
            if block and (used_tokens + seg_tokens) > max_tokens:
                break
            block.append(seg)
            used_tokens += seg_tokens
            idx += 1

        blocks.append(block)
        if idx >= total:
            break
        # Step back by overlap_segments (never getting stuck on a single huge segment)
        step_back = min(overlap_segments, max(0, len(block) - 1))
        next_idx = idx - step_back
        idx = next_idx if next_idx > start_idx else idx

    return blocks


def _format_glossary_for_prompt(glossary: list[GlossaryTermRecord]) -> str:
    if not glossary:
        return "Глоссарий пуст."
    lines = []
    for t in glossary:
        aliases = ", ".join(t.aliases) if t.aliases else "—"
        desc = f" ({t.description})" if t.description else ""
        lines.append(f"- {t.canonical} [{t.category}] | частые искажения: {aliases}{desc}")
    return "\n".join(lines)


def _format_block_for_prompt(segments: list[MeetingSegmentRecord]) -> str:
    lines = []
    for seg in segments:
        ts = format_timestamp_ms(seg.start_ms)
        lines.append(f"[id={seg.id} | {ts}] {seg.display_name}: {seg.text}")
    return "\n".join(lines)


def _safe_filename(title: str, meeting_id: str) -> str:
    slug = re.sub(r"[^\w\s-]+", "", title, flags=re.UNICODE).strip()
    slug = re.sub(r"\s+", "_", slug)[:60]
    return f"{slug or 'meeting'}_{meeting_id[:8]}.md"


class MeetingPostProcessor:
    """Post-processes recorded meetings via Glossary correction + Map-Reduce LLM summary."""

    def __init__(
        self,
        config: AppConfig,
        *,
        repository: StorageRepository,
        llm_client: LlamaServerClient,
        rag_store: HybridRagStore | None = None,
        event_bus: EventBus | None = None,
        interactive_idle: asyncio.Event | None = None,
    ) -> None:
        self.config = config
        self.repo = repository
        self.llm_client = llm_client
        self.rag_store = rag_store
        self.event_bus = event_bus
        self._interactive_idle = interactive_idle

    async def _wait_for_interactive_idle(self) -> None:
        """Yield LLM slot priority to interactive voice/web turns between Map/Reduce steps."""
        if self._interactive_idle is not None and not self._interactive_idle.is_set():
            await self._interactive_idle.wait()

    async def process_meeting(self, meeting_id: str) -> MeetingRecord:
        meeting = self.repo.get_meeting(meeting_id)
        if meeting is None:
            raise ValueError(f"Meeting not found: {meeting_id}")

        self.repo.update_meeting(meeting_id, status="summarizing", error_message="")
        segments = self.repo.list_segments(meeting_id)
        glossary = self.repo.list_glossary_terms()

        # 1. Deterministic glossary pass first (works even before LLM & catches exact aliases)
        for seg in segments:
            pre_cleaned = apply_glossary_replacements(seg.raw_text, glossary)
            if pre_cleaned != seg.raw_text:
                self.repo.update_segment_clean_text(seg.id, pre_cleaned)
                seg.clean_text = pre_cleaned

        if not segments:
            empty_protocol = MeetingProtocol(
                title=meeting.title,
                executive_summary="Реплики во время записи не распознаны.",
            )
            return await self._finalize_meeting(meeting, empty_protocol, segments)

        # Index transcript segments into RAG immediately so the meeting is searchable even while
        # Map-Reduce summarization runs (or if llama-server is temporarily unavailable).
        if self.rag_store is not None:
            self._index_meeting_segments_to_rag(meeting, segments)

        # 2. Split transcript into ~2000-token blocks with 2-segment overlap
        blocks = split_segments_into_blocks(
            segments,
            max_tokens=self.config.models.llm.summary_chunk_tokens,
            overlap_segments=2,
        )
        glossary_text = _format_glossary_for_prompt(glossary)

        try:
            # 3. Map step per block
            map_outputs: list[dict[str, Any]] = []
            seg_by_id = {s.id: s for s in segments}
            for block_idx, block in enumerate(blocks, start=1):
                await self._wait_for_interactive_idle()
                mapped = await self._run_map_block(
                    block,
                    glossary_text=glossary_text,
                    block_index=block_idx,
                    total_blocks=len(blocks),
                )
                for corr in mapped.get("corrections") or []:
                    seg_id = int(corr["segment_id"])
                    clean_text = str(corr["clean_text"]).strip()
                    orig = seg_by_id.get(seg_id)
                    if (
                        orig is not None
                        and clean_text
                        and len(clean_text) >= int(len(orig.raw_text) * 0.7)
                    ):
                        self.repo.update_segment_clean_text(seg_id, clean_text)
                map_outputs.append(mapped)

            # 4. Reduce step -> strict MeetingProtocolSchema
            protocol = await self._run_reduce(
                meeting=meeting,
                map_outputs=map_outputs,
                glossary_text=glossary_text,
            )
        except (LlamaServerError, ValueError, json.JSONDecodeError) as exc:
            logger.exception("Meeting post-processing failed for %s", meeting_id)
            failed = self.repo.update_meeting(
                meeting_id,
                status="failed",
                error_message=str(exc),
            )
            assert failed is not None
            return failed

        refreshed_segments = self.repo.list_segments(meeting_id)
        return await self._finalize_meeting(meeting, protocol, refreshed_segments)

    async def _run_map_block(
        self,
        block: list[MeetingSegmentRecord],
        *,
        glossary_text: str,
        block_index: int,
        total_blocks: int,
    ) -> dict[str, Any]:
        system_msg = (
            "Ты — корпоративный секретарь. Проанализируй фрагмент расшифровки встречи "
            "с опорой на глоссарий. Кратко и по делу извлеки: "
            "2–4 основные темы (по 1–2 предложения на тему), принятые решения, "
            "конкретные задачи (action items, только если действительно ставились задачи) "
            "и открытые вопросы. Отвечай лаконично, строго по JSON Schema."
        )
        user_msg = (
            f"Фрагмент {block_index} из {total_blocks}.\n\n"
            f"Глоссарий:\n{glossary_text}\n\n"
            f"Расшифровка:\n{_format_block_for_prompt(block)}"
        )
        resp = await self.llm_client.chat_completion(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            enable_thinking=self.config.models.llm.summary_thinking,
            temperature=0.1,
            max_tokens=1024,
            response_format={"type": "json_schema", "json_schema": MAP_BLOCK_SCHEMA},
            timeout_sec=SUMMARY_LLM_TIMEOUT_SEC,
        )
        return json.loads(resp.content)

    async def _run_intermediate_reduce(
        self,
        batch: list[dict[str, Any]],
        *,
        glossary_text: str,
    ) -> dict[str, Any]:
        system_msg = (
            "Ты — корпоративный секретарь. Сожми и объедини несколько промежуточных выжимок "
            "части встречи без дубликатов: оставь 3–5 главных тем (кратко), ключевые решения, "
            "конкретные задачи и открытые вопросы. Отвечай строго по JSON Schema."
        )
        user_msg = (
            f"Глоссарий:\n{glossary_text}\n\n"
            f"Выжимки фрагментов:\n"
            f"{json.dumps(batch, ensure_ascii=False)}"
        )
        resp = await self.llm_client.chat_completion(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            enable_thinking=self.config.models.llm.summary_thinking,
            temperature=0.1,
            max_tokens=1536,
            response_format={"type": "json_schema", "json_schema": INTERMEDIATE_REDUCE_SCHEMA},
            timeout_sec=SUMMARY_LLM_TIMEOUT_SEC,
        )
        return json.loads(resp.content)

    async def _run_reduce(
        self,
        *,
        meeting: MeetingRecord,
        map_outputs: list[dict[str, Any]],
        glossary_text: str,
    ) -> MeetingProtocol:
        compact_inputs = [
            {
                "topics": m.get("topics", []),
                "decisions": m.get("decisions", []),
                "action_items": m.get("action_items", []),
                "open_questions": m.get("open_questions", []),
            }
            for m in map_outputs
        ]

        # Hierarchical reduce for long (60–120+ min) meetings so Reduce never overflows ctx_size
        while (
            len(compact_inputs) > 1
            and estimate_tokens(json.dumps(compact_inputs, ensure_ascii=False))
            > _REDUCE_BATCH_MAX_TOKENS
        ):
            next_level: list[dict[str, Any]] = []
            for idx in range(0, len(compact_inputs), _REDUCE_BATCH_SIZE):
                batch = compact_inputs[idx : idx + _REDUCE_BATCH_SIZE]
                if len(batch) == 1:
                    next_level.append(batch[0])
                else:
                    await self._wait_for_interactive_idle()
                    merged = await self._run_intermediate_reduce(
                        batch, glossary_text=glossary_text
                    )
                    next_level.append(merged)
            if len(next_level) >= len(compact_inputs):
                break
            compact_inputs = next_level

        await self._wait_for_interactive_idle()

        system_msg = (
            "Ты — корпоративный секретарь. Объедини промежуточные выжимки по блокам встречи "
            "в единый структурированный протокол без дубликатов: информативный заголовок "
            "(4–10 слов), краткое резюме (3–5 предложений), темы, решения, задачи "
            "(action items с ответственным, сроком YYYY-MM-DD или null, приоритетом и цитатой) "
            "и открытые вопросы. Отвечай строго по JSON Schema."
        )
        user_msg = (
            f"Дата встречи: {meeting.started_at}\n"
            f"Исходное название: {meeting.title}\n\n"
            f"Глоссарий:\n{glossary_text}\n\n"
            f"Промежуточные выжимки:\n"
            f"{json.dumps(compact_inputs, ensure_ascii=False, indent=2)}"
        )
        resp = await self.llm_client.chat_completion(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            enable_thinking=self.config.models.llm.summary_thinking,
            temperature=0.1,
            max_tokens=2048,
            response_format={"type": "json_schema", "json_schema": MEETING_PROTOCOL_SCHEMA},
            timeout_sec=SUMMARY_LLM_TIMEOUT_SEC,
        )
        data = json.loads(resp.content)
        return MeetingProtocol.model_validate(data)

    async def _finalize_meeting(
        self,
        meeting: MeetingRecord,
        protocol: MeetingProtocol,
        segments: list[MeetingSegmentRecord],
    ) -> MeetingRecord:
        protocol_dict = protocol.model_dump()
        summary_md = render_protocol_markdown(protocol_dict)
        speakers = [s.display_name for s in self.repo.list_speakers(meeting.id)]

        # Create action items in SQLite (skip duplicates when reprocessing an existing meeting)
        existing_titles = {
            a.title.strip().lower() for a in self.repo.list_action_items(meeting_id=meeting.id)
        }
        created_items = []
        for item in protocol.action_items:
            if item.title.strip().lower() in existing_titles:
                continue
            existing_titles.add(item.title.strip().lower())
            created_items.append(
                self.repo.create_action_item(
                    title=item.title,
                    assignee=item.assignee,
                    due_date=item.due_date,
                    priority=item.priority,
                    meeting_id=meeting.id,
                    source_quote=item.source_quote,
                )
            )

        updated = self.repo.update_meeting(
            meeting.id,
            title=protocol.title or meeting.title,
            summary_md=summary_md,
            summary_json=protocol_dict,
            participants=speakers,
            status="ready",
            error_message="",
        )
        assert updated is not None

        # Optional Markdown export (e.g. Obsidian vault)
        export_dir = self.config.app.obsidian_export_dir
        if export_dir is not None:
            out_dir = Path(export_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / _safe_filename(updated.title, updated.id)
            out_file.write_text(
                build_meeting_markdown(updated, segments, created_items),
                encoding="utf-8",
            )
            updated = self.repo.update_meeting(meeting.id, exported_path=str(out_file)) or updated

        # Optional RAG indexing (summary, segments, and extracted action items)
        if self.rag_store is not None:
            self._index_meeting_to_rag(updated, segments)
            for item in created_items:
                self._index_action_item_to_rag(item)

        if self.event_bus is not None:
            await self.event_bus.publish(
                MeetingReadyEvent(
                    meeting_id=updated.id,
                    title=updated.title,
                    status=updated.status,
                    action_items_count=len(created_items),
                )
            )
        return updated

    def reindex_meeting_rag(self, meeting_id: str) -> None:
        """Re-index a meeting's summary & segments in RAG (e.g. after renaming speakers)."""
        if self.rag_store is None:
            return
        meeting = self.repo.get_meeting(meeting_id)
        if meeting is None:
            return
        segments = self.repo.list_segments(meeting_id)
        self._index_meeting_to_rag(meeting, segments)

    def _index_action_item_to_rag(self, item: Any) -> None:
        assert self.rag_store is not None
        self.rag_store.delete_source_chunks("action_item", item.id)
        details: list[str] = [item.title]
        if item.assignee:
            details.append(f"Ответственный: {item.assignee}")
        if item.due_date:
            details.append(f"Срок: {item.due_date}")
        if item.source_quote:
            details.append(f"Цитата: {item.source_quote}")
        self.rag_store.index_chunk(
            source_type="action_item",
            source_id=item.id,
            title=item.title,
            content=". ".join(details),
            metadata={
                "date": (item.due_date or item.created_at)[:10],
                "assignee": item.assignee,
                "status": item.status,
                "priority": item.priority,
            },
        )

    def _index_meeting_to_rag(
        self,
        meeting: MeetingRecord,
        segments: list[MeetingSegmentRecord],
    ) -> None:
        assert self.rag_store is not None
        self.rag_store.delete_source_chunks("meeting_summary", meeting.id)

        meeting_date = meeting.started_at[:10]
        if meeting.summary_md:
            self.rag_store.index_chunk(
                source_type="meeting_summary",
                source_id=meeting.id,
                title=meeting.title,
                content=meeting.summary_md,
                metadata={"date": meeting_date, "speakers": meeting.participants or []},
            )

        self._index_meeting_segments_to_rag(meeting, segments)

    def _index_meeting_segments_to_rag(
        self,
        meeting: MeetingRecord,
        segments: list[MeetingSegmentRecord],
    ) -> None:
        assert self.rag_store is not None
        self.rag_store.delete_source_chunks("meeting_segment", meeting.id)
        meeting_date = meeting.started_at[:10]

        # Group segments into ~400-token RAG chunks
        buf: list[str] = []
        buf_speakers: list[str] = []
        chunk_start_ms = 0
        for seg in segments:
            line = f"{seg.display_name}: {seg.text}"
            if not buf:
                chunk_start_ms = seg.start_ms
            if buf and estimate_tokens("\n".join([*buf, line])) > 400:
                self.rag_store.index_chunk(
                    source_type="meeting_segment",
                    source_id=meeting.id,
                    title=meeting.title,
                    content="\n".join(buf),
                    metadata={
                        "date": meeting_date,
                        "speakers": sorted(set(buf_speakers)),
                        "start_ms": chunk_start_ms,
                    },
                )
                buf = [line]
                buf_speakers = [seg.display_name]
                chunk_start_ms = seg.start_ms
            else:
                buf.append(line)
                buf_speakers.append(seg.display_name)

        if buf:
            self.rag_store.index_chunk(
                source_type="meeting_segment",
                source_id=meeting.id,
                title=meeting.title,
                content="\n".join(buf),
                metadata={
                    "date": meeting_date,
                    "speakers": sorted(set(buf_speakers)),
                    "start_ms": chunk_start_ms,
                },
            )

    async def run_worker(
        self,
        queue: asyncio.Queue[str],
        stop_event: asyncio.Event,
    ) -> None:
        """Background queue consumer that post-processes stopped meetings asynchronously."""
        while not stop_event.is_set():
            try:
                meeting_id = await asyncio.wait_for(queue.get(), timeout=0.5)
            except TimeoutError:
                continue
            try:
                await self.process_meeting(meeting_id)
            except Exception:
                logger.exception("Unhandled error in meeting post-processor worker")
            finally:
                queue.task_done()
