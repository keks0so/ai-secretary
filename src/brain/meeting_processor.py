from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from brain.chaptering import RawChapter, segment_meeting_into_chapters
from brain.llm_client import LlamaServerClient, LlamaServerError
from brain.rag import HybridRagStore, RagSearchResult, score_factual_density
from brain.tool_schemas import (
    KEY_FACT_ITEM_SCHEMA,
    KEY_FACTS_EXTRACT_SCHEMA,
    MEETING_PROTOCOL_SCHEMA,
)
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
_REDUCE_BATCH_MAX_TOKENS = 2400
_REDUCE_BATCH_SIZE = 3

INTERMEDIATE_REDUCE_SCHEMA: dict[str, Any] = {
    "name": "meeting_reduce_batch",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "key_facts": {
                "type": "array",
                "maxItems": 8,
                "items": KEY_FACT_ITEM_SCHEMA,
            },
            "topics": {
                "type": "array",
                "maxItems": 4,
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
            "decisions": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
            "action_items": {
                "type": "array",
                "maxItems": 4,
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
            "open_questions": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
        },
        "required": ["key_facts", "topics", "decisions", "action_items", "open_questions"],
        "additionalProperties": False,
    },
}


class ProtocolKeyFact(BaseModel):
    category: Literal["deadline", "commitment", "constraint", "metric"]
    fact: str
    status: Literal["confirmed", "tentative"] = "confirmed"
    quote: str = ""


class ProtocolChapter(BaseModel):
    chapter_index: int
    start_ms: int
    end_ms: int
    title: str
    summary: str
    entities: list[str] = Field(default_factory=list)
    key_facts: list[ProtocolKeyFact] = Field(default_factory=list)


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
    key_facts: list[ProtocolKeyFact] = Field(default_factory=list)
    chapters: list[ProtocolChapter] = Field(default_factory=list)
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
            "chapter_title": {
                "type": "string",
                "description": "Точное название этой смысловой главы (4–10 слов).",
            },
            "chapter_summary": {
                "type": "string",
                "description": (
                    "2–3 плотных предложения без воды о сути главы с сохранением конкретных "
                    "названий систем, законов, условий, сроков и цифр."
                ),
            },
            "entities": {
                "type": "array",
                "maxItems": 10,
                "items": {"type": "string"},
                "description": (
                    "Ключевые упомянутые В ЭТОМ ТЕКСТЕ сущности: названия ИТ/учётных систем, "
                    "законы/постановления, типы документов, числовые пороги/лимиты, "
                    "организации и имена. Запрещено добавлять сущности, которых нет в тексте!"
                ),
            },
            "key_facts": {
                "type": "array",
                "maxItems": 4,
                "items": KEY_FACT_ITEM_SCHEMA,
            },
            "decisions": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
            "action_items": {
                "type": "array",
                "maxItems": 2,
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
            "open_questions": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
        },
        "required": [
            "chapter_title",
            "chapter_summary",
            "entities",
            "key_facts",
            "decisions",
            "action_items",
            "open_questions",
        ],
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


def _format_glossary_for_prompt(
    glossary: list[GlossaryTermRecord],
    source_text: str | None = None,
) -> str:
    """Format glossary for LLM prompt; when `source_text` is given, include ONLY matching terms."""
    if not glossary:
        return "Глоссарий не требуется."
    if source_text is not None:
        haystack = source_text.lower().replace("ё", "е")
        relevant = [
            t
            for t in glossary
            if t.canonical.lower().replace("ё", "е") in haystack
            or any(a.strip().lower().replace("ё", "е") in haystack for a in t.aliases if a.strip())
        ]
        if not relevant:
            return "Глоссарий для этого фрагмента не требуется."
        glossary = relevant
    lines = []
    for t in glossary:
        aliases = ", ".join(t.aliases) if t.aliases else "—"
        desc = f" ({t.description})" if t.description else ""
        lines.append(f"- {t.canonical} [{t.category}] | частые искажения: {aliases}{desc}")
    return "\n".join(lines)


def filter_grounded_entities(entities: list[str], source_text: str) -> list[str]:
    """Keep only entities that actually appear in `source_text` (prevents 4B prompt leakage)."""
    if not entities or not source_text:
        return []
    haystack = source_text.lower().replace("ё", "е")
    hay_tokens = [
        tok for tok in re.findall(r"[^\W_]+", haystack, flags=re.UNICODE) if len(tok) >= 2
    ]
    hay_stems = {tok[:4] if len(tok) >= 5 else tok for tok in hay_tokens}

    grounded: list[str] = []
    seen: set[str] = set()
    for raw in entities:
        ent = str(raw).strip()
        if not ent:
            continue
        low = ent.lower().replace("ё", "е")
        if low in seen:
            continue
        ent_tokens = [tok for tok in re.findall(r"[^\W_]+", low, flags=re.UNICODE) if len(tok) >= 2]
        if not ent_tokens:
            continue
        # Entity is grounded if exact substring or at least half of its stems appear in source_text
        if low in haystack:
            seen.add(low)
            grounded.append(ent)
            continue
        matched = sum(
            1 for tok in ent_tokens if (tok[:4] if len(tok) >= 5 else tok) in hay_stems
        )
        if matched >= max(1, (len(ent_tokens) + 1) // 2):
            seen.add(low)
            grounded.append(ent)
    return grounded[:10]


def _format_block_for_prompt(segments: list[MeetingSegmentRecord]) -> str:
    lines = []
    for seg in segments:
        ts = format_timestamp_ms(seg.start_ms)
        lines.append(f"[id={seg.id} | {ts}] {seg.display_name}: {seg.text}")
    return "\n".join(lines)


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_YEAR_PHRASE_RE = re.compile(
    r"(?:\s+(?:в|с|до|к))?\s+(20\d{2})(?:-\d{2}-\d{2}|(?:\s*(?:г\.|года|году|годом|годов)))?",
    flags=re.IGNORECASE,
)

_FACT_EXTRACTION_FACETS: tuple[str, ...] = (
    "договорились, следующие шаги, обязательства, подпишем, пришлём, подготовим, "
    "договор, неразглашение коммерческой тайны, коммерческое предложение",
    "сроки, дедлайн, когда начнём, старт, дата, месяц, неделя, выходные, квартал",
    "ограничения, лимит, тендер, постановление, бюджет, стоимость, сумма, проценты, "
    "порог, правила, требования, условия",
)


def sanitize_due_date(raw: str | None) -> str | None:
    """Keep strictly ISO YYYY-MM-DD dates; drop timestamps like '31:15' or 'Не указано'."""
    if not raw:
        return None
    val = str(raw).strip()
    if _ISO_DATE_RE.match(val):
        return val
    return None


def strip_ungrounded_years(fact: str, quote: str, context: str = "") -> str:
    """Remove 4-digit years (e.g. '2024 года') invented by the LLM when absent from source text."""
    grounded = f"{quote} {context}"

    def _replace(match: re.Match[str]) -> str:
        year = match.group(1)
        if year in grounded:
            return match.group(0)
        return ""

    cleaned = _YEAR_PHRASE_RE.sub(_replace, fact)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip()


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

        # 2. Semantic topic chaptering via E5 TextTiling (splits at real topic shifts)
        chunk_toks = max(40, int(self.config.models.llm.summary_chunk_tokens))
        raw_chapters: list[RawChapter] = segment_meeting_into_chapters(
            segments,
            embedder=self.rag_store.embedder if self.rag_store is not None else None,
            target_chapter_tokens=chunk_toks,
            min_chapter_tokens=max(20, int(chunk_toks * 0.4)),
            max_chapter_tokens=max(40, int(chunk_toks * 1.4)),
        )
        all_transcript_raw = " ".join(s.text for s in segments)
        glossary_text = _format_glossary_for_prompt(glossary, source_text=all_transcript_raw)

        try:
            # 3. Denoised Chapter Card per semantic chapter (1 LLM call per chapter)
            map_outputs: list[dict[str, Any]] = []
            chapter_cards: list[ProtocolChapter] = []
            seg_by_id = {s.id: s for s in segments}
            for raw_ch in raw_chapters:
                await self._wait_for_interactive_idle()
                ch_text = " ".join(s.text for s in raw_ch.segments)
                ch_glossary = _format_glossary_for_prompt(glossary, source_text=ch_text)
                mapped = await self._run_map_block(
                    raw_ch.segments,
                    glossary_text=ch_glossary,
                    block_index=raw_ch.chapter_index,
                    total_blocks=len(raw_chapters),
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

                fallback_topics = mapped.get("topics") or []
                ch_title = str(
                    mapped.get("chapter_title")
                    or (fallback_topics[0].get("topic") if fallback_topics else "")
                    or f"Глава {raw_ch.chapter_index}"
                ).strip()
                ch_summary = strip_ungrounded_years(
                    str(
                        mapped.get("chapter_summary")
                        or (fallback_topics[0].get("summary") if fallback_topics else "")
                    ).strip(),
                    "",
                    ch_text,
                )
                ch_entities = filter_grounded_entities(
                    [str(e).strip() for e in (mapped.get("entities") or []) if str(e).strip()],
                    ch_text,
                )
                mapped["entities"] = ch_entities
                ch_facts: list[ProtocolKeyFact] = []
                for raw_kf in mapped.get("key_facts") or []:
                    try:
                        kf = ProtocolKeyFact.model_validate(raw_kf)
                        kf.fact = strip_ungrounded_years(kf.fact, kf.quote, ch_text)
                        if kf.fact:
                            ch_facts.append(kf)
                    except Exception:
                        continue

                chapter_cards.append(
                    ProtocolChapter(
                        chapter_index=raw_ch.chapter_index,
                        start_ms=raw_ch.start_ms,
                        end_ms=raw_ch.end_ms,
                        title=ch_title,
                        summary=ch_summary,
                        entities=ch_entities,
                        key_facts=ch_facts,
                    )
                )
                map_outputs.append(mapped)

            # 4. Reduce step -> strict MeetingProtocolSchema (sees ALL denoised chapter cards!)
            protocol = await self._run_reduce(
                meeting=meeting,
                map_outputs=map_outputs,
                glossary_text=glossary_text,
                chapters=chapter_cards,
            )
            protocol.chapters = chapter_cards

            # 5. Strip ungrounded years & run quote-grounded FactExtractor over contextual chunks
            all_transcript_text = " ".join(s.text for s in segments)
            protocol.executive_summary = strip_ungrounded_years(
                protocol.executive_summary, "", all_transcript_text
            )
            protocol.decisions = [
                strip_ungrounded_years(d, "", all_transcript_text) for d in protocol.decisions
            ]
            if self.rag_store is not None:
                # Re-index chapters + contextualized segments BEFORE FactExtractor so it sees
                # chapter titles & denoised cards alongside raw verbatim quotes!
                chapter_dicts = [c.model_dump() for c in chapter_cards]
                self._index_meeting_chapters_to_rag(meeting, chapter_dicts)
                self._index_meeting_segments_to_rag(meeting, segments, chapters=chapter_dicts)
                grounded_facts = await self.extract_meeting_key_facts(meeting)
                if grounded_facts:
                    protocol.key_facts = grounded_facts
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

    async def _call_json_schema(
        self,
        *,
        system_msg: str,
        user_msg: str,
        schema: dict[str, Any],
        max_tokens: int,
    ) -> dict[str, Any]:
        """Call llama-server with strict JSON schema; retry once with larger budget if cut off."""
        resp = await self.llm_client.chat_completion(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            enable_thinking=self.config.models.llm.summary_thinking,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_schema", "json_schema": schema},
            timeout_sec=SUMMARY_LLM_TIMEOUT_SEC,
            lora_scale=self.config.models.llm.lora_synthesis_scale,
        )
        try:
            return json.loads(resp.content)
        except json.JSONDecodeError:
            logger.warning(
                "JSON truncated for schema=%s (max_tokens=%d, chars=%d); retrying concisely",
                schema.get("name"),
                max_tokens,
                len(resp.content or ""),
            )
            retry_resp = await self.llm_client.chat_completion(
                [
                    {
                        "role": "system",
                        "content": (
                            f"{system_msg}\n"
                            "КРИТИЧНО: пиши максимально сжато (короткие фразы по 1 предложению, "
                            "цитаты до 8 слов), чтобы JSON гарантированно завершился!"
                        ),
                    },
                    {"role": "user", "content": user_msg},
                ],
                enable_thinking=self.config.models.llm.summary_thinking,
                temperature=0.1,
                max_tokens=max_tokens + 1024,
                response_format={"type": "json_schema", "json_schema": schema},
                timeout_sec=SUMMARY_LLM_TIMEOUT_SEC,
            )
            return json.loads(retry_resp.content)

    async def _run_map_block(
        self,
        block: list[MeetingSegmentRecord],
        *,
        glossary_text: str,
        block_index: int,
        total_blocks: int,
    ) -> dict[str, Any]:
        start_ts = format_timestamp_ms(block[0].start_ms) if block else "00:00"
        end_ts = format_timestamp_ms(block[-1].end_ms) if block else "00:00"
        system_msg = (
            "Ты — точный корпоративный секретарь. Очисти от устной воды смысловую главу "
            "расшифровки встречи и составь плотную карточку главы (строго по JSON Schema):\n"
            "- chapter_title: информативное название главы (4–10 слов).\n"
            "- chapter_summary: 2–3 ёмких предложения без воды о сути главы с сохранением "
            "точных названий систем, законов, условий, сроков и цифр (если спикер приводит "
            "условный пример со словами «допустим / например», прямо укажи «условный пример»).\n"
            "- entities (до 10): ТОЛЬКО сущности, реально прозвучавшие в тексте этой главы "
            "(ИТ-системы, постановления, документы, пороги, числа, компании, имена). "
            "НЕ добавляй ничего, чего нет в тексте!\n"
            "- key_facts (0–4): реальные сроки (deadline), обязательства (commitment), ограничения "
            "(constraint) и реальные цифры (metric) с короткой цитатой (quote, 5–12 слов). "
            "Учебные примеры («допустим», «фантазирую») НЕ записывай как confirmed — пропусти "
            "или пометь status='tentative' и «условный пример». Не додумывай год, если его нет!\n"
            "- decisions (до 3), action_items (до 2, только реальные поручения; due_date ТОЛЬКО "
            "YYYY-MM-DD или null, НЕ таймкод!), open_questions (до 2)."
        )
        user_msg = (
            f"Глава {block_index} из {total_blocks} [{start_ts}–{end_ts}].\n\n"
            f"Глоссарий:\n{glossary_text}\n\n"
            f"Расшифровка главы:\n{_format_block_for_prompt(block)}"
        )
        return await self._call_json_schema(
            system_msg=system_msg,
            user_msg=user_msg,
            schema=MAP_BLOCK_SCHEMA,
            max_tokens=1536,
        )

    async def _run_intermediate_reduce(
        self,
        batch: list[dict[str, Any]],
        *,
        glossary_text: str,
    ) -> dict[str, Any]:
        system_msg = (
            "Ты — корпоративный секретарь. Сожми и объедини промежуточные выжимки части встречи "
            "без дубликатов (короткие ёмкие формулировки, цитаты до 10 слов): ОБЯЗАТЕЛЬНО сохрани "
            "в key_facts (до 8 штук) все подтверждённые сроки, обязательства сторон (NDA, КП, "
            "передача данных, программа), ограничения/лимиты/системы и реальные цифры — не стирай "
            "конкретику в общие слова! Оставь до 4 главных тем, до 4 решений, до 4 задач и до 3 "
            "открытых вопросов. Отвечай строго по JSON Schema."
        )
        user_msg = (
            f"Глоссарий:\n{glossary_text}\n\n"
            f"Выжимки фрагментов:\n"
            f"{json.dumps(batch, ensure_ascii=False)}"
        )
        return await self._call_json_schema(
            system_msg=system_msg,
            user_msg=user_msg,
            schema=INTERMEDIATE_REDUCE_SCHEMA,
            max_tokens=2560,
        )

    async def _run_reduce(
        self,
        *,
        meeting: MeetingRecord,
        map_outputs: list[dict[str, Any]],
        glossary_text: str,
        chapters: list[ProtocolChapter] | None = None,
    ) -> MeetingProtocol:
        compact_inputs: list[dict[str, Any]] = []
        for idx, m in enumerate(map_outputs):
            ch_entry: dict[str, Any] = {
                "chapter_title": m.get("chapter_title")
                or (chapters[idx].title if chapters and idx < len(chapters) else ""),
                "chapter_summary": m.get("chapter_summary")
                or (chapters[idx].summary if chapters and idx < len(chapters) else ""),
                "entities": (m.get("entities") or [])[:8],
                "decisions": m.get("decisions", []),
                "action_items": m.get("action_items", []),
                "open_questions": m.get("open_questions", []),
            }
            if m.get("topics"):
                ch_entry["topics"] = m["topics"]
            compact_inputs.append(ch_entry)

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
            "в единый структурированный протокол без дубликатов (лаконично, цитаты до 12 слов):\n"
            "- title: информативный заголовок (4–10 слов).\n"
            "- executive_summary: 3–5 ёмких предложений, включающих главные договорённости, "
            "сроки и условия (не ограничивайся общими словами!).\n"
            "- key_facts: 5–10 важнейших конкретных фактов встречи (подтверждённые confirmed "
            "в приоритете над предварительными ориентирами tentative) — реальные сроки, "
            "обязательства сторон, ограничения/лимиты/системы и конкретные цифры. Не включай "
            "вымышленные учебные примеры.\n"
            "- topics (до 5), decisions (до 5), action_items (до 5, с ответственным, сроком "
            "YYYY-MM-DD или null, приоритетом и короткой цитатой) и open_questions (до 4). "
            "Отвечай строго по JSON Schema."
        )
        user_msg = (
            f"Дата встречи: {meeting.started_at}\n"
            f"Исходное название: {meeting.title}\n\n"
            f"Глоссарий:\n{glossary_text}\n\n"
            f"Промежуточные выжимки:\n"
            f"{json.dumps(compact_inputs, ensure_ascii=False, indent=2)}"
        )
        data = await self._call_json_schema(
            system_msg=system_msg,
            user_msg=user_msg,
            schema=MEETING_PROTOCOL_SCHEMA,
            max_tokens=3072,
        )
        protocol = MeetingProtocol.model_validate(data)
        for item in protocol.action_items:
            item.due_date = sanitize_due_date(item.due_date)
        return protocol

    async def extract_meeting_key_facts(
        self,
        meeting: MeetingRecord,
    ) -> list[ProtocolKeyFact]:
        """Single-pass RAG-guided extraction of verified deadlines, commitments, limits & metrics.

        Pulls the highest-signal concrete chunks across 3 domain-general facets plus the
        closing 25% wrap-up segments so real agreements survive without multi-hop compression loss.
        """
        if self.rag_store is None:
            return []

        by_id: dict[int, RagSearchResult] = {}
        for facet_query in _FACT_EXTRACTION_FACETS:
            hits = self.rag_store.search_within_source(
                meeting.id,
                facet_query,
                source_types=("meeting_chapter", "meeting_segment"),
                top_k=2,
                fact_boost=0.04,
                use_reranker=False,
            )
            for hit in hits:
                by_id[hit.chunk_id] = hit

        # Always include top-2 highest factual-density chunks from the closing 25% of the meeting
        with self.rag_store.db.connection() as conn:
            all_rows = conn.execute(
                """
                SELECT id, title, content, metadata_json
                FROM rag_chunks
                WHERE source_id = ? AND source_type = 'meeting_segment'
                ORDER BY id ASC
                """,
                (meeting.id,),
            ).fetchall()

        if all_rows:
            tail_start = int(len(all_rows) * 0.75)
            tail_rows = all_rows[tail_start:]
            tail_ranked = sorted(
                tail_rows,
                key=lambda r: score_factual_density(r["content"]),
                reverse=True,
            )[:2]
            for row in tail_ranked:
                cid = int(row["id"])
                if cid not in by_id:
                    by_id[cid] = RagSearchResult(
                        chunk_id=cid,
                        source_type="meeting_segment",
                        source_id=meeting.id,
                        title=row["title"],
                        content=row["content"],
                        metadata=json.loads(row["metadata_json"]),
                        rrf_score=1.0,
                        vec_rank=None,
                        fts_rank=None,
                    )

        if not by_id:
            return []

        selected = sorted(
            by_id.values(),
            key=lambda h: int(h.metadata.get("start_ms") or 0),
        )[:7]
        context_blocks: list[str] = []
        raw_context_parts: list[str] = []
        for hit in selected:
            ts = format_timestamp_ms(int(hit.metadata.get("start_ms") or 0))
            context_blocks.append(f"[{ts}] {hit.content}")
            raw_context_parts.append(hit.content)
        full_context = "\n".join(raw_context_parts)

        system_msg = (
            "Ты — точный корпоративный секретарь. Извлеки из фрагментов расшифровки 4–8 самых "
            "важных реальных фактов встречи (key_facts), каждый ОБЯЗАТЕЛЬНО подтверждая короткой "
            "дословной цитатой из текста (quote, 5–15 слов):\n"
            "- commitment: конкретные договорённости и шаги сторон (что подпишут, пришлют, "
            "подготовят — например NDA, КП, программа, договор).\n"
            "- deadline: реальные сроки, старт, дедлайны подготовки (пиши СРОК ТОЧНО как в речи, "
            "например «с января», «за выходные» — НИКОГДА не додумывай год!).\n"
            "- constraint: реальные ограничения, законы/постановления, пороги/лимиты, условия "
            "закупок/тендеров, используемые системы.\n"
            "- metric: важные реальные цифры, лимиты, объёмы, суммы проекта.\n"
            "СТРОГИЕ ЗАПРЕТЫ:\n"
            "1. Никогда не придумывай даты, месяцы или годы, которых нет в цитате!\n"
            "2. НЕ включай гипотетические учебные примеры («допустим, 5 тысяч / миллион», "
            "«я фантазирую»).\n"
            "3. Предварительные ориентиры помечай status='tentative', твёрдые факты и условия — "
            "status='confirmed'. Отвечай строго по JSON Schema."
        )
        user_msg = (
            f"Название встречи: {meeting.title}\n\n"
            f"Фрагменты расшифровки:\n" + "\n\n".join(context_blocks)
        )

        await self._wait_for_interactive_idle()
        try:
            data = await self._call_json_schema(
                system_msg=system_msg,
                user_msg=user_msg,
                schema=KEY_FACTS_EXTRACT_SCHEMA,
                max_tokens=1280,
            )
        except (LlamaServerError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Dedicated key_facts extraction skipped for %s: %s", meeting.id, exc)
            return []

        facts: list[ProtocolKeyFact] = []
        for raw_item in data.get("key_facts") or []:
            try:
                kf = ProtocolKeyFact.model_validate(raw_item)
            except Exception:
                continue
            kf.fact = strip_ungrounded_years(kf.fact, kf.quote, full_context)
            if kf.fact:
                facts.append(kf)
        return facts

    async def refresh_meeting_key_facts(self, meeting_id: str) -> MeetingRecord:
        """Fast (~15s) refresh of key_facts + RAG meeting_facts on an already-processed meeting."""
        meeting = self.repo.get_meeting(meeting_id)
        if meeting is None:
            raise ValueError(f"Meeting not found: {meeting_id}")
        segments = self.repo.list_segments(meeting_id)
        if self.rag_store is not None:
            with self.rag_store.db.connection() as conn:
                seg_cnt = conn.execute(
                    "SELECT COUNT(*) FROM rag_chunks "
                    "WHERE source_id = ? AND source_type = 'meeting_segment'",
                    (meeting_id,),
                ).fetchone()[0]
            if seg_cnt == 0 and segments:
                self._index_meeting_segments_to_rag(meeting, segments)

        facts = await self.extract_meeting_key_facts(meeting)
        sj = dict(meeting.summary_json or {})
        sj["key_facts"] = [f.model_dump() for f in facts]
        # Also clean any malformed due_dates in existing summary_json & SQLite action_items
        for ai in sj.get("action_items") or []:
            if isinstance(ai, dict) and "due_date" in ai:
                ai["due_date"] = sanitize_due_date(ai.get("due_date"))
        for db_item in self.repo.list_action_items(meeting_id=meeting_id, limit=50):
            clean_due = sanitize_due_date(db_item.due_date)
            if clean_due != db_item.due_date:
                with self.repo.db.connection() as conn:
                    conn.execute(
                        "UPDATE action_items SET due_date = ? WHERE id = ?",
                        (clean_due, db_item.id),
                    )
        summary_md = render_protocol_markdown(sj)
        updated = self.repo.update_meeting(
            meeting_id,
            summary_json=sj,
            summary_md=summary_md,
            status="ready",
            error_message="",
        )
        assert updated is not None
        if self.rag_store is not None:
            self._index_meeting_to_rag(updated, segments)
        return updated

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
            item.due_date = sanitize_due_date(item.due_date)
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
        self.rag_store.delete_source_chunks("meeting_facts", meeting.id)
        self.rag_store.delete_source_chunks("meeting_chapter", meeting.id)

        meeting_date = meeting.started_at[:10]
        if meeting.summary_md:
            self.rag_store.index_chunk(
                source_type="meeting_summary",
                source_id=meeting.id,
                title=meeting.title,
                content=meeting.summary_md,
                metadata={"date": meeting_date, "speakers": meeting.participants or []},
            )

        # Dedicated compact factual chunk (key_facts + decisions + action_items) for pinpoint RAG
        facts_lines: list[str] = []
        sj = meeting.summary_json or {}
        cat_labels = {
            "deadline": "Срок",
            "commitment": "Обязательство",
            "constraint": "Ограничение",
            "metric": "Цифра",
        }
        for kf in sj.get("key_facts") or []:
            if not isinstance(kf, dict) or not kf.get("fact"):
                continue
            label = cat_labels.get(str(kf.get("category") or ""), "Факт")
            suffix = " (ориентир)" if kf.get("status") == "tentative" else ""
            facts_lines.append(f"[{label}{suffix}] {str(kf['fact']).strip()}")
        for dec in sj.get("decisions") or []:
            if dec:
                facts_lines.append(f"[Решение] {str(dec).strip()}")
        for ai in sj.get("action_items") or []:
            if not isinstance(ai, dict) or not ai.get("title"):
                continue
            parts = [str(ai["title"]).strip()]
            if ai.get("assignee"):
                parts.append(f"ответственный: {ai['assignee']}")
            if ai.get("due_date"):
                parts.append(f"срок: {ai['due_date']}")
            facts_lines.append(f"[Задача] {'; '.join(parts)}")

        if facts_lines:
            self.rag_store.index_chunk(
                source_type="meeting_facts",
                source_id=meeting.id,
                title=f"{meeting.title} — ключевые факты, сроки и обязательства",
                content="\n".join(facts_lines),
                metadata={"date": meeting_date, "speakers": meeting.participants or []},
            )

        chapters = sj.get("chapters") or []
        if chapters:
            self._index_meeting_chapters_to_rag(meeting, chapters)

        self._index_meeting_segments_to_rag(meeting, segments, chapters=chapters)

    def _index_meeting_chapters_to_rag(
        self,
        meeting: MeetingRecord,
        chapters: list[dict[str, Any]],
    ) -> None:
        """Index denoised entity-rich chapter cards as `meeting_chapter` chunks."""
        assert self.rag_store is not None
        self.rag_store.delete_source_chunks("meeting_chapter", meeting.id)
        meeting_date = meeting.started_at[:10]
        for ch in chapters:
            if not isinstance(ch, dict) or not ch.get("title"):
                continue
            idx = int(ch.get("chapter_index") or 0)
            start_ms = int(ch.get("start_ms") or 0)
            end_ms = int(ch.get("end_ms") or 0)
            ts_range = f"{format_timestamp_ms(start_ms)}–{format_timestamp_ms(end_ms)}"
            lines = [f"Глава {idx} [{ts_range}]: {ch['title']}"]
            if ch.get("summary"):
                lines.append(f"Суть: {str(ch['summary']).strip()}")
            entities = [str(e).strip() for e in (ch.get("entities") or []) if str(e).strip()]
            if entities:
                lines.append(f"Сущности: {', '.join(entities)}")
            for kf in ch.get("key_facts") or []:
                if isinstance(kf, dict) and kf.get("fact"):
                    tag = " (ориентир)" if kf.get("status") == "tentative" else ""
                    lines.append(f"Факт{tag}: {str(kf['fact']).strip()}")
            self.rag_store.index_chunk(
                source_type="meeting_chapter",
                source_id=meeting.id,
                title=f"{meeting.title} — Глава {idx}: {ch['title']}",
                content="\n".join(lines),
                metadata={
                    "date": meeting_date,
                    "chapter_index": idx,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "entities": entities,
                },
            )

    @staticmethod
    def _find_chapter_header(
        start_ms: int,
        chapters: list[dict[str, Any]] | None,
    ) -> str:
        """Return Contextual Retrieval header `[Глава N: ...]` for a segment timestamp."""
        if not chapters:
            return ""
        for ch in chapters:
            if not isinstance(ch, dict):
                continue
            c_start = int(ch.get("start_ms") or 0)
            c_end = int(ch.get("end_ms") or 0)
            if c_start <= start_ms <= c_end:
                idx = int(ch.get("chapter_index") or 0)
                title = str(ch.get("title") or "").strip()
                if title:
                    ts = f"{format_timestamp_ms(c_start)}–{format_timestamp_ms(c_end)}"
                    return f"[Глава {idx}: {title} ({ts})]"
        return ""

    def _index_meeting_segments_to_rag(
        self,
        meeting: MeetingRecord,
        segments: list[MeetingSegmentRecord],
        *,
        chapters: list[dict[str, Any]] | None = None,
    ) -> None:
        assert self.rag_store is not None
        self.rag_store.delete_source_chunks("meeting_segment", meeting.id)
        meeting_date = meeting.started_at[:10]

        def _flush(buf_lines: list[str], speakers: list[str], start_ms: int) -> None:
            header = self._find_chapter_header(start_ms, chapters)
            body = "\n".join(buf_lines)
            content = f"{header}\n{body}" if header else body
            self.rag_store.index_chunk(
                source_type="meeting_segment",
                source_id=meeting.id,
                title=meeting.title,
                content=content,
                metadata={
                    "date": meeting_date,
                    "speakers": sorted(set(speakers)),
                    "start_ms": start_ms,
                },
            )

        # Group segments into ~400-token RAG chunks with Contextual Chapter headers
        buf: list[str] = []
        buf_speakers: list[str] = []
        chunk_start_ms = 0
        for seg in segments:
            line = f"{seg.display_name}: {seg.text}"
            if not buf:
                chunk_start_ms = seg.start_ms
            if buf and estimate_tokens("\n".join([*buf, line])) > 400:
                _flush(buf, buf_speakers, chunk_start_ms)
                buf = [line]
                buf_speakers = [seg.display_name]
                chunk_start_ms = seg.start_ms
            else:
                buf.append(line)
                buf_speakers.append(seg.display_name)

        if buf:
            _flush(buf, buf_speakers, chunk_start_ms)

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
