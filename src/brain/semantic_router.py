from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from brain.rag import BaseEmbedder
from brain.tool_schemas import TOOLS_SCHEMA

# Prototype utterances per tool (embedded once with E5 "passage: " prefix, ~60 KB RAM total).
# Used ONLY when registered tools exceed `semantic_filter_min_tools` (e.g. 20+ tools / MCP).
DEFAULT_TOOL_EXAMPLES: dict[str, tuple[str, ...]] = {
    "create_note": (
        "Запиши заметку про новый проект и идею",
        "Сохрани мысль или идею в заметки",
        "Сделай личную заметку по встрече",
        "Зафиксируй идею в локальной базе",
    ),
    "search_memory": (
        "О чём мы договорились с Иваном на прошлой встрече",
        "О чём была крайняя или последняя записанная встреча",
        "Какие у меня заметки прочитай последнюю заметку",
        "Найди в памяти прошлые договорённости протоколы и решения",
    ),
    "manage_action_items": (
        "Создай задачу подготовить отчёт до пятницы",
        "Добавь поручение в список дел",
        "Какие у меня сейчас открытые задачи",
        "Закрой задачу и отметь её выполненной",
    ),
    "create_calendar_event": (
        "Поставь встречу с Иваном завтра в пятнадцать часов",
        "Запланируй созвон в календаре на следующий четверг",
        "Создай событие в календаре на один час",
    ),
    "list_calendar_events": (
        "Что у меня в календаре на сегодня и завтра",
        "Я свободен завтра в пятнадцать часов",
        "Какие встречи запланированы на эту неделю",
        "Покажи моё расписание в календаре",
    ),
    "delete_calendar_event": (
        "Удали встречу с Иваном из календаря",
        "Отмени запланированную встречу на завтра",
    ),
    "manage_meeting_recording": (
        "Начни запись переговоров и транскрибацию встречи",
        "Останови запись текущей встречи",
        "Идёт ли сейчас запись совещания статус",
    ),
    "manage_timer": (
        "Поставь таймер на десять минут",
        "Напомни вытащить пиццу из духовки через пять минут",
        "Поставь будильник или напоминание на восемнадцать часов",
        "Проверь или отмени активный таймер",
    ),
    "get_weather": (
        "Какая сегодня погода на улице и сколько градусов",
        "Что на улицу надеть чтобы было комфортно",
        "Прогноз погоды на завтра или выходные будет ли дождь",
    ),
    "set_device_location": (
        "Я нахожусь в городе Санкт-Петербург",
        "Запомни мой текущий город проживания для погоды",
    ),
    "web_search": (
        "Какой сейчас курс доллара евро и сколько стоит биткоин",
        "Найди в интернете последние новости и факты",
        "Поищи актуальную информацию онлайн",
    ),
    "control_media": (
        "Включи джаз на Spotify или Яндекс Музыке",
        "Поставь музыку плейлист трек исполнителя",
        "Измени громкость поставь на паузу или узнай что сейчас играет",
    ),
}


@dataclass(slots=True)
class ToolCandidate:
    name: str
    score: float


class SemanticToolFilter:
    """Zero-extra-RAM pure semantic router reusing the already-loaded E5 embedder.

    Designed for large tool registries (> `semantic_filter_min_tools`, e.g. 20+ tools / MCP).
    Uses pure cosine similarity without brittle keyword regex hacks.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        *,
        tool_examples: dict[str, Sequence[str]] | None = None,
        top_k: int = 4,
        threshold: float = 0.22,
    ) -> None:
        self.embedder = embedder
        self.top_k = max(1, int(top_k))
        self.threshold = float(threshold)
        self._tool_examples: dict[str, list[str]] = {
            name: list(examples)
            for name, examples in (tool_examples or DEFAULT_TOOL_EXAMPLES).items()
        }
        self._matrix: np.ndarray | None = None
        self._row_tool_names: list[str] = []

    def register_tool_examples(self, tool_name: str, examples: Sequence[str]) -> None:
        """Add or update prototype phrases for a tool and invalidate cached matrix."""
        self._tool_examples[tool_name] = list(examples)
        self._matrix = None
        self._row_tool_names = []

    def _ensure_index(self) -> None:
        if self._matrix is not None:
            return
        texts: list[str] = []
        owners: list[str] = []
        for tool_name, examples in self._tool_examples.items():
            for ex in examples:
                cleaned = ex.strip()
                if cleaned:
                    texts.append(cleaned)
                    owners.append(tool_name)
        if not texts:
            self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._row_tool_names = []
            return
        self._matrix = self.embedder.embed_passages(texts)
        self._row_tool_names = owners

    def _score_raw(
        self,
        query: str,
        *,
        allowed_tools: set[str] | None = None,
    ) -> tuple[list[ToolCandidate], float]:
        cleaned = query.strip()
        if not cleaned:
            return [], 0.0
        self._ensure_index()
        assert self._matrix is not None
        if len(self._row_tool_names) == 0:
            return [], 0.0

        q_vec = self.embedder.embed_query(cleaned)
        sims = self._matrix @ q_vec  # L2-normalized -> cosine similarity

        raw_best: dict[str, float] = {}
        for idx, tool_name in enumerate(self._row_tool_names):
            if allowed_tools is not None and tool_name not in allowed_tools:
                continue
            score = float(sims[idx])
            prev = raw_best.get(tool_name)
            if prev is None or score > prev:
                raw_best[tool_name] = score

        if not raw_best:
            return [], 0.0

        raw_median = float(np.median(list(raw_best.values())))
        ranked = [ToolCandidate(name=k, score=v) for k, v in raw_best.items()]
        ranked.sort(key=lambda c: (-c.score, c.name))
        return ranked, raw_median

    def score_all_tools(
        self,
        query: str,
        *,
        allowed_tools: set[str] | None = None,
    ) -> list[ToolCandidate]:
        ranked, _ = self._score_raw(query, allowed_tools=allowed_tools)
        return ranked

    def select_tools(
        self,
        query: str,
        *,
        allowed_tools: set[str] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[ToolCandidate]:
        k = self.top_k if top_k is None else max(1, int(top_k))
        min_score = self.threshold if threshold is None else float(threshold)
        ranked, raw_median = self._score_raw(query, allowed_tools=allowed_tools)
        if not ranked:
            return []

        if raw_median >= 0.65:
            effective_abs = max(min_score, 0.85) if min_score < 0.5 else min_score
            margin_gate = max(0.815, raw_median + 0.032)
            selected = [
                c
                for c in ranked
                if c.score >= effective_abs
                or (c.score >= margin_gate and c.score >= effective_abs - 0.035)
            ]
            return selected[:k]

        return [c for c in ranked if c.score >= min_score][:k]


def build_structured_routing_schema(
    tool_names: Sequence[str],
    *,
    tools_registry_schemas: Sequence[dict[str, Any]] = TOOLS_SCHEMA,
) -> dict[str, Any]:
    """Build a strict GBNF-compatible JSON Schema for single-pass routing + arg extraction.

    Constrains llama-server output to EITHER:
    - {"action": "direct_reply", "reply": "..."}
    - {"action": "tool_call", "tool_name": "...", "arguments": {...}, "needs_reasoning": bool}
    """
    schema_by_name = {t["function"]["name"]: t["function"] for t in tools_registry_schemas}
    branches: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                "action": {"const": "direct_reply"},
                "reply": {
                    "type": "string",
                    "description": (
                        "Краткий естественный ответ голосом на русском (1–3 предложения)."
                    ),
                },
            },
            "required": ["action", "reply"],
            "additionalProperties": False,
        }
    ]

    for name in tool_names:
        fn_def = schema_by_name.get(name)
        if fn_def is None:
            continue
        branches.append(
            {
                "type": "object",
                "properties": {
                    "action": {"const": "tool_call"},
                    "tool_name": {"const": name},
                    "arguments": fn_def["parameters"],
                    "needs_reasoning": {
                        "type": "boolean",
                        "description": (
                            "false — хватит короткого шаблонного подтверждения или прямой сводки; "
                            "true — нужно осмыслить данные инструмента и дать совет, оценку "
                            "или ответ на конкретный вопрос пользователя."
                        ),
                    },
                },
                "required": ["action", "tool_name", "arguments", "needs_reasoning"],
                "additionalProperties": False,
            }
        )

    return {
        "name": "assistant_route",
        "strict": True,
        "schema": {"oneOf": branches},
    }


def format_candidate_tools_hint(
    tool_names: Sequence[str],
    *,
    tools_registry_schemas: Sequence[dict[str, Any]] = TOOLS_SCHEMA,
) -> str:
    """Build a compact description block of the available tools."""
    schema_by_name = {t["function"]["name"]: t["function"] for t in tools_registry_schemas}
    lines: list[str] = []
    for name in tool_names:
        fn_def = schema_by_name.get(name)
        if fn_def is not None:
            lines.append(f"- {name}: {fn_def['description']}")
    return "\n".join(lines)
