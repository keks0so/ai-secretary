from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from brain.rag import BaseEmbedder
from brain.tool_schemas import TOOLS_SCHEMA

# Prototype utterances per tool (embedded once with E5 "passage: " prefix, ~50 KB RAM total).
DEFAULT_TOOL_EXAMPLES: dict[str, tuple[str, ...]] = {
    "create_note": (
        "Запиши заметку про новый проект и идею",
        "Сохрани мысль в заметки",
        "Сделай личную заметку по встрече",
        "Зафиксируй идею в локальной базе",
    ),
    "search_memory": (
        "О чём мы договорились с Иваном на прошлой встрече",
        "Найди в памяти прошлые договорённости и решения",
        "Что было на встрече по проекту Альфа",
        "Поищи в моих заметках и протоколах встреч",
        "Вспомни какие задачи мы обсуждали с клиентом",
    ),
    "manage_action_items": (
        "Создай задачу подготовить отчёт до пятницы",
        "Добавь поручение и назначь ответственного",
        "Какие у меня сейчас открытые задачи",
        "Закрой задачу и отметь её выполненной",
        "Список текущих задач action items",
    ),
    "create_calendar_event": (
        "Поставь встречу с Иваном завтра в пятнадцать часов",
        "Запланируй созвон в календаре на следующий четверг",
        "Создай событие в календаре на один час",
        "Добавь встречу в расписание с участниками",
    ),
    "list_calendar_events": (
        "Что у меня в календаре на сегодня и завтра",
        "Какие встречи запланированы на эту неделю",
        "Покажи моё расписание на пятницу",
        "Список событий в календаре",
    ),
    "manage_meeting_recording": (
        "Начни запись переговоров и транскрибацию встречи",
        "Останови запись текущей встречи",
        "Идёт ли сейчас запись совещания статус",
    ),
    "manage_timer": (
        "Поставь таймер на десять минут",
        "Напомни вытащить пиццу из духовки через пять минут",
        "Поставь напоминание на восемнадцать часов",
        "Проверь или отмени активный таймер",
    ),
    "web_search": (
        "Какая сегодня погода в Москве",
        "Какой сейчас курс доллара и евро",
        "Найди в интернете последние новости и факты",
        "Поищи актуальную информацию онлайн",
    ),
    "control_media": (
        "Включи джаз на Spotify или Яндекс Музыке",
        "Поставь музыку плейлист трек исполнителя",
        "Переключи на следующий или предыдущий трек",
        "Поставь музыку на паузу или измени громкость",
    ),
}

_TOOL_BY_NAME: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t for t in TOOLS_SCHEMA
}


@dataclass(slots=True)
class ToolCandidate:
    name: str
    score: float


class SemanticToolFilter:
    """Zero-extra-RAM semantic router reusing the already-loaded E5 embedder.

    Computes cosine similarity between the incoming utterance (`query: ...`) and
    pre-embedded tool prototypes (`passage: ...`) in < 1 ms (plus embedder call),
    narrowing 9-15 tools down to top-K candidates before calling Qwen3-4B.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        *,
        tool_examples: dict[str, Sequence[str]] | None = None,
        top_k: int = 3,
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

    def score_all_tools(
        self,
        query: str,
        *,
        allowed_tools: set[str] | None = None,
    ) -> list[ToolCandidate]:
        cleaned = query.strip()
        if not cleaned:
            return []
        self._ensure_index()
        assert self._matrix is not None
        if len(self._row_tool_names) == 0:
            return []

        q_vec = self.embedder.embed_query(cleaned)
        sims = self._matrix @ q_vec  # Both rows and q_vec are L2-normalized -> cosine similarity

        best_per_tool: dict[str, float] = {}
        for idx, tool_name in enumerate(self._row_tool_names):
            if allowed_tools is not None and tool_name not in allowed_tools:
                continue
            score = float(sims[idx])
            prev = best_per_tool.get(tool_name)
            if prev is None or score > prev:
                best_per_tool[tool_name] = score

        ranked = [ToolCandidate(name=k, score=v) for k, v in best_per_tool.items()]
        ranked.sort(key=lambda c: (-c.score, c.name))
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
        ranked = self.score_all_tools(query, allowed_tools=allowed_tools)
        return [c for c in ranked if c.score >= min_score][:k]


def build_structured_routing_schema(
    tool_names: Sequence[str],
    *,
    tools_registry_schemas: Sequence[dict[str, Any]] = TOOLS_SCHEMA,
) -> dict[str, Any]:
    """Build a strict GBNF-compatible JSON Schema for single-pass routing + arg extraction.

    Constrains llama-server output to EITHER:
    - {"action": "direct_reply", "reply": "..."}
    - {"action": "tool_call", "tool_name": "<one of selected>", "arguments": {<strict params>}}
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
                },
                "required": ["action", "tool_name", "arguments"],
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
    """Build a compact description block of only the semantically filtered tools."""
    schema_by_name = {t["function"]["name"]: t["function"] for t in tools_registry_schemas}
    lines: list[str] = []
    for name in tool_names:
        fn_def = schema_by_name.get(name)
        if fn_def is not None:
            lines.append(f"- {name}: {fn_def['description']}")
    return "\n".join(lines)
