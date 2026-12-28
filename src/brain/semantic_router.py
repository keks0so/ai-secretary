from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from brain.rag import BaseEmbedder
from brain.tool_schemas import TOOLS_SCHEMA

# Prototype utterances per tool (embedded once with E5 "passage: " prefix, ~60 KB RAM total).
DEFAULT_TOOL_EXAMPLES: dict[str, tuple[str, ...]] = {
    "create_note": (
        "Запиши заметку про новый проект и идею",
        "Сохрани мысль или идею в заметки",
        "Сделай личную заметку по встрече",
        "Запиши что нужно купить микрофон и оборудование",
        "Зафиксируй идею в локальной базе",
    ),
    "search_memory": (
        "О чём мы договорились с Иваном на прошлой встрече",
        "О чём была крайняя встреча напомни вкратце",
        "Напомни итоги последней записанной встречи",
        "Что обсуждали на недавнем созвоне и последней записи",
        "Какие у меня заметки прочитай последнюю заметку",
        "Найди заметку про проект и посмотри в памяти",
        "Найди в памяти прошлые договорённости и решения",
        "Что было на встрече по проекту Альфа",
        "Вспомни какие задачи и протоколы мы обсуждали с клиентом",
    ),
    "manage_action_items": (
        "Создай задачу подготовить отчёт до пятницы",
        "Добавь в список дел позвонить бухгалтеру",
        "Надо не забыть отправить документы коллеге",
        "Какие у меня сейчас открытые задачи",
        "Закрой задачу и отметь её выполненной",
        "Кто был ответственным за эту задачу",
        "Список текущих задач и поручений action items",
    ),
    "create_calendar_event": (
        "Поставь встречу с Иваном завтра в пятнадцать часов",
        "Запланируй созвон в календаре на следующий четверг",
        "Забей созвон с Марией в пятницу в одиннадцать",
        "Создай событие в календаре на один час",
        "Добавь встречу в расписание с участниками",
    ),
    "list_calendar_events": (
        "Что у меня в календаре на сегодня и завтра",
        "Какие встречи запланированы на эту неделю",
        "Я свободен завтра в пятнадцать часов",
        "Когда следующая или ближайшая встреча с Иваном",
        "Напомни когда будет встреча с коллегами",
        "Покажи моё расписание на пятницу",
        "Список событий в календаре",
    ),
    "delete_calendar_event": (
        "Удали встречу с Иваном из календаря",
        "Отмени запланированную встречу на завтра",
        "Убери событие из моего расписания",
    ),
    "manage_meeting_recording": (
        "Начни запись переговоров и транскрибацию встречи",
        "Включи диктофон и запиши наш разговор",
        "Останови и заканчивай запись текущей встречи",
        "Идёт ли сейчас запись совещания статус",
    ),
    "manage_timer": (
        "Поставь таймер на десять минут",
        "Напомни вытащить пиццу из духовки через пять минут",
        "Поставь будильник или разбуди меня в семь утра",
        "Поставь напоминание на восемнадцать часов",
        "Проверь или отмени активный таймер",
    ),
    "get_weather": (
        "Какая сегодня погода на улице",
        "На улице сейчас холодно или брать зонт",
        "Какая сейчас температура и будет ли дождь или снег",
        "Прогноз погоды на завтра или в субботу в городе",
        "Сколько градусов на улице",
    ),
    "set_device_location": (
        "Я нахожусь в городе Санкт-Петербург",
        "Я переехал в Казань или сейчас в Москве",
        "Запомни мой текущий город проживания",
        "Установи город устройства для прогноза погоды",
    ),
    "web_search": (
        "Какой сейчас курс доллара евро и сколько стоит биткоин",
        "Найди в интернете последние новости и факты",
        "Кто выиграл последний матч чемпионата",
        "Поищи актуальную информацию онлайн",
    ),
    "control_media": (
        "Включи джаз или спокойную музыку для работы на Spotify или Яндекс Музыке",
        "Поставь музыку плейлист трек исполнителя",
        "Переключи на следующий или предыдущий трек",
        "Сделай музыку потише или погромче измени громкость",
        "Что сейчас играет на колонке поставь на паузу",
    ),
}

# Precision regex cues boosted (+0.14) on top of E5 cosine similarity.
# Uses contextual patterns (not bare ambiguous stems like "последн" or "договор")
# so read-vs-write and local-memory-vs-web intents never hijack each other.
_TOOL_REGEX_CUES: dict[str, tuple[re.Pattern[str], ...]] = {
    "create_note": (
        re.compile(
            r"\b(?:запиши|сохрани|создай|сделай|зафиксируй)\b.*\b(?:заметк|мысл|иде|что\s+(?:нужно|надо))"
        ),
        re.compile(
            r"^(?:запиши|сохрани|зафиксируй)\b(?!.*\b(?:разговор|встреч|переговор|созвон|совещан))"
        ),
    ),
    "search_memory": (
        re.compile(
            r"\b(?:какие|покажи|прочитай|найди|поищи|есть\s+ли|список)\b.*\b(?:заметк|протокол|запис)"
        ),
        re.compile(
            r"\b(?:крайн\w*|последн\w*|недавн\w*|прошл\w*)\s+"
            r"(?:записан\w*\s+)?(?:встреч|созвон|переговор|совещан|заметк|запис|протокол)"
        ),
        re.compile(
            r"\b(?:договорил\w*|вспомн\w*|памят\w*|о\s+чем\s+была|что\s+обсуждал|"
            r"итоги\s+встреч|вкратце\s+напомн|протокол\w*)\b"
        ),
        re.compile(r"\bвключи\s+запись\s+(?:про|о|об)\b"),
    ),
    "manage_action_items": (
        re.compile(
            r"\b(?:задач\w*|поручен\w*|action\s*item|дедлайн\w*|список\s+дел|"
            r"надо\s+не\s+забыть|нужно\s+не\s+забыть|не\s+забыть\s+\w+|"
            r"отметь\s+выполнен|закрой\s+задач|кто.*ответствен\w*)\b"
        ),
    ),
    "create_calendar_event": (
        re.compile(
            r"\b(?:постав\w*|запланир\w*|созда\w*|добав\w*|забе\w*|назнач\w*|перенес\w*)\b.*"
            r"\b(?:встреч|созвон|событ|в\s+календар)"
        ),
    ),
    "list_calendar_events": (
        re.compile(
            r"\b(?:в\s+календар|расписан\w*|какие\s+встреч|когда\s+(?:мы\s+)?(?:начн|законч|встрет|будет\s+встреч|следующ|ближайш)|"
            r"ближайш\w*\s+(?:событ|встреч)|следующ\w*\s+встреч|что.*запланирован|"
            r"я\s+свободен|свободен\s+ли|есть\s+ли.*встреч)\b"
        ),
    ),
    "delete_calendar_event": (
        re.compile(
            r"\b(?:удали\w*|отмени\w*|убери\w*)\b.*\b(?:встреч|событ|созвон|из\s+календар)"
        ),
    ),
    "manage_meeting_recording": (
        re.compile(
            r"\b(?:запись\s+(?:встреч|переговор|совещан)|транскрибац\w*|диктофон\w*|"
            r"запиши\s+(?:наш\s+|этот\s+)?(?:разговор|встречу|переговоры)|"
            r"(?:начни|начинай|останови|заверши|заканчивай)\s+запись)\b"
        ),
    ),
    "manage_timer": (
        re.compile(
            r"\b(?:таймер\w*|будильник\w*|засек\w*|разбуд\w*|постав\w*\s+напоминан|"
            r"напомни\s+(?:мне\s+)?(?:через|в\s+\d))\b"
        ),
    ),
    "get_weather": (
        re.compile(
            r"\b(?:погод\w*|температур\w*|дожд\w*|снег\w*|градус\w*|на\s+улиц|"
            r"зонт\w*|холодно|тепло\s+на\s+улиц|осадк\w*)\b"
        ),
    ),
    "set_device_location": (
        re.compile(
            r"\b(?:мой\s+город|я\s+нахожусь\s+в|я\s+сейчас\s+в|сейчас\s+я\s+в|"
            r"я\s+переехал\s+в|установи\s+город|запомни\s+город)\b"
        ),
    ),
    "web_search": (
        re.compile(
            r"\b(?:курс\s+(?:доллар|евро)|сколько\s+стоит|биткоин\w*|новост\w*|"
            r"в\s+интернет|найди\s+в\s+сети|кто\s+выиграл|чемпионат|лиг\w*\s+чемпион|погугл\w*)\b"
        ),
    ),
    "control_media": (
        re.compile(
            r"\b(?:включи\s+музык|поставь.*музык|включи\s+джаз|spotify|яндекс\s+музык|"
            r"трек\w*|плейлист\w*|потише|погромче|сделай\s+(?:тише|громче)|"
            r"что\s+сейчас\s+играет|какая\s+песня|какой\s+трек)\b"
        ),
    ),
}


@dataclass(slots=True)
class ToolCandidate:
    name: str
    score: float


class SemanticToolFilter:
    """Zero-extra-RAM semantic router reusing the already-loaded E5 embedder.

    Computes cosine similarity between the incoming utterance (`query: ...`) and
    pre-embedded tool prototypes (`passage: ...`) in < 1 ms (plus embedder call),
    narrowing 12+ tools down to top-K candidates before calling Qwen3-4B.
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

    def _score_raw_and_boosted(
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
        boosted = dict(raw_best)
        lowered = cleaned.lower().replace("ё", "е")
        for tool_name, patterns in _TOOL_REGEX_CUES.items():
            if tool_name in boosted and any(p.search(lowered) for p in patterns):
                boosted[tool_name] = min(1.0, boosted[tool_name] + 0.14)

        ranked = [ToolCandidate(name=k, score=v) for k, v in boosted.items()]
        ranked.sort(key=lambda c: (-c.score, c.name))
        return ranked, raw_median

    def score_all_tools(
        self,
        query: str,
        *,
        allowed_tools: set[str] | None = None,
    ) -> list[ToolCandidate]:
        ranked, _ = self._score_raw_and_boosted(query, allowed_tools=allowed_tools)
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
        ranked, raw_median = self._score_raw_and_boosted(query, allowed_tools=allowed_tools)
        if not ranked:
            return []

        # Auto-calibrate for anisotropic neural embedders (e.g. multilingual-e5-small where
        # unrelated Russian texts sit around 0.76-0.84) while preserving exact behavior
        # for orthogonal / fallback embedders (raw_median < 0.65).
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
