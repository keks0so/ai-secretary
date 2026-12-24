from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

_WEEKDAYS_RU = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)

INTERACTIVE_SYSTEM_PROMPT_TEMPLATE = """Ты — локальный приватный голосовой ассистент кабинета и переговорной комнаты.
Текущее локальное время: {current_datetime_iso} ({weekday_ru}, {timezone}).
Режим сети: {network_mode} ("ONLINE" или "OFFLINE").

Правила поведения:
1. Твои ответы будут озвучены голосом (TTS). Отвечай кратко, ясно, естественным русским языком, без markdown-разметки, списков со звёздочками и URL. Максимум 2–3 предложения, если пользователь не просил подробный пересказ.
2. Всегда используй инструменты (tools) для работы с заметками, календарём, встречами, таймерами, памятью, музыкой и веб-поиском. Никогда не выдумывай факты о прошлых встречах или расписании пользователя.
3. Относительные даты ("завтра в 15:00", "в следующий четверг") преобразуй в точный ISO-8601 относительно текущего времени.
4. Если режим сети OFFLINE и пользователь просит веб-поиск или синхронизацию внешнего календаря — вежливо сообщи, что включён офлайн-режим, и не пытайся придумывать актуальные данные.
5. Если инструмент вернул ошибку или ничего не найдено — честно скажи об этом и предложи следующий шаг."""


def build_interactive_system_prompt(
    *,
    timezone: str = "Europe/Moscow",
    offline_mode: bool = False,
    now: datetime | None = None,
) -> str:
    tz = ZoneInfo(timezone)
    local_now = now.astimezone(tz) if now is not None else datetime.now(tz)
    return INTERACTIVE_SYSTEM_PROMPT_TEMPLATE.format(
        current_datetime_iso=local_now.isoformat(timespec="seconds"),
        weekday_ru=_WEEKDAYS_RU[local_now.weekday()],
        timezone=timezone,
        network_mode="OFFLINE" if offline_mode else "ONLINE",
    )
