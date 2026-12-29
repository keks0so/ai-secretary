from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from brain.fast_router import format_duration_ru


def _format_iso_for_speech(iso_str: str, timezone: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is not None:
            dt = dt.astimezone(ZoneInfo(timezone))
        return dt.strftime("%d.%m в %H:%M")
    except ValueError:
        return iso_str


def render_template_reply(
    tool_name: str,
    args: dict[str, Any],
    result: dict[str, Any],
    *,
    timezone: str = "Europe/Moscow",
    needs_reasoning: bool = False,
) -> tuple[str, bool] | None:
    """Return deterministic (tts_text, silent) to skip the 2nd LLM pass when safe.

    Whenever the routing LLM sets `needs_reasoning=True` (e.g. advice, decision,
    summarization, or open-ended question over tool output), returns None so the
    2nd LLM synthesis pass answers the user's question directly.
    """
    # Fast deterministic reply when PrivacyGate blocks an outbound call in OFFLINE_MODE
    if result.get("blocked_offline"):
        return ("Включён офлайн-режим, выход в интернет заблокирован.", False)

    if not result.get("ok"):
        return None

    # Universal LLM-driven switch: if the model judged the user needs reasoning/advice,
    # never bypass the 2nd LLM pass with a rigid template!
    if needs_reasoning:
        return None

    if tool_name == "create_note":
        title = str(result.get("title") or args.get("title") or "").strip()
        if title:
            return (f"Записал заметку «{title}».", False)
        return ("Заметка сохранена.", False)

    if tool_name == "manage_timer":
        action = str(args.get("action") or "")
        if action == "set":
            dur = args.get("duration_seconds")
            label = str(result.get("label") or args.get("label") or "").strip()
            if isinstance(dur, int) and dur > 0:
                if label and label.lower() != "таймер":
                    return (f"Поставил таймер «{label}» на {format_duration_ru(dur)}.", False)
                return (f"Поставил таймер на {format_duration_ru(dur)}.", False)
            trig = str(result.get("trigger_at") or args.get("trigger_at_iso") or "")
            if label and trig:
                return (
                    f"Поставил напоминание «{label}» на {_format_iso_for_speech(trig, timezone)}.",
                    False,
                )
            return ("Таймер установлен.", False)
        if action == "cancel":
            cancelled = int(result.get("cancelled") or 0)
            if cancelled == 0:
                return ("Активных таймеров нет.", False)
            return (f"Отменил активные таймеры ({cancelled}).", False)
        timers = result.get("timers") or []
        if not timers:
            return ("Активных таймеров сейчас нет.", False)
        labels = ", ".join(str(t.get("label") or "Таймер") for t in timers[:3])
        return (f"Активных таймеров: {len(timers)}. {labels}.", False)

    if tool_name == "create_calendar_event":
        summary = str(result.get("summary") or args.get("summary") or "Встреча").strip()
        start_iso = str(result.get("start_iso") or args.get("start_iso") or "")
        when = _format_iso_for_speech(start_iso, timezone) if start_iso else ""
        if when:
            return (f"Создал встречу «{summary}» на {when}.", False)
        return (f"Создал встречу «{summary}» в календаре.", False)

    if tool_name == "delete_calendar_event":
        summary = str(result.get("summary") or args.get("summary") or "Встреча").strip()
        return (f"Удалил встречу «{summary}» из календаря.", False)

    if tool_name == "control_media":
        action = str(args.get("action") or result.get("action") or "")
        if action == "play":
            query = str(args.get("query") or result.get("query") or "").strip()
            return (f"Включаю {query}." if query else "Запускаю воспроизведение.", False)
        if action == "status":
            spoken = str(result.get("spoken_summary") or "").strip()
            return (spoken, False) if spoken else None
        if action in {"set_volume", "volume_up", "volume_down"}:
            vol = result.get("volume_percent")
            if vol is not None:
                return (f"Громкость {int(vol)}%.", False)
            return ("Громкость изменена.", False)
        if action in {"pause", "resume", "stop", "next", "previous"}:
            return ("", True)

    if tool_name == "manage_action_items":
        action = str(args.get("action") or "")
        if action == "create":
            title = str(result.get("title") or args.get("title") or "").strip()
            assignee = str(result.get("assignee") or "").strip()
            if assignee:
                return (f"Добавил задачу «{title}», ответственный — {assignee}.", False)
            return (f"Добавил задачу «{title}».", False)
        if action == "complete":
            title = str(result.get("title") or "").strip()
            return (f"Отметил задачу «{title}» как выполненную.", False)
        # list_open -> synthesize via LLM so user gets concise spoken overview
        return None

    if tool_name == "manage_meeting_recording":
        action = str(args.get("action") or "")
        if action == "start":
            return ("Начинаю запись встречи.", False)
        if action == "stop":
            return ("Запись встречи остановлена, готовлю протокол.", False)
        if action == "status":
            if result.get("recording"):
                title = str(result.get("title") or "встреча")
                return (f"Сейчас идёт запись: «{title}».", False)
            return ("Сейчас запись встречи не ведётся.", False)

    if tool_name in {"get_weather", "set_device_location"}:
        summary = str(result.get("spoken_summary") or "").strip()
        if summary:
            return (summary, False)

    # Tools requiring LLM synthesis: search_memory, web_search, list_calendar_events, etc.
    return None
