from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Russian number words supported for spoken durations & volume
_RU_NUMBERS: dict[str, int] = {
    "один": 1,
    "одну": 1,
    "одна": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "пятнадцать": 15,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "сорок пять": 45,
    "пятьдесят": 50,
    "шестьдесят": 60,
}

_UNIT_MULTIPLIERS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"^(?:сек\w*)$", re.IGNORECASE), 1),
    (re.compile(r"^(?:мин\w*)$", re.IGNORECASE), 60),
    (re.compile(r"^(?:час\w*)$", re.IGNORECASE), 3600),
]

_DURATION_PAIR_RE = re.compile(
    r"(?:(?P<num>\d+)|(?P<word>сорок\s+пять|[а-яё]+))\s+"
    r"(?P<unit>сек\w*|мин\w*|час\w*)",
    re.IGNORECASE,
)

_CALENDAR_NOUN_RE = re.compile(
    r"\b(?:встреч\w*|созвон\w*|событ\w*|календар\w*|переговор\w*)\b",
    re.IGNORECASE,
)
_TIMER_EXPLICIT_RE = re.compile(r"\b(?:таймер\w*|засек\w*)\b", re.IGNORECASE)
_TIMER_SET_RE = re.compile(
    r"\b(?:постав\w*|засеки|включи|установи|таймер)\b.*\b(?:таймер|на\s+\d+|на\s+[а-яё]+\s+(?:сек|мин|час))",
    re.IGNORECASE,
)
_TIMER_CANCEL_RE = re.compile(r"\b(?:отмени|удали|сбрось|останови)\b.*\bтаймер", re.IGNORECASE)
_TIMER_LIST_RE = re.compile(r"\b(?:какие|список|сколько\s+осталось)\b.*\bтаймер", re.IGNORECASE)

_TIME_QUERY_RE = re.compile(
    r"\b(?:сколько\s+времен\w*|который\s+час|текущее\s+время)\b",
    re.IGNORECASE,
)
_CANCEL_RE = re.compile(r"^(?:стоп|отмена|замолчи|тихо|хватит)[.!?\s]*$", re.IGNORECASE)
_VOLUME_RE = re.compile(
    r"\b(?:громкость|звук)\b.*?(?P<pct>\d{1,3})\s*%?",
    re.IGNORECASE,
)
_VOLUME_DOWN_RE = re.compile(
    r"\b(?:сделай\s+потише|сделай\s+тише|потише|убавь\s+(?:звук|громкость)|тише\s+музык\w*)\b",
    re.IGNORECASE,
)
_VOLUME_UP_RE = re.compile(
    r"\b(?:сделай\s+погромче|сделай\s+громче|погромче|прибавь\s+(?:звук|громкость)|громче\s+музык\w*)\b",
    re.IGNORECASE,
)
_MEDIA_PAUSE_RE = re.compile(r"\b(?:пауза|поставь\s+на\s+паузу|выключи\s+музыку)\b", re.IGNORECASE)
_MEDIA_RESUME_RE = re.compile(
    r"\b(?:продолжи|возобнови)\b.*\b(?:музык|воспроизведен)",
    re.IGNORECASE,
)
_MEETING_START_RE = re.compile(
    r"(?:"
    r"\b(?:начни|начинай|запусти|включи)\s+(?:новую\s+)?(?:запись(?:\s+(?:встреч\w*|переговор\w*|совещан\w*|разговор\w*))?|диктофон|транскрибац\w*)"
    r"|\b(?:начни|начинай|запусти)\s+(?:встреч\w*|переговор\w*|совещан\w*)"
    r"|\bзапиши\s+(?:наш\s+|этот\s+|текущий\s+)?(?:разговор|встречу|переговоры|созвон)\b"
    r")",
    re.IGNORECASE,
)
_MEETING_PLAYBACK_GUARD_RE = re.compile(r"\bзапись\s+(?:про|о|об)\b", re.IGNORECASE)
_MEETING_STOP_RE = re.compile(
    r"\b(?:останови|заверши|закончи|заканчивай|стоп)\s+(?:текущую\s+)?"
    r"(?:запись|встречу|переговоры|совещание|транскрибацию|диктофон)\b",
    re.IGNORECASE,
)
_OFFLINE_ON_RE = re.compile(
    r"\b(?:включи|активируй)\b.*\b(?:офлайн|оффлайн|offline)",
    re.IGNORECASE,
)
_OFFLINE_OFF_RE = re.compile(
    r"\b(?:выключи|отключи)\b.*\b(?:офлайн|оффлайн|offline)",
    re.IGNORECASE,
)
_SET_LOCATION_RE = re.compile(
    r"(?:мой\s+город|я\s+нахожусь\s+в|установи\s+город|запомни\s+город)"
    r"\s+(?P<city>[А-Яа-яЁёA-Za-z\- ]{2,40})",
    re.IGNORECASE,
)
_WEATHER_QUICK_RE = re.compile(
    r"\b(?:какая\s+(?:сейчас\s+|сегодня\s+|завтра\s+)?погода|прогноз\s+погоды)\b",
    re.IGNORECASE,
)
_WEATHER_MULTIDAY_RE = re.compile(
    r"\b(?:послезавтра|понедельник|вторник|сред[уе]|четверг|пятниц[уе]|суббот[уе]|воскресен\w*|выходн\w*|недел\w*)\b",
    re.IGNORECASE,
)
_WEATHER_CITY_RE = re.compile(
    r"\bв\s+(?:городе\s+)?"
    r"(?P<city>[А-ЯЁ][а-яё]+(?:-(?:(?:на|у|в|над)-)?[А-ЯЁ][а-яё]+)*(?:\s+[А-ЯЁ][а-яё]+)?)\b"
)


@dataclass(slots=True)
class FastRouteMatch:
    intent: str
    params: dict[str, Any] = field(default_factory=dict)
    silent: bool = False


def parse_russian_duration_seconds(text: str) -> int | None:
    """Parse spoken Russian duration expressions like '10 секунд', 'полминуты', '1 час 20 минут'."""
    lowered = text.lower().replace("ё", "е")
    total = 0
    matched = False

    if "полминут" in lowered:
        total += 30
        matched = True
    if "полчаса" in lowered:
        total += 1800
        matched = True

    for m in _DURATION_PAIR_RE.finditer(lowered):
        num_str = m.group("num")
        word_str = m.group("word")
        unit_str = m.group("unit")

        value: int | None = None
        if num_str is not None:
            value = int(num_str)
        elif word_str is not None:
            value = _RU_NUMBERS.get(re.sub(r"\s+", " ", word_str.strip()))

        if value is None:
            continue

        for unit_re, mult in _UNIT_MULTIPLIERS:
            if unit_re.match(unit_str):
                total += value * mult
                matched = True
                break

    # Handle bare "на минуту" / "на час" without explicit number
    if not matched:
        if re.search(r"\bна\s+минут[уы]?\b", lowered):
            return 60
        if re.search(r"\bна\s+час\b", lowered):
            return 3600
        return None

    return total if total > 0 else None


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 19:
        return many
    last = n_abs % 10
    if last == 1:
        return one
    if 2 <= last <= 4:
        return few
    return many


def format_duration_ru(seconds: int) -> str:
    """Format duration in natural Russian words for TTS responses."""
    if seconds < 60:
        return f"{seconds} {_ru_plural(seconds, 'секунду', 'секунды', 'секунд')}"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} {_ru_plural(hours, 'час', 'часа', 'часов')}")
    if mins:
        parts.append(f"{mins} {_ru_plural(mins, 'минуту', 'минуты', 'минут')}")
    if secs:
        parts.append(f"{secs} {_ru_plural(secs, 'секунду', 'секунды', 'секунд')}")
    return " ".join(parts)


class FastRouter:
    """Zero-LLM deterministic regex router for < 400 ms local commands."""

    def route(self, text: str) -> FastRouteMatch | None:
        cleaned = text.strip()
        if not cleaned:
            return None

        if _CANCEL_RE.match(cleaned):
            return FastRouteMatch(intent="cancel", silent=True)

        if _TIMER_CANCEL_RE.search(cleaned):
            return FastRouteMatch(intent="timer_cancel")

        if _TIMER_LIST_RE.search(cleaned):
            return FastRouteMatch(intent="timer_list")

        has_calendar_noun = bool(_CALENDAR_NOUN_RE.search(cleaned))
        has_timer_word = bool(_TIMER_EXPLICIT_RE.search(cleaned))
        if has_timer_word or (_TIMER_SET_RE.search(cleaned) and not has_calendar_noun):
            duration_sec = parse_russian_duration_seconds(cleaned)
            if duration_sec is not None:
                return FastRouteMatch(
                    intent="timer_set",
                    params={
                        "duration_seconds": duration_sec,
                        "label": f"Таймер на {format_duration_ru(duration_sec)}",
                    },
                )

        if _TIME_QUERY_RE.search(cleaned):
            return FastRouteMatch(intent="current_time")

        loc_match = _SET_LOCATION_RE.search(cleaned)
        if loc_match:
            city = loc_match.group("city").strip(" .,!?")
            if city:
                return FastRouteMatch(intent="set_location", params={"city": city})

        if _WEATHER_QUICK_RE.search(cleaned) and not _WEATHER_MULTIDAY_RE.search(cleaned):
            day = "tomorrow" if "завтра" in cleaned.lower() else "now"
            city_match = _WEATHER_CITY_RE.search(cleaned)
            city_val = city_match.group("city") if city_match else None
            return FastRouteMatch(
                intent="weather_query",
                params={"city": city_val, "day": day},
            )

        if _OFFLINE_ON_RE.search(cleaned):
            return FastRouteMatch(intent="offline_mode", params={"enabled": True})

        if _OFFLINE_OFF_RE.search(cleaned):
            return FastRouteMatch(intent="offline_mode", params={"enabled": False})

        if _MEETING_START_RE.search(cleaned) and not _MEETING_PLAYBACK_GUARD_RE.search(cleaned):
            return FastRouteMatch(intent="meeting_start")

        if _MEETING_STOP_RE.search(cleaned):
            return FastRouteMatch(intent="meeting_stop")

        vol_match = _VOLUME_RE.search(cleaned)
        if vol_match:
            pct = max(0, min(100, int(vol_match.group("pct"))))
            return FastRouteMatch(intent="set_volume", params={"volume_percent": pct}, silent=True)

        if _VOLUME_DOWN_RE.search(cleaned):
            return FastRouteMatch(intent="adjust_volume", params={"delta": -15}, silent=True)

        if _VOLUME_UP_RE.search(cleaned):
            return FastRouteMatch(intent="adjust_volume", params={"delta": 15}, silent=True)

        if _MEDIA_PAUSE_RE.search(cleaned):
            return FastRouteMatch(intent="media_pause", silent=True)

        if _MEDIA_RESUME_RE.search(cleaned):
            return FastRouteMatch(intent="media_resume", silent=True)

        return None
