from __future__ import annotations

import re

from num2words import num2words

# Common Latin / IT / business abbreviations spoken naturally in Russian
_ABBREV_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bP\s*&\s*L\b", re.IGNORECASE), "пи эн эль"),
    (re.compile(r"\bKPI\b", re.IGNORECASE), "кей пи ай"),
    (re.compile(r"\bRAG\b", re.IGNORECASE), "раг"),
    (re.compile(r"\bLLM\b", re.IGNORECASE), "эл эл эм"),
    (re.compile(r"\bSTT\b", re.IGNORECASE), "эс тэ тэ"),
    (re.compile(r"\bTTS\b", re.IGNORECASE), "тэ тэ эс"),
    (re.compile(r"\bUSB[\s-]*C\b", re.IGNORECASE), "ю эс би си"),
    (re.compile(r"\bUSB\b", re.IGNORECASE), "ю эс би"),
    (re.compile(r"\bAPI\b", re.IGNORECASE), "эй пи ай"),
    (re.compile(r"\bCalDAV\b", re.IGNORECASE), "кал дав"),
    (re.compile(r"\bKubernetes\b", re.IGNORECASE), "кубернетис"),
    (re.compile(r"\bObsidian\b", re.IGNORECASE), "обсидиан"),
    (re.compile(r"\bSpotify\b", re.IGNORECASE), "спотифай"),
    (re.compile(r"\bYouTube\b", re.IGNORECASE), "ютуб"),
    (re.compile(r"\bZoom\b", re.IGNORECASE), "зум"),
    (re.compile(r"\bGoogle\s+Meet\b", re.IGNORECASE), "гугл мит"),
    (re.compile(r"\bOFFLINE\b", re.IGNORECASE), "офлайн"),
    (re.compile(r"\bONLINE\b", re.IGNORECASE), "онлайн"),
    (re.compile(r"\bRSS\b", re.IGNORECASE), "эр эс эс"),
    (re.compile(r"\bRAM\b", re.IGNORECASE), "оперативной памяти"),
)

_TIME_RE = re.compile(r"\b(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)\b")
_TEMP_RANGE_RE = re.compile(
    r"(?:от\s+)?(?P<lo>[+-−]?\d+)\s*[–—-]\s*(?P<hi>[+-−]?\d+)\s*°\s*[CСcс]?",
    re.IGNORECASE,
)
_TEMP_SINGLE_RE = re.compile(r"(?P<val>[+-−]?\d+)\s*°\s*[CСcс]?")
_PERCENT_RE = re.compile(r"(?P<val>\d+)\s*%")
_DATE_ISO_RE = re.compile(r"\b(?P<y>20\d{2})-(?P<m>[01]\d)-(?P<d>[0-3]\d)\b")
_DATE_DM_RE = re.compile(r"\b(?P<d>[0-3]?\d)\.(?P<m>[01]\d)\b")
_INTEGER_RE = re.compile(r"(?<!\w)(?P<sign>[−-])?(?P<num>\d{1,6})(?!\w)")
_MD_RE = re.compile(r"[*_`#]+")
_QUOTES_RE = re.compile(r'[«»"„“]')

_MONTHS_GENITIVE: dict[int, str] = {
    1: "января",
    2: "февраля",
    3: "марта",
    4: "апреля",
    5: "мая",
    6: "июня",
    7: "июля",
    8: "августа",
    9: "сентября",
    10: "октября",
    11: "ноября",
    12: "декабря",
}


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


def _int_to_ru(val: int) -> str:
    try:
        return num2words(val, lang="ru")
    except Exception:
        return str(val)


def _signed_temp_to_ru(raw: str) -> str:
    cleaned = raw.replace("−", "-").strip()
    val = int(cleaned)
    if val < 0:
        return f"минус {_int_to_ru(abs(val))}"
    if cleaned.startswith("+") and val > 0:
        return f"плюс {_int_to_ru(val)}"
    return _int_to_ru(val)


def normalize_russian_for_tts(text: str) -> str:
    """Normalize times, temperatures, dates, numbers, and abbreviations for smooth Russian TTS."""
    out = _MD_RE.sub("", text)
    out = _QUOTES_RE.sub("", out)

    for pattern, spoken in _ABBREV_MAP:
        out = pattern.sub(spoken, out)

    def _repl_time(m: re.Match[str]) -> str:
        h = int(m.group("h"))
        mins = int(m.group("m"))
        h_word = _ru_plural(h, "час", "часа", "часов")
        if mins == 0:
            return f"{_int_to_ru(h)} {h_word}"
        m_word = _ru_plural(mins, "минута", "минуты", "минут")
        return f"{_int_to_ru(h)} {h_word} {_int_to_ru(mins)} {m_word}"

    out = _TIME_RE.sub(_repl_time, out)

    def _repl_temp_range(m: re.Match[str]) -> str:
        lo_str = _signed_temp_to_ru(m.group("lo"))
        hi_raw = m.group("hi").replace("−", "-")
        hi_val = int(hi_raw)
        hi_str = _signed_temp_to_ru(hi_raw)
        deg = _ru_plural(hi_val, "градуса", "градусов", "градусов")
        return f"от {lo_str} до {hi_str} {deg}"

    out = _TEMP_RANGE_RE.sub(_repl_temp_range, out)

    def _repl_temp_single(m: re.Match[str]) -> str:
        raw = m.group("val").replace("−", "-")
        val = int(raw)
        deg = _ru_plural(val, "градус", "градуса", "градусов")
        return f"{_signed_temp_to_ru(raw)} {deg}"

    out = _TEMP_SINGLE_RE.sub(_repl_temp_single, out)

    def _repl_pct(m: re.Match[str]) -> str:
        val = int(m.group("val"))
        pct = _ru_plural(val, "процент", "процента", "процентов")
        return f"{_int_to_ru(val)} {pct}"

    out = _PERCENT_RE.sub(_repl_pct, out)

    def _repl_date_iso(m: re.Match[str]) -> str:
        year = int(m.group("y"))
        month = int(m.group("m"))
        day = int(m.group("d"))
        month_name = _MONTHS_GENITIVE.get(month)
        if not month_name or not (1 <= day <= 31):
            return m.group(0)
        return f"{_int_to_ru(day)} {month_name} {_int_to_ru(year)} года"

    out = _DATE_ISO_RE.sub(_repl_date_iso, out)

    def _repl_date_dm(m: re.Match[str]) -> str:
        day = int(m.group("d"))
        month = int(m.group("m"))
        month_name = _MONTHS_GENITIVE.get(month)
        if not month_name or not (1 <= day <= 31):
            return m.group(0)
        return f"{_int_to_ru(day)} {month_name}"

    out = _DATE_DM_RE.sub(_repl_date_dm, out)

    def _repl_int(m: re.Match[str]) -> str:
        val = int(m.group("num"))
        prefix = "минус " if m.group("sign") else ""
        return f"{prefix}{_int_to_ru(val)}"

    out = _INTEGER_RE.sub(_repl_int, out)

    # Collapse excessive whitespace and convert harsh dashes to gentle comma pauses
    out = re.sub(r"\s+[—–-]\s+", ", ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out
