from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Curated stress pins for assistant/IT terms and tricky words (explicit '+' before stressed vowel)
DEFAULT_CUSTOM_STRESS_DICT: dict[str, str] = {
    "виктор": "в+иктор",
    "виктора": "в+иктора",
    "виктору": "в+иктору",
    "виктором": "в+иктором",
    "заметка": "зам+етка",
    "заметку": "зам+етку",
    "заметки": "зам+етки",
    "заметок": "зам+еток",
    "заметке": "зам+етке",
    "заметкой": "зам+еткой",
    "заметках": "зам+етках",
    "создал": "созд+ал",
    "создала": "создал+а",
    "создали": "созд+али",
    "спотифай": "спотиф+ай",
    "деплой": "депл+ой",
    "деплоя": "депл+оя",
    "деплое": "депл+ое",
    "деплою": "депл+ою",
    "кубернетис": "куберн+етис",
    "кубернетиса": "куберн+етиса",
    "кубернетисе": "куберн+етисе",
    "обсидиан": "обсиди+ан",
    "обсидиане": "обсиди+ане",
    "бэкенд": "бэк+энд",
    "бэкенда": "бэк+энда",
    "бэкенде": "бэк+энде",
    "бэкенду": "бэк+энду",
    "офлайн": "офл+айн",
    "офлайне": "офл+айне",
    "онлайн": "онл+айн",
    "онлайне": "онл+айне",
    "телеграм": "телегр+ам",
    "телеграме": "телегр+аме",
    "ютуб": "ют+уб",
    "ютубе": "ют+убе",
    "спикерфон": "спикерф+он",
    "спикерфона": "спикерф+она",
    "спикерфоне": "спикерф+оне",
    "маржинальность": "маржин+альность",
    "маржинальности": "маржин+альности",
    "таймер": "т+аймер",
    "таймера": "т+аймера",
    "таймеры": "т+аймеры",
    "таймеров": "т+аймеров",
    "протокол": "проток+ол",
    "протокола": "проток+ола",
    "протоколы": "проток+олы",
    "календарь": "календ+арь",
    "календаре": "календар+е",
    "календаря": "календар+я",
    "созвон": "созв+он",
    "созвона": "созв+она",
    "созвоне": "созв+оне",
    "вайфай": "вайф+ай",
    "джейсон": "джейс+он",
    "пайтон": "п+айтон",
    "докер": "д+окер",
    "гитхаб": "гитх+аб",
}

_YO_UNSTRESSED_RE = re.compile(r"(?<!\+)([ёЁ])")
_WORD_RE = re.compile(r"[а-яА-ЯёЁ]+")


def ensure_yo_stressed(text: str) -> str:
    """Guarantee '+' immediately before every 'ё'/'Ё' so vosk_tts.g2p marks it as o1."""
    return _YO_UNSTRESSED_RE.sub(r"+\1", text)


def apply_custom_stress_dict(text: str, custom_dict: dict[str, str]) -> str:
    """Apply deterministic stress pins for known IT/assistant vocabulary."""
    if not custom_dict:
        return text

    def _repl(match: re.Match[str]) -> str:
        word = match.group(0)
        pin = custom_dict.get(word.lower())
        if pin is None:
            return word
        return pin

    return _WORD_RE.sub(_repl, text)


class RussianAccentizer:
    """Contextual Russian stress accentizer powered by pure-ONNX ruaccent v2 + custom dict.

    Produces '+' before the stressed vowel (e.g. 'встр+еча', 'зам+ок'), which is
    the exact notation consumed natively by `vosk_tts.g2p.convert()`.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        model_size: str = "small",
        workdir: str | Path = Path("./models/ruaccent"),
        custom_dict: dict[str, str] | None = None,
        auto_download: bool = False,
        threads: int = 2,
    ) -> None:
        self.enabled = enabled
        self.model_size = model_size
        self.workdir = Path(workdir)
        self.custom_dict = {**DEFAULT_CUSTOM_STRESS_DICT, **(custom_dict or {})}
        self.auto_download = auto_download
        self.threads = threads
        self._engine: Any = None
        self._load_attempted = False

    def load(self) -> bool:
        if not self.enabled:
            return False
        if self._engine is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True

        # Avoid unexpected network downloads during offline tests when weights aren't staged
        has_local_weights = self.workdir.exists() and any(self.workdir.rglob("*.onnx"))
        if not has_local_weights and not self.auto_download:
            logger.info(
                "RUAccent ONNX weights not found in %s; using custom stress dictionary fallback.",
                self.workdir,
            )
            return False

        try:
            from ruaccent import RUAccent

            eng = RUAccent()
            eng.load(
                model=self.model_size,
                custom_dict=self.custom_dict,
                workdir=str(self.workdir),
                threads=self.threads,
            )
            self._engine = eng
            logger.info("Loaded RUAccent v2 ONNX (%s) from %s", self.model_size, self.workdir)
            return True
        except Exception as exc:
            logger.warning("RUAccent load failed (%s); falling back to custom stress dict.", exc)
            self._engine = None
            return False

    def accentize(self, text: str) -> str:
        """Restore ё and insert '+' before stressed vowels for natural Russian TTS."""
        if not text.strip():
            return text
        if not self.enabled:
            return text

        if self._engine is None and not self._load_attempted:
            self.load()

        if self._engine is not None:
            try:
                accented = str(self._engine.process_all(text))
                return ensure_yo_stressed(accented)
            except Exception as exc:
                logger.warning("RUAccent inference failed (%s); using fallback stress dict.", exc)

        return ensure_yo_stressed(apply_custom_stress_dict(text, self.custom_dict))

    def unload(self) -> None:
        self._engine = None
        self._load_attempted = False
        gc.collect()
