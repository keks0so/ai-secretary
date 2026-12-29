from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from brain.rag import BaseEmbedder
from voice.tts.normalizer import normalize_russian_for_tts
from voice.wakeword import extract_wake_name_command

_WORD_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9]+", flags=re.UNICODE)
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]", flags=re.UNICODE)

# Semantic prototypes for stopping/interrupting speech (embedded once via E5, ~10 KB RAM)
DEFAULT_STOP_PROTOTYPES: tuple[str, ...] = (
    "стоп",
    "хватит",
    "замолчи",
    "помолчи",
    "тихо",
    "остановись",
    "прекрати говорить",
    "перестань",
    "отмена",
    "отбой",
    "достаточно не продолжай",
    "можешь не продолжать",
    "всё понял спасибо хватит",
    "закругляйся хорош",
    "не надо больше говорить",
    "не надо",
    "подожди не говори",
    "давай потом не сейчас",
    "выключи",
    "убери не интересно",
)

# Contrastive anchors for backchannels / continuation / normal speech fragments
DEFAULT_NON_STOP_PROTOTYPES: tuple[str, ...] = (
    "продолжай рассказывать",
    "да интересно подробнее",
    "угу хорошо слушаю дальше",
    "хорошо отлично супер понятно конечно ладно",
    "оптимизация затрат и финансовая модель",
    "завтра встреча с Иваном в пятнадцать часов",
    "температура плюс пять градусов пасмурно",
    "конструкция проверка бэкенд протокол",
    "позитив нормально решение обсуждение",
)


@dataclass(slots=True)
class BargeInDecision:
    should_stop: bool
    reason: str = ""  # "stop_intent" | "wake_name" | ""
    residual_text: str = ""
    followup_command: str = ""
    arm_listening: bool = False
    stop_score: float = 0.0
    non_stop_score: float = 0.0


def subtract_echo_words(heard_text: str, spoken_text: str) -> str:
    """Remove words from `heard_text` that come from the assistant's own `spoken_text` echo.

    Compares against BOTH raw `spoken_text` and `normalize_russian_for_tts(spoken_text)`
    (so spoken dates/times/units like 'семнадцать часов сорок пять минут' are subtracted too),
    and drops exact matches, 5-char stem matches, and window-clipped prefixes (e.g. 'за' of
    'затрат').
    """
    heard_tokens = _WORD_RE.findall(heard_text)
    if not heard_tokens:
        return ""
    if not spoken_text.strip():
        return " ".join(heard_tokens)

    combined_spoken = f"{spoken_text} {normalize_russian_for_tts(spoken_text)}"
    echo_exact: set[str] = set()
    echo_stems: set[str] = set()
    for tok in _WORD_RE.findall(combined_spoken):
        norm = tok.lower().replace("ё", "е")
        echo_exact.add(norm)
        if len(norm) >= 5:
            echo_stems.add(norm[:5])

    residual: list[str] = []
    last_idx = len(heard_tokens) - 1
    for idx, tok in enumerate(heard_tokens):
        norm = tok.lower().replace("ё", "е")
        if norm in echo_exact:
            continue
        # Preserve negated user verbs (e.g. "можешь не продолжать" vs spoken "продолжению")
        prev_is_negation = bool(residual and residual[-1].lower() == "не")
        if not prev_is_negation and len(norm) >= 5 and norm[:5] in echo_stems:
            continue
        # Drop syllables/fragments clipped at the rolling audio window edges
        # (e.g. leading 'туры'/'трат' or trailing 'за'/'пере' from spoken words)
        if idx == 0 and len(norm) >= 2 and any(
            w.endswith(norm) and len(w) > len(norm) for w in echo_exact
        ):
            continue
        if (idx == last_idx or len(norm) <= 3) and len(norm) >= 2 and any(
            w.startswith(norm) and len(w) > len(norm) for w in echo_exact
        ):
            continue
        residual.append(tok)

    return " ".join(residual).strip()


def _is_valid_russian_residual(text: str) -> bool:
    """Reject tiny 1-3 char clipped syllables and English echo hallucinations (e.g. 'Positive')."""
    low = text.strip().lower()
    if low == "stop":
        return True
    cyr_count = len(_CYRILLIC_RE.findall(low))
    return cyr_count >= 4


class SemanticBargeInDetector:
    """Zero-extra-RAM semantic barge-in detector reusing the already-loaded E5 embedder.

    Combines normalized echo subtraction with contrastive E5 cosine classification
    (STOP vs NON-STOP/CONTINUE) so natural Russian interruptions ('стоп', 'хватит',
    'всё, я понял', 'закругляйся', 'не надо дальше', 'помолчи', 'давай потом')
    are understood semantically without self-interrupting on speaker echo.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        *,
        stop_prototypes: Sequence[str] | None = None,
        non_stop_prototypes: Sequence[str] | None = None,
    ) -> None:
        self.embedder = embedder
        self._stop_protos = list(stop_prototypes or DEFAULT_STOP_PROTOTYPES)
        self._non_stop_protos = list(non_stop_prototypes or DEFAULT_NON_STOP_PROTOTYPES)
        self._stop_mat: np.ndarray | None = None
        self._non_stop_mat: np.ndarray | None = None

    def _ensure_index(self) -> None:
        if self._stop_mat is not None and self._non_stop_mat is not None:
            return
        self._stop_mat = self.embedder.embed_passages(self._stop_protos)
        self._non_stop_mat = self.embedder.embed_passages(self._non_stop_protos)

    def score_stop_intent(self, text: str) -> tuple[bool, float, float]:
        """Classify whether `text` semantically expresses wanting the assistant to stop."""
        cleaned = text.strip()
        if not cleaned or not _is_valid_russian_residual(cleaned):
            return False, 0.0, 0.0
        self._ensure_index()
        assert self._stop_mat is not None and self._non_stop_mat is not None

        q = self.embedder.embed_query(cleaned)
        s_stop = float(np.max(self._stop_mat @ q)) if len(self._stop_mat) else 0.0
        s_non = float(np.max(self._non_stop_mat @ q)) if len(self._non_stop_mat) else 0.0
        margin = s_stop - s_non

        # Adaptive gating: anisotropic neural E5 has BOTH scores >= 0.65 (~0.78-0.95),
        # whereas fallback/orthogonal embedders keep unrelated non-stop anchors low (< 0.65).
        if min(s_stop, s_non) >= 0.65:
            is_stop = s_stop >= 0.880 and margin >= 0.035
        else:
            is_stop = s_stop >= 0.25 and margin >= 0.05
        return is_stop, s_stop, s_non

    def check_utterance(
        self,
        heard_text: str,
        *,
        spoken_text: str = "",
        assistant_name: str = "Виктор",
        aliases: Sequence[str] = (),
    ) -> BargeInDecision:
        """Decide if live mic speech during TTS playback should interrupt the assistant."""
        residual = subtract_echo_words(heard_text, spoken_text)
        if not residual or not _is_valid_russian_residual(residual):
            return BargeInDecision(should_stop=False, residual_text=residual)

        # 1. Direct address by name during playback ("Виктор!" or "Виктор, хватит / какая погода?")
        wake = extract_wake_name_command(
            residual,
            assistant_name=assistant_name,
            aliases=aliases,
        )
        if wake is not None:
            if wake.is_bare_call:
                return BargeInDecision(
                    should_stop=True,
                    reason="wake_name",
                    residual_text=residual,
                    arm_listening=True,
                )
            is_stop, s_stop, s_non = self.score_stop_intent(wake.command)
            if is_stop:
                return BargeInDecision(
                    should_stop=True,
                    reason="stop_intent",
                    residual_text=residual,
                    stop_score=s_stop,
                    non_stop_score=s_non,
                )
            return BargeInDecision(
                should_stop=True,
                reason="wake_name",
                residual_text=residual,
                followup_command=wake.command,
            )

        # 2. Semantic stop-speaking intent without even repeating the assistant's name
        is_stop, s_stop, s_non = self.score_stop_intent(residual)
        if is_stop:
            return BargeInDecision(
                should_stop=True,
                reason="stop_intent",
                residual_text=residual,
                stop_score=s_stop,
                non_stop_score=s_non,
            )

        return BargeInDecision(
            should_stop=False,
            residual_text=residual,
            stop_score=s_stop,
            non_stop_score=s_non,
        )
