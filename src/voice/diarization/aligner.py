from __future__ import annotations

from dataclasses import dataclass

from voice.diarization.base import SpeakerSpan
from voice.stt.base import WordTimestamp


@dataclass(slots=True)
class AlignedSegment:
    """A continuous speaker turn ready to be persisted into meeting_segments."""

    speaker_key: str
    channel: str
    start_ms: int
    end_ms: int
    raw_text: str
    confidence: float | None = None


def _pick_speaker_for_word(
    word: WordTimestamp,
    spans: list[SpeakerSpan],
    *,
    previous_speaker: str | None,
    default_speaker: str,
    nearest_tolerance_sec: float,
) -> str:
    """Select the speaker span with maximum time overlap with the given word."""
    best_speaker: str | None = None
    best_overlap = 0.0
    w_start = word.start_sec
    w_end = max(word.end_sec, word.start_sec)

    for span in spans:
        overlap = min(w_end, span.end_sec) - max(w_start, span.start_sec)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = span.speaker_key

    if best_speaker is not None:
        return best_speaker

    # Zero overlap: fall back to nearest span within tolerance
    w_mid = 0.5 * (w_start + w_end)
    nearest_speaker: str | None = None
    nearest_dist = nearest_tolerance_sec
    for span in spans:
        if w_mid < span.start_sec:
            dist = span.start_sec - w_mid
        elif w_mid > span.end_sec:
            dist = w_mid - span.end_sec
        else:
            dist = 0.0
        if dist <= nearest_dist:
            nearest_dist = dist
            nearest_speaker = span.speaker_key

    if nearest_speaker is not None:
        return nearest_speaker
    return previous_speaker or default_speaker


def align_words_to_speakers(
    words: list[WordTimestamp],
    speaker_spans: list[SpeakerSpan],
    *,
    channel: str = "room",
    default_speaker_key: str | None = None,
    pause_split_sec: float = 2.0,
    nearest_tolerance_sec: float = 0.5,
) -> list[AlignedSegment]:
    """Align timestamped STT words to diarizer speaker spans.

    Per SPEC Section 3.3:
    - Each word is assigned to the speaker with the largest time overlap.
    - Consecutive words of the same speaker are merged into one turn.
    - A new turn starts on speaker change OR when pause > 2.0 seconds.
    """
    if not words:
        return []

    fallback_key = default_speaker_key or ("Remote_1" if channel == "remote" else "Room_1")
    ordered_words = sorted(words, key=lambda w: (w.start_sec, w.end_sec))

    segments: list[AlignedSegment] = []
    cur_speaker: str | None = None
    cur_words: list[str] = []
    cur_probs: list[float] = []
    cur_start_sec: float = 0.0
    cur_end_sec: float = 0.0

    def _flush() -> None:
        nonlocal cur_speaker, cur_words, cur_probs
        if not cur_words or cur_speaker is None:
            return
        avg_conf = (sum(cur_probs) / len(cur_probs)) if cur_probs else None
        segments.append(
            AlignedSegment(
                speaker_key=cur_speaker,
                channel=channel,
                start_ms=max(0, int(round(cur_start_sec * 1000.0))),
                end_ms=max(0, int(round(cur_end_sec * 1000.0))),
                raw_text=" ".join(cur_words).strip(),
                confidence=round(avg_conf, 4) if avg_conf is not None else None,
            )
        )
        cur_words = []
        cur_probs = []

    for word in ordered_words:
        token = word.word.strip()
        if not token:
            continue
        spk = _pick_speaker_for_word(
            word,
            speaker_spans,
            previous_speaker=cur_speaker,
            default_speaker=fallback_key,
            nearest_tolerance_sec=nearest_tolerance_sec,
        )
        pause = (word.start_sec - cur_end_sec) if cur_words else 0.0

        if cur_words and (spk != cur_speaker or pause > pause_split_sec):
            _flush()
            cur_speaker = spk
            cur_start_sec = word.start_sec
            cur_end_sec = max(word.end_sec, word.start_sec)
        elif not cur_words:
            cur_speaker = spk
            cur_start_sec = word.start_sec
            cur_end_sec = max(word.end_sec, word.start_sec)
        else:
            cur_end_sec = max(cur_end_sec, word.end_sec)

        cur_words.append(token)
        if word.probability is not None:
            cur_probs.append(float(word.probability))

    _flush()
    return segments


def merge_channel_segments(*channel_lists: list[AlignedSegment]) -> list[AlignedSegment]:
    """Chronologically merge aligned segments across room & remote channels."""
    merged: list[AlignedSegment] = []
    for segs in channel_lists:
        merged.extend(segs)
    merged.sort(key=lambda s: (s.start_ms, s.end_ms, s.channel))
    return merged
