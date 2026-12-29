from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.rag import BaseEmbedder, l2_normalize
from storage.repositories import MeetingSegmentRecord


@dataclass(slots=True)
class RawChapter:
    """Contiguous thematic chapter of transcript segments bounded by E5 topic shifts."""

    chapter_index: int
    start_ms: int
    end_ms: int
    segments: list[MeetingSegmentRecord]
    estimated_tokens: int


def _estimate_segment_tokens(seg: MeetingSegmentRecord) -> int:
    text = f"[{seg.id}] {seg.display_name}: {seg.text}"
    return max(1, int(len(text) / 2.2) + 8)


def segment_meeting_into_chapters(
    segments: list[MeetingSegmentRecord],
    embedder: BaseEmbedder | None = None,
    *,
    target_chapter_tokens: int = 3000,
    min_chapter_tokens: int = 1100,
    max_chapter_tokens: int = 4200,
    window_size: int = 4,
) -> list[RawChapter]:
    """Split a meeting transcript into thematic chapters via E5 TextTiling boundary detection.

    Embeds all segments once in a single batch (~0.3s for 200 segments on CPU), computes
    sliding-window cosine similarity across adjacent blocks, and picks the deepest semantic
    topic shifts within `[min_chapter_tokens, max_chapter_tokens]`.
    """
    if not segments:
        return []

    seg_tokens = [_estimate_segment_tokens(s) for s in segments]
    prefix_tokens = [0]
    for tok in seg_tokens:
        prefix_tokens.append(prefix_tokens[-1] + tok)
    total_tokens = prefix_tokens[-1]
    n = len(segments)

    if total_tokens <= max_chapter_tokens or n <= 2:
        return [
            RawChapter(
                chapter_index=1,
                start_ms=segments[0].start_ms,
                end_ms=segments[-1].end_ms,
                segments=list(segments),
                estimated_tokens=total_tokens,
            )
        ]

    # Compute boundary similarity scores sim[i] between segments[:i] window and segments[i:] window
    boundary_sim = np.ones(n, dtype=np.float32)
    if embedder is not None:
        texts = [s.text.strip() or "..." for s in segments]
        vecs = embedder.embed_passages(texts)  # shape (N, dim), L2-normalized
        w = max(1, min(window_size, n // 2))
        for i in range(1, n):
            left_start = max(0, i - w)
            right_end = min(n, i + w)
            left_vec = l2_normalize(np.mean(vecs[left_start:i], axis=0))
            right_vec = l2_normalize(np.mean(vecs[i:right_end], axis=0))
            sim = float(np.dot(left_vec, right_vec))
            # Reward natural conversational pauses (>= 1.5s gap) as slight tie-breakers
            pause_ms = segments[i].start_ms - segments[i - 1].end_ms
            if pause_ms >= 1500:
                sim -= 0.03
            boundary_sim[i] = sim

    chapters: list[RawChapter] = []
    start = 0
    min_tail = max(400, min_chapter_tokens // 2)

    while start < n:
        remaining = total_tokens - prefix_tokens[start]
        if remaining <= max_chapter_tokens:
            end = n
        else:
            best_idx: int | None = None
            best_cost = float("inf")
            fallback_idx: int | None = None

            for idx in range(start + 1, n):
                cur_tokens = prefix_tokens[idx] - prefix_tokens[start]
                tail_tokens = total_tokens - prefix_tokens[idx]
                if cur_tokens < min_chapter_tokens:
                    continue
                if cur_tokens > max_chapter_tokens:
                    if fallback_idx is None:
                        fallback_idx = idx
                    break
                if tail_tokens < min_tail:
                    continue

                # Lower semantic similarity = stronger topic boundary
                length_penalty = (
                    0.05 * abs(cur_tokens - target_chapter_tokens) / float(target_chapter_tokens)
                )
                cost = float(boundary_sim[idx]) + length_penalty
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx

            if best_idx is not None:
                end = best_idx
            elif fallback_idx is not None:
                end = fallback_idx
            else:
                # Single huge segment edge case: advance at least 1 segment
                end = min(n, start + 1)

        slice_segs = segments[start:end]
        chapters.append(
            RawChapter(
                chapter_index=len(chapters) + 1,
                start_ms=slice_segs[0].start_ms,
                end_ms=slice_segs[-1].end_ms,
                segments=list(slice_segs),
                estimated_tokens=prefix_tokens[end] - prefix_tokens[start],
            )
        )
        start = end

    return chapters
