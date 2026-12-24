from __future__ import annotations

import numpy as np

from voice.diarization.aligner import align_words_to_speakers, merge_channel_segments
from voice.diarization.base import SpeakerSpan
from voice.diarization.sortformer import SortformerDiarizer
from voice.stt.base import WordTimestamp


def test_align_words_overlap_and_pause_splitting() -> None:
    words = [
        WordTimestamp("Привет", 0.0, 0.4, 0.95),
        WordTimestamp("коллеги", 0.5, 1.0, 0.90),
        # Gap > 2.0s by same speaker -> must split into a new segment
        WordTimestamp("Начинаем", 3.5, 4.1, 0.92),
        # Speaker change
        WordTimestamp("Да", 4.2, 4.5, 0.88),
        WordTimestamp("готовы", 4.6, 5.2, 0.91),
    ]
    spans = [
        SpeakerSpan(speaker_key="Room_1", start_sec=0.0, end_sec=4.15, channel="room"),
        SpeakerSpan(speaker_key="Room_2", start_sec=4.15, end_sec=5.5, channel="room"),
    ]

    segments = align_words_to_speakers(words, spans, channel="room", pause_split_sec=2.0)

    assert len(segments) == 3
    assert segments[0].speaker_key == "Room_1"
    assert segments[0].raw_text == "Привет коллеги"
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 1000

    assert segments[1].speaker_key == "Room_1"
    assert segments[1].raw_text == "Начинаем"
    assert segments[1].start_ms == 3500

    assert segments[2].speaker_key == "Room_2"
    assert segments[2].raw_text == "Да готовы"
    assert segments[2].start_ms == 4200
    assert segments[2].end_ms == 5200


def test_align_words_nearest_span_and_dual_channel_merge() -> None:
    room_words = [WordTimestamp("Алло", 0.5, 0.9)]
    room_spans = [SpeakerSpan("Room_1", 0.1, 0.4, channel="room")]  # 0.3s away (< 0.5s tolerance)
    room_segs = align_words_to_speakers(room_words, room_spans, channel="room")

    remote_words = [WordTimestamp("Слышно", 0.2, 0.6)]
    remote_spans = [SpeakerSpan("Remote_1", 0.0, 1.0, channel="remote")]
    remote_segs = align_words_to_speakers(remote_words, remote_spans, channel="remote")

    merged = merge_channel_segments(room_segs, remote_segs)
    assert [(s.speaker_key, s.channel, s.raw_text) for s in merged] == [
        ("Remote_1", "remote", "Слышно"),
        ("Room_1", "room", "Алло"),
    ]


def test_sortformer_arrival_order_speaker_cache() -> None:
    diarizer = SortformerDiarizer(
        model_path="nonexistent.onnx",
        frame_shift_sec=0.1,
        min_span_sec=0.2,
        dual_channel=True,
    )
    # Chunk 1: raw slot 2 speaks first (frames 0..4), raw slot 0 speaks second (frames 5..9)
    probs_chunk1 = np.zeros((10, 4), dtype=np.float32)
    probs_chunk1[0:5, 2] = 0.9
    probs_chunk1[5:10, 0] = 0.9
    spans1 = diarizer.decode_probabilities(probs_chunk1, time_offset_sec=0.0, channel="room")

    assert [(s.speaker_key, round(s.start_sec, 2), round(s.end_sec, 2)) for s in spans1] == [
        ("Room_1", 0.0, 0.5),
        ("Room_2", 0.5, 1.0),
    ]

    # Chunk 2: slot 0 speaks first -> MUST retain stable label Room_2 from cache!
    probs_chunk2 = np.zeros((10, 4), dtype=np.float32)
    probs_chunk2[0:5, 0] = 0.9
    probs_chunk2[5:10, 2] = 0.9
    spans2 = diarizer.decode_probabilities(probs_chunk2, time_offset_sec=10.0, channel="room")

    assert [(s.speaker_key, round(s.start_sec, 2), round(s.end_sec, 2)) for s in spans2] == [
        ("Room_2", 10.0, 10.5),
        ("Room_1", 10.5, 11.0),
    ]
