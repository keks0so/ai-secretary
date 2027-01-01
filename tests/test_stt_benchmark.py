from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from config import SttModelConfig
from voice.stt.base import (
    BaseTranscriber,
    TranscriptionResult,
    WordTimestamp,
    create_transcriber,
    load_audio_mono_16k,
)
from voice.stt.tinyasr import TinyAsrTranscriber, _parse_tinyasr_words
from voice.stt.whisper import FasterWhisperTranscriber

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_stt  # noqa: E402


class DummyTranscriber(BaseTranscriber):
    engine_name = "dummy_stt"

    def __init__(self, output_text: str) -> None:
        self.output_text = output_text
        self.unloaded = False

    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        duration = len(audio) / float(sample_rate)
        words = [
            WordTimestamp(word=w, start_sec=0.0, end_sec=duration)
            for w in self.output_text.split()
        ]
        return TranscriptionResult(
            text=self.output_text,
            words=words,
            language=language or "ru",
            duration_sec=duration,
            elapsed_sec=0.05,
            engine=self.engine_name,
        )

    def unload(self) -> None:
        self.unloaded = True


def test_create_transcriber_factory_switch() -> None:
    t_tiny = create_transcriber(SttModelConfig(engine="tinyasr"))
    t_whisper = create_transcriber(SttModelConfig(engine="faster_whisper"))

    assert isinstance(t_tiny, TinyAsrTranscriber)
    assert isinstance(t_whisper, FasterWhisperTranscriber)


def test_parse_tinyasr_words_merges_join_punctuation() -> None:
    raw = [
        {"text": "Привет", "start": 0.0, "end": 0.4},
        {"text": ",", "start": 0.4, "end": 0.45, "join": True},
        {"text": "Профит", "start": 0.5, "end": 0.9},
        {"text": ".", "start": 0.9, "end": 0.95, "join": True},
    ]

    text, words = _parse_tinyasr_words(raw)
    assert text == "Привет, Профит."
    assert [(w.word, w.start_sec, w.end_sec) for w in words] == [
        ("Привет,", 0.0, 0.45),
        ("Профит.", 0.5, 0.95),
    ]


def test_tinyasr_live_smoke_and_context_biasing() -> None:
    stt = TinyAsrTranscriber(model_dir=Path("./models/tinyasr"), language="ru", threads=2, beam=4)
    stt.set_context(title="Виктор", terms=["Профит", "СЭД", "профит", "1С"])
    assert stt._ctx_title == "Виктор"
    assert stt._ctx_desc == "Профит, СЭД, 1С"

    if stt.lib_path.exists() and stt.model_path.exists() and stt.vad_path.exists():
        # Pure silence returns empty string without error
        empty = stt.transcribe_array(np.zeros(16000, dtype=np.float32), sample_rate=16000)
        assert empty.text == ""
        assert empty.engine == "tinyasr"

        # Real meeting clip if available in local data/
        meeting_wav = Path("data/audio/e328859b-5860-4825-93b7-07de2d5c0e9a.wav")
        if meeting_wav.exists():
            audio, sr = load_audio_mono_16k(meeting_wav)
            snippet = audio[int(350 * sr) : int(376 * sr)]
            res = stt.transcribe_array(snippet, sample_rate=sr, language="ru")
            assert "профит" in res.text.lower()
            assert "1с" in res.text.lower()
            assert len(res.words) > 20
        stt.unload()


def test_load_audio_mono_16k_resamples_stereo(tmp_path: Path) -> None:
    wav_path = tmp_path / "stereo_44k.wav"
    sr_in = 44100
    t = np.linspace(0, 1.0, sr_in, endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    sf.write(str(wav_path), stereo, sr_in)

    mono, sr_out = load_audio_mono_16k(wav_path)
    assert sr_out == 16000
    assert mono.ndim == 1
    assert abs(len(mono) - 16000) <= 2


def test_benchmark_wer_cyrillic_and_report(tmp_path: Path) -> None:
    wav_path = tmp_path / "ru_en_tech.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
    (tmp_path / "ru_en_tech.txt").write_text(
        "Проверить KPI и деплой в Kubernetes", encoding="utf-8"
    )

    dummy = DummyTranscriber("Проверить KPI и деплой в Kubernetes")
    report = benchmark_stt.benchmark_engine(dummy, [wav_path], language="ru")

    assert dummy.unloaded is True
    assert len(report.entries) == 1
    entry = report.entries[0]
    assert entry.has_cyrillic is True
    assert entry.wer == 0.0
    assert entry.rtf > 0

    md = benchmark_stt.format_markdown_report([report])
    assert "STT Benchmark Summary" in md
    assert "ru_en_tech.wav" in md
    assert benchmark_stt.compute_wer("один два три", "один четыре три") == 1 / 3
    assert benchmark_stt.has_cyrillic("Привет KPI") is True
    assert benchmark_stt.has_cyrillic("Hello KPI") is False
