#!/usr/bin/env python3
"""Benchmark Parakeet-TDT-0.6b-v3 (INT8 ONNX) vs faster-whisper on WAV fixtures.

Usage examples:
    uv run python scripts/benchmark_stt.py --generate-fixtures \\
        --engines parakeet_tdt_v3 faster_whisper
    uv run python scripts/benchmark_stt.py --fixtures tests/fixtures --whisper-model large-v3-turbo
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

from voice.stt.base import BaseTranscriber, load_audio_mono_16k
from voice.stt.parakeet import ParakeetTranscriber
from voice.stt.whisper import FasterWhisperTranscriber

DEFAULT_FIXTURES_DIR = Path("tests/fixtures")

SYNTHETIC_FIXTURES: dict[str, str] = {
    "ru_clean.wav": (
        "Добрый день. Запиши заметку по встрече с Иваном Петровым. "
        "Мы договорились подготовить финальный отчёт до пятницы и поставить таймер на десять минут."
    ),
    "ru_en_tech.wav": (
        "Коллеги, на сегодняшнем митинге нужно проверить KPI за квартал, "
        "обновить деплой в Kubernetes и сверить P&L по новому релизу."
    ),
    "meeting_3spk.wav": (
        "Первый спикер: начинаем синхронизацию по проекту Альфа. "
        "Второй спикер: бэкенд готов, остаётся прогнать нагрузочный тест и проверить RAG. "
        "Третий спикер: отлично, я зафиксирую задачи и отправлю протокол в Obsidian."
    ),
}

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def get_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC_RE.search(text))


def normalize_words(text: str) -> list[str]:
    return [w.lower().replace("ё", "е") for w in _WORD_RE.findall(text)]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (Levenshtein distance over normalized word tokens)."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    prev = list(range(len(hyp) + 1))
    for i, r_word in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_word in enumerate(hyp, start=1):
            cost = 0 if r_word == h_word else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] / float(len(ref))


@dataclass(slots=True)
class FileBenchmarkEntry:
    engine: str
    file_name: str
    audio_duration_sec: float
    elapsed_sec: float
    rtf: float
    word_count: int
    has_cyrillic: bool
    wer: float | None
    rss_mb: float
    text: str


@dataclass(slots=True)
class EngineBenchmarkReport:
    engine: str
    load_time_sec: float
    rss_before_mb: float
    rss_after_load_mb: float
    rss_peak_mb: float
    rss_delta_mb: float
    avg_rtf: float
    entries: list[FileBenchmarkEntry]


def generate_synthetic_fixtures(fixtures_dir: Path, voice: str = "Milena") -> list[Path]:
    """Generate 16 kHz mono WAV fixtures on macOS using `say` + `ffmpeg`."""
    if shutil.which("say") is None or shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "Generating synthetic fixtures requires macOS `say` and `ffmpeg` in PATH."
        )

    fixtures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for filename, transcript in SYNTHETIC_FIXTURES.items():
        wav_path = fixtures_dir / filename
        txt_path = wav_path.with_suffix(".txt")
        aiff_path = wav_path.with_suffix(".aiff")
        try:
            subprocess.run(
                ["say", "-v", voice, "-o", str(aiff_path), transcript],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(aiff_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                check=True,
                capture_output=True,
            )
        finally:
            if aiff_path.exists():
                aiff_path.unlink()

        txt_path.write_text(transcript + "\n", encoding="utf-8")
        generated.append(wav_path)
    return generated


def discover_wav_files(fixtures_dir: Path) -> list[Path]:
    if not fixtures_dir.exists():
        return []
    return sorted(p for p in fixtures_dir.glob("*.wav") if p.is_file())


def build_transcriber(
    engine: str,
    *,
    language: str,
    device: str,
    parakeet_model_dir: Path | None,
    parakeet_quantization: str | None,
    whisper_model: str,
    whisper_compute_type: str,
) -> BaseTranscriber:
    if engine == "parakeet_tdt_v3":
        local_dir = (
            parakeet_model_dir
            if parakeet_model_dir and parakeet_model_dir.exists()
            else None
        )
        return ParakeetTranscriber(
            model_dir=local_dir,
            language=language,
            quantization=parakeet_quantization,
            device=device,
        )
    if engine == "faster_whisper":
        return FasterWhisperTranscriber(
            model_name=whisper_model,
            language=language,
            device=device,
            compute_type=whisper_compute_type,
        )
    raise ValueError(f"Unknown engine: {engine}")


def benchmark_engine(
    transcriber: BaseTranscriber,
    wav_files: list[Path],
    language: str = "ru",
) -> EngineBenchmarkReport:
    gc.collect()
    rss_before = get_rss_mb()

    t_load0 = time.perf_counter()
    if hasattr(transcriber, "load"):
        transcriber.load()
    load_time = time.perf_counter() - t_load0

    rss_after_load = get_rss_mb()
    rss_peak = rss_after_load
    entries: list[FileBenchmarkEntry] = []

    for wav_path in wav_files:
        audio, sr = load_audio_mono_16k(wav_path)
        result = transcriber.transcribe_array(audio, sample_rate=sr, language=language)
        cur_rss = get_rss_mb()
        rss_peak = max(rss_peak, cur_rss)

        ref_path = wav_path.with_suffix(".txt")
        wer: float | None = None
        if ref_path.exists():
            wer = compute_wer(ref_path.read_text(encoding="utf-8"), result.text)

        entries.append(
            FileBenchmarkEntry(
                engine=result.engine or transcriber.engine_name,
                file_name=wav_path.name,
                audio_duration_sec=result.duration_sec,
                elapsed_sec=result.elapsed_sec,
                rtf=result.rtf,
                word_count=len(result.words),
                has_cyrillic=has_cyrillic(result.text),
                wer=wer,
                rss_mb=cur_rss,
                text=result.text,
            )
        )

    avg_rtf = sum(e.rtf for e in entries) / len(entries) if entries else 0.0
    report = EngineBenchmarkReport(
        engine=entries[0].engine if entries else transcriber.engine_name,
        load_time_sec=load_time,
        rss_before_mb=rss_before,
        rss_after_load_mb=rss_after_load,
        rss_peak_mb=rss_peak,
        rss_delta_mb=max(0.0, rss_peak - rss_before),
        avg_rtf=avg_rtf,
        entries=entries,
    )
    transcriber.unload()
    return report


def format_markdown_report(reports: list[EngineBenchmarkReport]) -> str:
    lines = [
        "## STT Benchmark Summary",
        "",
        "| Engine | Load (s) | RSS Delta (MB) | Peak RSS (MB) | Avg RTF |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for rep in reports:
        lines.append(
            f"| `{rep.engine}` | {rep.load_time_sec:.2f} | {rep.rss_delta_mb:.1f} | "
            f"{rep.rss_peak_mb:.1f} | {rep.avg_rtf:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Per-File Results",
            "",
            "| Engine | File | Audio (s) | Latency (s) | RTF | Cyrillic | WER | Transcript |",
            "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :--- |",
        ]
    )
    for rep in reports:
        for e in rep.entries:
            wer_str = f"{e.wer * 100:.1f}%" if e.wer is not None else "n/a"
            cyr_str = "yes" if e.has_cyrillic else "NO!"
            preview = e.text.replace("|", "\\|")
            lines.append(
                f"| `{e.engine}` | `{e.file_name}` | {e.audio_duration_sec:.2f} | "
                f"{e.elapsed_sec:.2f} | {e.rtf:.3f} | {cyr_str} | {wer_str} | {preview} |"
            )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Parakeet-TDT-0.6b-v3 INT8 ONNX vs faster-whisper on WAV fixtures."
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help="Directory containing .wav test fixtures (and optional matching .txt references).",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=["parakeet_tdt_v3", "faster_whisper"],
        default=["parakeet_tdt_v3", "faster_whisper"],
        help="STT engines to benchmark.",
    )
    parser.add_argument("--language", default="ru", help="Target language code (default: ru).")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "coreml", "cuda"],
        default="auto",
        help="Execution device preference.",
    )
    parser.add_argument(
        "--parakeet-model-dir",
        type=Path,
        default=Path("./models/parakeet-tdt-0.6b-v3-int8-onnx"),
        help=(
            "Optional local Parakeet ONNX directory "
            "(falls back to HuggingFace download via onnx-asr)."
        ),
    )
    parser.add_argument(
        "--parakeet-quantization",
        default="int8",
        help="Quantization for Parakeet ONNX (default: int8).",
    )
    parser.add_argument(
        "--whisper-model",
        default="large-v3-turbo",
        help="faster-whisper model name (e.g., large-v3-turbo, medium, small).",
    )
    parser.add_argument(
        "--whisper-compute-type",
        default="int8",
        help="CTranslate2 compute_type for faster-whisper (default: int8).",
    )
    parser.add_argument(
        "--generate-fixtures",
        action="store_true",
        help=(
            "Generate 3 synthetic Russian/tech WAV fixtures in --fixtures "
            "using macOS `say` + `ffmpeg`."
        ),
    )
    parser.add_argument(
        "--say-voice",
        default="Milena",
        help="macOS `say` voice for --generate-fixtures (default: Milena).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full benchmark report as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.generate_fixtures:
        created = generate_synthetic_fixtures(args.fixtures, voice=args.say_voice)
        print(f"Generated {len(created)} synthetic fixtures in {args.fixtures}", file=sys.stderr)

    wav_files = discover_wav_files(args.fixtures)
    if not wav_files:
        print(
            f"No .wav files found in {args.fixtures}. "
            "Place ru_clean.wav / ru_en_tech.wav / meeting_3spk.wav there "
            "or pass --generate-fixtures on macOS.",
            file=sys.stderr,
        )
        return 2

    reports: list[EngineBenchmarkReport] = []
    for engine in args.engines:
        print(f"[benchmark] Loading {engine}...", file=sys.stderr)
        transcriber = build_transcriber(
            engine,
            language=args.language,
            device=args.device,
            parakeet_model_dir=args.parakeet_model_dir,
            parakeet_quantization=args.parakeet_quantization,
            whisper_model=args.whisper_model,
            whisper_compute_type=args.whisper_compute_type,
        )
        report = benchmark_engine(transcriber, wav_files, language=args.language)
        reports.append(report)

    print(format_markdown_report(reports))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in reports], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report to {args.json_out}", file=sys.stderr)

    # Warn if any engine failed to output Cyrillic on Russian benchmark
    if args.language == "ru":
        missing_cyrillic = [
            (r.engine, e.file_name)
            for r in reports
            for e in r.entries
            if not e.has_cyrillic
        ]
        if missing_cyrillic:
            print(
                f"\nWARNING: Non-Cyrillic output detected for language='ru': {missing_cyrillic}",
                file=sys.stderr,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
