#!/usr/bin/env python3
"""Soak & memory-leak test for PrivateDeskAI (8 GB target budget <= 5200 MB RSS).

Repeatedly exercises FastRouter commands, SQLite + Hybrid RAG indexing/search,
PrivacyGate offline blocking, dual-channel meeting recording cycles, and Web API
calls while tracking RSS growth and enforcing the 5200 MB ceiling.

Usage examples:
    uv run python scripts/soak_test.py --cycles 20
    uv run python scripts/soak_test.py --hours 24 --interval-sec 5
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import psutil

from audio.capture import AudioFrame
from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from config import AppConfig, AppSection, AudioSection, LlmModelConfig, ModelsSection
from core.privacy_gate import PrivacyGate
from main import VoiceAssistantOrchestrator
from storage.db import Database
from storage.repositories import StorageRepository
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult, WordTimestamp
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit


class _SoakWakeWord(BaseWakeWordDetector):
    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        return None


class _SoakStt(BaseTranscriber):
    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(
            text="тестовая реплика встречи",
            words=[WordTimestamp("тестовая", 0.0, 0.2), WordTimestamp("реплика", 0.2, 0.5)],
            duration_sec=len(audio) / float(sample_rate),
            elapsed_sec=0.005,
            engine="soak_stt",
        )


class _SoakTts(BaseTts):
    def synthesize(self, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(160, dtype=np.float32), sample_rate=16000)


@dataclass(slots=True)
class SoakReport:
    cycles_completed: int
    elapsed_sec: float
    start_rss_mb: float
    peak_rss_mb: float
    end_rss_mb: float
    rss_growth_mb: float
    budget_mb: float
    max_allowed_growth_mb: float
    within_budget: bool
    no_leak_detected: bool


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


async def run_soak(
    *,
    cycles: int = 20,
    duration_sec: float | None = None,
    interval_sec: float = 0.0,
    budget_mb: float = 5200.0,
    max_growth_mb: float = 150.0,
) -> SoakReport:
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="privatedesk-soak-") as tmp:
        tmp_path = Path(tmp)
        cfg = AppConfig(
            app=AppSection(data_dir=tmp_path, ram_budget_mb=int(budget_mb)),
            audio=AudioSection(sample_rate=16000, frame_ms=32),
            models=ModelsSection(llm=LlmModelConfig(base_url="http://127.0.0.1:8081/v1")),
        )
        db = Database(tmp_path / "soak.db")
        db.init_schema()
        hw = MockHardware(offline=True)
        repo = StorageRepository(db)
        gate = PrivacyGate(
            hardware=hw,
            repository=repo,
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="ok")),
        )
        llm = LlamaServerClient(
            cfg.models.llm,
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Принято."},
                            }
                        ]
                    },
                )
            ),
        )
        orch = VoiceAssistantOrchestrator(
            cfg,
            db=db,
            hardware=hw,
            playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
            wakeword=_SoakWakeWord(),
            vad=EnergyVad(),
            stt=_SoakStt(),
            diarizer=SingleSpeakerDiarizer(),
            tts=_SoakTts(),
            llm_client=llm,
            privacy_gate=gate,
        )

        # Warm up 2 cycles before capturing baseline RSS
        frame = AudioFrame(samples=np.full(512, 0.1, dtype=np.float32), sample_rate=16000)
        for _ in range(2):
            await orch.agent.handle_utterance("поставь таймер на 10 секунд")
            orch.timer_manager.cancel_all()
        gc.collect()
        start_rss = _rss_mb()
        peak_rss = start_rss

        completed = 0
        deadline = (t0 + duration_sec) if duration_sec is not None else None
        try:
            while True:
                if deadline is not None:
                    if time.monotonic() >= deadline:
                        break
                elif completed >= cycles:
                    break

                # 1. FastRouter command + timer cancel
                await orch.agent.handle_utterance("поставь таймер на 10 секунд")
                orch.timer_manager.cancel_all()

                # 2. Note creation + RAG hybrid search + delete
                note_res = orch.tool_registry.notes_tool.execute(
                    {
                        "title": f"Заметка {completed}",
                        "content": f"Контракт с Иваном итерация {completed}",
                    }
                )
                orch.tool_registry.memory_tool.execute({"query": "контракт Иван", "top_k": 3})
                orch.tool_registry.notes_tool.delete_and_unindex(note_res["note_id"])

                # 3. PrivacyGate offline block check
                await orch.tool_registry.web_search_tool.execute({"query": "погода"})

                # 4. Meeting record -> feed frames -> stop
                await orch.start_meeting(title=f"Встреча {completed}", audio_mode="single")
                await orch.process_audio_frame(frame)
                await orch.stop_meeting()
                # Drain queue & remove temporary wav to avoid disk growth in long soaks
                mid = await orch.post_process_queue.get()
                mrec = orch.repo.get_meeting(mid)
                if mrec and Path(mrec.audio_path).exists():
                    Path(mrec.audio_path).unlink()

                completed += 1
                if completed % 5 == 0:
                    gc.collect()
                peak_rss = max(peak_rss, _rss_mb())
                if interval_sec > 0:
                    await asyncio.sleep(interval_sec)
        finally:
            await orch.stop_background_workers()
            gc.collect()

    end_rss = _rss_mb()
    growth = max(0.0, end_rss - start_rss)
    return SoakReport(
        cycles_completed=completed,
        elapsed_sec=time.monotonic() - t0,
        start_rss_mb=start_rss,
        peak_rss_mb=peak_rss,
        end_rss_mb=end_rss,
        rss_growth_mb=growth,
        budget_mb=budget_mb,
        max_allowed_growth_mb=max_growth_mb,
        within_budget=peak_rss <= budget_mb,
        no_leak_detected=growth <= max_growth_mb,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stability & memory-leak soak test.")
    parser.add_argument("--cycles", type=int, default=20, help="Number of cycles (default: 20).")
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Optional soak duration in hours (overrides --cycles).",
    )
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=0.0,
        help="Optional pause between cycles in seconds.",
    )
    parser.add_argument("--budget-mb", type=float, default=5200.0, help="Max RSS budget in MB.")
    parser.add_argument(
        "--max-growth-mb",
        type=float,
        default=150.0,
        help="Max allowed RSS drift from baseline in MB.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    duration_sec = args.hours * 3600.0 if args.hours is not None else None
    report = asyncio.run(
        run_soak(
            cycles=args.cycles,
            duration_sec=duration_sec,
            interval_sec=args.interval_sec,
            budget_mb=args.budget_mb,
            max_growth_mb=args.max_growth_mb,
        )
    )
    if args.as_json:
        from dataclasses import asdict

        print(json.dumps(asdict(report), indent=2))
    else:
        status = "PASS" if (report.within_budget and report.no_leak_detected) else "FAIL"
        print(
            f"Soak Test: {status}\n"
            f"  Cycles Completed : {report.cycles_completed} ({report.elapsed_sec:.2f} s)\n"
            f"  Start / Peak / End RSS : "
            f"{report.start_rss_mb:.1f} / {report.peak_rss_mb:.1f} / {report.end_rss_mb:.1f} MB\n"
            f"  RSS Growth       : {report.rss_growth_mb:.1f} MB "
            f"(limit <= {report.max_allowed_growth_mb:.1f} MB)\n"
            f"  Target Budget    : {report.budget_mb:.1f} MB"
        )

    if not (report.within_budget and report.no_leak_detected):
        print("Soak test failed budget or leak threshold!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
