from __future__ import annotations

import asyncio
import logging
import uuid
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from audio.capture import AudioFrame
from config import AppConfig
from core.events import (
    EventBus,
    MeetingSegmentEvent,
    MeetingStartedEvent,
    MeetingStoppedEvent,
)
from core.model_manager import ModelManager
from core.state_machine import DeviceState, StateMachine
from storage.repositories import MeetingRecord, MeetingSegmentRecord, StorageRepository
from voice.diarization.aligner import AlignedSegment, align_words_to_speakers
from voice.diarization.base import BaseDiarizer
from voice.diarization.sortformer import create_diarizer
from voice.stt.base import WordTimestamp
from voice.vad import BaseVad, EnergyVad

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ReadyAudioChunk:
    channel: str
    audio: np.ndarray
    time_offset_sec: float


class MeetingChunkBuffer:
    """VAD-aware 20-35s chunker that splits at natural silence pauses (SPEC Section 3.3)."""

    def __init__(
        self,
        channel: str,
        *,
        sample_rate: int = 16000,
        target_sec: float = 25.0,
        max_sec: float = 35.0,
        pause_split_sec: float = 0.5,
        vad: BaseVad | None = None,
        speech_threshold: float = 0.5,
    ) -> None:
        self.channel = channel
        self.sample_rate = sample_rate
        self.target_sec = target_sec
        self.max_sec = max_sec
        self.pause_split_sec = pause_split_sec
        self.vad = vad or EnergyVad(rms_threshold=0.015)
        self.speech_threshold = speech_threshold

        self._frames: list[np.ndarray] = []
        self._buffered_samples = 0
        self._total_emitted_samples = 0
        self._trailing_silence_sec = 0.0

    def add_frame(self, samples: np.ndarray) -> ReadyAudioChunk | None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return None

        self._frames.append(arr)
        self._buffered_samples += len(arr)

        frame_dur = len(arr) / float(self.sample_rate)
        prob = self.vad.speech_probability(arr, sample_rate=self.sample_rate)
        if prob >= self.speech_threshold:
            self._trailing_silence_sec = 0.0
        else:
            self._trailing_silence_sec += frame_dur

        buffered_sec = self._buffered_samples / float(self.sample_rate)
        should_split_pause = (
            buffered_sec >= self.target_sec and self._trailing_silence_sec >= self.pause_split_sec
        )
        should_split_cap = buffered_sec >= self.max_sec

        if should_split_pause or should_split_cap:
            return self.flush()
        return None

    def flush(self) -> ReadyAudioChunk | None:
        if not self._frames:
            return None
        audio = np.concatenate(self._frames).astype(np.float32, copy=False)
        offset_sec = self._total_emitted_samples / float(self.sample_rate)
        self._total_emitted_samples += len(audio)
        self._frames.clear()
        self._buffered_samples = 0
        self._trailing_silence_sec = 0.0
        return ReadyAudioChunk(
            channel=self.channel,
            audio=audio,
            time_offset_sec=offset_sec,
        )


class MeetingAudioWriter:
    """Raw 16 kHz PCM16 WAV writer supporting single-channel (mono) and dual-channel (stereo)."""

    def __init__(self, output_path: Path, *, sample_rate: int = 16000, dual_channel: bool = False):
        self.output_path = output_path
        self.sample_rate = sample_rate
        self.dual_channel = dual_channel
        self._wav: wave.Wave_write | None = None
        self._room_samples = 0
        self._remote_samples = 0
        self._room_pending: list[np.ndarray] = []
        self._remote_pending: list[np.ndarray] = []

    def open(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        wf = wave.open(str(self.output_path), "wb")  # noqa: SIM115
        wf.setnchannels(2 if self.dual_channel else 1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(self.sample_rate)
        self._wav = wf

    def write(self, samples: np.ndarray, channel: str = "room") -> None:
        if self._wav is None or len(samples) == 0:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not self.dual_channel:
            if channel != "room":
                return
            pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
            self._wav.writeframes(pcm.tobytes())
            self._room_samples += len(arr)
            return

        if channel == "remote":
            self._remote_pending.append(arr)
            self._remote_samples += len(arr)
        else:
            self._room_pending.append(arr)
            self._room_samples += len(arr)
        self._flush_stereo_pairs(pad_remaining=False)

    def _flush_stereo_pairs(self, *, pad_remaining: bool) -> None:
        if self._wav is None:
            return
        room_buf = (
            np.concatenate(self._room_pending)
            if self._room_pending
            else np.zeros(0, dtype=np.float32)
        )
        remote_buf = (
            np.concatenate(self._remote_pending)
            if self._remote_pending
            else np.zeros(0, dtype=np.float32)
        )
        if not pad_remaining:
            n = min(len(room_buf), len(remote_buf))
            if n == 0:
                return
            left, right = room_buf[:n], remote_buf[:n]
            self._room_pending = [room_buf[n:]] if len(room_buf) > n else []
            self._remote_pending = [remote_buf[n:]] if len(remote_buf) > n else []
        else:
            n = max(len(room_buf), len(remote_buf))
            if n == 0:
                return
            left = np.pad(room_buf, (0, n - len(room_buf)))
            right = np.pad(remote_buf, (0, n - len(remote_buf)))
            self._room_pending.clear()
            self._remote_pending.clear()

        stereo = np.empty(n * 2, dtype=np.float32)
        stereo[0::2] = left
        stereo[1::2] = right
        pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype("<i2")
        self._wav.writeframes(pcm.tobytes())

    @property
    def duration_sec(self) -> int:
        total = max(self._room_samples, self._remote_samples)
        return int(round(total / float(self.sample_rate))) if self.sample_rate > 0 else 0

    def close(self) -> None:
        if self._wav is None:
            return
        try:
            if self.dual_channel:
                self._flush_stereo_pairs(pad_remaining=True)
        finally:
            self._wav.close()
            self._wav = None


class MeetingSessionManager:
    """Manages MEETING_RECORDING -> chunked TinyASR+Sortformer -> MEETING_PROCESSING -> IDLE."""

    def __init__(
        self,
        config: AppConfig,
        *,
        repository: StorageRepository,
        state_machine: StateMachine,
        model_manager: ModelManager,
        event_bus: EventBus,
        diarizer: BaseDiarizer | None = None,
        post_process_queue: asyncio.Queue[str] | None = None,
    ) -> None:
        self.config = config
        self.repo = repository
        self.state_machine = state_machine
        self.model_manager = model_manager
        self.event_bus = event_bus
        self._injected_diarizer = diarizer
        self.post_process_queue: asyncio.Queue[str] = post_process_queue or asyncio.Queue()

        self._active_meeting: MeetingRecord | None = None
        self._writer: MeetingAudioWriter | None = None
        self._buffers: dict[str, MeetingChunkBuffer] = {}
        self._pending_tasks: list[asyncio.Task[list[MeetingSegmentRecord]]] = []
        self._chunk_lock = asyncio.Lock()

    @property
    def active_meeting(self) -> MeetingRecord | None:
        return self._active_meeting

    @property
    def is_recording(self) -> bool:
        return self._active_meeting is not None

    def _get_or_init_diarizer(self, dual_channel: bool) -> BaseDiarizer:
        if self._injected_diarizer is not None:
            return self._injected_diarizer
        existing = self.model_manager.get_diarizer()
        if existing is not None:
            return existing
        diarizer = create_diarizer(self.config.models.diarization, dual_channel=dual_channel)
        self.model_manager.set_diarizer(diarizer)
        return diarizer

    async def start_meeting(
        self,
        *,
        title: str | None = None,
        audio_mode: str | None = None,
    ) -> MeetingRecord:
        if self._active_meeting is not None:
            return self._active_meeting

        mode = audio_mode or ("dual_channel" if self.config.audio.loopback_device else "single")
        dual = mode == "dual_channel"
        meeting_id = str(uuid.uuid4())
        local_tz = ZoneInfo(self.config.app.timezone)
        started_at = datetime.now(local_tz).isoformat(timespec="seconds")
        default_title = title or f"Встреча {datetime.now(local_tz).strftime('%Y-%m-%d %H:%M')}"
        audio_path = self.config.app.data_dir / "audio" / f"{meeting_id}.wav"

        await self.state_machine.transition(DeviceState.MEETING_RECORDING, reason="start_meeting")

        meeting = self.repo.create_meeting(
            title=default_title,
            started_at=started_at,
            audio_path=str(audio_path),
            audio_mode=mode,
            status="recording",
            meeting_id=meeting_id,
        )

        writer = MeetingAudioWriter(
            audio_path,
            sample_rate=self.config.audio.sample_rate,
            dual_channel=dual,
        )
        writer.open()

        diarizer = self._get_or_init_diarizer(dual_channel=dual)
        diarizer.reset()
        self._sync_stt_glossary(title=default_title)

        channels = ("room", "remote") if dual else ("room",)
        self._buffers = {
            ch: MeetingChunkBuffer(
                ch,
                sample_rate=self.config.audio.sample_rate,
                target_sec=float(self.config.audio.meeting_chunk_target_sec),
                max_sec=float(self.config.audio.meeting_chunk_max_sec),
            )
            for ch in channels
        }
        self._writer = writer
        self._active_meeting = meeting
        self._pending_tasks.clear()

        await self.event_bus.publish(
            MeetingStartedEvent(
                meeting_id=meeting.id,
                title=meeting.title,
                audio_mode=meeting.audio_mode,
            )
        )
        return meeting

    async def feed_frame(self, frame: AudioFrame) -> None:
        """Accept an incoming 16 kHz audio frame during MEETING_RECORDING."""
        if self._active_meeting is None or self._writer is None:
            return
        if frame.channel not in self._buffers:
            return

        self._writer.write(frame.samples, channel=frame.channel)
        chunk = self._buffers[frame.channel].add_frame(frame.samples)
        if chunk is not None:
            task = asyncio.create_task(
                self._process_chunk(self._active_meeting.id, chunk),
                name=f"meeting-chunk-{frame.channel}",
            )
            self._pending_tasks.append(task)

    async def stop_meeting(self) -> MeetingRecord | None:
        """Stop recording, flush tail chunks, release diarizer, enqueue post-processing."""
        if self._active_meeting is None:
            return None

        meeting = self._active_meeting
        self._active_meeting = None

        await self.state_machine.transition(DeviceState.MEETING_PROCESSING, reason="stop_meeting")

        # Flush remaining audio per channel so transcript is ready in < 5 sec
        tail_chunks: list[ReadyAudioChunk] = []
        for buf in self._buffers.values():
            flushed = buf.flush()
            if flushed is not None and len(flushed.audio) > 0:
                tail_chunks.append(flushed)
        self._buffers.clear()

        for chunk in tail_chunks:
            self._pending_tasks.append(
                asyncio.create_task(
                    self._process_chunk(meeting.id, chunk),
                    name=f"meeting-tail-{chunk.channel}",
                )
            )

        if self._pending_tasks:
            results = await asyncio.gather(*self._pending_tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    logger.error("Meeting chunk processing error: %s", res)
            self._pending_tasks.clear()

        duration_sec = 0
        if self._writer is not None:
            duration_sec = self._writer.duration_sec
            self._writer.close()
            self._writer = None

        ended_at = datetime.now(ZoneInfo(self.config.app.timezone)).isoformat(timespec="seconds")
        speakers = [s.display_name for s in self.repo.list_speakers(meeting.id)]
        updated = self.repo.update_meeting(
            meeting.id,
            ended_at=ended_at,
            duration_sec=duration_sec,
            status="summarizing",
            participants=speakers,
        )

        if self.config.models.diarization.release_after_meeting and self._injected_diarizer is None:
            self.model_manager.release_meeting_models()

        await self.post_process_queue.put(meeting.id)
        await self.event_bus.publish(
            MeetingStoppedEvent(
                meeting_id=meeting.id,
                duration_sec=duration_sec,
                status="summarizing",
            )
        )
        await self.state_machine.transition(DeviceState.IDLE, reason="post_processing_queued")
        return updated

    async def import_audio_file(
        self,
        source_path: Path,
        *,
        title: str | None = None,
    ) -> MeetingRecord:
        """Import an external audio recording (.wav/.mp3/.m4a/.ogg/.opus) and schedule processing.

        Converts audio to 16 kHz mono WAV into data/audio/<meeting_id>.wav, then runs
        STT + Diarizer + Aligner + MeetingPostProcessor asynchronously in background.
        """
        import shutil
        import subprocess

        if not source_path.exists():
            raise FileNotFoundError(f"Audio file not found: {source_path}")

        meeting_id = str(uuid.uuid4())
        started_at = datetime.now(ZoneInfo(self.config.app.timezone)).isoformat(timespec="seconds")
        meeting_title = (title or "").strip() or f"Запись: {source_path.stem}"
        dest_wav = self.config.app.data_dir / "audio" / f"{meeting_id}.wav"
        dest_wav.parent.mkdir(parents=True, exist_ok=True)

        if source_path.suffix.lower() == ".wav":
            # Ensure 16 kHz mono PCM16 via ffmpeg when available, else copy directly
            if shutil.which("ffmpeg"):
                await asyncio.to_thread(
                    subprocess.run,
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(source_path),
                        "-ac",
                        "1",
                        "-ar",
                        str(self.config.audio.sample_rate),
                        "-c:a",
                        "pcm_s16le",
                        str(dest_wav),
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                shutil.copy2(source_path, dest_wav)
        else:
            if not shutil.which("ffmpeg"):
                raise RuntimeError("Для импорта не-WAV аудиофайлов требуется ffmpeg в PATH.")
            await asyncio.to_thread(
                subprocess.run,
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(source_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(self.config.audio.sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(dest_wav),
                ],
                check=True,
                capture_output=True,
            )

        meeting = self.repo.create_meeting(
            title=meeting_title,
            started_at=started_at,
            audio_path=str(dest_wav),
            audio_mode="single",
            status="transcribing",
            meeting_id=meeting_id,
        )
        asyncio.create_task(
            self._transcribe_imported_file(meeting.id, dest_wav),
            name=f"import-meeting-{meeting.id[:8]}",
        )
        return meeting

    async def _transcribe_imported_file(self, meeting_id: str, wav_path: Path) -> None:
        from voice.stt.base import load_audio_mono_16k

        try:
            audio, sr = await asyncio.to_thread(
                load_audio_mono_16k, wav_path, self.config.audio.sample_rate
            )
            duration_sec = int(round(len(audio) / float(sr))) if sr > 0 else 0
            chunk_samples = int(self.config.audio.meeting_chunk_target_sec * sr)
            if chunk_samples <= 0:
                chunk_samples = 25 * sr

            diarizer = self._get_or_init_diarizer(dual_channel=False)
            diarizer.reset()
            meeting_rec = self.repo.get_meeting(meeting_id)
            self._sync_stt_glossary(title=meeting_rec.title if meeting_rec else "")

            for offset in range(0, len(audio), chunk_samples):
                piece = audio[offset : offset + chunk_samples]
                if len(piece) == 0:
                    continue
                chunk = ReadyAudioChunk(
                    channel="room",
                    audio=piece,
                    time_offset_sec=offset / float(sr),
                )
                await self._process_chunk(meeting_id, chunk)

            speakers = [s.display_name for s in self.repo.list_speakers(meeting_id)]
            self.repo.update_meeting(
                meeting_id,
                ended_at=datetime.now(ZoneInfo(self.config.app.timezone)).isoformat(
                    timespec="seconds"
                ),
                duration_sec=duration_sec,
                participants=speakers,
                status="summarizing",
            )
            if (
                self.config.models.diarization.release_after_meeting
                and self._injected_diarizer is None
            ):
                self.model_manager.release_meeting_models()
            await self.post_process_queue.put(meeting_id)
        except Exception as exc:
            logger.exception("Imported meeting transcription failed for %s", meeting_id)
            self.repo.update_meeting(meeting_id, status="failed", error_message=str(exc))

    def _sync_stt_glossary(self, *, title: str = "") -> None:
        """Pass existing SQLite glossary terms into STT decoder context biasing."""
        try:
            stt = self.model_manager.get_stt()
            glossary = self.repo.list_glossary_terms()
            stt.set_context(
                title=title,
                terms=[t.canonical for t in glossary],
            )
        except Exception:
            logger.debug("Skipping STT glossary sync", exc_info=True)

    async def _process_chunk(
        self,
        meeting_id: str,
        chunk: ReadyAudioChunk,
    ) -> list[MeetingSegmentRecord]:
        async with self._chunk_lock:
            stt = self.model_manager.get_stt()
            diarizer = self._get_or_init_diarizer(dual_channel=len(self._buffers) > 1)

            def _run_sync() -> list[AlignedSegment]:
                stt_res = stt.transcribe_array(
                    chunk.audio,
                    sample_rate=self.config.audio.sample_rate,
                    language=self.config.models.stt.language,
                )
                if not stt_res.text.strip():
                    return []

                # Offset word timestamps by chunk start time
                if stt_res.words:
                    abs_words = [
                        WordTimestamp(
                            word=w.word,
                            start_sec=w.start_sec + chunk.time_offset_sec,
                            end_sec=w.end_sec + chunk.time_offset_sec,
                            probability=w.probability,
                        )
                        for w in stt_res.words
                    ]
                else:
                    # Fallback if engine didn't emit per-word timestamps
                    dur = len(chunk.audio) / float(self.config.audio.sample_rate)
                    abs_words = [
                        WordTimestamp(
                            word=stt_res.text.strip(),
                            start_sec=chunk.time_offset_sec,
                            end_sec=chunk.time_offset_sec + dur,
                        )
                    ]

                spans = diarizer.diarize_chunk(
                    chunk.audio,
                    sample_rate=self.config.audio.sample_rate,
                    time_offset_sec=chunk.time_offset_sec,
                    channel=chunk.channel,
                )
                return align_words_to_speakers(abs_words, spans, channel=chunk.channel)

            aligned_segments = await asyncio.to_thread(_run_sync)

            saved: list[MeetingSegmentRecord] = []
            for seg in aligned_segments:
                rec = self.repo.add_segment(
                    meeting_id,
                    speaker_key=seg.speaker_key,
                    channel=seg.channel,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    raw_text=seg.raw_text,
                    confidence=seg.confidence,
                )
                saved.append(rec)
                await self.event_bus.publish(
                    MeetingSegmentEvent(
                        meeting_id=meeting_id,
                        segment_id=rec.id,
                        seq_num=rec.seq_num,
                        speaker_key=rec.speaker_key,
                        display_name=rec.display_name,
                        channel=rec.channel,
                        start_ms=rec.start_ms,
                        end_ms=rec.end_ms,
                        text=rec.text,
                    )
                )
            return saved


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds into MM:SS or HH:MM:SS for UI and Markdown export."""
    total_sec = max(0, int(ms // 1000))
    hours, rem = divmod(total_sec, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def build_meeting_markdown(
    meeting: MeetingRecord,
    segments: list[MeetingSegmentRecord],
    action_items: list[Any] | None = None,
) -> str:
    """Render a clean Obsidian-compatible Markdown protocol for a meeting."""
    lines = [
        f"# {meeting.title}",
        "",
        f"- **Дата:** {meeting.started_at}",
        f"- **Длительность:** {format_timestamp_ms(meeting.duration_sec * 1000)}",
        f"- **Режим записи:** {meeting.audio_mode}",
    ]
    if meeting.participants:
        lines.append(f"- **Участники:** {', '.join(meeting.participants)}")
    lines.append("")

    if meeting.summary_md:
        lines.append(meeting.summary_md.strip())
        lines.append("")
    elif meeting.summary_json:
        lines.append(render_protocol_markdown(meeting.summary_json))
        lines.append("")

    if action_items:
        lines.append("## Задачи (Action Items)")
        lines.append("")
        for item in action_items:
            mark = "x" if item.status == "done" else " "
            assignee = f" (@{item.assignee})" if item.assignee else ""
            due = f" — до {item.due_date}" if item.due_date else ""
            lines.append(f"- [{mark}] {item.title}{assignee}{due}")
        lines.append("")

    lines.append("## Расшифровка")
    lines.append("")
    for seg in segments:
        ts = format_timestamp_ms(seg.start_ms)
        lines.append(f"- **[{ts}] {seg.display_name}:** {seg.text}")
    lines.append("")
    return "\n".join(lines)


def render_protocol_markdown(protocol: dict[str, Any]) -> str:
    """Render MeetingProtocolSchema JSON dict into readable Markdown summary."""
    lines: list[str] = []
    summary = protocol.get("executive_summary", "").strip()
    if summary:
        lines.extend(["## Резюме", "", summary, ""])

    key_facts = protocol.get("key_facts") or []
    if key_facts:
        cat_labels = {
            "deadline": "Срок",
            "commitment": "Обязательство",
            "constraint": "Ограничение",
            "metric": "Цифра",
        }
        lines.extend(["## Ключевые факты, сроки и ограничения", ""])
        for item in key_facts:
            if not isinstance(item, dict) or not item.get("fact"):
                continue
            label = cat_labels.get(str(item.get("category") or ""), "Факт")
            status_tag = " *(ориентир)*" if item.get("status") == "tentative" else ""
            lines.append(f"- **{label}**{status_tag}: {str(item['fact']).strip()}")
        lines.append("")

    chapters = protocol.get("chapters") or []
    if chapters:
        lines.extend(["## Главы встречи", ""])
        for idx, ch in enumerate(chapters, start=1):
            if not isinstance(ch, dict) or not ch.get("title"):
                continue
            ts_start = format_timestamp_ms(int(ch.get("start_ms") or 0))
            ts_end = format_timestamp_ms(int(ch.get("end_ms") or 0))
            lines.append(f"### {ch.get('chapter_index', idx)}. {ch['title']} ({ts_start}–{ts_end})")
            if ch.get("summary"):
                lines.append(str(ch["summary"]).strip())
            ents = [str(e).strip() for e in (ch.get("entities") or []) if str(e).strip()]
            if ents:
                lines.append(f"- **Сущности:** {', '.join(ents)}")
            lines.append("")

    topics = protocol.get("topics") or []
    if topics:
        lines.extend(["## Обсуждённые темы", ""])
        for t in topics:
            lines.append(f"### {t.get('topic', '')}")
            lines.append(t.get("summary", ""))
            lines.append("")

    decisions = protocol.get("decisions") or []
    if decisions:
        lines.extend(["## Принятые решения", ""])
        for d in decisions:
            lines.append(f"- {d}")
        lines.append("")

    questions = protocol.get("open_questions") or []
    if questions:
        lines.extend(["## Открытые вопросы", ""])
        for q in questions:
            lines.append(f"- {q}")
        lines.append("")

    return "\n".join(lines).strip()
