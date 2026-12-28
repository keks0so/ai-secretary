from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
from pathlib import Path

import numpy as np

from audio.capture import AudioCapture, AudioFrame
from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.agent import AgentReply, VoiceAgentLoop
from brain.llm_client import LlamaServerClient
from brain.meeting_processor import MeetingPostProcessor
from brain.rag import HybridRagStore, create_embedder
from brain.semantic_router import SemanticToolFilter
from config import AppConfig, load_config
from core.events import (
    AssistantResponseEvent,
    EventBus,
    TimerFiredEvent,
    TranscriptReadyEvent,
    WakeWordDetectedEvent,
)
from core.model_manager import ModelManager
from core.privacy_gate import PrivacyGate
from core.state_machine import DeviceState, StateMachine
from storage.db import Database
from storage.repositories import MeetingRecord, StorageRepository
from tools.registry import ToolRegistry
from tools.timers import TimerManager
from voice.diarization.base import BaseDiarizer
from voice.meeting_pipeline import MeetingSessionManager
from voice.stt.base import BaseTranscriber
from voice.tts.base import BaseTts
from voice.tts.piper import create_tts
from voice.vad import BaseVad, EndpointStatus, SileroVad, SpeechEndpointDetector
from voice.wakeword import BaseWakeWordDetector, OpenWakeWordDetector

logger = logging.getLogger(__name__)


class VoiceAssistantOrchestrator:
    """End-to-end voice assistant and meeting station orchestrator."""

    def __init__(
        self,
        config: AppConfig,
        *,
        db: Database | None = None,
        event_bus: EventBus | None = None,
        hardware: MockHardware | None = None,
        capture: AudioCapture | None = None,
        playback: AudioPlayback | None = None,
        wakeword: BaseWakeWordDetector | None = None,
        vad: BaseVad | None = None,
        stt: BaseTranscriber | None = None,
        diarizer: BaseDiarizer | None = None,
        tts: BaseTts | None = None,
        llm_client: LlamaServerClient | None = None,
        rag_store: HybridRagStore | None = None,
        privacy_gate: PrivacyGate | None = None,
    ) -> None:
        self.config = config
        self.event_bus = event_bus or EventBus()
        self.state_machine = StateMachine(event_bus=self.event_bus)
        self.db = db or Database(config.db_path)
        self.db.init_schema()
        self.repo = StorageRepository(self.db)
        if hardware is not None:
            self.hardware = hardware
        else:
            persisted_offline = bool(self.repo.get_setting("offline_mode", False))
            self.hardware = MockHardware(offline=persisted_offline)

        self.model_manager = ModelManager(config)
        if stt is not None:
            self.model_manager.set_stt(stt)
        if diarizer is not None:
            self.model_manager.set_diarizer(diarizer)

        self.capture = capture or AudioCapture(config.audio)
        self.playback = playback or AudioPlayback(config.audio)
        self.wakeword = wakeword or OpenWakeWordDetector(
            model_path=config.models.wakeword.model_path,
            threshold=config.models.wakeword.threshold,
        )
        self.vad = vad or SileroVad()
        self.endpoint_detector = SpeechEndpointDetector(
            self.vad,
            sample_rate=config.audio.sample_rate,
            frame_ms=config.audio.frame_ms,
            silence_ms=config.audio.vad_silence_ms,
        )
        self.tts = tts or create_tts(config.models.tts)
        self.timer_manager = TimerManager(
            self.db,
            event_bus=self.event_bus,
            timezone=config.app.timezone,
        )
        self.llm_client = llm_client or LlamaServerClient(config.models.llm)

        if rag_store is not None:
            self.rag_store = rag_store
        else:
            embedder = create_embedder(
                config.models.embeddings.model_path,
                dim=config.models.embeddings.dim,
                query_prefix=config.models.embeddings.query_prefix,
                passage_prefix=config.models.embeddings.passage_prefix,
            )
            self.rag_store = HybridRagStore(
                self.db,
                embedder=embedder,
                embedding_dim=config.models.embeddings.dim,
            )

        self.privacy_gate = privacy_gate or PrivacyGate(
            hardware=self.hardware,
            repository=self.repo,
        )

        self.post_process_queue: asyncio.Queue[str] = asyncio.Queue()
        self._interactive_idle = asyncio.Event()
        self._interactive_idle.set()
        self._active_interactive_turns = 0
        self._enqueued_recovery_ids: set[str] = set()

        self.meeting_manager = MeetingSessionManager(
            config,
            repository=self.repo,
            state_machine=self.state_machine,
            model_manager=self.model_manager,
            event_bus=self.event_bus,
            diarizer=diarizer,
            post_process_queue=self.post_process_queue,
        )
        self.meeting_processor = MeetingPostProcessor(
            config,
            repository=self.repo,
            llm_client=self.llm_client,
            rag_store=self.rag_store,
            event_bus=self.event_bus,
            interactive_idle=self._interactive_idle,
        )

        self.semantic_filter = SemanticToolFilter(
            self.rag_store.embedder,
            top_k=config.models.llm.semantic_tool_top_k,
            threshold=config.models.llm.semantic_tool_threshold,
        )
        self.agent = VoiceAgentLoop(
            config,
            llm_client=self.llm_client,
            timer_manager=self.timer_manager,
            hardware=self.hardware,
            playback=self.playback,
            semantic_filter=self.semantic_filter,
        )
        self.agent._offline_checker = self.privacy_gate.is_offline_active
        self.tool_registry = ToolRegistry(
            config,
            repository=self.repo,
            rag_store=self.rag_store,
            privacy_gate=self.privacy_gate,
            meeting_executor=self._tool_manage_meeting,
        )
        self.tool_registry.register_all(self.agent)

        # Wire live audio ducking to Music Assistant when playback uses default callback
        if self.playback._ducking_callback is None:
            self.playback._ducking_callback = self.tool_registry.media_tool.apply_ducking

        self.model_manager.set_vad(self.vad)
        self.model_manager.set_wakeword(self.wakeword)
        self.model_manager.set_tts(self.tts)
        self.model_manager.set_embedder(self.rag_store.embedder)

        self._stop_event = asyncio.Event()
        self._audio_queue: asyncio.Queue[AudioFrame] | None = None
        self._post_worker_task: asyncio.Task[None] | None = None

        self.hardware.on_action(self._on_hardware_action)
        self.event_bus.subscribe(TimerFiredEvent, self._on_timer_fired)

    async def _on_hardware_action(self, action: str) -> None:
        if action == "push_to_talk":
            await self.trigger_listening(source="push_to_talk")
        elif action == "start_meeting":
            await self.start_meeting()
        elif action == "stop_meeting":
            await self.stop_meeting()
        elif action == "offline_on":
            self.repo.set_setting("offline_mode", True)
        elif action == "offline_off":
            self.repo.set_setting("offline_mode", False)

    async def _tool_manage_meeting(self, args: dict) -> dict:
        action = args.get("action")
        if action == "start":
            rec = await self.start_meeting(title=args.get("title"))
            return {"ok": True, "meeting_id": rec.id, "title": rec.title, "status": rec.status}
        if action == "stop":
            rec = await self.stop_meeting()
            if rec is None:
                return {"ok": False, "error": "Запись встречи не активна."}
            return {"ok": True, "meeting_id": rec.id, "status": rec.status}
        if action == "status":
            active = self.meeting_manager.active_meeting
            return {
                "ok": True,
                "recording": active is not None,
                "meeting_id": active.id if active else None,
                "title": active.title if active else None,
            }
        return {"ok": False, "error": f"Unknown meeting action: {action}"}

    async def start_meeting(
        self,
        *,
        title: str | None = None,
        audio_mode: str | None = None,
    ) -> MeetingRecord:
        rec = await self.meeting_manager.start_meeting(title=title, audio_mode=audio_mode)
        self.hardware.set_led_state(DeviceState.MEETING_RECORDING.value)
        return rec

    async def stop_meeting(self) -> MeetingRecord | None:
        rec = await self.meeting_manager.stop_meeting()
        self.hardware.set_led_state(self.state_machine.state.value)
        return rec

    async def _on_timer_fired(self, event: TimerFiredEvent) -> None:
        logger.info("Timer fired: %s (%s)", event.label, event.timer_id)
        if self.state_machine.state == DeviceState.IDLE:
            await self._speak(f"Время вышло! {event.label}.")

    async def trigger_listening(self, *, source: str = "push_to_talk", keyword: str = "") -> None:
        """Transition into LISTENING (supports barge-in from SPEAKING)."""
        if self.hardware.is_muted():
            return
        if self.state_machine.state == DeviceState.SPEAKING:
            self.playback.stop()
        if self.state_machine.state in {DeviceState.IDLE, DeviceState.SPEAKING}:
            self.endpoint_detector.reset()
            await self.playback.set_ducked(True)
            await self.state_machine.transition(DeviceState.LISTENING, reason=source)
            self.hardware.set_led_state(DeviceState.LISTENING.value)
            await self.event_bus.publish(
                WakeWordDetectedEvent(keyword=keyword or source, score=1.0, source=source)
            )

    async def process_audio_frame(self, frame: AudioFrame) -> AgentReply | None:
        """Process a single incoming 16 kHz audio frame for either Meeting or Voice mode."""
        state = self.state_machine.state

        # In MEETING_RECORDING, route both room & remote channels to MeetingSessionManager
        # and disable automatic wake word per SPEC Section 2.2.
        if state == DeviceState.MEETING_RECORDING:
            if not self.hardware.is_muted():
                await self.meeting_manager.feed_frame(frame)
            return None

        if frame.channel != "room" or self.hardware.is_muted():
            return None

        if state in {DeviceState.IDLE, DeviceState.SPEAKING}:
            if not self.state_machine.allows_auto_wakeword():
                return None
            hit = self.wakeword.process_frame(frame.samples)
            if hit is not None:
                logger.info("Wake word detected: %s (score=%.2f)", hit.keyword, hit.score)
                if state == DeviceState.SPEAKING:
                    self.playback.stop()
                self.endpoint_detector.reset()
                await self.playback.set_ducked(True)
                await self.state_machine.transition(DeviceState.LISTENING, reason="wakeword")
                self.hardware.set_led_state(DeviceState.LISTENING.value)
                await self.event_bus.publish(
                    WakeWordDetectedEvent(keyword=hit.keyword, score=hit.score, source="wakeword")
                )
            return None

        if state == DeviceState.LISTENING:
            status, utterance = self.endpoint_detector.process_frame(frame.samples)
            if status == EndpointStatus.NO_SPEECH_TIMEOUT:
                await self._return_to_idle(reason="listening_timeout")
                return None
            if status == EndpointStatus.SPEECH_ENDED and utterance is not None:
                return await self.process_utterance_audio(utterance, sample_rate=frame.sample_rate)

        return None

    @contextlib.asynccontextmanager
    async def interactive_turn(self):
        """Give interactive voice/web turns priority over background Map-Reduce blocks."""
        self._active_interactive_turns += 1
        self._interactive_idle.clear()
        try:
            yield
        finally:
            self._active_interactive_turns = max(0, self._active_interactive_turns - 1)
            if self._active_interactive_turns == 0:
                self._interactive_idle.set()

    async def process_utterance_audio(
        self,
        utterance: np.ndarray,
        *,
        sample_rate: int = 16000,
    ) -> AgentReply:
        """Transcribe captured speech, route via FastRouter/LLM, and play TTS response."""
        await self.state_machine.transition(DeviceState.THINKING, reason="vad_endpoint")
        self.hardware.set_led_state(DeviceState.THINKING.value)

        stt = self.model_manager.get_stt()
        transcription = await asyncio.to_thread(
            stt.transcribe_array,
            utterance,
            sample_rate,
            self.config.models.stt.language,
        )
        await self.event_bus.publish(
            TranscriptReadyEvent(
                text=transcription.text,
                elapsed_sec=transcription.elapsed_sec,
                engine=transcription.engine,
            )
        )

        async with self.interactive_turn():
            reply = await self.agent.handle_utterance(transcription.text)
        await self.event_bus.publish(
            AssistantResponseEvent(
                text=reply.text,
                handled_by=reply.handled_by,
                silent=reply.silent,
                latency_sec=reply.latency_sec,
            )
        )

        if reply.silent or not reply.text:
            await self._return_to_idle(reason="silent_action")
        else:
            await self._speak(reply.text)

        return reply

    async def _speak(self, text: str) -> None:
        await self.state_machine.transition(DeviceState.SPEAKING, reason="tts_response")
        self.hardware.set_led_state(DeviceState.SPEAKING.value)
        try:
            audio = await asyncio.to_thread(self.tts.synthesize, text)
            if len(audio.samples) > 0:
                await self.playback.play(audio.samples, audio.sample_rate)
        except Exception:
            logger.exception("TTS synthesis/playback failed for text=%r", text[:120])
        finally:
            if self.state_machine.state == DeviceState.SPEAKING:
                await self._return_to_idle(reason="playback_finished")

    async def _return_to_idle(self, *, reason: str) -> None:
        await self.state_machine.transition(DeviceState.IDLE, reason=reason)
        self.hardware.set_led_state(DeviceState.IDLE.value)
        await self.playback.set_ducked(False)

    def start_background_workers(self) -> None:
        self.timer_manager.start()
        if self._post_worker_task is None or self._post_worker_task.done():
            self._post_worker_task = asyncio.create_task(
                self.meeting_processor.run_worker(self.post_process_queue, self._stop_event),
                name="meeting-post-processor",
            )
        # Auto-recover interrupted 'summarizing' meetings that already have transcribed segments
        for m in self.repo.list_meetings(limit=20):
            if (
                m.status == "summarizing"
                and m.id not in self._enqueued_recovery_ids
                and self.repo.list_segments(m.id)
            ):
                self._enqueued_recovery_ids.add(m.id)
                self.post_process_queue.put_nowait(m.id)
                logger.info("Re-enqueued interrupted meeting for post-processing: %s", m.id)

    async def stop_background_workers(self) -> None:
        self._stop_event.set()
        if self._post_worker_task is not None:
            self._post_worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._post_worker_task
            self._post_worker_task = None
        await self.timer_manager.stop()
        await self.llm_client.aclose()
        await self.privacy_gate.aclose()

    async def run_voice_loop(self, *, start_audio: bool = True) -> None:
        """Run the continuous async microphone voice loop until stop() is called."""
        self._stop_event.clear()
        self.start_background_workers()
        self._audio_queue = self.capture.subscribe()

        if start_audio:
            self.capture.start(loop=asyncio.get_running_loop())

        logger.info("Voice loop started (state=%s)", self.state_machine.state.value)
        try:
            while not self._stop_event.is_set():
                try:
                    frame = await asyncio.wait_for(self._audio_queue.get(), timeout=0.2)
                except TimeoutError:
                    continue
                try:
                    await self.process_audio_frame(frame)
                except Exception:
                    logger.exception("Unhandled error in voice loop frame processing")
                    if self.state_machine.state != DeviceState.IDLE:
                        await self._return_to_idle(reason="voice_loop_error_recovery")
        finally:
            if start_audio:
                self.capture.stop()
            if self._audio_queue is not None:
                self.capture.unsubscribe(self._audio_queue)
                self._audio_queue = None
            await self.stop_background_workers()

    def stop(self) -> None:
        self._stop_event.set()
        self.playback.stop()


async def _run_text_repl(orchestrator: VoiceAssistantOrchestrator) -> None:
    """Interactive text REPL for testing FastRouter + Qwen3-4B + Timers without a mic."""
    orchestrator.start_background_workers()
    print("PrivateDeskAI text mode (Ctrl+D or 'exit' to quit).")
    try:
        while True:
            try:
                line = await asyncio.to_thread(input, "you> ")
            except EOFError:
                break
            text = line.strip()
            if not text or text.lower() in {"exit", "quit"}:
                if text.lower() in {"exit", "quit"}:
                    break
                continue
            reply = await orchestrator.agent.handle_utterance(text)
            tag = f"{reply.handled_by}, {reply.latency_sec * 1000:.0f} ms"
            print(f"assistant [{tag}]> {reply.text or '(silent)'}")
    finally:
        await orchestrator.stop_background_workers()


async def _run_web_server(orchestrator: VoiceAssistantOrchestrator) -> None:
    import uvicorn

    from web.api import create_app

    app = create_app(orchestrator)
    uv_cfg = uvicorn.Config(
        app,
        host=orchestrator.config.web.host,
        port=orchestrator.config.web.port,
        log_level="info",
    )
    server = uvicorn.Server(uv_cfg)
    await server.serve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PrivateDeskAI local voice assistant.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml.")
    parser.add_argument(
        "--text-mode",
        action="store_true",
        help="Run interactive text REPL instead of microphone capture.",
    )
    parser.add_argument(
        "--web-only",
        action="store_true",
        help="Run only the local FastAPI + HTMX Web UI (no microphone capture).",
    )
    parser.add_argument(
        "--with-web",
        action="store_true",
        help="Run both the microphone voice loop and the local Web UI.",
    )
    parser.add_argument(
        "--check-health",
        action="store_true",
        help="Check SQLite, sqlite-vec, llama-server health, and RAM usage, then exit.",
    )
    return parser.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    orchestrator = VoiceAssistantOrchestrator(cfg)

    if args.check_health:
        llm_ok = await orchestrator.llm_client.health()
        await orchestrator.llm_client.aclose()
        print(f"SQLite vec_version : {orchestrator.db.get_vec_version()}")
        status = "OK" if llm_ok else "UNAVAILABLE"
        print(f"llama-server health: {status} ({cfg.models.llm.base_url})")
        print(f"ModelManager       : {orchestrator.model_manager.status_summary()}")
        return 0

    if args.text_mode:
        await _run_text_repl(orchestrator)
        return 0

    if args.web_only:
        orchestrator.start_background_workers()
        try:
            await _run_web_server(orchestrator)
        finally:
            await orchestrator.stop_background_workers()
        return 0

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, orchestrator.stop)

    if args.with_web:
        await asyncio.gather(
            orchestrator.run_voice_loop(start_audio=True),
            _run_web_server(orchestrator),
        )
    else:
        await orchestrator.run_voice_loop(start_audio=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
