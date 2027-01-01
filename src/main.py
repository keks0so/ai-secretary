from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import time
from pathlib import Path

import numpy as np

from audio.capture import AudioCapture, AudioFrame
from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.agent import AgentReply, VoiceAgentLoop
from brain.llm_client import LlamaServerClient
from brain.meeting_processor import MeetingPostProcessor
from brain.rag import HybridRagStore, create_embedder
from brain.reranker import create_reranker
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
from voice.barge_in import BargeInDecision, SemanticBargeInDetector
from voice.diarization.base import BaseDiarizer
from voice.meeting_pipeline import MeetingSessionManager
from voice.stt.base import BaseTranscriber
from voice.tts.base import BaseTts
from voice.tts.piper import create_tts
from voice.vad import BaseVad, EndpointStatus, SileroVad, SpeechEndpointDetector
from voice.wakeword import (
    BaseWakeWordDetector,
    OpenWakeWordDetector,
    extract_wake_name_command,
)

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
        self._custom_wakeword_injected = wakeword is not None
        self.wakeword = wakeword or OpenWakeWordDetector(
            model_path=config.models.wakeword.model_path,
            threshold=config.models.wakeword.threshold,
        )
        self._wakeword_engine: str = config.models.wakeword.engine
        self._assistant_name: str = config.models.wakeword.assistant_name
        self._wakeword_aliases: list[str] = list(config.models.wakeword.aliases)
        saved_wake = self.repo.get_setting("wakeword_settings")
        if isinstance(saved_wake, dict) and not self._custom_wakeword_injected:
            if saved_wake.get("engine") in {"name_gate", "openwakeword", "push_to_talk"}:
                self._wakeword_engine = str(saved_wake["engine"])
                self.config.models.wakeword.engine = self._wakeword_engine  # type: ignore[assignment]
            if str(saved_wake.get("assistant_name") or "").strip():
                self._assistant_name = str(saved_wake["assistant_name"]).strip()
                self.config.models.wakeword.assistant_name = self._assistant_name
            if isinstance(saved_wake.get("aliases"), list):
                self._wakeword_aliases = [
                    str(a).strip() for a in saved_wake["aliases"] if str(a).strip()
                ]
                self.config.models.wakeword.aliases = list(self._wakeword_aliases)

        self.vad = vad or SileroVad()
        self.endpoint_detector = SpeechEndpointDetector(
            self.vad,
            sample_rate=config.audio.sample_rate,
            frame_ms=config.audio.frame_ms,
            silence_ms=config.audio.vad_silence_ms,
            no_speech_timeout_ms=8000,
        )
        self._ambient_endpoint_detector = SpeechEndpointDetector(
            self.vad,
            sample_rate=config.audio.sample_rate,
            frame_ms=config.audio.frame_ms,
            speech_threshold=0.55,
            silence_ms=config.audio.vad_silence_ms,
            no_speech_timeout_ms=30000,
            max_utterance_ms=15000,
        )
        self._armed_until: float = 0.0
        self._ignore_mic_until: float = 0.0
        self._pending_bare_wake_ack: bool = False
        self._listening_entered_ts: float = 0.0
        self.barge_in: SemanticBargeInDetector | None = None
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
            reranker = create_reranker(config.models.reranker)
            if reranker is not None:
                self.model_manager.set_reranker(reranker)
            self.rag_store = HybridRagStore(
                self.db,
                embedder=embedder,
                embedding_dim=config.models.embeddings.dim,
                reranker=reranker,
                rerank_candidates_k=config.models.reranker.candidates_k,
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
        self.barge_in = SemanticBargeInDetector(self.rag_store.embedder)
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
        self._stt_glossary_sig: tuple[int, str] | None = None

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

    def set_wakeword_settings(
        self,
        *,
        engine: str | None = None,
        assistant_name: str | None = None,
        aliases: list[str] | None = None,
    ) -> dict[str, object]:
        """Update assistant wake-name / activation mode live and persist in SQLite."""
        if engine in {"name_gate", "openwakeword", "push_to_talk"}:
            self._wakeword_engine = engine
            self.config.models.wakeword.engine = engine  # type: ignore[assignment]
        if assistant_name is not None and assistant_name.strip():
            self._assistant_name = assistant_name.strip()
            self.config.models.wakeword.assistant_name = self._assistant_name
            if aliases is None:
                base_alias = self._assistant_name.lower()
                if base_alias not in {a.lower() for a in self._wakeword_aliases}:
                    self._wakeword_aliases = [base_alias]
                    self.config.models.wakeword.aliases = list(self._wakeword_aliases)
        if aliases is not None:
            self._wakeword_aliases = [a.strip() for a in aliases if a.strip()]
            self.config.models.wakeword.aliases = list(self._wakeword_aliases)
        self._armed_until = 0.0
        self._ambient_endpoint_detector.reset()
        payload: dict[str, object] = {
            "engine": self._wakeword_engine,
            "assistant_name": self._assistant_name,
            "aliases": list(self._wakeword_aliases),
        }
        self.repo.set_setting("wakeword_settings", payload)
        return payload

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

            # Mode A: Push-to-Talk only (ignore ambient mic completely)
            if not self._custom_wakeword_injected and self._wakeword_engine == "push_to_talk":
                return None

            # Mode B: Russian Name-Gate ("Виктор, ...") via Silero VAD + fast TinyASR STT
            if not self._custom_wakeword_injected and self._wakeword_engine == "name_gate":
                if state == DeviceState.SPEAKING or time.monotonic() < self._ignore_mic_until:
                    return None
                status, utterance = self._ambient_endpoint_detector.process_frame(frame.samples)
                if status == EndpointStatus.SPEECH_ENDED and utterance is not None:
                    return await self._handle_ambient_utterance(
                        utterance, sample_rate=frame.sample_rate
                    )
                return None

            # Mode C: Legacy OpenWakeWord ONNX (or injected test detector)
            if time.monotonic() < self._ignore_mic_until:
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
            if status == EndpointStatus.IN_SPEECH:
                self._pending_bare_wake_ack = False
                return None
            if (
                status == EndpointStatus.WAITING_FOR_SPEECH
                and self._pending_bare_wake_ack
                and (time.monotonic() - self._listening_entered_ts) >= 1.3
            ):
                # User paused silently after bare "Виктор" expecting an acknowledgement
                self._pending_bare_wake_ack = False
                self.endpoint_detector.reset()
                await self._return_to_idle(reason="bare_wake_ack")
                await self._speak("Да, слушаю?")
                self._armed_until = (
                    time.monotonic() + self.config.models.wakeword.armed_window_sec
                )
                return AgentReply(
                    text="Да, слушаю?",
                    handled_by="wake_name",
                    silent=False,
                    intent="wake_ack",
                )
            if status == EndpointStatus.NO_SPEECH_TIMEOUT:
                self._pending_bare_wake_ack = False
                await self._return_to_idle(reason="listening_timeout")
                return None
            if status == EndpointStatus.SPEECH_ENDED and utterance is not None:
                self._pending_bare_wake_ack = False
                return await self.process_utterance_audio(utterance, sample_rate=frame.sample_rate)

        return None

    def _get_configured_stt(self):
        """Return STT engine with wake-name, stop words, and SQLite glossary biasing synced."""
        stt = self.model_manager.get_stt()
        glossary = self.repo.list_glossary_terms()
        sig = (len(glossary), glossary[-1].canonical if glossary else "")
        if sig != self._stt_glossary_sig:
            terms = [
                self._assistant_name,
                *self._wakeword_aliases,
                "стоп",
                "хватит",
                "замолчи",
                *(t.canonical for t in glossary),
            ]
            stt.set_context(title=self._assistant_name, terms=terms)
            self._stt_glossary_sig = sig
        return stt

    async def _handle_ambient_utterance(
        self,
        utterance: np.ndarray,
        *,
        sample_rate: int = 16000,
    ) -> AgentReply | None:
        """Transcribe ambient speech silently and act ONLY if addressed to `assistant_name`."""
        if len(utterance) < int(sample_rate * 0.25):
            return None

        stt = self._get_configured_stt()
        transcription = await asyncio.to_thread(
            stt.transcribe_array,
            utterance,
            sample_rate,
            self.config.models.stt.language,
        )
        raw_text = transcription.text.strip()
        if not raw_text:
            return None

        now = time.monotonic()
        is_armed = now <= self._armed_until
        match = extract_wake_name_command(
            raw_text,
            assistant_name=self._assistant_name,
            aliases=self._wakeword_aliases,
        )

        if not is_armed and match is None:
            logger.info(
                "Ignored ambient speech (not addressed to %s): %r",
                self._assistant_name,
                raw_text[:80],
            )
            return None

        if match is not None and match.is_bare_call:
            logger.info(
                "Wake name called (%s); entering seamless LISTENING for continuation",
                self._assistant_name,
            )
            await self.event_bus.publish(
                WakeWordDetectedEvent(
                    keyword=self._assistant_name, score=1.0, source="name_gate"
                )
            )
            # Enter LISTENING silently without speaking over a user who just paused briefly
            self.endpoint_detector.reset()
            await self.playback.set_ducked(True)
            await self.state_machine.transition(DeviceState.LISTENING, reason="name_gate_bare")
            self.hardware.set_led_state(DeviceState.LISTENING.value)
            self._pending_bare_wake_ack = True
            self._listening_entered_ts = time.monotonic()
            return AgentReply(
                text="",
                handled_by="wake_name",
                silent=True,
                intent="wake_arm",
            )

        self._armed_until = 0.0
        command_text = match.command if match is not None else raw_text
        if match is not None:
            logger.info(
                "Wake name matched (%s): command=%r", self._assistant_name, command_text[:80]
            )
            await self.event_bus.publish(
                WakeWordDetectedEvent(
                    keyword=self._assistant_name, score=1.0, source="name_gate"
                )
            )

        await self.playback.set_ducked(True)
        await self.state_machine.transition(DeviceState.LISTENING, reason="name_gate")
        return await self._execute_transcribed_command(
            command_text,
            elapsed_sec=transcription.elapsed_sec,
            engine=transcription.engine,
        )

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

        stt = self._get_configured_stt()
        transcription = await asyncio.to_thread(
            stt.transcribe_array,
            utterance,
            sample_rate,
            self.config.models.stt.language,
        )
        raw_text = transcription.text.strip()
        match = extract_wake_name_command(
            raw_text,
            assistant_name=self._assistant_name,
            aliases=self._wakeword_aliases,
        )
        command_text = match.command if (match is not None and match.command) else raw_text
        return await self._execute_transcribed_command(
            command_text,
            elapsed_sec=transcription.elapsed_sec,
            engine=transcription.engine,
            already_thinking=True,
        )

    async def _execute_transcribed_command(
        self,
        command_text: str,
        *,
        elapsed_sec: float,
        engine: str,
        already_thinking: bool = False,
    ) -> AgentReply:
        if not already_thinking:
            await self.state_machine.transition(DeviceState.THINKING, reason="vad_endpoint")
            self.hardware.set_led_state(DeviceState.THINKING.value)

        await self.event_bus.publish(
            TranscriptReadyEvent(
                text=command_text,
                elapsed_sec=elapsed_sec,
                engine=engine,
            )
        )

        async with self.interactive_turn():
            reply = await self.agent.handle_utterance(command_text)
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

    def stop_speaking(self) -> None:
        """Immediately stop active TTS playback (UI button or barge-in)."""
        self.playback.stop()

    async def _watch_barge_in(
        self,
        spoken_text: str,
        play_task: asyncio.Task[None],
    ) -> BargeInDecision | None:
        """Listen concurrently during SPEAKING and abort playback on semantic stop or wake-name."""
        if self.barge_in is None or self.hardware.is_muted():
            return None

        sr = self.config.audio.sample_rate
        q = self.capture.subscribe()
        chunks: list[np.ndarray] = []
        buffered_samples = 0
        max_window_samples = int(sr * 1.6)
        check_interval_sec = 0.45
        start_ts = time.monotonic()
        last_check_ts = start_ts
        stt = self._get_configured_stt()

        try:
            while not play_task.done() and not self._stop_event.is_set():
                try:
                    frame = await asyncio.wait_for(q.get(), timeout=0.1)
                except TimeoutError:
                    continue

                if frame.channel != "room" or self.hardware.is_muted():
                    continue
                now = time.monotonic()
                # Skip initial 0.30s to avoid pre-speech residual / speaker ramp-up
                if (now - start_ts) < 0.30:
                    continue

                arr = np.asarray(frame.samples, dtype=np.float32).reshape(-1)
                if len(arr) == 0:
                    continue
                chunks.append(arr)
                buffered_samples += len(arr)
                while buffered_samples > max_window_samples and len(chunks) > 1:
                    dropped = chunks.pop(0)
                    buffered_samples -= len(dropped)

                if (now - last_check_ts) < check_interval_sec:
                    continue
                if buffered_samples < int(sr * 0.45):
                    continue
                last_check_ts = now

                window = np.concatenate(chunks)[-max_window_samples:]
                rms = float(np.sqrt(np.mean(window * window)))
                if rms < 0.012:
                    continue

                res = await asyncio.to_thread(
                    stt.transcribe_array,
                    window,
                    sr,
                    self.config.models.stt.language,
                )
                heard = res.text.strip()
                if not heard:
                    continue

                decision = self.barge_in.check_utterance(
                    heard,
                    spoken_text=spoken_text,
                    assistant_name=self._assistant_name,
                    aliases=self._wakeword_aliases,
                )
                if decision.should_stop:
                    logger.info(
                        "Voice barge-in triggered (%s, stop=%.3f non=%.3f): heard=%r residual=%r",
                        decision.reason,
                        decision.stop_score,
                        decision.non_stop_score,
                        heard,
                        decision.residual_text,
                    )
                    self.playback.stop()
                    return decision
        finally:
            self.capture.unsubscribe(q)
        return None

    async def _speak(self, text: str) -> None:
        await self.state_machine.transition(DeviceState.SPEAKING, reason="tts_response")
        self.hardware.set_led_state(DeviceState.SPEAKING.value)
        barge_decision: BargeInDecision | None = None
        try:
            audio = await asyncio.to_thread(self.tts.synthesize, text)
            if len(audio.samples) > 0:
                play_task = asyncio.create_task(
                    self.playback.play(audio.samples, audio.sample_rate),
                    name="tts-playback",
                )
                barge_task: asyncio.Task[BargeInDecision | None] | None = None
                if self.capture.is_running and not self.hardware.is_muted():
                    barge_task = asyncio.create_task(
                        self._watch_barge_in(text, play_task),
                        name="tts-barge-in",
                    )
                try:
                    await play_task
                finally:
                    if barge_task is not None:
                        if not barge_task.done():
                            barge_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            barge_decision = await barge_task
        except Exception:
            logger.exception("TTS synthesis/playback failed for text=%r", text[:120])
        finally:
            cooldown = (
                0.2
                if (barge_decision is not None and barge_decision.arm_listening)
                else self.config.models.wakeword.post_tts_cooldown_sec
            )
            self._ignore_mic_until = time.monotonic() + cooldown
            self._ambient_endpoint_detector.reset()
            if self.state_machine.state == DeviceState.SPEAKING:
                await self._return_to_idle(reason="playback_finished")

        # Handle barge-in follow-up cleanly AFTER returning to IDLE
        if barge_decision is not None and barge_decision.should_stop:
            if barge_decision.arm_listening:
                self._armed_until = time.monotonic() + self.config.models.wakeword.armed_window_sec
            elif barge_decision.followup_command:
                await self.playback.set_ducked(True)
                await self.state_machine.transition(DeviceState.LISTENING, reason="barge_in_cmd")
                await self._execute_transcribed_command(
                    barge_decision.followup_command,
                    elapsed_sec=0.0,
                    engine="barge_in",
                )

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
