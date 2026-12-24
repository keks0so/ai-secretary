from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from audio.hardware import BaseHardware
from audio.playback import AudioPlayback
from brain.fast_router import FastRouteMatch, FastRouter, format_duration_ru
from brain.llm_client import LlamaServerClient, LlamaServerError
from brain.prompts import build_interactive_system_prompt
from brain.tool_schemas import TOOLS_SCHEMA
from config import AppConfig
from tools.timers import TimerManager

logger = logging.getLogger(__name__)

ToolExecutor = Callable[[dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]


@dataclass(slots=True)
class AgentReply:
    text: str
    handled_by: str  # "fast_router" | "llm" | "error"
    silent: bool = False
    latency_sec: float = 0.0
    intent: str | None = None


class VoiceAgentLoop:
    """Interactive agent loop: FastRouter first (< 400 ms), then Qwen3-4B via llama-server."""

    def __init__(
        self,
        config: AppConfig,
        *,
        llm_client: LlamaServerClient,
        timer_manager: TimerManager,
        hardware: BaseHardware,
        playback: AudioPlayback | None = None,
        fast_router: FastRouter | None = None,
        tool_executors: dict[str, ToolExecutor] | None = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.timer_manager = timer_manager
        self.hardware = hardware
        self.playback = playback
        self.fast_router = fast_router or FastRouter()
        self._tool_executors: dict[str, ToolExecutor] = {
            "manage_timer": self._tool_manage_timer,
            **(tool_executors or {}),
        }
        self._history: list[dict[str, Any]] = []
        self._max_history_messages = 10

    def register_tool(self, name: str, executor: ToolExecutor) -> None:
        self._tool_executors[name] = executor

    def clear_history(self) -> None:
        self._history.clear()

    async def handle_utterance(self, text: str) -> AgentReply:
        t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return AgentReply(text="", handled_by="fast_router", silent=True, latency_sec=0.0)

        # 1. Zero-LLM Fast Intent Router
        fast_match = self.fast_router.route(cleaned)
        if fast_match is not None:
            reply_text, silent = await self._execute_fast_route(fast_match)
            return AgentReply(
                text=reply_text,
                handled_by="fast_router",
                silent=silent,
                latency_sec=time.perf_counter() - t0,
                intent=fast_match.intent,
            )

        # 2. Local LLM Agent Loop (Qwen3-4B with enable_thinking=false)
        system_prompt = build_interactive_system_prompt(
            timezone=self.config.app.timezone,
            offline_mode=self.hardware.is_offline_mode(),
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *self._history[-self._max_history_messages :],
            {"role": "user", "content": cleaned},
        ]

        try:
            final_text = await self._run_llm_loop(messages)
        except LlamaServerError as exc:
            logger.warning("Local LLM unavailable: %s", exc)
            return AgentReply(
                text="Локальная языковая модель сейчас недоступна. Проверьте запуск llama-server.",
                handled_by="error",
                silent=False,
                latency_sec=time.perf_counter() - t0,
            )

        self._history.append({"role": "user", "content": cleaned})
        self._history.append({"role": "assistant", "content": final_text})
        if len(self._history) > self._max_history_messages:
            self._history = self._history[-self._max_history_messages :]

        return AgentReply(
            text=final_text,
            handled_by="llm",
            silent=not bool(final_text),
            latency_sec=time.perf_counter() - t0,
        )

    async def _run_llm_loop(self, messages: list[dict[str, Any]]) -> str:
        max_iters = self.config.models.llm.max_tool_iterations
        for _ in range(max_iters):
            resp = await self.llm_client.chat_completion(
                messages,
                tools=TOOLS_SCHEMA,
                enable_thinking=self.config.models.llm.interactive_thinking,
                temperature=0.2,
                max_tokens=512,
            )
            if not resp.tool_calls:
                return resp.content or "Готово."

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )
            for tc in resp.tool_calls:
                tool_output = await self._dispatch_tool(tc.name, tc.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    }
                )

        # Final synthesis turn without further tool calls
        final_resp = await self.llm_client.chat_completion(
            messages,
            tools=None,
            enable_thinking=self.config.models.llm.interactive_thinking,
            temperature=0.2,
            max_tokens=512,
        )
        return final_resp.content or "Готово."

    async def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        executor = self._tool_executors.get(name)
        if executor is None:
            return {
                "ok": False,
                "error": f"Инструмент '{name}' ещё не подключён в текущем спринте.",
            }
        try:
            res = executor(arguments)
            if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                return await res
            return res
        except Exception as exc:
            logger.exception("Tool %s failed", name)
            return {"ok": False, "error": str(exc)}

    async def _execute_fast_route(self, match: FastRouteMatch) -> tuple[str, bool]:
        if match.intent == "cancel":
            if self.playback is not None:
                self.playback.stop()
            return "", True

        if match.intent == "timer_set":
            dur = int(match.params["duration_seconds"])
            label = str(match.params.get("label") or f"Таймер на {format_duration_ru(dur)}")
            self.timer_manager.set_timer(duration_seconds=dur, label=label)
            return f"Поставил таймер на {format_duration_ru(dur)}.", False

        if match.intent == "timer_cancel":
            cancelled = self.timer_manager.cancel_all()
            if cancelled == 0:
                return "Активных таймеров нет.", False
            return f"Отменил активные таймеры ({cancelled}).", False

        if match.intent == "timer_list":
            active = self.timer_manager.list_active()
            if not active:
                return "Активных таймеров сейчас нет.", False
            labels = ", ".join(t.label for t in active[:3])
            return f"Активных таймеров: {len(active)}. {labels}.", False

        if match.intent == "current_time":
            tz = ZoneInfo(self.config.app.timezone)
            now = datetime.now(tz)
            return f"Сейчас {now.strftime('%H:%M')}.", False

        if match.intent == "set_volume":
            pct = int(match.params["volume_percent"])
            if self.playback is not None:
                self.playback.set_volume(pct / 100.0)
            if "control_media" in self._tool_executors:
                await self._dispatch_tool(
                    "control_media", {"action": "set_volume", "volume_percent": pct}
                )
            return "", True

        if match.intent == "media_pause":
            if "control_media" in self._tool_executors:
                await self._dispatch_tool("control_media", {"action": "pause"})
            return "", True

        if match.intent == "media_resume":
            if "control_media" in self._tool_executors:
                await self._dispatch_tool("control_media", {"action": "resume"})
            return "", True

        if match.intent == "offline_mode":
            enabled = bool(match.params["enabled"])
            if hasattr(self.hardware, "set_offline_mode"):
                await self.hardware.set_offline_mode(enabled)
            return ("Офлайн-режим включён." if enabled else "Офлайн-режим выключен."), False

        if match.intent in {"meeting_start", "meeting_stop"}:
            if match.intent == "meeting_start" and hasattr(self.hardware, "trigger_start_meeting"):
                await self.hardware.trigger_start_meeting()
                return "Запись встречи запрошена.", False
            if match.intent == "meeting_stop" and hasattr(self.hardware, "trigger_stop_meeting"):
                await self.hardware.trigger_stop_meeting()
                return "Остановка записи запрошена.", False

        return "", match.silent

    def _tool_manage_timer(self, args: dict[str, Any]) -> dict[str, Any]:
        action = args.get("action")
        if action == "set":
            rec = self.timer_manager.set_timer(
                duration_seconds=args.get("duration_seconds"),
                trigger_at_iso=args.get("trigger_at_iso"),
                label=str(args.get("label") or "Таймер"),
            )
            return {
                "ok": True,
                "timer_id": rec.id,
                "trigger_at": rec.trigger_at,
                "label": rec.label,
            }
        if action == "list":
            active = self.timer_manager.list_active()
            return {
                "ok": True,
                "timers": [
                    {"id": t.id, "label": t.label, "trigger_at": t.trigger_at} for t in active
                ],
            }
        if action == "cancel":
            count = self.timer_manager.cancel_all(label_filter=args.get("label"))
            return {"ok": True, "cancelled": count}
        return {"ok": False, "error": f"Unknown timer action: {action}"}
