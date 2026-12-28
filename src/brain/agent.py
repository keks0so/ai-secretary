from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from audio.hardware import BaseHardware
from audio.playback import AudioPlayback
from brain.fast_router import FastRouteMatch, FastRouter, format_duration_ru
from brain.llm_client import LlamaServerClient, LlamaServerError
from brain.prompts import build_interactive_system_prompt
from brain.reply_templates import render_template_reply
from brain.semantic_router import (
    SemanticToolFilter,
    build_structured_routing_schema,
    format_candidate_tools_hint,
)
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
    selected_tools: list[str] = field(default_factory=list)
    llm_calls: int = 0
    used_template_reply: bool = False


class VoiceAgentLoop:
    """3-tier interactive brain:

    1. FastRouter (regex, < 1 ms, 0 LLM calls)
    2. SemanticToolFilter on e5-small (0 extra RAM, filters 9+ tools to top-K)
    3. Qwen3-4B via llama-server with strict GBNF json_schema routing + template TTS
       replies that skip the 2nd LLM pass for deterministic actions.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        llm_client: LlamaServerClient,
        timer_manager: TimerManager,
        hardware: BaseHardware,
        playback: AudioPlayback | None = None,
        fast_router: FastRouter | None = None,
        semantic_filter: SemanticToolFilter | None = None,
        tool_executors: dict[str, ToolExecutor] | None = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.timer_manager = timer_manager
        self.hardware = hardware
        self.playback = playback
        self.fast_router = fast_router or FastRouter()
        self.semantic_filter = semantic_filter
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

        # Tier 1: Zero-LLM Fast Intent Router
        fast_match = self.fast_router.route(cleaned)
        if fast_match is not None:
            reply_text, silent = await self._execute_fast_route(fast_match)
            return AgentReply(
                text=reply_text,
                handled_by="fast_router",
                silent=silent,
                latency_sec=time.perf_counter() - t0,
                intent=fast_match.intent,
                llm_calls=0,
                used_template_reply=True,
            )

        # Tier 2: Semantic Tool Filter (reuses already-loaded e5-small embedder)
        selected_names: list[str]
        if self.semantic_filter is not None:
            candidates = self.semantic_filter.select_tools(
                cleaned,
                allowed_tools=set(self._tool_executors.keys()),
            )
            selected_names = [c.name for c in candidates]
        else:
            selected_names = [
                t["function"]["name"]
                for t in TOOLS_SCHEMA
                if t["function"]["name"] in self._tool_executors
            ]

        system_prompt = build_interactive_system_prompt(
            timezone=self.config.app.timezone,
            offline_mode=self.hardware.is_offline_mode(),
        )
        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *self._history[-self._max_history_messages :],
            {"role": "user", "content": cleaned},
        ]

        # Tier 3: Local Qwen3-4B (Structured Output or Native Tool Calling)
        try:
            if self.config.models.llm.routing_mode == "structured_output":
                final_text, silent, llm_calls, used_tmpl = await self._run_structured_output_loop(
                    base_messages,
                    selected_tools=selected_names,
                )
            else:
                final_text, silent, llm_calls, used_tmpl = await self._run_native_tools_loop(
                    base_messages,
                    selected_tools=selected_names,
                )
        except LlamaServerError as exc:
            logger.warning("Local LLM unavailable: %s", exc)
            return AgentReply(
                text="Локальная языковая модель сейчас недоступна. Проверьте запуск llama-server.",
                handled_by="error",
                silent=False,
                latency_sec=time.perf_counter() - t0,
                selected_tools=selected_names,
            )

        self._history.append({"role": "user", "content": cleaned})
        self._history.append({"role": "assistant", "content": final_text or "Готово."})
        if len(self._history) > self._max_history_messages:
            self._history = self._history[-self._max_history_messages :]

        return AgentReply(
            text=final_text,
            handled_by="llm",
            silent=silent,
            latency_sec=time.perf_counter() - t0,
            selected_tools=selected_names,
            llm_calls=llm_calls,
            used_template_reply=used_tmpl,
        )

    async def _run_structured_output_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        selected_tools: list[str],
    ) -> tuple[str, bool, int, bool]:
        """Single-pass GBNF json_schema routing + optional template reply (skips 2nd LLM pass)."""
        if not selected_tools:
            # Pure general-knowledge / conversational turn: 0 tool schema overhead
            resp = await self.llm_client.chat_completion(
                messages,
                tools=None,
                enable_thinking=self.config.models.llm.interactive_thinking,
                temperature=0.2,
                max_tokens=512,
            )
            text = resp.content or "Готово."
            return text, not bool(text), 1, False

        route_schema = build_structured_routing_schema(selected_tools)
        tools_hint = format_candidate_tools_hint(selected_tools)
        route_messages = [dict(m) for m in messages]
        route_messages[0] = {
            "role": "system",
            "content": (
                f"{messages[0]['content']}\n\n"
                "Ответь строго JSON-объектом по заданной схеме: выбери `action=\"tool_call\"` "
                "с одним из доступных инструментов ниже, либо `action=\"direct_reply\"`.\n"
                f"Доступные инструменты:\n{tools_hint}"
            ),
        }

        resp = await self.llm_client.chat_completion(
            route_messages,
            tools=None,
            enable_thinking=self.config.models.llm.interactive_thinking,
            temperature=0.1,
            max_tokens=512,
            response_format={"type": "json_schema", "json_schema": route_schema},
        )
        llm_calls = 1

        # Graceful fallback if backend/mock returned OpenAI-style tool_calls
        if resp.tool_calls:
            tc = resp.tool_calls[0]
            return await self._execute_and_finalize_single_tool(
                messages,
                tool_name=tc.name,
                arguments=tc.arguments,
                llm_calls=llm_calls,
            )

        parsed = self._parse_structured_route(resp.content)
        if parsed is None:
            text = resp.content or "Готово."
            return text, not bool(text), llm_calls, False

        if parsed.get("action") == "direct_reply":
            text = str(parsed.get("reply") or "").strip() or "Готово."
            return text, False, llm_calls, False

        if parsed.get("action") == "tool_call":
            tool_name = str(parsed.get("tool_name") or "")
            raw_args = parsed.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else {}
            return await self._execute_and_finalize_single_tool(
                messages,
                tool_name=tool_name,
                arguments=args,
                llm_calls=llm_calls,
            )

        text = resp.content or "Готово."
        return text, not bool(text), llm_calls, False

    async def _execute_and_finalize_single_tool(
        self,
        messages: list[dict[str, Any]],
        *,
        tool_name: str,
        arguments: dict[str, Any],
        llm_calls: int,
    ) -> tuple[str, bool, int, bool]:
        tool_output = await self._dispatch_tool(tool_name, arguments)

        if self.config.models.llm.use_template_replies:
            tmpl = render_template_reply(
                tool_name,
                arguments,
                tool_output,
                timezone=self.config.app.timezone,
            )
            if tmpl is not None:
                text, silent = tmpl
                return text, silent, llm_calls, True

        # Tool requires natural language synthesis (search_memory, web_search, list_calendar...)
        synth_messages = [
            *messages,
            {
                "role": "assistant",
                "content": json.dumps(
                    {"action": "tool_call", "tool_name": tool_name, "arguments": arguments},
                    ensure_ascii=False,
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Результат инструмента `{tool_name}`: "
                    f"{json.dumps(tool_output, ensure_ascii=False)}\n"
                    "Сформулируй краткий естественный ответ голосом на русском (1–3 предложения)."
                ),
            },
        ]
        final_resp = await self.llm_client.chat_completion(
            synth_messages,
            tools=None,
            enable_thinking=self.config.models.llm.interactive_thinking,
            temperature=0.2,
            max_tokens=512,
        )
        text = final_resp.content or "Готово."
        return text, not bool(text), llm_calls + 1, False

    @staticmethod
    def _parse_structured_route(content: str) -> dict[str, Any] | None:
        raw = content.strip()
        if not raw:
            return None
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None

    async def _run_native_tools_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        selected_tools: list[str],
    ) -> tuple[str, bool, int, bool]:
        if selected_tools:
            selected_set = set(selected_tools)
            filtered_schemas = [
                t for t in TOOLS_SCHEMA if t["function"]["name"] in selected_set
            ]
        else:
            filtered_schemas = list(TOOLS_SCHEMA)

        llm_calls = 0
        max_iters = self.config.models.llm.max_tool_iterations
        for _ in range(max_iters):
            resp = await self.llm_client.chat_completion(
                messages,
                tools=filtered_schemas,
                enable_thinking=self.config.models.llm.interactive_thinking,
                temperature=0.2,
                max_tokens=512,
            )
            llm_calls += 1
            if not resp.tool_calls:
                text = resp.content or "Готово."
                return text, not bool(text), llm_calls, False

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
            last_output: tuple[str, dict[str, Any], dict[str, Any]] | None = None
            for tc in resp.tool_calls:
                tool_output = await self._dispatch_tool(tc.name, tc.arguments)
                last_output = (tc.name, tc.arguments, tool_output)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    }
                )

            if (
                self.config.models.llm.use_template_replies
                and len(resp.tool_calls) == 1
                and last_output is not None
            ):
                tmpl = render_template_reply(
                    last_output[0],
                    last_output[1],
                    last_output[2],
                    timezone=self.config.app.timezone,
                )
                if tmpl is not None:
                    return tmpl[0], tmpl[1], llm_calls, True

        final_resp = await self.llm_client.chat_completion(
            messages,
            tools=None,
            enable_thinking=self.config.models.llm.interactive_thinking,
            temperature=0.2,
            max_tokens=512,
        )
        llm_calls += 1
        text = final_resp.content or "Готово."
        return text, not bool(text), llm_calls, False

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
