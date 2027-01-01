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
from brain.prompts import (
    build_interactive_system_prompt,
    build_static_system_prompt,
    build_turn_context_prefix,
)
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
    handled_by: str  # "fast_router" | "llm" | "wake_name" | "error"
    silent: bool = False
    latency_sec: float = 0.0
    intent: str | None = None
    selected_tools: list[str] = field(default_factory=list)
    llm_calls: int = 0
    used_template_reply: bool = False


class VoiceAgentLoop:
    """Clean LLM-first interactive brain:

    1. Minimal FastRouter (pure hardware reflexes: stop/pause/volume/timer/offline/record)
    2. Stable KV-cached full tool schema when registered tools <= `semantic_filter_min_tools`
       (or pure E5 SemanticToolFilter for large 20+ tool registries)
    3. Qwen3-4B via llama-server with strict GBNF json_schema (`needs_reasoning: bool`)
       so the LLM itself decides whether a fast template suffices or 2nd-pass reasoning is needed.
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
        self._offline_checker: Callable[[], bool] | None = None

    def register_tool(self, name: str, executor: ToolExecutor) -> None:
        self._tool_executors[name] = executor

    def clear_history(self) -> None:
        self._history.clear()

    def _is_offline_active(self) -> bool:
        if self._offline_checker is not None:
            return bool(self._offline_checker())
        return self.hardware.is_offline_mode()

    def _all_registered_tool_names(self) -> list[str]:
        return [
            t["function"]["name"]
            for t in TOOLS_SCHEMA
            if t["function"]["name"] in self._tool_executors
        ]

    async def handle_utterance(self, text: str) -> AgentReply:
        t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return AgentReply(text="", handled_by="fast_router", silent=True, latency_sec=0.0)

        # Tier 1: Deterministic hardware reflexes (0 LLM calls)
        fast_match = self.fast_router.route(cleaned)
        if fast_match is not None:
            reply_text, silent = await self._execute_fast_route(fast_match)
            if reply_text:
                self._history.append({"role": "user", "content": cleaned})
                self._history.append({"role": "assistant", "content": reply_text})
                if len(self._history) > self._max_history_messages:
                    self._history = self._history[-self._max_history_messages :]
            return AgentReply(
                text=reply_text,
                handled_by="fast_router",
                silent=silent,
                latency_sec=time.perf_counter() - t0,
                intent=fast_match.intent,
                llm_calls=0,
                used_template_reply=True,
            )

        # Tier 2: Full stable tool set for KV-cache reuse when <= semantic_filter_min_tools,
        # or SemanticToolFilter automatically when tool registry grows large (20+ tools).
        all_tools = self._all_registered_tool_names()
        use_semantic_filter = (
            self.semantic_filter is not None
            and len(all_tools) > self.config.models.llm.semantic_filter_min_tools
        )
        if use_semantic_filter:
            assert self.semantic_filter is not None
            candidates = self.semantic_filter.select_tools(
                cleaned,
                allowed_tools=set(all_tools),
            )
            selected_names = [c.name for c in candidates]
        else:
            selected_names = all_tools

        # Tier 3: Local Qwen3-4B (Structured Output or Native Tool Calling)
        try:
            if self.config.models.llm.routing_mode == "structured_output":
                final_text, silent, llm_calls, used_tmpl = await self._run_structured_output_loop(
                    user_text=cleaned,
                    selected_tools=selected_names,
                )
            else:
                system_prompt = build_interactive_system_prompt(
                    timezone=self.config.app.timezone,
                    offline_mode=self._is_offline_active(),
                    assistant_name=self.config.models.wakeword.assistant_name,
                )
                native_messages: list[dict[str, Any]] = [
                    {"role": "system", "content": system_prompt},
                    *self._history[-self._max_history_messages :],
                    {"role": "user", "content": cleaned},
                ]
                final_text, silent, llm_calls, used_tmpl = await self._run_native_tools_loop(
                    native_messages,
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
        *,
        user_text: str,
        selected_tools: list[str],
    ) -> tuple[str, bool, int, bool]:
        """Single-pass GBNF json_schema routing with byte-stable KV-cached system prompt."""
        static_sys = build_static_system_prompt(
            assistant_name=self.config.models.wakeword.assistant_name,
        )
        turn_ctx = build_turn_context_prefix(
            timezone=self.config.app.timezone,
            offline_mode=self._is_offline_active(),
        )
        user_with_ctx = f"{turn_ctx}\n{user_text}"

        if not selected_tools:
            messages = [
                {"role": "system", "content": static_sys},
                *self._history[-self._max_history_messages :],
                {"role": "user", "content": user_with_ctx},
            ]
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
        # Keep system message 100% static byte-for-byte so llama-server reuses its KV cache!
        route_system = (
            f"{static_sys}\n\n"
            "Ответь строго JSON-объектом по заданной схеме: выбери `action=\"tool_call\"` "
            "с одним из доступных инструментов ниже (и укажи `needs_reasoning`), "
            "либо `action=\"direct_reply\"`.\n"
            f"Доступные инструменты:\n{tools_hint}"
        )
        route_messages: list[dict[str, Any]] = [
            {"role": "system", "content": route_system},
            *self._history[-self._max_history_messages :],
            {"role": "user", "content": user_with_ctx},
        ]

        resp = await self.llm_client.chat_completion(
            route_messages,
            tools=None,
            enable_thinking=self.config.models.llm.interactive_thinking,
            temperature=0.1,
            max_tokens=512,
            response_format={"type": "json_schema", "json_schema": route_schema},
            lora_scale=self.config.models.llm.lora_routing_scale,
        )
        llm_calls = 1

        # Graceful fallback if backend/mock returned OpenAI-style tool_calls
        if resp.tool_calls:
            tc = resp.tool_calls[0]
            return await self._execute_and_finalize_single_tool(
                route_messages,
                tool_name=tc.name,
                arguments=tc.arguments,
                needs_reasoning=False,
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
            needs_reasoning = bool(parsed.get("needs_reasoning", False))
            return await self._execute_and_finalize_single_tool(
                route_messages,
                tool_name=tool_name,
                arguments=args,
                needs_reasoning=needs_reasoning,
                llm_calls=llm_calls,
            )

        text = resp.content or "Готово."
        return text, not bool(text), llm_calls, False

    async def _execute_and_finalize_single_tool(
        self,
        route_messages: list[dict[str, Any]],
        *,
        tool_name: str,
        arguments: dict[str, Any],
        needs_reasoning: bool,
        llm_calls: int,
    ) -> tuple[str, bool, int, bool]:
        tool_output = await self._dispatch_tool(tool_name, arguments)

        if self.config.models.llm.use_template_replies:
            tmpl = render_template_reply(
                tool_name,
                arguments,
                tool_output,
                timezone=self.config.app.timezone,
                needs_reasoning=needs_reasoning,
            )
            if tmpl is not None:
                text, silent = tmpl
                return text, silent, llm_calls, True

        # 2nd pass shares the exact same `route_messages` prefix -> full KV-cache hit!
        formatted_output = self._format_tool_output_for_synthesis(tool_name, tool_output)
        synth_messages = [
            *route_messages,
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "action": "tool_call",
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "needs_reasoning": needs_reasoning,
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Результат инструмента `{tool_name}`:\n{formatted_output}\n\n"
                    "Опирайся СТРОГО на эти данные и точные даты (не выдумывай факты и сроки). "
                    "Ответь непосредственно на вопрос пользователя (если просил совет — дай "
                    "конкретную рекомендацию, а не просто повторяй сводку). "
                    "Если ниже есть прямые фрагменты расшифровки по конкретному вопросу "
                    "пользователя — ОБЯЗАТЕЛЬНО отвечай по ним! "
                    "При расхождении между кратким пересказом главы и прямой репликой спикера "
                    "доверяй прямой реплике. Если в реплике спикер приводит цифры со словами "
                    "«допустим / например / фантазирую», прямо скажи, что это был условный "
                    "пример, а не утверждённая сумма или обязательство. "
                    "Если в найденных данных НЕТ прямого подтверждения события, поездки, цены "
                    "или факта из вопроса пользователя — НЕ подтверждай предположение из вопроса "
                    "и честно скажи, что в записях об этом не говорилось. "
                    "Для общего вопроса о встрече опирайся на ключевые факты, решения и задачи: "
                    "называй реальные сроки, обязательства сторон, ограничения/лимиты, условия "
                    "и цифры (не выдавай ориентиры `tentative` за твёрдые обязательства). "
                    "Если есть запланированная встреча в календаре, назови её точную дату и время. "
                    "Сформулируй естественный голосовой ответ на русском (2–5 ёмких предложений), "
                    "без JSON и markdown."
                ),
            },
        ]
        synth_lora_scale = (
            self.config.models.llm.lora_synthesis_scale
            if tool_name == "search_memory"
            else self.config.models.llm.lora_routing_scale
        )
        final_resp = await self.llm_client.chat_completion(
            synth_messages,
            tools=None,
            enable_thinking=self.config.models.llm.interactive_thinking,
            temperature=0.2,
            max_tokens=512,
            lora_scale=synth_lora_scale,
        )
        text = final_resp.content or "Готово."
        return text, not bool(text), llm_calls + 1, False

    @staticmethod
    def _format_tool_output_for_synthesis(tool_name: str, tool_output: dict[str, Any]) -> str:
        """Render search_memory as compact plain text (no UUIDs/JSON escaping) to halve tokens."""
        if (
            tool_name != "search_memory"
            or not isinstance(tool_output, dict)
            or not tool_output.get("ok")
        ):
            return json.dumps(tool_output, ensure_ascii=False)

        lines: list[str] = []
        if tool_output.get("low_confidence"):
            lines.append(
                "ВНИМАНИЕ: совпадения в памяти слабые. Если прямого ответа на вопрос "
                "пользователя в фрагментах ниже нет — честно скажи, что в записях этого не было."
            )

        type_labels = {
            "meeting_segment": "прямая реплика",
            "meeting_chapter": "пересказ главы",
            "meeting_facts": "ключевые факты",
            "meeting_summary": "протокол",
            "note": "заметка",
            "action_item": "задача",
            "calendar_event": "календарь",
        }

        results = tool_output.get("results") or []
        if results:
            lines.append("Найденные фрагменты:")
            for idx, r in enumerate(results, start=1):
                st = str(r.get("source_type") or "")
                label = type_labels.get(st, st)
                meta = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
                date_str = str(meta.get("date") or "").strip()
                header = f"[{idx}] ({label}" + (f", {date_str}" if date_str else "") + ")"
                content = str(r.get("content") or "").strip()
                lines.append(f"{header}\n{content}")

        meetings = tool_output.get("latest_recorded_meetings") or []
        if meetings:
            for m in meetings:
                tag = (
                    "Последняя записанная встреча"
                    if m.get("is_latest_recorded")
                    else f"Предыдущая встреча #{m.get('rank')}"
                )
                dur = f", {m['duration_minutes']} мин." if m.get("duration_minutes") else ""
                lines.append(f"{tag}: «{m.get('title', '')}» ({m.get('started_at', '')}{dur})")
                if m.get("key_facts"):
                    lines.append("Ключевые факты:")
                    for f in m["key_facts"]:
                        st = f.get("status", "confirmed")
                        lines.append(f"- [{st}] {f.get('fact', '')}")
                if m.get("executive_summary"):
                    lines.append(f"Резюме: {m['executive_summary']}")
                if m.get("decisions"):
                    lines.append("Решения: " + "; ".join(str(d) for d in m["decisions"]))
                if m.get("action_items"):
                    ais = []
                    for ai in m["action_items"]:
                        due = f" (до {ai['due_date']})" if ai.get("due_date") else ""
                        who = f" [{ai['assignee']}]" if ai.get("assignee") else ""
                        ais.append(f"{ai.get('title', '')}{who}{due}")
                    lines.append("Задачи: " + "; ".join(ais))
                if m.get("fact_highlights"):
                    lines.append("Выдержки с конкретикой:")
                    for fh in m["fact_highlights"]:
                        lines.append(f"- {fh.get('excerpt', '')}")
                if m.get("transcript_excerpt"):
                    lines.append(f"Фрагмент расшифровки:\n{m['transcript_excerpt']}")
                if m.get("summary_md"):
                    lines.append(f"Сводка:\n{m['summary_md']}")

        if tool_output.get("latest_notes"):
            lines.append("Последние заметки:")
            for n in tool_output["latest_notes"]:
                lines.append(
                    f"- «{n.get('title', '')}» ({n.get('created_at', '')}): {n.get('content', '')}"
                )

        if tool_output.get("latest_action_items"):
            lines.append("Открытые задачи:")
            for ai in tool_output["latest_action_items"]:
                due = f" (до {ai['due_date']})" if ai.get("due_date") else ""
                lines.append(f"- {ai.get('title', '')}{due}")

        if tool_output.get("scheduled_calendar_events"):
            lines.append("Запланированные события в календаре:")
            for ev in tool_output["scheduled_calendar_events"]:
                ev_dur = ev.get("duration_minutes", 60)
                lines.append(
                    f"- {ev.get('summary', '')} — {ev.get('start_iso', '')} ({ev_dur} мин.)"
                )

        return "\n".join(lines) if lines else json.dumps(tool_output, ensure_ascii=False)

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
            out = (
                await res
                if (asyncio.iscoroutine(res) or isinstance(res, Awaitable))
                else res
            )
            # Keep local AudioPlayback volume synchronized with control_media changes
            if name == "control_media" and isinstance(out, dict) and out.get("ok"):
                if self.playback is not None and out.get("volume_percent") is not None:
                    self.playback.set_volume(float(out["volume_percent"]) / 100.0)
                elif (
                    self.playback is not None
                    and arguments.get("action") == "status"
                    and "local_volume_percent" not in out
                ):
                    out["local_volume_percent"] = int(round(self.playback.volume * 100))
            return out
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
            return f"Громкость {pct}%.", False

        if match.intent == "adjust_volume":
            delta = int(match.params.get("delta", 0))
            new_pct = None
            if self.playback is not None:
                new_pct = max(0, min(100, int(round(self.playback.volume * 100)) + delta))
                self.playback.set_volume(new_pct / 100.0)
            if "control_media" in self._tool_executors:
                media_act = "volume_down" if delta < 0 else "volume_up"
                res = await self._dispatch_tool("control_media", {"action": media_act})
                if res.get("ok") and res.get("volume_percent") is not None:
                    new_pct = int(res["volume_percent"])
            msg = f"Громкость {new_pct}%." if new_pct is not None else "Громкость изменена."
            return msg, False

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
