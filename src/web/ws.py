from __future__ import annotations

import html
import logging
from dataclasses import asdict
from typing import Any

from fastapi import WebSocket

from core.events import (
    AssistantResponseEvent,
    EventBus,
    MeetingReadyEvent,
    MeetingSegmentEvent,
    MeetingStartedEvent,
    MeetingStoppedEvent,
    StateChangedEvent,
    TimerFiredEvent,
    TranscriptReadyEvent,
)
from voice.meeting_pipeline import format_timestamp_ms

logger = logging.getLogger(__name__)


class LiveConnectionManager:
    """Broadcasts live EventBus updates to JSON and HTMX WebSocket clients (/ws/live)."""

    def __init__(self, event_bus: EventBus) -> None:
        self.event_bus = event_bus
        self._json_clients: set[WebSocket] = set()
        self._htmx_clients: set[WebSocket] = set()
        self._subscribed = False

    def attach(self) -> None:
        if self._subscribed:
            return
        for ev_type in (
            StateChangedEvent,
            MeetingStartedEvent,
            MeetingSegmentEvent,
            MeetingStoppedEvent,
            MeetingReadyEvent,
            TranscriptReadyEvent,
            AssistantResponseEvent,
            TimerFiredEvent,
        ):
            self.event_bus.subscribe(ev_type, self.handle_event)
        self._subscribed = True

    async def connect(self, websocket: WebSocket, *, mode: str = "json") -> None:
        await websocket.accept()
        if mode == "htmx":
            self._htmx_clients.add(websocket)
        else:
            self._json_clients.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._json_clients.discard(websocket)
        self._htmx_clients.discard(websocket)

    async def handle_event(self, event: Any) -> None:
        if not self._json_clients and not self._htmx_clients:
            return

        payload = asdict(event)
        if "timestamp" in payload and hasattr(payload["timestamp"], "isoformat"):
            payload["timestamp"] = payload["timestamp"].isoformat()
        envelope = {"type": type(event).__name__, "payload": payload}

        if self._json_clients:
            dead_json: list[WebSocket] = []
            for ws in list(self._json_clients):
                try:
                    await ws.send_json(envelope)
                except Exception:
                    dead_json.append(ws)
            for ws in dead_json:
                self._json_clients.discard(ws)

        if self._htmx_clients:
            oob_html = self._render_htmx_oob(event)
            if oob_html:
                dead_htmx: list[WebSocket] = []
                for ws in list(self._htmx_clients):
                    try:
                        await ws.send_text(oob_html)
                    except Exception:
                        dead_htmx.append(ws)
                for ws in dead_htmx:
                    self._htmx_clients.discard(ws)

    @staticmethod
    def _render_htmx_oob(event: Any) -> str:
        if isinstance(event, StateChangedEvent):
            state = html.escape(event.current)
            return (
                f'<span id="device-state-badge" class="badge state-{state.lower()}" '
                f'hx-swap-oob="outerHTML">{state}</span>'
            )

        if isinstance(event, MeetingSegmentEvent):
            ts = html.escape(format_timestamp_ms(event.start_ms))
            speaker = html.escape(event.display_name)
            channel = html.escape(event.channel)
            text = html.escape(event.text)
            return (
                '<div id="live-transcript-empty" hx-swap-oob="delete"></div>'
                '<div id="live-transcript" hx-swap-oob="beforeend">'
                f'<div class="segment-row channel-{channel}">'
                f'<span class="ts">[{ts}]</span> '
                f'<strong class="speaker">{speaker}</strong> '
                f'<span class="channel-tag">{channel}</span>: {text}'
                "</div></div>"
            )

        if isinstance(event, MeetingStartedEvent):
            title = html.escape(event.title)
            return (
                '<div id="live-transcript" hx-swap-oob="innerHTML">'
                f'<p class="muted">Идёт запись: <strong>{title}</strong>…</p>'
                "</div>"
            )

        if isinstance(event, MeetingReadyEvent):
            mid = html.escape(event.meeting_id)
            title = html.escape(event.title)
            return (
                '<div id="live-transcript" hx-swap-oob="beforeend">'
                f'<p class="notice-ok">Протокол готов: '
                f'<a href="/meetings/{mid}">{title}</a></p>'
                "</div>"
            )

        if isinstance(event, TranscriptReadyEvent) and event.text:
            text = html.escape(event.text)
            engine = html.escape(event.engine or "stt")
            return (
                '<div id="live-transcript-empty" hx-swap-oob="delete"></div>'
                '<div id="live-transcript" hx-swap-oob="beforeend">'
                f'<div class="segment-row">'
                f"<strong>Вы ({engine}):</strong> {text}</div></div>"
            )

        if isinstance(event, AssistantResponseEvent) and event.text:
            text = html.escape(event.text)
            source = html.escape(event.handled_by)
            return (
                '<div id="live-transcript-empty" hx-swap-oob="delete"></div>'
                '<div id="live-transcript" hx-swap-oob="beforeend">'
                f'<div class="segment-row assistant-msg">'
                f"<strong>Ассистент ({source}):</strong> {text}</div></div>"
            )

        if isinstance(event, TimerFiredEvent):
            label = html.escape(event.label or "Таймер")
            return (
                '<div id="live-transcript-empty" hx-swap-oob="delete"></div>'
                '<div id="live-transcript" hx-swap-oob="beforeend">'
                f'<div class="segment-row">'
                f"<strong>Таймер сработал:</strong> {label}</div></div>"
            )

        return ""
