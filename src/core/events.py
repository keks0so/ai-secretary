from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

EventHandler = Callable[[Any], Awaitable[None] | None]


@dataclass(slots=True)
class BaseEvent:
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class StateChangedEvent(BaseEvent):
    previous: str = ""
    current: str = ""
    reason: str = ""


@dataclass(slots=True)
class WakeWordDetectedEvent(BaseEvent):
    keyword: str = ""
    score: float = 0.0
    source: str = "wakeword"  # "wakeword" | "push_to_talk"


@dataclass(slots=True)
class TranscriptReadyEvent(BaseEvent):
    text: str = ""
    elapsed_sec: float = 0.0
    engine: str = ""


@dataclass(slots=True)
class AssistantResponseEvent(BaseEvent):
    text: str = ""
    handled_by: str = ""  # "fast_router" | "llm"
    silent: bool = False
    latency_sec: float = 0.0


@dataclass(slots=True)
class TimerFiredEvent(BaseEvent):
    timer_id: str = ""
    label: str = ""


@dataclass(slots=True)
class MeetingStartedEvent(BaseEvent):
    meeting_id: str = ""
    title: str = ""
    audio_mode: str = "single"


@dataclass(slots=True)
class MeetingSegmentEvent(BaseEvent):
    meeting_id: str = ""
    segment_id: int = 0
    seq_num: int = 0
    speaker_key: str = ""
    display_name: str = ""
    channel: str = "room"
    start_ms: int = 0
    end_ms: int = 0
    text: str = ""


@dataclass(slots=True)
class MeetingStoppedEvent(BaseEvent):
    meeting_id: str = ""
    duration_sec: int = 0
    status: str = "summarizing"


@dataclass(slots=True)
class MeetingReadyEvent(BaseEvent):
    meeting_id: str = ""
    title: str = ""
    status: str = "ready"
    action_items_count: int = 0


class EventBus:
    """Simple in-process asyncio pub/sub bus for decoupled module communication."""

    def __init__(self) -> None:
        self._subscribers: dict[type[Any], list[EventHandler]] = defaultdict(list)

    def subscribe(self, event_type: type[Any], handler: EventHandler) -> None:
        if handler not in self._subscribers[event_type]:
            self._subscribers[event_type].append(handler)

    def unsubscribe(self, event_type: type[Any], handler: EventHandler) -> None:
        handlers = self._subscribers.get(event_type)
        if handlers and handler in handlers:
            handlers.remove(handler)

    async def publish(self, event: Any) -> None:
        handlers = list(self._subscribers.get(type(event), ()))
        for handler in handlers:
            try:
                res = handler(event)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    await res
            except Exception:
                logger.exception("Error in event handler %s for %s", handler, type(event).__name__)
