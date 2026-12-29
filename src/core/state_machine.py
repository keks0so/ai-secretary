from __future__ import annotations

import asyncio
from enum import StrEnum

from core.events import EventBus, StateChangedEvent


class DeviceState(StrEnum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    MEETING_RECORDING = "MEETING_RECORDING"
    MEETING_PROCESSING = "MEETING_PROCESSING"


ALLOWED_TRANSITIONS: dict[DeviceState, frozenset[DeviceState]] = {
    DeviceState.IDLE: frozenset(
        {DeviceState.LISTENING, DeviceState.SPEAKING, DeviceState.MEETING_RECORDING}
    ),
    DeviceState.LISTENING: frozenset({DeviceState.THINKING, DeviceState.IDLE}),
    DeviceState.THINKING: frozenset({DeviceState.SPEAKING, DeviceState.IDLE}),
    DeviceState.SPEAKING: frozenset({DeviceState.IDLE, DeviceState.LISTENING}),
    DeviceState.MEETING_RECORDING: frozenset({DeviceState.MEETING_PROCESSING, DeviceState.IDLE}),
    DeviceState.MEETING_PROCESSING: frozenset({DeviceState.IDLE}),
}


class InvalidStateTransitionError(RuntimeError):
    """Raised when attempting an illegal DeviceState transition."""


class StateMachine:
    """Device finite state machine enforcing concurrency and priority rules."""

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._state = DeviceState.IDLE
        self._lock = asyncio.Lock()
        self._event_bus = event_bus

    @property
    def state(self) -> DeviceState:
        return self._state

    def allows_auto_wakeword(self) -> bool:
        """Auto wake word is disabled during MEETING_RECORDING to avoid interrupting talks."""
        return self._state in {DeviceState.IDLE, DeviceState.SPEAKING}

    async def transition(self, target: DeviceState, reason: str = "") -> DeviceState:
        async with self._lock:
            if target == self._state:
                return self._state
            allowed = ALLOWED_TRANSITIONS.get(self._state, frozenset())
            if target not in allowed:
                raise InvalidStateTransitionError(
                    f"Cannot transition from {self._state.value} to {target.value}"
                )
            previous = self._state
            self._state = target

        if self._event_bus is not None:
            await self._event_bus.publish(
                StateChangedEvent(
                    previous=previous.value,
                    current=target.value,
                    reason=reason,
                )
            )
        return target
