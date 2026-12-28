from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from core.events import EventBus, TimerFiredEvent
from storage.db import Database


@dataclass(slots=True)
class TimerRecord:
    id: str
    label: str
    trigger_at: str
    kind: str
    status: str


class TimerManager:
    """Local SQLite-backed timer & reminder manager with background asyncio watcher."""

    def __init__(
        self,
        db: Database,
        event_bus: EventBus | None = None,
        *,
        poll_interval_sec: float = 0.2,
        timezone: str = "Europe/Moscow",
    ) -> None:
        self.db = db
        self.event_bus = event_bus
        self.poll_interval_sec = poll_interval_sec
        self.timezone = timezone
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def set_timer(
        self,
        *,
        duration_seconds: int | None = None,
        trigger_at_iso: str | None = None,
        label: str = "Таймер",
        kind: str = "timer",
    ) -> TimerRecord:
        if duration_seconds is None and not trigger_at_iso:
            raise ValueError("Either duration_seconds or trigger_at_iso must be provided.")

        if duration_seconds is not None:
            if duration_seconds <= 0:
                raise ValueError("duration_seconds must be positive.")
            trigger_dt = datetime.now(UTC) + timedelta(seconds=int(duration_seconds))
            trigger_iso = trigger_dt.isoformat()
        else:
            assert trigger_at_iso is not None
            parsed = datetime.fromisoformat(trigger_at_iso.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=ZoneInfo(self.timezone))
            trigger_iso = parsed.astimezone(UTC).isoformat()

        timer_id = str(uuid.uuid4())
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO timers (id, label, trigger_at, kind, status)
                VALUES (?, ?, ?, ?, 'active')
                """,
                (timer_id, label, trigger_iso, kind),
            )
        return TimerRecord(
            id=timer_id,
            label=label,
            trigger_at=trigger_iso,
            kind=kind,
            status="active",
        )

    def list_active(self) -> list[TimerRecord]:
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, label, trigger_at, kind, status
                FROM timers
                WHERE status = 'active'
                ORDER BY trigger_at ASC
                """
            ).fetchall()
        return [
            TimerRecord(
                id=r["id"],
                label=r["label"],
                trigger_at=r["trigger_at"],
                kind=r["kind"],
                status=r["status"],
            )
            for r in rows
        ]

    def cancel_all(self, label_filter: str | None = None) -> int:
        with self.db.connection() as conn:
            if label_filter:
                cur = conn.execute(
                    """
                    UPDATE timers SET status = 'cancelled'
                    WHERE status = 'active' AND lower(label) LIKE ?
                    """,
                    (f"%{label_filter.lower()}%",),
                )
            else:
                cur = conn.execute(
                    "UPDATE timers SET status = 'cancelled' WHERE status = 'active'"
                )
            return int(cur.rowcount)

    async def check_due_timers(self, now: datetime | None = None) -> list[TimerRecord]:
        """Mark due active timers as fired and publish TimerFiredEvent."""
        now_utc = (now or datetime.now(UTC)).astimezone(UTC)
        fired: list[TimerRecord] = []

        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, label, trigger_at, kind, status FROM timers WHERE status = 'active'"
            ).fetchall()
            due_ids: list[str] = []
            for r in rows:
                trig = datetime.fromisoformat(r["trigger_at"])
                if trig.tzinfo is None:
                    trig = trig.replace(tzinfo=UTC)
                if trig <= now_utc:
                    due_ids.append(r["id"])
                    fired.append(
                        TimerRecord(
                            id=r["id"],
                            label=r["label"],
                            trigger_at=r["trigger_at"],
                            kind=r["kind"],
                            status="fired",
                        )
                    )
            if due_ids:
                placeholders = ",".join("?" for _ in due_ids)
                conn.execute(
                    f"UPDATE timers SET status = 'fired' WHERE id IN ({placeholders})",
                    due_ids,
                )

        if self.event_bus is not None:
            for item in fired:
                await self.event_bus.publish(TimerFiredEvent(timer_id=item.id, label=item.label))

        return fired

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._watch_loop(), name="timer-watcher")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            await self.check_due_timers()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_sec)
            except TimeoutError:
                continue
