from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.fast_router import FastRouter, parse_russian_duration_seconds
from core.events import EventBus, TimerFiredEvent
from storage.db import Database
from tools.timers import TimerManager


@pytest.mark.parametrize(
    ("phrase", "expected_seconds"),
    [
        ("поставь таймер на 10 секунд", 10),
        ("поставь таймер на десять секунд", 10),
        ("засеки две минуты", 120),
        ("таймер на полминуты", 30),
        ("поставь таймер на 1 час 15 минут", 4500),
        ("поставь таймер на минуту", 60),
    ],
)
def test_parse_russian_durations(phrase: str, expected_seconds: int) -> None:
    assert parse_russian_duration_seconds(phrase) == expected_seconds


def test_fast_router_intents() -> None:
    router = FastRouter()

    m_timer = router.route("Поставь таймер на 10 секунд")
    assert m_timer is not None
    assert m_timer.intent == "timer_set"
    assert m_timer.params["duration_seconds"] == 10

    m_cancel = router.route("Отмени таймер")
    assert m_cancel is not None and m_cancel.intent == "timer_cancel"

    m_time = router.route("Сколько времени?")
    assert m_time is not None and m_time.intent == "current_time"

    m_vol = router.route("Громкость 45%")
    assert m_vol is not None and m_vol.intent == "set_volume"
    assert m_vol.params["volume_percent"] == 45
    assert m_vol.silent is False

    m_vol_word = router.route("громкость на тридцать процентов")
    assert m_vol_word is not None and m_vol_word.intent == "set_volume"
    assert m_vol_word.params["volume_percent"] == 30

    m_offline = router.route("Включи офлайн режим")
    assert m_offline is not None and m_offline.intent == "offline_mode"
    assert m_offline.params["enabled"] is True

    m_stop = router.route("Стоп")
    assert m_stop is not None and m_stop.intent == "cancel" and m_stop.silent is True

    # Complex questions must fall through to Qwen3 LLM
    assert router.route("О чём мы договорились с Иваном на прошлой встрече?") is None


@pytest.mark.asyncio
async def test_timer_manager_lifecycle_and_event_firing(tmp_path: Path) -> None:
    db = Database(tmp_path / "timers.db")
    db.init_schema()
    bus = EventBus()
    fired_events: list[TimerFiredEvent] = []
    bus.subscribe(TimerFiredEvent, lambda e: fired_events.append(e))

    tm = TimerManager(db, event_bus=bus)
    rec = tm.set_timer(duration_seconds=10, label="Чай")
    assert len(tm.list_active()) == 1

    # Not due yet
    assert await tm.check_due_timers(now=datetime.now(UTC)) == []

    # Advance clock by 15s -> timer fires
    due = await tm.check_due_timers(now=datetime.now(UTC) + timedelta(seconds=15))
    assert len(due) == 1
    assert due[0].id == rec.id
    assert len(fired_events) == 1
    assert fired_events[0].label == "Чай"
    assert tm.list_active() == []

    # Create and cancel
    tm.set_timer(duration_seconds=60, label="Созвон")
    assert tm.cancel_all() == 1
    assert tm.list_active() == []
