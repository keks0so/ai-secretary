from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from audio.hardware import MockHardware
from core.privacy_gate import (
    OfflineModeBlockedError,
    PrivacyGate,
    PrivacyPolicyBlockedError,
    is_local_host,
)
from storage.db import Database
from storage.repositories import StorageRepository


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("assistant.local", True),
        ("192.168.1.42", True),
        ("10.0.0.5", True),
        ("172.16.10.2", True),
        ("html.duckduckgo.com", False),
        ("caldav.yandex.ru", False),
        ("8.8.8.8", False),
    ],
)
def test_is_local_host(host: str, expected: bool) -> None:
    assert is_local_host(host) is expected


@pytest.mark.asyncio
async def test_privacy_gate_allows_online_and_blocks_offline_with_audit(tmp_path: Path) -> None:
    db = Database(tmp_path / "privacy.db")
    db.init_schema()
    repo = StorageRepository(db)
    hw = MockHardware(offline=False)

    network_calls: list[str] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        network_calls.append(str(request.url))
        return httpx.Response(200, text="ok")

    gate = PrivacyGate(
        hardware=hw,
        repository=repo,
        blocked_hosts={"evil.example.com"},
        transport=httpx.MockTransport(_mock_transport),
    )

    # 1. Online mode: external request is allowed & logged
    resp = await gate.request(
        module="web_search",
        action="search_query",
        method="GET",
        url="https://html.duckduckgo.com/html/",
        payload_preview="курс доллара",
    )
    assert resp.status_code == 200
    assert len(network_calls) == 1

    # 2. Policy blocked host -> PrivacyPolicyBlockedError, no network hit
    with pytest.raises(PrivacyPolicyBlockedError):
        await gate.request(
            module="web_search",
            action="search_query",
            method="GET",
            url="https://evil.example.com/q",
        )
    assert len(network_calls) == 1

    # 3. Turn ON OFFLINE_MODE -> external host blocked, audit row recorded
    await hw.set_offline_mode(True)
    with pytest.raises(OfflineModeBlockedError):
        await gate.request(
            module="web_search",
            action="search_query",
            method="GET",
            url="https://html.duckduckgo.com/html/",
            payload_preview="погода в Москве",
        )
    assert len(network_calls) == 1  # Zero outbound traffic!

    # 4. Localhost / RFC1918 still allowed in OFFLINE_MODE (local Music Assistant / LAN SearXNG)
    local_resp = await gate.request(
        module="music_assistant",
        action="play_stream",
        method="POST",
        url="http://127.0.0.1:8095/api",
        json={"cmd": "play"},
    )
    assert local_resp.status_code == 200
    assert len(network_calls) == 2

    await gate.aclose()

    # Verify audit log contents
    all_rows = repo.list_privacy_audit()
    assert len(all_rows) == 4
    blocked_rows = repo.list_privacy_audit(decision="blocked_offline")
    assert len(blocked_rows) == 1
    assert blocked_rows[0].module == "web_search"
    assert blocked_rows[0].target_host == "html.duckduckgo.com"
    assert blocked_rows[0].payload_preview == "погода в Москве"
    assert blocked_rows[0].bytes_sent == 0


@pytest.mark.asyncio
async def test_privacy_gate_respects_db_offline_setting(tmp_path: Path) -> None:
    db = Database(tmp_path / "db_offline.db")
    db.init_schema()
    repo = StorageRepository(db)
    repo.set_setting("offline_mode", True)

    gate = PrivacyGate(
        hardware=MockHardware(offline=False),
        repository=repo,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
    )
    with pytest.raises(OfflineModeBlockedError):
        await gate.request(
            module="caldav",
            action="sync_events",
            method="REPORT",
            url="https://caldav.example.org/calendars/user/",
        )
    await gate.aclose()
    assert repo.list_privacy_audit(decision="blocked_offline")[0].module == "caldav"
