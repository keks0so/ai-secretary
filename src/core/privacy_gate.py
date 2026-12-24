from __future__ import annotations

import ipaddress
import logging
from typing import Any
from urllib.parse import urlparse

import httpx

from audio.hardware import BaseHardware
from storage.repositories import StorageRepository

logger = logging.getLogger(__name__)


class PrivacyGateError(RuntimeError):
    """Base error for outbound network policy violations."""


class OfflineModeBlockedError(PrivacyGateError):
    """Raised when OFFLINE_MODE blocks a non-local outbound request."""


class PrivacyPolicyBlockedError(PrivacyGateError):
    """Raised when a target host is blocked by explicit policy."""


def is_local_host(hostname: str) -> bool:
    """Return True for loopback, .local mDNS, and RFC1918/link-local addresses."""
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def _estimate_bytes_sent(
    *,
    content: bytes | str | None = None,
    data: Any = None,
    json_payload: Any = None,
) -> int:
    if isinstance(content, bytes):
        return len(content)
    if isinstance(content, str):
        return len(content.encode("utf-8"))
    if json_payload is not None:
        import json

        return len(json.dumps(json_payload, ensure_ascii=False).encode("utf-8"))
    if isinstance(data, bytes):
        return len(data)
    if isinstance(data, str):
        return len(data.encode("utf-8"))
    if isinstance(data, dict):
        return sum(len(str(k)) + len(str(v)) for k, v in data.items())
    return 0


class PrivacyGate:
    """Single mandatory outbound HTTP gateway with OFFLINE_MODE enforcement & audit log.

    Per SPEC Section 6.1, external integrations (web_search, caldav, music_assistant)
    must never instantiate their own httpx.AsyncClient directly.
    """

    def __init__(
        self,
        *,
        hardware: BaseHardware,
        repository: StorageRepository,
        blocked_hosts: set[str] | None = None,
        timeout_sec: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.hardware = hardware
        self.repo = repository
        self.blocked_hosts = {h.lower() for h in (blocked_hosts or set())}
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_sec, connect=5.0),
            follow_redirects=True,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def is_offline_active(self) -> bool:
        """Offline if either hardware toggle OR persisted DB setting is enabled."""
        if self.hardware.is_offline_mode():
            return True
        return bool(self.repo.get_setting("offline_mode", False))

    async def request(
        self,
        module: str,
        action: str,
        method: str,
        url: str,
        *,
        payload_preview: str | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        content: bytes | str | None = None,
        data: Any = None,
        json: Any = None,
        auth: tuple[str, str] | None = None,
    ) -> httpx.Response:
        parsed = urlparse(url)
        target_host = (parsed.hostname or "").lower()
        if not target_host:
            raise PrivacyPolicyBlockedError(f"Invalid URL without hostname: {url}")

        preview = payload_preview
        if preview is None:
            preview = f"{method.upper()} {parsed.path or '/'}"

        if target_host in self.blocked_hosts:
            self.repo.record_privacy_audit(
                module=module,
                action=action,
                target_host=target_host,
                decision="blocked_policy",
                payload_preview=preview,
                bytes_sent=0,
            )
            raise PrivacyPolicyBlockedError(f"Host '{target_host}' is blocked by policy.")

        if self.is_offline_active() and not is_local_host(target_host):
            self.repo.record_privacy_audit(
                module=module,
                action=action,
                target_host=target_host,
                decision="blocked_offline",
                payload_preview=preview,
                bytes_sent=0,
            )
            logger.info(
                "PrivacyGate blocked %s.%s -> %s (OFFLINE_MODE)",
                module,
                action,
                target_host,
            )
            raise OfflineModeBlockedError(
                f"OFFLINE_MODE active: outbound request to '{target_host}' blocked."
            )

        bytes_sent = _estimate_bytes_sent(content=content, data=data, json_payload=json)
        response = await self._client.request(
            method=method.upper(),
            url=url,
            params=params,
            headers=headers,
            content=content,
            data=data,
            json=json,
            auth=auth,
        )
        self.repo.record_privacy_audit(
            module=module,
            action=action,
            target_host=target_host,
            decision="allowed",
            payload_preview=preview,
            bytes_sent=bytes_sent,
        )
        return response
