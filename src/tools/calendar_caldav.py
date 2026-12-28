from __future__ import annotations

import os
import re
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from typing import Any

from config import CalDavIntegrationConfig
from core.privacy_gate import OfflineModeBlockedError, PrivacyGate, PrivacyPolicyBlockedError
from storage.repositories import StorageRepository

_CALDAV_REPORT_TEMPLATE = """<?xml version="1.0" encoding="utf-8" ?>
<C:calendar-query xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">
  <D:prop>
    <D:getetag/>
    <C:calendar-data/>
  </D:prop>
  <C:filter>
    <C:comp-filter name="VCALENDAR">
      <C:comp-filter name="VEVENT">
        <C:time-range start="{start_utc}" end="{end_utc}"/>
      </C:comp-filter>
    </C:comp-filter>
  </C:filter>
</C:calendar-query>
"""


def _format_ics_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def _escape_ics_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def build_vevent_ics(
    *,
    uid: str,
    summary: str,
    start_iso: str,
    duration_minutes: int = 60,
    description: str = "",
    attendees: list[str] | None = None,
) -> str:
    """Build a valid RFC 5545 VCALENDAR / VEVENT payload."""
    start_dt = datetime.fromisoformat(start_iso)
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=UTC)
    end_dt = start_dt + timedelta(minutes=int(duration_minutes))
    now_str = _format_ics_utc(datetime.now(UTC))

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//PrivateDeskAI//CalDAV//RU",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{now_str}",
        f"DTSTART:{_format_ics_utc(start_dt)}",
        f"DTEND:{_format_ics_utc(end_dt)}",
        f"SUMMARY:{_escape_ics_text(summary)}",
    ]
    if description:
        lines.append(f"DESCRIPTION:{_escape_ics_text(description)}")
    for att in attendees or []:
        clean_att = att.strip()
        if not clean_att:
            continue
        if "@" in clean_att:
            lines.append(f"ATTENDEE:mailto:{clean_att}")
        else:
            lines.append(f"ATTENDEE;CN={_escape_ics_text(clean_att)}:mailto:unknown@local")
    lines.extend(["END:VEVENT", "END:VCALENDAR", ""])
    return "\r\n".join(lines)


def parse_vevents_from_ics(ics_text: str) -> list[dict[str, str]]:
    """Extract VEVENT dicts (uid, summary, start, end, description) from an iCalendar block."""
    # Unfold folded RFC 5545 lines (CRLF + space/tab)
    unfolded = re.sub(r"\r?\n[ \t]", "", ics_text)
    events: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for raw_line in unfolded.splitlines():
        line = raw_line.strip()
        if line == "BEGIN:VEVENT":
            current = {}
            continue
        if line == "END:VEVENT":
            if current is not None:
                events.append(current)
                current = None
            continue
        if current is None or ":" not in line:
            continue

        key_part, value = line.split(":", 1)
        prop_name = key_part.split(";", 1)[0].upper()
        if prop_name == "UID":
            current["uid"] = value
        elif prop_name == "SUMMARY":
            current["summary"] = value.replace("\\n", "\n").replace("\\,", ",").replace("\\;", ";")
        elif prop_name == "DTSTART":
            current["start"] = value
        elif prop_name == "DTEND":
            current["end"] = value
        elif prop_name == "DESCRIPTION":
            current["description"] = value.replace("\\n", "\n")

    return events


def parse_caldav_multistatus(xml_text: str) -> list[dict[str, str]]:
    """Parse VEVENT items embedded inside a CalDAV 207 Multi-Status XML response."""
    events: list[dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return parse_vevents_from_ics(xml_text)

    for elem in root.iter():
        if elem.tag.lower().endswith("calendar-data") and elem.text:
            events.extend(parse_vevents_from_ics(elem.text))
    return events


class CalDavCalendarTool:
    """CalDAV calendar client strictly routed through PrivacyGate, with local SQLite fallback."""

    def __init__(
        self,
        config: CalDavIntegrationConfig,
        *,
        privacy_gate: PrivacyGate,
        repository: StorageRepository | None = None,
    ) -> None:
        self.config = config
        self.privacy_gate = privacy_gate
        self.repo = repository

    def _get_auth(self) -> tuple[str, str] | None:
        if not self.config.username:
            return None
        password = os.environ.get(self.config.password_env, "")
        return (self.config.username, password)

    @property
    def _caldav_remote_enabled(self) -> bool:
        return bool(self.config.enabled and self.config.url)

    def _check_enabled(self) -> dict[str, Any] | None:
        if not self._caldav_remote_enabled and self.repo is None:
            return {
                "ok": False,
                "error": "Интеграция CalDAV отключена в config.yaml.",
            }
        return None

    async def create_event(self, args: dict[str, Any]) -> dict[str, Any]:
        err = self._check_enabled()
        if err is not None:
            return err

        summary = str(args.get("summary") or "").strip()
        start_iso = str(args.get("start_iso") or "").strip()
        if not summary or not start_iso:
            return {"ok": False, "error": "Нужны summary и start_iso для создания события."}

        duration_minutes = int(args.get("duration_minutes") or 60)
        description = str(args.get("description") or "").strip()
        raw_attendees = args.get("attendees") or []
        attendees = [str(a) for a in raw_attendees] if isinstance(raw_attendees, list) else []

        start_dt = datetime.fromisoformat(start_iso)
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=UTC)
        end_iso = (start_dt + timedelta(minutes=duration_minutes)).isoformat(timespec="seconds")

        uid = f"{uuid.uuid4()}@privatedesk.local"
        if not self._caldav_remote_enabled:
            assert self.repo is not None
            rec = self.repo.create_calendar_event(
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                duration_minutes=duration_minutes,
                description=description,
                attendees=attendees,
                source="local",
                event_id=uid,
            )
            return {
                "ok": True,
                "uid": rec.id,
                "summary": rec.summary,
                "start_iso": rec.start_iso,
                "end_iso": rec.end_iso,
                "duration_minutes": rec.duration_minutes,
                "source": "local",
            }

        ics_body = build_vevent_ics(
            uid=uid,
            summary=summary,
            start_iso=start_iso,
            duration_minutes=duration_minutes,
            description=description,
            attendees=attendees,
        )
        event_url = f"{self.config.url.rstrip('/')}/{uid}.ics"

        try:
            resp = await self.privacy_gate.request(
                module="caldav",
                action="create_event",
                method="PUT",
                url=event_url,
                payload_preview=f"create_event: {summary} @ {start_iso}",
                headers={"Content-Type": "text/calendar; charset=utf-8"},
                content=ics_body,
                auth=self._get_auth(),
            )
        except OfflineModeBlockedError:
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: синхронизация внешнего календаря заблокирована.",
            }
        except PrivacyPolicyBlockedError as exc:
            return {"ok": False, "error": str(exc)}

        if resp.status_code not in {200, 201, 204}:
            return {
                "ok": False,
                "error": f"CalDAV сервер вернул статус {resp.status_code}.",
            }
        if self.repo is not None:
            self.repo.create_calendar_event(
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                duration_minutes=duration_minutes,
                description=description,
                attendees=attendees,
                source="caldav",
                event_id=uid,
            )
        return {
            "ok": True,
            "uid": uid,
            "summary": summary,
            "start_iso": start_iso,
            "duration_minutes": duration_minutes,
            "source": "caldav",
        }

    async def list_events(self, args: dict[str, Any]) -> dict[str, Any]:
        err = self._check_enabled()
        if err is not None:
            return err

        start_date = str(args.get("start_date") or "").strip()
        end_date = str(args.get("end_date") or "").strip()
        if not start_date or not end_date:
            return {"ok": False, "error": "Нужны start_date и end_date (YYYY-MM-DD)."}

        if not self._caldav_remote_enabled:
            assert self.repo is not None
            local_items = self.repo.list_calendar_events(start_date=start_date, end_date=end_date)
            return {
                "ok": True,
                "source": "local",
                "start_date": start_date,
                "end_date": end_date,
                "count": len(local_items),
                "events": [
                    {
                        "uid": e.id,
                        "summary": e.summary,
                        "start": e.start_iso,
                        "end": e.end_iso,
                        "description": e.description,
                    }
                    for e in local_items
                ],
            }

        start_dt = datetime.fromisoformat(f"{start_date}T00:00:00+00:00")
        end_dt = datetime.fromisoformat(f"{end_date}T23:59:59+00:00")
        report_xml = _CALDAV_REPORT_TEMPLATE.format(
            start_utc=_format_ics_utc(start_dt),
            end_utc=_format_ics_utc(end_dt),
        )

        try:
            resp = await self.privacy_gate.request(
                module="caldav",
                action="sync_events",
                method="REPORT",
                url=self.config.url,
                payload_preview=f"list_events: {start_date}..{end_date}",
                headers={
                    "Depth": "1",
                    "Content-Type": "application/xml; charset=utf-8",
                },
                content=report_xml,
                auth=self._get_auth(),
            )
        except OfflineModeBlockedError:
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: чтение внешнего календаря заблокировано.",
            }
        except PrivacyPolicyBlockedError as exc:
            return {"ok": False, "error": str(exc)}

        if resp.status_code not in {200, 207}:
            return {
                "ok": False,
                "error": f"CalDAV сервер вернул статус {resp.status_code}.",
            }

        events = parse_caldav_multistatus(resp.text)
        events.sort(key=lambda e: e.get("start", ""))
        return {
            "ok": True,
            "start_date": start_date,
            "end_date": end_date,
            "count": len(events),
            "events": events,
        }
