from __future__ import annotations

import os
import re
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from brain.rag import HybridRagStore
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

_WORD_RE = re.compile(r"[^\W_]{3,}", flags=re.UNICODE)


def _format_ics_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def _escape_ics_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def _parse_local_datetime(iso_str: str, timezone: str) -> datetime:
    """Parse ISO-8601 datetime, attaching local timezone (not UTC!) when naive."""
    dt = datetime.fromisoformat(iso_str.strip().replace("Z", "+00:00"))
    tz = ZoneInfo(timezone)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def normalize_ics_dt_to_local_iso(raw: str, timezone: str) -> str:
    """Convert RFC 5545 DTSTART/DTEND (e.g. '20261229T120000Z') to local ISO-8601."""
    val = (raw or "").strip()
    if not val:
        return ""
    tz = ZoneInfo(timezone)
    try:
        if re.fullmatch(r"\d{8}T\d{6}Z", val):
            dt = datetime.strptime(val, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            return dt.astimezone(tz).isoformat(timespec="seconds")
        if re.fullmatch(r"\d{8}T\d{6}", val):
            dt = datetime.strptime(val, "%Y%m%dT%H%M%S").replace(tzinfo=tz)
            return dt.isoformat(timespec="seconds")
        if re.fullmatch(r"\d{8}", val):
            dt = datetime.strptime(val, "%Y%m%d").replace(tzinfo=tz)
            return dt.strftime("%Y-%m-%d")
        return _parse_local_datetime(val, timezone).isoformat(timespec="seconds")
    except ValueError:
        return val


def build_vevent_ics(
    *,
    uid: str,
    summary: str,
    start_iso: str,
    duration_minutes: int = 60,
    description: str = "",
    attendees: list[str] | None = None,
    timezone: str = "Europe/Moscow",
) -> str:
    """Build a valid RFC 5545 VCALENDAR / VEVENT payload."""
    start_dt = _parse_local_datetime(start_iso, timezone)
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


def _parse_date_bound(
    raw: str,
    *,
    end_of_day: bool,
    timezone: str = "Europe/Moscow",
) -> tuple[str, datetime]:
    """Parse either YYYY-MM-DD or full ISO-8601 datetime into (YYYY-MM-DD, aware UTC datetime)."""
    cleaned = raw.strip()
    tz = ZoneInfo(timezone)
    if "T" in cleaned or " " in cleaned:
        dt = _parse_local_datetime(cleaned, timezone)
        return dt.strftime("%Y-%m-%d"), dt.astimezone(UTC)
    date_part = cleaned[:10]
    suffix = "T23:59:59" if end_of_day else "T00:00:00"
    dt = datetime.fromisoformat(f"{date_part}{suffix}").replace(tzinfo=tz)
    return date_part, dt.astimezone(UTC)


class CalDavCalendarTool:
    """CalDAV calendar client strictly routed through PrivacyGate, with local SQLite fallback."""

    def __init__(
        self,
        config: CalDavIntegrationConfig,
        *,
        privacy_gate: PrivacyGate,
        repository: StorageRepository | None = None,
        rag_store: HybridRagStore | None = None,
        timezone: str = "Europe/Moscow",
    ) -> None:
        self.config = config
        self.privacy_gate = privacy_gate
        self.repo = repository
        self.rag_store = rag_store
        self.timezone = timezone

    def index_event_in_rag(
        self,
        *,
        uid: str,
        summary: str,
        start_iso: str,
        duration_minutes: int,
        attendees: list[str] | None = None,
    ) -> None:
        if self.rag_store is None:
            return
        self.rag_store.delete_source_chunks("calendar_event", uid)
        att_str = f" Участники: {', '.join(attendees)}." if attendees else ""
        self.rag_store.index_chunk(
            source_type="calendar_event",
            source_id=uid,
            title=f"Запланированная встреча в календаре: {summary}",
            content=(
                f"Запланирована встреча «{summary}» на {start_iso} "
                f"(длительность {duration_minutes} мин.).{att_str}"
            ),
            metadata={"date": start_iso[:10], "start_iso": start_iso},
        )

    def unindex_event_from_rag(self, uid: str) -> None:
        if self.rag_store is not None:
            self.rag_store.delete_source_chunks("calendar_event", uid)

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
        start_iso_raw = str(args.get("start_iso") or "").strip()
        if not summary or not start_iso_raw:
            return {"ok": False, "error": "Нужны summary и start_iso для создания события."}

        duration_minutes = int(args.get("duration_minutes") or 60)
        description = str(args.get("description") or "").strip()
        raw_attendees = args.get("attendees") or []
        attendees = [str(a) for a in raw_attendees] if isinstance(raw_attendees, list) else []

        start_dt = _parse_local_datetime(start_iso_raw, self.timezone)
        start_iso = start_dt.isoformat(timespec="seconds")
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
            self.index_event_in_rag(
                uid=rec.id,
                summary=rec.summary,
                start_iso=rec.start_iso,
                duration_minutes=rec.duration_minutes,
                attendees=attendees,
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
            timezone=self.timezone,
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
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"CalDAV сервер недоступен: {exc}"}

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
        self.index_event_in_rag(
            uid=uid,
            summary=summary,
            start_iso=start_iso,
            duration_minutes=duration_minutes,
            attendees=attendees,
        )
        return {
            "ok": True,
            "uid": uid,
            "summary": summary,
            "start_iso": start_iso,
            "duration_minutes": duration_minutes,
            "source": "caldav",
        }

    async def delete_event(self, args: dict[str, Any]) -> dict[str, Any]:
        """Delete a calendar event by summary keywords (and optional YYYY-MM-DD date)."""
        if self.repo is None:
            return {"ok": False, "error": "Локальное хранилище календаря не подключено."}

        summary_q = str(args.get("summary") or "").strip()
        date_q = str(args.get("date") or "").strip()[:10] or None
        if not summary_q:
            return {"ok": False, "error": "Укажите название встречи для удаления."}

        candidates = self.repo.list_calendar_events(
            start_date=date_q,
            end_date=date_q,
            limit=50,
        )
        norm_q = summary_q.lower().replace("ё", "е")
        direct = [e for e in candidates if norm_q in e.summary.lower().replace("ё", "е")]
        if not direct:
            q_tokens = [w[:5] for w in _WORD_RE.findall(norm_q)]
            scored: list[tuple[int, Any]] = []
            for ev in candidates:
                hay = f"{ev.summary} {' '.join(ev.attendees)}".lower().replace("ё", "е")
                hits = sum(1 for tok in q_tokens if tok in hay)
                if hits > 0:
                    scored.append((hits, ev))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            if scored:
                top_hits = scored[0][0]
                direct = [ev for h, ev in scored if h == top_hits]

        if not direct:
            return {"ok": False, "error": f"Встреча «{summary_q}» в календаре не найдена."}
        if len(direct) > 1:
            return {
                "ok": False,
                "error": (
                    "Найдено несколько похожих встреч в календаре, уточните дату или название."
                ),
                "candidates": [
                    {"summary": e.summary, "start_iso": e.start_iso} for e in direct[:5]
                ],
            }

        target = direct[0]
        if self._caldav_remote_enabled and target.source == "caldav":
            event_url = f"{self.config.url.rstrip('/')}/{target.id}.ics"
            try:
                await self.privacy_gate.request(
                    module="caldav",
                    action="delete_event",
                    method="DELETE",
                    url=event_url,
                    payload_preview=f"delete_event: {target.summary}",
                    auth=self._get_auth(),
                )
            except OfflineModeBlockedError:
                return {
                    "ok": False,
                    "blocked_offline": True,
                    "error": "Включён офлайн-режим: удаление из внешнего календаря заблокировано.",
                }
            except (PrivacyPolicyBlockedError, httpx.HTTPError):
                # Still delete locally if remote delete returns error/unreachable
                pass

        self.repo.delete_calendar_event(target.id)
        self.unindex_event_from_rag(target.id)
        return {
            "ok": True,
            "uid": target.id,
            "summary": target.summary,
            "start_iso": target.start_iso,
        }

    def _serialize_local_events(self, start_date: str, end_date: str) -> list[dict[str, Any]]:
        if self.repo is None:
            return []
        local_items = self.repo.list_calendar_events(start_date=start_date, end_date=end_date)
        return [
            {
                "uid": e.id,
                "summary": e.summary,
                "start": normalize_ics_dt_to_local_iso(e.start_iso, self.timezone),
                "end": normalize_ics_dt_to_local_iso(e.end_iso, self.timezone),
                "description": e.description,
            }
            for e in local_items
        ]

    async def list_events(self, args: dict[str, Any]) -> dict[str, Any]:
        err = self._check_enabled()
        if err is not None:
            return err

        start_date_raw = str(args.get("start_date") or "").strip()
        end_date_raw = str(args.get("end_date") or "").strip()
        if not start_date_raw or not end_date_raw:
            return {"ok": False, "error": "Нужны start_date и end_date (YYYY-MM-DD)."}

        start_date, start_dt = _parse_date_bound(
            start_date_raw, end_of_day=False, timezone=self.timezone
        )
        end_date, end_dt = _parse_date_bound(
            end_date_raw, end_of_day=True, timezone=self.timezone
        )

        if not self._caldav_remote_enabled:
            local_events = self._serialize_local_events(start_date, end_date)
            return {
                "ok": True,
                "source": "local",
                "start_date": start_date,
                "end_date": end_date,
                "count": len(local_events),
                "events": local_events,
            }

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
            cached_local = self._serialize_local_events(start_date, end_date)
            if cached_local:
                return {
                    "ok": True,
                    "offline_cache": True,
                    "source": "local_cache",
                    "note": "Включён офлайн-режим, показаны локально сохранённые события.",
                    "start_date": start_date,
                    "end_date": end_date,
                    "count": len(cached_local),
                    "events": cached_local,
                }
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: чтение внешнего календаря заблокировано.",
            }
        except PrivacyPolicyBlockedError as exc:
            return {"ok": False, "error": str(exc)}
        except httpx.HTTPError as exc:
            cached_local = self._serialize_local_events(start_date, end_date)
            if cached_local:
                return {
                    "ok": True,
                    "source": "local_fallback",
                    "note": (
                        f"CalDAV сервер временно недоступен ({exc}), показаны локальные события."
                    ),
                    "start_date": start_date,
                    "end_date": end_date,
                    "count": len(cached_local),
                    "events": cached_local,
                }
            return {"ok": False, "error": f"CalDAV сервер недоступен: {exc}"}

        if resp.status_code not in {200, 207}:
            return {
                "ok": False,
                "error": f"CalDAV сервер вернул статус {resp.status_code}.",
            }

        raw_events = parse_caldav_multistatus(resp.text)
        events: list[dict[str, Any]] = []
        for ev in raw_events:
            events.append(
                {
                    **ev,
                    "start": normalize_ics_dt_to_local_iso(ev.get("start", ""), self.timezone),
                    "end": normalize_ics_dt_to_local_iso(ev.get("end", ""), self.timezone),
                }
            )

        # Merge local/mirrored SQLite events in the same window (deduplicated by uid)
        if self.repo is not None:
            seen_uids = {e.get("uid") for e in events if e.get("uid")}
            for loc_ev in self._serialize_local_events(start_date, end_date):
                if loc_ev["uid"] not in seen_uids:
                    events.append(loc_ev)
        events.sort(key=lambda e: e.get("start", ""))
        return {
            "ok": True,
            "start_date": start_date,
            "end_date": end_date,
            "count": len(events),
            "events": events,
        }
