from __future__ import annotations

import os
import re
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import (
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from core.events import AssistantResponseEvent, TranscriptReadyEvent
from voice.meeting_pipeline import build_meeting_markdown, format_timestamp_ms
from voice.tts.vosk import VOSK_RU_SPEAKERS
from web.ws import LiveConnectionManager

if TYPE_CHECKING:
    from main import VoiceAssistantOrchestrator

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _is_htmx(request: Request) -> bool:
    return request.headers.get("HX-Request", "").lower() == "true"


async def _extract_payload(request: Request) -> dict[str, Any]:
    """Read either JSON body or HTML form body seamlessly (for REST + HTMX)."""
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    if "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
        form = await request.form()
        return {k: v for k, v in form.items()}
    return {}


def _stream_file_range(path: Path, start: int, end: int, chunk_size: int = 65536):
    with path.open("rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def create_app(orchestrator: VoiceAssistantOrchestrator) -> FastAPI:
    app = FastAPI(title="PrivateDeskAI Local Web UI", docs_url="/api/docs", redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["fmt_ms"] = format_timestamp_ms

    ws_manager = LiveConnectionManager(orchestrator.event_bus)
    ws_manager.attach()
    app.state.orchestrator = orchestrator
    app.state.ws_manager = ws_manager

    def _status_dict() -> dict[str, Any]:
        active = orchestrator.meeting_manager.active_meeting
        loc = orchestrator.tool_registry.weather_tool.get_saved_location()
        cur_speaker = getattr(orchestrator.tts, "speaker_id", 1)
        return {
            "state": orchestrator.state_machine.state.value,
            "muted": orchestrator.hardware.is_muted(),
            "offline": orchestrator.privacy_gate.is_offline_active(),
            "volume_percent": int(round(orchestrator.playback.volume * 100)),
            "location_city": loc["city"] if loc else None,
            "location_source": loc.get("source") if loc else None,
            "tts_engine": orchestrator.tts.engine_name,
            "tts_speaker_id": cur_speaker,
            "assistant_name": orchestrator._assistant_name,
            "wakeword_engine": orchestrator._wakeword_engine,
            "wakeword_aliases": list(orchestrator._wakeword_aliases),
            "active_meeting_id": active.id if active else None,
            "active_meeting_title": active.title if active else None,
            "models": orchestrator.model_manager.status_summary(),
        }

    # --- HTML Pages (Jinja2 + HTMX, Zero-CDN) ---

    @app.get("/", response_class=HTMLResponse)
    async def page_dashboard(request: Request) -> Response:
        active = orchestrator.meeting_manager.active_meeting
        live_segments = orchestrator.repo.list_segments(active.id) if active else []
        open_tasks = orchestrator.repo.list_action_items(status="open", limit=10)
        recent_meetings = orchestrator.repo.list_meetings(limit=5)
        timers = orchestrator.repo.list_timers(limit=10)
        calendar_events = orchestrator.repo.list_calendar_events(limit=8)
        recent_notes = orchestrator.repo.list_notes(limit=5)
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "active_nav": "dashboard",
                "status": _status_dict(),
                "live_segments": live_segments,
                "open_tasks": open_tasks,
                "recent_meetings": recent_meetings,
                "timers": timers,
                "calendar_events": calendar_events,
                "recent_notes": recent_notes,
                "vosk_speakers": VOSK_RU_SPEAKERS,
            },
        )

    @app.get("/calendar", response_class=HTMLResponse)
    async def page_calendar(request: Request) -> Response:
        events = orchestrator.repo.list_calendar_events(limit=100)
        timers = orchestrator.repo.list_timers(limit=50)
        return templates.TemplateResponse(
            request=request,
            name="calendar.html",
            context={
                "active_nav": "calendar",
                "status": _status_dict(),
                "calendar_events": events,
                "timers": timers,
            },
        )

    inbox_dir = orchestrator.config.app.data_dir / "inbox_meetings"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    audio_exts = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm"}

    def _list_inbox_files() -> list[dict[str, Any]]:
        inbox_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for p in sorted(inbox_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in audio_exts:
                files.append({"name": p.name, "size_kb": round(p.stat().st_size / 1024, 1)})
        return files

    @app.get("/meetings", response_class=HTMLResponse)
    async def page_meetings(request: Request) -> Response:
        meetings = orchestrator.repo.list_meetings(limit=100)
        return templates.TemplateResponse(
            request=request,
            name="meetings.html",
            context={
                "active_nav": "meetings",
                "status": _status_dict(),
                "meetings": meetings,
                "inbox_dir": str(inbox_dir.resolve()),
                "inbox_files": _list_inbox_files(),
            },
        )

    @app.get("/meetings/{meeting_id}", response_class=HTMLResponse)
    async def page_meeting_detail(request: Request, meeting_id: str) -> Response:
        meeting = orchestrator.repo.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        speakers = orchestrator.repo.list_speakers(meeting_id)
        segments = orchestrator.repo.list_segments(meeting_id)
        action_items = orchestrator.repo.list_action_items(meeting_id=meeting_id)
        audio_exists = Path(meeting.audio_path).exists()
        return templates.TemplateResponse(
            request=request,
            name="meeting_detail.html",
            context={
                "active_nav": "meetings",
                "status": _status_dict(),
                "meeting": meeting,
                "speakers": speakers,
                "segments": segments,
                "action_items": action_items,
                "audio_exists": audio_exists,
            },
        )

    @app.get("/notes", response_class=HTMLResponse)
    async def page_notes(request: Request) -> Response:
        notes = orchestrator.repo.list_notes(limit=100)
        action_items = orchestrator.repo.list_action_items(limit=100)
        return templates.TemplateResponse(
            request=request,
            name="notes.html",
            context={
                "active_nav": "notes",
                "status": _status_dict(),
                "notes": notes,
                "action_items": action_items,
            },
        )

    @app.get("/glossary", response_class=HTMLResponse)
    async def page_glossary(request: Request) -> Response:
        terms = orchestrator.repo.list_glossary_terms()
        return templates.TemplateResponse(
            request=request,
            name="glossary.html",
            context={
                "active_nav": "glossary",
                "status": _status_dict(),
                "terms": terms,
            },
        )

    @app.get("/privacy", response_class=HTMLResponse)
    async def page_privacy(
        request: Request,
        decision: str | None = Query(default=None),
    ) -> Response:
        audit_rows = orchestrator.repo.list_privacy_audit(decision=decision or None, limit=200)
        return templates.TemplateResponse(
            request=request,
            name="privacy.html",
            context={
                "active_nav": "privacy",
                "status": _status_dict(),
                "audit_rows": audit_rows,
                "selected_decision": decision or "",
            },
        )

    # --- REST / HTMX API Endpoints (SPEC Section 6.3) ---

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return _status_dict()

    @app.post("/api/hardware/{action}")
    async def api_hardware_action(request: Request, action: str) -> Any:
        if action == "toggle_mute":
            await orchestrator.hardware.toggle_mute()
        elif action == "toggle_offline":
            await orchestrator.hardware.toggle_offline()
        elif action == "start_meeting":
            payload = await _extract_payload(request)
            title = str(payload.get("title") or "").strip() or None
            await orchestrator.start_meeting(title=title)
        elif action == "stop_meeting":
            await orchestrator.stop_meeting()
        elif action == "push_to_talk":
            await orchestrator.trigger_listening(source="push_to_talk")
        elif action == "stop_speaking":
            orchestrator.stop_speaking()
        else:
            raise HTTPException(status_code=400, detail=f"Unknown hardware action: {action}")

        status = _status_dict()
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/status_bar.html",
                context={"status": status},
            )
        return status

    @app.get("/api/meetings")
    async def api_list_meetings(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items = orchestrator.repo.list_meetings(limit=limit, offset=offset)
        return {"items": [asdict(m) for m in items], "limit": limit, "offset": offset}

    @app.post("/api/meetings/upload")
    async def api_upload_meeting_audio(
        request: Request,
        file: UploadFile = File(...),
        title: str = Form(default=""),
    ) -> Any:
        raw_name = Path(file.filename or "recording.wav").name
        suffix = Path(raw_name).suffix.lower() or ".wav"
        if suffix not in audio_exts:
            raise HTTPException(status_code=422, detail=f"Unsupported audio format: {suffix}")
        dest = inbox_dir / raw_name
        content = await file.read()
        if not content:
            raise HTTPException(status_code=422, detail="Uploaded file is empty")
        dest.write_bytes(content)

        meeting = await orchestrator.meeting_manager.import_audio_file(
            dest, title=title.strip() or None
        )
        if "text/html" in request.headers.get("accept", "").lower():
            return RedirectResponse(url=f"/meetings/{meeting.id}", status_code=303)
        return asdict(meeting)

    @app.post("/api/meetings/import-inbox")
    async def api_import_inbox_meeting(request: Request) -> Any:
        payload = await _extract_payload(request)
        filename = Path(str(payload.get("filename") or "")).name
        title = str(payload.get("title") or "").strip() or None
        if not filename:
            raise HTTPException(status_code=422, detail="filename is required")
        target = (inbox_dir / filename).resolve()
        if target.parent != inbox_dir.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail="File not found in inbox_meetings")

        meeting = await orchestrator.meeting_manager.import_audio_file(target, title=title)
        if "text/html" in request.headers.get("accept", "").lower():
            return RedirectResponse(url=f"/meetings/{meeting.id}", status_code=303)
        return asdict(meeting)

    @app.get("/api/meetings/{meeting_id}")
    async def api_get_meeting(meeting_id: str) -> dict[str, Any]:
        meeting = orchestrator.repo.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        speakers = orchestrator.repo.list_speakers(meeting_id)
        segments = orchestrator.repo.list_segments(meeting_id)
        action_items = orchestrator.repo.list_action_items(meeting_id=meeting_id)
        return {
            "meeting": asdict(meeting),
            "speakers": [asdict(s) for s in speakers],
            "segments": [asdict(s) for s in segments],
            "action_items": [asdict(a) for a in action_items],
        }

    @app.patch("/api/meetings/{meeting_id}/speakers/{speaker_key}")
    async def api_rename_speaker(request: Request, meeting_id: str, speaker_key: str) -> Any:
        payload = await _extract_payload(request)
        display_name = str(payload.get("display_name") or "").strip()
        if not display_name:
            raise HTTPException(status_code=422, detail="display_name is required")

        updated = orchestrator.repo.rename_speaker(meeting_id, speaker_key, display_name)
        if updated is None:
            raise HTTPException(status_code=404, detail="Speaker not found")
        orchestrator.meeting_processor.reindex_meeting_rag(meeting_id)

        if _is_htmx(request):
            segments = orchestrator.repo.list_segments(meeting_id)
            return templates.TemplateResponse(
                request=request,
                name="partials/speaker_and_transcript.html",
                context={
                    "meeting_id": meeting_id,
                    "speaker": updated,
                    "segments": segments,
                },
            )
        return asdict(updated)

    @app.get("/api/meetings/{meeting_id}/audio")
    async def api_meeting_audio(request: Request, meeting_id: str) -> Response:
        meeting = orchestrator.repo.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        audio_path = Path(meeting.audio_path)
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")

        file_size = os.path.getsize(audio_path)
        media_type = "audio/ogg" if audio_path.suffix.lower() == ".opus" else "audio/wav"
        range_header = request.headers.get("range")

        if not range_header:
            return StreamingResponse(
                _stream_file_range(audio_path, 0, file_size - 1),
                media_type=media_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(file_size),
                },
            )

        match = _RANGE_RE.match(range_header.strip())
        if not match:
            raise HTTPException(status_code=416, detail="Invalid Range header")

        start_str, end_str = match.group(1), match.group(2)
        if start_str == "" and end_str == "":
            raise HTTPException(status_code=416, detail="Empty Range header")

        if start_str == "":
            suffix_len = int(end_str)
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1

        if start >= file_size or end < start:
            raise HTTPException(
                status_code=416,
                detail="Requested range not satisfiable",
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        end = min(end, file_size - 1)
        content_len = end - start + 1

        return StreamingResponse(
            _stream_file_range(audio_path, start, end),
            status_code=206,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(content_len),
            },
        )

    @app.get("/api/meetings/{meeting_id}/export.md")
    async def api_export_meeting_md(meeting_id: str) -> Response:
        meeting = orchestrator.repo.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        segments = orchestrator.repo.list_segments(meeting_id)
        action_items = orchestrator.repo.list_action_items(meeting_id=meeting_id)
        md_content = build_meeting_markdown(meeting, segments, action_items)
        encoded_name = quote(f"{meeting.id[:8]}_protocol.md")
        return PlainTextResponse(
            content=md_content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}"},
        )

    @app.post("/api/meetings/{meeting_id}/reprocess")
    async def api_reprocess_meeting(request: Request, meeting_id: str) -> Any:
        meeting = orchestrator.repo.get_meeting(meeting_id)
        if meeting is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        orchestrator.repo.update_meeting(meeting_id, status="summarizing", error_message="")
        await orchestrator.post_process_queue.put(meeting_id)
        if "text/html" in request.headers.get("accept", "").lower():
            return RedirectResponse(url=f"/meetings/{meeting_id}", status_code=303)
        return {"ok": True, "meeting_id": meeting_id, "status": "summarizing"}

    # --- Notes ---

    @app.get("/api/notes")
    async def api_list_notes(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"items": [asdict(n) for n in orchestrator.repo.list_notes(limit=limit)]}

    @app.post("/api/notes")
    async def api_create_note(request: Request) -> Any:
        payload = await _extract_payload(request)
        title = str(payload.get("title") or "").strip()
        content = str(payload.get("content") or "").strip()
        if not title or not content:
            raise HTTPException(status_code=422, detail="title and content are required")
        raw_tags = payload.get("tags", [])
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        else:
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        note = orchestrator.tool_registry.notes_tool.create_and_index(
            title=title,
            content=content,
            tags=tags,
            source="web",
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/notes_list.html",
                context={"notes": orchestrator.repo.list_notes(limit=100)},
            )
        return asdict(note)

    @app.delete("/api/notes/{note_id}")
    async def api_delete_note(request: Request, note_id: str) -> Any:
        deleted = orchestrator.tool_registry.notes_tool.delete_and_unindex(note_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Note not found")
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/notes_list.html",
                context={"notes": orchestrator.repo.list_notes(limit=100)},
            )
        return {"deleted": True, "id": note_id}

    @app.get("/api/memory/search")
    async def api_memory_search(
        request: Request,
        q: str = Query(default=""),
        source_filter: str = Query(default="all"),
        top_k: int = Query(default=5, ge=1, le=10),
    ) -> Any:
        res = orchestrator.tool_registry.memory_tool.execute(
            {"query": q, "source_filter": source_filter, "top_k": top_k}
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/rag_results.html",
                context={"query": q, "results": res.get("results", [])},
            )
        return res

    # --- Action Items ---

    @app.get("/api/action-items")
    async def api_list_action_items(
        status: str | None = Query(default=None),
        meeting_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        items = orchestrator.repo.list_action_items(status=status, meeting_id=meeting_id)
        return {"items": [asdict(i) for i in items]}

    @app.post("/api/action-items")
    async def api_create_action_item(request: Request) -> Any:
        payload = await _extract_payload(request)
        title = str(payload.get("title") or "").strip()
        if not title:
            raise HTTPException(status_code=422, detail="title is required")
        item = orchestrator.repo.create_action_item(
            title=title,
            assignee=str(payload.get("assignee") or "").strip() or None,
            due_date=str(payload.get("due_date") or "").strip() or None,
            priority=str(payload.get("priority") or "medium"),
            meeting_id=str(payload.get("meeting_id") or "").strip() or None,
        )
        orchestrator.tool_registry.action_items_tool.index_action_item(item)
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/action_items_list.html",
                context={"action_items": orchestrator.repo.list_action_items(limit=100)},
            )
        return asdict(item)

    @app.patch("/api/action-items/{item_id}")
    async def api_update_action_item(request: Request, item_id: str) -> Any:
        payload = await _extract_payload(request)
        status = str(payload.get("status") or "done")
        try:
            updated = orchestrator.repo.update_action_item_status(item_id, status)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="Action item not found")
        orchestrator.tool_registry.action_items_tool.index_action_item(updated)
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/action_items_list.html",
                context={"action_items": orchestrator.repo.list_action_items(limit=100)},
            )
        return asdict(updated)

    # --- Glossary ---

    @app.get("/api/glossary")
    async def api_list_glossary() -> dict[str, Any]:
        return {"items": [asdict(t) for t in orchestrator.repo.list_glossary_terms()]}

    @app.post("/api/glossary")
    async def api_upsert_glossary(request: Request) -> Any:
        payload = await _extract_payload(request)
        canonical = str(payload.get("canonical") or "").strip()
        if not canonical:
            raise HTTPException(status_code=422, detail="canonical is required")
        raw_aliases = payload.get("aliases", [])
        if isinstance(raw_aliases, str):
            aliases = [a.strip() for a in raw_aliases.split(",") if a.strip()]
        else:
            aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
        term = orchestrator.repo.upsert_glossary_term(
            canonical=canonical,
            aliases=aliases,
            category=str(payload.get("category") or "term"),
            description=str(payload.get("description") or "").strip() or None,
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/glossary_list.html",
                context={"terms": orchestrator.repo.list_glossary_terms()},
            )
        return asdict(term)

    @app.delete("/api/glossary/{term_id}")
    async def api_delete_glossary(request: Request, term_id: int) -> Any:
        deleted = orchestrator.repo.delete_glossary_term(term_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Glossary term not found")
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/glossary_list.html",
                context={"terms": orchestrator.repo.list_glossary_terms()},
            )
        return {"deleted": True, "id": term_id}

    # --- Privacy Audit ---

    @app.get("/api/privacy/audit")
    async def api_privacy_audit(decision: str | None = Query(default=None)) -> dict[str, Any]:
        rows = orchestrator.repo.list_privacy_audit(decision=decision or None, limit=200)
        return {"items": [asdict(r) for r in rows]}

    # --- Timers & Alarms ---

    @app.get("/api/timers")
    async def api_list_timers(
        request: Request,
        status: str | None = Query(default=None),
    ) -> Any:
        timers = orchestrator.repo.list_timers(status=status or None, limit=50)
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/timers_list.html",
                context={"timers": timers},
            )
        return {"items": timers}

    @app.post("/api/timers")
    async def api_create_timer(request: Request) -> Any:
        payload = await _extract_payload(request)
        raw_dur = payload.get("duration_seconds")
        trigger_at_iso = str(payload.get("trigger_at_iso") or "").strip() or None
        label = str(payload.get("label") or "Таймер").strip() or "Таймер"
        dur_sec = int(raw_dur) if raw_dur not in (None, "") else None
        if dur_sec is None and not trigger_at_iso:
            raise HTTPException(
                status_code=422, detail="duration_seconds or trigger_at_iso is required"
            )
        rec = orchestrator.timer_manager.set_timer(
            duration_seconds=dur_sec,
            trigger_at_iso=trigger_at_iso,
            label=label,
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/timers_list.html",
                context={"timers": orchestrator.repo.list_timers(limit=50)},
            )
        return asdict(rec)

    @app.delete("/api/timers/{timer_id}")
    async def api_cancel_timer(request: Request, timer_id: str) -> Any:
        cancelled = orchestrator.repo.cancel_timer_by_id(timer_id)
        if not cancelled:
            raise HTTPException(status_code=404, detail="Active timer not found")
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/timers_list.html",
                context={"timers": orchestrator.repo.list_timers(limit=50)},
            )
        return {"cancelled": True, "id": timer_id}

    # --- Calendar ---

    @app.get("/api/calendar")
    async def api_list_calendar(
        request: Request,
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
    ) -> Any:
        events = orchestrator.repo.list_calendar_events(
            start_date=start_date, end_date=end_date, limit=100
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/calendar_list.html",
                context={"calendar_events": events},
            )
        return {"items": [asdict(e) for e in events]}

    @app.post("/api/calendar")
    async def api_create_calendar(request: Request) -> Any:
        payload = await _extract_payload(request)
        summary = str(payload.get("summary") or "").strip()
        start_iso = str(payload.get("start_iso") or "").strip()
        if not summary or not start_iso:
            raise HTTPException(status_code=422, detail="summary and start_iso are required")
        duration = int(payload.get("duration_minutes") or 60)
        description = str(payload.get("description") or "").strip()
        raw_att = payload.get("attendees") or []
        if isinstance(raw_att, str):
            attendees = [a.strip() for a in raw_att.split(",") if a.strip()]
        else:
            attendees = [str(a).strip() for a in raw_att if str(a).strip()]

        local_tz = ZoneInfo(orchestrator.config.app.timezone)
        start_dt = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=local_tz)
        else:
            start_dt = start_dt.astimezone(local_tz)
        start_iso = start_dt.isoformat(timespec="seconds")
        end_iso = (start_dt + timedelta(minutes=duration)).isoformat(timespec="seconds")

        ev = orchestrator.repo.create_calendar_event(
            summary=summary,
            start_iso=start_iso,
            end_iso=end_iso,
            duration_minutes=duration,
            description=description,
            attendees=attendees,
            source="local",
        )
        orchestrator.tool_registry.calendar_tool.index_event_in_rag(
            uid=ev.id,
            summary=ev.summary,
            start_iso=ev.start_iso,
            duration_minutes=ev.duration_minutes,
            attendees=attendees,
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/calendar_list.html",
                context={"calendar_events": orchestrator.repo.list_calendar_events(limit=100)},
            )
        return asdict(ev)

    @app.delete("/api/calendar/{event_id}")
    async def api_delete_calendar(request: Request, event_id: str) -> Any:
        deleted = orchestrator.repo.delete_calendar_event(event_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Calendar event not found")
        orchestrator.tool_registry.calendar_tool.unindex_event_from_rag(event_id)
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/calendar_list.html",
                context={"calendar_events": orchestrator.repo.list_calendar_events(limit=100)},
            )
        return {"deleted": True, "id": event_id}

    # --- Device Location & TTS Voice Settings ---

    @app.post("/api/settings/location")
    async def api_set_location(request: Request) -> Any:
        payload = await _extract_payload(request)
        city = str(payload.get("city") or "").strip()
        if not city:
            raise HTTPException(status_code=422, detail="city is required")
        res = await orchestrator.tool_registry.weather_tool.set_location_by_city(city)
        if _is_htmx(request):
            if res.get("ok"):
                loc = res["location"]
                return HTMLResponse(
                    f'<span class="badge ok">Город: {loc["city"]}</span> '
                    f'<small class="muted">({loc["lat"]:.2f}, {loc["lon"]:.2f})</small>'
                )
            return HTMLResponse(f'<span class="badge danger">{res.get("error", "Ошибка")}</span>')
        return res

    @app.post("/api/settings/voice")
    async def api_set_voice(request: Request) -> Any:
        import asyncio

        payload = await _extract_payload(request)
        raw_spk = payload.get("speaker_id")
        speak_test = str(payload.get("test") or "").lower() in {"1", "true", "yes", "on"}
        if raw_spk is not None and hasattr(orchestrator.tts, "set_speaker"):
            orchestrator.tts.set_speaker(int(raw_spk))
        cur_spk = getattr(orchestrator.tts, "speaker_id", 1)
        if speak_test:
            sample_text = (
                f"Привет! Меня зовут {orchestrator._assistant_name}. "
                "Все задачи выполнены, но не все встречи завершены. "
                "Завтра в 15:00 запланирована встреча, температура минус 3°C, ветер 4 м/с."
            )
            audio = await asyncio.to_thread(orchestrator.tts.synthesize, sample_text)
            await orchestrator.playback.play(audio.samples, audio.sample_rate)
        label = VOSK_RU_SPEAKERS.get(int(cur_spk), f"Спикер {cur_spk}")
        if _is_htmx(request):
            return HTMLResponse(
                f'<span class="badge ok">{orchestrator.tts.engine_name}: {label}</span>'
            )
        return {"ok": True, "engine": orchestrator.tts.engine_name, "speaker_id": cur_spk}

    @app.post("/api/settings/wakeword")
    async def api_set_wakeword(request: Request) -> Any:
        payload = await _extract_payload(request)
        engine = str(payload.get("engine") or "").strip() or None
        assistant_name = str(payload.get("assistant_name") or "").strip() or None
        raw_aliases = payload.get("aliases")
        aliases: list[str] | None = None
        if isinstance(raw_aliases, str):
            aliases = [a.strip() for a in raw_aliases.split(",") if a.strip()]
        elif isinstance(raw_aliases, list):
            aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
        updated = orchestrator.set_wakeword_settings(
            engine=engine,
            assistant_name=assistant_name,
            aliases=aliases,
        )
        if _is_htmx(request):
            mode_labels = {
                "name_gate": f"Имя «{updated['assistant_name']}» (VAD + STT)",
                "push_to_talk": "Только кнопка Push-to-Talk",
                "openwakeword": "OpenWakeWord (hey_jarvis)",
            }
            lbl = mode_labels.get(str(updated["engine"]), str(updated["engine"]))
            return HTMLResponse(f'<span class="badge ok">{lbl}</span>')
        return {"ok": True, **updated}

    # --- Interactive Command Tester (Web -> FastRouter / Semantic Filter / LLM) ---

    @app.post("/api/assistant/command")
    async def api_assistant_command(request: Request) -> Any:
        payload = await _extract_payload(request)
        text = str(payload.get("text") or "").strip()
        if not text:
            raise HTTPException(status_code=422, detail="text is required")

        await orchestrator.event_bus.publish(
            TranscriptReadyEvent(text=text, elapsed_sec=0.0, engine="web_input")
        )
        async with orchestrator.interactive_turn():
            reply = await orchestrator.agent.handle_utterance(text)
        await orchestrator.event_bus.publish(
            AssistantResponseEvent(
                text=reply.text,
                handled_by=reply.handled_by,
                silent=reply.silent,
                latency_sec=reply.latency_sec,
            )
        )
        if _is_htmx(request):
            return templates.TemplateResponse(
                request=request,
                name="partials/command_result.html",
                context={
                    "command_text": text,
                    "reply": reply,
                    "status": _status_dict(),
                    "timers": orchestrator.repo.list_timers(limit=10),
                    "calendar_events": orchestrator.repo.list_calendar_events(limit=8),
                    "open_tasks": orchestrator.repo.list_action_items(status="open", limit=10),
                    "recent_notes": orchestrator.repo.list_notes(limit=5),
                },
            )
        return asdict(reply)

    # --- Live WebSocket ---

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket, mode: str = Query(default="json")) -> None:
        await ws_manager.connect(websocket, mode=mode)
        try:
            while True:
                # Keep connection alive; ignore client pings/messages
                await websocket.receive_text()
        except WebSocketDisconnect:
            ws_manager.disconnect(websocket)

    return app
