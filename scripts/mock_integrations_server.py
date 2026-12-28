#!/usr/bin/env python3
"""Local sandbox server simulating Music Assistant API + CalDAV server for testing Section Г.

Endpoints on http://127.0.0.1:8095:
- GET  /                         — Visual status page (player state, ducking log, CalDAV events)
- GET  /status                   — Machine-readable JSON state
- POST /api                      — Music Assistant JSON command API
- PUT  /caldav/{user}/{cal}/{uid}.ics  — CalDAV event upload (RFC 4791)
- REPORT /caldav/{user}/{cal}/   — CalDAV calendar-query returning 207 Multi-Status XML
"""

from __future__ import annotations

import argparse
import html
from datetime import UTC, datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

DEMO_CATALOG: list[dict[str, str]] = [
    {
        "uri": "spotify://track/miles-davis-so-what",
        "name": "Miles Davis — So What (Jazz)",
        "provider": "spotify",
        "keywords": "джаз jazz miles davis саксофон спокойная",
    },
    {
        "uri": "yandex_music://playlist/lofi-work",
        "name": "Яндекс Музыка — Lo-Fi для работы и фокуса",
        "provider": "yandex_music",
        "keywords": "яндекс лоуфай lofi работа фокус фон музыка",
    },
    {
        "uri": "youtube_music://track/interstellar-ost",
        "name": "Hans Zimmer — Interstellar OST (Instrumental)",
        "provider": "youtube_music",
        "keywords": "youtube классика инструментал циммер саундтрек",
    },
    {
        "uri": "local://flac/ambient-office",
        "name": "Local FLAC — Deep Ambient Office",
        "provider": "local",
        "keywords": "локальная flac эмбиент ambient тихая",
    },
]


def create_sandbox_app() -> FastAPI:
    app = FastAPI(title="PrivateDeskAI Integrations Sandbox (Music Assistant + CalDAV)")

    player_state: dict[str, Any] = {
        "player_id": "desk_speaker",
        "is_playing": False,
        "current_uri": None,
        "current_name": "Ничего не играет",
        "track_index": 0,
        "volume_level": 70,
        "history": [],
    }
    caldav_events: dict[str, str] = {}

    def _log_player(event: str) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S")
        player_state["history"].insert(0, f"[{ts} UTC] {event}")
        player_state["history"] = player_state["history"][:30]

    @app.get("/status")
    async def get_status() -> JSONResponse:
        return JSONResponse(
            {
                "music_assistant": player_state,
                "caldav": {
                    "count": len(caldav_events),
                    "uids": list(caldav_events.keys()),
                },
            }
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        hist_html = "".join(
            f"<li><code>{html.escape(h)}</code></li>" for h in player_state["history"]
        )
        ev_html = "".join(
            f"<li><strong>{html.escape(uid)}</strong><pre>{html.escape(ics)}</pre></li>"
            for uid, ics in caldav_events.items()
        )
        status_label = "PLAYING" if player_state["is_playing"] else "PAUSED / STOPPED"
        return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta http-equiv="refresh" content="3">
<title>Sandbox: Music Assistant + CalDAV</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;}}
.card{{border:1px solid #ddd;border-radius:8px;padding:1rem;margin-bottom:1rem;}}
pre{{background:#f6f6f6;padding:0.5rem;overflow-x:auto;font-size:0.85rem;}}</style>
</head><body>
<h1>Sandbox: Music Assistant + CalDAV (127.0.0.1:8095)</h1>
<div class="card">
  <h2>Music Assistant (player: <code>{player_state['player_id']}</code>)</h2>
  <p><strong>Статус:</strong> {status_label} |
     <strong>Громкость:</strong> {player_state['volume_level']}%</p>
  <p><strong>Трек:</strong> {html.escape(str(player_state['current_name']))}
     (<code>{html.escape(str(player_state['current_uri'] or '—'))}</code>)</p>
  <h3>История команд (включая Audio Ducking)</h3>
  <ul>{hist_html or '<li>Команд пока не было</li>'}</ul>
</div>
<div class="card">
  <h2>CalDAV сервер (<code>/caldav/denis/work/</code>) — событий: {len(caldav_events)}</h2>
  <ul>{ev_html or '<li>Событий .ics пока нет</li>'}</ul>
</div>
</body></html>"""

    @app.post("/api")
    async def music_assistant_api(request: Request) -> JSONResponse:
        body = await request.json()
        cmd = str(body.get("command") or "")
        args = body.get("args") or {}

        if cmd == "music/search":
            query = str(args.get("search_query") or "").lower()
            providers = args.get("providers") or []
            matches = [
                t
                for t in DEMO_CATALOG
                if (not providers or t["provider"] in providers)
                and (
                    not query
                    or any(w in t["keywords"] or w in t["name"].lower() for w in query.split())
                )
            ]
            if not matches:
                matches = [
                    t for t in DEMO_CATALOG if not providers or t["provider"] in providers
                ] or DEMO_CATALOG
            _log_player(
                f"music/search query='{query}' providers={providers} -> {len(matches)} hits"
            )
            return JSONResponse({"result": {"tracks": matches}})

        if cmd == "player_queues/play_media":
            uri = str(args.get("media") or "")
            track = next((t for t in DEMO_CATALOG if t["uri"] == uri), None)
            player_state["is_playing"] = True
            player_state["current_uri"] = uri
            player_state["current_name"] = track["name"] if track else uri
            _log_player(f"play_media: {player_state['current_name']}")
            return JSONResponse({"result": "ok"})

        if cmd == "players/get":
            return JSONResponse({"result": {"volume_level": player_state["volume_level"]}})

        if cmd == "players/cmd/volume_set":
            vol = max(0, min(100, int(args.get("volume_level", player_state["volume_level"]))))
            player_state["volume_level"] = vol
            _log_player(f"volume_set -> {vol}%")
            return JSONResponse({"result": "ok"})

        if cmd == "players/cmd/pause":
            player_state["is_playing"] = False
            _log_player("pause")
            return JSONResponse({"result": "ok"})

        if cmd == "players/cmd/play":
            player_state["is_playing"] = True
            if not player_state["current_uri"]:
                t0 = DEMO_CATALOG[0]
                player_state["current_uri"] = t0["uri"]
                player_state["current_name"] = t0["name"]
            _log_player(f"play/resume: {player_state['current_name']}")
            return JSONResponse({"result": "ok"})

        if cmd == "players/cmd/stop":
            player_state["is_playing"] = False
            _log_player("stop")
            return JSONResponse({"result": "ok"})

        if cmd in {"players/cmd/next", "players/cmd/previous"}:
            step = 1 if cmd.endswith("next") else -1
            player_state["track_index"] = (player_state["track_index"] + step) % len(DEMO_CATALOG)
            track = DEMO_CATALOG[player_state["track_index"]]
            player_state["is_playing"] = True
            player_state["current_uri"] = track["uri"]
            player_state["current_name"] = track["name"]
            _log_player(f"{cmd.split('/')[-1]} -> {track['name']}")
            return JSONResponse({"result": "ok"})

        _log_player(f"unknown command: {cmd}")
        return JSONResponse({"result": "ok"})

    @app.api_route("/caldav/{user}/{cal}/{item_name}", methods=["PUT", "DELETE", "GET"])
    async def caldav_item(request: Request, user: str, cal: str, item_name: str) -> Response:
        key = f"{user}/{cal}/{item_name}"
        if request.method == "PUT":
            raw = (await request.body()).decode("utf-8", errors="replace")
            caldav_events[key] = raw
            return Response(status_code=201)
        if request.method == "DELETE":
            caldav_events.pop(key, None)
            return Response(status_code=204)
        if key in caldav_events:
            return Response(content=caldav_events[key], media_type="text/calendar; charset=utf-8")
        return Response(status_code=404)

    @app.api_route("/caldav/{user}/{cal}/", methods=["REPORT", "PROPFIND", "GET"])
    @app.api_route("/caldav/{user}/{cal}", methods=["REPORT", "PROPFIND", "GET"])
    async def caldav_collection(user: str, cal: str) -> Response:
        prefix = f"{user}/{cal}/"
        items = [
            f"""  <D:response>
    <D:href>/caldav/{html.escape(k)}</D:href>
    <D:propstat>
      <D:prop>
        <C:calendar-data>{html.escape(v)}</C:calendar-data>
      </D:prop>
      <D:status>HTTP/1.1 200 OK</D:status>
    </D:propstat>
  </D:response>"""
            for k, v in caldav_events.items()
            if k.startswith(prefix)
        ]
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<D:multistatus xmlns:D="DAV:" xmlns:C="urn:ietf:params:xml:ns:caldav">\n'
            + "\n".join(items)
            + "\n</D:multistatus>"
        )
        return Response(content=xml, status_code=207, media_type="application/xml; charset=utf-8")

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Music Assistant + CalDAV local sandbox.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args()
    uvicorn.run(create_sandbox_app(), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
