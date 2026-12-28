from __future__ import annotations

import re
import wave
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from audio.hardware import MockHardware
from audio.playback import AudioPlayback
from brain.llm_client import LlamaServerClient
from config import AppConfig, AppSection, AudioSection, LlmModelConfig, ModelsSection
from core.events import MeetingSegmentEvent
from main import VoiceAssistantOrchestrator
from storage.db import Database
from voice.diarization.base import SingleSpeakerDiarizer
from voice.stt.base import BaseTranscriber, TranscriptionResult
from voice.tts.base import BaseTts, SynthesizedAudio
from voice.vad import EnergyVad
from voice.wakeword import BaseWakeWordDetector, WakeWordHit
from web.api import create_app

_EXTERNAL_ASSET_RE = re.compile(
    r"""(?:src|href)\s*=\s*["']\s*(?:https?:|//)""",
    flags=re.IGNORECASE,
)


class DummyWakeWord(BaseWakeWordDetector):
    def process_frame(self, samples: np.ndarray) -> WakeWordHit | None:
        return None


class DummyStt(BaseTranscriber):
    def transcribe_array(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(text="тест", duration_sec=1.0, elapsed_sec=0.01, engine="dummy")


class DummyTts(BaseTts):
    def synthesize(self, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(160, dtype=np.float32), sample_rate=16000)


def _build_test_app(tmp_path: Path):
    cfg = AppConfig(
        app=AppSection(data_dir=tmp_path),
        audio=AudioSection(sample_rate=16000, frame_ms=32),
        models=ModelsSection(llm=LlmModelConfig(base_url="http://127.0.0.1:8081/v1")),
    )
    llm = LlamaServerClient(
        cfg.models.llm,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"choices": []})),
    )
    orch = VoiceAssistantOrchestrator(
        cfg,
        db=Database(tmp_path / "web.db"),
        hardware=MockHardware(),
        playback=AudioPlayback(cfg.audio, sink=lambda _s, _sr: None),
        wakeword=DummyWakeWord(),
        vad=EnergyVad(),
        stt=DummyStt(),
        diarizer=SingleSpeakerDiarizer(),
        tts=DummyTts(),
        llm_client=llm,
    )

    # Seed one meeting with real WAV audio + speakers + segments + summary
    wav_path = tmp_path / "audio" / "sample.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(4000, dtype="<i2").tobytes())

    meeting = orch.repo.create_meeting(
        title="Планёрка по MVP",
        started_at="2026-12-24T10:00:00+03:00",
        audio_path=str(wav_path),
        audio_mode="dual_channel",
        status="ready",
    )
    orch.repo.update_meeting(
        meeting.id,
        duration_sec=120,
        summary_json={
            "title": "Планёрка по MVP",
            "executive_summary": "Утвердили план Спринта 2.",
            "topics": [{"topic": "HTMX UI", "summary": "Делаем Zero-CDN интерфейс."}],
            "decisions": ["Использовать локальные htmx.min.js и pico.min.css"],
            "action_items": [],
            "open_questions": [],
        },
        summary_md="## Резюме\n\nУтвердили план Спринта 2.",
    )
    orch.repo.add_segment(
        meeting.id,
        speaker_key="Room_1",
        channel="room",
        start_ms=1500,
        end_ms=4200,
        raw_text="Запускаем Zero-CDN интерфейс.",
    )
    orch.repo.create_action_item(
        title="Проверить Range-стриминг аудио",
        assignee="Денис",
        meeting_id=meeting.id,
    )

    app = create_app(orch)
    return app, orch, meeting.id, wav_path


def test_zero_cdn_and_all_html_pages_and_vendor_assets(tmp_path: Path) -> None:
    app, _orch, meeting_id, _wav = _build_test_app(tmp_path)
    client = TestClient(app)

    # Local vendor assets must be served directly without external CDN
    for asset in (
        "/static/vendor/htmx.min.js",
        "/static/vendor/ws.js",
        "/static/vendor/pico.min.css",
        "/static/app.css",
    ):
        resp = client.get(asset)
        assert resp.status_code == 200
        assert len(resp.content) > 100

    # Every HTML page must render 200 OK with ZERO external script/link/img URLs
    for page in (
        "/",
        "/meetings",
        f"/meetings/{meeting_id}",
        "/calendar",
        "/notes",
        "/glossary",
        "/privacy",
    ):
        resp = client.get(page)
        assert resp.status_code == 200, f"Failed on {page}"
        assert _EXTERNAL_ASSET_RE.search(resp.text) is None, f"External CDN URL found in {page}!"
        assert "/static/vendor/htmx.min.js" in resp.text
        assert "/static/vendor/pico.min.css" in resp.text


def test_meeting_speaker_rename_audio_range_and_md_export(tmp_path: Path) -> None:
    app, _orch, meeting_id, wav_path = _build_test_app(tmp_path)
    client = TestClient(app)

    # 1. Rename speaker via HTMX PATCH
    patch_resp = client.patch(
        f"/api/meetings/{meeting_id}/speakers/Room_1",
        data={"display_name": "Иван Петров"},
        headers={"HX-Request": "true"},
    )
    assert patch_resp.status_code == 200
    assert "Иван Петров" in patch_resp.text
    assert 'hx-swap-oob="outerHTML"' in patch_resp.text

    # Verify REST GET reflects renamed speaker
    detail = client.get(f"/api/meetings/{meeting_id}").json()
    assert detail["speakers"][0]["display_name"] == "Иван Петров"
    assert detail["segments"][0]["display_name"] == "Иван Петров"
    assert detail["meeting"]["participants"] == ["Иван Петров"]

    # 2. HTTP Range streaming on /api/meetings/{id}/audio
    raw_bytes = wav_path.read_bytes()
    full_resp = client.get(f"/api/meetings/{meeting_id}/audio")
    assert full_resp.status_code == 200
    assert full_resp.headers["accept-ranges"] == "bytes"
    assert full_resp.content == raw_bytes

    partial_resp = client.get(
        f"/api/meetings/{meeting_id}/audio",
        headers={"Range": "bytes=0-99"},
    )
    assert partial_resp.status_code == 206
    assert partial_resp.headers["content-range"] == f"bytes 0-99/{len(raw_bytes)}"
    assert len(partial_resp.content) == 100
    assert partial_resp.content == raw_bytes[:100]

    # 3. Markdown export
    md_resp = client.get(f"/api/meetings/{meeting_id}/export.md")
    assert md_resp.status_code == 200
    assert "text/markdown" in md_resp.headers["content-type"]
    assert "# Планёрка по MVP" in md_resp.text
    assert "Иван Петров" in md_resp.text
    assert "Запускаем Zero-CDN интерфейс." in md_resp.text


def test_hardware_notes_glossary_action_items_and_ws_live(tmp_path: Path) -> None:
    app, orch, _meeting_id, _wav = _build_test_app(tmp_path)
    client = TestClient(app)

    # Hardware toggles
    r_mute = client.post("/api/hardware/toggle_mute")
    assert r_mute.status_code == 200 and r_mute.json()["muted"] is True
    r_off = client.post("/api/hardware/toggle_offline")
    assert r_off.status_code == 200 and r_off.json()["offline"] is True

    # Notes CRUD
    note = client.post(
        "/api/notes",
        json={"title": "Заметка", "content": "Текст", "tags": ["тест"]},
    ).json()
    assert len(client.get("/api/notes").json()["items"]) == 1
    assert client.delete(f"/api/notes/{note['id']}").json()["deleted"] is True

    # Glossary CRUD
    term = client.post(
        "/api/glossary",
        json={"canonical": "Kubernetes", "aliases": ["кубер"], "category": "term"},
    ).json()
    assert term["canonical"] == "Kubernetes"
    assert len(client.get("/api/glossary").json()["items"]) == 1
    assert client.delete(f"/api/glossary/{term['id']}").json()["deleted"] is True

    # Action item completion
    items = client.get("/api/action-items").json()["items"]
    patched = client.patch(f"/api/action-items/{items[0]['id']}", json={"status": "done"}).json()
    assert patched["status"] == "done"

    # Privacy audit endpoint
    assert client.get("/api/privacy/audit").json()["items"] == []

    # Live WebSocket JSON + HTMX OOB push
    with (
        TestClient(app) as ws_client,
        ws_client.websocket_connect("/ws/live?mode=json") as ws_json,
        ws_client.websocket_connect("/ws/live?mode=htmx") as ws_htmx,
    ):
        assert ws_client.portal is not None
        ws_client.portal.call(
            orch.event_bus.publish,
            MeetingSegmentEvent(
                meeting_id="m-live",
                segment_id=1,
                seq_num=1,
                speaker_key="Room_1",
                display_name="Иван",
                channel="room",
                start_ms=5000,
                end_ms=7000,
                text="Живая реплика в WebSocket",
            ),
        )
        json_msg = ws_json.receive_json()
        assert json_msg["type"] == "MeetingSegmentEvent"
        assert json_msg["payload"]["text"] == "Живая реплика в WebSocket"

        htmx_msg = ws_htmx.receive_text()
        assert 'id="live-transcript"' in htmx_msg
        assert "hx-swap-oob" in htmx_msg
        assert "Живая реплика в WebSocket" in htmx_msg


def test_calendar_timers_and_interactive_command_tester_ui(tmp_path: Path) -> None:
    app, orch, _meeting_id, _wav = _build_test_app(tmp_path)
    client = TestClient(app)

    # 1. Interactive command tester executes FastRouter timer command & updates timers/status OOB
    cmd_resp = client.post(
        "/api/assistant/command",
        data={"text": "поставь таймер на 15 секунд"},
        headers={"HX-Request": "true"},
    )
    assert cmd_resp.status_code == 200
    assert "fast_router" in cmd_resp.text
    assert "Поставил таймер на 15 секунд." in cmd_resp.text
    assert 'id="timers-list" hx-swap-oob="outerHTML"' in cmd_resp.text

    timers = client.get("/api/timers").json()["items"]
    assert len(timers) == 1
    assert timers[0]["status"] == "active"

    # Cancel timer via API
    del_t = client.delete(f"/api/timers/{timers[0]['id']}")
    assert del_t.status_code == 200 and del_t.json()["cancelled"] is True

    # 2. Local calendar CRUD via REST & HTMX
    ev = client.post(
        "/api/calendar",
        json={
            "summary": "Синк с командой",
            "start_iso": "2026-12-29T15:00:00+03:00",
            "duration_minutes": 45,
            "attendees": ["Иван", "Мария"],
        },
    ).json()
    assert ev["summary"] == "Синк с командой"
    assert ev["source"] == "local"

    cal_page = client.get("/calendar")
    assert cal_page.status_code == 200
    assert "Синк с командой" in cal_page.text

    assert client.delete(f"/api/calendar/{ev['id']}").json()["deleted"] is True

    # 3. Volume command updates status_bar volume_percent
    vol_resp = client.post("/api/assistant/command", json={"text": "громкость 35%"})
    assert vol_resp.status_code == 200
    assert client.get("/api/status").json()["volume_percent"] == 35


def test_meeting_audio_upload_and_inbox_import(tmp_path: Path) -> None:
    app, _orch, _meeting_id, wav_path = _build_test_app(tmp_path)
    client = TestClient(app)

    # 1. Browser file upload via POST /api/meetings/upload
    raw_wav = wav_path.read_bytes()
    up_resp = client.post(
        "/api/meetings/upload",
        data={"title": "Загруженный созвон"},
        files={"file": ("call_demo.wav", raw_wav, "audio/wav")},
    )
    assert up_resp.status_code == 200
    created = up_resp.json()
    assert created["title"] == "Загруженный созвон"
    assert Path(created["audio_path"]).exists()

    # 2. Import existing file from data/inbox_meetings via POST /api/meetings/import-inbox
    imp_resp = client.post(
        "/api/meetings/import-inbox",
        json={"filename": "call_demo.wav", "title": "Из папки inbox"},
    )
    assert imp_resp.status_code == 200
    assert imp_resp.json()["title"] == "Из папки inbox"

    # /meetings page lists inbox files and remains Zero-CDN
    page = client.get("/meetings")
    assert page.status_code == 200
    assert "call_demo.wav" in page.text
    assert _EXTERNAL_ASSET_RE.search(page.text) is None
