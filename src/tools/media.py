from __future__ import annotations

import logging
import uuid
from typing import Any

import httpx

from config import MusicAssistantIntegrationConfig
from core.privacy_gate import OfflineModeBlockedError, PrivacyGate, PrivacyPolicyBlockedError

logger = logging.getLogger(__name__)


class MediaControlTool:
    """Music Assistant HTTP API controller with audio ducking, routed via PrivacyGate."""

    def __init__(
        self,
        config: MusicAssistantIntegrationConfig,
        *,
        privacy_gate: PrivacyGate,
    ) -> None:
        self.config = config
        self.privacy_gate = privacy_gate
        self._saved_volume_before_duck: int | None = None
        self._last_known_volume: int = 60

    @property
    def is_enabled(self) -> bool:
        return bool(self.config.enabled and self.config.base_url)

    def _api_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/api"

    async def _send_command(
        self,
        command: str,
        args: dict[str, Any] | None = None,
        *,
        action_label: str = "control_media",
    ) -> dict[str, Any]:
        payload = {
            "message_id": str(uuid.uuid4()),
            "command": command,
            "args": args or {},
        }
        try:
            resp = await self.privacy_gate.request(
                module="music_assistant",
                action=action_label,
                method="POST",
                url=self._api_url(),
                payload_preview=f"{command} {args or {}}",
                json=payload,
            )
        except OfflineModeBlockedError:
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: внешний сервер Music Assistant заблокирован.",
            }
        except PrivacyPolicyBlockedError as exc:
            return {"ok": False, "error": str(exc)}
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"Music Assistant недоступен: {exc}"}

        if resp.status_code != 200:
            return {"ok": False, "error": f"Music Assistant вернул статус {resp.status_code}."}

        try:
            data = resp.json()
        except ValueError:
            data = {}
        return {"ok": True, "result": data.get("result", data)}

    async def apply_ducking(self, target_scale: float) -> None:
        """Duck or restore Music Assistant player volume when listening for voice commands.

        Called by AudioPlayback.set_ducked(True/False):
        - target_scale < 1.0 -> save current volume and lower to int(saved * target_scale).
        - target_scale >= 1.0 -> restore previously saved volume.
        """
        if not self.is_enabled or not self.config.default_player_id:
            return

        player_id = self.config.default_player_id
        if target_scale < 1.0:
            if self._saved_volume_before_duck is None:
                # Query player volume if available; fall back to last known volume
                state = await self._send_command(
                    "players/get",
                    {"player_id": player_id},
                    action_label="duck_read_volume",
                )
                current_vol = self._last_known_volume
                if state.get("ok") and isinstance(state.get("result"), dict):
                    vol = state["result"].get("volume_level")
                    if isinstance(vol, (int, float)):
                        current_vol = max(0, min(100, int(round(vol))))
                self._saved_volume_before_duck = current_vol

            ducked_vol = max(0, min(100, int(round(self._saved_volume_before_duck * target_scale))))
            await self._send_command(
                "players/cmd/volume_set",
                {"player_id": player_id, "volume_level": ducked_vol},
                action_label="audio_duck",
            )
        elif self._saved_volume_before_duck is not None:
            restore_vol = self._saved_volume_before_duck
            self._saved_volume_before_duck = None
            await self._send_command(
                "players/cmd/volume_set",
                {"player_id": player_id, "volume_level": restore_vol},
                action_label="audio_unduck",
            )

    async def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self.is_enabled:
            return {"ok": False, "error": "Интеграция Music Assistant отключена в config.yaml."}

        player_id = str(args.get("player_id") or self.config.default_player_id).strip()
        if not player_id:
            return {"ok": False, "error": "Не указан default_player_id для Music Assistant."}

        action = str(args.get("action") or "")

        if action == "play":
            query = str(args.get("query") or "").strip()
            provider = str(args.get("provider") or "auto")
            if not query:
                return await self._send_command(
                    "players/cmd/play", {"player_id": player_id}, action_label="play_stream"
                )
            search_args: dict[str, Any] = {"search_query": query, "limit": 5}
            if provider != "auto":
                search_args["providers"] = [provider]
            search_res = await self._send_command(
                "music/search",
                search_args,
                action_label="search_music",
            )
            if not search_res.get("ok"):
                return search_res

            media_uri = self._extract_first_media_uri(search_res.get("result"))
            if not media_uri:
                return {"ok": False, "error": f"Ничего не найдено по запросу '{query}'."}

            play_res = await self._send_command(
                "player_queues/play_media",
                {"queue_id": player_id, "media": media_uri},
                action_label="play_stream",
            )
            if not play_res.get("ok"):
                return play_res
            return {"ok": True, "action": "play", "query": query, "media_uri": media_uri}

        simple_map = {
            "pause": "players/cmd/pause",
            "resume": "players/cmd/play",
            "stop": "players/cmd/stop",
            "next": "players/cmd/next",
            "previous": "players/cmd/previous",
        }
        if action in simple_map:
            res = await self._send_command(
                simple_map[action],
                {"player_id": player_id},
                action_label=f"media_{action}",
            )
            return {**res, "action": action}

        if action == "set_volume":
            raw_vol = args.get("volume_percent")
            if raw_vol is None:
                return {"ok": False, "error": "Для set_volume нужно указать volume_percent."}
            vol = max(0, min(100, int(raw_vol)))
            self._last_known_volume = vol
            res = await self._send_command(
                "players/cmd/volume_set",
                {"player_id": player_id, "volume_level": vol},
                action_label="set_volume",
            )
            return {**res, "action": "set_volume", "volume_percent": vol}

        if action in {"volume_up", "volume_down"}:
            delta = 15 if action == "volume_up" else -15
            state = await self._send_command(
                "players/get", {"player_id": player_id}, action_label="read_volume"
            )
            cur = self._last_known_volume
            if state.get("ok") and isinstance(state.get("result"), dict):
                lvl = state["result"].get("volume_level")
                if isinstance(lvl, (int, float)):
                    cur = max(0, min(100, int(round(lvl))))
            new_vol = max(0, min(100, cur + delta))
            self._last_known_volume = new_vol
            res = await self._send_command(
                "players/cmd/volume_set",
                {"player_id": player_id, "volume_level": new_vol},
                action_label=action,
            )
            return {**res, "action": action, "volume_percent": new_vol}

        if action == "status":
            state = await self._send_command(
                "players/get", {"player_id": player_id}, action_label="media_status"
            )
            if not state.get("ok"):
                return state
            info = state.get("result") if isinstance(state.get("result"), dict) else {}
            cur_media = info.get("current_media") or info.get("media") or info.get("state")
            title = ""
            if isinstance(cur_media, dict):
                title = str(cur_media.get("title") or cur_media.get("uri") or "").strip()
            elif isinstance(cur_media, str) and cur_media not in {"idle", "paused", "playing", ""}:
                title = cur_media
            vol = info.get("volume_level", self._last_known_volume)
            if title:
                spoken = f"Сейчас играет {title}, громкость {int(round(float(vol)))}%."
            elif info.get("state") == "playing":
                spoken = f"Музыка сейчас воспроизводится, громкость {int(round(float(vol)))}%."
            else:
                spoken = (
                    f"Сейчас музыка не воспроизводится, громкость {int(round(float(vol)))}%."
                )
            return {"ok": True, "action": "status", "player": info, "spoken_summary": spoken}

        return {"ok": False, "error": f"Неизвестное действие control_media: {action}"}

    @staticmethod
    def _extract_first_media_uri(search_result: Any) -> str | None:
        if isinstance(search_result, dict):
            for key in ("tracks", "playlists", "albums", "artists", "radio"):
                items = search_result.get(key)
                if isinstance(items, list) and items:
                    first = items[0]
                    if isinstance(first, dict) and first.get("uri"):
                        return str(first["uri"])
            if search_result.get("uri"):
                return str(search_result["uri"])
        elif isinstance(search_result, list) and search_result:
            first = search_result[0]
            if isinstance(first, dict) and first.get("uri"):
                return str(first["uri"])
        return None
