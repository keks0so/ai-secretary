from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from config import AppSection
from core.privacy_gate import OfflineModeBlockedError, PrivacyGate, PrivacyPolicyBlockedError
from storage.repositories import StorageRepository

logger = logging.getLogger(__name__)

# WMO Weather interpretation codes -> natural Russian phrases
_WMO_RU: dict[int, str] = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "изморозь и туман",
    51: "слабая морось",
    53: "морось",
    55: "сильная морось",
    56: "ледяная морось",
    57: "сильная ледяная морось",
    61: "небольшой дождь",
    63: "дождь",
    65: "сильный дождь",
    66: "ледяной дождь",
    67: "сильный ледяной дождь",
    71: "небольшой снег",
    73: "снег",
    75: "сильный снег",
    77: "снежная крупа",
    80: "кратковременный дождь",
    81: "ливень",
    82: "сильный ливень",
    85: "небольшой снегопад",
    86: "сильный снегопад",
    95: "гроза",
    96: "гроза с градом",
    99: "сильная гроза с градом",
}

_CACHE_TTL_SEC = 15 * 60

# Common Russian prepositional/colloquial city forms -> nominative for Open-Meteo Geocoding
_RU_CITY_NOMINATIVE: dict[str, str] = {
    "москве": "Москва",
    "санкт-петербурге": "Санкт-Петербург",
    "петербурге": "Санкт-Петербург",
    "питере": "Санкт-Петербург",
    "казани": "Казань",
    "екатеринбурге": "Екатеринбург",
    "новосибирске": "Новосибирск",
    "нижнем новгороде": "Нижний Новгород",
    "краснодаре": "Краснодар",
    "самаре": "Самара",
    "воронеже": "Воронеж",
    "перми": "Пермь",
    "уфе": "Уфа",
    "тюмени": "Тюмень",
    "ростове": "Ростов-на-Дону",
    "ростове-на-дону": "Ростов-на-Дону",
    "набережных челнах": "Набережные Челны",
    "великом новгороде": "Великий Новгород",
    "новом уренгое": "Новый Уренгой",
    "калининграде": "Калининград",
    "владивостоке": "Владивосток",
    "минске": "Минск",
    "ереване": "Ереван",
    "белграде": "Белград",
    "дубае": "Дубай",
    "берлине": "Берлин",
    "мюнхене": "Мюнхен",
    "нюрнберге": "Нюрнберг",
}


def normalize_russian_city_query(city: str) -> list[str]:
    """Return candidate nominative city spellings for Russian inflected forms."""
    cleaned = city.strip().strip(".,!?«»\"")
    if not cleaned:
        return []
    low = cleaned.lower().replace("ё", "е")
    if low in _RU_CITY_NOMINATIVE:
        return [_RU_CITY_NOMINATIVE[low]]
    candidates = [cleaned]
    if low.endswith("е") and len(cleaned) >= 4:
        candidates.append(cleaned[:-1])
        candidates.append(cleaned[:-1] + "а")
    elif low.endswith("и") and len(cleaned) >= 4:
        candidates.append(cleaned[:-1] + "ь")
    return candidates


def _describe_wmo(code: Any) -> str:
    try:
        return _WMO_RU.get(int(code), "переменная погода")
    except (TypeError, ValueError):
        return "переменная погода"


def _fmt_temp(value: float) -> str:
    rounded = int(round(value))
    if rounded > 0:
        return f"+{rounded}°C"
    return f"{rounded}°C"


class WeatherTool:
    """Real-time weather & device city resolution via Open-Meteo + PrivacyGate."""

    GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    IP_GEO_URL = "https://ipwho.is/"

    def __init__(
        self,
        app_config: AppSection,
        *,
        repository: StorageRepository,
        privacy_gate: PrivacyGate,
    ) -> None:
        self.app_config = app_config
        self.repo = repository
        self.privacy_gate = privacy_gate

    def get_saved_location(self) -> dict[str, Any] | None:
        saved = self.repo.get_setting("device_location")
        if isinstance(saved, dict) and saved.get("city") and saved.get("lat") is not None:
            return saved
        if (
            self.app_config.location_city
            and self.app_config.location_lat is not None
            and self.app_config.location_lon is not None
        ):
            return {
                "city": self.app_config.location_city,
                "lat": float(self.app_config.location_lat),
                "lon": float(self.app_config.location_lon),
                "source": "config",
            }
        return None

    async def geocode_city(self, city: str) -> dict[str, Any] | None:
        for candidate in normalize_russian_city_query(city):
            resp = await self.privacy_gate.request(
                module="location",
                action="geocode_city",
                method="GET",
                url=self.GEOCODE_URL,
                payload_preview=f"geocode: {candidate}",
                params={"name": candidate, "count": 1, "language": "ru", "format": "json"},
            )
            if resp.status_code != 200:
                continue
            results = resp.json().get("results") or []
            if results:
                top = results[0]
                return {
                    "city": str(top.get("name") or candidate),
                    "country": str(top.get("country") or ""),
                    "lat": float(top["latitude"]),
                    "lon": float(top["longitude"]),
                }
        return None

    async def set_location_by_city(self, city: str) -> dict[str, Any]:
        cleaned = city.strip().strip(".,!?«»\"")
        if not cleaned:
            return {"ok": False, "error": "Укажите название города."}
        try:
            geo = await self.geocode_city(cleaned)
        except OfflineModeBlockedError:
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: определение координат города заблокировано.",
            }
        except (PrivacyPolicyBlockedError, httpx.HTTPError) as exc:
            return {"ok": False, "error": str(exc)}

        if geo is None:
            return {"ok": False, "error": f"Не удалось найти город «{cleaned}»."}

        loc = {**geo, "source": "manual"}
        self.repo.set_setting("device_location", loc)
        return {
            "ok": True,
            "location": loc,
            "spoken_summary": f"Сохранил ваш город: {loc['city']}.",
        }

    async def _detect_location_via_ip(self) -> dict[str, Any] | None:
        resp = await self.privacy_gate.request(
            module="location",
            action="ip_geolocation",
            method="GET",
            url=self.IP_GEO_URL,
            payload_preview="auto-detect city by IP",
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not data.get("success", True) or data.get("latitude") is None:
            return None
        city_en = str(data.get("city") or "").strip()
        lat = float(data["latitude"])
        lon = float(data["longitude"])
        city_ru = city_en
        # Try translating city name to Russian via Open-Meteo geocoding for natural TTS
        if city_en:
            try:
                ru_geo = await self.geocode_city(city_en)
                if ru_geo and ru_geo.get("city"):
                    city_ru = ru_geo["city"]
            except Exception:
                pass
        loc = {
            "city": city_ru or "текущая локация",
            "country": str(data.get("country") or ""),
            "lat": lat,
            "lon": lon,
            "source": "ip_auto",
        }
        self.repo.set_setting("device_location", loc)
        return loc

    async def _resolve_location(
        self, explicit_city: str | None
    ) -> tuple[dict[str, Any] | None, str | None]:
        if explicit_city:
            geo = await self.geocode_city(explicit_city)
            if geo is None:
                return None, f"Не нашёл город «{explicit_city}»."
            return {**geo, "source": "query"}, None

        saved = self.get_saved_location()
        if saved is not None:
            return saved, None

        if self.app_config.location_city:
            geo = await self.geocode_city(self.app_config.location_city)
            if geo is not None:
                loc = {**geo, "source": "config"}
                self.repo.set_setting("device_location", loc)
                return loc, None

        detected = await self._detect_location_via_ip()
        if detected is not None:
            return detected, None

        return None, (
            "Не удалось определить ваш город. Скажите «мой город» и название города "
            "или укажите его в веб-интерфейсе."
        )

    async def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        explicit_city = str(args.get("city") or "").strip() or None
        day = str(args.get("day") or "now").lower()
        if day not in {"now", "today", "tomorrow"}:
            day = "now"
        raw_ahead = args.get("days_ahead")
        days_ahead: int | None = None
        if raw_ahead is not None:
            try:
                days_ahead = max(0, min(6, int(raw_ahead)))
            except (TypeError, ValueError):
                days_ahead = None
        if days_ahead is None and day == "tomorrow":
            days_ahead = 1

        try:
            loc, loc_err = await self._resolve_location(explicit_city)
        except OfflineModeBlockedError:
            return {
                "ok": False,
                "blocked_offline": True,
                "error": "Включён офлайн-режим: запрос погоды заблокирован PrivacyGate.",
            }
        except (PrivacyPolicyBlockedError, httpx.HTTPError) as exc:
            return {"ok": False, "error": f"Ошибка определения города: {exc}"}

        if loc is None:
            return {"ok": False, "error": loc_err or "Город не задан."}

        lat = float(loc["lat"])
        lon = float(loc["lon"])
        city = str(loc["city"])
        cache_key = f"weather_cache:{lat:.2f},{lon:.2f}"
        cached = self.repo.get_setting(cache_key)
        weather_data: dict[str, Any] | None = None
        if (
            isinstance(cached, dict)
            and (time.time() - float(cached.get("fetched_at", 0))) < _CACHE_TTL_SEC
        ):
            cand = cached.get("data")
            # Ensure cached payload covers requested days_ahead
            daily_codes = (
                (cand.get("daily") or {}).get("weather_code") or []
                if isinstance(cand, dict)
                else []
            )
            if days_ahead is None or days_ahead < len(daily_codes):
                weather_data = cand

        if weather_data is None:
            try:
                resp = await self.privacy_gate.request(
                    module="weather",
                    action="get_weather",
                    method="GET",
                    url=self.FORECAST_URL,
                    payload_preview=f"open-meteo: {city} ({lat:.2f}, {lon:.2f})",
                    params={
                        "latitude": round(lat, 4),
                        "longitude": round(lon, 4),
                        "current": (
                            "temperature_2m,apparent_temperature,"
                            "relative_humidity_2m,weather_code,wind_speed_10m"
                        ),
                        "daily": (
                            "weather_code,temperature_2m_max,temperature_2m_min,"
                            "precipitation_probability_max"
                        ),
                        "wind_speed_unit": "ms",
                        "timezone": "auto",
                        "forecast_days": 7,
                    },
                )
            except OfflineModeBlockedError:
                return {
                    "ok": False,
                    "blocked_offline": True,
                    "error": "Включён офлайн-режим: запрос погоды заблокирован PrivacyGate.",
                }
            except (PrivacyPolicyBlockedError, httpx.HTTPError) as exc:
                return {"ok": False, "error": f"Не удалось получить погоду: {exc}"}

            if resp.status_code != 200:
                return {"ok": False, "error": f"Open-Meteo вернул статус {resp.status_code}."}
            weather_data = resp.json()
            self.repo.set_setting(cache_key, {"fetched_at": time.time(), "data": weather_data})

        spoken = self._build_spoken_summary(
            city,
            weather_data,
            day=day,
            days_ahead=days_ahead,
            source=loc.get("source", ""),
        )
        return {
            "ok": True,
            "city": city,
            "location_source": loc.get("source", ""),
            "day": day,
            "days_ahead": days_ahead,
            "current": weather_data.get("current", {}),
            "daily": weather_data.get("daily", {}),
            "spoken_summary": spoken,
        }

    @staticmethod
    def _build_spoken_summary(
        city: str,
        data: dict[str, Any],
        *,
        day: str,
        days_ahead: int | None = None,
        source: str,
    ) -> str:
        prefix = (
            f"По автоопределению в городе {city}"
            if source == "ip_auto"
            else f"В городе {city}"
        )
        effective_ahead = (
            days_ahead if days_ahead is not None else (1 if day == "tomorrow" else None)
        )
        if effective_ahead is not None and effective_ahead >= 1:
            daily = data.get("daily") or {}
            t_max_arr = daily.get("temperature_2m_max") or []
            t_min_arr = daily.get("temperature_2m_min") or []
            code_arr = daily.get("weather_code") or []
            precip_arr = daily.get("precipitation_probability_max") or []
            time_arr = daily.get("time") or []
            idx = min(effective_ahead, max(0, len(code_arr) - 1))
            t_max = t_max_arr[idx] if idx < len(t_max_arr) else None
            t_min = t_min_arr[idx] if idx < len(t_min_arr) else None
            code = code_arr[idx] if idx < len(code_arr) else None
            precip = precip_arr[idx] if idx < len(precip_arr) else None
            date_label = time_arr[idx] if idx < len(time_arr) else ""
            cond = _describe_wmo(code)
            if effective_ahead == 1:
                when_phrase = "завтра"
            elif effective_ahead == 2:
                when_phrase = "послезавтра"
            elif date_label:
                when_phrase = f"на {date_label}"
            else:
                when_phrase = f"через {effective_ahead} дн."
            parts = [f"{prefix} {when_phrase} ожидается {cond}."]
            if t_min is not None and t_max is not None:
                parts.append(f"Температура от {_fmt_temp(t_min)} до {_fmt_temp(t_max)}.")
            if precip is not None:
                parts.append(f"Вероятность осадков {int(round(precip))}%.")
            return " ".join(parts)

        cur = data.get("current") or {}
        temp = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        wind = cur.get("wind_speed_10m")
        cond = _describe_wmo(cur.get("weather_code"))
        parts = [f"{prefix} сейчас {cond}."]
        if temp is not None:
            if feels is not None and abs(float(temp) - float(feels)) >= 2.0:
                parts.append(f"Температура {_fmt_temp(temp)}, ощущается как {_fmt_temp(feels)}.")
            else:
                parts.append(f"Температура {_fmt_temp(temp)}.")
        if wind is not None:
            parts.append(f"Ветер {int(round(float(wind)))} м/с.")
        if source == "ip_auto":
            parts.append("Если город определился неверно, скажите: мой город и название города.")
        return " ".join(parts)
