from __future__ import annotations

from typing import Any

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_note",
            "description": "Сохранить новую личную заметку, мысль или идею пользователя в локальную базу.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Короткий заголовок заметки (3–7 слов).",
                    },
                    "content": {
                        "type": "string",
                        "description": "Полный текст заметки.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1–3 тега в нижнем регистре, например ['проект-альфа', 'идея'].",
                    },
                },
                "required": ["title", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": (
                "Поиск и просмотр локальной памяти пользователя: ПРОШЕДШИХ записанных встреч, "
                "глав, протоколов, заметок и задач (НЕ расписание будущих встреч — для "
                "запланированных/предстоящих событий используй `list_calendar_events`). "
                "ВСЕГДА вызывай `search_memory` на любые вопросы о клиентах, проектах, "
                "прошедших договорённостях, условиях, системах, цифрах, заметках или "
                "записанных встречах (даже если слово «встреча» не произнесено явно). "
                "Для «крайней» / «последней» / «недавней» записанной встречи, списка заметок "
                "или последних задач передавай sort_by='newest'. Для поиска по теме, системе, "
                "человеку или условию — sort_by='relevance' с конкретным query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Поисковый запрос на языке пользователя "
                            "(опционально при sort_by='newest')."
                        ),
                    },
                    "source_filter": {
                        "type": "string",
                        "enum": ["all", "meetings", "notes", "action_items"],
                        "description": (
                            "Выбирай точно: 'meetings' для встреч/протоколов, 'notes' для заметок, "
                            "'action_items' для задач, 'all' только для общего поиска по всей памяти."
                        ),
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevance", "newest"],
                        "description": (
                            "'newest' — от самых свежих по дате (для «крайней/последней» "
                            "встречи или списка заметок); 'relevance' — гибридный поиск по смыслу."
                        ),
                    },
                    "date_from": {
                        "type": "string",
                        "description": "Опциональная нижняя граница даты в формате YYYY-MM-DD.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "Количество записей/фрагментов (по умолчанию 5).",
                    },
                },
                "required": ["source_filter", "sort_by"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_action_items",
            "description": (
                "Создать, просмотреть или закрыть задачу (action item). "
                "Для action='complete' достаточно передать название или ключевые слова задачи "
                "в поле title (UUID task_id знать необязательно)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["create", "list_open", "complete"],
                    },
                    "title": {
                        "type": "string",
                        "description": (
                            "Формулировка задачи (для create) или ключевые слова названия "
                            "(для complete, если task_id неизвестен)."
                        ),
                    },
                    "assignee": {
                        "type": "string",
                        "description": "Имя ответственного, если указано.",
                    },
                    "due_date": {
                        "type": "string",
                        "description": "Срок выполнения в ISO-8601 (YYYY-MM-DD или YYYY-MM-DDTHH:MM).",
                    },
                    "task_id": {
                        "type": "string",
                        "description": "Опциональный UUID задачи (для action='complete').",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Создать встречу или событие в календаре пользователя (CalDAV).",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Название встречи.",
                    },
                    "start_iso": {
                        "type": "string",
                        "description": "Начало встречи в ISO-8601 с таймзоной, например 2026-12-25T15:00:00+03:00.",
                    },
                    "duration_minutes": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 480,
                        "description": "Длительность в минутах (по умолчанию 60).",
                    },
                    "description": {
                        "type": "string",
                        "description": "Дополнительные детали или повестка.",
                    },
                    "attendees": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Имена или email участников.",
                    },
                },
                "required": ["summary", "start_iso"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_calendar_events",
            "description": (
                "Получить расписание ЗАПЛАНИРОВАННЫХ / предстоящих встреч и событий из "
                "календаря за указанный период (на сегодня, завтра, эту неделю, проверку "
                "свободного времени). Всегда выбирай этот инструмент вместо `search_memory`, "
                "когда пользователь спрашивает о запланированных будущих встречах или расписании."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Начало диапазона (YYYY-MM-DD).",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Конец диапазона включительно (YYYY-MM-DD).",
                    },
                },
                "required": ["start_date", "end_date"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_calendar_event",
            "description": "Удалить или отменить запланированную встречу из календаря по названию.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Название или ключевые слова встречи для удаления.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Опциональная дата встречи (YYYY-MM-DD).",
                    },
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_meeting_recording",
            "description": "Управлять режимом записи и транскрибации переговоров.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["start", "stop", "status"],
                    },
                    "title": {
                        "type": "string",
                        "description": "Опциональное название встречи при старте записи.",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_timer",
            "description": "Поставить, проверить или отменить локальный таймер / напоминание.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["set", "list", "cancel"],
                    },
                    "duration_seconds": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Длительность в секундах (для action='set' без точного времени).",
                    },
                    "trigger_at_iso": {
                        "type": "string",
                        "description": "Точное время срабатывания в ISO-8601 (для напоминания на конкретный час).",
                    },
                    "label": {
                        "type": "string",
                        "description": "Название таймера или текст напоминания.",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Узнать точную текущую погоду или прогноз на ближайшие 7 дней (Open-Meteo API). "
                "Если пользователь не назвал город — НЕ подставляй Москву, оставь city пустым, "
                "чтобы использовался настроенный или автоматически определённый город устройства."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Название города (только если пользователь явно назвал его).",
                    },
                    "day": {
                        "type": "string",
                        "enum": ["now", "today", "tomorrow"],
                        "description": "На когда нужен прогноз: now (сейчас), today или tomorrow.",
                    },
                    "days_ahead": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 6,
                        "description": (
                            "Смещение в днях от сегодня (0=сегодня, 1=завтра, 2=послезавтра, "
                            "до 6 дней вперёд — используй для конкретных дней недели)."
                        ),
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_device_location",
            "description": "Сохранить текущий город устройства пользователя для точного прогноза погоды.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Название города, например 'Санкт-Петербург' или 'Казань'.",
                    },
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Найти актуальную публичную информацию в интернете (погода, курсы валют, "
                "новости, факты). Работает только если выключен OFFLINE_MODE. Никогда не "
                "передавай в query персональные или конфиденциальные данные пользователя!"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Обезличенный поисковый запрос.",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_media",
            "description": (
                "Управление музыкой, громкостью и статусом воспроизведения через Music Assistant. "
                "Для вопросов «что сейчас играет» или «какая сейчас громкость» используй "
                "action='status'; для изменения громкости — set_volume / volume_up / volume_down."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "play",
                            "pause",
                            "resume",
                            "next",
                            "previous",
                            "stop",
                            "set_volume",
                            "volume_up",
                            "volume_down",
                            "status",
                        ],
                    },
                    "query": {
                        "type": "string",
                        "description": "Название трека, исполнителя, плейлиста или жанра (для action='play').",
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "yandex_music", "spotify", "youtube_music", "local"],
                        "description": "Предпочтительный сервис. По умолчанию 'auto'.",
                    },
                    "volume_percent": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "Громкость от 0 до 100 (для action='set_volume').",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
]

KEY_FACT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": ["deadline", "commitment", "constraint", "metric"],
            "description": (
                "deadline — срок/дата/этап; commitment — обязательство/договорённость сторон; "
                "constraint — ограничение/лимит/условие/система; metric — важная цифра/сумма/объём."
            ),
        },
        "fact": {
            "type": "string",
            "description": (
                "Конкретная лаконичная формулировка с цифрой, датой, условием или стороной."
            ),
        },
        "status": {
            "type": "string",
            "enum": ["confirmed", "tentative"],
            "description": (
                "confirmed — реальный факт, договорённость или ограничение; "
                "tentative — предварительный ориентир или оценка."
            ),
        },
        "quote": {
            "type": "string",
            "description": "Короткая дословная цитата из расшифровки (5–15 слов).",
        },
    },
    "required": ["category", "fact", "status", "quote"],
    "additionalProperties": False,
}

KEY_FACTS_EXTRACT_SCHEMA: dict[str, Any] = {
    "name": "meeting_key_facts",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "key_facts": {
                "type": "array",
                "maxItems": 8,
                "items": KEY_FACT_ITEM_SCHEMA,
            }
        },
        "required": ["key_facts"],
        "additionalProperties": False,
    },
}

MEETING_PROTOCOL_SCHEMA: dict[str, Any] = {
    "name": "meeting_protocol",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Информативное название встречи (4–10 слов).",
            },
            "executive_summary": {
                "type": "string",
                "description": (
                    "Краткое резюме встречи в 3–5 предложениях с упоминанием главных "
                    "договорённостей, сроков и условий."
                ),
            },
            "key_facts": {
                "type": "array",
                "maxItems": 10,
                "items": KEY_FACT_ITEM_SCHEMA,
                "description": (
                    "5–10 самых важных конкретных фактов встречи: сроки, обязательства сторон, "
                    "ограничения/лимиты/условия и реальные цифры (без выдуманных примеров)."
                ),
            },
            "topics": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "summary": {"type": "string"},
                    },
                    "required": ["topic", "summary"],
                    "additionalProperties": False,
                },
            },
            "decisions": {
                "type": "array",
                "maxItems": 5,
                "items": {"type": "string"},
                "description": "Конкретные принятые решения.",
            },
            "action_items": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "assignee": {"type": ["string", "null"]},
                        "due_date": {"type": ["string", "null"], "description": "YYYY-MM-DD или null"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "source_quote": {
                            "type": "string",
                            "description": "Короткая цитата из расшифровки (до 12 слов)",
                        },
                    },
                    "required": ["title", "assignee", "due_date", "priority", "source_quote"],
                    "additionalProperties": False,
                },
            },
            "open_questions": {
                "type": "array",
                "maxItems": 4,
                "items": {"type": "string"},
                "description": "Нерешённые вопросы, требующие уточнения.",
            },
        },
        "required": [
            "title",
            "executive_summary",
            "key_facts",
            "topics",
            "decisions",
            "action_items",
            "open_questions",
        ],
        "additionalProperties": False,
    },
}
