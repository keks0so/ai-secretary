# Техническая спецификация: Локальный приватный AI-ассистент и станция переговоров (MVP)

> [!IMPORTANT]
> Этот документ является **самодостаточной инженерной спецификацией** (Single Source of Truth) для старта разработки в новом GitHub-репозитории. Его можно передавать напрямую coding-агенту или разработчику для пошаговой реализации MVP.

---

## 1. Обзор продукта и границы MVP

### 1.1. Концепция
Настольное приватное AI-устройство («умная колонка + локальный секретарь») для **домашнего кабинета руководителя/специалиста** и **переговорных комнат малого бизнеса**.

**Ключевые принципы:**
1. **100% локальные вычисления:** распознавание речи (STT), разделение спикеров (Diarization), языковая модель (LLM), векторный поиск (RAG) и синтез речи (TTS) работают строго на локальном железе. Голос и расшифровки никогда не покидают локальную сеть.
2. **Управляемый доступ в интернет (Zero-Leak):** выход в сеть разрешён только через единый шлюз `PrivacyGate` для явных инструментов (веб-поиск, CalDAV-календарь, стриминг музыки) и полностью блокируется при включённом режиме `OFFLINE_MODE`. Каждый исходящий запрос фиксируется в журнале аудита.
3. **Открытая музыкальная экосистема:** интеграция с любыми сервисами (Spotify, YouTube Music, Яндекс Музыка, локальные FLAC/NAS) через плагины **Music Assistant** и открытые протоколы (AirPlay / Spotify Connect / Bluetooth).

### 1.2. Функциональный скоуп

| Категория | Входит в MVP | Вынесено в v2+ |
| :--- | :--- | :--- |
| **Переговоры (Киллер-фича)** | Кнопка/команда старт-стоп записи; потоковая локальная транскрибация + диаризация; пост-обработка (коррекция по глоссарию, саммари, решения, action items); режим 2-канального USB-спикерфона для Zoom/Meet | Голосовая идентификация конкретных сотрудников по биометрии (voiceprints); интеграции с Jira/Bitrix24/Linear |
| **Личный ассистент и память** | Голосовые заметки; гибридный локальный RAG по прошлым встречам и заметкам; экспорт в Markdown/Obsidian; постановка и чтение встреч через CalDAV | Чтение/отправка электронной почты; мультипользовательские права доступа |
| **Интернет и приватность** | Физические/программные тумблеры `MUTE`, `RECORD`, `OFFLINE_MODE`; веб-поиск через `PrivacyGate`; журнал сетевого аудита в веб-UI | Аппаратный файрвол на уровне ОС (`nftables`) с переключением от физического тумблера |
| **Музыка и быт** | Управление воспроизведением через Music Assistant API / локальный плеер; audio ducking при обращении; таймеры; базовые локальные команды без LLM | Выделенный инструмент погоды (Open-Meteo / локальный кэш); вызов такси (с двухшаговым подтверждением и приватностью адреса); мультирум-сателлиты по комнатам; нативные проприетарные музыкальные API; детские сказки и игры |

### 1.3. Целевые метрики производительности и среды разработки (SLA для MVP)
- **Срабатывание Wake Word:** `< 150 мс`, ложных срабатываний `< 1 / 24 ч`.
- **Задержка быстрых команд (Fast Router, без LLM):** `< 400 мс` от конца фразы до начала действия/звука.
- **Задержка диалоговых команд (STT → Qwen3-4B `enable_thinking=false` → начало TTS):** `< 2.0–2.5 сек`.
- **Готовность транскрипта после кнопки «Стоп»:** `< 5 сек` (за счёт чанковой обработки во время встречи).
- **Готовность саммари 1-часовой встречи:** `30–90 сек` в фоновом режиме.
- **Жёсткий целевой бюджет памяти — устройство на 8 ГБ RAM (например, Jetson Orin Nano Super 8 ГБ):**
  - Максимальный целевой потолок всего стека (Python + модели + `llama-server` + БД): **`<= 5.2 ГБ` RSS** (оставляем ~2.5–2.8 ГБ под ОС и буферы).
  - Переход на 16 ГБ RAM и более тяжёлые модели (`Qwen3-8B` / `bge-m3`) рассматривается **только** как запасной план, если качество на 8 ГБ окажется недостаточным по итогам пилота.
- **Рабочие среды разработки:**
  - **Основная машина разработки:** **MacBook Pro (Apple M3 Pro, 18 ГБ Unified Memory, macOS)** — используется ежедневно, поэтому весь runtime обязан быть **кроссплатформенным без жёсткой зависимости от CUDA/PyTorch** (ONNX Runtime + `llama-server` на Metal), с программным мониторингом лимита памяти `<= 5.2 ГБ`.
  - **Вспомогательный ПК:** **RTX 5070 Ti (16 ГБ VRAM)** — используется для эталонных CUDA-бенчмарков, конвертации/квантизации весов в ONNX и тяжёлых прогонов качества.
  - **Google Colab:** используется **только** для обучения/дообучения моделей при необходимости (например, тренировка кастомного Wake Word или LoRA), но не для запуска основного пайплайна.

---

## 2. Архитектура системы

Проект реализуется как **модульный асинхронный монолит на Python 3.11+ (`asyncio`)** с вынесением тяжёлого инференса в нативные C++/ONNX/CUDA процессы (`llama-server` из `llama.cpp`, `onnxruntime`/`sherpa-onnx` или `NeMo`). Все данные хранятся в одном файле **SQLite** (WAL mode + `FTS5` + `sqlite-vec`).

### 2.1. Потоки данных и модули

```mermaid
flowchart TD
    HW["Audio & Hardware Layer (Mic 16kHz + USB Loopback + Buttons/LED)"] --> ROUTER["Audio Router & State Machine"]
    ROUTER -->|TTS + Ducking| HW

    ROUTER -->|Interactive Mode| WW["WakeWord + Silero VAD"]
    WW --> STT_FAST["Fast STT (Parakeet-TDT-v3 / Whisper)"]
    STT_FAST --> FAST_R["Fast Intent Router (Regex / Rules)"]
    FAST_R -->|Direct Hit| TOOLS["Tools Layer"]
    FAST_R -->|Complex Intent| AGENT["LLM Agent Loop (Qwen3 via llama-server)"]
    AGENT <--> TOOLS
    AGENT --> TTS["TTS Engine (Piper / Silero)"]
    TTS --> ROUTER

    ROUTER -->|Meeting Mode| REC["Raw Audio Writer (.opus/.wav)"]
    ROUTER -->|Chunks 20-30s| STREAM_ASR["Chunked Parakeet STT + Streaming Sortformer"]
    STREAM_ASR --> ALIGN["Word-Speaker Aligner"]
    ALIGN --> DB["SQLite (WAL + FTS5 + sqlite-vec)"]
    REC -->|On Stop| POST["Meeting Post-Processor (Glossary + Map-Reduce Summary)"]
    POST <--> AGENT
    POST --> DB

    TOOLS <--> DB
    TOOLS --> GATE["Privacy Gate (OFFLINE_MODE + Audit Log)"]
    GATE -->|Allowed Only| EXT["Internet (Web Search / CalDAV / Music Assistant)"]
    GATE --> DB

    WEB["Local Web UI (FastAPI + REST/WS)"] <--> DB
    WEB <--> ROUTER
```

### 2.2. Конечный автомат устройства (State Machine)

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: WakeWord / Push-to-Talk
    LISTENING --> THINKING: VAD Endpoint (silence >= 600ms)
    LISTENING --> IDLE: Timeout (no speech 5s) / Cancel
    THINKING --> SPEAKING: Text/Tool Response Ready
    THINKING --> IDLE: Silent Action Executed (e.g. Volume/Pause)
    SPEAKING --> IDLE: Playback Finished
    SPEAKING --> LISTENING: Barge-in (WakeWord or Button)

    IDLE --> MEETING_RECORDING: Record Button / Voice Command
    MEETING_RECORDING --> MEETING_PROCESSING: Stop Button / Voice Command
    MEETING_PROCESSING --> IDLE: Post-Processing Queued (async background)
```

**Правила конкурентности и приоритетов:**
- **Во время `MEETING_RECORDING`:**
  - Ассистент **не отвечает голосом** на случайные слова и отключает автоматический Wake Word (чтобы не перебивать переговоры), если только пользователь явно не нажал кнопку Push-to-Talk.
  - Захват аудио и запись на диск идут в отдельном высокоприоритетном потоке/корутине с кольцевым буфером, чтобы блокировки БД или инференса **никогда** не приводили к потере аудиофреймов.
- **Во время `MEETING_PROCESSING`:**
  - Пост-обработка встречи выполняется в фоновой очереди (`asyncio.Queue`). Устройство сразу возвращается в `IDLE` и может принимать голосовые команды (на 8 ГБ RAM интерактивные запросы либо ждут окончания шага, либо имеют приоритет).
- **Audio Ducking:** при переходе `IDLE -> LISTENING` громкость медиа снижается до 15%, при возврате в `IDLE` плавно восстанавливается.

### 2.3. Режим 2-канального USB-спикерфона (Zoom / Google Meet / Телемост)
- В `config.yaml` задаются `mic_device` (вход микрофонного массива) и опционально `loopback_device` (виртуальный/системный выход ноутбука).
- В режиме `dual_channel` пишутся два синхронизированных моно-канала 16 kHz PCM:
  - `channel = "room"` (локальные участники в кабинете)
  - `channel = "remote"` (удалённые участники звонка)
- Каждый канал прогоняется через `Parakeet` + `Sortformer` независимо → метки спикеров автоматически получают префикс (`Room_1`, `Room_2`, `Remote_1`, `Remote_2`), что радикально повышает точность диаризации при перебиваниях.
- **Для локальной отладки на macOS (M3 Pro):** виртуальный loopback-канал реализуется через бесплатный драйвер **BlackHole 2ch** (Multi-Output Device в Audio MIDI Setup).

---

## 3. Стек моделей, рантаймы и бюджет памяти 8 ГБ

### 3.1. Выбор моделей под целевой потолок 8 ГБ RAM (ONNX-first + `llama.cpp`)

**Ключевое ограничение архитектуры:** основной пайплайн **не тянет тяжёлый PyTorch / NVIDIA NeMo** в runtime — все аудио- и эмбеддинг-модели работают через единый лёгкий **`onnxruntime`** (CPU / CoreML на Mac / TensorRT-CUDA на Jetson и RTX), а LLM — через **`llama-server`**. Это гарантирует одинаковый запуск на Apple M3 Pro, ПК с RTX 5070 Ti и Linux-коробке на 8 ГБ.

| Компонент | Основная модель (8 ГБ профиль) | Альтернатива / Fallback | Рантайм | Оценка RAM | Лицензия |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Wake Word** | `openWakeWord` (кастомное слово, ONNX) | `microWakeWord` | `onnxruntime` (CPU) | ~30 МБ | Apache 2.0 |
| **VAD** | `Silero VAD v5` (ONNX) | — | `onnxruntime` (CPU) | ~20 МБ | MIT |
| **STT (ASR)** | `nvidia/parakeet-tdt-0.6b-v3` (**INT8 ONNX**) | `faster-whisper` (`large-v3-turbo` int8 ~900 МБ / `medium` int8 ~500 МБ) | `onnx-asr` / `sherpa-onnx` | ~650 МБ | CC-BY-4.0 / MIT |
| **Diarization** | `nvidia/diar_streaming_sortformer_4spk` (ONNX) | `WeSpeaker` (ONNX) + кластеризация (если > 4 спикеров) | `onnxruntime` / `sherpa-onnx` | ~300 МБ | NVIDIA / Apache 2.0 |
| **LLM (Brain)** | **`Qwen3-4B-Instruct` (`Q4_K_M`, `ctx=8192`)** | `Qwen3-8B` (только если переходим на 16 ГБ+) | `llama-server` (Metal / CUDA) | ~3.0 ГБ | Apache 2.0 |
| **Embeddings** | **`intfloat/multilingual-e5-small` (INT8 ONNX, 384d)** | `bge-m3` (1024d, только для 16 ГБ+) | `onnxruntime` (CPU) | ~180 МБ | MIT |
| **TTS** | `Piper TTS` (`ru_RU-dmitri-medium` / `ru_RU-irina-medium`) | `Silero TTS v4` (проверить коммерческую лицензию) | `piper-tts` (ONNX CPU) | ~80 МБ | MIT |
| **App Overhead** | Python + FastAPI + SQLite + аудио-буферы | — | CPython 3.11+ | ~300 МБ | — |
| **ИТОГО (пик)** | **Весь стек одновременно в памяти** | — | — | **~4.5–4.9 ГБ** | **Укладывается в 8 ГБ RAM!** |

> [!WARNING]
> **Два обязательных инженерных нюанса в Спринте 1:**
> 1. **`parakeet-tdt-0.6b-v3` в ONNX:** при запуске через `onnx-asr` / `sherpa-onnx` обязательно проверь корректность кириллического вывода (передача языкового токена `<|ru|>`). На тестовой записи с бизнес-сленгом (*«KPI, деплой, P&L, митинг»*) сравни `parakeet-tdt-0.6b-v3` и `faster-whisper` — интерфейс `BaseTranscriber` должен позволять переключить их одной строкой в `config.yaml`.
> 2. **Префиксы `multilingual-e5-small`:** модели семейства E5 требуют обязательных префиксов! При индексации текста в `rag_chunks_vec` добавлять `"passage: " + text`, а при поиске — `"query: " + query`, плюс L2-нормализацию вектора. Без этих префиксов качество поиска резко падает.

### 3.2. Конфигурация запуска `llama-server` для Qwen3-4B (8 ГБ профиль)

`llama-server` поднимается локально на `127.0.0.1:8081` с OpenAI-совместимым API. Квантизация KV-кэша (`q8_0`) и контекст `8192` позволяют держать всю LLM + KV-кэш в **~3.0 ГБ**:

```bash
# macOS (Apple M3 Pro — автоматически использует Metal GPU: -ngl 99)
# Linux / Jetson Orin Nano / RTX 5070 Ti (CUDA: -ngl 99)
llama-server \
  -m ./models/Qwen3-4B-Q4_K_M.gguf \
  --host 127.0.0.1 \
  --port 8081 \
  -ngl 99 \
  --ctx-size 8192 \
  --jinja \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --parallel 1 \
  --flash-attn \
  --cache-type-k q8_0 \
  --cache-type-v q8_0
```

**Двухрежимное управление мышлением Qwen3 на уровне каждого HTTP-запроса:**
- **Интерактивные голосовые команды:** передаём `"chat_template_kwargs": {"enable_thinking": false}` + `temperature: 0.2`, `max_tokens: 512` → быстрый tool call или короткий ответ без `<think>`-задержки.
- **Фоновое саммари встречи (Meeting Post-Processor):** используем Map-Reduce с блоками по **`~2000 токенов`** (чтобы уверенно влезать в `ctx=8192` вместе с системным промптом, глоссарием и JSON Schema без перезапуска `llama-server`), `temperature: 0.1`.

### 3.3. Алгоритм чанковой транскрибации и выравнивания (Parakeet + Sortformer)
1. Входной поток 16 kHz PCM буферизуется. По `Silero VAD` ищутся естественные паузы в окне **20–30 секунд** (hard cap = 35 сек, если паузы нет), чтобы не резать слова посередине.
2. Чанк подаётся в `Parakeet-TDT-v3` → получаем список слов с абсолютными таймстемпами `[(word, t_start, t_end), ...]`.
3. Параллельно поток идёт в `Streaming Sortformer` (с Arrival-Order Speaker Cache — сохраняет стабильные ID спикеров `spk_0..spk_3` на протяжении всей встречи) → получаем интервалы активности `[(speaker_id, seg_start, seg_end), ...]`. *(Если ONNX-экспорт `Sortformer` потребуется собрать самостоятельно — экспорт выполняется один раз на ПК с RTX 5070 Ti через NeMo → ONNX, после чего готовый `.onnx` кладётся в `models/` и работает на Mac и Jetson без NeMo.)*
4. **Word-Speaker Aligner:** для каждого слова вычисляем максимальное пересечение по времени (overlap) с интервалами спикеров. Соседние слова одного спикера склеиваются в реплику `meeting_segments` (разрыв новой реплики при смене спикера или паузе > 2.0 сек).
5. Реплика сразу записывается в SQLite и пушится в WebSocket локального UI.

### 3.4. Контроль памяти (`ModelManager` + профилирование на Mac)
- Благодаря выбору `Qwen3-4B Q4_K_M` + `e5-small (384d)` + `INT8 ONNX`, **все модели помещаются в ~4.5–4.9 ГБ RAM одновременно** без постоянного свопинга.
- `ModelManager` всё равно реализует хук `release_meeting_models()` (выгрузка `Sortformer` после окончания встречи + `gc.collect()`), чтобы в пиках оставлять запас под ОС и `sqlite-vec`.
- В репозитории предусмотрен скрипт `scripts/profile_ram.py`, который замеряет суммарный RSS процесса Python + `llama-server` на Mac M3 Pro и падает с предупреждением при превышении **`5.2 ГБ`** — так мы гарантируем совместимость с 8 ГБ железом прямо во время разработки на 18 ГБ Mac.

---

## 4. Схема базы данных SQLite (`storage/migrations/001_init.sql`)

Один файл БД (`data/assistant.db`), включены `WAL`, `foreign_keys`, расширения `FTS5` (встроенное) и `sqlite-vec` (пакет `sqlite-vec`). Размерность вектора задана **`384`** под целевой 8 ГБ профиль (`intfloat/multilingual-e5-small`). При возможном будущем переходе на `bge-m3` (1024d) добавляется миграция переиндексации.

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;

-- 1. Встречи / сессии записи переговоров
CREATE TABLE IF NOT EXISTS meetings (
    id              TEXT PRIMARY KEY,              -- UUIDv4
    title           TEXT NOT NULL,                 -- Автогенерируется LLM или задаётся пользователем
    started_at      TEXT NOT NULL,                 -- ISO-8601 UTC
    ended_at        TEXT,                          -- ISO-8601 UTC
    duration_sec    INTEGER DEFAULT 0,
    audio_mode      TEXT NOT NULL DEFAULT 'single',-- 'single' | 'dual_channel'
    audio_path      TEXT NOT NULL,                 -- Путь к .opus/.wav файлу
    status          TEXT NOT NULL DEFAULT 'recording',
                    -- 'recording' | 'transcribing' | 'summarizing' | 'ready' | 'failed'
    summary_md      TEXT,                          -- Итоговое структурированное саммари (Markdown)
    summary_json    TEXT,                          -- Структурированный JSON (MeetingProtocolSchema)
    participants    TEXT DEFAULT '[]',             -- JSON-массив имён/меток спикеров
    exported_path   TEXT,                          -- Путь к экспортированному .md (если включён экспорт)
    error_message   TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_meetings_started_at ON meetings(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_meetings_status ON meetings(status);

-- 2. Справочник спикеров в рамках встречи (для переименования "Спикер 1" -> "Иван Петров")
CREATE TABLE IF NOT EXISTS meeting_speakers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id      TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    speaker_key     TEXT NOT NULL,                 -- 'Room_1', 'Remote_1', 'spk_0'
    display_name    TEXT NOT NULL,                 -- По умолчанию 'Спикер 1'
    channel         TEXT NOT NULL DEFAULT 'room',  -- 'room' | 'remote'
    UNIQUE(meeting_id, speaker_key)
);

-- 3. Сегменты расшифровки (реплики с таймстемпами)
CREATE TABLE IF NOT EXISTS meeting_segments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id      TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    seq_num         INTEGER NOT NULL,
    speaker_key     TEXT NOT NULL,
    channel         TEXT NOT NULL DEFAULT 'room',
    start_ms        INTEGER NOT NULL,
    end_ms          INTEGER NOT NULL,
    raw_text        TEXT NOT NULL,                 -- Сырой вывод STT
    clean_text      TEXT,                          -- Текст после коррекции по глоссарию (если была)
    confidence      REAL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_segments_meeting ON meeting_segments(meeting_id, seq_num);

-- 4. Личные заметки (голосовые и текстовые)
CREATE TABLE IF NOT EXISTS notes (
    id              TEXT PRIMARY KEY,              -- UUIDv4
    title           TEXT NOT NULL,
    content         TEXT NOT NULL,
    tags            TEXT NOT NULL DEFAULT '[]',    -- JSON-массив строк
    source          TEXT NOT NULL DEFAULT 'voice', -- 'voice' | 'web' | 'meeting'
    meeting_id      TEXT REFERENCES meetings(id) ON DELETE SET NULL,
    exported_path   TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_notes_created_at ON notes(created_at DESC);

-- 5. Задачи (Action Items), извлечённые из встреч или созданные голосом
CREATE TABLE IF NOT EXISTS action_items (
    id              TEXT PRIMARY KEY,              -- UUIDv4
    title           TEXT NOT NULL,
    assignee        TEXT,                          -- Ответственный (может быть NULL)
    due_date        TEXT,                          -- ISO-8601 дата/время или NULL
    status          TEXT NOT NULL DEFAULT 'open',  -- 'open' | 'done' | 'cancelled'
    priority        TEXT NOT NULL DEFAULT 'medium',-- 'low' | 'medium' | 'high'
    meeting_id      TEXT REFERENCES meetings(id) ON DELETE SET NULL,
    note_id         TEXT REFERENCES notes(id) ON DELETE SET NULL,
    source_quote    TEXT,                          -- Цитата из встречи, откуда взята задача
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_action_items_status_due ON action_items(status, due_date);

-- 6. Словарь терминов, имён и аббревиатур (для исправления ошибок STT без дообучения)
CREATE TABLE IF NOT EXISTS glossary_terms (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical       TEXT NOT NULL UNIQUE,          -- Правильное написание: "Kubernetes", "Иван Соколов"
    aliases         TEXT NOT NULL DEFAULT '[]',    -- JSON-массив частых искажений: ["кубернетис", "кубер"]
    category        TEXT NOT NULL DEFAULT 'term',  -- 'person' | 'company' | 'product' | 'term'
    description     TEXT,                          -- Краткий контекст для LLM
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 7. Локальные таймеры и напоминания
CREATE TABLE IF NOT EXISTS timers (
    id              TEXT PRIMARY KEY,
    label           TEXT NOT NULL,
    trigger_at      TEXT NOT NULL,                 -- ISO-8601 UTC
    kind            TEXT NOT NULL DEFAULT 'timer', -- 'timer' | 'reminder'
    status          TEXT NOT NULL DEFAULT 'active',-- 'active' | 'fired' | 'cancelled'
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 8. Единый индекс RAG-чанков (из заметок, саммари и расшифровок встреч)
CREATE TABLE IF NOT EXISTS rag_chunks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type     TEXT NOT NULL,                 -- 'meeting_summary' | 'meeting_segment' | 'note' | 'action_item'
    source_id       TEXT NOT NULL,                 -- ID родительской сущности
    title           TEXT NOT NULL,
    content         TEXT NOT NULL,                 -- Текст чанка (~300-500 токенов с перекрытием)
    metadata_json   TEXT NOT NULL DEFAULT '{}',    -- {"date": "...", "speakers": [...], "start_ms": ...}
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_rag_source ON rag_chunks(source_type, source_id);

-- 8a. Полнотекстовый индекс FTS5 (BM25) с автосинхронизацией
CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
    title,
    content,
    content='rag_chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS rag_chunks_ai AFTER INSERT ON rag_chunks BEGIN
    INSERT INTO rag_chunks_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

CREATE TRIGGER IF NOT EXISTS rag_chunks_ad AFTER DELETE ON rag_chunks BEGIN
    INSERT INTO rag_chunks_fts(rag_chunks_fts, rowid, title, content)
    VALUES ('delete', old.id, old.title, old.content);
END;

CREATE TRIGGER IF NOT EXISTS rag_chunks_au AFTER UPDATE ON rag_chunks BEGIN
    INSERT INTO rag_chunks_fts(rag_chunks_fts, rowid, title, content)
    VALUES ('delete', old.id, old.title, old.content);
    INSERT INTO rag_chunks_fts(rowid, title, content) VALUES (new.id, new.title, new.content);
END;

-- 8b. Векторный индекс sqlite-vec (vec0)
-- Требует загрузки расширения sqlite_vec.load(conn) перед выполнением!
-- Размерность 384 соответствует intfloat/multilingual-e5-small (8 ГБ профиль)
CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_vec USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
);

-- 9. Журнал сетевого аудита (Privacy Audit Log)
CREATE TABLE IF NOT EXISTS privacy_audit_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL DEFAULT (datetime('now')),
    module          TEXT NOT NULL,                 -- 'web_search' | 'caldav' | 'music_assistant'
    action          TEXT NOT NULL,                 -- 'search_query' | 'sync_events' | 'play_stream'
    target_host     TEXT NOT NULL,                 -- Домен назначения
    decision        TEXT NOT NULL,                 -- 'allowed' | 'blocked_offline' | 'blocked_policy'
    payload_preview TEXT,                          -- Что именно ушло (например, текст поискового запроса)
    bytes_sent      INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_audit_ts ON privacy_audit_log(timestamp DESC);

-- 10. Настройки приложения (Key-Value)
CREATE TABLE IF NOT EXISTS settings (
    key             TEXT PRIMARY KEY,
    value_json      TEXT NOT NULL,
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
```

### 4.1. SQL-запрос гибридного RAG-поиска (FTS5 + `sqlite-vec` через RRF)

```sql
WITH vec_matches AS (
    SELECT
        chunk_id AS id,
        row_number() OVER (ORDER BY distance ASC) AS rank_num,
        distance
    FROM rag_chunks_vec
    WHERE embedding MATCH ?       -- float32 bytes (normalized)
      AND k = ?                   -- top_k_candidates (напр. 20)
),
fts_matches AS (
    SELECT
        rowid AS id,
        row_number() OVER (ORDER BY rank ASC) AS rank_num,
        rank AS fts_score
    FROM rag_chunks_fts
    WHERE rag_chunks_fts MATCH ?  -- санитизированный FTS5-запрос
    ORDER BY rank ASC
    LIMIT ?                       -- top_k_candidates (напр. 20)
)
SELECT
    c.id,
    c.source_type,
    c.source_id,
    c.title,
    c.content,
    c.metadata_json,
    (
        COALESCE(1.0 / (60.0 + v.rank_num), 0.0) +
        COALESCE(1.0 / (60.0 + f.rank_num), 0.0)
    ) AS rrf_score
FROM vec_matches v
FULL OUTER JOIN fts_matches f ON v.id = f.id
JOIN rag_chunks c ON c.id = COALESCE(v.id, f.id)
ORDER BY rrf_score DESC
LIMIT ?;                          -- итоговый top_k (напр. 5)
```

> [!TIP]
> Перед передачей текста в `rag_chunks_fts MATCH ?` обязательно санитизируй пользовательскую строку (убирай спецсимволы FTS5 `" * : ( ) - ^`, оборачивай токены в кавычки или соединяй через `OR`), иначе вопросительные знаки или дефисы вызовут `OperationalError`.

---

## 5. Контракты LLM: Системный промпт и JSON-схемы инструментов для Qwen3

### 5.1. Системный промпт интерактивного агента (`brain/prompts.py`)

```text
Ты — локальный приватный голосовой ассистент кабинета и переговорной комнаты.
Текущее локальное время: {{current_datetime_iso}} ({{weekday_ru}}, {{timezone}}).
Режим сети: {{network_mode}} ("ONLINE" или "OFFLINE").

Правила поведения:
1. Твои ответы будут озвучены голосом (TTS). Отвечай кратко, ясно, естественным русским языком, без markdown-разметки, списков со звёздочками и URL. Максимум 2–3 предложения, если пользователь не просил подробный пересказ.
2. Всегда используй инструменты (tools) для работы с заметками, календарём, встречами, таймерами, памятью, музыкой и веб-поиском. Никогда не выдумывай факты о прошлых встречах или расписании пользователя.
3. Относительные даты ("завтра в 15:00", "в следующий четверг") преобразуй в точный ISO-8601 относительно текущего времени.
4. Если режим сети OFFLINE и пользователь просит веб-поиск или синхронизацию внешнего календаря — вежливо сообщи, что включён офлайн-режим, и не пытайся придумывать актуальные данные.
5. Если инструмент вернул ошибку или ничего не найдено — честно скажи об этом и предложи следующий шаг.
```

### 5.2. Маршрутизация инструментов: 3-уровневый каскад (FastRouter → Semantic Tool Filter → Strict JSON Schema)

Для максимальной скорости (`< 2.0 сек`) и точности на `Qwen3-4B` без дополнительных затрат RAM интерактивный агент (`brain/agent.py`) использует **трёхуровневый каскад**:
1. **`FastRouter` (`brain/fast_router.py`):** детерминированные правила/regex без вызова LLM (`< 1 мс`: таймеры, время, пауза/громкость, старт/стоп записи, офлайн-режим).
2. **`SemanticToolFilter` (`brain/semantic_router.py`):** переиспользует уже загруженный `multilingual-e5-small` (`+0 МБ` RAM) и отбирает по косинусной близости **top-3 релевантных инструмента** (или 0 для свободного диалога).
3. **Однопроходный Structured Output + шаблонные TTS-ответы (`brain/reply_templates.py`):**
   - В `llama-server` передаётся строгий GBNF `response_format: {"type": "json_schema", ...}` (`oneOf`: `direct_reply` + только отобранные top-K инструментов), исключая галлюцинации имён и аргументов.
   - Для детерминированных действий (`create_note`, `manage_timer`, `create_calendar_event`, `control_media`, `manage_action_items` create/complete, `manage_meeting_recording`, а также блокировка `OFFLINE_MODE`) ответ для TTS формируется шаблоном без второго вызова LLM (**ускорение в 1.5–2×**).
   - Второй проход LLM выполняется только для инструментов, требующих синтеза ответа (`search_memory`, `web_search`, `list_calendar_events`).
   - В конфиге (`models.llm.routing_mode`) также сохранён режим `"native_tools"` (OpenAI-compatible `tools` через `llama-server --jinja`).

Массив базовых JSON-схем (`TOOLS_SCHEMA`):

```json
[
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
            "description": "Короткий заголовок заметки (3–7 слов)."
          },
          "content": {
            "type": "string",
            "description": "Полный текст заметки."
          },
          "tags": {
            "type": "array",
            "items": { "type": "string" },
            "description": "1–3 тега в нижнем регистре, например ['проект-альфа', 'идея']."
          }
        },
        "required": ["title", "content"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "search_memory",
      "description": "Поиск по локальной памяти пользователя: прошлым встречам, протоколам, заметкам и задачам. Используй всегда, когда спрашивают о прошлых договорённостях, людях, решениях или сохранённых заметках.",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "Поисковый запрос на языке пользователя."
          },
          "source_filter": {
            "type": "string",
            "enum": ["all", "meetings", "notes", "action_items"],
            "description": "Фильтр по типу источника. По умолчанию 'all'."
          },
          "date_from": {
            "type": "string",
            "description": "Опциональная нижняя граница даты в формате YYYY-MM-DD."
          },
          "top_k": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "description": "Количество релевантных фрагментов (по умолчанию 5)."
          }
        },
        "required": ["query"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "manage_action_items",
      "description": "Создать, просмотреть или закрыть задачу (action item).",
      "parameters": {
        "type": "object",
        "properties": {
          "action": {
            "type": "string",
            "enum": ["create", "list_open", "complete"]
          },
          "title": {
            "type": "string",
            "description": "Формулировка задачи (обязательно для create)."
          },
          "assignee": {
            "type": "string",
            "description": "Имя ответственного, если указано."
          },
          "due_date": {
            "type": "string",
            "description": "Срок выполнения в ISO-8601 (YYYY-MM-DD или YYYY-MM-DDTHH:MM)."
          },
          "task_id": {
            "type": "string",
            "description": "ID задачи (для action='complete')."
          }
        },
        "required": ["action"],
        "additionalProperties": false
      }
    }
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
            "description": "Название встречи."
          },
          "start_iso": {
            "type": "string",
            "description": "Начало встречи в ISO-8601 с таймзоной, например 2026-12-25T15:00:00+03:00."
          },
          "duration_minutes": {
            "type": "integer",
            "minimum": 5,
            "maximum": 480,
            "description": "Длительность в минутах (по умолчанию 60)."
          },
          "description": {
            "type": "string",
            "description": "Дополнительные детали или повестка."
          },
          "attendees": {
            "type": "array",
            "items": { "type": "string" },
            "description": "Имена или email участников."
          }
        },
        "required": ["summary", "start_iso"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "list_calendar_events",
      "description": "Получить список событий и встреч из календаря за указанный период.",
      "parameters": {
        "type": "object",
        "properties": {
          "start_date": {
            "type": "string",
            "description": "Начало диапазона (YYYY-MM-DD)."
          },
          "end_date": {
            "type": "string",
            "description": "Конец диапазона включительно (YYYY-MM-DD)."
          }
        },
        "required": ["start_date", "end_date"],
        "additionalProperties": false
      }
    }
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
            "enum": ["start", "stop", "status"]
          },
          "title": {
            "type": "string",
            "description": "Опциональное название встречи при старте записи."
          }
        },
        "required": ["action"],
        "additionalProperties": false
      }
    }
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
            "enum": ["set", "list", "cancel"]
          },
          "duration_seconds": {
            "type": "integer",
            "minimum": 1,
            "description": "Длительность в секундах (для action='set' без точного времени)."
          },
          "trigger_at_iso": {
            "type": "string",
            "description": "Точное время срабатывания в ISO-8601 (для напоминания на конкретный час)."
          },
          "label": {
            "type": "string",
            "description": "Название таймера или текст напоминания."
          }
        },
        "required": ["action"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "web_search",
      "description": "Найти актуальную публичную информацию в интернете (погода, курсы валют, новости, факты). Работает только если выключен OFFLINE_MODE. Никогда не передавай в query персональные или конфиденциальные данные пользователя!",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "Обезличенный поисковый запрос."
          },
          "max_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5
          }
        },
        "required": ["query"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "control_media",
      "description": "Управление музыкой и фоновым воспроизведением через Music Assistant (Spotify, YouTube Music, Яндекс Музыка, локальная библиотека).",
      "parameters": {
        "type": "object",
        "properties": {
          "action": {
            "type": "string",
            "enum": ["play", "pause", "resume", "next", "previous", "stop", "set_volume"]
          },
          "query": {
            "type": "string",
            "description": "Название трека, исполнителя, плейлиста или жанра (для action='play')."
          },
          "provider": {
            "type": "string",
            "enum": ["auto", "yandex_music", "spotify", "youtube_music", "local"],
            "description": "Предпочтительный сервис. По умолчанию 'auto'."
          },
          "volume_percent": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100,
            "description": "Громкость от 0 до 100 (для action='set_volume')."
          }
        },
        "required": ["action"],
        "additionalProperties": false
      }
    }
  }
]
```

### 5.3. Структурированный вывод для пост-обработки переговоров (`MeetingProtocolSchema`)

Используется в `brain/meeting_processor.py` через параметр `response_format: {"type": "json_schema", "json_schema": ...}` в `llama-server` (гарантирует валидный JSON через constrained decoding):

```json
{
  "name": "meeting_protocol",
  "strict": true,
  "schema": {
    "type": "object",
    "properties": {
      "title": {
        "type": "string",
        "description": "Информативное название встречи (4–10 слов)."
      },
      "executive_summary": {
        "type": "string",
        "description": "Краткое резюме встречи в 3–5 предложениях."
      },
      "topics": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "topic": { "type": "string" },
            "summary": { "type": "string" }
          },
          "required": ["topic", "summary"],
          "additionalProperties": false
        }
      },
      "decisions": {
        "type": "array",
        "items": { "type": "string" },
        "description": "Конкретные принятые решения."
      },
      "action_items": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "title": { "type": "string" },
            "assignee": { "type": ["string", "null"] },
            "due_date": { "type": ["string", "null"], "description": "YYYY-MM-DD или null" },
            "priority": { "type": "string", "enum": ["low", "medium", "high"] },
            "source_quote": { "type": "string", "description": "Короткая цитата из расшифровки" }
          },
          "required": ["title", "assignee", "due_date", "priority", "source_quote"],
          "additionalProperties": false
        }
      },
      "open_questions": {
        "type": "array",
        "items": { "type": "string" },
        "description": "Нерешённые вопросы, требующие уточнения."
      }
    },
    "required": [
      "title",
      "executive_summary",
      "topics",
      "decisions",
      "action_items",
      "open_questions"
    ],
    "additionalProperties": false
  }
}
```

**Пайплайн `meeting_processor.py` (без дообучения моделей):**
1. Загружаем список `glossary_terms` из SQLite.
2. Разбиваем реплики встречи на блоки по `~2000 токенов` (с перекрытием 2 реплики — гарантированно влезает в `ctx=8192` для `Qwen3-4B`).
3. **Шаг Map (для каждого блока):** просим Qwen3 исправить опечатки распознавания с опорой на глоссарий (сохраняем в `meeting_segments.clean_text`) и извлечь промежуточные темы, решения и задачи.
4. **Шаг Reduce (если блоков > 1):** объединяем промежуточные выжимки в единый объект `MeetingProtocolSchema`.
5. Сохраняем `summary_json`, генерируем читаемый `summary_md`, создаём записи в `action_items`, индексируем саммари и реплики в `rag_chunks` + `rag_chunks_vec`, и при включённом экспорте сохраняем `.md` файл в указанную папку (например, vault Obsidian).

---

## 6. Privacy Gate и Local Web API (FastAPI)

### 6.1. Контракт `core/privacy_gate.py`
Все внешние HTTP-клиенты (`web_search`, `caldav`, `music_assistant`) **не имеют права** создавать собственный `httpx.AsyncClient` напрямую — они обязаны вызывать `privacy_gate.request(module, action, method, url, ...)`:
- Проверяет состояние `hardware.is_offline_mode()` (и настройку в БД).
- Если `OFFLINE_MODE == True` и хост не является `127.0.0.1` / `localhost` / локальной подсетью (RFC1918) → немедленно пишет в `privacy_audit_log` (`decision='blocked_offline'`) и бросает `OfflineModeBlockedError`.
- Если разрешено → выполняет запрос, пишет запись в `privacy_audit_log` (`decision='allowed'`, `target_host`, `payload_preview`, `bytes_sent`).

### 6.2. Архитектура локального Web UI (FastAPI + Jinja2 + HTMX, Zero-CDN)

Интерфейс строится **строго без Node.js, npm и сборщиков** — серверный рендеринг HTML через **Jinja2** + динамика через **HTMX** (и расширение `htmx-ext-ws` для живой расшифровки по WebSocket).

> [!IMPORTANT]
> **Правило Zero-CDN (для приватности и офлайн-режима):** файлы `htmx.min.js`, `ws.js` и минимальный CSS-фреймворк (например, `pico.min.css`) **хранятся локально** в `src/web/static/vendor/`. HTML-шаблоны не имеют права ссылаться на внешние CDN (`unpkg`, `jsdelivr`, Google Fonts), чтобы браузер не делал ни одного внешнего запроса даже при открытии панели.

**Страницы (Jinja2) и HTMX-фрагменты:**
- `/` — Дашборд: статус устройства, программные кнопки (`Mute`, `Offline`, `Start/Stop Meeting`), живая лента текущей встречи (обновляется через `hx-ext="ws"`), последние задачи.
- `/meetings` и `/meetings/{id}` — Архив встреч, структурированный протокол (темы, решения, action items), интерактивное переименование спикеров (`hx-patch`), встроенный HTML5 `<audio>`-плеер с перемоткой по клику на таймстемп реплики, кнопка экспорта `.md`.
- `/notes` — Личные заметки и задачи (`hx-post`, `hx-patch` закрытия задач, быстрый поиск по RAG).
- `/glossary` — Словарь имён и терминов компании (`hx-post`, `hx-delete`).
- `/privacy` — Журнал сетевого аудита (`Privacy Audit Log`) с фильтром `allowed` / `blocked_offline`.

### 6.3. Эндпоинты локального API (`http://127.0.0.1:8000` / `http://assistant.local`)

| Метод и путь | Назначение |
| :--- | :--- |
| `GET /api/status` | Текущее состояние State Machine, режимы `mute` / `offline`, статус моделей и RAM |
| `POST /api/hardware/{action}` | Программные кнопки для разработки/UI: `toggle_mute`, `toggle_offline`, `start_meeting`, `stop_meeting`, `push_to_talk` |
| `GET /api/meetings` | Список встреч с пагинацией и статусами |
| `GET /api/meetings/{id}` | Детали встречи: саммари, реплики с таймстемпами, спикеры, action items |
| `PATCH /api/meetings/{id}/speakers/{speaker_key}` | Переименовать спикера (`Спикер 1` → `Иван Петров`) с обновлением отображения |
| `GET /api/meetings/{id}/audio` | Стриминг аудиозаписи (с поддержкой HTTP `Range` для перемотки по клику на реплику) |
| `GET /api/meetings/{id}/export.md` | Скачать готовый Markdown-протокол |
| `GET / POST / DELETE /api/notes` | CRUD заметок |
| `GET / POST / PATCH /api/action-items` | Список и закрытие задач |
| `GET / POST / DELETE /api/glossary` | Управление словарём терминов и имён |
| `GET /api/privacy/audit` | Журнал всех исходящих сетевых запросов (Privacy Audit Log) |
| `WS /ws/live` | Поток событий в реальном времени: смена состояния, живые реплики текущей встречи, ответы ассистента |

---

## 7. Конфигурация (`config.yaml`) и структура репозитория

### 7.1. Шаблон `config.yaml`

```yaml
app:
  name: "PrivateDeskAI"
  timezone: "Europe/Moscow"
  data_dir: "./data"
  obsidian_export_dir: null        # Например: "/Users/me/Obsidian/Inbox"
  memory_profile: "8gb_target"     # Целевой профиль 8 ГБ RAM
  ram_budget_mb: 5200              # Порог предупреждения для профилировщика

audio:
  sample_rate: 16000
  frame_ms: 32
  mic_device: "default"            # Имя или индекс устройства sounddevice
  loopback_device: null            # На macOS: "BlackHole 2ch" для 2-канального режима
  output_device: "default"
  ducking_volume: 0.15
  vad_silence_ms: 650
  meeting_chunk_target_sec: 25
  meeting_chunk_max_sec: 35

models:
  wakeword:
    engine: "openwakeword"
    model_path: "./models/wakeword/hey_jarvis.onnx"
    threshold: 0.55

  stt:
    engine: "parakeet_tdt_v3"      # "parakeet_tdt_v3" | "faster_whisper"
    language: "ru"
    parakeet_model_dir: "./models/parakeet-tdt-0.6b-v3-int8-onnx"
    whisper_model: "large-v3-turbo"
    device: "auto"                 # "cpu" | "cuda" | "coreml" | "auto"

  diarization:
    engine: "sortformer"           # "sortformer" | "wespeaker" | "none"
    model_path: "./models/diar_streaming_sortformer_4spk.onnx"
    max_speakers: 4
    release_after_meeting: true    # Выгружать диаризатор после завершения встречи

  llm:
    base_url: "http://127.0.0.1:8081/v1"
    model_name: "Qwen3-4B-Q4_K_M"
    ctx_size: 8192
    interactive_thinking: false
    summary_thinking: false
    max_tool_iterations: 4
    summary_chunk_tokens: 2000

  embeddings:
    engine: "e5-small"             # "e5-small" (384d, 8GB профиль)
    dim: 384
    query_prefix: "query: "
    passage_prefix: "passage: "
    model_path: "./models/multilingual-e5-small-int8-onnx"

  tts:
    engine: "piper"                # "piper" | "silero"
    voice_path: "./models/piper/ru_RU-dmitri-medium.onnx"

integrations:
  caldav:
    enabled: false
    url: ""
    username: ""
    password_env: "CALDAV_PASSWORD"
  web_search:
    enabled: true
    provider: "duckduckgo"         # "duckduckgo" | "searxng"
    searxng_url: ""
  music_assistant:
    enabled: false
    base_url: "http://127.0.0.1:8095"
    default_player_id: ""

web:
  host: "0.0.0.0"
  port: 8000
```

### 7.2. Структура репозитория

```text
private-desk-ai/
├── README.md
├── docs/
│   └── SPEC.md                    # Этот документ
├── pyproject.toml                 # uv, ruff, pytest, pytest-asyncio
├── config.example.yaml
├── scripts/
│   ├── download_models.py         # Скачивание GGUF/ONNX моделей с HuggingFace
│   ├── start_llama_server.sh      # Запуск llama-server (Metal на Mac / CUDA на Linux)
│   ├── benchmark_stt.py           # Сравнение Parakeet-TDT-v3 vs Whisper на фикстурах
│   └── profile_ram.py             # Контроль суммарного RSS (Python + llama-server <= 5.2 ГБ)
├── src/
│   ├── main.py
│   ├── config.py                  # Pydantic Settings
│   ├── core/
│   │   ├── events.py
│   │   ├── state_machine.py
│   │   ├── model_manager.py
│   │   └── privacy_gate.py
│   ├── audio/
│   │   ├── capture.py             # 1-ch / 2-ch захват + ring buffer
│   │   ├── playback.py            # Очередь TTS + audio ducking
│   │   └── hardware.py            # MockHardware (ПК) + GpioHardware (Jetson/RPi)
│   ├── voice/
│   │   ├── wakeword.py
│   │   ├── vad.py
│   │   ├── stt/
│   │   │   ├── base.py
│   │   │   ├── parakeet.py
│   │   │   └── whisper.py
│   │   ├── diarization/
│   │   │   ├── base.py
│   │   │   ├── sortformer.py
│   │   │   └── aligner.py         # Word-Speaker Timestamp Aligner
│   │   └── tts/
│   │       ├── base.py
│   │       └── piper.py
│   ├── brain/
│   │   ├── fast_router.py
│   │   ├── prompts.py
│   │   ├── tool_schemas.py        # Массив JSON-схем инструментов + MeetingProtocolSchema
│   │   ├── llm_client.py
│   │   ├── agent.py
│   │   ├── meeting_processor.py
│   │   └── rag.py                 # Hybrid FTS5 + sqlite-vec RRF
│   ├── tools/
│   │   ├── registry.py
│   │   ├── notes.py
│   │   ├── action_items.py
│   │   ├── calendar_caldav.py
│   │   ├── timers.py
│   │   ├── web_search.py
│   │   └── media.py
│   ├── storage/
│   │   ├── db.py                  # Инициализация SQLite + загрузка sqlite-vec
│   │   ├── repositories.py
│   │   └── migrations/
│   │       └── 001_init.sql
│   └── web/
│       ├── api.py                 # REST JSON + HTML-роуты FastAPI
│       ├── ws.py                  # WebSocket поток живых событий
│       ├── templates/             # Jinja2 + HTMX шаблоны и partials
│       │   ├── base.html
│       │   ├── dashboard.html
│       │   ├── meetings.html
│       │   ├── meeting_detail.html
│       │   ├── notes.html
│       │   ├── glossary.html
│       │   ├── privacy.html
│       │   └── partials/
│       └── static/
│           ├── app.css
│           └── vendor/            # Zero-CDN: htmx.min.js, ws.js, pico.min.css
└── tests/
    ├── fixtures/                  # 3 аудиофайла: ru_clean.wav, ru_en_tech.wav, meeting_3spk.wav
    ├── test_storage_rag.py
    ├── test_aligner.py
    ├── test_privacy_gate.py
    └── test_tool_calling.py
```

---

## 8. План разработки (4 спринта) и критерии приёмки

### Спринт 1 — Аудио-бенчмарк и базовый голосовой цикл (8 ГБ бюджет)
- **Задачи:** инициализировать репо (`uv`, `pydantic`, `sqlite-vec`), прогнать `scripts/benchmark_stt.py` (сравнить `Parakeet-TDT-v3 INT8 ONNX` и `faster-whisper` на 3 тестовых WAV на Mac M3 Pro), собрать цикл `AudioCapture -> WakeWord -> Silero VAD -> STT -> FastRouter / Qwen3-4B (llama-server) -> Piper TTS`, написать `scripts/profile_ram.py`.
- **Definition of Done (DoD):** на MacBook M3 Pro без интернета можно сказать wake word + вопрос, получить голосовой ответ `< 2.5 сек`; команда *«поставь таймер на 10 секунд»* срабатывает через `FastRouter` `< 0.5 сек`; суммарный пиковый RSS (Python + `llama-server`) укладывается в **`<= 5.2 ГБ`**.

### Спринт 2 — Режим переговоров (Киллер-фича) и HTMX UI
- **Задачи:** реализовать `MEETING_RECORDING` (сохранение `.opus`/`.wav` + чанки по 20–30 сек + `Parakeet` + `Streaming Sortformer` + `Word-Speaker Aligner`), `meeting_processor.py` (глоссарий + map-reduce `MeetingProtocolSchema` по 2000 токенов), локальный **FastAPI + Jinja2 + HTMX** UI с вендорной статикой (Zero-CDN: список встреч, живые реплики по WS, переименование спикеров, плеер с перемоткой, экспорт `.md`).
- **Definition of Done (DoD):** реальный 15-минутный созвон (через BlackHole 2ch на Mac в 2-канальном режиме) даёт разделённую по спикерам расшифровку в реальном времени и корректный JSON-протокол с задачами через `< 60 сек` после нажатия «Стоп»; UI не делает ни одного запроса к внешним CDN.

### Спринт 3 — Память (RAG), Календарь и Privacy Gate
- **Задачи:** подключить `sqlite-vec` + `FTS5` гибридный поиск (RRF) в `search_memory`, реализовать все инструменты (`notes`, `action_items`, `calendar_caldav`, `web_search`), завернуть все внешние вызовы в `PrivacyGate` и вывести `Privacy Audit Log` в веб-UI.
- **Definition of Done (DoD):** голосовой запрос *«О чём мы договорились с Иваном на прошлой встрече?»* находит нужный фрагмент в SQLite и отвечает за 1–2 предложения; при включённом `OFFLINE_MODE` веб-поиск блокируется, а запись `blocked_offline` появляется в журнале аудита.

### Спринт 4 — Музыка и перенос на автономное железо
- **Задачи:** подключить `control_media` к локальному `Music Assistant` (плагины Spotify / YT Music / Яндекс Музыка), добавить audio ducking, перенести сборку на целевую коробку (Jetson Orin Nano Super 8 ГБ или Ryzen mini-PC 16 ГБ) + USB-спикерфон / ReSpeaker и физические кнопки.
- **Definition of Done (DoD):** устройство стартует автономно как `systemd`-сервис после подачи питания, играет музыку, приглушает её по wake word и проходит 24-часовой soak-тест без утечек памяти.

### Бэклог v2+ (зафиксированные идеи развития)
- **Выделенный инструмент погоды (`get_weather`):**
  - В MVP погода доступна через общий `web_search`, но в v2+ стоит вынести отдельный быстрый инструмент поверх **Open-Meteo API** (без API-ключей и трекеров, строго через `PrivacyGate`, с локальным кэшированием в SQLite на 15–30 минут и маршрутизацией типового запроса *«какая погода»* через `FastRouter` / без тяжёлого парсинга HTML).
  - Координаты/город по умолчанию задаются в `config.yaml` (округлённые до города/района для сохранения приватности).
- **Вызов такси (`order_taxi`):**
  - **Техническая особенность:** у Яндекс Go / Uber / Bolt нет открытого публичного consumer API для прямой оплаты/создания заказа от стороннего устройства без корпоративного договора (B2B API Яндекс Такси / корпоративный кабинет).
  - **Рекомендуемая архитектура для v2+:**
    1. *Вариант А (личный, простой и безопасный):* голосом собирать маршрут (из локальных пресетов *«дом» / «офис» / «аэропорт»* в `config.yaml`), запрашивать оценку цены/времени подачи (или готовить диплинк `yandextaxi://route?...`) и отправлять push/уведомление на телефон пользователя (Telegram/Pushover/Home Assistant) для подтверждения в один тап.
    2. *Вариант Б (B2B / корпоративный кабинет):* полноценный заказ через официальный B2B API строго через `PrivacyGate` с **обязательным двухшаговым голосовым подтверждением** (ассистент озвучивает тариф, цену и адрес подачи, ждёт явного *«подтверждаю»* + опциональный PIN/кнопку, чтобы исключить случайные списания денег).
  - Локальные пресеты адресов хранятся только в SQLite/конфиге; в `privacy_audit_log` логируется факт запроса без раскрытия лишних ПДн.

---

## 9. Инструкция для следующего чата / агента-разработчика

> Скопируй этот блок в первый промпт нового чата после создания GitHub-репозитория:

```text
Прочитай docs/SPEC.md — это полная техническая спецификация нашего проекта.
Контекст среды:
- Основная разработка ведётся на macOS (Apple M3 Pro, 18 ГБ RAM), есть ПК с RTX 5070 Ti 16 ГБ для CUDA-бенчмарков/экспорта ONNX.
- Целевой лимит памяти для всего приложения — устройство на 8 ГБ RAM (жёсткий потолок RSS <= 5.2 ГБ): используем ONNX-first (без PyTorch/NeMo в основном runtime), Qwen3-4B-Q4_K_M (llama-server), multilingual-e5-small (384d).
- Локальный UI — строго FastAPI + Jinja2 + HTMX с локально положенными вендорными ассетами (Zero-CDN, без Node.js/npm).

Мы работаем итеративно по спринтам из раздела 8. Сейчас начинаем Спринт 1:
1. Инициализируй структуру проекта (uv, pyproject.toml, config.example.yaml, src/, tests/).
2. Подними слой хранения SQLite с миграцией 001_init.sql (float[384]) и тестом гибридного поиска FTS5 + sqlite-vec (RRF) с префиксами E5 ("query: " / "passage: ").
3. Напиши scripts/benchmark_stt.py для сравнения nvidia/parakeet-tdt-0.6b-v3 (INT8 ONNX) и faster-whisper, а также scripts/profile_ram.py для контроля потолка <= 5.2 ГБ.
4. Перед переходом к следующему шагу запускай pytest и фиксируй результаты.
Не добавляй лишних сервисов (Docker/Postgres/Redis) — строго следуем архитектуре модульного монолита и SQLite из SPEC.md.
```
