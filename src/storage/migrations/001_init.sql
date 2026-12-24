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
