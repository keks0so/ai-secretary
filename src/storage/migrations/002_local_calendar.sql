-- Локальный календарь (используется напрямую, когда внешний CalDAV отключён,
-- а также как локальный кэш при включённом CalDAV)
CREATE TABLE IF NOT EXISTS calendar_events (
    id               TEXT PRIMARY KEY,              -- UUID / CalDAV UID
    summary          TEXT NOT NULL,
    start_iso        TEXT NOT NULL,                 -- ISO-8601 дата/время начала
    end_iso          TEXT NOT NULL,                 -- ISO-8601 дата/время окончания
    duration_minutes INTEGER NOT NULL DEFAULT 60,
    description      TEXT DEFAULT '',
    attendees        TEXT NOT NULL DEFAULT '[]',    -- JSON-массив участников
    source           TEXT NOT NULL DEFAULT 'local', -- 'local' | 'caldav'
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_calendar_start ON calendar_events(start_iso ASC);
