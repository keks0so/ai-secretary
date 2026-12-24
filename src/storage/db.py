from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import sqlite_vec

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class Database:
    """SQLite database manager with WAL mode, FTS5, and sqlite-vec support."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        self._memory_conn: sqlite3.Connection | None = None

    @property
    def is_memory(self) -> bool:
        return str(self.db_path) == ":memory:"

    def _configure_connection(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        if not self.is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def connect(self) -> sqlite3.Connection:
        if self.is_memory:
            if self._memory_conn is None:
                raw = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn = self._configure_connection(raw)
            return self._memory_conn

        assert isinstance(self.db_path, Path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        raw = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        return self._configure_connection(raw)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if not self.is_memory:
                conn.close()

    def close(self) -> None:
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def init_schema(self, migrations_dir: Path | None = None) -> list[str]:
        """Apply pending SQL migrations in sorted order. Returns applied migration names."""
        target_dir = migrations_dir or MIGRATIONS_DIR
        sql_files = sorted(target_dir.glob("*.sql"))
        applied_now: list[str] = []

        with self.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            existing = {
                row["version"]
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }

            for sql_file in sql_files:
                version = sql_file.name
                if version in existing:
                    continue
                sql = sql_file.read_text(encoding="utf-8")
                conn.executescript(sql)
                # executescript resets connection transaction state; re-ensure pragmas
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute("INSERT INTO schema_migrations(version) VALUES (?)", (version,))
                applied_now.append(version)

        return applied_now

    def get_vec_version(self) -> str:
        with self.connection() as conn:
            row = conn.execute("SELECT vec_version() AS v").fetchone()
            return str(row["v"]) if row is not None else ""
