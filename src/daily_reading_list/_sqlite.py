"""Shared WAL-mode SQLite connection, schema initialization, and row-parsing base."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Generator, Iterable
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from daily_reading_list.domain import DigestPaper
from daily_reading_list.identity import PaperIdentity

_T = TypeVar("_T")


def parse_utc_datetime(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def parse_optional_utc_datetime(raw: object) -> datetime | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return parse_utc_datetime(text)


def parse_warnings_json(raw_warnings: object) -> list[str]:
    if raw_warnings is None:
        return []
    parsed_warnings = json.loads(str(raw_warnings))
    return [str(item) for item in parsed_warnings] if isinstance(parsed_warnings, list) else []


def extract_legacy_identity_rows(rows: Iterable[sqlite3.Row]) -> list[tuple[str, str]]:
    return [
        (identity_key, entry.paper.paper_id)
        for row in rows
        for entry in [DigestPaper.model_validate_json(str(row["payload_json"]))]
        for identity_key in PaperIdentity.from_paper(entry.paper).keys
    ]


def digests_columns(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("PRAGMA table_info(digests)").fetchall()
    return {str(row["name"]) for row in rows}


def profiles_columns(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("PRAGMA table_info(profiles)").fetchall()
    return {str(row["name"]) for row in rows}


class _SqliteStoreBase:
    """Common WAL-mode SQLite connection, snapshot reader, and schema manager (`ADR-0003`)."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = db_path
        self._read_only = read_only
        if not self._read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._read_only:
            escaped = (
                self.db_path.resolve()
                .as_posix()
                .replace("%", "%25")
                .replace("?", "%3f")
                .replace("#", "%23")
            )
            conn = sqlite3.connect(
                f"file:{escaped}?mode=ro",
                uri=True,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA foreign_keys = ON")
            return conn

        conn = sqlite3.connect(self.db_path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @contextmanager
    def _write_tx(self) -> Generator[sqlite3.Connection]:
        if self._read_only:
            msg = f"Cannot execute write transaction on a read-only {type(self).__name__}."
            raise RuntimeError(msg)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def _read_snapshot(
        self,
        reader: Callable[[sqlite3.Connection, set[str]], _T],
        default: _T,
    ) -> _T:
        if not self.db_path.is_file():
            return default
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            try:
                table_rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
                tables = {str(row["name"]) for row in table_rows}
                return reader(conn, tables)
            finally:
                conn.execute("ROLLBACK")

    def _initialize_schema(self) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_papers (
                    paper_id TEXT PRIMARY KEY
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_paper_identities (
                    identity_key TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS digests (
                    digest_date TEXT PRIMARY KEY,
                    generated_at TEXT NOT NULL,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    watermark_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS digest_papers (
                    digest_date TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (digest_date, paper_id),
                    FOREIGN KEY (digest_date) REFERENCES digests(digest_date)
                )
                """
            )
            digest_cols = digests_columns(conn)
            if "warnings_json" not in digest_cols:
                conn.execute(
                    "ALTER TABLE digests ADD COLUMN warnings_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "watermark_at" not in digest_cols:
                conn.execute("ALTER TABLE digests ADD COLUMN watermark_at TEXT")

            existing_identities = conn.execute(
                "SELECT 1 FROM seen_paper_identities LIMIT 1"
            ).fetchone()
            if existing_identities is None:
                legacy_rows = conn.execute("SELECT payload_json FROM digest_papers").fetchall()
                backfill_rows = extract_legacy_identity_rows(legacy_rows)
                if backfill_rows:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO seen_paper_identities (identity_key, paper_id)
                        VALUES (?, ?)
                        """,
                        backfill_rows,
                    )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    profile_id TEXT PRIMARY KEY,
                    handle TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'reader'
                        CHECK (role IN ('reader', 'admin')),
                    status TEXT NOT NULL CHECK (status IN ('active', 'disabled')),
                    default_layout TEXT NOT NULL DEFAULT 'workbench'
                        CHECK (default_layout IN ('workbench', 'field_grid')),
                    max_papers INTEGER NOT NULL DEFAULT 3,
                    triage_model_profile TEXT,
                    summarizer_model_profile TEXT,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT,
                    last_curation_status TEXT,
                    last_curation_error TEXT,
                    last_curated_at TEXT
                )
                """
            )
            prof_cols = profiles_columns(conn)
            if "role" not in prof_cols:
                conn.execute(
                    "ALTER TABLE profiles ADD COLUMN role TEXT NOT NULL DEFAULT 'reader' "
                    "CHECK (role IN ('reader', 'admin'))"
                )
            if "max_papers" not in prof_cols:
                conn.execute(
                    "ALTER TABLE profiles ADD COLUMN max_papers INTEGER NOT NULL DEFAULT 3"
                )
            if "triage_model_profile" not in prof_cols:
                conn.execute("ALTER TABLE profiles ADD COLUMN triage_model_profile TEXT")
            if "summarizer_model_profile" not in prof_cols:
                conn.execute("ALTER TABLE profiles ADD COLUMN summarizer_model_profile TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_sessions (
                    session_token_hash TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                    csrf_token TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS personal_digests (
                    profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                    digest_date TEXT NOT NULL REFERENCES digests(digest_date),
                    generated_at TEXT NOT NULL,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    watermark_at TEXT,
                    topics_fingerprint TEXT NOT NULL,
                    PRIMARY KEY (profile_id, digest_date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS personal_digest_papers (
                    profile_id TEXT NOT NULL,
                    digest_date TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (profile_id, digest_date, paper_id),
                    FOREIGN KEY (profile_id, digest_date)
                        REFERENCES personal_digests(profile_id, digest_date)
                        ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS profile_seen_paper_identities (
                    profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                    topics_fingerprint TEXT NOT NULL,
                    identity_key TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    PRIMARY KEY (profile_id, topics_fingerprint, identity_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    profile_id TEXT NOT NULL REFERENCES profiles(profile_id) ON DELETE CASCADE,
                    paper_id TEXT NOT NULL,
                    sentiment TEXT NOT NULL CHECK (sentiment IN ('up', 'down')),
                    identity_keys_json TEXT NOT NULL,
                    paper_snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (profile_id, paper_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_diagnostics (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    failed_at TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    remediation TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS site_settings (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    shared_triage_model_profile TEXT,
                    shared_summarizer_model_profile TEXT,
                    updated_at TEXT,
                    updated_by_handle TEXT
                )
                """
            )
