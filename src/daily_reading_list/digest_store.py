"""Local WAL-mode SQLite persistence for Shared Digests, Profiles, Personal Digests, and Feedback."""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TypeVar

from daily_reading_list.domain import (
    DiagnosticFailureBanner,
    Digest,
    DigestPaper,
    Feedback,
    FeedbackPaperSnapshot,
    FeedbackSentiment,
    LayoutPreference,
    OriginDigestKind,
    Paper,
    PersonalDigest,
    Profile,
    ProfileSession,
    ProfileStatus,
)
from daily_reading_list.identity import DeduplicatedCandidate, PaperIdentity

_T = TypeVar("_T")
SESSION_SLIDING_TTL = timedelta(days=30)


def _parse_utc_datetime(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _parse_optional_utc_datetime(raw: object) -> datetime | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return _parse_utc_datetime(text)


def _extract_legacy_identity_rows(rows: Iterable[sqlite3.Row]) -> list[tuple[str, str]]:
    return [
        (identity_key, entry.paper.paper_id)
        for row in rows
        for entry in [DigestPaper.model_validate_json(str(row["payload_json"]))]
        for identity_key in PaperIdentity.from_paper(entry.paper).keys
    ]


def _parse_warnings_json(raw_warnings: object) -> list[str]:
    if raw_warnings is None:
        return []
    parsed_warnings = json.loads(str(raw_warnings))
    return [str(item) for item in parsed_warnings] if isinstance(parsed_warnings, list) else []


def _hydrate_digest(digest_row: sqlite3.Row, paper_rows: Iterable[sqlite3.Row]) -> Digest:
    papers = [
        DigestPaper.model_validate_json(str(row["payload_json"]))
        for row in paper_rows
    ]
    papers.sort(key=DigestPaper.rank_key)
    row_keys = set(digest_row.keys())
    warnings = (
        _parse_warnings_json(digest_row["warnings_json"])
        if "warnings_json" in row_keys
        else []
    )
    return Digest(
        digest_date=date.fromisoformat(str(digest_row["digest_date"])),
        generated_at=_parse_utc_datetime(str(digest_row["generated_at"])),
        papers=papers,
        warnings=warnings,
    )


def _hydrate_personal_digest(
    digest_row: sqlite3.Row,
    paper_rows: Iterable[sqlite3.Row],
) -> PersonalDigest:
    ordered_rows = sorted(paper_rows, key=lambda r: int(r["position"]))
    papers = [
        DigestPaper.model_validate_json(str(row["payload_json"]))
        for row in ordered_rows
    ]
    return PersonalDigest(
        profile_id=str(digest_row["profile_id"]),
        digest_date=date.fromisoformat(str(digest_row["digest_date"])),
        generated_at=_parse_utc_datetime(str(digest_row["generated_at"])),
        papers=papers,
        warnings=_parse_warnings_json(digest_row["warnings_json"]),
        topics_fingerprint=str(digest_row["topics_fingerprint"]),
        watermark_at=_parse_optional_utc_datetime(digest_row["watermark_at"]),
    )


def _hydrate_profile(row: sqlite3.Row) -> Profile:
    status_val: ProfileStatus = "disabled" if str(row["status"]) == "disabled" else "active"
    layout_val: LayoutPreference = (
        "field_grid" if str(row["default_layout"]) == "field_grid" else "workbench"
    )
    return Profile(
        profile_id=str(row["profile_id"]),
        handle=str(row["handle"]),
        display_name=str(row["display_name"]),
        password_hash=str(row["password_hash"]),
        status=status_val,
        default_layout=layout_val,
        created_at=_parse_utc_datetime(str(row["created_at"])),
        last_login_at=_parse_optional_utc_datetime(row["last_login_at"]),
        last_curation_status=(
            str(row["last_curation_status"])
            if row["last_curation_status"] is not None
            else None
        ),
        last_curation_error=(
            str(row["last_curation_error"])
            if row["last_curation_error"] is not None
            else None
        ),
        last_curated_at=_parse_optional_utc_datetime(row["last_curated_at"]),
    )


def _hydrate_session(row: sqlite3.Row) -> ProfileSession:
    return ProfileSession(
        session_token_hash=str(row["session_token_hash"]),
        profile_id=str(row["profile_id"]),
        csrf_token=str(row["csrf_token"]),
        created_at=_parse_utc_datetime(str(row["created_at"])),
        expires_at=_parse_utc_datetime(str(row["expires_at"])),
        last_seen_at=_parse_utc_datetime(str(row["last_seen_at"])),
    )


def _hydrate_feedback(row: sqlite3.Row) -> Feedback:
    sentiment_val: FeedbackSentiment = "down" if str(row["sentiment"]) == "down" else "up"
    raw_keys = json.loads(str(row["identity_keys_json"]))
    identity_keys = [str(item) for item in raw_keys] if isinstance(raw_keys, list) else []
    snapshot = FeedbackPaperSnapshot.model_validate_json(str(row["paper_snapshot_json"]))
    return Feedback(
        profile_id=str(row["profile_id"]),
        paper_id=str(row["paper_id"]),
        sentiment=sentiment_val,
        identity_keys=identity_keys,
        snapshot=snapshot,
        created_at=_parse_utc_datetime(str(row["created_at"])),
        updated_at=_parse_utc_datetime(str(row["updated_at"])),
    )


def _digests_columns(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("PRAGMA table_info(digests)").fetchall()
    return {str(row["name"]) for row in rows}


def _digest_select_columns(conn: sqlite3.Connection) -> str:
    return (
        "digest_date, generated_at, warnings_json"
        if "warnings_json" in _digests_columns(conn)
        else "digest_date, generated_at"
    )


def feedback_sentiment_for_paper(
    feedback_items: Sequence[Feedback],
    paper: Paper,
) -> FeedbackSentiment | None:
    """Reconcile a Paper's active Feedback sentiment across canonical PaperIdentity keys."""
    if not feedback_items:
        return None
    target_identity = PaperIdentity.from_paper(paper)
    for item in feedback_items:
        item_identity = PaperIdentity.from_raw_keys(
            item.identity_keys,
            paper_ids=(item.paper_id,),
        )
        if target_identity.overlaps(item_identity):
            return item.sentiment
    return None


class SqliteDigestStore:
    """Persists Shared Digests, Profiles, sessions, Personal Digests, Feedback, and diagnostics."""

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
            msg = "Cannot execute write transaction on a read-only SqliteDigestStore."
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
            digest_cols = _digests_columns(conn)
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
                backfill_rows = _extract_legacy_identity_rows(legacy_rows)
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
                    status TEXT NOT NULL CHECK (status IN ('active', 'disabled')),
                    default_layout TEXT NOT NULL DEFAULT 'workbench'
                        CHECK (default_layout IN ('workbench', 'field_grid')),
                    created_at TEXT NOT NULL,
                    last_login_at TEXT,
                    last_curation_status TEXT,
                    last_curation_error TEXT,
                    last_curated_at TEXT
                )
                """
            )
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

    # ------------------------------------------------------------------
    # Global Shared Digest & Seen Identity methods
    # ------------------------------------------------------------------

    def get_seen_identity(self) -> PaperIdentity:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> PaperIdentity:
            id_rows = (
                conn.execute("SELECT paper_id FROM seen_papers").fetchall()
                if "seen_papers" in tables
                else []
            )
            key_rows = (
                conn.execute("SELECT identity_key FROM seen_paper_identities").fetchall()
                if "seen_paper_identities" in tables
                else []
            )
            raw_keys = [str(row["identity_key"]) for row in key_rows]
            if not raw_keys and "digest_papers" in tables:
                legacy_rows = conn.execute("SELECT payload_json FROM digest_papers").fetchall()
                raw_keys = [key for key, _ in _extract_legacy_identity_rows(legacy_rows)]
            return PaperIdentity.from_raw_keys(
                raw_keys,
                paper_ids=(str(row["paper_id"]) for row in id_rows),
            )

        return self._read_snapshot(
            _read,
            default=PaperIdentity.from_raw_keys((), paper_ids=()),
        )

    def get_published_shared_digest_identity(self) -> PaperIdentity:
        """Identity union of all Papers published across historical and same-day Shared Digests."""

        def _read(conn: sqlite3.Connection, tables: set[str]) -> PaperIdentity:
            if "digest_papers" not in tables:
                return PaperIdentity()
            rows = conn.execute("SELECT payload_json FROM digest_papers").fetchall()
            keys: set[str] = set()
            for row in rows:
                entry = DigestPaper.model_validate_json(str(row["payload_json"]))
                keys.update(PaperIdentity.from_paper(entry.paper).keys)
            return PaperIdentity(frozenset(keys))

        return self._read_snapshot(_read, default=PaperIdentity())

    def get_latest_digest_timestamp(self) -> datetime | None:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> datetime | None:
            if "digests" not in tables:
                return None
            cols = _digests_columns(conn)
            expr = (
                "COALESCE(watermark_at, generated_at) AS effective_ts"
                if "watermark_at" in cols
                else "generated_at AS effective_ts"
            )
            rows = conn.execute(f"SELECT {expr} FROM digests").fetchall()
            if not rows:
                return None
            return max(_parse_utc_datetime(str(row["effective_ts"])) for row in rows)

        return self._read_snapshot(_read, default=None)

    def persist_digest_run(
        self,
        *,
        digest_date: date,
        generated_at: datetime,
        seen_candidates: Sequence[DeduplicatedCandidate],
        new_papers: Sequence[DigestPaper],
        warnings: Sequence[str] = (),
        watermark_at: datetime | None = None,
    ) -> Digest:
        if self._read_only:
            msg = "Cannot persist Digest run on a read-only SqliteDigestStore."
            raise RuntimeError(msg)

        date_key = digest_date.isoformat()
        generated_iso = generated_at.isoformat()
        watermark_iso = (watermark_at or generated_at).isoformat()
        warnings_json = json.dumps(list(warnings))
        all_candidates = [
            *seen_candidates,
            *(
                DeduplicatedCandidate(
                    paper=entry.paper,
                    identity=PaperIdentity.from_paper(entry.paper),
                )
                for entry in new_papers
            ),
        ]
        identity_rows = [
            (identity_key, candidate.paper.paper_id)
            for candidate in all_candidates
            for identity_key in candidate.identity.keys
        ]

        with self._write_tx() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO seen_papers (paper_id) VALUES (?)",
                [(candidate.paper.paper_id,) for candidate in all_candidates],
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO seen_paper_identities (identity_key, paper_id)
                VALUES (?, ?)
                """,
                identity_rows,
            )
            conn.execute(
                """
                INSERT INTO digests (digest_date, generated_at, warnings_json, watermark_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(digest_date) DO UPDATE SET
                    generated_at = CASE
                        WHEN ? THEN excluded.generated_at
                        ELSE digests.generated_at
                    END,
                    warnings_json = excluded.warnings_json,
                    watermark_at = excluded.watermark_at
                """,
                (
                    date_key,
                    generated_iso,
                    warnings_json,
                    watermark_iso,
                    1 if new_papers else 0,
                ),
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO digest_papers (digest_date, paper_id, payload_json)
                VALUES (?, ?, ?)
                """,
                [
                    (date_key, item.paper.paper_id, item.model_dump_json())
                    for item in new_papers
                ],
            )
            conn.execute("DELETE FROM run_diagnostics")

        return self.load_digest(digest_date)

    def find_digest(self, digest_date: date) -> Digest | None:
        try:
            return self.load_digest(digest_date)
        except KeyError:
            return None

    def list_digest_dates(self) -> list[date]:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> list[date]:
            if "digests" not in tables:
                return []
            rows = conn.execute(
                "SELECT digest_date FROM digests ORDER BY digest_date DESC"
            ).fetchall()
            return [date.fromisoformat(str(row["digest_date"])) for row in rows]

        return self._read_snapshot(_read, default=[])

    def list_digests(self) -> list[Digest]:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> list[Digest]:
            if not tables or "digests" not in tables:
                return []
            select_cols = _digest_select_columns(conn)
            digest_rows = conn.execute(
                f"SELECT {select_cols} FROM digests ORDER BY digest_date DESC"
            ).fetchall()
            if not digest_rows:
                return []

            paper_rows = conn.execute(
                "SELECT digest_date, payload_json FROM digest_papers"
            ).fetchall()
            paper_rows_by_date: dict[str, list[sqlite3.Row]] = {}
            for row in paper_rows:
                paper_rows_by_date.setdefault(str(row["digest_date"]), []).append(row)

            return [
                _hydrate_digest(
                    digest_row,
                    paper_rows_by_date.get(str(digest_row["digest_date"]), ()),
                )
                for digest_row in digest_rows
            ]

        return self._read_snapshot(_read, default=[])

    def load_digest(self, digest_date: date) -> Digest:
        date_key = digest_date.isoformat()

        def _read(conn: sqlite3.Connection, tables: set[str]) -> Digest | None:
            if not tables or "digests" not in tables:
                return None
            select_cols = _digest_select_columns(conn)
            digest_rows = conn.execute(
                f"SELECT {select_cols} FROM digests WHERE digest_date = ?",
                (date_key,),
            ).fetchall()
            if not digest_rows:
                return None

            paper_rows = conn.execute(
                "SELECT payload_json FROM digest_papers WHERE digest_date = ?",
                (date_key,),
            ).fetchall()
            return _hydrate_digest(digest_rows[0], paper_rows)

        loaded = self._read_snapshot(_read, default=None)
        if loaded is None:
            msg = f"Digest for {date_key} not found in SQLite store."
            raise KeyError(msg)
        return loaded

    # ------------------------------------------------------------------
    # Global run_diagnostics methods
    # ------------------------------------------------------------------

    def record_run_diagnostic(self, banner: DiagnosticFailureBanner) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO run_diagnostics (singleton_id, failed_at, heading, summary, remediation)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton_id) DO UPDATE SET
                    failed_at = excluded.failed_at,
                    heading = excluded.heading,
                    summary = excluded.summary,
                    remediation = excluded.remediation
                """,
                (
                    banner.failed_at.isoformat(),
                    banner.heading,
                    banner.summary,
                    banner.remediation,
                ),
            )

    def clear_run_diagnostic(self) -> None:
        with self._write_tx() as conn:
            conn.execute("DELETE FROM run_diagnostics")

    def get_run_diagnostic(self) -> DiagnosticFailureBanner | None:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> DiagnosticFailureBanner | None:
            if "run_diagnostics" not in tables:
                return None
            row = conn.execute(
                "SELECT failed_at, heading, summary, remediation "
                "FROM run_diagnostics WHERE singleton_id = 1"
            ).fetchone()
            if row is None:
                return None
            return DiagnosticFailureBanner(
                failed_at=_parse_utc_datetime(str(row["failed_at"])),
                heading=str(row["heading"]),
                summary=str(row["summary"]),
                remediation=str(row["remediation"]),
            )

        return self._read_snapshot(_read, default=None)

    # ------------------------------------------------------------------
    # Invite-only Profile & Session methods
    # ------------------------------------------------------------------

    def create_profile(
        self,
        *,
        handle: str,
        display_name: str,
        password_hash: str,
        created_at: datetime,
    ) -> Profile:
        profile_id = f"prof_{secrets.token_hex(12)}"
        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT 1 FROM profiles WHERE handle = ?",
                (handle,),
            ).fetchone()
            if existing is not None:
                msg = f"Profile '{handle}' already exists."
                raise ValueError(msg)
            conn.execute(
                """
                INSERT INTO profiles (
                    profile_id, handle, display_name, password_hash, status,
                    default_layout, created_at
                )
                VALUES (?, ?, ?, ?, 'active', 'workbench', ?)
                """,
                (
                    profile_id,
                    handle,
                    display_name,
                    password_hash,
                    created_at.isoformat(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            assert row is not None
            return _hydrate_profile(row)

    def find_profile_by_handle(self, handle: str) -> Profile | None:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> Profile | None:
            if "profiles" not in tables:
                return None
            row = conn.execute(
                "SELECT * FROM profiles WHERE handle = ?",
                (handle,),
            ).fetchone()
            return _hydrate_profile(row) if row is not None else None

        return self._read_snapshot(_read, default=None)

    def find_profile_by_id(self, profile_id: str) -> Profile | None:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> Profile | None:
            if "profiles" not in tables:
                return None
            row = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            return _hydrate_profile(row) if row is not None else None

        return self._read_snapshot(_read, default=None)

    def list_profiles(self, *, active_only: bool = False) -> list[Profile]:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> list[Profile]:
            if "profiles" not in tables:
                return []
            if active_only:
                rows = conn.execute(
                    "SELECT * FROM profiles WHERE status = 'active' ORDER BY handle ASC"
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM profiles ORDER BY handle ASC").fetchall()
            return [_hydrate_profile(row) for row in rows]

        return self._read_snapshot(_read, default=[])

    def reset_profile_password(self, *, handle: str, password_hash: str) -> Profile:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT profile_id FROM profiles WHERE handle = ?",
                (handle,),
            ).fetchone()
            if row is None:
                raise KeyError(handle)
            profile_id = str(row["profile_id"])
            conn.execute(
                "UPDATE profiles SET password_hash = ? WHERE profile_id = ?",
                (password_hash, profile_id),
            )
            conn.execute(
                "DELETE FROM profile_sessions WHERE profile_id = ?",
                (profile_id,),
            )
            updated = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            assert updated is not None
            return _hydrate_profile(updated)

    def set_profile_status(self, *, handle: str, status: ProfileStatus) -> Profile:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT profile_id FROM profiles WHERE handle = ?",
                (handle,),
            ).fetchone()
            if row is None:
                raise KeyError(handle)
            profile_id = str(row["profile_id"])
            conn.execute(
                "UPDATE profiles SET status = ? WHERE profile_id = ?",
                (status, profile_id),
            )
            if status == "disabled":
                conn.execute(
                    "DELETE FROM profile_sessions WHERE profile_id = ?",
                    (profile_id,),
                )
            updated = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            assert updated is not None
            return _hydrate_profile(updated)

    def delete_profile(self, *, handle: str) -> None:
        with self._write_tx() as conn:
            cursor = conn.execute("DELETE FROM profiles WHERE handle = ?", (handle,))
            if cursor.rowcount == 0:
                raise KeyError(handle)

    def update_profile_default_layout(
        self,
        *,
        profile_id: str,
        default_layout: LayoutPreference,
    ) -> Profile:
        with self._write_tx() as conn:
            cursor = conn.execute(
                "UPDATE profiles SET default_layout = ? WHERE profile_id = ?",
                (default_layout, profile_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(profile_id)
            updated = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            assert updated is not None
            return _hydrate_profile(updated)

    def update_profile_curation_status(
        self,
        *,
        profile_id: str,
        status: str | None,
        error: str | None,
        curated_at: datetime | None,
    ) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE profiles
                SET last_curation_status = ?,
                    last_curation_error = ?,
                    last_curated_at = ?
                WHERE profile_id = ?
                """,
                (
                    status,
                    error,
                    curated_at.isoformat() if curated_at is not None else None,
                    profile_id,
                ),
            )

    def clear_profile_config_curation_error(self, *, profile_id: str) -> None:
        """Clear malformed-topics.json curation error immediately upon a valid `/profile/topics` save."""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT last_curation_status, last_curation_error FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            if row is None:
                return
            err_text = str(row["last_curation_error"] or "")
            if "topics.json" in err_text.lower() or "topic" in err_text.lower() or "json" in err_text.lower():
                conn.execute(
                    """
                    UPDATE profiles
                    SET last_curation_error = NULL,
                        last_curation_status = CASE
                            WHEN last_curation_status = 'error' THEN NULL
                            ELSE last_curation_status
                        END
                    WHERE profile_id = ?
                    """,
                    (profile_id,),
                )

    def create_session(
        self,
        *,
        profile_id: str,
        session_token_hash: str,
        csrf_token: str,
        now: datetime,
    ) -> ProfileSession:
        expires_at = now + SESSION_SLIDING_TTL
        now_iso = now.isoformat()
        expires_iso = expires_at.isoformat()
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE profiles SET last_login_at = ? WHERE profile_id = ?",
                (now_iso, profile_id),
            )
            conn.execute(
                """
                INSERT INTO profile_sessions (
                    session_token_hash, profile_id, csrf_token,
                    created_at, expires_at, last_seen_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_token_hash, profile_id, csrf_token, now_iso, expires_iso, now_iso),
            )
            row = conn.execute(
                "SELECT * FROM profile_sessions WHERE session_token_hash = ?",
                (session_token_hash,),
            ).fetchone()
            assert row is not None
            return _hydrate_session(row)

    def authenticate_session(
        self,
        *,
        session_token_hash: str,
        now: datetime,
    ) -> tuple[Profile, ProfileSession] | None:
        if not self.db_path.is_file():
            return None
        if self._read_only:
            def _read_ro(
                conn: sqlite3.Connection,
                tables: set[str],
            ) -> tuple[Profile, ProfileSession] | None:
                if "profile_sessions" not in tables or "profiles" not in tables:
                    return None
                row = conn.execute(
                    "SELECT * FROM profile_sessions WHERE session_token_hash = ?",
                    (session_token_hash,),
                ).fetchone()
                if row is None:
                    return None
                sess = _hydrate_session(row)
                if sess.expires_at <= now:
                    return None
                prof_row = conn.execute(
                    "SELECT * FROM profiles WHERE profile_id = ? AND status = 'active'",
                    (sess.profile_id,),
                ).fetchone()
                if prof_row is None:
                    return None
                return _hydrate_profile(prof_row), sess

            return self._read_snapshot(_read_ro, default=None)

        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM profile_sessions WHERE session_token_hash = ?",
                (session_token_hash,),
            ).fetchone()
            if row is None:
                return None
            sess = _hydrate_session(row)
            if sess.expires_at <= now:
                conn.execute(
                    "DELETE FROM profile_sessions WHERE session_token_hash = ?",
                    (session_token_hash,),
                )
                return None
            prof_row = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (sess.profile_id,),
            ).fetchone()
            if prof_row is None or str(prof_row["status"]) != "active":
                conn.execute(
                    "DELETE FROM profile_sessions WHERE session_token_hash = ?",
                    (session_token_hash,),
                )
                return None
            new_expires = (now + SESSION_SLIDING_TTL).isoformat()
            now_iso = now.isoformat()
            conn.execute(
                """
                UPDATE profile_sessions
                SET expires_at = ?, last_seen_at = ?
                WHERE session_token_hash = ?
                """,
                (new_expires, now_iso, session_token_hash),
            )
            refreshed = conn.execute(
                "SELECT * FROM profile_sessions WHERE session_token_hash = ?",
                (session_token_hash,),
            ).fetchone()
            assert refreshed is not None
            return _hydrate_profile(prof_row), _hydrate_session(refreshed)

    def delete_session(self, *, session_token_hash: str) -> None:
        if not self.db_path.is_file():
            return
        with self._write_tx() as conn:
            conn.execute(
                "DELETE FROM profile_sessions WHERE session_token_hash = ?",
                (session_token_hash,),
            )

    # ------------------------------------------------------------------
    # Personal Digest & Topic-scoped seen-Paper identity methods
    # ------------------------------------------------------------------

    def get_delivered_personal_digest_identity(self, profile_id: str) -> PaperIdentity:
        """Permanent per-Profile exclusion set of all previously delivered Personal Digest Papers."""

        def _read(conn: sqlite3.Connection, tables: set[str]) -> PaperIdentity:
            if "personal_digest_papers" not in tables:
                return PaperIdentity()
            rows = conn.execute(
                "SELECT payload_json FROM personal_digest_papers WHERE profile_id = ?",
                (profile_id,),
            ).fetchall()
            keys: set[str] = set()
            for row in rows:
                entry = DigestPaper.model_validate_json(str(row["payload_json"]))
                keys.update(PaperIdentity.from_paper(entry.paper).keys)
            return PaperIdentity(frozenset(keys))

        return self._read_snapshot(_read, default=PaperIdentity())

    def get_profile_seen_identity(
        self,
        *,
        profile_id: str,
        topics_fingerprint: str,
    ) -> PaperIdentity:
        """Evaluated Triage seen cache scoped strictly to (profile_id, topics_fingerprint)."""

        def _read(conn: sqlite3.Connection, tables: set[str]) -> PaperIdentity:
            if "profile_seen_paper_identities" not in tables:
                return PaperIdentity()
            rows = conn.execute(
                """
                SELECT identity_key, paper_id
                FROM profile_seen_paper_identities
                WHERE profile_id = ? AND topics_fingerprint = ?
                """,
                (profile_id, topics_fingerprint),
            ).fetchall()
            return PaperIdentity.from_raw_keys(
                (str(row["identity_key"]) for row in rows),
                paper_ids=(str(row["paper_id"]) for row in rows),
            )

        return self._read_snapshot(_read, default=PaperIdentity())

    def get_latest_personal_digest_timestamp(self, profile_id: str) -> datetime | None:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> datetime | None:
            if "personal_digests" not in tables:
                return None
            rows = conn.execute(
                """
                SELECT COALESCE(watermark_at, generated_at) AS effective_ts
                FROM personal_digests
                WHERE profile_id = ?
                """,
                (profile_id,),
            ).fetchall()
            if not rows:
                return None
            return max(_parse_utc_datetime(str(row["effective_ts"])) for row in rows)

        return self._read_snapshot(_read, default=None)

    def persist_personal_digest_run(
        self,
        *,
        profile_id: str,
        digest_date: date,
        generated_at: datetime,
        topics_fingerprint: str,
        seen_candidates: Sequence[DeduplicatedCandidate],
        new_papers: Sequence[DigestPaper],
        warnings: Sequence[str] = (),
        watermark_at: datetime | None = None,
    ) -> PersonalDigest:
        date_key = digest_date.isoformat()
        generated_iso = generated_at.isoformat()
        watermark_iso = (watermark_at or generated_at).isoformat()
        warnings_json = json.dumps(list(warnings))

        all_candidates = [
            *seen_candidates,
            *(
                DeduplicatedCandidate(
                    paper=entry.paper,
                    identity=PaperIdentity.from_paper(entry.paper),
                )
                for entry in new_papers
            ),
        ]
        identity_rows = [
            (profile_id, topics_fingerprint, identity_key, candidate.paper.paper_id)
            for candidate in all_candidates
            for identity_key in candidate.identity.keys
        ]

        with self._write_tx() as conn:
            # Prune obsolete seen caches for older topics_fingerprints of this Profile
            conn.execute(
                """
                DELETE FROM profile_seen_paper_identities
                WHERE profile_id = ? AND topics_fingerprint != ?
                """,
                (profile_id, topics_fingerprint),
            )
            if identity_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO profile_seen_paper_identities (
                        profile_id, topics_fingerprint, identity_key, paper_id
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    identity_rows,
                )

            conn.execute(
                """
                INSERT INTO personal_digests (
                    profile_id, digest_date, generated_at, warnings_json,
                    watermark_at, topics_fingerprint
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id, digest_date) DO UPDATE SET
                    generated_at = CASE
                        WHEN ? THEN excluded.generated_at
                        ELSE personal_digests.generated_at
                    END,
                    warnings_json = excluded.warnings_json,
                    watermark_at = excluded.watermark_at,
                    topics_fingerprint = excluded.topics_fingerprint
                """,
                (
                    profile_id,
                    date_key,
                    generated_iso,
                    warnings_json,
                    watermark_iso,
                    topics_fingerprint,
                    1 if new_papers else 0,
                ),
            )

            existing_rows = conn.execute(
                """
                SELECT paper_id, payload_json
                FROM personal_digest_papers
                WHERE profile_id = ? AND digest_date = ?
                """,
                (profile_id, date_key),
            ).fetchall()
            merged_by_id: dict[str, DigestPaper] = {
                str(r["paper_id"]): DigestPaper.model_validate_json(str(r["payload_json"]))
                for r in existing_rows
            }
            for item in new_papers:
                merged_by_id.setdefault(item.paper.paper_id, item)

            ordered_papers = sorted(merged_by_id.values(), key=DigestPaper.rank_key)
            conn.execute(
                "DELETE FROM personal_digest_papers WHERE profile_id = ? AND digest_date = ?",
                (profile_id, date_key),
            )
            if ordered_papers:
                conn.executemany(
                    """
                    INSERT INTO personal_digest_papers (
                        profile_id, digest_date, paper_id, position, payload_json
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            profile_id,
                            date_key,
                            item.paper.paper_id,
                            pos,
                            item.model_dump_json(),
                        )
                        for pos, item in enumerate(ordered_papers)
                    ],
                )

            curation_status = "degraded" if warnings else "ok"
            conn.execute(
                """
                UPDATE profiles
                SET last_curation_status = ?,
                    last_curation_error = NULL,
                    last_curated_at = ?
                WHERE profile_id = ?
                """,
                (curation_status, generated_iso, profile_id),
            )

        loaded = self.find_personal_digest(profile_id, digest_date)
        assert loaded is not None
        return loaded

    def find_personal_digest(
        self,
        profile_id: str,
        digest_date: date,
    ) -> PersonalDigest | None:
        date_key = digest_date.isoformat()

        def _read(conn: sqlite3.Connection, tables: set[str]) -> PersonalDigest | None:
            if "personal_digests" not in tables:
                return None
            row = conn.execute(
                "SELECT * FROM personal_digests WHERE profile_id = ? AND digest_date = ?",
                (profile_id, date_key),
            ).fetchone()
            if row is None:
                return None
            paper_rows = conn.execute(
                """
                SELECT position, payload_json
                FROM personal_digest_papers
                WHERE profile_id = ? AND digest_date = ?
                ORDER BY position ASC
                """,
                (profile_id, date_key),
            ).fetchall()
            return _hydrate_personal_digest(row, paper_rows)

        return self._read_snapshot(_read, default=None)

    # ------------------------------------------------------------------
    # Feedback capture & canonical PaperIdentity reconciliation
    # ------------------------------------------------------------------

    def _resolve_curated_paper_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        profile_id: str,
        paper_id: str,
        digest_date_hint: date | None,
    ) -> tuple[DigestPaper, OriginDigestKind, date] | None:
        hint_iso = digest_date_hint.isoformat() if digest_date_hint is not None else None
        if hint_iso is not None:
            pers_row = conn.execute(
                """
                SELECT digest_date, payload_json
                FROM personal_digest_papers
                WHERE profile_id = ? AND paper_id = ? AND digest_date = ?
                """,
                (profile_id, paper_id, hint_iso),
            ).fetchone()
            if pers_row is not None:
                return (
                    DigestPaper.model_validate_json(str(pers_row["payload_json"])),
                    "personal",
                    date.fromisoformat(str(pers_row["digest_date"])),
                )

        pers_latest = conn.execute(
            """
            SELECT digest_date, payload_json
            FROM personal_digest_papers
            WHERE profile_id = ? AND paper_id = ?
            ORDER BY digest_date DESC
            LIMIT 1
            """,
            (profile_id, paper_id),
        ).fetchone()
        if pers_latest is not None:
            return (
                DigestPaper.model_validate_json(str(pers_latest["payload_json"])),
                "personal",
                date.fromisoformat(str(pers_latest["digest_date"])),
            )

        if hint_iso is not None:
            shared_row = conn.execute(
                """
                SELECT digest_date, payload_json
                FROM digest_papers
                WHERE paper_id = ? AND digest_date = ?
                """,
                (paper_id, hint_iso),
            ).fetchone()
            if shared_row is not None:
                return (
                    DigestPaper.model_validate_json(str(shared_row["payload_json"])),
                    "shared",
                    date.fromisoformat(str(shared_row["digest_date"])),
                )

        shared_latest = conn.execute(
            """
            SELECT digest_date, payload_json
            FROM digest_papers
            WHERE paper_id = ?
            ORDER BY digest_date DESC
            LIMIT 1
            """,
            (paper_id,),
        ).fetchone()
        if shared_latest is not None:
            return (
                DigestPaper.model_validate_json(str(shared_latest["payload_json"])),
                "shared",
                date.fromisoformat(str(shared_latest["digest_date"])),
            )
        return None

    def set_feedback(
        self,
        *,
        profile_id: str,
        paper_id: str,
        sentiment: FeedbackSentiment | None,
        now: datetime,
        digest_date_hint: date | None = None,
    ) -> tuple[FeedbackSentiment | None, datetime]:
        now_iso = now.isoformat()
        with self._write_tx() as conn:
            resolved = self._resolve_curated_paper_in_tx(
                conn,
                profile_id=profile_id,
                paper_id=paper_id,
                digest_date_hint=digest_date_hint,
            )
            existing_rows = conn.execute(
                "SELECT * FROM feedback WHERE profile_id = ?",
                (profile_id,),
            ).fetchall()
            existing_feedback = [_hydrate_feedback(r) for r in existing_rows]

            if resolved is None:
                # Allow clearing an already-recorded feedback entry by its exact stored paper_id
                direct_matches = [fb for fb in existing_feedback if fb.paper_id == paper_id]
                if sentiment is None and direct_matches:
                    conn.execute(
                        "DELETE FROM feedback WHERE profile_id = ? AND paper_id = ?",
                        (profile_id, paper_id),
                    )
                    return None, now
                raise KeyError(paper_id)

            digest_paper, origin_kind, origin_date = resolved
            target_identity = PaperIdentity.from_paper(digest_paper.paper)
            overlapping: list[Feedback] = []
            for item in existing_feedback:
                item_identity = PaperIdentity.from_raw_keys(
                    item.identity_keys,
                    paper_ids=(item.paper_id,),
                )
                if target_identity.overlaps(item_identity):
                    overlapping.append(item)

            if sentiment is None:
                for item in overlapping:
                    conn.execute(
                        "DELETE FROM feedback WHERE profile_id = ? AND paper_id = ?",
                        (profile_id, item.paper_id),
                    )
                return None, now

            merged_identity = target_identity
            earliest_created = now
            for item in overlapping:
                merged_identity = merged_identity.union(
                    PaperIdentity.from_raw_keys(item.identity_keys, paper_ids=(item.paper_id,))
                )
                earliest_created = min(earliest_created, item.created_at)
                if item.paper_id != digest_paper.paper.paper_id:
                    conn.execute(
                        "DELETE FROM feedback WHERE profile_id = ? AND paper_id = ?",
                        (profile_id, item.paper_id),
                    )

            snapshot = FeedbackPaperSnapshot(
                paper_id=digest_paper.paper.paper_id,
                title=digest_paper.paper.title,
                authors=list(digest_paper.paper.authors),
                published_date=digest_paper.paper.published_date,
                source=digest_paper.paper.source,
                abstract=digest_paper.paper.abstract,
                brief_takeaway=digest_paper.brief.takeaway,
                origin_digest_kind=origin_kind,
                origin_digest_date=origin_date,
                origin_matched_topics=list(digest_paper.matched_topics),
            )
            conn.execute(
                """
                INSERT INTO feedback (
                    profile_id, paper_id, sentiment, identity_keys_json,
                    paper_snapshot_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id, paper_id) DO UPDATE SET
                    sentiment = excluded.sentiment,
                    identity_keys_json = excluded.identity_keys_json,
                    paper_snapshot_json = excluded.paper_snapshot_json,
                    updated_at = excluded.updated_at
                """,
                (
                    profile_id,
                    digest_paper.paper.paper_id,
                    sentiment,
                    json.dumps(sorted(merged_identity.keys)),
                    snapshot.model_dump_json(),
                    earliest_created.isoformat(),
                    now_iso,
                ),
            )
            return sentiment, now

    def list_feedback(self, profile_id: str) -> list[Feedback]:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> list[Feedback]:
            if "feedback" not in tables:
                return []
            rows = conn.execute(
                """
                SELECT * FROM feedback
                WHERE profile_id = ?
                ORDER BY updated_at DESC, paper_id ASC
                """,
                (profile_id,),
            ).fetchall()
            return [_hydrate_feedback(row) for row in rows]

        return self._read_snapshot(_read, default=[])
