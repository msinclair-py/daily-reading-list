"""Local SQLite persistence for seen Papers and dated Digests."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
import sqlite3
from typing import TypeVar

from daily_reading_list.domain import Digest, DigestPaper
from daily_reading_list.identity import DeduplicatedCandidate, PaperIdentity

_T = TypeVar("_T")


def _extract_legacy_identity_rows(rows: Iterable[sqlite3.Row]) -> list[tuple[str, str]]:
    return [
        (identity_key, entry.paper.paper_id)
        for row in rows
        for entry in [DigestPaper.model_validate_json(str(row["payload_json"]))]
        for identity_key in PaperIdentity.from_paper(entry.paper).keys
    ]


def _hydrate_digest(digest_row: sqlite3.Row, paper_rows: Iterable[sqlite3.Row]) -> Digest:
    papers = [
        DigestPaper.model_validate_json(str(row["payload_json"]))
        for row in paper_rows
    ]
    papers.sort(key=DigestPaper.rank_key)
    return Digest(
        digest_date=date.fromisoformat(str(digest_row["digest_date"])),
        generated_at=datetime.fromisoformat(str(digest_row["generated_at"])),
        papers=papers,
    )


class SqliteDigestStore:
    """Persists seen-Paper identities and dated Digest editions in local SQLite."""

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
            conn = sqlite3.connect(f"file:{escaped}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _read_snapshot(self, reader: Callable[[sqlite3.Connection, set[str]], _T], default: _T) -> _T:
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
                conn.rollback()

    def _initialize_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_papers (
                    paper_id TEXT PRIMARY KEY
                );

                CREATE TABLE IF NOT EXISTS seen_paper_identities (
                    identity_key TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS digests (
                    digest_date TEXT PRIMARY KEY,
                    generated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS digest_papers (
                    digest_date TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (digest_date, paper_id),
                    FOREIGN KEY (digest_date) REFERENCES digests(digest_date)
                );
                """
            )
            existing_identities = conn.execute(
                "SELECT 1 FROM seen_paper_identities LIMIT 1"
            ).fetchone()
            if existing_identities is None:
                legacy_rows = conn.execute(
                    "SELECT payload_json FROM digest_papers"
                ).fetchall()
                backfill_rows = _extract_legacy_identity_rows(legacy_rows)
                if backfill_rows:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO seen_paper_identities (identity_key, paper_id)
                        VALUES (?, ?)
                        """,
                        backfill_rows,
                    )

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

    def get_latest_digest_timestamp(self) -> datetime | None:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> datetime | None:
            if "digests" not in tables:
                return None
            rows = conn.execute("SELECT generated_at FROM digests").fetchall()
            if not rows:
                return None
            timestamps: list[datetime] = []
            for row in rows:
                parsed = datetime.fromisoformat(str(row["generated_at"]))
                timestamps.append(
                    parsed.replace(tzinfo=UTC)
                    if parsed.tzinfo is None
                    else parsed.astimezone(UTC)
                )
            return max(timestamps)

        return self._read_snapshot(_read, default=None)

    def persist_digest_run(
        self,
        *,
        digest_date: date,
        generated_at: datetime,
        seen_candidates: Sequence[DeduplicatedCandidate],
        new_papers: Sequence[DigestPaper],
    ) -> Digest:
        if self._read_only:
            msg = "Cannot persist Digest run on a read-only SqliteDigestStore."
            raise RuntimeError(msg)

        date_key = digest_date.isoformat()
        generated_iso = generated_at.isoformat()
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

        with closing(self._connect()) as conn, conn:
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
            if new_papers:
                conn.execute(
                    """
                    INSERT INTO digests (digest_date, generated_at)
                    VALUES (?, ?)
                    ON CONFLICT(digest_date) DO UPDATE SET generated_at = excluded.generated_at
                    """,
                    (date_key, generated_iso),
                )
            else:
                conn.execute(
                    "INSERT OR IGNORE INTO digests (digest_date, generated_at) VALUES (?, ?)",
                    (date_key, generated_iso),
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

        return self.load_digest(digest_date)

    def find_digest(self, digest_date: date) -> Digest | None:
        try:
            return self.load_digest(digest_date)
        except KeyError:
            return None

    def list_digests(self) -> list[Digest]:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> list[Digest]:
            if not tables:
                return []
            digest_rows = conn.execute(
                "SELECT digest_date, generated_at FROM digests ORDER BY digest_date DESC"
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
            if not tables:
                return None
            digest_rows = conn.execute(
                "SELECT digest_date, generated_at FROM digests WHERE digest_date = ?",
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
