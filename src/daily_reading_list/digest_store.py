"""Local SQLite persistence for seen Papers and dated Digests."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from daily_reading_list.domain import Digest, DigestPaper


class SqliteDigestStore:
    """Persists seen-Paper identifiers and dated Digest editions in local SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_papers (
                    paper_id TEXT PRIMARY KEY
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

    def get_seen_paper_ids(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT paper_id FROM seen_papers").fetchall()
            return {str(row["paper_id"]) for row in rows}

    def count_digest_papers(self, digest_date: date) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM digest_papers WHERE digest_date = ?",
                (digest_date.isoformat(),),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def persist_digest_run(
        self,
        *,
        digest_date: date,
        generated_at: datetime,
        seen_paper_ids: Sequence[str],
        new_papers: Sequence[DigestPaper],
    ) -> Digest:
        date_key = digest_date.isoformat()
        generated_iso = generated_at.isoformat()

        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO seen_papers (paper_id) VALUES (?)",
                [(paper_id,) for paper_id in seen_paper_ids],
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

    def load_digest(self, digest_date: date) -> Digest:
        date_key = digest_date.isoformat()
        with self._connect() as conn:
            digest_row = conn.execute(
                "SELECT digest_date, generated_at FROM digests WHERE digest_date = ?",
                (date_key,),
            ).fetchone()
            if digest_row is None:
                msg = f"Digest for {date_key} not found in SQLite store."
                raise KeyError(msg)

            paper_rows = conn.execute(
                "SELECT payload_json FROM digest_papers WHERE digest_date = ?",
                (date_key,),
            ).fetchall()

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
