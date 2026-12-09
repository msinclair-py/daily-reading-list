"""Local SQLite persistence for seen Papers and dated Digests."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from daily_reading_list.domain import (
    Brief,
    Digest,
    DigestEntry,
    ExtendedSummary,
    Paper,
)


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
                    paper_id TEXT PRIMARY KEY,
                    canonical_url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    published_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS digests (
                    digest_date TEXT PRIMARY KEY,
                    generated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS digest_papers (
                    digest_date TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    published_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    canonical_url TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    matched_topic TEXT NOT NULL,
                    relevance_score INTEGER NOT NULL,
                    triage_rationale TEXT NOT NULL,
                    synthesis_basis TEXT NOT NULL,
                    brief_takeaway TEXT NOT NULL,
                    problem_and_motivation TEXT NOT NULL,
                    methodology_and_approach TEXT NOT NULL,
                    key_findings TEXT NOT NULL,
                    limitations_and_caveats TEXT NOT NULL,
                    topic_relevance TEXT NOT NULL,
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
        scored_papers: Sequence[Paper],
        new_entries: Sequence[DigestEntry],
    ) -> Digest:
        date_key = digest_date.isoformat()
        generated_iso = generated_at.isoformat()

        with self._connect() as conn:
            for paper in scored_papers:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO seen_papers (
                        paper_id,
                        canonical_url,
                        title,
                        authors_json,
                        published_date,
                        source,
                        first_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper.paper_id,
                        paper.canonical_url,
                        paper.title,
                        json.dumps(paper.authors),
                        paper.published_date.isoformat(),
                        paper.source,
                        generated_iso,
                    ),
                )

            conn.execute(
                "INSERT OR IGNORE INTO digests (digest_date, generated_at) VALUES (?, ?)",
                (date_key, generated_iso),
            )

            for entry in new_entries:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO digest_papers (
                        digest_date,
                        paper_id,
                        title,
                        authors_json,
                        published_date,
                        source,
                        canonical_url,
                        abstract,
                        matched_topic,
                        relevance_score,
                        triage_rationale,
                        synthesis_basis,
                        brief_takeaway,
                        problem_and_motivation,
                        methodology_and_approach,
                        key_findings,
                        limitations_and_caveats,
                        topic_relevance
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        date_key,
                        entry.paper.paper_id,
                        entry.paper.title,
                        json.dumps(entry.paper.authors),
                        entry.paper.published_date.isoformat(),
                        entry.paper.source,
                        entry.paper.canonical_url,
                        entry.paper.abstract,
                        entry.matched_topic,
                        entry.relevance_score,
                        entry.triage_rationale,
                        entry.synthesis_basis,
                        entry.brief.takeaway,
                        entry.extended_summary.problem_and_motivation,
                        entry.extended_summary.methodology_and_approach,
                        entry.extended_summary.key_findings,
                        entry.extended_summary.limitations_and_caveats,
                        entry.extended_summary.topic_relevance,
                    ),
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
                """
                SELECT * FROM digest_papers
                WHERE digest_date = ?
                ORDER BY relevance_score DESC, published_date DESC, paper_id ASC
                """,
                (date_key,),
            ).fetchall()

        entries: list[DigestEntry] = []
        for row in paper_rows:
            authors = [str(item) for item in json.loads(str(row["authors_json"]))]
            matched_topic = str(row["matched_topic"])
            paper = Paper(
                paper_id=str(row["paper_id"]),
                title=str(row["title"]),
                authors=authors,
                published_date=date.fromisoformat(str(row["published_date"])),
                source=str(row["source"]),
                abstract=str(row["abstract"]),
                canonical_url=str(row["canonical_url"]),
                candidate_topics=[matched_topic],
            )
            entry_payload: dict[str, Any] = {
                "paper": paper,
                "matched_topic": matched_topic,
                "relevance_score": int(row["relevance_score"]),
                "triage_rationale": str(row["triage_rationale"]),
                "synthesis_basis": str(row["synthesis_basis"]),
                "brief": Brief(takeaway=str(row["brief_takeaway"])),
                "extended_summary": ExtendedSummary(
                    problem_and_motivation=str(row["problem_and_motivation"]),
                    methodology_and_approach=str(row["methodology_and_approach"]),
                    key_findings=str(row["key_findings"]),
                    limitations_and_caveats=str(row["limitations_and_caveats"]),
                    topic_relevance=str(row["topic_relevance"]),
                ),
            }
            entries.append(DigestEntry.model_validate(entry_payload))

        return Digest(
            digest_date=date.fromisoformat(str(digest_row["digest_date"])),
            generated_at=datetime.fromisoformat(str(digest_row["generated_at"])),
            papers=entries,
        )
