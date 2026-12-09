"""Local SQLite persistence for seen Papers and dated Digests."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from daily_reading_list.domain import (
    Brief,
    CuratedPaper,
    Digest,
    ExtendedSummary,
    Paper,
)


class SqliteLedger:
    """Persists seen-Paper identifiers and structured Digest editions in local SQLite."""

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
                    position INTEGER NOT NULL,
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

    def get_last_digest_timestamp(self) -> datetime | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT generated_at FROM digests ORDER BY generated_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return datetime.fromisoformat(str(row["generated_at"]))

    def persist_digest_run(
        self,
        *,
        digest_date: date,
        generated_at: datetime,
        evaluated_papers: Sequence[Paper],
        curated_papers: Sequence[CuratedPaper],
    ) -> Digest:
        date_key = digest_date.isoformat()
        generated_iso = generated_at.isoformat()

        with self._connect() as conn:
            for paper in evaluated_papers:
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
                """
                INSERT INTO digests (digest_date, generated_at)
                VALUES (?, ?)
                ON CONFLICT(digest_date) DO UPDATE SET generated_at = excluded.generated_at
                """,
                (date_key, generated_iso),
            )

            existing_count_row = conn.execute(
                "SELECT COALESCE(MAX(position), -1) AS max_pos FROM digest_papers WHERE digest_date = ?",
                (date_key,),
            ).fetchone()
            next_position = int(existing_count_row["max_pos"]) + 1 if existing_count_row else 0

            for offset, curated in enumerate(curated_papers):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO digest_papers (
                        digest_date,
                        paper_id,
                        position,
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
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        date_key,
                        curated.paper.paper_id,
                        next_position + offset,
                        curated.paper.title,
                        json.dumps(curated.paper.authors),
                        curated.paper.published_date.isoformat(),
                        curated.paper.source,
                        curated.paper.canonical_url,
                        curated.paper.abstract,
                        curated.matched_topic,
                        curated.relevance_score,
                        curated.triage_rationale,
                        curated.synthesis_basis,
                        curated.brief.takeaway,
                        curated.extended_summary.problem_and_motivation,
                        curated.extended_summary.methodology_and_approach,
                        curated.extended_summary.key_findings,
                        curated.extended_summary.limitations_and_caveats,
                        curated.extended_summary.topic_relevance,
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
                msg = f"Digest for {date_key} not found in SQLite ledger."
                raise KeyError(msg)

            paper_rows = conn.execute(
                """
                SELECT * FROM digest_papers
                WHERE digest_date = ?
                ORDER BY position ASC
                """,
                (date_key,),
            ).fetchall()

        curated_list: list[CuratedPaper] = []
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
            curated_list.append(
                CuratedPaper(
                    paper=paper,
                    matched_topic=matched_topic,
                    relevance_score=int(row["relevance_score"]),
                    triage_rationale=str(row["triage_rationale"]),
                    synthesis_basis="Abstract Only",
                    brief=Brief(takeaway=str(row["brief_takeaway"])),
                    extended_summary=ExtendedSummary(
                        problem_and_motivation=str(row["problem_and_motivation"]),
                        methodology_and_approach=str(row["methodology_and_approach"]),
                        key_findings=str(row["key_findings"]),
                        limitations_and_caveats=str(row["limitations_and_caveats"]),
                        topic_relevance=str(row["topic_relevance"]),
                    ),
                )
            )

        return Digest(
            digest_date=date.fromisoformat(str(digest_row["digest_date"])),
            generated_at=datetime.fromisoformat(str(digest_row["generated_at"])),
            papers=curated_list,
        )
