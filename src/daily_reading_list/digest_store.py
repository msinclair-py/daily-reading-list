"""SQLite persistence for Shared Digests, global seen-Paper deduplication, and run diagnostics."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import date, datetime

from daily_reading_list._sqlite import (
    _SqliteStoreBase,
    digests_columns,
    extract_legacy_identity_rows,
    parse_optional_utc_datetime,
    parse_utc_datetime,
    parse_warnings_json,
)
from daily_reading_list.domain import (
    DiagnosticFailureBanner,
    Digest,
    DigestPaper,
    SharedDigestModelSettings,
)
from daily_reading_list.identity import DeduplicatedCandidate, PaperIdentity


def _hydrate_digest(digest_row: sqlite3.Row, paper_rows: Iterable[sqlite3.Row]) -> Digest:
    papers = [DigestPaper.model_validate_json(str(row["payload_json"])) for row in paper_rows]
    papers.sort(key=DigestPaper.rank_key)
    row_keys = set(digest_row.keys())
    warnings = (
        parse_warnings_json(digest_row["warnings_json"]) if "warnings_json" in row_keys else []
    )
    return Digest(
        digest_date=date.fromisoformat(str(digest_row["digest_date"])),
        generated_at=parse_utc_datetime(str(digest_row["generated_at"])),
        papers=papers,
        warnings=warnings,
    )


def _digest_select_columns(conn: sqlite3.Connection) -> str:
    return (
        "digest_date, generated_at, warnings_json"
        if "warnings_json" in digests_columns(conn)
        else "digest_date, generated_at"
    )


class SqliteDigestStore(_SqliteStoreBase):
    """Persists public Shared Digests, global seen-Paper identities, and scheduled run diagnostics."""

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
                raw_keys = [key for key, _ in extract_legacy_identity_rows(legacy_rows)]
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
            cols = digests_columns(conn)
            expr = (
                "COALESCE(watermark_at, generated_at) AS effective_ts"
                if "watermark_at" in cols
                else "generated_at AS effective_ts"
            )
            rows = conn.execute(f"SELECT {expr} FROM digests").fetchall()
            if not rows:
                return None
            return max(parse_utc_datetime(str(row["effective_ts"])) for row in rows)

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
                failed_at=parse_utc_datetime(str(row["failed_at"])),
                heading=str(row["heading"]),
                summary=str(row["summary"]),
                remediation=str(row["remediation"]),
            )

        return self._read_snapshot(_read, default=None)

    def get_shared_digest_model_settings(self) -> SharedDigestModelSettings:
        def _read(conn: sqlite3.Connection, tables: set[str]) -> SharedDigestModelSettings:
            if "site_settings" not in tables:
                return SharedDigestModelSettings()
            row = conn.execute(
                """
                SELECT
                    shared_triage_model_profile,
                    shared_summarizer_model_profile,
                    updated_at,
                    updated_by_handle
                FROM site_settings
                WHERE singleton_id = 1
                """
            ).fetchone()
            if row is None:
                return SharedDigestModelSettings()
            raw_triage = row["shared_triage_model_profile"]
            raw_sum = row["shared_summarizer_model_profile"]
            raw_by = row["updated_by_handle"]
            return SharedDigestModelSettings(
                triage_model_profile=(
                    str(raw_triage).strip() or None if raw_triage is not None else None
                ),
                summarizer_model_profile=(
                    str(raw_sum).strip() or None if raw_sum is not None else None
                ),
                updated_at=parse_optional_utc_datetime(row["updated_at"]),
                updated_by_handle=str(raw_by).strip() or None if raw_by is not None else None,
            )

        return self._read_snapshot(_read, default=SharedDigestModelSettings())

    def update_shared_digest_model_settings(
        self,
        *,
        triage_model_profile: str | None,
        summarizer_model_profile: str | None,
        updated_at: datetime,
        updated_by_handle: str,
    ) -> SharedDigestModelSettings:
        clean_triage = (
            triage_model_profile.strip() or None if triage_model_profile is not None else None
        )
        clean_sum = (
            summarizer_model_profile.strip() or None
            if summarizer_model_profile is not None
            else None
        )
        clean_by = updated_by_handle.strip()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO site_settings (
                    singleton_id,
                    shared_triage_model_profile,
                    shared_summarizer_model_profile,
                    updated_at,
                    updated_by_handle
                )
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton_id) DO UPDATE SET
                    shared_triage_model_profile = excluded.shared_triage_model_profile,
                    shared_summarizer_model_profile = excluded.shared_summarizer_model_profile,
                    updated_at = excluded.updated_at,
                    updated_by_handle = excluded.updated_by_handle
                """,
                (
                    clean_triage,
                    clean_sum,
                    updated_at.isoformat(),
                    clean_by,
                ),
            )
        return SharedDigestModelSettings(
            triage_model_profile=clean_triage,
            summarizer_model_profile=clean_sum,
            updated_at=updated_at,
            updated_by_handle=clean_by or None,
        )
