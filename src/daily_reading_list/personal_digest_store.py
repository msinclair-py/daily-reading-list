"""SQLite persistence for per-Profile Personal Digests, seen caches, and Feedback reconciliation."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import date, datetime

from daily_reading_list._sqlite import (
    _SqliteStoreBase,
    parse_optional_utc_datetime,
    parse_utc_datetime,
    parse_warnings_json,
)
from daily_reading_list.domain import (
    DigestPaper,
    Feedback,
    FeedbackPaperSnapshot,
    FeedbackSentiment,
    OriginDigestKind,
    Paper,
    PersonalDigest,
)
from daily_reading_list.identity import DeduplicatedCandidate, PaperIdentity


def _hydrate_personal_digest(
    digest_row: sqlite3.Row,
    paper_rows: Iterable[sqlite3.Row],
) -> PersonalDigest:
    ordered_rows = sorted(paper_rows, key=lambda r: int(r["position"]))
    papers = [DigestPaper.model_validate_json(str(row["payload_json"])) for row in ordered_rows]
    return PersonalDigest(
        profile_id=str(digest_row["profile_id"]),
        digest_date=date.fromisoformat(str(digest_row["digest_date"])),
        generated_at=parse_utc_datetime(str(digest_row["generated_at"])),
        papers=papers,
        warnings=parse_warnings_json(digest_row["warnings_json"]),
        topics_fingerprint=str(digest_row["topics_fingerprint"]),
        watermark_at=parse_optional_utc_datetime(digest_row["watermark_at"]),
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
        created_at=parse_utc_datetime(str(row["created_at"])),
        updated_at=parse_utc_datetime(str(row["updated_at"])),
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


class SqlitePersonalDigestStore(_SqliteStoreBase):
    """Persists per-Profile Personal Digests, Topic-scoped seen caches, and Feedback judgments."""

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
            return max(parse_utc_datetime(str(row["effective_ts"])) for row in rows)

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
