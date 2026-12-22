"""SQLite persistence for invite-only Profiles, layout preferences, and browser sessions."""

from __future__ import annotations

import secrets
import sqlite3
from datetime import datetime, timedelta

from daily_reading_list._sqlite import (
    _SqliteStoreBase,
    parse_optional_utc_datetime,
    parse_utc_datetime,
)
from daily_reading_list.domain import (
    DEFAULT_PERSONAL_DIGEST_PAPERS,
    MAX_PERSONAL_DIGEST_PAPERS,
    MIN_PERSONAL_DIGEST_PAPERS,
    LayoutPreference,
    Profile,
    ProfileCurationStatus,
    ProfileRole,
    ProfileSession,
    ProfileStatus,
)

SESSION_SLIDING_TTL = timedelta(days=30)


def _normalize_optional_model_name(raw: object) -> str | None:
    if raw is None:
        return None
    trimmed = str(raw).strip()
    return trimmed or None


def _hydrate_profile(row: sqlite3.Row) -> Profile:
    row_keys = set(row.keys())
    role_val: ProfileRole = (
        "admin" if ("role" in row_keys and str(row["role"]) == "admin") else "reader"
    )
    status_val: ProfileStatus = "disabled" if str(row["status"]) == "disabled" else "active"
    layout_val: LayoutPreference = (
        "field_grid" if str(row["default_layout"]) == "field_grid" else "workbench"
    )
    raw_max = row["max_papers"] if "max_papers" in row_keys else DEFAULT_PERSONAL_DIGEST_PAPERS
    try:
        parsed_max = int(raw_max) if raw_max is not None else DEFAULT_PERSONAL_DIGEST_PAPERS
    except (TypeError, ValueError):
        parsed_max = DEFAULT_PERSONAL_DIGEST_PAPERS
    clamped_max = min(
        MAX_PERSONAL_DIGEST_PAPERS,
        max(MIN_PERSONAL_DIGEST_PAPERS, parsed_max),
    )
    triage_override = (
        _normalize_optional_model_name(row["triage_model_profile"])
        if "triage_model_profile" in row_keys
        else None
    )
    summarizer_override = (
        _normalize_optional_model_name(row["summarizer_model_profile"])
        if "summarizer_model_profile" in row_keys
        else None
    )
    raw_curation_status = row["last_curation_status"]
    curation_status_val: ProfileCurationStatus | None = None
    if raw_curation_status == "ok":
        curation_status_val = "ok"
    elif raw_curation_status == "degraded":
        curation_status_val = "degraded"
    elif raw_curation_status == "skipped_empty_topics":
        curation_status_val = "skipped_empty_topics"
    elif raw_curation_status == "config_error":
        curation_status_val = "config_error"
    elif raw_curation_status == "error":
        curation_status_val = "error"
    return Profile(
        profile_id=str(row["profile_id"]),
        handle=str(row["handle"]),
        display_name=str(row["display_name"]),
        password_hash=str(row["password_hash"]),
        role=role_val,
        status=status_val,
        default_layout=layout_val,
        max_papers=clamped_max,
        triage_model_profile=triage_override,
        summarizer_model_profile=summarizer_override,
        created_at=parse_utc_datetime(str(row["created_at"])),
        last_login_at=parse_optional_utc_datetime(row["last_login_at"]),
        last_curation_status=curation_status_val,
        last_curation_error=(
            str(row["last_curation_error"])
            if row["last_curation_error"] is not None
            else None
        ),
        last_curated_at=parse_optional_utc_datetime(row["last_curated_at"]),
    )


def _hydrate_session(row: sqlite3.Row) -> ProfileSession:
    return ProfileSession(
        session_token_hash=str(row["session_token_hash"]),
        profile_id=str(row["profile_id"]),
        csrf_token=str(row["csrf_token"]),
        created_at=parse_utc_datetime(str(row["created_at"])),
        expires_at=parse_utc_datetime(str(row["expires_at"])),
        last_seen_at=parse_utc_datetime(str(row["last_seen_at"])),
    )


class SqliteProfileStore(_SqliteStoreBase):
    """Persists invite-only reader Profiles, curation statuses, and sliding bearer sessions."""

    def create_profile(
        self,
        *,
        handle: str,
        display_name: str,
        password_hash: str,
        created_at: datetime,
        role: ProfileRole = "reader",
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
                    profile_id, handle, display_name, password_hash, role, status,
                    default_layout, created_at
                )
                VALUES (?, ?, ?, ?, ?, 'active', 'workbench', ?)
                """,
                (
                    profile_id,
                    handle,
                    display_name,
                    password_hash,
                    role,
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

    def set_profile_role(self, *, handle: str, role: ProfileRole) -> Profile:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT profile_id FROM profiles WHERE handle = ?",
                (handle,),
            ).fetchone()
            if row is None:
                raise KeyError(handle)
            profile_id = str(row["profile_id"])
            conn.execute(
                "UPDATE profiles SET role = ? WHERE profile_id = ?",
                (role, profile_id),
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

    def update_profile_curation_preferences(
        self,
        *,
        profile_id: str,
        max_papers: int,
        triage_model_profile: str | None,
        summarizer_model_profile: str | None,
    ) -> Profile:
        if not (MIN_PERSONAL_DIGEST_PAPERS <= max_papers <= MAX_PERSONAL_DIGEST_PAPERS):
            msg = (
                f"max_papers must be between {MIN_PERSONAL_DIGEST_PAPERS} and "
                f"{MAX_PERSONAL_DIGEST_PAPERS}."
            )
            raise ValueError(msg)
        with self._write_tx() as conn:
            cursor = conn.execute(
                """
                UPDATE profiles
                SET max_papers = ?,
                    triage_model_profile = ?,
                    summarizer_model_profile = ?
                WHERE profile_id = ?
                """,
                (
                    max_papers,
                    _normalize_optional_model_name(triage_model_profile),
                    _normalize_optional_model_name(summarizer_model_profile),
                    profile_id,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(profile_id)
            updated = conn.execute(
                "SELECT * FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            assert updated is not None
            return _hydrate_profile(updated)

    def rotate_password_with_new_session(
        self,
        *,
        profile_id: str,
        password_hash: str,
        session_token_hash: str,
        csrf_token: str,
        now: datetime,
    ) -> ProfileSession:
        """Update a Profile's password hash, revoke all prior sessions, and issue one new session."""
        expires_at = now + SESSION_SLIDING_TTL
        now_iso = now.isoformat()
        expires_iso = expires_at.isoformat()
        with self._write_tx() as conn:
            cursor = conn.execute(
                "UPDATE profiles SET password_hash = ? WHERE profile_id = ?",
                (password_hash, profile_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(profile_id)
            conn.execute(
                "DELETE FROM profile_sessions WHERE profile_id = ?",
                (profile_id,),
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

    def update_profile_curation_status(
        self,
        *,
        profile_id: str,
        status: ProfileCurationStatus | None,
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
            conn.execute(
                """
                UPDATE profiles
                SET last_curation_error = NULL,
                    last_curation_status = NULL
                WHERE profile_id = ?
                  AND last_curation_status = 'config_error'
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
