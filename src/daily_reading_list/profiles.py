"""Invite-only Profile credentials, Topic JSON storage, and legacy HTML pruning."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from daily_reading_list.domain import MAX_PERSONAL_DIGEST_PAPERS, MIN_PERSONAL_DIGEST_PAPERS, Topic

PROFILE_HANDLE_RE: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
_LEGACY_DATED_HTML_RE: Final = re.compile(r"^\d{4}-\d{2}-\d{2}\.html$")

_SCRYPT_N: Final = 16_384
_SCRYPT_R: Final = 8
_SCRYPT_P: Final = 1
_SCRYPT_DKLEN: Final = 32
_SCRYPT_SALT_BYTES: Final = 16


class ProfileCliError(RuntimeError):
    """Actionable error surfaced by `profile` CLI commands or `--profile` run guards."""


def validate_profile_handle(raw_handle: str) -> str:
    handle = raw_handle.strip()
    if not PROFILE_HANDLE_RE.fullmatch(handle):
        msg = (
            f"Invalid Profile handle '{raw_handle}': handles must match "
            "^[a-z0-9][a-z0-9_-]{1,31}$ (2-32 lowercase alphanumeric, '_', or '-' chars)."
        )
        raise ProfileCliError(msg)
    return handle


def generate_one_time_password() -> str:
    return secrets.token_urlsafe(18)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except ValueError:
        return False
    if not salt or not expected:
        return False
    try:
        computed = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_val,
            r=r_val,
            p=p_val,
            dklen=len(expected),
        )
    except ValueError:
        return False
    return secrets.compare_digest(computed, expected)


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_session_credentials() -> tuple[str, str, str]:
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(raw_token)
    csrf_token = secrets.token_urlsafe(32)
    return raw_token, token_hash, csrf_token


def _normalize_keyword_list(
    items: list[str],
    *,
    field_label: str,
    min_count: int,
    max_count: int = 12,
) -> list[str]:
    normalized: list[str] = []
    seen_lower: set[str] = set()
    for item in items:
        trimmed = item.strip()
        if not trimmed:
            msg = f"{field_label} entries must not be blank."
            raise ValueError(msg)
        if len(trimmed) > 80:
            msg = f"{field_label} entry '{trimmed[:24]}...' exceeds 80 characters."
            raise ValueError(msg)
        lowered = trimmed.lower()
        if lowered not in seen_lower:
            seen_lower.add(lowered)
            normalized.append(trimmed)

    if len(normalized) < min_count:
        msg = f"{field_label} requires at least {min_count} non-blank keyword(s)."
        raise ValueError(msg)
    if len(normalized) > max_count:
        msg = f"{field_label} supports at most {max_count} unique keywords."
        raise ValueError(msg)
    return normalized


class ProfileTopic(BaseModel):
    """Per-Profile Topic definition bounded by ADR-0004 resource caps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: StrictStr
    intent: StrictStr
    keywords: list[StrictStr]
    exclude_keywords: list[StrictStr] = Field(default_factory=list)
    max_papers: StrictInt | None = Field(
        default=None,
        ge=MIN_PERSONAL_DIGEST_PAPERS,
        le=MAX_PERSONAL_DIGEST_PAPERS,
    )

    @field_validator("name", mode="after")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            msg = "Topic name must not be blank."
            raise ValueError(msg)
        if len(trimmed) > 80:
            msg = "Topic name must be at most 80 characters."
            raise ValueError(msg)
        return trimmed

    @field_validator("intent", mode="after")
    @classmethod
    def _validate_intent(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            msg = "Topic intent must not be blank."
            raise ValueError(msg)
        if len(trimmed) > 600:
            msg = "Topic intent must be at most 600 characters."
            raise ValueError(msg)
        return trimmed

    @field_validator("keywords", mode="after")
    @classmethod
    def _validate_keywords(cls, value: list[str]) -> list[str]:
        return _normalize_keyword_list(value, field_label="keywords", min_count=1, max_count=12)

    @field_validator("exclude_keywords", mode="before")
    @classmethod
    def _coerce_null_exclude_keywords(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("exclude_keywords", mode="after")
    @classmethod
    def _validate_exclude_keywords(cls, value: list[str]) -> list[str]:
        return _normalize_keyword_list(
            value,
            field_label="exclude_keywords",
            min_count=0,
            max_count=12,
        )

    @field_validator("max_papers", mode="before")
    @classmethod
    def _coerce_max_papers_string(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if stripped.lstrip("+-").isdigit():
                return int(stripped)
        return value

    @model_validator(mode="after")
    def _validate_disjoint_keywords(self) -> Self:
        include_by_lower = {kw.lower(): kw for kw in self.keywords}
        overlaps = [
            excl for excl in self.exclude_keywords if excl.lower() in include_by_lower
        ]
        if overlaps:
            joined = ", ".join(f"'{item}'" for item in overlaps)
            msg = (
                f"Topic '{self.name}' has overlapping inclusion and exclusion keywords: {joined}."
            )
            raise ValueError(msg)
        return self

    @classmethod
    def from_shared_topic(cls, topic: Topic) -> ProfileTopic:
        """Clamp a global Shared Digest Topic into the per-Profile `ProfileTopic` resource bounds."""
        include_kws = [kw.strip()[:80] for kw in topic.keywords if kw.strip()][:12]
        include_lower = {kw.lower() for kw in include_kws}
        exclude_kws = [
            kw.strip()[:80]
            for kw in topic.exclude_keywords
            if kw.strip() and kw.strip().lower() not in include_lower
        ][:12]
        clamped_max = (
            min(MAX_PERSONAL_DIGEST_PAPERS, max(MIN_PERSONAL_DIGEST_PAPERS, topic.max_papers))
            if topic.max_papers is not None
            else None
        )
        return cls(
            name=topic.name.strip()[:80],
            intent=topic.intent.strip()[:600],
            keywords=include_kws,
            exclude_keywords=exclude_kws,
            max_papers=clamped_max,
        )

    def to_domain_topic(self) -> Topic:
        return Topic(
            name=self.name,
            intent=self.intent,
            keywords=list(self.keywords),
            exclude_keywords=list(self.exclude_keywords),
            max_papers=self.max_papers,
        )


class ProfileTopicsConfig(BaseModel):
    """Strict per-Profile `topics.json` schema (`{"topics": [...]}` only, 0..8 Topics)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    topics: list[ProfileTopic] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_topic_count_and_unique_names(self) -> Self:
        if len(self.topics) > 8:
            msg = f"A Profile may configure at most 8 Topics (received {len(self.topics)})."
            raise ValueError(msg)
        seen_names: set[str] = set()
        for topic in self.topics:
            lowered = topic.name.lower()
            if lowered in seen_names:
                msg = f"Duplicate Topic name '{topic.name}' (Topic names must be unique, case-insensitively)."
                raise ValueError(msg)
            seen_names.add(lowered)
        return self

    def to_domain_topics(self) -> list[Topic]:
        return [topic.to_domain_topic() for topic in self.topics]

    def to_pretty_json(self) -> str:
        payload = self.model_dump(mode="json", exclude_none=True)
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    def canonical_fingerprint(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json", exclude_none=True),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProfileTopicsReadResult:
    """Result of reading `data/profiles/<handle>/topics.json` from disk."""

    config: ProfileTopicsConfig | None
    raw_text: str
    error: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.config is not None and self.error is None


def format_validation_errors(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ()) if part != "__root__"]
        loc_prefix = ".".join(loc_parts)
        raw_msg = str(err.get("msg", "Invalid value"))
        if raw_msg.startswith("Value error, "):
            raw_msg = raw_msg.removeprefix("Value error, ")
        messages.append(f"{loc_prefix}: {raw_msg}" if loc_prefix else raw_msg)
    return messages


def profile_dir_path(workspace_dir: Path, handle: str) -> Path:
    return workspace_dir / "data" / "profiles" / handle


def profile_topics_path(workspace_dir: Path, handle: str) -> Path:
    return profile_dir_path(workspace_dir, handle) / "topics.json"


def _ensure_owner_only_profile_dir(workspace_dir: Path, handle: str) -> Path:
    profiles_root = workspace_dir / "data" / "profiles"
    profiles_root.mkdir(parents=True, exist_ok=True)
    target_dir = profiles_root / handle
    target_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(target_dir, 0o700)
    return target_dir


def save_profile_topics_config(
    workspace_dir: Path,
    handle: str,
    config: ProfileTopicsConfig,
) -> Path:
    target_dir = _ensure_owner_only_profile_dir(workspace_dir, handle)
    target_file = target_dir / "topics.json"
    serialized = config.to_pretty_json()
    tmp_file = target_dir / f".topics.json.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    try:
        with tmp_file.open("w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_file, 0o600)
        os.replace(tmp_file, target_file)
    except BaseException:
        tmp_file.unlink(missing_ok=True)
        raise
    return target_file


def initialize_profile_topics_file(workspace_dir: Path, handle: str) -> Path:
    target_dir = _ensure_owner_only_profile_dir(workspace_dir, handle)
    target_file = target_dir / "topics.json"
    if target_file.exists():
        return target_file
    return save_profile_topics_config(
        workspace_dir,
        handle,
        ProfileTopicsConfig(topics=[]),
    )


def load_profile_topics_result(workspace_dir: Path, handle: str) -> ProfileTopicsReadResult:
    target_file = profile_topics_path(workspace_dir, handle)
    if not target_file.exists():
        empty_cfg = ProfileTopicsConfig(topics=[])
        return ProfileTopicsReadResult(
            config=empty_cfg,
            raw_text=empty_cfg.to_pretty_json(),
            error=None,
        )
    try:
        raw_text = target_file.read_text(encoding="utf-8")
    except OSError as exc:
        return ProfileTopicsReadResult(
            config=None,
            raw_text="",
            error=f"Unable to read Profile topics.json: {exc}",
        )

    try:
        parsed_json = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return ProfileTopicsReadResult(
            config=None,
            raw_text=raw_text,
            error=f"Malformed JSON syntax at line {exc.lineno}, column {exc.colno}: {exc.msg}.",
        )

    try:
        validated = ProfileTopicsConfig.model_validate(parsed_json)
    except ValidationError as exc:
        joined = "; ".join(format_validation_errors(exc))
        return ProfileTopicsReadResult(
            config=None,
            raw_text=raw_text,
            error=joined,
        )

    return ProfileTopicsReadResult(config=validated, raw_text=raw_text, error=None)


def remove_profile_directory(workspace_dir: Path, handle: str) -> None:
    target_dir = profile_dir_path(workspace_dir, handle)
    if target_dir.exists():
        shutil.rmtree(target_dir)


def prune_legacy_static_html(output_dir: Path) -> list[Path]:
    """Idempotently delete pre-cutover static `index.html` and `YYYY-MM-DD.html` files."""
    if not output_dir.is_dir():
        return []
    removed: list[Path] = []
    for child in sorted(output_dir.iterdir()):
        if not child.is_file():
            continue
        if child.name == "index.html" or _LEGACY_DATED_HTML_RE.fullmatch(child.name):
            child.unlink()
            removed.append(child)
    return removed
