"""Diagnostic error classification, warning formatting, and alert payloads for daily runs."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final
from urllib.parse import urlsplit

import httpx
from pydantic_ai.exceptions import ModelAuthenticationError, ModelHTTPError

from daily_reading_list.config import (
    AlcfAuthenticationError,
    EnvAuthenticationError,
    ModelProfile,
    ModelsConfig,
)
from daily_reading_list.renderer import DiagnosticFailureBanner

ALERT_WEBHOOK_URL_ENV_VAR: Final = "DAILY_READING_LIST_ALERT_WEBHOOK_URL"
_WEBHOOK_TIMEOUT_SECONDS: Final = 10.0
_DISCORD_MAX_CONTENT_CHARS: Final = 2000


class TotalSourceOutageError(RuntimeError):
    """Raised when every configured scholarly Source fails during discovery."""


class TotalSummarizationOutageError(RuntimeError):
    """Raised when Triage selected Papers but every selected Paper failed summarization."""


@dataclass(frozen=True)
class RunFailureAlert:
    """Bundled HTML diagnostic banner and desktop notification payload for a failed run."""

    banner: DiagnosticFailureBanner
    notification_title: str
    notification_message: str


def summarize_failure_detail(exc: BaseException) -> str:
    raw = str(exc).strip()
    return raw.splitlines()[0] if raw else type(exc).__name__


def summarize_source_failure(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "request timed out"
    return summarize_failure_detail(exc)


def is_model_authentication_error(exc: BaseException) -> bool:
    if isinstance(exc, (AlcfAuthenticationError, ModelAuthenticationError)):
        return True
    return isinstance(exc, ModelHTTPError) and exc.status_code in (401, 403)


def classify_run_failure(
    exc: BaseException,
    *,
    failed_at: datetime,
    models_config: ModelsConfig,
    failing_profile: ModelProfile | None = None,
) -> RunFailureAlert:
    """Classify a total or authentication run failure into HTML banner and OS alert copy."""
    if isinstance(exc, AlcfAuthenticationError):
        heading = (
            "Authentication Failed: ALCF Globus Session Expired"
            if exc.session_expired
            else "Authentication Failed: ALCF Globus Token Error"
        )
        summary = (
            f"30-day ALCF Globus refresh session expired for service '{exc.service}'. ({exc})"
            if exc.session_expired
            else str(exc)
        )
        remediation = (
            f"Run `{exc.remediation_command}` in an interactive terminal to authenticate, "
            "then re-run `uv run daily-reading-list run`."
        )
        return RunFailureAlert(
            banner=DiagnosticFailureBanner(
                failed_at=failed_at,
                heading=heading,
                summary=summary,
                remediation=remediation,
            ),
            notification_title="Daily Reading List: ALCF Auth Failed",
            notification_message=(
                f"ALCF Globus authentication failed for '{exc.service}'. "
                f"Run `{exc.remediation_command}`."
            ),
        )

    if isinstance(exc, EnvAuthenticationError):
        return RunFailureAlert(
            banner=DiagnosticFailureBanner(
                failed_at=failed_at,
                heading="Authentication Failed: Missing Environment Credential",
                summary=str(exc),
                remediation=(
                    f"Export `{exc.env_var}` for model profile `{exc.profile_label}` "
                    "(or update `models.json`), then re-run `uv run daily-reading-list run`."
                ),
            ),
            notification_title="Daily Reading List: Auth Failed",
            notification_message=(
                f"Missing environment variable `{exc.env_var}`. Set `{exc.env_var}` and re-run."
            ),
        )

    if is_model_authentication_error(exc):
        candidate_profiles: tuple[ModelProfile, ...] = (
            (failing_profile,) if failing_profile is not None else models_config.stage_profiles()
        )
        remediation = (
            "Verify model endpoint credentials in `models.json`, "
            "then re-run `uv run daily-reading-list run`."
        )
        notif_msg = "Model endpoint rejected credentials. Verify `models.json` and re-run."
        for profile in candidate_profiles:
            guidance = profile.rejected_credential_guidance()
            if guidance is not None:
                remediation = guidance.remediation
                notif_msg = guidance.notification_message
                break
        return RunFailureAlert(
            banner=DiagnosticFailureBanner(
                failed_at=failed_at,
                heading="Authentication Failed: Model Endpoint Rejected Credentials",
                summary=str(exc),
                remediation=remediation,
            ),
            notification_title="Daily Reading List: Auth Failed",
            notification_message=notif_msg,
        )

    if isinstance(exc, TotalSourceOutageError):
        return RunFailureAlert(
            banner=DiagnosticFailureBanner(
                failed_at=failed_at,
                heading="Daily Digest Run Failed: All Sources Unavailable",
                summary=str(exc),
                remediation=(
                    "Check network connectivity and scholarly Source availability, "
                    "then re-run `uv run daily-reading-list run`."
                ),
            ),
            notification_title="Daily Reading List: Source Outage",
            notification_message=(
                "All scholarly Sources failed during discovery. "
                "Check network connectivity and re-run."
            ),
        )

    return RunFailureAlert(
        banner=DiagnosticFailureBanner(
            failed_at=failed_at,
            heading="Daily Digest Run Failed: Model Stage Outage",
            summary=str(exc),
            remediation=(
                "Verify model endpoint health and `models.json` configuration, "
                "then re-run `uv run daily-reading-list run`."
            ),
        ),
        notification_title="Daily Reading List: Run Failed",
        notification_message=(
            "Model synthesis failed before a Digest could be published. "
            "Check endpoint health and re-run."
        ),
    )


def _format_iso_utc(moment: datetime) -> str:
    utc_moment = (
        moment.replace(tzinfo=UTC)
        if moment.tzinfo is None
        else moment.astimezone(UTC)
    )
    return utc_moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def deliver_failure_webhook(
    *,
    alert: RunFailureAlert,
    env: Mapping[str, str],
    http_transport: httpx.BaseTransport | None = None,
) -> None:
    """Deliver a best-effort failure alert to an optional headless webhook (`ntfy.sh`, Slack, Discord, or JSON)."""
    webhook_url = env.get(ALERT_WEBHOOK_URL_ENV_VAR, "").strip()
    if not webhook_url:
        return

    parsed = urlsplit(webhook_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return

    host = (parsed.hostname or "").lower()
    is_ntfy = host == "ntfy.sh" or host.endswith(".ntfy.sh") or host.startswith("ntfy.")
    is_slack = host == "hooks.slack.com" or host.endswith(".slack.com")
    is_discord = host in ("discord.com", "discordapp.com") or host.endswith(
        (".discord.com", ".discordapp.com")
    )

    with contextlib.suppress(httpx.HTTPError, ValueError, OSError), httpx.Client(
        transport=http_transport,
        headers={"User-Agent": "daily-reading-list/0.1.0"},
        timeout=_WEBHOOK_TIMEOUT_SECONDS,
    ) as client:
        if is_ntfy:
            ascii_title = alert.notification_title.encode(
                "ascii", errors="replace"
            ).decode("ascii")
            body = f"{alert.notification_message}\n\n{alert.banner.remediation}"
            client.post(
                webhook_url,
                content=body.encode("utf-8"),
                headers={
                    "Content-Type": "text/plain; charset=utf-8",
                    "Title": ascii_title,
                    "Priority": "high",
                    "Tags": "warning",
                },
            )
        elif is_slack:
            client.post(
                webhook_url,
                json={
                    "text": (
                        f"*{alert.notification_title}*\n"
                        f"{alert.notification_message}\n"
                        f"{alert.banner.remediation}"
                    )
                },
            )
        elif is_discord:
            content = (
                f"**{alert.notification_title}**\n"
                f"{alert.notification_message}\n"
                f"{alert.banner.remediation}"
            )[:_DISCORD_MAX_CONTENT_CHARS]
            client.post(webhook_url, json={"content": content})
        else:
            client.post(
                webhook_url,
                json={
                    "title": alert.notification_title,
                    "message": alert.notification_message,
                    "heading": alert.banner.heading,
                    "summary": alert.banner.summary,
                    "remediation": alert.banner.remediation,
                    "failed_at": _format_iso_utc(alert.banner.failed_at),
                    "text": (
                        f"{alert.notification_title}\n"
                        f"{alert.notification_message}\n"
                        f"{alert.banner.remediation}"
                    ),
                },
            )
