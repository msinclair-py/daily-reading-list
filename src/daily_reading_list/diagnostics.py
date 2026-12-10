"""Diagnostic error classification, warning formatting, and alert payloads for daily runs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import httpx
from pydantic_ai.exceptions import ModelAuthenticationError, ModelHTTPError

from daily_reading_list.config import (
    AlcfAuthenticationError,
    EnvAuthenticationError,
    ModelProfile,
    ModelsConfig,
)
from daily_reading_list.renderer import DiagnosticFailureBanner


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


def _first_error_line(exc: BaseException) -> str:
    raw = str(exc).strip()
    return raw.splitlines()[0] if raw else type(exc).__name__


def summarize_source_failure(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "request timed out"
    return _first_error_line(exc)


def summarize_paper_failure(exc: BaseException) -> str:
    return _first_error_line(exc)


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
                remediation, notif_msg = guidance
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
