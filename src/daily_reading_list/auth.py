"""Runtime credential resolution strategies (`env` and `alcf_globus`)."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

AlcfTokenResolver = Callable[[str], str]
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_NON_AUTH_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "certificate",
    "ssl",
    "tls",
)

_EXPIRED_SESSION_MARKERS = (
    "invalid_grant",
    "expired",
    "authorizationrequired",
    "authorization required",
    "consentrequired",
    "consent required",
    "session_required_policies",
    "session_policy",
    "re-authenticate",
    "reauthenticate",
    "alcf-tokens login",
    "not logged in",
    "no tokens",
    "identitymismatch",
    "identity mismatch",
)


class AlcfAuthenticationError(RuntimeError):
    """Raised when `alcf_globus` runtime bearer token resolution fails or requires re-login."""

    def __init__(
        self,
        message: str,
        *,
        service: str,
        session_expired: bool,
    ) -> None:
        self.service = service
        self.session_expired = session_expired
        self.remediation_command = f"alcf-tokens login {service}"
        super().__init__(message)


class EnvAuthenticationError(RuntimeError):
    """Raised when a required environment-variable API credential is missing or blank."""

    def __init__(
        self,
        message: str,
        *,
        env_var: str,
        profile_label: str,
    ) -> None:
        self.env_var = env_var
        self.profile_label = profile_label
        super().__init__(message)


@dataclass(frozen=True)
class CredentialGuidance:
    """Actionable HTML remediation copy and desktop alert copy for rejected credentials."""

    remediation: str
    notification_message: str


def _is_expired_globus_session(
    detail: str,
    *,
    exc: BaseException | None = None,
) -> bool:
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return False
    lowered = detail.lower()
    if any(marker in lowered for marker in _NON_AUTH_TRANSIENT_MARKERS):
        return False
    return any(marker in lowered for marker in _EXPIRED_SESSION_MARKERS)


def _classify_alcf_exception(
    exc: BaseException,
    *,
    service: str,
) -> AlcfAuthenticationError:
    if isinstance(exc, AlcfAuthenticationError):
        return exc
    detail = f"{type(exc).__name__}: {exc}"
    expired = _is_expired_globus_session(detail, exc=exc)
    remediation = f"alcf-tokens login {service}"
    msg = (
        f"ALCF Globus token resolution failed for service '{service}' ({detail}). "
        f"Run `{remediation}` to authenticate."
    )
    return AlcfAuthenticationError(
        msg,
        service=service,
        session_expired=expired,
    )


def _require_non_empty_alcf_token(
    raw_token: object,
    *,
    service: str,
    source_label: str,
) -> str:
    token = raw_token.strip() if isinstance(raw_token, str) else ""
    if not token:
        msg = (
            f"{source_label} returned an empty access token for service '{service}'. "
            f"Run `alcf-tokens login {service}` to re-authenticate."
        )
        raise AlcfAuthenticationError(
            msg,
            service=service,
            session_expired=True,
        )
    return token


def _load_alcf_python_token_getter() -> Callable[[str], object] | None:
    for module_name in ("alcf_tokens.auth", "alcf_tokens"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        getter = getattr(module, "get_access_token", None)
        if callable(getter):
            return getter  # type: ignore[no-any-return]
    return None


def resolve_alcf_globus_token(
    service: str = "inference",
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve and auto-refresh an ALCF Globus bearer token via Python API or CLI fallback."""
    normalized_service = service.strip() or "inference"
    remediation = f"alcf-tokens login {normalized_service}"

    python_getter = _load_alcf_python_token_getter()
    if python_getter is not None:
        try:
            raw_token = python_getter(normalized_service)
        except Exception as exc:
            raise _classify_alcf_exception(exc, service=normalized_service) from exc

        return _require_non_empty_alcf_token(
            raw_token,
            service=normalized_service,
            source_label="`alcf_tokens`",
        )

    search_path = (
        env["PATH"]
        if (env is not None and "PATH" in env)
        else os.environ.get("PATH")
    )
    cli_binary = shutil.which("alcf-tokens", path=search_path)
    if cli_binary is None:
        msg = (
            f"Unable to resolve ALCF Globus token for service '{normalized_service}': "
            "neither the `alcf_tokens` Python package nor the `alcf-tokens` CLI was found. "
            f"Install `alcf-tokens` and run `{remediation}`."
        )
        raise AlcfAuthenticationError(
            msg,
            service=normalized_service,
            session_expired=False,
        )

    effective_env = dict(os.environ) if env is None else {**os.environ, **env}
    try:
        completed = subprocess.run(
            [cli_binary, "get-token", normalized_service],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            env=effective_env,
            timeout=30.0,
        )
    except subprocess.TimeoutExpired as exc:
        msg = (
            f"`alcf-tokens get-token {normalized_service}` timed out after 30s. "
            f"Verify network connectivity or run `{remediation}`."
        )
        raise AlcfAuthenticationError(
            msg,
            service=normalized_service,
            session_expired=False,
        ) from exc

    if completed.returncode != 0:
        detail = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or f"exit code {completed.returncode}"
        )
        expired = _is_expired_globus_session(detail)
        msg = (
            f"`alcf-tokens get-token {normalized_service}` failed ({detail}). "
            f"Run `{remediation}` to re-authenticate."
        )
        raise AlcfAuthenticationError(
            msg,
            service=normalized_service,
            session_expired=expired,
        )

    return _require_non_empty_alcf_token(
        completed.stdout,
        service=normalized_service,
        source_label=f"`alcf-tokens get-token {normalized_service}`",
    )


class EnvAuthConfig(BaseModel):
    """Environment-variable authentication strategy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["env"] = "env"
    env_var: NonBlankStr

    def resolve_credential(
        self,
        env: Mapping[str, str],
        *,
        alcf_token_resolver: AlcfTokenResolver | None = None,
        profile_label: str,
    ) -> str:
        del alcf_token_resolver
        value = env.get(self.env_var, "").strip()
        if not value:
            msg = (
                f"Missing required environment variable '{self.env_var}' "
                f"for model profile ({profile_label})."
            )
            raise EnvAuthenticationError(
                msg,
                env_var=self.env_var,
                profile_label=profile_label,
            )
        return value

    def rejected_credential_guidance(self) -> CredentialGuidance:
        return CredentialGuidance(
            remediation=(
                f"Verify environment variable `{self.env_var}` and `models.json`, "
                "then re-run `uv run daily-reading-list run`."
            ),
            notification_message=(
                f"Model endpoint rejected `{self.env_var}`. Verify credentials and re-run."
            ),
        )


class AlcfGlobusAuthConfig(BaseModel):
    """Dynamic ALCF Globus token authentication strategy via `alcf-tokens`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["alcf_globus"] = "alcf_globus"
    service: NonBlankStr = "inference"

    def resolve_credential(
        self,
        env: Mapping[str, str],
        *,
        alcf_token_resolver: AlcfTokenResolver | None = None,
        profile_label: str,
    ) -> str:
        del profile_label
        if alcf_token_resolver is not None:
            try:
                raw_token = alcf_token_resolver(self.service)
            except AlcfAuthenticationError:
                raise
            except Exception as exc:
                raise _classify_alcf_exception(exc, service=self.service) from exc
            return _require_non_empty_alcf_token(
                raw_token,
                service=self.service,
                source_label="ALCF token resolver",
            )
        return resolve_alcf_globus_token(self.service, env=env)

    def rejected_credential_guidance(self) -> CredentialGuidance:
        command = f"alcf-tokens login {self.service}"
        return CredentialGuidance(
            remediation=(
                f"Run `{command}` to refresh ALCF Globus credentials, "
                "then re-run `uv run daily-reading-list run`."
            ),
            notification_message=(
                f"Model endpoint rejected credentials. Run `{command}` and re-run."
            ),
        )


AuthConfig = Annotated[
    EnvAuthConfig | AlcfGlobusAuthConfig,
    Field(discriminator="type"),
]
