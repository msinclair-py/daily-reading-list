"""Secret-free JSON configuration schemas and runtime model resolution."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.output import NativeOutput, OutputSpec, PromptedOutput, ToolOutput
from pydantic_ai.profiles import ModelProfile as PydanticAIModelProfile
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from daily_reading_list.domain import Topic

ProviderType = Literal["openai", "anthropic", "google-gla", "openai_compatible"]
StructuredOutputStrategy = Literal["auto", "native", "tool", "prompted"]
AlcfTokenResolver = Callable[[str], str]
_OutputModelT = TypeVar("_OutputModelT", bound=BaseModel)

_EXPIRED_SESSION_MARKERS = (
    "invalid_grant",
    "expired",
    "refresh",
    "re-authenticate",
    "reauthenticate",
    "login",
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


def _is_expired_globus_session(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in _EXPIRED_SESSION_MARKERS)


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
            detail = f"{type(exc).__name__}: {exc}"
            expired = _is_expired_globus_session(detail)
            msg = (
                f"ALCF Globus token resolution failed for service '{normalized_service}' ({detail}). "
                f"Run `{remediation}` to authenticate."
            )
            raise AlcfAuthenticationError(
                msg,
                service=normalized_service,
                session_expired=expired,
            ) from exc

        token = raw_token.strip() if isinstance(raw_token, str) else ""
        if not token:
            msg = (
                f"`alcf_tokens` returned an empty access token for service '{normalized_service}'. "
                f"Run `{remediation}` to refresh your Globus session."
            )
            raise AlcfAuthenticationError(
                msg,
                service=normalized_service,
                session_expired=True,
            )
        return token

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

    token = completed.stdout.strip()
    if not token:
        msg = (
            f"`alcf-tokens get-token {normalized_service}` returned an empty token. "
            f"Run `{remediation}` to re-authenticate."
        )
        raise AlcfAuthenticationError(
            msg,
            service=normalized_service,
            session_expired=True,
        )
    return token


class CurationSettings(BaseModel):
    """Global curation thresholds governing discovery, Triage, and Digest capacity."""

    model_config = ConfigDict(frozen=True)

    max_papers_per_digest: int = Field(default=12, ge=1)
    min_relevance_score: int = Field(default=7, ge=1, le=10)
    per_source_candidate_limit: int = Field(default=50, ge=1)
    triage_batch_size: int = Field(default=18, ge=1, le=20)
    initial_lookback_days: int = Field(default=2, ge=1)


class TopicsConfig(BaseModel):
    """Root topics.json configuration pairing curation settings with Topics."""

    model_config = ConfigDict(frozen=True)

    settings: CurationSettings = Field(default_factory=CurationSettings)
    topics: list[Topic] = Field(min_length=1)


class EnvAuthConfig(BaseModel):
    """Environment-variable authentication strategy."""

    model_config = ConfigDict(frozen=True)

    type: Literal["env"] = "env"
    env_var: str = Field(min_length=1)


class AlcfGlobusAuthConfig(BaseModel):
    """Dynamic ALCF Globus token authentication strategy via `alcf-tokens`."""

    model_config = ConfigDict(frozen=True)

    type: Literal["alcf_globus"] = "alcf_globus"
    service: str = Field(default="inference", min_length=1)


AuthConfig = Annotated[EnvAuthConfig | AlcfGlobusAuthConfig, Field(discriminator="type")]


class ModelProfile(BaseModel):
    """Named model endpoint profile across cloud and OpenAI-compatible inference servers."""

    model_config = ConfigDict(frozen=True)

    provider: ProviderType
    model: str = Field(min_length=1)
    base_url: str | None = None
    structured_output_mode: StructuredOutputStrategy = "auto"
    supports_tools: bool = True
    auth: AuthConfig

    @model_validator(mode="after")
    def _validate_profile_constraints(self) -> Self:
        if self.provider == "openai_compatible" and not (self.base_url and self.base_url.strip()):
            msg = f"Model profile '{self.model}' with provider 'openai_compatible' requires 'base_url'."
            raise ValueError(msg)
        if not self.supports_tools and self.structured_output_mode == "tool":
            msg = (
                f"Model profile '{self.model}' cannot use structured_output_mode 'tool' "
                "when 'supports_tools' is false."
            )
            raise ValueError(msg)
        return self

    def to_pydantic_ai_profile(self) -> PydanticAIModelProfile:
        """Build pydantic-ai capability and structured-output overrides for this profile."""
        overrides: PydanticAIModelProfile = {
            "supports_tools": self.supports_tools,
        }
        if self.structured_output_mode == "native":
            overrides["default_structured_output_mode"] = "native"
            overrides["supports_json_schema_output"] = True
        elif self.structured_output_mode == "tool":
            overrides["default_structured_output_mode"] = "tool"
        elif self.structured_output_mode == "prompted" or not self.supports_tools:
            overrides["default_structured_output_mode"] = "prompted"
        return overrides

    def resolve_output_type(self, schema_type: type[_OutputModelT]) -> OutputSpec[_OutputModelT]:
        """Wrap an Agent structured output schema according to this profile's strategy."""
        if self.structured_output_mode == "tool":
            return ToolOutput(schema_type)
        if self.structured_output_mode == "native":
            return NativeOutput(schema_type)
        if self.structured_output_mode == "prompted" or not self.supports_tools:
            return PromptedOutput(schema_type)
        return schema_type

    def resolve_api_key(
        self,
        env: Mapping[str, str],
        *,
        alcf_token_resolver: AlcfTokenResolver | None = None,
    ) -> str:
        if isinstance(self.auth, AlcfGlobusAuthConfig):
            service = self.auth.service.strip() or "inference"
            if alcf_token_resolver is not None:
                resolved = alcf_token_resolver(service).strip()
                if not resolved:
                    msg = (
                        f"ALCF token resolver returned an empty token for service '{service}'. "
                        f"Run `alcf-tokens login {service}` to re-authenticate."
                    )
                    raise AlcfAuthenticationError(
                        msg,
                        service=service,
                        session_expired=True,
                    )
                return resolved
            return resolve_alcf_globus_token(service, env=env)
        env_var = self.auth.env_var
        value = env.get(env_var, "").strip()
        if not value:
            msg = (
                f"Missing required environment variable '{env_var}' "
                f"for model profile ({self.provider}:{self.model})."
            )
            raise RuntimeError(msg)
        return value

    def build_model(self, api_key: str) -> Model:
        profile_overrides = self.to_pydantic_ai_profile()
        if self.provider == "openai_compatible":
            assert self.base_url is not None
            compatible_provider = OpenAICompatibleProvider(
                "openai_compatible",
                base_url=self.base_url,
                api_key=api_key,
            )
            return OpenAIChatModel(
                self.model,
                provider=compatible_provider,
                profile=profile_overrides,
            )
        if self.provider == "anthropic":
            anthropic_provider = AnthropicProvider(api_key=api_key, base_url=self.base_url)
            return AnthropicModel(
                self.model,
                provider=anthropic_provider,
                profile=profile_overrides,
            )
        if self.provider == "google-gla":
            google_provider = GoogleProvider(api_key=api_key, base_url=self.base_url)
            return GoogleModel(
                self.model,
                provider=google_provider,
                profile=profile_overrides,
            )

        openai_provider = OpenAIProvider(api_key=api_key, base_url=self.base_url)
        return OpenAIChatModel(
            self.model,
            provider=openai_provider,
            profile=profile_overrides,
        )


class ModelsConfig(BaseModel):
    """Root models.json configuration selecting default and per-stage model profiles."""

    model_config = ConfigDict(frozen=True)

    active_profile: str = Field(min_length=1)
    triage_profile: str | None = Field(default=None, min_length=1)
    summarizer_profile: str | None = Field(default=None, min_length=1)
    profiles: dict[str, ModelProfile]

    @model_validator(mode="after")
    def _validate_profile_references(self) -> Self:
        if self.active_profile not in self.profiles:
            msg = f"Active model profile '{self.active_profile}' was not found in models.json."
            raise ValueError(msg)
        if self.triage_profile is not None and self.triage_profile not in self.profiles:
            msg = f"Triage model profile '{self.triage_profile}' was not found in models.json."
            raise ValueError(msg)
        if self.summarizer_profile is not None and self.summarizer_profile not in self.profiles:
            msg = (
                f"Summarizer model profile '{self.summarizer_profile}' was not found in models.json."
            )
            raise ValueError(msg)
        return self

    @property
    def triage_profile_name(self) -> str:
        return self.triage_profile or self.active_profile

    @property
    def summarizer_profile_name(self) -> str:
        return self.summarizer_profile or self.active_profile

    def get_active_profile(self) -> ModelProfile:
        return self.profiles[self.active_profile]

    def get_triage_profile(self) -> ModelProfile:
        return self.profiles[self.triage_profile_name]

    def get_summarizer_profile(self) -> ModelProfile:
        return self.profiles[self.summarizer_profile_name]


ModelResolver = Callable[[ModelProfile, str], Model]


def load_topics_config(path: Path) -> TopicsConfig:
    return TopicsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def load_models_config(path: Path) -> ModelsConfig:
    return ModelsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def build_default_model(profile: ModelProfile, api_key: str) -> Model:
    return profile.build_model(api_key)
