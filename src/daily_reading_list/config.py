"""Secret-free JSON configuration schemas (`topics.json` and `models.json`)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Final, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic_ai.profiles import ModelProfile as PydanticAIModelProfile

from daily_reading_list.auth import (
    AlcfAuthenticationError,
    AlcfGlobusAuthConfig,
    AlcfTokenResolver,
    AuthConfig,
    CredentialGuidance,
    EnvAuthConfig,
    EnvAuthenticationError,
    NonBlankStr,
    resolve_alcf_globus_token,
)
from daily_reading_list.domain import DateWindow, Topic
from daily_reading_list.providers import (
    ModelResolver,
    ProviderType,
    ResolvedStageModel,
    StructuredOutputStrategy,
    build_default_model,
    build_pydantic_ai_profile,
)

__all__ = [
    "OPENALEX_MAILTO_ENV_VAR",
    "AlcfAuthenticationError",
    "AlcfGlobusAuthConfig",
    "AlcfTokenResolver",
    "AuthConfig",
    "CredentialGuidance",
    "CurationSettings",
    "EnvAuthConfig",
    "EnvAuthenticationError",
    "ModelProfile",
    "ModelResolver",
    "ModelsConfig",
    "ProviderType",
    "ResolvedStageModel",
    "RssFeedConfig",
    "StructuredOutputStrategy",
    "TopicsConfig",
    "build_default_model",
    "load_models_config",
    "load_topics_config",
    "resolve_alcf_globus_token",
    "resolve_models_config_path",
]


OPENALEX_MAILTO_ENV_VAR: Final = "OPENALEX_MAILTO"


class RssFeedConfig(BaseModel):
    """Configured custom RSS or Atom Source feed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: NonBlankStr
    name: NonBlankStr | None = None


def _coerce_rss_feed_entry(value: Any) -> Any:
    if isinstance(value, str):
        return {"url": value}
    return value


RssFeedEntry = Annotated[RssFeedConfig, BeforeValidator(_coerce_rss_feed_entry)]


class CurationSettings(BaseModel):
    """Global curation thresholds governing discovery, Triage, and Digest capacity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_papers_per_digest: int = Field(default=12, ge=1)
    min_relevance_score: int = Field(default=7, ge=1, le=10)
    min_topical_fit: int = Field(default=7, ge=1, le=10)
    min_quality_score: int = Field(default=6, ge=1, le=10)
    per_source_candidate_limit: int = Field(default=50, ge=1)
    triage_batch_size: int = Field(default=18, ge=1, le=20)
    initial_lookback_days: int = Field(default=2, ge=1)
    max_lookback_days: int = Field(default=7, ge=1)
    pdf_retention_days: int = Field(default=7, ge=1)
    mailto: str | None = None
    rss_feeds: list[RssFeedEntry] = Field(default_factory=list)

    @field_validator("mailto", mode="before")
    @classmethod
    def _normalize_optional_mailto(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    def resolve_mailto(self, env: Mapping[str, str]) -> str | None:
        if self.mailto is not None:
            return self.mailto
        env_mailto = env.get(OPENALEX_MAILTO_ENV_VAR, "").strip()
        return env_mailto or None

    def compute_lookback_window(
        self,
        *,
        now: datetime,
        days_override: int | None,
        last_digest_timestamp: datetime | None,
    ) -> DateWindow:
        if days_override is not None:
            return DateWindow(start=now - timedelta(days=days_override), end=now)
        if last_digest_timestamp is None:
            return DateWindow(start=now - timedelta(days=self.initial_lookback_days), end=now)
        earliest_allowed = now - timedelta(days=self.max_lookback_days)
        bounded_start = min(now, max(last_digest_timestamp, earliest_allowed))
        return DateWindow(start=bounded_start, end=now)


class TopicsConfig(BaseModel):
    """Root topics.json configuration pairing curation settings with Topics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    settings: CurationSettings = Field(default_factory=CurationSettings)
    topics: list[Topic] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_topic_names(self) -> Self:
        seen_names: set[str] = set()
        for topic in self.topics:
            if topic.name in seen_names:
                msg = f"Duplicate Topic name '{topic.name}' in topics.json."
                raise ValueError(msg)
            seen_names.add(topic.name)
        return self


class ModelProfile(BaseModel):
    """Named model endpoint profile across cloud and OpenAI-compatible inference servers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: ProviderType
    model: NonBlankStr
    label: NonBlankStr | None = None
    user_selectable: bool = False
    base_url: str | None = None
    structured_output_mode: StructuredOutputStrategy = "auto"
    supports_tools: bool = True
    auth: AuthConfig | None = None

    def display_label(self, profile_name: str) -> str:
        if self.label is not None:
            return self.label
        return f"{profile_name} ({self.model})"

    @model_validator(mode="after")
    def _validate_profile_constraints(self) -> Self:
        if self.provider == "openai_compatible" and not (self.base_url and self.base_url.strip()):
            msg = f"Model profile '{self.model}' with provider 'openai_compatible' requires 'base_url'."
            raise ValueError(msg)
        if self.auth is None and self.provider != "openai_compatible":
            msg = (
                f"Model profile '{self.model}' with provider '{self.provider}' "
                "requires explicit 'auth' configuration."
            )
            raise ValueError(msg)
        if not self.supports_tools and self.structured_output_mode == "tool":
            msg = (
                f"Model profile '{self.model}' cannot use structured_output_mode 'tool' "
                "when 'supports_tools' is false."
            )
            raise ValueError(msg)
        return self

    def to_pydantic_ai_profile(self) -> PydanticAIModelProfile:
        return build_pydantic_ai_profile(
            structured_output_mode=self.structured_output_mode,
            supports_tools=self.supports_tools,
        )

    def resolve_api_key(
        self,
        env: Mapping[str, str],
        *,
        alcf_token_resolver: AlcfTokenResolver | None = None,
    ) -> str:
        if self.auth is None:
            return ""
        return self.auth.resolve_credential(
            env,
            alcf_token_resolver=alcf_token_resolver,
            profile_label=f"{self.provider}:{self.model}",
        )

    def rejected_credential_guidance(self) -> CredentialGuidance | None:
        if self.auth is None:
            return None
        return self.auth.rejected_credential_guidance()


class ModelsConfig(BaseModel):
    """Root models.json configuration selecting default and per-stage model profiles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_profile: NonBlankStr
    triage_profile: NonBlankStr | None = None
    summarizer_profile: NonBlankStr | None = None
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

    def stage_profile_names(self) -> tuple[str, str]:
        return (
            self.triage_profile or self.active_profile,
            self.summarizer_profile or self.active_profile,
        )

    def stage_profiles(self) -> tuple[ModelProfile, ModelProfile]:
        triage_name, summarizer_name = self.stage_profile_names()
        return self.profiles[triage_name], self.profiles[summarizer_name]

    def user_selectable_profiles(self) -> list[tuple[str, ModelProfile]]:
        return [(name, prof) for name, prof in self.profiles.items() if prof.user_selectable]

    def is_user_selectable(self, profile_name: str) -> bool:
        prof = self.profiles.get(profile_name)
        return prof is not None and prof.user_selectable

    def resolve_named_model(
        self,
        profile_name: str,
        *,
        env: Mapping[str, str],
        model_resolver: ModelResolver,
        alcf_token_resolver: AlcfTokenResolver | None = None,
        resolved_cache: dict[str, ResolvedStageModel] | None = None,
    ) -> ResolvedStageModel:
        if resolved_cache is not None and profile_name in resolved_cache:
            return resolved_cache[profile_name]
        profile = self.profiles[profile_name]
        api_key = profile.resolve_api_key(
            env,
            alcf_token_resolver=alcf_token_resolver,
        )
        resolved = ResolvedStageModel(
            profile=profile,
            model=model_resolver(profile, api_key),
        )
        if resolved_cache is not None:
            resolved_cache[profile_name] = resolved
        return resolved

    def resolve_stage_models(
        self,
        *,
        env: Mapping[str, str],
        model_resolver: ModelResolver,
        alcf_token_resolver: AlcfTokenResolver | None = None,
        resolved_cache: dict[str, ResolvedStageModel] | None = None,
    ) -> tuple[ResolvedStageModel, ResolvedStageModel]:
        """Resolve runtime credentials and Models for Triage and Summarizer stages."""
        triage_name, summarizer_name = self.stage_profile_names()
        cache = resolved_cache if resolved_cache is not None else {}
        triage_resolved = self.resolve_named_model(
            triage_name,
            env=env,
            model_resolver=model_resolver,
            alcf_token_resolver=alcf_token_resolver,
            resolved_cache=cache,
        )
        summarizer_resolved = self.resolve_named_model(
            summarizer_name,
            env=env,
            model_resolver=model_resolver,
            alcf_token_resolver=alcf_token_resolver,
            resolved_cache=cache,
        )
        return triage_resolved, summarizer_resolved

    def resolve_shared_stage_models(
        self,
        *,
        env: Mapping[str, str],
        model_resolver: ModelResolver,
        alcf_token_resolver: AlcfTokenResolver | None = None,
        triage_override: str | None = None,
        summarizer_override: str | None = None,
        resolved_cache: dict[str, ResolvedStageModel] | None = None,
    ) -> tuple[ResolvedStageModel, ResolvedStageModel, list[str]]:
        """Resolve Shared Digest Triage & Summarizer models, honoring admin overrides across all profiles."""
        default_triage, default_summarizer = self.stage_profile_names()
        warnings: list[str] = []

        if triage_override is not None:
            if triage_override in self.profiles:
                chosen_triage = triage_override
            else:
                chosen_triage = default_triage
                warnings.append(
                    f"Configured Shared Digest Triage model '{triage_override}' was not found "
                    f"in models.json; used models.json default '{default_triage}' instead."
                )
        else:
            chosen_triage = default_triage

        if summarizer_override is not None:
            if summarizer_override in self.profiles:
                chosen_summarizer = summarizer_override
            else:
                chosen_summarizer = default_summarizer
                warnings.append(
                    f"Configured Shared Digest Summarizer model '{summarizer_override}' was not "
                    f"found in models.json; used models.json default '{default_summarizer}' instead."
                )
        else:
            chosen_summarizer = default_summarizer

        cache = resolved_cache if resolved_cache is not None else {}
        triage_resolved = self.resolve_named_model(
            chosen_triage,
            env=env,
            model_resolver=model_resolver,
            alcf_token_resolver=alcf_token_resolver,
            resolved_cache=cache,
        )
        summarizer_resolved = self.resolve_named_model(
            chosen_summarizer,
            env=env,
            model_resolver=model_resolver,
            alcf_token_resolver=alcf_token_resolver,
            resolved_cache=cache,
        )
        return triage_resolved, summarizer_resolved, warnings

    def resolve_profile_stage_models(
        self,
        *,
        env: Mapping[str, str],
        model_resolver: ModelResolver,
        alcf_token_resolver: AlcfTokenResolver | None = None,
        triage_override: str | None = None,
        summarizer_override: str | None = None,
        resolved_cache: dict[str, ResolvedStageModel] | None = None,
    ) -> tuple[ResolvedStageModel, ResolvedStageModel, list[str]]:
        """Resolve per-Profile Triage & Summarizer stage models with safe site-default fallback."""
        default_triage, default_summarizer = self.stage_profile_names()
        warnings: list[str] = []

        if triage_override is not None:
            if self.is_user_selectable(triage_override):
                chosen_triage = triage_override
            else:
                chosen_triage = default_triage
                warnings.append(
                    f"Configured Triage model '{triage_override}' is no longer selectable; "
                    f"used site default '{default_triage}' instead."
                )
        else:
            chosen_triage = default_triage

        if summarizer_override is not None:
            if self.is_user_selectable(summarizer_override):
                chosen_summarizer = summarizer_override
            else:
                chosen_summarizer = default_summarizer
                warnings.append(
                    f"Configured Summarizer model '{summarizer_override}' is no longer selectable; "
                    f"used site default '{default_summarizer}' instead."
                )
        else:
            chosen_summarizer = default_summarizer

        cache = resolved_cache if resolved_cache is not None else {}
        triage_resolved = self.resolve_named_model(
            chosen_triage,
            env=env,
            model_resolver=model_resolver,
            alcf_token_resolver=alcf_token_resolver,
            resolved_cache=cache,
        )
        summarizer_resolved = self.resolve_named_model(
            chosen_summarizer,
            env=env,
            model_resolver=model_resolver,
            alcf_token_resolver=alcf_token_resolver,
            resolved_cache=cache,
        )
        return triage_resolved, summarizer_resolved, warnings


def load_topics_config(path: Path) -> TopicsConfig:
    return TopicsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def resolve_models_config_path(workspace_dir: Path) -> Path:
    """Prefer runtime-synced `data/models.json` when present, falling back to repo `models.json`."""
    runtime_path = workspace_dir / "data" / "models.json"
    if runtime_path.is_file():
        return runtime_path
    return workspace_dir / "models.json"


def load_models_config(path: Path) -> ModelsConfig:
    return ModelsConfig.model_validate_json(path.read_text(encoding="utf-8"))
