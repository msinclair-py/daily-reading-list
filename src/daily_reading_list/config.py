"""Secret-free JSON configuration schemas and runtime stage model resolution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, TypeVar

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

from daily_reading_list.auth import (
    AlcfAuthenticationError,
    AlcfGlobusAuthConfig,
    AlcfTokenResolver,
    AuthConfig,
    EnvAuthConfig,
    NoAuthConfig,
    resolve_alcf_globus_token,
)
from daily_reading_list.domain import Topic

ProviderType = Literal["openai", "anthropic", "google-gla", "openai_compatible"]
StructuredOutputStrategy = Literal["auto", "native", "tool", "prompted"]
_OutputModelT = TypeVar("_OutputModelT", bound=BaseModel)

__all__ = [
    "AlcfAuthenticationError",
    "AlcfGlobusAuthConfig",
    "AlcfTokenResolver",
    "AuthConfig",
    "CurationSettings",
    "EnvAuthConfig",
    "ModelProfile",
    "ModelResolver",
    "ModelsConfig",
    "NoAuthConfig",
    "ProviderType",
    "ResolvedStageModel",
    "StructuredOutputStrategy",
    "TopicsConfig",
    "build_default_model",
    "load_models_config",
    "load_topics_config",
    "resolve_alcf_globus_token",
]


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


class ModelProfile(BaseModel):
    """Named model endpoint profile across cloud and OpenAI-compatible inference servers."""

    model_config = ConfigDict(frozen=True)

    provider: ProviderType
    model: str = Field(min_length=1)
    base_url: str | None = None
    structured_output_mode: StructuredOutputStrategy = "auto"
    supports_tools: bool = True
    auth: AuthConfig = Field(default_factory=NoAuthConfig)

    @model_validator(mode="after")
    def _validate_profile_constraints(self) -> Self:
        if self.provider == "openai_compatible" and not (self.base_url and self.base_url.strip()):
            msg = f"Model profile '{self.model}' with provider 'openai_compatible' requires 'base_url'."
            raise ValueError(msg)
        if isinstance(self.auth, NoAuthConfig) and self.provider != "openai_compatible":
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

    @property
    def _effective_structured_output_mode(self) -> StructuredOutputStrategy:
        if self.structured_output_mode == "auto" and not self.supports_tools:
            return "prompted"
        return self.structured_output_mode

    def to_pydantic_ai_profile(self) -> PydanticAIModelProfile:
        """Build pydantic-ai capability and structured-output overrides for this profile."""
        overrides: PydanticAIModelProfile = {
            "supports_tools": self.supports_tools,
        }
        effective_mode = self._effective_structured_output_mode
        if effective_mode == "native":
            overrides["default_structured_output_mode"] = "native"
            overrides["supports_json_schema_output"] = True
        elif effective_mode in ("tool", "prompted"):
            overrides["default_structured_output_mode"] = effective_mode
        return overrides

    def resolve_output_type(self, schema_type: type[_OutputModelT]) -> OutputSpec[_OutputModelT]:
        """Wrap an Agent structured output schema according to this profile's strategy."""
        effective_mode = self._effective_structured_output_mode
        if effective_mode == "tool":
            return ToolOutput(schema_type)
        if effective_mode == "native":
            return NativeOutput(schema_type)
        if effective_mode == "prompted":
            return PromptedOutput(schema_type)
        return schema_type

    def resolve_api_key(
        self,
        env: Mapping[str, str],
        *,
        alcf_token_resolver: AlcfTokenResolver | None = None,
    ) -> str:
        return self.auth.resolve_credential(
            env,
            alcf_token_resolver=alcf_token_resolver,
            profile_label=f"{self.provider}:{self.model}",
        )

    def build_model(self, api_key: str) -> Model:
        profile_overrides = self.to_pydantic_ai_profile()
        if self.provider == "openai_compatible":
            assert self.base_url is not None
            compatible_provider = OpenAICompatibleProvider(
                "openai_compatible",
                base_url=self.base_url,
                api_key=api_key or None,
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


ModelResolver = Callable[[ModelProfile, str], Model]


@dataclass(frozen=True)
class ResolvedStageModel:
    """Pairs a resolved pydantic-ai Model with its governing ModelProfile for a pipeline stage."""

    profile: ModelProfile
    model: Model

    def output_type(self, schema_type: type[_OutputModelT]) -> OutputSpec[_OutputModelT]:
        return self.profile.resolve_output_type(schema_type)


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

    def get_active_profile(self) -> ModelProfile:
        return self.profiles[self.active_profile]

    def resolve_stage_models(
        self,
        *,
        env: Mapping[str, str],
        model_resolver: ModelResolver,
        alcf_token_resolver: AlcfTokenResolver | None = None,
    ) -> tuple[ResolvedStageModel, ResolvedStageModel]:
        """Resolve runtime credentials and Models for Triage and Summarizer stages."""
        triage_name = self.triage_profile or self.active_profile
        summarizer_name = self.summarizer_profile or self.active_profile
        resolved_by_name: dict[str, ResolvedStageModel] = {}
        for profile_name in (triage_name, summarizer_name):
            if profile_name not in resolved_by_name:
                profile = self.profiles[profile_name]
                api_key = profile.resolve_api_key(
                    env,
                    alcf_token_resolver=alcf_token_resolver,
                )
                resolved_by_name[profile_name] = ResolvedStageModel(
                    profile=profile,
                    model=model_resolver(profile, api_key),
                )
        return resolved_by_name[triage_name], resolved_by_name[summarizer_name]


def load_topics_config(path: Path) -> TopicsConfig:
    return TopicsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def load_models_config(path: Path) -> ModelsConfig:
    return ModelsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def build_default_model(profile: ModelProfile, api_key: str) -> Model:
    return profile.build_model(api_key)
