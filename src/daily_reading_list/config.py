"""Secret-free JSON configuration schemas and runtime model resolution."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from daily_reading_list.domain import Topic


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
    """Environment-variable auth strategy (ADR-0002's `alcf_globus` strategy is deferred to #3)."""

    model_config = ConfigDict(frozen=True)

    type: Literal["env"] = "env"
    env_var: str = Field(min_length=1)


class ModelProfile(BaseModel):
    """Named model endpoint profile supporting OpenAI and OpenAI-compatible servers."""

    model_config = ConfigDict(frozen=True)

    provider: Literal["openai", "openai_compatible"]
    model: str = Field(min_length=1)
    base_url: str | None = None
    auth: EnvAuthConfig

    @model_validator(mode="after")
    def _validate_base_url(self) -> Self:
        if self.provider == "openai_compatible" and not (self.base_url and self.base_url.strip()):
            msg = f"Model profile '{self.model}' with provider 'openai_compatible' requires 'base_url'."
            raise ValueError(msg)
        return self

    def resolve_api_key(self, env: Mapping[str, str]) -> str:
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
        if self.provider == "openai_compatible":
            assert self.base_url is not None
            compatible_provider = OpenAICompatibleProvider(
                "openai_compatible",
                base_url=self.base_url,
                api_key=api_key,
            )
            return OpenAIChatModel(self.model, provider=compatible_provider)

        openai_provider = OpenAIProvider(api_key=api_key, base_url=self.base_url)
        return OpenAIChatModel(self.model, provider=openai_provider)


class ModelsConfig(BaseModel):
    """Root models.json configuration selecting an active profile from named profiles."""

    model_config = ConfigDict(frozen=True)

    active_profile: str = Field(min_length=1)
    profiles: dict[str, ModelProfile]

    def get_active_profile(self) -> ModelProfile:
        if self.active_profile not in self.profiles:
            msg = f"Active model profile '{self.active_profile}' was not found in models.json."
            raise ValueError(msg)
        return self.profiles[self.active_profile]


ModelResolver = Callable[[ModelProfile, str], Model]


def load_topics_config(path: Path) -> TopicsConfig:
    return TopicsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def load_models_config(path: Path) -> ModelsConfig:
    return ModelsConfig.model_validate_json(path.read_text(encoding="utf-8"))


def build_default_model(profile: ModelProfile, api_key: str) -> Model:
    return profile.build_model(api_key)
