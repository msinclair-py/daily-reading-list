"""Secret-free JSON configuration schemas and runtime model resolution."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from daily_reading_list.domain import Topic


class CurationSettings(BaseModel):
    """Global curation thresholds governing discovery, Triage, and Digest capacity."""

    max_papers_per_digest: int = Field(default=12, ge=1)
    min_relevance_score: int = Field(default=7, ge=1, le=10)
    per_source_candidate_limit: int = Field(default=50, ge=1)
    triage_batch_size: int = Field(default=18, ge=1, le=20)
    initial_lookback_days: int = Field(default=2, ge=1)


class TopicsConfig(BaseModel):
    """Root topics.json configuration pairing curation settings with Topics."""

    settings: CurationSettings = Field(default_factory=CurationSettings)
    topics: list[Topic] = Field(min_length=1)


class EnvAuthConfig(BaseModel):
    """Environment-variable auth strategy (ADR-0002's `alcf_globus` strategy is deferred to #3)."""

    type: Literal["env"] = "env"
    env_var: str = Field(min_length=1)


class ModelProfile(BaseModel):
    """Named model endpoint profile supporting OpenAI and OpenAI-compatible servers."""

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


class ModelsConfig(BaseModel):
    """Root models.json configuration selecting an active profile from named profiles."""

    active_profile: str = Field(min_length=1)
    profiles: dict[str, ModelProfile]

    def get_active_profile(self) -> ModelProfile:
        if self.active_profile not in self.profiles:
            msg = f"Active model profile '{self.active_profile}' was not found in models.json."
            raise ValueError(msg)
        return self.profiles[self.active_profile]


ModelResolver = Callable[[ModelProfile, str], Model]


def load_topics_config(path: Path) -> TopicsConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return TopicsConfig.model_validate(raw)


def load_models_config(path: Path) -> ModelsConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ModelsConfig.model_validate(raw)


def resolve_api_key(profile: ModelProfile, env: Mapping[str, str]) -> str:
    env_var = profile.auth.env_var
    value = env.get(env_var, "").strip()
    if not value:
        msg = (
            f"Missing required environment variable '{env_var}' "
            f"for model profile ({profile.provider}:{profile.model})."
        )
        raise RuntimeError(msg)
    return value


def build_default_model(profile: ModelProfile, api_key: str) -> Model:
    if profile.provider == "openai_compatible":
        assert profile.base_url is not None
        compatible_provider = OpenAICompatibleProvider(
            "openai_compatible",
            base_url=profile.base_url,
            api_key=api_key,
        )
        return OpenAIChatModel(profile.model, provider=compatible_provider)

    openai_provider = OpenAIProvider(api_key=api_key, base_url=profile.base_url)
    return OpenAIChatModel(profile.model, provider=openai_provider)
