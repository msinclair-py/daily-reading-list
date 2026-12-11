"""pydantic-ai provider instantiation and structured-output mode wiring."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel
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

if TYPE_CHECKING:
    from daily_reading_list.config import ModelProfile

ProviderType = Literal["openai", "anthropic", "google-gla", "openai_compatible"]
StructuredOutputStrategy = Literal["auto", "native", "tool", "prompted"]


def effective_structured_output_mode(
    *,
    structured_output_mode: StructuredOutputStrategy,
    supports_tools: bool,
) -> StructuredOutputStrategy:
    """Resolve the active structured-output mode, falling back to prompted when tools are disabled."""
    if structured_output_mode == "auto" and not supports_tools:
        return "prompted"
    return structured_output_mode


def build_pydantic_ai_profile(
    *,
    structured_output_mode: StructuredOutputStrategy,
    supports_tools: bool,
) -> PydanticAIModelProfile:
    """Construct pydantic-ai ModelProfile overrides for tool and structured-output capabilities."""
    overrides: PydanticAIModelProfile = {
        "supports_tools": supports_tools,
    }
    effective_mode = effective_structured_output_mode(
        structured_output_mode=structured_output_mode,
        supports_tools=supports_tools,
    )
    if effective_mode == "native":
        overrides["default_structured_output_mode"] = "native"
        overrides["supports_json_schema_output"] = True
    elif effective_mode in ("tool", "prompted"):
        overrides["default_structured_output_mode"] = effective_mode
    return overrides


def build_output_spec[OutputModelT: BaseModel](
    schema_type: type[OutputModelT],
    *,
    structured_output_mode: StructuredOutputStrategy,
    supports_tools: bool,
) -> OutputSpec[OutputModelT]:
    """Wrap an Agent output schema according to the resolved structured-output mode."""
    effective_mode = effective_structured_output_mode(
        structured_output_mode=structured_output_mode,
        supports_tools=supports_tools,
    )
    if effective_mode == "tool":
        return ToolOutput(schema_type)
    if effective_mode == "native":
        return NativeOutput(schema_type)
    if effective_mode == "prompted":
        return PromptedOutput(schema_type)
    return schema_type


def build_default_model(profile: ModelProfile, api_key: str) -> Model:
    """Instantiate a real pydantic-ai Model for the configured provider and endpoint."""
    profile_overrides = profile.to_pydantic_ai_profile()
    if profile.provider == "openai_compatible":
        assert profile.base_url is not None
        compatible_provider = OpenAICompatibleProvider(
            "openai_compatible",
            base_url=profile.base_url,
            api_key=api_key or None,
        )
        return OpenAIChatModel(
            profile.model,
            provider=compatible_provider,
            profile=profile_overrides,
        )
    if profile.provider == "anthropic":
        anthropic_provider = AnthropicProvider(api_key=api_key, base_url=profile.base_url)
        return AnthropicModel(
            profile.model,
            provider=anthropic_provider,
            profile=profile_overrides,
        )
    if profile.provider == "google-gla":
        google_provider = GoogleProvider(api_key=api_key, base_url=profile.base_url)
        return GoogleModel(
            profile.model,
            provider=google_provider,
            profile=profile_overrides,
        )

    openai_provider = OpenAIProvider(api_key=api_key, base_url=profile.base_url)
    return OpenAIChatModel(
        profile.model,
        provider=openai_provider,
        profile=profile_overrides,
    )


ModelResolver = Callable[["ModelProfile", str], Model]


@dataclass(frozen=True)
class ResolvedStageModel:
    """Pairs a resolved pydantic-ai Model with its governing ModelProfile for a pipeline stage."""

    profile: ModelProfile
    model: Model

    def output_type[OutputModelT: BaseModel](
        self,
        schema_type: type[OutputModelT],
    ) -> OutputSpec[OutputModelT]:
        return build_output_spec(
            schema_type,
            structured_output_mode=self.profile.structured_output_mode,
            supports_tools=self.profile.supports_tools,
        )
