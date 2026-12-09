from __future__ import annotations

import html
import json
import stat
import sys
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import (
    AlcfAuthenticationError,
    ModelProfile,
    build_default_model,
    load_models_config,
)

FIXED_NOW = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)


def _extract_initial_user_prompt(messages: list[ModelMessage]) -> str:
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    return part.content
    return ""


def _single_paper_arxiv_transport(*, arxiv_id: str, title: str) -> httpx.MockTransport:
    escaped_title = html.escape(title)
    xml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query</title>
  <id>http://arxiv.org/api/test</id>
  <updated>2026-12-09T14:00:00Z</updated>
  <entry>
    <id>http://arxiv.org/abs/{arxiv_id}v1</id>
    <updated>2026-12-08T18:00:00Z</updated>
    <published>2026-12-08T18:00:00Z</published>
    <title>{escaped_title}</title>
    <summary>Demonstrates bounded multi-provider evaluation for scientific literature Digests.</summary>
    <author><name>Ada Lovelace</name></author>
    <link href="http://arxiv.org/abs/{arxiv_id}v1" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""
    return httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            text=xml_text,
            headers={"content-type": "application/atom+xml"},
        )
    )


def _write_workspace(
    workspace_dir: Path,
    *,
    models_config: Mapping[str, Any],
) -> None:
    workspace_dir.mkdir(parents=True, exist_ok=True)
    topics_doc = {
        "topics": [
            {
                "name": "Scientific Foundation Models",
                "intent": "Foundation models and inference workflows for physical sciences.",
                "keywords": ["scientific foundation model"],
            }
        ]
    }
    (workspace_dir / "topics.json").write_text(json.dumps(topics_doc), encoding="utf-8")
    (workspace_dir / "models.json").write_text(json.dumps(models_config), encoding="utf-8")


@dataclass
class _RecordingModelAdapter:
    resolved: list[tuple[str, str, str | None, str]] = field(default_factory=list)
    stage_invocations: list[tuple[str, str, str]] = field(default_factory=list)

    def resolve(self, profile: ModelProfile, api_key: str) -> Model:
        self.resolved.append((profile.provider, profile.model, profile.base_url, api_key))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(_extract_initial_user_prompt(messages))
            if "candidate_papers" in prompt_data:
                self.stage_invocations.append(("triage", profile.provider, profile.model))
                payload: dict[str, Any] = {
                    "assessments": [
                        {
                            "paper_id": item["paper_id"],
                            "relevance_score": 9,
                            "matched_topic": item["candidate_topics"][0],
                            "rationale": f"Scored by {profile.provider}:{profile.model}.",
                        }
                        for item in prompt_data["candidate_papers"]
                    ]
                }
            else:
                paper = prompt_data["paper"]
                self.stage_invocations.append(("summarizer", profile.provider, profile.model))
                payload = {
                    "brief": {
                        "takeaway": (
                            f"Synthesized {paper['title']} via {profile.provider}:{profile.model}."
                        )
                    },
                    "extended_summary": {
                        "problem_and_motivation": "Cross-facility inference portability.",
                        "methodology_and_approach": "Declarative model profile routing.",
                        "key_findings": "Switches providers cleanly via models.json.",
                        "limitations_and_caveats": "Synthesized from Abstract Only.",
                        "topic_relevance": "Core Scientific Foundation Models workflow.",
                    },
                }

            if info.output_tools:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
                )
            return ModelResponse(parts=[TextPart(content=json.dumps(payload))])

        return FunctionModel(respond)


def test_starter_models_json_and_active_profile_switching_across_all_providers(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw_starter_text = (repo_root / "models.json").read_text(encoding="utf-8")
    raw_starter_json = json.loads(raw_starter_text)
    assert "api_key" not in raw_starter_text
    assert "bearer" not in raw_starter_text.lower()
    assert "sk-" not in raw_starter_text

    starter = load_models_config(repo_root / "models.json")
    providers_in_starter = {p.provider for p in starter.profiles.values()}
    assert {"openai", "anthropic", "google-gla", "openai_compatible"} <= providers_in_starter

    alcf_profiles = [
        p
        for p in starter.profiles.values()
        if p.provider == "openai_compatible"
        and p.auth.type == "alcf_globus"
        and p.base_url is not None
        and "inference-api.alcf.anl.gov" in p.base_url
    ]
    assert len(alcf_profiles) >= 1

    # Real pydantic-ai Model construction across all four supported provider types
    for profile in starter.profiles.values():
        built = build_default_model(profile, "ephemeral-credential")
        if profile.provider == "openai":
            assert isinstance(built, OpenAIChatModel)
            assert built.system == "openai"
        elif profile.provider == "anthropic":
            assert isinstance(built, AnthropicModel)
            assert built.system == "anthropic"
        elif profile.provider == "google-gla":
            assert isinstance(built, GoogleModel)
            assert built.system == "google"
        elif profile.provider == "openai_compatible":
            assert isinstance(built, OpenAIChatModel)
            assert built.system == "openai_compatible"

    # Switching active_profile in models.json drives end-to-end CLI execution across all 4 providers
    shared_profiles: dict[str, Any] = {
        "openai-cloud": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
        },
        "anthropic-cloud": {
            "provider": "anthropic",
            "model": "claude-sonnet-4-5",
            "auth": {"type": "env", "env_var": "ANTHROPIC_API_KEY"},
        },
        "gemini-cloud": {
            "provider": "google-gla",
            "model": "gemini-2.5-flash",
            "auth": {"type": "env", "env_var": "GEMINI_API_KEY"},
        },
        "custom-vllm": {
            "provider": "openai_compatible",
            "model": "meta-llama/Llama-3.3-70B-Instruct",
            "base_url": "https://openrouter.ai/api/v1",
            "auth": {"type": "env", "env_var": "OPENROUTER_API_KEY"},
        },
    }
    env = {
        "OPENAI_API_KEY": "sk-openai-live",
        "ANTHROPIC_API_KEY": "sk-ant-live",
        "GEMINI_API_KEY": "gk-gemini-live",
        "OPENROUTER_API_KEY": "or-compat-live",
    }
    expected_resolutions = [
        ("openai-cloud", ("openai", "gpt-4o-mini", None, "sk-openai-live")),
        ("anthropic-cloud", ("anthropic", "claude-sonnet-4-5", None, "sk-ant-live")),
        ("gemini-cloud", ("google-gla", "gemini-2.5-flash", None, "gk-gemini-live")),
        (
            "custom-vllm",
            (
                "openai_compatible",
                "meta-llama/Llama-3.3-70B-Instruct",
                "https://openrouter.ai/api/v1",
                "or-compat-live",
            ),
        ),
    ]

    for idx, (active_name, expected_tuple) in enumerate(expected_resolutions, start=1):
        ws = tmp_path / active_name
        _write_workspace(
            ws,
            models_config={
                **raw_starter_json,
                "active_profile": active_name,
                "profiles": shared_profiles,
            },
        )
        adapter = _RecordingModelAdapter()
        runner = HarnessRunner(
            workspace_dir=ws,
            env=env,
            http_transport=_single_paper_arxiv_transport(
                arxiv_id=f"2612.1000{idx}",
                title=f"Provider Portability Benchmark {active_name}",
            ),
            model_resolver=adapter.resolve,
            clock=lambda: FIXED_NOW,
        )
        assert main(("run",), runner=runner) == 0
        assert adapter.resolved == [expected_tuple]
        assert adapter.stage_invocations == [
            ("triage", expected_tuple[0], expected_tuple[1]),
            ("summarizer", expected_tuple[0], expected_tuple[1]),
        ]
        rendered_html = (ws / "output" / "index.html").read_text(encoding="utf-8")
        assert f"Synthesized Provider Portability Benchmark {active_name}" in rendered_html
        assert f"{expected_tuple[0]}:{expected_tuple[1]}" in rendered_html


def test_per_stage_profile_overrides_route_triage_and_summarizer_with_active_profile_fallback(
    tmp_path: Path,
) -> None:
    profiles: dict[str, Any] = {
        "default-openai": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
        },
        "fast-gemini-triage": {
            "provider": "google-gla",
            "model": "gemini-2.5-flash",
            "auth": {"type": "env", "env_var": "GEMINI_API_KEY"},
        },
        "deep-anthropic-summarizer": {
            "provider": "anthropic",
            "model": "claude-sonnet-4-5",
            "auth": {"type": "env", "env_var": "ANTHROPIC_API_KEY"},
        },
    }
    env = {
        "OPENAI_API_KEY": "sk-default",
        "GEMINI_API_KEY": "gk-fast",
        "ANTHROPIC_API_KEY": "sk-ant-deep",
    }

    # Case 1: Distinct triage_profile and summarizer_profile overrides route each stage independently
    ws_both = tmp_path / "both_overridden"
    _write_workspace(
        ws_both,
        models_config={
            "active_profile": "default-openai",
            "triage_profile": "fast-gemini-triage",
            "summarizer_profile": "deep-anthropic-summarizer",
            "profiles": profiles,
        },
    )
    both_adapter = _RecordingModelAdapter()
    both_runner = HarnessRunner(
        workspace_dir=ws_both,
        env={"GEMINI_API_KEY": "gk-fast", "ANTHROPIC_API_KEY": "sk-ant-deep"},
        http_transport=_single_paper_arxiv_transport(
            arxiv_id="2612.20001",
            title="Split-Stage Scientific Synthesis",
        ),
        model_resolver=both_adapter.resolve,
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=both_runner) == 0
    assert both_adapter.resolved == [
        ("google-gla", "gemini-2.5-flash", None, "gk-fast"),
        ("anthropic", "claude-sonnet-4-5", None, "sk-ant-deep"),
    ]
    assert both_adapter.stage_invocations == [
        ("triage", "google-gla", "gemini-2.5-flash"),
        ("summarizer", "anthropic", "claude-sonnet-4-5"),
    ]
    both_html = (ws_both / "output" / "index.html").read_text(encoding="utf-8")
    assert "Synthesized Split-Stage Scientific Synthesis via anthropic:claude-sonnet-4-5." in both_html

    # Case 2: Only summarizer_profile overridden -> Triage falls back cleanly to active_profile
    ws_partial = tmp_path / "summarizer_only"
    _write_workspace(
        ws_partial,
        models_config={
            "active_profile": "default-openai",
            "summarizer_profile": "deep-anthropic-summarizer",
            "profiles": profiles,
        },
    )
    partial_adapter = _RecordingModelAdapter()
    partial_runner = HarnessRunner(
        workspace_dir=ws_partial,
        env=env,
        http_transport=_single_paper_arxiv_transport(
            arxiv_id="2612.20002",
            title="Fallback Triage With Custom Summarizer",
        ),
        model_resolver=partial_adapter.resolve,
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=partial_runner) == 0
    assert partial_adapter.stage_invocations == [
        ("triage", "openai", "gpt-4o-mini"),
        ("summarizer", "anthropic", "claude-sonnet-4-5"),
    ]

    # Case 3: Unknown stage override profile name fails config validation immediately
    ws_invalid = tmp_path / "unknown_override"
    _write_workspace(
        ws_invalid,
        models_config={
            "active_profile": "default-openai",
            "triage_profile": "nonexistent-profile",
            "profiles": profiles,
        },
    )
    invalid_runner = HarnessRunner(
        workspace_dir=ws_invalid,
        env=env,
        http_transport=_single_paper_arxiv_transport(
            arxiv_id="2612.20003",
            title="Unreachable Run",
        ),
        model_resolver=_RecordingModelAdapter().resolve,
        clock=lambda: FIXED_NOW,
    )
    with pytest.raises(ValidationError, match="nonexistent-profile"):
        main(("run",), runner=invalid_runner)


def test_alcf_globus_auth_resolves_python_interface_cli_fallback_rotation_and_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alcf_models_doc: dict[str, Any] = {
        "active_profile": "alcf-sophia-vllm",
        "profiles": {
            "alcf-sophia-vllm": {
                "provider": "openai_compatible",
                "model": "meta-llama/Llama-3.3-70B-Instruct",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                "auth": {"type": "alcf_globus", "service": "inference"},
            }
        },
    }

    # 1. Python interface (`alcf_tokens.auth.get_access_token`) with 48-hour runtime token rotation
    ws_python = tmp_path / "alcf_python"
    _write_workspace(ws_python, models_config=alcf_models_doc)

    active_globus_token = {"value": "globus-bearer-hour-00"}
    requested_services: list[str] = []

    fake_pkg = types.ModuleType("alcf_tokens")
    fake_auth = types.ModuleType("alcf_tokens.auth")

    def fake_get_access_token(service: str) -> str:
        requested_services.append(service)
        return active_globus_token["value"]

    fake_auth.get_access_token = fake_get_access_token  # type: ignore[attr-defined]
    fake_pkg.auth = fake_auth  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "alcf_tokens", fake_pkg)
    monkeypatch.setitem(sys.modules, "alcf_tokens.auth", fake_auth)

    current_time = {"now": FIXED_NOW}
    call_idx = {"n": 0}

    def rotating_feed_handler(_request: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        idx = call_idx["n"]
        published = (current_time["now"] - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        xml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query</title>
  <id>http://arxiv.org/api/test</id>
  <updated>{published}</updated>
  <entry>
    <id>http://arxiv.org/abs/2612.3000{idx}v1</id>
    <updated>{published}</updated>
    <published>{published}</published>
    <title>ALCF Sophia Study #{idx}</title>
    <summary>Evaluates foundation models on leadership computing infrastructure.</summary>
    <author><name>Enrico Fermi</name></author>
  </entry>
</feed>"""
        return httpx.Response(200, text=xml_text)

    py_adapter = _RecordingModelAdapter()
    py_runner = HarnessRunner(
        workspace_dir=ws_python,
        env={},
        http_transport=httpx.MockTransport(rotating_feed_handler),
        model_resolver=py_adapter.resolve,
        clock=lambda: current_time["now"],
    )

    assert main(("run",), runner=py_runner) == 0
    active_globus_token["value"] = "globus-bearer-hour-49-rotated"
    current_time["now"] = FIXED_NOW + timedelta(hours=49)
    assert main(("run",), runner=py_runner) == 0

    assert requested_services == ["inference", "inference"]
    assert [token for _, _, _, token in py_adapter.resolved] == [
        "globus-bearer-hour-00",
        "globus-bearer-hour-49-rotated",
    ]
    assert "ALCF Sophia Study #2" in (ws_python / "output" / "index.html").read_text(
        encoding="utf-8"
    )

    # 2. CLI subprocess fallback (`alcf-tokens get-token inference`) when Python package is absent
    monkeypatch.setitem(sys.modules, "alcf_tokens", None)
    monkeypatch.setitem(sys.modules, "alcf_tokens.auth", None)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    token_state_file = tmp_path / "cli_token_state.txt"
    token_state_file.write_text("ok:cli-globus-bearer-token\n", encoding="utf-8")
    cli_script = fake_bin / "alcf-tokens"
    cli_script.write_text(
        f"""#!/bin/sh
if [ "$1" != "get-token" ] || [ "$2" != "inference" ]; then
  echo "Unexpected arguments: $@" >&2
  exit 2
fi
STATE=$(cat "{token_state_file}")
case "$STATE" in
  ok:*)
    echo "${{STATE#ok:}}"
    exit 0
    ;;
  *)
    echo "$STATE" >&2
    exit 1
    ;;
esac
""",
        encoding="utf-8",
    )
    cli_script.chmod(cli_script.stat().st_mode | stat.S_IXUSR)
    isolated_env = {"PATH": f"{fake_bin}:/usr/bin:/bin"}

    ws_cli = tmp_path / "alcf_cli"
    _write_workspace(ws_cli, models_config=alcf_models_doc)
    cli_adapter = _RecordingModelAdapter()
    cli_runner = HarnessRunner(
        workspace_dir=ws_cli,
        env=isolated_env,
        http_transport=_single_paper_arxiv_transport(
            arxiv_id="2612.30099",
            title="CLI Subprocess Token Fallback Study",
        ),
        model_resolver=cli_adapter.resolve,
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=cli_runner) == 0
    assert cli_adapter.resolved == [
        (
            "openai_compatible",
            "meta-llama/Llama-3.3-70B-Instruct",
            "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
            "cli-globus-bearer-token",
        )
    ]

    # 3. Expired 30-day Globus refresh session surfaces `alcf-tokens login inference` remediation
    token_state_file.write_text(
        "AuthError: Globus refresh token expired (invalid_grant)\n",
        encoding="utf-8",
    )
    with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference") as exc_info:
        main(("run",), runner=cli_runner)
    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.session_expired is True
    assert exc_info.value.remediation_command == "alcf-tokens login inference"

    # 4. Injectable controllable alcf_token_resolver adapter at the HarnessRunner seam
    ws_injected = tmp_path / "alcf_injected"
    _write_workspace(ws_injected, models_config=alcf_models_doc)
    injected_adapter = _RecordingModelAdapter()
    injected_runner = HarnessRunner(
        workspace_dir=ws_injected,
        env={"PATH": ""},
        http_transport=_single_paper_arxiv_transport(
            arxiv_id="2612.30100",
            title="Injected Token Adapter Study",
        ),
        model_resolver=injected_adapter.resolve,
        alcf_token_resolver=lambda service: f"injected-token-for-{service}",
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=injected_runner) == 0
    assert injected_adapter.resolved[0][3] == "injected-token-for-inference"


def test_structured_output_modes_and_disabled_tool_calling_validate_triage_and_summarizer(
    tmp_path: Path,
) -> None:
    # Contradictory config (tool structured output with supports_tools=False) fails validation
    ws_contradictory = tmp_path / "contradictory_tool_flag"
    _write_workspace(
        ws_contradictory,
        models_config={
            "active_profile": "broken-vllm",
            "profiles": {
                "broken-vllm": {
                    "provider": "openai_compatible",
                    "model": "meta-llama/Llama-3.3-70B-Instruct",
                    "base_url": "http://localhost:8000/v1",
                    "structured_output_mode": "tool",
                    "supports_tools": False,
                    "auth": {"type": "env", "env_var": "VLLM_KEY"},
                }
            },
        },
    )
    with pytest.raises(ValidationError, match="supports_tools"):
        load_models_config(ws_contradictory / "models.json")

    # Real built pydantic-ai models reflect structured_output_mode and supports_tools overrides
    no_tool_profile = ModelProfile.model_validate(
        {
            "provider": "openai_compatible",
            "model": "meta-llama/Llama-3.3-70B-Instruct",
            "base_url": "http://localhost:8000/v1",
            "structured_output_mode": "auto",
            "supports_tools": False,
            "auth": {"type": "env", "env_var": "VLLM_KEY"},
        }
    )
    built_no_tool = build_default_model(no_tool_profile, "vllm-secret")
    assert built_no_tool.profile.get("supports_tools") is False
    assert built_no_tool.profile.get("default_structured_output_mode") == "prompted"

    native_vllm_profile = ModelProfile.model_validate(
        {
            "provider": "openai_compatible",
            "model": "meta-llama/Llama-3.3-70B-Instruct",
            "base_url": "http://localhost:8000/v1",
            "structured_output_mode": "native",
            "supports_tools": False,
            "auth": {"type": "env", "env_var": "VLLM_KEY"},
        }
    )
    built_native = build_default_model(native_vllm_profile, "vllm-secret")
    assert built_native.profile.get("supports_tools") is False
    assert built_native.profile.get("supports_json_schema_output") is True
    assert built_native.profile.get("default_structured_output_mode") == "native"

    # End-to-end HarnessRunner execution across prompted, auto+supports_tools=False, native, and tool modes
    observed_modes: list[tuple[str, str, int, int, bool]] = []
    first_prompted_triage_failed = {"done": False}

    def mode_aware_resolver(profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(_extract_initial_user_prompt(messages))
            stage = "triage" if "candidate_papers" in prompt_data else "summarizer"
            output_mode = info.model_request_parameters.output_mode
            has_schema_prompt = bool(
                info.instructions and "Always respond with a JSON object" in info.instructions
            )
            if len(messages) == 1:
                observed_modes.append(
                    (
                        stage,
                        output_mode,
                        len(info.output_tools),
                        len(info.function_tools),
                        has_schema_prompt,
                    )
                )

            if stage == "triage":
                # Exercise malformed JSON text retry recovery in prompted structured-output mode
                if output_mode == "prompted" and not first_prompted_triage_failed["done"]:
                    first_prompted_triage_failed["done"] = True
                    return ModelResponse(parts=[TextPart(content="not valid json yet")])

                payload: dict[str, Any] = {
                    "assessments": [
                        {
                            "paper_id": item["paper_id"],
                            "relevance_score": 9,
                            "matched_topic": item["candidate_topics"][0],
                            "rationale": f"Validated in {output_mode} mode.",
                        }
                        for item in prompt_data["candidate_papers"]
                    ]
                }
            else:
                paper = prompt_data["paper"]
                payload = {
                    "brief": {
                        "takeaway": f"Validated {paper['title']} using {output_mode} output."
                    },
                    "extended_summary": {
                        "problem_and_motivation": "Open-weight endpoints vary in tool flags.",
                        "methodology_and_approach": "Configurable structured-output modes.",
                        "key_findings": "Produces validated schemas without function calling.",
                        "limitations_and_caveats": "Synthesized from Abstract Only.",
                        "topic_relevance": "Directly enables ALCF open-weight vLLM runs.",
                    },
                }

            if info.output_tools:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
                )
            # Wrap prompted responses in markdown code fences as open-weight models commonly do
            fenced = f"```json\n{json.dumps(payload)}\n```"
            return ModelResponse(parts=[TextPart(content=fenced)])

        return FunctionModel(respond, profile=profile.to_pydantic_ai_profile())

    cases: list[tuple[str, dict[str, Any], tuple[str, int, int, bool]]] = [
        (
            "prompted-mode",
            {"structured_output_mode": "prompted", "supports_tools": True},
            ("prompted", 0, 0, True),
        ),
        (
            "auto-tools-disabled",
            {"structured_output_mode": "auto", "supports_tools": False},
            ("prompted", 0, 0, True),
        ),
        (
            "native-mode",
            {"structured_output_mode": "native", "supports_tools": False},
            ("native", 0, 0, False),
        ),
        (
            "tool-mode",
            {"structured_output_mode": "tool", "supports_tools": True},
            ("tool", 1, 0, False),
        ),
    ]

    for idx, (case_name, mode_fields, expected_observation) in enumerate(cases, start=1):
        observed_modes.clear()
        ws = tmp_path / case_name
        _write_workspace(
            ws,
            models_config={
                "active_profile": "alcf-open-weight",
                "profiles": {
                    "alcf-open-weight": {
                        "provider": "openai_compatible",
                        "model": "Qwen/Qwen2.5-72B-Instruct",
                        "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                        **mode_fields,
                        "auth": {"type": "alcf_globus", "service": "inference"},
                    }
                },
            },
        )
        runner = HarnessRunner(
            workspace_dir=ws,
            env={},
            http_transport=_single_paper_arxiv_transport(
                arxiv_id=f"2612.4000{idx}",
                title=f"Structured Mode Trial {case_name}",
            ),
            model_resolver=mode_aware_resolver,
            alcf_token_resolver=lambda _service: "alcf-ephemeral-token",
            clock=lambda: FIXED_NOW,
        )
        assert main(("run",), runner=runner) == 0
        expected_mode, expected_out_tools, expected_fn_tools, expected_schema_prompt = (
            expected_observation
        )
        assert observed_modes == [
            (
                "triage",
                expected_mode,
                expected_out_tools,
                expected_fn_tools,
                expected_schema_prompt,
            ),
            (
                "summarizer",
                expected_mode,
                expected_out_tools,
                expected_fn_tools,
                expected_schema_prompt,
            ),
        ]
        rendered_html = (ws / "output" / "index.html").read_text(encoding="utf-8")
        assert (
            f"Validated Structured Mode Trial {case_name} using {expected_mode} output."
            in rendered_html
        )
    assert first_prompted_triage_failed["done"] is True



