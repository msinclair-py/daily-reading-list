from __future__ import annotations

import json
import stat
import sys
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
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
from tests.support import (
    FIXED_NOW,
    RecordingOsHooks,
    arxiv_entry,
    build_arxiv_atom_feed,
    empty_scholarly_source_response,
    extract_initial_user_prompt,
    fetch_live_html,
    single_paper_arxiv_transport,
    write_workspace_configs,
)

_DEFAULT_TOPICS: list[dict[str, Any]] = [
    {
        "name": "Scientific Foundation Models",
        "intent": "Foundation models and inference workflows for physical sciences.",
        "keywords": ["scientific foundation model"],
    }
]


def _write_workspace(
    workspace_dir: Path,
    *,
    models_config: Mapping[str, Any],
) -> None:
    write_workspace_configs(
        workspace_dir,
        topics=_DEFAULT_TOPICS,
        models_config=models_config,
    )


@dataclass(frozen=True)
class _ResolvedProfileCall:
    provider: str
    model: str
    base_url: str | None
    api_key: str


@dataclass(frozen=True)
class _ExpectedModeBehavior:
    output_mode: str
    output_tool_count: int
    function_tool_count: int
    has_schema_prompt: bool


@dataclass(frozen=True)
class _ObservedStageCall:
    stage: str
    provider: str
    model: str
    mode_behavior: _ExpectedModeBehavior


@dataclass
class _RecordingModelAdapter:
    inject_malformed_first_prompted_triage: bool = False
    malformed_prompted_triage_injected: bool = False
    resolved: list[_ResolvedProfileCall] = field(default_factory=list)
    stage_calls: list[_ObservedStageCall] = field(default_factory=list)

    def resolve(self, profile: ModelProfile, api_key: str) -> Model:
        self.resolved.append(
            _ResolvedProfileCall(
                provider=profile.provider,
                model=profile.model,
                base_url=profile.base_url,
                api_key=api_key,
            )
        )

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            stage = "triage" if "candidate_papers" in prompt_data else "summarizer"
            output_mode = info.model_request_parameters.output_mode
            has_schema_prompt = bool(
                info.instructions and "Always respond with a JSON object" in info.instructions
            )
            if len(messages) == 1:
                self.stage_calls.append(
                    _ObservedStageCall(
                        stage=stage,
                        provider=profile.provider,
                        model=profile.model,
                        mode_behavior=_ExpectedModeBehavior(
                            output_mode=output_mode,
                            output_tool_count=len(info.output_tools),
                            function_tool_count=len(info.function_tools),
                            has_schema_prompt=has_schema_prompt,
                        ),
                    )
                )

            if stage == "triage":
                if (
                    self.inject_malformed_first_prompted_triage
                    and output_mode == "prompted"
                    and not self.malformed_prompted_triage_injected
                ):
                    self.malformed_prompted_triage_injected = True
                    return ModelResponse(parts=[TextPart(content="not valid json yet")])

                payload: dict[str, Any] = {
                    "assessments": [
                        {
                            "paper_id": item["paper_id"],
                            "relevance_score": 9,
                            "matched_topics": list(item["candidate_topics"]),
                            "rationale": (
                                f"Scored by {profile.provider}:{profile.model} ({output_mode})."
                            ),
                        }
                        for item in prompt_data["candidate_papers"]
                    ]
                }
            else:
                paper = prompt_data["paper"]
                payload = {
                    "brief": {
                        "takeaway": (
                            f"Synthesized {paper['title']} via "
                            f"{profile.provider}:{profile.model} ({output_mode})."
                        )
                    },
                    "extended_summary": {
                        "problem_and_motivation": "Cross-facility inference portability.",
                        "methodology_and_approach": "Declarative model profile routing.",
                        "key_findings": "Switches providers and output modes cleanly.",
                        "limitations_and_caveats": "Synthesized from Abstract Only.",
                        "topic_relevance": "Core Scientific Foundation Models workflow.",
                    },
                }

            if info.output_tools:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=payload)]
                )
            fenced = f"```json\n{json.dumps(payload)}\n```"
            return ModelResponse(parts=[TextPart(content=fenced)])

        return FunctionModel(respond, profile=profile.to_pydantic_ai_profile())


@dataclass(frozen=True)
class _StructuredModeCase:
    name: str
    profile_fields: Mapping[str, Any]
    expected: _ExpectedModeBehavior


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
        and p.auth is not None
        and p.auth.type == "alcf_globus"
        and p.base_url is not None
        and "inference-api.alcf.anl.gov" in p.base_url
    ]
    assert len(alcf_profiles) == 24
    assert len(starter.user_selectable_profiles()) == 24
    assert starter.active_profile == "alcf-tara"
    tara_profile = starter.profiles["alcf-tara"]
    assert tara_profile.model == "openai/gpt-oss-120b"
    assert tara_profile.base_url == "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1"
    assert tara_profile.auth is not None and tara_profile.auth.type == "alcf_globus"

    # Real pydantic-ai Model construction across all starter profiles without deprecated model IDs
    for profile in starter.profiles.values():
        built = build_default_model(profile, "ephemeral-credential")
        assert built.profile.get("deprecation") is None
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

    # Commercial cloud providers require explicit auth, and unknown typo fields fail fast
    with pytest.raises(ValidationError, match="requires explicit 'auth'"):
        ModelProfile.model_validate({"provider": "openai", "model": "gpt-4o-mini"})
    with pytest.raises(ValidationError, match="structured_output_typo"):
        ModelProfile.model_validate(
            {
                "provider": "openai_compatible",
                "model": "llama3.3:70b",
                "base_url": "http://localhost:11434/v1",
                "structured_output_typo": "prompted",
            }
        )

    # Keyless local Ollama (`openai_compatible` without env vars) builds and runs cleanly
    ollama_built = build_default_model(
        ModelProfile.model_validate(
            {
                "provider": "openai_compatible",
                "model": "llama3.3:70b",
                "base_url": "http://localhost:11434/v1",
            }
        ),
        "",
    )
    assert isinstance(ollama_built, OpenAIChatModel)
    assert ollama_built.system == "openai_compatible"

    # Switching active_profile in models.json drives end-to-end CLI execution across cloud & custom URLs
    shared_profiles: dict[str, Any] = {
        "openai-cloud": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
        },
        "anthropic-cloud": {
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "auth": {"type": "env", "env_var": "ANTHROPIC_API_KEY"},
        },
        "gemini-cloud": {
            "provider": "google-gla",
            "model": "gemini-3.5-flash",
            "auth": {"type": "env", "env_var": "GEMINI_API_KEY"},
        },
        "custom-openrouter": {
            "provider": "openai_compatible",
            "model": "meta-llama/Llama-3.3-70B-Instruct",
            "base_url": "https://openrouter.ai/api/v1",
            "auth": {"type": "env", "env_var": "OPENROUTER_API_KEY"},
        },
        "local-ollama": {
            "provider": "openai_compatible",
            "model": "llama3.3:70b",
            "base_url": "http://localhost:11434/v1",
        },
    }
    env = {
        "OPENAI_API_KEY": "sk-openai-live",
        "ANTHROPIC_API_KEY": "sk-ant-live",
        "GEMINI_API_KEY": "gk-gemini-live",
        "OPENROUTER_API_KEY": "or-compat-live",
    }
    expected_resolutions = [
        (
            "openai-cloud",
            _ResolvedProfileCall("openai", "gpt-4o-mini", None, "sk-openai-live"),
        ),
        (
            "anthropic-cloud",
            _ResolvedProfileCall("anthropic", "claude-sonnet-5-5", None, "sk-ant-live"),
        ),
        (
            "gemini-cloud",
            _ResolvedProfileCall("google-gla", "gemini-3.5-flash", None, "gk-gemini-live"),
        ),
        (
            "custom-openrouter",
            _ResolvedProfileCall(
                "openai_compatible",
                "meta-llama/Llama-3.3-70B-Instruct",
                "https://openrouter.ai/api/v1",
                "or-compat-live",
            ),
        ),
        (
            "local-ollama",
            _ResolvedProfileCall(
                "openai_compatible",
                "llama3.3:70b",
                "http://localhost:11434/v1",
                "",
            ),
        ),
    ]

    for idx, (active_name, expected_call) in enumerate(expected_resolutions, start=1):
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
            http_transport=single_paper_arxiv_transport(
                arxiv_id=f"2612.1000{idx}",
                title=f"Provider Portability Benchmark {active_name}",
            ),
            model_resolver=adapter.resolve,
            clock=lambda: FIXED_NOW,
        )
        assert main(("run",), runner=runner) == 0
        assert adapter.resolved == [expected_call]
        assert [(c.stage, c.provider, c.model) for c in adapter.stage_calls] == [
            ("triage", expected_call.provider, expected_call.model),
            ("summarizer", expected_call.provider, expected_call.model),
        ]
        rendered_html = fetch_live_html(ws, runner=runner)
        assert f"Synthesized Provider Portability Benchmark {active_name}" in rendered_html
        assert f"{expected_call.provider}:{expected_call.model}" in rendered_html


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
            "model": "gemini-3.5-flash",
            "auth": {"type": "env", "env_var": "GEMINI_API_KEY"},
        },
        "deep-anthropic-summarizer": {
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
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
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.20001",
            title="Split-Stage Scientific Synthesis",
        ),
        model_resolver=both_adapter.resolve,
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=both_runner) == 0
    assert both_adapter.resolved == [
        _ResolvedProfileCall("google-gla", "gemini-3.5-flash", None, "gk-fast"),
        _ResolvedProfileCall("anthropic", "claude-sonnet-5-5", None, "sk-ant-deep"),
    ]
    assert [(c.stage, c.provider, c.model) for c in both_adapter.stage_calls] == [
        ("triage", "google-gla", "gemini-3.5-flash"),
        ("summarizer", "anthropic", "claude-sonnet-5-5"),
    ]
    both_html = fetch_live_html(ws_both, runner=both_runner)
    assert "Synthesized Split-Stage Scientific Synthesis via anthropic:claude-sonnet-5-5" in both_html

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
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.20002",
            title="Fallback Triage With Custom Summarizer",
        ),
        model_resolver=partial_adapter.resolve,
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=partial_runner) == 0
    assert [(c.stage, c.provider, c.model) for c in partial_adapter.stage_calls] == [
        ("triage", "openai", "gpt-4o-mini"),
        ("summarizer", "anthropic", "claude-sonnet-5-5"),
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
        http_transport=single_paper_arxiv_transport(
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

    token_behavior: dict[str, Any] = {"value": "globus-bearer-hour-00", "error": None}
    requested_services: list[str] = []

    fake_pkg = types.ModuleType("alcf_tokens")
    fake_auth = types.ModuleType("alcf_tokens.auth")

    def fake_get_access_token(service: str) -> str:
        requested_services.append(service)
        if token_behavior["error"] is not None:
            raise token_behavior["error"]
        return str(token_behavior["value"])

    monkeypatch.setattr(fake_auth, "get_access_token", fake_get_access_token, raising=False)
    monkeypatch.setattr(fake_pkg, "auth", fake_auth, raising=False)
    monkeypatch.setitem(sys.modules, "alcf_tokens", fake_pkg)
    monkeypatch.setitem(sys.modules, "alcf_tokens.auth", fake_auth)

    current_time = {"now": FIXED_NOW}
    call_idx = {"n": 0}

    def rotating_feed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != "export.arxiv.org":
            return empty_scholarly_source_response(request)
        call_idx["n"] += 1
        idx = call_idx["n"]
        published = (current_time["now"] - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        feed_xml = build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version=f"2612.3000{idx}v1",
                    title=f"ALCF Sophia Study #{idx}",
                    authors=["Enrico Fermi"],
                    published=published,
                    summary="Evaluates foundation models on leadership computing infrastructure.",
                )
            ]
        )
        return httpx.Response(200, text=feed_xml)

    py_adapter = _RecordingModelAdapter()
    py_runner = HarnessRunner(
        workspace_dir=ws_python,
        env={},
        http_transport=httpx.MockTransport(rotating_feed_handler),
        model_resolver=py_adapter.resolve,
        clock=lambda: current_time["now"],
        os_hooks=RecordingOsHooks(),
    )

    assert main(("run",), runner=py_runner) == 0
    token_behavior["value"] = "globus-bearer-hour-49-rotated"
    current_time["now"] = FIXED_NOW + timedelta(hours=49)
    assert main(("run",), runner=py_runner) == 0

    assert requested_services == ["inference", "inference"]
    assert [call.api_key for call in py_adapter.resolved] == [
        "globus-bearer-hour-00",
        "globus-bearer-hour-49-rotated",
    ]
    assert "ALCF Sophia Study #2" in fetch_live_html(ws_python, runner=py_runner)

    # 30-day Globus session_policy GAREs & general expired grants classify as session_expired=True,
    # whereas transient ConnectionError / TimeoutError inside refresh_token.py classify as False.
    class AuthorizationRequired(Exception):
        pass

    token_behavior["error"] = AuthorizationRequired(
        "Globus GARE: session_required_policies unsatisfied"
    )
    with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference") as gare_exc:
        main(("run",), runner=py_runner)
    assert gare_exc.value.session_expired is True

    token_behavior["error"] = RuntimeError("Refresh grant has expired for service inference")
    with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference") as grant_exc:
        main(("run",), runner=py_runner)
    assert grant_exc.value.session_expired is True

    token_behavior["error"] = ConnectionError(
        "Transient DNS error in globus_sdk/authorizers/refresh_token.py"
    )
    with pytest.raises(AlcfAuthenticationError) as transient_exc:
        main(("run",), runner=py_runner)
    assert transient_exc.value.session_expired is False

    token_behavior["error"] = TimeoutError("Socket timeout expired while contacting Globus OAuth")
    with pytest.raises(AlcfAuthenticationError) as timeout_exc:
        main(("run",), runner=py_runner)
    assert timeout_exc.value.session_expired is False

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
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.30099",
            title="CLI Subprocess Token Fallback Study",
        ),
        model_resolver=cli_adapter.resolve,
        clock=lambda: FIXED_NOW,
        os_hooks=RecordingOsHooks(),
    )
    assert main(("run",), runner=cli_runner) == 0
    assert cli_adapter.resolved == [
        _ResolvedProfileCall(
            provider="openai_compatible",
            model="meta-llama/Llama-3.3-70B-Instruct",
            base_url="https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
            api_key="cli-globus-bearer-token",
        )
    ]

    # 3. Expired 30-day Globus refresh session via CLI surfaces `alcf-tokens login inference`,
    # while CLI timeout/TLS stderr errors containing "expired" classify as session_expired=False.
    token_state_file.write_text(
        "AuthError: Globus refresh token expired (invalid_grant)\n",
        encoding="utf-8",
    )
    with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference") as exc_info:
        main(("run",), runner=cli_runner)
    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.session_expired is True
    assert exc_info.value.remediation_command == "alcf-tokens login inference"

    token_state_file.write_text(
        "TimeoutError: Socket timeout expired while contacting Globus OAuth\n",
        encoding="utf-8",
    )
    with pytest.raises(AlcfAuthenticationError) as cli_timeout_exc:
        main(("run",), runner=cli_runner)
    assert cli_timeout_exc.value.session_expired is False

    token_state_file.write_text(
        "SSLCertVerificationError: TLS certificate has expired\n",
        encoding="utf-8",
    )
    with pytest.raises(AlcfAuthenticationError) as cli_tls_exc:
        main(("run",), runner=cli_runner)
    assert cli_tls_exc.value.session_expired is False

    # 4. Injectable controllable alcf_token_resolver adapter at the HarnessRunner seam
    # supports both token injection and classified 30-day expiry / httpx timeout simulation.
    ws_injected = tmp_path / "alcf_injected"
    _write_workspace(ws_injected, models_config=alcf_models_doc)
    injected_adapter = _RecordingModelAdapter()
    injected_runner = HarnessRunner(
        workspace_dir=ws_injected,
        env={"PATH": ""},
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.30100",
            title="Injected Token Adapter Study",
        ),
        model_resolver=injected_adapter.resolve,
        alcf_token_resolver=lambda service: f"injected-token-for-{service}",
        clock=lambda: FIXED_NOW,
    )
    assert main(("run",), runner=injected_runner) == 0
    assert injected_adapter.resolved[0].api_key == "injected-token-for-inference"

    def expired_injected_resolver(_service: str) -> str:
        msg = "invalid_grant: 30-day Globus refresh session expired"
        raise RuntimeError(msg)

    expired_injected_runner = HarnessRunner(
        workspace_dir=ws_injected,
        env={"PATH": ""},
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.30101",
            title="Expired Injected Token Study",
        ),
        model_resolver=injected_adapter.resolve,
        alcf_token_resolver=expired_injected_resolver,
        clock=lambda: FIXED_NOW,
    )
    with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference") as inj_exp:
        main(("run",), runner=expired_injected_runner)
    assert inj_exp.value.session_expired is True

    def httpx_timeout_injected_resolver(_service: str) -> str:
        msg = "Read timeout expired"
        raise httpx.ReadTimeout(msg)

    timeout_injected_runner = HarnessRunner(
        workspace_dir=ws_injected,
        env={"PATH": ""},
        http_transport=single_paper_arxiv_transport(
            arxiv_id="2612.30102",
            title="Timeout Injected Token Study",
        ),
        model_resolver=injected_adapter.resolve,
        alcf_token_resolver=httpx_timeout_injected_resolver,
        clock=lambda: FIXED_NOW,
    )
    with pytest.raises(AlcfAuthenticationError) as inj_timeout:
        main(("run",), runner=timeout_injected_runner)
    assert inj_timeout.value.session_expired is False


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
    cases = [
        _StructuredModeCase(
            name="prompted-mode",
            profile_fields={"structured_output_mode": "prompted", "supports_tools": True},
            expected=_ExpectedModeBehavior(
                output_mode="prompted",
                output_tool_count=0,
                function_tool_count=0,
                has_schema_prompt=True,
            ),
        ),
        _StructuredModeCase(
            name="auto-tools-disabled",
            profile_fields={"structured_output_mode": "auto", "supports_tools": False},
            expected=_ExpectedModeBehavior(
                output_mode="prompted",
                output_tool_count=0,
                function_tool_count=0,
                has_schema_prompt=True,
            ),
        ),
        _StructuredModeCase(
            name="native-mode",
            profile_fields={"structured_output_mode": "native", "supports_tools": False},
            expected=_ExpectedModeBehavior(
                output_mode="native",
                output_tool_count=0,
                function_tool_count=0,
                has_schema_prompt=False,
            ),
        ),
        _StructuredModeCase(
            name="tool-mode",
            profile_fields={"structured_output_mode": "tool", "supports_tools": True},
            expected=_ExpectedModeBehavior(
                output_mode="tool",
                output_tool_count=1,
                function_tool_count=0,
                has_schema_prompt=False,
            ),
        ),
    ]

    retried_prompted_triage = False
    for idx, case in enumerate(cases, start=1):
        ws = tmp_path / case.name
        _write_workspace(
            ws,
            models_config={
                "active_profile": "alcf-open-weight",
                "profiles": {
                    "alcf-open-weight": {
                        "provider": "openai_compatible",
                        "model": "Qwen/Qwen2.5-72B-Instruct",
                        "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                        **case.profile_fields,
                        "auth": {"type": "alcf_globus", "service": "inference"},
                    }
                },
            },
        )
        adapter = _RecordingModelAdapter(
            inject_malformed_first_prompted_triage=(case.name == "prompted-mode"),
        )
        runner = HarnessRunner(
            workspace_dir=ws,
            env={},
            http_transport=single_paper_arxiv_transport(
                arxiv_id=f"2612.4000{idx}",
                title=f"Structured Mode Trial {case.name}",
            ),
            model_resolver=adapter.resolve,
            alcf_token_resolver=lambda _service: "alcf-ephemeral-token",
            clock=lambda: FIXED_NOW,
        )
        assert main(("run",), runner=runner) == 0
        if case.name == "prompted-mode":
            retried_prompted_triage = adapter.malformed_prompted_triage_injected

        assert [(c.stage, c.mode_behavior) for c in adapter.stage_calls] == [
            ("triage", case.expected),
            ("summarizer", case.expected),
        ]
        rendered_html = fetch_live_html(ws, runner=runner)
        assert (
            f"Synthesized Structured Mode Trial {case.name} via "
            f"openai_compatible:Qwen/Qwen2.5-72B-Instruct ({case.expected.output_mode})."
            in rendered_html
        )
    assert retried_prompted_triage is True


def test_user_selectable_model_allowlist_and_per_profile_stage_override_resolution(
    tmp_path: Path,
) -> None:
    models_file = tmp_path / "models.json"
    models_file.write_text(
        json.dumps(
            {
                "active_profile": "alcf-tara",
                "profiles": {
                    "alcf-tara": {
                        "label": "GPT-OSS 120B (ALCF Tara)",
                        "user_selectable": True,
                        "provider": "openai_compatible",
                        "model": "openai/gpt-oss-120b",
                        "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                        "structured_output_mode": "prompted",
                        "auth": {"type": "alcf_globus", "service": "inference"},
                    },
                    "alcf-fast": {
                        "user_selectable": True,
                        "provider": "openai_compatible",
                        "model": "openai/gpt-oss-20b",
                        "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                        "structured_output_mode": "prompted",
                        "auth": {"type": "alcf_globus", "service": "inference"},
                    },
                    "private-cloud": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_models_config(models_file)
    selectable = cfg.user_selectable_profiles()
    assert [name for name, _ in selectable] == ["alcf-tara", "alcf-fast"]
    assert selectable[0][1].display_label("alcf-tara") == "GPT-OSS 120B (ALCF Tara)"
    assert selectable[1][1].display_label("alcf-fast") == "alcf-fast (openai/gpt-oss-20b)"

    adapter = _RecordingModelAdapter()
    triage_stage, sum_stage, warnings = cfg.resolve_profile_stage_models(
        env={},
        model_resolver=adapter.resolve,
        alcf_token_resolver=lambda _s: "tok-123",
        triage_override="alcf-fast",
        summarizer_override="private-cloud",
    )
    assert triage_stage.profile.model == "openai/gpt-oss-20b"
    # Non-selectable override falls back cleanly to site default without resolving missing OPENAI_API_KEY
    assert sum_stage.profile.model == "openai/gpt-oss-120b"
    assert len(warnings) == 1
    assert "private-cloud" in warnings[0]

