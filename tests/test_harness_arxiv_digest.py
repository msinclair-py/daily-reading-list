from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list.cli import main
from daily_reading_list.config import ModelProfile, ModelResolver


def _extract_user_prompt(messages: list[ModelMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    parts.append(part.content)
    return "\n".join(parts)


def _build_arxiv_atom_feed(entries_xml: list[str]) -> str:
    joined_entries = "\n".join(entries_xml)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query</title>
  <id>http://arxiv.org/api/test</id>
  <updated>2026-12-09T14:00:00Z</updated>
  {joined_entries}
</feed>
"""


def _arxiv_entry(
    *,
    arxiv_id_with_version: str,
    title: str,
    authors: list[str],
    published: str,
    summary: str,
) -> str:
    authors_xml = "\n".join(
        f"    <author><name>{html.escape(author)}</name></author>" for author in authors
    )
    return f"""  <entry>
    <id>http://arxiv.org/abs/{arxiv_id_with_version}</id>
    <updated>{published}</updated>
    <published>{published}</published>
    <title>{html.escape(title)}</title>
    <summary>{html.escape(summary)}</summary>
{authors_xml}
    <link href="http://arxiv.org/abs/{arxiv_id_with_version}" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/{arxiv_id_with_version}" rel="related" type="application/pdf"/>
  </entry>"""


def test_cli_run_renders_self_contained_arxiv_abstract_digest_from_root_configs(
    tmp_path: Path,
) -> None:
    (tmp_path / "topics.json").write_text(
        json.dumps(
            {
                "settings": {
                    "max_papers_per_digest": 12,
                    "min_relevance_score": 7,
                    "per_source_candidate_limit": 50,
                    "triage_batch_size": 18,
                    "initial_lookback_days": 2,
                },
                "topics": [
                    {
                        "name": "Generative Protein Design",
                        "intent": "Flow matching and diffusion methods for de novo protein backbone generation.",
                        "keywords": ["flow matching", "protein design"],
                        "exclude_keywords": ["advertising"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "active_profile": "openai-main",
                "profiles": {
                    "openai-main": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "auth": {"type": "env", "env_var": "TEST_OPENAI_API_KEY"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    captured_requests: list[httpx.Request] = []
    feed_xml = _build_arxiv_atom_feed(
        [
            _arxiv_entry(
                arxiv_id_with_version="2612.01001v1",
                title="Equivariant Flow Matching for\n  De Novo Protein Scaffolds",
                authors=[
                    "Ada Lovelace",
                    "Alan Turing",
                    "Grace Hopper",
                    "Claude Shannon",
                ],
                published="2026-12-08T18:30:00Z",
                summary=(
                    "We introduce an SE(3)-equivariant flow matching formulation "
                    "that generates experimentally foldable protein scaffolds with "
                    "40% fewer sampling steps than score-based diffusion."
                ),
            )
        ]
    )

    def handle_http(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, text=feed_xml, headers={"content-type": "application/atom+xml"})

    resolved_credentials: list[tuple[str, str, str]] = []

    def resolve_model(profile: ModelProfile, api_key: str) -> Model:
        resolved_credentials.append((profile.provider, profile.model, api_key))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = _extract_user_prompt(messages)
            output_tool = info.output_tools[0]
            if "assessments" in output_tool.parameters_json_schema.get("properties", {}):
                assert "Flow matching and diffusion methods" in prompt
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "assessments": [
                                    {
                                        "paper_id": "2612.01001",
                                        "relevance_score": 9,
                                        "matched_topic": "Generative Protein Design",
                                        "rationale": "Directly advances flow matching for de novo protein scaffolds.",
                                    }
                                ]
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {
                                "takeaway": (
                                    "Introduces an SE(3)-equivariant flow matching method for de novo "
                                    "protein scaffold generation. Achieves foldable backbones in 40% "
                                    "fewer sampling steps than diffusion baselines."
                                )
                            },
                            "extended_summary": {
                                "problem_and_motivation": (
                                    "Diffusion-based protein backbone generators require hundreds of "
                                    "denoising trajectories, bottlenecking high-throughput scaffold design."
                                ),
                                "methodology_and_approach": (
                                    "Formulates straight-path SE(3)-equivariant flow matching over residue "
                                    "frames to transport noise directly to native-like backbones."
                                ),
                                "key_findings": (
                                    "Cuts sampling steps by 40% while preserving designability and "
                                    "experimental foldability benchmarks."
                                ),
                                "limitations_and_caveats": (
                                    "Synthesized from Abstract Only; wet-lab assay details, sequence recovery "
                                    "tables, and failure modes require inspecting the full text."
                                ),
                                "topic_relevance": (
                                    "Directly addresses Generative Protein Design via efficient SE(3) "
                                    "flow matching for de novo backbones."
                                ),
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    fixed_now = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)

    exit_code = main(
        ["run"],
        workspace_dir=tmp_path,
        env={"TEST_OPENAI_API_KEY": "sk-test-secret-key"},
        http_transport=httpx.MockTransport(handle_http),
        model_resolver=resolve_model,
        clock=lambda: fixed_now,
    )

    assert exit_code == 0
    assert resolved_credentials == [("openai", "gpt-4o-mini", "sk-test-secret-key")]

    assert len(captured_requests) == 1
    parsed_url = urlparse(str(captured_requests[0].url))
    query_params = parse_qs(parsed_url.query)
    search_query = query_params["search_query"][0]
    assert 'all:"flow matching" OR all:"protein design"' in search_query
    assert "submittedDate:[202612071400 TO 202612091400]" in search_query

    sqlite_files = list((tmp_path / "data").glob("*.sqlite*")) + list((tmp_path / "data").glob("*.db"))
    assert len(sqlite_files) == 1
    assert sqlite_files[0].stat().st_size > 0

    index_html_path = tmp_path / "output" / "index.html"
    dated_html_path = tmp_path / "output" / "2026-12-09.html"
    assert index_html_path.is_file()
    assert dated_html_path.is_file()

    html = index_html_path.read_text(encoding="utf-8")
    assert html == dated_html_path.read_text(encoding="utf-8")

    # Zero-server, file://-safe invariants
    assert "fetch(" not in html
    assert "XMLHttpRequest" not in html

    # Splash Brief card requirements
    assert "Equivariant Flow Matching for De Novo Protein Scaffolds" in html
    assert "Ada Lovelace et al." in html
    assert "2026-12-08" in html
    assert "arXiv" in html
    assert "Abstract Only" in html
    assert "Generative Protein Design" in html
    assert "9/10" in html
    assert "40% fewer sampling steps" in html

    # Expand-on-click Extended Summary requirements
    assert "Diffusion-based protein backbone generators require hundreds" in html
    assert "Formulates straight-path SE(3)-equivariant flow matching" in html
    assert "Cuts sampling steps by 40% while preserving designability" in html
    assert "Synthesized from Abstract Only" in html
    assert "Directly addresses Generative Protein Design" in html
    assert "Ada Lovelace, Alan Turing, Grace Hopper, Claude Shannon" in html
    assert "Visit Full Paper" in html
    assert 'href="https://arxiv.org/abs/2612.01001"' in html
    assert "<details" in html or "addEventListener" in html


def test_cli_run_defaults_to_two_day_window_and_honors_explicit_days_override(
    tmp_path: Path,
) -> None:
    topics_payload = {
        "topics": [
            {
                "name": "Quantum Error Correction",
                "intent": "Fault-tolerant logical qubit decoding and LDPC quantum codes.",
                "keywords": ["quantum LDPC"],
            }
        ]
    }
    models_payload = {
        "active_profile": "default",
        "profiles": {
            "default": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
            }
        },
    }

    feed_xml = _build_arxiv_atom_feed(
        [
            _arxiv_entry(
                arxiv_id_with_version="2612.01010v1",
                title="Recent Surface-to-LDPC Lattice Surgery",
                authors=["Niels Bohr"],
                published="2026-12-08T12:00:00Z",
                summary="Demonstrates low-overhead logical gates across quantum LDPC blocks.",
            ),
            _arxiv_entry(
                arxiv_id_with_version="2612.00500v1",
                title="Four-Day-Old Single-Shot LDPC Decoder",
                authors=["Paul Dirac"],
                published="2026-12-05T12:00:00Z",
                summary="Proves linear-time single-shot decoding thresholds for quantum LDPC codes.",
            ),
        ]
    )

    def make_model_resolver(triaged_ids: list[str]) -> ModelResolver:
        def resolve_model(profile: ModelProfile, api_key: str) -> Model:
            def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                prompt_data = json.loads(_extract_user_prompt(messages))
                output_tool = info.output_tools[0]
                if "candidate_papers" in prompt_data:
                    batch_ids = [item["paper_id"] for item in prompt_data["candidate_papers"]]
                    triaged_ids.extend(batch_ids)
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name=output_tool.name,
                                args={
                                    "assessments": [
                                        {
                                            "paper_id": pid,
                                            "relevance_score": 8,
                                            "matched_topic": "Quantum Error Correction",
                                            "rationale": "Relevant quantum LDPC result.",
                                        }
                                        for pid in batch_ids
                                    ]
                                },
                            )
                        ]
                    )
                paper_title = prompt_data["paper"]["title"]
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "brief": {"takeaway": f"Takeaway for {paper_title}."},
                                "extended_summary": {
                                    "problem_and_motivation": "High overhead in logical qubits.",
                                    "methodology_and_approach": "Quantum LDPC code analysis.",
                                    "key_findings": "Improved fault-tolerant threshold.",
                                    "limitations_and_caveats": "Abstract Only synthesis without full text.",
                                    "topic_relevance": "Matches Quantum Error Correction.",
                                },
                            },
                        )
                    ]
                )

            return FunctionModel(respond)

        return resolve_model

    fixed_now = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)

    # Fresh workspace 1: default 2-day lookback window
    ws_default = tmp_path / "default_window"
    ws_default.mkdir()
    (ws_default / "topics.json").write_text(json.dumps(topics_payload), encoding="utf-8")
    (ws_default / "models.json").write_text(json.dumps(models_payload), encoding="utf-8")

    default_requests: list[httpx.Request] = []
    default_triaged: list[str] = []

    def handle_default_http(request: httpx.Request) -> httpx.Response:
        default_requests.append(request)
        return httpx.Response(200, text=feed_xml)

    assert (
        main(
            ["run"],
            workspace_dir=ws_default,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(handle_default_http),
            model_resolver=make_model_resolver(default_triaged),
            clock=lambda: fixed_now,
        )
        == 0
    )
    default_query = parse_qs(urlparse(str(default_requests[0].url)).query)["search_query"][0]
    assert "submittedDate:[202612071400 TO 202612091400]" in default_query
    assert default_triaged == ["2612.01010"]
    default_html = (ws_default / "output" / "index.html").read_text(encoding="utf-8")
    assert "Recent Surface-to-LDPC Lattice Surgery" in default_html
    assert "Four-Day-Old Single-Shot LDPC Decoder" not in default_html

    # Fresh workspace 2: explicit --days 5 CLI override
    ws_override = tmp_path / "override_window"
    ws_override.mkdir()
    (ws_override / "topics.json").write_text(json.dumps(topics_payload), encoding="utf-8")
    (ws_override / "models.json").write_text(json.dumps(models_payload), encoding="utf-8")

    override_requests: list[httpx.Request] = []
    override_triaged: list[str] = []

    def handle_override_http(request: httpx.Request) -> httpx.Response:
        override_requests.append(request)
        return httpx.Response(200, text=feed_xml)

    assert (
        main(
            ["run", "--days", "5"],
            workspace_dir=ws_override,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(handle_override_http),
            model_resolver=make_model_resolver(override_triaged),
            clock=lambda: fixed_now,
        )
        == 0
    )
    override_query = parse_qs(urlparse(str(override_requests[0].url)).query)["search_query"][0]
    assert "submittedDate:[202612041400 TO 202612091400]" in override_query
    assert override_triaged == ["2612.01010", "2612.00500"]
    override_html = (ws_override / "output" / "index.html").read_text(encoding="utf-8")
    assert "Recent Surface-to-LDPC Lattice Surgery" in override_html
    assert "Four-Day-Old Single-Shot LDPC Decoder" in override_html


def test_arxiv_source_filters_excluded_keywords_locally_and_enforces_per_topic_candidate_cap(
    tmp_path: Path,
) -> None:
    (tmp_path / "topics.json").write_text(
        json.dumps(
            {
                "settings": {
                    "per_source_candidate_limit": 2,
                    "min_relevance_score": 7,
                    "max_papers_per_digest": 10,
                },
                "topics": [
                    {
                        "name": "Agentic Science",
                        "intent": "Staged LLM workflows for laboratory and computational discovery.",
                        "keywords": ["autonomous agent", "scientific workflow"],
                        "exclude_keywords": ["cryptocurrency", "ad bidding"],
                    },
                    {
                        "name": "Battery Materials",
                        "intent": "Solid-state electrolyte transport modeling.",
                        "keywords": ["solid-state electrolyte"],
                        "exclude_keywords": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "active_profile": "default",
                "profiles": {
                    "default": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    science_entries = [
        _arxiv_entry(
            arxiv_id_with_version="2612.02001v1",
            title="Autonomous Agent for CRYPTOCURRENCY Arbitrage",
            authors=["Eve Trader"],
            published="2026-12-09T10:00:00Z",
            summary="Applies multi-agent planning to decentralized token markets.",
        ),
        _arxiv_entry(
            arxiv_id_with_version="2612.02002v1",
            title="Staged Scientific Workflow for Catalyst Screening",
            authors=["Marie Curie"],
            published="2026-12-09T09:00:00Z",
            summary="Combines DFT simulation with bounded hypothesis triage.",
        ),
        _arxiv_entry(
            arxiv_id_with_version="2612.02003v1",
            title="Multi-Agent Optimization in Real-Time Auctions",
            authors=["Bob Marketer"],
            published="2026-12-09T08:00:00Z",
            summary="Improves ad bidding conversion throughput across display networks.",
        ),
        _arxiv_entry(
            arxiv_id_with_version="2612.02004v1",
            title="Automated Hypothesis Synthesis in Materials Labs",
            authors=["Rosalind Franklin"],
            published="2026-12-09T07:00:00Z",
            summary="Closed-loop X-ray diffraction workflow guided by literature synthesis.",
        ),
        _arxiv_entry(
            arxiv_id_with_version="2612.02005v1",
            title="Third Valid Workflow Paper Beyond Per-Topic Cap",
            authors=["Lise Meitner"],
            published="2026-12-09T06:00:00Z",
            summary="Valid scientific workflow paper that exceeds the 2-paper Topic intake cap.",
        ),
    ]
    battery_entries = [
        _arxiv_entry(
            arxiv_id_with_version="2612.03001v1",
            title="Lithium Garnet Solid-State Electrolyte Interfaces",
            authors=["John Goodenough"],
            published="2026-12-09T11:00:00Z",
            summary="Characterizes grain-boundary ion transport in garnet electrolytes.",
        ),
        _arxiv_entry(
            arxiv_id_with_version="2612.03002v1",
            title="Sulfide Solid-State Electrolyte Stability Windows",
            authors=["Stanley Whittingham"],
            published="2026-12-09T10:30:00Z",
            summary="Maps electrochemical stability windows across argyrodite phases.",
        ),
        _arxiv_entry(
            arxiv_id_with_version="2612.03003v1",
            title="Overflow Battery Paper Beyond Per-Topic Cap",
            authors=["Akira Yoshino"],
            published="2026-12-09T09:30:00Z",
            summary="Third electrolyte paper exceeding the per-Topic candidate intake limit.",
        ),
    ]

    def handle_http(request: httpx.Request) -> httpx.Response:
        params = parse_qs(urlparse(str(request.url)).query)
        search_query = params["search_query"][0]
        max_results = int(params["max_results"][0])
        if "scientific workflow" in search_query:
            sliced = science_entries[:max_results]
        else:
            sliced = battery_entries[:max_results]
        return httpx.Response(200, text=_build_arxiv_atom_feed(sliced))

    triaged_ids: list[str] = []

    def resolve_model(profile: ModelProfile, api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(_extract_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                candidates = prompt_data["candidate_papers"]
                triaged_ids.extend(item["paper_id"] for item in candidates)
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "assessments": [
                                    {
                                        "paper_id": item["paper_id"],
                                        "relevance_score": 8,
                                        "matched_topic": item["candidate_topics"][0],
                                        "rationale": "Strong Topic match.",
                                    }
                                    for item in candidates
                                ]
                            },
                        )
                    ]
                )
            paper = prompt_data["paper"]
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {"takeaway": f"Hook for {paper['title']}."},
                            "extended_summary": {
                                "problem_and_motivation": "Motivation.",
                                "methodology_and_approach": "Methodology.",
                                "key_findings": "Findings.",
                                "limitations_and_caveats": "Abstract Only synthesis.",
                                "topic_relevance": "Relevant.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    exit_code = main(
        ["run"],
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-key"},
        http_transport=httpx.MockTransport(handle_http),
        model_resolver=resolve_model,
        clock=lambda: datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
    )

    assert exit_code == 0
    assert triaged_ids == ["2612.02002", "2612.02004", "2612.03001", "2612.03002"]

    html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "CRYPTOCURRENCY" not in html
    assert "Real-Time Auctions" not in html
    assert "Third Valid Workflow Paper Beyond Per-Topic Cap" not in html
    assert "Overflow Battery Paper Beyond Per-Topic Cap" not in html
    assert "Staged Scientific Workflow for Catalyst Screening" in html
    assert "Automated Hypothesis Synthesis in Materials Labs" in html
    assert "Lithium Garnet Solid-State Electrolyte Interfaces" in html
    assert "Sulfide Solid-State Electrolyte Stability Windows" in html


def test_openai_compatible_profile_loads_env_auth_and_ensures_abstract_only_caveat(
    tmp_path: Path,
) -> None:
    (tmp_path / "topics.json").write_text(
        json.dumps(
            {
                "topics": [
                    {
                        "name": "Fluid Turbulence",
                        "intent": "Subgrid closure models for compressible Navier-Stokes turbulence.",
                        "keywords": ["subgrid turbulence"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "active_profile": "vllm-local",
                "profiles": {
                    "vllm-local": {
                        "provider": "openai_compatible",
                        "model": "Qwen/Qwen2.5-72B-Instruct",
                        "base_url": "http://localhost:8000/v1",
                        "auth": {"type": "env", "env_var": "VLLM_TOKEN"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    feed_xml = _build_arxiv_atom_feed(
        [
            _arxiv_entry(
                arxiv_id_with_version="2612.04001v1",
                title="Anisotropic Eddy Viscosity for Mach > 2 & Re < 10^6",
                authors=[" Osborne Reynolds ", " Andrey Kolmogorov "],
                published="2026-12-09T05:00:00Z",
                summary="Derives tensorial closure for supersonic boundary layers.",
            )
        ]
    )

    observed_profiles: list[tuple[str, str | None, str]] = []

    def resolve_model(profile: ModelProfile, api_key: str) -> Model:
        observed_profiles.append((profile.provider, profile.base_url, api_key))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(_extract_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "assessments": [
                                    {
                                        "paper_id": "2612.04001",
                                        "relevance_score": 9,
                                        "matched_topic": "Fluid Turbulence",
                                        "rationale": "Direct subgrid closure advance.",
                                    }
                                ]
                            },
                        )
                    ]
                )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {
                                "takeaway": "Tensorial subgrid closure improves supersonic wall shear predictions."
                            },
                            "extended_summary": {
                                "problem_and_motivation": "Scalar eddy viscosity fails in shocked flows.",
                                "methodology_and_approach": "Anisotropic tensor invariant projection.",
                                "key_findings": "Reduces wall heat-flux error by 28%.",
                                "limitations_and_caveats": "Evaluated only on canonical flat-plate geometries.",
                                "topic_relevance": "Core advance for Fluid Turbulence closures.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    with pytest.raises(RuntimeError, match="VLLM_TOKEN"):
        main(
            ["run"],
            workspace_dir=tmp_path,
            env={},
            http_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=feed_xml)),
            model_resolver=resolve_model,
            clock=lambda: datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
        )

    exit_code = main(
        ["run"],
        workspace_dir=tmp_path,
        env={"VLLM_TOKEN": "ephemeral-vllm-secret"},
        http_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=feed_xml)),
        model_resolver=resolve_model,
        clock=lambda: datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
    )

    assert exit_code == 0
    assert observed_profiles == [
        ("openai_compatible", "http://localhost:8000/v1", "ephemeral-vllm-secret")
    ]

    html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Anisotropic Eddy Viscosity for Mach &gt; 2 &amp; Re &lt; 10^6" in html
    assert "Osborne Reynolds, Andrey Kolmogorov" in html
    assert "Evaluated only on canonical flat-plate geometries." in html
    assert "abstract" in html.split("Limitations &amp; Caveats")[1].split("</section>")[0].lower()


def test_subsequent_run_skips_seen_arxiv_papers_across_version_updates_before_triage(
    tmp_path: Path,
) -> None:
    (tmp_path / "topics.json").write_text(
        json.dumps(
            {
                "settings": {"min_relevance_score": 7, "initial_lookback_days": 2},
                "topics": [
                    {
                        "name": "Compiler Optimization",
                        "intent": "Equality saturation and MLIR tensor compiler passes.",
                        "keywords": ["equality saturation", "MLIR"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "active_profile": "default",
                "profiles": {
                    "default": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    run1_feed = _build_arxiv_atom_feed(
        [
            _arxiv_entry(
                arxiv_id_with_version="2612.05001v1",
                title="E-Graph Equality Saturation for Polyhedral MLIR",
                authors=["Frances Allen"],
                published="2026-12-08T18:00:00Z",
                summary="Unifies loop fusion and layout selection via bounded equality saturation.",
            ),
            _arxiv_entry(
                arxiv_id_with_version="cs/0601001v1",
                title="Legacy Register Allocation Notes",
                authors=["Ken Kennedy"],
                published="2026-12-08T16:00:00Z",
                summary="Introductory lecture notes unrelated to MLIR or equality saturation.",
            ),
        ]
    )

    # Run 2 (next morning): 2612.05001 appears as v2, cs/0601001 appears as CS/0601001v3,
    # plus a newly announced Paper 2612.05003v1 submitted shortly before Run 1's timestamp.
    run2_feed = _build_arxiv_atom_feed(
        [
            _arxiv_entry(
                arxiv_id_with_version="2612.05001v2",
                title="E-Graph Equality Saturation for Polyhedral MLIR (v2)",
                authors=["Frances Allen"],
                published="2026-12-08T18:00:00Z",
                summary="Updated appendix with additional polyhedral benchmarks.",
            ),
            _arxiv_entry(
                arxiv_id_with_version="CS/0601001v3",
                title="Legacy Register Allocation Notes (v3)",
                authors=["Ken Kennedy"],
                published="2026-12-08T16:00:00Z",
                summary="Minor typo fixes to lecture notes.",
            ),
            _arxiv_entry(
                arxiv_id_with_version="2612.05003v1",
                title="Vector Dialect Superoptimization in MLIR",
                authors=["Barbara Liskov"],
                published="2026-12-09T13:30:00Z",
                summary="Synthesizes verified SIMD lowering rules for MLIR vector dialects.",
            ),
        ]
    )

    current_feed = run1_feed
    triage_batches_seen: list[list[str]] = []
    summarized_ids: list[str] = []

    def resolve_model(profile: ModelProfile, api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(_extract_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                batch_ids = [item["paper_id"] for item in prompt_data["candidate_papers"]]
                triage_batches_seen.append(batch_ids)
                scores = {"2612.05001": 9, "cs/0601001": 3, "2612.05003": 8}
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "assessments": [
                                    {
                                        "paper_id": pid,
                                        "relevance_score": scores[pid],
                                        "matched_topic": "Compiler Optimization",
                                        "rationale": f"Score for {pid}.",
                                    }
                                    for pid in batch_ids
                                ]
                            },
                        )
                    ]
                )
            paper = prompt_data["paper"]
            summarized_ids.append(paper["paper_id"])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {"takeaway": f"Summary of {paper['title']}."},
                            "extended_summary": {
                                "problem_and_motivation": "Compiler pass ordering.",
                                "methodology_and_approach": "Declarative rewrite rules.",
                                "key_findings": "1.4x speedup.",
                                "limitations_and_caveats": "Abstract Only synthesis.",
                                "topic_relevance": "Directly targets Compiler Optimization.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    # Run 1 on 2026-12-09
    assert (
        main(
            ["run"],
            workspace_dir=tmp_path,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=current_feed)),
            model_resolver=resolve_model,
            clock=lambda: datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
        )
        == 0
    )
    assert triage_batches_seen == [["2612.05001", "cs/0601001"]]
    assert summarized_ids == ["2612.05001"]

    # Run 2 on 2026-12-10: both v2/v3 seen Papers are skipped before Triage; only 2612.05003 is triaged
    current_feed = run2_feed
    assert (
        main(
            ["run"],
            workspace_dir=tmp_path,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=current_feed)),
            model_resolver=resolve_model,
            clock=lambda: datetime(2026, 12, 10, 10, 0, tzinfo=UTC),
        )
        == 0
    )
    assert triage_batches_seen == [["2612.05001", "cs/0601001"], ["2612.05003"]]
    assert summarized_ids == ["2612.05001", "2612.05003"]

    day2_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Vector Dialect Superoptimization in MLIR" in day2_html
    assert "E-Graph Equality Saturation for Polyhedral MLIR" not in day2_html

    # Re-running again on 2026-12-10 with no unseen Papers invokes neither Triage nor Summarizer
    assert (
        main(
            ["run"],
            workspace_dir=tmp_path,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=current_feed)),
            model_resolver=resolve_model,
            clock=lambda: datetime(2026, 12, 10, 11, 0, tzinfo=UTC),
        )
        == 0
    )
    assert len(triage_batches_seen) == 2
    assert len(summarized_ids) == 2
    day2_rerun_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Vector Dialect Superoptimization in MLIR" in day2_rerun_html


def test_triage_batches_unseen_candidates_enforces_score_and_digest_cap_and_isolates_summarizer_runs(
    tmp_path: Path,
) -> None:
    # Unbounded triage_batch_size (> 20) is rejected so batches stay bounded (~15-20 abstracts/call)
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "active_profile": "default",
                "profiles": {
                    "default": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "topics.json").write_text(
        json.dumps(
            {
                "settings": {"triage_batch_size": 45},
                "topics": [
                    {
                        "name": "Robotics Control",
                        "intent": "Contact-rich dexterous manipulation policies.",
                        "keywords": ["dexterous manipulation"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        main(
            ["run"],
            workspace_dir=tmp_path,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(
                lambda req: httpx.Response(200, text=_build_arxiv_atom_feed([]))
            ),
            clock=lambda: datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
        )

    # Default triage_batch_size (18) splits 23 unseen candidates into batches of 18 and 5,
    # filters by min_relevance_score (7), caps at max_papers_per_digest (3), and runs 3 isolated Summarizers.
    (tmp_path / "topics.json").write_text(
        json.dumps(
            {
                "settings": {
                    "min_relevance_score": 7,
                    "max_papers_per_digest": 3,
                },
                "topics": [
                    {
                        "name": "Robotics Control",
                        "intent": "Contact-rich dexterous manipulation policies.",
                        "keywords": ["dexterous manipulation"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    entries = [
        _arxiv_entry(
            arxiv_id_with_version=f"2612.06{idx:03d}v1",
            title=f"Dexterous Policy Study #{idx:02d}",
            authors=[f"Researcher {idx}"],
            published="2026-12-09T09:00:00Z",
            summary=f"Abstract investigating contact-rich policy variant {idx}.",
        )
        for idx in range(1, 24)
    ]
    feed_xml = _build_arxiv_atom_feed(entries)

    score_map = {
        "2612.06005": 10,
        "2612.06021": 9,
        "2612.06012": 8,
        "2612.06003": 7,
        "2612.06019": 7,
    }
    observed_batch_sizes: list[int] = []
    summarizer_contexts: list[tuple[int, str]] = []

    def resolve_model(profile: ModelProfile, api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(_extract_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                candidates = prompt_data["candidate_papers"]
                observed_batch_sizes.append(len(candidates))
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "assessments": [
                                    {
                                        "paper_id": item["paper_id"],
                                        "relevance_score": score_map.get(item["paper_id"], 4),
                                        "matched_topic": "Robotics Control",
                                        "rationale": "Evaluated against dexterous manipulation intent.",
                                    }
                                    for item in candidates
                                ]
                            },
                        )
                    ]
                )
            paper = prompt_data["paper"]
            summarizer_contexts.append((len(messages), paper["paper_id"]))
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {"takeaway": f"Takeaway for {paper['title']}."},
                            "extended_summary": {
                                "problem_and_motivation": "Contact-rich tactile uncertainty.",
                                "methodology_and_approach": "Visuotactile policy learning.",
                                "key_findings": "92% grasp success.",
                                "limitations_and_caveats": "Abstract Only synthesis.",
                                "topic_relevance": "Matches Robotics Control.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    assert (
        main(
            ["run"],
            workspace_dir=tmp_path,
            env={"OPENAI_API_KEY": "sk-key"},
            http_transport=httpx.MockTransport(lambda req: httpx.Response(200, text=feed_xml)),
            model_resolver=resolve_model,
            clock=lambda: datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
        )
        == 0
    )

    assert observed_batch_sizes == [18, 5]
    assert summarizer_contexts == [
        (1, "2612.06005"),
        (1, "2612.06021"),
        (1, "2612.06012"),
    ]

    html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "3 Papers" in html
    pos_top = html.index("Dexterous Policy Study #05")
    pos_second = html.index("Dexterous Policy Study #21")
    pos_third = html.index("Dexterous Policy Study #12")
    assert pos_top < pos_second < pos_third
    assert "Dexterous Policy Study #03" not in html
    assert "Dexterous Policy Study #01" not in html





