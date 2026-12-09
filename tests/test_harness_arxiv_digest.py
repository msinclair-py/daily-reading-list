from __future__ import annotations

import html
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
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
from pydantic_ai.models.openai import OpenAIChatModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import (
    ModelProfile,
    build_default_model,
    load_models_config,
    load_topics_config,
)

FIXED_NOW = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)


def _recording_transport(
    xml_text: str, captured: list[httpx.Request]
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, text=xml_text)

    return httpx.MockTransport(_handler)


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


def _write_workspace_configs(
    workspace_dir: Path,
    *,
    topics: list[dict[str, Any]],
    settings: dict[str, Any] | None = None,
    models_config: dict[str, Any] | None = None,
) -> None:
    workspace_dir.mkdir(parents=True, exist_ok=True)
    topics_doc: dict[str, Any] = {"topics": topics}
    if settings is not None:
        topics_doc["settings"] = settings
    (workspace_dir / "topics.json").write_text(json.dumps(topics_doc), encoding="utf-8")

    default_models_doc: dict[str, Any] = {
        "active_profile": "default",
        "profiles": {
            "default": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
            }
        },
    }
    (workspace_dir / "models.json").write_text(
        json.dumps(models_config or default_models_doc),
        encoding="utf-8",
    )


@dataclass
class _StubModelHarness:
    scores_by_id: Mapping[str, int] = field(default_factory=dict)
    default_score: int = 8
    matched_topic_override: Mapping[str, str] = field(default_factory=dict)
    omit_triage_ids: set[str] = field(default_factory=set)
    summary_builder: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    resolved_profiles: list[tuple[str, str, str | None, str]] = field(default_factory=list)
    triage_batches: list[list[str]] = field(default_factory=list)
    triage_prompts: list[str] = field(default_factory=list)
    summarizer_calls: list[tuple[int, str]] = field(default_factory=list)

    def resolve(self, profile: ModelProfile, api_key: str) -> Model:
        self.resolved_profiles.append(
            (profile.provider, profile.model, profile.base_url, api_key)
        )

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raw_prompt = _extract_user_prompt(messages)
            prompt_data = json.loads(raw_prompt)
            output_tool = info.output_tools[0]

            if "candidate_papers" in prompt_data:
                self.triage_prompts.append(raw_prompt)
                candidates = prompt_data["candidate_papers"]
                self.triage_batches.append([item["paper_id"] for item in candidates])
                assessments = [
                    {
                        "paper_id": item["paper_id"],
                        "relevance_score": self.scores_by_id.get(
                            item["paper_id"], self.default_score
                        ),
                        "matched_topic": self.matched_topic_override.get(
                            item["paper_id"], item["candidate_topics"][0]
                        ),
                        "rationale": f"Evaluated {item['paper_id']} against Topic intent.",
                    }
                    for item in candidates
                    if item["paper_id"] not in self.omit_triage_ids
                ]
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={"assessments": assessments},
                        )
                    ]
                )

            paper = prompt_data["paper"]
            self.summarizer_calls.append((len(messages), paper["paper_id"]))
            payload = (
                self.summary_builder(paper)
                if self.summary_builder is not None
                else {
                    "brief": {"takeaway": f"Takeaway hook for {paper['title']}."},
                    "extended_summary": {
                        "problem_and_motivation": f"Problem framing for {paper['title']}.",
                        "methodology_and_approach": "Controlled mathematical formulation.",
                        "key_findings": "Demonstrates measurable accuracy and speed gains.",
                        "limitations_and_caveats": "Synthesized from Abstract Only without full text.",
                        "topic_relevance": f"Advances {prompt_data['matched_topic']['name']}.",
                    },
                }
            )
            return ModelResponse(
                parts=[ToolCallPart(tool_name=output_tool.name, args=payload)]
            )

        return FunctionModel(respond)


def test_cli_run_renders_self_contained_arxiv_abstract_digest_from_root_configs(
    tmp_path: Path,
) -> None:
    _write_workspace_configs(
        tmp_path,
        settings={
            "max_papers_per_digest": 12,
            "min_relevance_score": 7,
            "per_source_candidate_limit": 50,
            "triage_batch_size": 18,
            "initial_lookback_days": 2,
        },
        topics=[
            {
                "name": "Generative Protein Design",
                "intent": "Flow matching and diffusion methods for de novo protein backbone generation.",
                "keywords": ["flow matching", "protein design"],
                "exclude_keywords": ["advertising"],
            }
        ],
        models_config={
            "active_profile": "openai-main",
            "profiles": {
                "openai-main": {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "auth": {"type": "env", "env_var": "TEST_OPENAI_API_KEY"},
                }
            },
        },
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

    stub_model = _StubModelHarness(
        scores_by_id={"2612.01001": 9},
        summary_builder=lambda _paper: {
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

    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"TEST_OPENAI_API_KEY": "sk-test-secret-key"},
        http_transport=httpx.MockTransport(handle_http),
        model_resolver=stub_model.resolve,
        clock=lambda: FIXED_NOW,
    )
    exit_code = main(["run"], runner=runner)

    assert exit_code == 0
    assert stub_model.resolved_profiles == [
        ("openai", "gpt-4o-mini", None, "sk-test-secret-key")
    ]
    assert "Flow matching and diffusion methods" in stub_model.triage_prompts[0]

    assert len(captured_requests) == 1
    search_query = parse_qs(urlparse(str(captured_requests[0].url)).query)["search_query"][0]
    assert 'all:"flow matching" OR all:"protein design"' in search_query
    assert "submittedDate:[202612071400 TO 202612091400]" in search_query

    sqlite_files = list((tmp_path / "data").glob("*.sqlite*"))
    assert len(sqlite_files) == 1
    assert sqlite_files[0].stat().st_size > 0

    index_html_path = tmp_path / "output" / "index.html"
    dated_html_path = tmp_path / "output" / "2026-12-09.html"
    assert index_html_path.is_file()
    assert dated_html_path.is_file()

    rendered_html = index_html_path.read_text(encoding="utf-8")
    assert rendered_html == dated_html_path.read_text(encoding="utf-8")

    # Zero-server, file://-safe invariants
    assert "fetch(" not in rendered_html
    assert "XMLHttpRequest" not in rendered_html

    # Splash Brief card requirements
    assert "Equivariant Flow Matching for De Novo Protein Scaffolds" in rendered_html
    assert "Ada Lovelace et al." in rendered_html
    assert "2026-12-08" in rendered_html
    assert "arXiv" in rendered_html
    assert "Abstract Only" in rendered_html
    assert "Generative Protein Design" in rendered_html
    assert "9/10" in rendered_html
    assert "40% fewer sampling steps" in rendered_html

    # Expand-on-click Extended Summary requirements
    assert "<details" in rendered_html
    assert "Diffusion-based protein backbone generators require hundreds" in rendered_html
    assert "Formulates straight-path SE(3)-equivariant flow matching" in rendered_html
    assert "Cuts sampling steps by 40% while preserving designability" in rendered_html
    assert "Synthesized from Abstract Only" in rendered_html
    assert "Directly addresses Generative Protein Design" in rendered_html
    assert "Ada Lovelace, Alan Turing, Grace Hopper, Claude Shannon" in rendered_html
    assert "Visit Full Paper" in rendered_html
    assert 'href="https://arxiv.org/abs/2612.01001"' in rendered_html


def test_cli_run_defaults_to_two_day_window_and_honors_explicit_days_override(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Quantum Error Correction",
            "intent": "Fault-tolerant logical qubit decoding and LDPC quantum codes.",
            "keywords": ["quantum LDPC"],
        }
    ]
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

    # Fresh workspace 1: default 2-day lookback window
    ws_default = tmp_path / "default_window"
    _write_workspace_configs(ws_default, topics=topics)
    default_requests: list[httpx.Request] = []
    default_model = _StubModelHarness()

    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=ws_default,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=_recording_transport(feed_xml, default_requests),
                model_resolver=default_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )
        == 0
    )
    default_query = parse_qs(urlparse(str(default_requests[0].url)).query)["search_query"][0]
    assert "submittedDate:[202612071400 TO 202612091400]" in default_query
    assert default_model.triage_batches == [["2612.01010"]]
    default_html = (ws_default / "output" / "index.html").read_text(encoding="utf-8")
    assert "Recent Surface-to-LDPC Lattice Surgery" in default_html
    assert "Four-Day-Old Single-Shot LDPC Decoder" not in default_html

    # Fresh workspace 2: explicit --days 5 CLI override
    ws_override = tmp_path / "override_window"
    _write_workspace_configs(ws_override, topics=topics)
    override_requests: list[httpx.Request] = []
    override_model = _StubModelHarness()

    assert (
        main(
            ["run", "--days", "5"],
            runner=HarnessRunner(
                workspace_dir=ws_override,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=_recording_transport(feed_xml, override_requests),
                model_resolver=override_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )
        == 0
    )
    override_query = parse_qs(urlparse(str(override_requests[0].url)).query)["search_query"][0]
    assert "submittedDate:[202612041400 TO 202612091400]" in override_query
    assert override_model.triage_batches == [["2612.01010", "2612.00500"]]
    override_html = (ws_override / "output" / "index.html").read_text(encoding="utf-8")
    assert "Recent Surface-to-LDPC Lattice Surgery" in override_html
    assert "Four-Day-Old Single-Shot LDPC Decoder" in override_html


def test_arxiv_source_filters_excluded_keywords_locally_and_enforces_per_topic_candidate_cap(
    tmp_path: Path,
) -> None:
    _write_workspace_configs(
        tmp_path,
        settings={
            "per_source_candidate_limit": 2,
            "min_relevance_score": 7,
            "max_papers_per_digest": 10,
        },
        topics=[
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
            summary="Characterizes grain-boundary ion transport in garnet electrolytes with cryptocurrency mention.",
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
        max_results = int(params["max_results"][0])
        if "scientific workflow" in params["search_query"][0]:
            sliced = science_entries[:max_results]
        else:
            sliced = battery_entries[:max_results]
        return httpx.Response(200, text=_build_arxiv_atom_feed(sliced))

    # Even if Triage tries to misroute 2612.03001 (which contains 'cryptocurrency' excluded by Agentic Science)
    # onto 'Agentic Science', selection enforces its valid candidate_topics ('Battery Materials').
    stub_model = _StubModelHarness(
        matched_topic_override={"2612.03001": "Agentic Science"},
    )
    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(handle_http),
                model_resolver=stub_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )
        == 0
    )

    assert stub_model.triage_batches == [["2612.02002", "2612.02004", "2612.03001", "2612.03002"]]
    rendered_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Autonomous Agent for CRYPTOCURRENCY Arbitrage" not in rendered_html
    assert "Real-Time Auctions" not in rendered_html
    assert "Third Valid Workflow Paper Beyond Per-Topic Cap" not in rendered_html
    assert "Overflow Battery Paper Beyond Per-Topic Cap" not in rendered_html
    assert "Staged Scientific Workflow for Catalyst Screening" in rendered_html
    assert "Automated Hypothesis Synthesis in Materials Labs" in rendered_html
    assert "Lithium Garnet Solid-State Electrolyte Interfaces" in rendered_html
    assert "Sulfide Solid-State Electrolyte Stability Windows" in rendered_html
    garnet_card = rendered_html.split("Lithium Garnet Solid-State Electrolyte Interfaces")[0].rsplit(
        '<details class="brief-card">', maxsplit=1
    )[1]
    assert "Battery Materials" in garnet_card


def test_root_and_openai_compatible_profiles_resolve_env_auth_and_ensure_abstract_only_caveat(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    root_topics = load_topics_config(repo_root / "topics.json")
    root_models = load_models_config(repo_root / "models.json")
    assert len(root_topics.topics) >= 1

    openai_built = build_default_model(root_models.profiles["openai-default"], "sk-openai")
    compat_built = build_default_model(root_models.profiles["openai-compatible-vllm"], "sk-vllm")
    assert isinstance(openai_built, OpenAIChatModel)
    assert isinstance(compat_built, OpenAIChatModel)
    assert openai_built.system == "openai"
    assert compat_built.system == "openai_compatible"

    _write_workspace_configs(
        tmp_path,
        topics=[
            {
                "name": "Fluid Turbulence",
                "intent": "Subgrid closure models for compressible Navier-Stokes turbulence.",
                "keywords": ["subgrid turbulence"],
            }
        ],
        models_config={
            "active_profile": "vllm-local",
            "profiles": {
                "vllm-local": {
                    "provider": "openai_compatible",
                    "model": "Qwen/Qwen2.5-72B-Instruct",
                    "base_url": "http://localhost:8000/v1",
                    "auth": {"type": "env", "env_var": "VLLM_TOKEN"},
                }
            },
        },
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

    stub_model = _StubModelHarness(
        scores_by_id={"2612.04001": 9},
        summary_builder=lambda _paper: {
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

    with pytest.raises(RuntimeError, match="VLLM_TOKEN"):
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={},
                http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=feed_xml)),
                model_resolver=stub_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )

    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"VLLM_TOKEN": "ephemeral-vllm-secret"},
                http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=feed_xml)),
                model_resolver=stub_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )
        == 0
    )
    assert stub_model.resolved_profiles == [
        (
            "openai_compatible",
            "Qwen/Qwen2.5-72B-Instruct",
            "http://localhost:8000/v1",
            "ephemeral-vllm-secret",
        )
    ]

    rendered_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Anisotropic Eddy Viscosity for Mach &gt; 2 &amp; Re &lt; 10^6" in rendered_html
    assert "Osborne Reynolds, Andrey Kolmogorov" in rendered_html
    assert "Evaluated only on canonical flat-plate geometries." in rendered_html
    caveats_block = rendered_html.split("Limitations &amp; Caveats")[1].split("</section>")[0]
    assert "abstract" in caveats_block.lower()


def test_subsequent_run_skips_seen_arxiv_papers_across_version_updates_before_triage(
    tmp_path: Path,
) -> None:
    _write_workspace_configs(
        tmp_path,
        settings={"min_relevance_score": 7, "initial_lookback_days": 2},
        topics=[
            {
                "name": "Compiler Optimization",
                "intent": "Equality saturation and MLIR tensor compiler passes.",
                "keywords": ["equality saturation", "MLIR"],
            }
        ],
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

    stub_model = _StubModelHarness(
        scores_by_id={"2612.05001": 9, "cs/0601001": 3, "2612.05003": 8},
    )

    # Run 1 on 2026-12-09
    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=run1_feed)),
                model_resolver=stub_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )
        == 0
    )
    assert stub_model.triage_batches == [["2612.05001", "cs/0601001"]]
    assert [pid for _, pid in stub_model.summarizer_calls] == ["2612.05001"]

    # Run 2 on 2026-12-10: v2/v3 of already-seen Papers are skipped prior to Triage
    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=run2_feed)),
                model_resolver=stub_model.resolve,
                clock=lambda: datetime(2026, 12, 10, 10, 0, tzinfo=UTC),
            ),
        )
        == 0
    )
    assert stub_model.triage_batches == [["2612.05001", "cs/0601001"], ["2612.05003"]]
    assert [pid for _, pid in stub_model.summarizer_calls] == ["2612.05001", "2612.05003"]

    day2_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "Vector Dialect Superoptimization in MLIR" in day2_html
    assert "E-Graph Equality Saturation for Polyhedral MLIR" not in day2_html

    # Re-running again on 2026-12-10 with zero unseen Papers makes zero LLM calls
    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=run2_feed)),
                model_resolver=stub_model.resolve,
                clock=lambda: datetime(2026, 12, 10, 11, 0, tzinfo=UTC),
            ),
        )
        == 0
    )
    assert len(stub_model.triage_batches) == 2
    assert len(stub_model.summarizer_calls) == 2
    assert "Vector Dialect Superoptimization in MLIR" in (
        tmp_path / "output" / "index.html"
    ).read_text(encoding="utf-8")


def test_triage_batches_unseen_candidates_enforces_score_and_digest_cap_and_isolates_summarizer_runs(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Robotics Control",
            "intent": "Contact-rich dexterous manipulation policies.",
            "keywords": ["dexterous manipulation"],
        }
    ]
    _write_workspace_configs(tmp_path, settings={"triage_batch_size": 45}, topics=topics)

    with pytest.raises(ValidationError):
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(
                    lambda _req: httpx.Response(200, text=_build_arxiv_atom_feed([]))
                ),
                clock=lambda: FIXED_NOW,
            ),
        )

    _write_workspace_configs(
        tmp_path,
        settings={"min_relevance_score": 7, "max_papers_per_digest": 3},
        topics=topics,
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

    stub_model = _StubModelHarness(
        default_score=4,
        scores_by_id={
            "2612.06005": 10,
            "2612.06021": 9,
            "2612.06012": 8,
            "2612.06003": 7,
            "2612.06019": 7,
        },
    )

    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=feed_xml)),
                model_resolver=stub_model.resolve,
                clock=lambda: FIXED_NOW,
            ),
        )
        == 0
    )

    assert [len(batch) for batch in stub_model.triage_batches] == [18, 5]
    assert stub_model.summarizer_calls == [
        (1, "2612.06005"),
        (1, "2612.06021"),
        (1, "2612.06012"),
    ]

    rendered_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "3 Papers" in rendered_html
    pos_top = rendered_html.index("Dexterous Policy Study #05")
    pos_second = rendered_html.index("Dexterous Policy Study #21")
    pos_third = rendered_html.index("Dexterous Policy Study #12")
    assert pos_top < pos_second < pos_third
    assert "Dexterous Policy Study #03" not in rendered_html
    assert "Dexterous Policy Study #01" not in rendered_html

    # Same-day re-run when Digest is already at max_papers_per_digest (3) never exceeds the daily cap
    extra_feed = _build_arxiv_atom_feed(
        [
            *entries,
            _arxiv_entry(
                arxiv_id_with_version="2612.06099v1",
                title="Late Afternoon Policy Study #99",
                authors=["Researcher 99"],
                published="2026-12-09T14:30:00Z",
                summary="Late afternoon paper arriving after daily cap is full.",
            ),
        ]
    )
    stub_model.scores_by_id = {**stub_model.scores_by_id, "2612.06099": 10}
    assert (
        main(
            ["run"],
            runner=HarnessRunner(
                workspace_dir=tmp_path,
                env={"OPENAI_API_KEY": "sk-key"},
                http_transport=httpx.MockTransport(
                    lambda _req: httpx.Response(200, text=extra_feed)
                ),
                model_resolver=stub_model.resolve,
                clock=lambda: datetime(2026, 12, 9, 15, 0, tzinfo=UTC),
            ),
        )
        == 0
    )
    rerun_html = (tmp_path / "output" / "index.html").read_text(encoding="utf-8")
    assert "3 Papers" in rerun_html
    assert "Late Afternoon Policy Study #99" not in rerun_html
