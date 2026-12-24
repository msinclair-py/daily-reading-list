from __future__ import annotations

import json
import stat
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import AlcfAuthenticationError, ModelProfile
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.os_hooks import MacOsHooks
from tests.support import (
    RecordingOsHooks,
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    extract_initial_user_prompt,
    fetch_live_html,
    make_authenticated_client,
    multi_source_transport,
    run_harness_cli,
    write_workspace_configs,
)


def test_partial_source_outage_publishes_digest_with_degraded_source_notice_and_catches_up_next_run(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Quantum & Materials Design",
            "intent": "Fault-tolerant quantum LDPC codes and perovskite crystal diffusion.",
            "keywords": ["quantum LDPC", "perovskite diffusion"],
        }
    ]
    write_workspace_configs(
        tmp_path,
        settings={
            "initial_lookback_days": 2,
            "rss_feeds": [
                {
                    "name": "Nature Chemistry",
                    "url": "https://www.nature.com/nchem.rss",
                }
            ],
        },
        topics=topics,
    )

    day1_arxiv_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.91001v1",
                title="Fault-Tolerant Quantum LDPC Lattice Surgery",
                authors=["Niels Bohr", "Emmy Noether"],
                published="2026-12-09T09:00:00Z",
                summary="Demonstrates low-overhead logical gates across quantum LDPC code blocks.",
            )
        ]
    )
    recovered_openalex_payload = {
        "results": [
            {
                "id": "https://openalex.org/W439991002",
                "doi": "https://doi.org/10.1038/s41563-026-91002-1",
                "title": "Missed Day-One Perovskite Diffusion Study",
                "publication_date": "2026-12-08",
                "authorships": [{"author": {"display_name": "Linus Pauling"}}],
                "abstract_inverted_index": {
                    "Models": [0],
                    "perovskite": [1],
                    "diffusion": [2],
                    "barriers": [3],
                    "across": [4],
                    "grain": [5],
                    "boundaries.": [6],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41563-026-91002-1",
                    "source": {"display_name": "Nature Materials"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            }
        ]
    }

    outage_active = {"degraded": True}

    def handle_openalex(request: httpx.Request) -> httpx.Response:
        if outage_active["degraded"]:
            return httpx.Response(
                503,
                text="503 Service Unavailable: OpenAlex upstream maintenance",
                request=request,
            )
        return httpx.Response(200, json=recovered_openalex_payload)

    def handle_epmc(request: httpx.Request) -> httpx.Response:
        if outage_active["degraded"]:
            msg = "Europe PMC search timed out"
            raise httpx.ReadTimeout(msg, request=request)
        return httpx.Response(200, json={"resultList": {"result": []}})

    def handle_rss(request: httpx.Request) -> httpx.Response:
        if outage_active["degraded"]:
            return httpx.Response(502, text="502 Bad Gateway", request=request)
        empty_rss = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<rss version=\"2.0\"><channel><title>Nature Chemistry</title></channel></rss>"
        )
        return httpx.Response(200, text=empty_rss)

    transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(200, text=day1_arxiv_xml),
        openalex=handle_openalex,
        europe_pmc=handle_epmc,
        feeds={"https://www.nature.com/nchem.rss": handle_rss},
    )
    stub_model = StubModelHarness()

    # Day 1: OpenAlex (503), Europe PMC (timeout), and Nature Chemistry RSS (502) fail; arXiv succeeds
    day1_now = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=day1_now,
        )
        == 0
    )

    public_day1_html = fetch_live_html(tmp_path, "/")
    assert "Fault-Tolerant Quantum LDPC Lattice Surgery" in public_day1_html
    assert 'data-shared-warnings="sanitized"' in public_day1_html
    assert "OpenAlex" not in public_day1_html

    authed_client = make_authenticated_client(tmp_path)
    authed_day1_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert 'data-shared-warnings="full"' in authed_day1_html
    assert "OpenAlex" in authed_day1_html
    assert "Europe PMC" in authed_day1_html
    assert "Nature Chemistry" in authed_day1_html

    # Zero-token live web serving from SQLite preserves the partial-run notice on `/digests/2026-12-09`
    rerendered_day1_html = fetch_live_html(tmp_path, "/digests/2026-12-09", client=authed_client)
    assert 'data-shared-warnings="full"' in rerendered_day1_html
    assert "OpenAlex" in rerendered_day1_html
    assert "Europe PMC" in rerendered_day1_html
    assert "Nature Chemistry" in rerendered_day1_html

    # Day 2: Degraded Sources recover; yesterday's 2026-12-08 OpenAlex Paper is caught up without
    # re-triaging yesterday's already-seen arXiv Paper, and today's clean Digest has no warning banner.
    outage_active["degraded"] = False
    day2_now = datetime(2026, 12, 10, 14, 0, tzinfo=UTC)
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=day2_now,
        )
        == 0
    )

    assert stub_model.triage_batches == [
        ["2612.91001"],
        ["doi:10.1038/s41563-026-91002-1"],
    ]
    day2_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert "Missed Day-One Perovskite Diffusion Study" in day2_html
    assert "data-shared-warnings" not in day2_html
    assert "data-shared-warnings" not in fetch_live_html(tmp_path, "/digests/2026-12-10")


def test_failed_paper_summarization_publishes_healthy_siblings_and_leaves_failed_paper_unseen_for_next_run(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Generative Catalysis",
            "intent": "Equivariant flow matching for protein enzymes and quantum catalyst design.",
            "keywords": ["equivariant flow", "quantum catalyst"],
        }
    ]
    write_workspace_configs(tmp_path, topics=topics)

    healthy_title = "Healthy Equivariant Flow Matching for Enzymes"
    failing_title = "Transiently Failing Quantum Catalyst Synthesis"
    rejected_title = "Below-Threshold Equivariant Flow Lecture Notes"

    feed_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.92001v1",
                title=healthy_title,
                authors=["Ada Lovelace"],
                published="2026-12-09T09:00:00Z",
                summary="Applies equivariant flow matching to metalloenzyme active sites.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.92002v1",
                title=failing_title,
                authors=["Marie Curie", "Linus Pauling"],
                published="2026-12-09T08:00:00Z",
                summary="Synthesizes heterogeneous quantum catalyst surfaces via diffusion.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.92003v1",
                title=rejected_title,
                authors=["Undergraduate Note"],
                published="2026-12-09T07:00:00Z",
                summary="Introductory slides mentioning equivariant flow notation.",
            ),
        ]
    )
    # Mirror the failing Paper on OpenAlex with a DOI so all identity keys (DOI, arXiv ID, fingerprint)
    # are tested for remaining unmarked as seen when summarization fails.
    openalex_mirror = {
        "results": [
            {
                "id": "https://openalex.org/W439992002",
                "doi": "https://doi.org/10.1038/s41557-026-92002-9",
                "title": failing_title,
                "publication_date": "2026-12-09",
                "authorships": [
                    {"author": {"display_name": "Marie Curie"}},
                    {"author": {"display_name": "Linus Pauling"}},
                ],
                "abstract_inverted_index": {
                    "Synthesizes": [0],
                    "quantum": [1],
                    "catalyst": [2],
                    "surfaces.": [3],
                },
                "primary_location": {
                    "is_oa": True,
                    "landing_page_url": "https://arxiv.org/abs/2612.92002",
                    "source": {"display_name": "arXiv"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            }
        ]
    }

    fail_catalyst_summary = {"active": True}
    triage_batches: list[list[str]] = []
    summarizer_attempts: list[str] = []

    def model_resolver(_profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            output_tool = info.output_tools[0]

            if "candidate_papers" in prompt_data:
                candidates = prompt_data["candidate_papers"]
                if len(messages) == 1:
                    triage_batches.append([item["paper_id"] for item in candidates])
                scores = {"2612.92001": 9, "2612.92002": 10, "2612.92003": 3}
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "assessments": [
                                    {
                                        "paper_id": item["paper_id"],
                                        "relevance_score": scores[item["paper_id"]],
                                        "matched_topics": list(item["candidate_topics"]),
                                        "rationale": "Evaluated against Topic intent.",
                                    }
                                    for item in candidates
                                ]
                            },
                        )
                    ]
                )

            if "finalist_papers" in prompt_data:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "rankings": [
                                    {
                                        "paper_id": item["paper_id"],
                                        "rank": idx,
                                        "topical_fit": int(item.get("pass1_topical_fit", 9)),
                                        "quality_and_novelty": int(
                                            item.get("pass1_quality_and_novelty", 9)
                                        ),
                                        "vetoed": False,
                                        "rationale": f"Rank #{idx}.",
                                    }
                                    for idx, item in enumerate(
                                        prompt_data["finalist_papers"], start=1
                                    )
                                ]
                            },
                        )
                    ]
                )

            paper = prompt_data["paper"]
            summarizer_attempts.append(paper["paper_id"])
            if paper["paper_id"] == "2612.92002" and fail_catalyst_summary["active"]:
                # Exhaust pydantic-ai output validation retries with an invalid schema payload
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={"brief": {"takeaway": ""}},
                        )
                    ]
                )

            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {"takeaway": f"Valid takeaway for {paper['title']}."},
                            "extended_summary": {
                                "problem_and_motivation": "Catalytic bottleneck.",
                                "methodology_and_approach": "Equivariant generative formulation.",
                                "key_findings": "Improves turnover frequency.",
                                "limitations_and_caveats": "Synthesized from Abstract Only.",
                                "topic_relevance": "Directly advances Generative Catalysis.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(200, text=feed_xml),
        openalex=lambda _req: httpx.Response(200, json=openalex_mirror),
    )

    # Day 1: 2612.92002 exhausts summarization validation retries while 2612.92001 succeeds
    day1_now = datetime(2026, 12, 9, 14, 0, tzinfo=UTC)
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            model_resolver=model_resolver,
            now=day1_now,
        )
        == 0
    )
    assert summarizer_attempts.count("2612.92002") >= 2

    public_day1_html = fetch_live_html(tmp_path, "/")
    assert f'<h3 class="paper-title">{healthy_title}</h3>' in public_day1_html
    assert f'<h3 class="paper-title">{failing_title}</h3>' not in public_day1_html
    assert 'data-shared-warnings="sanitized"' in public_day1_html
    assert failing_title not in public_day1_html

    authed_client = make_authenticated_client(tmp_path)
    authed_day1_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert 'data-shared-warnings="full"' in authed_day1_html
    assert failing_title in authed_day1_html

    # Day 2: Model recovers; 2612.92001 (healthy) and 2612.92003 (below floor) stay marked seen,
    # while 2612.92002 remained unseen across all identity keys and is retried & published cleanly.
    fail_catalyst_summary["active"] = False
    day2_now = datetime(2026, 12, 10, 14, 0, tzinfo=UTC)
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            model_resolver=model_resolver,
            now=day2_now,
        )
        == 0
    )

    assert triage_batches == [
        ["2612.92001", "2612.92002", "2612.92003"],
        ["2612.92002"],
    ]
    day2_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert f'<h3 class="paper-title">{failing_title}</h3>' in day2_html
    assert f'<h3 class="paper-title">{healthy_title}</h3>' not in day2_html
    assert "data-shared-warnings" not in day2_html


def test_expired_alcf_globus_auth_preserves_prior_digest_injects_banner_emits_alert_and_clears_on_recovery(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Leadership Computing Foundation Models",
            "intent": "Scalable scientific foundation models on HPC inference clusters.",
            "keywords": ["foundation model"],
        }
    ]
    write_workspace_configs(
        tmp_path,
        topics=topics,
        models_config={
            "active_profile": "alcf-sophia-vllm",
            "profiles": {
                "alcf-sophia-vllm": {
                    "provider": "openai_compatible",
                    "model": "meta-llama/Llama-3.3-70B-Instruct",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                }
            },
        },
    )

    feeds_by_phase = {
        1: build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version="2612.93001v1",
                    title="Day-One Sophia Foundation Model Scaling",
                    authors=["Enrico Fermi"],
                    published="2026-12-08T09:00:00Z",
                    summary="Benchmarks distributed foundation model inference on Sophia.",
                )
            ]
        ),
        2: build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version="2612.93002v1",
                    title="Day-Two Sophia Materials Foundation Model",
                    authors=["Maria Goeppert Mayer"],
                    published="2026-12-09T09:00:00Z",
                    summary="Trains a crystalline foundation model across leadership nodes.",
                )
            ]
        ),
        3: build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version="2612.93003v1",
                    title="Day-Three Post-Login Sophia Synthesis",
                    authors=["Subrahmanyan Chandrasekhar"],
                    published="2026-12-10T06:30:00Z",
                    summary="Restores daily foundation model curation after Globus login.",
                )
            ]
        ),
    }

    state: dict[str, Any] = {
        "phase": 1,
        "now": datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
        "token_expired": False,
    }

    def alcf_resolver(service: str) -> str:
        assert service == "inference"
        if state["token_expired"]:
            msg = "invalid_grant: 30-day Globus refresh session expired"
            raise RuntimeError(msg)
        return "valid-globus-bearer-token"

    os_hooks = RecordingOsHooks(launch_agents_dir=tmp_path / "LaunchAgents")
    stub_model = StubModelHarness()
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=multi_source_transport(
            arxiv=lambda _req: httpx.Response(200, text=feeds_by_phase[state["phase"]])
        ),
        model_resolver=stub_model.resolve,
        alcf_token_resolver=alcf_resolver,
        clock=lambda: state["now"],
        os_hooks=os_hooks,
    )

    # Day 1 and Day 2 establish archived and latest good Digests
    assert main(("run",), runner=runner) == 0
    state["phase"] = 2
    state["now"] = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    assert main(("run",), runner=runner) == 0
    assert os_hooks.notifications == []

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    authed_client = make_authenticated_client(tmp_path, runner=runner)
    digests_before_failure = store.list_digests()
    seen_before_failure = store.get_seen_identity()
    day1_archive_before = fetch_live_html(tmp_path, "/digests/2026-12-08", runner=runner)
    day2_archive_before = fetch_live_html(tmp_path, "/digests/2026-12-09", runner=runner)

    # Day 3 (07:00 UTC): 30-day ALCF Globus session expires during unattended run
    state["phase"] = 3
    state["now"] = datetime(2026, 12, 10, 7, 0, tzinfo=UTC)
    state["token_expired"] = True

    with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference"):
        main(("run",), runner=runner)

    # Persisted Shared Digests, seen-Paper ledger, and dated archive routes remain untouched
    assert store.list_digests() == digests_before_failure
    assert store.get_seen_identity() == seen_before_failure
    assert fetch_live_html(tmp_path, "/digests/2026-12-08", runner=runner) == day1_archive_before
    assert fetch_live_html(tmp_path, "/digests/2026-12-09", runner=runner) == day2_archive_before

    # Unauthenticated public GET / serves Day 2's Digest with a sanitized status notice (zero CLI leak)
    public_failed_html = fetch_live_html(tmp_path, "/", runner=runner)
    assert 'data-run-diagnostic="sanitized"' in public_failed_html
    assert "2026-12-10 07:00 UTC" in public_failed_html
    assert "alcf-tokens login inference" not in public_failed_html
    assert "Day-Two Sophia Materials Foundation Model" in public_failed_html

    # Signed-in Profile GET / renders the full operator diagnostic banner above the Digest cards
    failed_index_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert 'data-run-diagnostic="full"' in failed_index_html
    assert "data-collapsible-banner" in failed_index_html
    assert 'data-action="toggle-banner"' in failed_index_html
    assert 'aria-expanded="false"' in failed_index_html
    assert 'class="desert-banner-snippet"' in failed_index_html
    assert 'role="alert"' in failed_index_html
    assert "2026-12-10 07:00 UTC" in failed_index_html
    assert "alcf-tokens login inference" in failed_index_html
    assert failed_index_html.index('data-run-diagnostic="full"') < failed_index_html.index(
        'id="digest-cards-stage"'
    )
    assert "Day-Two Sophia Materials Foundation Model" in failed_index_html
    assert 'href="/digests/2026-12-09"' in failed_index_html
    assert 'href="/digests/2026-12-08"' in failed_index_html
    assert 'data-topic-filter="Leadership Computing Foundation Models"' in failed_index_html

    # Native macOS desktop notification emitted via OsHooks summarizing failure and remediation
    assert len(os_hooks.notifications) == 1
    notif_title, notif_message = os_hooks.notifications[0]
    assert "Daily Reading List" in notif_title
    assert "alcf-tokens login inference" in notif_message

    # Subsequent healthy run after re-authentication clears `run_diagnostics` from GET /
    state["token_expired"] = False
    state["now"] = datetime(2026, 12, 10, 8, 15, tzinfo=UTC)
    assert main(("run",), runner=runner) == 0
    assert len(os_hooks.notifications) == 1

    recovered_public_html = fetch_live_html(tmp_path, "/", runner=runner)
    recovered_authed_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert "Day-Three Post-Login Sophia Synthesis" in recovered_public_html
    assert "Day-Three Post-Login Sophia Synthesis" in fetch_live_html(
        tmp_path, "/digests/2026-12-10", runner=runner
    )
    assert "data-run-diagnostic" not in recovered_public_html
    assert "data-run-diagnostic" not in recovered_authed_html
    assert "alcf-tokens login inference" not in recovered_authed_html


def test_total_source_outage_and_split_stage_auth_errors_drive_launchctl_osascript_alerts_safely(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Quantum Simulation",
            "intent": "Tensor-network and quantum Monte Carlo simulation of strongly correlated matter.",
            "keywords": ["tensor network"],
        }
    ]
    split_models_config: dict[str, Any] = {
        "active_profile": "openai-triage",
        "triage_profile": "openai-triage",
        "summarizer_profile": "alcf-summarizer",
        "profiles": {
            "openai-triage": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
            },
            "alcf-summarizer": {
                "provider": "openai_compatible",
                "model": "meta-llama/Llama-3.3-70B-Instruct",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
                "auth": {"type": "alcf_globus", "service": "inference"},
            },
        },
    }

    emitted_osascript_calls: list[tuple[str, ...]] = []
    fail_osascript = {"raise_os_error": False}

    def fake_osascript(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        cmd = tuple(argv)
        emitted_osascript_calls.append(cmd)
        if fail_osascript["raise_os_error"]:
            msg = "WindowServer unavailable in headless SSH session"
            raise OSError(msg)
        return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout="", stderr="")

    all_down_transport = multi_source_transport(
        arxiv=lambda req: httpx.Response(503, text="arXiv maintenance", request=req),
        openalex=lambda req: (_ for _ in ()).throw(
            httpx.ConnectTimeout("OpenAlex timed out", request=req)
        ),
        europe_pmc=lambda req: httpx.Response(500, text="Europe PMC error", request=req),
        feeds={
            "https://feeds.example.org/physics.rss": lambda _req: httpx.Response(
                200, text="<rss><broken-unclosed-xml>"
            )
        },
    )

    # 1. Brand-new workspace where all Sources fail: leaves SQLite uncreated, writes diagnostic
    #    standalone index.html, and invokes `osascript` with safe `--` argv separation.
    ws_fresh = tmp_path / "fresh_total_outage"
    write_workspace_configs(
        ws_fresh,
        settings={"rss_feeds": [{"name": "Physics Feed", "url": "https://feeds.example.org/physics.rss"}]},
        topics=topics,
        models_config=split_models_config,
    )
    fresh_hooks = MacOsHooks(
        launch_agents_dir=tmp_path / "FreshLaunchAgents",
        domain_target="gui/501",
        notification_runner=fake_osascript,
    )
    fresh_runner = HarnessRunner(
        workspace_dir=ws_fresh,
        env={"OPENAI_API_KEY": "sk-triage-valid"},
        http_transport=all_down_transport,
        model_resolver=StubModelHarness().resolve,
        alcf_token_resolver=lambda _svc: "globus-token",
        clock=lambda: datetime(2026, 12, 9, 7, 0, tzinfo=UTC),
        os_hooks=fresh_hooks,
    )

    with pytest.raises(RuntimeError, match="All configured Sources failed"):
        main(("run",), runner=fresh_runner)

    fresh_store = SqliteDigestStore(ws_fresh / "data" / "digests.sqlite3")
    assert fresh_store.list_digests() == []
    assert fresh_store.get_run_diagnostic() is not None

    fresh_public_html = fetch_live_html(ws_fresh, "/", runner=fresh_runner)
    assert 'data-run-diagnostic="sanitized"' in fresh_public_html
    assert "data-pending-initial-digest" in fresh_public_html
    assert "Physics Feed" not in fresh_public_html

    fresh_authed_client = make_authenticated_client(ws_fresh, runner=fresh_runner)
    fresh_index_html = fetch_live_html(ws_fresh, "/", client=fresh_authed_client)
    assert 'data-run-diagnostic="full"' in fresh_index_html
    assert "2026-12-09 07:00 UTC" in fresh_index_html
    assert "arXiv" in fresh_index_html
    assert "OpenAlex" in fresh_index_html
    assert "Europe PMC" in fresh_index_html
    assert "Physics Feed" in fresh_index_html

    assert len(emitted_osascript_calls) == 1
    osascript_cmd = emitted_osascript_calls[0]
    assert osascript_cmd[0] == "osascript"
    assert osascript_cmd[1] == "-e"
    assert "display notification" in osascript_cmd[2]
    assert osascript_cmd[3] == "--"
    assert "Daily Reading List" in osascript_cmd[4]
    assert "Sources failed" in osascript_cmd[5]

    # 2. Existing workspace: consecutive total failures (all-Sources outage followed by split-stage
    #    Summarizer HTTP 401 on ALCF vLLM) preserve Day 1 Digest, replace rather than stack banners,
    #    attribute the 401 to the ALCF Summarizer stage (`alcf-tokens login inference`), and survive
    #    headless osascript OSError without masking the ModelHTTPError.
    ws_existing = tmp_path / "existing_consecutive_failures"
    write_workspace_configs(
        ws_existing,
        topics=topics,
        models_config=split_models_config,
    )

    day1_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.94001v1",
                title="Day-One Fermionic Tensor Network Contraction",
                authors=["Richard Feynman"],
                published="2026-12-08T09:00:00Z",
                summary="Accelerates 2D fermionic tensor network contraction on GPUs.",
            )
        ]
    )
    day2_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.94002v1",
                title="Day-Two Projected Entangled Pair States",
                authors=["Kenneth Wilson"],
                published="2026-12-09T08:00:00Z",
                summary="Stabilizes finite-temperature tensor network renormalization.",
            )
        ]
    )

    @dataclass
    class _Mode:
        sources_down: bool = False
        summarizer_401: bool = False
        now: datetime = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)

    mode = _Mode()

    def dynamic_arxiv(req: httpx.Request) -> httpx.Response:
        if mode.sources_down:
            return httpx.Response(503, text="arXiv 503", request=req)
        xml = day1_feed if mode.now.day == 8 else day2_feed
        return httpx.Response(200, text=xml)

    def dynamic_openalex(req: httpx.Request) -> httpx.Response:
        if mode.sources_down:
            return httpx.Response(503, text="OpenAlex 503", request=req)
        return httpx.Response(200, json={"results": []})

    def dynamic_epmc(req: httpx.Request) -> httpx.Response:
        if mode.sources_down:
            return httpx.Response(503, text="Europe PMC 503", request=req)
        return httpx.Response(200, json={"resultList": {"result": []}})

    base_stub = StubModelHarness()

    def split_stage_resolver(profile: ModelProfile, api_key: str) -> Model:
        base_model = base_stub.resolve(profile, api_key)
        if profile.provider != "openai_compatible":
            return base_model

        def summarizer_respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if mode.summarizer_401:
                raise ModelHTTPError(
                    status_code=401,
                    model_name=profile.model,
                    body={"detail": "Globus bearer token revoked by resource server"},
                )
            assert isinstance(base_model, FunctionModel)
            assert base_model.function is not None
            result = base_model.function(messages, info)
            assert isinstance(result, ModelResponse)
            return result

        return FunctionModel(summarizer_respond)

    existing_hooks = MacOsHooks(
        launch_agents_dir=tmp_path / "ExistingLaunchAgents",
        domain_target="gui/501",
        notification_runner=fake_osascript,
    )
    existing_runner = HarnessRunner(
        workspace_dir=ws_existing,
        env={"OPENAI_API_KEY": "sk-triage-valid"},
        http_transport=multi_source_transport(
            arxiv=dynamic_arxiv,
            openalex=dynamic_openalex,
            europe_pmc=dynamic_epmc,
        ),
        model_resolver=split_stage_resolver,
        alcf_token_resolver=lambda _svc: "stale-cached-48h-token",
        clock=lambda: mode.now,
        os_hooks=existing_hooks,
    )

    assert main(("run",), runner=existing_runner) == 0
    existing_store = SqliteDigestStore(ws_existing / "data" / "digests.sqlite3")
    existing_authed_client = make_authenticated_client(ws_existing, runner=existing_runner)
    day1_digests_before = existing_store.list_digests()
    day1_seen_before = existing_store.get_seen_identity()
    day1_archive_html = fetch_live_html(ws_existing, "/digests/2026-12-08", runner=existing_runner)

    # Failure A (07:00 UTC): All Sources return 503
    mode.now = datetime(2026, 12, 9, 7, 0, tzinfo=UTC)
    mode.sources_down = True
    with pytest.raises(RuntimeError, match="All configured Sources failed"):
        main(("run",), runner=existing_runner)

    assert existing_store.list_digests() == day1_digests_before
    assert existing_store.get_seen_identity() == day1_seen_before
    assert (
        fetch_live_html(ws_existing, "/digests/2026-12-08", runner=existing_runner)
        == day1_archive_html
    )
    first_fail_html = fetch_live_html(ws_existing, "/", client=existing_authed_client)
    assert first_fail_html.count('data-run-diagnostic="full"') == 1
    assert "2026-12-09 07:00 UTC" in first_fail_html
    assert "Day-One Fermionic Tensor Network Contraction" in first_fail_html

    # Failure B (09:00 UTC): Sources recover & OpenAI Triage succeeds, but ALCF Summarizer returns 401
    # while headless osascript raises OSError.
    mode.now = datetime(2026, 12, 9, 9, 0, tzinfo=UTC)
    mode.sources_down = False
    mode.summarizer_401 = True
    fail_osascript["raise_os_error"] = True

    with pytest.raises(ModelHTTPError) as http_exc:
        main(("run",), runner=existing_runner)
    assert http_exc.value.status_code == 401

    assert existing_store.list_digests() == day1_digests_before
    assert existing_store.get_seen_identity() == day1_seen_before
    assert (
        fetch_live_html(ws_existing, "/digests/2026-12-08", runner=existing_runner)
        == day1_archive_html
    )
    second_public_html = fetch_live_html(ws_existing, "/", runner=existing_runner)
    assert 'data-run-diagnostic="sanitized"' in second_public_html
    assert "alcf-tokens login inference" not in second_public_html

    second_fail_html = fetch_live_html(ws_existing, "/", client=existing_authed_client)
    assert second_fail_html.count('data-run-diagnostic="full"') == 1
    assert "2026-12-09 09:00 UTC" in second_fail_html
    assert "2026-12-09 07:00 UTC" not in second_fail_html
    assert "alcf-tokens login inference" in second_fail_html
    assert "Day-One Fermionic Tensor Network Contraction" in second_fail_html
    assert "alcf-tokens login inference" in emitted_osascript_calls[-1][5]

    # 3. Default subprocess execution path inside LaunchctlOsHooks resolves `osascript` from env PATH
    #    with stdin=/dev/null, and degrades silently when `osascript` is absent (e.g. Linux cron).
    fake_bin = tmp_path / "fake_osascript_bin"
    fake_bin.mkdir()
    captured_argv_path = tmp_path / "osascript_argv.json"
    fake_osascript_bin = fake_bin / "osascript"
    fake_osascript_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "assert os.read(0, 1) == b''\n"
        f"open({str(captured_argv_path)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_osascript_bin.chmod(fake_osascript_bin.stat().st_mode | stat.S_IXUSR)

    ws_subproc = tmp_path / "default_osascript_subproc"
    write_workspace_configs(ws_subproc, topics=topics)
    subproc_runner = HarnessRunner(
        workspace_dir=ws_subproc,
        env={"PATH": str(fake_bin)},  # Missing OPENAI_API_KEY triggers EnvAuthenticationError
        http_transport=all_down_transport,
        model_resolver=StubModelHarness().resolve,
        clock=lambda: datetime(2026, 12, 9, 10, 0, tzinfo=UTC),
        os_hooks=MacOsHooks(
            launch_agents_dir=tmp_path / "SubprocLaunchAgents",
            env={"PATH": str(fake_bin)},
            domain_target="gui/501",
        ),
    )
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        main(("run",), runner=subproc_runner)

    recorded_subproc_args = json.loads(captured_argv_path.read_text(encoding="utf-8"))
    assert recorded_subproc_args[0] == "-e"
    assert "display notification" in recorded_subproc_args[1]
    assert recorded_subproc_args[2] == "--"
    assert "OPENAI_API_KEY" in recorded_subproc_args[4]
    assert "OPENAI_API_KEY" not in fetch_live_html(ws_subproc, "/", runner=subproc_runner)
    subproc_authed_client = make_authenticated_client(ws_subproc, runner=subproc_runner)
    assert "OPENAI_API_KEY" in fetch_live_html(ws_subproc, "/", client=subproc_authed_client)


def test_same_day_reruns_with_zero_new_papers_update_and_clear_partial_run_warnings_and_watermark(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Catalytic Surfaces",
            "intent": "Single-atom catalytic surfaces and oxide support diffusion.",
            "keywords": ["single-atom catalysis"],
        }
    ]
    write_workspace_configs(tmp_path, topics=topics)

    morning_arxiv = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.96001v1",
                title="Morning Single-Atom Catalysis on Oxide Supports",
                authors=["Irving Langmuir"],
                published="2026-12-09T07:00:00Z",
                summary="Characterizes single-atom catalysis active sites on ceria.",
            )
        ]
    )
    degrade_openalex = {"down": False}

    def handle_openalex(req: httpx.Request) -> httpx.Response:
        if degrade_openalex["down"]:
            return httpx.Response(503, text="OpenAlex 503", request=req)
        return httpx.Response(200, json={"results": []})

    transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(200, text=morning_arxiv),
        openalex=handle_openalex,
    )
    stub_model = StubModelHarness()

    # 1. Healthy morning run publishes 1 Paper with no partial-run banner
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=datetime(2026, 12, 9, 8, 0, tzinfo=UTC),
        )
        == 0
    )
    authed_client = make_authenticated_client(tmp_path)
    assert "data-shared-warnings" not in fetch_live_html(tmp_path, "/", client=authed_client)

    # 2. Noon same-day re-run hits an OpenAlex 503 outage with zero new Papers; warning banner appears
    degrade_openalex["down"] = True
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=datetime(2026, 12, 9, 12, 0, tzinfo=UTC),
        )
        == 0
    )
    noon_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert 'data-shared-warnings="full"' in noon_html
    assert "OpenAlex" in noon_html
    assert "Morning Single-Atom Catalysis on Oxide Supports" in noon_html

    # 3. Afternoon same-day recovery run with zero new Papers clears the partial-run warning banner
    degrade_openalex["down"] = False
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=datetime(2026, 12, 9, 15, 0, tzinfo=UTC),
        )
        == 0
    )
    afternoon_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert "data-shared-warnings" not in afternoon_html
    assert "Morning Single-Atom Catalysis on Oxide Supports" in afternoon_html

    # 4. Next-day partial-Source outage where healthy Sources return zero qualifying Papers renders
    #    both the partial-run warning notice and an accurate partial-degradation empty state (not
    #    claiming the run "succeeded cleanly").
    degrade_openalex["down"] = True
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=datetime(2026, 12, 10, 8, 0, tzinfo=UTC),
        )
        == 0
    )
    empty_partial_html = fetch_live_html(tmp_path, "/", client=authed_client)
    assert "2026-12-10" in fetch_live_html(tmp_path, "/digests/2026-12-10", client=authed_client)
    assert 'data-shared-warnings="full"' in empty_partial_html
    assert "OpenAlex" in empty_partial_html
    assert "data-empty-shared-digest" in empty_partial_html
    assert "succeeded cleanly" not in empty_partial_html.lower()


def test_headless_failure_alert_webhook_delivers_ntfy_slack_discord_and_generic_json_safely(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Autonomous Materials Discovery",
            "intent": "Self-driving laboratories and active learning for materials synthesis.",
            "keywords": ["self-driving laboratory"],
        }
    ]
    alcf_models_config: dict[str, Any] = {
        "active_profile": "alcf-tara",
        "profiles": {
            "alcf-tara": {
                "provider": "openai_compatible",
                "model": "openai/gpt-oss-120b",
                "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                "structured_output_mode": "prompted",
                "supports_tools": True,
                "auth": {"type": "alcf_globus", "service": "inference"},
            }
        },
    }
    write_workspace_configs(
        tmp_path,
        topics=topics,
        models_config=alcf_models_config,
    )

    captured_webhooks: list[httpx.Request] = []
    webhook_behavior = {"fail_mode": ""}

    def record_webhook(request: httpx.Request) -> httpx.Response:
        captured_webhooks.append(request)
        if webhook_behavior["fail_mode"] == "timeout":
            msg = "Webhook endpoint timed out"
            raise httpx.ConnectTimeout(msg, request=request)
        if webhook_behavior["fail_mode"] == "http_500":
            return httpx.Response(500, text="Webhook receiver error", request=request)
        return httpx.Response(200, text="ok", request=request)

    transport = multi_source_transport(extra=record_webhook)
    failed_moment = datetime(2026, 12, 11, 13, 0, tzinfo=UTC)

    def expired_globus_resolver(_service: str) -> str:
        msg = "invalid_grant: 30-day Globus refresh session expired"
        raise RuntimeError(msg)

    def run_with_webhook(
        webhook_url: str | None,
        *,
        argv: Sequence[str] = ("run",),
    ) -> None:
        env: dict[str, str] = {}
        if webhook_url is not None:
            env["DAILY_READING_LIST_ALERT_WEBHOOK_URL"] = webhook_url
        runner = HarnessRunner(
            workspace_dir=tmp_path,
            env=env,
            http_transport=transport,
            model_resolver=StubModelHarness().resolve,
            alcf_token_resolver=expired_globus_resolver,
            clock=lambda: failed_moment,
            os_hooks=RecordingOsHooks(),
        )
        main(argv, runner=runner)

    # 1. Dry-run failures and blank webhook env vars never emit webhook requests
    with pytest.raises(AlcfAuthenticationError):
        run_with_webhook("https://ntfy.sh/daily-reading-list", argv=("run", "--dry-run"))
    assert captured_webhooks == []

    with pytest.raises(AlcfAuthenticationError):
        run_with_webhook("   ")
    assert captured_webhooks == []

    # 2. ntfy.sh receives plain-text UTF-8 body with Title and high Priority headers
    with pytest.raises(AlcfAuthenticationError):
        run_with_webhook("https://ntfy.sh/daily-reading-list-alerts")
    assert len(captured_webhooks) == 1
    ntfy_req = captured_webhooks.pop()
    assert str(ntfy_req.url) == "https://ntfy.sh/daily-reading-list-alerts"
    assert ntfy_req.method == "POST"
    assert ntfy_req.headers["title"] == "Daily Reading List: ALCF Auth Failed"
    assert ntfy_req.headers["priority"] == "high"
    ntfy_body = ntfy_req.content.decode("utf-8")
    assert "alcf-tokens login inference" in ntfy_body

    # 3. Slack incoming webhook receives strict {"text": ...} JSON payload
    with pytest.raises(AlcfAuthenticationError):
        run_with_webhook("https://hooks.slack.com/services/T000/B000/XXXX")
    assert len(captured_webhooks) == 1
    slack_req = captured_webhooks.pop()
    slack_payload = json.loads(slack_req.content.decode("utf-8"))
    assert set(slack_payload.keys()) == {"text"}
    assert "Daily Reading List: ALCF Auth Failed" in slack_payload["text"]
    assert "alcf-tokens login inference" in slack_payload["text"]

    # 4. Discord webhook receives strict {"content": ...} JSON payload bounded to <= 2000 chars
    with pytest.raises(AlcfAuthenticationError):
        run_with_webhook("https://discord.com/api/webhooks/123456789/ephemeral-token")
    assert len(captured_webhooks) == 1
    discord_req = captured_webhooks.pop()
    discord_payload = json.loads(discord_req.content.decode("utf-8"))
    assert set(discord_payload.keys()) == {"content"}
    assert len(discord_payload["content"]) <= 2000
    assert "Daily Reading List: ALCF Auth Failed" in discord_payload["content"]
    assert "alcf-tokens login inference" in discord_payload["content"]

    # 5. Generic JSON webhook receives structured diagnostic fields
    with pytest.raises(AlcfAuthenticationError):
        run_with_webhook("https://alerts.example.org/hooks/digest-failure")
    assert len(captured_webhooks) == 1
    generic_req = captured_webhooks.pop()
    generic_payload = json.loads(generic_req.content.decode("utf-8"))
    assert generic_payload["title"] == "Daily Reading List: ALCF Auth Failed"
    assert "alcf-tokens login inference" in generic_payload["message"]
    assert "alcf-tokens login inference" in generic_payload["remediation"]
    assert generic_payload["heading"] == "Authentication Failed: ALCF Globus Session Expired"
    assert generic_payload["failed_at"] == "2026-12-11T13:00:00Z"
    assert "alcf-tokens login inference" in generic_payload["text"]

    # 6. Webhook timeouts, HTTP 500s, and invalid URLs never mask the underlying AlcfAuthenticationError
    for fail_mode, target_url in (
        ("timeout", "https://alerts.example.org/hooks/digest-failure"),
        ("http_500", "https://alerts.example.org/hooks/digest-failure"),
        ("", "not-a-valid-http-url"),
    ):
        webhook_behavior["fail_mode"] = fail_mode
        with pytest.raises(AlcfAuthenticationError, match="alcf-tokens login inference"):
            run_with_webhook(target_url)
    assert 'data-run-diagnostic="sanitized"' in fetch_live_html(tmp_path, "/")
    webhook_authed_client = make_authenticated_client(tmp_path)
    assert 'data-run-diagnostic="full"' in fetch_live_html(
        tmp_path, "/", client=webhook_authed_client
    )
