from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import AlcfAuthenticationError, ModelProfile
from daily_reading_list.digest_store import SqliteDigestStore
from daily_reading_list.personal_digest_store import SqlitePersonalDigestStore
from daily_reading_list.profile_store import SqliteProfileStore
from daily_reading_list.profiles import ProfileTopicsConfig, save_profile_topics_config
from tests.support import (
    RecordingOsHooks,
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    extract_initial_user_prompt,
    multi_source_transport,
    write_workspace_configs,
)
from tests.support import extract_csrf_token as _extract_csrf
from tests.support import extract_printed_password as _extract_password


def test_shared_first_multi_digest_curation_caching_three_slot_caps_topic_invalidation_and_fault_isolation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rss_url = "https://feeds.example.org/biophysics.rss"
    second_same_host_rss_url = "https://feeds.example.org/structural-biology.rss"
    write_workspace_configs(
        tmp_path,
        settings={
            "max_papers_per_digest": 2,
            "min_relevance_score": 7,
            "rss_feeds": [rss_url, second_same_host_rss_url],
        },
        topics=[
            {
                "name": "Membrane Biophysics",
                "intent": "Global Shared Topic on lipid bilayer dynamics.",
                "keywords": ["lipid bilayer"],
            }
        ],
    )

    now = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    arxiv_queries: list[str] = []
    rss_fetches: list[str] = []
    html_fetches: list[str] = []

    # 6 Papers total:
    # - 2612.51001 & 2612.51002 score 10 & 9 globally -> take the 2 Shared Digest slots!
    # - 2612.51003 scores 5 globally (Shared Triage reject!), but scores 10 for Profiles!
    # - 2612.51004 & 2612.51005 also match "lipid bilayer" (high-volume Topic capped at max_papers=1 on @alice)
    # - 2612.52001 & 2612.53001 match @alice's quieter Kinase & Cryo-EM Topics
    bilayer_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version=f"2612.5100{idx}v1",
                title=f"Lipid Bilayer Study #{idx}",
                authors=[f"Bilayer Author {idx}"],
                published="2026-12-16T08:00:00Z",
                summary=f"Investigates lipid bilayer permeability mechanism {idx}.",
            )
            for idx in range(1, 6)
        ]
    )
    kinase_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.52001v1",
                title="Allosteric Kinase Pocket Discovery",
                authors=["Marcus Lindqvist"],
                published="2026-12-16T07:30:00Z",
                summary="Maps cryptic allosteric kinase pockets.",
            )
        ]
    )
    cryo_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.53001v1",
                title="Continuous Cryo-EM Spliceosome Flow",
                authors=["Lukas Berger"],
                published="2026-12-16T07:00:00Z",
                summary="Reconstructs continuous cryo-em heterogeneity.",
            )
        ]
    )
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Biophysics Feed</title></channel></rss>"""

    def handle_arxiv(req: httpx.Request) -> httpx.Response:
        q = req.url.params["search_query"]
        arxiv_queries.append(q)
        if "lipid bilayer" in q:
            return httpx.Response(200, text=bilayer_feed)
        if "allosteric kinase" in q:
            return httpx.Response(200, text=kinase_feed)
        if "cryo-em heterogeneity" in q:
            return httpx.Response(200, text=cryo_feed)
        return httpx.Response(200, text=build_arxiv_atom_feed([]))

    def handle_rss(req: httpx.Request) -> httpx.Response:
        rss_fetches.append(str(req.url))
        return httpx.Response(200, text=rss_xml)

    def handle_extra(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.startswith("https://arxiv.org/html/"):
            html_fetches.append(url)
            return httpx.Response(
                200,
                text=(
                    "<!DOCTYPE html><html><body><article class='ltx_document'>"
                    "<section class='ltx_section'><h2 class='ltx_title_section'>1 Introduction</h2>"
                    "<p class='ltx_p'>Shared cached full-text body section.</p></section>"
                    "</article></body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    summarizer_calls: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    triage_calls: list[dict[str, Any]] = []

    def model_resolver(_profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                triage_calls.append(prompt_data)
                topic_intents = " ".join(t["intent"] for t in prompt_data["topics"])
                if "FAIL_MODEL_FOR_BROKEN_PROFILE" in topic_intents:
                    raise ModelHTTPError(
                        status_code=503,
                        model_name="stub-model",
                        body={"detail": "transient model overload"},
                    )
                is_global = any(
                    t["intent"] == "Global Shared Topic on lipid bilayer dynamics."
                    and len(prompt_data["topics"]) == 1
                    and t["name"] == "Membrane Biophysics"
                    for t in prompt_data["topics"]
                ) and "2612.51001" in {c["paper_id"] for c in prompt_data["candidate_papers"]}

                assessments = []
                for item in prompt_data["candidate_papers"]:
                    pid = item["paper_id"]
                    if is_global:
                        score_map = {
                            "2612.51001": 10,
                            "2612.51002": 9,
                            "2612.51003": 5,  # Rejected by global Shared Triage (< 7)
                            "2612.51004": 4,
                            "2612.51005": 4,
                        }
                        score = score_map.get(pid, 4)
                    else:
                        # For Profiles, 51003, 51004, 51005 all score 10, while Kinase/Cryo score 8/7
                        p_map = {
                            "2612.51003": 10,
                            "2612.51004": 10,
                            "2612.51005": 10,
                            "2612.52001": 8,
                            "2612.53001": 7,
                        }
                        score = p_map.get(pid, 8)
                    assessments.append(
                        {
                            "paper_id": pid,
                            "relevance_score": score,
                            "matched_topics": list(item["candidate_topics"]),
                            "rationale": f"Scored {pid}.",
                        }
                    )
                return ModelResponse(
                    parts=[ToolCallPart(tool_name=output_tool.name, args={"assessments": assessments})]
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
                                        "topical_fit": int(item.get("pass1_topical_fit", 8)),
                                        "quality_and_novelty": int(
                                            item.get("pass1_quality_and_novelty", 8)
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
            matched_tuple = tuple(
                (t["name"], t["intent"]) for t in prompt_data["matched_topics"]
            )
            summarizer_calls.append((paper["paper_id"], matched_tuple))
            topic_names = ", ".join(t["name"] for t in prompt_data["matched_topics"])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {"takeaway": f"Brief for {paper['paper_id']} under {topic_names}."},
                            "extended_summary": {
                                "problem_and_motivation": "Problem.",
                                "methodology_and_approach": "Method.",
                                "key_findings": "Findings.",
                                "limitations_and_caveats": "Caveats.",
                                "topic_relevance": f"Relevant to {topic_names}.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=multi_source_transport(
            arxiv=handle_arxiv,
            feeds={
                rss_url: handle_rss,
                second_same_host_rss_url: handle_rss,
            },
            extra=handle_extra,
        ),
        model_resolver=model_resolver,
        clock=lambda: now,
    )

    # Create Profiles across every lifecycle & fault-isolation state:
    # 1. @alice: clones "Membrane Biophysics" verbatim (same name & intent, max_papers=1) + Kinase + Cryo
    # 2. @bob: clones "Membrane Biophysics" verbatim (max_papers=1) -> must reuse synthesis with @alice!
    # 3. @carol: renames to "Private Peptide Membranes" with private intent (max_papers=1) -> reuses Source
    #    query & full-text extraction, NEVER reuses @alice/@bob's synthesis!
    # 4. @zero_topics: 0 Topics -> skipped cleanly with no personal_digests row
    # 5. @malformed_prof: corrupt topics.json -> isolated error on profile, never blocks others
    # 6. @model_err_prof: non-auth 503 during Triage -> isolated error on profile, never blocks others
    # 7. @disabled_prof: disabled -> skipped completely
    for handle in (
        "alice",
        "bob",
        "carol",
        "zero_topics",
        "malformed_prof",
        "model_err_prof",
        "disabled_prof",
    ):
        assert main(("profile", "create", handle), runner=runner) == 0
        capsys.readouterr()

    save_profile_topics_config(
        tmp_path,
        "alice",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Membrane Biophysics",
                        "intent": "Global Shared Topic on lipid bilayer dynamics.",
                        "keywords": ["lipid bilayer"],
                        "max_papers": 1,
                    },
                    {
                        "name": "Kinase Allostery",
                        "intent": "Cryptic allosteric kinase pockets.",
                        "keywords": ["allosteric kinase"],
                        "max_papers": 1,
                    },
                    {
                        "name": "Cryo-EM Ensembles",
                        "intent": "Continuous cryo-EM conformational ensembles.",
                        "keywords": ["cryo-em heterogeneity"],
                        "max_papers": 1,
                    },
                ]
            }
        ),
    )
    save_profile_topics_config(
        tmp_path,
        "bob",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Membrane Biophysics",
                        "intent": "Global Shared Topic on lipid bilayer dynamics.",
                        "keywords": ["lipid bilayer"],
                        "max_papers": 1,
                    }
                ]
            }
        ),
    )
    save_profile_topics_config(
        tmp_path,
        "carol",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Private Peptide Membranes",
                        "intent": "Confidential macrocycle permeability program.",
                        "keywords": ["lipid bilayer"],
                        "max_papers": 1,
                    }
                ]
            }
        ),
    )
    (tmp_path / "data" / "profiles" / "malformed_prof" / "topics.json").write_text(
        "{corrupt json",
        encoding="utf-8",
    )
    save_profile_topics_config(
        tmp_path,
        "model_err_prof",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Failing Topic",
                        "intent": "FAIL_MODEL_FOR_BROKEN_PROFILE",
                        "keywords": ["allosteric kinase"],
                    }
                ]
            }
        ),
    )
    save_profile_topics_config(
        tmp_path,
        "disabled_prof",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Disabled Topic",
                        "intent": "Should never run while disabled.",
                        "keywords": ["lipid bilayer"],
                    }
                ]
            }
        ),
    )
    assert main(("profile", "disable", "disabled_prof"), runner=runner) == 0
    capsys.readouterr()

    # Execute full daily run
    assert main(("run",), runner=runner) == 0

    db_path = tmp_path / "data" / "digests.sqlite3"
    store = SqliteDigestStore(db_path)
    profile_store = SqliteProfileStore(db_path)
    personal_store = SqlitePersonalDigestStore(db_path)
    shared_digest = store.load_digest(now.date())
    assert [p.paper.paper_id for p in shared_digest.papers] == ["2612.51001", "2612.51002"]

    # Layer 1 cache invariants:
    # - Both unnamed same-host RSS feeds fetched strictly ONCE each across Shared Digest + all active Profiles!
    assert rss_fetches == [rss_url, second_same_host_rss_url]
    # - "lipid bilayer" arXiv query executed strictly ONCE across Shared Digest, @alice, @bob, and @carol!
    lipid_queries = [q for q in arxiv_queries if "lipid bilayer" in q]
    assert len(lipid_queries) == 1
    # - "allosteric kinase" arXiv query executed strictly ONCE across @alice and @model_err_prof!
    kinase_queries = [q for q in arxiv_queries if "allosteric kinase" in q]
    assert len(kinase_queries) == 1

    # @alice Personal Digest:
    # - Excludes published Shared Digest 51001 & 51002
    # - Includes Shared Triage reject 51003!
    # - Strictly enforces max_papers=1 on "Membrane Biophysics" (rejecting 10/10 51004 & 51005 so 8/10
    #   Kinase 52001 and 7/10 Cryo 53001 take slots 2 & 3!)
    alice_prof = profile_store.find_profile_by_handle("alice")
    bob_prof = profile_store.find_profile_by_handle("bob")
    carol_prof = profile_store.find_profile_by_handle("carol")
    zero_prof = profile_store.find_profile_by_handle("zero_topics")
    mal_prof = profile_store.find_profile_by_handle("malformed_prof")
    err_prof = profile_store.find_profile_by_handle("model_err_prof")
    dis_prof = profile_store.find_profile_by_handle("disabled_prof")
    assert all(
        p is not None
        for p in (alice_prof, bob_prof, carol_prof, zero_prof, mal_prof, err_prof, dis_prof)
    )
    assert alice_prof and bob_prof and carol_prof and zero_prof and mal_prof and err_prof and dis_prof

    alice_pd = personal_store.find_personal_digest(alice_prof.profile_id, now.date())
    assert alice_pd is not None
    assert [p.paper.paper_id for p in alice_pd.papers] == [
        "2612.51003",
        "2612.52001",
        "2612.53001",
    ]

    # @bob (max_papers=1 on Membrane Biophysics, only 1 Topic configured -> strictly 1 Paper, not 3!)
    bob_pd = personal_store.find_personal_digest(bob_prof.profile_id, now.date())
    assert bob_pd is not None
    assert [p.paper.paper_id for p in bob_pd.papers] == ["2612.51003"]

    # @carol gets 2612.51003 synthesized specifically for her private Topic without leaking to/from @alice/@bob
    carol_pd = personal_store.find_personal_digest(carol_prof.profile_id, now.date())
    assert carol_pd is not None
    assert [p.paper.paper_id for p in carol_pd.papers] == ["2612.51003"]
    assert "Private Peptide Membranes" in carol_pd.papers[0].brief.takeaway
    assert "Private Peptide Membranes" not in alice_pd.papers[0].brief.takeaway

    # Layer 3 cache invariants:
    # - Full-text HTML for 2612.51003 fetched strictly ONCE across @alice, @bob, and @carol!
    assert html_fetches.count("https://arxiv.org/html/2612.51003") == 1
    # - Summarizer for 2612.51003 ran TWICE total: once shared by (@alice, @bob) with identical
    #   (Topic.name, Topic.intent), and once isolated for @carol's private (Topic.name, Topic.intent)!
    calls_for_51003 = [topics_key for pid, topics_key in summarizer_calls if pid == "2612.51003"]
    assert len(calls_for_51003) == 2

    # Fault isolation invariants:
    assert personal_store.find_personal_digest(zero_prof.profile_id, now.date()) is None
    assert zero_prof.last_curation_status == "skipped_empty_topics"
    assert personal_store.find_personal_digest(mal_prof.profile_id, now.date()) is None
    assert mal_prof.last_curation_status == "config_error"
    assert mal_prof.last_curation_error is not None
    assert personal_store.find_personal_digest(err_prof.profile_id, now.date()) is None
    assert err_prof.last_curation_status == "error"
    assert personal_store.find_personal_digest(dis_prof.profile_id, now.date()) is None
    assert store.get_run_diagnostic() is None

    # Latest-date archive permalink (`GET /digests/2026-12-16`) on malformed/errored Profiles must NOT
    # misclassify as State (a) `zero_topics_onboarding` or State (b) `pending_curation`
    from tests.support import make_authenticated_client

    for errored_handle in ("malformed_prof", "model_err_prof"):
        err_client = make_authenticated_client(tmp_path, handle=errored_handle, runner=runner)
        err_home = err_client.get("/").text
        assert 'data-personal-state="curation_error_skipped"' in err_home
        err_permalink = err_client.get("/digests/2026-12-16").text
        assert 'data-personal-state="historical_uncurated"' in err_permalink
        assert 'data-personal-state="zero_topics_onboarding"' not in err_permalink
        assert 'data-personal-state="pending_curation"' not in err_permalink

    # Topic-fingerprint seen-cache invalidation vs permanent delivered exclusion:
    # Day 2 for @bob: steady-state rerun without Topic edit skips already-evaluated 51004 & 51005 (0 Triage calls!)
    day2_now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    triage_calls.clear()
    day2_runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=multi_source_transport(
            arxiv=handle_arxiv,
            feeds={
                rss_url: handle_rss,
                second_same_host_rss_url: handle_rss,
            },
            extra=handle_extra,
        ),
        model_resolver=model_resolver,
        clock=lambda: day2_now,
    )
    # Publish Day 2 Shared Digest first (0 new papers), then check @bob's Triage calls
    assert main(("run",), runner=day2_runner) == 0
    bob_day2_pd = personal_store.find_personal_digest(bob_prof.profile_id, day2_now.date())
    assert bob_day2_pd is not None
    assert bob_day2_pd.papers == []  # 0-Paper quiet day row persisted!

    # Now @bob edits his Topic (raising max_papers from 1 to 2) -> new topics_fingerprint invalidates
    # evaluated-but-undelivered 51004 & 51005 while keeping already-delivered 51003 permanently excluded!
    save_profile_topics_config(
        tmp_path,
        "bob",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Membrane Biophysics",
                        "intent": "Updated intent unlocking second membrane paper.",
                        "keywords": ["lipid bilayer"],
                        "max_papers": 2,
                    }
                ]
            }
        ),
    )
    day3_now = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
    day3_runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=multi_source_transport(
            arxiv=handle_arxiv,
            feeds={
                rss_url: handle_rss,
                second_same_host_rss_url: handle_rss,
            },
            extra=handle_extra,
        ),
        model_resolver=model_resolver,
        clock=lambda: day3_now,
    )
    assert main(("run", "--days", "3"), runner=day3_runner) == 0
    bob_day3_pd = personal_store.find_personal_digest(bob_prof.profile_id, day3_now.date())
    assert bob_day3_pd is not None
    assert [p.paper.paper_id for p in bob_day3_pd.papers] == ["2612.51004", "2612.51005"]


def test_feedback_conditioned_triage_examples_targeted_profile_cli_dry_runs_reader_states_and_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        settings={"max_papers_per_digest": 1, "min_relevance_score": 7},
        topics=[
            {
                "name": "Shared Oncology",
                "intent": "Global oncology studies.",
                "keywords": ["pancreatic stroma"],
            }
        ],
        models_config={
            "active_profile": "alcf-tara",
            "profiles": {
                "alcf-tara": {
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-120b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/vllm/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                }
            },
        },
    )

    state: dict[str, Any] = {
        "now": datetime(2026, 12, 14, 12, 0, tzinfo=UTC),
        "auth_expired": False,
        "epmc_down": False,
    }
    captured_triage_prompts: list[dict[str, Any]] = []

    arxiv_day1 = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.61001v1",
                title="Spatial Pancreatic Stroma Perturbation Atlas",
                authors=["Clara Morales"],
                published="2026-12-14T08:00:00Z",
                summary=(
                    "Maps pancreatic stroma resistance niches using spatial kinase signaling "
                    + ("detailed experimental controls " * 20)
                ),
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.61002v1",
                title="Excluded Mouse Xenograft Pancreatic Stroma Note",
                authors=["Mouse Author"],
                published="2026-12-14T07:00:00Z",
                summary="Uses mouse xenograft models for pancreatic stroma kinase assays.",
            ),
        ]
    )
    day2_shared_entry = arxiv_entry(
        arxiv_id_with_version="2612.62001v1",
        title="Day-Two Shared Pancreatic Stroma Landscape",
        authors=["Hannah Stern"],
        published="2026-12-15T09:00:00Z",
        summary="Day-two pancreatic stroma single-cell atlas.",
    )
    day2_kinase_entry = arxiv_entry(
        arxiv_id_with_version="2612.62002v1",
        title="Human Organoid Kinase Resistance Circuits",
        authors=["Marcus Lindqvist"],
        published="2026-12-15T08:30:00Z",
        summary="Probes kinase signaling resistance in patient organoids.",
    )

    def handle_arxiv(req: httpx.Request) -> httpx.Response:
        if state["now"].day == 14:
            return httpx.Response(200, text=arxiv_day1)
        q = req.url.params["search_query"]
        if "pancreatic stroma" in q:
            return httpx.Response(200, text=build_arxiv_atom_feed([day2_shared_entry]))
        return httpx.Response(200, text=build_arxiv_atom_feed([day2_shared_entry, day2_kinase_entry]))

    def handle_epmc(req: httpx.Request) -> httpx.Response:
        if state["epmc_down"]:
            return httpx.Response(503, text="Europe PMC maintenance", request=req)
        return httpx.Response(200, json={"resultList": {"result": []}})

    def alcf_token(_svc: str) -> str:
        if state["auth_expired"]:
            msg = "invalid_grant: 30-day Globus refresh token expired"
            raise RuntimeError(msg)
        return "valid-globus-token"

    stub = StubModelHarness(
        scores_by_id={
            "2612.61001": 9,
            "2612.61002": 8,
            "2612.62001": 9,
            "2612.62002": 9,
        }
    )

    def recording_resolver(profile: ModelProfile, api_key: str) -> Model:
        base_model = stub.resolve(profile, api_key)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                parsed = json.loads(extract_initial_user_prompt(messages))
                if "candidate_papers" in parsed:
                    captured_triage_prompts.append(parsed)
            assert isinstance(base_model, FunctionModel)
            assert base_model.function is not None
            res = base_model.function(messages, info)
            assert isinstance(res, ModelResponse)
            return res

        return FunctionModel(respond)

    os_hooks = RecordingOsHooks()
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=multi_source_transport(arxiv=handle_arxiv, europe_pmc=handle_epmc),
        model_resolver=recording_resolver,
        alcf_token_resolver=alcf_token,
        clock=lambda: state["now"],
        os_hooks=os_hooks,
    )

    # Day 1 (2026-12-14): Publish Shared Digest BEFORE @sato exists (so 2026-12-14 is pre-creation!)
    state["epmc_down"] = True  # Trigger partial-run warning on Day 1 Shared Digest
    write_workspace_configs(
        tmp_path,
        settings={"max_papers_per_digest": 2, "min_relevance_score": 7},
        topics=[
            {
                "name": "Shared Oncology",
                "intent": "Global oncology studies.",
                "keywords": ["pancreatic stroma"],
            }
        ],
        models_config={
            "active_profile": "alcf-tara",
            "profiles": {
                "alcf-tara": {
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-120b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/vllm/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                }
            },
        },
    )
    assert main(("run",), runner=runner) == 0
    state["epmc_down"] = False

    # Day 2 (2026-12-15): Create @sato (0 Topics initially -> State (a) onboarding!)
    state["now"] = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
    assert main(("profile", "create", "sato"), runner=runner) == 0
    sato_pw = _extract_password(capsys.readouterr().out)

    app = runner.create_web_app()
    pub_client = TestClient(app, base_url="http://127.0.0.1:8000")
    sato_client = TestClient(app, base_url="http://127.0.0.1:8000")
    sato_client.post(
        "/login",
        data={"handle": "sato", "password": sato_pw, "next": "/"},
        follow_redirects=False,
    )

    # Latest edition right now is still 2026-12-14:
    # - Public visitor sees sanitized partial-run notice (never raw "Europe PMC" / "HTTP 503")
    pub_day1 = pub_client.get("/").text
    assert 'data-shared-warnings="sanitized"' in pub_day1
    assert "HTTP 503" not in pub_day1
    # - Signed-in @sato sees full Shared Digest warning list AND State (a) zero-Topic onboarding!
    sato_day1 = sato_client.get("/").text
    assert 'data-shared-warnings="full"' in sato_day1
    assert "Europe PMC" in sato_day1
    assert 'data-personal-state="zero_topics_onboarding"' in sato_day1

    # @sato records day-0 Feedback on Day 1 Shared Digest Papers:
    # - Thumbs-up on 2612.61001 ("kinase signaling", >400-char abstract)
    # - Thumbs-down on 2612.61002 (contains "mouse xenograft", which @sato will add to exclude_keywords!)
    csrf = _extract_csrf(sato_day1)
    assert (
        sato_client.post(
            "/profile/feedback",
            json={"paper_id": "2612.61001", "sentiment": "up"},
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 200
    )
    assert (
        sato_client.post(
            "/profile/feedback",
            json={"paper_id": "2612.61002", "sentiment": "down"},
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 200
    )

    # @sato configures 1 Personal Topic ("Legacy Kinase Name") excluding "mouse xenograft"
    save_profile_topics_config(
        tmp_path,
        "sato",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Legacy Kinase Name",
                        "intent": "Patient organoid kinase signaling circuits.",
                        "keywords": ["kinase signaling"],
                        "exclude_keywords": ["mouse xenograft"],
                    }
                ]
            }
        ),
    )

    # State (b) — 1 Personal Topic configured, awaiting next scheduled curation
    assert 'data-personal-state="pending_curation"' in sato_client.get("/").text

    # Targeted non-dry-run `run --profile sato` BEFORE today's (2026-12-15) Shared Digest exists fails fast!
    assert main(("run", "--profile", "sato"), runner=runner) != 0
    err_msg = capsys.readouterr().err
    assert "2026-12-15" in err_msg or "shared digest" in err_msg.lower()

    # Targeted `--dry-run --profile sato` BEFORE today's Shared Digest exists curates an ephemeral
    # Shared Digest + Feedback-conditioned Personal Digest preview to `output/dry-run-sato.html`
    # with ZERO SQLite writes and ZERO `fetch(` calls!
    db_bytes_before_dry_run = (tmp_path / "data" / "digests.sqlite3").read_bytes()
    captured_triage_prompts.clear()
    assert main(("run", "--dry-run", "--profile", "sato"), runner=runner) == 0
    dry_stdout = capsys.readouterr().out
    dry_sato_path = tmp_path / "output" / "dry-run-sato.html"
    assert dry_sato_path.is_file()
    assert "dry-run-sato.html" in dry_stdout
    assert (tmp_path / "data" / "digests.sqlite3").read_bytes() == db_bytes_before_dry_run
    dry_sato_html = dry_sato_path.read_text(encoding="utf-8")
    assert "fetch(" not in dry_sato_html
    assert "ephemeral in-memory Shared Digest" in dry_sato_html
    assert "Human Organoid Kinase Resistance Circuits" in dry_sato_html

    # Verify Feedback conditioning prompt invariants from the dry-run Personal Digest Triage call:
    # - Shared Digest Triage prompt had NO `reader_feedback_examples`
    # - Personal Digest Triage prompt included `reader_feedback_examples` with 2612.61001 (`up`,
    #   matched via `Topic.matches_text`, NO `paper_id` field, `abstract_excerpt` <= 400 chars),
    #   and EXCLUDED 2612.61002 because it matched batch Topic `exclude_keywords` ("mouse xenograft")!
    assert "reader_feedback_examples" not in captured_triage_prompts[0]
    personal_prompt = captured_triage_prompts[-1]
    assert "reader_feedback_examples" in personal_prompt
    examples = personal_prompt["reader_feedback_examples"]
    assert len(examples) == 1
    assert examples[0]["sentiment"] == "up"
    assert "paper_id" not in examples[0]
    assert len(examples[0]["abstract_excerpt"]) <= 400
    assert examples[0]["matched_profile_topics"] == ["Legacy Kinase Name"]

    # Bare `run --dry-run` writes `output/dry-run.html` (Shared Digest only, skipping Profiles, zero fetch)
    assert main(("run", "--dry-run"), runner=runner) == 0
    capsys.readouterr()
    bare_dry_html = (tmp_path / "output" / "dry-run.html").read_text(encoding="utf-8")
    assert "fetch(" not in bare_dry_html
    assert "@sato" not in bare_dry_html

    # Publish Day 2 Shared Digest only first (by temporarily disabling @sato), then re-enable and run
    # `daily-reading-list run --profile sato` mid-day!
    assert main(("profile", "disable", "sato"), runner=runner) == 0
    capsys.readouterr()
    # Disabled Profile is still previewable via `--dry-run --profile sato` (reusing persisted Shared Digest!)
    assert main(("run",), runner=runner) == 0
    captured_triage_prompts.clear()
    assert main(("run", "--dry-run", "--profile", "sato"), runner=runner) == 0
    capsys.readouterr()
    assert len(captured_triage_prompts) == 1  # Zero Shared Digest LLM calls when today's Shared Digest exists!
    assert "disabled" in dry_sato_path.read_text(encoding="utf-8").lower()

    # Re-enable @sato, sign back in, and backfill today's Personal Digest via `run --profile sato`
    assert main(("profile", "enable", "sato"), runner=runner) == 0
    capsys.readouterr()
    sato_client.post(
        "/login",
        data={"handle": "sato", "password": sato_pw, "next": "/"},
        follow_redirects=False,
    )
    assert main(("run", "--profile", "sato"), runner=runner) == 0

    # Historical Day 1 permalink (/digests/2026-12-14) renders State (d) pre-creation strip
    hist_html = sato_client.get("/digests/2026-12-14").text
    assert 'data-personal-state="historical_pre_creation"' in hist_html

    # @sato renames "Legacy Kinase Name" -> "Renamed Organoid Kinases" mid-day:
    # - Today's immutable Personal Digest retains "Legacy Kinase Name" styled as "Former Personal Topic"
    # - GET / shows mid-day `data-topics-drift-notice`, whereas GET /digests/2026-12-15 stays snapshot-pure!
    save_profile_topics_config(
        tmp_path,
        "sato",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Renamed Organoid Kinases",
                        "intent": "Patient organoid kinase signaling circuits.",
                        "keywords": ["kinase signaling"],
                    }
                ]
            }
        ),
    )
    home_after_rename = sato_client.get("/").text
    assert "data-topics-drift-notice" in home_after_rename
    assert "is-former-personal" in home_after_rename
    assert "Former Personal Topic" in home_after_rename

    permalink_after_rename = sato_client.get("/digests/2026-12-15").text
    assert "data-topics-drift-notice" not in permalink_after_rename
    assert "is-former-personal" in permalink_after_rename

    # Audience-tiered global `run_diagnostics` when ALCF Globus session expires on Day 3:
    state["now"] = datetime(2026, 12, 16, 7, 0, tzinfo=UTC)
    state["auth_expired"] = True
    with pytest.raises(AlcfAuthenticationError):
        main(("run",), runner=runner)
    assert len(os_hooks.notifications) == 1

    # Public visitor on GET / sees ONLY sanitized notice (zero CLI commands / model names / exceptions)
    pub_failed_home = pub_client.get("/").text
    assert 'data-run-diagnostic="sanitized"' in pub_failed_home
    assert "2026-12-16 07:00 UTC" in pub_failed_home
    assert "alcf-tokens login inference" not in pub_failed_home
    assert "alcf-tara" not in pub_failed_home

    # Signed-in @sato on GET / sees full remediation (`alcf-tokens login inference`), while dated
    # archive permalinks (/digests/2026-12-15) omit global `run_diagnostics` completely!
    sato_failed_home = sato_client.get("/").text
    assert 'data-run-diagnostic="full"' in sato_failed_home
    assert "alcf-tokens login inference" in sato_failed_home
    assert "data-run-diagnostic" not in sato_client.get("/digests/2026-12-15").text


def test_feedback_triage_round_robin_caps_at_six_per_sentiment_and_falls_back_to_two_unmatched(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        settings={"max_papers_per_digest": 12, "min_relevance_score": 7},
        topics=[
            {
                "name": "Broad Biophysics",
                "intent": "Broad molecular simulation and cryo-EM.",
                "keywords": ["simulation"],
            }
        ],
    )

    # Day 1 Shared Digest publishes 11 Papers:
    # - 7 matching Topic A ("metadynamics") -> all marked UP Feedback
    # - 1 matching Topic B ("allosteric kinase") -> marked UP Feedback (must NOT be crowded out by the 7 Topic A items!)
    # - 3 matching NEITHER Topic A nor Topic B ("cryo-tomography") -> all 3 marked DOWN Feedback (0 Topic-matched DOWN
    #   items -> must fall back to at most 2 most-recent unmatched DOWN items!)
    day1_entries = (
        [
            arxiv_entry(
                arxiv_id_with_version=f"2612.7100{idx}v1",
                title=f"Metadynamics Simulation Paper #{idx}",
                authors=[f"Meta Author {idx}"],
                published="2026-12-14T10:00:00Z",
                summary=f"Applies metadynamics simulation protocol {idx}.",
            )
            for idx in range(1, 8)
        ]
        + [
            arxiv_entry(
                arxiv_id_with_version="2612.72001v1",
                title="Quiet Allosteric Kinase Simulation Paper",
                authors=["Kinase Author"],
                published="2026-12-14T09:30:00Z",
                summary="Models allosteric kinase simulation pathways.",
            )
        ]
        + [
            arxiv_entry(
                arxiv_id_with_version=f"2612.7300{idx}v1",
                title=f"Unmatched Cryo-Tomography Simulation #{idx}",
                authors=[f"Tomography Author {idx}"],
                published="2026-12-14T08:00:00Z",
                summary=f"In-situ cryo-tomography simulation benchmark {idx}.",
            )
            for idx in range(1, 4)
        ]
    )

    day2_entries = [
        arxiv_entry(
            arxiv_id_with_version="2612.74001v1",
            title="New Metadynamics Candidate",
            authors=["New Meta"],
            published="2026-12-15T10:00:00Z",
            summary="Fresh metadynamics candidate paper.",
        ),
        arxiv_entry(
            arxiv_id_with_version="2612.74002v1",
            title="New Allosteric Kinase Candidate",
            authors=["New Kinase"],
            published="2026-12-15T09:30:00Z",
            summary="Fresh allosteric kinase candidate paper.",
        ),
    ]

    clock_state = {"now": datetime(2026, 12, 14, 12, 0, tzinfo=UTC)}
    captured_prompts: list[dict[str, Any]] = []

    def handle_arxiv(req: httpx.Request) -> httpx.Response:
        if clock_state["now"].day == 14:
            return httpx.Response(200, text=build_arxiv_atom_feed(day1_entries))
        q = req.url.params["search_query"]
        if "metadynamics" in q:
            return httpx.Response(200, text=build_arxiv_atom_feed([day2_entries[0]]))
        if "allosteric kinase" in q:
            return httpx.Response(200, text=build_arxiv_atom_feed([day2_entries[1]]))
        return httpx.Response(200, text=build_arxiv_atom_feed([]))

    stub = StubModelHarness()

    def recording_resolver(profile: ModelProfile, api_key: str) -> Model:
        base = stub.resolve(profile, api_key)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                p = json.loads(extract_initial_user_prompt(messages))
                if "candidate_papers" in p:
                    captured_prompts.append(p)
            assert isinstance(base, FunctionModel)
            assert base.function is not None
            res = base.function(messages, info)
            assert isinstance(res, ModelResponse)
            return res

        return FunctionModel(respond)

    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=multi_source_transport(arxiv=handle_arxiv),
        model_resolver=recording_resolver,
        clock=lambda: clock_state["now"],
    )
    assert main(("run",), runner=runner) == 0

    assert main(("profile", "create", "round_robin_reader"), runner=runner) == 0
    pw = _extract_password(capsys.readouterr().out)
    client = TestClient(runner.create_web_app(), base_url="http://127.0.0.1:8000")
    client.post(
        "/login",
        data={"handle": "round_robin_reader", "password": pw, "next": "/"},
        follow_redirects=False,
    )
    csrf = _extract_csrf(client.get("/").text)

    # Record Quiet Allosteric Kinase UP earliest, then 7 Metadynamics UP later -> round-robin must STILL
    # include Quiet Allosteric Kinase inside the <= 6 UP cap!
    for minute_offset, (pid, sentiment) in enumerate(
        (
            ("2612.72001", "up"),
            *[(f"2612.7100{idx}", "up") for idx in range(1, 8)],
            *[(f"2612.7300{idx}", "down") for idx in range(1, 4)],
        ),
        start=1,
    ):
        clock_state["now"] = datetime(2026, 12, 14, 13, minute_offset, tzinfo=UTC)
        assert (
            client.post(
                "/profile/feedback",
                json={"paper_id": pid, "sentiment": sentiment},
                headers={"X-CSRF-Token": csrf},
            ).status_code
            == 200
        )

    save_profile_topics_config(
        tmp_path,
        "round_robin_reader",
        ProfileTopicsConfig.model_validate(
            {
                "topics": [
                    {
                        "name": "Metadynamics Topic",
                        "intent": "Metadynamics free-energy calculations.",
                        "keywords": ["metadynamics"],
                    },
                    {
                        "name": "Kinase Topic",
                        "intent": "Allosteric kinase pocket discovery.",
                        "keywords": ["allosteric kinase"],
                    },
                ]
            }
        ),
    )

    clock_state["now"] = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    captured_prompts.clear()
    assert main(("run", "--dry-run", "--profile", "round_robin_reader"), runner=runner) == 0
    capsys.readouterr()

    # Personal Digest Triage partitions strictly per Topic (1 batch for Metadynamics, 1 for Kinase):
    # - Metadynamics batch receives strictly 6 most-recent Metadynamics UP examples (no Kinase bleed,
    #   no unmatched Cryo-Tomography DOWN noise).
    # - Kinase batch receives strictly its 1 Kinase UP example (no Metadynamics bleed, no unmatched
    #   Cryo-Tomography DOWN noise).
    personal_prompts = [p for p in captured_prompts if "reader_feedback_examples" in p]
    assert len(personal_prompts) == 2

    by_topic = {p["topics"][0]["name"]: p for p in personal_prompts}
    assert set(by_topic.keys()) == {"Metadynamics Topic", "Kinase Topic"}

    meta_prompt = by_topic["Metadynamics Topic"]
    assert len(meta_prompt["topics"]) == 1
    meta_examples = meta_prompt["reader_feedback_examples"]
    assert len(meta_examples) == 6
    assert all(ex["sentiment"] == "up" for ex in meta_examples)
    assert all(ex["matched_profile_topics"] == ["Metadynamics Topic"] for ex in meta_examples)
    assert all("Cryo-Tomography" not in ex["title"] for ex in meta_examples)
    assert all("paper_id" not in ex for ex in meta_examples)

    kinase_prompt = by_topic["Kinase Topic"]
    assert len(kinase_prompt["topics"]) == 1
    kinase_examples = kinase_prompt["reader_feedback_examples"]
    assert len(kinase_examples) == 1
    assert kinase_examples[0]["sentiment"] == "up"
    assert kinase_examples[0]["title"] == "Quiet Allosteric Kinase Simulation Paper"
    assert kinase_examples[0]["matched_profile_topics"] == ["Kinase Topic"]
    assert "paper_id" not in kinase_examples[0]


def test_per_profile_paper_limit_and_stage_model_overrides_isolate_synthesis_cache(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_workspace_configs(
        tmp_path,
        settings={"max_papers_per_digest": 1, "min_relevance_score": 7},
        topics=[
            {
                "name": "Shared Topic",
                "intent": "Global shared topic.",
                "keywords": ["shared keyword"],
            }
        ],
        models_config={
            "active_profile": "alcf-default",
            "profiles": {
                "alcf-default": {
                    "user_selectable": True,
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-120b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                },
                "alcf-fast-triage": {
                    "user_selectable": True,
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-20b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                },
                "alcf-mistral-sum": {
                    "user_selectable": True,
                    "provider": "openai_compatible",
                    "model": "mistralai/Mistral-Large-3-675B-Instruct-2512",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/metis/api/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                },
                "alcf-gemma-sum": {
                    "user_selectable": True,
                    "provider": "openai_compatible",
                    "model": "google/gemma-4-31B-it-262k",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                    "structured_output_mode": "prompted",
                    "auth": {"type": "alcf_globus", "service": "inference"},
                },
            },
        },
    )

    feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version=f"2612.8800{idx}v1",
                title=f"Folding Kinetics Paper #{idx}",
                authors=[f"Author {idx}"],
                published="2026-12-17T08:00:00Z",
                summary=f"Studies protein folding kinetics and shared keyword mechanism {idx}.",
            )
            for idx in range(1, 7)
        ]
    )

    stage_log: list[tuple[str, str]] = []

    def model_resolver(profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            from pydantic_ai.messages import TextPart

            prompt_data = json.loads(extract_initial_user_prompt(messages))
            if "candidate_papers" in prompt_data:
                stage_log.append(("triage", profile.model))
                payload: dict[str, Any] = {
                    "assessments": [
                        {
                            "paper_id": item["paper_id"],
                            "relevance_score": 10 if item["paper_id"] == "2612.88001" else 9,
                            "matched_topics": list(item["candidate_topics"]),
                            "rationale": f"Triaged by {profile.model}.",
                        }
                        for item in prompt_data["candidate_papers"]
                    ]
                }
                return ModelResponse(parts=[TextPart(content=json.dumps(payload))])

            if "finalist_papers" in prompt_data:
                rankings = [
                    {
                        "paper_id": item["paper_id"],
                        "rank": idx,
                        "topical_fit": int(item.get("pass1_topical_fit", 9)),
                        "quality_and_novelty": int(item.get("pass1_quality_and_novelty", 9)),
                        "vetoed": False,
                        "rationale": f"Reranked by {profile.model}.",
                    }
                    for idx, item in enumerate(prompt_data["finalist_papers"], start=1)
                ]
                return ModelResponse(parts=[TextPart(content=json.dumps({"rankings": rankings}))])

            stage_log.append(("summarizer", profile.model))
            paper = prompt_data["paper"]
            payload = {
                "brief": {"takeaway": f"Summary of {paper['paper_id']} by {profile.model}."},
                "extended_summary": {
                    "problem_and_motivation": "Motivation.",
                    "methodology_and_approach": "Method.",
                    "key_findings": "Findings.",
                    "limitations_and_caveats": "Abstract caveats.",
                    "topic_relevance": "Relevance.",
                },
            }
            return ModelResponse(parts=[TextPart(content=json.dumps(payload))])

        return FunctionModel(respond)

    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=multi_source_transport(arxiv=lambda _req: httpx.Response(200, text=feed)),
        model_resolver=model_resolver,
        alcf_token_resolver=lambda _s: "alcf-tok",
        clock=lambda: now,
    )

    assert main(("profile", "create", "alice"), runner=runner) == 0
    assert main(("profile", "create", "bob"), runner=runner) == 0
    capsys.readouterr()

    identical_topics = ProfileTopicsConfig.model_validate(
        {
            "topics": [
                {
                    "name": "Protein Folding",
                    "intent": "Identical Topic intent shared by two Profiles with distinct models.",
                    "keywords": ["protein folding"],
                }
            ]
        }
    )
    save_profile_topics_config(tmp_path, "alice", identical_topics)
    save_profile_topics_config(tmp_path, "bob", identical_topics)

    prof_store = SqliteProfileStore(tmp_path / "data" / "digests.sqlite3")
    alice_prof = prof_store.find_profile_by_handle("alice")
    bob_prof = prof_store.find_profile_by_handle("bob")
    assert alice_prof is not None and bob_prof is not None

    prof_store.update_profile_curation_preferences(
        profile_id=alice_prof.profile_id,
        max_papers=5,
        triage_model_profile="alcf-fast-triage",
        summarizer_model_profile="alcf-mistral-sum",
    )
    prof_store.update_profile_curation_preferences(
        profile_id=bob_prof.profile_id,
        max_papers=2,
        triage_model_profile=None,
        summarizer_model_profile="alcf-gemma-sum",
    )

    assert main(("run",), runner=runner) == 0
    capsys.readouterr()

    personal_store = SqlitePersonalDigestStore(tmp_path / "data" / "digests.sqlite3")
    alice_pd = personal_store.find_personal_digest(alice_prof.profile_id, now.date())
    bob_pd = personal_store.find_personal_digest(bob_prof.profile_id, now.date())
    assert alice_pd is not None and bob_pd is not None

    # Shared Digest took 2612.88001 (1 slot); remaining 5 Papers (88002..88006) are all delivered to @alice (max_papers=5)
    assert len(alice_pd.papers) == 5
    assert all("mistralai/Mistral-Large-3-675B-Instruct-2512" in p.brief.takeaway for p in alice_pd.papers)
    assert all("openai/gpt-oss-20b" in p.triage_rationale for p in alice_pd.papers)

    # @bob (max_papers=2) receives 2 Papers triaged by site default (120b) and synthesized by gemma-4-31B
    assert len(bob_pd.papers) == 2
    assert all("google/gemma-4-31B-it-262k" in p.brief.takeaway for p in bob_pd.papers)
    assert all("openai/gpt-oss-120b" in p.triage_rationale for p in bob_pd.papers)


def test_per_topic_personal_triage_merges_multi_topic_candidate_assessments() -> None:
    from datetime import date

    from pydantic_ai.messages import TextPart

    from daily_reading_list.agents import triage_papers
    from daily_reading_list.config import ModelProfile, ResolvedStageModel
    from daily_reading_list.domain import Paper, Topic

    topics = [
        Topic(name="Topic A", intent="Intent A", keywords=["alpha"]),
        Topic(name="Topic B", intent="Intent B", keywords=["beta"]),
    ]
    candidate = Paper(
        paper_id="2612.99001",
        title="Cross-Topic Paper",
        authors=["Author A"],
        published_date=date(2026, 12, 20),
        source="arXiv",
        abstract="Covers both alpha and beta.",
        canonical_url="https://arxiv.org/abs/2612.99001",
        candidate_topics=["Topic A", "Topic B"],
    )

    seen_batches: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        prompt = json.loads(extract_initial_user_prompt(messages))
        batch_topic = prompt["topics"][0]["name"]
        seen_batches.append([t["name"] for t in prompt["topics"]])
        score = 9 if batch_topic == "Topic B" else 7
        return ModelResponse(
            parts=[
                TextPart(
                    content=json.dumps(
                        {
                            "assessments": [
                                {
                                    "paper_id": "2612.99001",
                                    "relevance_score": score,
                                    "matched_topics": [batch_topic],
                                    "rationale": f"Scored for {batch_topic}.",
                                }
                            ]
                        }
                    )
                )
            ]
        )

    profile = ModelProfile(
        provider="openai_compatible",
        model="stub-model",
        base_url="http://localhost:8000/v1",
        structured_output_mode="prompted",
    )
    stage = ResolvedStageModel(profile=profile, model=FunctionModel(respond))
    scored_ids, selected = triage_papers(
        stage_model=stage,
        topics=topics,
        candidates=[candidate],
        batch_size=18,
        min_relevance_score=7,
        limit=3,
        selection_mode="personal",
    )

    assert seen_batches == [["Topic A"], ["Topic B"]]
    assert scored_ids == ["2612.99001"]
    assert len(selected) == 1
    assert selected[0].assessment.relevance_score == 9
    assert selected[0].assessment.matched_topics == ["Topic B", "Topic A"]
    assert selected[0].assessment.rationale == "Scored for Topic B."



