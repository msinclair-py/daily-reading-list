from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from daily_reading_list import HarnessRunner
from daily_reading_list.config import ModelProfile
from daily_reading_list.digest_store import SqliteDigestStore
from tests.support import (
    FIXED_NOW,
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    extract_brief_card_html,
    extract_initial_user_prompt,
    fetch_live_html,
    multi_source_transport,
    run_harness_cli,
    write_workspace_configs,
)


def test_multi_topic_candidate_is_merged_summarized_once_and_rendered_with_all_matched_topic_badges(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Agentic Scientific Workflows",
            "intent": "Autonomous or staged LLM-driven workflows for hypothesis testing and lab automation.",
            "keywords": ["scientific workflow", "agent-based"],
        },
        {
            "name": "Generative Molecular Design",
            "intent": "Flow matching and diffusion models for molecular and protein structure generation.",
            "keywords": ["flow matching", "molecular generation"],
        },
        {
            "name": "Quantum Error Correction",
            "intent": "Fault-tolerant logical qubit decoding and quantum LDPC codes.",
            "keywords": ["quantum LDPC"],
        },
    ]
    write_workspace_configs(
        tmp_path,
        settings={"rss_feeds": ["https://feeds.example.org/chemistry.rss"]},
        topics=topics,
    )

    cross_cutting_title = "Autonomous Scientific Workflow for Flow Matching Molecular Generation"
    narrowed_title = "Agent-Based Annealed Flow Matching for De Novo Small Molecules"

    arxiv_workflow_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.50001v1",
                title=cross_cutting_title,
                authors=["Ada Lovelace", "Linus Pauling", "Grace Hopper"],
                published="2026-12-09T09:00:00Z",
                summary=(
                    "Couples a staged scientific workflow planner with equivariant flow matching "
                    "for closed-loop molecular generation."
                ),
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.50002v1",
                title=narrowed_title,
                authors=["Dorothy Hodgkin"],
                published="2026-12-09T08:00:00Z",
                summary=(
                    "Uses agent-based Langevin walkers inside flow matching molecular generation "
                    "without any LLM or automated research workflow."
                ),
            ),
        ]
    )
    arxiv_molecular_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.50002v1",
                title=narrowed_title,
                authors=["Dorothy Hodgkin"],
                published="2026-12-09T08:00:00Z",
                summary=(
                    "Uses agent-based Langevin walkers inside flow matching molecular generation "
                    "without any LLM or automated research workflow."
                ),
            )
        ]
    )

    openalex_molecular = {
        "results": [
            {
                "id": "https://openalex.org/W4399800001",
                "doi": "https://doi.org/10.1038/s41557-026-50001-9",
                "title": cross_cutting_title,
                "publication_date": "2026-12-09",
                "authorships": [
                    {"author": {"display_name": "Ada Lovelace"}},
                    {"author": {"display_name": "Linus Pauling"}},
                    {"author": {"display_name": "Grace Hopper"}},
                ],
                "abstract_inverted_index": {
                    "Couples": [0],
                    "scientific": [1],
                    "workflow": [2],
                    "planning": [3],
                    "with": [4],
                    "flow": [5],
                    "matching": [6],
                    "molecular": [7],
                    "generation.": [8],
                },
                "primary_location": {
                    "is_oa": True,
                    "landing_page_url": "https://arxiv.org/abs/2612.50001",
                    "source": {"display_name": "Nature Chemistry"},
                },
                "open_access": {"is_oa": True, "oa_url": "https://arxiv.org/pdf/2612.50001.pdf"},
            }
        ]
    }

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel>
    <title>Chemistry Feed</title>
    <link>https://feeds.example.org</link>
    <item>
      <title>{cross_cutting_title}</title>
      <link>https://arxiv.org/abs/2612.50001v1</link>
      <description>Staged scientific workflow with flow matching for molecular generation.</description>
      <dc:creator>Ada Lovelace</dc:creator>
      <pubDate>Wed, 09 Dec 2026 09:30:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

    def handle_arxiv(req: httpx.Request) -> httpx.Response:
        query = req.url.params["search_query"]
        if "scientific workflow" in query:
            return httpx.Response(200, text=arxiv_workflow_xml)
        if "flow matching" in query:
            return httpx.Response(200, text=arxiv_molecular_xml)
        return httpx.Response(200, text=build_arxiv_atom_feed([]))

    def handle_openalex(req: httpx.Request) -> httpx.Response:
        search = req.url.params["search"]
        if "flow matching" in search:
            return httpx.Response(200, json=openalex_molecular)
        return httpx.Response(200, json={"results": []})

    transport = multi_source_transport(
        arxiv=handle_arxiv,
        openalex=handle_openalex,
        feeds={
            "https://feeds.example.org/chemistry.rss": lambda _req: httpx.Response(
                200, text=rss_xml
            )
        },
    )

    stub_model = StubModelHarness(
        scores_by_id={"2612.50001": 9, "2612.50002": 8},
        matched_topics_by_id={
            "2612.50001": [
                "Agentic Scientific Workflows",
                "Generative Molecular Design",
            ],
            "2612.50002": ["Generative Molecular Design"],
        },
        first_try_duplicate_ids={"2612.50001"},
    )

    assert run_harness_cli(tmp_path, transport=transport, stub_model=stub_model) == 0

    # Merged prior to Triage (recovering if model tries emitting duplicate per-Topic rows) and
    # summarized at most once per distinct Paper
    assert stub_model.triage_retries == 1
    assert stub_model.triage_batches == [["2612.50001", "2612.50002"]]
    assert [pid for _, pid in stub_model.summarizer_calls] == ["2612.50001", "2612.50002"]

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    digest = store.load_digest(FIXED_NOW.date())
    assert len(digest.papers) == 2
    by_id = {entry.paper.paper_id: entry for entry in digest.papers}
    assert by_id["2612.50001"].matched_topics == [
        "Agentic Scientific Workflows",
        "Generative Molecular Design",
    ]
    assert by_id["2612.50002"].matched_topics == ["Generative Molecular Design"]

    rendered_html = fetch_live_html(tmp_path)
    assert rendered_html.count('<article class="paper-card flip-scene"') == 2

    cross_card = extract_brief_card_html(rendered_html, cross_cutting_title)
    assert '<span class="topic-pill">Agentic Scientific Workflows</span>' in cross_card
    assert '<span class="topic-pill">Generative Molecular Design</span>' in cross_card
    assert "Quantum Error Correction" not in cross_card
    assert (
        "Relevance to Agentic Scientific Workflows, Generative Molecular Design"
        in cross_card
    )

    narrowed_card = extract_brief_card_html(rendered_html, narrowed_title)
    assert '<span class="topic-pill">Generative Molecular Design</span>' in narrowed_card
    assert "Agentic Scientific Workflows" not in narrowed_card


def test_digest_selection_guarantees_global_top_three_then_round_robins_with_topic_caps_and_leftover_fill(
    tmp_path: Path,
) -> None:
    # Part 1: Default settings (min_relevance_score=7, max_papers_per_digest=12).
    # One high-volume Topic dominates with 12 qualifying Papers (all scoring 9-10) plus 2 below-floor
    # Papers, while two quieter Topics have 8/10 and 7/10 Papers that would be completely crowded out
    # by pure score sorting.
    ws_fairness = tmp_path / "fairness_defaults"
    fairness_topics = [
        {
            "name": "High-Volume LLM Agents",
            "intent": "Autonomous LLM benchmarks and reasoning harnesses.",
            "keywords": ["llm agent"],
        },
        {
            "name": "Quiet Quantum Sensing",
            "intent": "Nitrogen-vacancy diamond magnetometry and squeezed-state sensors.",
            "keywords": ["quantum sensing"],
        },
        {
            "name": "Quiet Enzyme Catalysis",
            "intent": "Computational transition-state design for metalloenzymes.",
            "keywords": ["metalloenzyme"],
        },
    ]
    write_workspace_configs(ws_fairness, topics=fairness_topics)

    llm_entries = [
        arxiv_entry(
            arxiv_id_with_version=f"2612.60{idx:03d}v1",
            title=f"High-Volume LLM Agent Study #{idx:02d}",
            authors=[f"Agent Researcher {idx}"],
            published="2026-12-09T10:00:00Z",
            summary=f"Evaluates llm agent benchmark configuration {idx}.",
        )
        for idx in range(1, 15)
    ]
    quantum_entries = [
        arxiv_entry(
            arxiv_id_with_version=f"2612.61{idx:03d}v1",
            title=f"Quantum Sensing Experiment #{idx:02d}",
            authors=[f"Quantum Physicist {idx}"],
            published="2026-12-09T09:00:00Z",
            summary=f"Demonstrates quantum sensing sensitivity bound {idx}.",
        )
        for idx in range(1, 5)
    ]
    catalysis_entries = [
        arxiv_entry(
            arxiv_id_with_version=f"2612.62{idx:03d}v1",
            title=f"Metalloenzyme Catalysis Paper #{idx:02d}",
            authors=[f"Biochemist {idx}"],
            published="2026-12-09T08:00:00Z",
            summary=f"Models metalloenzyme active-site barrier {idx}.",
        )
        for idx in range(1, 3)
    ]

    def handle_fairness_arxiv(req: httpx.Request) -> httpx.Response:
        query = req.url.params["search_query"]
        if "llm agent" in query:
            return httpx.Response(200, text=build_arxiv_atom_feed(llm_entries))
        if "quantum sensing" in query:
            return httpx.Response(200, text=build_arxiv_atom_feed(quantum_entries))
        if "metalloenzyme" in query:
            return httpx.Response(200, text=build_arxiv_atom_feed(catalysis_entries))
        return httpx.Response(200, text=build_arxiv_atom_feed([]))

    fairness_scores = {
        "2612.60001": 10,
        "2612.60002": 10,
        **{f"2612.60{idx:03d}": 9 for idx in range(3, 13)},
        "2612.60013": 6,
        "2612.60014": 5,
        "2612.61001": 8,
        "2612.61002": 8,
        "2612.61003": 7,
        "2612.61004": 6,
        "2612.62001": 8,
        "2612.62002": 7,
    }
    fairness_transport = multi_source_transport(arxiv=handle_fairness_arxiv)
    fairness_stub = StubModelHarness(scores_by_id=fairness_scores)

    assert (
        run_harness_cli(
            ws_fairness,
            transport=fairness_transport,
            stub_model=fairness_stub,
        )
        == 0
    )

    fairness_digest = SqliteDigestStore(ws_fairness / "data" / "digests.sqlite3").load_digest(
        FIXED_NOW.date()
    )
    selected_ids = {entry.paper.paper_id for entry in fairness_digest.papers}
    assert len(fairness_digest.papers) == 12
    assert selected_ids == {
        # Global Top 3 + 4 round-robin/remaining slots from High-Volume LLM Agents
        "2612.60001",
        "2612.60002",
        "2612.60003",
        "2612.60004",
        "2612.60005",
        "2612.60006",
        "2612.60007",
        # All 3 qualifying Papers (>= 7) from Quiet Quantum Sensing
        "2612.61001",
        "2612.61002",
        "2612.61003",
        # All 2 qualifying Papers (>= 7) from Quiet Enzyme Catalysis
        "2612.62001",
        "2612.62002",
    }

    # Tight cap (max_papers_per_digest=5): Global Top 3 takes 3 LLM Papers, and the remaining 2 slots
    # immediately prioritize the 2 unrepresented Topics ahead of 9/10 LLM Paper #04.
    ws_tight = tmp_path / "tight_unrepresented_priority"
    write_workspace_configs(
        ws_tight,
        settings={"max_papers_per_digest": 5},
        topics=fairness_topics,
    )
    assert (
        run_harness_cli(
            ws_tight,
            transport=fairness_transport,
            stub_model=StubModelHarness(scores_by_id=fairness_scores),
        )
        == 0
    )
    tight_digest = SqliteDigestStore(ws_tight / "data" / "digests.sqlite3").load_digest(
        FIXED_NOW.date()
    )
    assert {entry.paper.paper_id for entry in tight_digest.papers} == {
        "2612.60001",
        "2612.60002",
        "2612.60003",
        "2612.61001",
        "2612.62001",
    }

    # Part 2: Per-Topic max_papers caps during round-robin, plus leftover fill by descending score.
    # Topic A (max_papers=2) still gets all 3 Global Top-3 breakthroughs (scores 10, 10, 10) first,
    # then stops taking round-robin slots so uncapped Topic B gets its 7/10 Papers ahead of A's 9/10.
    capped_topics: list[dict[str, Any]] = [
        {
            "name": "Noisy Preprints",
            "intent": "High-volume preprints capped during round-robin.",
            "keywords": ["noisy preprint"],
            "max_papers": 2,
        },
        {
            "name": "Materials Discovery",
            "intent": "Uncapped solid-state synthesis studies.",
            "keywords": ["materials discovery"],
        },
        {
            "name": "Biophysics",
            "intent": "Capped single-molecule biophysics studies.",
            "keywords": ["single-molecule"],
            "max_papers": 1,
        },
    ]

    def make_capped_transport(*, b_count: int) -> httpx.MockTransport:
        a_xml = build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version=f"2612.7000{idx}v1",
                    title=f"Noisy Preprint #{idx}",
                    authors=[f"Author A{idx}"],
                    published="2026-12-09T10:00:00Z",
                    summary=f"Investigates noisy preprint method {idx}.",
                )
                for idx in range(1, 6)
            ]
        )
        b_xml = build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version=f"2612.7100{idx}v1",
                    title=f"Materials Discovery #{idx}",
                    authors=[f"Author B{idx}"],
                    published="2026-12-09T09:00:00Z",
                    summary=f"Investigates materials discovery structure {idx}.",
                )
                for idx in range(1, b_count + 1)
            ]
        )
        c_xml = build_arxiv_atom_feed(
            [
                arxiv_entry(
                    arxiv_id_with_version=f"2612.7200{idx}v1",
                    title=f"Biophysics Study #{idx}",
                    authors=[f"Author C{idx}"],
                    published="2026-12-09T08:00:00Z",
                    summary=f"Investigates single-molecule folding {idx}.",
                )
                for idx in range(1, 3)
            ]
        )

        def _arxiv(req: httpx.Request) -> httpx.Response:
            query = req.url.params["search_query"]
            if "noisy preprint" in query:
                return httpx.Response(200, text=a_xml)
            if "materials discovery" in query:
                return httpx.Response(200, text=b_xml)
            if "single-molecule" in query:
                return httpx.Response(200, text=c_xml)
            return httpx.Response(200, text=build_arxiv_atom_feed([]))

        return multi_source_transport(arxiv=_arxiv)

    capped_scores = {
        "2612.70001": 10,
        "2612.70002": 10,
        "2612.70003": 10,
        "2612.70004": 9,
        "2612.70005": 7,
        "2612.71001": 8,
        "2612.71002": 7,
        "2612.71003": 7,
        "2612.72001": 8,
        "2612.72002": 8,
    }

    # Subcase 2a: Uncapped Topic B has 3 Papers -> round-robin fills all 7 Digest slots without
    # giving capped Topics A or C extra round-robin slots.
    ws_capped_rr = tmp_path / "capped_round_robin"
    write_workspace_configs(
        ws_capped_rr,
        settings={"max_papers_per_digest": 7},
        topics=capped_topics,
    )
    assert (
        run_harness_cli(
            ws_capped_rr,
            transport=make_capped_transport(b_count=3),
            stub_model=StubModelHarness(scores_by_id=capped_scores),
        )
        == 0
    )
    rr_digest = SqliteDigestStore(ws_capped_rr / "data" / "digests.sqlite3").load_digest(
        FIXED_NOW.date()
    )
    assert {entry.paper.paper_id for entry in rr_digest.papers} == {
        "2612.70001",
        "2612.70002",
        "2612.70003",
        "2612.71001",
        "2612.71002",
        "2612.71003",
        "2612.72001",
    }

    # Subcase 2b: Uncapped Topic B only has 1 Paper -> round-robin stops at 5 Papers (3+1+1), and the
    # 2 leftover Digest slots up to 7 are filled by descending score (70004 @ 9, 72002 @ 8; not 70005 @ 7).
    ws_leftover = tmp_path / "capped_leftover_fill"
    write_workspace_configs(
        ws_leftover,
        settings={"max_papers_per_digest": 7},
        topics=capped_topics,
    )
    assert (
        run_harness_cli(
            ws_leftover,
            transport=make_capped_transport(b_count=1),
            stub_model=StubModelHarness(scores_by_id=capped_scores),
        )
        == 0
    )
    leftover_digest = SqliteDigestStore(ws_leftover / "data" / "digests.sqlite3").load_digest(
        FIXED_NOW.date()
    )
    assert {entry.paper.paper_id for entry in leftover_digest.papers} == {
        "2612.70001",
        "2612.70002",
        "2612.70003",
        "2612.71001",
        "2612.72001",
        "2612.70004",
        "2612.72002",
    }

    # Part 3: Equal-representation handoff after unrepresented catch-up.
    # When Global Top 3 spreads 1 Paper each across Topics T1, T2, T3 (10/10 each) while T4 has 0,
    # unrepresented catch-up gives Slot 4 to T4 (bringing T1=T2=T3=T4=1), and Slot 5 goes to T1's
    # waiting 9/10 Paper rather than giving T4 two consecutive 7/10 picks.
    ws_equal_handoff = tmp_path / "equal_representation_handoff"
    four_topics: list[dict[str, Any]] = [
        {
            "name": f"Topic {idx}",
            "intent": f"Research area {idx} intent.",
            "keywords": [f"area{idx}"],
        }
        for idx in range(1, 5)
    ]
    write_workspace_configs(
        ws_equal_handoff,
        settings={"max_papers_per_digest": 5},
        topics=four_topics,
    )

    def handle_four_topics(req: httpx.Request) -> httpx.Response:
        query = req.url.params["search_query"]
        for idx in range(1, 5):
            if f"area{idx}" in query:
                feed = build_arxiv_atom_feed(
                    [
                        arxiv_entry(
                            arxiv_id_with_version=f"2612.75{idx}0{n}v1",
                            title=f"Topic {idx} Candidate #{n}",
                            authors=[f"Scientist {idx}-{n}"],
                            published="2026-12-09T10:00:00Z",
                            summary=f"Study on area{idx} phenomenon {n}.",
                        )
                        for n in (1, 2)
                    ]
                )
                return httpx.Response(200, text=feed)
        return httpx.Response(200, text=build_arxiv_atom_feed([]))

    handoff_scores = {
        "2612.75101": 10,
        "2612.75102": 9,
        "2612.75201": 10,
        "2612.75202": 8,
        "2612.75301": 10,
        "2612.75302": 8,
        "2612.75401": 7,
        "2612.75402": 7,
    }
    assert (
        run_harness_cli(
            ws_equal_handoff,
            transport=multi_source_transport(arxiv=handle_four_topics),
            stub_model=StubModelHarness(scores_by_id=handoff_scores),
        )
        == 0
    )
    handoff_digest = SqliteDigestStore(
        ws_equal_handoff / "data" / "digests.sqlite3"
    ).load_digest(FIXED_NOW.date())
    assert {entry.paper.paper_id for entry in handoff_digest.papers} == {
        "2612.75101",
        "2612.75201",
        "2612.75301",
        "2612.75401",
        "2612.75102",
    }


def test_zero_qualifying_papers_records_and_renders_dated_empty_state_digest(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Topological Quantum Matter",
            "intent": "Fractional Chern insulators and Majorana zero modes.",
            "keywords": ["fractional chern", "majorana"],
        }
    ]
    write_workspace_configs(
        tmp_path,
        settings={"min_relevance_score": 7},
        topics=topics,
    )

    low_scoring_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.80001v1",
                title="Tangential Hall Conductivity Note",
                authors=["Lev Landau"],
                published="2026-12-09T09:00:00Z",
                summary="Brief note mentioning fractional chern terminology without new results.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.80002v1",
                title="Introductory Majorana Tutorial Slides",
                authors=["Ettore Majorana"],
                published="2026-12-09T08:00:00Z",
                summary="Pedagogical overview of majorana fermions for undergraduates.",
            ),
        ]
    )
    stub_model = StubModelHarness(
        scores_by_id={"2612.80001": 5, "2612.80002": 3},
    )
    transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(200, text=low_scoring_feed)
    )

    # Day 1 (2026-12-09): 2 candidates evaluated by Triage, 0 pass min_relevance_score -> 0 summaries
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
    assert stub_model.triage_batches == [["2612.80001", "2612.80002"]]
    assert stub_model.summarizer_calls == []

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    day1_digest = store.load_digest(day1_now.date())
    assert day1_digest.digest_date == day1_now.date()
    assert day1_digest.generated_at == day1_now
    assert day1_digest.papers == []

    assert not (tmp_path / "output" / "2026-12-09.html").exists()
    assert not (tmp_path / "output" / "index.html").exists()

    day1_html = fetch_live_html(tmp_path, "/")
    day1_dated_html = fetch_live_html(tmp_path, "/digests/2026-12-09")
    assert "2026-12-09 14:00 UTC" in day1_dated_html
    assert '<article class="paper-card flip-scene"' not in day1_html
    assert "data-empty-shared-digest" in day1_html
    assert "2026-12-09" in day1_html
    assert "2026-12-09 14:00 UTC" in day1_html
    assert "scheduled" in day1_html.lower()
    assert "succeeded" in day1_html.lower()
    assert "no qualifying papers" in day1_html.lower()
    assert "Tangential Hall Conductivity Note" not in day1_html

    # Day 2 (2026-12-10): Yesterday's low-scoring Papers are already marked seen and zero new Papers
    # appear -> zero LLM calls, dated 2026-12-10 empty-state Digest recorded & served while
    # preserving `/digests/2026-12-09`.
    day2_now = datetime(2026, 12, 10, 7, 0, tzinfo=UTC)
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=day2_now,
        )
        == 0
    )
    assert len(stub_model.triage_batches) == 1
    assert stub_model.summarizer_calls == []

    day2_digest = store.load_digest(day2_now.date())
    assert day2_digest.digest_date == day2_now.date()
    assert day2_digest.generated_at == day2_now
    assert day2_digest.papers == []

    assert not (tmp_path / "output" / "2026-12-10.html").exists()
    refreshed_day1_html = fetch_live_html(tmp_path, "/digests/2026-12-09")
    assert "2026-12-09 14:00 UTC" in refreshed_day1_html
    assert "2026-12-10 07:00 UTC" not in refreshed_day1_html
    assert 'href="/digests/2026-12-10"' in refreshed_day1_html
    assert 'data-digest-date="2026-12-09"' in refreshed_day1_html
    assert 'aria-current="page"' in refreshed_day1_html
    day2_html = fetch_live_html(tmp_path, "/")
    day2_dated_html = fetch_live_html(tmp_path, "/digests/2026-12-10")
    assert "2026-12-10 07:00 UTC" in day2_dated_html
    assert "2026-12-10" in day2_html
    assert "2026-12-10 07:00 UTC" in day2_html
    assert "no qualifying papers" in day2_html.lower()


def test_cli_dry_run_renders_preview_html_while_leaving_sqlite_ledger_and_historical_digests_unchanged(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Programmable Photonics",
            "intent": "Silicon nitride photonic mesh processors and Kerr microcomb resonators.",
            "keywords": ["photonic mesh", "kerr microcomb"],
        }
    ]

    # 1. Dry run on a brand-new workspace creates preview HTML without creating SQLite or official Digests
    ws_fresh = tmp_path / "fresh_dry_run"
    write_workspace_configs(ws_fresh, topics=topics)
    fresh_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.90001v1",
                title="Fault-Tolerant Silicon Nitride Photonic Mesh",
                authors=["Charles Kao"],
                published="2026-12-08T16:00:00Z",
                summary="Demonstrates self-calibrating programmable photonic mesh interferometers.",
            )
        ]
    )
    fresh_stub = StubModelHarness(scores_by_id={"2612.90001": 9})
    assert (
        run_harness_cli(
            ws_fresh,
            argv=("run", "--dry-run"),
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=fresh_feed)
            ),
            stub_model=fresh_stub,
        )
        == 0
    )
    assert fresh_stub.triage_batches == [["2612.90001"]]
    assert [pid for _, pid in fresh_stub.summarizer_calls] == ["2612.90001"]
    assert not (ws_fresh / "data" / "digests.sqlite3").exists()
    assert not (ws_fresh / "output" / "index.html").exists()
    assert not (ws_fresh / "output" / "2026-12-09.html").exists()

    fresh_preview_path = ws_fresh / "output" / "dry-run.html"
    assert fresh_preview_path.is_file()
    fresh_preview_html = fresh_preview_path.read_text(encoding="utf-8")
    assert "Dry-Run Preview" in fresh_preview_html
    assert "Fault-Tolerant Silicon Nitride Photonic Mesh" in fresh_preview_html

    # 2. Dry run against an existing SQLite ledger & published Digest reads seen history without mutating
    # SQLite or published HTML, even on the same day after max_papers_per_digest is full, and leaves
    # previewed candidates eligible for the next real run.
    ws_live = tmp_path / "live_plus_dry_run"
    write_workspace_configs(
        ws_live,
        settings={"max_papers_per_digest": 1, "min_relevance_score": 7},
        topics=topics,
    )

    day1_time = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    day1_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.91001v1",
                title="Day-One Soliton Kerr Microcomb",
                authors=["Arthur Schawlow"],
                published="2026-12-08T09:00:00Z",
                summary="Stabilizes octave-spanning soliton kerr microcomb sources.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.91002v1",
                title="Day-One Low-Score Fiber Alignment Note",
                authors=["Nicolaas Bloembergen"],
                published="2026-12-08T08:00:00Z",
                summary="Routine alignment fixture note mentioning photonic mesh packaging.",
            ),
        ]
    )
    day2_feed = build_arxiv_atom_feed(
        [
            # Includes Day-One Papers (already seen) plus a brand-new candidate Paper
            arxiv_entry(
                arxiv_id_with_version="2612.91001v1",
                title="Day-One Soliton Kerr Microcomb",
                authors=["Arthur Schawlow"],
                published="2026-12-08T09:00:00Z",
                summary="Stabilizes octave-spanning soliton kerr microcomb sources.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.91002v1",
                title="Day-One Low-Score Fiber Alignment Note",
                authors=["Nicolaas Bloembergen"],
                published="2026-12-08T08:00:00Z",
                summary="Routine alignment fixture note mentioning photonic mesh packaging.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.92001v1",
                title="Cryogenic Kerr Microcomb for Quantum Interconnects",
                authors=["Donna Strickland"],
                published="2026-12-09T09:30:00Z",
                summary="Integrates ultralow-threshold kerr microcomb links at 4 Kelvin.",
            ),
        ]
    )

    live_scores = {
        "2612.91001": 9,
        "2612.91002": 4,
        "2612.92001": 10,
    }
    live_stub = StubModelHarness(scores_by_id=live_scores)

    # Real Day 1 run establishes SQLite seen-Paper markers and historical Digest state
    assert (
        run_harness_cli(
            ws_live,
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=day1_feed)
            ),
            stub_model=live_stub,
            now=day1_time,
        )
        == 0
    )

    sqlite_path = ws_live / "data" / "digests.sqlite3"
    assert not (ws_live / "output" / "2026-12-08.html").exists()
    assert not (ws_live / "output" / "index.html").exists()
    store = SqliteDigestStore(sqlite_path)

    # Same-day full-cap non-dry re-run at 16:00 does NOT advance digests.generated_at past an
    # unevaluated 14:30 Paper, so next day's lookback window still starts at 12:00.
    afternoon_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.91500v1",
                title="Late-Afternoon Unseen Microcomb Breakthrough",
                authors=["Theodor Hansch"],
                published="2026-12-08T14:30:00Z",
                summary="Published after Day-One noon Digest filled its 1-Paper daily cap.",
            )
        ]
    )
    live_scores["2612.91500"] = 9
    assert (
        run_harness_cli(
            ws_live,
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=afternoon_feed)
            ),
            stub_model=live_stub,
            now=datetime(2026, 12, 8, 16, 0, tzinfo=UTC),
        )
        == 0
    )
    assert store.get_latest_digest_timestamp() == day1_time

    sqlite_bytes_before = sqlite_path.read_bytes()
    day1_served_before = fetch_live_html(ws_live, "/digests/2026-12-08")
    home_served_before = fetch_live_html(ws_live, "/")
    seen_before = store.get_seen_identity()
    latest_ts_before = store.get_latest_digest_timestamp()

    # Dry run reads seen history without mutating SQLite or published HTML, and queries from the
    # preserved 12:00 timestamp.
    captured_dry_run_queries: list[str] = []
    dry_run_time = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)

    def record_day2_arxiv(req: httpx.Request) -> httpx.Response:
        captured_dry_run_queries.append(req.url.params["search_query"])
        return httpx.Response(200, text=day2_feed)

    day2_transport = multi_source_transport(arxiv=record_day2_arxiv)
    assert (
        run_harness_cli(
            ws_live,
            argv=("run", "--dry-run"),
            transport=day2_transport,
            stub_model=live_stub,
            now=dry_run_time,
        )
        == 0
    )
    assert "submittedDate:[202612081200 TO 202612091000]" in captured_dry_run_queries[-1]

    # Dry run skipped Day 1's already-seen Papers and triaged + summarized only 2612.92001
    assert live_stub.triage_batches == [["2612.91001", "2612.91002"], ["2612.92001"]]
    assert [pid for _, pid in live_stub.summarizer_calls] == ["2612.91001", "2612.92001"]

    preview_path = ws_live / "output" / "dry-run.html"
    assert preview_path.is_file()
    preview_html = preview_path.read_text(encoding="utf-8")
    assert "Dry-Run Preview" in preview_html
    assert "Cryogenic Kerr Microcomb for Quantum Interconnects" in preview_html
    assert "Day-One Soliton Kerr Microcomb" not in preview_html

    # SQLite file, seen-Paper ledger, historical Digests, and live served HTML remain 100% unchanged
    assert sqlite_path.read_bytes() == sqlite_bytes_before
    assert store.get_seen_identity() == seen_before
    assert store.get_latest_digest_timestamp() == latest_ts_before
    with pytest.raises(KeyError):
        store.load_digest(dry_run_time.date())
    assert fetch_live_html(ws_live, "/digests/2026-12-08") == day1_served_before
    assert fetch_live_html(ws_live, "/") == home_served_before
    live_client = TestClient(
        HarnessRunner(workspace_dir=ws_live, env={}).create_web_app(),
        base_url="http://127.0.0.1:8000",
    )
    assert live_client.get("/digests/2026-12-09").status_code == 404
    assert not (ws_live / "output" / "2026-12-09.html").exists()

    # Subsequent real Day 2 run still sees 2612.92001 as unseen and publishes it officially
    assert (
        run_harness_cli(
            ws_live,
            argv=("run",),
            transport=day2_transport,
            stub_model=live_stub,
            now=dry_run_time,
        )
        == 0
    )
    assert live_stub.triage_batches == [
        ["2612.91001", "2612.91002"],
        ["2612.92001"],
        ["2612.92001"],
    ]
    day2_digest = store.load_digest(dry_run_time.date())
    assert [entry.paper.paper_id for entry in day2_digest.papers] == ["2612.92001"]
    assert "Cryogenic Kerr Microcomb for Quantum Interconnects" in fetch_live_html(
        ws_live, "/digests/2026-12-09"
    )
    assert "Cryogenic Kerr Microcomb for Quantum Interconnects" in fetch_live_html(ws_live, "/")


def test_triage_recovers_from_compound_batch_errors_and_resolves_journal_doi_aliases_for_arxiv_papers(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Biomolecular Structure & Function Prediction",
            "intent": "Deep-learning methods for protein structure and variant effect prediction.",
            "keywords": ["variant effect prediction", "protein language model"],
        },
        {
            "name": "Machine Learning in Biology",
            "intent": "Foundation models and representation learning for biological sequences.",
            "keywords": ["genomic language model"],
        },
    ]
    write_workspace_configs(
        tmp_path,
        topics=topics,
        models_config={
            "active_profile": "alcf-prompted",
            "profiles": {
                "alcf-prompted": {
                    "provider": "openai_compatible",
                    "model": "openai/gpt-oss-120b",
                    "base_url": "https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
                    "structured_output_mode": "prompted",
                    "supports_tools": True,
                    "auth": {"type": "env", "env_var": "OPENAI_API_KEY"},
                }
            },
        },
    )

    openalex_payload = {
        "results": [
            {
                "id": "https://openalex.org/W440010001",
                "doi": "https://doi.org/10.1186/s43042-026-00930-9",
                "title": "Ensemble Variant Effect Prediction in Oncoproteins",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Ayten Dizkirici"}}],
                "abstract_inverted_index": {
                    "Unsupervised": [0],
                    "variant": [1],
                    "effect": [2],
                    "prediction": [3],
                    "ensemble.": [4],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://doi.org/10.1186/s43042-026-00930-9",
                    "source": {"display_name": "Genome Medicine"},
                },
            },
            {
                "id": "https://openalex.org/W440010002",
                "ids": {
                    "doi": "https://doi.org/10.1038/s41467-026-79488-4",
                    "arxiv": "https://arxiv.org/abs/2604.22235",
                },
                "doi": "https://doi.org/10.1038/s41467-026-79488-4",
                "title": "Learning-Augmented Industrial Cable Assembly",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Yunho Kim"}}],
                "abstract_inverted_index": {
                    "Industrial": [0],
                    "robotic": [1],
                    "assembly": [2],
                    "controller.": [3],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://doi.org/10.1038/s41467-026-79488-4",
                    "source": {"display_name": "Nature Communications"},
                },
            },
            {
                "id": "https://openalex.org/W440010003",
                "doi": "https://doi.org/10.1038/s41598-026-83998-y",
                "title": "Protein Language Models for Thermal Adaptation in Glycoside Hydrolases",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Thien-Hoang Ho"}}],
                "abstract_inverted_index": {
                    "ESM2": [0],
                    "protein": [1],
                    "language": [2, 6],
                    "model": [3, 7],
                    "And": [4],
                    "genomic": [5],
                    "embeddings.": [8],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://doi.org/10.1038/s41598-026-83998-y",
                    "source": {"display_name": "Scientific Reports"},
                },
            },
        ]
    }

    def handle_openalex(req: httpx.Request) -> httpx.Response:
        search = req.url.params["search"]
        if "variant effect prediction" in search:
            return httpx.Response(200, json=openalex_payload)
        if "genomic language model" in search:
            return httpx.Response(200, json={"results": [openalex_payload["results"][2]]})
        return httpx.Response(200, json={"results": []})

    triage_attempts = 0
    seen_candidate_payloads: list[list[dict[str, Any]]] = []

    def latest_retry_feedback(messages: list[ModelMessage]) -> str:
        if len(messages) <= 1 or not isinstance(messages[-1], ModelRequest):
            return ""
        chunks: list[str] = []
        for part in messages[-1].parts:
            if isinstance(part, (UserPromptPart, RetryFeedbackPart)) and isinstance(
                part.content, str
            ):
                chunks.append(part.content)
        return "\n".join(chunks)

    def model_resolver(_profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            nonlocal triage_attempts
            prompt_data = json.loads(extract_initial_user_prompt(messages))

            if "candidate_papers" in prompt_data:
                triage_attempts += 1
                if triage_attempts == 1:
                    seen_candidate_payloads.append(prompt_data["candidate_papers"])
                feedback = latest_retry_feedback(messages)

                first_paper_topics = (
                    ["Biomolecular Structure & Function Prediction"]
                    if "doi:10.1186/s43042-026-00930-9" in feedback
                    else [
                        "Biomolecular Structure & Function Prediction",
                        "Machine Learning in Biology",
                    ]
                )
                assessments: list[dict[str, Any]] = [
                    {
                        "paper_id": "doi:10.1186/s43042-026-00930-9",
                        "relevance_score": 9,
                        "matched_topics": first_paper_topics,
                        "rationale": "Directly evaluates variant effect prediction in oncoproteins.",
                    },
                    {
                        # Model echoes the paper's published journal DOI instead of arXiv ID 2604.22235
                        "paper_id": "doi:10.1038/s41467-026-79488-4",
                        "relevance_score": 1,
                        "matched_topics": [],
                        "rationale": "Industrial robotics unrelated to biomolecular prediction.",
                    },
                ]
                if "doi:10.1038/s41598-026-83998-y" in feedback:
                    assessments.append(
                        {
                            "paper_id": "doi:10.1038/s41598-026-83998-y",
                            "relevance_score": 9,
                            "matched_topics": [
                                "Biomolecular Structure & Function Prediction",
                                "Machine Learning in Biology",
                            ],
                            "rationale": "Applies ESM2 embeddings to enzyme thermal adaptation.",
                        }
                    )
                return ModelResponse(parts=[TextPart(content=json.dumps({"assessments": assessments}))])

            if "finalist_papers" in prompt_data:
                rankings = [
                    {
                        "paper_id": item["paper_id"],
                        "rank": idx,
                        "topical_fit": int(item.get("pass1_topical_fit", 9)),
                        "quality_and_novelty": int(item.get("pass1_quality_and_novelty", 9)),
                        "vetoed": False,
                        "rationale": f"Rank #{idx}.",
                    }
                    for idx, item in enumerate(prompt_data["finalist_papers"], start=1)
                ]
                return ModelResponse(parts=[TextPart(content=json.dumps({"rankings": rankings}))])

            paper = prompt_data["paper"]
            synthesis = {
                "brief": {"takeaway": f"Concise synthesis for {paper['title']}."},
                "extended_summary": {
                    "problem_and_motivation": "Addresses biomolecular sequence-to-function gap.",
                    "methodology_and_approach": "Unsupervised protein language model representations.",
                    "key_findings": "Improves variant and thermostability prediction accuracy.",
                    "limitations_and_caveats": "Synthesized from Abstract Only without full text.",
                    "topic_relevance": "Directly matches configured biological prediction Topics.",
                },
            }
            return ModelResponse(parts=[TextPart(content=json.dumps(synthesis))])

        return FunctionModel(respond)

    transport = multi_source_transport(openalex=handle_openalex)
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            model_resolver=model_resolver,
        )
        == 0
    )

    assert triage_attempts == 2
    assert all(
        "doi" not in item and "arxiv_id" not in item
        for item in seen_candidate_payloads[0]
    )

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    digest = store.load_digest(FIXED_NOW.date())
    assert [entry.paper.paper_id for entry in digest.papers] == [
        "doi:10.1038/s41598-026-83998-y",
        "doi:10.1186/s43042-026-00930-9",
    ]

    # Re-running against the same feed recognizes the below-threshold arXiv/DOI Paper (2604.22235)
    # as already triaged and makes zero additional LLM calls.
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            model_resolver=model_resolver,
        )
        == 0
    )
    assert triage_attempts == 2




