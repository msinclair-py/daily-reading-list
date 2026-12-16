from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.models import Model

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from daily_reading_list.config import ModelProfile
from daily_reading_list.digest_store import SqliteDigestStore
from tests.support import (
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    fetch_live_html,
    multi_source_transport,
    run_harness_cli,
    write_workspace_configs,
)


class _ArchiveNavParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_archive_nav = False
        self._nav_depth = 0
        self._current_link_attrs: dict[str, str | None] | None = None
        self._current_link_text: list[str] = []
        self.links: list[tuple[str, str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()
        if tag == "nav" and "field-archive-pills" in classes:
            self._in_archive_nav = True
            self._nav_depth = 1
            return
        if self._in_archive_nav:
            if tag == "nav":
                self._nav_depth += 1
            elif tag == "a":
                self._current_link_attrs = attr_map
                self._current_link_text = []

    def handle_data(self, data: str) -> None:
        if self._current_link_attrs is not None:
            self._current_link_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._in_archive_nav:
            return
        if tag == "a" and self._current_link_attrs is not None:
            href = self._current_link_attrs.get("href") or ""
            label = "".join(self._current_link_text).strip()
            aria_current = self._current_link_attrs.get("aria-current")
            self.links.append((href, label, aria_current))
            self._current_link_attrs = None
            self._current_link_text = []
        elif tag == "nav":
            self._nav_depth -= 1
            if self._nav_depth <= 0:
                self._in_archive_nav = False


def _parse_archive_links(rendered_html: str) -> list[tuple[str, str, str | None]]:
    parser = _ArchiveNavParser()
    parser.feed(rendered_html)
    return parser.links


class _TopicFilterDomParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._current_button_attrs: dict[str, str | None] | None = None
        self._current_button_text: list[str] = []
        self._in_card = False
        self._card_depth = 0
        self._current_card_topics: list[str] | None = None
        self._in_paper_title = False
        self._current_title_parts: list[str] = []
        self._current_card_title = ""
        self._in_script = False
        self._script_parts: list[str] = []
        self.filter_buttons: list[tuple[str, str, str | None]] = []
        self.cards: list[tuple[str, list[str]]] = []
        self.scripts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()
        if (
            tag == "button"
            and "data-topic-filter" in attr_map
            and attr_map.get("data-filter-surface") == "field_grid"
        ):
            self._current_button_attrs = attr_map
            self._current_button_text = []
        elif tag == "article" and "data-paper-card" in attr_map:
            self._in_card = True
            self._card_depth = 1
            raw_topics = attr_map.get("data-topics")
            self._current_card_topics = (
                [str(item) for item in json.loads(raw_topics)]
                if raw_topics is not None
                else None
            )
            self._current_card_title = ""
        elif self._in_card:
            if tag == "article":
                self._card_depth += 1
            elif tag == "h3" and "paper-title" in classes:
                self._in_paper_title = True
                self._current_title_parts = []
        elif tag == "script" and attr_map.get("type") != "application/json":
            self._in_script = True
            self._script_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_button_attrs is not None:
            self._current_button_text.append(data)
        if self._in_paper_title:
            self._current_title_parts.append(data)
        if self._in_script:
            self._script_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "button" and self._current_button_attrs is not None:
            topic_value = self._current_button_attrs.get("data-topic-filter") or ""
            label = " ".join("".join(self._current_button_text).split())
            aria_pressed = self._current_button_attrs.get("aria-pressed")
            self.filter_buttons.append((topic_value, label, aria_pressed))
            self._current_button_attrs = None
            self._current_button_text = []
        elif tag == "h3" and self._in_paper_title:
            self._current_card_title = " ".join("".join(self._current_title_parts).split())
            self._in_paper_title = False
            self._current_title_parts = []
        elif tag == "article" and self._in_card:
            self._card_depth -= 1
            if self._card_depth <= 0:
                self.cards.append(
                    (self._current_card_title, self._current_card_topics or [])
                )
                self._in_card = False
                self._current_card_topics = None
                self._current_card_title = ""
        elif tag == "script" and self._in_script:
            self.scripts.append("".join(self._script_parts))
            self._in_script = False
            self._script_parts = []


def test_successive_daily_runs_preserve_dated_digests_and_link_all_dates_via_offline_archive_nav(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Quantum Error Correction",
            "intent": "Fault-tolerant logical qubit decoding and quantum LDPC codes.",
            "keywords": ["quantum LDPC"],
        }
    ]
    write_workspace_configs(tmp_path, topics=topics)

    day1_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.81001v1",
                title="Day-One Quantum LDPC Lattice Surgery",
                authors=["Niels Bohr"],
                published="2026-12-08T09:00:00Z",
                summary="Demonstrates logical CNOT gates across quantum LDPC code blocks.",
            )
        ]
    )
    day2_empty_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.81002v1",
                title="Below-Threshold Pedagogical Quantum LDPC Note",
                authors=["Paul Dirac"],
                published="2026-12-09T09:00:00Z",
                summary="Undergraduate lecture slides mentioning quantum LDPC notation.",
            )
        ]
    )
    day3_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.81003v1",
                title="Day-Three Single-Shot Quantum LDPC Syndrome Extraction",
                authors=["Emmy Noether"],
                published="2026-12-10T09:00:00Z",
                summary="Proves single-shot fault tolerance for quantum LDPC decoders.",
            )
        ]
    )

    active_feed = {"xml": day1_feed}
    transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(200, text=active_feed["xml"])
    )
    stub_model = StubModelHarness(
        scores_by_id={
            "2612.81001": 9,
            "2612.81002": 4,
            "2612.81003": 10,
        }
    )

    day1_now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    day2_now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    day3_now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

    # Day 1 run
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=day1_now,
        )
        == 0
    )

    # Day 2 run (empty-state Digest)
    active_feed["xml"] = day2_empty_feed
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=day2_now,
        )
        == 0
    )

    # Day 3 run
    active_feed["xml"] = day3_feed
    assert (
        run_harness_cli(
            tmp_path,
            transport=transport,
            stub_model=stub_model,
            now=day3_now,
        )
        == 0
    )

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    assert [p.paper.paper_id for p in store.load_digest(day1_now.date()).papers] == ["2612.81001"]
    assert store.load_digest(day2_now.date()).papers == []
    assert [p.paper.paper_id for p in store.load_digest(day3_now.date()).papers] == ["2612.81003"]

    output_dir = tmp_path / "output"
    for retired_name in ("index.html", "2026-12-08.html", "2026-12-09.html", "2026-12-10.html"):
        assert not (output_dir / retired_name).exists()

    day1_html = fetch_live_html(tmp_path, "/digests/2026-12-08")
    day2_html = fetch_live_html(tmp_path, "/digests/2026-12-09")
    day3_html = fetch_live_html(tmp_path, "/digests/2026-12-10")
    index_html = fetch_live_html(tmp_path, "/")

    for content in (day1_html, day2_html, day3_html, index_html):
        assert "fetch(" not in content
        assert "XMLHttpRequest" not in content

    # Latest entry page serves Day 3 while Day 1 and Day 2 retain their immutable Digest editions
    assert "Day-Three Single-Shot Quantum LDPC Syndrome Extraction" in index_html
    assert "Day-One Quantum LDPC Lattice Surgery" not in index_html
    assert "Day-One Quantum LDPC Lattice Surgery" in day1_html
    assert "Day-Three Single-Shot Quantum LDPC Syndrome Extraction" not in day1_html
    assert "data-empty-shared-digest" in day2_html
    assert "2026-12-09 12:00 UTC" in day2_html
    assert "Day-One Quantum LDPC Lattice Surgery" not in day2_html
    assert "Day-Three Single-Shot Quantum LDPC Syndrome Extraction" in day3_html
    assert "Day-One Quantum LDPC Lattice Surgery" not in day3_html

    # Every live Digest route includes archive navigation across `/` and `/digests/{YYYY-MM-DD}`
    assert _parse_archive_links(index_html) == [
        ("/", "Latest", "page"),
        ("/digests/2026-12-10", "2026-12-10", None),
        ("/digests/2026-12-09", "2026-12-09", None),
        ("/digests/2026-12-08", "2026-12-08", None),
    ]
    assert _parse_archive_links(day1_html) == [
        ("/", "Latest", None),
        ("/digests/2026-12-10", "2026-12-10", None),
        ("/digests/2026-12-09", "2026-12-09", None),
        ("/digests/2026-12-08", "2026-12-08", "page"),
    ]
    assert _parse_archive_links(day2_html) == [
        ("/", "Latest", None),
        ("/digests/2026-12-10", "2026-12-10", None),
        ("/digests/2026-12-09", "2026-12-09", "page"),
        ("/digests/2026-12-08", "2026-12-08", None),
    ]
    assert _parse_archive_links(day3_html) == [
        ("/", "Latest", None),
        ("/digests/2026-12-10", "2026-12-10", "page"),
        ("/digests/2026-12-09", "2026-12-09", None),
        ("/digests/2026-12-08", "2026-12-08", None),
    ]


def test_digest_pages_render_client_side_topic_filter_controls_matching_multi_topic_papers(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Agentic Scientific Workflows",
            "intent": "Staged LLM workflows for hypothesis testing and discovery.",
            "keywords": ["scientific workflow"],
        },
        {
            "name": "Generative Molecular & Materials Design",
            "intent": "Flow matching and diffusion models for molecules and crystals.",
            "keywords": ["flow matching"],
        },
        {
            "name": "Quantum Error Correction",
            "intent": "Fault-tolerant quantum LDPC decoding.",
            "keywords": ["quantum LDPC"],
        },
        {
            "name": "Unused Biophysics",
            "intent": "Single-molecule cryo-EM conformational landscapes.",
            "keywords": ["cryo-EM landscape"],
        },
    ]
    write_workspace_configs(tmp_path, topics=topics)

    cross_topic_title = "Closed-Loop Scientific Workflow for Flow Matching Crystal Synthesis"
    molecular_only_title = "Equivariant Flow Matching for Macrocyclic Peptides"
    quantum_only_title = "Linear-Time Quantum LDPC Decoder Under Circuit Noise"

    def handle_arxiv(req: httpx.Request) -> httpx.Response:
        query = req.url.params["search_query"]
        if "scientific workflow" in query:
            return httpx.Response(
                200,
                text=build_arxiv_atom_feed(
                    [
                        arxiv_entry(
                            arxiv_id_with_version="2612.82001v1",
                            title=cross_topic_title,
                            authors=["Ada Lovelace", "Linus Pauling"],
                            published="2026-12-09T10:00:00Z",
                            summary="Integrates a scientific workflow with flow matching.",
                        )
                    ]
                ),
            )
        if "flow matching" in query:
            return httpx.Response(
                200,
                text=build_arxiv_atom_feed(
                    [
                        arxiv_entry(
                            arxiv_id_with_version="2612.82001v1",
                            title=cross_topic_title,
                            authors=["Ada Lovelace", "Linus Pauling"],
                            published="2026-12-09T10:00:00Z",
                            summary="Integrates a scientific workflow with flow matching.",
                        ),
                        arxiv_entry(
                            arxiv_id_with_version="2612.82002v1",
                            title=molecular_only_title,
                            authors=["Dorothy Hodgkin"],
                            published="2026-12-09T09:00:00Z",
                            summary="Applies flow matching to macrocyclic peptide backbones.",
                        ),
                    ]
                ),
            )
        if "quantum LDPC" in query:
            return httpx.Response(
                200,
                text=build_arxiv_atom_feed(
                    [
                        arxiv_entry(
                            arxiv_id_with_version="2612.82003v1",
                            title=quantum_only_title,
                            authors=["Peter Shor"],
                            published="2026-12-09T08:00:00Z",
                            summary="Proves linear-time quantum LDPC decoding thresholds.",
                        )
                    ]
                ),
            )
        return httpx.Response(200, text=build_arxiv_atom_feed([]))

    stub_model = StubModelHarness(
        scores_by_id={
            "2612.82001": 10,
            "2612.82002": 9,
            "2612.82003": 8,
        },
        matched_topics_by_id={
            "2612.82001": [
                "Agentic Scientific Workflows",
                "Generative Molecular & Materials Design",
            ],
            "2612.82002": ["Generative Molecular & Materials Design"],
            "2612.82003": ["Quantum Error Correction"],
        },
    )

    assert (
        run_harness_cli(
            tmp_path,
            transport=multi_source_transport(arxiv=handle_arxiv),
            stub_model=stub_model,
            now=datetime(2026, 12, 9, 14, 0, tzinfo=UTC),
        )
        == 0
    )

    rendered_html = fetch_live_html(tmp_path, "/")
    dated_html = fetch_live_html(tmp_path, "/digests/2026-12-09")
    assert cross_topic_title in dated_html
    assert "fetch(" not in rendered_html
    assert "XMLHttpRequest" not in rendered_html

    dom = _TopicFilterDomParser()
    dom.feed(rendered_html)

    assert dom.filter_buttons == [
        ("", "All Topics (3)", "true"),
        ("Agentic Scientific Workflows", "Agentic Scientific Workflows (1)", "false"),
        (
            "Generative Molecular & Materials Design",
            "Generative Molecular & Materials Design (2)",
            "false",
        ),
        ("Quantum Error Correction", "Quantum Error Correction (1)", "false"),
    ]
    assert dom.cards == [
        (
            cross_topic_title,
            [
                "Agentic Scientific Workflows",
                "Generative Molecular & Materials Design",
            ],
        ),
        (molecular_only_title, ["Generative Molecular & Materials Design"]),
        (quantum_only_title, ["Quantum Error Correction"]),
    ]

    assert len(dom.scripts) == 1
    script_text = dom.scripts[0]
    assert "data-topic-filter" in script_text
    assert "data-topics-lower" in script_text
    assert "JSON.parse" in script_text
    assert ".hidden" in script_text
    assert "aria-pressed" in script_text


def test_live_web_reader_serves_latest_and_archived_digests_exclusively_from_sqlite_with_zero_network_or_llm(
    tmp_path: Path,
) -> None:
    def fail_http(request: httpx.Request) -> httpx.Response:
        msg = f"Unexpected HTTP call during live reader serving: {request.url}"
        raise AssertionError(msg)

    def fail_model(profile: ModelProfile, _api_key: str) -> Model:
        msg = f"Unexpected LLM model resolution during live reader serving: {profile.model}"
        raise AssertionError(msg)

    def fail_alcf(service: str) -> str:
        msg = f"Unexpected ALCF token resolution during live reader serving: {service}"
        raise AssertionError(msg)

    # Retired `render` CLI subcommand is rejected cleanly while fresh workspace serves read-only pending state
    ws_empty = tmp_path / "empty_web_reader"
    ws_empty.mkdir()
    empty_runner = HarnessRunner(
        workspace_dir=ws_empty,
        env={},
        http_transport=httpx.MockTransport(fail_http),
        model_resolver=fail_model,
        alcf_token_resolver=fail_alcf,
    )
    with pytest.raises(SystemExit) as retired_exc:
        main(("render",), runner=empty_runner)
    assert retired_exc.value.code == 2

    empty_home_html = fetch_live_html(ws_empty, "/", runner=empty_runner)
    assert "data-pending-initial-digest" in empty_home_html
    assert not (ws_empty / "data" / "digests.sqlite3").exists()
    assert not (ws_empty / "output" / "index.html").exists()

    # Multi-day workspace populated via normal runs, then served offline strictly from SQLite
    ws = tmp_path / "persisted_web_reader"
    topics: list[dict[str, Any]] = [
        {
            "name": "Agentic Scientific Workflows",
            "intent": "Staged LLM workflows for hypothesis testing.",
            "keywords": ["scientific workflow"],
        },
        {
            "name": "Generative Molecular Design",
            "intent": "Flow matching for molecular generation.",
            "keywords": ["flow matching"],
        },
    ]
    write_workspace_configs(ws, topics=topics)

    day1_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.83001v1",
                title="Day-One Autonomous Scientific Workflow",
                authors=["Ada Lovelace"],
                published="2026-12-08T09:00:00Z",
                summary="Introduces a deterministic scientific workflow harness.",
            )
        ]
    )
    day2_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.83002v1",
                title="Day-Two Scientific Workflow for Flow Matching Ligands",
                authors=["Grace Hopper", "Linus Pauling"],
                published="2026-12-10T09:00:00Z",
                summary="Combines scientific workflow planning with flow matching.",
            )
        ]
    )

    active_xml = {"feed": day1_xml}
    stub_model = StubModelHarness(
        scores_by_id={"2612.83001": 9, "2612.83002": 10},
        matched_topics_by_id={
            "2612.83001": ["Agentic Scientific Workflows"],
            "2612.83002": ["Agentic Scientific Workflows", "Generative Molecular Design"],
        },
    )
    ingest_transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(200, text=active_xml["feed"])
    )

    assert (
        run_harness_cli(
            ws,
            transport=ingest_transport,
            stub_model=stub_model,
            now=datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
        )
        == 0
    )
    active_xml["feed"] = day2_xml
    assert (
        run_harness_cli(
            ws,
            transport=ingest_transport,
            stub_model=stub_model,
            now=datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        )
        == 0
    )

    sqlite_path = ws / "data" / "digests.sqlite3"
    expected_index = fetch_live_html(ws, "/")
    expected_day1 = fetch_live_html(ws, "/digests/2026-12-08")
    expected_day2 = fetch_live_html(ws, "/digests/2026-12-10")

    # Remove JSON configs so live ASGI reader relies strictly on SQLite with zero LLM/HTTP calls
    (ws / "topics.json").unlink()
    (ws / "models.json").unlink()
    sqlite_bytes_before = sqlite_path.read_bytes()

    offline_runner = HarnessRunner(
        workspace_dir=ws,
        env={},
        http_transport=httpx.MockTransport(fail_http),
        model_resolver=fail_model,
        alcf_token_resolver=fail_alcf,
    )
    offline_client = TestClient(
        offline_runner.create_web_app(),
        base_url="http://127.0.0.1:8000",
    )

    assert fetch_live_html(ws, "/", client=offline_client) == expected_index
    assert fetch_live_html(ws, "/digests/2026-12-10", client=offline_client) == expected_day2
    assert fetch_live_html(ws, "/digests/2026-12-08", client=offline_client) == expected_day1
    assert sqlite_path.read_bytes() == sqlite_bytes_before

    # Operational failures on an existing SQLite database must raise rather than silently serving empty states
    if os.geteuid() != 0:
        sqlite_path.chmod(0)
        try:
            with pytest.raises(sqlite3.OperationalError):
                offline_client.get("/")
        finally:
            sqlite_path.chmod(0o644)

    with sqlite3.connect(sqlite_path) as conn:
        conn.execute("DROP TABLE digest_papers")
    with pytest.raises(sqlite3.OperationalError):
        offline_client.get("/")



