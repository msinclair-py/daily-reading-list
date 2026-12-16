from __future__ import annotations

import json
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from daily_reading_list import HarnessRunner
from daily_reading_list.cli import main
from tests.support import (
    StubModelHarness,
    arxiv_entry,
    build_arxiv_atom_feed,
    multi_source_transport,
    write_workspace_configs,
)


class _FlipCardDomInspector(HTMLParser):
    """Inspects server-rendered desert flip-card faces, archive links, and Topic filter controls."""

    def __init__(self) -> None:
        super().__init__()
        self.body_layout: str | None = None
        self.inspector_initially_hidden = False
        self.drawer_initially_hidden = False
        self.archive_links: list[tuple[str, str, str | None]] = []
        self.topic_buttons: list[tuple[str, str]] = []
        self.cards: list[dict[str, Any]] = []
        self.front_has_feedback_button = False
        self.any_feedback_button = False
        self.styles: list[str] = []
        self.scripts: list[str] = []

        self._in_style = False
        self._style_parts: list[str] = []
        self._in_script = False
        self._script_parts: list[str] = []

        self._in_archive_nav = False
        self._archive_nav_depth = 0
        self._archive_link_attrs: dict[str, str | None] | None = None
        self._archive_link_text: list[str] = []

        self._topic_btn_attrs: dict[str, str | None] | None = None
        self._topic_btn_text: list[str] = []

        self._current_card: dict[str, Any] | None = None
        self._card_depth = 0
        self._active_face: str | None = None
        self._face_depth = 0
        self._capture_field: str | None = None
        self._capture_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if tag == "body" and "data-layout" in attr_map:
            self.body_layout = attr_map.get("data-layout")
        elif tag == "style":
            self._in_style = True
            self._style_parts = []
        elif tag == "script":
            self._in_script = True
            self._script_parts = []

        if "data-extended-inspector" in attr_map:
            self.inspector_initially_hidden = "hidden" in attr_map
        if "data-extended-drawer" in attr_map:
            self.drawer_initially_hidden = "hidden" in attr_map

        if tag == "nav" and "data-archive-nav" in attr_map and not self._in_archive_nav:
            self._in_archive_nav = True
            self._archive_nav_depth = 1
        elif self._in_archive_nav:
            if tag == "nav":
                self._archive_nav_depth += 1
            elif tag == "a":
                self._archive_link_attrs = attr_map
                self._archive_link_text = []

        if (
            tag == "button"
            and "data-topic-filter" in attr_map
            and attr_map.get("data-filter-surface") == "workbench"
        ):
            self._topic_btn_attrs = attr_map
            self._topic_btn_text = []

        if tag == "button" and attr_map.get("data-action") == "feedback":
            self.any_feedback_button = True
            if self._active_face == "front":
                self.front_has_feedback_button = True

        if tag == "article" and "data-paper-card" in attr_map:
            raw_topics = attr_map.get("data-topics") or "[]"
            self._current_card = {
                "paper_id": attr_map.get("data-paper-id"),
                "scope": attr_map.get("data-digest-scope"),
                "topics": json.loads(raw_topics),
                "front_tabindex": None,
                "back_tabindex": None,
                "title": "",
                "short_authors": "",
                "brief": "",
                "front_pills": [],
                "links": [],
                "has_copy_brief": False,
                "has_unflip_front": False,
                "has_open_extended": False,
            }
            self._card_depth = 1
            return

        if self._current_card is not None:
            if tag == "article":
                self._card_depth += 1
            if "flip-face-front" in classes:
                self._active_face = "front"
                self._face_depth = 1
                self._current_card["front_tabindex"] = attr_map.get("tabindex")
            elif "flip-face-back" in classes:
                self._active_face = "back"
                self._face_depth = 1
                self._current_card["back_tabindex"] = attr_map.get("tabindex")
            elif self._active_face is not None and tag == "div":
                self._face_depth += 1

            if "paper-title" in classes:
                self._capture_field = "title"
                self._capture_parts = []
            elif "paper-authors-short" in classes:
                self._capture_field = "short_authors"
                self._capture_parts = []
            elif "brief-takeaway" in classes:
                self._capture_field = "brief"
                self._capture_parts = []
            elif "topic-pill" in classes and self._active_face == "front":
                self._capture_field = "front_pill"
                self._capture_parts = []

            if tag == "button":
                action = attr_map.get("data-action")
                if action == "copy-brief":
                    self._current_card["has_copy_brief"] = True
                elif action == "unflip":
                    self._current_card["has_unflip_front"] = True
                elif action == "open-ext":
                    self._current_card["has_open_extended"] = True
            elif tag == "a" and attr_map.get("href"):
                self._current_card["links"].append(attr_map["href"])

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_parts.append(data)
        if self._in_script:
            self._script_parts.append(data)
        if self._archive_link_attrs is not None:
            self._archive_link_text.append(data)
        if self._topic_btn_attrs is not None:
            self._topic_btn_text.append(data)
        if self._capture_field is not None:
            self._capture_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "style" and self._in_style:
            self.styles.append("".join(self._style_parts))
            self._in_style = False
        elif tag == "script" and self._in_script:
            self.scripts.append("".join(self._script_parts))
            self._in_script = False

        if self._in_archive_nav:
            if tag == "a" and self._archive_link_attrs is not None:
                href = self._archive_link_attrs.get("href") or ""
                text = " ".join("".join(self._archive_link_text).split())
                aria_curr = self._archive_link_attrs.get("aria-current")
                self.archive_links.append((href, text, aria_curr))
                self._archive_link_attrs = None
            elif tag == "nav":
                self._archive_nav_depth -= 1
                if self._archive_nav_depth <= 0:
                    self._in_archive_nav = False

        if tag == "button" and self._topic_btn_attrs is not None:
            topic_val = self._topic_btn_attrs.get("data-topic-filter") or ""
            label = " ".join("".join(self._topic_btn_text).split())
            self.topic_buttons.append((topic_val, label))
            self._topic_btn_attrs = None

        if self._capture_field is not None and tag in {"h2", "h3", "p", "span"}:
            captured = " ".join("".join(self._capture_parts).split())
            if self._current_card is not None:
                if self._capture_field == "front_pill":
                    self._current_card["front_pills"].append(captured)
                else:
                    self._current_card[self._capture_field] = captured
            self._capture_field = None
            self._capture_parts = []

        if self._current_card is not None:
            if self._active_face is not None and tag == "div":
                self._face_depth -= 1
                if self._face_depth <= 0:
                    self._active_face = None
            elif tag == "article":
                self._card_depth -= 1
                if self._card_depth <= 0:
                    self.cards.append(self._current_card)
                    self._current_card = None


def test_live_reader_routes_redirects_pdf_serving_and_desert_flip_card_dual_layouts(
    tmp_path: Path,
) -> None:
    topics = [
        {
            "name": "Membrane Molecular Dynamics",
            "intent": "Enhanced sampling and asymmetric bilayer permeation simulations.",
            "keywords": ["lipid bilayer"],
        },
        {
            "name": "Allosteric Kinase Design",
            "intent": "Cryptic pocket discovery and covalent-reversible kinase inhibitors.",
            "keywords": ["cryptic pocket"],
        },
        {
            "name": "Unmatched Cryo-ET Topic",
            "intent": "In-situ subtomogram averaging of ciliary doublets.",
            "keywords": ["ciliary doublet"],
        },
    ]
    write_workspace_configs(tmp_path, topics=topics)

    day1_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.31001v1",
                title="Path-Adaptive Metadynamics Across Asymmetric Lipid Bilayers",
                authors=["Elena Rostova", "Haruto Sato", "Camille Laurent"],
                published="2026-12-14T10:00:00Z",
                summary="Models cyclic peptide permeation across lipid bilayer leaflets.",
            )
        ]
    )
    day2_empty_xml = build_arxiv_atom_feed([])
    day3_xml = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.31003v1",
                title="Boltzmann Diffusion Ensembles for Lipid Bilayer Cryptic Pockets",
                authors=["Marcus Lindqvist", "Ananya Subramanian", "Julian Meyer"],
                published="2026-12-16T09:00:00Z",
                summary="Couples lipid bilayer allostery with cryptic pocket ensembles.",
            )
        ]
    )

    state: dict[str, Any] = {
        "xml": day1_xml,
        "now": datetime(2026, 12, 14, 12, 0, tzinfo=UTC),
    }

    def handle_arxiv(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=state["xml"])

    stub_model = StubModelHarness(
        scores_by_id={"2612.31001": 9, "2612.31003": 10},
        matched_topics_by_id={
            "2612.31001": ["Membrane Molecular Dynamics"],
            "2612.31003": ["Membrane Molecular Dynamics", "Allosteric Kinase Design"],
        },
    )
    runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={"OPENAI_API_KEY": "sk-test"},
        http_transport=multi_source_transport(arxiv=handle_arxiv),
        model_resolver=stub_model.resolve,
        clock=lambda: state["now"],
    )
    client = TestClient(runner.create_web_app())

    # 1. Production OpenAPI documentation routes are disabled
    for doc_path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(doc_path).status_code == 404

    # 2. Cold-start workspace (0 rows in digests): GET / returns 200 pending empty state
    #    with Workbench rail + Field Grid login links and zero CLI commands leaked publicly;
    #    GET /digests/YYYY-MM-DD returns 404 linking back to /
    cold_home = client.get("/", follow_redirects=False)
    assert cold_home.status_code == 200
    assert "pending" in cold_home.text.lower() or "no digest" in cold_home.text.lower()
    assert 'class="rail-action-btn" href="/login"' in cold_home.text
    assert 'class="field-pill-link" href="/login"' in cold_home.text
    assert "daily-reading-list run" not in cold_home.text

    cold_dated = client.get("/digests/2026-12-14")
    assert cold_dated.status_code == 404
    assert 'href="/"' in cold_dated.text

    # 3. Legacy static .html URLs return 301 Moved Permanently
    r_index = client.get("/index.html", follow_redirects=False)
    assert r_index.status_code == 301
    assert r_index.headers["location"] == "/"

    r_root_dated = client.get("/2026-12-14.html", follow_redirects=False)
    assert r_root_dated.status_code == 301
    assert r_root_dated.headers["location"] == "/digests/2026-12-14"

    r_sub_dated = client.get("/digests/2026-12-14.html", follow_redirects=False)
    assert r_sub_dated.status_code == 301
    assert r_sub_dated.headers["location"] == "/digests/2026-12-14"

    assert client.get("/not-a-date.html", follow_redirects=False).status_code == 404
    assert client.get("/digests/not-a-date", follow_redirects=False).status_code == 404
    assert client.get("/digests/2026-02-30", follow_redirects=False).status_code == 404

    # 4. Run 3 consecutive days (Day 1 with 1 Paper, Day 2 quiet 0-Paper day, Day 3 with 1 Paper + cached PDF)
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    (tmp_path / "output" / "index.html").write_text("stale static", encoding="utf-8")
    (tmp_path / "output" / "2026-12-13.html").write_text("stale dated", encoding="utf-8")

    assert main(("run",), runner=runner) == 0
    assert not (tmp_path / "output" / "index.html").exists()
    assert not (tmp_path / "output" / "2026-12-13.html").exists()
    assert not (tmp_path / "output" / "2026-12-14.html").exists()

    state["xml"] = day2_empty_xml
    state["now"] = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    assert main(("run",), runner=runner) == 0

    pdfs_dir = tmp_path / "output" / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    cached_pdf_bytes = b"%PDF-1.4\n%cached-2612.31003\n"
    (pdfs_dir / "2612.31003.pdf").write_bytes(cached_pdf_bytes)
    (pdfs_dir / ".hidden.pdf").write_bytes(b"%PDF-1.4\nsecret")

    state["xml"] = day3_xml
    state["now"] = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    assert main(("run",), runner=runner) == 0

    # 5. /pdfs/* serves cached PDFs directly (both GET and HEAD) and blocks dotfiles / missing files
    pdf_resp = client.get("/pdfs/2612.31003.pdf")
    assert pdf_resp.status_code == 200
    assert "application/pdf" in pdf_resp.headers["content-type"]
    assert pdf_resp.content == cached_pdf_bytes
    pdf_head = client.head("/pdfs/2612.31003.pdf")
    assert pdf_head.status_code == 200
    assert "application/pdf" in pdf_head.headers["content-type"]
    assert client.get("/pdfs/.hidden.pdf").status_code == 404
    assert client.head("/pdfs/.hidden.pdf").status_code == 404
    assert client.get("/pdfs/missing.pdf").status_code == 404

    # 6. GET / renders latest edition (2026-12-16) in-place with desert flip-card DOM/CSS/JS invariants
    home_resp = client.get("/", follow_redirects=False)
    assert home_resp.status_code == 200
    dom = _FlipCardDomInspector()
    dom.feed(home_resp.text)

    assert dom.body_layout == "workbench"
    assert 'class="rail-action-btn" href="/login"' in home_resp.text
    assert dom.inspector_initially_hidden is True
    assert dom.drawer_initially_hidden is True
    assert dom.any_feedback_button is False
    assert dom.front_has_feedback_button is False

    # Prototype 3D Grid flip CSS primitive and desert palette tokens are present
    all_css = "\n".join(dom.styles)
    assert ".flip-scene" in all_css
    assert "grid-area: 1 / 1" in all_css
    assert "rotateY(180deg)" in all_css
    assert "prefers-reduced-motion: reduce" in all_css
    assert "#281F1A" in all_css
    assert "#F4EDE1" in all_css
    assert "Iowan Old Style" in all_css

    # Archive links point to live routes (/ and /digests/{YYYY-MM-DD})
    archive_hrefs = [href for href, _, _ in dom.archive_links]
    assert "/" in archive_hrefs
    assert "/digests/2026-12-16" in archive_hrefs
    assert "/digests/2026-12-15" in archive_hrefs
    assert "/digests/2026-12-14" in archive_hrefs

    # Edition-driven Topic filter controls omit unrepresented "Unmatched Cryo-ET Topic"
    assert dom.topic_buttons == [
        ("", "All Topics 1"),
        ("Membrane Molecular Dynamics", "Membrane Molecular Dynamics 1"),
        ("Allosteric Kinase Design", "Allosteric Kinase Design 1"),
    ]

    assert len(dom.cards) == 1
    card = dom.cards[0]
    assert card["paper_id"] == "2612.31003"
    assert card["scope"] == "shared"
    assert card["front_tabindex"] == "0"
    assert card["back_tabindex"] == "-1"
    assert card["title"] == "Boltzmann Diffusion Ensembles for Lipid Bilayer Cryptic Pockets"
    assert card["short_authors"] == "Marcus Lindqvist et al."
    assert card["front_pills"] == ["Membrane Molecular Dynamics", "Allosteric Kinase Design"]
    assert "Takeaway hook for Boltzmann Diffusion Ensembles" in card["brief"]
    assert card["has_copy_brief"] is True
    assert card["has_unflip_front"] is True
    assert card["has_open_extended"] is True
    assert "https://arxiv.org/abs/2612.31003" in card["links"]
    assert "https://arxiv.org/pdf/2612.31003" in card["links"]
    assert "/pdfs/2612.31003.pdf" in card["links"]

    # All 5 Extended Summary sections and full author list are rendered in the page payload
    assert "Marcus Lindqvist, Ananya Subramanian, Julian Meyer" in home_resp.text
    assert "Problem &amp; Motivation" in home_resp.text
    assert "Methodology &amp; Approach" in home_resp.text
    assert "Key Findings" in home_resp.text
    assert "Limitations &amp; Caveats" in home_resp.text
    assert "Relevance to Membrane Molecular Dynamics, Allosteric Kinase Design" in home_resp.text

    # Client-side JS supports Enter/Space card flips, Escape close, Copy Brief, and layout switching
    all_js = "\n".join(dom.scripts)
    assert "localStorage" in all_js
    assert "Escape" in all_js
    assert "stopPropagation" in all_js

    # 7. Immutable dated archive permalinks serve Day 1, quiet Day 2 (0 Papers), and latest Day 3 directly
    day1_resp = client.get("/digests/2026-12-14", follow_redirects=False)
    assert day1_resp.status_code == 200
    assert "Path-Adaptive Metadynamics Across Asymmetric Lipid Bilayers" in day1_resp.text
    assert "Boltzmann Diffusion Ensembles" not in day1_resp.text

    day2_resp = client.get("/digests/2026-12-15", follow_redirects=False)
    assert day2_resp.status_code == 200
    assert "no qualifying papers" in day2_resp.text.lower()

    day3_permalink = client.get("/digests/2026-12-16", follow_redirects=False)
    assert day3_permalink.status_code == 200
    assert "Boltzmann Diffusion Ensembles for Lipid Bilayer Cryptic Pockets" in day3_permalink.text
