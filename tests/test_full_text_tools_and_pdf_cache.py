from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from fastapi.testclient import TestClient
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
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


def _uniform_triage_response(
    prompt_data: Mapping[str, Any],
    *,
    output_tool_name: str,
    low_score_ids: frozenset[str] = frozenset(),
) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart(
                tool_name=output_tool_name,
                args={
                    "assessments": [
                        {
                            "paper_id": item["paper_id"],
                            "relevance_score": 3 if item["paper_id"] in low_score_ids else 9,
                            "matched_topics": list(item["candidate_topics"]),
                            "rationale": "Evaluated against Topic intent.",
                        }
                        for item in prompt_data["candidate_papers"]
                    ]
                },
            )
        ]
    )


def test_tier1_resolves_arxiv_semantic_html_and_europe_pmc_jats_xml_with_full_text_badges_and_caveats(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Structural & Generative Biology",
            "intent": "Equivariant generative modeling and cryo-EM refinement of biomolecular complexes.",
            "keywords": ["equivariant scaffold", "cryo-EM refinement"],
        }
    ]
    write_workspace_configs(tmp_path, topics=topics)

    arxiv_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.88001v1",
                title="Equivariant Scaffold Transport in Torsion Space",
                authors=["Ada Lovelace", "Dorothy Hodgkin"],
                published="2026-12-09T09:00:00Z",
                summary="Abstract-only overview of torsion-space equivariant scaffold transport.",
            )
        ]
    )

    arxiv_html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="stylesheet" href="ar5iv.css">
  <title>Equivariant Scaffold Transport in Torsion Space</title>
</head>
<body>
  <article class="ltx_document">
    <h1 class="ltx_title ltx_title_document">Equivariant Scaffold Transport in Torsion Space</h1>
    <div class="ltx_authors">Ada Lovelace<br>Dorothy Hodgkin<img src="orcid.png" alt="orcid"></div>
    <div class="ltx_abstract">
      <h6 class="ltx_title ltx_title_abstract">Abstract</h6>
      <p class="ltx_p">Abstract-only overview of torsion-space equivariant scaffold transport.</p>
    </div>
    <section id="S1" class="ltx_section">
      <h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">1 </span>Introduction</h2>
      <div class="ltx_para"><p class="ltx_p">Backbone generation suffers from coordinate drift across multi-chain complexes.</p></div>
    </section>
    <section id="S2" class="ltx_section">
      <h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">2 </span>Methodology</h2>
      <section id="S2.SS1" class="ltx_subsection">
        <h3 class="ltx_title ltx_title_subsection">2.1 Geodesic Torsion Coupling</h3>
        <div class="ltx_para"><p class="ltx_p">Uses a 12-layer SO(3) parallel-transport integrator with step schedule beta=0.035.</p></div>
      </section>
    </section>
    <section id="S3" class="ltx_section">
      <h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">3 </span>Experimental Results</h2>
      <div class="ltx_para"><p class="ltx_p">Achieves scTM 0.89 on 400-residue heterodimers and Benchmarking Caveat: untested on membrane pores.</p></div>
    </section>
    <section id="S4" class="ltx_section">
      <h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">4 </span>Summary</h2>
      <div class="ltx_para"><p class="ltx_p">Concluding summary: torsion transport unifies multi-chain protein scaffolds.</p></div>
      <section id="S4.SS1" class="ltx_subsection">
        <h3 class="ltx_title ltx_title_subsection">Acknowledgments</h3>
        <div class="ltx_para"><p class="ltx_p">First subsection acknowledgment paragraph ACK-NOISE.</p></div>
        <div class="ltx_para"><p class="ltx_p">Second subsection acknowledgment paragraph ACK-NOISE-2.</p></div>
      </section>
    </section>
    <section id="S5" class="ltx_section">
      <h2 class="ltx_title ltx_title_section">Acknowledgments</h2>
      <div class="ltx_para"><p class="ltx_p">Supported by DOE Award DE-SC0099999-ACK-NOISE.</p></div>
    </section>
    <section id="bib" class="ltx_bibliography">
      <h2 class="ltx_title ltx_title_bibliography">References</h2>
      <ul class="ltx_biblist">
        <li class="ltx_bibitem">[1] Trailing Citation Noise Alpha (2024).</li>
      </ul>
    </section>
  </article>
</body>
</html>
"""

    epmc_search_payload = {
        "hitCount": 1,
        "resultList": {
            "result": [
                {
                    "id": "39988001",
                    "source": "MED",
                    "pmid": "39988001",
                    "pmcid": "PMC11888001",
                    "doi": "10.7554/eLife.88001",
                    "title": "Joint Cryo-EM Refinement of Dynamic Ribosomal States",
                    "firstPublicationDate": "2026-12-09",
                    "authorList": {
                        "author": [
                            {"firstName": "Joachim", "lastName": "Frank"},
                            {"firstName": "Richard", "lastName": "Henderson"},
                        ]
                    },
                    "journalTitle": "eLife",
                    "abstractText": "Brief abstract mentioning cryo-EM refinement of ribosomes.",
                    "isOpenAccess": "Y",
                    "inEPMC": "Y",
                }
            ]
        },
    }

    epmc_jats_xml = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article">
  <front>
    <article-meta>
      <title-group>
        <article-title>Joint Cryo-EM Refinement of Dynamic Ribosomal States</article-title>
      </title-group>
      <abstract><p>Brief abstract mentioning cryo-EM refinement of ribosomes.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1" sec-type="intro">
      <label>1.</label>
      <title>Introduction</title>
      <p>Conformational heterogeneity blurs high-resolution side-chain density maps.</p>
    </sec>
    <sec id="s2" sec-type="methods">
      <label>2.</label>
      <title>Materials and Methods</title>
      <sec id="s2a">
        <title>Variational CTF Manifold</title>
        <p>Optimizes a 6D latent deformation field at 1.9 Angstrom Nyquist resolution.</p>
      </sec>
    </sec>
    <sec id="s3" sec-type="results">
      <label>3.</label>
      <title>Results and Limitations</title>
      <p>Improves local FSC resolution by 0.42 Angstrom; breaks down below 35 kDa particle mass.</p>
    </sec>
  </body>
  <back>
    <ack>
      <title>Acknowledgments</title>
      <p>Funded by NIH Grant R01-EPMC-ACK-NOISE.</p>
    </ack>
    <ref-list>
      <title>References</title>
      <ref id="B1"><mixed-citation>Trailing JATS Reference Noise Beta (2023).</mixed-citation></ref>
    </ref-list>
  </back>
</article>
"""

    pdf_downloads_attempted: list[str] = []

    def handle_tier1_extra(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://arxiv.org/html/2612.88001":
            return httpx.Response(200, text=arxiv_html, headers={"content-type": "text/html"})
        if url == "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11888001/fullTextXML":
            return httpx.Response(
                200,
                text=epmc_jats_xml,
                headers={"content-type": "application/xml"},
            )
        if "/pdf/" in url or url.endswith(".pdf"):
            pdf_downloads_attempted.append(url)
            return httpx.Response(500, text="Tier 1 should have succeeded without PDF fallback")
        return httpx.Response(404)

    observed_summarizer_prompts: dict[str, dict[str, Any]] = {}

    def model_resolver(_profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                return _uniform_triage_response(prompt_data, output_tool_name=output_tool.name)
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
            observed_summarizer_prompts[paper["paper_id"]] = prompt_data
            sections = prompt_data.get("full_text_sections", [])
            combined_sections_text = " ".join(s["content"] for s in sections)
            payload = {
                "brief": {
                    "takeaway": f"Full-text synthesis of {paper['title']} across {len(sections)} sections."
                },
                "extended_summary": {
                    "problem_and_motivation": sections[0]["content"] if sections else "Missing",
                    "methodology_and_approach": sections[1]["content"] if len(sections) > 1 else "Missing",
                    "key_findings": combined_sections_text,
                    "limitations_and_caveats": (
                        "Untested on membrane pores."
                        if paper["paper_id"] == "2612.88001"
                        else "Breaks down below 35 kDa particle mass."
                    ),
                    "topic_relevance": "Directly advances Structural & Generative Biology.",
                },
            }
            return ModelResponse(
                parts=[ToolCallPart(tool_name=output_tool.name, args=payload)]
            )

        return FunctionModel(respond)

    assert (
        run_harness_cli(
            tmp_path,
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=arxiv_feed),
                europe_pmc=lambda _req: httpx.Response(200, json=epmc_search_payload),
                extra=handle_tier1_extra,
            ),
            model_resolver=model_resolver,
        )
        == 0
    )

    assert pdf_downloads_attempted == []
    assert not list((tmp_path / "data").rglob("*.pdf"))
    assert len(observed_summarizer_prompts["2612.88001"]["full_text_sections"]) == 4
    assert "Concluding summary: torsion transport unifies multi-chain protein scaffolds." in json.dumps(
        observed_summarizer_prompts["2612.88001"]["full_text_sections"]
    )

    # Trailing Acknowledgments and References were stripped from both Tier-1 payloads
    for pid in ("2612.88001", "doi:10.7554/elife.88001"):
        prompt_payload = observed_summarizer_prompts[pid]
        assert prompt_payload["synthesis_basis"] == "Full Text"
        serialized_sections = json.dumps(prompt_payload["full_text_sections"])
        assert "ACK-NOISE" not in serialized_sections
        assert "Citation Noise Alpha" not in serialized_sections
        assert "Reference Noise Beta" not in serialized_sections

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    digest = store.load_digest(FIXED_NOW.date())
    by_id = {entry.paper.paper_id: entry for entry in digest.papers}
    assert by_id["2612.88001"].synthesis_basis == "Full Text"
    assert by_id["doi:10.7554/elife.88001"].synthesis_basis == "Full Text"

    rendered_html = fetch_live_html(tmp_path)
    arxiv_card = extract_brief_card_html(
        rendered_html, "Equivariant Scaffold Transport in Torsion Space"
    )
    assert '<span class="basis-pill">Full Text</span>' in arxiv_card
    assert "Abstract Only" not in arxiv_card
    assert "full text was not inspected" not in arxiv_card.lower()
    assert "beta=0.035" in arxiv_card
    assert "Untested on membrane pores." in arxiv_card
    assert 'href="https://arxiv.org/abs/2612.88001"' in arxiv_card
    assert 'href="https://arxiv.org/pdf/2612.88001"' in arxiv_card
    assert "Cached Local PDF" not in arxiv_card

    epmc_card = extract_brief_card_html(
        rendered_html, "Joint Cryo-EM Refinement of Dynamic Ribosomal States"
    )
    assert '<span class="basis-pill">Full Text</span>' in epmc_card
    assert "Abstract Only" not in epmc_card
    assert "full text was not inspected" not in epmc_card.lower()
    assert "1.9 Angstrom Nyquist resolution" in epmc_card
    assert "Breaks down below 35 kDa particle mass." in epmc_card
    assert "Cached Local PDF" not in epmc_card


def _build_scientific_pdf_bytes(
    *,
    title: str,
    abstract_text: str,
    sections: list[tuple[str, list[str]]],
    acknowledgments: str | None = None,
    references: list[str] | None = None,
) -> bytes:
    pdf_lib: Any = pymupdf
    doc = pdf_lib.open()
    page = doc.new_page(width=612, height=792)
    y = 56.0

    def _write_block(text: str, *, fontsize: float = 11.0, gap_after: float = 10.0) -> None:
        nonlocal page, y
        # Estimate wrapped lines at ~80 chars per line
        words = text.split()
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join([*current, word])
            if len(candidate) > 78 and current:
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))

        line_height = fontsize * 1.35
        needed = len(lines) * line_height + gap_after
        if y + needed > 740.0:
            page = doc.new_page(width=612, height=792)
            y = 56.0
        for line in lines:
            page.insert_text((56.0, y), line, fontsize=fontsize)
            y += line_height
        y += gap_after

    _write_block(title, fontsize=16.0, gap_after=12.0)
    _write_block("Abstract", fontsize=13.0, gap_after=4.0)
    _write_block(abstract_text, fontsize=10.5, gap_after=14.0)

    for heading, paragraphs in sections:
        _write_block(heading, fontsize=13.5, gap_after=5.0)
        for para in paragraphs:
            _write_block(para, fontsize=11.0, gap_after=9.0)

    if acknowledgments:
        _write_block("Acknowledgments", fontsize=13.5, gap_after=5.0)
        _write_block(acknowledgments, fontsize=10.5, gap_after=10.0)

    if references:
        _write_block("References", fontsize=13.5, gap_after=5.0)
        for ref in references:
            _write_block(ref, fontsize=10.0, gap_after=5.0)

    pdf_bytes = bytes(doc.tobytes())
    doc.close()
    return pdf_bytes


def test_tier2_extracts_real_pymupdf_sections_without_backmatter_and_tier3_degrades_cleanly_on_paywalls_and_gates(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Quantum & Solid-State Materials",
            "intent": "Topological superconductors, lattice transport, and catalytic surfaces.",
            "keywords": ["topological superconductor", "lattice transport"],
        }
    ]
    write_workspace_configs(
        tmp_path,
        settings={"rss_feeds": ["https://journals.example.org/prl.atom"]},
        topics=topics,
    )

    # Unheaded letter-style PDF (no body section headings) with trailing References
    unheaded_letter_doc: Any = pymupdf
    letter_pdf_doc = unheaded_letter_doc.open()
    letter_page = letter_pdf_doc.new_page(width=612, height=792)
    letter_page.insert_text(
        (56.0, 56.0),
        "Quantized Thermal Hall Conductance in Unheaded Letter",
        fontsize=15.0,
    )
    letter_page.insert_text(
        (56.0, 90.0),
        "We calibrate the thermometer against",
        fontsize=11.0,
    )
    letter_page.insert_text(
        (56.0, 105.0),
        "a reference.",
        fontsize=11.0,
    )
    letter_page.insert_text(
        (56.0, 125.0),
        "We observe half-integer quantized thermal Hall plateau kappa_xy = 0.5 at 25 mK in clean crystals.",
        fontsize=11.0,
    )
    letter_page.insert_text((56.0, 155.0), "References", fontsize=13.5)
    letter_page.insert_text(
        (56.0, 177.0),
        "[1] Trailing Letter Reference Noise Zeta, Phys. Rev. Lett. 134, 010001 (2025).",
        fontsize=10.0,
    )
    unheaded_letter_pdf_bytes = bytes(letter_pdf_doc.tobytes())
    letter_pdf_doc.close()

    prl_atom_feed = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>PRL Letters</title>
  <updated>2026-12-09T12:00:00Z</updated>
  <entry>
    <id>https://journals.example.org/prl/abstract/10.1103/PhysRevLett.137.88106</id>
    <title>Quantized Thermal Hall Conductance in Unheaded Letter</title>
    <link rel="alternate" href="https://journals.example.org/prl/abstract/10.1103/PhysRevLett.137.88106"/>
    <link rel="related" type="application/pdf" href="https://journals.example.org/prl/pdf/88106.pdf"/>
    <published>2026-12-09T10:30:00Z</published>
    <author><name>Subir Sachdev</name></author>
    <summary>Letter abstract on topological superconductor lattice transport.</summary>
  </entry>
</feed>
"""

    arxiv_pdf_bytes = _build_scientific_pdf_bytes(
        title="Majorana Vortex Lattice Transport in Iron Chalcogenides",
        abstract_text="Short abstract mentioning topological superconductor vortices.",
        sections=[
            (
                "1. Introduction",
                [
                    "Zero-bias conductance peaks alone cannot distinguish Majorana bound states from trivial Yu-Shiba-Rusinov states."
                ],
            ),
            (
                "2. Cryogenic Interferometry Methodology",
                [
                    "We fabricate a 14-millikelvin SQUID interferometer using exfoliated FeTe0.55Se0.45 flakes."
                ],
            ),
            (
                "3. Results and Phase Coherence",
                [
                    "Non-Abelian parity switching persists across a 42-microsecond coherence window; degrades above 1.8 Tesla in-plane field."
                ],
            ),
        ],
        acknowledgments="Supported by NSF Award DMR-PDF-ACK-NOISE-777.",
        references=[
            "[1] Trailing PDF Citation Noise Omega, Phys. Rev. X 15, 011001 (2025).",
            "[2] Second Trailing Reference Entry, Nature Physics 21, 99 (2025).",
        ],
    )

    unpaywall_pdf_bytes = _build_scientific_pdf_bytes(
        title="Anharmonic Phonon Lattice Transport in Halide Perovskites",
        abstract_text="Concise abstract on lattice transport in halide perovskites.",
        sections=[
            (
                "Introduction",
                [
                    "Ultralow thermal conductivity in halide perovskites challenges quasiparticle Boltzmann models."
                ],
            ),
            (
                "Methods",
                [
                    "Performs path-integral molecular dynamics with Wigner-transport off-diagonal heat-flux coupling at 300 K."
                ],
            ),
            (
                "Results",
                [
                    "Coherent interband tunneling contributes 63% of room-temperature kappa_L; restricted to cubic phase above 330 K."
                ],
            ),
        ],
        acknowledgments="Compute time from ALCF Award PDF-ACK-NOISE-888.",
        references=["[1] Trailing Unpaywall Reference Noise Sigma (2024)."],
    )

    arxiv_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.88101v1",
                title="Majorana Vortex Lattice Transport in Iron Chalcogenides",
                authors=["Kitaev Alexei"],
                published="2026-12-09T10:00:00Z",
                summary="Short abstract mentioning topological superconductor vortices.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.88199v1",
                title="Unselected Pedagogical Topological Superconductor Homework",
                authors=["Student Note"],
                published="2026-12-09T08:00:00Z",
                summary="Introductory homework on topological superconductor notation.",
            ),
        ]
    )

    openalex_payload = {
        "results": [
            {
                "id": "https://openalex.org/W88102",
                "doi": "https://doi.org/10.1038/s41563-026-88102-0",
                "title": "Anharmonic Phonon Lattice Transport in Halide Perovskites",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Rudolf Peierls"}}],
                "abstract_inverted_index": {
                    "Concise": [0],
                    "abstract": [1],
                    "on": [2],
                    "lattice": [3],
                    "transport.": [4],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41563-026-88102-0",
                    "source": {"display_name": "Nature Materials"},
                },
                "best_oa_location": {
                    "is_oa": True,
                    "pdf_url": "https://dspace.mit.edu/bitstream/88102/perovskite.pdf",
                },
            },
            {
                "id": "https://openalex.org/W88103",
                "doi": "https://doi.org/10.1016/j.cell.2026.88103",
                "title": "Paywalled Lattice Transport Across Bio-Hybrid Membranes",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Erwin Neher"}}],
                "abstract_inverted_index": {
                    "Public": [0],
                    "abstract": [1],
                    "describing": [2],
                    "lattice": [3],
                    "transport": [4],
                    "membranes.": [5],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.sciencedirect.com/science/article/pii/S88103",
                    "source": {"display_name": "Cell"},
                },
                "open_access": {
                    "is_oa": True,
                    "oa_url": "https://publisher.example.com/oa-redirect/88103.pdf",
                },
            },
            {
                "id": "https://openalex.org/W88104",
                "doi": "https://doi.org/10.1126/science.88104",
                "title": "Cloudflare-Gated Topological Superconductor Nanowires",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Leo Kouwenhoven"}}],
                "abstract_inverted_index": {
                    "Public": [0],
                    "abstract": [1],
                    "on": [2],
                    "topological": [3],
                    "superconductor": [4],
                    "nanowires.": [5],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.science.org/doi/10.1126/science.88104",
                    "source": {"display_name": "Science"},
                },
                "open_access": {
                    "is_oa": True,
                    "oa_url": "https://repo.example.org/html/88104",
                },
            },
            {
                "id": "https://openalex.org/W88105",
                "doi": "https://doi.org/10.1021/jacs.6c88105",
                "title": "Closed-Access Catalytic Lattice Transport Without OA Link",
                "publication_date": "2026-12-09",
                "authorships": [{"author": {"display_name": "Gerhard Ertl"}}],
                "abstract_inverted_index": {
                    "Closed-access": [0],
                    "abstract": [1],
                    "for": [2],
                    "lattice": [3],
                    "transport.": [4],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://pubs.acs.org/doi/10.1021/jacs.6c88105",
                    "source": {"display_name": "JACS"},
                },
                "open_access": {"is_oa": False, "oa_url": None},
            },
        ]
    }

    full_text_requests: list[str] = []

    def handle_tier2_extra(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        full_text_requests.append(url)
        if "88199" in url:
            raise AssertionError("Unselected low-Triage Paper must never undergo full-text fetch")
        if url in {
            "https://www.nature.com/articles/s41563-026-88102-0",
            "https://www.sciencedirect.com/science/article/pii/S88103",
            "https://www.science.org/doi/10.1126/science.88104",
            "https://pubs.acs.org/doi/10.1021/jacs.6c88105",
            "https://journals.example.org/prl/abstract/10.1103/PhysRevLett.137.88106",
        }:
            raise AssertionError(f"Closed commercial landing URL must not be scraped: {url}")

        if url == "https://arxiv.org/html/2612.88101":
            return httpx.Response(404, text="No HTML build for this preprint")
        if url == "https://arxiv.org/pdf/2612.88101":
            return httpx.Response(
                200,
                content=arxiv_pdf_bytes,
                headers={"content-type": "application/pdf"},
            )
        if url == "https://dspace.mit.edu/bitstream/88102/perovskite.pdf":
            return httpx.Response(
                200,
                content=unpaywall_pdf_bytes,
                headers={"content-type": "application/pdf"},
            )
        if url == "https://journals.example.org/prl/pdf/88106.pdf":
            return httpx.Response(
                200,
                content=unheaded_letter_pdf_bytes,
                headers={"content-type": "application/pdf"},
            )
        if url == "https://publisher.example.com/oa-redirect/88103.pdf":
            return httpx.Response(
                200,
                text=(
                    "<!DOCTYPE html><html><body><h1>Institutional Login Required</h1>"
                    "<p>Purchase this article for $39.95 or sign in to access full PDF.</p>"
                    '<form><input type="password" name="pw"/></form></body></html>'
                ),
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if url == "https://repo.example.org/html/88104":
            return httpx.Response(
                403,
                text=(
                    "<!DOCTYPE html><html><head><title>Just a moment...</title></head>"
                    '<body><div class="cf-turnstile">Verify you are human</div></body></html>'
                ),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    observed_summarizer_prompts: dict[str, dict[str, Any]] = {}

    def model_resolver(_profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                return _uniform_triage_response(
                    prompt_data,
                    output_tool_name=output_tool.name,
                    low_score_ids=frozenset({"2612.88199"}),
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
            observed_summarizer_prompts[paper["paper_id"]] = prompt_data
            basis = prompt_data["synthesis_basis"]
            sections = prompt_data.get("full_text_sections", [])
            combined = " ".join(s["content"] for s in sections) if sections else paper["abstract"]
            payload = {
                "brief": {"takeaway": f"{basis} takeaway for {paper['title']}."},
                "extended_summary": {
                    "problem_and_motivation": sections[0]["content"] if sections else paper["abstract"],
                    "methodology_and_approach": (
                        sections[1]["content"] if len(sections) > 1 else "Not available in abstract."
                    ),
                    "key_findings": combined,
                    "limitations_and_caveats": (
                        "Degrades above 1.8 Tesla."
                        if basis == "Full Text"
                        else "Limited to public abstract details."
                    ),
                    "topic_relevance": "Core Quantum & Solid-State Materials result.",
                },
            }
            return ModelResponse(
                parts=[ToolCallPart(tool_name=output_tool.name, args=payload)]
            )

        return FunctionModel(respond)

    assert (
        run_harness_cli(
            tmp_path,
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=arxiv_feed),
                openalex=lambda _req: httpx.Response(200, json=openalex_payload),
                feeds={
                    "https://journals.example.org/prl.atom": lambda _req: httpx.Response(
                        200, text=prl_atom_feed
                    )
                },
                extra=handle_tier2_extra,
            ),
            model_resolver=model_resolver,
        )
        == 0
    )

    # Exactly 3 valid open-access PDFs were cached inside the static output directory (never in data/); paywalled HTML was never cached
    cached_pdfs = sorted((tmp_path / "output").rglob("*.pdf"))
    assert len(cached_pdfs) == 3
    assert list((tmp_path / "data").rglob("*.pdf")) == []
    for pdf_file in cached_pdfs:
        assert pdf_file.read_bytes().startswith(b"%PDF-")

    # Gated URLs were tried once with zero bypass retries
    assert full_text_requests.count("https://publisher.example.com/oa-redirect/88103.pdf") == 1
    assert full_text_requests.count("https://repo.example.org/html/88104") == 1

    # Verify extracted PDF sections contain real body content and stripped trailing backmatter
    for full_text_id, expected_phrase in (
        ("2612.88101", "14-millikelvin SQUID interferometer"),
        ("doi:10.1038/s41563-026-88102-0", "Wigner-transport off-diagonal heat-flux"),
        ("doi:10.1103/physrevlett.137.88106", "kappa_xy = 0.5 at 25 mK"),
    ):
        prompt_payload = observed_summarizer_prompts[full_text_id]
        assert prompt_payload["synthesis_basis"] == "Full Text"
        dumped_sections = json.dumps(prompt_payload["full_text_sections"])
        assert expected_phrase in dumped_sections
        assert "PDF-ACK-NOISE" not in dumped_sections
        assert "Citation Noise Omega" not in dumped_sections
        assert "Reference Noise Sigma" not in dumped_sections
        assert "Reference Noise Zeta" not in dumped_sections

    for abstract_only_id in (
        "doi:10.1016/j.cell.2026.88103",
        "doi:10.1126/science.88104",
        "doi:10.1021/jacs.6c88105",
    ):
        assert observed_summarizer_prompts[abstract_only_id]["synthesis_basis"] == "Abstract Only"
        assert "full_text_sections" not in observed_summarizer_prompts[abstract_only_id]

    store = SqliteDigestStore(tmp_path / "data" / "digests.sqlite3")
    digest = store.load_digest(FIXED_NOW.date())
    by_id = {entry.paper.paper_id: entry for entry in digest.papers}
    assert by_id["2612.88101"].synthesis_basis == "Full Text"
    assert by_id["doi:10.1038/s41563-026-88102-0"].synthesis_basis == "Full Text"
    assert by_id["doi:10.1016/j.cell.2026.88103"].synthesis_basis == "Abstract Only"
    assert by_id["doi:10.1126/science.88104"].synthesis_basis == "Abstract Only"
    assert by_id["doi:10.1021/jacs.6c88105"].synthesis_basis == "Abstract Only"

    rendered_html = fetch_live_html(tmp_path)
    majorana_card = extract_brief_card_html(
        rendered_html, "Majorana Vortex Lattice Transport in Iron Chalcogenides"
    )
    assert '<span class="basis-pill">Full Text</span>' in majorana_card
    assert "42-microsecond coherence window" in majorana_card
    assert "full text was not inspected" not in majorana_card.lower()

    letter_card = extract_brief_card_html(
        rendered_html, "Quantized Thermal Hall Conductance in Unheaded Letter"
    )
    assert '<span class="basis-pill">Full Text</span>' in letter_card
    assert 'href="https://journals.example.org/prl/pdf/88106.pdf"' in letter_card
    assert "Cached Local PDF" in letter_card

    for gated_title in (
        "Paywalled Lattice Transport Across Bio-Hybrid Membranes",
        "Cloudflare-Gated Topological Superconductor Nanowires",
        "Closed-Access Catalytic Lattice Transport Without OA Link",
    ):
        gated_card = extract_brief_card_html(rendered_html, gated_title)
        assert '<span class="basis-pill">Abstract Only</span>' in gated_card
        assert "abstract" in gated_card.split("Limitations &amp; Caveats")[1].lower()


def _collect_tool_returns(messages: list[ModelMessage]) -> dict[str, Any]:
    returns: dict[str, Any] = {}
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    returns[part.tool_name] = part.content
    return returns


def test_long_full_text_attaches_and_executes_section_tools_while_short_abstract_and_non_tool_profiles_use_single_pass_inline(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Neural Operator PDE Solvers",
            "intent": "Operator learning, spectral PDE surrogates, and stability guarantees.",
            "keywords": ["neural operator"],
        }
    ]

    long_sections_html = "".join(
        [
            (
                '<section class="ltx_section"><h2>1. Introduction</h2>'
                f'<p>{"Spectral neural operator surrogates accelerate multi-scale Navier-Stokes integration. " * 18}</p>'
                "</section>"
            ),
            (
                '<section class="ltx_section"><h2>2. Architecture and Loss Formulation</h2>'
                "<p>Uses a factorized Spherical Fourier-Galerkin kernel with 64 radial modes and energy-conserving skew-symmetric projection. "
                + (" Multi-grid residual coupling stabilizes high-Reynolds rollouts." * 200)
                + " Tail-marker-beyond-12k-boundary."
                + "</p></section>"
            ),
            (
                '<section class="ltx_section"><h2>3. Ablation and Scaling Laws</h2>'
                "<p>"
                + ("Empirical scaling sweep across resolution hierarchies from 128^3 to 1024^3 grids. " * 15)
                + "Crucial needle: KL-regularized Jacobian penalty lambda=0.0125 prevents enstrophy blowup after 500 eddy turnovers. "
                + ("Additional spectral decay diagnostics confirm dealiasing stability." * 12)
                + "</p></section>"
            ),
            (
                '<section class="ltx_section"><h2>4. Experimental Benchmarks</h2>'
                f'<p>{"Reduces L2 vorticity error by 37% relative to FNO-3D on decaying magnetohydrodynamic turbulence. " * 18}</p>'
                "</section>"
            ),
            (
                '<section class="ltx_section"><h2>5. Failure Modes and Limitations</h2>'
                "<p>Exhibits Gibbs ringing near Mach-4 shock discontinuities without adaptive shock-capturing viscosity. "
                + ("Future work will couple discontinuous Galerkin shock sensors." * 18)
                + "</p></section>"
            ),
        ]
    )
    long_arxiv_html = (
        "<!DOCTYPE html><html><body><article class='ltx_document'>"
        f"{long_sections_html}</article></body></html>"
    )

    short_arxiv_html = """<!DOCTYPE html>
<html><body><article class="ltx_document">
  <section class="ltx_section"><h2>1. Introduction</h2>
    <p>Compact neural operator note on 1D Burgers dispersion bounds.</p>
  </section>
  <section class="ltx_section"><h2>2. Key Result</h2>
    <p>Proves exact semi-discrete L2 contraction under Crank-Nicolson stepping; limited to periodic 1D domains.</p>
  </section>
</article></body></html>
"""

    arxiv_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.88201v1",
                title="Long Spherical Neural Operator for MHD Turbulence",
                authors=["Andrey Kolmogorov", "Olga Ladyzhenskaya"],
                published="2026-12-09T11:00:00Z",
                summary="Abstract of long neural operator paper.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.88202v1",
                title="Short Periodic Burgers Neural Operator Note",
                authors=["Peter Lax"],
                published="2026-12-09T10:00:00Z",
                summary="Abstract of short neural operator note.",
            ),
            arxiv_entry(
                arxiv_id_with_version="2612.88203v1",
                title="Abstract-Only Closed Neural Operator Preprint",
                authors=["Jean Leray"],
                published="2026-12-09T09:00:00Z",
                summary="Abstract-only neural operator summary when full text 404s.",
            ),
        ]
    )

    def handle_tools_extra(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://arxiv.org/html/2612.88201":
            return httpx.Response(200, text=long_arxiv_html, headers={"content-type": "text/html"})
        if url == "https://arxiv.org/html/2612.88202":
            return httpx.Response(200, text=short_arxiv_html, headers={"content-type": "text/html"})
        return httpx.Response(404)

    # Part 1: Tool-capable profile -> long text uses multi-turn section tools; short & abstract-only use single-pass inline
    ws_tools = tmp_path / "tools_enabled"
    write_workspace_configs(ws_tools, topics=topics)

    tool_names_by_paper: dict[str, list[str]] = {}
    turns_by_paper: dict[str, int] = {}
    initial_prompts_by_paper: dict[str, dict[str, Any]] = {}
    recorded_list_sections: list[Any] = []
    recorded_search_results: list[Any] = []

    def tool_capable_resolver(_profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            output_tool = info.output_tools[0]
            if "candidate_papers" in prompt_data:
                return _uniform_triage_response(prompt_data, output_tool_name=output_tool.name)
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
            pid = str(paper["paper_id"])
            turns_by_paper[pid] = turns_by_paper.get(pid, 0) + 1
            turn = turns_by_paper[pid]
            if turn == 1:
                tool_names_by_paper[pid] = sorted(t.name for t in info.function_tools)
                initial_prompts_by_paper[pid] = prompt_data

            if pid == "2612.88201":
                if turn == 1:
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="list_sections",
                                args={},
                                tool_call_id="call_list_1",
                            )
                        ]
                    )
                if turn == 2:
                    returns = _collect_tool_returns(messages)
                    recorded_list_sections.append(returns["list_sections"])
                    return ModelResponse(
                        parts=[
                            ToolCallPart(
                                tool_name="read_section",
                                args={"section": "Architecture and Loss Formulation"},
                                tool_call_id="call_read_arch",
                            ),
                            ToolCallPart(
                                tool_name="read_section",
                                args={"section": "s5"},
                                tool_call_id="call_read_lim",
                            ),
                            ToolCallPart(
                                tool_name="search_paper",
                                args={"query": "KL-regularized Jacobian"},
                                tool_call_id="call_search_kl",
                            ),
                        ]
                    )

                # Turn 3: assemble final PaperSynthesis strictly from tool return payloads
                read_outputs: list[dict[str, Any]] = []
                search_output: dict[str, Any] = {}
                for msg in messages:
                    if isinstance(msg, ModelRequest):
                        for part in msg.parts:
                            if isinstance(part, ToolReturnPart) and isinstance(
                                part.content, Mapping
                            ):
                                content_map = dict(part.content)
                                if part.tool_name == "read_section":
                                    read_outputs.append(content_map)
                                elif part.tool_name == "search_paper":
                                    search_output = content_map
                recorded_search_results.append(search_output)
                arch_text = next(
                    item["content"] for item in read_outputs if "Architecture" in item["heading"]
                )
                assert "Tail-marker-beyond-12k-boundary." in arch_text
                lim_text = next(
                    item["content"] for item in read_outputs if "Limitations" in item["heading"]
                )
                match_snippet = search_output["matches"][0]["snippet"]
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name=output_tool.name,
                            args={
                                "brief": {
                                    "takeaway": f"Multi-turn tool synthesis: {match_snippet}"
                                },
                                "extended_summary": {
                                    "problem_and_motivation": "Multi-scale MHD rollout stability.",
                                    "methodology_and_approach": arch_text[:240],
                                    "key_findings": match_snippet,
                                    "limitations_and_caveats": lim_text[:200],
                                    "topic_relevance": "Advances Neural Operator PDE Solvers.",
                                },
                            },
                        )
                    ]
                )

            # Single-pass inline path for short full text (2612.88202) and Abstract Only (2612.88203)
            sections = prompt_data.get("full_text_sections", [])
            findings = (
                sections[-1]["content"]
                if sections
                else f"Abstract-only finding: {paper['abstract']}"
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=output_tool.name,
                        args={
                            "brief": {"takeaway": f"Single-pass synthesis for {paper['title']}."},
                            "extended_summary": {
                                "problem_and_motivation": paper["abstract"],
                                "methodology_and_approach": "Inline synthesis pass.",
                                "key_findings": findings,
                                "limitations_and_caveats": (
                                    "Limited to periodic 1D domains."
                                    if sections
                                    else "Synthesized from Abstract Only."
                                ),
                                "topic_relevance": "Relevant to Neural Operator PDE Solvers.",
                            },
                        },
                    )
                ]
            )

        return FunctionModel(respond)

    assert (
        run_harness_cli(
            ws_tools,
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=arxiv_feed),
                extra=handle_tools_extra,
            ),
            model_resolver=tool_capable_resolver,
        )
        == 0
    )

    assert tool_names_by_paper["2612.88201"] == ["list_sections", "read_section", "search_paper"]
    assert tool_names_by_paper["2612.88202"] == []
    assert tool_names_by_paper["2612.88203"] == []
    assert turns_by_paper == {
        "2612.88201": 3,
        "2612.88202": 1,
        "2612.88203": 1,
    }
    assert "full_text_sections" not in initial_prompts_by_paper["2612.88201"]
    assert len(initial_prompts_by_paper["2612.88201"]["table_of_contents"]) == 5
    assert "full_text_sections" in initial_prompts_by_paper["2612.88202"]
    assert "full_text_sections" not in initial_prompts_by_paper["2612.88203"]

    assert len(recorded_list_sections) == 1
    assert len(recorded_list_sections[0]) == 5
    assert recorded_search_results[0]["matches"][0]["section_id"] == "s3"
    assert "lambda=0.0125" in recorded_search_results[0]["matches"][0]["snippet"]

    tools_html = fetch_live_html(ws_tools)
    long_card = extract_brief_card_html(
        tools_html, "Long Spherical Neural Operator for MHD Turbulence"
    )
    assert '<span class="basis-pill">Full Text</span>' in long_card
    assert "Spherical Fourier-Galerkin kernel" in long_card
    assert "lambda=0.0125" in long_card
    assert "Gibbs ringing near Mach-4 shock discontinuities" in long_card

    short_card = extract_brief_card_html(
        tools_html, "Short Periodic Burgers Neural Operator Note"
    )
    assert '<span class="basis-pill">Full Text</span>' in short_card
    assert "Crank-Nicolson stepping" in short_card

    abstract_card = extract_brief_card_html(
        tools_html, "Abstract-Only Closed Neural Operator Preprint"
    )
    assert '<span class="basis-pill">Abstract Only</span>' in abstract_card

    # Part 2: Very long full text (>25k chars) on a profile with supports_tools=False bypasses tools
    # and synthesizes in a single pass from deterministically trimmed inline sections
    ws_no_tools = tmp_path / "tools_disabled"
    write_workspace_configs(
        ws_no_tools,
        topics=topics,
        models_config={
            "active_profile": "alcf-no-tools",
            "profiles": {
                "alcf-no-tools": {
                    "provider": "openai_compatible",
                    "model": "meta-llama/Llama-3.3-70B-Instruct",
                    "base_url": "http://localhost:8000/v1",
                    "structured_output_mode": "auto",
                    "supports_tools": False,
                }
            },
        },
    )

    very_long_html = (
        "<!DOCTYPE html><html><body><article class='ltx_document'>"
        + "".join(
            f'<section class="ltx_section"><h2>{idx}. Section {idx} Heading</h2>'
            f"<p>Opening marker sec-{idx}-head. "
            + (f"Detailed spectral derivation body filler for section {idx}. " * 130)
            + "</p></section>"
            for idx in range(1, 6)
        )
        + "</article></body></html>"
    )
    single_long_feed = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.88299v1",
                title="Oversized Neural Operator Paper on Non-Tool Endpoint",
                authors=["John von Neumann"],
                published="2026-12-09T11:30:00Z",
                summary="Abstract for oversized neural operator paper.",
            )
        ]
    )

    def handle_very_long_extra(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://arxiv.org/html/2612.88299":
            return httpx.Response(200, text=very_long_html, headers={"content-type": "text/html"})
        return httpx.Response(404)

    no_tool_observations: dict[str, Any] = {}

    def no_tool_resolver(profile: ModelProfile, _api_key: str) -> Model:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt_data = json.loads(extract_initial_user_prompt(messages))
            if "candidate_papers" in prompt_data:
                triage_payload = {
                    "assessments": [
                        {
                            "paper_id": item["paper_id"],
                            "relevance_score": 9,
                            "matched_topics": list(item["candidate_topics"]),
                            "rationale": "Prompted non-tool triage.",
                        }
                        for item in prompt_data["candidate_papers"]
                    ]
                }
                return ModelResponse(parts=[TextPart(content=json.dumps(triage_payload))])

            no_tool_observations["function_tools"] = [t.name for t in info.function_tools]
            no_tool_observations["turn_count"] = no_tool_observations.get("turn_count", 0) + 1
            no_tool_observations["prompt_data"] = prompt_data
            inline_sections = prompt_data["full_text_sections"]
            summary_payload = {
                "brief": {
                    "takeaway": (
                        f"Inline trimmed synthesis across {len(inline_sections)} sections: "
                        + ", ".join(s["content"][:25] for s in inline_sections)
                    )
                },
                "extended_summary": {
                    "problem_and_motivation": inline_sections[0]["content"][:120],
                    "methodology_and_approach": inline_sections[1]["content"][:120],
                    "key_findings": inline_sections[3]["content"][:120],
                    "limitations_and_caveats": inline_sections[4]["content"][:120],
                    "topic_relevance": "Compatible with tool-disabled vLLM endpoints.",
                },
            }
            return ModelResponse(parts=[TextPart(content=json.dumps(summary_payload))])

        return FunctionModel(respond, profile=profile.to_pydantic_ai_profile())

    assert (
        run_harness_cli(
            ws_no_tools,
            transport=multi_source_transport(
                arxiv=lambda _req: httpx.Response(200, text=single_long_feed),
                extra=handle_very_long_extra,
            ),
            model_resolver=no_tool_resolver,
            env={},
        )
        == 0
    )

    assert no_tool_observations["function_tools"] == []
    assert no_tool_observations["turn_count"] == 1
    trimmed_sections = no_tool_observations["prompt_data"]["full_text_sections"]
    assert len(trimmed_sections) == 5
    total_trimmed_chars = sum(len(s["content"]) for s in trimmed_sections)
    assert total_trimmed_chars < len(very_long_html)
    # Deterministic per-section budget retains every section including final section 5
    for idx, sec in enumerate(trimmed_sections, start=1):
        assert f"sec-{idx}-head" in sec["content"]

    no_tools_html = fetch_live_html(ws_no_tools)
    assert '<span class="basis-pill">Full Text</span>' in no_tools_html
    assert "sec-5-head" in no_tools_html


class _ActionLinksParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_actions = False
        self._current_href: str | None = None
        self._text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()
        if tag == "div" and "mini-links" in classes:
            self._in_actions = True
        elif self._in_actions and tag == "a":
            self._current_href = attr_map.get("href") or ""
            self._text_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_href is not None:
            self._text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._in_actions and tag == "a" and self._current_href is not None:
            label = " ".join("".join(self._text_parts).split())
            self.links.append((label, self._current_href))
            self._current_href = None
            self._text_parts = []
        elif self._in_actions and tag == "div":
            self._in_actions = False


def _parse_action_links(card_html: str) -> list[tuple[str, str]]:
    parser = _ActionLinksParser()
    parser.feed(card_html)
    return parser.links


def _assert_no_broken_local_links(output_dir: Path) -> None:
    class _AllHrefParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.hrefs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "a":
                href = dict(attrs).get("href")
                if href:
                    self.hrefs.append(href)

    for html_file in sorted(output_dir.glob("*.html")):
        parser = _AllHrefParser()
        parser.feed(html_file.read_text(encoding="utf-8"))
        for href in parser.hrefs:
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            assert not href.startswith(("/", "..")), (
                f"Local link '{href}' in {html_file.name} escapes static web root"
            )
            target = (html_file.parent / href).resolve()
            assert target.is_relative_to(output_dir.resolve()), (
                f"Local link '{href}' in {html_file.name} resolves outside output/"
            )
            assert target.is_file(), f"Broken local link '{href}' in {html_file.name}"


def test_rolling_seven_day_pdf_cache_prunes_on_day_eight_and_refreshes_archived_local_pdf_links_across_run_dry_run_and_render(
    tmp_path: Path,
) -> None:
    topics: list[dict[str, Any]] = [
        {
            "name": "Catalytic Electrochemistry",
            "intent": "Electrocatalyst surface reconstruction and operando spectroscopy.",
            "keywords": ["operando electrocatalyst"],
        }
    ]
    # Omit pdf_retention_days initially to exercise the default 7-day retention window
    write_workspace_configs(tmp_path, topics=topics)

    day1_pdf = _build_scientific_pdf_bytes(
        title="Day-One Operando Electrocatalyst Reconstruction",
        abstract_text="Abstract on day-one operando electrocatalyst study.",
        sections=[
            ("1. Introduction", ["Tracks copper facet reconstruction under CO2 reduction."]),
            ("2. Results", ["Measures 84% Faradaic efficiency to ethylene at -0.68 V vs RHE."]),
        ],
    )
    day4_pdf = _build_scientific_pdf_bytes(
        title="Day-Four Operando Electrocatalyst XAS Dynamics",
        abstract_text="Abstract on day-four operando electrocatalyst XAS.",
        sections=[
            ("1. Introduction", ["Probes iridium oxidation-state oscillation during OER."]),
            ("2. Results", ["Identifies Ir(V)-oxo intermediates with 120 ms lifetime."]),
        ],
    )
    day8_pdf = _build_scientific_pdf_bytes(
        title="Day-Eight Operando Electrocatalyst Single-Atom Sites",
        abstract_text="Abstract on day-eight operando electrocatalyst sites.",
        sections=[
            ("1. Introduction", ["Stabilizes axial-ligand Ni-N4 sites in acidic media."]),
            ("2. Results", ["Retains 96% current density over 400 hours of electrolysis."]),
        ],
    )

    state = {"day": 1}

    day1_openalex = {
        "results": [
            {
                "id": "https://openalex.org/W88301",
                "doi": "https://doi.org/10.1038/s41586-026-88301-1",
                "title": "Day-One Operando Electrocatalyst Reconstruction",
                "publication_date": "2026-12-01",
                "authorships": [{"author": {"display_name": "Jens Norskov"}}],
                "abstract_inverted_index": {
                    "Operando": [0],
                    "electrocatalyst": [1],
                    "study.": [2],
                },
                "primary_location": {
                    "is_oa": False,
                    "landing_page_url": "https://www.nature.com/articles/s41586-026-88301-1",
                    "source": {"display_name": "Nature"},
                },
                "best_oa_location": {
                    "is_oa": True,
                    "pdf_url": "https://zenodo.org/records/88301/files/day1.pdf",
                },
            }
        ]
    }
    day4_arxiv = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.88304v1",
                title="Day-Four Operando Electrocatalyst XAS Dynamics",
                authors=["Alexis Bell"],
                published="2026-12-04T06:00:00Z",
                summary="Day-four operando electrocatalyst abstract.",
            )
        ]
    )
    day8_arxiv = build_arxiv_atom_feed(
        [
            arxiv_entry(
                arxiv_id_with_version="2612.88308v1",
                title="Day-Eight Operando Electrocatalyst Single-Atom Sites",
                authors=["Yi Cui"],
                published="2026-12-08T06:00:00Z",
                summary="Day-eight operando electrocatalyst abstract.",
            )
        ]
    )

    def handle_rolling_extra(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://zenodo.org/records/88301/files/day1.pdf":
            return httpx.Response(200, content=day1_pdf, headers={"content-type": "application/pdf"})
        if url == "https://arxiv.org/pdf/2612.88304":
            return httpx.Response(200, content=day4_pdf, headers={"content-type": "application/pdf"})
        if url == "https://arxiv.org/pdf/2612.88308":
            return httpx.Response(200, content=day8_pdf, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    stub_model = StubModelHarness()
    transport = multi_source_transport(
        arxiv=lambda _req: httpx.Response(
            200,
            text=(
                day4_arxiv
                if state["day"] == 4
                else (day8_arxiv if state["day"] == 8 else build_arxiv_atom_feed([]))
            ),
        ),
        openalex=lambda _req: httpx.Response(
            200,
            json=day1_openalex if state["day"] == 1 else {"results": []},
        ),
        extra=handle_rolling_extra,
    )
    output_dir = tmp_path / "output"

    # Day 1 (2026-12-01 07:00 UTC): caches Day 1 PDF and serves Canonical Source + Open Access PDF + Cached Local PDF
    t_day1 = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)
    assert run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t_day1) == 0

    live_client = TestClient(
        HarnessRunner(workspace_dir=tmp_path, env={}).create_web_app(),
        base_url="http://127.0.0.1:8000",
    )
    day1_html = fetch_live_html(tmp_path, "/digests/2026-12-01", client=live_client)
    day1_links = _parse_action_links(
        extract_brief_card_html(day1_html, "Day-One Operando Electrocatalyst Reconstruction")
    )
    assert any(
        href == "https://www.nature.com/articles/s41586-026-88301-1" and "Canonical Source" in label
        for label, href in day1_links
    )
    assert any(
        href == "https://zenodo.org/records/88301/files/day1.pdf" and "Open Access" in label
        for label, href in day1_links
    )
    day1_local_href = next(href for label, href in day1_links if label == "Cached Local PDF")
    assert day1_local_href.startswith("/pdfs/")
    pdf_resp = live_client.get(day1_local_href)
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")
    day1_cached_path = (output_dir / day1_local_href.lstrip("/")).resolve()
    assert day1_cached_path.is_file()

    # Day 4 (2026-12-04 07:00 UTC): caches Day 4 PDF while retaining Day 1 PDF
    state["day"] = 4
    t_day4 = datetime(2026, 12, 4, 7, 0, tzinfo=UTC)
    assert run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t_day4) == 0
    day4_html = fetch_live_html(tmp_path, "/digests/2026-12-04", client=live_client)
    day4_links = _parse_action_links(
        extract_brief_card_html(day4_html, "Day-Four Operando Electrocatalyst XAS Dynamics")
    )
    day4_local_href = next(href for label, href in day4_links if label == "Cached Local PDF")
    day4_cached_path = (output_dir / day4_local_href.lstrip("/")).resolve()
    assert day1_cached_path.is_file()
    assert day4_cached_path.is_file()

    # Day 7 (2026-12-07 07:00 UTC): 6 days elapsed -> Day 1 PDF remains inside 7-day rolling window
    state["day"] = 7
    t_day7 = datetime(2026, 12, 7, 7, 0, tzinfo=UTC)
    assert run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t_day7) == 0
    assert day1_cached_path.is_file()
    assert any(
        label == "Cached Local PDF"
        for label, _ in _parse_action_links(
            extract_brief_card_html(
                fetch_live_html(tmp_path, "/digests/2026-12-01", client=live_client),
                "Day-One Operando Electrocatalyst Reconstruction",
            )
        )
    )

    # Day 8 dry-run (2026-12-08 07:00 UTC): must NOT prune Day 1 PDF or persist Day 8 PDF to cache
    state["day"] = 8
    t_day8 = datetime(2026, 12, 8, 7, 0, tzinfo=UTC)
    assert (
        run_harness_cli(
            tmp_path,
            argv=("run", "--dry-run"),
            transport=transport,
            stub_model=stub_model,
            now=t_day8,
        )
        == 0
    )
    assert day1_cached_path.is_file()
    assert not (output_dir / "pdfs" / "2612.88308.pdf").exists()
    _assert_no_broken_local_links(output_dir)

    # Day 8 real daily run (2026-12-08 07:00 UTC): prunes Day 1 PDF, keeps Day 4 & Day 8 PDFs,
    # and live `/digests/2026-12-01` dynamically drops the pruned Cached Local PDF link
    assert run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t_day8) == 0
    assert not day1_cached_path.exists()
    assert day4_cached_path.is_file()
    day8_cached_path = output_dir / "pdfs" / "2612.88308.pdf"
    assert day8_cached_path.is_file()
    assert list((tmp_path / "data").rglob("*.pdf")) == []

    refreshed_day1_links = _parse_action_links(
        extract_brief_card_html(
            fetch_live_html(tmp_path, "/digests/2026-12-01", client=live_client),
            "Day-One Operando Electrocatalyst Reconstruction",
        )
    )
    assert all(label != "Cached Local PDF" for label, _ in refreshed_day1_links)
    assert any(
        href == "https://www.nature.com/articles/s41586-026-88301-1" and "Canonical Source" in label
        for label, href in refreshed_day1_links
    )
    assert any(
        href == "https://zenodo.org/records/88301/files/day1.pdf"
        for _, href in refreshed_day1_links
    )

    refreshed_day4_links = _parse_action_links(
        extract_brief_card_html(
            fetch_live_html(tmp_path, "/digests/2026-12-04", client=live_client),
            "Day-Four Operando Electrocatalyst XAS Dynamics",
        )
    )
    assert any(label == "Cached Local PDF" for label, _ in refreshed_day4_links)

    day8_links = _parse_action_links(
        extract_brief_card_html(
            fetch_live_html(tmp_path, "/", client=live_client),
            "Day-Eight Operando Electrocatalyst Single-Atom Sites",
        )
    )
    assert any(
        href == "https://arxiv.org/abs/2612.88308" and "Canonical Source" in label
        for label, href in day8_links
    )
    assert any(
        href == "https://arxiv.org/pdf/2612.88308" and "Open Access" in label
        for label, href in day8_links
    )
    assert any(label == "Cached Local PDF" for label, _ in day8_links)
    _assert_no_broken_local_links(output_dir)

    # Zero-token live web serving immediately drops Cached Local PDF from `/digests/2026-12-04`
    # when its cached file is deleted on disk, with zero HTTP or LLM calls
    day4_cached_path.unlink()

    def fail_http(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP call during live web render: {req.url}")

    def fail_model(profile: ModelProfile, _key: str) -> Model:
        raise AssertionError(f"Unexpected LLM call during live web render: {profile.model}")

    offline_runner = HarnessRunner(
        workspace_dir=tmp_path,
        env={},
        http_transport=httpx.MockTransport(fail_http),
        model_resolver=fail_model,
    )
    post_unlink_day4_links = _parse_action_links(
        extract_brief_card_html(
            fetch_live_html(tmp_path, "/digests/2026-12-04", runner=offline_runner),
            "Day-Four Operando Electrocatalyst XAS Dynamics",
        )
    )
    assert all(label != "Cached Local PDF" for label, _ in post_unlink_day4_links)
    assert any(
        href == "https://arxiv.org/abs/2612.88304" and "Canonical Source" in label
        for label, href in post_unlink_day4_links
    )
    assert any(href == "https://arxiv.org/pdf/2612.88304" for _, href in post_unlink_day4_links)

    # Custom pdf_retention_days=2 prunes Day 8's PDF on 2026-12-10
    write_workspace_configs(
        tmp_path,
        settings={"pdf_retention_days": 2},
        topics=topics,
    )
    state["day"] = 10
    t_day10 = datetime(2026, 12, 10, 7, 0, tzinfo=UTC)
    assert run_harness_cli(tmp_path, transport=transport, stub_model=stub_model, now=t_day10) == 0
    assert not day8_cached_path.exists()
    post_custom_prune_day8_links = _parse_action_links(
        extract_brief_card_html(
            fetch_live_html(tmp_path, "/digests/2026-12-08", client=live_client),
            "Day-Eight Operando Electrocatalyst Single-Atom Sites",
        )
    )
    assert all(label != "Cached Local PDF" for label, _ in post_custom_prune_day8_links)



